//! The graph executor of a [`HeadlessDevice`]: validate a [`StagedGraph`], encode its nodes as one submission, wait
//! for the readbacks and report what moved, with the pass timestamps of the timed form.

use std::{
    sync::{Arc, mpsc},
    time::Instant,
};

use gust::TypeLayout;

use super::{
    GraphOutput, GraphReport, NodeId, NodeKind, StagedGraph, TransferDirection, TransferRecord,
};
use crate::{
    BindGroupSlot, BufferDispatch, Error, HeadlessDevice, PassTimestamps, TIMESTAMP_RESULT_BYTES,
    completion::blocking::recv_mapping,
    debug::{DebugSet, DetachedDebug},
    encode::{encode_indirect_pass, encode_readback_copy, encode_upload},
    pool::Lease,
};

struct PendingReadback {
    node: NodeId,
    layout: TypeLayout,
    /// The bytes of the buffer: what the copy, the mapping and the read cover of the (possibly larger) staging buffer.
    bytes: u64,
    /// The pooled staging buffer the copy goes to; `None` for an empty buffer.
    staging: Option<Lease>,
}

/// The query slots pass number `pass` of `total` dispatch passes writes: slot 0 at the beginning of the first pass,
/// slot 1 at the end of the last, so a lone pass writes both and a middle pass none.
fn stamp_slots(pass: usize, total: usize) -> (Option<u32>, Option<u32>) {
    ((pass == 0).then_some(0), (pass + 1 == total).then_some(1))
}

/// The dispatch a dispatch node runs with, and the bind group slot it uses (m15.dbg2c). `full` holds, in dispatch-node
/// order, every dispatch of the graph with the debug buffer appended to the bindings of the debug kernels, or is empty
/// when the graph has none (the node then runs as it always did, with its own kept slot). A debug node gets
/// `throwaway` instead of its kept slot, because its lease is new on every execution, so a group kept from the last one
/// would bind a buffer that is no longer the node's. `ordinal` counts the dispatch nodes seen.
fn node_launch<'b, 'g>(
    full: &'b [BufferDispatch<'g>],
    ordinal: &mut usize,
    dispatch: &'b BufferDispatch<'g>,
    kept: &'b BindGroupSlot,
    throwaway: &'b BindGroupSlot,
) -> (&'b BufferDispatch<'g>, &'b BindGroupSlot) {
    let at = *ordinal;
    *ordinal += 1;
    match full.get(at) {
        Some(extended) if dispatch.kernel.debug.is_some() => (extended, throwaway),
        _ => (dispatch, kept),
    }
}

impl HeadlessDevice {
    /// Validate, encode, and run a graph, waiting for its readbacks.
    ///
    /// Nodes execute in insertion order inside one command buffer, so a node's
    /// dependencies, declared or derived, are a contract that is checked, not a
    /// scheduling hint. Intermediate buffers that no node uploads or reads back never leave
    /// the GPU; the report counts their bytes as resident. Encoding a `pixel` node creates its attachment, so the
    /// graph can fail with [`Error::OutOfMemory`] named `GUST pixel attachment`; nothing is submitted then.
    ///
    /// The staging buffers of the graph's read-backs come from the device's buffer pool, uncleared, and count in its
    /// stats and byte cap; one whose size class is above `STAGING_POOL_CEILING_BYTES` (64 MiB) is a fresh buffer,
    /// dropped after use. Each upload uses a fresh staging buffer.
    ///
    /// # Kernels built with `GUST_DEBUG=1`
    ///
    /// A node whose kernel has a `gpu_assert!` or automatic checks (`KernelDescriptor::debug`) is supported, in `run`,
    /// `dispatch`, `run_indirect` and `dispatch_indirect` nodes, and in
    /// [`execute_graph_timed`](Self::execute_graph_timed) (m15.dbg2c). Give the node its bindings **without** the
    /// hidden debug buffer, as for every other path. Each execution leases a pooled buffer for every debug node, binds
    /// it as the hidden last parameter in a bind group of its own (a debug node keeps no bind group from one execution
    /// to the next), records one copy of each buffer after the last node, and, after the wait the graph already makes,
    /// reads and decodes them. The reports are kept on the device
    /// ([`take_debug_launches`](Self::take_debug_launches)): one execution is one batch, `dispatch` is the position
    /// of the node among the dispatch nodes of the graph (counting the ones with no debug kernel), and `node` is the
    /// `index()` of its `NodeId` (transfer nodes count), so a graph's line reads `batch B, node N, dispatch D: ...`
    /// (m15.graphpos). A graph with no debug node does none of this. The cost is one mapping per execution and a bind group per debug node. A timed
    /// graph's `gpu_elapsed` covers the instrumented passes, and its `host_elapsed` includes the debug read. In a wasm32
    /// build the graph does not exist.
    pub fn execute_graph(&self, graph: &StagedGraph<'_>) -> Result<GraphOutput, Error> {
        self.execute_graph_inner(graph, false)
    }

    /// [`execute_graph`](Self::execute_graph) that also measures the GPU time of the graph's dispatches.
    ///
    /// Everything `execute_graph` does, with the same outputs and report, plus [`GraphReport::gpu_elapsed`]: the GPU
    /// time from the beginning of the first dispatch pass to the end of the last, in node order, indirect and `pixel`
    /// passes included. Upload and read-back copies that sit before the first or after the last dispatch are outside
    /// the span; copies between two dispatches are inside it (a timestamp exists only at a pass boundary). Per-node
    /// times are not reported.
    ///
    /// `gpu_elapsed` is `None` when the adapter lacks timestamp queries ([`HeadlessDevice::supports_gpu_timestamps`])
    /// and when the graph ran no dispatch pass (only transfers, or only zero-element direct dispatches; an indirect
    /// dispatch always runs a pass, even with zero arguments, so it gives `Some`).
    ///
    /// The device has one timestamp profiler. A timed graph holds it from encoding until the timestamps are read, so
    /// a concurrent `execute_graph_timed` or [`HeadlessDevice::dispatch_batch_timed`] on the same device waits for it;
    /// `execute_graph` never takes it, so a program that does not call this pays nothing. The wait is part of
    /// [`GraphReport::host_elapsed`].
    ///
    /// A timed run prepares every dispatch node before it encodes any, so when a graph has two faults, a preparation
    /// error of a later node can be returned instead of an earlier `pixel` node's attachment error
    /// ([`Error::OutOfMemory`]), which `execute_graph` would have returned.
    ///
    /// Known limitation, shared with [`HeadlessDevice::dispatch_batch_timed`]: if reading the timestamps fails (a
    /// mapping error or timeout), the profiler's read-back buffer may stay mapped and a later timed call on the device
    /// can then fail.
    ///
    /// ```
    /// use gust::gpu_module;
    /// use gust_wgpu::{GpuBufferAccess, HeadlessDevice, StagedGraph};
    ///
    /// #[gpu_module]
    /// mod ops {
    ///     #[kernel(workgroup_size(64, 1, 1))]
    ///     pub fn square(id: SV_DispatchThreadID, mut data: RWStructuredBuffer<float>) {
    ///         let i = id.x;
    ///         if i < data.len() {
    ///             data[i] = data[i] * data[i];
    ///         }
    ///     }
    /// }
    ///
    /// fn main() -> Result<(), gust_wgpu::Error> {
    ///     let device = HeadlessDevice::new()?;
    ///     let data = device.create_typed_buffer("data", &[0.0f32; 4], GpuBufferAccess::ReadWrite);
    ///     let input = [1.0f32, 2.0, 3.0, 4.0];
    ///     let call = ops::square::call(4, &data);
    ///
    ///     let mut graph = StagedGraph::new();
    ///     graph.write(&data, &input);
    ///     graph.run(&call);
    ///     let read = graph.read(&data);
    ///
    ///     let output = device.execute_graph_timed(&graph)?;
    ///     assert_eq!(output.readback::<f32>(read)?, [1.0, 4.0, 9.0, 16.0]);
    ///     // `Some` where the adapter has timestamp queries, `None` otherwise.
    ///     assert_eq!(
    ///         output.report.gpu_elapsed.is_some(),
    ///         device.supports_gpu_timestamps()
    ///     );
    ///     // `execute_graph` takes no timestamps.
    ///     assert_eq!(device.execute_graph(&graph)?.report.gpu_elapsed, None);
    ///     Ok(())
    /// }
    /// ```
    pub fn execute_graph_timed(&self, graph: &StagedGraph<'_>) -> Result<GraphOutput, Error> {
        self.execute_graph_inner(graph, true)
    }

    fn execute_graph_inner(
        &self,
        graph: &StagedGraph<'_>,
        timed: bool,
    ) -> Result<GraphOutput, Error> {
        let started = Instant::now();
        // A graph with a debug kernel (m15.dbg2c) leases one debug buffer per debug node and validates those nodes with
        // it appended; a graph with none skips all of this and is validated and run as it always was.
        let has_debug = graph.has_debug_kernel();
        let dispatch_nodes = if has_debug {
            graph.dispatch_nodes()
        } else {
            Vec::new()
        };
        let debug_set = if has_debug {
            Some(Arc::new(
                self.lease_debug_set(&dispatch_nodes, false)?
                    .with_nodes(graph.dispatch_node_indices()),
            ))
        } else {
            None
        };
        let extended = debug_set
            .as_deref()
            .map(|set| set.extended_bindings(&dispatch_nodes))
            .unwrap_or_default();
        let full = DebugSet::extended_dispatches(&dispatch_nodes, &extended);
        graph.validate(self, &full)?;
        self.check_not_lost()?;

        // A timed run on an adapter with timestamp queries stamps the first and last pass. They are not known while
        // encoding (a zero-element dispatch has no pass), so every dispatch node is prepared first, and only then is
        // the device's profiler locked (as `dispatch_batch_timed` does), so a run-time compile on a cache miss never
        // holds it. An untimed run takes no lock and prepares inline.
        let stamp = timed && self.timestamp_profiler.is_some();
        let mut pre_prepared = None;
        let mut total_passes = 0_usize;
        if stamp {
            let mut all = Vec::with_capacity(graph.nodes.len());
            let mut ordinal = 0_usize;
            for node in &graph.nodes {
                // A debug node gets a bind group slot of its own for this one execution, never its kept one.
                let throwaway = BindGroupSlot::default();
                let list = match &node.kind {
                    NodeKind::Dispatch(dispatch) => {
                        let (dispatch, slot) = node_launch(
                            &full,
                            &mut ordinal,
                            dispatch,
                            &node.bind_group,
                            &throwaway,
                        );
                        self.prepare_node(dispatch, slot)?
                    }
                    NodeKind::DispatchIndirect { dispatch, .. } => {
                        let (dispatch, slot) = node_launch(
                            &full,
                            &mut ordinal,
                            dispatch,
                            &node.bind_group,
                            &throwaway,
                        );
                        let placeholder =
                            BufferDispatch::new(dispatch.kernel, 1, dispatch.bindings);
                        let prepared = self.prepare_indirect(&placeholder, slot)?;
                        // The check's pipeline is built here too (m15.indcheck), never under the profiler lock.
                        if dispatch.kernel.debug.is_some() && !prepared.is_empty() {
                            let _ = self.indirect_check_pipeline();
                        }
                        prepared
                    }
                    _ => Vec::new(),
                };
                total_passes += list.len();
                all.push(list);
            }
            pre_prepared = Some(all);
        }
        let profiler = if stamp {
            self.timestamp_profiler.as_ref().map(|profiler| {
                profiler
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
            })
        } else {
            None
        };
        let stamps_of = |pass: usize| {
            profiler.as_ref().and_then(|profiler| {
                let (begin, end) = stamp_slots(pass, total_passes);
                (begin.is_some() || end.is_some()).then_some(PassTimestamps {
                    query_set: &profiler.query_set,
                    begin,
                    end,
                })
            })
        };
        let mut pass_index = 0_usize;

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("GUST staged graph encoder"),
            });
        let mut staging_uploads = Vec::new();
        let mut pending = Vec::new();
        let mut transfers = Vec::new();
        let mut dispatches = 0;
        let mut indirect_dispatches = 0;
        let mut workgroups = 0_u64;
        let mut ordinal = 0_usize;

        for (index, node) in graph.nodes.iter().enumerate() {
            let throwaway = BindGroupSlot::default();
            match &node.kind {
                NodeKind::Upload { target, bytes, .. } => {
                    staging_uploads.extend(encode_upload(
                        &self.device,
                        &mut encoder,
                        target,
                        bytes,
                        "GUST staged graph upload",
                    ));
                    transfers.push(TransferRecord {
                        node: NodeId(index),
                        direction: TransferDirection::Upload,
                        bytes: bytes.len() as u64,
                    });
                }
                NodeKind::Dispatch(dispatch) => {
                    let (dispatch, slot) =
                        node_launch(&full, &mut ordinal, dispatch, &node.bind_group, &throwaway);
                    let list = match pre_prepared.as_mut() {
                        Some(all) => std::mem::take(&mut all[index]),
                        None => self.prepare_node(dispatch, slot)?,
                    };
                    for prepared in list {
                        prepared.encode(
                            &self.device,
                            &mut encoder,
                            "GUST staged graph pass",
                            stamps_of(pass_index),
                        )?;
                        pass_index += 1;
                        dispatches += 1;
                        workgroups += u64::from(prepared.workgroup_count());
                    }
                }
                NodeKind::DispatchIndirect { dispatch, args } => {
                    let (dispatch, slot) =
                        node_launch(&full, &mut ordinal, dispatch, &node.bind_group, &throwaway);
                    // Validation already fixed every binding length; the count is
                    // irrelevant to pipeline and bind-group preparation, and the workgroup count limit
                    // does not apply to it.
                    let placeholder = BufferDispatch::new(dispatch.kernel, 1, dispatch.bindings);
                    let list = match pre_prepared.as_mut() {
                        Some(all) => std::mem::take(&mut all[index]),
                        None => self.prepare_indirect(&placeholder, slot)?,
                    };
                    // A debug node (its `dispatch` is the extended one, the debug buffer its last binding) gets one check
                    // of the count before its pass (m15.indcheck); `run_indirect` and `dispatch_indirect` both come here.
                    // The check takes no timestamp and adds nothing to the report's counts.
                    let check = (dispatch.kernel.debug.is_some() && !list.is_empty()).then(|| {
                        let report = dispatch
                            .bindings
                            .last()
                            .expect("the debug buffer is the last binding");
                        self.prepare_indirect_check(args, 0, report)
                    });
                    if let Some(check) = &check {
                        self.record_indirect_check(&mut encoder, check);
                    }
                    for prepared in list {
                        encode_indirect_pass(
                            &mut encoder,
                            &prepared,
                            args,
                            0,
                            "GUST staged graph indirect compute pass",
                            stamps_of(pass_index),
                        );
                        pass_index += 1;
                        dispatches += 1;
                        indirect_dispatches += 1;
                    }
                }
                NodeKind::Readback { source, layout } => {
                    let byte_size = source.byte_len();
                    let staging = encode_readback_copy(
                        self,
                        &mut encoder,
                        source,
                        "GUST staged graph readback",
                    )?;
                    pending.push(PendingReadback {
                        node: NodeId(index),
                        layout: *layout,
                        bytes: byte_size,
                        staging,
                    });
                    transfers.push(TransferRecord {
                        node: NodeId(index),
                        direction: TransferDirection::Readback,
                        bytes: byte_size,
                    });
                }
            }
        }

        // The copies of the debug buffers come after the last node, so they see every pass. The frame takes the batch
        // number of the execution; an error above this line drops the lease set without one.
        let mut debug_frame = debug_set
            .as_ref()
            .map(|set| self.detached_debug_frame(Arc::clone(set)));
        if let Some(frame) = debug_frame.as_mut() {
            frame.record_copies(self, &mut encoder);
        }
        if let (Some(profiler), 1..) = (&profiler, total_passes) {
            encoder.resolve_query_set(&profiler.query_set, 0..2, &profiler.resolve_buffer, 0);
            encoder.copy_buffer_to_buffer(
                &profiler.resolve_buffer,
                0,
                &profiler.readback_buffer,
                0,
                TIMESTAMP_RESULT_BYTES,
            );
        }
        let submission = self.submit_counted([encoder.finish()]);
        let debug_frame = debug_frame.map(DetachedDebug::handed_over);
        // A staging buffer with a mapping requested never goes back to the pool unless it is recycled after the read.
        let receivers: Vec<_> = pending
            .iter_mut()
            .map(|readback| {
                let bytes = readback.bytes;
                readback.staging.as_mut().map(|staging| {
                    let (sender, receiver) = mpsc::channel();
                    staging.mark_mapped();
                    staging
                        .buffer()
                        .map_async(wgpu::MapMode::Read, 0..bytes, move |result| {
                            let _ = sender.send(result.map_err(|error| error.to_string()));
                        });
                    receiver
                })
            })
            .collect();
        self.wait_for_submission(submission.clone())?;
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| self.poll_failed(&error))?;
        let gpu_elapsed = match (&profiler, total_passes) {
            (Some(profiler), 1..) => Some(self.read_timestamp_duration(profiler, submission)?),
            _ => None,
        };
        drop(profiler);
        drop(staging_uploads);

        let mut readbacks = Vec::with_capacity(pending.len());
        for (readback, receiver) in pending.into_iter().zip(receivers) {
            let bytes = match (readback.staging, receiver) {
                (Some(staging), Some(receiver)) => {
                    recv_mapping(&receiver)?;
                    let view = staging
                        .buffer()
                        .get_mapped_range(0..readback.bytes)
                        .map_err(|error| Error::Map(error.to_string()))?;
                    let bytes = view.to_vec();
                    drop(view);
                    staging.recycle(true);
                    bytes
                }
                _ => Vec::new(),
            };
            readbacks.push((readback.node, readback.layout, bytes));
        }

        // The execution's own wait is over, so the debug buffers are read and decoded after it; the mapping of the debug
        // staging buffer is one more poll.
        if let Some(frame) = debug_frame {
            frame.collect_blocking(self)?;
        }

        let upload_bytes = transfers
            .iter()
            .filter(|transfer| transfer.direction == TransferDirection::Upload)
            .map(|transfer| transfer.bytes)
            .sum();
        let readback_bytes = transfers
            .iter()
            .filter(|transfer| transfer.direction == TransferDirection::Readback)
            .map(|transfer| transfer.bytes)
            .sum();
        Ok(GraphOutput {
            report: GraphReport {
                transfers,
                upload_bytes,
                readback_bytes,
                dispatches,
                indirect_dispatches,
                workgroups,
                derived_edges: graph.edge_count(true),
                declared_edges: graph.edge_count(false),
                resident_bytes: graph.resident_bytes(),
                host_elapsed: started.elapsed(),
                gpu_elapsed,
            },
            readbacks,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::stamp_slots;

    #[test]
    fn the_first_pass_stamps_the_beginning_and_the_last_the_end() {
        // One pass carries both slots.
        assert_eq!(stamp_slots(0, 1), (Some(0), Some(1)));
        // Two passes: the first begins, the last ends.
        assert_eq!(stamp_slots(0, 2), (Some(0), None));
        assert_eq!(stamp_slots(1, 2), (None, Some(1)));
        // Three passes: the middle one carries nothing.
        assert_eq!(stamp_slots(0, 3), (Some(0), None));
        assert_eq!(stamp_slots(1, 3), (None, None));
        assert_eq!(stamp_slots(2, 3), (None, Some(1)));
    }
}
