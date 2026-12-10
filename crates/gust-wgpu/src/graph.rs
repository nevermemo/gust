//! Staged execution graph: upload, dispatch, and readback nodes with explicit or
//! derived dependencies, executed as one ordered submission.
//!
//! This is the first bounded proof from `docs/EXECUTION_GRAPH.md`. The explicit
//! methods (`upload`, `dispatch`, `dispatch_indirect`, `readback`) take edges the
//! host declares; the typed methods (`write`, `run`, `run_indirect`, `read`)
//! derive them from the buffers and access modes the node touches. Either way
//! execution rejects a graph whose edges do not cover the buffer hazards its nodes
//! actually create, and runs nodes in insertion order.
//! Uploads are encoded as buffer copies so they stay ordered relative to the
//! dispatches around them; `Queue::write_buffer` would run before the whole
//! submission. A uniform is updated the same way ([`StagedGraph::write_uniform`]): the copy node is a write of the
//! uniform, so a dispatch that reads it, and a later update of it, are ordered around it.

use std::time::Duration;

use gust::{Access, Call, GpuPod, TypeLayout, pod_slice_as_bytes, target::GpuKernel};

use crate::{
    BindGroupSlot, BufferBinding, BufferDispatch, Error, GpuBuffer, GpuUniform, HeadlessDevice,
    Raw, pod_vec_from_bytes,
};

mod execute;
mod hazards;

/// Handle to one node of a [`StagedGraph`], in insertion order.
///
/// Every node-adding method returns one; pass it as a dependency or to [`GraphOutput::readback`]:
///
/// ```
/// use gust_wgpu::{GpuBufferAccess, HeadlessDevice, StagedGraph};
///
/// let device = HeadlessDevice::new()?;
/// let buffer = device.create_typed_buffer("values", &[0u32; 2], GpuBufferAccess::ReadWrite);
/// let values = [5u32, 6];
/// let mut graph = StagedGraph::new();
/// let first = graph.write(&buffer, &values);
/// let second = graph.read(&buffer);
/// assert_eq!((first.index(), second.index()), (0, 1));
/// assert_eq!(graph.dependency_indices(second), [first.index()]);
/// # Ok::<(), gust_wgpu::Error>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NodeId(usize);

impl NodeId {
    /// The node's position in insertion order.
    pub const fn index(self) -> usize {
        self.0
    }
}

/// The direction of a transfer between the host and the GPU.
///
/// The report of an executed graph tags each [`TransferRecord`] with one:
///
/// ```
/// use gust_wgpu::{GpuBufferAccess, HeadlessDevice, StagedGraph, TransferDirection};
///
/// let device = HeadlessDevice::new()?;
/// let buffer = device.create_typed_buffer("values", &[0u32; 2], GpuBufferAccess::ReadWrite);
/// let values = [5u32, 6];
/// let mut graph = StagedGraph::new();
/// graph.write(&buffer, &values);
/// graph.read(&buffer);
/// let report = device.execute_graph(&graph)?.report;
/// let directions: Vec<_> = report.transfers.iter().map(|record| record.direction).collect();
/// assert_eq!(directions, [TransferDirection::Upload, TransferDirection::Readback]);
/// # Ok::<(), gust_wgpu::Error>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransferDirection {
    /// Host data written to a GPU buffer.
    Upload,
    /// GPU buffer contents copied back to the host.
    Readback,
}

/// One host/GPU transfer performed by an executed graph.
///
/// Only the crate builds one; read the fields of [`GraphReport::transfers`]:
///
/// ```
/// use gust_wgpu::{GpuBufferAccess, HeadlessDevice, StagedGraph, TransferDirection};
///
/// let device = HeadlessDevice::new()?;
/// let buffer = device.create_typed_buffer("values", &[0u32; 4], GpuBufferAccess::ReadWrite);
/// let values = [1u32, 2, 3, 4];
/// let mut graph = StagedGraph::new();
/// let upload = graph.write(&buffer, &values);
/// let report = device.execute_graph(&graph)?.report;
/// let record = report.transfers[0];
/// assert_eq!(record.node, upload);
/// assert_eq!(record.direction, TransferDirection::Upload);
/// assert_eq!(record.bytes, 16);
/// # Ok::<(), gust_wgpu::Error>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct TransferRecord {
    /// The node that made the transfer.
    pub node: NodeId,
    /// Whether it uploaded or read back.
    pub direction: TransferDirection,
    /// The number of bytes moved.
    pub bytes: u64,
}

/// What an execution moved across the host boundary and what stayed resident.
///
/// `GraphOutput::report` holds one. A graph that uploads four `u32` values and reads them back moves 16 bytes each
/// way and runs no dispatch:
///
/// ```
/// use gust_wgpu::{GpuBufferAccess, HeadlessDevice, StagedGraph};
///
/// let device = HeadlessDevice::new()?;
/// let buffer = device.create_typed_buffer("values", &[0u32; 4], GpuBufferAccess::ReadWrite);
/// let values = [1u32, 2, 3, 4];
/// let mut graph = StagedGraph::new();
/// graph.write(&buffer, &values);
/// graph.read(&buffer);
/// let report = device.execute_graph(&graph)?.report;
/// assert_eq!((report.upload_bytes, report.readback_bytes), (16, 16));
/// assert_eq!(report.dispatches, 0);
/// assert_eq!(report.derived_edges, 1);
/// assert_eq!(report.declared_edges, 0);
/// # Ok::<(), gust_wgpu::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct GraphReport {
    /// Every transfer of the execution.
    pub transfers: Vec<TransferRecord>,
    /// The total number of bytes uploaded.
    pub upload_bytes: u64,
    /// The total number of bytes read back.
    pub readback_bytes: u64,
    /// Dispatch nodes that produced GPU work (zero-element dispatches are skipped).
    pub dispatches: usize,
    /// Dispatches whose workgroup count was read from a GPU buffer; the host
    /// never learned that count, so they are excluded from `workgroups`.
    pub indirect_dispatches: usize,
    /// The workgroups launched by dispatches whose count the host knew; indirect dispatches are not counted.
    pub workgroups: u64,
    /// Dependency edges the graph derived for typed nodes (`write`, `run`, `run_indirect`, `read`).
    pub derived_edges: usize,
    /// Distinct dependency edges the host declared on explicit nodes.
    pub declared_edges: usize,
    /// Bytes of buffers touched by dispatches but by no transfer in this execution.
    pub resident_bytes: u64,
    /// The host wall-clock time of the call (`execute_graph` or `execute_graph_timed`; for the latter it includes any
    /// wait for the device's timestamp profiler).
    pub host_elapsed: Duration,
    /// The GPU time of the graph's dispatch passes, first begin to last end, from
    /// [`HeadlessDevice::execute_graph_timed`] only. `None` from `execute_graph`, on an adapter without timestamp
    /// queries, and for a graph that ran no dispatch pass (only transfers, or only zero-element direct dispatches; an
    /// indirect dispatch always runs a pass, even with zero arguments, so it gives `Some`).
    pub gpu_elapsed: Option<Duration>,
}

enum NodeKind<'a> {
    Upload {
        target: BufferBinding<'a>,
        bytes: &'a [u8],
        element_count: usize,
    },
    Dispatch(BufferDispatch<'a>),
    /// Workgroup counts come from `args` on the GPU; no host element count exists.
    DispatchIndirect {
        dispatch: BufferDispatch<'a>,
        args: BufferBinding<'a>,
    },
    Readback {
        source: BufferBinding<'a>,
        layout: TypeLayout,
    },
}

struct Node<'a> {
    kind: NodeKind<'a>,
    dependencies: Vec<NodeId>,
    /// The graph computed `dependencies` from the buffers the node touches.
    derived: bool,
    /// The bind group of a dispatch node, kept from one execution to the next (unused by a transfer node).
    bind_group: BindGroupSlot,
}

fn upload_kind<'a, T: GpuPod>(buffer: &'a GpuBuffer<T>, values: &'a [T]) -> NodeKind<'a> {
    NodeKind::Upload {
        target: BufferBinding::new(buffer, Access::ReadWrite),
        bytes: pod_slice_as_bytes(values),
        element_count: values.len(),
    }
}

fn uniform_upload_kind<'a, T: GpuPod>(uniform: &'a GpuUniform<T>, value: &'a T) -> NodeKind<'a> {
    NodeKind::Upload {
        target: BufferBinding::new_uniform(uniform, Access::ReadWrite),
        bytes: pod_slice_as_bytes(std::slice::from_ref(value)),
        element_count: 1,
    }
}

fn indirect_kind<'a, T: GpuPod>(
    dispatch: BufferDispatch<'a>,
    args: &'a GpuBuffer<T>,
) -> NodeKind<'a> {
    NodeKind::DispatchIndirect {
        dispatch,
        args: BufferBinding::new(args, Access::ReadOnly),
    }
}

fn readback_kind<'a, T: GpuPod>(buffer: &'a GpuBuffer<T>) -> NodeKind<'a> {
    NodeKind::Readback {
        source: BufferBinding::new(buffer, Access::ReadOnly),
        layout: T::LAYOUT,
    }
}

/// An ordered set of execution nodes over resident typed buffers. Explicit nodes carry declared
/// edges; typed nodes carry edges the graph derives.
///
/// Build the graph with `write`, `run` and `read`, then run it with [`HeadlessDevice::execute_graph`]. Data that no
/// node reads back never leaves the GPU. This graph squares four numbers in two dispatches over one resident buffer
/// and moves only the input and the result across the host boundary:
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
///     let first = ops::square::call(4, &data);
///     let second = ops::square::call(4, &data);
///
///     let mut graph = StagedGraph::new();
///     let write = graph.write(&data, &input);
///     let one = graph.run(&first);
///     let two = graph.run(&second);
///     let read = graph.read(&data);
///     assert_eq!(graph.len(), 4);
///     assert_eq!(graph.dependency_indices(two), [one.index()]);
///     assert!(graph.dependency_indices(one).contains(&write.index()));
///
///     let output = device.execute_graph(&graph)?;
///     assert_eq!(output.readback::<f32>(read)?, [1.0, 16.0, 81.0, 256.0]);
///     assert_eq!(output.report.dispatches, 2);
///     Ok(())
/// }
/// ```
#[derive(Default)]
pub struct StagedGraph<'a> {
    nodes: Vec<Node<'a>>,
}

impl std::fmt::Debug for StagedGraph<'_> {
    /// The number of nodes.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StagedGraph")
            .field("nodes", &self.nodes.len())
            .finish()
    }
}

impl<'a> StagedGraph<'a> {
    /// An empty graph.
    pub fn new() -> Self {
        Self::default()
    }

    /// The number of nodes.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Whether the graph has no node.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Replace the complete contents of a resident buffer from host memory.
    pub fn upload<T: GpuPod>(
        &mut self,
        buffer: &'a GpuBuffer<T>,
        values: &'a [T],
        dependencies: &[NodeId],
    ) -> NodeId {
        self.push(upload_kind(buffer, values), dependencies)
    }

    /// Run one kernel over resident buffers.
    pub fn dispatch(&mut self, dispatch: BufferDispatch<'a>, dependencies: &[NodeId]) -> NodeId {
        self.push(NodeKind::Dispatch(dispatch), dependencies)
    }

    /// Run one kernel with workgroup counts read from `args` on the GPU.
    ///
    /// `dispatch.element_count` is ignored; every binding must opt in with
    /// `independent_length()` and be non-empty, and `args` must come from
    /// `HeadlessDevice::create_indirect_buffer`. The runtime cannot bound the
    /// count: with wgpu's default instance flags (`InstanceFlags::VALIDATION_INDIRECT_CALL`) wgpu
    /// silently zeroes a dispatch that exceeds the device's per-dimension workgroup limit on Vulkan
    /// (wgpu-core also needs `INDIRECT_EXECUTION` and `COMPUTE_SHADERS` downlevel support, which
    /// Vulkan adapters have), and without them the count is unvalidated, so the kernel that writes `args` must clamp.
    ///
    /// **The debug check (m15.indcheck, provisional, D344).** A node whose kernel has a debug descriptor
    /// (`KernelDescriptor::debug`, so only under `GUST_DEBUG=1`) is checked: one extra one-thread compute pass before the
    /// node's own reads the three count words and reports one `GUST-R0006` in the node's report
    /// (`DebugReport::launch_faults`) when any is above `limits().max_compute_workgroups_per_dimension` of the device,
    /// the emulated limit of `with_limits` included. The check only records; the launch runs as in release. A kernel with
    /// no debug descriptor (every build without `GUST_DEBUG=1`, a `debug = "off"` kernel with no `gpu_assert!` or
    /// `gpu_log!`, a kernel with no check site) is not checked, and the caller keeps the duty. The check pass takes no
    /// timestamp of its own and is not counted in the report's `dispatches`, `indirect_dispatches` or `workgroups`; in a
    /// timed graph the span of the stamped passes can include it where it sits between two of them.
    pub fn dispatch_indirect<T: GpuPod>(
        &mut self,
        dispatch: BufferDispatch<'a>,
        args: &'a GpuBuffer<T>,
        dependencies: &[NodeId],
    ) -> NodeId {
        self.push(indirect_kind(dispatch, args), dependencies)
    }

    /// Copy a resident read-write buffer back to host memory after execution.
    pub fn readback<T: GpuPod>(
        &mut self,
        buffer: &'a GpuBuffer<T>,
        dependencies: &[NodeId],
    ) -> NodeId {
        self.push(readback_kind(buffer), dependencies)
    }

    /// Typed twin of [`upload`](Self::upload): the edges are derived, not declared.
    pub fn write<T: GpuPod>(&mut self, buffer: &'a GpuBuffer<T>, values: &'a [T]) -> NodeId {
        self.push_derived(upload_kind(buffer, values))
    }

    /// Replace the value of a uniform, ordered with the dispatches around it, with derived edges.
    ///
    /// The value is copied from a staging buffer by a command in the graph's one command buffer, so a dispatch
    /// added before this node reads the old value and one added after it reads the new one. `Queue::write_buffer`
    /// would run before the whole submission and make every dispatch see the last value. The node counts as a write
    /// of the uniform for the edges: it waits for the earlier dispatches that read it and the later ones wait for it.
    /// `value` must outlive the graph, which records its bytes.
    pub fn write_uniform<T: GpuPod>(&mut self, uniform: &'a GpuUniform<T>, value: &'a T) -> NodeId {
        self.push_derived(uniform_upload_kind(uniform, value))
    }

    /// Typed twin of [`dispatch`](Self::dispatch): run a typed [`Call`], with derived edges. The call
    /// must outlive the graph, which records its bindings.
    pub fn run<'r: 'a, K: GpuKernel, const N: usize>(
        &mut self,
        call: &'a Call<'r, HeadlessDevice, K, N>,
    ) -> NodeId {
        self.push_derived(NodeKind::Dispatch(BufferDispatch::from(call)))
    }

    /// Typed twin of [`dispatch_indirect`](Self::dispatch_indirect): workgroup counts come from `args` on
    /// the GPU and the call's element count is ignored. Every argument of the call must be bound
    /// `Independent`; `args` is read, never written, by the dispatch.
    ///
    /// The runtime cannot bound the count: with wgpu's default instance flags
    /// (`InstanceFlags::VALIDATION_INDIRECT_CALL`) wgpu silently zeroes a dispatch that exceeds the
    /// per-dimension workgroup limit on Vulkan (wgpu-core also needs `INDIRECT_EXECUTION` and
    /// `COMPUTE_SHADERS` downlevel support, which Vulkan adapters have), and without them the count
    /// is unvalidated, so the kernel that writes `args` must clamp. wgpu checks the limits of the
    /// real device, so a limit lowered with `HeadlessDevice::with_limits` never applies to indirect
    /// counts; every other limit GUST checks still does.
    ///
    /// The debug check of [`dispatch_indirect`](Self::dispatch_indirect) covers this node too (m15.indcheck,
    /// provisional, D344): a kernel with a debug descriptor reports a count above the device's limit as `GUST-R0006`,
    /// measured against the emulated limit of `with_limits`; a kernel with none is not checked.
    pub fn run_indirect<'r: 'a, K: GpuKernel, const N: usize, A: GpuPod>(
        &mut self,
        call: &'a Call<'r, HeadlessDevice, K, N>,
        args: &'a GpuBuffer<A>,
    ) -> NodeId {
        self.push_derived(indirect_kind(BufferDispatch::from(call), args))
    }

    /// Typed twin of [`readback`](Self::readback), with derived edges.
    pub fn read<T: GpuPod>(&mut self, buffer: &'a GpuBuffer<T>) -> NodeId {
        self.push_derived(readback_kind(buffer))
    }

    /// The edges of `node`: declared for explicit nodes, derived for typed ones. Ascending for
    /// derived nodes; in declaration order for explicit ones.
    ///
    /// # Panics
    /// If `node` is not a node of this graph.
    pub fn dependencies(&self, node: NodeId) -> &[NodeId] {
        &self.nodes[node.0].dependencies
    }

    /// The edges of `node` as node indices (`NodeId::index`), in the order of
    /// [`dependencies`](Self::dependencies).
    ///
    /// # Panics
    /// If `node` is not a node of this graph.
    pub fn dependency_indices(&self, node: NodeId) -> Vec<usize> {
        self.dependencies(node)
            .iter()
            .map(|dependency| dependency.index())
            .collect()
    }

    /// Whether the graph derived the edges of `node` (a typed method built it).
    ///
    /// # Panics
    /// If `node` is not a node of this graph.
    pub fn is_derived(&self, node: NodeId) -> bool {
        self.nodes[node.0].derived
    }

    fn push(&mut self, kind: NodeKind<'a>, dependencies: &[NodeId]) -> NodeId {
        self.nodes.push(Node {
            kind,
            dependencies: dependencies.to_vec(),
            derived: false,
            bind_group: BindGroupSlot::default(),
        });
        NodeId(self.nodes.len() - 1)
    }

    fn push_derived(&mut self, kind: NodeKind<'a>) -> NodeId {
        let dependencies = self.derive_dependencies(&kind);
        self.nodes.push(Node {
            kind,
            dependencies,
            derived: true,
            bind_group: BindGroupSlot::default(),
        });
        NodeId(self.nodes.len() - 1)
    }

    /// Dependency edges recorded on derived (`true`) or explicit (`false`) nodes.
    /// Duplicate declarations of one edge count once.
    fn edge_count(&self, derived: bool) -> usize {
        self.nodes
            .iter()
            .filter(|node| node.derived == derived)
            .map(|node| {
                let mut unique: Vec<usize> = node.dependencies.iter().map(|id| id.0).collect();
                unique.sort_unstable();
                unique.dedup();
                unique.len()
            })
            .sum()
    }

    /// Whether any dispatch node runs a kernel built with `GUST_DEBUG=1` (one with a hidden debug buffer, m15.dbg2c).
    fn has_debug_kernel(&self) -> bool {
        self.nodes.iter().any(|node| match &node.kind {
            NodeKind::Dispatch(dispatch) | NodeKind::DispatchIndirect { dispatch, .. } => {
                dispatch.kernel.debug.is_some()
            }
            NodeKind::Upload { .. } | NodeKind::Readback { .. } => false,
        })
    }

    /// The dispatch of every dispatch node, in node order: what a debug kernel's report calls its `dispatch` index is
    /// the position in this list.
    fn dispatch_nodes(&self) -> Vec<BufferDispatch<'a>> {
        self.indexed_dispatches()
            .into_iter()
            .map(|(_, dispatch)| dispatch)
            .collect()
    }

    /// Every dispatch node as (its node index, its dispatch), in node order: the one filter [`dispatch_nodes`] and
    /// [`dispatch_node_indices`] both come from, so they cannot drift apart (m15.graphpos).
    fn indexed_dispatches(&self) -> Vec<(usize, BufferDispatch<'a>)> {
        self.nodes
            .iter()
            .enumerate()
            .filter_map(|(index, node)| match &node.kind {
                NodeKind::Dispatch(dispatch) | NodeKind::DispatchIndirect { dispatch, .. } => {
                    Some((index, *dispatch))
                }
                NodeKind::Upload { .. } | NodeKind::Readback { .. } => None,
            })
            .collect()
    }

    /// The index of the node of every dispatch node, in node order: the same positions as [`dispatch_nodes`], so a
    /// report's `dispatch` indexes this list to give the node it came from (m15.graphpos).
    fn dispatch_node_indices(&self) -> Vec<usize> {
        self.indexed_dispatches()
            .into_iter()
            .map(|(index, _)| index)
            .collect()
    }

    fn resident_bytes(&self) -> u64 {
        let transferred: Vec<Raw<'_>> = self
            .nodes
            .iter()
            .filter_map(|node| match &node.kind {
                NodeKind::Upload { target, .. } => Some(target.raw),
                NodeKind::Readback { source, .. } => Some(source.raw),
                NodeKind::Dispatch(_) | NodeKind::DispatchIndirect { .. } => None,
            })
            .collect();
        let mut seen: Vec<Raw<'_>> = Vec::new();
        let mut bytes = 0;
        for node in &self.nodes {
            let bindings = match &node.kind {
                NodeKind::Dispatch(dispatch) | NodeKind::DispatchIndirect { dispatch, .. } => {
                    dispatch.bindings
                }
                _ => continue,
            };
            for binding in bindings {
                if transferred.contains(&binding.raw) || seen.contains(&binding.raw) {
                    continue;
                }
                seen.push(binding.raw);
                bytes += binding.byte_len();
            }
        }
        bytes
    }
}

/// Readbacks and the transfer report of one executed graph.
///
/// [`HeadlessDevice::execute_graph`] returns one. Decode a readback by the node that made it, with the element type
/// of its buffer; another type is [`Error::GraphReadbackType`]:
///
/// ```
/// use gust_wgpu::{Error, GpuBufferAccess, HeadlessDevice, StagedGraph};
///
/// let device = HeadlessDevice::new()?;
/// let buffer = device.create_typed_buffer("values", &[0u32; 3], GpuBufferAccess::ReadWrite);
/// let values = [7u32, 8, 9];
/// let mut graph = StagedGraph::new();
/// graph.write(&buffer, &values);
/// let read = graph.read(&buffer);
/// let output = device.execute_graph(&graph)?;
/// assert_eq!(output.readback::<u32>(read)?, [7, 8, 9]);
/// assert!(matches!(output.readback::<f32>(read), Err(Error::GraphReadbackType { .. })));
/// assert_eq!(output.report.readback_bytes, 12);
/// # Ok::<(), Error>(())
/// ```
pub struct GraphOutput {
    /// What the execution moved and kept resident.
    pub report: GraphReport,
    readbacks: Vec<(NodeId, TypeLayout, Vec<u8>)>,
}

impl GraphOutput {
    /// Decode the readback produced by `node`; the element type must match the
    /// buffer the node was created from.
    pub fn readback<T: GpuPod>(&self, node: NodeId) -> Result<Vec<T>, Error> {
        let (_, layout, bytes) = self
            .readbacks
            .iter()
            .find(|(id, ..)| *id == node)
            .ok_or(Error::GraphUnknownReadback(node.0))?;
        if *layout != T::LAYOUT {
            return Err(Error::GraphReadbackType {
                expected: layout.name,
                actual: T::LAYOUT.name,
            });
        }
        pod_vec_from_bytes(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::StagedGraph;
    use crate::{GpuBufferAccess, HeadlessDevice};

    #[gust::gpu_module]
    mod ops {
        #[kernel(workgroup_size(64, 1, 1))]
        pub fn add_one(
            id: SV_DispatchThreadID,
            src: StructuredBuffer<uint>,
            mut dst: RWStructuredBuffer<uint>,
        ) {
            let i = id.x;
            if i < dst.len() && i < src.len() {
                dst[i] = src[i] + 1u32;
            }
        }
    }

    #[test]
    fn an_unchanged_node_keeps_its_bind_group_until_its_pipeline_is_replaced() {
        let device = HeadlessDevice::new().expect("Vulkan adapter required");
        let src = device.create_typed_buffer("src", &[1u32, 2, 3], GpuBufferAccess::ReadWrite);
        let dst = device.create_typed_buffer("dst", &[0u32; 3], GpuBufferAccess::ReadWrite);
        let call = ops::add_one::call(3, &src, &dst);
        let nothing = device.create_typed_buffer("nothing", &[0u32; 0], GpuBufferAccess::ReadWrite);
        let nowhere = device.create_typed_buffer("nowhere", &[0u32; 0], GpuBufferAccess::ReadWrite);
        let skipped = ops::add_one::call(0, &nothing, &nowhere);
        let mut graph = StagedGraph::new();
        graph.run(&call);
        graph.run(&skipped);
        assert!(graph.nodes[0].bind_group.kept_group().is_none());

        device.execute_graph(&graph).unwrap();
        let first = graph.nodes[0].bind_group.kept_group().expect("kept");
        assert_eq!(device.read_typed_buffer(&dst).unwrap(), [2, 3, 4]);
        // A node that launches nothing builds nothing to keep.
        assert!(graph.nodes[1].bind_group.kept_group().is_none());

        // The kept group still binds the live buffers: new contents give new results. A timed execution takes the same
        // group as an untimed one.
        device.write_typed_buffer(&src, &[10u32, 20, 30]).unwrap();
        device.execute_graph(&graph).unwrap();
        assert_eq!(
            graph.nodes[0].bind_group.kept_group().as_ref(),
            Some(&first)
        );
        assert_eq!(device.read_typed_buffer(&dst).unwrap(), [11, 21, 31]);
        device
            .write_typed_buffer(&src, &[100u32, 200, 300])
            .unwrap();
        device.execute_graph_timed(&graph).unwrap();
        assert_eq!(
            graph.nodes[0].bind_group.kept_group().as_ref(),
            Some(&first)
        );
        assert_eq!(device.read_typed_buffer(&dst).unwrap(), [101, 201, 301]);

        // A pipeline compiled again is another cache entry: the group is built for it and replaces the kept one.
        device.clear_pipeline_cache();
        device.write_typed_buffer(&src, &[4u32, 5, 6]).unwrap();
        device.execute_graph(&graph).unwrap();
        let rebuilt = graph.nodes[0].bind_group.kept_group().expect("kept");
        assert_ne!(rebuilt, first);
        assert_eq!(device.read_typed_buffer(&dst).unwrap(), [5, 6, 7]);
    }

    #[test]
    fn two_nodes_of_one_kernel_keep_a_bind_group_each() {
        // Guards a slot keyed by kernel instead of by node (node 2 would get node 1's group); it is not a reuse test.
        let device = HeadlessDevice::new().expect("Vulkan adapter required");
        let a = device.create_typed_buffer("a", &[1u32, 2], GpuBufferAccess::ReadWrite);
        let b = device.create_typed_buffer("b", &[0u32; 2], GpuBufferAccess::ReadWrite);
        let c = device.create_typed_buffer("c", &[0u32; 2], GpuBufferAccess::ReadWrite);
        let first = ops::add_one::call(2, &a, &b);
        let second = ops::add_one::call(2, &b, &c);
        let mut graph = StagedGraph::new();
        graph.run(&first);
        graph.run(&second);
        for _ in 0..2 {
            device.execute_graph(&graph).unwrap();
            assert_eq!(device.read_typed_buffer(&c).unwrap(), [3, 4]);
        }
        let groups: Vec<_> = graph
            .nodes
            .iter()
            .map(|node| node.bind_group.kept_group().expect("kept"))
            .collect();
        assert_ne!(groups[0], groups[1]);
    }
}
