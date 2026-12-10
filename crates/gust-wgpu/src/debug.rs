//! The host half of `GUST_DEBUG=1` (slices m14.g3a1, D240, and m14.assertbatch): the leased debug buffers of a batch.
//!
//! A kernel built with `GUST_DEBUG=1` that has a `gpu_assert!`, an indexed access or an integer division to check (m14.g3fault) carries `KernelDescriptor::debug` and one hidden
//! storage parameter (`__gust_debug`, the last). [`HeadlessDevice::submit_batch`] and [`HeadlessDevice::encode_batch`]
//! bind it: each debug dispatch of the batch gets its own small buffer from the pool with the header
//! [`gust::debug::header`] written. After the batch has run, the buffers are read back and decoded, and the reports are
//! kept on the device ([`HeadlessDevice::take_debug_launches`], [`HeadlessDevice::take_debug_reports`]): `submit_batch`
//! reads them after its own wait, `encode_batch` after the wait of the job its submission makes. Native only.
//!
//! A kernel with a `gpu_log!` (slice m14.g4log) leases the larger buffer of [`gust::debug::initial_words_with_logs`]
//! (the fault records and then [`gust::debug::LOG_CAPACITY`] log records) and the header
//! [`gust::debug::header_with_logs`]; its report carries the recorded log lines and the count of the dropped ones.
//!
//! A prepared batch (slice m14.prepdbg) leases its buffers once, at `prepare_batch`, and keeps them in a [`DebugSet`]
//! shared with every frame in flight. Each frame resets the headers with copies recorded in its own encoder before its
//! passes, and reads its own staging buffer after them, so overlapping frames cannot see each other's faults.

use std::collections::VecDeque;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use gust::debug::{DebugInfo, DebugLogSite, DebugReport};

use crate::{Error, GpuBuffer, HeadlessDevice};

#[cfg(not(target_arch = "wasm32"))]
use crate::{
    BufferBinding, BufferDispatch, Completion, EncodedJob, LostSlot, PendingMapping,
    PreparedDispatch, TypedReadback, WgpuJob, completion::blocking::block_on_mapping, pool::Fill,
};
#[cfg(not(target_arch = "wasm32"))]
use std::marker::PhantomData;
#[cfg(not(target_arch = "wasm32"))]
use wgpu::util::{BufferInitDescriptor, DeviceExt};

/// The report of one dispatch of a `GUST_DEBUG=1` batch, with its place in the device's history.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct DebugLaunch {
    /// Which debug batch of the device this was: a number taken, in the order of the calls, by each call of
    /// [`HeadlessDevice::submit_batch`], [`HeadlessDevice::encode_batch`], [`HeadlessDevice::encode_prepared`],
    /// [`HeadlessDevice::submit_prepared`], [`HeadlessDevice::submit_batch_read`],
    /// [`HeadlessDevice::encode_batch_read`], [`HeadlessDevice::encode_dispatch_indirect`],
    /// [`HeadlessDevice::dispatch_batch_timed`], [`HeadlessDevice::execute_graph`] or
    /// [`HeadlessDevice::execute_graph_timed`] whose batch or graph includes a debug kernel and passes validation,
    /// counted from 0 on each device (each frame of a prepared batch and each execution of a graph takes one). The
    /// numbers increase but can skip: a call that fails after validation, and an encoding that is never submitted,
    /// still use one up.
    pub batch: u64,
    /// The index of the dispatch in the slice given to `submit_batch`, `encode_batch`, `prepare_batch`,
    /// `submit_batch_read`, `encode_batch_read` or `dispatch_batch_timed` (0 for `encode_dispatch_indirect`). For a
    /// staged graph, the position of the node among the graph's dispatch nodes, counting those with no debug kernel; the
    /// graph's [`node`](Self::node) names the node itself.
    pub dispatch: usize,
    /// The number of the `gpu_batch!` frame that ran the dispatch, counted from 1 on each batch (`FrameRun`'s own
    /// number); `None` for every other source of reports (`submit_batch`, `encode_batch`, a graph, ...). Unlike
    /// [`batch`](Self::batch), which counts debug batches on the device (one number per call or frame that has a debug
    /// kernel, shared by its launches), it is the batch's own count, so the
    /// batches of one program that run once per program frame agree on it (m15.dbgnames; provisional, D344).
    pub frame: Option<u64>,
    /// The graph node that ran the dispatch, as the `index()` of the `NodeId` that `StagedGraph::run`, `dispatch` and
    /// the other node methods returned (the node's position in insertion order, which is the order the graph runs in,
    /// so a transfer node before it counts): `Some` for the reports of an executed `StagedGraph`, `None` for every
    /// other source of reports. Unlike [`dispatch`](Self::dispatch), which counts dispatch nodes only, it names the
    /// node itself (m15.graphpos; provisional, D344). A plain index because `StagedGraph` is native only and this type is not.
    pub node: Option<usize>,
    /// What the dispatch reported; its `kernel` names the kernel. The kernel of a fused pair of a `gpu_batch!` is
    /// `fused(first+second)`, a space and the generated `module::name`, whose module is a hash.
    pub report: DebugReport,
}

impl DebugLaunch {
    /// `batch B, dispatch D`, with `node N, ` before the dispatch for a graph's report (the cap's stderr line).
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    fn position(&self) -> String {
        self.node.map_or_else(
            || format!("batch {}, dispatch {}", self.batch, self.dispatch),
            |node| {
                format!(
                    "batch {}, node {node}, dispatch {}",
                    self.batch, self.dispatch
                )
            },
        )
    }
}

impl fmt::Display for DebugLaunch {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(out, "batch {}, ", self.batch)?;
        if let Some(frame) = self.frame {
            write!(out, "frame {frame}, ")?;
        }
        if let Some(node) = self.node {
            write!(out, "node {node}, ")?;
        }
        write!(out, "dispatch {}: {}", self.dispatch, self.report)
    }
}

/// How many untaken reports a device keeps (provisional, D344): the oldest ones past it are dropped, never the ones of
/// the batch being read. One report is one debug dispatch, clean or not.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) const REPORT_LIMIT: usize = 4096;

/// The device's record of its debug launches: a handle to shared state, so the future of a frame's completion (which
/// has no lifetime, and cannot borrow the device) can keep the record it pushes its reports to (m15.dbg2b).
#[derive(Default)]
pub(crate) struct DebugState(Arc<DebugInner>);

impl std::ops::Deref for DebugState {
    type Target = DebugInner;

    fn deref(&self) -> &DebugInner {
        &self.0
    }
}

/// What a device's debug record holds.
#[derive(Default)]
pub(crate) struct DebugInner {
    /// The reports not yet taken, oldest first, at most [`REPORT_LIMIT`] (apart from one batch that is longer).
    pub(crate) launches: std::sync::Mutex<VecDeque<DebugLaunch>>,
    /// How many debug batches this device has submitted or encoded.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) batches: AtomicU64,
    /// How many untaken reports were dropped to keep the list within [`REPORT_LIMIT`].
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    dropped: AtomicU64,
    /// The one stderr line about a dropped report that held a fault or log lines was printed.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    warned: AtomicBool,
    /// The pipeline of the indirect count check pass, made on the first debug indirect launch (m15.indcheck).
    #[cfg(not(target_arch = "wasm32"))]
    check_pipeline: std::sync::OnceLock<IndirectCheckPipeline>,
}

impl DebugInner {
    /// Keeps the reports of one batch, in one locked pass, so the reports of two batches read at once are never mixed
    /// and a later push cannot drop what this one just added. Past [`REPORT_LIMIT`] the oldest report of another batch
    /// goes, so every report of the batch being read stays; the first dropped report that holds a fault or log lines
    /// prints one line to stderr. Every report of `launches` has the number `batch`.
    #[cfg(not(target_arch = "wasm32"))]
    fn push_batch(&self, batch: u64, launches: Vec<DebugLaunch>) {
        let mut list = self
            .launches
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        list.extend(launches);
        while list.len() > REPORT_LIMIT {
            let Some(at) = list.iter().position(|kept| kept.batch != batch) else {
                break;
            };
            let Some(old) = list.remove(at) else {
                break;
            };
            self.dropped.fetch_add(1, Ordering::Relaxed);
            if (!old.report.is_clean() || old.report.has_logs())
                && !self.warned.swap(true, Ordering::Relaxed)
            {
                eprintln!(
                    "GUST_DEBUG: the device keeps {REPORT_LIMIT} untaken reports and dropped the oldest, which held a fault or log lines ({}); take them with take_debug_launches, count the dropped with debug_reports_dropped",
                    old.position()
                );
            }
        }
    }
}

impl HeadlessDevice {
    /// The reports of the `GUST_DEBUG=1` dispatches this device has finished since the last call, oldest first: one
    /// per dispatch of a kernel with a `gpu_assert!`, a `gpu_log!` or automatic checks, clean or not, each with the index
    /// of its dispatch and the number of its batch ([`DebugLaunch`]). The list is emptied.
    ///
    /// # Order
    ///
    /// The list is in the order the reports were **read**, not the order of the calls. A batch run by
    /// [`submit_batch`](Self::submit_batch) reads when that call returns. A batch recorded by
    /// [`encode_batch`](Self::encode_batch) or [`encode_prepared`](Self::encode_prepared) reads when the
    /// [`WgpuJob`](crate::WgpuJob) of its submission is waited for with [`wait`](crate::WgpuJob::wait), or when
    /// [`wait_timeout`](crate::WgpuJob::wait_timeout) returns `Complete`; [`submit_prepared`](Self::submit_prepared)
    /// reads when it returns, like `submit_batch`; so two jobs waited in the opposite order of their `encode_batch` calls list their reports in that
    /// opposite order. The `batch` field says which call a report belongs to. Within one batch the reports are in
    /// dispatch order. A read-back batch ([`submit_batch_read`](Self::submit_batch_read),
    /// [`encode_batch_read`](Self::encode_batch_read)) reads in [`PendingRead::wait`](crate::PendingRead::wait) or
    /// [`finish`](crate::PendingRead::finish), after the values; [`encode_dispatch_indirect`](Self::encode_dispatch_indirect)
    /// reads at the job's wait like `encode_batch`; [`dispatch_batch_timed`](Self::dispatch_batch_timed) reads before it
    /// returns. A job dropped without a wait loses its reports (the drop prints one line to stderr), and a read
    /// that fails partway drops the reports it had not yet read. The reports of one batch are kept together, in one step.
    ///
    /// # The list is bounded
    ///
    /// The device keeps at most 4096 untaken reports. A report that would make the list longer drops the oldest report
    /// of an earlier batch, so a program that never takes its reports does not grow the list without limit; the reports
    /// of the batch being read are never dropped, so one batch of more than 4096 debug dispatches keeps all of them.
    /// [`debug_reports_dropped`](Self::debug_reports_dropped) counts what was dropped, and the first dropped report that
    /// held a fault or log lines prints one line to stderr. Provisional (D344).
    pub fn take_debug_launches(&self) -> Vec<DebugLaunch> {
        Vec::from(std::mem::take(
            &mut *self
                .debug
                .launches
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        ))
    }

    /// How many untaken debug reports this device has dropped, in all, to keep its list within 4096
    /// ([`take_debug_launches`](Self::take_debug_launches)). Provisional (D344).
    pub fn debug_reports_dropped(&self) -> u64 {
        self.debug.dropped.load(Ordering::Relaxed)
    }

    /// [`take_debug_launches`](Self::take_debug_launches) without the places: the reports alone, oldest first. The list
    /// is the same one, so a call of either empties it.
    pub fn take_debug_reports(&self) -> Vec<DebugReport> {
        self.take_debug_launches()
            .into_iter()
            .map(|launch| launch.report)
            .collect()
    }
}

impl HeadlessDevice {
    /// A frame of `set` without the borrow of the device: takes the next batch number of the device. The frame holds the
    /// set, so the buffers stay out of the pool until it is read or dropped.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn detached_debug_frame(&self, set: Arc<DebugSet>) -> DetachedDebug {
        let mut frame = self.detached_debug_empty();
        frame.parts.push(StageDebug { set, first: 0 });
        frame
    }

    /// A frame with no stage yet (m15.dbg2b): takes the next batch number of the device, and the stages of the frame are
    /// added as they are recorded ([`DetachedDebug::add_stage`]).
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn detached_debug_empty(&self) -> DetachedDebug {
        DetachedDebug {
            batch: self.debug.batches.fetch_add(1, Ordering::Relaxed),
            parts: Vec::new(),
            frame: None,
            staging: None,
            handed_over: false,
            read: false,
        }
    }

    /// What a read of a detached frame needs of this device, owned, so that a future with no lifetime can hold it.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn debug_handles(&self) -> DebugHandles {
        DebugHandles {
            device: self.device.clone(),
            lost: self.lost.clone(),
            state: Arc::clone(&self.debug.0),
        }
    }
}

/// What a read of a [`DetachedDebug`] needs of its device (m15.dbg2b): the wgpu device to poll, the record of its loss,
/// and the list the reports are kept on. All owned, so the future of a frame's completion can carry it.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone)]
pub(crate) struct DebugHandles {
    device: wgpu::Device,
    lost: LostSlot,
    state: Arc<DebugInner>,
}

/// The leased buffers a stage of a batch holds (m15.dbg2b), and where its first dispatch sits.
///
/// A stage made with a debug kernel keeps one of these per set it leased, sealed once. A frame that records the stage
/// takes the set for its own [`DetachedDebug`], with `first` made the index of the stage's first dispatch among the
/// dispatches the frame recorded, so a report names the dispatch of the frame.
#[derive(Clone)]
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) struct StageDebug {
    pub(crate) set: Arc<DebugSet>,
    /// The index of the first dispatch of the set: within its stage as sealed, and within the frame once a frame took it.
    pub(crate) first: usize,
}

/// One dispatch's leased buffer and what is needed to decode it.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
struct DebugLease {
    dispatch: usize,
    kernel: String,
    info: &'static DebugInfo,
    /// The kernel's `gpu_log!` sites (`KernelDescriptor::debug_logs`). A kernel with any has the larger buffer, with the
    /// log region and a header that names its capacity (m14.g4log).
    logs: &'static [DebugLogSite],
    buffer: GpuBuffer<u32>,
}

/// The leased debug buffers of one batch. A one-shot batch (`submit_batch`, `encode_batch`) makes one for the call; a
/// prepared batch makes one at `prepare_batch` and shares it, by `Arc`, with every frame in flight, so the buffers go
/// back to the pool only after the last of them is gone.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) struct DebugSet {
    leases: Vec<DebugLease>,
    /// The constant header each frame of a prepared batch copies over every lease without a log region before its
    /// passes; `None` for a one-shot batch (whose leases start with the header written) and for a prepared batch with no
    /// such lease.
    header: Option<GpuBuffer<u32>>,
    /// The same for the leases of kernels with a `gpu_log!`: [`gust::debug::header_with_logs`], whose word 2 is the log
    /// capacity (m14.g4log). `None` unless a prepared batch has such a lease.
    log_header: Option<GpuBuffer<u32>>,
    /// Set when a frame was dropped before its submission: the caller's encoder may still bind the buffers, so the
    /// last owner retires them (`PoolStats::retired`) instead of returning them to the pool.
    retire_on_drop: AtomicBool,
    /// The name the reports of the set put in front of the kernel's own (m15.dbgnames): `fused(first+second)`.
    label: std::sync::OnceLock<String>,
    /// For a graph's set, the index of the node of each dispatch node, in dispatch order (m15.graphpos); empty for every
    /// other set, whose reports name no node.
    nodes: Vec<usize>,
}

#[cfg(not(target_arch = "wasm32"))]
impl DebugSet {
    /// The leases of the set and their bytes: what a read-back buffer of the set holds (m15.dbgbig).
    pub(crate) fn readback_totals(&self) -> (usize, u64) {
        let bytes = self
            .leases
            .iter()
            .map(|lease| lease.buffer.len as u64 * size_of::<u32>() as u64)
            .sum();
        (self.leases.len(), bytes)
    }

    /// For each dispatch of `dispatches` with a debug kernel, its bindings with the lease of the set appended as the
    /// last one (the dispatches without one: `None`). The leases are taken in order.
    pub(crate) fn extended_bindings<'a>(
        &'a self,
        dispatches: &[BufferDispatch<'a>],
    ) -> Vec<Option<Vec<BufferBinding<'a>>>> {
        let mut next = self.leases.iter();
        dispatches
            .iter()
            .map(|request| {
                request.kernel.debug.map(|_| {
                    let lease = next.next().expect("one lease per debug dispatch");
                    let mut bindings = request.bindings.to_vec();
                    bindings.push(
                        BufferBinding::read_write(&lease.buffer)
                            .independent_length()
                            .hidden_debug(),
                    );
                    bindings
                })
            })
            .collect()
    }

    /// `dispatches` with the bindings of `extended` ([`extended_bindings`](Self::extended_bindings)) where there are
    /// some.
    pub(crate) fn extended_dispatches<'a>(
        dispatches: &[BufferDispatch<'a>],
        extended: &'a [Option<Vec<BufferBinding<'a>>>],
    ) -> Vec<BufferDispatch<'a>> {
        dispatches
            .iter()
            .zip(extended)
            .map(|(request, bindings)| match bindings {
                Some(bindings) => {
                    BufferDispatch::new_extent(request.kernel, request.extent(), bindings)
                        .with_samplers(request.samplers())
                }
                None => *request,
            })
            .collect()
    }
}

impl DebugSet {
    /// Records the node index of each dispatch of the set, so its reports name the node (m15.graphpos).
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn with_nodes(mut self, nodes: Vec<usize>) -> Self {
        self.nodes = nodes;
        self
    }

    /// Names the set for its reports (the first name stays): see `BatchDevice::label_stage`.
    pub(crate) fn set_label(&self, label: &str) {
        let _ = self.label.set(label.to_owned());
        debug_assert_eq!(
            self.label.get().map(String::as_str),
            Some(label),
            "a stage set is labelled once, with one label"
        );
    }
}

impl Drop for DebugSet {
    fn drop(&mut self) {
        if *self.retire_on_drop.get_mut() {
            for lease in &mut self.leases {
                lease.buffer.retire_lease();
            }
            for header in [&mut self.header, &mut self.log_header]
                .into_iter()
                .flatten()
            {
                header.retire_lease();
            }
        }
    }
}

/// The debug buffers of one frame of a batch, waiting to be read after the frame has run. Holding the set keeps the
/// pool from handing the buffers out again before then.
///
/// Until the frame is handed over to a submission (`handed_over`: `EncodedJob::submitted`, or the read of
/// `submit_batch`), the caller's encoder may still bind the buffers and nothing says when it runs, so dropping the
/// value before that flags the shared set, which retires the buffers (`PoolStats::retired`) when its last owner goes
/// (the batch itself, for a prepared batch) instead of returning them to the pool, where another lease could alias
/// them. After the hand over the work is submitted, and dropping unread buffers returns them.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) struct PendingDebug<'device> {
    device: &'device HeadlessDevice,
    inner: DetachedDebug,
}

impl PendingDebug<'_> {
    /// This value, after the submission that carries its batch was made.
    pub(crate) const fn handed_over(mut self) -> Self {
        self.inner.handed_over = true;
        self
    }
}

/// [`PendingDebug`] without the borrow of the device (m15.dbg2a): the same set, staging buffer, batch number and flags,
/// so it can travel in a value that has no lifetime ([`PendingRead`](crate::PendingRead),
/// [`EncodedRead`](crate::EncodedRead)) and be read by a later call that has the device. Its drop rules are those of
/// [`PendingDebug`]: one stderr line when unread, and retirement of the buffers when dropped before the hand over.
///
/// It holds only owned handles and an `Arc`, so it adds nothing to the auto traits of the values that carry it.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) struct DetachedDebug {
    batch: u64,
    /// The sets of the frame, in dispatch order: one for a batch of one call, one per debug stage for a frame of a
    /// `gpu_batch!` (m15.dbg2b). Their copies share the one staging buffer, in this order.
    parts: Vec<StageDebug>,
    /// The number of the `gpu_batch!` frame (`DebugLaunch::frame`); `None` for any other batch.
    pub(crate) frame: Option<u64>,
    /// The one staging buffer of the frame's copies, once they were recorded.
    staging: Option<wgpu::Buffer>,
    handed_over: bool,
    /// The reports were taken (or the read was given up): nothing is lost on drop.
    read: bool,
}

impl DetachedDebug {
    /// This value, after the submission that carries its batch was made.
    pub(crate) const fn handed_over(mut self) -> Self {
        self.handed_over = true;
        self
    }

    /// Gives the buffers back to the pool without a line: for a call that failed before anything it recorded could run
    /// (its encoder is its own and is dropped).
    pub(crate) fn abandon(mut self) {
        self.read = true;
    }

    /// Gives the buffers up without reading them and without a line, retiring them (they leave the pool when their last
    /// owner goes): for a frame whose caller's encoder did not run, which the caller may still submit.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn retire_silently(mut self) {
        for part in &self.parts {
            part.set.retire_on_drop.store(true, Ordering::Relaxed);
        }
        self.read = true;
    }

    /// How many buffers the frame will read.
    fn lease_count(&self) -> usize {
        self.parts.iter().map(|part| part.set.leases.len()).sum()
    }
}

impl Drop for DetachedDebug {
    fn drop(&mut self) {
        let leases = self.lease_count();
        if self.read || leases == 0 {
            return;
        }
        eprintln!("{leases} GUST_DEBUG reports dropped unread");
        if !self.handed_over {
            for part in &self.parts {
                part.set.retire_on_drop.store(true, Ordering::Relaxed);
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl PendingDebug<'_> {
    /// [`DetachedDebug::record_copies`] on this frame's device.
    pub(crate) fn record_copies(&mut self, encoder: &mut wgpu::CommandEncoder) {
        self.inner.record_copies(self.device, encoder);
    }

    /// [`DetachedDebug::record_resets`].
    pub(crate) fn record_resets(&self, encoder: &mut wgpu::CommandEncoder) {
        self.inner.record_resets(encoder);
    }

    /// Reads and decodes every buffer on this frame's device ([`DetachedDebug::collect_blocking`]).
    pub(crate) fn collect(self) -> Result<(), Error> {
        self.inner.collect_blocking(self.device)
    }
}

/// A requested read of the debug buffers and the submission that made its copies, when the read made one itself.
#[cfg(not(target_arch = "wasm32"))]
type StartedRead = (TypedReadback<u32>, Option<wgpu::SubmissionIndex>);

#[cfg(not(target_arch = "wasm32"))]
impl DetachedDebug {
    /// The buffers the frame will read and the bytes of its one read-back buffer (m15.dbgbig).
    pub(crate) fn readback_totals(&self) -> (usize, u64) {
        self.parts.iter().fold((0, 0), |(count, bytes), part| {
            let (set_count, set_bytes) = part.set.readback_totals();
            (count + set_count, bytes + set_bytes)
        })
    }

    /// Records into `encoder` one copy per lease into one staging buffer, each lease at its own offset, in dispatch
    /// order. The staging buffer is kept for the read, which maps it once. The encoder must be submitted after the
    /// batch's passes were recorded into it.
    pub(crate) fn record_copies(
        &mut self,
        device: &HeadlessDevice,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        if self.lease_count() == 0 {
            return;
        }
        let leases = || self.parts.iter().flat_map(|part| part.set.leases.iter());
        // The size is the one the up-front check judged (`check_readback_size`), from the same sum.
        let (_, total) = self.readback_totals();
        let staging = device.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("GUST debug readback"),
            size: total,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut offset = 0;
        for lease in leases() {
            let bytes = lease.buffer.len as u64 * size_of::<u32>() as u64;
            encoder.copy_buffer_to_buffer(&lease.buffer.raw, 0, &staging, offset, bytes);
            offset += bytes;
        }
        self.staging = Some(staging);
    }

    /// Adds a stage's set to the frame (m15.dbg2b) and records into `encoder` the copies that reset its headers, which
    /// must go in before the passes of the stage. `first` is the index of the stage's first dispatch among the
    /// dispatches the frame records; `part.first` (the place of the set within its stage) is added to it.
    pub(crate) fn add_stage(
        &mut self,
        part: &StageDebug,
        first: usize,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        Self::record_resets_of(&part.set, encoder);
        self.parts.push(StageDebug {
            set: Arc::clone(&part.set),
            first: first + part.first,
        });
    }

    /// Records into `encoder`, before the batch's passes, one copy of the constant header over every lease of a
    /// prepared batch, so a frame starts clean whatever the frame before it left (a copy in the frame's own encoder is
    /// ordered with its passes; a queue write would run at the start of the next submission, before every frame of
    /// it). Nothing for a one-shot batch, whose buffers were written when leased.
    pub(crate) fn record_resets(&self, encoder: &mut wgpu::CommandEncoder) {
        for part in &self.parts {
            Self::record_resets_of(&part.set, encoder);
        }
    }

    /// The copies of [`record_resets`](Self::record_resets) for one set.
    fn record_resets_of(set: &DebugSet, encoder: &mut wgpu::CommandEncoder) {
        // Each lease takes the header of its own kind: only the header is copied, so the records of an earlier frame stay
        // in the buffer past the cursors, which a decode never reads.
        for lease in &set.leases {
            let header = if lease.logs.is_empty() {
                &set.header
            } else {
                &set.log_header
            };
            let Some(header) = header else {
                continue;
            };
            let bytes = header.len as u64 * size_of::<u32>() as u64;
            encoder.copy_buffer_to_buffer(&header.raw, 0, &lease.buffer.raw, 0, bytes);
        }
    }

    /// Reads and decodes every buffer, and keeps the reports on the device in dispatch order. Call it after the
    /// batch's submission has completed. A batch that recorded no pass has no copies in a submission, so the copies
    /// are made here in a submission of their own. The frame counts as read once it is decoded, so a read that fails
    /// before that still returns the leases to the pool but prints the "dropped unread" line; the reports not yet read
    /// are lost.
    ///
    /// The wait is scoped to the copy (m15.collectwait): when this call submitted the copies it waits for that
    /// submission only, and when they were recorded with the frame the caller has waited for that submission already,
    /// so the read polls for its own mapping and nothing else. It never waits for later work on the device.
    pub(crate) fn collect_blocking(mut self, device: &HeadlessDevice) -> Result<(), Error> {
        let Some((readback, own_submission)) = self.start_read(device)? else {
            return Ok(());
        };
        self.read_blocking(device, readback, own_submission)
    }

    /// The second half of [`collect_blocking`](Self::collect_blocking): waits for `own_submission` when there is one,
    /// then polls for the mapping and keeps the reports.
    fn read_blocking(
        &mut self,
        device: &HeadlessDevice,
        readback: TypedReadback<u32>,
        own_submission: Option<wgpu::SubmissionIndex>,
    ) -> Result<(), Error> {
        if let Some(submission) = own_submission {
            device.wait_for_submission(submission)?;
        }
        let all_words = block_on_mapping(readback.finish(&device.device))?;
        self.keep(&device.debug, &all_words)
    }

    /// [`collect_blocking`](Self::collect_blocking) as a future, for [`PendingRead::finish`](crate::PendingRead::finish):
    /// every poll polls the device once and nothing blocks. The reads of the two forms are the same.
    pub(crate) async fn collect_async(mut self, device: &HeadlessDevice) -> Result<(), Error> {
        let Some((readback, _)) = self.start_read(device)? else {
            return Ok(());
        };
        let all_words = readback.finish(&device.device).await?;
        self.keep(&device.debug, &all_words)
    }

    /// [`collect_blocking`](Self::collect_blocking) for a frame whose copies were recorded with it (m15.dbg2b), with
    /// the handles of its device instead of a borrow of the device. Call it after the frame's own submission has
    /// finished: it then polls for its own mapping only (`block_on_mapping`) and does not wait for the device's other
    /// work, so a wait on one frame does not also wait for the frames submitted after it (m15.dbg2bcost).
    /// [`collect_blocking`](Self::collect_blocking) is scoped the same way since m15.collectwait.
    pub(crate) fn collect_recorded_blocking(mut self, handles: &DebugHandles) -> Result<(), Error> {
        let Some(readback) = self.map_recorded(&handles.lost) else {
            return Ok(());
        };
        let all_words = block_on_mapping(readback.finish(&handles.device))?;
        self.keep(&handles.state, &all_words)
    }

    /// [`collect_async`](Self::collect_async) for a frame whose copies were recorded with it (m15.dbg2b): the future owns
    /// its handles, so it has no lifetime.
    pub(crate) async fn collect_recorded_async(
        mut self,
        handles: DebugHandles,
    ) -> Result<(), Error> {
        let Some(readback) = self.map_recorded(&handles.lost) else {
            return Ok(());
        };
        let all_words = readback.finish(&handles.device).await?;
        self.keep(&handles.state, &all_words)
    }

    /// The first half of a read: makes the copies when the batch recorded none, takes the staging buffer, counts the
    /// frame as read and requests the mapping. `None` when there is nothing to read. The index is that of the
    /// submission this call made for the copies, `None` when they were recorded with the frame.
    fn start_read(&mut self, device: &HeadlessDevice) -> Result<Option<StartedRead>, Error> {
        self.handed_over = true;
        if self.lease_count() == 0 {
            return Ok(None);
        }
        let mut own_submission = None;
        if self.staging.is_none() {
            let mut encoder =
                device
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("GUST debug readback encoder"),
                    });
            self.record_copies(device, &mut encoder);
            own_submission = Some(device.submit_counted([encoder.finish()]));
        }
        Ok(self
            .map_recorded(&device.lost)
            .map(|readback| (readback, own_submission)))
    }

    /// Takes the staging buffer the copies were recorded into, hands the frame over and requests the mapping. The frame
    /// counts as read only once it is decoded ([`keep`](Self::keep)), so a read that is dropped or fails midway prints
    /// the "dropped unread" line. `None` when no copy was recorded (nothing to read).
    fn map_recorded(&mut self, lost: &LostSlot) -> Option<TypedReadback<u32>> {
        self.handed_over = true;
        let staging = self.staging.take()?;
        let mapped = Completion::new();
        let callback = mapped.clone();
        staging.map_async(wgpu::MapMode::Read, .., move |result| {
            let _ = callback.complete(result.map_err(|error| error.to_string()));
        });
        Some(TypedReadback::<u32> {
            mapping: Some(PendingMapping {
                readback: staging,
                mapped,
            }),
            element: PhantomData,
            lost: lost.clone(),
        })
    }

    /// The second half of a read: decodes every lease from `all_words` and keeps the reports on `state`, in dispatch
    /// order, in one locked pass. A report that fails to decode drops the ones after it; the ones before it are kept.
    fn keep(&mut self, state: &DebugInner, all_words: &[u32]) -> Result<(), Error> {
        self.read = true;
        let mut rest = all_words;
        let mut decoded = Vec::with_capacity(self.lease_count());
        let mut failure = None;
        'parts: for part in &self.parts {
            for lease in &part.set.leases {
                let (words, tail) = rest.split_at(lease.buffer.len);
                rest = tail;
                let kernel = part.set.label.get().map_or_else(
                    || lease.kernel.clone(),
                    |label| format!("{label} {}", lease.kernel),
                );
                match gust::debug::decode_with_logs(&kernel, lease.info, lease.logs, words) {
                    Ok(report) => decoded.push(DebugLaunch {
                        batch: self.batch,
                        dispatch: part.first + lease.dispatch,
                        frame: self.frame,
                        node: part.set.nodes.get(lease.dispatch).copied(),
                        report,
                    }),
                    Err(error) => {
                        failure = Some(Error::DebugReadback(error));
                        break 'parts;
                    }
                }
            }
        }
        state.push_batch(self.batch, decoded);
        failure.map_or(Ok(()), Err)
    }
}

/// The debug reports of one frame of a batch, shared by every clone of the frame's submission (m15.dbg2b): the first
/// waiter reads and decodes them, and a waiter that comes while that read is going waits until it ends. A frame's
/// reports are read once.
///
/// The submission is `Clone`, so the state is shared. A blocking waiter parks on a condition variable and an async
/// waiter registers its waker; both are released when the read ends, whether it succeeded, failed or its future was
/// dropped. Only the waiter that reads gets the error of a failed read, as for a job (D355).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct FrameDebug {
    state: std::sync::Mutex<Collect>,
    ended: std::sync::Condvar,
}

#[cfg(not(target_arch = "wasm32"))]
enum Collect {
    /// Nobody has read yet.
    Waiting(DetachedDebug),
    /// A waiter is reading; the async waiters that came meanwhile are woken when it ends.
    Reading(Vec<std::task::Waker>),
    /// The read ended.
    Done,
}

/// Ends the read when it goes out of scope, however it ends (a panic and a dropped future included).
#[cfg(not(target_arch = "wasm32"))]
struct EndRead<'a>(&'a FrameDebug);

#[cfg(not(target_arch = "wasm32"))]
impl Drop for EndRead<'_> {
    fn drop(&mut self) {
        self.0.finish();
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl FrameDebug {
    /// The reports of a frame that was submitted.
    pub(crate) fn new(frame: DetachedDebug) -> Self {
        Self {
            state: std::sync::Mutex::new(Collect::Waiting(frame.handed_over())),
            ended: std::sync::Condvar::new(),
        }
    }

    /// Calls `read` with the frame if no waiter has read it, else waits until the waiter that is reading has finished
    /// and returns `Ok`. `read` decides what reading is (the caller asks whether the encoder that carried the frame ran
    /// and reads the frame, or gives it up): it runs on the waiter that came first only, outside the lock.
    pub(crate) fn collect_blocking(
        &self,
        read: impl FnOnce(DetachedDebug) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            match &*state {
                Collect::Waiting(_) => {
                    let Collect::Waiting(frame) =
                        std::mem::replace(&mut *state, Collect::Reading(Vec::new()))
                    else {
                        unreachable!("matched above");
                    };
                    drop(state);
                    let _end = EndRead(self);
                    return read(frame);
                }
                Collect::Reading(_) => {
                    state = self
                        .ended
                        .wait(state)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
                Collect::Done => return Ok(()),
            }
        }
    }

    /// [`collect_blocking`](Self::collect_blocking) as a future: nothing blocks. A waiter that finds the read going
    /// registers its waker and is woken when it ends. `this` is owned, so the future has no lifetime.
    pub(crate) async fn collect_async<Read>(
        this: Arc<Self>,
        read: impl FnOnce(DetachedDebug) -> Read,
    ) -> Result<(), Error>
    where
        Read: std::future::Future<Output = Result<(), Error>>,
    {
        let claimed = std::future::poll_fn(|cx| this.claim(cx.waker())).await;
        let Some(frame) = claimed else {
            return Ok(());
        };
        let _end = EndRead(&this);
        read(frame).await
    }

    /// The frame, if nobody has taken it (the caller now reads it); `Pending` while another waiter is reading, with
    /// `waker` kept to be woken when that ends; `None` once the read ended.
    fn claim(&self, waker: &std::task::Waker) -> std::task::Poll<Option<DetachedDebug>> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match &mut *state {
            Collect::Waiting(_) => {
                let Collect::Waiting(frame) =
                    std::mem::replace(&mut *state, Collect::Reading(Vec::new()))
                else {
                    unreachable!("matched above");
                };
                std::task::Poll::Ready(Some(frame))
            }
            Collect::Reading(wakers) => {
                if !wakers.iter().any(|stored| stored.will_wake(waker)) {
                    wakers.push(waker.clone());
                }
                std::task::Poll::Pending
            }
            Collect::Done => std::task::Poll::Ready(None),
        }
    }

    /// The read ended: release every waiter.
    fn finish(&self) {
        let wakers = {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match std::mem::replace(&mut *state, Collect::Done) {
                Collect::Reading(wakers) => wakers,
                Collect::Waiting(_) | Collect::Done => Vec::new(),
            }
        };
        self.ended.notify_all();
        for waker in wakers {
            waker.wake();
        }
    }
}

/// Refuses a read-back buffer of `bytes` for `dispatches` debug dispatches when it is above `maximum`, the device's
/// `max_buffer_size` (m15.dbgbig): the one staging buffer a batch (or a frame, over its stages) is read through would
/// otherwise be a wgpu validation panic. `DeviceLimit` names the dispatches and carries the bytes and the limit; its text
/// ends with the remedy.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn check_readback_size(
    dispatches: usize,
    bytes: u64,
    maximum: u64,
) -> Result<(), Error> {
    if bytes > maximum {
        return Err(Error::DeviceLimit {
            kernel: format!("GUST debug readback of {dispatches} debug dispatches"),
            limit: "max_buffer_size",
            requested: bytes,
            maximum,
        });
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
impl HeadlessDevice {
    /// Validates and prepares a batch that includes a debug kernel: every debug dispatch gets a leased buffer with the
    /// header written, bound as its last resource. Nothing is recorded, and no batch number is taken (a frame takes
    /// one, [`debug_frame`](Self::debug_frame)). `reset_header` is for a prepared batch: the set also holds the
    /// constant header its frames copy over the leases.
    pub(crate) fn prepare_debug_batch(
        &self,
        dispatches: &[BufferDispatch<'_>],
        reset_header: bool,
    ) -> Result<(Vec<PreparedDispatch>, Arc<DebugSet>), Error> {
        let set = self.lease_debug_set(dispatches, reset_header)?;
        let prepared = {
            let extended = set.extended_bindings(dispatches);
            let full = DebugSet::extended_dispatches(dispatches, &extended);
            self.prepare_extent_batch(&full)?
        };
        Ok((prepared, Arc::new(set)))
    }

    /// Prepares the dispatches of one stage of a `gpu_batch!` (m15.dbg2b): `prepare_extent_batch`, or, when one of them
    /// is a debug kernel, [`prepare_debug_batch`](Self::prepare_debug_batch) with the constant header, which leases the
    /// stage's buffers once and returns them as the stage's [`StageDebug`]. A stage with no debug kernel branches here,
    /// before anything is leased, and is what it was.
    pub(crate) fn prepare_stage_dispatches(
        &self,
        dispatches: &[BufferDispatch<'_>],
    ) -> Result<(Vec<PreparedDispatch>, Vec<StageDebug>), Error> {
        if !dispatches
            .iter()
            .any(|dispatch| dispatch.kernel.debug.is_some())
        {
            return Ok((self.prepare_extent_batch(dispatches)?, Vec::new()));
        }
        let (prepared, set) = self.prepare_debug_batch(dispatches, true)?;
        Ok((prepared, vec![StageDebug { set, first: 0 }]))
    }

    /// [`prepare_stage_dispatches`](Self::prepare_stage_dispatches) for the counted kernel of an indirectly launched
    /// counted stage: prepared as an indirect dispatch (the workgroup count is read on the GPU), with the debug buffer
    /// leased and bound as the hidden last parameter when the kernel is a debug kernel.
    pub(crate) fn prepare_stage_indirect(
        &self,
        dispatch: &BufferDispatch<'_>,
    ) -> Result<(Vec<PreparedDispatch>, Vec<StageDebug>), Error> {
        if dispatch.kernel.debug.is_none() {
            return Ok((
                self.prepare_indirect(dispatch, &crate::BindGroupSlot::default())?,
                Vec::new(),
            ));
        }
        let set = self.lease_debug_set(std::slice::from_ref(dispatch), true)?;
        let prepared = {
            let extended = set.extended_bindings(std::slice::from_ref(dispatch));
            let bindings = extended[0].as_deref().expect("a debug kernel has a lease");
            let full = BufferDispatch::new_extent(dispatch.kernel, dispatch.extent(), bindings)
                .with_samplers(dispatch.samplers());
            self.prepare_indirect(&full, &crate::BindGroupSlot::default())?
        };
        Ok((
            prepared,
            vec![StageDebug {
                set: Arc::new(set),
                first: 0,
            }],
        ))
    }

    /// The leases of a batch that includes a debug kernel, with the constant headers when `reset_header` is set. Nothing
    /// is validated beyond the loss of the device, and nothing is recorded: the caller's binding counts are judged
    /// later, per dispatch and in order, on the extended bindings (`BufferBinding::hidden_debug`, m15.dbgbind).
    pub(crate) fn lease_debug_set(
        &self,
        dispatches: &[BufferDispatch<'_>],
        reset_header: bool,
    ) -> Result<DebugSet, Error> {
        self.check_not_lost()?;
        // A kernel with a `gpu_log!` leases the larger buffer (fault records, then the log region); any other debug kernel
        // leases the buffer it always did (m14.g4log).
        let initial = gust::debug::initial_words();
        let debug_kernels = || {
            dispatches
                .iter()
                .filter(|request| request.kernel.debug.is_some())
        };
        let initial_logs = if debug_kernels().any(|request| !request.kernel.debug_logs.is_empty()) {
            gust::debug::initial_words_with_logs()
        } else {
            Vec::new()
        };
        // The batch's one read-back buffer must fit the device (m15.dbgbig): refused here, before anything is leased.
        let bytes = debug_kernels()
            .map(|request| {
                let words = if request.kernel.debug_logs.is_empty() {
                    initial.len()
                } else {
                    initial_logs.len()
                };
                words as u64 * size_of::<u32>() as u64
            })
            .sum();
        check_readback_size(debug_kernels().count(), bytes, self.limits.max_buffer_size)?;
        let mut leases = Vec::new();
        for (dispatch, request) in dispatches.iter().enumerate() {
            let Some(info) = request.kernel.debug else {
                continue;
            };
            let logs = request.kernel.debug_logs;
            let words = if logs.is_empty() {
                &initial
            } else {
                &initial_logs
            };
            leases.push(DebugLease {
                dispatch,
                kernel: request.kernel.qualified_name().to_string(),
                info,
                logs,
                buffer: self.pooled_buffer::<u32>(
                    "GUST debug",
                    words.len(),
                    Fill::Values(words),
                )?,
            });
        }
        // One constant header per kind of lease present, so a batch with no log kernel leases exactly what it did before.
        let mut header = None;
        let mut log_header = None;
        if reset_header {
            if leases.iter().any(|lease| lease.logs.is_empty()) {
                let words = gust::debug::header();
                header = Some(self.pooled_buffer::<u32>(
                    "GUST debug header",
                    words.len(),
                    Fill::Values(&words),
                )?);
            }
            if leases.iter().any(|lease| !lease.logs.is_empty()) {
                let words = gust::debug::header_with_logs();
                log_header = Some(self.pooled_buffer::<u32>(
                    "GUST debug log header",
                    words.len(),
                    Fill::Values(&words),
                )?);
            }
        }
        Ok(DebugSet {
            leases,
            header,
            log_header,
            retire_on_drop: AtomicBool::new(false),
            label: std::sync::OnceLock::new(),
            nodes: Vec::new(),
        })
    }

    /// A frame of `set`: takes the next batch number of the device. The frame holds the set, so the buffers stay out
    /// of the pool until it is read or dropped.
    pub(crate) fn debug_frame(&self, set: Arc<DebugSet>) -> PendingDebug<'_> {
        PendingDebug {
            device: self,
            inner: self.detached_debug_frame(set),
        }
    }

    /// Runs a batch that includes a debug kernel: one submission, one wait, then every debug buffer read and decoded.
    pub(crate) fn submit_debug_batch<'device>(
        &'device self,
        dispatches: &[BufferDispatch<'_>],
    ) -> Result<WgpuJob<'device>, Error> {
        let (prepared, set) = self.prepare_debug_batch(dispatches, false)?;
        self.submit_debug_frame(&prepared, self.debug_frame(set))
    }

    /// A frame of a prepared batch into its own submission: [`submit_debug_frame`](Self::submit_debug_frame) over the
    /// batch's shared set.
    pub(crate) fn submit_prepared_debug<'device>(
        &'device self,
        prepared: &[PreparedDispatch],
        set: &Arc<DebugSet>,
    ) -> Result<WgpuJob<'device>, Error> {
        self.submit_debug_frame(prepared, self.debug_frame(Arc::clone(set)))
    }

    /// A frame of a prepared batch into the caller's encoder: [`encode_debug_frame`](Self::encode_debug_frame) over
    /// the batch's shared set.
    pub(crate) fn encode_prepared_debug<'device>(
        &'device self,
        encoder: &mut wgpu::CommandEncoder,
        prepared: &[PreparedDispatch],
        set: &Arc<DebugSet>,
    ) -> Result<EncodedJob<'device>, Error> {
        self.encode_debug_frame(encoder, prepared, self.debug_frame(Arc::clone(set)))
    }

    /// One frame of a batch with debug kernels: the resets of its headers (a prepared batch's), its passes and the
    /// copies of its buffers in one submission, one wait, then the buffers read and decoded.
    pub(crate) fn submit_debug_frame<'device>(
        &'device self,
        prepared: &[PreparedDispatch],
        mut pending: PendingDebug<'device>,
    ) -> Result<WgpuJob<'device>, Error> {
        let job = if prepared.is_empty() {
            self.submit_dispatches(prepared)?
        } else {
            // The copies of the debug buffers go into the batch's own submission, after its passes.
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("GUST typed batch encoder"),
                });
            pending.record_resets(&mut encoder);
            self.record_prepared(&mut encoder, prepared)?;
            pending.record_copies(&mut encoder);
            let submission = self.submit_counted([encoder.finish()]);
            self.encoded_job(true).submitted(&submission)
        };
        job.wait()?;
        pending.collect()?;
        Ok(job)
    }

    /// Records a batch that includes a debug kernel into the caller's encoder. The buffers travel with the returned
    /// job and are read when the job of the caller's submission is waited for.
    pub(crate) fn encode_debug_batch<'device>(
        &'device self,
        encoder: &mut wgpu::CommandEncoder,
        dispatches: &[BufferDispatch<'_>],
    ) -> Result<EncodedJob<'device>, Error> {
        let (prepared, set) = self.prepare_debug_batch(dispatches, false)?;
        self.encode_debug_frame(encoder, &prepared, self.debug_frame(set))
    }

    /// One frame of a batch with debug kernels into the caller's encoder: the resets of its headers (a prepared
    /// batch's) before its passes, the copies of its buffers after them.
    pub(crate) fn encode_debug_frame<'device>(
        &'device self,
        encoder: &mut wgpu::CommandEncoder,
        prepared: &[PreparedDispatch],
        mut pending: PendingDebug<'device>,
    ) -> Result<EncodedJob<'device>, Error> {
        if !prepared.is_empty() {
            pending.record_resets(encoder);
        }
        self.record_prepared(encoder, prepared)?;
        if !prepared.is_empty() {
            // The caller submits this encoder (`EncodedJob`), so the copies recorded after the passes run with them.
            pending.record_copies(encoder);
        }
        Ok(self.encoded_job(!prepared.is_empty()).with_debug(pending))
    }
}

/// The check pass of an indirect launch of a debug kernel (m15.indcheck, provisional, D344): the WGSL of
/// `shapes/indirect_check.wgsl`, made once per device on the first debug indirect launch.
#[cfg(not(target_arch = "wasm32"))]
const INDIRECT_CHECK_WGSL: &str = include_str!("shapes/indirect_check.wgsl");

/// The label of the check pass.
#[cfg(not(target_arch = "wasm32"))]
const INDIRECT_CHECK_LABEL: &str = "GUST indirect count check pass";

/// The bytes of the check's uniform, a `vec4<u32>`'s worth: the index of the first count word in the bound window and the
/// limit (the other two words are padding).
#[cfg(not(target_arch = "wasm32"))]
const INDIRECT_CHECK_UNIFORM_BYTES: usize = 16;

/// The pipeline of the check pass and the layout of its one bind group.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct IndirectCheckPipeline {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

/// One launch's check, ready to record: the pipeline of the device and a bind group over the window of the arguments
/// buffer, the report buffer and the uniform. Everything that can fail was done to make it, so recording it cannot.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct IndirectCheck<'device> {
    pipeline: &'device wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
}

#[cfg(not(target_arch = "wasm32"))]
impl HeadlessDevice {
    /// The device's check pipeline, built on first use. A timed graph calls it in its pre-pass, so the first compile never
    /// happens under the profiler lock.
    pub(crate) fn indirect_check_pipeline(&self) -> &IndirectCheckPipeline {
        self.debug.check_pipeline.get_or_init(|| {
            let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            };
            let layout = self
                .device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("GUST indirect count check bind group layout"),
                    entries: &[
                        storage(0, true),
                        storage(1, false),
                        wgpu::BindGroupLayoutEntry {
                            binding: 2,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                    ],
                });
            let pipeline_layout =
                self.device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("GUST indirect count check pipeline layout"),
                        bind_group_layouts: &[Some(&layout)],
                        immediate_size: 0,
                    });
            let module = self
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("GUST indirect count check"),
                    source: wgpu::ShaderSource::Wgsl(INDIRECT_CHECK_WGSL.into()),
                });
            let pipeline = self
                .device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("GUST indirect count check pipeline"),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some("gust_indirect_check"),
                    compilation_options: Default::default(),
                    cache: None,
                });
            IndirectCheckPipeline { layout, pipeline }
        })
    }

    /// Prepares the check of one indirect launch of a debug kernel: `args_offset` is the byte offset of the three count
    /// words in `args`, `report` the debug buffer of the launch (the hidden last binding of its extended dispatch). The
    /// limit is this device's, as `with_limits` may have lowered it.
    ///
    /// The args buffer is bound as a window, because a storage binding offset must be a multiple of the device's
    /// `min_storage_buffer_offset_alignment` and `args_offset` is only a multiple of 4: the window starts at
    /// `args_offset` rounded down to that alignment and holds `args_offset - start + 12` bytes, so it never grows with
    /// the buffer (a large pooled vector cannot exceed the binding size limit). The words inside it are found by index.
    /// `check_indirect_args` has already shown that the 12 bytes lie inside the buffer.
    pub(crate) fn prepare_indirect_check(
        &self,
        args: &BufferBinding<'_>,
        args_offset: u64,
        report: &BufferBinding<'_>,
    ) -> IndirectCheck<'_> {
        let pipeline = self.indirect_check_pipeline();
        let alignment = u64::from(self.device.limits().min_storage_buffer_offset_alignment).max(4);
        let start = args_offset - args_offset % alignment;
        let first = u32::try_from((args_offset - start) / 4)
            .expect("a window is at most one alignment unit");
        let uniform_words = [
            first,
            self.limits.max_compute_workgroups_per_dimension,
            0,
            0,
        ];
        let mut contents = Vec::with_capacity(INDIRECT_CHECK_UNIFORM_BYTES);
        for word in uniform_words {
            contents.extend_from_slice(&word.to_le_bytes());
        }
        let uniform = self.device.create_buffer_init(&BufferInitDescriptor {
            label: Some("GUST indirect count check uniform"),
            contents: &contents,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("GUST indirect count check bind group"),
            layout: &pipeline.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: args.buffer(),
                        offset: start,
                        size: std::num::NonZeroU64::new(args_offset - start + 12),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: report.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: uniform.as_entire_binding(),
                },
            ],
        });
        IndirectCheck {
            pipeline: &pipeline.pipeline,
            bind_group,
        }
    }

    /// Records the check pass: one compute pass of one thread, directly before the launch's own pass, so it reads the
    /// words that pass will read. It takes no timestamp, and counts as one pass in
    /// [`batch_passes_recorded`](crate::batch_passes_recorded).
    pub(crate) fn record_indirect_check(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        check: &IndirectCheck<'_>,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(INDIRECT_CHECK_LABEL),
            timestamp_writes: None,
        });
        pass.set_pipeline(check.pipeline);
        pass.set_bind_group(0, &check.bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
        drop(pass);
        crate::count_passes(1);
    }
}

#[cfg(target_arch = "wasm32")]
impl HeadlessDevice {
    /// A debug kernel needs the blocking wait of a native build: a stage with one is [`Error::DebugUnsupported`].
    pub(crate) fn prepare_stage_dispatches(
        &self,
        dispatches: &[crate::BufferDispatch<'_>],
    ) -> Result<(Vec<crate::PreparedDispatch>, Vec<StageDebug>), Error> {
        if dispatches
            .iter()
            .any(|dispatch| dispatch.kernel.debug.is_some())
        {
            return Err(Error::DebugUnsupported);
        }
        Ok((self.prepare_extent_batch(dispatches)?, Vec::new()))
    }

    /// A debug kernel needs the blocking wait of a native build.
    pub(crate) fn submit_debug_batch<'device>(
        &'device self,
        _dispatches: &[crate::BufferDispatch<'_>],
    ) -> Result<crate::WgpuJob<'device>, Error> {
        Err(Error::DebugUnsupported)
    }

    /// A debug kernel needs the blocking wait of a native build.
    pub(crate) fn encode_debug_batch<'device>(
        &'device self,
        _encoder: &mut wgpu::CommandEncoder,
        _dispatches: &[crate::BufferDispatch<'_>],
    ) -> Result<crate::EncodedJob<'device>, Error> {
        Err(Error::DebugUnsupported)
    }

    /// A debug kernel needs the blocking wait of a native build.
    pub(crate) fn prepare_debug_batch(
        &self,
        _dispatches: &[crate::BufferDispatch<'_>],
        _reset_header: bool,
    ) -> Result<(Vec<crate::PreparedDispatch>, Arc<DebugSet>), Error> {
        Err(Error::DebugUnsupported)
    }

    /// Never reached: no prepared batch of a wasm32 build holds a debug set.
    pub(crate) fn submit_prepared_debug<'device>(
        &'device self,
        _prepared: &[crate::PreparedDispatch],
        _set: &Arc<DebugSet>,
    ) -> Result<crate::WgpuJob<'device>, Error> {
        Err(Error::DebugUnsupported)
    }

    /// Never reached: no prepared batch of a wasm32 build holds a debug set.
    pub(crate) fn encode_prepared_debug<'device>(
        &'device self,
        _encoder: &mut wgpu::CommandEncoder,
        _prepared: &[crate::PreparedDispatch],
        _set: &Arc<DebugSet>,
    ) -> Result<crate::EncodedJob<'device>, Error> {
        Err(Error::DebugUnsupported)
    }
}

/// The rules of the shared read of a frame's reports (m15.dbg2b), which need no device: which waiter reads, and that the
/// others do not return before that read ends. One test (m15.waitscope) opens a device.
#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use std::future::Future;
    use std::pin::Pin;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicUsize;
    use std::sync::mpsc;
    use std::task::{Context, Poll, Wake, Waker};
    use std::time::Duration;

    /// A clean report of a kernel named `kernel`, decoded from the words a fresh buffer holds.
    fn clean_report(kernel: &str) -> DebugReport {
        static INFO: DebugInfo = DebugInfo {
            binding: 0,
            sites: &[],
        };
        gust::debug::decode(kernel, &INFO, &gust::debug::initial_words()).unwrap()
    }

    #[test]
    fn a_launch_names_its_frame_or_node_only_when_it_has_one() {
        let mut launch = DebugLaunch {
            batch: 4,
            dispatch: 2,
            frame: None,
            node: None,
            report: clean_report("m::run"),
        };
        // Without a frame number the line is what it always was.
        assert_eq!(
            launch.to_string(),
            "batch 4, dispatch 2: m::run: no fault recorded"
        );
        launch.frame = Some(7);
        assert_eq!(
            launch.to_string(),
            "batch 4, frame 7, dispatch 2: m::run: no fault recorded"
        );
        // A graph's report names its node (m15.graphpos); the dispatch stays the position among the dispatch nodes.
        launch.frame = None;
        launch.node = Some(5);
        assert_eq!(
            launch.to_string(),
            "batch 4, node 5, dispatch 2: m::run: no fault recorded"
        );
    }

    #[test]
    fn a_labelled_set_puts_the_first_label_in_front_of_the_kernel_name() {
        let set = DebugSet {
            leases: Vec::new(),
            header: None,
            log_header: None,
            retire_on_drop: AtomicBool::new(false),
            label: std::sync::OnceLock::new(),
            nodes: Vec::new(),
        };
        assert_eq!(set.label.get(), None);
        set.set_label("fused(a+b)");
        set.set_label("fused(a+b)"); // a re-prepare labels again with the same name
        assert_eq!(set.label.get().map(String::as_str), Some("fused(a+b)"));
    }

    #[test]
    fn the_check_shader_holds_the_layout_numbers_of_the_report_buffer() {
        // The hand-written WGSL repeats the layout of `gust::debug`; the numbers cannot drift unseen.
        for (name, value) in [
            ("LAUNCH_FAULT_SITE", gust::debug::LAUNCH_FAULT_SITE),
            ("KIND_INDIRECT_COUNT", gust::debug::KIND_INDIRECT_COUNT),
            ("HEADER_WORDS", gust::debug::HEADER_WORDS as u32),
            ("FAULT_WORDS", gust::debug::FAULT_WORDS as u32),
            ("COUNTER_LIMIT", gust::debug::COUNTER_LIMIT),
        ] {
            let line = format!("const {name}: u32 = {value}u;");
            assert!(
                INDIRECT_CHECK_WGSL.contains(&line),
                "the check shader lacks `{line}`"
            );
        }
        // The report words the shader touches are the header words the host writes: capacity at 1, cursor at 3.
        assert!(INDIRECT_CHECK_WGSL.contains("atomicLoad(&report[1])"));
        assert!(INDIRECT_CHECK_WGSL.contains("atomicAdd(&report[3], 1u)"));
        assert_eq!(gust::debug::header()[1], gust::debug::FAULT_CAPACITY);
        assert_eq!(INDIRECT_CHECK_UNIFORM_BYTES, 16);
    }

    fn frame_with_nothing() -> Arc<FrameDebug> {
        Arc::new(FrameDebug::new(DetachedDebug {
            batch: 0,
            parts: Vec::new(),
            frame: None,
            staging: None,
            handed_over: false,
            read: false,
        }))
    }

    /// Counts its wakes.
    #[derive(Default)]
    struct Wakes(AtomicUsize);

    impl Wake for Wakes {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// Pending until `open` is set; keeps the waker of its last poll in `waker`.
    struct Gate {
        open: Arc<AtomicBool>,
        waker: Arc<Mutex<Option<Waker>>>,
    }

    impl Future for Gate {
        type Output = ();

        fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
            if self.open.load(Ordering::SeqCst) {
                return Poll::Ready(());
            }
            *self.waker.lock().unwrap() = Some(cx.waker().clone());
            Poll::Pending
        }
    }

    #[test]
    fn a_second_blocking_waiter_returns_only_after_the_read_that_began_has_ended() {
        let frame = frame_with_nothing();
        let reads = Arc::new(AtomicUsize::new(0));
        let (started, has_started) = mpsc::channel();
        let (release, released) = mpsc::channel::<()>();
        let first = {
            let (frame, reads) = (Arc::clone(&frame), Arc::clone(&reads));
            std::thread::spawn(move || {
                frame.collect_blocking(|_| {
                    reads.fetch_add(1, Ordering::SeqCst);
                    started.send(()).unwrap();
                    released.recv().unwrap();
                    Ok(())
                })
            })
        };
        has_started.recv().unwrap();
        let returned = Arc::new(AtomicBool::new(false));
        let second = {
            let (frame, returned) = (Arc::clone(&frame), Arc::clone(&returned));
            std::thread::spawn(move || {
                let result = frame
                    .collect_blocking(|_| panic!("the second waiter must not read the reports"));
                returned.store(true, Ordering::SeqCst);
                result
            })
        };
        std::thread::sleep(Duration::from_millis(150));
        assert!(
            !returned.load(Ordering::SeqCst),
            "the second waiter returned while the first was still reading"
        );
        release.send(()).unwrap();
        first.join().unwrap().unwrap();
        second.join().unwrap().unwrap();
        assert!(returned.load(Ordering::SeqCst));
        assert_eq!(reads.load(Ordering::SeqCst), 1, "the reports are read once");
        // A waiter that comes after the read returns at once and reads nothing.
        frame
            .collect_blocking(|_| panic!("the reports were read already"))
            .unwrap();
    }

    #[test]
    fn a_failed_read_gives_its_error_to_the_reader_and_releases_the_others() {
        let frame = frame_with_nothing();
        let failure = frame.collect_blocking(|_| Err(Error::WouldBlock("a test")));
        assert!(matches!(failure, Err(Error::WouldBlock("a test"))));
        frame.collect_blocking(|_| panic!("read once")).unwrap();
    }

    #[test]
    fn a_second_async_waiter_is_pending_until_the_read_that_began_ends() {
        let frame = frame_with_nothing();
        let open = Arc::new(AtomicBool::new(false));
        let gate_waker = Arc::new(Mutex::new(None));
        let reads = Arc::new(AtomicUsize::new(0));
        let mut first = Box::pin(FrameDebug::collect_async(Arc::clone(&frame), {
            let (open, waker, reads) = (
                Arc::clone(&open),
                Arc::clone(&gate_waker),
                Arc::clone(&reads),
            );
            move |_| async move {
                reads.fetch_add(1, Ordering::SeqCst);
                Gate { open, waker }.await;
                Ok(())
            }
        }));
        let mut second = Box::pin(FrameDebug::collect_async(Arc::clone(&frame), |_| async {
            panic!("the second waiter must not read the reports")
        }));
        let (first_wakes, second_wakes) = (Arc::new(Wakes::default()), Arc::new(Wakes::default()));
        let first_waker = Waker::from(Arc::clone(&first_wakes));
        let second_waker = Waker::from(Arc::clone(&second_wakes));
        assert!(
            first
                .as_mut()
                .poll(&mut Context::from_waker(&first_waker))
                .is_pending(),
            "the first waiter is reading"
        );
        for _ in 0..3 {
            assert!(
                second
                    .as_mut()
                    .poll(&mut Context::from_waker(&second_waker))
                    .is_pending(),
                "the second waiter came while the first was reading"
            );
        }
        assert_eq!(second_wakes.0.load(Ordering::SeqCst), 0);
        open.store(true, Ordering::SeqCst);
        gate_waker.lock().unwrap().take().unwrap().wake();
        assert!(matches!(
            first.as_mut().poll(&mut Context::from_waker(&first_waker)),
            Poll::Ready(Ok(()))
        ));
        assert_eq!(
            second_wakes.0.load(Ordering::SeqCst),
            1,
            "the end of the read wakes the second waiter"
        );
        assert!(matches!(
            second
                .as_mut()
                .poll(&mut Context::from_waker(&second_waker)),
            Poll::Ready(Ok(()))
        ));
        assert_eq!(reads.load(Ordering::SeqCst), 1, "the reports are read once");
    }

    #[test]
    fn a_dropped_async_reader_releases_the_waiters() {
        let frame = frame_with_nothing();
        let open = Arc::new(AtomicBool::new(false));
        let mut first = Box::pin(FrameDebug::collect_async(Arc::clone(&frame), {
            let open = Arc::clone(&open);
            move |_| async move {
                Gate {
                    open,
                    waker: Arc::new(Mutex::new(None)),
                }
                .await;
                Ok(())
            }
        }));
        let mut second = Box::pin(FrameDebug::collect_async(Arc::clone(&frame), |_| async {
            panic!("the second waiter must not read the reports")
        }));
        let wakes = Arc::new(Wakes::default());
        let waker = Waker::from(Arc::clone(&wakes));
        assert!(
            first
                .as_mut()
                .poll(&mut Context::from_waker(&waker))
                .is_pending()
        );
        assert!(
            second
                .as_mut()
                .poll(&mut Context::from_waker(&waker))
                .is_pending()
        );
        drop(first);
        assert_eq!(wakes.0.load(Ordering::SeqCst), 1);
        assert!(matches!(
            second.as_mut().poll(&mut Context::from_waker(&waker)),
            Poll::Ready(Ok(()))
        ));
    }

    /// A detached frame with no leases whose staging buffer is the one the copies were recorded into.
    fn frame_with_staging(device: &HeadlessDevice) -> DetachedDebug {
        let staging = device.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("waitscope staging"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        DetachedDebug {
            batch: 0,
            parts: Vec::new(),
            frame: None,
            staging: Some(staging),
            handed_over: true,
            read: false,
        }
    }

    /// m15.waitscope (D401): guards the one device-wide read-back wait that m15.dbg2bcost removed from
    /// `collect_recorded_blocking`. The device-wide wait of the read-back (`TypedReadback::wait`) is counted per thread
    /// in a test build; the old code made it before `block_on_mapping`, which with `in_flight(n)` also waited for every
    /// frame submitted after this one. Not covered: `wait_for_submission` (`dispatch/submit.rs`) uses a
    /// submission-scoped `PollType::Wait`, checked by reading only, and the other `wait_indefinitely` sites are outside
    /// the frame path and outside this guard.
    #[test]
    fn a_recorded_frames_blocking_read_makes_no_device_wide_wait() {
        let device = HeadlessDevice::new().expect("a GPU adapter");
        let waits = || crate::readback::DEVICE_WIDE_WAITS.with(std::cell::Cell::get);

        // The counter works: the device-wide wait of a read-back is counted (no `DetachedDebug` read makes one any more; capture and replay and the graph path's own poll still wait device-wide).
        let before = waits();
        let readback = frame_with_staging(&device)
            .map_recorded(&device.lost)
            .expect("a staging buffer to read");
        readback.wait(&device.device).expect("the wait");
        assert_eq!(waits(), before + 1);
        drop(readback);

        // The read of a frame recorded with its copies does not make one.
        let before = waits();
        frame_with_staging(&device)
            .collect_recorded_blocking(&device.debug_handles())
            .expect("the read");
        assert_eq!(waits(), before);
    }

    /// m15.collectwait (D412): `collect_blocking` itself, on a frame with one lease and no staging buffer, makes its own
    /// copy submission, waits for that index and reads the clean report, with no device-wide wait of a read-back
    /// (putting `readback.wait` back into it would count one).
    #[test]
    fn collect_blocking_waits_for_its_own_copy_and_makes_no_device_wide_wait() {
        static INFO: DebugInfo = DebugInfo {
            binding: 0,
            sites: &[],
        };
        let device = HeadlessDevice::new().expect("a GPU adapter");
        let waits = || crate::readback::DEVICE_WIDE_WAITS.with(std::cell::Cell::get);
        let words = gust::debug::initial_words();
        let set = DebugSet {
            leases: vec![DebugLease {
                dispatch: 0,
                kernel: "collectwait".to_string(),
                info: &INFO,
                logs: &[],
                buffer: device
                    .pooled_buffer::<u32>("collectwait", words.len(), Fill::Values(&words))
                    .expect("a pooled buffer"),
            }],
            header: None,
            log_header: None,
            retire_on_drop: AtomicBool::new(false),
            label: std::sync::OnceLock::new(),
            nodes: Vec::new(),
        };
        let frame = DetachedDebug {
            batch: 0,
            parts: vec![StageDebug {
                set: Arc::new(set),
                first: 0,
            }],
            frame: None,
            staging: None,
            handed_over: true,
            read: false,
        };
        let before = waits();
        frame.collect_blocking(&device).expect("the read");
        assert_eq!(waits(), before);
        let launches = device.take_debug_launches();
        assert_eq!(launches.len(), 1, "{launches:?}");
        assert!(launches[0].report.is_clean(), "{}", launches[0]);
    }

    /// m15.dbgbig: the read-back buffer of a debug batch is refused above the device's `max_buffer_size`, with a fake
    /// limit (no device): at the limit it fits, one byte over is a `DeviceLimit` that names the dispatches, the bytes and
    /// the limit and ends with the remedy.
    #[test]
    fn a_read_back_above_the_buffer_limit_is_a_named_device_limit_error() {
        // 4096 `gpu_log!` dispatches of the 256 MiB limit's example: 539 MB of read-back.
        let lease = (gust::debug::LOG_BUFFER_WORDS * 4) as u64;
        let limit = 256 << 20;
        assert!(check_readback_size(2039, 2039 * lease, limit).is_ok());
        assert!(check_readback_size(1, limit, limit).is_ok());
        assert!(check_readback_size(0, 0, limit).is_ok());
        let refused = check_readback_size(4096, 4096 * lease, limit).unwrap_err();
        assert!(
            matches!(
                &refused,
                Error::DeviceLimit { limit: "max_buffer_size", requested, maximum, .. }
                    if *requested == 4096 * lease && *maximum == limit
            ),
            "{refused:?}"
        );
        let text = refused.to_string();
        assert!(text.contains("4096 debug dispatches"), "{text}");
        assert!(text.contains(&(4096 * lease).to_string()), "{text}");
        assert!(text.contains("the limit is 268435456"), "{text}");
        assert!(text.contains("split the batch"), "{text}");
        assert!(check_readback_size(1, limit + 1, limit).is_err());
    }
}
