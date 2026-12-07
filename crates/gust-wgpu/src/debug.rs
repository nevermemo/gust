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
    BufferBinding, BufferDispatch, Completion, EncodedJob, PendingMapping, PreparedDispatch,
    TypedReadback, WgpuJob, completion::blocking::block_on_mapping, pool::Fill,
};
#[cfg(not(target_arch = "wasm32"))]
use std::marker::PhantomData;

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
    /// staged graph, the position of the node among the graph's dispatch nodes, counting those with no debug kernel.
    pub dispatch: usize,
    /// What the dispatch reported; its `kernel` names the kernel.
    pub report: DebugReport,
}

impl fmt::Display for DebugLaunch {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            out,
            "batch {}, dispatch {}: {}",
            self.batch, self.dispatch, self.report
        )
    }
}

/// How many untaken reports a device keeps (provisional, D344): the oldest ones past it are dropped, never the ones of
/// the batch being read. One report is one debug dispatch, clean or not.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) const REPORT_LIMIT: usize = 4096;

/// The device's record of its debug launches.
#[derive(Default)]
pub(crate) struct DebugState {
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
}

impl DebugState {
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
                    "GUST_DEBUG: the device keeps {REPORT_LIMIT} untaken reports and dropped the oldest, which held a fault or log lines (batch {}, dispatch {}); take them with take_debug_launches, count the dropped with debug_reports_dropped",
                    old.batch, old.dispatch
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
        DetachedDebug {
            batch: self.debug.batches.fetch_add(1, Ordering::Relaxed),
            set,
            staging: None,
            handed_over: false,
            read: false,
        }
    }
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
}

#[cfg(not(target_arch = "wasm32"))]
impl DebugSet {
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
                    bindings.push(BufferBinding::read_write(&lease.buffer).independent_length());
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
    set: Arc<DebugSet>,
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
}

impl Drop for DetachedDebug {
    fn drop(&mut self) {
        if self.read || self.set.leases.is_empty() {
            return;
        }
        eprintln!(
            "{} GUST_DEBUG reports dropped unread",
            self.set.leases.len()
        );
        if !self.handed_over {
            self.set.retire_on_drop.store(true, Ordering::Relaxed);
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

#[cfg(not(target_arch = "wasm32"))]
impl DetachedDebug {
    /// Records into `encoder` one copy per lease into one staging buffer, each lease at its own offset, in dispatch
    /// order. The staging buffer is kept for the read, which maps it once. The encoder must be submitted after the
    /// batch's passes were recorded into it.
    pub(crate) fn record_copies(
        &mut self,
        device: &HeadlessDevice,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        if self.set.leases.is_empty() {
            return;
        }
        let total: u64 = self
            .set
            .leases
            .iter()
            .map(|lease| lease.buffer.len as u64 * size_of::<u32>() as u64)
            .sum();
        let staging = device.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("GUST debug readback"),
            size: total,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut offset = 0;
        for lease in &self.set.leases {
            let bytes = lease.buffer.len as u64 * size_of::<u32>() as u64;
            encoder.copy_buffer_to_buffer(&lease.buffer.raw, 0, &staging, offset, bytes);
            offset += bytes;
        }
        self.staging = Some(staging);
    }

    /// Records into `encoder`, before the batch's passes, one copy of the constant header over every lease of a
    /// prepared batch, so a frame starts clean whatever the frame before it left (a copy in the frame's own encoder is
    /// ordered with its passes; a queue write would run at the start of the next submission, before every frame of
    /// it). Nothing for a one-shot batch, whose buffers were written when leased.
    pub(crate) fn record_resets(&self, encoder: &mut wgpu::CommandEncoder) {
        // Each lease takes the header of its own kind: only the header is copied, so the records of an earlier frame stay
        // in the buffer past the cursors, which a decode never reads.
        for lease in &self.set.leases {
            let header = if lease.logs.is_empty() {
                &self.set.header
            } else {
                &self.set.log_header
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
    /// are made here in a submission of their own. The frame counts as read before the staging buffer is mapped, so a
    /// failed read still returns the leases to the pool (and prints no "dropped unread" line); the reports not yet
    /// read are lost.
    pub(crate) fn collect_blocking(mut self, device: &HeadlessDevice) -> Result<(), Error> {
        let Some(readback) = self.start_read(device)? else {
            return Ok(());
        };
        readback.wait(&device.device)?;
        let all_words = block_on_mapping(readback.finish(&device.device))?;
        self.keep(device, &all_words)
    }

    /// [`collect_blocking`](Self::collect_blocking) as a future, for [`PendingRead::finish`](crate::PendingRead::finish):
    /// every poll polls the device once and nothing blocks. The reads of the two forms are the same.
    pub(crate) async fn collect_async(mut self, device: &HeadlessDevice) -> Result<(), Error> {
        let Some(readback) = self.start_read(device)? else {
            return Ok(());
        };
        let all_words = readback.finish(&device.device).await?;
        self.keep(device, &all_words)
    }

    /// The first half of a read: makes the copies when the batch recorded none, takes the staging buffer, counts the
    /// frame as read and requests the mapping. `None` when there is nothing to read.
    fn start_read(&mut self, device: &HeadlessDevice) -> Result<Option<TypedReadback<u32>>, Error> {
        self.handed_over = true;
        if self.set.leases.is_empty() {
            return Ok(None);
        }
        if self.staging.is_none() {
            let mut encoder =
                device
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("GUST debug readback encoder"),
                    });
            self.record_copies(device, &mut encoder);
            device.submit_counted([encoder.finish()]);
        }
        let staging = self
            .staging
            .take()
            .expect("the copies were recorded above or by the batch");
        self.read = true;
        let mapped = Completion::new();
        let callback = mapped.clone();
        staging.map_async(wgpu::MapMode::Read, .., move |result| {
            let _ = callback.complete(result.map_err(|error| error.to_string()));
        });
        let readback = TypedReadback::<u32> {
            mapping: Some(PendingMapping {
                readback: staging,
                mapped,
            }),
            element: PhantomData,
            lost: device.lost.clone(),
        };
        Ok(Some(readback))
    }

    /// The second half of a read: decodes every lease from `all_words` and keeps the reports on `device`, in dispatch
    /// order, in one locked pass. A report that fails to decode drops the ones after it; the ones before it are kept.
    fn keep(&self, device: &HeadlessDevice, all_words: &[u32]) -> Result<(), Error> {
        let mut rest = all_words;
        let mut decoded = Vec::with_capacity(self.set.leases.len());
        let mut failure = None;
        for lease in &self.set.leases {
            let (words, tail) = rest.split_at(lease.buffer.len);
            rest = tail;
            match gust::debug::decode_with_logs(&lease.kernel, lease.info, lease.logs, words) {
                Ok(report) => decoded.push(DebugLaunch {
                    batch: self.batch,
                    dispatch: lease.dispatch,
                    report,
                }),
                Err(error) => {
                    failure = Some(Error::DebugReadback(error));
                    break;
                }
            }
        }
        device.debug.push_batch(self.batch, decoded);
        failure.map_or(Ok(()), Err)
    }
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

    /// The leases of a batch that includes a debug kernel, with the constant headers when `reset_header` is set. Nothing
    /// is validated beyond the loss of the device, and nothing is recorded.
    pub(crate) fn lease_debug_set(
        &self,
        dispatches: &[BufferDispatch<'_>],
        reset_header: bool,
    ) -> Result<DebugSet, Error> {
        self.check_not_lost()?;
        // A kernel with a `gpu_log!` leases the larger buffer (fault records, then the log region); any other debug kernel
        // leases the buffer it always did (m14.g4log).
        let initial = gust::debug::initial_words();
        let mut initial_logs = Vec::new();
        let mut leases = Vec::new();
        for (dispatch, request) in dispatches.iter().enumerate() {
            let Some(info) = request.kernel.debug else {
                continue;
            };
            let logs = request.kernel.debug_logs;
            if !logs.is_empty() && initial_logs.is_empty() {
                initial_logs = gust::debug::initial_words_with_logs();
            }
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

#[cfg(target_arch = "wasm32")]
impl HeadlessDevice {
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
