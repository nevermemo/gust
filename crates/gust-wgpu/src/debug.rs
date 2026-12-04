//! The host half of `GUST_DEBUG=1` (slices m14.g3a1, D240, and m14.assertbatch): the leased debug buffers of a batch.
//!
//! A kernel built with `GUST_DEBUG=1` that has a `gpu_assert!` carries `KernelDescriptor::debug` and one hidden
//! storage parameter (`__gust_debug`, the last). [`HeadlessDevice::submit_batch`] and [`HeadlessDevice::encode_batch`]
//! bind it: each debug dispatch of the batch gets its own small buffer from the pool with the header
//! [`gust::debug::header`] written. After the batch has run, the buffers are read back and decoded, and the reports are
//! kept on the device ([`HeadlessDevice::take_debug_launches`], [`HeadlessDevice::take_debug_reports`]): `submit_batch`
//! reads them after its own wait, `encode_batch` after the wait of the job its submission makes. Native only.

use std::fmt;
use std::sync::atomic::AtomicU64;

use gust::debug::{DebugInfo, DebugReport};

use crate::{Error, GpuBuffer, HeadlessDevice};

#[cfg(not(target_arch = "wasm32"))]
use crate::{BufferBinding, BufferDispatch, EncodedJob, PreparedDispatch, WgpuJob, pool::Fill};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::Ordering;

/// The report of one dispatch of a `GUST_DEBUG=1` batch, with its place in the device's history.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DebugLaunch {
    /// Which debug batch of the device this was: the batches that include a debug kernel and were submitted
    /// ([`HeadlessDevice::submit_batch`]) or encoded ([`HeadlessDevice::encode_batch`]) on this device are numbered
    /// 0, 1, 2 and so on, in that order. The count belongs to the device; another device has its own.
    pub batch: u64,
    /// The index of the dispatch in the slice given to `submit_batch` or `encode_batch`.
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

/// The device's record of its debug launches.
#[derive(Default)]
pub(crate) struct DebugState {
    /// The reports not yet taken, oldest first.
    pub(crate) launches: std::sync::Mutex<Vec<DebugLaunch>>,
    /// How many debug batches this device has submitted or encoded.
    pub(crate) batches: AtomicU64,
}

impl HeadlessDevice {
    /// The reports of the `GUST_DEBUG=1` dispatches this device has finished since the last call, oldest first: one
    /// per dispatch of a kernel with a `gpu_assert!`, clean or not, each with the index of its dispatch and the number
    /// of its batch ([`DebugLaunch`]). The list is emptied.
    ///
    /// A batch run by [`submit_batch`](Self::submit_batch) reports when that call returns. A batch recorded by
    /// [`encode_batch`](Self::encode_batch) reports when the [`WgpuJob`](crate::WgpuJob) of its submission is waited
    /// for with [`wait`](crate::WgpuJob::wait): a job dropped without that wait loses its reports.
    pub fn take_debug_launches(&self) -> Vec<DebugLaunch> {
        std::mem::take(
            &mut *self
                .debug
                .launches
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        )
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

/// One dispatch's leased buffer and what is needed to decode it.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
struct DebugLease {
    dispatch: usize,
    kernel: String,
    info: &'static DebugInfo,
    buffer: GpuBuffer<u32>,
}

/// The debug buffers of one batch, waiting to be read after the batch has run. Holding them keeps the pool from
/// handing the buffers out again before then.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) struct PendingDebug<'device> {
    device: &'device HeadlessDevice,
    batch: u64,
    leases: Vec<DebugLease>,
}

#[cfg(not(target_arch = "wasm32"))]
impl PendingDebug<'_> {
    /// Reads and decodes every buffer, and keeps the reports on the device in dispatch order. Call it after the
    /// batch's submission has completed.
    pub(crate) fn collect(self) -> Result<(), Error> {
        for lease in self.leases {
            let words = self.device.read_typed_buffer(&lease.buffer)?;
            let report = gust::debug::decode(&lease.kernel, lease.info, &words)
                .map_err(Error::DebugReadback)?;
            self.device
                .debug
                .launches
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(DebugLaunch {
                    batch: self.batch,
                    dispatch: lease.dispatch,
                    report,
                });
        }
        Ok(())
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl HeadlessDevice {
    /// Validates and prepares a batch that includes a debug kernel: every debug dispatch gets a leased buffer with the
    /// header written, bound as its last resource. Nothing is recorded.
    fn prepare_debug_batch(
        &self,
        dispatches: &[BufferDispatch<'_>],
    ) -> Result<(Vec<PreparedDispatch>, PendingDebug<'_>), Error> {
        let initial = gust::debug::initial_words();
        let mut leases = Vec::new();
        for (dispatch, request) in dispatches.iter().enumerate() {
            let Some(info) = request.kernel.debug else {
                continue;
            };
            leases.push(DebugLease {
                dispatch,
                kernel: request.kernel.qualified_name().to_string(),
                info,
                buffer: self.pooled_buffer::<u32>(
                    "GUST debug",
                    initial.len(),
                    Fill::Values(&initial),
                )?,
            });
        }
        let prepared = {
            let mut next = leases.iter();
            let extended: Vec<Option<Vec<BufferBinding<'_>>>> = dispatches
                .iter()
                .map(|request| {
                    request.kernel.debug.map(|_| {
                        let lease = next.next().expect("one lease per debug dispatch");
                        let mut bindings = request.bindings.to_vec();
                        bindings
                            .push(BufferBinding::read_write(&lease.buffer).independent_length());
                        bindings
                    })
                })
                .collect();
            let full: Vec<BufferDispatch<'_>> = dispatches
                .iter()
                .zip(&extended)
                .map(|(request, bindings)| match bindings {
                    Some(bindings) => {
                        BufferDispatch::new_extent(request.kernel, request.extent(), bindings)
                            .with_samplers(request.samplers())
                    }
                    None => *request,
                })
                .collect();
            self.prepare_extent_batch(&full)?
        };
        let batch = self.debug.batches.fetch_add(1, Ordering::Relaxed);
        Ok((
            prepared,
            PendingDebug {
                device: self,
                batch,
                leases,
            },
        ))
    }

    /// Runs a batch that includes a debug kernel: one submission, one wait, then every debug buffer read and decoded.
    pub(crate) fn submit_debug_batch<'device>(
        &'device self,
        dispatches: &[BufferDispatch<'_>],
    ) -> Result<WgpuJob<'device>, Error> {
        let (prepared, pending) = self.prepare_debug_batch(dispatches)?;
        let job = self.submit_dispatches(&prepared)?;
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
        let (prepared, pending) = self.prepare_debug_batch(dispatches)?;
        self.record_prepared(encoder, &prepared)?;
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
}
