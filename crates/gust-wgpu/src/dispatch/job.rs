use crate::Error;
#[cfg(doc)]
use crate::HeadlessDevice;
use crate::LostSlot;
use crate::debug::PendingDebug;
use gust::JobStatus;
use std::sync::Mutex;
#[cfg(target_arch = "wasm32")]
use std::sync::{Arc, atomic::Ordering};
use std::time::Duration;

/// Fence for one submitted wgpu command buffer.
///
/// # On `wasm32`
///
/// The browser cannot block, so the job reports completion without polling and refuses to wait:
///
/// - [`status`](WgpuJob::status) (and [`is_complete`](WgpuJob::is_complete)) is `Pending` until wgpu's
///   `Queue::on_submitted_work_done` callback for this submission has run, and `Complete` after it. A job that
///   submitted nothing (an empty batch) is `Complete`. The callback runs on the browser's event loop, so a status
///   read in the same synchronous run of code as the submission is `Pending`.
/// - [`wait`](WgpuJob::wait) and [`wait_timeout`](WgpuJob::wait_timeout) always return [`Error::WouldBlock`], never
///   `Ok`, so a caller cannot take a finished GPU for granted. Any work the job submitted has been submitted and will
///   run; only the wait is refused. Synchronise with an awaited readback
///   ([`read_typed_buffer_async`](HeadlessDevice::read_typed_buffer_async)), which resolves when the work and the copy
///   are done.
///
/// Every blocking convenience built on `wait` fails the same way on `wasm32`, after it has submitted the work: the
/// generated `dispatch` and `dispatch_extent` of a kernel, `gust::Run::dispatch_call` and `gust::Device::dispatch`
/// return that error at run time (use `submit` and an awaited readback there), and the `HeadlessDevice` helpers that
/// wait are compiled out.
///
/// On native, `submit` starts a call and returns the job; `wait` blocks until that submission is done:
///
/// ```
/// use gust::{JobStatus, gpu_module};
/// use gust_wgpu::{GpuBufferAccess, HeadlessDevice};
///
/// #[gpu_module]
/// mod double {
///     #[kernel(workgroup_size(64, 1, 1))]
///     pub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<float>) {
///         let i = id.x;
///         if i < out.len() {
///             out[i] = out[i] * 2.0;
///         }
///     }
/// }
///
/// fn main() -> Result<(), gust_wgpu::Error> {
///     let device = HeadlessDevice::new()?;
///     let out = device.create_typed_buffer("out", &[1.0f32, 2.0], GpuBufferAccess::ReadWrite);
///     let job = double::run::submit(&device, 2, &out)?;
///     job.wait()?;
///     assert!(job.is_complete()?);
///     assert_eq!(job.status()?, JobStatus::Complete);
///     assert_eq!(device.read_typed_buffer(&out)?, [2.0, 4.0]);
///     Ok(())
/// }
/// ```
#[must_use = "GPU work is asynchronous; poll, await a readback or wait on the returned job when completion matters"]
pub struct WgpuJob<'device> {
    // Only the native `poll_with_timeout` reads these two.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) device: &'device wgpu::Device,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) submission: Option<wgpu::SubmissionIndex>,
    /// The debug buffers of an `encode_batch` that included `GUST_DEBUG=1` kernels, read by the first `wait` (and
    /// then `None`). Always `None` for the job of `submit_batch`, which reads its own.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) debug: Mutex<Option<PendingDebug<'device>>>,
    /// The pool leases of the pooled textures an `encode_batch` or `encode_prepared` batch, or an
    /// `encode_dispatch_indirect` dispatch, binds: held until the job drops, so the textures are not handed out again
    /// while the submission may still be unfinished. Empty for every other job.
    #[allow(
        dead_code,
        reason = "held only for their drop, which returns the textures to the pool"
    )]
    pub(crate) textures: Vec<std::sync::Arc<crate::pool::TextureLease>>,
    /// The device's record of its loss, read when a wait or poll fails (`Error::DeviceLost`).
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) lost: &'device LostSlot,
    /// Set by the `on_submitted_work_done` callback of this job's submission (`true` from the start for a job that
    /// submitted nothing). An `Arc<AtomicBool>` is `Send + Sync` and the callback must be `Send`; the field exists on
    /// `wasm32` only, so the auto traits of `WgpuJob` on native are what they were.
    #[cfg(target_arch = "wasm32")]
    pub(crate) done: Arc<std::sync::atomic::AtomicBool>,
}

impl WgpuJob<'_> {
    /// Poll the exact submission once without blocking.
    ///
    /// On `wasm32` this reads the flag that `Queue::on_submitted_work_done` sets: `Pending` until the callback has
    /// run, then `Complete`; a job with no submission is `Complete`. A lost device also reads `Complete` there (the
    /// WebGPU specification runs the completion steps when the device is lost, and wgpu calls back when the promise
    /// rejects), where native returns `Err`: [`Error::DeviceLost`] where GUST knows of the loss (a device it opened, or
    /// an adopted one whose caller forwarded the loss with `HeadlessDevice::note_device_lost`), else `Err(Error::Poll)`.
    /// Native reads the loss after one flushing poll, and only when this poll fails: a job whose submission finished
    /// before the loss still reads `Complete` (the work is done, and saying so is true), so `status`, `wait_timeout`
    /// and `wait` do not check the record first, unlike the calls that start new work.
    pub fn status(&self) -> Result<JobStatus, Error> {
        #[cfg(target_arch = "wasm32")]
        {
            Ok(if self.done.load(Ordering::Acquire) {
                JobStatus::Complete
            } else {
                JobStatus::Pending
            })
        }
        #[cfg(not(target_arch = "wasm32"))]
        self.poll_with_timeout(Some(Duration::ZERO))
    }

    /// Whether the submission has completed, from one non-blocking poll ([`WgpuJob::status`]).
    pub fn is_complete(&self) -> Result<bool, Error> {
        self.status().map(JobStatus::is_complete)
    }

    /// Wait for at most `timeout`.
    ///
    /// # On `wasm32`
    ///
    /// Always returns [`Error::WouldBlock`]: the browser cannot block, and `timeout` is ignored. Use
    /// [`status`](WgpuJob::status) or an awaited readback
    /// ([`read_typed_buffer_async`](HeadlessDevice::read_typed_buffer_async)).
    ///
    /// # Debug reports
    ///
    /// When this returns `Complete` for the job of an [`encode_batch`](HeadlessDevice::encode_batch) that included
    /// kernels built with `GUST_DEBUG=1`, it also reads and decodes their debug buffers, as [`wait`](WgpuJob::wait)
    /// does (a call that returns `Pending` reads nothing). That read is **not** bounded by `timeout`: the copies of the debug buffers ride
    /// in the batch's own submission, which has finished, so the read maps their one staging buffer and polls for that
    /// mapping only (up to 30 s, then `Error::Map`); it does not wait for work submitted after this job (m15.collectwait,
    /// D412). That is also what a wrong submission index passed to `EncodedJob::submitted`
    /// would meet: the job reads as complete too early and the mapping poll fails after 30 s. A second thread that
    /// calls `wait` or `wait_timeout` on the same job blocks until the first read ends. When the read fails after the
    /// job completed, this returns `Err` although the job finished, and the reports not yet read are dropped.
    /// [`status`](WgpuJob::status) never reads and never blocks.
    pub fn wait_timeout(&self, timeout: Duration) -> Result<JobStatus, Error> {
        #[cfg(target_arch = "wasm32")]
        {
            let _ = timeout;
            Err(Error::WouldBlock("wait_timeout"))
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let status = self.poll_with_timeout(Some(timeout))?;
            if status.is_complete() {
                self.collect_debug()?;
            }
            Ok(status)
        }
    }

    /// Wait indefinitely for this submission, without waiting for later work.
    ///
    /// # Debug reports
    ///
    /// The job of an [`encode_batch`](HeadlessDevice::encode_batch) that included kernels built with `GUST_DEBUG=1`
    /// reads and decodes their debug buffers here, once, right after the submission has completed, and keeps the
    /// reports on the device ([`take_debug_launches`](HeadlessDevice::take_debug_launches)). A job that is dropped
    /// without `wait` (or a `wait_timeout` that returned `Complete`), or only polled with [`status`](WgpuJob::status),
    /// loses its reports, and the drop prints one line to stderr saying how many. The job of `submit_batch` has
    /// already read them. A read that fails partway returns its error and drops the reports not yet read. Threads that
    /// wait on one job are ordered by the read: the one that does not read waits until it is done.
    ///
    /// # On `wasm32` this returns an error
    ///
    /// The browser cannot block, so on `wasm32` this always returns [`Error::WouldBlock`], never `Ok`, even for a job
    /// that has already completed or submitted nothing. Any work the job submitted will run; only the wait is
    /// refused. The synchronisation on the web is an awaited readback
    /// ([`read_typed_buffer_async`](HeadlessDevice::read_typed_buffer_async)), which resolves only when the work and the
    /// copy are done; [`status`](WgpuJob::status) reports completion without waiting.
    pub fn wait(&self) -> Result<(), Error> {
        #[cfg(target_arch = "wasm32")]
        {
            Err(Error::WouldBlock("wait"))
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.poll_with_timeout(None)?;
            self.collect_debug()
        }
    }

    /// Reads the debug buffers of the job once. The lock is held through the read, so a second thread that gets here
    /// waits for the first to finish instead of returning before the reports are kept.
    #[cfg(not(target_arch = "wasm32"))]
    fn collect_debug(&self) -> Result<(), Error> {
        let mut pending = self
            .debug
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        pending.take().map_or(Ok(()), PendingDebug::collect)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn poll_with_timeout(&self, timeout: Option<Duration>) -> Result<JobStatus, Error> {
        let Some(submission) = &self.submission else {
            return Ok(JobStatus::Complete);
        };
        match self.device.poll(wgpu::PollType::Wait {
            submission_index: Some(submission.clone()),
            timeout,
        }) {
            Ok(status) if status.wait_finished() => Ok(JobStatus::Complete),
            Ok(_) | Err(wgpu::PollError::Timeout) => Ok(JobStatus::Pending),
            Err(error) => Err(self.lost.poll_error(self.device, &error)),
        }
    }
}

impl std::fmt::Debug for WgpuJob<'_> {
    /// Whether the job submitted work; never the raw wgpu handles.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WgpuJob")
            .field("submitted", &self.submission.is_some())
            .finish_non_exhaustive()
    }
}

impl gust::Job for WgpuJob<'_> {
    type Error = Error;

    fn status(&self) -> Result<JobStatus, Self::Error> {
        Self::status(self)
    }

    fn wait_timeout(&self, timeout: Duration) -> Result<JobStatus, Self::Error> {
        Self::wait_timeout(self, timeout)
    }

    fn wait(&self) -> Result<(), Self::Error> {
        Self::wait(self)
    }
}
