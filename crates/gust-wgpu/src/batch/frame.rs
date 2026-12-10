//! One frame: the copies it collects while it is written, the encoder it is recorded into (its own, or a caller's), and
//! its one submission.

use core::task::{Poll, Waker};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use gust::batch::BoxFuture;
use gust::{Access, GpuPod, LengthRule, Resource, pod_slice_as_bytes};

use super::counted::record_indirect;
use super::{GpuStage, map_error};
use crate::debug::DetachedDebug;
#[cfg(not(target_arch = "wasm32"))]
use crate::debug::FrameDebug;
use crate::encode::{record_upload_copy, stage_upload};
use crate::pool::EPOCH;
use crate::{
    Error, GpuBuffer, HeadlessDevice, PassTimestamps, PreparedDispatch, begin_compute,
    encode_batch_passes, pass_per_dispatch_forced,
};

/// The label of the passes `encode_stages` records for a frame.
pub(super) const FRAME_PASS_LABEL: &str = "GUST batch frame pass";

/// The debug buffers of `stages` and their read-back bytes: the one sum of a frame's `begin_stages` and of the seal's check
/// (`check_seal_stages`, D410).
#[cfg(not(target_arch = "wasm32"))]
fn stages_readback(stages: &[&GpuStage]) -> (usize, u64) {
    stages
        .iter()
        .flat_map(|stage| &stage.debug)
        .fold((0, 0), |(count, bytes), part| {
            let (set_count, set_bytes) = part.set.readback_totals();
            (count + set_count, bytes + set_bytes)
        })
}

/// A dispatch of a run: a plain compute dispatch, or the counted dispatch of an indirect counted stage with the args
/// buffer it launches from (the stage's args dispatch, a plain compute dispatch, comes before it in the run).
#[derive(Clone, Copy)]
enum Item<'a> {
    Plain(&'a PreparedDispatch),
    Indirect(&'a PreparedDispatch, &'a wgpu::Buffer),
}

impl<'a> Item<'a> {
    fn dispatch(&self) -> &'a PreparedDispatch {
        match *self {
            Item::Plain(dispatch) | Item::Indirect(dispatch, _) => dispatch,
        }
    }
}

/// Record a run that holds the dispatches of indirect counted stages in one compute pass, in order: the plain
/// dispatches (an args dispatch among them) as dispatches, the counted ones launched from their args buffers. A
/// dispatch of the pass sees the writes of the ones before it (wgpu tracks the usage of each dispatch and inserts the
/// barrier), so the args dispatch's write reaches the indirect launch after it.
fn record_merged_run(
    encoder: &mut wgpu::CommandEncoder,
    run: &[Item<'_>],
    stamps: Option<PassTimestamps<'_>>,
) {
    let mut pass = begin_compute(encoder, FRAME_PASS_LABEL, stamps);
    for item in run {
        match *item {
            Item::Plain(dispatch) => dispatch.record_compute(&mut pass),
            Item::Indirect(dispatch, args) => record_indirect(&mut pass, dispatch, args),
        }
    }
    crate::count_passes(1);
}

/// What the stages of a frame record as: a run of compute dispatches in one pass, a dispatch that is not a compute one
/// (a render pass of its own), or, under `force_pass_per_dispatch` only, an indirect counted stage (its two passes).
enum Segment<'a> {
    Run(Vec<Item<'a>>),
    Single(&'a PreparedDispatch),
    Counted(&'a GpuStage, &'a wgpu::Buffer),
}

/// The segments of `stages`, in order. A stage without a dispatch adds nothing and cuts no run. An indirect counted
/// stage joins the run, its args dispatch then its counted dispatch, unless `per_dispatch` (`force_pass_per_dispatch`
/// is on): then it is a segment of its own, recorded as two passes.
fn segments_of<'a>(stages: &[&'a GpuStage], per_dispatch: bool) -> Vec<Segment<'a>> {
    let mut segments = Vec::new();
    let mut run: Vec<Item<'a>> = Vec::new();
    for &stage in stages {
        if let Some(args) = &stage.indirect {
            if per_dispatch {
                if !run.is_empty() {
                    segments.push(Segment::Run(std::mem::take(&mut run)));
                }
                segments.push(Segment::Counted(stage, args));
            } else {
                let [grid, counted] = &stage.dispatches[..] else {
                    unreachable!(
                        "an indirect counted stage holds the args dispatch and the counted one"
                    )
                };
                run.push(Item::Plain(grid));
                run.push(Item::Indirect(counted, args));
            }
            continue;
        }
        for dispatch in &stage.dispatches {
            if dispatch.is_compute() {
                run.push(Item::Plain(dispatch));
            } else {
                if !run.is_empty() {
                    segments.push(Segment::Run(std::mem::take(&mut run)));
                }
                segments.push(Segment::Single(dispatch));
            }
        }
    }
    if !run.is_empty() {
        segments.push(Segment::Run(run));
    }
    segments
}

/// A copy that a frame will record: the staging buffer that holds the bytes (made when the frame is written), and the
/// buffer it goes into.
struct Upload {
    staging: wgpu::Buffer,
    target: wgpu::Buffer,
    bytes: u64,
}

/// A frame being written: its copies in the order of the calls, and the staging buffers of the ones already recorded,
/// which stay alive until the frame has run. The copies are recorded when the frame is, into its own encoder or a
/// caller's.
#[doc(hidden)]
#[derive(Default)]
pub struct GpuFrame {
    uploads: Vec<Upload>,
    staging: Vec<wgpu::Buffer>,
    /// The debug buffers of the stages the frame recorded (`GUST_DEBUG=1`, m15.dbg2b), once there is one. `None` for a
    /// frame with no debug kernel, which is every frame without the switch.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    debug: Option<DetachedDebug>,
    /// How many dispatches the stages recorded so far hold: where the next stage's first dispatch sits in the frame.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    dispatched: usize,
    /// The number the batch gave the frame (`BatchDevice::frame_number`), carried into its debug reports.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(super) number: Option<u64>,
}

/// A frame recorded into a caller's encoder: what it keeps alive until the caller reports its submission, and the
/// buffer that holds the epoch word the encoder copies when it runs.
#[doc(hidden)]
pub struct GpuEncoded {
    staging: Vec<wgpu::Buffer>,
    epoch: wgpu::Buffer,
    /// The frame's debug buffers: dropping this before the caller's submission is reported retires them.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    debug: Option<DetachedDebug>,
}

/// A frame that was submitted: the queue's index of it, whether the queue has finished it, what it must keep alive until
/// it has run, and, for a frame the caller submitted, the check that its encoder ran.
#[doc(hidden)]
#[derive(Clone)]
pub struct GpuSubmission {
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(super) index: wgpu::SubmissionIndex,
    done: Arc<Done>,
    pub(super) epoch: Option<Arc<Epoch>>,
    _staging: Arc<Vec<wgpu::Buffer>>,
    /// The frame's debug reports, shared by the clones of the submission: read by the first wait or completion, and
    /// waited for by the others (`GUST_DEBUG=1`, m15.dbg2b). `None` for a frame with no debug kernel.
    #[cfg(not(target_arch = "wasm32"))]
    debug: Option<Arc<FrameDebug>>,
}

impl HeadlessDevice {
    pub(super) fn new_frame() -> GpuFrame {
        GpuFrame::default()
    }

    pub(super) fn new_batch_encoder(&self) -> wgpu::CommandEncoder {
        self.device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("GUST batch frame encoder"),
            })
    }

    /// Collect the copy of `bytes` into `target`: the staging buffer is made now, the copy is recorded with the frame.
    fn collect_upload(
        &self,
        frame: &mut GpuFrame,
        target: &wgpu::Buffer,
        bytes: &[u8],
        label: &str,
    ) {
        let Some(staging) = stage_upload(&self.device, bytes, label) else {
            return;
        };
        frame.uploads.push(Upload {
            staging,
            target: target.clone(),
            bytes: bytes.len() as u64,
        });
    }

    /// Collect the copy of `data` into `target`, in the order of the frame's calls.
    pub(super) fn encode_write<T: GpuPod>(
        &self,
        frame: &mut GpuFrame,
        target: &Arc<GpuBuffer<T>>,
        data: &[T],
    ) -> Result<(), Error> {
        self.validate_buffer_device(&**target)?;
        let binding = target.bind(Access::ReadWrite, LengthRule::Shared);
        self.collect_upload(
            frame,
            binding.buffer(),
            pod_slice_as_bytes(data),
            "GUST batch write",
        );
        Ok(())
    }

    /// Collect the copy of `value` into the uniform `target`.
    pub(super) fn encode_uniform<T: GpuPod, U>(
        &self,
        frame: &mut GpuFrame,
        target: &U,
        value: &T,
    ) -> Result<(), Error>
    where
        U: Resource<Element = T, Device = Self, Kind = gust::kind::Uniform>,
    {
        let binding = target.bind(Access::ReadOnly, LengthRule::Independent);
        if binding.device_id != self.id {
            return Err(Error::ForeignPersistentBuffer);
        }
        self.collect_upload(
            frame,
            binding.buffer(),
            pod_slice_as_bytes(std::slice::from_ref(value)),
            "GUST batch extent record",
        );
        Ok(())
    }

    /// Record the collected copies into `encoder`, in order.
    pub(super) fn record_uploads(frame: &mut GpuFrame, encoder: &mut wgpu::CommandEncoder) {
        for Upload {
            staging,
            target,
            bytes,
        } in frame.uploads.drain(..)
        {
            record_upload_copy(encoder, &staging, &target, bytes);
            frame.staging.push(staging);
        }
    }

    /// Record the pass of a stage.
    pub(super) fn encode_stage(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        stage: &GpuStage,
    ) -> Result<(), Error> {
        match &stage.indirect {
            Some(args) => self.record_counted(encoder, &stage.dispatches, args, None),
            None => self.record_prepared(encoder, &stage.dispatches),
        }
    }

    /// Record the stages of a frame in order, the compute dispatches of neighbouring stages (and a library op's
    /// dispatches, a bounded counted stage's, and both dispatches of an indirect counted stage) in one compute pass. A
    /// `pixel` dispatch keeps its render pass and ends the run before it; under `force_pass_per_dispatch` every
    /// dispatch has a pass of its own. `stamps` write `begin` at the start of the first pass recorded and `end` at the
    /// end of the last.
    pub(super) fn encode_stages(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        stages: &[&GpuStage],
        stamps: Option<(&wgpu::QuerySet, Option<u32>, Option<u32>)>,
    ) -> Result<(), Error> {
        let segments = segments_of(stages, pass_per_dispatch_forced());
        let last = segments.len().saturating_sub(1);
        for (index, segment) in segments.iter().enumerate() {
            let (begin, end) = stamps.map_or((None, None), |(_, begin, end)| {
                (
                    (index == 0).then_some(begin).flatten(),
                    (index == last).then_some(end).flatten(),
                )
            });
            let pass_stamps = stamps.and_then(|(query_set, _, _)| {
                (begin.is_some() || end.is_some()).then_some(PassTimestamps {
                    query_set,
                    begin,
                    end,
                })
            });
            match segment {
                Segment::Run(run) if run.iter().any(|item| matches!(item, Item::Indirect(..))) => {
                    record_merged_run(encoder, run, pass_stamps);
                }
                Segment::Run(run) => {
                    let plain: Vec<&PreparedDispatch> = run.iter().map(Item::dispatch).collect();
                    encode_batch_passes(
                        &self.device,
                        encoder,
                        FRAME_PASS_LABEL,
                        &plain,
                        pass_stamps,
                    )?;
                }
                Segment::Single(dispatch) => {
                    crate::count_passes(1);
                    dispatch.encode(&self.device, encoder, FRAME_PASS_LABEL, pass_stamps)?;
                }
                Segment::Counted(stage, args) => self.record_counted(
                    encoder,
                    &stage.dispatches,
                    args,
                    stamps.map(|(query_set, _, _)| (query_set, begin, end)),
                )?,
            }
        }
        Ok(())
    }

    /// The seal's check (D410, `BatchDevice::seal_stages`): the debug read-back of the stages a frame at the built extents
    /// records, summed as [`begin_stages`](Self::begin_stages) sums it. `Error::DeviceLimit` when it is above the
    /// device's `max_buffer_size`.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn check_seal_stages(&self, stages: &[&GpuStage]) -> Result<(), Error> {
        let (count, bytes) = stages_readback(stages);
        crate::debug::check_readback_size(count, bytes, self.limits.max_buffer_size)
    }

    /// The stages of a frame are about to be recorded, in this order (m15.dbg2b, `BatchDevice::frame_stages_begin`): a
    /// stage that holds `GUST_DEBUG=1` buffers joins the frame's debug set, and the copies that reset the headers of its
    /// buffers go into `encoder` now, before any pass. The frame takes a batch number of the device at its first debug
    /// stage. A frame with no such stage does nothing here (one scan of the stages).
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn begin_stages(
        &self,
        frame: &mut GpuFrame,
        encoder: &mut wgpu::CommandEncoder,
        stages: &[&GpuStage],
    ) -> Result<(), Error> {
        let number = frame.number;
        // The frame's one read-back buffer holds the leases of all its stages: refused before anything is recorded for
        // them (m15.dbgbig). The seal refuses a batch that can never fit first (`seal_stages`, D410); this stays as the
        // defence for what the seal does not see (a resize or a guard flip, and the spare sync's own call).
        let (count, bytes) = frame
            .debug
            .as_ref()
            .map_or((0, 0), DetachedDebug::readback_totals);
        let (more_count, more_bytes) = stages_readback(stages);
        crate::debug::check_readback_size(
            count + more_count,
            bytes + more_bytes,
            self.limits.max_buffer_size,
        )?;
        for stage in stages {
            for part in &stage.debug {
                let debug = frame.debug.get_or_insert_with(|| {
                    let mut empty = self.detached_debug_empty();
                    empty.frame = number;
                    empty
                });
                debug.add_stage(part, frame.dispatched, encoder);
            }
            frame.dispatched += stage.dispatches.len();
        }
        Ok(())
    }

    /// Finish the encoder and make the frame's one counted queue submission.
    pub(super) fn submit_one(
        &self,
        frame: GpuFrame,
        #[cfg_attr(target_arch = "wasm32", allow(unused_mut))] mut encoder: wgpu::CommandEncoder,
    ) -> GpuSubmission {
        #[cfg(not(target_arch = "wasm32"))]
        let debug = frame.debug.map(|mut debug| {
            // After the stages and the tickets' copies: the frame's own submission carries them.
            debug.record_copies(self, &mut encoder);
            debug
        });
        let index = self.submit_counted([encoder.finish()]);
        self.submission_of(
            index,
            frame.staging,
            None,
            #[cfg(not(target_arch = "wasm32"))]
            debug,
        )
    }

    /// The caller's encoder holds the frame: record the epoch copy, and keep the staging buffers alive.
    pub(super) fn encoded_one(
        &self,
        frame: GpuFrame,
        encoder: &mut wgpu::CommandEncoder,
    ) -> GpuEncoded {
        // The copies of the debug buffers come before the epoch copy: the epoch word is the last step of the encoder, so
        // a word that says the encoder ran says the copies ran too.
        #[cfg(not(target_arch = "wasm32"))]
        let debug = frame.debug.map(|mut debug| {
            debug.record_copies(self, encoder);
            debug
        });
        #[cfg(target_arch = "wasm32")]
        let debug = frame.debug;
        // One source buffer per device; only the buffer the encoder copies it into is the frame's own.
        let source = self.pool.epoch_source(&self.device);
        let epoch = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("GUST batch epoch readback"),
            size: 4,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        record_upload_copy(encoder, &source, &epoch, 4);
        GpuEncoded {
            staging: frame.staging,
            epoch,
            debug,
        }
    }

    /// The caller submitted the encoder (`index` is what its `queue.submit` returned): start reading the epoch word.
    pub(super) fn encoded_submission(
        &self,
        encoded: GpuEncoded,
        index: &wgpu::SubmissionIndex,
    ) -> GpuSubmission {
        #[cfg_attr(target_arch = "wasm32", allow(unused_variables))]
        let GpuEncoded {
            staging,
            epoch,
            debug,
        } = encoded;
        self.submission_of(
            index.clone(),
            staging,
            Some(Epoch::start(epoch)),
            #[cfg(not(target_arch = "wasm32"))]
            debug,
        )
    }

    fn submission_of(
        &self,
        index: wgpu::SubmissionIndex,
        staging: Vec<wgpu::Buffer>,
        epoch: Option<Arc<Epoch>>,
        #[cfg(not(target_arch = "wasm32"))] debug: Option<DetachedDebug>,
    ) -> GpuSubmission {
        // The callback is registered right after the submission, so it fires when this frame has run, not when a later
        // one has: a batch with frames in flight waits for the oldest of them.
        let done = Arc::new(Done::default());
        let callback = Arc::clone(&done);
        self.queue.on_submitted_work_done(move || callback.finish());
        // The staging buffers are shared with the later clones of the submission; on `wasm32` wgpu's handles are not
        // `Send`, and the submission stays on its thread.
        #[allow(clippy::arc_with_non_send_sync)]
        let staging = Arc::new(staging);
        GpuSubmission {
            index,
            done,
            epoch,
            _staging: staging,
            #[cfg(not(target_arch = "wasm32"))]
            debug: debug.map(|debug| Arc::new(FrameDebug::new(debug))),
        }
    }

    /// Whether the encoder of a frame recorded into a caller's encoder ran whole, asked without waiting: the epoch word
    /// if its read has landed, else after one non-blocking poll of the device (the callbacks of the mappings run in a
    /// poll). The batch's own submission has no epoch: it is assumed to have run, as `submit` always did, and not
    /// checked. A failed mapping is `Some(false)`, the safe answer.
    pub(super) fn encoder_ran_of(&self, submission: &GpuSubmission) -> Option<bool> {
        let Some(epoch) = submission.epoch.as_ref() else {
            return Some(true);
        };
        let word = epoch.peek().or_else(|| {
            let _ = self.device.poll(wgpu::PollType::Poll);
            epoch.peek()
        });
        word.map(|word| word.unwrap_or(false))
    }

    /// A future that completes when `submission` has run: the queue's callback of that submission, completed while the
    /// future's polls poll the device (as a read-back's mapping is). It never waits.
    ///
    /// A frame with `GUST_DEBUG=1` stages also reads its debug reports before the future completes (m15.dbg2b): the
    /// first completion of the submission (or the first wait) reads them, and the others complete after that read ends.
    /// A read that fails is the error of the future that read. A failed poll of the device is [`Error::DeviceLost`]
    /// when the loss is recorded (as for a wait), else [`Error::Poll`]; so is a failed poll while the epoch word of a
    /// frame recorded into a caller's encoder is awaited (the frame's debug buffers are retired, and the error is the
    /// future's). The poll-error mapping is confirmed by reading only: in wgpu-core 30 a destroyed device never fails
    /// `PollType::Poll` and still completes its submitted work, so only a real hardware loss reaches it.
    pub(super) fn completion_of(
        &self,
        submission: &GpuSubmission,
    ) -> BoxFuture<Result<(), gust::map::Error>> {
        let device = self.device.clone();
        let done = Arc::clone(&submission.done);
        let lost = self.lost.clone();
        let completed = core::future::poll_fn(move |cx| {
            if let Err(error) = device.poll(wgpu::PollType::Poll) {
                // `DeviceLost` once the loss is recorded, as `wait_submission` gives through `poll_failed`.
                return Poll::Ready(Err(map_error(lost.poll_error(&device, &error))));
            }
            done.poll(cx.waker()).map(Ok)
        });
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(debug) = submission.debug.clone() {
            let handles = self.debug_handles();
            let epoch = submission.epoch.clone();
            let polling = self.device.clone();
            let slot = self.lost.clone();
            return Box::pin(async move {
                completed.await?;
                // A frame recorded into a caller's encoder is read only if its epoch word says the encoder ran. A
                // failed poll is the error of the future, as in the blocking wait (`DeviceLost` when recorded), and
                // the frame's leases are retired first.
                let ran = async move {
                    let Some(epoch) = epoch else {
                        return Ok(true);
                    };
                    core::future::poll_fn(move |cx| {
                        if let Err(error) = polling.poll(wgpu::PollType::Poll) {
                            return Poll::Ready(Err(slot.poll_error(&polling, &error)));
                        }
                        epoch.poll(cx.waker()).map(|word| Ok(word.unwrap_or(false)))
                    })
                    .await
                };
                FrameDebug::collect_async(debug, move |frame| async move {
                    match ran.await {
                        Ok(true) => return frame.collect_recorded_async(handles).await,
                        Ok(false) => frame.retire_silently(),
                        Err(error) => {
                            frame.retire_silently();
                            return Err(error);
                        }
                    }
                    Ok(())
                })
                .await
                .map_err(map_error)
            });
        }
        Box::pin(completed)
    }

    /// Block until `submission` has run, and then read its debug reports if it has any (m15.dbg2b): the first wait reads
    /// them, and a wait that comes while that read is going returns when it ends. A read that fails is the error of the
    /// wait that read; the other waits return `Ok`, as the waits of one job do.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn wait_submission(&self, submission: &GpuSubmission) -> Result<(), Error> {
        self.wait_for_submission(submission.index.clone())?;
        let Some(debug) = &submission.debug else {
            return Ok(());
        };
        debug.collect_blocking(|frame| {
            let ran = match submission.epoch.as_ref() {
                Some(epoch) => match self.epoch_ran_blocking(epoch) {
                    Ok(ran) => ran,
                    Err(error) => {
                        // Not read, and not recycled: the caller's encoder may still be submitted late.
                        frame.retire_silently();
                        return Err(error);
                    }
                },
                None => true,
            };
            if ran {
                return frame.collect_recorded_blocking(&self.debug_handles());
            }
            frame.retire_silently();
            Ok(())
        })
    }

    /// Whether the encoder of a frame recorded into a caller's encoder ran, once its epoch word has been read: polls the
    /// device until the word lands, for at most [`MAPPING_WAIT`](crate::completion::blocking::MAPPING_WAIT) (the limit
    /// of a blocking mapping).
    ///
    /// # Errors
    ///
    /// [`Error::DeviceLost`] (or [`Error::Poll`] with no loss recorded) when the device fails to poll, and
    /// [`Error::Map`] when the word has not landed within the limit (the encoder was not submitted, or not within
    /// the limit). The frame's debug reports are then not read, and its debug buffers are retired, not returned to the
    /// pool (`wait_submission` does it): an encoder that is submitted late must not write into buffers that were
    /// leased again.
    #[cfg(not(target_arch = "wasm32"))]
    fn epoch_ran_blocking(&self, epoch: &Epoch) -> Result<bool, Error> {
        let started = std::time::Instant::now();
        loop {
            if let Some(word) = epoch.peek() {
                return Ok(word.unwrap_or(false));
            }
            if let Err(error) = self.device.poll(wgpu::PollType::Poll) {
                return Err(self.poll_failed(&error));
            }
            if started.elapsed() >= crate::completion::blocking::MAPPING_WAIT {
                return Err(Error::Map(format!(
                    "the epoch word of a frame recorded into your encoder did not land {} s after the frame's \
                     submission finished: was the encoder submitted?",
                    crate::completion::blocking::MAPPING_WAIT.as_secs()
                )));
            }
            std::thread::yield_now();
        }
    }
}

/// Whether the queue has finished a submission, and the tasks waiting for it.
#[derive(Default)]
pub(super) struct Done {
    finished: AtomicBool,
    wakers: Mutex<Vec<Waker>>,
}

impl Done {
    pub(super) fn finish(&self) {
        let wakers = {
            let mut wakers = self.wakers.lock().unwrap_or_else(PoisonError::into_inner);
            self.finished.store(true, Ordering::Release);
            core::mem::take(&mut *wakers)
        };
        for waker in wakers {
            waker.wake();
        }
    }

    pub(super) fn poll(&self, waker: &Waker) -> Poll<()> {
        if self.finished.load(Ordering::Acquire) {
            return Poll::Ready(());
        }
        let mut wakers = self.wakers.lock().unwrap_or_else(PoisonError::into_inner);
        if self.finished.load(Ordering::Acquire) {
            return Poll::Ready(());
        }
        if !wakers.iter().any(|stored| stored.will_wake(waker)) {
            wakers.push(waker.clone());
        }
        Poll::Pending
    }
}

/// The epoch word of a frame the caller submitted: read once, shared by the frame's tickets. A word that is not
/// [`EPOCH`] means the copy never ran, so the frame's encoder was not submitted and the tickets' staging buffers hold
/// what an earlier frame left in them.
pub(super) struct Epoch {
    done: Done,
    outcome: Mutex<Option<Result<bool, String>>>,
}

impl Epoch {
    /// Request the mapping of the epoch buffer; the callback reads the word.
    fn start(buffer: wgpu::Buffer) -> Arc<Self> {
        let epoch = Arc::new(Self {
            done: Done::default(),
            outcome: Mutex::new(None),
        });
        let landed = Arc::clone(&epoch);
        let mapped = buffer.clone();
        buffer.map_async(wgpu::MapMode::Read, .., move |result| {
            let outcome = result.map_err(|error| error.to_string()).and_then(|()| {
                let view = mapped
                    .get_mapped_range(..)
                    .map_err(|error| error.to_string())?;
                let ran = view[..] == EPOCH.to_le_bytes();
                drop(view);
                mapped.unmap();
                Ok(ran)
            });
            *landed
                .outcome
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = Some(outcome);
            landed.done.finish();
        });
        epoch
    }

    /// What the word said, if it has been read: nothing is registered and nothing waits.
    pub(super) fn peek(&self) -> Option<Result<bool, String>> {
        self.outcome
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Whether the encoder ran, once the word has been read.
    pub(super) fn poll(&self, waker: &Waker) -> Poll<Result<bool, String>> {
        self.done.poll(waker).map(|()| {
            self.outcome
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone()
                .expect("the callback stores the outcome before it finishes")
        })
    }
}
