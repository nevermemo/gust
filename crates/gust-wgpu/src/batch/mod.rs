//! The GPU device's batch (plan m14.s2, slice s2a2): [`HeadlessDevice`] as a `gust::batch::BatchDevice`.
//!
//! A frame is recorded into one command encoder: its own at `submit`, or the caller's at `encode`. The writes of the
//! frame are encoded copies, the extent records of the stages with a parameter set in the frame (or left stale by an
//! earlier frame recorded into a caller's encoder, see `gust::batch::Encoded`) are encoded copies, then come
//! the passes of the stages in order, then the read-back copies of the tickets; `submit` finishes the encoder and makes
//! **one** counted queue submission ([`HeadlessDevice::gust_submissions`] rises by 1 whatever the number of stages and
//! tickets). One encoder per frame and ticket-before-submit are decision D251.
//!
//! Frames in flight (`in_flight(n)`) share the batch's one set of buffers and are kept apart by queue order
//! (decision D258): only a ticket owns per-frame storage, its staging buffer. So an input or parameter that a frame
//! does not write holds the value of the last frame that reached the queue, for every `n`. A frame recorded into a
//! caller's encoder follows `gust::batch::Encoded`: a reported frame's `set`s hold, a dropped frame's are discarded.
//! The batch stops recording a reported frame's parameters again once the epoch word of that frame, or of a later one,
//! has been read and says its encoder ran (`BatchDevice::encoder_ran`: at most one non-blocking poll per question, never
//! a wait); until then, and when the word says the encoder did not run, the next frames record them.
//!
//! A caller reads a batch's buffers on the GPU through `gust::batch::View` (`Batch::view`, decision D261): the batch's
//! own [`GpuBuffer`], bound with [`GpuBuffer::as_binding`] (the live elements, not the size class), as read-only
//! storage. A reader sees what the last frame recorded before its place in queue order left there: a pass recorded
//! into the same encoder after `FrameRun::encode` returned reads that frame, one recorded before `encode` reads the
//! frame before it, and one in a later submission reads the last frame submitted before it. A view carries no check
//! that a frame ran, so an encoder of a failed, dropped or misreported frame is dropped with its passes.
//!
//! The pieces are by concern: [`build`] seals a stage, [`frame`] records a frame and submits it, [`ticket`] reserves
//! and starts the read-backs. `shape` and `ops` hold what later slices add.

use std::sync::Arc;

use gust::batch::{BatchDevice, BoxFuture, DeviceTiming, FrameClock, FrameTiming, OpenedTiming};
use gust::map::{self, MapHost};
use gust::{Call, GpuPod, Kernel, Resource, Run, kind};

use crate::{Error, GpuBuffer, HeadlessDevice};

mod build;
mod counted;
mod frame;
mod ops;
mod shape;
mod slot;
mod ticket;
mod timing;

pub use build::GpuStage;
pub use frame::{GpuEncoded, GpuFrame, GpuSubmission};
pub use ticket::GpuRead;

/// The rows at and above which a block that says `fuse(auto);` runs an eligible pair as its fused kernel: 2^22, one
/// constant for every native adapter (the readings are in the guide's section on `fuse`). Below it the frame runs the
/// stages as written.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
const AUTO_FUSE_ROWS: u64 = 1 << 22;

impl HeadlessDevice {
    /// The bound of `fuse(auto);` on this device: `None` on `wasm32` (the pair is built as written, so `auto` is `off`
    /// there), else [`AUTO_FUSE_ROWS`] or the value a test installed.
    #[cfg(not(target_arch = "wasm32"))]
    fn auto_fuse_rows(&self) -> Option<u64> {
        Some(self.fuse_bound.unwrap_or(AUTO_FUSE_ROWS))
    }

    #[cfg(target_arch = "wasm32")]
    #[allow(clippy::unused_self)]
    fn auto_fuse_rows(&self) -> Option<u64> {
        None
    }

    /// Test support, outside the pre-1.0 promise (D111): the device with another bound for `fuse(auto);`, for the
    /// batches built on it afterwards. A bound is part of a batch from its seal.
    #[doc(hidden)]
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn with_fuse_bound(mut self, rows: u64) -> Self {
        self.fuse_bound = Some(rows);
        self
    }
}

impl BatchDevice for HeadlessDevice {
    type Prepared = GpuStage;
    type Frame = GpuFrame;
    type Encoder = wgpu::CommandEncoder;
    type Token = wgpu::SubmissionIndex;
    type Encoded = GpuEncoded;
    type Read<T: GpuPod> = GpuRead<T>;
    type Submission = GpuSubmission;

    fn prepare<K, R, const N: usize>(
        &self,
        keep: R,
        build: impl for<'o> Fn(&'o R) -> Call<'o, Self, K, N> + 'static,
    ) -> Result<GpuStage, Error>
    where
        Self: Run<K, N>,
        K: Kernel,
        R: 'static,
    {
        self.prepare_stage(keep, build)
    }

    fn fuses(&self, kernel: &gust::KernelDescriptor) -> bool {
        self.fused_kernel_fits(kernel)
    }

    fn fuse_bound(&self) -> Option<u64> {
        self.auto_fuse_rows()
    }

    fn begin_frame(&self) -> Result<GpuFrame, Error> {
        Ok(Self::new_frame())
    }

    fn frame_number(&self, frame: &mut GpuFrame, number: u64) {
        frame.number = Some(number);
    }

    fn label_stage(&self, prepared: &mut GpuStage, label: &str) {
        for part in &prepared.debug {
            part.set.set_label(label);
        }
    }

    fn frame_write<T: GpuPod>(
        &self,
        frame: &mut GpuFrame,
        target: &Arc<GpuBuffer<T>>,
        data: &[T],
    ) -> Result<(), Error> {
        self.encode_write(frame, target, data)
    }

    fn frame_uniform<T: GpuPod, U>(
        &self,
        frame: &mut GpuFrame,
        target: &Arc<U>,
        value: T,
    ) -> Result<(), Error>
    where
        U: Resource<Element = T, Device = Self, Kind = kind::Uniform> + 'static,
    {
        self.encode_uniform(frame, &**target, &value)
    }

    fn new_encoder(&self) -> wgpu::CommandEncoder {
        self.new_batch_encoder()
    }

    fn frame_uploads(
        &self,
        frame: &mut GpuFrame,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<(), Error> {
        Self::record_uploads(frame, encoder);
        Ok(())
    }

    fn frame_stages_begin(
        &self,
        frame: &mut GpuFrame,
        encoder: &mut wgpu::CommandEncoder,
        stages: &[&GpuStage],
    ) -> Result<(), Error> {
        #[cfg(not(target_arch = "wasm32"))]
        self.begin_stages(frame, encoder, stages)?;
        #[cfg(target_arch = "wasm32")]
        let _ = (frame, encoder, stages);
        Ok(())
    }

    fn seal_stages(&self, stages: &[&GpuStage]) -> Result<(), Error> {
        #[cfg(not(target_arch = "wasm32"))]
        self.check_seal_stages(stages)?;
        #[cfg(target_arch = "wasm32")]
        let _ = stages;
        Ok(())
    }

    fn frame_stage(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        stage: &GpuStage,
    ) -> Result<(), Error> {
        self.encode_stage(encoder, stage)
    }

    fn frame_stages(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        stages: &[&GpuStage],
    ) -> Result<(), Error> {
        self.encode_stages(encoder, stages, None)
    }

    fn frame_stages_timed(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        stages: &[&GpuStage],
        clock: &mut FrameClock,
        begin: Option<u32>,
        end: Option<u32>,
    ) -> Result<(), Error> {
        self.encode_stages_timed(encoder, stages, clock, begin, end)
    }

    fn reserve_read<T: GpuPod>(&self, source: &Arc<GpuBuffer<T>>) -> Result<GpuRead<T>, Error> {
        self.reserve(source)
    }

    fn frame_read<T: GpuPod>(&self, encoder: &mut wgpu::CommandEncoder, read: &mut GpuRead<T>) {
        read.encode_copy(encoder);
    }

    fn submit_frame(
        &self,
        frame: GpuFrame,
        encoder: wgpu::CommandEncoder,
    ) -> Result<GpuSubmission, Error> {
        Ok(self.submit_one(frame, encoder))
    }

    fn encoded_frame(
        &self,
        frame: GpuFrame,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<GpuEncoded, Error> {
        Ok(self.encoded_one(frame, encoder))
    }

    fn encoded_submitted(
        &self,
        encoded: GpuEncoded,
        token: &wgpu::SubmissionIndex,
    ) -> GpuSubmission {
        self.encoded_submission(encoded, token)
    }

    fn encoder_ran(&self, submission: &GpuSubmission) -> Option<bool> {
        self.encoder_ran_of(submission)
    }

    fn begin_read<T: GpuPod + Send>(
        &self,
        read: GpuRead<T>,
        submission: &GpuSubmission,
    ) -> BoxFuture<Result<Option<Vec<T>>, map::Error>> {
        self.start_ticket(read, submission)
    }

    fn completion(&self, submission: &GpuSubmission) -> BoxFuture<Result<(), map::Error>> {
        self.completion_of(submission)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn wait(&self, submission: &GpuSubmission) -> Result<(), Error> {
        self.wait_submission(submission)
    }

    fn timing_open(
        &self,
        level: FrameTiming,
        stages: usize,
        in_flight: usize,
    ) -> Option<OpenedTiming> {
        self.open_timing(level, stages, in_flight)
    }

    fn stage_passes(&self, stage: &GpuStage) -> usize {
        stage.dispatches.len()
    }

    fn frame_clock(&self, timing: &DeviceTiming) -> Option<FrameClock> {
        Self::take_clock(timing)
    }

    fn frame_stage_timed(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        stage: &GpuStage,
        clock: &mut FrameClock,
        begin: Option<u32>,
        end: Option<u32>,
    ) -> Result<(), Error> {
        self.encode_stage_timed(encoder, stage, clock, begin, end)
    }

    fn frame_clock_end(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        clock: &mut FrameClock,
        slots: u32,
    ) {
        Self::end_clock(encoder, clock, slots);
    }

    fn begin_time(
        &self,
        clock: FrameClock,
        submission: &GpuSubmission,
    ) -> BoxFuture<Result<Option<Vec<u64>>, map::Error>> {
        self.start_time(clock, submission)
    }
}

/// The map error of a failure of this device, for the futures of a frame.
fn map_error(error: Error) -> map::Error {
    <HeadlessDevice as MapHost>::map_error(error)
}

/// The auto traits of the public frame types, checked at compile time (m15.dbg2b: the debug buffers of a frame ride in
/// `GpuFrame`, `GpuEncoded` and `GpuSubmission` and must add nothing to what they were; each check also holds on the
/// tree before that slice). A stage was never `Send` or `Sync` (it keeps a `Box<dyn Any>`), and still is not. The
/// future `BatchDevice::completion` returns is `BoxFuture`, which is `Send` by its type, so the trait impl would not
/// compile if the debug read made it otherwise.
#[cfg(not(target_arch = "wasm32"))]
mod auto_traits {
    use super::{GpuEncoded, GpuFrame, GpuStage, GpuSubmission};

    const fn send_and_sync<T: Send + Sync>() {}

    /// Ambiguous (a compile error) for a type that is `Send`: the usual trick for "must not be".
    trait AmbiguousIfSend<A> {
        fn check() {}
    }
    impl<T: ?Sized> AmbiguousIfSend<()> for T {}
    impl<T: ?Sized + Send> AmbiguousIfSend<u8> for T {}

    trait AmbiguousIfSync<A> {
        fn check() {}
    }
    impl<T: ?Sized> AmbiguousIfSync<()> for T {}
    impl<T: ?Sized + Sync> AmbiguousIfSync<u8> for T {}

    const _: () = {
        send_and_sync::<GpuFrame>();
        send_and_sync::<GpuEncoded>();
        send_and_sync::<GpuSubmission>();
    };

    #[allow(dead_code)]
    fn a_stage_is_neither_send_nor_sync() {
        <GpuStage as AmbiguousIfSend<_>>::check();
        <GpuStage as AmbiguousIfSync<_>>::check();
    }
}
