//! A sealed batch of stages: `gpu_batch!` (plan m14.s2, slice s2a2).
//!
//! ```text
//! let (mut batch, h) = gust::gpu_batch!("exposure", on(&device); in_flight(1); |b| {
//!     let size = b.param::<(u32, u32)>((16, 8));
//!     let pixels = b.input::<Vec4>(&size);
//!     let lum = gust::gpu_task!(&size, |x, y| -> f32 { pixels[(x, y)].x * 2.0 });
//!     Handles { size, pixels, lum }
//! })?;
//! let mut f = batch.begin().await?;
//! f.write(&h.pixels, &image)?;
//! let out = f.ticket(&h.lum)?;
//! f.submit()?;
//! let values = out.await?;
//! ```
//!
//! The block is the build scope: the inputs, parameters and stages it records belong to the batch, and when it ends the
//! batch is validated once and sealed (the structure is frozen, the data stays writable). A frame
//! ([`FrameRun`]) is one trip to the device: `write` and `set` change the data, `ticket` reserves a read-back, `submit`
//! makes one queue submission for all of it and returns a [`Submitted`]. The batch is generic over a [`BatchDevice`]
//! with two implementations: the GPU device (`gust_wgpu::HeadlessDevice`) and [`CpuDevice`](crate::cpu::CpuDevice),
//! which runs the stages in order at `submit` and has its tickets ready then.
//!
//! A batch keeps up to `in_flight(n)` frames in flight (1 to 4; `in_flight(1)` when the option is left out): a frame
//! is submitted while the ones before it may still be running, and [`Batch::begin`] waits only when `n` frames are
//! already in flight, for the oldest. The frames share the batch's one set of buffers and run in the order they were
//! submitted (decision D258), so the batch's data persists from frame to frame: an input or parameter that a frame
//! does not `write` or `set` holds the value of the last frame that reached the queue, whatever `n` is, on both
//! devices. A frame recorded into a caller's encoder follows [`Encoded`]: a reported frame's `set`s hold, a dropped
//! frame's are discarded. A frame records the extent record of a stage only when a parameter of the stage was set in
//! it; after a frame recorded into a caller's encoder, the parameters that frame set stay on the list of the ones a
//! later frame records again, until the device reports (without anyone waiting) that the encoder of that frame or of a
//! later one ran whole, or a frame made by `submit` clears it. A frame's tickets read that frame's results; a
//! later frame's writes never reach an earlier frame.
//!
//! **Resize (slice s2b).** A parameter that sizes an input or a stage can be `set` to a new shape between frames, and
//! what depends on it follows: [`FrameRun::set`] makes new, zeroed buffers (an input holds zeros until the frame writes
//! it: nothing is carried over), prepares the stages that bind them again (their workgroup counts follow the new
//! extents) and, when the frame is submitted or encoded, moves the batch's [`generation`](Batch::generation). A shape
//! can also be a [`Derived`] value (`p.map(..)`, `p.count()`), which the CPU recomputes at each `set` of its parameter:
//! no stage or GPU pass counts anything. A frame `set`s the shape first and `write`s after: a `set` that would change a
//! buffer the frame has already written or read is [`Error::ShapeMismatch`]. A library op stage follows a resize too
//! (slice s2b2): the op's plan for the new length is built inside the `set`, and the outputs that follow the operand
//! (those of `scan` and `compact`) are replaced and move the generation. The batch keeps the plans of the last two
//! lengths of each op stage, so a `set` back to a kept length builds no plan; a new plan is kept only with a frame the
//! device took. An op stage's length is that of its first operand (a resize that changes only a later operand is a
//! device error from the `set`, and the frame is unchanged). The allocation rule: a `set` that resizes may take
//! submissions of its own (the zeroed new buffers and the scratch of a new plan are cleared inside the call), a `set`
//! that finds a kept plan takes one per replaced buffer and no more, and the frame that follows is exactly one
//! submission, like any frame (D251).
//!
//! **Frame timing.** [`Builder::frame_timing`] (the option `b.frame_timing(FrameTiming::Frame)` in the block) lets a
//! batch report the GPU time of the frames that ask: [`FrameRun::time`] returns a [`FrameTime`], a ticket-like future of
//! the [`FrameTimes`] (the span from the begin of the frame's first pass to the end of its last, and at level
//! [`FrameTiming::Passes`] one entry per stage that has a pass). The timestamp objects are made when the batch is
//! sealed, only for a level that is not `Off` and only on a device with timestamp queries; [`Batch::frame_timing`]
//! says which. A frame that did not ask records nothing. Timing adds timestamp writes to the passes that exist, plus
//! one resolve and one copy in the frame's encoder; it never adds a submission. At level `Off` and `Frame` it does not
//! change the passes either. At level [`FrameTiming::Passes`] it does on a device that puts the dispatches of
//! neighbouring stages into one pass (the GPU device does) but cannot write a timestamp inside a pass (a browser device,
//! or a native one opened without `TIMESTAMP_QUERY_INSIDE_PASSES`): it records every stage in passes of its own, so that
//! each stage has a begin and an end, and the frame is not the one that runs untimed or at `Frame`. The per-stage times
//! then include the pass boundary a stage would otherwise share, and their sum can exceed the `Frame` time. A native
//! device with the feature records the frame as untimed and stamps each stage's begin and end inside the passes.
//! In the browser a batch times its frames where the adapter grants `timestamp-query` (pass boundaries only, as above), and
//! the values are quantized by the browser (measured 65536 ns on Chrome 158, Radeon 890M only; RTX 5090 pending).
//!
//! A caller reads a batch's buffers on the GPU through a [`View`] ([`Batch::view`], decision D261): the batch's own
//! buffer, kept alive by the view, with the batch's [`generation`](Batch::generation). What a reader sees follows the
//! queue order of D258: a pass recorded into the same encoder after [`FrameRun::encode`] returned reads that frame, a
//! pass recorded before `encode` reads the frame before it, and a pass in a later submission reads the last frame
//! submitted before it; a view carries no check that a frame ran. Bind a view as read-only storage (a documented rule,
//! not a check). A zero-length buffer keeps one placeholder element, as GUST's own bindings of an empty buffer do, so a
//! reader uses [`View::len`] and not the shader's `arrayLength`.

use core::any::Any;
use core::cell::{Cell, RefCell};
use core::future::Future;
use core::pin::Pin;
use std::collections::VecDeque;
use std::rc::Rc;
use std::sync::{
    Arc, Mutex, PoisonError,
    atomic::{AtomicU64, Ordering},
};

use crate::map::{self, MapHost};
use crate::{Call, GpuPod, Kernel, Resource, Run, kind};

mod counted;
mod element;
mod frame;
mod ops;
mod shape;
mod slot;
mod stale;
mod timing;
mod view;

#[doc(hidden)]
pub use counted::{CountedDevice, GROUP_LIMIT, grid_of, set_counted_launch};
#[doc(hidden)]
pub use counted::{CountedLaunch, counted_launch};
pub use element::{Element, InvalidWord};
#[doc(hidden)]
pub use element::{pack_enum, unpack_enum};
#[cfg(not(target_arch = "wasm32"))]
pub use frame::Blocking;
pub use frame::{Encoded, FrameRun, Submitted, Ticket};
pub use ops::{Empty, Op, OpDraft, Operands, Outputs};
use ops::{OpPlan, PLANS_KEPT};
use shape::Rule;
pub use shape::{D1, D2, Derived, IntoShape, ParamType, Rank};
#[doc(hidden)]
pub use shape::{Derive, Layout, ShapeSource, Value, Values};
use stale::Stale;
use timing::TimingState;
#[doc(hidden)]
pub use timing::{DeviceTiming, FrameClock, OpenedTiming};
pub use timing::{FrameTime, FrameTimes, FrameTiming, PassTime, TimingInfo};
pub use view::View;

/// A boxed future: `Send` on native targets, where a [`Ticket`] must be, and not on `wasm32`, whose handles are not.
#[cfg(not(target_arch = "wasm32"))]
pub type BoxFuture<T> = Pin<Box<dyn Future<Output = T> + Send>>;

/// A boxed future: `Send` on native targets, where a [`Ticket`] must be, and not on `wasm32`, whose handles are not.
#[cfg(target_arch = "wasm32")]
pub type BoxFuture<T> = Pin<Box<dyn Future<Output = T>>>;

/// Why a batch call failed. Each variant names the batch and, where one applies, the stage by the name of its `let`.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// A recording call came after the seal (a [`Builder`] kept beyond its block).
    Sealed {
        /// The batch.
        batch: String,
    },
    /// A `gpu_batch!` was started while another one was being built on this thread.
    NestedBuild {
        /// The batch that was being started.
        batch: String,
    },
    /// A handle of another batch was used.
    Foreign {
        /// The batch that was used wrongly.
        batch: String,
        /// The stage, input or parameter that took the handle (or the data call's target).
        stage: String,
    },
    /// A stage binds one buffer both read-only and read-write.
    Hazard {
        /// The batch.
        batch: String,
        /// The stage.
        stage: String,
        /// The buffer, by the name of its `let`.
        buffer: String,
    },
    /// A later stage writes a buffer that a library op made: the op's outputs are its alone to write.
    Overwrite {
        /// The batch.
        batch: String,
        /// The later stage that writes the buffer.
        stage: String,
        /// The stage of the op that made it.
        op: String,
        /// The buffer, by the name of its `let`.
        buffer: String,
    },
    /// A library op that has no value over zero elements (`min`, `max`) ran over none: the frame was refused before
    /// anything was encoded.
    Empty {
        /// The batch.
        batch: String,
        /// The stage of the op.
        stage: String,
    },
    /// A data call does not fit the shape the frame has: a `write` of another length, or a `set` that would change the
    /// shape of a buffer the frame has already written or read.
    ShapeMismatch {
        /// The batch.
        batch: String,
        /// The input or parameter.
        stage: String,
        /// What the batch (or the frame) has.
        expected: String,
        /// What the call brought.
        found: String,
    },
    /// A ticket's frame was never submitted: it was dropped, or its submission failed.
    NotSubmitted {
        /// The batch.
        batch: String,
    },
    /// A handle the block did not return was used.
    NotOutput {
        /// The batch.
        batch: String,
        /// The stage, input or parameter.
        stage: String,
    },
    /// A view was asked of a deferred target that can hold writes not yet merged (no stage of the list touches it after
    /// its last writer): write `b.flush(&target)` after the last writer to make it merged when a frame ends.
    Pending {
        /// The batch.
        batch: String,
        /// The deferred target.
        stage: String,
    },
    /// A deferred write was asked of a handle that is not a deferred target (`b.deferred`).
    NotDeferred {
        /// The batch.
        batch: String,
        /// The handle's name.
        stage: String,
    },
    /// The stage recorded for a deferred writer is not the one its sync belongs to (a recording path put another stage
    /// between them), so the writes would never be merged.
    DeferredWriter {
        /// The batch.
        batch: String,
        /// The deferred target.
        stage: String,
    },
    /// A `write` named a stage that is not an input.
    NotInput {
        /// The batch.
        batch: String,
        /// The stage.
        stage: String,
    },
    /// `begin` while the frame before it was neither submitted nor dropped.
    FrameLive {
        /// The batch.
        batch: String,
    },
    /// A read-back of an enum handle held a word that is no variant of the enum (D275): a ticket or a `read` reports
    /// the lowest such index, row-major for a 2-D handle, and the word. The ticket is taken; the frame's other tickets
    /// resolve as they would, and the batch stays usable.
    InvalidEnum {
        /// The batch.
        batch: String,
        /// The stage or input the words were read from.
        stage: String,
        /// The index of the first word that is no variant.
        index: usize,
        /// That word.
        word: u32,
    },
    /// The count of a counted stage is not one element: it names a buffer of another length.
    NotCount {
        /// The batch.
        batch: String,
        /// The counted stage.
        stage: String,
        /// The buffer named as its count, by the name of its `let`.
        buffer: String,
        /// The number of elements it has.
        len: usize,
    },
    /// The device refused a stage when the batch was built (a limit of the device, a binding it cannot make): the
    /// stage is named by its `let`, and `source` is the device's own error.
    StageDevice {
        /// The batch.
        batch: String,
        /// The stage.
        stage: String,
        /// The device's error.
        source: map::Error,
    },
    /// The device failed.
    Device(map::Error),
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Sealed { batch } => {
                write!(f, "batch `{batch}` is sealed: its structure cannot change")
            }
            Self::NestedBuild { batch } => write!(
                f,
                "batch `{batch}` was started inside the build block of another batch"
            ),
            Self::Foreign { batch, stage } => write!(
                f,
                "`{stage}` of batch `{batch}` took a handle that belongs to another batch"
            ),
            Self::Hazard {
                batch,
                stage,
                buffer,
            } => write!(
                f,
                "stage `{stage}` of batch `{batch}` binds `{buffer}` read-only and read-write"
            ),
            Self::Overwrite {
                batch,
                stage,
                op,
                buffer,
            } => write!(
                f,
                "stage `{stage}` of batch `{batch}` writes `{buffer}`, which is an output of the op stage `{op}`"
            ),
            Self::Empty { batch, stage } => write!(
                f,
                "stage `{stage}` of batch `{batch}` is an operation over zero elements and has no value there"
            ),
            Self::ShapeMismatch {
                batch,
                stage,
                expected,
                found,
            } => write!(
                f,
                "`{stage}` of batch `{batch}` has {expected} and the call brought {found}"
            ),
            Self::NotSubmitted { batch } => {
                write!(f, "the frame of batch `{batch}` was never submitted")
            }
            Self::NotOutput { batch, stage } => write!(
                f,
                "`{stage}` of batch `{batch}` is not among the handles the build block returned"
            ),
            Self::Pending { batch, stage } => write!(
                f,
                "`{stage}` of batch `{batch}` is a deferred target that can hold writes not merged yet when a frame ends, \
                 so a view of it would read them unmerged: write `b.flush(&{stage});` after its last writer"
            ),
            Self::NotDeferred { batch, stage } => write!(
                f,
                "`{stage}` of batch `{batch}` is not a deferred target (declare it with `b.deferred::<T, LastWriter>(n)`)"
            ),
            Self::DeferredWriter { batch, stage } => write!(
                f,
                "the writer of the deferred target `{stage}` of batch `{batch}` was not the stage recorded last, so its \
                 writes would never be merged"
            ),
            Self::NotInput { batch, stage } => {
                write!(
                    f,
                    "`{stage}` of batch `{batch}` is not an input, so it cannot be written"
                )
            }
            Self::FrameLive { batch } => write!(
                f,
                "batch `{batch}` has a frame that is neither submitted nor dropped (one frame is in flight)"
            ),
            Self::InvalidEnum {
                batch,
                stage,
                index,
                word,
            } => write!(
                f,
                "`{stage}` of batch `{batch}` holds the word {word} at index {index}, which is no variant of its enum"
            ),
            Self::NotCount {
                batch,
                stage,
                buffer,
                len,
            } => write!(
                f,
                "stage `{stage}` of batch `{batch}` is counted by `{buffer}`, which has {len} elements: a count is one `u32`"
            ),
            Self::StageDevice {
                batch,
                stage,
                source,
            } => write!(f, "stage `{stage}` of batch `{batch}`: {source}"),
            Self::Device(error) => write!(f, "device: {error}"),
        }
    }
}

impl core::error::Error for Error {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::StageDevice { source, .. } | Self::Device(source) => Some(source),
            _ => None,
        }
    }
}

impl From<map::Error> for Error {
    fn from(error: map::Error) -> Self {
        Self::Device(error)
    }
}

/// What a device must offer to run a batch. Implemented by `gust_wgpu::HeadlessDevice` and by
/// [`CpuDevice`](crate::cpu::CpuDevice). Macro support: the surface is the batch's, not a stable one for other
/// devices.
#[doc(hidden)]
pub trait BatchDevice: MapHost + Sized + 'static {
    /// A stage that was sealed with the batch.
    type Prepared;
    /// What one frame collects before it is recorded: its writes and parameter records, in the order of the calls.
    type Frame;
    /// What a frame is recorded into: on the GPU the command encoder of the queue submission (the frame's own, or the
    /// caller's for [`FrameRun::encode`]), on the CPU the list of steps that run at the submission.
    type Encoder;
    /// What the caller of [`FrameRun::encode`] reports after its own submission: on the GPU the index of the queue
    /// submission, on the CPU the job of the encoder it ran.
    type Token;
    /// What a frame recorded into a caller's encoder keeps until the caller reports its submission.
    type Encoded;
    /// A reserved read-back of a buffer.
    type Read<T: GpuPod>: 'static;
    /// What a submitted frame waits for.
    type Submission: Clone;

    /// Seal the kernel call that `build` makes over `keep`.
    ///
    /// # Errors
    ///
    /// The device's refusal of the call.
    fn prepare<K, R, const N: usize>(
        &self,
        keep: R,
        build: impl for<'o> Fn(&'o R) -> Call<'o, Self, K, N> + 'static,
    ) -> Result<Self::Prepared, Self::Error>
    where
        Self: Run<K, N>,
        K: Kernel,
        R: 'static;

    /// Whether a stage that fuses two siblings into the kernel `kernel` runs on this device: the device fuses at all
    /// (the GPU does, the CPU twin keeps every stage as written) and the fused kernel passes the launch limits of the
    /// device as it was opened. A pair for which this is false is built as its two members, so fusion never turns a
    /// batch that builds into one that is refused.
    fn fuses(&self, _kernel: &crate::KernelDescriptor) -> bool {
        false
    }

    /// The rows at and above which a block that says `fuse(auto);` runs an eligible pair as its fused kernel, and below
    /// which it runs the two stages as written. `None` (the default): `fuse(auto);` behaves as `fuse(off);` on this
    /// device. `Some(0)`: always the fused kernel, where [`fuses`](Self::fuses) says the device runs it.
    fn fuse_bound(&self) -> Option<u64> {
        None
    }

    /// Start a frame.
    ///
    /// # Errors
    ///
    /// The device's failure to make one.
    fn begin_frame(&self) -> Result<Self::Frame, Self::Error>;

    /// Record a copy of `data` into `target`, in the order of the frame's calls.
    ///
    /// # Errors
    ///
    /// The device's failure to record it.
    fn frame_write<T: GpuPod>(
        &self,
        frame: &mut Self::Frame,
        target: &Arc<Self::Buffer<T>>,
        data: &[T],
    ) -> Result<(), Self::Error>
    where
        Self::Buffer<T>: 'static;

    /// Record a copy of `value` into the uniform `target`.
    ///
    /// # Errors
    ///
    /// The device's failure to record it.
    fn frame_uniform<T: GpuPod, U>(
        &self,
        frame: &mut Self::Frame,
        target: &Arc<U>,
        value: T,
    ) -> Result<(), Self::Error>
    where
        U: Resource<Element = T, Device = Self, Kind = kind::Uniform> + 'static;

    /// An encoder of the device's own, for a frame that is submitted with [`FrameRun::submit`].
    fn new_encoder(&self) -> Self::Encoder;

    /// Record the frame's writes and parameter records into `encoder`, in the order of the calls.
    ///
    /// # Errors
    ///
    /// The device's failure to record them.
    fn frame_uploads(
        &self,
        frame: &mut Self::Frame,
        encoder: &mut Self::Encoder,
    ) -> Result<(), Self::Error>;

    /// Record the dispatch of a stage.
    ///
    /// # Errors
    ///
    /// The device's failure to record it. What the encoder holds then is the device's to document.
    fn frame_stage(
        &self,
        encoder: &mut Self::Encoder,
        stage: &Self::Prepared,
    ) -> Result<(), Self::Error>;

    /// Reserve the read-back of `source`.
    ///
    /// # Errors
    ///
    /// The device's failure to reserve it.
    fn reserve_read<T: GpuPod>(
        &self,
        source: &Arc<Self::Buffer<T>>,
    ) -> Result<Self::Read<T>, Self::Error>
    where
        Self::Buffer<T>: 'static;

    /// Record the copy of a reserved read-back, after the stages.
    fn frame_read<T: GpuPod>(&self, encoder: &mut Self::Encoder, read: &mut Self::Read<T>);

    /// Submit the frame with its own encoder: one queue submission on the GPU, the recorded steps in order on the CPU.
    ///
    /// # Errors
    ///
    /// The device's failure to submit it.
    fn submit_frame(
        &self,
        frame: Self::Frame,
        encoder: Self::Encoder,
    ) -> Result<Self::Submission, Self::Error>;

    /// The frame was recorded into a caller's encoder: what it keeps until the caller reports its submission. On the
    /// GPU this also records the epoch word that tells a ticket whether the encoder ran.
    ///
    /// # Errors
    ///
    /// The device's failure to record it.
    fn encoded_frame(
        &self,
        frame: Self::Frame,
        encoder: &mut Self::Encoder,
    ) -> Result<Self::Encoded, Self::Error>;

    /// The caller submitted the encoder: the submission of the frame.
    fn encoded_submitted(&self, encoded: Self::Encoded, token: &Self::Token) -> Self::Submission;

    /// The values of a reserved read-back, after the submission that carried its copy: `None` when the copy never ran
    /// (the caller's encoder was dropped, or never submitted).
    fn begin_read<T: GpuPod + Send>(
        &self,
        read: Self::Read<T>,
        submission: &Self::Submission,
    ) -> BoxFuture<Result<Option<Vec<T>>, map::Error>>;

    /// Whether the encoder that carried this frame has run whole, asked without waiting. `None` (the default): not
    /// known yet, or never known. `Some(true)`: the frame ran, so every record it carried, and every one before it in
    /// queue order, is on the device. `Some(false)`: it did not, or the check failed. A frame made by `submit_frame`
    /// should answer `Some(true)` (the batch's own command buffer is assumed to have run, as `submit` always did; it is
    /// not checked). The batch uses it to stop recording a parameter again once the device holds it.
    ///
    /// The contract for implementors:
    ///
    /// * Answer `Some(true)` only on evidence carried by that frame's own encoder (a word its last step wrote, as the
    ///   GPU's epoch copy and the twin's flag do), never from the token the caller reported or from the submission's
    ///   index: a reported token says nothing about the encoder, which may have been dropped or never submitted.
    /// * It must not block. It may do a non-blocking poll of the device.
    /// * A device that answers `None` keeps up to four submissions (and what they own, such as staging buffers) alive
    ///   until a frame made by `submit` clears them, and the stale parameters are then recorded in every frame, as
    ///   before this method existed.
    fn encoder_ran(&self, _submission: &Self::Submission) -> Option<bool> {
        None
    }

    /// A future that completes when the submission has run.
    fn completion(&self, submission: &Self::Submission) -> BoxFuture<Result<(), map::Error>>;

    /// Block until the submission has run. Not on `wasm32`, where nothing may block.
    ///
    /// # Errors
    ///
    /// The device's failure to wait.
    #[cfg(not(target_arch = "wasm32"))]
    fn wait(&self, submission: &Self::Submission) -> Result<(), Self::Error>;

    /// Make the timing objects of a batch of `stages` stages that keeps `in_flight` frames, or `None` when this device
    /// cannot time frames (no timestamp queries, the CPU twin). Called once, when the batch is sealed, and
    /// only for a level that is not [`FrameTiming::Off`].
    fn timing_open(
        &self,
        _level: FrameTiming,
        _stages: usize,
        _in_flight: usize,
    ) -> Option<OpenedTiming> {
        None
    }

    /// How many dispatches the stage has: a stage with none is not timed (the count of entries at level `Passes`).
    fn stage_passes(&self, _stage: &Self::Prepared) -> usize {
        0
    }

    /// Take what one timed frame records into, or `None` when the device has nothing free for it (no frame is then
    /// timed).
    fn frame_clock(&self, _timing: &DeviceTiming) -> Option<FrameClock> {
        None
    }

    /// [`frame_stage`](Self::frame_stage) of a timed frame at level [`FrameTiming::Passes`]: timestamp slot `begin` is
    /// written at the start of the stage and slot `end` at its end, where given. A device that can stamp inside a pass
    /// may keep a pass open from one call to the next, or to [`frame_clock_end`](Self::frame_clock_end), so that
    /// neighbouring stages share it; the caller therefore records nothing else into the encoder between these calls.
    /// (A stage with no dispatch is recorded with `frame_stage` between them and records nothing, which is why that is
    /// safe.)
    ///
    /// # Errors
    ///
    /// As `frame_stage`.
    fn frame_stage_timed(
        &self,
        encoder: &mut Self::Encoder,
        stage: &Self::Prepared,
        _clock: &mut FrameClock,
        _begin: Option<u32>,
        _end: Option<u32>,
    ) -> Result<(), Self::Error> {
        self.frame_stage(encoder, stage)
    }

    /// Record the dispatches of the stages of a frame, in stage order and in one call, when the frame is not timed per
    /// stage (untimed, or timed at level [`FrameTiming::Frame`]): a device that can put the dispatches of neighbouring
    /// stages into one pass does it here. The default records each stage with [`frame_stage`](Self::frame_stage), which
    /// is what a device without such a form does.
    ///
    /// # Errors
    ///
    /// As `frame_stage`.
    fn frame_stages(
        &self,
        encoder: &mut Self::Encoder,
        stages: &[&Self::Prepared],
    ) -> Result<(), Self::Error> {
        stages
            .iter()
            .try_for_each(|stage| self.frame_stage(encoder, stage))
    }

    /// [`frame_stages`](Self::frame_stages) of a frame timed at level [`FrameTiming::Frame`]: `begin` is written at the
    /// start of the first pass this call records and `end` at the end of the last, where given, and the passes are those
    /// of the untimed frame. The stages all have a pass. The default records the stages one by one with
    /// [`frame_stage_timed`](Self::frame_stage_timed), the first carrying `begin` and the last `end`.
    ///
    /// # Errors
    ///
    /// As `frame_stage`.
    fn frame_stages_timed(
        &self,
        encoder: &mut Self::Encoder,
        stages: &[&Self::Prepared],
        clock: &mut FrameClock,
        begin: Option<u32>,
        end: Option<u32>,
    ) -> Result<(), Self::Error> {
        let last = stages.len().saturating_sub(1);
        for (index, stage) in stages.iter().enumerate() {
            let begin = if index == 0 { begin } else { None };
            let end = if index == last { end } else { None };
            self.frame_stage_timed(encoder, stage, clock, begin, end)?;
        }
        Ok(())
    }

    /// Record the resolve of the first `slots` timestamp slots and the copy that reads them, after the last stage of a
    /// timed frame.
    fn frame_clock_end(&self, _encoder: &mut Self::Encoder, _clock: &mut FrameClock, _slots: u32) {}

    /// The raw timestamps of a timed frame, after the submission that carried them: `None` when the copy never ran (the
    /// caller's encoder was dropped, or never submitted).
    fn begin_time(
        &self,
        _clock: FrameClock,
        _submission: &Self::Submission,
    ) -> BoxFuture<Result<Option<Vec<u64>>, map::Error>> {
        Box::pin(core::future::ready(Ok(None)))
    }
}

/// What names a device for `gpu_batch!`'s `on(..)`: an `Arc` of it, or a reference to one. Macro support.
#[doc(hidden)]
pub trait DeviceRef {
    /// The device.
    type Device: BatchDevice;

    /// A shared handle to it.
    fn handle(&self) -> Arc<Self::Device>;
}

impl<D: BatchDevice> DeviceRef for Arc<D> {
    type Device = D;

    fn handle(&self) -> Arc<D> {
        Arc::clone(self)
    }
}

impl<D: BatchDevice> DeviceRef for &Arc<D> {
    type Device = D;

    fn handle(&self) -> Arc<D> {
        Arc::clone(self)
    }
}

mod sealed {
    pub trait Sealed {}
}

/// The rule that decides which of several writes to one place of a deferred target (`b.deferred`) is kept. The rule
/// belongs to the data, and the set is closed: GUST never guesses one, and no other crate implements this trait.
///
/// ```compile_fail,E0277
/// struct Mine;
/// impl gust::batch::DeferRule for Mine {}
/// ```
pub trait DeferRule: sealed::Sealed + 'static {}

/// The write of the last row of the last writer stage wins: the meaning of the sequential loop over the rows.
#[derive(Clone, Copy, Debug)]
pub struct LastWriter;

impl sealed::Sealed for LastWriter {}

impl DeferRule for LastWriter {}

/// How to record one sync stage of a deferred target (macro support).
type SyncMaker<D> = Rc<dyn Fn(&Builder<D>)>;

/// A stage that merges a deferred target: `spare` for the one at the tail of the list, which a frame records only when it
/// asks (a ticket of the target, `dispatch()`), and the one `set` runs over the committed buffers.
#[derive(Clone, Copy)]
pub(crate) struct Merge {
    pub(crate) target: usize,
    pub(crate) win: usize,
    /// The row values of the last writer, which the sync reads.
    pub(crate) val: usize,
    pub(crate) spare: bool,
    /// The sync stands where the author wrote `b.flush`, not before a stage that touches the target.
    pub(crate) flush: bool,
}

/// A deferred target that can be pending when a frame ends, and the spare sync that merges it on request.
pub(crate) struct Carried {
    pub(crate) target: usize,
    pub(crate) win: usize,
    pub(crate) val: usize,
    /// The spare sync's number in the list of stages.
    pub(crate) stage: usize,
}

/// A deferred target of a batch under construction: its buffer and the bins' `win` (the largest row number, plus one,
/// that stored at each place; 0 when nothing is pending).
struct DeferredTarget {
    target: usize,
    win: usize,
}

/// A buffer of a batch (an input or the result of a stage), seen from outside: the handle a frame writes or reads.
/// `T` is the element, `R` the rank ([`D1`] or [`D2`]); a 2-D handle is row-major. The extents a handle reports
/// ([`width`](Self::width), [`height`](Self::height), [`len`](Self::len)) are the ones the batch was sealed with: a
/// resize does not change a handle, so read the current extents from a [`View`].
pub struct Stage<T, R> {
    batch: u64,
    id: usize,
    dims: [u32; 2],
    /// Made by `words()`, the handle a kernel binds: it is no handle to write (D275, no public raw write of an enum).
    raw: bool,
    marker: shape::Marker<(T, R)>,
}

impl<T, R> Clone for Stage<T, R> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T, R> Copy for Stage<T, R> {}

impl<T, R> core::fmt::Debug for Stage<T, R> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Stage")
            .field("batch", &self.batch)
            .field("id", &self.id)
            .field("dims", &self.dims)
            .finish()
    }
}

impl<T, R> Stage<T, R> {
    const fn new(batch: u64, id: usize, dims: [u32; 2]) -> Self {
        Self {
            batch,
            id,
            dims,
            raw: false,
            marker: core::marker::PhantomData,
        }
    }

    /// The width: the extent along x (the whole length of a 1-D handle).
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.dims[0]
    }

    /// The height: the extent along y (1 for a 1-D handle).
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.dims[1]
    }

    /// The number of elements.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.dims[0] as usize * self.dims[1] as usize
    }

    /// Whether there is no element.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The number of the buffer in its batch. Macro support.
    #[doc(hidden)]
    #[must_use]
    pub const fn index(&self) -> usize {
        self.id
    }
}

impl<T: Element, R> Stage<T, R> {
    /// The same buffer as the handle of its words (the `u32` words of an enum element), which is what a kernel binds.
    /// It is no handle to write: `FrameRun::write` refuses it (D275). Macro support.
    #[doc(hidden)]
    #[must_use]
    pub const fn words(&self) -> Stage<T::Word, R> {
        let mut handle = Stage::new(self.batch, self.id, self.dims);
        handle.raw = true;
        handle
    }

    /// Whether this is a kernel's handle of an enum's words (made by `words()`).
    pub(crate) const fn is_raw(&self) -> bool {
        self.raw
    }
}

impl<R> Stage<u32, R> {
    /// The handle of a stage's result as the enum element the stage's body wrote as words. Macro support: a stage's
    /// result handle is the one it is meant for. A handle made by `words()` stays raw, so `write` refuses it after a
    /// `retype` too; a plain `Stage<u32>` (an input of words) is writable with any word, which is why this is not API.
    #[doc(hidden)]
    #[must_use]
    pub const fn retype<E: Element<Word = u32>>(self) -> Stage<E, R> {
        let mut handle = Stage::new(self.batch, self.id, self.dims);
        handle.raw = self.raw;
        handle
    }
}

/// A scalar of a batch: set per frame with `FrameRun::set`, read in a stage's body as `p.get()`; a `(u32, u32)`
/// parameter is a shape.
pub struct Param<T> {
    batch: u64,
    id: usize,
    marker: shape::Marker<T>,
}

impl<T> Clone for Param<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Param<T> {}

impl<T> core::fmt::Debug for Param<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Param")
            .field("batch", &self.batch)
            .field("id", &self.id)
            .finish()
    }
}

impl<T> Param<T> {
    pub(crate) const fn batch(&self) -> u64 {
        self.batch
    }

    pub(crate) const fn id(&self) -> usize {
        self.id
    }
}

/// What a batch holds, by name: for a test that requires a check per stage.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct StageInfo {
    /// The name of the stage's `let`.
    pub name: String,
    /// The extents of its result: width and height (1 for a 1-D stage).
    pub dims: [u32; 2],
    /// The names of the buffers it reads.
    pub reads: Vec<String>,
}

/// What a batch holds of one deferred target (`b.deferred`): see [`Batch::deferred`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct DeferredInfo {
    /// The target's name.
    pub name: String,
    /// The merge rule: `"LastWriter"`.
    pub rule: &'static str,
    /// Writes can be pending when a frame ends (no stage touches the target after its last writer): a ticket of it and
    /// `dispatch()` merge it in their frame, and a view of it is [`Error::Pending`].
    pub carried: bool,
    /// The syncs in the list of stages (each is one dispatch in every frame); the spare one that a ticket or `dispatch()`
    /// asks for is not counted.
    pub syncs: usize,
    /// Where each sync stands, in list order: `before <stage>`, or `flush before <stage>` where the author wrote
    /// `b.flush`, with `the end of the list` when nothing follows. A sync before the first stage that touches a carried
    /// target merges the frame before.
    pub places: Vec<String>,
    /// The logical bytes of the hidden bins: the marks (`<name>.win`) and the row values of each writer.
    pub bin_bytes: u64,
}

/// What a batch holds in memory: the logical bytes of its buffers.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Report {
    /// The number of stages.
    pub stages: usize,
    /// The number of buffers (inputs and results of stages).
    pub buffers: usize,
    /// The logical bytes of every buffer (`len * size of the element`), the extent records not counted.
    pub bytes: u64,
    /// The bytes of each buffer, by the name of its `let`.
    pub per_buffer: Vec<(String, u64)>,
}

/// A located output: its buffer id, the buffer and its extents.
type Located<D, T> = (usize, Arc<<D as crate::map::MapHost>::Buffer<T>>, [u32; 2]);

/// The function that makes a new, zeroed buffer of one element type, for a resize.
type Alloc<D> = Box<dyn Fn(&D, u32) -> Result<Arc<dyn Any>, <D as crate::job::Device>::Error>>;

/// A buffer while the batch is being built. At the seal it splits into a [`BufMeta`] and the live state of the run.
pub(crate) struct BufEntry {
    pub(crate) name: String,
    pub(crate) input: bool,
    pub(crate) len: usize,
    pub(crate) dims: [u32; 2],
    /// The bytes of one element.
    pub(crate) stride: u64,
    pub(crate) rule: Rule,
    /// An `Arc<D::Buffer<T>>`, erased.
    pub(crate) buffer: Arc<dyn Any>,
}

/// What a sealed buffer keeps for good: the live buffer and its extents are in [`RunState`].
pub(crate) struct BufMeta<D: BatchDevice> {
    pub(crate) name: Arc<str>,
    pub(crate) input: bool,
    pub(crate) stride: u64,
    pub(crate) rule: Rule,
    pub(crate) alloc: Alloc<D>,
}

pub(crate) struct ParamEntry {
    pub(crate) name: String,
    pub(crate) value: Value,
    /// Some buffer takes its extents from this parameter, or from a value derived from it.
    pub(crate) shape: bool,
    /// For a derived value: the parameter it comes from and the function.
    pub(crate) derived: Option<(usize, Derive)>,
}

type Update<D> = Box<
    dyn Fn(
        &D,
        &mut <D as BatchDevice>::Frame,
        &Values,
    ) -> Result<(), <D as crate::job::Device>::Error>,
>;

/// The function that prepares a kernel stage again over the buffers of a resized frame.
pub(crate) type Remake<D> =
    Box<dyn Fn(&D, &Layout<'_>) -> Result<<D as BatchDevice>::Prepared, Error>>;

/// One stage as written, inside a fused stage.
pub(crate) struct Member {
    pub(crate) name: String,
    pub(crate) reads: Vec<usize>,
}

/// The mark of a record of a pair that `fuse(auto);` guards: the batch holds three records of the pair in a row, the
/// fused stage and then its two members, over the same buffers, and a frame records the fused stage when the pair's rows
/// are at or above the bound and the two members below it. The number is the bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Guard {
    /// The fused stage: recorded at or above the bound.
    Fused(u64),
    /// One of the two stages as written: recorded below the bound. Not a stage of any description.
    Member(u64),
}

/// The rows of a stage whose result has these extents.
pub(crate) const fn rows_of(dims: [u32; 2]) -> u64 {
    dims[0] as u64 * dims[1] as u64
}

impl Guard {
    /// Whether a frame whose pair has `rows` records this record.
    pub(crate) const fn runs(self, rows: u64) -> bool {
        match self {
            Self::Fused(bound) => rows >= bound,
            Self::Member(bound) => rows < bound,
        }
    }
}

pub(crate) struct StageRec<D: BatchDevice> {
    pub(crate) name: String,
    /// What the stage dispatches as it was sealed: `None` for an op sealed over zero elements, where nothing is
    /// prepared and the stage's `empty` rule runs instead. The seal moves it into the run's list of prepared stages,
    /// which a resize replaces.
    pub(crate) prepared: Option<D::Prepared>,
    pub(crate) update: Option<Update<D>>,
    /// The parameters the stage depends on: the ones its body reads, and (added at the seal) the ones that give the
    /// extents of its buffers.
    pub(crate) params: Vec<usize>,
    pub(crate) reads: Vec<usize>,
    /// The buffer the stage writes (an op's first output).
    pub(crate) write: usize,
    /// The other buffers an op writes, in order.
    pub(crate) also: Vec<usize>,
    /// The stages a fused kernel stands for, as written: one per buffer in `written()`, in the same order, each with its
    /// own name and reads. Empty for every other stage. `stages()` and `report()` read it, so a fusing device and one
    /// that does not describe the same stages; the stage's own `name` ("a+b") is what frame timing shows.
    pub(crate) members: Vec<Member>,
    /// The mark of a record of a pair `fuse(auto);` guards (see [`Guard`]); `None` for every other stage.
    pub(crate) guard: Option<Guard>,
    /// Where a scatter stage's extents come from: its rows', which are not those of the buffers it writes. `None` for
    /// every other stage, whose extents are the written buffer's (a kernel stage) or the first operand's (an op).
    pub(crate) extent: Option<Rule>,
    /// How to prepare a kernel stage again over resized buffers; `None` for an op stage (see `plan`).
    pub(crate) remake: Option<Remake<D>>,
    /// An op's functions that prepare it again at another length; `Some` marks an op's stage, `None` a kernel stage.
    pub(crate) plan: Option<OpPlan<D>>,
    /// The plan the op was sealed with and its length, which the seal moves into the run's list of kept plans.
    pub(crate) first: Option<(usize, Arc<dyn Any>)>,
    /// An op's rule for a length of zero (`None` for a kernel stage).
    pub(crate) empty: Option<Empty<D>>,
    /// The deferred target this stage is a writer of (its writes stay pending until a sync runs).
    pub(crate) touch: Option<usize>,
    /// For a deferred writer: how to record the sync that merges what it wrote.
    sync: Option<SyncMaker<D>>,
    /// For a sync of a deferred target: what it merges.
    pub(crate) merge: Option<Merge>,
}

impl<D: BatchDevice> StageRec<D> {
    /// The stage as the user wrote it, for an error: a fused stage is its two members ("a and b"), the name it carries
    /// (`a+b`) being the one timing shows.
    pub(crate) fn described(&self) -> String {
        if self.members.is_empty() {
            return self.name.clone();
        }
        self.members
            .iter()
            .map(|member| member.name.as_str())
            .collect::<Vec<_>>()
            .join(" and ")
    }

    /// A kernel stage.
    fn kernel(
        name: String,
        prepared: D::Prepared,
        update: Update<D>,
        params: Vec<usize>,
        reads: Vec<usize>,
        write: usize,
    ) -> Self {
        Self {
            name,
            prepared: Some(prepared),
            update: Some(update),
            params,
            reads,
            write,
            also: Vec::new(),
            members: Vec::new(),
            guard: None,
            extent: None,
            remake: None,
            plan: None,
            first: None,
            empty: None,
            touch: None,
            sync: None,
            merge: None,
        }
    }

    /// A scatter stage: the other targets it writes and where its extents come from.
    fn with_scatter(mut self, also: Vec<usize>, extent: Rule) -> Self {
        self.also = also;
        self.extent = Some(extent);
        self
    }

    /// A fused stage: the second output and the two stages as written. Both outputs have the extents of the first.
    fn with_fused(mut self, also: Vec<usize>, members: Vec<Member>) -> Self {
        self.also = also;
        self.members = members;
        self
    }

    /// The stage can be prepared again over resized buffers.
    fn with_remake(mut self, remake: Remake<D>) -> Self {
        self.remake = Some(remake);
        self
    }

    /// An op's stage: `prepared` and `first` are `None` at length 0.
    pub(crate) fn op(
        name: String,
        prepared: Option<D::Prepared>,
        reads: Vec<usize>,
        written: &[(usize, [u32; 2])],
        plan: OpPlan<D>,
        first: Option<(usize, Arc<dyn Any>)>,
        empty: Empty<D>,
    ) -> Self {
        Self {
            name,
            prepared,
            update: None,
            params: Vec::new(),
            reads,
            write: written[0].0,
            also: written[1..].iter().map(|(id, _)| *id).collect(),
            members: Vec::new(),
            guard: None,
            extent: None,
            remake: None,
            plan: Some(plan),
            first,
            empty: Some(empty),
            touch: None,
            sync: None,
            merge: None,
        }
    }

    /// The number of elements an op stage runs over in a frame whose buffers have these extents (one entry per buffer):
    /// its first operand's. The one place the core reads a stage's length, and only an op's (a kernel stage's extents
    /// are its macro code's: the buffer it writes, or for a scatter stage its rows', see `extent`); for a kernel stage
    /// this is the written buffer's, which is the stage's length only when it is no scatter stage.
    pub(crate) fn len(&self, dims: &[[u32; 2]]) -> usize {
        let [width, height] = dims[if self.plan.is_some() {
            self.reads[0]
        } else {
            self.write
        }];
        usize::try_from(u64::from(width) * u64::from(height)).unwrap_or(usize::MAX)
    }

    /// Every buffer the stage writes: `write`, then `also`.
    pub(crate) fn written(&self) -> impl Iterator<Item = usize> + '_ {
        core::iter::once(self.write).chain(self.also.iter().copied())
    }
}

pub(crate) struct RunState<D: BatchDevice> {
    /// The parameters' values (a derived value is one of them).
    pub(crate) values: Vec<Value>,
    /// The extents of each buffer now.
    pub(crate) dims: Vec<[u32; 2]>,
    /// Each buffer now: an `Arc<D::Buffer<T>>`, erased.
    pub(crate) buffers: Vec<Arc<dyn Any>>,
    /// What each stage dispatches now (`None` for an op sealed over zero elements).
    pub(crate) prepared: Vec<Option<Arc<D::Prepared>>>,
    /// The plans each op stage keeps, the plan of its last non-zero length first (a resize to zero leaves them as
    /// they were) and then the lengths before it (at most `PLANS_KEPT`): a stage that is not an op has none. An erased `Arc<P>` of the op's plan type.
    pub(crate) plans: Vec<VecDeque<(usize, Arc<dyn Any>)>>,
    /// A frame is being recorded.
    pub(crate) live: bool,
    /// The most frames the batch has submitted and not yet waited for (`in_flight(n)`).
    pub(crate) depth: usize,
    /// The submitted frames that `begin` has not yet waited for, the oldest first; never more than `depth`.
    pub(crate) pending: VecDeque<D::Submission>,
    /// The parameters whose values the device may not hold (see `stale.rs`): the ones set in a frame recorded into a
    /// caller's encoder that was reported (until a frame at or after it is known to have run its encoder whole) or
    /// dropped (until a frame after it has), and the ones that were stale when such a frame was recorded. A frame
    /// records the extent record of every stage that has one of them, and a frame that the batch submitted itself
    /// clears them.
    pub(crate) stale: Stale,
    /// The frames begun so far: the number of the latest one (the first has number 1).
    pub(crate) frames: u64,
    /// The reported encoded frames whose encoder the device is asked about, the oldest first, as `(number,
    /// submission)`: only while an entry exists that a confirmation of the frame would clear, and never more than
    /// `WATCHED_FRAMES`.
    pub(crate) watch: Vec<(u64, D::Submission)>,
    /// How many extent records the frames of the batch have recorded (see [`Batch::extent_records`]).
    pub(crate) extent_records: u64,
}

/// The most reported encoded frames a batch asks the device about at once: the largest `in_flight`.
pub(crate) const WATCHED_FRAMES: usize = 4;

pub(crate) struct Core<D: BatchDevice> {
    pub(crate) id: u64,
    pub(crate) name: Arc<str>,
    pub(crate) device: Arc<D>,
    pub(crate) buffers: Vec<BufMeta<D>>,
    pub(crate) stages: Vec<StageRec<D>>,
    pub(crate) params: Vec<ParamEntry>,
    pub(crate) exposed: Vec<bool>,
    /// The deferred targets that can be pending when a frame ends.
    pub(crate) carried: Vec<Carried>,
    /// One counter per batch: moves when a buffer behind a handle is replaced (see [`Batch::generation`]).
    pub(crate) generation: AtomicU64,
    pub(crate) run: Mutex<RunState<D>>,
    /// The timing objects, when the batch was built with a level and the device could make them.
    pub(crate) timing: Option<TimingState>,
}

/// The buffer `any` holds, as `T`.
pub(crate) fn typed<D: BatchDevice, T: GpuPod>(any: &Arc<dyn Any>) -> Arc<D::Buffer<T>>
where
    D::Buffer<T>: 'static,
{
    Arc::clone(
        any.downcast_ref::<Arc<D::Buffer<T>>>()
            .expect("a handle's element type is its buffer's"),
    )
}

impl<D: BatchDevice> Core<D> {
    /// The number of the buffer behind a handle of this batch that the block returned.
    pub(crate) fn locate<T, R>(&self, handle: &Stage<T, R>) -> Result<usize, Error> {
        if handle.batch != self.id || handle.id >= self.buffers.len() {
            return Err(Error::Foreign {
                batch: self.name.to_string(),
                stage: String::from("a handle"),
            });
        }
        if !self.exposed[handle.id] {
            return Err(Error::NotOutput {
                batch: self.name.to_string(),
                stage: self.buffers[handle.id].name.to_string(),
            });
        }
        Ok(handle.id)
    }

    /// The buffer behind a handle of this batch that the block returned, as `T`, and its extents, as the last frame
    /// submitted or encoded left them.
    pub(crate) fn output<T: Element, R>(
        &self,
        handle: &Stage<T, R>,
    ) -> Result<Located<D, T::Word>, Error>
    where
        D::Buffer<T::Word>: 'static,
    {
        let id = self.locate(handle)?;
        let run = self.run.lock().unwrap_or_else(PoisonError::into_inner);
        Ok((id, typed::<D, T::Word>(&run.buffers[id]), run.dims[id]))
    }
}

/// A sealed batch: stages, buffers and parameters that were recorded in a `gpu_batch!` block. A shared handle (cloning
/// shares the batch); frames and tickets borrow nothing from it. A `Batch`, its `FrameRun` and the future of `begin` are
/// not `Send` (only a [`Ticket`] is); drive them on the thread that built the batch.
pub struct Batch<D: BatchDevice> {
    pub(crate) core: Arc<Core<D>>,
}

impl<D: BatchDevice> Clone for Batch<D> {
    fn clone(&self) -> Self {
        Self {
            core: Arc::clone(&self.core),
        }
    }
}

impl<D: BatchDevice> core::fmt::Debug for Batch<D> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Batch")
            .field("name", &self.core.name)
            // The records of the batch: a pair `fuse(auto);` guards is three (the fused stage and both stages as written).
            .field("stages", &self.core.stages.len())
            .finish_non_exhaustive()
    }
}

impl<D: BatchDevice> Batch<D> {
    /// The batch's name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.core.name
    }

    /// The names of the batch's passes as frame timing names them: a fused pair is one entry, `"a+b"`, and every other
    /// stage its own name. A pair `fuse(auto);` guards follows the extents the last frame left: `"a+b"` at or above the
    /// device's bound, `"a"` and `"b"` below it. Not the description (`stages()` lists the stages as written). Test support.
    #[doc(hidden)]
    #[must_use]
    pub fn pass_names(&self) -> Vec<String> {
        let dims = self
            .core
            .run
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .dims
            .clone();
        self.core
            .stages
            .iter()
            .filter(|stage| !stage.merge.is_some_and(|merge| merge.spare))
            .filter(|stage| {
                stage
                    .guard
                    .is_none_or(|guard| guard.runs(rows_of(dims[stage.write])))
            })
            .map(|stage| stage.name.clone())
            .collect()
    }

    /// The stages in the order they run, by the name of their `let`: one entry per buffer a stage writes (an op with
    /// several outputs, such as `compact`, lists each by its own name, every one with the op's reads). The extents are
    /// the ones the last frame submitted or encoded left (a resize changes them). A scatter stage lists each of its
    /// targets (the first by the stage's name, the others by their own), and the extents of each are the target's, not
    /// the rows' of the stage.
    #[must_use]
    pub fn stages(&self) -> Vec<StageInfo> {
        let buffers = &self.core.buffers;
        let dims = self
            .core
            .run
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .dims
            .clone();
        self.core
            .stages
            .iter()
            // The two stages a guarded fused record also lists are described by that record.
            .filter(|stage| !matches!(stage.guard, Some(Guard::Member(_))))
            .flat_map(|stage| {
                let named = |reads: &[usize]| -> Vec<String> {
                    reads
                        .iter()
                        .map(|&id| buffers[id].name.to_string())
                        .collect()
                };
                if stage.touch.is_some() {
                    // A deferred writer is one row, with the extents of its rows: its row values and its bins are
                    // hidden, and no handle names them.
                    return vec![StageInfo {
                        name: stage.name.clone(),
                        dims: dims[stage.write],
                        reads: named(&stage.reads),
                    }];
                }
                if let Some(merge) = stage.merge {
                    // A sync of a deferred target is one row, named for the target, with the target's extents; the
                    // spare one is no stage of the list.
                    return if merge.spare {
                        Vec::new()
                    } else {
                        vec![StageInfo {
                            name: stage.name.clone(),
                            dims: dims[merge.target],
                            reads: named(&stage.reads),
                        }]
                    };
                }
                if !stage.members.is_empty() {
                    // A fused stage lists the stages as written, each by its own name and reads.
                    let dims = &dims;
                    return stage
                        .members
                        .iter()
                        .zip(stage.written())
                        .map(|(member, id)| StageInfo {
                            name: member.name.clone(),
                            dims: dims[id],
                            reads: named(&member.reads),
                        })
                        .collect::<Vec<_>>();
                }
                let reads: Vec<String> = stage
                    .reads
                    .iter()
                    .map(|&id| buffers[id].name.to_string())
                    .collect();
                let dims = &dims;
                stage
                    .written()
                    .enumerate()
                    .map(|(k, id)| StageInfo {
                        name: if k == 0 {
                            stage.name.clone()
                        } else {
                            buffers[id].name.to_string()
                        },
                        dims: dims[id],
                        reads: reads.clone(),
                    })
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// What this batch can tell about the time of its frames: `None` when it cannot (built without a timing level, or on a
    /// device without timestamp queries, the CPU twin included, or a browser that does not grant them), and then every
    /// [`FrameRun::time`] of the batch resolves to `Ok(None)`.
    #[must_use]
    pub fn frame_timing(&self) -> Option<TimingInfo> {
        self.core.timing.as_ref().map(TimingState::info)
    }

    /// Test support, outside the pre-1.0 promise (D111): how many extent records (the per-stage records that carry the
    /// parameters' values) the batch's frames have recorded so far. A frame records the record of each stage that has
    /// a parameter set in that frame or left stale by a frame recorded into a caller's encoder and not yet known to
    /// have run. The device's answer comes without waiting, so on the GPU a frame learns it a few frames later; the
    /// CPU twin knows at once.
    #[doc(hidden)]
    #[must_use]
    pub fn extent_records(&self) -> u64 {
        self.core
            .run
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .extent_records
    }

    /// The deferred targets that a writer stage writes (a target no writer writes is not listed): the rule, whether writes can be pending when a frame ends, the
    /// number of syncs GUST placed in the list, and the bytes of the hidden bins, at the extents the last frame left.
    #[must_use]
    pub fn deferred(&self) -> Vec<DeferredInfo> {
        let run = self.core.run.lock().unwrap_or_else(PoisonError::into_inner);
        let bytes = |id: usize| {
            u64::from(run.dims[id][0]) * u64::from(run.dims[id][1]) * self.core.buffers[id].stride
        };
        let mut found: Vec<DeferredInfo> = Vec::new();
        let mut targets: Vec<usize> = Vec::new();
        for merge in self.core.stages.iter().filter_map(|stage| stage.merge) {
            if targets.contains(&merge.target) {
                continue;
            }
            targets.push(merge.target);
            let syncs = self
                .core
                .stages
                .iter()
                .filter(|stage| {
                    stage
                        .merge
                        .is_some_and(|other| other.target == merge.target && !other.spare)
                })
                .count();
            let places: Vec<String> = self
                .core
                .stages
                .iter()
                .enumerate()
                .filter(|(_, stage)| {
                    stage
                        .merge
                        .is_some_and(|other| other.target == merge.target && !other.spare)
                })
                .map(|(index, stage)| {
                    // The place is named by the stages as written: a guarded pair by its first stage, and its two
                    // alternates are not records of the list.
                    let next = self.core.stages[index + 1..]
                        .iter()
                        .find(|stage| {
                            !stage.merge.is_some_and(|other| other.spare)
                                && !matches!(stage.guard, Some(Guard::Member(_)))
                        })
                        .map_or("the end of the list", |stage| {
                            match (stage.guard, stage.members.first()) {
                                (Some(_), Some(first)) => first.name.as_str(),
                                _ => stage.name.as_str(),
                            }
                        });
                    let flush = stage.merge.is_some_and(|other| other.flush);
                    format!("{}before {next}", if flush { "flush " } else { "" })
                })
                .collect();
            let rows: u64 = self
                .core
                .stages
                .iter()
                .filter(|stage| stage.touch == Some(merge.target))
                .map(|stage| bytes(stage.write))
                .sum();
            found.push(DeferredInfo {
                name: self.core.buffers[merge.target].name.to_string(),
                rule: "LastWriter",
                carried: self
                    .core
                    .carried
                    .iter()
                    .any(|carried| carried.target == merge.target),
                syncs,
                places,
                bin_bytes: bytes(merge.win) + rows,
            });
        }
        found
    }

    /// What the batch holds in memory, at the extents the last frame submitted or encoded left.
    #[must_use]
    pub fn report(&self) -> Report {
        let run = self.core.run.lock().unwrap_or_else(PoisonError::into_inner);
        let per_buffer: Vec<(String, u64)> = self
            .core
            .buffers
            .iter()
            .zip(&run.dims)
            .map(|(entry, dims)| {
                (
                    entry.name.to_string(),
                    u64::from(dims[0]) * u64::from(dims[1]) * entry.stride,
                )
            })
            .collect();
        drop(run);
        Report {
            // A fused stage counts the stages it stands for.
            stages: self
                .core
                .stages
                .iter()
                .filter(|stage| !stage.merge.is_some_and(|merge| merge.spare))
                .filter(|stage| !matches!(stage.guard, Some(Guard::Member(_))))
                .map(|stage| stage.members.len().max(1))
                .sum(),
            buffers: per_buffer.len(),
            bytes: per_buffer.iter().map(|(_, bytes)| bytes).sum(),
            per_buffer,
        }
    }
}

static NEXT_BATCH: AtomicU64 = AtomicU64::new(1);

std::thread_local! {
    /// Whether a build block is running on this thread.
    static BUILDING: Cell<bool> = const { Cell::new(false) };
}

struct BuildingGuard;

impl BuildingGuard {
    fn enter() -> Self {
        BUILDING.with(|building| building.set(true));
        Self
    }
}

impl Drop for BuildingGuard {
    fn drop(&mut self) {
        BUILDING.with(|building| building.set(false));
    }
}

struct BuildState<D: BatchDevice> {
    id: u64,
    name: String,
    device: Arc<D>,
    sealed: bool,
    error: Option<Error>,
    next_name: Option<String>,
    anonymous: usize,
    buffers: Vec<BufEntry>,
    /// The allocator of each buffer, in the order of `buffers`.
    allocs: Vec<Alloc<D>>,
    stages: Vec<StageRec<D>>,
    params: Vec<ParamEntry>,
    exposed: Vec<usize>,
    timing: FrameTiming,
    /// The deferred targets, in the order declared.
    deferred: Vec<DeferredTarget>,
    /// The `b.flush` calls: the target and the number of the stage that was next to be recorded.
    flushes: Vec<(usize, usize)>,
    /// The result buffers the next drafts take instead of making their own (the two members of a guarded pair, queued by
    /// `Builder::guard`), and the pair's bound.
    alternates: VecDeque<usize>,
    alternate_bound: u64,
}

impl<D: BatchDevice> BuildState<D> {
    fn fail(&mut self, error: Error) {
        if self.error.is_none() {
            self.error = Some(error);
        }
    }

    fn take_name(&mut self, kind: &str) -> String {
        self.next_name.take().unwrap_or_else(|| {
            self.anonymous += 1;
            format!("{kind}#{}", self.anonymous)
        })
    }

    /// The extents a shape has now and the rule that keeps them current, or `None` after recording why it has none.
    fn resolve(&mut self, source: ShapeSource, who: &str) -> Option<([u32; 2], Rule)> {
        let id = match source {
            ShapeSource::Fixed(dims) => return Some((dims, Rule::Fixed(dims))),
            ShapeSource::Param { batch, id } if batch == self.id && id < self.params.len() => id,
            ShapeSource::Derived {
                batch,
                source,
                derive,
            } if batch == self.id && source < self.params.len() => self.derived(source, &derive),
            ShapeSource::Buffer { batch, id } if batch == self.id && id < self.buffers.len() => {
                let entry = &self.buffers[id];
                return Some((entry.dims, entry.rule));
            }
            ShapeSource::Param { .. }
            | ShapeSource::Derived { .. }
            | ShapeSource::Buffer { .. } => {
                self.fail(Error::Foreign {
                    batch: self.name.clone(),
                    stage: who.to_owned(),
                });
                return None;
            }
        };
        self.params[id].shape = true;
        let rule = Rule::Param(id);
        Some((rule.dims(&self.values()), rule))
    }

    /// The values of the parameters now.
    fn values(&self) -> Vec<Value> {
        self.params.iter().map(|entry| entry.value).collect()
    }

    /// The number of the parameter that holds `derive` of the parameter `source`: the one made before when this value was
    /// used already, a new one otherwise.
    fn derived(&mut self, source: usize, derive: &Derive) -> usize {
        let known = self.params.iter().position(|entry| {
            entry
                .derived
                .as_ref()
                .is_some_and(|(from, known)| *from == source && known.same(derive))
        });
        if let Some(id) = known {
            return id;
        }
        let name = format!("{} (derived)", self.params[source].name);
        self.params[source].shape = true;
        self.params.push(ParamEntry {
            name,
            value: derive.apply(self.params[source].value),
            shape: false,
            derived: Some((source, derive.clone())),
        });
        self.params.len() - 1
    }

    /// A buffer of these extents, whose extents follow `rule` after a resize.
    fn add_buffer_ruled<T: GpuPod>(
        &mut self,
        name: String,
        input: bool,
        dims: [u32; 2],
        rule: Rule,
    ) -> Option<(usize, Arc<D::Buffer<T>>)>
    where
        D::Buffer<T>: 'static,
    {
        let len = u64::from(dims[0]) * u64::from(dims[1]);
        let Ok(count) = u32::try_from(len) else {
            self.fail(Error::Device(map::Error::TooLong {
                len: usize::try_from(len).unwrap_or(usize::MAX),
            }));
            return None;
        };
        match self.device.zeroed::<T>(count) {
            Ok(buffer) => {
                let buffer = Arc::new(buffer);
                self.buffers.push(BufEntry {
                    name,
                    input,
                    len: count as usize,
                    dims,
                    stride: size_of::<T>() as u64,
                    rule,
                    buffer: Arc::new(Arc::clone(&buffer)),
                });
                self.allocs.push(Box::new(|device, count| {
                    device
                        .zeroed::<T>(count)
                        .map(|buffer| Arc::new(Arc::new(buffer)) as Arc<dyn Any>)
                }));
                Some((self.buffers.len() - 1, buffer))
            }
            Err(error) => {
                self.fail(Error::Device(D::map_error(error)));
                None
            }
        }
    }
}

/// The recorder of a build block: the `b` of `gpu_batch!(.., |b| { .. })`. A shared handle: a clone kept beyond the
/// block finds the batch sealed (see [`check`](Self::check)).
pub struct Builder<D: BatchDevice> {
    state: Rc<RefCell<BuildState<D>>>,
}

impl<D: BatchDevice> Clone for Builder<D> {
    fn clone(&self) -> Self {
        Self {
            state: Rc::clone(&self.state),
        }
    }
}

impl<D: BatchDevice> Builder<D> {
    /// A buffer the frames write: `T` elements, of the shape's extents (a `u32`, a `(u32, u32)` or a reference to a
    /// [`Param`] of one of them). `T` is a [`GpuPod`] type or an enum deriving `GpuEnum` (an [`Element`]: the device holds
    /// an enum as one `u32` word, and it needs a variant whose word is 0). Its value starts as zeros. A call on a sealed
    /// builder, or with a handle of another batch, records the error that [`check`](Self::check) and the end of the block
    /// report.
    pub fn input<T: Element, S: IntoShape>(&self, shape: S) -> Stage<T, S::Rank>
    where
        D::Buffer<T::Word>: 'static,
    {
        let mut state = self.state.borrow_mut();
        if state.sealed {
            let batch = state.name.clone();
            state.fail(Error::Sealed { batch });
            return Stage::new(state.id, usize::MAX, [0, 0]);
        }
        let name = state.take_name("input");
        let (dims, rule) = state
            .resolve(shape.source(), &name)
            .unwrap_or(([0, 0], Rule::Fixed([0, 0])));
        let id = state.id;
        match state.add_buffer_ruled::<T::Word>(name, true, dims, rule) {
            Some((buffer, _)) => Stage::new(id, buffer, dims),
            None => Stage::new(id, usize::MAX, dims),
        }
    }

    /// A buffer that stages may write at places their rows compute, with several rows writing one place (a deferred
    /// target, written by a stage with the clause `deferred(&mut name)`). `W` is the rule that decides which write is
    /// kept: [`LastWriter`], the write of the last row of the last writer, as the sequential loop has it. The target
    /// is a handle like an input's (the frames write it, a block may return it). GUST keeps hidden bins beside it and
    /// places a sync before the first stage that touches the target after a writer, in the same frame or in the next.
    /// A writer stage has fewer than `u32::MAX` rows (the mark of a row is its number plus one).
    /// A call on a sealed builder records the error that [`check`](Self::check) reports.
    pub fn deferred<T: Element, W: DeferRule, S: IntoShape<Rank = D1>>(
        &self,
        shape: S,
    ) -> Stage<T, D1>
    where
        D::Buffer<T::Word>: 'static,
    {
        let handle = self.input::<T, S>(shape);
        let mut state = self.state.borrow_mut();
        if handle.id >= state.buffers.len() {
            return handle;
        }
        let (name, dims, rule) = {
            let entry = &state.buffers[handle.id];
            (format!("{}.win", entry.name), entry.dims, entry.rule)
        };
        if let Some((win, _)) = state.add_buffer_ruled::<u32>(name, false, dims, rule) {
            state.deferred.push(DeferredTarget {
                target: handle.id,
                win,
            });
        }
        handle
    }

    /// A sync of a deferred target at this place of the stage list: what a writer left pending is merged into the
    /// target here, in every frame. Written after the last writer, nothing is pending when a frame ends.
    pub fn flush<T, R>(&self, handle: &Stage<T, R>) {
        let mut state = self.state.borrow_mut();
        if state.sealed {
            let batch = state.name.clone();
            state.fail(Error::Sealed { batch });
            return;
        }
        let known = handle.batch == state.id && handle.id < state.buffers.len();
        if !known {
            let batch = state.name.clone();
            state.fail(Error::Foreign {
                batch,
                stage: String::from("a handle"),
            });
        } else if state.deferred.iter().any(|entry| entry.target == handle.id) {
            let at = state.stages.len();
            state.flushes.push((handle.id, at));
        } else {
            let (batch, stage) = (state.name.clone(), state.buffers[handle.id].name.clone());
            state.fail(Error::NotDeferred { batch, stage });
        }
    }

    /// How to record the sync of the deferred writer that was recorded last, which writes the bins of `handle`'s
    /// target: the stage is marked as a writer of the target (a stage that touches it) and keeps the maker. Macro
    /// support.
    #[doc(hidden)]
    pub fn deferred_sync<T, R>(&self, handle: &Stage<T, R>, maker: impl Fn(&Self) + 'static) {
        let mut state = self.state.borrow_mut();
        let win = state
            .deferred
            .iter()
            .find(|entry| entry.target == handle.id)
            .map(|entry| entry.win);
        if let (Some(win), Some(stage)) = (win, state.stages.last_mut())
            && stage.written().any(|id| id == win)
        {
            stage.touch = Some(handle.id);
            stage.sync = Some(Rc::new(maker));
        } else {
            let (batch, stage) = (
                state.name.clone(),
                state
                    .buffers
                    .get(handle.id)
                    .map_or_else(|| String::from("a handle"), |entry| entry.name.clone()),
            );
            state.fail(Error::DeferredWriter { batch, stage });
        }
    }

    /// Record the syncs of the deferred targets, when the block has ended and before the batch is sealed. Per
    /// target, in list order: a sync goes before every stage that touches the target (reads it, writes it, or is a
    /// writer of it) while something may be pending, and at every `b.flush`. Something may be pending after a writer;
    /// and at the start of the list when the last stage that touches the target is a writer (the carried case: its
    /// writes wait for the first toucher of the next frame). Each sync is made by the maker the writer left.
    fn place_syncs(&self) {
        #[derive(Clone, Copy)]
        enum Item {
            Stage(usize),
            Flush(usize),
        }
        let mut plan: Vec<(usize, String, SyncMaker<D>, usize, bool, bool)> = Vec::new();
        {
            let state = self.state.borrow();
            if state.deferred.is_empty() || state.error.is_some() {
                return;
            }
            let count = state.stages.len();
            let mut items = Vec::new();
            for at in 0..=count {
                for &(target, flushed) in &state.flushes {
                    if flushed == at {
                        items.push((at, Item::Flush(target)));
                    }
                }
                if at < count {
                    items.push((at, Item::Stage(at)));
                }
            }
            for entry in &state.deferred {
                let target = entry.target;
                let writer = |index: usize| state.stages[index].touch == Some(target);
                let touches = |index: usize| {
                    let stage = &state.stages[index];
                    writer(index)
                        || stage.reads.contains(&target)
                        || stage.written().any(|id| id == target)
                };
                let last = items.iter().rev().find(|(_, item)| match *item {
                    Item::Stage(index) => touches(index),
                    Item::Flush(flushed) => flushed == target,
                });
                let Some(&(_, last)) = last else { continue };
                let mut pending = matches!(last, Item::Stage(index) if writer(index));
                let mut maker = state
                    .stages
                    .iter()
                    .rev()
                    .find(|stage| stage.touch == Some(target))
                    .and_then(|stage| stage.sync.clone());
                let name = format!("flush({})", state.buffers[target].name);
                for &(at, item) in &items {
                    match item {
                        Item::Flush(flushed) if flushed == target => {
                            if let Some(maker) = &maker {
                                plan.push((
                                    at,
                                    name.clone(),
                                    Rc::clone(maker),
                                    target,
                                    false,
                                    true,
                                ));
                            }
                            pending = false;
                        }
                        Item::Stage(index) if touches(index) => {
                            if let (true, Some(maker)) = (pending, &maker) {
                                plan.push((
                                    at,
                                    name.clone(),
                                    Rc::clone(maker),
                                    target,
                                    false,
                                    false,
                                ));
                            }
                            pending = false;
                            if writer(index) {
                                pending = true;
                                maker = state.stages[index].sync.clone();
                            }
                        }
                        _ => {}
                    }
                }
                // A carried target (a writer is the last to touch it) also gets a spare sync at the tail of the list,
                // which a frame records only when it reads the target (a ticket, `dispatch()`) and `set` runs when a
                // resize of the writer's rows replaces the row values.
                if let (true, Some(maker)) = (pending, &maker) {
                    plan.push((
                        usize::MAX,
                        name.clone(),
                        Rc::clone(maker),
                        target,
                        true,
                        false,
                    ));
                }
            }
        }
        if plan.is_empty() {
            return;
        }
        // Stable: two targets' syncs at one place keep the order of the targets' declarations.
        plan.sort_by_key(|(at, ..)| *at);
        // The makers record their stage at the end of the list: take the list away while they run, then put each
        // new stage in its place.
        let original = core::mem::take(&mut self.state.borrow_mut().stages);
        let mut made: VecDeque<(usize, StageRec<D>)> = VecDeque::new();
        for (at, name, maker, target, spare, flush) in plan {
            self.state.borrow_mut().next_name = Some(name);
            maker(self);
            let mut state = self.state.borrow_mut();
            if let Some(mut stage) = state.stages.pop() {
                let win = state
                    .deferred
                    .iter()
                    .find(|entry| entry.target == target)
                    .map(|entry| entry.win);
                if let (Some(win), Some(&val)) = (win, stage.reads.first()) {
                    stage.merge = Some(Merge {
                        target,
                        win,
                        val,
                        spare,
                        flush,
                    });
                }
                made.push_back((at, stage));
            }
        }
        let mut placed = Vec::with_capacity(original.len() + made.len());
        for (index, stage) in original.into_iter().enumerate() {
            while made.front().is_some_and(|(at, _)| *at == index) {
                placed.extend(made.pop_front().map(|(_, stage)| stage));
            }
            placed.push(stage);
        }
        placed.extend(made.into_iter().map(|(_, stage)| stage));
        let mut state = self.state.borrow_mut();
        state.stages = placed;
        state.flushes.clear();
    }

    /// A scalar with this starting value (`u32`, `i32`, `f32` or `bool`, or a `(u32, u32)` shape).
    pub fn param<T: ParamType>(&self, value: T) -> Param<T> {
        let mut state = self.state.borrow_mut();
        if state.sealed {
            let batch = state.name.clone();
            state.fail(Error::Sealed { batch });
            return Param {
                batch: state.id,
                id: usize::MAX,
                marker: core::marker::PhantomData,
            };
        }
        let name = state.take_name("param");
        state.params.push(ParamEntry {
            name,
            value: value.pack(),
            shape: false,
            derived: None,
        });
        Param {
            batch: state.id,
            id: state.params.len() - 1,
            marker: core::marker::PhantomData,
        }
    }

    /// Let the batch's frames be timed at this level (see [`FrameTiming`]; the default is `Off`, which makes no timing
    /// object). The timing objects are made when the block ends, and only when the device has timestamp queries; ask
    /// the sealed batch with [`Batch::frame_timing`]. A call on a sealed builder records the error that
    /// [`check`](Self::check) reports.
    pub fn frame_timing(&self, level: FrameTiming) {
        let mut state = self.state.borrow_mut();
        if state.sealed {
            let batch = state.name.clone();
            state.fail(Error::Sealed { batch });
            return;
        }
        state.timing = level;
    }

    /// The first error this builder recorded, or [`Error::Sealed`] once the block has ended.
    ///
    /// # Errors
    ///
    /// As described.
    pub fn check(&self) -> Result<(), Error> {
        let state = self.state.borrow();
        if state.sealed {
            return Err(Error::Sealed {
                batch: state.name.clone(),
            });
        }
        match &state.error {
            Some(error) => Err(error.clone_shallow()),
            None => Ok(()),
        }
    }

    /// Name the next input, parameter or stage this block records. Macro support.
    #[doc(hidden)]
    pub fn next_name(&self, name: &str) {
        self.state.borrow_mut().next_name = Some(name.to_owned());
    }

    /// Mark a handle the block returns, so frames may use it. Macro support.
    #[doc(hidden)]
    pub fn expose<T, R>(&self, handle: &Stage<T, R>) {
        let mut state = self.state.borrow_mut();
        if handle.batch == state.id && handle.id < state.buffers.len() {
            state.exposed.push(handle.id);
        }
    }

    /// Whether the batch's device runs the fused kernel `kernel` in place of the two stages it stands for (see
    /// [`BatchDevice::fuses`]). Macro support.
    #[doc(hidden)]
    #[must_use]
    pub fn fuses(&self, kernel: &crate::KernelDescriptor) -> bool {
        self.state.borrow().device.fuses(kernel)
    }

    /// For a pair of a block that says `fuse(auto);`: the device's bound in rows when it runs the fused kernel `kernel`
    /// at all and gives a bound ([`BatchDevice::fuse_bound`]), else `None` and the pair is built as written. Macro
    /// support.
    #[doc(hidden)]
    #[must_use]
    pub fn auto_fuses(&self, kernel: &crate::KernelDescriptor) -> Option<u64> {
        let state = self.state.borrow();
        state
            .device
            .fuses(kernel)
            .then(|| state.device.fuse_bound())
            .flatten()
    }

    /// Guard the fused pair just recorded, whose results are `first` and `second`: the record is marked as the one a frame
    /// takes at `bound` rows and above, and the next two stages recorded take those two buffers as their results, as
    /// the alternates a frame takes below it (a `bound` of 0 queues none: the fused stage always runs). `false` (nothing
    /// queued) when the last record is not that pair. Macro support.
    #[doc(hidden)]
    #[must_use]
    pub fn guard<T, U, Rk>(&self, bound: u64, first: &Stage<T, Rk>, second: &Stage<U, Rk>) -> bool {
        let mut state = self.state.borrow_mut();
        let id = state.id;
        let Some(stage) = state.stages.last_mut() else {
            return false;
        };
        if first.batch != id
            || second.batch != id
            || stage.members.len() != 2
            || !stage.written().eq([first.id, second.id])
        {
            return false;
        }
        stage.guard = Some(Guard::Fused(bound));
        // A bound of 0 (a twin that fuses) always runs the fused stage: it is marked, so that the descriptions name the
        // stages as written, and queues no alternate.
        if bound > 0 {
            state.alternates = VecDeque::from([first.id, second.id]);
            state.alternate_bound = bound;
        }
        true
    }

    /// Begin recording a stage of this shape. Macro support.
    #[doc(hidden)]
    pub fn draft<S: IntoShape<Rank = R>, R: Rank>(&self, shape: &S) -> StageDraft<'_, D> {
        let mut state = self.state.borrow_mut();
        let alternate = state
            .alternates
            .pop_front()
            .map(|result| (result, state.alternate_bound));
        if state.sealed {
            let batch = state.name.clone();
            state.fail(Error::Sealed { batch });
            return StageDraft::dud(self, String::from("stage"));
        }
        let name = state.take_name("stage");
        let Some((dims, rule)) = state.resolve(shape.source(), &name) else {
            return StageDraft::dud(self, name);
        };
        StageDraft {
            builder: self,
            name,
            dims,
            rule,
            reads: Vec::new(),
            bound: Vec::new(),
            params: Vec::new(),
            write: None,
            also: Vec::new(),
            scatter: false,
            second: None,
            members: Vec::new(),
            alternate,
            ok: true,
        }
    }
}

impl Error {
    /// An equal error for reporting twice (the device's error is reported by its message).
    fn clone_shallow(&self) -> Self {
        match self {
            Self::Sealed { batch } => Self::Sealed {
                batch: batch.clone(),
            },
            Self::NestedBuild { batch } => Self::NestedBuild {
                batch: batch.clone(),
            },
            Self::Foreign { batch, stage } => Self::Foreign {
                batch: batch.clone(),
                stage: stage.clone(),
            },
            Self::Hazard {
                batch,
                stage,
                buffer,
            } => Self::Hazard {
                batch: batch.clone(),
                stage: stage.clone(),
                buffer: buffer.clone(),
            },
            Self::Overwrite {
                batch,
                stage,
                op,
                buffer,
            } => Self::Overwrite {
                batch: batch.clone(),
                stage: stage.clone(),
                op: op.clone(),
                buffer: buffer.clone(),
            },
            Self::Empty { batch, stage } => Self::Empty {
                batch: batch.clone(),
                stage: stage.clone(),
            },
            Self::ShapeMismatch {
                batch,
                stage,
                expected,
                found,
            } => Self::ShapeMismatch {
                batch: batch.clone(),
                stage: stage.clone(),
                expected: expected.clone(),
                found: found.clone(),
            },
            Self::NotSubmitted { batch } => Self::NotSubmitted {
                batch: batch.clone(),
            },
            Self::NotOutput { batch, stage } => Self::NotOutput {
                batch: batch.clone(),
                stage: stage.clone(),
            },
            Self::Pending { batch, stage } => Self::Pending {
                batch: batch.clone(),
                stage: stage.clone(),
            },
            Self::NotDeferred { batch, stage } => Self::NotDeferred {
                batch: batch.clone(),
                stage: stage.clone(),
            },
            Self::DeferredWriter { batch, stage } => Self::DeferredWriter {
                batch: batch.clone(),
                stage: stage.clone(),
            },
            Self::NotInput { batch, stage } => Self::NotInput {
                batch: batch.clone(),
                stage: stage.clone(),
            },
            Self::FrameLive { batch } => Self::FrameLive {
                batch: batch.clone(),
            },
            Self::InvalidEnum {
                batch,
                stage,
                index,
                word,
            } => Self::InvalidEnum {
                batch: batch.clone(),
                stage: stage.clone(),
                index: *index,
                word: *word,
            },
            Self::NotCount {
                batch,
                stage,
                buffer,
                len,
            } => Self::NotCount {
                batch: batch.clone(),
                stage: stage.clone(),
                buffer: buffer.clone(),
                len: *len,
            },
            Self::StageDevice {
                batch,
                stage,
                source,
            } => Self::StageDevice {
                batch: batch.clone(),
                stage: stage.clone(),
                source: map::Error::device(DeviceMessage(source.to_string())),
            },
            Self::Device(error) => {
                Self::Device(map::Error::device(DeviceMessage(error.to_string())))
            }
        }
    }
}

#[derive(Debug)]
struct DeviceMessage(String);

impl core::fmt::Display for DeviceMessage {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.0)
    }
}

impl core::error::Error for DeviceMessage {}

/// A stage being recorded: its buffers, parameters and kernel call, until `finish` seals it into the batch. Macro
/// support.
#[doc(hidden)]
pub struct StageDraft<'b, D: BatchDevice> {
    builder: &'b Builder<D>,
    name: String,
    dims: [u32; 2],
    /// Where the extents come from after a resize.
    rule: Rule,
    reads: Vec<usize>,
    /// Every buffer the stage binds (read, written in place or made), in the order the stage took them.
    bound: Vec<usize>,
    params: Vec<usize>,
    write: Option<usize>,
    /// The other buffers a scatter stage writes, after `write` (its first target), in the order written.
    also: Vec<usize>,
    /// The stage is a scatter stage: its extents are its rows', not those of the buffers it writes.
    scatter: bool,
    /// The name of the second output of a fused stage (it is in `also`).
    second: Option<String>,
    /// The two stages of a fused stage as written (see `StageRec::members`).
    members: Vec<Member>,
    /// An alternate of a guarded pair: the buffer it takes as its result instead of making one, and the pair's bound.
    alternate: Option<(usize, u64)>,
    ok: bool,
}

/// Where a stage's extents come from after a resize, for a stage whose extents are not those of a buffer it writes (a
/// scatter stage's rows). Macro support.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct Extents(Rule);

impl Extents {
    /// The extents (width, height) in the frame whose parameter values and buffer extents these are.
    #[must_use]
    pub fn dims(&self, values: &Values) -> [u32; 2] {
        self.0.dims(&values.params)
    }

    /// The extents (width, height) in a resized frame's layout.
    #[must_use]
    pub fn dims_in(&self, layout: &Layout<'_>) -> [u32; 2] {
        self.0.dims(layout.values)
    }
}

impl<'b, D: BatchDevice> StageDraft<'b, D> {
    fn dud(builder: &'b Builder<D>, name: String) -> Self {
        Self {
            builder,
            name,
            dims: [0, 0],
            rule: Rule::Fixed([0, 0]),
            reads: Vec::new(),
            bound: Vec::new(),
            params: Vec::new(),
            write: None,
            also: Vec::new(),
            scatter: false,
            second: None,
            members: Vec::new(),
            alternate: None,
            ok: false,
        }
    }

    /// Where the stage's extents come from, for the macro code of a scatter stage. Macro support.
    #[must_use]
    pub const fn extents(&self) -> Extents {
        Extents(self.rule)
    }

    /// A buffer a scatter stage stores into at places its rows compute: the handle's own, bound read-write. The first
    /// target is the stage's `write`, the rest are written too (`also`). The stage's extents stay its rows'. Macro
    /// support.
    pub fn scatter_target<T: GpuPod>(&mut self, handle: &Stage<T, D1>) -> Option<Arc<D::Buffer<T>>>
    where
        D::Buffer<T>: 'static,
    {
        let before = self.reads.len();
        let buffer = self.view(handle)?;
        self.reads.truncate(before);
        self.scatter = true;
        if self.write.is_none() {
            self.write = Some(handle.id);
        } else {
            self.also.push(handle.id);
        }
        Some(buffer)
    }

    /// The hidden bins `win` of a deferred target, bound read-write: the first buffer a stage writes is its `write`,
    /// the rest are written too (`also`). The stage's extents stay its rows'. Macro support.
    pub fn deferred_win<T, R>(&mut self, owner: &Stage<T, R>) -> Option<Arc<D::Buffer<u32>>>
    where
        D::Buffer<u32>: 'static,
    {
        let found = {
            let state = self.builder.state.borrow();
            (owner.batch == state.id)
                .then(|| state.deferred.iter().find(|entry| entry.target == owner.id))
                .flatten()
                .and_then(|entry| {
                    state.buffers[entry.win]
                        .buffer
                        .downcast_ref::<Arc<D::Buffer<u32>>>()
                        .cloned()
                        .map(|buffer| (entry.win, buffer))
                })
        };
        let Some((win, buffer)) = found else {
            let mut state = self.builder.state.borrow_mut();
            let batch = state.name.clone();
            let stage = state
                .buffers
                .get(owner.id)
                .map_or_else(|| String::from("a handle"), |entry| entry.name.clone());
            state.fail(Error::NotDeferred { batch, stage });
            drop(state);
            self.ok = false;
            return None;
        };
        self.bound.push(win);
        self.scatter = true;
        if self.write.is_none() {
            self.write = Some(win);
        } else {
            self.also.push(win);
        }
        Some(buffer)
    }

    /// The numbers of the buffers the stage binds, in the order it took them. Macro support.
    #[must_use]
    pub fn bound(&self) -> Vec<usize> {
        self.bound.clone()
    }

    /// The number of the buffer the stage writes: the stage's extents are its extents. Call it after the stage has
    /// taken its buffers and `ok` is true. Macro support.
    ///
    /// # Panics
    ///
    /// When the stage has no result buffer yet.
    #[must_use]
    pub fn written(&self) -> usize {
        self.write.expect("a stage takes its result buffer first")
    }

    /// The extents of the stage.
    #[must_use]
    pub const fn dims(&self) -> [u32; 2] {
        self.dims
    }

    /// Whether every step so far worked (an error is recorded in the builder otherwise).
    #[must_use]
    pub const fn ok(&self) -> bool {
        self.ok
    }

    /// The device.
    #[must_use]
    pub fn device(&self) -> Arc<D> {
        Arc::clone(&self.builder.state.borrow().device)
    }

    /// The parameters' values and the buffers' extents now, for the extent record's first contents.
    #[must_use]
    pub fn values(&self) -> Values {
        let state = self.builder.state.borrow();
        Values {
            params: state.values(),
            dims: state.buffers.iter().map(|entry| entry.dims).collect(),
        }
    }

    fn foreign(&mut self) {
        let mut state = self.builder.state.borrow_mut();
        let (batch, stage) = (state.name.clone(), self.name.clone());
        state.fail(Error::Foreign { batch, stage });
        self.ok = false;
    }

    /// The buffer behind a handle this stage reads.
    pub fn view<T: GpuPod, R>(&mut self, handle: &Stage<T, R>) -> Option<Arc<D::Buffer<T>>>
    where
        D::Buffer<T>: 'static,
    {
        let found = {
            let state = self.builder.state.borrow();
            (handle.batch == state.id && handle.id < state.buffers.len()).then(|| {
                state.buffers[handle.id]
                    .buffer
                    .downcast_ref::<Arc<D::Buffer<T>>>()
                    .cloned()
            })
        };
        match found.flatten() {
            Some(buffer) => {
                self.reads.push(handle.id);
                self.bound.push(handle.id);
                Some(buffer)
            }
            None => {
                self.foreign();
                None
            }
        }
    }

    /// The buffer an in-place stage writes: the handle's own, which the stage does not read as a view.
    pub fn target<T: GpuPod>(&mut self, handle: &Stage<T, D1>) -> Option<Arc<D::Buffer<T>>>
    where
        D::Buffer<T>: 'static,
    {
        let before = self.reads.len();
        let buffer = self.view(handle)?;
        self.reads.truncate(before);
        self.write = Some(handle.id);
        Some(buffer)
    }

    /// The number of the parameter, after checking that it belongs to this batch.
    pub fn param<T: ParamType>(&mut self, param: &Param<T>) -> usize {
        let valid = {
            let state = self.builder.state.borrow();
            param.batch == state.id && param.id < state.params.len()
        };
        if valid {
            self.params.push(param.id);
        } else {
            self.foreign();
        }
        param.id
    }

    /// The stage's result buffer: new, zeroed, of the stage's extents.
    pub fn output<T: GpuPod>(&mut self) -> Option<Arc<D::Buffer<T>>>
    where
        D::Buffer<T>: 'static,
    {
        if let Some((result, _)) = self.alternate {
            // An alternate of a guarded pair writes the buffer the fused stage made, whole, as the fused stage does.
            // The extents are checked too: an alternate of another shape would write a buffer it does not fill.
            let found = {
                let state = self.builder.state.borrow();
                let entry = state.buffers.get(result);
                // A mismatch is a macro regression (the macro emits the same shape tokens for the pair), not a handle
                // of another batch; `foreign()` below is the release behaviour, the assert names the cause in tests.
                debug_assert!(
                    entry.is_none_or(|entry| entry.dims == self.dims),
                    "an alternate of a guarded pair has other extents than the fused stage's result"
                );
                entry
                    .filter(|entry| entry.dims == self.dims)
                    .and_then(|entry| entry.buffer.downcast_ref::<Arc<D::Buffer<T>>>().cloned())
            };
            let Some(buffer) = found else {
                self.foreign();
                return None;
            };
            self.write = Some(result);
            self.bound.push(result);
            return Some(buffer);
        }
        let mut state = self.builder.state.borrow_mut();
        let name = self.name.clone();
        let Some((id, buffer)) = state.add_buffer_ruled::<T>(name, false, self.dims, self.rule)
        else {
            self.ok = false;
            return None;
        };
        // A scatter stage that takes its result after its targets (a deferred writer: its bins, then its row values)
        // keeps writing them: the first target moves to `also`.
        if let (true, Some(first)) = (self.scatter, self.write) {
            self.also.insert(0, first);
        }
        self.write = Some(id);
        self.bound.push(id);
        Some(buffer)
    }

    /// The second result buffer of a fused stage, named `name`: new, zeroed, of the stage's extents, written beside the
    /// first (`output`) by the same kernel. Macro support.
    pub fn output_named<T: GpuPod>(&mut self, name: &str) -> Option<Arc<D::Buffer<T>>>
    where
        D::Buffer<T>: 'static,
    {
        let mut state = self.builder.state.borrow_mut();
        let Some((id, buffer)) =
            state.add_buffer_ruled::<T>(name.to_owned(), false, self.dims, self.rule)
        else {
            self.ok = false;
            return None;
        };
        self.also.push(id);
        self.bound.push(id);
        self.second = Some(name.to_owned());
        Some(buffer)
    }

    /// Say which of the bound buffers (by their numbers) each of the two stages of a fused stage reads, as written.
    /// Call it after both outputs are taken. Macro support.
    pub fn fused_reads(&mut self, first: &[usize], second: &[usize]) {
        let second_name = self.second.clone().unwrap_or_default();
        self.members = vec![
            Member {
                name: self.name.clone(),
                reads: first.to_vec(),
            },
            Member {
                name: second_name,
                reads: second.to_vec(),
            },
        ];
    }

    /// The stage's handle when it could not be recorded (an error is in the builder): a handle no frame accepts.
    #[must_use]
    pub fn abandon<T, Rk>(self) -> Stage<T, Rk> {
        let state = self.builder.state.borrow();
        Stage::new(state.id, usize::MAX, self.dims)
    }

    /// [`abandon`](Self::abandon) for a fused stage: the two handles no frame accepts. Macro support.
    #[must_use]
    pub fn abandon_pair<T, U, Rk>(self) -> (Stage<T, Rk>, Stage<U, Rk>) {
        let state = self.builder.state.borrow();
        (
            Stage::new(state.id, usize::MAX, self.dims),
            Stage::new(state.id, usize::MAX, self.dims),
        )
    }

    /// Record an error of the map layer (a limit of the device, a uniform that would not be made).
    pub fn fail_map(&mut self, error: map::Error) {
        self.fail_stage(error);
    }

    /// Record a device error of this stage's preparation.
    pub fn fail(&mut self, error: D::Error) {
        self.fail_stage(D::map_error(error));
    }

    /// Record `source` as the failure of this stage: it names the batch and the stage, like the one `finish` records.
    fn fail_stage(&mut self, source: map::Error) {
        let mut state = self.builder.state.borrow_mut();
        let batch = state.name.clone();
        state.fail(Error::StageDevice {
            batch,
            stage: self.name.clone(),
            source,
        });
        drop(state);
        self.ok = false;
    }

    /// Seal the stage: the kernel call `build` makes over `keep`, `update`, which rewrites the stage's extent record from
    /// the parameters' values and the buffers' extents when one of them changed, and `keep_with`, which makes the
    /// stage's `keep` again over the buffers of a resized frame (the stage is then prepared again with the same `build`,
    /// so `build` holds nothing of its own). Returns the handle of its result.
    pub fn finish<T, Rk, K, R, const N: usize>(
        self,
        keep: R,
        build: impl for<'o> Fn(&'o R) -> Call<'o, D, K, N> + Copy + 'static,
        update: impl Fn(&D, &mut D::Frame, &Values) -> Result<(), D::Error> + 'static,
        keep_with: impl Fn(&Layout<'_>) -> Result<R, Error> + 'static,
    ) -> Stage<T, Rk>
    where
        D: Run<K, N>,
        K: Kernel,
        R: 'static,
    {
        let (batch, dims) = (self.builder.state.borrow().id, self.dims);
        match self.seal(keep, build, update, keep_with) {
            Some(ids) => Stage::new(batch, ids[0], dims),
            None => Stage::new(batch, usize::MAX, dims),
        }
    }

    /// [`finish`](Self::finish) for a fused stage (two outputs, `output` then `output_named`): the handles of both
    /// results, in that order. The stage is one kernel call; it is named "a+b" for frame timing, and `stages()` and
    /// `report()` still describe the two stages as written (`fused_reads`).
    pub fn finish_pair<T, U, Rk, K, R, const N: usize>(
        self,
        keep: R,
        build: impl for<'o> Fn(&'o R) -> Call<'o, D, K, N> + Copy + 'static,
        update: impl Fn(&D, &mut D::Frame, &Values) -> Result<(), D::Error> + 'static,
        keep_with: impl Fn(&Layout<'_>) -> Result<R, Error> + 'static,
    ) -> (Stage<T, Rk>, Stage<U, Rk>)
    where
        D: Run<K, N>,
        K: Kernel,
        R: 'static,
    {
        let (batch, dims) = (self.builder.state.borrow().id, self.dims);
        match self.seal(keep, build, update, keep_with) {
            Some(ids) if ids.len() == 2 => (
                Stage::new(batch, ids[0], dims),
                Stage::new(batch, ids[1], dims),
            ),
            _ => (
                Stage::new(batch, usize::MAX, dims),
                Stage::new(batch, usize::MAX, dims),
            ),
        }
    }

    /// Record the stage in the batch: the numbers of the buffers it writes, or `None` when it could not be recorded
    /// (the error is in the builder).
    fn seal<K, R, const N: usize>(
        self,
        keep: R,
        build: impl for<'o> Fn(&'o R) -> Call<'o, D, K, N> + Copy + 'static,
        update: impl Fn(&D, &mut D::Frame, &Values) -> Result<(), D::Error> + 'static,
        keep_with: impl Fn(&Layout<'_>) -> Result<R, Error> + 'static,
    ) -> Option<Vec<usize>>
    where
        D: Run<K, N>,
        K: Kernel,
        R: 'static,
    {
        let Self {
            builder,
            mut name,
            reads,
            params,
            write,
            also,
            scatter,
            rule,
            second,
            members,
            alternate,
            ok,
            ..
        } = self;
        let mut state = builder.state.borrow_mut();
        let (true, Some(write)) = (ok, write) else {
            return None;
        };
        let mut described = name.clone();
        if let (false, Some(second)) = (members.is_empty(), &second) {
            described = format!("{name} and {second}");
            name = format!("{name}+{second}");
        }
        match state.device.prepare(keep, build) {
            Ok(prepared) => {
                let remake: Remake<D> = Box::new(move |device, layout| {
                    device
                        .prepare(keep_with(layout)?, build)
                        .map_err(|error| Error::Device(D::map_error(error)))
                });
                let mut rec =
                    StageRec::kernel(name, prepared, Box::new(update), params, reads, write)
                        .with_remake(remake);
                rec.guard = alternate.map(|(_, bound)| Guard::Member(bound));
                let mut written = vec![write];
                if scatter {
                    written.extend(&also);
                    rec = rec.with_scatter(also, rule);
                } else if !members.is_empty() {
                    written.extend(&also);
                    rec = rec.with_fused(also, members);
                }
                state.stages.push(rec);
                Some(written)
            }
            Err(error) => {
                let batch = state.name.clone();
                state.fail(Error::StageDevice {
                    batch,
                    stage: described,
                    source: D::map_error(error),
                });
                None
            }
        }
    }
}

/// The value of a `gpu_batch!` call that did not compile: it names the device type, so that the code after the call
/// type-checks and one mistake stays one error. Never runs. Macro support.
#[doc(hidden)]
pub fn failed<D: BatchDevice, H: DeviceRef<Device = D>, O>(
    _device: &H,
) -> Result<(Batch<D>, O), Error> {
    unreachable!("a `gpu_batch!` that failed to compile is never run")
}

/// The batch of a `gpu_batch!`: run `block` as the build scope and seal what it recorded. Macro support; the macro
/// is the form to write. `in_flight` is the `in_flight(n)` of the macro (1 to 4, checked there); the function clamps
/// 0 to 1.
///
/// # Errors
///
/// [`Error::NestedBuild`] when a build is already running on this thread; the first error the block recorded; and
/// [`Error::Hazard`] for a stage that binds one buffer read-only and read-write.
#[doc(hidden)]
pub fn build<D: BatchDevice, H: DeviceRef<Device = D>, O>(
    name: &str,
    device: &H,
    in_flight: u32,
    block: impl FnOnce(&Builder<D>) -> O,
) -> Result<(Batch<D>, O), Error> {
    if BUILDING.with(Cell::get) {
        return Err(Error::NestedBuild {
            batch: name.to_owned(),
        });
    }
    let builder = Builder {
        state: Rc::new(RefCell::new(BuildState {
            id: NEXT_BATCH.fetch_add(1, Ordering::Relaxed),
            name: name.to_owned(),
            device: device.handle(),
            sealed: false,
            error: None,
            next_name: None,
            anonymous: 0,
            buffers: Vec::new(),
            allocs: Vec::new(),
            stages: Vec::new(),
            params: Vec::new(),
            exposed: Vec::new(),
            timing: FrameTiming::Off,
            deferred: Vec::new(),
            flushes: Vec::new(),
            alternates: VecDeque::new(),
            alternate_bound: 0,
        })),
    };
    let output = {
        let _guard = BuildingGuard::enter();
        let output = block(&builder);
        // A guarded pair's alternates are taken by the two drafts that follow it at once; one left over means a guarded
        // pair not followed by its two member drafts (a macro regression). Checked before `place_syncs`, whose sync
        // stages are recorded through `draft()` and would take a leftover alternate silently.
        debug_assert!(
            {
                let state = builder.state.borrow();
                state.error.is_some() || state.alternates.is_empty()
            },
            "a guarded pair was not followed by its two member drafts"
        );
        builder.place_syncs();
        output
    };
    let mut state = builder.state.borrow_mut();
    state.sealed = true;
    if let Some(error) = state.error.take() {
        return Err(error);
    }
    // The stage of the op that made each buffer: nothing later writes it.
    let mut made_by: Vec<Option<usize>> = vec![None; state.buffers.len()];
    for (index, stage) in state.stages.iter().enumerate() {
        for id in stage.written() {
            if stage.reads.contains(&id) {
                return Err(Error::Hazard {
                    batch: state.name.clone(),
                    stage: stage.described(),
                    buffer: state.buffers[id].name.clone(),
                });
            }
            if let Some(op) = made_by[id] {
                return Err(Error::Overwrite {
                    batch: state.name.clone(),
                    stage: stage.described(),
                    op: state.stages[op].described(),
                    buffer: state.buffers[id].name.clone(),
                });
            }
        }
        if stage.plan.is_some() {
            for id in stage.written() {
                made_by[id] = Some(index);
            }
        }
    }
    let mut exposed = vec![false; state.buffers.len()];
    for &id in &state.exposed {
        exposed[id] = true;
    }
    let params = core::mem::take(&mut state.params);
    let values = params.iter().map(|entry| entry.value).collect();
    let mut stages = core::mem::take(&mut state.stages);
    let carried = stages
        .iter()
        .enumerate()
        .filter_map(|(stage, rec)| {
            rec.merge.filter(|merge| merge.spare).map(|merge| Carried {
                target: merge.target,
                win: merge.win,
                val: merge.val,
                stage,
            })
        })
        .collect();
    // A stage depends on the parameters that give the extents of the buffers it binds, as on the ones its body reads: a
    // `set` of one of them records its extent record again.
    for stage in &mut stages {
        let bound = stage.reads.iter().copied().chain(stage.written());
        let ruled: Vec<usize> = bound
            .filter_map(|id| match state.buffers[id].rule {
                Rule::Param(param) => Some(param),
                Rule::Fixed(_) => None,
            })
            // A scatter stage's rows give its extents, whatever the buffers it writes have.
            .chain(stage.extent.and_then(|rule| match rule {
                Rule::Param(param) => Some(param),
                Rule::Fixed(_) => None,
            }))
            .collect();
        for param in ruled {
            if !stage.params.contains(&param) {
                stage.params.push(param);
            }
        }
    }
    let prepared = stages
        .iter_mut()
        .map(|stage| stage.prepared.take().map(Arc::new))
        .collect();
    let plans = stages
        .iter_mut()
        .map(|stage| stage.first.take().into_iter().collect())
        .collect();
    let mut metas = Vec::new();
    let mut dims = Vec::new();
    let mut live = Vec::new();
    for (entry, alloc) in core::mem::take(&mut state.buffers)
        .into_iter()
        .zip(core::mem::take(&mut state.allocs))
    {
        metas.push(BufMeta {
            name: Arc::from(entry.name),
            input: entry.input,
            stride: entry.stride,
            rule: entry.rule,
            alloc,
        });
        dims.push(entry.dims);
        live.push(entry.buffer);
    }
    let depth = usize::try_from(in_flight.max(1)).unwrap_or(1);
    // The one place a batch's timing objects are made (a level of `Off` makes none).
    let timing = match state.timing {
        FrameTiming::Off => None,
        level => state
            .device
            .timing_open(level, stages.len(), depth)
            .map(|opened| TimingState {
                level,
                handle: opened.handle,
                period_ns: opened.period_ns,
            }),
    };
    let core = Core {
        id: state.id,
        name: Arc::from(state.name.as_str()),
        device: Arc::clone(&state.device),
        buffers: metas,
        stages,
        params,
        exposed,
        carried,
        generation: AtomicU64::new(0),
        run: Mutex::new(RunState {
            values,
            dims,
            buffers: live,
            prepared,
            plans,
            live: false,
            depth,
            pending: VecDeque::new(),
            stale: Stale::default(),
            frames: 0,
            watch: Vec::new(),
            extent_records: 0,
        }),
        timing,
    };
    // The cell of `core` is not `Sync` (the CPU device's buffers are single-threaded); the batch is a shared handle for
    // its frames and tickets, which run on the thread that owns the device.
    #[allow(clippy::arc_with_non_send_sync)]
    let core = Arc::new(core);
    Ok((Batch { core }, output))
}
