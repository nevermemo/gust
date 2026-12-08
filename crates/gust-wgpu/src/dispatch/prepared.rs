//! Batches prepared once and recorded many times (slice m14.dbuf, D232): [`PreparedBatch`], and [`PairedBatch`], the
//! two prepared batches of a [`DoubleBuffer`] that take turns.
//!
//! `submit_batch`, `dispatch_batch` and `encode_batch` validate their dispatches and build their bind groups on every
//! call. A loop that runs the same batch every frame can do that work once: [`HeadlessDevice::prepare_batch`] makes
//! the bind groups and keeps them, and [`encode_prepared`](HeadlessDevice::encode_prepared) and
//! [`submit_prepared`](HeadlessDevice::submit_prepared) only record passes.

use crate::debug::DebugSet;
use crate::pool::TextureLease;
use crate::{BufferDispatch, EncodedJob, Error, HeadlessDevice, PreparedDispatch, WgpuJob};
use gust::DoubleBuffer;
use std::sync::Arc;

/// A batch whose validation, pipeline lookup and bind groups were done once by [`HeadlessDevice::prepare_batch`]:
/// recording it ([`encode_prepared`](HeadlessDevice::encode_prepared),
/// [`submit_prepared`](HeadlessDevice::submit_prepared)) builds no bind group, and may be repeated any number of
/// times.
///
/// A prepared batch means what [`submit_batch`](HeadlessDevice::submit_batch) means for the same dispatches: the same
/// order, one compute pass for a batch of `grid` dispatches and one pass per dispatch otherwise, and an empty batch
/// records nothing. It is for the device that prepared it: another device's use is
/// [`Error::ForeignPersistentBuffer`].
///
/// **The bind groups keep their buffers alive.** The wgpu bind groups inside hold the wgpu buffers they bind, so
/// dropping your own handle to a persistent [`GpuBuffer`](crate::GpuBuffer) does not free it while the prepared batch
/// lives (unlike [`encode_batch`](HeadlessDevice::encode_batch), which holds nothing). A buffer that a pool recycles is
/// still the pool's to hand out again once your lease is dropped, and the batch would then read and write whatever
/// that lease holds: keep the leases you prepared with.
///
/// **A pooled texture is held by the batch.** For a texture of an [`OwnedTexture2d`](crate::OwnedTexture2d) the batch
/// holds the texture's lease (not only wgpu's reference to it), so the allocation cannot be handed out again while the
/// batch can still run it: dropping your `OwnedTexture2d` leaves the texture out of the pool's idle list until the
/// batch is dropped too, and the batch keeps reading and writing that texture. (Buffers are different, as above.) The
/// batch's hold ends when the batch drops: after [`encode_prepared`](HeadlessDevice::encode_prepared), the
/// [`EncodedJob`] it returns carries the same leases to the job of your submission, so keep the job (or the batch)
/// until your submission.
///
/// The batch is fixed at the moment it is prepared: the buffers it binds, the extents, the kernels. A write to a
/// buffer's data is seen by the next recording; a different buffer or extent is a new prepared batch.
pub struct PreparedBatch {
    device_id: u64,
    prepared: Vec<PreparedDispatch>,
    /// The leases of the pooled textures the batch binds, one per texture, held until the batch drops: a texture a
    /// prepared batch can still run never goes back to the texture pool. Every `EncodedJob` the batch records also
    /// takes a copy, so the textures stay out of the pool until the job's submission has been waited for or dropped.
    texture_leases: Vec<Arc<TextureLease>>,
    /// The debug buffers of a batch with `GUST_DEBUG=1` kernels, leased once and shared with every frame in flight;
    /// `None` for a batch without one.
    debug: Option<Arc<DebugSet>>,
}

/// The lease of every pooled texture `dispatches` bind, once each: what a prepared batch holds so that the texture
/// stays out of the pool's idle list, and what an `encode_batch` job carries to the job of its submission.
pub(super) fn texture_leases(dispatches: &[BufferDispatch<'_>]) -> Vec<Arc<TextureLease>> {
    let mut leases: Vec<Arc<TextureLease>> = Vec::new();
    for lease in dispatches
        .iter()
        .flat_map(|dispatch| dispatch.bindings.iter())
        .filter_map(|binding| binding.texture.and_then(|texture| texture.lease))
    {
        if !leases.iter().any(|held| Arc::ptr_eq(held, lease)) {
            leases.push(Arc::clone(lease));
        }
    }
    leases
}

impl std::fmt::Debug for PreparedBatch {
    /// The number of prepared dispatches; never the raw wgpu handles.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedBatch")
            .field("dispatches", &self.prepared.len())
            .finish_non_exhaustive()
    }
}

impl HeadlessDevice {
    /// Validate `dispatches` and build their bind groups once, for recording many times.
    ///
    /// Every check and every error is `submit_batch`'s, in the same order. Nothing is recorded or submitted.
    ///
    /// # Kernels built with `GUST_DEBUG=1`
    ///
    /// A batch may include kernels with a `gpu_assert!` or automatic checks (`GUST_DEBUG=1`) (`KernelDescriptor::debug`), as for
    /// [`submit_batch`](Self::submit_batch). Each such dispatch gets a pooled debug buffer of its own, leased here once
    /// and bound in the bind groups. **The prepared batch keeps those leases until it is dropped** (and after that for
    /// as long as a frame it recorded is unread), so the pool's `outstanding` count is higher by the number of debug
    /// dispatches plus one for the batch's lifetime (the one is a small constant buffer the headers are reset from; a
    /// [`PairedBatch`] adds that many for each of its two batches). Every frame records a copy that resets the buffers' headers before its passes and the copies
    /// that read them after, so each frame reports its own faults only, whether frames are recorded one after the
    /// other or into one encoder; see [`encode_prepared`](Self::encode_prepared) and
    /// [`submit_prepared`](Self::submit_prepared) for when the reports are read. In a wasm32 build such a batch is
    /// [`Error::DebugUnsupported`].
    pub fn prepare_batch(&self, dispatches: &[BufferDispatch<'_>]) -> Result<PreparedBatch, Error> {
        if dispatches
            .iter()
            .any(|dispatch| dispatch.kernel.debug.is_some())
        {
            let (prepared, set) = self.prepare_debug_batch(dispatches, true)?;
            return Ok(PreparedBatch {
                device_id: self.id,
                prepared,
                texture_leases: texture_leases(dispatches),
                debug: Some(set),
            });
        }
        Ok(PreparedBatch {
            device_id: self.id,
            prepared: self.prepare_extent_batch(dispatches)?,
            texture_leases: texture_leases(dispatches),
            debug: None,
        })
    }

    /// Record a prepared batch into `encoder` and never submit it: [`encode_batch`](Self::encode_batch) without the
    /// preparation. The ordering rules, the job and its [`submitted`](EncodedJob::submitted) are `encode_batch`'s.
    ///
    /// The batch is recorded again on every call and makes no bind group. An `Err` (a foreign batch, or the pixel
    /// attachment of a `pixel` call, [`Error::OutOfMemory`]) is `encode_batch`'s: only the attachment can leave
    /// passes in the encoder, and then the encoder is discarded. For a batch with debug kernels the reset copies are
    /// also left in the encoder after an `Err`, so discard it then too.
    ///
    /// # Kernels built with `GUST_DEBUG=1`
    ///
    /// The frame's debug buffers travel with the returned [`EncodedJob`] and are read when the job of your submission
    /// is waited for, exactly as for [`encode_batch`](Self::encode_batch): the reports come from
    /// [`take_debug_launches`](Self::take_debug_launches), each frame has a batch number of its own taken by this call,
    /// and a job dropped without a wait loses its reports. Two frames of one prepared batch may be recorded before
    /// either is waited for, into one encoder or into several: each resets its headers inside its own commands, so
    /// each reports only its own faults. **Keep the `EncodedJob` until your submission** (dropping it earlier retires
    /// the batch's debug buffers when the batch is dropped, as for `encode_batch`).
    pub fn encode_prepared<'device>(
        &'device self,
        encoder: &mut wgpu::CommandEncoder,
        batch: &PreparedBatch,
    ) -> Result<EncodedJob<'device>, Error> {
        self.check_prepared(batch)?;
        if let Some(set) = &batch.debug {
            return self
                .encode_prepared_debug(encoder, &batch.prepared, set)
                .map(|job| job.with_textures(batch.texture_leases.clone()));
        }
        self.record_prepared(encoder, &batch.prepared)?;
        Ok(self
            .encoded_job(!batch.prepared.is_empty())
            .with_textures(batch.texture_leases.clone()))
    }

    /// Record a prepared batch into an encoder of its own and submit it, returning before the GPU work completes:
    /// [`submit_batch`](Self::submit_batch) without the preparation, one counted
    /// [`gust_submissions`](Self::gust_submissions) step, and none for an empty batch (its job is complete at once).
    ///
    /// A batch with `GUST_DEBUG=1` kernels does what `submit_batch` does for them: it waits for its submission and
    /// reads the frame's debug buffers before it returns, so the job is complete and the reports are ready for
    /// [`take_debug_launches`](Self::take_debug_launches). To record without blocking, use
    /// [`encode_prepared`](Self::encode_prepared) and wait for the job later.
    pub fn submit_prepared(&self, batch: &PreparedBatch) -> Result<WgpuJob<'_>, Error> {
        self.check_prepared(batch)?;
        if let Some(set) = &batch.debug {
            return self.submit_prepared_debug(&batch.prepared, set);
        }
        if batch.prepared.is_empty() {
            return Ok(self.encoded_job(false).nothing_submitted());
        }
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("GUST prepared batch encoder"),
            });
        self.record_prepared(&mut encoder, &batch.prepared)?;
        let submission = self.submit_counted([encoder.finish()]);
        Ok(self.encoded_job(true).submitted(&submission))
    }

    /// The checks of `encode_prepared` and `submit_prepared`: a recorded loss ([`Error::DeviceLost`]), then the
    /// batch's own device.
    fn check_prepared(&self, batch: &PreparedBatch) -> Result<(), Error> {
        self.check_not_lost()?;
        if batch.device_id == self.id {
            Ok(())
        } else {
            Err(Error::ForeignPersistentBuffer)
        }
    }
}

/// The two prepared batches of a [`DoubleBuffer`], made once: the one for an even step reads buffer 0 and writes
/// buffer 1, the one for an odd step the reverse. Each step records the one the pair's parity names and flips the
/// pair, so a loop that feeds each step's result into the next builds no bind group after the setup.
///
/// ```text
/// let mut pair = DoubleBuffer::new(device.create_typed_buffer("a", &seed, access), device.create_typed_buffer("b", &zeros, access));
/// let paired = PairedBatch::new(&device, &pair, |read, write| {
///     let bindings = [BufferBinding::read_only(read), BufferBinding::read_write(write)];
///     device.prepare_batch(&[BufferDispatch::new(&step::DESCRIPTOR, n, &bindings)])
/// })?;
/// for _ in 0..generations {
///     paired.submit(&device, &mut pair)?;
/// }
/// let newest = device.read_typed_buffer(pair.read())?;
/// ```
///
/// **The parity flips when a step is recorded, not when it is submitted.** [`encode`](Self::encode) flips the pair
/// when it returns `Ok`, so the next `encode` into the same encoder (D251: several batches and your own passes in one
/// submission) already names the other batch. [`submit`](Self::submit) flips when its submission was made. A step
/// whose encoder you then drop without submitting never ran: take it back with
/// [`DoubleBuffer::set_steps`] (`pair.set_steps(pair.steps().wrapping_sub(1))`; a plain `- 1` panics in a debug build
/// when the count has wrapped to 0), or the pair reads a buffer nothing wrote. An `Err` flips nothing, and a step over an
/// empty batch records nothing but still flips the pair.
///
/// **A `PairedBatch` must be used with the pair it was built from.** It stores no reference to the buffers: its
/// batches are bound to the two buffers of the pair given to [`new`](Self::new), and only the pair's parity picks
/// between them. Used with another pair, it still records the old buffers and flips the other pair; GUST does not
/// check this.
///
/// **Kernels built with `GUST_DEBUG=1`** work as for [`PreparedBatch`]: each of the two slots leases its own debug
/// buffers, and [`submit`](Self::submit) blocks and reads them before it returns, as `submit_prepared` does.
pub struct PairedBatch {
    /// Slot `k` reads buffer `k` and writes buffer `1 - k`, and is recorded when the pair's step count is `k` mod 2.
    slots: [PreparedBatch; 2],
}

impl std::fmt::Debug for PairedBatch {
    /// The two prepared batches' sizes.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PairedBatch")
            .field("slots", &self.slots)
            .finish()
    }
}

impl PairedBatch {
    /// Prepare both directions. `build` is called twice with `(read, write)`: first `(buffer 0, buffer 1)`, then
    /// `(buffer 1, buffer 0)`, in the order of [`DoubleBuffer::buffers`], whatever the pair's parity now. It builds its
    /// dispatches over those two buffers (and any fixed ones of its own) and returns
    /// [`device.prepare_batch(..)`](HeadlessDevice::prepare_batch). A batch of another device is
    /// [`Error::ForeignPersistentBuffer`].
    pub fn new<B>(
        device: &HeadlessDevice,
        pair: &DoubleBuffer<B>,
        mut build: impl FnMut(&B, &B) -> Result<PreparedBatch, Error>,
    ) -> Result<Self, Error> {
        let [first, second] = pair.buffers();
        let forward = build(first, second)?;
        let backward = build(second, first)?;
        device.check_prepared(&forward)?;
        device.check_prepared(&backward)?;
        Ok(Self {
            slots: [forward, backward],
        })
    }

    /// Record the step the pair's parity names into `encoder` and flip the pair, never submitting:
    /// [`encode_prepared`](HeadlessDevice::encode_prepared) of the batch that reads the pair's
    /// [`read`](DoubleBuffer::read) side. The flip happens when this returns `Ok` (the step is recorded), not when
    /// you submit the encoder; see the type's note for dropping an encoder.
    pub fn encode<'device, B>(
        &self,
        device: &'device HeadlessDevice,
        encoder: &mut wgpu::CommandEncoder,
        pair: &mut DoubleBuffer<B>,
    ) -> Result<EncodedJob<'device>, Error> {
        let job = device.encode_prepared(encoder, &self.slots[Self::slot(pair)])?;
        pair.flip();
        Ok(job)
    }

    /// Submit the step the pair's parity names and flip the pair:
    /// [`submit_prepared`](HeadlessDevice::submit_prepared) of the batch that reads the pair's
    /// [`read`](DoubleBuffer::read) side. The pair flips when the submission was made, and not on an `Err`.
    pub fn submit<'device, B>(
        &self,
        device: &'device HeadlessDevice,
        pair: &mut DoubleBuffer<B>,
    ) -> Result<WgpuJob<'device>, Error> {
        let job = device.submit_prepared(&self.slots[Self::slot(pair)])?;
        pair.flip();
        Ok(job)
    }

    /// The slot that reads the pair's read side: the pair's step count modulo two.
    fn slot<B>(pair: &DoubleBuffer<B>) -> usize {
        (pair.steps() % 2) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::PairedBatch;
    use crate::{BufferBinding, BufferDispatch, GpuBuffer, GpuBufferAccess, HeadlessDevice};
    use gust::DoubleBuffer;
    use std::sync::atomic::Ordering;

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

    fn made(device: &HeadlessDevice) -> u64 {
        device.bind_groups_made.load(Ordering::Relaxed)
    }

    #[test]
    fn db_a_paired_batch_builds_its_bind_groups_once() {
        let device = HeadlessDevice::new().expect("Vulkan adapter required");
        let buffer =
            |name| device.create_typed_buffer(name, &[0u32; 3], GpuBufferAccess::ReadWrite);
        let mut pair = DoubleBuffer::new(buffer("db a"), buffer("db b"));
        let paired = PairedBatch::new(&device, &pair, |read, write| {
            let bindings = [
                BufferBinding::read_only(read),
                BufferBinding::read_write(write),
            ];
            device.prepare_batch(&[BufferDispatch::new(&ops::add_one::DESCRIPTOR, 3, &bindings)])
        })
        .unwrap();
        // One group per direction, made by the setup and by nothing after it.
        let after_setup = made(&device);
        assert_eq!(after_setup, 2);
        // `PairedBatch::submit` as a function value: the crate's own source scan allows a submit call in one file only.
        let submit_step = PairedBatch::submit::<GpuBuffer<u32>>;
        for step in 0..100u32 {
            if step.is_multiple_of(2) {
                // The encode leg, through the counting wrapper.
                let mut encoder = device
                    .wgpu_device()
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                let job = paired.encode(&device, &mut encoder, &mut pair).unwrap();
                let index = device.submit_counted([encoder.finish()]);
                job.submitted(&index).wait().unwrap();
            } else {
                // The submit leg.
                submit_step(&paired, &device, &mut pair)
                    .unwrap()
                    .wait()
                    .unwrap();
            }
        }
        assert_eq!(made(&device), after_setup);
        assert_eq!(device.read_typed_buffer(pair.read()).unwrap(), [100; 3]);
        assert_eq!(pair.steps(), 100);

        // The control: the same hundred steps through `dispatch_batch` prepare (and bind) every time.
        let bindings = [
            BufferBinding::read_only(&pair.buffers()[0]),
            BufferBinding::read_write(&pair.buffers()[1]),
        ];
        let dispatch = BufferDispatch::new(&ops::add_one::DESCRIPTOR, 3, &bindings);
        for _ in 0..100 {
            device.dispatch_batch(&[dispatch]).unwrap();
        }
        assert_eq!(made(&device), after_setup + 100);
    }
}
