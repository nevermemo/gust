//! Batches recorded into a caller's command encoder (m14.encb): [`HeadlessDevice::encode_batch`] and the
//! [`EncodedJob`] it returns. [`HeadlessDevice::submit_batch`] is built from the same two steps.
//! [`HeadlessDevice::encode_dispatch_indirect`] (m14.indenc, native only) records one indirect dispatch beside
//! them and returns the same job.

use super::prepared::texture_leases;
use crate::debug::PendingDebug;
use crate::pool::TextureLease;
#[cfg(not(target_arch = "wasm32"))]
use crate::{
    BindGroupSlot, BufferBinding, GpuBuffer, encode::encode_indirect_pass, is_indirect_args_layout,
    render,
};
use crate::{BufferDispatch, Error, HeadlessDevice, PassTimestamps, PreparedDispatch, WgpuJob};
#[cfg(not(target_arch = "wasm32"))]
use gust::{Access, GpuPod, ScalarKind, TypeLayoutKind};
#[cfg(target_arch = "wasm32")]
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

/// The label of every pass `encode_batch` records.
const BATCH_PASS_LABEL: &str = "GUST typed batched pass";
/// The label of the pass `encode_dispatch_indirect` records.
#[cfg(not(target_arch = "wasm32"))]
const INDIRECT_PASS_LABEL: &str = "GUST encoded indirect compute pass";

impl HeadlessDevice {
    /// Record a batch into `encoder`, as one compute pass when every dispatch is a `grid` dispatch and one pass per
    /// dispatch otherwise, and never submit it. This is the form for a caller that
    /// records its own passes on a shared device ([`adopt`](Self::adopt)) and wants GUST work and its own in one
    /// command buffer and one queue submission: encode GUST's batch, record your own commands, encode another batch,
    /// call `finish` and `queue.submit` once, then hand the [`SubmissionIndex`](wgpu::SubmissionIndex) to
    /// [`EncodedJob::submitted`], which returns the same [`WgpuJob`] that [`submit_batch`](Self::submit_batch) does.
    ///
    /// ```no_run
    /// # use gust_wgpu::{BufferDispatch, HeadlessDevice};
    /// # fn frame(
    /// #     device: &HeadlessDevice,
    /// #     first: &[BufferDispatch<'_>],
    /// #     second: &[BufferDispatch<'_>],
    /// # ) -> Result<(), gust_wgpu::Error> {
    /// let mut encoder = device
    ///     .wgpu_device()
    ///     .create_command_encoder(&gust_wgpu::wgpu::CommandEncoderDescriptor::default());
    /// let a = device.encode_batch(&mut encoder, first)?;
    /// // ... your own copies and passes, recorded into `encoder` ...
    /// let b = device.encode_batch(&mut encoder, second)?;
    /// let index = device.wgpu_queue().submit([encoder.finish()]);
    /// let (a, b) = (a.submitted(&index), b.submitted(&index));
    /// a.wait()?;
    /// b.wait()?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// The batch means what [`submit_batch`](Self::submit_batch) means: the same validation, the same order (every
    /// dispatch sees the writes of the one before it, in one pass or across passes), and an empty request is valid and
    /// records nothing.
    ///
    /// # Typed calls in your own encoder
    ///
    /// A generated typed call is a dispatch already: `BufferDispatch::from(&call)`, or `(&call).into()`, is the
    /// dispatch that [`submit_batch`](Self::submit_batch) runs for `kernel::submit`, so a batch of typed calls needs no
    /// hand-ordered `BufferBinding` list. The arguments of `kernel::call` and `kernel::call_extent` are checked by type
    /// when you build the call (an element type, a buffer where a texture is wanted, another device type), and the
    /// device checks the rest (access, length, aliasing) when `encode_batch` validates the dispatch, exactly as for a
    /// hand-built one. Textures and samplers work like buffers. The four cases of a frame of this shape:
    ///
    /// 1. One [`OwnedTexture2d`](crate::OwnedTexture2d) bound two ways across calls, read-write storage in one kernel
    ///    and a sampled `Texture2D` in another: each call states its own access, the same texture is the argument.
    /// 2. An extent call over the texture: `call_extent(Extent::new(w, h, 1), &texture)`.
    /// 3. A call that mixes an n-element buffer, a texture of any size (independent of n) and a one-word control
    ///    buffer: wrap the control buffer in `Independent(&control)`. A texture is never held to the element count.
    /// 4. Several calls in one array, the second writing the texture the first wrote: `[(&a).into(), (&b).into()]`.
    ///    Shared borrows of the one texture are fine; the dispatches run in the order of the array, so `b` sees the
    ///    writes of `a`, as in [Ordering](#ordering).
    ///
    /// ```no_run
    /// use gust::{Extent, Independent, TextureUse, gpu_module, texture::R32Float};
    /// use gust_wgpu::{BufferDispatch, GpuBufferAccess, HeadlessDevice, OwnedTexture2d};
    ///
    /// #[gpu_module]
    /// mod frame {
    ///     /// `field = x + 10 y`, a read-write storage texture.
    ///     #[kernel(workgroup_size(8, 8, 1))]
    ///     pub fn base(id: SV_DispatchThreadID, mut field: StorageTexture2D<R32Float>) {
    ///         if id.x < field.width() && id.y < field.height() {
    ///             field.store(id.x, id.y, id.x as f32 + 10.0f32 * id.y as f32);
    ///         }
    ///     }
    ///
    ///     /// An n-element buffer, a texture independent of n and a one-word control buffer.
    ///     #[kernel(workgroup_size(64, 1, 1))]
    ///     pub fn bump(
    ///         id: SV_DispatchThreadID,
    ///         mut field: StorageTexture2D<R32Float>,
    ///         mut agents: RWStructuredBuffer<u32>,
    ///         mut control: RWStructuredBuffer<u32>,
    ///     ) {
    ///         let i = id.x;
    ///         if i < agents.len() {
    ///             let x = i % field.width();
    ///             let y = i / field.width();
    ///             field.store(x, y, field.load(x, y) * 2.0f32 + 1.0f32);
    ///             agents[i] = i;
    ///             if i == 0u32 {
    ///                 control[0] = agents.len();
    ///             }
    ///         }
    ///     }
    ///
    ///     /// The texture, sampled, into a buffer.
    ///     #[kernel(workgroup_size(8, 8, 1))]
    ///     pub fn read(id: SV_DispatchThreadID, src: Texture2D<f32>, mut out: RWStructuredBuffer<f32>) {
    ///         if id.x < src.width() && id.y < src.height() {
    ///             out[id.y * src.width() + id.x] = src.load(id.x, id.y);
    ///         }
    ///     }
    /// }
    ///
    /// fn main() -> Result<(), gust_wgpu::Error> {
    ///     let device = std::sync::Arc::new(HeadlessDevice::new()?);
    ///     let (w, h) = (9, 5);
    ///     let n = w * h;
    ///     let texture = OwnedTexture2d::<R32Float>::zeroed_on(
    ///         &device, w, h, TextureUse::SAMPLED | TextureUse::STORAGE,
    ///     )?;
    ///     let agents = device.create_typed_buffer("agents", &vec![0u32; n as usize], GpuBufferAccess::ReadWrite);
    ///     let control = device.create_typed_buffer("control", &[0u32], GpuBufferAccess::ReadWrite);
    ///     let out = device.create_typed_buffer("out", &vec![0.0f32; n as usize], GpuBufferAccess::ReadWrite);
    ///     let extent = Extent::new(w, h, 1);
    ///
    ///     // The calls must outlive the `encode_batch` call (the dispatches borrow them); the buffers and the texture
    ///     // must outlive your `queue.submit`.
    ///     let base = frame::base::call_extent(extent, &texture);
    ///     let bump = frame::bump::call(n, &texture, &agents, Independent(&control));
    ///     let read = frame::read::call_extent(extent, &texture, &out);
    ///     let batch: [BufferDispatch<'_>; 3] = [(&base).into(), (&bump).into(), (&read).into()];
    ///
    ///     let mut encoder = device
    ///         .wgpu_device()
    ///         .create_command_encoder(&gust_wgpu::wgpu::CommandEncoderDescriptor::default());
    ///     let job = device.encode_batch(&mut encoder, &batch)?;
    ///     // ... your own passes, recorded into `encoder` ...
    ///     let index = device.wgpu_queue().submit([encoder.finish()]);
    ///     job.submitted(&index).wait()?;
    ///     Ok(())
    /// }
    /// ```
    ///
    /// The `Call` values need to live only until `encode_batch` returns: the validation, the bind groups and the
    /// recording all happen inside that call, and the returned [`EncodedJob`] holds no borrow of them. What must live
    /// until your `queue.submit` is what the dispatches bind (see the buffers rule under [Ordering](#ordering)); a
    /// pooled `OwnedTexture2d` is held by the job while you keep the [`EncodedJob`]. A typed call exists for every
    /// kernel the macro builds, a hand-written `#[kernel]` and a texture kernel included.
    ///
    /// # Errors leave the encoder alone, with one exception
    ///
    /// Every fallible step that does not need the encoder runs before the first pass is recorded: the validation of
    /// every dispatch against the kernel and the device's limits, the pipeline lookup or compilation, and the bind
    /// groups. An `Err` from any of those leaves `encoder` exactly as it was, so you can go on recording into it.
    /// The one step that can only fail while recording is the attachment of a `pixel` call
    /// ([`Error::OutOfMemory`] named `GUST pixel attachment`): earlier dispatches of the same batch may already be in
    /// the encoder, so on that error **discard the encoder** (and with it the batch and whatever else it holds).
    ///
    /// # Ordering
    ///
    /// All of this is the single-queue order of wgpu, which GUST does not add to or change.
    ///
    /// - **Submission order, not completion.** The submissions of one queue behave as if they ran in the order they
    ///   were submitted. A later submission sees the writes of an earlier one, with no barrier of yours. That is an
    ///   order, not a promise that the earlier work has finished before the later work starts. Inside one command
    ///   buffer the order is the order of recording: your pass between two GUST batches sees the first batch's writes
    ///   and the second batch sees yours.
    /// - **`queue.write_buffer` lands before the next submission.** A write you queue after this call and before your
    ///   `queue.submit` is applied before the encoder's commands run, so the batch recorded here sees it, although it
    ///   was recorded earlier. To order a write after a batch, submit the batch first.
    /// - **Nothing runs until you submit.** This call records; [`EncodedJob::submitted`] after the submission is
    ///   what makes a job. A job made with a wrong index (another submission's, or one from before your
    ///   `queue.submit`) is not detected: it waits for that other submission, and a wait on it proves nothing about
    ///   this batch. An encoding that is never submitted does nothing and its job is never made.
    /// - **Callbacks and mappings.** A `map_async` or `on_submitted_work_done` callback, and the completion of a
    ///   GUST readback or job, fire when the device is polled: by a blocking GUST call, by a poll of yours, or by
    ///   wgpu's own maintenance, which may run inside `queue.submit`. A mapping you request on a buffer this
    ///   encoding writes is valid only after your submission. Do not hold a lock across `queue.submit` that a callback
    ///   of yours takes.
    /// - **GUST submits on its own account** in these calls, each counted by
    ///   [`gust_submissions`](Self::gust_submissions), which names them: [`submit_batch`](Self::submit_batch) and the
    ///   typed `submit` and `dispatch` built on it, [`submit_batch_read`](Self::submit_batch_read),
    ///   `dispatch_batch_timed`, every read-back (the inspect read-back included),
    ///   `write_typed_buffer_timed`, the deprecated `dispatch_f32` and `dispatch_u32`, a recycled zeroed buffer (the
    ///   clear), a `GpuPool` growth and `execute_graph`. Each lands after what you submitted before
    ///   it. `encode_batch` and `EncodedJob::submitted` submit nothing.
    /// - **Keep the buffers alive until your `queue.submit`.** The encoding does not hold the buffers it binds, nor
    ///   the `read` and `clear` buffers of [`encode_batch_read`](Self::encode_batch_read). A pooled buffer you drop
    ///   before your submission can be handed out again and written (`queue.write_buffer` lands before the
    ///   submission), and the batch then overwrites that data.
    /// - **Pooled textures are held by the job.** The returned [`EncodedJob`] holds the pool lease of every pooled
    ///   texture ([`OwnedTexture2d`](crate::OwnedTexture2d)) the batch binds and hands it to the job that
    ///   [`submitted`](EncodedJob::submitted) returns, so the texture stays out of the pool until that job is dropped.
    ///   So **keep the `EncodedJob`, then its job, until the submission has run**: an `OwnedTexture2d` you drop while
    ///   you still hold them is safe. If you drop the `EncodedJob` before your `queue.submit` (or never call
    ///   `submitted`), the hold ends then, the texture goes back to the pool, and its next owner's write or readback
    ///   runs before your unsubmitted batch. A command of your own in the same encoder, recorded through
    ///   [`as_wgpu_view`](crate::OwnedTexture2d::as_wgpu_view), is not held by anything: keep the `OwnedTexture2d`
    ///   until you have submitted.
    /// - **GUST cannot check that `encoder` belongs to this device.** Like the one-instance rule of
    ///   [`adopt`](Self::adopt), an encoder made on another device, or on another instance, is the caller's to
    ///   avoid: wgpu reports it at `finish` or `submit`, far from this call, or panics. The resources must be this
    ///   device's too (that part is checked: [`Error::ForeignPersistentBuffer`]).
    ///
    /// There is no timed form of this call, on purpose: the timestamp profiler's lock is held from the recording to the
    /// read of the result, which cannot span a submission that you make. Use
    /// `dispatch_batch_timed` when you need GPU time of a batch; it submits itself.
    ///
    /// # Kernels built with `GUST_DEBUG=1`
    ///
    /// A batch may include kernels with a `gpu_assert!` or automatic checks (`GUST_DEBUG=1`) (`KernelDescriptor::debug`). Each such dispatch gets a pooled
    /// buffer of its own, bound as its hidden last parameter, and the buffers travel with the returned
    /// [`EncodedJob`]; [`submitted`](EncodedJob::submitted) hands them to the [`WgpuJob`]. The reports are read when
    /// that job is waited for with [`wait`](WgpuJob::wait) (or when [`wait_timeout`](WgpuJob::wait_timeout) returns
    /// `Complete`), and then kept on the device
    /// ([`take_debug_launches`](Self::take_debug_launches), [`take_debug_reports`](Self::take_debug_reports)), in the
    /// order they are read. **A job dropped without `wait` loses its reports** (one line on stderr says how many).
    /// **Keep the `EncodedJob` until your submission**: dropping it before `submitted` retires its debug buffers
    /// (`PoolStats::retired`), because your encoder still binds them. Keep the buffers of the batch alive until your
    /// submission, as for any batch. The batch number of a report counts the debug batches this device has encoded or
    /// submitted, from 0 on a new device, in the order of the calls (numbers can skip, see [`DebugLaunch`](crate::DebugLaunch)).
    /// In a wasm32 build such a batch is [`Error::DebugUnsupported`].
    pub fn encode_batch<'device>(
        &'device self,
        encoder: &mut wgpu::CommandEncoder,
        dispatches: &[BufferDispatch<'_>],
    ) -> Result<EncodedJob<'device>, Error> {
        if dispatches
            .iter()
            .any(|dispatch| dispatch.kernel.debug.is_some())
        {
            return self
                .encode_debug_batch(encoder, dispatches)
                .map(|job| job.with_textures(texture_leases(dispatches)));
        }
        let prepared = self.prepare_extent_batch(dispatches)?;
        self.record_prepared(encoder, &prepared)?;
        Ok(self
            .encoded_job(!prepared.is_empty())
            .with_textures(texture_leases(dispatches)))
    }

    /// Record one indirect compute dispatch into `encoder` as a compute pass of its own, and never submit it: the
    /// workgroup counts are read on the GPU from three `u32` words of `args` at byte `args_offset`, which a kernel
    /// wrote earlier in the same encoder (for example in an [`encode_batch`](Self::encode_batch) before this call) or
    /// in an earlier submission. The returned [`EncodedJob`] and every rule of
    /// [`encode_batch`](Self::encode_batch) (ordering, the job after your `queue.submit`, buffers kept alive until
    /// it, an encoder GUST cannot check, the submission counter, no timed form) apply unchanged: this call submits
    /// nothing and is not counted by [`gust_submissions`](Self::gust_submissions).
    ///
    /// ```no_run
    /// # use gust_wgpu::{BufferDispatch, GpuVec, HeadlessDevice, RenderUse};
    /// # fn frame(
    /// #     device: &HeadlessDevice,
    /// #     handle: &gust_wgpu::DeviceHandle,
    /// #     writes_args: &[BufferDispatch<'_>],
    /// #     consumer: &BufferDispatch<'_>,
    /// # ) -> Result<(), gust_wgpu::Error> {
    /// // Three words (x, y, z workgroups) that a kernel of `writes_args` fills with the count of this frame.
    /// let args = GpuVec::<u32>::zeroed_with_use_on(handle, 3, RenderUse::INDIRECT)?;
    /// let mut encoder = device
    ///     .wgpu_device()
    ///     .create_command_encoder(&gust_wgpu::wgpu::CommandEncoderDescriptor::default());
    /// let a = device.encode_batch(&mut encoder, writes_args)?;
    /// let b = device.encode_dispatch_indirect(&mut encoder, consumer, args.as_buffer(), 0)?;
    /// let index = device.wgpu_queue().submit([encoder.finish()]);
    /// let (a, b) = (a.submitted(&index), b.submitted(&index));
    /// a.wait()?;
    /// b.wait()?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # The arguments buffer
    ///
    /// `args` is a buffer with the wgpu `INDIRECT` usage, non-empty, of element type `u32` or of exactly three `u32`
    /// fields: a buffer from [`create_indirect_buffer`](Self::create_indirect_buffer), or a `GpuVec<u32>` created
    /// with [`RenderUse::INDIRECT`](crate::RenderUse::INDIRECT) (a kernel writes that one as a plain `u32` array,
    /// which a three-field buffer cannot be bound as). Anything else is [`Error::IndirectArgsLayout`]. `args_offset`
    /// is in bytes and must be a multiple of 4, and its 12 bytes must lie inside the buffer's logical length (not the
    /// pooled size class behind a `GpuVec`): otherwise [`Error::IndirectArgsRange`].
    ///
    /// # The dispatch
    ///
    /// `dispatch.element_count` and the extent are ignored; every buffer binding must be bound with
    /// [`independent_length`](BufferBinding::independent_length) and be non-empty. A buffer binding without it is
    /// [`Error::IndirectBindingLength`] whatever its length, as in a staged graph. It is reported after the
    /// kernel checks and the resource binding count ([`Error::BindingCount`]), and before every other binding check (kind, layout, device, access, aliasing between
    /// bindings); an empty independent binding is
    /// [`Error::IndependentLengthEmpty`]. A `pixel` kernel has no indirect form, no binding may be a
    /// read-write binding of `args` ([`Error::AliasedBinding`]: wgpu refuses a usage scope that writes the buffer
    /// the GPU reads as arguments; read-only use is fine) and `args` must be this device's
    /// ([`Error::ForeignPersistentBuffer`]). The kernel and binding limits are checked as for a call, except the
    /// workgroup count.
    ///
    /// # Textures and samplers (m15.texpaths, provisional, D344)
    ///
    /// A kernel with a texture or sampler parameter is accepted. A texture has no length, so the independence rule above
    /// is for buffer bindings only, and a texture binding takes the checks of every other launch: its format, device,
    /// access and use, and aliasing by the identity of (texture, mip level, array layer), so a texture bound twice with
    /// a write is [`Error::AliasedBinding`] and two levels or layers of one texture are not the same resource. Samplers
    /// are passed with [`BufferDispatch::with_samplers`] as for [`encode_batch`](Self::encode_batch). The returned
    /// [`EncodedJob`] holds the pool lease of every pooled texture the dispatch binds, as `encode_batch`'s does. Samplers
    /// given to a kernel with no sampler parameter are [`Error::BindingCount`], as on `encode_batch`. Before
    /// m15.texpaths such a kernel was [`Error::UnsupportedParameter`]; a staged graph still refuses it.
    ///
    /// # Kernels built with `GUST_DEBUG=1`
    ///
    /// A kernel with a `gpu_assert!` or automatic checks (`KernelDescriptor::debug`) is supported (m15.dbg2a). Pass its
    /// bindings **without** the hidden debug buffer, as for every other path: the call leases a pooled buffer, binds it
    /// as the hidden last parameter, records the indirect pass and then one copy of the buffer, and the buffer travels
    /// with the returned [`EncodedJob`] exactly as an [`encode_batch`](Self::encode_batch) batch's does (the reports are
    /// read when the job of your submission is waited for; a job dropped without `wait` loses them; dropping the
    /// `EncodedJob` before [`submitted`](EncodedJob::submitted) retires the buffer). The report is
    /// of the whole dispatch: its element ids are the invocation ids the GPU ran, whatever count the arguments buffer
    /// held, and its dispatch index is 0. The cost is one copy at the call (one per debug dispatch, here one) and one mapping at the wait. In a wasm32
    /// build this call does not exist.
    ///
    /// # The count is not checked
    ///
    /// The host never sees the count, so GUST cannot bound it. With wgpu's default instance flags
    /// (`InstanceFlags::VALIDATION_INDIRECT_CALL`) wgpu silently zeroes a dispatch that exceeds the device's
    /// per-dimension workgroup limit on Vulkan (wgpu-core also needs `INDIRECT_EXECUTION` and `COMPUTE_SHADERS`
    /// downlevel support); without them the count is unvalidated, so the kernel that writes `args` must clamp. A limit
    /// lowered with `HeadlessDevice::with_limits` never applies to an indirect count. The kernel guards every access
    /// to its bindings with their own lengths, because the elements it should run on are not known to the host. An
    /// adapter without `INDIRECT_EXECUTION` is not checked for either (as in a staged graph); every native adapter
    /// GUST runs on has it. A count of zero records the pass and runs no workgroup.
    ///
    /// **The debug check (m15.indcheck, provisional, D344).** A kernel with a debug descriptor
    /// (`KernelDescriptor::debug`, so only under `GUST_DEBUG=1`) is checked: one extra compute pass of one thread, recorded
    /// in `encoder` directly before the kernel's own, reads the three count words and reports one `GUST-R0006` in the
    /// kernel's report (`DebugReport::launch_faults`) when any is above `limits().max_compute_workgroups_per_dimension` of
    /// this device, the emulated limit of `with_limits` included. The check only records: the launch runs as in release.
    /// A kernel with no debug descriptor is not checked, and the caller keeps the duty to bound the count. That is every
    /// kernel of a build without `GUST_DEBUG=1`, a kernel with `debug = "off"` and no `gpu_assert!` or `gpu_log!`, and a
    /// kernel in which the debug build found no check site at all. A `debug = "off"` kernel that keeps a `gpu_assert!` or
    /// a `gpu_log!` has a descriptor and is checked. The pass is made once per call, takes no timestamp, and adds one to
    /// [`batch_passes_recorded`](crate::batch_passes_recorded); the call still submits nothing.
    ///
    /// # Errors leave the encoder alone
    ///
    /// Every check and the preparation (pipeline, bind group) run before the pass is recorded, so an `Err` leaves
    /// `encoder` exactly as it was. Native only: the browser's indirect path is not measured yet.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn encode_dispatch_indirect<'device, A: GpuPod>(
        &'device self,
        encoder: &mut wgpu::CommandEncoder,
        dispatch: &BufferDispatch<'_>,
        args: &GpuBuffer<A>,
        args_offset: u64,
    ) -> Result<EncodedJob<'device>, Error> {
        // A `pixel` kernel has no indirect form: this wins over every binding error below.
        render::refuse_indirect(dispatch.kernel)?;
        let args = BufferBinding::new(args, Access::ReadOnly);
        self.check_indirect_args(&args, args_offset)?;
        if dispatch.kernel.debug.is_some() {
            return self.encode_debug_indirect(encoder, dispatch, &args, args_offset);
        }
        self.check_indirect_bindings_textured(dispatch, &args)?;
        // The count is irrelevant to the pipeline and the bind group: a nonzero placeholder, as in a staged graph.
        let placeholder = BufferDispatch::new(dispatch.kernel, 1, dispatch.bindings)
            .with_samplers(dispatch.samplers());
        let prepared = self.prepare_indirect(&placeholder, &BindGroupSlot::default())?;
        for one in &prepared {
            encode_indirect_pass(encoder, one, &args, args_offset, INDIRECT_PASS_LABEL, None);
        }
        Ok(self
            .encoded_job(!prepared.is_empty())
            .with_textures(texture_leases(std::slice::from_ref(dispatch))))
    }

    /// [`encode_dispatch_indirect`](Self::encode_dispatch_indirect) for a kernel built with `GUST_DEBUG=1`: the debug
    /// buffer is leased and bound as the hidden last parameter (independent length, as the others are), the indirect
    /// pass is recorded, then the copy of the buffer, and the buffer travels with the returned job like an
    /// `encode_batch`'s. Every check of the plain form runs on the extended bindings before anything is recorded, so an
    /// `Err` leaves the encoder as it was and gives the lease back.
    #[cfg(not(target_arch = "wasm32"))]
    fn encode_debug_indirect<'device>(
        &'device self,
        encoder: &mut wgpu::CommandEncoder,
        dispatch: &BufferDispatch<'_>,
        args: &BufferBinding<'_>,
        args_offset: u64,
    ) -> Result<EncodedJob<'device>, Error> {
        let set = self.lease_debug_set(std::slice::from_ref(dispatch), false)?;
        // The check of the count (m15.indcheck) is prepared with the rest, before anything is recorded: once per launch,
        // and only when the launch records a user pass.
        let (prepared, check) = {
            let extended = set.extended_bindings(std::slice::from_ref(dispatch));
            let bindings = extended[0].as_deref().expect("a debug kernel has a lease");
            let full = BufferDispatch::new(dispatch.kernel, 1, bindings)
                .with_samplers(dispatch.samplers());
            self.check_indirect_bindings_textured(&full, args)?;
            let prepared = self.prepare_indirect(&full, &BindGroupSlot::default())?;
            let report = bindings
                .last()
                .expect("the debug buffer is the last binding");
            let check = (!prepared.is_empty())
                .then(|| self.prepare_indirect_check(args, args_offset, report));
            (prepared, check)
        };
        let mut pending = self.debug_frame(Arc::new(set));
        if let Some(check) = &check {
            self.record_indirect_check(encoder, check);
        }
        for one in &prepared {
            encode_indirect_pass(encoder, one, args, args_offset, INDIRECT_PASS_LABEL, None);
        }
        // The caller submits this encoder (`EncodedJob`), so the copy recorded after the pass runs with it.
        pending.record_copies(encoder);
        Ok(self
            .encoded_job(!prepared.is_empty())
            .with_debug(pending)
            .with_textures(texture_leases(std::slice::from_ref(dispatch))))
    }

    /// The arguments buffer's own checks of `encode_dispatch_indirect`: this device's, the `INDIRECT` usage and a
    /// `u32` or three-`u32` element, and the 12 bytes at `offset` inside the logical length on a 4-byte boundary.
    #[cfg(not(target_arch = "wasm32"))]
    fn check_indirect_args(&self, args: &BufferBinding<'_>, offset: u64) -> Result<(), Error> {
        if args.device_id != self.id {
            return Err(Error::ForeignPersistentBuffer);
        }
        let words = matches!(args.layout.kind, TypeLayoutKind::Scalar(ScalarKind::U32));
        let usable = args.buffer().usage().contains(wgpu::BufferUsages::INDIRECT)
            && (words || is_indirect_args_layout(args.layout));
        if !usable || args.len == 0 {
            return Err(Error::IndirectArgsLayout(args.layout.name));
        }
        let available = args.byte_len();
        if !offset.is_multiple_of(4) || !offset.checked_add(12).is_some_and(|end| end <= available)
        {
            return Err(Error::IndirectArgsRange { offset, available });
        }
        Ok(())
    }

    /// The one place a batch's passes are recorded: `encode_batch`, `submit_batch` and the read-back forms all end
    /// here.
    pub(crate) fn record_prepared(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        prepared: &[PreparedDispatch],
    ) -> Result<(), Error> {
        self.record_prepared_stamped(encoder, prepared, None)
    }

    /// [`record_prepared`](Self::record_prepared) with timestamp writes: the first pass writes slot `begin` of the
    /// query set and the last pass slot `end` (the same pass, when the batch is one), where given (a frame's timing
    /// hook, which times the passes that exist and
    /// never changes them). `None` writes none.
    pub(crate) fn record_prepared_stamped(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        prepared: &[PreparedDispatch],
        stamps: Option<(&wgpu::QuerySet, Option<u32>, Option<u32>)>,
    ) -> Result<(), Error> {
        let timestamps = stamps.and_then(|(query_set, begin, end)| {
            (begin.is_some() || end.is_some()).then_some(PassTimestamps {
                query_set,
                begin,
                end,
            })
        });
        crate::encode_batch_passes(
            &self.device,
            encoder,
            BATCH_PASS_LABEL,
            prepared,
            timestamps,
        )
    }

    /// An [`EncodedJob`] of this device; `recorded` says whether any pass went into the encoder.
    pub(crate) const fn encoded_job(&self, recorded: bool) -> EncodedJob<'_> {
        EncodedJob {
            device: self,
            recorded,
            debug: None,
            textures: Vec::new(),
        }
    }
}

/// A batch recorded into a caller's encoder by [`HeadlessDevice::encode_batch`] (or one indirect dispatch recorded by
/// `HeadlessDevice::encode_dispatch_indirect`, native only), waiting for the caller's submission. Call [`submitted`](Self::submitted) with that submission's index to get the job.
///
/// Dropping it, or the encoder, without a submission runs nothing and makes no job. **Keep the `EncodedJob` until your
/// `queue.submit` and call `submitted`:** the debug buffers of a batch with `GUST_DEBUG=1` kernels travel with it, and
/// dropping it earlier retires them (they leave the pool, `PoolStats::retired`) because your encoder still binds them.
/// It also holds the pool lease of every pooled texture the batch binds, and [`submitted`](Self::submitted) hands those
/// to the job it returns, so a texture is not handed out again while the job lives; dropping the `EncodedJob` before
/// `submitted` ends that hold at once.
#[must_use = "call `submitted` with the index of the submission that carries the encoder"]
pub struct EncodedJob<'device> {
    device: &'device HeadlessDevice,
    /// Whether any pass was recorded: an empty batch recorded none, and its job is complete at once.
    recorded: bool,
    /// The debug buffers of the batch's `GUST_DEBUG=1` dispatches, read when the job is waited for.
    debug: Option<PendingDebug<'device>>,
    /// The pool leases of the pooled textures the batch binds, handed to the job by `submitted`.
    textures: Vec<Arc<TextureLease>>,
}

impl<'device> EncodedJob<'device> {
    /// This job, holding the leases of the pooled textures its batch binds.
    pub(crate) fn with_textures(mut self, textures: Vec<Arc<TextureLease>>) -> Self {
        self.textures = textures;
        self
    }

    /// This job, carrying the debug buffers of its batch.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn with_debug(mut self, pending: PendingDebug<'device>) -> Self {
        self.debug = Some(pending);
        self
    }

    /// The job of this batch, after `index` of the `queue.submit` that carried the encoder it was recorded into.
    ///
    /// Like [`HeadlessDevice::submit_batch`]'s, the job waits for exactly that submission on native
    /// ([`WgpuJob::wait`], [`WgpuJob::status`]); on `wasm32` it registers `on_submitted_work_done` now, after the
    /// submission, and reports `Complete` once the callback has run (see [`WgpuJob`]). The index is not checked: pass
    /// the one `queue.submit` returned for the command buffer that holds the batch, and call this after it, not
    /// before. A batch that recorded nothing (an empty request) has a job that is complete at once, whatever the index.
    #[must_use = "GPU work is asynchronous; poll, await a readback or wait on the returned job when completion matters"]
    pub fn submitted(self, index: &wgpu::SubmissionIndex) -> WgpuJob<'device> {
        if !self.recorded {
            return self.nothing_submitted();
        }
        #[cfg(target_arch = "wasm32")]
        let done = self.completion_flag();
        WgpuJob {
            device: &self.device.device,
            submission: Some(index.clone()),
            debug: Mutex::new(self.debug.map(PendingDebug::handed_over)),
            textures: self.textures,
            lost: &self.device.lost,
            #[cfg(target_arch = "wasm32")]
            done,
        }
    }

    /// The job of a batch that recorded nothing: no submission, complete at once.
    pub(crate) fn nothing_submitted(self) -> WgpuJob<'device> {
        WgpuJob {
            device: &self.device.device,
            submission: None,
            debug: Mutex::new(self.debug.map(PendingDebug::handed_over)),
            // Nothing was recorded, so nothing runs: the textures are free at once.
            textures: Vec::new(),
            lost: &self.device.lost,
            #[cfg(target_arch = "wasm32")]
            done: Arc::new(std::sync::atomic::AtomicBool::new(true)),
        }
    }

    /// The browser cannot poll, so the job learns of completion from the queue (`WgpuJob::status`).
    #[cfg(target_arch = "wasm32")]
    fn completion_flag(&self) -> Arc<std::sync::atomic::AtomicBool> {
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = Arc::clone(&done);
        self.device
            .queue
            .on_submitted_work_done(move || flag.store(true, Ordering::Release));
        done
    }
}

impl std::fmt::Debug for EncodedJob<'_> {
    /// Whether any pass was recorded; never the raw wgpu handles.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EncodedJob")
            .field("recorded", &self.recorded)
            .finish_non_exhaustive()
    }
}
