use std::error;

use gust::{
    Access, BindingKind, ParameterKind, ResourceLayout, Shape, capability::Capability,
    target::Target,
};

use crate::GpuBufferAccess;

mod display;

/// Label `Error::AliasedBinding` carries as `second` when the buffer is the arguments buffer of an
/// indirect dispatch in a staged graph. It stands where a parameter name would.
pub(crate) const INDIRECT_ARGUMENTS: &str = "<indirect dispatch arguments>";

/// Every way a `gust-compute-wgpu` call can refuse or fail: opening a device, validating a kernel and its bindings, building
/// a graph, and reading results back. A launch or a graph is validated before it is encoded, so a validation error
/// means none of its work was submitted.
///
/// The enum is `#[non_exhaustive]`: a later release can add a variant without a breaking change, so a `match` in
/// another crate needs a wildcard arm.
///
/// A rejected call names what is wrong. Writing three values into a two-element buffer is
/// [`Error::PersistentBufferLength`], found before any GPU work:
///
/// ```
/// use gust_wgpu::{Error, GpuBufferAccess, HeadlessDevice};
///
/// let device = HeadlessDevice::new()?;
/// let buffer = device.create_typed_buffer("pair", &[1u32, 2], GpuBufferAccess::ReadWrite);
/// let error = device.write_typed_buffer(&buffer, &[1u32, 2, 3]).unwrap_err();
/// match &error {
///     Error::PersistentBufferLength { expected, actual } => assert_eq!((*expected, *actual), (2, 3)),
///     // The enum is `#[non_exhaustive]`: a match outside this crate needs a wildcard arm.
///     other => panic!("unexpected error: {other}"),
/// }
/// assert_eq!(error.to_string(), "persistent buffer expects 2 elements, got 3");
/// # Ok::<(), Error>(())
/// ```
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// No adapter could be used. The text is the reason: wgpu's error, no adapter that matches the requested
    /// `AdapterChoice` among those the backends offer, or the default device not being open yet. Opening a device
    /// retries this variant, and only this one.
    NoAdapter(String),
    /// An adapter was found but wgpu would not open a device on it with the requested features and limits. The text
    /// is wgpu's error.
    RequestDevice(String),
    /// The kernel descriptor carries no generated Slang source, so there is nothing to compile or to validate. The
    /// text is the kernel's qualified name.
    MissingSlangSource(String),
    /// A kernel's Slang could not be compiled, reflected or verified; the inner error says how. Three paths return it:
    /// the run-time compile and reflect (`slang-runtime`; a `slangc` failure arrives as
    /// `reflect::Error::Compiler`), the cross-check of the reflection against the descriptor (D17), and the
    /// verification of a precompiled artifact.
    Reflection(gust::reflect::Error),
    /// The kernel has no precompiled WGSL artifact and this build cannot compile one at run time: the
    /// `slang-runtime` feature of `gust-compute-wgpu` is off (D44), and with it the only compiler this crate could start.
    /// `profile` is the build profile of `gust` (D44). Remedy: run `cargo gust build` in the kernel's crate and
    /// rebuild, so that the artifact is embedded; or, in a `dev` build, enable the `slang-runtime` feature.
    NoArtifact {
        /// The kernel's qualified name.
        kernel: String,
        /// The build profile of `gust`.
        profile: &'static str,
    },
    /// A kernel's workgroup size has a zero axis; every axis of `workgroup_size` must be at least 1. (The size may
    /// have y and z above 1; whether the device allows it is a [`Error::DeviceLimit`].)
    UnsupportedWorkgroupSize([u32; 3]),
    /// The kernel's execution shape cannot be used the way this call asks (plan §4.3 spells it `UnsupportedShape`).
    /// `grid` runs as compute passes and `pixel` as full-screen fragment passes (slice mx.p1b); a `pixel` kernel is
    /// refused, by `reason`, for an extent call (a pixel call is one-dimensional), an indirect dispatch (the element
    /// count must be known on the host), the v1 `dispatch_f32`/`dispatch_u32` family (deprecated), the generated host snippet, and
    /// on an adapter whose fragment stage cannot write storage buffers. Reported before any pipeline or wgpu object is
    /// created.
    ShapeUnsupported {
        /// The kernel's qualified name.
        kernel: String,
        /// The kernel's shape.
        shape: Shape,
        /// Why the kernel's shape cannot run here.
        reason: &'static str,
    },
    /// An output of a `pixel` kernel (a read-write storage parameter) was bound with an independent length. A `pixel`
    /// output holds exactly the call's element count (`LengthRule::Shared`). Remedy: drop `Independent`.
    ShapeIndependentOutput {
        /// The kernel's qualified name.
        kernel: String,
        /// The output parameter that was bound with an independent length.
        parameter: String,
    },
    /// A parameter has a resource kind this call cannot bind, for example a `Value` parameter, or a texture or sampler
    /// in a staged graph, which tracks hazards by buffer only.
    UnsupportedParameter {
        /// The parameter's name.
        name: String,
        /// The kind that this call cannot bind.
        kind: ParameterKind,
    },
    /// The kernel's own parameter declares no resource layout, or one that does not fit its kind (`StorageV1` or
    /// `StorageV2` for a storage buffer, `Std140V1` for a uniform, `TextureV1` for a texture or sampler, D91).
    /// Reported when the kernel is validated, and when a texture layout is built for a parameter that has no sample
    /// type on this device or no storage format.
    InvalidResourceLayout {
        /// The parameter's name.
        parameter: String,
        /// The layout the parameter declares, or `None` when it declares none.
        actual: Option<Box<ResourceLayout>>,
    },
    /// A resource of one kind was bound to a parameter of the other: a storage buffer to a uniform parameter, or a
    /// uniform to a storage one. The typed `call` rules this out at compile time; a hand-built `Call` is caught here.
    /// A direct `capture_texture` call with a buffer binding is this error too (`expected` is the texture kind, and
    /// `parameter` names the call, `"capture_texture"`, since no kernel parameter is involved).
    BindingKind {
        /// The parameter's name.
        parameter: String,
        /// The kind of resource the parameter takes.
        expected: BindingKind,
        /// The kind of the resource that was bound.
        actual: BindingKind,
    },
    /// `HeadlessDevice::create_uniform` refused the element type: it is not a padding-free `Std140V1` type. `reason`
    /// names what is wrong and the fix.
    InvalidUniformType {
        /// The name of the rejected element type.
        type_name: &'static str,
        /// What is wrong with the type, and the fix.
        reason: &'static str,
    },
    /// The resource bound to a parameter has another layout than the parameter declares (`expected`); `actual` is the
    /// layout of what was bound (always `Some` today).
    UnsupportedResourceLayout {
        /// The parameter's name.
        parameter: String,
        /// The layout the parameter declares.
        expected: Box<ResourceLayout>,
        /// The layout of the resource that was bound.
        actual: Option<Box<ResourceLayout>>,
    },
    /// A kernel parameter sits in a bind group other than 0, the only one this backend supports. The number is the
    /// group.
    UnsupportedBindGroup(u32),
    /// The call binds another number of resources (or of samplers) than the kernel declares.
    BindingCount {
        /// The number of resources (or samplers) the kernel declares.
        expected: usize,
        /// The number the call binds.
        actual: usize,
    },
    /// A parameter was bound with another access than it declares, or a kernel declares a uniform parameter that is
    /// not read-only (`expected` is then read-only and no binding is involved).
    BindingAccess {
        /// The parameter's name.
        parameter: String,
        /// The access the parameter declares.
        expected: Access,
        /// The access it was bound with.
        actual: Access,
    },
    /// A buffer holds another number of elements than the parameter expects (its length rule is shared, not
    /// independent).
    BufferLength {
        /// The parameter's name.
        parameter: String,
        /// The element count the parameter expects.
        expected: usize,
        /// The element count of the buffer that was bound.
        actual: usize,
    },
    /// A resource (buffer, uniform, pool, texture or sampler) is used with a device other than the one that created
    /// it.
    ForeignPersistentBuffer,
    /// One buffer is bound to two parameters of one dispatch and at least one of them is
    /// read-write. Reported before any wgpu object is created or anything is written. Binding the
    /// same buffer twice is accepted only when both bindings are read-only. `first` precedes
    /// `second` in declaration order. Remedy: bind the buffer once, or use separate buffers.
    ///
    /// In a staged graph, an indirect dispatch node whose arguments buffer is also bound read-write
    /// reports that parameter as `first` and the label `<indirect dispatch arguments>` as `second`
    /// (wgpu does not allow the GPU to read a buffer as indirect arguments while the same dispatch
    /// writes it). Binding the arguments buffer read-only is accepted.
    AliasedBinding {
        /// The kernel's qualified name.
        kernel: String,
        /// The first of the two parameters, in declaration order.
        first: String,
        /// The second of the two parameters, or the indirect-arguments label in a staged graph.
        second: String,
    },
    /// A persistent buffer is bound with an access its own access (`buffer`) does not allow, for example a buffer
    /// created read-only bound as read-write.
    PersistentBufferAccess {
        /// The parameter's name.
        parameter: String,
        /// The access the buffer was created with.
        buffer: GpuBufferAccess,
        /// The access the parameter asks for.
        binding: Access,
    },
    /// A host slice written to a persistent buffer, or a graph upload to one, does not match the buffer's element
    /// count.
    PersistentBufferLength {
        /// The buffer's element count.
        expected: usize,
        /// The element count of the host slice or graph upload.
        actual: usize,
    },
    /// A readback was asked of a persistent buffer that was not created with read-write access.
    PersistentBufferNotReadable,
    /// A parameter was bound with an independent length but the buffer is empty while the call's extent is not; the GPU
    /// would see a one-element placeholder.
    IndependentLengthEmpty {
        /// The parameter's name.
        parameter: String,
    },
    /// `GpuBuffer::view_as` (or `GpuVec::view_as`) refused: `rule` says whether the buffer's bytes are not a whole number
    /// of the view's elements (a tail would be left over; nothing is rounded down) or an element type's layout stride
    /// differs from its Rust size.
    BufferViewSize {
        /// The bytes of the source buffer's live elements.
        buffer_bytes: u64,
        /// The element type the rule failed for: the view's for a tail, the offending type's for a stride.
        element: &'static str,
        /// That element type's layout stride in bytes.
        stride: u32,
        /// The rule that failed.
        rule: crate::BufferViewRule,
    },
    /// A graph node depends on a node that is not an earlier node of the same graph.
    GraphDependencyOrder {
        /// The index of the node.
        node: usize,
        /// The index of the node it depends on, which is not an earlier one.
        dependency: usize,
    },
    /// A graph node touches a buffer that an earlier node (`producer`, the earliest such node) also touches, with at
    /// least one of the two accesses read-write, without depending on it directly or through other nodes. Two reads
    /// never conflict.
    GraphMissingDependency {
        /// The index of the node.
        node: usize,
        /// The index of the earlier node that touches the same buffer.
        producer: usize,
    },
    /// A graph readback was asked for a node that is not a readback node of that execution.
    GraphUnknownReadback(usize),
    /// A graph readback holds one element type and another was requested. Both are element type names.
    GraphReadbackType {
        /// The name of the element type the readback holds.
        expected: &'static str,
        /// The name of the element type that was requested.
        actual: &'static str,
    },
    /// An indirect-arguments buffer is not a non-empty struct of exactly three `u32` fields. `create_indirect_buffer`
    /// returns it for another element type, and a graph returns it for an indirect dispatch whose arguments buffer was
    /// not made by `create_indirect_buffer` or is empty. `HeadlessDevice::encode_dispatch_indirect` also accepts a
    /// `u32` vector created with `RenderUse::INDIRECT`, and returns this error for a buffer without the `INDIRECT`
    /// usage, of another element type, or empty. The text is the name of the type that was given.
    IndirectArgsLayout(&'static str),
    /// The three words of an indirect dispatch's arguments do not lie inside the buffer, or start off a 4-byte boundary
    /// (`HeadlessDevice::encode_dispatch_indirect`). `offset` is the byte offset that was given; `available` is the
    /// logical length of the buffer in bytes (never the pooled size class).
    IndirectArgsRange {
        /// The byte offset of the arguments that was given.
        offset: u64,
        /// The bytes of the buffer's logical length.
        available: u64,
    },
    /// A parameter of an indirect dispatch is not bound with an independent length.
    IndirectBindingLength {
        /// The parameter's name.
        parameter: String,
    },
    /// A pool was asked to truncate to more elements (`requested`) than its logical length (`len`).
    PoolTruncateGrows {
        /// The pool's logical length.
        len: usize,
        /// The length that was asked for.
        requested: usize,
    },
    /// A launch needs more than a limit of the device (or of the limits installed with
    /// `HeadlessDevice::with_limits`) allows. A single dispatch reports it before any
    /// pipeline is compiled, looked up in the cache or encoded. A multi-node graph
    /// validates every node, in order, before anything is compiled, cached or encoded
    /// (the limit pass is part of `validate`), so the error belongs to the first node
    /// that fails and no node, earlier ones included, has compiled anything, created
    /// an encoder or submitted work. An indirect dispatch is never
    /// checked against `max_compute_workgroups_per_dimension`, because the host does
    /// not see its workgroup count; every other limit GUST checks applies to it.
    ///
    /// A `grid` launch past `max_compute_workgroups_per_dimension` is not refused when the host can cut it (slice
    /// m11.g4b): the kernel has a split variant, this build can compile it, the variant fits the device's other limits,
    /// and the launch is no indirect dispatch, graph node or deprecated one-shot call. It runs as pieces, every
    /// invocation once with the ids of an unsplit launch. What is still this error: the invocation cap
    /// (`global_invocation_id`, 2^32), more than `MAX_SPLIT_DISPATCHES` pieces (`split dispatches`), and any launch that
    /// cannot be cut, with the unchanged text of the workgroup limit.
    ///
    /// A `GUST_DEBUG=1` batch, graph or frame whose debug reports would be read through one buffer larger than
    /// `max_buffer_size` (about 131 KB per `gpu_log!` dispatch, so a few thousand of them) is this error too, with `kernel`
    /// of the form `GUST debug readback of N debug dispatches`: returned before any debug buffer is leased or copied, with
    /// the remedy (split the batch) in its text (m15.dbgbig, provisional).
    ///
    /// `kernel` is the qualified name of the kernel; for a limit met outside a launch it names the operation
    /// (`create_texture_2d 5x1`, a buffer label).
    DeviceLimit {
        /// The kernel's qualified name, or the operation that met the limit.
        kernel: String,
        /// The name of the limit, as wgpu spells it.
        limit: &'static str,
        /// The value the launch needs.
        requested: u64,
        /// The value the device allows.
        maximum: u64,
    },
    /// `HeadlessDevice::with_limits` may only lower limits; `limit` was raised above the
    /// value the device was opened with.
    LimitRaised {
        /// The name of the limit, as wgpu spells it.
        limit: &'static str,
        /// The value that was asked for.
        requested: u64,
        /// The value the device was opened with.
        device: u64,
    },
    /// Waiting for the device failed: the poll returned an error, the device was lost, or the wait did not finish. Also
    /// returned when an allocation's error scope caught a wgpu error other than out-of-memory, or did not resolve. The
    /// text is the reason. A device that was lost reads as [`Error::DeviceLost`] instead where GUST knows of the loss
    /// ([`HeadlessDevice::lost`](crate::HeadlessDevice::lost)); on an adopted device whose loss nobody forwarded
    /// ([`HeadlessDevice::note_device_lost`](crate::HeadlessDevice::note_device_lost)), and for a loss that no device
    /// poll has seen yet, it is still this variant.
    Poll(String),
    /// The GPU device was lost: `reason` is `Destroyed` when its `destroy` ran and `Unknown` for anything else, driver
    /// errors included; `message` is wgpu's text (on native empty for `Destroyed`; the browser passes its own).
    /// Nothing the device does works any more. Once GUST has recorded the loss, these calls return this error before
    /// any wgpu call: `dispatch` and `dispatch_batch`, `submit_batch`, `encode_batch` (and the prepared, read-back,
    /// indirect and staged-graph forms that prepare a launch: `prepare_batch`, `encode_prepared`, `submit_prepared`,
    /// `encode_dispatch_indirect`, `execute_graph`), `read_typed_buffer` and its async form, `try_create_typed_buffer`,
    /// `create_zeroed_buffer`, `create_uniform`, `create_indirect_buffer`, the allocations of a pool miss and of a
    /// texture readback's staging buffer, `write_typed_buffer` and `write_uniform`.
    /// `create_typed_buffer`, whose signature has no error, panics with this error's text instead of wgpu's.
    ///
    /// A wait or poll that fails polls the device once and returns this variant when the loss is then recorded. That
    /// covers `WgpuJob::wait`, `wait_timeout` and `status`, the waits of `dispatch_batch_timed`,
    /// `write_typed_buffer_timed`, `execute_graph`, the timestamp reads and the one-shot `dispatch_*` functions,
    /// `pool_reclaim`, `Frame::wait` and `PendingRead::wait` (both go through the same submission wait), and the poll
    /// of a typed readback (`read_typed_buffer`, its async form, capture). A typed readback whose map fails after the
    /// poll that ran the callback is also this variant when the loss is recorded by then. The waits of a `GpuVec` or
    /// other pooled readback, of a texture readback and of `inspect` are not converted: they keep `Poll` or `Map`
    /// (their allocations are guarded, see the list above). A job that completed before the loss still reads
    /// `Complete`.
    ///
    /// GUST knows of the loss of a device it opened (it installs the device-lost callback at open). On a native
    /// adopted device it installs none (wgpu-core keeps one callback per device and a new one replaces the old), so
    /// the caller forwards its own with [`HeadlessDevice::note_device_lost`](crate::HeadlessDevice::note_device_lost);
    /// without that, the failures stay [`Error::Poll`] and the panics stay wgpu's. On `wasm32` the browser backend
    /// appends callbacks, so `adopt` installs GUST's own there; that path is unverified at run time until a
    /// `check-web` run, which is owed.
    ///
    /// Residual gap: wgpu-core runs the `Destroyed` callback from a device poll, and only once the queue is empty, not
    /// inside `destroy`, so a loss that no poll has seen since it happened still reads as [`Error::Poll`] (or a wgpu
    /// panic from a call GUST does not guard). Observed on an RTX 5090: in that state `read_typed_buffer` (and a timed
    /// launch, which maps a timestamp staging buffer) panics inside wgpu, because the staging buffer is already
    /// invalid when `map_async` runs, before GUST's poll or map handling; poll the device once (or forward the loss) to
    /// close the gap. A readback of a kind that is not converted can fail as [`Error::Map`]. A concurrent poll on
    /// another thread that took the callback but has not run it yet can leave a failed wait as `Poll`. Added in m14.devlost (provisional, D344).
    DeviceLost {
        /// Why the device was lost.
        reason: wgpu::DeviceLostReason,
        /// wgpu's message; on native empty when `reason` is `Destroyed`.
        message: String,
    },
    /// A readback failed: the buffer could not be mapped (including a mapping that did not complete within the bounded
    /// wait), or the mapped bytes cannot be decoded as the requested element type. The text is the reason.
    Map(String),
    /// [`HeadlessDevice::save_pipeline_cache`](crate::HeadlessDevice::save_pipeline_cache) could not write the on-disk
    /// pipeline cache (D415, provisional; D414 reported it as [`Error::Map`]). `path` is the file it meant to write and
    /// `reason` the file system's text. The old file, if any, is kept and the temp file removed.
    PipelineCacheSave {
        /// The cache file the save was writing.
        path: std::path::PathBuf,
        /// The file system failure, as text.
        reason: String,
    },
    /// A blocking wait was asked for on `wasm32`, where the browser cannot block: `WgpuJob::wait` and
    /// `WgpuJob::wait_timeout` always return this there, and so do the calls built on them (the generated `dispatch`
    /// and `dispatch_extent` of a kernel, `gust::Run::dispatch_call`, `gust::Device::dispatch`). The text is the
    /// `WgpuJob` method that refused (`wait` or `wait_timeout`). Any work the job submitted has been submitted and will
    /// run; only the wait is refused. To synchronise, await a readback with `HeadlessDevice::read_typed_buffer_async`
    /// (it resolves when the work and the copy are done), or read `WgpuJob::status` without waiting. Never returned on
    /// native targets.
    WouldBlock(&'static str),
    /// A buffer or texture allocation failed inside an out-of-memory error scope: the request was within the
    /// device's limits (`max_buffer_size` for a buffer, `max_texture_dimension_2d` for a texture), but the adapter had
    /// no memory for it. `label` names the buffer or texture (a `pixel` call's attachment is
    /// `GUST pixel attachment`) and `bytes` is the size asked for. Where a device cannot report this through its
    /// scope and is lost instead, S7.6 outcome B maps it to [`Error::Poll`].
    OutOfMemory {
        /// The label of the buffer or texture.
        label: String,
        /// The size that was asked for, in bytes.
        bytes: u64,
    },
    /// Two resident buffers of one operation belong to different devices (compared by `HeadlessDevice::id`).
    MixedDevices {
        /// The id of the device the operation runs on.
        first: u64,
        /// The id of the device the other buffer belongs to.
        second: u64,
    },
    /// A dispatch extent is unusable: a product overflowed, so no launch can be described (the extent's `x * y * z`, or
    /// the kernel's workgroup size multiplied out), or the dispatch is of a kind that supports one-dimensional extents
    /// only (a staged graph node with a y or z extent above 1). `reason` names the failing step.
    Extent {
        /// The extent as `[x, y, z]`, or the kernel's workgroup size when that overflowed (`reason` says which).
        extent: [u64; 3],
        /// The step that failed.
        reason: &'static str,
    },
    /// `set_default_options` was called after the default device had been opened successfully: the options can no
    /// longer change what it was opened with. (After a failed open they can still be set, and the next call retries.)
    DefaultDeviceOpened,
    /// A texture is bound (or created) for a use it does not have: a sampled parameter needs `TextureUse::SAMPLED`,
    /// a storage one `TextureUse::STORAGE`. `required` is what the parameter needs and `actual` what the texture
    /// offers (for `create_texture_2d`: what the caller asked for, and what the format allows on the device).
    TextureUse {
        /// The parameter's name, or the operation that met the use.
        parameter: String,
        /// The use the parameter needs.
        required: gust::TextureUse,
        /// The uses the texture offers.
        actual: gust::TextureUse,
    },
    /// A texture of the wrong format is bound: a storage parameter needs its exact format, a sampled one a format of
    /// its sample class. `expected` says which. It is also the refusal of a storage parameter whose format the device
    /// cannot bind as storage (`R16Float`, `Rg16Float` and `R16Uint` have no storage use in GUST), raised when the
    /// kernel is compiled or precompiled, before any texture is bound; `actual` is then the parameter's format.
    TextureFormat {
        /// The parameter's name, or the operation that met the format.
        parameter: String,
        /// What the parameter needs, in words.
        expected: String,
        /// The format of the texture.
        actual: gust::texture::Format,
    },
    /// A sampler that filters linearly (or with a linear mip filter) is bound in a launch that binds a 32-bit float
    /// texture, on a device without the `float32-filterable` feature, which a linear filter of a 32-bit float texture
    /// needs. `feature` names what is missing. A launch whose sampled float textures are all 16-bit (`R16Float`,
    /// `Rg16Float`, `Rgba16Float`) filters on every device and is not refused. The layout is one variant for the whole
    /// kernel, so a 32-bit texture bound to any sampled parameter keeps the refusal for every linear sampler of the
    /// launch. Remedy: open the device with `FeaturesPolicy::Adapter` on an adapter that offers it, bind a
    /// `Filter::Nearest` sampler, or bind 16-bit float textures.
    TextureFilter {
        /// The parameter's name.
        parameter: String,
        /// The filter of the sampler.
        filter: gust::texture::Filter,
        /// The device feature that is missing.
        feature: &'static str,
    },
    /// A texture's size is unusable: a zero side, or a host slice that does not hold `width * height` texels.
    TextureSize {
        /// The width in texels.
        width: u32,
        /// The height in texels.
        height: u32,
        /// What is wrong with the size.
        reason: String,
    },
    /// A mip level or array layer of a texture is out of range, or a texture with more than one level or layer was
    /// used whole where only one level and layer make sense (bound to a kernel, written or read back as a whole, filled
    /// from one slice of texels). Use `level(k)`, `layer(i)` or `sub(level, layer)` and bind or transfer that
    /// (provisional, D344).
    TextureSubresource {
        /// The parameter's name, or the operation that met the sub-resource.
        operation: String,
        /// What is wrong, and the fix.
        reason: String,
    },
    /// `HeadlessDevice::adopt_texture_2d` refused a texture the caller created (provisional, D344). `check` names the
    /// check that failed (`format`, `dimension`, `samples`, `mip levels`, `layers`, `size` or `usages`) and `reason`
    /// says what the texture has. Nothing was bound and the texture was dropped by the call.
    TextureAdoption {
        /// The failed check.
        check: &'static str,
        /// What is wrong, in words.
        reason: String,
    },
    /// A host write or readback of a texture that lacks the copy usage it needs: `write_texture` and
    /// `write_subtexture` need `COPY_DST`; `read_texture`, `read_texture_async`, `read_subtexture` and
    /// `read_subtexture_async` need `COPY_SRC`, and so does the generated `capture` of a kernel with a texture
    /// parameter (it copies every bound texture, written or only read). A texture GUST created has both; a texture
    /// adopted with `HeadlessDevice::adopt_texture_2d` has what its creator gave it (provisional, D344). Nothing was
    /// submitted.
    TextureCopyUsage {
        /// The call that needs the usage (`read_texture` for both whole-texture readbacks, `read_subtexture` for both
        /// sub-resource readbacks, `capture` for a capture).
        operation: &'static str,
        /// The wgpu usage the texture lacks.
        missing: &'static str,
    },
    /// `create_sampler` was given a filter or an address mode this backend has no mapping for (both enums are
    /// `#[non_exhaustive]`, so a newer `gust` can name one).
    SamplerOptions {
        /// The filter that was given.
        filter: gust::texture::Filter,
        /// The address mode that was given.
        address: gust::texture::Address,
    },
    /// A device capability is missing (M8, D23, D142). With `kernel: None` it is a refusal at open: the device options
    /// request `capability` (`DeviceOptions::with_capabilities`) and the adapter does not offer it, so no device exists.
    /// In a browser (wasm32) any non-empty request is refused, whatever the adapter offers: the wgpu this crate pins
    /// cannot request the capability there, and the text of the error still says the adapter does not offer it. With
    /// `kernel: Some(..)` it is a refusal at launch: the kernel's `requires` names `capability`
    /// and this device was not opened with it. `adapter` is the adapter's name.
    MissingCapability {
        /// The capability that is missing.
        capability: Capability,
        /// The name of the adapter the device is, or would have been, opened on.
        adapter: String,
        /// The kernel that requires the capability, or `None` when the refusal is the device's own.
        kernel: Option<String>,
    },
    /// A kernel built for another target (`KernelDescriptor::target` is not `Target::Gpu`, today `Target::Cpu`) reached a
    /// GPU device. The typed entry points refuse this at compile time (the `GpuKernel` bound); this is the run-time
    /// refusal for a kernel passed by its descriptor, and nothing is submitted.
    KernelTarget {
        /// The kernel's qualified name.
        kernel: String,
        /// The target the descriptor is built for.
        target: Target,
    },
    /// A kernel that requires subgroups has a workgroup whose invocation count is not a multiple of the largest subgroup
    /// size wgpu reports for the adapter, so some subgroup would run partly empty. Only full subgroups are supported
    /// (D140).
    SubgroupSize {
        /// The kernel's qualified name.
        kernel: String,
        /// The invocations in one workgroup (the product of the workgroup size).
        invocations: u64,
        /// The largest subgroup size wgpu reports for the adapter (`AdapterInfo::subgroup_max_size`).
        subgroup_max: u32,
    },
    /// `HeadlessDevice::adopt` was given a device that lacks features a capability needs: the caller opened it without
    /// the features of [`DeviceOptions::device_request`](crate::DeviceOptions::device_request), or in a browser, where
    /// no capability can be requested. `features` are the missing ones and `needed_by` names the capability.
    /// `adapter` is the name of the adapter given to `adopt`.
    MissingFeatures {
        /// The name of the adapter the device is on.
        adapter: String,
        /// The features the device lacks.
        features: wgpu::Features,
        /// What needs them, in words.
        needed_by: String,
    },
    /// `HeadlessDevice::adopt` was given an adapter that is not the one the device was opened on. Both names are the
    /// adapters' own (`wgpu::AdapterInfo::name`); the comparison covers the whole `AdapterInfo`.
    AdapterMismatch {
        /// The name of the adapter given to `adopt`.
        adapter: String,
        /// The name of the adapter the device reports.
        device_adapter: String,
    },
    /// `set_default_device` was given a device that was not opened or adopted with a capability this build was
    /// compiled for ([`gust::capability::enabled`]), so the kernels that `require` it could not run on the default
    /// device. `adapter` is the name of the device's adapter.
    DefaultDeviceCapability {
        /// The capability the device lacks.
        capability: Capability,
        /// The name of the device's adapter.
        adapter: String,
    },
    /// A kernel built with `GUST_DEBUG=1` (it has a hidden debug buffer) was launched through a path that does not
    /// bind that buffer: a debug kernel runs through `submit_batch` (and `dispatch_batch` and the typed calls built on
    /// it) and `encode_batch`, in a batch of any length, through a prepared batch (`prepare_batch`,
    /// `encode_prepared`, `submit_prepared`, `PairedBatch`; slices m14.g3a1, m14.assertbatch and m14.prepdbg),
    /// through `encode_batch_read`, `submit_batch_read`, `encode_dispatch_indirect` and the timed batch (slice
    /// m15.dbg2a), through staged graphs, `execute_graph` and `execute_graph_timed` (slice m15.dbg2c), and in the
    /// frame stages of a `gpu_batch!` (`prepare_list`, `prepare_counted`; slice m15.dbg2b). The variant also stays
    /// for a hand-built dispatch that omits the hidden binding. A batch call whose own binding list has the wrong
    /// length is not this error: the paths above mark the hidden binding they append, and the count check gives
    /// [`Error::BindingCount`] with the counts the caller sees, as with the switch unset (slice m15.dbgbind).
    DebugPath {
        /// The kernel's `module::name`.
        kernel: String,
    },
    /// Not returned any more: since slice m14.assertbatch a batch of any number of dispatches may include a kernel
    /// built with `GUST_DEBUG=1`. The variant stays so that code that matches it still compiles.
    DebugBatch {
        /// The number of dispatches in the batch.
        dispatches: usize,
    },
    /// A kernel built with `GUST_DEBUG=1` was launched in a wasm32 build: the debug buffer is read back with a
    /// blocking wait, which the browser has not.
    DebugUnsupported,
    /// The debug buffer a dispatch left behind could not be read; the text says why.
    DebugReadback(String),
}

impl error::Error for Error {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            Self::Reflection(error) => Some(error),
            _ => None,
        }
    }
}
