//! Backend-neutral typed dispatch surface (roadmap M2, slice m2.a).
//!
//! A `#[gpu_module]` kernel handle (a [`Kernel`]) gets generated `call`, `submit` and `dispatch` functions, a kernel
//! with a `Uniform<T>`/`ConstantBuffer<T>` parameter included (slice m6.u2; the host types for the uniform are here and
//! in the backends); `call` turns typed buffer references into a [`Call`]: the kernel, the element count and one erased
//! [`TypedDevice::Binding`] per storage, uniform or texture parameter (a sampler parameter travels beside them, see
//! [`SamplerArg`]). This module holds only what that generated code and the backends share:
//!
//! - [`TypedDevice`]: extension of [`Device`] that names the erased, `Copy` binding of one device. [`Device`] itself is
//!   unchanged, so existing backends compile as before.
//! - [`Run<K, N>`]: the executable hook. A device runs kernel `K` (with `N` resource parameters) when it implements
//!   `Run<K, N>`. A GPU backend implements it once for every `K` (a blanket impl); a CPU backend implements it per
//!   kernel, next to the body it executes. `K: Kernel` exposes only a descriptor, so generic code cannot reach a body
//!   through `K` itself.
//! - [`Resource`]: a typed buffer of one device. Through a *generated* `call`, its `Element` and `Device` associated
//!   types make a buffer of the wrong element type, or of another device *type*, a compile error. `Call::new` and
//!   `Resource::bind` are public, so hand-built calls are not covered by that check; see the contract below.
//! - [`Arg`], [`Independent`], [`LengthRule`]: one argument of a call and the call-site opt-in that lets a
//!   buffer's length differ from the element count.
//! - [`Call`]: a plain, reusable value: what the generated `call` returns, what [`Run::submit_call`] consumes and what
//!   the staged graph (m2.e) records. Its descriptor is taken from `K` and its parameter count from `N`; it cannot be
//!   built from a free-form descriptor.
//!
//! # Contract for every backend
//!
//! - **The backend checks every binding against `call.kernel()` at submit**, and does not trust the binding or the
//!   generated code: the binding's kind ([`BindingKind`]) is the parameter's, the binding's access equals the
//!   descriptor's access for that parameter, its element layout equals
//!   the parameter's layout, it belongs to this device *instance* (two devices of one type share a `Binding` type), and
//!   its length obeys the rule below, measured at submit and not when the call was built. A hand-built `Call` can have
//!   the right count and still the wrong order, access, element or device.
//! - One buffer bound twice in one call is accepted when both bindings are [`Access::ReadOnly`]; when either side is
//!   [`Access::ReadWrite`] the backend rejects the call at run time with an error that names both parameters, before
//!   it writes anything (S0 decision A; `gust-compute-wgpu` implements this in m2.c).
//! - `LengthRule::Shared` bindings must hold exactly the call's [`Extent::checked_total`] elements (`x * y * z`; the
//!   element count of a one-dimensional call); `LengthRule::Independent` ones only need to be non-empty when the
//!   extent is non-empty (the rules of the existing runtime checks). A uniform holds one value and has no element
//!   count: it is `Independent` whatever the argument says, and never empty.
//! - An extent with a zero axis runs nothing and is `Ok` (after the binding checks, before any limit check). A launch
//!   whose three axes, each rounded up to whole workgroups, multiply to more than 2^32 invocations
//!   ([`Extent::MAX_INVOCATIONS`]) is refused by every backend, and a launch of exactly 2^32 is accepted by every
//!   backend: the GPU backend adds its device limits (workgroup size and workgroups per dimension) on top.
//! - A call of a `pixel` kernel (Option S, slice mx.p1b) is one-dimensional (`y` and `z` are 1), covers at most
//!   [`crate::PIXEL_MAX_ELEMENTS`] elements, and binds every read-write storage parameter `Shared`; every backend
//!   refuses the rest the same way (`cpu::Error::PixelExtent`, `DeviceLimit` named `pixel_max_elements`,
//!   `cpu::Error::PixelIndependentOutput`).
//!
//! # What the tests of this module are
//!
//! The `tests` module exercises this surface with two devices. The recording mock mirrors a GPU backend: one blanket
//! `Run` impl, it records the call and never runs a kernel body (D21/D22). The CPU side is the real
//! [`crate::cpu::CpuDevice`] (M3): the tests implement `Run` for it per hand-written test kernel, in the shape the
//! `#[gpu_module]` macro emits for real kernels (slice m3.c), and run *hand-written test bodies* through the same
//! `Call`. The CPU backend implements the backend contract above; its binding identity and access are read through
//! `gust::cpu` only (the `CpuBinding` is opaque here), so this module adds no backend-neutral accessor for them.

use core::fmt;
use core::marker::PhantomData;

use crate::{Access, Device, GpuPod, Kernel, KernelDescriptor, ParameterKind};

/// What a binding of a typed call binds: a storage buffer, a uniform (constant) buffer or a texture.
///
/// Every backend binding carries its kind, and the backend checks it against the kind of the descriptor parameter it
/// is bound to ([`BindingKind::of`]) before anything else, so a hand-built [`Call`] that puts a storage buffer in a
/// uniform parameter is rejected at run time. The typed surface rules that out at compile time through
/// [`Resource::Kind`]. A sampler has no binding kind: it is not a [`Resource`] but the call's own argument kind
/// ([`SamplerArg`]).
///
/// ```
/// use gust::{BindingKind, ParameterKind};
///
/// assert_eq!(BindingKind::of(ParameterKind::Storage), Some(BindingKind::Storage));
/// assert_eq!(BindingKind::of(ParameterKind::Texture), Some(BindingKind::Texture));
/// // A sampler is not bound as a resource.
/// assert_eq!(BindingKind::of(ParameterKind::Sampler), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BindingKind {
    /// A storage buffer: [`ParameterKind::Storage`].
    Storage,
    /// A uniform (constant) buffer holding exactly one value: [`ParameterKind::Uniform`].
    Uniform,
    /// A 2-D texture, sampled or storage: [`ParameterKind::Texture`] (decision D64). It has a width and a height and
    /// no element count, so the length rule does not apply to it.
    Texture,
}

impl BindingKind {
    /// The binding kind a parameter of `kind` takes; `None` for a parameter that is not bound as a resource (the
    /// invocation id, a plain value and a sampler).
    pub const fn of(kind: ParameterKind) -> Option<Self> {
        match kind {
            ParameterKind::Storage => Some(Self::Storage),
            ParameterKind::Uniform => Some(Self::Uniform),
            ParameterKind::Texture => Some(Self::Texture),
            // `ParameterKind` is `#[non_exhaustive]` for other crates only; within this crate the arms below are
            // exhaustive, so a new kind is a compile error here and not a silent `None`.
            ParameterKind::Invocation | ParameterKind::Value | ParameterKind::Sampler => None,
        }
    }
}

/// The marker types of [`Resource::Kind`].
///
/// They are named by path (`gust::kind::Storage`, `gust::kind::Uniform`, `gust::kind::Texture`) because
/// `gust::Storage` and `gust::Uniform` are the kernel-side parameter types. The trait is sealed: the three kinds are
/// the only ones a binding can have.
///
/// ```
/// use gust::BindingKind;
/// use gust::kind::{ResourceKind, Storage, Texture, Uniform};
///
/// assert_eq!(<Storage as ResourceKind>::BINDING, BindingKind::Storage);
/// assert_eq!(<Uniform as ResourceKind>::BINDING, BindingKind::Uniform);
/// assert_eq!(<Texture as ResourceKind>::BINDING, BindingKind::Texture);
/// ```
pub mod kind {
    use super::BindingKind;

    mod sealed {
        pub trait Sealed {}
    }

    /// The kind of a [`Resource`](super::Resource): [`Storage`], [`Uniform`] or [`Texture`].
    ///
    /// ```
    /// use gust::kind::{ResourceKind, Storage};
    ///
    /// fn binding_of<K: ResourceKind>() -> gust::BindingKind {
    ///     K::BINDING
    /// }
    /// assert_eq!(binding_of::<Storage>(), gust::BindingKind::Storage);
    /// ```
    pub trait ResourceKind: sealed::Sealed + 'static {
        /// The [`BindingKind`] a binding of this resource carries.
        const BINDING: BindingKind;
    }

    /// Marker: the resource is a storage buffer (many elements, every length rule applies).
    ///
    /// ```
    /// use gust::kind::{ResourceKind, Storage};
    ///
    /// assert_eq!(Storage::BINDING, gust::BindingKind::Storage);
    /// ```
    #[derive(Clone, Copy, Debug)]
    pub enum Storage {}

    /// Marker: the resource is a uniform buffer (one value, always `Independent` for the length rule).
    ///
    /// ```
    /// use gust::kind::{ResourceKind, Uniform};
    ///
    /// assert_eq!(Uniform::BINDING, gust::BindingKind::Uniform);
    /// ```
    #[derive(Clone, Copy, Debug)]
    pub enum Uniform {}

    /// Marker: the resource is a 2-D texture (a width and a height, always `Independent` for the length rule). The
    /// typed call bounds a texture parameter with `Kind = gust::kind::Texture`, so a buffer where a texture is
    /// expected, or a texture where a buffer is expected, is a compile error.
    ///
    /// ```
    /// use gust::kind::{ResourceKind, Texture};
    ///
    /// assert_eq!(Texture::BINDING, gust::BindingKind::Texture);
    /// ```
    #[derive(Clone, Copy, Debug)]
    pub enum Texture {}

    impl sealed::Sealed for Storage {}
    impl sealed::Sealed for Uniform {}
    impl sealed::Sealed for Texture {}

    impl ResourceKind for Storage {
        const BINDING: BindingKind = BindingKind::Storage;
    }

    impl ResourceKind for Uniform {
        const BINDING: BindingKind = BindingKind::Uniform;
    }

    impl ResourceKind for Texture {
        const BINDING: BindingKind = BindingKind::Texture;
    }
}

/// Extension of [`Device`] for typed calls (implemented by `gust-compute-wgpu` in m2.c).
///
/// [`Device`] is not modified: the binding type lives here so a backend that has no typed surface yet keeps compiling.
///
/// ```
/// use gust::cpu::CpuDevice;
/// use gust::{Access, LengthRule, Resource, TypedDevice};
///
/// // A typed device names the erased, `Copy` view that one bound buffer becomes for a dispatch.
/// fn bind_buffer<'r, D: TypedDevice, R: Resource<Device = D>>(buffer: &'r R) -> D::Binding<'r> {
///     buffer.bind(Access::ReadOnly, LengthRule::Shared)
/// }
///
/// let device = CpuDevice::new();
/// let buffer = device.buffer(&[1u32, 2, 3]);
/// let binding = bind_buffer(&buffer);
/// // The view is `Copy`: using it twice does not move it.
/// let again = binding;
/// assert_eq!(format!("{binding:?}"), format!("{again:?}"));
/// assert!(format!("{binding:?}").starts_with("CpuBinding"));
/// ```
pub trait TypedDevice: Device {
    /// Erased, backend-specific, `Copy` view of one bound resource for one dispatch.
    type Binding<'r>: Copy;
}

/// A [`TypedDevice`] that can also bind a sampler (decision D64, slice mx.t1).
///
/// A sampler is not a [`Resource`]: [`GpuPod`] needs a non-zero size and [`Resource::Element`] is a `GpuPod`, and a
/// sampler holds no elements. It is the call's own argument kind, [`SamplerArg`], and its erased view is
/// [`SamplerDevice::SamplerBinding`]. The trait is separate from [`TypedDevice`] so that a backend with no samplers
/// (and every implementor that existed before textures) compiles unchanged; a backend that has them implements both.
///
/// ```
/// use gust::cpu::CpuDevice;
/// use gust::texture::SamplerOptions;
/// use gust::{SamplerArg, SamplerDevice};
///
/// // A sampler device names the erased, `Copy` view that one bound sampler becomes for a dispatch.
/// fn bind_sampler<'r, S: SamplerArg>(sampler: &'r S) -> <S::Device as SamplerDevice>::SamplerBinding<'r> {
///     sampler.bind()
/// }
///
/// let device = CpuDevice::new();
/// let sampler = device.sampler(SamplerOptions::default());
/// let binding = bind_sampler(&sampler);
/// let again = binding;
/// assert_eq!(format!("{binding:?}"), format!("{again:?}"));
/// assert!(format!("{binding:?}").starts_with("CpuSamplerBinding"));
/// ```
pub trait SamplerDevice: TypedDevice {
    /// Erased, backend-specific, `Copy` view of one bound sampler for one dispatch.
    type SamplerBinding<'r>: Copy;
}

/// A sampler of one backend: the argument a typed call passes for a kernel's `Sampler` parameter.
///
/// It plays the part for a sampler that [`Resource`] plays for a buffer, without being one. A generated call bounds a
/// `Sampler` parameter with `S: SamplerArg<Device = D>`, where `D` is the device of the call's resources, so a sampler
/// of another device type is a compile error, and so is a buffer or a texture in its place (neither implements this
/// trait). Like a buffer, a sampler also belongs to one device *instance*, which the backend checks at submit.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a GUST sampler of a typed device",
    label = "typed calls take the sampler type of a GUST backend; create it through that backend, and pass buffers and textures only where the kernel has a buffer or a texture"
)]
///
/// ```
/// use gust::cpu::CpuDevice;
/// use gust::texture::SamplerOptions;
/// use gust::SamplerArg;
///
/// // `CpuSampler` is the sampler of a `CpuDevice`: its `Device` is that type, and `bind` makes the erased view.
/// let device = CpuDevice::new();
/// let sampler = device.sampler(SamplerOptions::default());
/// let binding = sampler.bind();
/// assert!(format!("{binding:?}").starts_with("CpuSamplerBinding"));
/// ```
pub trait SamplerArg {
    /// The device type this sampler belongs to; it must be the device of the call's other arguments.
    type Device: SamplerDevice;

    /// The erased binding of this sampler for one dispatch.
    fn bind(&self) -> <Self::Device as SamplerDevice>::SamplerBinding<'_>;
}

mod sampler_set {
    pub trait Sealed {}
}

/// The sampler bindings a [`Call`] carries beside its resource bindings: `()` for a call of a kernel with no sampler
/// parameter, and `[SamplerBinding<'r>; S]` for one with `S` (the [`SampledCall`] shape). The trait is sealed: those
/// two shapes are all there is.
///
/// A backend's validation function bounds its `Call`'s `X` by this trait, so that it can check every sampler binding
/// (the device instance a sampler belongs to) in the one place that validates a call, whatever the shape of `X`. A
/// backend `Run` impl that validates through that function cannot skip the sampler check.
///
/// ```
/// use gust::SamplerSet;
///
/// // A call with no sampler carries `()`, which has no bindings; one with samplers carries an array of them.
/// assert!(().sampler_bindings().is_empty());
/// assert_eq!([7_u8, 8].sampler_bindings(), &[7, 8]);
/// ```
pub trait SamplerSet: sampler_set::Sealed {
    /// One erased sampler binding; [`Infallible`](core::convert::Infallible) when there is none.
    type Binding: Copy;

    /// The sampler bindings, in the order of the kernel's sampler parameters.
    fn sampler_bindings(&self) -> &[Self::Binding];
}

impl sampler_set::Sealed for () {}

impl SamplerSet for () {
    type Binding = core::convert::Infallible;

    fn sampler_bindings(&self) -> &[core::convert::Infallible] {
        &[]
    }
}

impl<B: Copy, const S: usize> sampler_set::Sealed for [B; S] {}

impl<B: Copy, const S: usize> SamplerSet for [B; S] {
    type Binding = B;

    fn sampler_bindings(&self) -> &[B] {
        self
    }
}

/// A device that can run kernel `K`, which has `N` storage, uniform and texture parameters.
///
/// The third parameter `X` is the call's sampler bindings: `()` for a call with no sampler (the default, so every
/// `Run<K, N>` written before textures means what it did) and `[D::SamplerBinding; S]` for a kernel with `S` sampler
/// parameters, which [`SampledCall`] names. A backend that runs such kernels implements `Run<K, N, [..; S]>` beside
/// `Run<K, N>`.
///
/// GPU backends implement this for every `K`; a CPU backend implements it per kernel, next to the body it executes
/// (M3). Generated `submit` and `dispatch` functions require the device of their first buffer to implement
/// `Run<Self, N>`, so a kernel without an executable form on a device fails to compile for that device.
///
/// The returned job is tied to the device (`'d`), not to the borrowed buffers (`'r`), as for [`Device::submit`]: a CPU
/// backend must finish the work inside `submit_call` (or hold owned handles), because the buffers may be released
/// when the call returns. Backends check every binding against `call.kernel()` (see the module documentation).
///
/// ```
/// # use gust::*;
/// # use core::{marker::PhantomData, time::Duration};
/// # struct Dev;
/// # struct Done;
/// # impl Job for Done {
/// #     type Error = ();
/// #     fn status(&self) -> Result<JobStatus, ()> { Ok(JobStatus::Complete) }
/// #     fn wait_timeout(&self, _: Duration) -> Result<JobStatus, ()> { Ok(JobStatus::Complete) }
/// #     fn wait(&self) -> Result<(), ()> { Ok(()) }
/// # }
/// # impl Device for Dev {
/// #     type Error = ();
/// #     type Dispatch<'r> = ();
/// #     type Job<'d> = Done where Self: 'd;
/// #     fn submit<'d, 'r>(&'d self, _: &[()]) -> Result<Done, ()> { Ok(Done) }
/// # }
/// # impl TypedDevice for Dev { type Binding<'r> = (); }
/// # struct Buf<K, T>(PhantomData<(K, T)>);
/// # impl<K: gust::kind::ResourceKind, T: GpuPod> Resource for Buf<K, T> {
/// #     type Element = T;
/// #     type Device = Dev;
/// #     type Kind = K;
/// #     fn bind<'r>(&'r self, _: Access, _: LengthRule) {}
/// # }
/// # const fn p(name: &'static str, access: Access) -> ParameterDescriptor {
/// #     ParameterDescriptor { name, rust_type: "f32", kind: ParameterKind::Storage, access, resource_layout: None, binding: None }
/// # }
/// # struct Probe;
/// # impl Kernel for Probe {
/// #     const DESCRIPTOR: KernelDescriptor = KernelDescriptor::new("m", "probe", "m_probe", [1, 1, 1], &[p("a", Access::ReadOnly), p("b", Access::ReadWrite)], "");
/// # }
/// # fn call<'r, R0, R1>(n: u32, a: impl Into<Arg<'r, R0>>, b: impl Into<Arg<'r, R1>>) -> Call<'r, Dev, Probe, 2>
/// # where
/// #     R0: Resource<Element = f32, Device = Dev, Kind = gust::kind::Storage> + 'r,
/// #     R1: Resource<Element = f32, Device = Dev, Kind = gust::kind::Storage> + 'r,
/// # {
/// #     Call::new(n, [a.into().bind(Access::ReadOnly), b.into().bind(Access::ReadWrite)])
/// # }
/// impl Run<Probe, 2> for Dev {
///     fn submit_call<'d>(&'d self, _: &Call<'_, Dev, Probe, 2>) -> Result<Done, ()> { Ok(Done) }
/// }
/// let a = Buf::<gust::kind::Storage, f32>(PhantomData);
/// let b = Buf::<gust::kind::Storage, f32>(PhantomData);
/// let built = call(4, &a, &b);
/// // `dispatch_call` is `submit_call` followed by `wait`.
/// Dev.dispatch_call(&built)?;
/// # Ok::<(), ()>(())
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot run the kernel `{K}`",
    label = "this device has no executable form of the kernel; GPU devices run every kernel that has a typed call, CPU twins only those emitted for them",
    note = "a kernel runs on `CpuDevice` in a test build of its crate, under `--cfg gust_dual`, and in every build under `GUST_PROFILE=cpu`; it never does when it is `#[kernel(cpu = \"unsupported\")]`, so if this build is `GUST_PROFILE=cpu` the kernel opted out of the CPU"
)]
pub trait Run<K: Kernel, const N: usize, X = ()>: TypedDevice {
    /// Start the call and return a job to wait on.
    fn submit_call<'d>(
        &'d self,
        call: &Call<'_, Self, K, N, X>,
    ) -> Result<Self::Job<'d>, Self::Error>;

    /// Start the call and wait for it to finish.
    ///
    /// A device whose job cannot block (`gust-compute-wgpu` on `wasm32`) submits the call, whose work will run, and then
    /// returns its wait error instead of waiting: use `submit_call` and an awaited readback there. This method is not gated
    /// on `wasm32` because a CPU device finishes inside `submit_call` and its `wait` is harmless in the browser.
    fn dispatch_call(&self, call: &Call<'_, Self, K, N, X>) -> Result<(), Self::Error> {
        use crate::Job as _;
        self.submit_call(call)?.wait()
    }
}

/// How a binding's length relates to the call's extent (its element count for a one-dimensional call).
///
/// ```
/// use gust::cpu::CpuDevice;
/// use gust::{Arg, Independent, LengthRule};
///
/// let device = CpuDevice::new();
/// let data = device.buffer(&[1.0_f32, 2.0, 3.0]);
/// let settings = device.buffer(&[0.5_f32]);
/// // `Shared` is the default of a plain argument; `Independent(&settings)` opts a buffer out.
/// let plain: Arg<'_, _> = (&data).into();
/// let opted_out: Arg<'_, _> = Independent(&settings).into();
/// assert_eq!(plain.length, LengthRule::Shared);
/// assert_eq!(opted_out.length, LengthRule::Independent);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LengthRule {
    /// The buffer must hold exactly the call's [`Extent::checked_total`] elements, `x * y * z` (`element_count` for a
    /// one-dimensional call).
    Shared,
    /// The buffer's length is independent of the extent (a settings buffer, a counter).
    Independent,
}

/// The invocations of a call along the three dispatch axes (slice m7.d): `x * y * z` invocations before rounding each
/// axis up to whole workgroups of the kernel's `workgroup_size`.
///
/// The one-dimensional forms of the typed API (`call`, `submit`, `dispatch`) mean [`Extent::linear`]: `y` and `z`
/// are 1.
/// `call_extent`, `submit_extent` and `dispatch_extent` take an `Extent` instead. Every backend reads it the same way:
///
/// - an axis of 0 makes the call empty: nothing runs, nothing is limit-checked, the result is `Ok`;
/// - each axis is rounded up to whole workgroups, `ceil(axis / size) * size`, and the three rounded axes multiplied are
///   the launch's invocations, which must be at most 2^32 ([`Extent::MAX_INVOCATIONS`]);
/// - a [`LengthRule::Shared`] binding holds exactly [`Extent::checked_total`] elements, the product of the three axes
///   before rounding.
///
/// The global invocation id is `(x, y, z)` with every axis below its rounded extent, so `LocalId` and `GroupId`
/// (`id % size`, `id / size` per axis) stay exact.
///
/// ```
/// use gust::Extent;
///
/// let extent = Extent::new(100, 50, 2);
/// assert_eq!(extent.checked_total(), Some(10_000));
/// // Axes round up to whole workgroups of the kernel's size.
/// assert_eq!(extent.rounded_axes([64, 8, 1]), Some([128, 56, 2]));
/// assert_eq!(Extent::linear(7), Extent::from(7));
/// assert!(Extent::new(0, 5, 5).is_empty());
/// assert_eq!(Extent::from([1, 2, 3]).to_array(), [1, 2, 3]);
/// assert_eq!(Extent::MAX_INVOCATIONS, 1 << 32);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Extent {
    /// Invocations along x.
    pub x: u32,
    /// Invocations along y.
    pub y: u32,
    /// Invocations along z.
    pub z: u32,
}

impl Extent {
    /// The most invocations of one launch, counted after rounding every axis up to whole workgroups: 2^32. It is the
    /// range of a `u32` global id along a single axis, and both backends enforce it the same way (at most, not below).
    pub const MAX_INVOCATIONS: u64 = 1 << 32;

    /// An extent of `x` invocations along x and `y`, `z`.
    pub const fn new(x: u32, y: u32, z: u32) -> Self {
        Self { x, y, z }
    }

    /// `count` invocations along x only: what the one-dimensional `call` means.
    pub const fn linear(count: u32) -> Self {
        Self {
            x: count,
            y: 1,
            z: 1,
        }
    }

    /// Whether some axis is 0, so that the call runs nothing.
    pub const fn is_empty(&self) -> bool {
        self.x == 0 || self.y == 0 || self.z == 0
    }

    /// `x * y * z`, or `None` when the product does not fit a `u64` (an extent far beyond any launch: the cap is 2^32
    /// invocations).
    pub const fn checked_total(&self) -> Option<u64> {
        // `u32 * u32` always fits a `u64`; only the second product can overflow.
        (self.x as u64 * self.y as u64).checked_mul(self.z as u64)
    }

    /// The axes as `[x, y, z]`.
    pub const fn to_array(&self) -> [u32; 3] {
        [self.x, self.y, self.z]
    }

    /// The three axes rounded up to whole workgroups of `size`, `ceil(axis / size) * size` each (at most 2^32, so a
    /// `u64`). `None` when an axis of `size` is 0.
    pub const fn rounded_axes(&self, size: [u32; 3]) -> Option<[u64; 3]> {
        if size[0] == 0 || size[1] == 0 || size[2] == 0 {
            return None;
        }
        Some([
            self.x.div_ceil(size[0]) as u64 * size[0] as u64,
            self.y.div_ceil(size[1]) as u64 * size[1] as u64,
            self.z.div_ceil(size[2]) as u64 * size[2] as u64,
        ])
    }

    /// The invocations of a launch of this extent with workgroups of `size`: the [`rounded_axes`](Self::rounded_axes)
    /// multiplied. `None` when an axis of `size` is 0. Computed in `u128`, so it cannot overflow: three rounded axes
    /// are at most 2^96. A launch is valid for a backend only when this is at most [`Extent::MAX_INVOCATIONS`].
    pub const fn rounded_total(&self, size: [u32; 3]) -> Option<u128> {
        match self.rounded_axes(size) {
            Some([x, y, z]) => Some(x as u128 * y as u128 * z as u128),
            None => None,
        }
    }
}

impl From<u32> for Extent {
    /// `count` along x: [`Extent::linear`].
    fn from(count: u32) -> Self {
        Self::linear(count)
    }
}

impl From<[u32; 3]> for Extent {
    fn from([x, y, z]: [u32; 3]) -> Self {
        Self::new(x, y, z)
    }
}

impl From<(u32, u32, u32)> for Extent {
    fn from((x, y, z): (u32, u32, u32)) -> Self {
        Self::new(x, y, z)
    }
}

/// A typed buffer of one backend.
///
/// In a *generated* call function, `Element` and `Device` are constrained, so the element type and the device type
/// of every argument are checked at compile time. That is all the type system knows: two devices of one type
/// are the same `Device` here, and access is not part of the buffer type (the call binds it). `Call::new` and
/// [`Resource::bind`] are public, so a hand-built call is unchecked; the backend checks access, layout, device
/// instance and length against the kernel descriptor at submit.
///
/// The buffer's length must not change through `&self`: [`Resource::bind`] may record it when the call is built and a
/// [`Call`] can be submitted later and repeatedly. A resource whose length can change through `&self` (interior
/// mutability) must let the backend measure it again at submit. GPU buffers grow only through `&mut`.
///
/// A buffer of the wrong element type does not compile:
///
/// ```compile_fail
/// # use gust::*;
/// # use core::{marker::PhantomData, time::Duration};
/// # struct Dev<const ID: u8>;
/// # struct Done;
/// # impl Job for Done {
/// #     type Error = ();
/// #     fn status(&self) -> Result<JobStatus, ()> { Ok(JobStatus::Complete) }
/// #     fn wait_timeout(&self, _: Duration) -> Result<JobStatus, ()> { Ok(JobStatus::Complete) }
/// #     fn wait(&self) -> Result<(), ()> { Ok(()) }
/// # }
/// # impl<const ID: u8> Device for Dev<ID> {
/// #     type Error = ();
/// #     type Dispatch<'r> = ();
/// #     type Job<'d> = Done where Self: 'd;
/// #     fn submit<'d, 'r>(&'d self, _: &[()]) -> Result<Done, ()> { Ok(Done) }
/// # }
/// # impl<const ID: u8> TypedDevice for Dev<ID> { type Binding<'r> = (); }
/// # struct Buf<const ID: u8, T>(PhantomData<T>);
/// # impl<const ID: u8, T: GpuPod> Resource for Buf<ID, T> {
/// #     type Element = T;
/// #     type Device = Dev<ID>;
/// #     type Kind = gust::kind::Storage;
/// #     fn bind<'r>(&'r self, _: Access, _: LengthRule) {}
/// # }
/// # const fn p(name: &'static str, access: Access) -> ParameterDescriptor {
/// #     ParameterDescriptor { name, rust_type: "f32", kind: ParameterKind::Storage, access, resource_layout: None, binding: None }
/// # }
/// # struct Probe;
/// # impl Kernel for Probe {
/// #     const DESCRIPTOR: KernelDescriptor = KernelDescriptor::new("m", "probe", "m_probe", [1, 1, 1], &[p("a", Access::ReadOnly), p("b", Access::ReadWrite)], "");
/// # }
/// # fn call<'r, R0, R1>(n: u32, a: impl Into<Arg<'r, R0>>, b: impl Into<Arg<'r, R1>>) -> Call<'r, R0::Device, Probe, 2>
/// # where
/// #     R0: Resource<Element = f32> + 'r,
/// #     R1: Resource<Element = f32, Device = R0::Device> + 'r,
/// # {
/// #     Call::new(n, [a.into().bind(Access::ReadOnly), b.into().bind(Access::ReadWrite)])
/// # }
/// let a = Buf::<1, u32>(PhantomData);
/// let b = Buf::<1, f32>(PhantomData);
/// let _ = call(1, &a, &b);
/// ```
///
/// A buffer of another device type does not compile:
///
/// ```compile_fail
/// # use gust::*;
/// # use core::{marker::PhantomData, time::Duration};
/// # struct Dev<const ID: u8>;
/// # struct Done;
/// # impl Job for Done {
/// #     type Error = ();
/// #     fn status(&self) -> Result<JobStatus, ()> { Ok(JobStatus::Complete) }
/// #     fn wait_timeout(&self, _: Duration) -> Result<JobStatus, ()> { Ok(JobStatus::Complete) }
/// #     fn wait(&self) -> Result<(), ()> { Ok(()) }
/// # }
/// # impl<const ID: u8> Device for Dev<ID> {
/// #     type Error = ();
/// #     type Dispatch<'r> = ();
/// #     type Job<'d> = Done where Self: 'd;
/// #     fn submit<'d, 'r>(&'d self, _: &[()]) -> Result<Done, ()> { Ok(Done) }
/// # }
/// # impl<const ID: u8> TypedDevice for Dev<ID> { type Binding<'r> = (); }
/// # struct Buf<const ID: u8, T>(PhantomData<T>);
/// # impl<const ID: u8, T: GpuPod> Resource for Buf<ID, T> {
/// #     type Element = T;
/// #     type Device = Dev<ID>;
/// #     type Kind = gust::kind::Storage;
/// #     fn bind<'r>(&'r self, _: Access, _: LengthRule) {}
/// # }
/// # const fn p(name: &'static str, access: Access) -> ParameterDescriptor {
/// #     ParameterDescriptor { name, rust_type: "f32", kind: ParameterKind::Storage, access, resource_layout: None, binding: None }
/// # }
/// # struct Probe;
/// # impl Kernel for Probe {
/// #     const DESCRIPTOR: KernelDescriptor = KernelDescriptor::new("m", "probe", "m_probe", [1, 1, 1], &[p("a", Access::ReadOnly), p("b", Access::ReadWrite)], "");
/// # }
/// # fn call<'r, R0, R1>(n: u32, a: impl Into<Arg<'r, R0>>, b: impl Into<Arg<'r, R1>>) -> Call<'r, R0::Device, Probe, 2>
/// # where
/// #     R0: Resource<Element = f32> + 'r,
/// #     R1: Resource<Element = f32, Device = R0::Device> + 'r,
/// # {
/// #     Call::new(n, [a.into().bind(Access::ReadOnly), b.into().bind(Access::ReadWrite)])
/// # }
/// let a = Buf::<1, f32>(PhantomData);
/// let b = Buf::<2, f32>(PhantomData);
/// let _ = call(1, &a, &b);
/// ```
///
/// The control for both cases differs from each in exactly one place (the element type, respectively the device):
///
/// ```
/// # use gust::*;
/// # use core::{marker::PhantomData, time::Duration};
/// # struct Dev<const ID: u8>;
/// # struct Done;
/// # impl Job for Done {
/// #     type Error = ();
/// #     fn status(&self) -> Result<JobStatus, ()> { Ok(JobStatus::Complete) }
/// #     fn wait_timeout(&self, _: Duration) -> Result<JobStatus, ()> { Ok(JobStatus::Complete) }
/// #     fn wait(&self) -> Result<(), ()> { Ok(()) }
/// # }
/// # impl<const ID: u8> Device for Dev<ID> {
/// #     type Error = ();
/// #     type Dispatch<'r> = ();
/// #     type Job<'d> = Done where Self: 'd;
/// #     fn submit<'d, 'r>(&'d self, _: &[()]) -> Result<Done, ()> { Ok(Done) }
/// # }
/// # impl<const ID: u8> TypedDevice for Dev<ID> { type Binding<'r> = (); }
/// # struct Buf<const ID: u8, T>(PhantomData<T>);
/// # impl<const ID: u8, T: GpuPod> Resource for Buf<ID, T> {
/// #     type Element = T;
/// #     type Device = Dev<ID>;
/// #     type Kind = gust::kind::Storage;
/// #     fn bind<'r>(&'r self, _: Access, _: LengthRule) {}
/// # }
/// # const fn p(name: &'static str, access: Access) -> ParameterDescriptor {
/// #     ParameterDescriptor { name, rust_type: "f32", kind: ParameterKind::Storage, access, resource_layout: None, binding: None }
/// # }
/// # struct Probe;
/// # impl Kernel for Probe {
/// #     const DESCRIPTOR: KernelDescriptor = KernelDescriptor::new("m", "probe", "m_probe", [1, 1, 1], &[p("a", Access::ReadOnly), p("b", Access::ReadWrite)], "");
/// # }
/// # fn call<'r, R0, R1>(n: u32, a: impl Into<Arg<'r, R0>>, b: impl Into<Arg<'r, R1>>) -> Call<'r, R0::Device, Probe, 2>
/// # where
/// #     R0: Resource<Element = f32> + 'r,
/// #     R1: Resource<Element = f32, Device = R0::Device> + 'r,
/// # {
/// #     Call::new(n, [a.into().bind(Access::ReadOnly), b.into().bind(Access::ReadWrite)])
/// # }
/// let a = Buf::<1, f32>(PhantomData);
/// let b = Buf::<1, f32>(PhantomData);
/// let built = call(1, &a, &b);
/// assert_eq!(built.element_count(), 1);
/// assert_eq!(built.kernel().name, "probe");
/// ```
///
/// A uniform where a storage buffer is expected does not compile ([`Resource::Kind`]; a generated call names
/// `Kind = gust::kind::Storage` for a buffer parameter and `Kind = gust::kind::Uniform` for a uniform one; the error
/// code is documentation only, because stable rustdoc accepts a `compile_fail` code and does not check it, which a
/// wrong code in a scratch run confirmed):
///
/// ```compile_fail,E0271
/// # use gust::*;
/// # use core::{marker::PhantomData, time::Duration};
/// # struct Dev;
/// # struct Done;
/// # impl Job for Done {
/// #     type Error = ();
/// #     fn status(&self) -> Result<JobStatus, ()> { Ok(JobStatus::Complete) }
/// #     fn wait_timeout(&self, _: Duration) -> Result<JobStatus, ()> { Ok(JobStatus::Complete) }
/// #     fn wait(&self) -> Result<(), ()> { Ok(()) }
/// # }
/// # impl Device for Dev {
/// #     type Error = ();
/// #     type Dispatch<'r> = ();
/// #     type Job<'d> = Done where Self: 'd;
/// #     fn submit<'d, 'r>(&'d self, _: &[()]) -> Result<Done, ()> { Ok(Done) }
/// # }
/// # impl TypedDevice for Dev { type Binding<'r> = (); }
/// # struct Buf<K, T>(PhantomData<(K, T)>);
/// # impl<K: gust::kind::ResourceKind, T: GpuPod> Resource for Buf<K, T> {
/// #     type Element = T;
/// #     type Device = Dev;
/// #     type Kind = K;
/// #     fn bind<'r>(&'r self, _: Access, _: LengthRule) {}
/// # }
/// # const fn p(name: &'static str, access: Access) -> ParameterDescriptor {
/// #     ParameterDescriptor { name, rust_type: "f32", kind: ParameterKind::Storage, access, resource_layout: None, binding: None }
/// # }
/// # struct Probe;
/// # impl Kernel for Probe {
/// #     const DESCRIPTOR: KernelDescriptor = KernelDescriptor::new("m", "probe", "m_probe", [1, 1, 1], &[p("a", Access::ReadOnly), p("b", Access::ReadWrite)], "");
/// # }
/// # fn call<'r, R0, R1>(n: u32, a: impl Into<Arg<'r, R0>>, b: impl Into<Arg<'r, R1>>) -> Call<'r, Dev, Probe, 2>
/// # where
/// #     R0: Resource<Element = f32, Device = Dev, Kind = gust::kind::Storage> + 'r,
/// #     R1: Resource<Element = f32, Device = Dev, Kind = gust::kind::Storage> + 'r,
/// # {
/// #     Call::new(n, [a.into().bind(Access::ReadOnly), b.into().bind(Access::ReadWrite)])
/// # }
/// let a = Buf::<gust::kind::Storage, f32>(PhantomData);
/// let b = Buf::<gust::kind::Uniform, f32>(PhantomData);
/// let _ = call(1, &a, &b);
/// ```
///
/// The control differs in exactly one place (the kind of `b`):
///
/// ```
/// # use gust::*;
/// # use core::{marker::PhantomData, time::Duration};
/// # struct Dev;
/// # struct Done;
/// # impl Job for Done {
/// #     type Error = ();
/// #     fn status(&self) -> Result<JobStatus, ()> { Ok(JobStatus::Complete) }
/// #     fn wait_timeout(&self, _: Duration) -> Result<JobStatus, ()> { Ok(JobStatus::Complete) }
/// #     fn wait(&self) -> Result<(), ()> { Ok(()) }
/// # }
/// # impl Device for Dev {
/// #     type Error = ();
/// #     type Dispatch<'r> = ();
/// #     type Job<'d> = Done where Self: 'd;
/// #     fn submit<'d, 'r>(&'d self, _: &[()]) -> Result<Done, ()> { Ok(Done) }
/// # }
/// # impl TypedDevice for Dev { type Binding<'r> = (); }
/// # struct Buf<K, T>(PhantomData<(K, T)>);
/// # impl<K: gust::kind::ResourceKind, T: GpuPod> Resource for Buf<K, T> {
/// #     type Element = T;
/// #     type Device = Dev;
/// #     type Kind = K;
/// #     fn bind<'r>(&'r self, _: Access, _: LengthRule) {}
/// # }
/// # const fn p(name: &'static str, access: Access) -> ParameterDescriptor {
/// #     ParameterDescriptor { name, rust_type: "f32", kind: ParameterKind::Storage, access, resource_layout: None, binding: None }
/// # }
/// # struct Probe;
/// # impl Kernel for Probe {
/// #     const DESCRIPTOR: KernelDescriptor = KernelDescriptor::new("m", "probe", "m_probe", [1, 1, 1], &[p("a", Access::ReadOnly), p("b", Access::ReadWrite)], "");
/// # }
/// # fn call<'r, R0, R1>(n: u32, a: impl Into<Arg<'r, R0>>, b: impl Into<Arg<'r, R1>>) -> Call<'r, Dev, Probe, 2>
/// # where
/// #     R0: Resource<Element = f32, Device = Dev, Kind = gust::kind::Storage> + 'r,
/// #     R1: Resource<Element = f32, Device = Dev, Kind = gust::kind::Storage> + 'r,
/// # {
/// #     Call::new(n, [a.into().bind(Access::ReadOnly), b.into().bind(Access::ReadWrite)])
/// # }
/// let a = Buf::<gust::kind::Storage, f32>(PhantomData);
/// let b = Buf::<gust::kind::Storage, f32>(PhantomData);
/// let built = call(1, &a, &b);
/// assert_eq!(built.kernel().name, "probe");
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a GUST buffer of a typed device",
    label = "typed calls take the buffer type of a GUST backend; wrap or allocate the data through that backend"
)]
pub trait Resource {
    /// The element type the kernel parameter must have. `GpuPod` gives backends the element layout to check.
    type Element: GpuPod;
    /// The device type this buffer belongs to; every argument of one generated call must name the same device type.
    type Device: TypedDevice;
    /// [`kind::Storage`] for a buffer of many elements, [`kind::Uniform`] for a uniform buffer holding one value.
    /// A generated call names the kind of each parameter, so a uniform where a buffer is expected, or the other way
    /// round, is a compile error. The binding carries the same kind ([`BindingKind`]) and the backend checks it again
    /// at submit, for a hand-built [`Call`].
    type Kind: kind::ResourceKind;

    /// The erased binding of this buffer for one dispatch.
    fn bind<'r>(
        &'r self,
        access: Access,
        length: LengthRule,
    ) -> <Self::Device as TypedDevice>::Binding<'r>;
}

/// One argument of a typed call: a borrowed resource plus its length rule.
///
/// ```
/// # use gust::*;
/// # use core::{marker::PhantomData, time::Duration};
/// # struct Dev;
/// # struct Done;
/// # impl Job for Done {
/// #     type Error = ();
/// #     fn status(&self) -> Result<JobStatus, ()> { Ok(JobStatus::Complete) }
/// #     fn wait_timeout(&self, _: Duration) -> Result<JobStatus, ()> { Ok(JobStatus::Complete) }
/// #     fn wait(&self) -> Result<(), ()> { Ok(()) }
/// # }
/// # impl Device for Dev {
/// #     type Error = ();
/// #     type Dispatch<'r> = ();
/// #     type Job<'d> = Done where Self: 'd;
/// #     fn submit<'d, 'r>(&'d self, _: &[()]) -> Result<Done, ()> { Ok(Done) }
/// # }
/// # impl TypedDevice for Dev { type Binding<'r> = (); }
/// # struct Buf<K, T>(PhantomData<(K, T)>);
/// # impl<K: gust::kind::ResourceKind, T: GpuPod> Resource for Buf<K, T> {
/// #     type Element = T;
/// #     type Device = Dev;
/// #     type Kind = K;
/// #     fn bind<'r>(&'r self, _: Access, _: LengthRule) {}
/// # }
/// # const fn p(name: &'static str, access: Access) -> ParameterDescriptor {
/// #     ParameterDescriptor { name, rust_type: "f32", kind: ParameterKind::Storage, access, resource_layout: None, binding: None }
/// # }
/// # struct Probe;
/// # impl Kernel for Probe {
/// #     const DESCRIPTOR: KernelDescriptor = KernelDescriptor::new("m", "probe", "m_probe", [1, 1, 1], &[p("a", Access::ReadOnly), p("b", Access::ReadWrite)], "");
/// # }
/// # fn call<'r, R0, R1>(n: u32, a: impl Into<Arg<'r, R0>>, b: impl Into<Arg<'r, R1>>) -> Call<'r, Dev, Probe, 2>
/// # where
/// #     R0: Resource<Element = f32, Device = Dev, Kind = gust::kind::Storage> + 'r,
/// #     R1: Resource<Element = f32, Device = Dev, Kind = gust::kind::Storage> + 'r,
/// # {
/// #     Call::new(n, [a.into().bind(Access::ReadOnly), b.into().bind(Access::ReadWrite)])
/// # }
/// let buffer = Buf::<gust::kind::Storage, f32>(PhantomData);
/// let arg: Arg<'_, _> = (&buffer).into();
/// assert_eq!(arg.length, LengthRule::Shared);
/// // `bind` makes the backend's erased binding with the access the kernel declares.
/// let () = arg.bind(Access::ReadOnly);
/// ```
#[derive(Debug)]
pub struct Arg<'r, R: Resource> {
    /// The borrowed buffer.
    pub resource: &'r R,
    /// How its length relates to the element count.
    pub length: LengthRule,
}

impl<'r, R: Resource> From<&'r R> for Arg<'r, R> {
    fn from(resource: &'r R) -> Self {
        Self {
            resource,
            length: LengthRule::Shared,
        }
    }
}

/// Call-site opt-in: this buffer's length may differ from the element count.
///
/// `kernel::call(n, &a, Independent(&settings), &out)` marks only `settings`.
///
/// ```
/// # use gust::*;
/// # use core::{marker::PhantomData, time::Duration};
/// # struct Dev;
/// # struct Done;
/// # impl Job for Done {
/// #     type Error = ();
/// #     fn status(&self) -> Result<JobStatus, ()> { Ok(JobStatus::Complete) }
/// #     fn wait_timeout(&self, _: Duration) -> Result<JobStatus, ()> { Ok(JobStatus::Complete) }
/// #     fn wait(&self) -> Result<(), ()> { Ok(()) }
/// # }
/// # impl Device for Dev {
/// #     type Error = ();
/// #     type Dispatch<'r> = ();
/// #     type Job<'d> = Done where Self: 'd;
/// #     fn submit<'d, 'r>(&'d self, _: &[()]) -> Result<Done, ()> { Ok(Done) }
/// # }
/// # impl TypedDevice for Dev { type Binding<'r> = (); }
/// # struct Buf<K, T>(PhantomData<(K, T)>);
/// # impl<K: gust::kind::ResourceKind, T: GpuPod> Resource for Buf<K, T> {
/// #     type Element = T;
/// #     type Device = Dev;
/// #     type Kind = K;
/// #     fn bind<'r>(&'r self, _: Access, _: LengthRule) {}
/// # }
/// # const fn p(name: &'static str, access: Access) -> ParameterDescriptor {
/// #     ParameterDescriptor { name, rust_type: "f32", kind: ParameterKind::Storage, access, resource_layout: None, binding: None }
/// # }
/// # struct Probe;
/// # impl Kernel for Probe {
/// #     const DESCRIPTOR: KernelDescriptor = KernelDescriptor::new("m", "probe", "m_probe", [1, 1, 1], &[p("a", Access::ReadOnly), p("b", Access::ReadWrite)], "");
/// # }
/// # fn call<'r, R0, R1>(n: u32, a: impl Into<Arg<'r, R0>>, b: impl Into<Arg<'r, R1>>) -> Call<'r, Dev, Probe, 2>
/// # where
/// #     R0: Resource<Element = f32, Device = Dev, Kind = gust::kind::Storage> + 'r,
/// #     R1: Resource<Element = f32, Device = Dev, Kind = gust::kind::Storage> + 'r,
/// # {
/// #     Call::new(n, [a.into().bind(Access::ReadOnly), b.into().bind(Access::ReadWrite)])
/// # }
/// let settings = Buf::<gust::kind::Storage, f32>(PhantomData);
/// let arg: Arg<'_, _> = Independent(&settings).into();
/// assert_eq!(arg.length, LengthRule::Independent);
/// ```
#[derive(Debug)]
pub struct Independent<T>(pub T);

impl<'r, R: Resource> From<Independent<&'r R>> for Arg<'r, R> {
    fn from(independent: Independent<&'r R>) -> Self {
        Self {
            resource: independent.0,
            length: LengthRule::Independent,
        }
    }
}

impl<'r, R: Resource> Arg<'r, R> {
    /// Bind the buffer with the access the kernel parameter declares.
    #[must_use = "the binding is only useful as an element of a `Call`"]
    pub fn bind(self, access: Access) -> <R::Device as TypedDevice>::Binding<'r> {
        self.resource.bind(access, self.length)
    }
}

/// The descriptor and parameter counts a `Call<_, K, N, X>` carries, derived from `K`, `N` and the sampler count `S`.
struct Described<K, const N: usize, const S: usize>(PhantomData<fn() -> K>);

impl<K: Kernel, const N: usize, const S: usize> Described<K, N, S> {
    /// `&K::DESCRIPTOR` as a `'static` reference. A `const` item's borrow is extended to `'static`, so no generic
    /// caller needs constant promotion of an associated constant (plan F12).
    const DESCRIPTOR: &'static KernelDescriptor = &K::DESCRIPTOR;

    /// Evaluated whenever `Call::new` (or `Call::new_with_samplers`) is instantiated: the kernel's storage, uniform and
    /// texture parameters must number `N`, and its sampler parameters `S`.
    const BOUND_PARAMETERS_MATCH: () = assert!(
        K::DESCRIPTOR.storage_parameter_count()
            + K::DESCRIPTOR.uniform_parameter_count()
            + K::DESCRIPTOR.texture_parameter_count()
            == N
            && K::DESCRIPTOR.sampler_parameter_count() == S,
        "Call<_, K, N, X>: N must equal the number of storage, uniform and texture parameters of K::DESCRIPTOR, and the samplers must number its sampler parameters"
    );
}

impl KernelDescriptor {
    /// Number of `Storage` parameters (a typed call binds the uniform and texture parameters too).
    ///
    /// Not part of the stable surface: `#[gpu_module]` expansions use it in a constant assertion that the generated
    /// typed call takes as many arguments as the descriptor has storage, uniform and texture parameters.
    #[doc(hidden)]
    pub const fn storage_parameter_count(&self) -> usize {
        self.count_parameters(ParameterKind::Storage)
    }

    /// Number of `Uniform` parameters (the other ones a typed call binds).
    ///
    /// Not part of the stable surface, like [`KernelDescriptor::storage_parameter_count`].
    #[doc(hidden)]
    pub const fn uniform_parameter_count(&self) -> usize {
        self.count_parameters(ParameterKind::Uniform)
    }

    /// Number of `Texture` parameters (resources of kind `kind::Texture`; a typed call binds them among its `N`).
    ///
    /// Not part of the stable surface, like [`KernelDescriptor::storage_parameter_count`].
    #[doc(hidden)]
    pub const fn texture_parameter_count(&self) -> usize {
        self.count_parameters(ParameterKind::Texture)
    }

    /// Number of `Sampler` parameters. A sampler is not one of the `N` resources of a call: the call carries it as its
    /// own argument kind ([`SampledCall`]).
    ///
    /// Not part of the stable surface, like [`KernelDescriptor::storage_parameter_count`].
    #[doc(hidden)]
    pub const fn sampler_parameter_count(&self) -> usize {
        self.count_parameters(ParameterKind::Sampler)
    }

    const fn count_parameters(&self, wanted: ParameterKind) -> usize {
        let mut index = 0;
        let mut count = 0;
        while index < self.parameters.len() {
            // `==` on a derived `PartialEq` is not a `const fn`; `matches!` on each kind is.
            let same = matches!(
                (self.parameters[index].kind, wanted),
                (ParameterKind::Storage, ParameterKind::Storage)
                    | (ParameterKind::Uniform, ParameterKind::Uniform)
                    | (ParameterKind::Texture, ParameterKind::Texture)
                    | (ParameterKind::Sampler, ParameterKind::Sampler)
            );
            // The hidden debug buffer of a `GUST_DEBUG=1` kernel is the host's, not one of a call's arguments.
            let hidden = match (self.debug, self.parameters[index].binding) {
                (Some(debug), Some(binding)) => binding.binding == debug.binding,
                _ => false,
            };
            if same && !hidden {
                count += 1;
            }
            index += 1;
        }
        count
    }
}

/// A typed kernel call: the kernel, the extent, one binding per storage, uniform or texture parameter and, for a
/// kernel with samplers, one sampler binding per sampler parameter.
///
/// It is a plain value (build once, submit as often as needed) and what the generated `call` returns, what
/// [`Run::submit_call`] consumes and what the staged graph records. The descriptor is `K::DESCRIPTOR` and `N` is
/// the kernel's number of storage, uniform and texture parameters: [`Call::new`] takes neither as an argument. A call
/// made by [`Call::new`] covers `element_count` invocations along x; one made by [`Call::new_extent`] covers an
/// [`Extent`].
///
/// `X` holds the sampler bindings and defaults to `()`, so `Call<'r, D, K, N>` is the call of a kernel with no sampler
/// exactly as before textures. A kernel with `S` samplers takes `Call<'r, D, K, N, [D::SamplerBinding<'r>; S]>`, which
/// [`SampledCall`] spells and [`Call::new_with_samplers`] builds. A sampler is not a [`Resource`], so it is not among
/// the `N` and has no length rule.
///
/// ```
/// # use gust::*;
/// # use core::{marker::PhantomData, time::Duration};
/// # struct Dev;
/// # struct Done;
/// # impl Job for Done {
/// #     type Error = ();
/// #     fn status(&self) -> Result<JobStatus, ()> { Ok(JobStatus::Complete) }
/// #     fn wait_timeout(&self, _: Duration) -> Result<JobStatus, ()> { Ok(JobStatus::Complete) }
/// #     fn wait(&self) -> Result<(), ()> { Ok(()) }
/// # }
/// # impl Device for Dev {
/// #     type Error = ();
/// #     type Dispatch<'r> = ();
/// #     type Job<'d> = Done where Self: 'd;
/// #     fn submit<'d, 'r>(&'d self, _: &[()]) -> Result<Done, ()> { Ok(Done) }
/// # }
/// # impl TypedDevice for Dev { type Binding<'r> = (); }
/// # struct Buf<K, T>(PhantomData<(K, T)>);
/// # impl<K: gust::kind::ResourceKind, T: GpuPod> Resource for Buf<K, T> {
/// #     type Element = T;
/// #     type Device = Dev;
/// #     type Kind = K;
/// #     fn bind<'r>(&'r self, _: Access, _: LengthRule) {}
/// # }
/// # const fn p(name: &'static str, access: Access) -> ParameterDescriptor {
/// #     ParameterDescriptor { name, rust_type: "f32", kind: ParameterKind::Storage, access, resource_layout: None, binding: None }
/// # }
/// # struct Probe;
/// # impl Kernel for Probe {
/// #     const DESCRIPTOR: KernelDescriptor = KernelDescriptor::new("m", "probe", "m_probe", [1, 1, 1], &[p("a", Access::ReadOnly), p("b", Access::ReadWrite)], "");
/// # }
/// # fn call<'r, R0, R1>(n: u32, a: impl Into<Arg<'r, R0>>, b: impl Into<Arg<'r, R1>>) -> Call<'r, Dev, Probe, 2>
/// # where
/// #     R0: Resource<Element = f32, Device = Dev, Kind = gust::kind::Storage> + 'r,
/// #     R1: Resource<Element = f32, Device = Dev, Kind = gust::kind::Storage> + 'r,
/// # {
/// #     Call::new(n, [a.into().bind(Access::ReadOnly), b.into().bind(Access::ReadWrite)])
/// # }
/// let a = Buf::<gust::kind::Storage, f32>(PhantomData);
/// let b = Buf::<gust::kind::Storage, f32>(PhantomData);
/// let built = call(8, &a, &b);
/// assert_eq!(built.kernel().name, "probe");
/// assert_eq!(built.element_count(), 8);
/// assert_eq!(built.extent(), Extent::linear(8));
/// assert_eq!(built.bindings().len(), 2);
/// ```
#[must_use = "a `Call` does nothing until a device runs it"]
pub struct Call<'r, D: TypedDevice + ?Sized, K: Kernel, const N: usize, X = ()> {
    kernel: &'static KernelDescriptor,
    extent: Extent,
    bindings: [D::Binding<'r>; N],
    samplers: X,
    _kernel: PhantomData<fn() -> K>,
}

/// The call of a kernel with `S` sampler parameters (decision D64): [`Call`] with the sampler bindings of device `D`.
///
/// ```
/// # use gust::*;
/// # use core::{marker::PhantomData, time::Duration};
/// # struct Dev;
/// # struct Done;
/// # impl Job for Done {
/// #     type Error = ();
/// #     fn status(&self) -> Result<JobStatus, ()> { Ok(JobStatus::Complete) }
/// #     fn wait_timeout(&self, _: Duration) -> Result<JobStatus, ()> { Ok(JobStatus::Complete) }
/// #     fn wait(&self) -> Result<(), ()> { Ok(()) }
/// # }
/// # impl Device for Dev {
/// #     type Error = ();
/// #     type Dispatch<'r> = ();
/// #     type Job<'d> = Done where Self: 'd;
/// #     fn submit<'d, 'r>(&'d self, _: &[()]) -> Result<Done, ()> { Ok(Done) }
/// # }
/// # impl TypedDevice for Dev { type Binding<'r> = (); }
/// # struct Buf<K, T>(PhantomData<(K, T)>);
/// # impl<K: gust::kind::ResourceKind, T: GpuPod> Resource for Buf<K, T> {
/// #     type Element = T;
/// #     type Device = Dev;
/// #     type Kind = K;
/// #     fn bind<'r>(&'r self, _: Access, _: LengthRule) {}
/// # }
/// # const fn p(name: &'static str, access: Access) -> ParameterDescriptor {
/// #     ParameterDescriptor { name, rust_type: "f32", kind: ParameterKind::Storage, access, resource_layout: None, binding: None }
/// # }
/// # struct Probe;
/// # impl Kernel for Probe {
/// #     const DESCRIPTOR: KernelDescriptor = KernelDescriptor::new("m", "probe", "m_probe", [1, 1, 1], &[p("a", Access::ReadOnly), p("b", Access::ReadWrite)], "");
/// # }
/// # fn call<'r, R0, R1>(n: u32, a: impl Into<Arg<'r, R0>>, b: impl Into<Arg<'r, R1>>) -> Call<'r, Dev, Probe, 2>
/// # where
/// #     R0: Resource<Element = f32, Device = Dev, Kind = gust::kind::Storage> + 'r,
/// #     R1: Resource<Element = f32, Device = Dev, Kind = gust::kind::Storage> + 'r,
/// # {
/// #     Call::new(n, [a.into().bind(Access::ReadOnly), b.into().bind(Access::ReadWrite)])
/// # }
/// # impl SamplerDevice for Dev { type SamplerBinding<'r> = (); }
/// # struct Smp;
/// # impl SamplerArg for Smp {
/// #     type Device = Dev;
/// #     fn bind(&self) {}
/// # }
/// # struct Sampled;
/// # impl Kernel for Sampled {
/// #     const DESCRIPTOR: KernelDescriptor = KernelDescriptor::new("m", "sampled", "m_sampled", [1, 1, 1], &[
/// #         p("a", Access::ReadOnly),
/// #         ParameterDescriptor { name: "s", rust_type: "Sampler", kind: ParameterKind::Sampler, access: Access::ReadOnly, resource_layout: None, binding: None },
/// #     ], "");
/// # }
/// // `Sampled` has one storage parameter and one sampler parameter: `N = 1`, `S = 1`.
/// let a = Buf::<gust::kind::Storage, f32>(PhantomData);
/// let call: SampledCall<'_, Dev, Sampled, 1, 1> =
///     Call::new_with_samplers(4, [Arg::from(&a).bind(Access::ReadOnly)], [Smp.bind()]);
/// assert_eq!(call.samplers().len(), 1);
/// ```
pub type SampledCall<'r, D, K, const N: usize, const S: usize> =
    Call<'r, D, K, N, [<D as SamplerDevice>::SamplerBinding<'r>; S]>;

impl<'r, D: TypedDevice + ?Sized, K: Kernel, const N: usize> Call<'r, D, K, N> {
    /// Build the call of kernel `K`: `bindings` are its storage and uniform parameters in declaration order.
    ///
    /// The descriptor is `K::DESCRIPTOR`, so the public metadata cannot disagree with the kernel type, and `N` must
    /// equal the number of `Storage` plus `Uniform` parameters of that descriptor. A mismatch is a compile error
    /// when the call is instantiated (a failed constant assertion). That is after monomorphisation: `cargo check`,
    /// clippy and rust-analyzer do not report it, and it never fires for a `call` nothing uses. This is a backstop;
    /// the `#[gpu_module]` macro also emits a non-generic `const _: () = assert!(..)` per kernel. The count is the only
    /// property of `bindings` that is checked here: order, access, element and device are the generated code's
    /// and the backend's business.
    ///
    /// ```compile_fail
    /// # use gust::*;
    /// # use core::time::Duration;
    /// # struct Dev;
    /// # struct Done;
    /// # impl Job for Done {
    /// #     type Error = ();
    /// #     fn status(&self) -> Result<JobStatus, ()> { Ok(JobStatus::Complete) }
    /// #     fn wait_timeout(&self, _: Duration) -> Result<JobStatus, ()> { Ok(JobStatus::Complete) }
    /// #     fn wait(&self) -> Result<(), ()> { Ok(()) }
    /// # }
    /// # impl Device for Dev {
    /// #     type Error = ();
    /// #     type Dispatch<'r> = ();
    /// #     type Job<'d> = Done where Self: 'd;
    /// #     fn submit<'d, 'r>(&'d self, _: &[()]) -> Result<Done, ()> { Ok(Done) }
    /// # }
    /// # impl TypedDevice for Dev { type Binding<'r> = (); }
    /// # const fn p(name: &'static str, access: Access) -> ParameterDescriptor {
    /// #     ParameterDescriptor { name, rust_type: "f32", kind: ParameterKind::Storage, access, resource_layout: None, binding: None }
    /// # }
    /// # struct Probe;
    /// # impl Kernel for Probe {
    /// #     const DESCRIPTOR: KernelDescriptor = KernelDescriptor::new("m", "probe", "m_probe", [1, 1, 1], &[p("a", Access::ReadOnly), p("b", Access::ReadWrite)], "");
    /// # }
    /// # fn build<const N: usize>() -> Call<'static, Dev, Probe, N> {
    /// #     Call::new(1, [(); N])
    /// # }
    /// // `Probe` has two storage parameters, the call claims three.
    /// let _ = build::<3>();
    /// ```
    ///
    /// The control differs in exactly one place (the count):
    ///
    /// ```
    /// # use gust::*;
    /// # use core::time::Duration;
    /// # struct Dev;
    /// # struct Done;
    /// # impl Job for Done {
    /// #     type Error = ();
    /// #     fn status(&self) -> Result<JobStatus, ()> { Ok(JobStatus::Complete) }
    /// #     fn wait_timeout(&self, _: Duration) -> Result<JobStatus, ()> { Ok(JobStatus::Complete) }
    /// #     fn wait(&self) -> Result<(), ()> { Ok(()) }
    /// # }
    /// # impl Device for Dev {
    /// #     type Error = ();
    /// #     type Dispatch<'r> = ();
    /// #     type Job<'d> = Done where Self: 'd;
    /// #     fn submit<'d, 'r>(&'d self, _: &[()]) -> Result<Done, ()> { Ok(Done) }
    /// # }
    /// # impl TypedDevice for Dev { type Binding<'r> = (); }
    /// # const fn p(name: &'static str, access: Access) -> ParameterDescriptor {
    /// #     ParameterDescriptor { name, rust_type: "f32", kind: ParameterKind::Storage, access, resource_layout: None, binding: None }
    /// # }
    /// # struct Probe;
    /// # impl Kernel for Probe {
    /// #     const DESCRIPTOR: KernelDescriptor = KernelDescriptor::new("m", "probe", "m_probe", [1, 1, 1], &[p("a", Access::ReadOnly), p("b", Access::ReadWrite)], "");
    /// # }
    /// # fn build<const N: usize>() -> Call<'static, Dev, Probe, N> {
    /// #     Call::new(1, [(); N])
    /// # }
    /// let call = build::<2>();
    /// assert_eq!(call.kernel().name, "probe");
    /// ```
    ///
    /// A uniform parameter counts: a kernel with one storage and one uniform parameter takes `N = 2`, and `N = 1`
    /// (the storage count alone) does not compile.
    ///
    /// ```compile_fail,E0080
    /// # use gust::*;
    /// # use core::time::Duration;
    /// # struct Dev;
    /// # struct Done;
    /// # impl Job for Done {
    /// #     type Error = ();
    /// #     fn status(&self) -> Result<JobStatus, ()> { Ok(JobStatus::Complete) }
    /// #     fn wait_timeout(&self, _: Duration) -> Result<JobStatus, ()> { Ok(JobStatus::Complete) }
    /// #     fn wait(&self) -> Result<(), ()> { Ok(()) }
    /// # }
    /// # impl Device for Dev {
    /// #     type Error = ();
    /// #     type Dispatch<'r> = ();
    /// #     type Job<'d> = Done where Self: 'd;
    /// #     fn submit<'d, 'r>(&'d self, _: &[()]) -> Result<Done, ()> { Ok(Done) }
    /// # }
    /// # impl TypedDevice for Dev { type Binding<'r> = (); }
    /// # const fn p(name: &'static str, kind: ParameterKind) -> ParameterDescriptor {
    /// #     ParameterDescriptor { name, rust_type: "f32", kind, access: Access::ReadOnly, resource_layout: None, binding: None }
    /// # }
    /// # struct Probe;
    /// # impl Kernel for Probe {
    /// #     const DESCRIPTOR: KernelDescriptor = KernelDescriptor::new("m", "probe", "m_probe", [1, 1, 1], &[p("a", ParameterKind::Storage), p("u", ParameterKind::Uniform)], "");
    /// # }
    /// # fn build<const N: usize>() -> Call<'static, Dev, Probe, N> {
    /// #     Call::new(1, [(); N])
    /// # }
    /// let _ = build::<1>();
    /// ```
    ///
    /// The control differs in exactly one place (the count):
    ///
    /// ```
    /// # use gust::*;
    /// # use core::time::Duration;
    /// # struct Dev;
    /// # struct Done;
    /// # impl Job for Done {
    /// #     type Error = ();
    /// #     fn status(&self) -> Result<JobStatus, ()> { Ok(JobStatus::Complete) }
    /// #     fn wait_timeout(&self, _: Duration) -> Result<JobStatus, ()> { Ok(JobStatus::Complete) }
    /// #     fn wait(&self) -> Result<(), ()> { Ok(()) }
    /// # }
    /// # impl Device for Dev {
    /// #     type Error = ();
    /// #     type Dispatch<'r> = ();
    /// #     type Job<'d> = Done where Self: 'd;
    /// #     fn submit<'d, 'r>(&'d self, _: &[()]) -> Result<Done, ()> { Ok(Done) }
    /// # }
    /// # impl TypedDevice for Dev { type Binding<'r> = (); }
    /// # const fn p(name: &'static str, kind: ParameterKind) -> ParameterDescriptor {
    /// #     ParameterDescriptor { name, rust_type: "f32", kind, access: Access::ReadOnly, resource_layout: None, binding: None }
    /// # }
    /// # struct Probe;
    /// # impl Kernel for Probe {
    /// #     const DESCRIPTOR: KernelDescriptor = KernelDescriptor::new("m", "probe", "m_probe", [1, 1, 1], &[p("a", ParameterKind::Storage), p("u", ParameterKind::Uniform)], "");
    /// # }
    /// # fn build<const N: usize>() -> Call<'static, Dev, Probe, N> {
    /// #     Call::new(1, [(); N])
    /// # }
    /// let call = build::<2>();
    /// assert_eq!(call.kernel().storage_parameter_count(), 1);
    /// assert_eq!(call.kernel().uniform_parameter_count(), 1);
    /// ```
    pub const fn new(element_count: u32, bindings: [D::Binding<'r>; N]) -> Self {
        Self::new_extent(Extent::linear(element_count), bindings)
    }

    /// [`Call::new`] over an [`Extent`] instead of an element count (slice m7.d): `Call::new(n, ..)` is
    /// `Call::new_extent(Extent::linear(n), ..)`.
    pub const fn new_extent(extent: Extent, bindings: [D::Binding<'r>; N]) -> Self {
        let () = Described::<K, N, 0>::BOUND_PARAMETERS_MATCH;
        Self {
            kernel: Described::<K, N, 0>::DESCRIPTOR,
            extent,
            bindings,
            samplers: (),
            _kernel: PhantomData,
        }
    }
}

impl<'r, D: SamplerDevice + ?Sized, K: Kernel, const N: usize, const S: usize>
    Call<'r, D, K, N, [D::SamplerBinding<'r>; S]>
{
    /// [`Call::new`] for a kernel with `S` sampler parameters (decision D64): `bindings` are its storage, uniform and
    /// texture parameters in declaration order, `samplers` its sampler parameters in declaration order.
    ///
    /// The descriptor is `K::DESCRIPTOR`; `N` must equal its storage, uniform and texture parameters and `S` its
    /// sampler parameters, checked by a constant assertion when the call is instantiated, like [`Call::new`]. A kernel
    /// with a sampler cannot be built by [`Call::new`], which asserts it has none.
    pub const fn new_with_samplers(
        element_count: u32,
        bindings: [D::Binding<'r>; N],
        samplers: [D::SamplerBinding<'r>; S],
    ) -> Self {
        Self::new_extent_with_samplers(Extent::linear(element_count), bindings, samplers)
    }

    /// [`SampledCall::new_with_samplers`] over an [`Extent`].
    pub const fn new_extent_with_samplers(
        extent: Extent,
        bindings: [D::Binding<'r>; N],
        samplers: [D::SamplerBinding<'r>; S],
    ) -> Self {
        let () = Described::<K, N, S>::BOUND_PARAMETERS_MATCH;
        Self {
            kernel: Described::<K, N, S>::DESCRIPTOR,
            extent,
            bindings,
            samplers,
            _kernel: PhantomData,
        }
    }
}

impl<'r, D: TypedDevice + ?Sized, K: Kernel, const N: usize, X> Call<'r, D, K, N, X> {
    /// The descriptor of `K`.
    pub const fn kernel(&self) -> &'static KernelDescriptor {
        self.kernel
    }

    /// The invocations along x (before rounding up to whole workgroups): the element count of a one-dimensional
    /// call. For a call made with [`Call::new_extent`] this is the x axis only; [`Call::extent`] is the whole. Do not
    /// size a buffer from it for a multi-dimensional call: the length of a shared buffer is
    /// `call.extent().checked_total()`, the product of the three axes.
    pub const fn element_count(&self) -> u32 {
        self.extent.x
    }

    /// The invocations the call covers along the three axes (before rounding up to whole workgroups).
    pub const fn extent(&self) -> Extent {
        self.extent
    }

    /// One binding per storage, uniform or texture parameter, in declaration order.
    pub const fn bindings(&self) -> &[D::Binding<'r>; N] {
        &self.bindings
    }

    /// The sampler bindings, one per sampler parameter in declaration order: `()` for a kernel with none.
    pub const fn samplers(&self) -> &X {
        &self.samplers
    }
}

impl<'r, D: TypedDevice + ?Sized, K: Kernel, const N: usize, X: fmt::Debug> fmt::Debug
    for Call<'r, D, K, N, X>
where
    D::Binding<'r>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut shown = f.debug_struct("Call");
        shown
            .field("kernel", &self.kernel.name)
            .field("extent", &self.extent)
            .field("bindings", &self.bindings);
        // A call with no sampler keeps the output it had before textures.
        if size_of::<X>() != 0 {
            shown.field("samplers", &self.samplers);
        }
        shown.finish()
    }
}

#[cfg(test)]
#[forbid(unsafe_code)]
mod tests;
