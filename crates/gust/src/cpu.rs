//! The CPU runtime: it runs a `#[gpu_module]` kernel's Rust shadow body on the CPU. It is the runtime of the `cpu`
//! target (D21, D51) and the engine of the CPU twin (D22).
//!
//! For each kernel with a typed call the macro emits an `impl Run<Kernel, N> for CpuDevice` that calls the shadow body
//! once per invocation, and two kinds of build contain it:
//!
//! - **The `cpu` target** (`GUST_PROFILE=cpu`, D51): the impl is emitted in every build, uses no artifact, and the
//!   build holds no GPU runtime. This is a production build.
//! - **The twin** (D22): in a test build (`cfg(test)` of the crate that defines the kernel) or under `--cfg gust_dual`
//!   the impl is emitted beside the GPU path, and tests compare the GPU against it.
//!
//! `#[kernel(cpu = "unsupported")]` opts a kernel out of both. The tests of this module and of `dispatch` write the same
//! impl by hand for their own kernels. The module holds everything such an impl needs, so the emitted code contains no
//! downcast: `validate`, `read`, `write`, `invocations` and `FromGlobalId` (all `#[doc(hidden)]` macro support). In
//! both builds the kernel body is the Rust shadow body as written, executed one invocation after another; the one
//! exception is the generated map kernel of the `cpu` target (`#[gpu_fn]` on a free function), which splits its output
//! over threads (`cpu::parallel`, macro support).
//!
//! A [`CpuDevice`] hands out [`CpuBuffer`]s; the typed `call`/`dispatch` functions of a kernel take them like the
//! buffers of any other backend:
//!
//! ```text
//! let device = gust::cpu::CpuDevice::new();
//! let input = device.buffer(&[1.0f32, 2.0, 3.0]);
//! let output = device.buffer(&[0.0f32; 3]);
//! my_kernel::scale::dispatch(&device, 3, &input, &output)?;
//! assert_eq!(output.read(), [2.0, 4.0, 6.0]);
//! ```
//!
//! Everything is safe Rust (`RefCell` borrows only). The work finishes inside `submit_call`, so the job is already
//! complete when it is returned.
//!
//! # Where the twin and the GPU differ
//!
//! The twin executes the shadow body with Rust semantics, compiled in the crate that defines the kernel: integer
//! overflow panics when that crate (the one that contains the body) has `overflow-checks` and wraps when it has not
//! (the macro `overflow_checks!()` tells which for the crate where it is written; the function [`overflow_checks()`] answers for `gust` itself),
//! division by zero panics, and floating-point results are rustc's, which the GPU may round differently.
//! Edge cases are documented limitations, never matched (D39); see `docs/SEMANTICS.md` for the contract and the
//! known-mismatch ledger.
#![forbid(unsafe_code)]

use core::any::Any;
use core::cell::{Ref, RefCell, RefMut};
use core::convert::Infallible;
use core::fmt;
use core::hint::black_box;
use core::time::Duration;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::texture::TextureUse;
use crate::{
    Access, BindingKind, Call, Device, Extent, GpuPod, Invocation, Job, JobStatus, Kernel,
    KernelDescriptor, LengthRule, ParameterKind, Resource, ResourceLayout, SamplerSet, TypeLayout,
    TypeLayoutKind, TypedDevice, UVec3, kind,
};

static NEXT_DEVICE: AtomicU32 = AtomicU32::new(1);

/// A CPU device instance; a [`CpuBuffer`] belongs to the instance that created it.
///
/// Two instances are different devices even though they share a type: a call that mixes their buffers is rejected
/// with [`Error::WrongDevice`]. Instance numbers come from a process-wide counter and wrap after 2^32 - 1 devices.
///
/// ```
/// use gust::cpu::CpuDevice;
///
/// let device = CpuDevice::new();
/// let buffer = device.buffer(&[1.0f32, 2.0, 3.0]);
/// assert_eq!(buffer.read(), [1.0, 2.0, 3.0]);
/// // Another instance is another device.
/// assert_ne!(device, CpuDevice::new());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuDevice {
    id: u32,
    /// Whether batches built on this device take the fused kernel of a fused pair (tests only; see `fusing`). It is part
    /// of the derived equality: a `fusing()` copy of a device is not equal to the device it came from, and no code
    /// compares devices for identity except the buffers' owner check, which reads `id`.
    fuses: bool,
}

impl CpuDevice {
    /// A new device instance with a fresh identity.
    pub fn new() -> Self {
        Self {
            id: NEXT_DEVICE.fetch_add(1, Ordering::Relaxed),
            fuses: false,
        }
    }

    /// The same device, but a batch built on it runs the fused kernel of a fused pair on the CPU twin instead of
    /// the two stages as written, so that a test can compare the fused kernel's twin with its members. Not a
    /// user option: the twin otherwise keeps every stage as written. Macro and test support.
    #[doc(hidden)]
    #[must_use]
    pub const fn fusing(mut self) -> Self {
        self.fuses = true;
        self
    }

    /// A buffer of this device holding a copy of `values`.
    pub fn buffer<T: GpuPod>(&self, values: &[T]) -> CpuBuffer<T> {
        CpuBuffer {
            owner: self.id,
            cells: RefCell::new(values.to_vec()),
        }
    }

    /// A buffer of this device that takes `values` over without a copy (the zeroed output of a map call).
    pub(crate) fn buffer_from_vec<T: GpuPod>(&self, values: Vec<T>) -> CpuBuffer<T> {
        CpuBuffer {
            owner: self.id,
            cells: RefCell::new(values),
        }
    }

    /// A uniform of this device holding `value`.
    ///
    /// `T` follows the rule of `gust_wgpu::HeadlessDevice::create_uniform`: a padding-free `Std140V1` type with
    /// Rust's size and alignment. Anything else is [`Error::InvalidUniformType`] with the same wording, so a program
    /// that the GPU refuses is refused here too. The descriptor's `Std140V1` layout of the parameter is compared
    /// with `T::LAYOUT` at submit, as for a buffer.
    pub fn uniform<T: GpuPod>(&self, value: T) -> Result<CpuUniform<T>, Error> {
        if let Some(reason) = uniform_type_refusal(T::LAYOUT, size_of::<T>(), align_of::<T>()) {
            return Err(Error::InvalidUniformType {
                type_name: T::LAYOUT.name,
                reason,
            });
        }
        Ok(CpuUniform {
            owner: self.id,
            cell: UniformCell(RefCell::new(value)),
        })
    }
}

/// Whether `layout` has no padding byte anywhere (the rule of `gust_wgpu`'s `padding_free`).
const fn padding_free(layout: TypeLayout) -> bool {
    match layout.kind {
        TypeLayoutKind::Scalar(_) | TypeLayoutKind::Vector { .. } => true,
        TypeLayoutKind::Matrix {
            rows,
            cols,
            column_stride,
            ..
        } => column_stride == rows * 4 && column_stride * cols == layout.size,
        TypeLayoutKind::Struct(fields) => {
            let mut sum = 0_u32;
            let mut index = 0;
            while index < fields.len() {
                let field = fields[index].ty;
                let Some(next) = sum.checked_add(field.size) else {
                    return false;
                };
                if !padding_free(field) {
                    return false;
                }
                sum = next;
                index += 1;
            }
            sum == layout.size
        }
        // Elements back to back: padding-free when the element is, its stride is its size (the array rule does not
        // rely on another file's check) and the sizes add up.
        TypeLayoutKind::Array { element, count } => {
            if element.stride != element.size || !padding_free(*element) {
                return false;
            }
            match element.size.checked_mul(count) {
                Some(total) => total == layout.size,
                None => false,
            }
        }
    }
}

/// Why a type of `layout`, `rust_size` and `rust_align` cannot be a uniform, or `None` when it can. The wording is
/// `gust_wgpu::check_uniform_type`'s, which the GPU backend applies in `create_uniform`.
fn uniform_type_refusal(
    layout: TypeLayout,
    rust_size: usize,
    rust_align: usize,
) -> Option<&'static str> {
    if !layout.is_std140_v1() {
        return Some(
            "its layout is not Std140V1 (a constant buffer takes scalars, 2- and 4-wide vectors, 4x4 matrices and \
             structs of them, each struct rounded up to 16 bytes; 3-wide vectors and 2x2 matrices do not qualify)",
        );
    }
    if layout.size as usize != rust_size || layout.alignment as usize != rust_align {
        return Some(
            "its Std140V1 size or alignment differs from the Rust type's; a struct is rounded up to 16 bytes in a \
             constant buffer, so add explicit padding fields (and `repr(C, align(16))` if needed) until the Rust size \
             is the Std140V1 size",
        );
    }
    if !padding_free(layout) {
        return Some(
            "it has padding bytes, which Rust leaves uninitialised; add explicit padding fields so that the fields \
             fill the whole struct (a Std140V1 struct is rounded up to 16 bytes)",
        );
    }
    None
}

impl Default for CpuDevice {
    fn default() -> Self {
        Self::new()
    }
}

/// What the erased binding points at: the cell, its element type and its current length.
trait CpuData {
    fn as_any(&self) -> &dyn Any;
    /// The length right now (a uniform holds one value, a texture `width * height` texels); `None` while the cell is
    /// mutably borrowed outside this call.
    fn current_len(&self) -> Option<usize>;
    /// The uses a texture was created with; `None` for anything that is not a texture.
    fn texture_uses(&self) -> Option<TextureUse> {
        None
    }
}

/// The cell of a [`CpuUniform`]: its own type, so that it cannot be mistaken for the cell of a buffer.
struct UniformCell<T>(RefCell<T>);

impl<T: GpuPod> CpuData for UniformCell<T> {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn current_len(&self) -> Option<usize> {
        self.0.try_borrow().ok().map(|_| 1)
    }
}

impl<T: GpuPod> CpuData for RefCell<Vec<T>> {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn current_len(&self) -> Option<usize> {
        self.try_borrow().ok().map(|values| values.len())
    }
}

/// A typed buffer of one [`CpuDevice`].
///
/// ```
/// use gust::cpu::{CpuDevice, Error};
///
/// let device = CpuDevice::new();
/// let buffer = device.buffer(&[1u32, 2, 3]);
/// assert_eq!(buffer.len(), 3);
/// buffer.write(&[4, 5, 6])?;
/// assert_eq!(buffer.read(), [4, 5, 6]);
/// // The length cannot change, and a refused write leaves the contents alone.
/// assert!(matches!(buffer.write(&[7]), Err(Error::BufferLength { .. })));
/// assert_eq!(buffer.read(), [4, 5, 6]);
/// # Ok::<(), Error>(())
/// ```
#[derive(Debug)]
pub struct CpuBuffer<T: GpuPod> {
    owner: u32,
    cells: RefCell<Vec<T>>,
}

impl<T: GpuPod> CpuBuffer<T> {
    /// A copy of the current contents.
    ///
    /// # Panics
    ///
    /// If the buffer is mutably borrowed, which only a running kernel call does; use it between calls.
    pub fn read(&self) -> Vec<T> {
        self.cells.borrow().clone()
    }

    /// Replace the contents; the length must not change ([`Error::BufferLength`] otherwise, naming `values`). The
    /// buffer is untouched on an error, and [`Error::Borrowed`] is returned when it is borrowed elsewhere.
    pub fn write(&self, values: &[T]) -> Result<(), Error> {
        let mut cells = self.cells.try_borrow_mut().map_err(|_| Error::Borrowed {
            parameter: "values",
        })?;
        if cells.len() != values.len() {
            return Err(Error::BufferLength {
                parameter: "values",
                expected: cells.len(),
                actual: values.len(),
            });
        }
        cells.copy_from_slice(values);
        Ok(())
    }

    /// The number of elements.
    ///
    /// # Panics
    ///
    /// If the buffer is mutably borrowed, as for [`CpuBuffer::read`].
    pub fn len(&self) -> usize {
        self.cells.borrow().len()
    }

    /// Whether the buffer holds no element.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The cell itself, for tests that borrow it from outside a call.
    #[cfg(test)]
    pub(crate) fn cells(&self) -> &RefCell<Vec<T>> {
        &self.cells
    }
}

/// A typed uniform of one [`CpuDevice`]: one value that a kernel reads by copy.
///
/// The counterpart of `gust_wgpu::GpuUniform`: it is a [`Resource`] of kind [`kind::Uniform`], so a call takes it where
/// a kernel has a `Uniform<T>` parameter and rejects it where the kernel has a buffer. It has no element count, so it
/// is bound with an independent length whatever the argument says.
///
/// ```
/// use gust::cpu::{CpuDevice, Error};
/// use gust::math::Vec4;
///
/// let device = CpuDevice::new();
/// // A uniform type is padding-free and a multiple of 16 bytes: a four-wide vector qualifies.
/// let uniform = device.uniform(Vec4::new(1.0, 2.0, 3.0, 4.0))?;
/// assert_eq!(uniform.read().w, 4.0);
/// uniform.write(Vec4::splat(9.0))?;
/// assert_eq!(uniform.read().x, 9.0);
/// # Ok::<(), Error>(())
/// ```
pub struct CpuUniform<T: GpuPod> {
    owner: u32,
    cell: UniformCell<T>,
}

impl<T: GpuPod> CpuUniform<T> {
    /// A copy of the current value.
    ///
    /// The cell is borrowed mutably only inside [`write`](Self::write), which returns before anything else can run,
    /// and a kernel call copies the value under a shared borrow, so this does not panic.
    pub fn read(&self) -> T {
        *self.cell.0.borrow()
    }

    /// Replace the value. [`Error::Borrowed`] (naming `value`) when it is borrowed elsewhere; untouched then.
    pub fn write(&self, value: T) -> Result<(), Error> {
        *self
            .cell
            .0
            .try_borrow_mut()
            .map_err(|_| Error::Borrowed { parameter: "value" })? = value;
        Ok(())
    }

    /// The cell itself, for tests that borrow it from outside a call.
    #[cfg(test)]
    pub(crate) fn cell(&self) -> &RefCell<T> {
        &self.cell.0
    }
}

impl<T: GpuPod + fmt::Debug> fmt::Debug for CpuUniform<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CpuUniform")
            .field("owner", &self.owner)
            .field("value", &self.cell.0)
            .finish()
    }
}

/// Erased view of one bound [`CpuBuffer`] or [`CpuUniform`]. It records no length: the backend measures it at submit.
///
/// `Resource::bind` makes one; a typed call does that for you:
///
/// ```
/// use gust::cpu::CpuDevice;
/// use gust::{Access, LengthRule, Resource};
///
/// let device = CpuDevice::new();
/// let buffer = device.buffer(&[1u32, 2, 3]);
/// let binding = buffer.bind(Access::ReadOnly, LengthRule::Shared);
/// assert!(format!("{binding:?}").starts_with("CpuBinding"));
/// ```
#[derive(Clone, Copy)]
pub struct CpuBinding<'r> {
    data: &'r dyn CpuData,
    access: Access,
    length: LengthRule,
    layout: TypeLayout,
    owner: u32,
    kind: BindingKind,
}

impl fmt::Debug for CpuBinding<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CpuBinding")
            .field("kind", &self.kind)
            .field("access", &self.access)
            .field("length", &self.length)
            .field("layout", &self.layout)
            .field("owner", &self.owner)
            .finish_non_exhaustive()
    }
}

/// A completed CPU submission: CPU work finishes inside `submit_call`, so there is nothing left to wait for.
///
/// ```
/// use gust::cpu::CpuDevice;
/// use gust::{Device, Job, JobStatus};
///
/// let device = CpuDevice::new();
/// // An empty batch is the one thing the erased `submit` takes; a typed call returns the same kind of job.
/// let job = device.submit(&[])?;
/// assert_eq!(job.status()?, JobStatus::Complete);
/// job.wait()?;
/// # Ok::<(), gust::cpu::Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct CpuJob {
    _complete: (),
}

impl CpuJob {
    /// A job that has already finished. Macro support.
    #[doc(hidden)]
    pub const fn complete() -> Self {
        Self { _complete: () }
    }
}

impl Job for CpuJob {
    type Error = Error;

    fn status(&self) -> Result<JobStatus, Error> {
        Ok(JobStatus::Complete)
    }

    fn wait_timeout(&self, _timeout: Duration) -> Result<JobStatus, Error> {
        Ok(JobStatus::Complete)
    }

    fn wait(&self) -> Result<(), Error> {
        Ok(())
    }
}

/// Why a CPU call was rejected. The wording follows `gust_wgpu::Error` where the cases are shared.
///
/// ```
/// use gust::cpu::{CpuDevice, Error};
///
/// let buffer = CpuDevice::new().buffer(&[1u32, 2]);
/// let error = buffer.write(&[1, 2, 3]).unwrap_err();
/// match &error {
///     Error::BufferLength { expected, actual, .. } => assert_eq!((*expected, *actual), (2, 3)),
///     // The enum is `#[non_exhaustive]`: a match outside this crate needs a wildcard arm.
///     other => panic!("unexpected error: {other}"),
/// }
/// println!("{error}");
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The binding's kind (storage buffer, uniform or texture) is not the one the descriptor declares for the parameter.
    BindingKind {
        /// The kernel parameter.
        parameter: &'static str,
        /// The kind the descriptor declares.
        expected: BindingKind,
        /// The kind the binding carries.
        actual: BindingKind,
    },
    /// A uniform parameter's resource layout is not `Std140V1` of an element that satisfies it; the counterpart of
    /// `gust_wgpu::Error::InvalidResourceLayout` for a uniform.
    InvalidResourceLayout {
        /// The kernel parameter.
        parameter: &'static str,
    },
    /// [`CpuDevice::uniform`] refused the type: it is not a padding-free `Std140V1` type. `reason` names what is
    /// wrong and the fix; the wording is `gust_wgpu::Error::InvalidUniformType`'s.
    InvalidUniformType {
        /// The type's layout name.
        type_name: &'static str,
        /// What is wrong with it.
        reason: &'static str,
    },
    /// The binding's element layout (or type) is not the parameter's.
    ElementType {
        /// The kernel parameter.
        parameter: &'static str,
    },
    /// The binding's access is not the one the descriptor declares for the parameter.
    Access {
        /// The kernel parameter.
        parameter: &'static str,
        /// The access the descriptor declares.
        expected: Access,
        /// The access the binding carries.
        actual: Access,
    },
    /// The buffer, texture or sampler belongs to another device instance.
    WrongDevice {
        /// The kernel parameter.
        parameter: &'static str,
    },
    /// Two parameters are the same buffer and one of them is read-write.
    Aliased {
        /// The kernel, as `module::name`.
        kernel: String,
        /// The earlier parameter.
        first: &'static str,
        /// The later parameter.
        second: &'static str,
    },
    /// The buffer is borrowed by someone outside this call (not an alias within the call).
    Borrowed {
        /// The kernel parameter, or `values` for [`CpuBuffer::write`].
        parameter: &'static str,
    },
    /// A shared-length buffer does not hold exactly `element_count` elements.
    BufferLength {
        /// The kernel parameter, or `values` for [`CpuBuffer::write`].
        parameter: &'static str,
        /// The length required.
        expected: usize,
        /// The length found.
        actual: usize,
    },
    /// An independent-length buffer is empty while there is work to do.
    IndependentLengthEmpty {
        /// The kernel parameter.
        parameter: &'static str,
    },
    /// A workgroup size with a zero axis. The twin runs workgroups of any non-zero size in one, two or three
    /// dimensions (slice m7.d).
    UnsupportedWorkgroupSize {
        /// The kernel's workgroup size.
        size: [u32; 3],
    },
    /// A launch needs more than a limit of the CPU twin allows; the counterpart of `gust_wgpu::Error::DeviceLimit`.
    /// The only limit is `global_invocation_id` (a `u32` per axis): the extent with every axis rounded up to whole
    /// workgroups must not multiply to more than 2^32 invocations ([`crate::Extent::MAX_INVOCATIONS`]), or ids would
    /// wrap and re-run real elements. A width that is not a power of two can exceed it below `u32::MAX` elements
    /// (192 wide, `u32::MAX` elements: 4294967424). A launch with a zero axis is not checked.
    DeviceLimit {
        /// The kernel, as `module::name`.
        kernel: String,
        /// The limit that is exceeded.
        limit: &'static str,
        /// What the launch needs.
        requested: u64,
        /// What the twin allows.
        maximum: u64,
    },
    /// `GUST_CPU_THREADS` is set to something other than a positive integer (slice m7.c). The parallel map reports
    /// the value instead of falling back to a default, so a typo cannot silently change the thread count.
    InvalidThreads {
        /// The value found (non-Unicode text is shown lossily).
        value: String,
    },
    /// The operating system could not start a worker thread for the parallel map (slice m7.c). Nothing is returned;
    /// set `GUST_CPU_THREADS=1` to run the map on the calling thread.
    ThreadSpawn {
        /// The operating system's message.
        message: String,
    },
    /// A texture parameter is bound to a texture that was not created for the use the kernel makes of it (slice mx.t1):
    /// a sampled parameter needs [`TextureUse::SAMPLED`], a storage one [`TextureUse::STORAGE`]. The counterpart of
    /// `gust_wgpu::Error::TextureUse`.
    TextureUse {
        /// The kernel parameter.
        parameter: &'static str,
        /// The use the parameter needs.
        required: TextureUse,
        /// The uses the texture has.
        actual: TextureUse,
    },
    /// [`CpuDevice::texture_2d`] was asked for a texture with a zero side, or one with more than `u32::MAX` texels.
    TextureSize {
        /// The width asked for.
        width: u32,
        /// The height asked for.
        height: u32,
    },
    /// [`CpuTexture2d::write`](texture::CpuTexture2d::write) got a slice that is not `width * height` texels long.
    TextureLength {
        /// The number of texels the texture has.
        expected: usize,
        /// The number of texels given.
        actual: usize,
    },
    /// A texel address outside the texture, from [`CpuTexture2d::load`](texture::CpuTexture2d::load) or `store`. A
    /// kernel's own `load` and `store` panic instead (KM-11).
    TextureCoordinate {
        /// The x asked for.
        x: u32,
        /// The y asked for.
        y: u32,
        /// The texture's width.
        width: u32,
        /// The texture's height.
        height: u32,
    },
    /// A `pixel` kernel was called over an extent with `y` or `z` other than 1 (slice mx.p1b, mx.p1a review N3). A
    /// `pixel` call is one-dimensional, so the same program fails on every backend: this is the counterpart of
    /// `gust_wgpu::Error::ShapeUnsupported` for an extent call.
    PixelExtent {
        /// The kernel, as `module::name`.
        kernel: String,
        /// The extent asked for.
        extent: [u32; 3],
    },
    /// A `pixel` kernel's output (a read-write storage parameter) was bound with an independent length. A `pixel`
    /// output is `Shared`, so its length is the call's element count; the counterpart of
    /// `gust_wgpu::Error::ShapeIndependentOutput`.
    PixelIndependentOutput {
        /// The kernel, as `module::name`.
        kernel: String,
        /// The output parameter.
        parameter: &'static str,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BindingKind {
                parameter,
                expected,
                actual,
            } => write!(
                f,
                "parameter `{parameter}` expects a {expected:?} binding, got a {actual:?} one"
            ),
            Self::InvalidResourceLayout { parameter } => write!(
                f,
                "parameter `{parameter}` requires a valid Std140V1 resource layout for a uniform"
            ),
            Self::InvalidUniformType { type_name, reason } => {
                write!(f, "`{type_name}` cannot be a uniform: {reason}")
            }
            Self::ElementType { parameter } => write!(
                f,
                "parameter `{parameter}` is bound to a buffer of another element type"
            ),
            Self::Access {
                parameter,
                expected,
                actual,
            } => write!(
                f,
                "parameter `{parameter}` expects {expected:?} access, got {actual:?}"
            ),
            Self::WrongDevice { parameter } => write!(
                f,
                "parameter `{parameter}` is a resource of another CPU device instance"
            ),
            Self::Aliased {
                kernel,
                first,
                second,
            } => write!(
                f,
                "parameters `{first}` and `{second}` of kernel `{kernel}` are the same buffer and at least one of them is written; a buffer may be bound twice only read-only (bind it once, or use separate buffers)"
            ),
            Self::Borrowed { parameter } => write!(
                f,
                "the resource `{parameter}` is borrowed outside this call"
            ),
            Self::BufferLength {
                parameter,
                expected,
                actual,
            } => write!(
                f,
                "parameter `{parameter}` expects {expected} elements, got {actual}"
            ),
            Self::IndependentLengthEmpty { parameter } => write!(
                f,
                "parameter `{parameter}` was bound with an independent length but the buffer is empty"
            ),
            Self::UnsupportedWorkgroupSize { size } => write!(
                f,
                "workgroup size {size:?} is not supported by the CPU twin (every axis must be non-zero)"
            ),
            Self::DeviceLimit {
                kernel,
                limit,
                requested,
                maximum,
            } => write!(
                f,
                "kernel `{kernel}` needs {requested} for `{limit}`, the limit is {maximum}; split the work into several dispatches"
            ),
            Self::InvalidThreads { value } => write!(
                f,
                "the environment variable `GUST_CPU_THREADS` must be a positive integer, got `{value}`"
            ),
            Self::ThreadSpawn { message } => write!(
                f,
                "could not start a worker thread for the parallel map ({message}); set GUST_CPU_THREADS=1 to run on the calling thread"
            ),
            Self::TextureUse {
                parameter,
                required,
                actual,
            } => write!(
                f,
                "parameter `{parameter}` needs a texture created with {required:?}, got one created with {actual:?}"
            ),
            Self::TextureSize { width, height } => write!(
                f,
                "a texture of {width}x{height} texels is not allowed: both sides must be non-zero and the texel count at most u32::MAX"
            ),
            Self::TextureLength { expected, actual } => write!(
                f,
                "the texture holds {expected} texels, {actual} were given"
            ),
            Self::TextureCoordinate {
                x,
                y,
                width,
                height,
            } => write!(
                f,
                "the texel ({x}, {y}) is outside the {width}x{height} texture"
            ),
            Self::PixelExtent { kernel, extent } => write!(
                f,
                "kernel `{kernel}` has the shape Pixel, which runs one-dimensional calls only; the extent {extent:?} has a y or z other than 1 (use `call`, not `call_extent`)"
            ),
            Self::PixelIndependentOutput { kernel, parameter } => write!(
                f,
                "output `{parameter}` of the pixel kernel `{kernel}` was bound with an independent length; a pixel output has exactly the call's element count (drop `Independent`)"
            ),
        }
    }
}

impl std::error::Error for Error {}

impl Device for CpuDevice {
    type Error = Error;
    /// There is no erased CPU dispatch in M3 (a CPU kernel runs through [`Run`](crate::Run) only), so this type
    /// cannot be constructed and `submit` can only receive an empty batch.
    type Dispatch<'r> = Infallible;
    type Job<'d> = CpuJob;

    fn submit(&self, _dispatches: &[Infallible]) -> Result<CpuJob, Error> {
        Ok(CpuJob::complete())
    }
}

impl TypedDevice for CpuDevice {
    type Binding<'r> = CpuBinding<'r>;
}

impl<T: GpuPod> Resource for CpuBuffer<T> {
    type Element = T;
    type Device = CpuDevice;
    type Kind = kind::Storage;

    // Never borrows the cell, so it cannot panic while the buffer is borrowed.
    fn bind<'r>(&'r self, access: Access, length: LengthRule) -> CpuBinding<'r> {
        CpuBinding {
            data: &self.cells,
            access,
            length,
            layout: T::LAYOUT,
            owner: self.owner,
            kind: BindingKind::Storage,
        }
    }
}

impl<T: GpuPod> Resource for CpuUniform<T> {
    type Element = T;
    type Device = CpuDevice;
    type Kind = kind::Uniform;

    // Never borrows the cell. A uniform has no element count, so the length rule is `Independent` whatever the
    // argument says (the rule would otherwise demand `element_count` elements of a single value).
    fn bind<'r>(&'r self, access: Access, _length: LengthRule) -> CpuBinding<'r> {
        CpuBinding {
            data: &self.cell,
            access,
            length: LengthRule::Independent,
            layout: T::LAYOUT,
            owner: self.owner,
            kind: BindingKind::Uniform,
        }
    }
}

/// The id range of a launch: `global_invocation_id` is a `u32` per axis, so at most 2^32 invocations
/// ([`Extent::MAX_INVOCATIONS`], the one rule of both backends).
const MAX_INVOCATIONS: u64 = Extent::MAX_INVOCATIONS;

/// Invocations of a launch: every axis of `extent` rounded up to whole workgroups of `size`, multiplied
/// ([`Extent::rounded_total`], in `u128`, so it cannot overflow). `size` has no zero axis: [`validate`] refuses one,
/// and [`invocations`] panics on it.
fn launch_invocations(size: [u32; 3], extent: Extent) -> u128 {
    extent
        .rounded_total(size)
        .expect("a workgroup size without a zero axis")
}

/// The backend contract once for every kernel: every binding against `call.kernel()`, then aliasing by identity, then
/// the launch limit. Nothing is borrowed for writing before this returns `Ok`, so a rejected call leaves every buffer
/// untouched.
///
/// The check order follows `gust_wgpu`'s `validate_persistent_dispatch` (workgroup shape, then per binding the
/// element layout, device, access and length, then aliasing in declaration order, then the launch limit), so a call
/// that is wrong in two ways reports the same cause on both backends. One difference: `Borrowed` (a buffer that is
/// borrowed outside the call; a GPU buffer cannot be) is reported after access and before length.
///
/// The call's sampler bindings (the `X` of a [`SampledCall`](crate::SampledCall); none for `()`) are checked here too,
/// after the resource bindings: a sampler of another device instance is [`Error::WrongDevice`] naming the kernel's
/// sampler parameter. A `Run` impl that validates through this function cannot skip that check.
///
/// Macro support.
#[doc(hidden)]
pub fn validate<K: Kernel, const N: usize, X>(
    device: &CpuDevice,
    call: &Call<'_, CpuDevice, K, N, X>,
) -> Result<(), Error>
where
    X: SamplerSet,
    X::Binding: texture::SamplerOwner,
{
    let kernel = call.kernel();
    let size = kernel.workgroup_size;
    if size.contains(&0) {
        return Err(Error::UnsupportedWorkgroupSize { size });
    }
    let extent = call.extent();
    // A `pixel` call is one-dimensional (Option S, slice mx.p1b): the refusal of `gust_wgpu`'s `validate_dispatch_extent`.
    let pixel = kernel.shape == crate::Shape::Pixel;
    if pixel && (extent.y != 1 || extent.z != 1) {
        return Err(Error::PixelExtent {
            kernel: kernel.qualified_name().to_string(),
            extent: extent.to_array(),
        });
    }
    let parameters: Vec<_> = kernel
        .parameters
        .iter()
        .filter(|parameter| BindingKind::of(parameter.kind).is_some())
        // The hidden debug buffer of a `GUST_DEBUG=1` kernel is the GPU host's, not an argument of a call.
        .filter(|parameter| {
            !matches!((kernel.debug, parameter.binding), (Some(debug), Some(binding)) if binding.binding == debug.binding)
        })
        .collect();
    // `Run<K, N>` makes a mismatch unreachable (`Call::new` asserts `N` equals the storage, uniform and texture
    // parameter count at compile time); a hand-built `Call` cannot differ either. The assertion documents that the zip
    // below is total. A sampler parameter is not one of them (`BindingKind::of` is `None` for it); the sampler
    // bindings are checked after the loop.
    debug_assert_eq!(parameters.len(), N);
    // A shared buffer holds exactly `x * y * z` elements. A product that overflows a `u64` or a `usize` is larger than
    // any buffer, so it saturates: the length check then fails for every buffer, as it must.
    let expected = extent
        .checked_total()
        .and_then(|total| usize::try_from(total).ok())
        .unwrap_or(usize::MAX);
    for (parameter, binding) in parameters.iter().zip(call.bindings().iter().copied()) {
        let name = parameter.name;
        // The kind comes first: the layout rule of a uniform differs from a buffer's, so everything after it assumes
        // the right kind of binding.
        if let Some(wanted) = BindingKind::of(parameter.kind)
            && binding.kind != wanted
        {
            return Err(Error::BindingKind {
                parameter: name,
                expected: wanted,
                actual: binding.kind,
            });
        }
        // A uniform is a constant buffer: its rule is `Std140V1` of an element that satisfies it (the check of
        // gust-wgpu's `validate_kernel`).
        if parameter.kind == ParameterKind::Uniform
            && !parameter.resource_layout.is_some_and(|layout| {
                layout.element.is_std140_v1() && layout == ResourceLayout::std140_v1(layout.element)
            })
        {
            return Err(Error::InvalidResourceLayout { parameter: name });
        }
        if Some(binding.layout) != parameter.resource_layout.map(|layout| layout.element) {
            return Err(Error::ElementType { parameter: name });
        }
        if binding.owner != device.id {
            return Err(Error::WrongDevice { parameter: name });
        }
        if binding.access != parameter.access {
            return Err(Error::Access {
                parameter: name,
                expected: parameter.access,
                actual: binding.access,
            });
        }
        // A `pixel` output is `Shared`: its length is the call's element count (the refusal of `gust_wgpu`).
        if pixel
            && parameter.kind == ParameterKind::Storage
            && parameter.access == Access::ReadWrite
            && binding.length == LengthRule::Independent
        {
            return Err(Error::PixelIndependentOutput {
                kernel: kernel.qualified_name().to_string(),
                parameter: name,
            });
        }
        // A texture must have been created for the use the kernel makes of it: a read-only parameter is a sampled
        // texture, a read-write one a storage texture (the descriptor's access is all a texture parameter has until
        // the texture layout of mx.t0b names the write-only form). A texture parameter with no access is malformed.
        if parameter.kind == ParameterKind::Texture {
            let required = match parameter.access {
                Access::ReadOnly => TextureUse::SAMPLED,
                Access::ReadWrite => TextureUse::STORAGE,
                Access::NotApplicable => {
                    return Err(Error::InvalidResourceLayout { parameter: name });
                }
            };
            let actual = binding.data.texture_uses().unwrap_or(TextureUse::NONE);
            if !actual.contains(required) {
                return Err(Error::TextureUse {
                    parameter: name,
                    required,
                    actual,
                });
            }
        }
        let len = binding
            .data
            .current_len()
            .ok_or(Error::Borrowed { parameter: name })?;
        // A uniform has no element count; its one value is never empty, so only the borrow above applies. A texture
        // has a width and a height instead, and no length rule either.
        match binding.length {
            _ if matches!(binding.kind, BindingKind::Uniform | BindingKind::Texture) => {}
            LengthRule::Shared if len != expected => {
                return Err(Error::BufferLength {
                    parameter: name,
                    expected,
                    actual: len,
                });
            }
            LengthRule::Independent if len == 0 && expected != 0 => {
                return Err(Error::IndependentLengthEmpty { parameter: name });
            }
            _ => {}
        }
    }
    // Each sampler binding belongs to this device instance, named by the kernel's sampler parameter in order.
    let sampler_parameters = kernel
        .parameters
        .iter()
        .filter(|parameter| parameter.kind == ParameterKind::Sampler);
    for (parameter, binding) in sampler_parameters.zip(call.samplers().sampler_bindings()) {
        if texture::SamplerOwner::owner(binding) != device.id {
            return Err(Error::WrongDevice {
                parameter: parameter.name,
            });
        }
    }
    // One buffer may be bound twice only when both bindings are read-only; the pair is named in declaration order.
    for (index, (first_parameter, first)) in parameters.iter().zip(call.bindings()).enumerate() {
        for (second_parameter, second) in parameters.iter().zip(call.bindings()).skip(index + 1) {
            let written = first.access == Access::ReadWrite || second.access == Access::ReadWrite;
            if written && core::ptr::addr_eq(first.data, second.data) {
                return Err(Error::Aliased {
                    kernel: kernel.qualified_name().to_string(),
                    first: first_parameter.name,
                    second: second_parameter.name,
                });
            }
        }
    }
    // The launch limit, after validation and not for an empty launch, as `check_launch` does on the GPU. The GPU
    // limits are the same invocation cap as here ([`Extent::MAX_INVOCATIONS`], at most and rounded up to whole
    // workgroups) and, for a launch the GPU host cannot cut into pieces (m11.g4b),
    // `max_compute_workgroups_per_dimension` (65535 by default) per axis; the twin's only limit is that cap.
    if !extent.is_empty() {
        // A `pixel` call covers at most `PIXEL_MAX_ELEMENTS` elements on every backend (Option S): the limit of
        // `gust_wgpu`'s `check_launch_limits`, named the same. Its workgroup size is `[1, 1, 1]` and means nothing.
        if pixel && extent.x > crate::PIXEL_MAX_ELEMENTS {
            return Err(Error::DeviceLimit {
                kernel: kernel.qualified_name().to_string(),
                limit: "pixel_max_elements",
                requested: u64::from(extent.x),
                maximum: u64::from(crate::PIXEL_MAX_ELEMENTS),
            });
        }
        let requested = launch_invocations(size, extent);
        if requested > u128::from(MAX_INVOCATIONS) {
            return Err(Error::DeviceLimit {
                kernel: kernel.qualified_name().to_string(),
                limit: "global_invocation_id",
                // Three rounded axes are below 2^96; the error carries a `u64`, so a launch beyond it saturates.
                requested: u64::try_from(requested).unwrap_or(u64::MAX),
                maximum: MAX_INVOCATIONS,
            });
        }
    }
    Ok(())
}

/// Borrow the bound buffer for reading as `Vec<T>`.
///
/// The element type is decided by `TypeId`, not by layout: two distinct types with one layout are different
/// element types here ([`Error::ElementType`]). The binding's access must be read-only ([`Error::Access`] otherwise,
/// checked after the element type): [`validate`] has already compared the binding's access with the descriptor's, so
/// this catches a call site that acquires a parameter in the wrong mode. This and [`write`] hold the only downcast of
/// the backend. Macro support.
#[doc(hidden)]
pub fn read<'b, T: GpuPod>(
    binding: CpuBinding<'b>,
    parameter: &'static str,
) -> Result<Ref<'b, Vec<T>>, Error> {
    require_kind(&binding, BindingKind::Storage, parameter)?;
    let cells = binding
        .data
        .as_any()
        .downcast_ref::<RefCell<Vec<T>>>()
        .ok_or(Error::ElementType { parameter })?;
    if binding.access != Access::ReadOnly {
        return Err(Error::Access {
            parameter,
            expected: Access::ReadOnly,
            actual: binding.access,
        });
    }
    cells
        .try_borrow()
        .map_err(|_| Error::Borrowed { parameter })
}

/// Borrow the bound buffer for writing as `Vec<T>`; the same rules as [`read`], with a read-write binding required.
/// Macro support.
#[doc(hidden)]
pub fn write<'b, T: GpuPod>(
    binding: CpuBinding<'b>,
    parameter: &'static str,
) -> Result<RefMut<'b, Vec<T>>, Error> {
    require_kind(&binding, BindingKind::Storage, parameter)?;
    let cells = binding
        .data
        .as_any()
        .downcast_ref::<RefCell<Vec<T>>>()
        .ok_or(Error::ElementType { parameter })?;
    if binding.access != Access::ReadWrite {
        return Err(Error::Access {
            parameter,
            expected: Access::ReadWrite,
            actual: binding.access,
        });
    }
    cells
        .try_borrow_mut()
        .map_err(|_| Error::Borrowed { parameter })
}

/// Read the bound uniform by copy.
///
/// The kind must be [`BindingKind::Uniform`] ([`Error::BindingKind`] otherwise, checked first), the value type is
/// decided by `TypeId` like [`read`] ([`Error::ElementType`]), the binding's access must be read-only
/// ([`Error::Access`]), and the uniform must not be mutably borrowed ([`Error::Borrowed`]). The shadow body receives
/// the copy as `Uniform(value)`, so it cannot write through it. Macro support.
#[doc(hidden)]
pub fn read_uniform<T: GpuPod>(
    binding: CpuBinding<'_>,
    parameter: &'static str,
) -> Result<T, Error> {
    require_kind(&binding, BindingKind::Uniform, parameter)?;
    let cell = binding
        .data
        .as_any()
        .downcast_ref::<UniformCell<T>>()
        .ok_or(Error::ElementType { parameter })?;
    if binding.access != Access::ReadOnly {
        return Err(Error::Access {
            parameter,
            expected: Access::ReadOnly,
            actual: binding.access,
        });
    }
    cell.0
        .try_borrow()
        .map(|value| *value)
        .map_err(|_| Error::Borrowed { parameter })
}

/// The binding must be of kind `wanted`.
fn require_kind(
    binding: &CpuBinding<'_>,
    wanted: BindingKind,
    parameter: &'static str,
) -> Result<(), Error> {
    if binding.kind == wanted {
        Ok(())
    } else {
        Err(Error::BindingKind {
            parameter,
            expected: wanted,
            actual: binding.kind,
        })
    }
}

/// Global invocation ids for whole workgroups, like the GPU: every axis of `extent` rounded up to a multiple of the
/// workgroup size along that axis, so shadow bodies must guard with `.len()` (or the extent) as GPU bodies do. The ids
/// run over `z`, then `y`, then `x` (x fastest), each axis from 0 below its rounded extent; the id of an invocation is
/// its `(x, y, z)`, so `LocalId` (`id % size`) and `GroupId` (`id / size`) are exact in two and three dimensions.
/// Macro support.
///
/// [`validate`] rejects a launch whose rounded-up total exceeds 2^32 ([`Error::DeviceLimit`]); this function is not
/// reachable with such a launch from a validated call. A direct caller who skips `validate` gets the first 2^32 ids
/// (the range is capped, a debug build also asserts), never a wrapped id that would re-run real elements.
#[doc(hidden)]
pub fn invocations(
    kernel: &KernelDescriptor,
    extent: Extent,
) -> impl Iterator<Item = UVec3> + use<> {
    let total = launch_invocations(kernel.workgroup_size, extent);
    debug_assert!(
        total <= u128::from(MAX_INVOCATIONS),
        "{total} invocations exceed the u32 id range; `validate` rejects this launch"
    );
    let [x, y, z] = extent
        .rounded_axes(kernel.workgroup_size)
        .expect("a workgroup size without a zero axis");
    // `u64` so that rounding up near `u32::MAX` cannot overflow, and the cap keeps every id below 2^32 (a width that
    // is not a power of two, 192, can round `u32::MAX` elements up past it, and `x as u32` would wrap).
    let total = u64::try_from(total.min(u128::from(MAX_INVOCATIONS))).unwrap_or(MAX_INVOCATIONS);
    if y == 1 && z == 1 {
        // One dimension, and the D51 CPU target: a plain range, no per-id work beyond the cast.
        Invocations::Linear(0..total)
    } else {
        Invocations::Grid {
            at: [0; 3],
            size: [x, y],
            remaining: total,
        }
    }
}

/// The ids of [`invocations`]: a plain range for a launch of one row, else a counter that carries from `x` into `y`
/// and `z` without dividing.
enum Invocations {
    Linear(std::ops::Range<u64>),
    Grid {
        /// The next id, `x` fastest.
        at: [u64; 3],
        /// The rounded extent along `x` and `y`; `z` ends the walk through `remaining`.
        size: [u64; 2],
        remaining: u64,
    },
}

impl Iterator for Invocations {
    type Item = UVec3;

    fn next(&mut self) -> Option<UVec3> {
        match self {
            Self::Linear(range) => range.next().map(|x| UVec3 {
                x: x as u32,
                y: 0,
                z: 0,
            }),
            Self::Grid {
                at,
                size,
                remaining,
            } => {
                if *remaining == 0 {
                    return None;
                }
                *remaining -= 1;
                let id = UVec3 {
                    x: at[0] as u32,
                    y: at[1] as u32,
                    z: at[2] as u32,
                };
                at[0] += 1;
                if at[0] == size[0] {
                    at[0] = 0;
                    at[1] += 1;
                    if at[1] == size[1] {
                        at[1] = 0;
                        at[2] += 1;
                    }
                }
                Some(id)
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let left = match self {
            Self::Linear(range) => range.end - range.start,
            Self::Grid { remaining, .. } => *remaining,
        };
        match usize::try_from(left) {
            Ok(left) => (left, Some(left)),
            Err(_) => (usize::MAX, None),
        }
    }
}

/// Builds the invocation parameter of a shadow body from the global invocation id. Macro support.
#[doc(hidden)]
pub trait FromGlobalId {
    /// The value of the kernel's invocation parameter for the invocation `id`.
    fn from_global_id(id: UVec3) -> Self;
}

impl FromGlobalId for UVec3 {
    fn from_global_id(id: UVec3) -> Self {
        id
    }
}

impl FromGlobalId for Invocation {
    fn from_global_id(id: UVec3) -> Self {
        Invocation::new(id)
    }
}

/// Distance between two `f32` values in units in the last place: the number of representable values between them
/// plus one, counted in representation order. `-0.0` and `0.0` are the same point (distance 0), values on opposite
/// sides of zero are counted through zero, and the distance is `u64::MAX` if either value is NaN.
///
/// The comparison assertions of the twin tests use it instead of per-example copies.
///
/// ```
/// use gust::cpu::ulps;
///
/// let next = f32::from_bits(1.0f32.to_bits() + 1);
/// assert_eq!(ulps(1.0, next), 1);
/// assert_eq!(ulps(0.0, -0.0), 0);
/// assert_eq!(ulps(f32::NAN, 1.0), u64::MAX);
/// ```
pub fn ulps(a: f32, b: f32) -> u64 {
    if a.is_nan() || b.is_nan() {
        return u64::MAX;
    }
    // Map the bit pattern to a signed key that grows with the value: negative floats count down from zero.
    fn key(x: f32) -> i64 {
        let bits = i64::from(x.to_bits() as i32);
        if bits < 0 {
            i64::from(i32::MIN) - bits
        } else {
            bits
        }
    }
    key(a).abs_diff(key(b))
}

/// Whether integer `+ - *` and negation panic on overflow in a given crate.
///
/// ```
/// use gust::cpu::{OverflowChecks, overflow_checks};
///
/// // Twin tests key their expectations on the mode of the crate that holds the kernel.
/// let expected = match overflow_checks!() {
///     OverflowChecks::Checked => "overflow panics",
///     OverflowChecks::Wrapping => "overflow wraps",
///     _ => "another mode",
/// };
/// println!("{expected}");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum OverflowChecks {
    /// Overflow panics (`overflow-checks` is on, the default of the dev profile).
    Checked,
    /// Overflow wraps modulo 2^bits of the type (`overflow-checks` is off, the default of the release profile).
    Wrapping,
}

/// How many times the cache of [`overflow_checks()`] ran the probe in this test process.
#[cfg(test)]
static OVERFLOW_PROBES: AtomicU32 = AtomicU32::new(0);

fn probe_overflow_checks() -> OverflowChecks {
    let probe = std::panic::catch_unwind(|| black_box(u32::MAX) + black_box(1));
    if probe.is_err() {
        OverflowChecks::Checked
    } else {
        OverflowChecks::Wrapping
    }
}

/// The overflow mode of the `gust` crate itself, detected at run time (D38).
///
/// Rust decides overflow behaviour per crate when the crate is compiled, so this function answers for the crate
/// that contains it, `gust`. A twin is compiled in the crate that defines its kernel, and twin tests must key their
/// expectations on that crate, the one that contains the shadow body: use the macro [`overflow_checks!`](crate::cpu::overflow_checks!)
/// there. The function and the macro agree whenever one profile covers the whole dependency graph (the default);
/// they differ under a `[profile.<name>.package.gust]` (or `package.<your-crate>`) override of `overflow-checks`.
///
/// The first call runs `u32::MAX + 1` under `std::panic::catch_unwind` and caches the result for the process
/// (`OnceLock`).
///
/// - In a checked build the first call prints one panic message ("attempt to add with overflow") to stderr, through
///   the panic hook that is installed at that moment. Call it early (before a test that asserts on stderr) if that
///   matters.
/// - It needs the default `panic = "unwind"`; with `panic = "abort"` a checked build aborts on the first call.
///
/// In this workspace, `cargo test` (dev profile) is `Checked` and `cargo test --release` is `Wrapping`, because
/// the root `Cargo.toml` sets no `overflow-checks`; that is a fact about these profiles, not a general rule.
///
/// ```
/// use gust::cpu::{OverflowChecks, overflow_checks};
///
/// // The answer is for `gust` itself and is the same on every call.
/// let mode = overflow_checks();
/// assert!(matches!(mode, OverflowChecks::Checked | OverflowChecks::Wrapping));
/// assert_eq!(overflow_checks(), mode);
/// ```
pub fn overflow_checks() -> OverflowChecks {
    static MODE: OnceLock<OverflowChecks> = OnceLock::new();
    *MODE.get_or_init(|| {
        #[cfg(test)]
        OVERFLOW_PROBES.fetch_add(1, Ordering::Relaxed);
        probe_overflow_checks()
    })
}

/// The overflow mode of the crate where this macro is written, as an [`OverflowChecks`] (D38).
///
/// This is the form twin tests use: the twin runs the shadow body compiled in the crate that defines the kernel, so
/// integer overflow in it panics exactly when that crate is built with `overflow-checks` (a dependent crate's own
/// setting does not reach the twin of a dependency's kernel). The macro expands the probe
/// (`u32::MAX + 1` under `std::panic::catch_unwind`) in the calling crate, so it reports that crate's mode, also
/// under a per-package `overflow-checks` override that makes the function [`overflow_checks()`](crate::cpu::overflow_checks())
/// answer for `gust` instead. The result is cached once per call site (a `static OnceLock` in the expansion); two
/// call sites probe twice. The notes of the function apply: the first probe of a checked build prints one panic
/// message to stderr, and `panic = "abort"` aborts there.
///
/// ```
/// use gust::cpu::{OverflowChecks, overflow_checks};
///
/// let mode = overflow_checks!();
/// assert_eq!(mode == OverflowChecks::Checked, cfg!(debug_assertions));
/// ```
///
/// (The doctest assertion holds in this workspace's dev and release profiles, not in general.)
#[doc(hidden)]
#[macro_export]
macro_rules! __gust_overflow_checks {
    () => {
        $crate::__gust_overflow_checks!(@probed $crate::cpu::__no_hook)
    };
    // Internal arm: `$on_probe` runs once per call site, inside the cache, and the tests count probes with it. It is
    // reachable by users (the macro is exported) but is not a supported spelling.
    (@probed $on_probe:expr) => {{
        static __GUST_OVERFLOW_MODE: ::std::sync::OnceLock<$crate::cpu::OverflowChecks> =
            ::std::sync::OnceLock::new();
        *__GUST_OVERFLOW_MODE.get_or_init(|| {
            ($on_probe)();
            // The closure is written here, so rustc compiles its `+` under the calling crate's setting.
            let __gust_probe = ::std::panic::catch_unwind(|| {
                ::std::hint::black_box(::core::primitive::u32::MAX)
                    + ::std::hint::black_box(1_u32)
            });
            if __gust_probe.is_err() {
                $crate::cpu::OverflowChecks::Checked
            } else {
                $crate::cpu::OverflowChecks::Wrapping
            }
        })
    }};
}

#[doc(inline)]
pub use crate::__gust_overflow_checks as overflow_checks;

/// Macro support: the probe hook of the default expansion does nothing.
#[doc(hidden)]
pub fn __no_hook() {}

#[doc(hidden)]
pub mod parallel;

mod batch;

pub use batch::CpuEncoder;

pub mod texture;

#[cfg(test)]
mod tests;
