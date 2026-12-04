//! The error of the CPU runtime: why a call, a write or a texture access was refused. It is re-exported as
//! `gust::cpu::Error`.

use core::fmt;

use crate::texture::TextureUse;
use crate::{Access, BindingKind};

// Only the intra-doc links of the variants name these.
#[cfg(doc)]
use super::{CpuBuffer, CpuDevice, texture};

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
