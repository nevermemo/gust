//! Capture one GPU call and replay it on the CPU twin (stage G2 of the debugging design, slice g2.cap).
//!
//! A wrong GPU result can be studied by reading buffers back, but not by stepping through the kernel. Capture copies
//! the inputs of one call, as they are just before the dispatch, into [`CpuDevice`] buffers; the replay then runs
//! chosen invocations of the kernel's CPU twin over those copies, where a debugger can break inside the kernel body.
//!
//! The typed `capture` function is generated per kernel, under the twin's `cfg` (a test build of the crate that defines
//! the kernel, or `--cfg gust_dual`), because only the macro knows each parameter's element type:
//!
//! ```text
//! let captured = update::step::capture(&gpu, &call)?;   // before the dispatch
//! captured.run_element([4711, 0, 0])?;                  // one invocation on the twin
//! captured.run_until([4711, 0, 0])?;                    // the twin's launch up to and including 4711
//! captured.run_all()?;                                  // the twin's whole launch
//! let out = captured.buffer::<float>("out").unwrap().read();
//! ```
//!
//! # What a replay is
//!
//! A replay reproduces the twin's order, never the GPU's schedule (the GPU has no order): the twin's launch visits
//! every invocation of the extent rounded up to whole workgroups, ascending, one at a time, on the captured copies
//! (never on the GPU buffers). [`Captured::run_all`] is exactly that launch, padding included, so it equals the twin's
//! own call of the kernel; for a race-free kernel without atomics it also equals the GPU's result. For a kernel with
//! atomics, or whose result depends on the order of invocations, it is one member of the allowed set
//! (`docs/SEMANTICS.md`, section 6 and the domain paragraph of section 3), not the history the GPU had. The twin also
//! has the twin's semantics: Rust's integer overflow and division rules and its own floating-point rounding, which the
//! GPU can differ from (documented limitations, D39).
//!
//! The replay runs the twin's body, which for a kernel with variants is the portable variant, not necessarily the body
//! the GPU ran.
//!
//! Every run starts from the captured values: the read-write buffers and the storage and write-only textures are
//! restored first, so running one element twice, or after `run_until`, gives the same result each time. Inputs
//! (read-only buffers, uniforms and sampled textures) are not restored, so an edit of one through [`Captured::buffer`],
//! [`Captured::uniform`] or [`Captured::texture`] ("what if this input were different?") stays for every later run.
//!
//! # Textures and samplers (provisional, D344)
//!
//! A kernel with texture or sampler parameters is captured too. Each bound texture is copied whole, at the level and
//! layer the call binds, as the GPU holds it at that moment, and becomes a [`CpuTexture2d`] on the capture's private
//! twin device; each bound sampler is recorded with its options.
//!
//! - A sampled texture (`Texture2D<T>`) has no format in the kernel, so its copy is held in the 32-bit format of its
//!   texel type: `f32` is `R32Float`, `Vec2` is `Rg32Float`, `Vec4` is `Rgba32Float`, `u32` is `R32Uint`, `i32` is
//!   `R32Sint`, and the integer vectors likewise. Read it with `texture::<R32Float>("tex")` even when the GPU texture
//!   was `R16Float`; the marker it was bound with gives `None`. The values are exactly the ones the GPU would load. The
//!   carrier does not round: an edit of the copy is not narrowed to `f16`. Like a read-only buffer it is not restored.
//! - A storage or write-only texture (`StorageTexture2D<F>`, `WriteTexture2D<F>`) is held in its own format `F`. The
//!   twin rounds a store to that format to nearest, ties to even; the GPU's rounding of a store may differ by one `f16`
//!   ulp (the RTX 5090 was measured rounding toward zero, D391), so a replay of an `f16` store can differ from the GPU
//!   in the last bit (a D39 limitation). Its contents before the call (every texel, written or not) are kept and
//!   restored before every run, like a read-write buffer; after a run [`Captured::texture`] reads the result.
//! - A sampler is held as its options ([`Captured::sampler`]).
//!
//! A texture is read with the device's own copy, one GUST submission each, and the call blocks (native only). It sees
//! every submission made before it and never an encoder the caller has not submitted yet, so capture before encoding the
//! frame. A texture that cannot be copied (an adopted texture created without `COPY_SRC`) is refused with
//! [`Error::Read`], never skipped and never filled with zeros. An uncleared pooled texture is copied as the GPU holds
//! it, which may be its previous owner's data (the twin's own uncleared texture holds zeros). A replay differs from the
//! GPU where the twin's arithmetic does (D39) and in `sample`, whose twin formula lies outside the exact contract (D92);
//! a nearest `sample` is exact away from a texel edge and every `load` is exact. A signaling-NaN `f16` texel becomes
//! quiet in the twin's copy (D39). The
//! replay checks every texel address (an out-of-range one panics, "index out of bounds"), which the GPU run does not.
//! A texture store is shown as a `texture_store` event by [`Captured::trace_element`], with the texel and the value passed to `store`, before a 16-bit float format (`R16Float`, `Rg16Float`, `Rgba16Float`) rounds it (a D39 limitation: the quantized value is not traced).
//!
//! A kernel with `cpu = "unsupported"`, or with no body that runs without a capability, has no twin: its `capture`
//! returns [`Error::NoTwin`]. A call the GPU would refuse (the same buffer bound twice with one writer, a binding of
//! another element layout, access or length, a texture of the wrong format or without the needed use) is refused by
//! `capture` with the device's own error ([`Error::Call`]).

use core::any::Any;
use core::fmt;
use core::marker::PhantomData;

use crate::cpu::texture::{CpuSampler, CpuSamplerBinding, CpuTexture2d};
use crate::cpu::{self, CpuBinding, CpuBuffer, CpuDevice, CpuUniform};
use crate::texture::{Format, SamplerOptions, TextureFormat, TextureUse};
use crate::{
    Access, Extent, GpuPod, Kernel, KernelDescriptor, LengthRule, Resource, SamplerArg,
    SamplerDevice, TypedDevice, UVec3,
};

/// The values of one captured storage buffer or uniform and the length rule it was bound with.
#[derive(Clone, Debug, PartialEq)]
pub struct BufferCopy<T> {
    /// The elements as they were when the copy was made: one element for a uniform.
    pub values: Vec<T>,
    /// How the binding's length related to the call's extent.
    pub length: LengthRule,
}

/// A [`TypedDevice`] whose bound buffers can be copied to the host for a capture.
///
/// `gust_wgpu::HeadlessDevice` implements it; a buffer that cannot be read back is the device's own error, and
/// [`hint`](Self::hint) says how to fix it.
pub trait CaptureDevice: TypedDevice {
    /// Check the call (`kernel` over `extent` with `bindings`) the way the device checks a dispatch, with the device's
    /// own validation: the same error the dispatch of this call would give. The generated `capture` calls it first, so
    /// a call the device refuses is never captured.
    fn check_call(
        &self,
        kernel: &KernelDescriptor,
        extent: Extent,
        bindings: &[Self::Binding<'_>],
    ) -> Result<(), Self::Error>;

    /// Copy what `binding` binds (a storage buffer or a uniform of element type `T`) to the host: a uniform gives one
    /// element. The binding is never a texture. The copy sees every submission made before it.
    fn capture_buffer<T: GpuPod>(
        &self,
        binding: &Self::Binding<'_>,
    ) -> Result<BufferCopy<T>, Self::Error>;

    /// How to fix `error`, when the device knows: appended to the message of [`Error::Read`].
    fn hint(error: &Self::Error) -> Option<&'static str> {
        let _ = error;
        None
    }
}

/// One bound texture copied to the host by [`CaptureTextures::capture_texture`]: its size, its run-time format, the uses
/// it was created with and its texels as stored, row-major with no row padding (`width * height * format.texel_bytes()`
/// bytes). `gust` decodes them with the format's own decode; the device holds no decode (provisional, D344).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextureBytes {
    /// The width in texels.
    pub width: u32,
    /// The height in texels.
    pub height: u32,
    /// The format of the texture.
    pub format: Format,
    /// The uses the texture was created with.
    pub uses: TextureUse,
    /// The stored texels: little endian, `format.texel_bytes()` each, no padding.
    pub bytes: Vec<u8>,
}

/// A [`CaptureDevice`] that can also copy bound textures: the bound of the `capture` of a kernel with a texture
/// parameter (provisional, D344). `gust_wgpu::HeadlessDevice` implements it.
pub trait CaptureTextures: CaptureDevice {
    /// Copy what `binding` binds (a texture, at the level and layer the binding names) to the host. The binding is
    /// always a texture. The copy sees every submission made before it. A texture that cannot be copied is the
    /// device's own error, and [`CaptureDevice::hint`] says how to fix it.
    fn capture_texture(&self, binding: &Self::Binding<'_>) -> Result<TextureBytes, Self::Error>;
}

/// A [`CaptureTextures`] device that can also check a call with samplers and read the options of a bound sampler: the
/// bound of the `capture` of a kernel with a sampler parameter (provisional, D344).
pub trait CaptureSamplers: CaptureTextures + SamplerDevice {
    /// [`CaptureDevice::check_call`] for a call with samplers: the device's own validation of `kernel` over `extent`
    /// with `bindings` and `samplers` (a linear sampler on a device that cannot filter is refused, as a dispatch
    /// refuses it).
    fn check_sampled_call(
        &self,
        kernel: &KernelDescriptor,
        extent: Extent,
        bindings: &[Self::Binding<'_>],
        samplers: &[Self::SamplerBinding<'_>],
    ) -> Result<(), Self::Error>;

    /// The options a bound sampler was made with.
    fn sampler_options(binding: &Self::SamplerBinding<'_>) -> SamplerOptions;
}

/// Why a capture failed. `E` is the device's own error type.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error<E> {
    /// The kernel has no twin to replay on: `#[kernel(cpu = "unsupported")]`, or no body that runs without a
    /// capability.
    NoTwin {
        /// The kernel.
        kernel: &'static str,
    },
    /// The kernel has a parameter this release does not capture. Reserved: no kernel produces it today (textures and
    /// samplers are captured since m15.texcap), and the variant stays because removing one is a breaking change.
    Unsupported {
        /// The kernel.
        kernel: &'static str,
        /// The first parameter that is not captured.
        parameter: &'static str,
        /// What the parameter is.
        what: &'static str,
    },
    /// The device refused the call itself, with the error a dispatch of it gives (see [`CaptureDevice::check_call`]).
    Call(E),
    /// The device could not copy a bound buffer or texture.
    Read {
        /// The kernel parameter.
        parameter: &'static str,
        /// The device's error.
        error: E,
        /// How to fix it, when the device knows.
        hint: Option<&'static str>,
    },
    /// The copy could not become a twin buffer or texture (a uniform type the twin refuses, a texel type that does not
    /// match the format of the bound texture ([`cpu::Error::ElementType`]), a copy of the wrong length).
    Twin {
        /// The kernel parameter.
        parameter: &'static str,
        /// The twin's error.
        error: cpu::Error,
    },
}

impl<E: fmt::Display> fmt::Display for Error<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoTwin { kernel } => write!(
                formatter,
                "cannot capture `{kernel}`: no twin (no CPU body to replay: `cpu = \"unsupported\"`, or no \
                 body that runs without a capability)"
            ),
            Self::Unsupported {
                kernel,
                parameter,
                what,
            } => write!(
                formatter,
                "cannot capture `{kernel}`: parameter `{parameter}` is {what}, which capture does not support yet"
            ),
            Self::Call(error) => {
                write!(formatter, "cannot capture: the call is not valid: {error}")
            }
            Self::Read {
                parameter,
                error,
                hint,
            } => {
                write!(formatter, "cannot capture parameter `{parameter}`: {error}")?;
                match hint {
                    Some(hint) => write!(formatter, "; hint: {hint}"),
                    None => Ok(()),
                }
            }
            Self::Twin { parameter, error } => write!(
                formatter,
                "cannot capture parameter `{parameter}` for the twin: {error}"
            ),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for Error<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Call(error) | Self::Read { error, .. } => Some(error),
            Self::Twin { error, .. } => Some(error),
            Self::NoTwin { .. } | Self::Unsupported { .. } => None,
        }
    }
}

/// Why a replay failed.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ReplayError {
    /// The id lies outside the call's extent on some axis (or the extent is empty). Nothing ran.
    OutOfExtent {
        /// The id asked for.
        id: [u32; 3],
        /// The extent of the captured call.
        extent: Extent,
    },
    /// The twin refused the captured call.
    Twin(cpu::Error),
    /// The capture holds no traced body: the build has no `GUST_DEBUG=1`, or the kernel has none (its portable body is
    /// a variant function, or it uses workgroup memory or a by-value parameter).
    NotTraced,
}

impl fmt::Display for ReplayError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfExtent { id, extent } => write!(
                formatter,
                "invocation id {id:?} is outside the captured extent [{}, {}, {}]",
                extent.x, extent.y, extent.z
            ),
            Self::Twin(error) => write!(formatter, "the twin refused the captured call: {error}"),
            Self::NotTraced => write!(
                formatter,
                "this capture has no traced body (it needs a GUST_DEBUG=1 build; a kernel whose twin body is a variant, or that uses workgroup memory or a by-value parameter, has none; to trace a `par_for!`, `gpu_task!` or `gpu_batch!` body, write it as a `#[kernel]` in a `#[gpu_module]` or as a `#[gpu_fn]`)"
            ),
        }
    }
}

impl std::error::Error for ReplayError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Twin(error) => Some(error),
            Self::OutOfExtent { .. } | Self::NotTraced => None,
        }
    }
}

impl From<cpu::Error> for ReplayError {
    fn from(error: cpu::Error) -> Self {
        Self::Twin(error)
    }
}

/// The type-erased contents of one slot.
trait SlotData {
    /// Put the captured values back into the working copy; a no-op for an input, which a run cannot change.
    fn restore(&self) -> Result<(), cpu::Error>;
    fn as_any(&self) -> &dyn Any;
}

struct StorageSlot<T: GpuPod> {
    work: CpuBuffer<T>,
    /// The values a run restores: kept for a read-write buffer only.
    captured: Option<Vec<T>>,
    length: LengthRule,
}

impl<T: GpuPod> SlotData for StorageSlot<T> {
    fn restore(&self) -> Result<(), cpu::Error> {
        match &self.captured {
            Some(captured) => self.work.write(captured),
            None => Ok(()),
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

struct UniformSlot<T: GpuPod> {
    work: CpuUniform<T>,
}

impl<T: GpuPod> SlotData for UniformSlot<T> {
    fn restore(&self) -> Result<(), cpu::Error> {
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

struct TextureSlot<F: TextureFormat> {
    work: CpuTexture2d<F>,
    /// The texels a run restores: kept for a storage or write-only texture only.
    captured: Option<Vec<F::Texel>>,
}

impl<F: TextureFormat> SlotData for TextureSlot<F> {
    fn restore(&self) -> Result<(), cpu::Error> {
        match &self.captured {
            Some(captured) => self.work.write(captured),
            None => Ok(()),
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

struct SamplerSlot {
    sampler: CpuSampler,
}

impl SlotData for SamplerSlot {
    fn restore(&self) -> Result<(), cpu::Error> {
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// One captured parameter: the working copy on the twin's device and the values it is restored from. Macro support.
#[doc(hidden)]
pub struct Slot {
    name: &'static str,
    data: Box<dyn SlotData>,
}

/// The generated replay of one kernel: validate the rebuilt call, acquire the slots and run the twin's body for each
/// id. Macro support.
#[doc(hidden)]
pub type ReplayFn =
    fn(&CpuDevice, Extent, &[Slot], &mut dyn Iterator<Item = UVec3>) -> Result<(), cpu::Error>;

/// Copy the storage buffer `binding` (bound with `access`) into a slot of `cpu`. Macro support.
#[doc(hidden)]
pub fn capture_storage<D: CaptureDevice, T: GpuPod>(
    device: &D,
    binding: &D::Binding<'_>,
    parameter: &'static str,
    access: Access,
    cpu: &CpuDevice,
) -> Result<Slot, Error<D::Error>> {
    let BufferCopy { values, length } = read_buffer::<D, T>(device, binding, parameter)?;
    Ok(Slot {
        name: parameter,
        data: Box::new(StorageSlot {
            work: cpu.buffer(&values),
            captured: (access == Access::ReadWrite).then_some(values),
            length,
        }),
    })
}

/// Copy the uniform `binding` binds into a slot of `cpu`. Macro support.
#[doc(hidden)]
pub fn capture_uniform<D: CaptureDevice, T: GpuPod>(
    device: &D,
    binding: &D::Binding<'_>,
    parameter: &'static str,
    cpu: &CpuDevice,
) -> Result<Slot, Error<D::Error>> {
    let BufferCopy { values, .. } = read_buffer::<D, T>(device, binding, parameter)?;
    // `CaptureDevice::capture_buffer` gives one element for a uniform (its documented contract; an implementation
    // that breaks it panics here).
    let value = *values
        .first()
        .expect("a uniform binding holds exactly one element");
    let work = cpu
        .uniform(value)
        .map_err(|error| Error::Twin { parameter, error })?;
    Ok(Slot {
        name: parameter,
        data: Box::new(UniformSlot { work }),
    })
}

fn read_buffer<D: CaptureDevice, T: GpuPod>(
    device: &D,
    binding: &D::Binding<'_>,
    parameter: &'static str,
) -> Result<BufferCopy<T>, Error<D::Error>> {
    device
        .capture_buffer::<T>(binding)
        .map_err(|error| Error::Read {
            parameter,
            hint: D::hint(&error),
            error,
        })
}

/// Copy the sampled texture `binding` binds into a slot of `cpu`, held in the carrier format `F` (the 32-bit format of
/// the kernel's texel type, so the copy of an `R16Float` texture is read as `R32Float`) and never restored. Macro
/// support.
#[doc(hidden)]
pub fn capture_texture_sampled<D: CaptureTextures, F: TextureFormat>(
    device: &D,
    binding: &D::Binding<'_>,
    parameter: &'static str,
    cpu: &CpuDevice,
) -> Result<Slot, Error<D::Error>> {
    let copy = read_texture::<D>(device, binding, parameter)?;
    texture_slot::<D::Error, F>(parameter, &copy, false, cpu)
}

/// Copy the storage or write-only texture `binding` binds into a slot of `cpu`, held in the kernel's own format `F` and
/// restored before every run. Macro support.
#[doc(hidden)]
pub fn capture_texture_storage<D: CaptureTextures, F: TextureFormat>(
    device: &D,
    binding: &D::Binding<'_>,
    parameter: &'static str,
    cpu: &CpuDevice,
) -> Result<Slot, Error<D::Error>> {
    let copy = read_texture::<D>(device, binding, parameter)?;
    texture_slot::<D::Error, F>(parameter, &copy, true, cpu)
}

/// Record the sampler `binding` in a slot of `cpu`. Macro support.
#[doc(hidden)]
pub fn capture_sampler<D: CaptureSamplers>(
    binding: &D::SamplerBinding<'_>,
    parameter: &'static str,
    cpu: &CpuDevice,
) -> Slot {
    Slot {
        name: parameter,
        data: Box::new(SamplerSlot {
            sampler: cpu.sampler(D::sampler_options(binding)),
        }),
    }
}

fn read_texture<D: CaptureTextures>(
    device: &D,
    binding: &D::Binding<'_>,
    parameter: &'static str,
) -> Result<TextureBytes, Error<D::Error>> {
    device
        .capture_texture(binding)
        .map_err(|error| Error::Read {
            parameter,
            hint: D::hint(&error),
            error,
        })
}

/// Decode `copy` into a texture of format `F` on `cpu`. A sampled copy decodes by the run-time format (the kernel's
/// texel type must be the format's, else [`cpu::Error::ElementType`]); a storage copy must be of format `F` itself.
fn texture_slot<E, F: TextureFormat>(
    parameter: &'static str,
    copy: &TextureBytes,
    restore: bool,
    cpu: &CpuDevice,
) -> Result<Slot, Error<E>> {
    let twin = |error| Error::Twin { parameter, error };
    let expected =
        u64::from(copy.width) * u64::from(copy.height) * u64::from(copy.format.texel_bytes());
    if copy.bytes.len() as u64 != expected {
        return Err(twin(cpu::Error::TextureLength {
            expected: expected as usize,
            actual: copy.bytes.len(),
        }));
    }
    let texels = if restore {
        (copy.format == F::FORMAT).then(|| F::decode(&copy.bytes))
    } else {
        copy.format.decode_texels::<F::Texel>(&copy.bytes)
    }
    .ok_or_else(|| twin(cpu::Error::ElementType { parameter }))?;
    let work = cpu
        .texture_2d::<F>(copy.width, copy.height, copy.uses)
        .map_err(twin)?;
    work.write(&texels).map_err(twin)?;
    Ok(Slot {
        name: parameter,
        data: Box::new(TextureSlot {
            work,
            captured: restore.then_some(texels),
        }),
    })
}

/// The twin binding of a storage slot of element type `T`. Macro support.
#[doc(hidden)]
pub fn bind_storage<T: GpuPod>(slot: &Slot, access: Access) -> Result<CpuBinding<'_>, cpu::Error> {
    let data =
        slot.data
            .as_any()
            .downcast_ref::<StorageSlot<T>>()
            .ok_or(cpu::Error::ElementType {
                parameter: slot.name,
            })?;
    Ok(data.work.bind(access, data.length))
}

/// The twin binding of a uniform slot of element type `T`. Macro support.
#[doc(hidden)]
pub fn bind_uniform<T: GpuPod>(slot: &Slot) -> Result<CpuBinding<'_>, cpu::Error> {
    let data =
        slot.data
            .as_any()
            .downcast_ref::<UniformSlot<T>>()
            .ok_or(cpu::Error::ElementType {
                parameter: slot.name,
            })?;
    Ok(data.work.bind(Access::ReadOnly, LengthRule::Independent))
}

/// The twin binding of a texture slot held in format `F`: read-only for a sampled parameter, read-write for a storage
/// or write-only one. [`cpu::Error::ElementType`] when the slot is not a texture of format `F`. Macro support.
#[doc(hidden)]
pub fn bind_texture<F: TextureFormat>(
    slot: &Slot,
    access: Access,
) -> Result<CpuBinding<'_>, cpu::Error> {
    let data =
        slot.data
            .as_any()
            .downcast_ref::<TextureSlot<F>>()
            .ok_or(cpu::Error::ElementType {
                parameter: slot.name,
            })?;
    Ok(data.work.bind(access, LengthRule::Independent))
}

/// The twin binding of a sampler slot. Macro support.
#[doc(hidden)]
pub fn bind_sampler(slot: &Slot) -> Result<CpuSamplerBinding<'_>, cpu::Error> {
    let data = slot
        .data
        .as_any()
        .downcast_ref::<SamplerSlot>()
        .ok_or(cpu::Error::ElementType {
            parameter: slot.name,
        })?;
    Ok(data.sampler.bind())
}

/// One GPU call captured for replay on the CPU twin. Made by the generated `capture` function of a kernel; see the
/// [module](self) for what a replay is and is not.
///
/// It owns copies of the call's buffers and uniforms on a private [`CpuDevice`], and the call's extent.
pub struct Captured<K: Kernel> {
    device: CpuDevice,
    extent: Extent,
    slots: Vec<Slot>,
    replay: ReplayFn,
    /// The replay of the traced copy of the twin body (`GUST_DEBUG=1` builds only).
    traced: Option<ReplayFn>,
    kernel: PhantomData<fn() -> K>,
}

impl<K: Kernel> fmt::Debug for Captured<K> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Captured")
            .field("kernel", &K::DESCRIPTOR.name)
            .field("extent", &self.extent)
            .field(
                "parameters",
                &self.slots.iter().map(|slot| slot.name).collect::<Vec<_>>(),
            )
            .finish_non_exhaustive()
    }
}

impl<K: Kernel> Captured<K> {
    /// Assemble a capture. Macro support.
    #[doc(hidden)]
    pub fn new(device: CpuDevice, extent: Extent, slots: Vec<Slot>, replay: ReplayFn) -> Self {
        Self {
            device,
            extent,
            slots,
            replay,
            traced: None,
            kernel: PhantomData,
        }
    }

    /// Give the capture the replay of the traced body, which `trace_element` runs. Macro support.
    #[doc(hidden)]
    pub fn with_trace(mut self, traced: ReplayFn) -> Self {
        self.traced = Some(traced);
        self
    }

    /// Run exactly one invocation, `id`, on the traced copy of the twin body and return what it did, statement by
    /// statement (provisional, m15.t1). It changes the buffers as [`run_element`](Self::run_element) does. The values
    /// are the CPU twin's (D39), and a `gpu_log!` line of the body is an event of the trace.
    ///
    /// Without `GUST_DEBUG=1` at build time there is no traced copy: [`ReplayError::NotTraced`]. The same holds for a
    /// kernel whose twin body is a variant function, for a kernel with workgroup memory or a by-value parameter, and
    /// for the kernels `par_for!`, `gpu_task!` and `gpu_batch!` generate (a `#[gpu_fn]` kernel is traced, its function's
    /// statements included; to trace one of those bodies, write it as a `#[kernel]` in a `#[gpu_module]` or as a
    /// `#[gpu_fn]`). An id outside the extent is
    /// [`ReplayError::OutOfExtent`]. A panic in the body is caught: the call returns `Ok` with the events up to the
    /// panic and the message in [`ElementTrace::panicked`](crate::trace::ElementTrace::panicked); the default panic
    /// hook still prints its `panicked at` line to stderr. A `panic = "abort"` build cannot keep that trace. The traced
    /// copy evaluates the condition of a `gpu_assert!` and each argument of a `gpu_log!` twice (once for the event,
    /// once by the macro): keep them free of effects.
    pub fn trace_element(&self, id: [u32; 3]) -> Result<crate::trace::ElementTrace, ReplayError> {
        self.check(id)?;
        let traced = self.traced.ok_or(ReplayError::NotTraced)?;
        let scope = crate::trace::TraceScope::open(&K::DESCRIPTOR, id);
        // The unwind is caught so the events up to the panic are kept. Sound here: the capture's state is `RefCell`
        // cells (a borrow guard is released by the unwind, never poisoned), the twin runs on this thread, and the
        // buffers keep whatever the body wrote before it panicked, as with `run_element`.
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.run_with(
                traced,
                &mut core::iter::once(UVec3 {
                    x: id[0],
                    y: id[1],
                    z: id[2],
                }),
            )
        }));
        match outcome {
            Ok(result) => {
                result?;
                Ok(scope.finish(None))
            }
            Err(payload) => Ok(scope.finish(Some(crate::trace::panic_message(&*payload)))),
        }
    }

    /// Trace the elements of the captured extent in the twin's order (`x` fastest, then `y`, then `z`; the padding of
    /// the launch is not visited) and return the trace of the first one whose body fails a check (provisional,
    /// m15.traceuntil). `Ok(None)` is a dispatch where no element failed. A failing check is a panic of the body: a
    /// failed `gpu_assert!` (its event, `held: false`, is the last event of the trace), an index out of range, an
    /// integer overflow, a zero divisor. The trace is [`trace_element`](Self::trace_element)'s for that element: it ends
    /// at the failing check, and [`ElementTrace::panicked`](crate::trace::ElementTrace::panicked) holds the message.
    /// It is [`trace_until_failure_in`](Self::trace_until_failure_in) over the whole extent.
    ///
    /// Each element is replayed alone over the captured state (as `trace_element` does), not after the elements before
    /// it. That differs from the twin's own launch: [`run_until`](Self::run_until) and [`run_all`](Self::run_all)
    /// accumulate state from one invocation to the next and visit the padding ids, so a kernel whose elements read what
    /// others write can fail here where the launch does not, or the other way round, and a faulting unguarded padding id
    /// panics in the launch but is skipped here. The element the GPU's `DebugReport` lists first can differ from this
    /// one too: the report sorts its faults by site and then by element (`x` major) and keeps at most 16 records, so
    /// its first record need not be this search's element, and the cap can leave this element out of the report.
    ///
    /// The cost is one replay per element up to the failing one (the whole extent for a clean dispatch), and each
    /// replay restores the captured read-write buffers and storage textures: elements times those bytes. Use
    /// `trace_element` on the element a report names, or the bounded form, for a large extent. The buffers end as the
    /// last replayed element left them, over the captured state. Without `GUST_DEBUG=1` (or for a kernel with no
    /// traced body) the call is [`ReplayError::NotTraced`], whatever the extent. An `Err(ReplayError::Twin)` from any
    /// element stops the walk. The default panic hook prints its `panicked at` line to stderr for the failing element.
    /// A `panic = "abort"` build cannot keep the trace.
    ///
    /// A texel address out of range (a texture load or store) panics in the twin, so it is a failure here; the GPU does
    /// not check texel addresses under `GUST_DEBUG=1`, so no `DebugReport` lists it.
    pub fn trace_until_failure(&self) -> Result<Option<crate::trace::ElementTrace>, ReplayError> {
        self.trace_until_failure_in(0, usize::MAX)
    }

    /// [`trace_until_failure`](Self::trace_until_failure) over `count` elements from the linear element `first`
    /// (provisional, m15.traceuntil). The linear index of `(x, y, z)` is `x + extent.x * (y + extent.y * z)`, the
    /// order of the walk, so `(0, usize::MAX)` is the whole extent. A range past the end of the extent is cut to it; an
    /// empty range is `Ok(None)`. Use it to search a large dispatch in pieces: each piece costs its own elements.
    pub fn trace_until_failure_in(
        &self,
        first: usize,
        count: usize,
    ) -> Result<Option<crate::trace::ElementTrace>, ReplayError> {
        if self.traced.is_none() {
            return Err(ReplayError::NotTraced);
        }
        let Extent { x, y, z } = self.extent;
        let (width, height) = (u64::from(x), u64::from(y));
        let total = width * height * u64::from(z);
        let begin = (first as u64).min(total);
        let end = begin.saturating_add(count as u64).min(total);
        for index in begin..end {
            let id = [
                (index % width) as u32,
                (index / width % height) as u32,
                (index / (width * height)) as u32,
            ];
            let trace = self.trace_element(id)?;
            if trace.panicked.is_some() {
                return Ok(Some(trace));
            }
        }
        Ok(None)
    }

    /// The extent of the captured call.
    pub fn extent(&self) -> Extent {
        self.extent
    }

    /// The working copy of the storage buffer parameter `name`: what the replays read and write. `None` when there is
    /// no such buffer parameter or its element type is not `T`. It holds the captured values until a run changes it,
    /// and the result of the last run after one.
    pub fn buffer<T: GpuPod>(&self, name: &str) -> Option<&CpuBuffer<T>> {
        self.slot(name)?
            .data
            .as_any()
            .downcast_ref::<StorageSlot<T>>()
            .map(|slot| &slot.work)
    }

    /// The working copy of the uniform parameter `name`; `None` when there is none or its type is not `T`.
    pub fn uniform<T: GpuPod>(&self, name: &str) -> Option<&CpuUniform<T>> {
        self.slot(name)?
            .data
            .as_any()
            .downcast_ref::<UniformSlot<T>>()
            .map(|slot| &slot.work)
    }

    /// The working copy of the texture parameter `name` (sampled, storage or write-only): what the replays read and
    /// write. `None` when there is no such texture parameter or its format marker is not `F`.
    ///
    /// A storage or write-only texture is held in the format of its kernel parameter, so `F` is that format. A sampled
    /// texture is held in the 32-bit format of its texel type (`R32Float` for `f32`, `Rg32Float` for `Vec2`,
    /// `Rgba32Float` for `Vec4`, `R32Uint` for `u32`, `R32Sint` for `i32`, and so on) whatever format the GPU texture
    /// has: a sampled `R16Float` copy is reached as `texture::<R32Float>`, and the marker it was bound with gives `None`.
    /// The carrier does not round to `f16`. It holds the captured texels until a run changes it (a sampled one is not
    /// restored; a storage or write-only one is restored before every run) and the result of the last run after one.
    /// Provisional (D344).
    pub fn texture<F: TextureFormat>(&self, name: &str) -> Option<&CpuTexture2d<F>> {
        self.slot(name)?
            .data
            .as_any()
            .downcast_ref::<TextureSlot<F>>()
            .map(|slot| &slot.work)
    }

    /// The options of the captured sampler parameter `name`; `None` when there is no such sampler parameter.
    /// Provisional (D344).
    pub fn sampler(&self, name: &str) -> Option<SamplerOptions> {
        self.slot(name)?
            .data
            .as_any()
            .downcast_ref::<SamplerSlot>()
            .map(|slot| slot.sampler.options())
    }

    fn slot(&self, name: &str) -> Option<&Slot> {
        self.slots.iter().find(|slot| slot.name == name)
    }

    /// Run exactly one invocation, `id`, on the twin, over the captured outputs and the current inputs. Only the
    /// buffers that invocation writes change; everything else keeps its value. A panic in the kernel body unwinds
    /// through this call, which is where a debugger breaks.
    ///
    /// An id outside the call's extent is [`ReplayError::OutOfExtent`], and nothing runs. The ids of the padding of the
    /// launch (at or past the extent on some axis) are outside it too: only [`run_until`](Self::run_until) (before its
    /// target) and [`run_all`](Self::run_all) run them.
    pub fn run_element(&self, id: [u32; 3]) -> Result<(), ReplayError> {
        self.check(id)?;
        self.run(&mut core::iter::once(UVec3 {
            x: id[0],
            y: id[1],
            z: id[2],
        }))
    }

    /// Run the twin's launch from its first invocation up to and including `id`, in the twin's order (ascending, `x`
    /// fastest, then `y`, then `z`, one at a time), over the captured outputs and the current inputs. The launch covers
    /// every axis rounded up to whole workgroups, so the ids before `id` can include padding ids (at or past the extent
    /// on some axis); the kernel body runs for them as the twin runs it, and a body that does not guard them can write
    /// there. With atomics or an order-dependent result the outcome is one member of the allowed set, not the history
    /// the GPU had.
    ///
    /// An id outside the call's extent is [`ReplayError::OutOfExtent`], and nothing runs. To run the whole launch, use
    /// [`run_all`](Self::run_all).
    pub fn run_until(&self, id: [u32; 3]) -> Result<(), ReplayError> {
        self.check(id)?;
        let target = UVec3 {
            x: id[0],
            y: id[1],
            z: id[2],
        };
        let mut reached = false;
        let mut ids = self.launch()?.take_while(|current| {
            if reached {
                return false;
            }
            reached = *current == target;
            true
        });
        self.run(&mut ids)
    }

    /// Run the twin's whole launch, padding ids included, over the captured outputs and the current inputs: exactly
    /// what the twin does for the call. For a race-free kernel without atomics this equals the GPU's result; with
    /// atomics or an order-dependent result it is one member of the allowed set, not the history the GPU had.
    pub fn run_all(&self) -> Result<(), ReplayError> {
        let mut ids = self.launch()?;
        self.run(&mut ids)
    }

    /// The twin's launch: every invocation id of the extent rounded up to whole workgroups.
    fn launch(&self) -> Result<impl Iterator<Item = UVec3>, ReplayError> {
        let size = K::DESCRIPTOR.workgroup_size;
        if size.contains(&0) {
            return Err(cpu::Error::UnsupportedWorkgroupSize { size }.into());
        }
        Ok(cpu::invocations(&K::DESCRIPTOR, self.extent))
    }

    fn check(&self, id: [u32; 3]) -> Result<(), ReplayError> {
        let extent = self.extent;
        if id[0] < extent.x && id[1] < extent.y && id[2] < extent.z {
            Ok(())
        } else {
            Err(ReplayError::OutOfExtent { id, extent })
        }
    }

    fn run(&self, ids: &mut dyn Iterator<Item = UVec3>) -> Result<(), ReplayError> {
        self.run_with(self.replay, ids)
    }

    fn run_with(
        &self,
        replay: ReplayFn,
        ids: &mut dyn Iterator<Item = UVec3>,
    ) -> Result<(), ReplayError> {
        for slot in &self.slots {
            slot.data.restore()?;
        }
        replay(&self.device, self.extent, &self.slots, ids)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::texture::{R32Float, Rgba32Float};

    /// A copy of `format` and `width` by `height` texels with `length` bytes.
    fn copy(format: Format, width: u32, height: u32, length: usize) -> TextureBytes {
        TextureBytes {
            width,
            height,
            format,
            uses: TextureUse::SAMPLED | TextureUse::STORAGE,
            bytes: vec![0; length],
        }
    }

    /// `texture_slot` of `copy` for the marker `R32Float`, with `restore` set for a storage slot.
    fn slot_of(copy: &TextureBytes, restore: bool) -> Result<Slot, Error<()>> {
        texture_slot::<(), R32Float>("tex", copy, restore, &CpuDevice::new())
    }

    #[test]
    fn a_texel_type_that_does_not_match_the_format_is_an_element_type_error() {
        // The control: the right format and length decode, sampled and storage.
        assert!(slot_of(&copy(Format::R32Float, 2, 1, 8), false).is_ok());
        assert!(slot_of(&copy(Format::R32Float, 2, 1, 8), true).is_ok());
        // A sampled slot of `f32` texels over an `R32Uint` copy: `decode_texels` finds no `f32` view of it.
        match slot_of(&copy(Format::R32Uint, 2, 1, 8), false) {
            Err(Error::Twin {
                parameter: "tex",
                error: cpu::Error::ElementType { parameter: "tex" },
            }) => {}
            Err(other) => panic!("expected Twin(ElementType), got {other:?}"),
            Ok(_) => panic!("a texel type that does not match the format must not make a slot"),
        }
        // A storage slot of `R32Float` over a copy of another format: the format itself must match.
        match slot_of(&copy(Format::Rgba32Float, 1, 1, 16), true) {
            Err(Error::Twin {
                parameter: "tex",
                error: cpu::Error::ElementType { parameter: "tex" },
            }) => {}
            Err(other) => panic!("expected Twin(ElementType), got {other:?}"),
            Ok(_) => panic!("a storage copy of another format must not make a slot"),
        }
        // The same copy is fine as a sampled slot of its own texel type (the carrier is the format's own).
        let wide = copy(Format::Rgba32Float, 1, 1, 16);
        assert!(texture_slot::<(), Rgba32Float>("tex", &wide, false, &CpuDevice::new()).is_ok());
    }

    #[test]
    fn a_copy_of_the_wrong_length_is_a_texture_length_error() {
        for restore in [false, true] {
            // One byte short of two `R32Float` texels, and one byte over.
            for length in [7, 9] {
                match slot_of(&copy(Format::R32Float, 2, 1, length), restore) {
                    Err(Error::Twin {
                        parameter: "tex",
                        error:
                            cpu::Error::TextureLength {
                                expected: 8,
                                actual,
                            },
                    }) => assert_eq!(actual, length),
                    Err(other) => panic!("expected Twin(TextureLength), got {other:?}"),
                    Ok(_) => panic!("a copy of the wrong length must not make a slot"),
                }
            }
        }
    }

    // ---- trace_until_failure over hand-written kernels in the form the macro emits ----

    struct Probe;
    impl Kernel for Probe {
        const DESCRIPTOR: KernelDescriptor =
            KernelDescriptor::new("capture_tests", "probe", "probe", [4, 1, 1], &[], "");
    }

    /// The traced body of `Probe`: a `let`, then `gpu_assert!(!(id.x == 5 || (id.x == 1 && id.y == 1)))` (the assert is
    /// an event first, then the twin's `assert!`), then a `let` that only a passing element reaches. Two ids fail, so
    /// the order of the walk decides which is found: row-major finds (5, 0, 0), an x-slowest walk (1, 1, 0).
    fn probe_replay(
        _: &CpuDevice,
        _: Extent,
        _: &[Slot],
        ids: &mut dyn Iterator<Item = UVec3>,
    ) -> Result<(), cpu::Error> {
        for id in ids {
            crate::trace::__let("probe.rs", 1, 1, "i", id.x.to_string());
            let held = !(id.x == 5 || (id.x == 1 && id.y == 1));
            crate::trace::__assert("probe.rs", 2, 1, "ok", held);
            assert!(held, "assertion failed: ok");
            crate::trace::__let("probe.rs", 3, 1, "after", "1".to_owned());
        }
        Ok(())
    }

    fn probe_with(
        extent: Extent,
        traced: bool,
        slots: Vec<Slot>,
        replay: ReplayFn,
    ) -> Captured<Probe> {
        let captured = Captured::<Probe>::new(CpuDevice::new(), extent, slots, replay);
        if traced {
            captured.with_trace(replay)
        } else {
            captured
        }
    }

    fn probe(extent: Extent, traced: bool) -> Captured<Probe> {
        probe_with(extent, traced, Vec::new(), probe_replay)
    }

    /// A read-write `u32` slot of four zeros named `cells`.
    fn cells_slot() -> Slot {
        let device = CpuDevice::new();
        Slot {
            name: "cells",
            data: Box::new(StorageSlot {
                work: device.buffer(&[0u32; 4]),
                captured: Some(vec![0u32; 4]),
                length: LengthRule::Independent,
            }),
        }
    }

    /// The traced body of the chain kernel: element `x` checks that `cells[0]` still holds the captured 0 (an element
    /// that sees the write of an earlier one fails), then writes `cells[x] = 10 + x`.
    fn chain_replay(
        _: &CpuDevice,
        _: Extent,
        slots: &[Slot],
        ids: &mut dyn Iterator<Item = UVec3>,
    ) -> Result<(), cpu::Error> {
        let cells = &slots[0]
            .data
            .as_any()
            .downcast_ref::<StorageSlot<u32>>()
            .expect("the cells slot")
            .work;
        for id in ids {
            let mut values = cells.read();
            let held = values[0] == 0 || id.x == 0;
            crate::trace::__assert("chain.rs", 1, 1, "cells[0] == 0", held);
            assert!(held, "assertion failed: cells[0] == 0");
            values[id.x as usize] = 10 + id.x;
            cells.write(&values)?;
        }
        Ok(())
    }

    #[test]
    fn trace_until_failure_returns_the_first_failing_element_cut_at_the_failing_check() {
        let captured = probe(Extent::linear(8), true);
        let trace = captured.trace_until_failure().unwrap().unwrap();
        assert_eq!(trace.element, [5, 0, 0]);
        assert!(trace.panicked.as_deref().unwrap().contains("ok"));
        let last = trace.events.last().unwrap();
        assert!(matches!(
            &last.kind,
            crate::trace::TraceKind::Assert { held: false, .. }
        ));
        assert_eq!(trace.events.len(), 2);
        // Everything before the failing event is `trace_element`'s own trace of that element.
        let alone = captured.trace_element([5, 0, 0]).unwrap();
        assert_eq!(trace, alone);
    }

    #[test]
    fn trace_until_failure_walks_x_fastest_then_y_then_z() {
        // In (6, 2, 1) the ids (5, 0, 0) and (1, 1, 0) fail: row-major order reaches (5, 0, 0) first.
        let captured = probe(Extent::new(6, 2, 1), true);
        let trace = captured.trace_until_failure().unwrap().unwrap();
        assert_eq!(trace.element, [5, 0, 0]);
        // Without the first row only (1, 1, 0) is left, and in z the lower plane comes first.
        let captured = probe(Extent::new(5, 2, 2), true);
        let trace = captured.trace_until_failure().unwrap().unwrap();
        assert_eq!(trace.element, [1, 1, 0]);
    }

    #[test]
    fn trace_until_failure_skips_the_padding_of_the_launch() {
        // The 4-wide workgroups launch x = 5, 6, 7 as padding, where x = 5 would fail: it is not visited.
        assert_eq!(
            probe(Extent::linear(5), true).trace_until_failure(),
            Ok(None)
        );
    }

    #[test]
    fn trace_until_failure_of_an_empty_dispatch_is_none() {
        assert_eq!(
            probe(Extent::linear(0), true).trace_until_failure(),
            Ok(None)
        );
    }

    #[test]
    fn trace_until_failure_needs_the_traced_body() {
        assert_eq!(
            probe(Extent::linear(8), false).trace_until_failure(),
            Err(ReplayError::NotTraced)
        );
        assert_eq!(
            probe(Extent::linear(0), false).trace_until_failure(),
            Err(ReplayError::NotTraced)
        );
        assert_eq!(
            probe(Extent::linear(8), false).trace_until_failure_in(0, 1),
            Err(ReplayError::NotTraced)
        );
    }

    #[test]
    fn the_bounded_form_searches_a_range_of_linear_element_indices() {
        // Linear index = x + 6 * (y + 2 * z): (5, 0, 0) is 5 and (1, 1, 0) is 7.
        let captured = probe(Extent::new(6, 2, 1), true);
        let found = |first, count| {
            captured
                .trace_until_failure_in(first, count)
                .unwrap()
                .map(|trace| trace.element)
        };
        assert_eq!(found(0, usize::MAX), Some([5, 0, 0]));
        assert_eq!(found(0, 5), None);
        assert_eq!(found(5, 1), Some([5, 0, 0]));
        assert_eq!(found(6, 6), Some([1, 1, 0]));
        assert_eq!(found(6, 1), None);
        assert_eq!(found(8, 3), None);
        assert_eq!(found(8, 4), Some([5, 1, 0]));
        // An empty range, a start at or past the end, and a count that runs past the end are cut to the extent.
        assert_eq!(found(0, 0), None);
        assert_eq!(found(12, 3), None);
        assert_eq!(found(usize::MAX, 1), None);
        assert_eq!(found(7, usize::MAX), Some([1, 1, 0]));
        assert_eq!(
            captured.trace_until_failure().unwrap().map(|t| t.element),
            found(0, usize::MAX)
        );
    }

    #[test]
    fn each_element_is_replayed_alone_over_the_captured_state() {
        // Element 0 writes cells[0] = 10; element 1 asserts that cells[0] is still the captured 0. A walk that
        // accumulated state (as `run_all` does) would fail at element 1.
        let captured = probe_with(Extent::linear(3), true, vec![cells_slot()], chain_replay);
        assert_eq!(captured.trace_until_failure(), Ok(None));
        // The buffers end as the last element's writes over the captured state: not [10, 11, 12, 0].
        assert_eq!(
            captured.buffer::<u32>("cells").unwrap().read(),
            vec![0, 0, 12, 0]
        );
        // The twin's own launch does accumulate, and fails at element 1.
        let launch = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| captured.run_all()));
        assert!(launch.is_err());
    }
}
