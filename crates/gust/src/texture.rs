//! Textures and samplers in the GUST dialect (decision D64, slice mx.t1).
//!
//! This module holds three things, none of which names a `wgpu` type (D02):
//!
//! - **The formats.** [`Format`] is the closed list of texel formats of the dialect and [`TextureFormat`] the sealed
//!   trait of its marker types ([`R32Uint`] to [`Rgba16Float`]), which tie a format to the Rust type of one texel.
//!   `gust-compute-wgpu` maps [`Format`] to `wgpu::TextureFormat` in one place.
//! - **The host-side vocabulary.** [`TextureUse`] (what a texture may be used for), [`SamplerOptions`], [`Filter`] and
//!   [`Address`].
//! - **The kernel-side types.** [`Texture2D`], [`StorageTexture2D`], [`WriteTexture2D`] and [`Sampler`] are what a
//!   `#[gpu_module]` kernel's parameters are in the Rust shadow body, as `Storage` and `StorageMut` are for buffers.
//!   They are views over host memory: the CPU twin builds them from a
//!   [`CpuTexture2d`](crate::cpu::texture::CpuTexture2d) and runs the shadow body, so they carry the twin's semantics
//!   of `load`, `store` and `sample`, written in [`cpu::texture`](crate::cpu::texture) (the conventions) and in
//!   `docs/SEMANTICS.md`.
//!
//! | Kernel parameter | Access | Methods |
//! | --- | --- | --- |
//! | `Texture2D<T>` | sampled, read | `load`, `sample` (float `T`), `width`, `height` |
//! | `StorageTexture2D<F>` (`R32Uint`, `R32Sint`, `R32Float`) | storage read-write | `load`, `store`, `width`, `height` |
//! | `WriteTexture2D<F>` (any format of the list) | storage write-only | `store`, `width`, `height` |
//! | `Sampler` | none | the argument of `sample` |
//!
//! Coordinates are `u32` texel addresses and an out-of-range one panics on the twin ("index out of bounds", as
//! KM-11 does for a buffer); `sample` takes normalised `f32` coordinates. The twin's `load` and `store` are exact; its
//! `sample` is the formula of the WGSL specification and lies outside the exact contract (D22, D39).
#![warn(missing_docs)]

use core::fmt;
use core::marker::PhantomData;
use core::ops::BitOr;
use std::borrow::Cow;

use crate::cpu::texture::{sample_2d, texel_index};
use crate::math::{IVec2, IVec4, UVec2, UVec4, Vec2, Vec4};
use crate::{GpuPod, pod_slice_as_bytes};

mod sealed {
    pub trait Sealed {}
}

/// The class of value a texture format yields when it is read: what a sampled `Texture2D<T>` parameter's `T` must
/// agree with (`f32` forms for [`Float`](Self::Float), `u32` for [`Uint`](Self::Uint), `i32` for [`Sint`](Self::Sint)).
///
/// ```
/// use gust::texture::{Format, SampleClass};
///
/// assert_eq!(Format::Rgba32Float.sample_class(), SampleClass::Float);
/// assert_eq!(SampleClass::Uint.name(), "u32");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SampleClass {
    /// `f32` texels: WGSL `texture_2d<f32>`.
    Float,
    /// `u32` texels: WGSL `texture_2d<u32>`. Integers are never filtered.
    Uint,
    /// `i32` texels: WGSL `texture_2d<i32>`. Integers are never filtered.
    Sint,
}

impl SampleClass {
    /// The class's name: `f32`, `u32` or `i32`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Float => "f32",
            Self::Uint => "u32",
            Self::Sint => "i32",
        }
    }
}

/// A texel format of the dialect: the nine 32-bit formats, whose store is unconverted (decisions D62 and D64), the
/// three 16-bit float formats `R16Float`, `Rgba16Float` and `Rg16Float` (D232, D345), and the 16-bit integer format
/// `R16Uint`. A 16-bit float format converts on store: a kernel and the host see `f32` lanes (`f32`, [`Vec2`],
/// [`Vec4`]) and the texture keeps `f16`. A value representable in `f16` is exact; any other is rounded by the device
/// on a kernel store (not specified by WGSL, so a documented limitation, D39), and by the host and the twin to nearest
/// even. `R16Uint` is seen as `u32`; a value above 65535 is outside its domain, and the host write and the twin keep
/// the low 16 bits (D39). `R16Float`, `Rg16Float` and `R16Uint` have no storage use: a kernel cannot write them on
/// core WebGPU, and the portable choices are `R32Float`, `Rg32Float`, `Rgba16Float` and `R32Uint`. The 8-bit formats
/// are not in the list.
///
/// The names follow WebGPU's format names, so `gust-compute-wgpu` maps a variant to a `wgpu::TextureFormat` with one
/// `match` arm each. The enum is `#[non_exhaustive]`: a later format is not a breaking change.
///
/// ```
/// use gust::texture::Format;
///
/// assert_eq!(Format::Rg32Float.name(), "rg32float");
/// assert_eq!(Format::from_name("r32uint"), Some(Format::R32Uint));
/// assert_eq!(Format::Rgba32Float.channels(), 4);
/// assert_eq!(Format::Rgba32Float.texel_bytes(), 16);
/// assert_eq!(Format::Rgba16Float.texel_bytes(), 8);
/// // Only the one-channel 32-bit formats are readable and writable by a kernel.
/// assert!(Format::R32Float.read_write());
/// assert!(!Format::Rg32Float.read_write());
/// assert!(!Format::R16Float.read_write());
/// assert!(!Format::Rg16Float.has_storage_use());
/// assert_eq!(Format::R16Uint.texel_bytes(), 2);
/// assert_eq!(Format::ALL.len(), 13);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Format {
    /// One `u32` channel.
    R32Uint,
    /// One `i32` channel.
    R32Sint,
    /// One `f32` channel.
    R32Float,
    /// Two `u32` channels.
    Rg32Uint,
    /// Two `i32` channels.
    Rg32Sint,
    /// Two `f32` channels.
    Rg32Float,
    /// Four `u32` channels.
    Rgba32Uint,
    /// Four `i32` channels.
    Rgba32Sint,
    /// Four `f32` channels.
    Rgba32Float,
    /// One `f16` channel, seen as `f32` by a kernel and the host. Sampled and a render target; no storage use in
    /// GUST, because wgpu guarantees none and GUST reads only the guaranteed table.
    R16Float,
    /// Four `f16` channels, seen as `Vec4` by a kernel and the host. Sampled, a render target and write-only storage.
    Rgba16Float,
    /// Two `f16` channels, seen as `Vec2` by a kernel and the host. Sampled and a render target; no storage use in
    /// GUST (wgpu guarantees none), so a kernel cannot write it on core WebGPU. Provisional (D344).
    Rg16Float,
    /// One 16-bit unsigned channel, seen as `u32` by a kernel and the host. Values above 65535 are outside the domain:
    /// the host write and the twin keep the low 16 bits (D39). Sampled and a render target; no storage use in GUST, so
    /// a kernel cannot write it on core WebGPU. Not filterable and not blendable. Provisional (D344).
    R16Uint,
}

impl Format {
    /// Every format of the dialect, in the order of the enum.
    pub const ALL: &'static [Self] = &[
        Self::R32Uint,
        Self::R32Sint,
        Self::R32Float,
        Self::Rg32Uint,
        Self::Rg32Sint,
        Self::Rg32Float,
        Self::Rgba32Uint,
        Self::Rgba32Sint,
        Self::Rgba32Float,
        Self::R16Float,
        Self::Rgba16Float,
        Self::Rg16Float,
        Self::R16Uint,
    ];

    /// WebGPU's name of the format, which is also its WGSL storage-texture format name: `r32uint`, `rg32float`, ...
    pub const fn name(self) -> &'static str {
        match self {
            Self::R32Uint => "r32uint",
            Self::R32Sint => "r32sint",
            Self::R32Float => "r32float",
            Self::Rg32Uint => "rg32uint",
            Self::Rg32Sint => "rg32sint",
            Self::Rg32Float => "rg32float",
            Self::Rgba32Uint => "rgba32uint",
            Self::Rgba32Sint => "rgba32sint",
            Self::Rgba32Float => "rgba32float",
            Self::R16Float => "r16float",
            Self::Rgba16Float => "rgba16float",
            Self::Rg16Float => "rg16float",
            Self::R16Uint => "r16uint",
        }
    }

    /// The format named `name` (the inverse of [`Format::name`]), or `None` for any other text.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|format| format.name() == name)
    }

    /// Slang's spelling of the format, the argument of `[format("..")]`: `r32ui`, `rg32f`, ...
    pub const fn slang_name(self) -> &'static str {
        match self {
            Self::R32Uint => "r32ui",
            Self::R32Sint => "r32i",
            Self::R32Float => "r32f",
            Self::Rg32Uint => "rg32ui",
            Self::Rg32Sint => "rg32i",
            Self::Rg32Float => "rg32f",
            Self::Rgba32Uint => "rgba32ui",
            Self::Rgba32Sint => "rgba32i",
            Self::Rgba32Float => "rgba32f",
            Self::R16Float => "r16f",
            Self::Rgba16Float => "rgba16f",
            Self::Rg16Float => "rg16f",
            Self::R16Uint => "r16ui",
        }
    }

    /// The number of channels: 1, 2 or 4.
    pub const fn channels(self) -> u32 {
        match self {
            Self::R32Uint | Self::R32Sint | Self::R32Float | Self::R16Float | Self::R16Uint => 1,
            Self::Rg32Uint | Self::Rg32Sint | Self::Rg32Float | Self::Rg16Float => 2,
            Self::Rgba32Uint | Self::Rgba32Sint | Self::Rgba32Float | Self::Rgba16Float => 4,
        }
    }

    /// The size of one stored texel in bytes: four per channel, two per channel of a 16-bit format.
    pub const fn texel_bytes(self) -> u32 {
        match self {
            Self::R16Float | Self::Rgba16Float | Self::Rg16Float | Self::R16Uint => {
                self.channels() * 2
            }
            _ => self.channels() * 4,
        }
    }

    /// The class of value a read of the format yields.
    pub const fn sample_class(self) -> SampleClass {
        match self {
            Self::R32Uint | Self::Rg32Uint | Self::Rgba32Uint | Self::R16Uint => SampleClass::Uint,
            Self::R32Sint | Self::Rg32Sint | Self::Rgba32Sint => SampleClass::Sint,
            Self::R32Float
            | Self::Rg32Float
            | Self::Rgba32Float
            | Self::R16Float
            | Self::Rgba16Float
            | Self::Rg16Float => SampleClass::Float,
        }
    }

    /// Whether a storage texture of the format may be read and written (`read_write`): WebGPU's baseline allows it
    /// for the `r32` formats only (decision D120 keeps the wider forms write-only). Every format but `R16Float`,
    /// `Rg16Float` and `R16Uint` may be written in the dialect; those three have no storage use in GUST, because wgpu
    /// guarantees none and GUST reads only the guaranteed table ([`has_storage_use`](Self::has_storage_use)).
    pub const fn read_write(self) -> bool {
        matches!(self, Self::R32Uint | Self::R32Sint | Self::R32Float)
    }

    /// Whether a kernel may bind a texture of the format as storage at all (`WriteTexture2D<F>`, and
    /// `StorageTexture2D<F>` for the `r32` formats). False for `R16Float`, `Rg16Float` and `R16Uint`: wgpu's
    /// guaranteed table gives them sampled and render-target uses only, so a kernel cannot write them on core WebGPU.
    /// The portable choices are `R32Float`, `Rg32Float`, `Rgba16Float` and `R32Uint`.
    ///
    /// ```
    /// use gust::texture::Format;
    ///
    /// assert!(Format::Rgba16Float.has_storage_use());
    /// assert!(!Format::R16Uint.has_storage_use());
    /// ```
    pub const fn has_storage_use(self) -> bool {
        !matches!(self, Self::R16Float | Self::Rg16Float | Self::R16Uint)
    }

    /// The texels of `bytes` stored in this format, as texels of type `T`: the decode of the marker of the format
    /// (`TextureFormat::decode`), chosen by the run-time format. `None` when `T` is not the texel type of the format
    /// (`f32` for `R32Float` and `R16Float`, `Vec4` for `Rgba32Float` and `Rgba16Float`, and so on). `bytes` must hold a
    /// whole number of stored texels. Used by capture, where a sampled texture has no format in the kernel.
    ///
    /// The `match` has no wildcard, so a new format does not compile until it has an arm.
    pub(crate) fn decode_texels<T: GpuPod>(self, bytes: &[u8]) -> Option<Vec<T>> {
        fn through<F: TextureFormat, T: GpuPod>(bytes: &[u8]) -> Option<Vec<T>> {
            if core::any::TypeId::of::<T>() != core::any::TypeId::of::<F::Texel>() {
                return None;
            }
            let decoded: Box<dyn core::any::Any> = Box::new(F::decode(bytes));
            decoded.downcast::<Vec<T>>().ok().map(|texels| *texels)
        }
        match self {
            Self::R32Uint => through::<R32Uint, T>(bytes),
            Self::R32Sint => through::<R32Sint, T>(bytes),
            Self::R32Float => through::<R32Float, T>(bytes),
            Self::Rg32Uint => through::<Rg32Uint, T>(bytes),
            Self::Rg32Sint => through::<Rg32Sint, T>(bytes),
            Self::Rg32Float => through::<Rg32Float, T>(bytes),
            Self::Rgba32Uint => through::<Rgba32Uint, T>(bytes),
            Self::Rgba32Sint => through::<Rgba32Sint, T>(bytes),
            Self::Rgba32Float => through::<Rgba32Float, T>(bytes),
            Self::R16Float => through::<R16Float, T>(bytes),
            Self::Rgba16Float => through::<Rgba16Float, T>(bytes),
            Self::Rg16Float => through::<Rg16Float, T>(bytes),
            Self::R16Uint => through::<R16Uint, T>(bytes),
        }
    }
}

impl fmt::Display for Format {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// The marker type of one [`Format`]: it ties the format to the Rust type of one texel. Sealed: the thirteen markers of
/// this module ([`R32Uint`] to [`Rgba32Float`], [`R16Float`], [`Rgba16Float`], [`Rg16Float`] and [`R16Uint`]) are the
/// only implementors.
///
/// ```
/// use gust::texture::{Format, R32Float, TextureFormat};
///
/// assert_eq!(R32Float::FORMAT, Format::R32Float);
/// assert_eq!(R32Float::BYTES, 4);
/// assert_eq!(R32Float::SLANG, "r32f");
/// assert!(R32Float::READ_WRITE);
/// let texel: <R32Float as TextureFormat>::Texel = 0.5;
/// assert_eq!(texel, 0.5_f32);
/// ```
pub trait TextureFormat: sealed::Sealed + 'static {
    /// The Rust type of one texel (`u32`, `Vec2`, `UVec4`, ...). It is the `Element` of the texture as a typed-call
    /// resource, and so a `GpuPod` of a non-zero size.
    type Texel: GpuPod + Default + fmt::Debug;
    /// The format.
    const FORMAT: Format;
    /// Slang's spelling of the format ([`Format::slang_name`]).
    const SLANG: &'static str;
    /// The size of one STORED texel in bytes: `size_of::<Self::Texel>()` for the 32-bit formats and half of it for the
    /// 16-bit float ones, whose texel is the `f32` form of the stored `f16` (a build-time assertion per marker).
    const BYTES: u32;
    /// Whether a storage texture of this format may be read and written ([`Format::read_write`]).
    const READ_WRITE: bool;

    /// The texel the format holds after a store of `texel`: the value itself for a 32-bit format, the value rounded to
    /// `f16` (nearest, ties to even) and widened again for a 16-bit float one. The CPU twin applies it on every write
    /// and store, so a twin texture only ever holds values the GPU texture can hold.
    ///
    /// ```
    /// use gust::texture::{R16Float, R32Float, TextureFormat};
    ///
    /// assert_eq!(R32Float::quantize(0.1), 0.1);
    /// assert_eq!(R16Float::quantize(1.0 + 2.0_f32.powi(-12)), 1.0);
    /// ```
    fn quantize(texel: Self::Texel) -> Self::Texel {
        texel
    }

    /// The bytes of `texels` as stored in the texture (native, which is little endian on every target wgpu supports; row-major, `BYTES` per texel): the texels
    /// themselves for a 32-bit format, their `f16` forms for a 16-bit float one. What a host upload sends.
    ///
    /// ```
    /// use gust::texture::{R16Float, TextureFormat};
    ///
    /// assert_eq!(R16Float::encode(&[1.0, -2.0]).as_ref(), [0x00, 0x3c, 0x00, 0xc0]);
    /// ```
    fn encode(texels: &[Self::Texel]) -> Cow<'_, [u8]> {
        Cow::Borrowed(pod_slice_as_bytes(texels))
    }

    /// The texels of stored bytes (the inverse of [`encode`](Self::encode)); `bytes` holds a whole number of stored
    /// texels. What a host readback decodes.
    ///
    /// ```
    /// use gust::texture::{R16Float, TextureFormat};
    ///
    /// assert_eq!(R16Float::decode(&[0x00, 0x3c, 0x00, 0xc0]), [1.0, -2.0]);
    /// ```
    fn decode(bytes: &[u8]) -> Vec<Self::Texel> {
        let size = size_of::<Self::Texel>();
        assert!(
            bytes.len().is_multiple_of(size),
            "{} bytes are not a whole number of {size}-byte texels",
            bytes.len()
        );
        let len = bytes.len() / size;
        let mut texels = Vec::<Self::Texel>::with_capacity(len);
        // SAFETY: `texels` owns correctly aligned storage for `len` values and `bytes` holds `len * size` bytes.
        // `GpuPod` guarantees every bit pattern is a valid value with no padding.
        unsafe {
            core::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                texels.as_mut_ptr().cast::<u8>(),
                bytes.len(),
            );
            texels.set_len(len);
        }
        texels
    }
}

/// `value` as `f16` bits, rounded to nearest with ties to even; an overflow is an infinity, and a NaN stays a NaN.
fn f16_bits_from_f32(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x007f_ffff;
    if exponent == 0xff {
        let payload = if mantissa == 0 {
            0
        } else {
            0x0200 | (mantissa >> 13) as u16
        };
        return sign | 0x7c00 | payload;
    }
    let unbiased = exponent - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased < -25 {
        return sign;
    }
    let (mut half, remainder, halfway) = if unbiased >= -14 {
        let half = (((unbiased + 15) as u32) << 10) | (mantissa >> 13);
        (half, mantissa & 0x1fff, 0x1000)
    } else {
        // A subnormal `f16`: the 24-bit significand shifted down to units of 2^-24.
        let shift = (-unbiased - 1) as u32;
        let full = mantissa | 0x0080_0000;
        (full >> shift, full & ((1 << shift) - 1), 1 << (shift - 1))
    };
    // A carry out of the mantissa lands in the exponent, which is the right result (up to infinity).
    if remainder > halfway || (remainder == halfway && half & 1 == 1) {
        half += 1;
    }
    sign | half as u16
}

/// The `f32` of `f16` bits: exact for every pattern.
fn f32_from_f16_bits(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x03ff);
    match exponent {
        0 => {
            // Zero or subnormal: `mantissa * 2^-24`, exact in `f32`.
            let magnitude = mantissa as f32 * (1.0 / 16_777_216.0);
            f32::from_bits(magnitude.to_bits() | sign)
        }
        31 => f32::from_bits(sign | 0x7f80_0000 | (mantissa << 13)),
        _ => f32::from_bits(sign | ((exponent + 112) << 23) | (mantissa << 13)),
    }
}

/// The stored bytes of `f16` lanes, little endian.
fn encode_f16_lanes(lanes: impl Iterator<Item = f32>) -> Vec<u8> {
    lanes
        .flat_map(|lane| f16_bits_from_f32(lane).to_le_bytes())
        .collect()
}

/// The `f32` lanes of stored `f16` bytes, little endian; `bytes` holds a whole number of lanes.
fn decode_f16_lanes(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ {
    assert!(
        bytes.len().is_multiple_of(2),
        "{} bytes are not a whole number of f16 lanes",
        bytes.len()
    );
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| f32_from_f16_bits(u16::from_le_bytes(*pair)))
}

/// A `u32` texel of a 16-bit unsigned format: the low 16 bits, which is what the texture keeps.
const fn mask_u16(texel: u32) -> u32 {
    texel & 0xffff
}

fn quantize_f16(value: f32) -> f32 {
    f32_from_f16_bits(f16_bits_from_f32(value))
}

/// A format a kernel may read and write through a [`StorageTexture2D`]: `R32Uint`, `R32Sint` and `R32Float`. Sealed.
///
/// A wider format is write-only in the dialect (D120), so `StorageTexture2D<Rg32Float>` is a compile error and
/// `WriteTexture2D<Rg32Float>` is the spelling.
///
/// ```
/// use gust::texture::{R32Uint, ReadWriteFormat};
///
/// fn readable_and_writable<F: ReadWriteFormat>() {}
/// readable_and_writable::<R32Uint>();
/// ```
pub trait ReadWriteFormat: TextureFormat {}

// One row per marker: the texel type, how many Rust texel bytes make one stored byte (1, or 2 for a 16-bit float
// format whose texel is the `f32` form), and the items of the `TextureFormat` impl that replace the defaults.
macro_rules! texture_formats {
    ($($(#[$meta:meta])* $Marker:ident => $Texel:ty, $widening:literal { $($item:item)* };)+) => {$(
        $(#[$meta])*
        #[doc = concat!(
            "\n```\nuse gust::texture::{Format, TextureFormat, ", stringify!($Marker), "};\n\n",
            "assert_eq!(<", stringify!($Marker), " as TextureFormat>::FORMAT, Format::", stringify!($Marker), ");\n```"
        )]
        #[derive(Clone, Copy, Debug)]
        pub enum $Marker {}

        impl sealed::Sealed for $Marker {}

        impl TextureFormat for $Marker {
            type Texel = $Texel;
            const FORMAT: Format = Format::$Marker;
            const SLANG: &'static str = Format::$Marker.slang_name();
            const BYTES: u32 = Format::$Marker.texel_bytes();
            const READ_WRITE: bool = Format::$Marker.read_write();
            $($item)*
        }

        // The bytes the format says and the bytes the Rust texel has are one number (up to the widening of a 16-bit
        // float format).
        const _: () = assert!(
            <$Marker as TextureFormat>::BYTES as usize * $widening == size_of::<$Texel>()
        );
    )+};
}

texture_formats! {
    /// Marker: [`Format::R32Uint`], texel `u32`.
    R32Uint => u32, 1 {};
    /// Marker: [`Format::R32Sint`], texel `i32`.
    R32Sint => i32, 1 {};
    /// Marker: [`Format::R32Float`], texel `f32`.
    R32Float => f32, 1 {};
    /// Marker: [`Format::Rg32Uint`], texel [`UVec2`].
    Rg32Uint => UVec2, 1 {};
    /// Marker: [`Format::Rg32Sint`], texel [`IVec2`].
    Rg32Sint => IVec2, 1 {};
    /// Marker: [`Format::Rg32Float`], texel [`Vec2`].
    Rg32Float => Vec2, 1 {};
    /// Marker: [`Format::Rgba32Uint`], texel [`UVec4`].
    Rgba32Uint => UVec4, 1 {};
    /// Marker: [`Format::Rgba32Sint`], texel [`IVec4`].
    Rgba32Sint => IVec4, 1 {};
    /// Marker: [`Format::Rgba32Float`], texel [`Vec4`].
    Rgba32Float => Vec4, 1 {};
    /// Marker: [`Format::R16Float`], texel `f32` (the stored texel is its `f16` form).
    R16Float => f32, 2 {
        fn quantize(texel: f32) -> f32 {
            quantize_f16(texel)
        }

        fn encode(texels: &[f32]) -> Cow<'_, [u8]> {
            Cow::Owned(encode_f16_lanes(texels.iter().copied()))
        }

        fn decode(bytes: &[u8]) -> Vec<f32> {
            decode_f16_lanes(bytes).collect()
        }
    };
    /// Marker: [`Format::Rgba16Float`], texel [`Vec4`] (the stored texel is its `f16` form).
    Rgba16Float => Vec4, 2 {
        fn quantize(texel: Vec4) -> Vec4 {
            Vec4::new(
                quantize_f16(texel.x),
                quantize_f16(texel.y),
                quantize_f16(texel.z),
                quantize_f16(texel.w),
            )
        }

        fn encode(texels: &[Vec4]) -> Cow<'_, [u8]> {
            Cow::Owned(encode_f16_lanes(
                texels.iter().flat_map(|t| [t.x, t.y, t.z, t.w]),
            ))
        }

        fn decode(bytes: &[u8]) -> Vec<Vec4> {
            let lanes: Vec<f32> = decode_f16_lanes(bytes).collect();
            assert!(
                lanes.len().is_multiple_of(4),
                "{} bytes are not a whole number of 8-byte texels",
                bytes.len()
            );
            lanes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|lane| Vec4::new(lane[0], lane[1], lane[2], lane[3]))
                .collect()
        }
    };
    /// Marker: [`Format::Rg16Float`], texel [`Vec2`] (the stored texel is its `f16` form).
    Rg16Float => Vec2, 2 {
        fn quantize(texel: Vec2) -> Vec2 {
            Vec2::new(quantize_f16(texel.x), quantize_f16(texel.y))
        }

        fn encode(texels: &[Vec2]) -> Cow<'_, [u8]> {
            Cow::Owned(encode_f16_lanes(texels.iter().flat_map(|t| [t.x, t.y])))
        }

        fn decode(bytes: &[u8]) -> Vec<Vec2> {
            let lanes: Vec<f32> = decode_f16_lanes(bytes).collect();
            assert!(
                lanes.len().is_multiple_of(2),
                "{} bytes are not a whole number of 4-byte texels",
                bytes.len()
            );
            lanes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|lane| Vec2::new(lane[0], lane[1]))
                .collect()
        }
    };
    /// Marker: [`Format::R16Uint`], texel `u32` (the stored texel is its low 16 bits; a larger value is outside the
    /// domain).
    R16Uint => u32, 2 {
        fn quantize(texel: u32) -> u32 {
            mask_u16(texel)
        }

        fn encode(texels: &[u32]) -> Cow<'_, [u8]> {
            Cow::Owned(
                texels
                    .iter()
                    .flat_map(|&texel| (mask_u16(texel) as u16).to_le_bytes())
                    .collect(),
            )
        }

        fn decode(bytes: &[u8]) -> Vec<u32> {
            assert!(
                bytes.len().is_multiple_of(2),
                "{} bytes are not a whole number of 2-byte texels",
                bytes.len()
            );
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| u32::from(u16::from_le_bytes(*pair)))
                .collect()
        }
    };
}

impl ReadWriteFormat for R32Uint {}
impl ReadWriteFormat for R32Sint {}
impl ReadWriteFormat for R32Float {}

/// A texel type that can be filtered: `f32`, [`Vec2`] and [`Vec4`] (the float formats). Sealed. `Texture2D<u32>` and
/// `Texture2D<i32>` have no `sample`: integer texels are never filtered.
///
/// ```
/// use gust::texture::Filterable;
///
/// assert_eq!(f32::lerp(0.0, 10.0, 0.25), 2.5);
/// ```
pub trait Filterable: sealed::Sealed + Copy {
    /// `a + (b - a) * t` per channel, in `f32` (the interpolation of the twin's linear filter, written in
    /// [`cpu::texture`](crate::cpu::texture)).
    fn lerp(a: Self, b: Self, t: f32) -> Self;
}

impl sealed::Sealed for f32 {}
impl sealed::Sealed for Vec2 {}
impl sealed::Sealed for Vec4 {}

fn lerp1(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

impl Filterable for f32 {
    fn lerp(a: Self, b: Self, t: f32) -> Self {
        lerp1(a, b, t)
    }
}

impl Filterable for Vec2 {
    fn lerp(a: Self, b: Self, t: f32) -> Self {
        Vec2::new(lerp1(a.x, b.x, t), lerp1(a.y, b.y, t))
    }
}

impl Filterable for Vec4 {
    fn lerp(a: Self, b: Self, t: f32) -> Self {
        Vec4::new(
            lerp1(a.x, b.x, t),
            lerp1(a.y, b.y, t),
            lerp1(a.z, b.z, t),
            lerp1(a.w, b.w, t),
        )
    }
}

/// What a texture may be used for: a set of the flags [`SAMPLED`](Self::SAMPLED), [`STORAGE`](Self::STORAGE) and
/// [`TARGET`](Self::TARGET), combined with `|`. A host texture always can be copied from and to; the flags are the
/// uses a backend must enable when it creates the texture. A backend checks the use of a bound texture against the
/// kernel parameter at submit (`TextureUse` errors).
///
/// ```
/// use gust::TextureUse;
///
/// let both = TextureUse::SAMPLED | TextureUse::STORAGE;
/// assert!(both.contains(TextureUse::SAMPLED));
/// assert!(!both.contains(TextureUse::TARGET));
/// assert_eq!(both.bits(), 3);
/// assert!(TextureUse::NONE.is_empty());
/// assert_eq!(TextureUse::SAMPLED.union(TextureUse::TARGET).bits(), 5);
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TextureUse(u8);

impl TextureUse {
    /// No use beyond the copies every texture has.
    pub const NONE: Self = Self(0);
    /// Read by a kernel as a sampled `Texture2D<T>`.
    pub const SAMPLED: Self = Self(1);
    /// Read and written by a kernel as a `StorageTexture2D<F>` or written as a `WriteTexture2D<F>`.
    pub const STORAGE: Self = Self(2);
    /// A render-target attachment (the pixel shape of Breeze; not used by a kernel in MX).
    pub const TARGET: Self = Self(4);

    /// Whether every flag of `other` is set in `self`.
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    /// Whether no flag is set.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// The flags as bits: `SAMPLED` is 1, `STORAGE` 2 and `TARGET` 4.
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// The union of two sets (the `|` operator as a `const fn`).
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl BitOr for TextureUse {
    type Output = Self;

    fn bitor(self, other: Self) -> Self {
        self.union(other)
    }
}

impl fmt::Debug for TextureUse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_empty() {
            return f.write_str("TextureUse(NONE)");
        }
        let mut separator = "TextureUse(";
        for (flag, name) in [
            (Self::SAMPLED, "SAMPLED"),
            (Self::STORAGE, "STORAGE"),
            (Self::TARGET, "TARGET"),
        ] {
            if self.contains(flag) {
                write!(f, "{separator}{name}")?;
                separator = " | ";
            }
        }
        f.write_str(")")
    }
}

/// The number of mip levels of a full chain for a texture of `width` by `height` texels: `floor(log2(max(width,
/// height))) + 1`, so a 64 by 16 texture has 7 levels (64 by 16 down to 1 by 1). A zero side counts as one, so the
/// result is at least 1. It is a pure function (no device) and the upper limit of
/// [`TextureOptions::with_mip_levels`]. Provisional (D344).
///
/// ```
/// use gust::texture::full_mip_levels;
///
/// assert_eq!(full_mip_levels(1, 1), 1);
/// assert_eq!(full_mip_levels(64, 16), 7);
/// assert_eq!(full_mip_levels(5, 9), 4);
/// ```
pub const fn full_mip_levels(width: u32, height: u32) -> u32 {
    let larger = if width > height { width } else { height };
    if larger == 0 {
        1
    } else {
        u32::BITS - larger.leading_zeros()
    }
}

/// What a texture constructor takes beside the size: the uses, the mip levels and the array layers. Both devices take
/// it: `gust_wgpu::OwnedTexture2d`'s constructors and [`CpuDevice::texture_2d_set`](crate::cpu::CpuDevice::texture_2d_set).
/// It is `#[non_exhaustive]`, so a field added later breaks no caller; build it with [`new`](Self::new) and the `with_`
/// methods. A [`TextureUse`] converts into it, and then the texture has one level and one layer. Provisional (D344).
///
/// A texture with more than one level or layer is bound one level or layer at a time (`level(k)`, `layer(i)`,
/// `sub(level, layer)` on the GPU texture; the twin's set hands out one plain texture per level and layer).
///
/// ```
/// use gust::TextureUse;
/// use gust::texture::TextureOptions;
///
/// let options = TextureOptions::new().with_uses(TextureUse::SAMPLED | TextureUse::TARGET);
/// assert_eq!(options.uses(), TextureUse::SAMPLED | TextureUse::TARGET);
/// assert_eq!((options.mip_levels(), options.layers()), (1, 1));
/// assert_eq!(TextureOptions::from(TextureUse::STORAGE).uses(), TextureUse::STORAGE);
/// assert_eq!(TextureOptions::default().uses(), TextureUse::NONE);
///
/// let chain = TextureOptions::new().with_mip_levels(3).with_layers(2);
/// assert_eq!((chain.mip_levels(), chain.layers()), (3, 2));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct TextureOptions {
    uses: TextureUse,
    mip_levels: u32,
    layers: u32,
}

impl Default for TextureOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl TextureOptions {
    /// Options with no use beyond the copies every texture has ([`TextureUse::NONE`]), one mip level and one layer.
    pub const fn new() -> Self {
        Self {
            uses: TextureUse::NONE,
            mip_levels: 1,
            layers: 1,
        }
    }

    /// The same options with the uses `uses`: `SAMPLED` for a `Texture2D` parameter, `STORAGE` for a
    /// `StorageTexture2D` or `WriteTexture2D` one, `TARGET` for a render attachment. The format must allow them.
    #[must_use]
    pub const fn with_uses(mut self, uses: TextureUse) -> Self {
        self.uses = uses;
        self
    }

    /// The same options with `levels` mip levels. A constructor accepts `1` to [`full_mip_levels`] of the texture's
    /// size; zero, or more than that, is refused before any allocation.
    #[must_use]
    pub const fn with_mip_levels(mut self, levels: u32) -> Self {
        self.mip_levels = levels;
        self
    }

    /// The same options with `layers` array layers. A constructor accepts `1` to the device's limit (WebGPU's default
    /// is 256, which the twin uses); zero, or more than that, is refused before any allocation.
    #[must_use]
    pub const fn with_layers(mut self, layers: u32) -> Self {
        self.layers = layers;
        self
    }

    /// The uses.
    pub const fn uses(&self) -> TextureUse {
        self.uses
    }

    /// The number of mip levels asked for (1 unless set).
    pub const fn mip_levels(&self) -> u32 {
        self.mip_levels
    }

    /// The number of array layers asked for (1 unless set).
    pub const fn layers(&self) -> u32 {
        self.layers
    }
}

impl From<TextureUse> for TextureOptions {
    fn from(uses: TextureUse) -> Self {
        Self::new().with_uses(uses)
    }
}

/// How a sampler reads between texels.
///
/// ```
/// use gust::texture::{Address, Filter};
/// use gust::{Sampler, SamplerOptions, Texture2D};
///
/// assert_eq!(Filter::default(), Filter::Nearest);
/// let texels = [1.0_f32, 2.0];
/// let texture = Texture2D::new(&texels, 2, 1);
/// // Halfway between the two texel centres: `Linear` blends them, and `Nearest` takes the texel `0.4` falls in.
/// let linear = Sampler::new(SamplerOptions::new(Filter::Linear, Address::ClampToEdge));
/// let nearest = Sampler::new(SamplerOptions::new(Filter::Nearest, Address::ClampToEdge));
/// assert_eq!(texture.sample(linear, 0.5, 0.5), 1.5);
/// assert_eq!(texture.sample(nearest, 0.4, 0.5), 1.0);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Filter {
    /// The texel the coordinate falls in. Exact on the twin; a GPU may pick the neighbour when the coordinate is
    /// within one ulp of a texel edge.
    #[default]
    Nearest,
    /// Bilinear interpolation of the four nearest texels. A 32-bit float texture is linearly filterable only on a
    /// device that enabled `float32-filterable` (decision D64); the twin does not depend on the device.
    Linear,
}

/// What a sampler does with a coordinate outside `[0, 1]`.
///
/// ```
/// use gust::texture::{Address, Filter};
/// use gust::{Sampler, SamplerOptions, Texture2D};
///
/// assert_eq!(Address::default(), Address::ClampToEdge);
/// let texels = [1.0_f32, 2.0];
/// let texture = Texture2D::new(&texels, 2, 1);
/// // `1.2` is past the right edge: `ClampToEdge` reads the last texel, `Repeat` wraps to `0.2`, in the first.
/// let clamp = Sampler::new(SamplerOptions::new(Filter::Nearest, Address::ClampToEdge));
/// let repeat = Sampler::new(SamplerOptions::new(Filter::Nearest, Address::Repeat));
/// assert_eq!(texture.sample(clamp, 1.2, 0.5), 2.0);
/// assert_eq!(texture.sample(repeat, 1.2, 0.5), 1.0);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Address {
    /// The coordinate is clamped to `[0, 1]`: the edge texel repeats.
    #[default]
    ClampToEdge,
    /// The coordinate wraps: `u - floor(u)`.
    Repeat,
}

/// The state of a sampler: its [`Filter`] and its [`Address`] mode (the same mode on both axes).
///
/// The struct is `#[non_exhaustive]`, so a later release can add a field (a border colour, an anisotropy) without
/// breaking a caller. Build one with [`new`](Self::new), or from [`SamplerOptions::default()`](Default::default) and
/// [`with_filter`](Self::with_filter) and [`with_address`](Self::with_address); the fields stay public to read.
///
/// ```
/// use gust::SamplerOptions;
/// use gust::texture::{Address, Filter};
///
/// let options = SamplerOptions::default()
///     .with_filter(Filter::Linear)
///     .with_address(Address::Repeat);
/// assert_eq!(options, SamplerOptions::new(Filter::Linear, Address::Repeat));
/// assert_eq!(options.filter, Filter::Linear);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct SamplerOptions {
    /// How the sampler reads between texels.
    pub filter: Filter,
    /// What it does outside `[0, 1]`.
    pub address: Address,
    /// How the sampler reads between mip levels: [`Filter::Nearest`] (the default) takes the nearest level,
    /// [`Filter::Linear`] blends the two neighbouring levels (trilinear, with a linear `filter`). Only a pass of your
    /// own that samples the whole chain through `GpuSampler::as_wgpu_sampler` reads it: a kernel's `sample` reads level
    /// 0 of the level it is bound to, and the CPU twin ignores it. A non-nearest mip filter binds, like a linear
    /// `filter`, only on a device with `float32-filterable` (provisional, D344).
    pub mip_filter: Filter,
}

impl SamplerOptions {
    /// Options with the given filter and address mode, and a nearest mip filter.
    pub const fn new(filter: Filter, address: Address) -> Self {
        Self {
            filter,
            address,
            mip_filter: Filter::Nearest,
        }
    }

    /// These options with the mip filter replaced by `mip_filter` (see the field).
    #[must_use]
    pub const fn with_mip_filter(mut self, mip_filter: Filter) -> Self {
        self.mip_filter = mip_filter;
        self
    }

    /// These options with the filter replaced by `filter`.
    #[must_use]
    pub const fn with_filter(mut self, filter: Filter) -> Self {
        self.filter = filter;
        self
    }

    /// These options with the address mode replaced by `address`.
    #[must_use]
    pub const fn with_address(mut self, address: Address) -> Self {
        self.address = address;
        self
    }
}

/// Rust shadow of Slang's `SamplerState`: the `Sampler` parameter of a kernel, the argument of
/// [`Texture2D::sample`]. It is `Copy`, carries its [`SamplerOptions`] and does nothing else.
///
/// ```
/// use gust::{Sampler, SamplerOptions, Texture2D};
///
/// let texels = [1.0_f32, 2.0];
/// let texture = Texture2D::new(&texels, 2, 1);
/// let sampler = Sampler::new(SamplerOptions::default());
/// assert_eq!(sampler.options(), SamplerOptions::default());
/// // Nearest filtering, clamped: a coordinate past the right edge reads the last texel.
/// assert_eq!(texture.sample(sampler, 1.2, 0.5), 2.0);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sampler {
    options: SamplerOptions,
}

impl Sampler {
    /// A sampler with the given options.
    pub const fn new(options: SamplerOptions) -> Self {
        Self { options }
    }

    /// The sampler's options.
    pub const fn options(&self) -> SamplerOptions {
        self.options
    }
}

/// `width * height` as a texel count, or a panic when `texels` is not exactly that long.
fn check_view(len: usize, width: u32, height: u32) {
    assert!(
        u64::from(width) * u64::from(height) == len as u64,
        "a texture view of {width}x{height} texels needs {} texels, got {len}",
        u64::from(width) * u64::from(height)
    );
}

/// Rust shadow of Slang's `Texture2D<T>`: a sampled, read-only 2-D texture. `T` is `f32`, `u32`, `i32`, [`Vec2`] or
/// [`Vec4`] (and their integer forms), the value a read yields.
///
/// Row-major: texel `(x, y)` is `texels[y * width + x]`. [`load`](Self::load) reads one texel at integer
/// coordinates (level 0) and panics outside the texture; [`sample`](Self::sample) is the filtered read of a float
/// texture.
///
/// ```
/// use gust::Texture2D;
///
/// let texels = [1_u32, 2, 3, 4, 5, 6];
/// let texture = Texture2D::new(&texels, 3, 2);
/// assert_eq!((texture.width(), texture.height()), (3, 2));
/// assert_eq!(texture.load(1, 1), 5);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Texture2D<'a, T> {
    texels: &'a [T],
    width: u32,
    height: u32,
}

impl<'a, T> Texture2D<'a, T> {
    /// A view over `texels`, row-major, `width * height` of them (a panic otherwise).
    pub fn new(texels: &'a [T], width: u32, height: u32) -> Self {
        check_view(texels.len(), width, height);
        Self {
            texels,
            width,
            height,
        }
    }

    /// The width in texels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// The height in texels.
    pub fn height(&self) -> u32 {
        self.height
    }
}

impl<T: Copy> Texture2D<'_, T> {
    /// The texel at `(x, y)`, exact. Panics ("index out of bounds") when `x >= width` or `y >= height`, as an
    /// out-of-bounds buffer index does (KM-11); the GPU's outcome there is unspecified.
    pub fn load(&self, x: u32, y: u32) -> T {
        self.texels[texel_index(x, y, self.width, self.height)]
    }
}

impl<T: Filterable> Texture2D<'_, T> {
    /// The filtered read at normalised coordinates `(u, v)` of level 0 through `sampler`: the formula of the WGSL
    /// specification as written in [`cpu::texture`](crate::cpu::texture). It is outside the exact contract (D64): a GPU
    /// may differ in the weights' precision and in the clamping of the coordinate, and the difference is documented,
    /// not chased (D39).
    pub fn sample(&self, sampler: Sampler, u: f32, v: f32) -> T {
        sample_2d(self.texels, self.width, self.height, sampler.options, u, v)
    }
}

/// Rust shadow of a Slang read-write storage texture (`[format("..")] RWTexture2D<T>`): the
/// `StorageTexture2D<F>` parameter of a kernel, with `F` one of [`R32Uint`], [`R32Sint`] and [`R32Float`]
/// ([`ReadWriteFormat`]).
///
/// ```
/// use gust::StorageTexture2D;
/// use gust::texture::R32Uint;
///
/// let mut texels = [0_u32; 4];
/// let mut texture = StorageTexture2D::<R32Uint>::new(&mut texels, 2, 2);
/// texture.store(1, 0, 7);
/// assert_eq!(texture.load(1, 0), 7);
/// assert_eq!((texture.width(), texture.height()), (2, 2));
/// ```
pub struct StorageTexture2D<'a, F: ReadWriteFormat> {
    texels: &'a mut [F::Texel],
    width: u32,
    height: u32,
    _format: PhantomData<fn() -> F>,
}

impl<'a, F: ReadWriteFormat> StorageTexture2D<'a, F> {
    /// A view over `texels`, row-major, `width * height` of them (a panic otherwise).
    pub fn new(texels: &'a mut [F::Texel], width: u32, height: u32) -> Self {
        check_view(texels.len(), width, height);
        Self {
            texels,
            width,
            height,
            _format: PhantomData,
        }
    }

    /// The width in texels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// The height in texels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// The texel at `(x, y)`; panics ("index out of bounds") outside the texture.
    pub fn load(&self, x: u32, y: u32) -> F::Texel {
        self.texels[texel_index(x, y, self.width, self.height)]
    }

    /// Replace the texel at `(x, y)`; panics ("index out of bounds") outside the texture.
    pub fn store(&mut self, x: u32, y: u32, value: F::Texel) {
        self.texels[texel_index(x, y, self.width, self.height)] = F::quantize(value);
    }
}

impl<F: ReadWriteFormat> fmt::Debug for StorageTexture2D<'_, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StorageTexture2D")
            .field("format", &F::FORMAT)
            .field("width", &self.width)
            .field("height", &self.height)
            .finish_non_exhaustive()
    }
}

/// Rust shadow of a Slang write-only storage texture (`[format("..")] WTexture2D<T>` with `.Store`): the
/// `WriteTexture2D<F>` parameter of a kernel, with `F` any format of the dialect. It has no `load`: a wider format
/// than the `r32` ones cannot be read and written (D120).
///
/// ```
/// use gust::WriteTexture2D;
/// use gust::math::Vec2;
/// use gust::texture::Rg32Float;
///
/// let mut texels = [Vec2::new(0.0, 0.0); 2];
/// let mut texture = WriteTexture2D::<Rg32Float>::new(&mut texels, 2, 1);
/// texture.store(1, 0, Vec2::new(3.0, 4.0));
/// assert_eq!((texture.width(), texture.height()), (2, 1));
/// assert_eq!((texels[1].x, texels[1].y), (3.0, 4.0));
/// ```
pub struct WriteTexture2D<'a, F: TextureFormat> {
    texels: &'a mut [F::Texel],
    width: u32,
    height: u32,
    _format: PhantomData<fn() -> F>,
}

impl<'a, F: TextureFormat> WriteTexture2D<'a, F> {
    /// A view over `texels`, row-major, `width * height` of them (a panic otherwise).
    pub fn new(texels: &'a mut [F::Texel], width: u32, height: u32) -> Self {
        check_view(texels.len(), width, height);
        Self {
            texels,
            width,
            height,
            _format: PhantomData,
        }
    }

    /// The width in texels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// The height in texels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Replace the texel at `(x, y)`; panics ("index out of bounds") outside the texture.
    pub fn store(&mut self, x: u32, y: u32, value: F::Texel) {
        self.texels[texel_index(x, y, self.width, self.height)] = F::quantize(value);
    }
}

impl<F: TextureFormat> fmt::Debug for WriteTexture2D<'_, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WriteTexture2D")
            .field("format", &F::FORMAT)
            .field("width", &self.width)
            .field("height", &self.height)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_format_has_the_name_bytes_and_class_the_dialect_gives_it() {
        // (format, WebGPU name, Slang name, channels, class, read_write), written out by hand.
        let table = [
            (
                Format::R32Uint,
                "r32uint",
                "r32ui",
                1,
                SampleClass::Uint,
                true,
            ),
            (
                Format::R32Sint,
                "r32sint",
                "r32i",
                1,
                SampleClass::Sint,
                true,
            ),
            (
                Format::R32Float,
                "r32float",
                "r32f",
                1,
                SampleClass::Float,
                true,
            ),
            (
                Format::Rg32Uint,
                "rg32uint",
                "rg32ui",
                2,
                SampleClass::Uint,
                false,
            ),
            (
                Format::Rg32Sint,
                "rg32sint",
                "rg32i",
                2,
                SampleClass::Sint,
                false,
            ),
            (
                Format::Rg32Float,
                "rg32float",
                "rg32f",
                2,
                SampleClass::Float,
                false,
            ),
            (
                Format::Rgba32Uint,
                "rgba32uint",
                "rgba32ui",
                4,
                SampleClass::Uint,
                false,
            ),
            (
                Format::Rgba32Sint,
                "rgba32sint",
                "rgba32i",
                4,
                SampleClass::Sint,
                false,
            ),
            (
                Format::Rgba32Float,
                "rgba32float",
                "rgba32f",
                4,
                SampleClass::Float,
                false,
            ),
            (
                Format::R16Float,
                "r16float",
                "r16f",
                1,
                SampleClass::Float,
                false,
            ),
            (
                Format::Rgba16Float,
                "rgba16float",
                "rgba16f",
                4,
                SampleClass::Float,
                false,
            ),
            (
                Format::Rg16Float,
                "rg16float",
                "rg16f",
                2,
                SampleClass::Float,
                false,
            ),
            (
                Format::R16Uint,
                "r16uint",
                "r16ui",
                1,
                SampleClass::Uint,
                false,
            ),
        ];
        assert_eq!(table.len(), Format::ALL.len());
        for (index, (format, name, slang, channels, class, read_write)) in
            table.into_iter().enumerate()
        {
            assert_eq!(Format::ALL[index], format);
            assert_eq!(format.name(), name);
            assert_eq!(format.to_string(), name);
            assert_eq!(Format::from_name(name), Some(format));
            assert_eq!(format.slang_name(), slang);
            assert_eq!(format.channels(), channels);
            let lane_bytes = if name.contains("16") { 2 } else { 4 };
            assert_eq!(format.texel_bytes(), channels * lane_bytes);
            assert_eq!(format.sample_class(), class);
            assert_eq!(format.read_write(), read_write);
        }
        for other in ["", "R32Uint", "rgba8unorm", "r32uint "] {
            assert_eq!(Format::from_name(other), None, "{other:?}");
        }
        assert_eq!(SampleClass::Float.name(), "f32");
        assert_eq!(SampleClass::Uint.name(), "u32");
        assert_eq!(SampleClass::Sint.name(), "i32");
    }

    /// A marker agrees with its `Format` on every constant, and the texel type has the size the format says.
    fn marker<F: TextureFormat>(format: Format) {
        assert_eq!(F::FORMAT, format);
        assert_eq!(F::SLANG, format.slang_name());
        assert_eq!(F::BYTES, format.texel_bytes());
        assert_eq!(F::READ_WRITE, format.read_write());
        // The Rust texel has four bytes per channel (the `f32` form for a 16-bit float format, whose stored texel is
        // `BYTES` long).
        assert_eq!(size_of::<F::Texel>() as u32, format.channels() * 4);
        // The texel layout is the one of the storage ABI: the same type a buffer of these texels would have.
        assert_eq!(F::Texel::LAYOUT.size, format.channels() * 4);
    }

    #[test]
    fn the_thirteen_markers_agree_with_the_format_list() {
        assert_eq!(Format::R16Float.texel_bytes(), 2);
        assert_eq!(Format::Rgba16Float.texel_bytes(), 8);
        assert_eq!(Format::Rg16Float.texel_bytes(), 4);
        assert_eq!(Format::R16Uint.texel_bytes(), 2);
        marker::<R16Float>(Format::R16Float);
        marker::<Rgba16Float>(Format::Rgba16Float);
        marker::<Rg16Float>(Format::Rg16Float);
        marker::<R16Uint>(Format::R16Uint);
        marker::<R32Uint>(Format::R32Uint);
        marker::<R32Sint>(Format::R32Sint);
        marker::<R32Float>(Format::R32Float);
        marker::<Rg32Uint>(Format::Rg32Uint);
        marker::<Rg32Sint>(Format::Rg32Sint);
        marker::<Rg32Float>(Format::Rg32Float);
        marker::<Rgba32Uint>(Format::Rgba32Uint);
        marker::<Rgba32Sint>(Format::Rgba32Sint);
        marker::<Rgba32Float>(Format::Rgba32Float);
    }

    #[test]
    fn a_texture_use_is_a_set_of_flags() {
        let both = TextureUse::SAMPLED | TextureUse::STORAGE;
        assert!(both.contains(TextureUse::SAMPLED));
        assert!(both.contains(TextureUse::STORAGE));
        assert!(!both.contains(TextureUse::TARGET));
        assert!(both.contains(TextureUse::NONE));
        assert!(!TextureUse::SAMPLED.contains(both));
        assert_eq!(both.bits(), 3);
        assert!(TextureUse::NONE.is_empty());
        assert!(!both.is_empty());
        assert_eq!(TextureUse::default(), TextureUse::NONE);
        assert_eq!(format!("{both:?}"), "TextureUse(SAMPLED | STORAGE)");
        assert_eq!(format!("{:?}", TextureUse::NONE), "TextureUse(NONE)");
        assert_eq!(format!("{:?}", TextureUse::TARGET), "TextureUse(TARGET)");
    }

    #[test]
    fn sampler_options_default_to_nearest_and_clamp() {
        let defaults = SamplerOptions::default();
        assert_eq!(defaults.filter, Filter::Nearest);
        assert_eq!(defaults.address, Address::ClampToEdge);
        assert_eq!(
            SamplerOptions::new(Filter::Linear, Address::Repeat),
            SamplerOptions {
                filter: Filter::Linear,
                address: Address::Repeat,
                mip_filter: Filter::Nearest,
            }
        );
        assert_eq!(defaults.mip_filter, Filter::Nearest);
        assert_eq!(
            SamplerOptions::default()
                .with_mip_filter(Filter::Linear)
                .mip_filter,
            Filter::Linear
        );
        assert_eq!(
            SamplerOptions::default()
                .with_filter(Filter::Linear)
                .with_address(Address::Repeat),
            SamplerOptions::new(Filter::Linear, Address::Repeat)
        );
        let sampler = Sampler::new(SamplerOptions::new(Filter::Linear, Address::Repeat));
        assert_eq!(sampler.options().filter, Filter::Linear);
        assert_eq!(Sampler::default().options(), defaults);
    }

    #[test]
    fn a_sampled_view_loads_row_major_texels_and_reports_its_size() {
        // 3 wide, 2 high: texel (x, y) is 10 * y + x.
        let texels = [0u32, 1, 2, 10, 11, 12];
        let view = Texture2D::new(&texels, 3, 2);
        assert_eq!((view.width(), view.height()), (3, 2));
        assert_eq!(view.load(0, 0), 0);
        assert_eq!(view.load(2, 0), 2);
        assert_eq!(view.load(0, 1), 10);
        assert_eq!(view.load(2, 1), 12);
    }

    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn a_load_past_the_width_panics_even_when_the_flat_index_exists() {
        // (3, 0) is flat index 3, which exists in a 3x2 texture; the row is what is out of range.
        let texels = [0u32, 1, 2, 10, 11, 12];
        let _ = Texture2D::new(&texels, 3, 2).load(3, 0);
    }

    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn a_load_past_the_height_panics() {
        let texels = [0u32, 1, 2, 10, 11, 12];
        let _ = Texture2D::new(&texels, 3, 2).load(0, 2);
    }

    #[test]
    #[should_panic(expected = "needs 6 texels, got 5")]
    fn a_view_of_the_wrong_length_is_refused() {
        let texels = [0u32; 5];
        let _ = Texture2D::new(&texels, 3, 2);
    }

    #[test]
    fn a_storage_view_stores_and_loads_and_a_write_view_only_stores() {
        let mut texels = [0.0f32; 4];
        {
            let mut storage = StorageTexture2D::<R32Float>::new(&mut texels, 2, 2);
            storage.store(1, 0, 2.5);
            storage.store(0, 1, -1.0);
            assert_eq!(storage.load(1, 0), 2.5);
            assert_eq!(storage.load(0, 0), 0.0);
            assert_eq!((storage.width(), storage.height()), (2, 2));
            assert!(format!("{storage:?}").contains("R32Float"));
        }
        assert_eq!(texels, [0.0, 2.5, -1.0, 0.0]);

        let mut wide = [Vec4::default(); 2];
        {
            let mut write = WriteTexture2D::<Rgba32Float>::new(&mut wide, 2, 1);
            write.store(1, 0, Vec4::new(1.0, 2.0, 3.0, 4.0));
            assert_eq!((write.width(), write.height()), (2, 1));
            assert!(format!("{write:?}").contains("Rgba32Float"));
        }
        assert_eq!(wide[0].w, 0.0);
        assert_eq!(
            (wide[1].x, wide[1].y, wide[1].z, wide[1].w),
            (1.0, 2.0, 3.0, 4.0)
        );
    }

    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn a_store_outside_the_texture_panics() {
        let mut texels = [0u32; 4];
        StorageTexture2D::<R32Uint>::new(&mut texels, 2, 2).store(2, 1, 7);
    }

    #[test]
    fn every_f16_bit_pattern_survives_a_round_trip_through_f32() {
        for bits in 0..=u16::MAX {
            let wide = f32_from_f16_bits(bits);
            let back = f16_bits_from_f32(wide);
            if wide.is_nan() {
                assert!(
                    back & 0x7c00 == 0x7c00 && back & 0x03ff != 0,
                    "{bits:#06x} is a NaN and must stay one, got {back:#06x}"
                );
                assert_eq!(back & 0x8000, bits & 0x8000, "the sign of NaN {bits:#06x}");
            } else {
                assert_eq!(back, bits, "{bits:#06x} through {wide}");
            }
        }
    }

    /// The widening against the definition of the format, in `f64`, for all 65536 patterns: `(-1)^s * 2^(e-15) * (1 +
    /// m/1024)` for a normal, `(-1)^s * m * 2^-24` for a subnormal or a zero, an infinity and a NaN by the exponent 31.
    #[test]
    fn f32_from_f16_bits_matches_the_formula_in_f64() {
        for bits in 0..=u16::MAX {
            let negative = bits & 0x8000 != 0;
            let exponent = i32::from((bits >> 10) & 0x1f);
            let mantissa = f64::from(bits & 0x03ff);
            let sign = if negative { -1.0 } else { 1.0 };
            let wide = f32_from_f16_bits(bits);
            if exponent == 31 {
                if mantissa == 0.0 {
                    assert_eq!(wide, sign as f32 * f32::INFINITY, "{bits:#06x}");
                } else {
                    assert!(wide.is_nan(), "{bits:#06x} is a NaN");
                }
                continue;
            }
            let expected = if exponent == 0 {
                sign * mantissa * 2.0_f64.powi(-24)
            } else {
                sign * 2.0_f64.powi(exponent - 15) * (1.0 + mantissa / 1024.0)
            };
            assert_eq!(f64::from(wide), expected, "{bits:#06x}");
            assert_eq!(wide.is_sign_negative(), negative, "the sign of {bits:#06x}");
        }
    }

    /// The narrowing against a brute-force search: the non-negative finite `f16` values in order (and 65536, the
    /// value the next pattern, the infinity, stands in for), the nearest one by distance in `f64`, a tie to the even
    /// pattern. Every midpoint of two adjacent values and the `f32` neighbours of it, every value itself, past the range
    /// and both signs.
    #[test]
    fn f16_bits_from_f32_matches_a_nearest_even_search() {
        let values: Vec<f64> = (0..=0x7c00_u16)
            .map(|bits| {
                if bits == 0x7c00 {
                    65536.0
                } else {
                    f64::from(f32_from_f16_bits(bits))
                }
            })
            .collect();
        assert!(values.windows(2).all(|pair| pair[0] < pair[1]));
        let reference = |x: f32| -> u16 {
            let wide = f64::from(x);
            if wide >= 65536.0 {
                return 0x7c00;
            }
            let above = values.partition_point(|&value| value <= wide);
            let below = above - 1;
            let (down, up) = (wide - values[below], values[above] - wide);
            let pick = if down < up {
                below
            } else if up < down {
                above
            } else if below.is_multiple_of(2) {
                below
            } else {
                above
            };
            pick as u16
        };
        let mut checked = 0_u32;
        let mut check = |x: f32| {
            let expected = reference(x);
            assert_eq!(f16_bits_from_f32(x), expected, "{x:e}");
            assert_eq!(f16_bits_from_f32(-x), expected | 0x8000, "-{x:e}");
            checked += 1;
        };
        for pair in values.windows(2) {
            check(pair[0] as f32);
            let midpoint = ((pair[0] + pair[1]) / 2.0) as f32;
            assert_eq!(
                f64::from(midpoint),
                (pair[0] + pair[1]) / 2.0,
                "an exact midpoint"
            );
            check(midpoint);
            check(midpoint.next_up());
            check(midpoint.next_down());
        }
        for x in [65536.0_f32, 65537.0, 1.0e9, f32::MAX] {
            check(x);
        }
        assert_eq!(f16_bits_from_f32(f32::INFINITY), 0x7c00);
        assert_eq!(f16_bits_from_f32(f32::NEG_INFINITY), 0xfc00);
        assert!(checked > 4 * 0x7c00);
    }

    #[test]
    fn f32_inputs_round_to_f16_to_nearest_even() {
        let step = |exponent: i32| 2.0_f32.powi(exponent);
        // (input, expected f16 bits), written by hand from the f16 format.
        let table: [(f32, u16); 25] = [
            (0.0, 0x0000),
            (-0.0, 0x8000),
            (1.0, 0x3c00),
            (-2.0, 0xc000),
            (65504.0, 0x7bff),
            // Exactly halfway between 1.0 (even, 0x3c00) and 0x3c01: down to even.
            (1.0 + step(-11), 0x3c00),
            // Exactly halfway between 0x3c01 and 0x3c02 (even): up to even.
            (1.0 + 3.0 * step(-11), 0x3c02),
            // Just above and just below a tie.
            (1.0 + step(-11) + step(-20), 0x3c01),
            (1.0 + step(-11) - step(-20), 0x3c00),
            // Overflow: halfway between 65504 and 65536 ties to even, which is the infinity; a hair under rounds down.
            (65520.0, 0x7c00),
            (65519.996, 0x7bff),
            (1.0e30, 0x7c00),
            (-1.0e30, 0xfc00),
            (f32::INFINITY, 0x7c00),
            (f32::NEG_INFINITY, 0xfc00),
            // The subnormals of f16: the smallest is 2^-24, the largest 1023 * 2^-24; 2^-14 is the smallest normal.
            (step(-24), 0x0001),
            (-step(-24), 0x8001),
            (1023.0 * step(-24), 0x03ff),
            (step(-14), 0x0400),
            // Halfway below the smallest subnormal ties to even (zero); above it rounds up.
            (step(-25), 0x0000),
            (1.5 * step(-25), 0x0001),
            // Halfway between subnormals 1 and 2 ties to even (2); halfway between 2 and 3 ties to even (2).
            (3.0 * step(-25), 0x0002),
            (5.0 * step(-25), 0x0002),
            // The largest subnormal's upper tie carries into the smallest normal.
            (1023.5 * step(-24), 0x0400),
            // Below everything, including an f32 subnormal and the smallest f32 normal.
            (f32::MIN_POSITIVE, 0x0000),
        ];
        for (input, expected) in table {
            assert_eq!(
                f16_bits_from_f32(input),
                expected,
                "{input:e} -> {expected:#06x}"
            );
        }
        assert_eq!(f16_bits_from_f32(f32::from_bits(1)), 0x0000);
        assert!(f32_from_f16_bits(f16_bits_from_f32(f32::NAN)).is_nan());
    }

    #[test]
    fn the_sixteen_bit_markers_quantize_encode_and_decode_the_f16_form() {
        // A value that is not an f16 rounds on quantize; one that is stays.
        assert_eq!(R16Float::quantize(0.1), 0.099_975_586);
        assert_eq!(R16Float::quantize(0.5), 0.5);
        let wide = Vec4::new(1.0, 0.1, -3.5, 65504.0);
        let quantized = Rgba16Float::quantize(wide);
        assert_eq!(
            (quantized.x, quantized.y, quantized.z, quantized.w),
            (1.0, 0.099_975_586, -3.5, 65504.0)
        );
        let texels = [wide, Vec4::new(0.0, -0.0, 2.0, 0.25)];
        let bytes = Rgba16Float::encode(&texels);
        assert_eq!(bytes.len(), 16);
        let back = Rgba16Float::decode(&bytes);
        assert_eq!(back.len(), 2);
        assert_eq!((back[0].y, back[0].z), (0.099_975_586, -3.5));
        assert_eq!(
            (back[1].x.to_bits(), back[1].y.to_bits()),
            (0.0_f32.to_bits(), (-0.0_f32).to_bits())
        );
        // A 32-bit format encodes to its own bytes, borrowed, and decodes them back.
        let words = [1.5_f32, -2.0];
        let encoded = R32Float::encode(&words);
        assert!(matches!(encoded, Cow::Borrowed(_)));
        assert_eq!(R32Float::decode(&encoded), words);
    }

    #[test]
    fn rg16_float_and_r16_uint_quantize_encode_and_decode() {
        let pair = Rg16Float::quantize(Vec2::new(0.1, -65504.0));
        assert_eq!((pair.x, pair.y), (0.099_975_586, -65504.0));
        let source = [Vec2::new(1.0, -2.0), Vec2::new(0.5, 0.0)];
        let bytes = Rg16Float::encode(&source);
        assert_eq!(
            bytes.as_ref(),
            [0x00, 0x3c, 0x00, 0xc0, 0x00, 0x38, 0x00, 0x00]
        );
        let back = Rg16Float::decode(&bytes);
        assert_eq!(
            (back[0].x, back[0].y, back[1].x, back[1].y),
            (1.0, -2.0, 0.5, 0.0)
        );
        // A 16-bit unsigned texel keeps its low 16 bits: 65535 is the largest in the domain, 65536 wraps to 0.
        assert_eq!(R16Uint::quantize(65535), 65535);
        assert_eq!(R16Uint::quantize(65536), 0);
        assert_eq!(R16Uint::quantize(0x0001_0100 | 7), 0x0107);
        let encoded = R16Uint::encode(&[0, 1, 255, 256, 65534, 65535, 65537]);
        assert_eq!(
            encoded.as_ref(),
            [0, 0, 1, 0, 255, 0, 0, 1, 254, 255, 255, 255, 1, 0]
        );
        assert_eq!(R16Uint::decode(&encoded), [0, 1, 255, 256, 65534, 65535, 1]);
    }

    #[test]
    #[should_panic(expected = "whole number")]
    fn a_partial_texel_is_refused_by_the_two_channel_sixteen_bit_decode() {
        let _ = Rg16Float::decode(&[0; 2]);
    }

    #[test]
    #[should_panic(expected = "whole number")]
    fn a_trailing_odd_byte_is_refused_by_the_sixteen_bit_unsigned_decode() {
        let _ = R16Uint::decode(&[0, 1, 2]);
    }

    #[test]
    fn only_the_three_formats_without_storage_say_so() {
        let without: Vec<Format> = Format::ALL
            .iter()
            .copied()
            .filter(|format| !format.has_storage_use())
            .collect();
        assert_eq!(
            without,
            [Format::R16Float, Format::Rg16Float, Format::R16Uint]
        );
    }

    #[test]
    #[should_panic(expected = "whole number")]
    fn a_trailing_odd_byte_is_refused_by_the_sixteen_bit_decode() {
        let _ = R16Float::decode(&[0, 60, 0]);
    }

    #[test]
    #[should_panic(expected = "whole number")]
    fn a_partial_texel_is_refused_by_the_four_channel_sixteen_bit_decode() {
        let _ = Rgba16Float::decode(&[0; 6]);
    }

    #[test]
    fn a_twin_view_quantizes_a_store_to_a_sixteen_bit_format() {
        let mut texels = [Vec4::default(); 2];
        WriteTexture2D::<Rgba16Float>::new(&mut texels, 2, 1).store(
            1,
            0,
            Vec4::new(0.1, 0.5, 1.0e6, -0.0),
        );
        let texel = texels[1];
        assert_eq!(
            (texel.x, texel.y, texel.z, texel.w.to_bits()),
            (0.099_975_586, 0.5, f32::INFINITY, (-0.0_f32).to_bits())
        );
        assert_eq!(texels[0].x, 0.0);
    }

    /// The stored bytes of `texels` decode through the run-time format to the bits the marker's own `decode` gives, for
    /// the texel type of the format; any other texel type is `None`.
    fn decode_texels_agrees_with_the_marker<F: TextureFormat>(
        texels: &[F::Texel],
        seen: &mut Vec<Format>,
    ) {
        use core::any::TypeId;
        seen.push(F::FORMAT);
        let bytes = F::encode(texels).into_owned();
        assert_eq!(bytes.len(), texels.len() * F::BYTES as usize);
        let direct = F::decode(&bytes);
        let erased = F::FORMAT
            .decode_texels::<F::Texel>(&bytes)
            .unwrap_or_else(|| panic!("{} did not decode to its own texel type", F::FORMAT));
        assert_eq!(
            pod_slice_as_bytes(&erased),
            pod_slice_as_bytes(&direct),
            "{}",
            F::FORMAT
        );
        // The edge values are all representable, so the decode is also the quantized input, bit for bit.
        let quantized: Vec<F::Texel> = texels.iter().map(|&texel| F::quantize(texel)).collect();
        assert_eq!(
            pod_slice_as_bytes(&erased),
            pod_slice_as_bytes(&quantized),
            "{} (quantized)",
            F::FORMAT
        );
        let is_f32 = TypeId::of::<F::Texel>() == TypeId::of::<f32>();
        assert_eq!(F::FORMAT.decode_texels::<f32>(&bytes).is_some(), is_f32);
        let is_vec4 = TypeId::of::<F::Texel>() == TypeId::of::<Vec4>();
        assert_eq!(F::FORMAT.decode_texels::<Vec4>(&bytes).is_some(), is_vec4);
        let is_u32 = TypeId::of::<F::Texel>() == TypeId::of::<u32>();
        assert_eq!(F::FORMAT.decode_texels::<u32>(&bytes).is_some(), is_u32);
    }

    #[test]
    fn decode_texels_covers_every_format_and_matches_the_marker() {
        let mut seen = Vec::new();
        // The f32 edge set: zero, signs, the largest finite, infinities, a subnormal and a quiet NaN with a payload.
        let floats = [
            0.0,
            -0.0,
            1.0,
            -2.5,
            f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(1),
            f32::from_bits(0x7fc1_2345),
        ];
        // The f16 edge set (every value exactly representable, quiet NaN only): the largest finite, the smallest
        // subnormal, the smallest normal, signed zero and infinities.
        let halves = [
            0.0,
            -0.0,
            1.0,
            -2.0,
            65504.0,
            -65504.0,
            5.960_464_5e-8,
            6.103_515_6e-5,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        let uints = [0u32, 1, 7, u32::MAX, 0x8000_0000];
        let sints = [0i32, 1, -1, i32::MIN, i32::MAX];
        let f = |i: usize| floats[i % floats.len()];
        let h = |i: usize| halves[i % halves.len()];
        let u = |i: usize| uints[i % uints.len()];
        let s = |i: usize| sints[i % sints.len()];
        decode_texels_agrees_with_the_marker::<R32Uint>(
            &(0..5).map(u).collect::<Vec<_>>(),
            &mut seen,
        );
        decode_texels_agrees_with_the_marker::<R32Sint>(
            &(0..5).map(s).collect::<Vec<_>>(),
            &mut seen,
        );
        decode_texels_agrees_with_the_marker::<R32Float>(
            &(0..9).map(f).collect::<Vec<_>>(),
            &mut seen,
        );
        decode_texels_agrees_with_the_marker::<Rg32Uint>(
            &(0..5)
                .map(|i| UVec2::new(u(i), u(i + 1)))
                .collect::<Vec<_>>(),
            &mut seen,
        );
        decode_texels_agrees_with_the_marker::<Rg32Sint>(
            &(0..5)
                .map(|i| IVec2::new(s(i), s(i + 2)))
                .collect::<Vec<_>>(),
            &mut seen,
        );
        decode_texels_agrees_with_the_marker::<Rg32Float>(
            &(0..9)
                .map(|i| Vec2::new(f(i), f(i + 3)))
                .collect::<Vec<_>>(),
            &mut seen,
        );
        decode_texels_agrees_with_the_marker::<Rgba32Uint>(
            &(0..5)
                .map(|i| UVec4::new(u(i), u(i + 1), u(i + 2), u(i + 3)))
                .collect::<Vec<_>>(),
            &mut seen,
        );
        decode_texels_agrees_with_the_marker::<Rgba32Sint>(
            &(0..5)
                .map(|i| IVec4::new(s(i), s(i + 1), s(i + 2), s(i + 3)))
                .collect::<Vec<_>>(),
            &mut seen,
        );
        decode_texels_agrees_with_the_marker::<Rgba32Float>(
            &(0..9)
                .map(|i| Vec4::new(f(i), f(i + 1), f(i + 2), f(i + 3)))
                .collect::<Vec<_>>(),
            &mut seen,
        );
        decode_texels_agrees_with_the_marker::<R16Float>(
            &(0..10).map(h).collect::<Vec<_>>(),
            &mut seen,
        );
        decode_texels_agrees_with_the_marker::<Rgba16Float>(
            &(0..10)
                .map(|i| Vec4::new(h(i), h(i + 1), h(i + 2), h(i + 3)))
                .collect::<Vec<_>>(),
            &mut seen,
        );
        decode_texels_agrees_with_the_marker::<Rg16Float>(
            &(0..10)
                .map(|i| Vec2::new(h(i), h(i + 4)))
                .collect::<Vec<_>>(),
            &mut seen,
        );
        decode_texels_agrees_with_the_marker::<R16Uint>(&[0, 1, 255, 256, 65535], &mut seen);
        // Every format of `Format::ALL` was exercised, so a format added later fails here until it is listed.
        let mut every: Vec<Format> = Format::ALL.to_vec();
        every.sort_by_key(|format| format.name());
        seen.sort_by_key(|format| format.name());
        assert_eq!(seen, every);
    }

    #[test]
    fn filterable_texels_interpolate_per_channel() {
        assert_eq!(<f32 as Filterable>::lerp(2.0, 6.0, 0.25), 3.0);
        let two = <Vec2 as Filterable>::lerp(Vec2::new(0.0, 10.0), Vec2::new(4.0, 20.0), 0.5);
        assert_eq!((two.x, two.y), (2.0, 15.0));
        let four = <Vec4 as Filterable>::lerp(
            Vec4::new(0.0, 1.0, 2.0, 3.0),
            Vec4::new(8.0, 5.0, 2.0, -1.0),
            0.5,
        );
        assert_eq!((four.x, four.y, four.z, four.w), (4.0, 3.0, 2.0, 1.0));
    }
}
