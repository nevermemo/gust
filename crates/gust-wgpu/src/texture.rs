//! Textures and samplers on the GPU (decision D64, slice mx.t2).
//!
//! [`GpuTexture2d`] is a 2-D texture of one [`Format`] with the uses its creator asked for; [`GpuSampler`] is a
//! sampler. Both belong to one [`HeadlessDevice`]. The texture is a [`Resource`] of kind `kind::Texture`, so a typed
//! call takes it where a kernel declares a `Texture2D`, `StorageTexture2D` or `WriteTexture2D` parameter; the sampler
//! is not a resource (it holds no elements) but the call's own argument kind, [`SamplerArg`].
//!
//! # The mapping to wgpu
//!
//! [`wgpu_format`] is the one place that turns a `gust::texture::Format` into a `wgpu::TextureFormat`. The size of a
//! texel and the sample type of a format are wgpu's own (`block_copy_size`, `sample_type`), not a second table here.
//!
//! # The two layout variants
//!
//! A 32-bit float texture is filtered by WebGPU only on a device that enabled `float32-filterable`; a 16-bit float one
//! is filtered on every device. The bind-group layout of a kernel is therefore one of two variants:
//!
//! | | filterable | non-filterable |
//! | --- | --- | --- |
//! | sampled float texture | `Float { filterable: true }` | `Float { filterable: false }` |
//! | sampler | `Filtering` | `NonFiltering` |
//!
//! A device with [`HeadlessDevice::float32_filterable`] always uses the filterable one. On a device without the feature
//! the kernel is built non-filterable, and each launch chooses (m15.texfilter): when a sampler is bound and every
//! sampled float texture it binds is of a 16-bit format, the launch takes the filterable variant, a second pipeline built
//! on first need and cached in the first one; otherwise it keeps the non-filterable one. A [`Filter::Linear`] sampler
//! (or a linear mip filter) in a launch that keeps the non-filterable variant is [`Error::TextureFilter`]; a
//! [`Filter::Nearest`] one binds under either. Sampled `u32` and `i32` textures are `Uint` and `Sint` in both.
//!
//! # Storage textures
//!
//! A storage texture is bound `WriteOnly` when the kernel only writes it (`WriteTexture2D`, any format the device
//! allows as storage) and `ReadWrite` only for a `StorageTexture2D` of an `r32` format. wgpu refuses `ReadWrite` for any wider format
//! (decision D120), so the layout entry follows the descriptor's [`TextureAccess`](gust::TextureAccess), never the
//! parameter's `Access` alone (both a write-only and a read-write storage texture are `Access::ReadWrite` there).

use std::marker::PhantomData;

#[cfg(doc)]
use gust::texture::Filter;
use gust::texture::{Format, SampleClass, SamplerOptions, TextureFormat, TextureUse};
use gust::{Access, BindingKind, GpuPod, LengthRule, Resource, SamplerArg, SamplerDevice};

use std::sync::Arc;

use crate::pool::TextureLease;
use crate::{BufferBinding, Error, GpuBufferAccess, HeadlessDevice, Raw};

mod adopt;
mod binding;
mod calls;
mod owned;
mod pooled;
mod sub;

pub use gust::texture::TextureOptions;
pub use owned::OwnedTexture2d;
pub use sub::GpuSubTexture2d;
pub(crate) use sub::SubViews;

pub(crate) use binding::{
    TextureCounts, check_texture_dimensions, sampler_parameter_is_valid,
    texture_parameter_is_valid, validate_sampler_binding, validate_texture_binding,
};

/// The name of the device feature a linear filter of a 32-bit float texture needs, as an error spells it.
pub(crate) const FLOAT32_FILTERABLE_NAME: &str = "float32-filterable";

/// The `wgpu` texture format of `format`: the one place the dialect's [`Format`] meets a wgpu type. `None` for a
/// format this backend does not know (`Format` is `#[non_exhaustive]`).
pub(crate) fn wgpu_format(format: Format) -> Option<wgpu::TextureFormat> {
    Some(match format {
        Format::R32Uint => wgpu::TextureFormat::R32Uint,
        Format::R32Sint => wgpu::TextureFormat::R32Sint,
        Format::R32Float => wgpu::TextureFormat::R32Float,
        Format::Rg32Uint => wgpu::TextureFormat::Rg32Uint,
        Format::Rg32Sint => wgpu::TextureFormat::Rg32Sint,
        Format::Rg32Float => wgpu::TextureFormat::Rg32Float,
        Format::Rgba32Uint => wgpu::TextureFormat::Rgba32Uint,
        Format::Rgba32Sint => wgpu::TextureFormat::Rgba32Sint,
        Format::Rgba32Float => wgpu::TextureFormat::Rgba32Float,
        Format::R16Float => wgpu::TextureFormat::R16Float,
        Format::Rgba16Float => wgpu::TextureFormat::Rgba16Float,
        Format::Rg16Float => wgpu::TextureFormat::Rg16Float,
        Format::R16Uint => wgpu::TextureFormat::R16Uint,
        _ => return None,
    })
}

/// [`wgpu_format`] or the error of a format this backend does not map.
pub(crate) fn mapped_format(what: &str, format: Format) -> Result<wgpu::TextureFormat, Error> {
    wgpu_format(format).ok_or_else(|| Error::TextureFormat {
        parameter: what.to_owned(),
        expected: "a texture format this backend maps".to_owned(),
        actual: format,
    })
}

/// A format of the class: the one whose wgpu sample type stands for every format of it. The 32-bit formats of the
/// dialect agree within a class; the 16-bit float ones are filterable on every device, so a texture of one binds to
/// the same layout entry, and to the filterable variant a launch of only 16-bit float textures takes (`binding.rs`).
fn class_format(class: SampleClass) -> Option<wgpu::TextureFormat> {
    match class {
        SampleClass::Float => Some(wgpu::TextureFormat::R32Float),
        SampleClass::Uint => Some(wgpu::TextureFormat::R32Uint),
        SampleClass::Sint => Some(wgpu::TextureFormat::R32Sint),
        _ => None,
    }
}

/// The uses a format allows on a device with `features`, as the dialect's flags.
fn allowed_uses(format: wgpu::TextureFormat, features: wgpu::Features) -> TextureUse {
    let allowed = format.guaranteed_format_features(features).allowed_usages;
    let mut uses = TextureUse::NONE;
    if allowed.contains(wgpu::TextureUsages::TEXTURE_BINDING) {
        uses = uses | TextureUse::SAMPLED;
    }
    if allowed.contains(wgpu::TextureUsages::STORAGE_BINDING) {
        uses = uses | TextureUse::STORAGE;
    }
    if allowed.contains(wgpu::TextureUsages::RENDER_ATTACHMENT) {
        uses = uses | TextureUse::TARGET;
    }
    uses
}

/// The wgpu usages of a [`TextureUse`]; every texture can be copied from and to.
fn wgpu_usages(uses: TextureUse) -> wgpu::TextureUsages {
    let mut usages = wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST;
    if uses.contains(TextureUse::SAMPLED) {
        usages |= wgpu::TextureUsages::TEXTURE_BINDING;
    }
    if uses.contains(TextureUse::STORAGE) {
        usages |= wgpu::TextureUsages::STORAGE_BINDING;
    }
    if uses.contains(TextureUse::TARGET) {
        usages |= wgpu::TextureUsages::RENDER_ATTACHMENT;
    }
    usages
}

/// A 2-D texture of format `F`, owned by one [`HeadlessDevice`].
///
/// Create it with [`HeadlessDevice::create_texture_2d`] (or adopt one with [`HeadlessDevice::adopt_texture_2d`]), fill
/// it with [`HeadlessDevice::write_texture`] and read it back with [`HeadlessDevice::read_texture_async`]. It is a [`Resource`] of kind `kind::Texture`: a typed call
/// takes it where a kernel declares a texture parameter, and the use it was created with ([`TextureUse`]) must fit that
/// parameter (a sampled one needs `SAMPLED`, a storage one `STORAGE`), checked at submit ([`Error::TextureUse`]).
///
/// A texture made with more than one mip level or array layer
/// ([`create_texture_2d_with`](HeadlessDevice::create_texture_2d_with), provisional) is used one sub-resource at a time:
/// [`level`](Self::level), [`layer`](Self::layer) and [`sub`](Self::sub) return a [`GpuSubTexture2d`] to bind, write
/// ([`HeadlessDevice::write_subtexture`]) and read ([`HeadlessDevice::read_subtexture`]). The whole chain or array is
/// refused with [`Error::TextureSubresource`] where a texture is bound, written or read.
///
/// The texel type comes from the format marker (`f32` for `R32Float`), and a texture starts as zeros:
///
/// ```
/// use gust::TextureUse;
/// use gust::texture::{Format, R32Float, TextureFormat};
/// use gust_wgpu::{GpuTexture2d, HeadlessDevice};
///
/// let device = HeadlessDevice::new()?;
/// let texture: GpuTexture2d<R32Float> = device.create_texture_2d(2, 2, TextureUse::SAMPLED)?;
/// assert_eq!((texture.width(), texture.height()), (2, 2));
/// assert_eq!(texture.format(), R32Float::FORMAT);
/// assert_eq!(texture.format(), Format::R32Float);
/// assert_eq!(texture.uses(), TextureUse::SAMPLED);
/// assert_eq!(device.read_texture(&texture)?, [0.0; 4]);
///
/// device.write_texture(&texture, &[1.0, 2.0, 3.0, 4.0])?;
/// assert_eq!(device.read_texture(&texture)?, [1.0, 2.0, 3.0, 4.0]);
/// # Ok::<(), gust_wgpu::Error>(())
/// ```
pub struct GpuTexture2d<F: TextureFormat> {
    raw: wgpu::Texture,
    view: wgpu::TextureView,
    width: u32,
    height: u32,
    mip_levels: u32,
    layers: u32,
    uses: TextureUse,
    device_id: u64,
    /// The one-level one-layer views of a texture with more than one level or layer, made on first use (`None` for a
    /// plain texture, whose level 0 layer 0 is `view`). Shared with the pool, which keeps it with an idle allocation.
    subs: Option<Arc<SubViews>>,
    /// The right to put the allocation back in the device's texture pool: `Some` for a texture an
    /// [`OwnedTexture2d`] took from the pool, `None` for one made by `create_texture_2d` or adopted. It is shared, so that a
    /// prepared batch that binds the texture can hold it too (`PreparedBatch`): the allocation goes back when the
    /// last holder drops.
    lease: Option<Arc<TextureLease>>,
    format: PhantomData<fn() -> F>,
}

impl<F: TextureFormat> GpuTexture2d<F> {
    /// The width in texels.
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// The height in texels.
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// The number of mip levels (1 unless created with [`TextureOptions::with_mip_levels`]).
    pub const fn mip_levels(&self) -> u32 {
        self.mip_levels
    }

    /// The number of array layers (1 unless created with [`TextureOptions::with_layers`]).
    pub const fn layers(&self) -> u32 {
        self.layers
    }

    /// The uses the texture was created with (for an adopted texture, the uses its wgpu usages map to).
    pub const fn uses(&self) -> TextureUse {
        self.uses
    }

    /// The format of the texture.
    pub const fn format(&self) -> Format {
        F::FORMAT
    }

    /// The identity of the device that created or adopted the texture ([`HeadlessDevice::id`]).
    pub const fn device_id(&self) -> u64 {
        self.device_id
    }

    /// One mip level of one array layer, borrowed: the resource a kernel binds. [`Error::TextureSubresource`] when
    /// `level` is not below [`mip_levels`](Self::mip_levels) or `layer` not below [`layers`](Self::layers). The first
    /// call for a (level, layer) of a texture with more than one makes its view (a wgpu object, no GPU work and no
    /// submission); later calls, on this texture and on a recycled one, return the same view. Provisional (D344).
    pub fn sub(&self, level: u32, layer: u32) -> Result<GpuSubTexture2d<'_, F>, Error> {
        self.sub_of("sub", level, layer)
    }

    /// `sub(level, 0)`: mip level `level` of layer 0.
    pub fn level(&self, level: u32) -> Result<GpuSubTexture2d<'_, F>, Error> {
        self.sub_of("level", level, 0)
    }

    /// `sub(0, layer)`: array layer `layer` at mip level 0.
    pub fn layer(&self, layer: u32) -> Result<GpuSubTexture2d<'_, F>, Error> {
        self.sub_of("layer", 0, layer)
    }

    fn sub_of(
        &self,
        operation: &str,
        level: u32,
        layer: u32,
    ) -> Result<GpuSubTexture2d<'_, F>, Error> {
        if level >= self.mip_levels || layer >= self.layers {
            return Err(Error::TextureSubresource {
                operation: operation.to_owned(),
                reason: format!(
                    "level {level} of layer {layer} does not exist: the texture has {} mip levels and {} layers",
                    self.mip_levels, self.layers
                ),
            });
        }
        let view = match &self.subs {
            Some(subs) => subs.view(&self.raw, level, layer),
            None => &self.view,
        };
        Ok(GpuSubTexture2d::new(self, level, layer, view))
    }

    /// Expose the underlying texture for advanced wgpu code.
    pub fn as_wgpu_texture(&self) -> &wgpu::Texture {
        &self.raw
    }

    /// The texture's default view: the whole texture (every mip level, `D2Array` when it has more than one layer), its
    /// own format. For a texture with one level and one layer it is the view GUST binds for its kernels; a texture with
    /// more of either binds one [`sub`](Self::sub)-resource at a time, and this whole-chain view is for a pass of your
    /// own (a renderer sampling every level). It is yours to bind in a raw `wgpu` pass of your own, in the same encoder
    /// as a GUST batch, so one texture can serve a kernel and a renderer in one frame with no copy. Provisional (D344).
    ///
    /// What the texture must have been created with ([`uses`](Self::uses)) depends on the use:
    ///
    /// | Your use of the view | Needs |
    /// | --- | --- |
    /// | Bound as a sampled texture in a render or compute pass | [`TextureUse::SAMPLED`] |
    /// | Bound as a storage texture in a pass of your own | [`TextureUse::STORAGE`] |
    /// | Colour attachment of a render pass | [`TextureUse::TARGET`] |
    ///
    /// A format allows only some uses on a device ([`HeadlessDevice::create_texture_2d`] refuses the others):
    /// `R32Float` and `R32Uint` allow all three on one texture, with read-write storage; `Rgba32Float` and
    /// `Rgba16Float` allow all three, with write-only storage. Blending into a 32-bit float target needs a device that
    /// has the `FLOAT32_BLENDABLE` feature, which you request when you open the device you adopt
    /// ([`HeadlessDevice::adopt`]).
    ///
    /// Within one pass a texture can be in one role only (wgpu's usage scopes): do not sample a texture in the pass
    /// that renders into it. Across passes of one encoder, wgpu orders the roles for you, in the order you record
    /// them. A texture from `create_texture_2d` starts as zeros. Do not rely on that for a texture GUST did not create
    /// for you fresh (an uncleared pooled one, [`OwnedTexture2d::uncleared_on`], or an adopted one, a later slice):
    /// reading such a texture before writing it is a caller error on both sides, and the contents are unspecified
    /// (D39).
    pub fn as_wgpu_view(&self) -> &wgpu::TextureView {
        &self.view
    }
}

/// A sampler, owned by one [`HeadlessDevice`]: the argument of a typed call for a kernel's `Sampler` parameter.
///
/// It is a [`SamplerArg`], not a [`Resource`]. A [`Filter::Linear`] sampler can be created on any device. It binds over
/// 16-bit float textures everywhere, and over a 32-bit float texture only on a device that enabled `float32-filterable`
/// ([`HeadlessDevice::float32_filterable`]).
///
/// ```
/// use gust::texture::{Address, Filter, SamplerOptions};
/// use gust_wgpu::HeadlessDevice;
///
/// let device = HeadlessDevice::new()?;
/// let options = SamplerOptions::new(Filter::Nearest, Address::Repeat);
/// let sampler = device.create_sampler(options)?;
/// assert_eq!(sampler.options(), options);
/// assert_eq!(sampler.device_id(), device.id());
/// # Ok::<(), gust_wgpu::Error>(())
/// ```
pub struct GpuSampler {
    raw: wgpu::Sampler,
    options: SamplerOptions,
    device_id: u64,
}

impl GpuSampler {
    /// The options the sampler was created with.
    pub const fn options(&self) -> SamplerOptions {
        self.options
    }

    /// The identity of the device that created the sampler ([`HeadlessDevice::id`]).
    pub const fn device_id(&self) -> u64 {
        self.device_id
    }

    /// Expose the underlying sampler for advanced wgpu code.
    pub fn as_wgpu_sampler(&self) -> &wgpu::Sampler {
        &self.raw
    }
}

/// The erased binding of a [`GpuSampler`] for one dispatch ([`SamplerDevice::SamplerBinding`]).
///
/// [`crate::BufferDispatch::with_samplers`] takes a slice of them, one per `Sampler` parameter of the kernel:
///
/// ```
/// use gust::texture::{Address, Filter, SamplerOptions};
/// use gust_wgpu::{GpuSamplerBinding, HeadlessDevice};
///
/// let device = HeadlessDevice::new()?;
/// let sampler = device.create_sampler(SamplerOptions::new(Filter::Nearest, Address::ClampToEdge))?;
/// let binding = GpuSamplerBinding::new(&sampler);
/// assert_eq!(binding.options(), sampler.options());
/// # Ok::<(), gust_wgpu::Error>(())
/// ```
#[derive(Clone, Copy)]
pub struct GpuSamplerBinding<'a> {
    raw: &'a wgpu::Sampler,
    options: SamplerOptions,
    device_id: u64,
}

impl<'a> GpuSamplerBinding<'a> {
    /// The binding of `sampler`.
    pub fn new(sampler: &'a GpuSampler) -> Self {
        Self {
            raw: &sampler.raw,
            options: sampler.options,
            device_id: sampler.device_id,
        }
    }

    /// The options of the bound sampler.
    pub const fn options(&self) -> SamplerOptions {
        self.options
    }

    pub(crate) fn resource(&self) -> wgpu::BindingResource<'a> {
        wgpu::BindingResource::Sampler(self.raw)
    }
}

impl SamplerDevice for HeadlessDevice {
    type SamplerBinding<'resources> = GpuSamplerBinding<'resources>;
}

impl SamplerArg for GpuSampler {
    type Device = HeadlessDevice;

    fn bind(&self) -> GpuSamplerBinding<'_> {
        GpuSamplerBinding::new(self)
    }
}

/// What a texture binding carries beside the buffer-shaped fields of a [`BufferBinding`].
#[derive(Clone, Copy)]
pub(crate) struct TextureBinding<'a> {
    pub(crate) view: &'a wgpu::TextureView,
    pub(crate) format: Format,
    pub(crate) width: u32,
    pub(crate) height: u32,
    /// The mip levels and array layers of the texture this binding names, which a submit refuses above one (a
    /// sub-resource binding carries 1 and 1).
    pub(crate) levels: u32,
    pub(crate) layers: u32,
    pub(crate) uses: TextureUse,
    /// The lease of a pooled texture, which a prepared batch holds for as long as it can run (`None` for a texture
    /// the pool does not own).
    pub(crate) lease: Option<&'a Arc<TextureLease>>,
}

impl<'a> BufferBinding<'a> {
    /// A binding of `texture`: `ReadOnly` for a sampled parameter, `ReadWrite` for a storage one.
    fn new_texture<F: TextureFormat>(texture: &'a GpuTexture2d<F>, access: Access) -> Self {
        Self::new_texture_of(
            texture,
            &texture.view,
            (0, 0),
            (texture.width, texture.height),
            (texture.mip_levels, texture.layers),
            access,
        )
    }

    /// A binding of `view` of `texture`: the (level, layer) identity, the size of that level and the counts the texture
    /// is bound with (`(1, 1)` for a sub-resource, the texture's own for a whole texture).
    pub(super) fn new_texture_of<F: TextureFormat>(
        texture: &'a GpuTexture2d<F>,
        view: &'a wgpu::TextureView,
        (level, layer): (u32, u32),
        (width, height): (u32, u32),
        (levels, layers): (u32, u32),
        access: Access,
    ) -> Self {
        Self {
            raw: Raw::Texture(&texture.raw, level, layer),
            len: 1,
            layout: <F::Texel as GpuPod>::LAYOUT,
            buffer_access: if access == Access::ReadOnly {
                GpuBufferAccess::ReadOnly
            } else {
                GpuBufferAccess::ReadWrite
            },
            access,
            device_id: texture.device_id,
            independent_length: true,
            hidden_debug: false,
            indirect: false,
            kind: BindingKind::Texture,
            bytes: 0,
            texture: Some(TextureBinding {
                view,
                format: F::FORMAT,
                width,
                height,
                levels,
                layers,
                uses: texture.uses,
                lease: texture.lease.as_ref(),
            }),
        }
    }
}

/// A texture is a typed resource of [`HeadlessDevice`] of kind `kind::Texture`: a generated call accepts it only for a
/// texture parameter, and a buffer where a texture is expected does not compile. The element is the texel type, the
/// length rule is ignored (a texture has a width and a height and no element count), and the access is `ReadOnly` for
/// a sampled parameter and `ReadWrite` for a storage one.
impl<F: TextureFormat> Resource for GpuTexture2d<F> {
    type Element = F::Texel;
    type Device = HeadlessDevice;
    type Kind = gust::kind::Texture;

    fn bind<'resources>(
        &'resources self,
        access: Access,
        _length: LengthRule,
    ) -> BufferBinding<'resources> {
        BufferBinding::new_texture(self, access)
    }
}

#[cfg(test)]
mod tests {
    use gust::texture::{
        R16Float, R16Uint, R32Float, R32Sint, R32Uint, Rg16Float, Rg32Float, Rg32Sint, Rg32Uint,
        Rgba16Float, Rgba32Float, Rgba32Sint, Rgba32Uint,
    };

    use super::*;

    /// The size and the sample type the dialect says for a format are wgpu's own (the unit test of plan R1).
    #[test]
    fn the_dialect_agrees_with_wgpu_on_every_format() {
        for &format in Format::ALL {
            let mapped = wgpu_format(format).expect("every format of the dialect is mapped");
            assert_eq!(
                mapped.block_copy_size(None),
                Some(format.texel_bytes()),
                "{format}"
            );
            let class = match mapped.sample_type(None, None) {
                Some(wgpu::TextureSampleType::Float { .. }) => SampleClass::Float,
                Some(wgpu::TextureSampleType::Uint) => SampleClass::Uint,
                Some(wgpu::TextureSampleType::Sint) => SampleClass::Sint,
                other => panic!("{format}: unexpected sample type {other:?}"),
            };
            assert_eq!(class, format.sample_class(), "{format}");
            // Every format of the dialect is a plain colour format with one block per texel.
            assert_eq!(mapped.block_dimensions(), (1, 1), "{format}");
        }
    }

    fn bytes<F: TextureFormat>() {
        let mapped = wgpu_format(F::FORMAT).expect("mapped");
        assert_eq!(mapped.block_copy_size(None), Some(F::BYTES));
    }

    #[test]
    fn every_marker_has_the_block_size_wgpu_gives_its_format() {
        bytes::<R32Uint>();
        bytes::<R32Sint>();
        bytes::<R32Float>();
        bytes::<Rg32Uint>();
        bytes::<Rg32Sint>();
        bytes::<Rg32Float>();
        bytes::<Rgba32Uint>();
        bytes::<Rgba32Sint>();
        bytes::<Rgba32Float>();
        bytes::<R16Float>();
        bytes::<Rgba16Float>();
        bytes::<Rg16Float>();
        bytes::<R16Uint>();
    }

    #[test]
    fn the_class_formats_carry_the_sample_type_of_their_class() {
        let features = wgpu::Features::empty();
        for (class, expected) in [
            (
                SampleClass::Float,
                wgpu::TextureSampleType::Float { filterable: false },
            ),
            (SampleClass::Uint, wgpu::TextureSampleType::Uint),
            (SampleClass::Sint, wgpu::TextureSampleType::Sint),
        ] {
            let format = class_format(class).expect("a class format");
            assert_eq!(format.sample_type(None, Some(features)), Some(expected));
        }
        assert_eq!(
            class_format(SampleClass::Float).and_then(
                |format| format.sample_type(None, Some(wgpu::Features::FLOAT32_FILTERABLE))
            ),
            Some(wgpu::TextureSampleType::Float { filterable: true })
        );
    }

    #[test]
    fn texture_uses_map_to_wgpu_usages_with_the_copies_always_on() {
        let copies = wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST;
        assert_eq!(wgpu_usages(TextureUse::NONE), copies);
        assert_eq!(
            wgpu_usages(TextureUse::SAMPLED),
            copies | wgpu::TextureUsages::TEXTURE_BINDING
        );
        assert_eq!(
            wgpu_usages(TextureUse::STORAGE),
            copies | wgpu::TextureUsages::STORAGE_BINDING
        );
        assert_eq!(
            wgpu_usages(TextureUse::TARGET),
            copies | wgpu::TextureUsages::RENDER_ATTACHMENT
        );
    }

    #[test]
    fn every_format_allows_the_uses_wgpu_guarantees_on_a_device_without_extra_features() {
        let all = TextureUse::SAMPLED | TextureUse::STORAGE | TextureUse::TARGET;
        let sampled_and_target = TextureUse::SAMPLED | TextureUse::TARGET;
        for &format in Format::ALL {
            let mapped = wgpu_format(format).expect("mapped");
            let allowed = allowed_uses(mapped, wgpu::Features::empty());
            // Written out per format: every format is sampled, storage and a target (wgpu 30's guaranteed table),
            // except `R16Float`, `Rg16Float` and `R16Uint`, which have no storage use.
            let expected = if format.has_storage_use() {
                all
            } else {
                sampled_and_target
            };
            assert!(allowed.contains(expected), "{format}: {allowed:?}");
            assert_eq!(
                allowed.contains(TextureUse::STORAGE),
                format.has_storage_use(),
                "{format}"
            );
        }
    }
}
