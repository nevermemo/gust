//! One mip level or array layer of a texture as a bindable resource (slice m15.texsub, M15 item 2, row T4).
//!
//! A texture created with more than one mip level or array layer is not bound whole: its default wgpu view is a
//! different dimension (`D2Array`) from the `D2` entry of the bind-group layout, and "level 0 layer 0" would be a silent
//! choice. [`GpuSubTexture2d`] is the one thing bound: a borrowed, single-level, single-layer 2-D view of the parent with
//! its own size. It is a [`Resource`] of kind `kind::Texture`, so a typed call takes it where a kernel declares a
//! `Texture2D`, `StorageTexture2D` or `WriteTexture2D` parameter, and **its identity for the aliasing rule is (texture,
//! level, layer)**: two levels or two layers of one texture may be bound in one call, the same one twice with a write
//! may not ([`Error::AliasedBinding`]).

use std::fmt;
use std::marker::PhantomData;
use std::sync::OnceLock;

use gust::texture::{Format, TextureFormat, TextureUse};
use gust::{Access, LengthRule, Resource};

use super::GpuTexture2d;
use crate::{BufferBinding, Error, HeadlessDevice};

/// The cache of the one-level one-layer views of a texture with more than one level or layer: one slot per (level,
/// layer), filled on first use and kept for the life of the allocation (the pool carries it with an idle texture).
///
/// A view made afresh on every `level(k)` call would be a different view object each time, and a prepared batch reuses
/// a bind group only when consecutive launches name the same view objects (`same_entries`, which compares views by
/// handle). So the cache is what keeps the bind-group reuse of a batch over levels. A plain texture has no cache: its
/// level 0 layer 0 is its default view.
pub(crate) struct SubViews {
    levels: u32,
    views: Box<[OnceLock<wgpu::TextureView>]>,
}

impl SubViews {
    /// A cache with a slot per (level, layer), all empty.
    pub(crate) fn new(levels: u32, layers: u32) -> Self {
        let slots = levels as usize * layers as usize;
        Self {
            levels,
            views: (0..slots).map(|_| OnceLock::new()).collect(),
        }
    }

    /// The view of (`level`, `layer`) of `raw`: one level, one layer, dimension `D2`, the texture's own format. The
    /// caller has checked the range.
    pub(crate) fn view(&self, raw: &wgpu::Texture, level: u32, layer: u32) -> &wgpu::TextureView {
        self.views[layer as usize * self.levels as usize + level as usize].get_or_init(|| {
            raw.create_view(&wgpu::TextureViewDescriptor {
                label: Some("GUST texture sub-resource"),
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_mip_level: level,
                mip_level_count: Some(1),
                base_array_layer: layer,
                array_layer_count: Some(1),
                ..Default::default()
            })
        })
    }
}

/// One mip level of one array layer of a [`GpuTexture2d`], borrowed from it. Made by
/// [`GpuTexture2d::sub`], [`level`](GpuTexture2d::level) and [`layer`](GpuTexture2d::layer) (and the same three on
/// [`OwnedTexture2d`](crate::OwnedTexture2d)). Provisional (D344).
///
/// It is a [`Resource`] of kind `kind::Texture` whose width and height are the **level's own**
/// (`max(1, width >> level)` by `max(1, height >> level)`), so a kernel that reads `width()` sees that level's size and
/// `load`, `store` and `sample` address that level only. The kernel dialect does not change: a level is bound where a
/// kernel already declares a texture parameter, and `sample` reads level 0 of the view it is given, which is the level.
/// The texture's uses, its format and its device are the parent's. The borrow keeps the parent (and a pooled parent's
/// lease) alive, and a prepared batch or an encoded job that binds the sub-resource holds the parent's lease like a
/// whole texture.
///
/// Aliasing: the identity is (texture, level, layer). Level `k` sampled with level `k + 1` storage in one call is
/// accepted; so is layer 0 sampled with layer 1 read-write; the same level twice with one side storage is refused. A
/// texture with one level and one layer has one sub-resource, `sub(0, 0)`, whose binding is the whole texture's
/// (same view, same identity).
///
/// ```rust,no_run
/// use gust::texture::{R32Float, TextureOptions, TextureUse};
/// use gust_wgpu::{DeviceHandle, HeadlessDevice, OwnedTexture2d};
///
/// let device = DeviceHandle::new(HeadlessDevice::new()?);
/// let options = TextureOptions::new()
///     .with_uses(TextureUse::SAMPLED)
///     .with_mip_levels(3);
/// let chain = OwnedTexture2d::<R32Float>::zeroed_on(&device, 16, 16, options)?;
/// assert_eq!((chain.mip_levels(), chain.layers()), (3, 1));
/// let level = chain.level(2)?;
/// assert_eq!((level.width(), level.height()), (4, 4));
/// device.write_subtexture(&level, &[1.0; 16])?;
/// assert_eq!(device.read_subtexture(&level)?, [1.0; 16]);
/// // Level 3 does not exist.
/// assert!(chain.level(3).is_err());
/// # Ok::<(), gust_wgpu::Error>(())
/// ```
pub struct GpuSubTexture2d<'a, F: TextureFormat> {
    parent: &'a GpuTexture2d<F>,
    level: u32,
    layer: u32,
    width: u32,
    height: u32,
    view: &'a wgpu::TextureView,
    format: PhantomData<fn() -> F>,
}

impl<F: TextureFormat> Clone for GpuSubTexture2d<'_, F> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<F: TextureFormat> Copy for GpuSubTexture2d<'_, F> {}

impl<'a, F: TextureFormat> GpuSubTexture2d<'a, F> {
    /// The sub-resource of `parent`; the caller has checked the range and picked `view`.
    pub(super) fn new(
        parent: &'a GpuTexture2d<F>,
        level: u32,
        layer: u32,
        view: &'a wgpu::TextureView,
    ) -> Self {
        Self {
            parent,
            level,
            layer,
            width: (parent.width() >> level).max(1),
            height: (parent.height() >> level).max(1),
            view,
            format: PhantomData,
        }
    }

    /// The width of this level in texels.
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// The height of this level in texels.
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// The mip level, counted from 0.
    pub const fn level(&self) -> u32 {
        self.level
    }

    /// The array layer, counted from 0.
    pub const fn layer(&self) -> u32 {
        self.layer
    }

    /// The uses the parent was created with.
    pub const fn uses(&self) -> TextureUse {
        self.parent.uses()
    }

    /// The format of the texture.
    pub const fn format(&self) -> Format {
        F::FORMAT
    }

    /// The identity of the device that created the texture ([`HeadlessDevice::id`]).
    pub const fn device_id(&self) -> u64 {
        self.parent.device_id()
    }

    /// The parent texture.
    pub const fn parent(&self) -> &'a GpuTexture2d<F> {
        self.parent
    }

    /// A view of exactly this level and layer: one level, one layer, dimension `D2`, the texture's own format. It is the
    /// view GUST binds for a kernel, and it is yours to bind in a raw pass of your own in the same encoder (a colour
    /// attachment needs exactly such a view; a storage or sampled binding too). The parent must have the use the pass
    /// makes of it ([`TextureUse`]); GUST checks nothing about a pass of yours, and wgpu's usage rules hold there (one
    /// pass cannot sample the whole chain and render into one of its levels). Keep the texture alive until the encoder
    /// has been submitted.
    pub const fn as_wgpu_view(&self) -> &'a wgpu::TextureView {
        self.view
    }

    /// The parent's wgpu texture, for a raw copy that names this `mip_level` and layer (`origin.z`).
    pub fn as_wgpu_texture(&self) -> &'a wgpu::Texture {
        self.parent.as_wgpu_texture()
    }
}

impl<F: TextureFormat> fmt::Debug for GpuSubTexture2d<'_, F> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GpuSubTexture2d")
            .field("format", &F::FORMAT)
            .field("level", &self.level)
            .field("layer", &self.layer)
            .field("width", &self.width)
            .field("height", &self.height)
            .finish_non_exhaustive()
    }
}

/// A sub-resource is a typed resource of [`HeadlessDevice`] of kind `kind::Texture`, exactly like the texture it comes
/// from, with the level's own size and the identity (texture, level, layer).
impl<F: TextureFormat> Resource for GpuSubTexture2d<'_, F> {
    type Element = F::Texel;
    type Device = HeadlessDevice;
    type Kind = gust::kind::Texture;

    fn bind<'resources>(
        &'resources self,
        access: Access,
        _length: LengthRule,
    ) -> BufferBinding<'resources> {
        BufferBinding::new_texture_of(
            self.parent,
            self.view,
            (self.level, self.layer),
            (self.width, self.height),
            (1, 1),
            access,
        )
    }
}

impl HeadlessDevice {
    /// Refuse a texture with more than one mip level or array layer where the whole texture is meant:
    /// [`Error::TextureSubresource`] naming `operation`.
    pub(super) fn require_whole_texture<F: TextureFormat>(
        texture: &GpuTexture2d<F>,
        operation: &str,
    ) -> Result<(), Error> {
        if texture.mip_levels() > 1 || texture.layers() > 1 {
            return Err(Error::TextureSubresource {
                operation: operation.to_owned(),
                reason: format!(
                    "the texture has {} mip levels and {} layers and is used one at a time: use `level(k)`, `layer(i)` or `sub(level, layer)`",
                    texture.mip_levels(),
                    texture.layers()
                ),
            });
        }
        Ok(())
    }
}
