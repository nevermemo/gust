//! `OwnedTexture2d<F>`: a texture that holds its device and lives in the device's texture pool (slice m15.texpool,
//! M15 item 2, rows R1 and R2). The options its constructors take are [`TextureOptions`] of `gust::texture`
//! (slice m15.texsub moved them there so both devices take one type; `gust_wgpu::TextureOptions` is a re-export).

use std::fmt;

use gust::texture::{Format, TextureFormat, TextureOptions, TextureUse};
use gust::{Access, LengthRule, Resource};

use super::{GpuSubTexture2d, GpuTexture2d, pooled::Start};
use crate::{BufferBinding, DeviceHandle, Error, HeadlessDevice};

/// A 2-D texture of format `F` that holds its device ([`DeviceHandle`]) and takes its allocation from the device's
/// [`TexturePool`](crate::TexturePool), as [`GpuVec`](crate::GpuVec) does for buffers. Dropping it gives the allocation
/// back. Provisional (D344).
///
/// It is a [`Resource`] of kind `kind::Texture`, so a typed call takes `&owned` where a kernel declares a texture
/// parameter, exactly like [`GpuTexture2d`]. [`as_texture`](Self::as_texture) is the inner [`GpuTexture2d`], and
/// [`as_wgpu_view`](Self::as_wgpu_view) is the view for a raw pass of your own. [`read`](Self::read) and
/// [`write`](Self::write) need no device argument.
///
/// # Starts
///
/// - [`zeroed_on`](Self::zeroed_on): every texel is zero. It is always a **fresh creation**: it never takes an idle
///   texture, so it can read as zero without any clear (wgpu zero-fills a new texture) and makes no submission. It is
///   never recycled either: when it drops it is discarded (`TexturePoolStats::discarded`), not put on the idle list.
/// - [`uncleared_on`](Self::uncleared_on): the pool's own allocation of the same key if one is idle, else a fresh
///   one. **Reading an uncleared texture before writing it is a caller error, on the GPU and on the twin alike, and
///   its contents are unspecified (D39):** a recycled one holds what its previous owner left, a fresh one happens to
///   hold zeros. Write all of it first (a kernel's `store` over every texel, a render pass that covers it, or
///   [`write`](Self::write)), then read.
/// - [`from_texels_on`](Self::from_texels_on): an uncleared texture overwritten at once by the host texels, so every
///   texel is defined.
///
/// None of them makes a submission of GUST's own ([`gust_submissions`](HeadlessDevice::gust_submissions) is
/// unchanged), so they are safe to call inside a frame you record into one encoder.
///
/// # The lease across a raw pass
///
/// The texture is the pool's to hand out again once the last holder of its lease drops: this handle, and every
/// [`PreparedBatch`](crate::PreparedBatch) that binds the texture (a prepared batch holds the lease of each pooled
/// texture it names, so a batch that can still run it keeps it out of the pool), and every
/// [`EncodedJob`](crate::EncodedJob) of a batch that binds it ([`encode_batch`](HeadlessDevice::encode_batch),
/// [`encode_prepared`](HeadlessDevice::encode_prepared),
/// [`encode_dispatch_indirect`](HeadlessDevice::encode_dispatch_indirect) and `PairedBatch::encode`), which passes the lease to the job
/// that [`submitted`](crate::EncodedJob::submitted) returns, until that job drops. So GUST's own encode paths hold the
/// lease: keep the `EncodedJob`, then its job, until your submission has run. A command you record into an encoder of
/// your own, through [`as_wgpu_view`](Self::as_wgpu_view), is **not** such a holder: nothing says when it runs, and
/// GUST cannot see it. Keep the `OwnedTexture2d` alive until you have submitted the encoder (as for a `GpuVec` and a
/// raw pass). Dropped earlier, the texture may be handed to another owner whose host write or readback is ordered
/// before your unsubmitted commands.
///
/// ```
/// use gust::TextureUse;
/// use gust::texture::R32Float;
/// use gust_wgpu::{DeviceHandle, HeadlessDevice, OwnedTexture2d};
///
/// let device = DeviceHandle::new(HeadlessDevice::new()?);
/// let texture = OwnedTexture2d::<R32Float>::from_texels_on(
///     &device,
///     2,
///     2,
///     TextureUse::SAMPLED,
///     &[1.0, 2.0, 3.0, 4.0],
/// )?;
/// assert_eq!((texture.width(), texture.height()), (2, 2));
/// assert_eq!(texture.read()?, [1.0, 2.0, 3.0, 4.0]);
/// texture.write(&[5.0, 6.0, 7.0, 8.0])?;
/// assert_eq!(texture.read()?, [5.0, 6.0, 7.0, 8.0]);
///
/// // Dropping it hands the allocation back; the next texture of the same size and uses takes it.
/// drop(texture);
/// let again = OwnedTexture2d::<R32Float>::uncleared_on(&device, 2, 2, TextureUse::SAMPLED)?;
/// assert_eq!(device.texture_pool().stats().hits, 1);
/// # drop(again);
/// # Ok::<(), gust_wgpu::Error>(())
/// ```
pub struct OwnedTexture2d<F: TextureFormat> {
    texture: GpuTexture2d<F>,
    device: DeviceHandle,
}

impl<F: TextureFormat> OwnedTexture2d<F> {
    /// A texture of zeros, `width` by `height` texels, on `device`: always a fresh creation (see the type's notes).
    ///
    /// # Errors
    ///
    /// Those of [`HeadlessDevice::create_texture_2d`], before the pool is touched: [`Error::TextureSize`] for a zero
    /// side, [`Error::DeviceLimit`] for a side above `max_texture_dimension_2d`, [`Error::TextureUse`] for a use the
    /// format does not allow, [`Error::OutOfMemory`] on native.
    pub fn zeroed_on(
        device: &DeviceHandle,
        width: u32,
        height: u32,
        options: impl Into<TextureOptions>,
    ) -> Result<Self, Error> {
        Self::start_on(device, width, height, options.into(), Start::Zeroed)
    }

    /// A texture from the pool without a clear: a recycled one holds its previous owner's data, a fresh one reads as
    /// zero. **Reading it before writing it is a caller error and its contents are unspecified** (see the type's
    /// notes). The errors are those of [`zeroed_on`](Self::zeroed_on).
    pub fn uncleared_on(
        device: &DeviceHandle,
        width: u32,
        height: u32,
        options: impl Into<TextureOptions>,
    ) -> Result<Self, Error> {
        Self::start_on(device, width, height, options.into(), Start::Uncleared)
    }

    /// A texture holding `texels`, row-major (texel `(x, y)` is `texels[y * width + x]`): an uncleared texture from the
    /// pool, overwritten whole by a host write ([`HeadlessDevice::write_texture`]; ordered after every earlier
    /// submission and before the next one). [`Error::TextureSize`] unless `texels` holds exactly `width * height`
    /// texels, checked before the pool is touched; the other errors are those of [`zeroed_on`](Self::zeroed_on).
    ///
    /// **A texture with more than one mip level or layer is refused** ([`Error::TextureSubresource`], before the pool is
    /// touched): one slice of texels cannot fill a chain without a silent choice of level and layer. Make it with
    /// [`zeroed_on`](Self::zeroed_on) or [`uncleared_on`](Self::uncleared_on) and write each
    /// [`sub`](Self::sub)-resource ([`HeadlessDevice::write_subtexture`]).
    pub fn from_texels_on(
        device: &DeviceHandle,
        width: u32,
        height: u32,
        options: impl Into<TextureOptions>,
        texels: &[F::Texel],
    ) -> Result<Self, Error> {
        let options = options.into();
        let expected = u64::from(width) * u64::from(height);
        if width != 0 && height != 0 && texels.len() as u64 != expected {
            return Err(Error::TextureSize {
                width,
                height,
                reason: format!("expected {expected} texels, got {}", texels.len()),
            });
        }
        if options.mip_levels() > 1 || options.layers() > 1 {
            return Err(Error::TextureSubresource {
                operation: "from_texels_on".to_owned(),
                reason: format!(
                    "{} mip levels and {} layers cannot be filled from one slice of texels: make the texture with `zeroed_on` or `uncleared_on` and write each `level(k)` or `layer(i)` with `write_subtexture`",
                    options.mip_levels(),
                    options.layers()
                ),
            });
        }
        let texture = Self::uncleared_on(device, width, height, options)?;
        texture.write(texels)?;
        Ok(texture)
    }

    fn start_on(
        device: &DeviceHandle,
        width: u32,
        height: u32,
        options: TextureOptions,
        start: Start,
    ) -> Result<Self, Error> {
        let texture = device.pooled_texture_2d::<F>(width, height, options, start)?;
        Ok(Self {
            texture,
            device: DeviceHandle::clone(device),
        })
    }

    /// The width in texels.
    pub const fn width(&self) -> u32 {
        self.texture.width()
    }

    /// The height in texels.
    pub const fn height(&self) -> u32 {
        self.texture.height()
    }

    /// The number of mip levels (1 unless created with [`TextureOptions::with_mip_levels`]).
    pub const fn mip_levels(&self) -> u32 {
        self.texture.mip_levels()
    }

    /// The number of array layers (1 unless created with [`TextureOptions::with_layers`]).
    pub const fn layers(&self) -> u32 {
        self.texture.layers()
    }

    /// The uses the texture was created with.
    pub const fn uses(&self) -> TextureUse {
        self.texture.uses()
    }

    /// One mip level of one array layer ([`GpuTexture2d::sub`]), borrowed from this handle: bind it to a kernel
    /// ([`Resource`]), write it ([`HeadlessDevice::write_subtexture`]) or read it back
    /// ([`HeadlessDevice::read_subtexture`]). A prepared batch or an encoded job that binds it holds this texture's
    /// lease like a whole texture. [`Error::TextureSubresource`] when out of range. Provisional (D344).
    pub fn sub(&self, level: u32, layer: u32) -> Result<GpuSubTexture2d<'_, F>, Error> {
        self.texture.sub(level, layer)
    }

    /// `sub(level, 0)` ([`GpuTexture2d::level`]).
    pub fn level(&self, level: u32) -> Result<GpuSubTexture2d<'_, F>, Error> {
        self.texture.level(level)
    }

    /// `sub(0, layer)` ([`GpuTexture2d::layer`]).
    pub fn layer(&self, layer: u32) -> Result<GpuSubTexture2d<'_, F>, Error> {
        self.texture.layer(layer)
    }

    /// The format of the texture.
    pub const fn format(&self) -> Format {
        self.texture.format()
    }

    /// The device this texture lives on.
    pub const fn device(&self) -> &DeviceHandle {
        &self.device
    }

    /// The id of [`device`](Self::device).
    pub fn device_id(&self) -> u64 {
        self.device.id()
    }

    /// The inner [`GpuTexture2d`], for every call that takes one (`write_texture`, `read_texture`, a binding). The
    /// lease stays with this handle and with the prepared batches that bind it.
    pub const fn as_texture(&self) -> &GpuTexture2d<F> {
        &self.texture
    }

    /// The texture's default view ([`GpuTexture2d::as_wgpu_view`]), for a raw pass of your own. Keep this handle alive
    /// until you have submitted the encoder that uses the view (see the type's notes).
    pub fn as_wgpu_view(&self) -> &wgpu::TextureView {
        self.texture.as_wgpu_view()
    }

    /// The underlying wgpu texture, for advanced code. The same rule as for the view applies.
    ///
    /// Never call `destroy()` on it. The allocation belongs to the device's texture pool, and an uncleared one goes
    /// back to it when the last holder of the lease drops (a [`zeroed_on`](Self::zeroed_on) texture is discarded), so
    /// a destroyed texture would be handed out again. Use it for copies and raw passes only.
    pub fn as_wgpu_texture(&self) -> &wgpu::Texture {
        self.texture.as_wgpu_texture()
    }

    /// Copy the texels to the host, row-major. Blocks the calling thread (native only); the errors are those of
    /// [`HeadlessDevice::read_texture`] (a texture with more than one level or layer is `Error::TextureSubresource`:
    /// read it one sub-resource at a time with `read_subtexture`). The read is one submission of GUST's own, like every
    /// readback. For a rectangle of one level or layer, use `sub(..)` with `HeadlessDevice::read_texture_region`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read(&self) -> Result<Vec<F::Texel>, Error> {
        self.device.read_texture(&self.texture)
    }

    /// [`read`](Self::read) without blocking the caller (see [`HeadlessDevice::read_texture_async`]).
    pub async fn read_async(&self) -> Result<Vec<F::Texel>, Error> {
        self.device.read_texture_async(&self.texture).await
    }

    /// Replace the whole contents with `texels`, row-major ([`HeadlessDevice::write_texture`]): [`Error::TextureSize`]
    /// unless there are exactly `width * height` of them; a texture with more than one level or layer is
    /// `Error::TextureSubresource` (use `write_subtexture`). It makes no submission.  For a rectangle of one level or
    /// layer, use `sub(..)` with `HeadlessDevice::write_texture_region`.
    pub fn write(&self, texels: &[F::Texel]) -> Result<(), Error> {
        self.device.write_texture(&self.texture, texels)
    }
}

impl<F: TextureFormat> Resource for OwnedTexture2d<F> {
    type Element = F::Texel;
    type Device = HeadlessDevice;
    type Kind = gust::kind::Texture;

    fn bind<'resources>(
        &'resources self,
        access: Access,
        length: LengthRule,
    ) -> BufferBinding<'resources> {
        self.texture.bind(access, length)
    }
}

impl<F: TextureFormat> fmt::Debug for OwnedTexture2d<F> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OwnedTexture2d")
            .field("format", &F::FORMAT)
            .field("width", &self.texture.width())
            .field("height", &self.texture.height())
            .field("uses", &self.texture.uses())
            .field("device", &self.device.id())
            .finish()
    }
}
