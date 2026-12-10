//! The texture and sampler calls of a [`HeadlessDevice`]: create a texture, write it, read it back, and create a
//! sampler.

use std::marker::PhantomData;
use std::sync::Arc;

use gust::texture::{
    Address, Filter, SamplerOptions, TextureFormat, TextureOptions, TextureUse, full_mip_levels,
};

use super::{
    GpuSampler, GpuSubTexture2d, GpuTexture2d, SubViews, allowed_uses, mapped_format, wgpu_usages,
};
use crate::pool::{
    Allocation, EncodedTextureRead, PendingTextureRead, RowLayout, TextureKey, TextureLease,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::{Completion, MappingReady, PendingMapping};
use crate::{Error, HeadlessDevice};

impl HeadlessDevice {
    /// Create a 2-D texture of format `F`, `width` by `height` texels, for the given uses.
    ///
    /// The texture can always be written ([`write_texture`](Self::write_texture)) and read back
    /// ([`read_texture_async`](Self::read_texture_async)); `uses` adds what a kernel may do with it: `SAMPLED` for a
    /// `Texture2D` parameter, `STORAGE` for a `StorageTexture2D` or `WriteTexture2D` one, `TARGET` for a render
    /// attachment. Its contents start as zeros. It has one mip level and one layer;
    /// [`create_texture_2d_with`](Self::create_texture_2d_with) takes more.
    ///
    /// # Errors
    ///
    /// - [`Error::TextureSize`] for a zero width or height.
    /// - [`Error::DeviceLimit`] naming `max_texture_dimension_2d` for a side above the device's limit.
    /// - [`Error::TextureUse`] when the format does not allow one of `uses` on this device.
    /// - [`Error::OutOfMemory`] when the adapter has no memory for it (native).
    /// - [`Error::DeviceLost`] when the device's loss is recorded (checked first, before the other checks).
    pub fn create_texture_2d<F: TextureFormat>(
        &self,
        width: u32,
        height: u32,
        uses: TextureUse,
    ) -> Result<GpuTexture2d<F>, Error> {
        self.create_texture_2d_with(width, height, TextureOptions::from(uses))
    }

    /// [`create_texture_2d`](Self::create_texture_2d) with the options of a texture that has mip levels and array layers
    /// ([`TextureOptions::with_mip_levels`], [`TextureOptions::with_layers`]). The texture starts as zeros on every level
    /// and layer (wgpu zero-fills a new texture). Provisional (D344).
    ///
    /// A texture with more than one level or layer is bound, written and read one [`sub`](GpuTexture2d::sub)-resource
    /// at a time ([`write_subtexture`](Self::write_subtexture), [`read_subtexture`](Self::read_subtexture)).
    ///
    /// # Errors
    ///
    /// Those of [`create_texture_2d`](Self::create_texture_2d), and, before any wgpu call:
    ///
    /// - [`Error::TextureSize`] for zero mip levels or more than [`full_mip_levels`] of the size, or for zero layers.
    /// - [`Error::DeviceLimit`] naming `max_texture_array_layers` for more layers than the device allows.
    pub fn create_texture_2d_with<F: TextureFormat>(
        &self,
        width: u32,
        height: u32,
        options: impl Into<TextureOptions>,
    ) -> Result<GpuTexture2d<F>, Error> {
        let options = options.into();
        let format = self.check_texture_request::<F>(width, height, &options)?;
        let key = TextureKey::new(
            format,
            width,
            height,
            options.mip_levels(),
            options.layers(),
            wgpu_usages(options.uses()),
        );
        let (raw, view, subs) = self.new_wgpu_texture(&key)?;
        Ok(GpuTexture2d {
            raw,
            view,
            width,
            height,
            mip_levels: options.mip_levels(),
            layers: options.layers(),
            uses: options.uses(),
            device_id: self.id,
            subs,
            lease: None,
            format: PhantomData,
        })
    }

    /// The checks every texture creation makes, pooled or not, before any wgpu call: a zero side, the device's
    /// `max_texture_dimension_2d`, the mip levels (1 to [`full_mip_levels`]), the layers (1 to the device's
    /// `max_texture_array_layers`), and the uses the format allows. Returns the wgpu format.
    pub(super) fn check_texture_request<F: TextureFormat>(
        &self,
        width: u32,
        height: u32,
        options: &TextureOptions,
    ) -> Result<wgpu::TextureFormat, Error> {
        self.check_not_lost()?;
        if width == 0 || height == 0 {
            return Err(Error::TextureSize {
                width,
                height,
                reason: "a texture needs at least one texel along each axis".to_owned(),
            });
        }
        let maximum = self.limits.max_texture_dimension_2d;
        for side in [width, height] {
            if side > maximum {
                return Err(Error::DeviceLimit {
                    kernel: format!("create_texture_2d {width}x{height}"),
                    limit: "max_texture_dimension_2d",
                    requested: u64::from(side),
                    maximum: u64::from(maximum),
                });
            }
        }
        let full = full_mip_levels(width, height);
        if options.mip_levels() == 0 || options.mip_levels() > full {
            return Err(Error::TextureSize {
                width,
                height,
                reason: format!(
                    "{} mip levels asked for; a {width}x{height} texture has 1 to {full}",
                    options.mip_levels()
                ),
            });
        }
        if options.layers() == 0 {
            return Err(Error::TextureSize {
                width,
                height,
                reason: "a texture needs at least one array layer".to_owned(),
            });
        }
        let layer_limit = self.limits.max_texture_array_layers;
        if options.layers() > layer_limit {
            return Err(Error::DeviceLimit {
                kernel: format!("create_texture_2d {width}x{height}"),
                limit: "max_texture_array_layers",
                requested: u64::from(options.layers()),
                maximum: u64::from(layer_limit),
            });
        }
        let format = mapped_format("create_texture_2d", F::FORMAT)?;
        let allowed = allowed_uses(format, self.device.features());
        if !allowed.contains(options.uses()) {
            return Err(Error::TextureUse {
                parameter: "create_texture_2d".to_owned(),
                required: options.uses(),
                actual: allowed,
            });
        }
        Ok(format)
    }

    /// One fresh wgpu texture of `key`'s format, size, mip levels, layers and usage, with its default view and, when it
    /// has more than one level or layer, the empty cache of its sub-views: one sample, zero-filled by wgpu on every level
    /// and layer. On native it is created inside an out-of-memory scope.
    #[allow(
        clippy::arc_with_non_send_sync,
        reason = "one definition for native and wasm32, where wgpu's types are not `Send`"
    )]
    pub(super) fn new_wgpu_texture(&self, key: &TextureKey) -> Result<Allocation, Error> {
        let label = "GUST texture";
        #[cfg(not(target_arch = "wasm32"))]
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let raw = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: key.width,
                height: key.height,
                depth_or_array_layers: key.layers,
            },
            mip_level_count: key.mip_levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: key.format,
            usage: wgpu::TextureUsages::from_bits_retain(key.usage),
            view_formats: &[],
        });
        #[cfg(not(target_arch = "wasm32"))]
        self.finish_scope(label, key.bytes(), scope.pop())?;
        let view = raw.create_view(&wgpu::TextureViewDescriptor::default());
        let subs = (key.mip_levels > 1 || key.layers > 1)
            .then(|| Arc::new(SubViews::new(key.mip_levels, key.layers)));
        Ok((raw, view, subs))
    }

    /// Fail with [`Error::ForeignPersistentBuffer`] unless `texture` belongs to this device.
    fn validate_texture_device<F: TextureFormat>(
        &self,
        texture: &GpuTexture2d<F>,
    ) -> Result<(), Error> {
        if texture.device_id != self.id {
            return Err(Error::ForeignPersistentBuffer);
        }
        Ok(())
    }

    /// Replace the whole contents of `texture` with `texels`, row-major: texel `(x, y)` is
    /// `texels[y * width + x]`, so `texels` holds exactly `width * height` of them
    /// ([`Error::TextureSize`] otherwise). A texture with more than one mip level or layer is written one
    /// sub-resource at a time ([`write_subtexture`](Self::write_subtexture)): [`Error::TextureSubresource`] here.
    ///
    /// The write is a `Queue::write_texture`: ordered after every earlier submission and before the next one, so a
    /// kernel submitted afterwards reads what was written. It is not a command in an encoder: a kernel you recorded
    /// earlier into an encoder that is not yet submitted also sees the new data. Submit what must see the old texels
    /// before you write, or write a second texture.
    ///
    /// A recorded device loss is [`Error::DeviceLost`], checked first.
    pub fn write_texture<F: TextureFormat>(
        &self,
        texture: &GpuTexture2d<F>,
        texels: &[F::Texel],
    ) -> Result<(), Error> {
        self.check_not_lost()?;
        self.validate_texture_device(texture)?;
        texture.require_copy_usage(wgpu::TextureUsages::COPY_DST, "COPY_DST", "write_texture")?;
        Self::require_whole_texture(texture, "write_texture")?;
        self.write_texels::<F>(
            &texture.raw,
            (0, 0),
            (texture.width, texture.height),
            texels,
        )
    }

    /// Replace the whole contents of one mip level of one layer with `texels`, row-major over the level's own width
    /// and height ([`GpuSubTexture2d::width`] and `height`): [`Error::TextureSize`] unless there are exactly that many.
    /// The same `Queue::write_texture` as [`write_texture`](Self::write_texture): ordered after every earlier submission
    /// and before the next one (so a kernel recorded earlier into an unsubmitted encoder sees the new data, as for
    /// [`write_texture`](Self::write_texture)), and it makes no submission of GUST's own.
    /// [`Error::ForeignPersistentBuffer`] for a texture of another device. Provisional (D344).
    ///
    /// A recorded device loss is [`Error::DeviceLost`], checked first.
    pub fn write_subtexture<F: TextureFormat>(
        &self,
        sub: &GpuSubTexture2d<'_, F>,
        texels: &[F::Texel],
    ) -> Result<(), Error> {
        self.check_not_lost()?;
        self.validate_texture_device(sub.parent())?;
        sub.parent().require_copy_usage(
            wgpu::TextureUsages::COPY_DST,
            "COPY_DST",
            "write_subtexture",
        )?;
        self.write_texels::<F>(
            sub.as_wgpu_texture(),
            (sub.level(), sub.layer()),
            (sub.width(), sub.height()),
            texels,
        )
    }

    /// Replace the `size.0` by `size.1` (width by height) texels of `sub` whose top left corner is `origin` with
    /// `texels`, row-major over the region: texel `(x, y)` of the region is `texels[y * size.0 + x]`. The texels
    /// outside the region keep their contents. `sub` is a level and layer of a texture
    /// ([`GpuTexture2d::sub`](GpuTexture2d::sub), `level`, `layer`); for a texture with one level and one layer,
    /// `texture.sub(0, 0)?` is the whole texture. Provisional (D344).
    ///
    /// The write is a `Queue::write_texture`, like [`write_texture`](Self::write_texture): ordered after every earlier
    /// submission and before the next one, and it makes no submission of GUST's own. A kernel recorded earlier into an
    /// unsubmitted encoder therefore sees the new data too; submit what must see the old texels first.
    ///
    /// # Errors
    ///
    /// - [`Error::ForeignPersistentBuffer`] for a texture of another device.
    /// - [`Error::TextureCopyUsage`] naming `COPY_DST` for an adopted texture that lacks it (a texture GUST creates has it).
    /// - [`Error::DeviceLost`] when the device's loss is recorded (checked first).
    /// - [`Error::TextureSize`] for a region with a zero side or one that is not inside the level, and when `texels` is
    ///   not exactly `size.0 * size.1` long. Nothing is written.
    pub fn write_texture_region<F: TextureFormat>(
        &self,
        sub: &GpuSubTexture2d<'_, F>,
        origin: (u32, u32),
        size: (u32, u32),
        texels: &[F::Texel],
    ) -> Result<(), Error> {
        self.check_not_lost()?;
        self.validate_texture_device(sub.parent())?;
        sub.parent().require_copy_usage(
            wgpu::TextureUsages::COPY_DST,
            "COPY_DST",
            "write_texture_region",
        )?;
        check_region(
            "write_texture_region",
            (sub.width(), sub.height()),
            origin,
            size,
        )?;
        self.write_texels_at::<F>(
            sub.as_wgpu_texture(),
            (sub.level(), sub.layer()),
            origin,
            size,
            texels,
        )
    }

    /// The host write of `texels` into (`level`, `layer`) of `raw`, whose size there is `width` by `height`.
    fn write_texels<F: TextureFormat>(
        &self,
        raw: &wgpu::Texture,
        level_layer: (u32, u32),
        size: (u32, u32),
        texels: &[F::Texel],
    ) -> Result<(), Error> {
        self.write_texels_at::<F>(raw, level_layer, (0, 0), size, texels)
    }

    /// The host write of `texels` into the region of (`level`, `layer`) of `raw` at `origin`, `width` by `height`
    /// texels. The caller has checked that the region is inside the level.
    fn write_texels_at<F: TextureFormat>(
        &self,
        raw: &wgpu::Texture,
        (level, layer): (u32, u32),
        (x, y): (u32, u32),
        (width, height): (u32, u32),
        texels: &[F::Texel],
    ) -> Result<(), Error> {
        let expected = u64::from(width) * u64::from(height);
        if texels.len() as u64 != expected {
            return Err(Error::TextureSize {
                width,
                height,
                reason: format!("expected {expected} texels, got {}", texels.len()),
            });
        }
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: raw,
                mip_level: level,
                origin: wgpu::Origin3d { x, y, z: layer },
                aspect: wgpu::TextureAspect::All,
            },
            &F::encode(texels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * F::BYTES),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        Ok(())
    }

    /// Copy `texture` back to host memory, row-major (the layout of [`write_texture`](Self::write_texture)).
    ///
    /// Blocks the calling thread until the copy has completed; not available on `wasm32`, where
    /// [`read_texture_async`](Self::read_texture_async) is the readback. The copy goes through a staging buffer
    /// whose rows are padded to 256 bytes (WebGPU's rule for a texture-to-buffer copy); the padding is removed here.
    /// The staging buffer is the pool's ([`buffer_pool_stats`](Self::buffer_pool_stats)) up to the 64 MiB class and an
    /// exact fresh buffer above it, as for a staged graph's read-back.
    ///
    /// # Errors
    ///
    /// - [`Error::ForeignPersistentBuffer`] for a texture of another device.
    /// - [`Error::DeviceLimit`] naming `max_buffer_size` when the padded staging buffer (`padded row bytes * height`)
    ///   is larger than the device's `max_buffer_size`: the readback is one copy, not row bands, so a very large
    ///   texture (rgba32f at 8192 x 8192 is 1 GiB) cannot be read back on a device with the default 256 MiB limit.
    /// - [`Error::OutOfMemory`] when the adapter has no memory for the staging buffer.
    /// - [`Error::DeviceLost`] when the device's loss is recorded (checked first).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_texture<F: TextureFormat>(
        &self,
        texture: &GpuTexture2d<F>,
    ) -> Result<Vec<F::Texel>, Error> {
        self.start_texture_readback(texture)?.wait(self)
    }

    /// [`read_texture`](Self::read_texture) of one mip level of one layer: its texels row-major over the level's own
    /// width and height. The errors are those of `read_texture` (the `max_buffer_size` one counts the level's own
    /// padded size). Blocks the calling thread (native only). Provisional (D344).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_subtexture<F: TextureFormat>(
        &self,
        sub: &GpuSubTexture2d<'_, F>,
    ) -> Result<Vec<F::Texel>, Error> {
        self.start_subtexture_readback(sub)?.wait(self)
    }

    /// [`read_subtexture`](Self::read_subtexture) without blocking the caller (the behaviour of
    /// [`read_texture_async`](Self::read_texture_async)). Provisional (D344).
    pub async fn read_subtexture_async<F: TextureFormat>(
        &self,
        sub: &GpuSubTexture2d<'_, F>,
    ) -> Result<Vec<F::Texel>, Error> {
        self.start_subtexture_readback(sub)?.finish(self).await
    }

    #[cfg_attr(
        not(target_arch = "wasm32"),
        doc = "[`read_texture`](Self::read_texture)"
    )]
    #[cfg_attr(target_arch = "wasm32", doc = "`read_texture`")]
    /// without blocking the caller. On native the future completes only while
    /// something polls the device; each poll of it polls the device once (see
    /// [`read_typed_buffer_async`](Self::read_typed_buffer_async), which behaves the same way).
    ///
    /// The errors are those of
    #[cfg_attr(
        not(target_arch = "wasm32"),
        doc = "[`read_texture`](Self::read_texture),"
    )]
    #[cfg_attr(target_arch = "wasm32", doc = "`read_texture`,")]
    /// the `max_buffer_size` one included.
    pub async fn read_texture_async<F: TextureFormat>(
        &self,
        texture: &GpuTexture2d<F>,
    ) -> Result<Vec<F::Texel>, Error> {
        self.start_texture_readback(texture)?.finish(self).await
    }

    /// Read the `size.0` by `size.1` (width by height) texels of `sub` whose top left corner is `origin`, row-major
    /// over the region (the layout of [`write_texture_region`](Self::write_texture_region)). `sub` is a level and layer
    /// of a texture; `texture.sub(0, 0)?` is the whole texture when it has one level and one layer. Provisional (D344).
    ///
    /// Blocks the calling thread (native only; [`read_texture_region_async`](Self::read_texture_region_async) is the
    /// readback on `wasm32`). It is one counted submission of GUST's own. The copy goes through a pooled staging
    /// buffer ([`buffer_pool_stats`](Self::buffer_pool_stats)) whose rows are padded to 256 bytes; the padding is
    /// removed here and the buffer goes back to the pool.
    ///
    /// # Errors
    ///
    /// - [`Error::ForeignPersistentBuffer`] for a texture of another device.
    /// - [`Error::TextureCopyUsage`] naming `COPY_SRC` for an adopted texture that lacks it.
    /// - [`Error::TextureSize`] for a region with a zero side or one that is not inside the level.
    /// - [`Error::DeviceLimit`] naming `max_buffer_size` when the padded staging buffer is larger than the device's
    ///   limit.
    /// - [`Error::OutOfMemory`] when the adapter has no memory for the staging buffer.
    /// - [`Error::DeviceLost`] when the device's loss is recorded (checked first).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_texture_region<F: TextureFormat>(
        &self,
        sub: &GpuSubTexture2d<'_, F>,
        origin: (u32, u32),
        size: (u32, u32),
    ) -> Result<Vec<F::Texel>, Error> {
        self.start_region_read(sub, origin, size, "read_texture_region")?
            .wait(self)
    }

    /// [`read_texture_region`](Self::read_texture_region) without blocking the caller (the behaviour of
    /// [`read_texture_async`](Self::read_texture_async)). The errors are the same. Provisional (D344).
    pub async fn read_texture_region_async<F: TextureFormat>(
        &self,
        sub: &GpuSubTexture2d<'_, F>,
        origin: (u32, u32),
        size: (u32, u32),
    ) -> Result<Vec<F::Texel>, Error> {
        self.start_region_read(sub, origin, size, "read_texture_region")?
            .finish(self)
            .await
    }

    /// Record the read of a region of `sub` into `encoder`, which you submit: the copy into a pooled staging buffer is
    /// the only command recorded, after whatever your encoder holds (a GUST batch from
    /// [`encode_batch`](Self::encode_batch), a pass of your own), so the read sees that frame's writes to the texture.
    /// This call makes 0 counted submissions ([`gust_submissions`](Self::gust_submissions)). After your
    /// `queue.submit`, call [`EncodedTextureRead::submitted`] with its index to request the mapping; it returns the
    /// [`PendingTextureRead`] to `finish` or `wait` for (the shape of [`encode_batch_read`](Self::encode_batch_read)).
    /// Provisional (D344).
    ///
    /// The region rules and the errors are those of [`read_texture_region`](Self::read_texture_region); every one
    /// is raised before anything is recorded, so an error leaves `encoder` as it was. The read holds the lease of a
    /// pooled texture ([`OwnedTexture2d`](crate::OwnedTexture2d)), so dropping the handle before your submission
    /// cannot hand its allocation out again; a texture from [`create_texture_2d`](Self::create_texture_2d) or an
    /// adopted one is kept alive by wgpu through the encoder. Do not change the texture with commands you add after
    /// this call until your submission (the copy reads it when the encoder runs). The texture needs the `COPY_SRC`
    /// use (a texture GUST creates has it). Dropping the [`EncodedTextureRead`] without `submitted` retires the
    /// staging buffer instead of returning it to the pool
    /// ([`PoolStats::retired`](crate::PoolStats::retired)); the commands you submit still run.
    pub fn encode_read_texture<F: TextureFormat>(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        sub: &GpuSubTexture2d<'_, F>,
        origin: (u32, u32),
        size: (u32, u32),
    ) -> Result<EncodedTextureRead<F>, Error> {
        self.check_not_lost()?;
        self.validate_texture_device(sub.parent())?;
        sub.parent().require_copy_usage(
            wgpu::TextureUsages::COPY_SRC,
            "COPY_SRC",
            "encode_read_texture",
        )?;
        check_region(
            "encode_read_texture",
            (sub.width(), sub.height()),
            origin,
            size,
        )?;
        self.record_texture_copy::<F>(
            encoder,
            sub.as_wgpu_texture(),
            (sub.level(), sub.layer()),
            origin,
            size,
            sub.parent().lease.clone(),
        )
    }

    /// The host read of a region: checks, one encoder of GUST's own, one counted submission, the mapping requested.
    fn start_region_read<F: TextureFormat>(
        &self,
        sub: &GpuSubTexture2d<'_, F>,
        origin: (u32, u32),
        size: (u32, u32),
        operation: &'static str,
    ) -> Result<PendingTextureRead<F>, Error> {
        self.check_not_lost()?;
        self.validate_texture_device(sub.parent())?;
        sub.parent()
            .require_copy_usage(wgpu::TextureUsages::COPY_SRC, "COPY_SRC", operation)?;
        check_region(operation, (sub.width(), sub.height()), origin, size)?;
        self.submit_texture_read::<F>(
            sub.as_wgpu_texture(),
            (sub.level(), sub.layer()),
            origin,
            size,
            sub.parent().lease.clone(),
        )
    }

    /// Record the copy of a region into a fresh encoder of GUST's own, submit it (one counted submission) and request
    /// the mapping. The caller has checked the device, `COPY_SRC` and the region.
    fn submit_texture_read<F: TextureFormat>(
        &self,
        raw: &wgpu::Texture,
        level_layer: (u32, u32),
        origin: (u32, u32),
        size: (u32, u32),
        texture: Option<Arc<TextureLease>>,
    ) -> Result<PendingTextureRead<F>, Error> {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("GUST texture readback encoder"),
            });
        let pending =
            self.record_texture_copy::<F>(&mut encoder, raw, level_layer, origin, size, texture)?;
        let submission = self.submit_counted([encoder.finish()]);
        Ok(pending.submitted(&submission))
    }

    /// Take a pooled staging buffer for the region and record `copy_texture_to_buffer` into `encoder`; the result is
    /// unsubmitted. The caller has checked the device, `COPY_SRC` and the region.
    fn record_texture_copy<F: TextureFormat>(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        raw: &wgpu::Texture,
        (level, layer): (u32, u32),
        (x, y): (u32, u32),
        (width, height): (u32, u32),
        texture: Option<Arc<TextureLease>>,
    ) -> Result<EncodedTextureRead<F>, Error> {
        let layout = RowLayout::new(width, height, F::BYTES);
        let lease = self.lease_texture_staging(layout.staging_bytes())?;
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: raw,
                mip_level: level,
                origin: wgpu::Origin3d { x, y, z: layer },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: lease.buffer(),
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(layout.padded_row()),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        Ok(EncodedTextureRead::recorded(
            lease, layout, self.id, texture,
        ))
    }

    /// The pooled readback of the whole of `texture` (see [`read_texture`](Self::read_texture)).
    fn start_texture_readback<F: TextureFormat>(
        &self,
        texture: &GpuTexture2d<F>,
    ) -> Result<PendingTextureRead<F>, Error> {
        self.check_not_lost()?;
        self.validate_texture_device(texture)?;
        texture.require_copy_usage(wgpu::TextureUsages::COPY_SRC, "COPY_SRC", "read_texture")?;
        Self::require_whole_texture(texture, "read_texture")?;
        self.submit_texture_read::<F>(
            &texture.raw,
            (0, 0),
            (0, 0),
            (texture.width, texture.height),
            texture.lease.clone(),
        )
    }

    /// The pooled readback of one level of one layer (see [`read_subtexture`](Self::read_subtexture)).
    fn start_subtexture_readback<F: TextureFormat>(
        &self,
        sub: &GpuSubTexture2d<'_, F>,
    ) -> Result<PendingTextureRead<F>, Error> {
        self.check_not_lost()?;
        self.validate_texture_device(sub.parent())?;
        sub.parent().require_copy_usage(
            wgpu::TextureUsages::COPY_SRC,
            "COPY_SRC",
            "read_subtexture",
        )?;
        self.submit_texture_read::<F>(
            sub.as_wgpu_texture(),
            (sub.level(), sub.layer()),
            (0, 0),
            (sub.width(), sub.height()),
            sub.parent().lease.clone(),
        )
    }

    /// The erased half of a texture readback: copy (`level`, `layer`) of `raw`, `width` by `height` texels there
    /// (`bytes_per_texel` each), into a mappable staging buffer, submit the copy and request the mapping. The caller has
    /// checked the device and `COPY_SRC`; `capture` (native only) is its caller.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn start_raw_texture_readback(
        &self,
        raw: &wgpu::Texture,
        bytes_per_texel: u32,
        (level, layer): (u32, u32),
        (width, height): (u32, u32),
    ) -> Result<RawTextureReadback, Error> {
        self.check_not_lost()?;
        let row_bytes = width * bytes_per_texel;
        let padded_row = row_bytes.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let size = u64::from(padded_row) * u64::from(height);
        let label = "GUST texture readback";
        let readback = self.allocate(
            label,
            size,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        )?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("GUST texture readback encoder"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: raw,
                mip_level: level,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: layer,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.submit_counted([encoder.finish()]);

        let mapped = Completion::new();
        let callback = mapped.clone();
        readback.map_async(wgpu::MapMode::Read, .., move |result| {
            let _ = callback.complete(result.map_err(|error| error.to_string()));
        });
        Ok(RawTextureReadback {
            mapping: PendingMapping { readback, mapped },
            height: height as usize,
            row_bytes: row_bytes as usize,
            padded_row: padded_row as usize,
            lost: self.lost.clone(),
        })
    }

    /// Create a sampler with the given options (the same address mode on both axes).
    ///
    /// A [`Filter::Linear`] sampler is created on any device. It binds over 16-bit float textures on every device, and
    /// over a 32-bit float texture only on one that enabled `float32-filterable`
    /// ([`float32_filterable`](Self::float32_filterable)); a launch that binds a 32-bit float texture elsewhere is
    /// [`Error::TextureFilter`] at submit. A [`Filter::Nearest`] sampler binds on every device. The same holds for the
    /// mip filter ([`SamplerOptions::mip_filter`]), because the non-filtering layout asks wgpu for a sampler that
    /// filters nowhere. A kernel never reads it (its
    /// `sample` reads level 0 of the level it is bound to); it is for a pass of your own through
    /// [`GpuSampler::as_wgpu_sampler`].
    pub fn create_sampler(&self, options: SamplerOptions) -> Result<GpuSampler, Error> {
        // `Filter` and `Address` are `#[non_exhaustive]`: a later variant this backend has no mapping for is refused.
        let unknown = || Error::SamplerOptions {
            filter: options.filter,
            address: options.address,
        };
        let filter = match options.filter {
            Filter::Nearest => wgpu::FilterMode::Nearest,
            Filter::Linear => wgpu::FilterMode::Linear,
            _ => return Err(unknown()),
        };
        let address = match options.address {
            Address::ClampToEdge => wgpu::AddressMode::ClampToEdge,
            Address::Repeat => wgpu::AddressMode::Repeat,
            _ => return Err(unknown()),
        };
        let mip_filter = match options.mip_filter {
            Filter::Nearest => wgpu::MipmapFilterMode::Nearest,
            Filter::Linear => wgpu::MipmapFilterMode::Linear,
            _ => return Err(unknown()),
        };
        let raw = self.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("GUST sampler"),
            address_mode_u: address,
            address_mode_v: address,
            address_mode_w: address,
            mag_filter: filter,
            min_filter: filter,
            mipmap_filter: mip_filter,
            ..Default::default()
        });
        Ok(GpuSampler {
            raw,
            options,
            device_id: self.id,
        })
    }
}

/// A texture readback after its copy was submitted and its mapping requested, before any decode: the bytes of the
/// texels as stored, which `capture` hands to `gust` (the host texture reads use [`PendingTextureRead`] instead).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct RawTextureReadback {
    mapping: PendingMapping,
    height: usize,
    /// The bytes of one row of texels.
    row_bytes: usize,
    /// The bytes of one row in the staging buffer: `row_bytes` rounded up to 256.
    padded_row: usize,
    /// The device's loss slot: a failed wait, poll or mapping is `Error::DeviceLost` once the loss is recorded.
    lost: crate::LostSlot,
}

#[cfg(not(target_arch = "wasm32"))]
impl RawTextureReadback {
    /// Block until the device has finished the submitted work (see `TypedReadback::wait`). A failed wait is
    /// `Error::DeviceLost` when the loss is recorded after one flushing poll, else `Error::Poll`.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn wait(&self, device: &wgpu::Device) -> Result<(), Error> {
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| self.lost.poll_error(device, &error))?;
        Ok(())
    }

    /// Await the mapping, copy the rows out without their padding and unmap. A failed poll or mapping is
    /// `Error::DeviceLost` when the loss is recorded (see `LostSlot::refine_mapping`).
    pub(crate) async fn finish(self, device: &wgpu::Device) -> Result<Vec<u8>, Error> {
        let Self {
            mapping: PendingMapping { readback, mapped },
            height,
            row_bytes,
            padded_row,
            lost,
        } = self;
        MappingReady { device, mapped }
            .await
            .map_err(|error| lost.refine_mapping(device, error))?;
        let view = readback
            .get_mapped_range(..)
            .map_err(|error| lost.refine_mapping(device, Error::Map(error.to_string())))?;
        let mut packed = Vec::with_capacity(row_bytes * height);
        for row in 0..height {
            let start = row * padded_row;
            packed.extend_from_slice(&view[start..start + row_bytes]);
        }
        drop(view);
        readback.unmap();
        Ok(packed)
    }
}

/// [`Error::TextureSize`] unless the region of `size` at `origin` is not empty and lies inside a level of `level_size`.
fn check_region(
    operation: &str,
    (level_width, level_height): (u32, u32),
    (x, y): (u32, u32),
    (width, height): (u32, u32),
) -> Result<(), Error> {
    let reason = if width == 0 || height == 0 {
        format!("{operation}: a region needs at least one texel along each axis")
    } else if u64::from(x) + u64::from(width) > u64::from(level_width)
        || u64::from(y) + u64::from(height) > u64::from(level_height)
    {
        format!(
            "{operation}: the region {width}x{height} at ({x}, {y}) is not inside the {level_width}x{level_height} level"
        )
    } else {
        return Ok(());
    };
    Err(Error::TextureSize {
        width,
        height,
        reason,
    })
}
