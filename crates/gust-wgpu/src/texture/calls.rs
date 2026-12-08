//! The texture and sampler calls of a [`HeadlessDevice`]: create a texture, write it, read it back, and create a
//! sampler.

use std::marker::PhantomData;

use gust::texture::{Address, Filter, SamplerOptions, TextureFormat, TextureUse};

use super::{GpuSampler, GpuTexture2d, allowed_uses, mapped_format, wgpu_usages};
use crate::{Completion, Error, HeadlessDevice, MappingReady, PendingMapping};

impl HeadlessDevice {
    /// Create a 2-D texture of format `F`, `width` by `height` texels, for the given uses.
    ///
    /// The texture can always be written ([`write_texture`](Self::write_texture)) and read back
    /// ([`read_texture_async`](Self::read_texture_async)); `uses` adds what a kernel may do with it: `SAMPLED` for a
    /// `Texture2D` parameter, `STORAGE` for a `StorageTexture2D` or `WriteTexture2D` one, `TARGET` for a render
    /// attachment. Its contents start as zeros.
    ///
    /// # Errors
    ///
    /// - [`Error::TextureSize`] for a zero width or height.
    /// - [`Error::DeviceLimit`] naming `max_texture_dimension_2d` for a side above the device's limit.
    /// - [`Error::TextureUse`] when the format does not allow one of `uses` on this device.
    /// - [`Error::OutOfMemory`] when the adapter has no memory for it (native).
    pub fn create_texture_2d<F: TextureFormat>(
        &self,
        width: u32,
        height: u32,
        uses: TextureUse,
    ) -> Result<GpuTexture2d<F>, Error> {
        let format = self.check_texture_request::<F>(width, height, uses)?;
        let (raw, view) = self.new_wgpu_texture(width, height, format, uses)?;
        Ok(GpuTexture2d {
            raw,
            view,
            width,
            height,
            uses,
            device_id: self.id,
            lease: None,
            format: PhantomData,
        })
    }

    /// The checks every texture creation makes, pooled or not, before any wgpu call: a zero side, the device's
    /// `max_texture_dimension_2d`, and the uses the format allows. Returns the wgpu format.
    pub(super) fn check_texture_request<F: TextureFormat>(
        &self,
        width: u32,
        height: u32,
        uses: TextureUse,
    ) -> Result<wgpu::TextureFormat, Error> {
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
        let format = mapped_format("create_texture_2d", F::FORMAT)?;
        let allowed = allowed_uses(format, self.device.features());
        if !allowed.contains(uses) {
            return Err(Error::TextureUse {
                parameter: "create_texture_2d".to_owned(),
                required: uses,
                actual: allowed,
            });
        }
        Ok(format)
    }

    /// One fresh wgpu texture of `format` with its default view: one level, one layer, one sample, zero-filled by
    /// wgpu. On native it is created inside an out-of-memory scope.
    pub(super) fn new_wgpu_texture(
        &self,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        uses: TextureUse,
    ) -> Result<(wgpu::Texture, wgpu::TextureView), Error> {
        let label = "GUST texture";
        #[cfg(not(target_arch = "wasm32"))]
        let bytes = u64::from(width)
            * u64::from(height)
            * u64::from(format.block_copy_size(None).unwrap_or(0));
        #[cfg(not(target_arch = "wasm32"))]
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let raw = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu_usages(uses),
            view_formats: &[],
        });
        #[cfg(not(target_arch = "wasm32"))]
        self.finish_scope(label, bytes, scope.pop())?;
        let view = raw.create_view(&wgpu::TextureViewDescriptor::default());
        Ok((raw, view))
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
    /// ([`Error::TextureSize`] otherwise).
    ///
    /// The write is a `Queue::write_texture`: ordered after every earlier submission and before the next one, so a
    /// kernel submitted afterwards reads what was written.
    pub fn write_texture<F: TextureFormat>(
        &self,
        texture: &GpuTexture2d<F>,
        texels: &[F::Texel],
    ) -> Result<(), Error> {
        self.validate_texture_device(texture)?;
        texture.require_copy_usage(wgpu::TextureUsages::COPY_DST, "COPY_DST", "write_texture")?;
        let expected = u64::from(texture.width) * u64::from(texture.height);
        if texels.len() as u64 != expected {
            return Err(Error::TextureSize {
                width: texture.width,
                height: texture.height,
                reason: format!("expected {expected} texels, got {}", texels.len()),
            });
        }
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture.raw,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &F::encode(texels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(texture.width * F::BYTES),
                rows_per_image: Some(texture.height),
            },
            wgpu::Extent3d {
                width: texture.width,
                height: texture.height,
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
    ///
    /// # Errors
    ///
    /// - [`Error::ForeignPersistentBuffer`] for a texture of another device.
    /// - [`Error::DeviceLimit`] naming `max_buffer_size` when the padded staging buffer (`padded row bytes * height`)
    ///   is larger than the device's `max_buffer_size`: the readback is one copy, not row bands, so a very large
    ///   texture (rgba32f at 8192 x 8192 is 1 GiB) cannot be read back on a device with the default 256 MiB limit.
    /// - [`Error::OutOfMemory`] when the adapter has no memory for the staging buffer.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_texture<F: TextureFormat>(
        &self,
        texture: &GpuTexture2d<F>,
    ) -> Result<Vec<F::Texel>, Error> {
        let readback = self.start_texture_readback(texture)?;
        readback.wait(&self.device)?;
        crate::block_on_mapping(readback.finish(&self.device))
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
        self.start_texture_readback(texture)?
            .finish(&self.device)
            .await
    }

    /// Copy `texture` into a mappable staging buffer, submit the copy and request the mapping.
    fn start_texture_readback<F: TextureFormat>(
        &self,
        texture: &GpuTexture2d<F>,
    ) -> Result<TextureReadback<F>, Error> {
        self.validate_texture_device(texture)?;
        texture.require_copy_usage(wgpu::TextureUsages::COPY_SRC, "COPY_SRC", "read_texture")?;
        let raw = self.start_raw_texture_readback(
            &texture.raw,
            F::BYTES,
            texture.width,
            texture.height,
            0,
            0,
        )?;
        Ok(TextureReadback {
            raw,
            format: PhantomData,
        })
    }

    /// The erased half of a texture readback: copy `width` by `height` texels of one level and layer of `texture`
    /// (`bytes_per_texel` each) into a mappable staging buffer, submit the copy and request the mapping. The caller has
    /// checked the device and `COPY_SRC`; `read_texture` (level 0, layer 0 of a whole texture) and `capture` share it.
    pub(crate) fn start_raw_texture_readback(
        &self,
        texture: &wgpu::Texture,
        bytes_per_texel: u32,
        width: u32,
        height: u32,
        mip_level: u32,
        layer: u32,
    ) -> Result<RawTextureReadback, Error> {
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
                texture,
                mip_level,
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
        })
    }

    /// Create a sampler with the given options (the same address mode on both axes).
    ///
    /// A [`Filter::Linear`] sampler is created on any device and bound only on one that enabled
    /// `float32-filterable` ([`float32_filterable`](Self::float32_filterable)); binding it elsewhere is
    /// [`Error::TextureFilter`] at submit. A [`Filter::Nearest`] sampler binds on every device.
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
        let raw = self.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("GUST sampler"),
            address_mode_u: address,
            address_mode_v: address,
            address_mode_w: address,
            mag_filter: filter,
            min_filter: filter,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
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
/// texels as stored, which the typed [`TextureReadback`] decodes with its format and `capture` hands to `gust`.
pub(crate) struct RawTextureReadback {
    mapping: PendingMapping,
    height: usize,
    /// The bytes of one row of texels.
    row_bytes: usize,
    /// The bytes of one row in the staging buffer: `row_bytes` rounded up to 256.
    padded_row: usize,
}

impl RawTextureReadback {
    /// Block until the device has finished the submitted work (see `TypedReadback::wait`).
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn wait(&self, device: &wgpu::Device) -> Result<(), Error> {
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| Error::Poll(error.to_string()))?;
        Ok(())
    }

    /// Await the mapping, copy the rows out without their padding and unmap.
    pub(crate) async fn finish(self, device: &wgpu::Device) -> Result<Vec<u8>, Error> {
        let Self {
            mapping: PendingMapping { readback, mapped },
            height,
            row_bytes,
            padded_row,
        } = self;
        MappingReady { device, mapped }.await?;
        let view = readback
            .get_mapped_range(..)
            .map_err(|error| Error::Map(error.to_string()))?;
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

/// A typed texture readback: the raw readback and the format that decodes it.
struct TextureReadback<F> {
    raw: RawTextureReadback,
    format: PhantomData<fn() -> F>,
}

impl<F: TextureFormat> TextureReadback<F> {
    /// Block until the device has finished the submitted work (see `TypedReadback::wait`).
    #[cfg(not(target_arch = "wasm32"))]
    fn wait(&self, device: &wgpu::Device) -> Result<(), Error> {
        self.raw.wait(device)
    }

    /// Await the mapping, copy the rows out without their padding, unmap and decode.
    async fn finish(self, device: &wgpu::Device) -> Result<Vec<F::Texel>, Error> {
        Ok(F::decode(&self.raw.finish(device).await?))
    }
}
