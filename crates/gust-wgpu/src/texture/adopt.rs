//! Adopting a texture the caller created (slice m15.texshare, M15 item 2, row R4b): a surface texture or a target the
//! caller's renderer made, wrapped as a [`GpuTexture2d`] so a kernel can read or write it.

use std::marker::PhantomData;

use gust::texture::{TextureFormat, TextureUse};

use super::{GpuTexture2d, mapped_format};
use crate::{Error, HeadlessDevice};

/// The refusal of one adoption check.
fn refusal(check: &'static str, reason: String) -> Error {
    Error::TextureAdoption { check, reason }
}

/// The dialect's uses a wgpu texture's usages stand for: the inverse of `wgpu_usages` for the three uses (the two copy
/// usages are not part of [`TextureUse`]).
fn uses_of(usage: wgpu::TextureUsages) -> TextureUse {
    let mut uses = TextureUse::NONE;
    if usage.contains(wgpu::TextureUsages::TEXTURE_BINDING) {
        uses = uses | TextureUse::SAMPLED;
    }
    if usage.contains(wgpu::TextureUsages::STORAGE_BINDING) {
        uses = uses | TextureUse::STORAGE;
    }
    if usage.contains(wgpu::TextureUsages::RENDER_ATTACHMENT) {
        uses = uses | TextureUse::TARGET;
    }
    uses
}

impl<F: TextureFormat> GpuTexture2d<F> {
    /// [`Error::TextureCopyUsage`] unless the wgpu texture has the copy usage `needed` (named `name`): a texture
    /// GUST created always has both copies, an adopted one has what its creator gave it.
    pub(super) fn require_copy_usage(
        &self,
        needed: wgpu::TextureUsages,
        name: &'static str,
        operation: &'static str,
    ) -> Result<(), Error> {
        if self.raw.usage().contains(needed) {
            Ok(())
        } else {
            Err(Error::TextureCopyUsage {
                operation,
                missing: name,
            })
        }
    }
}

impl HeadlessDevice {
    /// Wrap a texture the caller created, so a kernel can sample it, store into it or load from it: the surface
    /// texture of a frame, or a target the renderer made. Provisional (D344).
    ///
    /// The texture is the caller's: GUST never returns it to the texture pool and never destroys it. The returned
    /// [`GpuTexture2d`] holds a clone of the wgpu handle, so the texture stays alive for as long as either of you
    /// holds it. It binds wherever a texture from [`create_texture_2d`](Self::create_texture_2d) does, and its view
    /// ([`GpuTexture2d::as_wgpu_view`]) and texture ([`GpuTexture2d::as_wgpu_texture`]) are yours for a raw pass in the
    /// same encoder as a GUST batch. Adoption makes no wgpu call that touches the device beyond creating the
    /// default view, and no submission.
    ///
    /// Today `F` must be a format GUST has. The usual surface formats (`Bgra8Unorm`, `Rgba8Unorm` and their sRGB forms)
    /// are not, so a surface texture adopts only when its format is one of GUST's (for example `Rgba16Float`, where the
    /// surface offers it); the others are refused as `format`. A target your renderer creates in a GUST format adopts.
    ///
    /// # Your duties
    ///
    /// - Do not `destroy` the texture, or present a surface texture, while GUST can still use it: a job from
    ///   `encode_batch`, `encode_prepared` or `encode_dispatch_indirect` not yet submitted, or a `PreparedBatch` that binds it. That use is a wgpu
    ///   validation error, not an [`Error`] of GUST's.
    /// - A `PreparedBatch` binds the texture for the batch's whole life. A surface texture is new each frame: adopt it
    ///   each frame and bind it with `encode_batch`, not with a prepared batch kept across frames.
    /// - Your own passes on the texture are ordered by your encoder, as for any GUST texture; GUST tracks nothing
    ///   across calls.
    ///
    /// # Precondition: the texture must come from this device
    ///
    /// A `wgpu::Texture` does not name the device that created it, so GUST cannot check this. Adopt only a texture
    /// made by the device this `HeadlessDevice` wraps ([`adopt`](Self::adopt) shares one device with a renderer; the
    /// texture must be that renderer's). A texture of another device, even of one on the same adapter, is the caller's
    /// error, and wgpu's validation is the backstop. Observed (RTX 5090, wgpu 30.0.2, a texture of a second device
    /// of the same adapter and instance): adoption succeeds, and the first use, `encode_batch` binding the texture,
    /// panics inside wgpu's default uncaptured-error handler with a validation error from `Device::create_bind_group`
    /// that the texture view's device does not match. It is not an [`Error`] of GUST's; with a handler of your own
    /// you get that handler's behaviour. Only that case was observed; a texture of another instance is not covered.
    ///
    /// # Checks
    ///
    /// Each is a refusal as [`Error::TextureAdoption`] naming the check, made before the view is created:
    ///
    /// - `format`: the texture's format is that of `F` (and `F` is a format this backend maps).
    /// - `dimension`: the texture is 2-D.
    /// - `samples`: one sample per texel (a multisampled texture cannot be bound as a texture or a storage texture).
    /// - `mip levels`: one mip level (a texture GUST creates may have levels,
    ///   [`with_mip_levels`](gust::texture::TextureOptions::with_mip_levels); adopting one is not supported).
    /// - `layers`: one array layer (a texture GUST creates may have layers,
    ///   [`with_layers`](gust::texture::TextureOptions::with_layers); adopting one is not supported).
    /// - `size`: each side is at most this device's `max_texture_dimension_2d`.
    /// - `usages`: at least one of `TEXTURE_BINDING`, `STORAGE_BINDING` and `RENDER_ATTACHMENT`, which become
    ///   [`TextureUse::SAMPLED`], [`TextureUse::STORAGE`] and [`TextureUse::TARGET`]
    ///   ([`uses`](GpuTexture2d::uses) reports them). A texture with none has no use GUST can bind, and is refused.
    ///
    /// A refusal consumes `texture`; a `wgpu::Texture` is a cheap handle, so [`Clone`] it first if you need it back.
    ///
    /// # What adoption does not check
    ///
    /// - **The copy usages.** A texture without `COPY_SRC` adopts, and [`read_texture`](Self::read_texture) of it is
    ///   [`Error::TextureCopyUsage`], not a wgpu validation error. The same holds for `COPY_DST` and
    ///   [`write_texture`](Self::write_texture). [`write_subtexture`](Self::write_subtexture),
    ///   [`read_subtexture`](Self::read_subtexture) and [`read_subtexture_async`](Self::read_subtexture_async) of its
    ///   `level(0)` need the same copy usages. Kernels that bind the texture need neither.
    /// - **Attachment-only usages.** A texture with `TRANSIENT_ATTACHMENT | RENDER_ATTACHMENT` adopts as
    ///   [`TextureUse::TARGET`], but it has no GUST use: no kernel binds it and it cannot be copied.
    /// - **The contents.** They are whatever the caller left. Do not rely on zeros (D39).
    /// - **The twin.** The CPU twin has no adopted texture: it cannot, because the texture is the renderer's. Mirror
    ///   the data on the host as a twin texture of your own; GUST makes no twin claim about an adopted one.
    ///
    /// # Errors
    ///
    /// [`Error::TextureAdoption`] for each check above; [`Error::TextureFormat`] when `F` is a format this backend does
    /// not map.
    ///
    /// ```no_run
    /// use gust::TextureUse;
    /// use gust::texture::R32Float;
    /// use gust_wgpu::{HeadlessDevice, wgpu};
    ///
    /// # fn adopt(device: &HeadlessDevice, renderer_texture: wgpu::Texture) -> Result<(), gust_wgpu::Error> {
    /// // `renderer_texture` came from the device `device` wraps, with TEXTURE_BINDING and STORAGE_BINDING.
    /// let texture = device.adopt_texture_2d::<R32Float>(renderer_texture)?;
    /// assert_eq!(texture.uses(), TextureUse::SAMPLED | TextureUse::STORAGE);
    /// # Ok(())
    /// # }
    /// ```
    pub fn adopt_texture_2d<F: TextureFormat>(
        &self,
        texture: wgpu::Texture,
    ) -> Result<GpuTexture2d<F>, Error> {
        let expected = mapped_format("adopt_texture_2d", F::FORMAT)?;
        if texture.format() != expected {
            return Err(refusal(
                "format",
                format!(
                    "the texture is {:?}, the adopted type is {expected:?}",
                    texture.format()
                ),
            ));
        }
        if texture.dimension() != wgpu::TextureDimension::D2 {
            return Err(refusal(
                "dimension",
                format!("the texture is {:?}, not 2-D", texture.dimension()),
            ));
        }
        if texture.sample_count() != 1 {
            return Err(refusal(
                "samples",
                format!(
                    "the texture has {} samples per texel, GUST binds one",
                    texture.sample_count()
                ),
            ));
        }
        if texture.mip_level_count() != 1 {
            return Err(refusal(
                "mip levels",
                format!(
                    "the texture has {} mip levels, GUST binds one",
                    texture.mip_level_count()
                ),
            ));
        }
        if texture.depth_or_array_layers() != 1 {
            return Err(refusal(
                "layers",
                format!(
                    "the texture has {} array layers, GUST binds one",
                    texture.depth_or_array_layers()
                ),
            ));
        }
        let (width, height) = (texture.width(), texture.height());
        let maximum = self.limits.max_texture_dimension_2d;
        if width > maximum || height > maximum {
            return Err(refusal(
                "size",
                format!(
                    "the texture is {width}x{height}, this device's max_texture_dimension_2d is {maximum}"
                ),
            ));
        }
        let uses = uses_of(texture.usage());
        if uses == TextureUse::NONE {
            return Err(refusal(
                "usages",
                format!(
                    "the texture's usages {:?} include none of TEXTURE_BINDING, STORAGE_BINDING and RENDER_ATTACHMENT",
                    texture.usage()
                ),
            ));
        }
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Ok(GpuTexture2d {
            raw: texture,
            view,
            width,
            height,
            mip_levels: 1,
            layers: 1,
            uses,
            device_id: self.id,
            subs: None,
            lease: None,
            format: PhantomData,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wgpu_usages_map_back_to_the_dialect_uses() {
        let copies = wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST;
        assert_eq!(uses_of(copies), TextureUse::NONE);
        assert_eq!(
            uses_of(copies | wgpu::TextureUsages::TEXTURE_BINDING),
            TextureUse::SAMPLED
        );
        assert_eq!(
            uses_of(wgpu::TextureUsages::STORAGE_BINDING),
            TextureUse::STORAGE
        );
        assert_eq!(
            uses_of(wgpu::TextureUsages::RENDER_ATTACHMENT),
            TextureUse::TARGET
        );
        assert_eq!(
            uses_of(wgpu::TextureUsages::all()),
            TextureUse::SAMPLED | TextureUse::STORAGE | TextureUse::TARGET
        );
        for uses in [
            TextureUse::NONE,
            TextureUse::SAMPLED,
            TextureUse::STORAGE,
            TextureUse::TARGET,
            TextureUse::SAMPLED | TextureUse::STORAGE,
            TextureUse::SAMPLED | TextureUse::TARGET,
            TextureUse::STORAGE | TextureUse::TARGET,
            TextureUse::SAMPLED | TextureUse::STORAGE | TextureUse::TARGET,
        ] {
            assert_eq!(uses_of(super::super::wgpu_usages(uses)), uses);
        }
    }
}
