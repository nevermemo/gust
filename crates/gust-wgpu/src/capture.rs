//! The GPU side of capture (slice g2.cap, and m15.texcap for textures): copy a call's bound buffers and textures to the
//! host so that the generated `capture` of a kernel can replay the call on its CPU twin. The device-neutral API
//! (`Captured`, `run_element`, `run_until`) is [`gust::capture`]; this file implements its [`CaptureDevice`],
//! [`CaptureTextures`] and [`CaptureSamplers`] for [`HeadlessDevice`].
//!
//! A buffer can be copied when it was created with `COPY_SRC`: every read-write buffer, `GpuVec`, pool buffer, indirect
//! buffer and uniform is, and a read-only storage buffer is when the device was opened with
//! [`DeviceOptions::capture`](crate::DeviceOptions::capture). Any other is [`Error::PersistentBufferNotReadable`],
//! and the error message of the capture names that option. A texture can be copied when its wgpu texture has
//! `COPY_SRC`: every texture GUST creates does, an adopted one has what its creator gave it, and one without it is
//! [`Error::TextureCopyUsage`] (operation `"capture"`), raised before that texture's copy is encoded (a parameter
//! declared before it may already have been copied). Native only: the copy blocks,
//! like `read_typed_buffer`. Each copy is one GUST submission.

use gust::capture::{BufferCopy, CaptureDevice, CaptureSamplers, CaptureTextures, TextureBytes};
use gust::texture::SamplerOptions;
use gust::{Extent, GpuPod, KernelDescriptor, LengthRule};

use crate::completion::blocking::block_on_mapping;
use crate::texture::TextureBinding;
use crate::{BufferBinding, Error, GpuSamplerBinding, HeadlessDevice, Raw};

/// What to say when a read-only buffer cannot be captured.
const NOT_CAPTURABLE_HINT: &str = "open the device with `DeviceOptions::default().with_capture(true)` so read-only \
     buffers can be captured, or create the buffer with `GpuBufferAccess::ReadWrite`";

/// What to say when a texture cannot be captured for want of `COPY_SRC`.
const TEXTURE_NOT_CAPTURABLE_HINT: &str = "create the texture with the `COPY_SRC` usage (a texture adopted from the \
     caller keeps the usages its creator gave it), or capture a copy of it";

impl CaptureDevice for HeadlessDevice {
    /// The dispatch's own validation (`validate_dispatch_extent`: kind, layout, device, access, length, aliasing). A
    /// `GUST_DEBUG=1` debug kernel's hidden buffer is not counted: a launch supplies it, a capture launches nothing, so
    /// no buffer is leased, no report is made and the check is judged over the buffers the call binds (m15.capdbg).
    fn check_call(
        &self,
        kernel: &KernelDescriptor,
        extent: Extent,
        bindings: &[BufferBinding<'_>],
    ) -> Result<(), Error> {
        crate::validate_capture_extent(
            self.id,
            self.float32_filterable(),
            kernel,
            extent,
            bindings,
            &[],
        )
        .map(|_| ())
    }

    fn capture_buffer<T: GpuPod>(
        &self,
        binding: &BufferBinding<'_>,
    ) -> Result<BufferCopy<T>, Error> {
        if binding.device_id != self.id {
            return Err(Error::ForeignPersistentBuffer);
        }
        let length = if binding.independent_length {
            LengthRule::Independent
        } else {
            LengthRule::Shared
        };
        let raw = binding.buffer();
        if !raw.usage().contains(wgpu::BufferUsages::COPY_SRC) {
            return Err(Error::PersistentBufferNotReadable);
        }
        // `len` is the logical length: a pooled buffer's allocation can be larger.
        let readback = self.start_raw_readback::<T>(raw, binding.len);
        readback.wait(&self.device)?;
        let values = block_on_mapping(readback.finish(&self.device))?;
        Ok(BufferCopy { values, length })
    }

    fn hint(error: &Error) -> Option<&'static str> {
        match error {
            Error::PersistentBufferNotReadable => Some(NOT_CAPTURABLE_HINT),
            Error::TextureCopyUsage {
                operation: "capture",
                ..
            } => Some(TEXTURE_NOT_CAPTURABLE_HINT),
            _ => None,
        }
    }
}

impl CaptureTextures for HeadlessDevice {
    /// Copy the bound sub-resource (the mip level and array layer the binding names, at that level's size) to the host
    /// as stored bytes. A plain texture is level 0, layer 0; a whole chain or array never gets here (the call check
    /// refuses it). The `COPY_SRC` check is on the wgpu texture's own usage and falls before the copy is encoded, so a
    /// refused texture submits nothing.
    ///
    /// # Errors
    ///
    /// [`Error::ForeignPersistentBuffer`] for a binding of another device; [`Error::BindingKind`] (parameter
    /// `"capture_texture"`, the call itself) for a binding that is not a texture; [`Error::TextureSubresource`] and
    /// [`Error::TextureCopyUsage`] as above; [`Error::DeviceLost`] when the device was lost before or during the
    /// copy.
    fn capture_texture(&self, binding: &BufferBinding<'_>) -> Result<TextureBytes, Error> {
        if binding.device_id != self.id {
            return Err(Error::ForeignPersistentBuffer);
        }
        let (Raw::Texture(raw, level, layer), Some(texture)) = (binding.raw, binding.texture)
        else {
            // The generated `capture` never gets here (the call check proved the kind); a direct call with a buffer
            // binding is refused as a binding of the wrong kind.
            return Err(Error::BindingKind {
                // No kernel parameter is involved; the call itself is named (documented on `Error::BindingKind`).
                parameter: "capture_texture".to_owned(),
                expected: gust::BindingKind::Texture,
                actual: binding.kind,
            });
        };
        // Every field is named, so the next field a slice adds stops this from compiling until capture reads it.
        // `width` and `height` are the bound level's own size. The generated `capture` never gets here with more than
        // one level or layer (the call check refuses it first); a direct call does, and is refused the same way.
        let TextureBinding {
            view: _,
            format,
            width,
            height,
            levels,
            layers,
            uses,
            lease: _,
        } = texture;
        if (levels, layers) != (1, 1) {
            return Err(Error::TextureSubresource {
                operation: "capture".to_owned(),
                reason: format!(
                    "the texture has {levels} mip levels and {layers} layers and binds one at a time: bind `level(k)`, `layer(i)` or `sub(level, layer)`"
                ),
            });
        }
        if !raw.usage().contains(wgpu::TextureUsages::COPY_SRC) {
            return Err(Error::TextureCopyUsage {
                operation: "capture",
                missing: "COPY_SRC",
            });
        }
        let readback = self.start_raw_texture_readback(
            raw,
            format.texel_bytes(),
            (level, layer),
            (width, height),
        )?;
        readback.wait(&self.device)?;
        let bytes = block_on_mapping(readback.finish(&self.device))?;
        Ok(TextureBytes {
            width,
            height,
            format,
            uses,
            bytes,
        })
    }
}

impl CaptureSamplers for HeadlessDevice {
    /// [`check_call`](CaptureDevice::check_call) with the call's samplers: a linear sampler on a device opened without
    /// `float32-filterable` is [`Error::TextureFilter`], as at a dispatch: a linear sampler over 16-bit float textures
    /// passes on every device (the launch would take the filterable layout variant), one in a call that binds a 32-bit
    /// float texture does not.
    fn check_sampled_call(
        &self,
        kernel: &KernelDescriptor,
        extent: Extent,
        bindings: &[BufferBinding<'_>],
        samplers: &[GpuSamplerBinding<'_>],
    ) -> Result<(), Error> {
        crate::validate_capture_extent(
            self.id,
            self.float32_filterable()
                || self.launch_takes_filterable_layout(kernel, bindings, samplers),
            kernel,
            extent,
            bindings,
            samplers,
        )
        .map(|_| ())
    }

    fn sampler_options(binding: &GpuSamplerBinding<'_>) -> SamplerOptions {
        binding.options()
    }
}
