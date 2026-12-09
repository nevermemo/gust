//! How a texture or sampler parameter meets a kernel's bindings: the coherence of its descriptor, the bind-group layout
//! entry it gets under the device's layout variant, and the submit-time checks of its binding.

use gust::texture::{Filter, SampleClass, TextureUse};
use gust::{
    Access, ParameterDescriptor, ShaderLayoutRules, TextureAccess, TextureLayout, TypeLayout,
    TypeLayoutKind,
};

use super::{
    FLOAT32_FILTERABLE_NAME, GpuSamplerBinding, TextureBinding, allowed_uses, class_format,
    mapped_format,
};
use crate::{BufferBinding, Error, HeadlessDevice};

/// The texel counts and the sampler count of a kernel's parameters, for the per-stage limits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TextureCounts {
    pub(crate) sampled: usize,
    pub(crate) storage: usize,
    pub(crate) samplers: usize,
}

impl TextureCounts {
    /// A kernel with no texture and no sampler.
    pub(crate) const NONE: Self = Self {
        sampled: 0,
        storage: 0,
        samplers: 0,
    };

    /// The counts of `resources`: sampled textures, storage textures (read-write and write-only) and samplers.
    pub(crate) fn of(resources: &[&ParameterDescriptor]) -> Self {
        let mut counts = Self::NONE;
        for parameter in resources {
            match parameter.kind {
                gust::ParameterKind::Texture => match texture_layout(parameter).map(|t| t.access) {
                    Some(TextureAccess::Sampled) => counts.sampled += 1,
                    Some(_) => counts.storage += 1,
                    None => {}
                },
                gust::ParameterKind::Sampler => counts.samplers += 1,
                _ => {}
            }
        }
        counts
    }
}

/// The texture facts of a parameter's resource layout, when it has them.
pub(crate) fn texture_layout(parameter: &ParameterDescriptor) -> Option<TextureLayout> {
    match parameter.resource_layout?.rules {
        ShaderLayoutRules::TextureV1(texture) => Some(texture),
        _ => None,
    }
}

/// The scalar class and width of a texture result type: a 32-bit scalar or a 2- or 4-wide vector of one.
fn result_shape(layout: TypeLayout) -> Option<(SampleClass, u32)> {
    let (scalar, count) = match layout.kind {
        TypeLayoutKind::Scalar(scalar) => (scalar, 1),
        TypeLayoutKind::Vector { scalar, count } => (scalar, count),
        _ => return None,
    };
    let class = match scalar {
        gust::ScalarKind::F32 => SampleClass::Float,
        gust::ScalarKind::U32 => SampleClass::Uint,
        gust::ScalarKind::I32 => SampleClass::Sint,
        _ => return None,
    };
    (matches!(count, 1 | 2 | 4)).then_some((class, count))
}

/// Whether the descriptor of a texture parameter is coherent: the facts [`ShaderLayoutRules::TextureV1`] carries agree
/// with each other and with the parameter's access. (The match against the compiler's reflection is `gust`'s, D17.)
pub(crate) fn texture_parameter_is_valid(parameter: &ParameterDescriptor) -> bool {
    let Some(layout) = parameter.resource_layout else {
        return false;
    };
    let ShaderLayoutRules::TextureV1(texture) = layout.rules else {
        return false;
    };
    let Some((class, count)) = result_shape(layout.element) else {
        return false;
    };
    if layout.element_stride != layout.element.stride
        || texture.class != class
        || texture.dimension != gust::TextureDimension::D2
    {
        return false;
    }
    match (texture.access, texture.format) {
        (TextureAccess::Sampled, None) => parameter.access == Access::ReadOnly,
        (access @ (TextureAccess::ReadWrite | TextureAccess::WriteOnly), Some(format)) => {
            parameter.access == Access::ReadWrite
                && format.sample_class() == texture.class
                && format.channels() == count
                && (access == TextureAccess::WriteOnly || format.read_write())
        }
        _ => false,
    }
}

/// Whether the descriptor of a sampler parameter is coherent: it has no resource contract.
pub(crate) fn sampler_parameter_is_valid(parameter: &ParameterDescriptor) -> bool {
    parameter.resource_layout.is_none() && parameter.access == Access::NotApplicable
}

impl HeadlessDevice {
    /// The `wgpu` sample type of a sampled texture parameter of `class` under this device's layout variant (see the
    /// module documentation): wgpu's own `sample_type` for a format of the class, on the device's enabled features.
    pub(crate) fn sampled_sample_type(
        &self,
        parameter: &ParameterDescriptor,
        class: SampleClass,
        filterable_layout: bool,
    ) -> Result<wgpu::TextureSampleType, Error> {
        let sample_type = class_format(class)
            .and_then(|format| format.sample_type(None, Some(self.device.features())))
            .ok_or_else(|| Error::InvalidResourceLayout {
                parameter: parameter.name.to_owned(),
                actual: parameter.resource_layout.map(Box::new),
            })?;
        // The filterable variant (see the module documentation of `texture.rs`) asks for a filterable float entry on a
        // device that did not enable `float32-filterable`; it is taken only when every bound float texture is filterable.
        Ok(match sample_type {
            wgpu::TextureSampleType::Float { .. } if filterable_layout => {
                wgpu::TextureSampleType::Float { filterable: true }
            }
            other => other,
        })
    }

    /// Whether a launch takes the filterable layout variant on a device that did not enable `float32-filterable`: a
    /// bound sampler filters (a linear filter or a linear mip filter), and every sampled float texture bound to the
    /// kernel is of a format wgpu filters without the feature (the 16-bit float formats; a kernel with no sampled float
    /// parameter has none to refuse). A launch of nearest samplers only keeps the device's own variant, and so does a
    /// bound 32-bit float texture, or a binding that does not pair with its parameter, where a linear sampler is
    /// [`Error::TextureFilter`]. A device with the feature always answers `false`: its own variant is already the
    /// filterable one.
    ///
    /// `bindings` are the resource bindings (buffers and textures, no samplers) in declaration order, as the call checks
    /// pair them.
    pub(crate) fn launch_takes_filterable_layout(
        &self,
        kernel: &gust::KernelDescriptor,
        bindings: &[BufferBinding<'_>],
        samplers: &[GpuSamplerBinding<'_>],
    ) -> bool {
        // Only a sampler that filters needs the variant: a launch of nearest samplers keeps the device's own layout
        // (and its cache entry), which binds them as it always did.
        let filters = samplers.iter().any(|sampler| {
            let options = sampler.options();
            options.filter != Filter::Nearest || options.mip_filter != Filter::Nearest
        });
        if self.float32_filterable() || !filters {
            return false;
        }
        let Ok(resources) = crate::validate_kernel(kernel) else {
            return false;
        };
        let features = self.device.features();
        let mut bound = bindings.iter();
        for parameter in resources
            .iter()
            .filter(|parameter| parameter.kind != gust::ParameterKind::Sampler)
        {
            let binding = bound.next();
            let sampled_float = texture_layout(parameter).is_some_and(|texture| {
                texture.access == TextureAccess::Sampled && texture.class == SampleClass::Float
            });
            if !sampled_float {
                continue;
            }
            let filterable = binding
                .and_then(|binding| binding.texture)
                .and_then(|texture| super::wgpu_format(texture.format))
                .and_then(|format| format.sample_type(None, Some(features)))
                .is_some_and(|sample_type| {
                    matches!(
                        sample_type,
                        wgpu::TextureSampleType::Float { filterable: true }
                    )
                });
            if !filterable {
                return false;
            }
        }
        true
    }

    /// The layout entry type of a texture or sampler parameter, under this device's layout variant, or under the
    /// filterable one (`filterable_layout`: every sampled float entry `filterable: true` and every sampler `Filtering`,
    /// see [`launch_takes_filterable_layout`](Self::launch_takes_filterable_layout)).
    pub(crate) fn texture_binding_type(
        &self,
        parameter: &ParameterDescriptor,
        filterable_layout: bool,
    ) -> Result<wgpu::BindingType, Error> {
        if parameter.kind == gust::ParameterKind::Sampler {
            return Ok(wgpu::BindingType::Sampler(
                if self.float32_filterable() || filterable_layout {
                    wgpu::SamplerBindingType::Filtering
                } else {
                    wgpu::SamplerBindingType::NonFiltering
                },
            ));
        }
        let texture = texture_layout(parameter).ok_or_else(|| Error::InvalidResourceLayout {
            parameter: parameter.name.to_owned(),
            actual: parameter.resource_layout.map(Box::new),
        })?;
        Ok(match (texture.access, texture.format) {
            (TextureAccess::Sampled, _) => wgpu::BindingType::Texture {
                sample_type: self.sampled_sample_type(
                    parameter,
                    texture.class,
                    filterable_layout,
                )?,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            (access, Some(format)) => {
                let mapped = mapped_format(parameter.name, format)?;
                // A format the device does not allow as storage (`R16Float`, `Rg16Float`, `R16Uint`: wgpu
                // guarantees it no storage use, and GUST reads only the guaranteed table) is refused here, before
                // the kernel is compiled, in the words of every other format mismatch.
                if !allowed_uses(mapped, self.device.features()).contains(TextureUse::STORAGE) {
                    return Err(Error::TextureFormat {
                        parameter: parameter.name.to_owned(),
                        expected: "a format this device allows as a storage texture".to_owned(),
                        actual: format,
                    });
                }
                wgpu::BindingType::StorageTexture {
                    // Write-only stays write-only: wgpu refuses `ReadWrite` outside the `r32` formats (D120).
                    access: if access == TextureAccess::ReadWrite {
                        wgpu::StorageTextureAccess::ReadWrite
                    } else {
                        wgpu::StorageTextureAccess::WriteOnly
                    },
                    format: mapped,
                    view_dimension: wgpu::TextureViewDimension::D2,
                }
            }
            (_, None) => {
                return Err(Error::InvalidResourceLayout {
                    parameter: parameter.name.to_owned(),
                    actual: parameter.resource_layout.map(Box::new),
                });
            }
        })
    }
}

/// The submit-time checks of one texture binding against its parameter, in this order: the texture is one level and one
/// layer ([`Error::TextureSubresource`]), the format (a storage parameter
/// needs its exact format, a sampled one a format of its sample class: [`Error::TextureFormat`]), the device, the
/// access the binding was made with, then the use the texture was created with ([`Error::TextureUse`]: a sampled
/// parameter needs `SAMPLED`, a storage one `STORAGE`).
pub(crate) fn validate_texture_binding(
    device_id: u64,
    parameter: &ParameterDescriptor,
    binding: &BufferBinding<'_>,
    texture: TextureBinding<'_>,
) -> Result<(), Error> {
    let layout =
        texture_layout(parameter).expect("validate_kernel keeps coherent texture parameters");
    // A texture with more than one mip level or layer binds one sub-resource at a time (m15.texsub): its default view is
    // a `D2Array` or a multi-level view, not the `D2` one-level view the layout entry asks wgpu for.
    if texture.levels > 1 || texture.layers > 1 {
        return Err(Error::TextureSubresource {
            operation: parameter.name.to_owned(),
            reason: format!(
                "the texture has {} mip levels and {} layers and binds one at a time: bind `level(k)`, `layer(i)` or `sub(level, layer)`",
                texture.levels, texture.layers
            ),
        });
    }
    match layout.format {
        Some(format) if texture.format != format => {
            return Err(Error::TextureFormat {
                parameter: parameter.name.to_owned(),
                expected: format!("a {format} texture"),
                actual: texture.format,
            });
        }
        None => {
            // A sampled parameter reads one texel type, as the typed call and the twin do: the class and the
            // channel count must both match (`Texture2D<float4>` on an `r32float` texture is refused, not read as
            // `(r, 0, 0, 1)`).
            let channels = parameter
                .resource_layout
                .and_then(|layout| result_shape(layout.element))
                .map(|(_, channels)| channels);
            if texture.format.sample_class() != layout.class
                || channels.is_some_and(|channels| texture.format.channels() != channels)
            {
                return Err(Error::TextureFormat {
                    parameter: parameter.name.to_owned(),
                    expected: format!(
                        "a texture with {} {} texel channel(s)",
                        channels.unwrap_or(1),
                        layout.class.name()
                    ),
                    actual: texture.format,
                });
            }
        }
        _ => {}
    }
    if binding.device_id != device_id {
        return Err(Error::ForeignPersistentBuffer);
    }
    if parameter.access != binding.access {
        return Err(Error::BindingAccess {
            parameter: parameter.name.to_owned(),
            expected: parameter.access,
            actual: binding.access,
        });
    }
    let required = if layout.access == TextureAccess::Sampled {
        TextureUse::SAMPLED
    } else {
        TextureUse::STORAGE
    };
    if !texture.uses.contains(required) {
        return Err(Error::TextureUse {
            parameter: parameter.name.to_owned(),
            required,
            actual: texture.uses,
        });
    }
    Ok(())
}

/// The submit-time checks of one sampler binding: its device, and its filter and mip filter against the device's layout
/// variant. A [`Filter::Linear`] sampler, or one with a linear mip filter, needs the filterable layout variant
/// (`float32_filterable`: the device has the feature, or the launch takes the second variant,
/// [`HeadlessDevice::launch_takes_filterable_layout`]); [`Error::TextureFilter`] without it. An all-[`Filter::Nearest`]
/// one binds under either variant.
pub(crate) fn validate_sampler_binding(
    device_id: u64,
    float32_filterable: bool,
    parameter: &ParameterDescriptor,
    sampler: &GpuSamplerBinding<'_>,
) -> Result<(), Error> {
    if sampler.device_id != device_id {
        return Err(Error::ForeignPersistentBuffer);
    }
    if sampler.options.filter != Filter::Nearest && !float32_filterable {
        return Err(Error::TextureFilter {
            parameter: parameter.name.to_owned(),
            filter: sampler.options.filter,
            feature: FLOAT32_FILTERABLE_NAME,
        });
    }
    // The non-filtering layout variant asks wgpu for a sampler that filters nowhere, and wgpu counts a linear mip filter
    // as filtering: it would refuse at `create_bind_group` ("Sampler binding expects filtering = false, but given a
    // sampler with filtering = true", V1b). GUST refuses first, in its own words.
    if sampler.options.mip_filter != Filter::Nearest && !float32_filterable {
        return Err(Error::TextureFilter {
            parameter: parameter.name.to_owned(),
            filter: sampler.options.mip_filter,
            feature: FLOAT32_FILTERABLE_NAME,
        });
    }
    Ok(())
}

/// The dimension check of a launch: every bound texture against `max_texture_dimension_2d` of the limits in force.
/// A texture is created within the device's own limit, so this fires only under lowered limits
/// ([`HeadlessDevice::with_limits`]).
pub(crate) fn check_texture_dimensions(
    limits: &wgpu::Limits,
    kernel: &gust::KernelDescriptor,
    bindings: &[BufferBinding<'_>],
) -> Result<(), Error> {
    let maximum = u64::from(limits.max_texture_dimension_2d);
    for texture in bindings.iter().filter_map(|binding| binding.texture) {
        for side in [texture.width, texture.height] {
            if u64::from(side) > maximum {
                return Err(Error::DeviceLimit {
                    kernel: kernel.qualified_name().to_string(),
                    limit: "max_texture_dimension_2d",
                    requested: u64::from(side),
                    maximum,
                });
            }
        }
    }
    Ok(())
}
