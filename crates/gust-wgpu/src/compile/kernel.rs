use crate::cache::{CachedKernel, KernelCacheKey, KernelContentKey, Pipeline};
#[cfg(not(feature = "slang-runtime"))]
use crate::no_artifact;
use crate::{Error, HeadlessDevice, PrecompileOutcome, ShaderSource, render, select_shader_source};
use gust::{Access, KernelDescriptor, ParameterDescriptor, ParameterKind, Shape};
use std::sync::Arc;

impl HeadlessDevice {
    /// The cached kernel of `kernel` under the device's own layout variant (buffer-only one-shots and precompilation).
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn cached_kernel(
        &self,
        kernel: &KernelDescriptor,
        resources: &[&ParameterDescriptor],
    ) -> Result<Arc<CachedKernel>, Error> {
        self.cached_kernel_outcome(kernel, resources)
            .map(|(cached, _)| cached)
    }

    /// The cached kernel of `kernel` for one launch: the device's own layout variant, or, when `filterable_layout` (the
    /// launch binds only filterable float textures on a device without `float32-filterable`:
    /// [`HeadlessDevice::launch_takes_filterable_layout`]), the second variant. The second variant is built on first
    /// need, kept in the base entry and counted once as a cache miss; every later launch, with either variant, reuses
    /// both.
    pub(crate) fn cached_kernel_for_launch(
        &self,
        kernel: &KernelDescriptor,
        resources: &[&ParameterDescriptor],
        filterable_layout: bool,
    ) -> Result<Arc<CachedKernel>, Error> {
        let (base, _) = self.cached_kernel_outcome(kernel, resources)?;
        if !filterable_layout || self.float32_filterable() {
            return Ok(base);
        }
        self.filterable_variant_of(&base, kernel, resources)
    }

    /// The filterable layout variant of `base`, built on first need from the base's shader module (a new bind group
    /// layout, pipeline layout and pipeline only: no second compiler run and no second route event) and kept in `base`.
    /// The build is one cache miss; a build that lost a race is dropped and not counted. `precompile` calls it for a
    /// kernel with a sampler parameter on a device without `float32-filterable`.
    pub(crate) fn filterable_variant_of(
        &self,
        base: &Arc<CachedKernel>,
        kernel: &KernelDescriptor,
        resources: &[&ParameterDescriptor],
    ) -> Result<Arc<CachedKernel>, Error> {
        if let Some(variant) = base.lock_filterable_variant().clone() {
            return Ok(variant);
        }
        let built = Arc::new(self.compile_kernel(kernel, resources, true, Some(&base.shader))?);
        let (variant, made) = {
            let mut slot = base.lock_filterable_variant();
            match slot.clone() {
                // A build that lost a race to another thread is dropped, as a lost compile race is.
                Some(variant) => (variant, false),
                None => {
                    *slot = Some(Arc::clone(&built));
                    (built, true)
                }
            }
        };
        if made {
            self.lock_pipeline_cache().misses += 1;
        }
        Ok(variant)
    }

    /// [`Self::cached_kernel`], and which branch it took: what the cache counted for this lookup. The address of the
    /// descriptor's data is looked up first and hashes nothing; an address not seen before is looked up by content
    /// once, and aliased to the entry it finds. A compile that lost a race to another thread is a hit, as the counters
    /// say.
    pub(crate) fn cached_kernel_outcome(
        &self,
        kernel: &KernelDescriptor,
        resources: &[&ParameterDescriptor],
    ) -> Result<(Arc<CachedKernel>, PrecompileOutcome), Error> {
        let key = KernelCacheKey::new(kernel);
        {
            let mut cache = self.lock_pipeline_cache();
            if let Some(cached) = cache.kernels.get(&key).cloned() {
                cache.hits += 1;
                return Ok((cached, PrecompileOutcome::Hit));
            }
        }

        let content = KernelContentKey::new(kernel);
        {
            let mut cache = self.lock_pipeline_cache();
            if let Some(cached) = cache.contents.get(&content).cloned() {
                cache.hits += 1;
                cache.kernels.insert(key, Arc::clone(&cached));
                return Ok((cached, PrecompileOutcome::Hit));
            }
        }

        let compiled = Arc::new(self.compile_kernel(kernel, resources, false, None)?);
        let mut cache = self.lock_pipeline_cache();
        if let Some(cached) = cache.contents.get(&content).cloned() {
            cache.hits += 1;
            cache.kernels.insert(key, Arc::clone(&cached));
            return Ok((cached, PrecompileOutcome::Hit));
        }
        cache.misses += 1;
        cache.contents.insert(content, Arc::clone(&compiled));
        cache.kernels.insert(key, Arc::clone(&compiled));
        Ok((compiled, PrecompileOutcome::Compiled))
    }

    /// Compile and reflect `kernel` through the native helper, then cross-check it against the descriptor.
    #[cfg(feature = "slang-runtime")]
    fn compile_at_run_time(
        kernel: &KernelDescriptor,
    ) -> Result<gust::reflect::CompiledReflection, Error> {
        let compiled = gust::reflect::compile_reflected(kernel, gust::slang::Target::Wgsl)
            .map_err(Error::Reflection)?;
        let _ = compiled
            .reflection
            .cross_check_kernel(kernel)
            .map_err(Error::Reflection)?;
        Ok(compiled)
    }

    /// Without `slang-runtime` this crate holds no run-time Slang bridge: the only kernels it can run are the ones whose
    /// precompiled artifact it verifies. `select_shader_source` never sends a kernel here in this build (it
    /// answers `NoArtifact` first); the same error is returned in case a caller does.
    #[cfg(not(feature = "slang-runtime"))]
    fn compile_at_run_time(
        kernel: &KernelDescriptor,
    ) -> Result<gust::reflect::CompiledReflection, Error> {
        Err(no_artifact(kernel))
    }

    /// Build a kernel: its shader module (from the artifact or the run-time compiler, or `shared_shader` when given: the
    /// filterable layout variant reuses the base's module, which does not depend on the layout variant), then the
    /// layouts and the pipeline.
    fn compile_kernel(
        &self,
        kernel: &KernelDescriptor,
        resources: &[&ParameterDescriptor],
        filterable_layout: bool,
        shared_shader: Option<&wgpu::ShaderModule>,
    ) -> Result<CachedKernel, Error> {
        let pixel = match kernel.shape {
            Shape::Grid => false,
            Shape::Pixel => {
                // Without fragment-stage storage writes there is no pipeline to build (D120).
                render::require_fragment_storage(kernel, self.fragment_storage)?;
                true
            }
            // `Shape` is `#[non_exhaustive]`: a shape this backend does not know has no pipeline either.
            _ => return Err(render::unknown_shape(kernel)),
        };
        // A texture the device cannot bind as the parameter says (a storage format it does not allow) is refused here,
        // before the Slang compiler runs; the layout entries below ask the same question and cannot disagree.
        for parameter in resources
            .iter()
            .filter(|parameter| parameter.kind == ParameterKind::Texture)
        {
            self.texture_binding_type(parameter, filterable_layout)?;
        }
        let source = if shared_shader.is_some() {
            None
        } else {
            let mut from_artifact = false;
            let compiled = match select_shader_source(kernel, cfg!(feature = "slang-runtime"))? {
                // A verification failure is the answer: there is no fallback to the run-time compiler.
                ShaderSource::Precompiled(artifact) => {
                    from_artifact = true;
                    gust::artifact::verify_artifact(kernel, artifact)
                        .map_err(Error::Reflection)?
                        .compiled
                }
                ShaderSource::RunTime => Self::compile_at_run_time(kernel)?,
            };
            Some((compiled, from_artifact))
        };
        let label = kernel.qualified_name().to_string();
        // A texture or sampler entry follows the device's layout variant (`texture.rs`); a buffer entry is as ever.
        let layout_entries = resources
            .iter()
            .map(|parameter| {
                let ty = match parameter.kind {
                    ParameterKind::Texture | ParameterKind::Sampler => {
                        self.texture_binding_type(parameter, filterable_layout)?
                    }
                    _ => wgpu::BindingType::Buffer {
                        ty: if parameter.kind == ParameterKind::Uniform {
                            wgpu::BufferBindingType::Uniform
                        } else {
                            wgpu::BufferBindingType::Storage {
                                read_only: parameter.access == Access::ReadOnly,
                            }
                        },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                };
                Ok(wgpu::BindGroupLayoutEntry {
                    binding: parameter
                        .binding
                        .expect("validated resource binding")
                        .binding,
                    visibility: if pixel {
                        wgpu::ShaderStages::FRAGMENT
                    } else {
                        wgpu::ShaderStages::COMPUTE
                    },
                    ty,
                    count: None,
                })
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let bind_group_layout =
            self.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some(&format!("{label} bind group layout")),
                    entries: &layout_entries,
                });
        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(&format!("{label} pipeline layout")),
                bind_group_layouts: &[Some(&bind_group_layout)],
                immediate_size: 0,
            });
        let shader = match (shared_shader, source) {
            (Some(shader), _) => shader.clone(),
            (None, Some((compiled, from_artifact))) => {
                let wgsl = std::str::from_utf8(&compiled.artifact)
                    .expect("WGSL validated by the native compiler bridge");
                self.shader_module(kernel, &label, wgsl, &layout_entries, pixel, from_artifact)
            }
            (None, None) => unreachable!("a kernel without a shared module has its own source"),
        };
        // The disk cache serves only grid pipelines built from a verified precompiled artifact (D414); the artifact was
        // verified above, or by the base kernel whose module a filterable variant shares.
        let disk_identity = crate::cache::preferred_artifact(kernel)
            .filter(|_| !pixel)
            .map(|artifact| {
                (
                    artifact.key.to_owned(),
                    kernel.entry_point.to_owned(),
                    filterable_layout,
                )
            });
        let disk_cache = disk_identity
            .as_ref()
            .and_then(|_| self.lock_disk_cache().cache.clone());
        let pipeline = if pixel {
            let vertex = self.fullscreen_module();
            Pipeline::Render(render::build_pipeline(
                &self.device,
                &label,
                &pipeline_layout,
                &vertex,
                &shader,
                kernel.entry_point,
            ))
        } else {
            Pipeline::Compute(self.device.create_compute_pipeline(
                &wgpu::ComputePipelineDescriptor {
                    label: Some(&format!("{label} pipeline")),
                    layout: Some(&pipeline_layout),
                    module: &shader,
                    entry_point: Some(kernel.entry_point),
                    compilation_options: Default::default(),
                    cache: disk_cache.as_ref(),
                },
            ))
        };
        if let (Some(identity), Some(_)) = (disk_identity, &disk_cache) {
            self.lock_disk_cache().note_built(identity);
        }
        Ok(CachedKernel {
            shader,
            bind_group_layout,
            _pipeline_layout: pipeline_layout,
            pipeline,
            filterable_variant: Default::default(),
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::cache::KernelCacheKey;
    use crate::{BufferBinding, GpuBufferAccess, HeadlessDevice};
    use gust::{
        Access, GpuPod, KernelDescriptor, ParameterDescriptor, ParameterKind, ResourceBinding,
        ResourceLayout,
    };

    const PARAMETERS: &[ParameterDescriptor] = &[ParameterDescriptor {
        name: "out",
        rust_type: "StorageMut<f32>",
        kind: ParameterKind::Storage,
        access: Access::ReadWrite,
        resource_layout: Some(ResourceLayout::storage_v1(<f32 as GpuPod>::LAYOUT)),
        binding: Some(ResourceBinding {
            group: 0,
            binding: 0,
        }),
    }];

    const DESCRIPTOR: KernelDescriptor = KernelDescriptor::new(
        "test",
        "kernel",
        "gpu_test_kernel",
        [64, 1, 1],
        PARAMETERS,
        r#"
            [[vk::binding(0, 0)]] RWStructuredBuffer<float> out;
            [shader("compute")]
            [numthreads(64, 1, 1)]
            void gpu_test_kernel(uint3 id : SV_DispatchThreadID) { if (id.x < 1) out[id.x] = 0.0; }
        "#,
    );

    #[test]
    fn pipeline_cache_identity_includes_entrypoint() {
        let other = DESCRIPTOR.with_entry_point("gpu_other_entry");
        assert_ne!(
            KernelCacheKey::new(&DESCRIPTOR),
            KernelCacheKey::new(&other)
        );
        assert_eq!(
            KernelCacheKey::new(&DESCRIPTOR),
            KernelCacheKey::new(&DESCRIPTOR)
        );
    }

    #[test]
    fn pipeline_cache_identity_ignores_the_diagnostic_source_origin() {
        // The line table is diagnostic metadata only (DX19): two descriptors that
        // differ only in `source` must share one cached pipeline.
        const LINES: &[gust::LineSpan] = &[gust::LineSpan {
            slang_start: 3,
            slang_end: 3,
            rust_line: 9,
        }];
        let located = DESCRIPTOR.with_source(gust::SourceOrigin {
            file: "crates/demo/src/lib.rs",
            lines: LINES,
        });
        assert_ne!(located.source, DESCRIPTOR.source);
        assert_eq!(
            KernelCacheKey::new(&DESCRIPTOR),
            KernelCacheKey::new(&located)
        );
    }

    #[test]
    fn shared_source_entrypoints_execute_distinct_pipelines() {
        const SOURCE: &str = r#"
            [[vk::binding(0, 0)]] RWStructuredBuffer<float> out;
            [shader("compute")] [numthreads(64, 1, 1)]
            void first(uint3 id : SV_DispatchThreadID) { if (id.x == 0) out[0] = 11.0; }
            [shader("compute")] [numthreads(64, 1, 1)]
            void second(uint3 id : SV_DispatchThreadID) { if (id.x == 0) out[0] = 22.0; }
        "#;
        let device = HeadlessDevice::new().expect("Vulkan adapter required");
        let buffer =
            device.create_typed_buffer("entrypoint identity", &[0.0], GpuBufferAccess::ReadWrite);
        for (entry, expected) in [
            ("first", 11.0),
            ("second", 22.0),
            ("first", 11.0),
            ("second", 22.0),
        ] {
            let descriptor = DESCRIPTOR.with_entry_point(entry).with_slang_source(SOURCE);
            device
                .dispatch_buffers(&descriptor, 1, &[BufferBinding::read_write(&buffer)])
                .unwrap();
            assert_eq!(device.read_typed_buffer(&buffer).unwrap(), [expected]);
        }
        let stats = device.pipeline_cache_stats();
        assert_eq!((stats.entries, stats.misses, stats.hits), (2, 2, 2));
    }
}
