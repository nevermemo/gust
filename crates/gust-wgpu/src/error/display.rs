//! The text of every [`Error`]: its `Display` impl, with the message of each variant.

use std::fmt;

use super::{Error, INDIRECT_ARGUMENTS};

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoAdapter(error) => {
                write!(formatter, "no Vulkan compute adapter is available: {error}")
            }
            Self::RequestDevice(error) => {
                write!(formatter, "could not open the GPU device: {error}")
            }
            Self::MissingSlangSource(kernel) => {
                write!(formatter, "kernel `{kernel}` has no generated Slang source")
            }
            Self::Reflection(error) => {
                write!(formatter, "could not validate kernel reflection: {error}")
            }
            Self::NoArtifact { kernel, profile } => write!(
                formatter,
                "kernel `{kernel}` has no precompiled WGSL artifact, and this build of gust-compute-wgpu (profile `{profile}`) was built without the `slang-runtime` feature, so it cannot compile the kernel at run time; run `cargo gust build` in the crate that defines the kernel and rebuild, or enable the `slang-runtime` feature in a dev build",
            ),
            Self::ShapeUnsupported {
                kernel,
                shape,
                reason,
            } => write!(
                formatter,
                "kernel `{kernel}` has the shape {shape:?}, which cannot be used here: {reason}"
            ),
            Self::ShapeIndependentOutput { kernel, parameter } => write!(
                formatter,
                "output `{parameter}` of the pixel kernel `{kernel}` was bound with an independent length; a pixel output holds exactly the call's element count (drop `Independent`)"
            ),
            Self::UnsupportedWorkgroupSize(size) => {
                write!(
                    formatter,
                    "workgroup size {size:?} has a zero axis; every axis must be at least 1"
                )
            }
            Self::UnsupportedParameter { name, kind } => {
                write!(
                    formatter,
                    "parameter `{name}` has unsupported resource kind {kind:?}"
                )
            }
            Self::InvalidResourceLayout { parameter, actual } => write!(
                formatter,
                "parameter `{parameter}` requires a valid resource layout for its kind (StorageV1 or StorageV2 for a storage buffer, Std140V1 for a uniform), got {actual:?}"
            ),
            Self::BindingKind {
                parameter,
                expected,
                actual,
            } => write!(
                formatter,
                "parameter `{parameter}` expects a {expected:?} binding, got a {actual:?} one",
            ),
            Self::InvalidUniformType { type_name, reason } => {
                write!(formatter, "`{type_name}` cannot be a uniform: {reason}",)
            }
            Self::UnsupportedResourceLayout {
                parameter,
                expected,
                actual,
            } => write!(
                formatter,
                "parameter `{parameter}` has resource layout {actual:?}, but the f32 backend requires {expected:?}",
            ),
            Self::UnsupportedBindGroup(group) => {
                write!(
                    formatter,
                    "only bind group 0 is supported, got group {group}"
                )
            }
            Self::BindingCount { expected, actual } => {
                write!(
                    formatter,
                    "kernel expects {expected} resource bindings, got {actual}"
                )
            }
            Self::BindingAccess {
                parameter,
                expected,
                actual,
            } => write!(
                formatter,
                "parameter `{parameter}` expects {expected:?} access, got {actual:?}",
            ),
            Self::BufferLength {
                parameter,
                expected,
                actual,
            } => write!(
                formatter,
                "parameter `{parameter}` expects {expected} elements, got {actual}",
            ),
            Self::ForeignPersistentBuffer => {
                write!(
                    formatter,
                    "persistent buffer belongs to a different GPU device"
                )
            }
            Self::AliasedBinding {
                kernel,
                first,
                second,
            } if second == INDIRECT_ARGUMENTS => write!(
                formatter,
                "the dispatch-arguments buffer of kernel `{kernel}` is also bound read-write by parameter `{first}`, which wgpu does not allow while the GPU reads it as indirect arguments (bind `{first}` read-only, or use a separate arguments buffer)",
            ),
            Self::AliasedBinding {
                kernel,
                first,
                second,
            } => write!(
                formatter,
                "parameters `{first}` and `{second}` of kernel `{kernel}` are the same buffer and at least one of them is written; a buffer may be bound twice only read-only (bind it once, or use separate buffers)",
            ),
            Self::PersistentBufferAccess {
                parameter,
                buffer,
                binding,
            } => write!(
                formatter,
                "parameter `{parameter}` was bound as {binding:?}, which the {buffer:?} persistent buffer does not allow",
            ),
            Self::PersistentBufferLength { expected, actual } => write!(
                formatter,
                "persistent buffer expects {expected} elements, got {actual}",
            ),
            Self::PersistentBufferNotReadable => write!(
                formatter,
                "readback requires a persistent buffer created with read-write access",
            ),
            Self::IndependentLengthEmpty { parameter } => write!(
                formatter,
                "parameter `{parameter}` was bound with an independent length but the buffer is empty; the GPU would observe a one-element placeholder",
            ),
            Self::BufferViewSize {
                buffer_bytes,
                element,
                stride,
                rule: crate::BufferViewRule::Tail { tail },
            } => write!(
                formatter,
                "a buffer of {buffer_bytes} bytes is not a whole number of `{element}` elements ({stride} bytes each): {tail} bytes would be left over, and a view does not round down",
            ),
            Self::BufferViewSize {
                element,
                stride,
                rule: crate::BufferViewRule::Stride { rust_size },
                ..
            } => write!(
                formatter,
                "`{element}` has a layout stride of {stride} bytes but a Rust size of {rust_size}: a view needs the same bytes in Rust and on the GPU",
            ),
            Self::GraphDependencyOrder { node, dependency } => write!(
                formatter,
                "graph node {node} depends on node {dependency}, which is not an earlier node of the same graph",
            ),
            Self::GraphMissingDependency { node, producer } => write!(
                formatter,
                "graph node {node} touches a buffer last written or read by node {producer} without declaring a dependency on it",
            ),
            Self::GraphUnknownReadback(node) => write!(
                formatter,
                "graph node {node} is not a readback node of this execution",
            ),
            Self::GraphReadbackType { expected, actual } => write!(
                formatter,
                "graph readback holds `{expected}` elements, but `{actual}` was requested",
            ),
            Self::IndirectArgsLayout(name) => write!(
                formatter,
                "indirect dispatch arguments must come from `create_indirect_buffer` with a non-empty struct of exactly three `u32` fields (x, y, z workgroups); got `{name}` (`encode_dispatch_indirect`, native only, also takes a `u32` vector created with `RenderUse::INDIRECT`)",
            ),
            Self::IndirectArgsRange { offset, available } => write!(
                formatter,
                "the three `u32` words of indirect dispatch arguments at byte offset {offset} must start on a multiple of 4 and lie inside the buffer's {available} bytes",
            ),
            Self::IndirectBindingLength { parameter } => write!(
                formatter,
                "parameter `{parameter}` of an indirect dispatch must be bound with `independent_length()`; the element count is decided on the GPU",
            ),
            Self::PoolTruncateGrows { len, requested } => write!(
                formatter,
                "pool truncate to {requested} exceeds the logical length {len}; use push or reserve to grow",
            ),
            Self::DeviceLimit {
                kernel,
                limit,
                requested,
                maximum,
            } => {
                // A buffer allocation reports its label in `kernel` (the pre-check of the fallible buffer functions).
                let what = if *limit == "max_buffer_size" {
                    "buffer"
                } else {
                    "kernel"
                };
                write!(
                    formatter,
                    "{what} `{kernel}` needs {requested} for `{limit}`, the limit is {maximum}"
                )?;
                // The remedy of a debug read-back over the limit (m15.dbgbig).
                if *limit == "max_buffer_size" && kernel.starts_with("GUST debug readback of ") {
                    write!(
                        formatter,
                        "; the debug reports of one submission are read through one buffer, so split the batch or \
                         graph into submissions with fewer debug dispatches (for a `gpu_batch!`, put its debug stages \
                         into several batches)"
                    )?;
                // The remedy of a workgroup count over the limit: x names no axis, y and z end in `(y)` and `(z)`.
                } else if *limit == "max_compute_workgroups_per_dimension" {
                    write!(
                        formatter,
                        "; split the work into several dispatches, or spread it over y and z with a \
                         multi-dimensional extent"
                    )?;
                } else if limit.starts_with("max_compute_workgroups_per_dimension (") {
                    write!(
                        formatter,
                        "; split the work into several dispatches, or use fewer invocations along that axis"
                    )?;
                } else if *limit == "max_storage_buffers_per_shader_stage"
                    && kernel.starts_with("device open (")
                {
                    // Met when the device is opened: the adapter cannot give what `with_storage_buffers` asked for.
                    write!(
                        formatter,
                        "; this adapter offers at most {maximum}, so ask `DeviceOptions::with_storage_buffers` for no more"
                    )?;
                } else if *limit == "max_storage_buffers_per_shader_stage" {
                    write!(
                        formatter,
                        "; bind fewer storage buffers by keeping the columns as rows of one struct \
                         (`#[derive(GpuStruct)]`), or open the device with more through \
                         `DeviceOptions::with_storage_buffers` (where the adapter offers it)"
                    )?;
                }
                Ok(())
            }
            Self::LimitRaised {
                limit,
                requested,
                device,
            } => write!(
                formatter,
                "`with_limits` may only lower limits: `{limit}` is {requested}, which is better than the {device} the device was opened with",
            ),
            Self::Poll(error) => write!(formatter, "GPU synchronization failed: {error}"),
            Self::DeviceLost { reason, message } if message.is_empty() => {
                write!(formatter, "the GPU device was lost ({reason:?})")
            }
            Self::DeviceLost { reason, message } => {
                write!(formatter, "the GPU device was lost ({reason:?}): {message}")
            }
            Self::Map(error) => write!(formatter, "GPU readback failed: {error}"),
            Self::PipelineCacheSave { path, reason } => write!(
                formatter,
                "could not save the pipeline cache to `{}`: {reason}",
                path.display()
            ),
            Self::WouldBlock(what) => write!(
                formatter,
                "`{what}` would block, which the browser cannot do; any work submitted will run: await a \
                 readback (`read_typed_buffer_async`) to synchronise, or read the job's `status`",
            ),
            Self::OutOfMemory { label, bytes } => write!(
                formatter,
                "the adapter is out of memory allocating `{label}` ({bytes} bytes)",
            ),
            Self::MixedDevices { first, second } => write!(
                formatter,
                "resident buffers of devices {first} and {second} cannot be used together; every resident argument of one operation must share one device",
            ),
            Self::Extent { extent, reason } => {
                write!(
                    formatter,
                    "dispatch extent {extent:?} is unusable: {reason}"
                )
            }
            Self::DefaultDeviceOpened => write!(
                formatter,
                "the default device already exists; call `set_default_options` or `set_default_device` before the first `default_device()`",
            ),
            Self::TextureUse {
                parameter,
                required,
                actual,
            } => write!(
                formatter,
                "`{parameter}` needs the texture use {required:?}, and the texture offers {actual:?}",
            ),
            Self::TextureFormat {
                parameter,
                expected,
                actual,
            } => write!(
                formatter,
                "`{parameter}` needs {expected}, got a {actual} texture",
            ),
            Self::TextureFilter {
                parameter,
                filter,
                feature,
            } => write!(
                formatter,
                "`{parameter}` filters with {filter:?}, which a launch that binds a 32-bit float texture (to this or another parameter) needs the `{feature}` device feature for; open the device with `FeaturesPolicy::Adapter` on an adapter that offers it, bind a Nearest sampler, or bind only 16-bit float textures (they filter without it)",
            ),
            Self::TextureSize {
                width,
                height,
                reason,
            } => write!(formatter, "texture of {width}x{height} texels: {reason}"),
            Self::TextureSubresource { operation, reason } => {
                write!(formatter, "texture sub-resource, `{operation}`: {reason}")
            }
            Self::TextureAdoption { check, reason } => write!(
                formatter,
                "`adopt_texture_2d` refused the texture (check `{check}`): {reason}",
            ),
            Self::TextureCopyUsage { operation, missing } => write!(
                formatter,
                "`{operation}` needs the texture to have the `{missing}` usage, and the adopted texture was created without it",
            ),
            Self::SamplerOptions { filter, address } => write!(
                formatter,
                "this backend maps no sampler with filter {filter:?} and address mode {address:?}",
            ),
            Self::MissingCapability {
                capability,
                adapter,
                kernel: None,
            } => write!(
                formatter,
                "the adapter `{adapter}` does not offer the `{}` capability that the device options request",
                capability.name(),
            ),
            Self::MissingCapability {
                capability,
                adapter,
                kernel: Some(kernel),
            } => write!(
                formatter,
                "kernel `{kernel}` requires the `{}` capability, which this device (adapter `{adapter}`) was not opened or adopted with; pass the capability to `DeviceOptions::with_capabilities` or to `adopt`",
                capability.name(),
            ),
            Self::KernelTarget { kernel, target } => write!(
                formatter,
                "kernel `{kernel}` is built for the `{}` target and cannot run on a GPU device; run it on a `CpuDevice`, or route its tag to `gpu`",
                target.name(),
            ),
            Self::SubgroupSize {
                kernel,
                invocations,
                subgroup_max,
            } => write!(
                formatter,
                "kernel `{kernel}` runs {invocations} invocations per workgroup, which is not a multiple of {subgroup_max}, the largest subgroup size wgpu reports for this adapter; a subgroup kernel needs full subgroups",
            ),
            Self::MissingFeatures {
                adapter,
                features,
                needed_by,
            } => write!(
                formatter,
                "the device on `{adapter}` lacks {}, needed by {needed_by}; {}",
                features
                    .iter_names()
                    .map(|(name, _)| name)
                    .collect::<Vec<_>>()
                    .join(", "),
                if cfg!(target_arch = "wasm32") {
                    "a browser device cannot be asked for these features: adopt with an empty capability set"
                } else {
                    "request the features of `DeviceOptions::device_request` when opening it"
                },
            ),
            Self::AdapterMismatch {
                adapter,
                device_adapter,
            } => write!(
                formatter,
                "the adapter given to `adopt` (`{adapter}`) is not the one the device was opened on (`{device_adapter}`)",
            ),
            Self::DefaultDeviceCapability {
                capability,
                adapter,
            } => write!(
                formatter,
                "the device given to `set_default_device` (adapter `{adapter}`) was not opened or adopted with the `{}` capability this build was compiled for; pass `gust::capability::enabled()`",
                capability.name(),
            ),
            Self::DebugPath { kernel } => write!(
                formatter,
                "kernel `{kernel}` was built with GUST_DEBUG=1 and has a hidden debug buffer that this launch path does not bind; run it through `submit_batch`, `dispatch_batch`, `dispatch_batch_timed`, `encode_batch`, `encode_dispatch_indirect`, `submit_batch_read`, `encode_batch_read`, a staged graph (`execute_graph`, `execute_graph_timed`), a prepared batch (`prepare_batch` with `encode_prepared` or `submit_prepared`), a `PairedBatch` or a stage of a `gpu_batch!` frame (`prepare_list`), or, for a kernel with no `gpu_assert!` or `gpu_log!`, build it with `#[kernel(debug = \"off\")]` (the automatic index and divisor checks of `GUST_DEBUG=1` then leave it a plain kernel); a generated kernel takes `debug = \"off\";` in front of the `par_for!` loop or `#[gpu_fn(debug = \"off\")]`",
            ),
            Self::DebugBatch { dispatches } => write!(
                formatter,
                "a batch of {dispatches} dispatches includes a kernel built with GUST_DEBUG=1, which an older GUST refused",
            ),
            Self::DebugUnsupported => write!(
                formatter,
                "a kernel built with GUST_DEBUG=1 cannot run in a wasm32 build: its debug buffer is read back with a blocking wait; leave a generated kernel out of the checks with `debug = \"off\";` in front of a `par_for!` loop or `#[gpu_fn(debug = \"off\")]`, a written one with no `gpu_assert!` or `gpu_log!` with `#[kernel(debug = \"off\")]`, or build without GUST_DEBUG",
            ),
            Self::DebugReadback(reason) => write!(
                formatter,
                "the debug buffer of a GUST_DEBUG=1 dispatch could not be read: {reason}",
            ),
        }
    }
}
