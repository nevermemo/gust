//! Adopting a texture the caller created (slice m15.texshare, M15 item 2, row R4b; Gpu tier, RTX 5090).
//!
//! The texture is made with the wgpu device of the `HeadlessDevice` (the "caller" here is the test), adopted with
//! `HeadlessDevice::adopt_texture_2d`, and used by kernels. This file runs in the plain Gpu suite: no compile-time
//! switch, every test opens its own device.
//!
//! Every comparison is exact (bit for bit) against a host loop over the same inputs (small integers, exact in `f32`).
//! What is pinned:
//!
//! - A kernel writes an adopted texture and the caller reads it with a copy of its own, in one encoder; and the reverse:
//!   the caller writes it with `queue.write_texture` and a kernel reads it.
//! - An adopted texture is used by the caller's own render pass in the same frame as two kernels, one encoder, one
//!   caller submission (`gust_submissions()` unchanged).
//! - Each refusal of the adoption names its check; the refusals come before any submission.
//! - A texture without `COPY_SRC` adopts, runs in a kernel, and its readback is `Error::TextureCopyUsage` (likewise
//!   `COPY_DST` and `write_texture`; the same for `write_subtexture` and `read_subtexture` of its `level(0)`).
//! - Dropping an adopted texture leaves the texture pool and the caller's texture alone.
//! - A texture of another device on the same adapter: what actually happens (see the test).

mod common;

use common::{device, drive};

use gust::{
    Access, Extent, LengthRule, Resource, TextureUse,
    texture::{R32Float, Rgba16Float, Rgba32Float},
};
use gust_wgpu::{
    BufferBinding, BufferDispatch, Error, GpuBuffer, GpuBufferAccess, HeadlessDevice, wgpu,
};

const W: u32 = 19;
const H: u32 = 7;

#[gust::gpu_module]
mod adopt {
    /// `field = x + 10 y`: a plain store into a read-write storage texture.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn base_f1(id: SV_DispatchThreadID, mut field: StorageTexture2D<R32Float>) {
        if id.x < field.width() && id.y < field.height() {
            field.store(id.x, id.y, id.x as f32 + 10.0f32 * id.y as f32);
        }
    }

    /// The sampled `load` of an `R32Float` texture into a buffer, row-major.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn read_f1(id: SV_DispatchThreadID, src: Texture2D<f32>, mut out: RWStructuredBuffer<f32>) {
        if id.x < src.width() && id.y < src.height() {
            out[id.y * src.width() + id.x] = src.load(id.x, id.y);
        }
    }
}

/// `x + 10 y` for every texel, row-major, as `f32` bits.
fn base_bits() -> Vec<u32> {
    (0..H)
        .flat_map(|y| (0..W).map(move |x| (x as f32 + 10.0 * y as f32).to_bits()))
        .collect()
}

/// A texture made by the caller: its own descriptor, on the wgpu device behind `device`.
fn caller_texture(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    described(
        device,
        W,
        H,
        1,
        1,
        1,
        wgpu::TextureDimension::D2,
        format,
        usage,
    )
}

#[allow(clippy::too_many_arguments)]
fn described(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    layers: u32,
    mips: u32,
    samples: u32,
    dimension: wgpu::TextureDimension,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("caller texture"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: layers,
        },
        mip_level_count: mips,
        sample_count: samples,
        dimension,
        format,
        usage,
        view_formats: &[],
    })
}

fn new_encoder(device: &HeadlessDevice) -> wgpu::CommandEncoder {
    device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default())
}

fn grid() -> Extent {
    Extent::new(W, H, 1)
}

fn out_buffer(device: &HeadlessDevice) -> GpuBuffer<f32> {
    device.create_typed_buffer(
        "out",
        &vec![-1.0f32; (W * H) as usize],
        GpuBufferAccess::ReadWrite,
    )
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// A mappable buffer the caller copies a texture into, with the 256-byte rows of a texture-to-buffer copy.
struct Staging {
    buffer: wgpu::Buffer,
}

impl Staging {
    const ROW: u32 = 256;

    fn new(device: &HeadlessDevice) -> Self {
        let buffer = device.wgpu_device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("caller staging"),
            size: u64::from(Self::ROW) * u64::from(H),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Self { buffer }
    }

    /// The caller's own copy out of `texture` (it needs `COPY_SRC`), recorded in `encoder`.
    fn record(&self, encoder: &mut wgpu::CommandEncoder, texture: &wgpu::Texture) {
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(Self::ROW),
                    rows_per_image: Some(H),
                },
            },
            wgpu::Extent3d {
                width: W,
                height: H,
                depth_or_array_layers: 1,
            },
        );
    }

    /// The texels of the copy, as 32-bit words, row-major, after the submission that holds it has run.
    fn read(&self, device: &HeadlessDevice) -> Vec<u32> {
        let (sender, receiver) = std::sync::mpsc::channel();
        self.buffer
            .map_async(wgpu::MapMode::Read, .., move |result| {
                sender.send(result).expect("the receiver is alive");
            });
        device
            .wgpu_device()
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        receiver.recv().expect("mapped").expect("map ok");
        let view = self.buffer.get_mapped_range(..).expect("mapped range");
        let mut words = Vec::new();
        for row in 0..H as usize {
            let start = row * Self::ROW as usize;
            for x in 0..W as usize {
                let at = start + x * 4;
                words.push(u32::from_le_bytes(view[at..at + 4].try_into().unwrap()));
            }
        }
        drop(view);
        self.buffer.unmap();
        words
    }
}

fn check_of(error: &Error) -> &'static str {
    match error {
        Error::TextureAdoption { check, .. } => check,
        other => panic!("expected TextureAdoption, got {other:?}"),
    }
}

// ---- a kernel and the caller, both directions ----

/// A kernel stores `x + 10 y` into an adopted texture, and the caller copies it out with its own `COPY_SRC` copy in the
/// same encoder, one submission. The uses reported are the ones the wgpu usages map to.
#[test]
fn a_kernel_writes_an_adopted_texture_and_the_caller_reads_it() {
    let device = device();
    let raw = caller_texture(
        device.wgpu_device(),
        wgpu::TextureFormat::R32Float,
        wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
    );
    let texture = device.adopt_texture_2d::<R32Float>(raw.clone()).unwrap();
    assert_eq!(texture.uses(), TextureUse::STORAGE);
    assert_eq!((texture.width(), texture.height()), (W, H));
    assert_eq!(texture.device_id(), device.id());
    assert!(
        texture.as_wgpu_texture() == &raw,
        "the caller's own texture"
    );

    let staging = Staging::new(&device);
    let bindings = [texture.bind(Access::ReadWrite, LengthRule::Independent)];
    let counted = device.gust_submissions();
    let mut encoder = new_encoder(&device);
    let job = device
        .encode_batch(
            &mut encoder,
            &[BufferDispatch::new_extent(
                &adopt::base_f1::DESCRIPTOR,
                grid(),
                &bindings,
            )],
        )
        .unwrap();
    staging.record(&mut encoder, &raw);
    let index = device.wgpu_queue().submit([encoder.finish()]);
    job.submitted(&index).wait().unwrap();
    assert_eq!(
        device.gust_submissions(),
        counted,
        "the caller's one submission"
    );

    assert_eq!(
        staging.read(&device),
        base_bits(),
        "the caller saw the kernel's output"
    );
}

/// The caller writes an adopted texture with `queue.write_texture`; a sampled-load kernel reads it into a buffer.
#[test]
fn the_caller_writes_an_adopted_texture_and_a_kernel_reads_it() {
    let device = device();
    let raw = caller_texture(
        device.wgpu_device(),
        wgpu::TextureFormat::R32Float,
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
    );
    let texture = device.adopt_texture_2d::<R32Float>(raw.clone()).unwrap();
    assert_eq!(texture.uses(), TextureUse::SAMPLED);

    let bytes: Vec<u8> = base_bits()
        .iter()
        .flat_map(|bits| bits.to_le_bytes())
        .collect();
    device.wgpu_queue().write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &raw,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(W * 4),
            rows_per_image: Some(H),
        },
        wgpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        },
    );

    let out = out_buffer(&device);
    let bindings = [
        texture.bind(Access::ReadOnly, LengthRule::Independent),
        BufferBinding::read_write(&out).independent_length(),
    ];
    let mut encoder = new_encoder(&device);
    let job = device
        .encode_batch(
            &mut encoder,
            &[BufferDispatch::new_extent(
                &adopt::read_f1::DESCRIPTOR,
                grid(),
                &bindings,
            )],
        )
        .unwrap();
    let index = device.wgpu_queue().submit([encoder.finish()]);
    job.submitted(&index).wait().unwrap();
    assert_eq!(
        bits(&device.read_typed_buffer(&out).unwrap()),
        base_bits(),
        "the kernel saw the caller's write"
    );
}

// ---- the caller's render pass in the same frame ----

const SHADERS: &str = r#"
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    return vec4<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
}

@group(0) @binding(0) var src: texture_2d<f32>;

// The caller's pass samples the texture a kernel wrote: `src` plus one.
@fragment
fn fs(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    return textureLoad(src, vec2<i32>(p.xy), 0) + vec4<f32>(1.0);
}
"#;

/// One frame, one encoder, one caller submission: a kernel writes the adopted `field`, the caller's own render pass
/// samples `field` into the adopted target `shot`, and a kernel reads `shot` into a buffer. `gust_submissions()` does
/// not change across the frame; the buffer and a readback of `shot` hold `x + 10 y + 1` bit for bit.
#[test]
fn an_adopted_texture_serves_a_kernel_and_the_callers_pass_in_one_frame() {
    let device = device();
    let raw_device = device.wgpu_device();
    let field_raw = caller_texture(
        raw_device,
        wgpu::TextureFormat::R32Float,
        wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
    );
    let shot_raw = caller_texture(
        raw_device,
        wgpu::TextureFormat::R32Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
    );
    let field = device.adopt_texture_2d::<R32Float>(field_raw).unwrap();
    let shot = device.adopt_texture_2d::<R32Float>(shot_raw).unwrap();
    assert_eq!(field.uses(), TextureUse::STORAGE | TextureUse::SAMPLED);
    assert_eq!(shot.uses(), TextureUse::TARGET | TextureUse::SAMPLED);

    let module = raw_device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("texadopt shaders"),
        source: wgpu::ShaderSource::Wgsl(SHADERS.into()),
    });
    let layout = raw_device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("texadopt layout"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        }],
    });
    let pipeline_layout = raw_device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("texadopt pipeline layout"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = raw_device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("texadopt sample"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::R32Float,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    });
    let bind = raw_device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("texadopt bind group"),
        layout: &layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(field.as_wgpu_view()),
        }],
    });

    let out = out_buffer(&device);
    let write_bindings = [field.bind(Access::ReadWrite, LengthRule::Independent)];
    let read_bindings = [
        shot.bind(Access::ReadOnly, LengthRule::Independent),
        BufferBinding::read_write(&out).independent_length(),
    ];
    let counted = device.gust_submissions();
    let mut encoder = new_encoder(&device);
    let writes = device
        .encode_batch(
            &mut encoder,
            &[BufferDispatch::new_extent(
                &adopt::base_f1::DESCRIPTOR,
                grid(),
                &write_bindings,
            )],
        )
        .unwrap();
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("texadopt pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: shot.as_wgpu_view(),
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.draw(0..3, 0..1);
    }
    let reads = device
        .encode_batch(
            &mut encoder,
            &[BufferDispatch::new_extent(
                &adopt::read_f1::DESCRIPTOR,
                grid(),
                &read_bindings,
            )],
        )
        .unwrap();
    let index = device.wgpu_queue().submit([encoder.finish()]);
    writes.submitted(&index).wait().unwrap();
    reads.submitted(&index).wait().unwrap();
    assert_eq!(
        device.gust_submissions(),
        counted,
        "the frame is the caller's one submission"
    );

    let expected: Vec<u32> = (0..H)
        .flat_map(|y| (0..W).map(move |x| (x as f32 + 10.0 * y as f32 + 1.0).to_bits()))
        .collect();
    assert_eq!(
        bits(&device.read_typed_buffer(&out).unwrap()),
        expected,
        "the kernel read the target the caller's pass drew"
    );
    let seen: Vec<u32> = device
        .read_texture(&shot)
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect();
    assert_eq!(seen, expected, "the adopted target holds the pass's output");
}

// ---- refusals ----

/// Each check of `adopt_texture_2d` refuses a texture that fails it, names the check, and makes no submission.
#[test]
fn each_refusal_names_its_check_and_submits_nothing() {
    let device = device();
    let raw = device.wgpu_device();
    let counted = device.gust_submissions();
    let copies = wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST;
    let sampled = wgpu::TextureUsages::TEXTURE_BINDING | copies;
    let d2 = wgpu::TextureDimension::D2;
    let r32 = wgpu::TextureFormat::R32Float;

    // The format of the texture is not the type's.
    let wrong = described(
        raw,
        W,
        H,
        1,
        1,
        1,
        d2,
        wgpu::TextureFormat::Rgba32Float,
        sampled,
    );
    let error = device.adopt_texture_2d::<R32Float>(wrong).err().unwrap();
    assert_eq!(check_of(&error), "format");
    // A format the dialect has no type for (a surface format).
    let bgra = described(
        raw,
        W,
        H,
        1,
        1,
        1,
        d2,
        wgpu::TextureFormat::Bgra8Unorm,
        sampled,
    );
    let error = device.adopt_texture_2d::<R32Float>(bgra).err().unwrap();
    assert_eq!(check_of(&error), "format");
    // The same Rgba32Float texture adopts as the Rgba32Float type: the check is the format, not the texture.
    let right = described(
        raw,
        W,
        H,
        1,
        1,
        1,
        d2,
        wgpu::TextureFormat::Rgba32Float,
        sampled,
    );
    assert!(device.adopt_texture_2d::<Rgba32Float>(right).is_ok());

    // Not 2-D.
    let volume = described(raw, W, H, 1, 1, 1, wgpu::TextureDimension::D3, r32, sampled);
    let error = device.adopt_texture_2d::<R32Float>(volume).err().unwrap();
    assert_eq!(check_of(&error), "dimension");

    // More than one sample.
    let multisampled = described(
        raw,
        W,
        H,
        1,
        1,
        4,
        d2,
        wgpu::TextureFormat::Rgba16Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
    );
    let error = device
        .adopt_texture_2d::<Rgba16Float>(multisampled)
        .err()
        .unwrap();
    assert_eq!(check_of(&error), "samples");

    // More than one mip level.
    let mipped = described(raw, 8, 8, 1, 2, 1, d2, r32, sampled);
    let error = device.adopt_texture_2d::<R32Float>(mipped).err().unwrap();
    assert_eq!(check_of(&error), "mip levels");

    // More than one array layer.
    let layered = described(raw, W, H, 2, 1, 1, d2, r32, sampled);
    let error = device.adopt_texture_2d::<R32Float>(layered).err().unwrap();
    assert_eq!(check_of(&error), "layers");

    // No usage GUST can bind: only the copies.
    let copies_only = described(raw, W, H, 1, 1, 1, d2, r32, copies);
    let error = device
        .adopt_texture_2d::<R32Float>(copies_only)
        .err()
        .unwrap();
    assert_eq!(check_of(&error), "usages");
    assert!(error.to_string().contains("usages"), "{error}");

    assert_eq!(device.gust_submissions(), counted, "no refusal submits");
}

/// The size check reads this device's own limit: a texture made before the limit was lowered is refused.
#[test]
fn a_texture_above_the_devices_texture_limit_is_refused_as_size() {
    let device = device();
    let big = described(
        device.wgpu_device(),
        64,
        8,
        1,
        1,
        1,
        wgpu::TextureDimension::D2,
        wgpu::TextureFormat::R32Float,
        wgpu::TextureUsages::TEXTURE_BINDING,
    );
    let mut limits = device.limits().clone();
    limits.max_texture_dimension_2d = 32;
    let device = device.with_limits(limits).unwrap();
    let error = device.adopt_texture_2d::<R32Float>(big).err().unwrap();
    assert_eq!(check_of(&error), "size");
    assert!(error.to_string().contains("64x8"), "{error}");
}

// ---- the copy usages ----

/// A texture with no `COPY_SRC` adopts and runs in a kernel; reading it back is `Error::TextureCopyUsage`, raised
/// before any wgpu call, not a wgpu validation error. Likewise a texture with no `COPY_DST` and `write_texture`.
#[test]
fn a_texture_without_copy_usages_adopts_runs_and_refuses_the_host_copies() {
    let device = device();
    let raw = caller_texture(
        device.wgpu_device(),
        wgpu::TextureFormat::R32Float,
        wgpu::TextureUsages::STORAGE_BINDING,
    );
    let texture = device.adopt_texture_2d::<R32Float>(raw).unwrap();

    // A kernel binds it and runs.
    let bindings = [texture.bind(Access::ReadWrite, LengthRule::Independent)];
    let mut encoder = new_encoder(&device);
    let job = device
        .encode_batch(
            &mut encoder,
            &[BufferDispatch::new_extent(
                &adopt::base_f1::DESCRIPTOR,
                grid(),
                &bindings,
            )],
        )
        .unwrap();
    let index = device.wgpu_queue().submit([encoder.finish()]);
    job.submitted(&index).wait().unwrap();

    let counted = device.gust_submissions();
    match device.read_texture(&texture) {
        Err(Error::TextureCopyUsage { operation, missing }) => {
            assert_eq!((operation, missing), ("read_texture", "COPY_SRC"));
        }
        other => panic!("expected TextureCopyUsage for the readback, got {other:?}"),
    }
    let texels = vec![0.0f32; (W * H) as usize];
    match device.write_texture(&texture, &texels) {
        Err(Error::TextureCopyUsage { operation, missing }) => {
            assert_eq!((operation, missing), ("write_texture", "COPY_DST"));
        }
        other => panic!("expected TextureCopyUsage for the write, got {other:?}"),
    }
    // The sub-resource copies of its only level check the usages the same way.
    assert_eq!((texture.mip_levels(), texture.layers()), (1, 1));
    assert!(texture.level(1).is_err() && texture.layer(1).is_err());
    let level = texture.level(0).unwrap();
    assert!(
        level.as_wgpu_view() == texture.as_wgpu_view(),
        "level(0) is the adopted texture"
    );
    for result in [
        device.read_subtexture(&level).map(|_| ()),
        drive(device.read_subtexture_async(&level)).map(|_| ()),
    ] {
        match result {
            Err(Error::TextureCopyUsage { operation, missing }) => {
                assert_eq!((operation, missing), ("read_subtexture", "COPY_SRC"));
            }
            other => {
                panic!("expected TextureCopyUsage for the sub-resource readback, got {other:?}")
            }
        }
    }
    match device.write_subtexture(&level, &texels) {
        Err(Error::TextureCopyUsage { operation, missing }) => {
            assert_eq!((operation, missing), ("write_subtexture", "COPY_DST"));
        }
        other => panic!("expected TextureCopyUsage for the sub-resource write, got {other:?}"),
    }
    assert_eq!(
        device.gust_submissions(),
        counted,
        "the refusals submit nothing"
    );
}

// ---- a texture of another device ----

/// Two devices of one adapter in one instance; GUST wraps the first and the texture comes from the second. Adoption
/// cannot tell (a `wgpu::Texture` names no device) and returns `Ok`; the first use is wgpu's to refuse.
#[test]
fn a_texture_of_another_device_on_the_same_adapter_adopts_and_wgpu_refuses_the_first_use() {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::VULKAN;
    let instance = wgpu::Instance::new(descriptor);
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .expect("a Vulkan adapter is required; this test must not silently skip");
    let open = || {
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
            .expect("the adapter opens a device")
    };
    let (device_a, queue_a) = open();
    let (device_b, _queue_b) = open();
    let gust = HeadlessDevice::adopt(&adapter, device_a, queue_a, &[]).expect("adopts");

    let foreign = caller_texture(
        &device_b,
        wgpu::TextureFormat::R32Float,
        wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
    );
    let texture = gust
        .adopt_texture_2d::<R32Float>(foreign)
        .expect("adoption cannot tell the device apart: the checks all pass");

    // An error scope on the wrapped device catches the validation error whatever uncaptured-error handler is
    // installed, so the test does not depend on wgpu's default handler or its message text.
    let scope = gust
        .wgpu_device()
        .push_error_scope(wgpu::ErrorFilter::Validation);
    let bindings = [texture.bind(Access::ReadWrite, LengthRule::Independent)];
    let mut encoder = new_encoder(&gust);
    let encoded = gust.encode_batch(
        &mut encoder,
        &[BufferDispatch::new_extent(
            &adopt::base_f1::DESCRIPTOR,
            grid(),
            &bindings,
        )],
    );
    drop(encoded);
    drop(encoder);
    let error = pollster::block_on(scope.pop());
    assert!(
        matches!(error, Some(wgpu::Error::Validation { .. })),
        "the first use of a foreign texture is a wgpu validation error: {error:?}"
    );
}

// ---- the pool and the caller's texture ----

/// An adopted texture is never the pool's: adopting and dropping it changes no counter of the device's texture pool,
/// and the caller's wgpu texture is still usable after the GUST handle dropped.
#[test]
fn dropping_an_adopted_texture_leaves_the_pool_and_the_callers_texture_alone() {
    let device = device();
    let before = device.texture_pool().stats();
    let raw = caller_texture(
        device.wgpu_device(),
        wgpu::TextureFormat::R32Float,
        wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
    );
    let texture = device.adopt_texture_2d::<R32Float>(raw.clone()).unwrap();
    assert_eq!(
        device.texture_pool().stats(),
        before,
        "adoption does not touch the pool"
    );
    drop(texture);
    assert_eq!(
        device.texture_pool().stats(),
        before,
        "a drop returns nothing to the pool"
    );

    // The caller's texture still works: a second adoption, a kernel, and the caller's own copy out.
    let again = device.adopt_texture_2d::<R32Float>(raw.clone()).unwrap();
    let staging = Staging::new(&device);
    let bindings = [again.bind(Access::ReadWrite, LengthRule::Independent)];
    let mut encoder = new_encoder(&device);
    let job = device
        .encode_batch(
            &mut encoder,
            &[BufferDispatch::new_extent(
                &adopt::base_f1::DESCRIPTOR,
                grid(),
                &bindings,
            )],
        )
        .unwrap();
    staging.record(&mut encoder, &raw);
    let index = device.wgpu_queue().submit([encoder.finish()]);
    job.submitted(&index).wait().unwrap();
    drop(again);
    assert_eq!(staging.read(&device), base_bits());
    assert_eq!(device.texture_pool().stats(), before);
}
