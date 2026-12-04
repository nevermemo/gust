//! `RenderUse` (m14.renderuse; Gpu tier): a `GpuVec` a kernel wrote, bound directly as a vertex buffer, an index buffer
//! and the arguments of `draw_indirect` / `draw_indexed_indirect` in a render pass the caller records, with no copy, on a
//! device the caller opened in its own instance and GUST adopted. Every pixel check is an exact integer comparison of an
//! `R32Uint` target read back through `HeadlessDevice::read_texture`.

use gust::{
    Access, GpuPod, KernelDescriptor, ParameterDescriptor, ParameterKind, ResourceBinding,
    ResourceLayout, TypeLayout,
};
use gust_wgpu::wgpu;
use gust_wgpu::{
    BufferBinding, BufferDispatch, DeviceHandle, DeviceOptions, Error, GpuVec, HeadlessDevice,
    RenderUse, StagedGraph,
};
use std::sync::Arc;

/// The three-word shape of a dispatch's arguments.
#[derive(Clone, Copy, Debug, PartialEq, gust::GpuStruct)]
#[repr(C)]
struct DispatchShape {
    x: u32,
    y: u32,
    z: u32,
}

const SIDE: u32 = 64;
const INSTANCES: u32 = 8;
const U32: TypeLayout = <u32 as GpuPod>::LAYOUT;
const F32: TypeLayout = <f32 as GpuPod>::LAYOUT;

const fn storage(
    name: &'static str,
    rust_type: &'static str,
    element: TypeLayout,
    access: Access,
    binding: u32,
) -> ParameterDescriptor {
    ParameterDescriptor {
        name,
        rust_type,
        kind: ParameterKind::Storage,
        access,
        resource_layout: Some(ResourceLayout::storage_v1(element)),
        binding: Some(ResourceBinding { group: 0, binding }),
    }
}

const fn kernel(
    name: &'static str,
    entry: &'static str,
    parameters: &'static [ParameterDescriptor],
    source: &'static str,
) -> KernelDescriptor {
    KernelDescriptor::new("render_use", name, entry, [64, 1, 1], parameters, source)
}

/// `pos[2i], pos[2i + 1]` = the pixel position of instance `i`, a function of the frame counter `frame[0]`.
const POSITIONS: KernelDescriptor = kernel(
    "positions",
    "ru_positions",
    &[
        storage("frame", "uint", U32, Access::ReadOnly, 0),
        storage("pos", "float", F32, Access::ReadWrite, 1),
    ],
    r#"
[[vk::binding(0, 0)]] StructuredBuffer<uint> frame;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> pos;
[shader("compute")] [numthreads(64, 1, 1)]
void ru_positions(uint3 id : SV_DispatchThreadID)
{
    uint n; uint stride; pos.GetDimensions(n, stride);
    uint i = id.x;
    if (i < n / 2u)
    {
        pos[2u * i] = float((i * 5u + frame[0]) % 56u);
        pos[2u * i + 1u] = float(i * 4u);
    }
}
"#,
);

/// `idx[0..6]` = the six indices of the quad `frame[0] % 2` of a vertex buffer that holds two quads.
const INDICES: KernelDescriptor = kernel(
    "indices",
    "ru_indices",
    &[
        storage("frame", "uint", U32, Access::ReadOnly, 0),
        storage("idx", "uint", U32, Access::ReadWrite, 1),
    ],
    r#"
[[vk::binding(0, 0)]] StructuredBuffer<uint> frame;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> idx;
[shader("compute")] [numthreads(64, 1, 1)]
void ru_indices(uint3 id : SV_DispatchThreadID)
{
    uint n; uint stride; idx.GetDimensions(n, stride);
    uint t[6] = { 0u, 1u, 2u, 2u, 1u, 3u };
    if (id.x < n && id.x < 6u) { idx[id.x] = (frame[0] % 2u) * 4u + t[id.x]; }
}
"#,
);

/// `flags[i]` = 1 when `(2i + frame[0]) % 3 != 0`, else 0: a live mask that changes with the frame.
const FLAGS: KernelDescriptor = kernel(
    "flags",
    "ru_flags",
    &[
        storage("frame", "uint", U32, Access::ReadOnly, 0),
        storage("flags", "uint", U32, Access::ReadWrite, 1),
    ],
    r#"
[[vk::binding(0, 0)]] StructuredBuffer<uint> frame;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> flags;
[shader("compute")] [numthreads(64, 1, 1)]
void ru_flags(uint3 id : SV_DispatchThreadID)
{
    uint n; uint stride; flags.GetDimensions(n, stride);
    if (id.x < n) { flags[id.x] = (((id.x * 2u + frame[0]) % 3u) != 0u) ? 1u : 0u; }
}
"#,
);

/// The words of a draw: `args = [6, live, 0, 0]` and, when the buffer has five words, a fifth zero; `live` = the number
/// of non-zero `flags`.
const DRAW_ARGS: KernelDescriptor = kernel(
    "draw_args",
    "ru_draw_args",
    &[
        storage("flags", "uint", U32, Access::ReadOnly, 0),
        storage("args", "uint", U32, Access::ReadWrite, 1),
    ],
    r#"
[[vk::binding(0, 0)]] StructuredBuffer<uint> flags;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> args;
[shader("compute")] [numthreads(64, 1, 1)]
void ru_draw_args(uint3 id : SV_DispatchThreadID)
{
    uint n; uint stride; flags.GetDimensions(n, stride);
    uint m; uint stride2; args.GetDimensions(m, stride2);
    if (id.x == 0u && m >= 4u)
    {
        uint live = 0u;
        for (uint i = 0u; i < n; i++) { live += (flags[i] != 0u) ? 1u : 0u; }
        args[0] = 6u; args[1] = live; args[2] = 0u; args[3] = 0u;
        if (m >= 5u) { args[4] = 0u; }
    }
}
"#,
);

/// Pixel (x, y) of the 64 x 64 target is at NDC `(x / 32 - 1, 1 - y / 32)`, so every quad of integer corners covers
/// whole pixels and the pixel checks are exact.
const WGSL: &str = r#"
struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) id: u32,
};

var<private> corners: array<vec2<f32>, 6> = array<vec2<f32>, 6>(
    vec2<f32>(0.0, 0.0), vec2<f32>(2.0, 0.0), vec2<f32>(0.0, 2.0),
    vec2<f32>(0.0, 2.0), vec2<f32>(2.0, 0.0), vec2<f32>(2.0, 2.0));

fn to_ndc(p: vec2<f32>) -> vec4<f32> {
    return vec4<f32>(p.x / 32.0 - 1.0, 1.0 - p.y / 32.0, 0.0, 1.0);
}

// One 2 x 2 quad per instance; the instance's base pixel comes from a per-instance vertex buffer. The corner is the
// vertex index, which an indexed draw takes from the index buffer.
@vertex
fn vs_instanced(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32,
                @location(0) base: vec2<f32>) -> VsOut {
    var out: VsOut;
    out.pos = to_ndc(base + corners[vi]);
    out.id = ii + 1u;
    return out;
}

// Plain per-vertex positions, drawn through an index buffer.
@vertex
fn vs_indexed(@location(0) p: vec2<f32>) -> VsOut {
    var out: VsOut;
    out.pos = to_ndc(p);
    out.id = 1u;
    return out;
}

@fragment
fn fs_id(in: VsOut) -> @location(0) u32 {
    return in.id;
}
"#;

const POSITION_ATTRIBUTE: [wgpu::VertexAttribute; 1] = [wgpu::VertexAttribute {
    format: wgpu::VertexFormat::Float32x2,
    offset: 0,
    shader_location: 0,
}];

/// A device the caller opened in its own instance and GUST adopted (the form a renderer uses).
fn adopted_device() -> DeviceHandle {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::VULKAN;
    let instance = wgpu::Instance::new(descriptor);
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .expect("a Vulkan adapter is required; this test must not silently skip");
    let options = DeviceOptions::default().with_backends(wgpu::Backends::VULKAN);
    let request = options
        .device_request(&adapter)
        .expect("the adapter offers the requested capabilities");
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("render use caller device"),
        required_features: request.features,
        required_limits: request.limits,
        ..Default::default()
    }))
    .expect("the adapter opens a device");
    let adopted = HeadlessDevice::adopt(&adapter, device, queue, options.capabilities)
        .expect("GUST adopts the device");
    println!("adapter: {}", adopted.adapter_info().name);
    Arc::new(adopted)
}

fn pipeline(
    device: &wgpu::Device,
    vertex_entry: &str,
    step: wgpu::VertexStepMode,
) -> wgpu::RenderPipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("render use shaders"),
        source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(WGSL)),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("render use layout"),
        bind_group_layouts: &[],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("render use pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some(vertex_entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: 8,
                step_mode: step,
                attributes: &POSITION_ATTRIBUTE,
            })],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs_id"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::R32Uint,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

type Target = gust_wgpu::GpuTexture2d<gust::texture::R32Uint>;

fn target(device: &HeadlessDevice) -> Target {
    device
        .create_texture_2d(SIDE, SIDE, gust::TextureUse::TARGET)
        .expect("R32Uint allows the render-attachment use")
}

fn target_view(target: &Target) -> wgpu::TextureView {
    target
        .as_wgpu_texture()
        .create_view(&wgpu::TextureViewDescriptor::default())
}

/// A pass that clears `view` to zero and keeps what is drawn.
fn begin<'encoder>(
    encoder: &'encoder mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
) -> wgpu::RenderPass<'encoder> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("render use pass"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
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
    })
}

fn new_encoder(device: &HeadlessDevice) -> wgpu::CommandEncoder {
    device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default())
}

/// The validation error wgpu reports for the commands `record` writes, or `None`. The finished command buffer is
/// dropped, never submitted.
fn validation_error(
    device: &HeadlessDevice,
    record: impl FnOnce(&mut wgpu::CommandEncoder),
) -> Option<String> {
    let scope = device
        .wgpu_device()
        .push_error_scope(wgpu::ErrorFilter::Validation);
    let mut encoder = new_encoder(device);
    record(&mut encoder);
    let _unsubmitted = encoder.finish();
    pollster::block_on(scope.pop()).map(|error| error.to_string())
}

fn ro<T: GpuPod>(buffer: &gust_wgpu::GpuBuffer<T>) -> BufferBinding<'_> {
    BufferBinding::read_only(buffer).independent_length()
}

fn rw<T: GpuPod>(buffer: &gust_wgpu::GpuBuffer<T>) -> BufferBinding<'_> {
    BufferBinding::read_write(buffer).independent_length()
}

fn set_frame(device: &HeadlessDevice, frame: &GpuVec<u32>, value: u32) {
    device
        .wgpu_queue()
        .write_buffer(frame.as_buffer().as_wgpu_buffer(), 0, &value.to_le_bytes());
}

fn blank() -> Vec<u32> {
    vec![0; (SIDE * SIDE) as usize]
}

/// Set the `w` x `h` pixels from `(x, y)` to `value`.
fn paint(image: &mut [u32], x: u32, y: u32, w: u32, h: u32, value: u32) {
    for row in y..y + h {
        for column in x..x + w {
            image[(row * SIDE + column) as usize] = value;
        }
    }
}

fn live_count(frame: u32) -> u32 {
    (0..INSTANCES)
        .filter(|i| !(i * 2 + frame).is_multiple_of(3))
        .count()
        .try_into()
        .unwrap()
}

/// The image of the first `live` instances at `(6 i, 4 i)`, value `i + 1`.
fn expected_live(live: u32) -> Vec<u32> {
    let mut image = blank();
    for i in 0..live {
        paint(&mut image, i * 6, i * 4, 2, 2, i + 1);
    }
    image
}

/// The usage a render use must give a pooled buffer: the storage and copy flags of every `GpuVec` plus `extra`.
fn usage_of<T: GpuPod>(vec: &GpuVec<T>) -> wgpu::BufferUsages {
    vec.as_buffer().as_wgpu_buffer().usage()
}

const BASE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
    .union(wgpu::BufferUsages::COPY_DST)
    .union(wgpu::BufferUsages::COPY_SRC);

#[test]
fn ru_a_kernel_written_gpuvec_is_a_vertex_buffer_with_no_copy() {
    let handle = adopted_device();
    let device: &HeadlessDevice = &handle;
    let frame = GpuVec::<u32>::from_slice_on(&handle, &[0]).unwrap();
    let pos = GpuVec::<f32>::zeroed_with_use_on(&handle, INSTANCES * 2, RenderUse::VERTEX).unwrap();
    assert_eq!(pos.render_use(), RenderUse::VERTEX);
    assert_eq!(usage_of(&pos), BASE | wgpu::BufferUsages::VERTEX);
    let bytes = u64::from(INSTANCES) * 8;
    let pipeline = pipeline(
        device.wgpu_device(),
        "vs_instanced",
        wgpu::VertexStepMode::Instance,
    );
    let target = target(device);
    let view = target_view(&target);

    for n in [3u32, 4] {
        set_frame(device, &frame, n);
        let submissions = device.gust_submissions();
        let mut encoder = new_encoder(device);
        let bindings = [ro(frame.as_buffer()), rw(pos.as_buffer())];
        let job = device
            .encode_batch(
                &mut encoder,
                &[BufferDispatch::new(&POSITIONS, INSTANCES, &bindings)],
            )
            .unwrap();
        {
            let mut pass = begin(&mut encoder, &view);
            pass.set_pipeline(&pipeline);
            // The GpuVec's own buffer: no `copy_buffer_to_buffer`, nothing between the kernel and the draw.
            pass.set_vertex_buffer(0, pos.as_buffer().as_wgpu_buffer().slice(0..bytes));
            pass.draw(0..6, 0..INSTANCES);
        }
        let index = device.wgpu_queue().submit([encoder.finish()]);
        job.submitted(&index).wait().unwrap();
        assert_eq!(
            device.gust_submissions(),
            submissions,
            "GUST submitted nothing itself"
        );
        let mut expected = blank();
        for i in 0..INSTANCES {
            paint(&mut expected, (i * 5 + n) % 56, i * 4, 2, 2, i + 1);
        }
        assert_eq!(device.read_texture(&target).unwrap(), expected, "frame {n}");
    }
}

#[test]
fn ru_kernel_written_indices_and_vertices_are_an_index_and_a_vertex_buffer_with_no_copy() {
    let handle = adopted_device();
    let device: &HeadlessDevice = &handle;
    let frame = GpuVec::<u32>::from_slice_on(&handle, &[0]).unwrap();
    let indices = GpuVec::<u32>::zeroed_with_use_on(&handle, 6, RenderUse::INDEX).unwrap();
    assert_eq!(usage_of(&indices), BASE | wgpu::BufferUsages::INDEX);
    // Two quads: vertices 0..4 at (0, 0)-(8, 8) and vertices 4..8 at (16, 16)-(24, 24).
    let positions: [f32; 16] = [
        0.0, 0.0, 8.0, 0.0, 0.0, 8.0, 8.0, 8.0, 16.0, 16.0, 24.0, 16.0, 16.0, 24.0, 24.0, 24.0,
    ];
    let vertices =
        GpuVec::<f32>::from_slice_with_use_on(&handle, &positions, RenderUse::VERTEX).unwrap();
    let pipeline = pipeline(
        device.wgpu_device(),
        "vs_indexed",
        wgpu::VertexStepMode::Vertex,
    );
    let target = target(device);
    let view = target_view(&target);

    for n in [0u32, 1, 2] {
        set_frame(device, &frame, n);
        let mut encoder = new_encoder(device);
        let bindings = [ro(frame.as_buffer()), rw(indices.as_buffer())];
        let job = device
            .encode_batch(&mut encoder, &[BufferDispatch::new(&INDICES, 6, &bindings)])
            .unwrap();
        {
            let mut pass = begin(&mut encoder, &view);
            pass.set_pipeline(&pipeline);
            pass.set_vertex_buffer(0, vertices.as_buffer().as_wgpu_buffer().slice(0..64));
            pass.set_index_buffer(
                indices.as_buffer().as_wgpu_buffer().slice(0..24),
                wgpu::IndexFormat::Uint32,
            );
            pass.draw_indexed(0..6, 0, 0..1);
        }
        let index = device.wgpu_queue().submit([encoder.finish()]);
        job.submitted(&index).wait().unwrap();
        let mut expected = blank();
        if n.is_multiple_of(2) {
            paint(&mut expected, 0, 0, 8, 8, 1);
        } else {
            paint(&mut expected, 16, 16, 8, 8, 1);
        }
        assert_eq!(device.read_texture(&target).unwrap(), expected, "frame {n}");
    }
}

#[test]
fn ru_a_kernel_written_gpuvec_is_the_argument_buffer_of_draw_indirect() {
    let handle = adopted_device();
    let device: &HeadlessDevice = &handle;
    let frame = GpuVec::<u32>::from_slice_on(&handle, &[0]).unwrap();
    let flags = GpuVec::<u32>::zeroed_on(&handle, INSTANCES).unwrap();
    let words = GpuVec::<u32>::zeroed_with_use_on(&handle, 4, RenderUse::INDIRECT).unwrap();
    assert_eq!(usage_of(&words), BASE | wgpu::BufferUsages::INDIRECT);
    let starts: Vec<f32> = (0..INSTANCES)
        .flat_map(|i| [(i * 6) as f32, (i * 4) as f32])
        .collect();
    let vertices =
        GpuVec::<f32>::from_slice_with_use_on(&handle, &starts, RenderUse::VERTEX).unwrap();
    let pipeline = pipeline(
        device.wgpu_device(),
        "vs_instanced",
        wgpu::VertexStepMode::Instance,
    );
    let target = target(device);
    let view = target_view(&target);
    let mut counts = Vec::new();

    for n in [0u32, 1, 2, 3, 4] {
        let live = live_count(n);
        counts.push(live);
        set_frame(device, &frame, n);
        let mut encoder = new_encoder(device);
        let flag_bindings = [ro(frame.as_buffer()), rw(flags.as_buffer())];
        let word_bindings = [ro(flags.as_buffer()), rw(words.as_buffer())];
        let job = device
            .encode_batch(
                &mut encoder,
                &[
                    BufferDispatch::new(&FLAGS, INSTANCES, &flag_bindings),
                    BufferDispatch::new(&DRAW_ARGS, 1, &word_bindings),
                ],
            )
            .unwrap();
        {
            let mut pass = begin(&mut encoder, &view);
            pass.set_pipeline(&pipeline);
            pass.set_vertex_buffer(0, vertices.as_buffer().as_wgpu_buffer().slice(0..64));
            pass.draw_indirect(words.as_buffer().as_wgpu_buffer(), 0);
        }
        let index = device.wgpu_queue().submit([encoder.finish()]);
        job.submitted(&index).wait().unwrap();
        assert_eq!(
            device.read_texture(&target).unwrap(),
            expected_live(live),
            "frame {n}, live {live}"
        );
    }
    println!("live counts per frame: {counts:?}");
    assert!(
        counts.iter().any(|count| *count != counts[0]),
        "the live count must change with the frame"
    );

    // The contract of a draw: a 4-byte aligned offset, and 16 bytes from the offset inside the buffer.
    let draw_at = |offset: u64| {
        validation_error(device, |encoder| {
            let mut pass = begin(encoder, &view);
            pass.set_pipeline(&pipeline);
            pass.set_vertex_buffer(0, vertices.as_buffer().as_wgpu_buffer().slice(0..64));
            pass.draw_indirect(words.as_buffer().as_wgpu_buffer(), offset);
        })
    };
    assert!(
        draw_at(2).is_some(),
        "an offset that is not a multiple of 4"
    );
    assert!(
        draw_at(4).is_some(),
        "16 bytes from offset 4 overrun the 16-byte allocation"
    );
    assert!(draw_at(0).is_none());
}

#[test]
fn ru_a_kernel_written_gpuvec_is_the_argument_buffer_of_draw_indexed_indirect() {
    let handle = adopted_device();
    let device: &HeadlessDevice = &handle;
    let frame = GpuVec::<u32>::from_slice_on(&handle, &[0]).unwrap();
    let flags = GpuVec::<u32>::zeroed_on(&handle, INSTANCES).unwrap();
    // Five words: index count, instance count, first index, base vertex, first instance.
    let words = GpuVec::<u32>::zeroed_with_use_on(&handle, 5, RenderUse::INDIRECT).unwrap();
    // The corners of a quad in reverse order: an indexed draw reads them through this buffer.
    let reversed =
        GpuVec::<u32>::from_slice_with_use_on(&handle, &[5, 4, 3, 2, 1, 0], RenderUse::INDEX)
            .unwrap();
    let starts: Vec<f32> = (0..INSTANCES)
        .flat_map(|i| [(i * 6) as f32, (i * 4) as f32])
        .collect();
    let vertices =
        GpuVec::<f32>::from_slice_with_use_on(&handle, &starts, RenderUse::VERTEX).unwrap();
    let pipeline = pipeline(
        device.wgpu_device(),
        "vs_instanced",
        wgpu::VertexStepMode::Instance,
    );
    let target = target(device);
    let view = target_view(&target);

    for n in [0u32, 1, 2, 3, 4] {
        let live = live_count(n);
        set_frame(device, &frame, n);
        let mut encoder = new_encoder(device);
        let flag_bindings = [ro(frame.as_buffer()), rw(flags.as_buffer())];
        let word_bindings = [ro(flags.as_buffer()), rw(words.as_buffer())];
        let job = device
            .encode_batch(
                &mut encoder,
                &[
                    BufferDispatch::new(&FLAGS, INSTANCES, &flag_bindings),
                    BufferDispatch::new(&DRAW_ARGS, 1, &word_bindings),
                ],
            )
            .unwrap();
        {
            let mut pass = begin(&mut encoder, &view);
            pass.set_pipeline(&pipeline);
            pass.set_vertex_buffer(0, vertices.as_buffer().as_wgpu_buffer().slice(0..64));
            pass.set_index_buffer(
                reversed.as_buffer().as_wgpu_buffer().slice(0..24),
                wgpu::IndexFormat::Uint32,
            );
            pass.draw_indexed_indirect(words.as_buffer().as_wgpu_buffer(), 0);
        }
        let index = device.wgpu_queue().submit([encoder.finish()]);
        job.submitted(&index).wait().unwrap();
        assert_eq!(
            device.read_texture(&target).unwrap(),
            expected_live(live),
            "frame {n}, live {live}"
        );
    }
}

#[test]
fn ru_pooled_reuse_keeps_the_usage() {
    let handle = adopted_device();
    let pool = handle.buffer_pool();
    let start = pool.stats();

    let vertex =
        GpuVec::<f32>::from_slice_with_use_on(&handle, &[1.0; 8], RenderUse::VERTEX).unwrap();
    assert_eq!(usage_of(&vertex), BASE | wgpu::BufferUsages::VERTEX);
    assert_eq!(pool.stats().misses, start.misses + 1);
    drop(vertex);
    assert_eq!(pool.stats().free_buffers, start.free_buffers + 1);

    // The same size class, a different usage: the idle VERTEX buffer is not handed out.
    let plain = GpuVec::<f32>::zeroed_on(&handle, 8).unwrap();
    assert_eq!(usage_of(&plain), BASE);
    assert_eq!(plain.render_use(), RenderUse::NONE);
    let both = GpuVec::<f32>::zeroed_with_use_on(&handle, 8, RenderUse::VERTEX | RenderUse::INDEX)
        .unwrap();
    assert_eq!(
        usage_of(&both),
        BASE | wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::INDEX
    );
    let index_only = GpuVec::<f32>::zeroed_with_use_on(&handle, 8, RenderUse::INDEX).unwrap();
    assert_eq!(usage_of(&index_only), BASE | wgpu::BufferUsages::INDEX);
    let after = pool.stats();
    assert_eq!(after.hits, start.hits, "no idle buffer had these usages");
    assert_eq!(after.free_buffers, start.free_buffers + 1);

    // The same usage again is a hit, the buffer keeps its usage, and the recycled bytes are cleared.
    let again = GpuVec::<f32>::zeroed_with_use_on(&handle, 8, RenderUse::VERTEX).unwrap();
    assert_eq!(usage_of(&again), BASE | wgpu::BufferUsages::VERTEX);
    assert_eq!(again.render_use(), RenderUse::VERTEX);
    assert_eq!(pool.stats().hits, start.hits + 1);
    assert_eq!(pool.stats().free_buffers, start.free_buffers);
    assert_eq!(again.to_vec().unwrap(), [0.0; 8]);

    // Each return goes back under its own usage: dropping the plain one never gives a VERTEX buffer to a plain take.
    // (The read-back above left one staging buffer idle, so count from here.)
    let idle = pool.stats().free_buffers;
    drop((plain, both, index_only, again));
    assert_eq!(pool.stats().free_buffers, idle + 4);
    for (render, expected) in [
        (RenderUse::NONE, BASE),
        (RenderUse::VERTEX, BASE | wgpu::BufferUsages::VERTEX),
        (RenderUse::INDEX, BASE | wgpu::BufferUsages::INDEX),
        (
            RenderUse::VERTEX | RenderUse::INDEX,
            BASE | wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::INDEX,
        ),
    ] {
        let before = pool.stats().hits;
        let vec = GpuVec::<f32>::zeroed_with_use_on(&handle, 8, render).unwrap();
        assert_eq!(pool.stats().hits, before + 1, "{render:?}");
        assert_eq!(usage_of(&vec), expected, "{render:?}");
    }
}

#[test]
fn ru_a_buffer_without_the_usage_is_still_refused() {
    let handle = adopted_device();
    let device: &HeadlessDevice = &handle;
    let plain = GpuVec::<u32>::zeroed_on(&handle, 6).unwrap();
    let vertex_only = GpuVec::<u32>::zeroed_with_use_on(&handle, 6, RenderUse::VERTEX).unwrap();
    assert_eq!(plain.render_use(), RenderUse::NONE);
    let pipeline = pipeline(
        device.wgpu_device(),
        "vs_instanced",
        wgpu::VertexStepMode::Instance,
    );
    let target = target(device);
    let view = target_view(&target);

    let refusals = [
        (
            "a plain vector as a vertex buffer",
            validation_error(device, |encoder| {
                let mut pass = begin(encoder, &view);
                pass.set_pipeline(&pipeline);
                pass.set_vertex_buffer(0, plain.as_buffer().as_wgpu_buffer().slice(0..24));
                pass.draw(0..6, 0..1);
            }),
        ),
        (
            "a plain vector as an index buffer",
            validation_error(device, |encoder| {
                let mut pass = begin(encoder, &view);
                pass.set_index_buffer(
                    plain.as_buffer().as_wgpu_buffer().slice(0..24),
                    wgpu::IndexFormat::Uint32,
                );
            }),
        ),
        (
            "a plain vector as indirect arguments",
            validation_error(device, |encoder| {
                let mut pass = begin(encoder, &view);
                pass.set_pipeline(&pipeline);
                pass.set_vertex_buffer(0, vertex_only.as_buffer().as_wgpu_buffer().slice(0..24));
                pass.draw_indirect(plain.as_buffer().as_wgpu_buffer(), 0);
            }),
        ),
        (
            "a vertex-only vector as indirect arguments",
            validation_error(device, |encoder| {
                let mut pass = begin(encoder, &view);
                pass.set_pipeline(&pipeline);
                pass.set_vertex_buffer(0, vertex_only.as_buffer().as_wgpu_buffer().slice(0..24));
                pass.draw_indirect(vertex_only.as_buffer().as_wgpu_buffer(), 0);
            }),
        ),
        (
            "a vertex-only vector as an index buffer",
            validation_error(device, |encoder| {
                let mut pass = begin(encoder, &view);
                pass.set_index_buffer(
                    vertex_only.as_buffer().as_wgpu_buffer().slice(0..24),
                    wgpu::IndexFormat::Uint32,
                );
            }),
        ),
    ];
    // Each refusal names the usage that is missing, not some other mistake of the pass.
    let missing = ["VERTEX", "INDEX", "INDIRECT", "INDIRECT", "INDEX"];
    for ((what, message), usage) in refusals.iter().zip(missing) {
        println!("{what}: {message:?}");
        let message = message
            .as_ref()
            .unwrap_or_else(|| panic!("{what} must be refused"));
        assert!(
            message.contains("do not contain required usage flags")
                && message.contains(&format!("BufferUsages({usage})")),
            "{what}: {message}"
        );
    }
}

#[test]
fn ru_an_indirect_draw_vector_is_not_a_dispatch_arguments_buffer() {
    let handle = adopted_device();
    let device: &HeadlessDevice = &handle;
    let flags = GpuVec::<u32>::zeroed_on(&handle, INSTANCES).unwrap();
    let words = GpuVec::<u32>::zeroed_on(&handle, 4).unwrap();
    // Three `u32`s: the layout `dispatch_indirect` accepts, so only the indirect-buffer guard can refuse this vector.
    let args =
        GpuVec::<DispatchShape>::zeroed_with_use_on(&handle, 1, RenderUse::INDIRECT).unwrap();
    assert!(args.render_use().contains(RenderUse::INDIRECT));
    let bindings = [ro(flags.as_buffer()), rw(words.as_buffer())];
    let mut graph = StagedGraph::new();
    graph.dispatch_indirect(
        BufferDispatch::new(&DRAW_ARGS, 1, &bindings),
        args.as_buffer(),
        &[],
    );
    let refused = device.execute_graph(&graph).err();
    assert!(
        matches!(refused, Some(Error::IndirectArgsLayout(_))),
        "{refused:?}"
    );
}
