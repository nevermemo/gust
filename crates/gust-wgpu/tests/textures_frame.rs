//! One texture in three roles, and the order of a frame (slice m15.tex0, M15 item 2; Gpu tier, RTX 5090).
//!
//! A GUST texture created with sampled, storage and render-target uses is written by a kernel, sampled by a raw render
//! pass of the caller and rendered into by that pass, in one frame: one caller encoder, one `queue.submit`, no wait in
//! between, no copy. The caller's pass binds the texture through `GpuTexture2d::as_wgpu_view`.
//!
//! Every comparison is exact (bit for bit) against a host loop over the same inputs: the values are small integers and
//! binary fractions, which `f32` holds exactly, and the passes do no filtering and no conversion. No test here
//! widens a tolerance. Each frame test also asserts that `gust_submissions()` did not change across the frame (the
//! encode paths make no submission of GUST's own). The read-backs come after that assertion.
//!
//! - Direction A: a kernel writes the texture, the caller's pass samples it. Direction B: the caller's pass renders into
//!   the texture, a kernel reads it. Formats: `R32Float` with read-write storage, `Rgba32Float` with a write-only store
//!   and a sampled `load`, `R32Uint` as the index grid.
//! - The order contract: GUST stage, raw render pass using the texture, GUST stage, in one encoder, through
//!   `encode_batch`, again through `encode_prepared`, and a third time through `encode_dispatch_indirect`.
//! - An additively blended `R32Float` target read by a kernel, on a device the caller opened with
//!   `FLOAT32_BLENDABLE` and GUST adopted. A software adapter that lacks the feature skips with a printed reason; a
//!   hardware adapter that lacks it fails the test.
//! - A two-texture ping-pong step on `Rgba32Float` through `prepare_batch` and `PairedBatch`, drawn in place each step.
//! - The other launch paths of a texture kernel: `encode_batch`, `prepare_batch` with `encode_prepared`, and
//!   `submit_batch_read`.
//! - Resident textures: the same textures used over several frames, created once.

mod common;

use common::device_logged;

use gust::{
    Access, DoubleBuffer, Extent, LengthRule, Resource, TextureUse,
    math::Vec4,
    texture::{R32Float, R32Uint, Rgba32Float, TextureFormat},
};
use gust_wgpu::{
    BufferBinding, BufferDispatch, DeviceOptions, GpuBuffer, GpuBufferAccess, GpuTexture2d,
    HeadlessDevice, PairedBatch, wgpu,
};

const W: u32 = 19;
const H: u32 = 7;
const COUNT: u32 = W * H;

#[gust::gpu_module]
mod frame {
    /// `field = field * 2 + x`: a read-write storage texture, every texel loaded and stored by its own invocation.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn double_f1(id: SV_DispatchThreadID, mut field: StorageTexture2D<R32Float>) {
        if id.x < field.width() && id.y < field.height() {
            let old = field.load(id.x, id.y);
            field.store(id.x, id.y, old * 2.0f32 + id.x as f32);
        }
    }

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

    /// `out(x, y) = (x, y, 1 + (x + y) / 2, 1)`: the write-only store of an `Rgba32Float` texture.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn write_f4(id: SV_DispatchThreadID, mut out: WriteTexture2D<Rgba32Float>) {
        if id.x < out.width() && id.y < out.height() {
            out.store(
                id.x,
                id.y,
                Vec4::new(
                    id.x as f32,
                    id.y as f32,
                    1.0f32 + (id.x + id.y) as f32 * 0.5f32,
                    1.0f32,
                ),
            );
        }
    }

    /// The sampled `load` of an `Rgba32Float` texture into a buffer, row-major.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn read_f4(
        id: SV_DispatchThreadID,
        src: Texture2D<Vec4>,
        mut out: RWStructuredBuffer<Vec4>,
    ) {
        if id.x < src.width() && id.y < src.height() {
            out[id.y * src.width() + id.x] = src.load(id.x, id.y);
        }
    }

    /// `out(x, y) += x + 100 y + 7`: the index grid a simulation writes, in a read-write storage texture (a fresh
    /// texture is zeros, so the first run leaves exactly `x + 100 y + 7`).
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn write_u1(id: SV_DispatchThreadID, mut out: StorageTexture2D<R32Uint>) {
        if id.x < out.width() && id.y < out.height() {
            let old = out.load(id.x, id.y);
            out.store(id.x, id.y, old + id.x + 100u32 * id.y + 7u32);
        }
    }

    /// The sampled `load` of an `R32Uint` texture into a buffer, row-major.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn read_u1(id: SV_DispatchThreadID, src: Texture2D<u32>, mut out: RWStructuredBuffer<u32>) {
        if id.x < src.width() && id.y < src.height() {
            out[id.y * src.width() + id.x] = src.load(id.x, id.y);
        }
    }

    /// One stencil step: `dst = (here.x + right.x, here.y + 1, here.z * 2, here.w)`, with the right neighbour clamped
    /// at the edge. It reads `src` (sampled `load`) and writes another texture, `dst` (write-only store).
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn step_f4(
        id: SV_DispatchThreadID,
        src: Texture2D<Vec4>,
        mut dst: WriteTexture2D<Rgba32Float>,
    ) {
        let w = src.width();
        let h = src.height();
        if id.x < w && id.y < h {
            let here = src.load(id.x, id.y);
            let xr: u32 = if id.x + 1u32 < w { id.x + 1u32 } else { id.x };
            let right = src.load(xr, id.y);
            dst.store(
                id.x,
                id.y,
                Vec4::new(here.x + right.x, here.y + 1.0f32, here.z * 2.0f32, here.w),
            );
        }
    }

    /// The three workgroup counts of an indirect dispatch.
    #[derive(Debug, PartialEq)]
    pub struct DispatchArgs {
        pub x: uint,
        pub y: uint,
        pub z: uint,
    }
}

// ---- the host side: values, loops and comparisons ----

fn texels<T>(f: impl Fn(u32, u32) -> T) -> Vec<T> {
    let mut all = Vec::with_capacity(COUNT as usize);
    for y in 0..H {
        for x in 0..W {
            all.push(f(x, y));
        }
    }
    all
}

fn all_uses() -> TextureUse {
    TextureUse::SAMPLED | TextureUse::STORAGE | TextureUse::TARGET
}

fn bits1(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn bits4(values: &[Vec4]) -> Vec<[u32; 4]> {
    values
        .iter()
        .map(|v| [v.x, v.y, v.z, v.w].map(f32::to_bits))
        .collect()
}

fn quads(values: &[[f32; 4]]) -> Vec<Vec4> {
    values
        .iter()
        .map(|v| Vec4::new(v[0], v[1], v[2], v[3]))
        .collect()
}

/// What the fill pass (`fs_fill`, `FILL_FLOAT`) renders at texel `(x, y)`.
fn fill_f(x: u32, y: u32) -> [f32; 4] {
    [
        x as f32 + 64.0 * y as f32,
        x as f32 * 0.5,
        y as f32 * 0.25,
        1.0 + x as f32,
    ]
}

/// What the fill pass renders at texel `(x, y)` of an unsigned texture.
fn fill_u(x: u32, y: u32) -> [u32; 4] {
    [x * 9 + 31 * y + 11, x * 3, y * 5, 1]
}

/// What `write_f4` stores at texel `(x, y)`.
fn written_f4(x: u32, y: u32) -> [f32; 4] {
    [x as f32, y as f32, 1.0 + (x + y) as f32 * 0.5, 1.0]
}

fn plus_one(v: [f32; 4]) -> [f32; 4] {
    v.map(|c| c + 1.0)
}

/// One step of `step_f4` over the whole grid, on the host.
fn host_step(src: &[[f32; 4]]) -> Vec<[f32; 4]> {
    texels(|x, y| {
        let here = src[(y * W + x) as usize];
        let right = src[(y * W + (x + 1).min(W - 1)) as usize];
        [here[0] + right[0], here[1] + 1.0, here[2] * 2.0, here[3]]
    })
}

// ---- the caller's side: raw wgpu passes over GUST textures ----

#[derive(Clone, Copy)]
enum Kind {
    F1,
    F4,
    U1,
}

impl Kind {
    fn format(self) -> wgpu::TextureFormat {
        match self {
            Self::F1 => wgpu::TextureFormat::R32Float,
            Self::F4 => wgpu::TextureFormat::Rgba32Float,
            Self::U1 => wgpu::TextureFormat::R32Uint,
        }
    }

    fn scalar(self) -> &'static str {
        match self {
            Self::F1 | Self::F4 => "f32",
            Self::U1 => "u32",
        }
    }

    fn one(self) -> &'static str {
        match self {
            Self::F1 | Self::F4 => "1.0",
            Self::U1 => "1u",
        }
    }

    fn fill(self) -> &'static str {
        match self {
            Self::F1 | Self::F4 => "vec4<f32>(x + 64.0 * y, x * 0.5, y * 0.25, 1.0 + x)",
            Self::U1 => "vec4<u32>(x * 9u + 31u * y + 11u, x * 3u, y * 5u, 1u)",
        }
    }

    /// The sample type of the texture the sampling pass reads. A non-filterable float layout, as `textureLoad` needs:
    /// no sampler, and no `FLOAT32_FILTERABLE`.
    fn sample_type(self) -> wgpu::TextureSampleType {
        match self {
            Self::F1 | Self::F4 => wgpu::TextureSampleType::Float { filterable: false },
            Self::U1 => wgpu::TextureSampleType::Uint,
        }
    }
}

const SHADERS: &str = r#"
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    return vec4<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
}

@group(0) @binding(0) var src: texture_2d<{S}>;

// The caller's pass samples a GUST texture: `src` plus one.
@fragment
fn fs_sample(@builtin(position) p: vec4<f32>) -> @location(0) vec4<{S}> {
    return textureLoad(src, vec2<i32>(p.xy), 0) + vec4<{S}>({ONE});
}

// The caller's pass renders into a GUST texture: a function of the pixel.
@fragment
fn fs_fill(@builtin(position) p: vec4<f32>) -> @location(0) vec4<{S}> {
    let x = {S}(i32(p.x));
    let y = {S}(i32(p.y));
    return {FILL};
}

// One additive draw: 0.25 x + 0.125, blended onto what the target holds.
@fragment
fn fs_add(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(f32(i32(p.x)) * 0.25 + 0.125, 0.0, 0.0, 0.0);
}
"#;

/// The caller's pipelines for one texture kind, and the passes that use them.
struct Raster {
    layout: wgpu::BindGroupLayout,
    sample: wgpu::RenderPipeline,
    fill: wgpu::RenderPipeline,
    add: Option<wgpu::RenderPipeline>,
    device: wgpu::Device,
}

impl Raster {
    /// `blend` also builds the additive pipeline, which needs a device with `FLOAT32_BLENDABLE` for `R32Float`.
    fn new(device: &HeadlessDevice, kind: Kind, blend: bool) -> Self {
        let raw = device.wgpu_device();
        let source = SHADERS
            .replace("{S}", kind.scalar())
            .replace("{ONE}", kind.one())
            .replace("{FILL}", kind.fill());
        let module = raw.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tex0 shaders"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let layout = raw.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tex0 sample layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: kind.sample_type(),
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let with_texture = raw.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tex0 sample pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let without = raw.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tex0 empty pipeline layout"),
            bind_group_layouts: &[],
            immediate_size: 0,
        });
        let additive = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        let pipeline = |layout: &wgpu::PipelineLayout,
                        entry: &str,
                        format: wgpu::TextureFormat,
                        blend: Option<wgpu::BlendState>| {
            raw.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(layout),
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
                    entry_point: Some(entry),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let format = kind.format();
        Self {
            sample: pipeline(&with_texture, "fs_sample", format, None),
            fill: pipeline(&without, "fs_fill", format, None),
            add: blend.then(|| {
                pipeline(
                    &without,
                    "fs_add",
                    format,
                    Some(wgpu::BlendState {
                        color: additive,
                        alpha: additive,
                    }),
                )
            }),
            layout,
            device: raw.clone(),
        }
    }

    fn begin<'e>(
        encoder: &'e mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        load: wgpu::LoadOp<wgpu::Color>,
    ) -> wgpu::RenderPass<'e> {
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("tex0 pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    /// A pass that samples `src` and renders `src + 1` into `dst` (cleared first). `src` is the GUST texture's view.
    fn sample(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        src: &wgpu::TextureView,
        dst: &wgpu::TextureView,
    ) {
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tex0 sample bind group"),
            layout: &self.layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(src),
            }],
        });
        let mut pass = Self::begin(encoder, dst, wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT));
        pass.set_pipeline(&self.sample);
        pass.set_bind_group(0, &bind, &[]);
        pass.draw(0..3, 0..1);
    }

    /// A pass that renders the fill function into `dst`, which is the GUST texture's view (cleared first).
    fn fill(&self, encoder: &mut wgpu::CommandEncoder, dst: &wgpu::TextureView) {
        let mut pass = Self::begin(encoder, dst, wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT));
        pass.set_pipeline(&self.fill);
        pass.draw(0..3, 0..1);
    }

    /// A pass that keeps what `dst` holds (`LoadOp::Load`) and blends `draws` additive draws onto it.
    fn add(&self, encoder: &mut wgpu::CommandEncoder, dst: &wgpu::TextureView, draws: u32) {
        let pipeline = self.add.as_ref().expect("built with blend");
        let mut pass = Self::begin(encoder, dst, wgpu::LoadOp::Load);
        pass.set_pipeline(pipeline);
        for _ in 0..draws {
            pass.draw(0..3, 0..1);
        }
    }
}

fn new_encoder(device: &HeadlessDevice) -> wgpu::CommandEncoder {
    device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default())
}

fn grid() -> Extent {
    Extent::new(W, H, 1)
}

/// The binding of a texture parameter: `ReadOnly` for a sampled one, `ReadWrite` for a storage one.
fn tex<F: TextureFormat>(texture: &GpuTexture2d<F>, access: Access) -> BufferBinding<'_> {
    texture.bind(access, LengthRule::Independent)
}

/// The binding of a row-major result buffer of a 2-D dispatch.
fn out_binding<T: gust::GpuPod>(buffer: &GpuBuffer<T>) -> BufferBinding<'_> {
    BufferBinding::read_write(buffer).independent_length()
}

fn zeros<T: gust::GpuPod + Default + Clone>(device: &HeadlessDevice, name: &str) -> GpuBuffer<T> {
    device.create_typed_buffer(
        name,
        &vec![T::default(); COUNT as usize],
        GpuBufferAccess::ReadWrite,
    )
}

// ---- R32Float: read-write storage, sampled, target ----

/// Direction A on `R32Float`: a kernel loads and stores the read-write storage texture, the caller's pass samples it.
#[test]
fn r32float_a_kernel_writes_the_texture_and_the_pass_samples_it() {
    let device = device_logged("tex0 R32Float A");
    let field: GpuTexture2d<R32Float> = device.create_texture_2d(W, H, all_uses()).unwrap();
    let shot: GpuTexture2d<R32Float> = device.create_texture_2d(W, H, TextureUse::TARGET).unwrap();
    let before = texels(|x, y| ((x + y * 5) % 23) as f32 - 5.0);
    device.write_texture(&field, &before).unwrap();
    let raster = Raster::new(&device, Kind::F1, false);

    let bindings = [tex(&field, Access::ReadWrite)];
    let counted = device.gust_submissions();
    let mut encoder = new_encoder(&device);
    let job = device
        .encode_batch(
            &mut encoder,
            &[BufferDispatch::new_extent(
                &frame::double_f1::DESCRIPTOR,
                grid(),
                &bindings,
            )],
        )
        .unwrap();
    raster.sample(&mut encoder, field.as_wgpu_view(), shot.as_wgpu_view());
    let index = device.wgpu_queue().submit([encoder.finish()]);
    job.submitted(&index).wait().unwrap();
    assert_eq!(
        device.gust_submissions(),
        counted,
        "the frame is the caller's one submission"
    );

    let written = texels(|x, y| before[(y * W + x) as usize] * 2.0 + x as f32);
    assert_eq!(
        bits1(&device.read_texture(&field).unwrap()),
        bits1(&written),
        "the kernel's texture"
    );
    let sampled: Vec<f32> = written.iter().map(|v| v + 1.0).collect();
    assert_eq!(
        bits1(&device.read_texture(&shot).unwrap()),
        bits1(&sampled),
        "the pass saw the kernel's output"
    );
}

/// Direction B on `R32Float`: the caller's pass renders into the texture, then a sampled-load kernel and a read-write
/// kernel read it, in the same frame.
#[test]
fn r32float_b_the_pass_renders_the_texture_and_kernels_read_it() {
    let device = device_logged("tex0 R32Float B");
    let field: GpuTexture2d<R32Float> = device.create_texture_2d(W, H, all_uses()).unwrap();
    let raster = Raster::new(&device, Kind::F1, false);
    let seen: GpuBuffer<f32> = zeros(&device, "seen");

    let read_bindings = [tex(&field, Access::ReadOnly), out_binding(&seen)];
    let rw_bindings = [tex(&field, Access::ReadWrite)];
    let counted = device.gust_submissions();
    let mut encoder = new_encoder(&device);
    raster.fill(&mut encoder, field.as_wgpu_view());
    let reads = device
        .encode_batch(
            &mut encoder,
            &[BufferDispatch::new_extent(
                &frame::read_f1::DESCRIPTOR,
                grid(),
                &read_bindings,
            )],
        )
        .unwrap();
    let doubles = device
        .encode_batch(
            &mut encoder,
            &[BufferDispatch::new_extent(
                &frame::double_f1::DESCRIPTOR,
                grid(),
                &rw_bindings,
            )],
        )
        .unwrap();
    let index = device.wgpu_queue().submit([encoder.finish()]);
    reads.submitted(&index).wait().unwrap();
    doubles.submitted(&index).wait().unwrap();
    assert_eq!(device.gust_submissions(), counted);

    let rendered = texels(|x, y| fill_f(x, y)[0]);
    assert_eq!(
        bits1(&device.read_typed_buffer(&seen).unwrap()),
        bits1(&rendered),
        "the sampled load saw the pass's output"
    );
    let doubled = texels(|x, y| fill_f(x, y)[0] * 2.0 + x as f32);
    assert_eq!(
        bits1(&device.read_texture(&field).unwrap()),
        bits1(&doubled),
        "the read-write kernel loaded the pass's output"
    );
}

// ---- Rgba32Float: write-only store, sampled load ----

#[test]
fn rgba32float_a_kernel_stores_the_texture_and_the_pass_samples_it() {
    let device = device_logged("tex0 Rgba32Float A");
    let field: GpuTexture2d<Rgba32Float> = device.create_texture_2d(W, H, all_uses()).unwrap();
    let shot: GpuTexture2d<Rgba32Float> =
        device.create_texture_2d(W, H, TextureUse::TARGET).unwrap();
    let raster = Raster::new(&device, Kind::F4, false);

    let bindings = [tex(&field, Access::ReadWrite)];
    let counted = device.gust_submissions();
    let mut encoder = new_encoder(&device);
    let job = device
        .encode_batch(
            &mut encoder,
            &[BufferDispatch::new_extent(
                &frame::write_f4::DESCRIPTOR,
                grid(),
                &bindings,
            )],
        )
        .unwrap();
    raster.sample(&mut encoder, field.as_wgpu_view(), shot.as_wgpu_view());
    let index = device.wgpu_queue().submit([encoder.finish()]);
    job.submitted(&index).wait().unwrap();
    assert_eq!(device.gust_submissions(), counted);

    let written = texels(written_f4);
    assert_eq!(
        bits4(&device.read_texture(&field).unwrap()),
        bits4(&quads(&written)),
        "the kernel's texture"
    );
    let sampled: Vec<[f32; 4]> = written.iter().map(|v| plus_one(*v)).collect();
    assert_eq!(
        bits4(&device.read_texture(&shot).unwrap()),
        bits4(&quads(&sampled)),
        "the pass saw the kernel's output, all four channels"
    );
}

#[test]
fn rgba32float_b_the_pass_renders_the_texture_and_a_kernel_loads_it() {
    let device = device_logged("tex0 Rgba32Float B");
    let field: GpuTexture2d<Rgba32Float> = device.create_texture_2d(W, H, all_uses()).unwrap();
    let raster = Raster::new(&device, Kind::F4, false);
    let seen: GpuBuffer<Vec4> = zeros(&device, "seen");

    let bindings = [tex(&field, Access::ReadOnly), out_binding(&seen)];
    let counted = device.gust_submissions();
    let mut encoder = new_encoder(&device);
    raster.fill(&mut encoder, field.as_wgpu_view());
    let job = device
        .encode_batch(
            &mut encoder,
            &[BufferDispatch::new_extent(
                &frame::read_f4::DESCRIPTOR,
                grid(),
                &bindings,
            )],
        )
        .unwrap();
    let index = device.wgpu_queue().submit([encoder.finish()]);
    job.submitted(&index).wait().unwrap();
    assert_eq!(device.gust_submissions(), counted);

    assert_eq!(
        bits4(&device.read_typed_buffer(&seen).unwrap()),
        bits4(&quads(&texels(fill_f))),
        "the sampled load saw the pass's output, all four channels"
    );
}

// ---- R32Uint: the index grid ----

#[test]
fn r32uint_a_kernel_writes_the_index_grid_and_the_pass_samples_it() {
    let device = device_logged("tex0 R32Uint A");
    let grid_texture: GpuTexture2d<R32Uint> = device.create_texture_2d(W, H, all_uses()).unwrap();
    let shot: GpuTexture2d<R32Uint> = device.create_texture_2d(W, H, TextureUse::TARGET).unwrap();
    let raster = Raster::new(&device, Kind::U1, false);
    let seen: GpuBuffer<u32> = zeros(&device, "seen");

    let bindings = [tex(&grid_texture, Access::ReadWrite)];
    let read_bindings = [tex(&grid_texture, Access::ReadOnly), out_binding(&seen)];
    let counted = device.gust_submissions();
    let mut encoder = new_encoder(&device);
    let job = device
        .encode_batch(
            &mut encoder,
            &[BufferDispatch::new_extent(
                &frame::write_u1::DESCRIPTOR,
                grid(),
                &bindings,
            )],
        )
        .unwrap();
    raster.sample(
        &mut encoder,
        grid_texture.as_wgpu_view(),
        shot.as_wgpu_view(),
    );
    raster.fill(&mut encoder, grid_texture.as_wgpu_view());
    let second = device
        .encode_batch(
            &mut encoder,
            &[BufferDispatch::new_extent(
                &frame::read_u1::DESCRIPTOR,
                grid(),
                &read_bindings,
            )],
        )
        .unwrap();
    let index = device.wgpu_queue().submit([encoder.finish()]);
    job.submitted(&index).wait().unwrap();
    second.submitted(&index).wait().unwrap();
    assert_eq!(device.gust_submissions(), counted);

    let written = texels(|x, y| x + 100 * y + 7);
    assert_eq!(
        device.read_typed_buffer(&seen).unwrap(),
        texels(|x, y| fill_u(x, y)[0]),
        "the second stage saw the pass's output, not the kernel's index grid"
    );
    assert_eq!(
        device.read_texture(&grid_texture).unwrap(),
        texels(|x, y| fill_u(x, y)[0]),
        "the texture ends as the pass left it"
    );
    let sampled: Vec<u32> = written.iter().map(|v| v + 1).collect();
    assert_eq!(
        device.read_texture(&shot).unwrap(),
        sampled,
        "the pass saw the kernel's index grid"
    );
}

#[test]
fn r32uint_b_the_pass_renders_the_index_grid_and_a_kernel_reads_it() {
    let device = device_logged("tex0 R32Uint B");
    let grid_texture: GpuTexture2d<R32Uint> = device.create_texture_2d(W, H, all_uses()).unwrap();
    let raster = Raster::new(&device, Kind::U1, false);
    let seen: GpuBuffer<u32> = zeros(&device, "seen");

    let bindings = [tex(&grid_texture, Access::ReadOnly), out_binding(&seen)];
    let counted = device.gust_submissions();
    let mut encoder = new_encoder(&device);
    raster.fill(&mut encoder, grid_texture.as_wgpu_view());
    let job = device
        .encode_batch(
            &mut encoder,
            &[BufferDispatch::new_extent(
                &frame::read_u1::DESCRIPTOR,
                grid(),
                &bindings,
            )],
        )
        .unwrap();
    let index = device.wgpu_queue().submit([encoder.finish()]);
    job.submitted(&index).wait().unwrap();
    assert_eq!(device.gust_submissions(), counted);

    let rendered = texels(|x, y| fill_u(x, y)[0]);
    assert_eq!(device.read_typed_buffer(&seen).unwrap(), rendered);
}

// ---- the order contract ----

/// One texture in all three roles, in one frame: a kernel stores it, a pass samples it, a second pass renders into it,
/// a kernel loads it. The first stage's output is what the pass sampled; the second stage sees the second pass's
/// output and not the first stage's.
#[test]
fn the_order_contract_gust_stage_raw_pass_gust_stage_through_encode_batch() {
    let device = device_logged("tex0 order encode_batch");
    let field: GpuTexture2d<Rgba32Float> = device.create_texture_2d(W, H, all_uses()).unwrap();
    let shot: GpuTexture2d<Rgba32Float> =
        device.create_texture_2d(W, H, TextureUse::TARGET).unwrap();
    let raster = Raster::new(&device, Kind::F4, false);
    let seen: GpuBuffer<Vec4> = zeros(&device, "seen");

    let first_bindings = [tex(&field, Access::ReadWrite)];
    let second_bindings = [tex(&field, Access::ReadOnly), out_binding(&seen)];
    let counted = device.gust_submissions();
    let mut encoder = new_encoder(&device);
    let first = device
        .encode_batch(
            &mut encoder,
            &[BufferDispatch::new_extent(
                &frame::write_f4::DESCRIPTOR,
                grid(),
                &first_bindings,
            )],
        )
        .unwrap();
    raster.sample(&mut encoder, field.as_wgpu_view(), shot.as_wgpu_view());
    raster.fill(&mut encoder, field.as_wgpu_view());
    let second = device
        .encode_batch(
            &mut encoder,
            &[BufferDispatch::new_extent(
                &frame::read_f4::DESCRIPTOR,
                grid(),
                &second_bindings,
            )],
        )
        .unwrap();
    let index = device.wgpu_queue().submit([encoder.finish()]);
    first.submitted(&index).wait().unwrap();
    second.submitted(&index).wait().unwrap();
    assert_eq!(
        device.gust_submissions(),
        counted,
        "two GUST stages and a raw pass: one caller submission, none of GUST's"
    );

    let stage_one: Vec<[f32; 4]> = texels(|x, y| plus_one(written_f4(x, y)));
    assert_eq!(
        bits4(&device.read_texture(&shot).unwrap()),
        bits4(&quads(&stage_one)),
        "the first stage's output is what the pass sampled"
    );
    assert_eq!(
        bits4(&device.read_typed_buffer(&seen).unwrap()),
        bits4(&quads(&texels(fill_f))),
        "the second stage saw the pass's output"
    );
    assert_eq!(
        bits4(&device.read_texture(&field).unwrap()),
        bits4(&quads(&texels(fill_f))),
        "the texture ends as the pass left it"
    );
}

/// The same frame over prepared batches (`prepare_batch`, `encode_prepared` on both sides of the pass), recorded twice
/// from one preparation with the host rewriting nothing in between: the second frame gives the same result.
#[test]
fn the_order_contract_holds_through_encode_prepared() {
    let device = device_logged("tex0 order encode_prepared");
    let field: GpuTexture2d<Rgba32Float> = device.create_texture_2d(W, H, all_uses()).unwrap();
    let shot: GpuTexture2d<Rgba32Float> =
        device.create_texture_2d(W, H, TextureUse::TARGET).unwrap();
    let raster = Raster::new(&device, Kind::F4, false);
    let seen: GpuBuffer<Vec4> = zeros(&device, "seen");

    let first_bindings = [tex(&field, Access::ReadWrite)];
    let second_bindings = [tex(&field, Access::ReadOnly), out_binding(&seen)];
    let first = device
        .prepare_batch(&[BufferDispatch::new_extent(
            &frame::write_f4::DESCRIPTOR,
            grid(),
            &first_bindings,
        )])
        .unwrap();
    let second = device
        .prepare_batch(&[BufferDispatch::new_extent(
            &frame::read_f4::DESCRIPTOR,
            grid(),
            &second_bindings,
        )])
        .unwrap();

    for frame_number in 0..2 {
        let counted = device.gust_submissions();
        let mut encoder = new_encoder(&device);
        let job_one = device.encode_prepared(&mut encoder, &first).unwrap();
        raster.sample(&mut encoder, field.as_wgpu_view(), shot.as_wgpu_view());
        raster.fill(&mut encoder, field.as_wgpu_view());
        let job_two = device.encode_prepared(&mut encoder, &second).unwrap();
        let index = device.wgpu_queue().submit([encoder.finish()]);
        job_one.submitted(&index).wait().unwrap();
        job_two.submitted(&index).wait().unwrap();
        assert_eq!(device.gust_submissions(), counted, "frame {frame_number}");

        let stage_one: Vec<[f32; 4]> = texels(|x, y| plus_one(written_f4(x, y)));
        assert_eq!(
            bits4(&device.read_texture(&shot).unwrap()),
            bits4(&quads(&stage_one)),
            "frame {frame_number}: what the pass sampled"
        );
        assert_eq!(
            bits4(&device.read_typed_buffer(&seen).unwrap()),
            bits4(&quads(&texels(fill_f))),
            "frame {frame_number}: what the second stage saw"
        );
    }
}

/// The same frame through `encode_dispatch_indirect` on both sides of the pass. The caller wrote the arguments buffer
/// (three entries: a decoy of one workgroup, then two of 3 x 1 x 1 workgroups of 8 x 8, which cover the 19 x 7
/// grid; the stages read the entries at bytes 12 and 24, so an offset ignored leaves a partial grid). The first
/// stage stores the texture, the pass samples it and then renders into it, the second stage loads it.
#[test]
fn the_order_contract_holds_through_encode_dispatch_indirect() {
    let device = device_logged("tex0 order encode_dispatch_indirect");
    let field: GpuTexture2d<Rgba32Float> = device.create_texture_2d(W, H, all_uses()).unwrap();
    let shot: GpuTexture2d<Rgba32Float> =
        device.create_texture_2d(W, H, TextureUse::TARGET).unwrap();
    let raster = Raster::new(&device, Kind::F4, false);
    let seen: GpuBuffer<Vec4> = zeros(&device, "seen");
    let args = device
        .create_indirect_buffer(
            "args",
            &[
                frame::DispatchArgs { x: 1, y: 1, z: 1 },
                frame::DispatchArgs { x: 3, y: 1, z: 1 },
                frame::DispatchArgs { x: 3, y: 1, z: 1 },
            ],
        )
        .unwrap();

    let first_bindings = [tex(&field, Access::ReadWrite)];
    let second_bindings = [tex(&field, Access::ReadOnly), out_binding(&seen)];
    let counted = device.gust_submissions();
    let mut encoder = new_encoder(&device);
    let first = device
        .encode_dispatch_indirect(
            &mut encoder,
            &BufferDispatch::new(&frame::write_f4::DESCRIPTOR, 1, &first_bindings),
            &args,
            12,
        )
        .unwrap();
    raster.sample(&mut encoder, field.as_wgpu_view(), shot.as_wgpu_view());
    raster.fill(&mut encoder, field.as_wgpu_view());
    let second = device
        .encode_dispatch_indirect(
            &mut encoder,
            &BufferDispatch::new(&frame::read_f4::DESCRIPTOR, 1, &second_bindings),
            &args,
            24,
        )
        .unwrap();
    let index = device.wgpu_queue().submit([encoder.finish()]);
    first.submitted(&index).wait().unwrap();
    second.submitted(&index).wait().unwrap();
    assert_eq!(
        device.gust_submissions(),
        counted,
        "two indirect GUST stages and a raw pass: one caller submission, none of GUST's"
    );

    let stage_one: Vec<[f32; 4]> = texels(|x, y| plus_one(written_f4(x, y)));
    assert_eq!(
        bits4(&device.read_texture(&shot).unwrap()),
        bits4(&quads(&stage_one)),
        "the first indirect stage's output is what the pass sampled"
    );
    assert_eq!(
        bits4(&device.read_typed_buffer(&seen).unwrap()),
        bits4(&quads(&texels(fill_f))),
        "the second indirect stage saw the pass's output"
    );
    assert_eq!(
        bits4(&device.read_texture(&field).unwrap()),
        bits4(&quads(&texels(fill_f))),
        "the texture ends as the pass left it"
    );
}

// ---- the other launch paths of a texture kernel ----

/// A texture kernel through `encode_batch`, through `prepare_batch` and `encode_prepared` (a host write between two
/// recordings is seen by the second), and through `submit_batch_read`, all on one resident texture.
#[test]
fn a_texture_kernel_runs_through_encode_batch_encode_prepared_and_submit_batch_read() {
    let device = device_logged("tex0 launch paths");
    let field: GpuTexture2d<Rgba32Float> = device.create_texture_2d(W, H, all_uses()).unwrap();
    let first = texels(fill_f);
    let second = texels(|x, y| plus_one(written_f4(x, y)));
    device.write_texture(&field, &quads(&first)).unwrap();
    let seen: GpuBuffer<Vec4> = zeros(&device, "seen");
    let bindings = [tex(&field, Access::ReadOnly), out_binding(&seen)];
    let dispatch = BufferDispatch::new_extent(&frame::read_f4::DESCRIPTOR, grid(), &bindings);
    let reset = |buffer: &GpuBuffer<Vec4>| {
        device
            .write_typed_buffer(buffer, &vec![Vec4::default(); COUNT as usize])
            .unwrap();
    };

    // encode_batch
    let mut encoder = new_encoder(&device);
    let job = device.encode_batch(&mut encoder, &[dispatch]).unwrap();
    let index = device.wgpu_queue().submit([encoder.finish()]);
    job.submitted(&index).wait().unwrap();
    assert_eq!(
        bits4(&device.read_typed_buffer(&seen).unwrap()),
        bits4(&quads(&first)),
        "encode_batch"
    );

    // prepare_batch, recorded before and after a host write to the texture
    reset(&seen);
    let prepared = device.prepare_batch(&[dispatch]).unwrap();
    let mut encoder = new_encoder(&device);
    let job = device.encode_prepared(&mut encoder, &prepared).unwrap();
    let index = device.wgpu_queue().submit([encoder.finish()]);
    job.submitted(&index).wait().unwrap();
    assert_eq!(
        bits4(&device.read_typed_buffer(&seen).unwrap()),
        bits4(&quads(&first)),
        "encode_prepared, first recording"
    );
    device.write_texture(&field, &quads(&second)).unwrap();
    reset(&seen);
    let mut encoder = new_encoder(&device);
    let job = device.encode_prepared(&mut encoder, &prepared).unwrap();
    let index = device.wgpu_queue().submit([encoder.finish()]);
    job.submitted(&index).wait().unwrap();
    assert_eq!(
        bits4(&device.read_typed_buffer(&seen).unwrap()),
        bits4(&quads(&second)),
        "encode_prepared, second recording sees the host write"
    );

    // submit_batch_read: dispatch and read-back in one submission
    reset(&seen);
    let before = device.gust_submissions();
    let pending = device.submit_batch_read(&[dispatch], &[], &seen).unwrap();
    assert_eq!(
        device.gust_submissions() - before,
        1,
        "submit_batch_read is one GUST submission"
    );
    assert_eq!(
        bits4(&pending.wait(&device).unwrap()),
        bits4(&quads(&second)),
        "submit_batch_read"
    );
}

// ---- resident textures across frames ----

/// The same two textures over six frames, created once: a resident read-write field that a kernel advances, and a
/// resident target that the pass fills from it. Each frame is one encoder and one submission of the caller's.
#[test]
fn resident_textures_serve_frame_after_frame() {
    const FRAMES: u32 = 6;
    let device = device_logged("tex0 resident");
    let field: GpuTexture2d<R32Float> = device.create_texture_2d(W, H, all_uses()).unwrap();
    let shot: GpuTexture2d<R32Float> = device.create_texture_2d(W, H, TextureUse::TARGET).unwrap();
    let raster = Raster::new(&device, Kind::F1, false);
    let mut model = texels(|x, y| ((x * 3 + y) % 11) as f32);
    device.write_texture(&field, &model).unwrap();
    let bindings = [tex(&field, Access::ReadWrite)];
    let prepared = device
        .prepare_batch(&[BufferDispatch::new_extent(
            &frame::double_f1::DESCRIPTOR,
            grid(),
            &bindings,
        )])
        .unwrap();

    for frame_number in 0..FRAMES {
        let counted = device.gust_submissions();
        let mut encoder = new_encoder(&device);
        let job = device.encode_prepared(&mut encoder, &prepared).unwrap();
        raster.sample(&mut encoder, field.as_wgpu_view(), shot.as_wgpu_view());
        let index = device.wgpu_queue().submit([encoder.finish()]);
        job.submitted(&index).wait().unwrap();
        assert_eq!(device.gust_submissions(), counted, "frame {frame_number}");

        model = texels(|x, y| model[(y * W + x) as usize] * 2.0 + x as f32);
        assert_eq!(
            bits1(&device.read_texture(&field).unwrap()),
            bits1(&model),
            "frame {frame_number}: the field"
        );
        let drawn: Vec<f32> = model.iter().map(|v| v + 1.0).collect();
        assert_eq!(
            bits1(&device.read_texture(&shot).unwrap()),
            bits1(&drawn),
            "frame {frame_number}: the target"
        );
    }
}

// ---- a blended R32Float target read by a kernel ----

/// A device the caller opened with `FLOAT32_BLENDABLE` and GUST adopted. A software adapter without the feature skips
/// (`None`, printed); a hardware adapter without it fails the test. It opens its own device with the default options, so
/// it ignores `GUST_TEST_SHADER_CHECKS`, which `common::device()` honours.
fn blendable_device() -> Option<HeadlessDevice> {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::VULKAN;
    let instance = wgpu::Instance::new(descriptor);
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .expect("a Vulkan adapter is required; this test must not silently skip");
    let info = adapter.get_info();
    if !adapter
        .features()
        .contains(wgpu::Features::FLOAT32_BLENDABLE)
    {
        assert_eq!(
            info.device_type,
            wgpu::DeviceType::Cpu,
            "hardware adapter {} does not offer FLOAT32_BLENDABLE; the blended R32Float test must not skip on hardware",
            info.name
        );
        println!(
            "SKIPPED (blended R32Float test): software adapter {} lacks FLOAT32_BLENDABLE; nothing was tested",
            info.name
        );
        return None;
    }
    let options = DeviceOptions::default().with_backends(wgpu::Backends::VULKAN);
    let request = options
        .device_request(&adapter)
        .expect("the adapter offers the requested capabilities");
    let features = request.features | wgpu::Features::FLOAT32_BLENDABLE;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("tex0 caller device"),
        required_features: features,
        required_limits: request.limits,
        ..Default::default()
    }))
    .expect("the adapter opens a device with FLOAT32_BLENDABLE");
    let adopted = HeadlessDevice::adopt(&adapter, device, queue, options.capabilities)
        .expect("GUST adopts the device");
    println!(
        "blend test adapter: {} backend: {:?}; device features: {:?}",
        info.name,
        info.backend,
        adopted.wgpu_device().features()
    );
    Some(adopted)
}

/// A kernel stores a base into an `R32Float` texture, the caller's pass blends three additive draws onto it
/// (`LoadOp::Load`, blend One + One), a kernel loads the result, all in one frame. Every value is a multiple of 1/8
/// below 2^20, so the sum is exact in any order.
#[test]
fn an_additively_blended_r32float_target_is_read_by_a_kernel_in_the_same_frame() {
    let Some(device) = blendable_device() else {
        return;
    };
    assert!(
        device
            .wgpu_device()
            .features()
            .contains(wgpu::Features::FLOAT32_BLENDABLE)
    );
    let field: GpuTexture2d<R32Float> = device.create_texture_2d(W, H, all_uses()).unwrap();
    let raster = Raster::new(&device, Kind::F1, true);
    let seen: GpuBuffer<f32> = zeros(&device, "seen");

    let write = [tex(&field, Access::ReadWrite)];
    let read = [tex(&field, Access::ReadOnly), out_binding(&seen)];
    let counted = device.gust_submissions();
    let mut encoder = new_encoder(&device);
    let base = device
        .encode_batch(
            &mut encoder,
            &[BufferDispatch::new_extent(
                &frame::base_f1::DESCRIPTOR,
                grid(),
                &write,
            )],
        )
        .unwrap();
    raster.add(&mut encoder, field.as_wgpu_view(), 3);
    let reads = device
        .encode_batch(
            &mut encoder,
            &[BufferDispatch::new_extent(
                &frame::read_f1::DESCRIPTOR,
                grid(),
                &read,
            )],
        )
        .unwrap();
    let index = device.wgpu_queue().submit([encoder.finish()]);
    base.submitted(&index).wait().unwrap();
    reads.submitted(&index).wait().unwrap();
    assert_eq!(device.gust_submissions(), counted);

    let expected = texels(|x, y| {
        let mut value = x as f32 + 10.0 * y as f32;
        let draw = x as f32 * 0.25 + 0.125;
        for _ in 0..3 {
            value += draw;
        }
        value
    });
    let got = device.read_typed_buffer(&seen).unwrap();
    println!(
        "blended R32Float: texel (3, 2) read {} (base 23, three draws of 0.875 each, expected {})",
        got[(2 * W + 3) as usize],
        expected[(2 * W + 3) as usize]
    );
    assert_eq!(bits1(&got), bits1(&expected), "the kernel read the blend");
    assert_eq!(
        bits1(&device.read_texture(&field).unwrap()),
        bits1(&expected),
        "the texture holds the blend"
    );
}

// ---- a ping-pong pair through prepare_batch and PairedBatch ----

/// Two `Rgba32Float` textures swap each step through a `PairedBatch`; the caller's pass samples the newest one in place
/// after every step (one target per step). Five steps go into one encoder and one submission, three more through
/// `PairedBatch::submit`. Every step is compared with a host loop.
#[test]
fn a_ping_pong_pair_of_textures_steps_through_a_paired_batch_and_is_drawn_in_place() {
    const ENCODED: usize = 5;
    const SUBMITTED: usize = 3;
    let device = device_logged("tex0 ping-pong");
    let seed = texels(|x, y| [x as f32, y as f32, 1.0 + (x + y) as f32 * 0.5, 1.0]);
    let a: GpuTexture2d<Rgba32Float> = device.create_texture_2d(W, H, all_uses()).unwrap();
    let b: GpuTexture2d<Rgba32Float> = device.create_texture_2d(W, H, all_uses()).unwrap();
    device.write_texture(&a, &quads(&seed)).unwrap();
    device
        .write_texture(&b, &quads(&texels(|_, _| [0.0; 4])))
        .unwrap();
    let mut pair = DoubleBuffer::new(a, b);
    let batch = PairedBatch::new(&device, &pair, |read, write| {
        let bindings = [tex(read, Access::ReadOnly), tex(write, Access::ReadWrite)];
        device.prepare_batch(&[BufferDispatch::new_extent(
            &frame::step_f4::DESCRIPTOR,
            grid(),
            &bindings,
        )])
    })
    .unwrap();
    let raster = Raster::new(&device, Kind::F4, false);
    let shots: Vec<GpuTexture2d<Rgba32Float>> = (0..ENCODED)
        .map(|_| device.create_texture_2d(W, H, TextureUse::TARGET).unwrap())
        .collect();

    let counted = device.gust_submissions();
    let mut encoder = new_encoder(&device);
    let mut jobs = Vec::new();
    for shot in &shots {
        jobs.push(batch.encode(&device, &mut encoder, &mut pair).unwrap());
        raster.sample(
            &mut encoder,
            pair.read().as_wgpu_view(),
            shot.as_wgpu_view(),
        );
    }
    let index = device.wgpu_queue().submit([encoder.finish()]);
    for job in jobs {
        job.submitted(&index).wait().unwrap();
    }
    assert_eq!(
        device.gust_submissions(),
        counted,
        "five steps and five passes: one caller submission, none of GUST's"
    );
    assert_eq!(pair.steps(), ENCODED as u64);

    let mut model = seed;
    for (step, shot) in shots.iter().enumerate() {
        model = host_step(&model);
        let drawn: Vec<[f32; 4]> = model.iter().map(|v| plus_one(*v)).collect();
        assert_eq!(
            bits4(&device.read_texture(shot).unwrap()),
            bits4(&quads(&drawn)),
            "step {step}: the pass drew the newest texture in place"
        );
    }
    assert_eq!(
        bits4(&device.read_texture(pair.read()).unwrap()),
        bits4(&quads(&model)),
        "after the encoded steps"
    );

    let counted = device.gust_submissions();
    for _ in 0..SUBMITTED {
        batch.submit(&device, &mut pair).unwrap().wait().unwrap();
        model = host_step(&model);
    }
    assert_eq!(
        device.gust_submissions() - counted,
        SUBMITTED as u64,
        "each PairedBatch::submit is one GUST submission"
    );
    assert_eq!(pair.steps(), (ENCODED + SUBMITTED) as u64);
    assert_eq!(
        bits4(&device.read_texture(pair.read()).unwrap()),
        bits4(&quads(&model)),
        "after the submitted steps"
    );
}
