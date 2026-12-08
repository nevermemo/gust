//! The texture formats `Rg16Float` and `R16Uint` on the GPU (slice m15.fmt16b, M15 item 2; Gpu tier, RTX 5090).
//!
//! Both formats are sampled and render targets only: wgpu's guaranteed table gives them no storage use, so a kernel
//! cannot write either on core WebGPU. Every comparison is exact (bit for bit) against a host loop over the same
//! inputs, and the twin is compared in addition wherever the twin has the operation. The expectation is always worked on the host from the inputs (D22).
//!
//! - `Rg16Float`: a host write and readback, blocking and asynchronous, of the edge set of `f16` (negative zero, the
//!   smallest and largest subnormal, the smallest normal, the largest finite value, both infinities); a kernel `load`
//!   through a sampled view; a nearest `sample`. `R16Uint`: a host write and readback of 0, 1, 255, 256, 65534 and
//!   65535, and a kernel `load` through a sampled view. An integer texture is never filtered and has no `sample`.
//! - A value above 65535 is outside the `R16Uint` domain: the host write keeps the low 16 bits, on the GPU texture and
//!   on the twin alike (D39).
//! - A render pass clears a target of each format, and a render pass renders a function of the pixel into it; a kernel
//!   reads what the pass rendered.
//! - The uses: no storage use on either format (`Error::TextureUse` on the GPU and on the twin), and a kernel storage
//!   parameter of either is refused before the Slang compiler runs and before a pipeline is built. The macro's own
//!   refusal (GUST-E0731) is tested in `gust-macros`.
//!
//! NaN payloads are not tested on the GPU (the twin's rule is in `gust::texture` unit tests, and a GPU NaN payload is
//! outside the exact contract, D39).
#![cfg_attr(not(target_arch = "wasm32"), allow(clippy::disallowed_methods))]

mod common;

use common::{assert_cold, device, drive};

use gust::{
    Access, Kernel, KernelDescriptor, ParameterDescriptor, ParameterKind, ResourceLayout,
    TextureAccess, TextureDimension, TextureLayout, TextureUse,
    cpu::CpuDevice,
    math::Vec2,
    texture::{Address, Filter, Format, R16Uint, Rg16Float, SampleClass, SamplerOptions},
};
use gust_wgpu::{Error, GpuBufferAccess, GpuTexture2d, HeadlessDevice, wgpu};

const WIDTH: u32 = 67;
const HEIGHT: u32 = 3;
const COUNT: u32 = WIDTH * HEIGHT;

#[gust::gpu_module]
mod sixteen {
    /// `load` of the texel `(i % 67, i / 67)` of a two-channel half-float texture into a buffer.
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn read_pairs(
        id: SV_DispatchThreadID,
        src: Texture2D<Vec2>,
        mut out: RWStructuredBuffer<Vec2>,
    ) {
        let i = id.x;
        if i < out.len() {
            out[i] = src.load(i % 67u32, i / 67u32);
        }
    }

    /// Nearest `sample` at the centre of the texel `(i % 67, i / 67)`.
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn sample_pairs(
        id: SV_DispatchThreadID,
        src: Texture2D<Vec2>,
        filter: Sampler,
        mut out: RWStructuredBuffer<Vec2>,
    ) {
        let i = id.x;
        if i < out.len() {
            let u = ((i % 67u32) as f32 + 0.5f32) / 67.0f32;
            let v = ((i / 67u32) as f32 + 0.5f32) / 3.0f32;
            out[i] = src.sample(filter, u, v);
        }
    }

    /// `load` of the texel `(i % 67, i / 67)` of a 16-bit unsigned texture into a buffer.
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn read_words(
        id: SV_DispatchThreadID,
        src: Texture2D<u32>,
        mut out: RWStructuredBuffer<u32>,
    ) {
        let i = id.x;
        if i < out.len() {
            out[i] = src.load(i % 67u32, i / 67u32);
        }
    }
}

/// Values `f16` holds exactly: multiples of 1/16 below 2^10.
fn representable(index: u32) -> f32 {
    ((index * 37) % 1000) as f32 / 16.0 - 30.0
}

/// The edge values of `f16`, all exactly representable.
fn edges() -> [f32; 8] {
    [
        -0.0,
        2.0_f32.powi(-24),
        1023.0 * 2.0_f32.powi(-24),
        2.0_f32.powi(-14),
        65504.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
    ]
}

fn pairs() -> Vec<Vec2> {
    (0..COUNT)
        .map(|i| Vec2::new(representable(i), -representable(i + 1)))
        .collect()
}

/// [`pairs`] with the edge values, rotated, in the first texels.
fn edge_pairs() -> Vec<Vec2> {
    let mut texels = pairs();
    let edges = edges();
    for (i, texel) in texels.iter_mut().take(8).enumerate() {
        *texel = Vec2::new(edges[i], edges[(i + 1) % 8]);
    }
    texels
}

fn pair_bits(values: &[Vec2]) -> Vec<u32> {
    values
        .iter()
        .flat_map(|v| [v.x, v.y].map(f32::to_bits))
        .collect()
}

/// 16-bit unsigned texels: the set the brief names first, then a spread inside the domain.
fn words() -> Vec<u32> {
    let mut texels: Vec<u32> = (0..COUNT).map(|i| (i * 7919 + 13) & 0xffff).collect();
    texels[..6].copy_from_slice(&[0, 1, 255, 256, 65534, 65535]);
    texels
}

#[track_caller]
fn same_bits(label: &str, got: &[u32], want: &[u32]) {
    assert_eq!(got.len(), want.len(), "{label}: length");
    let differing: Vec<String> = got
        .iter()
        .zip(want)
        .enumerate()
        .filter(|(_, (got, want))| got != want)
        .take(16)
        .map(|(index, (got, want))| format!("word {index}: got {got:#010x}, want {want:#010x}"))
        .collect();
    assert!(differing.is_empty(), "{label}: {}", differing.join("; "));
}

/// `Rg16Float`: the edge set written by the host reads back bit for bit, blocking and asynchronous, on the GPU and the
/// twin.
#[test]
fn rg16_float_host_write_and_readback_are_exact() {
    let device = device();
    let cpu = CpuDevice::new();
    let written = edge_pairs();
    let texture: GpuTexture2d<Rg16Float> = device
        .create_texture_2d(WIDTH, HEIGHT, TextureUse::SAMPLED)
        .unwrap();
    assert_eq!(texture.format(), Format::Rg16Float);
    device.write_texture(&texture, &written).unwrap();
    same_bits(
        "GPU blocking",
        &pair_bits(&device.read_texture(&texture).unwrap()),
        &pair_bits(&written),
    );
    same_bits(
        "GPU asynchronous",
        &pair_bits(&drive(device.read_texture_async(&texture)).unwrap()),
        &pair_bits(&written),
    );
    let twin = cpu
        .texture_2d::<Rg16Float>(WIDTH, HEIGHT, TextureUse::SAMPLED)
        .unwrap();
    twin.write(&written).unwrap();
    same_bits("twin", &pair_bits(&twin.read()), &pair_bits(&written));
}

/// `Rg16Float`: a value `f16` cannot hold is stored as its nearest `f16`, the form the twin keeps.
#[test]
fn rg16_float_rounds_a_value_f16_cannot_hold() {
    let device = device();
    let cpu = CpuDevice::new();
    let given = [
        Vec2::new(0.1, 1.0 + 2.0_f32.powi(-11)),
        Vec2::new(1.0e6, -0.0),
        Vec2::new(-2.7, 65504.0),
    ];
    let expected = [
        Vec2::new(0.099_975_586, 1.0),
        Vec2::new(f32::INFINITY, -0.0),
        Vec2::new(-2.699_218_8, 65504.0),
    ];
    let usage = TextureUse::SAMPLED;
    let gpu: GpuTexture2d<Rg16Float> = device.create_texture_2d(3, 1, usage).unwrap();
    device.write_texture(&gpu, &given).unwrap();
    same_bits(
        "GPU",
        &pair_bits(&device.read_texture(&gpu).unwrap()),
        &pair_bits(&expected),
    );
    let twin = cpu.texture_2d::<Rg16Float>(3, 1, usage).unwrap();
    twin.write(&given).unwrap();
    same_bits("twin", &pair_bits(&twin.read()), &pair_bits(&expected));
}

/// `Rg16Float`: a kernel `load` through a sampled view reads each texel, the edge set included, and a nearest `sample`
/// at a texel centre reads the same texel; the GPU, the twin and the host agree bit for bit.
#[test]
fn rg16_float_kernel_load_and_nearest_sample_read_the_texel() {
    let device = device();
    let cpu = CpuDevice::new();
    let usage = TextureUse::SAMPLED;
    let options = SamplerOptions::new(Filter::Nearest, Address::ClampToEdge);
    let zero = vec![Vec2::default(); COUNT as usize];

    let edge = edge_pairs();
    let gpu: GpuTexture2d<Rg16Float> = device.create_texture_2d(WIDTH, HEIGHT, usage).unwrap();
    device.write_texture(&gpu, &edge).unwrap();
    let out = device.create_typed_buffer("pairs", &zero, GpuBufferAccess::ReadWrite);
    sixteen::read_pairs::dispatch(&device, COUNT, &gpu, &out).expect("the GPU refused the loads");
    same_bits(
        "GPU load",
        &pair_bits(&device.read_typed_buffer(&out).unwrap()),
        &pair_bits(&edge),
    );
    let twin = cpu.texture_2d::<Rg16Float>(WIDTH, HEIGHT, usage).unwrap();
    twin.write(&edge).unwrap();
    let twin_out = cpu.buffer(&zero);
    sixteen::read_pairs::dispatch(&cpu, COUNT, &twin, &twin_out).expect("the twin refused");
    same_bits("twin load", &pair_bits(&twin_out.read()), &pair_bits(&edge));

    let plain = pairs();
    let gpu: GpuTexture2d<Rg16Float> = device.create_texture_2d(WIDTH, HEIGHT, usage).unwrap();
    device.write_texture(&gpu, &plain).unwrap();
    let sampler = device.create_sampler(options).unwrap();
    let out = device.create_typed_buffer("sampled", &zero, GpuBufferAccess::ReadWrite);
    sixteen::sample_pairs::dispatch(&device, COUNT, &gpu, &sampler, &out)
        .expect("the GPU refused the sampling");
    same_bits(
        "GPU sample",
        &pair_bits(&device.read_typed_buffer(&out).unwrap()),
        &pair_bits(&plain),
    );
    let twin = cpu.texture_2d::<Rg16Float>(WIDTH, HEIGHT, usage).unwrap();
    twin.write(&plain).unwrap();
    let twin_sampler = cpu.sampler(options);
    let twin_out = cpu.buffer(&zero);
    sixteen::sample_pairs::dispatch(&cpu, COUNT, &twin, &twin_sampler, &twin_out)
        .expect("the twin refused the sampling");
    same_bits(
        "twin sample",
        &pair_bits(&twin_out.read()),
        &pair_bits(&plain),
    );
}

/// `R16Uint`: 0, 1, 255, 256, 65534 and 65535 and a spread of words written by the host read back exactly, blocking and
/// asynchronous, on the GPU and the twin.
#[test]
fn r16_uint_host_write_and_readback_are_exact() {
    let device = device();
    let cpu = CpuDevice::new();
    let written = words();
    let texture: GpuTexture2d<R16Uint> = device
        .create_texture_2d(WIDTH, HEIGHT, TextureUse::SAMPLED)
        .unwrap();
    assert_eq!(texture.format(), Format::R16Uint);
    device.write_texture(&texture, &written).unwrap();
    assert_eq!(
        device.read_texture(&texture).unwrap(),
        written,
        "GPU blocking"
    );
    assert_eq!(
        drive(device.read_texture_async(&texture)).unwrap(),
        written,
        "GPU asynchronous"
    );
    let twin = cpu
        .texture_2d::<R16Uint>(WIDTH, HEIGHT, TextureUse::SAMPLED)
        .unwrap();
    twin.write(&written).unwrap();
    assert_eq!(twin.read(), written, "twin");
}

/// `R16Uint`: a value above 65535 is outside the domain; the host write keeps the low 16 bits on the GPU texture and on
/// the twin alike.
#[test]
fn r16_uint_keeps_the_low_sixteen_bits_of_a_larger_value() {
    let device = device();
    let cpu = CpuDevice::new();
    let given = [65535, 65536, 65537, 0x0001_ffff, 0x1234_5678, u32::MAX];
    let expected = [65535, 0, 1, 0xffff, 0x5678, 0xffff];
    let usage = TextureUse::SAMPLED;
    let gpu: GpuTexture2d<R16Uint> = device.create_texture_2d(6, 1, usage).unwrap();
    device.write_texture(&gpu, &given).unwrap();
    assert_eq!(device.read_texture(&gpu).unwrap(), expected, "GPU");
    let twin = cpu.texture_2d::<R16Uint>(6, 1, usage).unwrap();
    twin.write(&given).unwrap();
    assert_eq!(twin.read(), expected, "twin");
}

/// `R16Uint`: a kernel `load` through a sampled view reads each texel; the GPU, the twin and the host agree.
#[test]
fn r16_uint_kernel_load_reads_the_texel() {
    let device = device();
    let cpu = CpuDevice::new();
    let usage = TextureUse::SAMPLED;
    let written = words();
    let zero = vec![0_u32; COUNT as usize];
    let gpu: GpuTexture2d<R16Uint> = device.create_texture_2d(WIDTH, HEIGHT, usage).unwrap();
    device.write_texture(&gpu, &written).unwrap();
    let out = device.create_typed_buffer("words", &zero, GpuBufferAccess::ReadWrite);
    sixteen::read_words::dispatch(&device, COUNT, &gpu, &out).expect("the GPU refused the loads");
    assert_eq!(device.read_typed_buffer(&out).unwrap(), written, "GPU load");
    let twin = cpu.texture_2d::<R16Uint>(WIDTH, HEIGHT, usage).unwrap();
    twin.write(&written).unwrap();
    let twin_out = cpu.buffer(&zero);
    sixteen::read_words::dispatch(&cpu, COUNT, &twin, &twin_out).expect("the twin refused");
    assert_eq!(twin_out.read(), written, "twin load");
}

// ---- render passes of the caller ----

const SHADERS: &str = r#"
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    return vec4<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
}

// A function of the pixel, exact in f16: ((x + 64 y) / 2, x / 4 - y).
@fragment
fn fs_pairs(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    let x = f32(i32(p.x));
    let y = f32(i32(p.y));
    return vec4<f32>((x + 64.0 * y) * 0.5, x * 0.25 - y, 0.0, 1.0);
}

// A function of the pixel, masked to the 16-bit domain.
@fragment
fn fs_words(@builtin(position) p: vec4<f32>) -> @location(0) vec4<u32> {
    let x = u32(i32(p.x));
    let y = u32(i32(p.y));
    return vec4<u32>((x * 977u + y * 30011u + 5u) & 65535u, 0u, 0u, 0u);
}
"#;

/// The texel `(x, y)` the `fs_pairs` pass renders.
fn rendered_pair(x: u32, y: u32) -> Vec2 {
    Vec2::new(
        (x as f32 + 64.0 * y as f32) * 0.5,
        x as f32 * 0.25 - y as f32,
    )
}

/// The texel `(x, y)` the `fs_words` pass renders.
fn rendered_word(x: u32, y: u32) -> u32 {
    (x * 977 + y * 30011 + 5) & 65535
}

/// One render pass over `view`: `load` it, and when `entry` is given draw the full-screen triangle with that fragment
/// function into a target of `format`.
fn pass(
    device: &HeadlessDevice,
    view: &wgpu::TextureView,
    format: wgpu::TextureFormat,
    load: wgpu::LoadOp<wgpu::Color>,
    entry: Option<&str>,
) {
    let raw = device.wgpu_device();
    let mut encoder = raw.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("16b pass"),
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
        });
        if let Some(entry) = entry {
            let module = raw.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("16b shaders"),
                source: wgpu::ShaderSource::Wgsl(SHADERS.into()),
            });
            let layout = raw.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("16b layout"),
                bind_group_layouts: &[],
                immediate_size: 0,
            });
            let pipeline = raw.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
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
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            });
            pass.set_pipeline(&pipeline);
            pass.draw(0..3, 0..1);
        }
    }
    device.wgpu_queue().submit([encoder.finish()]);
}

fn color(r: f64, g: f64) -> wgpu::Color {
    wgpu::Color {
        r,
        g,
        b: 0.0,
        a: 1.0,
    }
}

/// A render pass clears a target of each format; the host reads the clear colour back through the transfer.
#[test]
fn a_render_pass_clears_each_format() {
    let device = device();
    let usage = TextureUse::SAMPLED | TextureUse::TARGET;

    let pair: GpuTexture2d<Rg16Float> = device.create_texture_2d(5, 3, usage).unwrap();
    pass(
        &device,
        pair.as_wgpu_view(),
        wgpu::TextureFormat::Rg16Float,
        wgpu::LoadOp::Clear(color(0.375, -2.0)),
        None,
    );
    same_bits(
        "Rg16Float clear",
        &pair_bits(&device.read_texture(&pair).unwrap()),
        &pair_bits(&[Vec2::new(0.375, -2.0); 15]),
    );

    let word: GpuTexture2d<R16Uint> = device.create_texture_2d(5, 3, usage).unwrap();
    pass(
        &device,
        word.as_wgpu_view(),
        wgpu::TextureFormat::R16Uint,
        wgpu::LoadOp::Clear(color(65535.0, 0.0)),
        None,
    );
    assert_eq!(device.read_texture(&word).unwrap(), [65535; 15]);
    pass(
        &device,
        word.as_wgpu_view(),
        wgpu::TextureFormat::R16Uint,
        wgpu::LoadOp::Clear(color(256.0, 0.0)),
        None,
    );
    assert_eq!(device.read_texture(&word).unwrap(), [256; 15]);
}

/// A render pass renders a function of the pixel into a target of each format; the host readback and a kernel `load`
/// of the same texture both give the host's values, bit for bit.
#[test]
fn a_render_pass_renders_into_each_format_and_a_kernel_reads_it() {
    let device = device();
    let usage = TextureUse::SAMPLED | TextureUse::TARGET;

    let pair: GpuTexture2d<Rg16Float> = device.create_texture_2d(WIDTH, HEIGHT, usage).unwrap();
    pass(
        &device,
        pair.as_wgpu_view(),
        wgpu::TextureFormat::Rg16Float,
        wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
        Some("fs_pairs"),
    );
    let expected: Vec<Vec2> = (0..COUNT)
        .map(|i| rendered_pair(i % WIDTH, i / WIDTH))
        .collect();
    same_bits(
        "Rg16Float readback",
        &pair_bits(&device.read_texture(&pair).unwrap()),
        &pair_bits(&expected),
    );
    let out = device.create_typed_buffer(
        "pairs",
        &vec![Vec2::default(); COUNT as usize],
        GpuBufferAccess::ReadWrite,
    );
    sixteen::read_pairs::dispatch(&device, COUNT, &pair, &out).expect("the GPU refused the loads");
    same_bits(
        "Rg16Float kernel load",
        &pair_bits(&device.read_typed_buffer(&out).unwrap()),
        &pair_bits(&expected),
    );

    let word: GpuTexture2d<R16Uint> = device.create_texture_2d(WIDTH, HEIGHT, usage).unwrap();
    pass(
        &device,
        word.as_wgpu_view(),
        wgpu::TextureFormat::R16Uint,
        wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
        Some("fs_words"),
    );
    let expected: Vec<u32> = (0..COUNT)
        .map(|i| rendered_word(i % WIDTH, i / WIDTH))
        .collect();
    assert_eq!(
        device.read_texture(&word).unwrap(),
        expected,
        "R16Uint readback"
    );
    let out = device.create_typed_buffer(
        "words",
        &vec![0_u32; COUNT as usize],
        GpuBufferAccess::ReadWrite,
    );
    sixteen::read_words::dispatch(&device, COUNT, &word, &out).expect("the GPU refused the loads");
    assert_eq!(
        device.read_typed_buffer(&out).unwrap(),
        expected,
        "R16Uint kernel load"
    );
}

/// Neither format has a storage use: a texture created with `STORAGE` is `Error::TextureUse`, sampled and a render
/// target are allowed, on the GPU and on the twin.
#[test]
fn neither_format_has_a_storage_use() {
    let device = device();
    let cpu = CpuDevice::new();
    let sampled_target = TextureUse::SAMPLED | TextureUse::TARGET;
    assert!(
        device
            .create_texture_2d::<Rg16Float>(4, 4, sampled_target)
            .is_ok()
    );
    assert!(
        device
            .create_texture_2d::<R16Uint>(4, 4, sampled_target)
            .is_ok()
    );
    for uses in [
        TextureUse::STORAGE,
        TextureUse::SAMPLED | TextureUse::STORAGE,
    ] {
        let refused = device.create_texture_2d::<Rg16Float>(4, 4, uses);
        assert!(
            matches!(refused, Err(Error::TextureUse { .. })),
            "Rg16Float {uses:?}: {:?}",
            refused.err()
        );
        let refused = device.create_texture_2d::<R16Uint>(4, 4, uses);
        assert!(
            matches!(refused, Err(Error::TextureUse { .. })),
            "R16Uint {uses:?}: {:?}",
            refused.err()
        );
        assert!(cpu.texture_2d::<Rg16Float>(4, 4, uses).is_err(), "twin");
        assert!(cpu.texture_2d::<R16Uint>(4, 4, uses).is_err(), "twin");
    }
    assert!(cpu.texture_2d::<Rg16Float>(4, 4, sampled_target).is_ok());
    assert!(cpu.texture_2d::<R16Uint>(4, 4, sampled_target).is_ok());
}

const PAIR: gust::TypeLayout = <Vec2 as gust::GpuPod>::LAYOUT;
const WORD: gust::TypeLayout = <u32 as gust::GpuPod>::LAYOUT;

/// A write-only storage texture parameter of `format`, which GUST allows no device (wgpu guarantees these formats no
/// storage use). Its Slang source is NOT valid Slang on purpose: the refusal must come before the Slang compiler runs,
/// so a compile would be a `Reflection` error instead.
const fn write_only_parameter(
    element: gust::TypeLayout,
    format: Format,
    class: SampleClass,
) -> ParameterDescriptor {
    ParameterDescriptor {
        name: "img",
        rust_type: "WriteTexture2D",
        kind: ParameterKind::Texture,
        access: Access::ReadWrite,
        resource_layout: Some(ResourceLayout::texture_v1(
            element,
            TextureLayout {
                format: Some(format),
                dimension: TextureDimension::D2,
                access: TextureAccess::WriteOnly,
                class,
            },
        )),
        binding: Some(gust::ResourceBinding {
            group: 0,
            binding: 0,
        }),
    }
}

struct WritePair;
impl Kernel for WritePair {
    const DESCRIPTOR: KernelDescriptor = KernelDescriptor::new(
        "texture_tests",
        "write_pair",
        "tex_write_pair",
        [64, 1, 1],
        &[write_only_parameter(
            PAIR,
            Format::Rg16Float,
            SampleClass::Float,
        )],
        r#"
[[vk::binding(0, 0)]] [format("rg16f")] WTexture2D<float2> img;
[shader("compute")] [numthreads(64, 1, 1)]
void tex_write_pair(uint3 id : SV_DispatchThreadID)
{
    this is not Slang;
}
"#,
    );
}
impl gust::target::GpuKernel for WritePair {}

struct WriteWord;
impl Kernel for WriteWord {
    const DESCRIPTOR: KernelDescriptor = KernelDescriptor::new(
        "texture_tests",
        "write_word",
        "tex_write_word",
        [64, 1, 1],
        &[write_only_parameter(
            WORD,
            Format::R16Uint,
            SampleClass::Uint,
        )],
        r#"
[[vk::binding(0, 0)]] [format("r16ui")] WTexture2D<uint> img;
[shader("compute")] [numthreads(64, 1, 1)]
void tex_write_word(uint3 id : SV_DispatchThreadID)
{
    this is not Slang;
}
"#,
    );
}
impl gust::target::GpuKernel for WriteWord {}

/// A write-only storage parameter of either format is refused with `Error::TextureFormat` before the Slang compiler
/// runs and before a pipeline is built: the sources above do not compile, yet the error is the format's, and the cache
/// is cold.
#[test]
fn a_storage_parameter_of_either_format_is_refused_before_slangc_and_before_a_pipeline_is_built() {
    for descriptor in [&WritePair::DESCRIPTOR, &WriteWord::DESCRIPTOR] {
        let device = device();
        let result = device.precompile(&[descriptor]);
        assert!(
            matches!(result, Err(Error::TextureFormat { .. })),
            "{}: {:?}",
            descriptor.name,
            result.err()
        );
        assert_cold(&device, "a storage format the device does not allow");
        assert_eq!(device.pipeline_cache_stats().entries, 0);
    }
}
