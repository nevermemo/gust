//! The 16-bit float texture formats `R16Float` and `Rgba16Float` on the GPU (slice m14.fmt16, D232, D345).
//!
//! The kernel and the host see `f32` (`f32` and `Vec4`); the texel the device stores is `f16`. Every value a test
//! writes and expects back is exactly representable in `f16` unless the test says it is not, so each comparison is
//! exact. The expectation is always worked on the host from the inputs (D22); the twin is compared in addition.
//!
//! - Host transfers: `write_texture` encodes to `f16`, `read_texture` decodes, blocking and asynchronous.
//! - A value `f16` cannot hold reads back as its round-to-nearest-even form.
//! - The uses wgpu guarantees: `R16Float` has no storage use; `Rgba16Float` has sampled, storage and target.
//! - A kernel `store`s into a write-only `Rgba16Float` texture, and `load`s from both formats, GPU against twin; the
//!   load and the store are also run on the edge values of `f16` (negative zero, subnormals, the smallest normal, the
//!   largest finite value, both infinities), compared bit for bit.
//! - A nearest `sample` of each format reads its texel.
//! - A render pass clears a target of each format, and the host reads the clear colour back.
//! - A write-only `R16Float` parameter is refused before the Slang compiler runs and before a pipeline is built.
#![cfg_attr(not(target_arch = "wasm32"), allow(clippy::disallowed_methods))]

mod common;

use common::{assert_cold, device, drive};

use gust::{
    Access, Extent, Kernel, KernelDescriptor, ParameterDescriptor, ParameterKind, ResourceLayout,
    TextureAccess, TextureDimension, TextureLayout, TextureUse,
    cpu::CpuDevice,
    math::Vec4,
    texture::{
        Address, Filter, Format, R16Float, Rgba16Float, SampleClass, SamplerOptions, TextureFormat,
    },
};
use gust_wgpu::{Error, GpuBufferAccess, GpuTexture2d, HeadlessDevice};

const WIDTH: u32 = 67;
const HEIGHT: u32 = 3;
const COUNT: u32 = WIDTH * HEIGHT;

/// Values `f16` holds exactly: multiples of 1/16 below 2^10, so every one has at most 11 significant bits.
fn representable(index: u32) -> f32 {
    ((index * 37) % 1000) as f32 / 16.0 - 30.0
}

fn scalars() -> Vec<f32> {
    (0..COUNT).map(representable).collect()
}

fn quads() -> Vec<Vec4> {
    (0..COUNT)
        .map(|i| {
            Vec4::new(
                representable(i),
                representable(i + 1),
                -representable(i + 2),
                representable(i + 3),
            )
        })
        .collect()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn quad_bits(values: &[Vec4]) -> Vec<u32> {
    values
        .iter()
        .flat_map(|v| [v.x, v.y, v.z, v.w].map(f32::to_bits))
        .collect()
}

/// The edge values of `f16`, all exactly representable: negative zero, the smallest subnormal (2^-24), the largest
/// subnormal (1023 * 2^-24), the smallest normal (2^-14), the largest finite value, both infinities, and a zero.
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

/// [`scalars`] with the edge values in the first texels.
fn edge_scalars() -> Vec<f32> {
    let mut texels = scalars();
    texels[..8].copy_from_slice(&edges());
    texels
}

/// [`quads`] with the edge values, rotated, in the first texels of each channel.
fn edge_quads() -> Vec<Vec4> {
    let mut texels = quads();
    let edges = edges();
    for (i, texel) in texels.iter_mut().take(8).enumerate() {
        *texel = Vec4::new(
            edges[i],
            edges[(i + 1) % 8],
            edges[(i + 2) % 8],
            edges[(i + 3) % 8],
        );
    }
    texels
}

/// Assert two bit lists are equal, naming each word that differs (the position, what was read, what was expected).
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

/// A write of representable texels reads back exactly, blocking and asynchronous.
#[test]
fn representable_texels_round_trip_through_the_host_transfers() {
    let device = device();
    let one: GpuTexture2d<R16Float> = device
        .create_texture_2d(WIDTH, HEIGHT, TextureUse::SAMPLED)
        .unwrap();
    assert_eq!(one.format(), Format::R16Float);
    let written = scalars();
    device.write_texture(&one, &written).unwrap();
    assert_eq!(
        bits(&device.read_texture(&one).unwrap()),
        bits(&written),
        "R16Float blocking"
    );
    assert_eq!(
        bits(&drive(device.read_texture_async(&one)).unwrap()),
        bits(&written),
        "R16Float asynchronous"
    );

    let four: GpuTexture2d<Rgba16Float> = device
        .create_texture_2d(WIDTH, HEIGHT, TextureUse::SAMPLED)
        .unwrap();
    assert_eq!(four.format(), Format::Rgba16Float);
    let written = quads();
    device.write_texture(&four, &written).unwrap();
    assert_eq!(
        quad_bits(&device.read_texture(&four).unwrap()),
        quad_bits(&written),
        "Rgba16Float blocking"
    );
    assert_eq!(
        quad_bits(&drive(device.read_texture_async(&four)).unwrap()),
        quad_bits(&written),
        "Rgba16Float asynchronous"
    );
}

/// A texel `f16` cannot hold is stored as its nearest `f16` (ties to even), the same form the twin keeps; a value past
/// the range is an infinity, and a negative zero keeps its sign.
#[test]
fn a_value_f16_cannot_hold_reads_back_rounded() {
    let device = device();
    let cpu = CpuDevice::new();
    let given = [
        0.1_f32,
        1.0 + 2.0_f32.powi(-11), // halfway between 1 and 1 + 2^-10: ties to even, 1
        1.0 + 3.0 * 2.0_f32.powi(-11), // halfway, ties to even, 1 + 2^-9
        1.0e6,                   // past the range
        -0.0,
        2.0_f32.powi(-24), // the smallest f16 subnormal
        65504.0,
        -2.7,
    ];
    let expected = [
        0.099_975_586_f32,
        1.0,
        1.0 + 2.0_f32.powi(-9),
        f32::INFINITY,
        -0.0,
        2.0_f32.powi(-24),
        65504.0,
        -2.699_218_8,
    ];
    let usage = TextureUse::SAMPLED;
    let gpu: GpuTexture2d<R16Float> = device.create_texture_2d(8, 1, usage).unwrap();
    device.write_texture(&gpu, &given).unwrap();
    assert_eq!(bits(&device.read_texture(&gpu).unwrap()), bits(&expected));
    let twin = cpu.texture_2d::<R16Float>(8, 1, usage).unwrap();
    twin.write(&given).unwrap();
    assert_eq!(bits(&twin.read()), bits(&expected), "the twin");
}

/// The uses a 16-bit format allows follow wgpu's guarantees on a device without extra features.
#[test]
fn the_uses_follow_what_wgpu_guarantees() {
    let device = device();
    let sampled_target = TextureUse::SAMPLED | TextureUse::TARGET;
    assert!(
        device
            .create_texture_2d::<R16Float>(4, 4, sampled_target)
            .is_ok()
    );
    let refused = device.create_texture_2d::<R16Float>(4, 4, TextureUse::STORAGE);
    assert!(
        matches!(refused, Err(Error::TextureUse { .. })),
        "R16Float has no storage use: {:?}",
        refused.err()
    );
    let all = TextureUse::SAMPLED | TextureUse::STORAGE | TextureUse::TARGET;
    assert!(device.create_texture_2d::<Rgba16Float>(4, 4, all).is_ok());
}

#[gust::gpu_module]
mod half {
    /// `out` texel `(x, y)` is `(x / 2, y / 4, -x, 1)`: every channel is exact in `f16` for the sizes used here.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn ramp(id: SV_DispatchThreadID, mut out: WriteTexture2D<Rgba16Float>) {
        if id.x < out.width() && id.y < out.height() {
            out.store(
                id.x,
                id.y,
                Vec4::new(id.x as f32 * 0.5, id.y as f32 * 0.25, -(id.x as f32), 1.0),
            );
        }
    }

    /// Every texel of `src` stored into the write-only texture, row-major.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn store_from(
        id: SV_DispatchThreadID,
        src: StructuredBuffer<Vec4>,
        mut out: WriteTexture2D<Rgba16Float>,
    ) {
        if id.x < out.width() && id.y < out.height() {
            out.store(id.x, id.y, src[id.y * out.width() + id.x]);
        }
    }

    /// `sample` of each format at the centre of the texel `(i % 67, i / 67)`: a nearest sampler reads that texel.
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn sample_centres(
        id: SV_DispatchThreadID,
        one: Texture2D<f32>,
        four: Texture2D<Vec4>,
        filter: Sampler,
        mut ones: RWStructuredBuffer<f32>,
        mut fours: RWStructuredBuffer<Vec4>,
    ) {
        let i = id.x;
        if i < ones.len() {
            let u = ((i % 67u32) as f32 + 0.5f32) / 67.0f32;
            let v = ((i / 67u32) as f32 + 0.5f32) / 3.0f32;
            ones[i] = one.sample(filter, u, v);
            fours[i] = four.sample(filter, u, v);
        }
    }

    /// `load` of the texel `(i % 67, i / 67)` of each format into a buffer.
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn read_back(
        id: SV_DispatchThreadID,
        one: Texture2D<f32>,
        four: Texture2D<Vec4>,
        mut ones: RWStructuredBuffer<f32>,
        mut fours: RWStructuredBuffer<Vec4>,
    ) {
        let i = id.x;
        if i < ones.len() {
            ones[i] = one.load(i % 67u32, i / 67u32);
            fours[i] = four.load(i % 67u32, i / 67u32);
        }
    }
}

/// A kernel `store`s a ramp into a write-only `Rgba16Float` texture; the GPU, the twin and the host agree bit for bit.
#[test]
fn a_kernel_stores_into_a_write_only_rgba16_float_texture() {
    let device = device();
    let cpu = CpuDevice::new();
    let extent = Extent::new(WIDTH, HEIGHT, 1);
    let expected: Vec<Vec4> = (0..HEIGHT)
        .flat_map(|y| {
            (0..WIDTH).map(move |x| Vec4::new(x as f32 * 0.5, y as f32 * 0.25, -(x as f32), 1.0))
        })
        .collect();

    let gpu: GpuTexture2d<Rgba16Float> = device
        .create_texture_2d(WIDTH, HEIGHT, TextureUse::STORAGE)
        .unwrap();
    half::ramp::dispatch_extent(&device, extent, &gpu).expect("the GPU refused the ramp");
    assert_eq!(
        quad_bits(&device.read_texture(&gpu).unwrap()),
        quad_bits(&expected),
        "GPU"
    );

    let twin = cpu
        .texture_2d::<Rgba16Float>(WIDTH, HEIGHT, TextureUse::STORAGE)
        .unwrap();
    half::ramp::dispatch_extent(&cpu, extent, &twin).expect("the twin refused the ramp");
    assert_eq!(quad_bits(&twin.read()), quad_bits(&expected), "twin");
}

/// A kernel `load`s from a sampled texture of each format: the texel is the `f16` value widened to `f32`.
#[test]
fn a_kernel_loads_from_sampled_sixteen_bit_textures() {
    let device = device();
    let cpu = CpuDevice::new();
    // The first texels hold the edge values of `f16`: both zeros' sign, a subnormal, the smallest normal, the largest
    // finite value and the infinities.
    let (ones, fours) = (edge_scalars(), edge_quads());
    let usage = TextureUse::SAMPLED;

    let gpu_one: GpuTexture2d<R16Float> = device.create_texture_2d(WIDTH, HEIGHT, usage).unwrap();
    device.write_texture(&gpu_one, &ones).unwrap();
    let gpu_four: GpuTexture2d<Rgba16Float> =
        device.create_texture_2d(WIDTH, HEIGHT, usage).unwrap();
    device.write_texture(&gpu_four, &fours).unwrap();
    let out_one = device.create_typed_buffer(
        "ones",
        &vec![0.0_f32; COUNT as usize],
        GpuBufferAccess::ReadWrite,
    );
    let out_four = device.create_typed_buffer(
        "fours",
        &vec![Vec4::default(); COUNT as usize],
        GpuBufferAccess::ReadWrite,
    );
    half::read_back::dispatch(&device, COUNT, &gpu_one, &gpu_four, &out_one, &out_four)
        .expect("the GPU refused the loads");
    same_bits(
        "GPU R16Float",
        &bits(&device.read_typed_buffer(&out_one).unwrap()),
        &bits(&ones),
    );
    same_bits(
        "GPU Rgba16Float",
        &quad_bits(&device.read_typed_buffer(&out_four).unwrap()),
        &quad_bits(&fours),
    );

    let twin_one = cpu.texture_2d::<R16Float>(WIDTH, HEIGHT, usage).unwrap();
    twin_one.write(&ones).unwrap();
    let twin_four = cpu.texture_2d::<Rgba16Float>(WIDTH, HEIGHT, usage).unwrap();
    twin_four.write(&fours).unwrap();
    let (t_ones, t_fours) = (
        cpu.buffer(&vec![0.0_f32; COUNT as usize]),
        cpu.buffer(&vec![Vec4::default(); COUNT as usize]),
    );
    half::read_back::dispatch(&cpu, COUNT, &twin_one, &twin_four, &t_ones, &t_fours)
        .expect("the twin refused the loads");
    same_bits("twin R16Float", &bits(&t_ones.read()), &bits(&ones));
    same_bits(
        "twin Rgba16Float",
        &quad_bits(&t_fours.read()),
        &quad_bits(&fours),
    );
}

/// A kernel `store`s the edge values, read from a buffer, into a write-only `Rgba16Float` texture: the texture holds
/// them bit for bit on the GPU and the twin (the values are all exactly representable).
#[test]
fn a_kernel_stores_the_edge_values_of_f16() {
    let device = device();
    let cpu = CpuDevice::new();
    let extent = Extent::new(WIDTH, HEIGHT, 1);
    let source = edge_quads();

    let buffer = device.create_typed_buffer("src", &source, GpuBufferAccess::ReadOnly);
    let gpu: GpuTexture2d<Rgba16Float> = device
        .create_texture_2d(WIDTH, HEIGHT, TextureUse::STORAGE)
        .unwrap();
    half::store_from::dispatch_extent(&device, extent, &buffer, &gpu)
        .expect("the GPU refused the store");
    same_bits(
        "GPU",
        &quad_bits(&device.read_texture(&gpu).unwrap()),
        &quad_bits(&source),
    );

    let twin_buffer = cpu.buffer(&source);
    let twin = cpu
        .texture_2d::<Rgba16Float>(WIDTH, HEIGHT, TextureUse::STORAGE)
        .unwrap();
    half::store_from::dispatch_extent(&cpu, extent, &twin_buffer, &twin)
        .expect("the twin refused the store");
    same_bits("twin", &quad_bits(&twin.read()), &quad_bits(&source));
}

/// A nearest `sample` at a texel centre reads that texel, on both formats: the GPU and the twin agree with the host.
#[test]
fn a_nearest_sample_reads_a_sixteen_bit_texel() {
    let device = device();
    let cpu = CpuDevice::new();
    let (ones, fours) = (scalars(), quads());
    let usage = TextureUse::SAMPLED;
    let options = SamplerOptions::new(Filter::Nearest, Address::ClampToEdge);

    let gpu_one: GpuTexture2d<R16Float> = device.create_texture_2d(WIDTH, HEIGHT, usage).unwrap();
    device.write_texture(&gpu_one, &ones).unwrap();
    let gpu_four: GpuTexture2d<Rgba16Float> =
        device.create_texture_2d(WIDTH, HEIGHT, usage).unwrap();
    device.write_texture(&gpu_four, &fours).unwrap();
    let sampler = device.create_sampler(options).unwrap();
    let out_one = device.create_typed_buffer(
        "ones",
        &vec![0.0_f32; COUNT as usize],
        GpuBufferAccess::ReadWrite,
    );
    let out_four = device.create_typed_buffer(
        "fours",
        &vec![Vec4::default(); COUNT as usize],
        GpuBufferAccess::ReadWrite,
    );
    half::sample_centres::dispatch(
        &device, COUNT, &gpu_one, &gpu_four, &sampler, &out_one, &out_four,
    )
    .expect("the GPU refused the sampling");
    same_bits(
        "GPU R16Float",
        &bits(&device.read_typed_buffer(&out_one).unwrap()),
        &bits(&ones),
    );
    same_bits(
        "GPU Rgba16Float",
        &quad_bits(&device.read_typed_buffer(&out_four).unwrap()),
        &quad_bits(&fours),
    );

    let twin_one = cpu.texture_2d::<R16Float>(WIDTH, HEIGHT, usage).unwrap();
    twin_one.write(&ones).unwrap();
    let twin_four = cpu.texture_2d::<Rgba16Float>(WIDTH, HEIGHT, usage).unwrap();
    twin_four.write(&fours).unwrap();
    let twin_sampler = cpu.sampler(options);
    let (t_ones, t_fours) = (
        cpu.buffer(&vec![0.0_f32; COUNT as usize]),
        cpu.buffer(&vec![Vec4::default(); COUNT as usize]),
    );
    half::sample_centres::dispatch(
        &cpu,
        COUNT,
        &twin_one,
        &twin_four,
        &twin_sampler,
        &t_ones,
        &t_fours,
    )
    .expect("the twin refused the sampling");
    same_bits("twin R16Float", &bits(&t_ones.read()), &bits(&ones));
    same_bits(
        "twin Rgba16Float",
        &quad_bits(&t_fours.read()),
        &quad_bits(&fours),
    );
}

/// Clear `texture` to `color` in a render pass on the raw wgpu device.
fn clear<F: TextureFormat>(device: &HeadlessDevice, texture: &GpuTexture2d<F>, color: wgpu::Color) {
    let view = texture
        .as_wgpu_texture()
        .create_view(&wgpu::TextureViewDescriptor::default());
    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("clear a 16-bit float target"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(color),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
    }
    device.wgpu_queue().submit([encoder.finish()]);
}

/// A texture that is a render target (and sampled) of each format: the clear colour reads back through the host
/// transfer, exactly, since each channel is representable.
#[test]
fn a_render_pass_clears_a_sixteen_bit_target() {
    let device = device();
    let usage = TextureUse::SAMPLED | TextureUse::TARGET;

    let one: GpuTexture2d<R16Float> = device.create_texture_2d(5, 3, usage).unwrap();
    clear(
        &device,
        &one,
        wgpu::Color {
            r: 0.375,
            g: 0.0,
            b: 0.0,
            a: 1.0,
        },
    );
    assert_eq!(
        bits(&device.read_texture(&one).unwrap()),
        bits(&[0.375; 15])
    );

    let four: GpuTexture2d<Rgba16Float> = device.create_texture_2d(5, 3, usage).unwrap();
    clear(
        &device,
        &four,
        wgpu::Color {
            r: 0.5,
            g: 0.25,
            b: -2.0,
            a: 0.75,
        },
    );
    assert_eq!(
        quad_bits(&device.read_texture(&four).unwrap()),
        quad_bits(&[Vec4::new(0.5, 0.25, -2.0, 0.75); 15])
    );
}

const FLOAT: gust::TypeLayout = <f32 as gust::GpuPod>::LAYOUT;

/// `write_half(img)`: a write-only `r16f` storage texture parameter, which GUST allows no device (wgpu guarantees
/// `R16Float` no storage use). Its Slang source is NOT valid Slang on purpose: the refusal must come before the Slang
/// compiler runs, so a compile would be a `Reflection` error instead.
struct WriteHalf;
impl Kernel for WriteHalf {
    const DESCRIPTOR: KernelDescriptor = KernelDescriptor::new(
        "texture_tests",
        "write_half",
        "tex_write_half",
        [64, 1, 1],
        &[ParameterDescriptor {
            name: "img",
            rust_type: "WriteTexture2D",
            kind: ParameterKind::Texture,
            access: Access::ReadWrite,
            resource_layout: Some(ResourceLayout::texture_v1(
                FLOAT,
                TextureLayout {
                    format: Some(Format::R16Float),
                    dimension: TextureDimension::D2,
                    access: TextureAccess::WriteOnly,
                    class: SampleClass::Float,
                },
            )),
            binding: Some(gust::ResourceBinding {
                group: 0,
                binding: 0,
            }),
        }],
        r#"
[[vk::binding(0, 0)]] [format("r16f")] WTexture2D<float> img;
[shader("compute")] [numthreads(64, 1, 1)]
void tex_write_half(uint3 id : SV_DispatchThreadID)
{
    this is not Slang;
}
"#,
    );
}
impl gust::target::GpuKernel for WriteHalf {}

/// A write-only `R16Float` storage parameter is refused with `Error::TextureFormat` before the Slang compiler runs and
/// before a pipeline is built: the source above does not compile, yet the error is the format's, and the cache is cold.
#[test]
fn a_write_only_r16_float_parameter_is_refused_before_slangc_and_before_a_pipeline_is_built() {
    let device = device();
    let result = device.precompile(&[&WriteHalf::DESCRIPTOR]);
    assert!(
        matches!(result, Err(Error::TextureFormat { .. })),
        "{:?}",
        result.err()
    );
    assert_cold(&device, "a storage format the device does not allow");
    assert_eq!(device.pipeline_cache_stats().entries, 0);
}
