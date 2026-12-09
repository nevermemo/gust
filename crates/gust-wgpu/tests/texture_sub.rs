//! Mip levels and array layers as bindable sub-resources (slice m15.texsub, M15 item 2, row T4; Gpu tier, RTX 5090).
//!
//! This file runs in the plain Gpu suite (`cargo test -p gust-compute-wgpu`): it needs no compile-time switch, and
//! every test opens its own device, so no pool or pipeline cache is shared between tests. Its tests count in the Gpu
//! suite pin. Each GPU case has its twin in `crates/gust/tests/textures_twin.rs` (the same kernels over a
//! `CpuTexture2dSet`, the same host loop), never instead of it.
//!
//! The kernels are `#[gpu_module]` kernels over `R32Uint` and `R32Float` chains (integer words wherever the claim is
//! exactness) and one `Rgba16Float` chain (test I). Every expectation is a constant or a host loop, never a shader
//! shadow body. In a kernel that binds a level read-write, each invocation touches only the texels it owns, so no
//! result depends on the order of invocations.
//!
//! - A: a five-level `R32Uint` chain (64 by 16 down to 4 by 1) is downsampled by four dependent dispatches that
//!   record **one compute pass**, on three launch paths, bit for bit against a host loop.
//! - B: the three access forms of V1 (read-write then write-only, sampled then read-write, read-write then sampled)
//!   over the levels of one `R32Float` chain, then a raw render pass of the caller's own samples the whole chain in
//!   the same encoder, with no GUST submission in between.
//! - C: levels of different sizes: a kernel sees each level's own width and height, `load` and nearest `sample`.
//! - D: a raw render pass draws into one level through `GpuSubTexture2d::as_wgpu_view`, then a kernel reads it.
//! - E: layers (and layers by levels), with one layer sampled and another read-write in one dispatch.
//! - F: the aliasing table: the identity is (texture, level, layer).
//! - G: a whole chain or array is refused at bind and at transfer; creation refusals leave the pool alone.
//! - H: transfers per sub-resource, including a padded row and a one-texel-wide level.
//! - I: the `Rgba16Float` chain: the host rounds to nearest even, the GPU's own store rounding is recorded and is a
//!   D39 ledger row, never a gate.
//! - J: the pool: keys, recycling with the same views, bytes, `release_idle_size`, the lease of a prepared batch and
//!   of an encoded job through a level binding, no submission of GUST's own.
//! - K: the launch paths, and the refusals that a level gets as a whole texture does.
//! - L: the sampler's mip filter: GUST's own refusal on the non-filtering layout, and a trilinear sample in a raw pass.
//! - M: the no-change guard for a plain texture.
//! - N: a `pixel` kernel binds a level.

#![cfg_attr(not(target_arch = "wasm32"), allow(clippy::disallowed_methods))]
// The host models walk several arrays by one index, as the kernels do.
#![allow(clippy::needless_range_loop)]

mod common;

use common::{assert_cold, device_handle, drive};

use gust::{
    Access, DoubleBuffer, Extent, LengthRule, ParameterKind, Resource, TextureUse,
    math::Vec4,
    texture::{
        Address, Filter, R32Float, R32Uint, Rgba16Float, SamplerOptions, TextureFormat,
        TextureOptions,
    },
};
use gust_wgpu::{
    AdapterChoice, BufferBinding, BufferDispatch, DeviceHandle, DeviceOptions, Error,
    FeaturesPolicy, GpuBuffer, GpuBufferAccess, GpuSamplerBinding, GpuSubTexture2d, GpuTexture2d,
    HeadlessDevice, LimitsPolicy, OwnedTexture2d, PairedBatch, StagedGraph, batch_passes_recorded,
    wgpu,
};

#[gust::gpu_module]
mod ts {
    /// A 2x2 box sum of one `u32` level into the next: `dst(x, y)` is the sum of the four texels of `src` at
    /// `(2x, 2y)`, with the second column and row clamped to the last one (the narrow end of the chain).
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn box_u(id: SV_DispatchThreadID, src: Texture2D<u32>, mut dst: WriteTexture2D<R32Uint>) {
        if id.x < dst.width() && id.y < dst.height() {
            let w = src.width();
            let h = src.height();
            let x0 = id.x * 2u32;
            let y0 = id.y * 2u32;
            let x1: u32 = if x0 + 1u32 < w { x0 + 1u32 } else { w - 1u32 };
            let y1: u32 = if y0 + 1u32 < h { y0 + 1u32 } else { h - 1u32 };
            dst.store(
                id.x,
                id.y,
                src.load(x0, y0) + src.load(x1, y0) + src.load(x0, y1) + src.load(x1, y1),
            );
        }
    }

    /// The same box sum over `f32` (exact for the small integers the tests use).
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn box_f(id: SV_DispatchThreadID, src: Texture2D<f32>, mut dst: WriteTexture2D<R32Float>) {
        if id.x < dst.width() && id.y < dst.height() {
            let x0 = id.x * 2u32;
            let y0 = id.y * 2u32;
            dst.store(
                id.x,
                id.y,
                src.load(x0, y0)
                    + src.load(x0 + 1u32, y0)
                    + src.load(x0, y0 + 1u32)
                    + src.load(x0 + 1u32, y0 + 1u32),
            );
        }
    }

    /// Form (a): level `k` read-write and level `k + 1` write-only. Invocation `(x, y)` owns the texel `(2x, 2y)` of
    /// `a`: `b(x, y) = 2 a(2x, 2y)` and `a(2x, 2y) += 1`.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn rw_then_w(
        id: SV_DispatchThreadID,
        mut a: StorageTexture2D<R32Float>,
        mut b: WriteTexture2D<R32Float>,
    ) {
        if id.x < b.width() && id.y < b.height() {
            let old = a.load(id.x * 2u32, id.y * 2u32);
            b.store(id.x, id.y, old * 2.0f32);
            a.store(id.x * 2u32, id.y * 2u32, old + 1.0f32);
        }
    }

    /// Form (b): level `k` sampled and level `k + 1` read-write: `dst(x, y) += src(2x, 2y) + src(2x + 1, 2y + 1)`.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn s_then_rw(
        id: SV_DispatchThreadID,
        src: Texture2D<f32>,
        mut dst: StorageTexture2D<R32Float>,
    ) {
        if id.x < dst.width() && id.y < dst.height() {
            let old = dst.load(id.x, id.y);
            dst.store(
                id.x,
                id.y,
                old + src.load(id.x * 2u32, id.y * 2u32)
                    + src.load(id.x * 2u32 + 1u32, id.y * 2u32 + 1u32),
            );
        }
    }

    /// Form (c): level `k` read-write and level `k + 1` sampled (sample down): `a(x, y) += b(x / 2, y / 2)`.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn rw_then_s(
        id: SV_DispatchThreadID,
        mut a: StorageTexture2D<R32Float>,
        b: Texture2D<f32>,
    ) {
        if id.x < a.width() && id.y < a.height() {
            let old = a.load(id.x, id.y);
            a.store(id.x, id.y, old + b.load(id.x / 2u32, id.y / 2u32));
        }
    }

    /// Layers: `dst = 3 dst + src + 1`, each invocation on its own texel (`src` sampled, `dst` read-write).
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn mix_sr(
        id: SV_DispatchThreadID,
        src: Texture2D<u32>,
        mut dst: StorageTexture2D<R32Uint>,
    ) {
        if id.x < dst.width() && id.y < dst.height() {
            let old = dst.load(id.x, id.y);
            dst.store(id.x, id.y, old * 3u32 + src.load(id.x, id.y) + 1u32);
        }
    }

    /// Layers: `dst = src + add[0]`.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn plus_u(
        id: SV_DispatchThreadID,
        src: Texture2D<u32>,
        mut dst: WriteTexture2D<R32Uint>,
        add: StructuredBuffer<u32>,
    ) {
        if id.x < dst.width() && id.y < dst.height() {
            dst.store(id.x, id.y, src.load(id.x, id.y) + add[0u32]);
        }
    }

    /// Two read-write textures swap their texels (the aliasing table's "storage twice").
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn swap_u(
        id: SV_DispatchThreadID,
        mut a: StorageTexture2D<R32Uint>,
        mut b: StorageTexture2D<R32Uint>,
    ) {
        if id.x < a.width() && id.y < a.height() {
            let first = a.load(id.x, id.y);
            let second = b.load(id.x, id.y);
            a.store(id.x, id.y, second);
            b.store(id.x, id.y, first);
        }
    }

    /// `out[y * w + x] = a(x, y) + b(x, y)`: two sampled textures (the aliasing table's "sampled twice").
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn sum_u(
        id: SV_DispatchThreadID,
        a: Texture2D<u32>,
        b: Texture2D<u32>,
        mut out: RWStructuredBuffer<u32>,
    ) {
        if id.x < a.width() && id.y < a.height() {
            out[id.y * a.width() + id.x] = a.load(id.x, id.y) + b.load(id.x, id.y);
        }
    }

    /// The sampled `load` of a `u32` texture into a buffer, row-major over the texture's own size.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn copy_out(
        id: SV_DispatchThreadID,
        src: Texture2D<u32>,
        mut out: RWStructuredBuffer<u32>,
    ) {
        if id.x < src.width() && id.y < src.height() {
            out[id.y * src.width() + id.x] = src.load(id.x, id.y);
        }
    }

    /// `dst = src + 1` over `u32` textures of one size.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn inc_u(id: SV_DispatchThreadID, src: Texture2D<u32>, mut dst: WriteTexture2D<R32Uint>) {
        if id.x < dst.width() && id.y < dst.height() {
            dst.store(id.x, id.y, src.load(id.x, id.y) + 1u32);
        }
    }

    /// `image += 1`, a read-write `u32` texture (the typed call of test K).
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn bump(id: SV_DispatchThreadID, mut image: StorageTexture2D<R32Uint>) {
        if id.x < image.width() && id.y < image.height() {
            let old = image.load(id.x, id.y);
            image.store(id.x, id.y, old + 1u32);
        }
    }

    /// Test C: `out[0], out[1]` are the texture's width and height as the kernel sees them, then the `load` of every
    /// texel row-major, then a nearest `sample` at every texel centre, row-major.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn probe(
        id: SV_DispatchThreadID,
        src: Texture2D<f32>,
        filter: Sampler,
        mut out: RWStructuredBuffer<f32>,
    ) {
        let w = src.width();
        let h = src.height();
        if id.x < w && id.y < h {
            let i = id.y * w + id.x;
            out[2u32 + i] = src.load(id.x, id.y);
            out[2u32 + w * h + i] = src.sample(
                filter,
                (id.x as f32 + 0.5f32) / w as f32,
                (id.y as f32 + 0.5f32) / h as f32,
            );
            if id.x == 0u32 && id.y == 0u32 {
                out[0u32] = w as f32;
                out[1u32] = h as f32;
            }
        }
    }

    /// Test I: the average of the four texels of `src` at `(2x, 2y)`, stored as `Rgba16Float`.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn box_avg(
        id: SV_DispatchThreadID,
        src: Texture2D<Vec4>,
        mut dst: WriteTexture2D<Rgba16Float>,
    ) {
        if id.x < dst.width() && id.y < dst.height() {
            let a = src.load(id.x * 2u32, id.y * 2u32);
            let b = src.load(id.x * 2u32 + 1u32, id.y * 2u32);
            let c = src.load(id.x * 2u32, id.y * 2u32 + 1u32);
            let d = src.load(id.x * 2u32 + 1u32, id.y * 2u32 + 1u32);
            dst.store(
                id.x,
                id.y,
                Vec4::new(
                    (a.x + b.x + c.x + d.x) * 0.25f32,
                    (a.y + b.y + c.y + d.y) * 0.25f32,
                    (a.z + b.z + c.z + d.z) * 0.25f32,
                    (a.w + b.w + c.w + d.w) * 0.25f32,
                ),
            );
        }
    }

    /// Test L: one nearest-filter `sample` of the middle of the texture.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn sample_mid(
        id: SV_DispatchThreadID,
        src: Texture2D<Vec4>,
        filter: Sampler,
        mut out: RWStructuredBuffer<f32>,
    ) {
        out[id.x] = src.sample(filter, 0.5f32, 0.5f32).x;
    }

    /// Test N: a `pixel` kernel reads a level: `out[i]` is the texel `(i % w, i / w)`.
    #[kernel(shape = pixel)]
    pub fn pixel_copy(
        id: SV_DispatchThreadID,
        src: Texture2D<u32>,
        mut out: RWStructuredBuffer<u32>,
    ) {
        let i = id.x;
        let w = src.width();
        out[i] = src.load(i % w, i / w);
    }
}

// ---- the host side: sizes, seeds and loops ----

const SAMPLED_STORAGE: TextureUse = TextureUse::SAMPLED.union(TextureUse::STORAGE);

fn all_uses() -> TextureUse {
    TextureUse::SAMPLED | TextureUse::STORAGE | TextureUse::TARGET
}

/// The size of `level` of a `width` by `height` texture.
fn level_size(width: u32, height: u32, level: u32) -> (u32, u32) {
    ((width >> level).max(1), (height >> level).max(1))
}

fn options(uses: TextureUse, levels: u32, layers: u32) -> TextureOptions {
    TextureOptions::new()
        .with_uses(uses)
        .with_mip_levels(levels)
        .with_layers(layers)
}

fn chain<F: TextureFormat>(
    device: &DeviceHandle,
    width: u32,
    height: u32,
    uses: TextureUse,
    levels: u32,
    layers: u32,
) -> OwnedTexture2d<F> {
    OwnedTexture2d::zeroed_on(device, width, height, options(uses, levels, layers)).unwrap()
}

/// Every level of layer `layer`, borrowed.
fn levels_of<F: TextureFormat>(
    texture: &OwnedTexture2d<F>,
    layer: u32,
) -> Vec<GpuSubTexture2d<'_, F>> {
    (0..texture.mip_levels())
        .map(|level| texture.sub(level, layer).unwrap())
        .collect()
}

fn read_only<R: Resource<Device = HeadlessDevice>>(resource: &R) -> BufferBinding<'_> {
    resource.bind(Access::ReadOnly, LengthRule::Independent)
}

fn read_write<R: Resource<Device = HeadlessDevice>>(resource: &R) -> BufferBinding<'_> {
    resource.bind(Access::ReadWrite, LengthRule::Independent)
}

fn extent_of<F: TextureFormat>(sub: &GpuSubTexture2d<'_, F>) -> Extent {
    Extent::new(sub.width(), sub.height(), 1)
}

fn encoder(device: &DeviceHandle) -> wgpu::CommandEncoder {
    device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default())
}

fn submit_and_wait(
    device: &DeviceHandle,
    encoder: wgpu::CommandEncoder,
    job: gust_wgpu::EncodedJob<'_>,
) {
    let index = device.wgpu_queue().submit([encoder.finish()]);
    job.submitted(&index).wait().unwrap();
}

/// The seed of an `R32Uint` texel at `(x, y)` of `(level, layer)`.
fn seed_u(level: u32, layer: u32, x: u32, y: u32) -> u32 {
    x * 7 + y * 131 + level * 10_007 + layer * 100_003 + 1
}

fn seed_texels_u(level: u32, layer: u32, width: u32, height: u32) -> Vec<u32> {
    (0..height)
        .flat_map(|y| (0..width).map(move |x| seed_u(level, layer, x, y)))
        .collect()
}

/// The host box sum of a `u32` level of `sw` by `sh` texels, clamped at the narrow end.
fn host_box_u(src: &[u32], sw: u32, sh: u32) -> Vec<u32> {
    let (dw, dh) = level_size(sw, sh, 1);
    let at = |x: u32, y: u32| src[(y * sw + x) as usize];
    let mut out = Vec::new();
    for y in 0..dh {
        for x in 0..dw {
            let (x0, y0) = (x * 2, y * 2);
            let (x1, y1) = ((x0 + 1).min(sw - 1), (y0 + 1).min(sh - 1));
            out.push(at(x0, y0) + at(x1, y0) + at(x0, y1) + at(x1, y1));
        }
    }
    out
}

fn host_box_f(src: &[f32], sw: u32) -> Vec<f32> {
    let dw = sw / 2;
    let rows = src.len() as u32 / sw / 2;
    let at = |x: u32, y: u32| src[(y * sw + x) as usize];
    let mut out = Vec::new();
    for y in 0..rows {
        for x in 0..dw {
            out.push(
                at(2 * x, 2 * y)
                    + at(2 * x + 1, 2 * y)
                    + at(2 * x, 2 * y + 1)
                    + at(2 * x + 1, 2 * y + 1),
            );
        }
    }
    out
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn bits4(values: &[Vec4]) -> Vec<[u32; 4]> {
    values
        .iter()
        .map(|v| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits(), v.w.to_bits()])
        .collect()
}

// ---- A: the downsample chain ----

const A_WIDTH: u32 = 64;
const A_HEIGHT: u32 = 16;
const A_LEVELS: u32 = 5;

/// The host chain of test A: level 0 is the seed, each next level is the box sum of the one before.
fn host_chain_u() -> Vec<Vec<u32>> {
    let mut levels = vec![seed_texels_u(0, 0, A_WIDTH, A_HEIGHT)];
    for level in 1..A_LEVELS {
        let (sw, sh) = level_size(A_WIDTH, A_HEIGHT, level - 1);
        let next = host_box_u(&levels[level as usize - 1], sw, sh);
        levels.push(next);
    }
    levels
}

#[derive(Clone, Copy, Debug)]
enum Path {
    DispatchBatch,
    EncodeBatch,
    Prepared,
}

/// Four dependent dispatches (level `k` sampled, level `k + 1` written) of a five-level `R32Uint` chain. They are one
/// batch of `grid` dispatches, which records **one compute pass** (`batch_passes_recorded` counts it), and each next
/// dispatch reads what the one before wrote, which wgpu orders inside the pass (V1 measured it on this GPU and on
/// lavapipe). Run on three launch paths; the result is the host loop's on every word of every level, and the sizes
/// are 64x16, 32x8, 16x4, 8x2 and 4x1, so the clamp at the narrow end of the chain is exercised.
#[test]
fn a_five_level_u32_chain_downsamples_bit_for_bit_in_one_pass_on_each_launch_path() {
    let device = device_handle();
    let expected = host_chain_u();
    for path in [Path::DispatchBatch, Path::EncodeBatch, Path::Prepared] {
        let texture = chain::<R32Uint>(&device, A_WIDTH, A_HEIGHT, SAMPLED_STORAGE, A_LEVELS, 1);
        let subs = levels_of(&texture, 0);
        device.write_subtexture(&subs[0], &expected[0]).unwrap();
        let bindings: Vec<[BufferBinding<'_>; 2]> = (0..A_LEVELS as usize - 1)
            .map(|k| [read_only(&subs[k]), read_write(&subs[k + 1])])
            .collect();
        let dispatches: Vec<BufferDispatch<'_>> = bindings
            .iter()
            .enumerate()
            .map(|(k, pair)| {
                BufferDispatch::new_extent(&ts::box_u::DESCRIPTOR, extent_of(&subs[k + 1]), pair)
            })
            .collect();
        let passes = batch_passes_recorded();
        let submissions = device.gust_submissions();
        let (submitted, label) = match path {
            Path::DispatchBatch => {
                device.dispatch_batch(&dispatches).unwrap();
                (1, "dispatch_batch")
            }
            Path::EncodeBatch => {
                let mut recording = encoder(&device);
                let job = device.encode_batch(&mut recording, &dispatches).unwrap();
                submit_and_wait(&device, recording, job);
                (0, "encode_batch")
            }
            Path::Prepared => {
                let batch = device.prepare_batch(&dispatches).unwrap();
                let mut recording = encoder(&device);
                let job = device.encode_prepared(&mut recording, &batch).unwrap();
                submit_and_wait(&device, recording, job);
                (0, "prepare_batch + encode_prepared")
            }
        };
        assert_eq!(
            batch_passes_recorded() - passes,
            1,
            "{label}: four dependent dispatches are one compute pass"
        );
        assert_eq!(
            device.gust_submissions() - submissions,
            submitted,
            "{label}: the submissions of GUST's own"
        );
        for (level, want) in expected.iter().enumerate() {
            assert_eq!(
                &device.read_subtexture(&subs[level]).unwrap(),
                want,
                "{label}: level {level}"
            );
        }
        let sizes: Vec<(u32, u32)> = subs.iter().map(|s| (s.width(), s.height())).collect();
        assert_eq!(sizes, [(64, 16), (32, 8), (16, 4), (8, 2), (4, 1)]);
    }
}

// ---- the caller's raw passes ----

const RASTER: &str = r#"
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    return vec4<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
}

@group(0) @binding(0) var chain: texture_2d<f32>;
@group(0) @binding(1) var tri: sampler;

// A function of the pixel: x + 100 y + 5.
@fragment
fn fs_fill(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(f32(i32(p.x)) + 100.0 * f32(i32(p.y)) + 5.0, 0.0, 0.0, 1.0);
}

// Pixel x of the target is texel (0, 0) of level x of the whole chain.
@fragment
fn fs_levels(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    return textureLoad(chain, vec2<i32>(0, 0), i32(p.x));
}

// A trilinear sample between level 1 and level 2.
@fragment
fn fs_tri(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    return textureSampleLevel(chain, tri, vec2<f32>(0.5, 0.5), 1.5);
}
"#;

/// The caller's pipelines: a fill, a read of every level of a chain, and a trilinear sample of one.
struct Raster {
    fill: wgpu::RenderPipeline,
    levels: wgpu::RenderPipeline,
    trilinear: wgpu::RenderPipeline,
    levels_layout: wgpu::BindGroupLayout,
    trilinear_layout: wgpu::BindGroupLayout,
    device: wgpu::Device,
}

impl Raster {
    fn new(device: &HeadlessDevice) -> Self {
        let raw = device.wgpu_device();
        let module = raw.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("texsub shaders"),
            source: wgpu::ShaderSource::Wgsl(RASTER.into()),
        });
        let texture_entry = |filterable: bool| wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let levels_layout = raw.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("texsub levels layout"),
            entries: &[texture_entry(false)],
        });
        let trilinear_layout = raw.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("texsub trilinear layout"),
            entries: &[
                texture_entry(true),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let layout = |entries: &[Option<&wgpu::BindGroupLayout>]| {
            raw.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("texsub pipeline layout"),
                bind_group_layouts: entries,
                immediate_size: 0,
            })
        };
        let empty = layout(&[]);
        let with_levels = layout(&[Some(&levels_layout)]);
        let with_tri = layout(&[Some(&trilinear_layout)]);
        let pipeline = |layout: &wgpu::PipelineLayout, entry: &str, format: wgpu::TextureFormat| {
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
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        Self {
            fill: pipeline(&empty, "fs_fill", wgpu::TextureFormat::R32Float),
            levels: pipeline(&with_levels, "fs_levels", wgpu::TextureFormat::R32Float),
            trilinear: pipeline(&with_tri, "fs_tri", wgpu::TextureFormat::Rgba16Float),
            levels_layout,
            trilinear_layout,
            device: raw.clone(),
        }
    }

    fn begin<'e>(
        encoder: &'e mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
    ) -> wgpu::RenderPass<'e> {
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("texsub pass"),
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

    /// Renders `x + 100 y + 5` into `target`, a one-level, one-layer view (the view of a sub-resource).
    fn fill(&self, encoder: &mut wgpu::CommandEncoder, target: &wgpu::TextureView) {
        let mut pass = Self::begin(encoder, target);
        pass.set_pipeline(&self.fill);
        pass.draw(0..3, 0..1);
    }

    /// Pixel `x` of `target` becomes texel (0, 0) of level `x` of `chain` (the whole chain's own view).
    fn read_levels(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        chain: &wgpu::TextureView,
        target: &wgpu::TextureView,
    ) {
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("texsub levels bind group"),
            layout: &self.levels_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(chain),
            }],
        });
        let mut pass = Self::begin(encoder, target);
        pass.set_pipeline(&self.levels);
        pass.set_bind_group(0, &bind, &[]);
        pass.draw(0..3, 0..1);
    }

    /// A trilinear sample at level of detail 1.5 of `chain` into `target`.
    fn trilinear(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        chain: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
        target: &wgpu::TextureView,
    ) {
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("texsub trilinear bind group"),
            layout: &self.trilinear_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(chain),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        });
        let mut pass = Self::begin(encoder, target);
        pass.set_pipeline(&self.trilinear);
        pass.set_bind_group(0, &bind, &[]);
        pass.draw(0..3, 0..1);
    }
}

// ---- B: the three access forms over one R32Float chain, then the renderer samples the whole chain ----

const B_SIZE: u32 = 16;
const B_LEVELS: u32 = 4;

fn b_seed(level: u32, x: u32, y: u32) -> f32 {
    ((level + 1) * 100 + y * (B_SIZE >> level) + x) as f32
}

/// Breeze's chain through GUST kernels (V1 case 3): per level the three forms of V1, aggregate up and sample down,
/// each level of its own size. Values stay far below 2^24, so every step is exact and compared bit for bit with a host
/// loop. After GUST's compute passes, **a raw render pass of the caller's samples the whole chain** (its default
/// view, every level) in the same encoder, one submit, and `gust_submissions` does not move.
#[test]
fn the_three_access_forms_run_over_the_levels_of_one_chain_and_a_renderer_samples_all_of_it() {
    let device = device_handle();
    let texture = chain::<R32Float>(&device, B_SIZE, B_SIZE, all_uses(), B_LEVELS, 1);
    let subs = levels_of(&texture, 0);
    // The host model, level by level, and the same data in the texture.
    let mut model: Vec<Vec<f32>> = (0..B_LEVELS)
        .map(|level| {
            let side = B_SIZE >> level;
            (0..side * side)
                .map(|i| b_seed(level, i % side, i / side))
                .collect()
        })
        .collect();
    for (level, texels) in model.iter().enumerate() {
        device.write_subtexture(&subs[level], texels).unwrap();
    }
    // (a) level 0 read-write, level 1 write-only.
    {
        let side = B_SIZE / 2;
        for y in 0..side {
            for x in 0..side {
                let at = (2 * y * B_SIZE + 2 * x) as usize;
                let old = model[0][at];
                model[1][(y * side + x) as usize] = old * 2.0;
                model[0][at] = old + 1.0;
            }
        }
    }
    // (b) level 1 sampled, level 2 read-write.
    {
        let (src_side, side) = (B_SIZE / 2, B_SIZE / 4);
        for y in 0..side {
            for x in 0..side {
                let first = model[1][(2 * y * src_side + 2 * x) as usize];
                let second = model[1][((2 * y + 1) * src_side + 2 * x + 1) as usize];
                model[2][(y * side + x) as usize] += first + second;
            }
        }
    }
    // (c) level 1 read-write, level 2 sampled (sample down).
    {
        let (side, src_side) = (B_SIZE / 2, B_SIZE / 4);
        for y in 0..side {
            for x in 0..side {
                let below = model[2][((y / 2) * src_side + x / 2) as usize];
                model[1][(y * side + x) as usize] += below;
            }
        }
    }
    // (a) again, level 2 read-write, level 3 write-only.
    {
        let (src_side, side) = (B_SIZE / 4, B_SIZE / 8);
        for y in 0..side {
            for x in 0..side {
                let at = (2 * y * src_side + 2 * x) as usize;
                let old = model[2][at];
                model[3][(y * side + x) as usize] = old * 2.0;
                model[2][at] = old + 1.0;
            }
        }
    }

    let bindings = [
        [read_write(&subs[0]), read_write(&subs[1])],
        [read_only(&subs[1]), read_write(&subs[2])],
        [read_write(&subs[1]), read_only(&subs[2])],
        [read_write(&subs[2]), read_write(&subs[3])],
    ];
    let dispatches = [
        BufferDispatch::new_extent(
            &ts::rw_then_w::DESCRIPTOR,
            extent_of(&subs[1]),
            &bindings[0],
        ),
        BufferDispatch::new_extent(
            &ts::s_then_rw::DESCRIPTOR,
            extent_of(&subs[2]),
            &bindings[1],
        ),
        BufferDispatch::new_extent(
            &ts::rw_then_s::DESCRIPTOR,
            extent_of(&subs[1]),
            &bindings[2],
        ),
        BufferDispatch::new_extent(
            &ts::rw_then_w::DESCRIPTOR,
            extent_of(&subs[3]),
            &bindings[3],
        ),
    ];
    let raster = Raster::new(&device);
    let shot: GpuTexture2d<R32Float> = device
        .create_texture_2d(B_LEVELS, 1, TextureUse::TARGET)
        .unwrap();
    let submissions = device.gust_submissions();
    let mut recording = encoder(&device);
    let job = device.encode_batch(&mut recording, &dispatches).unwrap();
    raster.read_levels(&mut recording, texture.as_wgpu_view(), shot.as_wgpu_view());
    submit_and_wait(&device, recording, job);
    assert_eq!(
        device.gust_submissions(),
        submissions,
        "GUST's passes and the caller's pass went in one submission of the caller's"
    );
    for (level, want) in model.iter().enumerate() {
        assert_eq!(
            bits(&device.read_subtexture(&subs[level]).unwrap()),
            bits(want),
            "level {level} after the three forms"
        );
    }
    let seen = device.read_texture(&shot).unwrap();
    let corners: Vec<f32> = model.iter().map(|level| level[0]).collect();
    assert_eq!(
        bits(&seen),
        bits(&corners),
        "the renderer's pass saw every level's current texel (0, 0)"
    );
}

// ---- C: levels of different sizes ----

fn c_value(level: u32, x: u32, y: u32) -> f32 {
    (level * 1000 + y * 10 + x) as f32
}

/// R32Float 16 by 16 with levels 16, 8 and 4, each filled with its own values. For each level a kernel reads the
/// width and height it sees, every texel by `load`, and every texel centre by nearest `sample`: the sizes are 16, 8
/// and 4, and every value is that level's own, never another's.
#[test]
fn a_kernel_sees_the_size_and_the_values_of_the_level_it_is_bound_to() {
    let device = device_handle();
    let texture = chain::<R32Float>(&device, 16, 16, SAMPLED_STORAGE, 3, 1);
    let sampler = device
        .create_sampler(SamplerOptions::new(Filter::Nearest, Address::ClampToEdge))
        .unwrap();
    let subs = levels_of(&texture, 0);
    for (level, sub) in subs.iter().enumerate() {
        let level = level as u32;
        let (w, h) = (sub.width(), sub.height());
        assert_eq!((w, h), level_size(16, 16, level));
        let values: Vec<f32> = (0..h)
            .flat_map(|y| (0..w).map(move |x| c_value(level, x, y)))
            .collect();
        device.write_subtexture(sub, &values).unwrap();
        let out: GpuBuffer<f32> = device.create_typed_buffer(
            "out",
            &vec![-1.0f32; 2 + 2 * (w * h) as usize],
            GpuBufferAccess::ReadWrite,
        );
        let bindings = [
            read_only(sub),
            BufferBinding::read_write(&out).independent_length(),
        ];
        let samplers = [GpuSamplerBinding::new(&sampler)];
        device
            .dispatch_batch(&[BufferDispatch::new_extent(
                &ts::probe::DESCRIPTOR,
                extent_of(sub),
                &bindings,
            )
            .with_samplers(&samplers)])
            .unwrap();
        let read = device.read_typed_buffer(&out).unwrap();
        assert_eq!(
            (read[0], read[1]),
            (w as f32, h as f32),
            "level {level}: size"
        );
        let count = (w * h) as usize;
        assert_eq!(
            bits(&read[2..2 + count]),
            bits(&values),
            "level {level}: load"
        );
        assert_eq!(
            bits(&read[2 + count..]),
            bits(&values),
            "level {level}: a nearest sample at a texel centre is that texel"
        );
    }
}

// ---- D: a renderer draws into a level, a kernel reads it ----

/// A texture with all three uses: a raw render pass draws `x + 100 y + 5` into **level 1** through
/// `GpuSubTexture2d::as_wgpu_view` (a one-level view is attachment-legal), then a kernel in the same encoder reads
/// level 1 and writes level 2 (aggregate up). Level 1 holds the drawn values, level 2 their box sums, and level 0, which
/// nothing touched, is zeros.
#[test]
fn a_renderer_draws_into_one_level_and_a_kernel_reads_it_in_the_same_encoder() {
    let device = device_handle();
    let texture = chain::<R32Float>(&device, 16, 16, all_uses(), 3, 1);
    let subs = levels_of(&texture, 0);
    let raster = Raster::new(&device);
    let bindings = [read_only(&subs[1]), read_write(&subs[2])];
    let dispatch = [BufferDispatch::new_extent(
        &ts::box_f::DESCRIPTOR,
        extent_of(&subs[2]),
        &bindings,
    )];
    let mut recording = encoder(&device);
    raster.fill(&mut recording, subs[1].as_wgpu_view());
    let job = device.encode_batch(&mut recording, &dispatch).unwrap();
    submit_and_wait(&device, recording, job);
    let drawn: Vec<f32> = (0..8)
        .flat_map(|y| (0..8).map(move |x| (x + 100 * y + 5) as f32))
        .collect();
    assert_eq!(
        bits(&device.read_subtexture(&subs[1]).unwrap()),
        bits(&drawn),
        "level 1 holds what the renderer drew"
    );
    assert_eq!(
        bits(&device.read_subtexture(&subs[2]).unwrap()),
        bits(&host_box_f(&drawn, 8)),
        "level 2 is the kernel's box sum of level 1"
    );
    assert!(
        device
            .read_subtexture(&subs[0])
            .unwrap()
            .iter()
            .all(|texel| texel.to_bits() == 0),
        "level 0 was not touched"
    );
}

// ---- E: layers ----

fn e_seed(layer: u32, x: u32, y: u32) -> u32 {
    (layer + 1) * 1000 + y * 8 + x
}

/// A four-layer `R32Uint` layer table, 8 by 8. Layer 0 sampled with layer 1 read-write in one dispatch, the reverse in
/// the next, then a kernel that writes layers 1 to 3 from layer 0 (layer 0 is sampled by all three, each layer is
/// written by its own dispatch). Exact against a host loop. Then **2 layers by 3 levels** through `sub(level, layer)`:
/// every cell holds its own data, a box sum of each layer's level goes to the next level of the same layer, and
/// no cell of the other layer changes.
#[test]
fn layers_bind_one_at_a_time_and_a_layer_by_level_table_keeps_every_cell_apart() {
    let device = device_handle();
    let texture = chain::<R32Uint>(&device, 8, 8, SAMPLED_STORAGE, 1, 4);
    let layers: Vec<GpuSubTexture2d<'_, R32Uint>> =
        (0..4).map(|i| texture.layer(i).unwrap()).collect();
    let mut model: Vec<Vec<u32>> = (0..4)
        .map(|layer| {
            (0..64)
                .map(|i| e_seed(layer, i % 8, i / 8))
                .collect::<Vec<u32>>()
        })
        .collect();
    for (layer, texels) in model.iter().enumerate() {
        device.write_subtexture(&layers[layer], texels).unwrap();
    }
    let adds: Vec<GpuBuffer<u32>> = (1..4)
        .map(|i| device.create_typed_buffer("add", &[i * 10], GpuBufferAccess::ReadOnly))
        .collect();
    let grid = Extent::new(8, 8, 1);
    let mixes = [
        [read_only(&layers[0]), read_write(&layers[1])],
        [read_only(&layers[1]), read_write(&layers[0])],
    ];
    let plus: Vec<[BufferBinding<'_>; 3]> = (1..4)
        .map(|i| {
            [
                read_only(&layers[0]),
                read_write(&layers[i]),
                BufferBinding::read_only(&adds[i - 1]).independent_length(),
            ]
        })
        .collect();
    let mut dispatches = vec![
        BufferDispatch::new_extent(&ts::mix_sr::DESCRIPTOR, grid, &mixes[0]),
        BufferDispatch::new_extent(&ts::mix_sr::DESCRIPTOR, grid, &mixes[1]),
    ];
    dispatches.extend(
        plus.iter()
            .map(|bindings| BufferDispatch::new_extent(&ts::plus_u::DESCRIPTOR, grid, bindings)),
    );
    device.dispatch_batch(&dispatches).unwrap();
    // The host: layer 1 = 3 l1 + l0 + 1, then layer 0 = 3 l0 + (new l1) + 1, then layer i = l0 + 10 i.
    for i in 0..64 {
        model[1][i] = model[1][i] * 3 + model[0][i] + 1;
        model[0][i] = model[0][i] * 3 + model[1][i] + 1;
    }
    for layer in 1..4 {
        for i in 0..64 {
            model[layer][i] = model[0][i] + 10 * layer as u32;
        }
    }
    for (layer, want) in model.iter().enumerate() {
        assert_eq!(
            &device.read_subtexture(&layers[layer]).unwrap(),
            want,
            "layer {layer}"
        );
    }

    // 2 layers by 3 levels.
    let table = chain::<R32Uint>(&device, 8, 8, SAMPLED_STORAGE, 3, 2);
    let mut cells: Vec<Vec<Vec<u32>>> = Vec::new();
    for layer in 0..2 {
        let mut by_level = vec![seed_texels_u(0, layer, 8, 8)];
        for level in 1..3 {
            let (sw, sh) = level_size(8, 8, level - 1);
            let next = host_box_u(&by_level[level as usize - 1], sw, sh);
            by_level.push(next);
        }
        cells.push(by_level);
    }
    let subs: Vec<Vec<GpuSubTexture2d<'_, R32Uint>>> = (0..2)
        .map(|layer| {
            (0..3)
                .map(|level| table.sub(level, layer).unwrap())
                .collect()
        })
        .collect();
    for layer in 0..2usize {
        for level in 0..3usize {
            // The table starts with level 0 of each layer written and the other cells holding sentinels.
            let (w, h) = (subs[layer][level].width(), subs[layer][level].height());
            let texels = if level == 0 {
                cells[layer][0].clone()
            } else {
                vec![9; (w * h) as usize]
            };
            device
                .write_subtexture(&subs[layer][level], &texels)
                .unwrap();
        }
    }
    let table_bindings: Vec<[BufferBinding<'_>; 2]> = (0..2usize)
        .flat_map(|layer| {
            let subs = &subs;
            (0..2usize).map(move |level| {
                [
                    read_only(&subs[layer][level]),
                    read_write(&subs[layer][level + 1]),
                ]
            })
        })
        .collect();
    let table_dispatches: Vec<BufferDispatch<'_>> = table_bindings
        .iter()
        .enumerate()
        .map(|(n, bindings)| {
            let (layer, level) = (n / 2, n % 2);
            BufferDispatch::new_extent(
                &ts::box_u::DESCRIPTOR,
                extent_of(&subs[layer][level + 1]),
                bindings,
            )
        })
        .collect();
    // Order: (layer 0, level 0 to 1), (layer 0, 1 to 2), (layer 1, 0 to 1), (layer 1, 1 to 2): dependent in pairs.
    device.dispatch_batch(&table_dispatches).unwrap();
    for layer in 0..2usize {
        for level in 0..3usize {
            assert_eq!(
                device.read_subtexture(&subs[layer][level]).unwrap(),
                cells[layer][level],
                "cell (level {level}, layer {layer})"
            );
        }
    }
}

// ---- F: identity and refusals ----

fn aliased(error: Result<(), Error>) -> (String, String) {
    match error {
        Err(Error::AliasedBinding { first, second, .. }) => (first, second),
        other => panic!("expected AliasedBinding, got {other:?}"),
    }
}

/// The aliasing table of the plan: the identity is (texture, level, layer). Refused, each as
/// `Error::AliasedBinding` naming both parameters in order and **before any pipeline exists** (the cache is cold after
/// each): the same level twice with a write, a sampled level with the same level written, a plain texture with its own
/// `level(0)`. Accepted: one level sampled twice, two levels of one texture, two layers of one texture, a level of
/// another texture.
#[test]
fn the_identity_of_a_binding_is_its_texture_level_and_layer() {
    let device = device_handle();
    let texture = chain::<R32Uint>(&device, 8, 8, SAMPLED_STORAGE, 3, 2);
    let other = chain::<R32Uint>(&device, 8, 8, SAMPLED_STORAGE, 3, 2);
    let plain: GpuTexture2d<R32Uint> = device.create_texture_2d(8, 8, SAMPLED_STORAGE).unwrap();
    let grid = Extent::new(8, 8, 1);
    let small = Extent::new(4, 4, 1);

    // Refused: the same sub-resource, storage twice.
    let same = texture.sub(0, 0).unwrap();
    let bindings = [read_write(&same), read_write(&same)];
    let result = device.dispatch_batch(&[BufferDispatch::new_extent(
        &ts::swap_u::DESCRIPTOR,
        grid,
        &bindings,
    )]);
    assert_eq!(aliased(result), ("a".to_owned(), "b".to_owned()));
    assert_cold(&device, "the aliasing refusal of storage twice");

    // Refused: sampled plus storage of one level.
    let level_one = texture.sub(1, 0).unwrap();
    let bindings = [read_only(&level_one), read_write(&level_one)];
    let result = device.dispatch_batch(&[BufferDispatch::new_extent(
        &ts::box_u::DESCRIPTOR,
        small,
        &bindings,
    )]);
    assert_eq!(aliased(result), ("src".to_owned(), "dst".to_owned()));
    assert_cold(&device, "the aliasing refusal of sampled plus storage");

    // Refused: a plain texture and its own level 0 (one identity).
    let level_zero = plain.level(0).unwrap();
    let bindings = [read_only(&plain), read_write(&level_zero)];
    let result = device.dispatch_batch(&[BufferDispatch::new_extent(
        &ts::box_u::DESCRIPTOR,
        grid,
        &bindings,
    )]);
    assert_eq!(aliased(result), ("src".to_owned(), "dst".to_owned()));
    assert_cold(
        &device,
        "the aliasing refusal of a plain texture and its level 0",
    );

    // Accepted: sampled twice (one level, two parameters).
    let out: GpuBuffer<u32> =
        device.create_typed_buffer("out", &[0u32; 16], GpuBufferAccess::ReadWrite);
    let bindings = [
        read_only(&level_one),
        read_only(&level_one),
        BufferBinding::read_write(&out),
    ];
    device
        .dispatch_batch(&[BufferDispatch::new_extent(
            &ts::sum_u::DESCRIPTOR,
            small,
            &bindings,
        )])
        .unwrap();
    // Accepted: two levels of one texture.
    let next = texture.sub(2, 0).unwrap();
    let bindings = [read_only(&level_one), read_write(&next)];
    device
        .dispatch_batch(&[BufferDispatch::new_extent(
            &ts::box_u::DESCRIPTOR,
            extent_of(&next),
            &bindings,
        )])
        .unwrap();
    // Accepted: two layers of one texture, one level.
    let (first, second) = (texture.sub(1, 0).unwrap(), texture.sub(1, 1).unwrap());
    let bindings = [read_only(&first), read_write(&second)];
    let tiny = Extent::new(2, 2, 1);
    device
        .dispatch_batch(&[BufferDispatch::new_extent(
            &ts::box_u::DESCRIPTOR,
            tiny,
            &bindings,
        )])
        .unwrap();
    // Accepted: a level of another texture, the same level and layer.
    let elsewhere = other.sub(1, 0).unwrap();
    let bindings = [read_only(&level_one), read_write(&elsewhere)];
    device
        .dispatch_batch(&[BufferDispatch::new_extent(
            &ts::box_u::DESCRIPTOR,
            tiny,
            &bindings,
        )])
        .unwrap();
}

// ---- G: whole-chain refusals ----

fn is_subresource<T: std::fmt::Debug>(result: Result<T, Error>, what: &str) {
    match result {
        Err(Error::TextureSubresource { .. }) => {}
        other => panic!("{what}: expected TextureSubresource, got {other:?}"),
    }
}

/// A chain or an array bound whole is `Error::TextureSubresource` at submit, with nothing recorded (no pass, no
/// submission, a cold cache). `write_texture`, `read_texture` and `read_texture_async` on it are the same error, as are a
/// `level` or `layer` out of range and `from_texels_on` of a chain. The creation refusals (zero levels, too many, zero
/// layers, layers over the limit) and the refusal of `from_texels_on` happen before the pool is touched.
#[test]
fn a_whole_chain_or_array_is_refused_at_bind_and_at_transfer_and_the_pool_is_left_alone() {
    let device = device_handle();
    let mipped = chain::<R32Uint>(&device, 8, 8, SAMPLED_STORAGE, 3, 1);
    let layered = chain::<R32Uint>(&device, 8, 8, SAMPLED_STORAGE, 1, 3);
    let out: GpuBuffer<u32> =
        device.create_typed_buffer("out", &[0u32; 64], GpuBufferAccess::ReadWrite);
    let passes = batch_passes_recorded();
    let submissions = device.gust_submissions();
    for (name, texture) in [("mipped", &mipped), ("layered", &layered)] {
        let bindings = [
            read_only(texture.as_texture()),
            BufferBinding::read_write(&out),
        ];
        let result = device.dispatch_batch(&[BufferDispatch::new_extent(
            &ts::copy_out::DESCRIPTOR,
            Extent::new(8, 8, 1),
            &bindings,
        )]);
        is_subresource(result, &format!("{name} bound whole"));
        is_subresource(
            device.write_texture(texture.as_texture(), &[0u32; 64]),
            &format!("{name} write_texture"),
        );
        is_subresource(
            device.read_texture(texture.as_texture()),
            &format!("{name} read_texture"),
        );
        is_subresource(
            drive(device.read_texture_async(texture.as_texture())),
            &format!("{name} read_texture_async"),
        );
    }
    assert_eq!(batch_passes_recorded(), passes, "nothing was recorded");
    assert_eq!(
        device.gust_submissions(),
        submissions,
        "nothing was submitted"
    );
    assert_cold(&device, "the whole-chain refusals");

    // Out of range.
    is_subresource(mipped.level(3).map(|_| ()), "level 3 of 3");
    is_subresource(mipped.layer(1).map(|_| ()), "layer 1 of 1");
    is_subresource(layered.layer(3).map(|_| ()), "layer 3 of 3");
    is_subresource(layered.sub(0, 3).map(|_| ()), "sub(0, 3)");
    is_subresource(mipped.sub(3, 0).map(|_| ()), "sub(3, 0)");

    // Creation refusals leave the pool as it was.
    let pool = device.texture_pool();
    let before = pool.stats();
    let refused = |result: Result<OwnedTexture2d<R32Uint>, Error>| result.expect_err("refused");
    assert!(matches!(
        refused(OwnedTexture2d::zeroed_on(
            &device,
            16,
            16,
            options(SAMPLED_STORAGE, 0, 1)
        )),
        Error::TextureSize { .. }
    ));
    assert!(matches!(
        refused(OwnedTexture2d::uncleared_on(
            &device,
            16,
            16,
            options(SAMPLED_STORAGE, 6, 1)
        )),
        Error::TextureSize { .. }
    ));
    assert!(matches!(
        refused(OwnedTexture2d::uncleared_on(
            &device,
            16,
            16,
            options(SAMPLED_STORAGE, 1, 0)
        )),
        Error::TextureSize { .. }
    ));
    assert!(matches!(
        refused(OwnedTexture2d::uncleared_on(
            &device,
            16,
            16,
            options(SAMPLED_STORAGE, 1, 100_000)
        )),
        Error::DeviceLimit { .. }
    ));
    assert!(matches!(
        device
            .create_texture_2d_with::<R32Uint>(16, 16, options(SAMPLED_STORAGE, 6, 1))
            .err(),
        Some(Error::TextureSize { .. })
    ));
    is_subresource(
        OwnedTexture2d::<R32Uint>::from_texels_on(
            &device,
            8,
            8,
            options(SAMPLED_STORAGE, 2, 1),
            &[0u32; 64],
        ),
        "from_texels_on of a chain",
    );
    let after = pool.stats();
    assert_eq!(
        (
            after.hits,
            after.misses,
            after.zeroed,
            after.returned,
            after.free_textures,
            after.outstanding
        ),
        (
            before.hits,
            before.misses,
            before.zeroed,
            before.returned,
            before.free_textures,
            before.outstanding
        ),
        "the refusals came before the pool was touched"
    );
}

// ---- H: transfers per sub-resource ----

fn h_word(level: u32, layer: u32, index: u32) -> u32 {
    index.wrapping_mul(2_654_435_761) ^ (level << 24) ^ (layer << 28) ^ 0x5bd1_e995
}

/// Every level of every layer is written and read back whole, equal. The first texture is 130 by 4 with levels 130,
/// 65 and 32 wide (65 texels of `R32` are 260 bytes, padded to 512 in the staging row); the second is 3 by 8 with
/// 2 layers and a level that is one texel wide. Reading one level does not disturb another, the async read agrees, a
/// wrong count is `TextureSize`, and a plain texture's whole-texture calls are as before.
#[test]
fn each_level_and_layer_is_written_and_read_back_on_its_own() {
    let device = device_handle();
    for (width, height, levels, layers) in [(130, 4, 3, 1), (3, 8, 2, 2)] {
        let texture = chain::<R32Uint>(&device, width, height, SAMPLED_STORAGE, levels, layers);
        let mut wanted = Vec::new();
        for layer in 0..layers {
            for level in 0..levels {
                let sub = texture.sub(level, layer).unwrap();
                let (w, h) = level_size(width, height, level);
                assert_eq!((sub.width(), sub.height()), (w, h));
                let texels: Vec<u32> = (0..w * h).map(|i| h_word(level, layer, i)).collect();
                device.write_subtexture(&sub, &texels).unwrap();
                wanted.push((level, layer, texels));
            }
        }
        for (level, layer, texels) in &wanted {
            let sub = texture.sub(*level, *layer).unwrap();
            assert_eq!(
                &device.read_subtexture(&sub).unwrap(),
                texels,
                "{width}x{height}: level {level} layer {layer}"
            );
            assert_eq!(
                &drive(device.read_subtexture_async(&sub)).unwrap(),
                texels,
                "{width}x{height}: level {level} layer {layer} (async)"
            );
        }
        let sub = texture.sub(0, layers - 1).unwrap();
        assert!(
            matches!(
                device.write_subtexture(&sub, &[0u32]),
                Err(Error::TextureSize { .. })
            ),
            "a wrong count of texels is TextureSize"
        );
    }
    let plain: GpuTexture2d<R32Uint> = device.create_texture_2d(65, 5, SAMPLED_STORAGE).unwrap();
    let texels: Vec<u32> = (0..65 * 5).map(|i| h_word(0, 0, i)).collect();
    device.write_texture(&plain, &texels).unwrap();
    assert_eq!(device.read_texture(&plain).unwrap(), texels);
    assert_eq!(
        device.read_subtexture(&plain.level(0).unwrap()).unwrap(),
        texels,
        "level(0) of a plain texture is the texture"
    );
}

// ---- I: Rgba16Float, the rounding mode ----

fn f16_seed(level_texel: u32, channel: u32) -> f32 {
    // Steps of 2^-10 in [1, 2): exact in f16, and the mean of four of them needs two more bits.
    1.0 + ((level_texel * 5 + channel * 7) % 17) as f32 / 1024.0
}

/// The f16 value of a positive normal `value` under round toward zero, as an f32 (clears the 13 low mantissa bits).
fn f16_toward_zero(value: f32) -> f32 {
    f32::from_bits(value.to_bits() & !0x1fff)
}

/// The same under round up (toward positive infinity), for a positive normal `value`.
fn f16_up(value: f32) -> f32 {
    let bits = value.to_bits();
    if bits & 0x1fff == 0 {
        value
    } else {
        f32::from_bits((bits & !0x1fff) + 0x2000)
    }
}

/// An `Rgba16Float` chain (8 by 8, four levels) averaged by a kernel. Level 0 holds values the mean of four of which is
/// not representable in `f16`, so the store rounds. For each level the reference mean comes from the GPU's own read of
/// the level above, and each channel is counted against three modes: nearest even (`quantize`), round toward zero and
/// round up. The GPU's store rounding is the driver's: **what it did is printed, not asserted** (a D39 ledger row,
/// never a gate); the mode is identified only when one count equals the number of channels. What is asserted is only
/// that level 0 reads back what was written and that no texel is a NaN. The values stay inside f16's normal range,
/// where the bit tricks above are exact.
#[test]
fn an_rgba16_chain_records_which_rounding_the_store_used() {
    let device = device_handle();
    let texture = chain::<Rgba16Float>(&device, 8, 8, SAMPLED_STORAGE, 4, 1);
    let subs = levels_of(&texture, 0);
    let level0: Vec<Vec4> = (0..64)
        .map(|i| {
            Vec4::new(
                f16_seed(i, 0),
                f16_seed(i, 1),
                f16_seed(i, 2),
                f16_seed(i, 3),
            )
        })
        .collect();
    device.write_subtexture(&subs[0], &level0).unwrap();
    assert_eq!(
        bits4(&device.read_subtexture(&subs[0]).unwrap()),
        bits4(&level0),
        "level 0 is exact in f16"
    );
    let bindings: Vec<[BufferBinding<'_>; 2]> = (0..3)
        .map(|k| [read_only(&subs[k]), read_write(&subs[k + 1])])
        .collect();
    let dispatches: Vec<BufferDispatch<'_>> = bindings
        .iter()
        .enumerate()
        .map(|(k, pair)| {
            BufferDispatch::new_extent(&ts::box_avg::DESCRIPTOR, extent_of(&subs[k + 1]), pair)
        })
        .collect();
    device.dispatch_batch(&dispatches).unwrap();
    // Each level's reference mean is built from the GPU's own read of the level above (starting with level 0, which is
    // exact), so a level is compared on its own rounding and not on drift from the levels before it.
    let mut previous = level0;
    for level in 1..4usize {
        let side = 8usize >> level;
        let src_side = side * 2;
        let read = device.read_subtexture(&subs[level]).unwrap();
        assert!(
            read.iter()
                .all(|v| !(v.x.is_nan() || v.y.is_nan() || v.z.is_nan() || v.w.is_nan())),
            "level {level} holds numbers"
        );
        // Counts of channels equal to nearest even, round toward zero and round up.
        let (mut even, mut toward_zero, mut up, mut channels) = (0usize, 0usize, 0usize, 0usize);
        for y in 0..side {
            for x in 0..side {
                let at = |dx: usize, dy: usize| previous[(2 * y + dy) * src_side + 2 * x + dx];
                let (a, b, c, d) = (at(0, 0), at(1, 0), at(0, 1), at(1, 1));
                let means = [
                    (a.x + b.x + c.x + d.x) * 0.25,
                    (a.y + b.y + c.y + d.y) * 0.25,
                    (a.z + b.z + c.z + d.z) * 0.25,
                    (a.w + b.w + c.w + d.w) * 0.25,
                ];
                let got = read[y * side + x];
                let got = [got.x, got.y, got.z, got.w];
                let nearest =
                    Rgba16Float::quantize(Vec4::new(means[0], means[1], means[2], means[3]));
                let nearest = [nearest.x, nearest.y, nearest.z, nearest.w];
                for channel in 0..4 {
                    channels += 1;
                    even += usize::from(got[channel].to_bits() == nearest[channel].to_bits());
                    toward_zero += usize::from(
                        got[channel].to_bits() == f16_toward_zero(means[channel]).to_bits(),
                    );
                    up += usize::from(got[channel].to_bits() == f16_up(means[channel]).to_bits());
                }
            }
        }
        eprintln!(
            "rgba16 store rounding, level {level}: of {channels} channels, nearest even {even}, toward zero {toward_zero}, up {up}"
        );
        previous = read;
    }
}

// ---- J: the pool ----

fn pooled<F: TextureFormat>(
    device: &DeviceHandle,
    size: u32,
    levels: u32,
    layers: u32,
) -> OwnedTexture2d<F> {
    OwnedTexture2d::uncleared_on(device, size, size, options(SAMPLED_STORAGE, levels, layers))
        .unwrap()
}

/// The key has a field for the levels and one for the layers, so a chain never takes a plain texture's allocation or
/// the other way round; a recycled chain is the same allocation and its sub-views are the same view objects (which is
/// what lets a prepared batch reuse its bind group); the bytes count every level and layer; `release_idle_size` drops
/// idle chains of a base size; a prepared batch and an encoded job that bind a level hold the chain's lease after
/// the owner drops it; and handing out and taking a chain makes no submission of GUST's own.
#[test]
fn a_chain_is_a_pool_key_of_its_own_and_a_recycled_one_keeps_its_views_and_leases() {
    let device = device_handle();
    let pool = device.texture_pool();
    let submissions = device.gust_submissions();

    // A recycled chain is the same allocation with the same views.
    let first = pooled::<R32Float>(&device, 16, 3, 1);
    let raw = first.as_wgpu_texture().clone();
    let view = first.level(1).unwrap().as_wgpu_view().clone();
    assert!(
        first.level(1).unwrap().as_wgpu_view() == &view,
        "two calls of level(1) give the same view object"
    );
    drop(first);
    let stats = pool.stats();
    assert_eq!((stats.misses, stats.free_textures), (1, 1));
    assert_eq!(stats.free_bytes, 4 * (256 + 64 + 16), "every level counts");

    // A different key in each field does not take it.
    let plain = pooled::<R32Float>(&device, 16, 1, 1);
    let two_levels = pooled::<R32Float>(&device, 16, 2, 1);
    let layered = pooled::<R32Float>(&device, 16, 3, 2);
    let stats = pool.stats();
    assert_eq!(
        (stats.hits, stats.misses, stats.free_textures),
        (0, 4, 1),
        "levels, layers and a plain texture are keys of their own"
    );
    assert_eq!(
        stats.outstanding_bytes,
        4 * 256 + 4 * (256 + 64) + 2 * 4 * (256 + 64 + 16),
        "outstanding bytes count every level of every layer"
    );
    let again = pooled::<R32Float>(&device, 16, 3, 1);
    assert!(again.as_wgpu_texture() == &raw, "the same allocation");
    assert!(
        again.level(1).unwrap().as_wgpu_view() == &view,
        "the recycled chain hands out the same view object"
    );
    assert_eq!(pool.stats().hits, 1);

    // release_idle_size drops idle chains of that base size.
    drop((plain, two_levels, layered, again));
    assert_eq!(pool.stats().free_textures, 4);
    let released = pool.release_idle_size(16, 16);
    assert!(released > 0);
    assert_eq!(pool.stats().free_textures, 0);

    // A prepared batch that binds a level holds the lease after the owner drops it.
    let texture = pooled::<R32Float>(&device, 16, 3, 1);
    let batch = {
        let subs = levels_of(&texture, 0);
        let bindings = [read_only(&subs[0]), read_write(&subs[1])];
        device
            .prepare_batch(&[BufferDispatch::new_extent(
                &ts::box_f::DESCRIPTOR,
                extent_of(&subs[1]),
                &bindings,
            )])
            .unwrap()
    };
    drop(texture);
    let stats = pool.stats();
    assert_eq!(
        (stats.free_textures, stats.outstanding),
        (0, 1),
        "the batch holds the chain"
    );
    device.submit_prepared(&batch).unwrap().wait().unwrap();
    drop(batch);
    assert_eq!(
        pool.stats().free_textures,
        1,
        "dropping the batch returns the chain"
    );

    // An encoded job holds it too.
    let texture = pooled::<R32Float>(&device, 16, 3, 1);
    let mut recording = encoder(&device);
    let job = {
        let subs = levels_of(&texture, 0);
        let bindings = [read_only(&subs[0]), read_write(&subs[1])];
        device
            .encode_batch(
                &mut recording,
                &[BufferDispatch::new_extent(
                    &ts::box_f::DESCRIPTOR,
                    extent_of(&subs[1]),
                    &bindings,
                )],
            )
            .unwrap()
    };
    drop(texture);
    assert_eq!(
        pool.stats().outstanding,
        1,
        "the encoded job holds the chain"
    );
    submit_and_wait(&device, recording, job);
    let stats = pool.stats();
    assert_eq!((stats.outstanding, stats.free_textures), (0, 1));

    assert_eq!(
        device.gust_submissions() - submissions,
        1,
        "only the prepared batch's own submission counted: handing out and taking chains makes none"
    );
}

// ---- K: launch paths ----

/// One small kernel through every accepting path with a level (layer 1 of level 1) bound: the typed call,
/// `dispatch_batch`, `submit_batch_read`, `encode_batch`, `prepare_batch` with `encode_prepared` (twice, the same
/// views) and `submit_prepared`, `encode_dispatch_indirect` (m15.texpaths), and a `PairedBatch` over two chains. Every
/// path gives the host loop's values. The refusal that a whole texture gets from a staged graph node is the same for a
/// level.
#[test]
fn every_accepting_launch_path_takes_a_level_and_the_refusals_are_those_of_a_whole_texture() {
    let device = device_handle();
    let texture = chain::<R32Uint>(&device, 8, 8, SAMPLED_STORAGE, 2, 2);
    let sub = texture.sub(1, 1).unwrap();
    let seed = seed_texels_u(1, 1, 4, 4);
    device.write_subtexture(&sub, &seed).unwrap();
    let grid = extent_of(&sub);
    let out: GpuBuffer<u32> =
        device.create_typed_buffer("out", &[0u32; 16], GpuBufferAccess::ReadWrite);
    let reset = || {
        device.write_subtexture(&sub, &seed).unwrap();
    };

    // The typed call.
    ts::bump::dispatch_extent(&*device, grid, &sub).unwrap();
    let bumped: Vec<u32> = seed.iter().map(|v| v + 1).collect();
    assert_eq!(device.read_subtexture(&sub).unwrap(), bumped, "typed call");
    reset();

    let bindings = [read_only(&sub), BufferBinding::read_write(&out)];
    let dispatch = [BufferDispatch::new_extent(
        &ts::copy_out::DESCRIPTOR,
        grid,
        &bindings,
    )];
    let check = |label: &str| {
        let words = device.read_typed_buffer(&out).unwrap();
        assert_eq!(words, seed, "{label}");
    };
    // Every path starts from a cleared output, so a path that ran nothing cannot pass.
    let clear = || device.write_typed_buffer(&out, &[0u32; 16]).unwrap();
    clear();
    device.dispatch_batch(&dispatch).unwrap();
    check("dispatch_batch");

    clear();
    let pending = device
        .submit_batch_read(&dispatch, &[], &out)
        .unwrap()
        .wait(&device)
        .unwrap();
    assert_eq!(pending, seed, "submit_batch_read");

    clear();
    let mut recording = encoder(&device);
    let job = device.encode_batch(&mut recording, &dispatch).unwrap();
    submit_and_wait(&device, recording, job);
    check("encode_batch");

    let batch = device.prepare_batch(&dispatch).unwrap();
    for round in 0..2 {
        clear();
        let mut recording = encoder(&device);
        let job = device.encode_prepared(&mut recording, &batch).unwrap();
        submit_and_wait(&device, recording, job);
        check(&format!("encode_prepared, run {round}"));
    }
    clear();
    device.submit_prepared(&batch).unwrap().wait().unwrap();
    check("submit_prepared");

    // A PairedBatch over two chains: each step reads level 1 of one and writes level 1 of the other, plus one.
    let pair_a = chain::<R32Uint>(&device, 8, 8, SAMPLED_STORAGE, 2, 1);
    let pair_b = chain::<R32Uint>(&device, 8, 8, SAMPLED_STORAGE, 2, 1);
    device
        .write_subtexture(&pair_a.level(1).unwrap(), &seed)
        .unwrap();
    let mut pair = DoubleBuffer::new(pair_a, pair_b);
    let paired = PairedBatch::new(&device, &pair, |read, write| {
        let (read, write) = (read.level(1)?, write.level(1)?);
        let bindings = [read_only(&read), read_write(&write)];
        device.prepare_batch(&[BufferDispatch::new_extent(
            &ts::inc_u::DESCRIPTOR,
            Extent::new(4, 4, 1),
            &bindings,
        )])
    })
    .unwrap();
    for _ in 0..3 {
        paired.submit(&device, &mut pair).unwrap().wait().unwrap();
    }
    let three: Vec<u32> = seed.iter().map(|v| v + 3).collect();
    assert_eq!(
        device
            .read_subtexture(&pair.read().level(1).unwrap())
            .unwrap(),
        three,
        "PairedBatch, three steps"
    );

    // Refusals: the same as for a whole texture.
    let plain: GpuTexture2d<R32Uint> = device.create_texture_2d(4, 4, SAMPLED_STORAGE).unwrap();
    let on_plain = [read_only(&plain), BufferBinding::read_write(&out)];
    let graph_error = |bindings: &[BufferBinding<'_>]| {
        let mut graph = StagedGraph::new();
        graph.dispatch(
            BufferDispatch::new_extent(&ts::copy_out::DESCRIPTOR, grid, bindings),
            &[],
        );
        match device.execute_graph(&graph) {
            Err(Error::UnsupportedParameter { name, kind }) => (name, kind),
            other => panic!("expected UnsupportedParameter, got {:?}", other.err()),
        }
    };
    assert_eq!(graph_error(&bindings), graph_error(&on_plain));
    assert_eq!(graph_error(&bindings).1, ParameterKind::Texture);
    // The indirect dispatch (m15.texpaths, T5a) takes a texture kernel: a level gives what a whole texture gives, and
    // both equal the host's seed (the output buffer is independent, the texture has no length).
    device.write_texture(&plain, &seed).unwrap();
    let args = gust_wgpu::GpuVec::<u32>::from_slice_with_use_on(
        &device,
        &[1, 1, 1],
        gust_wgpu::RenderUse::INDIRECT,
    )
    .unwrap();
    let indirect = |texture: BufferBinding<'_>| {
        clear();
        let bindings = [
            texture,
            BufferBinding::read_write(&out).independent_length(),
        ];
        let mut recording = encoder(&device);
        let job = device
            .encode_dispatch_indirect(
                &mut recording,
                &BufferDispatch::new_extent(&ts::copy_out::DESCRIPTOR, grid, &bindings),
                args.as_buffer(),
                0,
            )
            .unwrap();
        submit_and_wait(&device, recording, job);
        device.read_typed_buffer(&out).unwrap()
    };
    assert_eq!(indirect(read_only(&sub)), seed, "indirect, a level");
    assert_eq!(
        indirect(read_only(&plain)),
        seed,
        "indirect, a whole texture"
    );
}

// ---- L: the sampler's mip filter ----

fn feature_device() -> HeadlessDevice {
    HeadlessDevice::with_options(
        DeviceOptions::default()
            .with_backends(wgpu::Backends::VULKAN)
            .with_adapter(AdapterChoice::HighPerformance)
            .with_limits(LimitsPolicy::Default)
            .with_features(FeaturesPolicy::Adapter),
    )
    .expect("Vulkan adapter required; this test must not silently skip")
}

fn sample_mid(
    device: &HeadlessDevice,
    texture: &GpuSubTexture2d<'_, Rgba16Float>,
    sampler: &gust_wgpu::GpuSampler,
) -> Result<Vec<f32>, Error> {
    let out: GpuBuffer<f32> =
        device.create_typed_buffer("out", &[-1.0f32], GpuBufferAccess::ReadWrite);
    let bindings = [read_only(texture), BufferBinding::read_write(&out)];
    let samplers = [GpuSamplerBinding::new(sampler)];
    device.dispatch_batch(&[
        BufferDispatch::new(&ts::sample_mid::DESCRIPTOR, 1, &bindings).with_samplers(&samplers),
    ])?;
    device.read_typed_buffer(&out)
}

/// A sampler with a linear mip filter is created on any device. Bound on the non-filtering layout (a device without
/// `float32-filterable`) it is **GUST's own `Error::TextureFilter`**, named for the parameter and the mip filter, before
/// wgpu's `create_bind_group` could refuse it in its words; on a device that has the feature the same sampler binds.
/// A nearest mip filter binds everywhere. And a raw pass samples a three-level `Rgba16Float` chain (levels hold 1, 5
/// and 9) trilinearly at level of detail 1.5: between level 1 and level 2, the middle, 7, within the bound of a
/// hardware filter (8 fractional bits of the range, plus two units in the last place of the largest value).
#[test]
fn a_linear_mip_filter_is_refused_on_the_non_filtering_layout_and_a_trilinear_pass_reads_between_levels()
 {
    let device = device_handle();
    let texture = chain::<Rgba16Float>(&device, 8, 8, TextureUse::SAMPLED, 3, 1);
    let subs = levels_of(&texture, 0);
    for (level, sub) in subs.iter().enumerate() {
        let value = [1.0f32, 5.0, 9.0][level];
        let texels =
            vec![Vec4::new(value, value, value, 1.0); (sub.width() * sub.height()) as usize];
        device.write_subtexture(sub, &texels).unwrap();
    }
    let mip_linear =
        SamplerOptions::new(Filter::Nearest, Address::ClampToEdge).with_mip_filter(Filter::Linear);
    let trilinear = device.create_sampler(mip_linear).unwrap();
    assert_eq!(trilinear.options().mip_filter, Filter::Linear);
    match sample_mid(&device, &subs[0], &trilinear) {
        Err(Error::TextureFilter {
            parameter,
            filter,
            feature,
        }) => {
            assert_eq!(parameter, "filter");
            assert_eq!(filter, Filter::Linear);
            assert_eq!(feature, "float32-filterable");
        }
        other => panic!("expected TextureFilter, got {other:?}"),
    }
    assert_cold(&device, "the mip filter refusal");
    let nearest = device.create_sampler(SamplerOptions::default()).unwrap();
    assert_eq!(sample_mid(&device, &subs[1], &nearest).unwrap(), [5.0]);

    // With the feature, when the adapter has it: bound and level 0 of the level is sampled.
    let featured = feature_device();
    let owned = featured
        .create_texture_2d_with::<Rgba16Float>(8, 8, options(TextureUse::SAMPLED, 3, 1))
        .unwrap();
    let sub = owned.level(2).unwrap();
    featured
        .write_subtexture(&sub, &[Vec4::new(9.0, 9.0, 9.0, 1.0); 4])
        .unwrap();
    let tri = featured.create_sampler(mip_linear).unwrap();
    let result = sample_mid(&featured, &sub, &tri);
    eprintln!(
        "mip filter, kernel sample: float32-filterable is {}",
        featured.float32_filterable()
    );
    if featured.float32_filterable() {
        assert_eq!(
            result.unwrap(),
            [9.0],
            "a kernel's sample reads the bound level"
        );
    } else {
        assert!(
            matches!(result, Err(Error::TextureFilter { .. })),
            "{result:?}"
        );
    }

    // The raw trilinear pass, over the whole chain, on the default device (Rgba16Float filters everywhere).
    let raster = Raster::new(&device);
    let target: GpuTexture2d<Rgba16Float> =
        device.create_texture_2d(1, 1, TextureUse::TARGET).unwrap();
    let mut recording = encoder(&device);
    raster.trilinear(
        &mut recording,
        texture.as_wgpu_view(),
        trilinear.as_wgpu_sampler(),
        target.as_wgpu_view(),
    );
    device.wgpu_queue().submit([recording.finish()]);
    let read = device.read_texture(&target).unwrap();
    let bound = 4.0 / 256.0 + 2.0 * (1.0 / 128.0);
    assert!(
        (read[0].x - 7.0).abs() <= bound,
        "trilinear at level of detail 1.5 between 5 and 9: {} (bound {bound})",
        read[0].x
    );
}

// ---- M: the no-change guard ----

/// A plain texture reports one level and one layer, its wgpu texture has exactly that descriptor, its `level(0)` is the
/// texture (the same view object, the same results through a kernel), and the sub-resource's own size is the
/// texture's.
#[test]
fn a_plain_texture_is_one_level_and_one_layer_and_its_level_zero_is_the_texture() {
    let device = device_handle();
    let plain: GpuTexture2d<R32Uint> = device.create_texture_2d(8, 4, SAMPLED_STORAGE).unwrap();
    assert_eq!((plain.mip_levels(), plain.layers()), (1, 1));
    let raw = plain.as_wgpu_texture();
    assert_eq!(
        (
            raw.mip_level_count(),
            raw.depth_or_array_layers(),
            raw.dimension()
        ),
        (1, 1, wgpu::TextureDimension::D2)
    );
    let texels = seed_texels_u(0, 0, 8, 4);
    device.write_texture(&plain, &texels).unwrap();
    let level = plain.level(0).unwrap();
    assert_eq!((level.width(), level.height()), (8, 4));
    assert!(
        level.as_wgpu_view() == plain.as_wgpu_view(),
        "level(0) of a plain texture is its own view"
    );
    assert!(plain.layer(1).is_err() && plain.level(1).is_err());
    let out: GpuBuffer<u32> =
        device.create_typed_buffer("out", &[0u32; 32], GpuBufferAccess::ReadWrite);
    let mut results = Vec::new();
    for binding in [read_only(&plain), read_only(&level)] {
        let bindings = [binding, BufferBinding::read_write(&out)];
        device
            .dispatch_batch(&[BufferDispatch::new_extent(
                &ts::copy_out::DESCRIPTOR,
                Extent::new(8, 4, 1),
                &bindings,
            )])
            .unwrap();
        results.push(device.read_typed_buffer(&out).unwrap());
        device.write_typed_buffer(&out, &[0u32; 32]).unwrap();
    }
    assert_eq!(results[0], texels);
    assert_eq!(results[0], results[1]);
}

// ---- N: a pixel kernel binds a level ----

/// A `pixel` kernel (a render pass of GUST's own over a full-screen triangle) takes a texture parameter: a level of a
/// chain is bound to it and the kernel reads that level's own texels.
#[test]
fn a_pixel_kernel_reads_a_level_of_a_chain() {
    let device = device_handle();
    let texture = chain::<R32Uint>(&device, 8, 8, SAMPLED_STORAGE, 3, 1);
    let sub = texture.level(1).unwrap();
    let texels = seed_texels_u(1, 0, 4, 4);
    device.write_subtexture(&sub, &texels).unwrap();
    let out: GpuBuffer<u32> =
        device.create_typed_buffer("out", &[0u32; 16], GpuBufferAccess::ReadWrite);
    let bindings = [read_only(&sub), BufferBinding::read_write(&out)];
    device
        .dispatch_batch(&[BufferDispatch::new(
            &ts::pixel_copy::DESCRIPTOR,
            16,
            &bindings,
        )])
        .unwrap();
    assert_eq!(device.read_typed_buffer(&out).unwrap(), texels);
}
