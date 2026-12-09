//! The filterable layout by bound format (slice m15.texfilter, M15 item 2, S6; Gpu tier, RTX 5090).
//!
//! A device opened without `float32-filterable` (`HeadlessDevice::new`, the default policy: the default browser device
//! is of this kind) filters the 16-bit float formats. A launch whose bound sampled float textures are all of such a
//! format takes the second layout variant of the cached kernel (every sampled float entry filterable, every sampler
//! `Filtering`); a launch that binds a 32-bit float texture keeps the device's own variant, where a linear sampler is
//! `Error::TextureFilter`.
//!
//! Every GPU value is compared against an independent host reference that applies the bilinear filter by hand in `f64`
//! from the texels alone (it shares no code with the twin), within `linear_error_bound`; the twin is run beside it.
//! What is pinned:
//!
//! - Linear `sample` of `R16Float`, `Rg16Float` and `Rgba16Float` on a device without the feature.
//! - A 32-bit float texture with a linear sampler (or a linear mip filter) is `Error::TextureFilter`, before compiling.
//! - Mixed bindings: one kernel with a 16-bit and a second sampled parameter, bound per launch to 16-bit and then
//!   32-bit textures.
//! - A level view of a mip chain, and an adopted texture.
//! - Launches that alternate the two variants keep both: the cache counts the variant once.
//! - A device with the feature behaves as before and builds no second variant.
//! - A prepared launch (`prepare_batch` and `encode_prepared`) filters a 16-bit texture linearly, and so does an
//!   indirect one (`encode_dispatch_indirect`).
//! - A nearest-only launch builds no variant; `precompile` builds the variant of a kernel with a sampler.
#![cfg_attr(not(target_arch = "wasm32"), allow(clippy::disallowed_methods))]

mod common;

use common::{assert_cold, device, device_handle};

use gust::{
    Access, LengthRule, Resource, TextureUse,
    cpu::{CpuDevice, texture::linear_error_bound},
    math::{Vec2, Vec4},
    texture::{
        Address, Filter, R16Float, R32Float, Rg16Float, Rgba16Float, Rgba32Float, SamplerOptions,
        TextureFormat, TextureOptions,
    },
};
use gust_wgpu::{
    AdapterChoice, BufferBinding, BufferDispatch, DeviceOptions, Error, FeaturesPolicy, GpuBuffer,
    GpuBufferAccess, GpuSampler, GpuSamplerBinding, GpuTexture2d, GpuVec, HeadlessDevice,
    LimitsPolicy, OwnedTexture2d, RenderUse, wgpu,
};

const W: u32 = 7;
const H: u32 = 5;

#[allow(clippy::too_many_arguments)]
#[gust::gpu_module]
mod filt {
    /// `out[i] = src.sample(filter, us[i], vs[i])`, one channel.
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn lin_one(
        id: SV_DispatchThreadID,
        src: Texture2D<f32>,
        filter: Sampler,
        us: StructuredBuffer<f32>,
        vs: StructuredBuffer<f32>,
        mut out: RWStructuredBuffer<f32>,
    ) {
        let i = id.x;
        if i < out.len() {
            out[i] = src.sample(filter, us[i], vs[i]);
        }
    }

    /// The same, two channels.
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn lin_two(
        id: SV_DispatchThreadID,
        src: Texture2D<Vec2>,
        filter: Sampler,
        us: StructuredBuffer<f32>,
        vs: StructuredBuffer<f32>,
        mut out: RWStructuredBuffer<Vec2>,
    ) {
        let i = id.x;
        if i < out.len() {
            out[i] = src.sample(filter, us[i], vs[i]);
        }
    }

    /// The same, four channels.
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn lin_four(
        id: SV_DispatchThreadID,
        src: Texture2D<Vec4>,
        filter: Sampler,
        us: StructuredBuffer<f32>,
        vs: StructuredBuffer<f32>,
        mut out: RWStructuredBuffer<Vec4>,
    ) {
        let i = id.x;
        if i < out.len() {
            out[i] = src.sample(filter, us[i], vs[i]);
        }
    }

    /// Two sampled one-channel textures and two samplers: `a` through `lin`, `b` through `near`.
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn mixed(
        id: SV_DispatchThreadID,
        a: Texture2D<f32>,
        b: Texture2D<f32>,
        lin: Sampler,
        near: Sampler,
        us: StructuredBuffer<f32>,
        vs: StructuredBuffer<f32>,
        mut out_a: RWStructuredBuffer<f32>,
        mut out_b: RWStructuredBuffer<f32>,
    ) {
        let i = id.x;
        if i < out_a.len() {
            out_a[i] = a.sample(lin, us[i], vs[i]);
            out_b[i] = b.sample(near, us[i], vs[i]);
        }
    }
}

// ---- the inputs and the independent reference ----

/// Channel `c` of the texel `(x, y)`: a multiple of 1/4 in `[-2, 5.75]`, exact in `f16` and in `f32`.
fn texel(c: u32, x: u32, y: u32) -> f32 {
    (((x * 7 + y * 13 + c * 5) % 32) as f32) / 4.0 - 2.0
}

fn ones(w: u32, h: u32) -> Vec<f32> {
    (0..w * h).map(|i| texel(0, i % w, i / w)).collect()
}

fn twos(w: u32, h: u32) -> Vec<Vec2> {
    (0..w * h)
        .map(|i| Vec2::new(texel(0, i % w, i / w), texel(1, i % w, i / w)))
        .collect()
}

fn fours(w: u32, h: u32) -> Vec<Vec4> {
    (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            Vec4::new(
                texel(0, x, y),
                texel(1, x, y),
                texel(2, x, y),
                texel(3, x, y),
            )
        })
        .collect()
}

fn quad_bits(values: &[Vec4]) -> Vec<[u32; 4]> {
    values
        .iter()
        .map(|v| [v.x, v.y, v.z, v.w].map(f32::to_bits))
        .collect()
}

/// Whether `texel` is one of the texels of the `W` x `H` texture [`fours`] makes (a nearest read).
fn is_texel(texel: &Vec4) -> bool {
    quad_bits(&fours(W, H)).contains(&quad_bits(std::slice::from_ref(texel))[0])
}

/// 64 sample points: fractional positions inside the texture and some outside it (clamped).
fn coordinates() -> (Vec<f32>, Vec<f32>) {
    let mut us = Vec::new();
    let mut vs = Vec::new();
    for j in 0..8 {
        for i in 0..8 {
            us.push(-0.1 + 1.2 * (i as f32 + 0.37) / 8.0);
            vs.push(-0.1 + 1.2 * (j as f32 + 0.61) / 8.0);
        }
    }
    (us, vs)
}

/// The bilinear value of channel `c` at `(u, v)` under clamp-to-edge, in `f64`, from the texels alone, and the four
/// texels it blends (for the error bound).
fn reference(w: u32, h: u32, channel: &dyn Fn(u32, u32) -> f32, u: f32, v: f32) -> (f64, [f32; 4]) {
    let x = f64::from(u).clamp(0.0, 1.0) * f64::from(w) - 0.5;
    let y = f64::from(v).clamp(0.0, 1.0) * f64::from(h) - 0.5;
    let (i0, j0) = (x.floor() as i64, y.floor() as i64);
    let (fx, fy) = (x - x.floor(), y - y.floor());
    let at = |i: i64, j: i64| {
        channel(
            i.clamp(0, i64::from(w) - 1) as u32,
            j.clamp(0, i64::from(h) - 1) as u32,
        )
    };
    let t = [
        at(i0, j0),
        at(i0 + 1, j0),
        at(i0, j0 + 1),
        at(i0 + 1, j0 + 1),
    ];
    let lerp = |a: f32, b: f32, f: f64| f64::from(a) + (f64::from(b) - f64::from(a)) * f;
    let top = lerp(t[0], t[1], fx);
    let bottom = lerp(t[2], t[3], fx);
    (top + (bottom - top) * fy, t)
}

/// Every sample of every channel is within the bound of the reference. `got(n, c)` is sample `n`, channel `c`. Returns
/// how many samples are further from every one of their four texels than twice the bound: the filter really blended.
#[track_caller]
fn assert_linear(
    label: &str,
    (w, h): (u32, u32),
    channels: u32,
    got: &dyn Fn(usize, u32) -> f32,
) -> usize {
    let (us, vs) = coordinates();
    let mut blended = 0;
    for n in 0..us.len() {
        for c in 0..channels {
            let channel = |x: u32, y: u32| texel(c, x, y);
            let (want, corners) = reference(w, h, &channel, us[n], vs[n]);
            let bound = f64::from(linear_error_bound(corners));
            let value = f64::from(got(n, c));
            assert!(
                (value - want).abs() <= bound,
                "{label}: sample {n} at ({}, {}) channel {c}: got {value}, reference {want}, bound {bound}",
                us[n],
                vs[n]
            );
            if c == 0
                && corners
                    .iter()
                    .all(|t| (f64::from(*t) - want).abs() > 2.0 * bound)
            {
                blended += 1;
            }
        }
    }
    blended
}

// ---- devices, textures, samplers ----

fn linear_options() -> SamplerOptions {
    SamplerOptions::new(Filter::Linear, Address::ClampToEdge)
}

fn nearest_options() -> SamplerOptions {
    SamplerOptions::new(Filter::Nearest, Address::ClampToEdge)
}

/// A device without `float32-filterable`: the default policy.
fn plain() -> HeadlessDevice {
    let device = device();
    assert!(
        !device.float32_filterable(),
        "the default device enables no optional feature"
    );
    device
}

/// A device with `FeaturesPolicy::Adapter`: `float32-filterable` when the adapter offers it.
fn featured() -> HeadlessDevice {
    HeadlessDevice::with_options(
        DeviceOptions::default()
            .with_backends(wgpu::Backends::VULKAN)
            .with_adapter(AdapterChoice::HighPerformance)
            .with_limits(LimitsPolicy::Default)
            .with_features(FeaturesPolicy::Adapter),
    )
    .expect("Vulkan adapter required; this test must not silently skip")
}

fn texture<F: TextureFormat>(
    device: &HeadlessDevice,
    w: u32,
    h: u32,
    texels: &[F::Texel],
) -> GpuTexture2d<F> {
    let texture: GpuTexture2d<F> = device.create_texture_2d(w, h, TextureUse::SAMPLED).unwrap();
    device.write_texture(&texture, texels).unwrap();
    texture
}

fn sampler(device: &HeadlessDevice, options: SamplerOptions) -> GpuSampler {
    device.create_sampler(options).unwrap()
}

fn input(device: &HeadlessDevice, name: &str, values: &[f32]) -> GpuBuffer<f32> {
    device.create_typed_buffer(name, values, GpuBufferAccess::ReadOnly)
}

fn output<T: gust::GpuPod + Default + Copy>(device: &HeadlessDevice) -> GpuBuffer<T> {
    device.create_typed_buffer("out", &[T::default(); 64], GpuBufferAccess::ReadWrite)
}

/// Linear (or `options`) `sample` of a one-channel texture over the 64 coordinates.
fn run_one<F: TextureFormat<Texel = f32>>(
    device: &HeadlessDevice,
    texture: &GpuTexture2d<F>,
    sampler: &GpuSampler,
) -> Result<Vec<f32>, Error> {
    let (us, vs) = coordinates();
    let (us, vs) = (input(device, "us", &us), input(device, "vs", &vs));
    let out = output::<f32>(device);
    filt::lin_one::dispatch(device, 64, texture, sampler, &us, &vs, &out)?;
    device.read_typed_buffer(&out)
}

fn run_two(
    device: &HeadlessDevice,
    texture: &GpuTexture2d<Rg16Float>,
    sampler: &GpuSampler,
) -> Result<Vec<Vec2>, Error> {
    let (us, vs) = coordinates();
    let (us, vs) = (input(device, "us", &us), input(device, "vs", &vs));
    let out = output::<Vec2>(device);
    filt::lin_two::dispatch(device, 64, texture, sampler, &us, &vs, &out)?;
    device.read_typed_buffer(&out)
}

fn run_four<F: TextureFormat<Texel = Vec4>>(
    device: &HeadlessDevice,
    texture: &GpuTexture2d<F>,
    sampler: &GpuSampler,
) -> Result<Vec<Vec4>, Error> {
    let (us, vs) = coordinates();
    let (us, vs) = (input(device, "us", &us), input(device, "vs", &vs));
    let out = output::<Vec4>(device);
    filt::lin_four::dispatch(device, 64, texture, sampler, &us, &vs, &out)?;
    device.read_typed_buffer(&out)
}

fn cache(device: &HeadlessDevice) -> (usize, u64, u64) {
    let stats = device.pipeline_cache_stats();
    (stats.entries, stats.misses, stats.hits)
}

// ---- tests ----

/// Linear `sample` of each 16-bit float format on a device without the feature: the GPU against the hand reference,
/// and the twin beside it.
#[test]
fn a_linear_sample_of_a_sixteen_bit_float_texture_binds_without_float32_filterable() {
    let device = plain();
    let cpu = CpuDevice::new();
    let (us, vs) = coordinates();
    let (twin_us, twin_vs) = (cpu.buffer(&us), cpu.buffer(&vs));
    let twin_sampler = cpu.sampler(linear_options());
    let linear = sampler(&device, linear_options());

    let one = texture::<R16Float>(&device, W, H, &ones(W, H));
    let read = run_one(&device, &one, &linear).expect("R16Float linear");
    let blended = assert_linear("GPU R16Float", (W, H), 1, &|n, _| read[n]);
    assert!(blended > 10, "the filter blended only {blended} samples");
    let twin_one = cpu
        .texture_2d::<R16Float>(W, H, TextureUse::SAMPLED)
        .unwrap();
    twin_one.write(&ones(W, H)).unwrap();
    let twin_out = cpu.buffer(&vec![0.0_f32; 64]);
    filt::lin_one::dispatch(
        &cpu,
        64,
        &twin_one,
        &twin_sampler,
        &twin_us,
        &twin_vs,
        &twin_out,
    )
    .unwrap();
    let twin = twin_out.read();
    assert_linear("twin R16Float", (W, H), 1, &|n, _| twin[n]);

    let two = texture::<Rg16Float>(&device, W, H, &twos(W, H));
    let read = run_two(&device, &two, &linear).expect("Rg16Float linear");
    let blended = assert_linear("GPU Rg16Float", (W, H), 2, &|n, c| {
        [read[n].x, read[n].y][c as usize]
    });
    assert!(blended > 10, "the filter blended only {blended} samples");
    let twin_two = cpu
        .texture_2d::<Rg16Float>(W, H, TextureUse::SAMPLED)
        .unwrap();
    twin_two.write(&twos(W, H)).unwrap();
    let twin_out = cpu.buffer(&vec![Vec2::default(); 64]);
    filt::lin_two::dispatch(
        &cpu,
        64,
        &twin_two,
        &twin_sampler,
        &twin_us,
        &twin_vs,
        &twin_out,
    )
    .unwrap();
    let twin = twin_out.read();
    assert_linear("twin Rg16Float", (W, H), 2, &|n, c| {
        [twin[n].x, twin[n].y][c as usize]
    });

    let four = texture::<Rgba16Float>(&device, W, H, &fours(W, H));
    let read = run_four(&device, &four, &linear).expect("Rgba16Float linear");
    let blended = assert_linear("GPU Rgba16Float", (W, H), 4, &|n, c| {
        [read[n].x, read[n].y, read[n].z, read[n].w][c as usize]
    });
    assert!(blended > 10, "the filter blended only {blended} samples");
    let twin_four = cpu
        .texture_2d::<Rgba16Float>(W, H, TextureUse::SAMPLED)
        .unwrap();
    twin_four.write(&fours(W, H)).unwrap();
    let twin_out = cpu.buffer(&vec![Vec4::default(); 64]);
    filt::lin_four::dispatch(
        &cpu,
        64,
        &twin_four,
        &twin_sampler,
        &twin_us,
        &twin_vs,
        &twin_out,
    )
    .unwrap();
    let twin = twin_out.read();
    assert_linear("twin Rgba16Float", (W, H), 4, &|n, c| {
        [twin[n].x, twin[n].y, twin[n].z, twin[n].w][c as usize]
    });

    // A nearest sampler over the same textures still binds (it keeps the device's own layout), and reads a texel.
    let nearest = sampler(&device, nearest_options());
    let read = run_one(&device, &one, &nearest).expect("R16Float nearest");
    assert!(read.iter().all(|value| ones(W, H).contains(value)));
}

/// A 32-bit float texture with a linear sampler, or a linear mip filter, is still `Error::TextureFilter`, before any
/// compile. A 16-bit one with the same linear mip filter binds. The device stays usable.
#[test]
fn a_thirty_two_bit_float_texture_with_a_linear_sampler_is_still_refused() {
    let device = plain();
    let four = texture::<Rgba32Float>(&device, W, H, &fours(W, H));
    let linear = sampler(&device, linear_options());
    match run_four(&device, &four, &linear) {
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
    assert_cold(&device, "the linear filter refusal");

    let mip_linear = sampler(&device, nearest_options().with_mip_filter(Filter::Linear));
    match run_four(&device, &four, &mip_linear) {
        Err(Error::TextureFilter { filter, .. }) => assert_eq!(filter, Filter::Linear),
        other => panic!("expected TextureFilter for the mip filter, got {other:?}"),
    }
    assert_cold(&device, "the mip filter refusal");

    // A nearest sampler over the 32-bit texture binds, and a linear mip filter over a 16-bit one does.
    let nearest = sampler(&device, nearest_options());
    let read = run_four(&device, &four, &nearest).expect("Rgba32Float nearest");
    assert!(read.iter().all(is_texel));
    let half = texture::<Rgba16Float>(&device, W, H, &fours(W, H));
    let read = run_four(&device, &half, &mip_linear).expect("Rgba16Float with a linear mip filter");
    assert!(read.iter().all(is_texel));
}

/// Mixed bindings of one kernel (`a` linear, `b` nearest), bound per launch. Both 16-bit: the filterable variant, `a`
/// blended and `b` a texel. A 32-bit texture on `b` keeps the device's variant: the linear sampler is refused (the
/// layout is one variant for the whole kernel: a layout per parameter would be a variant per combination), and the same
/// launch with two nearest samplers binds and reads both.
#[test]
fn a_kernel_with_two_sampled_parameters_takes_its_variant_from_the_bound_formats() {
    let device = plain();
    let (us, vs) = coordinates();
    let (us, vs) = (input(&device, "us", &us), input(&device, "vs", &vs));
    let linear = sampler(&device, linear_options());
    let nearest = sampler(&device, nearest_options());
    let half_a = texture::<R16Float>(&device, W, H, &ones(W, H));
    let half_b = texture::<R16Float>(&device, W, H, &ones(W, H));
    let full_b = texture::<R32Float>(&device, W, H, &ones(W, H));

    let (out_a, out_b) = (output::<f32>(&device), output::<f32>(&device));
    filt::mixed::dispatch(
        &device, 64, &half_a, &half_b, &linear, &nearest, &us, &vs, &out_a, &out_b,
    )
    .expect("two 16-bit textures");
    let read_a = device.read_typed_buffer(&out_a).unwrap();
    let read_b = device.read_typed_buffer(&out_b).unwrap();
    assert!(assert_linear("mixed a (16-bit, linear)", (W, H), 1, &|n, _| read_a[n]) > 10);
    assert!(read_b.iter().all(|value| ones(W, H).contains(value)));

    let (out_a, out_b) = (output::<f32>(&device), output::<f32>(&device));
    match filt::mixed::dispatch(
        &device, 64, &half_a, &full_b, &linear, &nearest, &us, &vs, &out_a, &out_b,
    ) {
        Err(Error::TextureFilter { parameter, .. }) => assert_eq!(parameter, "lin"),
        other => panic!("expected TextureFilter for `lin`, got {other:?}"),
    }
    filt::mixed::dispatch(
        &device, 64, &half_a, &full_b, &nearest, &nearest, &us, &vs, &out_a, &out_b,
    )
    .expect("a 32-bit texture with nearest samplers");
    let read_a = device.read_typed_buffer(&out_a).unwrap();
    let read_b = device.read_typed_buffer(&out_b).unwrap();
    assert!(read_a.iter().all(|value| ones(W, H).contains(value)));
    assert!(read_b.iter().all(|value| ones(W, H).contains(value)));
}

/// A level view of a mip chain (`GpuSubTexture2d`, T4) is filtered linearly on a device without the feature.
#[test]
fn a_level_view_of_a_sixteen_bit_chain_is_filtered_linearly() {
    let handle = device_handle();
    assert!(!handle.float32_filterable());
    let chain = OwnedTexture2d::<Rgba16Float>::zeroed_on(
        &handle,
        8,
        8,
        TextureOptions::new()
            .with_uses(TextureUse::SAMPLED)
            .with_mip_levels(2),
    )
    .unwrap();
    let level = chain.level(1).unwrap();
    assert_eq!((level.width(), level.height()), (4, 4));
    handle.write_subtexture(&level, &fours(4, 4)).unwrap();

    let (us, vs) = coordinates();
    let (us, vs) = (input(&handle, "us", &us), input(&handle, "vs", &vs));
    let out = output::<Vec4>(&handle);
    let linear = sampler(&handle, linear_options());
    let bindings = [
        level.bind(Access::ReadOnly, LengthRule::Independent),
        BufferBinding::read_only(&us),
        BufferBinding::read_only(&vs),
        BufferBinding::read_write(&out),
    ];
    let samplers = [GpuSamplerBinding::new(&linear)];
    handle
        .dispatch_batch(&[
            BufferDispatch::new(&filt::lin_four::DESCRIPTOR, 64, &bindings)
                .with_samplers(&samplers),
        ])
        .expect("a level view, linear");
    let read = handle.read_typed_buffer(&out).unwrap();
    let blended = assert_linear("level 1", (4, 4), 4, &|n, c| {
        [read[n].x, read[n].y, read[n].z, read[n].w][c as usize]
    });
    assert!(blended > 10, "the filter blended only {blended} samples");
}

/// A texture the caller created and the device adopted (T1) is filtered linearly on a device without the feature.
#[test]
fn an_adopted_sixteen_bit_texture_is_filtered_linearly() {
    let device = plain();
    let raw = device
        .wgpu_device()
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("caller texture"),
            size: wgpu::Extent3d {
                width: W,
                height: H,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
    let adopted = device.adopt_texture_2d::<Rgba16Float>(raw).unwrap();
    device.write_texture(&adopted, &fours(W, H)).unwrap();
    let linear = sampler(&device, linear_options());
    let read = run_four(&device, &adopted, &linear).expect("an adopted texture, linear");
    let blended = assert_linear("adopted", (W, H), 4, &|n, c| {
        [read[n].x, read[n].y, read[n].z, read[n].w][c as usize]
    });
    assert!(blended > 10, "the filter blended only {blended} samples");
}

/// Launches that alternate the two variants keep both: the base compile and the variant build are the only two
/// misses, however many launches follow, and the kernel stays one entry.
#[test]
fn alternating_launches_keep_both_layout_variants_cached() {
    let device = plain();
    let half = texture::<Rgba16Float>(&device, W, H, &fours(W, H));
    let full = texture::<Rgba32Float>(&device, W, H, &fours(W, H));
    let linear = sampler(&device, linear_options());
    let nearest = sampler(&device, nearest_options());

    // Base variant first (a 32-bit texture with a nearest sampler): one compile.
    run_four(&device, &full, &nearest).unwrap();
    assert_eq!(cache(&device), (1, 1, 0));
    // The filterable variant: built once, counted as one miss; the entry is still one.
    let first = run_four(&device, &half, &linear).unwrap();
    assert_eq!(cache(&device), (1, 2, 1));
    for round in 0..4 {
        run_four(&device, &full, &nearest).unwrap();
        let again = run_four(&device, &half, &linear).unwrap();
        assert_eq!(
            quad_bits(&again),
            quad_bits(&first),
            "round {round}: the variant gives the same values"
        );
        let nearest_half = run_four(&device, &half, &nearest).unwrap();
        assert!(nearest_half.iter().all(is_texel));
    }
    let (entries, misses, hits) = cache(&device);
    assert_eq!((entries, misses), (1, 2), "nothing was rebuilt");
    assert_eq!(hits, 1 + 4 * 3, "every later launch hit the cache");
}

/// A device with the feature behaves as before: linear over 32-bit and 16-bit float textures binds, and no second
/// variant is built (its own variant is the filterable one).
#[test]
fn a_device_with_the_feature_behaves_as_before_and_builds_no_second_variant() {
    let device = featured();
    if !device.float32_filterable() {
        // Nothing is skipped silently: an adapter without the feature gives a plain device, which refuses a linear
        // sampler over a 32-bit texture and filters a 16-bit one.
        let half = texture::<Rgba16Float>(&device, W, H, &fours(W, H));
        let full = texture::<Rgba32Float>(&device, W, H, &fours(W, H));
        let linear = sampler(&device, linear_options());
        assert!(matches!(
            run_four(&device, &full, &linear),
            Err(Error::TextureFilter { .. })
        ));
        assert!(run_four(&device, &half, &linear).is_ok());
        eprintln!(
            "adapter {:?} lacks float32-filterable: asserted the plain-device behaviour instead",
            device.adapter_info().name
        );
        return;
    }
    let half = texture::<Rgba16Float>(&device, W, H, &fours(W, H));
    let full = texture::<Rgba32Float>(&device, W, H, &fours(W, H));
    let linear = sampler(&device, linear_options());
    for (label, read) in [
        ("Rgba16Float", run_four(&device, &half, &linear).unwrap()),
        ("Rgba32Float", run_four(&device, &full, &linear).unwrap()),
    ] {
        let blended = assert_linear(label, (W, H), 4, &|n, c| {
            [read[n].x, read[n].y, read[n].z, read[n].w][c as usize]
        });
        assert!(
            blended > 10,
            "{label}: the filter blended only {blended} samples"
        );
    }
    let (entries, misses, _) = cache(&device);
    assert_eq!((entries, misses), (1, 1), "one compile, no second variant");
}

/// The linear `lin_four` bindings of a 16-bit texture, for a prepared or an indirect launch: the texture and the
/// coordinates, independent in length (the extent of such a launch is not the buffers' length).
fn four_bindings<'a>(
    texture: &'a GpuTexture2d<Rgba16Float>,
    us: &'a GpuBuffer<f32>,
    vs: &'a GpuBuffer<f32>,
    out: &'a GpuBuffer<Vec4>,
) -> [BufferBinding<'a>; 4] {
    [
        texture.bind(Access::ReadOnly, LengthRule::Independent),
        BufferBinding::read_only(us).independent_length(),
        BufferBinding::read_only(vs).independent_length(),
        BufferBinding::read_write(out).independent_length(),
    ]
}

fn assert_four_linear(label: &str, read: &[Vec4]) {
    let blended = assert_linear(label, (W, H), 4, &|n, c| {
        [read[n].x, read[n].y, read[n].z, read[n].w][c as usize]
    });
    assert!(
        blended > 10,
        "{label}: the filter blended only {blended} samples"
    );
}

/// A linear 16-bit sample through `prepare_batch` and `encode_prepared` (the caller's encoder), on a device without
/// the feature: the prepared batch carries the filterable variant's pipeline and bind group.
#[test]
fn a_prepared_launch_filters_a_sixteen_bit_texture_linearly() {
    let device = plain();
    let half = texture::<Rgba16Float>(&device, W, H, &fours(W, H));
    let linear = sampler(&device, linear_options());
    let (us, vs) = coordinates();
    let (us, vs) = (input(&device, "us", &us), input(&device, "vs", &vs));
    let out = output::<Vec4>(&device);
    let bindings = four_bindings(&half, &us, &vs, &out);
    let samplers = [GpuSamplerBinding::new(&linear)];
    let batch = device
        .prepare_batch(&[
            BufferDispatch::new(&filt::lin_four::DESCRIPTOR, 64, &bindings)
                .with_samplers(&samplers),
        ])
        .expect("a prepared linear launch over a 16-bit texture");
    for frame in 0..2 {
        let mut encoder = device
            .wgpu_device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let job = device.encode_prepared(&mut encoder, &batch).unwrap();
        let index = device.wgpu_queue().submit([encoder.finish()]);
        job.submitted(&index).wait().unwrap();
        let read = device.read_typed_buffer(&out).unwrap();
        assert_four_linear(&format!("prepared, frame {frame}"), &read);
    }
}

/// A linear 16-bit sample through `encode_dispatch_indirect` (T5a), on a device without the feature.
#[test]
fn an_indirect_launch_filters_a_sixteen_bit_texture_linearly() {
    let handle = device_handle();
    let device: &HeadlessDevice = &handle;
    assert!(!device.float32_filterable());
    let half = texture::<Rgba16Float>(device, W, H, &fours(W, H));
    let linear = sampler(device, linear_options());
    let (us, vs) = coordinates();
    let (us, vs) = (input(device, "us", &us), input(device, "vs", &vs));
    let out = output::<Vec4>(device);
    let args = GpuVec::from_slice_with_use_on(&handle, &[1u32, 1, 1], RenderUse::INDIRECT).unwrap();
    let bindings = four_bindings(&half, &us, &vs, &out);
    let samplers = [GpuSamplerBinding::new(&linear)];
    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let job = device
        .encode_dispatch_indirect(
            &mut encoder,
            &BufferDispatch::new(&filt::lin_four::DESCRIPTOR, 1, &bindings)
                .with_samplers(&samplers),
            args.as_buffer(),
            0,
        )
        .expect("an indirect linear launch over a 16-bit texture");
    let index = device.wgpu_queue().submit([encoder.finish()]);
    job.submitted(&index).wait().unwrap();
    let read = device.read_typed_buffer(&out).unwrap();
    assert_four_linear("indirect", &read);
}

/// A launch of nearest samplers keeps the device's own layout, so it neither builds the variant nor, after
/// `precompile`, builds anything; `precompile` of a kernel with a sampler builds the variant on a device without the
/// feature, and the first linear launch over a 16-bit texture then creates nothing.
#[test]
fn precompile_builds_the_variant_and_a_nearest_launch_builds_none() {
    // A nearest-only launch over 16-bit textures: one compile, no variant.
    let device = plain();
    let half = texture::<Rgba16Float>(&device, W, H, &fours(W, H));
    let nearest = sampler(&device, nearest_options());
    run_four(&device, &half, &nearest).unwrap();
    run_four(&device, &half, &nearest).unwrap();
    assert_eq!(
        cache(&device),
        (1, 1, 1),
        "a nearest launch builds no variant"
    );

    // `precompile`: the base and the variant are both built (two misses, one entry), a repeat is hits only.
    let device = plain();
    let half = texture::<Rgba16Float>(&device, W, H, &fours(W, H));
    let linear = sampler(&device, linear_options());
    let nearest = sampler(&device, nearest_options());
    device
        .precompile(&[&filt::lin_four::DESCRIPTOR])
        .expect("precompile of a kernel with a sampler");
    assert_eq!(cache(&device), (1, 2, 0), "base and variant are built");
    run_four(&device, &half, &linear).unwrap();
    run_four(&device, &half, &nearest).unwrap();
    assert_eq!(
        cache(&device),
        (1, 2, 2),
        "the launches after precompile are hits and build nothing"
    );
    device.precompile(&[&filt::lin_four::DESCRIPTOR]).unwrap();
    assert_eq!(cache(&device), (1, 2, 3), "a repeat is a hit");
}
