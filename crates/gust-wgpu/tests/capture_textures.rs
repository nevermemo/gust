//! Capture and replay of texture kernels (slice m15.texcap, M15 item 2; Gpu tier, RTX 5090).
//!
//! `capture` copies a call's bound textures and records its samplers; `run_element`, `run_until` and `run_all` then
//! replay chosen invocations on the CPU twin over those copies. Every GPU result comes from a real dispatch, and every
//! expected value is computed in this file from the inputs alone (never by a kernel and never by the twin). The twin
//! assertion is added beside the GPU assertion, never in place of it.
//!
//! What this file shows:
//!
//! - A sampled texture is held in the 32-bit carrier of its texel type (`R32Float` for `f32`, `Rg32Float` for `Vec2`,
//!   `Rgba32Float` for `Vec4`, `R32Uint` for `u32`, `Rg32Sint` for `IVec2`), also when the GPU texture is a 16-bit
//!   format, and the marker it was bound with gives `None`.
//! - A storage texture (read-write) and a write-only texture keep their pre-call contents, restored before every run;
//!   an `f16` store is held in the texture's own format (the twin rounds to nearest even, the GPU's rounding may differ
//!   by one `f16` ulp, a D39 limitation).
//! - A sampler is recorded with its options and rebound; a nearest `sample` at texel centres is exact, and the address
//!   modes replay; a linear `sample` replays within `linear_error_bound`.
//! - A mixed kernel (uniform, buffer, texture, sampler) is copied in declaration order.
//! - The copy reads the bound mip level or array layer, at that level's own size; a whole chain is refused.
//! - An adopted texture without `COPY_SRC` is refused with `Error::Read` and a hint, before anything is copied; an
//!   adopted one with `COPY_SRC` and a pooled one are copied.
//! - The twin's out-of-range texel read panics, an id outside the extent is refused, a `pixel`-shape kernel is captured.
//!
//! The `GUST_DEBUG=1` branch is `tests/debug_capture_textures.rs`.

#![cfg(not(target_arch = "wasm32"))]

include!("../../../tests/fixtures/pixel.rs");

mod common;

use std::panic::{AssertUnwindSafe, catch_unwind};

use common::{device, device_handle};
use gust::capture::{CaptureTextures, Error as CaptureError, ReplayError};
use gust::cpu::texture::linear_error_bound;
use gust::math::{IVec2, Vec2, Vec4};
use gust::texture::{
    Address, Filter, R16Float, R16Uint, R32Float, R32Uint, Rg16Float, Rg32Float, Rg32Sint,
    Rgba16Float, Rgba32Float, SamplerOptions, TextureFormat, TextureOptions, TextureUse,
};
use gust::{Access, Extent, LengthRule, Resource, pod_slice_as_bytes};
use gust_wgpu::{
    DeviceOptions, Error, FeaturesPolicy, GpuBufferAccess, HeadlessDevice, OwnedTexture2d,
};

#[gust::gpu_module]
mod cap {
    pub struct Params {
        pub gain: float,
        pub pad0: float,
        pub pad1: float,
        pub pad2: float,
    }

    #[kernel(workgroup_size(8, 8, 1))]
    pub fn copy_f(id: SV_DispatchThreadID, src: Texture2D<f32>, mut out: RWStructuredBuffer<f32>) {
        if id.x < src.width() && id.y < src.height() {
            out[id.y * src.width() + id.x] = src.load(id.x, id.y);
        }
    }

    #[kernel(workgroup_size(8, 8, 1))]
    pub fn copy_u(id: SV_DispatchThreadID, src: Texture2D<u32>, mut out: RWStructuredBuffer<u32>) {
        if id.x < src.width() && id.y < src.height() {
            out[id.y * src.width() + id.x] = src.load(id.x, id.y);
        }
    }

    #[kernel(workgroup_size(8, 8, 1))]
    pub fn copy_v4(
        id: SV_DispatchThreadID,
        src: Texture2D<Vec4>,
        mut out: RWStructuredBuffer<Vec4>,
    ) {
        if id.x < src.width() && id.y < src.height() {
            out[id.y * src.width() + id.x] = src.load(id.x, id.y);
        }
    }

    #[kernel(workgroup_size(8, 8, 1))]
    pub fn copy_v2(
        id: SV_DispatchThreadID,
        src: Texture2D<Vec2>,
        mut out: RWStructuredBuffer<Vec2>,
    ) {
        if id.x < src.width() && id.y < src.height() {
            out[id.y * src.width() + id.x] = src.load(id.x, id.y);
        }
    }

    #[kernel(workgroup_size(8, 8, 1))]
    pub fn copy_i2(
        id: SV_DispatchThreadID,
        src: Texture2D<IVec2>,
        mut out: RWStructuredBuffer<IVec2>,
    ) {
        if id.x < src.width() && id.y < src.height() {
            out[id.y * src.width() + id.x] = src.load(id.x, id.y);
        }
    }

    /// One level read-write and the next sampled (two sub-resources of one texture): `dst += 2 * src(x / 2, y / 2)`.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn upsample(
        id: SV_DispatchThreadID,
        src: Texture2D<f32>,
        mut dst: StorageTexture2D<R32Float>,
    ) {
        if id.x < dst.width() && id.y < dst.height() {
            let v = dst.load(id.x, id.y);
            dst.store(id.x, id.y, v + src.load(id.x / 2u32, id.y / 2u32) * 2.0f32);
        }
    }

    /// Read-write storage texture, unsigned: `v * 2 + 1`, in place.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn bump_u(id: SV_DispatchThreadID, mut field: StorageTexture2D<R32Uint>) {
        if id.x < field.width() && id.y < field.height() {
            let v = field.load(id.x, id.y);
            field.store(id.x, id.y, v * 2u32 + 1u32);
        }
    }

    /// Read-write storage texture, float: `v * 2 + 1`, in place.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn bump_f(id: SV_DispatchThreadID, mut field: StorageTexture2D<R32Float>) {
        if id.x < field.width() && id.y < field.height() {
            let v = field.load(id.x, id.y);
            field.store(id.x, id.y, v * 2.0f32 + 1.0f32);
        }
    }

    /// Write-only: the left half of the texture is written, the right half is left as it was.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn fill_left(id: SV_DispatchThreadID, mut out: WriteTexture2D<Rgba32Float>) {
        if id.x < out.width() / 2u32 && id.y < out.height() {
            out.store(
                id.x,
                id.y,
                Vec4::new(id.x as f32, id.y as f32, 0.5f32, 1.0f32),
            );
        }
    }

    /// Write-only, 16-bit: the left half is written and each stored value is rounded to `f16` by the texture. The
    /// fourth channel is `1 + 3 * 2^-12`, three quarters of an `f16` ulp above one: nearest even rounds it up and a
    /// store that rounds toward zero does not.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn fill_third(id: SV_DispatchThreadID, mut out: WriteTexture2D<Rgba16Float>) {
        if id.x < out.width() / 2u32 && id.y < out.height() {
            out.store(
                id.x,
                id.y,
                Vec4::new(
                    0.1f32,
                    1.0f32 / 3.0f32,
                    id.x as f32,
                    1.0f32 + 3.0f32 / 4096.0f32,
                ),
            );
        }
    }

    /// `sample` at the coordinates of a buffer, scaled by a uniform.
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn sample_at(
        id: SV_DispatchThreadID,
        params: Uniform<Params>,
        us: StructuredBuffer<f32>,
        image: Texture2D<f32>,
        filter: Sampler,
        mut out: RWStructuredBuffer<f32>,
    ) {
        let i = id.x;
        if i < out.len() && i < us.len() {
            out[i] = image.sample(filter, us[i], 0.5f32) * params.gain;
        }
    }

    /// One texel addressed from a buffer: an out-of-range address panics on the twin.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn peek(
        id: SV_DispatchThreadID,
        at: StructuredBuffer<u32>,
        image: Texture2D<u32>,
        mut seen: RWStructuredBuffer<u32>,
    ) {
        seen[id.x] = image.load(at[0u32], at[1u32]);
    }
}

// 67 texels wide: 67 * 4 and 67 * 16 bytes are not multiples of 256, so the copy has to strip the row padding.
const W: u32 = 67;
const H: u32 = 3;

/// A device that can copy read-only buffers too (the kernels with a `StructuredBuffer` input need it).
fn capture_device() -> HeadlessDevice {
    HeadlessDevice::with_options(DeviceOptions::default().with_capture(true))
        .expect("Vulkan adapter required; this test must not silently skip")
}

fn bytes<T: gust::GpuPod>(values: &[T]) -> Vec<u8> {
    pod_slice_as_bytes(values).to_vec()
}

/// Texel `(x, y)` of the float test image: distinct, exact in `f32`, and in `f16` after the `* 0.25`.
fn float_at(x: u32, y: u32) -> f32 {
    (x + 100 * y) as f32 * 0.25
}

fn floats() -> Vec<f32> {
    (0..H)
        .flat_map(|y| (0..W).map(move |x| float_at(x, y)))
        .collect()
}

fn uints() -> Vec<u32> {
    (0..H)
        .flat_map(|y| (0..W).map(move |x| 0x8000_0000 + x * 7 + y * 1_000_003))
        .collect()
}

fn vec4s() -> Vec<Vec4> {
    (0..H)
        .flat_map(|y| {
            (0..W).map(move |x| {
                Vec4::new(
                    float_at(x, y),
                    -float_at(x, y),
                    x as f32,
                    f32::from_bits(0x7fc0_1234 + x),
                )
            })
        })
        .collect()
}

fn out_buffer<T: gust::GpuPod + Default>(
    device: &HeadlessDevice,
    count: u32,
) -> gust_wgpu::GpuBuffer<T> {
    device.create_typed_buffer(
        "out",
        &vec![T::default(); count as usize],
        GpuBufferAccess::ReadWrite,
    )
}

fn texture<F: TextureFormat>(
    device: &HeadlessDevice,
    uses: TextureUse,
    texels: &[F::Texel],
) -> gust_wgpu::GpuTexture2d<F> {
    let texture = device.create_texture_2d(W, H, uses).unwrap();
    device.write_texture(&texture, texels).unwrap();
    texture
}

#[test]
fn a_sampled_f32_texture_is_copied_and_the_twin_replays_the_gpu_result() {
    let device = device();
    let input = floats();
    let src = texture::<R32Float>(&device, TextureUse::SAMPLED, &input);
    let out = out_buffer::<f32>(&device, W * H);
    let extent = Extent::new(W, H, 1);

    let call = cap::copy_f::call_extent(extent, &src, &out);
    let captured = cap::copy_f::capture(&device, &call).unwrap();
    cap::copy_f::dispatch_extent(&device, extent, &src, &out).unwrap();
    let gpu = device.read_typed_buffer::<f32>(&out).unwrap();
    assert_eq!(bytes(&gpu), bytes(&input), "the GPU result is the input");

    // The copy is the texture as it was, held in the carrier of `f32`.
    let copy = captured.texture::<R32Float>("src").unwrap();
    assert_eq!((copy.width(), copy.height()), (W, H));
    assert_eq!(bytes(&copy.read()), bytes(&input));
    assert!(captured.texture::<Rgba32Float>("src").is_none());
    assert!(captured.texture::<R32Float>("out").is_none());
    assert!(captured.buffer::<f32>("src").is_none());

    captured.run_all().unwrap();
    let twin = captured.buffer::<f32>("out").unwrap().read();
    assert_eq!(
        bytes(&twin),
        bytes(&gpu),
        "the twin's outputs are the GPU's"
    );
    assert_eq!(captured.extent(), extent);
}

#[test]
fn sampled_u32_and_vec4_textures_keep_every_bit_including_a_nan_payload() {
    let device = device();
    let extent = Extent::new(W, H, 1);

    let input = uints();
    let src = texture::<R32Uint>(&device, TextureUse::SAMPLED, &input);
    let out = out_buffer::<u32>(&device, W * H);
    let captured =
        cap::copy_u::capture(&device, &cap::copy_u::call_extent(extent, &src, &out)).unwrap();
    cap::copy_u::dispatch_extent(&device, extent, &src, &out).unwrap();
    let gpu = device.read_typed_buffer::<u32>(&out).unwrap();
    assert_eq!(gpu, input);
    assert_eq!(captured.texture::<R32Uint>("src").unwrap().read(), input);
    captured.run_all().unwrap();
    assert_eq!(captured.buffer::<u32>("out").unwrap().read(), gpu);

    let input = vec4s();
    let src = texture::<Rgba32Float>(&device, TextureUse::SAMPLED, &input);
    let out = out_buffer::<Vec4>(&device, W * H);
    let captured =
        cap::copy_v4::capture(&device, &cap::copy_v4::call_extent(extent, &src, &out)).unwrap();
    cap::copy_v4::dispatch_extent(&device, extent, &src, &out).unwrap();
    let gpu = device.read_typed_buffer::<Vec4>(&out).unwrap();
    assert_eq!(bytes(&gpu), bytes(&input), "the GPU copies the payload");
    assert_eq!(
        bytes(&captured.texture::<Rgba32Float>("src").unwrap().read()),
        bytes(&input)
    );
    captured.run_all().unwrap();
    assert_eq!(
        bytes(&captured.buffer::<Vec4>("out").unwrap().read()),
        bytes(&gpu)
    );
}

#[test]
fn a_sampled_rgba16float_texture_is_held_in_the_rgba32float_carrier() {
    let device = device();
    let extent = Extent::new(W, H, 1);
    // 0.1 is not an f16 value: the texture stores the nearest one, which the host reads back (the reference).
    let written: Vec<Vec4> = (0..W * H)
        .map(|i| Vec4::new(0.1 + i as f32, 0.25, -0.5, 8.0))
        .collect();
    let src = texture::<Rgba16Float>(&device, TextureUse::SAMPLED, &written);
    let stored = device.read_texture(&src).unwrap();
    assert_ne!(
        bytes(&stored),
        bytes(&written),
        "the texture rounded the values"
    );
    let out = out_buffer::<Vec4>(&device, W * H);

    let captured =
        cap::copy_v4::capture(&device, &cap::copy_v4::call_extent(extent, &src, &out)).unwrap();
    cap::copy_v4::dispatch_extent(&device, extent, &src, &out).unwrap();
    let gpu = device.read_typed_buffer::<Vec4>(&out).unwrap();
    assert_eq!(
        bytes(&gpu),
        bytes(&stored),
        "the GPU loads what the texture holds"
    );

    // The marker the texture was bound with gives None; the carrier gives the stored (rounded) values, unrounded again.
    assert!(captured.texture::<Rgba16Float>("src").is_none());
    let copy = captured.texture::<Rgba32Float>("src").unwrap();
    assert_eq!(bytes(&copy.read()), bytes(&stored));
    captured.run_all().unwrap();
    assert_eq!(
        bytes(&captured.buffer::<Vec4>("out").unwrap().read()),
        bytes(&gpu)
    );
}

#[test]
fn a_read_write_storage_texture_is_restored_before_every_run() {
    let device = device();
    let extent = Extent::new(W, H, 1);

    // Small values: the twin's `v * 2 + 1` is checked arithmetic, so it must not overflow here.
    let input: Vec<u32> = (0..W * H).map(|i| i * 3 + 1).collect();
    let field = texture::<R32Uint>(&device, TextureUse::STORAGE, &input);
    let captured =
        cap::bump_u::capture(&device, &cap::bump_u::call_extent(extent, &field)).unwrap();
    cap::bump_u::dispatch_extent(&device, extent, &field).unwrap();
    let want: Vec<u32> = input.iter().map(|v| v * 2 + 1).collect();
    assert_eq!(device.read_texture(&field).unwrap(), want, "the GPU result");
    assert_eq!(
        captured.texture::<R32Uint>("field").unwrap().read(),
        input,
        "the copy holds the texture from before the dispatch"
    );
    captured.run_all().unwrap();
    assert_eq!(captured.texture::<R32Uint>("field").unwrap().read(), want);
    captured.run_all().unwrap();
    assert_eq!(
        captured.texture::<R32Uint>("field").unwrap().read(),
        want,
        "a second run starts from the captured texels again, not from the first run's"
    );
    captured.run_element([5, 1, 0]).unwrap();
    let after = captured.texture::<R32Uint>("field").unwrap().read();
    for (i, texel) in after.iter().enumerate() {
        let (x, y) = (i as u32 % W, i as u32 / W);
        if (x, y) == (5, 1) {
            assert_eq!(*texel, want[i]);
        } else {
            assert_eq!(
                *texel, input[i],
                "texel ({x}, {y}) keeps its captured value"
            );
        }
    }

    // `run_until` restores first too: a launch of one workgroup row, in ascending `x`, stops at the id it names, and the
    // texels after it keep their captured values. (The ids with `y >= 1` are padding that the kernel guards.)
    let words: Vec<u32> = (1..=8).collect();
    let line = device
        .create_texture_2d::<R32Uint>(8, 1, TextureUse::STORAGE)
        .unwrap();
    device.write_texture(&line, &words).unwrap();
    let captured = cap::bump_u::capture(
        &device,
        &cap::bump_u::call_extent(Extent::new(8, 1, 1), &line),
    )
    .unwrap();
    for stop in [3u32, 5, 3] {
        captured.run_until([stop, 0, 0]).unwrap();
        let after = captured.texture::<R32Uint>("field").unwrap().read();
        let want: Vec<u32> = words
            .iter()
            .enumerate()
            .map(|(x, v)| if x as u32 <= stop { v * 2 + 1 } else { *v })
            .collect();
        assert_eq!(
            after, want,
            "run_until [{stop}, 0, 0] from the captured texels"
        );
    }

    // The read-write R32Float texture (the second format of the storage path).
    let input: Vec<f32> = floats();
    let field = texture::<R32Float>(&device, TextureUse::STORAGE, &input);
    let captured =
        cap::bump_f::capture(&device, &cap::bump_f::call_extent(extent, &field)).unwrap();
    cap::bump_f::dispatch_extent(&device, extent, &field).unwrap();
    let want: Vec<f32> = input.iter().map(|v| v * 2.0 + 1.0).collect();
    assert_eq!(bytes(&device.read_texture(&field).unwrap()), bytes(&want));
    captured.run_all().unwrap();
    assert_eq!(
        bytes(&captured.texture::<R32Float>("field").unwrap().read()),
        bytes(&want)
    );
    assert_eq!(bytes(&input), bytes(&floats()));
}

#[test]
fn a_write_only_texture_keeps_the_texels_the_kernel_does_not_write() {
    let device = device();
    let extent = Extent::new(W, H, 1);
    let sentinel = Vec4::new(-7.0, -7.0, -7.0, -7.0);
    let before = vec![sentinel; (W * H) as usize];
    let out = texture::<Rgba32Float>(&device, TextureUse::STORAGE, &before);
    let captured =
        cap::fill_left::capture(&device, &cap::fill_left::call_extent(extent, &out)).unwrap();
    cap::fill_left::dispatch_extent(&device, extent, &out).unwrap();
    let gpu = device.read_texture(&out).unwrap();

    // The host's expectation: the left half (x < 33) is written, the rest is the sentinel.
    let want: Vec<Vec4> = (0..H)
        .flat_map(|y| {
            (0..W).map(move |x| {
                if x < W / 2 {
                    Vec4::new(x as f32, y as f32, 0.5, 1.0)
                } else {
                    sentinel
                }
            })
        })
        .collect();
    assert_eq!(bytes(&gpu), bytes(&want), "the GPU result");
    assert_eq!(
        bytes(&captured.texture::<Rgba32Float>("out").unwrap().read()),
        bytes(&before)
    );
    captured.run_all().unwrap();
    assert_eq!(
        bytes(&captured.texture::<Rgba32Float>("out").unwrap().read()),
        bytes(&want),
        "the twin leaves the unwritten texels as they were"
    );
}

/// Whether two `f16` results are at most one `f16` ulp apart: an `f16` ulp is at most `2^-10` of a normal value.
fn within_one_f16_ulp(gpu: f32, twin: f32) -> bool {
    (gpu - twin).abs() <= twin.abs() * 2f32.powi(-10)
}

#[test]
fn a_write_only_f16_texture_is_held_in_its_own_format() {
    let device = device();
    let extent = Extent::new(W, H, 1);
    // A sentinel that `f16` holds exactly, so a skipped capture or a missing restore shows in the right half.
    let sentinel = Vec4::new(-7.0, -7.0, -7.0, -7.0);
    let out = texture::<Rgba16Float>(
        &device,
        TextureUse::STORAGE,
        &vec![sentinel; (W * H) as usize],
    );
    let captured =
        cap::fill_third::capture(&device, &cap::fill_third::call_extent(extent, &out)).unwrap();
    cap::fill_third::dispatch_extent(&device, extent, &out).unwrap();
    let gpu = device.read_texture(&out).unwrap();
    assert_ne!(
        gpu[0].x.to_bits(),
        0.1f32.to_bits(),
        "the texture holds f16 values"
    );

    // Held in its own format: the marker it was bound with, not the carrier.
    assert!(captured.texture::<Rgba32Float>("out").is_none());
    assert_eq!(
        bytes(&captured.texture::<Rgba16Float>("out").unwrap().read()),
        bytes(&vec![sentinel; (W * H) as usize]),
        "the copy holds the texture from before the dispatch"
    );
    // Two runs: the second starts from the captured texels again.
    captured.run_all().unwrap();
    captured.run_all().unwrap();
    let twin = captured.texture::<Rgba16Float>("out").unwrap().read();

    let up = 1.0f32 + 2f32.powi(-10);
    let mut gpu_rounded_up = 0;
    for y in 0..H {
        for x in 0..W {
            let i = (y * W + x) as usize;
            let (g, t) = (gpu[i], twin[i]);
            if x >= W / 2 {
                // Not written: the sentinel on the GPU and in the replay.
                assert_eq!(bytes(&[g]), bytes(&[sentinel]), "GPU ({x}, {y})");
                assert_eq!(bytes(&[t]), bytes(&[sentinel]), "twin ({x}, {y})");
                continue;
            }
            // The channel that is an integer in `f16` is exact on both sides.
            assert_eq!(g.z, x as f32, "GPU ({x}, {y})");
            assert_eq!(t.z, x as f32, "twin ({x}, {y})");
            // The channels `f16` cannot hold: the twin rounds to nearest even, the GPU may differ by one ulp.
            assert!(within_one_f16_ulp(g.x, t.x), "x at ({x}, {y}): {g:?} {t:?}");
            assert!(within_one_f16_ulp(g.y, t.y), "y at ({x}, {y}): {g:?} {t:?}");
            // `1 + 3 * 2^-12` is a quarter of an ulp below the next `f16` value: nearest even goes up, and the GPU is
            // on either side of it.
            assert_eq!(t.w.to_bits(), up.to_bits(), "twin w at ({x}, {y})");
            assert!(
                g.w == 1.0 || g.w == up,
                "the GPU's w is a neighbour: {}",
                g.w
            );
            assert!(within_one_f16_ulp(g.w, t.w), "w at ({x}, {y})");
            if g.w == up {
                gpu_rounded_up += 1;
            }
        }
    }
    // A record for the D39 ledger, not a gate: how the GPU rounded the store.
    eprintln!(
        "an f16 store of 1 + 3 * 2^-12: the GPU rounded up in {gpu_rounded_up} of {} texels",
        (W / 2) * H
    );
}

#[test]
fn a_sampler_is_recorded_and_a_mixed_kernel_replays_in_declaration_order() {
    let device = capture_device();
    let input = floats();
    let src = texture::<R32Float>(&device, TextureUse::SAMPLED, &input);
    let options = SamplerOptions::new(Filter::Nearest, Address::ClampToEdge);
    let sampler = device.create_sampler(options).unwrap();
    // The centres of the texels of row 1 (v = 0.5 is the middle of the 3-row image, row 1).
    let us: Vec<f32> = (0..W).map(|x| (x as f32 + 0.5) / W as f32).collect();
    let us_buffer = device.create_typed_buffer("us", &us, GpuBufferAccess::ReadOnly);
    let params = device
        .create_uniform(
            "params",
            &cap::Params {
                gain: 2.0,
                pad0: 0.0,
                pad1: 0.0,
                pad2: 0.0,
            },
        )
        .unwrap();
    let out = out_buffer::<f32>(&device, W);

    let call = cap::sample_at::call(W, &params, &us_buffer, &src, &sampler, &out);
    let captured = cap::sample_at::capture(&device, &call).unwrap();
    cap::sample_at::dispatch(&device, W, &params, &us_buffer, &src, &sampler, &out).unwrap();
    let gpu = device.read_typed_buffer::<f32>(&out).unwrap();
    let want: Vec<f32> = (0..W).map(|x| float_at(x, 1) * 2.0).collect();
    assert_eq!(bytes(&gpu), bytes(&want), "the GPU result");

    assert_eq!(captured.sampler("filter"), Some(options));
    assert_eq!(captured.sampler("image"), None);
    assert!(captured.sampler("nothing").is_none());
    assert_eq!(
        captured
            .uniform::<cap::Params>("params")
            .unwrap()
            .read()
            .gain,
        2.0
    );
    assert_eq!(captured.buffer::<f32>("us").unwrap().read(), us);
    captured.run_all().unwrap();
    assert_eq!(
        bytes(&captured.buffer::<f32>("out").unwrap().read()),
        bytes(&gpu),
        "the twin's nearest sample at texel centres is the GPU's"
    );
}

#[test]
fn a_linear_sampler_on_a_device_without_filtering_is_refused_by_the_capture_like_a_dispatch() {
    // `HeadlessDevice::new` opens without `float32-filterable`, so the linear sampler is made but never bound.
    let device = device();
    assert!(
        !device.float32_filterable(),
        "this test needs a device without float32-filterable"
    );
    let src = texture::<R32Float>(&device, TextureUse::SAMPLED, &floats());
    let linear = SamplerOptions::new(Filter::Linear, Address::ClampToEdge);
    let sampler = device.create_sampler(linear).unwrap();
    let us_buffer = device.create_typed_buffer("us", &[0.5f32], GpuBufferAccess::ReadOnly);
    let params = device
        .create_uniform(
            "params",
            &cap::Params {
                gain: 1.0,
                pad0: 0.0,
                pad1: 0.0,
                pad2: 0.0,
            },
        )
        .unwrap();
    let out = out_buffer::<f32>(&device, 1);
    let call = cap::sample_at::call(1, &params, &us_buffer, &src, &sampler, &out);
    let counted = device.gust_submissions();
    let capture = cap::sample_at::capture(&device, &call);
    let dispatch = cap::sample_at::dispatch(&device, 1, &params, &us_buffer, &src, &sampler, &out);
    // The capture and the dispatch refuse with the same error, and the capture copies nothing.
    let refused = |error: &Error| match error {
        Error::TextureFilter {
            parameter, filter, ..
        } => {
            assert_eq!(parameter, "filter");
            assert_eq!(*filter, Filter::Linear);
            error.to_string()
        }
        other => panic!("expected TextureFilter, got {other:?}"),
    };
    let from_capture = match capture {
        Err(CaptureError::Call(error)) => refused(&error),
        other => panic!(
            "expected the capture to be refused with Call(TextureFilter), got {:?}",
            other.map(|_| ())
        ),
    };
    let from_dispatch = match dispatch {
        Err(error) => refused(&error),
        Ok(()) => panic!("the dispatch must be refused too"),
    };
    assert_eq!(from_capture, from_dispatch);
    assert_eq!(
        device.gust_submissions(),
        counted,
        "nothing was copied or submitted"
    );
}

/// A device that copies read-only buffers and has `float32-filterable` (the adapter's features).
fn filtering_device() -> HeadlessDevice {
    let device = HeadlessDevice::with_options(
        DeviceOptions::default()
            .with_capture(true)
            .with_features(FeaturesPolicy::Adapter),
    )
    .expect("Vulkan adapter required; this test must not silently skip");
    assert!(
        device.float32_filterable(),
        "the RTX 5090 offers float32-filterable"
    );
    device
}

/// Run `sample_at` over the float image at row 1 (`v = 0.5`) with the coordinates `us` and a gain of one: the GPU result
/// from a real dispatch, and the twin's after `run_all` of the capture.
fn sample_row(
    device: &HeadlessDevice,
    options: SamplerOptions,
    us: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let src = texture::<R32Float>(device, TextureUse::SAMPLED, &floats());
    let sampler = device.create_sampler(options).unwrap();
    let us_buffer = device.create_typed_buffer("us", us, GpuBufferAccess::ReadOnly);
    let params = device
        .create_uniform(
            "params",
            &cap::Params {
                gain: 1.0,
                pad0: 0.0,
                pad1: 0.0,
                pad2: 0.0,
            },
        )
        .unwrap();
    let n = us.len() as u32;
    let out = out_buffer::<f32>(device, n);
    let call = cap::sample_at::call(n, &params, &us_buffer, &src, &sampler, &out);
    let captured = cap::sample_at::capture(device, &call).unwrap();
    cap::sample_at::dispatch(device, n, &params, &us_buffer, &src, &sampler, &out).unwrap();
    let gpu = device.read_typed_buffer::<f32>(&out).unwrap();
    captured.run_all().unwrap();
    let twin = captured.buffer::<f32>("out").unwrap().read();
    (gpu, twin)
}

#[test]
fn a_linear_sample_replays_within_the_linear_error_bound() {
    let device = filtering_device();
    // A quarter of a texel to the right of each texel centre of row 1 (`v = 0.5` is that row's centre): the sample
    // blends texel `x` and texel `x + 1` of the row, with weight 0.25.
    let columns: Vec<u32> = (0..W - 1).collect();
    let us: Vec<f32> = columns
        .iter()
        .map(|x| (*x as f32 + 0.75) / W as f32)
        .collect();
    let (gpu, twin) = sample_row(
        &device,
        SamplerOptions::new(Filter::Linear, Address::ClampToEdge),
        &us,
    );
    assert_eq!(gpu.len(), us.len());
    for (i, x) in columns.iter().enumerate() {
        let (a, b) = (float_at(*x, 1), float_at(*x + 1, 1));
        // The sample is at `v = 0.5` of a 3-row image, a row centre: the vertical weight is exactly 0, so the four
        // corners reduce to the two texels of row 1.
        let corners = [a, b, a, b];
        let bound = linear_error_bound(corners);
        let reference = a + (b - a) * 0.25;
        assert!(
            (gpu[i] - twin[i]).abs() <= bound,
            "column {x}: GPU {} against twin {} (bound {bound})",
            gpu[i],
            twin[i]
        );
        assert!(
            (gpu[i] - reference).abs() <= bound,
            "column {x}: GPU {} against the host reference {reference} (bound {bound})",
            gpu[i]
        );
    }
}

/// A linear sample of a 16-bit float texture binds on a device without `float32-filterable` (m15.texfilter), so the
/// capture of the call is allowed, as the dispatch is: the replay is within `linear_error_bound` of the GPU.
#[test]
fn a_linear_sample_of_a_sixteen_bit_texture_is_captured_on_a_device_without_filtering() {
    // A device that copies read-only buffers and does not ask for `float32-filterable` (`FeaturesPolicy::Default`).
    let device = HeadlessDevice::with_options(
        DeviceOptions::default()
            .with_capture(true)
            .with_features(FeaturesPolicy::Default),
    )
    .expect("Vulkan adapter required; this test must not silently skip");
    assert!(
        !device.float32_filterable(),
        "this test needs a device without float32-filterable"
    );
    let src = texture::<R16Float>(&device, TextureUse::SAMPLED, &floats());
    let sampler = device
        .create_sampler(SamplerOptions::new(Filter::Linear, Address::ClampToEdge))
        .unwrap();
    // A quarter of a texel to the right of each texel centre of row 1.
    let columns: Vec<u32> = (0..W - 1).collect();
    let us: Vec<f32> = columns
        .iter()
        .map(|x| (*x as f32 + 0.75) / W as f32)
        .collect();
    let us_buffer = device.create_typed_buffer("us", &us, GpuBufferAccess::ReadOnly);
    let params = device
        .create_uniform(
            "params",
            &cap::Params {
                gain: 1.0,
                pad0: 0.0,
                pad1: 0.0,
                pad2: 0.0,
            },
        )
        .unwrap();
    let n = us.len() as u32;
    let out = out_buffer::<f32>(&device, n);
    let call = cap::sample_at::call(n, &params, &us_buffer, &src, &sampler, &out);
    let captured = cap::sample_at::capture(&device, &call)
        .expect("a linear sample of a 16-bit texture is captured, as it dispatches");
    cap::sample_at::dispatch(&device, n, &params, &us_buffer, &src, &sampler, &out).unwrap();
    let gpu = device.read_typed_buffer::<f32>(&out).unwrap();
    captured.run_all().unwrap();
    let twin = captured.buffer::<f32>("out").unwrap().read();
    for (i, x) in columns.iter().enumerate() {
        let (a, b) = (float_at(*x, 1), float_at(*x + 1, 1));
        let bound = linear_error_bound([a, b, a, b]);
        let reference = a + (b - a) * 0.25;
        assert!(
            (gpu[i] - reference).abs() <= bound,
            "column {x}: GPU {} against the host reference {reference} (bound {bound})",
            gpu[i]
        );
        assert!(
            (gpu[i] - twin[i]).abs() <= bound,
            "column {x}: GPU {} against twin {} (bound {bound})",
            gpu[i],
            twin[i]
        );
    }
}

#[test]
fn a_nearest_sample_replays_the_clamp_and_repeat_address_modes() {
    let device = capture_device();
    // Row 1, away from any texel edge: one coordinate inside the image, then one left and one right of it.
    let us = [10.5 / W as f32, -0.25f32, 1.25f32];
    let row = |x: u32| float_at(x, 1);
    // `floor(u * 67)` of the wrapped coordinate: 0.75 * 67 = 50.25 and 0.25 * 67 = 16.75.
    let cases = [
        (Address::ClampToEdge, [row(10), row(0), row(W - 1)]),
        (Address::Repeat, [row(10), row(50), row(16)]),
    ];
    for (address, want) in cases {
        let (gpu, twin) = sample_row(&device, SamplerOptions::new(Filter::Nearest, address), &us);
        assert_eq!(bytes(&gpu), bytes(&want), "{address:?}: the GPU result");
        assert_eq!(bytes(&twin), bytes(&gpu), "{address:?}: the twin");
    }
}

fn caller_texture(device: &HeadlessDevice, usage: wgpu::TextureUsages) -> wgpu::Texture {
    device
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
            format: wgpu::TextureFormat::R32Float,
            usage,
            view_formats: &[],
        })
}

#[test]
fn an_adopted_texture_without_copy_src_is_refused_with_a_hint_and_one_with_it_is_copied() {
    let device = device();
    let extent = Extent::new(W, H, 1);
    let out = out_buffer::<f32>(&device, W * H);

    let plain = device
        .adopt_texture_2d::<R32Float>(caller_texture(
            &device,
            wgpu::TextureUsages::TEXTURE_BINDING,
        ))
        .unwrap();
    let counted = device.gust_submissions();
    match cap::copy_f::capture(&device, &cap::copy_f::call_extent(extent, &plain, &out)) {
        Err(CaptureError::Read {
            parameter,
            error: Error::TextureCopyUsage { operation, missing },
            hint,
        }) => {
            assert_eq!(parameter, "src");
            assert_eq!((operation, missing), ("capture", "COPY_SRC"));
            assert!(
                hint.is_some_and(|hint| hint.contains("COPY_SRC")),
                "{hint:?}"
            );
        }
        other => panic!("expected the COPY_SRC refusal, got {:?}", other.map(|_| ())),
    }
    assert_eq!(
        device.gust_submissions(),
        counted,
        "the refusal falls before any copy is encoded"
    );

    let copyable = device
        .adopt_texture_2d::<R32Float>(caller_texture(
            &device,
            wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
        ))
        .unwrap();
    device.write_texture(&copyable, &floats()).unwrap();
    let captured =
        cap::copy_f::capture(&device, &cap::copy_f::call_extent(extent, &copyable, &out)).unwrap();
    assert_eq!(
        bytes(&captured.texture::<R32Float>("src").unwrap().read()),
        bytes(&floats())
    );
}

#[test]
fn a_pooled_texture_is_copied_as_the_gpu_holds_it() {
    let handle = device_handle();
    let extent = Extent::new(W, H, 1);
    let input = floats();
    let pooled =
        OwnedTexture2d::<R32Float>::from_texels_on(&handle, W, H, TextureUse::SAMPLED, &input)
            .unwrap();
    let out = out_buffer::<f32>(&handle, W * H);
    let captured =
        cap::copy_f::capture(&*handle, &cap::copy_f::call_extent(extent, &pooled, &out)).unwrap();
    assert_eq!(
        bytes(&captured.texture::<R32Float>("src").unwrap().read()),
        bytes(&input)
    );
    captured.run_all().unwrap();
    assert_eq!(
        bytes(&captured.buffer::<f32>("out").unwrap().read()),
        bytes(&input)
    );

    // An uncleared texture of the same size, after a previous owner wrote it and dropped it: the pool may hand the
    // previous owner's data back. The capture holds whatever the GPU holds, not what the twin's own uncleared texture
    // would (zeros), so it equals a readback of the texture (and not a particular data).
    drop(pooled);
    let again =
        OwnedTexture2d::<R32Float>::uncleared_on(&handle, W, H, TextureUse::SAMPLED).unwrap();
    let held = handle.read_texture(again.as_texture()).unwrap();
    let captured =
        cap::copy_f::capture(&*handle, &cap::copy_f::call_extent(extent, &again, &out)).unwrap();
    assert_eq!(
        bytes(&captured.texture::<R32Float>("src").unwrap().read()),
        bytes(&held),
        "the copy is what the GPU holds"
    );
}

#[test]
fn an_out_of_range_texel_read_panics_on_the_twin_and_an_id_outside_the_extent_is_refused() {
    let device = capture_device();
    let src = texture::<R32Uint>(&device, TextureUse::SAMPLED, &uints());
    // Two invocations (the buffers share one length); both read the texel at `at`, which is outside the texture.
    let at = device.create_typed_buffer("at", &[W + 5, 0u32], GpuBufferAccess::ReadOnly);
    let seen = out_buffer::<u32>(&device, 2);
    let captured = cap::peek::capture(&device, &cap::peek::call(2, &at, &src, &seen)).unwrap();
    let outcome = catch_unwind(AssertUnwindSafe(|| captured.run_element([0, 0, 0])));
    assert!(outcome.is_err(), "the twin checks every texel address");
    // A panic leaves the capture usable: the same run with an address in range works.
    let _ = captured.buffer::<u32>("at").unwrap().write(&[W - 1, 2]);
    captured.run_element([0, 0, 0]).unwrap();
    assert_eq!(
        captured.buffer::<u32>("seen").unwrap().read()[0],
        uints()[(2 * W + W - 1) as usize]
    );
    match captured.run_element([2, 0, 0]) {
        Err(ReplayError::OutOfExtent { id, .. }) => assert_eq!(id, [2, 0, 0]),
        other => panic!("expected OutOfExtent, got {other:?}"),
    }
}

#[test]
fn a_pixel_kernel_is_captured_like_any_other_and_replays_on_the_linear_twin() {
    let device = device();
    let n = 16u32;
    let texels: Vec<Vec4> = (0..n)
        .map(|x| Vec4::new(x as f32, 2.0 * x as f32, 0.5, 1.0))
        .collect();
    let image = device
        .create_texture_2d::<Rgba32Float>(n, 1, TextureUse::SAMPLED)
        .unwrap();
    device.write_texture(&image, &texels).unwrap();
    let nearest = device
        .create_sampler(SamplerOptions::new(Filter::Nearest, Address::ClampToEdge))
        .unwrap();
    let colours = out_buffer::<Vec4>(&device, n);

    let captured =
        pixel::row::capture(&device, &pixel::row::call(n, &image, &nearest, &colours)).unwrap();
    pixel::row::dispatch(&device, n, &image, &nearest, &colours).unwrap();
    let gpu = device.read_typed_buffer::<Vec4>(&colours).unwrap();
    // The host reference: texel x at its own centre, plus the width in every channel.
    let want: Vec<Vec4> = texels.iter().map(|t| *t + Vec4::splat(n as f32)).collect();
    assert_eq!(bytes(&gpu), bytes(&want), "the GPU result");
    captured.run_all().unwrap();
    assert_eq!(
        bytes(&captured.buffer::<Vec4>("colours").unwrap().read()),
        bytes(&gpu)
    );
}

/// `f16` values for a 16-bit texture: the edge set (negative zero, the smallest and largest subnormal, the smallest
/// normal, the largest finite value, both infinities) first, then multiples of 1/16 that `f16` holds exactly.
fn f16_values(count: u32) -> Vec<f32> {
    let edges = [
        -0.0f32,
        2f32.powi(-24),
        1023.0 * 2f32.powi(-24),
        2f32.powi(-14),
        65504.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
    ];
    (0..count)
        .map(|i| match edges.get(i as usize) {
            Some(edge) => *edge,
            None => ((i * 37) % 1000) as f32 / 16.0 - 30.0,
        })
        .collect()
}

/// A two-channel float texture of format `F` (a `Vec2` in the kernel) bound to `copy_v2`: the GPU result and the copy
/// are the host data bit for bit, and the twin is held in the `Rg32Float` carrier whatever `F` is.
fn check_vec2_texture<F: TextureFormat<Texel = Vec2>>(device: &HeadlessDevice, input: &[Vec2]) {
    let label = F::FORMAT.name();
    let extent = Extent::new(W, H, 1);
    let src = texture::<F>(device, TextureUse::SAMPLED, input);
    let out = out_buffer::<Vec2>(device, W * H);
    let captured =
        cap::copy_v2::capture(device, &cap::copy_v2::call_extent(extent, &src, &out)).unwrap();
    cap::copy_v2::dispatch_extent(device, extent, &src, &out).unwrap();
    let gpu = device.read_typed_buffer::<Vec2>(&out).unwrap();
    assert_eq!(bytes(&gpu), bytes(input), "{label}: the GPU result");
    let copy = captured.texture::<Rg32Float>("src").unwrap();
    assert_eq!(bytes(&copy.read()), bytes(input), "{label}: the copy");
    if F::FORMAT != Rg32Float::FORMAT {
        assert!(
            captured.texture::<F>("src").is_none(),
            "{label}: the marker the texture was bound with gives None"
        );
    }
    captured.run_all().unwrap();
    assert_eq!(
        bytes(&captured.buffer::<Vec2>("out").unwrap().read()),
        bytes(&gpu),
        "{label}: the twin"
    );
}

#[test]
fn sampled_vec2_and_ivec2_textures_are_held_in_their_32_bit_carriers() {
    let device = device();
    let extent = Extent::new(W, H, 1);
    let count = (W * H) as usize;

    // Rg32Float and Rg16Float: both are `Vec2` in the kernel and the same `Rg32Float` carrier on the twin.
    let wide: Vec<Vec2> = (0..count as u32)
        .map(|i| Vec2::new(float_at(i % W, i / W), -(i as f32) * 1.5))
        .collect();
    // `f16` holds these exactly, so the GPU texture reads back the host data.
    let half: Vec<Vec2> = f16_values(count as u32 + 1)
        .windows(2)
        .map(|pair| Vec2::new(pair[0], pair[1]))
        .collect();
    check_vec2_texture::<Rg32Float>(&device, &wide);
    check_vec2_texture::<Rg16Float>(&device, &half);

    // Rg32Sint: the signed carrier, negative values and the extremes.
    let signed: Vec<IVec2> = (0..count as i32)
        .map(|i| match i {
            0 => IVec2::new(i32::MIN, i32::MAX),
            1 => IVec2::new(-1, 0),
            _ => IVec2::new(i * 31 - 3000, 7 - i * 1_000_003),
        })
        .collect();
    let srci = texture::<Rg32Sint>(&device, TextureUse::SAMPLED, &signed);
    let out = out_buffer::<IVec2>(&device, W * H);
    let captured =
        cap::copy_i2::capture(&device, &cap::copy_i2::call_extent(extent, &srci, &out)).unwrap();
    cap::copy_i2::dispatch_extent(&device, extent, &srci, &out).unwrap();
    let gpu = device.read_typed_buffer::<IVec2>(&out).unwrap();
    assert_eq!(bytes(&gpu), bytes(&signed), "Rg32Sint: the GPU result");
    assert_eq!(
        bytes(&captured.texture::<Rg32Sint>("src").unwrap().read()),
        bytes(&signed),
        "Rg32Sint: the copy"
    );
    captured.run_all().unwrap();
    assert_eq!(
        bytes(&captured.buffer::<IVec2>("out").unwrap().read()),
        bytes(&gpu),
        "Rg32Sint: the twin"
    );
}

#[test]
fn sampled_r16float_and_r16uint_textures_widen_exactly_into_the_carrier() {
    let device = device();

    // R16Float at 67 by 3: the `f16` edge set, widened exactly into the `R32Float` carrier.
    let extent = Extent::new(W, H, 1);
    let values = f16_values(W * H);
    let src = texture::<R16Float>(&device, TextureUse::SAMPLED, &values);
    let out = out_buffer::<f32>(&device, W * H);
    let captured =
        cap::copy_f::capture(&device, &cap::copy_f::call_extent(extent, &src, &out)).unwrap();
    cap::copy_f::dispatch_extent(&device, extent, &src, &out).unwrap();
    let gpu = device.read_typed_buffer::<f32>(&out).unwrap();
    assert_eq!(bytes(&gpu), bytes(&values), "R16Float: the GPU result");
    assert_eq!(
        bytes(&captured.texture::<R32Float>("src").unwrap().read()),
        bytes(&values),
        "R16Float: the copy"
    );
    assert!(captured.texture::<R16Float>("src").is_none());
    captured.run_all().unwrap();
    assert_eq!(
        bytes(&captured.buffer::<f32>("out").unwrap().read()),
        bytes(&gpu),
        "R16Float: the twin"
    );

    // R16Uint at 3 by 2: a row of 6 bytes, which the copy must read without the 256-byte padding.
    let words = [0u32, 1, 255, 256, 65535, 1000];
    let src = device
        .create_texture_2d::<R16Uint>(3, 2, TextureUse::SAMPLED)
        .unwrap();
    device.write_texture(&src, &words).unwrap();
    let extent = Extent::new(3, 2, 1);
    let out = out_buffer::<u32>(&device, 6);
    let captured =
        cap::copy_u::capture(&device, &cap::copy_u::call_extent(extent, &src, &out)).unwrap();
    cap::copy_u::dispatch_extent(&device, extent, &src, &out).unwrap();
    let gpu = device.read_typed_buffer::<u32>(&out).unwrap();
    assert_eq!(gpu, words, "R16Uint: the GPU result");
    assert_eq!(
        captured.texture::<R32Uint>("src").unwrap().read(),
        words,
        "R16Uint: the copy"
    );
    assert!(captured.texture::<R16Uint>("src").is_none());
    captured.run_all().unwrap();
    assert_eq!(
        captured.buffer::<u32>("out").unwrap().read(),
        gpu,
        "R16Uint: the twin"
    );
}

// ---- the bound mip level and array layer (the second lander's three tests of ruling Q6, and one more) ----

/// Level 0 of the 16 by 8 sub-resource tests: distinct, exact in `f32`.
fn pattern_a(x: u32, y: u32) -> f32 {
    (x + 100 * y) as f32 * 0.25
}

/// Level 1 (8 by 4) or layer 1: values no texel of [`pattern_a`] has.
fn pattern_b(x: u32, y: u32) -> f32 {
    5000.0 + (x + 10 * y) as f32
}

fn pattern(width: u32, height: u32, at: fn(u32, u32) -> f32) -> Vec<f32> {
    (0..height)
        .flat_map(|y| (0..width).map(move |x| at(x, y)))
        .collect()
}

fn mip_options(levels: u32, layers: u32) -> TextureOptions {
    TextureOptions::new()
        .with_uses(TextureUse::SAMPLED | TextureUse::STORAGE)
        .with_mip_levels(levels)
        .with_layers(layers)
}

#[test]
fn capture_reads_the_bound_mip_level_not_level_0() {
    let device = device();
    let tex = device
        .create_texture_2d_with::<R32Float>(16, 8, mip_options(2, 1))
        .unwrap();
    let (a, b) = (pattern(16, 8, pattern_a), pattern(8, 4, pattern_b));
    device.write_subtexture(&tex.level(0).unwrap(), &a).unwrap();
    device.write_subtexture(&tex.level(1).unwrap(), &b).unwrap();

    let level = tex.level(1).unwrap();
    let extent = Extent::new(8, 4, 1);
    let out = out_buffer::<f32>(&device, 8 * 4);
    let captured =
        cap::copy_f::capture(&device, &cap::copy_f::call_extent(extent, &level, &out)).unwrap();
    cap::copy_f::dispatch_extent(&device, extent, &level, &out).unwrap();
    let gpu = device.read_typed_buffer::<f32>(&out).unwrap();
    assert_eq!(bytes(&gpu), bytes(&b), "the GPU result is level 1");

    let copy = captured.texture::<R32Float>("src").unwrap();
    assert_eq!(
        (copy.width(), copy.height()),
        (8, 4),
        "the level's own size"
    );
    assert_eq!(
        bytes(&copy.read()),
        bytes(&b),
        "the copy is level 1, not level 0"
    );
    captured.run_all().unwrap();
    assert_eq!(
        bytes(&captured.buffer::<f32>("out").unwrap().read()),
        bytes(&gpu)
    );
}

#[test]
fn capture_reads_the_bound_array_layer() {
    let device = device();
    let tex = device
        .create_texture_2d_with::<R32Float>(8, 4, mip_options(1, 2))
        .unwrap();
    let (a, b) = (pattern(8, 4, pattern_a), pattern(8, 4, pattern_b));
    device.write_subtexture(&tex.layer(0).unwrap(), &a).unwrap();
    device.write_subtexture(&tex.layer(1).unwrap(), &b).unwrap();

    let layer = tex.layer(1).unwrap();
    let extent = Extent::new(8, 4, 1);
    let out = out_buffer::<f32>(&device, 8 * 4);
    let captured =
        cap::copy_f::capture(&device, &cap::copy_f::call_extent(extent, &layer, &out)).unwrap();
    cap::copy_f::dispatch_extent(&device, extent, &layer, &out).unwrap();
    let gpu = device.read_typed_buffer::<f32>(&out).unwrap();
    assert_eq!(bytes(&gpu), bytes(&b), "the GPU result is layer 1");

    let copy = captured.texture::<R32Float>("src").unwrap();
    assert_eq!((copy.width(), copy.height()), (8, 4));
    assert_eq!(
        bytes(&copy.read()),
        bytes(&b),
        "the copy is layer 1, not layer 0"
    );
    captured.run_all().unwrap();
    assert_eq!(
        bytes(&captured.buffer::<f32>("out").unwrap().read()),
        bytes(&gpu)
    );
}

#[test]
fn a_level_bound_as_storage_and_the_next_sampled_replay_the_host_reference() {
    let device = device();
    let tex = device
        .create_texture_2d_with::<R32Float>(16, 8, mip_options(2, 1))
        .unwrap();
    let (a, b) = (pattern(16, 8, pattern_a), pattern(8, 4, pattern_b));
    let level0 = tex.level(0).unwrap();
    let level1 = tex.level(1).unwrap();
    device.write_subtexture(&level0, &a).unwrap();
    device.write_subtexture(&level1, &b).unwrap();
    // The host reference: `a(x, y) + 2 * b(x / 2, y / 2)`.
    let want: Vec<f32> = (0..8)
        .flat_map(|y| (0..16).map(move |x| (x, y)))
        .map(|(x, y)| pattern_a(x, y) + pattern_b(x / 2, y / 2) * 2.0)
        .collect();

    let extent = Extent::new(16, 8, 1);
    let captured = cap::upsample::capture(
        &device,
        &cap::upsample::call_extent(extent, &level1, &level0),
    )
    .unwrap();
    cap::upsample::dispatch_extent(&device, extent, &level1, &level0).unwrap();

    // Before the call: `dst` is level 0 (16 by 8) and `src` is level 1 (8 by 4).
    let dst = captured.texture::<R32Float>("dst").unwrap();
    assert_eq!((dst.width(), dst.height()), (16, 8));
    assert_eq!(bytes(&dst.read()), bytes(&a), "the copy of dst is level 0");
    let src = captured.texture::<R32Float>("src").unwrap();
    assert_eq!((src.width(), src.height()), (8, 4));
    assert_eq!(bytes(&src.read()), bytes(&b), "the copy of src is level 1");

    // The GPU: level 0 is the reference and level 1 is unchanged.
    assert_eq!(
        bytes(&device.read_subtexture(&level0).unwrap()),
        bytes(&want),
        "the GPU result"
    );
    assert_eq!(
        bytes(&device.read_subtexture(&level1).unwrap()),
        bytes(&b),
        "level 1 is unchanged"
    );

    // The replay, twice: each run starts from the captured level 0 again.
    for run in 0..2 {
        captured.run_all().unwrap();
        assert_eq!(
            bytes(&captured.texture::<R32Float>("dst").unwrap().read()),
            bytes(&want),
            "run {run}"
        );
        assert_eq!(
            bytes(&captured.texture::<R32Float>("src").unwrap().read()),
            bytes(&b),
            "run {run}: the sampled level is not touched"
        );
    }
}

#[test]
fn a_whole_chain_bound_to_a_kernel_is_refused_by_capture_as_by_a_dispatch() {
    let device = device();
    let tex = device
        .create_texture_2d_with::<R32Float>(16, 8, mip_options(2, 1))
        .unwrap();
    let extent = Extent::new(16, 8, 1);
    let out = out_buffer::<f32>(&device, 16 * 8);
    let counted = device.gust_submissions();
    let call = cap::copy_f::call_extent(extent, &tex, &out);
    match cap::copy_f::capture(&device, &call) {
        Err(CaptureError::Call(Error::TextureSubresource { .. })) => {}
        other => panic!(
            "expected Call(TextureSubresource), got {:?}",
            other.map(|_| ())
        ),
    }
    match cap::copy_f::dispatch_extent(&device, extent, &tex, &out) {
        Err(Error::TextureSubresource { .. }) => {}
        other => panic!("expected TextureSubresource, got {other:?}"),
    }
    assert_eq!(
        device.gust_submissions(),
        counted,
        "neither made a submission"
    );
}

/// A direct `capture_texture` call has no call check in front of it. A whole chain or array is refused there too, in
/// every build profile (a `debug_assert` would copy level 0 in release).
#[test]
fn a_direct_capture_texture_of_a_whole_chain_or_array_is_refused() {
    let device = device();
    let chain = device
        .create_texture_2d_with::<R32Float>(16, 8, mip_options(2, 1))
        .unwrap();
    let array = device
        .create_texture_2d_with::<R32Float>(8, 4, mip_options(1, 2))
        .unwrap();
    let counted = device.gust_submissions();
    for (name, binding) in [
        (
            "two levels",
            chain.bind(Access::ReadOnly, LengthRule::Independent),
        ),
        (
            "two layers",
            array.bind(Access::ReadOnly, LengthRule::Independent),
        ),
    ] {
        match device.capture_texture(&binding) {
            Err(Error::TextureSubresource { operation, reason }) => {
                assert_eq!(operation, "capture", "{name}");
                assert!(reason.contains("bind `level(k)`"), "{name}: {reason}");
            }
            other => panic!(
                "{name}: expected TextureSubresource, got {:?}",
                other.map(|_| ())
            ),
        }
    }
    assert_eq!(device.gust_submissions(), counted, "nothing was copied");
}

#[test]
fn a_wrong_format_a_missing_use_and_a_missing_copy_src_are_refused_and_copy_nothing() {
    let device = device();
    let extent = Extent::new(W, H, 1);

    // A sampled parameter bound to a texture without the `SAMPLED` use.
    let storage_only = texture::<R32Float>(&device, TextureUse::STORAGE, &floats());
    let out = out_buffer::<f32>(&device, W * H);
    let counted = device.gust_submissions();
    match cap::copy_f::capture(
        &device,
        &cap::copy_f::call_extent(extent, &storage_only, &out),
    ) {
        Err(CaptureError::Call(Error::TextureUse { parameter, .. })) => {
            assert_eq!(parameter, "src");
        }
        other => panic!("expected Call(TextureUse), got {:?}", other.map(|_| ())),
    }
    assert_eq!(
        device.gust_submissions(),
        counted,
        "the refusals fall before any copy"
    );

    // A storage parameter bound to a texture of another format with the same texel type: `R16Float` reads as `f32`
    // like `R32Float`, so the typed call accepts it and the call check refuses it (the format is checked before the use).
    let half = texture::<R16Float>(&device, TextureUse::SAMPLED, &floats());
    let counted = device.gust_submissions();
    let from_capture = match cap::bump_f::capture(&device, &cap::bump_f::call_extent(extent, &half))
    {
        Err(CaptureError::Call(error @ Error::TextureFormat { .. })) => {
            let Error::TextureFormat {
                parameter, actual, ..
            } = &error
            else {
                unreachable!()
            };
            assert_eq!(parameter, "field");
            assert_eq!(*actual, gust::texture::Format::R16Float);
            error.to_string()
        }
        other => panic!("expected Call(TextureFormat), got {:?}", other.map(|_| ())),
    };
    match cap::bump_f::dispatch_extent(&device, extent, &half) {
        Err(error @ Error::TextureFormat { .. }) => assert_eq!(error.to_string(), from_capture),
        other => panic!("expected TextureFormat, got {other:?}"),
    }
    assert_eq!(device.gust_submissions(), counted, "nothing was copied");

    // A write-only parameter bound to an adopted texture with `STORAGE_BINDING` and no `COPY_SRC`: the capture reads
    // every texel, so it refuses it like a sampled one, and nothing is copied.
    let adopted = device
        .adopt_texture_2d::<Rgba32Float>(device.wgpu_device().create_texture(
            &wgpu::TextureDescriptor {
                label: Some("caller texture"),
                size: wgpu::Extent3d {
                    width: W,
                    height: H,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba32Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING,
                view_formats: &[],
            },
        ))
        .unwrap();
    let counted = device.gust_submissions();
    match cap::fill_left::capture(&device, &cap::fill_left::call_extent(extent, &adopted)) {
        Err(CaptureError::Read {
            parameter,
            error: Error::TextureCopyUsage { operation, missing },
            ..
        }) => {
            assert_eq!(parameter, "out");
            assert_eq!((operation, missing), ("capture", "COPY_SRC"));
        }
        other => panic!("expected the COPY_SRC refusal, got {:?}", other.map(|_| ())),
    }
    assert_eq!(device.gust_submissions(), counted, "nothing was copied");
}
