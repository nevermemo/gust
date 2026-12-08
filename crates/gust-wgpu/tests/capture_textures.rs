//! Capture and replay of texture kernels (slice m15.texcap, M15 item 2; Gpu tier, RTX 5090).
//!
//! `capture` copies a call's bound textures and records its samplers; `run_element`, `run_until` and `run_all` then
//! replay chosen invocations on the CPU twin over those copies. Every GPU result comes from a real dispatch, and every
//! expected value is computed in this file from the inputs alone (never by a kernel and never by the twin). The twin
//! assertion is added beside the GPU assertion, never in place of it.
//!
//! What this file shows:
//!
//! - A sampled texture is held in the 32-bit carrier of its texel type (`R32Float` for `f32`, `Rgba32Float` for `Vec4`,
//!   `R32Uint` for `u32`), also when the GPU texture is `Rgba16Float`, and the marker it was bound with gives `None`.
//! - A storage texture (read-write) and a write-only texture keep their pre-call contents, restored before every run;
//!   a store rounds in the texture's own format.
//! - A sampler is recorded with its options and rebound; a nearest `sample` at texel centres is exact.
//! - A mixed kernel (uniform, buffer, texture, sampler) is copied in declaration order.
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
use gust::capture::{Error as CaptureError, ReplayError};
use gust::math::Vec4;
use gust::texture::{
    Address, Filter, R32Float, R32Uint, Rgba16Float, Rgba32Float, SamplerOptions, TextureFormat,
    TextureUse,
};
use gust::{Extent, pod_slice_as_bytes};
use gust_wgpu::{DeviceOptions, Error, GpuBufferAccess, HeadlessDevice, OwnedTexture2d};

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

    /// Write-only, 16-bit: the stored value is rounded to `f16` by the texture.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn fill_third(id: SV_DispatchThreadID, mut out: WriteTexture2D<Rgba16Float>) {
        if id.x < out.width() && id.y < out.height() {
            out.store(
                id.x,
                id.y,
                Vec4::new(0.1f32, 1.0f32 / 3.0f32, id.x as f32, 1.0f32),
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

#[test]
fn a_write_only_f16_texture_rounds_the_store_as_the_gpu_texture_does() {
    let device = device();
    let extent = Extent::new(W, H, 1);
    let out = texture::<Rgba16Float>(
        &device,
        TextureUse::STORAGE,
        &vec![Vec4::splat(0.0); (W * H) as usize],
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
    captured.run_all().unwrap();
    let twin = captured.texture::<Rgba16Float>("out").unwrap().read();
    assert_eq!(
        bytes(&twin),
        bytes(&gpu),
        "the twin's store rounds like the GPU's"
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
    let device = device();
    let src = texture::<R32Float>(&device, TextureUse::SAMPLED, &floats());
    let linear = SamplerOptions::new(Filter::Linear, Address::ClampToEdge);
    let sampler = match device.create_sampler(linear) {
        Ok(sampler) => sampler,
        Err(_) => return,
    };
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
    let capture = cap::sample_at::capture(&device, &call);
    let dispatch = cap::sample_at::dispatch(&device, 1, &params, &us_buffer, &src, &sampler, &out);
    // The device either takes the linear sampler in both or refuses it in both, with the same error.
    match (capture, dispatch) {
        (Ok(_), Ok(())) => {}
        (Err(CaptureError::Call(captured)), Err(dispatched)) => {
            assert_eq!(captured.to_string(), dispatched.to_string());
        }
        (capture, dispatch) => panic!(
            "capture and dispatch disagree: {:?} against {dispatch:?}",
            capture.map(|_| ())
        ),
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
