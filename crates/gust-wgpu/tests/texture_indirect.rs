//! Texture kernels through `encode_dispatch_indirect` (slice m15.texpaths, M15 item 2, row T5a; Gpu tier, RTX 5090).
//!
//! This file runs in the plain Gpu suite and needs no compile-time switch; every test opens its own device handle. Its
//! tests count in the Gpu suite pin. The kernels are `#[gpu_module]` kernels over `R32Uint` and `R32Float`, and every
//! expectation is a constant or a host loop, never a shader shadow body. Cases A, B and C have a kernel-level twin in
//! `crates/gust/tests/textures_twin.rs` (the same grids as an extent; B's twin samples into a texture, not a buffer,
//! and A's twin has no zero grid). D, E, F and G are host-side rules of the indirect path and have no twin. The
//! indirect launch itself is GPU-only.
//!
//! - A: a kernel writes the workgroup counts and the indirect dispatch that follows in the same encoder stores to a
//!   storage texture: only the texels of the launched workgroups change, for five grids (a zero among them).
//! - B: the same with a sampled texture and a sampler, stored into a buffer (the sampler reaches the bind group).
//! - C: a mip level and an array layer (`GpuSubTexture2d`): only the bound cell changes.
//! - D: aliasing is still refused (a texture bound twice with a write), and two layers of one texture are accepted.
//! - E: the independence rule is still the buffer bindings' own (`IndirectBindingLength`).
//! - F: a pooled texture stays out of the pool while the encoded job lives, though its owner is dropped.
//! - G: samplers given to a kernel with no sampler parameter are `BindingCount` on the plain form, as `encode_batch`
//!   refuses them (a defect fix under D344, ruled).

#![cfg_attr(not(target_arch = "wasm32"), allow(clippy::disallowed_methods))]

mod common;

use common::device_handle;

use gust::{
    Access, LengthRule, Resource, TextureUse,
    texture::{Address, Filter, R32Float, R32Uint, SamplerOptions},
};
use gust_wgpu::{
    BufferBinding, BufferDispatch, DeviceHandle, Error, GpuBuffer, GpuBufferAccess,
    GpuSamplerBinding, GpuTexture2d, GpuVec, HeadlessDevice, OwnedTexture2d, RenderUse, wgpu,
};

#[gust::gpu_module]
mod ti {
    /// One invocation writes the three workgroup counts: `counts[0]` by `counts[1]` by 1.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn write_grid(
        id: SV_DispatchThreadID,
        counts: StructuredBuffer<u32>,
        mut args: RWStructuredBuffer<u32>,
    ) {
        if id.x == 0u32 {
            args[0u32] = counts[0u32];
            args[1u32] = counts[1u32];
            args[2u32] = 1u32;
        }
    }

    /// `dst(x, y) = y * 1000 + x + 1` for the texels of the launched workgroups.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn fill(id: SV_DispatchThreadID, mut dst: WriteTexture2D<R32Uint>) {
        if id.x < dst.width() && id.y < dst.height() {
            dst.store(id.x, id.y, id.y * 1000u32 + id.x + 1u32);
        }
    }

    /// A nearest `sample` of every texel centre into a buffer, row-major.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn sample_out(
        id: SV_DispatchThreadID,
        src: Texture2D<f32>,
        filter: Sampler,
        mut out: RWStructuredBuffer<f32>,
    ) {
        let w = src.width();
        let h = src.height();
        if id.x < w && id.y < h {
            out[id.y * w + id.x] = src.sample(
                filter,
                (id.x as f32 + 0.5f32) / w as f32,
                (id.y as f32 + 0.5f32) / h as f32,
            );
        }
    }

    /// Two read-write textures swap their texels.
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
}

const STORAGE: TextureUse = TextureUse::SAMPLED.union(TextureUse::STORAGE);
const SENTINEL: u32 = 7777;
/// The workgroup side of every kernel here.
const GROUP: u32 = 8;

fn encoder(device: &DeviceHandle) -> wgpu::CommandEncoder {
    device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default())
}

fn submit_and_wait(
    device: &HeadlessDevice,
    encoder: wgpu::CommandEncoder,
    jobs: Vec<gust_wgpu::EncodedJob<'_>>,
) {
    let index = device.wgpu_queue().submit([encoder.finish()]);
    for job in jobs {
        job.submitted(&index).wait().unwrap();
    }
}

fn read_write<R: Resource<Device = HeadlessDevice>>(resource: &R) -> BufferBinding<'_> {
    resource.bind(Access::ReadWrite, LengthRule::Independent)
}

fn read_only<R: Resource<Device = HeadlessDevice>>(resource: &R) -> BufferBinding<'_> {
    resource.bind(Access::ReadOnly, LengthRule::Independent)
}

/// The texels `fill` leaves after a launch of `gx` by `gy` workgroups over a `width` by `height` texture: its own value
/// inside the launched rectangle, `before` elsewhere.
fn filled(width: u32, height: u32, gx: u32, gy: u32, before: &[u32]) -> Vec<u32> {
    let mut texels = before.to_vec();
    for y in 0..height.min(gy * GROUP) {
        for x in 0..width.min(gx * GROUP) {
            texels[(y * width + x) as usize] = y * 1000 + x + 1;
        }
    }
    texels
}

fn grid_args(handle: &DeviceHandle) -> GpuVec<u32> {
    GpuVec::from_slice_with_use_on(handle, &[9, 9, 9], RenderUse::INDIRECT).unwrap()
}

/// A: five grids written by a kernel of the same encoder, then the indirect dispatch of a storage-texture kernel.
#[test]
fn a_grid_written_by_a_kernel_launches_a_texture_kernel_that_stores_to_a_storage_texture() {
    let handle = device_handle();
    let device: &HeadlessDevice = &handle;
    let (width, height) = (32u32, 32u32);
    let texture: GpuTexture2d<R32Uint> = device.create_texture_2d(width, height, STORAGE).unwrap();
    let sentinel = vec![SENTINEL; (width * height) as usize];
    for (gx, gy) in [(1u32, 1u32), (2, 3), (4, 4), (0, 2), (3, 0)] {
        device.write_texture(&texture, &sentinel).unwrap();
        let counts = device.create_typed_buffer("counts", &[gx, gy], GpuBufferAccess::ReadWrite);
        let args = grid_args(&handle);
        let write = [
            BufferBinding::read_only(&counts).independent_length(),
            BufferBinding::read_write(args.as_buffer()).independent_length(),
        ];
        let bindings = [read_write(&texture)];
        let mut recording = encoder(&handle);
        let before = device.gust_submissions();
        let first = device
            .encode_batch(
                &mut recording,
                &[BufferDispatch::new(&ti::write_grid::DESCRIPTOR, 1, &write)],
            )
            .unwrap();
        let second = device
            .encode_dispatch_indirect(
                &mut recording,
                &BufferDispatch::new(&ti::fill::DESCRIPTOR, 1, &bindings),
                args.as_buffer(),
                0,
            )
            .unwrap();
        submit_and_wait(device, recording, vec![first, second]);
        assert_eq!(
            device.gust_submissions(),
            before,
            "grid {gx}x{gy}: GUST made no submission"
        );
        assert_eq!(args.to_vec().unwrap(), [gx, gy, 1], "grid {gx}x{gy}: args");
        assert_eq!(
            device.read_texture(&texture).unwrap(),
            filled(width, height, gx, gy, &sentinel),
            "grid {gx}x{gy}"
        );
    }
}

/// B: a sampled texture and a sampler through the indirect dispatch, into an independent buffer.
#[test]
fn an_indirect_dispatch_samples_a_texture_with_a_sampler_into_a_buffer() {
    let handle = device_handle();
    let device: &HeadlessDevice = &handle;
    let (width, height) = (16u32, 16u32);
    let texture: GpuTexture2d<R32Float> = device.create_texture_2d(width, height, STORAGE).unwrap();
    let values: Vec<f32> = (0..width * height).map(|i| (i * 3 + 1) as f32).collect();
    device.write_texture(&texture, &values).unwrap();
    let sampler = device
        .create_sampler(SamplerOptions::new(Filter::Nearest, Address::ClampToEdge))
        .unwrap();
    for (gx, gy) in [(2u32, 2u32), (1, 2), (2, 1)] {
        let out: GpuBuffer<f32> = device.create_typed_buffer(
            "out",
            &vec![-1.0f32; (width * height) as usize],
            GpuBufferAccess::ReadWrite,
        );
        let args =
            GpuVec::from_slice_with_use_on(&handle, &[gx, gy, 1], RenderUse::INDIRECT).unwrap();
        let bindings = [
            read_only(&texture),
            BufferBinding::read_write(&out).independent_length(),
        ];
        let samplers = [GpuSamplerBinding::new(&sampler)];
        let mut recording = encoder(&handle);
        let job = device
            .encode_dispatch_indirect(
                &mut recording,
                &BufferDispatch::new(&ti::sample_out::DESCRIPTOR, 1, &bindings)
                    .with_samplers(&samplers),
                args.as_buffer(),
                0,
            )
            .unwrap();
        submit_and_wait(device, recording, vec![job]);
        let want: Vec<f32> = (0..height)
            .flat_map(|y| {
                let values = &values;
                (0..width).map(move |x| {
                    if x < gx * GROUP && y < gy * GROUP {
                        values[(y * width + x) as usize]
                    } else {
                        -1.0
                    }
                })
            })
            .collect();
        assert_eq!(
            device.read_typed_buffer(&out).unwrap(),
            want,
            "grid {gx}x{gy}"
        );
    }
}

fn seed(level: u32, layer: u32, texels: u32) -> Vec<u32> {
    (0..texels)
        .map(|i| 50_000 + level * 1000 + layer * 100 + i)
        .collect()
}

/// C: one mip level of one layer of a 16 by 16 chain with three levels and two layers. Only the bound cell changes,
/// inside the launched rectangle.
#[test]
fn an_indirect_dispatch_writes_one_mip_level_and_one_array_layer_and_nothing_else() {
    let handle = device_handle();
    let device: &HeadlessDevice = &handle;
    let texture: OwnedTexture2d<R32Uint> = OwnedTexture2d::zeroed_on(
        &handle,
        16,
        16,
        gust::texture::TextureOptions::new()
            .with_uses(STORAGE)
            .with_mip_levels(3)
            .with_layers(2),
    )
    .unwrap();
    let size = |level: u32| (16u32 >> level).max(1);
    let seeds = |texture: &OwnedTexture2d<R32Uint>| {
        for level in 0..3 {
            for layer in 0..2 {
                let sub = texture.sub(level, layer).unwrap();
                device
                    .write_subtexture(&sub, &seed(level, layer, size(level) * size(level)))
                    .unwrap();
            }
        }
    };
    // (level, layer, grid)
    for (level, layer, gx, gy) in [(0u32, 1u32, 2u32, 1u32), (1, 1, 1, 1), (2, 0, 1, 1)] {
        seeds(&texture);
        let sub = texture.sub(level, layer).unwrap();
        let args =
            GpuVec::from_slice_with_use_on(&handle, &[gx, gy, 1], RenderUse::INDIRECT).unwrap();
        let bindings = [read_write(&sub)];
        let mut recording = encoder(&handle);
        let job = device
            .encode_dispatch_indirect(
                &mut recording,
                &BufferDispatch::new(&ti::fill::DESCRIPTOR, 1, &bindings),
                args.as_buffer(),
                0,
            )
            .unwrap();
        submit_and_wait(device, recording, vec![job]);
        for other_level in 0..3 {
            for other_layer in 0..2 {
                let cell = texture.sub(other_level, other_layer).unwrap();
                let side = size(other_level);
                let before = seed(other_level, other_layer, side * side);
                let want = if (other_level, other_layer) == (level, layer) {
                    filled(side, side, gx, gy, &before)
                } else {
                    before
                };
                assert_eq!(
                    device.read_subtexture(&cell).unwrap(),
                    want,
                    "bound cell ({level}, {layer}) grid {gx}x{gy}: cell ({other_level}, {other_layer})"
                );
            }
        }
    }
}

/// D: a texture bound twice with a write is still `AliasedBinding`, naming both parameters; two layers of one texture
/// are two resources and are accepted (and swapped).
#[test]
fn aliasing_is_still_refused_and_two_layers_of_one_texture_are_two_resources() {
    let handle = device_handle();
    let device: &HeadlessDevice = &handle;
    let args = GpuVec::from_slice_with_use_on(&handle, &[1u32, 1, 1], RenderUse::INDIRECT).unwrap();
    let texture: GpuTexture2d<R32Uint> = device.create_texture_2d(8, 8, STORAGE).unwrap();
    let both = [read_write(&texture), read_write(&texture)];
    let mut recording = encoder(&handle);
    match device.encode_dispatch_indirect(
        &mut recording,
        &BufferDispatch::new(&ti::swap_u::DESCRIPTOR, 1, &both),
        args.as_buffer(),
        0,
    ) {
        Err(Error::AliasedBinding { first, second, .. }) => {
            assert_eq!((first.as_str(), second.as_str()), ("a", "b"));
        }
        other => panic!("expected AliasedBinding, got {:?}", other.err()),
    }

    let layered: OwnedTexture2d<R32Uint> = OwnedTexture2d::zeroed_on(
        &handle,
        8,
        8,
        gust::texture::TextureOptions::new()
            .with_uses(STORAGE)
            .with_layers(2),
    )
    .unwrap();
    let (zero, one) = (layered.sub(0, 0).unwrap(), layered.sub(0, 1).unwrap());
    device.write_subtexture(&zero, &seed(0, 0, 64)).unwrap();
    device.write_subtexture(&one, &seed(0, 1, 64)).unwrap();
    let bindings = [read_write(&zero), read_write(&one)];
    let mut recording = encoder(&handle);
    let job = device
        .encode_dispatch_indirect(
            &mut recording,
            &BufferDispatch::new(&ti::swap_u::DESCRIPTOR, 1, &bindings),
            args.as_buffer(),
            0,
        )
        .unwrap();
    submit_and_wait(device, recording, vec![job]);
    assert_eq!(device.read_subtexture(&zero).unwrap(), seed(0, 1, 64));
    assert_eq!(device.read_subtexture(&one).unwrap(), seed(0, 0, 64));
}

/// E: in a kernel with a texture the independence rule is the buffer bindings' own: a buffer without
/// `independent_length` is `IndirectBindingLength` naming it, in a kernel that also has a texture and a sampler.
#[test]
fn a_buffer_binding_of_a_texture_kernel_must_still_be_independent() {
    let handle = device_handle();
    let device: &HeadlessDevice = &handle;
    let args = GpuVec::from_slice_with_use_on(&handle, &[1u32, 1, 1], RenderUse::INDIRECT).unwrap();
    let texture: GpuTexture2d<R32Float> = device.create_texture_2d(8, 8, STORAGE).unwrap();
    let sampler = device.create_sampler(SamplerOptions::default()).unwrap();
    let samplers = [GpuSamplerBinding::new(&sampler)];
    let out: GpuBuffer<f32> =
        device.create_typed_buffer("out", &[0.0f32; 64], GpuBufferAccess::ReadWrite);
    let bindings = [read_only(&texture), BufferBinding::read_write(&out)];
    let mut recording = encoder(&handle);
    match device.encode_dispatch_indirect(
        &mut recording,
        &BufferDispatch::new(&ti::sample_out::DESCRIPTOR, 1, &bindings).with_samplers(&samplers),
        args.as_buffer(),
        0,
    ) {
        Err(Error::IndirectBindingLength { parameter }) => assert_eq!(parameter, "out"),
        other => panic!("expected IndirectBindingLength, got {:?}", other.err()),
    }
}

/// F: the lease of a pooled texture. The encoded job holds it after the owner is dropped, so the texture is not
/// handed out again before the submission has run; the job's wait gives it back.
#[test]
fn an_encoded_indirect_job_holds_the_lease_of_a_pooled_texture() {
    let handle = device_handle();
    let device: &HeadlessDevice = &handle;
    let pool = device.texture_pool();
    let texture: OwnedTexture2d<R32Uint> = OwnedTexture2d::uncleared_on(
        &handle,
        16,
        16,
        gust::texture::TextureOptions::new().with_uses(STORAGE),
    )
    .unwrap();
    let args = GpuVec::from_slice_with_use_on(&handle, &[2u32, 2, 1], RenderUse::INDIRECT).unwrap();
    let mut recording = encoder(&handle);
    let job = {
        let sub = texture.level(0).unwrap();
        let bindings = [read_write(&sub)];
        device
            .encode_dispatch_indirect(
                &mut recording,
                &BufferDispatch::new(&ti::fill::DESCRIPTOR, 1, &bindings),
                args.as_buffer(),
                0,
            )
            .unwrap()
    };
    drop(texture);
    let stats = pool.stats();
    assert_eq!(
        (stats.outstanding, stats.free_textures),
        (1, 0),
        "the encoded job holds the texture"
    );
    submit_and_wait(device, recording, vec![job]);
    let stats = pool.stats();
    assert_eq!(
        (stats.outstanding, stats.free_textures),
        (0, 1),
        "the job's wait gives it back"
    );
}

/// G: samplers handed to a kernel with no sampler parameter are `BindingCount { expected: 0, actual: 1 }` on the plain
/// indirect form, as `encode_batch` refuses them. The plain form used to ignore them (a defect fix under D344).
#[test]
fn samplers_given_to_a_kernel_with_no_sampler_parameter_are_a_binding_count_error() {
    let handle = device_handle();
    let device: &HeadlessDevice = &handle;
    let sampler = device.create_sampler(SamplerOptions::default()).unwrap();
    let samplers = [GpuSamplerBinding::new(&sampler)];
    let counts = device.create_typed_buffer("counts", &[1u32, 1], GpuBufferAccess::ReadWrite);
    let args = grid_args(&handle);
    // The kernel writes a buffer of its own, not `args` (a read-write binding of `args` is `AliasedBinding`).
    let target: GpuBuffer<u32> =
        device.create_typed_buffer("target", &[0u32; 3], GpuBufferAccess::ReadWrite);
    let bindings = [
        BufferBinding::read_only(&counts).independent_length(),
        BufferBinding::read_write(&target).independent_length(),
    ];
    let dispatch =
        BufferDispatch::new(&ti::write_grid::DESCRIPTOR, 1, &bindings).with_samplers(&samplers);
    let mut recording = encoder(&handle);
    match device.encode_dispatch_indirect(&mut recording, &dispatch, args.as_buffer(), 0) {
        Err(Error::BindingCount { expected, actual }) => assert_eq!((expected, actual), (0, 1)),
        other => panic!("expected BindingCount, got {:?}", other.err()),
    }
    // The batch path refuses the same call with the same error.
    match device.encode_batch(&mut recording, &[dispatch]) {
        Err(Error::BindingCount { expected, actual }) => assert_eq!((expected, actual), (0, 1)),
        other => panic!(
            "expected BindingCount from encode_batch, got {:?}",
            other.err()
        ),
    }
    // Without the samplers the same call is accepted.
    let plain = BufferDispatch::new(&ti::write_grid::DESCRIPTOR, 1, &bindings);
    let job = device
        .encode_dispatch_indirect(&mut recording, &plain, args.as_buffer(), 0)
        .unwrap();
    submit_and_wait(device, recording, vec![job]);
    assert_eq!(device.read_typed_buffer(&target).unwrap(), [1, 1, 1]);
}
