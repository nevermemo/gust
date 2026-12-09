//! Texture region transfers and an in-frame texture read (slice m15.texio, M15 item 2, row T3; Gpu tier, RTX 5090).
//!
//! This file runs in the plain Gpu suite and needs no compile-time switch; every test opens its own device, so no pool
//! is shared between tests. Its tests count in the Gpu suite pin. Each expectation is a constant or a host loop over a
//! plain `Vec` model, never a shader shadow body. The twin of the region calls is `CpuTexture2d::write_region` and
//! `read_region`: tests A, B and C run it beside the GPU against the same model (and
//! `crates/gust/tests/textures_twin.rs` has its own twin-only tests); the encoder and pool tests are GPU only and have
//! no twin.
//!
//! - A: regions at every corner and edge, of one texel and of the whole texture, written and read back against the
//!   model, and the async read.
//! - B: rows at and across the 256-byte padding of the readback staging (a row of 252, 256, 260, 512 and 516 bytes).
//! - C: a region of a mip level and of an array layer, with every other sub-resource untouched.
//! - D: a kernel loads what a region write wrote (the write's position, seen by the GPU and not by the read path).
//! - E: a read recorded in the caller's encoder sees that frame's kernel writes (and the one before the kernel sees
//!   the old texels), and GUST makes no submission for the frame.
//! - F: the staging buffer returns to the pool after every read (whole, region, async), and is reused.
//! - G: an encoded read dropped unsubmitted retires its lease; a pending read dropped mapped, before or after the
//!   mapping's callback, is recycled.
//! - H: the refusals: a region outside the level, a zero side, a wrong texel count, no `COPY_SRC` or `COPY_DST`, a
//!   texture of another device. An error records nothing.
//! - I: an `Rgba16Float` texture, whose stored texel is 8 bytes; J: an `Rgba32Float` one, 16 bytes.
//! - K: a read whose staging class is above 64 MiB changes no pool statistic.
//! - L: an encoded read keeps a pooled texture out of the texture pool, so a dropped owner's allocation is not handed
//!   to a new owner before the read has finished.

#![cfg_attr(not(target_arch = "wasm32"), allow(clippy::disallowed_methods))]

mod common;

use common::{device, device_handle, drive};

use gust::{
    Access, Extent, LengthRule, Resource, TextureUse,
    cpu::CpuDevice,
    math::Vec4,
    texture::{R32Float, R32Uint, Rgba16Float, Rgba32Float, TextureOptions},
};
use gust_wgpu::{
    BufferBinding, BufferDispatch, Error, GpuBuffer, GpuBufferAccess, GpuTexture2d, HeadlessDevice,
    OwnedTexture2d, wgpu,
};

#[gust::gpu_module]
mod tio {
    /// `dst(x, y) = y * 1000 + x + 1` for every texel.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn fill(id: SV_DispatchThreadID, mut dst: WriteTexture2D<R32Uint>) {
        if id.x < dst.width() && id.y < dst.height() {
            dst.store(id.x, id.y, id.y * 1000u32 + id.x + 1u32);
        }
    }

    /// `out[y * width + x] = src.load(x, y)`.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn copy_out(
        id: SV_DispatchThreadID,
        src: Texture2D<u32>,
        mut out: RWStructuredBuffer<u32>,
    ) {
        let w = src.width();
        if id.x < w && id.y < src.height() {
            out[id.y * w + id.x] = src.load(id.x, id.y);
        }
    }
}

const STORAGE: TextureUse = TextureUse::SAMPLED.union(TextureUse::STORAGE);
const SENTINEL: u32 = 7777;

/// Deterministic, distinct-looking values for the texels of a region.
fn seeded(seed: u32, count: usize) -> Vec<u32> {
    (0..count as u32)
        .map(|i| {
            seed.wrapping_mul(2_654_435_761)
                .wrapping_add(i.wrapping_mul(40_503))
                ^ (i << 7)
        })
        .collect()
}

/// The host model: the texels of the rectangle `size` at `origin` of a `width`-wide row-major texture.
fn rect(model: &[u32], width: u32, origin: (u32, u32), size: (u32, u32)) -> Vec<u32> {
    let mut out = Vec::new();
    for y in origin.1..origin.1 + size.1 {
        for x in origin.0..origin.0 + size.0 {
            out.push(model[(y * width + x) as usize]);
        }
    }
    out
}

/// The host model of a region write.
fn put(model: &mut [u32], width: u32, origin: (u32, u32), size: (u32, u32), texels: &[u32]) {
    assert_eq!(texels.len(), (size.0 * size.1) as usize);
    for row in 0..size.1 {
        for col in 0..size.0 {
            model[((origin.1 + row) * width + origin.0 + col) as usize] =
                texels[(row * size.0 + col) as usize];
        }
    }
}

fn read_only<R: Resource<Device = HeadlessDevice>>(resource: &R) -> BufferBinding<'_> {
    resource.bind(Access::ReadOnly, LengthRule::Independent)
}

fn read_write<R: Resource<Device = HeadlessDevice>>(resource: &R) -> BufferBinding<'_> {
    resource.bind(Access::ReadWrite, LengthRule::Independent)
}

fn encoder(device: &HeadlessDevice) -> wgpu::CommandEncoder {
    device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default())
}

/// The texture `width` by `height` of `R32Uint`, holding `model`.
fn texture_of(
    device: &HeadlessDevice,
    width: u32,
    height: u32,
    model: &[u32],
) -> GpuTexture2d<R32Uint> {
    let texture = device.create_texture_2d(width, height, STORAGE).unwrap();
    device.write_texture(&texture, model).unwrap();
    texture
}

/// A: regions at every corner and edge, one texel, the whole texture.
#[test]
fn regions_at_every_edge_and_of_one_texel_write_and_read_back_against_the_model() {
    let device = device();
    let (width, height) = (70u32, 40u32);
    let mut model = vec![SENTINEL; (width * height) as usize];
    let texture = texture_of(&device, width, height, &model);
    let sub = texture.sub(0, 0).unwrap();
    let cpu = CpuDevice::new();
    let twin = cpu.texture_2d::<R32Uint>(width, height, STORAGE).unwrap();
    twin.write(&model).unwrap();
    // (origin, size): the four corners, a top and a bottom row, a left and a right column, one texel at the corners
    // and in the middle, the last texel, and the whole texture.
    let regions: [((u32, u32), (u32, u32)); 14] = [
        ((0, 0), (5, 3)),
        ((65, 0), (5, 3)),
        ((0, 37), (5, 3)),
        ((65, 37), (5, 3)),
        ((0, 0), (70, 1)),
        ((0, 39), (70, 1)),
        ((0, 0), (1, 40)),
        ((69, 0), (1, 40)),
        ((0, 0), (1, 1)),
        ((69, 0), (1, 1)),
        ((0, 39), (1, 1)),
        ((69, 39), (1, 1)),
        ((33, 17), (1, 1)),
        ((0, 0), (70, 40)),
    ];
    for (index, &(origin, size)) in regions.iter().enumerate() {
        let texels = seeded(index as u32 + 1, (size.0 * size.1) as usize);
        device
            .write_texture_region(&sub, origin, size, &texels)
            .unwrap();
        put(&mut model, width, origin, size, &texels);
        twin.write_region(origin, size, &texels).unwrap();
        assert_eq!(
            device.read_texture_region(&sub, origin, size).unwrap(),
            texels,
            "region {index} {origin:?} {size:?}: read back what was written"
        );
        assert_eq!(
            twin.read_region(origin, size).unwrap(),
            texels,
            "region {index} {origin:?} {size:?}: the twin reads back what was written"
        );
        assert_eq!(
            device.read_texture(&texture).unwrap(),
            model,
            "region {index} {origin:?} {size:?}: no texel outside the region changed"
        );
        assert_eq!(
            twin.read(),
            model,
            "region {index}: the twin's other texels"
        );
    }
    // A read of regions that were never written separately, against the model, and the async read.
    for &(origin, size) in &regions {
        let want = rect(&model, width, origin, size);
        assert_eq!(
            device.read_texture_region(&sub, origin, size).unwrap(),
            want,
            "read {origin:?} {size:?}"
        );
        assert_eq!(
            drive(device.read_texture_region_async(&sub, origin, size)).unwrap(),
            want,
            "async read {origin:?} {size:?}"
        );
        assert_eq!(
            twin.read_region(origin, size).unwrap(),
            want,
            "twin read {origin:?} {size:?}"
        );
    }
}

/// B: row bytes below, at and across 256, and at 512 and past it.
#[test]
fn rows_at_and_across_the_256_byte_padding_read_back_exactly() {
    let device = device();
    // Row bytes 252, 256, 260, 512, 516.
    for width in [63u32, 64, 65, 128, 129] {
        let height = 5u32;
        let model = seeded(width, (width * height) as usize);
        let texture = texture_of(&device, width, height, &model);
        let sub = texture.sub(0, 0).unwrap();
        let twin = CpuDevice::new()
            .texture_2d::<R32Uint>(width, height, STORAGE)
            .unwrap();
        twin.write(&model).unwrap();
        let regions = [
            ((0, 0), (width, height)),
            ((1, 1), (width - 1, height - 1)),
            ((width - 1, 0), (1, height)),
            ((0, 2), (width, 1)),
            ((0, 0), (width - 1, height)),
        ];
        for (origin, size) in regions {
            assert_eq!(
                device.read_texture_region(&sub, origin, size).unwrap(),
                rect(&model, width, origin, size),
                "width {width} ({} bytes a row) region {origin:?} {size:?}",
                width * 4
            );
            assert_eq!(
                twin.read_region(origin, size).unwrap(),
                rect(&model, width, origin, size),
                "twin, width {width} region {origin:?} {size:?}"
            );
        }
        // A region write of the width in question lands where the model says.
        let mut written = model.clone();
        let texels = seeded(width + 9, (width * 2) as usize);
        device
            .write_texture_region(&sub, (0, 3), (width, 2), &texels)
            .unwrap();
        put(&mut written, width, (0, 3), (width, 2), &texels);
        twin.write_region((0, 3), (width, 2), &texels).unwrap();
        assert_eq!(
            device.read_texture(&texture).unwrap(),
            written,
            "width {width}: a write of two full rows"
        );
        assert_eq!(twin.read(), written, "width {width}: the twin's rows");
    }
}

/// C: a region of a mip level and of an array layer.
#[test]
fn a_region_of_a_mip_level_and_of_an_array_layer_leaves_every_other_cell_alone() {
    let handle = device_handle();
    let device: &HeadlessDevice = &handle;
    let (levels, layers) = (3u32, 2u32);
    let options = TextureOptions::new()
        .with_uses(STORAGE)
        .with_mip_levels(levels)
        .with_layers(layers);
    let texture = OwnedTexture2d::<R32Uint>::zeroed_on(&handle, 16, 16, options).unwrap();
    let cpu = CpuDevice::new();
    let twin = cpu
        .texture_2d_set::<R32Uint>(
            16,
            16,
            TextureOptions::new()
                .with_uses(STORAGE)
                .with_mip_levels(levels)
                .with_layers(layers),
        )
        .unwrap();
    // The model: one `Vec` per (level, layer), each over its own level size.
    let mut model: Vec<Vec<u32>> = Vec::new();
    for layer in 0..layers {
        for level in 0..levels {
            let side = 16u32 >> level;
            let cell = texture.sub(level, layer).unwrap();
            let texels = seeded(level * 10 + layer + 1, (side * side) as usize);
            device.write_subtexture(&cell, &texels).unwrap();
            twin.sub(level, layer).unwrap().write(&texels).unwrap();
            model.push(texels);
        }
    }
    // A region in each cell (level 2 is 4 by 4).
    for layer in 0..layers {
        for level in 0..levels {
            let side = 16u32 >> level;
            let cell = texture.sub(level, layer).unwrap();
            let (origin, size) = ((side - 3, side - 2), (3, 2));
            let texels = seeded(100 + level * 10 + layer, 6);
            device
                .write_texture_region(&cell, origin, size, &texels)
                .unwrap();
            put(
                &mut model[(layer * levels + level) as usize],
                side,
                origin,
                size,
                &texels,
            );
            let twin_cell = twin.sub(level, layer).unwrap();
            twin_cell.write_region(origin, size, &texels).unwrap();
            assert_eq!(
                twin_cell.read_region(origin, size).unwrap(),
                texels,
                "level {level} layer {layer}: the twin's region reads back"
            );
            assert_eq!(
                device.read_texture_region(&cell, origin, size).unwrap(),
                texels,
                "level {level} layer {layer}: the region reads back"
            );
            // Every cell, whole, against its model: only this cell's region changed.
            for other_layer in 0..layers {
                for other_level in 0..levels {
                    let other = texture.sub(other_level, other_layer).unwrap();
                    assert_eq!(
                        device.read_subtexture(&other).unwrap(),
                        model[(other_layer * levels + other_level) as usize],
                        "after the write to level {level} layer {layer}: cell {other_level}/{other_layer}"
                    );
                    assert_eq!(
                        twin.sub(other_level, other_layer).unwrap().read(),
                        model[(other_layer * levels + other_level) as usize],
                        "twin, after the write to level {level} layer {layer}: cell {other_level}/{other_layer}"
                    );
                }
            }
        }
    }
}

/// D: a kernel's `load` sees what a region write wrote.
#[test]
fn a_kernel_loads_what_a_region_write_wrote() {
    let device = device();
    let (width, height) = (24u32, 12u32);
    let mut model = vec![SENTINEL; (width * height) as usize];
    let texture = texture_of(&device, width, height, &model);
    let sub = texture.sub(0, 0).unwrap();
    let texels = seeded(5, 6 * 4);
    device
        .write_texture_region(&sub, (17, 7), (6, 4), &texels)
        .unwrap();
    put(&mut model, width, (17, 7), (6, 4), &texels);
    let out: GpuBuffer<u32> = device.create_typed_buffer(
        "out",
        &vec![0u32; (width * height) as usize],
        GpuBufferAccess::ReadWrite,
    );
    let bindings = [
        read_only(&texture),
        BufferBinding::read_write(&out).independent_length(),
    ];
    device
        .dispatch_batch(&[BufferDispatch::new_extent(
            &tio::copy_out::DESCRIPTOR,
            Extent::new(width, height, 1),
            &bindings,
        )])
        .unwrap();
    assert_eq!(device.read_typed_buffer(&out).unwrap(), model);
}

/// E: a read in the caller's encoder, before and after a kernel of the same encoder.
#[test]
fn a_read_in_the_callers_encoder_sees_that_frames_kernel_writes_and_makes_no_submission() {
    let device = device();
    let (width, height) = (40u32, 20u32);
    let sentinel = vec![SENTINEL; (width * height) as usize];
    let texture = texture_of(&device, width, height, &sentinel);
    let sub = texture.sub(0, 0).unwrap();
    let filled: Vec<u32> = (0..height)
        .flat_map(|y| (0..width).map(move |x| y * 1000 + x + 1))
        .collect();
    let (origin, size) = ((3u32, 2u32), (30u32, 15u32));
    let bindings = [read_write(&texture)];
    let mut recording = encoder(&device);
    let before = device.gust_submissions();
    let early = device
        .encode_read_texture(&mut recording, &sub, origin, size)
        .unwrap();
    let job = device
        .encode_batch(
            &mut recording,
            &[BufferDispatch::new_extent(
                &tio::fill::DESCRIPTOR,
                Extent::new(width, height, 1),
                &bindings,
            )],
        )
        .unwrap();
    let late = device
        .encode_read_texture(&mut recording, &sub, origin, size)
        .unwrap();
    let corner = device
        .encode_read_texture(&mut recording, &sub, (width - 1, height - 1), (1, 1))
        .unwrap();
    let index = device.wgpu_queue().submit([recording.finish()]);
    let (early, late, corner) = (
        early.submitted(&index),
        late.submitted(&index),
        corner.submitted(&index),
    );
    job.submitted(&index).wait().unwrap();
    assert_eq!(
        early.wait(&device).unwrap(),
        rect(&sentinel, width, origin, size),
        "a read recorded before the kernel sees the old texels"
    );
    assert_eq!(
        late.wait(&device).unwrap(),
        rect(&filled, width, origin, size),
        "a read recorded after the kernel sees its writes"
    );
    assert_eq!(
        corner.wait(&device).unwrap(),
        [(height - 1) * 1000 + width],
        "a one texel read of the last texel"
    );
    assert_eq!(
        device.gust_submissions(),
        before,
        "GUST made no submission for the frame"
    );
    // The same read through `finish`, the awaited form.
    let mut recording = encoder(&device);
    let pending = device
        .encode_read_texture(&mut recording, &sub, (0, 0), (width, height))
        .unwrap();
    let index = device.wgpu_queue().submit([recording.finish()]);
    assert_eq!(
        drive(pending.submitted(&index).finish(&device)).unwrap(),
        filled
    );
    assert_eq!(device.gust_submissions(), before, "still none");
}

/// F: staging goes back to the pool and is reused.
#[test]
fn the_staging_buffer_returns_to_the_pool_after_every_read_and_is_reused() {
    let device = device();
    let (width, height) = (33u32, 9u32);
    let model = seeded(3, (width * height) as usize);
    let texture = texture_of(&device, width, height, &model);
    let sub = texture.sub(0, 0).unwrap();
    let start = device.buffer_pool_stats();
    assert_eq!(start.outstanding, 0);

    let first = device.read_texture_region(&sub, (1, 1), (10, 5)).unwrap();
    assert_eq!(first, rect(&model, width, (1, 1), (10, 5)));
    let after = device.buffer_pool_stats();
    assert_eq!(after.outstanding, 0, "the staging lease is back");
    assert_eq!(after.returned, start.returned + 1);
    assert_eq!(after.misses, start.misses + 1, "the first read allocated");
    assert_eq!((after.retired, after.discarded_mapped), (0, 0));
    assert_eq!(after.free_buffers, 1);

    // The same size class again: a hit, and the buffer is back once more.
    let second = device.read_texture_region(&sub, (2, 2), (10, 5)).unwrap();
    assert_eq!(second, rect(&model, width, (2, 2), (10, 5)));
    let reused = device.buffer_pool_stats();
    assert_eq!(reused.hits, after.hits + 1, "the second read reused it");
    assert_eq!(reused.misses, after.misses);
    assert_eq!(reused.outstanding, 0);
    assert_eq!(reused.returned, after.returned + 1);

    // A whole read and the async read stage through the pool as well.
    assert_eq!(device.read_texture(&texture).unwrap(), model);
    let whole = device.buffer_pool_stats();
    assert_eq!(whole.outstanding, 0);
    assert_eq!(whole.returned, reused.returned + 1, "the whole read leased");
    assert_eq!(
        drive(device.read_texture_region_async(&sub, (0, 0), (width, height))).unwrap(),
        model
    );
    let asynchronous = device.buffer_pool_stats();
    assert_eq!(asynchronous.outstanding, 0);
    assert_eq!(asynchronous.returned, whole.returned + 1);
    assert_eq!(
        (asynchronous.retired, asynchronous.discarded_mapped),
        (0, 0)
    );
}

/// G: dropped pending reads.
#[test]
fn a_dropped_pending_read_retires_or_recycles_its_lease() {
    let device = device();
    let (width, height) = (16u32, 8u32);
    let model = seeded(4, (width * height) as usize);
    let texture = texture_of(&device, width, height, &model);
    let sub = texture.sub(0, 0).unwrap();
    let start = device.buffer_pool_stats();

    // Never submitted: the copy sits in an encoder, the lease is retired, not returned.
    let mut recording = encoder(&device);
    let pending = device
        .encode_read_texture(&mut recording, &sub, (0, 0), (4, 4))
        .unwrap();
    assert_eq!(device.buffer_pool_stats().outstanding, 1);
    drop(pending);
    let retired = device.buffer_pool_stats();
    assert_eq!(retired.outstanding, 0);
    assert_eq!(retired.retired, start.retired + 1);
    assert_eq!(retired.returned, start.returned, "nothing was returned");
    // The encoder is still submittable: the copy into the retired buffer runs.
    device.wgpu_queue().submit([recording.finish()]);

    // Submitted and mapped, dropped before it is read: the mapping's callback gives the buffer back.
    let mut recording = encoder(&device);
    let pending = device
        .encode_read_texture(&mut recording, &sub, (0, 0), (4, 4))
        .unwrap();
    let index = device.wgpu_queue().submit([recording.finish()]);
    let pending = pending.submitted(&index);
    drop(pending);
    device
        .wgpu_device()
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    let recycled = device.buffer_pool_stats();
    assert_eq!(recycled.outstanding, 0);
    assert_eq!(recycled.returned, retired.returned + 1, "recycled");
    assert_eq!(recycled.retired, retired.retired, "not retired");

    // Submitted, mapped (the callback has run) and then dropped unread: the drop gives the buffer back.
    let mut recording = encoder(&device);
    let pending = device
        .encode_read_texture(&mut recording, &sub, (0, 0), (4, 4))
        .unwrap();
    let index = device.wgpu_queue().submit([recording.finish()]);
    let pending = pending.submitted(&index);
    device
        .wgpu_device()
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    assert_eq!(
        device.buffer_pool_stats().returned,
        recycled.returned,
        "the mapped read still holds its buffer"
    );
    drop(pending);
    let dropped_late = device.buffer_pool_stats();
    assert_eq!(dropped_late.outstanding, 0);
    assert_eq!(dropped_late.returned, recycled.returned + 1, "recycled");
    assert_eq!(dropped_late.retired, recycled.retired, "not retired");
}

/// H: the refusals.
#[test]
fn a_region_outside_the_level_a_zero_side_a_wrong_count_and_a_missing_usage_are_refused() {
    let handle = device_handle();
    let device: &HeadlessDevice = &handle;
    let (width, height) = (8u32, 6u32);
    let model = seeded(8, (width * height) as usize);
    let texture = texture_of(device, width, height, &model);
    let sub = texture.sub(0, 0).unwrap();
    let submissions = device.gust_submissions();
    let pool = device.buffer_pool_stats();

    let outside: [((u32, u32), (u32, u32)); 6] = [
        ((7, 0), (2, 1)),
        ((0, 5), (1, 2)),
        ((8, 0), (1, 1)),
        ((0, 6), (1, 1)),
        ((0, 0), (9, 1)),
        ((u32::MAX, 0), (2, 1)),
    ];
    let zero: [((u32, u32), (u32, u32)); 3] =
        [((0, 0), (0, 1)), ((0, 0), (1, 0)), ((3, 3), (0, 0))];
    for (origin, size) in outside.into_iter().chain(zero) {
        let texels = vec![1u32; (size.0 as usize) * (size.1 as usize)];
        assert!(
            matches!(
                device.write_texture_region(&sub, origin, size, &texels),
                Err(Error::TextureSize { .. })
            ),
            "write {origin:?} {size:?}"
        );
        assert!(
            matches!(
                device.read_texture_region(&sub, origin, size),
                Err(Error::TextureSize { .. })
            ),
            "read {origin:?} {size:?}"
        );
        let mut recording = encoder(device);
        assert!(
            matches!(
                device.encode_read_texture(&mut recording, &sub, origin, size),
                Err(Error::TextureSize { .. })
            ),
            "encode {origin:?} {size:?}"
        );
        // The refused call recorded nothing: the encoder is still valid and empty.
        device.wgpu_queue().submit([recording.finish()]);
    }
    // A wrong count writes nothing.
    assert!(matches!(
        device.write_texture_region(&sub, (1, 1), (2, 2), &[1, 2, 3]),
        Err(Error::TextureSize { .. })
    ));
    assert!(matches!(
        device.write_texture_region(&sub, (1, 1), (2, 2), &[1, 2, 3, 4, 5]),
        Err(Error::TextureSize { .. })
    ));
    assert_eq!(
        device.read_texture(&texture).unwrap(),
        model,
        "nothing was written"
    );
    // The level's own size bounds a region of a smaller level.
    let chain = OwnedTexture2d::<R32Uint>::zeroed_on(
        &handle,
        8,
        8,
        TextureOptions::new().with_uses(STORAGE).with_mip_levels(2),
    )
    .unwrap();
    let level_one = chain.level(1).unwrap();
    assert!(matches!(
        device.read_texture_region(&level_one, (3, 3), (2, 1)),
        Err(Error::TextureSize { .. })
    ));
    assert_eq!(
        device
            .read_texture_region(&level_one, (3, 3), (1, 1))
            .unwrap(),
        [0]
    );

    // A refusal records nothing and leases nothing; the reads above that ran are the only ones counted.
    let after = device.buffer_pool_stats();
    assert_eq!(after.outstanding, 0);
    assert_eq!(after.retired, pool.retired);
    assert_eq!(
        device.gust_submissions(),
        // One counted submission for each read of the model, `level_one`'s `[0]` read and none for a refusal.
        submissions + 2,
        "only the two reads that ran submitted"
    );
}

/// H: usage and device refusals, with textures the caller created.
#[test]
fn a_texture_without_copy_src_or_copy_dst_and_a_texture_of_another_device_are_refused() {
    let device = device();
    let caller = |usage: wgpu::TextureUsages| {
        device
            .adopt_texture_2d::<R32Float>(device.wgpu_device().create_texture(
                &wgpu::TextureDescriptor {
                    label: Some("caller texture"),
                    size: wgpu::Extent3d {
                        width: 4,
                        height: 4,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::R32Float,
                    usage,
                    view_formats: &[],
                },
            ))
            .unwrap()
    };
    let no_src = caller(wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
    let no_dst = caller(wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC);
    let submissions = device.gust_submissions();

    let sub = no_src.sub(0, 0).unwrap();
    assert!(matches!(
        device.read_texture_region(&sub, (0, 0), (1, 1)),
        Err(Error::TextureCopyUsage {
            operation: "read_texture_region",
            missing: "COPY_SRC"
        })
    ));
    let mut recording = encoder(&device);
    assert!(matches!(
        device.encode_read_texture(&mut recording, &sub, (0, 0), (1, 1)),
        Err(Error::TextureCopyUsage {
            operation: "encode_read_texture",
            missing: "COPY_SRC"
        })
    ));
    // It can still be written (it has COPY_DST).
    device
        .write_texture_region(&sub, (1, 1), (1, 1), &[2.5])
        .unwrap();

    let sub = no_dst.sub(0, 0).unwrap();
    assert!(matches!(
        device.write_texture_region(&sub, (0, 0), (1, 1), &[1.0]),
        Err(Error::TextureCopyUsage {
            operation: "write_texture_region",
            missing: "COPY_DST"
        })
    ));
    // And it can be read (it has COPY_SRC), as zeros: nothing wrote it.
    assert_eq!(
        device.read_texture_region(&sub, (0, 0), (2, 1)).unwrap(),
        [0.0, 0.0]
    );
    assert_eq!(
        device.gust_submissions(),
        submissions + 1,
        "only the one read that ran submitted"
    );

    // A texture of another device.
    let other = common::device();
    let texture: GpuTexture2d<R32Uint> = other.create_texture_2d(4, 4, STORAGE).unwrap();
    let foreign = texture.sub(0, 0).unwrap();
    assert!(matches!(
        device.write_texture_region(&foreign, (0, 0), (1, 1), &[1]),
        Err(Error::ForeignPersistentBuffer)
    ));
    assert!(matches!(
        device.read_texture_region(&foreign, (0, 0), (1, 1)),
        Err(Error::ForeignPersistentBuffer)
    ));
    let mut recording = encoder(&device);
    assert!(matches!(
        device.encode_read_texture(&mut recording, &foreign, (0, 0), (1, 1)),
        Err(Error::ForeignPersistentBuffer)
    ));
    // A pending read of one device is refused by another.
    let own: GpuTexture2d<R32Uint> = device.create_texture_2d(4, 4, STORAGE).unwrap();
    let own_sub = own.sub(0, 0).unwrap();
    let mut recording = encoder(&device);
    let pending = device
        .encode_read_texture(&mut recording, &own_sub, (0, 0), (1, 1))
        .unwrap();
    let index = device.wgpu_queue().submit([recording.finish()]);
    let pending = pending.submitted(&index);
    assert!(matches!(
        pending.wait(&other),
        Err(Error::ForeignPersistentBuffer)
    ));
}

/// I: a 16-bit float format, 8 stored bytes a texel.
#[test]
fn an_rgba16float_texture_reads_and_writes_regions_across_the_row_padding() {
    let device = device();
    // Row bytes 256 (32 texels) and 264 (33).
    for width in [32u32, 33] {
        let height = 4u32;
        let texel = |i: u32| Vec4::new(i as f32, (i + 1) as f32, 0.5, -2.0);
        let model: Vec<Vec4> = (0..width * height).map(texel).collect();
        let texture: GpuTexture2d<Rgba16Float> = device
            .create_texture_2d(width, height, TextureUse::SAMPLED)
            .unwrap();
        device.write_texture(&texture, &model).unwrap();
        let sub = texture.sub(0, 0).unwrap();
        let want: Vec<Vec4> = (1..3)
            .flat_map(|y| (width - 3..width).map(move |x| y * width + x))
            .map(texel)
            .collect();
        assert_eq!(
            arrays(
                &device
                    .read_texture_region(&sub, (width - 3, 1), (3, 2))
                    .unwrap()
            ),
            arrays(&want),
            "width {width}"
        );
        let patch = vec![Vec4::new(9.0, 8.0, 7.0, 6.0); 2];
        device
            .write_texture_region(&sub, (1, 3), (2, 1), &patch)
            .unwrap();
        let read = device.read_texture(&texture).unwrap();
        let mut expected = model.clone();
        expected[(3 * width + 1) as usize] = patch[0];
        expected[(3 * width + 2) as usize] = patch[1];
        assert_eq!(arrays(&read), arrays(&expected), "width {width}: the patch");
    }
}

/// The channels of each texel, which compare exactly (every value here is exact in `f16`).
fn arrays(texels: &[Vec4]) -> Vec<[f32; 4]> {
    texels.iter().map(|t| [t.x, t.y, t.z, t.w]).collect()
}

/// J: a 32-bit float four channel format, 16 stored bytes a texel.
#[test]
fn an_rgba32float_texture_reads_and_writes_regions_across_the_row_padding() {
    let device = device();
    // Row bytes 256 (16 texels) and 272 (17).
    for width in [16u32, 17] {
        let height = 4u32;
        let texel = |i: u32| Vec4::new(i as f32, (i + 1) as f32 * 0.25, -0.5, 1.0e-3);
        let model: Vec<Vec4> = (0..width * height).map(texel).collect();
        let texture: GpuTexture2d<Rgba32Float> = device
            .create_texture_2d(width, height, TextureUse::SAMPLED)
            .unwrap();
        device.write_texture(&texture, &model).unwrap();
        let sub = texture.sub(0, 0).unwrap();
        // One region at the right edge, from the second row down.
        let want: Vec<Vec4> = (1..4)
            .flat_map(|y| (width - 2..width).map(move |x| y * width + x))
            .map(texel)
            .collect();
        assert_eq!(
            arrays(
                &device
                    .read_texture_region(&sub, (width - 2, 1), (2, 3))
                    .unwrap()
            ),
            arrays(&want),
            "width {width}: the right edge"
        );
        // The whole texture as one region.
        assert_eq!(
            arrays(
                &device
                    .read_texture_region(&sub, (0, 0), (width, height))
                    .unwrap()
            ),
            arrays(&model),
            "width {width}: the whole texture"
        );
        // One region write, checked against the model.
        let patch = [
            Vec4::new(9.0, 8.0, 7.0, 6.0),
            Vec4::new(-1.0, -2.0, -3.0, -4.0),
        ];
        device
            .write_texture_region(&sub, (width - 1, 2), (1, 2), &patch)
            .unwrap();
        let mut expected = model.clone();
        expected[(2 * width + width - 1) as usize] = patch[0];
        expected[(3 * width + width - 1) as usize] = patch[1];
        assert_eq!(
            arrays(&device.read_texture(&texture).unwrap()),
            arrays(&expected),
            "width {width}: the patch"
        );
    }
}

/// K: a read above the 64 MiB pooling ceiling uses an exact fresh buffer that the pool never counts.
#[test]
fn a_read_above_the_64_mib_class_changes_no_pool_statistic() {
    let device = device();
    // 4097 rows of 16384 bytes: 67125248 staging bytes, whose class (128 MiB) is above the 64 MiB ceiling.
    let (width, height) = (4096u32, 4097u32);
    let texture: GpuTexture2d<R32Float> = device
        .create_texture_2d(width, height, TextureUse::SAMPLED)
        .unwrap();
    let sub = texture.sub(0, 0).unwrap();
    device
        .write_texture_region(&sub, (width - 2, height - 1), (2, 1), &[1.5, 2.5])
        .unwrap();
    let before = device.buffer_pool_stats();
    let check = |texels: Vec<f32>, what: &str| {
        assert_eq!(texels.len(), (width * height) as usize, "{what}");
        assert_eq!(texels[0], 0.0, "{what}");
        assert_eq!(texels[texels.len() - 2..], [1.5, 2.5], "{what}");
        assert_eq!(texels[texels.len() - 3], 0.0, "{what}");
    };
    check(device.read_texture(&texture).unwrap(), "read_texture");
    check(
        device
            .read_texture_region(&sub, (0, 0), (width, height))
            .unwrap(),
        "read_texture_region",
    );
    check(
        drive(device.read_texture_async(&texture)).unwrap(),
        "read_texture_async",
    );
    let mut recording = encoder(&device);
    let encoded = device
        .encode_read_texture(&mut recording, &sub, (0, 0), (width, height))
        .unwrap();
    let index = device.wgpu_queue().submit([recording.finish()]);
    check(
        encoded.submitted(&index).wait(&device).unwrap(),
        "encode_read_texture",
    );
    assert_eq!(
        device.buffer_pool_stats(),
        before,
        "an unpooled staging buffer changes no counter"
    );
    // An encoded read dropped unsubmitted does not retire a buffer the pool never held.
    let mut recording = encoder(&device);
    drop(
        device
            .encode_read_texture(&mut recording, &sub, (0, 0), (width, height))
            .unwrap(),
    );
    device.wgpu_queue().submit([recording.finish()]);
    assert_eq!(device.buffer_pool_stats(), before);
}

/// L: an encoded read holds a pooled texture's lease, so its allocation cannot go to a new owner before the read ends.
#[test]
fn an_encoded_read_keeps_a_dropped_pooled_texture_from_a_new_owner() {
    let handle = device_handle();
    let device: &HeadlessDevice = &handle;
    let (width, height) = (8u32, 8u32);
    let old = seeded(11, (width * height) as usize);
    let new = seeded(12, (width * height) as usize);
    let owner =
        OwnedTexture2d::<R32Uint>::from_texels_on(&handle, width, height, STORAGE, &old).unwrap();
    let pool = device.texture_pool();
    let start = pool.stats();
    let mut recording = encoder(device);
    let encoded = device
        .encode_read_texture(
            &mut recording,
            &owner.sub(0, 0).unwrap(),
            (0, 0),
            (width, height),
        )
        .unwrap();
    drop(owner);
    let dropped = pool.stats();
    assert_eq!(
        dropped.returned, start.returned,
        "the read still holds the lease: nothing went back to the pool"
    );
    assert_eq!(dropped.outstanding, start.outstanding);
    // A new owner of the same key must get a new allocation, not the one the read copies from.
    let second =
        OwnedTexture2d::<R32Uint>::from_texels_on(&handle, width, height, STORAGE, &new).unwrap();
    assert_eq!(
        pool.stats().hits,
        dropped.hits,
        "the second owner did not reuse the held allocation"
    );
    let index = device.wgpu_queue().submit([recording.finish()]);
    assert_eq!(
        encoded.submitted(&index).wait(device).unwrap(),
        old,
        "the read returns the first owner's texels"
    );
    assert_eq!(second.read().unwrap(), new);
    let finished = pool.stats();
    assert_eq!(
        finished.returned,
        start.returned + 1,
        "the allocation went back when the read finished"
    );
    assert_eq!(finished.outstanding, start.outstanding);
}
