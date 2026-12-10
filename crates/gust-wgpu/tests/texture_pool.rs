//! The texture pool and the owned handle (slice m15.texpool, M15 item 2, rows R1 and R2; Gpu tier, RTX 5090).
//!
//! This file runs in the plain Gpu suite (`cargo test -p gust-compute-wgpu`): it needs no compile-time switch, so it
//! has no `test = false` entry, and every test opens its own device, so no pool is shared between tests. Its tests
//! count in the Gpu suite pin.
//!
//! The kernels are `#[gpu_module]` kernels over `Rgba16Float` textures (the format of the plan's workload) and one
//! `R32Float` texture for the raw render pass. Every expectation is a constant or a host loop, never a shader shadow
//! body. What is pinned:
//!
//! - An uncleared hand-out of a recycled key is the same allocation (the counters and the wgpu texture identity say
//!   so) and holds the previous owner's data; a zeroed hand-out is a fresh creation (it is never taken from the idle
//!   list) and reads as zeros through a kernel `load` after a previous owner wrote non-zeros to a texture of the same
//!   key.
//! - A mismatch in each key field never reuses an idle texture (width, height, format, usage here; mip levels and
//!   layers in the unit test of `pool/texture.rs`, since no public call makes a pooled texture with either yet).
//! - The counters; the idle cap and least-recently-returned eviction; `set_max_bytes`, `clear`.
//! - A texture returned while a submitted, unfinished batch still reads it is safe (the claim is stated at the test).
//! - A prepared batch keeps its pooled texture out of the idle list until the batch is dropped; so does an encoded
//!   job, and then the job of its submission, until that job is dropped.
//! - A zeroed hand-out is discarded when it drops and never fills the idle list.
//! - The resize call drops the idle bytes of one size to zero and leaves handed-out textures alone.
//! - No hand-out and no return makes a submission of GUST's own.
//! - A raw render pass samples an `OwnedTexture2d` that a kernel wrote in the same encoder, and the texture is not
//!   handed out while the handle lives.
//! - Refusals come before the pool is touched; the pool is consistent under four threads.

#![cfg_attr(not(target_arch = "wasm32"), allow(clippy::disallowed_methods))]

mod common;

use common::device_handle;

use gust::{
    Access, Extent, Independent, LengthRule, Resource, TextureUse,
    math::Vec4,
    pod_slice_as_bytes,
    texture::{R16Float, R32Float, Rgba16Float, Rgba32Float},
};
use gust_wgpu::{
    BufferBinding, BufferDispatch, DeviceHandle, Error, GpuBuffer, GpuBufferAccess, OwnedTexture2d,
    TextureOptions, wgpu,
};

#[gust::gpu_module]
mod tp {
    /// Every texel of `out` becomes `(1, 2, 3, 4)`: exact in `f16`.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn fill(id: SV_DispatchThreadID, mut out: WriteTexture2D<Rgba16Float>) {
        if id.x < out.width() && id.y < out.height() {
            out.store(id.x, id.y, Vec4::new(1.0, 2.0, 3.0, 4.0));
        }
    }

    /// Every texel of `out` becomes `(5, 6, 7, 8)`: the next owner's data.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn fill_b(id: SV_DispatchThreadID, mut out: WriteTexture2D<Rgba16Float>) {
        if id.x < out.width() && id.y < out.height() {
            out.store(id.x, id.y, Vec4::new(5.0, 6.0, 7.0, 8.0));
        }
    }

    /// Every texel of `src` into `out`, row-major.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn gather(
        id: SV_DispatchThreadID,
        src: Texture2D<Vec4>,
        mut out: RWStructuredBuffer<Vec4>,
    ) {
        if id.x < src.width() && id.y < src.height() {
            out[id.y * src.width() + id.x] = src.load(id.x, id.y);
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

    /// An element-indexed buffer, a texture that has nothing to do with the element count, and a one-word control
    /// buffer. Invocation `i` doubles the texel `(i % width, i / width)` and adds one, in place, stores `i` in
    /// `agents[i]`, and invocation 0 stores the element count in `control[0]`.
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn bump_texel(
        id: SV_DispatchThreadID,
        mut field: StorageTexture2D<R32Float>,
        mut agents: RWStructuredBuffer<u32>,
        mut control: RWStructuredBuffer<u32>,
    ) {
        let i = id.x;
        if i < agents.len() {
            let x = i % field.width();
            let y = i / field.width();
            let old = field.load(x, y);
            field.store(x, y, old * 2.0f32 + 1.0f32);
            agents[i] = i;
            if i == 0u32 {
                control[0] = agents.len();
            }
        }
    }
}

/// The three roles of a transient target of the plan's workload.
fn all() -> TextureUse {
    TextureUse::SAMPLED | TextureUse::STORAGE | TextureUse::TARGET
}

const ZERO: Vec4 = Vec4::new(0.0, 0.0, 0.0, 0.0);
const FILLED: Vec4 = Vec4::new(1.0, 2.0, 3.0, 4.0);
const FILLED_B: Vec4 = Vec4::new(5.0, 6.0, 7.0, 8.0);
/// What the output buffer holds before a gather: a texel the gather did not write stays visible.
const SENTINEL: Vec4 = Vec4::new(9.0, 9.0, 9.0, 9.0);

type Texture = OwnedTexture2d<Rgba16Float>;

fn encoder(device: &DeviceHandle) -> wgpu::CommandEncoder {
    device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default())
}

fn submit(device: &DeviceHandle, encoder: wgpu::CommandEncoder) {
    device.wgpu_queue().submit([encoder.finish()]);
}

fn wait_idle(device: &DeviceHandle) {
    device
        .wgpu_device()
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
}

fn uncleared(device: &DeviceHandle, width: u32, height: u32) -> Texture {
    Texture::uncleared_on(device, width, height, all()).unwrap()
}

fn record_fill(
    device: &DeviceHandle,
    encoder: &mut wgpu::CommandEncoder,
    kernel: &'static gust::KernelDescriptor,
    texture: &Texture,
) {
    let bindings = [texture.bind(Access::ReadWrite, LengthRule::Independent)];
    let dispatch = BufferDispatch::new_extent(
        kernel,
        Extent::new(texture.width(), texture.height(), 1),
        &bindings,
    );
    let _job = device.encode_batch(encoder, &[dispatch]).expect("fill");
}

fn record_gather(
    device: &DeviceHandle,
    encoder: &mut wgpu::CommandEncoder,
    texture: &Texture,
    out: &GpuBuffer<Vec4>,
) {
    let bindings = [
        texture.bind(Access::ReadOnly, LengthRule::Independent),
        BufferBinding::read_write(out),
    ];
    let dispatch = BufferDispatch::new_extent(
        &tp::gather::DESCRIPTOR,
        Extent::new(texture.width(), texture.height(), 1),
        &bindings,
    );
    let _job = device.encode_batch(encoder, &[dispatch]).expect("gather");
}

fn sentinel_buffer(device: &DeviceHandle, texels: usize) -> GpuBuffer<Vec4> {
    device.create_typed_buffer("out", &vec![SENTINEL; texels], GpuBufferAccess::ReadWrite)
}

fn same(values: &[Vec4], expected: Vec4) -> bool {
    values
        .iter()
        .all(|value| pod_slice_as_bytes(&[*value]) == pod_slice_as_bytes(&[expected]))
}

/// A kernel gather of `texture` into a fresh buffer, submitted and read back.
fn gathered(device: &DeviceHandle, texture: &Texture) -> Vec<Vec4> {
    let out = sentinel_buffer(device, (texture.width() * texture.height()) as usize);
    let mut recording = encoder(device);
    record_gather(device, &mut recording, texture, &out);
    submit(device, recording);
    device.read_typed_buffer(&out).unwrap()
}

/// One owner takes a texture, a kernel fills it with `FILLED`, the host checks the fill, and the texture goes back to
/// the pool (so the later zeros of a zeroed hand-out cannot be an owner that never wrote). Returns the wgpu texture
/// of the allocation, for identity checks.
fn owner_writes_and_returns(device: &DeviceHandle, width: u32, height: u32) -> wgpu::Texture {
    let texture = uncleared(device, width, height);
    let raw = texture.as_wgpu_texture().clone();
    let mut recording = encoder(device);
    record_fill(device, &mut recording, &tp::fill::DESCRIPTOR, &texture);
    submit(device, recording);
    assert!(
        same(&texture.read().unwrap(), FILLED),
        "the first owner's fill"
    );
    drop(texture);
    raw
}

/// The auto traits of the public types that gained a private field (compile-only: no test, no pin change).
#[cfg(not(target_arch = "wasm32"))]
const _: fn() = || {
    fn auto<T: Send + Sync + Unpin>() {}
    auto::<gust_wgpu::GpuTexture2d<R32Float>>();
    auto::<OwnedTexture2d<R32Float>>();
    auto::<gust_wgpu::PreparedBatch>();
    auto::<gust_wgpu::PairedBatch>();
    auto::<gust_wgpu::TexturePool>();
};

// ---- recycled uncleared, fresh zeroed ----

const W: u32 = 70;
const H: u32 = 50;

/// Compares, for one key: (1) an uncleared hand-out after a return is the same wgpu allocation (identity and the hit
/// counter) and a kernel `load` reads the previous owner's `FILLED` from it, so the data is really there; (2) a zeroed
/// hand-out of the same key is a different allocation, is never counted as a hit or a miss, leaves the idle texture
/// where it was, and a kernel `load` reads zeros from it.
#[test]
fn a_recycled_uncleared_handout_is_the_same_allocation_and_a_zeroed_one_is_fresh_and_reads_zeros() {
    let device = device_handle();
    let pool = device.texture_pool();
    let first = owner_writes_and_returns(&device, W, H);
    let stats = pool.stats();
    assert_eq!((stats.hits, stats.misses, stats.free_textures), (0, 1, 1));

    // Uncleared: the same allocation, holding the previous owner's data.
    let recycled = uncleared(&device, W, H);
    let stats = pool.stats();
    assert_eq!((stats.hits, stats.misses, stats.free_textures), (1, 1, 0));
    assert!(
        recycled.as_wgpu_texture() == &first,
        "the recycled hand-out is the first owner's allocation"
    );
    assert!(
        same(&gathered(&device, &recycled), FILLED),
        "a recycled uncleared texture holds the previous owner's data (the control)"
    );
    drop(recycled);
    assert_eq!(pool.stats().free_textures, 1);

    // Zeroed: a fresh creation. The idle texture of the same key stays idle and untouched.
    let zeroed = Texture::zeroed_on(&device, W, H, all()).unwrap();
    let stats = pool.stats();
    assert_eq!(
        (stats.hits, stats.misses, stats.zeroed, stats.free_textures),
        (1, 1, 1, 1),
        "a zeroed hand-out is neither a hit nor a miss and does not touch the idle list"
    );
    assert!(
        zeroed.as_wgpu_texture() != &first,
        "a zeroed hand-out is a fresh allocation, not the idle one"
    );
    assert!(
        same(&gathered(&device, &zeroed), ZERO),
        "a zeroed texture reads zeros through a kernel load though the idle texture of its key holds data"
    );
    // A zeroed texture is never recycled: it is discarded when it drops, and the idle list stays as it was.
    drop(zeroed);
    let stats = pool.stats();
    assert_eq!(
        (stats.free_textures, stats.discarded, stats.returned),
        (1, 1, 2),
        "the zeroed texture was discarded, not kept (returned counts the two uncleared returns only)"
    );
}

/// Compares the idle list after zeroed hand-outs drop: a loop of zeroed takes, each dropped, leaves `free_textures` and
/// `free_bytes` at 0 and counts every drop in `discarded`, with `returned` unchanged, so zeroed-only use cannot fill
/// the idle list up to the cap. A zeroed take and drop also leaves an idle uncleared texture of the same key where it
/// was, and the first zeroed texture of the loop reads zeros.
#[test]
fn zeroed_hand_outs_are_discarded_and_never_fill_the_idle_list() {
    const TAKES: u64 = 24;
    let device = device_handle();
    let pool = device.texture_pool();
    for take in 0..TAKES {
        let zeroed = Texture::zeroed_on(&device, 32, 16, all()).unwrap();
        if take == 0 {
            assert!(same(&gathered(&device, &zeroed), ZERO), "zeros");
        }
        drop(zeroed);
    }
    let stats = pool.stats();
    assert_eq!(
        (stats.zeroed, stats.discarded, stats.returned),
        (TAKES, TAKES, 0)
    );
    assert_eq!(
        (stats.free_textures, stats.free_bytes, stats.outstanding),
        (0, 0, 0),
        "nothing idle after only zeroed use"
    );
    assert_eq!((stats.hits, stats.misses, stats.evicted), (0, 0, 0));

    // An idle uncleared texture of the same key survives a zeroed take and drop.
    drop(uncleared(&device, 32, 16));
    assert_eq!(pool.stats().free_textures, 1);
    drop(Texture::zeroed_on(&device, 32, 16, all()).unwrap());
    let stats = pool.stats();
    assert_eq!(
        (stats.free_textures, stats.discarded, stats.returned),
        (1, TAKES + 1, 1)
    );
}

#[test]
fn from_texels_writes_every_texel_and_a_wrong_length_is_refused_before_the_pool() {
    let device = device_handle();
    let texels: Vec<f32> = (0..6).map(|i| i as f32 * 1.5).collect();
    let texture =
        OwnedTexture2d::<R32Float>::from_texels_on(&device, 3, 2, TextureUse::SAMPLED, &texels)
            .unwrap();
    assert_eq!((texture.width(), texture.height()), (3, 2));
    assert_eq!(texture.uses(), TextureUse::SAMPLED);
    assert_eq!(texture.format(), gust::texture::Format::R32Float);
    assert_eq!(texture.device_id(), device.id());
    assert_eq!(texture.read().unwrap(), texels);
    texture.write(&[9.0; 6]).unwrap();
    assert_eq!(texture.read().unwrap(), [9.0; 6]);
    assert!(matches!(
        texture.write(&[1.0; 5]),
        Err(Error::TextureSize { .. })
    ));

    // A recycled allocation is overwritten whole: every texel is the host's.
    drop(texture);
    let again =
        OwnedTexture2d::<R32Float>::from_texels_on(&device, 3, 2, TextureUse::SAMPLED, &[7.0; 6])
            .unwrap();
    assert_eq!(device.texture_pool().stats().hits, 1);
    assert_eq!(again.read().unwrap(), [7.0; 6]);

    let before = device.texture_pool().stats();
    let refused =
        OwnedTexture2d::<R32Float>::from_texels_on(&device, 3, 2, TextureUse::SAMPLED, &[1.0; 5]);
    assert!(matches!(refused, Err(Error::TextureSize { .. })));
    assert_eq!(
        device.texture_pool().stats(),
        before,
        "the pool was not touched"
    );
}

// ---- keys ----

#[test]
fn a_mismatch_in_each_key_field_never_reuses_an_idle_texture() {
    let device = device_handle();
    drop(Texture::uncleared_on(&device, 64, 32, all()).unwrap());
    assert_eq!(device.texture_pool().stats().free_textures, 1);

    // Every request below differs from the idle texture in exactly one field. Hold the results so that none returns
    // (and none could serve a later request by being idle under its own key).
    let width = uncleared(&device, 65, 32);
    let height = uncleared(&device, 64, 33);
    let format = OwnedTexture2d::<Rgba32Float>::uncleared_on(&device, 64, 32, all()).unwrap();
    let usage = Texture::uncleared_on(
        &device,
        64,
        32,
        TextureOptions::new().with_uses(TextureUse::SAMPLED | TextureUse::STORAGE),
    )
    .unwrap();
    let stats = device.texture_pool().stats();
    assert_eq!(
        (stats.hits, stats.misses),
        (0, 5),
        "the four mismatches and the first take"
    );
    assert_eq!(stats.free_textures, 1, "the idle texture is still there");

    let exact = uncleared(&device, 64, 32);
    let stats = device.texture_pool().stats();
    assert_eq!((stats.hits, stats.free_textures), (1, 0));
    drop((width, height, format, usage, exact));
}

// ---- the cap, eviction, set_max_bytes, clear ----

#[test]
fn the_idle_cap_evicts_the_least_recently_returned_texture_first() {
    // Three keys of 16 384 bytes each; the cap holds two.
    let device = device_handle();
    let pool = device.texture_pool();
    pool.set_max_bytes(2 * 16_384 + 100);
    let take = |w: u32, h: u32| {
        OwnedTexture2d::<R32Float>::uncleared_on(&device, w, h, TextureUse::SAMPLED).unwrap()
    };
    let (a, b, c) = (take(64, 64), take(32, 128), take(128, 32));
    assert_eq!(pool.stats().outstanding, 3);
    assert_eq!(pool.stats().outstanding_bytes, 3 * 16_384);
    drop(a);
    drop(b);
    let stats = pool.stats();
    assert_eq!(
        (stats.returned, stats.evicted, stats.free_textures),
        (2, 0, 2)
    );
    drop(c);
    let stats = pool.stats();
    assert_eq!((stats.returned, stats.evicted), (3, 1), "A went");
    assert_eq!((stats.free_textures, stats.free_bytes), (2, 2 * 16_384));
    assert_eq!(stats.outstanding, 0);

    let misses = stats.misses;
    let _a = take(64, 64);
    assert_eq!(pool.stats().misses, misses + 1, "A was evicted");
    let _b = take(32, 128);
    let _c = take(128, 32);
    let stats = pool.stats();
    assert_eq!(
        (stats.hits, stats.misses),
        (2, misses + 1),
        "B and C were kept"
    );
}

#[test]
fn set_max_bytes_evicts_down_to_the_cap_and_a_texture_over_the_cap_is_not_kept() {
    let device = device_handle();
    let pool = device.texture_pool();
    let take = |w: u32, h: u32| {
        OwnedTexture2d::<R32Float>::uncleared_on(&device, w, h, TextureUse::SAMPLED).unwrap()
    };
    drop((take(64, 64), take(32, 128), take(128, 32)));
    assert_eq!(pool.stats().free_textures, 3);
    pool.set_max_bytes(16_384);
    let stats = pool.stats();
    assert_eq!(
        (stats.evicted, stats.free_textures, stats.free_bytes),
        (2, 1, 16_384)
    );
    assert_eq!(stats.max_bytes, 16_384);

    pool.set_max_bytes(1000);
    assert_eq!(pool.stats().free_textures, 0);
    drop(take(64, 64));
    let stats = pool.stats();
    assert_eq!(
        (stats.free_textures, stats.evicted),
        (0, 4),
        "returned larger than the cap"
    );
}

#[test]
fn clear_drops_the_idle_textures_and_leaves_the_handed_out_ones() {
    let device = device_handle();
    let pool = device.texture_pool();
    let take = |w: u32, h: u32| {
        OwnedTexture2d::<R32Float>::uncleared_on(&device, w, h, TextureUse::SAMPLED).unwrap()
    };
    let resident = take(64, 64);
    drop((take(32, 128), take(128, 32)));
    assert_eq!(pool.stats().free_textures, 2);
    pool.clear();
    let stats = pool.stats();
    assert_eq!(
        (stats.free_textures, stats.free_bytes, stats.outstanding),
        (0, 0, 1)
    );
    resident.write(&vec![1.0; 64 * 64]).unwrap();
    assert_eq!(resident.read().unwrap(), vec![1.0; 64 * 64]);
    drop(resident);
    let stats = pool.stats();
    assert_eq!(
        (stats.free_textures, stats.outstanding),
        (1, 0),
        "it returns to the emptied pool"
    );
}

// ---- a texture still bound by a submitted, unfinished batch ----

/// The claim has two parts, each with its own reason. Part one: a texture whose owner drops it while a submitted,
/// unfinished batch still reads it is safe to return to the pool, and the next owner of the same allocation does not
/// disturb that batch. It holds because a queue runs submissions in submission order, so the next owner's kernel write,
/// submitted after the old gather, runs after it, and the first owner's unfinished fill is ordered before the next
/// owner's fill. So the old batch's gather sees the first owner's `FILLED`, never the second owner's `FILLED_B`, and
/// the second owner's gather sees `FILLED_B`. Part two: when the pool itself drops a texture that a submitted,
/// unfinished gather still reads (`clear` while the handle is already returned), wgpu keeps the resource alive for
/// that submission, so the gather still reads `FILLED`. The test cannot make the old batch run long, so it does not
/// claim a race was observed; it claims the result the ordering and the keep-alive guarantee.
#[test]
fn a_texture_returned_while_a_submitted_batch_still_reads_it_is_safe_and_the_next_owner_is_ordered_after()
 {
    let device = device_handle();
    let (w, h) = (512, 512);
    let texels = (w * h) as usize;
    let first = uncleared(&device, w, h);
    let first_raw = first.as_wgpu_texture().clone();
    let mut recording = encoder(&device);
    record_fill(&device, &mut recording, &tp::fill::DESCRIPTOR, &first);
    submit(&device, recording);

    // The older batch: gathers the first owner's data into `old`, submitted and not waited for.
    let old = sentinel_buffer(&device, texels);
    let mut recording = encoder(&device);
    record_gather(&device, &mut recording, &first, &old);
    submit(&device, recording);
    // The first owner goes back at once, while that batch can still be running.
    drop(first);
    assert_eq!(device.texture_pool().stats().free_textures, 1);

    // The next owner: the same allocation, written by its own kernel after the old batch, then a gather of its own.
    let second = uncleared(&device, w, h);
    assert!(
        second.as_wgpu_texture() == &first_raw,
        "the allocation was reused"
    );
    assert_eq!(device.texture_pool().stats().hits, 1);
    let new = sentinel_buffer(&device, texels);
    let mut recording = encoder(&device);
    record_fill(&device, &mut recording, &tp::fill_b::DESCRIPTOR, &second);
    record_gather(&device, &mut recording, &second, &new);
    submit(&device, recording);

    wait_idle(&device);
    assert!(
        same(&device.read_typed_buffer(&old).unwrap(), FILLED),
        "the older batch saw the data it was submitted with, not the next owner's later write"
    );
    assert!(
        same(&device.read_typed_buffer(&new).unwrap(), FILLED_B),
        "the next owner saw its own write"
    );

    // Part two: the pool drops the texture (`clear`) while a submitted gather of it may still be running.
    drop(second);
    let third = uncleared(&device, w, h);
    let mut recording = encoder(&device);
    record_fill(&device, &mut recording, &tp::fill::DESCRIPTOR, &third);
    submit(&device, recording);
    let kept = sentinel_buffer(&device, texels);
    let mut recording = encoder(&device);
    record_gather(&device, &mut recording, &third, &kept);
    submit(&device, recording);
    drop(third);
    assert_eq!(device.texture_pool().stats().free_textures, 1);
    device.texture_pool().clear();
    assert_eq!(device.texture_pool().stats().free_textures, 0);
    wait_idle(&device);
    assert!(
        same(&device.read_typed_buffer(&kept).unwrap(), FILLED),
        "a texture the pool dropped stayed alive for the submitted gather that read it"
    );
}

// ---- a prepared batch holds the lease ----

/// A prepared batch that binds a pooled texture keeps it out of the idle list after the owner dropped its handle: the
/// next uncleared hand-out of the same key is a different allocation (a miss), the batch still runs against its own
/// texture (the gather in the batch reads what the batch's fill wrote), and only dropping the batch returns the
/// texture, which the next hand-out then takes.
#[test]
fn a_prepared_batch_keeps_its_pooled_texture_out_of_the_idle_list_until_it_is_dropped() {
    let device = device_handle();
    let pool = device.texture_pool();
    let (w, h) = (32, 16);
    let out = sentinel_buffer(&device, (w * h) as usize);
    let texture = uncleared(&device, w, h);
    let held_raw = texture.as_wgpu_texture().clone();
    let batch = {
        let write = [texture.bind(Access::ReadWrite, LengthRule::Independent)];
        let read = [
            texture.bind(Access::ReadOnly, LengthRule::Independent),
            BufferBinding::read_write(&out),
        ];
        let extent = Extent::new(w, h, 1);
        device
            .prepare_batch(&[
                BufferDispatch::new_extent(&tp::fill::DESCRIPTOR, extent, &write),
                BufferDispatch::new_extent(&tp::gather::DESCRIPTOR, extent, &read),
            ])
            .unwrap()
    };
    // The owner lets go. The batch holds the lease, so the texture is still outstanding and not idle.
    drop(texture);
    let stats = pool.stats();
    assert_eq!(
        (stats.free_textures, stats.outstanding, stats.returned),
        (0, 1, 0),
        "the batch holds the texture"
    );

    // A new hand-out of the same key cannot be the batch's texture.
    let other = uncleared(&device, w, h);
    let stats = pool.stats();
    assert_eq!((stats.hits, stats.misses), (0, 2), "a miss, not a hit");
    assert!(
        other.as_wgpu_texture() != &held_raw,
        "the batch's texture was not handed out again"
    );

    // The batch still runs on its own texture.
    device.submit_prepared(&batch).unwrap().wait().unwrap();
    assert!(
        same(&device.read_typed_buffer(&out).unwrap(), FILLED),
        "the batch wrote and read its texture"
    );

    // Only dropping the batch returns it; then it is the next hand-out.
    drop(other);
    assert_eq!(pool.stats().free_textures, 1);
    drop(batch);
    let stats = pool.stats();
    assert_eq!((stats.free_textures, stats.outstanding), (2, 0));
    let next = uncleared(&device, w, h);
    assert!(
        next.as_wgpu_texture() == &held_raw,
        "the batch's texture is the next hand-out once the batch is gone"
    );
}

// ---- an encoded job holds the lease ----

/// `encode_batch` into the caller's encoder, the `OwnedTexture2d` dropped before the caller's `queue.submit`: the
/// `EncodedJob` holds the lease, so the next `uncleared_on` of the key is another allocation (a miss), and so it is
/// after `submitted` hands the lease to the `WgpuJob` and after that job is waited for; only dropping the job returns
/// the texture, and the next hand-out then is the same allocation. The counters (`free_textures`, `outstanding`,
/// `returned`, `hits`, `misses`) and the wgpu texture identity say so, and the batch's gather reads what its fill
/// wrote.
#[test]
fn an_encoded_job_holds_its_pooled_texture_until_the_job_of_its_submission_is_dropped() {
    let device = device_handle();
    let pool = device.texture_pool();
    let (w, h) = (32, 16);
    let out = sentinel_buffer(&device, (w * h) as usize);
    let texture = uncleared(&device, w, h);
    let held_raw = texture.as_wgpu_texture().clone();
    let mut recording = encoder(&device);
    let job = {
        let write = [texture.bind(Access::ReadWrite, LengthRule::Independent)];
        let read = [
            texture.bind(Access::ReadOnly, LengthRule::Independent),
            BufferBinding::read_write(&out),
        ];
        let extent = Extent::new(w, h, 1);
        device
            .encode_batch(
                &mut recording,
                &[
                    BufferDispatch::new_extent(&tp::fill::DESCRIPTOR, extent, &write),
                    BufferDispatch::new_extent(&tp::gather::DESCRIPTOR, extent, &read),
                ],
            )
            .unwrap()
    };
    // The owner lets go before the caller's submission. The encoded job holds the lease.
    drop(texture);
    let stats = pool.stats();
    assert_eq!(
        (stats.free_textures, stats.outstanding, stats.returned),
        (0, 1, 0),
        "the encoded job holds the texture"
    );
    let other = uncleared(&device, w, h);
    let stats = pool.stats();
    assert_eq!((stats.hits, stats.misses), (0, 2), "a miss, not a hit");
    assert!(
        other.as_wgpu_texture() != &held_raw,
        "the texture of an unsubmitted encoding was not handed out again"
    );

    // Submitted: the job of the submission now holds the lease.
    let index = device.wgpu_queue().submit([recording.finish()]);
    let job = job.submitted(&index);
    drop(other);
    let stats = pool.stats();
    assert_eq!(
        (stats.free_textures, stats.outstanding),
        (1, 1),
        "only the other texture is idle"
    );
    job.wait().unwrap();
    assert!(
        same(&device.read_typed_buffer(&out).unwrap(), FILLED),
        "the batch wrote and read its texture"
    );
    assert_eq!(pool.stats().outstanding, 1, "a waited job still holds it");

    // Dropping the job returns the texture; it is then the next hand-out.
    drop(job);
    let stats = pool.stats();
    assert_eq!((stats.free_textures, stats.outstanding), (2, 0));
    let next = uncleared(&device, w, h);
    assert!(
        next.as_wgpu_texture() == &held_raw,
        "the texture is the next hand-out once the job is gone"
    );
}

// ---- the resize call ----

#[test]
fn the_resize_release_drops_the_idle_bytes_of_one_size_and_leaves_resident_textures() {
    let device = device_handle();
    let pool = device.texture_pool();
    let old = (96, 64);
    let new = (128, 64);
    let resident = uncleared(&device, old.0, old.1);
    resident
        .write(&vec![FILLED; (old.0 * old.1) as usize])
        .unwrap();
    // Idle at the old size, in two formats and two usages; one idle texture at the new size.
    let transient: Vec<_> = (0..3).map(|_| uncleared(&device, old.0, old.1)).collect();
    let other_format =
        OwnedTexture2d::<Rgba32Float>::uncleared_on(&device, old.0, old.1, all()).unwrap();
    let other_usage = Texture::uncleared_on(
        &device,
        old.0,
        old.1,
        TextureUse::SAMPLED | TextureUse::STORAGE,
    )
    .unwrap();
    let kept = uncleared(&device, new.0, new.1);
    drop((transient, other_format, other_usage, kept));
    let each_16 = u64::from(old.0 * old.1) * 8;
    let each_32 = u64::from(old.0 * old.1) * 16;
    let kept_bytes = u64::from(new.0 * new.1) * 8;
    let stats = pool.stats();
    assert_eq!(stats.free_textures, 6);
    assert_eq!(stats.free_bytes, 4 * each_16 + each_32 + kept_bytes);

    let released = pool.release_idle_size(old.0, old.1);
    assert_eq!(released, 4 * each_16 + each_32);
    let stats = pool.stats();
    assert_eq!(stats.free_bytes, kept_bytes, "only the new size is idle");
    assert_eq!((stats.free_textures, stats.released), (1, 5));
    assert_eq!(stats.outstanding, 1, "the resident texture is still out");

    // The resident texture keeps its allocation and its contents.
    assert!(same(&resident.read().unwrap(), FILLED));
    // A request at the old size is now a miss; at the new size a hit.
    let (hits, misses) = (stats.hits, stats.misses);
    let _again = uncleared(&device, old.0, old.1);
    let _new = uncleared(&device, new.0, new.1);
    let stats = pool.stats();
    assert_eq!((stats.hits, stats.misses), (hits + 1, misses + 1));
    // Releasing a size with nothing idle releases nothing.
    assert_eq!(pool.release_idle_size(7, 7), 0);

    // The resident texture goes idle when it drops; a second call after that releases it too.
    drop(resident);
    assert_eq!(pool.release_idle_size(old.0, old.1), each_16);
    assert_eq!(pool.stats().free_bytes, 0, "nothing idle at either size");
}

// ---- no hidden submission ----

#[test]
fn taking_and_returning_pooled_textures_inside_a_frame_makes_no_gust_submission() {
    let device = device_handle();
    let (w, h) = (256, 256);
    // Warm: eight textures filled by a kernel and returned, so the frame below recycles them.
    let mut recording = encoder(&device);
    let warm: Vec<_> = (0..8).map(|_| uncleared(&device, w, h)).collect();
    for texture in &warm {
        record_fill(&device, &mut recording, &tp::fill::DESCRIPTOR, texture);
    }
    submit(&device, recording);
    drop(warm);
    assert_eq!(device.texture_pool().stats().free_textures, 8);

    let outputs: Vec<_> = (0..8)
        .map(|_| sentinel_buffer(&device, (w * h) as usize))
        .collect();
    let before = device.gust_submissions();
    let mut recording = encoder(&device);
    // Seven recycled hand-outs, one fresh zeroed one, and one from host texels (a queue write, not a GUST submission).
    let mut frame: Vec<Texture> = (0..7).map(|_| uncleared(&device, w, h)).collect();
    frame.push(Texture::zeroed_on(&device, w, h, all()).unwrap());
    for texture in &frame {
        record_fill(&device, &mut recording, &tp::fill_b::DESCRIPTOR, texture);
    }
    for (texture, out) in frame.iter().zip(&outputs) {
        record_gather(&device, &mut recording, texture, out);
    }
    let from_texels =
        Texture::from_texels_on(&device, w, h, all(), &vec![FILLED; (w * h) as usize]).unwrap();
    submit(&device, recording);
    assert_eq!(
        device.gust_submissions(),
        before,
        "taking and recording made no GUST submission"
    );
    drop(frame);
    drop(from_texels);
    assert_eq!(
        device.gust_submissions(),
        before,
        "returning made none either"
    );
    let stats = device.texture_pool().stats();
    assert_eq!(
        (stats.hits, stats.zeroed),
        (8, 1),
        "seven plus the one from texels were recycled; one was zeroed"
    );
    for out in &outputs {
        assert!(same(&device.read_typed_buffer(out).unwrap(), FILLED_B));
    }
}

// ---- a raw render pass ----

const SHADERS: &str = r#"
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    return vec4<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
}

@group(0) @binding(0) var src: texture_2d<f32>;

// The caller's pass samples the texture a kernel wrote: `src` plus one.
@fragment
fn fs(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    return textureLoad(src, vec2<i32>(p.xy), 0) + vec4<f32>(1.0);
}
"#;

/// A raw pass samples an `OwnedTexture2d` that a kernel wrote earlier in the same encoder, through `as_wgpu_view`,
/// into another owned texture, in one submission. Compares the target bit for bit with a host loop (`x + 10 y + 1`),
/// asserts `gust_submissions()` did not change, and asserts the sampled texture is not handed out while its handle
/// lives and is the next hand-out after the handle drops.
#[test]
fn a_raw_pass_samples_an_owned_texture_a_kernel_wrote_and_the_texture_is_not_handed_out_while_held()
{
    let (w, h) = (19, 7);
    let device = device_handle();
    let raw = device.wgpu_device();
    let field = OwnedTexture2d::<R32Float>::uncleared_on(&device, w, h, all()).unwrap();
    let shot = OwnedTexture2d::<R32Float>::uncleared_on(&device, w, h, TextureUse::TARGET).unwrap();
    let field_raw = field.as_wgpu_texture().clone();

    let module = raw.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("texpool shaders"),
        source: wgpu::ShaderSource::Wgsl(SHADERS.into()),
    });
    let layout = raw.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("texpool layout"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        }],
    });
    let pipeline_layout = raw.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("texpool pipeline layout"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = raw.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("texpool sample"),
        layout: Some(&pipeline_layout),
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
            entry_point: Some("fs"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::R32Float,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    });
    let bind = raw.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("texpool bind group"),
        layout: &layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(field.as_wgpu_view()),
        }],
    });

    let counted = device.gust_submissions();
    let mut recording = encoder(&device);
    let bindings = [field.bind(Access::ReadWrite, LengthRule::Independent)];
    let job = device
        .encode_batch(
            &mut recording,
            &[BufferDispatch::new_extent(
                &tp::base_f1::DESCRIPTOR,
                Extent::new(w, h, 1),
                &bindings,
            )],
        )
        .unwrap();
    {
        let mut pass = recording.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("texpool pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: shot.as_wgpu_view(),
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
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.draw(0..3, 0..1);
    }
    // While the encoder is unsubmitted and the handle lives, a hand-out of the same key is another allocation.
    let during = OwnedTexture2d::<R32Float>::uncleared_on(&device, w, h, all()).unwrap();
    assert!(
        during.as_wgpu_texture() != &field_raw,
        "the texture a raw pass will use is not handed out while its handle lives"
    );
    let index = device.wgpu_queue().submit([recording.finish()]);
    job.submitted(&index).wait().unwrap();
    assert_eq!(
        device.gust_submissions(),
        counted,
        "the frame is the caller's one submission"
    );

    let expected: Vec<u32> = (0..h)
        .flat_map(|y| (0..w).map(move |x| (x as f32 + 10.0 * y as f32 + 1.0).to_bits()))
        .collect();
    let seen: Vec<u32> = shot.read().unwrap().iter().map(|v| v.to_bits()).collect();
    assert_eq!(seen, expected, "the pass saw the kernel's output");

    // After the handle drops the allocation is the next hand-out.
    drop(field);
    let next = OwnedTexture2d::<R32Float>::uncleared_on(&device, w, h, all()).unwrap();
    assert!(next.as_wgpu_texture() == &field_raw);
}

// ---- refusals ----

#[test]
fn refusals_come_before_the_pool_is_touched() {
    let device = device_handle();
    let none = TextureUse::NONE;
    let pooled = |w, h, uses| Texture::uncleared_on(&device, w, h, uses);
    assert!(matches!(pooled(0, 4, none), Err(Error::TextureSize { .. })));
    assert!(matches!(
        Texture::zeroed_on(&device, 4, 0, none),
        Err(Error::TextureSize { .. })
    ));
    assert!(matches!(
        OwnedTexture2d::<R16Float>::uncleared_on(&device, 4, 4, TextureUse::STORAGE),
        Err(Error::TextureUse { .. })
    ));
    assert!(matches!(
        pooled(1 << 20, 4, all()),
        Err(Error::DeviceLimit { .. })
    ));
    let stats = device.texture_pool().stats();
    assert_eq!(
        (stats.hits, stats.misses, stats.zeroed, stats.outstanding),
        (0, 0, 0, 0)
    );
}

// ---- threads ----

#[test]
fn the_pool_is_consistent_under_four_threads() {
    let device = device_handle();
    const ROUNDS: u64 = 40;
    std::thread::scope(|scope| {
        for thread in 0..4_u32 {
            let device = &device;
            scope.spawn(move || {
                for round in 0..ROUNDS {
                    // Two sizes shared by every thread, so threads take each other's returned textures.
                    let width = 32 + 32 * ((u64::from(thread) + round) % 2) as u32;
                    let texture = uncleared(device, width, 32);
                    let bindings = [texture.bind(Access::ReadWrite, LengthRule::Independent)];
                    let dispatch = BufferDispatch::new_extent(
                        &tp::fill::DESCRIPTOR,
                        Extent::new(width, 32, 1),
                        &bindings,
                    );
                    device.dispatch_batch(&[dispatch]).unwrap();
                    assert!(same(&texture.read().unwrap(), FILLED));
                }
            });
        }
    });
    let stats = device.texture_pool().stats();
    assert_eq!(stats.hits + stats.misses, 4 * ROUNDS);
    assert_eq!(stats.outstanding, 0);
    assert_eq!(
        stats.returned,
        4 * ROUNDS,
        "every texture came back under the 1 GiB cap"
    );
    assert_eq!(
        stats.free_textures as u64, stats.misses,
        "every allocation is idle again"
    );
}

// ---- typed calls in the caller's encoder (m15.typedenc) ----

/// The typed calls of generated kernels go into the caller's encoder through `BufferDispatch::from(&call)`, with no
/// hand-ordered binding list, and the argument types are checked at compile time. One pooled `R32Float` texture is bound
/// two ways across the calls (read-write storage in `base_f1` and `bump_texel`, sampled in `read_f1`); one call is an
/// extent call over the texture; one call mixes an n-element buffer, the texture (independent of n) and a one-word
/// control buffer behind `Independent`. Three calls of one `encode_batch` borrow the same texture, one read-write after
/// the other, and the second (a count-n call) sees what the first (an extent call) wrote, in recording order.
#[test]
fn typed_calls_into_the_callers_encoder_share_one_texture_in_recording_order() {
    const W: u32 = 9;
    const H: u32 = 5;
    const TEXELS: u32 = W * H;
    // Fewer elements than texels, so the texture is independent of the element count: the last texels are not bumped.
    const N: u32 = TEXELS - 7;
    let device = device_handle();
    let texture = OwnedTexture2d::<R32Float>::zeroed_on(
        &device,
        W,
        H,
        TextureUse::SAMPLED | TextureUse::STORAGE,
    )
    .unwrap();
    let agents = device.create_typed_buffer(
        "agents",
        &[u32::MAX; N as usize],
        GpuBufferAccess::ReadWrite,
    );
    let control = device.create_typed_buffer("control", &[u32::MAX], GpuBufferAccess::ReadWrite);
    let out = device.create_typed_buffer(
        "out",
        &[-1.0f32; TEXELS as usize],
        GpuBufferAccess::ReadWrite,
    );
    let extent = Extent::new(W, H, 1);

    let write = tp::base_f1::call_extent(extent, &texture);
    let bump = tp::bump_texel::call(N, &texture, &agents, Independent(&control));
    let read = tp::read_f1::call_extent(extent, &texture, &out);
    let batch: [BufferDispatch<'_>; 3] = [(&write).into(), (&bump).into(), (&read).into()];

    let counted = device.gust_submissions();
    let mut recording = encoder(&device);
    let job = device.encode_batch(&mut recording, &batch).unwrap();
    let index = device.wgpu_queue().submit([recording.finish()]);
    job.submitted(&index).wait().unwrap();
    assert_eq!(
        device.gust_submissions(),
        counted,
        "the frame is the caller's one submission"
    );
    // `base_f1` wrote `x + 10 y`; `bump_texel` then doubled the first N texels and added one, in place. The last texels
    // keep what `base_f1` wrote.
    let expected: Vec<f32> = (0..TEXELS)
        .map(|i| {
            let base = (i % W) as f32 + 10.0 * (i / W) as f32;
            if i < N { base * 2.0 + 1.0 } else { base }
        })
        .collect();
    let bits = |values: &[f32]| {
        values
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        bits(&texture.read().unwrap()),
        bits(&expected),
        "the second call saw the first call's writes"
    );
    assert_eq!(
        bits(&device.read_typed_buffer(&out).unwrap()),
        bits(&expected),
        "the sampled call saw the second call's writes"
    );
    assert_eq!(
        device.read_typed_buffer(&agents).unwrap(),
        (0..N).collect::<Vec<_>>()
    );
    assert_eq!(device.read_typed_buffer(&control).unwrap(), [N]);
}
