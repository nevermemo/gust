//! A lost device keeps its cause on the texture, capture and frame paths (m15.devlost; Gpu tier, provisional D344).
//!
//! Breeze recovers from a GPU reset by matching `Error::DeviceLost`, so a path that reports `Poll` or `Map` instead
//! lets recovery miss the reset. Two kinds of test:
//!
//! - A loss told to GUST with `note_device_lost` (nothing is destroyed): the creation and host transfer calls refuse
//!   with `DeviceLost`, as buffer creation does.
//! - A loss made on purpose with `wgpu::Device::destroy()` on a device this test opened itself, with no poll between
//!   `destroy` and the call: the failed mapping of a texture read (and the mapped range after it) is `DeviceLost`.
//!   Every call that could wait runs on a thread bounded to 20 s.
//! - The same destroy under a frame's `finished` pins wgpu-core 30's semantics instead: the call returns `Ok`.
//!
//! Also here: a direct `capture_texture` call with a buffer binding is an error, not a panic.

mod common;

use std::sync::{Arc, mpsc};
use std::time::Duration;

use gust::capture::CaptureTextures;
use gust::texture::{R32Uint, TextureUse};
use gust::{BindingKind, gpu_batch, gpu_task};
use gust_wgpu::{BufferBinding, Error, GpuBufferAccess, HeadlessDevice, OwnedTexture2d, wgpu};
use wgpu::DeviceLostReason::Destroyed;

const BOUND: Duration = Duration::from_secs(20);
const N: u32 = 64;

/// Run `op` on a thread and fail the test when it does not return within [`BOUND`] or panics.
fn bounded<T: Send + 'static>(what: &str, op: impl FnOnce() -> T + Send + 'static) -> T {
    let (sender, receiver) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = sender.send(op());
    });
    match receiver.recv_timeout(BOUND) {
        Ok(value) => value,
        Err(mpsc::RecvTimeoutError::Timeout) => panic!("{what} did not return within 20 s"),
        Err(mpsc::RecvTimeoutError::Disconnected) => panic!("{what} panicked"),
    }
}

#[track_caller]
fn assert_lost<T: std::fmt::Debug>(what: &str, result: Result<T, Error>) {
    match result {
        Err(Error::DeviceLost { reason, .. }) => assert_eq!(reason, Destroyed, "{what}"),
        other => panic!("{what}: expected Error::DeviceLost, got {other:?}"),
    }
}

/// Texture creation, host writes and host reads refuse a recorded loss.
#[test]
fn texture_creation_writes_and_reads_refuse_a_recorded_loss() {
    let handle = common::device_handle();
    let device: &HeadlessDevice = &handle;
    let texture = device
        .create_texture_2d::<R32Uint>(4, 4, TextureUse::SAMPLED)
        .unwrap();
    let sub = texture.sub(0, 0).unwrap();
    let texels = [1u32; 16];

    device.note_device_lost(Destroyed, "told by the test");
    assert!(device.lost().is_some());

    assert_lost(
        "create_texture_2d",
        device
            .create_texture_2d::<R32Uint>(4, 4, TextureUse::SAMPLED)
            .map(|_| ()),
    );
    assert_lost(
        "create_texture_2d_with",
        device
            .create_texture_2d_with::<R32Uint>(4, 4, TextureUse::SAMPLED)
            .map(|_| ()),
    );
    assert_lost(
        "OwnedTexture2d::uncleared_on",
        OwnedTexture2d::<R32Uint>::uncleared_on(&handle, 4, 4, TextureUse::SAMPLED).map(|_| ()),
    );
    assert_lost(
        "OwnedTexture2d::zeroed_on",
        OwnedTexture2d::<R32Uint>::zeroed_on(&handle, 4, 4, TextureUse::SAMPLED).map(|_| ()),
    );
    assert_lost("write_texture", device.write_texture(&texture, &texels));
    assert_lost("write_subtexture", device.write_subtexture(&sub, &texels));
    assert_lost(
        "write_texture_region",
        device.write_texture_region(&sub, (0, 0), (4, 4), &texels),
    );
    // The host reads refuse too, before any encoder or staging buffer is made.
    assert_lost("read_texture", device.read_texture(&texture).map(|_| ()));
    assert_lost("read_subtexture", device.read_subtexture(&sub).map(|_| ()));
    assert_lost(
        "read_texture_region",
        device.read_texture_region(&sub, (0, 0), (2, 2)).map(|_| ()),
    );
    assert_lost(
        "read_texture_async",
        common::drive(device.read_texture_async(&texture)).map(|_| ()),
    );
    assert_lost(
        "read_subtexture_async",
        common::drive(device.read_subtexture_async(&sub)).map(|_| ()),
    );
    assert_lost(
        "read_texture_region_async",
        common::drive(device.read_texture_region_async(&sub, (0, 0), (2, 2))).map(|_| ()),
    );
    let mut recording = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    assert_lost(
        "encode_read_texture",
        device
            .encode_read_texture(&mut recording, &sub, (0, 0), (2, 2))
            .map(|_| ()),
    );
}

/// A texture read on a device destroyed after the read was requested: the mapping itself succeeds, then the mapped
/// range fails because the staging buffer was destroyed, and `finish` gives `DeviceLost` (not `Map`).
#[test]
fn a_pending_texture_read_finished_on_a_destroyed_device_is_device_lost() {
    let device = Arc::new(common::device());
    let texture = device
        .create_texture_2d::<R32Uint>(8, 8, TextureUse::SAMPLED)
        .unwrap();
    device.write_texture(&texture, &[7u32; 64]).unwrap();
    let sub = texture.sub(0, 0).unwrap();
    let mut recording = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let encoded = device
        .encode_read_texture(&mut recording, &sub, (0, 0), (8, 8))
        .unwrap();
    let index = device.wgpu_queue().submit([recording.finish()]);
    let pending = encoded.submitted(&index);

    device.wgpu_device().destroy();
    assert!(
        device.lost().is_none(),
        "no poll since destroy, so the loss is not recorded yet"
    );
    let on = device.clone();
    let finished = bounded("PendingTextureRead::finish", move || {
        common::drive(pending.finish(&on))
    });
    println!("pending read on a destroyed device: {finished:?}");
    assert_lost("PendingTextureRead::finish", finished);
}

/// A frame's `finished` on a destroyed device returns `Ok`: this pins wgpu-core 30's destroy semantics. `destroy()`
/// only marks the device invalid; `PollType::Poll` never fails on it and the frame's submitted work still completes.
/// The `Poll` to `DeviceLost` mapping in `completion_of` is reachable only on a real hardware loss, which a test must
/// never force, so that mapping is confirmed by reading only. If a later wgpu makes this fail, the semantics changed and
/// the mapping needs a real test.
#[test]
fn a_frame_finished_on_a_destroyed_device_returns_ok_under_wgpu_core_30_destroy_semantics() {
    let device = Arc::new(common::device());
    let (mut batch, (x, _y)) = gpu_batch!("lost frame", on(&device); |b| {
        let x = b.input::<u32>(N);
        let y = gpu_task!(N, |i| -> u32 { x[i] + 1u32 });
        (x, y)
    })
    .unwrap();
    let mut run = common::drive(batch.begin()).unwrap();
    run.write(&x, &[1u32; N as usize]).unwrap();
    let submitted = run.submit().unwrap();

    device.wgpu_device().destroy();
    assert!(
        device.lost().is_none(),
        "no poll since destroy, so the loss is not recorded yet"
    );
    // `drive` fails the test after 60 s, so a frame that never finishes does not hang it.
    let finished = common::drive(submitted.finished());
    drop(batch);
    println!("frame finished on a destroyed device: {finished:?}");
    assert!(
        finished.is_ok(),
        "wgpu-core 30 completes the submitted work of a destroyed device; got {finished:?}"
    );
}

/// A direct `capture_texture` call with a buffer binding is `Error::BindingKind`, not a panic.
#[test]
fn capture_texture_with_a_buffer_binding_is_an_error_not_a_panic() {
    let device = common::device();
    let buffer = device.create_typed_buffer("not a texture", &[1u32; 4], GpuBufferAccess::ReadOnly);
    let binding = BufferBinding::read_only(&buffer);
    match device.capture_texture(&binding) {
        Err(Error::BindingKind {
            expected, actual, ..
        }) => {
            assert_eq!(expected, BindingKind::Texture);
            assert_eq!(actual, BindingKind::Storage);
        }
        other => panic!("expected Error::BindingKind, got {:?}", other.map(|_| ())),
    }
}
