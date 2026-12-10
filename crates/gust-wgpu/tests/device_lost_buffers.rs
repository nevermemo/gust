//! A lost device keeps its cause on the pooled buffer reads (m15.pooledlost; Gpu tier, provisional D344).
//!
//! The pooled read-back (`PooledReadback`) carries `gpu_batch!` frame tickets, `submit_batch_read` and
//! `encode_batch_read` (`PendingRead`), and `GpuVec::to_vec`. Breeze recovers from a GPU reset by matching
//! `Error::DeviceLost`, so a path that reports `Poll` or `Map` instead lets recovery miss the reset. Two kinds of test,
//! as in `device_lost_textures.rs`:
//!
//! - A loss told to GUST with `note_device_lost` (nothing is destroyed): the pooled reads refuse with `DeviceLost`
//!   before any staging buffer is taken.
//! - A loss made on purpose with `wgpu::Device::destroy()` on a device this test opened itself, with no poll between
//!   `destroy` and the call: wgpu-core maps the staging buffer and releases it in the same maintain call, so the
//!   mapped range fails while the loss is already recorded. Every call that could wait runs on a thread bounded to
//!   20 s.

mod common;

use std::sync::{Arc, mpsc};
use std::time::Duration;

use gust::{gpu_batch, gpu_task};
use gust_wgpu::{BufferDispatch, Error, GpuBufferAccess, GpuVec, HeadlessDevice, wgpu};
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

/// The same for a batch error: the device's own error sits in `Error::Device`.
#[track_caller]
fn assert_batch_lost<T: std::fmt::Debug>(what: &str, result: Result<T, gust::batch::Error>) {
    match &result {
        Err(gust::batch::Error::Device(error)) => match error.downcast_ref::<Error>() {
            Some(Error::DeviceLost { reason, .. }) => assert_eq!(*reason, Destroyed, "{what}"),
            other => panic!("{what}: expected Error::DeviceLost inside, got {other:?}"),
        },
        other => panic!("{what}: expected a device error, got {other:?}"),
    }
}

/// A recorded loss refuses a frame ticket, the two batch-read forms and the `GpuVec` reads.
///
/// Why it fails before the fix: a frame ticket (`FrameRun::ticket`) reserves its staging buffer through
/// `stage_pooled_readback`, which made no loss check, so the ticket was handed out on a lost device and only the
/// later wait failed. `GpuVec::to_vec` and `to_vec_async` went the same way (`read_pooled`). The two batch-read forms
/// were already refused by the loss check of the batch preparation; they are pinned here so that the check cannot move
/// away from them unnoticed.
#[test]
fn a_recorded_loss_refuses_a_frame_ticket_and_the_pooled_reads() {
    let device = Arc::new(common::device());
    let vec = GpuVec::<u32>::from_slice_on(&device, &[3u32; N as usize]).unwrap();
    let buffer =
        device.create_typed_buffer("lost read", &[1u32; N as usize], GpuBufferAccess::ReadWrite);
    let (mut batch, (x, y)) = gpu_batch!("lost ticket", on(&device); |b| {
        let x = b.input::<u32>(N);
        let y = gpu_task!(N, |i| -> u32 { x[i] + 1u32 });
        (x, y)
    })
    .unwrap();
    // The frame is begun and written while the device is alive: only the read is what must refuse.
    let mut run = common::drive(batch.begin()).unwrap();
    run.write(&x, &[1u32; N as usize]).unwrap();
    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());

    device.note_device_lost(Destroyed, "told by the test");
    assert!(device.lost().is_some());

    assert_batch_lost("FrameRun::ticket", run.ticket(&y).map(|_| ()));
    assert_lost(
        "submit_batch_read",
        device
            .submit_batch_read(&[] as &[BufferDispatch<'_>], &[], &buffer)
            .map(|_| ()),
    );
    assert_lost(
        "encode_batch_read",
        device
            .encode_batch_read(&mut encoder, &[] as &[BufferDispatch<'_>], &[], &buffer)
            .map(|_| ()),
    );
    assert_lost("GpuVec::to_vec", vec.to_vec().map(|_| ()));
    assert_lost(
        "GpuVec::to_vec_async",
        common::drive(vec.to_vec_async()).map(|_| ()),
    );
}

/// A frame ticket read finished on a destroyed device is `DeviceLost`.
///
/// Why it fails before the fix: the frame is submitted and its mapping requested; `destroy()` then marks the device
/// invalid, and the first poll that finds the queue empty (the ticket's `finish`) runs the lost callback and maps the
/// staging buffer, which
/// wgpu-core releases in the same maintain call. `get_mapped_range` then fails with a map error while the loss is
/// already recorded, and `PooledReadback::finish` returned that as `Error::Map` (and a failed poll as `Error::Poll`)
/// without asking the loss slot, so the ticket read `Error::Device(Map)` and Breeze's match on `DeviceLost` missed it.
#[test]
fn a_frame_ticket_read_finished_on_a_destroyed_device_is_device_lost() {
    let device = Arc::new(common::device());
    let (mut batch, (x, y)) = gpu_batch!("lost ticket frame", on(&device); |b| {
        let x = b.input::<u32>(N);
        let y = gpu_task!(N, |i| -> u32 { x[i] + 1u32 });
        (x, y)
    })
    .unwrap();
    let mut run = common::drive(batch.begin()).unwrap();
    run.write(&x, &[1u32; N as usize]).unwrap();
    let ticket = run.ticket(&y).unwrap();
    // Submitted, and the mapping requested; nothing polled since.
    let submitted = run.submit().unwrap();

    device.wgpu_device().destroy();
    assert!(
        device.lost().is_none(),
        "no poll since destroy, so the loss is not recorded yet"
    );
    let read = bounded("ticket read", move || common::drive(ticket));
    drop(submitted);
    drop(batch);
    println!("frame ticket read on a destroyed device: {read:?}");
    assert_batch_lost("frame ticket read", read);
}

/// The same read for a frame recorded into the caller's encoder (`encode`), whose ticket carries an epoch word, is
/// `DeviceLost`.
///
/// Why it fails before the fix: with an epoch the ticket goes through `finish_if_ran` and the epoch poll. `destroy()`
/// followed by the first poll maps the epoch buffer and destroys it in the same maintain call, so the epoch's own
/// mapped-range step fails with a map text, which the ticket returned as `Error::Map` (`.map_err(Error::Map)`) without
/// asking the loss slot, so the ticket read `Error::Device(Map)`. Whichever of the staging mapping or the epoch fails
/// first, both are refined now.
#[test]
fn an_encoded_frame_ticket_read_finished_on_a_destroyed_device_is_device_lost() {
    let device = Arc::new(common::device());
    let (mut batch, (x, y)) = gpu_batch!("lost encoded ticket frame", on(&device); |b| {
        let x = b.input::<u32>(N);
        let y = gpu_task!(N, |i| -> u32 { x[i] + 1u32 });
        (x, y)
    })
    .unwrap();
    let mut run = common::drive(batch.begin()).unwrap();
    run.write(&x, &[1u32; N as usize]).unwrap();
    let ticket = run.ticket(&y).unwrap();
    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let encoded = run.encode(&mut encoder).unwrap();
    let index = device.wgpu_queue().submit([encoder.finish()]);
    let submitted = encoded.submitted(&index);

    device.wgpu_device().destroy();
    assert!(
        device.lost().is_none(),
        "no poll since destroy, so the loss is not recorded yet"
    );
    let read = bounded("encoded ticket read", move || common::drive(ticket));
    drop(submitted);
    drop(batch);
    println!("encoded frame ticket read on a destroyed device: {read:?}");
    assert_batch_lost("encoded frame ticket read", read);
}

/// A `submit_batch_read` read finished on a destroyed device is `DeviceLost`, by `finish` and by `wait`.
///
/// Why it fails before the fix: the same as for the ticket. `PendingRead::finish` and `wait` both end in
/// `PooledReadback::finish`, whose mapped-range step and mapping await returned `Error::Map` or `Error::Poll` raw.
/// `PendingRead::wait` first goes through `wait_for_submission` and `block_on_mapping`, not `PooledReadback::wait`; that
/// method's error arm (used by `read_pooled` and the capture reads) is confirmed by reading only, because a destroyed
/// device never fails a poll.
#[test]
fn a_pending_batch_read_finished_on_a_destroyed_device_is_device_lost() {
    for use_finish in [true, false] {
        let device = Arc::new(common::device());
        let buffer = device.create_typed_buffer(
            "lost pending",
            &[5u32; N as usize],
            GpuBufferAccess::ReadWrite,
        );
        let pending = device
            .submit_batch_read(&[] as &[BufferDispatch<'_>], &[], &buffer)
            .unwrap();

        device.wgpu_device().destroy();
        assert!(
            device.lost().is_none(),
            "no poll since destroy, so the loss is not recorded yet"
        );
        let on: Arc<HeadlessDevice> = Arc::clone(&device);
        let read = bounded("PendingRead", move || {
            if use_finish {
                common::drive(pending.finish(&on))
            } else {
                pending.wait(&on)
            }
        });
        println!("pending read (finish: {use_finish}) on a destroyed device: {read:?}");
        assert_lost(
            if use_finish {
                "PendingRead::finish"
            } else {
                "PendingRead::wait"
            },
            read,
        );
    }
}
