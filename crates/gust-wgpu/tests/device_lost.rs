//! A lost device becomes a GUST diagnostic (m14.devlost, provisional D344; Gpu tier). Every loss here is made on purpose
//! with `wgpu::Device::destroy()` on a device this test opened itself, and every call that could wait runs on a thread
//! bounded to 20 s. A kernel never crashes or hangs the GPU: the device is destroyed, nothing else.

mod common;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex, OnceLock, Weak, mpsc};
use std::time::Duration;

use gust::{
    Access, GpuPod, JobStatus, KernelDescriptor, ParameterDescriptor, ParameterKind,
    ResourceBinding, ResourceLayout,
};
use gust_wgpu::{
    BufferBinding, BufferDispatch, DeviceOptions, Error, GpuBuffer, GpuBufferAccess,
    HeadlessDevice, StagedGraph, wgpu,
};
use wgpu::DeviceLostReason::Destroyed;

const fn storage(name: &'static str, access: Access, binding: u32) -> ParameterDescriptor {
    ParameterDescriptor {
        name,
        rust_type: "uint",
        kind: ParameterKind::Storage,
        access,
        resource_layout: Some(ResourceLayout::storage_v1(<u32 as GpuPod>::LAYOUT)),
        binding: Some(ResourceBinding { group: 0, binding }),
    }
}

/// `add_one(src: RO, dst: RW)`: `dst[i] = src[i] + 1` for `i < dst.len()`.
const ADD_ONE: KernelDescriptor = KernelDescriptor::new(
    "device_lost_tests",
    "add_one",
    "device_lost_add_one",
    [64, 1, 1],
    &[
        storage("src", Access::ReadOnly, 0),
        storage("dst", Access::ReadWrite, 1),
    ],
    r#"
[[vk::binding(0, 0)]] StructuredBuffer<uint> src;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> dst;
[shader("compute")] [numthreads(64, 1, 1)]
void device_lost_add_one(uint3 id : SV_DispatchThreadID)
{
    uint n; uint stride; dst.GetDimensions(n, stride);
    if (id.x < n) { dst[id.x] = src[id.x] + 1u; }
}
"#,
);

const N: u32 = 100;
const BOUND: Duration = Duration::from_secs(20);
const LOST_DESTROYED_TEXT: &str = "the GPU device was lost (Destroyed)";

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

/// A device with two buffers, after one dispatch and a readback that prove it works before it is lost.
struct Live {
    device: Arc<HeadlessDevice>,
    src: Arc<GpuBuffer<u32>>,
    dst: Arc<GpuBuffer<u32>>,
}

impl Live {
    fn new(device: HeadlessDevice) -> Self {
        let info = device.adapter_info();
        println!("adapter: {} backend: {:?}", info.name, info.backend);
        let input: Vec<u32> = (0..N).collect();
        let src = device.create_typed_buffer("src", &input, GpuBufferAccess::ReadWrite);
        let dst =
            device.create_typed_buffer("dst", &[0u32; N as usize], GpuBufferAccess::ReadWrite);
        let live = Self {
            device: Arc::new(device),
            src: Arc::new(src),
            dst: Arc::new(dst),
        };
        live.dispatch().expect("the dispatch before the loss works");
        let expected: Vec<u32> = input.iter().map(|value| value + 1).collect();
        assert_eq!(
            live.device.read_typed_buffer(&live.dst).expect("readback"),
            expected
        );
        live
    }

    /// `dispatch_batch` of `add_one`, bounded.
    fn dispatch(&self) -> Result<(), Error> {
        let (device, src, dst) = (self.device.clone(), self.src.clone(), self.dst.clone());
        bounded("dispatch_batch", move || {
            let bindings = [
                BufferBinding::read_only(&src),
                BufferBinding::read_write(&dst),
            ];
            device.dispatch_batch(&[BufferDispatch::new(&ADD_ONE, N, &bindings)])
        })
    }

    /// Destroy the wgpu device behind GUST's, the loss every test here makes.
    fn destroy(&self) {
        self.device.wgpu_device().destroy();
    }

    /// Poll once without waiting: wgpu runs the lost callback from a poll.
    fn flush(&self) {
        let _ = self.device.wgpu_device().poll(wgpu::PollType::Poll);
    }
}

/// The device-lost error of `result`: its reason and message.
#[track_caller]
fn device_lost<T: std::fmt::Debug>(result: Result<T, Error>) -> (wgpu::DeviceLostReason, String) {
    match result {
        Err(Error::DeviceLost { reason, message }) => (reason, message),
        other => panic!("expected Error::DeviceLost, got {other:?}"),
    }
}

/// A device and queue the caller opened in an instance of its own, the way a renderer does, with GUST's request.
fn caller_device(options: &DeviceOptions) -> (wgpu::Adapter, wgpu::Device, wgpu::Queue) {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::VULKAN;
    let adapter = pollster::block_on(wgpu::Instance::new(descriptor).request_adapter(
        &wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        },
    ))
    .expect("a Vulkan adapter is required; this test must not silently skip");
    let request = options
        .device_request(&adapter)
        .expect("the adapter offers the requested capabilities");
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("caller device"),
        required_features: request.features,
        required_limits: request.limits,
        ..Default::default()
    }))
    .expect("the adapter opens a device");
    (adapter, device, queue)
}

#[test]
fn an_opened_device_destroyed_reports_device_lost_from_a_dispatch_and_from_lost() {
    let live = Live::new(common::device());
    assert!(live.device.lost().is_none(), "a live device has no loss");
    live.destroy();
    // No poll of ours between `destroy` and the call: when the loss is not recorded yet, the failed wait's own flushing
    // poll records it. wgpu-core 30's `device_destroy` never runs the callback (it fires from a later poll), so on
    // native the branch below is false and the fallback path is what this test exercises; the branch is printed, not
    // asserted, so a wgpu that runs the callback inside `destroy` would not fail it.
    println!(
        "BRANCH: loss recorded right after destroy: {}",
        live.device.lost().is_some()
    );
    let (reason, message) = device_lost(live.dispatch());
    assert_eq!(reason, Destroyed);
    assert!(message.is_empty(), "{message:?}");
    let error = live.dispatch().unwrap_err();
    assert_eq!(error.to_string(), LOST_DESTROYED_TEXT);
    let info = live.device.lost().expect("the loss is recorded");
    assert_eq!((info.reason, info.message.as_str()), (Destroyed, ""));

    // A launch that starts new work is refused before it submits anything.
    let submissions = live.device.gust_submissions();
    let (device, src, dst) = (live.device.clone(), live.src.clone(), live.dst.clone());
    let submitted = bounded("submit_batch", move || {
        let bindings = [
            BufferBinding::read_only(&src),
            BufferBinding::read_write(&dst),
        ];
        device
            .submit_batch(&[BufferDispatch::new(&ADD_ONE, N, &bindings)])
            .map(|_job| ())
    });
    assert_eq!(device_lost(submitted), (Destroyed, String::new()));
    assert_eq!(live.device.gust_submissions(), submissions);
}

#[test]
fn an_opened_device_destroyed_refuses_readback_buffers_and_encoding_without_a_panic() {
    let live = Live::new(common::device());
    let uniform = live
        .device
        .create_uniform("uniform", &7u32)
        .expect("a uniform before the loss");
    let prepared = live
        .device
        .prepare_batch(&[BufferDispatch::new(
            &ADD_ONE,
            N,
            &[
                BufferBinding::read_only(&live.src),
                BufferBinding::read_write(&live.dst),
            ],
        )])
        .expect("a batch prepared before the loss");
    live.destroy();
    live.flush();
    assert_eq!(
        live.device.lost().map(|info| info.reason),
        Some(Destroyed),
        "one poll after destroy has run the callback"
    );
    let gone = (Destroyed, String::new());

    let (device, dst) = (live.device.clone(), live.dst.clone());
    let read = bounded("read_typed_buffer", move || device.read_typed_buffer(&dst));
    assert_eq!(device_lost(read), gone);
    assert_eq!(
        device_lost(common::drive(
            live.device.read_typed_buffer_async(&live.dst)
        )),
        gone
    );
    assert_eq!(
        device_lost(live.device.try_create_typed_buffer(
            "probe",
            &[1u32, 2, 3],
            GpuBufferAccess::ReadWrite
        )),
        gone
    );
    let mut encoder = live
        .device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let bindings = [
        BufferBinding::read_only(&live.src),
        BufferBinding::read_write(&live.dst),
    ];
    let batch = [BufferDispatch::new(&ADD_ONE, N, &bindings)];
    assert_eq!(
        device_lost(live.device.encode_batch(&mut encoder, &batch)),
        gone
    );
    assert_eq!(device_lost(live.device.prepare_batch(&batch)), gone);
    assert_eq!(
        device_lost(live.device.encode_prepared(&mut encoder, &prepared)),
        gone
    );
    assert_eq!(device_lost(live.device.submit_prepared(&prepared)), gone);

    // Allocation, uploads and the graph executor refuse too, where wgpu would panic or drop the work silently.
    assert_eq!(
        device_lost(live.device.create_zeroed_buffer::<u32>(
            "zeroed",
            16,
            GpuBufferAccess::ReadWrite
        )),
        gone
    );
    assert_eq!(
        device_lost(
            live.device
                .write_typed_buffer(&live.dst, &[0u32; N as usize])
        ),
        gone
    );
    assert_eq!(
        device_lost(live.device.write_uniform(&uniform, &9u32)),
        gone
    );
    assert_eq!(
        device_lost(live.device.create_uniform("uniform2", &1u32).map(|_| ())),
        gone
    );
    let mut graph = StagedGraph::new();
    graph.dispatch(BufferDispatch::new(&ADD_ONE, N, &bindings), &[]);
    assert_eq!(
        device_lost(live.device.execute_graph(&graph).map(|_output| ())),
        gone
    );

    // The infallible form cannot return an error: it panics with GUST's text, not with wgpu's invalid-buffer one.
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        live.device
            .create_typed_buffer("probe", &[1u32, 2, 3], GpuBufferAccess::ReadWrite)
            .len()
    }));
    let payload = outcome.expect_err("create_typed_buffer panics on a lost device");
    let text = payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| {
            payload
                .downcast_ref::<&str>()
                .map(|text| (*text).to_owned())
        })
        .expect("a text payload");
    assert_eq!(text, LOST_DESTROYED_TEXT);
}

/// Destroy and read back with NO poll in between: the loss is not recorded when the call starts, so the guard at the
/// top passes. What the RTX 5090 shows (m14.devlost fix round): wgpu has already made the staging buffer invalid, so
/// `map_async` panics inside wgpu (an uncaptured validation error) before GUST's poll or map handling runs. That is the
/// documented residual gap, and this test pins it: the call must not hang, and it either panics with wgpu's
/// invalid-buffer text or (a wgpu that records the loss earlier) returns `DeviceLost`; it must never return `Ok`.
#[test]
fn a_readback_right_after_destroy_without_a_flush_is_a_wgpu_panic_or_device_lost() {
    let live = Live::new(common::device());
    live.destroy();
    assert!(
        live.device.lost().is_none(),
        "no poll since destroy, so the loss is not recorded"
    );
    let (device, dst) = (live.device.clone(), live.dst.clone());
    let outcome = bounded("read_typed_buffer", move || {
        catch_unwind(AssertUnwindSafe(|| device.read_typed_buffer(&dst))).map_err(|payload| {
            payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| {
                    payload
                        .downcast_ref::<&str>()
                        .map(|text| (*text).to_owned())
                })
                .unwrap_or_default()
        })
    });
    match outcome {
        Err(text) => {
            println!("S2: read_typed_buffer without a flush panicked: {text}");
            assert!(text.contains("is invalid"), "{text}");
        }
        Ok(read) => {
            println!("S2: read_typed_buffer without a flush returned: {read:?}");
            assert_eq!(device_lost(read), (Destroyed, String::new()));
        }
    }
}

/// A `poll_failed` site: `write_typed_buffer_timed` waits for its upload with `wait_for_submission`, whose failure on
/// the lost device (no poll since `destroy`, so nothing is recorded when the call starts) becomes `DeviceLost`.
#[test]
fn a_timed_upload_right_after_destroy_without_a_flush_is_device_lost() {
    let live = Live::new(common::device());
    live.destroy();
    assert!(
        live.device.lost().is_none(),
        "no poll since destroy, so the loss is not recorded"
    );
    let (device, dst) = (live.device.clone(), live.dst.clone());
    let timed = bounded("write_typed_buffer_timed", move || {
        device
            .write_typed_buffer_timed(&dst, &[5u32; N as usize])
            .map(|_timing| ())
    });
    println!("N3: write_typed_buffer_timed without a flush: {timed:?}");
    assert_eq!(device_lost(timed), (Destroyed, String::new()));
}

#[test]
fn an_adopted_device_without_forwarding_keeps_error_poll() {
    let options = DeviceOptions::default().with_backends(wgpu::Backends::VULKAN);
    let (adapter, device, queue) = caller_device(&options);
    let adopted = HeadlessDevice::adopt(&adapter, device.clone(), queue, options.capabilities)
        .expect("adopts");
    let live = Live::new(adopted);
    device.destroy();
    let error = live
        .dispatch()
        .expect_err("a dispatch on a lost device fails");
    assert!(matches!(error, Error::Poll(_)), "{error:?}");
    assert!(
        error
            .to_string()
            .starts_with("GPU synchronization failed: "),
        "{error}"
    );
    live.flush();
    assert!(
        live.device.lost().is_none(),
        "GUST installs no callback on an adopted device, so nothing records the loss"
    );
    assert!(matches!(live.dispatch(), Err(Error::Poll(_))));
}

#[test]
fn an_adopted_device_forwarding_its_callback_gets_device_lost_and_keeps_its_own_callback() {
    let options = DeviceOptions::default().with_backends(wgpu::Backends::VULKAN);
    let (adapter, device, queue) = caller_device(&options);
    // The caller's callback is set BEFORE `adopt`: adoption must leave it in force. It forwards through a handle that is
    // filled once the adopted device exists.
    let seen: Arc<Mutex<Vec<(wgpu::DeviceLostReason, String)>>> = Arc::default();
    let forward: Arc<OnceLock<Weak<HeadlessDevice>>> = Arc::default();
    let (record, target) = (seen.clone(), forward.clone());
    device.set_device_lost_callback(move |reason, message| {
        record
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((reason, message.clone()));
        if let Some(gust) = target.get().and_then(Weak::upgrade) {
            gust.note_device_lost(reason, message);
        }
    });
    let adopted = Arc::new(
        HeadlessDevice::adopt(&adapter, device.clone(), queue, options.capabilities)
            .expect("adopts"),
    );
    forward
        .set(Arc::downgrade(&adopted))
        .expect("the handle is filled once");
    let live = Live {
        device: adopted.clone(),
        src: Arc::new(adopted.create_typed_buffer(
            "src",
            &(0..N).collect::<Vec<_>>(),
            GpuBufferAccess::ReadWrite,
        )),
        dst: Arc::new(adopted.create_typed_buffer(
            "dst",
            &[0u32; N as usize],
            GpuBufferAccess::ReadWrite,
        )),
    };
    live.dispatch().expect("the dispatch before the loss works");
    device.destroy();

    let (reason, message) = device_lost(live.dispatch());
    assert_eq!((reason, message.as_str()), (Destroyed, ""));
    assert_eq!(live.device.lost().map(|info| info.reason), Some(Destroyed));
    live.flush();
    let events = seen
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(
        events,
        [(Destroyed, String::new())],
        "the caller's own callback ran once: GUST never replaced it"
    );
}

#[test]
fn lost_is_none_on_a_live_device_and_some_after_destroy_and_a_poll() {
    let live = Live::new(common::device());
    live.flush();
    assert!(live.device.lost().is_none());
    live.destroy();
    live.flush();
    let info = live.device.lost().expect("recorded after a poll");
    assert_eq!((info.reason, info.message.as_str()), (Destroyed, ""));
    // The first loss is kept: a later note does not change it.
    live.device
        .note_device_lost(wgpu::DeviceLostReason::Unknown, "later");
    assert_eq!(live.device.lost(), Some(info));
}

#[test]
fn a_job_that_finished_before_the_loss_still_reads_complete() {
    let live = Live::new(common::device());
    let (device, src, dst) = (live.device.clone(), live.src.clone(), live.dst.clone());
    let (before, after) = bounded("the job's wait and status", move || {
        let bindings = [
            BufferBinding::read_only(&src),
            BufferBinding::read_write(&dst),
        ];
        let job = device
            .submit_batch(&[BufferDispatch::new(&ADD_ONE, N, &bindings)])
            .expect("submits");
        job.wait().expect("completes before the loss");
        device.wgpu_device().destroy();
        let _ = device.wgpu_device().poll(wgpu::PollType::Poll);
        (device.lost().is_some(), job.status())
    });
    assert!(before, "the loss is recorded");
    assert_eq!(
        after.expect("a finished job reads Complete"),
        JobStatus::Complete
    );
}
