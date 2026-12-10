//! `capture` of a debug kernel's call (slice m15.capdbg, D240): under `GUST_DEBUG=1` most kernels are debug kernels, with
//! a hidden last buffer that a launch supplies. `capture` launches nothing, so its call check judges the call over the
//! buffers the call binds: the capture is accepted, and `run_element` replays the CPU twin over the copies. Every other
//! mistake keeps the error the batch paths give. A replay makes no GPU fault report and opens no log scope.
//!
//! The file builds with and without `GUST_DEBUG=1`, like `debug_assert.rs`, and is declared `test = false` in the
//! manifest for the same reason: it reads `GUST_DEBUG` at compile time. `Step::DebugGpu` runs it with the switch on. The
//! `if !debug_build()` branches are never run by a gate: only clippy builds the file with the switch unset, so they run
//! only by hand. The slice's builder ran them once (m15.capdbg); they are no standing switch-off evidence.

mod common;

use gust::capture::{CaptureDevice, Error as CaptureError};
use gust::{Access, Extent, LengthRule, Resource};
use gust_wgpu::{
    BufferBinding, BufferDispatch, DeviceOptions, Error, GpuBuffer, GpuBufferAccess, HeadlessDevice,
};

#[gust::gpu_module]
mod caps {
    /// Reads one element past the input for the last invocation: an index fault the checks report, with no opt-out.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn shift(
        id: SV_DispatchThreadID,
        input: StructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        out[i] = input[i + 1u32] * 2u32;
    }

    /// Logs the value each invocation starts with, then moves it on.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn logged(id: SV_DispatchThreadID, mut data: RWStructuredBuffer<uint>) {
        let i = id.x;
        gpu_log!("v {u}", data[i]);
        data[i] += 1u32;
    }
}

/// Whether this test binary was built with `GUST_DEBUG=1`.
fn debug_build() -> bool {
    option_env!("GUST_DEBUG") == Some("1")
}

const N: u32 = 16;
const SENTINEL: u32 = 999;

fn capture_device() -> HeadlessDevice {
    let device = HeadlessDevice::with_options(DeviceOptions::default().with_capture(true))
        .expect("Vulkan adapter required; this test must not silently skip");
    eprintln!("debug_capture adapter: {}", device.adapter_info().name);
    device
}

/// The input of `shift`: element `i` holds `3 i + 1`.
fn input_values() -> Vec<u32> {
    (0..N).map(|i| 3 * i + 1).collect()
}

fn input(device: &HeadlessDevice) -> GpuBuffer<u32> {
    device.create_typed_buffer("input", &input_values(), GpuBufferAccess::ReadOnly)
}

fn output(device: &HeadlessDevice, len: u32) -> GpuBuffer<u32> {
    device.create_typed_buffer(
        "out",
        &vec![SENTINEL; len as usize],
        GpuBufferAccess::ReadWrite,
    )
}

/// The work done on the device's pool and report list so far, to compare before and after a capture.
fn footprint(device: &HeadlessDevice) -> (u64, usize, usize) {
    let stats = device.buffer_pool_stats();
    (
        stats.hits + stats.misses,
        stats.outstanding,
        device.take_debug_launches().len(),
    )
}

#[test]
fn the_switch_decides_whether_the_kernels_are_debug_kernels() {
    // Under the switch both kernels carry a hidden buffer; without it neither does. This is what the other tests of
    // this file stand on, and what makes the unset run a run of plain kernels.
    assert_eq!(caps::shift::DESCRIPTOR.debug.is_some(), debug_build());
    assert_eq!(caps::logged::DESCRIPTOR.debug.is_some(), debug_build());
    assert_eq!(
        !caps::logged::DESCRIPTOR.debug_logs.is_empty(),
        debug_build()
    );
}

#[test]
fn capture_of_a_checked_kernel_succeeds_and_run_element_gives_the_right_values() {
    let device = capture_device();
    let (input, out) = (input(&device), output(&device, N));
    let _ = device.take_debug_launches();
    let before = footprint(&device);

    let call = caps::shift::call(N, &input, &out);
    let captured = caps::shift::capture(&device, &call)
        .expect("a debug kernel's call is captured: the hidden buffer is not the call's");
    assert_eq!(captured.extent(), Extent::linear(N));

    // An element in bounds: its output is the doubled neighbour, and no other element is touched.
    captured.run_element([5, 0, 0]).unwrap();
    let copy = captured.buffer::<u32>("out").unwrap().read();
    for (i, value) in copy.iter().enumerate() {
        let want = if i == 5 {
            2 * input_values()[6]
        } else {
            SENTINEL
        };
        assert_eq!(*value, want, "element {i}");
    }
    assert_eq!(
        captured.buffer::<u32>("input").unwrap().read(),
        input_values()
    );

    // No lease, no report, no dispatch: the pool and the report list are as they were.
    assert_eq!(footprint(&device), before);
    assert!(device.take_debug_reports().is_empty());
}

#[test]
fn run_element_of_a_faulting_element_unwinds_like_the_twin_and_the_next_replay_is_clean() {
    let device = capture_device();
    let (input, out) = (input(&device), output(&device, N));
    let call = caps::shift::call(N, &input, &out);
    let captured = caps::shift::capture(&device, &call).unwrap();

    // The last element reads past the input: the CPU twin panics, and the panic unwinds through `run_element` (a
    // debugger breaks there). The replay reports nothing: it is not a GPU fault report.
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = captured.run_element([N - 1, 0, 0]);
    }));
    let payload = outcome.expect_err("the element faults on the CPU twin");
    let message = payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| {
            payload
                .downcast_ref::<&str>()
                .map(|text| (*text).to_owned())
        })
        .unwrap_or_default();
    assert!(message.contains("index out of bounds"), "{message}");
    assert!(device.take_debug_reports().is_empty());

    // Each replay starts from the captured values, so the unwind leaves nothing behind.
    captured.run_element([2, 0, 0]).unwrap();
    let copy = captured.buffer::<u32>("out").unwrap().read();
    assert_eq!(copy[2], 2 * input_values()[3]);
    assert_eq!(copy[N as usize - 1], SENTINEL);
}

#[test]
fn a_fault_the_gpu_reported_is_replayed_without_a_report_of_the_replay() {
    let device = capture_device();
    let (input, out) = (input(&device), output(&device, N));
    let call = caps::shift::call(N, &input, &out);
    let captured = caps::shift::capture(&device, &call).unwrap();
    assert!(
        device.take_debug_reports().is_empty(),
        "the capture made none"
    );

    // The GPU launch of the same call is the one that reports (a batch leases the hidden buffer).
    let bindings = [
        BufferBinding::read_only(&input),
        BufferBinding::read_write(&out),
    ];
    device
        .submit_batch(&[BufferDispatch::new(&caps::shift::DESCRIPTOR, N, &bindings)])
        .unwrap()
        .wait()
        .unwrap();
    let reports = device.take_debug_reports();
    if debug_build() {
        assert_eq!(reports.len(), 1, "{reports:?}");
        assert_eq!(reports[0].faults[0].element, [N - 1, 0, 0]);
    } else {
        assert!(reports.is_empty(), "{reports:?}");
    }

    // The replay of that element adds no report.
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = captured.run_element([N - 1, 0, 0]);
    }));
    assert!(device.take_debug_reports().is_empty());
}

#[test]
fn capture_and_run_element_work_on_a_gpu_log_kernel_and_open_no_log_scope() {
    let device = capture_device();
    let data = device.create_typed_buffer(
        "data",
        &(0..N).map(|i| i * 10).collect::<Vec<u32>>(),
        GpuBufferAccess::ReadWrite,
    );
    let _ = device.take_debug_launches();
    let before = footprint(&device);

    let call = caps::logged::call(N, &data);
    let captured = caps::logged::capture(&device, &call).expect("a gpu_log! kernel is captured");
    captured.run_element([3, 0, 0]).unwrap();
    let copy = captured.buffer::<u32>("data").unwrap().read();
    for (i, value) in copy.iter().enumerate() {
        let start = i as u32 * 10;
        assert_eq!(
            *value,
            if i == 3 { start + 1 } else { start },
            "element {i}"
        );
    }
    captured.run_until([4, 0, 0]).unwrap();
    let copy = captured.buffer::<u32>("data").unwrap().read();
    assert_eq!(copy[..5], [1, 11, 21, 31, 41]);

    // The replay makes no report and leaves the pool and launch list as they were. That it opens no log scope rests on
    // the generated `__gust_replay`, which never calls `cpu::log_scope`: the replay's private `CpuDevice` is out of
    // reach here, so this test does not assert the scope itself.
    assert_eq!(footprint(&device), before);
    assert!(device.take_debug_reports().is_empty());
}

/// The error of `check_call` for `bindings` of `shift`, and the error the batch path gives the same bindings.
fn both_errors(device: &HeadlessDevice, bindings: &[BufferBinding<'_>]) -> (Error, Error) {
    let extent = Extent::linear(N);
    let capture = device
        .check_call(&caps::shift::DESCRIPTOR, extent, bindings)
        .expect_err("the capture refuses the call");
    let batch = device
        .submit_batch(&[BufferDispatch::new_extent(
            &caps::shift::DESCRIPTOR,
            extent,
            bindings,
        )])
        .map(|_job| ())
        .expect_err("the batch refuses the call");
    (capture, batch)
}

/// The same error, down to its text.
fn same_error(capture: &Error, batch: &Error) {
    assert_eq!(
        std::mem::discriminant(capture),
        std::mem::discriminant(batch),
        "{capture:?} against {batch:?}"
    );
    assert_eq!(capture.to_string(), batch.to_string());
}

#[test]
fn a_wrong_kind_gives_the_error_the_batch_gives() {
    let device = capture_device();
    let out = output(&device, N);
    let knob = device
        .create_uniform("knob", &gust::math::Vec4::splat(0.0))
        .unwrap();
    // A uniform where the storage buffer `input` goes.
    let bindings = [
        knob.bind(Access::ReadOnly, LengthRule::Independent),
        BufferBinding::read_write(&out),
    ];
    let (capture, batch) = both_errors(&device, &bindings);
    assert!(matches!(capture, Error::BindingKind { .. }), "{capture:?}");
    same_error(&capture, &batch);
}

#[test]
fn a_wrong_length_gives_the_error_the_batch_gives() {
    let device = capture_device();
    let input = input(&device);
    let long = output(&device, N + 1);
    let bindings = [
        BufferBinding::read_only(&input),
        BufferBinding::read_write(&long),
    ];
    let (capture, batch) = both_errors(&device, &bindings);
    assert!(matches!(capture, Error::BufferLength { .. }), "{capture:?}");
    same_error(&capture, &batch);

    // Through the generated `capture` too: the call's error, whole.
    match caps::shift::capture(&device, &caps::shift::call(N, &input, &long)) {
        Err(CaptureError::Call(error @ Error::BufferLength { .. })) => {
            same_error(&error, &batch);
        }
        other => panic!("expected the dispatch's length error, got {other:?}"),
    }
}

#[test]
fn a_wrong_access_gives_the_error_the_batch_gives() {
    let device = capture_device();
    let (input, out) = (input(&device), output(&device, N));
    // A read-write binding of the read-only parameter.
    let bindings = [
        BufferBinding::read_write(&input),
        BufferBinding::read_write(&out),
    ];
    let (capture, batch) = both_errors(&device, &bindings);
    assert!(
        matches!(capture, Error::BindingAccess { .. }),
        "{capture:?}"
    );
    same_error(&capture, &batch);

    // A buffer that was created read-only, bound where the kernel writes.
    let frozen = device.create_typed_buffer(
        "frozen",
        &vec![SENTINEL; N as usize],
        GpuBufferAccess::ReadOnly,
    );
    let bindings = [
        BufferBinding::read_only(&input),
        BufferBinding::read_write(&frozen),
    ];
    let (capture, batch) = both_errors(&device, &bindings);
    assert!(
        matches!(capture, Error::PersistentBufferAccess { .. }),
        "{capture:?}"
    );
    same_error(&capture, &batch);

    // Through the generated `capture`, the same.
    match caps::shift::capture(&device, &caps::shift::call(N, &input, &frozen)) {
        Err(CaptureError::Call(error @ Error::PersistentBufferAccess { .. })) => {
            same_error(&error, &batch);
        }
        other => panic!("expected the dispatch's access error, got {other:?}"),
    }
}

#[test]
fn a_buffer_from_another_device_gives_the_error_the_batch_gives() {
    let device = capture_device();
    let other = common::device();
    let input = input(&device);
    let foreign = output(&other, N);
    let bindings = [
        BufferBinding::read_only(&input),
        BufferBinding::read_write(&foreign),
    ];
    let (capture, batch) = both_errors(&device, &bindings);
    assert!(
        matches!(capture, Error::ForeignPersistentBuffer),
        "{capture:?}"
    );
    same_error(&capture, &batch);
}

#[test]
fn a_wrong_count_is_the_captures_binding_count_error() {
    let device = capture_device();
    let (input, out) = (input(&device), output(&device, N));
    let spare = output(&device, N);
    // One binding short of the call's own two: `BindingCount` for the capture and for the batch, with the same counts
    // and the same text (m15.dbgbind: the batch used to give `DebugPath` here, because its own hidden binding made it
    // exactly one short of the kernel's three).
    let short = [BufferBinding::read_only(&input)];
    let (capture, batch) = both_errors(&device, &short);
    assert!(
        matches!(
            capture,
            Error::BindingCount {
                expected: 2,
                actual: 1
            }
        ),
        "{capture:?}"
    );
    same_error(&capture, &batch);
    // One too many, which a hidden binding must not absorb: `BindingCount`, as it is for a batch.
    let long = [
        BufferBinding::read_only(&input),
        BufferBinding::read_write(&out),
        BufferBinding::read_write(&spare),
    ];
    let (capture, batch) = both_errors(&device, &long);
    assert!(matches!(capture, Error::BindingCount { .. }), "{capture:?}");
    // The batch judges the caller's own count too (m15.dbgbind), so the counts and the texts are the capture's.
    assert!(matches!(batch, Error::BindingCount { .. }), "{batch:?}");
    same_error(&capture, &batch);
    // No binding at all: `BindingCount` for both, and never the `DebugPath` refusal of the other launch paths.
    let none: [BufferBinding<'_>; 0] = [];
    let (capture, batch) = both_errors(&device, &none);
    assert!(matches!(capture, Error::BindingCount { .. }), "{capture:?}");
    assert!(matches!(batch, Error::BindingCount { .. }), "{batch:?}");
    same_error(&capture, &batch);
}

/// m15.dbgbind: the batch judges a debug dispatch's count in its own turn. A later dispatch one binding short does not
/// pre-empt the error of an earlier one (a buffer of the wrong length), as without the switch.
#[test]
fn an_earlier_dispatchs_error_comes_before_a_later_debug_dispatch_one_binding_short() {
    let device = capture_device();
    let (input, out) = (input(&device), output(&device, N));
    let long = output(&device, N + 1);
    let first = [
        BufferBinding::read_only(&input),
        BufferBinding::read_write(&long),
    ];
    let short = [BufferBinding::read_only(&input)];
    let extent = Extent::linear(N);
    let error = device
        .submit_batch(&[
            BufferDispatch::new_extent(&caps::shift::DESCRIPTOR, extent, &first),
            BufferDispatch::new_extent(&caps::shift::DESCRIPTOR, extent, &short),
        ])
        .map(|_job| ())
        .expect_err("the batch refuses the first dispatch");
    assert!(matches!(error, Error::BufferLength { .. }), "{error:?}");
    // The second dispatch alone gives its own count error, over the caller's two parameters.
    let good = [
        BufferBinding::read_only(&input),
        BufferBinding::read_write(&out),
    ];
    let error = device
        .submit_batch(&[
            BufferDispatch::new_extent(&caps::shift::DESCRIPTOR, extent, &good),
            BufferDispatch::new_extent(&caps::shift::DESCRIPTOR, extent, &short),
        ])
        .map(|_job| ())
        .expect_err("the batch refuses the second dispatch");
    assert!(
        matches!(
            error,
            Error::BindingCount {
                expected: 2,
                actual: 1
            }
        ),
        "{error:?}"
    );
}

#[test]
fn a_refused_capture_leaves_no_lease_and_no_report() {
    let device = capture_device();
    let input = input(&device);
    let long = output(&device, N + 1);
    let _ = device.take_debug_launches();
    let before = footprint(&device);
    assert!(caps::shift::capture(&device, &caps::shift::call(N, &input, &long)).is_err());
    assert_eq!(footprint(&device), before);
    assert!(device.take_debug_reports().is_empty());
}
