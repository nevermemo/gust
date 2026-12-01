//! `gpu_assert!` on a real device (slice m14.g3a1, D240): a failing assert reports its exact source site and the
//! element that failed it, a passing assert reports nothing, the kernel runs on after a failure (record, then run
//! unchanged), and the CPU twin of a failing element panics like `assert!`.
//!
//! The file builds with and without `GUST_DEBUG=1`. Without it the asserts emit nothing (the descriptor has no debug
//! facts and no report is made) and the tests check exactly that; the evidence of the debug build is the run with
//! `GUST_DEBUG=1` in the environment of `cargo test` (it needs debug assertions, the dev and test profiles' default).
//!
//! The manifest declares the file `test = false` (so a plain `cargo test -p gust-compute-wgpu` never builds it with the
//! variable unset): run it with `GUST_DEBUG=1 cargo test -p gust-compute-wgpu --test debug_assert`, as the Gpu suite
//! does. The switch-off branches stay for a hand run without the variable, and the switch-off contract is pinned by the
//! macro's own tests (a kernel with the assert is byte for byte the kernel without it) and by the unchanged goldens,
//! content keys and record fixtures.

mod common;

use gust::Extent;
use gust::cpu::CpuDevice;
use gust_wgpu::{BufferBinding, BufferDispatch, Error, GpuBufferAccess, HeadlessDevice};

#[gust::gpu_module]
mod assertions {
    /// Copies `input + 1` to `out`, asserting each input is below 100.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn below_hundred(
        id: SV_DispatchThreadID,
        input: StructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        gpu_assert!(input[i] < 100u32);
        out[i] = input[i] + 1u32;
    }

    /// The same copy, asserting each input is below 1000.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn below_thousand(
        id: SV_DispatchThreadID,
        input: StructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        gpu_assert!(input[i] < 1000u32);
        out[i] = input[i] + 1u32;
    }

    /// The same copy over a two-dimensional launch of width 4, asserting each input is below 50.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn below_fifty_2d(
        id: SV_DispatchThreadID,
        input: StructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let i = id.y * 4u32 + id.x;
        gpu_assert!(input[i] < 50u32);
        out[i] = input[i] + 1u32;
    }
}

/// Whether this test binary was built with `GUST_DEBUG=1`.
fn debug_build() -> bool {
    option_env!("GUST_DEBUG") == Some("1")
}

const COUNT: u32 = 16;
/// The inputs that break the bound of `below_hundred`.
const FAILING: [u32; 2] = [5, 11];

fn input_values() -> Vec<u32> {
    (0..COUNT)
        .map(|i| match i {
            5 => 500,
            11 => 900,
            other => other,
        })
        .collect()
}

/// Runs `kernel` over `values` as one dispatch and returns what it wrote, with the device's debug reports.
fn run(
    device: &HeadlessDevice,
    kernel: &gust::KernelDescriptor,
    values: &[u32],
) -> (Vec<u32>, Vec<gust::debug::DebugReport>) {
    let input = device.create_typed_buffer("assert input", values, GpuBufferAccess::ReadOnly);
    let out = device.create_typed_buffer(
        "assert out",
        &vec![0u32; values.len()],
        GpuBufferAccess::ReadWrite,
    );
    let bindings = [
        BufferBinding::read_only(&input),
        BufferBinding::read_write(&out),
    ];
    device
        .submit_batch(&[BufferDispatch::new(kernel, values.len() as u32, &bindings)])
        .unwrap()
        .wait()
        .unwrap();
    (
        device.read_typed_buffer(&out).unwrap(),
        device.take_debug_reports(),
    )
}

/// The line and column (counted from 1) of the first `needle` in this file, so that the expected site is read from
/// the source and not from the macro.
fn position_of(needle: &str) -> (u32, u32) {
    let source = include_str!("debug_assert.rs");
    let at = source.find(needle).expect("the needle is in this file");
    let line = source[..at].matches('\n').count() as u32 + 1;
    let column = (at - source[..at].rfind('\n').map_or(0, |newline| newline + 1)) as u32 + 1;
    (line, column)
}

#[test]
fn a_failing_assert_reports_its_site_and_element() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let values = input_values();
    let (written, reports) = run(&device, &assertions::below_hundred::DESCRIPTOR, &values);
    // Record, then run unchanged: the invocations that failed the assert still wrote their output.
    let expected: Vec<u32> = values.iter().map(|value| value + 1).collect();
    assert_eq!(
        written, expected,
        "the kernel runs on after a failed assert"
    );
    if !debug_build() {
        assert!(assertions::below_hundred::DESCRIPTOR.debug.is_none());
        assert!(reports.is_empty(), "no debug build, no report: {reports:?}");
        eprintln!("debug_assert: GUST_DEBUG is not set, the assert emitted nothing (switch off)");
        return;
    }
    let info = assertions::below_hundred::DESCRIPTOR
        .debug
        .expect("a GUST_DEBUG=1 kernel carries its debug facts");
    assert_eq!(info.sites.len(), 1);
    assert_eq!(
        assertions::below_hundred::DESCRIPTOR
            .parameters
            .last()
            .map(|parameter| parameter.name),
        Some("__gust_debug"),
        "the hidden buffer is the last parameter"
    );
    assert_eq!(reports.len(), 1, "one dispatch, one report");
    let report = &reports[0];
    eprintln!("debug_assert report:\n{report}");
    assert_eq!(report.attempts, FAILING.len() as u32);
    let elements: Vec<[u32; 3]> = report.faults.iter().map(|fault| fault.element).collect();
    assert_eq!(elements, FAILING.map(|element| [element, 0, 0]));
    let (line, column) = position_of("gpu_assert!(input[i] < 100u32);");
    for fault in &report.faults {
        assert_eq!((fault.site.line, fault.site.column), (line, column));
        assert!(
            fault.site.file == "crates/gust-wgpu/tests/debug_assert.rs",
            "file {:?}",
            fault.site.file
        );
        assert_eq!(fault.site.text.replace(' ', ""), "input[i]<100u32");
        assert!(fault.to_string().contains("GUST-R0003"));
    }
}

#[test]
fn a_passing_assert_reports_nothing() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let values = input_values();
    let (written, reports) = run(&device, &assertions::below_thousand::DESCRIPTOR, &values);
    let expected: Vec<u32> = values.iter().map(|value| value + 1).collect();
    assert_eq!(written, expected);
    if debug_build() {
        assert_eq!(reports.len(), 1, "a debug dispatch always makes its report");
        assert!(reports[0].is_clean(), "{}", reports[0]);
        assert!(reports[0].faults.is_empty());
    } else {
        assert!(reports.is_empty());
    }
}

#[test]
fn the_cpu_twin_panics_on_a_failing_element_like_assert() {
    let values = input_values();
    let twin = |kernel_below: u32| {
        let cpu = CpuDevice::new();
        let input = cpu.buffer(&values);
        let out = cpu.buffer(&vec![0u32; values.len()]);
        if kernel_below == 100 {
            assertions::below_hundred::dispatch(&cpu, COUNT, &input, &out).unwrap();
        } else {
            assertions::below_thousand::dispatch(&cpu, COUNT, &input, &out).unwrap();
        }
        out.read()
    };
    let failing = std::panic::catch_unwind(|| twin(100));
    assert!(failing.is_err(), "the twin of a failing assert panics");
    let passing = twin(1000);
    let expected: Vec<u32> = values.iter().map(|value| value + 1).collect();
    assert_eq!(passing, expected);
}

/// Runs `kernel` over `values` laid out as `extent`, as one dispatch, and returns what it wrote and the reports.
fn run_extent(
    device: &HeadlessDevice,
    kernel: &gust::KernelDescriptor,
    extent: Extent,
    values: &[u32],
) -> (Vec<u32>, Vec<gust::debug::DebugReport>) {
    let input = device.create_typed_buffer("assert input", values, GpuBufferAccess::ReadOnly);
    let out = device.create_typed_buffer(
        "assert out",
        &vec![0u32; values.len()],
        GpuBufferAccess::ReadWrite,
    );
    let bindings = [
        BufferBinding::read_only(&input),
        BufferBinding::read_write(&out),
    ];
    device
        .submit_batch(&[BufferDispatch::new_extent(kernel, extent, &bindings)])
        .unwrap()
        .wait()
        .unwrap();
    (
        device.read_typed_buffer(&out).unwrap(),
        device.take_debug_reports(),
    )
}

#[test]
fn more_failures_than_the_buffer_holds_are_counted_and_the_rest_not_recorded() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    // Forty elements all break the bound; the buffer holds sixteen records.
    let values = vec![500u32; 40];
    let (written, reports) = run(&device, &assertions::below_hundred::DESCRIPTOR, &values);
    assert_eq!(
        written,
        vec![501u32; 40],
        "the kernel runs on after the failures"
    );
    if !debug_build() {
        assert!(reports.is_empty());
        return;
    }
    assert_eq!(reports.len(), 1);
    let report = &reports[0];
    eprintln!("debug_assert overflow report:\n{report}");
    assert_eq!(report.attempts, 40);
    assert_eq!(report.faults.len(), gust::debug::FAULT_CAPACITY as usize);
    let mut elements: Vec<u32> = report.faults.iter().map(|fault| fault.element[0]).collect();
    elements.dedup();
    assert_eq!(elements.len(), 16, "sixteen distinct elements are recorded");
    assert!(elements.iter().all(|element| *element < 40));
    assert!(
        report.to_string().contains("(24 more not recorded)"),
        "{report}"
    );
}

#[test]
fn a_two_dimensional_launch_reports_x_and_y() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    // A 4 by 3 launch; the elements (2, 1) and (1, 2) are 6 and 9 in row-major order.
    let values: Vec<u32> = (0..12u32)
        .map(|i| if i == 6 || i == 9 { 99 } else { i })
        .collect();
    let (written, reports) = run_extent(
        &device,
        &assertions::below_fifty_2d::DESCRIPTOR,
        Extent::new(4, 3, 1),
        &values,
    );
    let expected: Vec<u32> = values.iter().map(|value| value + 1).collect();
    assert_eq!(written, expected);
    if !debug_build() {
        assert!(reports.is_empty());
        return;
    }
    assert_eq!(reports.len(), 1);
    let report = &reports[0];
    eprintln!("debug_assert 2-D report:\n{report}");
    assert_eq!(report.attempts, 2);
    let elements: Vec<[u32; 3]> = report.faults.iter().map(|fault| fault.element).collect();
    assert_eq!(elements, [[1, 2, 0], [2, 1, 0]]);
    let (line, column) = position_of("gpu_assert!(input[i] < 50u32);");
    assert!(report.faults.iter().all(|fault| {
        fault.site.line == line
            && fault.site.column == column
            && fault.site.file == "crates/gust-wgpu/tests/debug_assert.rs"
    }));
}

#[test]
fn a_debug_kernel_runs_as_a_single_dispatch_only() {
    let device = common::device();
    let values = input_values();
    let input = device.create_typed_buffer("assert input", &values, GpuBufferAccess::ReadOnly);
    let out = device.create_typed_buffer(
        "assert out",
        &vec![0u32; values.len()],
        GpuBufferAccess::ReadWrite,
    );
    let bindings = [
        BufferBinding::read_only(&input),
        BufferBinding::read_write(&out),
    ];
    let kernel = &assertions::below_thousand::DESCRIPTOR;
    let dispatch = BufferDispatch::new(kernel, COUNT, &bindings);
    let two = device.submit_batch(&[dispatch, dispatch]);
    if !debug_build() {
        // Without the switch the kernel is an ordinary one and a batch of two is not a debug batch (its own rules apply).
        drop(two);
        return;
    }
    assert!(
        matches!(two.err(), Some(Error::DebugBatch { dispatches: 2 })),
        "two dispatches"
    );
}

#[test]
fn the_launch_paths_that_cannot_bind_the_debug_buffer_name_it() {
    let device = common::device();
    let values = input_values();
    let input = device.create_typed_buffer("assert input", &values, GpuBufferAccess::ReadOnly);
    let out = device.create_typed_buffer(
        "assert out",
        &vec![0u32; values.len()],
        GpuBufferAccess::ReadWrite,
    );
    let bindings = [
        BufferBinding::read_only(&input),
        BufferBinding::read_write(&out),
    ];
    let dispatch = BufferDispatch::new(&assertions::below_thousand::DESCRIPTOR, COUNT, &bindings);
    let timed = device.dispatch_batch_timed(&[dispatch]);
    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let encoded = device.encode_batch(&mut encoder, &[dispatch]);
    if !debug_build() {
        assert!(timed.is_ok());
        assert!(encoded.is_ok());
        return;
    }
    assert!(
        matches!(timed.err(), Some(Error::DebugPath { .. })),
        "dispatch_batch_timed"
    );
    assert!(
        matches!(encoded.err(), Some(Error::DebugPath { .. })),
        "encode_batch"
    );
}
