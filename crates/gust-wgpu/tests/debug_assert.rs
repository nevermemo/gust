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

use gust::cpu::CpuDevice;
use gust::{DoubleBuffer, Extent};
use gust_wgpu::{
    BufferBinding, BufferDispatch, DebugLaunch, EncodedRead, Error, GpuBuffer, GpuBufferAccess,
    GpuVec, HeadlessDevice, PairedBatch, PendingRead, PreparedBatch, RenderUse, StagedGraph,
    WgpuJob,
};

#[gust::gpu_module]
mod assertions {
    /// Copies `input + 1` to `out`, with no assert and `debug = "off"` (a kernel with no hidden buffer, even with the
    /// switch on: its indexes get no automatic checks).
    #[kernel(workgroup_size(1, 1, 1), debug = "off")]
    pub fn add_one(
        id: SV_DispatchThreadID,
        input: StructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        out[i] = input[i] + 1u32;
    }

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

    /// Moves each element between the low half and the high half of the range of a thousand, asserting that it starts
    /// low: run again and again over one buffer, it passes, fails for every element, passes, and so on.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn flip(id: SV_DispatchThreadID, mut data: RWStructuredBuffer<uint>) {
        let i = id.x;
        gpu_assert!(data[i] < 100u32);
        data[i] = (data[i] + 500u32) % 1000u32;
    }

    /// Copies `input + 1` to `out` and logs each input: a debug kernel whose reports hold log lines and no fault.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn log_only(
        id: SV_DispatchThreadID,
        input: StructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        gpu_log!("in {u}", input[i]);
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
    // A checkout with `core.autocrlf` has CRLF line ends; the needles use LF.
    let source = include_str!("debug_assert.rs").replace("\r\n", "\n");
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
    // The assert and the three indexed accesses of the body (one of them inside the assert) are the sites.
    assert_eq!(info.sites.len(), 4);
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
        report
            .to_string()
            .contains("GUST-R0005 faults dropped: 24 (capacity 16)"),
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

/// An input buffer and `outs` output buffers of the length of `values`, for a batch that writes each output.
fn buffers(
    device: &HeadlessDevice,
    values: &[u32],
    outs: usize,
) -> (GpuBuffer<u32>, Vec<GpuBuffer<u32>>) {
    let input = device.create_typed_buffer("assert input", values, GpuBufferAccess::ReadOnly);
    let outs = (0..outs)
        .map(|_| {
            device.create_typed_buffer(
                "assert out",
                &vec![0u32; values.len()],
                GpuBufferAccess::ReadWrite,
            )
        })
        .collect();
    (input, outs)
}

/// The bindings of a dispatch of the kernels above: `input` read, `out` written.
fn pair<'a>(input: &'a GpuBuffer<u32>, out: &'a GpuBuffer<u32>) -> [BufferBinding<'a>; 2] {
    [
        BufferBinding::read_only(input),
        BufferBinding::read_write(out),
    ]
}

/// Checks that `launch` is the report of `kernel` at `dispatch` of `batch`, that it failed at exactly `elements` (in
/// the report's order), and that every failure names the assert whose text starts at `needle` in this file.
fn check_launch(
    launch: &DebugLaunch,
    (batch, dispatch): (u64, usize),
    kernel: &str,
    elements: &[[u32; 3]],
    needle: &str,
) {
    assert_eq!(
        (launch.batch, launch.dispatch),
        (batch, dispatch),
        "{launch}"
    );
    assert!(launch.report.kernel.ends_with(kernel), "{launch}");
    assert_eq!(launch.report.attempts, elements.len() as u32, "{launch}");
    let found: Vec<[u32; 3]> = launch
        .report
        .faults
        .iter()
        .map(|fault| fault.element)
        .collect();
    assert_eq!(found, elements, "{launch}");
    let (line, column) = position_of(needle);
    for fault in &launch.report.faults {
        assert_eq!((fault.site.line, fault.site.column), (line, column));
        assert_eq!(fault.site.file, "crates/gust-wgpu/tests/debug_assert.rs");
        assert!(fault.to_string().contains("GUST-R0003"));
    }
}

/// Three dispatches of debug kernels in one `submit_batch`: the middle one fails for some elements, the others pass.
/// Each has a buffer of its own, so the report of the middle one is its alone, with its dispatch index.
#[test]
fn a_batch_of_three_debug_dispatches_reports_the_failing_middle_one() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let values = input_values();
    let (input, outs) = buffers(&device, &values, 3);
    let kernels = [
        &assertions::below_thousand::DESCRIPTOR,
        &assertions::below_hundred::DESCRIPTOR,
        &assertions::below_thousand::DESCRIPTOR,
    ];
    let bindings: Vec<_> = outs.iter().map(|out| pair(&input, out)).collect();
    let batch: Vec<_> = kernels
        .iter()
        .zip(&bindings)
        .map(|(kernel, bindings)| BufferDispatch::new(kernel, COUNT, bindings))
        .collect();
    device.submit_batch(&batch).unwrap().wait().unwrap();
    let expected: Vec<u32> = values.iter().map(|value| value + 1).collect();
    for out in &outs {
        assert_eq!(device.read_typed_buffer(out).unwrap(), expected);
    }
    let launches = device.take_debug_launches();
    if !debug_build() {
        assert!(
            launches.is_empty(),
            "no debug build, no report: {launches:?}"
        );
        return;
    }
    assert_eq!(launches.len(), 3, "one report per debug dispatch");
    for launch in &launches {
        eprintln!("debug_assert batch report: {launch}");
    }
    check_launch(
        &launches[1],
        (0, 1),
        "below_hundred",
        &[[5, 0, 0], [11, 0, 0]],
        "gpu_assert!(input[i] < 100u32);",
    );
    for (launch, dispatch) in [(&launches[0], 0), (&launches[2], 2)] {
        assert_eq!((launch.batch, launch.dispatch), (0, dispatch));
        assert!(launch.report.is_clean(), "{launch}");
        assert!(launch.report.kernel.ends_with("below_thousand"));
    }
    assert!(
        device.take_debug_launches().is_empty(),
        "taking empties the list"
    );
}

/// Two debug kernels that both fail in ONE `encode_batch` call (after a plain kernel), then a pass of the caller's and a
/// second `encode_batch` with a clean debug kernel, all in one encoder and one submission: nothing is submitted or read
/// before the jobs are waited for, and each job reports its own batch.
#[test]
fn encode_batch_reports_two_failing_debug_kernels_after_the_jobs_wait() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let first_values = input_values();
    let second_values: Vec<u32> = (0..COUNT)
        .map(|i| if i == 3 || i == 13 { 70 } else { i })
        .collect();
    let (first_input, first_outs) = buffers(&device, &first_values, 3);
    let (second_input, second_outs) = buffers(&device, &second_values, 1);
    let plain = pair(&first_input, &first_outs[0]);
    let hundred = pair(&first_input, &first_outs[1]);
    let thousand = pair(&first_input, &first_outs[2]);
    let fifty = pair(&second_input, &second_outs[0]);
    let scratch = device.wgpu_device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("assert scratch"),
        size: 256,
        usage: wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let before = device.gust_submissions();
    let first = device
        .encode_batch(
            &mut encoder,
            &[
                BufferDispatch::new(&assertions::add_one::DESCRIPTOR, COUNT, &plain),
                BufferDispatch::new(&assertions::below_hundred::DESCRIPTOR, COUNT, &hundred),
                BufferDispatch::new_extent(
                    &assertions::below_fifty_2d::DESCRIPTOR,
                    Extent::new(4, 4, 1),
                    &fifty,
                ),
            ],
        )
        .unwrap();
    encoder.clear_buffer(&scratch, 0, None);
    let second = device
        .encode_batch(
            &mut encoder,
            &[BufferDispatch::new(
                &assertions::below_thousand::DESCRIPTOR,
                COUNT,
                &thousand,
            )],
        )
        .unwrap();
    assert_eq!(
        device.gust_submissions(),
        before,
        "encoding submits nothing"
    );
    assert!(
        device.take_debug_launches().is_empty(),
        "nothing is read before a wait"
    );
    let index = device.wgpu_queue().submit([encoder.finish()]);
    let (first, second) = (first.submitted(&index), second.submitted(&index));
    // The second job waits first: the reports come in the order of the waits, and carry the batch numbers of the
    // order of the `encode_batch` calls.
    second.wait().unwrap();
    first.wait().unwrap();
    first.wait().unwrap();
    let expected: Vec<u32> = first_values.iter().map(|value| value + 1).collect();
    assert_eq!(device.read_typed_buffer(&first_outs[0]).unwrap(), expected);
    assert_eq!(device.read_typed_buffer(&first_outs[1]).unwrap(), expected);
    let launches = device.take_debug_launches();
    if !debug_build() {
        assert!(
            launches.is_empty(),
            "no debug build, no report: {launches:?}"
        );
        return;
    }
    assert_eq!(
        launches.len(),
        3,
        "a second wait on a job reads nothing again"
    );
    for launch in &launches {
        eprintln!("debug_assert encode report: {launch}");
    }
    // The order is the order of the reads: the second job was waited for first.
    assert_eq!((launches[0].batch, launches[0].dispatch), (1, 0));
    assert!(launches[0].report.is_clean(), "{}", launches[0]);
    check_launch(
        &launches[1],
        (0, 1),
        "below_hundred",
        &[[5, 0, 0], [11, 0, 0]],
        "gpu_assert!(input[i] < 100u32);",
    );
    check_launch(
        &launches[2],
        (0, 2),
        "below_fifty_2d",
        &[[1, 3, 0], [3, 0, 0]],
        "gpu_assert!(input[i] < 50u32);",
    );
}

/// A frame loop: every frame encodes a batch with a debug kernel, submits it and waits, and the failures change from
/// frame to frame (two, none, then two others). Nothing carries over, and the batch numbers count the frames.
#[test]
fn a_frame_loop_reports_the_failures_of_each_frame_only() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let frames: [&[(usize, u32)]; 3] = [&[(5, 500), (11, 900)], &[], &[(2, 400), (15, 100)]];
    let expected_elements: [&[[u32; 3]]; 3] =
        [&[[5, 0, 0], [11, 0, 0]], &[], &[[2, 0, 0], [15, 0, 0]]];
    let outstanding = device.buffer_pool_stats().outstanding;
    let mut hits = device.buffer_pool_stats().hits;
    let mut misses = device.buffer_pool_stats().misses;
    let mut retired = device.buffer_pool_stats().retired;
    for (frame, (changes, expected)) in frames.iter().zip(expected_elements).enumerate() {
        let mut values: Vec<u32> = (0..COUNT).collect();
        for (at, value) in *changes {
            values[*at] = *value;
        }
        let (input, outs) = buffers(&device, &values, 1);
        let bindings = pair(&input, &outs[0]);
        let mut encoder = device
            .wgpu_device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let job = device
            .encode_batch(
                &mut encoder,
                &[BufferDispatch::new(
                    &assertions::below_hundred::DESCRIPTOR,
                    COUNT,
                    &bindings,
                )],
            )
            .unwrap();
        let index = device.wgpu_queue().submit([encoder.finish()]);
        job.submitted(&index).wait().unwrap();
        let launches = device.take_debug_launches();
        if !debug_build() {
            assert!(launches.is_empty());
            continue;
        }
        // The frame's debug buffer went back to the pool. From frame 1 on the pool made no new buffer (`misses`
        // unchanged: the debug lease and the readback buffer were both recycled) and retired none, and it served at
        // least one hit. The clean middle frame therefore shows that a recycled debug buffer is cleared again.
        let stats = device.buffer_pool_stats();
        assert_eq!(stats.outstanding, outstanding, "frame {frame}");
        if frame > 0 {
            assert!(stats.hits > hits, "frame {frame}: {stats:?}");
            assert_eq!(stats.misses, misses, "frame {frame}: {stats:?}");
            assert_eq!(stats.retired, retired, "frame {frame}: {stats:?}");
        }
        hits = stats.hits;
        misses = stats.misses;
        retired = stats.retired;
        assert_eq!(launches.len(), 1, "frame {frame}");
        eprintln!("debug_assert frame {frame}: {}", launches[0]);
        check_launch(
            &launches[0],
            (frame as u64, 0),
            "below_hundred",
            expected,
            "gpu_assert!(input[i] < 100u32);",
        );
    }
}

/// `take_debug_reports` of a single dispatch is what it was before batches: one report per dispatch, oldest first, the
/// list emptied by the call; and the launch of the same kind of run holds an equal report.
#[test]
fn take_debug_reports_keeps_its_behaviour_for_a_single_dispatch() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let values = input_values();
    let (written, reports) = run(&device, &assertions::below_hundred::DESCRIPTOR, &values);
    let expected: Vec<u32> = values.iter().map(|value| value + 1).collect();
    assert_eq!(written, expected);
    if !debug_build() {
        assert!(reports.is_empty());
        return;
    }
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0].attempts, FAILING.len() as u32);
    assert!(
        device.take_debug_reports().is_empty(),
        "the call emptied the list"
    );
    let (input, outs) = buffers(&device, &values, 1);
    let bindings = pair(&input, &outs[0]);
    device
        .submit_batch(&[BufferDispatch::new(
            &assertions::below_hundred::DESCRIPTOR,
            COUNT,
            &bindings,
        )])
        .unwrap()
        .wait()
        .unwrap();
    let launches = device.take_debug_launches();
    assert_eq!(launches.len(), 1);
    assert_eq!((launches[0].batch, launches[0].dispatch), (1, 0));
    assert_eq!(
        launches[0].report, reports[0],
        "the same report as take_debug_reports gave"
    );
    assert!(launches[0].to_string().starts_with("batch 1, dispatch 0: "));
    assert!(device.take_debug_reports().is_empty());
}

/// A staged graph runs a debug kernel (m15.dbg2c): the report comes with the node's dispatch index and the batch of
/// the execution. The kernel is clean over `input_values()` (`below_thousand`), so its report holds no fault.
#[test]
fn a_staged_graph_runs_a_debug_kernel_and_reports_its_fault() {
    let handle = common::device_handle();
    let device: &HeadlessDevice = &handle;
    let values = input_values();
    let (input, outs) = buffers(device, &values, 1);
    let call = assertions::below_thousand::call(COUNT, &input, &outs[0]);
    let mut graph = StagedGraph::new();
    graph.run(&call);
    let _output = device.execute_graph(&graph).unwrap();
    assert_eq!(
        device.read_typed_buffer(&outs[0]).unwrap(),
        written_values()
    );
    let launches = device.take_debug_launches();
    if !debug_build() {
        assert!(launches.is_empty(), "{launches:?}");
        return;
    }
    assert_eq!(launches.len(), 1, "{launches:?}");
    assert_eq!((launches[0].batch, launches[0].dispatch), (0, 0));
    assert!(
        launches[0].report.kernel.ends_with("below_thousand"),
        "{}",
        launches[0]
    );
    assert!(launches[0].report.is_clean(), "{}", launches[0]);
}

/// The `DebugPath` text names the way out and the supported paths. No path refuses a debug kernel any more, so the
/// error is built here and no GPU is needed.
#[test]
fn the_debug_path_error_names_the_way_out_and_the_supported_paths() {
    let error = Error::DebugPath {
        kernel: "assertions::below_thousand".to_owned(),
    };
    let text = error.to_string();
    // The text names the way out, for a kernel with no assert.
    assert!(text.contains("debug = \"off\""), "{text}");
    // A kernel with a `gpu_log!` is not offered the opt-out either (m15.dbg1b).
    assert!(
        text.contains("for a kernel with no `gpu_assert!` or `gpu_log!`, build it"),
        "{text}"
    );
    // And the paths that work.
    for supported in [
        "dispatch_batch_timed",
        "encode_dispatch_indirect",
        "submit_batch_read",
        "encode_batch_read",
        "execute_graph",
        "a stage of a `gpu_batch!` frame (`prepare_list`)",
    ] {
        assert!(text.contains(supported), "{text}");
    }
}

// Read-back batches, the indirect encoding and the timed batch with debug kernels (slice m15.dbg2a).

/// The failing elements of `below_hundred` as the report names them.
fn failing_elements() -> Vec<[u32; 3]> {
    FAILING.map(|element| [element, 0, 0]).to_vec()
}

/// What `below_hundred` and `below_thousand` write for `input_values()`.
fn written_values() -> Vec<u32> {
    input_values().iter().map(|value| value + 1).collect()
}

/// The report of one dispatch of `below_hundred` over `input_values()` at `batch`: its planted faults, or nothing
/// without the switch.
fn check_one_report(device: &HeadlessDevice, batch: u64, what: &str) {
    let launches = device.take_debug_launches();
    if !debug_build() {
        assert!(launches.is_empty(), "{what}: {launches:?}");
        return;
    }
    assert_eq!(launches.len(), 1, "{what}: {launches:?}");
    eprintln!("debug_assert {what}: {}", launches[0]);
    check_launch(
        &launches[0],
        (batch, 0),
        "below_hundred",
        &failing_elements(),
        "gpu_assert!(input[i] < 100u32);",
    );
}

/// An indirect dispatch of a debug kernel with a planted fault reports it at the job's wait, with the dispatch index and
/// the batch number, and the values are what a plain indirect dispatch writes. A second, clean one is the next batch.
#[test]
fn an_indirect_dispatch_reports_its_planted_fault_at_the_jobs_wait() {
    let handle = common::device_handle();
    let device: &HeadlessDevice = &handle;
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let values = input_values();
    let (input, outs) = buffers(device, &values, 2);
    let args = GpuVec::<u32>::from_slice_with_use_on(&handle, &[COUNT, 1, 1], RenderUse::INDIRECT)
        .unwrap();
    let before = device.buffer_pool_stats();
    for (run, (kernel, out)) in [
        (&assertions::below_hundred::DESCRIPTOR, &outs[0]),
        (&assertions::below_thousand::DESCRIPTOR, &outs[1]),
    ]
    .into_iter()
    .enumerate()
    {
        let bindings = [
            BufferBinding::read_only(&input).independent_length(),
            BufferBinding::read_write(out).independent_length(),
        ];
        let mut encoder = device
            .wgpu_device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let job = device
            .encode_dispatch_indirect(
                &mut encoder,
                &BufferDispatch::new(kernel, 1, &bindings),
                args.as_buffer(),
                0,
            )
            .unwrap();
        if debug_build() {
            assert_eq!(
                device.buffer_pool_stats().outstanding,
                before.outstanding + 1,
                "the job holds the lease"
            );
        }
        let index = device.wgpu_queue().submit([encoder.finish()]);
        let job = job.submitted(&index);
        assert!(
            device.take_debug_launches().is_empty(),
            "nothing is read before the wait"
        );
        job.wait().unwrap();
        drop(job);
        assert_eq!(device.read_typed_buffer(out).unwrap(), written_values());
        if run == 0 {
            check_one_report(device, 0, "indirect");
        } else {
            let launches = device.take_debug_launches();
            if debug_build() {
                assert_eq!(launches.len(), 1);
                assert_eq!((launches[0].batch, launches[0].dispatch), (1, 0));
                assert!(launches[0].report.is_clean(), "{}", launches[0]);
            } else {
                assert!(launches.is_empty());
            }
        }
    }
    let after = device.buffer_pool_stats();
    assert_eq!(after.outstanding, before.outstanding, "{after:?}");
    assert_eq!(after.retired, before.retired, "{after:?}");
}

/// A debug kernel whose bindings are wrong still has the error of a plain indirect dispatch, and the lease it took goes
/// back to the pool.
#[test]
fn a_refused_indirect_debug_dispatch_gives_its_lease_back() {
    let handle = common::device_handle();
    let device: &HeadlessDevice = &handle;
    let values = input_values();
    let (input, outs) = buffers(device, &values, 1);
    let args = GpuVec::<u32>::from_slice_with_use_on(&handle, &[COUNT, 1, 1], RenderUse::INDIRECT)
        .unwrap();
    // The bindings are not independent: the dispatch is refused whatever the kernel.
    let bindings = pair(&input, &outs[0]);
    let before = device.buffer_pool_stats();
    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let refused = device.encode_dispatch_indirect(
        &mut encoder,
        &BufferDispatch::new(&assertions::below_hundred::DESCRIPTOR, 1, &bindings),
        args.as_buffer(),
        0,
    );
    assert!(
        matches!(refused, Err(Error::IndirectBindingLength { .. })),
        "{:?}",
        refused.err()
    );
    let after = device.buffer_pool_stats();
    assert_eq!(after.outstanding, before.outstanding, "{after:?}");
    assert_eq!(after.retired, before.retired, "{after:?}");
    assert!(device.take_debug_launches().is_empty());
    // The refusal took no batch number: a good call after it is batch 0.
    let good = [
        BufferBinding::read_only(&input).independent_length(),
        BufferBinding::read_write(&outs[0]).independent_length(),
    ];
    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let job = device
        .encode_dispatch_indirect(
            &mut encoder,
            &BufferDispatch::new(&assertions::below_hundred::DESCRIPTOR, 1, &good),
            args.as_buffer(),
            0,
        )
        .unwrap();
    let index = device.wgpu_queue().submit([encoder.finish()]);
    job.submitted(&index).wait().unwrap();
    check_one_report(device, 0, "indirect after a refusal");
}

/// A `submit_batch_read` of a debug batch that is refused after its lease was taken (its `read` buffer is not
/// readable) gives the lease back, takes no batch number and leaves no report.
#[test]
fn a_refused_debug_read_back_gives_its_lease_back_and_takes_no_batch_number() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let values = input_values();
    let (input, outs) = buffers(&device, &values, 1);
    let bindings = pair(&input, &outs[0]);
    let batch = [BufferDispatch::new(
        &assertions::below_hundred::DESCRIPTOR,
        COUNT,
        &bindings,
    )];
    let before = device.buffer_pool_stats();
    // `input` was created read-only: it cannot be read back.
    let refused = device.submit_batch_read(&batch, &[], &input);
    assert!(
        matches!(refused, Err(Error::PersistentBufferNotReadable)),
        "{:?}",
        refused.err()
    );
    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let refused = device.encode_batch_read(&mut encoder, &batch, &[], &input);
    assert!(
        matches!(refused, Err(Error::PersistentBufferNotReadable)),
        "{:?}",
        refused.err()
    );
    let after = device.buffer_pool_stats();
    assert_eq!(after.outstanding, before.outstanding, "{after:?}");
    assert_eq!(after.retired, before.retired, "{after:?}");
    assert!(device.take_debug_launches().is_empty());
    let pending = device.submit_batch_read(&batch, &[], &outs[0]).unwrap();
    assert_eq!(pending.wait(&device).unwrap(), written_values());
    check_one_report(&device, 0, "read-back after a refusal");
}

/// `submit_batch_read` of a batch with a debug kernel returns the values and keeps the report, through `wait` and
/// through `finish`; a batch with no debug kernel makes no report.
#[test]
fn submit_batch_read_returns_the_values_and_the_report_through_wait_and_finish() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let values = input_values();
    let (input, outs) = buffers(&device, &values, 1);
    let bindings = pair(&input, &outs[0]);
    let batch = [BufferDispatch::new(
        &assertions::below_hundred::DESCRIPTOR,
        COUNT,
        &bindings,
    )];
    let before = device.buffer_pool_stats();
    let pending = device.submit_batch_read(&batch, &[], &outs[0]).unwrap();
    assert!(
        device.take_debug_launches().is_empty(),
        "nothing is read before wait"
    );
    assert_eq!(pending.wait(&device).unwrap(), written_values());
    check_one_report(&device, 0, "submit_batch_read wait");
    let pending = device.submit_batch_read(&batch, &[], &outs[0]).unwrap();
    assert_eq!(
        common::drive(pending.finish(&device)).unwrap(),
        written_values()
    );
    check_one_report(&device, 1, "submit_batch_read finish");
    let after = device.buffer_pool_stats();
    assert_eq!(after.outstanding, before.outstanding, "{after:?}");
    assert_eq!(after.retired, before.retired, "{after:?}");
    // No debug kernel, no report, whatever the switch.
    let plain = [BufferDispatch::new(
        &assertions::add_one::DESCRIPTOR,
        COUNT,
        &bindings,
    )];
    let pending = device.submit_batch_read(&plain, &[], &outs[0]).unwrap();
    assert_eq!(pending.wait(&device).unwrap(), written_values());
    assert!(device.take_debug_launches().is_empty());
}

/// `encode_batch_read` of a batch with a debug kernel: the report is read by `wait` and by `finish` of the
/// `PendingRead` that `submitted` makes, after the values.
#[test]
fn encode_batch_read_returns_the_values_and_the_report_through_wait_and_finish() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let values = input_values();
    let (input, outs) = buffers(&device, &values, 1);
    let bindings = pair(&input, &outs[0]);
    let batch = [BufferDispatch::new(
        &assertions::below_hundred::DESCRIPTOR,
        COUNT,
        &bindings,
    )];
    let before = device.buffer_pool_stats();
    for (run, use_finish) in [false, true].into_iter().enumerate() {
        let mut encoder = device
            .wgpu_device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let encoded = device
            .encode_batch_read(&mut encoder, &batch, &[], &outs[0])
            .unwrap();
        let index = device.wgpu_queue().submit([encoder.finish()]);
        let pending = encoded.submitted(&index);
        assert!(device.take_debug_launches().is_empty());
        let got = if use_finish {
            common::drive(pending.finish(&device)).unwrap()
        } else {
            pending.wait(&device).unwrap()
        };
        assert_eq!(got, written_values());
        check_one_report(&device, run as u64, "encode_batch_read");
    }
    let after = device.buffer_pool_stats();
    assert_eq!(after.outstanding, before.outstanding, "{after:?}");
    assert_eq!(after.retired, before.retired, "{after:?}");
}

/// An `EncodedRead` dropped before `submitted` retires its debug lease with its staging buffer: the caller's encoder
/// still copies into both. It makes no report.
#[test]
fn an_encoded_read_dropped_before_submitted_retires_its_debug_buffers() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let values = input_values();
    let (input, outs) = buffers(&device, &values, 1);
    let bindings = pair(&input, &outs[0]);
    let before = device.buffer_pool_stats();
    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let encoded = device
        .encode_batch_read(
            &mut encoder,
            &[BufferDispatch::new(
                &assertions::below_hundred::DESCRIPTOR,
                COUNT,
                &bindings,
            )],
            &[],
            &outs[0],
        )
        .unwrap();
    drop(encoded);
    let after = device.buffer_pool_stats();
    // The staging buffer is retired in a build without the switch too; the debug lease only with it.
    let retired = if debug_build() { 2 } else { 1 };
    assert_eq!(after.retired, before.retired + retired, "{after:?}");
    assert_eq!(after.outstanding, before.outstanding, "{after:?}");
    // The encoder is still valid and may be submitted: the batch runs, nothing is read.
    device.wgpu_queue().submit([encoder.finish()]);
    device
        .wgpu_device()
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    assert!(device.take_debug_launches().is_empty());
}

/// A `PendingRead` dropped unread discards the values and loses the reports, and its leases go back to the pool.
#[test]
fn a_pending_read_dropped_unread_returns_its_debug_buffers() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let values = input_values();
    let (input, outs) = buffers(&device, &values, 1);
    let bindings = pair(&input, &outs[0]);
    let before = device.buffer_pool_stats();
    let pending = device
        .submit_batch_read(
            &[BufferDispatch::new(
                &assertions::below_hundred::DESCRIPTOR,
                COUNT,
                &bindings,
            )],
            &[],
            &outs[0],
        )
        .unwrap();
    if debug_build() {
        assert!(
            device.buffer_pool_stats().outstanding > before.outstanding,
            "the read holds the leases"
        );
    }
    drop(pending);
    // The staging buffer is recycled by its mapping's callback, which runs at a poll.
    device
        .wgpu_device()
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    let after = device.buffer_pool_stats();
    assert_eq!(after.outstanding, before.outstanding, "{after:?}");
    assert_eq!(
        after.retired, before.retired,
        "a submitted read is not retired"
    );
    assert!(
        device.take_debug_launches().is_empty(),
        "a dropped read loses its reports"
    );
}

/// `dispatch_batch_timed` of a debug batch reports, and gives `gpu_elapsed` of the instrumented passes where the
/// adapter has timestamp queries.
#[test]
fn dispatch_batch_timed_reports_and_gives_a_gpu_time() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let values = input_values();
    let (input, outs) = buffers(&device, &values, 1);
    let bindings = pair(&input, &outs[0]);
    let before = device.buffer_pool_stats();
    let timing = device
        .dispatch_batch_timed(&[BufferDispatch::new(
            &assertions::below_hundred::DESCRIPTOR,
            COUNT,
            &bindings,
        )])
        .unwrap();
    eprintln!("debug_assert timed: {timing:?}");
    assert_eq!(
        device.read_typed_buffer(&outs[0]).unwrap(),
        written_values()
    );
    if device
        .wgpu_device()
        .features()
        .contains(wgpu::Features::TIMESTAMP_QUERY)
    {
        assert!(timing.gpu_elapsed.is_some(), "{timing:?}");
    }
    check_one_report(&device, 0, "timed");
    let after = device.buffer_pool_stats();
    assert_eq!(after.outstanding, before.outstanding, "{after:?}");
    // A batch that runs nothing (a zero extent) still reads its (clean) report. Independent lengths, so that the buffers
    // need not match an extent of zero.
    let independent = [
        BufferBinding::read_only(&input).independent_length(),
        BufferBinding::read_write(&outs[0]).independent_length(),
    ];
    let empty = device
        .dispatch_batch_timed(&[BufferDispatch::new(
            &assertions::below_thousand::DESCRIPTOR,
            0,
            &independent,
        )])
        .unwrap();
    assert!(empty.gpu_elapsed.is_none());
    let launches = device.take_debug_launches();
    assert_eq!(launches.len(), usize::from(debug_build()), "{launches:?}");
    assert!(launches.iter().all(|launch| launch.report.is_clean()));
}

/// The device keeps at most 4096 untaken reports and drops the oldest of an earlier batch, never one of the batch being
/// read: one batch of more dispatches keeps them all, and several batches that are never taken keep the newest 4096 and
/// count the rest.
#[test]
fn the_report_list_keeps_4096_and_counts_the_dropped() {
    const LIMIT: usize = 4096;
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let values = input_values();
    let (input, outs) = buffers(&device, &values, 1);
    let bindings = pair(&input, &outs[0]);
    let dispatch = BufferDispatch::new(&assertions::below_hundred::DESCRIPTOR, COUNT, &bindings);
    assert_eq!(device.debug_reports_dropped(), 0);
    if !debug_build() {
        device.submit_batch(&[dispatch]).unwrap().wait().unwrap();
        assert!(device.take_debug_launches().is_empty());
        assert_eq!(device.debug_reports_dropped(), 0);
        return;
    }
    // One batch longer than the limit: nothing of it is dropped.
    let long = vec![dispatch; LIMIT + 104];
    device.submit_batch(&long).unwrap().wait().unwrap();
    assert_eq!(device.debug_reports_dropped(), 0);
    let kept = device.take_debug_launches();
    assert_eq!(kept.len(), LIMIT + 104);
    assert!(kept.iter().all(|launch| launch.batch == 0));
    assert!(
        kept.iter()
            .enumerate()
            .all(|(at, launch)| launch.dispatch == at)
    );
    // Five batches of 1000, none taken: 5000 reports, the oldest 904 dropped.
    let thousand = vec![dispatch; 1000];
    for _ in 0..5 {
        device.submit_batch(&thousand).unwrap().wait().unwrap();
    }
    assert_eq!(device.debug_reports_dropped(), 904);
    let kept = device.take_debug_launches();
    assert_eq!(kept.len(), LIMIT);
    assert_eq!(
        (kept[0].batch, kept[0].dispatch),
        (1, 904),
        "the oldest 904 of the first batch went"
    );
    let last = kept.last().unwrap();
    assert_eq!((last.batch, last.dispatch), (5, 999));
    assert!(
        kept.windows(2)
            .all(|pair| { (pair[0].batch, pair[0].dispatch) < (pair[1].batch, pair[1].dispatch) })
    );
    // The count only rises, and an empty list drops nothing.
    device.submit_batch(&[dispatch]).unwrap().wait().unwrap();
    assert_eq!(device.take_debug_launches().len(), 1);
    assert_eq!(device.debug_reports_dropped(), 904);
    // Older reports exist and the new batch alone passes the limit: every older one goes, the whole new batch stays and
    // the list ends longer than the limit.
    device
        .submit_batch(&vec![dispatch; 100])
        .unwrap()
        .wait()
        .unwrap();
    let long = vec![dispatch; LIMIT + 50];
    device.submit_batch(&long).unwrap().wait().unwrap();
    assert_eq!(device.debug_reports_dropped(), 904 + 100);
    let kept = device.take_debug_launches();
    assert_eq!(kept.len(), LIMIT + 50);
    assert!(kept.iter().all(|launch| launch.batch == kept[0].batch));
}

/// Two threads that read a long batch each at the same moment on one device: the list is one batch after the other, never
/// mixed, the batch read last is whole, and the earlier one lost its oldest reports to the limit.
#[test]
fn two_batches_read_at_once_keep_the_report_list_whole() {
    const LIMIT: usize = 4096;
    const EACH: usize = 3000;
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    if !debug_build() {
        return;
    }
    let values = input_values();
    let (input, outs) = buffers(&device, &values, 2);
    let first = pair(&input, &outs[0]);
    let second = pair(&input, &outs[1]);
    std::thread::scope(|scope| {
        for bindings in [&first, &second] {
            let device = &device;
            scope.spawn(move || {
                let dispatch =
                    BufferDispatch::new(&assertions::below_thousand::DESCRIPTOR, COUNT, bindings);
                device
                    .submit_batch(&vec![dispatch; EACH])
                    .unwrap()
                    .wait()
                    .unwrap();
            });
        }
    });
    let dropped = 2 * EACH - LIMIT;
    assert_eq!(device.debug_reports_dropped(), dropped as u64);
    let kept = device.take_debug_launches();
    assert_eq!(kept.len(), LIMIT);
    // One batch is whole, the other is the newest of its reports, and they are not mixed.
    let split = kept.partition_point(|launch| launch.batch == kept[0].batch);
    let (older, newer) = kept.split_at(split);
    assert_eq!(
        older.len(),
        EACH - dropped,
        "the earlier batch lost its oldest"
    );
    assert_eq!(newer.len(), EACH, "the later batch is whole");
    assert!(newer.iter().all(|launch| launch.batch == newer[0].batch));
    assert!(older.iter().all(|launch| launch.batch == older[0].batch));
    assert_eq!(older[0].dispatch, dropped);
    assert!(
        newer
            .iter()
            .enumerate()
            .all(|(at, launch)| launch.dispatch == at)
    );
}

/// The values that carry a debug read keep their auto traits (ruling 3.6 of the m15 plan): they hold no borrow and no
/// handle that is not `Send + Sync`, and the future of `PendingRead::finish` is still `Send`. Compile-time only.
#[test]
fn the_read_back_values_keep_their_auto_traits() {
    fn send_and_sync<T: Send + Sync>() {}
    fn send<T: Send>(_: &T) {}
    send_and_sync::<PendingRead<u32>>();
    send_and_sync::<EncodedRead<u32>>();
    send_and_sync::<<HeadlessDevice as gust::batch::BatchDevice>::Submission>();
    fn finish_is_send(read: PendingRead<u32>, device: &HeadlessDevice) {
        send(&read.finish(device));
    }
    let _ = finish_is_send;
}

/// An `EncodedJob` dropped before the caller's submission retires its debug buffers: the caller's encoder still binds
/// them, so a later lease must not be handed the same allocation.
#[test]
fn dropping_an_encoded_job_before_submission_retires_its_debug_buffers() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let values = input_values();
    let (input, outs) = buffers(&device, &values, 1);
    let bindings = pair(&input, &outs[0]);
    let before = device.buffer_pool_stats();
    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let job = device
        .encode_batch(
            &mut encoder,
            &[BufferDispatch::new(
                &assertions::below_hundred::DESCRIPTOR,
                COUNT,
                &bindings,
            )],
        )
        .unwrap();
    if !debug_build() {
        drop(job);
        assert_eq!(device.buffer_pool_stats().retired, before.retired);
        return;
    }
    assert_eq!(
        device.buffer_pool_stats().outstanding,
        before.outstanding + 1,
        "the job holds the lease"
    );
    drop(job);
    let after = device.buffer_pool_stats();
    assert_eq!(after.retired, before.retired + 1, "{after:?}");
    assert_eq!(after.outstanding, before.outstanding, "{after:?}");
    assert!(device.take_debug_launches().is_empty());
    drop(encoder);
}

/// The leases come back to the pool after `wait`, and after a job is dropped without one (which loses its reports).
#[test]
fn the_debug_buffers_return_to_the_pool_after_a_wait_and_after_a_dropped_job() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let values = input_values();
    let (input, outs) = buffers(&device, &values, 1);
    let bindings = pair(&input, &outs[0]);
    let batch = [BufferDispatch::new(
        &assertions::below_hundred::DESCRIPTOR,
        COUNT,
        &bindings,
    )];
    let submit = || {
        let mut encoder = device
            .wgpu_device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let job = device.encode_batch(&mut encoder, &batch).unwrap();
        let index = device.wgpu_queue().submit([encoder.finish()]);
        job.submitted(&index)
    };
    let before = device.buffer_pool_stats();
    let job = submit();
    job.wait().unwrap();
    drop(job);
    assert_eq!(device.buffer_pool_stats().outstanding, before.outstanding);
    let reports = device.take_debug_launches();
    assert_eq!(reports.len(), usize::from(debug_build()));
    let job = submit();
    if debug_build() {
        assert_eq!(
            device.buffer_pool_stats().outstanding,
            before.outstanding + 1,
            "the job holds the lease until it is waited for or dropped"
        );
    }
    drop(job);
    let after = device.buffer_pool_stats();
    assert_eq!(after.outstanding, before.outstanding, "{after:?}");
    assert_eq!(
        after.retired, before.retired,
        "a submitted job is not retired"
    );
    assert!(
        device.take_debug_launches().is_empty(),
        "a dropped job loses its reports"
    );
    // The device is idle again before the test ends.
    assert_eq!(
        device.read_typed_buffer(&outs[0]).unwrap().len(),
        values.len()
    );
}

/// `wait_timeout` reads the reports when it returns `Complete`; `status` never does.
#[test]
fn wait_timeout_reads_the_debug_reports_when_the_job_is_complete() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let values = input_values();
    let (input, outs) = buffers(&device, &values, 1);
    let bindings = pair(&input, &outs[0]);
    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let job = device
        .encode_batch(
            &mut encoder,
            &[BufferDispatch::new(
                &assertions::below_hundred::DESCRIPTOR,
                COUNT,
                &bindings,
            )],
        )
        .unwrap();
    let index = device.wgpu_queue().submit([encoder.finish()]);
    let job = job.submitted(&index);
    job.status().unwrap();
    assert!(
        device.take_debug_launches().is_empty(),
        "status reads nothing"
    );
    let status = job
        .wait_timeout(std::time::Duration::from_secs(30))
        .unwrap();
    assert!(status.is_complete(), "{status:?}");
    let launches = device.take_debug_launches();
    if !debug_build() {
        assert!(launches.is_empty());
        return;
    }
    assert_eq!(launches.len(), 1);
    check_launch(
        &launches[0],
        (0, 0),
        "below_hundred",
        &[[5, 0, 0], [11, 0, 0]],
        "gpu_assert!(input[i] < 100u32);",
    );
    job.wait().unwrap();
    assert!(
        device.take_debug_launches().is_empty(),
        "a later wait reads nothing again"
    );
}

/// A batch of eight debug dispatches in which only the third and the seventh assert fail: the one read of the batch
/// hands each dispatch its own buffer's report, in dispatch order and with the batch's number, through `submit_batch`
/// and through `encode_batch` with the job's `wait`.
#[test]
fn a_batch_of_eight_reports_only_its_failing_dispatches_in_order() {
    const DISPATCHES: usize = 8;
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let inputs: Vec<GpuBuffer<u32>> = (0..DISPATCHES)
        .map(|dispatch| {
            let values: Vec<u32> = (0..COUNT)
                .map(|i| match (dispatch, i) {
                    (2, 7) => 500,
                    (6, 3) => 900,
                    _ => i,
                })
                .collect();
            device.create_typed_buffer("assert input", &values, GpuBufferAccess::ReadOnly)
        })
        .collect();
    let outs: Vec<GpuBuffer<u32>> = (0..DISPATCHES)
        .map(|_| {
            device.create_typed_buffer(
                "assert out",
                &vec![0u32; COUNT as usize],
                GpuBufferAccess::ReadWrite,
            )
        })
        .collect();
    let bindings: Vec<_> = inputs
        .iter()
        .zip(&outs)
        .map(|(input, out)| pair(input, out))
        .collect();
    let batch: Vec<_> = bindings
        .iter()
        .map(|bindings| {
            BufferDispatch::new(&assertions::below_hundred::DESCRIPTOR, COUNT, bindings)
        })
        .collect();
    // One read for the whole batch: the copies of the eight debug buffers ride in the batch's own submission and the
    // read adds none, so `submit_batch` makes one submission in all; through `encode_batch` GUST makes none (the
    // caller's `queue.submit` is not counted) and the job's `wait` adds none either.
    let before = device.gust_submissions();
    device.submit_batch(&batch).unwrap().wait().unwrap();
    assert_eq!(device.gust_submissions(), before + 1, "submit_batch");
    let submitted = device.take_debug_launches();
    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let before = device.gust_submissions();
    let job = device.encode_batch(&mut encoder, &batch).unwrap();
    let index = device.wgpu_queue().submit([encoder.finish()]);
    job.submitted(&index).wait().unwrap();
    assert_eq!(
        device.gust_submissions(),
        before,
        "encode_batch and the job's wait"
    );
    let encoded = device.take_debug_launches();
    if !debug_build() {
        assert!(submitted.is_empty() && encoded.is_empty());
        return;
    }
    for (launches, number) in [(submitted, 0u64), (encoded, 1)] {
        let dispatches: Vec<usize> = launches.iter().map(|launch| launch.dispatch).collect();
        assert_eq!(dispatches, (0..DISPATCHES).collect::<Vec<_>>());
        let dirty: Vec<usize> = launches
            .iter()
            .filter(|launch| !launch.report.is_clean())
            .map(|launch| launch.dispatch)
            .collect();
        assert_eq!(dirty, [2, 6], "batch {number}");
        for launch in &launches {
            match launch.dispatch {
                2 => check_launch(
                    launch,
                    (number, 2),
                    "below_hundred",
                    &[[7, 0, 0]],
                    "gpu_assert!(input[i] < 100u32);",
                ),
                6 => check_launch(
                    launch,
                    (number, 6),
                    "below_hundred",
                    &[[3, 0, 0]],
                    "gpu_assert!(input[i] < 100u32);",
                ),
                dispatch => {
                    assert_eq!((launch.batch, launch.dispatch), (number, dispatch));
                    assert!(launch.report.kernel.ends_with("below_hundred"), "{launch}");
                }
            }
        }
    }
}

/// A debug dispatch of extent zero records no pass, so its debug buffer has no copy in a submission and is read through
/// the separate copy of the read: each path still makes one clean report, with its batch and dispatch, and hands the
/// lease back to the pool.
#[test]
fn a_zero_extent_debug_dispatch_reports_clean_through_both_paths() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let values = input_values();
    let (input, outs) = buffers(&device, &values, 1);
    // Independent lengths, so that the buffers need not match an extent of zero.
    let bindings = [
        BufferBinding::read_only(&input).independent_length(),
        BufferBinding::read_write(&outs[0]).independent_length(),
    ];
    let batch = [BufferDispatch::new(
        &assertions::below_hundred::DESCRIPTOR,
        0,
        &bindings,
    )];
    let outstanding = device.buffer_pool_stats().outstanding;
    device.submit_batch(&batch).unwrap().wait().unwrap();
    let submitted = device.take_debug_launches();
    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let job = device.encode_batch(&mut encoder, &batch).unwrap();
    let index = device.wgpu_queue().submit([encoder.finish()]);
    job.submitted(&index).wait().unwrap();
    let encoded = device.take_debug_launches();
    assert_eq!(device.buffer_pool_stats().outstanding, outstanding);
    assert_eq!(
        device.read_typed_buffer(&outs[0]).unwrap(),
        vec![0u32; values.len()],
        "no element ran"
    );
    if !debug_build() {
        assert!(submitted.is_empty() && encoded.is_empty());
        return;
    }
    for (launches, number) in [(submitted, 0u64), (encoded, 1)] {
        assert_eq!(launches.len(), 1, "batch {number}");
        let launch = &launches[0];
        assert_eq!((launch.batch, launch.dispatch), (number, 0), "{launch}");
        assert!(launch.report.is_clean(), "{launch}");
        assert!(launch.report.kernel.ends_with("below_hundred"), "{launch}");
    }
}

// Prepared batches with debug kernels (slice m14.prepdbg).

/// Records `batch` into an encoder of its own, submits it with the queue and returns the job, without waiting.
fn encode_and_submit<'device>(
    device: &'device HeadlessDevice,
    batch: &PreparedBatch,
) -> WgpuJob<'device> {
    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let job = device.encode_prepared(&mut encoder, batch).unwrap();
    let index = device.wgpu_queue().submit([encoder.finish()]);
    job.submitted(&index)
}

/// A prepared batch of the one-dispatch `flip` kernel over `data`.
fn flip_batch(device: &HeadlessDevice, data: &GpuBuffer<u32>) -> PreparedBatch {
    let bindings = [BufferBinding::read_write(data)];
    device
        .prepare_batch(&[BufferDispatch::new(
            &assertions::flip::DESCRIPTOR,
            COUNT,
            &bindings,
        )])
        .unwrap()
}

/// `COUNT` elements, each below the bound of `flip`.
fn flip_data(device: &HeadlessDevice) -> GpuBuffer<u32> {
    let values: Vec<u32> = (0..COUNT).collect();
    device.create_typed_buffer("flip data", &values, GpuBufferAccess::ReadWrite)
}

/// The elements `[0, 0, 0]`, `[1, 0, 0]` and so on up to `COUNT`: every element of a launch of `COUNT` failed.
fn every_element() -> Vec<[u32; 3]> {
    (0..COUNT).map(|element| [element, 0, 0]).collect()
}

/// A prepared batch of eight debug dispatches in which only the third and the seventh fail, recorded three times
/// (`submit_prepared`, `encode_prepared`, `submit_prepared`): every frame reports exactly those two, once each (the
/// headers were reset, so nothing adds up), with the frame's own batch number, the outputs are what a plain batch
/// writes, and the frames take nothing from the pool after the setup.
#[test]
fn a_prepared_batch_of_eight_reports_only_its_failing_dispatches_every_frame() {
    const DISPATCHES: usize = 8;
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let inputs: Vec<GpuBuffer<u32>> = (0..DISPATCHES)
        .map(|dispatch| {
            let values: Vec<u32> = (0..COUNT)
                .map(|i| match (dispatch, i) {
                    (2, 7) => 500,
                    (6, 3) => 900,
                    _ => i,
                })
                .collect();
            device.create_typed_buffer("assert input", &values, GpuBufferAccess::ReadOnly)
        })
        .collect();
    let outs: Vec<GpuBuffer<u32>> = (0..DISPATCHES)
        .map(|_| {
            device.create_typed_buffer(
                "assert out",
                &vec![0u32; COUNT as usize],
                GpuBufferAccess::ReadWrite,
            )
        })
        .collect();
    let bindings: Vec<_> = inputs
        .iter()
        .zip(&outs)
        .map(|(input, out)| pair(input, out))
        .collect();
    let dispatches: Vec<_> = bindings
        .iter()
        .map(|bindings| {
            BufferDispatch::new(&assertions::below_hundred::DESCRIPTOR, COUNT, bindings)
        })
        .collect();
    let base = device.buffer_pool_stats();
    let prepared = device.prepare_batch(&dispatches).unwrap();
    let after_setup = device.buffer_pool_stats();
    if debug_build() {
        assert_eq!(
            after_setup.outstanding,
            base.outstanding + DISPATCHES + 1,
            "one lease per debug dispatch and the header: {after_setup:?}"
        );
    }
    for frame in 0..3u64 {
        let submissions = device.gust_submissions();
        if frame == 1 {
            encode_and_submit(&device, &prepared).wait().unwrap();
            assert_eq!(device.gust_submissions(), submissions, "the caller submits");
        } else {
            device.submit_prepared(&prepared).unwrap().wait().unwrap();
            assert_eq!(device.gust_submissions(), submissions + 1, "one submission");
        }
        let launches = device.take_debug_launches();
        let stats = device.buffer_pool_stats();
        assert_eq!(stats.outstanding, after_setup.outstanding, "frame {frame}");
        assert_eq!(stats.hits, after_setup.hits, "frame {frame}: {stats:?}");
        assert_eq!(stats.misses, after_setup.misses, "frame {frame}: {stats:?}");
        if !debug_build() {
            assert!(launches.is_empty());
            continue;
        }
        let dispatch_order: Vec<usize> = launches.iter().map(|launch| launch.dispatch).collect();
        assert_eq!(dispatch_order, (0..DISPATCHES).collect::<Vec<_>>());
        for launch in &launches {
            match launch.dispatch {
                2 => check_launch(
                    launch,
                    (frame, 2),
                    "below_hundred",
                    &[[7, 0, 0]],
                    "gpu_assert!(input[i] < 100u32);",
                ),
                6 => check_launch(
                    launch,
                    (frame, 6),
                    "below_hundred",
                    &[[3, 0, 0]],
                    "gpu_assert!(input[i] < 100u32);",
                ),
                dispatch => {
                    assert_eq!((launch.batch, launch.dispatch), (frame, dispatch));
                    assert!(launch.report.is_clean(), "{launch}");
                }
            }
        }
    }
    // The outputs are what a plain batch writes (read after the loop: a read takes a pooled staging buffer).
    for (dispatch, out) in outs.iter().enumerate() {
        let expected: Vec<u32> = (0..COUNT)
            .map(|i| match (dispatch, i) {
                (2, 7) => 501,
                (6, 3) => 901,
                _ => i + 1,
            })
            .collect();
        assert_eq!(device.read_typed_buffer(out).unwrap(), expected);
    }
    drop(prepared);
    assert_eq!(
        device.buffer_pool_stats().outstanding,
        base.outstanding,
        "dropping the prepared batch returns its leases"
    );
}

/// A frame loop over one prepared batch whose data changes under it: every frame the kernel passes, then fails for
/// every element, then passes again. Each frame reports its own result only (a clean frame after a failing one is the
/// reset at work), with the frame's batch number, through `submit_prepared` and `encode_prepared` in turn.
#[test]
fn a_prepared_frame_loop_reports_each_frames_own_faults() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let data = flip_data(&device);
    let prepared = flip_batch(&device, &data);
    let everything = every_element();
    for frame in 0..6u64 {
        if frame % 2 == 0 {
            device.submit_prepared(&prepared).unwrap().wait().unwrap();
        } else {
            encode_and_submit(&device, &prepared).wait().unwrap();
        }
        let launches = device.take_debug_launches();
        if !debug_build() {
            assert!(launches.is_empty());
            continue;
        }
        assert_eq!(launches.len(), 1, "frame {frame}");
        let failing: &[[u32; 3]] = if frame % 2 == 1 { &everything } else { &[] };
        check_launch(
            &launches[0],
            (frame, 0),
            "flip",
            failing,
            "gpu_assert!(data[i] < 100u32);",
        );
    }
    let expected: Vec<u32> = (0..COUNT).collect();
    assert_eq!(device.read_typed_buffer(&data).unwrap(), expected);
}

/// Frames recorded before any is waited for. Four frames in one encoder and one submission (clean, failing, clean,
/// failing), their jobs waited for in the opposite order; then two frames in two encoders submitted in the opposite
/// order of their recording. Each frame reports the faults of its own run, with its own batch number.
#[test]
fn overlapping_prepared_frames_report_their_own_faults() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let data = flip_data(&device);
    let prepared = flip_batch(&device, &data);
    let everything = every_element();

    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let before = device.gust_submissions();
    let jobs: Vec<_> = (0..4)
        .map(|_| device.encode_prepared(&mut encoder, &prepared).unwrap())
        .collect();
    assert_eq!(
        device.gust_submissions(),
        before,
        "encoding submits nothing"
    );
    assert!(device.take_debug_launches().is_empty());
    let index = device.wgpu_queue().submit([encoder.finish()]);
    let jobs: Vec<_> = jobs.into_iter().map(|job| job.submitted(&index)).collect();
    for job in jobs.iter().rev() {
        job.wait().unwrap();
    }
    let mut launches = device.take_debug_launches();
    if debug_build() {
        assert_eq!(launches.len(), 4);
        let read_order: Vec<u64> = launches.iter().map(|launch| launch.batch).collect();
        assert_eq!(read_order, [3, 2, 1, 0], "the order of the waits");
        launches.sort_by_key(|launch| launch.batch);
        for (frame, launch) in launches.iter().enumerate() {
            let failing: &[[u32; 3]] = if frame % 2 == 1 { &everything } else { &[] };
            check_launch(
                launch,
                (frame as u64, 0),
                "flip",
                failing,
                "gpu_assert!(data[i] < 100u32);",
            );
        }
    } else {
        assert!(launches.is_empty());
    }
    let expected: Vec<u32> = (0..COUNT).collect();
    assert_eq!(device.read_typed_buffer(&data).unwrap(), expected);

    // Recorded as A then B, run as B then A: B sees the clean data and A the flipped one, whatever the order of the
    // recording.
    let record = || {
        let mut encoder = device
            .wgpu_device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let job = device.encode_prepared(&mut encoder, &prepared).unwrap();
        (encoder, job)
    };
    let (encoder_a, job_a) = record();
    let (encoder_b, job_b) = record();
    let index_b = device.wgpu_queue().submit([encoder_b.finish()]);
    let index_a = device.wgpu_queue().submit([encoder_a.finish()]);
    let job_a = job_a.submitted(&index_a);
    let job_b = job_b.submitted(&index_b);
    job_a.wait().unwrap();
    job_b.wait().unwrap();
    let launches = device.take_debug_launches();
    if !debug_build() {
        assert!(launches.is_empty());
        return;
    }
    assert_eq!(launches.len(), 2);
    check_launch(
        &launches[0],
        (4, 0),
        "flip",
        &everything,
        "gpu_assert!(data[i] < 100u32);",
    );
    check_launch(
        &launches[1],
        (5, 0),
        "flip",
        &[],
        "gpu_assert!(data[i] < 100u32);",
    );
    assert_eq!(device.read_typed_buffer(&data).unwrap(), expected);
}

/// What the pool sees of a prepared debug batch. The batch holds a lease per debug dispatch and one for the constant
/// header until it is dropped, and a frame holds them after that until it is read or dropped. A frame dropped before
/// the caller's submission retires the buffers (the encoder may still bind them); a submitted one never does.
#[test]
fn the_pool_sees_a_prepared_debug_batch_for_its_lifetime_and_its_frames() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let data = flip_data(&device);
    // The flip kernel's one debug buffer, and the header.
    let (held, held_retired): (usize, u64) = if debug_build() { (2, 2) } else { (0, 0) };
    let base = device.buffer_pool_stats();

    let prepared = flip_batch(&device, &data);
    assert_eq!(
        device.buffer_pool_stats().outstanding,
        base.outstanding + held
    );
    drop(prepared);
    let stats = device.buffer_pool_stats();
    assert_eq!(
        (stats.outstanding, stats.retired),
        (base.outstanding, base.retired)
    );

    // A frame recorded and dropped before any submission.
    let prepared = flip_batch(&device, &data);
    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let job = device.encode_prepared(&mut encoder, &prepared).unwrap();
    drop(job);
    drop(encoder);
    drop(prepared);
    let stats = device.buffer_pool_stats();
    assert_eq!(stats.outstanding, base.outstanding, "{stats:?}");
    assert_eq!(stats.retired, base.retired + held_retired, "{stats:?}");
    assert!(device.take_debug_launches().is_empty());

    // The batch dropped while a submitted frame is unread: the frame keeps the buffers, and reads them.
    let prepared = flip_batch(&device, &data);
    let job = encode_and_submit(&device, &prepared);
    drop(prepared);
    assert_eq!(
        device.buffer_pool_stats().outstanding,
        base.outstanding + held,
        "the frame holds the buffers"
    );
    job.wait().unwrap();
    let stats = device.buffer_pool_stats();
    assert_eq!(stats.outstanding, base.outstanding, "{stats:?}");
    assert_eq!(
        stats.retired,
        base.retired + held_retired,
        "no new retirement: {stats:?}"
    );
    let launches = device.take_debug_launches();
    assert_eq!(launches.len(), usize::from(debug_build()));

    // A submitted frame dropped unread loses its report, and returns the buffers once the batch is gone too.
    let prepared = flip_batch(&device, &data);
    let job = encode_and_submit(&device, &prepared);
    drop(job);
    assert_eq!(
        device.buffer_pool_stats().outstanding,
        base.outstanding + held,
        "the batch still holds them"
    );
    drop(prepared);
    let stats = device.buffer_pool_stats();
    assert_eq!(stats.outstanding, base.outstanding, "{stats:?}");
    assert_eq!(stats.retired, base.retired + held_retired, "{stats:?}");
    assert!(device.take_debug_launches().is_empty());
    // The device is idle again before the test ends.
    assert_eq!(
        device.read_typed_buffer(&data).unwrap().len(),
        COUNT as usize
    );
}

/// A pair of buffers stepped by a `PairedBatch` whose kernel asserts its input is below 100 and adds one: each step
/// (`submit` and `encode` in turn) reports its own result with its own batch number, the first two clean and the rest
/// failing for every element, and the pair ends where the plain run would leave it.
#[test]
fn a_paired_batch_with_a_debug_kernel_reports_each_step() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let seed = vec![98u32; COUNT as usize];
    let mut buffers_pair = DoubleBuffer::new(
        device.create_typed_buffer("pair a", &seed, GpuBufferAccess::ReadWrite),
        device.create_typed_buffer("pair b", &seed, GpuBufferAccess::ReadWrite),
    );
    let paired = PairedBatch::new(&device, &buffers_pair, |read, write| {
        let bindings = pair(read, write);
        device.prepare_batch(&[BufferDispatch::new(
            &assertions::below_hundred::DESCRIPTOR,
            COUNT,
            &bindings,
        )])
    })
    .unwrap();
    let everything = every_element();
    for step in 0..4u64 {
        if step % 2 == 0 {
            paired
                .submit(&device, &mut buffers_pair)
                .unwrap()
                .wait()
                .unwrap();
        } else {
            let mut encoder = device
                .wgpu_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            let job = paired
                .encode(&device, &mut encoder, &mut buffers_pair)
                .unwrap();
            let index = device.wgpu_queue().submit([encoder.finish()]);
            job.submitted(&index).wait().unwrap();
        }
        let launches = device.take_debug_launches();
        if !debug_build() {
            assert!(launches.is_empty());
            continue;
        }
        assert_eq!(launches.len(), 1, "step {step}");
        let failing: &[[u32; 3]] = if step >= 2 { &everything } else { &[] };
        check_launch(
            &launches[0],
            (step, 0),
            "below_hundred",
            failing,
            "gpu_assert!(input[i] < 100u32);",
        );
    }
    assert_eq!(buffers_pair.steps(), 4);
    assert_eq!(
        device.read_typed_buffer(buffers_pair.read()).unwrap(),
        vec![102u32; COUNT as usize]
    );
}

/// A prepared debug dispatch of extent zero records no pass, so it takes the separate copy of the read: each path still
/// makes one clean report with its batch and dispatch, and the batch's leases go back to the pool when it is dropped.
#[test]
fn a_zero_extent_prepared_debug_dispatch_reports_clean_through_both_paths() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let values = input_values();
    let (input, outs) = buffers(&device, &values, 1);
    // Independent lengths, so that the buffers need not match an extent of zero.
    let bindings = [
        BufferBinding::read_only(&input).independent_length(),
        BufferBinding::read_write(&outs[0]).independent_length(),
    ];
    let base = device.buffer_pool_stats();
    let prepared = device
        .prepare_batch(&[BufferDispatch::new(
            &assertions::below_hundred::DESCRIPTOR,
            0,
            &bindings,
        )])
        .unwrap();
    device.submit_prepared(&prepared).unwrap().wait().unwrap();
    let submitted = device.take_debug_launches();
    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let job = device.encode_prepared(&mut encoder, &prepared).unwrap();
    let index = device.wgpu_queue().submit([encoder.finish()]);
    job.submitted(&index).wait().unwrap();
    let encoded = device.take_debug_launches();
    drop(prepared);
    assert_eq!(device.buffer_pool_stats().outstanding, base.outstanding);
    assert_eq!(
        device.read_typed_buffer(&outs[0]).unwrap(),
        vec![0u32; values.len()],
        "no element ran"
    );
    if !debug_build() {
        assert!(submitted.is_empty() && encoded.is_empty());
        return;
    }
    for (launches, number) in [(submitted, 0u64), (encoded, 1)] {
        assert_eq!(launches.len(), 1, "frame {number}");
        let launch = &launches[0];
        assert_eq!((launch.batch, launch.dispatch), (number, 0), "{launch}");
        assert!(launch.report.is_clean(), "{launch}");
        assert!(launch.report.kernel.ends_with("below_hundred"), "{launch}");
    }
}

/// On a device with a recorded loss, preparing, submitting or encoding a batch with a debug kernel is
/// `Error::DeviceLost` before anything is leased from the pool or written to a buffer.
#[test]
fn a_lost_device_refuses_a_debug_batch_before_it_leases_anything() {
    if !debug_build() {
        return;
    }
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let data = flip_data(&device);
    let bindings = [BufferBinding::read_write(&data)];
    let dispatches = [BufferDispatch::new(
        &assertions::flip::DESCRIPTOR,
        COUNT,
        &bindings,
    )];
    let base = device.buffer_pool_stats();
    device.note_device_lost(wgpu::DeviceLostReason::Destroyed, "a test");
    let refused = device.prepare_batch(&dispatches).unwrap_err();
    assert!(matches!(refused, Error::DeviceLost { .. }), "{refused:?}");
    let refused = device.submit_batch(&dispatches).map(|_job| ()).unwrap_err();
    assert!(matches!(refused, Error::DeviceLost { .. }), "{refused:?}");
    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let refused = device
        .encode_batch(&mut encoder, &dispatches)
        .map(|_job| ())
        .unwrap_err();
    assert!(matches!(refused, Error::DeviceLost { .. }), "{refused:?}");
    let after = device.buffer_pool_stats();
    assert_eq!(after.outstanding, base.outstanding, "{after:?}");
    assert_eq!(after.misses, base.misses, "{after:?}");
    assert_eq!(after.retired, base.retired, "{after:?}");
}

// --- The automatic checks of `GUST_DEBUG=1` (m14.g3fault, D240): R0001 index out of bounds, R0002 zero divisor ---

#[gust::gpu_module]
mod checks {
    /// Reads the table at an index the input names.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn gather(
        id: SV_DispatchThreadID,
        at: StructuredBuffer<uint>,
        table: StructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        out[i] = table[at[i]] + 1u32;
    }

    /// The same read with the automatic checks turned off.
    #[kernel(workgroup_size(1, 1, 1), debug = "off")]
    pub fn gather_off(
        id: SV_DispatchThreadID,
        at: StructuredBuffer<uint>,
        table: StructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        out[i] = table[at[i]] + 1u32;
    }

    /// Every access sits behind its own bounds test: the `&&` operand and the `if` body run only when `i < 4`.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn guarded(
        id: SV_DispatchThreadID,
        data: StructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        if i < 4u32 && data[i] > 0u32 {
            out[i] = 1u32;
        }
        if i < 4u32 {
            out[i] += data[i];
        }
    }

    /// Writes seven at an index the input names.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn scatter(
        id: SV_DispatchThreadID,
        at: StructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        out[at[id.x]] = 7u32;
    }

    /// Quotient plus remainder, both by the second input.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn divide(
        id: SV_DispatchThreadID,
        num: StructuredBuffer<uint>,
        den: StructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        out[i] = num[i] / den[i] + num[i] % den[i];
    }

    /// A compound division of the data by the second input.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn halve(
        id: SV_DispatchThreadID,
        mut data: RWStructuredBuffer<uint>,
        den: StructuredBuffer<uint>,
    ) {
        data[id.x] /= den[id.x];
    }

    /// A float division: a zero divisor is not a fault.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn divide_float(
        id: SV_DispatchThreadID,
        num: StructuredBuffer<f32>,
        den: StructuredBuffer<f32>,
        mut out: RWStructuredBuffer<f32>,
    ) {
        let i = id.x;
        out[i] = num[i] / den[i];
    }

    /// An assert and an indexed store in one kernel.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn both(
        id: SV_DispatchThreadID,
        input: StructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        gpu_assert!(input[i] < 400u32);
        out[input[i]] = 1u32;
    }

    /// A workgroup barrier kernel: each invocation adds its right neighbour's value within the group.
    #[kernel(workgroup_size(64, 1, 1), cpu = "unsupported")]
    pub fn reduce_pairs(
        id: SV_DispatchThreadID,
        lid: LocalId,
        data: StructuredBuffer<u32>,
        mut out: RWStructuredBuffer<u32>,
        mut scratch: Workgroup<[u32; 64]>,
    ) {
        scratch[lid.x] = data[id.x];
        workgroup_barrier();
        out[id.x] = scratch[(lid.x + 1u32) % 64u32] + data[id.x];
    }
}

/// One dispatch of `kernel` as a batch, and the launches it reported.
fn launch_one(
    device: &HeadlessDevice,
    kernel: &gust::KernelDescriptor,
    count: u32,
    bindings: &[BufferBinding<'_>],
) -> Vec<DebugLaunch> {
    device
        .submit_batch(&[BufferDispatch::new(kernel, count, bindings)])
        .unwrap()
        .wait()
        .unwrap();
    device.take_debug_launches()
}

fn words(device: &HeadlessDevice, values: &[u32], access: GpuBufferAccess) -> GpuBuffer<u32> {
    device.create_typed_buffer("check words", values, access)
}

/// One recorded fault: (kind, element, args[..2], site text without spaces, line, column).
type FaultRow = (gust::debug::FaultKind, [u32; 3], [u32; 2], String, u32, u32);

/// The recorded faults of `report`, as [`FaultRow`]s.
fn fault_rows(report: &gust::debug::DebugReport) -> Vec<FaultRow> {
    report
        .faults
        .iter()
        .map(|fault| {
            (
                fault.kind,
                fault.element,
                [fault.args[0], fault.args[1]],
                fault.site.text.replace(' ', ""),
                fault.site.line,
                fault.site.column,
            )
        })
        .collect()
}

#[test]
fn an_index_past_the_buffer_reports_r0001_and_the_access_runs_on() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let table_values: Vec<u32> = (10..18).collect();
    let at_values = [0u32, 1, 2, 9, 4, 5, 4000, 7];
    let at = words(&device, &at_values, GpuBufferAccess::ReadOnly);
    let table = words(&device, &table_values, GpuBufferAccess::ReadOnly);
    let out = words(&device, &[0u32; 8], GpuBufferAccess::ReadWrite);
    let bindings = [
        BufferBinding::read_only(&at),
        BufferBinding::read_only(&table),
        BufferBinding::read_write(&out),
    ];
    let launches = launch_one(&device, &checks::gather::DESCRIPTOR, 8, &bindings);
    // Record, then run unchanged: the elements that stayed inside the table are what they are without the check.
    let written = device.read_typed_buffer(&out).unwrap();
    for i in [0usize, 1, 2, 4, 5, 7] {
        assert_eq!(
            written[i],
            table_values[at_values[i] as usize] + 1,
            "element {i}"
        );
    }
    if !debug_build() {
        assert!(checks::gather::DESCRIPTOR.debug.is_none());
        assert!(launches.is_empty(), "{launches:?}");
        return;
    }
    let info = checks::gather::DESCRIPTOR.debug.expect("a debug kernel");
    // `at[i]`, `table[at[i]]` and `out[i]`: one site for each indexed access.
    assert_eq!(info.sites.len(), 3);
    assert_eq!(launches.len(), 1);
    let report = &launches[0].report;
    eprintln!("debug_assert report:\n{report}");
    assert_eq!(report.attempts, 2);
    let (line, column) = position_of("table[at[i]]");
    let rows = fault_rows(report);
    assert_eq!(
        rows,
        vec![
            (
                gust::debug::FaultKind::Index,
                [3, 0, 0],
                [9, 8],
                "table[at[i]]".to_owned(),
                line,
                column
            ),
            (
                gust::debug::FaultKind::Index,
                [6, 0, 0],
                [4000, 8],
                "table[at[i]]".to_owned(),
                line,
                column
            ),
        ]
    );
    let text = report.faults[0].to_string();
    assert!(
        text.starts_with("GUST-R0001 index out of bounds: index 9, length 8, in `table [at [i]]`"),
        "{text}"
    );
    assert!(report.to_string().contains("2 fault(s)"), "{report}");
}

#[test]
fn an_out_of_bounds_store_reports_r0001() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let at = words(&device, &[0u32, 1, 2, 100], GpuBufferAccess::ReadOnly);
    let out = words(&device, &[0u32; 4], GpuBufferAccess::ReadWrite);
    let bindings = [
        BufferBinding::read_only(&at),
        BufferBinding::read_write(&out),
    ];
    let launches = launch_one(&device, &checks::scatter::DESCRIPTOR, 4, &bindings);
    let written = device.read_typed_buffer(&out).unwrap();
    assert_eq!(written[..3], [7, 7, 7]);
    if !debug_build() {
        assert!(launches.is_empty());
        return;
    }
    let (line, column) = position_of("out[at[id.x]]");
    let rows = fault_rows(&launches[0].report);
    assert_eq!(
        rows,
        vec![(
            gust::debug::FaultKind::Index,
            [3, 0, 0],
            [100, 4],
            "out[at[id.x]]".to_owned(),
            line,
            column
        )]
    );
}

#[test]
fn a_zero_integer_divisor_reports_r0002_for_division_and_remainder() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let num = words(&device, &[10u32, 20, 30, 40], GpuBufferAccess::ReadOnly);
    let den = words(&device, &[2u32, 0, 5, 0], GpuBufferAccess::ReadOnly);
    let out = words(&device, &[0u32; 4], GpuBufferAccess::ReadWrite);
    let bindings = [
        BufferBinding::read_only(&num),
        BufferBinding::read_only(&den),
        BufferBinding::read_write(&out),
    ];
    let launches = launch_one(&device, &checks::divide::DESCRIPTOR, 4, &bindings);
    let written = device.read_typed_buffer(&out).unwrap();
    assert_eq!((written[0], written[2]), (5, 6));
    if !debug_build() {
        assert!(launches.is_empty());
        return;
    }
    let report = &launches[0].report;
    eprintln!("debug_assert report:\n{report}");
    assert_eq!(report.attempts, 4);
    let (div_line, div_column) = position_of("num[i] / den[i]");
    let (rem_line, rem_column) = position_of("num[i] % den[i]");
    let mut rows = fault_rows(report);
    rows.sort_by_key(|row| (row.3.clone(), row.1));
    let kind = gust::debug::FaultKind::ZeroDivisor;
    assert_eq!(
        rows,
        vec![
            (
                kind,
                [1, 0, 0],
                [0, 0],
                "num[i]%den[i]".to_owned(),
                rem_line,
                rem_column
            ),
            (
                kind,
                [3, 0, 0],
                [0, 0],
                "num[i]%den[i]".to_owned(),
                rem_line,
                rem_column
            ),
            (
                kind,
                [1, 0, 0],
                [0, 0],
                "num[i]/den[i]".to_owned(),
                div_line,
                div_column
            ),
            (
                kind,
                [3, 0, 0],
                [0, 0],
                "num[i]/den[i]".to_owned(),
                div_line,
                div_column
            ),
        ]
    );
    assert!(
        report.faults[0]
            .to_string()
            .starts_with("GUST-R0002 zero divisor: `"),
        "{report}"
    );
}

#[test]
fn a_zero_divisor_of_a_compound_assignment_reports_r0002() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let data = words(&device, &[10u32, 20, 30, 40], GpuBufferAccess::ReadWrite);
    let den = words(&device, &[2u32, 0, 5, 1], GpuBufferAccess::ReadOnly);
    let bindings = [
        BufferBinding::read_write(&data),
        BufferBinding::read_only(&den),
    ];
    let launches = launch_one(&device, &checks::halve::DESCRIPTOR, 4, &bindings);
    let written = device.read_typed_buffer(&data).unwrap();
    assert_eq!((written[0], written[2], written[3]), (5, 6, 40));
    if !debug_build() {
        assert!(launches.is_empty());
        return;
    }
    let (line, column) = position_of("data[id.x] /= den[id.x]");
    assert_eq!(
        fault_rows(&launches[0].report),
        vec![(
            gust::debug::FaultKind::ZeroDivisor,
            [1, 0, 0],
            [0, 0],
            "data[id.x]/=den[id.x]".to_owned(),
            line,
            column
        )]
    );
}

#[test]
fn a_float_zero_divisor_is_not_a_fault() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let num =
        device.create_typed_buffer("num", &[1.0f32, 2.0, 3.0, 4.0], GpuBufferAccess::ReadOnly);
    let den =
        device.create_typed_buffer("den", &[0.0f32, 2.0, 0.0, 4.0], GpuBufferAccess::ReadOnly);
    let out = device.create_typed_buffer("out", &[0.0f32; 4], GpuBufferAccess::ReadWrite);
    let bindings = [
        BufferBinding::read_only(&num),
        BufferBinding::read_only(&den),
        BufferBinding::read_write(&out),
    ];
    let launches = launch_one(&device, &checks::divide_float::DESCRIPTOR, 4, &bindings);
    let written: Vec<f32> = device.read_typed_buffer(&out).unwrap();
    assert_eq!((written[1], written[3]), (1.0, 1.0));
    if !debug_build() {
        assert!(launches.is_empty());
        return;
    }
    assert_eq!(
        launches.len(),
        1,
        "a float division still makes a debug kernel"
    );
    assert!(launches[0].report.is_clean(), "{}", launches[0].report);
}

#[test]
fn an_assert_and_an_index_fault_share_one_report() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let input = words(&device, &input_values(), GpuBufferAccess::ReadOnly);
    let out = words(&device, &[0u32; COUNT as usize], GpuBufferAccess::ReadWrite);
    let bindings = [
        BufferBinding::read_only(&input),
        BufferBinding::read_write(&out),
    ];
    let launches = launch_one(&device, &checks::both::DESCRIPTOR, COUNT, &bindings);
    if !debug_build() {
        assert!(launches.is_empty());
        return;
    }
    let report = &launches[0].report;
    eprintln!("debug_assert report:\n{report}");
    assert_eq!(report.attempts, 4);
    let count = |wanted| {
        report
            .faults
            .iter()
            .filter(|fault| fault.kind == wanted)
            .count()
    };
    assert_eq!(count(gust::debug::FaultKind::Assert), 2);
    assert_eq!(count(gust::debug::FaultKind::Index), 2);
    let mut indexes: Vec<[u32; 2]> = report
        .faults
        .iter()
        .filter(|fault| fault.kind == gust::debug::FaultKind::Index)
        .map(|fault| [fault.args[0], fault.args[1]])
        .collect();
    indexes.sort();
    assert_eq!(indexes, [[500, COUNT], [900, COUNT]]);
    let text = report.to_string();
    assert!(text.contains("4 fault(s)"), "{text}");
    assert!(
        text.contains("GUST-R0003") && text.contains("GUST-R0001"),
        "{text}"
    );
}

#[test]
fn more_index_faults_than_the_buffer_holds_are_counted() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let at = words(&device, &[100u32; 64], GpuBufferAccess::ReadOnly);
    let table = words(&device, &[1u32; 8], GpuBufferAccess::ReadOnly);
    let out = words(&device, &[0u32; 64], GpuBufferAccess::ReadWrite);
    let bindings = [
        BufferBinding::read_only(&at),
        BufferBinding::read_only(&table).independent_length(),
        BufferBinding::read_write(&out),
    ];
    let launches = launch_one(&device, &checks::gather::DESCRIPTOR, 64, &bindings);
    if !debug_build() {
        assert!(launches.is_empty());
        return;
    }
    let report = &launches[0].report;
    assert_eq!(report.attempts, 64);
    assert_eq!(report.faults.len(), gust::debug::FAULT_CAPACITY as usize);
    assert!(
        report
            .to_string()
            .contains("GUST-R0005 faults dropped: 48 (capacity 16)"),
        "{report}"
    );
}

#[test]
fn a_kernel_with_debug_off_has_no_debug_buffer_and_no_report() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    assert!(
        checks::gather_off::DESCRIPTOR.debug.is_none(),
        "`debug = \"off\"` leaves no debug facts, with the switch on or off"
    );
    assert_ne!(
        checks::gather_off::DESCRIPTOR
            .parameters
            .last()
            .map(|parameter| parameter.name),
        Some("__gust_debug")
    );
    let at = words(&device, &[0u32, 1, 2, 3], GpuBufferAccess::ReadOnly);
    let table = words(&device, &[10u32, 11, 12, 13], GpuBufferAccess::ReadOnly);
    let out = words(&device, &[0u32; 4], GpuBufferAccess::ReadWrite);
    let bindings = [
        BufferBinding::read_only(&at),
        BufferBinding::read_only(&table),
        BufferBinding::read_write(&out),
    ];
    let launches = launch_one(&device, &checks::gather_off::DESCRIPTOR, 4, &bindings);
    assert!(launches.is_empty(), "{launches:?}");
    assert_eq!(device.read_typed_buffer(&out).unwrap(), [11, 12, 13, 14]);
}

#[test]
fn a_batch_with_checked_and_unchecked_kernels_reports_only_the_checked() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let at = words(&device, &[0u32, 9, 2, 3], GpuBufferAccess::ReadOnly);
    let table = words(&device, &[10u32, 11, 12, 13], GpuBufferAccess::ReadOnly);
    let num = words(&device, &[8u32, 8, 8, 8], GpuBufferAccess::ReadOnly);
    let den = words(&device, &[1u32, 2, 4, 8], GpuBufferAccess::ReadOnly);
    let outs: Vec<GpuBuffer<u32>> = (0..3)
        .map(|_| words(&device, &[0u32; 4], GpuBufferAccess::ReadWrite))
        .collect();
    let gather_bindings = |out| {
        [
            BufferBinding::read_only(&at),
            BufferBinding::read_only(&table),
            BufferBinding::read_write(out),
        ]
    };
    let first = gather_bindings(&outs[0]);
    let third = gather_bindings(&outs[2]);
    let second = [
        BufferBinding::read_only(&num),
        BufferBinding::read_only(&den),
        BufferBinding::read_write(&outs[1]),
    ];
    device
        .submit_batch(&[
            BufferDispatch::new(&checks::gather::DESCRIPTOR, 4, &first),
            BufferDispatch::new(&checks::divide::DESCRIPTOR, 4, &second),
            BufferDispatch::new(&checks::gather_off::DESCRIPTOR, 4, &third),
        ])
        .unwrap()
        .wait()
        .unwrap();
    let launches = device.take_debug_launches();
    if !debug_build() {
        assert!(launches.is_empty());
        return;
    }
    assert_eq!(
        launches.len(),
        2,
        "the `debug = \"off\"` kernel makes no report"
    );
    assert_eq!((launches[0].batch, launches[0].dispatch), (0, 0));
    assert_eq!((launches[1].batch, launches[1].dispatch), (0, 1));
    assert_eq!(launches[0].report.attempts, 1);
    assert!(launches[1].report.is_clean(), "{}", launches[1]);
}

/// A workgroup barrier kernel with checks passes the shader validation of the default route and runs (U8 of the
/// design): the last group reads past the data and past nothing else.
#[test]
fn a_workgroup_barrier_kernel_with_checks_runs_and_reports() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let data_values: Vec<u32> = (0..128).collect();
    let data = words(&device, &data_values, GpuBufferAccess::ReadOnly);
    let out = words(&device, &[0u32; 192], GpuBufferAccess::ReadWrite);
    let bindings = [
        BufferBinding::read_only(&data).independent_length(),
        BufferBinding::read_write(&out),
    ];
    let launches = launch_one(&device, &checks::reduce_pairs::DESCRIPTOR, 192, &bindings);
    let written = device.read_typed_buffer(&out).unwrap();
    for group in 0..2usize {
        for lane in 0..64usize {
            let i = group * 64 + lane;
            let neighbour = group * 64 + (lane + 1) % 64;
            assert_eq!(
                written[i],
                data_values[neighbour] + data_values[i],
                "element {i}"
            );
        }
    }
    if !debug_build() {
        assert!(launches.is_empty());
        return;
    }
    let report = &launches[0].report;
    // Two reads of `data[id.x]` in each of the 64 invocations of the last group.
    assert_eq!(report.attempts, 128, "{report}");
    for fault in &report.faults {
        assert_eq!(fault.kind, gust::debug::FaultKind::Index);
        assert!(fault.args[0] >= 128 && fault.args[1] == 128, "{fault}");
    }
}

#[test]
fn guarded_accesses_past_the_length_report_nothing() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let data = words(&device, &[1u32, 0, 2, 3], GpuBufferAccess::ReadOnly);
    let out = words(&device, &[0u32; 4], GpuBufferAccess::ReadWrite);
    let bindings = [
        BufferBinding::read_only(&data).independent_length(),
        BufferBinding::read_write(&out).independent_length(),
    ];
    // Eight invocations over four elements: the last four test `i < 4` first, so no access of theirs reaches a buffer.
    let launches = launch_one(&device, &checks::guarded::DESCRIPTOR, 8, &bindings);
    let written: Vec<u32> = device.read_typed_buffer(&out).unwrap();
    assert_eq!(written, vec![2, 0, 3, 4]);
    if !debug_build() {
        assert!(launches.is_empty());
        return;
    }
    assert_eq!(launches.len(), 1);
    let report = &launches[0].report;
    assert!(
        report.is_clean() && report.attempts == 0,
        "a check behind its guard must not run: {report}"
    );
}

// --- Divisor checks inside helpers, methods and closures (m14.helpers1, S2; provisional, D344) ---
//
// A helper has no debug buffer of its own: its zero-divisor check names the element through a private global that the
// kernel's entry stores, and the fault names the helper's own line, not the call's. Every kernel here takes `num` and
// `den` and writes `out`, with one division of `num` by `den` in the construct under test.

#[gust::gpu_module]
mod helpers {
    pub fn free_quotient(num_free: u32, den_free: u32) -> u32 {
        num_free / den_free
    }

    pub struct Ratio {
        pub top: u32,
    }

    impl Ratio {
        pub fn over(&self, den_method: u32) -> u32 {
            self.top / den_method
        }
    }

    pub trait Shape {
        fn area(&self) -> u32;
    }

    pub struct Rect {
        pub w: u32,
        pub h: u32,
    }

    impl Shape for Rect {
        fn area(&self) -> u32 {
            self.w * self.h
        }
    }

    pub fn per_generic<T: Shape>(shape: T, n_generic: u32) -> u32 {
        shape.area() / n_generic
    }

    /// A division in a free helper.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn by_helper(
        id: SV_DispatchThreadID,
        num: StructuredBuffer<uint>,
        den: StructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        out[i] = free_quotient(num[i], den[i]);
    }

    /// A division in a method.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn by_method(
        id: SV_DispatchThreadID,
        num: StructuredBuffer<uint>,
        den: StructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        let ratio = Ratio { top: num[i] };
        out[i] = ratio.over(den[i]);
    }

    /// A division in a closure of the kernel.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn by_closure(
        id: SV_DispatchThreadID,
        num: StructuredBuffer<uint>,
        den: StructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let divide = |top_c: u32, den_c: u32| -> u32 { top_c / den_c };
        let i = id.x;
        out[i] = divide(num[i], den[i]);
    }

    /// A division in a generic helper.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn by_generic(
        id: SV_DispatchThreadID,
        num: StructuredBuffer<uint>,
        den: StructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        let rect = Rect { w: num[i], h: 1u32 };
        out[i] = per_generic(rect, den[i]);
    }
}

const HELPER_NUM: [u32; 8] = [100, 110, 120, 130, 140, 150, 160, 170];
const HELPER_DEN: [u32; 8] = [2, 0, 5, 3, 0, 7, 1, 0];
/// The elements of [`HELPER_DEN`] that are zero.
const HELPER_ZEROS: [u32; 3] = [1, 4, 7];

/// Runs `kernel` over the eight inputs above and returns what it wrote and its launches.
fn divide_eight(
    device: &HeadlessDevice,
    kernel: &gust::KernelDescriptor,
    den: &[u32],
) -> (Vec<u32>, Vec<DebugLaunch>) {
    let num = words(device, &HELPER_NUM, GpuBufferAccess::ReadOnly);
    let den = words(device, den, GpuBufferAccess::ReadOnly);
    let out = words(device, &[0u32; 8], GpuBufferAccess::ReadWrite);
    let bindings = [
        BufferBinding::read_only(&num),
        BufferBinding::read_only(&den),
        BufferBinding::read_write(&out),
    ];
    let launches = launch_one(device, kernel, 8, &bindings);
    (device.read_typed_buffer(&out).unwrap(), launches)
}

/// The three zero divisors of [`HELPER_DEN`] are three faults, each at the line and column of `needle` (the division
/// in the helper, the method, the closure or the lib), with the element of the invocation and this file; the other
/// elements are what they are without the check.
fn check_division_in(kernel: &gust::KernelDescriptor, needle: &str) {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let (written, launches) = divide_eight(&device, kernel, &HELPER_DEN);
    for element in [0usize, 2, 3, 5, 6] {
        assert_eq!(
            written[element],
            HELPER_NUM[element] / HELPER_DEN[element],
            "element {element}"
        );
    }
    if !debug_build() {
        assert!(kernel.debug.is_none());
        assert!(launches.is_empty(), "{launches:?}");
        return;
    }
    assert!(
        kernel.debug.is_some(),
        "a divisor in a helper makes a debug kernel"
    );
    assert_eq!(launches.len(), 1);
    let report = &launches[0].report;
    eprintln!("debug_assert helper report:\n{report}");
    assert_eq!(report.attempts, HELPER_ZEROS.len() as u32);
    let (line, column) = position_of(needle);
    let mut rows = fault_rows(report);
    rows.sort_by_key(|row| row.1);
    let expected: Vec<FaultRow> = HELPER_ZEROS
        .iter()
        .map(|element| {
            (
                gust::debug::FaultKind::ZeroDivisor,
                [*element, 0, 0],
                [0, 0],
                needle.replace(' ', ""),
                line,
                column,
            )
        })
        .collect();
    assert_eq!(rows, expected);
    for fault in &report.faults {
        assert_eq!(fault.site.file, "crates/gust-wgpu/tests/debug_assert.rs");
    }
}

#[test]
fn a_zero_divisor_in_a_helper_reports_the_helpers_own_line() {
    check_division_in(&helpers::by_helper::DESCRIPTOR, "num_free / den_free");
}

#[test]
fn a_zero_divisor_in_a_method_reports_the_methods_own_line() {
    check_division_in(&helpers::by_method::DESCRIPTOR, "self.top / den_method");
}

#[test]
fn a_zero_divisor_in_a_closure_reports_the_closures_own_line() {
    check_division_in(&helpers::by_closure::DESCRIPTOR, "top_c / den_c");
}

#[test]
fn a_zero_divisor_in_a_generic_helper_reports_the_helpers_own_line() {
    check_division_in(&helpers::by_generic::DESCRIPTOR, "shape.area() / n_generic");
}

/// The lowest faulting element: the CPU twin stops at the first zero divisor, so the first element the GPU reports is the
/// one it stops at. A test claim over this input only (D39): the GPU records every fault, in no promised order, and
/// the twin's panic is the first one of its sequential run.
#[test]
fn the_lowest_faulting_element_of_a_helper_is_the_one_the_cpu_twin_stops_at() {
    let den: [u32; 8] = [2, 3, 5, 0, 4, 0, 1, 0];
    let twin_stops_at = (1..=HELPER_NUM.len())
        .find(|prefix| {
            let result = std::panic::catch_unwind(|| {
                let cpu = CpuDevice::new();
                let num = cpu.buffer(&HELPER_NUM[..*prefix]);
                let den = cpu.buffer(&den[..*prefix]);
                let out = cpu.buffer(&vec![0u32; *prefix]);
                helpers::by_helper::dispatch(&cpu, *prefix as u32, &num, &den, &out).unwrap();
            });
            result.is_err()
        })
        .map(|prefix| prefix as u32 - 1);
    assert_eq!(twin_stops_at, Some(3), "the twin's first zero divisor");
    if !debug_build() {
        return;
    }
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let (_, launches) = divide_eight(&device, &helpers::by_helper::DESCRIPTOR, &den);
    let report = &launches[0].report;
    let lowest = report.faults.iter().map(|fault| fault.element[0]).min();
    assert_eq!(lowest, twin_stops_at, "{report}");
    assert_eq!(report.faults.len(), 3, "{report}");
}

// The gradient of a differentiable helper with a divisor, checks on and checks off: the check is a differentiable call in
// helper mode, so the derivative must not move by a bit. The two modules are the same source; the second kernel says
// `debug = "off"`, which leaves the helper plain.
#[gust::gpu_module]
mod gradient_on {
    #[differentiable]
    pub fn g(a: f32, d: f32, n: u32, m: u32) -> f32 {
        let t = a / d;
        let k = (n / m) as f32;
        t * t + k * a
    }

    #[kernel(workgroup_size(64, 1, 1))]
    pub fn grad(
        id: SV_DispatchThreadID,
        av: StructuredBuffer<f32>,
        dv: StructuredBuffer<f32>,
        mut out: RWStructuredBuffer<f32>,
    ) {
        let i = id.x;
        if i < av.len() {
            out[i] = g(av[i], dv[i], i + 3u32, 2u32 + i % 5u32);
        }
    }
}

#[gust::gpu_module]
mod gradient_off {
    #[differentiable]
    pub fn g(a: f32, d: f32, n: u32, m: u32) -> f32 {
        let t = a / d;
        let k = (n / m) as f32;
        t * t + k * a
    }

    #[kernel(workgroup_size(64, 1, 1), debug = "off")]
    pub fn grad(
        id: SV_DispatchThreadID,
        av: StructuredBuffer<f32>,
        dv: StructuredBuffer<f32>,
        mut out: RWStructuredBuffer<f32>,
    ) {
        let i = id.x;
        if i < av.len() {
            out[i] = g(av[i], dv[i], i + 3u32, 2u32 + i % 5u32);
        }
    }
}

const GRADIENT_SAMPLES: usize = 256;

/// The gradient `(d g / d a, d g / d d)` of every sample, from the emitted text of `kernel` with a hand-written
/// `bwd_diff` kernel in place of its own (the macro has no gradient kernel yet), and the debug launches of the run.
fn gradient_of(
    device: &HeadlessDevice,
    kernel: &gust::KernelDescriptor,
    a: &[f32],
    d: &[f32],
) -> (Vec<f32>, Vec<DebugLaunch>) {
    const MARK: &str = "// @rust kernel:";
    let emitted = kernel.slang_source;
    let prefix = &emitted[..emitted.find(MARK).expect("the kernel marker")];
    let store = if prefix.contains("static uint3 __gust_element;") {
        "    __gust_element = id;\n"
    } else {
        ""
    };
    let tail = format!(
        "{MARK} gradient (hand-written tail)
[shader(\"compute\")]
[numthreads(64, 1, 1)]
void {}(uint3 id : SV_DispatchThreadID)
{{
{store}    uint len;
    uint stride;
    av.GetDimensions(len, stride);
    var i = id.x;
    if (i < len)
    {{
        var da = diffPair(av[i]);
        var dd = diffPair(dv[i]);
        bwd_diff(g)(da, dd, i + 3u, 2u + i % 5u, 1.0);
        out[2u * i] = da.d;
        out[2u * i + 1u] = dd.d;
    }}
}}
",
        kernel.entry_point
    );
    let text: &'static str = Box::leak(format!("{prefix}{tail}").into_boxed_str());
    let av = device.create_typed_buffer("gradient a", a, GpuBufferAccess::ReadOnly);
    let dv = device.create_typed_buffer("gradient d", d, GpuBufferAccess::ReadOnly);
    let out = device.create_typed_buffer(
        "gradient out",
        &vec![f32::NAN; a.len() * 2],
        GpuBufferAccess::ReadWrite,
    );
    let bindings = [
        BufferBinding::read_only(&av).independent_length(),
        BufferBinding::read_only(&dv).independent_length(),
        BufferBinding::read_write(&out).independent_length(),
    ];
    let launches = launch_one(
        device,
        &kernel.with_slang_source(text),
        a.len() as u32,
        &bindings,
    );
    (device.read_typed_buffer(&out).unwrap(), launches)
}

#[test]
fn the_gradient_of_a_differentiable_helper_is_bit_equal_with_the_checks_on_and_off() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let a: Vec<f32> = (0..GRADIENT_SAMPLES)
        .map(|n| 0.5 + (n % 17) as f32 * 0.37)
        .collect();
    let d: Vec<f32> = (0..GRADIENT_SAMPLES)
        .map(|n| 0.75 + (n % 13) as f32 * 0.41)
        .collect();
    let (off, off_launches) = gradient_of(&device, &gradient_off::grad::DESCRIPTOR, &a, &d);
    assert!(off_launches.is_empty(), "{off_launches:?}");
    assert!(
        off.iter().all(|value| value.is_finite()),
        "the gradient is finite"
    );
    // The analytic gradient, as a sanity check of the hand-written kernel itself.
    for i in 0..GRADIENT_SAMPLES {
        let k = f64::from((i as u32 + 3) / (2 + i as u32 % 5));
        let (av, dv) = (f64::from(a[i]), f64::from(d[i]));
        let t = av / dv;
        let want = [2.0 * t / dv + k, -2.0 * t * av / (dv * dv)];
        for (got, want) in [(off[2 * i], want[0]), (off[2 * i + 1], want[1])] {
            assert!(
                (f64::from(got) - want).abs() <= 1e-4 * want.abs().max(1.0),
                "sample {i}: {got} against {want}"
            );
        }
    }
    if !debug_build() {
        assert!(gradient_on::grad::DESCRIPTOR.debug.is_none());
        return;
    }
    assert!(
        gradient_on::grad::DESCRIPTOR.debug.is_some(),
        "the helper's divisors make a debug kernel"
    );
    let (on, on_launches) = gradient_of(&device, &gradient_on::grad::DESCRIPTOR, &a, &d);
    assert_eq!(on_launches.len(), 1);
    assert!(
        on_launches[0].report.is_clean(),
        "no zero divisor: {}",
        on_launches[0].report
    );
    let bits = |values: &[f32]| {
        values
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    };
    assert_eq!(bits(&on), bits(&off), "the gradient is bit-equal");
    // One zero divisor in the float helper input: the float check records nothing, the integer one is clean. The run is
    // not required to fault; it must not lose the gradient of the other samples.
    let mut zero = d.clone();
    zero[10] = 0.0;
    let (with_zero, zero_launches) =
        gradient_of(&device, &gradient_on::grad::DESCRIPTOR, &a, &zero);
    assert!(zero_launches[0].report.is_clean());
    assert_eq!(bits(&with_zero[..20]), bits(&on[..20]));
    assert_eq!(bits(&with_zero[22..]), bits(&on[22..]));
}

// An importer of a shared module under `GUST_DEBUG=1` (slice m14.g1inc, step 2c; m14.helpers1; provisional, D344). The
// `lib` holds a helper and no kernel; the importer's kernel is a debug kernel like any other, its own `gpu_assert!` and
// indexed accesses are sites, and the lib helper's divisor is a site of its own, first in the table (a helper's sites
// come before the kernel's), at the helper's own line.
#[gust::gpu_module(lib)]
pub mod shared_helpers {
    // A division by a non-literal: in a kernel body it would be a `GUST-R0002` site, and in a helper the switch
    // instruments it the same way.
    pub fn plus_one(v: u32, d: u32) -> u32 {
        v / d + 1u32
    }
}

#[gust::gpu_module(include(crate::shared_helpers))]
mod importer {
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn shared_below_hundred(
        id: SV_DispatchThreadID,
        input: StructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        gpu_assert!(input[i] < 100u32);
        out[i] = plus_one(input[i], 1u32);
    }

    /// The lib helper with a divisor from the input.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn shared_quotient(
        id: SV_DispatchThreadID,
        num: StructuredBuffer<uint>,
        den: StructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        out[i] = plus_one(num[i], den[i]);
    }
}

#[test]
fn a_zero_divisor_in_a_lib_helper_reports_the_libs_own_line() {
    // The lib is in this file, so its recorded file is this file; a lib in another file is named by that file (the macro
    // test `a_helper_of_a_shared_module_names_its_own_file_and_the_kernels_sites_name_the_kernels`).
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let kernel = &importer::shared_quotient::DESCRIPTOR;
    let (written, launches) = divide_eight(&device, kernel, &HELPER_DEN);
    for element in [0usize, 2, 3, 5, 6] {
        assert_eq!(
            written[element],
            HELPER_NUM[element] / HELPER_DEN[element] + 1,
            "element {element}"
        );
    }
    if !debug_build() {
        assert!(kernel.debug.is_none());
        return;
    }
    let report = &launches[0].report;
    eprintln!("debug_assert lib helper report:\n{report}");
    let (line, column) = position_of("v / d + 1u32");
    let mut rows = fault_rows(report);
    rows.sort_by_key(|row| row.1);
    let elements: Vec<[u32; 3]> = rows.iter().map(|row| row.1).collect();
    assert_eq!(elements, HELPER_ZEROS.map(|element| [element, 0, 0]));
    for row in &rows {
        assert_eq!(
            (row.0, row.3.as_str(), row.4, row.5),
            (gust::debug::FaultKind::ZeroDivisor, "v/d", line, column)
        );
    }
}

#[test]
fn an_importer_kernel_of_a_shared_module_reports_its_own_assert() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let values = input_values();
    let kernel = &importer::shared_below_hundred::DESCRIPTOR;
    let (written, reports) = run(&device, kernel, &values);
    let expected: Vec<u32> = values
        .iter()
        .map(|value| shared_helpers::plus_one(*value, 1))
        .collect();
    assert_eq!(
        written, expected,
        "the kernel runs on after a failed assert"
    );
    if !debug_build() {
        assert!(kernel.debug.is_none());
        assert!(reports.is_empty(), "no debug build, no report: {reports:?}");
        eprintln!(
            "debug_assert: GUST_DEBUG is not set, the importer kernel emitted no check (switch off)"
        );
        return;
    }
    let info = kernel
        .debug
        .expect("an importer's kernel carries its debug facts under GUST_DEBUG=1");
    // The lib helper's divisor first (a helper's sites come before the kernel's), then the assert and the three indexed
    // accesses of the importer's body (one inside the assert).
    assert_eq!(info.sites.len(), 5);
    assert_eq!(info.sites[0].text.replace(' ', ""), "v/d");
    assert_eq!(reports.len(), 1, "one dispatch, one report");
    let report = &reports[0];
    eprintln!("debug_assert importer report:\n{report}");
    assert_eq!(report.attempts, FAILING.len() as u32);
    let elements: Vec<[u32; 3]> = report.faults.iter().map(|fault| fault.element).collect();
    assert_eq!(elements, FAILING.map(|element| [element, 0, 0]));
    let (line, column) =
        position_of("gpu_assert!(input[i] < 100u32);\n        out[i] = plus_one(input[i], 1u32);");
    for fault in &report.faults {
        assert_eq!((fault.site.line, fault.site.column), (line, column));
        assert!(
            fault.site.file == "crates/gust-wgpu/tests/debug_assert.rs",
            "file {:?}",
            fault.site.file
        );
        assert_eq!(fault.site.text.replace(' ', ""), "input[i]<100u32");
    }
    eprintln!(
        "debug_assert: importer kernel ran under GUST_DEBUG=1, {} fault(s) at {}:{}",
        report.faults.len(),
        line,
        column
    );
}

// --- Frame stages of a batch with debug kernels (slice m15.dbg2b, D375) ---
//
// A `gpu_batch!` frame records its stages with the device's frame hook. A stage built over kernels with `GUST_DEBUG=1`
// (a library op's dispatches, a written kernel) leases its debug buffers once, at the seal; each frame resets their
// headers before its passes, copies them after, and the reports are read when the frame's submission is waited for
// (`Submitted::wait`) or completes (`Submitted::finished`). The ops below are written with `prepare_list`, as gust-algo's
// are, because a stage of a `gpu_batch!` that is a hand-written kernel is a library op's one.

use std::sync::Arc;

use gust::batch::{Batch, BatchDevice, D1, Empty, FrameTiming, Op, OpDraft, Stage};

type BatchError = gust::batch::Error;
type Prepared = <HeadlessDevice as BatchDevice>::Prepared;
type EncodedFrame = <HeadlessDevice as BatchDevice>::Encoded;

/// A library op of two dispatches in one stage, as gust-algo's ops are: `below_hundred` and then `below_thousand` over
/// the operand, both writing the result (`operand + 1`).
struct TwoChecks<'a>(&'a Stage<u32, D1>);

impl Op<HeadlessDevice> for TwoChecks<'_> {
    type Out = Stage<u32, D1>;

    fn record(self, mut draft: OpDraft<'_, HeadlessDevice>) -> Self::Out {
        let Some((_, len)) = draft.read(self.0) else {
            return draft.abandon();
        };
        if draft.result::<u32>(len).is_none() {
            return draft.abandon();
        }
        draft.seal(
            |device, operands| {
                let (input, out) = (operands.read::<u32>(0), operands.result::<u32>(0));
                let bindings = pair(&input, &out);
                let dispatches = [
                    BufferDispatch::new(&assertions::below_hundred::DESCRIPTOR, COUNT, &bindings),
                    BufferDispatch::new(&assertions::below_thousand::DESCRIPTOR, COUNT, &bindings),
                ];
                device.prepare_list((Arc::clone(&input), Arc::clone(&out)), &dispatches)
            },
            Empty::Nothing,
        )
    }
}

/// A written-kernel stage of one dispatch: `below_hundred` over the operand, writing the result (`operand + 1`).
struct OneCheck<'a>(&'a Stage<u32, D1>);

impl Op<HeadlessDevice> for OneCheck<'_> {
    type Out = Stage<u32, D1>;

    fn record(self, mut draft: OpDraft<'_, HeadlessDevice>) -> Self::Out {
        let Some((_, len)) = draft.read(self.0) else {
            return draft.abandon();
        };
        if draft.result::<u32>(len).is_none() {
            return draft.abandon();
        }
        draft.seal(
            |device, operands| {
                let (input, out) = (operands.read::<u32>(0), operands.result::<u32>(0));
                let bindings = pair(&input, &out);
                let dispatches = [BufferDispatch::new(
                    &assertions::below_hundred::DESCRIPTOR,
                    COUNT,
                    &bindings,
                )];
                device.prepare_list((Arc::clone(&input), Arc::clone(&out)), &dispatches)
            },
            Empty::Nothing,
        )
    }
}

/// The handles of the batch of the tests below: the input, and the output of the last stage.
struct FrameHandles {
    x: Stage<u32, D1>,
    z: Stage<u32, D1>,
}

/// `x` through `TwoChecks` into `y` (stage 1: dispatches 0 and 1 of a frame), and `y` through `OneCheck` into `z`
/// (stage 2: dispatch 2). Up to four frames in flight.
fn build_frames(
    device: &Arc<HeadlessDevice>,
    level: FrameTiming,
) -> Result<(Batch<HeadlessDevice>, FrameHandles), BatchError> {
    gust::gpu_batch!("debug frames", on(device); in_flight(4); |b| {
        b.frame_timing(level);
        let x = b.input::<u32>(COUNT);
        let y = b.op(&["y"], TwoChecks(&x));
        let z = b.op(&["z"], OneCheck(&y));
        // A stage made by `b.op` is exposed by hand: a frame reads a ticket of it.
        b.expose(&z);
        FrameHandles { x, z }
    })
}

/// The inputs of the frame with this pattern: 0 and 3 are clean, 1 has an element past 100 (but below 1000) at 5, and 2
/// has one past 1000 at 7.
fn frame_inputs(pattern: u64) -> Vec<u32> {
    let mut values: Vec<u32> = (0..COUNT).collect();
    match pattern % 4 {
        1 => values[5] = 500,
        2 => values[7] = 1500,
        _ => {}
    }
    values
}

/// What the last stage writes for `inputs`: `x + 1` from the op of two dispatches, then `+ 1` again.
fn frame_outputs(inputs: &[u32]) -> Vec<u32> {
    inputs.iter().map(|value| value + 2).collect()
}

/// The elements that fail the assert of each of the three dispatches of a frame with this pattern: `below_hundred` on
/// the input, `below_thousand` on the input, `below_hundred` on the first stage's result (the input plus one).
fn frame_faults(pattern: u64) -> [Vec<[u32; 3]>; 3] {
    match pattern % 4 {
        1 => [vec![[5, 0, 0]], vec![], vec![[5, 0, 0]]],
        2 => [vec![[7, 0, 0]], vec![[7, 0, 0]], vec![[7, 0, 0]]],
        _ => [vec![], vec![], vec![]],
    }
}

const FRAME_KERNELS: [&str; 3] = ["below_hundred", "below_thousand", "below_hundred"];
const FRAME_ASSERTS: [&str; 3] = [
    "gpu_assert!(input[i] < 100u32);",
    "gpu_assert!(input[i] < 1000u32);",
    "gpu_assert!(input[i] < 100u32);",
];

/// Checks the three reports of one frame (`launches`, in dispatch order) against its pattern, as the frame with this
/// batch number: every dispatch of the frame is named by its index in the frame, across the two stages.
fn check_frame_reports(launches: &[DebugLaunch], batch: u64, pattern: u64) {
    assert_eq!(launches.len(), 3, "{launches:?}");
    let faults = frame_faults(pattern);
    for (dispatch, launch) in launches.iter().enumerate() {
        check_launch(
            launch,
            (batch, dispatch),
            FRAME_KERNELS[dispatch],
            &faults[dispatch],
            FRAME_ASSERTS[dispatch],
        );
    }
}

/// The reports `device` holds, as the frames with these batch numbers and patterns made them. Without the switch there
/// are none.
fn check_frames_taken(device: &HeadlessDevice, frames: &[(u64, u64)]) {
    let launches = device.take_debug_launches();
    if !debug_build() {
        assert!(launches.is_empty(), "{launches:?}");
        return;
    }
    assert_eq!(launches.len(), 3 * frames.len(), "{launches:?}");
    for (chunk, &(batch, pattern)) in launches.chunks(3).zip(frames) {
        check_frame_reports(chunk, batch, pattern);
    }
}

/// Frames of a `gpu_batch!` with a library op of two dispatches and a written-kernel stage, one after the other, each
/// waited for with `Submitted::wait`: every frame reports exactly the faults of its own inputs, with its own batch
/// number and the index of the dispatch in the frame (the second stage's is 2), the outputs are what a plain batch
/// writes, and a clean frame after a failing one is the header reset at work.
#[test]
fn the_frames_of_a_batch_with_a_library_op_and_a_written_stage_report_per_frame() {
    let device = Arc::new(common::device());
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let (mut batch, handles) = build_frames(&device, FrameTiming::Off).unwrap();
    for frame in 0..8u64 {
        let values = frame_inputs(frame);
        let mut run = common::drive(batch.begin()).unwrap();
        run.write(&handles.x, &values).unwrap();
        let ticket = run.ticket(&handles.z).unwrap();
        let before = device.gust_submissions();
        let submitted = run.submit().unwrap();
        assert_eq!(device.gust_submissions(), before + 1, "one submission");
        submitted.wait().unwrap();
        assert_eq!(common::drive(ticket).unwrap(), frame_outputs(&values));
        check_frames_taken(&device, &[(frame, frame)]);
    }
}

/// The same frames, each completed with `Submitted::finished` (the async path) instead of `wait`, and then alternating
/// the two: both deliver the reports.
#[test]
fn completion_and_wait_both_deliver_the_reports_of_a_frame() {
    let device = Arc::new(common::device());
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let (mut batch, handles) = build_frames(&device, FrameTiming::Off).unwrap();
    for frame in 0..8u64 {
        let values = frame_inputs(frame);
        let mut run = common::drive(batch.begin()).unwrap();
        run.write(&handles.x, &values).unwrap();
        let ticket = run.ticket(&handles.z).unwrap();
        let submitted = run.submit().unwrap();
        // The first four by completion alone, the rest alternating.
        if frame < 4 || frame % 2 == 0 {
            common::drive(submitted.finished()).unwrap();
        } else {
            submitted.wait().unwrap();
        }
        assert_eq!(common::drive(ticket).unwrap(), frame_outputs(&values));
        check_frames_taken(&device, &[(frame, frame)]);
    }
}

/// Four frames submitted before any is waited for (the batch keeps four in flight), then waited for in the opposite
/// order: each frame's reports come when it is waited for, with its own batch number, and the outputs are its own.
#[test]
fn frames_in_flight_reported_out_of_order_keep_their_own_reports() {
    let device = Arc::new(common::device());
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let (mut batch, handles) = build_frames(&device, FrameTiming::Off).unwrap();
    let mut flying = Vec::new();
    for frame in 0..4u64 {
        let values = frame_inputs(frame);
        let mut run = common::drive(batch.begin()).unwrap();
        run.write(&handles.x, &values).unwrap();
        let ticket = run.ticket(&handles.z).unwrap();
        flying.push((frame, values, ticket, run.submit().unwrap()));
    }
    assert!(
        device.take_debug_launches().is_empty(),
        "nothing is read before a wait"
    );
    // A fifth `begin` finds the batch full (four in flight), waits for the oldest frame through its completion, and so
    // reads that frame's reports before any wait of the caller.
    let fifth = common::drive(batch.begin()).unwrap();
    check_frames_taken(&device, &[(0, 0)]);
    drop(fifth);
    for (frame, values, ticket, submitted) in flying.into_iter().rev() {
        submitted.wait().unwrap();
        assert_eq!(common::drive(ticket).unwrap(), frame_outputs(&values));
        if frame == 0 {
            assert!(
                device.take_debug_launches().is_empty(),
                "the reports of frame 0 were read by `begin`, once"
            );
        } else {
            check_frames_taken(&device, &[(frame, frame)]);
        }
    }
}

/// Timed frames (the frame's span, and each stage's) with debug stages: the frame reports as an untimed one does, and
/// the time is a time of the instrumented passes (the debug copies come after the last timestamp).
#[test]
fn a_timed_frame_with_debug_stages_reports_and_gives_its_time() {
    let device = Arc::new(common::device());
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    for level in [FrameTiming::Frame, FrameTiming::Passes] {
        let (mut batch, handles) = build_frames(&device, level).unwrap();
        let supports = device.supports_gpu_timestamps();
        for pattern in 0..4u64 {
            let values = frame_inputs(pattern);
            let mut run = common::drive(batch.begin()).unwrap();
            run.write(&handles.x, &values).unwrap();
            let ticket = run.ticket(&handles.z).unwrap();
            let time = run.time();
            let submitted = run.submit().unwrap();
            submitted.wait().unwrap();
            assert_eq!(common::drive(ticket).unwrap(), frame_outputs(&values));
            let time = common::drive(time).unwrap();
            assert_eq!(
                time.is_some(),
                supports,
                "{level:?}: the frame's device time"
            );
            let launches = device.take_debug_launches();
            if debug_build() {
                assert_eq!(launches.len(), 3, "{level:?}: {launches:?}");
                // The batch number counts the frames of the device, across the two batches.
                let batch_number = launches[0].batch;
                check_frame_reports(&launches, batch_number, pattern);
            } else {
                assert!(launches.is_empty());
            }
        }
    }
}

/// Frames recorded into the caller's encoder (`FrameRun::encode`) and reported with `Encoded::submitted`: the reports
/// come when the submission is waited for, whichever way, and a report of a frame whose encoder did not run is not made.
#[test]
fn an_encoded_frame_reports_when_its_submission_is_waited_for() {
    let device = Arc::new(common::device());
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let (mut batch, handles) = build_frames(&device, FrameTiming::Off).unwrap();
    for frame in 0..4u64 {
        let values = frame_inputs(frame);
        let mut run = common::drive(batch.begin()).unwrap();
        run.write(&handles.x, &values).unwrap();
        let ticket = run.ticket(&handles.z).unwrap();
        let mut encoder = device
            .wgpu_device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let before = device.gust_submissions();
        let encoded = run.encode(&mut encoder).unwrap();
        let index = device.wgpu_queue().submit([encoder.finish()]);
        assert_eq!(device.gust_submissions(), before, "the caller submits");
        let submitted = encoded.submitted(&index);
        if frame % 2 == 0 {
            submitted.wait().unwrap();
        } else {
            common::drive(submitted.finished()).unwrap();
        }
        assert_eq!(common::drive(ticket).unwrap(), frame_outputs(&values));
        check_frames_taken(&device, &[(frame, frame)]);
    }

    // A frame reported with a submission that did not carry its encoder (the encoder was dropped): nothing is read, the
    // buffers are retired, and the next frame reports as it should.
    let base = device.buffer_pool_stats();
    let values = frame_inputs(1);
    let mut run = common::drive(batch.begin()).unwrap();
    run.write(&handles.x, &values).unwrap();
    let mut recorded = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let encoded = run.encode(&mut recorded).unwrap();
    drop(recorded);
    let empty = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let index = device.wgpu_queue().submit([empty.finish()]);
    let submitted = encoded.submitted(&index);
    submitted.wait().unwrap();
    common::drive(submitted.finished()).unwrap();
    assert!(
        device.take_debug_launches().is_empty(),
        "the encoder never ran"
    );
    drop(submitted);
    drop(batch);
    let stats = device.buffer_pool_stats();
    if debug_build() {
        assert!(stats.retired > base.retired, "{stats:?} after {base:?}");
    }
}

/// The batch of a frame dropped before it was submitted: a frame recorded into the caller's encoder and dropped before
/// `submitted` retires the leases of its stages (the encoder may still bind them), and returns nothing to the pool
/// while the batch lives; the batch's own leases go when it is dropped. Nothing is reported.
#[test]
fn a_dropped_unsubmitted_batch_frame_retires_its_debug_buffers() {
    let device = Arc::new(common::device());
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let base = device.buffer_pool_stats();
    let (mut batch, handles) = build_frames(&device, FrameTiming::Off).unwrap();
    let built = device.buffer_pool_stats();
    // The two stages hold one buffer per debug dispatch and one for the header each: (2 + 1) + (1 + 1).
    let held: usize = if debug_build() { 5 } else { 0 };
    // A frame submitted and waited for first: no retirement.
    let mut run = common::drive(batch.begin()).unwrap();
    run.write(&handles.x, &frame_inputs(0)).unwrap();
    run.submit().unwrap().wait().unwrap();
    assert_eq!(device.buffer_pool_stats().retired, built.retired);
    drop(device.take_debug_launches());

    let mut run = common::drive(batch.begin()).unwrap();
    run.write(&handles.x, &frame_inputs(1)).unwrap();
    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let encoded = run.encode(&mut encoder).unwrap();
    drop(encoded);
    drop(encoder);
    assert_eq!(
        device.buffer_pool_stats().retired,
        built.retired,
        "the buffers are retired when the last owner of a stage's set goes"
    );
    drop(batch);
    let stats = device.buffer_pool_stats();
    assert_eq!(stats.retired, built.retired + held as u64, "{stats:?}");
    assert_eq!(stats.outstanding, base.outstanding, "{stats:?}");
    assert!(device.take_debug_launches().is_empty());
}

/// A stage of one dispatch of `flip` over `data`, as a library op prepares it, through the device's own `prepare_list`.
fn flip_stage(device: &HeadlessDevice, data: &GpuBuffer<u32>) -> Prepared {
    let bindings = [BufferBinding::read_write(data)];
    device
        .prepare_list(
            (),
            &[BufferDispatch::new(
                &assertions::flip::DESCRIPTOR,
                COUNT,
                &bindings,
            )],
        )
        .unwrap()
}

/// One frame of `stage` recorded into `encoder` as `FrameRun::encode` does: the hook, the stages, the frame's end.
fn record_stage_frame(
    device: &HeadlessDevice,
    stage: &Prepared,
    encoder: &mut wgpu::CommandEncoder,
) -> EncodedFrame {
    let mut frame = device.begin_frame().unwrap();
    device.frame_uploads(&mut frame, encoder).unwrap();
    device
        .frame_stages_begin(&mut frame, encoder, &[stage])
        .unwrap();
    device.frame_stages(encoder, &[stage]).unwrap();
    device.encoded_frame(frame, encoder).unwrap()
}

/// Frames of one stage recorded before any is waited for, as the D363 tests do for a prepared batch: four frames in
/// one encoder and one submission (clean, failing, clean, failing), waited for in the opposite order; then two frames in
/// two encoders submitted in the opposite order of their recording. Each frame reports the faults of its own run.
#[test]
fn overlapping_stage_frames_in_one_encoder_and_out_of_order_report_their_own_faults() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let data = flip_data(&device);
    let stage = flip_stage(&device, &data);
    let everything = every_element();

    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let before = device.gust_submissions();
    let encoded: Vec<_> = (0..4)
        .map(|_| record_stage_frame(&device, &stage, &mut encoder))
        .collect();
    assert_eq!(
        device.gust_submissions(),
        before,
        "recording submits nothing"
    );
    assert!(device.take_debug_launches().is_empty());
    let index = device.wgpu_queue().submit([encoder.finish()]);
    let submissions: Vec<_> = encoded
        .into_iter()
        .map(|encoded| device.encoded_submitted(encoded, &index))
        .collect();
    for submission in submissions.iter().rev() {
        device.wait(submission).unwrap();
    }
    let mut launches = device.take_debug_launches();
    if debug_build() {
        assert_eq!(launches.len(), 4);
        let read_order: Vec<u64> = launches.iter().map(|launch| launch.batch).collect();
        assert_eq!(read_order, [3, 2, 1, 0], "the order of the waits");
        launches.sort_by_key(|launch| launch.batch);
        for (frame, launch) in launches.iter().enumerate() {
            let failing: &[[u32; 3]] = if frame % 2 == 1 { &everything } else { &[] };
            check_launch(
                launch,
                (frame as u64, 0),
                "flip",
                failing,
                "gpu_assert!(data[i] < 100u32);",
            );
        }
    } else {
        assert!(launches.is_empty());
    }
    let expected: Vec<u32> = (0..COUNT).collect();
    assert_eq!(device.read_typed_buffer(&data).unwrap(), expected);

    // Recorded as A then B, run as B then A: B sees the clean data and A the flipped one.
    let record = || {
        let mut encoder = device
            .wgpu_device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let encoded = record_stage_frame(&device, &stage, &mut encoder);
        (encoder, encoded)
    };
    let (encoder_a, encoded_a) = record();
    let (encoder_b, encoded_b) = record();
    let index_b = device.wgpu_queue().submit([encoder_b.finish()]);
    let index_a = device.wgpu_queue().submit([encoder_a.finish()]);
    let submission_a = device.encoded_submitted(encoded_a, &index_a);
    let submission_b = device.encoded_submitted(encoded_b, &index_b);
    device.wait(&submission_a).unwrap();
    device.wait(&submission_b).unwrap();
    let launches = device.take_debug_launches();
    if !debug_build() {
        assert!(launches.is_empty());
        return;
    }
    assert_eq!(launches.len(), 2);
    check_launch(
        &launches[0],
        (4, 0),
        "flip",
        &everything,
        "gpu_assert!(data[i] < 100u32);",
    );
    check_launch(
        &launches[1],
        (5, 0),
        "flip",
        &[],
        "gpu_assert!(data[i] < 100u32);",
    );
    assert_eq!(device.read_typed_buffer(&data).unwrap(), expected);
}

/// What the pool sees of a stage with a debug kernel: its buffers (one per debug dispatch and the header) are held from
/// the seal until the stage and every frame that recorded it are gone. A frame recorded into an encoder and dropped
/// before the caller's submission retires them (the encoder may still bind them); a submitted one never does; a
/// submitted frame dropped unread loses its reports and returns the buffers.
#[test]
fn the_pool_sees_a_debug_stage_for_its_lifetime_and_its_frames() {
    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let data = flip_data(&device);
    let (held, held_retired): (usize, u64) = if debug_build() { (2, 2) } else { (0, 0) };
    let base = device.buffer_pool_stats();

    let stage = flip_stage(&device, &data);
    assert_eq!(
        device.buffer_pool_stats().outstanding,
        base.outstanding + held
    );
    drop(stage);
    let stats = device.buffer_pool_stats();
    assert_eq!(
        (stats.outstanding, stats.retired),
        (base.outstanding, base.retired)
    );

    // A frame recorded and dropped before any submission.
    let stage = flip_stage(&device, &data);
    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let encoded = record_stage_frame(&device, &stage, &mut encoder);
    drop(encoded);
    drop(encoder);
    drop(stage);
    let stats = device.buffer_pool_stats();
    assert_eq!(stats.outstanding, base.outstanding, "{stats:?}");
    assert_eq!(stats.retired, base.retired + held_retired, "{stats:?}");
    assert!(device.take_debug_launches().is_empty());

    // The stage dropped while a submitted frame is unread: the frame keeps the buffers, and reads them.
    let stage = flip_stage(&device, &data);
    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let encoded = record_stage_frame(&device, &stage, &mut encoder);
    let index = device.wgpu_queue().submit([encoder.finish()]);
    let submission = device.encoded_submitted(encoded, &index);
    drop(stage);
    assert_eq!(
        device.buffer_pool_stats().outstanding,
        base.outstanding + held,
        "the frame holds the buffers"
    );
    device.wait(&submission).unwrap();
    let stats = device.buffer_pool_stats();
    assert_eq!(stats.outstanding, base.outstanding, "{stats:?}");
    drop(submission);
    assert_eq!(
        stats.retired,
        base.retired + held_retired,
        "no new retirement: {stats:?}"
    );
    assert_eq!(
        device.take_debug_launches().len(),
        usize::from(debug_build())
    );

    // A submitted frame dropped unread loses its report, and returns the buffers once the stage is gone too.
    let stage = flip_stage(&device, &data);
    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let encoded = record_stage_frame(&device, &stage, &mut encoder);
    let index = device.wgpu_queue().submit([encoder.finish()]);
    let submission = device.encoded_submitted(encoded, &index);
    drop(submission);
    assert_eq!(
        device.buffer_pool_stats().outstanding,
        base.outstanding + held,
        "the stage still holds them"
    );
    drop(stage);
    let stats = device.buffer_pool_stats();
    assert_eq!(stats.outstanding, base.outstanding, "{stats:?}");
    assert_eq!(stats.retired, base.retired + held_retired, "{stats:?}");
    assert!(device.take_debug_launches().is_empty());
    assert_eq!(
        device.read_typed_buffer(&data).unwrap().len(),
        COUNT as usize
    );
}

/// On a device with a recorded loss, sealing a stage with a debug kernel is `Error::DeviceLost` before anything is
/// leased from the pool, and so is the build of a batch whose stage has one.
#[test]
fn a_lost_device_refuses_a_debug_stage_before_it_leases_anything() {
    if !debug_build() {
        return;
    }
    let device = Arc::new(common::device());
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let data = flip_data(&device);
    let bindings = [BufferBinding::read_write(&data)];
    let dispatches = [BufferDispatch::new(
        &assertions::flip::DESCRIPTOR,
        COUNT,
        &bindings,
    )];
    device.note_device_lost(wgpu::DeviceLostReason::Destroyed, "a test");
    let base = device.buffer_pool_stats();
    let refused = device
        .prepare_list((), &dispatches)
        .map(|_stage| ())
        .unwrap_err();
    assert!(matches!(refused, Error::DeviceLost { .. }), "{refused:?}");
    assert!(build_frames(&device, FrameTiming::Off).is_err());
    let after = device.buffer_pool_stats();
    assert_eq!(after.outstanding, base.outstanding, "{after:?}");
    assert_eq!(after.retired, base.retired, "{after:?}");
}

/// A `GpuSubmission` is `Clone`: waiters on its clones read the reports once, and a waiter that comes while the read is
/// going does not return before it ends. Four threads wait on clones of one frame's submission (blocking, then through
/// `completion`): between them the frame's report is taken exactly once, and a waiter that returns never finds the
/// report still missing.
#[test]
fn two_waiters_on_one_cloned_submission_read_the_reports_once_and_none_returns_early() {
    if !debug_build() {
        return;
    }
    let device = Arc::new(common::device());
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    // Every element fails the assert of `flip`: values of 500 and up.
    let values: Vec<u32> = (0..COUNT).map(|i| 500 + i).collect();
    let data = device.create_typed_buffer("flip data", &values, GpuBufferAccess::ReadWrite);
    let stage = flip_stage(&device, &data);
    let everything = every_element();
    for (round, asynchronous) in [(0u64, false), (1, true)] {
        let mut encoder = device
            .wgpu_device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let encoded = record_stage_frame(&device, &stage, &mut encoder);
        let index = device.wgpu_queue().submit([encoder.finish()]);
        let submission = device.encoded_submitted(encoded, &index);
        // (some waiter has taken the reports, the reports taken)
        let taken = std::sync::Mutex::new((false, Vec::new()));
        let barrier = std::sync::Barrier::new(4);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                let waiter = submission.clone();
                let (device, taken, barrier) = (&device, &taken, &barrier);
                scope.spawn(move || {
                    barrier.wait();
                    if asynchronous {
                        common::drive(device.completion(&waiter)).unwrap();
                    } else {
                        device.wait(&waiter).unwrap();
                    }
                    // Taking and noting are one step, so a waiter that finds nothing knows whether another has them.
                    let mut taken = taken.lock().unwrap();
                    let launches = device.take_debug_launches();
                    if launches.is_empty() {
                        assert!(
                            taken.0,
                            "a waiter returned before the reports were kept (round {round})"
                        );
                    } else {
                        taken.0 = true;
                        taken.1.extend(launches);
                    }
                });
            }
        });
        let (seen, launches) = taken.into_inner().unwrap();
        assert!(seen);
        assert_eq!(launches.len(), 1, "read once: {launches:?}");
        // `flip` moves the data below 100 after a failing round, so round 1 is clean.
        let failing: &[[u32; 3]] = if round == 0 { &everything } else { &[] };
        check_launch(
            &launches[0],
            (round, 0),
            "flip",
            failing,
            "gpu_assert!(data[i] < 100u32);",
        );
        drop(submission);
    }
}

#[gust::gpu_module]
mod counted_args {
    /// The args kernel of a counted stage: writes the grid of a launch of 16 groups of one invocation.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn write_grid(id: SV_DispatchThreadID, mut args: RWStructuredBuffer<uint>) {
        let i = id.x;
        args[i] = 16u32;
        args[i + 1u32] = 1u32;
        args[i + 2u32] = 1u32;
    }
}

/// A counted stage (`CountedDevice::prepare_counted`, indirect launch) whose two kernels are debug kernels: the args
/// kernel that writes the grid and the counted kernel launched from it. The stage leases a buffer for each, and a frame
/// reports both: the args kernel as dispatch 0 of the stage (clean) and the counted kernel as dispatch 1, with its
/// planted faults.
#[test]
fn a_counted_stage_with_debug_kernels_reports_the_args_and_the_counted_dispatch() {
    use gust::Call;
    use gust::batch::{CountedDevice, CountedLaunch};

    let device = common::device();
    eprintln!("debug_assert adapter: {}", device.adapter_info().name);
    let (input, outs) = buffers(&device, &input_values(), 1);
    let input = Arc::new(input);
    let out = Arc::new(outs.into_iter().next().unwrap());
    let count = Arc::new(device.create_typed_buffer("count", &[COUNT], GpuBufferAccess::ReadWrite));
    type Keep = (Arc<GpuBuffer<u32>>, Arc<GpuBuffer<u32>>);
    let base = device.buffer_pool_stats();
    let stage = device
        .prepare_counted(
            (Arc::clone(&input), Arc::clone(&out)),
            count,
            COUNT,
            1,
            CountedLaunch::Indirect,
            |keep: &Keep, extent: Extent| {
                // The extent is a placeholder at the seal (the grid is read on the GPU): independent lengths.
                Call::<HeadlessDevice, assertions::below_hundred, 2>::new_extent(
                    extent,
                    [
                        BufferBinding::read_only(&*keep.0).independent_length(),
                        BufferBinding::read_write(&*keep.1).independent_length(),
                    ],
                )
            },
            |_keep: &Keep, args: &GpuBuffer<u32>| {
                Call::<HeadlessDevice, counted_args::write_grid, 1>::new_extent(
                    Extent::new(1, 1, 1),
                    [BufferBinding::read_write(args).independent_length()],
                )
            },
        )
        .unwrap();
    if debug_build() {
        // A buffer and a header for each of the two debug kernels, and the args buffer the stage makes (not pooled).
        assert_eq!(
            device.buffer_pool_stats().outstanding,
            base.outstanding + 4,
            "the stage's leases"
        );
    }
    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let encoded = record_stage_frame(&device, &stage, &mut encoder);
    let index = device.wgpu_queue().submit([encoder.finish()]);
    let submission = device.encoded_submitted(encoded, &index);
    device.wait(&submission).unwrap();
    let launches = device.take_debug_launches();
    assert_eq!(device.read_typed_buffer(&*out).unwrap(), written_values());
    if !debug_build() {
        assert!(launches.is_empty());
        return;
    }
    assert_eq!(launches.len(), 2, "{launches:?}");
    // The args kernel's index sites are in bounds: clean.
    assert_eq!((launches[0].batch, launches[0].dispatch), (0, 0));
    assert!(launches[0].report.kernel.ends_with("write_grid"));
    assert!(launches[0].report.is_clean(), "{}", launches[0]);
    check_launch(
        &launches[1],
        (0, 1),
        "below_hundred",
        &failing_elements(),
        "gpu_assert!(input[i] < 100u32);",
    );
}

/// The variable that makes the test below a child process: its value says what the child.s reports hold: `faulty`, `logged` (log lines, no fault) or `clean`.
const CAP_CHILD: &str = "GUST_DBGFORMS_CAP_CHILD";

/// What the child does: a batch of 100 dispatches, one of 4096 (the first 100 reports go) and one of 100 more (100 more
/// go), none of them taken. The `logged` child sends 66 batches of 64. A dispatch of `input_values()` holds two faults; one of the values below 100 holds none.
fn cap_child(kind: &str) {
    let device = common::device();
    let values: Vec<u32> = if kind != "faulty" {
        (0..COUNT).collect()
    } else {
        input_values()
    };
    let (input, outs) = buffers(&device, &values, 1);
    let bindings = pair(&input, &outs[0]);
    let kernel = if kind == "logged" {
        &assertions::log_only::DESCRIPTOR
    } else {
        &assertions::below_hundred::DESCRIPTOR
    };
    let dispatch = BufferDispatch::new(kernel, COUNT, &bindings);
    // A log kernel's debug read-back is about 131 KB a dispatch, so a batch of 4096 of them would need a buffer over the
    // device's 256 MB maximum: the `logged` child pushes the same reports in 66 batches of 64 (4224 reports, 128 dropped).
    let schedule: Vec<(usize, u64)> = if kind == "logged" {
        (1..=66u64)
            .map(|n| (64, (64 * n).saturating_sub(4096)))
            .collect()
    } else {
        vec![(100, 0), (4096, 100), (100, 200)]
    };
    for (length, dropped) in schedule {
        device
            .submit_batch(&vec![dispatch; length])
            .unwrap()
            .wait()
            .unwrap();
        assert_eq!(device.debug_reports_dropped(), dropped, "after {length}");
    }
}

/// The stderr line of the report cap (m15.dbgforms, D403): the first dropped report that holds a fault prints one line
/// that names its batch and dispatch, however many are dropped after it, and a dropped clean report prints none. The
/// line goes to the process's stderr and nothing in the API reports it, so the test runs itself twice as child
/// processes, with `--nocapture`, and reads their stderr.
#[test]
fn the_report_cap_prints_one_stderr_line_for_a_dropped_fault_and_none_for_clean_reports() {
    if let Ok(kind) = std::env::var(CAP_CHILD) {
        cap_child(&kind);
        return;
    }
    assert!(debug_build(), "this test runs under GUST_DEBUG=1 only");
    let exe = std::env::current_exe().unwrap();
    for (kind, expected) in [("faulty", 1usize), ("logged", 1), ("clean", 0)] {
        let output = std::process::Command::new(&exe)
            .args([
                "the_report_cap_prints_one_stderr_line_for_a_dropped_fault_and_none_for_clean_reports",
                "--exact",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CAP_CHILD, kind)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "the {kind} child failed:\n{stderr}"
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            stdout.contains("1 passed"),
            "the {kind} child ran no test:\n{stdout}"
        );
        let lines: Vec<&str> = stderr
            .lines()
            .filter(|line| line.contains("GUST_DEBUG: the device keeps 4096 untaken reports"))
            .collect();
        assert_eq!(lines.len(), expected, "the {kind} child:\n{stderr}");
        if let Some(line) = lines.first() {
            assert!(line.contains("(batch 0, dispatch 0)"), "{line}");
            assert!(line.contains("take_debug_launches"), "{line}");
            assert!(line.contains("debug_reports_dropped"), "{line}");
        }
    }
}
