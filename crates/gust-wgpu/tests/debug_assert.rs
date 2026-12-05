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
use gust_wgpu::{
    BufferBinding, BufferDispatch, DebugLaunch, Error, GpuBuffer, GpuBufferAccess, GpuVec,
    HeadlessDevice, RenderUse, StagedGraph,
};

#[gust::gpu_module]
mod assertions {
    /// Copies `input + 1` to `out`, with no assert (a kernel with no hidden buffer, even with the switch on).
    #[kernel(workgroup_size(1, 1, 1))]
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

/// The launch paths that still cannot bind the debug buffer name it, each with the error it had before batches.
#[test]
fn the_launch_paths_that_cannot_bind_the_debug_buffer_still_name_it() {
    let handle = common::device_handle();
    let device: &HeadlessDevice = &handle;
    let values = input_values();
    let (input, outs) = buffers(device, &values, 1);
    let bindings = pair(&input, &outs[0]);
    let dispatch = BufferDispatch::new(&assertions::below_thousand::DESCRIPTOR, COUNT, &bindings);
    let timed = device.dispatch_batch_timed(&[dispatch]);
    let prepared = device.prepare_batch(&[dispatch]);
    let submitted_read = device.submit_batch_read(&[dispatch], &[], &outs[0]);
    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let encoded_read = device.encode_batch_read(&mut encoder, &[dispatch], &[], &outs[0]);
    let call = assertions::below_thousand::call(COUNT, &input, &outs[0]);
    let mut graph = StagedGraph::new();
    graph.run(&call);
    let staged = device.execute_graph(&graph);
    // An indirect dispatch: every binding independent, and a three-word arguments buffer.
    let args = GpuVec::<u32>::zeroed_with_use_on(&handle, 3, RenderUse::INDIRECT).unwrap();
    let indirect_bindings = [
        BufferBinding::read_only(&input).independent_length(),
        BufferBinding::read_write(&outs[0]).independent_length(),
    ];
    let indirect = device.encode_dispatch_indirect(
        &mut encoder,
        &BufferDispatch::new(
            &assertions::below_thousand::DESCRIPTOR,
            1,
            &indirect_bindings,
        ),
        args.as_buffer(),
        0,
    );
    if !debug_build() {
        assert!(timed.is_ok());
        assert!(prepared.is_ok());
        assert!(submitted_read.is_ok());
        assert!(encoded_read.is_ok());
        assert!(staged.is_ok());
        assert!(indirect.is_ok());
        return;
    }
    for (path, error) in [
        ("dispatch_batch_timed", timed.err()),
        ("prepare_batch", prepared.err()),
        ("submit_batch_read", submitted_read.err()),
        ("encode_batch_read", encoded_read.err()),
        ("execute_graph", staged.err()),
        ("encode_dispatch_indirect", indirect.err()),
    ] {
        match error {
            Some(Error::DebugPath { kernel }) => {
                assert!(kernel.ends_with("below_thousand"), "{path}: {kernel}");
            }
            other => panic!("{path}: expected DebugPath, got {other:?}"),
        }
    }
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
