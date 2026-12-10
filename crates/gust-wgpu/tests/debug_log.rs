//! `gpu_log!` on a real device (slice m14.g4log, step 2b, D238, D240): a log line is recorded with its site, the element
//! that logged it and its argument words, the host reads the lines after the dispatch (sorted by element, then site, then
//! values, never in GPU order), the first 4096 lines of a dispatch are kept and the rest are counted (GUST-R0004), and a
//! log never pushes a fault out of its own records or the other way round.
//!
//! The file builds with and without `GUST_DEBUG=1`, like `debug_assert.rs`, and is declared `test = false` in the manifest
//! for the same reason: it reads `GUST_DEBUG` at compile time, and only `Step::DebugGpu` runs it
//! (`GUST_DEBUG=1 cargo test -p gust-compute-wgpu --test debug_log`). Without the variable the logs emit nothing and each
//! test returns after saying so.

mod common;

use std::sync::Arc;

use gust::Extent;
use gust::batch::{Batch, D1, Empty, Op, OpDraft, Stage};
use gust::cpu::{CpuBuffer, CpuDevice};
use gust::debug::DebugReport;
use gust_wgpu::{
    BufferBinding, BufferDispatch, DebugLaunch, Error, GpuBuffer, GpuBufferAccess, HeadlessDevice,
    PreparedBatch, WgpuJob,
};

#[gust::gpu_module]
mod logs {
    /// One invocation logs each hole letter, two vectors, a four-word signed vector and a format with braces.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn scalars(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<uint>) {
        let three = 3i32;
        gpu_log!(
            "u {u} i {i} f {f} x {x}",
            7u32,
            0i32 - three,
            1.5f32,
            255u32
        );
        gpu_log!(
            "p {f2} q {u2}",
            Vec2::new(1.5f32, 0.0f32 - 2.0f32),
            UVec2::new(4u32, 5u32)
        );
        gpu_log!("w {i4}", IVec4::new(1i32, 0i32 - 2i32, three, 0i32 - 4i32));
        gpu_log!("braces {{{u}}}", 9u32);
        out[id.x] = 1u32;
    }

    /// Every invocation logs its id, and one of them (4999) fails an assert: the logs overflow, the fault must not be lost.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn flood(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<uint>) {
        gpu_log!("n {u}", id.x);
        gpu_assert!(id.x != 4999u32);
        out[id.x] = id.x;
    }

    /// Every invocation logs its id and nothing else: a race-free kernel with no assert, so that its CPU twin runs to the end
    /// (the twin of `flood` would panic at element 4999). Each line depends on its own element only.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn flood_plain(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<uint>) {
        gpu_log!("n {u}", id.x);
        out[id.x] = id.x;
    }

    /// Two hundred lines in the shape of a debugging session: a cell and a value derived from it.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn cells(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<uint>) {
        gpu_log!("cell {u} v {u}", id.x, id.x * 3u32);
        out[id.x] = id.x;
    }

    /// A three-dimensional launch (3 by 2 by 2): each invocation logs its own id as a vector.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn ids3(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<uint>) {
        gpu_log!("at {u3}", UVec3::new(id.x, id.y, id.z));
        out[(id.z * 2u32 + id.y) * 3u32 + id.x] = 1u32;
    }

    /// Several lines per element, written in the opposite order of the sort: two sites, and one site three times with
    /// descending values.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn ordered(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<uint>) {
        gpu_log!("second {u}", 100u32 - id.x);
        gpu_log!("first {u}", id.x);
        for k in 0u32..3u32 {
            gpu_log!("k {u}", 2u32 - k);
        }
        out[id.x] = 1u32;
    }

    /// An assert, a log and an indexed store in one kernel: the store goes out of range when the input is big.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn mixed(
        id: SV_DispatchThreadID,
        input: StructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        gpu_assert!(input[i] < 100u32);
        gpu_log!("in {u}", input[i]);
        out[input[i]] = 1u32;
    }

    /// Moves each element between the low half and the high half of the range of a thousand and logs it when it starts low.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn flip_log(id: SV_DispatchThreadID, mut data: RWStructuredBuffer<uint>) {
        let i = id.x;
        if data[i] < 100u32 {
            gpu_log!("low {u}", data[i]);
        }
        data[i] = (data[i] + 500u32) % 1000u32;
    }

    /// The same move with an assert and no log: a debug kernel of the plain kind.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn flip_plain(id: SV_DispatchThreadID, mut data: RWStructuredBuffer<uint>) {
        let i = id.x;
        gpu_assert!(data[i] < 100u32);
        data[i] = (data[i] + 500u32) % 1000u32;
    }
}

/// Whether this test binary was built with `GUST_DEBUG=1`.
fn debug_build() -> bool {
    option_env!("GUST_DEBUG") == Some("1")
}

const COUNT: u32 = 16;
const THIS_FILE: &str = "crates/gust-wgpu/tests/debug_log.rs";

/// The line and column (counted from 1) of the first `needle` after the first `anchor` in this file, so that the expected
/// site is read from the source and not from the macro (the anchor keeps the search clear of this function's own text, and
/// the needle is only the start of the statement, which rustfmt may break after).
fn position_of(anchor: &str, needle: &str) -> (u32, u32) {
    let source = include_str!("debug_log.rs");
    let from = source.find(anchor).expect("the anchor is in this file");
    let at = from + source[from..].find(needle).expect("the needle follows");
    let line = source[..at].matches('\n').count() as u32 + 1;
    let column = (at - source[..at].rfind('\n').map_or(0, |newline| newline + 1)) as u32 + 1;
    (line, column)
}

/// True in a debug build; otherwise says why the test did nothing.
fn switch_on(test: &str) -> bool {
    if debug_build() {
        return true;
    }
    eprintln!("debug_log {test}: GUST_DEBUG is not set, the logs emitted nothing (switch off)");
    false
}

fn buffer(device: &HeadlessDevice, values: &[u32]) -> GpuBuffer<u32> {
    device.create_typed_buffer("log buffer", values, GpuBufferAccess::ReadWrite)
}

/// One batch of `dispatches`, run and waited for, and the launches it reported.
fn run_batch(device: &HeadlessDevice, dispatches: &[BufferDispatch<'_>]) -> Vec<DebugLaunch> {
    device.submit_batch(dispatches).unwrap().wait().unwrap();
    device.take_debug_launches()
}

/// The one report of one dispatch of `kernel` over `extent` with one read-write buffer of `len` zeros.
fn run_one(
    device: &HeadlessDevice,
    kernel: &gust::KernelDescriptor,
    extent: Extent,
    len: usize,
) -> DebugReport {
    let out = buffer(device, &vec![0u32; len]);
    let bindings = [BufferBinding::read_write(&out)];
    let mut launches = run_batch(
        device,
        &[BufferDispatch::new_extent(kernel, extent, &bindings)],
    );
    assert_eq!(launches.len(), 1, "one dispatch, one report");
    launches.remove(0).report
}

/// `(element, site id, text)` of every recorded line of `report`, in the report's order.
fn rows(report: &DebugReport) -> Vec<([u32; 3], u32, String)> {
    report
        .logs
        .iter()
        .map(|line| (line.element, line.site.id, line.text()))
        .collect()
}

/// The lines `flip_log` writes over `COUNT` elements that start low: element `e` logs `low e`.
fn low_rows() -> Vec<([u32; 3], u32, String)> {
    (0..COUNT)
        .map(|element| ([element, 0, 0], 0, format!("low {element}")))
        .collect()
}

#[test]
fn one_invocation_logs_every_letter_a_vector_and_braces_with_exact_text() {
    if !switch_on("letters") {
        assert!(logs::scalars::DESCRIPTOR.debug_logs.is_empty());
        return;
    }
    let device = common::device();
    eprintln!("debug_log adapter: {}", device.adapter_info().name);
    let report = run_one(&device, &logs::scalars::DESCRIPTOR, Extent::new(1, 1, 1), 1);
    eprintln!("debug_log letters report:\n{report}");
    assert!(report.is_clean(), "no fault: {report}");
    assert!(report.has_logs());
    assert_eq!(report.log_attempts, 4);
    assert_eq!(
        rows(&report),
        [
            ([0, 0, 0], 0, "u 7 i -3 f 1.5 x 0xff".to_owned()),
            ([0, 0, 0], 1, "p (1.5, -2) q (4, 5)".to_owned()),
            ([0, 0, 0], 2, "w (1, -2, 3, -4)".to_owned()),
            ([0, 0, 0], 3, "braces {9}".to_owned()),
        ]
    );
    // The sites are the ones written in this file, in source order, with the format as written.
    let first = position_of("let three = 3i32;", "gpu_log!(");
    let first_site = &report.logs[0].site;
    assert_eq!((first_site.line, first_site.column), first);
    assert_eq!(first_site.file, THIS_FILE);
    assert_eq!(first_site.format, "u {u} i {i} f {f} x {x}");
    assert_eq!(
        report.logs[0].to_string(),
        format!(
            "{THIS_FILE}:{}:{}: element (0, 0, 0): u 7 i -3 f 1.5 x 0xff",
            first.0, first.1
        )
    );
    assert_eq!(logs::scalars::DESCRIPTOR.debug_logs.len(), 4);
    // Logs are no faults: the report is clean and its text has no R-code line.
    assert!(!report.to_string().contains("GUST-R000"), "{report}");
}

#[test]
fn more_than_4096_logs_keep_4096_count_the_rest_and_name_r0004() {
    if !switch_on("overflow") {
        return;
    }
    let device = common::device();
    eprintln!("debug_log adapter: {}", device.adapter_info().name);
    let report = run_one(
        &device,
        &logs::flood::DESCRIPTOR,
        Extent::new(5000, 1, 1),
        5000,
    );
    assert_eq!(report.log_attempts, 5000, "every attempt is counted");
    assert_eq!(
        report.logs.len(),
        4096,
        "the first 4096 by arrival are kept"
    );
    // Whatever the arrival order was, the kept lines are distinct invocations and each carries its own id, sorted.
    let elements: Vec<u32> = report.logs.iter().map(|line| line.element[0]).collect();
    assert!(
        elements.windows(2).all(|pair| pair[0] < pair[1]),
        "sorted, distinct"
    );
    for line in &report.logs {
        assert_eq!(line.text(), format!("n {}", line.element[0]));
        assert!(line.element[0] < 5000);
    }
    let text = report.to_string();
    assert!(
        text.ends_with("\n  GUST-R0004 log lines dropped: 904 (capacity 4096)"),
        "{}",
        &text[text.len().saturating_sub(120)..]
    );
    // The log overflow did not push the one failed assert out of the fault records.
    assert_eq!(report.attempts, 1, "{}", &text[..120.min(text.len())]);
    assert_eq!(report.faults.len(), 1);
    assert_eq!(report.faults[0].element, [4999, 0, 0]);
    assert!(!text.contains("R0005"), "no fault was dropped");
}

#[test]
fn two_hundred_lines_are_all_read_sorted_with_nothing_dropped() {
    if !switch_on("s5") {
        return;
    }
    let device = common::device();
    eprintln!("debug_log adapter: {}", device.adapter_info().name);
    let report = run_one(
        &device,
        &logs::cells::DESCRIPTOR,
        Extent::new(200, 1, 1),
        200,
    );
    assert!(report.is_clean(), "{}", report.faults.len());
    assert_eq!((report.log_attempts, report.logs.len()), (200, 200));
    for (index, line) in report.logs.iter().enumerate() {
        let id = index as u32;
        // Sorted by element, and the element is the id of the invocation that logged it (the line says so itself).
        assert_eq!(line.element, [id, 0, 0]);
        assert_eq!(line.text(), format!("cell {id} v {}", id * 3));
        assert_eq!(line.words[..2], [id, id * 3]);
        assert_eq!(line.words[2..], [0, 0]);
    }
    assert!(!report.to_string().contains("R0004"));
    eprintln!(
        "debug_log s5: 200 lines read, first `{}`, last `{}`",
        report.logs[0], report.logs[199]
    );
}

#[test]
fn a_three_dimensional_launch_logs_each_lines_own_element() {
    if !switch_on("ids3") {
        return;
    }
    let device = common::device();
    eprintln!("debug_log adapter: {}", device.adapter_info().name);
    let report = run_one(&device, &logs::ids3::DESCRIPTOR, Extent::new(3, 2, 2), 12);
    assert!(report.is_clean());
    assert_eq!((report.log_attempts, report.logs.len()), (12, 12));
    let mut expected = Vec::new();
    for x in 0..3u32 {
        for y in 0..2u32 {
            for z in 0..2u32 {
                expected.push([x, y, z]);
            }
        }
    }
    // Sorted by (x, y, z) as a tuple, which is the order the loops above write.
    let found: Vec<[u32; 3]> = report.logs.iter().map(|line| line.element).collect();
    assert_eq!(found, expected);
    for line in &report.logs {
        // The three argument words are the invocation's own id: the element of the record equals the logged vector.
        assert_eq!(line.words[..3], line.element, "{line}");
        let [x, y, z] = line.element;
        assert_eq!(line.text(), format!("at ({x}, {y}, {z})"));
    }
}

#[test]
fn lines_are_ordered_by_element_then_site_then_values_whatever_their_arrival() {
    if !switch_on("ordered") {
        return;
    }
    let device = common::device();
    eprintln!("debug_log adapter: {}", device.adapter_info().name);
    let report = run_one(&device, &logs::ordered::DESCRIPTOR, Extent::new(3, 1, 1), 3);
    assert_eq!((report.log_attempts, report.logs.len()), (15, 15));
    // Site 0 is the `second` log (written first), site 1 the `first` one, site 2 the loop. In one invocation the loop logs
    // 2, 1, 0 in that order; the report sorts them 0, 1, 2.
    let mut expected = Vec::new();
    for element in 0..3u32 {
        expected.push(([element, 0, 0], 0, format!("second {}", 100 - element)));
        expected.push(([element, 0, 0], 1, format!("first {element}")));
        for value in 0..3u32 {
            expected.push(([element, 0, 0], 2, format!("k {value}")));
        }
    }
    assert_eq!(rows(&report), expected);
}

#[test]
fn an_assert_a_log_and_an_index_fault_in_one_kernel_keep_separate_cursors() {
    if !switch_on("mixed") {
        return;
    }
    let device = common::device();
    eprintln!("debug_log adapter: {}", device.adapter_info().name);
    let launch = |inputs: &[u32]| {
        let input = buffer(&device, inputs);
        let out = buffer(&device, &vec![0u32; inputs.len()]);
        let bindings = [
            BufferBinding::read_only(&input),
            BufferBinding::read_write(&out),
        ];
        let mut launches = run_batch(
            &device,
            &[BufferDispatch::new(
                &logs::mixed::DESCRIPTOR,
                inputs.len() as u32,
                &bindings,
            )],
        );
        assert_eq!(launches.len(), 1);
        launches.remove(0).report
    };
    // Forty elements fail the assert and the store: 80 faults against a capacity of 16, 40 lines against 4096.
    let report = launch(&[500u32; 40]);
    eprintln!(
        "debug_log mixed report (first lines):\n{}",
        report
            .to_string()
            .lines()
            .take(6)
            .collect::<Vec<_>>()
            .join("\n")
    );
    assert_eq!(
        report.attempts, 80,
        "an assert and an index fault per element"
    );
    assert_eq!(report.faults.len(), 16, "the faults fill their own region");
    assert_eq!(
        (report.log_attempts, report.logs.len()),
        (40, 40),
        "no log is lost to the faults"
    );
    for (index, line) in report.logs.iter().enumerate() {
        assert_eq!(line.element, [index as u32, 0, 0]);
        assert_eq!(line.text(), "in 500");
    }
    let text = report.to_string();
    assert!(
        text.contains("GUST-R0005 faults dropped: 64 (capacity 16)"),
        "{text}"
    );
    assert!(!text.contains("R0004"));
    // Three failing elements: all six faults and all forty lines are there.
    let mut inputs: Vec<u32> = (0..40).collect();
    for failing in [3usize, 17, 30] {
        inputs[failing] = 500;
    }
    let report = launch(&inputs);
    assert_eq!(report.attempts, 6);
    assert_eq!(report.faults.len(), 6);
    assert_eq!((report.log_attempts, report.logs.len()), (40, 40));
    let texts: Vec<String> = report.logs.iter().map(|line| line.text()).collect();
    let expected: Vec<String> = inputs.iter().map(|value| format!("in {value}")).collect();
    assert_eq!(texts, expected);
    assert!(!report.to_string().contains("R0005"));
}

/// The three-dispatch batch of the tests below over `a`, `b` and `c`: a log kernel, a plain debug kernel, a log kernel.
fn mixed_dispatches<'a>(bindings: &'a [[BufferBinding<'a>; 1]; 3]) -> [BufferDispatch<'a>; 3] {
    [
        BufferDispatch::new(&logs::flip_log::DESCRIPTOR, COUNT, &bindings[0]),
        BufferDispatch::new(&logs::flip_plain::DESCRIPTOR, COUNT, &bindings[1]),
        BufferDispatch::new(&logs::flip_log::DESCRIPTOR, COUNT, &bindings[2]),
    ]
}

/// `COUNT` elements, all low (`0..COUNT`) or all high (`500..`).
fn level(device: &HeadlessDevice, high: bool) -> GpuBuffer<u32> {
    let base = if high { 500 } else { 0 };
    buffer(device, &(0..COUNT).map(|i| base + i).collect::<Vec<_>>())
}

#[test]
fn a_batch_of_log_and_plain_kernels_reports_the_logs_only_of_the_log_kernels() {
    if !switch_on("mixed batch") {
        return;
    }
    let device = common::device();
    eprintln!("debug_log adapter: {}", device.adapter_info().name);
    let (a, b, c) = (
        level(&device, false),
        level(&device, false),
        level(&device, true),
    );
    let bindings = [
        [BufferBinding::read_write(&a)],
        [BufferBinding::read_write(&b)],
        [BufferBinding::read_write(&c)],
    ];
    let launches = run_batch(&device, &mixed_dispatches(&bindings));
    assert_eq!(launches.len(), 3);
    for (dispatch, launch) in launches.iter().enumerate() {
        assert_eq!((launch.batch, launch.dispatch), (0, dispatch), "{launch}");
    }
    // The first log kernel starts low: all its lines. The plain kernel starts low too: clean, and no log region at all.
    assert!(launches[0].report.kernel.ends_with("flip_log"));
    assert_eq!(rows(&launches[0].report), low_rows());
    assert_eq!(launches[0].report.log_attempts, COUNT);
    assert!(launches[1].report.kernel.ends_with("flip_plain"));
    assert!(launches[1].report.is_clean(), "{}", launches[1]);
    assert!(!launches[1].report.has_logs() && launches[1].report.logs.is_empty());
    assert_eq!(
        launches[1].report.to_string(),
        format!("{}: no fault recorded", launches[1].report.kernel)
    );
    // The second log kernel starts high: it logs nothing, and its report is clean with no lines.
    assert!(launches[2].report.is_clean());
    assert!(!launches[2].report.has_logs(), "{}", launches[2]);
}

#[test]
fn a_prepared_batch_of_log_and_plain_kernels_resets_both_headers_every_frame() {
    if !switch_on("prepared mixed") {
        return;
    }
    let device = common::device();
    eprintln!("debug_log adapter: {}", device.adapter_info().name);
    // A and B start low, C starts high; each frame flips every element, so A logs on even frames and C on odd ones, and
    // the plain kernel B fails its assert on odd frames. A quiet frame after a noisy one is clean (the reset at work).
    let (a, b, c) = (
        level(&device, false),
        level(&device, false),
        level(&device, true),
    );
    let bindings = [
        [BufferBinding::read_write(&a)],
        [BufferBinding::read_write(&b)],
        [BufferBinding::read_write(&c)],
    ];
    let base = device.buffer_pool_stats();
    let prepared = device.prepare_batch(&mixed_dispatches(&bindings)).unwrap();
    let after_setup = device.buffer_pool_stats();
    assert_eq!(
        after_setup.outstanding,
        base.outstanding + 3 + 2,
        "three leases and the two constant headers (plain and with logs): {after_setup:?}"
    );
    for frame in 0..6u64 {
        if frame % 3 == 1 {
            encode_and_submit(&device, &prepared).wait().unwrap();
        } else {
            device.submit_prepared(&prepared).unwrap().wait().unwrap();
        }
        let launches = device.take_debug_launches();
        assert_eq!(launches.len(), 3, "frame {frame}");
        let even = frame % 2 == 0;
        for (dispatch, launch) in launches.iter().enumerate() {
            assert_eq!(
                (launch.batch, launch.dispatch),
                (frame, dispatch),
                "{launch}"
            );
        }
        let (log_a, plain, log_c) = (
            &launches[0].report,
            &launches[1].report,
            &launches[2].report,
        );
        // A logs when low (even frames), C when low (odd frames); the other reports no line at all.
        let (noisy, quiet) = if even { (log_a, log_c) } else { (log_c, log_a) };
        assert_eq!(rows(noisy), low_rows(), "frame {frame}");
        assert_eq!(noisy.log_attempts, COUNT, "frame {frame}");
        assert!(noisy.is_clean(), "frame {frame}: {noisy}");
        assert!(
            quiet.logs.is_empty() && quiet.log_attempts == 0,
            "frame {frame}: {quiet}"
        );
        assert!(quiet.is_clean());
        // The plain kernel starts low on even frames (passes) and high on odd frames (fails every element).
        assert!(!plain.has_logs());
        assert_eq!(
            plain.attempts,
            if even { 0 } else { COUNT },
            "frame {frame}"
        );
        let stats = device.buffer_pool_stats();
        assert_eq!(stats.outstanding, after_setup.outstanding, "frame {frame}");
        assert_eq!(stats.misses, after_setup.misses, "frame {frame}: {stats:?}");
    }
    drop(prepared);
    assert_eq!(device.buffer_pool_stats().outstanding, base.outstanding);
}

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

/// A prepared batch of the one-dispatch `flip_log` kernel over `data`.
fn flip_log_batch(device: &HeadlessDevice, data: &GpuBuffer<u32>) -> PreparedBatch {
    let bindings = [BufferBinding::read_write(data)];
    device
        .prepare_batch(&[BufferDispatch::new(
            &logs::flip_log::DESCRIPTOR,
            COUNT,
            &bindings,
        )])
        .unwrap()
}

/// Checks that `launch` is the report of `flip_log` at dispatch 0 of `batch`, with `lines` or none.
fn check_flip(launch: &DebugLaunch, batch: u64, lines: bool) {
    assert_eq!((launch.batch, launch.dispatch), (batch, 0), "{launch}");
    assert!(launch.report.kernel.ends_with("flip_log"), "{launch}");
    assert!(launch.report.is_clean(), "{launch}");
    if lines {
        assert_eq!(rows(&launch.report), low_rows(), "{launch}");
        assert_eq!(launch.report.log_attempts, COUNT, "{launch}");
    } else {
        assert!(
            launch.report.logs.is_empty() && launch.report.log_attempts == 0,
            "{launch}"
        );
    }
}

/// Frames recorded before any is waited for: four in one encoder (low, high, low, high: lines, none, lines, none), their
/// jobs waited for in the opposite order; then two frames in two encoders submitted in the opposite order of their
/// recording. Each frame reports the lines of its own run, with its own batch number.
#[test]
fn overlapping_prepared_frames_report_their_own_lines() {
    if !switch_on("overlap") {
        return;
    }
    let device = common::device();
    eprintln!("debug_log adapter: {}", device.adapter_info().name);
    let data = level(&device, false);
    let prepared = flip_log_batch(&device, &data);
    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let jobs: Vec<_> = (0..4)
        .map(|_| device.encode_prepared(&mut encoder, &prepared).unwrap())
        .collect();
    assert!(device.take_debug_launches().is_empty());
    let index = device.wgpu_queue().submit([encoder.finish()]);
    let jobs: Vec<_> = jobs.into_iter().map(|job| job.submitted(&index)).collect();
    for job in jobs.iter().rev() {
        job.wait().unwrap();
    }
    let mut launches = device.take_debug_launches();
    assert_eq!(launches.len(), 4);
    let read_order: Vec<u64> = launches.iter().map(|launch| launch.batch).collect();
    assert_eq!(read_order, [3, 2, 1, 0], "the order of the waits");
    launches.sort_by_key(|launch| launch.batch);
    for (frame, launch) in launches.iter().enumerate() {
        check_flip(launch, frame as u64, frame % 2 == 0);
    }
    // Recorded as A then B, run as B then A: B sees the low data (lines) and A the flipped one (none).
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
    assert_eq!(launches.len(), 2);
    check_flip(&launches[0], 4, false);
    check_flip(&launches[1], 5, true);
}

#[test]
fn a_lost_device_refuses_a_log_batch_before_it_leases_anything() {
    if !switch_on("lost") {
        return;
    }
    let device = common::device();
    eprintln!("debug_log adapter: {}", device.adapter_info().name);
    let data = level(&device, false);
    let bindings = [BufferBinding::read_write(&data)];
    let dispatches = [BufferDispatch::new(
        &logs::flip_log::DESCRIPTOR,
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

/// Kill rule 1 on the device: a debug kernel without a log leases exactly the buffer and the header it did before logs
/// existed (136 and 8 words), and a log kernel the larger buffer and its own header. Read from the pool of a fresh device:
/// what a prepared batch holds goes back to the idle lists when it is dropped.
#[test]
fn a_plain_debug_kernel_keeps_its_lease_size_and_a_log_kernel_leases_the_log_buffer() {
    if !switch_on("lease sizes") {
        return;
    }
    let device = common::device();
    eprintln!("debug_log adapter: {}", device.adapter_info().name);
    let data = level(&device, false);
    let bindings = [BufferBinding::read_write(&data)];
    let held_by = |kernel: &gust::KernelDescriptor| {
        let before = device.buffer_pool_stats();
        let prepared = device
            .prepare_batch(&[BufferDispatch::new(kernel, COUNT, &bindings)])
            .unwrap();
        let held = device.buffer_pool_stats();
        assert_eq!(
            held.outstanding,
            before.outstanding + 2,
            "a lease and a header: {held:?}"
        );
        drop(prepared);
        let after = device.buffer_pool_stats();
        assert_eq!(after.outstanding, before.outstanding);
        (
            after.returned - before.returned,
            after.free_bytes - before.free_bytes,
            held.hits - before.hits,
            held.misses - before.misses,
        )
    };
    let (returned, bytes, _, _) = held_by(&logs::flip_plain::DESCRIPTOR);
    eprintln!("debug_log lease sizes: plain kernel returns {returned} buffers, {bytes} bytes");
    assert_eq!(returned, 2);
    assert_eq!(
        bytes,
        ((gust::debug::BUFFER_WORDS + gust::debug::HEADER_WORDS) * 4) as u64,
        "136 words of lease and 8 of header, byte for byte what it was"
    );
    let (returned, bytes, hits, misses) = held_by(&logs::flip_log::DESCRIPTOR);
    eprintln!(
        "debug_log lease sizes: log kernel returns {returned} buffers, {bytes} bytes ({hits} hit, {misses} miss)"
    );
    assert_eq!(returned, 2);
    // The lease (131,616 bytes) is a pool miss and comes back in the 256 KiB class. The header (32 bytes) is a pool hit:
    // the plain step above returned a buffer of its class, so it adds no new bytes to the idle lists.
    assert_eq!(
        bytes,
        ((gust::debug::LOG_BUFFER_WORDS * 4) as u64).next_power_of_two(),
        "the lease rounded to its class; the header recycled one the plain step had returned"
    );
    assert_eq!(
        (misses, hits),
        (1, 1),
        "the lease is a miss, the header a hit"
    );
}

/// The one report the CPU twin of a log kernel keeps for one launch: `run` launches the kernel on a fresh `CpuDevice` over
/// an output buffer of `len` zeros.
fn twin_one(len: usize, run: impl FnOnce(&CpuDevice, &CpuBuffer<u32>)) -> DebugReport {
    let cpu = CpuDevice::new();
    let out = cpu.buffer(&vec![0u32; len]);
    run(&cpu, &out);
    let mut reports = cpu.take_debug_reports();
    assert_eq!(reports.len(), 1, "one launch, one report: {reports:?}");
    assert!(cpu.take_debug_reports().is_empty(), "the list was emptied");
    reports.remove(0)
}

/// The GPU's report and the twin's are the same report: the same kernel name, counts, lines (site, element, words) in the
/// same order and the same text.
fn assert_same_report(name: &str, gpu: &DebugReport, twin: &DebugReport) {
    eprintln!(
        "debug_log twin {name}: gpu {} lines of {}, twin {} lines of {}",
        gpu.logs.len(),
        gpu.log_attempts,
        twin.logs.len(),
        twin.log_attempts
    );
    assert_eq!(twin.kernel, gpu.kernel, "{name}");
    assert_eq!(twin.log_attempts, gpu.log_attempts, "{name}");
    assert_eq!(twin.logs, gpu.logs, "{name}: the lines");
    assert_eq!(twin.to_string(), gpu.to_string(), "{name}: the text");
    assert_eq!(twin, gpu, "{name}: the whole report");
}

#[test]
fn gpu_and_twin_lines_are_equal_for_race_free_kernels() {
    if !switch_on("twin-equal") {
        return;
    }
    let device = common::device();
    eprintln!("debug_log adapter: {}", device.adapter_info().name);
    // Each element logs by its own id and shares nothing with another, so what the GPU records does not depend on arrival.
    let extent = Extent::new(1, 1, 1);
    assert_same_report(
        "scalars",
        &run_one(&device, &logs::scalars::DESCRIPTOR, extent, 1),
        &twin_one(1, |cpu, out| {
            logs::scalars::dispatch_extent(cpu, extent, out).unwrap();
        }),
    );
    let extent = Extent::new(200, 1, 1);
    assert_same_report(
        "cells",
        &run_one(&device, &logs::cells::DESCRIPTOR, extent, 200),
        &twin_one(200, |cpu, out| {
            logs::cells::dispatch_extent(cpu, extent, out).unwrap();
        }),
    );
    let extent = Extent::new(3, 2, 2);
    assert_same_report(
        "ids3",
        &run_one(&device, &logs::ids3::DESCRIPTOR, extent, 12),
        &twin_one(12, |cpu, out| {
            logs::ids3::dispatch_extent(cpu, extent, out).unwrap();
        }),
    );
    let extent = Extent::new(3, 1, 1);
    let ordered = run_one(&device, &logs::ordered::DESCRIPTOR, extent, 3);
    assert_eq!(ordered.log_attempts, 15);
    assert_same_report(
        "ordered",
        &ordered,
        &twin_one(3, |cpu, out| {
            logs::ordered::dispatch_extent(cpu, extent, out).unwrap();
        }),
    );
    // Exactly the capacity: every line fits, so the kept set is every line and equal on both.
    let extent = Extent::new(4096, 1, 1);
    let full = run_one(&device, &logs::flood_plain::DESCRIPTOR, extent, 4096);
    assert_eq!((full.log_attempts, full.logs.len()), (4096, 4096));
    assert_same_report(
        "flood_plain at the capacity",
        &full,
        &twin_one(4096, |cpu, out| {
            logs::flood_plain::dispatch_extent(cpu, extent, out).unwrap();
        }),
    );
}

#[test]
fn past_the_capacity_gpu_and_twin_agree_on_the_counts_and_the_r0004_line_only() {
    if !switch_on("twin-overflow") {
        return;
    }
    let device = common::device();
    eprintln!("debug_log adapter: {}", device.adapter_info().name);
    // The GPU keeps the first 4096 lines by arrival, which no rule fixes: which 4096 of the 5000 elements it keeps is not
    // compared. The twin is sequential and keeps elements 0 to 4095.
    let extent = Extent::new(5000, 1, 1);
    let gpu = run_one(&device, &logs::flood_plain::DESCRIPTOR, extent, 5000);
    let twin = twin_one(5000, |cpu, out| {
        logs::flood_plain::dispatch_extent(cpu, extent, out).unwrap();
    });
    for (name, report) in [("gpu", &gpu), ("twin", &twin)] {
        assert_eq!(report.log_attempts, 5000, "{name}");
        assert_eq!(report.logs.len(), 4096, "{name}");
        assert!(report.is_clean(), "{name}");
        let text = report.to_string();
        assert_eq!(
            text.lines().last(),
            Some("  GUST-R0004 log lines dropped: 904 (capacity 4096)"),
            "{name}"
        );
        assert!(!text.contains("R0005"), "{name}");
        // Whatever it kept, a line is its own element's: `n <element>`, once per element.
        let mut seen = std::collections::HashSet::new();
        for line in &report.logs {
            assert_eq!(line.text(), format!("n {}", line.element[0]), "{name}");
            assert!(
                line.element[0] < 5000 && seen.insert(line.element),
                "{name}"
            );
        }
    }
    assert_eq!(
        twin.to_string().lines().last(),
        gpu.to_string().lines().last()
    );
    let kept: Vec<u32> = twin.logs.iter().map(|line| line.element[0]).collect();
    assert_eq!(
        kept,
        (0..4096).collect::<Vec<u32>>(),
        "the twin keeps the first 4096 in element order"
    );
    eprintln!("debug_log twin overflow: both 4096 of 5000 kept, R0004 names 904");
}

#[test]
fn the_twin_of_a_log_kernel_records_lines_only_under_the_switch() {
    // Needs no adapter. Only the switch-on branch runs here; the switch-off path is pinned by the `gust` unit test.
    let twin = twin_one_maybe(200, |cpu, out| {
        logs::cells::dispatch_extent(cpu, Extent::new(200, 1, 1), out).unwrap();
    });
    if debug_build() {
        let report = twin.expect("the switch is on: one report for the launch");
        assert_eq!((report.log_attempts, report.logs.len()), (200, 200));
        assert_eq!(report.logs[7].text(), "cell 7 v 21");
        assert!(!logs::cells::DESCRIPTOR.debug_logs.is_empty());
    } else {
        // Kill rule 4: no scope, no report, and the kernel still ran.
        assert!(twin.is_none(), "{twin:?}");
        assert!(logs::cells::DESCRIPTOR.debug_logs.is_empty());
    }
}

/// [`twin_one`] for a switch that may be off: `None` when the device kept no report.
fn twin_one_maybe(
    len: usize,
    run: impl FnOnce(&CpuDevice, &CpuBuffer<u32>),
) -> Option<DebugReport> {
    let cpu = CpuDevice::new();
    let out = cpu.buffer(&vec![0u32; len]);
    run(&cpu, &out);
    assert_eq!(
        out.read(),
        (0..len as u32).collect::<Vec<u32>>(),
        "the kernel ran either way"
    );
    let mut reports = cpu.take_debug_reports();
    assert!(reports.len() <= 1, "{reports:?}");
    reports.pop()
}

/// A debug batch whose read-back would be larger than the device's `max_buffer_size` (m15.dbgbig): a batch of 4096
/// `gpu_log!` dispatches needs 539 MB of read-back on a device with a 256 MB limit, and was a wgpu validation panic. Every
/// route that leases the batch's buffers refuses it with the `DeviceLimit` error that names the dispatches, the bytes and
/// the limit, before any debug buffer is leased or copied; the device runs the next batch as it did. The device is opened
/// with a lowered limit, so a handful of dispatches are over it.
#[test]
fn a_debug_batch_over_the_read_back_limit_is_refused_with_a_named_error() {
    if !switch_on("read-back limit") {
        return;
    }
    let device = lowered_device(300_000);
    eprintln!("debug_log adapter: {}", device.adapter_info().name);
    let limit = device.limits().max_buffer_size;
    assert_eq!(limit, 300_000);
    let lease = (gust::debug::LOG_BUFFER_WORDS * 4) as u64;
    // Two leases fit, three do not.
    let count = (limit / lease + 1) as usize;
    assert_eq!(count, 3);
    let data = level(&device, false);
    let bindings = [BufferBinding::read_write(&data)];
    let dispatches: Vec<BufferDispatch<'_>> = (0..count)
        .map(|_| BufferDispatch::new(&logs::flip_log::DESCRIPTOR, COUNT, &bindings))
        .collect();
    let base = device.buffer_pool_stats();
    let check = |refused: Error| {
        let Error::DeviceLimit {
            kernel,
            limit: name,
            requested,
            maximum,
        } = &refused
        else {
            panic!("{refused:?}");
        };
        assert_eq!(*name, "max_buffer_size");
        assert_eq!(*requested, count as u64 * lease);
        assert_eq!(*maximum, limit);
        assert!(
            kernel.contains(&format!("{count} debug dispatches")),
            "{kernel}"
        );
        let text = refused.to_string();
        assert!(text.contains("split the batch"), "{text}");
        eprintln!("debug_log read-back limit: {text}");
    };
    check(device.submit_batch(&dispatches).map(|_job| ()).unwrap_err());
    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    check(
        device
            .encode_batch(&mut encoder, &dispatches)
            .map(|_job| ())
            .unwrap_err(),
    );
    check(
        device
            .prepare_batch(&dispatches)
            .map(|_batch| ())
            .unwrap_err(),
    );
    let after = device.buffer_pool_stats();
    assert_eq!(after.outstanding, base.outstanding, "{after:?}");
    assert_eq!(after.misses, base.misses, "nothing was leased: {after:?}");
    assert!(device.take_debug_launches().is_empty());
    // The device is as it was: a batch within the limit runs and reports in order.
    let launches = run_batch(&device, &dispatches[..2]);
    assert_eq!(launches.len(), 2);
    assert!(
        launches
            .iter()
            .all(|launch| launch.report.kernel.ends_with("flip_log"))
    );
}

/// A device like the common one with `max_buffer_size` lowered to `limit` bytes.
fn lowered_device(limit: u64) -> HeadlessDevice {
    let device = common::device();
    let mut limits = device.limits().clone();
    limits.max_buffer_size = limit;
    device.with_limits(limits).expect("a lowered limit")
}

/// A stage of one `flip_log` dispatch over the stage's own result, written as a library op's list is (`prepare_list`).
struct LogStage<'a>(&'a Stage<u32, D1>);

impl Op<HeadlessDevice> for LogStage<'_> {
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
                let bindings = [BufferBinding::read_write(&out)];
                let dispatches = [BufferDispatch::new(
                    &logs::flip_log::DESCRIPTOR,
                    COUNT,
                    &bindings,
                )];
                device.prepare_list((Arc::clone(&input), Arc::clone(&out)), &dispatches)
            },
            Empty::Nothing,
        )
    }
}

/// A `gpu_batch!` whose two `gpu_log!` stages each fit the device's `max_buffer_size` but not together (m15.dbgbig,
/// m15.sealrb, D410): a frame reads the debug buffers of all its stages through one buffer, so the seal refuses the batch
/// once, with the `DeviceLimit` error inside a `StageDevice` that names the batch, before any frame is begun. Nothing is
/// leased for good and no report is made. With the switch off the same batch seals and runs.
#[test]
fn a_gpu_batch_whose_debug_stages_fit_alone_but_not_together_is_refused_at_seal() {
    let device = Arc::new(lowered_device(200_000));
    eprintln!("debug_log adapter: {}", device.adapter_info().name);
    let lease = (gust::debug::LOG_BUFFER_WORDS * 4) as u64;
    assert!(lease <= 200_000 && 2 * lease > 200_000);
    let before = device.buffer_pool_stats();
    let built: Result<(Batch<HeadlessDevice>, Stage<u32, D1>), _> = gust::gpu_batch!("two log stages", on(&device); in_flight(2); |b| {
        let x = b.input::<u32>(COUNT);
        let y = b.op(&["y"], LogStage(&x));
        let z = b.op(&["z"], LogStage(&y));
        b.expose(&z);
        x
    });
    if !switch_on("seal read-back limit") {
        let (mut batch, x) =
            built.expect("with the switch off nothing is leased, so the batch seals");
        let mut run = common::drive(batch.begin()).unwrap();
        run.write(&x, &(0..COUNT).collect::<Vec<u32>>()).unwrap();
        run.submit().unwrap().wait().unwrap();
        return;
    }
    let Err(refused) = built else {
        panic!("the seal refuses the batch");
    };
    let refused = refused.to_string();
    assert!(
        refused.contains("batch `two log stages`"),
        "the error names the batch: {refused}"
    );
    assert!(
        refused.contains("GUST debug readback of 2 debug dispatches"),
        "{refused}"
    );
    assert!(
        refused.contains(&format!("needs {} for `max_buffer_size`", 2 * lease)),
        "{refused}"
    );
    assert!(refused.contains("the limit is 200000"), "{refused}");
    let after = device.buffer_pool_stats();
    assert_eq!(after.outstanding, before.outstanding, "{after:?}");
    assert!(device.take_debug_launches().is_empty());
}

/// A batch over zero rows has no prepared stage at seal, so the seal's check has nothing to refuse (D410) even on a
/// device whose limit the same stages over rows would exceed.
/// A guard against a naive sum, not against the old behaviour (which sealed it too).
#[test]
fn a_zero_row_gpu_batch_with_log_stages_seals_on_a_lowered_limit() {
    if !switch_on("zero-row seal") {
        return;
    }
    let device = Arc::new(lowered_device(200_000));
    eprintln!("debug_log adapter: {}", device.adapter_info().name);
    let built: Result<(Batch<HeadlessDevice>, Stage<u32, D1>), _> = gust::gpu_batch!("zero rows", on(&device); in_flight(1); |b| {
        let x = b.input::<u32>(0);
        let y = b.op(&["y"], LogStage(&x));
        let z = b.op(&["z"], LogStage(&y));
        b.expose(&z);
        x
    });
    assert!(built.is_ok(), "{:?}", built.err().map(|e| e.to_string()));
}

/// A `fuse(auto);` pair keeps the fused stage and both stages as written prepared, and a frame records one side of it
/// (D410): with the bound at one row the frame records the fused stage, whose one debug buffer fits a `max_buffer_size`
/// of one and a half leases, though the three prepared stages together do not. The seal judges the frame's stages, so the
/// batch seals and runs, and reports the fused kernel once.
/// Both tests guard against a naive sum over all prepared stages (which would refuse them), not against the old behaviour,
/// which accepted every batch at seal.
#[test]
fn a_fuse_auto_pair_whose_prepared_stages_together_exceed_the_limit_seals_and_runs() {
    if !switch_on("fuse(auto) seal") {
        return;
    }
    let lease = (gust::debug::BUFFER_WORDS * 4) as u64;
    let device = Arc::new(lowered_device(lease + lease / 2).with_fuse_bound(1));
    eprintln!("debug_log adapter: {}", device.adapter_info().name);
    type Sealed = (Batch<HeadlessDevice>, [Stage<u32, D1>; 4]);
    let built: Result<Sealed, _> = gust::gpu_batch!("auto pair", on(&device); in_flight(1); fuse(auto); |b| {
        let x = b.input::<u32>(COUNT);
        let y = b.input::<u32>(COUNT);
        let q = gust::gpu_task!(COUNT, |i| -> u32 { x[i] / y[i] });
        let s = gust::gpu_task!(COUNT, |i| -> u32 { x[i] + y[i] });
        [x, y, q, s]
    });
    let (mut batch, [x, y, q, s]) = built.expect("the frame's stage fits, so the batch seals");
    let xs: Vec<u32> = (0..COUNT).map(|i| i + 10).collect();
    let ys: Vec<u32> = (0..COUNT).map(|i| i % 5 + 1).collect();
    let mut run = common::drive(batch.begin()).unwrap();
    run.write(&x, &xs).unwrap();
    run.write(&y, &ys).unwrap();
    let (q, s) = (run.ticket(&q).unwrap(), run.ticket(&s).unwrap());
    run.submit().unwrap().wait().unwrap();
    let (q, s) = (common::drive(q).unwrap(), common::drive(s).unwrap());
    for i in 0..COUNT as usize {
        assert_eq!(q[i], xs[i] / ys[i], "q, element {i}");
        assert_eq!(s[i], xs[i] + ys[i], "s, element {i}");
    }
    assert_eq!(device.take_debug_launches().len(), 1);
}
