//! `par_for!`, `#[gpu_fn]` and `gpu_task!` kernels under `GUST_DEBUG=1` (m15.dbg1a, D240): the generated kernel is a debug kernel like
//! a written one, so an index past a buffer and a zero integer divisor are reported with the source line they stand on
//! and the element that hit them, and `debug = "off";` (or `#[gpu_fn(debug = "off")]`) leaves a generated kernel plain.
//!
//! The file builds with and without `GUST_DEBUG=1`. Without it the generators emit `debug = "off"` as before and the
//! tests check exactly that (no debug facts, no report); the evidence of the debug build is the run with
//! `GUST_DEBUG=1` in the environment of `cargo test`, as for `debug_assert`. The manifest declares the file
//! `test = false`; `Step::DebugGpu` is the one step that builds it.
//!
//! The `if !debug_build()` branches are never run: the file is `test = false`, and only clippy builds it with the
//! switch unset (the precedent of `debug_assert`), so they are no switch-off evidence; the macro tests are. The tests of
//! the default device share `default_device()` and pass only one at a time: `DEBUG_GPU_ARGS` sets `--test-threads=1`.
//!
//! A fault is not an error: `launch` and `map` still return `Ok`, and the reports wait on the device the call ran on
//! (the default device for `launch_default` and the map calls without a device), where `take_debug_reports` takes them.

#![cfg_attr(not(target_arch = "wasm32"), allow(clippy::disallowed_methods))]

mod common;

use gust_wgpu::{DeviceHandle, default_device};

/// Whether this test binary was built with `GUST_DEBUG=1`.
fn debug_build() -> bool {
    option_env!("GUST_DEBUG") == Some("1")
}

/// The line and column (counted from 1) of the first `needle` in this file, so that the expected site is read from the
/// source and not from the macro.
fn position_of(needle: &str) -> (u32, u32) {
    // A checkout with `core.autocrlf` has CRLF line ends; the needles use LF.
    let source = include_str!("debug_generated.rs").replace("\r\n", "\n");
    let at = source.find(needle).expect("the needle is in this file");
    let line = source[..at].matches('\n').count() as u32 + 1;
    let column = (at - source[..at].rfind('\n').map_or(0, |newline| newline + 1)) as u32 + 1;
    (line, column)
}

fn handle() -> DeviceHandle {
    common::device_handle()
}

/// The reports of `device` taken now, so a test starts from none.
fn drain(device: &gust_wgpu::HeadlessDevice) {
    let _ = device.take_debug_reports();
}

// ---- par_for! ----

/// A store one past the end for the last element: `out[i + 1]` is outside `out` for `i == n - 1`.
fn shift_store(
    device: &gust_wgpu::HeadlessDevice,
    values: &[u32],
    out: &mut [u32],
) -> Result<(), gust::map::Error> {
    let n = values.len() as u32;
    gust::par_for!(on(device); i in 0..n, [values: &[u32], out: &mut [u32]] {
        out[i + 1u32] = values[i] + 1u32;
    })
}

#[test]
fn a_par_for_store_past_the_end_reports_r0001_with_the_bodys_line_and_the_element() {
    let device = handle();
    drain(&device);
    let values: Vec<u32> = (0..9).collect();
    // One element longer than the loop: `out[i + 1]` stays inside it, so only the guard of the generator is tested.
    let mut roomy = [0u32; 10];
    shift_store(&device, &values, &mut roomy[..9]).unwrap();
    let reports = device.take_debug_reports();
    if !debug_build() {
        assert!(reports.is_empty(), "{reports:?}");
        return;
    }
    // `out` is the slice of nine: the store of the last element (index 8 + 1 = 9) is past it.
    assert_eq!(reports.len(), 1, "{reports:?}");
    let report = &reports[0];
    eprintln!("debug_generated report:\n{report}");
    assert_eq!(report.attempts, 1);
    let fault = &report.faults[0];
    assert_eq!(fault.kind, gust::debug::FaultKind::Index);
    assert_eq!(fault.element, [8, 0, 0]);
    // The index and the length of `out`.
    assert_eq!([fault.args[0], fault.args[1]], [9, 9]);
    let (line, _) = position_of("out[i + 1u32] = values[i] + 1u32;");
    assert_eq!(fault.site.line, line);
    // The in-bounds elements wrote their values (record, then run unchanged).
    for i in 0..8 {
        assert_eq!(roomy[i + 1], values[i] + 1, "element {i}");
    }
}

#[test]
fn a_par_for_with_a_zero_integer_divisor_reports_r0002() {
    let device = handle();
    drain(&device);
    let num = [10u32, 20, 30, 40];
    let den = [2u32, 0, 5, 0];
    let mut out = [0u32; 4];
    gust::par_for!(on(&*device); i in 0..4u32, [num: &[u32], den: &[u32], out: &mut [u32]] {
        out[i] = num[i] / den[i];
    })
    .unwrap();
    let reports = device.take_debug_reports();
    if !debug_build() {
        assert!(reports.is_empty(), "{reports:?}");
        return;
    }
    assert_eq!(reports.len(), 1, "{reports:?}");
    let report = &reports[0];
    assert_eq!(report.attempts, 2);
    let (line, _) = position_of("out[i] = num[i] / den[i];");
    let mut rows: Vec<(gust::debug::FaultKind, [u32; 3], u32)> = report
        .faults
        .iter()
        .map(|fault| (fault.kind, fault.element, fault.site.line))
        .collect();
    rows.sort_by_key(|row| row.1);
    let kind = gust::debug::FaultKind::ZeroDivisor;
    assert_eq!(rows, vec![(kind, [1, 0, 0], line), (kind, [3, 0, 0], line)]);
    // The healthy elements are unchanged.
    assert_eq!((out[0], out[2]), (5, 6));
}

#[test]
fn a_par_for_with_debug_off_has_no_debug_buffer_and_no_report() {
    let device = handle();
    drain(&device);
    let descriptor = gust::par_for!(descriptor; debug = "off"; i in 0..4u32, [num: &[u32], den: &[u32], out: &mut [u32]] {
        out[i] = num[i] / den[i];
    });
    assert!(
        descriptor.debug.is_none(),
        "`debug = \"off\";` leaves no debug facts"
    );
    let checked = gust::par_for!(descriptor; i in 0..4u32, [num: &[u32], den: &[u32], out: &mut [u32]] {
        out[i] = num[i] / den[i];
    });
    assert_eq!(
        checked.debug.is_some(),
        debug_build(),
        "without the clause the kernel is a debug kernel exactly when the switch is on"
    );
    let num = [10u32, 20, 30, 40];
    let den = [2u32, 0, 5, 0];
    let mut out = [0u32; 4];
    gust::par_for!(on(&*device); debug = "off"; i in 0..4u32, [num: &[u32], den: &[u32], out: &mut [u32]] {
        out[i] = num[i] / den[i];
    })
    .unwrap();
    assert_eq!((out[0], out[2]), (5, 6));
    assert!(device.take_debug_reports().is_empty());
}

#[test]
fn a_par_for_on_the_default_device_reports_on_the_default_device() {
    let device = default_device().expect("a default device");
    drain(&device);
    let num = [10u32, 20, 30, 40];
    let den = [2u32, 0, 5, 0];
    let mut out = [0u32; 4];
    // No `on(..)`: `launch_default`, so the reports wait on `gust_wgpu::default_device()`.
    gust::par_for!(i in 0..4u32, [num: &[u32], den: &[u32], out: &mut [u32]] {
        out[i] = num[i] / den[i];
    })
    .unwrap();
    let reports = device.take_debug_reports();
    if debug_build() {
        assert_eq!(reports.len(), 1, "{reports:?}");
        assert_eq!(reports[0].attempts, 2);
    } else {
        assert!(reports.is_empty(), "{reports:?}");
    }
}

#[test]
fn a_par_for_reports_on_the_device_it_ran_on_and_not_on_the_default_one() {
    let default = default_device().expect("a default device");
    let other = common::device();
    drain(&default);
    drain(&other);
    let num = [1u32, 2];
    let den = [0u32, 1];
    let mut out = [0u32; 2];
    gust::par_for!(on(&other); i in 0..2u32, [num: &[u32], den: &[u32], out: &mut [u32]] {
        out[i] = num[i] / den[i];
    })
    .unwrap();
    // The default device is not `other`, whatever the adapter: another device object.
    assert!(default.take_debug_reports().is_empty());
    let reports = other.take_debug_reports();
    assert_eq!(reports.len(), usize::from(debug_build()), "{reports:?}");
}

// ---- gpu_assert! and gpu_log! in a par_for! body (m15.dbg1d) ----

/// Five values, two of them (elements 1 and 3) failing `values[i] < 10`.
const PLANTED: [u32; 5] = [1, 50, 3, 60, 5];

/// A `par_for!` that asserts on its own element.
fn assert_planted(
    device: &gust_wgpu::HeadlessDevice,
    values: &[u32],
    out: &mut [u32],
) -> Result<(), gust::map::Error> {
    let n = values.len() as u32;
    gust::par_for!(on(device); i in 0..n, [values: &[u32], out: &mut [u32]] {
        gpu_assert!(values[i] < 10u32);
        out[i] = values[i] * 2u32;
    })
}

/// What the report of `assert_planted` over `PLANTED` says: the two failing elements in ascending order, the condition
/// text, and the assert's own line and column.
fn check_assert_report(reports: &[gust::debug::DebugReport], what: &str) {
    assert_eq!(reports.len(), 1, "{what}: {reports:?}");
    let report = &reports[0];
    eprintln!("debug_generated {what} report:\n{report}");
    // The automatic checks pass (every index is inside), so the only failures are the asserts.
    assert_eq!(report.attempts, 2, "{what}");
    let (line, column) = position_of("gpu_assert!(values[i] < 10u32);");
    let mut rows: Vec<_> = report
        .faults
        .iter()
        .map(|fault| {
            (
                fault.kind,
                fault.element,
                fault.site.line,
                fault.site.column,
            )
        })
        .collect();
    rows.sort_by_key(|row| row.1);
    let kind = gust::debug::FaultKind::Assert;
    assert_eq!(
        rows,
        vec![
            (kind, [1, 0, 0], line, column),
            (kind, [3, 0, 0], line, column)
        ],
        "{what}"
    );
    assert!(
        report.faults[0]
            .site
            .text
            .replace(' ', "")
            .contains("values[i]<10u32"),
        "{what}: {:?}",
        report.faults[0].site.text
    );
}

#[test]
fn a_par_for_gpu_assert_reports_r0003_at_the_planted_elements_with_its_own_line() {
    let device = handle();
    drain(&device);
    let mut out = [0u32; 5];
    assert_planted(&device, &PLANTED, &mut out).unwrap();
    // The assert records and the launch runs on: every element stored its value.
    assert_eq!(out, [2, 100, 6, 120, 10]);
    let reports = device.take_debug_reports();
    if !debug_build() {
        assert!(reports.is_empty(), "{reports:?}");
        return;
    }
    check_assert_report(&reports, "par_for assert");
    // A clean launch reports no fault.
    drain(&device);
    assert_planted(&device, &[1, 2, 3], &mut [0u32; 3]).unwrap();
    let reports = device.take_debug_reports();
    assert_eq!(reports.len(), 1, "{reports:?}");
    assert!(reports[0].is_clean(), "{:?}", reports[0]);
}

#[test]
fn a_par_for_gpu_assert_on_the_default_device_reports_on_the_default_device() {
    let device = default_device().expect("a default device");
    drain(&device);
    let values = PLANTED;
    let mut out = [0u32; 5];
    // No `on(..)`: `launch_default`, so the reports wait on `gust_wgpu::default_device()`.
    gust::par_for!(i in 0..5u32, [values: &[u32], out: &mut [u32]] {
        gpu_assert!(values[i] < 20u32);
        out[i] = values[i];
    })
    .unwrap();
    assert_eq!(out, PLANTED);
    let reports = device.take_debug_reports();
    if !debug_build() {
        assert!(reports.is_empty(), "{reports:?}");
        return;
    }
    assert_eq!(reports.len(), 1, "{reports:?}");
    let elements: Vec<[u32; 3]> = {
        let mut elements: Vec<_> = reports[0]
            .faults
            .iter()
            .map(|fault| fault.element)
            .collect();
        elements.sort();
        elements
    };
    assert_eq!(elements, vec![[1, 0, 0], [3, 0, 0]]);
    let (line, _) = position_of("gpu_assert!(values[i] < 20u32);");
    assert!(
        reports[0]
            .faults
            .iter()
            .all(|fault| fault.site.line == line)
    );
}

#[test]
fn a_par_for_gpu_log_records_the_lines_in_element_order() {
    let device = handle();
    drain(&device);
    let values = PLANTED;
    let mut out = [0u32; 5];
    gust::par_for!(on(&*device); i in 0..5u32, [values: &[u32], out: &mut [u32]] {
        gpu_log!("value {u} at {u}", values[i], i);
        out[i] = values[i];
    })
    .unwrap();
    assert_eq!(out, PLANTED);
    let reports = device.take_debug_reports();
    if !debug_build() {
        assert!(reports.is_empty(), "{reports:?}");
        return;
    }
    assert_eq!(reports.len(), 1, "{reports:?}");
    let report = &reports[0];
    assert!(report.is_clean(), "{report:?}");
    assert_eq!(report.log_attempts, 5, "{report:?}");
    let elements: Vec<u32> = report.logs.iter().map(|line| line.element[0]).collect();
    assert_eq!(elements, vec![0, 1, 2, 3, 4]);
    let texts: Vec<String> = report.logs.iter().map(|line| line.text()).collect();
    assert_eq!(
        texts,
        vec![
            "value 1 at 0",
            "value 50 at 1",
            "value 3 at 2",
            "value 60 at 3",
            "value 5 at 4"
        ]
    );
    let (line, _) = position_of("gpu_log!(\"value {u} at {u}\", values[i], i);");
    assert!(report.logs.iter().all(|entry| entry.site.line == line));
}

#[test]
fn an_opted_out_par_for_still_reports_its_assert_and_nothing_automatic() {
    // D240 and the ruling of Q19: `debug = "off";` removes the automatic checks, never an assert the user wrote.
    let device = handle();
    drain(&device);
    let descriptor = gust::par_for!(descriptor; debug = "off"; i in 0..5u32, [values: &[u32], out: &mut [u32]] {
        gpu_assert!(values[i] < 10u32); // the planted assert of the descriptor
        out[i] = values[i];
    });
    assert_eq!(
        descriptor.debug.is_some(),
        debug_build(),
        "an assert keeps the kernel a debug kernel under the switch"
    );
    if let Some(info) = descriptor.debug {
        assert_eq!(
            info.sites.len(),
            1,
            "the assert is the only site: {:?}",
            info.sites
        );
    }
    let num = [10u32, 20, 30, 40, 50];
    let den = [2u32, 0, 5, 0, 10];
    let mut out = [0u32; 5];
    gust::par_for!(on(&*device); debug = "off"; i in 0..5u32, [num: &[u32], den: &[u32], out: &mut [u32]] {
        gpu_assert!(den[i] != 0u32);
        out[i] = num[i] / den[i];
    })
    .unwrap();
    assert_eq!((out[0], out[2], out[4]), (5, 6, 5));
    let reports = device.take_debug_reports();
    if !debug_build() {
        assert!(reports.is_empty(), "{reports:?}");
        return;
    }
    assert_eq!(reports.len(), 1, "{reports:?}");
    // Two asserts fail; the two zero divisors beside them are not reported (no automatic check).
    let mut rows: Vec<_> = reports[0]
        .faults
        .iter()
        .map(|fault| (fault.kind, fault.element))
        .collect();
    rows.sort_by_key(|row| row.1);
    let kind = gust::debug::FaultKind::Assert;
    assert_eq!(rows, vec![(kind, [1, 0, 0]), (kind, [3, 0, 0])]);
}

/// The CPU twin of a `par_for!` with an assert and a log (m15.dbg1d, fix round 1): the loop runs on `CpuDevice`, whose
/// twin is the module expansion's own. A failing assert panics with the host `assert!`
/// text, with the switch on and with it unset; the log lines reach `CpuDevice::take_debug_reports` with the log's own
/// line and the element only with the switch on, and with it unset the log is silent. The switch-unset half of the
/// twin is in no standing run (the file is `test = false` and built without the switch only by clippy; it can be run
/// by hand); the macro tests pin the switch-off Slang and module name.
#[test]
fn the_cpu_twin_of_a_par_for_with_an_assert_panics_and_with_a_log_records_the_lines() {
    let cpu = gust::cpu::CpuDevice::new();
    let _ = cpu.take_debug_reports();
    let values = PLANTED;
    // The assert: the twin panics with the host `assert!` text (elements 1 and 3 fail it).
    let mut out = [0u32; 5];
    let failing = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        gust::par_for!(on(&cpu); i in 0..5u32, [values: &[u32], out: &mut [u32]] {
            gpu_assert!(values[i] < 10u32);
            out[i] = values[i];
        })
        .unwrap();
    }));
    let payload = failing.expect_err("the twin of a failing assert panics");
    let message = payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| {
            payload
                .downcast_ref::<&str>()
                .map(|text| (*text).to_owned())
        })
        .expect("a text payload");
    assert!(
        message.replace(' ', "").contains("values[i]<10u32"),
        "{message}"
    );
    let _ = cpu.take_debug_reports();
    // A passing assert does not panic, and the log lines reach the device's reports only with the switch on.
    let mut out = [0u32; 5];
    gust::par_for!(on(&cpu); i in 0..5u32, [values: &[u32], out: &mut [u32]] {
        gpu_assert!(values[i] < 100u32);
        gpu_log!("twin {u} at {u}", values[i], i);
        out[i] = values[i];
    })
    .unwrap();
    assert_eq!(out, PLANTED);
    let reports = cpu.take_debug_reports();
    if !debug_build() {
        assert!(reports.is_empty(), "{reports:?}");
        return;
    }
    assert_eq!(reports.len(), 1, "{reports:?}");
    let report = &reports[0];
    assert_eq!(report.log_attempts, 5, "{report:?}");
    let elements: Vec<u32> = report.logs.iter().map(|line| line.element[0]).collect();
    assert_eq!(elements, vec![0, 1, 2, 3, 4]);
    let texts: Vec<String> = report.logs.iter().map(|line| line.text()).collect();
    assert_eq!(
        texts,
        vec![
            "twin 1 at 0",
            "twin 50 at 1",
            "twin 3 at 2",
            "twin 60 at 3",
            "twin 5 at 4"
        ]
    );
    let (line, _) = position_of("gpu_log!(\"twin {u} at {u}\", values[i], i);");
    assert!(report.logs.iter().all(|entry| entry.site.line == line));
}

/// The CPU twin of a `gpu_task!` and of a `gpu_batch!` stage with a log (m15.dbg1s): a frame on `CpuDevice` runs the
/// stage on the calling thread, so its log lines reach `CpuDevice::take_debug_reports` with the switch on, and with the
/// switch unset the log is silent. The values are what the stage returns either way. A failing assert of the same two
/// stages panics with the host text (`twin_stage_asserts_panic_with_the_condition`, run first).
#[test]
fn the_cpu_twin_of_a_gpu_task_and_a_batch_stage_with_a_log_records_the_lines() {
    let cpu = Arc::new(gust::cpu::CpuDevice::new());
    twin_stage_asserts_panic_with_the_condition();
    let _ = cpu.take_debug_reports();
    let values = PLANTED;
    let echoed = gust::gpu_task!(on(&*cpu); 5u32, [values: &[u32]], |i| -> u32 {
        gpu_log!("task {u} at {u}", values[i], i);
        values[i]
    })
    .dispatch()
    .unwrap();
    assert_eq!(echoed, PLANTED);
    let reports = cpu.take_debug_reports();
    if debug_build() {
        assert_eq!(reports.len(), 1, "{reports:?}");
        let texts: Vec<String> = reports[0].logs.iter().map(|line| line.text()).collect();
        assert_eq!(texts[3], "task 60 at 3", "{texts:?}");
        assert_eq!(reports[0].log_attempts, 5, "{:?}", reports[0]);
    } else {
        assert!(reports.is_empty(), "{reports:?}");
    }
    // The stage of a batch frame.
    let (mut batch, h) = gpu_batch!("twin", on(&cpu); in_flight(1); |b| {
        let src = b.input::<u32>(5u32);
        let out = gpu_task!(5u32, |i| -> u32 {
            gpu_log!("stage {u} at {u}", src[i], i);
            src[i] + 1u32
        });
        (src, out)
    })
    .unwrap();
    let (src, out) = h;
    let mut run = common::drive(batch.begin()).unwrap();
    run.write(&src, &PLANTED).unwrap();
    let ticket = run.ticket(&out).unwrap();
    run.submit().unwrap().wait().unwrap();
    assert_eq!(common::drive(ticket).unwrap(), [2, 51, 4, 61, 6]);
    let reports = cpu.take_debug_reports();
    if debug_build() {
        let lines: usize = reports.iter().map(|report| report.logs.len()).sum();
        assert_eq!(lines, 5, "{reports:?}");
        let (line, _) = position_of("gpu_log!(\"stage {u} at {u}\", src[i], i);");
        assert!(
            reports
                .iter()
                .flat_map(|report| report.logs.iter())
                .all(|entry| entry.site.line == line)
        );
    } else {
        assert!(reports.is_empty(), "{reports:?}");
    }
}

/// The text of a panic payload.
fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| {
            payload
                .downcast_ref::<&str>()
                .map(|text| (*text).to_owned())
        })
        .expect("a text payload")
}

/// The failing-assert half of the twin test below (m15.dbg1s, review S6): the twin of a generated stage module runs the
/// host `assert!`, so a `gpu_task!` and a batch stage panic with the condition's text, with the switch on and with it
/// unset (the unset case is the D39 difference: no record, the host panic only). The host `assert!` text names the
/// condition and not the element, so the element is not asserted here.
fn twin_stage_asserts_panic_with_the_condition() {
    // A device of its own: a panic inside a frame must not leave anything half-run for the rest of the test.
    let cpu = &Arc::new(gust::cpu::CpuDevice::new());
    let values = PLANTED;
    let failing = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = gust::gpu_task!(on(&**cpu); 5u32, [values: &[u32]], |i| -> u32 {
            gpu_assert!(values[i] < 10u32);
            values[i]
        })
        .dispatch();
    }));
    let message = panic_text(&*failing.expect_err("the twin of a failing task assert panics"));
    assert!(
        message.replace(' ', "").contains("values[i]<10u32"),
        "{message}"
    );
    let failing = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let (mut batch, h) = gpu_batch!("twin_assert", on(cpu); in_flight(1); |b| {
            let src = b.input::<u32>(5u32);
            let out = gpu_task!(5u32, |i| -> u32 {
                gpu_assert!(src[i] < 10u32);
                src[i] + 1u32
            });
            (src, out)
        })
        .unwrap();
        let (src, out) = h;
        let mut run = common::drive(batch.begin()).unwrap();
        run.write(&src, &PLANTED).unwrap();
        let ticket = run.ticket(&out).unwrap();
        run.submit().unwrap().wait().unwrap();
        let _ = common::drive(ticket);
    }));
    let message = panic_text(&*failing.expect_err("the twin of a failing stage assert panics"));
    assert!(
        message.replace(' ', "").contains("src[i]<10u32"),
        "{message}"
    );
    let _ = cpu.take_debug_reports();
}

// ---- #[gpu_fn] ----

/// A function that divides by an argument that is zero for some elements.
#[gust::gpu_fn]
pub fn share(total: u32, parts: u32) -> u32 {
    total / parts
}

/// The same function with its generated kernel left plain.
#[gust::gpu_fn(debug = "off")]
pub fn share_plain(total: u32, parts: u32) -> u32 {
    total / parts
}

const TOTALS: [u32; 4] = [100, 100, 100, 100];
const PARTS: [u32; 4] = [4, 0, 5, 0];

/// Every map call of `share`: its name and what it returns, each on a device whose reports are taken afterwards.
fn calls_of_share() -> Vec<(&'static str, Vec<u32>, Vec<gust::debug::DebugReport>)> {
    let device = handle();
    let default = default_device().expect("a default device");
    let mut calls = Vec::new();
    drain(&device);
    let values = share::map_on(&*device, &TOTALS, &PARTS).unwrap();
    calls.push(("map_on", values, device.take_debug_reports()));
    drain(&default);
    let values = share::map(&TOTALS, &PARTS).unwrap();
    calls.push(("map", values, default.take_debug_reports()));
    let totals = gust_wgpu::GpuVec::<u32>::from_slice(&TOTALS).unwrap();
    let parts = gust_wgpu::GpuVec::<u32>::from_slice(&PARTS).unwrap();
    drain(&default);
    let values = share::map_gpu(&totals, &parts).unwrap().to_vec().unwrap();
    calls.push(("map_gpu", values, default.take_debug_reports()));
    drain(&default);
    let values = common::drive(share::map_async(&TOTALS, &PARTS)).unwrap();
    calls.push(("map_async", values, default.take_debug_reports()));
    calls
}

#[test]
fn a_gpu_fn_divisor_that_is_zero_reports_r0002_at_the_functions_line_through_every_call() {
    for (call, values, reports) in calls_of_share() {
        // Record, then run unchanged: the healthy elements are right whatever the switch says.
        assert_eq!((values[0], values[2]), (25, 20), "{call}");
        if !debug_build() {
            assert!(reports.is_empty(), "{call}: {reports:?}");
            continue;
        }
        let (line, _) = position_of("total / parts\n}\n\n/// The same function");
        assert_eq!(reports.len(), 1, "{call}: {reports:?}");
        let report = &reports[0];
        eprintln!("debug_generated {call} report:\n{report}");
        assert_eq!(report.attempts, 2, "{call}");
        let zero: Vec<_> = report
            .faults
            .iter()
            .filter(|fault| fault.kind == gust::debug::FaultKind::ZeroDivisor)
            .collect();
        assert_eq!(zero.len(), 2, "{call}: {report}");
        for fault in zero {
            assert_eq!(fault.site.line, line, "{call}: the user's own line");
            assert!(fault.element[0] == 1 || fault.element[0] == 3, "{call}");
        }
    }
}

#[test]
fn a_gpu_fn_with_debug_off_has_no_debug_buffer_and_no_report() {
    let device = handle();
    drain(&device);
    assert!(
        <share_plain::map_kernel as gust::Kernel>::DESCRIPTOR
            .debug
            .is_none(),
        "`#[gpu_fn(debug = \"off\")]` leaves no debug facts"
    );
    let values = share_plain::map_on(&*device, &TOTALS, &PARTS).unwrap();
    assert_eq!((values[0], values[2]), (25, 20));
    assert!(device.take_debug_reports().is_empty());
}

// ---- the opt-out inside a module ----

#[gust::gpu_module]
mod table {
    #[gpu_fn]
    pub fn scaled(x: f32) -> f32 {
        x * 0.5
    }

    #[gpu_fn(debug = "off")]
    pub fn scaled_plain(x: f32) -> f32 {
        x * 0.5
    }
}

#[test]
fn a_gpu_fn_in_a_module_takes_debug_off_too() {
    let device = handle();
    drain(&device);
    let input = [2.0f32, 4.0];
    assert_eq!(
        table::scaled_plain::map_on(&*device, &input).unwrap(),
        vec![1.0, 2.0]
    );
    assert!(device.take_debug_reports().is_empty());
    assert_eq!(
        table::scaled::map_on(&*device, &input).unwrap(),
        vec![1.0, 2.0]
    );
    // Clean dispatches still make a report entry (no faults) when the kernel is a debug kernel.
    let reports = device.take_debug_reports();
    assert_eq!(reports.len(), usize::from(debug_build()), "{reports:?}");
    assert!(reports.iter().all(|report| report.faults.is_empty()));
}

// ---- gpu_task! (m15.dbg1b) ----

/// A read one past the end for the last element: `values[i + 1]` is outside `values` for `i == n - 1`. The extent is
/// `n`, the length of `values`.
fn task_shifted_read<'a>(
    device: &'a gust_wgpu::HeadlessDevice,
    values: &'a [u32],
) -> gust::task::Task<'a, Vec<u32>> {
    let n = values.len() as u32;
    gust::gpu_task!(on(device); n, [values: &[u32]], |i| -> u32 {
        values[i + 1u32] * 2u32
    })
}

/// The same stage with its kernel left plain.
fn task_shifted_read_plain<'a>(
    device: &'a gust_wgpu::HeadlessDevice,
    values: &'a [u32],
) -> gust::task::Task<'a, Vec<u32>> {
    let n = values.len() as u32;
    gust::gpu_task!(on(device); debug = "off"; n, [values: &[u32]], |i| -> u32 {
        values[i + 1u32] * 2u32 + 1u32
    })
}

/// What a `gpu_task!` report of `task_shifted_read` over nine values says: one fault, the last element, the index and the
/// length, the body's own line.
fn check_task_report(reports: &[gust::debug::DebugReport], what: &str) {
    assert_eq!(reports.len(), 1, "{what}: {reports:?}");
    let report = &reports[0];
    eprintln!("debug_generated {what} report:\n{report}");
    assert_eq!(report.attempts, 1, "{what}");
    assert_eq!(report.faults.len(), 1, "{what}");
    let fault = &report.faults[0];
    assert_eq!(fault.kind, gust::debug::FaultKind::Index, "{what}");
    assert_eq!(fault.element, [8, 0, 0], "{what}");
    assert_eq!([fault.args[0], fault.args[1]], [9, 9], "{what}");
    let (line, _) = position_of("values[i + 1u32] * 2u32\n    })\n}");
    assert_eq!(fault.site.line, line, "{what}: the body's own line");
}

#[test]
fn a_gpu_task_dispatch_reports_a_planted_fault_before_the_values_return() {
    let device = handle();
    drain(&device);
    let values: Vec<u32> = (0..9).collect();
    let doubled = task_shifted_read(&device, &values).dispatch().unwrap();
    // Record, then run unchanged: the in-bounds elements are right whatever the switch says.
    for i in 0..8 {
        assert_eq!(doubled[i], values[i + 1] * 2, "element {i}");
    }
    let reports = device.take_debug_reports();
    if !debug_build() {
        assert!(reports.is_empty(), "{reports:?}");
        return;
    }
    check_task_report(&reports, "dispatch");
}

#[test]
fn a_gpu_task_submit_reports_a_planted_fault_when_its_read_back_completes() {
    let device = handle();
    drain(&device);
    let values: Vec<u32> = (0..9).collect();
    let pending = task_shifted_read(&device, &values).submit().unwrap();
    let doubled = common::drive(pending).unwrap();
    for i in 0..8 {
        assert_eq!(doubled[i], values[i + 1] * 2, "element {i}");
    }
    let reports = device.take_debug_reports();
    if !debug_build() {
        assert!(reports.is_empty(), "{reports:?}");
        return;
    }
    check_task_report(&reports, "submit");
}

#[test]
fn a_gpu_task_on_the_default_device_reports_on_the_default_device() {
    let device = default_device().expect("a default device");
    drain(&device);
    let values: Vec<u32> = (0..9).collect();
    let n = values.len() as u32;
    // No `on(..)`: the task runs on `gust_wgpu::default_device()`, so its reports wait there.
    let doubled = gust::gpu_task!(n, [values: &[u32]], |i| -> u32 { values[i + 1u32] * 2u32 })
        .dispatch()
        .unwrap();
    for i in 0..8 {
        assert_eq!(doubled[i], values[i + 1] * 2, "element {i}");
    }
    let reports = device.take_debug_reports();
    if !debug_build() {
        assert!(reports.is_empty(), "{reports:?}");
        return;
    }
    assert_eq!(reports.len(), 1, "{reports:?}");
    assert_eq!(reports[0].faults.len(), 1, "{:?}", reports[0]);
    let fault = &reports[0].faults[0];
    assert_eq!(fault.kind, gust::debug::FaultKind::Index);
    assert_eq!(fault.element, [8, 0, 0]);
    assert_eq!([fault.args[0], fault.args[1]], [9, 9]);
}

#[test]
fn a_gpu_task_with_debug_off_has_no_debug_buffer_and_no_report() {
    let device = handle();
    drain(&device);
    let values: Vec<u32> = (0..9).collect();
    let doubled = task_shifted_read_plain(&device, &values)
        .dispatch()
        .unwrap();
    for i in 0..8 {
        assert_eq!(doubled[i], values[i + 1] * 2 + 1, "element {i}");
    }
    assert!(device.take_debug_reports().is_empty());
    // A healthy checked stage is a debug kernel too: its dispatch makes a report entry with no faults.
    let healthy = {
        let n = values.len() as u32;
        gust::gpu_task!(on(&*device); n, [values: &[u32]], |i| -> u32 { values[i] + 1u32 })
            .dispatch()
            .unwrap()
    };
    assert_eq!(healthy[3], 4);
    let reports = device.take_debug_reports();
    assert_eq!(reports.len(), usize::from(debug_build()), "{reports:?}");
    assert!(reports.iter().all(|report| report.faults.is_empty()));
}

/// A `gpu_task!` stage with an assert and a log (m15.dbg1s): the closure is the kernel's body, the assert fails at the two
/// planted elements, and `limit` is read only inside the assert and the log, so it is a capture only because their
/// arguments are read.
#[test]
fn a_gpu_task_assert_and_log_report_at_the_planted_elements_and_an_opted_out_stage_keeps_them() {
    let device = handle();
    drain(&device);
    let values = PLANTED.to_vec();
    let limit = [10u32; 5];
    let n = values.len() as u32;
    let doubled = gust::gpu_task!(on(&*device); n, [values: &[u32], limit: &[u32]], |i| -> u32 {
        gpu_assert!(values[i] < limit[i]);
        gpu_log!("closure value {u} at {u}", values[i], i);
        values[i] * 2u32
    })
    .dispatch()
    .unwrap();
    // Record, then run unchanged.
    assert_eq!(doubled, [2, 100, 6, 120, 10]);
    let reports = device.take_debug_reports();
    if !debug_build() {
        assert!(reports.is_empty(), "{reports:?}");
    } else {
        assert_eq!(reports.len(), 1, "{reports:?}");
        let report = &reports[0];
        let mut rows: Vec<_> = report
            .faults
            .iter()
            .map(|fault| (fault.kind, fault.element, fault.site.line))
            .collect();
        rows.sort_by_key(|row| row.1);
        let kind = gust::debug::FaultKind::Assert;
        let (assert_line, _) = position_of("gpu_assert!(values[i] < limit[i]);");
        assert_eq!(
            rows,
            vec![
                (kind, [1, 0, 0], assert_line),
                (kind, [3, 0, 0], assert_line)
            ]
        );
        assert_eq!(report.log_attempts, 5, "{report:?}");
        let texts: Vec<String> = report.logs.iter().map(|line| line.text()).collect();
        assert_eq!(texts[1], "closure value 50 at 1", "{texts:?}");
        let (log_line, _) = position_of("gpu_log!(\"closure value {u} at {u}\", values[i], i);");
        assert!(report.logs.iter().all(|entry| entry.site.line == log_line));
    }
    // `debug = "off";` removes the automatic checks only: the stage keeps its assert and its log.
    drain(&device);
    let again = gust::gpu_task!(on(&*device); debug = "off"; n, [values: &[u32], limit: &[u32]], |i| -> u32 {
        gpu_assert!(values[i] < limit[i]);
        values[i] + 1u32
    })
    .dispatch()
    .unwrap();
    assert_eq!(again, [2, 51, 4, 61, 6]);
    let reports = device.take_debug_reports();
    if !debug_build() {
        assert!(reports.is_empty(), "{reports:?}");
        return;
    }
    assert_eq!(reports.len(), 1, "{reports:?}");
    let mut elements: Vec<_> = reports[0]
        .faults
        .iter()
        .map(|fault| fault.element)
        .collect();
    elements.sort();
    assert_eq!(elements, vec![[1, 0, 0], [3, 0, 0]]);
}

// ---- gpu_task! shapes (m15.dbgforms) ----

/// An in-place stage that asserts each element is below `limit` and doubles it, plus one. Its own index is the only one it can
/// touch, so the assert is the fault it can plant.
fn double_in_place(device: &gust_wgpu::HeadlessDevice, mut data: Vec<u32>, limit: u32) -> Vec<u32> {
    gust::gpu_task!(on(device); &mut data, [data: &mut [u32], limit: u32], |i| {
        gpu_assert!(data[i] < limit);
        data[i] = data[i] * 2u32 + 1u32;
    })
    .dispatch()
    .unwrap();
    data
}

/// An in-place `gpu_task!` under the switch (m15.dbgforms, D403): the assert fails at the two planted elements and the
/// report names them, with the condition text and the closure's own line; the target holds the new values all the
/// same (record, then run unchanged); a healthy run makes one clean report.
#[test]
fn an_in_place_gpu_task_reports_its_failing_assert_and_still_writes_its_target() {
    assert!(debug_build(), "this test runs under GUST_DEBUG=1 only");
    let device = handle();
    drain(&device);
    let data = double_in_place(&device, vec![3u32, 500, 5, 700, 9], 100);
    assert_eq!(data, [7, 1001, 11, 1401, 19]);
    let reports = device.take_debug_reports();
    assert_eq!(reports.len(), 1, "{reports:?}");
    let report = &reports[0];
    eprintln!("debug_generated in-place report:\n{report}");
    assert_eq!(report.attempts, 2, "{report:?}");
    let (line, _) = position_of("gpu_assert!(data[i] < limit);");
    let mut rows: Vec<_> = report
        .faults
        .iter()
        .map(|fault| (fault.kind, fault.element, fault.site.line))
        .collect();
    rows.sort_by_key(|row| row.1);
    let kind = gust::debug::FaultKind::Assert;
    assert_eq!(rows, vec![(kind, [1, 0, 0], line), (kind, [3, 0, 0], line)]);
    assert!(
        report.faults[0]
            .site
            .text
            .replace(' ', "")
            .contains("data[i]<limit"),
        "{:?}",
        report.faults[0].site.text
    );
    let calm = double_in_place(&device, vec![1u32, 2, 3], 100);
    assert_eq!(calm, [3, 5, 7]);
    let reports = device.take_debug_reports();
    assert_eq!(reports.len(), 1, "{reports:?}");
    assert!(reports[0].is_clean(), "{:?}", reports[0]);
}

/// A 2-D `gpu_task!` under the switch (m15.dbgforms, D403): a read past a capture and an assert are reported with both
/// coordinates of the element, and the values of the elements that stayed inside are right, row-major.
#[test]
fn a_two_dimensional_gpu_task_reports_the_failing_elements_by_x_and_y() {
    assert!(debug_build(), "this test runs under GUST_DEBUG=1 only");
    let device = handle();
    drain(&device);
    let row = [10u32, 20, 30, 40];
    let (w, h) = (4u32, 3u32);
    let grid = gust::gpu_task!(on(&*device); (w, h), [row: &[u32]], |x, y| -> u32 {
        gpu_assert!(x * 10u32 + y != 32u32);
        row[x + y] + y * 100u32
    })
    .dispatch()
    .unwrap();
    assert_eq!(grid.len(), 12);
    for y in 0..3u32 {
        for x in 0..4u32 {
            if x + y < 4 {
                assert_eq!(
                    grid[(y * 4 + x) as usize],
                    row[(x + y) as usize] + y * 100,
                    "element ({x}, {y})"
                );
            }
        }
    }
    let reports = device.take_debug_reports();
    assert_eq!(reports.len(), 1, "{reports:?}");
    let report = &reports[0];
    eprintln!("debug_generated 2-D report:\n{report}");
    assert_eq!(report.attempts, 4, "{report:?}");
    assert_eq!(report.faults.len(), 4, "{report:?}");
    // The reads of `row[x + y]` past its four values: (2, 2), (3, 1) and (3, 2), each with its index and the length.
    let mut reads: Vec<_> = report
        .faults
        .iter()
        .filter(|fault| fault.kind == gust::debug::FaultKind::Index)
        .map(|fault| {
            (
                fault.element,
                [fault.args[0], fault.args[1]],
                fault.site.line,
            )
        })
        .collect();
    reads.sort();
    let (read_line, _) = position_of("row[x + y] + y * 100u32");
    assert_eq!(
        reads,
        vec![
            ([2, 2, 0], [4, 4], read_line),
            ([3, 1, 0], [4, 4], read_line),
            ([3, 2, 0], [5, 4], read_line)
        ]
    );
    // The assert fails at x = 3, y = 2 only.
    let asserts: Vec<_> = report
        .faults
        .iter()
        .filter(|fault| fault.kind == gust::debug::FaultKind::Assert)
        .collect();
    assert_eq!(asserts.len(), 1, "{report:?}");
    assert_eq!(asserts[0].element, [3, 2, 0]);
    let (assert_line, _) = position_of("gpu_assert!(x * 10u32 + y != 32u32);");
    assert_eq!(asserts[0].site.line, assert_line);
    assert!(
        asserts[0]
            .site
            .text
            .replace(' ', "")
            .contains("x*10u32+y!=32u32"),
        "{:?}",
        asserts[0].site.text
    );
}

// ---- gpu_batch! stages (m15.dbg1c) ----
//
// The stages of a `gpu_batch!` are debug kernels under `GUST_DEBUG=1` unless the stage says `debug = "off";`. Their
// reports are read when the frame's submission is waited for, as for a library op's stages (m15.dbg2b).

use std::sync::Arc;

use gust::batch::{Batch, D1, LastWriter, Param, Stage};
use gust::{gpu_batch, gpu_task};
use gust_wgpu::{DebugLaunch, HeadlessDevice};

type BatchError = gust::batch::Error;

const TABLE: u32 = 64;
const PICKS: u32 = 200;

struct Picks {
    table: Stage<u32, D1>,
    idx: Stage<u32, D1>,
    total: Stage<u32, D1>,
}

/// Two chained stages: `picked` reads `table` at the index `idx` holds (so a bad index is an R0001), `total` is clean.
fn build_picks(device: &Arc<HeadlessDevice>) -> Result<(Batch<HeadlessDevice>, Picks), BatchError> {
    gpu_batch!("picks", on(device); in_flight(2); |b| {
        let table = b.input::<u32>(TABLE);
        let idx = b.input::<u32>(PICKS);
        let picked = gpu_task!(PICKS, |i| -> u32 { table[idx[i]] * 2u32 });
        let total = gpu_task!(PICKS, |i| -> u32 { picked[i] + 1u32 });
        Picks { table, idx, total }
    })
}

/// The report of one launch: dispatch `dispatch` of frame `batch`, with at most the one planted fault `at`.
fn check_pick_launch(launch: &DebugLaunch, batch: u64, dispatch: usize, planted: Option<usize>) {
    assert_eq!(
        (launch.batch, launch.dispatch),
        (batch, dispatch),
        "{launch}"
    );
    let Some(at) = planted else {
        assert!(launch.report.is_clean(), "{launch}");
        return;
    };
    assert_eq!(launch.report.faults.len(), 1, "{launch}");
    let fault = &launch.report.faults[0];
    assert_eq!(fault.kind, gust::debug::FaultKind::Index, "{launch}");
    assert_eq!(fault.element, [at as u32, 0, 0], "{launch}");
    assert_eq!(
        [fault.args[0], fault.args[1]],
        [TABLE + 3, TABLE],
        "{launch}"
    );
    let (line, _) = position_of("table[idx[i]] * 2u32 })");
    assert_eq!(fault.site.line, line, "{launch}: the body's own line");
}

#[test]
fn a_gpu_batch_frame_reports_a_planted_fault_in_each_frame_that_has_one() {
    let device = handle();
    drain(&device);
    let (mut batch, h) = build_picks(&device).unwrap();
    let table: Vec<u32> = (0..TABLE).collect();
    for frame in 0..6u64 {
        // Odd frames carry a bad index, each at its own element; even frames are clean between them.
        let planted = (frame % 2 == 1).then(|| 5 + 7 * frame as usize);
        let mut idx: Vec<u32> = (0..PICKS).map(|i| i % TABLE).collect();
        if let Some(at) = planted {
            idx[at] = TABLE + 3;
        }
        let mut run = common::drive(batch.begin()).unwrap();
        run.write(&h.table, &table).unwrap();
        run.write(&h.idx, &idx).unwrap();
        let ticket = run.ticket(&h.total).unwrap();
        let submitted = run.submit().unwrap();
        submitted.wait().unwrap();
        let totals = common::drive(ticket).unwrap();
        // Record, then run unchanged: every element but the planted one is what a plain batch writes.
        for (i, total) in totals.iter().enumerate() {
            if Some(i) != planted {
                assert_eq!(
                    *total,
                    table[idx[i] as usize] * 2 + 1,
                    "frame {frame}, element {i}"
                );
            }
        }
        let launches = device.take_debug_launches();
        if !debug_build() {
            assert!(launches.is_empty(), "{launches:?}");
            continue;
        }
        assert_eq!(launches.len(), 2, "frame {frame}: {launches:?}");
        eprintln!("debug_generated frame {frame}: {}", launches[0]);
        check_pick_launch(&launches[0], frame, 0, planted);
        check_pick_launch(&launches[1], frame, 1, None);
    }
    assert_eq!(device.debug_reports_dropped(), 0);
}

const CAP: u32 = 256;

struct Counted {
    size: Param<u32>,
    n: Stage<u32, D1>,
    x: Stage<u32, D1>,
    c: Stage<u32, D1>,
}

/// A counted stage whose count input is as long as the parameter `size` (one word to begin with).
fn build_counted(
    device: &Arc<HeadlessDevice>,
) -> Result<(Batch<HeadlessDevice>, Counted), BatchError> {
    gpu_batch!("counted", on(device); in_flight(1); |b| {
        let size = b.param::<u32>(1u32);
        let n = b.input::<u32>(&size);
        let x = b.input::<u32>(CAP);
        let c = gpu_task!(count(n); CAP, |i| -> u32 { x[i] * 3u32 });
        Counted { size, n, x, c }
    })
}

/// A counted stage of a `gpu_batch!` is two debug kernels, the args kernel (dispatch 0) and the counted kernel (dispatch
/// 1), and a frame reads both. An empty count buffer, the one input that would make the args kernel index past its
/// buffer, is refused before any dispatch (`NotCount` when the batch is built, `IndependentLengthEmpty` when a frame
/// resizes it to nothing), so no report can come from it: the frame that was refused leaves no report and no lease, and
/// the next frame is clean. A count above the capacity is clamped, and clean.
#[test]
fn a_counted_gpu_batch_stage_reports_clean_args_and_counted_dispatches_and_an_empty_count_is_refused()
 {
    let device = handle();
    drain(&device);
    let x: Vec<u32> = (0..CAP).collect();
    let before = device.buffer_pool_stats().outstanding;
    let (mut batch, h) = build_counted(&device).unwrap();
    for (frame, count) in [(0u64, 100u32), (1, 100_000)] {
        let mut run = common::drive(batch.begin()).unwrap();
        run.write(&h.n, &[count]).unwrap();
        run.write(&h.x, &x).unwrap();
        let ticket = run.ticket(&h.c).unwrap();
        run.submit().unwrap().wait().unwrap();
        let rows = common::drive(ticket).unwrap();
        let live = count.min(CAP) as usize;
        assert_eq!(
            rows[..live],
            x[..live].iter().map(|v| v * 3).collect::<Vec<_>>()[..]
        );
        let launches = device.take_debug_launches();
        if !debug_build() {
            assert!(launches.is_empty(), "{launches:?}");
            continue;
        }
        assert_eq!(launches.len(), 2, "frame {frame}: {launches:?}");
        for (dispatch, launch) in launches.iter().enumerate() {
            assert_eq!(
                (launch.batch, launch.dispatch),
                (frame, dispatch),
                "{launch}"
            );
            assert!(launch.report.is_clean(), "{launch}");
        }
    }
    // The count buffer is empty: refused by the frame, before it records anything.
    let mut run = common::drive(batch.begin()).unwrap();
    let refused = run
        .set(&h.size, 0)
        .expect_err("an empty count buffer is refused");
    eprintln!("debug_generated empty count: {refused:?}");
    assert!(
        matches!(
            &refused,
            BatchError::StageDevice { source, .. } if source.to_string().contains("IndependentLengthEmpty")
                || format!("{source:?}").contains("IndependentLengthEmpty")
        ),
        "{refused:?}"
    );
    drop(run);
    assert!(device.take_debug_launches().is_empty());
    // The refused frame took no batch number and no lease: the next frame is batch 2, clean.
    let mut run = common::drive(batch.begin()).unwrap();
    run.write(&h.n, &[7]).unwrap();
    run.write(&h.x, &x).unwrap();
    let ticket = run.ticket(&h.c).unwrap();
    run.submit().unwrap().wait().unwrap();
    let _ = common::drive(ticket).unwrap();
    let launches = device.take_debug_launches();
    if debug_build() {
        assert_eq!(launches.len(), 2, "{launches:?}");
        assert!(
            launches
                .iter()
                .all(|launch| launch.batch == 2 && launch.report.is_clean()),
            "{launches:?}"
        );
    }
    drop(batch);
    assert_eq!(
        device.buffer_pool_stats().outstanding,
        before,
        "the buffers of the batch and its debug leases are back in the pool"
    );
}

struct Pair {
    x: Stage<u32, D1>,
    y: Stage<u32, D1>,
    q: Stage<u32, D1>,
    s: Stage<u32, D1>,
}

/// Two sibling stages under `fuse(on);`, the first checked and the second opted out.
fn build_pair_mixed(
    device: &Arc<HeadlessDevice>,
) -> Result<(Batch<HeadlessDevice>, Pair), BatchError> {
    gpu_batch!("pair-mixed", on(device); in_flight(1); fuse(on); |b| {
        let x = b.input::<u32>(TABLE);
        let y = b.input::<u32>(TABLE);
        let q = gpu_task!(TABLE, |i| -> u32 { x[i] / y[i] });
        let s = gpu_task!(debug = "off"; TABLE, |i| -> u32 { x[i] + y[i] });
        Pair { x, y, q, s }
    })
}

/// The same pair with both stages checked.
fn build_pair_checked(
    device: &Arc<HeadlessDevice>,
) -> Result<(Batch<HeadlessDevice>, Pair), BatchError> {
    gpu_batch!("pair-checked", on(device); in_flight(1); fuse(on); |b| {
        let x = b.input::<u32>(TABLE);
        let y = b.input::<u32>(TABLE);
        let q = gpu_task!(TABLE, |i| -> u32 { x[i] / y[i] });
        let s = gpu_task!(TABLE, |i| -> u32 { x[i] + y[i] });
        Pair { x, y, q, s }
    })
}

/// One frame of a pair batch with a zero divisor at element 3: the values and the reports taken.
fn pair_frame(
    device: &HeadlessDevice,
    batch: &mut Batch<HeadlessDevice>,
    h: &Pair,
) -> (Vec<u32>, Vec<u32>, Vec<DebugLaunch>) {
    let x: Vec<u32> = (0..TABLE).map(|i| i + 10).collect();
    let mut y: Vec<u32> = (0..TABLE).map(|i| i % 5 + 1).collect();
    y[3] = 0;
    let mut run = common::drive(batch.begin()).unwrap();
    run.write(&h.x, &x).unwrap();
    run.write(&h.y, &y).unwrap();
    let (q, s) = (run.ticket(&h.q).unwrap(), run.ticket(&h.s).unwrap());
    run.submit().unwrap().wait().unwrap();
    let (q, s) = (common::drive(q).unwrap(), common::drive(s).unwrap());
    for i in (0..TABLE as usize).filter(|&i| i != 3) {
        assert_eq!(q[i], x[i] / y[i], "q, element {i}");
    }
    for i in 0..TABLE as usize {
        assert_eq!(s[i], x[i] + y[i], "s, element {i}");
    }
    (q, s, device.take_debug_launches())
}

#[test]
fn an_opted_out_stage_beside_a_checked_one_runs_unfused_under_fuse_on_and_only_the_checked_one_reports()
 {
    let device = handle();
    drain(&device);
    let (mut mixed, h) = build_pair_mixed(&device).unwrap();
    let (_, _, launches) = pair_frame(&device, &mut mixed, &h);
    let (mut checked, h) = build_pair_checked(&device).unwrap();
    let (_, _, control) = pair_frame(&device, &mut checked, &h);
    if !debug_build() {
        assert!(
            launches.is_empty() && control.is_empty(),
            "{launches:?} {control:?}"
        );
        return;
    }
    eprintln!(
        "debug_generated mixed pair: {launches:?}\ndebug_generated checked pair: {control:?}"
    );
    // Both checked: one fused kernel, one report, with the zero divisor of element 3.
    assert_eq!(control.len(), 1, "{control:?}");
    assert_eq!(control[0].report.faults.len(), 1, "{}", control[0]);
    assert_eq!(
        control[0].report.faults[0].kind,
        gust::debug::FaultKind::ZeroDivisor
    );
    assert_eq!(control[0].report.faults[0].element, [3, 0, 0]);
    // One checked, one opted out: two kernels, so only the checked stage's own kernel reports, the same fault.
    assert_eq!(launches.len(), 1, "{launches:?}");
    assert_eq!(launches[0].report.faults.len(), 1, "{}", launches[0]);
    assert_eq!(
        launches[0].report.faults[0].kind,
        gust::debug::FaultKind::ZeroDivisor
    );
    assert_eq!(launches[0].report.faults[0].element, [3, 0, 0]);
    assert_ne!(
        launches[0].report.kernel, control[0].report.kernel,
        "the checked stage of the mixed pair is its own kernel, not the fused one"
    );
}

#[test]
fn a_fused_kernels_report_names_its_members_and_every_report_carries_the_frame_number() {
    let device = handle();
    drain(&device);
    let (mut checked, h) = build_pair_checked(&device).unwrap();
    let (_, _, first) = pair_frame(&device, &mut checked, &h);
    let (_, _, second) = pair_frame(&device, &mut checked, &h);
    if !debug_build() {
        assert!(
            first.is_empty() && second.is_empty(),
            "{first:?} {second:?}"
        );
        return;
    }
    assert_eq!(first.len(), 1, "{first:?}");
    assert_eq!(second.len(), 1, "{second:?}");
    // The members in order, then the generated kernel, whose module is the hash.
    let kernel = &first[0].report.kernel;
    assert!(kernel.starts_with("fused(q+s) __gust_pf_"), "{kernel}");
    assert!(kernel.ends_with("::run"), "{kernel}");
    // Frames count from 1 on the batch; the device's `batch` number counts debug batches (one per frame or call that
    // has a debug kernel), and the launches of one frame share it.
    assert_eq!(first[0].frame, Some(1), "{first:?}");
    assert_eq!(second[0].frame, Some(2), "{second:?}");
    assert!(
        first[0].to_string().starts_with(&format!(
            "batch {}, frame 1, dispatch 0: fused(q+s) ",
            first[0].batch
        )),
        "{}",
        first[0]
    );
}

struct SizedPair {
    size: Param<u32>,
    x: Stage<u32, D1>,
    y: Stage<u32, D1>,
    q: Stage<u32, D1>,
    s: Stage<u32, D1>,
}

/// The checked pair of `build_pair_checked` with every extent following the parameter `size`: a `set` that changes it
/// re-prepares the stages of the batch (the `remake` path), and the fused kernel must keep its label through it.
fn build_pair_sized(
    device: &Arc<HeadlessDevice>,
) -> Result<(Batch<HeadlessDevice>, SizedPair), BatchError> {
    gpu_batch!("pair-sized", on(device); in_flight(1); fuse(on); |b| {
        let size = b.param::<u32>(TABLE);
        let x = b.input::<u32>(&size);
        let y = b.input::<u32>(&size);
        let q = gpu_task!(&size, |i| -> u32 { x[i] / y[i] });
        let s = gpu_task!(&size, |i| -> u32 { x[i] + y[i] });
        SizedPair { size, x, y, q, s }
    })
}

/// A `set` of the parameter that sizes a fused pair re-prepares its kernel: the report of the frame after it still
/// names the members (`fused(q+s)`) and the frame number goes on counting.
#[test]
fn a_fused_pair_keeps_its_name_in_the_frames_after_a_resize_re_prepares_its_stages() {
    let device = handle();
    drain(&device);
    let (mut batch, h) = build_pair_sized(&device).unwrap();
    let mut seen = Vec::new();
    for (frame, rows) in [TABLE, TABLE / 2, TABLE].into_iter().enumerate() {
        let x: Vec<u32> = (0..rows).map(|i| i + 10).collect();
        let y: Vec<u32> = (0..rows).map(|i| i % 5 + 1).collect();
        let mut run = common::drive(batch.begin()).unwrap();
        if frame > 0 {
            run.set(&h.size, rows).unwrap();
        }
        run.write(&h.x, &x).unwrap();
        run.write(&h.y, &y).unwrap();
        let (q, s) = (run.ticket(&h.q).unwrap(), run.ticket(&h.s).unwrap());
        run.submit().unwrap().wait().unwrap();
        let (q, s) = (common::drive(q).unwrap(), common::drive(s).unwrap());
        for i in 0..rows as usize {
            assert_eq!(q[i], x[i] / y[i], "frame {frame}, q, element {i}");
            assert_eq!(s[i], x[i] + y[i], "frame {frame}, s, element {i}");
        }
        seen.push(device.take_debug_launches());
    }
    if !debug_build() {
        assert!(seen.iter().all(Vec::is_empty), "{seen:?}");
        return;
    }
    for (frame, launches) in seen.iter().enumerate() {
        assert_eq!(launches.len(), 1, "frame {frame}: {launches:?}");
        let kernel = &launches[0].report.kernel;
        assert!(
            kernel.starts_with("fused(q+s) __gust_pf_"),
            "frame {frame}: {kernel}"
        );
        assert_eq!(launches[0].frame, Some(frame as u64 + 1), "{launches:?}");
    }
}

const ROWS: u32 = 300;
const CELLS: u32 = 40;

struct Spare {
    cell: Stage<u32, D1>,
    owner: Stage<u32, D1>,
    seen: Stage<u32, D1>,
}

/// A carried deferred target: the reader stands before the writer, so a ticket of `owner` asks for the spare sync that
/// merges the frame before. The writer reads `cell[i + 1]`, one past the end for the last row.
#[allow(clippy::let_unit_value)]
fn build_spare(device: &Arc<HeadlessDevice>) -> Result<(Batch<HeadlessDevice>, Spare), BatchError> {
    gpu_batch!("spare", on(device); in_flight(1); |b| {
        let cell = b.input::<u32>(ROWS);
        let owner = b.deferred::<u32, LastWriter>(CELLS);
        let seen = gpu_task!(CELLS, |k| -> u32 { owner[k] });
        let _w = gpu_task!(ROWS, deferred(&mut owner), |i| { owner[cell[i + 1u32] % 40u32] = i * 3u32 + 7u32; });
        Spare { cell, owner, seen }
    })
}

#[test]
fn the_spare_sync_of_a_carried_target_is_a_plain_kernel_and_the_frames_report_only_their_own_stages()
 {
    let device = handle();
    drain(&device);
    let base = device.buffer_pool_stats().outstanding;
    let (mut batch, h) = build_spare(&device).unwrap();
    let cell: Vec<u32> = (0..ROWS).map(|i| i % CELLS).collect();
    for frame in 0..4u64 {
        let mut run = common::drive(batch.begin()).unwrap();
        run.write(&h.cell, &cell).unwrap();
        // The ticket of the target asks for the spare sync, recorded at the end of this frame (a plain kernel, so it
        // does not report).
        let owner = run.ticket(&h.owner).unwrap();
        let seen = run.ticket(&h.seen).unwrap();
        run.submit().unwrap().wait().unwrap();
        let _ = (common::drive(owner).unwrap(), common::drive(seen).unwrap());
        let launches = device.take_debug_launches();
        if !debug_build() {
            assert!(launches.is_empty(), "{launches:?}");
            continue;
        }
        eprintln!("debug_generated spare frame {frame}: {launches:?}");
        // The reader and the writer, both checked; the syncs (in the list and the spare one) are plain kernels.
        assert_eq!(launches.len(), 2, "frame {frame}: {launches:?}");
        assert!(
            launches.iter().all(|launch| launch.batch == frame),
            "{launches:?}"
        );
        assert!(launches[0].report.is_clean(), "{}", launches[0]);
        // The list's sync is dispatch 0, the reader is 1 and the writer is 2.
        assert_eq!(
            (launches[0].dispatch, launches[1].dispatch),
            (1, 2),
            "{launches:?}"
        );
        assert_eq!(launches[1].report.faults.len(), 1, "{}", launches[1]);
        let fault = &launches[1].report.faults[0];
        assert_eq!(fault.kind, gust::debug::FaultKind::Index);
        assert_eq!(fault.element, [ROWS - 1, 0, 0]);
    }
    assert_eq!(device.debug_reports_dropped(), 0);
    drop(batch);
    assert_eq!(
        device.buffer_pool_stats().outstanding,
        base,
        "every debug buffer is back in the pool: none was left unread"
    );
}

const ROWS_MORE: u32 = 400;

struct Resized {
    rows: Param<u32>,
    cell: Stage<u32, D1>,
    owner: Stage<u32, D1>,
    seen: Stage<u32, D1>,
}

/// The carried target of `build_spare` with the writer's rows following the parameter `rows`: a `set` that changes it
/// replaces the writer's row values and keeps the target and its bins, so the batch runs `apply_pending` (the spare
/// sync, in a submission of its own that nobody waits for) before it resizes.
#[allow(clippy::let_unit_value)]
fn build_resized(
    device: &Arc<HeadlessDevice>,
) -> Result<(Batch<HeadlessDevice>, Resized), BatchError> {
    gpu_batch!("resized", on(device); in_flight(1); |b| {
        let rows = b.param::<u32>(ROWS);
        let cell = b.input::<u32>(&rows);
        let owner = b.deferred::<u32, LastWriter>(CELLS);
        let seen = gpu_task!(CELLS, |k| -> u32 { owner[k] });
        let _w = gpu_task!(&rows, deferred(&mut owner), |i| { owner[cell[i] % 40u32] = i * 3u32 + 7u32; });
        Resized { rows, cell, owner, seen }
    })
}

/// What a writer of `rows` rows leaves in the target: the last row to name a cell wins (`LastWriter`).
fn merged(rows: u32) -> Vec<u32> {
    let mut cells = vec![0u32; CELLS as usize];
    for i in 0..rows {
        cells[(i % CELLS) as usize] = i * 3 + 7;
    }
    cells
}

/// A `set` that resizes the writer's rows reaches `apply_pending` (the plain spare sync, run before the resize). The
/// frame still reports its own dispatches with the next batch number, the merge it made is right, and no report is
/// dropped unread (the proxy ruling Q18, condition 5).
#[test]
fn a_set_that_resizes_a_carried_writer_runs_the_spare_sync_and_the_frames_still_report_their_own_dispatches()
 {
    let device = handle();
    drain(&device);
    let base = device.buffer_pool_stats().outstanding;
    let (mut batch, h) = build_resized(&device).unwrap();
    let sizes = [ROWS, ROWS_MORE, ROWS, ROWS_MORE];
    for (frame, &rows) in sizes.iter().enumerate() {
        let frame = frame as u64;
        let mut run = common::drive(batch.begin()).unwrap();
        if frame > 0 {
            // The rows change, the target does not: the writer of the frame before left its marks pending.
            run.set(&h.rows, rows).unwrap();
        }
        let cell: Vec<u32> = (0..rows).map(|i| i % CELLS).collect();
        run.write(&h.cell, &cell).unwrap();
        let owner = run.ticket(&h.owner).unwrap();
        let seen = run.ticket(&h.seen).unwrap();
        run.submit().unwrap().wait().unwrap();
        let (owner, seen) = (common::drive(owner).unwrap(), common::drive(seen).unwrap());
        // The reader sees the merge of the frame before (made by `apply_pending` when the rows changed), the ticket of
        // the target sees this frame's own writes.
        let before = if frame == 0 {
            vec![0; CELLS as usize]
        } else {
            merged(sizes[frame as usize - 1])
        };
        assert_eq!(seen, before, "frame {frame}: the reader");
        assert_eq!(owner, merged(rows), "frame {frame}: the target");
        let launches = device.take_debug_launches();
        if !debug_build() {
            assert!(launches.is_empty(), "{launches:?}");
            continue;
        }
        eprintln!("debug_generated resized frame {frame}: {launches:?}");
        // The reader and the writer, both checked and clean; the syncs are plain kernels (the list's is dispatch 0).
        assert_eq!(launches.len(), 2, "frame {frame}: {launches:?}");
        for (launch, dispatch) in launches.iter().zip([1, 2]) {
            assert_eq!(
                (launch.batch, launch.dispatch),
                (frame, dispatch),
                "{launch}"
            );
            assert!(launch.report.is_clean(), "{launch}");
        }
        // The run `set` made before the resize left no report behind and none was dropped unread.
        assert_eq!(device.debug_reports_dropped(), 0, "frame {frame}");
    }
    assert_eq!(device.debug_reports_dropped(), 0);
    drop(batch);
    assert_eq!(
        device.buffer_pool_stats().outstanding,
        base,
        "every debug buffer is back in the pool: none was left unread"
    );
}

struct Asserted {
    src: Stage<u32, D1>,
    limit: Stage<u32, D1>,
    out: Stage<u32, D1>,
}

/// A stage that asserts and logs (m15.dbg1s): `limit` is read only inside the assert, so the stage captures it only
/// because the arguments of the assert are read; `out` is a plain second stage.
fn build_asserted(
    device: &Arc<HeadlessDevice>,
) -> Result<(Batch<HeadlessDevice>, Asserted), BatchError> {
    gpu_batch!("asserted", on(device); in_flight(2); |b| {
        let src = b.input::<u32>(5u32);
        let limit = b.input::<u32>(5u32);
        let checked = gpu_task!(5u32, |i| -> u32 {
            gpu_assert!(src[i] < limit[i]);
            gpu_log!("src {u} at {u}", src[i], i);
            src[i] * 2u32
        });
        let out = gpu_task!(5u32, |i| -> u32 { checked[i] + 1u32 });
        Asserted { src, limit, out }
    })
}

#[test]
fn a_gpu_batch_stage_assert_and_log_report_in_the_frame_and_the_values_are_unchanged() {
    let device = handle();
    drain(&device);
    let (mut batch, h) = build_asserted(&device).unwrap();
    let mut run = common::drive(batch.begin()).unwrap();
    run.write(&h.src, &PLANTED).unwrap();
    run.write(&h.limit, &[10u32; 5]).unwrap();
    let ticket = run.ticket(&h.out).unwrap();
    run.submit().unwrap().wait().unwrap();
    let out = common::drive(ticket).unwrap();
    // Record, then run unchanged.
    assert_eq!(out, [3, 101, 7, 121, 11]);
    let launches = device.take_debug_launches();
    if !debug_build() {
        assert!(launches.is_empty(), "{launches:?}");
        return;
    }
    assert_eq!(launches.len(), 2, "{launches:?}");
    let first = &launches[0];
    eprintln!("debug_generated asserted frame: {first}");
    assert_eq!((first.batch, first.dispatch), (0, 0), "{first}");
    let mut elements: Vec<_> = first
        .report
        .faults
        .iter()
        .map(|fault| {
            assert_eq!(fault.kind, gust::debug::FaultKind::Assert, "{first}");
            fault.element
        })
        .collect();
    elements.sort();
    assert_eq!(elements, vec![[1, 0, 0], [3, 0, 0]], "{first}");
    assert_eq!(first.report.log_attempts, 5, "{first}");
    assert!(launches[1].report.is_clean(), "{}", launches[1]);
    assert_eq!(device.debug_reports_dropped(), 0);
}

// ---- the wait of a frame while the next one runs (m15.inflightdbg, D401) ----

/// Iterations of the spin that frame N+1 runs: 4M dependent xorshift steps per thread, about 25 to 35 ms on the
/// development GPU (estimated from the 1 << 23 steps of `async_readback`, which take about 40 ms; not measured for
/// this kernel). The literal in the kernel below must equal this value (`4194304u32`). The loop count is a constant, so the
/// kernel is bounded whatever the input.
const SPIN_STEPS: u32 = 1 << 22;

/// `acc` after `SPIN_STEPS` xorshift steps, the host form of the kernel's loop body.
fn spun(seed: u32) -> u32 {
    (0..SPIN_STEPS).fold(seed, |mut acc, _| {
        acc ^= acc << 13;
        acc ^= acc >> 17;
        acc ^ (acc << 5)
    })
}

struct Spin {
    go: Stage<u32, D1>,
    out: Stage<u32, D1>,
}

/// One stage over four elements: a `go` of 1 spins, any other value does not; a `go` of 2 or more fails the assert.
fn build_spin(device: &Arc<HeadlessDevice>) -> Result<(Batch<HeadlessDevice>, Spin), BatchError> {
    gpu_batch!("spin", on(device); in_flight(2); |b| {
        let go = b.input::<u32>(4u32);
        let out = gpu_task!(4u32, |i| -> u32 {
            gpu_assert!(go[i] < 2u32);
            let mut acc = i + 1u32;
            if go[i] == 1u32 {
                for _ in 0u32..4194304u32 {
                    acc ^= acc << 13u32;
                    acc ^= acc >> 17u32;
                    acc ^= acc << 5u32;
                }
            }
            acc
        });
        Spin { go, out }
    })
}

/// Two frames in flight (`in_flight(2)`): frame N is quick and has a failing assert, frame N+1 spins for tens of
/// milliseconds. `Submitted::wait` of frame N returns and reads frame N's reports while frame N+1 is still running: the
/// device-wide wait that `collect_recorded_blocking` made before m15.dbg2bcost would have waited for frame N+1 as well.
/// Frame N+1 is seen running by polling its completion once after N's wait (`Pending`), never by a time threshold;
/// the poll is a single non-blocking `PollType::Poll`. A test thread that is descheduled for the length of the spin
/// sees frame N+1 done, so three attempts must show it running at least once (the precedent of `async_readback`). A
/// software adapter runs the kernel on the polling thread, so it cannot show the pending path: the assertion is skipped
/// there and the values are checked on every adapter.
#[test]
fn a_frames_wait_returns_and_reads_its_reports_while_the_next_frame_is_still_running() {
    use std::future::Future;
    use std::task::{Context, Poll, Waker};

    let device = handle();
    drain(&device);
    let (mut batch, h) = build_spin(&device).unwrap();
    // Warm up: the pipeline is compiled and cached by a clean, quick frame before a frame is timed.
    let mut run = common::drive(batch.begin()).unwrap();
    run.write(&h.go, &[0u32; 4]).unwrap();
    run.submit().unwrap().wait().unwrap();
    let _ = device.take_debug_launches();

    let mut seen_running = false;
    for attempt in 0..3 {
        // Frame N: quick, element 3 fails the assert (`go` 9). Frame N+1: every element spins.
        let mut first = common::drive(batch.begin()).unwrap();
        first.write(&h.go, &[0, 0, 0, 9]).unwrap();
        let first_ticket = first.ticket(&h.out).unwrap();
        let first_frame = first.submit().unwrap();
        let mut second = common::drive(batch.begin()).unwrap();
        second.write(&h.go, &[1u32; 4]).unwrap();
        let second_ticket = second.ticket(&h.out).unwrap();
        let second_frame = second.submit().unwrap();

        first_frame.wait().unwrap();
        // Frame N's reports are in hand when its wait returns; frame N+1's are not read yet.
        let launches = device.take_debug_launches();
        // One non-blocking look at frame N+1, taken right after frame N's wait returned.
        let mut finished = std::pin::pin!(second_frame.finished());
        let mut context = Context::from_waker(Waker::noop());
        let still_running = match finished.as_mut().poll(&mut context) {
            Poll::Pending => true,
            Poll::Ready(result) => {
                result.unwrap();
                false
            }
        };
        if debug_build() {
            assert_eq!(launches.len(), 1, "attempt {attempt}: {launches:?}");
            let fault = &launches[0].report.faults;
            assert_eq!(fault.len(), 1, "{}", launches[0]);
            assert_eq!(fault[0].kind, gust::debug::FaultKind::Assert);
            assert_eq!(fault[0].element, [3, 0, 0]);
        } else {
            assert!(launches.is_empty(), "{launches:?}");
        }
        assert_eq!(common::drive(first_ticket).unwrap(), [1, 2, 3, 4]);

        // Frame N+1 completes, with its own clean report and the spun values.
        if still_running {
            common::drive(finished.as_mut()).unwrap();
        }
        let expected: Vec<u32> = (1..=4).map(spun).collect();
        assert_eq!(common::drive(second_ticket).unwrap(), expected);
        let launches = device.take_debug_launches();
        if debug_build() {
            assert_eq!(launches.len(), 1, "{launches:?}");
            assert!(launches[0].report.is_clean(), "{}", launches[0]);
        }
        eprintln!(
            "debug_generated in-flight wait, attempt {attempt}: frame N+1 running after N's wait: {still_running}"
        );
        seen_running |= still_running;
        if seen_running {
            break;
        }
    }
    if common::is_cpu_adapter(&device) {
        eprintln!(
            "running-frame assertion skipped: adapter {:?} is a software adapter (device_type Cpu)",
            device.adapter_info().name
        );
        return;
    }
    assert!(
        seen_running,
        "frame N's wait never returned before frame N+1 had finished in three attempts: the wait covers later work"
    );
}
