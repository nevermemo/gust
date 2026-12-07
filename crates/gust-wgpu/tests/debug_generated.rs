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
