//! Counted stages and the per-dimension dispatch limit (m15.cntlimit; Gpu tier).
//!
//! A counted stage (`gpu_task!(count(n); ..)`) runs over a two-dimensional grid of workgroups, `x <= 65535` along the
//! first axis and the rest along y, and computes its row from both. The expectations here are the host reference, never
//! the stage's own shadow:
//!
//! - A stage whose rows need more than 65535 groups (so y > 1) writes every row below the count once, with the value
//!   the host computes, and no row from the count on, whichever launch the device takes.
//! - A device whose per-dimension limit is below 65535 (a device lowered with `with_limits`, which predicts the launch of
//!   a real device with that limit, or a caller's device that asked for fewer groups and GUST adopted) takes the bounded
//!   launch even when the indirect one is wanted: the host cuts it into pieces that keep the row of every invocation, or
//!   refuses it as `DeviceLimit` when the pieces are too many. Never a launch that quietly does less.
//! - What the device does with an indirect dispatch whose x is above its limit (the user's `run_indirect` arguments are
//!   the user's responsibility): measured here and written down in `docs/EXECUTION_GRAPH.md`.

mod common;

use std::sync::Arc;

use common::{device_logged, drive};
use gust::batch::{Batch, CountedLaunch, D1, Error, Stage, set_counted_launch};
use gust::{Independent, gpu_batch, gpu_task};
use gust_wgpu::{GpuBufferAccess, HeadlessDevice, StagedGraph, wgpu};

/// The workgroup of the counted stage (the default of a 1-D stage).
const WG: u32 = 256;

#[derive(Clone, Copy)]
struct Handles {
    n: Stage<u32, D1>,
    out: Stage<u32, D1>,
}

fn build(
    device: &Arc<HeadlessDevice>,
    capacity: u32,
) -> Result<(Batch<HeadlessDevice>, Handles), Error> {
    gpu_batch!("counted-limit", on(device); in_flight(1); |b| {
        let n = b.input::<u32>(1u32);
        let out = gpu_task!(count(n); capacity, |i| -> u32 { i * 7u32 + 1u32 });
        Handles { n, out }
    })
}

/// One frame of a counted stage over `capacity` rows at count `n`: the whole output buffer.
fn run(device: &Arc<HeadlessDevice>, capacity: u32, n: u32) -> Result<Vec<u32>, Error> {
    let (mut batch, h) = build(device, capacity)?;
    drive(async {
        let mut frame = batch.begin().await?;
        frame.write(&h.n, &[n])?;
        let out = frame.ticket(&h.out)?;
        let _submitted = frame.submit()?;
        out.await
    })
}

/// The rows the stage must leave: `i * 7 + 1` below the count (and the capacity), the zeros of a fresh buffer from it on.
fn reference(capacity: u32, n: u32) -> Vec<u32> {
    (0..capacity)
        .map(|i| if i < n { i * 7 + 1 } else { 0 })
        .collect()
}

/// Every row against the reference, naming the first that differs.
#[track_caller]
fn assert_rows(got: &[u32], capacity: u32, n: u32, what: &str) {
    assert_eq!(got.len(), capacity as usize, "{what}: length");
    let expected = reference(capacity, n);
    if let Some(row) = (0..got.len()).find(|&row| got[row] != expected[row]) {
        panic!(
            "{what}: row {row} is {}, the host reference says {}",
            got[row], expected[row]
        );
    }
}

/// Forces a launch for the batches this thread builds until it is dropped.
struct Launch;

impl Launch {
    fn set(launch: CountedLaunch) -> Self {
        set_counted_launch(Some(launch));
        Self
    }
}

impl Drop for Launch {
    fn drop(&mut self) {
        set_counted_launch(None);
    }
}

fn lowered(device: HeadlessDevice, groups: u32) -> Arc<HeadlessDevice> {
    let mut limits = device.limits().clone();
    limits.max_compute_workgroups_per_dimension = groups;
    Arc::new(
        device
            .with_limits(limits)
            .expect("lowering limits is allowed"),
    )
}

// ---- y > 1 at the default limit ----

/// 65537 groups of `WG` rows: x = 65535 and y = 2. The count leaves the last rows out.
fn y_above_one(launch: CountedLaunch) {
    let device = Arc::new(device_logged("counted_limit y > 1"));
    let _launch = Launch::set(launch);
    HeadlessDevice::counted_probe(true);
    let capacity = 65_537 * WG;
    for n in [capacity - 3, capacity, u32::MAX] {
        // The batch stays alive until its args buffer was read: the probe holds the buffer weakly.
        let (mut batch, h) = build(&device, capacity).unwrap();
        let got = drive(async {
            let mut frame = batch.begin().await?;
            frame.write(&h.n, &[n])?;
            let out = frame.ticket(&h.out)?;
            let _submitted = frame.submit()?;
            out.await
        })
        .unwrap();
        assert_rows(&got, capacity, n, &format!("{launch:?}, n = {n}"));
        let args = HeadlessDevice::counted_probe_args();
        if launch == CountedLaunch::Indirect {
            assert_eq!(args.len(), 1, "one args buffer for the batch");
            let words = device.read_typed_buffer(&*args[0]).unwrap();
            assert_eq!(words[..], [65_535, 2, 1], "the grid of 65537 groups");
        } else {
            assert!(args.is_empty(), "the bounded launch has no args buffer");
        }
        drop(batch);
        HeadlessDevice::counted_probe(true);
    }
    HeadlessDevice::counted_probe(false);
}

#[test]
fn a_counted_stage_over_more_than_65535_groups_writes_every_row_indirect() {
    y_above_one(CountedLaunch::Indirect);
}

#[test]
fn a_counted_stage_over_more_than_65535_groups_writes_every_row_bounded() {
    y_above_one(CountedLaunch::Bounded);
}

// ---- a device lowered with `with_limits` ----

/// The limit is four groups per dimension and the stage needs 20: whichever launch is wanted, the device takes the
/// bounded one (no args buffer, no indirect launch), cut into pieces. Both give the reference.
fn lowered_limit_runs_whole(launch: CountedLaunch) {
    let device = lowered(device_logged("counted_limit lowered"), 4);
    let _launch = Launch::set(launch);
    HeadlessDevice::counted_probe(true);
    let capacity = 20 * WG;
    for n in [0, 1, WG + 1, capacity - 7, capacity] {
        let got = run(&device, capacity, n).unwrap();
        assert_rows(&got, capacity, n, &format!("{launch:?}, n = {n}"));
    }
    assert!(
        HeadlessDevice::counted_probe_args().is_empty(),
        "{launch:?}: a device lowered to four groups has no args buffer"
    );
    assert_eq!(
        HeadlessDevice::counted_probe_launches(),
        0,
        "{launch:?}: a device lowered to four groups makes no indirect launch"
    );
    HeadlessDevice::counted_probe(false);
}

#[test]
fn a_counted_stage_on_a_device_lowered_to_four_groups_equals_the_reference_indirect() {
    lowered_limit_runs_whole(CountedLaunch::Indirect);
}

#[test]
fn a_counted_stage_on_a_device_lowered_to_four_groups_equals_the_reference_bounded() {
    lowered_limit_runs_whole(CountedLaunch::Bounded);
}

/// The refusal of a stage that needs too many pieces: `DeviceLimit`, by name, before anything runs.
#[track_caller]
fn assert_refused_for_pieces(device: &Arc<HeadlessDevice>, capacity: u32, what: &str) {
    let error = run(device, capacity, capacity).expect_err("too many pieces");
    let text = error.to_string();
    println!("{what}: {text}");
    assert!(
        matches!(error, Error::StageDevice { .. }),
        "{what}: wrong error kind: {text}"
    );
    assert!(text.contains("split dispatches"), "{what}: {text}");
}

/// 65537 groups at four per dimension: the bounded launch would be 16384 pieces along x and 1 along y of the second row,
/// past the most pieces a launch may be cut into. It is refused as `DeviceLimit`, by name, before anything runs, and the
/// indirect launch wanted is refused the same way, since a device lowered to four groups takes the bounded launch.
#[test]
fn the_bounded_launch_that_needs_too_many_pieces_is_refused_never_cut_short() {
    let device = lowered(device_logged("counted_limit pieces"), 4);
    let capacity = 65_537 * WG;
    for launch in [CountedLaunch::Bounded, CountedLaunch::Indirect] {
        let _launch = Launch::set(launch);
        assert_refused_for_pieces(
            &device,
            capacity,
            &format!("{launch:?}, 65537 groups at 4 per dimension"),
        );
    }
}

// ---- an indirect dispatch above the limit (the user's arguments) ----

#[gust::gpu_module]
mod marks {
    #[derive(Debug, PartialEq)]
    pub struct DispatchArgs {
        pub x: uint,
        pub y: uint,
        pub z: uint,
    }

    // One thread per workgroup: every thread that runs marks its own row.
    #[allow(clippy::len_zero)]
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn mark(
        id: SV_DispatchThreadID,
        args: StructuredBuffer<DispatchArgs>,
        mut marks: RWStructuredBuffer<uint>,
    ) {
        if id.x < marks.len() && 0u32 < args.len() {
            marks[id.x] = 1u32;
        }
    }
}

/// How many threads an indirect dispatch of `x` workgroups runs on `device`: the marks it leaves.
fn indirect_threads(device: &HeadlessDevice, x: u32) -> u64 {
    let args = device
        .create_indirect_buffer("args", &[marks::DispatchArgs { x, y: 1, z: 1 }])
        .unwrap();
    let seen =
        device.create_typed_buffer("marks", &vec![0_u32; 65_536], GpuBufferAccess::ReadWrite);
    let call = marks::mark::call(0, Independent(&args), Independent(&seen));
    let mut graph = StagedGraph::new();
    graph.run_indirect(&call, &args);
    device.execute_graph(&graph).unwrap();
    device
        .read_typed_buffer(&seen)
        .unwrap()
        .iter()
        .map(|&mark| u64::from(mark))
        .sum()
}

/// The limit of the real wgpu device, which `with_limits` never changes.
fn real_limit(device: &HeadlessDevice) -> u32 {
    device
        .wgpu_device()
        .limits()
        .max_compute_workgroups_per_dimension
}

#[test]
fn an_indirect_x_above_the_limit_on_a_device_gust_opened_runs_no_threads() {
    let device = device_logged("counted_limit indirect");
    let limit = real_limit(&device);
    println!("INDIRECT real max_compute_workgroups_per_dimension = {limit}");
    assert_eq!(limit, 65_535, "the test is written for the default limit");
    let at = indirect_threads(&device, 65_535);
    let above = indirect_threads(&device, 65_536);
    println!("INDIRECT gust-opened device: x = 65535 ran {at} threads, x = 65536 ran {above}");
    assert_eq!(at, 65_535, "an indirect x at the limit runs in full");
    assert_eq!(above, 0, "an indirect x above the limit runs no thread");
}

/// A device the caller opened (on an instance without `VALIDATION_INDIRECT_CALL` when `flags_without_validation`) and
/// GUST adopted.
fn adopted(flags_without_validation: bool) -> HeadlessDevice {
    adopted_with_limit(flags_without_validation, None)
}

/// [`adopted`], where the caller asked for `groups` workgroups per dimension (`None`: what GUST's request holds). The
/// device's real limit is then that number: wgpu keeps the requested limits.
fn adopted_with_limit(flags_without_validation: bool, groups: Option<u32>) -> HeadlessDevice {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::VULKAN;
    if flags_without_validation {
        descriptor
            .flags
            .remove(wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL);
    }
    let adapter = pollster::block_on(wgpu::Instance::new(descriptor).request_adapter(
        &wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        },
    ))
    .expect("a Vulkan adapter is required; this test must not silently skip");
    let options = gust_wgpu::DeviceOptions::default().with_backends(wgpu::Backends::VULKAN);
    let mut request = options
        .device_request(&adapter)
        .expect("the adapter offers the requested capabilities");
    if let Some(groups) = groups {
        request.limits.max_compute_workgroups_per_dimension = groups;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("caller device"),
        required_features: request.features,
        required_limits: request.limits,
        ..Default::default()
    }))
    .expect("the adapter opens a device");
    eprintln!("adopted adapter: {}", adapter.get_info().name);
    HeadlessDevice::adopt(&adapter, device, queue, options.capabilities).expect("adopts")
}

/// The count without the flag is undefined in wgpu; it is printed, not asserted.
#[test]
fn an_indirect_x_above_the_limit_on_an_adopted_device_depends_on_the_instance_flags() {
    let validated = adopted(false);
    let unvalidated = adopted(true);
    let with_flag = indirect_threads(&validated, 65_536);
    let without_flag = indirect_threads(&unvalidated, 65_536);
    println!(
        "INDIRECT adopted, x = 65536: instance with VALIDATION_INDIRECT_CALL ran {with_flag} threads, \
         without it {without_flag}"
    );
    assert_eq!(with_flag, 0, "the default instance flags zero the dispatch");
}

/// An adopted device whose caller asked for four groups per dimension has a real limit of four. A counted stage of 20
/// groups with the indirect launch wanted takes the bounded launch (before the fix: the indirect grid was dropped by
/// wgpu, every row stayed 0, no error), and the stage that needs too many pieces is refused by name.
#[test]
fn a_counted_stage_on_an_adopted_device_whose_real_limit_is_four_takes_the_bounded_launch() {
    let device = Arc::new(adopted_with_limit(false, Some(4)));
    assert_eq!(real_limit(&device), 4, "wgpu keeps the requested limit");
    let _launch = Launch::set(CountedLaunch::Indirect);
    HeadlessDevice::counted_probe(true);
    let capacity = 20 * WG;
    for n in [0, 1, WG + 1, capacity - 7, capacity] {
        let got = run(&device, capacity, n).unwrap();
        assert_rows(&got, capacity, n, &format!("adopted at 4, n = {n}"));
    }
    assert!(
        HeadlessDevice::counted_probe_args().is_empty(),
        "no args buffer on a device whose real limit is four"
    );
    assert_eq!(
        HeadlessDevice::counted_probe_launches(),
        0,
        "no indirect launch on a device whose real limit is four"
    );
    assert_refused_for_pieces(&device, 65_537 * WG, "adopted at 4, 65537 groups");
    HeadlessDevice::counted_probe(false);
}
