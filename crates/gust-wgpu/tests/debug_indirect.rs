//! The debug check of an indirect workgroup count above the device limit (slice m15.indcheck, provisional, D344).
//!
//! A kernel built with `GUST_DEBUG=1` that has a debug descriptor (`KernelDescriptor::debug`) and is launched indirectly
//! (`encode_dispatch_indirect`, a staged graph's `run_indirect` or `dispatch_indirect`) gets one extra one-thread pass
//! before its own, which reads the three count words and records `GUST-R0006` in the kernel's report when one is above
//! the device's limit. The launch is not changed: wgpu zeroes it where it validates, and the report says why.
//!
//! Expectations come from the host, never from the check: the limit is read from the device, the counts are written by
//! the test, and "threads run" is read from marks that the kernel leaves in a buffer. Every test runs on the RTX 5090 and
//! only under `GUST_DEBUG=1` (the manifest declares the file `test = false`; `Step::DebugGpu` runs it with the switch).

mod common;

use std::sync::Arc;

use gust::debug::LaunchFault;
use gust::texture::{Address, Filter, R32Float, SamplerOptions, TextureOptions};
use gust::{Access, Independent, KernelDescriptor, LengthRule, Resource, TextureUse};
use gust_wgpu::{
    BufferBinding, BufferDispatch, DebugLaunch, GpuBuffer, GpuBufferAccess, GpuSamplerBinding,
    GpuVec, HeadlessDevice, OwnedTexture2d, RenderUse, StagedGraph, wgpu,
};

#[gust::gpu_module]
mod kernels {
    /// The dispatch arguments of an indirect node: three words.
    #[derive(Debug, PartialEq)]
    pub struct DispatchArgs {
        pub x: uint,
        pub y: uint,
        pub z: uint,
    }

    /// Copies the words of `table` to `args`: the kernel that writes a launch's count on the GPU. It has no checks.
    #[kernel(workgroup_size(1, 1, 1), debug = "off")]
    pub fn write_args(
        id: SV_DispatchThreadID,
        table: StructuredBuffer<uint>,
        mut args: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        if i < table.len() && i < args.len() {
            args[i] = table[i];
        }
    }

    /// One thread per workgroup; every thread that runs marks its own x. A debug kernel (automatic index checks).
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn mark(id: SV_DispatchThreadID, mut marks: RWStructuredBuffer<uint>) {
        if id.x < marks.len() {
            marks[id.x] = 1u32;
        }
    }

    /// The same marks with no automatic checks and no assert: no debug descriptor even under the switch.
    #[kernel(workgroup_size(1, 1, 1), debug = "off")]
    pub fn mark_off(id: SV_DispatchThreadID, mut marks: RWStructuredBuffer<uint>) {
        if id.x < marks.len() {
            marks[id.x] = 1u32;
        }
    }

    /// `debug = "off"` with a `gpu_assert!` of its own: it keeps a debug descriptor (and so a report buffer). The
    /// assert can never fail; it is only there to keep the descriptor.
    #[kernel(workgroup_size(1, 1, 1), debug = "off")]
    pub fn mark_off_asserted(id: SV_DispatchThreadID, mut marks: RWStructuredBuffer<uint>) {
        gpu_assert!(id.x < marks.len() + 1u32);
        if id.x < marks.len() {
            marks[id.x] = 1u32;
        }
    }

    /// Marks, asserting that the thread is below 100: a launch of 101 groups fails it once (thread 100).
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn mark_below_hundred(id: SV_DispatchThreadID, mut marks: RWStructuredBuffer<uint>) {
        gpu_assert!(id.x < 100u32);
        if id.x < marks.len() {
            marks[id.x] = 1u32;
        }
    }

    /// A texture kernel with a debug descriptor (a checked store into `out`): copies each texel of `src` and asserts it
    /// is below 100.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn texel_below_hundred(
        id: SV_DispatchThreadID,
        src: Texture2D<f32>,
        filter: Sampler,
        mut out: RWStructuredBuffer<f32>,
    ) {
        let w = src.width();
        let h = src.height();
        if id.x < w && id.y < h {
            let v = src.sample(
                filter,
                (id.x as f32 + 0.5f32) / w as f32,
                (id.y as f32 + 0.5f32) / h as f32,
            );
            gpu_assert!(v < 100.0f32);
            out[id.y * w + id.x] = v;
        }
    }
}

/// The marks buffer is this long: one word per workgroup of the largest x (the default limit plus one).
const MARKS: usize = 65_536;

/// The files of this test run under `GUST_DEBUG=1` only; without it there is nothing to check.
fn require_debug() {
    assert_eq!(
        option_env!("GUST_DEBUG"),
        Some("1"),
        "debug_indirect runs under GUST_DEBUG=1 only"
    );
}

fn limit_of(device: &HeadlessDevice) -> u32 {
    device.limits().max_compute_workgroups_per_dimension
}

/// The limit of the real wgpu device, which `with_limits` never changes.
fn real_limit(device: &HeadlessDevice) -> u32 {
    device
        .wgpu_device()
        .limits()
        .max_compute_workgroups_per_dimension
}

fn new_encoder(device: &HeadlessDevice) -> wgpu::CommandEncoder {
    device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default())
}

fn marks_buffer(device: &HeadlessDevice) -> GpuBuffer<u32> {
    device.create_typed_buffer("marks", &vec![0_u32; MARKS], GpuBufferAccess::ReadWrite)
}

/// How many threads ran: the marks the kernel left.
fn threads(device: &HeadlessDevice, marks: &GpuBuffer<u32>) -> u64 {
    device
        .read_typed_buffer(marks)
        .unwrap()
        .iter()
        .map(|&mark| u64::from(mark))
        .sum()
}

/// A vector of `words` that a dispatch may read as its arguments.
fn args_vec(handle: &Arc<HeadlessDevice>, words: &[u32]) -> GpuVec<u32> {
    GpuVec::from_slice_with_use_on(handle, words, RenderUse::INDIRECT).unwrap()
}

/// One encoded indirect launch of `kernel` over a fresh marks buffer, from byte `offset` of `args`; the caller's own
/// submission, one wait. Returns the reports taken from the device and how many threads ran.
fn launch_encoded(
    device: &HeadlessDevice,
    kernel: &KernelDescriptor,
    args: &GpuVec<u32>,
    offset: u64,
) -> (Vec<DebugLaunch>, u64) {
    let marks = marks_buffer(device);
    let bindings = [BufferBinding::read_write(&marks).independent_length()];
    let mut encoder = new_encoder(device);
    let job = device
        .encode_dispatch_indirect(
            &mut encoder,
            &BufferDispatch::new(kernel, 1, &bindings),
            args.as_buffer(),
            offset,
        )
        .unwrap();
    let index = device.wgpu_queue().submit([encoder.finish()]);
    let job = job.submitted(&index);
    job.wait().unwrap();
    drop(job);
    (device.take_debug_launches(), threads(device, &marks))
}

/// The one report of `launches`, which must hold exactly one.
#[track_caller]
fn only(launches: &[DebugLaunch]) -> &DebugLaunch {
    assert_eq!(launches.len(), 1, "{launches:?}");
    eprintln!("debug_indirect: {}", launches[0]);
    &launches[0]
}

/// Checks that `launch` holds exactly one launch fault, with `words` and `limit`, and nothing else; and that its text
/// ends in the R0006 line.
#[track_caller]
fn assert_one_fault(launch: &DebugLaunch, words: [u32; 3], limit: u32) {
    let report = &launch.report;
    assert_eq!(
        report.launch_faults,
        [LaunchFault::IndirectCount { words, limit }],
        "{launch}"
    );
    assert_eq!(report.attempts, 1, "{launch}");
    assert!(report.faults.is_empty() && !report.is_clean(), "{launch}");
    let text = report.to_string();
    let line = format!(
        "  GUST-R0006 indirect workgroup count above the device limit: read ({}, {}, {}), limit {limit}, at the launch",
        words[0], words[1], words[2]
    );
    assert!(text.contains("1 fault(s)"), "{text}");
    assert!(text.ends_with(&line), "{text}");
}

#[track_caller]
fn assert_clean(launch: &DebugLaunch) {
    assert!(
        launch.report.is_clean() && launch.report.launch_faults.is_empty(),
        "{launch}"
    );
}

/// The window case, run first (ruling, change 3). The three words are read at a byte offset that is a multiple of 4 and
/// not of the device's `min_storage_buffer_offset_alignment`: below one alignment unit (the window starts at 0), above one
/// unit (it starts above 0), and above two. The words around the three are small values when the three fault (so a
/// shifted read gives other words) and `u32::MAX` when the three are fine (so a shifted read is a false fault).
#[test]
fn an_encoded_indirect_count_is_read_at_every_offset_class() {
    require_debug();
    let handle = common::device_handle();
    let device: &HeadlessDevice = &handle;
    eprintln!("debug_indirect adapter: {}", device.adapter_info().name);
    let alignment = u64::from(
        device
            .wgpu_device()
            .limits()
            .min_storage_buffer_offset_alignment,
    );
    eprintln!("debug_indirect min_storage_buffer_offset_alignment = {alignment}");
    assert!(
        alignment >= 16,
        "the offsets below assume an alignment of at least 16 bytes, this device has {alignment}"
    );
    let limit = limit_of(device);
    let offsets = [0, 12, alignment + 12, 2 * alignment + 4];
    let total_words = (3 * alignment / 4 + 16) as usize;
    let mut classes = Vec::new();
    for offset in offsets {
        let at = (offset / 4) as usize;
        let start = offset - offset % alignment;
        classes.push((offset, start));

        // Three words above the limit among small ones: exactly those three are reported.
        let mut words = vec![1_u32; total_words];
        words[at..at + 3].copy_from_slice(&[limit + 1, 2, 3]);
        let args = args_vec(&handle, &words);
        let (launches, ran) = launch_encoded(device, &kernels::mark::DESCRIPTOR, &args, offset);
        assert_one_fault(only(&launches), [limit + 1, 2, 3], limit);
        assert_eq!(
            ran, 0,
            "offset {offset}: a count above the limit runs nothing"
        );

        // Three fine words among words that would each be a fault: nothing is reported and the launch runs.
        let mut words = vec![u32::MAX; total_words];
        words[at..at + 3].copy_from_slice(&[3, 2, 1]);
        let args = args_vec(&handle, &words);
        let (launches, ran) = launch_encoded(device, &kernels::mark::DESCRIPTOR, &args, offset);
        assert_clean(only(&launches));
        assert_eq!(ran, 3, "offset {offset}: x = 3 marks three threads");
    }
    eprintln!("debug_indirect offset classes (offset, window start): {classes:?}");
    // The classes the ruling names exist on this device: a start of 0 with a non-aligned offset, and a start above 0.
    assert!(
        classes
            .iter()
            .any(|&(offset, start)| start == 0 && offset % alignment != 0)
    );
    assert!(
        classes
            .iter()
            .any(|&(offset, start)| start > 0 && offset % alignment != 0)
    );
}

/// The args kernel writes x = limit + 1 on the GPU in the same encoder, then the indirect launch follows: exactly one
/// R0006 with the three words and the limit, no thread runs, and the call makes no submission of GUST's.
#[test]
fn an_encoded_indirect_x_above_the_limit_reports_one_r0006_and_runs_no_thread() {
    require_debug();
    let handle = common::device_handle();
    let device: &HeadlessDevice = &handle;
    assert!(kernels::mark::DESCRIPTOR.debug.is_some());
    let limit = limit_of(device);
    let table = device.create_typed_buffer("table", &[limit + 1, 1, 1], GpuBufferAccess::ReadWrite);
    let args = args_vec(&handle, &[9, 9, 9]);
    let marks = marks_buffer(device);
    let write = [
        BufferBinding::read_only(&table),
        BufferBinding::read_write(args.as_buffer()).independent_length(),
    ];
    let mark = [BufferBinding::read_write(&marks).independent_length()];
    let mut encoder = new_encoder(device);
    let submissions = device.gust_submissions();
    let first = device
        .encode_batch(
            &mut encoder,
            &[BufferDispatch::new(
                &kernels::write_args::DESCRIPTOR,
                3,
                &write,
            )],
        )
        .unwrap();
    let second = device
        .encode_dispatch_indirect(
            &mut encoder,
            &BufferDispatch::new(&kernels::mark::DESCRIPTOR, 1, &mark),
            args.as_buffer(),
            0,
        )
        .unwrap();
    let index = device.wgpu_queue().submit([encoder.finish()]);
    let (first, second) = (first.submitted(&index), second.submitted(&index));
    first.wait().unwrap();
    second.wait().unwrap();
    drop((first, second));
    assert_eq!(
        device.gust_submissions(),
        submissions,
        "no submission of GUST's"
    );
    assert_eq!(args.to_vec().unwrap(), [limit + 1, 1, 1]);
    let launches = device.take_debug_launches();
    assert_one_fault(only(&launches), [limit + 1, 1, 1], limit);
    assert_eq!((launches[0].batch, launches[0].dispatch), (0, 0));
    assert_eq!(threads(device, &marks), 0, "wgpu zeroes the dispatch");
}

/// A count at the limit, and a count of zero, are not faults: the first runs in full, and neither is reported.
#[test]
fn an_encoded_indirect_count_at_the_limit_or_zero_is_clean_and_runs() {
    require_debug();
    let handle = common::device_handle();
    let device: &HeadlessDevice = &handle;
    let limit = limit_of(device);
    assert_eq!(limit, 65_535, "the test is written for the default limit");
    for (words, expected) in [([limit, 1, 1], u64::from(limit)), ([0, 0, 0], 0)] {
        let args = args_vec(&handle, &words);
        let (launches, ran) = launch_encoded(device, &kernels::mark::DESCRIPTOR, &args, 0);
        assert_clean(only(&launches));
        assert_eq!(ran, expected, "count {words:?}");
        assert_eq!(
            launches[0].report.to_string().split(": ").nth(1),
            Some("no fault recorded")
        );
    }
}

/// y and z above the limit are reported with their words, as x is.
#[test]
fn an_encoded_indirect_y_or_z_above_the_limit_reports_r0006() {
    require_debug();
    let handle = common::device_handle();
    let device: &HeadlessDevice = &handle;
    let limit = limit_of(device);
    for words in [
        [1, limit + 1, 1],
        [1, 1, limit + 1],
        [limit + 1, limit + 1, limit + 1],
    ] {
        let args = args_vec(&handle, &words);
        let (launches, ran) = launch_encoded(device, &kernels::mark::DESCRIPTOR, &args, 0);
        assert_one_fault(only(&launches), words, limit);
        assert_eq!(ran, 0, "count {words:?}");
    }
}

/// The args of a one-node graph, as `create_indirect_buffer` makes them.
fn graph_args(device: &HeadlessDevice, words: [u32; 3]) -> GpuBuffer<kernels::DispatchArgs> {
    device
        .create_indirect_buffer(
            "graph args",
            &[kernels::DispatchArgs {
                x: words[0],
                y: words[1],
                z: words[2],
            }],
        )
        .unwrap()
}

/// How the graph reaches the indirect node.
#[derive(Clone, Copy, Debug)]
enum Node {
    RunIndirect,
    DispatchIndirect,
}

/// One execution of a graph with one indirect node of `kernel` over `words`, untimed or timed. Returns the reports, the
/// threads that ran and the graph's report.
fn run_graph(
    device: &HeadlessDevice,
    node: Node,
    plain: bool,
    words: [u32; 3],
    timed: bool,
) -> (Vec<DebugLaunch>, u64, gust_wgpu::GraphReport) {
    let marks = marks_buffer(device);
    let args = graph_args(device, words);
    let mut graph = StagedGraph::new();
    let kernel = if plain {
        &kernels::mark_off::DESCRIPTOR
    } else {
        &kernels::mark::DESCRIPTOR
    };
    let bindings = [BufferBinding::read_write(&marks).independent_length()];
    let call_plain = kernels::mark_off::call(0, Independent(&marks));
    let call_debug = kernels::mark::call(0, Independent(&marks));
    match node {
        Node::RunIndirect if plain => {
            graph.run_indirect(&call_plain, &args);
        }
        Node::RunIndirect => {
            graph.run_indirect(&call_debug, &args);
        }
        Node::DispatchIndirect => {
            graph.dispatch_indirect(BufferDispatch::new(kernel, 1, &bindings), &args, &[]);
        }
    }
    let output = if timed {
        device.execute_graph_timed(&graph).unwrap()
    } else {
        device.execute_graph(&graph).unwrap()
    };
    assert_eq!(
        output.report.gpu_elapsed.is_some(),
        timed && device.supports_gpu_timestamps(),
        "the timestamps of the user's pass, with or without the check"
    );
    (
        device.take_debug_launches(),
        threads(device, &marks),
        output.report,
    )
}

/// The numbers of a graph report that the check must not move: the user's passes, not the check's.
#[track_caller]
fn assert_graph_numbers(report: &gust_wgpu::GraphReport) {
    assert_eq!(report.dispatches, 1, "{report:?}");
    assert_eq!(report.indirect_dispatches, 1, "{report:?}");
    assert_eq!(report.workgroups, 0, "{report:?}");
}

fn graph_above_the_limit(node: Node) {
    require_debug();
    let device = common::device_logged("debug_indirect graph");
    let limit = limit_of(&device);
    let mut batch = 0_u64;
    for words in [[limit + 1, 1, 1], [1, limit + 1, 1], [1, 1, limit + 1]] {
        for timed in [false, true] {
            let (launches, ran, report) = run_graph(&device, node, false, words, timed);
            let launch = only(&launches);
            assert_eq!((launch.batch, launch.dispatch), (batch, 0), "{node:?}");
            assert_one_fault(launch, words, limit);
            assert_eq!(ran, 0, "{node:?} {words:?}");
            assert_graph_numbers(&report);
            batch += 1;
        }
    }
}

#[test]
fn a_run_indirect_node_above_the_limit_reports_r0006() {
    graph_above_the_limit(Node::RunIndirect);
}

#[test]
fn a_dispatch_indirect_node_above_the_limit_reports_r0006() {
    graph_above_the_limit(Node::DispatchIndirect);
}

/// A count at the limit or zero is clean through both nodes, and the graph's own numbers are the same whether the kernel
/// has a descriptor (and a check) or none: `dispatches`, `indirect_dispatches`, `workgroups` and the timed graph's
/// timestamps are those of the user's passes only.
#[test]
fn a_graph_count_at_the_limit_or_zero_is_clean_through_both_nodes() {
    require_debug();
    let device = common::device_logged("debug_indirect graph clean");
    let limit = limit_of(&device);
    assert!(kernels::mark::DESCRIPTOR.debug.is_some());
    assert!(kernels::mark_off::DESCRIPTOR.debug.is_none());
    for node in [Node::RunIndirect, Node::DispatchIndirect] {
        for (words, expected) in [([limit, 1, 1], u64::from(limit)), ([0, 0, 0], 0)] {
            for timed in [false, true] {
                let before = gust_wgpu::batch_passes_recorded();
                let (launches, ran, report) = run_graph(&device, node, false, words, timed);
                assert_eq!(
                    gust_wgpu::batch_passes_recorded() - before,
                    1,
                    "{node:?} {words:?}: the debug node adds the one check pass"
                );
                assert_clean(only(&launches));
                assert_eq!(ran, expected, "{node:?} {words:?}");
                assert_graph_numbers(&report);
                // The same graph over a kernel with no descriptor: no report, no check pass, the same numbers.
                // (`workgroups` is always 0 for an indirect node, so its comparison proves nothing by itself.)
                let before = gust_wgpu::batch_passes_recorded();
                let (plain, plain_ran, plain_report) = run_graph(&device, node, true, words, timed);
                assert_eq!(
                    gust_wgpu::batch_passes_recorded(),
                    before,
                    "{node:?} {words:?}: a node with no descriptor adds no pass"
                );
                assert!(plain.is_empty(), "{plain:?}");
                assert_eq!(plain_ran, expected);
                assert_eq!(
                    (
                        plain_report.dispatches,
                        plain_report.indirect_dispatches,
                        plain_report.workgroups,
                        plain_report.upload_bytes,
                        plain_report.readback_bytes,
                        plain_report.resident_bytes,
                        plain_report.derived_edges,
                        plain_report.declared_edges,
                    ),
                    (
                        report.dispatches,
                        report.indirect_dispatches,
                        report.workgroups,
                        report.upload_bytes,
                        report.readback_bytes,
                        report.resident_bytes,
                        report.derived_edges,
                        report.declared_edges,
                    ),
                    "{node:?} {words:?} timed {timed}"
                );
            }
        }
    }
}

/// A device the caller opened (on an instance without `VALIDATION_INDIRECT_CALL` when `flags_without_validation`, asking
/// for `groups` workgroups per dimension when given) and GUST adopted.
fn adopted(flags_without_validation: bool, groups: Option<u32>) -> Arc<HeadlessDevice> {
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
    eprintln!(
        "debug_indirect adopted adapter: {}",
        adapter.get_info().name
    );
    Arc::new(HeadlessDevice::adopt(&adapter, device, queue, options.capabilities).expect("adopts"))
}

/// An adopted device whose caller asked for four groups per dimension: its limit is four (not 65535), x = 5 is reported
/// with limit 4, and wgpu zeroes the dispatch.
#[test]
fn an_adopted_device_asked_for_four_groups_names_limit_four() {
    require_debug();
    let handle = adopted(false, Some(4));
    let device: &HeadlessDevice = &handle;
    assert_eq!((limit_of(device), real_limit(device)), (4, 4));
    let args = args_vec(&handle, &[5, 1, 1]);
    let (launches, ran) = launch_encoded(device, &kernels::mark::DESCRIPTOR, &args, 0);
    assert_one_fault(only(&launches), [5, 1, 1], 4);
    assert_eq!(ran, 0, "the default instance flags zero the dispatch");
    // The limit itself is not a fault.
    let args = args_vec(&handle, &[4, 1, 1]);
    let (launches, ran) = launch_encoded(device, &kernels::mark::DESCRIPTOR, &args, 0);
    assert_clean(only(&launches));
    assert_eq!(ran, 4);
}

/// Without `VALIDATION_INDIRECT_CALL` wgpu's behaviour for the launch is undefined: the thread count is printed, never
/// asserted. The check runs before the launch, in its own pass, so the report is still there.
#[test]
fn an_adopted_device_without_the_validation_flag_still_reports_r0006() {
    require_debug();
    let handle = adopted(true, None);
    let device: &HeadlessDevice = &handle;
    let limit = limit_of(device);
    let args = args_vec(&handle, &[limit + 1, 1, 1]);
    let (launches, ran) = launch_encoded(device, &kernels::mark::DESCRIPTOR, &args, 0);
    println!(
        "INDIRECT adopted without VALIDATION_INDIRECT_CALL, x = {}: {ran} threads ran",
        limit + 1
    );
    assert_one_fault(only(&launches), [limit + 1, 1, 1], limit);
}

/// A kernel with no debug descriptor records exactly the passes it did before: no check pass, no submission of GUST's,
/// no report. Next to it the debug kernel gives one pass more (the check; an indirect user pass is not counted by
/// `batch_passes_recorded`, so the delta of 1 is the check alone).
#[test]
fn a_kernel_with_no_debug_descriptor_records_the_same_passes() {
    require_debug();
    let handle = common::device_handle();
    let device: &HeadlessDevice = &handle;
    let limit = limit_of(device);
    // Not a debug kernel, so the test cannot pass for the wrong reason.
    assert!(kernels::mark_off::DESCRIPTOR.debug.is_none());
    assert!(kernels::mark::DESCRIPTOR.debug.is_some());
    for words in [[3, 1, 1], [limit + 1, 1, 1]] {
        let args = args_vec(&handle, &words);
        let (passes, submissions) = (
            gust_wgpu::batch_passes_recorded(),
            device.gust_submissions(),
        );
        let (launches, _) = launch_encoded(device, &kernels::mark_off::DESCRIPTOR, &args, 0);
        assert!(
            launches.is_empty(),
            "no descriptor, no report: {launches:?}"
        );
        assert_eq!(
            gust_wgpu::batch_passes_recorded(),
            passes,
            "{words:?}: a kernel with no descriptor records no pass of the check's"
        );
        // The helper's own read of the marks is GUST's submission; the launch adds none, so both launches show the same.
        let plain_submissions = device.gust_submissions() - submissions;

        let (passes, submissions) = (
            gust_wgpu::batch_passes_recorded(),
            device.gust_submissions(),
        );
        let (launches, _) = launch_encoded(device, &kernels::mark::DESCRIPTOR, &args, 0);
        assert_eq!(launches.len(), 1);
        assert_eq!(
            gust_wgpu::batch_passes_recorded(),
            passes + 1,
            "{words:?}: the debug kernel adds the check pass"
        );
        assert_eq!(
            device.gust_submissions() - submissions,
            plain_submissions,
            "{words:?}: the check makes no submission"
        );
    }
}

/// `debug = "off"` means no automatic checks, not no report: a kernel that keeps a `gpu_assert!` has a descriptor and a
/// report buffer, so the check runs for it.
#[test]
fn a_debug_off_kernel_with_a_gpu_assert_is_checked_and_reports_r0006() {
    require_debug();
    let handle = common::device_handle();
    let device: &HeadlessDevice = &handle;
    let limit = limit_of(device);
    assert!(kernels::mark_off_asserted::DESCRIPTOR.debug.is_some());
    let args = args_vec(&handle, &[limit + 1, 1, 1]);
    let passes = gust_wgpu::batch_passes_recorded();
    let (launches, ran) = launch_encoded(device, &kernels::mark_off_asserted::DESCRIPTOR, &args, 0);
    assert_one_fault(only(&launches), [limit + 1, 1, 1], limit);
    assert_eq!(ran, 0);
    assert_eq!(gust_wgpu::batch_passes_recorded(), passes + 1);
}

/// A device lowered with `with_limits(100)` reports against 100, not against wgpu's real 65535. x = 101 is below the real
/// limit, so the kernel runs in full (101 threads), and its own failed assert (thread 100) lands in the same report.
#[test]
fn a_lowered_limit_reports_against_the_emulated_limit_and_shares_one_report_with_a_kernel_fault() {
    require_debug();
    let device = common::device_logged("debug_indirect lowered");
    let mut limits = device.limits().clone();
    limits.max_compute_workgroups_per_dimension = 100;
    let handle = Arc::new(device.with_limits(limits).expect("lowering is allowed"));
    let device: &HeadlessDevice = &handle;
    assert_eq!(limit_of(device), 100);
    assert_eq!(real_limit(device), 65_535);
    let args = args_vec(&handle, &[101, 1, 1]);
    let (launches, ran) =
        launch_encoded(device, &kernels::mark_below_hundred::DESCRIPTOR, &args, 0);
    let launch = only(&launches);
    assert_eq!(
        ran, 101,
        "the launch is not changed: 101 is below the real limit"
    );
    let report = &launch.report;
    assert_eq!(
        report.launch_faults,
        [LaunchFault::IndirectCount {
            words: [101, 1, 1],
            limit: 100
        }],
        "{launch}"
    );
    assert_eq!(report.faults.len(), 1, "{launch}");
    assert_eq!(report.faults[0].element, [100, 0, 0], "{launch}");
    assert!(report.faults[0].to_string().contains("GUST-R0003"));
    assert_eq!(report.attempts, 2, "{launch}");
    let text = report.to_string();
    assert!(text.contains("2 fault(s)"), "{text}");
    assert!(
        text.contains("GUST-R0006") && text.contains("GUST-R0003"),
        "{text}"
    );
    // The count at the emulated limit is fine.
    let args = args_vec(&handle, &[100, 1, 1]);
    let (launches, ran) = launch_encoded(device, &kernels::mark::DESCRIPTOR, &args, 0);
    assert_clean(only(&launches));
    assert_eq!(ran, 100);
}

/// The debug form of an indirect texture launch (m15.dbgforms, D403): a texture kernel with a debug descriptor goes
/// through `encode_dispatch_indirect` with its texture, and its report names the two failing texels and, as for a
/// buffer kernel, a count above the limit as `GUST-R0006` with no thread run.
#[test]
fn an_indirect_launch_of_a_debug_texture_kernel_reports_its_assert_and_an_oversized_count() {
    require_debug();
    let handle = common::device_handle();
    let device: &HeadlessDevice = &handle;
    assert!(kernels::texel_below_hundred::DESCRIPTOR.debug.is_some());
    let (width, height) = (8u32, 4u32);
    // Texel (3, 1) is 500 and texel (6, 3) is 900: the two that break the bound.
    let texels: Vec<f32> = (0..width * height)
        .map(|i| match i {
            11 => 500.0,
            30 => 900.0,
            other => other as f32,
        })
        .collect();
    // An owned (pooled) texture and a sampler, so that the debug launch leases the texture and binds the sampler.
    let options = TextureOptions::new().with_uses(TextureUse::SAMPLED);
    let texture: OwnedTexture2d<R32Float> =
        OwnedTexture2d::zeroed_on(&handle, width, height, options).unwrap();
    device.write_texture(texture.as_texture(), &texels).unwrap();
    let sampler = device
        .create_sampler(SamplerOptions::new(Filter::Nearest, Address::ClampToEdge))
        .unwrap();
    let samplers = [GpuSamplerBinding::new(&sampler)];
    let out = device.create_typed_buffer(
        "texel out",
        &vec![0.0f32; texels.len()],
        GpuBufferAccess::ReadWrite,
    );
    let limit = limit_of(device);
    for (words, runs) in [([width, height, 1], true), ([limit + 1, 1, 1], false)] {
        device
            .write_typed_buffer(&out, &vec![0.0f32; texels.len()])
            .unwrap();
        let args = args_vec(&handle, &words);
        let bindings = [
            texture
                .as_texture()
                .bind(Access::ReadOnly, LengthRule::Independent),
            BufferBinding::read_write(&out).independent_length(),
        ];
        let mut encoder = new_encoder(device);
        let job = device
            .encode_dispatch_indirect(
                &mut encoder,
                &BufferDispatch::new(&kernels::texel_below_hundred::DESCRIPTOR, 1, &bindings)
                    .with_samplers(&samplers),
                args.as_buffer(),
                0,
            )
            .unwrap();
        let index = device.wgpu_queue().submit([encoder.finish()]);
        let job = job.submitted(&index);
        job.wait().unwrap();
        drop(job);
        let launches = device.take_debug_launches();
        let launch = only(&launches);
        let written = device.read_typed_buffer(&out).unwrap();
        if runs {
            // The check records and the launch runs unchanged: every texel was copied, the failing ones too.
            assert_eq!(written, texels, "{launch}");
            let report = &launch.report;
            assert!(report.launch_faults.is_empty(), "{launch}");
            assert_eq!(report.attempts, 2, "{launch}");
            let mut found: Vec<_> = report
                .faults
                .iter()
                .map(|fault| (fault.kind, fault.element))
                .collect();
            found.sort_by_key(|fault| fault.1);
            let kind = gust::debug::FaultKind::Assert;
            assert_eq!(
                found,
                vec![(kind, [3, 1, 0]), (kind, [6, 3, 0])],
                "{launch}"
            );
            assert!(
                report.faults[0]
                    .site
                    .text
                    .replace(' ', "")
                    .contains("v<100.0f32"),
                "{launch}"
            );
        } else {
            assert_one_fault(launch, words, limit);
            assert!(written.iter().all(|&word| word == 0.0), "no thread ran");
        }
    }
}
