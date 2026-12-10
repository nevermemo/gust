//! Staged graphs with `GUST_DEBUG=1` kernels (slice m15.dbg2c, D240): `run`, `run_indirect` and `dispatch_indirect`
//! nodes take a debug kernel, `execute_graph` and `execute_graph_timed` bind its hidden buffer (a lease per debug node
//! and execution, a bind group of its own), and the reports are read after the wait the graph already makes.
//!
//! The file builds with and without `GUST_DEBUG=1`. Without it the kernels carry no debug facts and no report is made,
//! and the tests check exactly that (the same graphs, the same values); the evidence of the debug build is the run with
//! `GUST_DEBUG=1` in the environment of `cargo test`, as for `debug_assert`. The manifest declares the file
//! `test = false`; `Step::DebugGpu` runs it with the switch, and a step of its own runs it without.
//!
//! A report's `dispatch` is the position of its node among the dispatch nodes of the graph (counting the ones with no
//! debug kernel), its `node` is the `index()` of the `NodeId` the graph returned for the node (m15.graphpos), and one execution of a
//! graph is one batch.

mod common;

use gust::Independent;
use gust_wgpu::{
    BufferBinding, BufferDispatch, DebugLaunch, Error, GpuBuffer, GpuBufferAccess, HeadlessDevice,
    StagedGraph,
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

    /// The same copy, asserting each input is below 700.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn below_seven_hundred(
        id: SV_DispatchThreadID,
        input: StructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        gpu_assert!(input[i] < 700u32);
        out[i] = input[i] + 1u32;
    }

    /// The same copy with no checks at all: no hidden buffer, even with the switch on.
    #[kernel(workgroup_size(1, 1, 1), debug = "off")]
    pub fn add_one(
        id: SV_DispatchThreadID,
        input: StructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        out[i] = input[i] + 1u32;
    }

    /// The same copy with a log line of its own: the input and the element, for every element.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn log_add_one(
        id: SV_DispatchThreadID,
        input: StructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        gpu_log!("in {u} at {u}", input[i], i);
        out[i] = input[i] + 1u32;
    }
}

/// Whether this test binary was built with `GUST_DEBUG=1`.
fn debug_build() -> bool {
    option_env!("GUST_DEBUG") == Some("1")
}

const COUNT: u32 = 16;
/// The elements of `input_values()` that break the bound of `below_hundred`.
const FAILING_FIRST: [u32; 2] = [5, 11];
/// The only element that breaks the bound of `below_seven_hundred` after the first node added one.
const FAILING_SECOND: [u32; 1] = [11];

fn input_values() -> Vec<u32> {
    (0..COUNT)
        .map(|i| match i {
            5 => 500,
            11 => 900,
            other => other,
        })
        .collect()
}

/// What the three nodes of the mixed graph make of `input_values()`: one added by each.
fn expected_values() -> Vec<u32> {
    input_values().iter().map(|value| value + 3).collect()
}

fn words(device: &HeadlessDevice, label: &str, values: &[u32]) -> GpuBuffer<u32> {
    device.create_typed_buffer(label, values, GpuBufferAccess::ReadWrite)
}

fn zeros(device: &HeadlessDevice, label: &str) -> GpuBuffer<u32> {
    words(device, label, &vec![0u32; COUNT as usize])
}

fn args(device: &HeadlessDevice) -> GpuBuffer<kernels::DispatchArgs> {
    device
        .create_indirect_buffer(
            "graph args",
            &[kernels::DispatchArgs {
                x: COUNT,
                y: 1,
                z: 1,
            }],
        )
        .unwrap()
}

/// The line and column (counted from 1) of the first `needle` in this file, so that the expected site is read from the
/// source and not from the macro.
fn position_of(needle: &str) -> (u32, u32) {
    // A checkout with `core.autocrlf` has CRLF line ends; the needles use LF.
    let source = include_str!("debug_graph.rs").replace("\r\n", "\n");
    let at = source.find(needle).expect("the needle is in this file");
    let line = source[..at].matches('\n').count() as u32 + 1;
    let column = (at - source[..at].rfind('\n').map_or(0, |newline| newline + 1)) as u32 + 1;
    (line, column)
}

/// Checks that `launch` is the report of `kernel` at `dispatch` of `batch`, that it failed at exactly `elements`, and
/// that every failure names the assert whose text starts at `needle` in this file.
fn check_launch(
    launch: &DebugLaunch,
    (batch, dispatch): (u64, usize),
    kernel: &str,
    elements: &[u32],
    needle: &str,
) {
    assert_eq!(
        (launch.batch, launch.dispatch),
        (batch, dispatch),
        "{launch}"
    );
    assert!(launch.report.kernel.ends_with(kernel), "{launch}");
    assert_eq!(launch.report.attempts, elements.len() as u32, "{launch}");
    let mut found: Vec<u32> = launch
        .report
        .faults
        .iter()
        .map(|fault| fault.element[0])
        .collect();
    found.sort_unstable();
    assert_eq!(found, elements, "{launch}");
    let (line, column) = position_of(needle);
    for fault in &launch.report.faults {
        assert_eq!((fault.site.line, fault.site.column), (line, column));
        assert_eq!(fault.site.file, "crates/gust-wgpu/tests/debug_graph.rs");
        assert!(fault.to_string().contains("GUST-R0003"));
    }
}

/// Runs `graph` on `device`, untimed or timed, and checks the timing part of its report.
fn execute(
    device: &HeadlessDevice,
    graph: &StagedGraph<'_>,
    timed: bool,
) -> gust_wgpu::GraphOutput {
    if timed {
        let output = device.execute_graph_timed(graph).unwrap();
        assert_eq!(
            output.report.gpu_elapsed.is_some(),
            device.supports_gpu_timestamps(),
            "a timed graph gives a GPU time where the adapter has timestamps"
        );
        output
    } else {
        let output = device.execute_graph(graph).unwrap();
        assert_eq!(output.report.gpu_elapsed, None);
        output
    }
}

/// A debug `run` node, a debug `run_indirect` node and a plain node over one chain of buffers, executed four times
/// (untimed, timed, untimed, timed). Each planted fault is reported with its node's dispatch index and the batch of its
/// execution, the values are right every time (so no bind group went stale), and the pool gets every lease back.
#[test]
fn a_graph_with_debug_run_and_run_indirect_nodes_reports_each_node_untimed_and_timed() {
    let device = common::device();
    eprintln!("debug_graph adapter: {}", device.adapter_info().name);
    let values = input_values();
    let input = words(&device, "graph input", &[0u32; COUNT as usize]);
    let (first, second, third) = (
        zeros(&device, "graph first"),
        zeros(&device, "graph second"),
        zeros(&device, "graph third"),
    );
    let arguments = args(&device);
    let call_first = kernels::below_hundred::call(COUNT, &input, &first);
    let call_second =
        kernels::below_seven_hundred::call(0, Independent(&first), Independent(&second));
    let call_third = kernels::add_one::call(COUNT, &second, &third);
    let mut graph = StagedGraph::new();
    graph.write(&input, &values);
    graph.run(&call_first);
    graph.run_indirect(&call_second, &arguments);
    graph.run(&call_third);
    let read = graph.read(&third);

    // Between two executions a read-back batch holds a debug lease (the same size class), unread, so the pool cannot
    // hand the next execution the buffer the last one used. A bind group kept from the last execution would then bind
    // a buffer that holds no lease of this one, and the planted faults would not be reported (the stale-group check).
    // The held batch takes a batch number of its own, so execution `n` is batch `2n`.
    let held_input = words(&device, "held input", &values);
    let held_out = zeros(&device, "held out");
    let held_bindings = [
        BufferBinding::read_only(&held_input),
        BufferBinding::read_write(&held_out),
    ];
    let held_batch = [BufferDispatch::new(
        &kernels::below_hundred::DESCRIPTOR,
        COUNT,
        &held_bindings,
    )];

    let before = device.buffer_pool_stats();
    let mut held = None;
    for (execution, timed) in [false, true, false, true].into_iter().enumerate() {
        if execution > 0 {
            held = Some(
                device
                    .submit_batch_read(&held_batch, &[], &held_out)
                    .unwrap(),
            );
        }
        let output = execute(&device, &graph, timed);
        drop(held.take());
        assert_eq!(
            output.readback::<u32>(read).unwrap(),
            expected_values(),
            "execution {execution}: the kernels run on after a fault"
        );
        assert_eq!(output.report.dispatches, 3);
        assert_eq!(output.report.indirect_dispatches, 1);
        let launches = device.take_debug_launches();
        if !debug_build() {
            assert!(
                launches.is_empty(),
                "no debug build, no report: {launches:?}"
            );
            continue;
        }
        assert_eq!(launches.len(), 2, "execution {execution}: {launches:?}");
        for launch in &launches {
            eprintln!("debug_graph execution {execution}: {launch}");
        }
        let batch = 2 * execution as u64;
        check_launch(
            &launches[0],
            (batch, 0),
            "below_hundred",
            &FAILING_FIRST,
            "gpu_assert!(input[i] < 100u32);",
        );
        check_launch(
            &launches[1],
            (batch, 1),
            "below_seven_hundred",
            &FAILING_SECOND,
            "gpu_assert!(input[i] < 700u32);",
        );
    }
    let after = device.buffer_pool_stats();
    assert_eq!(after.outstanding, before.outstanding, "{after:?}");
    assert_eq!(after.retired, before.retired, "{after:?}");
    if debug_build() {
        assert!(device.take_debug_launches().is_empty());
    }
}

/// A graph with no debug node, under the switch, behaves as on main: the same values, no report, no pool change, and no
/// batch number taken (the next debug graph is batch 0).
#[test]
fn a_graph_with_no_debug_node_under_the_switch_reports_nothing_and_takes_no_batch() {
    let device = common::device();
    let values = input_values();
    let input = words(&device, "plain input", &[0u32; COUNT as usize]);
    let (middle, out) = (zeros(&device, "plain middle"), zeros(&device, "plain out"));
    let first = kernels::add_one::call(COUNT, &input, &middle);
    let second = kernels::add_one::call(COUNT, &middle, &out);
    let mut graph = StagedGraph::new();
    graph.write(&input, &values);
    graph.run(&first);
    graph.run(&second);
    let read = graph.read(&out);

    let before = device.buffer_pool_stats();
    for timed in [false, true, false] {
        let output = execute(&device, &graph, timed);
        let expected: Vec<u32> = values.iter().map(|value| value + 2).collect();
        assert_eq!(output.readback::<u32>(read).unwrap(), expected);
        assert!(device.take_debug_launches().is_empty());
    }
    let after = device.buffer_pool_stats();
    assert_eq!(after.outstanding, before.outstanding, "{after:?}");
    assert_eq!(after.retired, before.retired, "{after:?}");
    assert_eq!(device.debug_reports_dropped(), 0);

    // The device took no batch number: a debug graph after them is batch 0.
    let (checked_out, checked_in) = (zeros(&device, "checked out"), zeros(&device, "checked in"));
    let call = kernels::below_hundred::call(COUNT, &checked_in, &checked_out);
    let mut debug_graph = StagedGraph::new();
    debug_graph.write(&checked_in, &values);
    debug_graph.run(&call);
    device.execute_graph(&debug_graph).unwrap();
    let launches = device.take_debug_launches();
    if debug_build() {
        assert_eq!(launches.len(), 1, "{launches:?}");
        assert_eq!((launches[0].batch, launches[0].dispatch), (0, 0));
    } else {
        assert!(launches.is_empty());
    }
}

/// m15.dbgbind: a debug graph node one binding short is `BindingCount` over the caller's parameters (the hidden buffer
/// not counted), untimed and timed. The gate runs this file under `GUST_DEBUG=1` only.
#[test]
fn a_debug_graph_node_one_binding_short_is_a_binding_count_error() {
    let device = common::device();
    let input = words(&device, "short input", &input_values());
    let short = [BufferBinding::read_only(&input)];
    let mut graph = StagedGraph::new();
    graph.dispatch(
        BufferDispatch::new_extent(
            &kernels::below_hundred::DESCRIPTOR,
            gust::Extent::linear(COUNT),
            &short,
        ),
        &[],
    );
    for timed in [false, true] {
        let error = if timed {
            device.execute_graph_timed(&graph).err()
        } else {
            device.execute_graph(&graph).err()
        };
        assert!(
            matches!(
                error,
                Some(Error::BindingCount {
                    expected: 2,
                    actual: 1
                })
            ),
            "{error:?}"
        );
    }
    assert!(device.take_debug_launches().is_empty());
}

/// A debug graph that validation refuses gives its leases back and takes no batch number: the pool's outstanding and
/// retired counts are as before, nothing is reported, and the next good debug graph is batch 0.
#[test]
fn a_debug_graph_refused_by_validation_returns_its_leases_and_takes_no_batch() {
    let device = common::device();
    let values = input_values();
    let input = words(&device, "refused input", &values);
    let (first, second) = (
        zeros(&device, "refused first"),
        zeros(&device, "refused second"),
    );
    let call_first = kernels::below_hundred::call(COUNT, &input, &first);
    let call_second = kernels::below_hundred::call(COUNT, &first, &second);
    // The second node reads what the first writes, with no edge between them: a missing dependency.
    let mut refused = StagedGraph::new();
    refused.dispatch((&call_first).into(), &[]);
    refused.dispatch((&call_second).into(), &[]);

    let before = device.buffer_pool_stats();
    for timed in [false, true] {
        let error = if timed {
            device.execute_graph_timed(&refused).err()
        } else {
            device.execute_graph(&refused).err()
        };
        assert!(
            matches!(
                error,
                Some(Error::GraphMissingDependency {
                    node: 1,
                    producer: 0
                })
            ),
            "{error:?}"
        );
    }
    let after = device.buffer_pool_stats();
    assert_eq!(after.outstanding, before.outstanding, "{after:?}");
    assert_eq!(after.retired, before.retired, "{after:?}");
    assert!(device.take_debug_launches().is_empty());
    assert_eq!(device.debug_reports_dropped(), 0);

    // The refusals took no batch number: a good debug graph is batch 0.
    let (good_in, good_out) = (zeros(&device, "good in"), zeros(&device, "good out"));
    let call = kernels::below_hundred::call(COUNT, &good_in, &good_out);
    let mut good = StagedGraph::new();
    good.write(&good_in, &values);
    good.run(&call);
    device.execute_graph(&good).unwrap();
    let launches = device.take_debug_launches();
    if debug_build() {
        assert_eq!(launches.len(), 1, "{launches:?}");
        assert_eq!((launches[0].batch, launches[0].dispatch), (0, 0));
    } else {
        assert!(launches.is_empty());
    }
}

/// An explicit `dispatch_indirect` node with a debug kernel reports its planted fault, once per execution, with the
/// values right.
#[test]
fn a_dispatch_indirect_node_with_a_debug_kernel_reports_its_planted_fault() {
    let device = common::device();
    let values = input_values();
    let input = words(&device, "indirect input", &[0u32; COUNT as usize]);
    let out = zeros(&device, "indirect out");
    let arguments = args(&device);
    let call = kernels::below_hundred::call(0, Independent(&input), Independent(&out));
    let mut graph = StagedGraph::new();
    let upload = graph.upload(&input, &values, &[]);
    let node = graph.dispatch_indirect((&call).into(), &arguments, &[upload]);
    let read = graph.readback(&out, &[node]);

    let expected: Vec<u32> = values.iter().map(|value| value + 1).collect();
    for (execution, timed) in [false, true, false].into_iter().enumerate() {
        let output = execute(&device, &graph, timed);
        assert_eq!(output.readback::<u32>(read).unwrap(), expected);
        assert_eq!(output.report.indirect_dispatches, 1);
        let launches = device.take_debug_launches();
        if !debug_build() {
            assert!(launches.is_empty(), "{launches:?}");
            continue;
        }
        assert_eq!(launches.len(), 1, "execution {execution}: {launches:?}");
        eprintln!("debug_graph indirect node: {}", launches[0]);
        assert_eq!(launches[0].node, Some(node.index()), "{}", launches[0]);
        check_launch(
            &launches[0],
            (execution as u64, 0),
            "below_hundred",
            &FAILING_FIRST,
            "gpu_assert!(input[i] < 100u32);",
        );
    }
}

/// The same graphs give the same values with the switch unset as on main, and under the switch too: the kernels carry no
/// debug facts and no report is made without it. `Step::DebugGpu` runs this test only with the switch on; the run without
/// it is the lane's own step (`d2c_graph_switch_unset`), and the plain Gpu suite's graph tests cover the unset behaviour.
#[test]
fn the_same_graphs_give_the_same_values_with_or_without_the_switch() {
    let device = common::device();
    let values = input_values();
    if !debug_build() {
        assert!(kernels::below_hundred::DESCRIPTOR.debug.is_none());
        assert!(kernels::below_seven_hundred::DESCRIPTOR.debug.is_none());
    }
    let input = words(&device, "off input", &[0u32; COUNT as usize]);
    let (first, second, third) = (
        zeros(&device, "off first"),
        zeros(&device, "off second"),
        zeros(&device, "off third"),
    );
    let arguments = args(&device);
    let call_first = kernels::below_hundred::call(COUNT, &input, &first);
    let call_second =
        kernels::below_seven_hundred::call(0, Independent(&first), Independent(&second));
    let call_third = kernels::add_one::call(COUNT, &second, &third);
    let mut graph = StagedGraph::new();
    graph.write(&input, &values);
    graph.run(&call_first);
    graph.run_indirect(&call_second, &arguments);
    graph.run(&call_third);
    let read = graph.read(&third);
    for timed in [false, true] {
        let output = execute(&device, &graph, timed);
        assert_eq!(output.readback::<u32>(read).unwrap(), expected_values());
        let launches = device.take_debug_launches();
        if !debug_build() {
            assert!(launches.is_empty(), "{launches:?}");
        }
    }

    let out = zeros(&device, "off out");
    let call = kernels::below_hundred::call(0, Independent(&input), Independent(&out));
    let mut explicit = StagedGraph::new();
    let upload = explicit.upload(&input, &values, &[]);
    let node = explicit.dispatch_indirect((&call).into(), &arguments, &[upload]);
    let read = explicit.readback(&out, &[node]);
    let output = device.execute_graph(&explicit).unwrap();
    let expected: Vec<u32> = values.iter().map(|value| value + 1).collect();
    assert_eq!(output.readback::<u32>(read).unwrap(), expected);
    let launches = device.take_debug_launches();
    if !debug_build() {
        assert!(launches.is_empty(), "{launches:?}");
    }
}

/// A debug node added with the explicit `upload`, `dispatch` and `readback` calls (m15.dbgforms, D403), not the typed
/// `run`: the planted faults are reported with the node's position and the execution's batch, untimed and timed, and
/// the kernel runs on after them.
#[test]
fn a_debug_node_added_through_graph_dispatch_reports_its_planted_fault_untimed_and_timed() {
    if !debug_build() {
        return;
    }
    let device = common::device();
    let values = input_values();
    let input = zeros(&device, "explicit input");
    let out = zeros(&device, "explicit out");
    let bindings = [
        BufferBinding::read_only(&input),
        BufferBinding::read_write(&out),
    ];
    let mut graph = StagedGraph::new();
    let upload = graph.upload(&input, &values, &[]);
    let node = graph.dispatch(
        BufferDispatch::new(&kernels::below_hundred::DESCRIPTOR, COUNT, &bindings),
        &[upload],
    );
    let read = graph.readback(&out, &[node]);
    let before = device.buffer_pool_stats();
    for (execution, timed) in [false, true].into_iter().enumerate() {
        let output = execute(&device, &graph, timed);
        assert_eq!(output.report.dispatches, 1);
        assert_eq!(
            output.readback::<u32>(read).unwrap(),
            values.iter().map(|value| value + 1).collect::<Vec<u32>>(),
            "execution {execution}: the kernel runs on after a fault"
        );
        let launches = device.take_debug_launches();
        assert_eq!(launches.len(), 1, "execution {execution}: {launches:?}");
        assert_eq!(launches[0].node, Some(node.index()), "{}", launches[0]);
        check_launch(
            &launches[0],
            (execution as u64, 0),
            "below_hundred",
            &FAILING_FIRST,
            "gpu_assert!(input[i] < 100u32);",
        );
    }
    let after = device.buffer_pool_stats();
    assert_eq!(after.outstanding, before.outstanding, "{after:?}");
    assert_eq!(after.retired, before.retired, "{after:?}");
}

/// A `gpu_log!` in a graph node (m15.dbgforms, D403): the node's report holds one line per element, in element order,
/// with the text, the element and the log's own line, untimed and timed; a plain node after it reports nothing.
#[test]
fn a_gpu_log_in_a_graph_node_is_reported_with_its_text_element_and_site() {
    if !debug_build() {
        return;
    }
    let device = common::device();
    let values = input_values();
    let input = zeros(&device, "log input");
    let (middle, last) = (zeros(&device, "log middle"), zeros(&device, "log last"));
    let logged = kernels::log_add_one::call(COUNT, &input, &middle);
    let plain = kernels::add_one::call(COUNT, &middle, &last);
    let mut graph = StagedGraph::new();
    graph.write(&input, &values);
    graph.run(&logged);
    graph.run(&plain);
    let read = graph.read(&last);
    let (line, _) = position_of("gpu_log!(\"in {u} at {u}\", input[i], i);");
    for (execution, timed) in [false, true].into_iter().enumerate() {
        let output = execute(&device, &graph, timed);
        assert_eq!(output.report.dispatches, 2);
        assert_eq!(
            output.readback::<u32>(read).unwrap(),
            values.iter().map(|value| value + 2).collect::<Vec<u32>>(),
            "execution {execution}"
        );
        let launches = device.take_debug_launches();
        assert_eq!(launches.len(), 1, "execution {execution}: {launches:?}");
        let launch = &launches[0];
        eprintln!("debug_graph log execution {execution}: {launch}");
        assert_eq!(
            (launch.batch, launch.dispatch),
            (execution as u64, 0),
            "{launch}"
        );
        assert!(launch.report.kernel.ends_with("log_add_one"), "{launch}");
        assert!(launch.report.is_clean(), "{launch}");
        assert_eq!(launch.report.log_attempts, COUNT, "{launch}");
        assert_eq!(launch.report.logs.len(), COUNT as usize, "{launch}");
        for (element, entry) in launch.report.logs.iter().enumerate() {
            assert_eq!(entry.element, [element as u32, 0, 0], "{launch}");
            assert_eq!(
                entry.text(),
                format!("in {} at {element}", values[element]),
                "{launch}"
            );
            assert_eq!(entry.site.line, line, "{launch}");
            assert_eq!(entry.site.file, "crates/gust-wgpu/tests/debug_graph.rs");
        }
    }
}

/// A graph report names its node (m15.graphpos): two debug nodes with a transfer node before them and a plain node
/// between them, so the node index (1 and 3) differs from the position among the dispatch nodes (0 and 2). The field is
/// the `index()` of the `NodeId` the graph returned, the line reads `batch B, node N, dispatch D: ...`, untimed and timed.
#[test]
fn a_graph_report_names_its_node_as_well_as_its_dispatch_position() {
    if !debug_build() {
        return;
    }
    let device = common::device();
    let values = input_values();
    let input = zeros(&device, "position input");
    let (first, second, third) = (
        zeros(&device, "position first"),
        zeros(&device, "position second"),
        zeros(&device, "position third"),
    );
    let call_first = kernels::below_hundred::call(COUNT, &input, &first);
    let call_plain = kernels::add_one::call(COUNT, &first, &second);
    let call_last = kernels::below_seven_hundred::call(COUNT, &second, &third);
    let mut graph = StagedGraph::new();
    graph.write(&input, &values);
    let first_node = graph.run(&call_first);
    graph.run(&call_plain);
    let last_node = graph.run(&call_last);
    let _read = graph.read(&third);
    assert_eq!((first_node.index(), last_node.index()), (1, 3));
    for (execution, timed) in [false, true].into_iter().enumerate() {
        let batch = execution as u64;
        execute(&device, &graph, timed);
        let launches = device.take_debug_launches();
        assert_eq!(launches.len(), 2, "execution {execution}: {launches:?}");
        assert_eq!(
            launches[0].node,
            Some(first_node.index()),
            "{}",
            launches[0]
        );
        assert_eq!(launches[1].node, Some(last_node.index()), "{}", launches[1]);
        check_launch(
            &launches[0],
            (batch, 0),
            "below_hundred",
            &FAILING_FIRST,
            "gpu_assert!(input[i] < 100u32);",
        );
        check_launch(
            &launches[1],
            (batch, 2),
            "below_seven_hundred",
            &FAILING_SECOND,
            "gpu_assert!(input[i] < 700u32);",
        );
        // The line puts the node in front of the dispatch, and the rest of it is the report's own text.
        assert_eq!(
            launches[0].to_string(),
            format!("batch {batch}, node 1, dispatch 0: {}", launches[0].report)
        );
        assert_eq!(
            launches[1].to_string(),
            format!("batch {batch}, node 3, dispatch 2: {}", launches[1].report)
        );
        eprintln!(
            "debug_graph position execution {execution}: {}",
            launches[1]
        );
    }
}
