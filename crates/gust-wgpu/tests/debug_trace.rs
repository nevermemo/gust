//! The step-through view of one element on the CPU twin (spike m15.t1): `Captured::trace_element` over three kernels, four
//! elements each, against hand-written expected traces (exact text), plus the measured numbers of the spike.
//!
//! Like `debug_assert.rs`, the file reads `GUST_DEBUG` at compile time and is declared `test = false`; run it with
//! `GUST_DEBUG=1 cargo test -p gust-compute-wgpu --test debug_trace`. The capture copies the buffers from a real device, so
//! each test opens the GPU briefly for that step only; the expected text is written here from the inputs, by hand.
//! Without the variable the traced copy does not exist and the tests check that `trace_element` says so.

mod common;

use gust::capture::ReplayError;
use gust_wgpu::{DeviceOptions, GpuBufferAccess, HeadlessDevice};

/// The file as the module's origin records it (the workspace-relative path of this file, the form debug sites use).
const FILE: &str = "crates/gust-wgpu/tests/debug_trace.rs";
const N: usize = 100;

const AGENTS_AT: u32 = line!();
#[gust::gpu_module]
mod agents {
    pub struct Particle {
        pub pos: float,
        pub vel: float,
        pub tag: uint,
    }

    #[kernel(workgroup_size(64, 1, 1), debug = "off")]
    pub fn step(
        id: SV_DispatchThreadID,
        input: StructuredBuffer<Particle>,
        mut out: RWStructuredBuffer<Particle>,
    ) {
        let i = id.x;
        if i < out.len() && i < input.len() {
            let p = input[i];
            let d = Vec2::new(p.pos, p.vel);
            let q = Particle {
                pos: d.x + d.y,
                vel: p.vel,
                tag: p.tag + 1u32,
            };
            if p.vel > 1.0f32 {
                out[i] = Particle {
                    pos: q.pos,
                    vel: 1.0f32,
                    tag: q.tag,
                };
            } else {
                out[i] = q;
            }
        }
    }
}

const SUMS_AT: u32 = line!();
#[gust::gpu_module]
mod sums {
    #[kernel(workgroup_size(64, 1, 1), debug = "off")]
    pub fn eight(
        id: SV_DispatchThreadID,
        input: StructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        if i < out.len() && i < input.len() {
            let mut acc = 0u32;
            for k in 0u32..8u32 {
                acc += k * input[i];
            }
            out[i] = acc;
        }
    }
}

const SHARES_AT: u32 = line!();
#[gust::gpu_module]
mod shares {
    fn share(total: uint, n: uint) -> uint {
        if n == 0u32 { 0u32 } else { total / n }
    }

    #[kernel(workgroup_size(64, 1, 1), debug = "off")]
    pub fn split(
        id: SV_DispatchThreadID,
        input: StructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        if i < out.len() && i < input.len() {
            let t = input[i];
            let r = share(t, i % 4u32);
            out[i] = r;
        }
    }
}

#[gust::gpu_module]
mod logged {
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn run(
        id: SV_DispatchThreadID,
        input: StructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        if i < out.len() && i < input.len() {
            gpu_log!("cell {u} holds {u}", i, input[i]);
            gpu_assert!(input[i] < 1000u32);
            out[i] = input[i] + 1u32;
        }
    }
}

fn traced_build() -> bool {
    option_env!("GUST_DEBUG") == Some("1")
}

fn capture_device(tag: &str) -> HeadlessDevice {
    let device = HeadlessDevice::with_options(DeviceOptions::default().with_capture(true))
        .expect("Vulkan adapter required; this test must not silently skip");
    eprintln!("{tag} adapter: {}", device.adapter_info().name);
    device
}

/// One expected line: the statement at `base + offset` and `column`, with its text.
fn at(base: u32, offset: u32, column: u32, text: &str) -> String {
    format!("\n{FILE}:{}:{column}  {text}", base + offset)
}

fn uint_inputs() -> Vec<u32> {
    (0..N as u32).map(|i| i * 10 + 7).collect()
}

fn particles() -> Vec<agents::Particle> {
    (0..N)
        .map(|i| agents::Particle {
            pos: i as f32 * 0.5,
            vel: (i % 8) as f32 * 0.25,
            tag: i as u32,
        })
        .collect()
}

/// The expected trace of `agents::step` at element `e` with the input particle `(pos, vel, tag)` and the particle `q`
/// computed from it, as the text of its fields (`q_pos` is `pos + vel`).
fn agents_expected(e: u32, pos: &str, vel: &str, tag: u32, q_pos: &str, took: bool) -> String {
    let base = AGENTS_AT;
    let mut want = format!("agents::step, element ({e}, 0, 0)");
    want += &at(base, 15, 9, &format!("let i = {e}"));
    want += &at(base, 16, 9, "if i < out.len() && i < input.len(): true");
    want += &at(
        base,
        17,
        13,
        &format!("let p = Particle {{ pos: {pos}, vel: {vel}, tag: {tag} }}"),
    );
    want += &at(base, 18, 13, &format!("let d = ({pos}, {vel})"));
    want += &at(
        base,
        19,
        13,
        &format!(
            "let q = Particle {{ pos: {q_pos}, vel: {vel}, tag: {} }}",
            tag + 1
        ),
    );
    want += &at(base, 24, 13, &format!("if p.vel > 1.0f32: {took}"));
    if took {
        want += &at(
            base,
            25,
            17,
            &format!(
                "out[{e}] = Particle {{ pos: {q_pos}, vel: 1.0, tag: {} }}",
                tag + 1
            ),
        );
    } else {
        want += &at(
            base,
            31,
            17,
            &format!(
                "out[{e}] = Particle {{ pos: {q_pos}, vel: {vel}, tag: {} }}",
                tag + 1
            ),
        );
    }
    want
}

#[test]
fn agents_step_traces_four_elements_exactly() {
    let device = capture_device("trace agents");
    let input = device.create_typed_buffer("input", &particles(), GpuBufferAccess::ReadOnly);
    let zero = vec![
        agents::Particle {
            pos: 0.0,
            vel: 0.0,
            tag: 0
        };
        N
    ];
    let out = device.create_typed_buffer("out", &zero, GpuBufferAccess::ReadWrite);
    let captured =
        agents::step::capture(&device, &agents::step::call(N as u32, &input, &out)).unwrap();
    if !traced_build() {
        assert_eq!(
            captured.trace_element([3, 0, 0]).unwrap_err(),
            ReplayError::NotTraced
        );
        return;
    }
    // Element 0: all zeros, no branch. 3: vel 0.75. 6: vel 1.5 takes the branch. 7: vel 1.75.
    let cases = [
        (0u32, "0.0", "0.0", 0u32, "0.0", false),
        (3, "1.5", "0.75", 3, "2.25", false),
        (6, "3.0", "1.5", 6, "4.5", true),
        (7, "3.5", "1.75", 7, "5.25", true),
    ];
    for (e, pos, vel, tag, q_pos, took) in cases {
        let got = captured.trace_element([e, 0, 0]).unwrap();
        let want = agents_expected(e, pos, vel, tag, q_pos, took);
        println!("{got}");
        assert_eq!(got.to_string(), want, "element {e}");
        assert_eq!(got.dropped, 0);
    }
    // The traced run also did what the twin does: the stored element is there.
    let stored = captured.buffer::<agents::Particle>("out").unwrap().read();
    assert_eq!(
        (stored[7].pos, stored[7].vel, stored[7].tag),
        (5.25, 1.0, 8)
    );
    assert_eq!(stored[8].tag, 0, "only the traced element ran");
    // The JSON form is one line with the same events.
    let json = captured.trace_element([3, 0, 0]).unwrap().to_json();
    assert!(json.starts_with(
        "{\"kernel\":\"agents::step\",\"element\":[3,0,0],\"dropped\":0,\"events\":["
    ));
    assert_eq!(json.matches("\"kind\":").count(), 7);
    // An id outside the extent runs nothing.
    assert!(matches!(
        captured.trace_element([N as u32, 0, 0]),
        Err(ReplayError::OutOfExtent { .. })
    ));
}

fn sums_expected(e: u32) -> String {
    let base = SUMS_AT;
    let value = e * 10 + 7;
    let mut want = format!("sums::eight, element ({e}, 0, 0)");
    want += &at(base, 9, 9, &format!("let i = {e}"));
    want += &at(base, 10, 9, "if i < out.len() && i < input.len(): true");
    want += &at(base, 11, 13, "let acc = 0");
    let mut acc = 0;
    for k in 0u32..8 {
        want += &at(base, 12, 13, &format!("for k = {k}"));
        acc += k * value;
        want += &at(base, 13, 17, &format!("acc = {acc}"));
    }
    want += &at(base, 15, 13, &format!("out[{e}] = {acc}"));
    want
}

#[test]
fn sums_eight_traces_the_loop_exactly() {
    let device = capture_device("trace sums");
    let input = device.create_typed_buffer("input", &uint_inputs(), GpuBufferAccess::ReadOnly);
    let out = device.create_typed_buffer("out", &vec![0u32; N], GpuBufferAccess::ReadWrite);
    let captured =
        sums::eight::capture(&device, &sums::eight::call(N as u32, &input, &out)).unwrap();
    if !traced_build() {
        assert_eq!(
            captured.trace_element([3, 0, 0]).unwrap_err(),
            ReplayError::NotTraced
        );
        return;
    }
    for e in [0u32, 1, 5, 9] {
        let got = captured.trace_element([e, 0, 0]).unwrap();
        let want = sums_expected(e);
        assert_eq!(got.to_string(), want, "element {e}");
        // Measured, not ruled: the events of the loop kernel's element.
        println!(
            "MEASURED events for sums::eight element {e}: {}",
            got.events.len()
        );
    }
    let got = captured.trace_element([5, 0, 0]).unwrap();
    println!("{got}");
    assert_eq!(
        captured.buffer::<u32>("out").unwrap().read()[5],
        (0..8).map(|k| k * 57).sum::<u32>()
    );
}

fn shares_expected(e: u32) -> String {
    let base = SHARES_AT;
    let total = e * 10 + 7;
    let divisor = e % 4;
    let result = if divisor == 0 { 0 } else { total / divisor };
    let mut want = format!("shares::split, element ({e}, 0, 0)");
    want += &at(base, 13, 9, &format!("let i = {e}"));
    want += &at(base, 14, 9, "if i < out.len() && i < input.len(): true");
    want += &at(base, 15, 13, &format!("let t = {total}"));
    want += &at(base, 16, 13, &format!("let r = {result}"));
    want += &at(base, 17, 13, &format!("out[{e}] = {result}"));
    want
}

#[test]
fn shares_split_traces_a_helper_call_as_the_value_of_its_let() {
    let device = capture_device("trace shares");
    let input = device.create_typed_buffer("input", &uint_inputs(), GpuBufferAccess::ReadOnly);
    let out = device.create_typed_buffer("out", &vec![0u32; N], GpuBufferAccess::ReadWrite);
    let captured =
        shares::split::capture(&device, &shares::split::call(N as u32, &input, &out)).unwrap();
    if !traced_build() {
        assert_eq!(
            captured.trace_element([3, 0, 0]).unwrap_err(),
            ReplayError::NotTraced
        );
        return;
    }
    for e in [0u32, 1, 6, 11] {
        let got = captured.trace_element([e, 0, 0]).unwrap();
        assert_eq!(got.to_string(), shares_expected(e), "element {e}");
    }
    println!("{}", captured.trace_element([6, 0, 0]).unwrap());
}

/// A kernel with a `gpu_log!` or a `gpu_assert!` is a debug kernel under the switch, and the device refuses its plain
/// call (`DebugPath`), so `capture` cannot capture it: the `Log` and `Assert` events of the walker compile (this module
/// is in the traced build) but cannot be run through a capture yet. Spike finding, not a trace failure.
#[test]
fn a_debug_kernel_cannot_be_captured_so_log_and_assert_events_are_not_run() {
    let device = capture_device("trace logged");
    let input = device.create_typed_buffer("input", &uint_inputs(), GpuBufferAccess::ReadOnly);
    let out = device.create_typed_buffer("out", &vec![0u32; N], GpuBufferAccess::ReadWrite);
    let result = logged::run::capture(&device, &logged::run::call(N as u32, &input, &out));
    if traced_build() {
        assert!(
            matches!(result, Err(gust::capture::Error::Call(_))),
            "{:?}",
            result.err().map(|error| error.to_string())
        );
    } else {
        assert!(result.is_ok());
    }
}
