//! The step-through view of one element on the CPU twin (m15.t1): `Captured::trace_element` over debug kernels (a struct
//! and a branch, a loop, a helper call, `gpu_log!`, `gpu_assert!`, a statement `match` on a module enum, arrays), four
//! elements for the first three, against hand-written expected traces (exact text), the end-to-end workflow (a fault the
//! GPU reports, traced up to the reported line), `trace_until_failure` (the first failing element, none for a clean
//! dispatch, m15.traceuntil), the JSON fields of each event and the value spelling.
//!
//! Like `debug_assert.rs`, the file reads `GUST_DEBUG` at compile time and is declared `test = false`; run it with
//! `GUST_DEBUG=1 cargo test -p gust-compute-wgpu --test debug_trace`. The capture copies the buffers from a real device, so
//! each test opens the GPU briefly for that step only; the expected text is written here from the inputs, by hand.
//! Without the variable the traced copy does not exist and the tests check that `trace_element` says so.

mod common;

use gust::capture::ReplayError;
use gust_wgpu::{BufferBinding, BufferDispatch, DeviceOptions, GpuBufferAccess, HeadlessDevice};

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

    #[kernel(workgroup_size(64, 1, 1))]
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
    #[kernel(workgroup_size(64, 1, 1))]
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
// `shares::share` guards its division so element 0 does not divide by zero; T1 pre-registered a kernel calling a
// dividing helper. Clippy would suggest `checked_div` for the guard.
#[allow(clippy::manual_checked_ops)]
#[gust::gpu_module]
mod shares {
    fn share(total: uint, n: uint) -> uint {
        if n == 0u32 { 0u32 } else { total / n }
    }

    #[kernel(workgroup_size(64, 1, 1))]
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

const LOGGED_AT: u32 = line!();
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
            gpu_log!("next is {u}", input[i] + 1u32);
            out[i] = input[i] + 1u32;
        }
    }
}

const ASSERTS_AT: u32 = line!();
#[gust::gpu_module]
mod asserts {
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn below(
        id: SV_DispatchThreadID,
        input: StructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        if i < out.len() && i < input.len() {
            gpu_assert!(input[i] < 500u32);
            out[i] = input[i] + 1u32;
        }
    }
}

/// The planted fault of the end-to-end test: element 9 reads far past the input, on a line that also holds the
/// statement's branch event (so the trace's last event is on the line the GPU report names).
const FAULTY_AT: u32 = line!();
#[rustfmt::skip]
#[gust::gpu_module]
mod faulty {
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn poke(
        id: SV_DispatchThreadID,
        input: StructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        if i == 9u32 { out[i] = input[i + 1000u32]; }
    }
}

const MODES_AT: u32 = line!();
#[gust::gpu_module]
mod modes {
    #[derive(PartialEq, Eq)]
    pub enum Mode {
        Idle,
        Run = 3,
        Stop,
    }

    #[kernel(workgroup_size(64, 1, 1))]
    pub fn pick(
        id: SV_DispatchThreadID,
        input: StructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        if i < out.len() && i < input.len() {
            let mut mode = Mode::Idle;
            if input[i] % 3u32 == 1u32 {
                mode = Mode::Run;
            } else if input[i] % 3u32 == 2u32 {
                mode = Mode::Stop;
            }
            let mut r = 0u32;
            match mode {
                Mode::Idle => {
                    r += 10u32;
                }
                Mode::Run => {
                    r += 20u32;
                }
                Mode::Stop => {
                    r += 30u32;
                }
            }
            out[i] = r;
        }
    }
}

const FIELDS_AT: u32 = line!();
#[gust::gpu_module]
mod fields {
    pub struct Inner {
        pub x: float,
    }

    pub struct Cell {
        pub inner: Inner,
        pub tag: uint,
    }

    #[kernel(workgroup_size(64, 1, 1))]
    pub fn bump(id: SV_DispatchThreadID, mut cells: RWStructuredBuffer<Cell>) {
        let i = id.x;
        if i < cells.len() {
            cells[i].inner.x = 2.5f32;
            cells[i].tag += 7u32;
        }
    }
}

const LONGS_AT: u32 = line!();
#[gust::gpu_module]
mod longs {
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn fill(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<uint>) {
        let i = id.x;
        if i < out.len() {
            let short: [u32; 3] = [1u32, 2u32, 3u32];
            let mut long: [u32; 20] = [0u32; 20];
            long[1] = i;
            out[i] = short[2] + long[1];
        }
    }
}

const POOLS_AT: u32 = line!();
#[gust::gpu_module]
mod pools {
    pub trait Key {
        fn key(&self) -> u32;
    }

    pub struct KeyA {
        pub ty: u32,
    }

    pub struct KeyB {
        pub ty: u32,
        pub grp: u32,
    }

    impl Key for KeyA {
        fn key(&self) -> u32 {
            self.ty
        }
    }

    impl Key for KeyB {
        fn key(&self) -> u32 {
            self.ty * 16u32 + self.grp
        }
    }

    #[kernel(workgroup_size(64, 1, 1), instances(place_a(K = KeyA), place_b(K = KeyB)))]
    pub fn place<K: Key + Copy>(
        id: SV_DispatchThreadID,
        rows: StructuredBuffer<K>,
        mut keys: RWStructuredBuffer<u32>,
    ) {
        let i = id.x;
        if i < rows.len() {
            let row: K = rows[i];
            keys[i] = row.key();
        }
    }
}

const SCALE_AT: u32 = line!();
/// A `#[gpu_fn]` map kernel (m15.gentrace). Its kernel is generated, so its scaffold (the grid-stride loop, the index
/// and value reads, the call, the store) is walked like any written kernel, at the attribute line; the traced kernel
/// calls a traced copy of `scale` (m15.fnbody, D409), so its statements are events at their own lines.
#[gust::gpu_fn]
pub fn scale(a: f32, x: f32) -> f32 {
    let p = a * x;
    p
}
const MAPS_AT: u32 = line!();

/// `#[gpu_fn]` functions inside a `#[gpu_module]` module (m15.gentrace): `mscale` is traced like the free `scale`; the
/// other three are definitions only, so that the traced copy of a tuple result, of `bool` parameters and results and
/// of a struct element builds under `GUST_DEBUG=1`.
#[allow(dead_code)]
#[gust::gpu_module]
mod maps {
    pub struct Item {
        pub weight: f32,
        pub id: u32,
    }

    #[gpu_fn]
    pub fn mscale(a: f32, x: f32) -> f32 {
        let p = a * x;
        p
    }

    #[gpu_fn]
    pub fn split(a: f32) -> (f32, u32) {
        (a * 2.0f32, 1u32)
    }

    #[gpu_fn]
    pub fn both(n: u32, flag: bool) -> bool {
        (n & 1u32) == 0u32 && flag
    }

    #[gpu_fn]
    pub fn bump(item: Item, k: f32) -> Item {
        let mut moved = item;
        moved.weight = item.weight * k;
        moved.id = item.id + 1u32;
        moved
    }
}

const RATIO_AT: u32 = line!();
/// A `#[gpu_fn]` whose body can fault (m15.fnbody; `gpu_assert!` is refused in a helper, GUST-E0761): the trace of a
/// zero divisor ends at the function's own last statement before the fault, and `trace_until_failure` finds it.
#[gust::gpu_fn]
pub fn ratio(n: u32, d: u32) -> u32 {
    let m = n + 1u32;
    let q = m / d;
    q
}

/// A `#[gpu_fn]` with a tuple result, `bool` parameters and results, outside a module (definition only, as above).
#[allow(dead_code)]
#[gust::gpu_fn]
pub fn pair_flag(n: u32, flag: bool) -> (bool, u32) {
    (flag && n > 1u32, n + 1u32)
}

/// A struct and an enum outside a module, which only the derives know (`gpu_batch!` and `gpu_task!` stages name them).
#[allow(dead_code)]
#[derive(Clone, Copy, gust::GpuStruct)]
#[repr(C)]
struct Agent {
    pos: f32,
    vel: f32,
}

#[allow(dead_code)]
#[derive(Clone, Copy, PartialEq, gust::GpuEnum)]
#[repr(u32)]
enum Phase {
    Rest,
    Sprint = 4,
}

/// The text a trace gives a value: `TraceValue`'s when the type has it (a traced build), else `<not shown>`.
macro_rules! shown {
    ($value:expr) => {{
        #[allow(unused_imports)]
        use gust::trace::{__NotShown as _, __Shown as _};
        (&gust::trace::__Probe(&$value)).__text()
    }};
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
    assert!(json.ends_with("],\"panicked\":null}"));
    assert_eq!(json.matches("\"kind\":").count(), 7);
    // Each event carries its own parts as fields (Q16.4), not only the display text.
    let line = |offset: u32, column: u32| {
        format!(
            "{{\"file\":\"{FILE}\",\"line\":{},\"column\":{column},\"kind\":",
            AGENTS_AT + offset
        )
    };
    for want in [
        format!(
            "{}\"let\",\"name\":\"i\",\"value\":\"3\",\"text\":\"let i = 3\"}}",
            line(15, 9)
        ),
        format!(
            "{}\"branch\",\"keyword\":\"if\",\"condition\":\"p.vel > 1.0f32\",\"taken\":false,\"text\":\"if p.vel > 1.0f32: false\"}}",
            line(24, 13)
        ),
        format!(
            "{}\"store\",\"buffer\":\"out\",\"index\":\"3\",\"value\":\"Particle {{ pos: 2.25, vel: 0.75, tag: 4 }}\",\"text\":\"out[3] = Particle {{ pos: 2.25, vel: 0.75, tag: 4 }}\"}}",
            line(31, 17)
        ),
    ] {
        assert!(json.contains(&want), "{want} not in {json}");
    }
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
    let result = total.checked_div(divisor).unwrap_or(0);
    let mut want = format!("shares::split, element ({e}, 0, 0)");
    // The three lines of the comment and attribute above `mod shares` come before the kernel.
    want += &at(base, 16, 9, &format!("let i = {e}"));
    want += &at(base, 17, 9, "if i < out.len() && i < input.len(): true");
    want += &at(base, 18, 13, &format!("let t = {total}"));
    want += &at(base, 19, 13, &format!("let r = {result}"));
    want += &at(base, 20, 13, &format!("out[{e}] = {result}"));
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

/// The standard `uint` input pair of the three small kernels below, their expected statement lines and the trace of the
/// shared prologue (`let i`, the bounds `if`), whose lines are at offsets 9 and 10 of every kernel module here.
fn prologue(name: &str, base: u32, e: u32) -> String {
    let mut want = format!("{name}, element ({e}, 0, 0)");
    want += &at(base, 9, 9, &format!("let i = {e}"));
    want += &at(base, 10, 9, "if i < out.len() && i < input.len(): true");
    want
}

#[test]
fn a_gpu_log_kernel_traces_its_log_events_in_statement_order() {
    let device = capture_device("trace logged");
    let input = device.create_typed_buffer("input", &uint_inputs(), GpuBufferAccess::ReadOnly);
    let out = device.create_typed_buffer("out", &vec![0u32; N], GpuBufferAccess::ReadWrite);
    let captured =
        logged::run::capture(&device, &logged::run::call(N as u32, &input, &out)).unwrap();
    if !traced_build() {
        assert_eq!(
            captured.trace_element([3, 0, 0]).unwrap_err(),
            ReplayError::NotTraced
        );
        return;
    }
    for e in [0u32, 3, 40, 99] {
        let value = e * 10 + 7;
        let mut want = prologue("logged::run", LOGGED_AT, e);
        want += &at(LOGGED_AT, 11, 13, &format!("log: cell {e} holds {value}"));
        want += &at(LOGGED_AT, 12, 13, &format!("log: next is {}", value + 1));
        want += &at(LOGGED_AT, 13, 13, &format!("out[{e}] = {}", value + 1));
        let got = captured.trace_element([e, 0, 0]).unwrap();
        if e == 40 {
            println!("{got}");
        }
        assert_eq!(got.to_string(), want, "element {e}");
        assert_eq!(got.panicked, None);
    }
}

#[test]
fn a_gpu_assert_kernel_traces_a_held_assert_and_keeps_the_trace_of_a_failed_one() {
    let device = capture_device("trace asserts");
    let input = device.create_typed_buffer("input", &uint_inputs(), GpuBufferAccess::ReadOnly);
    let out = device.create_typed_buffer("out", &vec![0u32; N], GpuBufferAccess::ReadWrite);
    let captured =
        asserts::below::capture(&device, &asserts::below::call(N as u32, &input, &out)).unwrap();
    if !traced_build() {
        assert_eq!(
            captured.trace_element([3, 0, 0]).unwrap_err(),
            ReplayError::NotTraced
        );
        return;
    }
    // Element 3 holds 37, which is below 500: the assert holds and the store follows.
    let mut want = prologue("asserts::below", ASSERTS_AT, 3);
    want += &at(ASSERTS_AT, 11, 13, "assert input[i] < 500u32: true");
    want += &at(ASSERTS_AT, 12, 13, "out[3] = 38");
    let got = captured.trace_element([3, 0, 0]).unwrap();
    println!("{got}");
    assert_eq!(got.to_string(), want);
    assert_eq!(got.panicked, None);

    // Element 60 holds 607: the assert fails, the twin panics, and the trace up to the panic is kept.
    let mut want = prologue("asserts::below", ASSERTS_AT, 60);
    want += &at(ASSERTS_AT, 11, 13, "assert input[i] < 500u32: false");
    want += "\npanicked: assertion failed: input[i] < 500u32";
    let got = captured.trace_element([60, 0, 0]).unwrap();
    println!("{got}");
    assert_eq!(got.to_string(), want);
    assert_eq!(
        got.panicked.as_deref(),
        Some("assertion failed: input[i] < 500u32")
    );
    assert!(
        got.to_json()
            .ends_with("],\"panicked\":\"assertion failed: input[i] < 500u32\"}")
    );
    // The store did not run, and the next trace starts clean.
    assert_eq!(
        captured.buffer::<u32>("out").unwrap().read()[60],
        0,
        "the panic came before the store"
    );
    let again = captured.trace_element([3, 0, 0]).unwrap();
    assert_eq!(again.to_string(), {
        let mut want = prologue("asserts::below", ASSERTS_AT, 3);
        want += &at(ASSERTS_AT, 11, 13, "assert input[i] < 500u32: true");
        want += &at(ASSERTS_AT, 12, 13, "out[3] = 38");
        want
    });
}

/// `trace_until_failure` on the assert kernel (m15.traceuntil): the first element whose assert fails, its trace ending
/// at the failed assert, the prefix equal to `trace_element`'s, and `None` for a dispatch whose asserts all hold.
#[test]
fn trace_until_failure_finds_the_first_failed_assert_and_none_for_a_clean_dispatch() {
    let device = capture_device("trace until failure");
    let input = device.create_typed_buffer("input", &uint_inputs(), GpuBufferAccess::ReadOnly);
    let out = device.create_typed_buffer("out", &vec![0u32; N], GpuBufferAccess::ReadWrite);
    let captured =
        asserts::below::capture(&device, &asserts::below::call(N as u32, &input, &out)).unwrap();
    if !traced_build() {
        assert_eq!(
            captured.trace_until_failure().unwrap_err(),
            ReplayError::NotTraced
        );
        return;
    }
    // Element i holds i * 10 + 7: the first one at or above 500 is element 50 (503).
    let got = captured.trace_until_failure().unwrap().expect("a failure");
    println!("{got}");
    let mut want = prologue("asserts::below", ASSERTS_AT, 50);
    want += &at(ASSERTS_AT, 11, 13, "assert input[i] < 500u32: false");
    want += "\npanicked: assertion failed: input[i] < 500u32";
    assert_eq!(got.to_string(), want);
    assert_eq!(got.element, [50, 0, 0]);
    // The same trace `trace_element` gives for that element, ending at the failed assert.
    let alone = captured.trace_element([50, 0, 0]).unwrap();
    assert_eq!(got, alone);
    assert!(matches!(
        got.events.last().map(|event| &event.kind),
        Some(gust::trace::TraceKind::Assert { held: false, .. })
    ));

    // A dispatch whose asserts all hold has no failing element.
    let small = vec![7u32; N];
    let input = device.create_typed_buffer("input", &small, GpuBufferAccess::ReadOnly);
    let out = device.create_typed_buffer("out", &vec![0u32; N], GpuBufferAccess::ReadWrite);
    let clean =
        asserts::below::capture(&device, &asserts::below::call(N as u32, &input, &out)).unwrap();
    assert_eq!(clean.trace_until_failure().unwrap(), None);
}

/// The intended workflow: the GPU reports a fault at element N; the user traces element N, and the trace ends at the
/// reported site with the panic.
#[test]
fn a_fault_the_gpu_reports_is_traced_up_to_the_reported_line() {
    let device = capture_device("trace faulty");
    let input = device.create_typed_buffer("input", &uint_inputs(), GpuBufferAccess::ReadOnly);
    let out = device.create_typed_buffer("out", &vec![0u32; N], GpuBufferAccess::ReadWrite);
    let call = faulty::poke::call(N as u32, &input, &out);
    let captured = faulty::poke::capture(&device, &call).unwrap();

    // The GPU run of the same call, through `submit_batch`, and its report.
    let bindings = [
        BufferBinding::read_only(&input),
        BufferBinding::read_write(&out),
    ];
    device
        .submit_batch(&[BufferDispatch::new(
            &faulty::poke::DESCRIPTOR,
            N as u32,
            &bindings,
        )])
        .unwrap()
        .wait()
        .unwrap();
    let reports = device.take_debug_reports();
    if !traced_build() {
        assert!(reports.is_empty(), "{reports:?}");
        assert_eq!(
            captured.trace_element([9, 0, 0]).unwrap_err(),
            ReplayError::NotTraced
        );
        return;
    }
    assert_eq!(reports.len(), 1, "{reports:?}");
    println!("GPU report:\n{}", reports[0]);
    assert_eq!(reports[0].faults.len(), 1, "{}", reports[0]);
    let fault = &reports[0].faults[0];
    assert_eq!(fault.kind, gust::debug::FaultKind::Index);
    assert_eq!(fault.element, [9, 0, 0]);
    assert_eq!(fault.args, [1009, N as u32]);
    assert_eq!(fault.site.file, FILE);
    assert_eq!(fault.site.line, FAULTY_AT + 11);

    // Trace the element the report names.
    let trace = captured.trace_element(fault.element).unwrap();
    println!("{trace}");
    let last = trace.events.last().expect("the trace has events");
    assert_eq!((last.file, last.line), (fault.site.file, fault.site.line));
    let message = trace.panicked.clone().expect("the index fault panics");
    assert_eq!(
        message,
        "index out of bounds: the len is 100 but the index is 1009"
    );
    let mut want = "faulty::poke, element (9, 0, 0)".to_string();
    want += &at(FAULTY_AT, 10, 9, "let i = 9");
    want += &at(FAULTY_AT, 11, 9, "if i == 9u32: true");
    want += &format!("\npanicked: {message}");
    assert_eq!(trace.to_string(), want);
    assert!(
        trace
            .to_string()
            .ends_with(&format!("\npanicked: {message}"))
    );
}

/// The expected trace of `modes::pick` at element `e`, whose input is `e * 10 + 7`: the mode is `Idle` for a remainder
/// of 0 after the division by 3, `Run` for 1 and `Stop` for 2, and the arm taken follows it.
fn modes_expected(e: u32) -> String {
    let base = MODES_AT;
    let mut want = format!("modes::pick, element ({e}, 0, 0)");
    want += &at(base, 16, 9, &format!("let i = {e}"));
    want += &at(base, 17, 9, "if i < out.len() && i < input.len(): true");
    want += &at(base, 18, 13, "let mode = Idle");
    let remainder = (e * 10 + 7) % 3;
    let first = "if input[i] % 3u32 == 1u32";
    let second = "if input[i] % 3u32 == 2u32";
    match remainder {
        1 => {
            want += &at(base, 19, 13, &format!("{first}: true"));
            want += &at(base, 20, 17, "mode = Run");
        }
        2 => {
            want += &at(base, 19, 13, &format!("{first}: false"));
            want += &at(base, 21, 20, &format!("{second}: true"));
            want += &at(base, 22, 17, "mode = Stop");
        }
        _ => {
            want += &at(base, 19, 13, &format!("{first}: false"));
            want += &at(base, 21, 20, &format!("{second}: false"));
        }
    }
    want += &at(base, 24, 13, "let r = 0");
    let (arm_at, name, body_at, value) = match remainder {
        1 => (29, "Mode::Run", 30, 20),
        2 => (32, "Mode::Stop", 33, 30),
        _ => (26, "Mode::Idle", 27, 10),
    };
    want += &at(base, arm_at, 17, &format!("match mode: arm {name}"));
    want += &at(base, body_at, 21, &format!("r = {value}"));
    want += &at(base, 36, 13, &format!("out[{e}] = {value}"));
    want
}

#[test]
fn a_match_kernel_traces_the_arm_taken_and_a_module_enum_prints_its_variant() {
    let device = capture_device("trace modes");
    let input = device.create_typed_buffer("input", &uint_inputs(), GpuBufferAccess::ReadOnly);
    let out = device.create_typed_buffer("out", &vec![0u32; N], GpuBufferAccess::ReadWrite);
    let captured =
        modes::pick::capture(&device, &modes::pick::call(N as u32, &input, &out)).unwrap();
    if !traced_build() {
        assert_eq!(
            captured.trace_element([3, 0, 0]).unwrap_err(),
            ReplayError::NotTraced
        );
        return;
    }
    // Element 0 takes `Run`, 1 takes `Stop` through the `else if`, 2 stays `Idle`, 3 takes `Run` again.
    for e in [0u32, 1, 2, 3] {
        let got = captured.trace_element([e, 0, 0]).unwrap();
        println!("{got}");
        assert_eq!(got.to_string(), modes_expected(e), "element {e}");
        assert_eq!(got.panicked, None);
    }
    // Only the arm taken has an event, and the JSON names it in fields of its own.
    let json = captured.trace_element([1, 0, 0]).unwrap().to_json();
    assert_eq!(json.matches("\"kind\":\"arm\"").count(), 1, "{json}");
    assert!(
        json.contains("\"kind\":\"arm\",\"scrutinee\":\"mode\",\"arm\":\"Mode::Stop\",\"text\":\"match mode: arm Mode::Stop\"}"),
        "{json}"
    );
    assert_eq!(captured.buffer::<u32>("out").unwrap().read()[1], 30);
}

#[test]
fn a_long_array_prints_its_first_sixteen_elements_and_its_total() {
    let device = capture_device("trace longs");
    let out = device.create_typed_buffer("out", &vec![0u32; N], GpuBufferAccess::ReadWrite);
    let captured = longs::fill::capture(&device, &longs::fill::call(N as u32, &out)).unwrap();
    if !traced_build() {
        assert_eq!(
            captured.trace_element([4, 0, 0]).unwrap_err(),
            ReplayError::NotTraced
        );
        return;
    }
    let base = LONGS_AT;
    let mut want = "longs::fill, element (4, 0, 0)".to_string();
    want += &at(base, 5, 9, "let i = 4");
    want += &at(base, 6, 9, "if i < out.len(): true");
    want += &at(base, 7, 13, "let short = [1, 2, 3]");
    want += &at(
        base,
        8,
        13,
        "let long = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ... (20 total)]",
    );
    want += &at(base, 9, 13, "long[1] = 4");
    want += &at(base, 10, 13, "out[4] = 7");
    let got = captured.trace_element([4, 0, 0]).unwrap();
    println!("{got}");
    assert_eq!(got.to_string(), want);
}

/// A store to a field of a buffer element (`cells[i].inner.x = v`, and a compound `cells[i].tag += v`) is an event of
/// its own with the buffer, the index, the field path and the stored value (the new value for the compound one).
#[test]
fn a_store_to_a_field_of_a_buffer_element_traces_its_field_path_index_and_value() {
    let device = capture_device("trace fields");
    let cells: Vec<fields::Cell> = (0..N as u32)
        .map(|i| fields::Cell {
            inner: fields::Inner { x: 0.0 },
            tag: i,
        })
        .collect();
    let buffer = device.create_typed_buffer("cells", &cells, GpuBufferAccess::ReadWrite);
    let captured = fields::bump::capture(&device, &fields::bump::call(N as u32, &buffer)).unwrap();
    if !traced_build() {
        assert_eq!(
            captured.trace_element([4, 0, 0]).unwrap_err(),
            ReplayError::NotTraced
        );
        return;
    }
    let base = FIELDS_AT;
    let mut want = "fields::bump, element (4, 0, 0)".to_string();
    want += &at(base, 14, 9, "let i = 4");
    want += &at(base, 15, 9, "if i < cells.len(): true");
    want += &at(base, 16, 13, "cells[4].inner.x = 2.5");
    want += &at(base, 17, 13, "cells[4].tag = 11");
    let got = captured.trace_element([4, 0, 0]).unwrap();
    println!("{got}");
    assert_eq!(got.to_string(), want);
    assert_eq!(got.panicked, None);
    // The JSON names the field path in a field of its own, only on a store to a field.
    let json = got.to_json();
    assert!(
        json.contains("\"kind\":\"store\",\"buffer\":\"cells\",\"index\":\"4\",\"field\":\"inner.x\",\"value\":\"2.5\",\"text\":\"cells[4].inner.x = 2.5\"}"),
        "{json}"
    );
    assert!(
        json.contains("\"kind\":\"store\",\"buffer\":\"cells\",\"index\":\"4\",\"field\":\"tag\",\"value\":\"11\",\"text\":\"cells[4].tag = 11\"}"),
        "{json}"
    );
    // The traced run changed the captured buffer as a plain run does.
    let after = captured.buffer::<fields::Cell>("cells").unwrap().read();
    assert_eq!((after[4].inner.x, after[4].tag), (2.5, 11));
}

/// Structs and enums outside a module (`#[derive(GpuStruct)]`, `#[derive(GpuEnum)]`) print under the switch; without it
/// the derive emits nothing more and the probe says `<not shown>`.
#[test]
fn a_struct_and_an_enum_outside_a_module_print_under_the_switch() {
    let agent = Agent {
        pos: 1.5,
        vel: 0.25,
    };
    let (agent_text, rest, sprint) = (shown!(agent), shown!(Phase::Rest), shown!(Phase::Sprint));
    if traced_build() {
        assert_eq!(agent_text, "Agent { pos: 1.5, vel: 0.25 }");
        assert_eq!((rest.as_str(), sprint.as_str()), ("Rest", "Sprint"));
    } else {
        assert_eq!(agent_text, "<not shown>");
        assert_eq!(
            (rest.as_str(), sprint.as_str()),
            ("<not shown>", "<not shown>")
        );
    }
}

/// The kinds of the events of `trace`, one per line, and the file every event names.
fn kinds(trace: &gust::trace::ElementTrace) -> Vec<String> {
    let files: std::collections::BTreeSet<&str> = trace.events.iter().map(|e| e.file).collect();
    assert!(
        files.len() == 1 && files.contains(FILE),
        "one file for the whole trace: {files:?}"
    );
    trace.events.iter().map(|e| e.kind.to_string()).collect()
}

/// The position of every event: the function's `let p` and its tail `return` at their own, the rest (the generator's
/// scaffold) at `scaffold`.
fn assert_positions(
    got: &gust::trace::ElementTrace,
    scaffold: (u32, u32),
    let_p: (u32, u32),
    tail: (u32, u32),
) {
    for event in &got.events {
        let want = match event.kind.to_string() {
            text if text.starts_with("let p = ") => let_p,
            text if text.starts_with("return ") => tail,
            _ => scaffold,
        };
        assert_eq!((event.line, event.column), want, "{event:?} in {got}");
    }
}

/// The text of the trace of `scale::map_kernel` at element `e`, where `a[e] = 2.0` and `x[e] = e / 2`: the scaffold of
/// the generated kernel, one pass of its loop (100 elements fit one round).
fn scale_expected(e: u32) -> Vec<String> {
    let x = e as f32 / 2.0;
    [
        "let __gust_n = 100".to_owned(),
        "let __gust_rounds = 1".to_owned(),
        "for __gust_round = 0".to_owned(),
        format!("let __gust_j = {e}"),
        "if __gust_j < __gust_n: true".to_owned(),
        format!("let __gust_i0 = {e}"),
        "if a.len() == 1u32: false".to_owned(),
        format!("let __gust_i1 = {e}"),
        "if x.len() == 1u32: false".to_owned(),
        "let __gust_v0 = 2.0".to_owned(),
        format!("let __gust_v1 = {x:?}"),
        // The events of the function's own statements (m15.fnbody): `let p = a * x;` and the tail `p`.
        format!("let p = {:?}", 2.0 * x),
        format!("return {:?}", 2.0 * x),
        format!("let __gust_r = {:?}", 2.0 * x),
        format!("__gust_out[{e}] = {:?}", 2.0 * x),
    ]
    .to_vec()
}

#[test]
fn a_gpu_fn_kernel_is_traced_with_its_scaffold_at_the_attribute_and_its_function_body_at_its_own_lines()
 {
    let device = capture_device("trace gpu_fn");
    let a = vec![2.0f32; N];
    let x: Vec<f32> = (0..N).map(|i| i as f32 / 2.0).collect();
    let a = device.create_typed_buffer("a", &a, GpuBufferAccess::ReadOnly);
    let x = device.create_typed_buffer("x", &x, GpuBufferAccess::ReadOnly);
    let out = device.create_typed_buffer("out", &vec![0.0f32; N], GpuBufferAccess::ReadWrite);
    let captured =
        scale::map_kernel::capture(&device, &scale::map_kernel::call(N as u32, &a, &x, &out))
            .unwrap();
    if !traced_build() {
        assert_eq!(
            captured.trace_element([3, 0, 0]).unwrap_err(),
            ReplayError::NotTraced
        );
        assert_eq!(
            captured.trace_until_failure().unwrap_err(),
            ReplayError::NotTraced
        );
        return;
    }
    for e in [0u32, 3, 41] {
        let got = captured.trace_element([e, 0, 0]).unwrap();
        println!("{got}");
        assert_eq!(got.kernel, "scale::map_kernel");
        assert_eq!(kinds(&got), scale_expected(e), "element {e}");
        // The generator's tokens carry no line of their own: its events are at the attribute (`SCALE_AT` plus its
        // three doc lines), column 1; the function's two statements are at their own lines (the `fn` is the next
        // line, then `let p` and the tail `p`), column 5.
        assert_positions(
            &got,
            (SCALE_AT + 4, 1),
            (SCALE_AT + 6, 5),
            (SCALE_AT + 7, 5),
        );
        assert_eq!(got.dropped, 0);
        assert!(got.panicked.is_none());
    }
    // A clean dispatch has no failing element.
    assert_eq!(captured.trace_until_failure().unwrap(), None);
    // `trace_element` ran the traced copy over the captured state: an element outside the extent runs nothing.
    assert!(matches!(
        captured.trace_element([N as u32, 0, 0]),
        Err(ReplayError::OutOfExtent { .. })
    ));
}

fn pools_prologue(name: &str, e: u32) -> String {
    let mut want = format!("pools::{name}, element ({e}, 0, 0)");
    want += &at(POOLS_AT, 34, 9, &format!("let i = {e}"));
    want += &at(POOLS_AT, 35, 9, "if i < rows.len(): true");
    want
}

#[test]
fn each_instance_of_a_generic_kernel_is_traced_with_its_own_row_type() {
    let device = capture_device("trace instances");
    let rows_a: Vec<pools::KeyA> = (0..N as u32).map(|i| pools::KeyA { ty: i + 5 }).collect();
    let rows_b: Vec<pools::KeyB> = (0..N as u32)
        .map(|i| pools::KeyB {
            ty: i + 5,
            grp: i % 3,
        })
        .collect();
    let rows_a = device.create_typed_buffer("rows_a", &rows_a, GpuBufferAccess::ReadOnly);
    let rows_b = device.create_typed_buffer("rows_b", &rows_b, GpuBufferAccess::ReadOnly);
    let keys = device.create_typed_buffer("keys", &vec![0u32; N], GpuBufferAccess::ReadWrite);
    let a =
        pools::place_a::capture(&device, &pools::place_a::call(N as u32, &rows_a, &keys)).unwrap();
    let b =
        pools::place_b::capture(&device, &pools::place_b::call(N as u32, &rows_b, &keys)).unwrap();
    if !traced_build() {
        assert_eq!(
            a.trace_element([2, 0, 0]).unwrap_err(),
            ReplayError::NotTraced
        );
        assert_eq!(
            b.trace_element([2, 0, 0]).unwrap_err(),
            ReplayError::NotTraced
        );
        return;
    }
    let e = 7u32;
    let got = a.trace_element([e, 0, 0]).unwrap();
    println!("{got}");
    let mut want = pools_prologue("place_a", e);
    want += &at(
        POOLS_AT,
        36,
        13,
        &format!("let row = KeyA {{ ty: {} }}", e + 5),
    );
    want += &at(POOLS_AT, 37, 13, &format!("keys[{e}] = {}", e + 5));
    assert_eq!(got.to_string(), want);
    // The second instance reads its own row type: two fields go into the key (`ty * 16 + grp`).
    let got = b.trace_element([e, 0, 0]).unwrap();
    println!("{got}");
    let mut want = pools_prologue("place_b", e);
    want += &at(
        POOLS_AT,
        36,
        13,
        &format!("let row = KeyB {{ ty: {}, grp: {} }}", e + 5, e % 3),
    );
    want += &at(
        POOLS_AT,
        37,
        13,
        &format!("keys[{e}] = {}", (e + 5) * 16 + e % 3),
    );
    assert_eq!(got.to_string(), want);
    assert_eq!(a.trace_until_failure().unwrap(), None);
    assert_eq!(b.trace_until_failure().unwrap(), None);
}

#[test]
fn an_in_module_gpu_fn_kernel_is_traced_like_a_free_one() {
    let device = capture_device("trace in-module gpu_fn");
    let a = device.create_typed_buffer("a", &vec![2.0f32; N], GpuBufferAccess::ReadOnly);
    let x: Vec<f32> = (0..N).map(|i| i as f32 / 2.0).collect();
    let x = device.create_typed_buffer("x", &x, GpuBufferAccess::ReadOnly);
    let out = device.create_typed_buffer("out", &vec![0.0f32; N], GpuBufferAccess::ReadWrite);
    let captured = maps::mscale_map_kernel::capture(
        &device,
        &maps::mscale_map_kernel::call(N as u32, &a, &x, &out),
    )
    .unwrap();
    if !traced_build() {
        assert_eq!(
            captured.trace_element([3, 0, 0]).unwrap_err(),
            ReplayError::NotTraced
        );
        return;
    }
    for e in [0u32, 3, 41] {
        let got = captured.trace_element([e, 0, 0]).unwrap();
        println!("{got}");
        assert_eq!(got.kernel, "maps::mscale_map_kernel");
        assert_eq!(kinds(&got), scale_expected(e), "element {e}");
        // The generator's tokens have no line of their own, so its events sit at the `#[gust::gpu_module]` attribute
        // of the module (`MAPS_AT` plus the doc lines and `#[allow]`), column 1; the function's own statements are at
        // their lines (the module has a struct of five lines before the `#[gpu_fn]`), column 9.
        assert_positions(&got, (MAPS_AT + 6, 1), (MAPS_AT + 15, 9), (MAPS_AT + 16, 9));
        assert!(got.panicked.is_none());
    }
    assert_eq!(captured.trace_until_failure().unwrap(), None);
}

/// A fault inside the body of a `#[gpu_fn]` (m15.fnbody, D409): the trace ends at the function's last statement before
/// the fault, and `trace_until_failure` finds the element (`d[40]` is zero; the others divide by one).
#[test]
fn a_fault_inside_a_gpu_fn_body_is_traced_at_its_lines_and_found_by_trace_until_failure() {
    let device = capture_device("trace ratio gpu_fn");
    let n = device.create_typed_buffer("n", &uint_inputs(), GpuBufferAccess::ReadOnly);
    let mut divisors = vec![1u32; N];
    divisors[40] = 0;
    let d = device.create_typed_buffer("d", &divisors, GpuBufferAccess::ReadOnly);
    let out = device.create_typed_buffer("out", &vec![0u32; N], GpuBufferAccess::ReadWrite);
    let captured =
        ratio::map_kernel::capture(&device, &ratio::map_kernel::call(N as u32, &n, &d, &out))
            .unwrap();
    if !traced_build() {
        assert_eq!(
            captured.trace_until_failure().unwrap_err(),
            ReplayError::NotTraced
        );
        return;
    }
    // The scaffold up to the reads, at the attribute line (`RATIO_AT + 3`: two doc lines above it), column 1.
    let scaffold = |e: u32| {
        let mut want = format!("ratio::map_kernel, element ({e}, 0, 0)");
        for text in [
            "let __gust_n = 100".to_owned(),
            "let __gust_rounds = 1".to_owned(),
            "for __gust_round = 0".to_owned(),
            format!("let __gust_j = {e}"),
            "if __gust_j < __gust_n: true".to_owned(),
            format!("let __gust_i0 = {e}"),
            "if n.len() == 1u32: false".to_owned(),
            format!("let __gust_i1 = {e}"),
            "if d.len() == 1u32: false".to_owned(),
            format!("let __gust_v0 = {}", e * 10 + 7),
            format!("let __gust_v1 = {}", if e == 40 { 0 } else { 1 }),
        ] {
            want += &at(RATIO_AT, 3, 1, &text);
        }
        want
    };
    // Element 3 holds 37: `m` is 38, the quotient 38, and the tail is the `return`, at the function's own lines.
    let mut want = scaffold(3);
    want += &at(RATIO_AT, 5, 5, "let m = 38");
    want += &at(RATIO_AT, 6, 5, "let q = 38");
    want += &at(RATIO_AT, 7, 5, "return 38");
    want += &at(RATIO_AT, 3, 1, "let __gust_r = 38");
    want += &at(RATIO_AT, 3, 1, "__gust_out[3] = 38");
    let got = captured.trace_element([3, 0, 0]).unwrap();
    println!("{got}");
    assert_eq!(got.to_string(), want);
    // The first failing element: the trace ends after `let m`, the statement before the failing division.
    let got = captured.trace_until_failure().unwrap().expect("a failure");
    println!("{got}");
    let mut want = scaffold(40);
    want += &at(RATIO_AT, 5, 5, "let m = 408");
    want += "\npanicked: attempt to divide by zero";
    assert_eq!(got.to_string(), want);
    assert_eq!(got.element, [40, 0, 0]);
    assert_eq!(got, captured.trace_element([40, 0, 0]).unwrap());
}
