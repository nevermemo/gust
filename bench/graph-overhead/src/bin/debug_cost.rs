//! What the debug buffer of `GUST_DEBUG=1` costs on a kernel shaped like an agent update (spike DS3).
//!
//! ```text
//! GUST_PROFILE=dev CARGO_PROFILE_RELEASE_DEBUG_ASSERTIONS=true cargo run --release \
//!     --manifest-path bench/Cargo.toml -p graph-overhead --bin debug_cost
//! ```
//!
//! Run it three times, once per build of the kernel module: `GUST_DEBUG` unset (today's build), `GUST_DEBUG=0` (the
//! switch explicitly off) and `GUST_DEBUG=1` (the switch on). The build is the one thing that differs, so every run
//! uses the same release profile with debug assertions on (a `GUST_DEBUG=1` kernel refuses a build without them).
//!
//! The module holds two kernels with one body and no `gpu_assert!`: `update` is checked by the automatic index and
//! zero-divisor checks of `GUST_DEBUG=1` (thirteen sites, m14.g3fault), `update_plain` says `debug = "off"`. With the
//! switch off the two are the same kernel; with it on, `update` is the debug kernel and `update_plain` is the same
//! kernel without the debug binding, measured in the same run as the reference. (The first version of this program, of
//! spike DS3, hand-wrote seven asserts in `update`; this body has six more accesses than that one, so its absolute times
//! are not comparable with DS3's, only the ratio of the two kernels of one run is.)
//!
//! Two clocks, apart:
//!
//! - kernel time: hardware timestamps around one compute pass of raw wgpu, built from the WGSL GUST compiles for the
//!   kernel with the kernel's own bindings (the debug buffer included), one dispatch or eight in the pass. The
//!   measurement predates timed debug batches and stays on raw wgpu, so both arms are timed the same way.
//! - host time: the wall time of `submit_batch(..).wait()` plus taking the reports, through GUST, for the debug
//!   kernel and for the plain one. The difference of the two is what the debug buffer costs the host per call (lease,
//!   header write, copy, map, read and decode), and it is read at 256 elements so that the kernel is not the point. A
//!   second arm does the same through a prepared batch (`encode_prepared`, the caller's submission, a wait and the
//!   reports), printed as the "prepared" rows.
//!
//! `debug_cost log` (m14.g4log2c, kill rule 2 of `gpu_log!`, D369; run it with `GUST_DEBUG=1` only) measures
//! the log arms instead of the rows above: (b) is `update` (checks that never fire), (c) is `update_log` (the same body and
//! one `gpu_log!` per element, one cursor), and the guard is `update_rare` (the same body and a log that one invocation in
//! 64 reaches). It prints the ratios of (c) and of the guard to (b) at 2^20 elements (kernel time, one dispatch and a
//! batch of eight), the verdict of the rule, and the host time of each arm against `update_plain` at 256 and 2^20
//! elements, whose difference at 256 is the read cost of a log frame. The arm (c2) is not built.
//!
//! The program asserts no time. It prints the adapter and the backend, and asserts that every output of the debug kernel equals
//! the plain kernel's, and that no assert fired in any run.

use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use gust::batch::{Batch, D1, FrameTiming, Stage};
use gust::{Access, KernelDescriptor, ParameterKind, gpu_batch, gpu_task};
use gust_wgpu::wgpu;
use gust_wgpu::{
    BufferBinding, BufferDispatch, GpuBuffer, GpuBufferAccess, HeadlessDevice, PreparedBatch,
};

#[gust::gpu_module]
mod agents {
    #[derive(Debug, PartialEq)]
    pub struct Agent {
        pub x: f32,
        pub y: f32,
        pub vx: f32,
        pub vy: f32,
        pub energy: f32,
        pub state: u32,
    }

    /// One agent update: nine indexed accesses (the neighbour's and six table reads through computed indices) and four
    /// divisions or remainders by a value that is not a literal, thirteen sites for the automatic checks of
    /// `GUST_DEBUG=1` (m14.g3fault), and a few dozen arithmetic operations. It has no `gpu_assert!`.
    #[kernel(workgroup_size(256, 1, 1))]
    pub fn update(
        id: SV_DispatchThreadID,
        input: StructuredBuffer<Agent>,
        cells: StructuredBuffer<u32>,
        mut out: RWStructuredBuffer<Agent>,
    ) {
        let i = id.x;
        if i < out.len() {
            let a = input[i];
            let m = cells.len();
            let j = (a.state ^ (i * 2654435761u32)) % m;
            let c1 = cells[j];
            let k = (j + c1 * 7u32 + 13u32) & (m - 1u32);
            let c2 = cells[k];
            let l = (k * 3u32 + c2) & (m - 1u32);
            let c3 = cells[l];
            let n = (l + c3 * 5u32 + 1u32) & (m - 1u32);
            let c4 = cells[n];
            let p = (n * 11u32 + c4) & (m - 1u32);
            let c5 = cells[p];
            let r = (p + c5 * 3u32 + i) & (m - 1u32);
            let c6 = cells[r];
            let b = input[(i + 1u32) % out.len()];
            let q = (a.state >> 3u32) / c2;
            let q2 = (b.state >> 5u32) / c6;
            let w = (q & 255u32) as f32 * 0.00390625;
            let ax = (w - 0.5) * 0.2 + c1 as f32 * 0.001;
            let ay = (0.5 - w) * 0.15 - c3 as f32 * 0.0005;
            let vx = (a.vx + ax * 0.016) * 0.999;
            let vy = (a.vy + ay * 0.016) * 0.999;
            let speed2 = vx * vx + vy * vy;
            let drag = 1.0 - speed2 * 0.01;
            let nvx = vx * drag;
            let nvy = vy * drag;
            let speed = speed2.sqrt();
            out[i] = Agent {
                x: a.x + nvx * 0.016,
                y: a.y + nvy * 0.016,
                vx: nvx,
                vy: nvy,
                energy: a.energy * 0.9995
                    + speed * 0.0005
                    + w * 0.001
                    + (q2 & 15u32) as f32 * 0.00001,
                state: (a.state * 1664525u32 + 1013904223u32) ^ (q << 5u32) ^ (c4 + c5),
            };
        }
    }

    /// The same body with `debug = "off"`: the reference without any check, with the switch on or off.
    #[kernel(workgroup_size(256, 1, 1), debug = "off")]
    pub fn update_plain(
        id: SV_DispatchThreadID,
        input: StructuredBuffer<Agent>,
        cells: StructuredBuffer<u32>,
        mut out: RWStructuredBuffer<Agent>,
    ) {
        let i = id.x;
        if i < out.len() {
            let a = input[i];
            let m = cells.len();
            let j = (a.state ^ (i * 2654435761u32)) % m;
            let c1 = cells[j];
            let k = (j + c1 * 7u32 + 13u32) & (m - 1u32);
            let c2 = cells[k];
            let l = (k * 3u32 + c2) & (m - 1u32);
            let c3 = cells[l];
            let n = (l + c3 * 5u32 + 1u32) & (m - 1u32);
            let c4 = cells[n];
            let p = (n * 11u32 + c4) & (m - 1u32);
            let c5 = cells[p];
            let r = (p + c5 * 3u32 + i) & (m - 1u32);
            let c6 = cells[r];
            let b = input[(i + 1u32) % out.len()];
            let q = (a.state >> 3u32) / c2;
            let q2 = (b.state >> 5u32) / c6;
            let w = (q & 255u32) as f32 * 0.00390625;
            let ax = (w - 0.5) * 0.2 + c1 as f32 * 0.001;
            let ay = (0.5 - w) * 0.15 - c3 as f32 * 0.0005;
            let vx = (a.vx + ax * 0.016) * 0.999;
            let vy = (a.vy + ay * 0.016) * 0.999;
            let speed2 = vx * vx + vy * vy;
            let drag = 1.0 - speed2 * 0.01;
            let nvx = vx * drag;
            let nvy = vy * drag;
            let speed = speed2.sqrt();
            out[i] = Agent {
                x: a.x + nvx * 0.016,
                y: a.y + nvy * 0.016,
                vx: nvx,
                vy: nvy,
                energy: a.energy * 0.9995
                    + speed * 0.0005
                    + w * 0.001
                    + (q2 & 15u32) as f32 * 0.00001,
                state: (a.state * 1664525u32 + 1013904223u32) ^ (q << 5u32) ^ (c4 + c5),
            };
        }
    }

    /// Arm (c) of kill rule 2 of m14.g4log: the body of `update` and one `gpu_log!` per element, so one atomic add on one
    /// log cursor from every invocation. With the switch off it is `update` (the log emits nothing).
    #[kernel(workgroup_size(256, 1, 1))]
    pub fn update_log(
        id: SV_DispatchThreadID,
        input: StructuredBuffer<Agent>,
        cells: StructuredBuffer<u32>,
        mut out: RWStructuredBuffer<Agent>,
    ) {
        let i = id.x;
        if i < out.len() {
            gpu_log!("agent {u}", i);
            let a = input[i];
            let m = cells.len();
            let j = (a.state ^ (i * 2654435761u32)) % m;
            let c1 = cells[j];
            let k = (j + c1 * 7u32 + 13u32) & (m - 1u32);
            let c2 = cells[k];
            let l = (k * 3u32 + c2) & (m - 1u32);
            let c3 = cells[l];
            let n = (l + c3 * 5u32 + 1u32) & (m - 1u32);
            let c4 = cells[n];
            let p = (n * 11u32 + c4) & (m - 1u32);
            let c5 = cells[p];
            let r = (p + c5 * 3u32 + i) & (m - 1u32);
            let c6 = cells[r];
            let b = input[(i + 1u32) % out.len()];
            let q = (a.state >> 3u32) / c2;
            let q2 = (b.state >> 5u32) / c6;
            let w = (q & 255u32) as f32 * 0.00390625;
            let ax = (w - 0.5) * 0.2 + c1 as f32 * 0.001;
            let ay = (0.5 - w) * 0.15 - c3 as f32 * 0.0005;
            let vx = (a.vx + ax * 0.016) * 0.999;
            let vy = (a.vy + ay * 0.016) * 0.999;
            let speed2 = vx * vx + vy * vy;
            let drag = 1.0 - speed2 * 0.01;
            let nvx = vx * drag;
            let nvy = vy * drag;
            let speed = speed2.sqrt();
            out[i] = Agent {
                x: a.x + nvx * 0.016,
                y: a.y + nvy * 0.016,
                vx: nvx,
                vy: nvy,
                energy: a.energy * 0.9995
                    + speed * 0.0005
                    + w * 0.001
                    + (q2 & 15u32) as f32 * 0.00001,
                state: (a.state * 1664525u32 + 1013904223u32) ^ (q << 5u32) ^ (c4 + c5),
            };
        }
    }

    /// The guard of the design (not D240's, D369): the body of `update` with its thirteen automatic sites and a log site that one
    /// invocation in 64 reaches.
    #[kernel(workgroup_size(256, 1, 1))]
    pub fn update_rare(
        id: SV_DispatchThreadID,
        input: StructuredBuffer<Agent>,
        cells: StructuredBuffer<u32>,
        mut out: RWStructuredBuffer<Agent>,
    ) {
        let i = id.x;
        if i < out.len() {
            if (i & 63u32) == 0u32 {
                gpu_log!("agent {u}", i);
            }
            let a = input[i];
            let m = cells.len();
            let j = (a.state ^ (i * 2654435761u32)) % m;
            let c1 = cells[j];
            let k = (j + c1 * 7u32 + 13u32) & (m - 1u32);
            let c2 = cells[k];
            let l = (k * 3u32 + c2) & (m - 1u32);
            let c3 = cells[l];
            let n = (l + c3 * 5u32 + 1u32) & (m - 1u32);
            let c4 = cells[n];
            let p = (n * 11u32 + c4) & (m - 1u32);
            let c5 = cells[p];
            let r = (p + c5 * 3u32 + i) & (m - 1u32);
            let c6 = cells[r];
            let b = input[(i + 1u32) % out.len()];
            let q = (a.state >> 3u32) / c2;
            let q2 = (b.state >> 5u32) / c6;
            let w = (q & 255u32) as f32 * 0.00390625;
            let ax = (w - 0.5) * 0.2 + c1 as f32 * 0.001;
            let ay = (0.5 - w) * 0.15 - c3 as f32 * 0.0005;
            let vx = (a.vx + ax * 0.016) * 0.999;
            let vy = (a.vy + ay * 0.016) * 0.999;
            let speed2 = vx * vx + vy * vy;
            let drag = 1.0 - speed2 * 0.01;
            let nvx = vx * drag;
            let nvy = vy * drag;
            let speed = speed2.sqrt();
            out[i] = Agent {
                x: a.x + nvx * 0.016,
                y: a.y + nvy * 0.016,
                vx: nvx,
                vy: nvy,
                energy: a.energy * 0.9995
                    + speed * 0.0005
                    + w * 0.001
                    + (q2 & 15u32) as f32 * 0.00001,
                state: (a.state * 1664525u32 + 1013904223u32) ^ (q << 5u32) ^ (c4 + c5),
            };
        }
    }

    // --- m14.helpers1 (spike S1): the divisions in helpers, a method, a closure and a helper called by a helper ---

    /// The leaf of a helper called by a helper: one division site.
    fn reduce(a: u32, m: u32) -> u32 {
        a % m
    }

    /// A helper called by a helper: its own site is the leaf's.
    fn rem_by(a: u32, m: u32) -> u32 {
        reduce(a, m)
    }

    /// A free helper with its own site.
    fn next_idx(i: u32, n: u32) -> u32 {
        (i + 1u32) % n
    }

    impl Agent {
        /// A method with a site.
        fn pick(&self, d: u32) -> u32 {
            (self.state >> 3u32) / d
        }
    }

    /// The body of `update` with its four divisions moved out of the kernel: a helper called by a helper (`rem_by`), a
    /// free helper (`next_idx`), a method (`Agent::pick`) and a closure (`div5`). Thirteen sites as before, nine in the
    /// body and four in helper code. It has no `gpu_assert!`.
    #[kernel(workgroup_size(256, 1, 1))]
    pub fn update_h(
        id: SV_DispatchThreadID,
        input: StructuredBuffer<Agent>,
        cells: StructuredBuffer<u32>,
        mut out: RWStructuredBuffer<Agent>,
    ) {
        let div5 = |s: u32, d: u32| -> u32 { (s >> 5u32) / d };
        let i = id.x;
        if i < out.len() {
            let a = input[i];
            let m = cells.len();
            let j = rem_by(a.state ^ (i * 2654435761u32), m);
            let c1 = cells[j];
            let k = (j + c1 * 7u32 + 13u32) & (m - 1u32);
            let c2 = cells[k];
            let l = (k * 3u32 + c2) & (m - 1u32);
            let c3 = cells[l];
            let n = (l + c3 * 5u32 + 1u32) & (m - 1u32);
            let c4 = cells[n];
            let p = (n * 11u32 + c4) & (m - 1u32);
            let c5 = cells[p];
            let r = (p + c5 * 3u32 + i) & (m - 1u32);
            let c6 = cells[r];
            let b = input[next_idx(i, out.len())];
            let q = a.pick(c2);
            let q2 = div5(b.state, c6);
            let w = (q & 255u32) as f32 * 0.00390625;
            let ax = (w - 0.5) * 0.2 + c1 as f32 * 0.001;
            let ay = (0.5 - w) * 0.15 - c3 as f32 * 0.0005;
            let vx = (a.vx + ax * 0.016) * 0.999;
            let vy = (a.vy + ay * 0.016) * 0.999;
            let speed2 = vx * vx + vy * vy;
            let drag = 1.0 - speed2 * 0.01;
            let nvx = vx * drag;
            let nvy = vy * drag;
            let speed = speed2.sqrt();
            out[i] = Agent {
                x: a.x + nvx * 0.016,
                y: a.y + nvy * 0.016,
                vx: nvx,
                vy: nvy,
                energy: a.energy * 0.9995
                    + speed * 0.0005
                    + w * 0.001
                    + (q2 & 15u32) as f32 * 0.00001,
                state: (a.state * 1664525u32 + 1013904223u32) ^ (q << 5u32) ^ (c4 + c5),
            };
        }
    }

    /// `update_h` with `debug = "off"`: the reference without any check, with the switch on or off.
    #[kernel(workgroup_size(256, 1, 1), debug = "off")]
    pub fn update_h_plain(
        id: SV_DispatchThreadID,
        input: StructuredBuffer<Agent>,
        cells: StructuredBuffer<u32>,
        mut out: RWStructuredBuffer<Agent>,
    ) {
        let div5 = |s: u32, d: u32| -> u32 { (s >> 5u32) / d };
        let i = id.x;
        if i < out.len() {
            let a = input[i];
            let m = cells.len();
            let j = rem_by(a.state ^ (i * 2654435761u32), m);
            let c1 = cells[j];
            let k = (j + c1 * 7u32 + 13u32) & (m - 1u32);
            let c2 = cells[k];
            let l = (k * 3u32 + c2) & (m - 1u32);
            let c3 = cells[l];
            let n = (l + c3 * 5u32 + 1u32) & (m - 1u32);
            let c4 = cells[n];
            let p = (n * 11u32 + c4) & (m - 1u32);
            let c5 = cells[p];
            let r = (p + c5 * 3u32 + i) & (m - 1u32);
            let c6 = cells[r];
            let b = input[next_idx(i, out.len())];
            let q = a.pick(c2);
            let q2 = div5(b.state, c6);
            let w = (q & 255u32) as f32 * 0.00390625;
            let ax = (w - 0.5) * 0.2 + c1 as f32 * 0.001;
            let ay = (0.5 - w) * 0.15 - c3 as f32 * 0.0005;
            let vx = (a.vx + ax * 0.016) * 0.999;
            let vy = (a.vy + ay * 0.016) * 0.999;
            let speed2 = vx * vx + vy * vy;
            let drag = 1.0 - speed2 * 0.01;
            let nvx = vx * drag;
            let nvy = vy * drag;
            let speed = speed2.sqrt();
            out[i] = Agent {
                x: a.x + nvx * 0.016,
                y: a.y + nvy * 0.016,
                vx: nvx,
                vy: nvy,
                energy: a.energy * 0.9995
                    + speed * 0.0005
                    + w * 0.001
                    + (q2 & 15u32) as f32 * 0.00001,
                state: (a.state * 1664525u32 + 1013904223u32) ^ (q << 5u32) ^ (c4 + c5),
            };
        }
    }

    /// The deepest level of the chain of `update_deep`: one division site.
    fn lvl3(a: u32, d: u32) -> u32 {
        (a ^ 40503u32) / d
    }

    /// The middle level: its own division and the next level's.
    fn lvl2(a: u32, d: u32) -> u32 {
        lvl3(a + 3u32, d + 1u32) + a / d
    }

    /// The top level: its own division and the chain below.
    fn lvl1(a: u32, d: u32) -> u32 {
        lvl2(a * 5u32 + 1u32, d + 2u32) + a / d
    }

    /// A loop of eight trips over a helper chain three deep, one division per level: twenty-four helper divisions per
    /// invocation against one indexed read and one write (kill rule 4: its number goes to the proxy; it is no kill). No
    /// `gpu_assert!`.
    #[kernel(workgroup_size(256, 1, 1))]
    pub fn update_deep(
        id: SV_DispatchThreadID,
        input: StructuredBuffer<Agent>,
        cells: StructuredBuffer<u32>,
        mut out: RWStructuredBuffer<Agent>,
    ) {
        let i = id.x;
        if i < out.len() {
            let a = input[i];
            let c = cells[i & (cells.len() - 1u32)];
            let mut acc = 0u32;
            for t in 0u32..8u32 {
                acc ^= lvl1(a.state + t, c + t);
            }
            out[i] = Agent {
                x: a.x,
                y: a.y,
                vx: a.vx,
                vy: a.vy,
                energy: a.energy,
                state: acc,
            };
        }
    }

    /// `update_deep` with `debug = "off"`.
    #[kernel(workgroup_size(256, 1, 1), debug = "off")]
    pub fn update_deep_plain(
        id: SV_DispatchThreadID,
        input: StructuredBuffer<Agent>,
        cells: StructuredBuffer<u32>,
        mut out: RWStructuredBuffer<Agent>,
    ) {
        let i = id.x;
        if i < out.len() {
            let a = input[i];
            let c = cells[i & (cells.len() - 1u32)];
            let mut acc = 0u32;
            for t in 0u32..8u32 {
                acc ^= lvl1(a.state + t, c + t);
            }
            out[i] = Agent {
                x: a.x,
                y: a.y,
                vx: a.vx,
                vy: a.vy,
                energy: a.energy,
                state: acc,
            };
        }
    }
}

use agents::Agent;

/// Element counts: 256 is the host-cost point, the other two are the kernel-time points.
const SIZES: [usize; 3] = [256, 1 << 16, 1 << 20];
/// The lookup table: a power of two, every entry between 1 and 97, so no assert can fire.
const CELLS: usize = 4096;
const WARM_UP: usize = 5;
const TIMED: usize = 20;
const REPEATS: usize = 3;
/// Dispatches of the batch arm.
const BATCH: usize = 8;
/// Untimed dispatches at the largest size before anything is measured, so the clocks have left idle.
const CLOCK_RAMP: usize = 300;

fn lcg(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *state
}

fn make_agents(count: usize) -> Vec<Agent> {
    let mut state = 12_345u32;
    let unit = |word: u32| (word >> 8) as f32 / 16_777_216.0;
    (0..count)
        .map(|_| {
            let (x, y) = (unit(lcg(&mut state)) * 100.0, unit(lcg(&mut state)) * 100.0);
            let (vx, vy) = (unit(lcg(&mut state)) - 0.5, unit(lcg(&mut state)) - 0.5);
            Agent {
                x,
                y,
                vx,
                vy,
                energy: 1.0,
                state: lcg(&mut state),
            }
        })
        .collect()
}

fn make_cells() -> Vec<u32> {
    let mut state = 777u32;
    (0..CELLS)
        .map(|_| 1 + (lcg(&mut state) >> 16) % 97)
        .collect()
}

fn fnv(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

// --- statistics ---

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let middle = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[middle]
    } else {
        (sorted[middle - 1] + sorted[middle]) / 2.0
    }
}

/// The nearest-rank 90th percentile.
fn p90(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[(sorted.len() * 9).div_ceil(10) - 1]
}

/// The samples of one arm, in microseconds, one vector per repeat.
struct Series(Vec<Vec<f64>>);

impl Series {
    fn repeat_medians(&self) -> Vec<f64> {
        self.0.iter().map(|repeat| median(repeat)).collect()
    }

    /// The median of the repeats' medians.
    fn median(&self) -> f64 {
        median(&self.repeat_medians())
    }

    /// The 90th percentile of all samples of all repeats.
    fn p90(&self) -> f64 {
        p90(&self.0.concat())
    }

    /// The smallest and the largest repeat median.
    fn spread(&self) -> (f64, f64) {
        let medians = self.repeat_medians();
        (
            medians.iter().copied().fold(f64::INFINITY, f64::min),
            medians.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        )
    }
}

/// Samples two arms in turns, `REPEATS` times: each repeat runs `WARM_UP` rounds of both, then `TIMED` rounds in which
/// the order of the two alternates.
fn paired(mut first: impl FnMut() -> f64, mut second: impl FnMut() -> f64) -> (Series, Series) {
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for _ in 0..REPEATS {
        for _ in 0..WARM_UP {
            first();
            second();
        }
        let (mut ra, mut rb) = (Vec::new(), Vec::new());
        for round in 0..TIMED {
            if round % 2 == 0 {
                ra.push(first());
                rb.push(second());
            } else {
                rb.push(second());
                ra.push(first());
            }
        }
        a.push(ra);
        b.push(rb);
    }
    (Series(a), Series(b))
}

fn line(label: &str, series: &Series) {
    let (low, high) = series.spread();
    println!(
        "{label:<40} median {:>10.2} us   p90 {:>10.2} us   repeat medians {low:.2} .. {high:.2}",
        series.median(),
        series.p90()
    );
}

// --- raw wgpu, for the kernel time ---

struct Stamps {
    query: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
    period: f64,
}

impl Stamps {
    fn new(device: &HeadlessDevice) -> Option<Self> {
        if !device.supports_gpu_timestamps() {
            return None;
        }
        let gpu = device.wgpu_device();
        Some(Self {
            query: gpu.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("ds3 stamps"),
                ty: wgpu::QueryType::Timestamp,
                count: 2,
            }),
            resolve: gpu.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ds3 resolve"),
                size: 16,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            readback: gpu.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ds3 readback"),
                size: 16,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            period: f64::from(device.wgpu_queue().get_timestamp_period()),
        })
    }
}

/// A raw wgpu pipeline and bind group of one kernel, built from the WGSL GUST compiles for it.
struct RawKernel {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    groups: u32,
}

fn raw_kernel(
    device: &HeadlessDevice,
    kernel: &KernelDescriptor,
    buffers: &[&wgpu::Buffer],
    invocations: u32,
) -> RawKernel {
    raw_kernels(device, kernel, &[buffers.to_vec()], invocations)
        .pop()
        .expect("one set of buffers, one kernel")
}

/// One pipeline of `kernel` and one bind group for each set of buffers: the kernels of a batch that share the program
/// and differ in their buffers (the log arms give each dispatch a debug buffer of its own, as GUST's leases do).
fn raw_kernels(
    device: &HeadlessDevice,
    kernel: &KernelDescriptor,
    sets: &[Vec<&wgpu::Buffer>],
    invocations: u32,
) -> Vec<RawKernel> {
    let compile_started = Instant::now();
    let compiled =
        gust::reflect::compile_reflected(kernel, gust::slang::Target::Wgsl).expect("compile");
    let wgsl = std::str::from_utf8(&compiled.artifact)
        .expect("utf-8 WGSL")
        .to_owned();
    // The slangc time and the WGSL size of the kernel (m14.helpers1), for the build against build comparison.
    println!(
        "compile {}: slangc and reflection {:.0} ms, {} bytes of WGSL",
        kernel.entry_point,
        compile_started.elapsed().as_secs_f64() * 1e3,
        wgsl.len()
    );
    println!("wgsl {}: {:016x}", kernel.entry_point, fnv(&wgsl));
    if let Some(dir) = std::env::var_os("GUST_COST_WGSL_DIR") {
        let path = std::path::Path::new(&dir).join(format!("{}.wgsl", kernel.entry_point));
        std::fs::write(path, &wgsl).expect("write the WGSL text");
    }
    let gpu = device.wgpu_device();
    let params: Vec<_> = kernel
        .parameters
        .iter()
        .filter(|parameter| parameter.binding.is_some())
        .collect();
    for buffers in sets {
        assert_eq!(params.len(), buffers.len(), "one buffer per binding");
    }
    let layout_entries: Vec<wgpu::BindGroupLayoutEntry> = params
        .iter()
        .map(|parameter| wgpu::BindGroupLayoutEntry {
            binding: parameter.binding.unwrap().binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                // The extent record of a `par_for!` kernel is a uniform (m15.dbg1a, spike S1g); every other binding of
                // the kernels here is a storage buffer.
                ty: match parameter.kind {
                    ParameterKind::Uniform => wgpu::BufferBindingType::Uniform,
                    _ => wgpu::BufferBindingType::Storage {
                        read_only: parameter.access == Access::ReadOnly,
                    },
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        })
        .collect();
    let bind_group_layout = gpu.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ds3 layout"),
        entries: &layout_entries,
    });
    let pipeline_layout = gpu.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("ds3 pipeline layout"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });
    let module = gpu.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ds3 shader"),
        source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Owned(wgsl)),
    });
    let pipeline = gpu.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("ds3 pipeline"),
        layout: Some(&pipeline_layout),
        module: &module,
        entry_point: Some(kernel.entry_point),
        compilation_options: Default::default(),
        cache: None,
    });
    sets.iter()
        .map(|buffers| {
            let entries: Vec<wgpu::BindGroupEntry> = params
                .iter()
                .zip(buffers)
                .map(|(parameter, buffer)| wgpu::BindGroupEntry {
                    binding: parameter.binding.unwrap().binding,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            let bind_group = gpu.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ds3 bind group"),
                layout: &bind_group_layout,
                entries: &entries,
            });
            RawKernel {
                pipeline: pipeline.clone(),
                bind_group,
                groups: invocations.div_ceil(kernel.workgroup_size[0]),
            }
        })
        .collect()
}

/// One submission of `dispatches` dispatches of `kernel` in one compute pass, and its time in microseconds: the
/// hardware timestamps from the start of the pass to its end, or the host wall time of the submission and its wait
/// when the device has no timestamp queries.
fn run_raw(
    device: &HeadlessDevice,
    stamps: Option<&Stamps>,
    kernel: &RawKernel,
    dispatches: usize,
) -> f64 {
    let started = Instant::now();
    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("ds3 pass"),
            timestamp_writes: stamps.map(|stamps| wgpu::ComputePassTimestampWrites {
                query_set: &stamps.query,
                beginning_of_pass_write_index: Some(0),
                end_of_pass_write_index: Some(1),
            }),
        });
        pass.set_pipeline(&kernel.pipeline);
        pass.set_bind_group(0, &kernel.bind_group, &[]);
        for _ in 0..dispatches {
            pass.dispatch_workgroups(kernel.groups, 1, 1);
        }
    }
    finish_raw(device, stamps, encoder, started)
}

/// One submission of the dispatches of `kernels` in one compute pass (each with its own bind group), as [`run_raw`] times
/// it. Before the submission each buffer of `resets` gets the header of a log lease (the cursors back to zero), written
/// through the queue, so it is ordered before the pass and outside its timestamps.
fn run_raw_set(
    device: &HeadlessDevice,
    stamps: Option<&Stamps>,
    kernels: &[RawKernel],
    resets: &[&wgpu::Buffer],
) -> f64 {
    let started = Instant::now();
    let header: Vec<u8> = gust::debug::header_with_logs()
        .iter()
        .flat_map(|word| word.to_ne_bytes())
        .collect();
    for buffer in resets {
        device.wgpu_queue().write_buffer(buffer, 0, &header);
    }
    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("ds3 log pass"),
            timestamp_writes: stamps.map(|stamps| wgpu::ComputePassTimestampWrites {
                query_set: &stamps.query,
                beginning_of_pass_write_index: Some(0),
                end_of_pass_write_index: Some(1),
            }),
        });
        for kernel in kernels {
            pass.set_pipeline(&kernel.pipeline);
            pass.set_bind_group(0, &kernel.bind_group, &[]);
            pass.dispatch_workgroups(kernel.groups, 1, 1);
        }
    }
    finish_raw(device, stamps, encoder, started)
}

/// Resolves the timestamps of a finished pass, submits it and returns its time in microseconds.
fn finish_raw(
    device: &HeadlessDevice,
    stamps: Option<&Stamps>,
    mut encoder: wgpu::CommandEncoder,
    started: Instant,
) -> f64 {
    if let Some(stamps) = stamps {
        encoder.resolve_query_set(&stamps.query, 0..2, &stamps.resolve, 0);
        encoder.copy_buffer_to_buffer(&stamps.resolve, 0, &stamps.readback, 0, 16);
    }
    let submission = device.wgpu_queue().submit([encoder.finish()]);
    let Some(stamps) = stamps else {
        wait_raw(device, submission);
        return started.elapsed().as_secs_f64() * 1e6;
    };
    let (sender, receiver) = mpsc::channel();
    stamps
        .readback
        .map_async(wgpu::MapMode::Read, .., move |result| {
            let _ = sender.send(result.map_err(|error| error.to_string()));
        });
    wait_raw(device, submission);
    receiver
        .recv_timeout(Duration::from_secs(30))
        .expect("the timestamp mapping completes")
        .expect("the timestamp mapping succeeds");
    let view = stamps.readback.get_mapped_range(..).expect("mapped range");
    let begin = u64::from_ne_bytes(view[0..8].try_into().expect("eight bytes"));
    let end = u64::from_ne_bytes(view[8..16].try_into().expect("eight bytes"));
    drop(view);
    stamps.readback.unmap();
    end.wrapping_sub(begin) as f64 * stamps.period / 1e3
}

fn wait_raw(device: &HeadlessDevice, submission: wgpu::SubmissionIndex) {
    device
        .wgpu_device()
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: None,
        })
        .expect("poll");
}

// --- the rig of one size ---

struct Rig {
    n: usize,
    input: GpuBuffer<Agent>,
    cells: GpuBuffer<u32>,
    out_debug: GpuBuffer<Agent>,
    out_plain: GpuBuffer<Agent>,
    /// The debug buffer of the raw runs of the debug kernel (the GUST runs lease their own).
    debug: GpuBuffer<u32>,
}

impl Rig {
    fn new(device: &HeadlessDevice, n: usize) -> Self {
        let agents = make_agents(n);
        Self {
            n,
            input: device.create_typed_buffer("ds3 input", &agents, GpuBufferAccess::ReadOnly),
            cells: device.create_typed_buffer(
                "ds3 cells",
                &make_cells(),
                GpuBufferAccess::ReadOnly,
            ),
            out_debug: device.create_typed_buffer(
                "ds3 out debug",
                &agents,
                GpuBufferAccess::ReadWrite,
            ),
            out_plain: device.create_typed_buffer(
                "ds3 out plain",
                &agents,
                GpuBufferAccess::ReadWrite,
            ),
            debug: device.create_typed_buffer(
                "ds3 raw debug",
                &gust::debug::initial_words(),
                GpuBufferAccess::ReadWrite,
            ),
        }
    }

    fn raw_debug(
        &self,
        device: &HeadlessDevice,
        descriptor: &KernelDescriptor,
        debug_build: bool,
    ) -> RawKernel {
        let mut buffers = vec![
            self.input.as_wgpu_buffer(),
            self.cells.as_wgpu_buffer(),
            self.out_debug.as_wgpu_buffer(),
        ];
        // A kernel that is a debug kernel in this build has the hidden buffer last (the build says so: its descriptor
        // carries the debug facts).
        if debug_build && descriptor.debug.is_some() {
            buffers.push(self.debug.as_wgpu_buffer());
        }
        raw_kernel(device, descriptor, &buffers, self.n as u32)
    }

    fn raw_plain(&self, device: &HeadlessDevice, descriptor: &KernelDescriptor) -> RawKernel {
        raw_kernel(
            device,
            descriptor,
            &[
                self.input.as_wgpu_buffer(),
                self.cells.as_wgpu_buffer(),
                self.out_plain.as_wgpu_buffer(),
            ],
            self.n as u32,
        )
    }
}

/// The wall time of one GUST batch and the taking of its reports, in microseconds. The reports are checked outside the
/// clock: one clean report per dispatch of a debug kernel, none for a plain one.
fn gust_wall(
    device: &HeadlessDevice,
    dispatches: &[BufferDispatch<'_>],
    debug_kernel: bool,
) -> f64 {
    let started = Instant::now();
    device
        .submit_batch(dispatches)
        .expect("batch")
        .wait()
        .expect("wait");
    let reports = device.take_debug_reports();
    let microseconds = started.elapsed().as_secs_f64() * 1e6;
    if debug_kernel {
        assert_eq!(reports.len(), dispatches.len(), "one report per dispatch");
        assert!(
            reports.iter().all(gust::debug::DebugReport::is_clean),
            "an assert fired: {reports:?}"
        );
    } else {
        assert!(reports.is_empty(), "a plain kernel reports nothing");
    }
    microseconds
}

/// The wall time of one frame of a prepared batch in microseconds: `encode_prepared` into an encoder of its own, the
/// queue submission, and the job's `wait` (which reads the debug buffers of a debug batch), with the taking of the
/// reports. The reports are checked outside the clock as in [`gust_wall`].
fn prepared_wall(device: &HeadlessDevice, batch: &PreparedBatch, debug_kernel: bool) -> f64 {
    let started = Instant::now();
    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let job = device.encode_prepared(&mut encoder, batch).expect("encode");
    let index = device.wgpu_queue().submit([encoder.finish()]);
    job.submitted(&index).wait().expect("wait");
    let reports = device.take_debug_reports();
    let microseconds = started.elapsed().as_secs_f64() * 1e6;
    if debug_kernel {
        assert!(!reports.is_empty(), "a report per debug dispatch");
        assert!(
            reports.iter().all(gust::debug::DebugReport::is_clean),
            "an assert fired: {reports:?}"
        );
    } else {
        assert!(reports.is_empty(), "a plain kernel reports nothing");
    }
    microseconds
}

/// The stages of one batch of one dispatch through `encode_batch`, in microseconds: encode (lease, header write,
/// recording), submit (queue submit and `submitted`, which only makes the job), the raw wait for the submission, and
/// the job's `wait` after it (map, poll and decode for a debug kernel). The reports are checked outside the clock.
fn staged_wall(
    device: &HeadlessDevice,
    dispatch: BufferDispatch<'_>,
    debug_kernel: bool,
) -> [f64; 4] {
    let started = Instant::now();
    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let job = device
        .encode_batch(&mut encoder, &[dispatch])
        .expect("encode");
    let encoded = Instant::now();
    let index = device.wgpu_queue().submit([encoder.finish()]);
    let job = job.submitted(&index);
    let submitted = Instant::now();
    wait_raw(device, index);
    let waited = Instant::now();
    job.wait().expect("wait");
    let done = Instant::now();
    let reports = device.take_debug_reports();
    assert_eq!(reports.len(), usize::from(debug_kernel));
    assert!(reports.iter().all(gust::debug::DebugReport::is_clean));
    let span = |from: Instant, to: Instant| to.duration_since(from).as_secs_f64() * 1e6;
    [
        span(started, encoded),
        span(encoded, submitted),
        span(submitted, waited),
        span(waited, done),
    ]
}

fn median_of(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// Prints the median of each stage of a batch of one, debug kernel against plain kernel, over the same sampling as
/// the wall rows (warm-up, then timed rounds of the three repeats pooled; the two arms alternate in order).
fn staged_rows(
    device: &HeadlessDevice,
    n: usize,
    debug: BufferDispatch<'_>,
    plain: BufferDispatch<'_>,
    debug_kernel: bool,
) {
    let mut stages = [Vec::new(), Vec::new()];
    for round in 0..WARM_UP + TIMED * REPEATS {
        let order = if round % 2 == 0 { [0, 1] } else { [1, 0] };
        for arm in order {
            let sample = if arm == 0 {
                staged_wall(device, debug, debug_kernel)
            } else {
                staged_wall(device, plain, false)
            };
            if round >= WARM_UP {
                stages[arm].push(sample);
            }
        }
    }
    let names = ["encode", "submit", "raw wait", "job wait"];
    let mut total = [0.0; 2];
    for (stage, name) in names.iter().enumerate() {
        let medians: Vec<f64> = stages
            .iter()
            .map(|samples| {
                median_of(
                    &mut samples
                        .iter()
                        .map(|sample| sample[stage])
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        total[0] += medians[0];
        total[1] += medians[1];
        println!(
            "stage n={n} batch of 1, {name:<8}: update {:8.2} us, update_plain {:8.2} us, difference {:8.2} us",
            medians[0],
            medians[1],
            medians[0] - medians[1]
        );
    }
    println!(
        "stage n={n} batch of 1, sum of stage medians: update {:.2} us, update_plain {:.2} us, difference {:.2} us",
        total[0],
        total[1],
        total[0] - total[1]
    );
}

// --- the log arms of kill rule 2 (m14.g4log2c) ---

/// The buffers the log arms add to a [`Rig`]: an output for each log kernel and, for the raw runs, one log-sized debug
/// buffer per dispatch of the widest batch (a GUST lease gives each dispatch its own, so each dispatch fills its own 4096
/// records).
struct LogRig {
    out_log: GpuBuffer<Agent>,
    out_rare: GpuBuffer<Agent>,
    debug_log: Vec<GpuBuffer<u32>>,
    debug_rare: Vec<GpuBuffer<u32>>,
}

impl LogRig {
    fn new(device: &HeadlessDevice, n: usize) -> Self {
        let agents = make_agents(n);
        let words = gust::debug::initial_words_with_logs();
        let debugs = |label: &str| -> Vec<GpuBuffer<u32>> {
            (0..BATCH)
                .map(|_| device.create_typed_buffer(label, &words, GpuBufferAccess::ReadWrite))
                .collect()
        };
        Self {
            out_log: device.create_typed_buffer("ds3 out log", &agents, GpuBufferAccess::ReadWrite),
            out_rare: device.create_typed_buffer(
                "ds3 out rare",
                &agents,
                GpuBufferAccess::ReadWrite,
            ),
            debug_log: debugs("ds3 raw log debug"),
            debug_rare: debugs("ds3 raw rare debug"),
        }
    }
}

/// The raw kernels of a log arm, one per dispatch of a batch, each with its own debug buffer.
fn raw_log_arm(
    device: &HeadlessDevice,
    rig: &Rig,
    descriptor: &KernelDescriptor,
    out: &GpuBuffer<Agent>,
    debugs: &[GpuBuffer<u32>],
) -> Vec<RawKernel> {
    let sets: Vec<Vec<&wgpu::Buffer>> = debugs
        .iter()
        .map(|debug| {
            vec![
                rig.input.as_wgpu_buffer(),
                rig.cells.as_wgpu_buffer(),
                out.as_wgpu_buffer(),
                debug.as_wgpu_buffer(),
            ]
        })
        .collect();
    raw_kernels(device, descriptor, &sets, rig.n as u32)
}

/// What a raw run of a log kernel left in `debug`: decoded through `decode_with_logs`, no fault, `attempts` lines counted
/// and the first `LOG_CAPACITY` kept.
fn check_raw_log(
    device: &HeadlessDevice,
    descriptor: &KernelDescriptor,
    debug: &GpuBuffer<u32>,
    attempts: u32,
) {
    let words = device.read_typed_buffer(debug).expect("read");
    let report = gust::debug::decode_with_logs(
        "raw log",
        descriptor
            .debug
            .expect("a debug build carries its debug facts"),
        descriptor.debug_logs,
        &words,
    )
    .expect("the raw log buffer decodes");
    assert!(report.is_clean(), "the raw log buffer shows a fault");
    assert_eq!(report.log_attempts, attempts, "the log cursor");
    assert_eq!(
        report.logs.len(),
        attempts.min(gust::debug::LOG_CAPACITY) as usize,
        "the kept lines"
    );
}

/// One dispatch through GUST: a clean report with `attempts` lines counted and the first `LOG_CAPACITY` kept. Returns the
/// report's text for the first line, for the log.
fn check_gust_log(device: &HeadlessDevice, dispatch: BufferDispatch<'_>, attempts: u32) -> String {
    device
        .submit_batch(&[dispatch])
        .expect("batch")
        .wait()
        .expect("wait");
    let reports = device.take_debug_reports();
    assert_eq!(reports.len(), 1, "one report");
    let report = &reports[0];
    assert!(report.is_clean(), "a fault: {report}");
    assert_eq!(report.log_attempts, attempts, "the log cursor");
    assert_eq!(
        report.logs.len(),
        attempts.min(gust::debug::LOG_CAPACITY) as usize,
        "the kept lines"
    );
    report
        .logs
        .first()
        .map_or_else(|| "(no line)".to_owned(), ToString::to_string)
}

/// Prints the ratio of an arm to its base: the medians, the p90s and the range over the repeats.
fn compare(label: &str, base: &Series, arm: &Series) -> f64 {
    let ratio = arm.median() / base.median();
    let repeats: Vec<f64> = arm
        .repeat_medians()
        .iter()
        .zip(base.repeat_medians())
        .map(|(arm, base)| arm / base)
        .collect();
    println!(
        "    {label}: ratio of medians {ratio:.3}, of p90s {:.3}, per-repeat medians {:.3} .. {:.3}",
        arm.p90() / base.p90(),
        repeats.iter().copied().fold(f64::INFINITY, f64::min),
        repeats.iter().copied().fold(f64::NEG_INFINITY, f64::max)
    );
    ratio
}

/// `debug_cost log`: arms (b), (c) and the guard of kill rule 2 of m14.g4log (D369), at 2^20 elements for the
/// kernel time and at 256 and 2^20 for the host time. The kernel-time order is the registered one: (c) against (b) first,
/// then the guard. The host rows of the 256-element rig run before them (one rig after the other), so they precede (c).
/// (c2) is not built here.
fn log_main(device: &HeadlessDevice, debug_build: bool) {
    let log = &agents::update_log::DESCRIPTOR;
    let rare = &agents::update_rare::DESCRIPTOR;
    assert!(
        debug_build && !log.debug_logs.is_empty() && !rare.debug_logs.is_empty(),
        "the log arms need a build with GUST_DEBUG=1 (the logs emit nothing without it)"
    );
    println!(
        "sites: update {} automatic; update_log {} automatic and {} log; update_rare {} automatic and {} log",
        agents::update::DESCRIPTOR
            .debug
            .map_or(0, |facts| facts.sites.len()),
        log.debug.map_or(0, |facts| facts.sites.len()),
        log.debug_logs.len(),
        rare.debug.map_or(0, |facts| facts.sites.len()),
        rare.debug_logs.len()
    );
    println!(
        "lease of a log kernel: {} words ({} bytes); of a plain debug kernel: {} words ({} bytes)",
        gust::debug::LOG_BUFFER_WORDS,
        gust::debug::LOG_BUFFER_WORDS * 4,
        gust::debug::BUFFER_WORDS,
        gust::debug::BUFFER_WORDS * 4
    );
    let stamps = Stamps::new(device);
    println!(
        "kernel time: {}; {WARM_UP} warm-up and {TIMED} timed rounds, {REPEATS} repeats, the two arms of a pair in alternating order; batch arm = {BATCH} dispatches; each raw log dispatch has a debug buffer of its own, header rewritten before the submission",
        if stamps.is_some() {
            "hardware timestamps around one raw compute pass"
        } else {
            "host wall time of a raw submission and its wait (no timestamp queries)"
        }
    );
    let big = 1usize << 20;
    let rigs: Vec<Rig> = [256, big].iter().map(|&n| Rig::new(device, n)).collect();
    {
        let plain = rigs
            .last()
            .expect("a rig")
            .raw_plain(device, &agents::update_plain::DESCRIPTOR);
        for _ in 0..CLOCK_RAMP {
            run_raw(device, stamps.as_ref(), &plain, 1);
        }
    }
    for rig in &rigs {
        let n = rig.n;
        let extra = LogRig::new(device, n);
        let expect_log = n as u32;
        let expect_rare = (n / 64) as u32;
        let bind_debug = [
            BufferBinding::read_only(&rig.input),
            BufferBinding::read_only(&rig.cells).independent_length(),
            BufferBinding::read_write(&rig.out_debug),
        ];
        let bind_plain = [
            BufferBinding::read_only(&rig.input),
            BufferBinding::read_only(&rig.cells).independent_length(),
            BufferBinding::read_write(&rig.out_plain),
        ];
        let bind_log = [
            BufferBinding::read_only(&rig.input),
            BufferBinding::read_only(&rig.cells).independent_length(),
            BufferBinding::read_write(&extra.out_log),
        ];
        let bind_rare = [
            BufferBinding::read_only(&rig.input),
            BufferBinding::read_only(&rig.cells).independent_length(),
            BufferBinding::read_write(&extra.out_rare),
        ];
        let one_debug = BufferDispatch::new(&agents::update::DESCRIPTOR, n as u32, &bind_debug);
        let one_plain =
            BufferDispatch::new(&agents::update_plain::DESCRIPTOR, n as u32, &bind_plain);
        let one_log = BufferDispatch::new(log, n as u32, &bind_log);
        let one_rare = BufferDispatch::new(rare, n as u32, &bind_rare);

        // Exactness: the log kernels' outputs are the plain kernel's, through GUST and through raw wgpu; nothing faulted;
        // the cursors counted what they should and 4096 lines (or all of them) were kept.
        gust_wall(device, &[one_plain], false);
        gust_wall(device, &[one_debug], true);
        let reference = device.read_typed_buffer(&rig.out_plain).expect("read");
        assert!(
            reference != make_agents(n),
            "n = {n}: the kernel changed nothing"
        );
        let sample = check_gust_log(device, one_log, expect_log);
        check_gust_log(device, one_rare, expect_rare);
        println!(
            "\nn = {n}: through GUST update_log counted {expect_log} lines and kept {}, update_rare counted {expect_rare}; first line of update_log: {sample}",
            expect_log.min(gust::debug::LOG_CAPACITY)
        );
        assert!(device.read_typed_buffer(&rig.out_debug).expect("read") == reference);
        assert!(device.read_typed_buffer(&extra.out_log).expect("read") == reference);
        assert!(device.read_typed_buffer(&extra.out_rare).expect("read") == reference);
        let log_kernels = raw_log_arm(device, rig, log, &extra.out_log, &extra.debug_log);
        let rare_kernels = raw_log_arm(device, rig, rare, &extra.out_rare, &extra.debug_rare);
        let log_resets: Vec<&wgpu::Buffer> = extra
            .debug_log
            .iter()
            .map(|buffer| buffer.as_wgpu_buffer())
            .collect();
        let rare_resets: Vec<&wgpu::Buffer> = extra
            .debug_rare
            .iter()
            .map(|buffer| buffer.as_wgpu_buffer())
            .collect();
        run_raw_set(device, stamps.as_ref(), &log_kernels, &log_resets);
        run_raw_set(device, stamps.as_ref(), &rare_kernels, &rare_resets);
        for buffer in &extra.debug_log {
            check_raw_log(device, log, buffer, expect_log);
        }
        for buffer in &extra.debug_rare {
            check_raw_log(device, rare, buffer, expect_rare);
        }
        assert!(device.read_typed_buffer(&extra.out_log).expect("read") == reference);
        assert!(device.read_typed_buffer(&extra.out_rare).expect("read") == reference);
        println!(
            "n = {n}: raw batches of {BATCH}: every debug buffer holds a clean report with the right cursor; outputs equal the plain kernel's"
        );

        // Host decode alone: `decode_with_logs` on the buffers the raw runs left (the same bytes a lease holds), timed on
        // the CPU, so the cost of the decode and its sort is apart from the map and the copy.
        for (name, descriptor, buffer) in [
            ("update_log", log, &extra.debug_log[0]),
            ("update_rare", rare, &extra.debug_rare[0]),
        ] {
            let words = device.read_typed_buffer(buffer).expect("read");
            let mut times: Vec<f64> = (0..200)
                .map(|_| {
                    let started = Instant::now();
                    let report = gust::debug::decode_with_logs(
                        "decode timing",
                        descriptor.debug.expect("debug facts"),
                        descriptor.debug_logs,
                        &words,
                    )
                    .expect("decodes");
                    std::hint::black_box(&report);
                    started.elapsed().as_secs_f64() * 1e6
                })
                .collect();
            println!(
                "decode n={n} {name}: decode_with_logs alone, median {:.2} us, p90 {:.2} us over 200 calls",
                median_of(&mut times),
                p90(&times)
            );
        }

        // Kernel time, only at 2^20 elements (the rule's setting). (c) first, then the guard.
        if n == big {
            let raw_b = rig.raw_debug(device, &agents::update::DESCRIPTOR, true);
            for &(dispatches, label) in &[(BATCH, "8 dispatches"), (1, "1 dispatch")] {
                let (b, c) = paired(
                    || run_raw(device, stamps.as_ref(), &raw_b, dispatches),
                    || {
                        run_raw_set(
                            device,
                            stamps.as_ref(),
                            &log_kernels[..dispatches],
                            &log_resets[..dispatches],
                        )
                    },
                );
                line(&format!("kernel n={n} {label}, (b) update"), &b);
                line(&format!("kernel n={n} {label}, (c) update_log"), &c);
                let ratio = compare("(c) / (b)", &b, &c);
                if dispatches == BATCH {
                    println!(
                        "RULE (kill rule 2) at 2^20, batch of 8: (c) / (b) = {ratio:.3}; threshold 4: {}",
                        if ratio > 4.0 {
                            "ABOVE, stop and report: the (c2) arm is the coordinator's call"
                        } else {
                            "at or below, so the rule is decided without (c2), which is not built"
                        }
                    );
                }
            }
            for &(dispatches, label) in &[(BATCH, "8 dispatches"), (1, "1 dispatch")] {
                let (b, g) = paired(
                    || run_raw(device, stamps.as_ref(), &raw_b, dispatches),
                    || {
                        run_raw_set(
                            device,
                            stamps.as_ref(),
                            &rare_kernels[..dispatches],
                            &rare_resets[..dispatches],
                        )
                    },
                );
                line(&format!("kernel n={n} {label}, (b) update"), &b);
                line(
                    &format!("kernel n={n} {label}, guard update_rare (1 in 64)"),
                    &g,
                );
                let ratio = compare("guard / (b)", &b, &g);
                if dispatches == BATCH {
                    println!(
                        "GUARD at 2^20, batch of 8: update_rare / (b) = {ratio:.3}; limit 1.5: {}",
                        if ratio <= 1.5 { "held" } else { "NOT held" }
                    );
                }
            }
        }

        // Host time through GUST and through a prepared batch, each arm against the plain kernel.
        let arms: [(&str, BufferDispatch<'_>); 3] = [
            ("update", one_debug),
            ("update_log", one_log),
            ("update_rare", one_rare),
        ];
        let eight_plain = [one_plain; BATCH];
        let mut read_cost = [[0.0f64; 3]; 2];
        // The same per dispatch for the batch of eight: [wall, prepared][arm].
        let mut read_cost8 = [[0.0f64; 3]; 2];
        for (count, label) in [(1usize, "batch of 1"), (BATCH, "batch of 8")] {
            for (index, (name, dispatch)) in arms.into_iter().enumerate() {
                let eight = [dispatch; BATCH];
                let (arm_slice, plain_slice) = (&eight[..count], &eight_plain[..count]);
                let (arm, plain) = paired(
                    || gust_wall(device, arm_slice, true),
                    || gust_wall(device, plain_slice, false),
                );
                line(&format!("wall n={n} {label}, {name}"), &arm);
                line(&format!("wall n={n} {label}, update_plain"), &plain);
                let call = arm.median() - plain.median();
                println!(
                    "    {name} minus update_plain (medians) {call:.2} us per call, {:.2} us per dispatch",
                    call / count as f64
                );
                if count == 1 {
                    read_cost[0][index] = call;
                } else {
                    read_cost8[0][index] = call / count as f64;
                }
                let prepared_arm = device.prepare_batch(arm_slice).expect("prepare");
                let prepared_plain = device.prepare_batch(plain_slice).expect("prepare");
                let (arm, plain) = paired(
                    || prepared_wall(device, &prepared_arm, true),
                    || prepared_wall(device, &prepared_plain, false),
                );
                line(&format!("prepared n={n} {label}, {name}"), &arm);
                line(&format!("prepared n={n} {label}, update_plain"), &plain);
                let call = arm.median() - plain.median();
                println!(
                    "    prepared {name} minus update_plain (medians) {call:.2} us per call, {:.2} us per dispatch",
                    call / count as f64
                );
                if count == 1 {
                    read_cost[1][index] = call;
                } else {
                    read_cost8[1][index] = call / count as f64;
                }
            }
        }
        println!(
            "READ COST per dispatch of a batch of 8 at n={n} (arm minus plain, us): wall update {:.2}, update_log {:.2}, update_rare {:.2}; prepared update {:.2}, update_log {:.2}, update_rare {:.2}",
            read_cost8[0][0],
            read_cost8[0][1],
            read_cost8[0][2],
            read_cost8[1][0],
            read_cost8[1][1],
            read_cost8[1][2]
        );
        println!(
            "READ COST of a log frame at n={n}, batch of 1 (D363: 150.8 us per call for a no-log batch of 1): update minus plain {:.2} us, update_log minus plain {:.2} us, so the log lease adds {:.2} us per call; prepared: update minus plain {:.2} us, update_log minus plain {:.2} us, adds {:.2} us; update_rare minus plain {:.2} us (prepared {:.2} us)",
            read_cost[0][0],
            read_cost[0][1],
            read_cost[0][1] - read_cost[0][0],
            read_cost[1][0],
            read_cost[1][1],
            read_cost[1][1] - read_cost[1][0],
            read_cost[0][2],
            read_cost[1][2]
        );
        println!("stage rows of update_log (the first column below is update_log):");
        staged_rows(device, n, one_log, one_plain, true);
        println!("stage rows of update_rare (the first column below is update_rare):");
        staged_rows(device, n, one_rare, one_plain, true);
    }
}

fn main() {
    let device = HeadlessDevice::new().expect("an adapter");
    let info = device.adapter_info();
    println!(
        "adapter: {} ({:?}, {:?}); driver {} {}",
        info.name, info.backend, info.device_type, info.driver, info.driver_info
    );
    let debug_build = agents::update::DESCRIPTOR.debug.is_some();
    println!(
        "build: GUST_DEBUG={:?} at compile time, debug kernel {}, debug_assertions {}, release profile",
        option_env!("GUST_DEBUG"),
        debug_build,
        cfg!(debug_assertions)
    );
    if std::env::args().nth(1).as_deref() == Some("log") {
        log_main(&device, debug_build);
        return;
    }
    if std::env::args().nth(1).as_deref() == Some("generated") {
        generated_main(&device);
        return;
    }
    if std::env::args().nth(1).as_deref() == Some("generated-batch") {
        generated_batch_main(&Arc::new(device));
        return;
    }
    assert!(agents::update_plain::DESCRIPTOR.debug.is_none());
    println!(
        "automatic check sites in update: {}",
        agents::update::DESCRIPTOR
            .debug
            .map_or(0, |facts| facts.sites.len())
    );
    let renamed = agents::update_plain::DESCRIPTOR.slang_source.replace(
        agents::update_plain::DESCRIPTOR.entry_point,
        agents::update::DESCRIPTOR.entry_point,
    );
    println!(
        "slang text: update {:016x} ({} bytes, {} parameters), update_plain {:016x}, same text but for the debug additions: {}",
        fnv(agents::update::DESCRIPTOR.slang_source),
        agents::update::DESCRIPTOR.slang_source.len(),
        agents::update::DESCRIPTOR.parameters.len(),
        fnv(agents::update_plain::DESCRIPTOR.slang_source),
        renamed == agents::update::DESCRIPTOR.slang_source
    );
    // The helper pairs of m14.helpers1: whether each is a debug kernel in this build, its sites and its text.
    for (name, debug_descriptor, plain_descriptor) in helper_pairs() {
        assert!(plain_descriptor.debug.is_none());
        println!(
            "helper pair {name}: debug kernel {}, {} sites, slang text {} bytes against {} bytes of {name}_plain",
            debug_descriptor.debug.is_some(),
            debug_descriptor.debug.map_or(0, |facts| facts.sites.len()),
            debug_descriptor.slang_source.len(),
            plain_descriptor.slang_source.len()
        );
    }
    let stamps = Stamps::new(&device);
    println!(
        "kernel time: {}; {WARM_UP} warm-up and {TIMED} timed rounds, {REPEATS} repeats, the two arms of a pair in alternating order; batch arm = {BATCH} dispatches",
        if stamps.is_some() {
            "hardware timestamps around one raw compute pass"
        } else {
            "host wall time of a raw submission and its wait (no timestamp queries)"
        }
    );

    let rigs: Vec<Rig> = SIZES.iter().map(|&n| Rig::new(&device, n)).collect();

    // The clocks leave idle (extra to the protocol, D369).
    {
        let rig = rigs.last().expect("a rig");
        let plain = rig.raw_plain(&device, &agents::update_plain::DESCRIPTOR);
        for _ in 0..CLOCK_RAMP {
            run_raw(&device, stamps.as_ref(), &plain, 1);
        }
    }

    for rig in &rigs {
        let n = rig.n;
        let raw_plain = rig.raw_plain(&device, &agents::update_plain::DESCRIPTOR);
        let raw_debug = rig.raw_debug(&device, &agents::update::DESCRIPTOR, debug_build);

        // Exactness: the debug kernel's output is the plain kernel's, through GUST and through raw wgpu, and nothing fired.
        let bind_debug = [
            BufferBinding::read_only(&rig.input),
            BufferBinding::read_only(&rig.cells).independent_length(),
            BufferBinding::read_write(&rig.out_debug),
        ];
        let bind_plain = [
            BufferBinding::read_only(&rig.input),
            BufferBinding::read_only(&rig.cells).independent_length(),
            BufferBinding::read_write(&rig.out_plain),
        ];
        let one_debug = BufferDispatch::new(&agents::update::DESCRIPTOR, n as u32, &bind_debug);
        let one_plain =
            BufferDispatch::new(&agents::update_plain::DESCRIPTOR, n as u32, &bind_plain);
        gust_wall(&device, &[one_debug], debug_build);
        gust_wall(&device, &[one_plain], false);
        let through_gust_debug = device.read_typed_buffer(&rig.out_debug).expect("read");
        let through_gust_plain = device.read_typed_buffer(&rig.out_plain).expect("read");
        assert!(
            through_gust_debug == through_gust_plain,
            "n = {n}: GUST outputs differ"
        );
        assert!(
            through_gust_plain != make_agents(n),
            "n = {n}: the kernel changed nothing"
        );
        run_raw(&device, stamps.as_ref(), &raw_debug, 1);
        run_raw(&device, stamps.as_ref(), &raw_plain, 1);
        assert!(
            device.read_typed_buffer(&rig.out_debug).expect("read") == through_gust_plain,
            "n = {n}: raw debug output differs"
        );
        assert!(
            device.read_typed_buffer(&rig.out_plain).expect("read") == through_gust_plain,
            "n = {n}: raw plain output differs"
        );
        if debug_build {
            let words = device.read_typed_buffer(&rig.debug).expect("read");
            let report = gust::debug::decode(
                "raw debug",
                agents::update::DESCRIPTOR
                    .debug
                    .expect("a debug build carries its debug facts"),
                &words,
            )
            .expect("the raw debug buffer decodes");
            assert!(
                report.is_clean(),
                "n = {n}: the raw debug buffer shows a fault"
            );
        }
        println!(
            "\nn = {n}: outputs of both kernels equal through GUST and raw wgpu; no assert fired"
        );

        // Kernel time, one dispatch and a batch of eight in one pass.
        for &(dispatches, label) in &[(1, "1 dispatch"), (BATCH, "8 dispatches")] {
            let (debug, plain) = paired(
                || run_raw(&device, stamps.as_ref(), &raw_debug, dispatches),
                || run_raw(&device, stamps.as_ref(), &raw_plain, dispatches),
            );
            line(&format!("kernel n={n} {label}, update"), &debug);
            line(&format!("kernel n={n} {label}, update_plain"), &plain);
            println!(
                "    ratio update / update_plain (medians) {:.3}",
                debug.median() / plain.median()
            );
        }

        // Host time through GUST, a batch of one and of eight.
        let eight_debug = [one_debug; BATCH];
        let eight_plain = [one_plain; BATCH];
        for (dispatches, label) in [(1usize, "batch of 1"), (BATCH, "batch of 8")] {
            let (debug_dispatches, plain_dispatches): (
                &[BufferDispatch<'_>],
                &[BufferDispatch<'_>],
            ) = if dispatches == 1 {
                (&eight_debug[..1], &eight_plain[..1])
            } else {
                (&eight_debug, &eight_plain)
            };
            let (debug, plain) = paired(
                || gust_wall(&device, debug_dispatches, debug_build),
                || gust_wall(&device, plain_dispatches, false),
            );
            line(&format!("wall n={n} {label}, update"), &debug);
            line(&format!("wall n={n} {label}, update_plain"), &plain);
            let per_dispatch = (debug.median() - plain.median()) / dispatches as f64;
            println!(
                "    update minus update_plain (medians) {:.2} us per call, {per_dispatch:.2} us per dispatch",
                debug.median() - plain.median()
            );

            // The same batch prepared once (m14.prepdbg): encode_prepared, the caller's submission and the job's wait.
            let prepared_debug = device.prepare_batch(debug_dispatches).expect("prepare");
            let prepared_plain = device.prepare_batch(plain_dispatches).expect("prepare");
            let (debug, plain) = paired(
                || prepared_wall(&device, &prepared_debug, debug_build),
                || prepared_wall(&device, &prepared_plain, false),
            );
            line(&format!("prepared n={n} {label}, update"), &debug);
            line(&format!("prepared n={n} {label}, update_plain"), &plain);
            let per_dispatch = (debug.median() - plain.median()) / dispatches as f64;
            println!(
                "    prepared update minus update_plain (medians) {:.2} us per call, {per_dispatch:.2} us per dispatch",
                debug.median() - plain.median()
            );
        }

        staged_rows(&device, n, one_debug, one_plain, debug_build);

        // The helper arms of m14.helpers1: the same body with its divisions in helper code, and the deep chain.
        for (name, debug_descriptor, plain_descriptor) in helper_pairs() {
            helper_pair(
                &device,
                stamps.as_ref(),
                rig,
                name,
                debug_descriptor,
                plain_descriptor,
                debug_build,
                &through_gust_plain,
            );
        }
    }
}

/// The helper kernel pairs of spike m14.helpers1 (S1): (name, the checked kernel, its `debug = "off"` twin).
fn helper_pairs() -> [(
    &'static str,
    &'static KernelDescriptor,
    &'static KernelDescriptor,
); 2] {
    [
        (
            "update_h",
            &agents::update_h::DESCRIPTOR,
            &agents::update_h_plain::DESCRIPTOR,
        ),
        (
            "update_deep",
            &agents::update_deep::DESCRIPTOR,
            &agents::update_deep_plain::DESCRIPTOR,
        ),
    ]
}

/// One helper pair at one size (m14.helpers1): exactness through GUST and raw wgpu (`update_h` is the body of `update`, so
/// its output must equal `update`'s, `reference`), a clean raw debug buffer, then the kernel time of the pair for one
/// dispatch and a batch of eight, as the rows of `update` are measured.
#[allow(clippy::too_many_arguments)]
fn helper_pair(
    device: &HeadlessDevice,
    stamps: Option<&Stamps>,
    rig: &Rig,
    name: &str,
    debug_descriptor: &'static KernelDescriptor,
    plain_descriptor: &'static KernelDescriptor,
    debug_build: bool,
    reference: &[Agent],
) {
    let n = rig.n;
    // GUST_COST_SWAP=1 creates the plain pipeline first (the creation-order check of m14.helpers1).
    let (raw_debug, raw_plain) = if std::env::var_os("GUST_COST_SWAP").is_some() {
        let plain = rig.raw_plain(device, plain_descriptor);
        let debug = rig.raw_debug(device, debug_descriptor, debug_build);
        (debug, plain)
    } else {
        let debug = rig.raw_debug(device, debug_descriptor, debug_build);
        let plain = rig.raw_plain(device, plain_descriptor);
        (debug, plain)
    };
    let bind_debug = [
        BufferBinding::read_only(&rig.input),
        BufferBinding::read_only(&rig.cells).independent_length(),
        BufferBinding::read_write(&rig.out_debug),
    ];
    let bind_plain = [
        BufferBinding::read_only(&rig.input),
        BufferBinding::read_only(&rig.cells).independent_length(),
        BufferBinding::read_write(&rig.out_plain),
    ];
    let one_debug = BufferDispatch::new(debug_descriptor, n as u32, &bind_debug);
    let one_plain = BufferDispatch::new(plain_descriptor, n as u32, &bind_plain);
    gust_wall(device, &[one_debug], debug_build);
    gust_wall(device, &[one_plain], false);
    let through_gust_debug = device.read_typed_buffer(&rig.out_debug).expect("read");
    let through_gust_plain = device.read_typed_buffer(&rig.out_plain).expect("read");
    assert!(
        through_gust_debug == through_gust_plain,
        "{name} n = {n}: GUST outputs differ"
    );
    assert!(
        through_gust_plain != make_agents(n),
        "{name} n = {n}: the kernel changed nothing"
    );
    if name == "update_h" {
        assert!(
            through_gust_plain == reference,
            "{name} n = {n}: the output differs from update's"
        );
    }
    // A clean header for the raw run of the debug kernel, written through the queue before it.
    let header: Vec<u8> = gust::debug::initial_words()
        .iter()
        .flat_map(|word| word.to_ne_bytes())
        .collect();
    device
        .wgpu_queue()
        .write_buffer(rig.debug.as_wgpu_buffer(), 0, &header);
    run_raw(device, stamps, &raw_debug, 1);
    run_raw(device, stamps, &raw_plain, 1);
    assert!(
        device.read_typed_buffer(&rig.out_debug).expect("read") == through_gust_plain,
        "{name} n = {n}: raw debug output differs"
    );
    assert!(
        device.read_typed_buffer(&rig.out_plain).expect("read") == through_gust_plain,
        "{name} n = {n}: raw plain output differs"
    );
    if debug_build {
        let words = device.read_typed_buffer(&rig.debug).expect("read");
        let report = gust::debug::decode(
            "raw debug",
            debug_descriptor
                .debug
                .expect("a debug build carries its debug facts"),
            &words,
        )
        .expect("the raw debug buffer decodes");
        assert!(
            report.is_clean(),
            "{name} n = {n}: the raw debug buffer shows a fault"
        );
    }
    println!(
        "\n{name} n = {n}: outputs of both kernels equal through GUST and raw wgpu; no fault recorded"
    );
    for &(dispatches, label) in &[(1, "1 dispatch"), (BATCH, "8 dispatches")] {
        let (debug, plain) = paired(
            || run_raw(device, stamps, &raw_debug, dispatches),
            || run_raw(device, stamps, &raw_plain, dispatches),
        );
        line(&format!("kernel n={n} {label}, {name}"), &debug);
        line(&format!("kernel n={n} {label}, {name}_plain"), &plain);
        println!(
            "    ratio {name} / {name}_plain (medians) {:.3}",
            debug.median() / plain.median()
        );
    }
}

// --- spike S1g (m15.dbg1a): the cost of instrumenting generated kernels ---
//
// `debug_cost generated` (run it with `GUST_DEBUG=1` only, the same release profile with debug assertions as above)
// measures a pair of generated kernels in the one build: the kernel as the generator makes it under the switch and the
// same kernel with its opt-out, `debug = "off";` on a `par_for!` and `#[gpu_fn(debug = "off")]` on a map function.
//
// - g1: a `par_for!` whose body is the shape of `update`'s: the same table reads, the same divisions and the same
//   arithmetic. `par_for!` takes no struct element, so the agent is split into a `Vec4` of position and velocity, a
//   `u32` state and an `f32` energy; the number of sites is printed, it is not `update`'s thirteen.
// - g2: a `#[gpu_fn]` of a scalar function with two divisions by a value that is not a literal (its scaffold reads and
//   stores are sites too, and the divisions are helper sites).
//
// Kernel time as above (hardware timestamps around one raw pass; one dispatch and a batch of eight; three repeats, the
// median of the repeat medians), cells of 256, 2^16 and 2^20 elements. The kill rule 2 of the spike is printed: any cell
// above 1.5x.

/// The body of g1, once for the checked kernel and once for the one with the opt-out.
macro_rules! g1_kernel {
    ($($clause:tt)*) => {
        gust::par_for!(
            descriptor; $($clause)* i in 0..1024u32,
            [pos: &[Vec4], state: &[u32], energy: &[f32], cells: &[u32],
             out_pos: &mut [Vec4], out_state: &mut [u32], out_energy: &mut [f32]] {
                let a = pos[i];
                let st = state[i];
                let e = energy[i];
                let m = cells.len();
                let j = (st ^ (i * 2654435761u32)) % m;
                let c1 = cells[j];
                let k = (j + c1 * 7u32 + 13u32) & (m - 1u32);
                let c2 = cells[k];
                let l = (k * 3u32 + c2) & (m - 1u32);
                let c3 = cells[l];
                let n2 = (l + c3 * 5u32 + 1u32) & (m - 1u32);
                let c4 = cells[n2];
                let p = (n2 * 11u32 + c4) & (m - 1u32);
                let c5 = cells[p];
                let r = (p + c5 * 3u32 + i) & (m - 1u32);
                let c6 = cells[r];
                let nb = (i + 1u32) % out_state.len();
                let bst = state[nb];
                let q = (st >> 3u32) / c2;
                let q2 = (bst >> 5u32) / c6;
                let w = (q & 255u32) as f32 * 0.00390625;
                let ax = (w - 0.5) * 0.2 + c1 as f32 * 0.001;
                let ay = (0.5 - w) * 0.15 - c3 as f32 * 0.0005;
                let vx = (a.z + ax * 0.016) * 0.999;
                let vy = (a.w + ay * 0.016) * 0.999;
                let speed2 = vx * vx + vy * vy;
                let drag = 1.0 - speed2 * 0.01;
                let nvx = vx * drag;
                let nvy = vy * drag;
                let speed = speed2.sqrt();
                out_pos[i] = Vec4::new(a.x + nvx * 0.016, a.y + nvy * 0.016, nvx, nvy);
                out_energy[i] = e * 0.9995 + speed * 0.0005 + w * 0.001 + (q2 & 15u32) as f32 * 0.00001;
                out_state[i] = (st * 1664525u32 + 1013904223u32) ^ (q << 5u32) ^ (c4 + c5);
            }
        )
    };
}

#[allow(clippy::too_many_arguments)]
fn g1_checked() -> KernelDescriptor {
    g1_kernel!()
}

#[allow(clippy::too_many_arguments)]
fn g1_plain() -> KernelDescriptor {
    g1_kernel!(debug = "off";)
}

#[allow(dead_code)]
mod g2_kernels {
    /// Two divisions by a value that is not a literal; the inputs are never zero.
    #[gust::gpu_fn]
    pub fn mix(a: u32, b: u32, c: u32) -> u32 {
        (a / b) ^ (a % c)
    }

    /// The same function with the generated kernel left plain.
    #[gust::gpu_fn(debug = "off")]
    pub fn mix_plain(a: u32, b: u32, c: u32) -> u32 {
        (a / b) ^ (a % c)
    }
}

/// The raw buffers of a generated kernel in the order of its descriptor: the uniform record, the storage buffers in the
/// order given and, last, the hidden debug buffer of a debug kernel.
fn generated_buffers<'a>(
    descriptor: &KernelDescriptor,
    uniform: &'a wgpu::Buffer,
    storage: &[&'a wgpu::Buffer],
    debug: &'a wgpu::Buffer,
) -> Vec<&'a wgpu::Buffer> {
    let mut storage = storage.iter();
    descriptor
        .parameters
        .iter()
        .filter(|parameter| parameter.binding.is_some())
        .map(|parameter| match parameter.kind {
            ParameterKind::Uniform => uniform,
            _ if parameter.name == "__gust_debug" => debug,
            _ => *storage
                .next()
                .expect("one buffer for each storage parameter"),
        })
        .collect()
}

/// One cell of the spike: the checked kernel and its opt-out over the buffers of `n` elements, exactness, then the kernel
/// time of one dispatch and of a batch of eight. Returns the largest ratio of the cell's two batch shapes.
#[allow(clippy::too_many_arguments)]
fn generated_pair(
    device: &HeadlessDevice,
    stamps: Option<&Stamps>,
    name: &str,
    n: usize,
    checked: &KernelDescriptor,
    plain: &KernelDescriptor,
    uniform: &wgpu::Buffer,
    storage_checked: &[&wgpu::Buffer],
    storage_plain: &[&wgpu::Buffer],
    debug: &GpuBuffer<u32>,
    read_checked: &dyn Fn() -> Vec<u32>,
    read_plain: &dyn Fn() -> Vec<u32>,
) -> f64 {
    let raw_checked = raw_kernel(
        device,
        checked,
        &generated_buffers(checked, uniform, storage_checked, debug.as_wgpu_buffer()),
        n as u32,
    );
    let raw_plain = raw_kernel(
        device,
        plain,
        &generated_buffers(plain, uniform, storage_plain, debug.as_wgpu_buffer()),
        n as u32,
    );
    let header: Vec<u8> = gust::debug::initial_words()
        .iter()
        .flat_map(|word| word.to_ne_bytes())
        .collect();
    device
        .wgpu_queue()
        .write_buffer(debug.as_wgpu_buffer(), 0, &header);
    run_raw(device, stamps, &raw_checked, 1);
    run_raw(device, stamps, &raw_plain, 1);
    let (a, b) = (read_checked(), read_plain());
    assert!(a == b, "{name} n = {n}: the two kernels' outputs differ");
    assert!(
        a.iter().any(|word| *word != 0),
        "{name} n = {n}: the kernel wrote nothing"
    );
    if let Some(facts) = checked.debug {
        let words = device.read_typed_buffer(debug).expect("read");
        let report = gust::debug::decode("s1g raw debug", facts, &words)
            .expect("the raw debug buffer decodes");
        assert!(
            report.is_clean(),
            "{name} n = {n}: the raw debug buffer shows a fault"
        );
    }
    // The clocks leave idle (as for the rows above).
    for _ in 0..CLOCK_RAMP {
        run_raw(device, stamps, &raw_plain, 1);
    }
    println!("\n{name} n = {n}: outputs of both kernels equal; no fault recorded");
    let mut worst = 0.0_f64;
    for &(dispatches, label) in &[(1, "1 dispatch"), (BATCH, "8 dispatches")] {
        let (debug_series, plain_series) = paired(
            || run_raw(device, stamps, &raw_checked, dispatches),
            || run_raw(device, stamps, &raw_plain, dispatches),
        );
        let ratio = debug_series.median() / plain_series.median();
        worst = worst.max(ratio);
        let runs = |series: &Series| -> String {
            series
                .repeat_medians()
                .iter()
                .map(|value| format!("{value:.2}"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        println!(
            "S1G {name} n={n} {label}: checked runs [{}] median {:.2} us; opted out runs [{}] median {:.2} us; ratio {ratio:.3}",
            runs(&debug_series),
            debug_series.median(),
            runs(&plain_series),
            plain_series.median()
        );
    }
    worst
}

fn generated_main(device: &HeadlessDevice) {
    let debug_build = g1_checked().debug.is_some();
    let g2_checked = <g2_kernels::mix::map_kernel as gust::Kernel>::DESCRIPTOR;
    let g2_plain = <g2_kernels::mix_plain::map_kernel as gust::Kernel>::DESCRIPTOR;
    let (g1_checked, g1_plain) = (g1_checked(), g1_plain());
    assert!(g1_plain.debug.is_none() && g2_plain.debug.is_none());
    assert_eq!(
        g1_checked.debug.is_some(),
        debug_build,
        "the two generators agree on the switch"
    );
    assert_eq!(g2_checked.debug.is_some(), debug_build);
    println!(
        "S1G build: GUST_DEBUG={:?} at compile time; g1 debug kernel {} with {} sites; g2 debug kernel {} with {} sites",
        option_env!("GUST_DEBUG"),
        g1_checked.debug.is_some(),
        g1_checked.debug.map_or(0, |facts| facts.sites.len()),
        g2_checked.debug.is_some(),
        g2_checked.debug.map_or(0, |facts| facts.sites.len()),
    );
    println!(
        "S1G text: g1 {} bytes checked, {} bytes opted out; g2 {} bytes checked, {} bytes opted out",
        g1_checked.slang_source.len(),
        g1_plain.slang_source.len(),
        g2_checked.slang_source.len(),
        g2_plain.slang_source.len()
    );
    let stamps = Stamps::new(device);
    println!(
        "kernel time: {}; {WARM_UP} warm-up and {TIMED} timed rounds, {REPEATS} repeats, the two arms of a pair in alternating order; batch arm = {BATCH} dispatches",
        if stamps.is_some() {
            "hardware timestamps around one raw compute pass"
        } else {
            "host wall time of a raw submission and its wait (no timestamp queries)"
        }
    );
    let gpu = device.wgpu_device();
    let debug = device.create_typed_buffer(
        "s1g debug",
        &gust::debug::initial_words(),
        GpuBufferAccess::ReadWrite,
    );
    let mut worst_g1 = 0.0_f64;
    let mut worst_g2 = 0.0_f64;
    for &n in &SIZES {
        // g1: position and velocity, state, energy, the table, and the outputs of each arm.
        let agents = make_agents(n);
        let pos_values: Vec<f32> = agents
            .iter()
            .flat_map(|agent| [agent.x, agent.y, agent.vx, agent.vy])
            .collect();
        let state_values: Vec<u32> = agents.iter().map(|agent| agent.state).collect();
        let pos = device.create_typed_buffer("s1g pos", &pos_values, GpuBufferAccess::ReadOnly);
        let state =
            device.create_typed_buffer("s1g state", &state_values, GpuBufferAccess::ReadOnly);
        let energy =
            device.create_typed_buffer("s1g energy", &vec![1.0f32; n], GpuBufferAccess::ReadOnly);
        let cells =
            device.create_typed_buffer("s1g cells", &make_cells(), GpuBufferAccess::ReadOnly);
        let zero_pos = vec![0.0f32; 4 * n];
        let zero_words = vec![0u32; n];
        let zero_floats = vec![0.0f32; n];
        let out_pos = [
            device.create_typed_buffer("s1g out pos a", &zero_pos, GpuBufferAccess::ReadWrite),
            device.create_typed_buffer("s1g out pos b", &zero_pos, GpuBufferAccess::ReadWrite),
        ];
        let out_state = [
            device.create_typed_buffer("s1g out state a", &zero_words, GpuBufferAccess::ReadWrite),
            device.create_typed_buffer("s1g out state b", &zero_words, GpuBufferAccess::ReadWrite),
        ];
        let out_energy = [
            device.create_typed_buffer(
                "s1g out energy a",
                &zero_floats,
                GpuBufferAccess::ReadWrite,
            ),
            device.create_typed_buffer(
                "s1g out energy b",
                &zero_floats,
                GpuBufferAccess::ReadWrite,
            ),
        ];
        let extent = gpu.create_buffer(&wgpu::BufferDescriptor {
            label: Some("s1g extent"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let record: Vec<u8> = [n as u32, 1, 1, 0]
            .iter()
            .flat_map(|word| word.to_ne_bytes())
            .collect();
        device.wgpu_queue().write_buffer(&extent, 0, &record);
        let storage = |which: usize| {
            [
                pos.as_wgpu_buffer(),
                state.as_wgpu_buffer(),
                energy.as_wgpu_buffer(),
                cells.as_wgpu_buffer(),
                out_pos[which].as_wgpu_buffer(),
                out_state[which].as_wgpu_buffer(),
                out_energy[which].as_wgpu_buffer(),
            ]
        };
        let read_g1 = |which: usize| -> Vec<u32> {
            let mut words: Vec<u32> = device
                .read_typed_buffer(&out_pos[which])
                .expect("read")
                .iter()
                .map(|value| value.to_bits())
                .collect();
            words.extend(device.read_typed_buffer(&out_state[which]).expect("read"));
            words.extend(
                device
                    .read_typed_buffer(&out_energy[which])
                    .expect("read")
                    .iter()
                    .map(|value| value.to_bits()),
            );
            words
        };
        worst_g1 = worst_g1.max(generated_pair(
            device,
            stamps.as_ref(),
            "g1 par_for",
            n,
            &g1_checked,
            &g1_plain,
            &extent,
            &storage(0),
            &storage(1),
            &debug,
            &|| read_g1(0),
            &|| read_g1(1),
        ));

        // g2: three inputs (never zero) and one output for each arm.
        let a_values: Vec<u32> = (0..n as u32)
            .map(|i| i.wrapping_mul(2_654_435_761) | 1)
            .collect();
        let b_values: Vec<u32> = (0..n as u32).map(|i| 1 + (i * 7) % 97).collect();
        let c_values: Vec<u32> = (0..n as u32).map(|i| 1 + (i * 13) % 89).collect();
        let a = device.create_typed_buffer("s1g a", &a_values, GpuBufferAccess::ReadOnly);
        let b = device.create_typed_buffer("s1g b", &b_values, GpuBufferAccess::ReadOnly);
        let c = device.create_typed_buffer("s1g c", &c_values, GpuBufferAccess::ReadOnly);
        let out = [
            device.create_typed_buffer("s1g out a", &zero_words, GpuBufferAccess::ReadWrite),
            device.create_typed_buffer("s1g out b", &zero_words, GpuBufferAccess::ReadWrite),
        ];
        let storage2 = |which: usize| {
            [
                a.as_wgpu_buffer(),
                b.as_wgpu_buffer(),
                c.as_wgpu_buffer(),
                out[which].as_wgpu_buffer(),
            ]
        };
        worst_g2 = worst_g2.max(generated_pair(
            device,
            stamps.as_ref(),
            "g2 gpu_fn",
            n,
            &g2_checked,
            &g2_plain,
            &extent,
            &storage2(0),
            &storage2(1),
            &debug,
            &|| device.read_typed_buffer(&out[0]).expect("read"),
            &|| device.read_typed_buffer(&out[1]).expect("read"),
        ));
    }
    println!("\nS1G worst ratio g1 {worst_g1:.3}, g2 {worst_g2:.3}");
    for (name, worst) in [("g1", worst_g1), ("g2", worst_g2)] {
        println!(
            "S1G rule 2 {name}: {} (a cell above 1.5x fires it; worst {worst:.3})",
            if worst > 1.5 {
                "FIRES"
            } else {
                "does not fire"
            }
        );
    }
}

// --- spike S1g arm g3 (m15.dbg1c): the cost of instrumenting the stages of a `gpu_batch!` frame ---
//
// `debug_cost generated-batch` (run it with `GUST_DEBUG=1` only, the same release profile with debug assertions as
// above) measures one frame of eight chained stages of g1's shape (the same six dependent table reads, the neighbour
// read and the two divisions by a table value, on `u32` elements) as the generator makes it under the switch, against
// the same frame with every stage opted out (`debug = "off";`). The stages run unfused, one after the other in one
// frame, a frame in flight at a time.
//
// Kernel time is the frame's device time from hardware timestamps (`FrameTimes::span`, the begin of the first pass to
// the end of the last; the copies of the debug buffers and of the ticket are outside it). Cells of 256, 2^16 and 2^20
// elements; in one process three repeats of 20 timed rounds after 5 warm-up rounds, the two arms in alternating order.
// Run it in three processes and take the median of the three per cell. The kill rule 2 of the spike is printed per
// process: any cell above 1.5x.

/// The eight stages of the frame, the same text for both arms (`$clause` is empty or `debug = "off";`).
macro_rules! g3_frame {
    ($name:literal, $device:expr, $n:expr; $($clause:tt)*) => {
        gpu_batch!($name, on($device); in_flight(1); |b| {
            b.frame_timing(FrameTiming::Frame);
            let size = b.param::<u32>($n);
            let cells = b.input::<u32>(CELLS as u32);
            let x0 = b.input::<u32>(&size);
        let x1 = gpu_task!($($clause)* &size, |i| -> u32 {
            let st = x0[i];
            let m = cells.len();
            let j = (st ^ (i * 2654435761u32)) % m;
            let c1 = cells[j];
            let k = (j + c1 * 7u32 + 13u32) & (m - 1u32);
            let c2 = cells[k];
            let l = (k * 3u32 + c2) & (m - 1u32);
            let c3 = cells[l];
            let n2 = (l + c3 * 5u32 + 1u32) & (m - 1u32);
            let c4 = cells[n2];
            let p = (n2 * 11u32 + c4) & (m - 1u32);
            let c5 = cells[p];
            let r = (p + c5 * 3u32 + i) & (m - 1u32);
            let c6 = cells[r];
            let nb = (i + 1u32) % x0.len();
            let bst = x0[nb];
            let q = (st >> 3u32) / c2;
            let q2 = (bst >> 5u32) / c6;
            (st * 1664525u32 + 1013904223u32) ^ (q << 5u32) ^ (c4 + c5 + c1 + c3) ^ (q2 & 15u32)
        });
        let x2 = gpu_task!($($clause)* &size, |i| -> u32 {
            let st = x1[i];
            let m = cells.len();
            let j = (st ^ (i * 2654435761u32)) % m;
            let c1 = cells[j];
            let k = (j + c1 * 7u32 + 13u32) & (m - 1u32);
            let c2 = cells[k];
            let l = (k * 3u32 + c2) & (m - 1u32);
            let c3 = cells[l];
            let n2 = (l + c3 * 5u32 + 1u32) & (m - 1u32);
            let c4 = cells[n2];
            let p = (n2 * 11u32 + c4) & (m - 1u32);
            let c5 = cells[p];
            let r = (p + c5 * 3u32 + i) & (m - 1u32);
            let c6 = cells[r];
            let nb = (i + 1u32) % x1.len();
            let bst = x1[nb];
            let q = (st >> 3u32) / c2;
            let q2 = (bst >> 5u32) / c6;
            (st * 1664525u32 + 1013904223u32) ^ (q << 5u32) ^ (c4 + c5 + c1 + c3) ^ (q2 & 15u32)
        });
        let x3 = gpu_task!($($clause)* &size, |i| -> u32 {
            let st = x2[i];
            let m = cells.len();
            let j = (st ^ (i * 2654435761u32)) % m;
            let c1 = cells[j];
            let k = (j + c1 * 7u32 + 13u32) & (m - 1u32);
            let c2 = cells[k];
            let l = (k * 3u32 + c2) & (m - 1u32);
            let c3 = cells[l];
            let n2 = (l + c3 * 5u32 + 1u32) & (m - 1u32);
            let c4 = cells[n2];
            let p = (n2 * 11u32 + c4) & (m - 1u32);
            let c5 = cells[p];
            let r = (p + c5 * 3u32 + i) & (m - 1u32);
            let c6 = cells[r];
            let nb = (i + 1u32) % x2.len();
            let bst = x2[nb];
            let q = (st >> 3u32) / c2;
            let q2 = (bst >> 5u32) / c6;
            (st * 1664525u32 + 1013904223u32) ^ (q << 5u32) ^ (c4 + c5 + c1 + c3) ^ (q2 & 15u32)
        });
        let x4 = gpu_task!($($clause)* &size, |i| -> u32 {
            let st = x3[i];
            let m = cells.len();
            let j = (st ^ (i * 2654435761u32)) % m;
            let c1 = cells[j];
            let k = (j + c1 * 7u32 + 13u32) & (m - 1u32);
            let c2 = cells[k];
            let l = (k * 3u32 + c2) & (m - 1u32);
            let c3 = cells[l];
            let n2 = (l + c3 * 5u32 + 1u32) & (m - 1u32);
            let c4 = cells[n2];
            let p = (n2 * 11u32 + c4) & (m - 1u32);
            let c5 = cells[p];
            let r = (p + c5 * 3u32 + i) & (m - 1u32);
            let c6 = cells[r];
            let nb = (i + 1u32) % x3.len();
            let bst = x3[nb];
            let q = (st >> 3u32) / c2;
            let q2 = (bst >> 5u32) / c6;
            (st * 1664525u32 + 1013904223u32) ^ (q << 5u32) ^ (c4 + c5 + c1 + c3) ^ (q2 & 15u32)
        });
        let x5 = gpu_task!($($clause)* &size, |i| -> u32 {
            let st = x4[i];
            let m = cells.len();
            let j = (st ^ (i * 2654435761u32)) % m;
            let c1 = cells[j];
            let k = (j + c1 * 7u32 + 13u32) & (m - 1u32);
            let c2 = cells[k];
            let l = (k * 3u32 + c2) & (m - 1u32);
            let c3 = cells[l];
            let n2 = (l + c3 * 5u32 + 1u32) & (m - 1u32);
            let c4 = cells[n2];
            let p = (n2 * 11u32 + c4) & (m - 1u32);
            let c5 = cells[p];
            let r = (p + c5 * 3u32 + i) & (m - 1u32);
            let c6 = cells[r];
            let nb = (i + 1u32) % x4.len();
            let bst = x4[nb];
            let q = (st >> 3u32) / c2;
            let q2 = (bst >> 5u32) / c6;
            (st * 1664525u32 + 1013904223u32) ^ (q << 5u32) ^ (c4 + c5 + c1 + c3) ^ (q2 & 15u32)
        });
        let x6 = gpu_task!($($clause)* &size, |i| -> u32 {
            let st = x5[i];
            let m = cells.len();
            let j = (st ^ (i * 2654435761u32)) % m;
            let c1 = cells[j];
            let k = (j + c1 * 7u32 + 13u32) & (m - 1u32);
            let c2 = cells[k];
            let l = (k * 3u32 + c2) & (m - 1u32);
            let c3 = cells[l];
            let n2 = (l + c3 * 5u32 + 1u32) & (m - 1u32);
            let c4 = cells[n2];
            let p = (n2 * 11u32 + c4) & (m - 1u32);
            let c5 = cells[p];
            let r = (p + c5 * 3u32 + i) & (m - 1u32);
            let c6 = cells[r];
            let nb = (i + 1u32) % x5.len();
            let bst = x5[nb];
            let q = (st >> 3u32) / c2;
            let q2 = (bst >> 5u32) / c6;
            (st * 1664525u32 + 1013904223u32) ^ (q << 5u32) ^ (c4 + c5 + c1 + c3) ^ (q2 & 15u32)
        });
        let x7 = gpu_task!($($clause)* &size, |i| -> u32 {
            let st = x6[i];
            let m = cells.len();
            let j = (st ^ (i * 2654435761u32)) % m;
            let c1 = cells[j];
            let k = (j + c1 * 7u32 + 13u32) & (m - 1u32);
            let c2 = cells[k];
            let l = (k * 3u32 + c2) & (m - 1u32);
            let c3 = cells[l];
            let n2 = (l + c3 * 5u32 + 1u32) & (m - 1u32);
            let c4 = cells[n2];
            let p = (n2 * 11u32 + c4) & (m - 1u32);
            let c5 = cells[p];
            let r = (p + c5 * 3u32 + i) & (m - 1u32);
            let c6 = cells[r];
            let nb = (i + 1u32) % x6.len();
            let bst = x6[nb];
            let q = (st >> 3u32) / c2;
            let q2 = (bst >> 5u32) / c6;
            (st * 1664525u32 + 1013904223u32) ^ (q << 5u32) ^ (c4 + c5 + c1 + c3) ^ (q2 & 15u32)
        });
        let x8 = gpu_task!($($clause)* &size, |i| -> u32 {
            let st = x7[i];
            let m = cells.len();
            let j = (st ^ (i * 2654435761u32)) % m;
            let c1 = cells[j];
            let k = (j + c1 * 7u32 + 13u32) & (m - 1u32);
            let c2 = cells[k];
            let l = (k * 3u32 + c2) & (m - 1u32);
            let c3 = cells[l];
            let n2 = (l + c3 * 5u32 + 1u32) & (m - 1u32);
            let c4 = cells[n2];
            let p = (n2 * 11u32 + c4) & (m - 1u32);
            let c5 = cells[p];
            let r = (p + c5 * 3u32 + i) & (m - 1u32);
            let c6 = cells[r];
            let nb = (i + 1u32) % x7.len();
            let bst = x7[nb];
            let q = (st >> 3u32) / c2;
            let q2 = (bst >> 5u32) / c6;
            (st * 1664525u32 + 1013904223u32) ^ (q << 5u32) ^ (c4 + c5 + c1 + c3) ^ (q2 & 15u32)
        });
            G3 { cells, x0, last: x8 }
        })
    };
}

struct G3 {
    cells: Stage<u32, D1>,
    x0: Stage<u32, D1>,
    last: Stage<u32, D1>,
}

type G3Build = Result<(Batch<HeadlessDevice>, G3), gust::batch::Error>;

fn g3_checked(device: &Arc<HeadlessDevice>, n: u32) -> G3Build {
    g3_frame!("g3 checked", device, n;)
}

fn g3_plain(device: &Arc<HeadlessDevice>, n: u32) -> G3Build {
    g3_frame!("g3 opted out", device, n; debug = "off";)
}

/// Runs a future that needs only the device to be polled.
fn g3_drive<F: std::future::Future>(future: F) -> F::Output {
    let mut future = std::pin::pin!(future);
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    let started = Instant::now();
    loop {
        if let std::task::Poll::Ready(value) = future.as_mut().poll(&mut context) {
            return value;
        }
        assert!(
            started.elapsed() < Duration::from_secs(120),
            "a future stayed pending"
        );
        std::thread::yield_now();
    }
}

/// One frame: the writes (the first frame only), the last stage's ticket, the frame's device time in microseconds.
fn g3_round(
    batch: &mut Batch<HeadlessDevice>,
    h: &G3,
    writes: Option<(&[u32], &[u32])>,
) -> (f64, Vec<u32>) {
    let mut run = g3_drive(batch.begin()).expect("a frame begins");
    if let Some((cells, x0)) = writes {
        run.write(&h.cells, cells).expect("write");
        run.write(&h.x0, x0).expect("write");
    }
    let ticket = run.ticket(&h.last).expect("ticket");
    let time = run.time();
    run.submit().expect("submit").wait().expect("wait");
    let out = g3_drive(ticket).expect("the last stage");
    let times = g3_drive(time)
        .expect("the frame's time")
        .expect("hardware timestamps");
    (times.span.as_secs_f64() * 1e6, out)
}

fn generated_batch_main(device: &Arc<HeadlessDevice>) {
    let debug_build = agents::update::DESCRIPTOR.debug.is_some();
    println!(
        "S1G g3 build: GUST_DEBUG={:?} at compile time; debug kernels {}",
        option_env!("GUST_DEBUG"),
        debug_build
    );
    assert!(
        device.supports_gpu_timestamps(),
        "arm g3 needs hardware timestamps"
    );
    println!(
        "kernel time: the frame's hardware-timestamp span; {WARM_UP} warm-up and {TIMED} timed rounds, {REPEATS} repeats, the two arms in alternating order; eight chained stages"
    );
    let cells = make_cells();
    let mut worst = 0.0_f64;
    for &n in &SIZES {
        let x0: Vec<u32> = make_agents(n).iter().map(|agent| agent.state).collect();
        let (mut checked, hc) = g3_checked(device, n as u32).expect("the checked frame builds");
        let (mut plain, hp) = g3_plain(device, n as u32).expect("the opted-out frame builds");
        let _ = device.take_debug_launches();
        let (_, a) = g3_round(&mut checked, &hc, Some((&cells, &x0)));
        let launches = device.take_debug_launches();
        let (_, b) = g3_round(&mut plain, &hp, Some((&cells, &x0)));
        let opted_out = device.take_debug_launches();
        assert!(a == b, "g3 n = {n}: the two frames' outputs differ");
        assert!(
            a.iter().any(|word| *word != 0),
            "g3 n = {n}: the frame wrote nothing"
        );
        assert!(opted_out.is_empty(), "the opted-out frame reports nothing");
        if debug_build {
            assert_eq!(launches.len(), 8, "one report per checked stage");
            assert!(
                launches.iter().all(|launch| launch.report.is_clean()),
                "g3 n = {n}: a fault was recorded: {launches:?}"
            );
        } else {
            assert!(launches.is_empty());
        }
        println!(
            "\nS1G g3 n = {n}: outputs of both frames equal; {} reports from the checked frame, none from the opted-out one",
            launches.len()
        );
        // The clocks leave idle.
        for _ in 0..40 {
            g3_round(&mut plain, &hp, None);
        }
        let (checked_series, plain_series) = paired(
            || {
                let (time, _) = g3_round(&mut checked, &hc, None);
                let _ = device.take_debug_launches();
                time
            },
            || g3_round(&mut plain, &hp, None).0,
        );
        let ratio = checked_series.median() / plain_series.median();
        worst = worst.max(ratio);
        let runs = |series: &Series| -> String {
            series
                .repeat_medians()
                .iter()
                .map(|value| format!("{value:.2}"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        println!(
            "S1G g3 n={n} 8 stages: checked runs [{}] median {:.2} us; opted out runs [{}] median {:.2} us; ratio {ratio:.3}",
            runs(&checked_series),
            checked_series.median(),
            runs(&plain_series),
            plain_series.median()
        );
    }
    println!("\nS1G worst ratio g3 {worst:.3}");
    println!(
        "S1G rule 2 g3: {} (a cell above 1.5x fires it; worst {worst:.3})",
        if worst > 1.5 {
            "FIRES"
        } else {
            "does not fire"
        }
    );
}
