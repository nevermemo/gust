//! `gust-bench fusion`: the rows of the fused pair (pf.sib M, slice 1). Arms: F (the pair as one fused kernel, written by
//! hand through the hidden `fused(..)` clause), U (the same stages unfused, what `fuse(off)` will run) and U2 (a second
//! copy of U, the A/A control). Forms: A (two `u32` siblings that share both inputs, light or heavy), A4 (four siblings,
//! fused as two pairs, light) and B (a pair whose second result is a struct row: `u32` + `Row` and `f32` + `Row`).
//!
//! ```text
//! gust-bench fusion run   --out FILE [--adapter NAME] [--cells early|full] [--sizes N,N] [--rounds N] [--seed N]
//!                         [--frames N] [--warmup N]
//! gust-bench fusion probe --out FILE [--adapter NAME]
//! ```
//!
//! `--sizes` replaces the sizes of every cell (counts of rows; a number below 64 is a power of two: `22` is 2^22).
//! Protocols (the closing series' rule, section 1.7 of the ruling): at N >= 2^20 a visit is one frame behind a scrub of
//! 256 MB (a read-modify-write of four 64 MB buffers in its own submission), timed at level `Frame` (the first pass's
//! begin to the last pass's end); at N < 2^20 a visit is `--frames` consecutive frames (default 200) after `--warmup`
//! (default 20) unmeasured ones, no scrub, and its value is the median frame, in GPU time and in host time (the call's
//! begin to the last ticket resolved). Rounds visit the three arms in a seeded order; the arms are created in an order
//! that rotates with the cell and the seed, each on a device of its own (own pipelines). Before any timing, on the arms about to be
//! timed, the whole buffers of F are compared with U's (and U2's with U's) and with
//! the CPU twin's batch (which runs the pair as its members): a mismatch voids the cell. `fusion probe` is the speed-state
//! probe: Form A light, arm U, 2^22 rows, own device, scrub from another device, after the throwaway warm cell and a read frame, 3 unmeasured then 30 visits.

use std::{
    fmt::Display,
    sync::Arc,
    time::{Duration, Instant},
};

#[cfg(gust_dual)]
use gust::cpu::CpuDevice;
use gust::{
    batch::{Batch, BatchDevice, D1, Error, FrameTiming, Stage},
    gpu_batch, gpu_task,
};
use gust_wgpu::HeadlessDevice;
use serde_json::{Value, json};

use crate::{adapter, backend::BenchResult};

mod row_type {
    /// The struct row of Form B: a float and two words, std430-compatible.
    #[derive(Clone, Copy, Debug, PartialEq, gust::GpuStruct)]
    #[repr(C)]
    pub struct Row {
        pub life: f32,
        pub flags: u32,
        pub tag: u32,
    }
}

use row_type::Row;

/// The struct input of Form B at row `i`: exact in `f32` and in words.
fn row_value(i: u32) -> Row {
    Row {
        life: ((i * 7 + 1) % 61) as f32 * 0.125,
        flags: (i * 7 + 14) % 1000,
        tag: (i * 3 + 5) % 1000,
    }
}

const USAGE: &str = "usage: gust-bench fusion run --out FILE [--adapter NAME] [--cells early|full] [--sizes N,N] [--rounds N] [--seed N] [--frames N] [--warmup N]\n       gust-bench fusion probe --out FILE [--adapter NAME]";

/// The rounds of a cell (the spike's), and the frames of a small-size visit.
const ROUNDS: usize = 30;
const FRAMES: usize = 200;
const WARMUP: usize = 20;
/// The words of each of the four scrub buffers: 4 x 2^24 words is 256 MB, read and written.
const SCRUB_WORDS: u32 = 1 << 24;
/// Rows from this count on are timed one frame per visit behind a scrub.
const LARGE: u32 = 1 << 20;
/// The A/A band: a cell is void for a quantity when `|U2 / U - 1|` is above it.
const BAND: f64 = 0.03;

fn text<E: Display>(error: E) -> String {
    error.to_string()
}

// ---- the elements ----

/// A column element of the forms: `u32` or `f32`, with the value of column `col` at row `i` (exact in both) and the bits
/// a whole-buffer comparison uses.
trait Elem: gust::GpuPod + Copy + Send + 'static {
    fn value(col: u32, i: u32) -> Self;
    fn bits(self) -> u32;
}

impl Elem for u32 {
    fn value(col: u32, i: u32) -> Self {
        (i * 7 + col * 13 + 1) % 1000
    }
    fn bits(self) -> u32 {
        self
    }
}

impl Elem for f32 {
    fn value(col: u32, i: u32) -> Self {
        ((i * 7 + col * 13 + 1) % 61) as f32 * 0.125 + col as f32
    }
    fn bits(self) -> u32 {
        self.to_bits()
    }
}

// ---- the arms ----

/// What one frame of an arm gave.
struct Frame {
    /// The GPU time of the frame (`FrameTimes::span`); `None` on an adapter without timestamp queries and on the twin.
    span: Option<Duration>,
    /// From the call's begin to the last ticket resolved (or the frame complete, when no ticket was taken).
    host: Duration,
    /// The whole buffers of the results, as words, in the order of the arm's outputs; empty when no ticket was taken.
    outputs: Vec<Vec<u32>>,
}

/// A built batch of one form on one device, which runs frames.
trait Arm {
    fn frame(&mut self, read: bool) -> BenchResult<Frame>;
    /// The names of the passes of one frame (level `Passes` arms only): the structural dispatch count of the form.
    fn passes(&mut self) -> BenchResult<Option<Vec<String>>>;
    /// The names of the batch's passes (a fused pair is one, `a+b`), whatever the device: what the build made.
    #[cfg(gust_dual)]
    fn pass_names(&self) -> Vec<String>;
}

/// The batch of a form: `ins` are the shared input columns (written by the first frame), `outs` the results of the
/// element type, `rows` the struct results.
struct Built<D: BatchDevice, T: Elem> {
    batch: Batch<D>,
    n: u32,
    ins: Vec<Stage<T, D1>>,
    outs: Vec<Stage<T, D1>>,
    rows: Vec<Stage<Row, D1>>,
    /// The shared struct input of Form B (written by the first frame).
    row_in: Option<Stage<Row, D1>>,
    written: bool,
}

impl<D: BatchDevice, T: Elem> Arm for Built<D, T>
where
    D::Buffer<T>: 'static,
    D::Buffer<Row>: 'static,
{
    fn frame(&mut self, read: bool) -> BenchResult<Frame> {
        let start = Instant::now();
        let mut run = pollster::block_on(self.batch.begin()).map_err(text)?;
        if !self.written {
            for (col, stage) in self.ins.iter().enumerate() {
                let column: Vec<T> = (0..self.n).map(|i| T::value(col as u32, i)).collect();
                run.write(stage, &column).map_err(text)?;
            }
            if let Some(stage) = &self.row_in {
                let column: Vec<Row> = (0..self.n).map(row_value).collect();
                run.write(stage, &column).map_err(text)?;
            }
            self.written = true;
        }
        let mut tickets = Vec::new();
        let mut row_tickets = Vec::new();
        if read {
            for stage in &self.outs {
                tickets.push(run.ticket(stage).map_err(text)?);
            }
            for stage in &self.rows {
                row_tickets.push(run.ticket(stage).map_err(text)?);
            }
        }
        let time = run.time();
        let submitted = run.submit().map_err(text)?;
        submitted.wait().map_err(text)?;
        // The raw results: the clock stops when the last ticket has resolved, before anything is converted.
        let mut raw = Vec::new();
        for ticket in tickets {
            raw.push(pollster::block_on(ticket).map_err(text)?);
        }
        let mut raw_rows = Vec::new();
        for ticket in row_tickets {
            raw_rows.push(pollster::block_on(ticket).map_err(text)?);
        }
        let host = start.elapsed();
        let mut outputs: Vec<Vec<u32>> = raw
            .into_iter()
            .map(|values| values.into_iter().map(Elem::bits).collect())
            .collect();
        for values in raw_rows {
            outputs.push(
                values
                    .into_iter()
                    .flat_map(|row| [row.life.to_bits(), row.flags, row.tag])
                    .collect(),
            );
        }
        let span = pollster::block_on(time)
            .map_err(text)?
            .map(|times| times.span);
        Ok(Frame {
            span,
            host,
            outputs,
        })
    }

    #[cfg(gust_dual)]
    fn pass_names(&self) -> Vec<String> {
        self.batch.pass_names()
    }
    fn passes(&mut self) -> BenchResult<Option<Vec<String>>> {
        let mut run = pollster::block_on(self.batch.begin()).map_err(text)?;
        let time = run.time();
        let submitted = run.submit().map_err(text)?;
        submitted.wait().map_err(text)?;
        Ok(pollster::block_on(time).map_err(text)?.map(|times| {
            times
                .passes
                .iter()
                .map(|pass| pass.stages.join(","))
                .collect()
        }))
    }
}

// ---- the builds ----

/// The forms on one device type. Each function builds the batch of a form; `fused` picks the hidden fused clause (the
/// device may still run the members: the CPU twin always does) or the stages written one by one.
macro_rules! forms {
    ($device:ty) => {
        /// Form A: two `u32` siblings that share both inputs.
        pub(super) fn form_a(
            device: &Arc<$device>,
            n: u32,
            heavy: bool,
            fused: bool,
            level: FrameTiming,
        ) -> Result<Built<$device, u32>, Error> {
            let (batch, (ins, outs)) = gust::batch::build("form a", device, 1, |b| {
                b.frame_timing(level);
                b.next_name("x");
                let x = b.input::<u32, _>(n);
                b.next_name("y");
                let y = b.input::<u32, _>(n);
                let (p, q) = match (heavy, fused) {
                    (false, true) => gpu_task!(
                        batch(b, "p"); fused("q");
                        n, [x: Stage<u32>, y: Stage<u32>], |i| -> u32 { (x[i] + 3u32) * (y[i] + 7u32) },
                        n, [x: Stage<u32>, y: Stage<u32>], |i| -> u32 { (x[i] + 11u32) * (y[i] + 13u32) }
                    ),
                    (false, false) => (
                        gpu_task!(batch(b, "p"); n, [x: Stage<u32>, y: Stage<u32>], |i| -> u32 { (x[i] + 3u32) * (y[i] + 7u32) }),
                        gpu_task!(batch(b, "q"); n, [x: Stage<u32>, y: Stage<u32>], |i| -> u32 { (x[i] + 11u32) * (y[i] + 13u32) }),
                    ),
                    (true, true) => gpu_task!(
                        batch(b, "p"); fused("q");
                        n, [x: Stage<u32>, y: Stage<u32>], |i| -> u32 {
                            let mut v = x[i] % 65521u32;
                            for _k in 0u32..64u32 { v = (v * 3u32 + y[i]) % 65521u32; }
                            v
                        },
                        n, [x: Stage<u32>, y: Stage<u32>], |i| -> u32 {
                            let mut v = y[i] % 65521u32;
                            for _k in 0u32..64u32 { v = (v * 5u32 + x[i]) % 65521u32; }
                            v
                        }
                    ),
                    (true, false) => (
                        gpu_task!(batch(b, "p"); n, [x: Stage<u32>, y: Stage<u32>], |i| -> u32 {
                            let mut v = x[i] % 65521u32;
                            for _k in 0u32..64u32 { v = (v * 3u32 + y[i]) % 65521u32; }
                            v
                        }),
                        gpu_task!(batch(b, "q"); n, [x: Stage<u32>, y: Stage<u32>], |i| -> u32 {
                            let mut v = y[i] % 65521u32;
                            for _k in 0u32..64u32 { v = (v * 5u32 + x[i]) % 65521u32; }
                            v
                        }),
                    ),
                };
                for handle in [&x, &y, &p, &q] {
                    b.expose(handle);
                }
                (vec![x, y], vec![p, q])
            })?;
            Ok(Built { batch, n, ins, outs, rows: Vec::new(), row_in: None, written: false })
        }

        /// Form A4: four light siblings that share both inputs, fused as two pairs.
        pub(super) fn form_a4(
            device: &Arc<$device>,
            n: u32,
            fused: bool,
            level: FrameTiming,
        ) -> Result<Built<$device, u32>, Error> {
            let (batch, (ins, outs)) = gust::batch::build("form a4", device, 1, |b| {
                b.frame_timing(level);
                b.next_name("x");
                let x = b.input::<u32, _>(n);
                b.next_name("y");
                let y = b.input::<u32, _>(n);
                let (p, q, r, s) = if fused {
                    let (p, q) = gpu_task!(
                        batch(b, "p"); fused("q");
                        n, [x: Stage<u32>, y: Stage<u32>], |i| -> u32 { (x[i] + 3u32) * (y[i] + 7u32) },
                        n, [x: Stage<u32>, y: Stage<u32>], |i| -> u32 { (x[i] + 11u32) * (y[i] + 13u32) }
                    );
                    let (r, s) = gpu_task!(
                        batch(b, "r"); fused("s");
                        n, [x: Stage<u32>, y: Stage<u32>], |i| -> u32 { (x[i] + 17u32) * (y[i] + 19u32) },
                        n, [x: Stage<u32>, y: Stage<u32>], |i| -> u32 { (x[i] + 23u32) * (y[i] + 29u32) }
                    );
                    (p, q, r, s)
                } else {
                    (
                        gpu_task!(batch(b, "p"); n, [x: Stage<u32>, y: Stage<u32>], |i| -> u32 { (x[i] + 3u32) * (y[i] + 7u32) }),
                        gpu_task!(batch(b, "q"); n, [x: Stage<u32>, y: Stage<u32>], |i| -> u32 { (x[i] + 11u32) * (y[i] + 13u32) }),
                        gpu_task!(batch(b, "r"); n, [x: Stage<u32>, y: Stage<u32>], |i| -> u32 { (x[i] + 17u32) * (y[i] + 19u32) }),
                        gpu_task!(batch(b, "s"); n, [x: Stage<u32>, y: Stage<u32>], |i| -> u32 { (x[i] + 23u32) * (y[i] + 29u32) }),
                    )
                };
                for handle in [&x, &y, &p, &q, &r, &s] {
                    b.expose(handle);
                }
                (vec![x, y], vec![p, q, r, s])
            })?;
            Ok(Built { batch, n, ins, outs, rows: Vec::new(), row_in: None, written: false })
        }

        /// Form B with `u32` results: one shared struct input read by a `u32` stage and a stage that returns a whole
        /// row (the repository candidates' shape: `rows[i]` in, a `u32` and a `Row` out).
        pub(super) fn form_b_u32(
            device: &Arc<$device>,
            n: u32,
            fused: bool,
            level: FrameTiming,
        ) -> Result<Built<$device, u32>, Error> {
            let (batch, (row_in, outs, rows)) = gust::batch::build("form b u32", device, 1, |b| {
                b.frame_timing(level);
                b.next_name("rows");
                let rows = b.input::<Row, _>(n);
                let (p, r) = if fused {
                    gpu_task!(
                        batch(b, "p"); fused("r"); enums { pub struct Row { pub life: f32, pub flags: u32, pub tag: u32 } }
                        n, [rows: Stage<Row>], |i| -> u32 { (rows[i].flags + 3u32) * (rows[i].tag + 7u32) },
                        n, [rows: Stage<Row>], |i| -> Row { Row { life: rows[i].life, flags: rows[i].tag, tag: rows[i].flags } }
                    )
                } else {
                    (
                        gpu_task!(batch(b, "p"); enums { pub struct Row { pub life: f32, pub flags: u32, pub tag: u32 } }
                            n, [rows: Stage<Row>], |i| -> u32 { (rows[i].flags + 3u32) * (rows[i].tag + 7u32) }),
                        gpu_task!(batch(b, "r"); enums { pub struct Row { pub life: f32, pub flags: u32, pub tag: u32 } }
                            n, [rows: Stage<Row>], |i| -> Row { Row { life: rows[i].life, flags: rows[i].tag, tag: rows[i].flags } }),
                    )
                };
                b.expose(&rows);
                b.expose(&p);
                b.expose(&r);
                (rows, vec![p], vec![r])
            })?;
            Ok(Built { batch, n, ins: Vec::new(), outs, rows, row_in: Some(row_in), written: false })
        }

        /// Form B with `f32` results: the same shared struct input, an `f32` stage and a row stage.
        pub(super) fn form_b_f32(
            device: &Arc<$device>,
            n: u32,
            fused: bool,
            level: FrameTiming,
        ) -> Result<Built<$device, f32>, Error> {
            let (batch, (row_in, outs, rows)) = gust::batch::build("form b f32", device, 1, |b| {
                b.frame_timing(level);
                b.next_name("rows");
                let rows = b.input::<Row, _>(n);
                let (p, r) = if fused {
                    gpu_task!(
                        batch(b, "p"); fused("r"); enums { pub struct Row { pub life: f32, pub flags: u32, pub tag: u32 } }
                        n, [rows: Stage<Row>], |i| -> f32 { rows[i].life * 2.5f32 + 1.0f32 },
                        n, [rows: Stage<Row>], |i| -> Row { Row { life: rows[i].life + 1.0f32, flags: rows[i].flags + 1u32, tag: rows[i].tag } }
                    )
                } else {
                    (
                        gpu_task!(batch(b, "p"); enums { pub struct Row { pub life: f32, pub flags: u32, pub tag: u32 } }
                            n, [rows: Stage<Row>], |i| -> f32 { rows[i].life * 2.5f32 + 1.0f32 }),
                        gpu_task!(batch(b, "r"); enums { pub struct Row { pub life: f32, pub flags: u32, pub tag: u32 } }
                            n, [rows: Stage<Row>], |i| -> Row { Row { life: rows[i].life + 1.0f32, flags: rows[i].flags + 1u32, tag: rows[i].tag } }),
                    )
                };
                b.expose(&rows);
                b.expose(&p);
                b.expose(&r);
                (rows, vec![p], vec![r])
            })?;
            Ok(Built { batch, n, ins: Vec::new(), outs, rows, row_in: Some(row_in), written: false })
        }
    };
}

mod on_gpu {
    use super::*;
    forms!(HeadlessDevice);
}

/// The CPU twin's builds exist only in a `--cfg gust_dual` build (D26), the build the closing series uses.
#[cfg(gust_dual)]
mod on_cpu {
    use super::*;
    forms!(CpuDevice);
}

// ---- the cells ----

#[derive(Clone, Copy, PartialEq, Eq)]
enum Form {
    ALight,
    AHeavy,
    A4,
    BU32,
    BF32,
}

impl Form {
    fn name(self) -> &'static str {
        match self {
            Self::ALight => "A-light",
            Self::AHeavy => "A-heavy",
            Self::A4 => "A4-light",
            Self::BU32 => "B-u32+Row",
            Self::BF32 => "B-f32+Row",
        }
    }

    /// The batch of this form on the GPU: `fused` is the F arm.
    fn gpu(
        self,
        device: &Arc<HeadlessDevice>,
        n: u32,
        fused: bool,
        level: FrameTiming,
    ) -> BenchResult<Box<dyn Arm>> {
        Ok(match self {
            Self::ALight => Box::new(on_gpu::form_a(device, n, false, fused, level).map_err(text)?),
            Self::AHeavy => Box::new(on_gpu::form_a(device, n, true, fused, level).map_err(text)?),
            Self::A4 => Box::new(on_gpu::form_a4(device, n, fused, level).map_err(text)?),
            Self::BU32 => Box::new(on_gpu::form_b_u32(device, n, fused, level).map_err(text)?),
            Self::BF32 => Box::new(on_gpu::form_b_f32(device, n, fused, level).map_err(text)?),
        })
    }

    /// The same batch on the CPU twin: on a plain `CpuDevice` it runs the pair as its members (the reference of the whole
    /// buffers), on one made with `fusing()` it runs the fused kernel.
    #[cfg(gust_dual)]
    fn cpu(self, device: &Arc<CpuDevice>, n: u32) -> BenchResult<Box<dyn Arm>> {
        let level = FrameTiming::Off;
        Ok(match self {
            Self::ALight => Box::new(on_cpu::form_a(device, n, false, true, level).map_err(text)?),
            Self::AHeavy => Box::new(on_cpu::form_a(device, n, true, true, level).map_err(text)?),
            Self::A4 => Box::new(on_cpu::form_a4(device, n, true, level).map_err(text)?),
            Self::BU32 => Box::new(on_cpu::form_b_u32(device, n, true, level).map_err(text)?),
            Self::BF32 => Box::new(on_cpu::form_b_f32(device, n, true, level).map_err(text)?),
        })
    }
}

#[derive(Clone, Copy)]
struct Cell {
    form: Form,
    n: u32,
}

impl Cell {
    fn id(&self) -> String {
        format!("{}-n{}", self.form.name(), self.n)
    }
}

/// The closing series' cells: Form A and A4 at the sizes of the ruling, Form B at its own. `early` is the early gate's:
/// Form A light at 2^22 and 2^24.
fn cells(set: &str, sizes: Option<&[u32]>) -> BenchResult<Vec<Cell>> {
    let power = |k: u32| 1u32 << k;
    let mut all = Vec::new();
    match set {
        "early" => {
            for k in [22, 24] {
                all.push(Cell {
                    form: Form::ALight,
                    n: power(k),
                });
            }
        }
        "full" => {
            for form in [Form::ALight, Form::AHeavy] {
                for k in [10, 14, 16, 20, 22, 24] {
                    all.push(Cell { form, n: power(k) });
                }
            }
            for k in [10, 20, 24] {
                all.push(Cell {
                    form: Form::A4,
                    n: power(k),
                });
            }
            for form in [Form::BU32, Form::BF32] {
                for n in [1000, power(16), power(20), power(22), power(24)] {
                    all.push(Cell { form, n });
                }
            }
        }
        other => return Err(format!("--cells is early or full, not `{other}`").into()),
    }
    if let Some(sizes) = sizes {
        // The sizes replace the cells' own: each form of the set once per size.
        let mut forms: Vec<Form> = Vec::new();
        for cell in &all {
            if !forms.contains(&cell.form) {
                forms.push(cell.form);
            }
        }
        all = forms
            .into_iter()
            .flat_map(|form| sizes.iter().map(move |&n| Cell { form, n }))
            .collect();
    }
    Ok(all)
}

// ---- the scrub ----

/// A read-modify-write of 256 MB in a submission of its own, so that the next frame starts from cold caches.
struct Scrub {
    batch: Batch<HeadlessDevice>,
    flag: Stage<u32, D1>,
}

impl Scrub {
    fn new(device: &Arc<HeadlessDevice>) -> BenchResult<Self> {
        let (batch, (_p, _q, _r, _t, flag)) = gpu_batch!("scrub", on(device); in_flight(1); |b| {
            let s0 = b.input::<u32>(SCRUB_WORDS);
            let s1 = b.input::<u32>(SCRUB_WORDS);
            let s2 = b.input::<u32>(SCRUB_WORDS);
            let s3 = b.input::<u32>(SCRUB_WORDS);
            let p = gpu_task!(&mut s0, |i| { s0[i] = s0[i] * 3u32 + 1u32; });
            let q = gpu_task!(&mut s1, |i| { s1[i] = s1[i] * 3u32 + 1u32; });
            let r = gpu_task!(&mut s2, |i| { s2[i] = s2[i] * 3u32 + 1u32; });
            let t = gpu_task!(&mut s3, |i| { s3[i] = s3[i] * 3u32 + 1u32; });
            let flag = gpu_task!(1u32, [p: Stage<u32>, q: Stage<u32>, r: Stage<u32>, t: Stage<u32>], |i| -> u32 { p[i] + q[i] + r[i] + t[i] });
            (p, q, r, t, flag)
        })
        .map_err(text)?;
        Ok(Self { batch, flag })
    }

    fn run(&mut self) -> BenchResult<()> {
        let mut run = pollster::block_on(self.batch.begin()).map_err(text)?;
        let ticket = run.ticket(&self.flag).map_err(text)?;
        let submitted = run.submit().map_err(text)?;
        submitted.wait().map_err(text)?;
        pollster::block_on(ticket).map_err(text)?;
        Ok(())
    }
}

// ---- statistics ----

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

fn nanos(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1e9
}

/// A small seeded generator (SplitMix64), for the order of the arms.
struct Seeded(u64);

impl Seeded {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn shuffle<T>(&mut self, values: &mut [T]) {
        for k in (1..values.len()).rev() {
            let j = (self.next() % (k as u64 + 1)) as usize;
            values.swap(k, j);
        }
    }
}

/// What a visit of one arm measured: the GPU time and the host time, in nanoseconds.
#[derive(Clone, Copy)]
struct Visit {
    gpu: Option<f64>,
    host: f64,
}

// ---- one cell ----

struct Options {
    out: String,
    adapter: Option<String>,
    cells: String,
    sizes: Option<Vec<u32>>,
    rounds: usize,
    seed: u64,
    frames: usize,
    warmup: usize,
}

fn parse(args: &[String]) -> BenchResult<Options> {
    let mut options = Options {
        out: String::new(),
        adapter: None,
        cells: "early".to_owned(),
        sizes: None,
        rounds: ROUNDS,
        seed: 1,
        frames: FRAMES,
        warmup: WARMUP,
    };
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        let mut value = || -> BenchResult<&String> {
            args.next()
                .ok_or_else(|| format!("{flag} needs a value\n{USAGE}").into())
        };
        match flag.as_str() {
            "--out" => options.out = value()?.clone(),
            "--adapter" => options.adapter = Some(value()?.clone()),
            "--cells" => options.cells = value()?.clone(),
            "--sizes" => {
                let mut sizes = Vec::new();
                for part in value()?.split(',') {
                    let number: u32 = part.trim().parse().map_err(text)?;
                    sizes.push(if number < 64 { 1u32 << number } else { number });
                }
                options.sizes = Some(sizes);
            }
            "--rounds" => options.rounds = value()?.parse().map_err(text)?,
            "--seed" => options.seed = value()?.parse().map_err(text)?,
            "--frames" => options.frames = value()?.parse().map_err(text)?,
            "--warmup" => options.warmup = value()?.parse().map_err(text)?,
            other => return Err(format!("unknown option `{other}`\n{USAGE}").into()),
        }
    }
    if options.out.is_empty() {
        return Err(format!("--out is required\n{USAGE}").into());
    }
    if options.rounds == 0 || options.frames == 0 {
        return Err("--rounds and --frames are at least 1".into());
    }
    Ok(options)
}

fn device_for(options: &Options) -> BenchResult<(Arc<HeadlessDevice>, Value)> {
    // The adapter's own limits and optional features: the rows need its timestamp queries.
    let device = match options.adapter.as_deref() {
        Some(name) => {
            HeadlessDevice::with_options(adapter::select(name)?.options(true)).map_err(text)?
        }
        None => HeadlessDevice::with_options(gust_wgpu::DeviceOptions::default()).map_err(text)?,
    };
    let record = adapter::info_record(device.adapter_info());
    Ok((Arc::new(device), record))
}

/// One visit of an arm, as the cell's protocol says.
fn visit(
    arm: &mut dyn Arm,
    scrub: &mut Scrub,
    large: bool,
    options: &Options,
) -> BenchResult<Visit> {
    if large {
        scrub.run()?;
        let frame = arm.frame(false)?;
        return Ok(Visit {
            gpu: frame.span.map(nanos),
            host: nanos(frame.host),
        });
    }
    for _ in 0..options.warmup {
        arm.frame(true)?;
    }
    let (mut gpu, mut host) = (Vec::new(), Vec::new());
    for _ in 0..options.frames {
        let frame = arm.frame(true)?;
        if let Some(span) = frame.span {
            gpu.push(nanos(span));
        }
        host.push(nanos(frame.host));
    }
    Ok(Visit {
        gpu: (!gpu.is_empty()).then(|| median(&gpu)),
        host: median(&host),
    })
}

/// The per-round ratio of `numerator` to `denominator` over the rounds, and its median.
fn ratio(
    rounds: &[[Option<f64>; 3]],
    numerator: usize,
    denominator: usize,
) -> (Vec<f64>, Option<f64>) {
    let per_round: Vec<f64> = rounds
        .iter()
        .filter_map(|round| Some(round[numerator]? / round[denominator]?))
        .collect();
    let value = (!per_round.is_empty()).then(|| median(&per_round));
    (per_round, value)
}

/// The GPU and the host value of each arm in a round.
type Round = ([Option<f64>; 3], [Option<f64>; 3]);

/// One round: the three arms visited in a seeded order. Returns the GPU and the host value of each arm.
fn round(
    arms: &mut [Box<dyn Arm>],
    scrub: &mut Scrub,
    large: bool,
    options: &Options,
    random: &mut Seeded,
) -> BenchResult<Round> {
    let mut visits = [0usize, 1, 2];
    random.shuffle(&mut visits);
    let (mut gpu, mut host) = ([None; 3], [None; 3]);
    for arm in visits {
        let seen = visit(arms[arm].as_mut(), scrub, large, options)?;
        gpu[arm] = seen.gpu;
        host[arm] = Some(seen.host);
    }
    Ok((gpu, host))
}

/// The whole buffers of the three arms (one read frame each), in the order F, U, U2.
fn read_all(arms: &mut [Box<dyn Arm>]) -> BenchResult<Vec<Vec<Vec<u32>>>> {
    arms.iter_mut()
        .map(|arm| Ok(arm.frame(true)?.outputs))
        .collect()
}

/// The unmeasured rounds before the timed ones (the spike's three).
const WARM_ROUNDS: usize = 3;

/// Close a cell's devices: every holder of them is gone (the arms and the scrub are dropped first), and each device is
/// taken out of its `Arc` and dropped here, so that the drop has happened when this returns.
fn release(devices: Vec<Arc<HeadlessDevice>>) -> BenchResult<()> {
    for device in devices {
        let device = Arc::try_unwrap(device)
            .map_err(|_| "a device of the cell is still held after the cell")?;
        drop(device);
    }
    Ok(())
}

fn run_cell(cell: Cell, index: usize, rounds: usize, options: &Options) -> BenchResult<Value> {
    let id = cell.id();
    eprintln!("cell {id}");
    // The devices of the cell (one per arm and one for the scrub) are opened on the same adapter, with the same limits
    // and features, in an order that rotates with the cell and the seed, and stay alive from the first warm-up round to
    // the last timed round. Each arm has its own pipelines (U2 is not served by U's), and the first-created variant of an
    // adapter is not always the same one. The first build of each arm is the one timed.
    let mut order = [0usize, 1, 2, 3];
    order.rotate_left((index + options.seed as usize) % 4);
    let mut created: Vec<(usize, Arc<HeadlessDevice>, Box<dyn Arm>)> = Vec::new();
    let mut scrub: Option<(Scrub, Arc<HeadlessDevice>)> = None;
    let mut build_ms = [0.0f64; 3];
    for slot in order {
        let (device, _) = device_for(options)?;
        if slot == 3 {
            scrub = Some((Scrub::new(&device)?, device));
            continue;
        }
        let started = Instant::now();
        let built = cell
            .form
            .gpu(&device, cell.n, slot == 0, FrameTiming::Frame)?;
        build_ms[slot] = started.elapsed().as_secs_f64() * 1e3;
        created.push((slot, device, built));
    }
    created.sort_by_key(|(arm, _, _)| *arm);
    let mut devices: Vec<Arc<HeadlessDevice>> = created
        .iter()
        .map(|(_, device, _)| device.clone())
        .collect();
    let mut arms: Vec<Box<dyn Arm>> = created.into_iter().map(|(_, _, built)| built).collect();
    let (mut scrub, scrub_device) = scrub.ok_or("the scrub device was not opened")?;
    let value = measure(
        cell, index, rounds, options, &mut arms, &mut scrub, &devices, build_ms,
    );
    drop(arms);
    drop(scrub);
    devices.push(scrub_device);
    release(devices)?;
    value
}

#[allow(clippy::too_many_arguments)]
fn measure(
    cell: Cell,
    index: usize,
    rounds_wanted: usize,
    options: &Options,
    arms: &mut [Box<dyn Arm>],
    scrub: &mut Scrub,
    devices: &[Arc<HeadlessDevice>],
    build_ms: [f64; 3],
) -> BenchResult<Value> {
    let id = cell.id();
    // The whole buffers, on the arms about to be timed, before any timing: F against U, U2 against U, and F against
    // the CPU twin's batch (the members) and against the twin's fused kernel.
    let first = read_all(arms)?;
    let f_vs_u = first[0] == first[1];
    let u2_vs_u = first[2] == first[1];
    let (f_vs_cpu, f_vs_cpu_fused) = against_twin(cell, &first[0])?;
    // The structural count: the passes of one frame of each of F and U (level `Passes`).
    let passes = |fused: bool, device: &Arc<HeadlessDevice>| -> BenchResult<Option<Vec<String>>> {
        cell.form
            .gpu(device, cell.n, fused, FrameTiming::Passes)?
            .passes()
    };
    let (passes_f, passes_u) = (passes(true, &devices[0])?, passes(false, &devices[1])?);
    if !(f_vs_u && u2_vs_u && f_vs_cpu != Some(false) && f_vs_cpu_fused != Some(false)) {
        return Ok(json!({
            "id": id, "form": cell.form.name(), "n": cell.n,
            "correct": { "f_vs_u": f_vs_u, "u2_vs_u": u2_vs_u, "f_vs_cpu": f_vs_cpu, "f_vs_cpu_fused": f_vs_cpu_fused },
            "void": "the whole buffers of F differ from U's or the CPU twin's, or U2's from U's",
        }));
    }
    let large = cell.n >= LARGE;
    let mut random = Seeded(options.seed ^ (u64::from(cell.n) << 8) ^ index as u64);
    // Three unmeasured rounds, then the timed ones (the spike's protocol).
    for _ in 0..WARM_ROUNDS {
        round(arms, scrub, large, options, &mut random)?;
    }
    let mut gpu_rounds: Vec<[Option<f64>; 3]> = Vec::new();
    let mut host_rounds: Vec<[Option<f64>; 3]> = Vec::new();
    for _ in 0..rounds_wanted {
        let (gpu, host) = round(arms, scrub, large, options, &mut random)?;
        gpu_rounds.push(gpu);
        host_rounds.push(host);
    }
    // The check once more after the last round: the buffers are still the ones before the timing.
    let after = read_all(arms)?;
    let still_correct = after == first;
    let quantity = |rounds: &[[Option<f64>; 3]]| -> Value {
        let (r_rounds, r) = ratio(rounds, 0, 1);
        let (_, aa) = ratio(rounds, 2, 1);
        let valid = aa.is_some_and(|aa| (aa - 1.0).abs() <= BAND);
        let medians: Vec<Option<f64>> = (0..3)
            .map(|arm| {
                let values: Vec<f64> = rounds.iter().filter_map(|round| round[arm]).collect();
                (!values.is_empty()).then(|| median(&values))
            })
            .collect();
        json!({
            "median_ns": { "F": medians[0], "U": medians[1], "U2": medians[2] },
            "R": r, "R_rounds": r_rounds, "U2_over_U": aa, "valid": valid,
            "rounds": rounds.iter().map(|round| json!({"F": round[0], "U": round[1], "U2": round[2]})).collect::<Vec<_>>(),
        })
    };
    let (gpu, host) = (quantity(&gpu_rounds), quantity(&host_rounds));
    let mut cell_json = json!({
        "id": id, "form": cell.form.name(), "n": cell.n,
        "protocol": if large { "scrub, one frame per visit" } else { "steady state, median frame of a visit" },
        "correct": { "f_vs_u": f_vs_u, "u2_vs_u": u2_vs_u, "f_vs_cpu": f_vs_cpu, "f_vs_cpu_fused": f_vs_cpu_fused, "after_last_round": still_correct },
        "dispatches_per_frame": { "F": passes_f.as_ref().map(Vec::len), "U": passes_u.as_ref().map(Vec::len) },
        "passes": { "F": passes_f, "U": passes_u },
        "build_ms": { "F": build_ms[0], "U": build_ms[1], "U2": build_ms[2] },
        "gpu_R": gpu["R"], "gpu_valid": gpu["valid"], "gpu_U_ns": gpu["median_ns"]["U"], "host_R": host["R"], "host_valid": host["valid"],
        "gpu": gpu,
        "host": host,
    });
    if !still_correct {
        cell_json["void"] = json!(
            "the whole buffers changed between the check before the timing and the one after the last round"
        );
    }
    Ok(cell_json)
}

/// F's whole buffers against the CPU twin's: the batch on a twin that runs the pair as its members, and on one that runs
/// the fused kernel. `None` for both in a build without the twin (`--cfg gust_dual`); `run` refuses such a build.
#[cfg(gust_dual)]
fn against_twin(cell: Cell, fused: &[Vec<u32>]) -> BenchResult<(Option<bool>, Option<bool>)> {
    let mut members = cell.form.cpu(&Arc::new(CpuDevice::new()), cell.n)?;
    let mut kernel = cell
        .form
        .cpu(&Arc::new(CpuDevice::new().fusing()), cell.n)?;
    // A check that ran unfused proves nothing: the twin's passes must hold a joined `x+y` name whose two parts are
    // names of the members' passes, and the members' build must hold no joined name.
    let kernel_names = kernel.pass_names();
    let member_names = members.pass_names();
    let joined = kernel_names.iter().any(|name| {
        name.split_once('+').is_some_and(|(a, b)| {
            member_names.iter().any(|m| m == a) && member_names.iter().any(|m| m == b)
        })
    });
    if !joined || member_names.iter().any(|name| name.contains('+')) {
        return Err(format!(
            "the CPU twin did not run the fused kernel as asked: fusing {kernel_names:?}, plain {member_names:?}"
        )
        .into());
    }
    Ok((
        Some(members.frame(true)?.outputs == fused),
        Some(kernel.frame(true)?.outputs == fused),
    ))
}

#[cfg(not(gust_dual))]
fn against_twin(_cell: Cell, _fused: &[Vec<u32>]) -> BenchResult<(Option<bool>, Option<bool>)> {
    Ok((None, None))
}

fn run(options: &Options) -> BenchResult<bool> {
    if cfg!(not(gust_dual)) {
        return Err("`fusion run` needs the CPU twin for its whole-buffer check: build with RUSTFLAGS=--cfg=gust_dual".into());
    }
    let (device, record) = device_for(options)?;
    eprintln!("adapter: {}", device.adapter_info().name);
    if !device.supports_gpu_timestamps() {
        return Err("this adapter has no timestamp queries: the rows need the frame timing".into());
    }
    drop(device);
    // The spike's throwaway warm-up before the first cell: a cell of its own at 2^20 rows with its three unmeasured
    // rounds and no timed ones, discarded.
    let warm = Cell {
        form: Form::ALight,
        n: 1 << 20,
    };
    run_cell(warm, 0, 0, options)?;
    let mut results = Vec::new();
    for (index, cell) in cells(&options.cells, options.sizes.as_deref())?
        .into_iter()
        .enumerate()
    {
        match run_cell(cell, index, options.rounds, options) {
            Ok(value) => results.push(value),
            // A cell the adapter cannot build or run (a buffer over its limit) is dropped and labelled; the series goes on.
            Err(error) => results.push(json!({
                "id": cell.id(), "form": cell.form.name(), "n": cell.n,
                "dropped": error.to_string(),
            })),
        }
    }
    // A cell whose buffers differ is a correctness failure: the run exits non-zero (after writing what it has).
    let ok = results.iter().all(|cell| cell.get("void").is_none());
    let document = json!({
        "schema": 1,
        "kind": "pfsibM-fusion",
        "adapter": record,
        "seed": options.seed,
        "rounds": options.rounds,
        "cells_set": options.cells,
        "frames": options.frames,
        "warmup": options.warmup,
        "rule": "R = F / U per round, median over rounds; a quantity is void when |U2/U - 1| > 0.03",
        "cells": results,
    });
    std::fs::write(
        &options.out,
        serde_json::to_string_pretty(&document)? + "\n",
    )?;
    eprintln!("wrote {}", options.out);
    Ok(ok)
}

/// The speed-state probe, in the cells' own pattern: Form A light, arm U, 2^22 rows, on a device of its own, each frame
/// behind a scrub run from another device, one frame per visit with the host waiting; the cells' three unmeasured
/// visits, then 30 measured ones; the value is their median GPU time. No other heat and no settling.
fn probe(options: &Options) -> BenchResult<bool> {
    // The cells' whole pre-heat: the same throwaway warm cell `run` starts with, before the probe's devices exist.
    run_cell(
        Cell {
            form: Form::ALight,
            n: 1 << 20,
        },
        0,
        0,
        options,
    )?;
    let (device, record) = device_for(options)?;
    eprintln!("adapter: {}", device.adapter_info().name);
    let (scrub_device, _) = device_for(options)?;
    let mut scrub = Scrub::new(&scrub_device)?;
    let mut arm = Form::ALight.gpu(&device, 1 << 22, false, FrameTiming::Frame)?;
    // One read frame, as the cells' `read_all` does, then the unmeasured visits.
    arm.frame(true)?;
    for _ in 0..WARM_ROUNDS {
        scrub.run()?;
        arm.frame(false)?;
    }
    let mut spans = Vec::new();
    for _ in 0..30 {
        scrub.run()?;
        spans.push(nanos(
            arm.frame(false)?
                .span
                .ok_or("this adapter has no timestamp queries")?,
        ));
    }
    drop(arm);
    drop(scrub);
    release(vec![device, scrub_device])?;
    let document = json!({
        "schema": 1,
        "kind": "pfsibM-probe",
        "adapter": record,
        "probe": "Form A light, arm U, 2^22 rows, after the cells' throwaway warm cell and one read frame; own device, scrub from another device, one frame per visit, 3 unmeasured visits then 30",
        "median_ns": median(&spans),
        "frames_ns": spans,
    });
    std::fs::write(
        &options.out,
        serde_json::to_string_pretty(&document)? + "\n",
    )?;
    eprintln!("wrote {}", options.out);
    Ok(true)
}

/// `gust-bench fusion ...`: the rows of the fused pair.
pub fn main(args: &[String]) -> BenchResult<bool> {
    let Some((command, rest)) = args.split_first() else {
        return Err(USAGE.into());
    };
    let options = parse(rest)?;
    match command.as_str() {
        "run" => run(&options),
        "probe" => probe(&options),
        _ => Err(USAGE.into()),
    }
}
