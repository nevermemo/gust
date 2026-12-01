//! `gust-bench fusion`: the rows of the fused pair (pf.sib M, slice 1). Arms: F (the pair as one fused kernel, written by
//! hand through the hidden `fused(..)` clause), U (the same stages unfused, as a block without
//! `fuse(on);` runs them) and U2 (a second copy of U, the A/A control). Forms: A (two `u32` siblings that share
//! both inputs, light or heavy), A4 (four siblings, fused as two pairs, light) and B (a pair whose
//! second result is a struct row: `u32` + `Row` and `f32` + `Row`).
//!
//! ```text
//! gust-bench fusion run   --out FILE [--adapter NAME] [--cells early|full|w|s|d|p2|p2b] [--order O1|O2|O3|O4|O5]
//!                         [--sizes N,N] [--rounds N] [--seed N] [--frames N] [--warmup N]
//! gust-bench fusion probe --out FILE [--adapter NAME]
//! gust-bench fusion cells --cells SET [--sizes N,N]      (the ids of a set's cells, no GPU)
//! ```
//!
//! P2 stage A (`plans/perf/prereg-p2.md`): `--cells p2` is the three cells B-f32, B-u32 and A-light at 2^20 rows (`p2b` the two B
//! cells), and `--order` fixes the creation order of the cell's devices (no rotation) among the five registered orders and adds
//! a second fused arm F2, created and timed like F. The JSON then records, per instance, its arm, kind, position in the creation
//! order and whether it was created directly after the scrub's device. Without `--order` nothing of this applies.
//!
//! Form W (slice 2) is the whole `frames` batch of `examples/web-batch-frames` and the whole `rows` batch of
//! `tests/precompiled/app`, written as a user writes them with `gpu_batch!`, at 1000 rows: arm F is the
//! batch with `fuse(on);` (the grouping on), arm U the batch as written, U2 a second copy of U. Since the chain pair (m14.pfcm),
//! arm F of the rows batch also groups `rev` with `gathered` into one kernel (three passes); readings taken before it
//! measured four passes there, and the frames batch is unchanged. `--cells w` runs those two
//! cells alone.
//!
//! The pfdflt spike (`--cells d`, never in `full`): Form A heavy as a `gpu_batch!` block at 2^10 and 2^12 rows with 64, 256 and
//! 1024 loop steps per stage, arms F (`fuse(on);`), U and U2, each at level `Frame` (the reading) and at level `Passes`
//! (the per-pass record), small-size protocol, the mean of the frames stored beside the median
//! (`plans/perf/prereg-pfdflt.md`).
//!
//! Three structural cells (`--cells s`, also in `full`; untimed) are the pairs the rule never fuses: no read in common, some
//! reads in common, and a shared input read at another index. Each is written as plain `let`s with `fuse(on);`
//! (the grouping on) and records the dispatches of one frame
//! (two, as written) and its whole buffers against the CPU twin's.
//!
//! `--sizes` replaces the sizes of every cell but those of Form W and the structural pairs, which are written for 1000 rows and
//! keep their one cell (counts of rows; a number below 64 is a power of two: `22` is 2^22).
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

    /// The row of the `frames` batch of `examples/web-batch-frames`: three words, so no padding.
    #[derive(Clone, Copy, Debug, PartialEq, gust::GpuStruct)]
    #[repr(C)]
    pub struct FramesRow {
        pub a: u32,
        pub b: u32,
        pub c: u32,
    }
}

use row_type::{FramesRow, Row};

/// The `frames` batch's row at index `i`.
fn frames_row(i: u32) -> FramesRow {
    FramesRow {
        a: (i * 7 + 1) % 1000,
        b: (i * 7 + 14) % 1000,
        c: (i * 3 + 5) % 1000,
    }
}

/// The struct input of Form B at row `i`: exact in `f32` and in words.
fn row_value(i: u32) -> Row {
    Row {
        life: ((i * 7 + 1) % 61) as f32 * 0.125,
        flags: (i * 7 + 14) % 1000,
        tag: (i * 3 + 5) % 1000,
    }
}

/// The structural forms, in the order of the cells.
const STRUCTURAL: [Form; 3] = [Form::SDisjoint, Form::SPartly, Form::SOther];

const USAGE: &str = "usage: gust-bench fusion run --out FILE [--adapter NAME] [--cells early|full|w|s|d|p2|p2b] [--order O1|O2|O3|O4|O5] [--sizes N,N] [--rounds N] [--seed N] [--frames N] [--warmup N]\n       gust-bench fusion probe --out FILE [--adapter NAME]\n       gust-bench fusion cells --cells SET [--sizes N,N]";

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
    /// The passes of the frame at level `Passes` (the stages' names joined by `,`, and the pass's duration in ns), in
    /// order; empty at the other levels.
    passes: Vec<(String, f64)>,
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
        let times = pollster::block_on(time).map_err(text)?;
        let span = times.as_ref().map(|times| times.span);
        Ok(Frame {
            span,
            host,
            outputs,
            passes: pass_record(times.as_ref()),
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

/// The passes of a timed frame: the names of each pass's stages joined by `,`, and its duration in ns.
fn pass_record(times: Option<&gust::batch::FrameTimes>) -> Vec<(String, f64)> {
    times
        .map(|times| {
            times
                .passes
                .iter()
                .map(|pass| (pass.stages.join(","), nanos(pass.duration)))
                .collect()
        })
        .unwrap_or_default()
}

// ---- Form W: whole batches ----

/// An input of a whole batch and the column its first frame writes.
enum Input {
    Words(Stage<u32, D1>, Vec<u32>),
    Rows(Stage<Row, D1>, Vec<Row>),
    Frames(Stage<FramesRow, D1>, Vec<FramesRow>),
}

/// A result of a whole batch, which every read frame takes a ticket on.
enum Output {
    Words(Stage<u32, D1>),
    Floats(Stage<f32, D1>),
    Rows(Stage<Row, D1>),
    Frames(Stage<FramesRow, D1>),
}

/// A ticket of an [`Output`].
enum Pending {
    Words(gust::batch::Ticket<u32>),
    Floats(gust::batch::Ticket<f32>),
    Rows(gust::batch::Ticket<Row>),
    Frames(gust::batch::Ticket<FramesRow>),
}

/// A whole batch as a user writes it (`gpu_batch!`, tickets on every result), on one device. Form W is the closing series'
/// check that the grouping pays in the batches the repository carries, not in a pair built by hand: arm F is the batch
/// with `fuse(on);` (the grouping on), arm U the batch as written.
struct Whole<D: BatchDevice> {
    batch: Batch<D>,
    inputs: Vec<Input>,
    outputs: Vec<Output>,
    written: bool,
}

impl<D: BatchDevice> Arm for Whole<D>
where
    D::Buffer<u32>: 'static,
    D::Buffer<f32>: 'static,
    D::Buffer<Row>: 'static,
    D::Buffer<FramesRow>: 'static,
{
    fn frame(&mut self, read: bool) -> BenchResult<Frame> {
        let start = Instant::now();
        let mut run = pollster::block_on(self.batch.begin()).map_err(text)?;
        if !self.written {
            for input in &self.inputs {
                match input {
                    Input::Words(stage, column) => run.write(stage, column).map_err(text)?,
                    Input::Rows(stage, column) => run.write(stage, column).map_err(text)?,
                    Input::Frames(stage, column) => run.write(stage, column).map_err(text)?,
                }
            }
            self.written = true;
        }
        let mut tickets = Vec::new();
        if read {
            for output in &self.outputs {
                tickets.push(match output {
                    Output::Words(stage) => Pending::Words(run.ticket(stage).map_err(text)?),
                    Output::Floats(stage) => Pending::Floats(run.ticket(stage).map_err(text)?),
                    Output::Rows(stage) => Pending::Rows(run.ticket(stage).map_err(text)?),
                    Output::Frames(stage) => Pending::Frames(run.ticket(stage).map_err(text)?),
                });
            }
        }
        let time = run.time();
        let submitted = run.submit().map_err(text)?;
        submitted.wait().map_err(text)?;
        // The clock stops when the last ticket has resolved, before anything is converted.
        let mut raw = Vec::new();
        for ticket in tickets {
            raw.push(match ticket {
                Pending::Words(ticket) => {
                    Pending2::Words(pollster::block_on(ticket).map_err(text)?)
                }
                Pending::Floats(ticket) => {
                    Pending2::Floats(pollster::block_on(ticket).map_err(text)?)
                }
                Pending::Rows(ticket) => Pending2::Rows(pollster::block_on(ticket).map_err(text)?),
                Pending::Frames(ticket) => {
                    Pending2::Frames(pollster::block_on(ticket).map_err(text)?)
                }
            });
        }
        let host = start.elapsed();
        let outputs = raw
            .into_iter()
            .map(|values| match values {
                Pending2::Words(values) => values,
                Pending2::Floats(values) => values.into_iter().map(f32::to_bits).collect(),
                Pending2::Rows(values) => values
                    .into_iter()
                    .flat_map(|row| [row.life.to_bits(), row.flags, row.tag])
                    .collect(),
                Pending2::Frames(values) => values
                    .into_iter()
                    .flat_map(|row| [row.a, row.b, row.c])
                    .collect(),
            })
            .collect();
        let times = pollster::block_on(time).map_err(text)?;
        let span = times.as_ref().map(|times| times.span);
        Ok(Frame {
            span,
            host,
            outputs,
            passes: pass_record(times.as_ref()),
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

/// The resolved results of an [`Output`].
enum Pending2 {
    Words(Vec<u32>),
    Floats(Vec<f32>),
    Rows(Vec<Row>),
    Frames(Vec<FramesRow>),
}

/// The whole `frames` batch of `examples/web-batch-frames` (the stages, their order, the row and its arithmetic), on
/// any device: `fused` is the batch with `fuse(on);` (the grouping on), otherwise the batch as written. Its extent is
/// 1000 rows: the reversal stage writes `999 - i`.
fn whole_frames_gpu(
    device: &Arc<HeadlessDevice>,
    n: u32,
    fused: bool,
    level: FrameTiming,
) -> Result<Whole<HeadlessDevice>, Error> {
    assert_eq!(n, 1000, "the whole `frames` batch is written for 1000 rows");
    let (batch, (x, count, rows, y, z, mixed, rotated, gathered, scattered)) = if fused {
        gpu_batch!("frames", on(device); in_flight(2); fuse(on); |b| {
            b.frame_timing(level);
            let gain = b.param::<u32>(1);
            let x = b.input::<u32>(n);
            let y = gpu_task!(n, |i| -> u32 { x[i] * 3u32 + gain.get() });
            let _double = gpu_task!(&mut y, |i| { y[i] = y[i] * 2u32 + 1u32; });
            let count = b.input::<u32>(1u32);
            let z = gpu_task!(count(count); n, |i| -> u32 { x[i] + 1u32 });
            let rows = b.input::<FramesRow>(n);
            let mixed = gpu_task!(n, |i| -> u32 { rows[i].a + rows[i].b * 2u32 });
            let rotated = gpu_task!(n, |i| -> FramesRow {
                FramesRow { a: rows[i].c, b: rows[i].a, c: rows[i].b }
            });
            let rev = gpu_task!(n, |i| -> u32 { 999u32 - i });
            let gathered = gpu_task!(count(count); n, |i| -> FramesRow { rows[rev[i]] });
            let scattered = b.input::<FramesRow>(n);
            #[allow(clippy::let_unit_value)]
            let _scatter = gpu_task!(n, scatter(&mut scattered), |i| { scattered[rev[i]] = rows[i]; });
            (x, count, rows, y, z, mixed, rotated, gathered, scattered)
        })
    } else {
        gpu_batch!("frames", on(device); in_flight(2); |b| {
            b.frame_timing(level);
            let gain = b.param::<u32>(1);
            let x = b.input::<u32>(n);
            let y = gpu_task!(n, |i| -> u32 { x[i] * 3u32 + gain.get() });
            let _double = gpu_task!(&mut y, |i| { y[i] = y[i] * 2u32 + 1u32; });
            let count = b.input::<u32>(1u32);
            let z = gpu_task!(count(count); n, |i| -> u32 { x[i] + 1u32 });
            let rows = b.input::<FramesRow>(n);
            let mixed = gpu_task!(n, |i| -> u32 { rows[i].a + rows[i].b * 2u32 });
            let rotated = gpu_task!(n, |i| -> FramesRow {
                FramesRow { a: rows[i].c, b: rows[i].a, c: rows[i].b }
            });
            let rev = gpu_task!(n, |i| -> u32 { 999u32 - i });
            let gathered = gpu_task!(count(count); n, |i| -> FramesRow { rows[rev[i]] });
            let scattered = b.input::<FramesRow>(n);
            #[allow(clippy::let_unit_value)]
            let _scatter = gpu_task!(n, scatter(&mut scattered), |i| { scattered[rev[i]] = rows[i]; });
            (x, count, rows, y, z, mixed, rotated, gathered, scattered)
        })
    }?;
    Ok(Whole {
        batch,
        inputs: vec![
            Input::Words(x, (0..n).map(|i| (i * 7 + 1) % 1000).collect()),
            Input::Words(count, vec![n * 7 / 10]),
            Input::Frames(rows, (0..n).map(frames_row).collect()),
        ],
        outputs: vec![
            Output::Words(y),
            Output::Words(z),
            Output::Words(mixed),
            Output::Frames(rotated),
            Output::Frames(gathered),
            Output::Frames(scattered),
        ],
        written: false,
    })
}

/// The whole `rows` batch of `tests/precompiled/app` (`life` + `next`, then the reversal, the gather and the scatter), on
/// any device, with the same two arms. Since the chain pair (m14.pfcm), arm F also groups `rev` with `gathered` (three passes);
/// readings before it measured four.
fn whole_rows_gpu(
    device: &Arc<HeadlessDevice>,
    n: u32,
    fused: bool,
    level: FrameTiming,
) -> Result<Whole<HeadlessDevice>, Error> {
    let (batch, (rows, life, next, gathered, scattered)) = if fused {
        gpu_batch!("rows", on(device); in_flight(1); fuse(on); |b| {
            b.frame_timing(level);
            let rows = b.input::<Row>(n);
            let life = gpu_task!(n, |i| -> f32 { rows[i].life });
            let next = gpu_task!(n, |i| -> Row {
                Row { life: rows[i].life * 0.5f32, flags: rows[i].flags + 1u32, tag: rows[i].tag }
            });
            let last = b.param::<u32>(n - 1);
            let rev = gpu_task!(n, |i| -> u32 { last.get() - i });
            let gathered = gpu_task!(n, |i| -> Row { rows[rev[i]] });
            let scattered = b.input::<Row>(n);
            #[allow(clippy::let_unit_value)]
            let _scatter = gpu_task!(n, scatter(&mut scattered), |i| { scattered[rev[i]] = rows[i]; });
            (rows, life, next, gathered, scattered)
        })
    } else {
        gpu_batch!("rows", on(device); in_flight(1); |b| {
            b.frame_timing(level);
            let rows = b.input::<Row>(n);
            let life = gpu_task!(n, |i| -> f32 { rows[i].life });
            let next = gpu_task!(n, |i| -> Row {
                Row { life: rows[i].life * 0.5f32, flags: rows[i].flags + 1u32, tag: rows[i].tag }
            });
            let last = b.param::<u32>(n - 1);
            let rev = gpu_task!(n, |i| -> u32 { last.get() - i });
            let gathered = gpu_task!(n, |i| -> Row { rows[rev[i]] });
            let scattered = b.input::<Row>(n);
            #[allow(clippy::let_unit_value)]
            let _scatter = gpu_task!(n, scatter(&mut scattered), |i| { scattered[rev[i]] = rows[i]; });
            (rows, life, next, gathered, scattered)
        })
    }?;
    Ok(Whole {
        batch,
        inputs: vec![Input::Rows(rows, (0..n).map(row_value).collect())],
        outputs: vec![
            Output::Floats(life),
            Output::Rows(next),
            Output::Rows(gathered),
            Output::Rows(scattered),
        ],
        written: false,
    })
}

#[cfg(gust_dual)]
/// The whole `frames` batch of `examples/web-batch-frames` (the stages, their order, the row and its arithmetic), on
/// any device: `fused` is the batch with `fuse(on);` (the grouping on), otherwise the batch as written. Its extent is
/// 1000 rows: the reversal stage writes `999 - i`.
fn whole_frames_cpu(
    device: &Arc<CpuDevice>,
    n: u32,
    fused: bool,
    level: FrameTiming,
) -> Result<Whole<CpuDevice>, Error> {
    assert_eq!(n, 1000, "the whole `frames` batch is written for 1000 rows");
    let (batch, (x, count, rows, y, z, mixed, rotated, gathered, scattered)) = if fused {
        gpu_batch!("frames", on(device); in_flight(2); fuse(on); |b| {
            b.frame_timing(level);
            let gain = b.param::<u32>(1);
            let x = b.input::<u32>(n);
            let y = gpu_task!(n, |i| -> u32 { x[i] * 3u32 + gain.get() });
            let _double = gpu_task!(&mut y, |i| { y[i] = y[i] * 2u32 + 1u32; });
            let count = b.input::<u32>(1u32);
            let z = gpu_task!(count(count); n, |i| -> u32 { x[i] + 1u32 });
            let rows = b.input::<FramesRow>(n);
            let mixed = gpu_task!(n, |i| -> u32 { rows[i].a + rows[i].b * 2u32 });
            let rotated = gpu_task!(n, |i| -> FramesRow {
                FramesRow { a: rows[i].c, b: rows[i].a, c: rows[i].b }
            });
            let rev = gpu_task!(n, |i| -> u32 { 999u32 - i });
            let gathered = gpu_task!(count(count); n, |i| -> FramesRow { rows[rev[i]] });
            let scattered = b.input::<FramesRow>(n);
            #[allow(clippy::let_unit_value)]
            let _scatter = gpu_task!(n, scatter(&mut scattered), |i| { scattered[rev[i]] = rows[i]; });
            (x, count, rows, y, z, mixed, rotated, gathered, scattered)
        })
    } else {
        gpu_batch!("frames", on(device); in_flight(2); |b| {
            b.frame_timing(level);
            let gain = b.param::<u32>(1);
            let x = b.input::<u32>(n);
            let y = gpu_task!(n, |i| -> u32 { x[i] * 3u32 + gain.get() });
            let _double = gpu_task!(&mut y, |i| { y[i] = y[i] * 2u32 + 1u32; });
            let count = b.input::<u32>(1u32);
            let z = gpu_task!(count(count); n, |i| -> u32 { x[i] + 1u32 });
            let rows = b.input::<FramesRow>(n);
            let mixed = gpu_task!(n, |i| -> u32 { rows[i].a + rows[i].b * 2u32 });
            let rotated = gpu_task!(n, |i| -> FramesRow {
                FramesRow { a: rows[i].c, b: rows[i].a, c: rows[i].b }
            });
            let rev = gpu_task!(n, |i| -> u32 { 999u32 - i });
            let gathered = gpu_task!(count(count); n, |i| -> FramesRow { rows[rev[i]] });
            let scattered = b.input::<FramesRow>(n);
            #[allow(clippy::let_unit_value)]
            let _scatter = gpu_task!(n, scatter(&mut scattered), |i| { scattered[rev[i]] = rows[i]; });
            (x, count, rows, y, z, mixed, rotated, gathered, scattered)
        })
    }?;
    Ok(Whole {
        batch,
        inputs: vec![
            Input::Words(x, (0..n).map(|i| (i * 7 + 1) % 1000).collect()),
            Input::Words(count, vec![n * 7 / 10]),
            Input::Frames(rows, (0..n).map(frames_row).collect()),
        ],
        outputs: vec![
            Output::Words(y),
            Output::Words(z),
            Output::Words(mixed),
            Output::Frames(rotated),
            Output::Frames(gathered),
            Output::Frames(scattered),
        ],
        written: false,
    })
}

#[cfg(gust_dual)]
/// The whole `rows` batch of `tests/precompiled/app` (`life` + `next`, then the reversal, the gather and the scatter), on
/// any device, with the same two arms. Since the chain pair (m14.pfcm), arm F also groups `rev` with `gathered` (three passes);
/// readings before it measured four.
fn whole_rows_cpu(
    device: &Arc<CpuDevice>,
    n: u32,
    fused: bool,
    level: FrameTiming,
) -> Result<Whole<CpuDevice>, Error> {
    let (batch, (rows, life, next, gathered, scattered)) = if fused {
        gpu_batch!("rows", on(device); in_flight(1); fuse(on); |b| {
            b.frame_timing(level);
            let rows = b.input::<Row>(n);
            let life = gpu_task!(n, |i| -> f32 { rows[i].life });
            let next = gpu_task!(n, |i| -> Row {
                Row { life: rows[i].life * 0.5f32, flags: rows[i].flags + 1u32, tag: rows[i].tag }
            });
            let last = b.param::<u32>(n - 1);
            let rev = gpu_task!(n, |i| -> u32 { last.get() - i });
            let gathered = gpu_task!(n, |i| -> Row { rows[rev[i]] });
            let scattered = b.input::<Row>(n);
            #[allow(clippy::let_unit_value)]
            let _scatter = gpu_task!(n, scatter(&mut scattered), |i| { scattered[rev[i]] = rows[i]; });
            (rows, life, next, gathered, scattered)
        })
    } else {
        gpu_batch!("rows", on(device); in_flight(1); |b| {
            b.frame_timing(level);
            let rows = b.input::<Row>(n);
            let life = gpu_task!(n, |i| -> f32 { rows[i].life });
            let next = gpu_task!(n, |i| -> Row {
                Row { life: rows[i].life * 0.5f32, flags: rows[i].flags + 1u32, tag: rows[i].tag }
            });
            let last = b.param::<u32>(n - 1);
            let rev = gpu_task!(n, |i| -> u32 { last.get() - i });
            let gathered = gpu_task!(n, |i| -> Row { rows[rev[i]] });
            let scattered = b.input::<Row>(n);
            #[allow(clippy::let_unit_value)]
            let _scatter = gpu_task!(n, scatter(&mut scattered), |i| { scattered[rev[i]] = rows[i]; });
            (rows, life, next, gathered, scattered)
        })
    }?;
    Ok(Whole {
        batch,
        inputs: vec![Input::Rows(rows, (0..n).map(row_value).collect())],
        outputs: vec![
            Output::Floats(life),
            Output::Rows(next),
            Output::Rows(gathered),
            Output::Rows(scattered),
        ],
        written: false,
    })
}

// ---- the structural cells: pairs the rule never fuses ----

/// A pair of stages that the grouping must leave as two dispatches: no read in common, some reads in common, and the
/// same reads of which one is at another index. Untimed: the cell records the dispatches of a frame and the whole
/// buffers (ruling 1.7, the structural rows).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pair {
    Disjoint,
    Partly,
    OtherIndex,
}

/// The inputs and the two results of a structural pair, written by the first frame.
fn structural_arm<D: BatchDevice>(
    batch: Batch<D>,
    x: Stage<u32, D1>,
    y: Stage<u32, D1>,
    a: Stage<u32, D1>,
    c: Stage<u32, D1>,
    n: u32,
) -> Whole<D> {
    Whole {
        batch,
        inputs: vec![
            Input::Words(x, (0..n).map(|i| (i * 7 + 1) % 1000).collect()),
            Input::Words(y, (0..n).map(|i| (i * 3 + 5) % 1000).collect()),
        ],
        outputs: vec![Output::Words(a), Output::Words(c)],
        written: false,
    }
}

/// One structural pair on the GPU, as plain `let`s with the grouping on.
fn structural_gpu(
    device: &Arc<HeadlessDevice>,
    pair: Pair,
    n: u32,
    level: FrameTiming,
) -> Result<Whole<HeadlessDevice>, Error> {
    assert_eq!(n, 1000, "the structural pairs are written for 1000 rows");
    let (batch, (x, y, a, c)) = match pair {
        Pair::Disjoint => gpu_batch!("disjoint", on(device); in_flight(1); fuse(on); |b| {
            b.frame_timing(level);
            let x = b.input::<u32>(1000u32);
            let y = b.input::<u32>(1000u32);
            let a = gpu_task!(1000u32, |i| -> u32 { x[i] + 1u32 });
            let c = gpu_task!(1000u32, |i| -> u32 { y[i] * 2u32 });
            (x, y, a, c)
        })?,
        Pair::Partly => gpu_batch!("partly", on(device); in_flight(1); fuse(on); |b| {
            b.frame_timing(level);
            let x = b.input::<u32>(1000u32);
            let y = b.input::<u32>(1000u32);
            let a = gpu_task!(1000u32, |i| -> u32 { x[i] + y[i] });
            let c = gpu_task!(1000u32, |i| -> u32 { x[i] * 3u32 });
            (x, y, a, c)
        })?,
        Pair::OtherIndex => gpu_batch!("elsewhere", on(device); in_flight(1); fuse(on); |b| {
            b.frame_timing(level);
            let x = b.input::<u32>(1000u32);
            let y = b.input::<u32>(1000u32);
            let a = gpu_task!(1000u32, |i| -> u32 { x[i] + y[i] });
            let c = gpu_task!(1000u32, |i| -> u32 { x[(i + 1u32) % 1000u32] + y[i] });
            (x, y, a, c)
        })?,
    };
    Ok(structural_arm(batch, x, y, a, c, n))
}

/// The same pairs on a CPU twin.
#[cfg(gust_dual)]
fn structural_cpu(
    device: &Arc<CpuDevice>,
    pair: Pair,
    n: u32,
    level: FrameTiming,
) -> Result<Whole<CpuDevice>, Error> {
    assert_eq!(n, 1000, "the structural pairs are written for 1000 rows");
    let (batch, (x, y, a, c)) = match pair {
        Pair::Disjoint => gpu_batch!("disjoint", on(device); in_flight(1); fuse(on); |b| {
            b.frame_timing(level);
            let x = b.input::<u32>(1000u32);
            let y = b.input::<u32>(1000u32);
            let a = gpu_task!(1000u32, |i| -> u32 { x[i] + 1u32 });
            let c = gpu_task!(1000u32, |i| -> u32 { y[i] * 2u32 });
            (x, y, a, c)
        })?,
        Pair::Partly => gpu_batch!("partly", on(device); in_flight(1); fuse(on); |b| {
            b.frame_timing(level);
            let x = b.input::<u32>(1000u32);
            let y = b.input::<u32>(1000u32);
            let a = gpu_task!(1000u32, |i| -> u32 { x[i] + y[i] });
            let c = gpu_task!(1000u32, |i| -> u32 { x[i] * 3u32 });
            (x, y, a, c)
        })?,
        Pair::OtherIndex => gpu_batch!("elsewhere", on(device); in_flight(1); fuse(on); |b| {
            b.frame_timing(level);
            let x = b.input::<u32>(1000u32);
            let y = b.input::<u32>(1000u32);
            let a = gpu_task!(1000u32, |i| -> u32 { x[i] + y[i] });
            let c = gpu_task!(1000u32, |i| -> u32 { x[(i + 1u32) % 1000u32] + y[i] });
            (x, y, a, c)
        })?,
    };
    Ok(structural_arm(batch, x, y, a, c, n))
}

/// A structural cell: one frame of the pair on the GPU, its passes (two, as written) and its whole buffers against the
/// CPU twin's, on a twin that runs the members and on one that fuses what it is given. No timing.
fn run_structural(cell: Cell, pair: Pair, options: &Options) -> BenchResult<Value> {
    let id = cell.id();
    eprintln!("cell {id}");
    let (device, _) = device_for(options)?;
    let mut arm = cell.form.gpu(&device, cell.n, true, FrameTiming::Passes)?;
    let outputs = arm.frame(true)?.outputs;
    let passes = arm.passes()?;
    drop(arm);
    release(vec![device])?;
    let dispatches = passes.as_ref().map(Vec::len);
    let (vs_cpu, vs_cpu_fused, twin_passes) = structural_twin(cell, pair, &outputs)?;
    // A joined name (`a+c`) on the GPU or on the fusing twin is the grouping fusing a pair the rule never fuses.
    let grouped = passes
        .iter()
        .flatten()
        .chain(&twin_passes)
        .any(|name| name.contains('+'));
    let mut json = json!({
        "id": id, "form": cell.form.name(), "n": cell.n,
        "protocol": "structural, untimed: one frame",
        "dispatches_per_frame": dispatches,
        "expected_dispatches": 2,
        "passes": passes,
        "twin_passes_fusing": twin_passes,
        "correct": { "f_vs_cpu": vs_cpu, "f_vs_cpu_fused": vs_cpu_fused },
    });
    json["grouped"] = json!(grouped);
    if grouped {
        json["void"] = json!("the grouping fused a pair the rule never fuses (a joined pass name)");
    } else if dispatches != Some(2) || vs_cpu == Some(false) || vs_cpu_fused == Some(false) {
        json["void"] = json!(
            "the pair did not run as two dispatches, or its whole buffers differ from the CPU twin's"
        );
    }
    Ok(json)
}

#[cfg(gust_dual)]
fn structural_twin(
    cell: Cell,
    pair: Pair,
    outputs: &[Vec<u32>],
) -> BenchResult<(Option<bool>, Option<bool>, Vec<String>)> {
    let level = FrameTiming::Off;
    let mut members =
        structural_cpu(&Arc::new(CpuDevice::new()), pair, cell.n, level).map_err(text)?;
    let mut kernel =
        structural_cpu(&Arc::new(CpuDevice::new().fusing()), pair, cell.n, level).map_err(text)?;
    // The names of the twin that fuses what it is given: `run_structural` voids the cell when one is joined.
    let names = kernel.pass_names();
    Ok((
        Some(members.frame(true)?.outputs == outputs),
        Some(kernel.frame(true)?.outputs == outputs),
        names,
    ))
}

#[cfg(not(gust_dual))]
fn structural_twin(
    _cell: Cell,
    _pair: Pair,
    _outputs: &[Vec<u32>],
) -> BenchResult<(Option<bool>, Option<bool>, Vec<String>)> {
    Ok((None, None, Vec::new()))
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

/// The heavy pair of the pfdflt spike as a user writes it: a `gpu_batch!` block of two siblings that share both inputs,
/// each a loop of `$steps` iterations (the count is a compile-time constant of the kernel, so it is a token here). The
/// bodies at 64 steps are the text of Form A heavy. `$fuse` is `fuse(on);` (arm F) or nothing (arm U).
macro_rules! heavy_batch {
    ($device:ident, $n:ident, $level:ident, $steps:tt, { $($fuse:tt)* }) => {
        gpu_batch!("heavy", on($device); in_flight(1); $($fuse)* |b| {
            b.frame_timing($level);
            let x = b.input::<u32>($n);
            let y = b.input::<u32>($n);
            let p = gpu_task!($n, |i| -> u32 {
                let mut v = x[i] % 65521u32;
                for _k in 0u32..$steps { v = (v * 3u32 + y[i]) % 65521u32; }
                v
            });
            let q = gpu_task!($n, |i| -> u32 {
                let mut v = y[i] % 65521u32;
                for _k in 0u32..$steps { v = (v * 5u32 + x[i]) % 65521u32; }
                v
            });
            (x, y, p, q)
        })
    };
}

/// The loop counts of the pfdflt spike's cells: each has its own kernel text in [`heavy_forms`].
const HEAVY_STEPS: [u32; 3] = [64, 256, 1024];

/// The heavy pair on one device type: `fused` is the block with `fuse(on);`, otherwise the block as written.
macro_rules! heavy_forms {
    ($device:ty) => {
        pub(super) fn form_heavy(
            device: &Arc<$device>,
            n: u32,
            steps: u32,
            fused: bool,
            level: FrameTiming,
        ) -> Result<Whole<$device>, Error> {
            let (batch, (x, y, p, q)) = match (steps, fused) {
                (64, true) => heavy_batch!(device, n, level, 64u32, {
                    fuse(on);
                })?,
                (64, false) => heavy_batch!(device, n, level, 64u32, {})?,
                (256, true) => heavy_batch!(device, n, level, 256u32, {
                    fuse(on);
                })?,
                (256, false) => heavy_batch!(device, n, level, 256u32, {})?,
                (1024, true) => heavy_batch!(device, n, level, 1024u32, {
                    fuse(on);
                })?,
                (1024, false) => heavy_batch!(device, n, level, 1024u32, {})?,
                _ => unreachable!("no heavy kernel for {steps} steps (see HEAVY_STEPS)"),
            };
            Ok(Whole {
                batch,
                inputs: vec![
                    Input::Words(x, (0..n).map(|i| <u32 as Elem>::value(0, i)).collect()),
                    Input::Words(y, (0..n).map(|i| <u32 as Elem>::value(1, i)).collect()),
                ],
                outputs: vec![Output::Words(p), Output::Words(q)],
                written: false,
            })
        }
    };
}

mod on_gpu {
    use super::*;
    forms!(HeadlessDevice);
    heavy_forms!(HeadlessDevice);
}

/// The CPU twin's builds exist only in a `--cfg gust_dual` build (D26), the build the closing series uses.
#[cfg(gust_dual)]
mod on_cpu {
    use super::*;
    forms!(CpuDevice);
    heavy_forms!(CpuDevice);
}

// ---- the cells ----

#[derive(Clone, Copy, PartialEq, Eq)]
enum Form {
    ALight,
    AHeavy,
    A4,
    BU32,
    BF32,
    /// Form W: the whole `frames` batch of `examples/web-batch-frames`, as a user writes it.
    WFrames,
    /// Form W: the whole `rows` batch of `tests/precompiled/app`.
    WRows,
    /// A structural pair the rule never fuses (untimed): no read in common.
    SDisjoint,
    /// A structural pair that shares only some reads.
    SPartly,
    /// A structural pair that reads a shared input at another index.
    SOther,
    /// The heavy pair of the pfdflt spike (a `gpu_batch!` block, `fuse(on);` or not) with this many loop steps per stage.
    HeavyS(u32),
}

impl Form {
    /// The structural pair of a form that is one (untimed, 1000 rows), if it is.
    fn pair(self) -> Option<Pair> {
        match self {
            Self::SDisjoint => Some(Pair::Disjoint),
            Self::SPartly => Some(Pair::Partly),
            Self::SOther => Some(Pair::OtherIndex),
            _ => None,
        }
    }

    /// Whether the form is written for 1000 rows and keeps them under `--sizes`.
    fn fixed(self) -> bool {
        matches!(self, Self::WFrames | Self::WRows) || self.pair().is_some()
    }

    fn name(self) -> &'static str {
        match self {
            Self::ALight => "A-light",
            Self::AHeavy => "A-heavy",
            Self::A4 => "A4-light",
            Self::BU32 => "B-u32+Row",
            Self::BF32 => "B-f32+Row",
            Self::WFrames => "W-frames",
            Self::WRows => "W-rows",
            Self::SDisjoint => "S-disjoint",
            Self::SPartly => "S-partly-shared",
            Self::SOther => "S-other-index",
            Self::HeavyS(64) => "A-heavy-s64",
            Self::HeavyS(256) => "A-heavy-s256",
            Self::HeavyS(1024) => "A-heavy-s1024",
            Self::HeavyS(_) => "A-heavy-s?",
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
            Self::WFrames => Box::new(whole_frames_gpu(device, n, fused, level).map_err(text)?),
            Self::WRows => Box::new(whole_rows_gpu(device, n, fused, level).map_err(text)?),
            Self::SDisjoint => {
                Box::new(structural_gpu(device, Pair::Disjoint, n, level).map_err(text)?)
            }
            Self::SPartly => {
                Box::new(structural_gpu(device, Pair::Partly, n, level).map_err(text)?)
            }
            Self::SOther => {
                Box::new(structural_gpu(device, Pair::OtherIndex, n, level).map_err(text)?)
            }
            Self::HeavyS(steps) => {
                Box::new(on_gpu::form_heavy(device, n, steps, fused, level).map_err(text)?)
            }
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
            Self::WFrames => Box::new(whole_frames_cpu(device, n, true, level).map_err(text)?),
            Self::WRows => Box::new(whole_rows_cpu(device, n, true, level).map_err(text)?),
            Self::SDisjoint => {
                Box::new(structural_cpu(device, Pair::Disjoint, n, level).map_err(text)?)
            }
            Self::SPartly => {
                Box::new(structural_cpu(device, Pair::Partly, n, level).map_err(text)?)
            }
            Self::SOther => {
                Box::new(structural_cpu(device, Pair::OtherIndex, n, level).map_err(text)?)
            }
            Self::HeavyS(steps) => {
                Box::new(on_cpu::form_heavy(device, n, steps, true, level).map_err(text)?)
            }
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
        "w" => {
            for form in [Form::WFrames, Form::WRows] {
                all.push(Cell { form, n: 1000 });
            }
        }
        "s" => {
            for form in STRUCTURAL {
                all.push(Cell { form, n: 1000 });
            }
        }
        "d" => {
            // The pfdflt spike (`plans/perf/prereg-pfdflt.md`): Form A heavy as a `gpu_batch!` block, three loop counts.
            for k in [10, 12] {
                for steps in HEAVY_STEPS {
                    all.push(Cell {
                        form: Form::HeavyS(steps),
                        n: power(k),
                    });
                }
            }
        }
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
            // Form W: the whole batches at the 1000 rows the repository's batches run.
            for form in [Form::WFrames, Form::WRows] {
                all.push(Cell { form, n: 1000 });
            }
            // The structural pairs the rule never fuses: untimed.
            for form in STRUCTURAL {
                all.push(Cell { form, n: 1000 });
            }
        }
        "p2" | "p2b" => {
            // P2 stage A (`plans/perf/prereg-p2.md`): the two Form B cells and, in `p2`, A-light, all at 2^20 rows.
            for form in [Form::BF32, Form::BU32] {
                all.push(Cell { form, n: power(20) });
            }
            if set == "p2" {
                all.push(Cell {
                    form: Form::ALight,
                    n: power(20),
                });
            }
        }
        other => {
            return Err(
                format!("--cells is early, full, w, s, d, p2 or p2b, not `{other}`").into(),
            );
        }
    }
    if let Some(sizes) = sizes {
        // The sizes replace the cells' own: each form of the set once per size. The forms written for 1000 rows (W and
        // the structural pairs) keep their one cell.
        let mut forms: Vec<Form> = Vec::new();
        for cell in &all {
            if !forms.contains(&cell.form) {
                forms.push(cell.form);
            }
        }
        let kept: Vec<Cell> = all
            .iter()
            .copied()
            .filter(|cell| cell.form.fixed())
            .collect();
        all = forms
            .into_iter()
            .filter(|form| !form.fixed())
            .flat_map(|form| sizes.iter().map(move |&n| Cell { form, n }))
            .chain(kept)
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
    /// P2 stage A: a fixed creation order (no rotation) and the second fused arm F2; `None` is every other run.
    order: Option<&'static Order>,
    sizes: Option<Vec<u32>>,
    rounds: usize,
    seed: u64,
    frames: usize,
    warmup: usize,
}

fn parse(args: &[String], needs_out: bool) -> BenchResult<Options> {
    let mut options = Options {
        out: String::new(),
        adapter: None,
        cells: "early".to_owned(),
        order: None,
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
            "--order" => {
                let name = value()?;
                options.order = Some(
                    ORDERS
                        .iter()
                        .find(|order| order.name == name.as_str())
                        .ok_or_else(|| format!("--order is O1, O2, O3, O4 or O5, not `{name}`"))?,
                );
            }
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
    if needs_out && options.out.is_empty() {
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
fn ratio<const N: usize>(
    rounds: &[[Option<f64>; N]],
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

// ---- P2 stage A: a fixed creation order and a second fused arm (`plans/perf/prereg-p2.md`) ----

/// A creation order: the device slots in the order the devices are created. Slots 0 to 3 are the timed arms F, U, U2 and
/// F2 (F and F2 fused), slot 4 is the scrub's device.
struct Order {
    name: &'static str,
    slots: [usize; 5],
}

/// The slot of the scrub's device.
const SCRUB_SLOT: usize = 4;
/// The names of the slots, and which timed arms are fused.
const SLOT_NAMES: [&str; 5] = ["F", "U", "U2", "F2", "S"];
const SLOT_FUSED: [bool; 4] = [true, false, false, true];
/// The five registered orders (F U U2 S F2, U U2 S F F2, F F2 S U U2, S U2 F U F2, F2 U F U2 S).
const ORDERS: [Order; 5] = [
    Order {
        name: "O1",
        slots: [0, 1, 2, 4, 3],
    },
    Order {
        name: "O2",
        slots: [1, 2, 4, 0, 3],
    },
    Order {
        name: "O3",
        slots: [0, 3, 4, 1, 2],
    },
    Order {
        name: "O4",
        slots: [4, 2, 0, 1, 3],
    },
    Order {
        name: "O5",
        slots: [3, 1, 0, 2, 4],
    },
];

/// The passes of one frame of each timed arm, each built again at level `Passes` on the arm's own device.
fn passes_of_all(
    cell: Cell,
    devices: &[Arc<HeadlessDevice>],
) -> BenchResult<Vec<Option<Vec<String>>>> {
    (0..SLOT_FUSED.len())
        .map(|arm| -> BenchResult<Option<Vec<String>>> {
            cell.form
                .gpu(&devices[arm], cell.n, SLOT_FUSED[arm], FrameTiming::Passes)?
                .passes()
        })
        .collect()
}

/// F and F2 one dispatch, U and U2 two.
fn dispatches_ok(passes: &[Option<Vec<String>>]) -> bool {
    let counts: Vec<Option<usize>> = passes.iter().map(|p| p.as_ref().map(Vec::len)).collect();
    counts == [Some(1), Some(2), Some(2), Some(1)]
}

/// One cell of stage A: five devices (F, U, U2, F2 and the scrub's) created in the order given, not rotated.
fn run_order_cell(
    cell: Cell,
    index: usize,
    options: &Options,
    order: &Order,
) -> BenchResult<Value> {
    eprintln!("cell {} order {}", cell.id(), order.name);
    let mut created: Vec<(usize, Arc<HeadlessDevice>, Box<dyn Arm>)> = Vec::new();
    let mut scrub: Option<(Scrub, Arc<HeadlessDevice>)> = None;
    let mut build_ms = [0.0f64; 4];
    for slot in order.slots {
        let (device, _) = device_for(options)?;
        if slot == SCRUB_SLOT {
            scrub = Some((Scrub::new(&device)?, device));
            continue;
        }
        let started = Instant::now();
        let built = cell
            .form
            .gpu(&device, cell.n, SLOT_FUSED[slot], FrameTiming::Frame)?;
        build_ms[slot] = started.elapsed().as_secs_f64() * 1e3;
        created.push((slot, device, built));
    }
    created.sort_by_key(|(slot, _, _)| *slot);
    let mut devices: Vec<Arc<HeadlessDevice>> = created
        .iter()
        .map(|(_, device, _)| device.clone())
        .collect();
    let mut arms: Vec<Box<dyn Arm>> = created.into_iter().map(|(_, _, built)| built).collect();
    let (mut scrub, scrub_device) = scrub.ok_or("the scrub device was not opened")?;
    let value = measure_order(
        cell, index, options, order, &mut arms, &mut scrub, &devices, build_ms,
    );
    drop(arms);
    drop(scrub);
    devices.push(scrub_device);
    release(devices)?;
    value
}

/// One round of the four arms in a seeded order: the GPU and the host value of each.
type Round4 = ([Option<f64>; 4], [Option<f64>; 4]);

fn round4(
    arms: &mut [Box<dyn Arm>],
    scrub: &mut Scrub,
    large: bool,
    options: &Options,
    random: &mut Seeded,
) -> BenchResult<Round4> {
    let mut visits = [0usize, 1, 2, 3];
    random.shuffle(&mut visits);
    let (mut gpu, mut host) = ([None; 4], [None; 4]);
    for arm in visits {
        let seen = visit(arms[arm].as_mut(), scrub, large, options)?;
        gpu[arm] = seen.gpu;
        host[arm] = Some(seen.host);
    }
    Ok((gpu, host))
}

/// The four arms' rounds as a quantity: the median of each, F/U, U2/U and F2/F per round and their medians.
fn quantity4(rounds: &[[Option<f64>; 4]]) -> Value {
    let (r_rounds, r) = ratio(rounds, 0, 1);
    let (_, aa) = ratio(rounds, 2, 1);
    let (_, f2_over_f) = ratio(rounds, 3, 0);
    let valid = aa.is_some_and(|aa| (aa - 1.0).abs() <= BAND);
    let medians: Vec<Option<f64>> = (0..4)
        .map(|arm| {
            let values: Vec<f64> = rounds.iter().filter_map(|round| round[arm]).collect();
            (!values.is_empty()).then(|| median(&values))
        })
        .collect();
    json!({
        "median_ns": { "F": medians[0], "U": medians[1], "U2": medians[2], "F2": medians[3] },
        "R": r, "R_rounds": r_rounds, "U2_over_U": aa, "F2_over_F": f2_over_f, "valid": valid,
        "rounds": rounds.iter().map(|round| json!({"F": round[0], "U": round[1], "U2": round[2], "F2": round[3]})).collect::<Vec<_>>(),
    })
}

#[allow(clippy::too_many_arguments)]
fn measure_order(
    cell: Cell,
    index: usize,
    options: &Options,
    order: &Order,
    arms: &mut [Box<dyn Arm>],
    scrub: &mut Scrub,
    devices: &[Arc<HeadlessDevice>],
    build_ms: [f64; 4],
) -> BenchResult<Value> {
    let id = cell.id();
    let creation_order: Vec<&str> = order.slots.iter().map(|&slot| SLOT_NAMES[slot]).collect();
    let position = |slot: usize| order.slots.iter().position(|&s| s == slot).unwrap_or(0);
    let scrub_at = position(SCRUB_SLOT);
    let instances: Vec<Value> = (0..4)
        .map(|arm| {
            json!({
                "arm": SLOT_NAMES[arm],
                "kind": if SLOT_FUSED[arm] { "F" } else { "U" },
                "position": position(arm),
                "after_scrub": position(arm) == scrub_at + 1,
                "build_ms": build_ms[arm],
            })
        })
        .collect();
    // The whole buffers before any timing: F, U2 and F2 against U, and F against the CPU twin's batch and fused kernel.
    let first = read_all(arms)?;
    let (f_vs_u, u2_vs_u, f2_vs_u) = (
        first[0] == first[1],
        first[2] == first[1],
        first[3] == first[1],
    );
    let (f_vs_cpu, f_vs_cpu_fused) = against_twin(cell, &first[0])?;
    let passes_before = passes_of_all(cell, devices)?;
    let correct = json!({
        "f_vs_u": f_vs_u, "u2_vs_u": u2_vs_u, "f2_vs_u": f2_vs_u,
        "f_vs_cpu": f_vs_cpu, "f_vs_cpu_fused": f_vs_cpu_fused,
    });
    let void_cell = |why: &str| {
        Ok(json!({
            "id": id, "form": cell.form.name(), "n": cell.n, "order": order.name,
            "creation_order": creation_order, "correct": correct, "passes": passes_before, "void": why,
        }))
    };
    if !(f_vs_u && u2_vs_u && f2_vs_u && f_vs_cpu != Some(false) && f_vs_cpu_fused != Some(false)) {
        return void_cell(
            "the whole buffers of F or F2 differ from U's or the CPU twin's, or U2's from U's",
        );
    }
    if !dispatches_ok(&passes_before) {
        return void_cell("the dispatches of a frame are not one (F, F2) and two (U, U2)");
    }
    let large = cell.n >= LARGE;
    let mut random = Seeded(options.seed ^ (u64::from(cell.n) << 8) ^ index as u64);
    for _ in 0..WARM_ROUNDS {
        round4(arms, scrub, large, options, &mut random)?;
    }
    let mut gpu_rounds: Vec<[Option<f64>; 4]> = Vec::new();
    let mut host_rounds: Vec<[Option<f64>; 4]> = Vec::new();
    for _ in 0..options.rounds {
        let (gpu, host) = round4(arms, scrub, large, options, &mut random)?;
        gpu_rounds.push(gpu);
        host_rounds.push(host);
    }
    // Once more after the last visit: the whole buffers and the dispatch counts are still the ones before the timing.
    let still_correct = read_all(arms)? == first;
    let passes_after = passes_of_all(cell, devices)?;
    let dispatch_stable = dispatches_ok(&passes_after) && passes_after == passes_before;
    let (gpu, host) = (quantity4(&gpu_rounds), quantity4(&host_rounds));
    let counts = |passes: &[Option<Vec<String>>]| {
        json!({ "F": passes[0].as_ref().map(Vec::len), "U": passes[1].as_ref().map(Vec::len),
                "U2": passes[2].as_ref().map(Vec::len), "F2": passes[3].as_ref().map(Vec::len) })
    };
    let mut cell_json = json!({
        "id": id, "form": cell.form.name(), "n": cell.n,
        "protocol": if large { "scrub, one frame per visit" } else { "steady state, median frame of a visit" },
        "order": order.name, "creation_order": creation_order, "instances": instances,
        "correct": {
            "f_vs_u": f_vs_u, "u2_vs_u": u2_vs_u, "f2_vs_u": f2_vs_u,
            "f_vs_cpu": f_vs_cpu, "f_vs_cpu_fused": f_vs_cpu_fused, "after_last_round": still_correct,
        },
        "dispatches_per_frame": counts(&passes_before),
        "dispatches_after_last_visit": counts(&passes_after),
        "passes": { "F": passes_before[0], "U": passes_before[1], "U2": passes_before[2], "F2": passes_before[3] },
        "build_ms": { "F": build_ms[0], "U": build_ms[1], "U2": build_ms[2], "F2": build_ms[3] },
        "gpu_R": gpu["R"], "gpu_valid": gpu["valid"], "gpu_U_ns": gpu["median_ns"]["U"],
        "gpu": gpu, "host": host,
    });
    if !still_correct {
        cell_json["void"] = json!(
            "the whole buffers changed between the check before the timing and the one after the last round"
        );
    } else if !dispatch_stable {
        cell_json["void"] = json!("the dispatch counts changed or are wrong after the last visit");
    }
    Ok(cell_json)
}

// ---- the pfdflt spike's cells: timing arms at level `Frame`, record arms at level `Passes` ----

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// A visit of a timing arm (level `Frame`), small-size protocol: the median and the mean of the frames, GPU and host.
#[derive(Clone, Copy)]
struct SmallVisit {
    gpu_median: f64,
    gpu_mean: f64,
    host_median: f64,
    host_mean: f64,
}

/// A visit of a record arm (level `Passes`): the span and each pass of the frames, as median and mean over them.
struct Recorded {
    span: (f64, f64),
    /// The stages of each pass, its median duration and its mean duration, in the order of the frame's passes.
    passes: Vec<(String, f64, f64)>,
}

fn visit_small(arm: &mut dyn Arm, options: &Options) -> BenchResult<SmallVisit> {
    for _ in 0..options.warmup {
        arm.frame(true)?;
    }
    let (mut gpu, mut host) = (Vec::new(), Vec::new());
    for _ in 0..options.frames {
        let frame = arm.frame(true)?;
        gpu.push(nanos(
            frame.span.ok_or("this adapter has no timestamp queries")?,
        ));
        host.push(nanos(frame.host));
    }
    Ok(SmallVisit {
        gpu_median: median(&gpu),
        gpu_mean: mean(&gpu),
        host_median: median(&host),
        host_mean: mean(&host),
    })
}

fn visit_record(arm: &mut dyn Arm, options: &Options) -> BenchResult<Recorded> {
    for _ in 0..options.warmup {
        arm.frame(true)?;
    }
    let mut spans = Vec::new();
    let mut names: Vec<String> = Vec::new();
    let mut durations: Vec<Vec<f64>> = Vec::new();
    for k in 0..options.frames {
        let frame = arm.frame(true)?;
        spans.push(nanos(
            frame.span.ok_or("this adapter has no timestamp queries")?,
        ));
        if k == 0 {
            names = frame.passes.iter().map(|(name, _)| name.clone()).collect();
            durations = vec![Vec::new(); names.len()];
        }
        let same = frame.passes.len() == names.len()
            && frame
                .passes
                .iter()
                .zip(&names)
                .all(|((name, _), first)| name == first);
        if !same {
            return Err("the passes of a frame differ from the first frame's".into());
        }
        for (list, (_, duration)) in durations.iter_mut().zip(&frame.passes) {
            list.push(*duration);
        }
    }
    Ok(Recorded {
        span: (median(&spans), mean(&spans)),
        passes: names
            .into_iter()
            .zip(&durations)
            .map(|(name, list)| (name, median(list), mean(list)))
            .collect(),
    })
}

/// The arms of a pfdflt cell: 0 to 2 are F, U, U2 at level `Frame` (the reading), 3 to 5 the same at level `Passes`.
const RECORD_ARMS: usize = 6;

fn run_record_cell(cell: Cell, index: usize, options: &Options) -> BenchResult<Value> {
    let id = cell.id();
    eprintln!("cell {id}");
    // One device per arm, created in an order that rotates with the cell and the seed, alive until the last visit.
    let mut order: Vec<usize> = (0..RECORD_ARMS).collect();
    order.rotate_left((index + options.seed as usize) % RECORD_ARMS);
    let mut created: Vec<(usize, Arc<HeadlessDevice>, Box<dyn Arm>)> = Vec::new();
    let mut build_ms = [0.0f64; RECORD_ARMS];
    for slot in order {
        let (device, _) = device_for(options)?;
        let level = if slot < 3 {
            FrameTiming::Frame
        } else {
            FrameTiming::Passes
        };
        let started = Instant::now();
        let built = cell.form.gpu(&device, cell.n, slot % 3 == 0, level)?;
        build_ms[slot] = started.elapsed().as_secs_f64() * 1e3;
        created.push((slot, device, built));
    }
    created.sort_by_key(|(slot, _, _)| *slot);
    let devices: Vec<Arc<HeadlessDevice>> = created
        .iter()
        .map(|(_, device, _)| device.clone())
        .collect();
    let mut arms: Vec<Box<dyn Arm>> = created.into_iter().map(|(_, _, built)| built).collect();
    let value = measure_record(cell, index, options, &mut arms, build_ms);
    drop(arms);
    release(devices)?;
    value
}

/// A quantity of a pfdflt cell: the median and the mean of each arm in each round (F, U, U2), the ratios of the medians.
fn record_quantity(medians: &[[Option<f64>; 3]], means: &[[Option<f64>; 3]]) -> Value {
    let (r_rounds, r) = ratio(medians, 0, 1);
    let (_, aa) = ratio(medians, 2, 1);
    let valid = aa.is_some_and(|aa| (aa - 1.0).abs() <= BAND);
    let arm_median = |rounds: &[[Option<f64>; 3]], arm: usize| -> Option<f64> {
        let values: Vec<f64> = rounds.iter().filter_map(|round| round[arm]).collect();
        (!values.is_empty()).then(|| median(&values))
    };
    let difference = |rounds: &[[Option<f64>; 3]], a: usize, b: usize| -> Option<f64> {
        let values: Vec<f64> = rounds
            .iter()
            .filter_map(|round| Some(round[a]? - round[b]?))
            .collect();
        (!values.is_empty()).then(|| median(&values))
    };
    let both = |rounds: &[[Option<f64>; 3]]| -> Vec<Value> {
        rounds
            .iter()
            .map(|round| json!({"F": round[0], "U": round[1], "U2": round[2]}))
            .collect()
    };
    json!({
        "median_ns": { "F": arm_median(medians, 0), "U": arm_median(medians, 1), "U2": arm_median(medians, 2) },
        "R": r, "R_rounds": r_rounds, "U2_over_U": aa, "valid": valid,
        "F_minus_U_ns": difference(medians, 0, 1),
        "U2_minus_U_ns": difference(medians, 2, 1),
        "rounds": both(medians),
        "mean_rounds": both(means),
        "mean_F_minus_U_ns": difference(means, 0, 1),
    })
}

fn recorded_json(visit: &Recorded) -> Value {
    json!({
        "span_median_ns": visit.span.0,
        "span_mean_ns": visit.span.1,
        "passes": visit.passes.iter().map(|(stages, median, mean)| json!({"stages": stages, "median_ns": median, "mean_ns": mean})).collect::<Vec<_>>(),
    })
}

fn measure_record(
    cell: Cell,
    index: usize,
    options: &Options,
    arms: &mut [Box<dyn Arm>],
    build_ms: [f64; RECORD_ARMS],
) -> BenchResult<Value> {
    let id = cell.id();
    // The whole buffers before any timing: every arm (both levels) holds U's; F also against the CPU twin's batch (the
    // members) and the twin's fused kernel.
    let first = read_all(arms)?;
    let f_vs_u = first[0] == first[1];
    let u2_vs_u = first[2] == first[1];
    let record_vs_u = first[3..].iter().all(|outputs| *outputs == first[1]);
    let (f_vs_cpu, f_vs_cpu_fused) = against_twin(cell, &first[0])?;
    // The structure of a frame at level `Passes`: F one pass, a joined name; U two passes, as written.
    let passes_f = arms[3].frame(true)?.passes;
    let passes_u = arms[4].frame(true)?.passes;
    let joined = passes_f.len() == 1 && passes_f[0].0.contains('+');
    let separate = passes_u.len() == 2 && passes_u.iter().all(|(name, _)| !name.contains('+'));
    let names = |passes: &[(String, f64)]| -> Vec<String> {
        passes.iter().map(|(name, _)| name.clone()).collect()
    };
    if !(f_vs_u
        && u2_vs_u
        && record_vs_u
        && f_vs_cpu != Some(false)
        && f_vs_cpu_fused != Some(false)
        && joined
        && separate)
    {
        return Ok(json!({
            "id": id, "form": cell.form.name(), "n": cell.n,
            "correct": { "f_vs_u": f_vs_u, "u2_vs_u": u2_vs_u, "record_arms_vs_u": record_vs_u, "f_vs_cpu": f_vs_cpu, "f_vs_cpu_fused": f_vs_cpu_fused },
            "passes": { "F": names(&passes_f), "U": names(&passes_u) },
            "void": "the whole buffers of an arm differ, or F is not one grouped pass and U two as written",
        }));
    }
    let mut random = Seeded(options.seed ^ (u64::from(cell.n) << 8) ^ index as u64);
    let mut order: Vec<usize> = (0..RECORD_ARMS).collect();
    let mut round =
        |arms: &mut [Box<dyn Arm>]| -> BenchResult<(SmallVisit3, [Option<Recorded>; 3])> {
            random.shuffle(&mut order);
            let mut small: [Option<SmallVisit>; 3] = [None; 3];
            let mut recorded: [Option<Recorded>; 3] = [None, None, None];
            for &arm in &order {
                if arm < 3 {
                    small[arm] = Some(visit_small(arms[arm].as_mut(), options)?);
                } else {
                    recorded[arm - 3] = Some(visit_record(arms[arm].as_mut(), options)?);
                }
            }
            Ok((small, recorded))
        };
    for _ in 0..WARM_ROUNDS {
        round(arms)?;
    }
    let mut gpu_median: Vec<[Option<f64>; 3]> = Vec::new();
    let mut gpu_mean: Vec<[Option<f64>; 3]> = Vec::new();
    let mut host_median: Vec<[Option<f64>; 3]> = Vec::new();
    let mut host_mean: Vec<[Option<f64>; 3]> = Vec::new();
    let mut records: [Vec<Value>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for _ in 0..options.rounds {
        let (small, recorded) = round(arms)?;
        let pick = |f: fn(&SmallVisit) -> f64| -> [Option<f64>; 3] {
            [0, 1, 2].map(|arm| small[arm].as_ref().map(f))
        };
        gpu_median.push(pick(|v| v.gpu_median));
        gpu_mean.push(pick(|v| v.gpu_mean));
        host_median.push(pick(|v| v.host_median));
        host_mean.push(pick(|v| v.host_mean));
        for (arm, visit) in recorded.iter().enumerate() {
            records[arm].push(visit.as_ref().map_or(Value::Null, recorded_json));
        }
    }
    // The check once more after the last round.
    let after = read_all(arms)?;
    let still_correct = after == first;
    let (gpu, host) = (
        record_quantity(&gpu_median, &gpu_mean),
        record_quantity(&host_median, &host_mean),
    );
    let mut cell_json = json!({
        "id": id, "form": cell.form.name(), "n": cell.n,
        "protocol": "steady state, median frame of a visit (mean beside it); timing arms at level Frame, record arms at level Passes",
        "correct": { "f_vs_u": f_vs_u, "u2_vs_u": u2_vs_u, "record_arms_vs_u": record_vs_u, "f_vs_cpu": f_vs_cpu, "f_vs_cpu_fused": f_vs_cpu_fused, "after_last_round": still_correct },
        "dispatches_per_frame": { "F": passes_f.len(), "U": passes_u.len() },
        "passes": { "F": names(&passes_f), "U": names(&passes_u) },
        "build_ms": { "F": build_ms[0], "U": build_ms[1], "U2": build_ms[2], "F_passes": build_ms[3], "U_passes": build_ms[4], "U2_passes": build_ms[5] },
        "gpu_R": gpu["R"], "gpu_valid": gpu["valid"], "gpu_U_ns": gpu["median_ns"]["U"], "host_R": host["R"], "host_valid": host["valid"],
        "gpu": gpu,
        "host": host,
        "record": { "F": records[0], "U": records[1], "U2": records[2] },
    });
    if !still_correct {
        cell_json["void"] = json!(
            "the whole buffers changed between the check before the timing and the one after the last round"
        );
    }
    Ok(cell_json)
}

/// What a round of the timing arms gave, in the order F, U, U2.
type SmallVisit3 = [Option<SmallVisit>; 3];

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
    let list = cells(&options.cells, options.sizes.as_deref())?;
    if options.order.is_some()
        && list
            .iter()
            .any(|cell| cell.form.pair().is_some() || matches!(cell.form, Form::HeavyS(_)))
    {
        return Err(
            "--order is for timed cells only (not the structural or the pfdflt `d` cells)".into(),
        );
    }
    for (index, cell) in list.into_iter().enumerate() {
        let outcome = match (cell.form.pair(), options.order) {
            (Some(pair), _) => run_structural(cell, pair, options),
            (None, _) if matches!(cell.form, Form::HeavyS(_)) => {
                run_record_cell(cell, index, options)
            }
            (None, Some(order)) => run_order_cell(cell, index, options, order),
            (None, None) => run_cell(cell, index, options.rounds, options),
        };
        match outcome {
            Ok(value) => results.push(value),
            // A cell the adapter cannot build or run (a buffer over its limit) is dropped and labelled; the series goes on.
            // A structural cell allocates a few KB: an error there is a failure of the check, never a dropped cell.
            Err(error) if cell.form.pair().is_some() => results.push(json!({
                "id": cell.id(), "form": cell.form.name(), "n": cell.n,
                "void": format!("the structural cell failed: {error}"),
            })),
            Err(error) => results.push(json!({
                "id": cell.id(), "form": cell.form.name(), "n": cell.n,
                "dropped": error.to_string(),
            })),
        }
    }
    // A cell whose buffers differ is a correctness failure: the run exits non-zero (after writing what it has).
    let ok = results.iter().all(|cell| cell.get("void").is_none());
    let mut document = json!({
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
    if let Some(order) = options.order {
        // Only a run with `--order` carries these; every other run's document is unchanged.
        document["order"] = json!(order.name);
        document["creation_order"] = json!(
            order
                .slots
                .iter()
                .map(|&slot| SLOT_NAMES[slot])
                .collect::<Vec<_>>()
        );
    }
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

/// `gust-bench fusion cells --cells SET [--sizes N,N]`: the index and id of each cell of a set in run order (no GPU).
fn list_cells(options: &Options) -> BenchResult<bool> {
    for (index, cell) in cells(&options.cells, options.sizes.as_deref())?
        .into_iter()
        .enumerate()
    {
        println!("{index} {}", cell.id());
    }
    Ok(true)
}

/// `gust-bench fusion ...`: the rows of the fused pair.
pub fn main(args: &[String]) -> BenchResult<bool> {
    let Some((command, rest)) = args.split_first() else {
        return Err(USAGE.into());
    };
    let options = parse(rest, command != "cells")?;
    match command.as_str() {
        "run" => run(&options),
        "probe" => probe(&options),
        "cells" => list_cells(&options),
        _ => Err(USAGE.into()),
    }
}
