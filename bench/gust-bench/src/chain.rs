//! `gust-bench chain`: the producer-consumer chain spike, the 5090 half (m14.pfpc0). The bench is
//! only the instrument of the spike's registration; the readings are its judge script's, kept outside the repository.
//!
//! A chain is a stage `p` and a stage `q` that reads `p` at the reader's own index (`q[i] = g(p[i], ..)`); a chain of 3 adds
//! `r[i] = h(q[i], ..)`. Each timed cell is one chain, one weight and one row count, with four timed arms (registration
//! section 3): `U` the stages as written (every intermediate stored), `K` one stage that writes every intermediate and the
//! result at the own index through scatter targets (`K_s`), `E` one plain stage that returns the final column only (`E_p`),
//! `U2` a second copy of `U` (the A/A control); plus the sacrificial device `S0` (a copy of `U`, never timed). The forms
//! cell `CF-light-n16777216` has four arms and no `U`: `K_s`, `K_f` (the hidden `fused(..)` clause), `E_p` and `E_s` (a
//! scatter of one target), in the slots of `U`, `K`, `U2` and `E`.
//!
//! ```text
//! gust-bench chain run   --out FILE --seed 11|22|33|44 (--group S|L|L1|L2|S1b|L1b|S2e|L2e | --cells ID,ID) [--adapter NAME]
//!                        [--rounds N] [--frames N] [--warmup N] [--discard-times | --exact-only]
//! gust-bench chain form-probe --out FILE [--adapter NAME] [--rows N] [--cpu-only]  (untimed: the forms of registration section 7 item 7)
//! gust-bench chain control    --out FILE [--adapter NAME]               (untimed: CX-light-n1000, registration section 4)
//! gust-bench chain cells [--group S|L|L1|L2|S1b|L1b|S2e|L2e]                            (the ids, no GPU)
//! ```
//!
//! `--discard-times` runs every visit and stores no time at all (the smoke); `--exact-only` runs no visit (the exactness and
//! the dispatch counts of every cell). Both build with `RUSTFLAGS=--cfg=gust_dual`: the whole buffers of `U` are compared
//! with the CPU twin's batch, which runs the members as written. The twin is recomputed per call (no cache); inside one call
//! a twin that an earlier cell computed is reused (the forms cell reads the twin of the light chain of 2 at its size).
//!
//! The closing series of the built chain (m14.pfcm1b, cells set `b`) adds two kinds of cell to
//! the same four slots. A built cell `B2-<weight>-n<rows>` holds `U` (the stages as written, no fuse clause), `B` (the same text
//! with `fuse(on);`, the built kept-store chain), `K_s` (the hand kernel, in the slot E) and `U2`. The Q8 cell
//! `BE-light-n16777216` holds `E_p`, `E_b` (a superset kernel: a scatter of `p` and `q` that stores `p` only on a path no row
//! takes), `E_s` and a second `E_p` in the slots U, K, E and U2. Groups `S1b` and `L1b` carry them.
//!
//! The functions marked "copy of fusion.rs:N" are copies of the private helpers of `fusion.rs` at dev 0579c3f3 (that file is
//! not touched, registration section 7): `text`, `Frame`, `nanos`, `median`, `Scrub`, `device_for`, `visit`, `release`. Each
//! says what differs.

#[cfg(feature = "slang-runtime")]
pub use imp::main;

#[cfg(not(feature = "slang-runtime"))]
pub fn main(_args: &[String]) -> crate::backend::BenchResult<bool> {
    Err("chain needs a build with the slang-runtime feature".into())
}

#[cfg(feature = "slang-runtime")]
mod imp {
    use std::{
        collections::HashMap,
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

    const USAGE: &str = "usage: gust-bench chain run --out FILE --seed 11|22|33|44 (--group S|L|L1|L2|S1b|L1b|S2e|L2e | --cells ID,ID) [--adapter NAME] [--rounds N] [--frames N] [--warmup N] [--discard-times | --exact-only]\n       gust-bench chain form-probe --out FILE [--adapter NAME] [--rows N] [--cpu-only]\n       gust-bench chain control --out FILE [--adapter NAME]\n       gust-bench chain cells [--group S|L|L1|L2|S1b|L1b|S2e|L2e]";

    /// The timed rounds of a cell, the frames of a small-size visit and its unmeasured frames (registration section 5).
    const ROUNDS: usize = 30;
    const FRAMES: usize = 200;
    const WARMUP: usize = 20;
    /// The unmeasured rounds before the timed ones.
    const WARM_ROUNDS: usize = 3;
    /// The words of each of the four scrub buffers: 4 x 2^24 words is 256 MB, read and written.
    const SCRUB_WORDS: u32 = 1 << 24;
    /// Rows from this count on are timed one frame per visit behind a scrub.
    const LARGE: u32 = 1 << 20;
    /// The A/A band, the level rule's constants and the 5090's tick (registration section 5).
    const AA_BAND: f64 = 0.03;
    /// The A/A band as the inclusive interval the judge tests (`0.97 <= U2/U <= 1.03`, the same form in both).
    const AA_LO: f64 = 0.97;
    const AA_HI: f64 = 1.03;
    const HIGH_FACTOR: f64 = 1.5;
    const SPLIT: f64 = 0.03;
    const MIN_GROUP: usize = 5;
    const TICK_NS_5090: f64 = 32.0;
    /// The moduli of the input words: the light chain of 3 stays under 2^32 (the largest value is 2.7e9), the heavy loop
    /// works below 65521 for any word.
    const LIGHT_MODULUS: u32 = 211;
    const HEAVY_MODULUS: u32 = 1000;
    /// The rows of the control cell.
    const CONTROL_ROWS: u32 = 1000;
    /// The one pass of the built arm B (registration section 6, K2): the pass name the form probe recorded (registration section
    /// 14). A B that ran other than one dispatch of this name voids its cell ("the built arm did not fuse").
    const B_PASS_NAME: &str = "p+q";
    /// The one pass of the built elided arm E (m14.pfcm2): the same name as B's, since the kernel is the same pair; the form
    /// probe records it and a cell whose E ran other than one dispatch of this name is void. Nothing at run time tells E from B:
    /// the export of the pinned commit does.
    const E_PASS_NAME: &str = "p+q";

    /// Copy of fusion.rs:119, unchanged.
    fn text<E: Display>(error: E) -> String {
        error.to_string()
    }

    /// The word of column `col` at row `i` of an input (copy of the idea of `Elem::value`, fusion.rs:132, with a modulus).
    fn word(col: u32, i: u32, modulus: u32) -> u32 {
        (i * 7 + col * 13 + 1) % modulus
    }

    // ---- the arms ----

    /// What one frame of an arm gave (copy of fusion.rs:153; the pass record is left out).
    struct Frame {
        /// The GPU time of the frame (`FrameTimes::span`); `None` on an adapter without timestamp queries and on the twin.
        span: Option<Duration>,
        /// From the call's begin to the last ticket resolved (or the frame complete, when no ticket was taken).
        host: Duration,
        /// The whole columns ticketed, as words, in the order of the arm's outputs.
        outputs: Vec<Vec<u32>>,
    }

    /// What a frame tickets: the final column only (every timed frame, registration section 3), or every column the block
    /// returns (the exactness readings, outside the timed visits).
    #[derive(Clone, Copy)]
    enum Read {
        Final,
        All,
    }

    /// A built batch of one form on one device, which runs frames (copy of fusion.rs:166, changed: `frame` takes `Read` instead
    /// of a `bool`, `shape` replaces the names method, and there is no `pass_names`).
    trait Arm {
        fn frame(&mut self, read: Read) -> BenchResult<Frame>;
        /// The names of the passes of one frame (level `Passes` arms only): the structural dispatch count of the form.
        fn passes(&mut self) -> BenchResult<Option<Vec<String>>>;
        /// The inputs the host writes (once, in the first frame) and the columns the block returns.
        fn shape(&self) -> (usize, usize);
    }

    /// The batch of a form: `ins` are the plain input columns (written by the first frame, never again), `outs` the columns the
    /// block returns, the intermediates first and the final column last.
    struct ChainArm<D: BatchDevice> {
        batch: Batch<D>,
        n: u32,
        modulus: u32,
        ins: Vec<Stage<u32, D1>>,
        outs: Vec<Stage<u32, D1>>,
        written: bool,
    }

    impl<D: BatchDevice> ChainArm<D> {
        fn new(
            batch: Batch<D>,
            n: u32,
            modulus: u32,
            ins: Vec<Stage<u32, D1>>,
            outs: Vec<Stage<u32, D1>>,
        ) -> Self {
            Self {
                batch,
                n,
                modulus,
                ins,
                outs,
                written: false,
            }
        }
    }

    impl<D: BatchDevice> Arm for ChainArm<D>
    where
        D::Buffer<u32>: 'static,
    {
        fn frame(&mut self, read: Read) -> BenchResult<Frame> {
            let start = Instant::now();
            let mut run = pollster::block_on(self.batch.begin()).map_err(text)?;
            if !self.written {
                for (col, stage) in self.ins.iter().enumerate() {
                    let column: Vec<u32> = (0..self.n)
                        .map(|i| word(col as u32, i, self.modulus))
                        .collect();
                    run.write(stage, &column).map_err(text)?;
                }
                self.written = true;
            }
            let mut tickets = Vec::new();
            match read {
                Read::Final => {
                    if let Some(stage) = self.outs.last() {
                        tickets.push(run.ticket(stage).map_err(text)?);
                    }
                }
                Read::All => {
                    for stage in &self.outs {
                        tickets.push(run.ticket(stage).map_err(text)?);
                    }
                }
            }
            let time = run.time();
            let submitted = run.submit().map_err(text)?;
            submitted.wait().map_err(text)?;
            // The raw results: the clock stops when the last ticket has resolved, before anything is converted.
            let mut outputs = Vec::new();
            for ticket in tickets {
                outputs.push(pollster::block_on(ticket).map_err(text)?);
            }
            let host = start.elapsed();
            let times = pollster::block_on(time).map_err(text)?;
            Ok(Frame {
                span: times.as_ref().map(|times| times.span),
                host,
                outputs,
            })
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

        fn shape(&self) -> (usize, usize) {
            (self.ins.len(), self.outs.len())
        }
    }

    // ---- the builds ----

    /// The plain stages as written (arm U, U2 and the sacrificial copy), on one device type: the twin's batch too.
    macro_rules! u_forms {
        ($device:ty) => {
            /// Chain of 2, light: `p = (x+3)*(x^5)`, `q = (p+7)*(y+11)`; two stages, every intermediate stored.
            pub(super) fn u_light2(
                device: &Arc<$device>,
                n: u32,
                level: FrameTiming,
            ) -> Result<ChainArm<$device>, Error> {
                let (batch, (x, y, p, q)) = gpu_batch!("c2_light_u", on(device); in_flight(1); |b| {
                    b.frame_timing(level);
                    let x = b.input::<u32>(n);
                    let y = b.input::<u32>(n);
                    let p = gpu_task!(n, |i| -> u32 { (x[i] + 3u32) * (x[i] ^ 5u32) });
                    let q = gpu_task!(n, |i| -> u32 { (p[i] + 7u32) * (y[i] + 11u32) });
                    (x, y, p, q)
                })?;
                Ok(ChainArm::new(batch, n, LIGHT_MODULUS, vec![x, y], vec![p, q]))
            }

            /// Chain of 2, heavy: 64 steps of the A-heavy loop in each stage, the consumer's loop seeded by the producer's value.
            pub(super) fn u_heavy2(
                device: &Arc<$device>,
                n: u32,
                level: FrameTiming,
            ) -> Result<ChainArm<$device>, Error> {
                let (batch, (x, y, p, q)) = gpu_batch!("c2_heavy_u", on(device); in_flight(1); |b| {
                    b.frame_timing(level);
                    let x = b.input::<u32>(n);
                    let y = b.input::<u32>(n);
                    let p = gpu_task!(n, |i| -> u32 {
                        let mut v = x[i] % 65521u32;
                        for _k in 0u32..64u32 { v = (v * 3u32 + y[i]) % 65521u32; }
                        v
                    });
                    let q = gpu_task!(n, |i| -> u32 {
                        let mut w = p[i] % 65521u32;
                        for _k in 0u32..64u32 { w = (w * 3u32 + y[i]) % 65521u32; }
                        w
                    });
                    (x, y, p, q)
                })?;
                Ok(ChainArm::new(batch, n, HEAVY_MODULUS, vec![x, y], vec![p, q]))
            }

            /// Chain of 3, light: the chain of 2 and `r = (q+13)*(z+17)`.
            pub(super) fn u_light3(
                device: &Arc<$device>,
                n: u32,
                level: FrameTiming,
            ) -> Result<ChainArm<$device>, Error> {
                let (batch, (x, y, z, p, q, r)) = gpu_batch!("c3_light_u", on(device); in_flight(1); |b| {
                    b.frame_timing(level);
                    let x = b.input::<u32>(n);
                    let y = b.input::<u32>(n);
                    let z = b.input::<u32>(n);
                    let p = gpu_task!(n, |i| -> u32 { (x[i] + 3u32) * (x[i] ^ 5u32) });
                    let q = gpu_task!(n, |i| -> u32 { (p[i] + 7u32) * (y[i] + 11u32) });
                    let r = gpu_task!(n, |i| -> u32 { (q[i] + 13u32) * (z[i] + 17u32) });
                    (x, y, z, p, q, r)
                })?;
                Ok(ChainArm::new(batch, n, LIGHT_MODULUS, vec![x, y, z], vec![p, q, r]))
            }

            /// The control CX at 1000 rows: the consumer reads the producer at `(i + 1) % 1000`, a read at an index that is not
            /// its own, so no fused kernel may take the pair.
            pub(super) fn cx_u(
                device: &Arc<$device>,
                level: FrameTiming,
            ) -> Result<ChainArm<$device>, Error> {
                let (batch, (x, y, p, q)) = gpu_batch!("cx_light_u", on(device); in_flight(1); |b| {
                    b.frame_timing(level);
                    let x = b.input::<u32>(1000u32);
                    let y = b.input::<u32>(1000u32);
                    let p = gpu_task!(1000u32, |i| -> u32 { (x[i] + 3u32) * (x[i] ^ 5u32) });
                    let q = gpu_task!(1000u32, |i| -> u32 { (p[(i + 1u32) % 1000u32] + 7u32) * (y[i] + 11u32) });
                    (x, y, p, q)
                })?;
                Ok(ChainArm::new(batch, CONTROL_ROWS, LIGHT_MODULUS, vec![x, y], vec![p, q]))
            }
        };
    }

    /// The forms only the GPU runs: K_s, E_p, K_f, E_s and the control's naive hand-fusion.
    macro_rules! gpu_forms {
        ($device:ty) => {
            /// K_s, chain of 2 light: one stage that writes `p` and `q` at the own index through two scatter targets, `p` computed
            /// once into a local; the targets are inputs of the block (the block's only stage has no result of its own).
            pub(super) fn ks_light2(
                device: &Arc<$device>,
                n: u32,
                level: FrameTiming,
            ) -> Result<ChainArm<$device>, Error> {
                let (batch, (x, y, p, q)) = gpu_batch!("c2_light_ks", on(device); in_flight(1); |b| {
                    b.frame_timing(level);
                    let x = b.input::<u32>(n);
                    let y = b.input::<u32>(n);
                    let p = b.input::<u32>(n);
                    let q = b.input::<u32>(n);
                    #[allow(clippy::let_unit_value)]
                    let _stage = gpu_task!(n, scatter(&mut p, &mut q), |i| {
                        let a = (x[i] + 3u32) * (x[i] ^ 5u32);
                        p[i] = a;
                        q[i] = (a + 7u32) * (y[i] + 11u32);
                    });
                    (x, y, p, q)
                })?;
                Ok(ChainArm::new(batch, n, LIGHT_MODULUS, vec![x, y], vec![p, q]))
            }

            /// K_s, chain of 2 heavy: both loops, the stores after them (a store in a loop is GUST-E1025).
            pub(super) fn ks_heavy2(
                device: &Arc<$device>,
                n: u32,
                level: FrameTiming,
            ) -> Result<ChainArm<$device>, Error> {
                let (batch, (x, y, p, q)) = gpu_batch!("c2_heavy_ks", on(device); in_flight(1); |b| {
                    b.frame_timing(level);
                    let x = b.input::<u32>(n);
                    let y = b.input::<u32>(n);
                    let p = b.input::<u32>(n);
                    let q = b.input::<u32>(n);
                    #[allow(clippy::let_unit_value)]
                    let _stage = gpu_task!(n, scatter(&mut p, &mut q), |i| {
                        let mut v = x[i] % 65521u32;
                        for _k in 0u32..64u32 { v = (v * 3u32 + y[i]) % 65521u32; }
                        p[i] = v;
                        let mut w = v % 65521u32;
                        for _k in 0u32..64u32 { w = (w * 3u32 + y[i]) % 65521u32; }
                        q[i] = w;
                    });
                    (x, y, p, q)
                })?;
                Ok(ChainArm::new(batch, n, HEAVY_MODULUS, vec![x, y], vec![p, q]))
            }

            /// K_s, chain of 3 light: three scatter targets.
            #[allow(clippy::too_many_arguments)]
            pub(super) fn ks_light3(
                device: &Arc<$device>,
                n: u32,
                level: FrameTiming,
            ) -> Result<ChainArm<$device>, Error> {
                let (batch, (x, y, z, p, q, r)) = gpu_batch!("c3_light_ks", on(device); in_flight(1); |b| {
                    b.frame_timing(level);
                    let x = b.input::<u32>(n);
                    let y = b.input::<u32>(n);
                    let z = b.input::<u32>(n);
                    let p = b.input::<u32>(n);
                    let q = b.input::<u32>(n);
                    let r = b.input::<u32>(n);
                    #[allow(clippy::let_unit_value)]
                    let _stage = gpu_task!(n, scatter(&mut p, &mut q, &mut r), |i| {
                        let a = (x[i] + 3u32) * (x[i] ^ 5u32);
                        p[i] = a;
                        let c = (a + 7u32) * (y[i] + 11u32);
                        q[i] = c;
                        r[i] = (c + 13u32) * (z[i] + 17u32);
                    });
                    (x, y, z, p, q, r)
                })?;
                Ok(ChainArm::new(batch, n, LIGHT_MODULUS, vec![x, y, z], vec![p, q, r]))
            }

            /// E_p, chain of 2 light: one plain stage that returns the final column only.
            pub(super) fn ep_light2(
                device: &Arc<$device>,
                n: u32,
                level: FrameTiming,
            ) -> Result<ChainArm<$device>, Error> {
                let (batch, (x, y, q)) = gpu_batch!("c2_light_ep", on(device); in_flight(1); |b| {
                    b.frame_timing(level);
                    let x = b.input::<u32>(n);
                    let y = b.input::<u32>(n);
                    let q = gpu_task!(n, |i| -> u32 {
                        let a = (x[i] + 3u32) * (x[i] ^ 5u32);
                        (a + 7u32) * (y[i] + 11u32)
                    });
                    (x, y, q)
                })?;
                Ok(ChainArm::new(batch, n, LIGHT_MODULUS, vec![x, y], vec![q]))
            }

            /// E_p, chain of 2 heavy.
            pub(super) fn ep_heavy2(
                device: &Arc<$device>,
                n: u32,
                level: FrameTiming,
            ) -> Result<ChainArm<$device>, Error> {
                let (batch, (x, y, q)) = gpu_batch!("c2_heavy_ep", on(device); in_flight(1); |b| {
                    b.frame_timing(level);
                    let x = b.input::<u32>(n);
                    let y = b.input::<u32>(n);
                    let q = gpu_task!(n, |i| -> u32 {
                        let mut v = x[i] % 65521u32;
                        for _k in 0u32..64u32 { v = (v * 3u32 + y[i]) % 65521u32; }
                        let mut w = v % 65521u32;
                        for _k in 0u32..64u32 { w = (w * 3u32 + y[i]) % 65521u32; }
                        w
                    });
                    (x, y, q)
                })?;
                Ok(ChainArm::new(batch, n, HEAVY_MODULUS, vec![x, y], vec![q]))
            }

            /// E_p, chain of 3 light.
            pub(super) fn ep_light3(
                device: &Arc<$device>,
                n: u32,
                level: FrameTiming,
            ) -> Result<ChainArm<$device>, Error> {
                let (batch, (x, y, z, r)) = gpu_batch!("c3_light_ep", on(device); in_flight(1); |b| {
                    b.frame_timing(level);
                    let x = b.input::<u32>(n);
                    let y = b.input::<u32>(n);
                    let z = b.input::<u32>(n);
                    let r = gpu_task!(n, |i| -> u32 {
                        let a = (x[i] + 3u32) * (x[i] ^ 5u32);
                        let c = (a + 7u32) * (y[i] + 11u32);
                        (c + 13u32) * (z[i] + 17u32)
                    });
                    (x, y, z, r)
                })?;
                Ok(ChainArm::new(batch, n, LIGHT_MODULUS, vec![x, y, z], vec![r]))
            }

            /// E_s, chain of 2 light: the elided form written as a scatter of one target.
            pub(super) fn es_light2(
                device: &Arc<$device>,
                n: u32,
                level: FrameTiming,
            ) -> Result<ChainArm<$device>, Error> {
                let (batch, (x, y, q)) = gpu_batch!("c2_light_es", on(device); in_flight(1); |b| {
                    b.frame_timing(level);
                    let x = b.input::<u32>(n);
                    let y = b.input::<u32>(n);
                    let q = b.input::<u32>(n);
                    #[allow(clippy::let_unit_value)]
                    let _stage = gpu_task!(n, scatter(&mut q), |i| {
                        let a = (x[i] + 3u32) * (x[i] ^ 5u32);
                        q[i] = (a + 7u32) * (y[i] + 11u32);
                    });
                    (x, y, q)
                })?;
                Ok(ChainArm::new(batch, n, LIGHT_MODULUS, vec![x, y], vec![q]))
            }

            /// K_f, chain of 2 light: the hidden `fused(..)` clause (form F of the sibling series), `q`'s body recomputing `p` from `x`.
            /// Both results are stored, as the fused sibling kernel does.
            pub(super) fn kf_light2(
                device: &Arc<$device>,
                n: u32,
                level: FrameTiming,
            ) -> Result<ChainArm<$device>, Error> {
                let (batch, (ins, outs)) = gust::batch::build("c2_light_kf", device, 1, |b| {
                    b.frame_timing(level);
                    b.next_name("x");
                    let x = b.input::<u32, _>(n);
                    b.next_name("y");
                    let y = b.input::<u32, _>(n);
                    let (p, q) = gpu_task!(
                        batch(b, "p"); fused("q");
                        n, [x: Stage<u32>], |i| -> u32 { (x[i] + 3u32) * (x[i] ^ 5u32) },
                        n, [x: Stage<u32>, y: Stage<u32>], |i| -> u32 { ((x[i] + 3u32) * (x[i] ^ 5u32) + 7u32) * (y[i] + 11u32) }
                    );
                    for handle in [&x, &y, &p, &q] {
                        b.expose(handle);
                    }
                    (vec![x, y], vec![p, q])
                })?;
                Ok(ChainArm::new(batch, n, LIGHT_MODULUS, ins, outs))
            }

            /// B, chain of 2 light (the built arm of registration section 2): the text of `u_light2` with `fuse(on);`, so that the
            /// grouping offers the chain `p -> q` as one kernel that keeps `p` stored. `p` and `q` are both returned.
            pub(super) fn b_light2(
                device: &Arc<$device>,
                n: u32,
                level: FrameTiming,
            ) -> Result<ChainArm<$device>, Error> {
                let (batch, (x, y, p, q)) = gpu_batch!("c2_light_b", on(device); in_flight(1); fuse(on); |b| {
                    b.frame_timing(level);
                    let x = b.input::<u32>(n);
                    let y = b.input::<u32>(n);
                    let p = gpu_task!(n, |i| -> u32 { (x[i] + 3u32) * (x[i] ^ 5u32) });
                    let q = gpu_task!(n, |i| -> u32 { (p[i] + 7u32) * (y[i] + 11u32) });
                    (x, y, p, q)
                })?;
                Ok(ChainArm::new(batch, n, LIGHT_MODULUS, vec![x, y], vec![p, q]))
            }

            /// B, chain of 2 heavy: the text of `u_heavy2` with `fuse(on);`.
            pub(super) fn b_heavy2(
                device: &Arc<$device>,
                n: u32,
                level: FrameTiming,
            ) -> Result<ChainArm<$device>, Error> {
                let (batch, (x, y, p, q)) = gpu_batch!("c2_heavy_b", on(device); in_flight(1); fuse(on); |b| {
                    b.frame_timing(level);
                    let x = b.input::<u32>(n);
                    let y = b.input::<u32>(n);
                    let p = gpu_task!(n, |i| -> u32 {
                        let mut v = x[i] % 65521u32;
                        for _k in 0u32..64u32 { v = (v * 3u32 + y[i]) % 65521u32; }
                        v
                    });
                    let q = gpu_task!(n, |i| -> u32 {
                        let mut w = p[i] % 65521u32;
                        for _k in 0u32..64u32 { w = (w * 3u32 + y[i]) % 65521u32; }
                        w
                    });
                    (x, y, p, q)
                })?;
                Ok(ChainArm::new(batch, n, HEAVY_MODULUS, vec![x, y], vec![p, q]))
            }

            /// E, chain of 2 light (the built elided arm, m14.pfcm2): the text of `b_light2` with the tail `(x, y, q)`, so that `p` is
            /// not named after the pair and the grouping drops its store. `p` stays allocated and bound but is not returned.
            pub(super) fn e_light2(
                device: &Arc<$device>,
                n: u32,
                level: FrameTiming,
            ) -> Result<ChainArm<$device>, Error> {
                let (batch, (x, y, q)) = gpu_batch!("c2_light_e", on(device); in_flight(1); fuse(on); |b| {
                    b.frame_timing(level);
                    let x = b.input::<u32>(n);
                    let y = b.input::<u32>(n);
                    let p = gpu_task!(n, |i| -> u32 { (x[i] + 3u32) * (x[i] ^ 5u32) });
                    let q = gpu_task!(n, |i| -> u32 { (p[i] + 7u32) * (y[i] + 11u32) });
                    (x, y, q)
                })?;
                Ok(ChainArm::new(batch, n, LIGHT_MODULUS, vec![x, y], vec![q]))
            }

            /// E, chain of 2 heavy: the text of `b_heavy2` with the tail `(x, y, q)`.
            pub(super) fn e_heavy2(
                device: &Arc<$device>,
                n: u32,
                level: FrameTiming,
            ) -> Result<ChainArm<$device>, Error> {
                let (batch, (x, y, q)) = gpu_batch!("c2_heavy_e", on(device); in_flight(1); fuse(on); |b| {
                    b.frame_timing(level);
                    let x = b.input::<u32>(n);
                    let y = b.input::<u32>(n);
                    let p = gpu_task!(n, |i| -> u32 {
                        let mut v = x[i] % 65521u32;
                        for _k in 0u32..64u32 { v = (v * 3u32 + y[i]) % 65521u32; }
                        v
                    });
                    let q = gpu_task!(n, |i| -> u32 {
                        let mut w = p[i] % 65521u32;
                        for _k in 0u32..64u32 { w = (w * 3u32 + y[i]) % 65521u32; }
                        w
                    });
                    (x, y, q)
                })?;
                Ok(ChainArm::new(batch, n, HEAVY_MODULUS, vec![x, y], vec![q]))
            }

            /// U_q, chain of 2 light (the M cell): the text of `u_light2` with the tail `(x, y, q)`; two stages as written, `p`
            /// computed and stored, and only `q` returned.
            pub(super) fn uq_light2(
                device: &Arc<$device>,
                n: u32,
                level: FrameTiming,
            ) -> Result<ChainArm<$device>, Error> {
                let (batch, (x, y, q)) = gpu_batch!("c2_light_uq", on(device); in_flight(1); |b| {
                    b.frame_timing(level);
                    let x = b.input::<u32>(n);
                    let y = b.input::<u32>(n);
                    let p = gpu_task!(n, |i| -> u32 { (x[i] + 3u32) * (x[i] ^ 5u32) });
                    let q = gpu_task!(n, |i| -> u32 { (p[i] + 7u32) * (y[i] + 11u32) });
                    (x, y, q)
                })?;
                Ok(ChainArm::new(batch, n, LIGHT_MODULUS, vec![x, y], vec![q]))
            }

            /// E_b, chain of 2 light (registration section 2.1): a superset of the elided kernel. One scatter stage with the targets
            /// `p` and `q`; `q` is stored on every path and `p` only where `a` is the largest word, which no row reaches (`a` is
            /// below about 4.6e4 for words under 211). `p` is bound read-write and never written.
            pub(super) fn eb_light2(
                device: &Arc<$device>,
                n: u32,
                level: FrameTiming,
            ) -> Result<ChainArm<$device>, Error> {
                let (batch, (x, y, p, q)) = gpu_batch!("c2_light_eb", on(device); in_flight(1); |b| {
                    b.frame_timing(level);
                    let x = b.input::<u32>(n);
                    let y = b.input::<u32>(n);
                    let p = b.input::<u32>(n);
                    let q = b.input::<u32>(n);
                    #[allow(clippy::let_unit_value)]
                    let _stage = gpu_task!(n, scatter(&mut p, &mut q), |i| {
                        let a = (x[i] + 3u32) * (x[i] ^ 5u32);
                        let c = (a + 7u32) * (y[i] + 11u32);
                        q[i] = c;
                        if a == 4294967295u32 { p[i] = a; }
                    });
                    (x, y, p, q)
                })?;
                Ok(ChainArm::new(batch, n, LIGHT_MODULUS, vec![x, y], vec![p, q]))
            }

            /// The control's naive hand-fusion K-bad: `q[i]` takes `p[i]` "from a register" of the same thread where the chain
            /// wants `p[(i + 1) % n]`, so it reads the wrong element. It exists to show the exactness check is not vacuous.
            pub(super) fn cx_kbad(
                device: &Arc<$device>,
                level: FrameTiming,
            ) -> Result<ChainArm<$device>, Error> {
                let (batch, (x, y, p, q)) = gpu_batch!("cx_light_kbad", on(device); in_flight(1); |b| {
                    b.frame_timing(level);
                    let x = b.input::<u32>(1000u32);
                    let y = b.input::<u32>(1000u32);
                    let p = b.input::<u32>(1000u32);
                    let q = b.input::<u32>(1000u32);
                    #[allow(clippy::let_unit_value)]
                    let _stage = gpu_task!(1000u32, scatter(&mut p, &mut q), |i| {
                        let a = (x[i] + 3u32) * (x[i] ^ 5u32);
                        p[i] = a;
                        q[i] = (a + 7u32) * (y[i] + 11u32);
                    });
                    (x, y, p, q)
                })?;
                Ok(ChainArm::new(batch, CONTROL_ROWS, LIGHT_MODULUS, vec![x, y], vec![p, q]))
            }
        };
    }

    mod on_gpu {
        use super::*;
        u_forms!(HeadlessDevice);
        gpu_forms!(HeadlessDevice);
    }

    /// The CPU twin's builds exist only in a `--cfg gust_dual` build (D26), the build the series uses.
    #[cfg(gust_dual)]
    mod on_cpu {
        use super::*;
        u_forms!(CpuDevice);
    }

    // ---- the cells ----

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Weight {
        Light,
        Heavy,
    }

    impl Weight {
        fn name(self) -> &'static str {
            match self {
                Self::Light => "light",
                Self::Heavy => "heavy",
            }
        }
    }

    /// One form of a block: the stages as written, K_s, E_p, K_f, E_s, the built chain B or the superset kernel E_b.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Form {
        U,
        Ks,
        Kf,
        Ep,
        Es,
        B,
        Eb,
        /// The built elided chain (m14.pfcm2): `fuse(on);` with `p` not named after the pair.
        E2,
        /// The stages as written with only `q` returned (the M cell).
        Uq,
    }

    impl Form {
        fn name(self) -> &'static str {
            match self {
                Self::U => "U",
                Self::Ks => "K_s",
                Self::Kf => "K_f",
                Self::Ep => "E_p",
                Self::Es => "E_s",
                Self::B => "B",
                Self::Eb => "E_b",
                Self::E2 => "E",
                Self::Uq => "U_q",
            }
        }
    }

    /// The four timed slots of a cell, in the order of the letters.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Letter {
        U,
        K,
        E,
        U2,
    }

    impl Letter {
        const ALL: [Self; 4] = [Self::U, Self::K, Self::E, Self::U2];

        fn index(self) -> usize {
            match self {
                Self::U => 0,
                Self::K => 1,
                Self::E => 2,
                Self::U2 => 3,
            }
        }

        fn name(self) -> &'static str {
            match self {
                Self::U => "U",
                Self::K => "K",
                Self::E => "E",
                Self::U2 => "U2",
            }
        }
    }

    /// The Williams square of the four timed arms (registration section 5, Ruling 4): each arm once in each place and each ordered
    /// neighbour pair once. A seed fixes both the visit order inside the rounds and the creation order.
    const SQUARE: [(u64, [Letter; 4]); 4] = [
        (11, [Letter::U, Letter::K, Letter::E, Letter::U2]),
        (22, [Letter::K, Letter::U2, Letter::U, Letter::E]),
        (33, [Letter::U2, Letter::E, Letter::K, Letter::U]),
        (44, [Letter::E, Letter::U, Letter::U2, Letter::K]),
    ];

    fn square_row(seed: u64) -> Option<[Letter; 4]> {
        SQUARE.iter().find(|(s, _)| *s == seed).map(|(_, row)| *row)
    }

    /// What a cell is: a chain cell of the first series (pfpc0), its forms cell, a built cell (`B2-..`, m14.pfcm1b) or the Q8
    /// cell (`BE-..`).
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Kind {
        Chain,
        Forms,
        Built,
        Q8,
        /// An elided cell (`E2-..`, m14.pfcm2): U, B and the built elided chain E.
        Elided,
        /// The M record cell (`EM-..`): E_p, E and U_q.
        M,
    }

    /// One cell: a chain of 2 or 3 stages of a weight at a row count, or the forms record.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    struct Cell {
        chain: u32,
        weight: Weight,
        n: u32,
        kind: Kind,
    }

    /// The slot of a device: the sacrificial copy S0 or a timed letter.
    #[derive(Clone, Copy)]
    enum Slot {
        S0,
        Arm(Letter),
    }

    impl Cell {
        fn id(&self) -> String {
            match self.kind {
                Kind::Forms => format!("CF-light-n{}", self.n),
                Kind::Chain => format!("C{}-{}-n{}", self.chain, self.weight.name(), self.n),
                Kind::Built => format!("B2-{}-n{}", self.weight.name(), self.n),
                Kind::Q8 => format!("BE-light-n{}", self.n),
                Kind::Elided => format!("E2-{}-n{}", self.weight.name(), self.n),
                Kind::M => format!("EM-light-n{}", self.n),
            }
        }

        /// The `form` field of the cell's record (the judge reads `chain` for a main cell and `forms` for the Q8 cell).
        fn form_field(&self) -> &'static str {
            match self.kind {
                Kind::Chain | Kind::Built | Kind::Elided => "chain",
                Kind::Forms | Kind::Q8 | Kind::M => "forms",
            }
        }

        /// The form a slot holds: in a chain cell U and U2 (and S0) are the stages as written, K is K_s and E is E_p; in the
        /// forms cell the letters map U -> K_s, K -> K_f, U2 -> E_p, E -> E_s and S0 is a copy of K_s. In a built cell U, U2 and
        /// S0 are the stages as written, K is B and E is K_s (H); in the Q8 cell U and U2 (and S0) are E_p, K is E_b and E is E_s.
        fn form_of(&self, slot: Slot) -> Form {
            match (self.kind, slot) {
                (Kind::Chain, Slot::S0 | Slot::Arm(Letter::U | Letter::U2)) => Form::U,
                (Kind::Chain, Slot::Arm(Letter::K)) => Form::Ks,
                (Kind::Chain, Slot::Arm(Letter::E)) => Form::Ep,
                (Kind::Forms, Slot::S0 | Slot::Arm(Letter::U)) => Form::Ks,
                (Kind::Forms, Slot::Arm(Letter::K)) => Form::Kf,
                (Kind::Forms, Slot::Arm(Letter::U2)) => Form::Ep,
                (Kind::Forms, Slot::Arm(Letter::E)) => Form::Es,
                (Kind::Built, Slot::S0 | Slot::Arm(Letter::U | Letter::U2)) => Form::U,
                (Kind::Built, Slot::Arm(Letter::K)) => Form::B,
                (Kind::Built, Slot::Arm(Letter::E)) => Form::Ks,
                (Kind::Q8, Slot::S0 | Slot::Arm(Letter::U | Letter::U2)) => Form::Ep,
                (Kind::Q8, Slot::Arm(Letter::K)) => Form::Eb,
                (Kind::Q8, Slot::Arm(Letter::E)) => Form::Es,
                // An elided cell: U, U2 and S0 are the stages as written, K is B and E is the built elided chain.
                (Kind::Elided, Slot::S0 | Slot::Arm(Letter::U | Letter::U2)) => Form::U,
                (Kind::Elided, Slot::Arm(Letter::K)) => Form::B,
                (Kind::Elided, Slot::Arm(Letter::E)) => Form::E2,
                // The M cell (the forms trick of Q8): U, U2 and S0 are E_p, K is the built elided chain, E is U_q.
                (Kind::M, Slot::S0 | Slot::Arm(Letter::U | Letter::U2)) => Form::Ep,
                (Kind::M, Slot::Arm(Letter::K)) => Form::E2,
                (Kind::M, Slot::Arm(Letter::E)) => Form::Uq,
            }
        }

        /// The cells set the cell belongs to: `b` for the built chain series, `c` for the first series, `e` for the elided one.
        fn set(&self) -> &'static str {
            match self.kind {
                Kind::Built | Kind::Q8 => "b",
                Kind::Chain | Kind::Forms => "c",
                Kind::Elided | Kind::M => "e",
            }
        }

        /// The dispatches of a frame the form must show (U and U_q: the chain's stages, every other form one).
        fn expected_dispatches(&self, form: Form) -> usize {
            if matches!(form, Form::U | Form::Uq) {
                self.chain as usize
            } else {
                1
            }
        }

        /// The batch of a form of this cell on the GPU.
        fn gpu_arm(
            &self,
            form: Form,
            device: &Arc<HeadlessDevice>,
            level: FrameTiming,
        ) -> BenchResult<Box<dyn Arm>> {
            let n = self.n;
            Ok(match (form, self.chain, self.weight) {
                (Form::U, 2, Weight::Light) => {
                    Box::new(on_gpu::u_light2(device, n, level).map_err(text)?)
                }
                (Form::U, 2, Weight::Heavy) => {
                    Box::new(on_gpu::u_heavy2(device, n, level).map_err(text)?)
                }
                (Form::U, 3, Weight::Light) => {
                    Box::new(on_gpu::u_light3(device, n, level).map_err(text)?)
                }
                (Form::Ks, 2, Weight::Light) => {
                    Box::new(on_gpu::ks_light2(device, n, level).map_err(text)?)
                }
                (Form::Ks, 2, Weight::Heavy) => {
                    Box::new(on_gpu::ks_heavy2(device, n, level).map_err(text)?)
                }
                (Form::Ks, 3, Weight::Light) => {
                    Box::new(on_gpu::ks_light3(device, n, level).map_err(text)?)
                }
                (Form::Ep, 2, Weight::Light) => {
                    Box::new(on_gpu::ep_light2(device, n, level).map_err(text)?)
                }
                (Form::Ep, 2, Weight::Heavy) => {
                    Box::new(on_gpu::ep_heavy2(device, n, level).map_err(text)?)
                }
                (Form::Ep, 3, Weight::Light) => {
                    Box::new(on_gpu::ep_light3(device, n, level).map_err(text)?)
                }
                (Form::Kf, 2, Weight::Light) => {
                    Box::new(on_gpu::kf_light2(device, n, level).map_err(text)?)
                }
                (Form::Es, 2, Weight::Light) => {
                    Box::new(on_gpu::es_light2(device, n, level).map_err(text)?)
                }
                (Form::B, 2, Weight::Light) => {
                    Box::new(on_gpu::b_light2(device, n, level).map_err(text)?)
                }
                (Form::B, 2, Weight::Heavy) => {
                    Box::new(on_gpu::b_heavy2(device, n, level).map_err(text)?)
                }
                (Form::Eb, 2, Weight::Light) => {
                    Box::new(on_gpu::eb_light2(device, n, level).map_err(text)?)
                }
                (Form::E2, 2, Weight::Light) => {
                    Box::new(on_gpu::e_light2(device, n, level).map_err(text)?)
                }
                (Form::E2, 2, Weight::Heavy) => {
                    Box::new(on_gpu::e_heavy2(device, n, level).map_err(text)?)
                }
                (Form::Uq, 2, Weight::Light) => {
                    Box::new(on_gpu::uq_light2(device, n, level).map_err(text)?)
                }
                _ => {
                    return Err(format!(
                        "no form {} for a chain of {} {}",
                        form.name(),
                        self.chain,
                        self.weight.name()
                    )
                    .into());
                }
            })
        }
    }

    fn chain_cell(chain: u32, weight: Weight, rows_log2: u32) -> Cell {
        Cell {
            chain,
            weight,
            n: 1 << rows_log2,
            kind: Kind::Chain,
        }
    }

    fn forms_cell() -> Cell {
        Cell {
            chain: 2,
            weight: Weight::Light,
            n: 1 << 24,
            kind: Kind::Forms,
        }
    }

    /// A built cell: the chain of 2 of a weight at a row count, arms U, B, K_s (H) and U2.
    fn built_cell(weight: Weight, rows_log2: u32) -> Cell {
        Cell {
            chain: 2,
            weight,
            n: 1 << rows_log2,
            kind: Kind::Built,
        }
    }

    /// The Q8 cell: E_p, E_b, E_s and a second E_p on the light chain of 2 at 2^24 rows.
    fn q8_cell() -> Cell {
        Cell {
            chain: 2,
            weight: Weight::Light,
            n: 1 << 24,
            kind: Kind::Q8,
        }
    }

    /// An elided cell: the chain of 2 of a weight at a row count, arms U, B, the built elided chain E and U2.
    fn elided_cell(weight: Weight, rows_log2: u32) -> Cell {
        Cell {
            chain: 2,
            weight,
            n: 1 << rows_log2,
            kind: Kind::Elided,
        }
    }

    /// The M record cell: E_p, the built elided chain, U_q and a second E_p on the light chain of 2 at 2^24 rows.
    fn m_cell() -> Cell {
        Cell {
            chain: 2,
            weight: Weight::Light,
            n: 1 << 24,
            kind: Kind::M,
        }
    }

    /// The cells of a group, in the order a call runs them (registration section 7): S the four small cells, L the seven large
    /// ones, and the split tier's L1 and L2 (L2 first in the series' time order, the script does that) of the first series;
    /// S1b and L1b of the built chain series (L1b in the order of registration section 7 item 4, the Q8 cell last).
    fn group_cells(group: &str) -> BenchResult<Vec<Cell>> {
        let (light, heavy) = (Weight::Light, Weight::Heavy);
        Ok(match group {
            "S1b" => vec![built_cell(light, 10), built_cell(heavy, 10)],
            "L1b" => vec![
                built_cell(light, 22),
                built_cell(light, 24),
                built_cell(heavy, 24),
                q8_cell(),
            ],
            // The elided series (m14.pfcm2): the small cells, then the large ones, the light 2^24 before the heavy anchor and the
            // M record cell last. There is no f32 cell: the macro keeps the store of an f32 chain.
            "S2e" => vec![elided_cell(light, 10), elided_cell(heavy, 10)],
            "L2e" => vec![
                elided_cell(light, 22),
                elided_cell(light, 24),
                elided_cell(heavy, 24),
                m_cell(),
            ],
            "S" => vec![
                chain_cell(2, light, 10),
                chain_cell(2, light, 16),
                chain_cell(2, heavy, 10),
                chain_cell(3, light, 10),
            ],
            "L" => vec![
                chain_cell(2, light, 20),
                chain_cell(2, light, 22),
                chain_cell(2, light, 24),
                chain_cell(2, heavy, 24),
                chain_cell(3, light, 20),
                chain_cell(3, light, 24),
                forms_cell(),
            ],
            "L1" => vec![
                chain_cell(2, light, 20),
                chain_cell(3, light, 20),
                chain_cell(2, light, 22),
            ],
            "L2" => vec![
                chain_cell(2, light, 24),
                chain_cell(2, heavy, 24),
                chain_cell(3, light, 24),
                forms_cell(),
            ],
            other => {
                return Err(format!(
                    "--group is S, L, L1, L2, S1b, L1b, S2e or L2e, not `{other}`"
                )
                .into());
            }
        })
    }

    /// Every timed cell of the built chain series (S1b then L1b) and of the elided series (S2e then L2e), the set `--cells`
    /// picks from.
    fn all_cells() -> Vec<Cell> {
        let mut all = group_cells("S1b").unwrap_or_default();
        all.extend(group_cells("L1b").unwrap_or_default());
        all.extend(group_cells("S2e").unwrap_or_default());
        all.extend(group_cells("L2e").unwrap_or_default());
        all
    }

    // ---- the twin ----

    /// The CPU twin's batch of the stages as written (the members), one read frame: the columns in the order of arm U's outputs.
    #[cfg(gust_dual)]
    fn twin_outputs(chain: u32, weight: Weight, n: u32) -> BenchResult<Vec<Vec<u32>>> {
        let device = Arc::new(CpuDevice::new());
        let level = FrameTiming::Off;
        let mut arm: Box<dyn Arm> = match (chain, weight) {
            (2, Weight::Light) => Box::new(on_cpu::u_light2(&device, n, level).map_err(text)?),
            (2, Weight::Heavy) => Box::new(on_cpu::u_heavy2(&device, n, level).map_err(text)?),
            (3, Weight::Light) => Box::new(on_cpu::u_light3(&device, n, level).map_err(text)?),
            _ => {
                return Err(format!("no CPU twin for a chain of {chain} {}", weight.name()).into());
            }
        };
        Ok(arm.frame(Read::All)?.outputs)
    }

    #[cfg(not(gust_dual))]
    fn twin_outputs(_chain: u32, _weight: Weight, _n: u32) -> BenchResult<Vec<Vec<u32>>> {
        Err("the CPU twin is built only with RUSTFLAGS=--cfg=gust_dual".into())
    }

    /// The twins one call has computed, by (chain, weight, rows): the call computes each once, and a cell that needs the same
    /// one (the forms cell, a rerun) reads it again.
    #[derive(Default)]
    struct Twins {
        by_cell: HashMap<(u32, bool, u32), Vec<Vec<u32>>>,
    }

    impl Twins {
        /// The twin of a cell and whether this call computed it just now.
        fn get(&mut self, cell: Cell) -> BenchResult<(&Vec<Vec<u32>>, bool)> {
            let key = (cell.chain, cell.weight == Weight::Heavy, cell.n);
            let fresh = !self.by_cell.contains_key(&key);
            if fresh {
                let outputs = twin_outputs(cell.chain, cell.weight, cell.n)?;
                self.by_cell.insert(key, outputs);
            }
            let outputs = self
                .by_cell
                .get(&key)
                .ok_or("the twin cache lost an entry")?;
            Ok((outputs, fresh))
        }
    }

    // ---- the scrub, the devices, the statistics (copies of fusion.rs) ----

    /// A read-modify-write of 256 MB in a submission of its own, so that the next frame starts from cold caches (copy of
    /// fusion.rs:1341, unchanged).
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

    /// Copy of fusion.rs:1376, unchanged.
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

    /// Copy of fusion.rs:1387, unchanged.
    fn nanos(duration: Duration) -> f64 {
        duration.as_secs_f64() * 1e9
    }

    struct Options {
        out: String,
        adapter: Option<String>,
        group: Option<String>,
        cells: Option<Vec<String>>,
        seed: u64,
        rounds: usize,
        frames: usize,
        warmup: usize,
        discard_times: bool,
        exact_only: bool,
        rows: u32,
        cpu_only: bool,
    }

    fn parse(args: &[String]) -> BenchResult<Options> {
        let mut options = Options {
            out: String::new(),
            adapter: None,
            group: None,
            cells: None,
            seed: 0,
            rounds: ROUNDS,
            frames: FRAMES,
            warmup: WARMUP,
            discard_times: false,
            exact_only: false,
            rows: 4096,
            cpu_only: false,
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
                "--group" => options.group = Some(value()?.clone()),
                "--cells" => {
                    options.cells = Some(value()?.split(',').map(str::to_owned).collect());
                }
                "--seed" => options.seed = value()?.parse().map_err(text)?,
                "--rounds" => options.rounds = value()?.parse().map_err(text)?,
                "--frames" => options.frames = value()?.parse().map_err(text)?,
                "--warmup" => options.warmup = value()?.parse().map_err(text)?,
                "--rows" => options.rows = value()?.parse().map_err(text)?,
                "--discard-times" => options.discard_times = true,
                "--exact-only" => options.exact_only = true,
                "--cpu-only" => options.cpu_only = true,
                other => return Err(format!("unknown option `{other}`\n{USAGE}").into()),
            }
        }
        if options.rounds == 0 || options.frames == 0 {
            return Err("--rounds and --frames are at least 1".into());
        }
        if options.discard_times && options.exact_only {
            return Err(
                "--discard-times and --exact-only are two untimed modes: choose one".into(),
            );
        }
        Ok(options)
    }

    /// Copy of fusion.rs:1488, with this file's options.
    fn device_for(options: &Options) -> BenchResult<(Arc<HeadlessDevice>, Value)> {
        // The adapter's own limits and optional features: the rows need its timestamp queries.
        let device =
            match options.adapter.as_deref() {
                Some(name) => HeadlessDevice::with_options(adapter::select(name)?.options(true))
                    .map_err(text)?,
                None => HeadlessDevice::with_options(gust_wgpu::DeviceOptions::default())
                    .map_err(text)?,
            };
        let record = adapter::info_record(device.adapter_info());
        Ok((Arc::new(device), record))
    }

    /// What a visit of one arm measured: the GPU time and the host time, in nanoseconds.
    #[derive(Clone, Copy)]
    struct Visit {
        gpu: Option<f64>,
        host: f64,
    }

    /// One visit of an arm, as the cell's protocol says (copy of fusion.rs:1501; every frame tickets the final column only,
    /// registration section 3, where the original tickets nothing in a scrubbed visit).
    fn visit(
        arm: &mut dyn Arm,
        scrub: &mut Scrub,
        large: bool,
        options: &Options,
    ) -> BenchResult<Visit> {
        if large {
            scrub.run()?;
            let frame = arm.frame(Read::Final)?;
            return Ok(Visit {
                gpu: frame.span.map(nanos),
                host: nanos(frame.host),
            });
        }
        for _ in 0..options.warmup {
            arm.frame(Read::Final)?;
        }
        let (mut gpu, mut host) = (Vec::new(), Vec::new());
        for _ in 0..options.frames {
            let frame = arm.frame(Read::Final)?;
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

    /// Close a cell's devices: every holder of them is gone (the arms and the scrub are dropped first), and each device is
    /// taken out of its `Arc` and dropped here, so that the drop has happened when this returns (copy of fusion.rs:1580).
    fn release(devices: Vec<Arc<HeadlessDevice>>) -> BenchResult<()> {
        for device in devices {
            let device = Arc::try_unwrap(device)
                .map_err(|_| "a device of the cell is still held after the cell")?;
            drop(device);
        }
        Ok(())
    }

    // ---- seed validity (registration section 5; the judge recomputes all of it) ----

    /// The per-round ratio `a / b` of two columns of the GPU rounds.
    fn ratios(rounds: &[[f64; 4]], a: usize, b: usize) -> Vec<f64> {
        rounds.iter().map(|round| round[a] / round[b]).collect()
    }

    /// The median of the per-round ratio `a / b` over the rounds picked by `keep`.
    fn ratio_median(
        rounds: &[[f64; 4]],
        a: usize,
        b: usize,
        keep: impl Fn(usize) -> bool,
    ) -> Option<f64> {
        let values: Vec<f64> = rounds
            .iter()
            .enumerate()
            .filter(|(k, _)| keep(*k))
            .map(|(_, round)| round[a] / round[b])
            .collect();
        (!values.is_empty()).then(|| median(&values))
    }

    struct Validity {
        valid: bool,
        reasons: Vec<String>,
        label: String,
        n_high: usize,
        tick_limited: bool,
    }

    /// One cell-seed's validity from the GPU rounds (columns U, K, E, U2): the A/A band (or one tick where the tick is above 3 % of
    /// U), then the level rule (base the third smallest U round, high above 1.5 times the base; 0 to 2 high is one level, 3 to
    /// 27 mixed: a group under 5 rounds is not valid, and each of R_K, R_E, R_A and R_EK must agree between the high rounds and
    /// the others within 0.03). The forms cell has no A/A band and tests K_f/K_s and E_s/E_p. A built cell tests R_BU = K/U,
    /// R_HU = E/U, R_A and R_BH = K/E (B over H, the reciprocal of the stored R_EK); the Q8 cell tests R_QB = K/U, R_QS = E/U and
    /// R_QA = U2/U (registration section 4).
    fn seed_validity(rounds: &[[f64; 4]], tick_ns: f64, kind: Kind) -> Validity {
        let forms = kind == Kind::Forms;
        let u: Vec<f64> = rounds.iter().map(|round| round[0]).collect();
        let u_median = median(&u);
        let aa = median(&ratios(rounds, 3, 0));
        let u2u = median(
            &rounds
                .iter()
                .map(|round| round[3] - round[0])
                .collect::<Vec<_>>(),
        );
        let tick_limited = tick_ns > AA_BAND * u_median;
        let mut sorted = u.clone();
        sorted.sort_by(f64::total_cmp);
        let base = sorted.get(2).copied().unwrap_or(f64::INFINITY);
        let high: Vec<bool> = u.iter().map(|&value| value > HIGH_FACTOR * base).collect();
        let n_high = high.iter().filter(|&&flag| flag).count();
        let mut reasons = Vec::new();
        if !forms
            && !((AA_LO..=AA_HI).contains(&aa)
                || (tick_limited && u2u.abs() <= tick_ns * (1.0 + 1e-9)))
        {
            reasons.push(format!("A/A U2/U {aa:.3} outside 0.97 to 1.03"));
        }
        let mut label = String::new();
        if (3..=27).contains(&n_high) {
            label = format!("mixed, {n_high} high of {}", rounds.len());
            let tested: &[(&str, usize, usize)] = match kind {
                Kind::Forms => &[("K_f/K_s", 1, 0), ("E_s/E_p", 2, 3)],
                Kind::Chain => &[("R_K", 1, 0), ("R_E", 2, 0), ("R_A", 3, 0), ("R_EK", 2, 1)],
                Kind::Built => &[
                    ("R_BU", 1, 0),
                    ("R_HU", 2, 0),
                    ("R_A", 3, 0),
                    ("R_BH", 1, 2),
                ],
                Kind::Q8 => &[("R_QB", 1, 0), ("R_QS", 2, 0), ("R_QA", 3, 0)],
                // R_BU = K/U, R_EU = E/U, R_A and R_EB = E/K (E over B).
                Kind::Elided => &[
                    ("R_BU", 1, 0),
                    ("R_EU", 2, 0),
                    ("R_A", 3, 0),
                    ("R_EB", 2, 1),
                ],
                // R_EEp = K/U (E over E_p), R_UqEp = E/U (U_q over E_p) and R_A.
                Kind::M => &[("R_EEp", 1, 0), ("R_UqEp", 2, 0), ("R_A", 3, 0)],
            };
            if n_high < MIN_GROUP || rounds.len() - n_high < MIN_GROUP {
                reasons.push("a group under 5 rounds".to_owned());
            } else {
                for &(name, a, b) in tested {
                    let on_high = ratio_median(rounds, a, b, |k| high[k]);
                    let on_other = ratio_median(rounds, a, b, |k| !high[k]);
                    if let (Some(on_high), Some(on_other)) = (on_high, on_other)
                        && (on_high - on_other).abs() > SPLIT + 1e-12
                    {
                        reasons.push(format!(
                            "{name}: high rounds {on_high:.3}, other rounds {on_other:.3} differ by more than 0.03"
                        ));
                    }
                }
            }
        }
        Validity {
            valid: reasons.is_empty(),
            reasons,
            label,
            n_high,
            tick_limited,
        }
    }

    /// The four ratios of a quantity as the files store them: R_K = K/U, R_E = E/U, R_A = U2/U, R_EK = E/K (medians of the
    /// per-round ratios), the forms cell reading them as K_f/K_s, E_s/K_s, E_p/K_s and E_s/K_f.
    fn ratio_record(rounds: &[[f64; 4]]) -> Value {
        json!({
            "R_K": median(&ratios(rounds, 1, 0)),
            "R_E": median(&ratios(rounds, 2, 0)),
            "R_A": median(&ratios(rounds, 3, 0)),
            "R_EK": median(&ratios(rounds, 2, 1)),
        })
    }

    fn rounds_json(rounds: &[[f64; 4]]) -> Value {
        json!({
            "rounds": rounds.iter().map(|round| json!({"U": round[0], "K": round[1], "E": round[2], "U2": round[3]})).collect::<Vec<_>>(),
        })
    }

    // ---- one cell of one seed ----

    /// The devices and arms of one cell of one seed: S0 and the four timed arms in the square row's creation order, then the
    /// scrub's device last. `devices` and `arms` are in the order of the letters; S0 and the scrub's device follow.
    struct Rig<'a> {
        cell: Cell,
        row: [Letter; 4],
        options: &'a Options,
        arms: Vec<Box<dyn Arm>>,
        s0: Box<dyn Arm>,
        scrub: Scrub,
        /// U, K, E, U2, S0, the scrub's device.
        devices: Vec<Arc<HeadlessDevice>>,
        build_ms: [f64; 5],
    }

    fn creation_names(row: [Letter; 4]) -> Vec<&'static str> {
        let mut names = vec!["S0"];
        names.extend(row.iter().map(|letter| letter.name()));
        names.push("S");
        names
    }

    /// The whole columns of the four timed arms, one read frame each, in the order of the letters (copy of fusion.rs:1569,
    /// changed: four arms, and `Read::All` for the `bool`).
    fn read_all(arms: &mut [Box<dyn Arm>]) -> BenchResult<Vec<Vec<Vec<u32>>>> {
        arms.iter_mut()
            .map(|arm| Ok(arm.frame(Read::All)?.outputs))
            .collect()
    }

    /// The passes of one frame of each timed arm, each built again at level `Passes` on the arm's own device (a record only; no
    /// `Passes` arm is timed). Copy of fusion.rs:1670, changed: the letters of the four arms instead of the slots.
    fn passes_of_all(
        cell: Cell,
        devices: &[Arc<HeadlessDevice>],
    ) -> BenchResult<Vec<Option<Vec<String>>>> {
        Letter::ALL
            .iter()
            .map(|&letter| -> BenchResult<Option<Vec<String>>> {
                cell.gpu_arm(
                    cell.form_of(Slot::Arm(letter)),
                    &devices[letter.index()],
                    FrameTiming::Passes,
                )?
                .passes()
            })
            .collect()
    }

    fn counts_ok(cell: Cell, passes: &[Option<Vec<String>>]) -> bool {
        Letter::ALL.iter().all(|&letter| {
            passes[letter.index()].as_ref().map(Vec::len)
                == Some(cell.expected_dispatches(cell.form_of(Slot::Arm(letter))))
        })
    }

    fn names_json(passes: &[Option<Vec<String>>]) -> Value {
        json!({
            "U": passes[0], "K": passes[1], "E": passes[2], "U2": passes[3],
        })
    }

    fn counts_json(passes: &[Option<Vec<String>>]) -> Value {
        let count = |k: usize| passes[k].as_ref().map(Vec::len);
        json!({ "U": count(0), "K": count(1), "E": count(2), "U2": count(3) })
    }

    /// The exactness readings of a cell (registration section 4) from the first read of the four arms and the twin's columns:
    /// a chain cell compares U with the twin, U2, K and E with U (E's one column with U's last); the forms cell compares K_s and
    /// K_f with the twin, E_s with E_p, and E_p's column with the twin's last.
    fn exactness(cell: Cell, first: &[Vec<Vec<u32>>], twin: &[Vec<u32>]) -> Value {
        let last_of = |columns: &Vec<Vec<u32>>| columns.last().cloned();
        match cell.kind {
            Kind::Forms => json!({
                "ks_vs_cpu": first[0].as_slice() == twin,
                "kf_vs_cpu": first[1].as_slice() == twin,
                "es_vs_ep": first[3] == first[2] && !first[2].is_empty(),
                "ep_vs_cpu": last_of(&first[3]) == twin.last().cloned() && first[3].len() == 1,
            }),
            Kind::Chain => json!({
                "u_vs_cpu": first[0].as_slice() == twin,
                "u2_vs_u": first[3] == first[0],
                "k_vs_u": first[1] == first[0],
                "e_vs_u": last_of(&first[2]) == last_of(&first[0]) && first[2].len() == 1,
            }),
            // A built cell (registration section 6, K1): the whole buffers of B, H (K_s) and U2 equal U's, and U's equal the
            // CPU twin's batch (the members as written).
            Kind::Built => json!({
                "u_vs_cpu": first[0].as_slice() == twin,
                "u2_vs_u": first[3] == first[0],
                "k_vs_u": first[1] == first[0],
                "h_vs_u": first[2] == first[0],
            }),
            // The Q8 cell: `q` of every arm equals the twin's last column, and `p` of E_b is the buffer's initial content (zeros:
            // no row stored). The later readings of `p` (after the unmeasured rounds, after the last round) are `measure`'s.
            Kind::Q8 => json!({
                "ep_q_vs_cpu": first[0].len() == 1 && last_of(&first[0]) == twin.last().cloned(),
                "eb_q_vs_cpu": first[1].len() == 2 && last_of(&first[1]) == twin.last().cloned(),
                "es_q_vs_cpu": first[2].len() == 1 && last_of(&first[2]) == twin.last().cloned(),
                "ep2_vs_ep": first[3] == first[0],
                "eb_p_initial": eb_p_unwritten(&first[1]),
            }),
            // An elided cell (m14.pfcm2, K2): the whole buffers of U equal the CPU twin's batch, those of U2 and B (`p` and `q`)
            // equal U's, and the one column of E (`q`; `p` is not returned, so nothing of `p` is compared for E) is U's last.
            Kind::Elided => json!({
                "u_vs_cpu": first[0].as_slice() == twin,
                "u2_vs_u": first[3] == first[0],
                "b_vs_u": first[1] == first[0],
                "e_q_vs_u_q": first[2].len() == 1 && last_of(&first[2]) == last_of(&first[0]),
            }),
            // The M cell: `q` of every arm equals the twin's last column, and the second E_p equals the first.
            Kind::M => json!({
                "ep_q_vs_cpu": first[0].len() == 1 && last_of(&first[0]) == twin.last().cloned(),
                "e_q_vs_cpu": first[1].len() == 1 && last_of(&first[1]) == twin.last().cloned(),
                "uq_q_vs_cpu": first[2].len() == 1 && last_of(&first[2]) == twin.last().cloned(),
                "ep2_vs_ep": first[3] == first[0],
            }),
        }
    }

    /// E_b's `p` (its first returned column) was never written: every word is still the buffer's initial content, zero.
    fn eb_p_unwritten(columns: &[Vec<u32>]) -> bool {
        columns.len() == 2 && !columns[0].is_empty() && columns[0].iter().all(|&word| word == 0)
    }

    /// The built arm (slot K of a built cell, slots K and E of an elided cell, slot K of the M cell) ran one dispatch, of the
    /// pass name the form probe recorded (K2).
    fn built_fused(cell: Cell, passes: &[Option<Vec<String>>]) -> bool {
        let one = |letter: Letter, name: &str| {
            passes[letter.index()].as_deref() == Some(&[name.to_owned()][..])
        };
        match cell.kind {
            Kind::Built => one(Letter::K, B_PASS_NAME),
            Kind::Elided => one(Letter::K, B_PASS_NAME) && one(Letter::E, E_PASS_NAME),
            Kind::M => one(Letter::K, E_PASS_NAME),
            Kind::Chain | Kind::Forms | Kind::Q8 => true,
        }
    }

    fn all_true(correct: &Value) -> bool {
        correct
            .as_object()
            .is_some_and(|map| map.values().all(|value| value == &Value::Bool(true)))
    }

    /// One cell of one seed, all of it (registration sections 3 to 5): build the arms in the square row's creation order, check the
    /// whole columns and the dispatch counts before any time, visit, check again after the last round, and record.
    fn measure(rig: &mut Rig, twins: &mut Twins, tick_ns: f64) -> BenchResult<Value> {
        let cell = rig.cell;
        let options = rig.options;
        let id = cell.id();
        let timed = !options.discard_times && !options.exact_only;
        let mode = if options.exact_only {
            "exact"
        } else if options.discard_times {
            "smoke"
        } else {
            "timed"
        };
        let large = cell.n >= LARGE;
        let (twin, fresh) = twins.get(cell)?;
        let twin = twin.clone();
        let mut first = read_all(&mut rig.arms)?;
        let correct_before = exactness(cell, &first, &twin);
        let passes_before = passes_of_all(cell, &rig.devices)?;
        let instances: Vec<Value> = {
            let positions = creation_names(rig.row);
            let mut list = vec![json!({
                "arm": "S0", "form": cell.form_of(Slot::S0).name(),
                "position": 0,
            })];
            for letter in Letter::ALL {
                let position = positions
                    .iter()
                    .position(|name| *name == letter.name())
                    .unwrap_or(0);
                list.push(json!({
                    "arm": letter.name(), "form": cell.form_of(Slot::Arm(letter)).name(),
                    "position": position,
                }));
            }
            list
        };
        let mut document = json!({
            "id": id, "form": cell.form_field(),
            "chain": cell.chain, "weight": cell.weight.name(), "n": cell.n, "mode": mode,
            "protocol": if large { "scrub, one frame per visit" } else { "steady state, median frame of a visit" },
            "order": rig.row.iter().map(|letter| letter.name()).collect::<Vec<_>>(),
            "creation_order": creation_names(rig.row),
            "instances": instances,
            "correct": correct_before,
            "twin": if fresh { "computed" } else { "reused in this call" },
            "dispatches_per_frame": counts_json(&passes_before),
            "passes": names_json(&passes_before),
        });
        if matches!(
            cell.kind,
            Kind::Forms | Kind::Built | Kind::Q8 | Kind::Elided | Kind::M
        ) {
            let mut letters = serde_json::Map::new();
            for letter in Letter::ALL {
                letters.insert(
                    letter.name().to_owned(),
                    json!(cell.form_of(Slot::Arm(letter)).name()),
                );
            }
            document["letters"] = Value::Object(letters);
        }
        if !all_true(&document["correct"]) {
            document["void"] = json!(match cell.kind {
                Kind::Q8 => {
                    "the whole buffers differ: q of E_p, E_b, E_s or the second E_p from the CPU twin's last column, or p of E_b is not its initial content"
                }
                Kind::Built => {
                    "the whole buffers differ: U from the CPU twin's, or B, K_s (H) or U2 from U's"
                }
                Kind::Elided => {
                    "the whole buffers differ: U from the CPU twin's, or B or U2 from U's, or q of E from U's q"
                }
                Kind::M => {
                    "the whole buffers differ: q of E_p, E, U_q or the second E_p from the CPU twin's last column"
                }
                _ => {
                    "the whole buffers differ: U from the CPU twin's, or K, E or U2 from U's (the forms cell: K_s or K_f from the twin's, or E_s from E_p)"
                }
            });
            return Ok(document);
        }
        if !built_fused(cell, &passes_before) {
            document["void"] = json!(format!(
                "the built arm did not fuse: B is not one dispatch of the pass `{B_PASS_NAME}` and E of `{E_PASS_NAME}` (registration section 6, K2)"
            ));
            return Ok(document);
        }
        if !counts_ok(cell, &passes_before) {
            document["void"] = json!(
                "the dispatches of a frame are not as registered (U: the chain's stages, every other arm one)"
            );
            return Ok(document);
        }
        if options.exact_only {
            document["exact_only"] = json!(true);
            return Ok(document);
        }
        // S0 first in every round of the unmeasured rounds, then the four arms in the seed's square row.
        for _ in 0..WARM_ROUNDS {
            visit(rig.s0.as_mut(), &mut rig.scrub, large, options)?;
            for letter in rig.row {
                visit(
                    rig.arms[letter.index()].as_mut(),
                    &mut rig.scrub,
                    large,
                    options,
                )?;
            }
        }
        // The Q8 cell (registration section 6, K1): `p` of E_b is still its initial content after the unmeasured rounds.
        if cell.kind == Kind::Q8 {
            let again = rig.arms[Letter::K.index()].frame(Read::All)?.outputs;
            let kept = eb_p_unwritten(&again) && again == first[Letter::K.index()];
            document["correct"]["eb_p_after_unmeasured_rounds"] = json!(kept);
            if !kept {
                document["void"] = json!(
                    "p of E_b is not its initial content after the unmeasured rounds: a row stored"
                );
                return Ok(document);
            }
        }
        let mut gpu_rounds: Vec<[f64; 4]> = Vec::new();
        let mut host_rounds: Vec<[f64; 4]> = Vec::new();
        for _ in 0..options.rounds {
            let (mut gpu, mut host) = ([0.0f64; 4], [0.0f64; 4]);
            for letter in rig.row {
                let seen = visit(
                    rig.arms[letter.index()].as_mut(),
                    &mut rig.scrub,
                    large,
                    options,
                )?;
                host[letter.index()] = seen.host;
                match seen.gpu {
                    Some(value) => gpu[letter.index()] = value,
                    None if timed => {
                        return Err(
                            "this adapter has no timestamp queries: the rows need the frame timing"
                                .into(),
                        );
                    }
                    None => {}
                }
            }
            gpu_rounds.push(gpu);
            host_rounds.push(host);
        }
        // Once more after the last visit: the whole buffers and the dispatch counts are still the ones before the timing.
        let second = read_all(&mut rig.arms)?;
        let still_correct = second == first;
        first.clear();
        let passes_after = passes_of_all(cell, &rig.devices)?;
        let dispatch_stable = counts_ok(cell, &passes_after) && passes_after == passes_before;
        document["correct"]["after_last_round"] = json!(still_correct);
        let eb_kept = cell.kind != Kind::Q8 || eb_p_unwritten(&second[Letter::K.index()]);
        if cell.kind == Kind::Q8 {
            document["correct"]["eb_p_after_last_round"] = json!(eb_kept);
        }
        document["dispatches_after_last_visit"] = counts_json(&passes_after);
        document["passes_after_last_visit"] = names_json(&passes_after);
        if options.discard_times {
            document["times_discarded"] = json!(true);
        } else {
            let validity = seed_validity(&gpu_rounds, tick_ns, cell.kind);
            document["gpu"] = rounds_json(&gpu_rounds);
            document["host"] = rounds_json(&host_rounds);
            document["R"] = ratio_record(&gpu_rounds);
            document["host_R"] = ratio_record(&host_rounds);
            document["tick_ns"] = json!(tick_ns);
            document["validity"] = json!({
                "valid": validity.valid, "reasons": validity.reasons, "label": validity.label,
                "n_high": validity.n_high, "tick_limited": validity.tick_limited,
            });
            document["build_ms"] = json!({
                "U": rig.build_ms[0], "K": rig.build_ms[1], "E": rig.build_ms[2], "U2": rig.build_ms[3], "S0": rig.build_ms[4],
            });
        }
        if !still_correct {
            document["void"] = json!(
                "the whole buffers changed between the check before the timing and the one after the last round"
            );
        } else if !eb_kept {
            document["void"] =
                json!("p of E_b is not its initial content after the last round: a row stored");
        } else if !built_fused(cell, &passes_after) {
            document["void"] = json!(format!(
                "the built arm did not fuse: B is not one dispatch of the pass `{B_PASS_NAME}` and E of `{E_PASS_NAME}` after the last visit (registration section 6, K2)"
            ));
        } else if !dispatch_stable {
            document["void"] =
                json!("the dispatch counts changed or are wrong after the last visit");
        }
        Ok(document)
    }

    /// One cell of one seed: the devices are opened in the square row's creation order (S0 first, the scrub's last), the cell
    /// is measured, and every device is released.
    fn run_cell_once(
        cell: Cell,
        row: [Letter; 4],
        options: &Options,
        twins: &mut Twins,
        tick_ns: f64,
    ) -> BenchResult<Value> {
        eprintln!("cell {} order {:?}", cell.id(), creation_names(row));
        let mut devices: Vec<Option<Arc<HeadlessDevice>>> = vec![None; 6];
        let mut arms: Vec<Option<Box<dyn Arm>>> = (0..4).map(|_| None).collect();
        let mut s0: Option<Box<dyn Arm>> = None;
        let mut build_ms = [0.0f64; 5];
        let mut sequence: Vec<Option<Letter>> = vec![None];
        sequence.extend(row.iter().map(|&letter| Some(letter)));
        for slot in sequence {
            let (device, _) = device_for(options)?;
            let started = Instant::now();
            match slot {
                None => {
                    s0 = Some(cell.gpu_arm(cell.form_of(Slot::S0), &device, FrameTiming::Frame)?);
                    build_ms[4] = started.elapsed().as_secs_f64() * 1e3;
                    devices[4] = Some(device);
                }
                Some(letter) => {
                    let built =
                        cell.gpu_arm(cell.form_of(Slot::Arm(letter)), &device, FrameTiming::Frame)?;
                    build_ms[letter.index()] = started.elapsed().as_secs_f64() * 1e3;
                    arms[letter.index()] = Some(built);
                    devices[letter.index()] = Some(device);
                }
            }
        }
        let (device, _) = device_for(options)?;
        let scrub = Scrub::new(&device)?;
        devices[5] = Some(device);
        let devices: Vec<Arc<HeadlessDevice>> = devices.into_iter().flatten().collect();
        let arms: Vec<Box<dyn Arm>> = arms.into_iter().flatten().collect();
        let Some(s0) = s0 else {
            return Err("a device of the cell was not opened".into());
        };
        let mut rig = Rig {
            cell,
            row,
            options,
            arms,
            s0,
            scrub,
            devices,
            build_ms,
        };
        let value = measure(&mut rig, twins, tick_ns);
        let Rig {
            arms,
            s0,
            scrub,
            devices,
            ..
        } = rig;
        drop(arms);
        drop(s0);
        drop(scrub);
        release(devices)?;
        value
    }

    // ---- the call ----

    /// The cells a call runs: a group's, or the ids named (each one of the ten timed cells and the forms cell).
    fn selected_cells(options: &Options) -> BenchResult<Vec<Cell>> {
        match (&options.group, &options.cells) {
            (Some(_), Some(_)) => {
                Err("--group and --cells are two ways to pick cells: choose one".into())
            }
            (Some(group), None) => group_cells(group),
            (None, Some(ids)) => {
                let all = all_cells();
                ids.iter()
                    .map(|id| {
                        all.iter()
                            .find(|cell| &cell.id() == id)
                            .copied()
                            .ok_or_else(|| {
                                format!("no cell `{id}`: `chain cells` lists them").into()
                            })
                    })
                    .collect()
            }
            (None, None) => Err(format!("--group or --cells is required\n{USAGE}").into()),
        }
    }

    fn tick_for(adapter_name: &str) -> BenchResult<f64> {
        if adapter_name.to_lowercase().contains("5090") {
            Ok(TICK_NS_5090)
        } else {
            Err(format!(
                "a timed series is the RTX 5090 half (tick 32 ns); the adapter is `{adapter_name}`"
            )
            .into())
        }
    }

    /// A cell the bench could not run is recorded and labelled, as `fusion run` does; the judge reads it as INCOMPLETE.
    fn failed(cell: Cell, error: &dyn Display) -> Value {
        json!({ "id": cell.id(), "dropped": error.to_string() })
    }

    fn is_bad(value: &Value) -> bool {
        value.get("void").is_some() || value.get("dropped").is_some()
    }

    fn run(options: &Options) -> BenchResult<bool> {
        if cfg!(not(gust_dual)) {
            return Err("`chain run` needs the CPU twin for its whole-buffer check: build with RUSTFLAGS=--cfg=gust_dual".into());
        }
        let row = square_row(options.seed)
            .ok_or("--seed is 11, 22, 33 or 44 (the Williams square's rows)")?;
        let cells = selected_cells(options)?;
        let timed = !options.discard_times && !options.exact_only;
        let (device, record) = device_for(options)?;
        let name = device.adapter_info().name.clone();
        eprintln!("adapter: {name}");
        if !options.exact_only && !device.supports_gpu_timestamps() && timed {
            return Err(
                "this adapter has no timestamp queries: the rows need the frame timing".into(),
            );
        }
        drop(device);
        let tick_ns = if timed { tick_for(&name)? } else { 0.0 };
        let mut twins = Twins::default();
        let mut firsts: Vec<Value> = Vec::new();
        for cell in &cells {
            match run_cell_once(*cell, row, options, &mut twins, tick_ns) {
                Ok(value) => firsts.push(value),
                Err(error) => firsts.push(failed(*cell, &error)),
            }
        }
        // The registered rerun of a cell-seed that is not valid: the same order, at the end of its group, inside this call.
        let mut reruns: Vec<Value> = Vec::new();
        if timed {
            for (cell, first) in cells.iter().zip(&firsts) {
                let not_valid = !is_bad(first)
                    && first.pointer("/validity/valid").and_then(Value::as_bool) == Some(false);
                if not_valid {
                    eprintln!("rerun of {} (not valid: first run)", cell.id());
                    match run_cell_once(*cell, row, options, &mut twins, tick_ns) {
                        Ok(mut value) => {
                            value["rerun_of"] = json!(cell.id());
                            reruns.push(value);
                        }
                        Err(error) => {
                            let mut value = failed(*cell, &error);
                            value["rerun_of"] = json!(cell.id());
                            reruns.push(value);
                        }
                    }
                }
            }
        }
        // A cell whose buffers differ, or a cell the bench dropped, is a failure: the run exits non-zero (after writing what it has).
        let ok = firsts.iter().chain(&reruns).all(|value| !is_bad(value));
        let mut document = json!({
            "schema": 1,
            "kind": "pfpc0-chain",
            "cells_set": cells.first().map_or("c", Cell::set),
            "mode": if options.exact_only { "exact" } else if options.discard_times { "smoke" } else { "timed" },
            "group": options.group,
            "seed": options.seed,
            "adapter": record,
            "rounds": options.rounds,
            "frames": options.frames,
            "warmup": options.warmup,
            "warm_rounds": WARM_ROUNDS,
            "order": row.iter().map(|letter| letter.name()).collect::<Vec<_>>(),
            "creation_order": creation_names(row),
            "rule": "R_K = K/U, R_E = E/U, R_A = U2/U, R_EK = E/K per round, median over rounds (cells set b: K is B or E_b, E is K_s (H) or E_s, the judge reads R_BH = K/E); a seed is not valid when |U2/U - 1| > 0.03 (or one tick) or the level rule fails",
            "cells": firsts,
            "reruns": reruns,
        });
        if options.discard_times {
            document["times_discarded"] = json!(true);
        }
        if options.exact_only {
            document["exact_only"] = json!(true);
        }
        std::fs::write(
            &options.out,
            serde_json::to_string_pretty(&document)? + "\n",
        )?;
        eprintln!("wrote {}", options.out);
        Ok(ok)
    }

    // ---- the form probe (registration section 3, items i to vii) and the control (section 4) ----

    /// One form on the GPU at a small size: it builds, its columns equal the twin's, they can be ticketed, and its frame holds the
    /// dispatches it should (the counts, the names, the inputs the host writes).
    fn probe_form(
        cell: Cell,
        form: Form,
        twin: &[Vec<u32>],
        device: &Arc<HeadlessDevice>,
    ) -> Value {
        let mut entry = json!({
            "cell": format!("C{}-{}", cell.chain, cell.weight.name()), "form": form.name(), "n": cell.n,
        });
        let outcome = (|| -> BenchResult<Value> {
            let mut arm = cell.gpu_arm(form, device, FrameTiming::Frame)?;
            let (ins, outs) = arm.shape();
            let all = arm.frame(Read::All)?.outputs;
            let last = arm.frame(Read::Final)?.outputs;
            let again = arm.frame(Read::All)?.outputs;
            let passes = cell.gpu_arm(form, device, FrameTiming::Passes)?.passes()?;
            // The columns equal the twin's: every one (U, B, K_s, K_f), or the final one (E_p, E_s). E_b returns `p` and `q`: its
            // `q` is the twin's last column and its `p` was never written.
            let exact = if form == Form::Eb {
                all.len() == 2 && twin.last() == all.last() && eb_p_unwritten(&all)
            } else if outs == twin.len() {
                all.as_slice() == twin
            } else {
                all.len() == 1 && twin.last() == all.last()
            };
            let mut record = json!({
                "compiled": true,
                "exact": exact,
                "ticketed_columns": all.len(),
                "final_column_ticketed": last.len() == 1 && twin.last() == last.last(),
                "host_written_inputs": ins,
                "returned_columns": outs,
                "dispatches": passes.as_ref().map(Vec::len),
                "passes": passes,
                "second_frame_equal": again == all,
            });
            if form == Form::B {
                record["pass_is_registered"] =
                    json!(passes.as_deref() == Some(&[B_PASS_NAME.to_owned()][..]));
            }
            if form == Form::E2 {
                record["pass_is_registered"] =
                    json!(passes.as_deref() == Some(&[E_PASS_NAME.to_owned()][..]));
            }
            if form == Form::Eb {
                // `p` unwritten: every word is the buffer's initial content, and the second frame left it so.
                record["p_all_zero"] = json!(eb_p_unwritten(&all));
                record["p_unchanged_by_the_second_frame"] = json!(again == all);
            }
            Ok(record)
        })();
        match outcome {
            Ok(Value::Object(map)) => {
                for (key, value) in map {
                    entry[key] = value;
                }
            }
            Ok(_) => {}
            Err(error) => {
                entry["compiled"] = json!(false);
                entry["error"] = json!(error.to_string());
            }
        }
        entry
    }

    fn form_probe_ok(entry: &Value, expected: usize) -> bool {
        entry.get("compiled") == Some(&json!(true))
            && entry.get("exact") == Some(&json!(true))
            && entry.get("final_column_ticketed") == Some(&json!(true))
            && entry.get("dispatches") == Some(&json!(expected))
            && entry.get("second_frame_equal") == Some(&json!(true))
            && entry
                .get("pass_is_registered")
                .is_none_or(|value| value == &json!(true))
    }

    /// The host's own arithmetic of the light chain at row `i` (wrapping u32, as the kernels): `a`, `q`.
    fn light_host(i: u32) -> (u32, u32) {
        let x = word(0, i, LIGHT_MODULUS);
        let y = word(1, i, LIGHT_MODULUS);
        let a = x.wrapping_add(3).wrapping_mul(x ^ 5);
        (a, a.wrapping_add(7).wrapping_mul(y.wrapping_add(11)))
    }

    /// FNV-1a over the words of a column: a short stand-in for the column in a record.
    fn fnv(column: &[u32]) -> String {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for word in column {
            for byte in word.to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0100_0000_01b3);
            }
        }
        format!("{hash:016x}")
    }

    /// `chain form-probe --cpu-only`: the CPU twin's side of the probe, no GPU and no lock. The twin's columns of the light and the
    /// heavy chain at the probe's rows, the light twin against the host's own arithmetic, and the never-taken condition of E_b
    /// (`a` equal to the largest word) over the rows of the probe and over the 2^24 rows of the Q8 cell.
    fn form_probe_cpu(options: &Options) -> BenchResult<bool> {
        if cfg!(not(gust_dual)) {
            return Err(
                "`chain form-probe` needs the CPU twin: build with RUSTFLAGS=--cfg=gust_dual"
                    .into(),
            );
        }
        let n = options.rows;
        let mut entries = Vec::new();
        let mut ok = true;
        for weight in [Weight::Light, Weight::Heavy] {
            let twin = twin_outputs(2, weight, n)?;
            let mut entry = json!({
                "cell": format!("C2-{}", weight.name()), "n": n, "twin_columns": twin.len(),
                "twin_checksums": twin.iter().map(|column| fnv(column)).collect::<Vec<_>>(),
                "twin_p_is_not_q": twin.len() == 2 && twin[0] != twin[1],
            });
            if weight == Weight::Light {
                let host_equal = twin.len() == 2
                    && (0..n).all(|i| {
                        let (a, q) = light_host(i);
                        twin[0][i as usize] == a && twin[1][i as usize] == q
                    });
                entry["twin_equals_host_formula"] = json!(host_equal);
                ok &= host_equal;
            }
            ok &= entry["twin_p_is_not_q"] == json!(true);
            entries.push(entry);
        }
        let never = |rows: u32| -> (u32, u32) {
            (0..rows).fold((0, 0), |(hits, largest), i| {
                let a = light_host(i).0;
                (hits + u32::from(a == u32::MAX), largest.max(a))
            })
        };
        let (small_hits, small_largest) = never(n);
        let (big_hits, big_largest) = never(1 << 24);
        ok &= small_hits == 0 && big_hits == 0;
        let document = json!({
            "schema": 1,
            "kind": "pfcm1b-form-probe-cpu",
            "rows": n,
            "times_discarded": true,
            "entries": entries,
            "e_b_never_taken": {
                "condition": "a == 4294967295",
                "rows_probe": n, "hits_probe": small_hits, "largest_a_probe": small_largest,
                "rows_q8": 1u32 << 24, "hits_q8": big_hits, "largest_a_q8": big_largest,
            },
        });
        std::fs::write(
            &options.out,
            serde_json::to_string_pretty(&document)? + "\n",
        )?;
        eprintln!("wrote {}", options.out);
        Ok(ok)
    }

    /// `chain form-probe`: untimed, no time field. The CPU twin first (`--cpu-only` is its own step; this run computes the twin
    /// again in process), then the GPU: B, the stages as written and K_s (H) on the light and the heavy chain of 2, and E_p, E_b
    /// (accepted by the macro: it compiled) and E_s on the light chain of 2.
    fn form_probe(options: &Options) -> BenchResult<bool> {
        if cfg!(not(gust_dual)) {
            return Err(
                "`chain form-probe` needs the CPU twin: build with RUSTFLAGS=--cfg=gust_dual"
                    .into(),
            );
        }
        if options.cpu_only {
            return form_probe_cpu(options);
        }
        let n = options.rows;
        let (device, record) = device_for(options)?;
        eprintln!("adapter: {}", device.adapter_info().name);
        let mut entries = Vec::new();
        let mut ok = true;
        for weight in [Weight::Light, Weight::Heavy] {
            let cell = Cell {
                chain: 2,
                weight,
                n,
                kind: Kind::Built,
            };
            let twin = twin_outputs(2, weight, n)?;
            let mut forms = vec![Form::U, Form::B, Form::Ks];
            if weight == Weight::Light {
                forms.extend([Form::Ep, Form::Eb, Form::Es, Form::Uq]);
            }
            // The built elided chain (m14.pfcm2) on the light and the heavy chain: compiled, exact (its one column `q`), one
            // dispatch of the registered pass. That its `p` is not stored is read from the export of the pinned commit.
            forms.push(Form::E2);
            for form in forms {
                let entry = probe_form(cell, form, &twin, &device);
                ok &= form_probe_ok(&entry, cell.expected_dispatches(form));
                entries.push(entry);
            }
        }
        drop(device);
        let document = json!({
            "schema": 1,
            "kind": "pfcm1b-form-probe",
            "adapter": record,
            "rows": n,
            "times_discarded": true,
            "b_pass_name_registered": B_PASS_NAME,
            "e_pass_name_registered": E_PASS_NAME,
            "e_b_macro": "accepted: the block compiled",
            "entries": entries,
        });
        std::fs::write(
            &options.out,
            serde_json::to_string_pretty(&document)? + "\n",
        )?;
        eprintln!("wrote {}", options.out);
        Ok(ok)
    }

    /// `chain control`: CX-light-n1000, untimed. The stages as written equal the twin; K-bad (a hand-fusion that takes `p` from the
    /// thread's own register where the consumer wants `p[(i + 1) % n]`) differs from it, so the exactness comparison is not
    /// vacuous. It proves nothing about legality (the export report does, on the CPU).
    fn control(options: &Options) -> BenchResult<bool> {
        if cfg!(not(gust_dual)) {
            return Err(
                "`chain control` needs the CPU twin: build with RUSTFLAGS=--cfg=gust_dual".into(),
            );
        }
        #[cfg(gust_dual)]
        let twin = {
            let device = Arc::new(CpuDevice::new());
            on_cpu::cx_u(&device, FrameTiming::Off)
                .map_err(text)?
                .frame(Read::All)?
                .outputs
        };
        #[cfg(not(gust_dual))]
        let twin: Vec<Vec<u32>> = Vec::new();
        let (device, record) = device_for(options)?;
        eprintln!("adapter: {}", device.adapter_info().name);
        let u = on_gpu::cx_u(&device, FrameTiming::Frame)
            .map_err(text)?
            .frame(Read::All)?
            .outputs;
        let bad = on_gpu::cx_kbad(&device, FrameTiming::Frame)
            .map_err(text)?
            .frame(Read::All)?
            .outputs;
        let u_passes = on_gpu::cx_u(&device, FrameTiming::Passes)
            .map_err(text)?
            .passes()?;
        let bad_passes = on_gpu::cx_kbad(&device, FrameTiming::Passes)
            .map_err(text)?
            .passes()?;
        drop(device);
        let u_equal = u == twin;
        let bad_differs = bad != twin;
        let document = json!({
            "schema": 1,
            "kind": "pfpc0-control",
            "cell": "CX-light-n1000",
            "adapter": record,
            "rows": CONTROL_ROWS,
            "times_discarded": true,
            "u_vs_cpu": u_equal,
            "kbad_differs_from_cpu": bad_differs,
            "non_vacuous": u_equal && bad_differs,
            "u_dispatches": u_passes.as_ref().map(Vec::len),
            "kbad_dispatches": bad_passes.as_ref().map(Vec::len),
        });
        std::fs::write(
            &options.out,
            serde_json::to_string_pretty(&document)? + "\n",
        )?;
        eprintln!("wrote {}", options.out);
        Ok(u_equal && bad_differs)
    }

    /// `chain cells [--group G]`: the index and id of each cell in run order (no GPU).
    fn list_cells(options: &Options) -> BenchResult<bool> {
        let cells = match &options.group {
            Some(group) => group_cells(group)?,
            None => all_cells(),
        };
        for (index, cell) in cells.into_iter().enumerate() {
            println!("{index} {}", cell.id());
        }
        Ok(true)
    }

    /// `gust-bench chain ...`: the producer-consumer chain spike.
    pub fn main(args: &[String]) -> BenchResult<bool> {
        let Some((command, rest)) = args.split_first() else {
            return Err(USAGE.into());
        };
        let options = parse(rest)?;
        if command != "cells" && options.out.is_empty() {
            return Err(format!("--out is required\n{USAGE}").into());
        }
        match command.as_str() {
            "run" => run(&options),
            "form-probe" => form_probe(&options),
            "control" => control(&options),
            "cells" => list_cells(&options),
            _ => Err(USAGE.into()),
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn flat(value: f64) -> [f64; 4] {
            [value, value * 0.8, value * 0.6, value]
        }

        #[test]
        fn the_square_holds_each_arm_once_per_place_and_each_ordered_pair_once() {
            for place in 0..4 {
                let mut seen: Vec<usize> =
                    SQUARE.iter().map(|(_, row)| row[place].index()).collect();
                seen.sort_unstable();
                assert_eq!(seen, vec![0, 1, 2, 3], "place {place}");
            }
            let mut pairs: Vec<(usize, usize)> = Vec::new();
            for (_, row) in SQUARE {
                for window in row.windows(2) {
                    pairs.push((window[0].index(), window[1].index()));
                }
            }
            pairs.sort_unstable();
            pairs.dedup();
            assert_eq!(pairs.len(), 12);
            assert_eq!(
                SQUARE.iter().map(|(seed, _)| *seed).collect::<Vec<_>>(),
                vec![11, 22, 33, 44]
            );
            assert!(square_row(55).is_none());
        }

        #[test]
        fn the_built_series_cells_are_the_five_main_cells_and_the_q8_cell() {
            let built_cells: Vec<Cell> = all_cells()
                .into_iter()
                .filter(|cell| cell.set() == "b")
                .collect();
            let ids: Vec<String> = built_cells.iter().map(Cell::id).collect();
            assert_eq!(
                ids,
                vec![
                    "B2-light-n1024",
                    "B2-heavy-n1024",
                    "B2-light-n4194304",
                    "B2-light-n16777216",
                    "B2-heavy-n16777216",
                    "BE-light-n16777216",
                ]
            );
            let small: Vec<String> = group_cells("S1b")
                .unwrap_or_default()
                .iter()
                .map(Cell::id)
                .collect();
            assert_eq!(small, vec!["B2-light-n1024", "B2-heavy-n1024"]);
            assert_eq!(built_cells[3].form_field(), "chain");
            assert_eq!(built_cells[5].form_field(), "forms");
        }

        #[test]
        fn the_elided_series_cells_are_the_five_main_cells_and_the_m_cell() {
            let ids = |group: &str| -> Vec<String> {
                group_cells(group)
                    .unwrap_or_default()
                    .iter()
                    .map(Cell::id)
                    .collect()
            };
            assert_eq!(ids("S2e"), vec!["E2-light-n1024", "E2-heavy-n1024"]);
            assert_eq!(
                ids("L2e"),
                vec![
                    "E2-light-n4194304",
                    "E2-light-n16777216",
                    "E2-heavy-n16777216",
                    "EM-light-n16777216",
                ]
            );
            let elided: Vec<Cell> = all_cells()
                .into_iter()
                .filter(|cell| cell.set() == "e")
                .collect();
            assert_eq!(elided.len(), 6);
            assert_eq!(elided[5].form_field(), "forms");
            assert_eq!(elided[0].form_field(), "chain");
        }

        #[test]
        fn an_elided_cell_holds_u_b_e_and_u2_and_the_m_cell_holds_e_p_e_and_u_q() {
            let cell = elided_cell(Weight::Light, 10);
            assert_eq!(cell.form_of(Slot::Arm(Letter::U)), Form::U);
            assert_eq!(cell.form_of(Slot::Arm(Letter::K)), Form::B);
            assert_eq!(cell.form_of(Slot::Arm(Letter::E)), Form::E2);
            assert_eq!(cell.form_of(Slot::Arm(Letter::U2)), Form::U);
            assert_eq!(cell.form_of(Slot::S0), Form::U);
            let counts: Vec<usize> = Letter::ALL
                .iter()
                .map(|&letter| cell.expected_dispatches(cell.form_of(Slot::Arm(letter))))
                .collect();
            assert_eq!(counts, vec![2, 1, 1, 2]);
            let m = m_cell();
            assert_eq!(m.form_of(Slot::Arm(Letter::U)), Form::Ep);
            assert_eq!(m.form_of(Slot::Arm(Letter::K)), Form::E2);
            assert_eq!(m.form_of(Slot::Arm(Letter::E)), Form::Uq);
            assert_eq!(m.form_of(Slot::Arm(Letter::U2)), Form::Ep);
            assert_eq!(m.form_of(Slot::S0), Form::Ep);
            let counts: Vec<usize> = Letter::ALL
                .iter()
                .map(|&letter| m.expected_dispatches(m.form_of(Slot::Arm(letter))))
                .collect();
            assert_eq!(counts, vec![1, 1, 2, 1]);
        }

        #[test]
        fn the_elided_arm_must_be_one_dispatch_of_the_registered_pass_beside_b() {
            let own = |names: &[&str]| -> Option<Vec<String>> {
                Some(names.iter().map(|s| (*s).to_owned()).collect())
            };
            let cell = elided_cell(Weight::Light, 10);
            let good = vec![
                own(&["p", "q"]),
                own(&[B_PASS_NAME]),
                own(&[E_PASS_NAME]),
                own(&["p", "q"]),
            ];
            assert!(built_fused(cell, &good));
            let two = vec![
                own(&["p", "q"]),
                own(&[B_PASS_NAME]),
                own(&["p", "q"]),
                own(&["p", "q"]),
            ];
            assert!(!built_fused(cell, &two));
            let m = m_cell();
            let m_good = vec![
                own(&["q"]),
                own(&[E_PASS_NAME]),
                own(&["p", "q"]),
                own(&["q"]),
            ];
            assert!(built_fused(m, &m_good));
            let m_two = vec![own(&["q"]), own(&["p", "q"]), own(&["p", "q"]), own(&["q"])];
            assert!(!built_fused(m, &m_two));
        }

        #[test]
        fn the_elided_cells_read_the_keys_of_their_kind() {
            let twin = vec![vec![1u32, 2], vec![3, 4]];
            let u = vec![vec![1u32, 2], vec![3, 4]];
            let first = vec![u.clone(), u.clone(), vec![vec![3u32, 4]], u.clone()];
            let correct = exactness(elided_cell(Weight::Light, 10), &first, &twin);
            assert!(all_true(&correct), "{correct}");
            let mut keys: Vec<&str> = correct
                .as_object()
                .map(|map| map.keys().map(String::as_str).collect())
                .unwrap_or_default();
            keys.sort_unstable();
            assert_eq!(keys, ["b_vs_u", "e_q_vs_u_q", "u2_vs_u", "u_vs_cpu"]);
            let wrong = vec![u.clone(), u.clone(), vec![vec![3u32, 5]], u.clone()];
            assert!(!all_true(&exactness(
                elided_cell(Weight::Light, 10),
                &wrong,
                &twin
            )));
            let m_first = vec![
                vec![vec![3u32, 4]],
                vec![vec![3u32, 4]],
                vec![vec![3u32, 4]],
                vec![vec![3u32, 4]],
            ];
            assert!(all_true(&exactness(m_cell(), &m_first, &twin)));
            let m_wrong = vec![
                vec![vec![3u32, 4]],
                vec![vec![0u32, 4]],
                vec![vec![3u32, 4]],
                vec![vec![3u32, 4]],
            ];
            assert!(!all_true(&exactness(m_cell(), &m_wrong, &twin)));
        }

        #[test]
        fn the_first_series_cells_are_the_ten_timed_ones_and_the_forms_cell() {
            let mut first_series = group_cells("S").unwrap_or_default();
            first_series.extend(group_cells("L").unwrap_or_default());
            let ids: Vec<String> = first_series.iter().map(Cell::id).collect();
            assert_eq!(
                ids,
                vec![
                    "C2-light-n1024",
                    "C2-light-n65536",
                    "C2-heavy-n1024",
                    "C3-light-n1024",
                    "C2-light-n1048576",
                    "C2-light-n4194304",
                    "C2-light-n16777216",
                    "C2-heavy-n16777216",
                    "C3-light-n1048576",
                    "C3-light-n16777216",
                    "CF-light-n16777216",
                ]
            );
            let split: Vec<String> = ["L1", "L2"]
                .iter()
                .flat_map(|group| group_cells(group).unwrap_or_default())
                .map(|cell| cell.id())
                .collect();
            let mut whole: Vec<String> = group_cells("L")
                .unwrap_or_default()
                .iter()
                .map(Cell::id)
                .collect();
            let mut split_sorted = split.clone();
            whole.sort();
            split_sorted.sort();
            assert_eq!(whole, split_sorted);
            assert!(group_cells("X").is_err());
        }

        #[test]
        fn the_forms_cell_maps_the_letters_and_a_chain_cell_does_not() {
            let chain = chain_cell(2, Weight::Light, 10);
            assert_eq!(chain.form_of(Slot::Arm(Letter::K)), Form::Ks);
            assert_eq!(chain.form_of(Slot::Arm(Letter::E)), Form::Ep);
            assert_eq!(chain.form_of(Slot::Arm(Letter::U2)), Form::U);
            assert_eq!(chain.form_of(Slot::S0), Form::U);
            let forms = forms_cell();
            assert_eq!(forms.form_of(Slot::Arm(Letter::U)), Form::Ks);
            assert_eq!(forms.form_of(Slot::Arm(Letter::K)), Form::Kf);
            assert_eq!(forms.form_of(Slot::Arm(Letter::U2)), Form::Ep);
            assert_eq!(forms.form_of(Slot::Arm(Letter::E)), Form::Es);
            assert_eq!(forms.form_of(Slot::S0), Form::Ks);
            assert_eq!(
                chain_cell(3, Weight::Light, 10).expected_dispatches(Form::U),
                3
            );
            assert_eq!(
                chain_cell(3, Weight::Light, 10).expected_dispatches(Form::Ks),
                1
            );
        }

        #[test]
        fn a_built_cell_holds_u_b_h_and_u2_and_the_q8_cell_holds_the_elided_forms() {
            let built = built_cell(Weight::Light, 10);
            assert_eq!(built.form_of(Slot::Arm(Letter::U)), Form::U);
            assert_eq!(built.form_of(Slot::Arm(Letter::K)), Form::B);
            assert_eq!(built.form_of(Slot::Arm(Letter::E)), Form::Ks);
            assert_eq!(built.form_of(Slot::Arm(Letter::U2)), Form::U);
            assert_eq!(built.form_of(Slot::S0), Form::U);
            let counts: Vec<usize> = Letter::ALL
                .iter()
                .map(|&letter| built.expected_dispatches(built.form_of(Slot::Arm(letter))))
                .collect();
            assert_eq!(counts, vec![2, 1, 1, 2]);
            let q8 = q8_cell();
            assert_eq!(q8.form_of(Slot::Arm(Letter::U)), Form::Ep);
            assert_eq!(q8.form_of(Slot::Arm(Letter::K)), Form::Eb);
            assert_eq!(q8.form_of(Slot::Arm(Letter::E)), Form::Es);
            assert_eq!(q8.form_of(Slot::Arm(Letter::U2)), Form::Ep);
            assert_eq!(q8.form_of(Slot::S0), Form::Ep);
            assert!(
                Letter::ALL
                    .iter()
                    .all(|&letter| q8.expected_dispatches(q8.form_of(Slot::Arm(letter))) == 1)
            );
        }

        #[test]
        fn the_built_arm_must_be_one_dispatch_of_the_registered_pass() {
            let passes = |k: Option<Vec<&str>>| -> Vec<Option<Vec<String>>> {
                let own = |names: &[&str]| Some(names.iter().map(|s| (*s).to_owned()).collect());
                vec![
                    own(&["p", "q"]),
                    k.map(|names| names.iter().map(|s| (*s).to_owned()).collect()),
                    own(&["_stage"]),
                    own(&["p", "q"]),
                ]
            };
            let built = built_cell(Weight::Light, 10);
            assert!(built_fused(built, &passes(Some(vec![B_PASS_NAME]))));
            assert!(!built_fused(built, &passes(Some(vec!["p", "q"]))));
            assert!(!built_fused(built, &passes(Some(vec!["other"]))));
            assert!(!built_fused(built, &passes(None)));
            // only a built cell is checked
            assert!(built_fused(
                chain_cell(2, Weight::Light, 10),
                &passes(Some(vec!["p", "q"]))
            ));
        }

        #[test]
        fn e_b_p_is_unwritten_only_while_every_word_is_zero() {
            assert!(eb_p_unwritten(&[vec![0, 0, 0], vec![1, 2, 3]]));
            assert!(!eb_p_unwritten(&[vec![0, 1, 0], vec![1, 2, 3]]));
            assert!(!eb_p_unwritten(&[vec![0, 0, 0]]));
            assert!(!eb_p_unwritten(&[vec![], vec![]]));
        }

        #[test]
        fn no_row_of_the_light_chain_meets_the_never_taken_condition_of_e_b() {
            let largest = (0..LIGHT_MODULUS)
                .map(|x| (x + 3) * (x ^ 5))
                .max()
                .unwrap_or(0);
            assert!(largest < 50_000, "{largest}");
            assert!(largest != u32::MAX);
            let first = word(0, 0, LIGHT_MODULUS);
            assert_eq!(light_host(0).0, (first + 3) * (first ^ 5));
        }

        #[test]
        fn the_light_chain_of_three_stays_under_two_to_the_thirty_two() {
            let largest = (0..LIGHT_MODULUS).max().unwrap_or(0);
            let p = u64::from(largest + 3) * u64::from(largest ^ 5).max(u64::from(255u32));
            let q = (p + 7) * u64::from(largest + 11);
            let r = (q + 13) * u64::from(largest + 17);
            assert!(r < 1 << 32, "{r}");
        }

        #[test]
        fn a_steady_seed_is_valid_and_an_a_a_failure_is_not() {
            let rounds: Vec<[f64; 4]> = (0..30).map(|k| flat(100_000.0 + k as f64)).collect();
            let verdict = seed_validity(&rounds, 32.0, Kind::Chain);
            assert!(verdict.valid && verdict.label.is_empty() && verdict.n_high == 0);
            let skewed: Vec<[f64; 4]> = rounds
                .iter()
                .map(|round| [round[0], round[1], round[2], round[3] * 1.05])
                .collect();
            let verdict = seed_validity(&skewed, 32.0, Kind::Chain);
            assert!(!verdict.valid);
            // the same on the forms cell, which has no A/A band
            assert!(seed_validity(&skewed, 32.0, Kind::Forms).valid);
        }

        #[test]
        fn a_mixed_seed_needs_its_ratios_to_agree_and_five_rounds_in_each_group() {
            let mixed = |n_high: usize, high_k: f64| -> Vec<[f64; 4]> {
                (0..30)
                    .map(|k| {
                        let scale = if k < n_high { 2.0 } else { 1.0 };
                        let base = 100_000.0 * scale * (1.0 + (k as f64) * 1e-6);
                        let ratio = if k < n_high { high_k } else { 0.8 };
                        [base, base * ratio, base * 0.6, base]
                    })
                    .collect()
            };
            let ok = seed_validity(&mixed(10, 0.8), 32.0, Kind::Chain);
            assert!(ok.valid && ok.label == "mixed, 10 high of 30" && ok.n_high == 10);
            let apart = seed_validity(&mixed(10, 0.86), 32.0, Kind::Chain);
            assert!(!apart.valid && apart.reasons.iter().any(|r| r.starts_with("R_K")));
            for n_high in [3, 4, 26, 27] {
                let small = seed_validity(&mixed(n_high, 0.8), 32.0, Kind::Chain);
                assert!(
                    !small.valid && small.reasons == vec!["a group under 5 rounds".to_owned()],
                    "{n_high}: {:?}",
                    small.reasons
                );
            }
            // 2 high rounds are one level (not mixed)
            assert!(
                seed_validity(&mixed(2, 0.8), 32.0, Kind::Chain)
                    .label
                    .is_empty()
            );
        }

        #[test]
        fn a_built_cell_tests_b_over_h_and_the_q8_cell_does_not() {
            // K/U stays 0.8 on both levels and E/U goes from 0.6 to 0.585 on the high rounds: E/U moves by 0.015 (inside 0.03) and
            // E/K by 0.019 (inside), but K/E by 0.034, so only a built cell (R_BH = K/E) reads the seed as not valid.
            let rounds: Vec<[f64; 4]> = (0..30)
                .map(|k| {
                    let high = k < 10;
                    let base = 100_000.0 * if high { 2.0 } else { 1.0 } * (1.0 + (k as f64) * 1e-6);
                    [
                        base,
                        base * 0.8,
                        base * if high { 0.585 } else { 0.6 },
                        base,
                    ]
                })
                .collect();
            assert!(seed_validity(&rounds, 32.0, Kind::Chain).valid);
            assert!(seed_validity(&rounds, 32.0, Kind::Q8).valid);
            let built = seed_validity(&rounds, 32.0, Kind::Built);
            assert!(!built.valid && built.reasons.iter().any(|r| r.starts_with("R_BH")));
            // the A/A band applies to both new kinds
            let skewed: Vec<[f64; 4]> = rounds
                .iter()
                .map(|round| [round[0], round[1], round[2], round[3] * 1.05])
                .collect();
            assert!(!seed_validity(&skewed, 32.0, Kind::Q8).valid);
        }

        #[test]
        fn one_tick_stands_in_for_the_band_where_the_tick_is_above_three_percent() {
            // U about 800 ns: a tick of 32 ns is 4 %, and U2 - U within one tick is valid though U2/U is 1.04
            let rounds: Vec<[f64; 4]> = (0..30).map(|_| [800.0, 640.0, 480.0, 832.0]).collect();
            assert!(seed_validity(&rounds, 32.0, Kind::Chain).valid);
            let off: Vec<[f64; 4]> = (0..30).map(|_| [800.0, 640.0, 480.0, 840.0]).collect();
            assert!(!seed_validity(&off, 32.0, Kind::Chain).valid);
        }

        #[test]
        fn words_are_small_enough_and_the_median_is_the_middle() {
            assert_eq!(word(0, 0, LIGHT_MODULUS), 1);
            assert!(word(2, (1 << 24) - 1, HEAVY_MODULUS) < HEAVY_MODULUS);
            assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
            assert_eq!(median(&[1.0, 2.0, 3.0, 10.0]), 2.5);
        }

        #[test]
        fn a_timed_series_is_the_5090_half() {
            assert!(tick_for("NVIDIA GeForce RTX 5090").is_ok());
            assert!(tick_for("AMD Radeon(TM) 890M Graphics").is_err());
        }
    }
}
