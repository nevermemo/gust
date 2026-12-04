//! A pair that `fuse(auto);` guards (m14.pfg1, slice G1 of the size guard): the block groups the same pairs as `fuse(on);`,
//! and a frame runs such a pair as the one fused kernel only when its launch has at least the device's row bound, else as
//! the two stages as written. The batch holds the three forms (the fused stage and both members, over the same two result
//! buffers) and each frame records one, by the rows of that frame.
//!
//! The GPU device's bound is 2^22 rows; these tests lower it through the hidden `HeadlessDevice::with_fuse_bound` (never a
//! public option) so that the crossing happens at a few thousand rows, and two of them run at the real bound. The CPU twin
//! has no bound unless it fuses (`CpuDevice::fusing`, hidden): the default twin runs the stages as written, a fusing twin
//! the fused kernel at every size. Every result is compared over whole buffers with the host model, with the same block
//! written `fuse(off);` and with the twin; `stages()` and `report()` read as the stages as written on every device and
//! at every size.
//!
//! The `twin_` tests run on the CPU twin; the `gpu_` tests are `#[ignore]`d like the example's other GPU tests and run in
//! full verification on the adapter the environment selects.

#![allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::needless_range_loop
)]

use std::collections::VecDeque;
use std::sync::Arc;

use batch_basics::app::block_on;
use gust::batch::{Batch, BatchDevice, D1, Error, FrameTiming, LastWriter, Param, Stage};
use gust::cpu::CpuDevice;
use gust::{gpu_batch, gpu_task};
use gust_wgpu::{HeadlessDevice, wgpu};

/// The rows of the first frame.
const LEN: u32 = 1000;

/// The bound the GPU tests set: the sizes below cross it in both directions, on the bound itself and one under it.
const BOUND: u32 = 4096;

/// The sizes of the frames of a resize: up across the bound, down across it, up to the bound itself, one under it.
const SIZES: [u32; 8] = [LEN, 6000, 6000, 900, BOUND, BOUND - 1, 7000, 31];

/// A device whose bound for `fuse(auto);` is `rows`.
fn device_bound(rows: u64) -> Arc<HeadlessDevice> {
    let device = HeadlessDevice::new().unwrap_or_else(|error| {
        panic!("a GPU adapter is required; this test must not silently skip: {error}")
    });
    println!("guarded adapter: {}", device.adapter_info().name);
    Arc::new(device.with_fuse_bound(rows))
}

/// A device whose limit of storage buffers per shader stage is lowered to `buffers`, and whose bound is `rows`.
fn device_with(buffers: u32, rows: u64) -> Arc<HeadlessDevice> {
    let opened = HeadlessDevice::new().expect("a GPU adapter is required");
    println!("guarded adapter: {}", opened.adapter_info().name);
    let mut limits = opened.limits().clone();
    limits.max_storage_buffers_per_shader_stage = buffers;
    Arc::new(
        opened
            .with_limits(limits)
            .expect("a lowered limit is accepted")
            .with_fuse_bound(rows),
    )
}

/// An adapter without timestamp queries skips the pass-name checks only when the environment says it has none
/// (`GUST_NO_TIMESTAMPS=1`); on the adapters a verification names, a missing timestamp is a failure, not a skip.
fn no_timestamps(what: &str) {
    assert!(
        std::env::var_os("GUST_NO_TIMESTAMPS").is_some(),
        "this adapter gave no timestamps: set GUST_NO_TIMESTAMPS=1 if that is expected ({what})"
    );
    println!("this adapter has no timestamp queries; {what}");
}

// ---- u32: a pair over two inputs and a later stage that reads the second output ----

#[derive(Clone, Copy)]
struct Handles {
    size: Param<u32>,
    x: Stage<u32, D1>,
    y: Stage<u32, D1>,
    a: Stage<u32, D1>,
    c: Stage<u32, D1>,
    d: Stage<u32, D1>,
}

/// The block with `fuse(auto);` (`$auto`) and with `fuse(off);` (`$off`), on one device type with `$depth` frames in flight.
macro_rules! define_builds {
    ($auto:ident, $off:ident, $device:ty, $depth:tt) => {
        fn $auto(
            device: &Arc<$device>,
            level: FrameTiming,
        ) -> Result<(Batch<$device>, Handles), Error> {
            gpu_batch!("pair", on(device); in_flight($depth); fuse(auto); |b| {
                b.frame_timing(level);
                let size = b.param::<u32>(LEN);
                let x = b.input::<u32>(&size);
                let y = b.input::<u32>(&size);
                let a = gpu_task!(&size, |i| -> u32 { x[i] + y[i] * 2u32 });
                let c = gpu_task!(&size, |i| -> u32 { x[i] * y[i] });
                let d = gpu_task!(&size, |i| -> u32 { c[i] + 1u32 });
                Handles { size, x, y, a, c, d }
            })
        }

        fn $off(
            device: &Arc<$device>,
            level: FrameTiming,
        ) -> Result<(Batch<$device>, Handles), Error> {
            gpu_batch!("pair", on(device); in_flight($depth); fuse(off); |b| {
                b.frame_timing(level);
                let size = b.param::<u32>(LEN);
                let x = b.input::<u32>(&size);
                let y = b.input::<u32>(&size);
                let a = gpu_task!(&size, |i| -> u32 { x[i] + y[i] * 2u32 });
                let c = gpu_task!(&size, |i| -> u32 { x[i] * y[i] });
                let d = gpu_task!(&size, |i| -> u32 { c[i] + 1u32 });
                Handles { size, x, y, a, c, d }
            })
        }
    };
}

define_builds!(auto_cpu, off_cpu, CpuDevice, 1);
define_builds!(auto_gpu, off_gpu, HeadlessDevice, 1);
define_builds!(auto_gpu2, off_gpu2, HeadlessDevice, 2);

fn inputs(n: u32, frame: u32) -> (Vec<u32>, Vec<u32>) {
    (
        (0..n).map(|i| (i * 7 + frame * 13) % 1000).collect(),
        (0..n).map(|i| (i * 3 + frame * 5 + 1) % 1000).collect(),
    )
}

type Out = (Vec<u32>, Vec<u32>, Vec<u32>);

/// One frame of `n` rows: the size set, the inputs written, a ticket on each of the three results, one submission.
fn frame<D: BatchDevice>(batch: &mut Batch<D>, h: &Handles, n: u32, number: u32) -> Out
where
    D::Buffer<u32>: 'static,
{
    let (x, y) = inputs(n, number);
    block_on(async {
        let mut run = batch.begin().await?;
        run.set(&h.size, n)?;
        run.write(&h.x, &x)?;
        run.write(&h.y, &y)?;
        let (a, c, d) = (run.ticket(&h.a)?, run.ticket(&h.c)?, run.ticket(&h.d)?);
        let _submitted = run.submit()?;
        Ok::<_, Error>((a.await?, c.await?, d.await?))
    })
    .unwrap()
}

/// The host model of the three results.
fn model(n: u32, number: u32) -> Out {
    let (x, y) = inputs(n, number);
    (
        x.iter().zip(&y).map(|(x, y)| x + y * 2).collect(),
        x.iter().zip(&y).map(|(x, y)| x * y).collect(),
        x.iter().zip(&y).map(|(x, y)| x * y + 1).collect(),
    )
}

/// The stages as written, whichever way the batch was built and whatever the frames' rows were.
fn assert_described_as_written<A: BatchDevice, B: BatchDevice>(left: &Batch<A>, right: &Batch<B>) {
    assert_eq!(left.stages(), right.stages());
    assert_eq!(left.report(), right.report());
    let names: Vec<String> = left.stages().into_iter().map(|stage| stage.name).collect();
    assert_eq!(names, ["a", "c", "d"], "the stages as written");
    let reads: Vec<Vec<String>> = left.stages().into_iter().map(|stage| stage.reads).collect();
    assert_eq!(reads, [vec!["x", "y"], vec!["x", "y"], vec!["c"]]);
    assert_eq!(left.report().stages, 3);
}

/// The names of the passes of one timed frame of `n` rows, in order; `None` on an adapter without timestamp queries.
fn timed_names(batch: &mut Batch<HeadlessDevice>, h: &Handles, n: u32) -> Option<Vec<String>> {
    let times = timed_frame(batch, h, n)?;
    Some(
        times
            .passes
            .iter()
            .map(|pass| pass.stages.join(","))
            .collect(),
    )
}

/// The span of one timed frame of `n` rows; `None` on an adapter without timestamp queries.
fn timed_span(
    batch: &mut Batch<HeadlessDevice>,
    h: &Handles,
    n: u32,
) -> Option<std::time::Duration> {
    timed_frame(batch, h, n).map(|times| times.span)
}

/// The times of one frame of `n` rows; `None` on an adapter without timestamp queries.
fn timed_frame(
    batch: &mut Batch<HeadlessDevice>,
    h: &Handles,
    n: u32,
) -> Option<gust::batch::FrameTimes> {
    batch.frame_timing()?;
    let (x, y) = inputs(n, 0);
    let time = block_on(async {
        let mut run = batch.begin().await?;
        run.set(&h.size, n)?;
        run.write(&h.x, &x)?;
        run.write(&h.y, &y)?;
        let ticket = run.ticket(&h.d)?;
        let time = run.time();
        let _submitted = run.submit()?;
        ticket.await?;
        Ok::<_, Error>(time)
    })
    .unwrap();
    Some(block_on(time).unwrap().expect("a timed frame has a time"))
}

/// What the passes of a frame of `rows` rows are named, for a pair `a`, `c` and a later stage `d`: the fused pass at and
/// above the bound, the stages as written below it.
fn expected(rows: u32, bound: u32) -> Vec<&'static str> {
    if rows >= bound {
        vec!["a+c", "d"]
    } else {
        vec!["a", "c", "d"]
    }
}

// ---- the twin ----

#[test]
fn twin_auto_runs_the_stages_as_written_on_the_default_twin_and_one_kernel_on_a_twin_that_fuses() {
    let default = Arc::new(CpuDevice::new());
    let fusing = Arc::new(CpuDevice::new().fusing());
    let (mut written, wh) = auto_cpu(&default, FrameTiming::Off).unwrap();
    let (mut fused, fh) = auto_cpu(&fusing, FrameTiming::Off).unwrap();
    let (mut off, oh) = off_cpu(&default, FrameTiming::Off).unwrap();
    // The default twin has no bound (the stages as written, `auto` is `off`); the twin that fuses has a bound of 0 (the
    // fused kernel at every size, the one record `fuse(on);` makes).
    assert_eq!(written.pass_names(), ["a", "c", "d"]);
    assert_eq!(fused.pass_names(), ["a+c", "d"]);
    assert_eq!(off.pass_names(), ["a", "c", "d"]);
    for (number, &n) in SIZES.iter().enumerate() {
        let number = u32::try_from(number).unwrap();
        let want = model(n, number);
        assert_eq!(frame(&mut written, &wh, n, number), want, "written, {n}");
        assert_eq!(frame(&mut fused, &fh, n, number), want, "fused, {n}");
        assert_eq!(frame(&mut off, &oh, n, number), want, "off, {n}");
        assert_eq!(written.pass_names(), ["a", "c", "d"], "{n} rows");
        assert_eq!(fused.pass_names(), ["a+c", "d"], "{n} rows");
    }
    assert_described_as_written(&written, &off);
    assert_described_as_written(&fused, &off);
}

// ---- a deferred target read by a guarded pair, with and without `b.flush` ----

#[derive(Clone, Copy)]
struct Deferred {
    cell: Stage<u32, D1>,
    src: Stage<u32, D1>,
    owner: Stage<u32, D1>,
    a: Stage<u32, D1>,
    c: Stage<u32, D1>,
}

const ROWS: u32 = 3000;
const CELLS: u32 = 5000;

/// The block (`$mode` is `auto` or `off`): a writer, then a pair that reads the target and `src`; `$flush` is the name of
/// the build that has a `b.flush(&owner);` between the writer and the pair, and `$plain` the one without.
macro_rules! define_deferred {
    ($mode:tt, $plain:ident, $flush:ident, $device:ty) => {
        pub fn $plain(device: &Arc<$device>) -> Result<(Batch<$device>, Deferred), Error> {
            gpu_batch!("deferred_pair", on(device); fuse($mode); in_flight(1); |b| {
                let cell = b.input::<u32>(ROWS);
                let src = b.input::<u32>(CELLS);
                let owner = b.deferred::<u32, LastWriter>(CELLS);
                let _w = gpu_task!(ROWS, deferred(&mut owner), |i| { owner[cell[i]] = i * 3u32 + 7u32; });
                let a = gpu_task!(CELLS, |k| -> u32 { owner[k] + src[k] });
                let c = gpu_task!(CELLS, |k| -> u32 { owner[k] * src[k] });
                Deferred { cell, src, owner, a, c }
            })
        }

        pub fn $flush(device: &Arc<$device>) -> Result<(Batch<$device>, Deferred), Error> {
            gpu_batch!("deferred_flush_pair", on(device); fuse($mode); in_flight(1); |b| {
                let cell = b.input::<u32>(ROWS);
                let src = b.input::<u32>(CELLS);
                let owner = b.deferred::<u32, LastWriter>(CELLS);
                let _w = gpu_task!(ROWS, deferred(&mut owner), |i| { owner[cell[i]] = i * 3u32 + 7u32; });
                b.flush(&owner);
                let a = gpu_task!(CELLS, |k| -> u32 { owner[k] + src[k] });
                let c = gpu_task!(CELLS, |k| -> u32 { owner[k] * src[k] });
                Deferred { cell, src, owner, a, c }
            })
        }
    };
}

type CpuBuild = fn(&Arc<CpuDevice>) -> Result<(Batch<CpuDevice>, Deferred), Error>;
type GpuBuild = fn(&Arc<HeadlessDevice>) -> Result<(Batch<HeadlessDevice>, Deferred), Error>;

mod auto_deferred {
    use super::*;
    define_deferred!(auto, plain_cpu, flush_cpu, CpuDevice);
    define_deferred!(auto, plain_gpu, flush_gpu, HeadlessDevice);
}

mod off_deferred {
    use super::*;
    define_deferred!(off, plain_cpu, flush_cpu, CpuDevice);
    define_deferred!(off, plain_gpu, flush_gpu, HeadlessDevice);
}

/// Three frames: the places written, and the pair's results and the target against the sequential loop.
fn check_deferred<D: BatchDevice>(batch: &mut Batch<D>, h: &Deferred)
where
    D::Buffer<u32>: 'static,
{
    let mut model = vec![0_u32; CELLS as usize];
    for seed in 0..3_u32 {
        let place: Vec<u32> = (0..ROWS)
            .map(|i| (i.wrapping_add(seed * 7919).wrapping_mul(2_654_435_761) ^ (i >> 5)) % CELLS)
            .collect();
        let src: Vec<u32> = (0..CELLS).map(|k| (k * 7 + seed + 1) % 1000).collect();
        for (i, &at) in place.iter().enumerate() {
            model[at as usize] = u32::try_from(i).unwrap() * 3 + 7;
        }
        let (a, c, owner) = block_on(async {
            let mut run = batch.begin().await?;
            run.write(&h.cell, &place)?;
            run.write(&h.src, &src)?;
            let (a, c, owner) = (run.ticket(&h.a)?, run.ticket(&h.c)?, run.ticket(&h.owner)?);
            let _submitted = run.submit()?;
            Ok::<_, Error>((a.await?, c.await?, owner.await?))
        })
        .unwrap();
        let want_a: Vec<u32> = model.iter().zip(&src).map(|(m, s)| m + s).collect();
        let want_c: Vec<u32> = model.iter().zip(&src).map(|(m, s)| m * s).collect();
        assert!(a == want_a, "a, frame {seed}");
        assert!(c == want_c, "c, frame {seed}");
        assert!(owner == model, "the target, frame {seed}");
    }
}

/// The number of records a batch holds, as its `Debug` text gives it (`Batch { name: .., stages: N, .. }`).
fn records<D: BatchDevice>(batch: &Batch<D>) -> usize {
    let text = format!("{batch:?}");
    let (_, rest) = text.split_once("stages: ").expect("a stages field");
    rest.split(|c: char| !c.is_ascii_digit())
        .next()
        .and_then(|digits| digits.parse().ok())
        .unwrap_or_else(|| panic!("{text}"))
}

#[test]
fn twin_a_deferred_target_read_by_an_auto_pair_reports_the_places_of_the_stages_as_written() {
    let builds: [(CpuBuild, CpuBuild); 2] = [
        (auto_deferred::plain_cpu, off_deferred::plain_cpu),
        (auto_deferred::flush_cpu, off_deferred::flush_cpu),
    ];
    for (guarded, off) in builds {
        for (device, fuses) in [(CpuDevice::new(), false), (CpuDevice::new().fusing(), true)] {
            let (mut guarded, gh) = guarded(&Arc::new(device)).unwrap();
            let (mut off, oh) = off(&Arc::new(CpuDevice::new())).unwrap();
            check_deferred(&mut guarded, &gh);
            check_deferred(&mut off, &oh);
            assert_eq!(guarded.stages(), off.stages());
            assert_eq!(guarded.report(), off.report());
            // The default twin runs the stages as written; the twin that fuses runs the one fused stage (a bound of 0
            // marks it and records no alternate). Either way the places are named by the stages as written.
            assert_eq!(guarded.deferred(), off.deferred(), "fuses: {fuses}");
            // The records: a bound of 0 queues no alternate, so the twin that fuses holds the one fused stage in place of
            // the two stages as written (one record fewer than `fuse(off);`, never one more), and the default twin holds
            // the stages as written, as `fuse(off);` does.
            let written = records(&off);
            assert_eq!(
                records(&guarded),
                written - usize::from(fuses),
                "fuses: {fuses}, off: {off:?}, guarded: {guarded:?}"
            );
        }
    }
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_a_deferred_target_read_by_a_guarded_pair_reports_the_places_of_the_stages_as_written() {
    // The pair has 5000 rows: a bound of 1000 groups it in every frame, a bound of 1 000 000 never does. Either way the
    // places the batch reports are `fuse(off);`'s (the fourth filter of `Batch::deferred()`), and the results are exact.
    for rows in [1000_u64, 1_000_000] {
        let device = device_bound(rows);
        let builds: [(GpuBuild, GpuBuild); 2] = [
            (auto_deferred::plain_gpu, off_deferred::plain_gpu),
            (auto_deferred::flush_gpu, off_deferred::flush_gpu),
        ];
        for (guarded, off) in builds {
            let (mut guarded, gh) = guarded(&device).unwrap();
            let (mut off, oh) = off(&device).unwrap();
            // The pair is the record a frame takes at 5000 rows when the bound is 1000, and the two stages otherwise.
            let names = guarded.pass_names();
            assert_eq!(
                names.iter().any(|name| name == "a+c"),
                rows <= u64::from(CELLS),
                "{names:?} at bound {rows}"
            );
            check_deferred(&mut guarded, &gh);
            check_deferred(&mut off, &oh);
            assert_eq!(guarded.stages(), off.stages(), "bound {rows}");
            assert_eq!(guarded.report(), off.report(), "bound {rows}");
            assert_eq!(guarded.deferred(), off.deferred(), "bound {rows}");
            let places = &guarded.deferred()[0].places;
            assert!(
                places.iter().all(|place| place.ends_with("before a")),
                "{places:?}"
            );
            let twin = Arc::new(CpuDevice::new());
            let (mut cpu, ch) = auto_deferred::plain_cpu(&twin).unwrap();
            check_deferred(&mut cpu, &ch);
        }
    }
}

// ---- the GPU ----

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_a_guarded_pair_is_two_passes_below_the_bound_and_one_at_and_above_it() {
    let device = device_bound(u64::from(BOUND));
    let (mut guarded, gh) = auto_gpu(&device, FrameTiming::Passes).unwrap();
    let (mut off, oh) = off_gpu(&device, FrameTiming::Off).unwrap();
    let twin = Arc::new(CpuDevice::new());
    let (mut cpu, ch) = off_cpu(&twin, FrameTiming::Off).unwrap();
    // The batch holds three records of the pair, and describes two stages, at the size it was sealed at and after every frame.
    assert_described_as_written(&guarded, &off);
    for (number, &n) in SIZES.iter().enumerate() {
        let number = u32::try_from(number).unwrap();
        let (guarded_before, off_before) = (guarded.extent_records(), off.extent_records());
        let got = frame(&mut guarded, &gh, n, number);
        assert!(got == model(n, number), "{n} rows: against the model");
        assert!(
            got == frame(&mut off, &oh, n, number),
            "{n} rows: against the block written fuse(off);"
        );
        if number == 1 {
            // A `set` of the size records the extent record of every record that depends on it, the two stages as written
            // beside the fused one whether or not the frame runs them (A4): four against `fuse(off);`'s three.
            assert_eq!(guarded.extent_records() - guarded_before, 4, "{n} rows");
            assert_eq!(off.extent_records() - off_before, 3, "{n} rows");
        }
        assert!(
            got == frame(&mut cpu, &ch, n, number),
            "{n} rows: against the twin"
        );
        assert_described_as_written(&guarded, &off);
        assert_eq!(guarded.pass_names(), expected(n, BOUND), "{n} rows");
    }
    // The passes a timed frame records, by the frame's own rows (the pass names of the timing, not the description).
    let Some(_) = guarded.frame_timing() else {
        no_timestamps("the pass names were not checked");
        return;
    };
    for &n in &SIZES {
        assert_eq!(
            timed_names(&mut guarded, &gh, n).expect("timestamps"),
            expected(n, BOUND),
            "{n} rows"
        );
    }
}

/// Frames of `sizes` rows with two in flight: each is submitted before the one before it is read, and counts one GUST
/// submission from the call to `submit` to its return. The second value is the GUST submissions of each frame from before
/// `begin` to after `submit`, so that the `set` (which prepares the stages again, split launches included) is in the count.
fn in_flight_frames(
    device: &HeadlessDevice,
    batch: &mut Batch<HeadlessDevice>,
    h: &Handles,
    sizes: &[u32],
) -> (Vec<Out>, Vec<u64>) {
    block_on(async {
        let mut done = Vec::new();
        let mut counts = Vec::new();
        let mut pending = VecDeque::new();
        for (number, &n) in sizes.iter().enumerate() {
            let (x, y) = inputs(n, u32::try_from(number).unwrap());
            let first = device.gust_submissions();
            let mut run = batch.begin().await?;
            run.set(&h.size, n)?;
            run.write(&h.x, &x)?;
            run.write(&h.y, &y)?;
            let tickets = (run.ticket(&h.a)?, run.ticket(&h.c)?, run.ticket(&h.d)?);
            let before = device.gust_submissions();
            let _submitted = run.submit()?;
            assert_eq!(
                device.gust_submissions() - before,
                1,
                "frame {number} at {n} rows is one submission"
            );
            counts.push(device.gust_submissions() - first);
            pending.push_back(tickets);
            if pending.len() == 2 {
                let (a, c, d) = pending.pop_front().expect("two pending");
                done.push((a.await?, c.await?, d.await?));
            }
        }
        while let Some((a, c, d)) = pending.pop_front() {
            done.push((a.await?, c.await?, d.await?));
        }
        Ok::<_, Error>((done, counts))
    })
    .unwrap()
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_a_set_across_the_bound_up_and_down_with_two_frames_in_flight_is_exact_and_one_submission() {
    let device = device_bound(u64::from(BOUND));
    let (mut guarded, gh) = auto_gpu2(&device, FrameTiming::Off).unwrap();
    // The block written `fuse(off);` runs on a device of its own: the pool of buffers a device keeps decides how many
    // zeroing submissions a resize costs, so two batches on one device would count by their order, not by their form.
    let plain_device = device_bound(u64::from(BOUND));
    let (mut off, oh) = off_gpu2(&plain_device, FrameTiming::Off).unwrap();
    // Up across the bound, down across it, up to it, one under it, up, down: sizes of `SIZES`, twice over.
    let sizes: Vec<u32> = SIZES.iter().chain(SIZES.iter()).copied().collect();
    let (got, got_counts) = in_flight_frames(&device, &mut guarded, &gh, &sizes);
    let (plain, plain_counts) = in_flight_frames(&plain_device, &mut off, &oh, &sizes);
    assert_eq!(got.len(), sizes.len());
    // Preparing the stages again after a `set` submits nothing (A2): every frame, the ones that cross the bound included,
    // costs the submissions of the same frame of the block written `fuse(off);` on a fresh device.
    assert_eq!(
        got_counts, plain_counts,
        "submissions per frame, set included"
    );
    for (number, &n) in sizes.iter().enumerate() {
        let number_of = u32::try_from(number).unwrap();
        assert!(
            got[number] == model(n, number_of),
            "frame {number} at {n} rows: against the model"
        );
        assert!(got[number] == plain[number], "frame {number} at {n} rows");
    }
    assert_described_as_written(&guarded, &off);
    // Two frames written, one on each side of the bound, and both read afterwards.
    assert_eq!(
        guarded.pass_names(),
        expected(*sizes.last().unwrap(), BOUND)
    );
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_tickets_and_views_of_a_guarded_pair_read_the_right_frame_across_a_crossing() {
    let device = device_bound(u64::from(BOUND));
    let (mut batch, h) = auto_gpu(&device, FrameTiming::Off).unwrap();
    let generation = batch.generation();
    let mut moved = generation;
    for (number, &n) in [LEN, 6000, LEN, 6000, 5000].iter().enumerate() {
        let number = u32::try_from(number).unwrap();
        let want = model(n, number);
        let got = frame(&mut batch, &h, n, number);
        assert!(got == want, "ticket, frame {number} at {n} rows");
        // A view of each result taken after the frame reads that frame, on either side of the bound.
        let (view_a, view_c, view_d) = (
            batch.view(&h.a).unwrap(),
            batch.view(&h.c).unwrap(),
            batch.view(&h.d).unwrap(),
        );
        for (view, want, name) in [
            (&view_a, &want.0, "a"),
            (&view_c, &want.1, "c"),
            (&view_d, &want.2, "d"),
        ] {
            assert_eq!(view.len(), n as usize, "{name} view at {n} rows");
            let read = device.read_typed_buffer(view.buffer()).unwrap();
            assert!(read == *want, "view of {name}, frame {number} at {n} rows");
        }
        // A resize moves the generation, and a crossing is a resize like any other: every frame after the first changes the
        // rows.
        if number > 0 {
            assert!(
                batch.generation() > moved,
                "frame {number} at {n} rows resized"
            );
        }
        moved = batch.generation();
    }
    assert!(moved > generation, "the resizes moved the generation");
}

fn caller_encoder(device: &HeadlessDevice) -> wgpu::CommandEncoder {
    device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default())
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_encode_across_the_bound_and_a_dropped_encoded_frame_leave_the_choice_to_the_extents() {
    let device = device_bound(u64::from(BOUND));
    let (mut batch, h) = auto_gpu(&device, FrameTiming::Passes).unwrap();
    // A frame recorded into the caller's encoder, up across the bound, then down across it: the batch's choice follows.
    for (number, &n) in [LEN, 6000, 900, 8000].iter().enumerate() {
        let number = u32::try_from(number).unwrap();
        let (x, y) = inputs(n, number);
        let mut encoder = caller_encoder(&device);
        let mut run = block_on(batch.begin()).unwrap();
        run.set(&h.size, n).unwrap();
        run.write(&h.x, &x).unwrap();
        run.write(&h.y, &y).unwrap();
        let (a, c, d) = (
            run.ticket(&h.a).unwrap(),
            run.ticket(&h.c).unwrap(),
            run.ticket(&h.d).unwrap(),
        );
        let before = device.gust_submissions();
        let encoded = run.encode(&mut encoder).unwrap();
        let index = device.wgpu_queue().submit([encoder.finish()]);
        let _submitted = encoded.submitted(&index);
        assert_eq!(device.gust_submissions(), before, "GUST made no submission");
        let got = block_on(async { Ok::<_, Error>((a.await?, c.await?, d.await?)) }).unwrap();
        assert!(got == model(n, number), "encoded frame at {n} rows");
        assert_eq!(batch.pass_names(), expected(n, BOUND), "{n} rows");
    }
    // A frame encoded and dropped: `encode` made its resize the batch's (the extents, buffers and the parameter that gives
    // them, whether or not the encoder runs or the `Encoded` is reported; `FrameRun::encode` commits it with its
    // `self.commit()`, as it did before `fuse(auto);`), so the next frame, which sets nothing, follows
    // the batch's extents: 900 rows, below the bound, the pair as written. The choice is the frame's own rows, never a
    // state of the dropped frame.
    let mut encoder = caller_encoder(&device);
    let mut run = block_on(batch.begin()).unwrap();
    run.set(&h.size, 900).unwrap();
    let encoded = run.encode(&mut encoder).unwrap();
    drop(encoded);
    drop(encoder);
    assert_eq!(
        batch.pass_names(),
        expected(900, BOUND),
        "the batch's extents are the dropped frame's"
    );
    let n = 900;
    let (x, y) = inputs(n, 9);
    let got = block_on(async {
        let mut run = batch.begin().await?;
        run.write(&h.x, &x)?;
        run.write(&h.y, &y)?;
        let (a, c, d) = (run.ticket(&h.a)?, run.ticket(&h.c)?, run.ticket(&h.d)?);
        let _submitted = run.submit()?;
        Ok::<_, Error>((a.await?, c.await?, d.await?))
    })
    .unwrap();
    assert!(got == model(n, 9), "the frame after the dropped one");
    assert_eq!(batch.pass_names(), expected(n, BOUND));
    if batch.frame_timing().is_some() {
        assert_eq!(
            timed_names(&mut batch, &h, n).expect("timestamps"),
            expected(n, BOUND),
            "the passes the next frame recorded"
        );
    } else {
        no_timestamps("the pass names were not checked");
    }
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_frame_timing_names_follow_the_frame_at_level_passes_and_level_frame_times_both_forms() {
    let device = device_bound(u64::from(BOUND));
    // Level `Passes`: the names change between two frames of one batch when a `set` crosses the bound.
    let (mut passes, ph) = auto_gpu(&device, FrameTiming::Passes).unwrap();
    // Level `Frame`: the span only (no entry per pass, so no name to follow); a batch with alternates opens its timing
    // objects and the span of a frame resolves, nonzero, on both sides of the bound.
    let (mut span, sh) = auto_gpu(&device, FrameTiming::Frame).unwrap();
    let Some(info) = passes.frame_timing() else {
        no_timestamps("the pass names were not checked");
        return;
    };
    println!("timing: {info:?}");
    for &n in &[LEN, 6000, 6000, 900, 7000] {
        let names = timed_names(&mut passes, &ph, n).expect("timestamps");
        assert_eq!(names, expected(n, BOUND), "{n} rows at level Passes");
        let framed = timed_names(&mut span, &sh, n).expect("timestamps");
        assert!(
            framed.is_empty(),
            "level Frame has the span and no entry per pass: {framed:?}"
        );
        let spent = timed_span(&mut span, &sh, n).expect("timestamps");
        assert!(
            !spent.is_zero(),
            "the span of a frame at level Frame resolves, at {n} rows"
        );
    }
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_auto_on_a_device_the_fused_kernel_does_not_fit_runs_the_members() {
    // The members bind three buffers each; the fused kernel binds four. On a device with three, `auto` is `off` at every
    // size, as `on` is; on a device with four the bound decides.
    let narrow = device_with(3, u64::from(BOUND));
    let (mut batch, h) = auto_gpu(&narrow, FrameTiming::Passes).unwrap();
    for (number, &n) in SIZES.iter().enumerate() {
        let number = u32::try_from(number).unwrap();
        assert!(
            frame(&mut batch, &h, n, number) == model(n, number),
            "narrow device at {n} rows"
        );
        assert_eq!(batch.pass_names(), ["a", "c", "d"], "{n} rows");
    }
    match timed_names(&mut batch, &h, 7000) {
        Some(names) => assert_eq!(names, ["a", "c", "d"], "the members, not the fused kernel"),
        None => no_timestamps("the members' pass names were not checked"),
    }
    let roomy = device_with(4, u64::from(BOUND));
    let (mut batch, h) = auto_gpu(&roomy, FrameTiming::Passes).unwrap();
    for (number, &n) in SIZES.iter().enumerate() {
        let number = u32::try_from(number).unwrap();
        assert!(
            frame(&mut batch, &h, n, number) == model(n, number),
            "roomy device at {n} rows"
        );
        assert_eq!(batch.pass_names(), expected(n, BOUND), "{n} rows");
    }
}

/// One frame of `n` rows as `frame` runs it, with the GUST submissions it made from before `begin` to after `submit`
/// (the `set` and the preparation of the stages again are in the count).
fn counted_frame(
    device: &HeadlessDevice,
    batch: &mut Batch<HeadlessDevice>,
    h: &Handles,
    n: u32,
    number: u32,
) -> (Out, u64) {
    let (x, y) = inputs(n, number);
    block_on(async {
        let before = device.gust_submissions();
        let mut run = batch.begin().await?;
        run.set(&h.size, n)?;
        run.write(&h.x, &x)?;
        run.write(&h.y, &y)?;
        let (a, c, d) = (run.ticket(&h.a)?, run.ticket(&h.c)?, run.ticket(&h.d)?);
        let _submitted = run.submit()?;
        let spent = device.gust_submissions() - before;
        Ok::<_, Error>(((a.await?, c.await?, d.await?), spent))
    })
    .unwrap()
}

/// The device's own bound (2^22 rows): the sizes on each side of it, and 2^24, which takes the split launch: 2^24 rows at
/// 256 per workgroup is 65536 workgroups, one past the per-dimension limit of 65535, where 2^22 is 16384 and runs whole.
/// One frame of 2^24 rows runs in each state (the fused kernel, the members) and one is timed; each is compared with the
/// block written `fuse(off);` for its results and its submissions. The wall time of the test is printed.
#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_the_real_bound_groups_at_2_pow_22_whole_and_at_2_pow_24_split_and_not_below_it() {
    const REAL: u32 = 1 << 22;
    let started = std::time::Instant::now();
    let device = Arc::new(HeadlessDevice::new().expect("a GPU adapter is required"));
    println!("guarded adapter: {}", device.adapter_info().name);
    let limit = u64::from(device.limits().max_compute_workgroups_per_dimension);
    assert!(
        u64::from(REAL) / 256 <= limit && (u64::from(REAL) << 2) / 256 > limit,
        "2^22 rows is one launch and 2^24 a split launch on this adapter (limit {limit})"
    );
    let split = REAL << 2;
    let sizes = [LEN, REAL - 1, REAL, split];
    // The submissions of each frame, from before `begin` to after `submit`, of the three runs of `sizes`; each on a device
    // of its own (a device's pool of buffers decides what a resize costs, so one device would count by order).
    let mut fused_counts = Vec::new();
    {
        let (mut batch, h) = auto_gpu(&device, FrameTiming::Passes).unwrap();
        for (number, &n) in sizes.iter().enumerate() {
            let number = u32::try_from(number).unwrap();
            let (got, spent) = counted_frame(&device, &mut batch, &h, n, number);
            assert!(got == model(n, number), "{n} rows at the real bound");
            assert_eq!(batch.pass_names(), expected(n, REAL), "{n} rows");
            fused_counts.push(spent);
        }
        if batch.frame_timing().is_some() {
            for n in [REAL - 1, REAL, split] {
                assert_eq!(
                    timed_names(&mut batch, &h, n).expect("timestamps"),
                    expected(n, REAL),
                    "{n} rows"
                );
            }
        } else {
            no_timestamps("the pass names were not checked");
        }
    }
    // The same split size with the pair as written: a bound above it keeps the members, each launched in pieces.
    let mut members_counts = Vec::new();
    {
        let above = device_bound(u64::from(REAL) << 3);
        let (mut members, mh) = auto_gpu(&above, FrameTiming::Passes).unwrap();
        for (number, &n) in sizes.iter().enumerate() {
            let number = u32::try_from(number).unwrap();
            let (got, spent) = counted_frame(&above, &mut members, &mh, n, number);
            assert!(got == model(n, number), "{n} rows, the stages as written");
            assert_eq!(members.pass_names(), ["a", "c", "d"], "{n} rows");
            members_counts.push(spent);
        }
    }
    // The block written `fuse(off);` over the same sizes: preparing a split stage submits nothing (A2), so neither guarded
    // state costs a submission more in any frame, the 2^24 one included.
    let mut off_counts = Vec::new();
    {
        let plain = device_bound(u64::from(REAL));
        let (mut off, oh) = off_gpu(&plain, FrameTiming::Off).unwrap();
        for (number, &n) in sizes.iter().enumerate() {
            let number = u32::try_from(number).unwrap();
            let (got, spent) = counted_frame(&plain, &mut off, &oh, n, number);
            assert!(got == model(n, number), "{n} rows as fuse(off)");
            off_counts.push(spent);
        }
    }
    assert_eq!(fused_counts, off_counts, "submissions per frame, fused");
    assert_eq!(members_counts, off_counts, "submissions per frame, members");
    println!(
        "wall time of the 2^24 test: {:.1} s",
        started.elapsed().as_secs_f64()
    );
}
