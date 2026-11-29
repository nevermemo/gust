//! Deferred writes at a computed place (m14.defer1a, checkpoint C1): `b.deferred::<T, LastWriter>(n)` declares a target
//! that a stage with `deferred(&mut owner)` writes at places its rows compute, several rows to one place. The writer is a
//! kernel GUST generates (`val[row] = v` and `atomic_max` of `row + 1` on a hidden `win`); a sync, which the builder places
//! when the block is sealed, merges the winner of each cell before the first stage that touches the target after a writer,
//! in the same frame or, when no stage follows, in the next. The meaning is the sequential loop: the stores take effect in
//! the order frame, stage, row, so the last row to store at a place wins.
//!
//! Every test compares three things: the host model (a plain loop below), the CPU twin and the GPU. The `twin_` tests run
//! on the twin; the `gpu_` ones are `#[ignore]`d like the example's other GPU tests, print the adapter and run in full
//! verification on the adapter the environment selects. C1 covers what needs no work in the frame: a same-frame target
//! (a reader or `b.flush` after the writer) and a carried target read by a reader that stands before the writer.

#![allow(clippy::let_unit_value, clippy::needless_range_loop)]

use std::sync::Arc;

use batch_basics::app::block_on;
use gust::batch::{
    Batch, BatchDevice, CountedLaunch, D1, Error, FrameTiming, LastWriter, Stage,
    set_counted_launch,
};
use gust::cpu::CpuDevice;
use gust::{gpu_batch, gpu_task};
use gust_wgpu::HeadlessDevice;

fn private_device() -> Arc<HeadlessDevice> {
    let device = Arc::new(HeadlessDevice::new().unwrap_or_else(|error| {
        panic!("a GPU adapter is required; this test must not silently skip: {error}")
    }));
    println!("adapter: {}", device.adapter_info().name);
    device
}

/// A place below `cells` for row `i` of frame `seed`: a hash of the row, so that places repeat in no pattern.
fn place_of(i: u32, cells: u32, seed: u32) -> u32 {
    ((i.wrapping_add(seed.wrapping_mul(7919))).wrapping_mul(2_654_435_761) ^ (i >> 5)) % cells
}

fn places(rows: u32, cells: u32, seed: u32) -> Vec<u32> {
    (0..rows).map(|i| place_of(i, cells, seed)).collect()
}

/// The sequential loop: the writer's body stores `i * 3 + 7` at `place[i]`, a value that is neither the row number nor the
/// mark `i + 1` the GPU keeps (so a sync that wrote the mark instead of the row's value would fail every comparison).
/// Stores take effect in row order, so the last row wins.
fn host_loop(target: &mut [u32], place: &[u32]) {
    for (i, &at) in place.iter().enumerate() {
        target[at as usize] = u32::try_from(i).unwrap() * 3 + 7;
    }
}

#[derive(Clone, Copy)]
struct Handles {
    cell: Stage<u32, D1>,
    owner: Stage<u32, D1>,
    seen: Stage<u32, D1>,
}

/// Writer, then a reader: the target is merged inside the frame, before the reader.
macro_rules! define_same {
    ($build:ident, $device:ty) => {
        fn $build(
            device: &Arc<$device>,
            rows: u32,
            cells: u32,
        ) -> Result<(Batch<$device>, Handles), Error> {
            gpu_batch!("deferred_same", on(device); in_flight(1); |b| {
                let cell = b.input::<u32>(rows);
                let owner = b.deferred::<u32, LastWriter>(cells);
                let _w = gpu_task!(rows, deferred(&mut owner), |i| { owner[cell[i]] = i * 3u32 + 7u32; });
                let seen = gpu_task!(cells, |k| -> u32 { owner[k] });
                Handles { cell, owner, seen }
            })
        }
    };
}

/// Writer, then `b.flush` and nothing that reads: the target is merged at the flush, in every frame.
macro_rules! define_flush {
    ($build:ident, $device:ty) => {
        fn $build(
            device: &Arc<$device>,
            rows: u32,
            cells: u32,
        ) -> Result<(Batch<$device>, Handles), Error> {
            gpu_batch!("deferred_flush", on(device); in_flight(1); |b| {
                let cell = b.input::<u32>(rows);
                let owner = b.deferred::<u32, LastWriter>(cells);
                let seen = b.input::<u32>(1u32);
                let _w = gpu_task!(rows, deferred(&mut owner), |i| { owner[cell[i]] = i * 3u32 + 7u32; });
                b.flush(&owner);
                Handles { cell, owner, seen }
            })
        }
    };
}

/// A reader before the writer: the target is carried, and a frame's reader sees the writes of the frame before.
macro_rules! define_carried {
    ($build:ident, $device:ty) => {
        fn $build(
            device: &Arc<$device>,
            rows: u32,
            cells: u32,
        ) -> Result<(Batch<$device>, Handles), Error> {
            gpu_batch!("deferred_carried", on(device); in_flight(1); |b| {
                let cell = b.input::<u32>(rows);
                let owner = b.deferred::<u32, LastWriter>(cells);
                let seen = gpu_task!(cells, |k| -> u32 { owner[k] });
                let _w = gpu_task!(rows, deferred(&mut owner), |i| { owner[cell[i]] = i * 3u32 + 7u32; });
                Handles { cell, owner, seen }
            })
        }
    };
}

define_same!(same_cpu, CpuDevice);
define_same!(same_gpu, HeadlessDevice);
define_flush!(flush_cpu, CpuDevice);
define_flush!(flush_gpu, HeadlessDevice);
define_carried!(carried_cpu, CpuDevice);
define_carried!(carried_gpu, HeadlessDevice);

/// One frame: the places written, the reader's result (when the block has one) and the target read back.
fn frame<D: BatchDevice>(
    batch: &mut Batch<D>,
    h: &Handles,
    place: &[u32],
    read_owner: bool,
    read_seen: bool,
) -> (Vec<u32>, Vec<u32>) {
    block_on(async {
        let mut frame = batch.begin().await?;
        frame.write(&h.cell, place)?;
        let seen = if read_seen {
            Some(frame.ticket(&h.seen)?)
        } else {
            None
        };
        let owner = if read_owner {
            Some(frame.ticket(&h.owner)?)
        } else {
            None
        };
        let _submitted = frame.submit()?;
        let seen = match seen {
            Some(ticket) => ticket.await?,
            None => Vec::new(),
        };
        let owner = match owner {
            Some(ticket) => ticket.await?,
            None => Vec::new(),
        };
        Ok::<_, Error>((seen, owner))
    })
    .unwrap()
}

/// The shapes of the cases: rows and cells, from one cell to more cells than rows, and rows past a workgroup.
const CASES: [(u32, u32); 5] = [(1000, 1), (1000, 7), (5000, 4096), (300, 5000), (1, 3)];

/// Same-frame: the reader after the writer sees this frame's writes; the target holds them too, and a cell no frame
/// wrote keeps its bytes (zero).
fn check_same<D: BatchDevice>(mut batch: Batch<D>, h: &Handles, rows: u32, cells: u32) {
    let mut model = vec![0_u32; cells as usize];
    for seed in 0..3 {
        let place = places(rows, cells, seed);
        host_loop(&mut model, &place);
        let (seen, owner) = frame(&mut batch, h, &place, true, true);
        assert_eq!(
            seen, model,
            "reader, frame {seed}, {rows} rows over {cells} cells"
        );
        assert_eq!(
            owner, model,
            "target, frame {seed}, {rows} rows over {cells} cells"
        );
    }
}

/// `b.flush` after the writer: the target is merged when the frame ends.
fn check_flush<D: BatchDevice>(mut batch: Batch<D>, h: &Handles, rows: u32, cells: u32) {
    let mut model = vec![0_u32; cells as usize];
    for seed in 0..3 {
        let place = places(rows, cells, seed);
        host_loop(&mut model, &place);
        let (_, owner) = frame(&mut batch, h, &place, true, false);
        assert_eq!(
            owner, model,
            "flushed target, frame {seed}, {rows} rows over {cells} cells"
        );
    }
}

/// Carried: frame `f`'s reader sees exactly the writes of frame `f - 1`; frame 0 sees the initial bytes (zero).
fn check_carried<D: BatchDevice>(mut batch: Batch<D>, h: &Handles, rows: u32, cells: u32) {
    let mut model = vec![0_u32; cells as usize];
    for seed in 0..4 {
        let place = places(rows, cells, seed);
        let (seen, _) = frame(&mut batch, h, &place, false, true);
        assert_eq!(
            seen, model,
            "reader, frame {seed}, {rows} rows over {cells} cells"
        );
        host_loop(&mut model, &place);
    }
}

#[test]
fn twin_same_frame_reader_sees_the_last_row() {
    let device = Arc::new(CpuDevice::new());
    for (rows, cells) in CASES {
        let (batch, h) = same_cpu(&device, rows, cells).unwrap();
        check_same(batch, &h, rows, cells);
    }
}

#[test]
fn twin_flush_merges_before_the_frame_ends() {
    let device = Arc::new(CpuDevice::new());
    for (rows, cells) in CASES {
        let (batch, h) = flush_cpu(&device, rows, cells).unwrap();
        check_flush(batch, &h, rows, cells);
    }
}

#[test]
fn twin_carried_reader_sees_the_frame_before() {
    let device = Arc::new(CpuDevice::new());
    for (rows, cells) in CASES {
        let (batch, h) = carried_cpu(&device, rows, cells).unwrap();
        check_carried(batch, &h, rows, cells);
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_same_frame_reader_sees_the_last_row() {
    let device = private_device();
    for (rows, cells) in CASES {
        let (batch, h) = same_gpu(&device, rows, cells).unwrap();
        check_same(batch, &h, rows, cells);
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_flush_merges_before_the_frame_ends() {
    let device = private_device();
    for (rows, cells) in CASES {
        let (batch, h) = flush_gpu(&device, rows, cells).unwrap();
        check_flush(batch, &h, rows, cells);
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_carried_reader_sees_the_frame_before() {
    let device = private_device();
    for (rows, cells) in CASES {
        let (batch, h) = carried_gpu(&device, rows, cells).unwrap();
        check_carried(batch, &h, rows, cells);
    }
}

// ---- more shapes: two writers of one target, two targets, a float target, a counted writer, sibling fusion ----

#[derive(Clone, Copy)]
struct Wide {
    cell: Stage<u32, D1>,
    other: Stage<u32, D1>,
    live: Stage<u32, D1>,
    seen: Stage<u32, D1>,
    seen_f: Stage<f32, D1>,
    owner: Stage<u32, D1>,
}

macro_rules! define_wide {
    ($build:ident, $device:ty) => {
        fn $build(
            device: &Arc<$device>,
            rows: u32,
            cells: u32,
        ) -> Result<(Batch<$device>, Wide), Error> {
            gpu_batch!("deferred_wide", on(device); in_flight(1); |b| {
                let cell = b.input::<u32>(rows);
                let other = b.input::<u32>(rows);
                let live = b.input::<u32>(1u32);
                // Two writers of one target: the second one's sync merges the first one's writes before it runs.
                let owner = b.deferred::<u32, LastWriter>(cells);
                let _first = gpu_task!(rows, deferred(&mut owner), |i| { owner[cell[i]] = i * 3u32 + 7u32; });
                let _second = gpu_task!(count(live); rows, deferred(&mut owner), |i| {
                    owner[other[i]] = i + 100_000u32;
                });
                // A second target with a float element, read beside the first.
                let weight = b.deferred::<f32, LastWriter>(cells);
                let _wf = gpu_task!(rows, deferred(&mut weight), |i| {
                    weight[other[i]] = (i + 1u32) as f32 * 0.5;
                });
                let seen = gpu_task!(cells, |k| -> u32 { owner[k] });
                let seen_f = gpu_task!(cells, |k| -> f32 { weight[k] });
                Wide { cell, other, live, seen, seen_f, owner }
            })
        }
    };
}

define_wide!(wide_cpu, CpuDevice);
define_wide!(wide_gpu, HeadlessDevice);

fn check_wide<D: BatchDevice>(mut batch: Batch<D>, h: &Wide, rows: u32, cells: u32)
where
    D::Buffer<f32>: 'static,
{
    let mut model = vec![0_u32; cells as usize];
    let mut model_f = vec![0.0_f32; cells as usize];
    for seed in 0..3 {
        let place = places(rows, cells, seed);
        let other = places(rows, cells, seed + 50);
        // The counted writer runs over the first `live` rows only: 0 rows, one row, half, all.
        let live = [0_u32, 1, rows / 2, rows][seed as usize % 4].min(rows);
        host_loop(&mut model, &place);
        for i in 0..live as usize {
            model[other[i] as usize] = u32::try_from(i).unwrap() + 100_000;
        }
        for (i, &at) in other.iter().enumerate() {
            model_f[at as usize] = (u32::try_from(i).unwrap() + 1) as f32 * 0.5;
        }
        let (seen, seen_f, owner) = block_on(async {
            let mut frame = batch.begin().await?;
            frame.write(&h.cell, &place)?;
            frame.write(&h.other, &other)?;
            frame.write(&h.live, &[live])?;
            let seen = frame.ticket(&h.seen)?;
            let seen_f = frame.ticket(&h.seen_f)?;
            let owner = frame.ticket(&h.owner)?;
            let _submitted = frame.submit()?;
            Ok::<_, Error>((seen.await?, seen_f.await?, owner.await?))
        })
        .unwrap();
        assert_eq!(seen, model, "u32 reader, frame {seed}, live {live}");
        assert_eq!(owner, model, "u32 target, frame {seed}, live {live}");
        assert_eq!(
            seen_f.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            model_f.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "f32 reader, frame {seed}"
        );
    }
}

#[test]
fn twin_two_writers_two_targets_a_float_and_a_counted_writer() {
    let device = Arc::new(CpuDevice::new());
    for (rows, cells) in [(1000, 7), (5000, 4096), (64, 64)] {
        let (batch, h) = wide_cpu(&device, rows, cells).unwrap();
        check_wide(batch, &h, rows, cells);
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_two_writers_two_targets_a_float_and_a_counted_writer() {
    let device = private_device();
    // The counted writer under both counted launches (D277).
    for launch in [CountedLaunch::Indirect, CountedLaunch::Bounded] {
        set_counted_launch(Some(launch));
        for (rows, cells) in [(1000, 7), (5000, 4096), (64, 64)] {
            let (batch, h) = wide_gpu(&device, rows, cells).unwrap();
            check_wide(batch, &h, rows, cells);
        }
    }
    set_counted_launch(None);
}

/// Sibling fusion opted in over a batch with a deferred target: the two readers before the writer are one fused stage, the
/// writer and the syncs are never members, and the results are the same.
macro_rules! define_fused {
    ($build:ident, $device:ty) => {
        fn $build(
            device: &Arc<$device>,
            rows: u32,
            cells: u32,
        ) -> Result<(Batch<$device>, Handles), Error> {
            gpu_batch!("deferred_fused", on(device); fuse(on); in_flight(1); |b| {
                let cell = b.input::<u32>(rows);
                let src = b.input::<u32>(cells);
                let owner = b.deferred::<u32, LastWriter>(cells);
                let _a = gpu_task!(cells, |k| -> u32 { src[k] + 1u32 });
                let _c = gpu_task!(cells, |k| -> u32 { src[k] + 2u32 });
                let _w = gpu_task!(rows, deferred(&mut owner), |i| { owner[cell[i]] = i * 3u32 + 7u32; });
                let seen = gpu_task!(cells, |k| -> u32 { owner[k] });
                Handles { cell, owner, seen }
            })
        }
    };
}

define_fused!(fused_cpu, CpuDevice);
define_fused!(fused_gpu, HeadlessDevice);

#[test]
fn twin_sibling_fusion_never_takes_a_writer_or_a_sync() {
    let device = Arc::new(CpuDevice::new());
    let (batch, h) = fused_cpu(&device, 1000, 7).unwrap();
    let names = batch.pass_names();
    assert!(
        names
            .iter()
            .all(|name| !name.contains("flush") || !name.contains('+')),
        "{names:?}"
    );
    assert!(
        names
            .iter()
            .all(|name| !name.starts_with("_w+") && !name.ends_with("+_w")),
        "{names:?}"
    );
    check_same(batch, &h, 1000, 7);
}

#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_sibling_fusion_never_takes_a_writer_or_a_sync() {
    let device = private_device();
    let (batch, h) = fused_gpu(&device, 1000, 7).unwrap();
    check_same(batch, &h, 1000, 7);
}

// ---- the placement of the syncs in the orders that matter (review S3) ----
//
// Each layout is one block, built for both devices from one text. Readers `a` and `b` show what a target holds at their
// place in the list; a target no stage reads after its last writer is carried, and a reader before the writers sees the
// frame before. Writer 1 stores `i * 3 + 7` at `cell[i]`, writer 2 stores `i * 5 + 11` at `cell2[i]`: neither value is
// the mark (`i + 1`) the GPU keeps.

#[derive(Clone, Copy)]
struct Out {
    cell: Stage<u32, D1>,
    cell2: Stage<u32, D1>,
    owner: Stage<u32, D1>,
    other: Stage<u32, D1>,
    ra: Stage<u32, D1>,
    rb: Stage<u32, D1>,
}

macro_rules! layout {
    ($cpu:ident, $gpu:ident, $name:literal, |$bld:ident, $cell:ident, $cell2:ident, $owner:ident, $other:ident, $rows:ident, $cells:ident| { $($body:tt)* }) => {
        layout!(@one $cpu, CpuDevice, $name, |$bld, $cell, $cell2, $owner, $other, $rows, $cells| { $($body)* });
        layout!(@one $gpu, HeadlessDevice, $name, |$bld, $cell, $cell2, $owner, $other, $rows, $cells| { $($body)* });
    };
    (@one $build:ident, $device:ty, $name:literal, |$bld:ident, $cell:ident, $cell2:ident, $owner:ident, $other:ident, $rows:ident, $cells:ident| { $($body:tt)* }) => {
        fn $build(device: &Arc<$device>, $rows: u32, $cells: u32) -> Result<(Batch<$device>, Out), Error> {
            gpu_batch!($name, on(device); in_flight(1); |$bld| {
                let $cell = $bld.input::<u32>($rows);
                let $cell2 = $bld.input::<u32>($rows);
                let $owner = $bld.deferred::<u32, LastWriter>($cells);
                let $other = $bld.deferred::<u32, LastWriter>($cells);
                $($body)*
            })
        }
    };
}

// R, W1, W2: carried with two writers. The sync before R (and before W1) is W2's: it merges the last writer's values.
layout!(
    carried2_cpu,
    carried2_gpu,
    "carried2",
    |bld, cell, cell2, owner, other, rows, cells| {
        let seen_a = gpu_task!(cells, |k| -> u32 { owner[k] });
        let _w1: () = gpu_task!(rows, deferred(&mut owner), |i| {
            owner[cell[i]] = i * 3u32 + 7u32;
        });
        let _w2: () = gpu_task!(rows, deferred(&mut owner), |i| {
            owner[cell2[i]] = i * 5u32 + 11u32;
        });
        Out {
            cell,
            cell2,
            owner,
            other,
            ra: seen_a,
            rb: seen_a,
        }
    }
);

// R, W1, flush, R2, W2: carried, with a flush in the middle. `a` sees the frame before, `b` sees this frame's W1.
layout!(
    midflush_cpu,
    midflush_gpu,
    "midflush",
    |bld, cell, cell2, owner, other, rows, cells| {
        let seen_a = gpu_task!(cells, |k| -> u32 { owner[k] });
        let _w1: () = gpu_task!(rows, deferred(&mut owner), |i| {
            owner[cell[i]] = i * 3u32 + 7u32;
        });
        bld.flush(&owner);
        let seen_mid = gpu_task!(cells, |k| -> u32 { owner[k] });
        let _w2: () = gpu_task!(rows, deferred(&mut owner), |i| {
            owner[cell2[i]] = i * 5u32 + 11u32;
        });
        Out {
            cell,
            cell2,
            owner,
            other,
            ra: seen_a,
            rb: seen_mid,
        }
    }
);

// flush, R, W1: the flush is the first toucher of a carried target, so the flush merges the frame before and R's own
// sync has nothing left to do.
layout!(
    firstflush_cpu,
    firstflush_gpu,
    "firstflush",
    |bld, cell, cell2, owner, other, rows, cells| {
        bld.flush(&owner);
        let seen_a = gpu_task!(cells, |k| -> u32 { owner[k] });
        let _w1: () = gpu_task!(rows, deferred(&mut owner), |i| {
            owner[cell[i]] = i * 3u32 + 7u32;
        });
        Out {
            cell,
            cell2,
            owner,
            other,
            ra: seen_a,
            rb: seen_a,
        }
    }
);

// W1, R, W2, R2: same-frame throughout; the target ends merged, so it can be ticketed.
layout!(
    wrwr_cpu,
    wrwr_gpu,
    "wrwr",
    |bld, cell, cell2, owner, other, rows, cells| {
        let _w1: () = gpu_task!(rows, deferred(&mut owner), |i| {
            owner[cell[i]] = i * 3u32 + 7u32;
        });
        let seen_a = gpu_task!(cells, |k| -> u32 { owner[k] });
        let _w2: () = gpu_task!(rows, deferred(&mut owner), |i| {
            owner[cell2[i]] = i * 5u32 + 11u32;
        });
        let seen_b = gpu_task!(cells, |k| -> u32 { owner[k] });
        Out {
            cell,
            cell2,
            owner,
            other,
            ra: seen_a,
            rb: seen_b,
        }
    }
);

// Two targets, carried, with the readers and writers interleaved: Ra, Rb, Wb, Wa.
layout!(
    twocarried_cpu,
    twocarried_gpu,
    "twocarried",
    |bld, cell, cell2, owner, other, rows, cells| {
        let seen_a = gpu_task!(cells, |k| -> u32 { owner[k] });
        let seen_b = gpu_task!(cells, |k| -> u32 { other[k] });
        let _wb: () = gpu_task!(rows, deferred(&mut other), |i| {
            other[cell2[i]] = i * 5u32 + 11u32;
        });
        let _wa: () = gpu_task!(rows, deferred(&mut owner), |i| {
            owner[cell[i]] = i * 3u32 + 7u32;
        });
        Out {
            cell,
            cell2,
            owner,
            other,
            ra: seen_a,
            rb: seen_b,
        }
    }
);

// Two targets, same-frame, interleaved: Wa, Wb, Rb, Ra.
layout!(
    twosame_cpu,
    twosame_gpu,
    "twosame",
    |bld, cell, cell2, owner, other, rows, cells| {
        let _wa: () = gpu_task!(rows, deferred(&mut owner), |i| {
            owner[cell[i]] = i * 3u32 + 7u32;
        });
        let _wb: () = gpu_task!(rows, deferred(&mut other), |i| {
            other[cell2[i]] = i * 5u32 + 11u32;
        });
        let seen_b = gpu_task!(cells, |k| -> u32 { other[k] });
        let seen_a = gpu_task!(cells, |k| -> u32 { owner[k] });
        Out {
            cell,
            cell2,
            owner,
            other,
            ra: seen_a,
            rb: seen_b,
        }
    }
);

/// Writer 2's loop: `i * 5 + 11` at `place[i]`.
fn host_loop2(target: &mut [u32], place: &[u32]) {
    for (i, &at) in place.iter().enumerate() {
        target[at as usize] = u32::try_from(i).unwrap() * 5 + 11;
    }
}

/// What a frame is expected to show: the readers `a` and `b`, and the two targets when the layout ends them merged.
type Expect = (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>);

/// Four frames: `step(place1, place2, state_owner, state_other)` updates the model and says what the frame shows.
fn drive<D: BatchDevice>(
    mut batch: Batch<D>,
    h: &Out,
    rows: u32,
    cells: u32,
    tickets: bool,
    mut step: impl FnMut(&[u32], &[u32], &mut [u32], &mut [u32]) -> Expect,
) {
    let (mut owner, mut other) = (vec![0_u32; cells as usize], vec![0_u32; cells as usize]);
    for seed in 0..4 {
        let (p1, p2) = (places(rows, cells, seed), places(rows, cells, seed + 20));
        let (a, b, o, t) = step(&p1, &p2, &mut owner, &mut other);
        let (ga, gb, go, gt) = block_on(async {
            let mut frame = batch.begin().await?;
            frame.write(&h.cell, &p1)?;
            frame.write(&h.cell2, &p2)?;
            let (ta, tb) = (frame.ticket(&h.ra)?, frame.ticket(&h.rb)?);
            let (to, tt) = if tickets {
                (Some(frame.ticket(&h.owner)?), Some(frame.ticket(&h.other)?))
            } else {
                (None, None)
            };
            let _submitted = frame.submit()?;
            let go = match to {
                Some(ticket) => ticket.await?,
                None => Vec::new(),
            };
            let gt = match tt {
                Some(ticket) => ticket.await?,
                None => Vec::new(),
            };
            Ok::<_, Error>((ta.await?, tb.await?, go, gt))
        })
        .unwrap();
        assert_eq!(
            ga, a,
            "reader a, frame {seed}, {rows} rows over {cells} cells"
        );
        assert_eq!(
            gb, b,
            "reader b, frame {seed}, {rows} rows over {cells} cells"
        );
        if tickets {
            assert_eq!(go, o, "owner, frame {seed}");
            assert_eq!(gt, t, "other, frame {seed}");
        }
    }
}

fn step_carried_two_writers_merge_the_last_ones_values(
    p1: &[u32],
    p2: &[u32],
    owner: &mut [u32],
    _: &mut [u32],
) -> Expect {
    let a = owner.to_vec();
    host_loop(owner, p1);
    host_loop2(owner, p2);
    (a.clone(), a, Vec::new(), Vec::new())
}

#[test]
fn twin_carried_two_writers_merge_the_last_ones_values() {
    let device = Arc::new(CpuDevice::new());
    for (rows, cells) in CASES {
        let (batch, h) = carried2_cpu(&device, rows, cells).unwrap();
        drive(
            batch,
            &h,
            rows,
            cells,
            false,
            step_carried_two_writers_merge_the_last_ones_values,
        );
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_carried_two_writers_merge_the_last_ones_values() {
    let device = private_device();
    for (rows, cells) in CASES {
        let (batch, h) = carried2_gpu(&device, rows, cells).unwrap();
        drive(
            batch,
            &h,
            rows,
            cells,
            false,
            step_carried_two_writers_merge_the_last_ones_values,
        );
    }
}

fn step_a_flush_in_the_middle_of_a_carried_target(
    p1: &[u32],
    p2: &[u32],
    owner: &mut [u32],
    _: &mut [u32],
) -> Expect {
    let a = owner.to_vec();
    host_loop(owner, p1);
    let mid = owner.to_vec();
    host_loop2(owner, p2);
    (a, mid, Vec::new(), Vec::new())
}

#[test]
fn twin_a_flush_in_the_middle_of_a_carried_target() {
    let device = Arc::new(CpuDevice::new());
    for (rows, cells) in CASES {
        let (batch, h) = midflush_cpu(&device, rows, cells).unwrap();
        drive(
            batch,
            &h,
            rows,
            cells,
            false,
            step_a_flush_in_the_middle_of_a_carried_target,
        );
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_a_flush_in_the_middle_of_a_carried_target() {
    let device = private_device();
    for (rows, cells) in CASES {
        let (batch, h) = midflush_gpu(&device, rows, cells).unwrap();
        drive(
            batch,
            &h,
            rows,
            cells,
            false,
            step_a_flush_in_the_middle_of_a_carried_target,
        );
    }
}

fn step_a_flush_before_the_only_reader_and_writer(
    p1: &[u32],
    _: &[u32],
    owner: &mut [u32],
    _: &mut [u32],
) -> Expect {
    let a = owner.to_vec();
    host_loop(owner, p1);
    (a.clone(), a, Vec::new(), Vec::new())
}

#[test]
fn twin_a_flush_before_the_only_reader_and_writer() {
    let device = Arc::new(CpuDevice::new());
    for (rows, cells) in CASES {
        let (batch, h) = firstflush_cpu(&device, rows, cells).unwrap();
        drive(
            batch,
            &h,
            rows,
            cells,
            false,
            step_a_flush_before_the_only_reader_and_writer,
        );
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_a_flush_before_the_only_reader_and_writer() {
    let device = private_device();
    for (rows, cells) in CASES {
        let (batch, h) = firstflush_gpu(&device, rows, cells).unwrap();
        drive(
            batch,
            &h,
            rows,
            cells,
            false,
            step_a_flush_before_the_only_reader_and_writer,
        );
    }
}

fn step_writer_reader_writer_reader_is_merged_each_time(
    p1: &[u32],
    p2: &[u32],
    owner: &mut [u32],
    other: &mut [u32],
) -> Expect {
    host_loop(owner, p1);
    let a = owner.to_vec();
    host_loop2(owner, p2);
    (a, owner.to_vec(), owner.to_vec(), other.to_vec())
}

#[test]
fn twin_writer_reader_writer_reader_is_merged_each_time() {
    let device = Arc::new(CpuDevice::new());
    for (rows, cells) in CASES {
        let (batch, h) = wrwr_cpu(&device, rows, cells).unwrap();
        drive(
            batch,
            &h,
            rows,
            cells,
            true,
            step_writer_reader_writer_reader_is_merged_each_time,
        );
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_writer_reader_writer_reader_is_merged_each_time() {
    let device = private_device();
    for (rows, cells) in CASES {
        let (batch, h) = wrwr_gpu(&device, rows, cells).unwrap();
        drive(
            batch,
            &h,
            rows,
            cells,
            true,
            step_writer_reader_writer_reader_is_merged_each_time,
        );
    }
}

fn step_two_carried_targets_with_interleaved_writers(
    p1: &[u32],
    p2: &[u32],
    owner: &mut [u32],
    other: &mut [u32],
) -> Expect {
    let (a, b) = (owner.to_vec(), other.to_vec());
    host_loop2(other, p2);
    host_loop(owner, p1);
    (a, b, Vec::new(), Vec::new())
}

#[test]
fn twin_two_carried_targets_with_interleaved_writers() {
    let device = Arc::new(CpuDevice::new());
    for (rows, cells) in CASES {
        let (batch, h) = twocarried_cpu(&device, rows, cells).unwrap();
        drive(
            batch,
            &h,
            rows,
            cells,
            false,
            step_two_carried_targets_with_interleaved_writers,
        );
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_two_carried_targets_with_interleaved_writers() {
    let device = private_device();
    for (rows, cells) in CASES {
        let (batch, h) = twocarried_gpu(&device, rows, cells).unwrap();
        drive(
            batch,
            &h,
            rows,
            cells,
            false,
            step_two_carried_targets_with_interleaved_writers,
        );
    }
}

fn step_two_same_frame_targets_with_interleaved_writers(
    p1: &[u32],
    p2: &[u32],
    owner: &mut [u32],
    other: &mut [u32],
) -> Expect {
    host_loop(owner, p1);
    host_loop2(other, p2);
    (
        owner.to_vec(),
        other.to_vec(),
        owner.to_vec(),
        other.to_vec(),
    )
}

#[test]
fn twin_two_same_frame_targets_with_interleaved_writers() {
    let device = Arc::new(CpuDevice::new());
    for (rows, cells) in CASES {
        let (batch, h) = twosame_cpu(&device, rows, cells).unwrap();
        drive(
            batch,
            &h,
            rows,
            cells,
            true,
            step_two_same_frame_targets_with_interleaved_writers,
        );
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_two_same_frame_targets_with_interleaved_writers() {
    let device = private_device();
    for (rows, cells) in CASES {
        let (batch, h) = twosame_gpu(&device, rows, cells).unwrap();
        drive(
            batch,
            &h,
            rows,
            cells,
            true,
            step_two_same_frame_targets_with_interleaved_writers,
        );
    }
}

// ---- a carried target and the frame: tickets, `dispatch()`, views, host writes, resizes (defer1a, after C1) ----

use gust::batch::Param;

#[derive(Clone, Copy)]
struct Solo {
    cell: Stage<u32, D1>,
    owner: Stage<u32, D1>,
}

/// One writer and nothing that reads the target: it is carried, so its writes wait for the first toucher of a later frame
/// or for a frame that reads it.
macro_rules! define_solo {
    ($build:ident, $device:ty) => {
        fn $build(device: &Arc<$device>, rows: u32, cells: u32) -> Result<(Batch<$device>, Solo), Error> {
            gpu_batch!("deferred_solo", on(device); in_flight(1); |b| {
                let cell = b.input::<u32>(rows);
                let owner = b.deferred::<u32, LastWriter>(cells);
                let _w: () = gpu_task!(rows, deferred(&mut owner), |i| { owner[cell[i]] = i * 3u32 + 7u32; });
                Solo { cell, owner }
            })
        }
    };
}

define_solo!(solo_cpu, CpuDevice);
define_solo!(solo_gpu, HeadlessDevice);

/// A frame of `solo`: the places written and, when `read`, the target read back through a ticket.
fn solo_frame<D: BatchDevice>(
    batch: &mut Batch<D>,
    h: &Solo,
    place: &[u32],
    read: bool,
) -> Option<Vec<u32>> {
    block_on(async {
        let mut frame = batch.begin().await?;
        frame.write(&h.cell, place)?;
        let ticket = if read {
            Some(frame.ticket(&h.owner)?)
        } else {
            None
        };
        let _submitted = frame.submit()?;
        match ticket {
            Some(ticket) => Ok::<_, Error>(Some(ticket.await?)),
            None => Ok(None),
        }
    })
    .unwrap()
}

/// A ticket of a carried target merges it after the stages: a ticket in frame 2 only gives the result of all three frames,
/// a ticket in every frame gives each prefix.
fn check_ticket<D: BatchDevice>(mut batch: Batch<D>, h: &Solo, rows: u32, cells: u32, every: bool) {
    let mut model = vec![0_u32; cells as usize];
    for seed in 0..4 {
        let place = places(rows, cells, seed);
        host_loop(&mut model, &place);
        let read = every || seed == 2;
        let got = solo_frame(&mut batch, h, &place, read);
        if read {
            assert_eq!(
                got.unwrap(),
                model,
                "ticket in frame {seed} (every: {every}), {rows} rows over {cells} cells"
            );
        }
    }
}

#[test]
fn twin_a_ticket_of_a_carried_target_is_merged() {
    let device = Arc::new(CpuDevice::new());
    for (rows, cells) in CASES {
        for every in [true, false] {
            let (batch, h) = solo_cpu(&device, rows, cells).unwrap();
            check_ticket(batch, &h, rows, cells, every);
        }
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_a_ticket_of_a_carried_target_is_merged() {
    let device = private_device();
    for (rows, cells) in CASES {
        for every in [true, false] {
            let (batch, h) = solo_gpu(&device, rows, cells).unwrap();
            check_ticket(batch, &h, rows, cells, every);
        }
    }
}

/// `dispatch()` runs the frame of the data as it stands (the places of the last write) and `Blocking::read` returns the
/// target merged: the writer ran twice over the same places, which is the model's second loop over them.
fn check_dispatch<D: BatchDevice>(mut batch: Batch<D>, h: &Solo, rows: u32, cells: u32) {
    let mut model = vec![0_u32; cells as usize];
    let place = places(rows, cells, 1);
    solo_frame(&mut batch, h, &place, false);
    host_loop(&mut model, &place);
    host_loop(&mut model, &place);
    let blocking = batch.dispatch().unwrap();
    assert_eq!(
        blocking.read(&h.owner).unwrap(),
        model,
        "{rows} rows over {cells} cells"
    );
}

#[test]
fn twin_dispatch_returns_a_carried_target_merged() {
    let device = Arc::new(CpuDevice::new());
    for (rows, cells) in CASES {
        let (batch, h) = solo_cpu(&device, rows, cells).unwrap();
        check_dispatch(batch, &h, rows, cells);
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_dispatch_returns_a_carried_target_merged() {
    let device = private_device();
    for (rows, cells) in CASES {
        let (batch, h) = solo_gpu(&device, rows, cells).unwrap();
        check_dispatch(batch, &h, rows, cells);
    }
}

/// A view of a target that can be pending is refused, and a view of a same-frame target is as any view.
#[test]
fn twin_a_view_of_a_carried_target_is_pending() {
    let device = Arc::new(CpuDevice::new());
    let (batch, h) = solo_cpu(&device, 8, 4).unwrap();
    assert!(matches!(batch.view(&h.owner), Err(Error::Pending { .. })));
    let (batch, h) = same_cpu(&device, 8, 4).unwrap();
    assert!(batch.view(&h.owner).is_ok());
    let (batch, h) = flush_cpu(&device, 8, 4).unwrap();
    assert!(batch.view(&h.owner).is_ok());
}

#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_a_view_of_a_carried_target_is_pending() {
    let device = private_device();
    let (batch, h) = solo_gpu(&device, 8, 4).unwrap();
    assert!(matches!(batch.view(&h.owner), Err(Error::Pending { .. })));
    let (batch, h) = same_gpu(&device, 8, 4).unwrap();
    assert!(batch.view(&h.owner).is_ok());
}

/// Frame 1 leaves writes pending; frame 2 writes the whole target from the host and runs its own writer: the target is the
/// host data with frame 2's stores on top, and nothing of frame 1 comes back.
fn check_host_write<D: BatchDevice>(mut batch: Batch<D>, h: &Solo, rows: u32, cells: u32) {
    let p1 = places(rows, cells, 1);
    solo_frame(&mut batch, h, &p1, false);
    let host: Vec<u32> = (0..cells).map(|k| 9_000_000 + k).collect();
    let p2 = places(rows, cells, 2);
    let got = block_on(async {
        let mut frame = batch.begin().await?;
        frame.write(&h.owner, &host)?;
        frame.write(&h.cell, &p2)?;
        let ticket = frame.ticket(&h.owner)?;
        let _submitted = frame.submit()?;
        ticket.await
    })
    .unwrap();
    let mut model = host;
    host_loop(&mut model, &p2);
    assert_eq!(got, model, "{rows} rows over {cells} cells");
}

#[test]
fn twin_a_host_write_of_a_carried_target_replaces_what_was_pending() {
    let device = Arc::new(CpuDevice::new());
    for (rows, cells) in CASES {
        let (batch, h) = solo_cpu(&device, rows, cells).unwrap();
        check_host_write(batch, &h, rows, cells);
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_a_host_write_of_a_carried_target_replaces_what_was_pending() {
    let device = private_device();
    for (rows, cells) in CASES {
        let (batch, h) = solo_gpu(&device, rows, cells).unwrap();
        check_host_write(batch, &h, rows, cells);
    }
}

/// The reports: a placed sync is one row, the spare is no stage, and the pass names have no spare.
#[test]
fn twin_the_spare_sync_is_no_stage_of_the_reports() {
    let device = Arc::new(CpuDevice::new());
    let (batch, _h) = solo_cpu(&device, 8, 4).unwrap();
    assert_eq!(
        batch.pass_names(),
        ["flush(owner)".to_owned(), "_w".to_owned()]
    );
    let rows: Vec<String> = batch.stages().into_iter().map(|stage| stage.name).collect();
    assert_eq!(rows, ["flush(owner)", "_w"], "{rows:?}");
    assert_eq!(batch.report().stages, 2);
}

// ---- a resize with writes pending ----

#[derive(Clone, Copy)]
struct Sized {
    n: Param<u32>,
    k: Param<u32>,
    cell: Stage<u32, D1>,
    owner: Stage<u32, D1>,
}

/// The rows of the writer follow `n`, the cells of the target follow `k`.
macro_rules! define_sized {
    ($build:ident, $device:ty) => {
        fn $build(device: &Arc<$device>, rows: u32, cells: u32) -> Result<(Batch<$device>, Sized), Error> {
            gpu_batch!("deferred_sized", on(device); in_flight(1); |b| {
                let n = b.param::<u32>(rows);
                let k = b.param::<u32>(cells);
                let cell = b.input::<u32>(&n);
                let owner = b.deferred::<u32, LastWriter>(&k);
                let _w: () = gpu_task!(&n, deferred(&mut owner), |i| { owner[cell[i]] = i * 3u32 + 7u32; });
                Sized { n, k, cell, owner }
            })
        }
    };
}

define_sized!(sized_cpu, CpuDevice);
define_sized!(sized_gpu, HeadlessDevice);
/// What a frame of `sized` does after its `set`s.
#[derive(Clone, Copy, PartialEq)]
enum Run {
    /// Dropped after the `set`s: nothing reaches the queue.
    Drop,
    /// Writes the places and submits, with no read-back: whatever it writes stays pending.
    Quiet,
    /// Writes the places, reads the target through a ticket and submits.
    Read,
}

/// A frame that sets `n` and `k` (when given), writes the places and, as `run` says, reads the target.
fn sized_frame<D: BatchDevice>(
    batch: &mut Batch<D>,
    h: &Sized,
    rows: Option<u32>,
    cells: Option<u32>,
    place: &[u32],
    run: Run,
) -> Option<Vec<u32>> {
    block_on(async {
        let mut frame = batch.begin().await?;
        if let Some(cells) = cells {
            frame.set(&h.k, cells)?;
        }
        if let Some(rows) = rows {
            frame.set(&h.n, rows)?;
        }
        if run == Run::Drop {
            return Ok::<_, Error>(None);
        }
        frame.write(&h.cell, place)?;
        let ticket = if run == Run::Read {
            Some(frame.ticket(&h.owner)?)
        } else {
            None
        };
        let _submitted = frame.submit()?;
        match ticket {
            Some(ticket) => Ok(Some(ticket.await?)),
            None => Ok(None),
        }
    })
    .unwrap()
}

/// Rows only. Frames 1 and 2 leave their writes pending (no read-back), so frame 2's `set` (600 rows to 90, which makes
/// the row values again) must apply what frame 1 left, and frame 3's (to 900, dropped after the `set`) what frame 2 left.
/// Frame 4 reads. Frames 5 and 6 do it again, up to 700 rows. The target equals the model whenever it is read.
fn check_rows_resize<D: BatchDevice>(mut batch: Batch<D>, h: &Sized, cells: u32) {
    let mut model = vec![0_u32; cells as usize];
    let p1 = places(600, cells, 1);
    host_loop(&mut model, &p1);
    sized_frame(&mut batch, h, None, None, &p1, Run::Quiet);
    let p2 = places(90, cells, 2);
    host_loop(&mut model, &p2);
    sized_frame(&mut batch, h, Some(90), None, &p2, Run::Quiet);
    // Resized and dropped: the batch is as it was (90 rows), and nothing was lost.
    sized_frame(&mut batch, h, Some(900), None, &[], Run::Drop);
    let p4 = places(90, cells, 4);
    host_loop(&mut model, &p4);
    assert_eq!(
        sized_frame(&mut batch, h, None, None, &p4, Run::Read).unwrap(),
        model,
        "rows 600 to 90, then a dropped resize"
    );
    let p5 = places(90, cells, 5);
    host_loop(&mut model, &p5);
    sized_frame(&mut batch, h, None, None, &p5, Run::Quiet);
    let p6 = places(700, cells, 6);
    host_loop(&mut model, &p6);
    assert_eq!(
        sized_frame(&mut batch, h, Some(700), None, &p6, Run::Read).unwrap(),
        model,
        "rows 90 to 700"
    );
}

/// The target: it is made again, zeroed, like any buffer, and the winners that were pending never appear in it.
fn check_target_resize<D: BatchDevice>(mut batch: Batch<D>, h: &Sized, rows: u32) {
    let p1 = places(rows, 40, 1);
    let mut model = vec![0_u32; 40];
    host_loop(&mut model, &p1);
    assert_eq!(
        sized_frame(&mut batch, h, None, None, &p1, Run::Read).unwrap(),
        model
    );
    // Frame 2 leaves its writes pending; frame 3 resizes the target under them.
    let p2 = places(rows, 40, 2);
    sized_frame(&mut batch, h, None, None, &p2, Run::Quiet);
    let p3 = places(rows, 25, 3);
    let mut resized = vec![0_u32; 25];
    host_loop(&mut resized, &p3);
    assert_eq!(
        sized_frame(&mut batch, h, None, Some(25), &p3, Run::Read).unwrap(),
        resized,
        "40 cells to 25"
    );
    sized_frame(&mut batch, h, None, None, &places(rows, 25, 7), Run::Quiet);
    let p4 = places(rows, 60, 4);
    let mut bigger = vec![0_u32; 60];
    host_loop(&mut bigger, &p4);
    assert_eq!(
        sized_frame(&mut batch, h, None, Some(60), &p4, Run::Read).unwrap(),
        bigger,
        "25 cells to 60"
    );
}

#[test]
fn twin_a_rows_resize_applies_what_was_pending() {
    let device = Arc::new(CpuDevice::new());
    for cells in [1, 7, 4096] {
        let (batch, h) = sized_cpu(&device, 600, cells).unwrap();
        check_rows_resize(batch, &h, cells);
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_a_rows_resize_applies_what_was_pending() {
    let device = private_device();
    for cells in [1, 7, 4096] {
        let (batch, h) = sized_gpu(&device, 600, cells).unwrap();
        check_rows_resize(batch, &h, cells);
    }
}

#[test]
fn twin_a_target_resize_clears_the_pending_writes() {
    let device = Arc::new(CpuDevice::new());
    let (batch, h) = sized_cpu(&device, 500, 40).unwrap();
    check_target_resize(batch, &h, 500);
}

#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_a_target_resize_clears_the_pending_writes() {
    let device = private_device();
    let (batch, h) = sized_gpu(&device, 500, 40).unwrap();
    check_target_resize(batch, &h, 500);
}

// ---- a same-frame target and a carried one in one batch ----

macro_rules! define_mixed {
    ($build:ident, $device:ty) => {
        fn $build(device: &Arc<$device>, rows: u32, cells: u32) -> Result<(Batch<$device>, Out), Error> {
            gpu_batch!("deferred_mixed", on(device); in_flight(1); |b| {
                let cell = b.input::<u32>(rows);
                let cell2 = b.input::<u32>(rows);
                let owner = b.deferred::<u32, LastWriter>(cells);
                let other = b.deferred::<u32, LastWriter>(cells);
                let _wa: () = gpu_task!(rows, deferred(&mut owner), |i| { owner[cell[i]] = i * 3u32 + 7u32; });
                let seen = gpu_task!(cells, |k| -> u32 { owner[k] });
                let _wb: () = gpu_task!(rows, deferred(&mut other), |i| { other[cell2[i]] = i * 5u32 + 11u32; });
                Out { cell, cell2, owner, other, ra: seen, rb: seen }
            })
        }
    };
}

define_mixed!(mixed_cpu, CpuDevice);
define_mixed!(mixed_gpu, HeadlessDevice);

fn check_mixed<D: BatchDevice>(mut batch: Batch<D>, h: &Out, rows: u32, cells: u32) {
    let (mut owner, mut other) = (vec![0_u32; cells as usize], vec![0_u32; cells as usize]);
    for seed in 0..3 {
        let (p1, p2) = (places(rows, cells, seed), places(rows, cells, seed + 9));
        host_loop(&mut owner, &p1);
        host_loop2(&mut other, &p2);
        let (seen, got_owner, got_other) = block_on(async {
            let mut frame = batch.begin().await?;
            frame.write(&h.cell, &p1)?;
            frame.write(&h.cell2, &p2)?;
            let seen = frame.ticket(&h.ra)?;
            let first = frame.ticket(&h.owner)?;
            let second = frame.ticket(&h.other)?;
            let _submitted = frame.submit()?;
            Ok::<_, Error>((seen.await?, first.await?, second.await?))
        })
        .unwrap();
        assert_eq!(seen, owner, "reader, frame {seed}");
        assert_eq!(got_owner, owner, "same-frame target, frame {seed}");
        assert_eq!(got_other, other, "carried target, frame {seed}");
    }
}

#[test]
fn twin_a_same_frame_and_a_carried_target_are_both_read_merged() {
    let device = Arc::new(CpuDevice::new());
    for (rows, cells) in CASES {
        let (batch, h) = mixed_cpu(&device, rows, cells).unwrap();
        check_mixed(batch, &h, rows, cells);
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_a_same_frame_and_a_carried_target_are_both_read_merged() {
    let device = private_device();
    for (rows, cells) in CASES {
        let (batch, h) = mixed_gpu(&device, rows, cells).unwrap();
        check_mixed(batch, &h, rows, cells);
    }
}

// ---- a struct element (defer1a, the last code step) ----

mod cells {
    /// Four words of three kinds, so that a sync that copies one field, or the wrong row, shows in the others.
    #[derive(Clone, Copy, Debug, PartialEq, gust::GpuStruct)]
    #[repr(C)]
    pub struct Cell {
        pub life: f32,
        pub kind: u32,
        pub delta: i32,
        pub stamp: u32,
    }
}

use cells::Cell;

#[derive(Clone, Copy)]
struct Packed {
    cell: Stage<u32, D1>,
    live: Stage<u32, D1>,
    owner: Stage<Cell, D1>,
    seen: Stage<Cell, D1>,
}

/// The writer's struct for row `i`: no field is the row number or the mark, and the fields differ from each other.
fn cell_of(i: usize) -> Cell {
    let i = u32::try_from(i).unwrap();
    Cell {
        life: (i + 1) as f32 * 0.25,
        kind: i * 7 + 3,
        delta: -(i as i32) * 3 + 11,
        stamp: i * 11 + 5,
    }
}

fn bits(cells: &[Cell]) -> Vec<(u32, u32, i32, u32)> {
    cells
        .iter()
        .map(|cell| (cell.life.to_bits(), cell.kind, cell.delta, cell.stamp))
        .collect()
}

/// The writer then a reader (same-frame), or the reader then the writer (carried); the writer is counted.
macro_rules! define_packed {
    ($same:ident, $carried:ident, $device:ty) => {
        fn $same(device: &Arc<$device>, rows: u32, cells: u32) -> Result<(Batch<$device>, Packed), Error> {
            gpu_batch!("deferred_packed_same", on(device); in_flight(1); |b| {
                let cell = b.input::<u32>(rows);
                let live = b.input::<u32>(1u32);
                let owner = b.deferred::<Cell, LastWriter>(cells);
                let _w: () = gpu_task!(count(live); rows, deferred(&mut owner), |i| {
                    owner[cell[i]] = Cell {
                        life: (i + 1u32) as f32 * 0.25,
                        kind: i * 7u32 + 3u32,
                        delta: 0i32 - (i as i32) * 3i32 + 11i32,
                        stamp: i * 11u32 + 5u32,
                    };
                });
                let seen = gpu_task!(cells, |k| -> Cell { owner[k] });
                Packed { cell, live, owner, seen }
            })
        }

        fn $carried(device: &Arc<$device>, rows: u32, cells: u32) -> Result<(Batch<$device>, Packed), Error> {
            gpu_batch!("deferred_packed_carried", on(device); in_flight(1); |b| {
                let cell = b.input::<u32>(rows);
                let live = b.input::<u32>(1u32);
                let owner = b.deferred::<Cell, LastWriter>(cells);
                let seen = gpu_task!(cells, |k| -> Cell { owner[k] });
                let _w: () = gpu_task!(count(live); rows, deferred(&mut owner), |i| {
                    owner[cell[i]] = Cell {
                        life: (i + 1u32) as f32 * 0.25,
                        kind: i * 7u32 + 3u32,
                        delta: 0i32 - (i as i32) * 3i32 + 11i32,
                        stamp: i * 11u32 + 5u32,
                    };
                });
                Packed { cell, live, owner, seen }
            })
        }
    };
}

define_packed!(packed_same_cpu, packed_carried_cpu, CpuDevice);
define_packed!(packed_same_gpu, packed_carried_gpu, HeadlessDevice);

/// Four frames with the live counts 0, 1, half and all rows: the reader and the target after each, against the host loop.
fn check_packed<D: BatchDevice>(
    mut batch: Batch<D>,
    h: &Packed,
    rows: u32,
    cells: u32,
    carried: bool,
    read_owner: bool,
) where
    D::Buffer<Cell>: 'static,
{
    let mut model = vec![
        Cell {
            life: 0.0,
            kind: 0,
            delta: 0,
            stamp: 0
        };
        cells as usize
    ];
    for (seed, live) in [0, 1, rows / 2, rows].into_iter().enumerate() {
        let place = places(rows, cells, u32::try_from(seed).unwrap());
        let before = model.clone();
        for (i, &at) in place.iter().enumerate().take(live as usize) {
            model[at as usize] = cell_of(i);
        }
        let (seen, owner) = block_on(async {
            let mut frame = batch.begin().await?;
            frame.write(&h.cell, &place)?;
            frame.write(&h.live, &[live])?;
            let seen = frame.ticket(&h.seen)?;
            // With no ticket of the target, nothing asks for the spare sync: the next frame's head sync merges.
            let owner = if read_owner {
                Some(frame.ticket(&h.owner)?)
            } else {
                None
            };
            let _submitted = frame.submit()?;
            let owner = match owner {
                Some(ticket) => ticket.await?,
                None => Vec::new(),
            };
            Ok::<_, Error>((seen.await?, owner))
        })
        .unwrap();
        let expected_seen = if carried { &before } else { &model };
        assert_eq!(
            bits(&seen),
            bits(expected_seen),
            "reader, frame {seed}, live {live}, {rows} rows over {cells}"
        );
        if read_owner {
            assert_eq!(
                bits(&owner),
                bits(&model),
                "target, frame {seed}, live {live}, {rows} rows over {cells}"
            );
        }
    }
}

const PACKED_CASES: [(u32, u32); 4] = [(1000, 1), (1000, 7), (300, 5000), (4096, 64)];

#[test]
fn twin_a_struct_element_is_merged_whole() {
    let device = Arc::new(CpuDevice::new());
    for (rows, cells) in PACKED_CASES {
        let (batch, h) = packed_same_cpu(&device, rows, cells).unwrap();
        check_packed(batch, &h, rows, cells, false, true);
        let (batch, h) = packed_carried_cpu(&device, rows, cells).unwrap();
        check_packed(batch, &h, rows, cells, true, true);
        // The carried struct target never read: only the next frame's head sync merges what a frame wrote.
        let (batch, h) = packed_carried_cpu(&device, rows, cells).unwrap();
        check_packed(batch, &h, rows, cells, true, false);
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_a_struct_element_is_merged_whole() {
    let device = private_device();
    for (rows, cells) in PACKED_CASES {
        let (batch, h) = packed_same_gpu(&device, rows, cells).unwrap();
        check_packed(batch, &h, rows, cells, false, true);
        let (batch, h) = packed_carried_gpu(&device, rows, cells).unwrap();
        check_packed(batch, &h, rows, cells, true, true);
        let (batch, h) = packed_carried_gpu(&device, rows, cells).unwrap();
        check_packed(batch, &h, rows, cells, true, false);
    }
}

// ---- what the batch says of its deferred targets, and frame timing with a spare sync ----

#[test]
fn twin_deferred_says_what_the_batch_holds_of_each_target() {
    let device = Arc::new(CpuDevice::new());
    // 8 rows over 4 cells: one writer, so one sync in the list (before the writer, merging the frame before), the target
    // carried; the marks are 4 words and the row values 8.
    let (batch, _h) = solo_cpu(&device, 8, 4).unwrap();
    let info = batch.deferred();
    assert_eq!(info.len(), 1, "{info:?}");
    assert_eq!(info[0].name, "owner");
    assert_eq!(info[0].rule, "LastWriter");
    assert!(info[0].carried);
    assert_eq!(info[0].syncs, 1);
    assert_eq!(info[0].places, ["before _w"]);
    assert_eq!(info[0].bin_bytes, (4 + 8) * 4);
    // A reader after the writer: the sync stands before the reader, and nothing is pending when a frame ends.
    let (batch, _h) = same_cpu(&device, 8, 4).unwrap();
    let info = batch.deferred();
    assert!(!info[0].carried);
    assert_eq!(info[0].syncs, 1);
    assert_eq!(info[0].places, ["before seen"]);
    // A flush after the writer: the same target, merged inside the frame.
    let (batch, _h) = flush_cpu(&device, 8, 4).unwrap();
    let info = batch.deferred();
    assert!(!info[0].carried);
    assert_eq!(info[0].places, ["flush before the end of the list"]);
}

/// The batch of `solo`, timed at level `Passes`.
fn timed_solo(
    device: &Arc<HeadlessDevice>,
    rows: u32,
    cells: u32,
) -> Result<(Batch<HeadlessDevice>, Solo), Error> {
    gpu_batch!("deferred_timed", on(device); in_flight(1); |b| {
        b.frame_timing(FrameTiming::Passes);
        let cell = b.input::<u32>(rows);
        let owner = b.deferred::<u32, LastWriter>(cells);
        let _w: () = gpu_task!(rows, deferred(&mut owner), |i| { owner[cell[i]] = i * 3u32 + 7u32; });
        Solo { cell, owner }
    })
}

/// At level `Passes` a frame names the syncs it ran: the placed sync before the writer, the writer, and the spare sync only
/// in a frame that reads the carried target; the spare is no stage of the list, so it is no entry of any other frame.
#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_passes_timing_names_the_spare_sync_only_in_a_frame_that_asked_for_it() {
    let device = private_device();
    if !device.supports_gpu_timestamps() {
        println!("this adapter has no timestamp queries: the timed check did not run");
        return;
    }
    let (mut batch, h) = timed_solo(&device, 500, 40).unwrap();
    assert_eq!(batch.pass_names(), ["flush(owner)", "_w"]);
    let names = |batch: &mut Batch<HeadlessDevice>, read: bool| -> Vec<String> {
        let place = places(500, 40, 3);
        let time = block_on(async {
            let mut frame = batch.begin().await?;
            frame.write(&h.cell, &place)?;
            let ticket = if read {
                Some(frame.ticket(&h.owner)?)
            } else {
                None
            };
            let time = frame.time();
            let _submitted = frame.submit()?;
            if let Some(ticket) = ticket {
                ticket.await?;
            }
            Ok::<_, Error>(time)
        })
        .unwrap();
        block_on(time)
            .unwrap()
            .expect("a timed frame has a time")
            .passes
            .iter()
            .flat_map(|pass| pass.stages.clone())
            .collect()
    };
    assert_eq!(names(&mut batch, false), ["flush(owner)", "_w"]);
    assert_eq!(
        names(&mut batch, true),
        ["flush(owner)", "_w", "flush(owner)"]
    );
    assert_eq!(names(&mut batch, false), ["flush(owner)", "_w"]);
}

// ---- a library op reads a deferred target, and the errors a bad build raises ----

#[derive(Clone, Copy)]
struct Summed {
    cell: Stage<u32, D1>,
    total: Stage<u32, D1>,
}

/// `gust::sum` of the target after the writer (same-frame) or before it (carried): an op stage is a reader like any other.
macro_rules! define_summed {
    ($same:ident, $carried:ident, $device:ty) => {
        fn $same(device: &Arc<$device>, rows: u32, cells: u32) -> Result<(Batch<$device>, Summed), Error> {
            gpu_batch!("deferred_op_same", on(device); in_flight(1); |b| {
                let cell = b.input::<u32>(rows);
                let owner = b.deferred::<u32, LastWriter>(cells);
                let _w: () = gpu_task!(rows, deferred(&mut owner), |i| { owner[cell[i]] = i * 3u32 + 7u32; });
                let total = gust::sum(&owner);
                Summed { cell, total }
            })
        }

        fn $carried(device: &Arc<$device>, rows: u32, cells: u32) -> Result<(Batch<$device>, Summed), Error> {
            gpu_batch!("deferred_op_carried", on(device); in_flight(1); |b| {
                let cell = b.input::<u32>(rows);
                let owner = b.deferred::<u32, LastWriter>(cells);
                let total = gust::sum(&owner);
                let _w: () = gpu_task!(rows, deferred(&mut owner), |i| { owner[cell[i]] = i * 3u32 + 7u32; });
                Summed { cell, total }
            })
        }
    };
}

define_summed!(summed_same_cpu, summed_carried_cpu, CpuDevice);
define_summed!(summed_same_gpu, summed_carried_gpu, HeadlessDevice);

fn check_summed<D: BatchDevice>(
    mut batch: Batch<D>,
    h: &Summed,
    rows: u32,
    cells: u32,
    carried: bool,
) {
    let mut model = vec![0_u32; cells as usize];
    for seed in 0..4 {
        let place = places(rows, cells, seed);
        let before: u32 = model.iter().sum();
        host_loop(&mut model, &place);
        let after: u32 = model.iter().sum();
        let total = block_on(async {
            let mut frame = batch.begin().await?;
            frame.write(&h.cell, &place)?;
            let total = frame.ticket(&h.total)?;
            let _submitted = frame.submit()?;
            total.await
        })
        .unwrap();
        assert_eq!(
            total,
            [if carried { before } else { after }],
            "sum, frame {seed}, {rows} rows over {cells}"
        );
    }
}

#[test]
fn twin_an_op_stage_reads_a_deferred_target_merged() {
    let device = Arc::new(CpuDevice::new());
    for (rows, cells) in CASES {
        let (batch, h) = summed_same_cpu(&device, rows, cells).unwrap();
        check_summed(batch, &h, rows, cells, false);
        let (batch, h) = summed_carried_cpu(&device, rows, cells).unwrap();
        check_summed(batch, &h, rows, cells, true);
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_an_op_stage_reads_a_deferred_target_merged() {
    let device = private_device();
    for (rows, cells) in CASES {
        let (batch, h) = summed_same_gpu(&device, rows, cells).unwrap();
        check_summed(batch, &h, rows, cells, false);
        let (batch, h) = summed_carried_gpu(&device, rows, cells).unwrap();
        check_summed(batch, &h, rows, cells, true);
    }
}

/// `b.flush` of a handle that is no deferred target is `Error::NotDeferred`; a sync registered for a stage that is not the
/// writer just recorded is `Error::DeferredWriter`.
#[test]
fn twin_a_bad_build_raises_not_deferred_and_deferred_writer() {
    let device = Arc::new(CpuDevice::new());
    let flushed: Result<(Batch<CpuDevice>, Stage<u32, D1>), Error> = gpu_batch!("flush_plain", on(&device); |b| {
        let plain = b.input::<u32>(4u32);
        b.flush(&plain);
        plain
    });
    assert!(matches!(flushed, Err(Error::NotDeferred { .. })));
    let unmarked: Result<(Batch<CpuDevice>, Stage<u32, D1>), Error> = gpu_batch!("no_writer", on(&device); |b| {
        let owner = b.deferred::<u32, LastWriter>(4u32);
        b.deferred_sync(&owner, |_builder| {});
        owner
    });
    assert!(matches!(unmarked, Err(Error::DeferredWriter { .. })));
}

// ---- an enum element of a deferred target (m14.d1enum) ----

mod phases {
    /// Words with gaps and a zero: the zero is also what an unwritten cell holds, so a writer that stores `Idle` must win
    /// over an earlier writer of the same cell.
    #[derive(Clone, Copy, Debug, PartialEq, gust::GpuEnum)]
    #[repr(u32)]
    pub enum Phase {
        Idle = 0,
        Run = 3,
        Done = 7,
    }
}

use phases::Phase;

/// The first writer's value of row `i`, and the second's: different orders of the three variants.
fn phase_one(i: u32) -> Phase {
    [Phase::Run, Phase::Done, Phase::Idle][(i % 3) as usize]
}

fn phase_two(i: u32) -> Phase {
    [Phase::Done, Phase::Idle, Phase::Run, Phase::Run][(i % 4) as usize]
}

fn phase_loop(target: &mut [Phase], place: &[u32], value: fn(u32) -> Phase) {
    for (i, &at) in place.iter().enumerate() {
        target[at as usize] = value(u32::try_from(i).unwrap());
    }
}

#[derive(Clone, Copy)]
struct PhaseHandles {
    cell: Stage<u32, D1>,
    cell2: Stage<u32, D1>,
    owner: Stage<Phase, D1>,
    seen: Stage<Phase, D1>,
}

/// Writer, then a reader (same frame).
macro_rules! define_phase_same {
    ($build:ident, $device:ty) => {
        fn $build(
            device: &Arc<$device>,
            rows: u32,
            cells: u32,
        ) -> Result<(Batch<$device>, PhaseHandles), Error> {
            gpu_batch!("deferred_enum_same", on(device); in_flight(1); |b| {
                let cell = b.input::<u32>(rows);
                let cell2 = b.input::<u32>(rows);
                let owner = b.deferred::<Phase, LastWriter>(cells);
                let _w = gpu_task!(rows, deferred(&mut owner), |i| {
                    owner[cell[i]] = match i % 3u32 {
                        0u32 => Phase::Run,
                        1u32 => Phase::Done,
                        _ => Phase::Idle,
                    };
                });
                let seen = gpu_task!(cells, |k| -> Phase { owner[k] });
                PhaseHandles { cell, cell2, owner, seen }
            })
        }
    };
}

/// Two writers of one target, then a reader: the last writer's value wins.
macro_rules! define_phase_two {
    ($build:ident, $device:ty) => {
        fn $build(
            device: &Arc<$device>,
            rows: u32,
            cells: u32,
        ) -> Result<(Batch<$device>, PhaseHandles), Error> {
            gpu_batch!("deferred_enum_two", on(device); in_flight(1); |b| {
                let cell = b.input::<u32>(rows);
                let cell2 = b.input::<u32>(rows);
                let owner = b.deferred::<Phase, LastWriter>(cells);
                let _w = gpu_task!(rows, deferred(&mut owner), |i| {
                    owner[cell[i]] = match i % 3u32 {
                        0u32 => Phase::Run,
                        1u32 => Phase::Done,
                        _ => Phase::Idle,
                    };
                });
                let _w2 = gpu_task!(rows, deferred(&mut owner), |i| {
                    owner[cell2[i]] = match i % 4u32 {
                        0u32 => Phase::Done,
                        1u32 => Phase::Idle,
                        _ => Phase::Run,
                    };
                });
                let seen = gpu_task!(cells, |k| -> Phase { owner[k] });
                PhaseHandles { cell, cell2, owner, seen }
            })
        }
    };
}

/// A reader before the writer: carried into the next frame.
macro_rules! define_phase_carried {
    ($build:ident, $device:ty) => {
        fn $build(
            device: &Arc<$device>,
            rows: u32,
            cells: u32,
        ) -> Result<(Batch<$device>, PhaseHandles), Error> {
            gpu_batch!("deferred_enum_carried", on(device); in_flight(1); |b| {
                let cell = b.input::<u32>(rows);
                let cell2 = b.input::<u32>(1u32);
                let owner = b.deferred::<Phase, LastWriter>(cells);
                let seen = gpu_task!(cells, |k| -> Phase { owner[k] });
                let _w = gpu_task!(rows, deferred(&mut owner), |i| {
                    owner[cell[i]] = match i % 3u32 {
                        0u32 => Phase::Run,
                        1u32 => Phase::Done,
                        _ => Phase::Idle,
                    };
                });
                PhaseHandles { cell, cell2, owner, seen }
            })
        }
    };
}

/// A writer and `b.flush`, with nothing that reads.
macro_rules! define_phase_flush {
    ($build:ident, $device:ty) => {
        fn $build(
            device: &Arc<$device>,
            rows: u32,
            cells: u32,
        ) -> Result<(Batch<$device>, PhaseHandles), Error> {
            gpu_batch!("deferred_enum_flush", on(device); in_flight(1); |b| {
                let cell = b.input::<u32>(rows);
                let cell2 = b.input::<u32>(1u32);
                let owner = b.deferred::<Phase, LastWriter>(cells);
                let seen = b.input::<Phase>(1u32);
                let _w = gpu_task!(rows, deferred(&mut owner), |i| {
                    owner[cell[i]] = match i % 3u32 {
                        0u32 => Phase::Run,
                        1u32 => Phase::Done,
                        _ => Phase::Idle,
                    };
                });
                b.flush(&owner);
                PhaseHandles { cell, cell2, owner, seen }
            })
        }
    };
}

define_phase_same!(phase_same_cpu, CpuDevice);
define_phase_same!(phase_same_gpu, HeadlessDevice);
define_phase_two!(phase_two_cpu, CpuDevice);
define_phase_two!(phase_two_gpu, HeadlessDevice);
define_phase_carried!(phase_carried_cpu, CpuDevice);
define_phase_carried!(phase_carried_gpu, HeadlessDevice);
define_phase_flush!(phase_flush_cpu, CpuDevice);
define_phase_flush!(phase_flush_gpu, HeadlessDevice);

#[derive(Clone, Copy, PartialEq)]
enum PhaseCase {
    Same,
    Two,
    Carried,
    Flush,
}

/// Four frames of one case, the whole reader result and the whole target against a host loop.
fn check_phase<D: BatchDevice>(
    mut batch: Batch<D>,
    h: &PhaseHandles,
    rows: u32,
    cells: u32,
    case: PhaseCase,
) {
    let mut model = vec![Phase::Idle; cells as usize];
    for seed in 0..4 {
        let (p1, p2) = (places(rows, cells, seed), places(rows, cells, seed + 20));
        let before = model.clone();
        phase_loop(&mut model, &p1, phase_one);
        if case == PhaseCase::Two {
            phase_loop(&mut model, &p2, phase_two);
        }
        let (seen, owner) = block_on(async {
            let mut frame = batch.begin().await?;
            frame.write(&h.cell, &p1)?;
            if case == PhaseCase::Two {
                frame.write(&h.cell2, &p2)?;
            }
            let seen = if matches!(case, PhaseCase::Same | PhaseCase::Two | PhaseCase::Carried) {
                Some(frame.ticket(&h.seen)?)
            } else {
                None
            };
            let owner = if case == PhaseCase::Carried {
                None
            } else {
                Some(frame.ticket(&h.owner)?)
            };
            let _submitted = frame.submit()?;
            let seen = match seen {
                Some(ticket) => ticket.await?,
                None => Vec::new(),
            };
            let owner = match owner {
                Some(ticket) => ticket.await?,
                None => Vec::new(),
            };
            Ok::<_, Error>((seen, owner))
        })
        .unwrap();
        let what = format!("frame {seed}, {rows} rows over {cells} cells");
        match case {
            PhaseCase::Carried => assert_eq!(seen, before, "carried reader, {what}"),
            PhaseCase::Flush => assert_eq!(owner, model, "flushed target, {what}"),
            PhaseCase::Same | PhaseCase::Two => {
                assert_eq!(seen, model, "reader, {what}");
                assert_eq!(owner, model, "target, {what}");
            }
        }
    }
}

#[test]
fn twin_enum_target_same_frame_reader() {
    let device = Arc::new(CpuDevice::new());
    for (rows, cells) in CASES {
        let (batch, h) = phase_same_cpu(&device, rows, cells).unwrap();
        check_phase(batch, &h, rows, cells, PhaseCase::Same);
    }
}

#[test]
fn twin_enum_target_carried_into_the_next_frame() {
    let device = Arc::new(CpuDevice::new());
    for (rows, cells) in CASES {
        let (batch, h) = phase_carried_cpu(&device, rows, cells).unwrap();
        check_phase(batch, &h, rows, cells, PhaseCase::Carried);
    }
}

#[test]
fn twin_enum_target_after_a_flush() {
    let device = Arc::new(CpuDevice::new());
    for (rows, cells) in CASES {
        let (batch, h) = phase_flush_cpu(&device, rows, cells).unwrap();
        check_phase(batch, &h, rows, cells, PhaseCase::Flush);
    }
}

#[test]
fn twin_enum_target_two_writers_the_last_wins() {
    let device = Arc::new(CpuDevice::new());
    for (rows, cells) in CASES {
        let (batch, h) = phase_two_cpu(&device, rows, cells).unwrap();
        check_phase(batch, &h, rows, cells, PhaseCase::Two);
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_enum_target_same_frame_reader() {
    let device = private_device();
    for (rows, cells) in CASES {
        let (batch, h) = phase_same_gpu(&device, rows, cells).unwrap();
        check_phase(batch, &h, rows, cells, PhaseCase::Same);
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_enum_target_carried_into_the_next_frame() {
    let device = private_device();
    for (rows, cells) in CASES {
        let (batch, h) = phase_carried_gpu(&device, rows, cells).unwrap();
        check_phase(batch, &h, rows, cells, PhaseCase::Carried);
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_enum_target_after_a_flush() {
    let device = private_device();
    for (rows, cells) in CASES {
        let (batch, h) = phase_flush_gpu(&device, rows, cells).unwrap();
        check_phase(batch, &h, rows, cells, PhaseCase::Flush);
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_enum_target_two_writers_the_last_wins() {
    let device = private_device();
    for (rows, cells) in CASES {
        let (batch, h) = phase_two_gpu(&device, rows, cells).unwrap();
        check_phase(batch, &h, rows, cells, PhaseCase::Two);
    }
}

// ---- a carried enum target: a ticket, a host write, a dispatch and a resize (m14.d1enum, fix round 1) ----

#[derive(Clone, Copy)]
struct PhaseSized {
    k: Param<u32>,
    cell: Stage<u32, D1>,
    owner: Stage<Phase, D1>,
}

/// The writer alone: the target is carried (no stage reads it), and its cells follow `k`.
macro_rules! define_phase_sized {
    ($build:ident, $device:ty) => {
        fn $build(
            device: &Arc<$device>,
            rows: u32,
            cells: u32,
        ) -> Result<(Batch<$device>, PhaseSized), Error> {
            gpu_batch!("deferred_enum_sized", on(device); in_flight(1); |b| {
                let k = b.param::<u32>(cells);
                let cell = b.input::<u32>(rows);
                let owner = b.deferred::<Phase, LastWriter>(&k);
                let _w = gpu_task!(rows, deferred(&mut owner), |i| {
                    owner[cell[i]] = match i % 3u32 {
                        0u32 => Phase::Run,
                        1u32 => Phase::Done,
                        _ => Phase::Idle,
                    };
                });
                PhaseSized { k, cell, owner }
            })
        }
    };
}

define_phase_sized!(phase_sized_cpu, CpuDevice);
define_phase_sized!(phase_sized_gpu, HeadlessDevice);

/// One frame of `phase_sized`: `set` the cells when given, `write` the host data when given, write the places and read the
/// target through a ticket when `read`.
fn phase_sized_frame<D: BatchDevice>(
    batch: &mut Batch<D>,
    h: &PhaseSized,
    cells: Option<u32>,
    host: Option<&[Phase]>,
    place: &[u32],
    read: bool,
) -> Option<Vec<Phase>> {
    block_on(async {
        let mut frame = batch.begin().await?;
        if let Some(cells) = cells {
            frame.set(&h.k, cells)?;
        }
        if let Some(host) = host {
            frame.write(&h.owner, host)?;
        }
        frame.write(&h.cell, place)?;
        let ticket = if read {
            Some(frame.ticket(&h.owner)?)
        } else {
            None
        };
        let _submitted = frame.submit()?;
        match ticket {
            Some(ticket) => Ok::<_, Error>(Some(ticket.await?)),
            None => Ok(None),
        }
    })
    .unwrap()
}

fn check_phase_sized<D: BatchDevice>(mut batch: Batch<D>, h: &PhaseSized, rows: u32) {
    let cells = 40_u32;
    let mut model = vec![Phase::Idle; cells as usize];
    // A ticket of a carried target: the spare sync merges frame 1's pending writes and this frame's.
    let p1 = places(rows, cells, 1);
    phase_loop(&mut model, &p1, phase_one);
    assert_eq!(
        phase_sized_frame(&mut batch, h, None, None, &p1, false),
        None
    );
    let p2 = places(rows, cells, 2);
    phase_loop(&mut model, &p2, phase_one);
    assert_eq!(
        phase_sized_frame(&mut batch, h, None, None, &p2, true).unwrap(),
        model,
        "ticket of a carried target"
    );
    // Frame 3 leaves writes pending; frame 4 writes the whole target from the host: nothing of frame 3 comes back.
    phase_sized_frame(&mut batch, h, None, None, &places(rows, cells, 3), false);
    let host: Vec<Phase> = (0..cells)
        .map(|k| [Phase::Done, Phase::Run, Phase::Idle][(k % 3) as usize])
        .collect();
    let p4 = places(rows, cells, 4);
    let mut model = host.clone();
    phase_loop(&mut model, &p4, phase_one);
    assert_eq!(
        phase_sized_frame(&mut batch, h, None, Some(&host), &p4, true).unwrap(),
        model,
        "host write over what was pending"
    );
    // `dispatch()` runs the frame of the data as it stands, and `read` returns the target merged: two loops over p5.
    let p5 = places(rows, cells, 5);
    phase_sized_frame(&mut batch, h, None, None, &p5, false);
    phase_loop(&mut model, &p5, phase_one);
    phase_loop(&mut model, &p5, phase_one);
    let blocking = batch.dispatch().unwrap();
    assert_eq!(blocking.read(&h.owner).unwrap(), model, "dispatch");
    // A target resize under pending writes: the new cells read as the variant of word 0, and nothing pending appears.
    phase_sized_frame(&mut batch, h, None, None, &places(rows, cells, 6), false);
    let p7 = places(rows, 25, 7);
    let mut small = vec![Phase::Idle; 25];
    phase_loop(&mut small, &p7, phase_one);
    assert_eq!(
        phase_sized_frame(&mut batch, h, Some(25), None, &p7, true).unwrap(),
        small,
        "40 cells to 25"
    );
    let p8 = places(rows, 60, 8);
    let mut big = vec![Phase::Idle; 60];
    phase_loop(&mut big, &p8, phase_one);
    assert_eq!(
        phase_sized_frame(&mut batch, h, Some(60), None, &p8, true).unwrap(),
        big,
        "25 cells to 60"
    );
}

#[test]
fn twin_enum_target_carried_ticket_host_write_dispatch_and_resize() {
    let device = Arc::new(CpuDevice::new());
    let (batch, h) = phase_sized_cpu(&device, 500, 40).unwrap();
    check_phase_sized(batch, &h, 500);
}

#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_enum_target_carried_ticket_host_write_dispatch_and_resize() {
    let device = private_device();
    let (batch, h) = phase_sized_gpu(&device, 500, 40).unwrap();
    check_phase_sized(batch, &h, 500);
}

/// A fixed small case: six rows to one cell store Run, Done, Idle, Run, Done, Idle, so the last row stores the variant of
/// word 0 after non-zero stores. The cell must read Idle, not the earlier Done.
fn check_phase_word_zero_last<D: BatchDevice>(mut batch: Batch<D>, h: &PhaseHandles) {
    // Six rows at cell 0: rows 0..6 store Run, Done, Idle, Run, Done, Idle: the last row is Idle.
    let place = [0_u32; 6];
    let mut model = vec![Phase::Idle; 3];
    phase_loop(&mut model, &place, phase_one);
    let (seen, owner) = block_on(async {
        let mut frame = batch.begin().await?;
        frame.write(&h.cell, &place)?;
        let seen = frame.ticket(&h.seen)?;
        let owner = frame.ticket(&h.owner)?;
        let _submitted = frame.submit()?;
        Ok::<_, Error>((seen.await?, owner.await?))
    })
    .unwrap();
    assert_eq!(model[0], Phase::Idle);
    assert_eq!(seen, model);
    assert_eq!(owner, model);
}

#[test]
fn twin_enum_target_last_row_stores_word_zero_after_nonzero_stores() {
    let device = Arc::new(CpuDevice::new());
    let (batch, h) = phase_same_cpu(&device, 6, 3).unwrap();
    check_phase_word_zero_last(batch, &h);
}

#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_enum_target_last_row_stores_word_zero_after_nonzero_stores() {
    let device = private_device();
    let (batch, h) = phase_same_gpu(&device, 6, 3).unwrap();
    check_phase_word_zero_last(batch, &h);
}
