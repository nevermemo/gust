//! A fused pair of stages (pf.sib M, slice 1): one kernel with two outputs from two free 1-D stages that share their
//! inputs, written by hand through the hidden `fused(..)` clause (`gpu_batch!` writes it itself for the pairs it groups,
//! see `grouped.rs`; the unfused builds here say `fuse(off);`).
//!
//! The batch has two inputs `x` and `y`, the pair `a` and `c` (`a = x + 2 y`, `c = x * y`), and a later stage `d` that
//! reads the second output (`d = c + 1`). Every fused build is set beside the same batch written as separate stages
//! (`gpu_batch!`): their results are equal element for element on every frame, `stages()` and `report()` are equal on the
//! CPU twin and the GPU (they describe the stages as written; only frame timing names the pair `a+c`), and a device
//! opened with a storage-buffer limit below the fused kernel's count runs the two members instead.
//!
//! The `twin_` tests run on the CPU twin, which does not fuse unless a test makes it (`CpuDevice::fusing`, hidden): then it
//! runs the fused kernel, whole buffers against the members'. The `gpu_` tests are
//! `#[ignore]`d like the example's other GPU tests and run in full verification on the adapter the environment selects.

#![allow(clippy::too_many_arguments, clippy::type_complexity)]

use std::sync::Arc;

use batch_basics::app::block_on;
use gust::batch::{Batch, BatchDevice, D1, Error, FrameTiming, Param, Stage};
use gust::cpu::CpuDevice;
use gust::{gpu_batch, gpu_task};
use gust_wgpu::HeadlessDevice;

/// The rows of the first frame.
const LEN: u32 = 1000;

#[derive(Clone, Copy)]
struct Handles {
    size: Param<u32>,
    x: Stage<u32, D1>,
    y: Stage<u32, D1>,
    a: Stage<u32, D1>,
    c: Stage<u32, D1>,
    d: Stage<u32, D1>,
}

/// The fused and the unfused build of the batch, on one device type, with `$depth` frames in flight.
macro_rules! define_builds {
    ($fused:ident, $plain:ident, $device:ty, $depth:tt) => {
        fn $fused(
            device: &Arc<$device>,
            level: FrameTiming,
        ) -> Result<(Batch<$device>, Handles), Error> {
            gust::batch::build("pair", device, $depth, |b| {
                b.frame_timing(level);
                b.next_name("size");
                let size = b.param::<u32>(LEN);
                b.next_name("x");
                let x = b.input::<u32, _>(&size);
                b.next_name("y");
                let y = b.input::<u32, _>(&size);
                let (a, c) = gpu_task!(
                    batch(b, "a"); fused("c");
                    &size, [x: Stage<u32>, y: Stage<u32>], |i| -> u32 { x[i] + y[i] * 2u32 },
                    &size, [x: Stage<u32>, y: Stage<u32>], |i| -> u32 { x[i] * y[i] }
                );
                let d = gpu_task!(batch(b, "d"); &size, [c: Stage<u32>], |i| -> u32 { c[i] + 1u32 });
                for handle in [&x, &y, &a, &c, &d] {
                    b.expose(handle);
                }
                Handles { size, x, y, a, c, d }
            })
        }

        fn $plain(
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

define_builds!(fused_cpu, plain_cpu, CpuDevice, 1);
define_builds!(fused_gpu, plain_gpu, HeadlessDevice, 1);
define_builds!(fused_gpu2, plain_gpu2, HeadlessDevice, 2);

/// The inputs of a frame of `n` rows.
fn inputs(n: u32, frame: u32) -> (Vec<u32>, Vec<u32>) {
    (
        (0..n).map(|i| (i * 7 + frame * 13) % 1000).collect(),
        (0..n).map(|i| (i * 3 + frame * 5 + 1) % 1000).collect(),
    )
}

/// The three results of a frame.
#[derive(Debug, PartialEq)]
struct Out {
    a: Vec<u32>,
    c: Vec<u32>,
    d: Vec<u32>,
}

/// The host model of the batch.
fn model(x: &[u32], y: &[u32]) -> Out {
    Out {
        a: x.iter().zip(y).map(|(x, y)| x + y * 2).collect(),
        c: x.iter().zip(y).map(|(x, y)| x * y).collect(),
        d: x.iter().zip(y).map(|(x, y)| x * y + 1).collect(),
    }
}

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
        Ok::<_, Error>(Out {
            a: a.await?,
            c: c.await?,
            d: d.await?,
        })
    })
    .unwrap()
}

/// The sizes of the frames of a resize: it grows, shrinks and grows again, so the fused kernel is made again each time.
const SIZES: [u32; 5] = [LEN, 257, 4096, 4096, 31];

/// Every frame of `SIZES` on both builds equals the model and the other build.
fn same_over_frames<D: BatchDevice>(
    fused: &mut Batch<D>,
    fh: &Handles,
    plain: &mut Batch<D>,
    ph: &Handles,
) where
    D::Buffer<u32>: 'static,
{
    for (number, &n) in SIZES.iter().enumerate() {
        let number = u32::try_from(number).unwrap();
        let (x, y) = inputs(n, number);
        let got = frame(fused, fh, n, number);
        assert_eq!(
            got,
            model(&x, &y),
            "frame {number} at {n} rows: against the model"
        );
        assert_eq!(
            got,
            frame(plain, ph, n, number),
            "frame {number} at {n} rows: fused against unfused"
        );
    }
}

/// A batch of two stages written as such is reported as two stages, whichever way it was built.
fn assert_described_alike<A: BatchDevice, B: BatchDevice>(left: &Batch<A>, right: &Batch<B>) {
    assert_eq!(left.stages(), right.stages());
    assert_eq!(left.report(), right.report());
    let names: Vec<String> = left.stages().into_iter().map(|stage| stage.name).collect();
    assert_eq!(names, ["a", "c", "d"], "the stages as written");
    let reads: Vec<Vec<String>> = left.stages().into_iter().map(|stage| stage.reads).collect();
    assert_eq!(
        reads,
        [vec!["x", "y"], vec!["x", "y"], vec!["c"]],
        "what each stage reads"
    );
    assert_eq!(left.report().stages, 3);
}

#[test]
fn twin_a_fused_pair_runs_as_its_members_and_equals_the_unfused_batch() {
    let device = Arc::new(CpuDevice::new());
    let (mut fused, fh) = fused_cpu(&device, FrameTiming::Off).unwrap();
    let (mut plain, ph) = plain_cpu(&device, FrameTiming::Off).unwrap();
    same_over_frames(&mut fused, &fh, &mut plain, &ph);
    assert_described_alike(&fused, &plain);
    assert_eq!(
        fused.pass_names(),
        ["a", "c", "d"],
        "a twin that does not fuse runs the members"
    );
}

fn private_device() -> Arc<HeadlessDevice> {
    let device = HeadlessDevice::new().unwrap_or_else(|error| {
        panic!("a GPU adapter is required; this test must not silently skip: {error}")
    });
    println!("fused adapter: {}", device.adapter_info().name);
    Arc::new(device)
}

/// A device whose limit of storage buffers per shader stage is lowered to `buffers` (`with_limits` may only lower).
fn device_with(buffers: u32) -> Arc<HeadlessDevice> {
    let opened = HeadlessDevice::new().expect("a GPU adapter is required");
    println!("fused adapter: {}", opened.adapter_info().name);
    let mut limits = opened.limits().clone();
    limits.max_storage_buffers_per_shader_stage = buffers;
    Arc::new(
        opened
            .with_limits(limits)
            .expect("a lowered limit is accepted"),
    )
}

/// The names of the passes of one timed frame, in order; `None` on an adapter without timestamp queries.
fn pass_names(batch: &mut Batch<HeadlessDevice>, h: &Handles) -> Option<Vec<String>> {
    batch.frame_timing()?;
    let (x, y) = inputs(LEN, 0);
    let time = block_on(async {
        let mut run = batch.begin().await?;
        run.set(&h.size, LEN)?;
        run.write(&h.x, &x)?;
        run.write(&h.y, &y)?;
        let ticket = run.ticket(&h.d)?;
        let time = run.time();
        let _submitted = run.submit()?;
        ticket.await?;
        Ok::<_, Error>(time)
    })
    .unwrap();
    let times = block_on(time).unwrap().expect("a timed frame has a time");
    Some(
        times
            .passes
            .iter()
            .map(|pass| pass.stages.join(","))
            .collect(),
    )
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_a_fused_pair_equals_the_unfused_batch_and_the_twin_over_every_frame() {
    let device = private_device();
    let (mut fused, fh) = fused_gpu(&device, FrameTiming::Off).unwrap();
    let (mut plain, ph) = plain_gpu(&device, FrameTiming::Off).unwrap();
    same_over_frames(&mut fused, &fh, &mut plain, &ph);
    let twin = Arc::new(CpuDevice::new());
    let (mut twin_batch, th) = fused_cpu(&twin, FrameTiming::Off).unwrap();
    for (number, &n) in SIZES.iter().enumerate() {
        let number = u32::try_from(number).unwrap();
        assert_eq!(
            frame(&mut fused, &fh, n, number),
            frame(&mut twin_batch, &th, n, number),
            "frame {number}: GPU against the twin"
        );
    }
    // Both devices describe the stages as written, after the same frames.
    assert_described_alike(&fused, &twin_batch);
    assert_described_alike(&fused, &plain);
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_frame_timing_names_the_pair_and_the_description_does_not() {
    let device = private_device();
    let (mut fused, fh) = fused_gpu(&device, FrameTiming::Passes).unwrap();
    let (mut plain, ph) = plain_gpu(&device, FrameTiming::Passes).unwrap();
    // What does not need a timestamp comes first: the description never says a+c, on any adapter.
    assert_eq!(
        fused.stages(),
        plain.stages(),
        "the description never says a+c"
    );
    assert_eq!(fused.report(), plain.report());
    let Some(names) = pass_names(&mut fused, &fh) else {
        no_timestamps("the pass names were not checked");
        return;
    };
    assert_eq!(
        names,
        ["a+c", "d"],
        "one pass for the pair, then the later stage"
    );
    assert_eq!(
        pass_names(&mut plain, &ph).expect("timestamps"),
        ["a", "c", "d"],
        "the unfused batch has a pass per stage"
    );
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

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_a_device_limited_below_the_fused_count_runs_the_members() {
    // The members bind three buffers each (two inputs and a result); the fused kernel binds four.
    let device = device_with(3);
    let (mut fused, fh) = fused_gpu(&device, FrameTiming::Passes).unwrap();
    let (mut plain, ph) = plain_gpu(&device, FrameTiming::Off).unwrap();
    same_over_frames(&mut fused, &fh, &mut plain, &ph);
    assert_eq!(fused.stages(), plain.stages());
    match pass_names(&mut fused, &fh) {
        Some(names) => assert_eq!(names, ["a", "c", "d"], "the members, not the fused kernel"),
        None => no_timestamps("the members' pass names were not checked"),
    }
    // The same batch on a device with the room runs the one kernel.
    let roomy = device_with(4);
    let (mut fused, fh) = fused_gpu(&roomy, FrameTiming::Passes).unwrap();
    match pass_names(&mut fused, &fh) {
        Some(names) => assert_eq!(names, ["a+c", "d"]),
        None => no_timestamps("the roomy device's pass names were not checked"),
    }
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_in_flight_two_frames_of_a_fused_pair_keep_their_own_results() {
    let device = private_device();
    let (mut fused, fh) = fused_gpu2(&device, FrameTiming::Off).unwrap();
    let (mut plain, ph) = plain_gpu2(&device, FrameTiming::Off).unwrap();
    for (batch, h) in [(&mut fused, &fh), (&mut plain, &ph)] {
        let ((x0, y0), (x1, y1)) = (inputs(LEN, 0), inputs(LEN, 1));
        let (first, second) = block_on(async {
            let mut run = batch.begin().await?;
            run.write(&h.x, &x0)?;
            run.write(&h.y, &y0)?;
            let first = (run.ticket(&h.a)?, run.ticket(&h.c)?);
            let _one = run.submit()?;
            // The second frame is recorded while the first may still run.
            let mut run = batch.begin().await?;
            run.write(&h.x, &x1)?;
            run.write(&h.y, &y1)?;
            let second = (run.ticket(&h.a)?, run.ticket(&h.c)?);
            let _two = run.submit()?;
            Ok::<_, Error>((
                (first.0.await?, first.1.await?),
                (second.0.await?, second.1.await?),
            ))
        })
        .unwrap();
        let (want0, want1) = (model(&x0, &y0), model(&x1, &y1));
        assert_eq!(first, (want0.a, want0.c), "the first frame");
        assert_eq!(second, (want1.a, want1.c), "the second frame");
    }
}

/// The same pair over `f32` with arithmetic (`a * b + c`): fused against unfused on the GPU, bit for bit. A difference is
/// a finding to report (edge-case policy, D39), not one to chase.
macro_rules! define_float_builds {
    ($fused:ident, $plain:ident) => {
        fn $fused(
            device: &Arc<HeadlessDevice>,
        ) -> Result<(Batch<HeadlessDevice>, [Stage<f32, D1>; 5]), Error> {
            gust::batch::build("floats", device, 1, |b| {
                b.next_name("x");
                let x = b.input::<f32, _>(LEN);
                b.next_name("y");
                let y = b.input::<f32, _>(LEN);
                b.next_name("z");
                let z = b.input::<f32, _>(LEN);
                let (p, q) = gpu_task!(
                    batch(b, "p"); fused("q");
                    LEN, [x: Stage<f32>, y: Stage<f32>, z: Stage<f32>], |i| -> f32 { x[i] * y[i] + z[i] },
                    LEN, [x: Stage<f32>, y: Stage<f32>, z: Stage<f32>], |i| -> f32 { x[i] - y[i] * z[i] }
                );
                for handle in [&x, &y, &z, &p, &q] {
                    b.expose(handle);
                }
                [x, y, z, p, q]
            })
        }

        fn $plain(
            device: &Arc<HeadlessDevice>,
        ) -> Result<(Batch<HeadlessDevice>, [Stage<f32, D1>; 5]), Error> {
            gpu_batch!("floats", on(device); in_flight(1); fuse(off); |b| {
                let x = b.input::<f32>(LEN);
                let y = b.input::<f32>(LEN);
                let z = b.input::<f32>(LEN);
                let p = gpu_task!(LEN, |i| -> f32 { x[i] * y[i] + z[i] });
                let q = gpu_task!(LEN, |i| -> f32 { x[i] - y[i] * z[i] });
                [x, y, z, p, q]
            })
        }
    };
}

define_float_builds!(floats_fused, floats_plain);

fn float_frame(batch: &mut Batch<HeadlessDevice>, h: &[Stage<f32, D1>; 5]) -> (Vec<u32>, Vec<u32>) {
    let column = |k: u32| -> Vec<f32> {
        (0..LEN)
            .map(|i| ((i * (k + 3) + 11 * k) % 997) as f32 * 0.0137 - 3.1)
            .collect()
    };
    block_on(async {
        let mut run = batch.begin().await?;
        for (k, handle) in h[..3].iter().enumerate() {
            run.write(handle, &column(u32::try_from(k).unwrap()))?;
        }
        let (p, q) = (run.ticket(&h[3])?, run.ticket(&h[4])?);
        let _submitted = run.submit()?;
        let bits = |values: Vec<f32>| values.into_iter().map(f32::to_bits).collect::<Vec<u32>>();
        Ok::<_, Error>((bits(p.await?), bits(q.await?)))
    })
    .unwrap()
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_an_f32_pair_with_arithmetic_equals_the_unfused_batch_bit_for_bit() {
    let device = private_device();
    let (mut fused, fh) = floats_fused(&device).unwrap();
    let (mut plain, ph) = floats_plain(&device).unwrap();
    assert_eq!(float_frame(&mut fused, &fh), float_frame(&mut plain, &ph));
}

#[test]
fn twin_the_fused_kernel_on_the_cpu_equals_its_members_over_whole_buffers() {
    // `fusing()` makes the CPU twin run the fused kernel instead of the two stages as written: 1000 rows, a count that
    // is not a multiple of the workgroup size (257), no rows at all, and the first size again.
    let device = Arc::new(CpuDevice::new().fusing());
    let members = Arc::new(CpuDevice::new());
    let (mut fused, fh) = fused_cpu(&device, FrameTiming::Off).unwrap();
    let (mut plain, ph) = plain_cpu(&members, FrameTiming::Off).unwrap();
    for (number, &n) in [LEN, 257, 0, LEN].iter().enumerate() {
        let number = u32::try_from(number).unwrap();
        let (x, y) = inputs(n, number);
        let got = frame(&mut fused, &fh, n, number);
        assert_eq!(
            got,
            model(&x, &y),
            "frame {number} at {n} rows: against the model"
        );
        assert_eq!(
            got,
            frame(&mut plain, &ph, n, number),
            "frame {number} at {n} rows: the fused kernel against its members"
        );
    }
    assert_described_alike(&fused, &plain);
    assert_eq!(
        fused.pass_names(),
        ["a+c", "d"],
        "the twin ran the fused kernel"
    );
    assert_eq!(
        plain.pass_names(),
        ["a", "c", "d"],
        "the plain build is the stages as written"
    );
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_a_fused_pair_past_the_dispatch_limit_equals_the_unfused_batch() {
    // 2^24 rows at 256 per workgroup is 65536 workgroups, one past the per-dimension limit: the launch takes the split
    // variant of the fused kernel.
    let device = private_device();
    let (mut fused, fh) = fused_gpu(&device, FrameTiming::Off).unwrap();
    let (mut plain, ph) = plain_gpu(&device, FrameTiming::Off).unwrap();
    let n = 1u32 << 24;
    let (x, y) = inputs(n, 0);
    let got = frame(&mut fused, &fh, n, 0);
    assert!(
        got == model(&x, &y),
        "2^24 rows: the fused pair against the model"
    );
    assert!(
        got == frame(&mut plain, &ph, n, 0),
        "2^24 rows: fused against unfused"
    );
}

/// The struct row of the candidates' shape: a pair that reads one shared `Row` input and returns a `u32` and a `Row`.
#[derive(Clone, Copy, Debug, PartialEq, gust::GpuStruct)]
#[repr(C)]
struct Row {
    life: f32,
    flags: u32,
    tag: u32,
}

type RowHandles = (Stage<Row, D1>, Stage<u32, D1>, Stage<Row, D1>);

macro_rules! define_row_builds {
    ($fused:ident, $plain:ident, $device:ty) => {
        fn $fused(device: &Arc<$device>) -> Result<(Batch<$device>, RowHandles), Error> {
            gust::batch::build("rows", device, 1, |b| {
                b.next_name("rows");
                let rows = b.input::<Row, _>(LEN);
                let (p, r) = gpu_task!(
                    batch(b, "p"); fused("r"); enums { pub struct Row { pub life: f32, pub flags: u32, pub tag: u32 } }
                    LEN, [rows: Stage<Row>], |i| -> u32 { (rows[i].flags + 3u32) * (rows[i].tag + 7u32) },
                    LEN, [rows: Stage<Row>], |i| -> Row { Row { life: rows[i].life, flags: rows[i].tag, tag: rows[i].flags } }
                );
                for handle in [&p] {
                    b.expose(handle);
                }
                b.expose(&rows);
                b.expose(&r);
                (rows, p, r)
            })
        }

        fn $plain(device: &Arc<$device>) -> Result<(Batch<$device>, RowHandles), Error> {
            gust::batch::build("rows", device, 1, |b| {
                b.next_name("rows");
                let rows = b.input::<Row, _>(LEN);
                let p = gpu_task!(batch(b, "p"); enums { pub struct Row { pub life: f32, pub flags: u32, pub tag: u32 } }
                    LEN, [rows: Stage<Row>], |i| -> u32 { (rows[i].flags + 3u32) * (rows[i].tag + 7u32) });
                let r = gpu_task!(batch(b, "r"); enums { pub struct Row { pub life: f32, pub flags: u32, pub tag: u32 } }
                    LEN, [rows: Stage<Row>], |i| -> Row { Row { life: rows[i].life, flags: rows[i].tag, tag: rows[i].flags } });
                for handle in [&p] {
                    b.expose(handle);
                }
                b.expose(&rows);
                b.expose(&r);
                (rows, p, r)
            })
        }
    };
}

define_row_builds!(rows_fused_cpu, rows_plain_cpu, CpuDevice);
define_row_builds!(rows_fused_gpu, rows_plain_gpu, HeadlessDevice);

fn row_frame<D: BatchDevice>(batch: &mut Batch<D>, h: &RowHandles) -> (Vec<u32>, Vec<Row>)
where
    D::Buffer<u32>: 'static,
    D::Buffer<Row>: 'static,
{
    let input: Vec<Row> = (0..LEN)
        .map(|i| Row {
            life: (i % 61) as f32 * 0.125,
            flags: (i * 7 + 14) % 1000,
            tag: (i * 3 + 5) % 1000,
        })
        .collect();
    block_on(async {
        let mut run = batch.begin().await?;
        run.write(&h.0, &input)?;
        let (p, r) = (run.ticket(&h.1)?, run.ticket(&h.2)?);
        let _submitted = run.submit()?;
        Ok::<_, Error>((p.await?, r.await?))
    })
    .unwrap()
}

fn row_model() -> (Vec<u32>, Vec<Row>) {
    let rows = (0..LEN).map(|i| Row {
        life: (i % 61) as f32 * 0.125,
        flags: (i * 7 + 14) % 1000,
        tag: (i * 3 + 5) % 1000,
    });
    let p = rows
        .clone()
        .map(|row| (row.flags + 3) * (row.tag + 7))
        .collect();
    let r = rows
        .map(|row| Row {
            life: row.life,
            flags: row.tag,
            tag: row.flags,
        })
        .collect();
    (p, r)
}

#[test]
fn twin_a_pair_over_a_shared_row_input_runs_the_fused_kernel_and_equals_its_members() {
    let (mut fused, fh) = rows_fused_cpu(&Arc::new(CpuDevice::new().fusing())).unwrap();
    let (mut plain, ph) = rows_plain_cpu(&Arc::new(CpuDevice::new())).unwrap();
    let got = row_frame(&mut fused, &fh);
    assert_eq!(got, row_model(), "against the model");
    assert_eq!(
        got,
        row_frame(&mut plain, &ph),
        "the fused kernel against its members"
    );
    assert_eq!(fused.pass_names(), ["p+r"], "the twin ran the fused kernel");
    assert_eq!(plain.pass_names(), ["p", "r"]);
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_a_pair_over_a_shared_row_input_equals_the_unfused_batch_and_the_twin() {
    let device = private_device();
    let (mut fused, fh) = rows_fused_gpu(&device).unwrap();
    let (mut plain, ph) = rows_plain_gpu(&device).unwrap();
    let got = row_frame(&mut fused, &fh);
    assert_eq!(got, row_model(), "against the model");
    assert_eq!(got, row_frame(&mut plain, &ph), "fused against unfused");
    let (mut twin, th) = rows_fused_cpu(&Arc::new(CpuDevice::new().fusing())).unwrap();
    assert_eq!(twin.pass_names(), ["p+r"], "the twin ran the fused kernel");
    assert_eq!(
        got,
        row_frame(&mut twin, &th),
        "against the twin's fused kernel"
    );
}

// ---- a chain: the second stage reads the first one's result at its own index (m14.pfcm) ----

/// `p = x + 2 y`, `q = p * y + 1` (the chain), and a later stage `d = p + q` that reads both results: the first stage's
/// result is still stored and readable by ticket and by a later stage.
type ChainHandles = (
    Param<u32>,
    Stage<u32, D1>,
    Stage<u32, D1>,
    Stage<u32, D1>,
    Stage<u32, D1>,
    Stage<u32, D1>,
);

macro_rules! define_chain_builds {
    ($fused:ident, $plain:ident, $device:ty) => {
        fn $fused(device: &Arc<$device>) -> Result<(Batch<$device>, ChainHandles), Error> {
            gust::batch::build("chain", device, 1, |b| {
                b.next_name("size");
                let size = b.param::<u32>(LEN);
                b.next_name("x");
                let x = b.input::<u32, _>(&size);
                b.next_name("y");
                let y = b.input::<u32, _>(&size);
                let (p, q) = gpu_task!(
                    batch(b, "p"); fused("q", chain);
                    &size, [x: Stage<u32>, y: Stage<u32>], |i| -> u32 { x[i] + y[i] * 2u32 },
                    &size, [p: Stage<u32>, y: Stage<u32>], |i| -> u32 { p[i] * y[i] + 1u32 }
                );
                let d = gpu_task!(batch(b, "d"); &size, [p: Stage<u32>, q: Stage<u32>], |i| -> u32 { p[i] + q[i] });
                for handle in [&x, &y, &p, &q, &d] {
                    b.expose(handle);
                }
                (size, x, y, p, q, d)
            })
        }

        fn $plain(device: &Arc<$device>) -> Result<(Batch<$device>, ChainHandles), Error> {
            gpu_batch!("chain", on(device); in_flight(1); fuse(off); |b| {
                let size = b.param::<u32>(LEN);
                let x = b.input::<u32>(&size);
                let y = b.input::<u32>(&size);
                let p = gpu_task!(&size, |i| -> u32 { x[i] + y[i] * 2u32 });
                let q = gpu_task!(&size, |i| -> u32 { p[i] * y[i] + 1u32 });
                let d = gpu_task!(&size, |i| -> u32 { p[i] + q[i] });
                (size, x, y, p, q, d)
            })
        }
    };
}

define_chain_builds!(chain_fused_cpu, chain_plain_cpu, CpuDevice);
define_chain_builds!(chain_fused_gpu, chain_plain_gpu, HeadlessDevice);

/// One frame of `n` rows: the results `p`, `q` and `d`.
fn chain_frame<D: BatchDevice>(
    batch: &mut Batch<D>,
    h: &ChainHandles,
    n: u32,
    number: u32,
) -> (Vec<u32>, Vec<u32>, Vec<u32>)
where
    D::Buffer<u32>: 'static,
{
    let (x, y) = inputs(n, number);
    block_on(async {
        let mut run = batch.begin().await?;
        run.set(&h.0, n)?;
        run.write(&h.1, &x)?;
        run.write(&h.2, &y)?;
        let (p, q, d) = (run.ticket(&h.3)?, run.ticket(&h.4)?, run.ticket(&h.5)?);
        let _submitted = run.submit()?;
        Ok::<_, Error>((p.await?, q.await?, d.await?))
    })
    .unwrap()
}

/// The host model of the chain.
fn chain_model(n: u32, number: u32) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let (x, y) = inputs(n, number);
    let p: Vec<u32> = x.iter().zip(&y).map(|(x, y)| x + y * 2).collect();
    let q: Vec<u32> = p.iter().zip(&y).map(|(p, y)| p * y + 1).collect();
    let d = p.iter().zip(&q).map(|(p, q)| p + q).collect();
    (p, q, d)
}

#[test]
fn twin_the_fused_chain_on_the_cpu_equals_its_members_over_whole_buffers() {
    // 1000 rows, a count that is not a multiple of the workgroup size (257), no rows at all, and the first size again.
    let (mut fused, fh) = chain_fused_cpu(&Arc::new(CpuDevice::new().fusing())).unwrap();
    let (mut plain, ph) = chain_plain_cpu(&Arc::new(CpuDevice::new())).unwrap();
    assert_eq!(fused.pass_names(), ["p+q", "d"], "the twin ran the chain");
    assert_eq!(plain.pass_names(), ["p", "q", "d"]);
    for (number, n) in [LEN, 257, 0, LEN].into_iter().enumerate() {
        let number = u32::try_from(number).unwrap();
        let got = chain_frame(&mut fused, &fh, n, number);
        assert_eq!(got, chain_model(n, number), "frame {number} at {n} rows");
        assert_eq!(
            got,
            chain_frame(&mut plain, &ph, n, number),
            "frame {number}"
        );
    }
    // A twin that does not fuse runs the members of the fused clause as written.
    let (mut members, mh) = chain_fused_cpu(&Arc::new(CpuDevice::new())).unwrap();
    assert_eq!(members.pass_names(), ["p", "q", "d"]);
    assert_eq!(
        chain_frame(&mut members, &mh, LEN, 0),
        chain_model(LEN, 0),
        "the members of the fused clause"
    );
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_a_fused_chain_equals_the_unfused_batch_and_the_twin_over_every_frame() {
    let device = private_device();
    let (mut fused, fh) = chain_fused_gpu(&device).unwrap();
    let (mut plain, ph) = chain_plain_gpu(&device).unwrap();
    assert_eq!(
        fused.pass_names(),
        ["p+q", "d"],
        "the GPU runs the chain as one kernel"
    );
    assert_eq!(plain.pass_names(), ["p", "q", "d"]);
    let (mut reference, rh) = chain_plain_cpu(&Arc::new(CpuDevice::new())).unwrap();
    for (number, &n) in SIZES.iter().enumerate() {
        let number = u32::try_from(number).unwrap();
        let want = chain_frame(&mut reference, &rh, n, number);
        assert!(want == chain_model(n, number), "frame {number}: reference");
        assert!(
            chain_frame(&mut fused, &fh, n, number) == want,
            "frame {number}: fused chain against the twin"
        );
        assert!(
            chain_frame(&mut plain, &ph, n, number) == want,
            "frame {number}: unfused GPU against the twin"
        );
    }
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_the_producer_of_a_fused_chain_is_stored_and_readable_by_ticket_and_by_a_later_stage() {
    let device = private_device();
    let (mut fused, fh) = chain_fused_gpu(&device).unwrap();
    assert_eq!(fused.pass_names(), ["p+q", "d"]);
    let (p, q, d) = chain_frame(&mut fused, &fh, LEN, 3);
    let (want_p, want_q, want_d) = chain_model(LEN, 3);
    assert!(p == want_p, "the producer's own ticket");
    assert!(q == want_q, "the consumer's result");
    assert!(
        d == want_d,
        "a later stage that reads the producer and the consumer"
    );
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_a_fused_chain_past_the_dispatch_limit_equals_the_unfused_batch() {
    // 2^24 rows at 256 per workgroup is 65536 workgroups, one past the per-dimension limit: the launch takes the split
    // variant of the fused chain kernel.
    let device = private_device();
    let (mut fused, fh) = chain_fused_gpu(&device).unwrap();
    let (mut plain, ph) = chain_plain_gpu(&device).unwrap();
    assert_eq!(fused.pass_names(), ["p+q", "d"]);
    let n = 1u32 << 24;
    let got = chain_frame(&mut fused, &fh, n, 0);
    assert!(got == chain_model(n, 0), "2^24 rows: against the model");
    assert!(
        got == chain_frame(&mut plain, &ph, n, 0),
        "2^24 rows: fused against unfused"
    );
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_a_device_limited_below_the_fused_chain_count_runs_the_members() {
    // The members bind three buffers each; the fused chain binds four (two inputs and the two results).
    let device = device_with(3);
    let (mut fused, fh) = chain_fused_gpu(&device).unwrap();
    assert_eq!(
        fused.pass_names(),
        ["p", "q", "d"],
        "the members, not the fused chain"
    );
    for (number, &n) in SIZES.iter().enumerate() {
        let number = u32::try_from(number).unwrap();
        assert!(
            chain_frame(&mut fused, &fh, n, number) == chain_model(n, number),
            "frame {number}: the members' results"
        );
    }
    let roomy = device_with(4);
    let (fused, _) = chain_fused_gpu(&roomy).unwrap();
    assert_eq!(fused.pass_names(), ["p+q", "d"]);
}

/// `p = x * y`, `q = p + z` over `f32`: a product that ends the producer and a sum that starts the consumer, the shape
/// where one rounding and two differ (a contracted multiply-add).
type FloatChain = ([Stage<f32, D1>; 3], Stage<f32, D1>, Stage<f32, D1>);

macro_rules! define_float_chain_builds {
    ($fused:ident, $plain:ident, $device:ty) => {
        fn $fused(device: &Arc<$device>) -> Result<(Batch<$device>, FloatChain), Error> {
            gust::batch::build("float chain", device, 1, |b| {
                b.next_name("x");
                let x = b.input::<f32, _>(LEN);
                b.next_name("y");
                let y = b.input::<f32, _>(LEN);
                b.next_name("z");
                let z = b.input::<f32, _>(LEN);
                let (p, q) = gpu_task!(
                    batch(b, "p"); fused("q", chain);
                    LEN, [x: Stage<f32>, y: Stage<f32>], |i| -> f32 { x[i] * y[i] },
                    LEN, [p: Stage<f32>, z: Stage<f32>], |i| -> f32 { p[i] + z[i] }
                );
                for handle in [&x, &y, &z, &p, &q] {
                    b.expose(handle);
                }
                ([x, y, z], p, q)
            })
        }

        fn $plain(device: &Arc<$device>) -> Result<(Batch<$device>, FloatChain), Error> {
            gpu_batch!("float chain", on(device); in_flight(1); fuse(off); |b| {
                let x = b.input::<f32>(LEN);
                let y = b.input::<f32>(LEN);
                let z = b.input::<f32>(LEN);
                let p = gpu_task!(LEN, |i| -> f32 { x[i] * y[i] });
                let q = gpu_task!(LEN, |i| -> f32 { p[i] + z[i] });
                ([x, y, z], p, q)
            })
        }
    };
}

define_float_chain_builds!(float_chain_fused_cpu, float_chain_plain_cpu, CpuDevice);
define_float_chain_builds!(float_chain_fused_gpu, float_chain_plain_gpu, HeadlessDevice);

fn float_columns() -> [Vec<f32>; 3] {
    [0u32, 1, 2].map(|k| {
        (0..LEN)
            .map(|i| ((i * (k + 3) + 11 * k) % 997) as f32 * 0.0137 - 3.1)
            .collect()
    })
}

fn float_chain_frame<D: BatchDevice>(batch: &mut Batch<D>, h: &FloatChain) -> (Vec<u32>, Vec<u32>)
where
    D::Buffer<f32>: 'static,
{
    let columns = float_columns();
    block_on(async {
        let mut run = batch.begin().await?;
        for (handle, column) in h.0.iter().zip(&columns) {
            run.write(handle, column)?;
        }
        let (p, q) = (run.ticket(&h.1)?, run.ticket(&h.2)?);
        let _submitted = run.submit()?;
        let bits = |values: Vec<f32>| values.into_iter().map(f32::to_bits).collect::<Vec<u32>>();
        Ok::<_, Error>((bits(p.await?), bits(q.await?)))
    })
    .unwrap()
}

#[test]
fn twin_an_f32_chain_equals_its_members_bit_for_bit_and_the_shape_is_not_vacuous() {
    // Not vacuous: a good share of the rows round differently when the product and the sum are one rounding.
    let [x, y, z] = float_columns();
    let differing = (0..LEN as usize)
        .filter(|&i| x[i].mul_add(y[i], z[i]) != x[i] * y[i] + z[i])
        .count();
    assert!(
        differing > 50,
        "{differing} rows of {LEN} round differently"
    );
    let (mut fused, fh) = float_chain_fused_cpu(&Arc::new(CpuDevice::new().fusing())).unwrap();
    let (mut plain, ph) = float_chain_plain_cpu(&Arc::new(CpuDevice::new())).unwrap();
    assert_eq!(fused.pass_names(), ["p+q"]);
    assert!(
        float_chain_frame(&mut fused, &fh) == float_chain_frame(&mut plain, &ph),
        "twin: fused chain against its members, bit for bit"
    );
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_an_f32_chain_with_a_product_then_add_equals_the_unfused_batch_bit_for_bit() {
    let device = private_device();
    let (mut fused, fh) = float_chain_fused_gpu(&device).unwrap();
    let (mut plain, ph) = float_chain_plain_gpu(&device).unwrap();
    assert_eq!(fused.pass_names(), ["p+q"], "the GPU ran the chain");
    assert_eq!(plain.pass_names(), ["p", "q"]);
    let got = float_chain_frame(&mut fused, &fh);
    assert!(
        got == float_chain_frame(&mut plain, &ph),
        "GPU: fused chain against unfused, bit for bit"
    );
    // The twin fused against the twin unfused, bit for bit (each on its own arithmetic).
    let (mut tf, tfh) = float_chain_fused_cpu(&Arc::new(CpuDevice::new().fusing())).unwrap();
    let (mut tp, tph) = float_chain_plain_cpu(&Arc::new(CpuDevice::new())).unwrap();
    assert!(float_chain_frame(&mut tf, &tfh) == float_chain_frame(&mut tp, &tph));
}

/// More f32 chain shapes, read on the built kernel (the user's `fuse(on);`), each against the same block with
/// `fuse(off);`: the producer ends in a product `p = x * y` and the consumer is `p - z` or `p * w + z`; each shape is
/// written in the macro arm of its own.
type FloatShape = ([Stage<f32, D1>; 4], Stage<f32, D1>, Stage<f32, D1>);

/// One arm per shape: the consumer is written in the arm itself, so every name in it comes from one macro expansion.
macro_rules! define_float_shape_builds {
    (diff, $fused:ident, $plain:ident, $device:ty) => {
        fn $fused(device: &Arc<$device>) -> Result<(Batch<$device>, FloatShape), Error> {
            gpu_batch!("float shape", on(device); in_flight(1); fuse(on); |b| {
                let x = b.input::<f32>(LEN);
                let y = b.input::<f32>(LEN);
                let z = b.input::<f32>(LEN);
                let w = b.input::<f32>(LEN);
                let p = gpu_task!(LEN, |i| -> f32 { x[i] * y[i] });
                let q = gpu_task!(LEN, |i| -> f32 { p[i] - z[i] });
                ([x, y, z, w], p, q)
            })
        }

        fn $plain(device: &Arc<$device>) -> Result<(Batch<$device>, FloatShape), Error> {
            gpu_batch!("float shape", on(device); in_flight(1); fuse(off); |b| {
                let x = b.input::<f32>(LEN);
                let y = b.input::<f32>(LEN);
                let z = b.input::<f32>(LEN);
                let w = b.input::<f32>(LEN);
                let p = gpu_task!(LEN, |i| -> f32 { x[i] * y[i] });
                let q = gpu_task!(LEN, |i| -> f32 { p[i] - z[i] });
                ([x, y, z, w], p, q)
            })
        }
    };
    (madd, $fused:ident, $plain:ident, $device:ty) => {
        fn $fused(device: &Arc<$device>) -> Result<(Batch<$device>, FloatShape), Error> {
            gpu_batch!("float shape", on(device); in_flight(1); fuse(on); |b| {
                let x = b.input::<f32>(LEN);
                let y = b.input::<f32>(LEN);
                let z = b.input::<f32>(LEN);
                let w = b.input::<f32>(LEN);
                let p = gpu_task!(LEN, |i| -> f32 { x[i] * y[i] });
                let q = gpu_task!(LEN, |i| -> f32 { p[i] * w[i] + z[i] });
                ([x, y, z, w], p, q)
            })
        }

        fn $plain(device: &Arc<$device>) -> Result<(Batch<$device>, FloatShape), Error> {
            gpu_batch!("float shape", on(device); in_flight(1); fuse(off); |b| {
                let x = b.input::<f32>(LEN);
                let y = b.input::<f32>(LEN);
                let z = b.input::<f32>(LEN);
                let w = b.input::<f32>(LEN);
                let p = gpu_task!(LEN, |i| -> f32 { x[i] * y[i] });
                let q = gpu_task!(LEN, |i| -> f32 { p[i] * w[i] + z[i] });
                ([x, y, z, w], p, q)
            })
        }
    };
}

define_float_shape_builds!(diff, diff_fused_cpu, diff_plain_cpu, CpuDevice);
define_float_shape_builds!(diff, diff_fused_gpu, diff_plain_gpu, HeadlessDevice);
define_float_shape_builds!(madd, madd_fused_cpu, madd_plain_cpu, CpuDevice);
define_float_shape_builds!(madd, madd_fused_gpu, madd_plain_gpu, HeadlessDevice);

fn float_shape_columns() -> [Vec<f32>; 4] {
    [0u32, 1, 2, 3].map(|k| {
        (0..LEN)
            .map(|i| ((i * (k + 3) + 11 * k) % 997) as f32 * 0.0137 - 3.1)
            .collect()
    })
}

fn float_shape_frame<D: BatchDevice>(batch: &mut Batch<D>, h: &FloatShape) -> (Vec<u32>, Vec<u32>)
where
    D::Buffer<f32>: 'static,
{
    let columns = float_shape_columns();
    block_on(async {
        let mut run = batch.begin().await?;
        for (handle, column) in h.0.iter().zip(&columns) {
            run.write(handle, column)?;
        }
        let (p, q) = (run.ticket(&h.1)?, run.ticket(&h.2)?);
        let _submitted = run.submit()?;
        let bits = |values: Vec<f32>| values.into_iter().map(f32::to_bits).collect::<Vec<u32>>();
        Ok::<_, Error>((bits(p.await?), bits(q.await?)))
    })
    .unwrap()
}

/// Rows where a contracted multiply-add rounds differently from the two operations: the shape is not vacuous.
fn float_shape_differing(subtract: bool) -> usize {
    let [x, y, z, w] = float_shape_columns();
    (0..LEN as usize)
        .filter(|&i| {
            // `p - z`: the contraction crosses the old boundary, `fma(x, y, -z)` (the product is in the producer).
            // `p * w + z`: the contraction is inside the consumer, `fma(p, w, z)`, which either kernel may make.
            if subtract {
                x[i].mul_add(y[i], -z[i]) != x[i] * y[i] - z[i]
            } else {
                (x[i] * y[i]).mul_add(w[i], z[i]) != (x[i] * y[i]) * w[i] + z[i]
            }
        })
        .count()
}

#[test]
fn twin_f32_chains_with_a_difference_and_a_product_then_add_equal_their_members_and_are_not_vacuous()
 {
    for (shape, subtract) in [("p - z", true), ("p * w + z", false)] {
        let differing = float_shape_differing(subtract);
        assert!(
            differing > 50,
            "{shape}: {differing} rows of {LEN} round differently"
        );
    }
    let twin = Arc::new(CpuDevice::new().fusing());
    let plain_twin = Arc::new(CpuDevice::new());
    let (mut fused, fh) = diff_fused_cpu(&twin).unwrap();
    let (mut plain, ph) = diff_plain_cpu(&plain_twin).unwrap();
    assert_eq!(fused.pass_names(), ["p+q"], "p - z");
    assert!(
        float_shape_frame(&mut fused, &fh) == float_shape_frame(&mut plain, &ph),
        "twin, p - z: fused chain against its members, bit for bit"
    );
    let (mut fused, fh) = madd_fused_cpu(&twin).unwrap();
    let (mut plain, ph) = madd_plain_cpu(&plain_twin).unwrap();
    assert_eq!(fused.pass_names(), ["p+q"], "p * w + z");
    assert!(
        float_shape_frame(&mut fused, &fh) == float_shape_frame(&mut plain, &ph),
        "twin, p * w + z: fused chain against its members, bit for bit"
    );
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_f32_chains_with_a_difference_and_a_product_then_add_equal_the_unfused_batch_bit_for_bit() {
    // The built kernel on the adapter, for the tested shapes: the claim of CHANGELOG and SEMANTICS reads these. A compiler
    // or driver that starts contracting the product across the old stage boundary fails here.
    let device = private_device();
    let (mut fused, fh) = diff_fused_gpu(&device).unwrap();
    let (mut plain, ph) = diff_plain_gpu(&device).unwrap();
    assert_eq!(fused.pass_names(), ["p+q"], "p - z: the GPU ran the chain");
    assert_eq!(plain.pass_names(), ["p", "q"]);
    assert!(
        float_shape_frame(&mut fused, &fh) == float_shape_frame(&mut plain, &ph),
        "GPU, p - z: fused chain against unfused, bit for bit"
    );
    let (mut fused, fh) = madd_fused_gpu(&device).unwrap();
    let (mut plain, ph) = madd_plain_gpu(&device).unwrap();
    assert_eq!(
        fused.pass_names(),
        ["p+q"],
        "p * w + z: the GPU ran the chain"
    );
    assert_eq!(plain.pass_names(), ["p", "q"]);
    assert!(
        float_shape_frame(&mut fused, &fh) == float_shape_frame(&mut plain, &ph),
        "GPU, p * w + z: fused chain against unfused, bit for bit"
    );
}
