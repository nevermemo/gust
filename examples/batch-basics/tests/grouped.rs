//! The grouping of fused pairs by `gpu_batch!` itself (pf.sib M, slice 2). Two directly consecutive free stages that read
//! the same inputs, each at its own index, are one fused kernel with two outputs when the block says `fuse(on);`; without
//! it, and with `fuse(off);`, they stay two.
//!
//! Every block is built from the same text with `fuse(on);` and with `fuse(off);` (the first u32 block also with no
//! option). The results of the grouped build on the GPU are equal, whole buffers, element for element, to the unfused build on the CPU twin (the reference: it
//! runs each stage as written) on every frame of a resize; `stages()` and `report()` are equal on the GPU and the twin,
//! grouped or not (they describe the stages as written; only frame timing names a pair `a+c`).
//!
//! The `twin_` tests run on the CPU twin, which does not fuse unless a test makes it (`CpuDevice::fusing`, hidden). The
//! `gpu_` tests are `#[ignore]`d like the example's other GPU tests and run in full verification on each adapter.

#![allow(clippy::too_many_arguments, clippy::type_complexity)]

use std::sync::Arc;

use batch_basics::app::block_on;
use gust::batch::{Batch, BatchDevice, D1, Error, FrameTiming, Param, Stage};
use gust::cpu::CpuDevice;
use gust::{gpu_batch, gpu_task};
use gust_wgpu::HeadlessDevice;

/// The rows of the first frame.
const LEN: u32 = 1000;

/// The sizes of the frames of a resize: it grows, shrinks and grows again.
const SIZES: [u32; 5] = [LEN, 257, 4096, 4096, 31];

fn private_device() -> Arc<HeadlessDevice> {
    let device = HeadlessDevice::new().unwrap_or_else(|error| {
        panic!("a GPU adapter is required; this test must not silently skip: {error}")
    });
    println!("grouped adapter: {}", device.adapter_info().name);
    Arc::new(device)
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

/// The block with `fuse(on);` (`$grouped`), with no option (`$plain`) and with `fuse(off);` (`$off`), on one device type.
macro_rules! define_builds {
    ($grouped:ident, $plain:ident, $off:ident, $device:ty) => {
        fn $grouped(
            device: &Arc<$device>,
            level: FrameTiming,
        ) -> Result<(Batch<$device>, Handles), Error> {
            gpu_batch!("pair", on(device); in_flight(1); fuse(on); |b| {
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

        /// The block with no `fuse(..)` option: the default, which runs the stages as written.
        fn $plain(
            device: &Arc<$device>,
            level: FrameTiming,
        ) -> Result<(Batch<$device>, Handles), Error> {
            gpu_batch!("pair", on(device); in_flight(1); |b| {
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
            gpu_batch!("pair", on(device); in_flight(1); fuse(off); |b| {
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

define_builds!(grouped_cpu, plain_cpu, off_cpu, CpuDevice);
define_builds!(grouped_gpu, plain_gpu, off_gpu, HeadlessDevice);

fn inputs(n: u32, frame: u32) -> (Vec<u32>, Vec<u32>) {
    (
        (0..n).map(|i| (i * 7 + frame * 13) % 1000).collect(),
        (0..n).map(|i| (i * 3 + frame * 5 + 1) % 1000).collect(),
    )
}

type Out = (Vec<u32>, Vec<u32>, Vec<u32>);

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

/// The stages as written, whichever way the batch was built.
fn assert_described_as_written<A: BatchDevice, B: BatchDevice>(left: &Batch<A>, right: &Batch<B>) {
    assert_eq!(left.stages(), right.stages());
    assert_eq!(left.report(), right.report());
    let names: Vec<String> = left.stages().into_iter().map(|stage| stage.name).collect();
    assert_eq!(names, ["a", "c", "d"], "the stages as written");
    let reads: Vec<Vec<String>> = left.stages().into_iter().map(|stage| stage.reads).collect();
    assert_eq!(reads, [vec!["x", "y"], vec!["x", "y"], vec!["c"]]);
    assert_eq!(left.report().stages, 3);
}

#[test]
fn twin_a_grouped_pair_equals_the_block_with_fuse_off_and_describes_the_stages_as_written() {
    let device = Arc::new(CpuDevice::new());
    let (mut grouped, gh) = grouped_cpu(&device, FrameTiming::Off).unwrap();
    let (mut off, oh) = off_cpu(&device, FrameTiming::Off).unwrap();
    for (number, &n) in SIZES.iter().enumerate() {
        let number = u32::try_from(number).unwrap();
        let got = frame(&mut grouped, &gh, n, number);
        assert_eq!(got, model(n, number), "frame {number}: against the model");
        assert_eq!(got, frame(&mut off, &oh, n, number), "frame {number}");
    }
    assert_described_as_written(&grouped, &off);
    assert_eq!(
        grouped.pass_names(),
        ["a", "c", "d"],
        "a twin runs the members"
    );
}

#[test]
fn twin_a_grouped_pair_is_one_fused_kernel_on_a_twin_that_fuses_and_equals_its_members() {
    let (mut fused, fh) =
        grouped_cpu(&Arc::new(CpuDevice::new().fusing()), FrameTiming::Off).unwrap();
    let (mut off, oh) = off_cpu(&Arc::new(CpuDevice::new().fusing()), FrameTiming::Off).unwrap();
    assert_eq!(fused.pass_names(), ["a+c", "d"], "the pair is one kernel");
    assert_eq!(off.pass_names(), ["a", "c", "d"], "fuse(off) keeps two");
    for (number, &n) in SIZES.iter().enumerate() {
        let number = u32::try_from(number).unwrap();
        assert_eq!(
            frame(&mut fused, &fh, n, number),
            frame(&mut off, &oh, n, number),
            "frame {number}: the fused kernel against its members"
        );
    }
    assert_described_as_written(&fused, &off);
}

#[test]
fn twin_a_block_without_fuse_on_is_not_grouped_on_a_twin_that_fuses() {
    // The default is off: the same text with no option runs two kernels for the pair, as `fuse(off);` does.
    let (mut plain, ph) =
        plain_cpu(&Arc::new(CpuDevice::new().fusing()), FrameTiming::Off).unwrap();
    let (mut off, oh) = off_cpu(&Arc::new(CpuDevice::new().fusing()), FrameTiming::Off).unwrap();
    assert_eq!(
        plain.pass_names(),
        ["a", "c", "d"],
        "three dispatches, no pair"
    );
    assert_eq!(plain.pass_names(), off.pass_names());
    for (number, &n) in SIZES.iter().enumerate() {
        let number = u32::try_from(number).unwrap();
        assert_eq!(
            frame(&mut plain, &ph, n, number),
            frame(&mut off, &oh, n, number),
            "frame {number}"
        );
    }
    assert_described_as_written(&plain, &off);
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_a_grouped_pair_equals_the_unfused_twin_over_every_frame_and_is_described_as_written() {
    let device = private_device();
    let (mut grouped, gh) = grouped_gpu(&device, FrameTiming::Off).unwrap();
    let (mut off, oh) = off_gpu(&device, FrameTiming::Off).unwrap();
    // The grouped build ran the fused kernel (a fallback to the members would pass the comparisons below).
    assert_eq!(
        grouped.pass_names(),
        ["a+c", "d"],
        "the GPU runs the pair as one kernel"
    );
    assert_eq!(
        off.pass_names(),
        ["a", "c", "d"],
        "fuse(off) keeps the members"
    );
    let twin = Arc::new(CpuDevice::new());
    let (mut reference, rh) = off_cpu(&twin, FrameTiming::Off).unwrap();
    for (number, &n) in SIZES.iter().enumerate() {
        let number = u32::try_from(number).unwrap();
        let want = frame(&mut reference, &rh, n, number);
        assert_eq!(want, model(n, number), "frame {number}: the reference");
        assert_eq!(
            frame(&mut grouped, &gh, n, number),
            want,
            "frame {number}: grouped GPU against the unfused twin"
        );
        assert_eq!(
            frame(&mut off, &oh, n, number),
            want,
            "frame {number}: fuse(off) on the GPU against the unfused twin"
        );
    }
    assert_described_as_written(&grouped, &reference);
    assert_described_as_written(&off, &reference);
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_frame_timing_names_a_grouped_pair_and_fuse_off_keeps_two_passes() {
    let device = private_device();
    let (mut grouped, gh) = grouped_gpu(&device, FrameTiming::Passes).unwrap();
    let (mut off, oh) = off_gpu(&device, FrameTiming::Passes).unwrap();
    // A block with no option is the default: not grouped on a device that fuses, as written.
    let (mut plain, ph) = plain_gpu(&device, FrameTiming::Passes).unwrap();
    assert_eq!(grouped.pass_names(), ["a+c", "d"]);
    assert_eq!(off.pass_names(), ["a", "c", "d"]);
    assert_eq!(plain.pass_names(), ["a", "c", "d"]);
    let Some(names) = pass_names(&mut grouped, &gh) else {
        no_timestamps("the pass names were not checked");
        return;
    };
    assert_eq!(names, ["a+c", "d"]);
    assert_eq!(
        pass_names(&mut plain, &ph).expect("timestamps"),
        ["a", "c", "d"],
        "three timed passes for a block without `fuse(on)`"
    );
    assert_eq!(
        pass_names(&mut off, &oh).expect("timestamps"),
        ["a", "c", "d"]
    );
}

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

/// An adapter without timestamp queries skips the pass-name checks only when the environment says it has none
/// (`GUST_NO_TIMESTAMPS=1`); on the adapters a verification names, a missing timestamp is a failure, not a skip.
fn no_timestamps(what: &str) {
    assert!(
        std::env::var_os("GUST_NO_TIMESTAMPS").is_some(),
        "this adapter gave no timestamps: set GUST_NO_TIMESTAMPS=1 if that is expected ({what})"
    );
    println!("this adapter has no timestamp queries; {what}");
}

// ---- f32: arithmetic that has to agree bit for bit ----

type Floats = ([Stage<f32, D1>; 3], Stage<f32, D1>, Stage<Row, D1>);

macro_rules! define_float_builds {
    ($grouped:ident, $off:ident, $device:ty) => {
        fn $grouped(device: &Arc<$device>) -> Result<(Batch<$device>, Floats), Error> {
            gpu_batch!("floats", on(device); in_flight(1); fuse(on); |b| {
                let x = b.input::<f32>(LEN);
                let y = b.input::<f32>(LEN);
                let z = b.input::<f32>(LEN);
                let p = gpu_task!(LEN, |i| -> f32 { x[i] * y[i] + z[i] });
                let q = gpu_task!(LEN, |i| -> Row {
                    Row { life: x[i] - y[i] * z[i], flags: 7u32, tag: 9u32 }
                });
                ([x, y, z], p, q)
            })
        }

        fn $off(device: &Arc<$device>) -> Result<(Batch<$device>, Floats), Error> {
            gpu_batch!("floats", on(device); in_flight(1); fuse(off); |b| {
                let x = b.input::<f32>(LEN);
                let y = b.input::<f32>(LEN);
                let z = b.input::<f32>(LEN);
                let p = gpu_task!(LEN, |i| -> f32 { x[i] * y[i] + z[i] });
                let q = gpu_task!(LEN, |i| -> Row {
                    Row { life: x[i] - y[i] * z[i], flags: 7u32, tag: 9u32 }
                });
                ([x, y, z], p, q)
            })
        }
    };
}

define_float_builds!(floats_cpu, floats_off_cpu, CpuDevice);
define_float_builds!(floats_gpu, floats_off_gpu, HeadlessDevice);

fn float_frame<D: BatchDevice>(batch: &mut Batch<D>, h: &Floats) -> (Vec<u32>, Vec<(u32, u32, u32)>)
where
    D::Buffer<f32>: 'static,
    D::Buffer<Row>: 'static,
{
    let column = |k: u32| -> Vec<f32> {
        (0..LEN)
            .map(|i| ((i * (k + 3) + 11 * k) % 997) as f32 * 0.0137 - 3.1)
            .collect()
    };
    block_on(async {
        let mut run = batch.begin().await?;
        for (k, handle) in h.0.iter().enumerate() {
            run.write(handle, &column(u32::try_from(k).unwrap()))?;
        }
        let (p, q) = (run.ticket(&h.1)?, run.ticket(&h.2)?);
        let _submitted = run.submit()?;
        let bits = |values: Vec<f32>| values.into_iter().map(f32::to_bits).collect::<Vec<u32>>();
        let rows = q
            .await?
            .into_iter()
            .map(|row| (row.life.to_bits(), row.flags, row.tag))
            .collect();
        Ok::<_, Error>((bits(p.await?), rows))
    })
    .unwrap()
}

#[test]
fn twin_an_f32_and_a_row_pair_is_one_fused_kernel_on_a_twin_that_fuses_and_equals_its_members() {
    let (mut fused, fh) = floats_cpu(&Arc::new(CpuDevice::new().fusing())).unwrap();
    let (mut off, oh) = floats_off_cpu(&Arc::new(CpuDevice::new())).unwrap();
    assert_eq!(fused.pass_names(), ["p+q"]);
    assert_eq!(off.pass_names(), ["p", "q"]);
    assert_eq!(float_frame(&mut fused, &fh), float_frame(&mut off, &oh));
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_a_grouped_f32_and_row_pair_equals_the_unfused_gpu_bit_for_bit_and_the_twin_within_rounding()
{
    let device = private_device();
    let (mut grouped, gh) = floats_gpu(&device).unwrap();
    let (mut off, oh) = floats_off_gpu(&device).unwrap();
    let (mut reference, rh) = floats_off_cpu(&Arc::new(CpuDevice::new())).unwrap();
    assert_eq!(
        grouped.pass_names(),
        ["p+q"],
        "the GPU runs the pair as one kernel"
    );
    assert_eq!(off.pass_names(), ["p", "q"], "fuse(off) keeps the members");
    let got = float_frame(&mut grouped, &gh);
    // The fused kernel and its members are one compiler's arithmetic: equal bit for bit.
    assert_eq!(got, float_frame(&mut off, &oh), "fuse(off) on the GPU");
    // The twin rounds each operation (no fused multiply-add): the same values to rounding, the integers exact.
    let want = float_frame(&mut reference, &rh);
    let close = |a: u32, b: u32| {
        let (a, b) = (f32::from_bits(a), f32::from_bits(b));
        (a - b).abs() <= 1e-4 * (1.0 + a.abs().max(b.abs()))
    };
    assert_eq!(got.0.len(), want.0.len());
    assert!(
        got.0.iter().zip(&want.0).all(|(a, b)| close(*a, *b)),
        "the f32 result"
    );
    assert_eq!(got.1.len(), want.1.len());
    assert!(
        got.1
            .iter()
            .zip(&want.1)
            .all(|(a, b)| close(a.0, b.0) && a.1 == b.1 && a.2 == b.2),
        "the Row result"
    );
    assert_eq!(grouped.stages(), reference.stages());
    assert_eq!(grouped.report(), reference.report());
}

// ---- a struct element shared by the pair ----

#[derive(Clone, Copy, Debug, PartialEq, gust::GpuStruct)]
#[repr(C)]
struct Row {
    life: f32,
    flags: u32,
    tag: u32,
}

type RowHandles = (Stage<Row, D1>, Stage<u32, D1>, Stage<Row, D1>);

macro_rules! define_row_builds {
    ($grouped:ident, $off:ident, $device:ty) => {
        fn $grouped(device: &Arc<$device>) -> Result<(Batch<$device>, RowHandles), Error> {
            gpu_batch!("rows", on(device); in_flight(1); fuse(on); |b| {
                let rows = b.input::<Row>(LEN);
                let p = gpu_task!(LEN, |i| -> u32 { (rows[i].flags + 3u32) * (rows[i].tag + 7u32) });
                let r = gpu_task!(LEN, |i| -> Row {
                    Row { life: rows[i].life, flags: rows[i].tag, tag: rows[i].flags }
                });
                (rows, p, r)
            })
        }

        fn $off(device: &Arc<$device>) -> Result<(Batch<$device>, RowHandles), Error> {
            gpu_batch!("rows", on(device); in_flight(1); fuse(off); |b| {
                let rows = b.input::<Row>(LEN);
                let p = gpu_task!(LEN, |i| -> u32 { (rows[i].flags + 3u32) * (rows[i].tag + 7u32) });
                let r = gpu_task!(LEN, |i| -> Row {
                    Row { life: rows[i].life, flags: rows[i].tag, tag: rows[i].flags }
                });
                (rows, p, r)
            })
        }
    };
}

define_row_builds!(rows_cpu, rows_off_cpu, CpuDevice);
define_row_builds!(rows_gpu, rows_off_gpu, HeadlessDevice);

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

#[test]
fn twin_a_pair_over_a_shared_row_input_is_one_fused_kernel_and_equals_its_members() {
    let (mut fused, fh) = rows_cpu(&Arc::new(CpuDevice::new().fusing())).unwrap();
    let (mut off, oh) = rows_off_cpu(&Arc::new(CpuDevice::new())).unwrap();
    assert_eq!(fused.pass_names(), ["p+r"]);
    assert_eq!(off.pass_names(), ["p", "r"]);
    assert_eq!(row_frame(&mut fused, &fh), row_frame(&mut off, &oh));
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_a_grouped_pair_over_a_shared_row_input_equals_the_unfused_twin() {
    let device = private_device();
    let (mut grouped, gh) = rows_gpu(&device).unwrap();
    let (mut off, oh) = rows_off_gpu(&device).unwrap();
    let (mut reference, rh) = rows_off_cpu(&Arc::new(CpuDevice::new())).unwrap();
    assert_eq!(
        grouped.pass_names(),
        ["p+r"],
        "the GPU runs the pair as one kernel"
    );
    assert_eq!(off.pass_names(), ["p", "r"], "fuse(off) keeps the members");
    let want = row_frame(&mut reference, &rh);
    assert_eq!(row_frame(&mut grouped, &gh), want, "grouped GPU");
    assert_eq!(row_frame(&mut off, &oh), want, "fuse(off) on the GPU");
    assert_eq!(grouped.stages(), reference.stages());
    assert_eq!(grouped.report(), reference.report());
}

// ---- a chain: the second stage reads the first one's result at its own index (m14.pfcm) ----

/// `p = x + 2 y`, `q = p * y + 1` (the chain) and a later stage `d = p + q`.
type ChainHandles = (
    Param<u32>,
    Stage<u32, D1>,
    Stage<u32, D1>,
    Stage<u32, D1>,
    Stage<u32, D1>,
    Stage<u32, D1>,
);

/// The chain block with the option `$options` (each ending with `;`), on one device type.
macro_rules! chain_build {
    ($name:ident, $device:ty, $($options:tt)*) => {
        fn $name(device: &Arc<$device>) -> Result<(Batch<$device>, ChainHandles), Error> {
            gpu_batch!("chain", on(device); in_flight(1); $($options)* |b| {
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

chain_build!(chain_on_cpu, CpuDevice, fuse(on););
chain_build!(chain_auto_cpu, CpuDevice, fuse(auto););
chain_build!(chain_plain_cpu, CpuDevice,);
chain_build!(chain_off_cpu, CpuDevice, fuse(off););
chain_build!(chain_on_gpu, HeadlessDevice, fuse(on););
chain_build!(chain_auto_gpu, HeadlessDevice, fuse(auto););
chain_build!(chain_plain_gpu, HeadlessDevice,);
chain_build!(chain_off_gpu, HeadlessDevice, fuse(off););

type ChainOut = (Vec<u32>, Vec<u32>, Vec<u32>);

fn chain_frame<D: BatchDevice>(
    batch: &mut Batch<D>,
    h: &ChainHandles,
    n: u32,
    number: u32,
) -> ChainOut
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

fn chain_model(n: u32, number: u32) -> ChainOut {
    let (x, y) = inputs(n, number);
    let p: Vec<u32> = x.iter().zip(&y).map(|(x, y)| x + y * 2).collect();
    let q: Vec<u32> = p.iter().zip(&y).map(|(p, y)| p * y + 1).collect();
    let d = p.iter().zip(&q).map(|(p, q)| p + q).collect();
    (p, q, d)
}

/// The stages as written, whichever way the chain was built.
fn assert_chain_described_as_written<A: BatchDevice, B: BatchDevice>(
    left: &Batch<A>,
    right: &Batch<B>,
) {
    assert_eq!(left.stages(), right.stages());
    assert_eq!(left.report(), right.report());
    let names: Vec<String> = left.stages().into_iter().map(|stage| stage.name).collect();
    assert_eq!(names, ["p", "q", "d"], "the stages as written");
    assert_eq!(left.report().stages, 3);
}

#[test]
fn twin_a_grouped_chain_equals_the_block_with_fuse_off_and_describes_the_stages_as_written() {
    let device = Arc::new(CpuDevice::new());
    let (mut grouped, gh) = chain_on_cpu(&device).unwrap();
    let (mut off, oh) = chain_off_cpu(&device).unwrap();
    for (number, &n) in SIZES.iter().enumerate() {
        let number = u32::try_from(number).unwrap();
        let got = chain_frame(&mut grouped, &gh, n, number);
        assert_eq!(got, chain_model(n, number), "frame {number}: the model");
        assert_eq!(got, chain_frame(&mut off, &oh, n, number), "frame {number}");
    }
    assert_chain_described_as_written(&grouped, &off);
    assert_eq!(
        grouped.pass_names(),
        ["p", "q", "d"],
        "a twin runs the members"
    );
}

#[test]
fn twin_a_grouped_chain_is_one_fused_kernel_on_a_twin_that_fuses_and_equals_its_members() {
    let (mut fused, fh) = chain_on_cpu(&Arc::new(CpuDevice::new().fusing())).unwrap();
    let (mut off, oh) = chain_off_cpu(&Arc::new(CpuDevice::new().fusing())).unwrap();
    assert_eq!(fused.pass_names(), ["p+q", "d"], "the chain is one kernel");
    assert_eq!(off.pass_names(), ["p", "q", "d"]);
    for (number, &n) in SIZES.iter().enumerate() {
        let number = u32::try_from(number).unwrap();
        assert_eq!(
            chain_frame(&mut fused, &fh, n, number),
            chain_frame(&mut off, &oh, n, number),
            "frame {number}: the fused chain against its members"
        );
    }
    assert_chain_described_as_written(&fused, &off);
}

#[test]
fn twin_a_chain_under_fuse_auto_and_a_block_without_fuse_on_stay_as_written_on_a_twin_that_fuses() {
    let (mut auto, ah) = chain_auto_cpu(&Arc::new(CpuDevice::new().fusing())).unwrap();
    let (mut plain, ph) = chain_plain_cpu(&Arc::new(CpuDevice::new().fusing())).unwrap();
    assert_eq!(auto.pass_names(), ["p", "q", "d"], "no measured bound");
    assert_eq!(plain.pass_names(), ["p", "q", "d"], "the default is off");
    assert_eq!(
        chain_frame(&mut auto, &ah, LEN, 0),
        chain_frame(&mut plain, &ph, LEN, 0)
    );
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_a_grouped_chain_equals_the_unfused_twin_over_every_frame_and_is_described_as_written() {
    let device = private_device();
    let (mut grouped, gh) = chain_on_gpu(&device).unwrap();
    let (mut off, oh) = chain_off_gpu(&device).unwrap();
    assert_eq!(
        grouped.pass_names(),
        ["p+q", "d"],
        "the GPU runs the chain as one kernel"
    );
    assert_eq!(off.pass_names(), ["p", "q", "d"]);
    let (mut reference, rh) = chain_off_cpu(&Arc::new(CpuDevice::new())).unwrap();
    for (number, &n) in SIZES.iter().enumerate() {
        let number = u32::try_from(number).unwrap();
        let want = chain_frame(&mut reference, &rh, n, number);
        assert!(want == chain_model(n, number), "frame {number}: reference");
        assert!(
            chain_frame(&mut grouped, &gh, n, number) == want,
            "frame {number}: grouped chain on the GPU against the twin"
        );
        assert!(
            chain_frame(&mut off, &oh, n, number) == want,
            "frame {number}: fuse(off) on the GPU against the twin"
        );
    }
    assert_chain_described_as_written(&grouped, &reference);
    assert_chain_described_as_written(&off, &reference);
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_frame_timing_names_a_grouped_chain_and_fuse_off_keeps_two_passes() {
    let device = private_device();
    let (grouped, _) = chain_on_gpu(&device).unwrap();
    let (auto, _) = chain_auto_gpu(&device).unwrap();
    let (plain, _) = chain_plain_gpu(&device).unwrap();
    let (off, _) = chain_off_gpu(&device).unwrap();
    assert_eq!(grouped.pass_names(), ["p+q", "d"]);
    assert_eq!(auto.pass_names(), ["p", "q", "d"]);
    assert_eq!(plain.pass_names(), ["p", "q", "d"]);
    assert_eq!(off.pass_names(), ["p", "q", "d"]);
}

/// A chain whose consumer also reads another input at another index: `q = p + x[(i + 1) % LEN]`.
macro_rules! other_index_build {
    ($name:ident, $device:ty, $($options:tt)*) => {
        fn $name(device: &Arc<$device>) -> Result<(Batch<$device>, (Stage<u32, D1>, Stage<u32, D1>, Stage<u32, D1>)), Error> {
            gpu_batch!("shift", on(device); in_flight(1); $($options)* |b| {
                let x = b.input::<u32>(LEN);
                let p = gpu_task!(LEN, |i| -> u32 { x[i] * 3u32 });
                let q = gpu_task!(LEN, |i| -> u32 { p[i] + x[(i + 1u32) % 1000u32] });
                (x, p, q)
            })
        }
    };
}

other_index_build!(shift_on_cpu, CpuDevice, fuse(on););
other_index_build!(shift_off_cpu, CpuDevice, fuse(off););
other_index_build!(shift_on_gpu, HeadlessDevice, fuse(on););

fn shift_frame<D: BatchDevice>(
    batch: &mut Batch<D>,
    h: &(Stage<u32, D1>, Stage<u32, D1>, Stage<u32, D1>),
) -> (Vec<u32>, Vec<u32>)
where
    D::Buffer<u32>: 'static,
{
    let x: Vec<u32> = (0..LEN).map(|i| (i * 7 + 3) % 1000).collect();
    block_on(async {
        let mut run = batch.begin().await?;
        run.write(&h.0, &x)?;
        let (p, q) = (run.ticket(&h.1)?, run.ticket(&h.2)?);
        let _submitted = run.submit()?;
        Ok::<_, Error>((p.await?, q.await?))
    })
    .unwrap()
}

fn shift_model() -> (Vec<u32>, Vec<u32>) {
    let x: Vec<u32> = (0..LEN).map(|i| (i * 7 + 3) % 1000).collect();
    let p: Vec<u32> = x.iter().map(|x| x * 3).collect();
    let q = (0..LEN as usize)
        .map(|i| p[i] + x[(i + 1) % 1000])
        .collect();
    (p, q)
}

#[test]
fn twin_a_chain_whose_consumer_reads_another_input_at_another_index_is_one_kernel_and_equals_its_members()
 {
    let (mut fused, fh) = shift_on_cpu(&Arc::new(CpuDevice::new().fusing())).unwrap();
    let (mut off, oh) = shift_off_cpu(&Arc::new(CpuDevice::new().fusing())).unwrap();
    assert_eq!(fused.pass_names(), ["p+q"]);
    assert_eq!(off.pass_names(), ["p", "q"]);
    let got = shift_frame(&mut fused, &fh);
    assert_eq!(got, shift_model());
    assert_eq!(got, shift_frame(&mut off, &oh));
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_a_chain_whose_consumer_reads_another_input_at_another_index_equals_the_model() {
    let device = private_device();
    let (mut fused, fh) = shift_on_gpu(&device).unwrap();
    assert_eq!(fused.pass_names(), ["p+q"], "the GPU ran the chain");
    assert!(shift_frame(&mut fused, &fh) == shift_model());
}

/// Seven inputs and a chain over them: the fused kernel would bind nine buffers, past the cap of eight, so the chain stays
/// two stages and still runs.
macro_rules! wide_build {
    ($name:ident, $device:ty) => {
        fn $name(device: &Arc<$device>) -> Result<(Batch<$device>, Stage<u32, D1>), Error> {
            gpu_batch!("wide", on(device); in_flight(1); fuse(on); |b| {
                let s0 = b.input::<u32>(LEN);
                let s1 = b.input::<u32>(LEN);
                let s2 = b.input::<u32>(LEN);
                let s3 = b.input::<u32>(LEN);
                let s4 = b.input::<u32>(LEN);
                let s5 = b.input::<u32>(LEN);
                let s6 = b.input::<u32>(LEN);
                let p = gpu_task!(LEN, |i| -> u32 {
                    s0[i] + s1[i] + s2[i] + s3[i] + s4[i] + s5[i] + s6[i]
                });
                let q = gpu_task!(LEN, |i| -> u32 { p[i] + s0[i] });
                q
            })
        }
    };
}

wide_build!(wide_cpu, CpuDevice);
wide_build!(wide_gpu, HeadlessDevice);

#[test]
fn twin_a_chain_over_the_binding_cap_stays_two_stages() {
    let (batch, _) = wide_cpu(&Arc::new(CpuDevice::new().fusing())).unwrap();
    assert_eq!(batch.pass_names(), ["p", "q"]);
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_a_chain_over_the_binding_cap_stays_two_stages() {
    let device = private_device();
    let (batch, _) = wide_gpu(&device).unwrap();
    assert_eq!(batch.pass_names(), ["p", "q"]);
}

// ---- the repository's chain: a `u32` producer with a param, a struct result gathered at the producer's value ----

/// The rows of the block: not a multiple of any workgroup size, every field distinct per index.
const REV_ROWS: u32 = 1001;

fn rev_rows() -> Vec<Row> {
    (0..REV_ROWS)
        .map(|i| Row {
            life: i as f32 * 0.25 + 0.5,
            flags: i * 7 + 1,
            tag: i * 13 + 2,
        })
        .collect()
}

/// The inputs, the reversal `rev`, its gather `g` and the scatter of the rows to `rev[i]` (the one reader of the kept
/// store after a fused chain).
type RevHandles = (
    Stage<Row, D1>,
    Stage<u32, D1>,
    Stage<Row, D1>,
    Stage<Row, D1>,
);

macro_rules! rev_build {
    ($name:ident, $device:ty, $($options:tt)*) => {
        fn $name(device: &Arc<$device>) -> Result<(Batch<$device>, RevHandles), Error> {
            gpu_batch!("rev", on(device); in_flight(1); $($options)* |b| {
                let rows = b.input::<Row>(REV_ROWS);
                let last = b.param::<u32>(REV_ROWS - 1);
                let rev = gpu_task!(REV_ROWS, |i| -> u32 { last.get() - i });
                let g = gpu_task!(REV_ROWS, |i| -> Row { rows[rev[i]] });
                let scattered = b.input::<Row>(REV_ROWS);
                #[allow(clippy::let_unit_value)]
                let _scatter = gpu_task!(REV_ROWS, scatter(&mut scattered), |i| { scattered[rev[i]] = rows[i]; });
                (rows, rev, g, scattered)
            })
        }
    };
}

rev_build!(rev_on_cpu, CpuDevice, fuse(on););
rev_build!(rev_off_cpu, CpuDevice, fuse(off););
rev_build!(rev_on_gpu, HeadlessDevice, fuse(on););
rev_build!(rev_off_gpu, HeadlessDevice, fuse(off););

type RevOut = (Vec<u32>, Vec<Row>, Vec<Row>);

fn rev_frame<D: BatchDevice>(batch: &mut Batch<D>, h: &RevHandles) -> RevOut
where
    D::Buffer<u32>: 'static,
    D::Buffer<Row>: 'static,
{
    let input = rev_rows();
    block_on(async {
        let mut run = batch.begin().await?;
        run.write(&h.0, &input)?;
        let (rev, g, scattered) = (run.ticket(&h.1)?, run.ticket(&h.2)?, run.ticket(&h.3)?);
        let _submitted = run.submit()?;
        Ok::<_, Error>((rev.await?, g.await?, scattered.await?))
    })
    .unwrap()
}

/// Whole buffers, the `f32` by its bits.
fn rev_bits(out: &RevOut) -> (Vec<u32>, Vec<(u32, u32, u32)>, Vec<(u32, u32, u32)>) {
    let bits = |rows: &[Row]| -> Vec<(u32, u32, u32)> {
        rows.iter()
            .map(|row| (row.life.to_bits(), row.flags, row.tag))
            .collect()
    };
    (out.0.clone(), bits(&out.1), bits(&out.2))
}

/// The host loops: `rev[i] = n - 1 - i`, `g[i] = rows[n - 1 - i]`, `scattered[n - 1 - i] = rows[i]`; so the fused and the
/// unfused answers are not two equal wrong ones.
fn assert_rev_model(out: &RevOut) {
    let rows = rev_rows();
    let last = (REV_ROWS - 1) as usize;
    assert_eq!(out.0.len(), rows.len());
    for i in 0..rows.len() {
        assert_eq!(out.0[i] as usize, last - i, "rev[{i}]");
        assert!(
            out.1[i].life.to_bits() == rows[last - i].life.to_bits()
                && out.1[i].flags == rows[last - i].flags
                && out.1[i].tag == rows[last - i].tag,
            "g[{i}]"
        );
        assert!(
            out.2[last - i].life.to_bits() == rows[i].life.to_bits()
                && out.2[last - i].flags == rows[i].flags
                && out.2[last - i].tag == rows[i].tag,
            "scattered[{}]",
            last - i
        );
    }
}

/// The fused block is `rev+g` then the scatter; as written it is three passes.
fn assert_rev_passes<A: BatchDevice, B: BatchDevice>(fused: &Batch<A>, off: &Batch<B>) {
    let fused: Vec<String> = fused
        .pass_names()
        .into_iter()
        .map(|n| n.to_string())
        .collect();
    let off: Vec<String> = off
        .pass_names()
        .into_iter()
        .map(|n| n.to_string())
        .collect();
    assert_eq!(off.len(), 3, "as written: {off:?}");
    assert_eq!(&off[..2], ["rev", "g"], "as written: {off:?}");
    assert_eq!(fused.len(), off.len() - 1, "one pass fewer: {fused:?}");
    assert_eq!(fused[0], "rev+g", "{fused:?}");
    assert_eq!(fused[1], off[2], "the scatter stays: {fused:?}");
}

#[test]
fn twin_a_gather_chain_over_a_struct_result_is_one_kernel_and_equals_the_block_as_written() {
    let (mut fused, fh) = rev_on_cpu(&Arc::new(CpuDevice::new().fusing())).unwrap();
    let (mut off, oh) = rev_off_cpu(&Arc::new(CpuDevice::new().fusing())).unwrap();
    assert_rev_passes(&fused, &off);
    let got = rev_frame(&mut fused, &fh);
    assert_rev_model(&got);
    assert_eq!(rev_bits(&got), rev_bits(&rev_frame(&mut off, &oh)));
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_a_gather_chain_over_a_struct_result_equals_the_block_as_written_and_the_twin() {
    let device = private_device();
    let (mut fused, fh) = rev_on_gpu(&device).unwrap();
    let (mut off, oh) = rev_off_gpu(&device).unwrap();
    let (mut reference, rh) = rev_off_cpu(&Arc::new(CpuDevice::new())).unwrap();
    assert_rev_passes(&fused, &off);
    let want = rev_frame(&mut reference, &rh);
    assert_rev_model(&want);
    let (got, written) = (rev_frame(&mut fused, &fh), rev_frame(&mut off, &oh));
    assert_rev_model(&got);
    assert!(
        rev_bits(&got) == rev_bits(&written),
        "the fused chain on the GPU against the block as written on the GPU"
    );
    assert!(
        rev_bits(&got) == rev_bits(&want),
        "the fused chain on the GPU against the twin"
    );
}

// ---- an `i32` chain with negative values (the allow-list's second scalar) ----

type SignedHandles = (
    Stage<i32, D1>,
    Stage<i32, D1>,
    Stage<i32, D1>,
    Stage<i32, D1>,
);

macro_rules! signed_build {
    ($name:ident, $device:ty, $($options:tt)*) => {
        fn $name(device: &Arc<$device>) -> Result<(Batch<$device>, SignedHandles), Error> {
            gpu_batch!("signed", on(device); in_flight(1); $($options)* |b| {
                let x = b.input::<i32>(LEN);
                let y = b.input::<i32>(LEN);
                let p = gpu_task!(LEN, |i| -> i32 { x[i] - y[i] - 500i32 });
                let q = gpu_task!(LEN, |i| -> i32 { p[i] * 3i32 + y[i] });
                (x, y, p, q)
            })
        }
    };
}

signed_build!(signed_on_cpu, CpuDevice, fuse(on););
signed_build!(signed_off_cpu, CpuDevice, fuse(off););
signed_build!(signed_on_gpu, HeadlessDevice, fuse(on););
signed_build!(signed_off_gpu, HeadlessDevice, fuse(off););

fn signed_columns() -> (Vec<i32>, Vec<i32>) {
    let x = (0..LEN as i32).map(|i| (i * 7 + 3) % 400).collect();
    let y = (0..LEN as i32).map(|i| (i * 11 + 5) % 300 - 150).collect();
    (x, y)
}

fn signed_frame<D: BatchDevice>(batch: &mut Batch<D>, h: &SignedHandles) -> (Vec<i32>, Vec<i32>)
where
    D::Buffer<i32>: 'static,
{
    let (x, y) = signed_columns();
    block_on(async {
        let mut run = batch.begin().await?;
        run.write(&h.0, &x)?;
        run.write(&h.1, &y)?;
        let (p, q) = (run.ticket(&h.2)?, run.ticket(&h.3)?);
        let _submitted = run.submit()?;
        Ok::<_, Error>((p.await?, q.await?))
    })
    .unwrap()
}

fn signed_model() -> (Vec<i32>, Vec<i32>) {
    let (x, y) = signed_columns();
    let p: Vec<i32> = x.iter().zip(&y).map(|(x, y)| x - y - 500).collect();
    let q = p.iter().zip(&y).map(|(p, y)| p * 3 + y).collect();
    (p, q)
}

#[test]
fn twin_an_i32_chain_with_negative_values_is_one_kernel_and_equals_its_members() {
    let (mut fused, fh) = signed_on_cpu(&Arc::new(CpuDevice::new().fusing())).unwrap();
    let (mut off, oh) = signed_off_cpu(&Arc::new(CpuDevice::new().fusing())).unwrap();
    assert_eq!(fused.pass_names(), ["p+q"]);
    assert_eq!(off.pass_names(), ["p", "q"]);
    let got = signed_frame(&mut fused, &fh);
    assert_eq!(got, signed_model());
    assert!(got.0.iter().any(|v| *v < 0) && got.1.iter().any(|v| *v < 0));
    assert_eq!(got, signed_frame(&mut off, &oh));
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_an_i32_chain_with_negative_values_equals_the_unfused_batch_and_the_twin() {
    let device = private_device();
    let (mut fused, fh) = signed_on_gpu(&device).unwrap();
    let (mut off, oh) = signed_off_gpu(&device).unwrap();
    assert_eq!(fused.pass_names(), ["p+q"], "the GPU ran the chain");
    assert_eq!(off.pass_names(), ["p", "q"]);
    let (mut reference, rh) = signed_off_cpu(&Arc::new(CpuDevice::new())).unwrap();
    let want = signed_frame(&mut reference, &rh);
    assert!(want == signed_model(), "the twin against the model");
    assert!(
        signed_frame(&mut fused, &fh) == want,
        "the fused i32 chain on the GPU against the twin"
    );
    assert!(
        signed_frame(&mut off, &oh) == want,
        "fuse(off) on the GPU against the twin"
    );
}

// ---- m14.pfcm2: a chain whose first result nothing names after the pair does not store it ----

/// The inputs, the size and the consumer's result: the first stage `p` is neither returned nor read again.
type ElideHandles = (Param<u32>, Stage<u32, D1>, Stage<u32, D1>, Stage<u32, D1>);

macro_rules! elide_build {
    ($name:ident, $device:ty, $($options:tt)*) => {
        fn $name(device: &Arc<$device>) -> Result<(Batch<$device>, ElideHandles), Error> {
            gpu_batch!("chain", on(device); in_flight(1); $($options)* |b| {
                let size = b.param::<u32>(LEN);
                let x = b.input::<u32>(&size);
                let y = b.input::<u32>(&size);
                let p = gpu_task!(&size, |i| -> u32 { x[i] + y[i] * 2u32 });
                let q = gpu_task!(&size, |i| -> u32 { p[i] * y[i] + 1u32 });
                (size, x, y, q)
            })
        }
    };
}

elide_build!(elide_on_cpu, CpuDevice, fuse(on););
elide_build!(elide_off_cpu, CpuDevice, fuse(off););
elide_build!(elide_on_gpu, HeadlessDevice, fuse(on););
elide_build!(elide_off_gpu, HeadlessDevice, fuse(off););

/// The same chain, and a later stage `d` that reads `p` (not returned): the store is kept.
type LaterHandles = (
    Param<u32>,
    Stage<u32, D1>,
    Stage<u32, D1>,
    Stage<u32, D1>,
    Stage<u32, D1>,
);

macro_rules! later_build {
    ($name:ident, $device:ty, $($options:tt)*) => {
        fn $name(device: &Arc<$device>) -> Result<(Batch<$device>, LaterHandles), Error> {
            gpu_batch!("chain", on(device); in_flight(1); $($options)* |b| {
                let size = b.param::<u32>(LEN);
                let x = b.input::<u32>(&size);
                let y = b.input::<u32>(&size);
                let p = gpu_task!(&size, |i| -> u32 { x[i] + y[i] * 2u32 });
                let q = gpu_task!(&size, |i| -> u32 { p[i] * y[i] + 1u32 });
                let d = gpu_task!(&size, |i| -> u32 { p[i] + q[i] });
                (size, x, y, q, d)
            })
        }
    };
}

later_build!(later_on_cpu, CpuDevice, fuse(on););
later_build!(later_off_cpu, CpuDevice, fuse(off););
later_build!(later_on_gpu, HeadlessDevice, fuse(on););

/// The same chain with `p` returned and read by nothing else: the store is kept.
macro_rules! returned_build {
    ($name:ident, $device:ty, $($options:tt)*) => {
        fn $name(device: &Arc<$device>) -> Result<(Batch<$device>, LaterHandles), Error> {
            gpu_batch!("chain", on(device); in_flight(1); $($options)* |b| {
                let size = b.param::<u32>(LEN);
                let x = b.input::<u32>(&size);
                let y = b.input::<u32>(&size);
                let p = gpu_task!(&size, |i| -> u32 { x[i] + y[i] * 2u32 });
                let q = gpu_task!(&size, |i| -> u32 { p[i] * y[i] + 1u32 });
                (size, x, y, p, q)
            })
        }
    };
}

returned_build!(returned_on_cpu, CpuDevice, fuse(on););
returned_build!(returned_on_gpu, HeadlessDevice, fuse(on););

/// The frames of the elided tests: the first size, a size that is no multiple of the workgroup, none at all, the first
/// again, and the resize of `SIZES`.
const ELIDE_SIZES: [u32; 9] = [LEN, 257, 0, LEN, LEN, 257, 4096, 4096, 31];

/// One frame: the tickets named by `read` (indices into the batch's handles, as written by each block).
fn elide_frame<D: BatchDevice>(
    batch: &mut Batch<D>,
    sizes: (&Param<u32>, &Stage<u32, D1>, &Stage<u32, D1>),
    results: &[&Stage<u32, D1>],
    n: u32,
    number: u32,
) -> Vec<Vec<u32>>
where
    D::Buffer<u32>: 'static,
{
    let (x, y) = inputs(n, number);
    block_on(async {
        let mut run = batch.begin().await?;
        run.set(sizes.0, n)?;
        run.write(sizes.1, &x)?;
        run.write(sizes.2, &y)?;
        let tickets = results
            .iter()
            .map(|handle| run.ticket(handle))
            .collect::<Result<Vec<_>, _>>()?;
        let _submitted = run.submit()?;
        let mut out = Vec::new();
        for ticket in tickets {
            out.push(ticket.await?);
        }
        Ok::<_, Error>(out)
    })
    .unwrap()
}

fn elide_q<D: BatchDevice>(batch: &mut Batch<D>, h: &ElideHandles, n: u32, number: u32) -> Vec<u32>
where
    D::Buffer<u32>: 'static,
{
    elide_frame(batch, (&h.0, &h.1, &h.2), &[&h.3], n, number).remove(0)
}

#[test]
fn twin_an_elided_chain_equals_the_block_with_fuse_off_over_every_frame() {
    let (mut fused, fh) = elide_on_cpu(&Arc::new(CpuDevice::new().fusing())).unwrap();
    let (mut off, oh) = elide_off_cpu(&Arc::new(CpuDevice::new().fusing())).unwrap();
    let (mut plain, ph) = elide_on_cpu(&Arc::new(CpuDevice::new())).unwrap();
    assert_eq!(
        fused.pass_names(),
        ["p+q"],
        "one kernel on a twin that fuses"
    );
    assert_eq!(off.pass_names(), ["p", "q"]);
    assert_eq!(
        plain.pass_names(),
        ["p", "q"],
        "the default twin runs the members"
    );
    for (number, &n) in ELIDE_SIZES.iter().enumerate() {
        let number = u32::try_from(number).unwrap();
        let want = chain_model(n, number).1;
        let got = elide_q(&mut fused, &fh, n, number);
        assert_eq!(got, want, "frame {number} at {n} rows: the host loop");
        assert_eq!(
            got,
            elide_q(&mut off, &oh, n, number),
            "frame {number}: fuse(off)"
        );
        assert_eq!(
            got,
            elide_q(&mut plain, &ph, n, number),
            "frame {number}: the default twin"
        );
    }
    // The stages as written, however the block was built.
    assert_eq!(fused.stages(), off.stages());
    assert_eq!(fused.report(), off.report());
    let names: Vec<String> = fused.stages().into_iter().map(|stage| stage.name).collect();
    assert_eq!(names, ["p", "q"]);
}

#[test]
fn twin_a_chain_read_by_a_later_stage_keeps_its_store() {
    let (mut fused, fh) = later_on_cpu(&Arc::new(CpuDevice::new().fusing())).unwrap();
    let (mut off, oh) = later_off_cpu(&Arc::new(CpuDevice::new().fusing())).unwrap();
    assert_eq!(fused.pass_names(), ["p+q", "d"]);
    for (number, &n) in ELIDE_SIZES.iter().enumerate() {
        let number = u32::try_from(number).unwrap();
        let ((q, d), (want_q, want_d)) = (
            {
                let mut out = elide_frame(
                    &mut fused,
                    (&fh.0, &fh.1, &fh.2),
                    &[&fh.3, &fh.4],
                    n,
                    number,
                );
                (out.remove(0), out.remove(0))
            },
            {
                let (_, q, d) = chain_model(n, number);
                (q, d)
            },
        );
        assert_eq!(q, want_q, "frame {number}: q");
        assert_eq!(d, want_d, "frame {number}: d reads the first result");
        let mut written = elide_frame(&mut off, (&oh.0, &oh.1, &oh.2), &[&oh.3, &oh.4], n, number);
        assert_eq!(d, written.remove(1), "frame {number}: fuse(off)");
        if n >= 100 {
            // Not zeros: a dropped store would make `d` equal `q`.
            assert!(d.iter().zip(&q).any(|(d, q)| d != q), "frame {number}");
        }
    }
}

#[test]
fn twin_a_chain_whose_first_result_is_returned_stays_readable() {
    let (mut fused, fh) = returned_on_cpu(&Arc::new(CpuDevice::new().fusing())).unwrap();
    assert_eq!(fused.pass_names(), ["p+q"]);
    for (number, &n) in ELIDE_SIZES.iter().enumerate() {
        let number = u32::try_from(number).unwrap();
        let out = elide_frame(
            &mut fused,
            (&fh.0, &fh.1, &fh.2),
            &[&fh.3, &fh.4],
            n,
            number,
        );
        let (want_p, want_q, _) = chain_model(n, number);
        assert_eq!(out[0], want_p, "frame {number}: the returned first result");
        assert_eq!(out[1], want_q, "frame {number}: q");
    }
}

type ElideSigned = (Stage<i32, D1>, Stage<i32, D1>, Stage<i32, D1>);

macro_rules! signed_elide_build {
    ($name:ident, $device:ty, $($options:tt)*) => {
        fn $name(device: &Arc<$device>) -> Result<(Batch<$device>, ElideSigned), Error> {
            gpu_batch!("signed", on(device); in_flight(1); $($options)* |b| {
                let x = b.input::<i32>(LEN);
                let y = b.input::<i32>(LEN);
                let p = gpu_task!(LEN, |i| -> i32 { x[i] - y[i] - 500i32 });
                let q = gpu_task!(LEN, |i| -> i32 { p[i] * 3i32 + y[i] });
                (x, y, q)
            })
        }
    };
}

signed_elide_build!(signed_elide_on_cpu, CpuDevice, fuse(on););
signed_elide_build!(signed_elide_off_cpu, CpuDevice, fuse(off););
signed_elide_build!(signed_elide_on_gpu, HeadlessDevice, fuse(on););
signed_elide_build!(signed_elide_off_gpu, HeadlessDevice, fuse(off););

fn signed_elide_frame<D: BatchDevice>(batch: &mut Batch<D>, h: &ElideSigned) -> Vec<i32>
where
    D::Buffer<i32>: 'static,
{
    let (x, y) = signed_columns();
    block_on(async {
        let mut run = batch.begin().await?;
        run.write(&h.0, &x)?;
        run.write(&h.1, &y)?;
        let q = run.ticket(&h.2)?;
        let _submitted = run.submit()?;
        q.await
    })
    .unwrap()
}

#[test]
fn twin_an_elided_i32_chain_with_negative_values_equals_the_block_with_fuse_off() {
    let (mut fused, fh) = signed_elide_on_cpu(&Arc::new(CpuDevice::new().fusing())).unwrap();
    let (mut off, oh) = signed_elide_off_cpu(&Arc::new(CpuDevice::new().fusing())).unwrap();
    assert_eq!(fused.pass_names(), ["p+q"]);
    let got = signed_elide_frame(&mut fused, &fh);
    assert_eq!(got, signed_model().1);
    assert!(got.iter().any(|v| *v < 0));
    assert_eq!(got, signed_elide_frame(&mut off, &oh));
}

/// The repository's gather chain without its scatter: `rev` is read by nothing after the pair, `g` is returned.
type ElideRev = (Stage<Row, D1>, Stage<Row, D1>);

macro_rules! rev_elide_build {
    ($name:ident, $device:ty, $($options:tt)*) => {
        fn $name(device: &Arc<$device>) -> Result<(Batch<$device>, ElideRev), Error> {
            gpu_batch!("rev", on(device); in_flight(1); $($options)* |b| {
                let rows = b.input::<Row>(REV_ROWS);
                let last = b.param::<u32>(REV_ROWS - 1);
                let rev = gpu_task!(REV_ROWS, |i| -> u32 { last.get() - i });
                let g = gpu_task!(REV_ROWS, |i| -> Row { rows[rev[i]] });
                (rows, g)
            })
        }
    };
}

rev_elide_build!(rev_elide_on_cpu, CpuDevice, fuse(on););
rev_elide_build!(rev_elide_off_cpu, CpuDevice, fuse(off););
rev_elide_build!(rev_elide_on_gpu, HeadlessDevice, fuse(on););
rev_elide_build!(rev_elide_off_gpu, HeadlessDevice, fuse(off););

fn rev_elide_frame<D: BatchDevice>(batch: &mut Batch<D>, h: &ElideRev) -> Vec<(u32, u32, u32)>
where
    D::Buffer<Row>: 'static,
{
    let input = rev_rows();
    block_on(async {
        let mut run = batch.begin().await?;
        run.write(&h.0, &input)?;
        let g = run.ticket(&h.1)?;
        let _submitted = run.submit()?;
        Ok::<_, Error>(
            g.await?
                .iter()
                .map(|row| (row.life.to_bits(), row.flags, row.tag))
                .collect(),
        )
    })
    .unwrap()
}

fn rev_elide_model() -> Vec<(u32, u32, u32)> {
    let rows = rev_rows();
    let last = (REV_ROWS - 1) as usize;
    (0..rows.len())
        .map(|i| {
            let row = &rows[last - i];
            (row.life.to_bits(), row.flags, row.tag)
        })
        .collect()
}

#[test]
fn twin_an_elided_gather_chain_with_a_struct_result_equals_the_block_with_fuse_off() {
    let (mut fused, fh) = rev_elide_on_cpu(&Arc::new(CpuDevice::new().fusing())).unwrap();
    let (mut off, oh) = rev_elide_off_cpu(&Arc::new(CpuDevice::new().fusing())).unwrap();
    assert_eq!(fused.pass_names(), ["rev+g"]);
    let got = rev_elide_frame(&mut fused, &fh);
    assert_eq!(got, rev_elide_model());
    assert_eq!(got, rev_elide_frame(&mut off, &oh));
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_an_elided_chain_equals_the_unfused_batch_and_the_twin_over_every_frame() {
    let device = private_device();
    let (mut fused, fh) = elide_on_gpu(&device).unwrap();
    let (mut off, oh) = elide_off_gpu(&device).unwrap();
    assert_eq!(
        fused.pass_names(),
        ["p+q"],
        "the GPU runs the chain as one kernel"
    );
    assert_eq!(off.pass_names(), ["p", "q"]);
    let (mut reference, rh) = elide_off_cpu(&Arc::new(CpuDevice::new())).unwrap();
    for (number, &n) in ELIDE_SIZES.iter().enumerate() {
        let number = u32::try_from(number).unwrap();
        let want = elide_q(&mut reference, &rh, n, number);
        assert!(
            want == chain_model(n, number).1,
            "frame {number}: reference"
        );
        assert!(
            elide_q(&mut fused, &fh, n, number) == want,
            "frame {number}: elided against the twin"
        );
        assert!(
            elide_q(&mut off, &oh, n, number) == want,
            "frame {number}: fuse(off) against the twin"
        );
    }
    assert_eq!(fused.stages(), reference.stages());
    assert_eq!(fused.report(), reference.report());
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_an_elided_chain_past_the_dispatch_limit_equals_the_unfused_batch() {
    // 2^24 rows at 256 per workgroup is 65536 workgroups, one past the per-dimension limit: the launch takes the split
    // variant of the elided kernel.
    let device = private_device();
    let (mut fused, fh) = elide_on_gpu(&device).unwrap();
    let (mut off, oh) = elide_off_gpu(&device).unwrap();
    assert_eq!(fused.pass_names(), ["p+q"]);
    let n = 1u32 << 24;
    let got = elide_q(&mut fused, &fh, n, 0);
    assert!(got == chain_model(n, 0).1, "2^24 rows: against the model");
    assert!(
        got == elide_q(&mut off, &oh, n, 0),
        "2^24 rows: elided against unfused"
    );
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_a_device_limited_below_the_fused_count_runs_the_members_of_an_elided_chain() {
    // The members bind three buffers each; the elided kernel binds four (two inputs and the two results).
    let opened = HeadlessDevice::new().expect("a GPU adapter is required");
    let with = |buffers: u32| {
        let mut limits = opened.limits().clone();
        limits.max_storage_buffers_per_shader_stage = buffers;
        Arc::new(
            HeadlessDevice::new()
                .expect("a GPU adapter is required")
                .with_limits(limits)
                .expect("a lowered limit is accepted"),
        )
    };
    let (mut fused, fh) = elide_on_gpu(&with(3)).unwrap();
    assert_eq!(
        fused.pass_names(),
        ["p", "q"],
        "the members, not the elided kernel"
    );
    for (number, &n) in SIZES.iter().enumerate() {
        let number = u32::try_from(number).unwrap();
        assert!(
            elide_q(&mut fused, &fh, n, number) == chain_model(n, number).1,
            "frame {number}: the members' result"
        );
    }
    let (roomy, _) = elide_on_gpu(&with(4)).unwrap();
    assert_eq!(roomy.pass_names(), ["p+q"]);
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_a_chain_read_by_a_later_stage_keeps_its_store() {
    let device = private_device();
    let (mut fused, fh) = later_on_gpu(&device).unwrap();
    assert_eq!(fused.pass_names(), ["p+q", "d"]);
    for (number, &n) in SIZES.iter().enumerate() {
        let number = u32::try_from(number).unwrap();
        let out = elide_frame(
            &mut fused,
            (&fh.0, &fh.1, &fh.2),
            &[&fh.3, &fh.4],
            n,
            number,
        );
        let (_, want_q, want_d) = chain_model(n, number);
        assert!(out[0] == want_q, "frame {number}: q");
        assert!(
            out[1] == want_d,
            "frame {number}: d, which reads the first result"
        );
    }
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_a_returned_first_result_of_a_chain_is_stored() {
    let device = private_device();
    let (mut fused, fh) = returned_on_gpu(&device).unwrap();
    assert_eq!(fused.pass_names(), ["p+q"]);
    let out = elide_frame(&mut fused, (&fh.0, &fh.1, &fh.2), &[&fh.3, &fh.4], LEN, 3);
    let (want_p, want_q, _) = chain_model(LEN, 3);
    assert!(out[0] == want_p, "the returned first result");
    assert!(out[1] == want_q, "q");
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_an_elided_i32_chain_with_negative_values_equals_the_unfused_batch() {
    let device = private_device();
    let (mut fused, fh) = signed_elide_on_gpu(&device).unwrap();
    let (mut off, oh) = signed_elide_off_gpu(&device).unwrap();
    assert_eq!(fused.pass_names(), ["p+q"]);
    let (mut reference, rh) = signed_elide_off_cpu(&Arc::new(CpuDevice::new())).unwrap();
    let want = signed_elide_frame(&mut reference, &rh);
    assert!(want == signed_model().1, "the twin against the model");
    assert!(
        signed_elide_frame(&mut fused, &fh) == want,
        "elided i32 on the GPU against the twin"
    );
    assert!(
        signed_elide_frame(&mut off, &oh) == want,
        "fuse(off) on the GPU against the twin"
    );
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_an_elided_gather_chain_with_a_struct_result_equals_the_unfused_batch() {
    let device = private_device();
    let (mut fused, fh) = rev_elide_on_gpu(&device).unwrap();
    let (mut off, oh) = rev_elide_off_gpu(&device).unwrap();
    assert_eq!(fused.pass_names(), ["rev+g"]);
    let got = rev_elide_frame(&mut fused, &fh);
    assert!(got == rev_elide_model(), "against the host loop");
    assert!(
        got == rev_elide_frame(&mut off, &oh),
        "against the block as written"
    );
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_frame_timing_names_an_elided_chain_as_one_pass() {
    let device = private_device();
    let (elided, _) = elide_on_gpu(&device).unwrap();
    let (off, _) = elide_off_gpu(&device).unwrap();
    assert_eq!(elided.pass_names(), ["p+q"]);
    assert_eq!(off.pass_names(), ["p", "q"]);
}

// ---- f32: the chain's first result is a product, the consumer a sum, a difference or a multiply-add ----
//
// The f32 word of m14.pfcm2 is "refused": a hand-written elided kernel and the one `fuse(on);` built (this block before
// the macro refused the word for f32) differed from the block as written in 288 rows (`p + z`) and 268 rows (`p - z`)
// of 1000 on the RTX 5090, the product contracted into the consumer's operation; `p * w + z` was equal. So the macro
// keeps the store of an f32 chain, and these tests pin that: no later reader, `p` not returned, yet the pass keeps
// its store and the results equal the block as written bit for bit.

type ElideFloat = ([Stage<f32, D1>; 4], Stage<f32, D1>);

macro_rules! float_elide_build {
    (sum, $name:ident, $device:ty, $($option:tt)*) => {
        // An f32 chain keeps its store, so `p` is bound and nothing reads it after the pair.
        #[allow(unused_variables)]
        fn $name(device: &Arc<$device>) -> Result<(Batch<$device>, ElideFloat), Error> {
            gpu_batch!("float elide", on(device); in_flight(1); $($option)* |b| {
                let x = b.input::<f32>(LEN);
                let y = b.input::<f32>(LEN);
                let z = b.input::<f32>(LEN);
                let w = b.input::<f32>(LEN);
                let p = gpu_task!(LEN, |i| -> f32 { x[i] * y[i] });
                let q = gpu_task!(LEN, |i| -> f32 { p[i] + z[i] });
                ([x, y, z, w], q)
            })
        }
    };
    (diff, $name:ident, $device:ty, $($option:tt)*) => {
        // An f32 chain keeps its store, so `p` is bound and nothing reads it after the pair.
        #[allow(unused_variables)]
        fn $name(device: &Arc<$device>) -> Result<(Batch<$device>, ElideFloat), Error> {
            gpu_batch!("float elide", on(device); in_flight(1); $($option)* |b| {
                let x = b.input::<f32>(LEN);
                let y = b.input::<f32>(LEN);
                let z = b.input::<f32>(LEN);
                let w = b.input::<f32>(LEN);
                let p = gpu_task!(LEN, |i| -> f32 { x[i] * y[i] });
                let q = gpu_task!(LEN, |i| -> f32 { p[i] - z[i] });
                ([x, y, z, w], q)
            })
        }
    };
    (madd, $name:ident, $device:ty, $($option:tt)*) => {
        // An f32 chain keeps its store, so `p` is bound and nothing reads it after the pair.
        #[allow(unused_variables)]
        fn $name(device: &Arc<$device>) -> Result<(Batch<$device>, ElideFloat), Error> {
            gpu_batch!("float elide", on(device); in_flight(1); $($option)* |b| {
                let x = b.input::<f32>(LEN);
                let y = b.input::<f32>(LEN);
                let z = b.input::<f32>(LEN);
                let w = b.input::<f32>(LEN);
                let p = gpu_task!(LEN, |i| -> f32 { x[i] * y[i] });
                let q = gpu_task!(LEN, |i| -> f32 { p[i] * w[i] + z[i] });
                ([x, y, z, w], q)
            })
        }
    };
}
float_elide_build!(sum, sum_on_cpu, CpuDevice, fuse(on););
float_elide_build!(sum, sum_off_cpu, CpuDevice, fuse(off););
float_elide_build!(sum, sum_on_gpu, HeadlessDevice, fuse(on););
float_elide_build!(sum, sum_off_gpu, HeadlessDevice, fuse(off););
float_elide_build!(diff, diff_on_cpu, CpuDevice, fuse(on););
float_elide_build!(diff, diff_off_cpu, CpuDevice, fuse(off););
float_elide_build!(diff, diff_on_gpu, HeadlessDevice, fuse(on););
float_elide_build!(diff, diff_off_gpu, HeadlessDevice, fuse(off););
float_elide_build!(madd, madd_on_cpu, CpuDevice, fuse(on););
float_elide_build!(madd, madd_off_cpu, CpuDevice, fuse(off););
float_elide_build!(madd, madd_on_gpu, HeadlessDevice, fuse(on););
float_elide_build!(madd, madd_off_gpu, HeadlessDevice, fuse(off););

fn float_elide_columns() -> [Vec<f32>; 4] {
    [0u32, 1, 2, 3].map(|k| {
        (0..LEN)
            .map(|i| ((i * (k + 3) + 11 * k) % 997) as f32 * 0.0137 - 3.1)
            .collect()
    })
}

fn float_elide_frame<D: BatchDevice>(batch: &mut Batch<D>, h: &ElideFloat) -> Vec<u32>
where
    D::Buffer<f32>: 'static,
{
    let columns = float_elide_columns();
    block_on(async {
        let mut run = batch.begin().await?;
        for (handle, column) in h.0.iter().zip(&columns) {
            run.write(handle, column)?;
        }
        let q = run.ticket(&h.1)?;
        let _submitted = run.submit()?;
        Ok::<_, Error>(q.await?.into_iter().map(f32::to_bits).collect::<Vec<u32>>())
    })
    .unwrap()
}

/// Rows where a contracted multiply-add rounds differently from the two operations: the shape is not vacuous.
fn float_elide_differing(shape: &str) -> usize {
    let [x, y, z, w] = float_elide_columns();
    (0..LEN as usize)
        .filter(|&i| match shape {
            "sum" => x[i].mul_add(y[i], z[i]) != x[i] * y[i] + z[i],
            "diff" => x[i].mul_add(y[i], -z[i]) != x[i] * y[i] - z[i],
            _ => (x[i] * y[i]).mul_add(w[i], z[i]) != (x[i] * y[i]) * w[i] + z[i],
        })
        .count()
}

#[test]
fn twin_an_f32_chain_with_no_later_reader_keeps_its_store_and_equals_the_block_with_fuse_off_bit_for_bit()
 {
    for shape in ["sum", "diff", "madd"] {
        let differing = float_elide_differing(shape);
        assert!(
            differing > 50,
            "{shape}: {differing} rows of {LEN} round differently"
        );
    }
    let twin = Arc::new(CpuDevice::new().fusing());
    macro_rules! shape {
        ($label:literal, $on:ident, $off:ident) => {{
            let (mut fused, fh) = $on(&twin).unwrap();
            let (mut off, oh) = $off(&twin).unwrap();
            assert_eq!(fused.pass_names(), ["p+q"], $label);
            assert!(
                float_elide_frame(&mut fused, &fh) == float_elide_frame(&mut off, &oh),
                "twin, {}: fused chain against its members, bit for bit",
                $label
            );
        }};
    }
    shape!("p + z", sum_on_cpu, sum_off_cpu);
    shape!("p - z", diff_on_cpu, diff_off_cpu);
    shape!("p * w + z", madd_on_cpu, madd_off_cpu);
}

#[test]
#[ignore = "example validation runs only in full verification"]
fn gpu_an_f32_chain_with_no_later_reader_keeps_its_store_and_equals_the_unfused_batch_bit_for_bit()
{
    let device = private_device();
    let mut failures: Vec<String> = Vec::new();
    macro_rules! shape {
        ($label:literal, $on:ident, $off:ident) => {{
            let (mut fused, fh) = $on(&device).unwrap();
            let (mut off, oh) = $off(&device).unwrap();
            assert_eq!(
                fused.pass_names(),
                ["p+q"],
                "{}: the GPU ran the chain",
                $label
            );
            let (got, want) = (
                float_elide_frame(&mut fused, &fh),
                float_elide_frame(&mut off, &oh),
            );
            let differing = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            println!("elided f32, {}: {differing} rows differ", $label);
            if got != want {
                failures.push(format!("{}: {differing} rows differ", $label));
            }
        }};
    }
    shape!("p + z", sum_on_gpu, sum_off_gpu);
    shape!("p - z", diff_on_gpu, diff_off_gpu);
    shape!("p * w + z", madd_on_gpu, madd_off_gpu);
    assert!(
        failures.is_empty(),
        "GPU: fused chain against unfused, bit for bit: {failures:?}"
    );
}
