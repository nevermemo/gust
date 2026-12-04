//! The binning operation on a real adapter (slice m14.bin1): `bin::BinPlan` against the host counting sort of
//! `tests::binning`, per cell as sets (the order inside a cell is unspecified). Each test logs the adapter through
//! `gpu::device`; these are the first adapter's tests, and the Radeon 890M half is owed (the machine's two adapters are
//! the lanes' business, not this file's).

use gust_wgpu::{DeviceHandle, GpuBufferAccess, GpuVec};

use super::{counted, device, lowered_workgroup_device};
use crate::{
    Error, Variant,
    bin::BinPlan,
    record::Sink,
    schedule::TileSchedule,
    tests::{
        binning::{
            Binned, CELLS, SENTINEL, SIZES, STRAY_CELLS, STRAY_KEYS, assert_binned, key_shapes,
            reference, values_f32, values_i32, values_u32,
        },
        common::assert_same,
    },
    timed,
};

/// The buffers one run writes, full of the sentinel, and the keys.
struct Operands {
    keys: GpuVec<u32>,
    counts: GpuVec<u32>,
    starts: GpuVec<u32>,
    order: GpuVec<u32>,
}

impl Operands {
    fn new(device: &DeviceHandle, keys: &[u32], cells: u32) -> Self {
        let sentinel = |len: usize| GpuVec::from_slice_on(device, &vec![SENTINEL; len]).unwrap();
        Self {
            keys: GpuVec::from_slice_on(device, keys).unwrap(),
            counts: sentinel(cells as usize),
            starts: sentinel(cells as usize),
            order: sentinel(keys.len()),
        }
    }

    fn read(&self, pay: Vec<u32>) -> Binned {
        Binned {
            counts: self.counts.to_vec().unwrap(),
            starts: self.starts.to_vec().unwrap(),
            order: self.order.to_vec().unwrap(),
            pay,
        }
    }
}

/// One `BinPlan::append` run on fresh operands, read back.
fn gpu_bin(device: &DeviceHandle, plan: &BinPlan, keys: &[u32]) -> Binned {
    let operands = Operands::new(device, keys, plan.cells());
    let mut sink = Sink::new();
    plan.append(
        &mut sink,
        &operands.keys,
        &operands.counts,
        &operands.starts,
        &operands.order,
    )
    .unwrap();
    sink.dispatch(device).unwrap();
    assert_same(
        &operands.keys.to_vec().unwrap(),
        keys,
        "the keys after the run",
    );
    operands.read(Vec::new())
}

macro_rules! gpu_gather {
    ($(#[$meta:meta])* $name:ident, $method:ident, $ty:ty, $from_bits:expr, $to_bits:expr) => {
        $(#[$meta])*
        fn $name(device: &DeviceHandle, plan: &BinPlan, keys: &[u32], values: &[$ty]) -> Binned {
            let operands = Operands::new(device, keys, plan.cells());
            let device_values = GpuVec::from_slice_on(device, values).unwrap();
            let pay =
                GpuVec::from_slice_on(device, &vec![($from_bits)(SENTINEL); keys.len()]).unwrap();
            let mut sink = Sink::new();
            plan.$method(
                &mut sink,
                &operands.keys,
                &device_values,
                &operands.counts,
                &operands.starts,
                &operands.order,
                &pay,
            )
            .unwrap();
            sink.dispatch(device).unwrap();
            assert_same(
                &operands.keys.to_vec().unwrap(),
                keys,
                "the keys after the run",
            );
            let bits_after: Vec<u32> = device_values
                .to_vec()
                .unwrap()
                .iter()
                .map(|value| ($to_bits)(*value))
                .collect();
            let bits_before: Vec<u32> = values.iter().map(|value| ($to_bits)(*value)).collect();
            assert_eq!(bits_after, bits_before, "the values after the run");
            operands.read(
                pay.to_vec()
                    .unwrap()
                    .iter()
                    .map(|value| ($to_bits)(*value))
                    .collect(),
            )
        }
    };
}

gpu_gather!(
    /// One `append_gather_u32` run on fresh operands, read back.
    gpu_gather_u32,
    append_gather_u32,
    u32,
    |bits: u32| bits,
    |value: u32| value
);
gpu_gather!(
    /// One `append_gather_i32` run on fresh operands, read back.
    gpu_gather_i32,
    append_gather_i32,
    i32,
    |bits: u32| bits as i32,
    |value: i32| value as u32
);
gpu_gather!(
    /// One `append_gather_f32` run on fresh operands, read back.
    gpu_gather_f32,
    append_gather_f32,
    f32,
    f32::from_bits,
    f32::to_bits
);

/// The binning of every key shape at every boundary: one element, a workgroup and its neighbours, a scan tile, a length
/// that is no multiple of anything and one past a chunk, over one cell (every key in it), a few cells, a workgroup of
/// cells and a thousand; the plan is made once for each pair and appended for every key shape.
#[test]
fn gpu_binning_equals_the_host_counting_sort_at_every_boundary() {
    let device = device();
    for n in SIZES {
        for cells in CELLS {
            let plan = BinPlan::new(&device, None, u32::try_from(n).unwrap(), cells).unwrap();
            assert_eq!(
                (plan.len(), plan.cells(), plan.is_empty()),
                (n as u32, cells, false)
            );
            for (shape, keys) in key_shapes(n, cells) {
                let label = format!("{shape}, n = {n}, cells = {cells}");
                assert_binned(&label, &keys, cells, &gpu_bin(&device, &plan, &keys), None);
            }
        }
    }
    // The variant of the scan of the counts is the caller's to choose: the same results for the shipped one and both
    // named ones, at a few shapes (one scan tile and several, a thousand cells).
    for variant in [None, Some(Variant::V0), Some(Variant::V1)] {
        for (n, cells) in [(257usize, 7u32), (4_097, 1_000), (200_003, 1_000)] {
            let plan = BinPlan::new(&device, variant, u32::try_from(n).unwrap(), cells).unwrap();
            for (shape, keys) in key_shapes(n, cells) {
                let label = format!("{variant:?}, {shape}, n = {n}, cells = {cells}");
                assert_binned(&label, &keys, cells, &gpu_bin(&device, &plan, &keys), None);
            }
        }
    }
}

/// The launches of every kernel (the clear, the count, the scan and the scatter) are split by the host past a lowered
/// workgroup limit (3 workgroups), and the results equal the host reference, for the plain form and one gather.
#[test]
fn gpu_binning_past_a_lowered_workgroup_limit_is_split_and_equals_the_host_reference() {
    let device = lowered_workgroup_device();
    let (n, cells) = (4_097usize, 1_000u32);
    let plan = BinPlan::new(&device, None, u32::try_from(n).unwrap(), cells).unwrap();
    let values = values_u32(n);
    for (shape, keys) in key_shapes(n, cells) {
        let label = format!("lowered limit, {shape}, n = {n}, cells = {cells}");
        assert_binned(&label, &keys, cells, &gpu_bin(&device, &plan, &keys), None);
        assert_binned(
            &format!("u32, {label}"),
            &keys,
            cells,
            &gpu_gather_u32(&device, &plan, &keys, &values),
            Some(&values),
        );
    }
}

/// Each payload form writes `pay[k] == values[order[k]]` with the counts, starts and order of the plain form, for the
/// three element types (the `f32` bits are copied, `-0.0` included).
#[test]
fn gpu_each_gather_writes_its_payload_in_cell_order_at_every_boundary() {
    let device = device();
    for n in [1usize, 255, 257, 4_097, 200_003] {
        for cells in [1u32, 7, 1_000] {
            let plan = BinPlan::new(&device, None, u32::try_from(n).unwrap(), cells).unwrap();
            let unsigned = values_u32(n);
            let signed = values_i32(n);
            let signed_bits: Vec<u32> = signed.iter().map(|value| *value as u32).collect();
            let floats = values_f32(n);
            let float_bits: Vec<u32> = floats.iter().map(|value| value.to_bits()).collect();
            for (shape, keys) in key_shapes(n, cells) {
                let label = format!("{shape}, n = {n}, cells = {cells}");
                assert_binned(
                    &format!("u32, {label}"),
                    &keys,
                    cells,
                    &gpu_gather_u32(&device, &plan, &keys, &unsigned),
                    Some(&unsigned),
                );
                assert_binned(
                    &format!("i32, {label}"),
                    &keys,
                    cells,
                    &gpu_gather_i32(&device, &plan, &keys, &signed),
                    Some(&signed_bits),
                );
                assert_binned(
                    &format!("f32, {label}"),
                    &keys,
                    cells,
                    &gpu_gather_f32(&device, &plan, &keys, &floats),
                    Some(&float_bits),
                );
            }
        }
    }
}

/// A key that is not below the number of cells is in no cell: it is not counted, nothing is written for it, and the slots
/// past the placed elements keep what they held (the sentinel), in `order` and in the payload.
#[test]
fn gpu_an_out_of_range_key_is_skipped_and_nothing_is_written_out_of_bounds() {
    let device = device();
    let n = STRAY_KEYS.len();
    assert_eq!(reference(&STRAY_KEYS, STRAY_CELLS).placed, 4);
    let plan = BinPlan::new(&device, None, n as u32, STRAY_CELLS).unwrap();
    assert_binned(
        "stray keys",
        &STRAY_KEYS,
        STRAY_CELLS,
        &gpu_bin(&device, &plan, &STRAY_KEYS),
        None,
    );
    let unsigned = values_u32(n);
    assert_binned(
        "stray keys, u32 payload",
        &STRAY_KEYS,
        STRAY_CELLS,
        &gpu_gather_u32(&device, &plan, &STRAY_KEYS, &unsigned),
        Some(&unsigned),
    );
    let signed = values_i32(n);
    let signed_bits: Vec<u32> = signed.iter().map(|value| *value as u32).collect();
    assert_binned(
        "stray keys, i32 payload",
        &STRAY_KEYS,
        STRAY_CELLS,
        &gpu_gather_i32(&device, &plan, &STRAY_KEYS, &signed),
        Some(&signed_bits),
    );
    let floats = values_f32(n);
    let float_bits: Vec<u32> = floats.iter().map(|value| value.to_bits()).collect();
    assert_binned(
        "stray keys, f32 payload",
        &STRAY_KEYS,
        STRAY_CELLS,
        &gpu_gather_f32(&device, &plan, &STRAY_KEYS, &floats),
        Some(&float_bits),
    );
    // Every key out of range: nothing is placed, and the whole of `order` is untouched.
    let all_stray = [STRAY_CELLS, 100, u32::MAX, 4];
    let plan = BinPlan::new(&device, None, 4, STRAY_CELLS).unwrap();
    let binned = gpu_bin(&device, &plan, &all_stray);
    assert_same(&binned.counts, &[0, 0, 0], "counts of only stray keys");
    assert_same(&binned.starts, &[0, 0, 0], "starts of only stray keys");
    assert_same(&binned.order, &[SENTINEL; 4], "order of only stray keys");
}

/// An empty input or no cells has no plan, and an operand of the wrong length is `Error::Length` at the append with
/// nothing appended, for every operand of every form.
#[test]
fn gpu_a_plan_refuses_an_empty_shape_and_operands_of_the_wrong_length() {
    let device = device();
    assert!(matches!(
        BinPlan::new(&device, None, 0, 4),
        Err(Error::Empty)
    ));
    assert!(matches!(
        BinPlan::new(&device, None, 4, 0),
        Err(Error::Empty)
    ));
    assert!(matches!(
        BinPlan::new(&device, None, 0, 0),
        Err(Error::Empty)
    ));

    let make = |len: u32| GpuVec::<u32>::zeroed_on(&device, len).unwrap();
    let make_signed = |len: u32| GpuVec::<i32>::zeroed_on(&device, len).unwrap();
    let make_float = |len: u32| GpuVec::<f32>::zeroed_on(&device, len).unwrap();
    // Five elements, three cells: the right operands, and one element too few or too many.
    let (keys, order, counts, starts) = (make(5), make(5), make(3), make(3));
    let (short, long, two) = (make(4), make(6), make(2));
    let buffer_of_four = device.create_typed_buffer("four", &[0u32; 4], GpuBufferAccess::ReadWrite);
    let plan = BinPlan::new(&device, None, 5, 3).unwrap();
    let mut sink = Sink::new();
    let length = |result: Result<(), Error>, expected: u32, actual: u32| match result {
        Err(Error::Length {
            expected: got_expected,
            actual: got_actual,
        }) => assert_eq!((got_expected, got_actual), (expected, actual)),
        other => panic!("expected a Length error, got {other:?}"),
    };
    length(
        plan.append(&mut sink, &short, &counts, &starts, &order),
        5,
        4,
    );
    length(
        plan.append(&mut sink, &buffer_of_four, &counts, &starts, &order),
        5,
        4,
    );
    length(plan.append(&mut sink, &keys, &two, &starts, &order), 3, 2);
    length(plan.append(&mut sink, &keys, &counts, &long, &order), 3, 6);
    length(
        plan.append(&mut sink, &keys, &counts, &starts, &short),
        5,
        4,
    );
    let (values, pay) = (make(5), make(5));
    length(
        plan.append_gather_u32(&mut sink, &keys, &short, &counts, &starts, &order, &pay),
        5,
        4,
    );
    length(
        plan.append_gather_u32(&mut sink, &keys, &values, &counts, &starts, &order, &long),
        5,
        6,
    );
    length(
        plan.append_gather_u32(&mut sink, &keys, &values, &two, &starts, &order, &pay),
        3,
        2,
    );
    let (signed_values, signed_short) = (make_signed(5), make_signed(4));
    length(
        plan.append_gather_i32(
            &mut sink,
            &keys,
            &signed_values,
            &counts,
            &starts,
            &order,
            &signed_short,
        ),
        5,
        4,
    );
    let (float_values, float_long, float_pay) = (make_float(5), make_float(6), make_float(5));
    length(
        plan.append_gather_f32(
            &mut sink,
            &keys,
            &float_long,
            &counts,
            &starts,
            &order,
            &float_pay,
        ),
        5,
        6,
    );
    length(
        plan.append_gather_f32(
            &mut sink,
            &short,
            &float_values,
            &counts,
            &starts,
            &order,
            &float_pay,
        ),
        5,
        4,
    );
    assert_eq!(sink.len(), 0, "nothing is appended on an error");
}

/// A length past the storage binding limit is a `DeviceLimit` error before any buffer is taken: the pipeline cache and
/// the pool are untouched. The elements and the cells are each the length in turn.
#[test]
fn gpu_a_plan_past_the_binding_limit_is_a_device_limit_error_before_any_buffer() {
    let turn = counted();
    // The portable limits: 128 MiB bindings, 2^25 four-byte elements.
    let device = turn.device();
    let limit = device.limits().max_storage_buffer_binding_size;
    let past = u32::try_from(limit / 4).unwrap() + 1;
    let cache = device.pipeline_cache_stats();
    let pool = device.buffer_pool_stats();
    let expect_limit = |which: &str, result: Result<BinPlan, Error>| match result {
        Err(Error::Device(gust_wgpu::Error::DeviceLimit {
            limit: name,
            requested,
            maximum,
            ..
        })) => {
            assert_eq!(name, "max_storage_buffer_binding_size", "{which}");
            assert_eq!((requested, maximum), (limit + 4, limit), "{which}");
        }
        Err(other) => panic!("{which}: expected a DeviceLimit error, got {other:?}"),
        Ok(_) => panic!("{which}: expected a DeviceLimit error, got a plan"),
    };
    expect_limit("elements", BinPlan::new(&device, None, past, 1));
    expect_limit("cells", BinPlan::new(&device, None, 1, past));
    assert_eq!(
        device.pipeline_cache_stats(),
        cache,
        "nothing was compiled or dispatched"
    );
    let after = device.buffer_pool_stats();
    assert_eq!(
        (after.hits, after.misses, after.outstanding),
        (pool.hits, pool.misses, pool.outstanding)
    );
    // One element fewer is inside the limit: a plan for it is made (no buffer of that size is taken by the plan).
    assert!(BinPlan::new(&device, None, past - 1, 1).is_ok());
}

/// A plan appended through a `Sink` is one batch of the `timed` scope; run again on other keys it overwrites the counts
/// and starts whole (no stale data from the first run), and neither the plan nor a rebuild takes a new buffer from the
/// pool once the operands exist. The runs are on the lane that reads the device's counters.
#[test]
fn gpu_a_binning_list_is_one_batch_and_rebuilds_take_no_new_buffers() {
    let turn = counted();
    let device = turn.device();
    let (n, cells) = (70_001usize, 1_000u32);
    let shapes = key_shapes(n, cells);
    let keys_a = shapes[0].1.clone();
    let keys_b = shapes[5].1.clone();
    let operands_a = Operands::new(&device, &keys_a, cells);
    let operands_b = GpuVec::from_slice_on(&device, &keys_b).unwrap();
    let values = GpuVec::from_slice_on(&device, &values_u32(n)).unwrap();
    let pay = GpuVec::from_slice_on(&device, &vec![SENTINEL; n]).unwrap();
    let values_host = values_u32(n);
    let stats = || {
        let stats = device.buffer_pool_stats();
        (stats.hits, stats.misses)
    };

    let outstanding_before_plan = device.buffer_pool_stats().outstanding;
    let plan = BinPlan::new(&device, None, n as u32, cells).unwrap();
    assert!(
        device.buffer_pool_stats().outstanding > outstanding_before_plan,
        "the plan holds pooled buffers"
    );

    let round = |plan: &BinPlan, keys: &GpuVec<u32>| {
        let mut sink = Sink::new();
        plan.append_gather_u32(
            &mut sink,
            keys,
            &values,
            &operands_a.counts,
            &operands_a.starts,
            &operands_a.order,
            &pay,
        )
        .unwrap();
        // The clear, the count, the scan of the counts (the tile schedule of the shipped variant) and the scatter.
        assert_eq!(
            sink.len(),
            3 + TileSchedule::new(cells).unwrap().dispatches()
        );
        let run = timed(|| sink.dispatch(&device)).unwrap();
        assert_eq!(run.time.batches, 1);
    };
    let check = |label: &str, keys: &[u32]| {
        assert_binned(
            label,
            keys,
            cells,
            &operands_a.read(pay.to_vec().unwrap()),
            Some(&values_host),
        );
    };

    round(&plan, &operands_a.keys);
    check("the first run", &keys_a);
    // A re-append and its run take nothing from the pool, not a hit and not a miss (the read-backs of `check` do, so
    // the counters are read around the round alone).
    let before = stats();
    round(&plan, &operands_b);
    assert_eq!(stats(), before, "the re-append on other keys took a buffer");
    check("the re-append on other keys", &keys_b);
    let before = stats();
    round(&plan, &operands_a.keys);
    assert_eq!(stats(), before, "the second re-append took a buffer");
    check("the re-append on the first keys again", &keys_a);

    // Dropping the plan returns its buffers; a plan of the same shape takes them again, not new ones.
    drop(plan);
    assert_eq!(
        device.buffer_pool_stats().outstanding,
        outstanding_before_plan,
        "the dropped plan returned its buffers"
    );
    let misses = device.buffer_pool_stats().misses;
    let plan = BinPlan::new(&device, None, n as u32, cells).unwrap();
    assert_eq!(
        device.buffer_pool_stats().misses,
        misses,
        "a plan of the same shape allocated"
    );
    round(&plan, &operands_b);
    check("the second plan", &keys_b);
    assert_eq!(
        device.buffer_pool_stats().misses,
        misses,
        "a run of the second plan allocated"
    );
    drop(plan);
    assert_eq!(
        device.buffer_pool_stats().outstanding,
        outstanding_before_plan
    );
}
