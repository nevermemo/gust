//! The binning operation (`bin::BinPlan`): the independent host reference (a counting sort), the key and payload
//! cases both backends run, and the CPU twin of the kernels. The adapter tests are `gpu::binning`; each backend is
//! compared with the reference, never with the other.
//!
//! The reference compares per cell as sets: the order inside a cell is unspecified on the device, and the twin's
//! ascending order is not promised either.

use gust::{
    Independent,
    cpu::{CpuBuffer, CpuDevice},
};

use super::common::{Rng, assert_same};
use crate::{bin_kernels, cpu};

/// What every result buffer holds before a run: a run must overwrite `counts` and `starts` whole, and the slots of
/// `order` and of a payload past the placed elements must keep it.
pub(super) const SENTINEL: u32 = 0xDEAD_BEEF;

/// The element counts of the cases: around the workgroup size (256), the scan's tile (4096) and a length that is no
/// multiple of anything, then past the chunk of 65 536.
pub(super) const SIZES: [usize; 8] = [1, 2, 255, 256, 257, 4_097, 65_537, 200_003];

/// The numbers of cells of the cases: one cell, a few, the workgroup size and a thousand (one scan span).
pub(super) const CELLS: [u32; 4] = [1, 7, 256, 1_000];

/// The result buffers of one run, read back: bit patterns for a payload (`pay` is empty for a run without one).
pub(super) struct Binned {
    pub(super) counts: Vec<u32>,
    pub(super) starts: Vec<u32>,
    pub(super) order: Vec<u32>,
    pub(super) pay: Vec<u32>,
}

/// The independent reference: a counting sort of the elements whose key is below `cells`, each cell's elements in
/// ascending order.
pub(super) struct Reference {
    pub(super) counts: Vec<u32>,
    pub(super) starts: Vec<u32>,
    pub(super) members: Vec<Vec<u32>>,
    pub(super) placed: usize,
}

pub(super) fn reference(keys: &[u32], cells: u32) -> Reference {
    let mut members = vec![Vec::new(); cells as usize];
    for (index, key) in keys.iter().enumerate() {
        if *key < cells {
            members[*key as usize].push(u32::try_from(index).unwrap());
        }
    }
    let counts: Vec<u32> = members
        .iter()
        .map(|cell| u32::try_from(cell.len()).unwrap())
        .collect();
    let mut running = 0u32;
    let starts = counts
        .iter()
        .map(|count| {
            let start = running;
            running += count;
            start
        })
        .collect();
    Reference {
        counts,
        starts,
        members,
        placed: running as usize,
    }
}

/// The key shapes of one case: random, every key in the first cell, every key in the last cell, ascending and
/// descending runs, and a skew that puts half the elements in the first cell.
pub(super) fn key_shapes(n: usize, cells: u32) -> Vec<(&'static str, Vec<u32>)> {
    let mut rng = Rng::new(0xB1_0000 + n as u64 * 31 + u64::from(cells));
    let spread = |index: usize| (index as u64 * u64::from(cells) / n as u64) as u32;
    vec![
        (
            "random",
            (0..n).map(|_| rng.below(u64::from(cells)) as u32).collect(),
        ),
        ("all in the first cell", vec![0; n]),
        ("all in the last cell", vec![cells - 1; n]),
        ("ascending", (0..n).map(spread).collect()),
        (
            "descending",
            (0..n).map(|i| cells - 1 - spread(i)).collect(),
        ),
        (
            "skewed",
            (0..n)
                .map(|i| {
                    if i % 2 == 0 {
                        0
                    } else {
                        rng.below(u64::from(cells)) as u32
                    }
                })
                .collect(),
        ),
    ]
}

/// Payloads that are never the sentinel and tell the elements apart; the `f32` ones include `-0.0` (its bits differ
/// from `0.0`), so a payload that goes through arithmetic instead of a copy shows.
pub(super) fn values_u32(n: usize) -> Vec<u32> {
    (0..n as u32).map(|index| index * 7 + 3).collect()
}

pub(super) fn values_i32(n: usize) -> Vec<i32> {
    (0..n as i32).map(|index| -index * 5 - 1).collect()
}

pub(super) fn values_f32(n: usize) -> Vec<f32> {
    (0..n)
        .map(|index| {
            if index == 0 {
                -0.0
            } else {
                index as f32 * 0.25 - 100.0
            }
        })
        .collect()
}

/// Assert `got` is a binning of `keys` into `cells` cells: the counts and starts equal the reference, each cell's slice
/// of `order` holds exactly the reference's elements (as a set), the slots from the placed ones on hold the sentinel,
/// and, for a payload (`values` as bit patterns), `pay[k] == values[order[k]]` for every placed slot with the
/// sentinel after them.
#[track_caller]
pub(super) fn assert_binned(
    label: &str,
    keys: &[u32],
    cells: u32,
    got: &Binned,
    values: Option<&[u32]>,
) {
    let wanted = reference(keys, cells);
    assert_same(&got.counts, &wanted.counts, &format!("counts, {label}"));
    assert_same(&got.starts, &wanted.starts, &format!("starts, {label}"));
    assert_eq!(got.order.len(), keys.len(), "length of order, {label}");
    for (cell, members) in wanted.members.iter().enumerate() {
        let from = wanted.starts[cell] as usize;
        let mut slice = got.order[from..from + members.len()].to_vec();
        slice.sort_unstable();
        assert_same(&slice, members, &format!("cell {cell}, {label}"));
    }
    assert!(
        got.order[wanted.placed..]
            .iter()
            .all(|slot| *slot == SENTINEL),
        "the slots past the placed elements of order were written, {label}"
    );
    if let Some(values) = values {
        assert_eq!(got.pay.len(), keys.len(), "length of the payload, {label}");
        for slot in 0..wanted.placed {
            assert_eq!(
                got.pay[slot], values[got.order[slot] as usize],
                "pay[{slot}] is not the payload of order[{slot}], {label}"
            );
        }
        assert!(
            got.pay[wanted.placed..]
                .iter()
                .all(|slot| *slot == SENTINEL),
            "the slots past the placed elements of the payload were written, {label}"
        );
    }
}

/// The count step and the clear on the twins, then the exclusive scan (`cpu::exclusive`), as `TwinBins` of the cell-bins
/// example does; `scatter` runs the scatter kernel of the form under test on the buffers made here.
fn twin_with(
    keys: &[u32],
    cells: u32,
    scatter: impl FnOnce(
        &CpuDevice,
        &CpuBuffer<u32>,
        &CpuBuffer<u32>,
        &CpuBuffer<u32>,
        &CpuBuffer<u32>,
    ) -> Result<(), gust::cpu::Error>,
) -> Binned {
    let device = CpuDevice::new();
    let n = u32::try_from(keys.len()).unwrap();
    let keys_buffer = device.buffer(keys);
    let counts = device.buffer(&vec![SENTINEL; cells as usize]);
    let cursor = device.buffer(&vec![SENTINEL; cells as usize]);
    bin_kernels::clear_bins::dispatch(&device, cells, Independent(&counts), Independent(&cursor))
        .unwrap();
    bin_kernels::count_keys::dispatch(&device, n, Independent(&keys_buffer), Independent(&counts))
        .unwrap();
    let starts = device.buffer(&cpu::exclusive(&counts.read()).unwrap());
    let order = device.buffer(&vec![SENTINEL; keys.len()]);
    scatter(&device, &keys_buffer, &starts, &cursor, &order).unwrap();
    Binned {
        counts: counts.read(),
        starts: starts.read(),
        order: order.read(),
        pay: Vec::new(),
    }
}

/// The twin of `BinPlan::append`.
pub(super) fn twin_bin(keys: &[u32], cells: u32) -> Binned {
    twin_with(keys, cells, |device, keys, starts, cursor, order| {
        bin_kernels::scatter_keys::dispatch(
            device,
            u32::try_from(keys.len()).unwrap(),
            Independent(keys),
            Independent(starts),
            Independent(cursor),
            Independent(order),
        )
    })
}

macro_rules! twin_gather {
    ($(#[$meta:meta])* $name:ident, $kernel:ident, $ty:ty, $from_bits:expr, $to_bits:expr) => {
        $(#[$meta])*
        pub(super) fn $name(keys: &[u32], values: &[$ty], cells: u32) -> Binned {
            let mut pay_bits = Vec::new();
            let mut binned = twin_with(keys, cells, |device, keys, starts, cursor, order| {
                let values = device.buffer(values);
                let pay = device.buffer(&vec![($from_bits)(SENTINEL); keys.len()]);
                bin_kernels::$kernel::dispatch(
                    device,
                    u32::try_from(keys.len()).unwrap(),
                    Independent(keys),
                    Independent(&values),
                    Independent(starts),
                    Independent(cursor),
                    Independent(order),
                    Independent(&pay),
                )?;
                pay_bits = pay.read().iter().map(|value| ($to_bits)(*value)).collect();
                Ok(())
            });
            binned.pay = pay_bits;
            binned
        }
    };
}

twin_gather!(
    /// The twin of `BinPlan::append_gather_u32`.
    twin_gather_u32,
    scatter_gather_u32,
    u32,
    |bits: u32| bits,
    |value: u32| value
);
twin_gather!(
    /// The twin of `BinPlan::append_gather_i32`.
    twin_gather_i32,
    scatter_gather_i32,
    i32,
    |bits: u32| bits as i32,
    |value: i32| value as u32
);
twin_gather!(
    /// The twin of `BinPlan::append_gather_f32`.
    twin_gather_f32,
    scatter_gather_f32,
    f32,
    f32::from_bits,
    f32::to_bits
);

/// The keys of the out-of-range case: cells 0 to 2, and four keys that are not below 3 (a small one, a large one and
/// the largest `u32`); the other four elements are binned.
pub(super) const STRAY_KEYS: [u32; 8] = [0, 5, 1, 99, u32::MAX, 2, 1, 3];
pub(super) const STRAY_CELLS: u32 = 3;

#[test]
fn twin_binning_equals_the_host_counting_sort() {
    for n in [1usize, 2, 255, 256, 257, 4_097, 65_537] {
        for cells in [1u32, 7, 1_000] {
            for (shape, keys) in key_shapes(n, cells) {
                let label = format!("{shape}, n = {n}, cells = {cells}");
                assert_binned(&label, &keys, cells, &twin_bin(&keys, cells), None);
            }
        }
    }
}

#[test]
fn twin_each_gather_writes_its_payload_in_cell_order() {
    for n in [1usize, 257, 4_097, 65_537] {
        for cells in [1u32, 7, 1_000] {
            for (shape, keys) in key_shapes(n, cells) {
                let label = format!("{shape}, n = {n}, cells = {cells}");
                let unsigned = values_u32(n);
                assert_binned(
                    &format!("u32, {label}"),
                    &keys,
                    cells,
                    &twin_gather_u32(&keys, &unsigned, cells),
                    Some(&unsigned),
                );
                let signed = values_i32(n);
                let signed_bits: Vec<u32> = signed.iter().map(|value| *value as u32).collect();
                assert_binned(
                    &format!("i32, {label}"),
                    &keys,
                    cells,
                    &twin_gather_i32(&keys, &signed, cells),
                    Some(&signed_bits),
                );
                let floats = values_f32(n);
                let float_bits: Vec<u32> = floats.iter().map(|value| value.to_bits()).collect();
                assert_binned(
                    &format!("f32, {label}"),
                    &keys,
                    cells,
                    &twin_gather_f32(&keys, &floats, cells),
                    Some(&float_bits),
                );
            }
        }
    }
}

#[test]
fn twin_a_key_past_the_cells_is_skipped_and_writes_nothing() {
    let wanted = reference(&STRAY_KEYS, STRAY_CELLS);
    assert_eq!(wanted.placed, 4, "the case has four stray keys");
    assert_binned(
        "stray keys",
        &STRAY_KEYS,
        STRAY_CELLS,
        &twin_bin(&STRAY_KEYS, STRAY_CELLS),
        None,
    );
    let values = values_u32(STRAY_KEYS.len());
    assert_binned(
        "stray keys, u32 payload",
        &STRAY_KEYS,
        STRAY_CELLS,
        &twin_gather_u32(&STRAY_KEYS, &values, STRAY_CELLS),
        Some(&values),
    );
}
