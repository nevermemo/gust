//! The old value of `atomic_add` on the GPU and on the CPU twin (slice m11.fetch; Gpu tier).
//!
//! `scatter`: `ITEMS` items are hashed to `CELLS` cells on the host (one cell takes every fifth item, so it is heavily
//! contended). Each item does `slot = atomic_add(&mut counts[cell], 1)` and writes its id to `out[cell * CAP + slot]`.
//! Which item gets which slot is schedule-dependent and unspecified (docs/SEMANTICS.md, `m11.fetch`), so nothing here
//! compares a per-item slot: the counts are checked exactly against the host, and for every cell the ids written in
//! slots `0..count` are compared as a multiset with the host's list for that cell, with every other slot untouched.
//! `scatter_wide` is the same scatter in 64-wide workgroups with a bounds check. `ticket_signed` checks the old values of
//! a contended `i32` cell as a set, and `ticket_wrap` those of a `u32` cell that wraps past 2^32. The twin is checked the same way, and
//! its own order (ascending, one invocation at a time) is asserted separately.

include!("../../../tests/fixtures/fetch.rs");

mod common;

use gust::{Independent, cpu::CpuDevice};
use gust_wgpu::{BufferBinding, GpuBufferAccess};

const ITEMS: u32 = 4099;
const CELLS: u32 = 61;
/// The slots per cell of the kernel (`cell * 1024 + slot`).
const CAP: usize = 1024;
const UNWRITTEN: u32 = u32::MAX;

/// The host's cell of an item: a multiplicative hash, except that every fifth item goes to cell 7.
fn cell_of(item: u32) -> u32 {
    if item.is_multiple_of(5) {
        7
    } else {
        (item.wrapping_mul(2_654_435_761) >> 11) % CELLS
    }
}

/// The host's reference: the keys and, per cell, the ids hashed to it in ascending order.
fn host_cells() -> (Vec<u32>, Vec<Vec<u32>>) {
    let keys: Vec<u32> = (0..ITEMS).map(cell_of).collect();
    let mut cells = vec![Vec::new(); CELLS as usize];
    for (item, &key) in keys.iter().enumerate() {
        cells[key as usize].push(item as u32);
    }
    (keys, cells)
}

/// The scatter outcome against the host: counts exact, per cell the multiset of written ids equal to the host's list,
/// slots `0..count` filled, every other slot untouched. Returns the number of cells checked.
fn check_scatter(who: &str, counts: &[u32], out: &[u32], cells: &[Vec<u32>]) -> usize {
    assert_eq!(counts.len(), CELLS as usize, "{who}: counts length");
    assert_eq!(out.len(), CELLS as usize * CAP, "{who}: out length");
    let mut checked = 0;
    for (cell, expected) in cells.iter().enumerate() {
        assert_eq!(
            counts[cell] as usize,
            expected.len(),
            "{who}: count of cell {cell}"
        );
        let row = &out[cell * CAP..(cell + 1) * CAP];
        let (written, rest) = row.split_at(expected.len());
        assert!(
            written.iter().all(|&id| id != UNWRITTEN),
            "{who}: a slot below the count of cell {cell} was never filled"
        );
        assert!(
            rest.iter().all(|&id| id == UNWRITTEN),
            "{who}: a slot at or above the count of cell {cell} was written"
        );
        let mut sorted = written.to_vec();
        sorted.sort_unstable();
        // `expected` is ascending and has no duplicates, so equality also rules out duplicate ids.
        assert_eq!(
            &sorted, expected,
            "{who}: the ids of cell {cell} are not the host's set"
        );
        checked += 1;
    }
    assert_eq!(
        counts.iter().map(|&c| c as usize).sum::<usize>(),
        ITEMS as usize,
        "{who}: the counts must sum to the item count"
    );
    checked
}

/// A scatter test of the fixture kernel `$kernel` (the same checks on the GPU and on the twin).
macro_rules! scatter_test {
    ($name:ident, $kernel:ident) => {
#[test]
fn $name() {
    let (keys, cells) = host_cells();
    let heaviest = cells.iter().map(Vec::len).max().unwrap();
    assert!(heaviest <= CAP, "the host's heaviest cell must fit CAP");
    assert!(
        heaviest > 500,
        "the test needs a contended cell, got {heaviest}"
    );

    let device = common::device();
    let info = device.adapter_info();
    eprintln!("adapter: {} backend: {:?}", info.name, info.backend);

    let key_buffer = device.create_typed_buffer("fetch keys", &keys, GpuBufferAccess::ReadOnly);
    let counts = device.create_typed_buffer(
        "fetch counts",
        &[0u32; CELLS as usize],
        GpuBufferAccess::ReadWrite,
    );
    let out = device.create_typed_buffer(
        "fetch out",
        &vec![UNWRITTEN; CELLS as usize * CAP],
        GpuBufferAccess::ReadWrite,
    );
    device
        .dispatch_buffers(
            &fetch::$kernel::DESCRIPTOR,
            ITEMS,
            &[
                BufferBinding::read_only(&key_buffer).independent_length(),
                BufferBinding::read_write(&counts).independent_length(),
                BufferBinding::read_write(&out).independent_length(),
            ],
        )
        .unwrap();
    let gpu_counts = device.read_typed_buffer(&counts).unwrap();
    let gpu_out = device.read_typed_buffer(&out).unwrap();
    let checked = check_scatter("gpu", &gpu_counts, &gpu_out, &cells);
    eprintln!(
        "fetch scatter: items={ITEMS} cells={CELLS} heaviest_cell={heaviest} cells_checked={checked} \
         counts_exact=true multiset_equal=true slots_filled=true"
    );

    // The twin: the same typed call with the device swapped, checked the same way (never against the GPU's slots).
    let cpu = CpuDevice::new();
    let twin_keys = cpu.buffer(&keys);
    let twin_counts = cpu.buffer(&[0u32; CELLS as usize]);
    let twin_out = cpu.buffer(&vec![UNWRITTEN; CELLS as usize * CAP]);
    fetch::$kernel::dispatch(
        &cpu,
        ITEMS,
        Independent(&twin_keys),
        Independent(&twin_counts),
        Independent(&twin_out),
    )
    .unwrap();
    let twin_counts = twin_counts.read();
    let twin_out = twin_out.read();
    check_scatter("twin", &twin_counts, &twin_out, &cells);
    assert_eq!(twin_counts, gpu_counts, "twin counts against the GPU");
    // The twin's own order: one invocation at a time in ascending order, so a cell's slots hold its ids ascending.
    for (cell, expected) in cells.iter().enumerate() {
        assert_eq!(
            &twin_out[cell * CAP..cell * CAP + expected.len()],
            expected.as_slice(),
            "twin order of cell {cell}"
        );
    }
}
    };
}

scatter_test!(atomic_add_old_values_scatter_items_to_their_cells, scatter);
scatter_test!(
    atomic_add_old_values_scatter_in_64_wide_workgroups,
    scatter_wide
);

#[test]
fn signed_atomic_add_old_values_are_a_set_of_prefix_sums() {
    const N: u32 = 257;
    const START: i32 = -300;
    let expected: Vec<i32> = (0..N as i32).map(|k| START + 3 * k).collect();

    let device = common::device();
    let info = device.adapter_info();
    eprintln!("adapter: {} backend: {:?}", info.name, info.backend);
    let cell = device.create_typed_buffer("fetch cell", &[START], GpuBufferAccess::ReadWrite);
    let out = device.create_typed_buffer(
        "fetch signed out",
        &vec![i32::MIN; N as usize],
        GpuBufferAccess::ReadWrite,
    );
    device
        .dispatch_buffers(
            &fetch::ticket_signed::DESCRIPTOR,
            N,
            &[
                BufferBinding::read_write(&cell).independent_length(),
                BufferBinding::read_write(&out).independent_length(),
            ],
        )
        .unwrap();
    assert_eq!(
        device.read_typed_buffer(&cell).unwrap(),
        vec![START + 3 * N as i32],
        "gpu: the cell total is exact"
    );
    let mut gpu = device.read_typed_buffer(&out).unwrap();
    gpu.sort_unstable();
    assert_eq!(
        gpu, expected,
        "gpu: the old values are the prefix sums, as a set"
    );

    let cpu = CpuDevice::new();
    let twin_cell = cpu.buffer(&[START]);
    let twin_out = cpu.buffer(&vec![i32::MIN; N as usize]);
    fetch::ticket_signed::dispatch(&cpu, N, Independent(&twin_cell), Independent(&twin_out))
        .unwrap();
    assert_eq!(twin_cell.read(), vec![START + 3 * N as i32], "twin total");
    let twin = twin_out.read();
    // The twin's own order is ascending, so invocation `k` gets `START + 3 * k`.
    assert_eq!(twin, expected, "twin: its own (ascending) order");
    let mut sorted = twin;
    sorted.sort_unstable();
    assert_eq!(sorted, expected, "twin: the same set as the GPU");
}

#[test]
fn unsigned_atomic_add_old_values_wrap_modulo_2_pow_32() {
    const N: u32 = 257;
    const START: u32 = u32::MAX - 100;
    // The prefix sums modulo 2^32: 101 values below the wrap, then 0, 1, ..
    let expected: Vec<u32> = (0..N).map(|k| START.wrapping_add(k)).collect();
    let mut expected_sorted = expected.clone();
    expected_sorted.sort_unstable();
    assert!(
        expected.contains(&0) && expected.contains(&u32::MAX),
        "the case must cross zero"
    );

    let device = common::device();
    let info = device.adapter_info();
    eprintln!("adapter: {} backend: {:?}", info.name, info.backend);
    let cell = device.create_typed_buffer("fetch wrap cell", &[START], GpuBufferAccess::ReadWrite);
    let out = device.create_typed_buffer(
        "fetch wrap out",
        &vec![0u32; N as usize],
        GpuBufferAccess::ReadWrite,
    );
    device
        .dispatch_buffers(
            &fetch::ticket_wrap::DESCRIPTOR,
            N,
            &[
                BufferBinding::read_write(&cell).independent_length(),
                BufferBinding::read_write(&out).independent_length(),
            ],
        )
        .unwrap();
    assert_eq!(
        device.read_typed_buffer(&cell).unwrap(),
        vec![START.wrapping_add(N)],
        "gpu: the cell total wraps exactly"
    );
    let mut gpu = device.read_typed_buffer(&out).unwrap();
    gpu.sort_unstable();
    assert_eq!(gpu, expected_sorted, "gpu: the old values, as a set");

    let cpu = CpuDevice::new();
    let twin_cell = cpu.buffer(&[START]);
    let twin_out = cpu.buffer(&vec![0u32; N as usize]);
    fetch::ticket_wrap::dispatch(&cpu, N, Independent(&twin_cell), Independent(&twin_out)).unwrap();
    assert_eq!(twin_cell.read(), vec![START.wrapping_add(N)], "twin total");
    let mut twin = twin_out.read();
    twin.sort_unstable();
    assert_eq!(twin, expected_sorted, "twin: the same set as the GPU");
}

// ---- m14.xchg: the old value of `atomic_exchange` ----------------------------------------------------------------
//
// For a cell that receives only exchanges, the old values returned together with the cell's final value are a
// permutation of the cell's initial value together with the values stored (docs/SEMANTICS.md, section 6). Which
// invocation gets which value is unspecified on the GPU, so no test compares a per-invocation GPU value or the twin's
// order with the GPU's.

/// Sorted copy.
fn sorted<T: Ord + Clone>(values: &[T]) -> Vec<T> {
    let mut copy = values.to_vec();
    copy.sort_unstable();
    copy
}

#[test]
fn atomic_exchange_old_values_and_final_value_permute_the_stores_in_64_wide_workgroups() {
    // 1000 is not a multiple of 64: the last workgroup is partial and the kernel bounds-checks.
    const N: u32 = 1000;
    const START: u32 = 7777;
    // Initial value plus the stores `1..=N`.
    let expected = sorted(&std::iter::once(START).chain(1..=N).collect::<Vec<_>>());

    let device = common::device();
    let info = device.adapter_info();
    eprintln!("adapter: {} backend: {:?}", info.name, info.backend);
    let cell = device.create_typed_buffer("xchg cell", &[START], GpuBufferAccess::ReadWrite);
    let out = device.create_typed_buffer(
        "xchg out",
        &vec![u32::MAX; N as usize],
        GpuBufferAccess::ReadWrite,
    );
    device
        .dispatch_buffers(
            &fetch::xchg_cell::DESCRIPTOR,
            N,
            &[
                BufferBinding::read_write(&cell).independent_length(),
                BufferBinding::read_write(&out).independent_length(),
            ],
        )
        .unwrap();
    let final_cell = device.read_typed_buffer(&cell).unwrap();
    assert_eq!(final_cell.len(), 1);
    let gpu = device.read_typed_buffer(&out).unwrap();
    let mut seen = gpu.clone();
    seen.push(final_cell[0]);
    assert_eq!(
        sorted(&seen),
        expected,
        "gpu: old values plus the final value are a permutation of the initial value and the stores"
    );
    eprintln!("xchg cell: n={N} permutation=true final={}", final_cell[0]);
}

#[test]
fn signed_atomic_exchange_old_values_and_final_value_permute_the_stores() {
    const N: u32 = 301;
    const START: i32 = i32::MIN + 5;
    // Distinct stores of both signs.
    let vals: Vec<i32> = (0..N as i32).map(|k| (k - 150) * 37).collect();
    let expected = sorted(
        &std::iter::once(START)
            .chain(vals.iter().copied())
            .collect::<Vec<_>>(),
    );

    let device = common::device();
    let info = device.adapter_info();
    eprintln!("adapter: {} backend: {:?}", info.name, info.backend);
    let value_buffer = device.create_typed_buffer("xchg vals", &vals, GpuBufferAccess::ReadOnly);
    let cell = device.create_typed_buffer("xchg signed cell", &[START], GpuBufferAccess::ReadWrite);
    let out = device.create_typed_buffer(
        "xchg signed out",
        &vec![i32::MAX; N as usize],
        GpuBufferAccess::ReadWrite,
    );
    device
        .dispatch_buffers(
            &fetch::xchg_signed::DESCRIPTOR,
            N,
            &[
                BufferBinding::read_only(&value_buffer).independent_length(),
                BufferBinding::read_write(&cell).independent_length(),
                BufferBinding::read_write(&out).independent_length(),
            ],
        )
        .unwrap();
    let mut seen = device.read_typed_buffer(&out).unwrap();
    seen.extend(device.read_typed_buffer(&cell).unwrap());
    assert_eq!(
        sorted(&seen),
        expected,
        "gpu: the signed old values plus the final value are a permutation of the initial value and the stores"
    );
}

/// Walks the list of every key from `head` through `next` on the host. Every item must be reached from the head of
/// its own key exactly once, each list must end at 0, and the lists together must cover all items. Returns the
/// number of items reached.
fn check_lists(who: &str, keys: &[u32], head: &[u32], next: &[u32], cells: &[Vec<u32>]) -> usize {
    assert_eq!(head.len(), CELLS as usize, "{who}: head length");
    assert_eq!(next.len(), keys.len(), "{who}: next length");
    let mut reached_total = 0;
    let mut seen = vec![0u32; keys.len()];
    for (key, expected) in cells.iter().enumerate() {
        let mut reached = Vec::new();
        let mut link = head[key];
        while link != 0 {
            assert!(
                reached.len() <= expected.len(),
                "{who}: the list of key {key} is longer than its writers (a cycle or a foreign link)"
            );
            let item = (link - 1) as usize;
            assert!(item < keys.len(), "{who}: link {link} is not an item");
            assert_eq!(
                keys[item] as usize, key,
                "{who}: item {item} is in the list of key {key}"
            );
            seen[item] += 1;
            reached.push(item as u32);
            link = next[item];
        }
        reached_total += reached.len();
        assert_eq!(
            sorted(&reached),
            *expected,
            "{who}: the items reached from the head of key {key} are not its writers"
        );
    }
    assert!(
        seen.iter().all(|&count| count == 1),
        "{who}: an item is reached other than once"
    );
    reached_total
}

#[test]
fn atomic_exchange_list_push_reaches_every_writer_of_each_key_once() {
    let (keys, cells) = host_cells();
    let heaviest = cells.iter().map(Vec::len).max().unwrap();
    assert!(
        heaviest > 500,
        "the test needs a contended key, got {heaviest}"
    );

    let device = common::device();
    let info = device.adapter_info();
    eprintln!("adapter: {} backend: {:?}", info.name, info.backend);
    let key_buffer = device.create_typed_buffer("xchg keys", &keys, GpuBufferAccess::ReadOnly);
    let head = device.create_typed_buffer(
        "xchg head",
        &[0u32; CELLS as usize],
        GpuBufferAccess::ReadWrite,
    );
    let next = device.create_typed_buffer(
        "xchg next",
        &vec![UNWRITTEN; ITEMS as usize],
        GpuBufferAccess::ReadWrite,
    );
    device
        .dispatch_buffers(
            &fetch::list_push::DESCRIPTOR,
            ITEMS,
            &[
                BufferBinding::read_only(&key_buffer).independent_length(),
                BufferBinding::read_write(&head).independent_length(),
                BufferBinding::read_write(&next).independent_length(),
            ],
        )
        .unwrap();
    // The walk is a later step (the host), never the same dispatch (docs/SEMANTICS.md, section 6).
    let gpu_head = device.read_typed_buffer(&head).unwrap();
    let gpu_next = device.read_typed_buffer(&next).unwrap();
    let reached = check_lists("gpu", &keys, &gpu_head, &gpu_next, &cells);
    assert_eq!(reached, ITEMS as usize);
    eprintln!(
        "xchg list: items={ITEMS} keys={CELLS} heaviest={heaviest} every_writer_once=true ends_at_0=true"
    );
}

#[test]
fn atomic_exchange_twin_gives_each_invocation_the_previous_ones_value() {
    // The twin runs invocations one at a time in ascending order, so invocation `k` gets the value stored by `k - 1`
    // (the first gets the initial value) and the last store stays. Asserted on its own, never against the GPU.
    const N: u32 = 1000;
    const START: u32 = 7777;
    let cpu = CpuDevice::new();
    let cell = cpu.buffer(&[START]);
    let out = cpu.buffer(&vec![u32::MAX; N as usize]);
    fetch::xchg_cell::dispatch(&cpu, N, Independent(&cell), Independent(&out)).unwrap();
    let expected: Vec<u32> = std::iter::once(START).chain(1..N).collect();
    assert_eq!(
        out.read(),
        expected,
        "twin: the previous invocation's value"
    );
    assert_eq!(cell.read(), vec![N], "twin: the last store stays");

    let (keys, cells) = host_cells();
    let head = cpu.buffer(&[0u32; CELLS as usize]);
    let next = cpu.buffer(&vec![UNWRITTEN; ITEMS as usize]);
    let key_buffer = cpu.buffer(&keys);
    fetch::list_push::dispatch(
        &cpu,
        ITEMS,
        Independent(&key_buffer),
        Independent(&head),
        Independent(&next),
    )
    .unwrap();
    let (head, next) = (head.read(), next.read());
    check_lists("twin", &keys, &head, &next, &cells);
    // The twin's own order: each list is exactly descending by item, so the head is the highest writer.
    for (key, writers) in cells.iter().enumerate() {
        assert_eq!(
            head[key],
            writers.last().map_or(0, |&item| item + 1),
            "twin head of key {key}"
        );
    }
    for (item, &link) in next.iter().enumerate() {
        let before = cells[keys[item] as usize]
            .iter()
            .rev()
            .find(|&&other| (other as usize) < item);
        assert_eq!(
            link,
            before.map_or(0, |&other| other + 1),
            "twin next of item {item}"
        );
    }
}

#[test]
fn atomic_exchange_old_value_is_bound_in_the_emitted_wgsl() {
    let wgsl = gust::slang::compile_wgsl(&fetch::list_push::DESCRIPTOR).unwrap();
    eprintln!("XCHG-WGSL:\n{wgsl}");
    assert!(
        wgsl.lines().any(|line| {
            let line = line.trim_start();
            (line.starts_with("let ") || line.starts_with("var "))
                && line.contains("= atomicExchange(")
        }),
        "the old value is the result of `atomicExchange`: {wgsl}"
    );
}
