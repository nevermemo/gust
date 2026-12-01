//! Generic kernels by declared instances on the GPU and on the CPU twin (slice m14.g1; Gpu tier).
//!
//! One generic kernel `place` has two instances, `place_a` over `KeyA` rows (two fields) and `place_b` over `KeyB` rows
//! (three fields), with 1000 and 777 rows. Each instance is an ordinary kernel with a handle, a descriptor and an artifact of its own, so each
//! is dispatched through its own handle. The host reference is written from the rules of the fixture, not computed by a
//! function that mirrors the kernel: a live row writes its key and counts it in `bins[key & 255]`, a dead row writes
//! `u32::MAX`, and the bins are the counts of the keys of the live rows. The GPU results are compared with the host and
//! with the twin, exactly (the kernel has no float and no schedule-dependent value: `atomic_add` counts commute).

include!("../../../tests/fixtures/generic_kernel.rs");

mod common;

use gust::{Independent, cpu::CpuDevice};
use gust_wgpu::{BufferBinding, GpuBufferAccess};

/// The rows of pool A and of pool B: different lengths, as pools have.
const ROWS_A: u32 = 1000;
const ROWS_B: u32 = 777;
const DEAD: u32 = u32::MAX;

/// Row `i` of pool A: dead every third row (`hp == 0`), otherwise `ty = i % 7`.
fn row_a(i: u32) -> generic_kernel::KeyA {
    generic_kernel::KeyA {
        hp: if i.is_multiple_of(3) { 0 } else { i + 1 },
        ty: i % 7,
    }
}

/// Row `i` of pool B: dead every fourth row (`state == 0`), otherwise `ty = i % 5` and `grp = i % 9`.
fn row_b(i: u32) -> generic_kernel::KeyB {
    generic_kernel::KeyB {
        state: if i.is_multiple_of(4) { 0 } else { 1 },
        ty: i % 5,
        grp: i % 9,
    }
}

/// The expected keys and bins of a pool, from its liveness and key rules written out again here.
fn expected(
    rows: u32,
    live: impl Fn(u32) -> bool,
    key: impl Fn(u32) -> u32,
) -> (Vec<u32>, Vec<u32>) {
    let mut keys = Vec::new();
    let mut bins = vec![0u32; 256];
    for i in 0..rows {
        if live(i) {
            keys.push(key(i));
            bins[(key(i) & 255) as usize] += 1;
        } else {
            keys.push(DEAD);
        }
    }
    (keys, bins)
}

#[test]
fn each_instance_runs_with_its_own_rows_on_the_gpu_and_the_twin() {
    let device = common::device();
    let info = device.adapter_info();
    eprintln!("adapter: {} backend: {:?}", info.name, info.backend);

    let (keys_a, bins_a) = expected(ROWS_A, |i| !i.is_multiple_of(3), |i| i % 7);
    let (keys_b, bins_b) = expected(
        ROWS_B,
        |i| !i.is_multiple_of(4),
        |i| (i % 5) * 16 + ((i % 9) & 15),
    );
    assert_ne!(
        bins_a, bins_b,
        "the two pools must differ, or the test cannot tell the instances apart"
    );

    // Instance A on the GPU.
    let rows: Vec<_> = (0..ROWS_A).map(row_a).collect();
    let rows_buffer = device.create_typed_buffer("pool a rows", &rows, GpuBufferAccess::ReadOnly);
    let keys = device.create_typed_buffer(
        "pool a keys",
        &vec![7u32; ROWS_A as usize],
        GpuBufferAccess::ReadWrite,
    );
    let bins = device.create_typed_buffer("pool a bins", &[0u32; 256], GpuBufferAccess::ReadWrite);
    device
        .dispatch_buffers(
            &generic_kernel::place_a::DESCRIPTOR,
            ROWS_A,
            &[
                BufferBinding::read_only(&rows_buffer).independent_length(),
                BufferBinding::read_write(&keys).independent_length(),
                BufferBinding::read_write(&bins).independent_length(),
            ],
        )
        .unwrap();
    let gpu_keys_a = device.read_typed_buffer(&keys).unwrap();
    let gpu_bins_a = device.read_typed_buffer(&bins).unwrap();
    assert_eq!(gpu_keys_a, keys_a, "gpu place_a keys");
    assert_eq!(gpu_bins_a, bins_a, "gpu place_a bins");

    // Instance B on the GPU.
    let rows: Vec<_> = (0..ROWS_B).map(row_b).collect();
    let rows_buffer = device.create_typed_buffer("pool b rows", &rows, GpuBufferAccess::ReadOnly);
    let keys = device.create_typed_buffer(
        "pool b keys",
        &vec![7u32; ROWS_B as usize],
        GpuBufferAccess::ReadWrite,
    );
    let bins = device.create_typed_buffer("pool b bins", &[0u32; 256], GpuBufferAccess::ReadWrite);
    device
        .dispatch_buffers(
            &generic_kernel::place_b::DESCRIPTOR,
            ROWS_B,
            &[
                BufferBinding::read_only(&rows_buffer).independent_length(),
                BufferBinding::read_write(&keys).independent_length(),
                BufferBinding::read_write(&bins).independent_length(),
            ],
        )
        .unwrap();
    let gpu_keys_b = device.read_typed_buffer(&keys).unwrap();
    let gpu_bins_b = device.read_typed_buffer(&bins).unwrap();
    assert_eq!(gpu_keys_b, keys_b, "gpu place_b keys");
    assert_eq!(gpu_bins_b, bins_b, "gpu place_b bins");

    // The twins: the same typed calls with the device swapped.
    let cpu = CpuDevice::new();
    let rows_a: Vec<_> = (0..ROWS_A).map(row_a).collect();
    let (twin_rows, twin_keys, twin_bins) = (
        cpu.buffer(&rows_a),
        cpu.buffer(&vec![7u32; ROWS_A as usize]),
        cpu.buffer(&[0u32; 256]),
    );
    generic_kernel::place_a::dispatch(
        &cpu,
        ROWS_A,
        Independent(&twin_rows),
        Independent(&twin_keys),
        Independent(&twin_bins),
    )
    .unwrap();
    assert_eq!(
        twin_keys.read(),
        gpu_keys_a,
        "twin place_a keys against the GPU"
    );
    assert_eq!(
        twin_bins.read(),
        gpu_bins_a,
        "twin place_a bins against the GPU"
    );

    let rows_b: Vec<_> = (0..ROWS_B).map(row_b).collect();
    let (twin_rows, twin_keys, twin_bins) = (
        cpu.buffer(&rows_b),
        cpu.buffer(&vec![7u32; ROWS_B as usize]),
        cpu.buffer(&[0u32; 256]),
    );
    generic_kernel::place_b::dispatch(
        &cpu,
        ROWS_B,
        Independent(&twin_rows),
        Independent(&twin_keys),
        Independent(&twin_bins),
    )
    .unwrap();
    assert_eq!(
        twin_keys.read(),
        gpu_keys_b,
        "twin place_b keys against the GPU"
    );
    assert_eq!(
        twin_bins.read(),
        gpu_bins_b,
        "twin place_b bins against the GPU"
    );
    eprintln!(
        "generic kernel: rows_a={ROWS_A} rows_b={ROWS_B} instances=2 keys_exact=true bins_exact=true twin_equal=true (host reference written by hand)"
    );
}
