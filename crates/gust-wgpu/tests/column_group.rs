//! Column groups on the GPU and on the CPU twin (slice m14.c1; Gpu tier).
//!
//! The fixture kernels take a read-only group `keys: Columns<K>`, which the macro lowers to one buffer per field of `K`;
//! each is followed by its hand-flattened twin. The descriptor test needs no adapter: it says what the host binds (one
//! read-only storage parameter per field, `{param}_{field}`, in field order). The GPU test runs both forms of every
//! pair over integer columns made from fixed seeds and compares their output exactly with a host reference written
//! from the rules of the kernel, with the CPU twin's, and with each other. The Radeon 890M half is owed.

include!("../../../tests/fixtures/column_group.rs");

mod common;

use gust::{Access, ParameterKind, Run, cpu::CpuDevice};
use gust_wgpu::GpuBufferAccess;

/// What a row that is not live reports, as the kernels write it.
const DEAD: u32 = 999_999;

/// A xorshift32 stream: the seeds are fixed, so the columns are the same on every run.
struct Stream(u32);

impl Stream {
    fn next(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }

    /// A column in which a third of the rows are zero and the others are in `1..=40`.
    fn sparse(&mut self, count: usize) -> Vec<u32> {
        (0..count)
            .map(|_| {
                let r = self.next();
                if r.is_multiple_of(3) {
                    0
                } else {
                    (r >> 8) % 40 + 1
                }
            })
            .collect()
    }

    fn below(&mut self, count: usize, bound: u32) -> Vec<u32> {
        (0..count).map(|_| (self.next() >> 8) % bound).collect()
    }
}

#[test]
fn a_group_is_one_read_only_storage_parameter_per_field_in_order() {
    let parameters = |descriptor: &'static gust::KernelDescriptor| -> Vec<(&'static str, ParameterKind, Access)> {
        descriptor
            .parameters
            .iter()
            .map(|p| (p.name, p.kind, p.access))
            .collect()
    };
    let storage = |name| (name, ParameterKind::Storage, Access::ReadOnly);
    let id = ("id", ParameterKind::Invocation, Access::NotApplicable);
    let out = ("out", ParameterKind::Storage, Access::ReadWrite);
    // Two columns (pool A) against three (pool B): each kernel has its own count, by construction.
    assert_eq!(
        parameters(&column_group::place_a::DESCRIPTOR),
        [id, storage("keys_hp"), storage("keys_ty"), out]
    );
    assert_eq!(
        parameters(&column_group::place_b::DESCRIPTOR),
        [
            id,
            storage("keys_state"),
            storage("keys_ty"),
            storage("keys_grp"),
            out
        ]
    );
    // The narrow view binds one column, named after its parameter.
    assert_eq!(
        parameters(&column_group::count_live::DESCRIPTOR),
        [id, storage("pool_hp"), out]
    );
    // The lowered kernel and its hand-flattened twin have the same descriptor parameters, binding for binding.
    for (columns, flat) in [
        (
            &column_group::place_a::DESCRIPTOR,
            &column_group::place_a_flat::DESCRIPTOR,
        ),
        (
            &column_group::place_b::DESCRIPTOR,
            &column_group::place_b_flat::DESCRIPTOR,
        ),
        (
            &column_group::peek::DESCRIPTOR,
            &column_group::peek_flat::DESCRIPTOR,
        ),
        (
            &column_group::count_live::DESCRIPTOR,
            &column_group::count_live_flat::DESCRIPTOR,
        ),
    ] {
        let bindings = |d: &gust::KernelDescriptor| -> Vec<_> {
            d.parameters
                .iter()
                .map(|p| (p.name, p.binding.map(|b| (b.group, b.binding))))
                .collect()
        };
        assert_eq!(bindings(columns), bindings(flat), "{}", columns.name);
    }
    // Each kernel has its own name and entry point.
    assert_eq!(
        column_group::place_a::DESCRIPTOR.entry_point,
        "gpu_column_group_place_a"
    );
    assert_eq!(
        column_group::place_b::DESCRIPTOR.entry_point,
        "gpu_column_group_place_b"
    );
    // The columns of a pool of two are not the columns of a pool of three: the Slang of one binds two buffers.
    let slang = column_group::place_a::DESCRIPTOR.slang_source;
    assert!(slang.contains("StructuredBuffer<uint> keys_hp;"), "{slang}");
    assert!(slang.contains("StructuredBuffer<uint> keys_ty;"), "{slang}");
    assert!(!slang.contains("keys_state"), "{slang}");
}

/// One kernel of the fixture on the GPU and on the twin over the given columns, with `$expected` as the host's answer.
macro_rules! run_kernel {
    ($device:expr, $cpu:expr, $count:expr, $expected:expr, $kernel:ident,
     gpu [$($g:expr),*], cpu [$($c:expr),*]) => {{
        let out = $device.create_typed_buffer(
            concat!(stringify!($kernel), " out"),
            &vec![u32::MAX; $count],
            GpuBufferAccess::ReadWrite,
        );
        let call = column_group::$kernel::call($count as u32, $($g,)* &out);
        $device.dispatch_call(&call).unwrap();
        let gpu = $device.read_typed_buffer(&out).unwrap();
        let twin_out = $cpu.buffer(&vec![u32::MAX; $count]);
        column_group::$kernel::dispatch(&$cpu, $count as u32, $($c,)* &twin_out).unwrap();
        let twin = twin_out.read();
        assert_eq!(gpu, $expected, "{} on the GPU, count {}", stringify!($kernel), $count);
        assert_eq!(twin, $expected, "{} on the twin, count {}", stringify!($kernel), $count);
        gpu
    }};
}

#[test]
fn column_groups_run_bit_identical_to_the_twin_and_to_the_hand_flattened_kernels() {
    let device = common::device();
    let info = device.adapter_info();
    eprintln!("adapter: {} backend: {:?}", info.name, info.backend);
    let mut compared = 0usize;
    for (seed, count) in [
        (0x2545_F491_u32, 1usize),
        (0x1234_ABCD, 63),
        (0x0BAD_CAFE, 64),
        (0x7F4A_7C15, 65),
        (0x9E37_79B9, 4099),
    ] {
        let mut stream = Stream(seed);
        let hp = stream.sparse(count);
        let ty = stream.below(count, 7);
        let state = stream.sparse(count);
        let grp = stream.below(count, 64);

        // The host's answers, from the rule of each kernel.
        let place_a: Vec<u32> = (0..count)
            .map(|i| {
                if hp[i] != 0 {
                    ty[i] * 16 + (hp[i] & 15)
                } else {
                    DEAD
                }
            })
            .collect();
        let place_b: Vec<u32> = (0..count)
            .map(|i| {
                if state[i] != 0 {
                    ty[i] * 16 + (grp[i] & 15)
                } else {
                    DEAD
                }
            })
            .collect();
        let peek: Vec<u32> = (0..count).map(|i| hp[i] * 1000 + ty[0]).collect();
        let live: Vec<u32> = hp.iter().map(|&h| u32::from(h != 0)).collect();

        let make = |label: &str, values: &[u32]| {
            device.create_typed_buffer(label, values, GpuBufferAccess::ReadOnly)
        };
        let (g_hp, g_ty, g_state, g_grp) = (
            make("hp", &hp),
            make("ty", &ty),
            make("state", &state),
            make("grp", &grp),
        );
        let cpu = CpuDevice::new();
        let (c_hp, c_ty, c_state, c_grp) = (
            cpu.buffer(&hp),
            cpu.buffer(&ty),
            cpu.buffer(&state),
            cpu.buffer(&grp),
        );

        let a = run_kernel!(device, cpu, count, place_a, place_a, gpu [&g_hp, &g_ty], cpu [&c_hp, &c_ty]);
        let a_flat = run_kernel!(device, cpu, count, place_a, place_a_flat, gpu [&g_hp, &g_ty], cpu [&c_hp, &c_ty]);
        assert_eq!(a, a_flat, "place_a against its flat twin, count {count}");

        let b = run_kernel!(device, cpu, count, place_b, place_b,
            gpu [&g_state, &g_ty, &g_grp], cpu [&c_state, &c_ty, &c_grp]);
        let b_flat = run_kernel!(device, cpu, count, place_b, place_b_flat,
            gpu [&g_state, &g_ty, &g_grp], cpu [&c_state, &c_ty, &c_grp]);
        assert_eq!(b, b_flat, "place_b against its flat twin, count {count}");

        let p = run_kernel!(device, cpu, count, peek, peek, gpu [&g_hp, &g_ty], cpu [&c_hp, &c_ty]);
        let p_flat = run_kernel!(device, cpu, count, peek, peek_flat, gpu [&g_hp, &g_ty], cpu [&c_hp, &c_ty]);
        assert_eq!(p, p_flat, "peek against its flat twin, count {count}");

        let l = run_kernel!(device, cpu, count, live, count_live, gpu[&g_hp], cpu[&c_hp]);
        let l_flat = run_kernel!(
            device,
            cpu,
            count,
            live,
            count_live_flat,
            gpu[&g_hp],
            cpu[&c_hp]
        );
        assert_eq!(l, l_flat, "count_live against its flat twin, count {count}");

        compared += count * 8;
    }
    eprintln!(
        "column_group: seeds=5 counts=1,63,64,65,4099 kernels=8 elements_compared={compared} \
         gpu_equals_twin=true columns_equals_flat=true host_reference_equal=true"
    );
}
