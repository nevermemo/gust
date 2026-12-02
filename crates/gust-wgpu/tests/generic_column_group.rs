//! The generic form of a read-only column group on the GPU and on the CPU twin (slice m14.c1g; Gpu tier).
//!
//! One generic kernel `place` takes `keys: Columns<K>` with two declared instances: `place_a` over `KeyA` (two `u32`
//! columns) and `place_b` over `KeyB` (a `u32`, an `i32` and an `f32` column). Each instance is the kernel written by
//! hand: it is run through its own typed call and compared, bit for bit, with its hand-flattened twin (`place_a_flat`,
//! `place_b_flat`), with the CPU twin and with a host reference written from the rule of the kernel, over fixed seeds
//! and counts that include 1, 64 and sizes that are not a multiple of 64. The descriptor test needs no adapter. The
//! Radeon 890M half is owed.

mod common;

use gust::{Access, ParameterKind, Run, cpu::CpuDevice};
use gust_wgpu::GpuBufferAccess;

#[gust::gpu_module]
mod generic_column_group {
    pub trait Key {
        fn live(&self) -> bool;
        fn key(&self) -> u32;
    }

    /// Two `u32` columns.
    pub struct KeyA {
        pub hp: u32,
        pub ty: u32,
    }

    /// Three columns of three types.
    pub struct KeyB {
        pub state: u32,
        pub ty: i32,
        pub weight: f32,
    }

    impl Key for KeyA {
        fn live(&self) -> bool {
            self.hp != 0u32
        }

        fn key(&self) -> u32 {
            self.ty * 16u32 + (self.hp & 15u32)
        }
    }

    impl Key for KeyB {
        fn live(&self) -> bool {
            self.state != 0u32
        }

        fn key(&self) -> u32 {
            let mut k: u32 = (self.ty as u32).wrapping_mul(16u32);
            if self.weight > 2.5f32 {
                k += 8u32;
            }
            k
        }
    }

    /// The sort key of every live row, `999999` for the others, over any view with the two methods.
    #[kernel(workgroup_size(64, 1, 1), instances(place_a(K = KeyA), place_b(K = KeyB)))]
    pub fn place<K: Key + Copy>(
        id: SV_DispatchThreadID,
        keys: Columns<K>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        if i < keys.len() {
            let k: K = keys[i];
            if k.live() {
                out[i] = k.key();
            } else {
                out[i] = 999999u32;
            }
        }
    }

    /// Reads one of the two columns: the other is bound and never read, and must not warn under `-D warnings`.
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn read_hp(
        id: SV_DispatchThreadID,
        keys: Columns<KeyA>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        if i < keys.len() {
            out[i] = keys[i].hp;
        }
    }

    /// `place_a` as the macro lowers it.
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn place_a_flat(
        id: SV_DispatchThreadID,
        keys_hp: StructuredBuffer<uint>,
        keys_ty: StructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        if i < keys_hp.len() {
            let k: KeyA = KeyA {
                hp: keys_hp[i],
                ty: keys_ty[i],
            };
            if k.live() {
                out[i] = k.key();
            } else {
                out[i] = 999999u32;
            }
        }
    }

    /// `place_b` as the macro lowers it.
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn place_b_flat(
        id: SV_DispatchThreadID,
        keys_state: StructuredBuffer<uint>,
        keys_ty: StructuredBuffer<int>,
        keys_weight: StructuredBuffer<float>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        if i < keys_state.len() {
            let k: KeyB = KeyB {
                state: keys_state[i],
                ty: keys_ty[i],
                weight: keys_weight[i],
            };
            if k.live() {
                out[i] = k.key();
            } else {
                out[i] = 999999u32;
            }
        }
    }
}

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
fn each_instance_binds_one_read_only_storage_parameter_per_field_in_order() {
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
    assert_eq!(
        parameters(&generic_column_group::place_a::DESCRIPTOR),
        [id, storage("keys_hp"), storage("keys_ty"), out]
    );
    assert_eq!(
        parameters(&generic_column_group::place_b::DESCRIPTOR),
        [
            id,
            storage("keys_state"),
            storage("keys_ty"),
            storage("keys_weight"),
            out
        ]
    );
    assert_eq!(
        parameters(&generic_column_group::read_hp::DESCRIPTOR),
        [id, storage("keys_hp"), storage("keys_ty"), out]
    );
    for (generic, flat) in [
        (
            &generic_column_group::place_a::DESCRIPTOR,
            &generic_column_group::place_a_flat::DESCRIPTOR,
        ),
        (
            &generic_column_group::place_b::DESCRIPTOR,
            &generic_column_group::place_b_flat::DESCRIPTOR,
        ),
    ] {
        let bindings = |d: &gust::KernelDescriptor| -> Vec<_> {
            d.parameters
                .iter()
                .map(|p| (p.name, p.binding.map(|b| (b.group, b.binding))))
                .collect()
        };
        assert_eq!(bindings(generic), bindings(flat), "{}", generic.name);
    }
    assert_eq!(
        generic_column_group::place_a::DESCRIPTOR.entry_point,
        "gpu_generic_column_group_place_a"
    );
    assert_eq!(
        generic_column_group::place_b::DESCRIPTOR.entry_point,
        "gpu_generic_column_group_place_b"
    );
}

/// One kernel of the module on the GPU and on the twin over the given columns, with `$expected` as the host's answer.
macro_rules! run_kernel {
    ($device:expr, $cpu:expr, $count:expr, $expected:expr, $kernel:ident,
     gpu [$($g:expr),*], cpu [$($c:expr),*]) => {{
        let out = $device.create_typed_buffer(
            concat!(stringify!($kernel), " out"),
            &vec![u32::MAX; $count],
            GpuBufferAccess::ReadWrite,
        );
        let call = generic_column_group::$kernel::call($count as u32, $($g,)* &out);
        $device.dispatch_call(&call).unwrap();
        let gpu = $device.read_typed_buffer(&out).unwrap();
        let twin_out = $cpu.buffer(&vec![u32::MAX; $count]);
        generic_column_group::$kernel::dispatch(&$cpu, $count as u32, $($c,)* &twin_out).unwrap();
        let twin = twin_out.read();
        assert_eq!(gpu, $expected, "{} on the GPU, count {}", stringify!($kernel), $count);
        assert_eq!(twin, $expected, "{} on the twin, count {}", stringify!($kernel), $count);
        gpu
    }};
}

#[test]
fn generic_column_groups_run_bit_identical_to_the_twin_and_to_the_hand_flattened_kernels() {
    let device = common::device();
    let info = device.adapter_info();
    eprintln!("adapter: {} backend: {:?}", info.name, info.backend);
    let mut compared = 0usize;
    let mut runs = 0usize;
    for seed in [0x2545_F491_u32, 0x9E37_79B9, 0x7F4A_7C15] {
        for count in [1usize, 63, 64, 100, 4099] {
            let mut stream = Stream(seed ^ (count as u32).wrapping_mul(0x85EB_CA6B));
            let hp = stream.sparse(count);
            let ty = stream.below(count, 7);
            let state = stream.sparse(count);
            // Values from -3 to 3: negative values exercise the signed column end to end (the key wraps modulo 2^32).
            // They do not detect an int/uint binding mix-up: the column is read bit for bit into the struct's `int`
            // field, and the declared binding type is pinned by the Slang identity test.
            let ty_signed: Vec<i32> = stream
                .below(count, 7)
                .iter()
                .map(|&v| v as i32 - 3)
                .collect();
            // Halves from 0.0 to 5.0: exact in f32, on either side of the 2.5 threshold.
            let weight: Vec<f32> = stream
                .below(count, 11)
                .iter()
                .map(|&v| v as f32 * 0.5)
                .collect();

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
                        (ty_signed[i] as u32).wrapping_mul(16) + if weight[i] > 2.5 { 8 } else { 0 }
                    } else {
                        DEAD
                    }
                })
                .collect();

            let (g_hp, g_ty) = (
                device.create_typed_buffer("hp", &hp, GpuBufferAccess::ReadOnly),
                device.create_typed_buffer("ty", &ty, GpuBufferAccess::ReadOnly),
            );
            let (g_state, g_tys, g_weight) = (
                device.create_typed_buffer("state", &state, GpuBufferAccess::ReadOnly),
                device.create_typed_buffer("ty signed", &ty_signed, GpuBufferAccess::ReadOnly),
                device.create_typed_buffer("weight", &weight, GpuBufferAccess::ReadOnly),
            );
            let cpu = CpuDevice::new();
            let (c_hp, c_ty) = (cpu.buffer(&hp), cpu.buffer(&ty));
            let (c_state, c_tys, c_weight) = (
                cpu.buffer(&state),
                cpu.buffer(&ty_signed),
                cpu.buffer(&weight),
            );

            let a = run_kernel!(device, cpu, count, place_a, place_a, gpu [&g_hp, &g_ty], cpu [&c_hp, &c_ty]);
            let a_flat = run_kernel!(device, cpu, count, place_a, place_a_flat, gpu [&g_hp, &g_ty], cpu [&c_hp, &c_ty]);
            assert_eq!(a, a_flat, "place_a against its flat twin, count {count}");

            let b = run_kernel!(device, cpu, count, place_b, place_b,
                gpu [&g_state, &g_tys, &g_weight], cpu [&c_state, &c_tys, &c_weight]);
            let b_flat = run_kernel!(device, cpu, count, place_b, place_b_flat,
                gpu [&g_state, &g_tys, &g_weight], cpu [&c_state, &c_tys, &c_weight]);
            assert_eq!(b, b_flat, "place_b against its flat twin, count {count}");

            if count >= 63 {
                assert_ne!(a, b, "the two instances must differ, count {count}");
            }
            compared += count * 4;
            runs += 1;
        }
    }
    eprintln!(
        "generic_column_group: seeds=3 counts=1,63,64,100,4099 runs={runs} kernels=4 elements_compared={compared} \
         gpu_equals_twin=true instance_equals_flat=true host_reference_equal=true"
    );
}
