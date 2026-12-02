//! The element-wise map calls of `#[gpu_fn]` on a function (m7.a1, D60; Gpu tier), and of a `#[gpu_fn]` inside a
//! `#[gpu_module]` module over its struct (m14.mapw1, D221), with wide and nested fields (m14.mapw2).
//!
//! `tests/fixtures/map.rs` holds the functions; each gets `f::map`, `f::map_on`, `f::map_gpu`, `f::map_async` and the
//! rest. Every comparison is against a host reference written here with plain Rust arithmetic: the float inputs are
//! small integer-valued floats, so `a * x + y` is exact on the GPU and on the host and the comparisons are `==`. The
//! CPU twin (`map_on` over `CpuDevice`, which the macro generates for the test build) runs the same kernel body with
//! the workgroup-rounded launch of the GPU, so a missing bound check in the kernel panics there even where the GPU's
//! robust buffer access hides it.
//!
//! Sizes: 0, 1, 255, 256, 257, 1000 and 65537 (either side of the workgroup width and of 256 workgroups), and one
//! element count above the 1D ceiling of one grid-stride round (`CEILING + 1000`), which takes a second round.

#![cfg_attr(not(target_arch = "wasm32"), allow(clippy::disallowed_methods))]

mod common;

use common::drive;

use gust::{
    cpu::CpuDevice,
    map::{Broadcast, CEILING, Error as MapError},
    math::{Mat4, Vec2, Vec4},
};
use gust_wgpu::{DeviceHandle, GpuVec, default_device};

include!("../../../tests/fixtures/map.rs");

const SIZES: [usize; 8] = [0, 1, 2, 255, 256, 257, 1000, 65_537];

/// Small integer-valued floats, different in every position and between `salt`s.
fn floats(len: usize, salt: u32) -> Vec<f32> {
    (0..len as u32)
        .map(|i| ((i.wrapping_mul(2_654_435_761).wrapping_add(salt) >> 7) % 1000) as f32 - 500.0)
        .collect()
}

/// The components of vectors, which have no `PartialEq`.
fn components(vectors: &[Vec2]) -> Vec<(f32, f32)> {
    vectors.iter().map(|v| (v.x, v.y)).collect()
}

fn saxpy_reference(a: f32, x: &[f32], y: &[f32]) -> Vec<f32> {
    x.iter().zip(y).map(|(x, y)| a * x + y).collect()
}

#[test]
fn saxpy_on_every_size_matches_the_host_and_the_cpu_twin() {
    let cpu = CpuDevice::new();
    for len in SIZES {
        let x = floats(len, 1);
        let y = floats(len, 2);
        let expected = saxpy_reference(2.0, &x, &y);
        let gpu = saxpy::map(Broadcast(2.0), &x, &y).unwrap();
        assert_eq!(gpu, expected, "GPU, {len} elements");
        let twin = saxpy::map_on(&cpu, Broadcast(2.0), &x, &y).unwrap();
        assert_eq!(twin, expected, "CPU twin, {len} elements");
    }
}

#[test]
fn a_broadcast_is_read_at_index_zero_in_any_position() {
    let cpu = CpuDevice::new();
    let a = floats(300, 3);
    let x = floats(300, 4);
    let y = floats(300, 5);
    // Each argument in turn is the scalar.
    let cases = [
        (
            saxpy::map(Broadcast(-3.0), &x, &y).unwrap(),
            saxpy::map_on(&cpu, Broadcast(-3.0), &x, &y).unwrap(),
            x.iter()
                .zip(&y)
                .map(|(x, y)| -3.0 * x + y)
                .collect::<Vec<_>>(),
        ),
        (
            saxpy::map(&a, Broadcast(7.0), &y).unwrap(),
            saxpy::map_on(&cpu, &a, Broadcast(7.0), &y).unwrap(),
            a.iter().zip(&y).map(|(a, y)| a * 7.0 + y).collect(),
        ),
        (
            saxpy::map(&a, &x, Broadcast(11.0)).unwrap(),
            saxpy::map_on(&cpu, &a, &x, Broadcast(11.0)).unwrap(),
            a.iter().zip(&x).map(|(a, x)| a * x + 11.0).collect(),
        ),
        (
            saxpy::map(&a, Broadcast(2.0), Broadcast(5.0)).unwrap(),
            saxpy::map_on(&cpu, &a, Broadcast(2.0), Broadcast(5.0)).unwrap(),
            a.iter().map(|a| a * 2.0 + 5.0).collect(),
        ),
    ];
    for (index, (gpu, twin, expected)) in cases.into_iter().enumerate() {
        assert_eq!(gpu, expected, "GPU, case {index}");
        assert_eq!(twin, expected, "CPU twin, case {index}");
    }
    // Arrays, `Vec`s and slices are all arguments.
    let array = [1.0f32, 2.0, 3.0, 4.0];
    assert_eq!(
        saxpy::map(Broadcast(10.0), &array, &vec![1.0f32; 4]).unwrap(),
        [11.0, 21.0, 31.0, 41.0]
    );
}

#[test]
fn lengths_must_agree_and_the_count_must_exist() {
    let long = [1.0f32, 2.0, 3.0];
    let short = [1.0f32, 2.0];
    for result in [
        saxpy::map(Broadcast(1.0), &long, &short),
        saxpy::map_on(&CpuDevice::new(), Broadcast(1.0), &long, &short),
    ] {
        let Err(MapError::LengthMismatch {
            parameter,
            expected,
            found,
        }) = result
        else {
            panic!("a mismatch is an error: {result:?}");
        };
        assert_eq!((parameter, expected, found), ("y", 3, 2));
    }
    // The first mismatch in parameter order is the one reported.
    let Err(MapError::LengthMismatch { parameter, .. }) =
        saxpy::map(&[1.0f32; 4][..], &long, &short)
    else {
        panic!("a mismatch is an error");
    };
    assert_eq!(parameter, "x");
    // A call of scalars only has no length.
    assert!(matches!(
        saxpy::map(Broadcast(1.0), Broadcast(2.0), Broadcast(3.0)),
        Err(MapError::Empty)
    ));
    // An empty slice is a zero count, not an error, and runs nothing.
    let empty: [f32; 0] = [];
    assert!(
        saxpy::map(Broadcast(1.0), &empty, &empty)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn bool_arguments_and_results_are_bool_vectors() {
    let cpu = CpuDevice::new();
    for len in [1usize, 255, 1000] {
        let n: Vec<u32> = (0..len as u32).collect();
        let flags: Vec<bool> = (0..len).map(|i| i % 3 != 0).collect();
        let expected: Vec<bool> = n
            .iter()
            .zip(&flags)
            .map(|(n, f)| n % 2 == 0 && *f)
            .collect();
        assert_eq!(even_and::map(&n, &flags).unwrap(), expected, "GPU, {len}");
        assert_eq!(
            even_and::map_on(&cpu, &n, &flags).unwrap(),
            expected,
            "CPU twin, {len}"
        );
        let all_true: Vec<bool> = n.iter().map(|n| n % 2 == 0).collect();
        assert_eq!(even_and::map(&n, Broadcast(true)).unwrap(), all_true);
        assert_eq!(
            even_and::map(&n, Broadcast(false)).unwrap(),
            vec![false; len]
        );
    }
}

#[test]
fn signed_integers_and_branches() {
    let cpu = CpuDevice::new();
    let x: Vec<i32> = (-600..600).collect();
    let expected: Vec<i32> = x.iter().map(|x| (*x).clamp(-100, 250)).collect();
    assert_eq!(
        clamp_signed::map(&x, Broadcast(-100), Broadcast(250)).unwrap(),
        expected
    );
    assert_eq!(
        clamp_signed::map_on(&cpu, &x, Broadcast(-100), Broadcast(250)).unwrap(),
        expected
    );
    // The bounds vary by element, too.
    let low: Vec<i32> = x.iter().map(|x| x / 4 - 50).collect();
    let high: Vec<i32> = x.iter().map(|x| x / 4 + 50).collect();
    let expected: Vec<i32> = x
        .iter()
        .zip(low.iter().zip(&high))
        .map(|(x, (low, high))| (*x).clamp(*low, *high))
        .collect();
    assert_eq!(clamp_signed::map(&x, &low, &high).unwrap(), expected);
}

#[test]
fn vector_elements() {
    let cpu = CpuDevice::new();
    let v: Vec<Vec2> = floats(777, 6)
        .into_iter()
        .zip(floats(777, 7))
        .map(|(x, y)| Vec2::new(x, y))
        .collect();
    let expected: Vec<(f32, f32)> = v.iter().map(|v| (v.x * 0.5, -v.y * 0.5)).collect();
    assert_eq!(
        components(&mirror::map(&v, Broadcast(0.5)).unwrap()),
        expected
    );
    assert_eq!(
        components(&mirror::map_on(&cpu, &v, Broadcast(0.5)).unwrap()),
        expected
    );
    let scales: Vec<f32> = (0..777).map(|i| (i % 5) as f32).collect();
    let expected: Vec<(f32, f32)> = v
        .iter()
        .zip(&scales)
        .map(|(v, s)| (v.x * s, -v.y * s))
        .collect();
    assert_eq!(components(&mirror::map(&v, &scales).unwrap()), expected);
}

#[test]
fn resident_arguments_chain_without_a_round_trip() {
    let x = floats(5000, 8);
    let y = floats(5000, 9);
    let resident_x = GpuVec::from_slice(&x).unwrap();
    // A resident argument beside a slice and a scalar.
    let sum = saxpy::map_gpu(Broadcast(2.0), &resident_x, &y).unwrap();
    assert_eq!(sum.len(), 5000);
    assert_eq!(sum.to_vec().unwrap(), saxpy_reference(2.0, &x, &y));
    // The result feeds the next call as it is; the host sees only the last one.
    let once = add_one::map_gpu(&GpuVec::from_slice(&[0u32, 1, 2, 3]).unwrap()).unwrap();
    let twice = add_one::map_gpu(&once).unwrap();
    let thrice = add_one::map_gpu(&twice).unwrap();
    assert_eq!(thrice.to_vec().unwrap(), [3, 4, 5, 6]);
    // `map` takes a resident argument and returns a `Vec`.
    assert_eq!(add_one::map(&thrice).unwrap(), [4, 5, 6, 7]);
    // An empty resident vector is an empty call.
    let nothing: GpuVec<u32> = GpuVec::zeroed(0).unwrap();
    assert_eq!(add_one::map_gpu(&nothing).unwrap().len(), 0);
}

#[test]
fn resident_arguments_of_two_devices_are_mixed_devices() {
    let default = default_device().unwrap();
    let other: DeviceHandle = common::device_handle();
    assert_ne!(default.id(), other.id());
    let on_other = GpuVec::from_slice_on(&other, &[1u32, 2, 3]).unwrap();
    let on_default = GpuVec::from_slice_on(&default, &[1u32, 2, 3]).unwrap();
    // The default device is `map_gpu`'s; the vector lives on the other one.
    let probe = add_one::map_gpu(&on_other).map(|v| v.len());
    assert!(matches!(probe, Err(MapError::MixedDevices)), "{probe:?}");
    assert!(matches!(
        add_one::map(&on_other),
        Err(MapError::MixedDevices)
    ));
    assert!(matches!(
        add_one::map_gpu_on(&other, &on_default),
        Err(MapError::MixedDevices)
    ));
    // On its own device the same call works.
    let result = add_one::map_gpu_on(&other, &on_other).unwrap();
    assert_eq!(result.to_vec().unwrap(), [2, 3, 4]);
    assert_eq!(result.device_id(), other.id());
}

#[test]
fn the_async_calls_do_not_block() {
    let x = floats(3000, 10);
    let y = floats(3000, 11);
    let expected = saxpy_reference(4.0, &x, &y);
    assert_eq!(
        drive(saxpy::map_async(Broadcast(4.0), &x, &y)).unwrap(),
        expected
    );
    let default = default_device().unwrap();
    assert_eq!(
        drive(saxpy::map_on_async(&*default, Broadcast(4.0), &x, &y)).unwrap(),
        expected
    );
    // The same call through the CPU twin, awaited.
    assert_eq!(
        drive(saxpy::map_on_async(
            &CpuDevice::new(),
            Broadcast(4.0),
            &x,
            &y
        ))
        .unwrap(),
        expected
    );
    // Errors come back from the future, before any device work.
    let short = [1.0f32];
    assert!(matches!(
        drive(saxpy::map_async(Broadcast(1.0), &x, &short)),
        Err(MapError::LengthMismatch { .. })
    ));
}

// A parameter called `id` is a plain input (the kernel's dispatch id has a reserved name).
#[gust::gpu_fn]
pub fn hash(id: u32, salt: u32) -> u32 {
    (id + salt) * 3u32
}

#[test]
fn a_parameter_named_id_is_an_ordinary_input() {
    let ids: Vec<u32> = (0..700).collect();
    let expected: Vec<u32> = ids.iter().map(|id| (id + 9) * 3).collect();
    assert_eq!(hash::map(&ids, Broadcast(9)).unwrap(), expected);
    assert_eq!(
        hash::map_on(&CpuDevice::new(), &ids, Broadcast(9)).unwrap(),
        expected
    );
}

#[test]
fn the_descriptor_is_the_generated_kernels() {
    let descriptor = saxpy::DESCRIPTOR;
    assert_eq!(descriptor.name, "map_kernel");
    assert_eq!(descriptor.entry_point, "gpu_saxpy_map_kernel");
    assert_eq!(descriptor.workgroup_size, [256, 1, 1]);
    let names: Vec<&str> = descriptor.parameters.iter().map(|p| p.name).collect();
    assert_eq!(names, ["__gust_gid", "a", "x", "y", "__gust_out"]);
    assert_eq!(saxpy::MODULE_DESCRIPTOR.name, "saxpy");
    const { assert!(saxpy::OWN_INDEX) };
    assert_eq!(CEILING, 65_535 * 256);
}

/// One element count above the ceiling of a round: every invocation runs its second round for the elements past
/// 16 776 960. The input is a counting sequence, so a wrong index in either round shows as a wrong value.
#[test]
fn more_elements_than_one_round_takes_a_second_round() {
    let len = CEILING as usize + 1000;
    let input: Vec<u32> = (0..len as u32).collect();
    let output = add_one::map(&input).unwrap();
    assert_eq!(output.len(), len);
    let wrong = output
        .iter()
        .zip(&input)
        .position(|(out, input)| *out != input + 1);
    assert_eq!(wrong, None, "the first wrong element");
}

// ---------------------------------------------------------------------------------------------------------------
// User structs (m14.mapw1, D221): `records::scale_item` and `records::item_total` of the fixture, written inside the
// `#[gpu_module]` module that declares `Item`. Every comparison is against a host computation written here, and the
// CPU twin (`map_on` over `CpuDevice`) runs the same functions.
// ---------------------------------------------------------------------------------------------------------------

use records::Item;

/// An item whose fields are small integer-valued numbers, different in every position and between `salt`s.
fn items(len: usize, salt: u32) -> Vec<Item> {
    let x = floats(len, salt);
    let y = floats(len, salt + 100);
    let w = floats(len, salt + 200);
    (0..len)
        .map(|i| Item {
            pos: Vec2::new(x[i], y[i]),
            id: (i as u32).wrapping_mul(7) % 5000,
            weight: w[i],
        })
        .collect()
}

/// The fields of items, which have no `PartialEq`: position, id, weight.
fn fields(items: &[Item]) -> Vec<(f32, f32, u32, f32)> {
    items
        .iter()
        .map(|item| (item.pos.x, item.pos.y, item.id, item.weight))
        .collect()
}

fn scale_reference(item: &Item, k: f32) -> Item {
    Item {
        pos: Vec2::new(item.pos.x * k, item.pos.y + k),
        id: item.id + 1,
        weight: item.weight * k,
    }
}

fn total_reference(item: &Item) -> f32 {
    item.pos.x + item.pos.y + item.weight + item.id as f32
}

#[test]
fn a_struct_in_and_out_with_a_broadcast_scalar_beside_it() {
    let cpu = CpuDevice::new();
    for len in SIZES {
        let input = items(len, 1);
        let expected = fields(
            &input
                .iter()
                .map(|item| scale_reference(item, 3.0))
                .collect::<Vec<_>>(),
        );
        let gpu = records::scale_item::map(&input, Broadcast(3.0)).unwrap();
        assert_eq!(fields(&gpu), expected, "GPU, {len} elements");
        let twin = records::scale_item::map_on(&cpu, &input, Broadcast(3.0)).unwrap();
        assert_eq!(fields(&twin), expected, "CPU twin, {len} elements");
    }
}

#[test]
fn a_struct_in_and_a_scalar_out() {
    let cpu = CpuDevice::new();
    for len in SIZES {
        let input = items(len, 2);
        let expected: Vec<f32> = input.iter().map(total_reference).collect();
        assert_eq!(
            records::item_total::map(&input).unwrap(),
            expected,
            "GPU, {len} elements"
        );
        assert_eq!(
            records::item_total::map_on(&cpu, &input).unwrap(),
            expected,
            "CPU twin, {len} elements"
        );
    }
}

#[test]
fn a_broadcast_struct_is_read_at_index_zero() {
    let cpu = CpuDevice::new();
    let item = Item {
        pos: Vec2::new(5.0, -7.0),
        id: 41,
        weight: 11.0,
    };
    for len in [1usize, 257, 1000] {
        let ks = floats(len, 3);
        let expected = fields(
            &ks.iter()
                .map(|k| scale_reference(&item, *k))
                .collect::<Vec<_>>(),
        );
        let gpu = records::scale_item::map(Broadcast(item), &ks).unwrap();
        assert_eq!(fields(&gpu), expected, "GPU, {len} elements");
        let twin = records::scale_item::map_on(&cpu, Broadcast(item), &ks).unwrap();
        assert_eq!(fields(&twin), expected, "CPU twin, {len} elements");
    }
    // Both arguments broadcast: nothing sizes the result.
    assert!(matches!(
        records::scale_item::map(Broadcast(item), Broadcast(2.0)),
        Err(MapError::Empty)
    ));
}

#[test]
fn every_call_of_a_struct_map_takes_and_returns_the_struct() {
    let input = items(1000, 4);
    let expected = fields(
        &input
            .iter()
            .map(|item| scale_reference(item, 2.0))
            .collect::<Vec<_>>(),
    );
    // Resident: the result of one call is the argument of the next, and the host reads it once.
    let resident = GpuVec::from_slice(&input).unwrap();
    let scaled = records::scale_item::map_gpu(&resident, Broadcast(2.0)).unwrap();
    assert_eq!(fields(&scaled.to_vec().unwrap()), expected);
    let twice = records::scale_item::map_gpu(&scaled, Broadcast(1.0)).unwrap();
    let once_more = records::item_total::map(&twice).unwrap();
    let reference: Vec<f32> = input
        .iter()
        .map(|item| total_reference(&scale_reference(&scale_reference(item, 2.0), 1.0)))
        .collect();
    assert_eq!(once_more, reference);
    let default = default_device().unwrap();
    let on = records::scale_item::map_gpu_on(&default, &resident, Broadcast(2.0)).unwrap();
    assert_eq!(fields(&on.to_vec().unwrap()), expected);
    // The async forms, on the GPU and on the twin.
    let awaited = drive(records::scale_item::map_async(&input, Broadcast(2.0))).unwrap();
    assert_eq!(fields(&awaited), expected);
    let on_async = drive(records::scale_item::map_on_async(
        &CpuDevice::new(),
        &input,
        Broadcast(2.0),
    ))
    .unwrap();
    assert_eq!(fields(&on_async), expected);
    // Arrays and `Vec`s are arguments too, and a length mismatch is the usual error.
    let array = [input[0], input[1]];
    assert_eq!(
        fields(&records::scale_item::map(&array, Broadcast(2.0)).unwrap()),
        expected[..2]
    );
    assert!(matches!(
        records::scale_item::map(&input, &[1.0f32, 2.0]),
        Err(MapError::LengthMismatch { .. })
    ));
}

#[test]
fn the_descriptor_of_a_struct_map_is_the_generated_kernels() {
    let descriptor = records::scale_item::DESCRIPTOR;
    assert_eq!(descriptor.name, "scale_item_map_kernel");
    assert_eq!(descriptor.entry_point, "gpu_records_scale_item_map_kernel");
    assert_eq!(descriptor.workgroup_size, [256, 1, 1]);
    let names: Vec<&str> = descriptor.parameters.iter().map(|p| p.name).collect();
    assert_eq!(names, ["__gust_gid", "item", "k", "__gust_out"]);
    assert_eq!(records::MODULE_DESCRIPTOR.name, "records");
    assert_eq!(records::MODULE_DESCRIPTOR.kernels.len(), 2);
    const { assert!(records::scale_item::OWN_INDEX) };
}

// ---------------------------------------------------------------------------------------------------------------
// Wide and nested fields (m14.mapw2): `wide::frame_mix` over a struct with a `Vec4` and a `Mat4` field (a scalar
// before each, so the layout has padding), and `wide::slot_step` over a struct that holds that struct. Every field of
// every element is compared with a host computation written here and with the CPU twin.
// ---------------------------------------------------------------------------------------------------------------

use wide::{Frame, Slot};

/// Integers in `-30..=30`. Within one element the twenty salts of a frame (`salt + 0..=3`, `+ 10..=13` up to
/// `+ 40..=43`) give twenty different values: the salt steps by 7 modulo the prime 61 after the index hash. Every
/// product the tests form stays far below 2^24, so every result is exact in `f32`.
fn small(index: usize, salt: u32) -> f32 {
    let hashed = (index as u32).wrapping_mul(2_654_435_761) >> 9;
    ((hashed + salt * 7) % 61) as f32 - 30.0
}

fn vec4_at(index: usize, salt: u32) -> Vec4 {
    Vec4::new(
        small(index, salt),
        small(index, salt + 1),
        small(index, salt + 2),
        small(index, salt + 3),
    )
}

/// Explicit fill words with a value of their own in every position: a layout that moves or clobbers them shows.
fn fill(index: usize, salt: u32) -> [u32; 3] {
    let base = (index as u32).wrapping_mul(97).wrapping_add(salt * 1000);
    [base, base + 1, base + 2]
}

fn frames(len: usize, salt: u32) -> Vec<Frame> {
    (0..len)
        .map(|i| Frame {
            id: (i as u32).wrapping_mul(13) % 4000,
            fill_a: fill(i, salt),
            dir: vec4_at(i, salt),
            tag: (i as u32).wrapping_mul(29) % 3000 + 7,
            fill_b: fill(i, salt + 1),
            basis: Mat4::from_cols(
                vec4_at(i, salt + 10),
                vec4_at(i, salt + 20),
                vec4_at(i, salt + 30),
                vec4_at(i, salt + 40),
            ),
        })
        .collect()
}

fn slots(len: usize, salt: u32) -> Vec<Slot> {
    let inner = frames(len, salt);
    let weights = floats(len, salt + 300);
    inner
        .into_iter()
        .zip(weights)
        .enumerate()
        .map(|(i, (frame, weight))| Slot {
            flag: (i as u32).wrapping_mul(3) % 100,
            fill_a: fill(i, salt + 2),
            frame,
            weight,
            fill_b: fill(i, salt + 3),
        })
        .collect()
}

/// The columns of a matrix (its product with each unit vector), which has no public fields.
fn columns(matrix: Mat4) -> [[f32; 4]; 4] {
    [
        Vec4::new(1.0, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 1.0, 0.0, 0.0),
        Vec4::new(0.0, 0.0, 1.0, 0.0),
        Vec4::new(0.0, 0.0, 0.0, 1.0),
    ]
    .map(|unit| {
        let c = matrix.mul_vec4(unit);
        [c.x, c.y, c.z, c.w]
    })
}

type FrameFields = (u32, [u32; 3], [f32; 4], u32, [u32; 3], [[f32; 4]; 4]);
type SlotFields = (u32, [u32; 3], FrameFields, f32, [u32; 3]);

/// Whether the matrix times `dir` differs from its transpose times `dir`: a value check that sees a wrong orientation.
fn orientation_shows(matrix: Mat4, dir: Vec4) -> bool {
    let a = matrix.mul_vec4(dir);
    let b = matrix.transpose().mul_vec4(dir);
    [a.x, a.y, a.z, a.w] != [b.x, b.y, b.z, b.w]
}

fn frame_fields(frame: &Frame) -> FrameFields {
    (
        frame.id,
        frame.fill_a,
        [frame.dir.x, frame.dir.y, frame.dir.z, frame.dir.w],
        frame.tag,
        frame.fill_b,
        columns(frame.basis),
    )
}

fn slot_fields(slot: &Slot) -> SlotFields {
    (
        slot.flag,
        slot.fill_a,
        frame_fields(&slot.frame),
        slot.weight,
        slot.fill_b,
    )
}

fn frame_mix_reference(frame: &Frame, k: f32) -> Frame {
    Frame {
        id: frame.id + 1,
        fill_a: frame.fill_b,
        dir: frame.basis.mul_vec4(frame.dir) * k,
        tag: frame.tag + frame.id,
        fill_b: frame.fill_a,
        basis: frame.basis.transpose(),
    }
}

fn slot_step_reference(slot: &Slot, k: f32) -> Slot {
    Slot {
        flag: slot.flag + 1,
        fill_a: slot.fill_b,
        frame: Frame {
            id: slot.frame.tag,
            fill_a: slot.frame.fill_b,
            dir: slot.frame.basis.mul_vec4(slot.frame.dir) + Vec4::splat(k),
            tag: slot.frame.id,
            fill_b: slot.frame.fill_a,
            basis: slot.frame.basis.transpose(),
        },
        weight: slot.weight * k,
        fill_b: slot.fill_a,
    }
}

#[test]
fn a_struct_with_a_vec4_and_a_mat4_field_keeps_every_field() {
    let cpu = CpuDevice::new();
    for len in SIZES {
        let input = frames(len, 5);
        // A transposed matrix must differ from the original, so a row and column mix-up cannot pass on constant or
        // symmetric inputs.
        assert!(
            input
                .iter()
                .all(|f| columns(f.basis) != columns(f.basis.transpose())),
            "{len} elements"
        );
        assert!(
            input.iter().all(|f| orientation_shows(f.basis, f.dir)),
            "{len} elements"
        );
        let expected: Vec<FrameFields> = input
            .iter()
            .map(|frame| frame_fields(&frame_mix_reference(frame, 3.0)))
            .collect();
        let gpu = wide::frame_mix::map(&input, Broadcast(3.0)).unwrap();
        assert_eq!(
            gpu.iter().map(frame_fields).collect::<Vec<_>>(),
            expected,
            "GPU, {len} elements"
        );
        let twin = wide::frame_mix::map_on(&cpu, &input, Broadcast(3.0)).unwrap();
        assert_eq!(
            twin.iter().map(frame_fields).collect::<Vec<_>>(),
            expected,
            "CPU twin, {len} elements"
        );
    }
}

#[test]
fn a_struct_with_a_struct_field_keeps_every_field() {
    let cpu = CpuDevice::new();
    for len in SIZES {
        let input = slots(len, 6);
        assert!(
            input
                .iter()
                .all(|s| columns(s.frame.basis) != columns(s.frame.basis.transpose())),
            "{len} elements"
        );
        assert!(
            input
                .iter()
                .all(|s| orientation_shows(s.frame.basis, s.frame.dir)),
            "{len} elements"
        );
        let expected: Vec<SlotFields> = input
            .iter()
            .map(|slot| slot_fields(&slot_step_reference(slot, 2.0)))
            .collect();
        let gpu = wide::slot_step::map(&input, Broadcast(2.0)).unwrap();
        assert_eq!(
            gpu.iter().map(slot_fields).collect::<Vec<_>>(),
            expected,
            "GPU, {len} elements"
        );
        let twin = wide::slot_step::map_on(&cpu, &input, Broadcast(2.0)).unwrap();
        assert_eq!(
            twin.iter().map(slot_fields).collect::<Vec<_>>(),
            expected,
            "CPU twin, {len} elements"
        );
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Tuple results (m14.mapmo1, D221): one kernel, one output buffer per tuple element, in tuple order. Every comparison is
// the GPU, the CPU twin (`map_on` over `CpuDevice`) and a host reference written here with plain Rust, exactly (integer
// valued floats). The Radeon 890M half of this evidence is owed.
// ---------------------------------------------------------------------------------------------------------------

/// Three outputs of three types from two inputs: a `u32`, an `f32` and a `bool`.
#[gust::gpu_fn]
pub fn divide(a: u32, b: u32) -> (u32, f32, bool) {
    (a / b, (a % b) as f32, a % b < 1u32)
}

#[gust::gpu_module]
pub mod splits {
    pub struct Probe {
        pub pos: Vec2,
        pub id: u32,
        pub weight: f32,
    }

    // A struct and a broadcast scalar in; a struct, a scalar and a `bool` out.
    #[gust::gpu_fn]
    pub fn split(probe: Probe, k: f32) -> (Probe, f32, bool) {
        let mut moved = probe;
        moved.pos = Vec2::new(probe.pos.x * k, probe.pos.y + k);
        moved.id = probe.id + 1u32;
        (moved, probe.weight * k, (probe.id & 1u32) == 0u32)
    }
}

use splits::Probe;

/// Dividends and divisors: the divisor is never zero, and the dividends are large and different in every position.
fn dividends(len: usize) -> (Vec<u32>, Vec<u32>) {
    (
        (0..len as u32)
            .map(|i| i.wrapping_mul(2_654_435_761) >> 12)
            .collect(),
        (0..len as u32).map(|i| i % 7 + 1).collect(),
    )
}

/// The host reference of `divide`: three vectors, one per tuple element.
fn divide_reference(a: &[u32], b: &[u32]) -> (Vec<u32>, Vec<f32>, Vec<bool>) {
    (
        a.iter().zip(b).map(|(a, b)| a / b).collect(),
        a.iter().zip(b).map(|(a, b)| (a % b) as f32).collect(),
        a.iter().zip(b).map(|(a, b)| a % b == 0).collect(),
    )
}

#[test]
fn a_tuple_of_three_types_matches_the_host_and_the_cpu_twin_on_every_size() {
    let cpu = CpuDevice::new();
    for len in SIZES {
        let (a, b) = dividends(len);
        let expected = divide_reference(&a, &b);
        let gpu = divide::map(&a, &b).unwrap();
        assert_eq!(gpu, expected, "GPU, {len} elements");
        let twin = divide::map_on(&cpu, &a, &b).unwrap();
        assert_eq!(twin, expected, "CPU twin, {len} elements");
    }
    // A broadcast in the second position is read at index zero for every element.
    let (a, _) = dividends(300);
    let expected = divide_reference(&a, &vec![5; 300]);
    assert_eq!(divide::map(&a, Broadcast(5)).unwrap(), expected, "GPU");
    assert_eq!(
        divide::map_on(&cpu, &a, Broadcast(5)).unwrap(),
        expected,
        "CPU twin"
    );
    // A mismatched length is the usual error, before any device work, and no tuple comes back.
    assert!(matches!(
        divide::map(&a, &[1u32, 2]),
        Err(MapError::LengthMismatch { .. })
    ));
}

/// The fields of probes, which have no `PartialEq`: position, id, weight.
fn probe_fields(probes: &[Probe]) -> Vec<(f32, f32, u32, f32)> {
    probes
        .iter()
        .map(|probe| (probe.pos.x, probe.pos.y, probe.id, probe.weight))
        .collect()
}

fn probes(len: usize, salt: u32) -> Vec<Probe> {
    let x = floats(len, salt);
    let y = floats(len, salt + 100);
    let w = floats(len, salt + 200);
    (0..len)
        .map(|i| Probe {
            pos: Vec2::new(x[i], y[i]),
            id: (i as u32).wrapping_mul(7) % 5000,
            weight: w[i],
        })
        .collect()
}

/// What `splits::split` returns, with the probes as their fields: the moved probes, the weights and the parities.
type SplitResult = (Vec<(f32, f32, u32, f32)>, Vec<f32>, Vec<bool>);

/// The host reference of `splits::split`.
fn split_reference(probes: &[Probe], k: f32) -> SplitResult {
    (
        probes
            .iter()
            .map(|p| (p.pos.x * k, p.pos.y + k, p.id + 1, p.weight))
            .collect(),
        probes.iter().map(|p| p.weight * k).collect(),
        probes.iter().map(|p| p.id % 2 == 0).collect(),
    )
}

#[test]
fn a_tuple_of_a_struct_a_scalar_and_a_bool_from_a_module_function() {
    let cpu = CpuDevice::new();
    for len in SIZES {
        let input = probes(len, 5);
        let expected = split_reference(&input, 3.0);
        let (moved, weights, even) = splits::split::map(&input, Broadcast(3.0)).unwrap();
        assert_eq!(
            probe_fields(&moved),
            expected.0,
            "GPU struct, {len} elements"
        );
        assert_eq!(weights, expected.1, "GPU scalar, {len} elements");
        assert_eq!(even, expected.2, "GPU bool, {len} elements");
        let (moved, weights, even) = splits::split::map_on(&cpu, &input, Broadcast(3.0)).unwrap();
        assert_eq!(
            probe_fields(&moved),
            expected.0,
            "twin struct, {len} elements"
        );
        assert_eq!(weights, expected.1, "twin scalar, {len} elements");
        assert_eq!(even, expected.2, "twin bool, {len} elements");
    }
    // The struct is the broadcast and the scalar varies.
    let probe = Probe {
        pos: Vec2::new(5.0, -7.0),
        id: 41,
        weight: 11.0,
    };
    let ks = floats(300, 6);
    let (moved, weights, even) = splits::split::map(Broadcast(probe), &ks).unwrap();
    assert_eq!(
        probe_fields(&moved),
        ks.iter()
            .map(|k| (5.0 * k, -7.0 + k, 42, 11.0))
            .collect::<Vec<_>>()
    );
    assert_eq!(weights, ks.iter().map(|k| 11.0 * k).collect::<Vec<_>>());
    assert_eq!(even, vec![false; 300]);
}

#[test]
fn map_gpu_of_a_tuple_returns_resident_vectors_that_feed_the_next_map() {
    let (a, b) = dividends(5000);
    let (quotients, remainders, multiples) = divide::map_gpu(&a, &b).unwrap();
    assert_eq!(
        (quotients.len(), remainders.len(), multiples.len()),
        (5000, 5000, 5000)
    );
    let expected = divide_reference(&a, &b);
    // Each resident vector is the argument of the next call as it is (a `bool` element is a `u32` word on the device,
    // which a `bool` parameter takes), and the host reads only the last results.
    let next_quotient = add_one::map_gpu(&quotients).unwrap();
    assert_eq!(
        next_quotient.to_vec().unwrap(),
        expected.0.iter().map(|q| q + 1).collect::<Vec<_>>()
    );
    let y = floats(5000, 12);
    assert_eq!(
        saxpy::map(Broadcast(2.0), &remainders, &y).unwrap(),
        saxpy_reference(2.0, &expected.1, &y)
    );
    let even_and_multiple: Vec<bool> = expected
        .0
        .iter()
        .zip(&expected.2)
        .map(|(q, m)| q % 2 == 0 && *m)
        .collect();
    assert_eq!(
        even_and::map(&quotients, &multiples).unwrap(),
        even_and_multiple
    );
    // The words themselves are 0 and 1 in tuple order.
    assert_eq!(
        multiples.to_vec().unwrap(),
        expected.2.iter().map(|m| u32::from(*m)).collect::<Vec<_>>()
    );
    // An empty call returns three empty resident vectors; a failing call returns no partial tuple.
    let none: Vec<u32> = Vec::new();
    let (q, r, m) = divide::map_gpu(&none, &none).unwrap();
    assert_eq!((q.len(), r.len(), m.len()), (0, 0, 0));
    assert!(matches!(
        divide::map_gpu(&a, &[1u32]),
        Err(MapError::LengthMismatch { .. })
    ));
}

#[test]
fn the_async_calls_return_the_tuple_and_the_descriptor_has_every_output() {
    let (a, b) = dividends(3000);
    let expected = divide_reference(&a, &b);
    assert_eq!(drive(divide::map_async(&a, &b)).unwrap(), expected);
    let default = default_device().unwrap();
    assert_eq!(
        drive(divide::map_on_async(&*default, &a, &b)).unwrap(),
        expected
    );
    assert_eq!(
        drive(divide::map_on_async(&CpuDevice::new(), &a, &b)).unwrap(),
        expected
    );
    // Errors come back from the future, before any device work.
    assert!(matches!(
        drive(divide::map_async(&a, &[1u32])),
        Err(MapError::LengthMismatch { .. })
    ));
    // The descriptor is the generated kernel's: the inputs, then one output per tuple element in tuple order.
    let descriptor = divide::DESCRIPTOR;
    assert_eq!(descriptor.name, "map_kernel");
    assert_eq!(descriptor.entry_point, "gpu_divide_map_kernel");
    assert_eq!(descriptor.workgroup_size, [256, 1, 1]);
    let names: Vec<&str> = descriptor.parameters.iter().map(|p| p.name).collect();
    assert_eq!(
        names,
        [
            "__gust_gid",
            "a",
            "b",
            "__gust_out0",
            "__gust_out1",
            "__gust_out2"
        ]
    );
    const { assert!(divide::OWN_INDEX) };
    let descriptor = splits::split::DESCRIPTOR;
    let names: Vec<&str> = descriptor.parameters.iter().map(|p| p.name).collect();
    assert_eq!(
        names,
        [
            "__gust_gid",
            "probe",
            "k",
            "__gust_out0",
            "__gust_out1",
            "__gust_out2"
        ]
    );
}
