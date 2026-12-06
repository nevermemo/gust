//! Shared GPU modules (slice m14.g1inc, D240; provisional, D344), executed on the GPU.
//!
//! What the tests show. One `#[gpu_module(lib)]` module (the file `fixtures/share_lib.rs`) holds a buffer type
//! (`Agent`) and three helpers. Two importer modules in this file, `alpha` and `beta`, each take it with
//! `#[gpu_module(include(crate::shared::common))]` and each have one kernel over a buffer of the shared type. Each
//! kernel's dispatch equals a host reference on the device the run lands on (the RTX 5090 for the gate; the adapter's
//! name is printed, and the test code does not assert one). The Radeon 890M half is owed.
//!
//! R4: the line table of an importer's kernel names the shared file and carries true lines of it (three declarations,
//! found by searching the shared file's text). R3: a Slang-only error that is placed on one line of a shared helper (the
//! emitted text is edited on that line, in a copy of the descriptor) is reported against the shared file and that line.
//!
//! A third importer, `hyg`, has four kernels that cover what the first two do not: a scatter store at a computed
//! place, a workgroup-barrier kernel (it has no CPU twin, `cpu = "unsupported"`), a `gpu_assert!` kernel and the
//! typed host call (`<kernel>::dispatch`) of each, all over the shared type and helpers. The `gpu_assert!` is built
//! without `GUST_DEBUG=1` here, so it emits nothing into the Slang: the debug-on path of an importer is not run.
//!
//! The same-file case: a `lib` and its importer in this very file (`same_file`). There every span is of one file, and
//! the importer's call-site span points at the `lib` module's attribute, a line of this file that is no line of the
//! importer's text: R4 shows that no record is made for it.
//!
//! What the tests do not show: a module that is a `lib` in a different crate (refused in this stage), a `lib` with
//! kernels (refused). The rebuild behaviour (R5) and the errors in a shared helper (R1, R2) are pinned by `cargo xtask
//! check-share`, on the fixture `tests/share`, with no GPU; R3 is the test below.

mod common;

use common::device_logged as device;

use gust::gpu_module;
use gust::{Independent, KernelDescriptor};
use gust_wgpu::{BufferBinding, GpuBufferAccess};

use shared::common as lib;
use shared::common::Agent;

/// The shared file as the line tables name it (as rustc reports it: relative to the workspace root).
const SHARED_FILE: &str = "crates/gust-wgpu/tests/fixtures/share_lib.rs";
/// The importers' own file.
const OWN_FILE: &str = "crates/gust-wgpu/tests/share.rs";
const SHARED_SOURCE: &str = include_str!("fixtures/share_lib.rs");
const OWN_SOURCE: &str = include_str!("share.rs");

// The importer `alpha` comes before the declaration of the `lib` module it includes: the order of the two does not
// matter. It has a helper of its own and a closure beside the shared helpers.
mod alpha {
    use super::gpu_module;

    #[gpu_module(include(crate::shared::common))]
    pub mod alpha {
        pub fn bump(v: f32) -> f32 {
            v + 1.0
        }

        #[kernel(workgroup_size(64, 1, 1))]
        pub fn step(id: SV_DispatchThreadID, mut agents: RWStructuredBuffer<Agent>) {
            let i = id.x;
            let shift = |p: f32, d: f32| -> f32 { p + d };
            if i < agents.len() {
                agents[i].pos = shift(advance(agents[i].pos, agents[i].vel, 0.5), bump(0.0));
            }
        }
    }
}

// The helper `clamp_speed` is two guarded assignments on purpose (the Slang of a plain `if` is what the test runs).
#[allow(clippy::manual_clamp)]
#[path = "fixtures/share_lib.rs"]
mod shared;

mod beta {
    use super::gpu_module;

    #[gpu_module(include(crate::shared::common))]
    pub mod beta {
        #[kernel(workgroup_size(64, 1, 1))]
        pub fn energy(
            id: SV_DispatchThreadID,
            agents: StructuredBuffer<Agent>,
            mut out: RWStructuredBuffer<float>,
        ) {
            let i = id.x;
            if i < out.len() {
                out[i] = kinetic(agents[i]) + clamp_speed(agents[i].vel);
            }
        }
    }
}

mod hyg {
    use super::gpu_module;

    #[gpu_module(include(crate::shared::common))]
    pub mod checks {
        // A scatter store: each source row goes to the place the index buffer names.
        #[kernel(workgroup_size(64, 1, 1))]
        pub fn scatter(
            id: SV_DispatchThreadID,
            dst: StructuredBuffer<u32>,
            src: StructuredBuffer<Agent>,
            mut out: RWStructuredBuffer<Agent>,
        ) {
            let i = id.x;
            if i < dst.len() && i < src.len() {
                out[dst[i]] = Agent {
                    pos: advance(src[i].pos, src[i].vel, 1.0),
                    vel: src[i].vel,
                };
            }
        }

        // A workgroup barrier over a shared helper: no CPU twin (a barrier kernel says `unsupported`).
        #[kernel(workgroup_size(64, 1, 1), cpu = "unsupported")]
        pub fn block_energy(
            id: SV_DispatchThreadID,
            lid: LocalId,
            gid: GroupId,
            agents: StructuredBuffer<Agent>,
            mut partial: RWStructuredBuffer<f32>,
            mut scratch: Workgroup<[f32; 64]>,
        ) {
            let i = id.x;
            scratch[lid.x] = 0.0f32;
            if i < agents.len() {
                scratch[lid.x] = kinetic(agents[i]);
            }
            workgroup_barrier();
            for round in 0u32..6u32 {
                let s = 32u32 >> round;
                if lid.x < s {
                    scratch[lid.x] += scratch[lid.x + s];
                }
                workgroup_barrier();
            }
            if lid.x == 0u32 {
                partial[gid.x] = scratch[0u32];
            }
        }

        // A `gpu_assert!` beside shared helpers and a shared constant.
        #[kernel(workgroup_size(64, 1, 1))]
        pub fn checked(
            id: SV_DispatchThreadID,
            agents: StructuredBuffer<Agent>,
            mut out: RWStructuredBuffer<f32>,
        ) {
            let i = id.x;
            gpu_assert!(i < 4096u32);
            if i < out.len() && i < agents.len() {
                out[i] = clamp_speed(agents[i].vel) + MAX_SPEED;
            }
        }
    }
}

// A `lib` module and its importer in one file: every span is of this file, and the importer's call-site span points at
// the attribute of the `lib` module, a line of this file that is no line of the importer's own text.
mod same_file {
    use super::gpu_module;

    #[gpu_module(lib)]
    pub mod common {
        pub fn twice(v: f32) -> f32 {
            v * 2.0
        }
    }

    #[gpu_module(include(crate::same_file::common))]
    pub mod user {
        #[kernel(workgroup_size(64, 1, 1))]
        pub fn double_all(id: SV_DispatchThreadID, mut values: RWStructuredBuffer<f32>) {
            let i = id.x;
            if i < values.len() {
                values[i] = twice(values[i]);
            }
        }
    }
}

// A `Uniform<T>` of a shared `#[pad]` struct (step 2b, D239): the lib has no kernel, so no uniform of its own reaches the
// struct; it is padded and laid out for a constant buffer there all the same, and the importer's kernel reads it.
mod shared_uniform {
    use super::gpu_module;

    #[gpu_module(lib)]
    pub mod params {
        #[pad]
        pub struct Gain {
            pub gain: f32,
            pub bias: f32,
        }

        pub fn affine(v: f32, gain: f32, bias: f32) -> f32 {
            v * gain + bias
        }

        // Four `f32`: a whole row, nothing to insert, and still a constructor.
        #[pad]
        pub struct Inner {
            pub x: f32,
            pub y: f32,
            pub z: f32,
            pub w: f32,
        }

        // `a` 0, `_pad0` to `_pad2` 4..16, `inner` 16..32, `b` 32..40, `_pad3` and `_pad4` 40..48: 48 bytes. The nested
        // offsets are what a wrong layout would move.
        #[pad]
        pub struct Outer {
            pub a: f32,
            pub inner: Inner,
            pub b: Vec2,
        }
    }

    #[gpu_module(include(crate::shared_uniform::params))]
    pub mod scale {
        #[kernel(workgroup_size(64, 1, 1))]
        pub fn scale_all(
            id: SV_DispatchThreadID,
            g: Uniform<Gain>,
            mut values: RWStructuredBuffer<f32>,
        ) {
            let i = id.x;
            if i < values.len() {
                values[i] = affine(values[i], g.gain, g.bias);
            }
        }

        // Every field of a `#[pad]` struct nested in a `#[pad]` struct, read into the output.
        #[kernel(workgroup_size(64, 1, 1))]
        pub fn read_outer(
            id: SV_DispatchThreadID,
            u: Uniform<Outer>,
            mut out: RWStructuredBuffer<f32>,
        ) {
            if id.x == 0 {
                out[0] = u.a;
                out[1] = u.inner.x;
                out[2] = u.inner.y;
                out[3] = u.inner.z;
                out[4] = u.inner.w;
                out[5] = u.b.x;
                out[6] = u.b.y;
            }
        }
    }
}

/// The 1-based line of the first line of the shared file that holds `needle`.
fn line_of(needle: &str) -> u32 {
    let index = SHARED_SOURCE
        .lines()
        .position(|line| line.contains(needle))
        .unwrap_or_else(|| panic!("`{needle}` is not in the shared file"));
    u32::try_from(index + 1).expect("a line number")
}

fn agents() -> Vec<Agent> {
    (0..130)
        .map(|k| Agent {
            pos: k as f32,
            vel: (k as f32) * 0.125 - 8.0,
        })
        .collect()
}

#[test]
fn alpha_dispatch_equals_the_host_reference() {
    let device = device("share alpha");
    let input = agents();
    let buffer = device.create_typed_buffer("agents", &input, GpuBufferAccess::ReadWrite);
    device
        .dispatch_buffers(
            &alpha::alpha::step::DESCRIPTOR,
            input.len() as u32,
            &[BufferBinding::read_write(&buffer)],
        )
        .expect("alpha dispatch");
    let got = device.read_typed_buffer(&buffer).expect("readback");
    let expected: Vec<Agent> = input
        .iter()
        .map(|a| Agent {
            pos: lib::advance(a.pos, a.vel, 0.5) + alpha::alpha::bump(0.0),
            vel: a.vel,
        })
        .collect();
    assert_eq!(got, expected);
}

#[test]
fn beta_dispatch_equals_the_host_reference() {
    let device = device("share beta");
    let input = agents();
    let source = device.create_typed_buffer("agents", &input, GpuBufferAccess::ReadOnly);
    let out = device.create_typed_buffer(
        "out",
        &vec![0.0f32; input.len()],
        GpuBufferAccess::ReadWrite,
    );
    device
        .dispatch_buffers(
            &beta::beta::energy::DESCRIPTOR,
            input.len() as u32,
            &[
                BufferBinding::read_only(&source),
                BufferBinding::read_write(&out),
            ],
        )
        .expect("beta dispatch");
    let got = device.read_typed_buffer(&out).expect("readback");
    let expected: Vec<f32> = input
        .iter()
        .map(|a| {
            lib::kinetic(Agent {
                pos: a.pos,
                vel: a.vel,
            }) + lib::clamp_speed(a.vel)
        })
        .collect();
    assert_eq!(got, expected);
}

/// R4: an importer's line table names the shared file and carries true lines of it.
#[test]
fn r4_line_table_names_the_shared_file_and_true_lines() {
    for (descriptor, own, module) in [
        (&alpha::alpha::step::DESCRIPTOR, "step", "pub mod alpha {"),
        (&beta::beta::energy::DESCRIPTOR, "energy", "pub mod beta {"),
    ] {
        let table = descriptor.source_files();
        assert!(descriptor.entry_point.ends_with(own), "{own}");
        assert_eq!(
            descriptor.source.file, OWN_FILE,
            "{own}: the kernel's own file"
        );
        assert_eq!(
            table.files[0], OWN_FILE,
            "{own}: file 0 is the kernel's own file"
        );
        let shared = table
            .files
            .iter()
            .position(|file| *file == SHARED_FILE)
            .unwrap_or_else(|| panic!("{own}: the table names {SHARED_FILE}: {:?}", table.files));
        let lines: std::collections::BTreeSet<u32> = table
            .lines
            .iter()
            .filter(|span| usize::from(span.file) == shared)
            .map(|span| span.rust_line)
            .collect();
        assert!(
            lines.len() >= 3,
            "{own}: at least three shared lines: {lines:?}"
        );
        for needle in ["pub struct Agent", "pub fn clamp_speed", "pub fn advance"] {
            let line = line_of(needle);
            assert!(
                lines.contains(&line),
                "{own}: `{needle}` is shared line {line}: {lines:?}"
            );
        }
        for line in &lines {
            let text = SHARED_SOURCE
                .lines()
                .nth(*line as usize - 1)
                .expect("a line of the shared file");
            assert!(
                !text.trim().is_empty(),
                "{own}: shared line {line} is empty"
            );
        }
        // Two files: the importer's own and the one shared module's.
        assert_eq!(table.files.len(), 2, "{own}: {:?}", table.files);
        // The importer's call-site span points at the attribute of the `lib` module, and a record is made for no such
        // span: the line of that attribute, found in the shared file's text, is in no record of the shared file.
        let attribute = line_starting("#[gust::gpu_module(lib)]", SHARED_SOURCE);
        assert!(
            !lines.contains(&attribute),
            "{own}: the lib attribute's line {attribute} is a record of the shared file: {lines:?}"
        );
        // Every record of file 0 is a line of the importer's own text, and there are some.
        let (first, last) = own_text_range(module);
        let own_lines: Vec<u32> = table
            .lines
            .iter()
            .filter(|span| span.file == 0)
            .map(|span| span.rust_line)
            .collect();
        assert!(!own_lines.is_empty(), "{own}: its own lines stay in file 0");
        for line in &own_lines {
            assert!(
                (first..=last).contains(line),
                "{own}: file 0 has line {line}, outside the importer's text {first}..={last}"
            );
        }
    }
}

/// The 1-based line of the first line of `text` that starts (after its indent) with `start`.
fn line_starting(start: &str, text: &str) -> u32 {
    let index = text
        .lines()
        .position(|line| line.trim_start().starts_with(start))
        .unwrap_or_else(|| panic!("no line starts with `{start}`"));
    u32::try_from(index + 1).expect("a line number")
}

/// The first and last line (1-based) of the importer module that starts at the line holding `header`, in this file:
/// the header's line to the first later line that is exactly the module's closing brace.
fn own_text_range(header: &str) -> (u32, u32) {
    let lines: Vec<&str> = OWN_SOURCE.lines().collect();
    let first = lines
        .iter()
        .position(|line| line.trim_start().starts_with(header))
        .unwrap_or_else(|| panic!("`{header}` is not in this file"));
    let last = lines[first..]
        .iter()
        .position(|line| *line == "    }")
        .expect("the importer's closing brace");
    (first as u32 + 1, (first + last) as u32 + 1)
}

/// R3: a Slang-only error on one line of a shared helper is reported against the shared file and that line.
#[test]
fn r3_a_slang_only_error_names_the_shared_file_and_line() {
    let kernel: &KernelDescriptor = &beta::beta::energy::DESCRIPTOR;
    let table = kernel.source_files();
    let shared = table
        .files
        .iter()
        .position(|file| *file == SHARED_FILE)
        .expect("the shared file is in the table");
    let line = line_of("out = MAX_SPEED;");
    let record = table
        .lines
        .iter()
        .find(|span| usize::from(span.file) == shared && span.rust_line == line)
        .unwrap_or_else(|| panic!("no record for shared line {line}"));
    let target = record.slang_start;
    // The innermost record at that Slang line must be the helper's own line, or the test would pin something else.
    let innermost = table
        .lines
        .iter()
        .rev()
        .find(|span| span.slang_start <= target && target <= span.slang_end)
        .expect("a record");
    assert_eq!(
        (usize::from(innermost.file), innermost.rust_line),
        (shared, line)
    );
    let text: Vec<String> = kernel
        .slang_source
        .split('\n')
        .enumerate()
        .map(|(index, text)| {
            if index + 1 == target as usize {
                format!("{text} @@")
            } else {
                text.to_owned()
            }
        })
        .collect();
    let edited = kernel.with_slang_source(Box::leak(text.join("\n").into_boxed_str()));
    let error = gust::slang::compile_wgsl(&edited).expect_err("the edited text must not compile");
    let message = format!("{error}");
    let expected = format!("originating Rust source: {SHARED_FILE}:{line}");
    assert!(
        message.contains(&expected),
        "expected `{expected}` in:\n{message}"
    );
}

/// The `lib` and its importer in this file: the body is of one file (no table over several files), and no record lies
/// outside the importer's text and the `lib` module's own text. In particular no record is made at the line of the `lib`
/// attribute, which is where the importer's call-site span points: without the skip of call-site spans in the line
/// table, the statements GUST builds for the kernel would each open a record there.
#[test]
fn r4_a_lib_and_its_importer_in_one_file_make_no_record_at_the_lib_attribute() {
    let descriptor = &same_file::user::double_all::DESCRIPTOR;
    // A body of one file has no table over several files: its records are the descriptor's own (`source.lines`).
    assert!(descriptor.source_files().files.is_empty());
    assert_eq!(descriptor.source.file, OWN_FILE);
    let attribute = line_starting("#[gpu_module(lib)]", OWN_SOURCE);
    let (importer_first, importer_last) = own_text_range("pub mod user {");
    let (lib_first, lib_last) = own_text_range("pub mod common {");
    assert!(
        lib_first > attribute && lib_last < importer_first,
        "the lib module is the text between its attribute and the importer"
    );
    let lines: Vec<u32> = descriptor
        .source
        .lines
        .iter()
        .map(|span| span.rust_line)
        .collect();
    assert!(
        lines
            .iter()
            .any(|line| (lib_first..=lib_last).contains(line)),
        "the shared helper's own lines are recorded: {lines:?}"
    );
    assert!(
        lines
            .iter()
            .any(|line| (importer_first..=importer_last).contains(line)),
        "the importer's own lines are recorded: {lines:?}"
    );
    for line in &lines {
        assert!(
            (lib_first..=lib_last).contains(line)
                || (importer_first..=importer_last).contains(line),
            "a record at line {line}, outside the lib's text {lib_first}..={lib_last} and the importer's \
             {importer_first}..={importer_last} (the lib attribute is line {attribute})"
        );
    }
    assert!(
        !lines.contains(&attribute),
        "a record at the lib attribute's line {attribute}"
    );
}

#[test]
fn a_lib_and_its_importer_in_one_file_dispatch_equals_the_host_reference() {
    let device = device("share same file");
    let input: Vec<f32> = (0..130).map(|k| k as f32 * 0.5 - 7.0).collect();
    let buffer = device.create_typed_buffer("values", &input, GpuBufferAccess::ReadWrite);
    device
        .dispatch_buffers(
            &same_file::user::double_all::DESCRIPTOR,
            input.len() as u32,
            &[BufferBinding::read_write(&buffer)],
        )
        .expect("same-file dispatch");
    let expected: Vec<f32> = input.iter().map(|v| same_file::common::twice(*v)).collect();
    assert_eq!(device.read_typed_buffer(&buffer).unwrap(), expected);
}

/// S1 of the 2a review: a `Uniform<T>` of a struct of the shared module is built with the lib's own `new`, has the
/// constant-buffer layout (16 bytes, padding included), and is read by the importer's kernel on the GPU.
#[test]
fn a_uniform_of_a_shared_pad_struct_is_read_by_the_importers_kernel() {
    use gust::Run;
    use shared_uniform::{params::Gain, scale};
    let device = device("share uniform");
    assert_eq!(std::mem::size_of::<Gain>(), 16);
    let input: Vec<f32> = (0..130).map(|k| k as f32 * 0.5 - 7.0).collect();
    let buffer = device.create_typed_buffer("values", &input, GpuBufferAccess::ReadWrite);
    let uniform = device
        .create_uniform("gain", &Gain::new(2.0, 0.5))
        .expect("a uniform of the shared struct");
    device
        .dispatch_call(&scale::scale_all::call(
            input.len() as u32,
            &uniform,
            &buffer,
        ))
        .expect("uniform dispatch");
    let expected: Vec<f32> = input
        .iter()
        .map(|v| shared_uniform::params::affine(*v, 2.0, 0.5))
        .collect();
    assert_eq!(device.read_typed_buffer(&buffer).unwrap(), expected);
}

/// A `#[pad]` struct nested in a `#[pad]` struct of a lib, as an importer's uniform: the nested offsets (16 and 32) hold
/// on the GPU, and every field reads back as the host wrote it.
#[test]
fn a_nested_shared_pad_uniform_is_read_field_by_field_by_the_importers_kernel() {
    use gust::Run;
    use gust::math::Vec2;
    use shared_uniform::{
        params::{Inner, Outer},
        scale,
    };
    let device = device("share nested uniform");
    assert_eq!(std::mem::size_of::<Outer>(), 48);
    let outer = Outer::new(1.0, Inner::new(2.0, 3.0, 4.0, 5.0), Vec2::new(6.0, 7.0));
    let uniform = device
        .create_uniform("outer", &outer)
        .expect("a uniform of the nested shared struct");
    let out = device.create_typed_buffer("out", &[f32::NAN; 7], GpuBufferAccess::ReadWrite);
    device
        .dispatch_call(&scale::read_outer::call(7, &uniform, &out))
        .expect("nested uniform dispatch");
    assert_eq!(
        device.read_typed_buffer(&out).unwrap(),
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    );
}

/// A scatter store, a barrier kernel and a `gpu_assert!` kernel in one importer, each started through the typed host
/// call, over the shared type and helpers.
#[test]
fn hygiene_scatter_barrier_assert_and_the_typed_host_call_equal_the_host_references() {
    let device = device("share hygiene");
    let input = agents();
    let count = input.len();
    let read = |label: &str, values: &[Agent]| {
        device.create_typed_buffer(label, values, GpuBufferAccess::ReadOnly)
    };

    // Scatter: `dst` is a permutation of 0..130 (37 is coprime with 130).
    let dst: Vec<u32> = (0..count as u32).map(|k| (k * 37) % count as u32).collect();
    let dst_buffer = device.create_typed_buffer("dst", &dst, GpuBufferAccess::ReadOnly);
    let src = read("src", &input);
    let zero = || -> Vec<Agent> { (0..count).map(|_| Agent { pos: 0.0, vel: 0.0 }).collect() };
    let out = device.create_typed_buffer("scattered", &zero(), GpuBufferAccess::ReadWrite);
    hyg::checks::scatter::dispatch(&device, count as u32, &dst_buffer, &src, &out)
        .expect("scatter");
    let mut expected = zero();
    for (k, agent) in input.iter().enumerate() {
        expected[dst[k] as usize] = Agent {
            pos: lib::advance(agent.pos, agent.vel, 1.0),
            vel: agent.vel,
        };
    }
    assert_eq!(device.read_typed_buffer(&out).unwrap(), expected);

    // Barrier: the energy of each group of 64, summed as the kernel's tree does (every value and every partial sum is
    // a multiple of 2^-7 below 2^12, exact in f32, so the order would not even matter).
    let groups = count.div_ceil(64);
    let partial = device.create_typed_buffer(
        "partial",
        &vec![-1.0f32; groups],
        GpuBufferAccess::ReadWrite,
    );
    let agents_buffer = read("agents", &input);
    hyg::checks::block_energy::dispatch(
        &device,
        count as u32,
        &agents_buffer,
        Independent(&partial),
    )
    .expect("block energy");
    let expected: Vec<f32> = input
        .chunks(64)
        .map(|chunk| {
            let mut scratch = [0.0f32; 64];
            for (cell, agent) in scratch.iter_mut().zip(chunk) {
                *cell = lib::kinetic(Agent {
                    pos: agent.pos,
                    vel: agent.vel,
                });
            }
            for round in 0..6 {
                let stride = 32usize >> round;
                for cell in 0..stride {
                    scratch[cell] += scratch[cell + stride];
                }
            }
            scratch[0]
        })
        .collect();
    assert_eq!(device.read_typed_buffer(&partial).unwrap(), expected);

    // Assert: the kernel runs to the end (the switch is off in this build, so the assert emits nothing).
    let checked =
        device.create_typed_buffer("checked", &vec![0.0f32; count], GpuBufferAccess::ReadWrite);
    hyg::checks::checked::dispatch(&device, count as u32, &agents_buffer, &checked)
        .expect("checked");
    let expected: Vec<f32> = input
        .iter()
        .map(|agent| lib::clamp_speed(agent.vel) + lib::MAX_SPEED)
        .collect();
    assert_eq!(device.read_typed_buffer(&checked).unwrap(), expected);
}
