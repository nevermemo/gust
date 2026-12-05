//! The host cost of recording a frame on the raw tier (m14.hostcost).
//!
//! For frames of 1, 4, 16 and 64 dispatches of small kernels (one to four storage bindings), over a rotating window
//! of a 16-buffer pool; neighbouring dispatches run different kernels, so the reuse of the previous dispatch's bind
//! group never applies. The wall time on the host of
//!
//! - `raw`: a hand-written wgpu pass of dispatches with the same bindings and workgroup size (pipelines and bind
//!   groups made once), the floor;
//! - `encode_batch`: `HeadlessDevice::encode_batch` into the caller's encoder;
//! - `encode_prepared`: `HeadlessDevice::encode_prepared` of a batch prepared once.
//!
//! Each timed span is the recording call alone (a pass opened and closed for `raw`); the encoder is made before it
//! and finished, submitted and waited for after it, outside the clock, so the device is idle at the start of every
//! call. A second table times the whole host side of a submission (encoder creation, recording, `finish`,
//! `queue.submit`, wait excluded): hand-written, `submit_batch` (its preparation included) and `submit_prepared`.
//! `dispatch_batch` is `submit_batch` plus a wait, so its host cost without the wait is the `submit_batch` row.
//! The three variants of a group run in a start order that rotates every iteration, so none always has the same
//! slot after the same neighbour.
//!
//! The floor builds its pipelines and bind groups once, before the clock, so it is the cost of recording alone. The
//! difference of `encode_batch` over it is therefore mostly the validation, the bind groups and their labels that
//! `encode_batch` makes on every call and a hand-written frame that rebinds nothing does not; `encode_prepared`
//! makes none of them. The bind groups made per call are freed later, when the device is polled (inside the wait,
//! outside the clock), so that cost is in neither table.
//!
//! Run it in release mode on the adapter to be measured, with the development profile (a plain release build refuses
//! the run-time Slang bridge these hand-written kernels need; the code is still optimised):
//!
//! ```text
//! GUST_PROFILE=dev cargo run --release -p gust-compute-wgpu --example hostcost
//! GUST_PROFILE=dev cargo run --release -p gust-compute-wgpu --example hostcost -- 50
//! ```
//!
//! The optional argument is the number of measured calls per point (default 1000; a fifth as many more are made first
//! and dropped as warm-up). A small one is a smoke run that takes seconds and whose medians mean little.
//!
//! These are host times on one machine and one adapter, so they depend on that machine's CPU as much as on the
//! adapter. Run it with nothing else using the machine. It is a measurement to read, not a test, and no number from
//! it is pinned anywhere. Output is plain text for a person to read; nothing parses it.

// A native measurement binary: the host clock is the point of it.
#![allow(clippy::disallowed_methods)]

use std::process::exit;
use std::time::Instant;

use gust::{
    Access, GpuPod, KernelDescriptor, ParameterDescriptor, ParameterKind, ResourceBinding,
    ResourceLayout,
};
use gust_wgpu::{BufferBinding, BufferDispatch, GpuBuffer, GpuBufferAccess, HeadlessDevice, wgpu};

/// Calls measured per point unless the command line says otherwise; a fifth as many more are made first and dropped.
const DEFAULT_CALLS: usize = 1000;
/// Elements per buffer: small, so the kernels are not the point.
const ELEMENTS: u32 = 256;
/// Buffers in the pool the dispatches bind over.
const POOL: usize = 16;
const FRAMES: [usize; 4] = [1, 4, 16, 64];
/// The label of the pass `encode_batch` records, given to the floor's pass too.
const PASS_LABEL: &str = "GUST typed batched pass";

const fn storage(name: &'static str, access: Access, binding: u32) -> ParameterDescriptor {
    ParameterDescriptor {
        name,
        rust_type: "uint",
        kind: ParameterKind::Storage,
        access,
        resource_layout: Some(ResourceLayout::storage_v1(<u32 as GpuPod>::LAYOUT)),
        binding: Some(ResourceBinding { group: 0, binding }),
    }
}

static K1: KernelDescriptor = KernelDescriptor::new(
    "hostcost",
    "k1",
    "hostcost_k1",
    [64, 1, 1],
    &[storage("dst", Access::ReadWrite, 0)],
    r#"
[[vk::binding(0, 0)]] RWStructuredBuffer<uint> dst;
[shader("compute")] [numthreads(64, 1, 1)]
void hostcost_k1(uint3 id : SV_DispatchThreadID)
{
    uint n; uint stride; dst.GetDimensions(n, stride);
    if (id.x < n) { dst[id.x] = id.x; }
}
"#,
);

static K2: KernelDescriptor = KernelDescriptor::new(
    "hostcost",
    "k2",
    "hostcost_k2",
    [64, 1, 1],
    &[
        storage("a", Access::ReadOnly, 0),
        storage("dst", Access::ReadWrite, 1),
    ],
    r#"
[[vk::binding(0, 0)]] StructuredBuffer<uint> a;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> dst;
[shader("compute")] [numthreads(64, 1, 1)]
void hostcost_k2(uint3 id : SV_DispatchThreadID)
{
    uint n; uint stride; dst.GetDimensions(n, stride);
    if (id.x < n) { dst[id.x] = a[id.x] + 1u; }
}
"#,
);

static K3: KernelDescriptor = KernelDescriptor::new(
    "hostcost",
    "k3",
    "hostcost_k3",
    [64, 1, 1],
    &[
        storage("a", Access::ReadOnly, 0),
        storage("b", Access::ReadOnly, 1),
        storage("dst", Access::ReadWrite, 2),
    ],
    r#"
[[vk::binding(0, 0)]] StructuredBuffer<uint> a;
[[vk::binding(1, 0)]] StructuredBuffer<uint> b;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> dst;
[shader("compute")] [numthreads(64, 1, 1)]
void hostcost_k3(uint3 id : SV_DispatchThreadID)
{
    uint n; uint stride; dst.GetDimensions(n, stride);
    if (id.x < n) { dst[id.x] = a[id.x] + b[id.x]; }
}
"#,
);

static K4: KernelDescriptor = KernelDescriptor::new(
    "hostcost",
    "k4",
    "hostcost_k4",
    [64, 1, 1],
    &[
        storage("a", Access::ReadOnly, 0),
        storage("b", Access::ReadOnly, 1),
        storage("c", Access::ReadOnly, 2),
        storage("dst", Access::ReadWrite, 3),
    ],
    r#"
[[vk::binding(0, 0)]] StructuredBuffer<uint> a;
[[vk::binding(1, 0)]] StructuredBuffer<uint> b;
[[vk::binding(2, 0)]] StructuredBuffer<uint> c;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> dst;
[shader("compute")] [numthreads(64, 1, 1)]
void hostcost_k4(uint3 id : SV_DispatchThreadID)
{
    uint n; uint stride; dst.GetDimensions(n, stride);
    if (id.x < n) { dst[id.x] = a[id.x] + b[id.x] + c[id.x]; }
}
"#,
);

/// The kernel of dispatch `i`: one to four bindings in turn.
fn kernel(i: usize) -> &'static KernelDescriptor {
    [&K1, &K2, &K3, &K4][i % 4]
}

/// The pool index of binding `j` of dispatch `i`: distinct inside a dispatch, rotating between dispatches.
fn pool_index(i: usize, j: usize) -> usize {
    (i * 3 + j) % POOL
}

/// A kernel with the same bindings and workgroup size as the Slang one of `count` bindings, in WGSL, the last binding
/// read-write.
fn wgsl(count: usize) -> String {
    let mut source = String::new();
    for binding in 0..count {
        let access = if binding + 1 == count {
            "read_write"
        } else {
            "read"
        };
        source.push_str(&format!(
            "@group(0) @binding({binding}) var<storage, {access}> b{binding}: array<u32>;\n"
        ));
    }
    let last = count - 1;
    let sum = (0..last)
        .map(|binding| format!("b{binding}[id.x]"))
        .chain(std::iter::once("id.x".to_owned()))
        .collect::<Vec<_>>()
        .join(" + ");
    source.push_str(&format!(
        "@compute @workgroup_size(64)\nfn main(@builtin(global_invocation_id) id: vec3<u32>) {{\n    if (id.x < arrayLength(&b{last})) {{ b{last}[id.x] = {sum}; }}\n}}\n"
    ));
    source
}

/// The hand-written floor: one pipeline per binding count, one bind group per dispatch, made once.
struct Raw {
    pipelines: Vec<wgpu::ComputePipeline>,
    groups: Vec<wgpu::BindGroup>,
}

impl Raw {
    fn new(device: &HeadlessDevice, pool: &[GpuBuffer<u32>], frame: usize) -> Self {
        let wgpu_device = device.wgpu_device();
        let mut layouts = Vec::new();
        let mut pipelines = Vec::new();
        for count in 1..=4usize {
            let module = wgpu_device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("raw hostcost"),
                source: wgpu::ShaderSource::Wgsl(wgsl(count).into()),
            });
            let entries: Vec<_> = (0..count)
                .map(|binding| wgpu::BindGroupLayoutEntry {
                    binding: binding as u32,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage {
                            read_only: binding + 1 != count,
                        },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                })
                .collect();
            let layout = wgpu_device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("raw hostcost layout"),
                entries: &entries,
            });
            let pipeline_layout =
                wgpu_device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("raw hostcost pipeline layout"),
                    bind_group_layouts: &[Some(&layout)],
                    immediate_size: 0,
                });
            pipelines.push(
                wgpu_device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("raw hostcost"),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                }),
            );
            layouts.push(layout);
        }
        let groups = (0..frame)
            .map(|i| {
                let count = i % 4 + 1;
                let entries: Vec<_> = (0..count)
                    .map(|j| wgpu::BindGroupEntry {
                        binding: j as u32,
                        resource: pool[pool_index(i, j)].as_wgpu_buffer().as_entire_binding(),
                    })
                    .collect();
                wgpu_device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("raw hostcost group"),
                    layout: &layouts[count - 1],
                    entries: &entries,
                })
            })
            .collect();
        Self { pipelines, groups }
    }

    /// One pass holding every dispatch, the way GUST records a batch of `grid` dispatches, with the same label.
    fn record(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(PASS_LABEL),
            timestamp_writes: None,
        });
        for (i, group) in self.groups.iter().enumerate() {
            pass.set_pipeline(&self.pipelines[i % 4]);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(ELEMENTS.div_ceil(64), 1, 1);
        }
    }
}

fn new_encoder(device: &HeadlessDevice) -> wgpu::CommandEncoder {
    device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default())
}

/// Finish and submit `encoder`, and wait for it: outside every clock.
fn drain(device: &HeadlessDevice, encoder: wgpu::CommandEncoder) {
    let index = device.wgpu_queue().submit([encoder.finish()]);
    wait(device, index);
}

fn wait(device: &HeadlessDevice, index: wgpu::SubmissionIndex) {
    device
        .wgpu_device()
        .poll(wgpu::PollType::Wait {
            submission_index: Some(index),
            timeout: None,
        })
        .expect("poll");
}

/// Microseconds since `started`.
fn micros(started: Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1e6
}

/// Print the usage line and leave with status 2.
fn usage() -> ! {
    eprintln!(
        "usage: hostcost [CALLS]\n  CALLS: measured calls per point, a positive integer (default {DEFAULT_CALLS})"
    );
    exit(2)
}

/// The number of measured calls per point: the one argument when given, else [`DEFAULT_CALLS`]. Anything else (a
/// second argument, `--help`, `0`, a word) prints the usage line and exits with status 2.
fn calls_from_args() -> usize {
    let mut args = std::env::args().skip(1);
    let Some(text) = args.next() else {
        return DEFAULT_CALLS;
    };
    if args.next().is_some() {
        usage();
    }
    match text.parse::<usize>() {
        Ok(calls) if calls > 0 => calls,
        _ => usage(),
    }
}

/// The median and the 95th percentile (nearest rank) of the samples after the first `warm_up`, in microseconds.
fn summary(samples: &[f64], warm_up: usize) -> (f64, f64) {
    let mut kept = samples[warm_up..].to_vec();
    kept.sort_by(f64::total_cmp);
    (
        kept[kept.len() / 2],
        kept[(kept.len() * 95).div_ceil(100) - 1],
    )
}

fn main() {
    let calls = calls_from_args();
    if cfg!(debug_assertions) {
        eprintln!(
            "warning: built with debug assertions; the times are not the optimised code's. Run with --release."
        );
    }
    let device = HeadlessDevice::new().expect("a Vulkan adapter is required");
    let info = device.adapter_info();
    println!("adapter: {} backend: {:?}", info.name, info.backend);
    let warm_up = calls.div_ceil(5);
    println!(
        "{calls} measured calls per point after {warm_up} warm-up calls; times in microseconds (median / p95)"
    );
    let values: Vec<u32> = (0..ELEMENTS).collect();
    let pool: Vec<GpuBuffer<u32>> = (0..POOL)
        .map(|_| device.create_typed_buffer("hostcost", &values, GpuBufferAccess::ReadWrite))
        .collect();

    let mut table = Vec::new();
    for frame in FRAMES {
        let bindings: Vec<Vec<BufferBinding<'_>>> = (0..frame)
            .map(|i| {
                let count = i % 4 + 1;
                (0..count)
                    .map(|j| {
                        let buffer = &pool[pool_index(i, j)];
                        if j + 1 == count {
                            BufferBinding::read_write(buffer)
                        } else {
                            BufferBinding::read_only(buffer)
                        }
                    })
                    .collect()
            })
            .collect();
        let dispatches: Vec<BufferDispatch<'_>> = (0..frame)
            .map(|i| BufferDispatch::new(kernel(i), ELEMENTS, &bindings[i]))
            .collect();
        let raw = Raw::new(&device, &pool, frame);
        let prepared = device.prepare_batch(&dispatches).expect("prepare_batch");

        // Compile every kernel once and run the frame once: the pipelines are cached before the first clock.
        device.dispatch_batch(&dispatches).expect("dispatch_batch");

        let (mut raw_t, mut batch_t, mut prepared_t) = (Vec::new(), Vec::new(), Vec::new());
        let (mut raw_s, mut batch_s, mut prepared_s) = (Vec::new(), Vec::new(), Vec::new());
        for iteration in 0..warm_up + calls {
            // The recording variants, in a start order that rotates with the iteration.
            for slot in 0..3 {
                match (iteration + slot) % 3 {
                    0 => {
                        let mut encoder = new_encoder(&device);
                        let started = Instant::now();
                        raw.record(&mut encoder);
                        raw_t.push(micros(started));
                        drain(&device, encoder);
                    }
                    1 => {
                        let mut encoder = new_encoder(&device);
                        let started = Instant::now();
                        let job = device
                            .encode_batch(&mut encoder, &dispatches)
                            .expect("encode_batch");
                        batch_t.push(micros(started));
                        // The job only stands for the submission of the caller's encoder; `drain` submits and waits
                        // for it itself, so the job is never made from an index.
                        drop(job);
                        drain(&device, encoder);
                    }
                    _ => {
                        let mut encoder = new_encoder(&device);
                        let started = Instant::now();
                        let job = device
                            .encode_prepared(&mut encoder, &prepared)
                            .expect("encode_prepared");
                        prepared_t.push(micros(started));
                        // As above: the job is not needed, `drain` waits for the submission.
                        drop(job);
                        drain(&device, encoder);
                    }
                }
            }
            // The whole host side of a submission, wait excluded, in a rotating start order too.
            for slot in 0..3 {
                match (iteration + slot) % 3 {
                    0 => {
                        let started = Instant::now();
                        let mut encoder = new_encoder(&device);
                        raw.record(&mut encoder);
                        let index = device.wgpu_queue().submit([encoder.finish()]);
                        raw_s.push(micros(started));
                        wait(&device, index);
                    }
                    1 => {
                        let started = Instant::now();
                        let job = device.submit_batch(&dispatches).expect("submit_batch");
                        batch_s.push(micros(started));
                        job.wait().expect("wait");
                    }
                    _ => {
                        let started = Instant::now();
                        let job = device.submit_prepared(&prepared).expect("submit_prepared");
                        prepared_s.push(micros(started));
                        job.wait().expect("wait");
                    }
                }
            }
        }
        let rows = [
            ("record raw wgpu (floor)", &raw_t),
            ("encode_batch", &batch_t),
            ("encode_prepared", &prepared_t),
            ("submit raw wgpu (floor)", &raw_s),
            ("submit_batch", &batch_s),
            ("submit_prepared", &prepared_s),
        ];
        println!("\nframe of {frame} dispatches:");
        let mut medians = Vec::new();
        for (name, samples) in rows {
            let (median, p95) = summary(samples, warm_up);
            println!("  {name:<26} {median:9.1} / {p95:9.1}");
            medians.push(median);
        }
        let per = frame as f64;
        for (name, variant, floor) in [
            ("encode_batch", 1, 0),
            ("encode_prepared", 2, 0),
            ("submit_batch", 4, 3),
            ("submit_prepared", 5, 3),
        ] {
            let over = medians[variant] - medians[floor];
            println!(
                "  {name:<15} over floor {over:9.1} per frame, {:7.2} per dispatch",
                over / per
            );
        }
        table.push((frame, medians));
    }

    println!("\nsummary, median microseconds per frame (over-floor per dispatch in brackets):");
    println!(
        "frame  record floor  encode_batch        encode_prepared     submit floor  submit_batch        submit_prepared"
    );
    for (frame, m) in table {
        let per = |variant: usize, floor: usize| (m[variant] - m[floor]) / frame as f64;
        println!(
            "{frame:5}  {:12.1}  {:7.1} ({:6.2})  {:7.1} ({:6.2})  {:12.1}  {:7.1} ({:6.2})  {:7.1} ({:6.2})",
            m[0],
            m[1],
            per(1, 0),
            m[2],
            per(2, 0),
            m[3],
            m[4],
            per(4, 3),
            m[5],
            per(5, 3)
        );
    }
}
