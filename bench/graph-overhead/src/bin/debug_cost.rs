//! What the debug buffer of `GUST_DEBUG=1` costs on a kernel shaped like an agent update (spike DS3).
//!
//! ```text
//! GUST_PROFILE=dev CARGO_PROFILE_RELEASE_DEBUG_ASSERTIONS=true cargo run --release \
//!     --manifest-path bench/Cargo.toml -p graph-overhead --bin debug_cost
//! ```
//!
//! Run it three times, once per build of the kernel module: `GUST_DEBUG` unset (today's build), `GUST_DEBUG=0` (the
//! switch explicitly off) and `GUST_DEBUG=1` (the switch on). The build is the one thing that differs, so every run
//! uses the same release profile with debug assertions on (a `GUST_DEBUG=1` kernel refuses a build without them).
//!
//! The module holds two kernels with one body and no `gpu_assert!`: `update` is checked by the automatic index and
//! zero-divisor checks of `GUST_DEBUG=1` (thirteen sites, m14.g3fault), `update_plain` says `debug = "off"`. With the
//! switch off the two are the same kernel; with it on, `update` is the debug kernel and `update_plain` is the same
//! kernel without the debug binding, measured in the same run as the reference. (The first version of this program, of
//! spike DS3, hand-wrote seven asserts in `update`; this body has six more accesses than that one, so its absolute times
//! are not comparable with DS3's, only the ratio of the two kernels of one run is.)
//!
//! Two clocks, apart:
//!
//! - kernel time: hardware timestamps around one compute pass of raw wgpu, built from the WGSL GUST compiles for the
//!   kernel with the kernel's own bindings (the debug buffer included), one dispatch or eight in the pass. A timed
//!   batch refuses a debug kernel (`Error::DebugPath`), so GUST's own timed path cannot be used for the debug arm.
//! - host time: the wall time of `submit_batch(..).wait()` plus taking the reports, through GUST, for the debug
//!   kernel and for the plain one. The difference of the two is what the debug buffer costs the host per call (lease,
//!   header write, copy, map, read and decode), and it is read at 256 elements so that the kernel is not the point. A
//!   second arm does the same through a prepared batch (`encode_prepared`, the caller's submission, a wait and the
//!   reports), printed as the "prepared" rows.
//!
//! The program asserts no time. It prints the adapter and the backend, and asserts that every output of the debug kernel equals
//! the plain kernel's, and that no assert fired in any run.

use std::sync::mpsc;
use std::time::{Duration, Instant};

use gust::{Access, KernelDescriptor};
use gust_wgpu::wgpu;
use gust_wgpu::{
    BufferBinding, BufferDispatch, GpuBuffer, GpuBufferAccess, HeadlessDevice, PreparedBatch,
};

#[gust::gpu_module]
mod agents {
    #[derive(Debug, PartialEq)]
    pub struct Agent {
        pub x: f32,
        pub y: f32,
        pub vx: f32,
        pub vy: f32,
        pub energy: f32,
        pub state: u32,
    }

    /// One agent update: nine indexed accesses (the neighbour's and six table reads through computed indices) and four
    /// divisions or remainders by a value that is not a literal, thirteen sites for the automatic checks of
    /// `GUST_DEBUG=1` (m14.g3fault), and a few dozen arithmetic operations. It has no `gpu_assert!`.
    #[kernel(workgroup_size(256, 1, 1))]
    pub fn update(
        id: SV_DispatchThreadID,
        input: StructuredBuffer<Agent>,
        cells: StructuredBuffer<u32>,
        mut out: RWStructuredBuffer<Agent>,
    ) {
        let i = id.x;
        if i < out.len() {
            let a = input[i];
            let m = cells.len();
            let j = (a.state ^ (i * 2654435761u32)) % m;
            let c1 = cells[j];
            let k = (j + c1 * 7u32 + 13u32) & (m - 1u32);
            let c2 = cells[k];
            let l = (k * 3u32 + c2) & (m - 1u32);
            let c3 = cells[l];
            let n = (l + c3 * 5u32 + 1u32) & (m - 1u32);
            let c4 = cells[n];
            let p = (n * 11u32 + c4) & (m - 1u32);
            let c5 = cells[p];
            let r = (p + c5 * 3u32 + i) & (m - 1u32);
            let c6 = cells[r];
            let b = input[(i + 1u32) % out.len()];
            let q = (a.state >> 3u32) / c2;
            let q2 = (b.state >> 5u32) / c6;
            let w = (q & 255u32) as f32 * 0.00390625;
            let ax = (w - 0.5) * 0.2 + c1 as f32 * 0.001;
            let ay = (0.5 - w) * 0.15 - c3 as f32 * 0.0005;
            let vx = (a.vx + ax * 0.016) * 0.999;
            let vy = (a.vy + ay * 0.016) * 0.999;
            let speed2 = vx * vx + vy * vy;
            let drag = 1.0 - speed2 * 0.01;
            let nvx = vx * drag;
            let nvy = vy * drag;
            let speed = speed2.sqrt();
            out[i] = Agent {
                x: a.x + nvx * 0.016,
                y: a.y + nvy * 0.016,
                vx: nvx,
                vy: nvy,
                energy: a.energy * 0.9995
                    + speed * 0.0005
                    + w * 0.001
                    + (q2 & 15u32) as f32 * 0.00001,
                state: (a.state * 1664525u32 + 1013904223u32) ^ (q << 5u32) ^ (c4 + c5),
            };
        }
    }

    /// The same body with `debug = "off"`: the reference without any check, with the switch on or off.
    #[kernel(workgroup_size(256, 1, 1), debug = "off")]
    pub fn update_plain(
        id: SV_DispatchThreadID,
        input: StructuredBuffer<Agent>,
        cells: StructuredBuffer<u32>,
        mut out: RWStructuredBuffer<Agent>,
    ) {
        let i = id.x;
        if i < out.len() {
            let a = input[i];
            let m = cells.len();
            let j = (a.state ^ (i * 2654435761u32)) % m;
            let c1 = cells[j];
            let k = (j + c1 * 7u32 + 13u32) & (m - 1u32);
            let c2 = cells[k];
            let l = (k * 3u32 + c2) & (m - 1u32);
            let c3 = cells[l];
            let n = (l + c3 * 5u32 + 1u32) & (m - 1u32);
            let c4 = cells[n];
            let p = (n * 11u32 + c4) & (m - 1u32);
            let c5 = cells[p];
            let r = (p + c5 * 3u32 + i) & (m - 1u32);
            let c6 = cells[r];
            let b = input[(i + 1u32) % out.len()];
            let q = (a.state >> 3u32) / c2;
            let q2 = (b.state >> 5u32) / c6;
            let w = (q & 255u32) as f32 * 0.00390625;
            let ax = (w - 0.5) * 0.2 + c1 as f32 * 0.001;
            let ay = (0.5 - w) * 0.15 - c3 as f32 * 0.0005;
            let vx = (a.vx + ax * 0.016) * 0.999;
            let vy = (a.vy + ay * 0.016) * 0.999;
            let speed2 = vx * vx + vy * vy;
            let drag = 1.0 - speed2 * 0.01;
            let nvx = vx * drag;
            let nvy = vy * drag;
            let speed = speed2.sqrt();
            out[i] = Agent {
                x: a.x + nvx * 0.016,
                y: a.y + nvy * 0.016,
                vx: nvx,
                vy: nvy,
                energy: a.energy * 0.9995
                    + speed * 0.0005
                    + w * 0.001
                    + (q2 & 15u32) as f32 * 0.00001,
                state: (a.state * 1664525u32 + 1013904223u32) ^ (q << 5u32) ^ (c4 + c5),
            };
        }
    }
}

use agents::Agent;

/// Element counts: 256 is the host-cost point, the other two are the kernel-time points.
const SIZES: [usize; 3] = [256, 1 << 16, 1 << 20];
/// The lookup table: a power of two, every entry between 1 and 97, so no assert can fire.
const CELLS: usize = 4096;
const WARM_UP: usize = 5;
const TIMED: usize = 20;
const REPEATS: usize = 3;
/// Dispatches of the batch arm.
const BATCH: usize = 8;
/// Untimed dispatches at the largest size before anything is measured, so the clocks have left idle.
const CLOCK_RAMP: usize = 300;

fn lcg(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *state
}

fn make_agents(count: usize) -> Vec<Agent> {
    let mut state = 12_345u32;
    let unit = |word: u32| (word >> 8) as f32 / 16_777_216.0;
    (0..count)
        .map(|_| {
            let (x, y) = (unit(lcg(&mut state)) * 100.0, unit(lcg(&mut state)) * 100.0);
            let (vx, vy) = (unit(lcg(&mut state)) - 0.5, unit(lcg(&mut state)) - 0.5);
            Agent {
                x,
                y,
                vx,
                vy,
                energy: 1.0,
                state: lcg(&mut state),
            }
        })
        .collect()
}

fn make_cells() -> Vec<u32> {
    let mut state = 777u32;
    (0..CELLS)
        .map(|_| 1 + (lcg(&mut state) >> 16) % 97)
        .collect()
}

fn fnv(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

// --- statistics ---

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let middle = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[middle]
    } else {
        (sorted[middle - 1] + sorted[middle]) / 2.0
    }
}

/// The nearest-rank 90th percentile.
fn p90(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[(sorted.len() * 9).div_ceil(10) - 1]
}

/// The samples of one arm, in microseconds, one vector per repeat.
struct Series(Vec<Vec<f64>>);

impl Series {
    fn repeat_medians(&self) -> Vec<f64> {
        self.0.iter().map(|repeat| median(repeat)).collect()
    }

    /// The median of the repeats' medians.
    fn median(&self) -> f64 {
        median(&self.repeat_medians())
    }

    /// The 90th percentile of all samples of all repeats.
    fn p90(&self) -> f64 {
        p90(&self.0.concat())
    }

    /// The smallest and the largest repeat median.
    fn spread(&self) -> (f64, f64) {
        let medians = self.repeat_medians();
        (
            medians.iter().copied().fold(f64::INFINITY, f64::min),
            medians.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        )
    }
}

/// Samples two arms in turns, `REPEATS` times: each repeat runs `WARM_UP` rounds of both, then `TIMED` rounds in which
/// the order of the two alternates.
fn paired(mut first: impl FnMut() -> f64, mut second: impl FnMut() -> f64) -> (Series, Series) {
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for _ in 0..REPEATS {
        for _ in 0..WARM_UP {
            first();
            second();
        }
        let (mut ra, mut rb) = (Vec::new(), Vec::new());
        for round in 0..TIMED {
            if round % 2 == 0 {
                ra.push(first());
                rb.push(second());
            } else {
                rb.push(second());
                ra.push(first());
            }
        }
        a.push(ra);
        b.push(rb);
    }
    (Series(a), Series(b))
}

fn line(label: &str, series: &Series) {
    let (low, high) = series.spread();
    println!(
        "{label:<40} median {:>10.2} us   p90 {:>10.2} us   repeat medians {low:.2} .. {high:.2}",
        series.median(),
        series.p90()
    );
}

// --- raw wgpu, for the kernel time ---

struct Stamps {
    query: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
    period: f64,
}

impl Stamps {
    fn new(device: &HeadlessDevice) -> Option<Self> {
        if !device.supports_gpu_timestamps() {
            return None;
        }
        let gpu = device.wgpu_device();
        Some(Self {
            query: gpu.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("ds3 stamps"),
                ty: wgpu::QueryType::Timestamp,
                count: 2,
            }),
            resolve: gpu.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ds3 resolve"),
                size: 16,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            readback: gpu.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ds3 readback"),
                size: 16,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            period: f64::from(device.wgpu_queue().get_timestamp_period()),
        })
    }
}

/// A raw wgpu pipeline and bind group of one kernel, built from the WGSL GUST compiles for it.
struct RawKernel {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    groups: u32,
}

fn raw_kernel(
    device: &HeadlessDevice,
    kernel: &KernelDescriptor,
    buffers: &[&wgpu::Buffer],
    invocations: u32,
) -> RawKernel {
    let compiled =
        gust::reflect::compile_reflected(kernel, gust::slang::Target::Wgsl).expect("compile");
    let wgsl = std::str::from_utf8(&compiled.artifact)
        .expect("utf-8 WGSL")
        .to_owned();
    let gpu = device.wgpu_device();
    let params: Vec<_> = kernel
        .parameters
        .iter()
        .filter(|parameter| parameter.binding.is_some())
        .collect();
    assert_eq!(params.len(), buffers.len(), "one buffer per binding");
    let layout_entries: Vec<wgpu::BindGroupLayoutEntry> = params
        .iter()
        .map(|parameter| wgpu::BindGroupLayoutEntry {
            binding: parameter.binding.unwrap().binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage {
                    read_only: parameter.access == Access::ReadOnly,
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        })
        .collect();
    let bind_group_layout = gpu.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ds3 layout"),
        entries: &layout_entries,
    });
    let pipeline_layout = gpu.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("ds3 pipeline layout"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });
    let module = gpu.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ds3 shader"),
        source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Owned(wgsl)),
    });
    let pipeline = gpu.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("ds3 pipeline"),
        layout: Some(&pipeline_layout),
        module: &module,
        entry_point: Some(kernel.entry_point),
        compilation_options: Default::default(),
        cache: None,
    });
    let entries: Vec<wgpu::BindGroupEntry> = params
        .iter()
        .zip(buffers)
        .map(|(parameter, buffer)| wgpu::BindGroupEntry {
            binding: parameter.binding.unwrap().binding,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    let bind_group = gpu.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ds3 bind group"),
        layout: &bind_group_layout,
        entries: &entries,
    });
    RawKernel {
        pipeline,
        bind_group,
        groups: invocations.div_ceil(kernel.workgroup_size[0]),
    }
}

/// One submission of `dispatches` dispatches of `kernel` in one compute pass, and its time in microseconds: the
/// hardware timestamps from the start of the pass to its end, or the host wall time of the submission and its wait
/// when the device has no timestamp queries.
fn run_raw(
    device: &HeadlessDevice,
    stamps: Option<&Stamps>,
    kernel: &RawKernel,
    dispatches: usize,
) -> f64 {
    let started = Instant::now();
    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("ds3 pass"),
            timestamp_writes: stamps.map(|stamps| wgpu::ComputePassTimestampWrites {
                query_set: &stamps.query,
                beginning_of_pass_write_index: Some(0),
                end_of_pass_write_index: Some(1),
            }),
        });
        pass.set_pipeline(&kernel.pipeline);
        pass.set_bind_group(0, &kernel.bind_group, &[]);
        for _ in 0..dispatches {
            pass.dispatch_workgroups(kernel.groups, 1, 1);
        }
    }
    if let Some(stamps) = stamps {
        encoder.resolve_query_set(&stamps.query, 0..2, &stamps.resolve, 0);
        encoder.copy_buffer_to_buffer(&stamps.resolve, 0, &stamps.readback, 0, 16);
    }
    let submission = device.wgpu_queue().submit([encoder.finish()]);
    let Some(stamps) = stamps else {
        wait_raw(device, submission);
        return started.elapsed().as_secs_f64() * 1e6;
    };
    let (sender, receiver) = mpsc::channel();
    stamps
        .readback
        .map_async(wgpu::MapMode::Read, .., move |result| {
            let _ = sender.send(result.map_err(|error| error.to_string()));
        });
    wait_raw(device, submission);
    receiver
        .recv_timeout(Duration::from_secs(30))
        .expect("the timestamp mapping completes")
        .expect("the timestamp mapping succeeds");
    let view = stamps.readback.get_mapped_range(..).expect("mapped range");
    let begin = u64::from_ne_bytes(view[0..8].try_into().expect("eight bytes"));
    let end = u64::from_ne_bytes(view[8..16].try_into().expect("eight bytes"));
    drop(view);
    stamps.readback.unmap();
    end.wrapping_sub(begin) as f64 * stamps.period / 1e3
}

fn wait_raw(device: &HeadlessDevice, submission: wgpu::SubmissionIndex) {
    device
        .wgpu_device()
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: None,
        })
        .expect("poll");
}

// --- the rig of one size ---

struct Rig {
    n: usize,
    input: GpuBuffer<Agent>,
    cells: GpuBuffer<u32>,
    out_debug: GpuBuffer<Agent>,
    out_plain: GpuBuffer<Agent>,
    /// The debug buffer of the raw runs of the debug kernel (the GUST runs lease their own).
    debug: GpuBuffer<u32>,
}

impl Rig {
    fn new(device: &HeadlessDevice, n: usize) -> Self {
        let agents = make_agents(n);
        Self {
            n,
            input: device.create_typed_buffer("ds3 input", &agents, GpuBufferAccess::ReadOnly),
            cells: device.create_typed_buffer(
                "ds3 cells",
                &make_cells(),
                GpuBufferAccess::ReadOnly,
            ),
            out_debug: device.create_typed_buffer(
                "ds3 out debug",
                &agents,
                GpuBufferAccess::ReadWrite,
            ),
            out_plain: device.create_typed_buffer(
                "ds3 out plain",
                &agents,
                GpuBufferAccess::ReadWrite,
            ),
            debug: device.create_typed_buffer(
                "ds3 raw debug",
                &gust::debug::initial_words(),
                GpuBufferAccess::ReadWrite,
            ),
        }
    }

    fn raw_debug(&self, device: &HeadlessDevice, debug_build: bool) -> RawKernel {
        let mut buffers = vec![
            self.input.as_wgpu_buffer(),
            self.cells.as_wgpu_buffer(),
            self.out_debug.as_wgpu_buffer(),
        ];
        if debug_build {
            buffers.push(self.debug.as_wgpu_buffer());
        }
        raw_kernel(device, &agents::update::DESCRIPTOR, &buffers, self.n as u32)
    }

    fn raw_plain(&self, device: &HeadlessDevice) -> RawKernel {
        raw_kernel(
            device,
            &agents::update_plain::DESCRIPTOR,
            &[
                self.input.as_wgpu_buffer(),
                self.cells.as_wgpu_buffer(),
                self.out_plain.as_wgpu_buffer(),
            ],
            self.n as u32,
        )
    }
}

/// The wall time of one GUST batch and the taking of its reports, in microseconds. The reports are checked outside the
/// clock: one clean report per dispatch of a debug kernel, none for a plain one.
fn gust_wall(
    device: &HeadlessDevice,
    dispatches: &[BufferDispatch<'_>],
    debug_kernel: bool,
) -> f64 {
    let started = Instant::now();
    device
        .submit_batch(dispatches)
        .expect("batch")
        .wait()
        .expect("wait");
    let reports = device.take_debug_reports();
    let microseconds = started.elapsed().as_secs_f64() * 1e6;
    if debug_kernel {
        assert_eq!(reports.len(), dispatches.len(), "one report per dispatch");
        assert!(
            reports.iter().all(gust::debug::DebugReport::is_clean),
            "an assert fired: {reports:?}"
        );
    } else {
        assert!(reports.is_empty(), "a plain kernel reports nothing");
    }
    microseconds
}

/// The wall time of one frame of a prepared batch in microseconds: `encode_prepared` into an encoder of its own, the
/// queue submission, and the job's `wait` (which reads the debug buffers of a debug batch), with the taking of the
/// reports. The reports are checked outside the clock as in [`gust_wall`].
fn prepared_wall(device: &HeadlessDevice, batch: &PreparedBatch, debug_kernel: bool) -> f64 {
    let started = Instant::now();
    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let job = device.encode_prepared(&mut encoder, batch).expect("encode");
    let index = device.wgpu_queue().submit([encoder.finish()]);
    job.submitted(&index).wait().expect("wait");
    let reports = device.take_debug_reports();
    let microseconds = started.elapsed().as_secs_f64() * 1e6;
    if debug_kernel {
        assert!(!reports.is_empty(), "a report per debug dispatch");
        assert!(
            reports.iter().all(gust::debug::DebugReport::is_clean),
            "an assert fired: {reports:?}"
        );
    } else {
        assert!(reports.is_empty(), "a plain kernel reports nothing");
    }
    microseconds
}

/// The stages of one batch of one dispatch through `encode_batch`, in microseconds: encode (lease, header write,
/// recording), submit (queue submit and `submitted`, which only makes the job), the raw wait for the submission, and
/// the job's `wait` after it (map, poll and decode for a debug kernel). The reports are checked outside the clock.
fn staged_wall(
    device: &HeadlessDevice,
    dispatch: BufferDispatch<'_>,
    debug_kernel: bool,
) -> [f64; 4] {
    let started = Instant::now();
    let mut encoder = device
        .wgpu_device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let job = device
        .encode_batch(&mut encoder, &[dispatch])
        .expect("encode");
    let encoded = Instant::now();
    let index = device.wgpu_queue().submit([encoder.finish()]);
    let job = job.submitted(&index);
    let submitted = Instant::now();
    wait_raw(device, index);
    let waited = Instant::now();
    job.wait().expect("wait");
    let done = Instant::now();
    let reports = device.take_debug_reports();
    assert_eq!(reports.len(), usize::from(debug_kernel));
    assert!(reports.iter().all(gust::debug::DebugReport::is_clean));
    let span = |from: Instant, to: Instant| to.duration_since(from).as_secs_f64() * 1e6;
    [
        span(started, encoded),
        span(encoded, submitted),
        span(submitted, waited),
        span(waited, done),
    ]
}

fn median_of(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// Prints the median of each stage of a batch of one, debug kernel against plain kernel, over the same sampling as
/// the wall rows (warm-up, then timed rounds of the three repeats pooled; the two arms alternate in order).
fn staged_rows(
    device: &HeadlessDevice,
    n: usize,
    debug: BufferDispatch<'_>,
    plain: BufferDispatch<'_>,
    debug_kernel: bool,
) {
    let mut stages = [Vec::new(), Vec::new()];
    for round in 0..WARM_UP + TIMED * REPEATS {
        let order = if round % 2 == 0 { [0, 1] } else { [1, 0] };
        for arm in order {
            let sample = if arm == 0 {
                staged_wall(device, debug, debug_kernel)
            } else {
                staged_wall(device, plain, false)
            };
            if round >= WARM_UP {
                stages[arm].push(sample);
            }
        }
    }
    let names = ["encode", "submit", "raw wait", "job wait"];
    let mut total = [0.0; 2];
    for (stage, name) in names.iter().enumerate() {
        let medians: Vec<f64> = stages
            .iter()
            .map(|samples| {
                median_of(
                    &mut samples
                        .iter()
                        .map(|sample| sample[stage])
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        total[0] += medians[0];
        total[1] += medians[1];
        println!(
            "stage n={n} batch of 1, {name:<8}: update {:8.2} us, update_plain {:8.2} us, difference {:8.2} us",
            medians[0],
            medians[1],
            medians[0] - medians[1]
        );
    }
    println!(
        "stage n={n} batch of 1, sum of stage medians: update {:.2} us, update_plain {:.2} us, difference {:.2} us",
        total[0],
        total[1],
        total[0] - total[1]
    );
}

fn main() {
    let device = HeadlessDevice::new().expect("an adapter");
    let info = device.adapter_info();
    println!(
        "adapter: {} ({:?}, {:?}); driver {} {}",
        info.name, info.backend, info.device_type, info.driver, info.driver_info
    );
    let debug_build = agents::update::DESCRIPTOR.debug.is_some();
    println!(
        "build: GUST_DEBUG={:?} at compile time, debug kernel {}, debug_assertions {}, release profile",
        option_env!("GUST_DEBUG"),
        debug_build,
        cfg!(debug_assertions)
    );
    assert!(agents::update_plain::DESCRIPTOR.debug.is_none());
    println!(
        "automatic check sites in update: {}",
        agents::update::DESCRIPTOR
            .debug
            .map_or(0, |facts| facts.sites.len())
    );
    let renamed = agents::update_plain::DESCRIPTOR.slang_source.replace(
        agents::update_plain::DESCRIPTOR.entry_point,
        agents::update::DESCRIPTOR.entry_point,
    );
    println!(
        "slang text: update {:016x} ({} bytes, {} parameters), update_plain {:016x}, same text but for the debug additions: {}",
        fnv(agents::update::DESCRIPTOR.slang_source),
        agents::update::DESCRIPTOR.slang_source.len(),
        agents::update::DESCRIPTOR.parameters.len(),
        fnv(agents::update_plain::DESCRIPTOR.slang_source),
        renamed == agents::update::DESCRIPTOR.slang_source
    );
    let stamps = Stamps::new(&device);
    println!(
        "kernel time: {}; {WARM_UP} warm-up and {TIMED} timed rounds, {REPEATS} repeats, the two arms of a pair in alternating order; batch arm = {BATCH} dispatches",
        if stamps.is_some() {
            "hardware timestamps around one raw compute pass"
        } else {
            "host wall time of a raw submission and its wait (no timestamp queries)"
        }
    );

    let rigs: Vec<Rig> = SIZES.iter().map(|&n| Rig::new(&device, n)).collect();

    // The clocks leave idle (extra to the protocol: declared in the note).
    {
        let rig = rigs.last().expect("a rig");
        let plain = rig.raw_plain(&device);
        for _ in 0..CLOCK_RAMP {
            run_raw(&device, stamps.as_ref(), &plain, 1);
        }
    }

    for rig in &rigs {
        let n = rig.n;
        let raw_plain = rig.raw_plain(&device);
        let raw_debug = rig.raw_debug(&device, debug_build);

        // Exactness: the debug kernel's output is the plain kernel's, through GUST and through raw wgpu, and nothing fired.
        let bind_debug = [
            BufferBinding::read_only(&rig.input),
            BufferBinding::read_only(&rig.cells).independent_length(),
            BufferBinding::read_write(&rig.out_debug),
        ];
        let bind_plain = [
            BufferBinding::read_only(&rig.input),
            BufferBinding::read_only(&rig.cells).independent_length(),
            BufferBinding::read_write(&rig.out_plain),
        ];
        let one_debug = BufferDispatch::new(&agents::update::DESCRIPTOR, n as u32, &bind_debug);
        let one_plain =
            BufferDispatch::new(&agents::update_plain::DESCRIPTOR, n as u32, &bind_plain);
        gust_wall(&device, &[one_debug], debug_build);
        gust_wall(&device, &[one_plain], false);
        let through_gust_debug = device.read_typed_buffer(&rig.out_debug).expect("read");
        let through_gust_plain = device.read_typed_buffer(&rig.out_plain).expect("read");
        assert!(
            through_gust_debug == through_gust_plain,
            "n = {n}: GUST outputs differ"
        );
        assert!(
            through_gust_plain != make_agents(n),
            "n = {n}: the kernel changed nothing"
        );
        run_raw(&device, stamps.as_ref(), &raw_debug, 1);
        run_raw(&device, stamps.as_ref(), &raw_plain, 1);
        assert!(
            device.read_typed_buffer(&rig.out_debug).expect("read") == through_gust_plain,
            "n = {n}: raw debug output differs"
        );
        assert!(
            device.read_typed_buffer(&rig.out_plain).expect("read") == through_gust_plain,
            "n = {n}: raw plain output differs"
        );
        if debug_build {
            let words = device.read_typed_buffer(&rig.debug).expect("read");
            let report = gust::debug::decode(
                "raw debug",
                agents::update::DESCRIPTOR
                    .debug
                    .expect("a debug build carries its debug facts"),
                &words,
            )
            .expect("the raw debug buffer decodes");
            assert!(
                report.is_clean(),
                "n = {n}: the raw debug buffer shows a fault"
            );
        }
        println!(
            "\nn = {n}: outputs of both kernels equal through GUST and raw wgpu; no assert fired"
        );

        // Kernel time, one dispatch and a batch of eight in one pass.
        for &(dispatches, label) in &[(1, "1 dispatch"), (BATCH, "8 dispatches")] {
            let (debug, plain) = paired(
                || run_raw(&device, stamps.as_ref(), &raw_debug, dispatches),
                || run_raw(&device, stamps.as_ref(), &raw_plain, dispatches),
            );
            line(&format!("kernel n={n} {label}, update"), &debug);
            line(&format!("kernel n={n} {label}, update_plain"), &plain);
            println!(
                "    ratio update / update_plain (medians) {:.3}",
                debug.median() / plain.median()
            );
        }

        // Host time through GUST, a batch of one and of eight.
        let eight_debug = [one_debug; BATCH];
        let eight_plain = [one_plain; BATCH];
        for (dispatches, label) in [(1usize, "batch of 1"), (BATCH, "batch of 8")] {
            let (debug_dispatches, plain_dispatches): (
                &[BufferDispatch<'_>],
                &[BufferDispatch<'_>],
            ) = if dispatches == 1 {
                (&eight_debug[..1], &eight_plain[..1])
            } else {
                (&eight_debug, &eight_plain)
            };
            let (debug, plain) = paired(
                || gust_wall(&device, debug_dispatches, debug_build),
                || gust_wall(&device, plain_dispatches, false),
            );
            line(&format!("wall n={n} {label}, update"), &debug);
            line(&format!("wall n={n} {label}, update_plain"), &plain);
            let per_dispatch = (debug.median() - plain.median()) / dispatches as f64;
            println!(
                "    update minus update_plain (medians) {:.2} us per call, {per_dispatch:.2} us per dispatch",
                debug.median() - plain.median()
            );

            // The same batch prepared once (m14.prepdbg): encode_prepared, the caller's submission and the job's wait.
            let prepared_debug = device.prepare_batch(debug_dispatches).expect("prepare");
            let prepared_plain = device.prepare_batch(plain_dispatches).expect("prepare");
            let (debug, plain) = paired(
                || prepared_wall(&device, &prepared_debug, debug_build),
                || prepared_wall(&device, &prepared_plain, false),
            );
            line(&format!("prepared n={n} {label}, update"), &debug);
            line(&format!("prepared n={n} {label}, update_plain"), &plain);
            let per_dispatch = (debug.median() - plain.median()) / dispatches as f64;
            println!(
                "    prepared update minus update_plain (medians) {:.2} us per call, {per_dispatch:.2} us per dispatch",
                debug.median() - plain.median()
            );
        }

        staged_rows(&device, n, one_debug, one_plain, debug_build);
    }
}
