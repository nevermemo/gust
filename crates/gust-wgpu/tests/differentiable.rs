//! `#[differentiable]` helpers (slice m15.adsupport, D345; provisional, D344), executed on the GPU.
//!
//! What the test shows: a helper marked `#[differentiable]` is emitted with `[Differentiable]` and its literal-range
//! loop with `[MaxIters(4)]`, slangc accepts that text for both targets (WGSL and SPIR-V), and a gradient taken from it
//! on the GPU agrees with `f64` finite differences within the tolerance derived below (D346: gradients have no CPU
//! twin; the host reference is the finite difference).
//!
//! What the test does not show, and what is scaffolding. The call form of a gradient (`diffPair`, `bwd_diff`, the
//! writes of the partials) is not yet expressible in Rust, so the kernel `grad` of this file is replaced, from the
//! `// @rust kernel:` line to the end, by a hand-written Slang kernel with the same entry point and bindings. That tail
//! is test scaffolding. Everything above it, the float helper table and the helper `loss`, is the emitted text with no
//! hand edit (the test asserts the cut point and keeps the prefix as the macro wrote it). The unedited kernel is run as
//! well: it writes the loss, which is compared with the CPU twin (`differentiable::loss` is an ordinary Rust function).
//!
//! A free `#[gpu_fn]` with `#[differentiable]` outside a module is not a form of this slice: the review of the slice
//! found that rustc refuses it (the attribute is not in scope there) with no GUST code; no test here runs that case.
//! Inside a module, a `#[gpu_fn]` is GUST-E0716 whatever else it carries (the macros test pins that).
//!
//! # Tolerances, derived before the first run
//!
//! The same derivation as the m15.autodiff spike (first order, `u = 2^-24`). Domain: weights in `[-1, 1)`, inputs in
//! `[-2, 2)`, `abs(z) <= 5`, the sigmoid `s` in `(0, 1)`, `s' <= 1/4`, `abs(out) <= 5`, `abs(r) <= 6`, every partial at
//! most 12 in magnitude. `exp` is within 13 ULP (relative 1.6e-6); `s` within 2.5e-6; `s'` within 1.6e-6 absolute; the
//! output within 1.6e-5, so `r` within 1.7e-5. Then `dL/db2 = 2 r` is within 3.4e-5, `dL/dv = 2 r s` within 6.4e-5,
//! `dL/dw = 2 r v s' x` within 5.5e-5. Worst case 6.7e-5, rounded up to [`TOL_GRADIENT`] = 1.0e-4, absolute. The
//! primal `L = r^2` is within `2 abs(r) * 1.7e-5 + 2.2e-6 = 2.1e-4` of the exact value, so the GPU against the `f32`
//! twin may differ by [`TOL_PRIMAL`] = 4.2e-4. The reference ([`finite_differences`], `f64`, central, `h = 1e-5`) has
//! a truncation error below 1e-9 and a rounding error below 1e-8: each of the two `f64` losses is about 36 at most
//! with a rounding error near 4e-15, divided by `2 h = 2e-5`, so 4e-10 from the rounding of the losses, and the
//! evaluation of the exponentials adds at most the same again. The check allows `TOL_GRADIENT + 1e-6 * max(1, abs(fd))`
//! against that reference: the second term is the slack for a partial of large magnitude (a relative 1e-6, far below
//! the 1.6e-6 relative error of `exp` that the first term already covers for small partials), and it never decides a
//! verdict on its own, because the test also requires the largest `abs(fd)` to be far above `TOL_GRADIENT` (so the
//! comparison is not vacuous).
//!
//! The data is [`SAMPLES`] = 1024 samples (the design note said 4096; the smaller run keeps the suite short and the
//! derivation does not depend on the count).
//!
//! The adapter's name is printed; the test code does not assert one. Radeon 890M is owed.

mod common;

use common::device_logged as device;

use gust::KernelDescriptor;
use gust::slang::{Target, compile_source};
use gust_wgpu::{BufferBinding, GpuBuffer, GpuBufferAccess, HeadlessDevice};

const SAMPLES: usize = 1024;
const WEIGHTS: usize = 17;
const TOL_GRADIENT: f64 = 1.0e-4;
const TOL_PRIMAL: f64 = 4.2e-4;

// The fixture `tests/fixtures/differentiable.rs`: the helper `loss`, the helper `nested` (nested literal loops, a `_`
// variable, a negated bound and an integer `signum`; compiled for both targets, never differentiated) and the kernel
// `grad`. The macros crate pins its emitted text as the golden `differentiable.slang`.
include!("../../../tests/fixtures/differentiable.rs");

use differentiable as ops;

/// The marker that starts the kernel in the emitted text.
const KERNEL_MARK: &str = "// @rust kernel:";

/// The hand-written tail: the gradient kernel, with the entry point and bindings of `ops::grad`.
fn hand_tail(entry: &str) -> String {
    format!(
        "{KERNEL_MARK} ops::grad (hand-written gradient tail, test scaffolding)
[shader(\"compute\")]
[numthreads(64, 1, 1)]
void {entry}(uint3 id : SV_DispatchThreadID)
{{
    uint __gpu_len_y;
    uint __gpu_stride_y;
    y.GetDimensions(__gpu_len_y, __gpu_stride_y);
    var i = id.x;
    if ((i < __gpu_len_y))
    {{
        float[17] wl;
        for (var k = uint(0); k < uint(17); k++)
        {{
            wl[k] = w[((i * uint(17)) + k)];
        }}
        float[2] xl = {{ x[(i * uint(2))], x[((i * uint(2)) + uint(1))] }};
        var dw = diffPair(wl);
        var dx = diffPair(xl);
        var dy = diffPair(y[i]);
        bwd_diff(loss)(dw, dx, dy, 1.0);
        for (var k = uint(0); k < uint(17); k++)
        {{
            out[((i * uint(17)) + k)] = dw.d[k];
        }}
    }}
}}
"
    )
}

/// The emitted text up to the kernel, and that text with the hand-written tail in place of the kernel.
fn edited() -> (&'static str, &'static str) {
    let emitted = ops::grad::DESCRIPTOR.slang_source;
    let cut = emitted.find(KERNEL_MARK).expect("the kernel marker");
    let prefix = &emitted[..cut];
    let text = format!("{prefix}{}", hand_tail(ops::grad::DESCRIPTOR.entry_point));
    (prefix, Box::leak(text.into_boxed_str()))
}

/// The lowbias32 finaliser, for the host side of the data.
fn mix(x: u32) -> u32 {
    let mut h = x ^ (x >> 16);
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846c_a68b);
    h ^ (h >> 16)
}

/// `[0, 1)` from the top 24 bits of a hash (exact).
fn unit(h: u32) -> f32 {
    (h >> 8) as f32 * (1.0 / 16_777_216.0)
}

struct Data {
    w: Vec<f32>,
    x: Vec<f32>,
    y: Vec<f32>,
}

/// Weights in `[-1, 1)`, inputs in `[-2, 2)`, targets in `[-1, 1)`.
fn data() -> Data {
    let at = |stream: u32, index: usize| unit(mix(mix(stream) ^ index as u32));
    Data {
        w: (0..SAMPLES * WEIGHTS)
            .map(|n| at(1, n) * 2.0 - 1.0)
            .collect(),
        x: (0..SAMPLES * 2).map(|n| at(2, n) * 4.0 - 2.0).collect(),
        y: (0..SAMPLES).map(|n| at(3, n) * 2.0 - 1.0).collect(),
    }
}

/// `loss` in `f64`.
fn loss_f64(w: &[f64; WEIGHTS], x: &[f64; 2], y: f64) -> f64 {
    let mut acc = w[16];
    for k in 0..4 {
        let z = w[2 * k] * x[0] + w[2 * k + 1] * x[1] + w[8 + k];
        acc += w[12 + k] / (1.0 + (-z).exp());
    }
    let r = acc - y;
    r * r
}

/// Central differences of [`loss_f64`] with `h = 1e-5`.
fn finite_differences(w: &[f64; WEIGHTS], x: &[f64; 2], y: f64) -> [f64; WEIGHTS] {
    const H: f64 = 1.0e-5;
    let mut g = [0.0; WEIGHTS];
    for (k, slot) in g.iter_mut().enumerate() {
        let mut up = *w;
        let mut down = *w;
        up[k] += H;
        down[k] -= H;
        *slot = (loss_f64(&up, x, y) - loss_f64(&down, x, y)) / (2.0 * H);
    }
    g
}

fn sample(data: &Data, i: usize) -> ([f64; WEIGHTS], [f64; 2], f64) {
    let mut w = [0.0; WEIGHTS];
    for (k, slot) in w.iter_mut().enumerate() {
        *slot = f64::from(data.w[i * WEIGHTS + k]);
    }
    (
        w,
        [f64::from(data.x[2 * i]), f64::from(data.x[2 * i + 1])],
        f64::from(data.y[i]),
    )
}

/// The `f32` CPU twin of the unedited kernel: `ops::loss` itself, an ordinary Rust function.
fn twin_loss(data: &Data, i: usize) -> f32 {
    let mut w = [0.0f32; WEIGHTS];
    w.copy_from_slice(&data.w[i * WEIGHTS..(i + 1) * WEIGHTS]);
    ops::loss(w, [data.x[2 * i], data.x[2 * i + 1]], data.y[i])
}

struct Buffers {
    w: GpuBuffer<f32>,
    x: GpuBuffer<f32>,
    y: GpuBuffer<f32>,
    out: GpuBuffer<f32>,
}

impl Buffers {
    fn new(device: &HeadlessDevice, data: &Data) -> Self {
        Self {
            w: device.create_typed_buffer("w", &data.w, GpuBufferAccess::ReadOnly),
            x: device.create_typed_buffer("x", &data.x, GpuBufferAccess::ReadOnly),
            y: device.create_typed_buffer("y", &data.y, GpuBufferAccess::ReadOnly),
            out: device.create_typed_buffer(
                "out",
                &vec![f32::NAN; SAMPLES * WEIGHTS],
                GpuBufferAccess::ReadWrite,
            ),
        }
    }

    fn run(&self, device: &HeadlessDevice, kernel: &KernelDescriptor) -> Vec<f32> {
        let bindings = [
            BufferBinding::read_only(&self.w).independent_length(),
            BufferBinding::read_only(&self.x).independent_length(),
            BufferBinding::read_only(&self.y),
            BufferBinding::read_write(&self.out).independent_length(),
        ];
        device
            .dispatch_buffers(kernel, SAMPLES as u32, &bindings)
            .expect("dispatch");
        device.read_typed_buffer(&self.out).expect("readback")
    }
}

#[test]
fn the_emitted_text_carries_the_marks_and_the_prefix_is_not_edited() {
    let (prefix, text) = edited();
    assert!(
        prefix.contains("[Differentiable] float loss(float[17] w, float[2] x, float y)"),
        "{prefix}"
    );
    assert!(
        prefix.contains("[MaxIters(4)] for (var k = uint(0);"),
        "{prefix}"
    );
    assert!(
        prefix.contains("[Differentiable] float __gust_div(float a, float b)"),
        "{prefix}"
    );
    assert!(
        !prefix.contains("diffPair") && !prefix.contains("bwd_diff"),
        "{prefix}"
    );
    // The helper with nested loops: a limit on each `for`, the `_` variable included, and a negated bound counted.
    assert!(
        prefix.contains("[Differentiable] float nested(float a, float b, int s)"),
        "{prefix}"
    );
    assert!(
        prefix.contains("[MaxIters(3)] for (var i = uint(0);"),
        "{prefix}"
    );
    assert!(
        prefix.contains("[MaxIters(4)] for (var __gust_iter_"),
        "{prefix}"
    );
    assert!(prefix.contains("no_diff(__gust_signum(s))"), "{prefix}");
    // The tail is the only text that is not the macro's.
    assert!(text.starts_with(prefix));
    assert!(text[prefix.len()..].contains("bwd_diff(loss)"));
}

#[test]
fn both_targets_compile_the_emitted_and_the_edited_text() {
    let (_, text) = edited();
    let entry = ops::grad::DESCRIPTOR.entry_point;
    for (name, target) in [("wgsl", Target::Wgsl), ("spirv", Target::Spirv)] {
        compile_source(ops::grad::DESCRIPTOR.slang_source, entry, target)
            .unwrap_or_else(|error| panic!("emitted text, {name}: {error}"));
        compile_source(text, entry, target)
            .unwrap_or_else(|error| panic!("edited text, {name}: {error}"));
    }
}

#[test]
fn the_gradient_agrees_with_finite_differences_and_the_primal_with_the_twin() {
    let device = device("differentiable");
    let data = data();
    let buffers = Buffers::new(&device, &data);

    let primal = buffers.run(&device, &ops::grad::DESCRIPTOR);
    let (_, text) = edited();
    let grads = buffers.run(&device, &ops::grad::DESCRIPTOR.with_slang_source(text));

    let (mut max_gradient, mut max_primal, mut max_reference) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..SAMPLES {
        let (w, x, y) = sample(&data, i);
        let reference = finite_differences(&w, &x, y);
        for k in 0..WEIGHTS {
            let g = f64::from(grads[i * WEIGHTS + k]);
            let error = (g - reference[k]).abs();
            max_gradient = max_gradient.max(error);
            max_reference = max_reference.max(reference[k].abs());
            assert!(
                error <= TOL_GRADIENT + 1e-6 * reference[k].abs().max(1.0),
                "sample {i} partial {k}: gpu {g} finite difference {} error {error}",
                reference[k]
            );
        }
        let error = (f64::from(primal[i * WEIGHTS]) - f64::from(twin_loss(&data, i))).abs();
        max_primal = max_primal.max(error);
        assert!(
            error <= TOL_PRIMAL,
            "sample {i}: gpu loss {} twin {}",
            primal[i * WEIGHTS],
            twin_loss(&data, i)
        );
        assert!(
            primal[i * WEIGHTS + 1..(i + 1) * WEIGHTS]
                .iter()
                .all(|v| *v == 0.0)
        );
    }
    // The comparison is not vacuous: the partials themselves are far above the tolerance.
    assert!(
        max_reference > 1000.0 * TOL_GRADIENT,
        "largest finite difference {max_reference}"
    );
    eprintln!(
        "differentiable: largest finite difference {max_reference:.3e}, largest gradient error {max_gradient:.3e} (tolerance {TOL_GRADIENT:.1e}), largest primal error {max_primal:.3e} (tolerance {TOL_PRIMAL:.1e})"
    );
}
