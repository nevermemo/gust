// A `gpu_assert!` stands in the body of a `#[kernel]` function, not in the body of a `par_for!` (GUST-E0761): the
// kernel of a `par_for!` is generated, so it has no debug buffer to report to. The same error with `GUST_DEBUG` set or
// not. expected.txt pins the code and the line of the assert.

use gust::cpu::CpuDevice;

fn run(a: &[f32], out: &mut [f32], device: &CpuDevice) -> Result<(), gust::map::Error> {
    let n = out.len() as u32;
    gust::par_for!(on(device); i in 0..n, [a: &[f32], out: &mut [f32]] {
        gpu_assert!(a[i] < 10.0);
        out[i] = a[i];
    })
}

fn main() {
    let _ = run(&[1.0; 2], &mut [0.0_f32; 2], &CpuDevice::new());
}
