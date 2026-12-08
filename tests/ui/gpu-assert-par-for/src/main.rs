// A `gpu_assert!` stands in the body of a `par_for!` (the body is the kernel's own, since m15.dbg1d), but not in a
// closure of that body (GUST-E0761): a closure is not the kernel body, as in a written kernel. The same error with
// `GUST_DEBUG` set or not. expected.txt pins the code and the line of the assert.

use gust::cpu::CpuDevice;

fn run(a: &[f32], out: &mut [f32], device: &CpuDevice) -> Result<(), gust::map::Error> {
    let n = out.len() as u32;
    gust::par_for!(on(device); i in 0..n, [a: &[f32], out: &mut [f32]] {
        let check = |x: f32| -> f32 {
            gpu_assert!(x < 10.0);
            x
        };
        out[i] = check(a[i]);
    })
}

fn main() {
    let _ = run(&[1.0; 2], &mut [0.0_f32; 2], &CpuDevice::new());
}
