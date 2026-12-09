// The accepted form, built with `GUST_DEBUG=1` (env.txt): a `gpu_assert!` in the body of a `par_for!`, which is the
// kernel's own body (m15.dbg1d). The kernel is a debug kernel; the loop with `debug = "off";` keeps the assert (the
// option removes only the automatic checks). It compiles under the cpu profile too, where the twin runs the assert as
// `assert!`.

use gust::cpu::CpuDevice;

fn run(a: &[f32], out: &mut [f32], device: &CpuDevice) -> Result<(), gust::map::Error> {
    let n = out.len() as u32;
    gust::par_for!(on(device); i in 0..n, [a: &[f32], out: &mut [f32]] {
        gpu_assert!(a[i] < 10.0);
        out[i] = a[i];
    })?;
    gust::par_for!(on(device); debug = "off"; i in 0..n, [a: &[f32], out: &mut [f32]] {
        gpu_assert!(a[i] < 10.0);
        out[i] = a[i] * 2.0;
    })
}

fn main() {
    let _ = run(&[1.0; 2], &mut [0.0_f32; 2], &CpuDevice::new());
}
