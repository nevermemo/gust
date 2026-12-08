// The accepted form, built with `GUST_DEBUG=1` (env.txt): a `gpu_log!` in the body of a `par_for!`, which is the
// kernel's own body (m15.dbg1d). It compiles under the cpu profile, where the twin runs the log through the scope.

use gust::cpu::CpuDevice;

fn run(a: &[f32], out: &mut [f32], device: &CpuDevice) -> Result<(), gust::map::Error> {
    let n = out.len() as u32;
    gust::par_for!(on(device); i in 0..n, [a: &[f32], out: &mut [f32]] {
        gpu_log!("a {f}", a[i]);
        out[i] = a[i];
    })
}

fn main() {
    let _ = run(&[1.0; 2], &mut [0.0_f32; 2], &CpuDevice::new());
}
