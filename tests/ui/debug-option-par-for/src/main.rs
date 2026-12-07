// The only form of the `debug` clause of `par_for!` is `debug = "off";`: any other value is GUST-E0764, the code of the
// option of `#[kernel(..)]`. expected.txt pins the code and the line of the clause.

use gust::cpu::CpuDevice;

fn run(a: &[f32], out: &mut [f32], device: &CpuDevice) -> Result<(), gust::map::Error> {
    let n = out.len() as u32;
    gust::par_for!(debug = "on"; on(device); i in 0..n, [a: &[f32], out: &mut [f32]] {
        out[i] = a[i];
    })
}

fn main() {
    let _ = run(&[1.0; 2], &mut [0.0_f32; 2], &CpuDevice::new());
}
