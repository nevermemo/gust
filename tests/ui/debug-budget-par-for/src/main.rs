// With `GUST_DEBUG=1` (env.txt) a `par_for!` kernel is a debug kernel and needs one more storage buffer than its bindings.
// A loop with the portable limit's eight has no binding left for it (GUST-E0762), and the message names `debug = "off";`
// in front of the loop, the spelling the user can write, not `#[kernel(..)]`. expected.txt pins the code and the line of
// the call.

use gust::cpu::CpuDevice;

#[allow(clippy::too_many_arguments)]
fn run(
    device: &CpuDevice,
    a0: &[f32],
    a1: &[f32],
    a2: &[f32],
    a3: &[f32],
    a4: &[f32],
    a5: &[f32],
    a6: &[f32],
    out: &mut [f32],
) -> Result<(), gust::map::Error> {
    let n = out.len() as u32;
    gust::par_for!(on(device); i in 0..n, [a0: &[f32], a1: &[f32], a2: &[f32], a3: &[f32], a4: &[f32], a5: &[f32], a6: &[f32], out: &mut [f32]] {
        out[i] = a0[i] + a1[i] + a2[i] + a3[i] + a4[i] + a5[i] + a6[i];
    })
}

fn main() {
    let a = [1.0_f32; 2];
    let _ = run(&CpuDevice::new(), &a, &a, &a, &a, &a, &a, &a, &mut [0.0_f32; 2]);
}
