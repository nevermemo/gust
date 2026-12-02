// A `gpu_assert!` stands in the body of a `#[kernel]` function, not in the closure of a `gpu_task!` (GUST-E0761): the
// kernel of a task stage is generated, so it has no debug buffer to report to. expected.txt pins the code and the line
// of the assert.

use gust::cpu::CpuDevice;

fn main() {
    let device = CpuDevice::new();
    let a = [1.0_f32, 2.0];
    let _ = gust::gpu_task!(on(&device); 2_u32, [a: &[f32]], |i| -> f32 {
        gpu_assert!(a[i] < 10.0);
        a[i]
    });
}
