// A `gpu_assert!` stands in the closure of a `gpu_task!` (the closure is the kernel's body, since m15.dbg1s), but not in
// a closure inside that body (GUST-E0761): a closure is not the kernel body, as in a written kernel. The same error
// with `GUST_DEBUG` set or not. expected.txt pins the code and the line of the assert.

use gust::cpu::CpuDevice;

fn main() {
    let device = CpuDevice::new();
    let a = [1.0_f32, 2.0];
    let _ = gust::gpu_task!(on(&device); 2_u32, [a: &[f32]], |i| -> f32 {
        let check = |x: f32| -> f32 {
            gpu_assert!(x < 10.0);
            x
        };
        check(a[i])
    });
}
