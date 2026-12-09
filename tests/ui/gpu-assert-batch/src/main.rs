// A `gpu_assert!` stands in a stage of a `gpu_batch!` (the stage is a generated kernel, since m15.dbg1s), but not in a
// closure inside that stage (GUST-E0761): a closure is not the kernel body, as in a written kernel. The same error
// with `GUST_DEBUG` set or not. expected.txt pins the code and the line of the assert.

use std::sync::Arc;

use gust::cpu::CpuDevice;

fn main() {
    let device = Arc::new(CpuDevice::new());
    let _ = gust::gpu_batch!("assert", on(&device); in_flight(1); |b| {
        let a = b.input::<f32>(4_u32);
        let _ = gust::gpu_task!(4_u32, |i| -> f32 {
            let check = |x: f32| -> f32 {
                gpu_assert!(x < 10.0);
                x
            };
            check(a[i])
        });
    });
}
