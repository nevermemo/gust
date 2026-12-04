// A `gpu_assert!` stands in the body of a `#[kernel]` function, not in a stage of a `gpu_batch!` (GUST-E0761): a stage
// is a generated kernel, so it has no debug buffer to report to. expected.txt pins the code and the line of the
// assert.

use std::sync::Arc;

use gust::cpu::CpuDevice;

fn main() {
    let device = Arc::new(CpuDevice::new());
    let _ = gust::gpu_batch!("assert", on(&device); in_flight(1); |b| {
        let a = b.input::<f32>(4_u32);
        let _ = gust::gpu_task!(4_u32, |i| -> f32 {
            gpu_assert!(a[i] < 10.0);
            a[i]
        });
    });
}
