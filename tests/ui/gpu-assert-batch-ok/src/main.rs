// The accepted form, built with `GUST_DEBUG=1` under the cpu profile (env.txt): a `gpu_assert!` and a `gpu_log!` as
// statements in the closure of a `gpu_task!` and in a stage of a `gpu_batch!`, which are kernel bodies (m15.dbg1s). The
// twin runs the assert as `assert!` and the log through the scope, so the file compiles with the switch on.

use std::sync::Arc;

use gust::cpu::CpuDevice;

fn task(device: &CpuDevice) {
    let a = [1.0_f32, 2.0];
    let _ = gust::gpu_task!(on(device); 2_u32, [a: &[f32]], |i| -> f32 {
        gpu_assert!(a[i] < 10.0);
        gpu_log!("a {f} at {u}", a[i], i);
        a[i] * 2.0
    });
}

fn batch(device: &Arc<CpuDevice>) {
    let _ = gust::gpu_batch!("assert", on(device); in_flight(1); |b| {
        let a = b.input::<f32>(4_u32);
        let out = gust::gpu_task!(4_u32, |i| -> f32 {
            gpu_assert!(a[i] < 10.0);
            gpu_log!("a {f} at {u}", a[i], i);
            a[i] * 2.0
        });
        (a, out)
    });
}

fn main() {
    let device = Arc::new(CpuDevice::new());
    task(&device);
    batch(&device);
}
