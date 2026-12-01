// A `gpu_assert!` stands in the body of a kernel, not in a helper (GUST-E0761): a helper has no dispatch-thread id to
// report. expected.txt pins the code and the line of the assert.

#[gust::gpu_module]
mod checks {
    fn check(x: u32) {
        gpu_assert!(x < 10u32);
    }

    #[kernel(workgroup_size(64, 1, 1))]
    pub fn run(id: SV_DispatchThreadID, values: StructuredBuffer<u32>) {
        check(values[id.x]);
    }
}

fn main() {}
