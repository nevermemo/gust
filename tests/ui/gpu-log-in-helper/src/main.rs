// A `gpu_log!` stands in the body of a kernel, not in a helper (GUST-E0776): a helper has no dispatch-thread id to
// report. expected.txt pins the code and the line of the log.

#[gust::gpu_module]
mod checks {
    fn note(x: u32) {
        gpu_log!("{u}", x);
    }

    #[kernel(workgroup_size(64, 1, 1))]
    pub fn run(id: SV_DispatchThreadID, values: StructuredBuffer<u32>) {
        note(values[id.x]);
    }
}

fn main() {}
