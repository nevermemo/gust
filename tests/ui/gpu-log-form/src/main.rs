// A `gpu_log!` has one hole for each argument: here two holes and one argument, which is GUST-E0775. expected.txt pins
// the code and the line of the log.

#[gust::gpu_module]
mod checks {
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn run(id: SV_DispatchThreadID, values: StructuredBuffer<u32>) {
        gpu_log!("{u} {u}", values[id.x]);
    }
}

fn main() {}
