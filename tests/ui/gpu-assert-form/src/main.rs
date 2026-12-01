// A `gpu_assert!` takes one boolean expression and nothing else: a message is GUST-E0760. expected.txt pins the code
// and the line of the assert.

#[gust::gpu_module]
mod checks {
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn run(id: SV_DispatchThreadID, values: StructuredBuffer<u32>) {
        gpu_assert!(values[id.x] < 10u32, "too big");
    }
}

fn main() {}
