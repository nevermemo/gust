// The accepted form, built with `GUST_DEBUG=1` (env.txt): one assert in a kernel with room for the debug buffer. It
// compiles, and the host's `assert!` form of the same statement compiles outside a kernel too.

#[gust::gpu_module]
mod checks {
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn run(id: SV_DispatchThreadID, values: StructuredBuffer<u32>, mut out: RWStructuredBuffer<u32>) {
        gpu_assert!(values[id.x] < 10u32);
        out[id.x] = values[id.x];
    }
}

fn main() {
    gust::gpu_assert!(1 < 2);
}
