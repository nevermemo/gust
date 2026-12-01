// With `GUST_DEBUG=1` (env.txt) a kernel with a `gpu_assert!` gets one more storage buffer. A kernel that already has the
// portable limit's eight has no binding left for it (GUST-E0762). expected.txt pins the code and the line of the
// kernel's signature.

#[gust::gpu_module]
mod checks {
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn run(
        id: SV_DispatchThreadID,
        b0: StructuredBuffer<u32>,
        b1: StructuredBuffer<u32>,
        b2: StructuredBuffer<u32>,
        b3: StructuredBuffer<u32>,
        b4: StructuredBuffer<u32>,
        b5: StructuredBuffer<u32>,
        b6: StructuredBuffer<u32>,
        b7: StructuredBuffer<u32>,
    ) {
        gpu_assert!(b0[id.x] < b7[id.x]);
    }
}

fn main() {}
