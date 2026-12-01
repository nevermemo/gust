// `GUST_DEBUG=1` is a debug build's switch: built without debug assertions (env.txt turns them off for the dev profile),
// a kernel with a `gpu_assert!` fails a constant assertion of its expansion. expected.txt pins rustc's code and the line
// of the `#[gust::gpu_module]` attribute that the assertion is expanded at.

#[gust::gpu_module]
mod checks {
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn run(id: SV_DispatchThreadID, values: StructuredBuffer<u32>, mut out: RWStructuredBuffer<u32>) {
        gpu_assert!(values[id.x] < 10u32);
        out[id.x] = values[id.x];
    }
}

fn main() {}
