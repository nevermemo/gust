// A `lib` module holds shared helpers, structs and constants, never an entry point (m14.g1inc, GUST-E0772).

#[gust::gpu_module(lib)]
pub mod common {
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<float>) {
        let i = id.x;
        if i < out.len() {
            out[i] = 1.0;
        }
    }
}

fn main() {}
