// An importer item with the name of a shared item would shadow it in Rust (and be ambiguous with the glob import in some
// forms) and declare it twice in the Slang (m14.g1inc, GUST-E0774). The error points at the importer's item.

mod shared {
    #[gust::gpu_module(lib)]
    pub mod common {
        pub fn twice(v: f32) -> f32 {
            v * 2.0
        }
    }
}

#[gust::gpu_module(include(crate::shared::common))]
pub mod update {
    pub fn twice(v: f32) -> f32 {
        v * 3.0
    }

    #[kernel(workgroup_size(64, 1, 1))]
    pub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<f32>) {
        let i = id.x;
        if i < out.len() {
            out[i] = twice(out[i]);
        }
    }
}

fn main() {}
