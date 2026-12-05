// A refused `lib` module is one error, its own (m14.g1inc, GUST-E0772): the module that includes it adds none, and
// rustc adds none either, because the importer goes back as written beside its import.

mod shared {
    #[gust::gpu_module(lib)]
    pub mod common {
        #[kernel(workgroup_size(64, 1, 1))]
        pub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<f32>) {
            let i = id.x;
            if i < out.len() {
                out[i] = 1.0;
            }
        }
    }
}

#[gust::gpu_module(include(crate::shared::common))]
pub mod update {
    pub fn twice(v: f32) -> f32 {
        v * 2.0
    }

    #[kernel(workgroup_size(64, 1, 1))]
    pub fn double_all(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<f32>) {
        let i = id.x;
        if i < out.len() {
            out[i] = twice(out[i]);
        }
    }
}

fn main() {}
