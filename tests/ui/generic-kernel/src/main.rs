// A generic kernel with no instance list (m14.g1, GUST-E0128): a generic kernel names its instances, one ordinary kernel each;
// generics are otherwise helpers and inherent methods. (Before m14.g1 this was GUST-E0114.)

#[gust::gpu_module]
mod block {
    pub trait Tag {
        fn tag(&self) -> u32;
    }

    #[kernel(workgroup_size(64, 1, 1))]
    pub fn run<T: Tag>(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {
        out[id.x] = 1u32;
    }
}

fn main() {}
