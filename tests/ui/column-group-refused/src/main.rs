// A column group outside a kernel parameter (m14.c1, GUST-E0129): `Columns<K>` is lowered in the parameter list of a
// kernel and nowhere else, so a helper that takes one is refused.

#[gust::gpu_module]
mod pools {
    pub struct Key {
        pub hp: u32,
    }

    fn weigh(keys: Columns<Key>) -> u32 {
        keys.len()
    }

    #[kernel(workgroup_size(64, 1, 1))]
    pub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {
        out[id.x] = 1u32;
    }
}

fn main() {}
