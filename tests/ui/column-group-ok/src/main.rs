// A read-only column group (m14.c1): `keys: Columns<Key>` is lowered to one buffer per field of `Key`, read as a whole
// row, as one column and by length. This crate must compile.

#[gust::gpu_module]
mod pools {
    pub struct Key {
        pub hp: u32,
        pub ty: u32,
    }

    pub struct Live {
        pub hp: u32,
    }

    #[kernel(workgroup_size(64, 1, 1))]
    pub fn place(id: SV_DispatchThreadID, keys: Columns<Key>, mut out: RWStructuredBuffer<u32>) {
        let r = id.x;
        if r < keys.len() {
            let k: Key = keys[r];
            out[r] = k.hp * 16u32 + k.ty;
        }
    }

    #[kernel(workgroup_size(64, 1, 1))]
    pub fn alive(id: SV_DispatchThreadID, pool: Columns<Live>, mut out: RWStructuredBuffer<u32>) {
        if id.x < pool.len() {
            out[id.x] = pool[id.x].hp;
        }
    }
}

fn main() {}
