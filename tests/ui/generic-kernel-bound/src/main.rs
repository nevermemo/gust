// A generic kernel is rustc-checked against its bounds alone (m14.g1): the body reads `row.hp`, a field of `KeyA` that
// the bound `Key` does not give, so every instance would compile and the generic source still does not. The macro keeps
// the generic function as a private dead function for rustc; expected.txt pins rustc's E0609 at the field access.

#[gust::gpu_module]
mod pool {
    pub trait Key {
        fn key(&self) -> u32;
    }

    pub struct KeyA {
        pub hp: u32,
        pub ty: u32,
    }

    impl Key for KeyA {
        fn key(&self) -> u32 {
            self.ty
        }
    }

    #[kernel(workgroup_size(64, 1, 1), instances(place_a(K = KeyA)))]
    pub fn place<K: Key + Copy>(id: SV_DispatchThreadID, rows: StructuredBuffer<K>, mut out: RWStructuredBuffer<u32>) {
        let i = id.x;
        if i < rows.len() {
            let row: K = rows[i];
            out[i] = row.hp;
        }
    }
}

fn main() {}
