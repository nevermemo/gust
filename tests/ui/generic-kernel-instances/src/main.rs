// An instance list names a struct of the module (m14.g1, GUST-E0128): `u32` is a scalar, and a scalar needs a wrapper
// struct. The same code covers every other malformed list; the unit tests in the macro crate hold each case.

#[gust::gpu_module]
mod pool {
    pub trait Key {
        fn key(&self) -> u32;
    }

    pub struct KeyA {
        pub ty: u32,
    }

    impl Key for KeyA {
        fn key(&self) -> u32 {
            self.ty
        }
    }

    #[kernel(workgroup_size(64, 1, 1), instances(place_a(K = u32)))]
    pub fn place<K: Key + Copy>(id: SV_DispatchThreadID, rows: StructuredBuffer<K>, mut out: RWStructuredBuffer<u32>) {
        let i = id.x;
        if i < rows.len() {
            out[i] = 1u32;
        }
    }
}

fn main() {}
