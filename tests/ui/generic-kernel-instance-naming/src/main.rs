// An error raised after the validation inside an instance names the instance (m14.g1d, GUST-E0128 Limits): a kernel
// takes resources and the dispatch id only, so the bare `k: K` is refused when the kernel is expanded, not when it is
// validated. The caret stands at the type of the first instance's entry in the list, and the message ends with the
// instance, its generic kernel and its type map.

#[gust::gpu_module]
mod pool {
    pub trait Key {
        fn key(&self) -> u32;
    }

    pub struct KeyA {
        pub ty: u32,
    }

    pub struct KeyB {
        pub ty: u32,
    }

    impl Key for KeyA {
        fn key(&self) -> u32 {
            self.ty
        }
    }

    impl Key for KeyB {
        fn key(&self) -> u32 {
            self.ty
        }
    }

    #[kernel(
        workgroup_size(64, 1, 1),
        instances(
            place_a(K = KeyA),
            place_b(K = KeyB)
        )
    )]
    pub fn place<K: Key + Copy>(id: SV_DispatchThreadID, k: K, mut out: RWStructuredBuffer<u32>) {
        let i = id.x;
        out[i] = k.key();
    }
}

fn main() {}
