#[gust::gpu_module]
mod generic_kernel {
    // Slice m14.g1 (generic kernels by declared instances): one kernel with a type parameter and an instance list, that
    // `#[gpu_module]` lowers to one ordinary kernel per instance before the module is validated. An instance is the kernel
    // written by hand with the type parameter replaced by the type of its type map: `place_a` reads `KeyA` rows, `place_b`
    // reads `KeyB` rows, and each has its own handle, entry point, descriptor and artifact. The generic function itself has
    // none of them; rustc checks it against its bounds.
    //
    // The shape is a pool placement: a trait with the two per-pool functions (is the row live, what is its key), one
    // placement text for every pool. A live row writes its key and counts it in a bin; a dead row writes the marker.
    pub trait Key {
        fn live(&self) -> bool;
        fn key(&self) -> u32;
    }

    // Pool A: two fields.
    pub struct KeyA {
        pub hp: u32,
        pub ty: u32,
    }

    // Pool B: three fields.
    pub struct KeyB {
        pub state: u32,
        pub ty: u32,
        pub grp: u32,
    }

    impl Key for KeyA {
        fn live(&self) -> bool {
            self.hp != 0u32
        }

        fn key(&self) -> u32 {
            self.ty
        }
    }

    impl Key for KeyB {
        fn live(&self) -> bool {
            self.state != 0u32
        }

        fn key(&self) -> u32 {
            self.ty * 16u32 + (self.grp & 15u32)
        }
    }

    #[kernel(workgroup_size(64, 1, 1), instances(place_a(K = KeyA), place_b(K = KeyB)))]
    pub fn place<K: Key + Copy>(
        id: SV_DispatchThreadID,
        rows: StructuredBuffer<K>,
        mut keys: RWStructuredBuffer<u32>,
        mut bins: RWStructuredBuffer<u32>,
    ) {
        let i = id.x;
        if i < rows.len() {
            let row: K = rows[i];
            if row.live() {
                let k = row.key();
                keys[i] = k;
                atomic_add(&mut bins[k & 255u32], 1u32);
            } else {
                keys[i] = 4294967295u32;
            }
        }
    }
}
