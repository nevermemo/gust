#[gust::gpu_module]
mod column_group {
    // Slice m14.c1: a read-only column group `Columns<K>` is a kernel parameter that the macro lowers to one
    // `StructuredBuffer` per field of `K`, named `{param}_{field}`, in field order. Each kernel with a group is followed by
    // the hand-flattened kernel it must be: the same body with the buffers written out and the whole-row read spelled as
    // the macro spells it. The tests compare the Slang of each pair byte for byte (the two names aside) and run both.

    /// The columns of one pool that its kernels read: a liveness count and a type.
    pub struct KeyA {
        pub hp: u32,
        pub ty: u32,
    }

    /// The columns of a second pool: three of them, one more than the first and none of the same names.
    pub struct KeyB {
        pub state: u32,
        pub ty: u32,
        pub grp: u32,
    }

    /// A narrower view of the first pool: a kernel that needs only liveness binds one buffer.
    pub struct Live {
        pub hp: u32,
    }

    impl KeyA {
        fn live(&self) -> bool {
            self.hp != 0u32
        }

        fn key(&self) -> u32 {
            self.ty * 16u32 + (self.hp & 15u32)
        }
    }

    impl KeyB {
        fn live(&self) -> bool {
            self.state != 0u32
        }

        fn key(&self) -> u32 {
            self.ty * 16u32 + (self.grp & 15u32)
        }
    }

    /// The sort key of every live row of pool A, `DEAD` for the others: a whole-row read.
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn place_a(
        id: SV_DispatchThreadID,
        keys: Columns<KeyA>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        if i < keys.len() {
            let k: KeyA = keys[i];
            if k.live() {
                out[i] = k.key();
            } else {
                out[i] = 999999u32;
            }
        }
    }

    /// `place_a` as the macro lowers it.
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn place_a_flat(
        id: SV_DispatchThreadID,
        keys_hp: StructuredBuffer<uint>,
        keys_ty: StructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        if i < keys_hp.len() {
            let k: KeyA = KeyA {
                hp: keys_hp[i],
                ty: keys_ty[i],
            };
            if k.live() {
                out[i] = k.key();
            } else {
                out[i] = 999999u32;
            }
        }
    }

    /// The same body over pool B: three columns, the same text but for the parameter, the type and the buffer names.
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn place_b(
        id: SV_DispatchThreadID,
        keys: Columns<KeyB>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        if i < keys.len() {
            let k: KeyB = keys[i];
            if k.live() {
                out[i] = k.key();
            } else {
                out[i] = 999999u32;
            }
        }
    }

    /// `place_b` as the macro lowers it.
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn place_b_flat(
        id: SV_DispatchThreadID,
        keys_state: StructuredBuffer<uint>,
        keys_ty: StructuredBuffer<uint>,
        keys_grp: StructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        if i < keys_state.len() {
            let k: KeyB = KeyB {
                state: keys_state[i],
                ty: keys_ty[i],
                grp: keys_grp[i],
            };
            if k.live() {
                out[i] = k.key();
            } else {
                out[i] = 999999u32;
            }
        }
    }

    /// One column of a row by `keys[i].field`, with a field path (`id.x`) and a literal as the index.
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn peek(id: SV_DispatchThreadID, keys: Columns<KeyA>, mut out: RWStructuredBuffer<uint>) {
        if id.x < keys.len() {
            out[id.x] = keys[id.x].hp * 1000u32 + keys[0u32].ty;
        }
    }

    /// `peek` as the macro lowers it.
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn peek_flat(
        id: SV_DispatchThreadID,
        keys_hp: StructuredBuffer<uint>,
        keys_ty: StructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        if id.x < keys_hp.len() {
            out[id.x] = keys_hp[id.x] * 1000u32 + keys_ty[0u32];
        }
    }

    /// Liveness only, over the narrow view: one buffer.
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn count_live(
        id: SV_DispatchThreadID,
        pool: Columns<Live>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let r = id.x;
        if r < pool.len() {
            let row: Live = pool[r];
            if row.hp != 0u32 {
                out[r] = 1u32;
            } else {
                out[r] = 0u32;
            }
        }
    }

    /// `count_live` as the macro lowers it.
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn count_live_flat(
        id: SV_DispatchThreadID,
        pool_hp: StructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let r = id.x;
        if r < pool_hp.len() {
            let row: Live = Live { hp: pool_hp[r] };
            if row.hp != 0u32 {
                out[r] = 1u32;
            } else {
                out[r] = 0u32;
            }
        }
    }
}
