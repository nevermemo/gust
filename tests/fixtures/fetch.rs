#[gust::gpu_module]
mod fetch {
    // m11.fetch: the old value of `atomic_add`, bound by a `let`. `workgroup_size(1, 1, 1)` makes the dispatch
    // produce exactly one invocation per item, as in the `atomics` fixture.

    /// Each item takes the next free slot of its cell: `slot = atomic_add(&mut counts[cell], 1)`, then writes its own
    /// id at `out[cell * 1024 + slot]`. Which item gets which slot is schedule-dependent; the set of ids of a cell,
    /// the slots `0..count` and the count are not.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn scatter(
        id: SV_DispatchThreadID,
        keys: StructuredBuffer<uint>,
        mut counts: RWStructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let cell = keys[id.x];
        let slot = atomic_add(&mut counts[cell], 1u32);
        out[cell * 1024u32 + slot] = id.x;
    }

    /// The same scatter in 64-wide workgroups with a bounds check (the dispatch rounds up to whole workgroups), so the
    /// compiler may aggregate the atomics of a wave into one operation per cell.
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn scatter_wide(
        id: SV_DispatchThreadID,
        keys: StructuredBuffer<uint>,
        mut counts: RWStructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        if id.x < keys.len() {
            let cell = keys[id.x];
            let slot = atomic_add(&mut counts[cell], 1u32);
            out[cell * 1024u32 + slot] = id.x;
        }
    }

    /// One signed cell, every invocation adds 3 and keeps the old value: the values are a permutation of
    /// `start, start + 3, ..`.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn ticket_signed(
        id: SV_DispatchThreadID,
        mut cell: RWStructuredBuffer<int>,
        mut out: RWStructuredBuffer<int>,
    ) {
        let old: i32 = atomic_add(&mut cell[0u32], 3i32);
        out[id.x] = old;
    }

    /// One `u32` cell that starts near `u32::MAX`: every invocation adds 1 and keeps the old value, which wraps past 0.
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn ticket_wrap(
        id: SV_DispatchThreadID,
        mut cell: RWStructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        if id.x < out.len() {
            let old = atomic_add(&mut cell[0u32], 1u32);
            out[id.x] = old;
        }
    }

    // m14.xchg: the old value of `atomic_exchange`, bound by a `let`. For a cell that receives only exchanges, the old
    // values together with the cell's final value are a permutation of the initial value and the stored values.

    /// One contended `u32` cell in 64-wide workgroups: invocation `k` stores `k + 1` and keeps the old value.
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn xchg_cell(
        id: SV_DispatchThreadID,
        mut cell: RWStructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        if id.x < out.len() {
            let old = atomic_exchange(&mut cell[0u32], id.x + 1u32);
            out[id.x] = old;
        }
    }

    /// One signed cell: invocation `k` stores `vals[k]` and keeps the old value.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn xchg_signed(
        id: SV_DispatchThreadID,
        vals: StructuredBuffer<int>,
        mut cell: RWStructuredBuffer<int>,
        mut out: RWStructuredBuffer<int>,
    ) {
        let old: i32 = atomic_exchange(&mut cell[0u32], vals[id.x]);
        out[id.x] = old;
    }

    /// The lock-free list push: item `i` links itself in front of the list of its key (`head` holds `i + 1`, `0` ends
    /// the list), and keeps the previous head as its `next`. The list is walked in a later dispatch (on the host).
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn list_push(
        id: SV_DispatchThreadID,
        keys: StructuredBuffer<uint>,
        mut head: RWStructuredBuffer<uint>,
        mut next: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        if i < keys.len() {
            let old = atomic_exchange(&mut head[keys[i]], i + 1u32);
            next[i] = old;
        }
    }
}
