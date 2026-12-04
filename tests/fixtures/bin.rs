#[gust::gpu_module]
mod bin {
    // m14.bin1: the kernels of `gust_algo::bin` (the binning operation, a counting sort of element indices by a `u32`
    // key). The exclusive scan of the counts is the `scan` kernels; these are the steps around it, one invocation per
    // element (or per cell for the clear), as the cell-bins example runs them. A launch past the workgroup limit is
    // split by the host (D211).
    //
    //   clear_bins          counts[c] = 0 and cursor[c] = 0 for every cell;
    //   count_keys          counts[key] += 1 (an atomic add) for every element whose key is below the number of cells;
    //   scatter_keys        the element takes the old value of an atomic add on its cell's cursor as its place inside
    //                       the cell and writes its own index to order[starts[key] + place];
    //   scatter_gather_*    the same, and the element's `values[i]` goes to `pay[starts[key] + place]` beside it.
    //
    // A key that is not below the number of cells is skipped by the count and by the scatter alike (it is in no cell,
    // and it writes nowhere), and a slot past the end of `order` (or of `pay`) is never written, so no input makes a
    // kernel write out of bounds. The place inside a cell is the order the atomic adds happen in, which the schedule
    // decides: the set of elements of a cell is exact, their order is not.

    #[kernel(workgroup_size(256, 1, 1))]
    pub fn clear_bins(
        id: SV_DispatchThreadID,
        mut counts: RWStructuredBuffer<uint>,
        mut cursor: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        if i < counts.len() && i < cursor.len() {
            counts[i] = 0u32;
            cursor[i] = 0u32;
        }
    }

    #[kernel(workgroup_size(256, 1, 1))]
    pub fn count_keys(
        id: SV_DispatchThreadID,
        keys: StructuredBuffer<uint>,
        mut counts: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        if i < keys.len() {
            let cell = keys[i];
            if cell < counts.len() {
                atomic_add(&mut counts[cell], 1u32);
            }
        }
    }

    #[kernel(workgroup_size(256, 1, 1))]
    pub fn scatter_keys(
        id: SV_DispatchThreadID,
        keys: StructuredBuffer<uint>,
        starts: StructuredBuffer<uint>,
        mut cursor: RWStructuredBuffer<uint>,
        mut order: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        if i < keys.len() {
            let cell = keys[i];
            if cell < cursor.len() {
                let old = atomic_add(&mut cursor[cell], 1u32);
                let at = starts[cell] + old;
                if at < order.len() {
                    order[at] = i;
                }
            }
        }
    }

    #[kernel(workgroup_size(256, 1, 1))]
    pub fn scatter_gather_u32(
        id: SV_DispatchThreadID,
        keys: StructuredBuffer<uint>,
        values: StructuredBuffer<uint>,
        starts: StructuredBuffer<uint>,
        mut cursor: RWStructuredBuffer<uint>,
        mut order: RWStructuredBuffer<uint>,
        mut pay: RWStructuredBuffer<uint>,
    ) {
        let i = id.x;
        if i < keys.len() {
            let cell = keys[i];
            if cell < cursor.len() {
                let old = atomic_add(&mut cursor[cell], 1u32);
                let at = starts[cell] + old;
                if at < order.len() && at < pay.len() {
                    order[at] = i;
                    pay[at] = values[i];
                }
            }
        }
    }

    #[kernel(workgroup_size(256, 1, 1))]
    pub fn scatter_gather_i32(
        id: SV_DispatchThreadID,
        keys: StructuredBuffer<uint>,
        values: StructuredBuffer<int>,
        starts: StructuredBuffer<uint>,
        mut cursor: RWStructuredBuffer<uint>,
        mut order: RWStructuredBuffer<uint>,
        mut pay: RWStructuredBuffer<int>,
    ) {
        let i = id.x;
        if i < keys.len() {
            let cell = keys[i];
            if cell < cursor.len() {
                let old = atomic_add(&mut cursor[cell], 1u32);
                let at = starts[cell] + old;
                if at < order.len() && at < pay.len() {
                    order[at] = i;
                    pay[at] = values[i];
                }
            }
        }
    }

    #[kernel(workgroup_size(256, 1, 1))]
    pub fn scatter_gather_f32(
        id: SV_DispatchThreadID,
        keys: StructuredBuffer<uint>,
        values: StructuredBuffer<float>,
        starts: StructuredBuffer<uint>,
        mut cursor: RWStructuredBuffer<uint>,
        mut order: RWStructuredBuffer<uint>,
        mut pay: RWStructuredBuffer<float>,
    ) {
        let i = id.x;
        if i < keys.len() {
            let cell = keys[i];
            if cell < cursor.len() {
                let old = atomic_add(&mut cursor[cell], 1u32);
                let at = starts[cell] + old;
                if at < order.len() && at < pay.len() {
                    order[at] = i;
                    pay[at] = values[i];
                }
            }
        }
    }
}
