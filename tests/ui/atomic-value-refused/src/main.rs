// The old value of an atomic other than `atomic_add` and `atomic_exchange` is GUST-E0606 (m14.xchg widened the rule to
// those two): the value of `atomic_min` is not accepted anywhere, a `let` initializer included. expected.txt pins the
// code and the line.

#[gust::gpu_module]
mod fetch {
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn swap(
        id: SV_DispatchThreadID,
        mut cell: RWStructuredBuffer<uint>,
        mut out: RWStructuredBuffer<uint>,
    ) {
        let previous = atomic_min(&mut cell[0u32], id.x);
        out[id.x] = previous;
    }
}

fn main() {}
