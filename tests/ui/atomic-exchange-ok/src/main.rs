// Control case for m14.xchg: the old value of `atomic_exchange`, as the whole initializer of a `let`, for a `u32` cell
// (the list push: link in front of the previous head) and an `i32` cell. This crate must compile, so the validator, the
// lowering and the preserved Rust all accept it.

#[gust::gpu_module]
mod exchange {
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn push(
        id: SV_DispatchThreadID,
        keys: StructuredBuffer<uint>,
        mut head: RWStructuredBuffer<uint>,
        mut next: RWStructuredBuffer<uint>,
        mut signed: RWStructuredBuffer<int>,
        mut previous: RWStructuredBuffer<int>,
    ) {
        let i = id.x;
        if i < keys.len() {
            let old = atomic_exchange(&mut head[keys[i]], i + 1u32);
            next[i] = old;
            let before: i32 = atomic_exchange(&mut signed[0u32], -1i32);
            previous[i] = before;
        }
    }
}

fn main() {}
