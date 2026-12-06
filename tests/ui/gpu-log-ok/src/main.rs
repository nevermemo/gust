// The accepted form, built with `GUST_DEBUG=1` (env.txt): logs of each hole letter and of a vector in a kernel with
// room for the debug buffer. It compiles, and the host's `gpu_log!` form of the same statement compiles outside a
// kernel too.

#[gust::gpu_module]
mod checks {
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn run(id: SV_DispatchThreadID, values: StructuredBuffer<u32>, mut out: RWStructuredBuffer<u32>) {
        let v = values[id.x];
        gpu_log!("{u} {i} {f} {x}", v, 3i32, 1.5f32, v);
        gpu_log!("pair {u2}", UVec2::new(v, v));
        out[id.x] = v;
    }
}

fn main() {
    gust::gpu_log!("{u} {f}", 1u32, 2.0f32);
}
