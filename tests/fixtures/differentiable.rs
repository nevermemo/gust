#[gust::gpu_module]
mod differentiable {
    // A 2-4-1 perceptron: sigmoid hidden layer, squared error. `w[2k]`, `w[2k + 1]` are the two weights of hidden unit
    // `k`, `w[8 + k]` its bias, `w[12 + k]` the output weight of unit `k`, `w[16]` the output bias.
    #[differentiable]
    pub fn loss(w: [f32; 17], x: [f32; 2], y: f32) -> f32 {
        let mut acc = w[16u32 as usize];
        for k in 0u32..4u32 {
            let z = w[(k * 2u32) as usize] * x[0u32 as usize]
                + w[(k * 2u32 + 1u32) as usize] * x[1u32 as usize]
                + w[(8u32 + k) as usize];
            let s = 1.0f32 / (1.0f32 + (-z).exp());
            acc += w[(12u32 + k) as usize] * s;
        }
        let r = acc - y;
        r * r
    }

    // Nested literal loops, a `_` loop variable, a negated literal bound and an integer `signum` (which the emitter
    // writes under `no_diff` like the float one). It is only compiled, never differentiated: the gradient of a cast to
    // an integer is silently zero.
    #[differentiable]
    pub fn nested(a: f32, b: f32, s: i32) -> f32 {
        let mut acc = a;
        for i in 0u32..3u32 {
            for _ in -2i32..2i32 {
                acc += b * a * (i as f32);
            }
        }
        acc + (s.signum() as f32) * b
    }

    // The loss of sample `i`, then sixteen zeros. The GPU test replaces this kernel by a hand-written gradient tail.
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn grad(
        id: SV_DispatchThreadID,
        w: StructuredBuffer<float>,
        x: StructuredBuffer<float>,
        y: StructuredBuffer<float>,
        mut out: RWStructuredBuffer<float>,
    ) {
        let i = id.x;
        if i < y.len() {
            let mut wl: [f32; 17] = [0.0f32; 17];
            for k in 0u32..17u32 {
                wl[k as usize] = w[i * 17u32 + k];
            }
            let xl: [f32; 2] = [x[i * 2u32], x[i * 2u32 + 1u32]];
            out[i * 17u32] = loss(wl, xl, y[i]);
            for k in 1u32..17u32 {
                out[i * 17u32 + k] = 0.0f32;
            }
        }
    }
}
