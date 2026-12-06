// With `GUST_DEBUG=1` (env.txt) a pixel kernel that reaches a helper, a method or a closure with a division by a value that
// is not a literal cannot be instrumented, because it has no debug buffer: GUST-E0765 names the helper and its line, and
// `debug = "off"` builds the kernel plain. expected.txt pins the code and the line of the kernel's signature.

#[gust::gpu_module]
mod shade {
    fn share(a: f32, b: f32) -> f32 { a / b }

    #[kernel(shape = pixel)]
    pub fn paint(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<f32>) {
        out[id.x] = share(1.0f32, 3.0f32);
    }
}

fn main() {}
