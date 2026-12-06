// With `GUST_DEBUG=1` (env.txt) a pixel kernel cannot be instrumented, because it has no debug buffer: one with an index into
// a storage buffer or a division by a value that is not a literal is GUST-E0765, and `debug = "off"` builds it plain.
// expected.txt pins the code and the line of the kernel's signature.

#[gust::gpu_module]
mod shade {
    #[kernel(shape = pixel)]
    pub fn paint(id: SV_DispatchThreadID, input: StructuredBuffer<f32>, mut out: RWStructuredBuffer<f32>) {
        out[id.x] = input[id.x];
    }
}

fn main() {}
