// The only form of the `debug` option of `#[kernel]` is `debug = "off"`: any other value is GUST-E0764. expected.txt
// pins the code and the line of the option.

#[gust::gpu_module]
mod checks {
    #[kernel(workgroup_size(64, 1, 1), debug = "on")]
    pub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {
        out[id.x] = 1u32;
    }
}

fn main() {}
