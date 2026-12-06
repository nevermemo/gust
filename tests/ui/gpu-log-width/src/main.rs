// A `gpu_log!` hole and its argument have the same width: `{u2}` takes a two-lane vector, and a scalar given to it does
// not compile, in the host twin that rustc checks (the shader would read lanes that are not there). expected.txt pins the
// error and the line of the log.

#[gust::gpu_module]
mod checks {
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn run(id: SV_DispatchThreadID, values: StructuredBuffer<u32>) {
        gpu_log!("{u2}", values[id.x]);
    }
}

fn main() {}
