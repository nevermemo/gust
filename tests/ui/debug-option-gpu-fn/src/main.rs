// The only form of the `debug` argument of `#[gpu_fn]` is `debug = "off"`: any other value is GUST-E0764, the code of
// the option of `#[kernel(..)]`. expected.txt pins the code and the line of the argument.

#[gust::gpu_fn(debug = "on")]
pub fn double(x: f32) -> f32 {
    x * 2.0
}

fn main() {}
