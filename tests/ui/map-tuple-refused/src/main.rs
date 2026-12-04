// A map function returns one value or a flat tuple of 2 to 8 values, one output buffer each: a tuple inside the
// tuple is GUST-E0714 (docs/DIAGNOSTICS.md), worded for the element. The error points at the nested tuple; the
// function follows as written. The other refusals (a 1-tuple, nine elements, a tuple parameter, a `&mut` out
// parameter) are pinned by the macro tests, because a fixture holds one error.

#[gust::gpu_fn]
pub fn nested(x: f32) -> ((f32, f32), f32) {
    ((x, x), x)
}

fn main() {}
