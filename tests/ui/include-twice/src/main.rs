// A module takes one `include(..)` in this stage (m14.g1inc, GUST-E0771). The error points at the second one.

#[gust::gpu_module(include(crate::a::common), include(crate::b::common))]
mod shaders {}

fn main() {}
