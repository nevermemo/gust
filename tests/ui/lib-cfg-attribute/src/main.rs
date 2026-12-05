// A `lib` module is handed to its importers as written, so an attribute that can change an item, `cfg` here, is refused
// (m14.g1inc, GUST-E0773). The error points at the attribute.

#[gust::gpu_module(lib)]
pub mod common {
    #[cfg(unix)]
    pub fn twice(v: f32) -> f32 {
        v * 2.0
    }
}

fn main() {}
