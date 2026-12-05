// The tokens of a `lib` module travel inside a macro to its importers, which would read a `$` as their own
// (m14.g1inc, GUST-E0773). A `macro_rules!` item is the way a `$` gets there. The error points at the `$`.

#[gust::gpu_module(lib)]
pub mod common {
    macro_rules! twice {
        ($v:expr) => {
            $v * 2.0
        };
    }
}

fn main() {}
