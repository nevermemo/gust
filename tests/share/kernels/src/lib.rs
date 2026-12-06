//! The kernels of the shared-module fixture (slice m14.g1inc; provisional, D344): one `lib` module in a `#[path]` file and
//! two importers of it. `cargo xtask check-share` edits `parts/shared_lib.rs` in a scratch copy and rebuilds.

pub mod alpha;
pub mod beta;

// The shared module lives in a file of its own, below the crate's `src` directory but not next to the importers. The
// helper `clamp_speed` is two guarded assignments on purpose (the Slang of a plain `if` is what is compiled).
#[allow(clippy::manual_clamp)]
#[path = "parts/shared_lib.rs"]
pub mod shared;
