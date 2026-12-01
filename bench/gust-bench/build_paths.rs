/// The in-repository paths (from the repository root) that are inputs of the bench binaries. This one list is
/// `include!`d by `build.rs` and by `src/meta.rs`, and drives all three uses of it: the `rerun-if-changed` watches, the
/// source-tree ids embedded at build time (`git rev-parse HEAD:<path>`) and the same `git rev-parse HEAD:<path>` calls
/// at run time. The header of `build.rs` says why each path is here.
pub const COVERED_PATHS: [&str; 6] = [
    "crates",
    "bench",
    "Cargo.toml",
    "rust-toolchain.toml",
    ".cargo",
    "tests/fixtures",
];
