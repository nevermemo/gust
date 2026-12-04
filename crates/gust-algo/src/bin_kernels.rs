//! The binning kernels: the module of `tests/fixtures/bin.rs`, whose Slang is the golden `tests/fixtures/bin.slang` (the
//! one-invocation-per-element shape and the rules for a key past the number of cells are documented there).
//!
//! Public so a program can run a step on buffers of its own; the typed `call`, `submit` and `dispatch` of each kernel
//! are the generated ones. [`crate::bin::BinPlan`] is the supported surface.

include!("../../../tests/fixtures/bin.rs");

pub use self::bin::*;
