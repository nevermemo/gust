//! The emitted text slangc needs to differentiate a `#[differentiable]` helper (m15.adsupport, D345; provisional,
//! D344). Measured by the m15.autodiff spike on slangc 2026.22.1 (RTX 5090): a loop in a differentiated function needs
//! `[MaxIters(n)]` because GUST's bound is a local, E41022 refuses every callee that is not `[Differentiable]`, and
//! `trunc`, `round` and `signum` have no derivative.
//!
//! The text changes only where a function is marked: `[Differentiable]` and `[MaxIters(n)]` on the helper and its loops,
//! the float overloads of the helpers a module defines marked once the module has a marked helper, and `no_diff(..)`
//! around the calls that have no derivative. A module with no `#[differentiable]` helper is emitted byte for byte as it
//! was.

use std::cell::Cell;

use crate::{
    diagnostics::{self, Code},
    validate::differentiable::literal_trip_count,
};

thread_local! {
    /// Whether the helper being emitted is `#[differentiable]`. The emitter is a set of free functions, so the flag lives
    /// here (as the lowering flags do); [`DifferentiableScope`] sets it for the span of one helper.
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
}

/// Whether the function being emitted is `#[differentiable]`.
pub(super) fn active() -> bool {
    ACTIVE.with(Cell::get)
}

/// Sets [`ACTIVE`] for a scope and restores the previous value when dropped.
pub(super) struct DifferentiableScope(bool);

impl DifferentiableScope {
    pub(super) fn enter(next: bool) -> Self {
        Self(ACTIVE.with(|cell| cell.replace(next)))
    }
}

impl Drop for DifferentiableScope {
    fn drop(&mut self) {
        ACTIVE.with(|cell| cell.set(self.0));
    }
}

/// The attribute in front of a function that is being emitted: `[Differentiable] ` for a differentiable helper, else
/// nothing. It stands on the line of the signature, so no line of the table moves.
pub(super) fn function_prefix() -> &'static str {
    if active() { "[Differentiable] " } else { "" }
}

/// The attribute in front of a `for` of a differentiable helper: `[MaxIters(n)] ` with `n` the number of trips of its
/// literal range, on the line of the `for`. A range whose bounds are not both integer literals is GUST-E0818: slangc
/// needs a bound it can read, and GUST's own bound is a local. Nothing for any other function.
pub(super) fn loop_prefix(
    range: &syn::Expr,
    start: &syn::Expr,
    end: &syn::Expr,
) -> syn::Result<String> {
    if !active() {
        return Ok(String::new());
    }
    match literal_trip_count(start, end) {
        Some(trips) => Ok(format!("[MaxIters({trips})] ")),
        None => Err(diagnostics::error(
            Code::DifferentiableLoopBound,
            range,
            "a `for` in a `#[differentiable]` helper needs literal bounds (`0u32..4u32`): slangc must know a limit on the \
             trips, and the helper cannot name one that is a variable or a constant yet",
        )),
    }
}

/// `no_diff(call)` for a call without a derivative inside a differentiable helper (`round`, `signum`), else `call`.
pub(super) fn no_derivative(call: String) -> String {
    if active() {
        format!("no_diff({call})")
    } else {
        call
    }
}

/// `text` with `[Differentiable] ` in front of every line that defines the scalar overload `float __gust_<name>(float a`
/// (the overload `f32` takes in the division, product and negation tables). The vector rows are not marked: only the
/// scalar ones were measured.
pub(super) fn mark_scalar_float(text: &str, name: &str) -> String {
    let definition = format!("float __gust_{name}(float a");
    text.split_inclusive('\n')
        .map(|line| {
            if line.starts_with(&definition) {
                format!("[Differentiable] {line}")
            } else {
                line.to_owned()
            }
        })
        .collect()
}
