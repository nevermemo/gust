//! `#[differentiable]` on a helper function (m15.adsupport, D345; provisional, D344).
//!
//! The attribute is a marker the module reads and the expansion strips, as it does `#[kernel]`: the Rust twin sees an
//! ordinary function. It asks the emitter for `[Differentiable]` on the helper, `[MaxIters(n)]` on its loops and the
//! differentiable forms of the float helpers the module defines (`slang/differentiable.rs`). This file judges where the
//! marker may stand and counts the trips of a literal range; a loop whose bounds are not literals is refused by the
//! emitter (GUST-E0818), which is where the bound is turned into text.

use super::*;

/// Whether `attribute` is `#[differentiable]` by its plain name: the module macro reads it by name, like `#[kernel]`,
/// so a path spelling (`#[gust::differentiable]`) is not a form of it.
pub(crate) fn is_differentiable(attribute: &syn::Attribute) -> bool {
    attribute.path().is_ident("differentiable")
}

/// Whether `function` carries `#[differentiable]`.
pub(crate) fn has_differentiable(function: &syn::ItemFn) -> bool {
    function.attrs.iter().any(is_differentiable)
}

/// Whether any helper function of the module items is `#[differentiable]`.
pub(crate) fn module_has_differentiable(items: &[syn::Item]) -> bool {
    items
        .iter()
        .any(|item| matches!(item, syn::Item::Fn(function) if has_differentiable(function)))
}

/// The value of an integer literal, parentheses looked through, with a unary minus in front of it allowed
/// (`-4i32`, `-(4i32)`): `None` for anything else.
fn literal_value(expression: &syn::Expr) -> Option<i64> {
    match crate::names::peel_expr(expression) {
        syn::Expr::Lit(literal) => match &literal.lit {
            syn::Lit::Int(number) => number.base10_parse::<i64>().ok(),
            _ => None,
        },
        syn::Expr::Unary(unary) if matches!(unary.op, syn::UnOp::Neg(_)) => {
            literal_value(&unary.expr)?.checked_neg()
        }
        _ => None,
    }
}

/// The number of trips of `start..end` when both bounds are integer literals (parentheses looked through, a negated
/// literal allowed), at least 1: the number is an upper bound for `[MaxIters(n)]`, so an empty or reversed range still
/// gets 1. `None` for any other bound, and for a number that does not fit a `u32`.
pub(crate) fn literal_trip_count(start: &syn::Expr, end: &syn::Expr) -> Option<u32> {
    let trips = literal_value(end)?.checked_sub(literal_value(start)?)?;
    u32::try_from(trips.max(1)).ok()
}

/// The marker where it may not stand: GUST-E0770. It is accepted on a non-generic helper function of the module, with
/// no arguments, and nowhere else: not on a kernel (a kernel is the entry point, which slangc cannot differentiate), a
/// method, a struct, an enum, a trait, an `impl` block or a constant.
pub(super) fn check_placement(items: &[syn::Item]) -> syn::Result<()> {
    let refuse = |attribute: &syn::Attribute, message: &str| {
        Err(diagnostics::error(
            Code::DifferentiablePlacement,
            attribute,
            message,
        ))
    };
    let elsewhere = |attributes: &[syn::Attribute], what: &str| -> syn::Result<()> {
        match attributes
            .iter()
            .find(|attribute| is_differentiable(attribute))
        {
            Some(attribute) => refuse(
                attribute,
                &format!(
                    "`#[differentiable]` goes on a helper function of the module, not on {what}"
                ),
            ),
            None => Ok(()),
        }
    };
    for item in items {
        match item {
            syn::Item::Fn(function) => {
                let Some(attribute) = function.attrs.iter().find(|a| is_differentiable(a)) else {
                    continue;
                };
                if function
                    .attrs
                    .iter()
                    .any(|attribute| attribute.path().is_ident("kernel"))
                {
                    return refuse(
                        attribute,
                        "`#[differentiable]` goes on a helper function, not on a `#[kernel]`: the entry point is not differentiated",
                    );
                }
                if !matches!(attribute.meta, syn::Meta::Path(_)) {
                    return refuse(
                        attribute,
                        "`#[differentiable]` takes no arguments: write it bare",
                    );
                }
                if !function.sig.generics.params.is_empty() {
                    return refuse(
                        attribute,
                        "a generic helper cannot be `#[differentiable]` yet: write a concrete helper",
                    );
                }
            }
            syn::Item::Struct(item) => elsewhere(&item.attrs, "a struct")?,
            syn::Item::Enum(item) => elsewhere(&item.attrs, "an enum")?,
            syn::Item::Const(item) => elsewhere(&item.attrs, "a constant")?,
            syn::Item::Trait(item) => {
                elsewhere(&item.attrs, "a trait")?;
                for member in &item.items {
                    if let syn::TraitItem::Fn(method) = member {
                        elsewhere(&method.attrs, "a method")?;
                    }
                }
            }
            // The attribute on the block itself never gets here: an `impl` block takes documentation and lint
            // attributes only (GUST-E0115 `UnsupportedAttribute`, judged earlier). A `#[gpu_fn]` in the module is
            // GUST-E0716, also earlier.
            syn::Item::Impl(block) => {
                for member in &block.items {
                    if let syn::ImplItem::Fn(method) = member {
                        elsewhere(&method.attrs, "a method")?;
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}
