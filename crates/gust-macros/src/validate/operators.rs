//! The operator and cast checks of the restricted-body visitor: binary and unary operators, assignments and `as` casts.
//!
//! `visit_impl` delegates its `visit_expr_cast`, `visit_expr_assign`, `visit_expr_binary` and `visit_expr_unary` to
//! the methods here.

use super::*;

impl RestrictedVisitor {
    pub(super) fn check_expr_cast(&mut self, cast: &syn::ExprCast) {
        // `i as usize` is the index of an array (slice m9.r1) and nothing else: the dialect has no `usize` value.
        if matches!(peel_type(&cast.ty), syn::Type::Path(path)
            if path.qself.is_none() && crate::names::path_is(&path.path, "usize"))
        {
            if self.index_depth == 0 {
                self.reject(
                    Code::UsizeOutsideIndex,
                    cast,
                    "`as usize` is accepted inside the brackets of an array index only (`a[i as usize]`): the dialect has no `usize` value, so keep the number in a `u32`",
                );
                return;
            }
            if self.enum_of(&cast.expr).is_some() {
                self.reject(
                    Code::EnumShape,
                    cast,
                    "an enum casts to its repr type only: write `e as u32 as usize` in an index",
                );
                return;
            }
            self.visit_expr(&cast.expr);
            return;
        }
        // `a.len() as u32`: the one place the `usize` length of an array may stand outside an index.
        if let syn::Expr::MethodCall(call) = peel_expr(&cast.expr)
            && crate::names::ident_is(&call.method, "len")
        {
            self.len_casts.insert(std::ptr::from_ref(call) as usize);
        }
        if let Some(enum_name) = self.enum_of(&cast.expr) {
            let repr = self.methods.enums[&enum_name].repr_name();
            let target = match cast.ty.as_ref() {
                syn::Type::Path(path) => {
                    path.path.get_ident().map(|ident| ident.unraw().to_string())
                }
                _ => None,
            };
            let matches_repr = target.as_deref().is_some_and(|target| {
                target == repr
                    || (repr == "u32" && target == "uint")
                    || (repr == "i32" && target == "int")
            });
            if !matches_repr {
                self.reject(
                    Code::EnumShape,
                    &cast.ty,
                    &format!(
                        "an enum casts to its repr type only: `{enum_name}` is `#[repr({repr})]`, so write `as {repr}`"
                    ),
                );
                return;
            }
            self.visit_expr(&cast.expr);
            return;
        }
        let supported = match cast.ty.as_ref() {
            syn::Type::Path(path) => path
                .path
                .get_ident()
                .is_some_and(|ident| CAST_TARGETS.contains(&ident.unraw().to_string().as_str())),
            _ => false,
        };
        if !supported {
            self.reject(
                Code::UnsupportedCastTarget,
                &cast.ty,
                "casts are supported only to the 32-bit scalar types `f32`/`float`, `i32`/`int`, and `u32`/`uint`",
            );
            return;
        }
        visit::visit_expr_cast(self, cast);
    }

    pub(super) fn check_expr_assign(&mut self, assign: &syn::ExprAssign) {
        if self.reject_mutating_in_place(&assign.left) {
            return;
        }
        if self.reject_stale_index(&assign.left, &assign.right) {
            return;
        }
        visit::visit_expr_assign(self, assign);
    }

    pub(super) fn check_expr_binary(&mut self, binary: &syn::ExprBinary) {
        // A constant shift amount of the bit width (32, every integer of the dialect is 32 bits) or more: rustc refuses
        // it (deny-by-default `arithmetic_overflow`), and naga rejects the WGSL, so the macro refuses it. A run-time
        // amount stays and masks on the GPU (KM-04).
        if matches!(
            binary.op,
            syn::BinOp::Shl(_)
                | syn::BinOp::Shr(_)
                | syn::BinOp::ShlAssign(_)
                | syn::BinOp::ShrAssign(_)
        ) && let Some(amount) = constant_shift_amount(&binary.right)
            && !(0..32).contains(&amount)
        {
            let operator = match binary.op {
                syn::BinOp::Shl(_) | syn::BinOp::ShlAssign(_) => "<<",
                _ => ">>",
            };
            let shown = if amount == i128::MAX {
                "larger than any integer".to_string()
            } else {
                amount.to_string()
            };
            self.reject(
                Code::ShiftAmountOutOfRange,
                &binary.right,
                &format!(
                    "the constant shift amount {shown} is outside 0..32, the width of a 32-bit integer: rustc refuses it (`arithmetic_overflow`) and WGSL refuses it (a constant shift amount must be below the width); use an amount in 0..32, or write the mask yourself (`x {operator} (amount & 31)`) if wrapping is wanted"
                ),
            );
            return;
        }
        // Comparing tuples is a scope choice of slice m9.t, not a limit of Slang (review m9.t S1: slangc lowers `==` and
        // the orderings of a `Tuple` with Rust's semantics, NaN included): a comparison of a visible tuple is refused
        // until a later slice admits it with GPU cases. A tuple behind an unseen name is judged by slangc.
        if matches!(
            binary.op,
            syn::BinOp::Eq(_)
                | syn::BinOp::Ne(_)
                | syn::BinOp::Lt(_)
                | syn::BinOp::Le(_)
                | syn::BinOp::Gt(_)
                | syn::BinOp::Ge(_)
        ) && (self.is_tuple_expr(&binary.left) || self.is_tuple_expr(&binary.right))
        {
            self.reject(
                Code::TupleShape,
                binary,
                "comparisons on tuples are not supported yet: compare the elements (`a.0 == b.0 && a.1 == b.1`)",
            );
            return;
        }
        // The place of an assignment or compound assignment, and the value of `*=` in a module that names a matrix
        // (lowered to `place = __gust_mul(place, value)`), evaluate a `&mut self` call in another order than Rust
        // (GUST-E0421, review m9.a2 M1). A field place with no index, `c.n += c.bump()`, matches Rust and stays (an indexed place does not: see `reject_stale_index`).
        let is_assign_op = matches!(
            binary.op,
            syn::BinOp::AddAssign(_)
                | syn::BinOp::SubAssign(_)
                | syn::BinOp::MulAssign(_)
                | syn::BinOp::DivAssign(_)
                | syn::BinOp::RemAssign(_)
                | syn::BinOp::BitXorAssign(_)
                | syn::BinOp::BitAndAssign(_)
                | syn::BinOp::BitOrAssign(_)
                | syn::BinOp::ShlAssign(_)
                | syn::BinOp::ShrAssign(_)
        );
        if is_assign_op && self.reject_mutating_in_place(&binary.left) {
            return;
        }
        if is_assign_op && self.reject_stale_index(&binary.left, &binary.right) {
            return;
        }
        // `/=` and `%=` lower to the `inout` helpers `__gust_div_assign` and `__gust_rem_assign`, and slangc computes
        // the index of an indexed place before the value: `out[c.n] /= c.next()` would change another element than
        // Rust (re-check m9.a2 R1). `^=` is the plain operator since m14.xorrm and stays in the rule only as a
        // conservative refusal until its evaluation order is measured (the difftest generator mirrors it in
        // `array_gen.rs`). A place with no index (`e.n /= e.bump()`) has no address to compute early and stays accepted.
        if matches!(
            binary.op,
            syn::BinOp::DivAssign(_) | syn::BinOp::RemAssign(_) | syn::BinOp::BitXorAssign(_)
        ) && place_has_index(&binary.left)
            && let Some(call) = first_mutating_call(&self.methods, &binary.right)
        {
            self.reject(
                Code::ForBoundSideEffect,
                call,
                &format!(
                    "the value of `/=`, `%=` or `^=` on an indexed place calls `.{}(..)`, which takes `&mut self`: Slang computes the index before the call (`/=` and `%=` lower to an `inout` helper; `^=` stays in this rule until its order is measured), so another element than Rust's would change; call the method first (`let v = c.next(); out[i] /= v;`)",
                    call.method.unraw()
                ),
            );
            return;
        }
        if self.methods.matrix
            && matches!(binary.op, syn::BinOp::MulAssign(_))
            && let Some(call) = first_mutating_call(&self.methods, &binary.right)
        {
            self.reject(
                Code::ForBoundSideEffect,
                call,
                &format!(
                    "the value of `*=` calls `.{}(..)`, which takes `&mut self`: in a module that names a matrix `*=` is lowered to `place = __gust_mul(place, value)`, which reads the place before the call; write `let v = ..; x = x * v;`",
                    call.method.unraw()
                ),
            );
            return;
        }
        let is_div_or_rem = matches!(
            binary.op,
            syn::BinOp::Div(_)
                | syn::BinOp::Rem(_)
                | syn::BinOp::DivAssign(_)
                | syn::BinOp::RemAssign(_)
        );
        if is_div_or_rem && is_literal_zero(&binary.right) {
            self.reject(
                Code::DivisionByLiteralZero,
                binary,
                "integer division or modulo by a literal zero has no portable GPU result; guard the divisor before dividing",
            );
            return;
        }
        visit::visit_expr_binary(self, binary);
    }

    pub(super) fn check_expr_unary(&mut self, expression: &syn::ExprUnary) {
        // `*x` dereferences a reference, and no value of the dialect is one (`&self` is lowered to `this`, which is not
        // a pointer), so Slang would be handed `*this`: refused here with the code of an unsupported expression.
        let before = self.errors.count();
        visit::visit_expr_unary(self, expression);
        // The operand is judged first (`*u` on a whole uniform is GUST-E0321), and the dereference only when nothing
        // in the operand was refused, so one expression gives one report.
        let after = self.errors.count();
        if matches!(expression.op, syn::UnOp::Deref(_)) && before == after {
            self.reject(
                Code::UnsupportedExpression,
                expression,
                "the dereference `*` is not part of the Rust-to-Slang value model: use the value (`self.field`, a local copy) instead of `*self`",
            );
        }
    }
}
