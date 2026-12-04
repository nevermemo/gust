//! The control-flow checks of the restricted-body visitor: `if`, `match`, `let` expressions, loops, blocks,
//! ranges, jumps and `.await`.
//!
//! `visit_impl` delegates its `visit_expr_if`, `visit_expr_match`, `visit_expr_let`, `visit_expr_loop`,
//! `visit_expr_for_loop`, `visit_block`, `visit_expr_while`, `visit_expr_range`, `visit_expr_break`,
//! `visit_expr_continue` and `visit_expr_await` to the methods here.

use super::*;

impl RestrictedVisitor {
    pub(super) fn check_expr_if(&mut self, expression: &syn::ExprIf) {
        let syn::Expr::Let(binding) = expression.cond.as_ref() else {
            visit::visit_expr_if(self, expression);
            return;
        };
        let name = option_pattern(&binding.pat).or_else(|| result_pattern(&binding.pat));
        let Some(name) = name else {
            self.reject(
                Code::IfLetPattern,
                &binding.pat,
                "`if let` supports only the `Some(identifier)` or `Ok(identifier)` pattern",
            );
            return;
        };
        let text = name.ident.unraw().to_string();
        if self.is_parameter_name(&text) {
            self.reject(
                Code::ShadowedParameter,
                name,
                "GPU locals cannot shadow resource or dispatch-thread parameters",
            );
            return;
        }
        // `if let Some(mut v) = Some(7)` binds a local of the scrutinee's payload type, which is as untyped as the
        // initializer of a `let` (GUST-E0326).
        if let Some(literal) = unsuffixed_literal_only(&binding.expr) {
            self.reject(
                Code::UnsuffixedLiteralLet,
                literal,
                "an integer literal without a suffix or a type annotation gives the bound value no type of its own: \
                 Slang types it `int` while rustc infers the type from the later uses, so the two can differ; add a \
                 suffix (`Some(7u32)`)",
            );
            return;
        }
        self.visit_pat_ident(name);
        self.visit_expr(&binding.expr);
        // The bound name is not an enum value inside the block (it may shadow one), and the outer meaning returns after.
        let outer = self.enum_values.clone();
        let outer_tuples = self.tuple_values.clone();
        self.enum_values.remove(&text);
        self.tuple_values.remove(&text);
        self.visit_block(&expression.then_branch);
        self.enum_values = outer;
        self.tuple_values = outer_tuples;
        if let Some((_, alternative)) = &expression.else_branch {
            self.visit_expr(alternative);
        }
    }

    pub(super) fn check_expr_match(&mut self, expression: &syn::ExprMatch) {
        // Reached for a `match` anywhere but a statement or the initializer of a `let` (`visit_local`): an argument, an
        // operand, an assigned value, a `return`, a bound.
        if self.reject_tuple_scrutinee(expression) {
            return;
        }
        if is_switch_match(expression) {
            self.reject(
                Code::ValueMatchForm,
                expression,
                "a `match` that gives a value is accepted only as the initializer of a typed `let` (or of an untyped `let` whose arms show the type): `let x: u32 = match e { E::A => 1u32, _ => 2u32 };`; bind it to a typed local first, then use the local",
            );
            return;
        }
        self.reject(
            Code::MatchAsValue,
            expression,
            "a `match` on a `Result` is supported only as a statement, not as a value",
        );
    }

    pub(super) fn check_expr_let(&mut self, expression: &syn::ExprLet) {
        // Reached only outside the direct `if let` condition position.
        self.reject(
            Code::IfLetPosition,
            expression,
            "`if let` is supported only as `if let Some(x) = value { .. }` or `if let Ok(x) = value { .. }`; let chains and other let positions are not",
        );
    }

    pub(super) fn check_expr_loop(&mut self, expression: &syn::ExprLoop) {
        self.reject(
            Code::LoopNotSupported,
            expression,
            "`loop` is not supported: its trip count is not fixed at entry, so a GPU thread could never be proven to terminate; use `for i in start..end`",
        );
    }

    pub(super) fn check_expr_for_loop(&mut self, expression: &syn::ExprForLoop) {
        if let Some(label) = &expression.label {
            self.reject(
                Code::LoopLabel,
                label,
                "loop labels are not supported in the Rust-to-Slang subset; restructure with a flag or a helper return",
            );
            return;
        }
        let variable = match loop_variable(&expression.pat) {
            Ok(variable) => variable,
            Err((code, message)) => {
                self.reject(code, &expression.pat, message);
                return;
            }
        };
        if let Some(variable) = variable {
            let name = variable.ident.unraw().to_string();
            if self.is_parameter_name(&name) {
                self.reject(
                    Code::ShadowedParameter,
                    variable,
                    "GPU locals cannot shadow resource or dispatch-thread parameters",
                );
                return;
            }
            self.visit_pat_ident(variable);
        }
        let (start, end) = match range_bounds(&expression.expr) {
            Ok(bounds) => bounds,
            Err((code, message)) => {
                self.reject(code, &expression.expr, message);
                return;
            }
        };
        for bound in [start, end] {
            if is_unsuffixed_integer_literal(bound) {
                self.reject(
                    Code::UnsuffixedLoopBound,
                    bound,
                    "integer-literal loop bounds need an explicit `u32`/`i32` suffix so the Slang counter type matches rustc's inference",
                );
                return;
            }
        }
        // The emitted loop evaluates the end bound before the start bound (spike M9.s0 P9, measured on both targets),
        // where Rust evaluates the start first: a bound that changes a value is refused, not reordered (GUST-E0421).
        for bound in [start, end] {
            if let Some(call) = first_mutating_call(&self.methods, bound) {
                self.reject(
                    Code::ForBoundSideEffect,
                    call,
                    &format!(
                        "the bound of a `for` range calls `.{}(..)`, which takes `&mut self`: the Slang loop evaluates its end bound before its start bound, so the order of the effects would differ from Rust's; call the method before the loop and use the value (`let n = c.next(); for i in 0u32..n {{ .. }}`)",
                        call.method.unraw()
                    ),
                );
                return;
            }
            if let Some(call) = first_closure_call(&self.closures, bound) {
                self.reject(
                    Code::ForBoundSideEffect,
                    call,
                    &format!(
                        "the bound of a `for` range calls the closure `{}`: the Slang loop evaluates its end bound before its start bound, and the dialect keeps the bounds of a loop to plain values; compute the value before the loop (`let n = {}(..); for i in 0u32..n {{ .. }}`)",
                        call.func.to_token_stream(),
                        call.func.to_token_stream()
                    ),
                );
                return;
            }
        }
        self.visit_expr(start);
        self.visit_expr(end);
        self.loop_depth += 1;
        let outer = self.enum_values.clone();
        let outer_tuples = self.tuple_values.clone();
        if let Some(variable) = variable {
            self.enum_values.remove(&variable.ident.unraw().to_string());
            self.tuple_values
                .remove(&variable.ident.unraw().to_string());
        }
        self.visit_block(&expression.body);
        self.enum_values = outer;
        self.tuple_values = outer_tuples;
        self.loop_depth -= 1;
    }

    pub(super) fn check_block(&mut self, block: &syn::Block) {
        // An enum local lives to the end of its block: a `let` inside it that shadows an outer name is forgotten after,
        // and a shadow of a value parameter ends with its block too (the parameter is a by-value `in` again).
        let outer = self.enum_values.clone();
        let outer_tuples = self.tuple_values.clone();
        let outer_closures = self.closures.clone();
        let outer_value_params = self.value_params.clone();
        visit::visit_block(self, block);
        self.enum_values = outer;
        self.tuple_values = outer_tuples;
        self.closures = outer_closures;
        self.value_params = outer_value_params;
    }

    pub(super) fn check_expr_while(&mut self, expression: &syn::ExprWhile) {
        self.reject(
            Code::WhileNotSupported,
            expression,
            "`while` loops are not supported: the trip count is not fixed at entry, so a GPU thread could never be proven to terminate; use `for i in start..end` with a `break`",
        );
    }

    pub(super) fn check_expr_range(&mut self, expression: &syn::ExprRange) {
        // `visit_expr_for_loop` reads its bounds directly, so this is reached only
        // for a range used as a value.
        self.reject(
            Code::RangeAsValue,
            expression,
            "ranges are supported only as the iterable of a `for` loop",
        );
    }

    pub(super) fn check_expr_break(&mut self, expression: &syn::ExprBreak) {
        // Statement-position jumps are handled in `visit_stmt`.
        self.reject(
            Code::JumpAsValue,
            expression,
            "`break` and `continue` are supported only as statements, not as values",
        );
    }

    pub(super) fn check_expr_continue(&mut self, expression: &syn::ExprContinue) {
        self.reject(
            Code::JumpAsValue,
            expression,
            "`break` and `continue` are supported only as statements, not as values",
        );
    }

    pub(super) fn check_expr_await(&mut self, expression: &syn::ExprAwait) {
        self.reject(
            Code::Await,
            expression,
            "await is CPU-only and cannot appear in GPU code",
        );
    }
}
