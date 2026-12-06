//! The statement and local checks of the restricted-body visitor: a statement `s` and a `let` binding.
//!
//! `visit_impl` delegates its `visit_stmt` and `visit_local` to the methods here.

use super::*;

impl RestrictedVisitor {
    pub(super) fn check_stmt(&mut self, statement: &syn::Stmt) {
        match statement {
            // `gpu_assert!(condition);` (m14.g3a1): one expression, in a kernel body only; the condition is judged like
            // any other expression of the body, with the switch on or off.
            syn::Stmt::Macro(item) if crate::slang::debug::is_assert(&item.mac) => {
                if !self.in_kernel {
                    self.reject(
                        Code::GpuAssertPlace,
                        item,
                        "`gpu_assert!` stands in the body of a kernel only, not in a helper, a method or a closure: \
                         assert in the kernel, on the value the helper returned",
                    );
                    return;
                }
                match crate::slang::debug::parse_assert(&item.mac) {
                    Ok(condition) => {
                        // The barrier and uniformity rules read the syntax tree, not the tokens of a macro, so a call
                        // they govern is refused here instead of slipping past them under the switch.
                        if let Some(name) = super::barrier::synchronising_call(&condition) {
                            self.errors.push(crate::diagnostics::error(
                                Code::GpuAssertForm,
                                &item.mac,
                                format!(
                                    "a `gpu_assert!` condition cannot call `{name}`: the barrier and subgroup rules do \
                                     not see inside it; compute the value in a `let` before the assert"
                                ),
                            ));
                            return;
                        }
                        // A block in the condition has no lowering of its own, so a jump out of it has no meaning
                        // that holds in both builds (m14.g3a2).
                        if let Some(word) = crate::slang::debug::escaping_exit(&condition) {
                            self.errors.push(crate::diagnostics::error(
                                Code::GpuAssertForm,
                                &item.mac,
                                format!(
                                    "a `gpu_assert!` condition cannot `{word}` out of itself: it is a test that gives \
                                     a value, not a statement; compute the value in a `let` before the assert"
                                ),
                            ));
                            return;
                        }
                        let before = self.errors.count();
                        self.visit_expr(&condition);
                        // With the guards on the emitter's table holds the `Workgroup<[T; N]>` parameters too, never
                        // over a name the function binds itself (m14.wgcmp).
                        let mut lengths = self.array_lens.clone();
                        for (name, length) in &self.workgroup_lens {
                            lengths.entry(name.clone()).or_insert(*length);
                        }
                        // What the emitter refuses in a condition with the switch on is refused with it off too
                        // (m14.g3a2): the build must accept the same asserts either way.
                        if self.errors.count() == before
                            && let Err(error) = crate::slang::debug::check_condition(
                                &condition,
                                &lengths,
                                &self.methods.array_fields,
                            )
                        {
                            self.errors.push(error);
                        }
                    }
                    Err(error) => self.errors.push(error),
                }
            }
            // `gpu_log!("format", arguments..);` (m14.g4log): in a kernel body only, each argument judged like any
            // other expression of the body, with the switch on or off.
            syn::Stmt::Macro(item) if crate::slang::debug::is_log(&item.mac) => {
                if !self.in_kernel {
                    self.reject(
                        Code::GpuLogPlace,
                        item,
                        "`gpu_log!` stands in the body of a kernel only, not in a helper, a method or a closure: log \
                         in the kernel, on the value the helper returned",
                    );
                    return;
                }
                match crate::slang::debug::parse_log(&item.mac) {
                    Ok(call) => {
                        for argument in &call.arguments {
                            if let Some(name) = super::barrier::synchronising_call(argument) {
                                self.errors.push(crate::diagnostics::error(
                                    Code::GpuLogForm,
                                    &item.mac,
                                    format!(
                                        "a `gpu_log!` argument cannot call `{name}`: the barrier and subgroup rules \
                                         do not see inside it; compute the value in a `let` before the log"
                                    ),
                                ));
                                return;
                            }
                            if let Some(word) = crate::slang::debug::escaping_exit(argument) {
                                self.errors.push(crate::diagnostics::error(
                                    Code::GpuLogForm,
                                    &item.mac,
                                    format!(
                                        "a `gpu_log!` argument cannot `{word}` out of itself: it is a value, not a \
                                         statement; compute the value in a `let` before the log"
                                    ),
                                ));
                                return;
                            }
                        }
                        let before = self.errors.count();
                        for argument in &call.arguments {
                            self.visit_expr(argument);
                        }
                        let mut lengths = self.array_lens.clone();
                        for (name, length) in &self.workgroup_lens {
                            lengths.entry(name.clone()).or_insert(*length);
                        }
                        if self.errors.count() == before {
                            for argument in &call.arguments {
                                if let Err(error) = crate::slang::debug::check_condition(
                                    argument,
                                    &lengths,
                                    &self.methods.array_fields,
                                ) {
                                    self.errors.push(error);
                                    break;
                                }
                            }
                        }
                    }
                    Err(error) => self.errors.push(error),
                }
            }
            syn::Stmt::Expr(syn::Expr::Match(expression), None)
                if is_switch_match(expression)
                    && self.body_tail_match == Some(std::ptr::from_ref(expression) as usize)
                    && expression.arms.iter().any(|arm| match arm.body.as_ref() {
                        syn::Expr::Block(body) => value_tail(&body.block).is_some(),
                        _ => true,
                    }) =>
            {
                self.reject(
                    Code::ValueMatchForm,
                    expression,
                    "a `match` that gives a value is accepted only as the initializer of a typed `let`, not as the tail of a function (an untyped `let` whose arms show the type takes it too): `let x: u32 = match e { E::A => 1u32, _ => 2u32 }; x`; bind it to a typed local first, then return the local",
                );
            }
            syn::Stmt::Expr(syn::Expr::Match(expression), _) if is_switch_match(expression) => {
                self.check_switch_match(expression, MatchForm::Statement);
            }
            syn::Stmt::Expr(syn::Expr::Match(expression), semicolon) => {
                if self.reject_tuple_scrutinee(expression) {
                    return;
                }
                let (ok_name, _, err_name, _) = match result_match_arms(expression) {
                    Ok(arms) => arms,
                    Err(error) => {
                        self.errors.push(error);
                        return;
                    }
                };
                if semicolon.is_none() {
                    self.reject(
                        Code::MatchNeedsSemicolon,
                        expression,
                        "Result match is supported only as a statement; terminate it with `;`",
                    );
                    return;
                }
                if !self.is_known_result(&expression.expr) {
                    self.reject(
                        Code::MatchScrutinee,
                        &expression.expr,
                        "statement match is supported only for a known `Result<T, T>` local, parameter, or same-module helper call",
                    );
                    return;
                }
                for name in [ok_name, err_name] {
                    let text = name.ident.unraw().to_string();
                    if self.is_parameter_name(&text) {
                        self.reject(
                            Code::ShadowedParameter,
                            name,
                            "GPU locals cannot shadow resource or dispatch-thread parameters",
                        );
                        return;
                    }
                    self.visit_pat_ident(name);
                }
                self.visit_expr(&expression.expr);
                for arm in &expression.arms {
                    let syn::Expr::Block(body) = arm.body.as_ref() else {
                        unreachable!("result_match_arms checked block bodies");
                    };
                    self.visit_block(&body.block);
                }
            }
            syn::Stmt::Expr(syn::Expr::Call(call), semicolon) if is_barrier_call(call) => {
                if !call.args.is_empty() || semicolon.is_none() {
                    self.reject(
                        Code::BarrierForm,
                        call,
                        "`workgroup_barrier()` takes no arguments and is a statement ending in `;`",
                    );
                }
            }
            // The statement form ends in `;`. An unterminated call is a block's value (a branch, an arm, a block
            // initializer) and falls through to the generic visitor, which refuses an atomic call there with
            // `GUST-E0606` (m14.iftail).
            syn::Stmt::Expr(syn::Expr::Call(call), Some(_)) => {
                if let syn::Expr::Path(path) = call.func.as_ref()
                    && let Some(op) = atomic_operation_name(path)
                {
                    self.validate_atomic(op, call);
                    return;
                }
                visit::visit_stmt(self, statement);
            }
            syn::Stmt::Expr(syn::Expr::Break(jump), _) => {
                if let Some(value) = &jump.expr {
                    self.reject(
                        Code::BreakWithValue,
                        value,
                        "`break` with a value is not supported",
                    );
                    return;
                }
                self.check_jump(jump, jump.label.as_ref(), "break");
            }
            syn::Stmt::Expr(syn::Expr::Continue(jump), _) => {
                self.check_jump(jump, jump.label.as_ref(), "continue");
            }
            _ => visit::visit_stmt(self, statement),
        }
    }

    pub(super) fn check_local(&mut self, local: &syn::Local) {
        if let Some((tuple, annotation)) = crate::slang::tuple_pattern(&local.pat) {
            self.visit_tuple_local(local, tuple, annotation);
            return;
        }
        if let Ok((pattern, _)) = crate::slang::local_binding(&local.pat) {
            let name = pattern.ident.unraw().to_string();
            if self.is_parameter_name(&name) {
                self.reject(
                    Code::ShadowedParameter,
                    local,
                    "GPU locals cannot shadow resource or dispatch-thread parameters",
                );
                return;
            }
            // A local of the name of a value parameter is a binding of its own: `let mut p = p;` is how a `&mut self`
            // method gets a place to work on (the rule is by name; `visit_block` restores the set when the block of the shadow ends).
            self.value_params.remove(&pattern.ident.unraw().to_string());
        }
        if crate::slang::local_binding(&local.pat).is_err() {
            self.reject(
                Code::LetNeedsIdentifier,
                local,
                "GPU let bindings require a single identifier",
            );
            return;
        }
        if local
            .init
            .as_ref()
            .is_some_and(|initial| initial.diverge.is_some())
        {
            self.reject(
                Code::LetElse,
                local,
                "let-else requires control-flow lowering and is not supported yet",
            );
            return;
        }
        // `let f = |x: T| -> R { .. };` (slice m9.c): the name is bound and the body is not visited here. The closure
        // pass of `validate_function` judges the form, the names, the captures and the body as the body of a helper,
        // once this visit found nothing else.
        if let Some((pattern, closure)) = crate::slang::closure_binding(local) {
            let key = pattern.ident.unraw().to_string();
            if let syn::ReturnType::Type(_, ty) = &closure.output {
                if let Some(name) = enum_type_name(ty, &self.methods.enums) {
                    self.methods.enum_returns.insert(key.clone(), name);
                }
                if is_tuple_type(ty) {
                    self.methods.tuple_returns.insert(key.clone());
                }
                if matches!(ty.as_ref(), syn::Type::Path(path) if result_payload(path).is_some()) {
                    self.result_helpers.insert(key.clone());
                }
            }
            self.enum_values.remove(&key);
            self.tuple_values.remove(&key);
            self.closures.insert(key);
            return;
        }
        if matches!(local.pat, syn::Pat::Ident(_))
            && let Some(literal) = local
                .init
                .as_ref()
                .and_then(|initial| unsuffixed_literal_only(&initial.expr))
        {
            self.reject(
                Code::UnsuffixedLiteralLet,
                literal,
                "an integer literal without a suffix or a type annotation gives the local no type of its own: Slang \
                 types it `int` while rustc infers the type from the later uses, so the two can differ; add a suffix \
                 (`0u32`, `0i32`) or a type annotation (`let x: u32 = 0;`)",
            );
            return;
        }
        if let Some(value_match) = local
            .init
            .as_ref()
            .and_then(|initial| switch_match_of(&initial.expr))
        {
            // The value form (slices m9.e2 and m13.matchu): the initializer of a `let`, and of nothing else. Whether
            // an untyped `let` has a type its arms show is decided where the type is inferred, when Slang is emitted.
            self.visit_pat(&local.pat);
            self.check_switch_match(value_match, MatchForm::Value);
        } else if let Some((op, call)) = local
            .init
            .as_ref()
            .and_then(|initial| fetch_value_call(&initial.expr))
        {
            // The old value of `atomic_add` or `atomic_exchange` (slices m11.fetch, m14.xchg): the whole initializer
            // of a `let`, and nothing else. In any other position the value stays refused (`GUST-E0606`).
            self.visit_pat(&local.pat);
            self.validate_atomic(op, call);
        } else {
            visit::visit_local(self, local);
        }
        // The enum a local holds (by name; a rebinding to anything else forgets it).
        if let Ok((binding, _)) = crate::slang::local_binding(&local.pat) {
            let annotated = match &local.pat {
                syn::Pat::Type(typed) => enum_type_name(&typed.ty, &self.methods.enums),
                _ => None,
            };
            let held = annotated.or_else(|| {
                local
                    .init
                    .as_ref()
                    .and_then(|initial| self.enum_of(&initial.expr))
            });
            let key = binding.ident.unraw().to_string();
            match held {
                Some(enum_name) => {
                    self.enum_values.insert(key.clone(), enum_name);
                }
                None => {
                    self.enum_values.remove(&key);
                }
            }
            // The tuple a local holds (by name, like the enum): an annotation or a visible tuple initializer.
            let tuple_held = matches!(&local.pat, syn::Pat::Type(typed) if is_tuple_type(&typed.ty))
                || local
                    .init
                    .as_ref()
                    .is_some_and(|initial| self.is_tuple_expr(&initial.expr));
            if tuple_held {
                self.tuple_values.insert(key);
            } else {
                self.tuple_values.remove(&key);
            }
        }
        let (pattern, annotated_result) = match &local.pat {
            syn::Pat::Ident(pattern) => (pattern, false),
            syn::Pat::Type(typed) => {
                let syn::Pat::Ident(pattern) = typed.pat.as_ref() else {
                    return;
                };
                let result = matches!(typed.ty.as_ref(), syn::Type::Path(path) if result_payload(path).is_some());
                (pattern, result)
            }
            _ => return,
        };
        let initialized_result = local
            .init
            .as_ref()
            .is_some_and(|initial| self.is_known_result(&initial.expr));
        if annotated_result || initialized_result {
            self.result_values.insert(pattern.ident.unraw().to_string());
        }
    }
}
