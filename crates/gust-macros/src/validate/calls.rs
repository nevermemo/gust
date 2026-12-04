//! The call checks of the restricted-body visitor: a call `f(..)` and a method call `x.m(..)`.
//!
//! `visit_impl` delegates its `visit_expr_call` and `visit_expr_method_call` to the methods here.

use super::*;

impl RestrictedVisitor {
    pub(super) fn check_expr_call(&mut self, call: &syn::ExprCall) {
        if matches!(peel_expr(&call.func), syn::Expr::Closure(_)) {
            self.reject(
                Code::ClosureValue,
                call,
                "a closure is accepted only as the initializer of a `let` and is then called as `f(a)`: bind it first (`let f = |x: f32| -> f32 { x };` and `f(1.0f32)`); it cannot be called where it is written",
            );
            return;
        }
        // `f(a, b)` where `f` is a closure bound by an earlier `let` (slice m9.c): the arguments are ordinary expressions,
        // evaluated left to right like a helper's. A closure that is named like a dialect callee or a helper is refused
        // by the closure pass (GUST-E0328), so the name decides here.
        if let syn::Expr::Path(path) = call.func.as_ref()
            && path.qself.is_none()
            && let Some(ident) = path.path.get_ident()
            && self.closures.contains(&ident.unraw().to_string())
        {
            for argument in &call.args {
                self.visit_expr(argument);
            }
            return;
        }
        if let syn::Expr::Path(path) = call.func.as_ref() {
            let contains_banned_name =
                path.path.segments.iter().any(|segment| {
                    BANNED_NAMES.contains(&segment.ident.unraw().to_string().as_str())
                });
            if contains_banned_name {
                self.reject(
                    Code::CpuOnlyName,
                    path,
                    "CPU-only library/type is not available inside a #[gpu_module] module",
                );
                return;
            }
            if is_qualified_math_path(&path.path) {
                self.reject(Code::QualifiedMathPath, path, QUALIFIED_MATH_PATH);
                return;
            }
            if crate::names::path_is(&path.path, "Some") {
                if call.args.len() != 1 {
                    self.reject(
                        Code::SomeArguments,
                        call,
                        "`Some` takes exactly one argument",
                    );
                    return;
                }
                if self.is_tuple_expr(&call.args[0]) {
                    self.reject(
                        Code::TupleShape,
                        &call.args[0],
                        "a tuple is not the payload of a `Some`: keep the optional value in a struct with named fields",
                    );
                    return;
                }
                // The callee is the prelude constructor, not a bare path value.
                self.visit_expr(&call.args[0]);
                return;
            }
            if crate::names::path_is(&path.path, "Ok") || crate::names::path_is(&path.path, "Err") {
                if call.args.len() != 1 {
                    self.reject(
                        Code::OkErrArguments,
                        call,
                        "`Ok` and `Err` take exactly one argument",
                    );
                    return;
                }
                if self.is_tuple_expr(&call.args[0]) {
                    self.reject(
                        Code::TupleShape,
                        &call.args[0],
                        "a tuple is not the payload of an `Ok` or `Err`: return a struct with named fields",
                    );
                    return;
                }
                self.visit_expr(&call.args[0]);
                return;
            }
            if is_barrier_call(call) {
                // The statement form is taken in `visit_stmt`; a call that reaches here is part of an expression.
                self.reject(
                    Code::BarrierForm,
                    call,
                    "`workgroup_barrier()` is a statement of its own (`workgroup_barrier();`), not a value or part of \
                     an expression",
                );
                return;
            }
            if let Some(operation) = barrier::subgroup_operation(call) {
                // The position and the capability are judged by `barrier::check`, once the generic visitor passed.
                let arity = barrier::subgroup_arity(operation).unwrap_or(0);
                if call.args.len() != arity {
                    self.reject(
                        Code::BuiltinArguments,
                        call,
                        &format!("`{operation}` takes exactly {arity} argument(s) here",),
                    );
                    return;
                }
                for argument in &call.args {
                    self.visit_expr(argument);
                }
                return;
            }
            if let Some(op) = atomic_operation_name(path) {
                self.reject(
                    Code::AtomicAsValue,
                    call,
                    &if matches!(op, "atomic_add" | "atomic_exchange") {
                        format!(
                            "`{op}` gives its old value only as the whole initializer of a `let` (`let old = \
                             {op}(&mut c[i], 1u32);`); anywhere else it is supported only as a statement (as a \
                             block's last expression, end the call with `;`)"
                        )
                    } else {
                        format!(
                            "`{op}` is supported only as a statement, not as a value (as a block's last \
                             expression, end the call with `;`)"
                        )
                    },
                );
                return;
            }
            if let Some((math, member)) = math_types::associated_item(&path.path)
                && path.qself.is_none()
                && member != "IDENTITY"
            {
                let expected = match member {
                    "splat" => 1,
                    _ => math_types::width(math),
                };
                if call.args.len() != expected {
                    self.reject(
                        Code::BuiltinArguments,
                        call,
                        &format!(
                            "`{}::{member}` takes exactly {expected} argument(s) here",
                            math.name
                        ),
                    );
                    return;
                }
                // The callee is the prelude constructor, not a bare path value.
                for argument in &call.args {
                    self.visit_expr(argument);
                }
                return;
            }
        }
        // `S::f(..)` and `Self::f(..)`: an associated function of an `impl` of the module (slice m9.a2). A function with
        // a receiver is called with the receiver written before the dot, so `S::method(x)` is refused.
        if let syn::Expr::Path(path) = call.func.as_ref()
            && path.qself.is_none()
            && path.path.leading_colon.is_none()
            && path.path.segments.len() == 2
            && path
                .path
                .segments
                .iter()
                .all(|segment| segment.arguments.is_none())
        {
            let first = path.path.segments[0].ident.unraw().to_string();
            let member = path.path.segments[1].ident.unraw().to_string();
            let owner = if first == "Self" {
                self.self_struct.clone()
            } else {
                Some(first)
            };
            if let Some(has_receiver) = owner.and_then(|owner| {
                self.methods
                    .members
                    .get(&format!("{owner}::{member}"))
                    .copied()
            }) {
                if has_receiver {
                    self.reject(
                        Code::UnknownCall,
                        call,
                        &format!(
                            "`{member}` takes a receiver: call it as `value.{member}(..)`, the path form is for associated functions without one"
                        ),
                    );
                    return;
                }
                for argument in &call.args {
                    self.visit_expr(argument);
                }
                return;
            }
        }
        // `f::<X>(a)` on a function of the module (slice m9.g2): type arguments are inferred from the arguments only.
        if let syn::Expr::Path(path) = call.func.as_ref()
            && path.qself.is_none()
            && path.path.leading_colon.is_none()
            && path.path.segments.len() == 1
            && !path.path.segments[0].arguments.is_none()
            && self
                .function_names
                .contains(&path.path.segments[0].ident.unraw().to_string())
        {
            self.reject(
                Code::TurbofishOnGenericCall,
                path,
                "type arguments are inferred from the arguments of a call: write `f(a)`, not `f::<X>(a)` (a generic function of the dialect has parameters whose types fix its type parameters)",
            );
            return;
        }
        let allowed = match call.func.as_ref() {
            syn::Expr::Path(path) => path
                .path
                .get_ident()
                .is_some_and(|ident| self.function_names.contains(&ident.unraw().to_string())),
            _ => false,
        };
        if allowed
            && let syn::Expr::Path(path) = call.func.as_ref()
            && let Some(ident) = path.path.get_ident()
            && self.owner_fields.contains(&ident.unraw().to_string())
        {
            self.reject(
                Code::MethodNameClash,
                call,
                &format!(
                    "`{ident}` is a helper function and also a field of `{}`: inside the Slang struct the field would capture the call; rename the helper or the field",
                    self.self_struct.as_deref().unwrap_or_default()
                ),
            );
            return;
        }
        if !allowed {
            self.reject(
                Code::UnknownCall,
                call,
                "only calls to helper functions declared in the same GPU module are allowed, and `S::f(..)` or `Self::f(..)` for an associated function of a struct of the module (the path form `self::S::f(..)` is not accepted: write `S::f(..)`)",
            );
            return;
        }
        visit::visit_expr_call(self, call);
    }

    pub(super) fn check_expr_method_call(&mut self, call: &syn::ExprMethodCall) {
        if self.check_texture_call(call) {
            return;
        }
        let method = call.method.unraw().to_string();
        let in_dialect = matches!(
            method.as_str(),
            "global_id"
                | "len"
                | "is_some"
                | "is_none"
                | "is_ok"
                | "is_err"
                | "unwrap_or"
                | "unwrap"
                | "expect"
        ) || wrapping_arity(&method).is_some()
            || scalar_math_arity(&method).is_some()
            || math_types::is_swizzle(&method)
            || math_types::method_arity(&method).is_some();
        if !in_dialect
            && let Some(&facts) = self.methods.by_name.get(&call.method.unraw().to_string())
        {
            self.check_module_method_call(call, facts);
            return;
        }
        // A type argument on a method outside the dialect is that method's problem (E0305, E0325), not a built-in's.
        if call.turbofish.is_some() && in_dialect {
            self.reject(
                Code::BuiltinTypeArguments,
                call,
                "GPU built-ins do not accept type arguments",
            );
            return;
        }
        match method.as_str() {
            "is_some" | "is_none" | "is_ok" | "is_err" if call.args.is_empty() => {
                visit::visit_expr_method_call(self, call);
                return;
            }
            "unwrap_or" if call.args.len() == 1 => {
                visit::visit_expr_method_call(self, call);
                return;
            }
            "is_some" | "is_none" | "is_ok" | "is_err" => {
                self.reject(
                    Code::PredicateArguments,
                    call,
                    "`is_some`, `is_none`, `is_ok`, and `is_err` take no arguments",
                );
                return;
            }
            "unwrap_or" => {
                self.reject(
                    Code::UnwrapOrArguments,
                    call,
                    "`unwrap_or` takes exactly one argument",
                );
                return;
            }
            "unwrap" | "expect" => {
                self.reject(
                    Code::UnwrapPanics,
                    call,
                    "`Option::unwrap`/`expect` panics on `None` in Rust and GPU code cannot panic; use `unwrap_or` or `if let Some(x) = ..`",
                );
                return;
            }
            _ => {}
        }
        let math_arity = if math_types::is_swizzle(&method) {
            Some(0)
        } else {
            math_types::method_arity(&method)
        };
        if let Some(arity) = math_arity {
            if call.args.len() != arity {
                self.reject(
                    Code::BuiltinArguments,
                    call,
                    &format!("`.{method}()` takes exactly {arity} argument(s)"),
                );
                return;
            }
            visit::visit_expr_method_call(self, call);
            return;
        }
        if let Some(arity) = scalar_math_arity(&method) {
            if call.args.len() != arity {
                self.reject(
                    Code::BuiltinArguments,
                    call,
                    &format!("`.{method}()` takes exactly {arity} argument(s)"),
                );
                return;
            }
            // `min`, `max` and `clamp` are the same Slang intrinsic on every scalar type, so the operand types decide
            // the result. A literal without a suffix is `int` in Slang and whatever rustc infers in the twin, so for a
            // `u32` receiver the two differ (the trap of GUST-E0326): ask for the suffix.
            if matches!(method.as_str(), "min" | "max" | "clamp" | "rem_euclid")
                && let Some(literal) = std::iter::once(call.receiver.as_ref())
                    .chain(call.args.iter())
                    .find_map(unsuffixed_literal_only)
            {
                self.reject(
                    Code::UnsuffixedLiteralLet,
                    literal,
                    &format!(
                        "an integer literal without a suffix as an operand of `.{method}(..)` has no type of its own: \
                         Slang types it `int` while rustc infers the type from the other operand, so the two can \
                         differ; add a suffix (`x.{method}(3u32)`)"
                    ),
                );
                return;
            }
            // Slice m11.math3: `b.pow(e)` is `__gust_pow(b, uint(e))` and the base alone picks the `u32` or `i32`
            // overload, so a base literal without a suffix would be `int` in Slang and whatever rustc infers in the
            // twin: the same trap, asked for the same suffix. The exponent is always a `u32` in Rust.
            if method == "pow"
                && let Some(literal) = unsuffixed_literal_only(&call.receiver)
            {
                self.reject(
                    Code::UnsuffixedLiteralLet,
                    literal,
                    "an integer literal without a suffix as the base of `.pow(..)` has no type of its own: Slang \
                     types it `int` while rustc infers the type from the later uses, so the two can differ; add a \
                     suffix (`2u32.pow(e)`)",
                );
                return;
            }
            visit::visit_expr_method_call(self, call);
            return;
        }
        if let Some(arity) = wrapping_arity(&method) {
            if call.args.len() != arity {
                self.reject(
                    Code::BuiltinArguments,
                    call,
                    &format!("`.{method}()` takes exactly {arity} argument(s)"),
                );
                return;
            }
            visit::visit_expr_method_call(self, call);
            return;
        }
        let compatibility_builtin = matches!(method.as_str(), "global_id" | "len");
        if !call.args.is_empty() {
            if compatibility_builtin {
                self.reject(
                    Code::BuiltinArguments,
                    call,
                    &format!("`.{method}()` takes no arguments"),
                );
            } else {
                self.reject(
                    Code::MethodNotInDialect,
                    call,
                    &format!(
                        "the method `.{method}(..)` is not in the dialect; {ACCEPTED_METHODS}"
                    ),
                );
            }
            return;
        }
        if !compatibility_builtin {
            self.reject(
                Code::UnsupportedMethod,
                call,
                &format!("`.{method}()` has no lowering; {ACCEPTED_METHODS}"),
            );
            return;
        }
        let receiver = match call.receiver.as_ref() {
            syn::Expr::Path(path) => path.path.get_ident().map(|ident| ident.unraw().to_string()),
            _ => None,
        };
        // The `.len()` of an array is its `N` (slice m9.r1): a `usize` in Rust, so it stands inside an index or directly
        // under a cast to a 32-bit scalar.
        // Slice m9.r2a: the receiver may also be an array field (`s.items`, `els[i].items`, judged by the field name) or
        // an element of a buffer of arrays (`out[i]`).
        if method == "len"
            && let Some(length) = crate::slang::array_place_length(
                &call.receiver,
                &self.array_lens,
                &self.methods.array_fields,
            )
        {
            let name = call
                .receiver
                .to_token_stream()
                .to_string()
                .replace(" [", "[");
            // The emitter writes the constant `N` and drops the receiver, so a receiver that runs code (a call or a
            // method call, anywhere in its index or base) would run on the CPU twin and not on the GPU: refuse it
            // (fix round 1 of m9.r2a, M1). E0306 because the receiver is not one the length can be read from.
            if receiver.is_none() && len_receiver_runs_code(&call.receiver) {
                self.reject(
                    Code::LenReceiver,
                    call,
                    &format!(
                        "`{name}.len()` is the constant length of the array, so the call inside `{name}` would not run on the GPU: bind the element to a local first (`let e = ..; e.len()`)"
                    ),
                );
                return;
            }
            if receiver.is_none() {
                self.visit_expr(&call.receiver);
            }
            if length.is_none() {
                self.reject(
                    Code::LenReceiver,
                    call,
                    &format!(
                        "`{name}` is bound more than once in this function with another length or as something else (for a field: two structs give the field name another length, or one gives it no array), so `.len()` cannot say which length it means: give each array its own name"
                    ),
                );
            } else if self.index_depth == 0
                && !self
                    .len_casts
                    .contains(&(std::ptr::from_ref(call) as usize))
            {
                self.reject(
                    Code::UsizeOutsideIndex,
                    call,
                    &format!(
                        "`{name}.len()` is a `usize` in Rust, which the dialect has no value for: use it inside an index (`a[a.len() - 1]`) or cast it (`{name}.len() as u32`)"
                    ),
                );
            }
            return;
        }
        let valid = receiver.as_ref().is_some_and(|name| {
            if method == "len" {
                self.resources.contains(name)
            } else {
                self.invocations.contains(name)
            }
        });
        if !valid {
            if method == "len" {
                self.reject(
                    Code::LenReceiver,
                    call,
                    "`.len()` requires a direct storage parameter receiver, or an array local or parameter with a written type (`let g: [f32; 4] = ..;`)",
                );
            } else {
                self.reject(
                    Code::GlobalIdReceiver,
                    call,
                    "`.global_id()` requires a direct dispatch-thread parameter receiver",
                );
            }
            return;
        }
        visit::visit_expr_method_call(self, call);
    }
}
