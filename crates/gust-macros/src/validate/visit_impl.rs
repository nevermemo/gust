//! The `Visit` implementation of the restricted-body visitor: one method per syntax node it checks.

use super::*;

impl<'ast> Visit<'ast> for RestrictedVisitor {
    fn visit_pat_ident(&mut self, pattern: &'ast syn::PatIdent) {
        if pattern.by_ref.is_some() || pattern.subpat.is_some() {
            self.reject(
                Code::BindingMode,
                pattern,
                "reference and @ binding modes are not supported in GPU code",
            );
            return;
        }
        visit::visit_pat_ident(self, pattern);
    }

    fn visit_attribute(&mut self, attribute: &'ast syn::Attribute) {
        if let Some(message) = attribute_refusal(attribute) {
            self.reject(Code::UnsupportedAttribute, attribute, message);
        }
    }

    fn visit_ident(&mut self, ident: &'ast syn::Ident) {
        // The unrawed text, because emission strips a raw prefix: `r#__gust_r_new` would otherwise print the name that
        // renaming gives `new`.
        let name = ident.unraw().to_string();
        if name.starts_with("__gust_") || name.starts_with("__gpu_") || name.starts_with("__Gust") {
            self.reject(
                Code::ReservedPrefix,
                ident,
                "the __gust_, __gpu_ and __Gust prefixes are reserved for generated shader symbols",
            );
        }
    }

    fn visit_path(&mut self, path: &'ast syn::Path) {
        // `Self` is the name of the struct of the enclosing `impl` (slice m9.a2): alone, as a type or a struct literal.
        // `Self::f(..)` is judged by `visit_expr_call`; any other path through `Self` has no lowering.
        if path
            .segments
            .first()
            .is_some_and(|segment| segment.ident == "Self")
            && (self.self_struct.is_none() || path.segments.len() != 1)
        {
            let message = if self.self_struct.is_none() {
                "`Self` is the type of an `impl` block: outside one, write the name of the struct"
            } else {
                "`Self` is accepted as a type, in a struct literal and in the call `Self::f(..)` of an associated function: other paths through it have no lowering"
            };
            self.reject(Code::UnsupportedModuleItem, path, message);
            return;
        }
        for segment in &path.segments {
            if BANNED_NAMES.contains(&segment.ident.unraw().to_string().as_str()) {
                self.reject(
                    Code::CpuOnlyName,
                    path,
                    "CPU-only library/type is not available inside a #[gpu_module] module",
                );
                return;
            }
        }
        if is_qualified_math_path(path) {
            self.reject(Code::QualifiedMathPath, path, QUALIFIED_MATH_PATH);
            return;
        }
        visit::visit_path(self, path);
    }

    fn visit_type_path(&mut self, ty: &'ast syn::TypePath) {
        self.check_type_path(ty);
    }

    fn visit_expr_cast(&mut self, cast: &'ast syn::ExprCast) {
        self.check_expr_cast(cast);
    }

    fn visit_expr_const(&mut self, expression: &'ast syn::ExprConst) {
        self.reject(
            Code::ConstBlock,
            expression,
            "const blocks are not in the Rust-to-Slang subset; write the value directly",
        );
    }

    fn visit_expr_call(&mut self, call: &'ast syn::ExprCall) {
        self.check_expr_call(call);
    }

    fn visit_expr_index(&mut self, index: &'ast syn::ExprIndex) {
        if let syn::Expr::Path(path) = index.expr.as_ref()
            && let Some(name) = path.path.get_ident()
            && self.atomic_buffers.contains(&name.unraw().to_string())
        {
            self.reject(
                Code::AtomicDirectAccess,
                index,
                "atomic buffer elements cannot be read or written directly; use an atomic operation",
            );
            return;
        }
        // The index operand is where `as usize` and an array `.len()` stand (Rust indexes an array with a `usize`; the
        // dialect has no `usize` value elsewhere, GUST-E0334). The base is visited outside it.
        for attribute in &index.attrs {
            self.visit_attribute(attribute);
        }
        self.visit_expr(&index.expr);
        self.index_depth += 1;
        self.visit_expr(&index.index);
        self.index_depth -= 1;
    }

    /// Only the operators that carry a `usize` value on keep the index operand open: a call, a method call (but the
    /// `.len()` of an array), a field or a block starts a new value, so `a[f(x as usize)]` is E0334.
    fn visit_expr(&mut self, expression: &'ast syn::Expr) {
        if self.index_depth > 0
            && !matches!(
                expression,
                syn::Expr::Paren(_)
                    | syn::Expr::Group(_)
                    | syn::Expr::Binary(_)
                    | syn::Expr::Unary(_)
                    | syn::Expr::Cast(_)
                    | syn::Expr::Lit(_)
                    | syn::Expr::Path(_)
                    | syn::Expr::Index(_)
            )
            && !matches!(expression, syn::Expr::MethodCall(call) if crate::names::ident_is(&call.method, "len"))
        {
            let outer = std::mem::replace(&mut self.index_depth, 0);
            visit::visit_expr(self, expression);
            self.index_depth = outer;
            return;
        }
        visit::visit_expr(self, expression);
    }

    fn visit_type_array(&mut self, ty: &'ast syn::TypeArray) {
        self.check_type_array(ty);
    }

    fn visit_type_slice(&mut self, ty: &'ast syn::TypeSlice) {
        self.check_type_slice(ty);
    }

    fn visit_expr_array(&mut self, array: &'ast syn::ExprArray) {
        if array.elems.is_empty() {
            self.reject(
                Code::ArrayLength,
                array,
                "an array has at least one element: `[]` has the length zero",
            );
            return;
        }
        if let Some(nested) = array.elems.iter().find(|element| {
            matches!(
                peel_expr(element),
                syn::Expr::Array(_) | syn::Expr::Repeat(_)
            )
        }) {
            self.reject(
                Code::ArrayElement,
                nested,
                "an array element cannot be an array: nested arrays are not supported, use one flat array and index `i * N + j`",
            );
            return;
        }
        visit::visit_expr_array(self, array);
    }

    fn visit_expr_repeat(&mut self, repeat: &'ast syn::ExprRepeat) {
        if crate::slang::array_length_literal(&repeat.len).is_none() {
            self.reject(
                Code::ArrayLength,
                &repeat.len,
                "the length of `[e; N]` is an integer literal greater than zero: not `0`, a constant or an expression",
            );
            return;
        }
        if matches!(
            peel_expr(&repeat.expr),
            syn::Expr::Array(_) | syn::Expr::Repeat(_)
        ) {
            self.reject(
                Code::ArrayElement,
                &repeat.expr,
                "an array element cannot be an array: nested arrays are not supported, use one flat array and index `i * N + j`",
            );
            return;
        }
        // The length is not an expression of the kernel: only the repeated operand is visited.
        self.visit_expr(&repeat.expr);
    }

    fn visit_expr_assign(&mut self, assign: &'ast syn::ExprAssign) {
        self.check_expr_assign(assign);
    }

    fn visit_expr_binary(&mut self, binary: &'ast syn::ExprBinary) {
        self.check_expr_binary(binary);
    }

    fn visit_expr_method_call(&mut self, call: &'ast syn::ExprMethodCall) {
        self.check_expr_method_call(call);
    }

    fn visit_expr_field(&mut self, field: &'ast syn::ExprField) {
        // `params.scale` and `params.view.mul_vec4(p)` read one field of a uniform: the base is not a whole-value use.
        if self.is_uniform_parameter(&field.base) {
            // `u.0` is the wrapper's own field: it reaches the whole struct (and the twin could write through it).
            if matches!(field.member, syn::Member::Unnamed(_)) {
                self.reject(
                    Code::UniformWholeValue,
                    field,
                    "a uniform parameter is read one field at a time by name (`params.scale`); `.0` reaches the \
                     whole struct",
                );
            }
            return;
        }
        // `t.0` .. `t.7`: a tuple has at most eight elements (a tuple struct is refused as GUST-E0104, so an unnamed
        // field is a tuple element).
        if let syn::Member::Unnamed(index) = &field.member
            && index.index as usize >= MAX_TUPLE_ELEMENTS
        {
            self.reject(
                Code::TupleShape,
                field,
                &format!(
                    "a tuple has at most {MAX_TUPLE_ELEMENTS} elements, so `.{}` names none",
                    index.index
                ),
            );
            return;
        }
        visit::visit_expr_field(self, field);
    }

    fn visit_type_tuple(&mut self, ty: &'ast syn::TypeTuple) {
        self.check_type_tuple(ty);
    }

    fn visit_expr_tuple(&mut self, tuple: &'ast syn::ExprTuple) {
        if tuple.elems.is_empty() {
            visit::visit_expr_tuple(self, tuple);
            return;
        }
        if tuple.elems.len() < 2 || tuple.elems.len() > MAX_TUPLE_ELEMENTS {
            self.reject(
                Code::TupleShape,
                tuple,
                &format!(
                    "a tuple has 2 to {MAX_TUPLE_ELEMENTS} elements, this one has {}: group the values in a struct with named fields",
                    tuple.elems.len()
                ),
            );
            return;
        }
        // A resource parameter by name is no value either (the values of a buffer element are read through it).
        if let Some(resource) = tuple.elems.iter().find(|element| {
            matches!(peel_expr(element), syn::Expr::Path(path)
            if path.qself.is_none()
                && path.path.get_ident().is_some_and(|name| {
                    let name = name.unraw().to_string();
                    self.resources.contains(&name)
                        || self.uniforms.contains(&name)
                        || self.textures.contains_key(&name)
                        || self.samplers.contains(&name)
                }))
        }) {
            self.reject(
                Code::TupleInResource,
                resource,
                "a tuple element must be a value type: a buffer, uniform, texture or sampler parameter is a resource of the kernel, not a value to carry in a tuple",
            );
            return;
        }
        // Slang types `makeTuple(1, x)` with an `int` element where rustc may infer `u32` from the use of the tuple.
        if let Some(literal) = tuple.elems.iter().find_map(unsuffixed_literal_only) {
            self.reject(
                Code::UnsuffixedLiteralLet,
                literal,
                "an integer literal without a suffix in a tuple gives the element no type of its own: Slang types it `int` while rustc infers the type from the later uses, so the two can differ; add a suffix (`1u32`, `-1i32`)",
            );
            return;
        }
        visit::visit_expr_tuple(self, tuple);
    }

    fn visit_expr_path(&mut self, path: &'ast syn::ExprPath) {
        // A texture or a sampler is the receiver of a texture method (or the sampler argument of `sample`) and
        // nothing else; those uses never reach this function (`check_texture_call`).
        if path.qself.is_none()
            && let Some(name) = path.path.get_ident().map(|ident| ident.unraw().to_string())
            && (self.textures.contains_key(&name) || self.samplers.contains(&name))
        {
            let uses = if self.samplers.contains(&name) {
                format!(
                    "`{name}` is a sampler parameter: it is used as `texture.sample({name}, u, v)` only"
                )
            } else {
                format!(
                    "`{name}` is a texture parameter: it is used as `{name}.load(x, y)`, \
                     `{name}.store(x, y, v)`, `{name}.sample(sampler, u, v)`, `{name}.width()` or \
                     `{name}.height()` only"
                )
            };
            self.reject(
                Code::TextureUse,
                path,
                &format!("{uses}; it cannot be copied, passed or returned"),
            );
            return;
        }
        // Any other use of a uniform parameter by name copies or passes the whole struct: slangc crashes on a whole
        // struct copy out of a constant buffer on WGSL, and the twin would accept what the GPU cannot compile.
        if path.qself.is_none()
            && path
                .path
                .get_ident()
                .is_some_and(|name| self.uniforms.contains(&name.unraw().to_string()))
        {
            self.reject(
                Code::UniformWholeValue,
                path,
                "a uniform parameter is read one field at a time (`params.scale`, `params.view.mul_vec4(p)`); \
                 copying or passing the whole struct (`*params`, `let p = params;`) is not supported",
            );
            return;
        }
        // A closure is called and is nothing else (slice m9.c); a call reaches `visit_expr_call`, not this function.
        if path.qself.is_none()
            && let Some(name) = path.path.get_ident().map(|name| name.unraw().to_string())
            && self.closures.contains(&name)
        {
            self.reject(
                Code::ClosureValue,
                path,
                &format!(
                    "`{name}` is a closure: it can only be called, `{name}(a, b)`; it cannot be passed, returned, stored, \
                     copied or compared"
                ),
            );
            return;
        }
        // `E::V` names a variant of an enum of the module (slice m9.e1).
        if path.qself.is_none() && self.variant_path(&path.path).is_some() {
            return;
        }
        // A bare path value must be a single identifier (a local variable or
        // parameter). Multi-segment paths are associated constants or foreign
        // items (e.g. `f32::INFINITY`, `u32::MAX`), which have no Slang lowering.
        // Callee paths are handled by `visit_expr_call`, which only descends for
        // single-identifier helpers, so this fires only for bare values.
        if path.qself.is_none()
            && let Some((_, "IDENTITY")) = math_types::associated_item(&path.path)
        {
            return;
        }
        if path.qself.is_none() && math_constant(&path.path).is_some() {
            return;
        }
        if path.qself.is_none() && crate::names::path_is(&path.path, "workgroup_barrier") {
            self.reject(
                Code::BarrierForm,
                path,
                "`workgroup_barrier` is called as a statement (`workgroup_barrier();`), not used as a value",
            );
        } else if is_qualified_math_path(&path.path) {
            self.reject(Code::QualifiedMathPath, path, QUALIFIED_MATH_PATH);
        } else if path.path.get_ident().is_none() {
            self.reject(
                Code::ForeignPath,
                path,
                "associated constants and foreign paths are not in the Rust-to-Slang subset; reference local variables, parameters, or same-module helpers",
            );
        } else if crate::names::path_is(&path.path, "Some")
            || crate::names::path_is(&path.path, "Ok")
            || crate::names::path_is(&path.path, "Err")
        {
            self.reject(
                Code::VariantAsValue,
                path,
                "`Some`, `Ok`, and `Err` must be called with one argument",
            );
        }
    }

    fn visit_expr_if(&mut self, expression: &'ast syn::ExprIf) {
        self.check_expr_if(expression);
    }

    fn visit_expr_match(&mut self, expression: &'ast syn::ExprMatch) {
        self.check_expr_match(expression);
    }

    fn visit_expr_let(&mut self, expression: &'ast syn::ExprLet) {
        self.check_expr_let(expression);
    }

    fn visit_expr_struct(&mut self, expression: &'ast syn::ExprStruct) {
        if expression.rest.is_some() {
            self.reject(
                Code::StructUpdateSyntax,
                expression,
                "struct update syntax (`..base`) is not supported; list every field explicitly",
            );
            return;
        }
        visit::visit_expr_struct(self, expression);
    }

    fn visit_expr_try(&mut self, expression: &'ast syn::ExprTry) {
        self.reject(
            Code::TryOperator,
            expression,
            "the `?` operator is not in the Rust-to-Slang subset",
        );
    }

    fn visit_expr_unsafe(&mut self, expression: &'ast syn::ExprUnsafe) {
        self.reject(
            Code::UnsafeBlock,
            expression,
            "unsafe blocks are not in the Rust-to-Slang subset",
        );
    }

    fn visit_expr_macro(&mut self, expression: &'ast syn::ExprMacro) {
        self.reject(
            Code::MacroInModule,
            expression,
            "macros cannot run inside a Rust-to-Slang module",
        );
    }

    fn visit_expr_closure(&mut self, expression: &'ast syn::ExprClosure) {
        // Reached for a closure that is not the initializer of a plain `let` (that one is `visit_local`'s): an argument,
        // a result, a field, an operand, a parenthesized initializer (slice m9.c).
        self.reject(
            Code::ClosureValue,
            expression,
            "a closure is accepted only as the initializer of a `let` (`let f = |x: f32| -> f32 { x * 2.0f32 };`) \
             and is then called as `f(a)`: it cannot be passed, returned, stored or written where a value is expected",
        );
    }

    fn visit_expr_loop(&mut self, expression: &'ast syn::ExprLoop) {
        self.check_expr_loop(expression);
    }

    fn visit_expr_for_loop(&mut self, expression: &'ast syn::ExprForLoop) {
        self.check_expr_for_loop(expression);
    }

    fn visit_block(&mut self, block: &'ast syn::Block) {
        self.check_block(block);
    }

    fn visit_expr_while(&mut self, expression: &'ast syn::ExprWhile) {
        self.check_expr_while(expression);
    }

    fn visit_expr_range(&mut self, expression: &'ast syn::ExprRange) {
        self.check_expr_range(expression);
    }

    fn visit_stmt(&mut self, statement: &'ast syn::Stmt) {
        self.check_stmt(statement);
    }

    fn visit_expr_break(&mut self, expression: &'ast syn::ExprBreak) {
        self.check_expr_break(expression);
    }

    fn visit_expr_continue(&mut self, expression: &'ast syn::ExprContinue) {
        self.check_expr_continue(expression);
    }

    fn visit_expr_await(&mut self, expression: &'ast syn::ExprAwait) {
        self.check_expr_await(expression);
    }

    fn visit_expr_unary(&mut self, expression: &'ast syn::ExprUnary) {
        self.check_expr_unary(expression);
    }

    // The `Self` type of a shorthand receiver is not written in the source: the receiver is judged by its own rules.
    fn visit_receiver(&mut self, _receiver: &'ast syn::Receiver) {}

    fn visit_expr_reference(&mut self, expression: &'ast syn::ExprReference) {
        self.reject(
            Code::Reference,
            expression,
            "references are not part of the Rust-to-Slang value model",
        );
    }

    fn visit_local(&mut self, local: &'ast syn::Local) {
        self.check_local(local);
    }
}
