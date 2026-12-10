//! The traced copy of a kernel's twin body (m15.t1, `Captured::trace_element`).
//!
//! Under `GUST_DEBUG=1`, in the builds that have `capture`, the module holds a second copy of the portable body,
//! `__gust_trace_<kernel>`, with a call into `gust::trace` after each traced statement. Only `trace_element` runs it; the
//! ordinary twin and the shadow function are untouched. The walker sees tokens, not types: it records what a statement
//! binds, assigns or stores, the value of each `if` and `while` condition, the arm a statement `match` takes, the loop
//! variable of each `for` iteration, `return`, `gpu_assert!` and `gpu_log!`. A statement form it does not handle becomes
//! an `Untraced` event, never a silent gap; what is inside an expression (a `let` initialiser, a closure, a call, a
//! `match` in expression position) is not walked.

use proc_macro2::{Delimiter, Spacing, TokenTree};
use syn::{BinOp, Expr, Pat, Stmt, spanned::Spanned};

use super::*;

/// The traced copy of the kernel function `function` under the name `name`. `file` is the recorded file of the body.
pub(super) fn traced_copy(function: &syn::ItemFn, name: syn::Ident, file: &str) -> TokenStream {
    let mut copy = function.clone();
    retire_kernel(&mut copy, name);
    let walker = Walker {
        file: if file.is_empty() {
            "<unknown>".to_owned()
        } else {
            file.to_owned()
        },
    };
    walker.block(&mut copy.block);
    quote! {
        #[cfg(any(test, gust_dual))]
        #[allow(unused, unreachable_code)]
        #copy
    }
}

/// The function a `#[gpu_fn]` kernel calls: the callee of its `let __gust_r = f(..)` (or `let (__gust_r0, ..) = f(..)`).
pub(super) fn gpu_fn_callee(kernel: &syn::ItemFn) -> Option<syn::Ident> {
    struct Find(Option<syn::Ident>);
    impl<'ast> syn::visit::Visit<'ast> for Find {
        fn visit_local(&mut self, local: &'ast syn::Local) {
            if let (Some(names), Some(init)) = (bound_names(&local.pat), &local.init)
                && names.first().is_some_and(|name| {
                    let name = name.to_string();
                    // `__gust_r` or `__gust_r<digits>`, not `__gust_rounds`.
                    name.strip_prefix("__gust_r").is_some_and(|rest| {
                        rest.chars().all(|character| character.is_ascii_digit())
                    })
                })
                && let Expr::Call(call) = &*init.expr
                && let Expr::Path(path) = &*call.func
            {
                self.0 = self.0.take().or_else(|| path.path.get_ident().cloned());
            }
            syn::visit::visit_local(self, local);
        }
    }
    let mut find = Find(None);
    syn::visit::Visit::visit_item_fn(&mut find, kernel);
    find.0
}

/// The traced copy of a `#[gpu_fn]` kernel and of the user's function it calls (m15.fnbody, D409): the kernel's
/// `let __gust_r = f(..)` calls `__gust_trace_f`, a traced copy of `f` whose statements are events at their own lines,
/// in sequence before the `let`. The value in tail position of the copy reads as a `return` event. A call from `f` to
/// another function stays unwalked, as in a written kernel.
pub(super) fn traced_gpu_fn(
    kernel: &syn::ItemFn,
    helper: &syn::ItemFn,
    name: syn::Ident,
    file: &str,
) -> TokenStream {
    struct Redirect(syn::Ident, syn::Ident);
    impl syn::visit_mut::VisitMut for Redirect {
        fn visit_expr_call_mut(&mut self, call: &mut syn::ExprCall) {
            if let Expr::Path(path) = &mut *call.func
                && path.path.is_ident(&self.0)
            {
                path.path = self.1.clone().into();
            }
            syn::visit_mut::visit_expr_call_mut(self, call);
        }
    }
    let traced_name = format_ident!("__gust_trace_{}", helper.sig.ident);
    let mut kernel = kernel.clone();
    syn::visit_mut::VisitMut::visit_item_fn_mut(
        &mut Redirect(helper.sig.ident.clone(), traced_name.clone()),
        &mut kernel,
    );
    let kernel = traced_copy(&kernel, name, file);
    let mut copy = helper.clone();
    // Only what decides whether and how the copy builds stays: `cfg`, `cfg_attr` and `allow`.
    copy.attrs.retain(|attribute| {
        ["cfg", "cfg_attr", "allow"]
            .iter()
            .any(|name| attribute.path().is_ident(name))
    });
    copy.sig.ident = traced_name;
    copy.vis = syn::Visibility::Inherited;
    let walker = Walker {
        file: if file.is_empty() {
            "<unknown>".to_owned()
        } else {
            file.to_owned()
        },
    };
    walker.walk_block(&mut copy.block, true);
    quote! {
        #kernel
        #[cfg(any(test, gust_dual))]
        #[allow(unused, unreachable_code)]
        #copy
    }
}

/// The `TraceValue` impl of one struct of the module (named, tuple or unit), or nothing for a generic one. The text of
/// each field is the shared one of `#[derive(GpuStruct)]`'s (`gpu_struct::trace_value_impl`).
pub(super) fn value_impl(item: &syn::ItemStruct) -> TokenStream {
    crate::gpu_struct::trace_value_impl(item)
}

/// The `TraceValue` impl of one enum of the module: the variant's name (and its fields, if a GPU enum ever has them).
pub(super) fn enum_impl(item: &syn::ItemEnum) -> TokenStream {
    if !item.generics.params.is_empty() {
        return TokenStream::new();
    }
    crate::gpu_enum::trace_value_impl(&item.ident, &item.variants)
}

/// The text of the value of `expr` as the trace spells it (`TraceValue`, or `<not shown>`).
fn text_of(expr: &TokenStream) -> TokenStream {
    crate::gpu_struct::trace_text_of(expr)
}

struct Walker {
    file: String,
}

impl Walker {
    fn position(&self, spanned: &impl Spanned) -> (u32, u32) {
        let start = spanned.span().start();
        (
            u32::try_from(start.line).unwrap_or(0),
            u32::try_from(start.column + 1).unwrap_or(0),
        )
    }

    /// The `(file, line, column)` arguments of a `gust::trace` call at `spanned`.
    fn at(&self, spanned: &impl Spanned) -> TokenStream {
        let (line, column) = self.position(spanned);
        let file = &self.file;
        quote!(#file, #line, #column)
    }

    fn untraced(&self, spanned: &impl Spanned, what: &str) -> Stmt {
        let at = self.at(spanned);
        syn::parse_quote!(::gust::trace::__untraced(#at, #what);)
    }

    fn block(&self, block: &mut syn::Block) {
        self.walk_block(block, false);
    }

    /// `block` walked. With `tail` (the body of a traced `#[gpu_fn]` function, and the tails inside it) the value in
    /// tail position is a `return` event (`tail_value`); otherwise it is as for a written kernel.
    fn walk_block(&self, block: &mut syn::Block, tail: bool) {
        let mut statements = std::mem::take(&mut block.stmts);
        let last = match statements.last() {
            Some(Stmt::Expr(_, None)) if tail => statements.pop(),
            _ => None,
        };
        let mut walked = Vec::with_capacity(statements.len() * 2);
        for statement in statements {
            self.statement(statement, &mut walked);
        }
        if let Some(Stmt::Expr(value, None)) = last {
            walked.push(Stmt::Expr(self.tail_value(value), None));
        }
        block.stmts = walked;
    }

    /// The value of a tail position, evaluated once and recorded as the function's `return` event. A tail `if` with an
    /// `else` or a block carries it into its branches; a statement form keeps the walk it has. (The validator refuses a
    /// `match` that gives a value as the tail of a function, GUST-E0419, so none arrives here.)
    fn tail_value(&self, expression: Expr) -> Expr {
        match expression {
            Expr::If(branch) if branch.else_branch.is_some() && !is_false(&branch.cond) => {
                self.if_expression(branch, true)
            }
            Expr::Block(mut inner) if inner.label.is_none() => {
                self.walk_block(&mut inner.block, true);
                Expr::Block(inner)
            }
            // The loop arms cannot be reached today: the validator refuses a loop as the tail of a function. (A tail
            // `loop { break v }`, if one were ever admitted, would record no `return` event.)
            Expr::Return(_) | Expr::Loop(_) | Expr::While(_) | Expr::ForLoop(_) => {
                let mut walked = Vec::new();
                self.expression_statement(expression, None, &mut walked);
                syn::parse_quote!({ #(#walked)* })
            }
            value => {
                let at = self.at(&value);
                let text = text_of(&quote!(__gust_r));
                syn::parse_quote!({
                    let __gust_r = #value;
                    ::gust::trace::__return(#at, ::core::option::Option::Some(#text));
                    __gust_r
                })
            }
        }
    }

    fn statement(&self, statement: Stmt, out: &mut Vec<Stmt>) {
        match statement {
            Stmt::Local(local) => self.local(local, out),
            Stmt::Item(_) => out.push(statement),
            Stmt::Macro(item) => {
                let semi = item.semi_token.unwrap_or_default();
                self.macro_statement(item.mac, item.attrs, Some(semi), out);
            }
            Stmt::Expr(expression, semi) => self.expression_statement(expression, semi, out),
        }
    }

    fn local(&self, local: syn::Local, out: &mut Vec<Stmt>) {
        let at = self.at(&local);
        let names = bound_names(&local.pat);
        let has_value = local.init.is_some();
        let diverges = local
            .init
            .as_ref()
            .is_some_and(|init| init.diverge.is_some());
        let statement = Stmt::Local(local);
        let marker = self.untraced(&statement, "let-else");
        let pattern_marker = self.untraced(&statement, "a `let` pattern the walker does not read");
        out.push(statement);
        if !has_value {
            return;
        }
        if diverges {
            out.push(marker);
            return;
        }
        match names {
            Some(names) => {
                for name in names {
                    let label = name.unraw().to_string();
                    let value = text_of(&quote!(#name));
                    out.push(syn::parse_quote!(::gust::trace::__let(#at, #label, #value);));
                }
            }
            None => out.push(pattern_marker),
        }
    }

    fn expression_statement(
        &self,
        expression: Expr,
        semi: Option<syn::Token![;]>,
        out: &mut Vec<Stmt>,
    ) {
        match expression {
            Expr::Assign(assign) => {
                let at = self.at(&assign);
                let (left, right) = ((*assign.left).clone(), (*assign.right).clone());
                self.assignment(Expr::Assign(assign), &left, None, &right, at, semi, out);
            }
            Expr::Binary(binary) if compound(&binary.op) => {
                let at = self.at(&binary);
                let (left, right, op) =
                    ((*binary.left).clone(), (*binary.right).clone(), binary.op);
                let original = Expr::Binary(binary);
                self.assignment(original, &left, Some(op), &right, at, semi, out);
            }
            Expr::If(branch) if is_false(&branch.cond) => {
                out.push(Stmt::Expr(Expr::If(branch), semi));
            }
            Expr::If(branch) => {
                let walked = self.if_expression(branch, false);
                out.push(Stmt::Expr(walked, semi));
            }
            Expr::While(mut looped) => {
                let at = self.at(&looped);
                self.block(&mut looped.body);
                if has_let(&looped.cond) {
                    out.push(self.untraced(&looped.while_token, "while let"));
                } else {
                    let condition = tidy(&looped.cond.to_token_stream());
                    let cond = (*looped.cond).clone();
                    looped.cond = Box::new(syn::parse_quote!({
                        let __gust_c = #cond;
                        ::gust::trace::__branch(#at, "while", #condition, __gust_c);
                        __gust_c
                    }));
                }
                out.push(Stmt::Expr(Expr::While(looped), semi));
            }
            Expr::ForLoop(mut looped) => {
                let at = self.at(&looped);
                self.block(&mut looped.body);
                let mut prefix = Vec::new();
                match bound_names(&looped.pat) {
                    Some(names) => {
                        for name in names {
                            let label = name.unraw().to_string();
                            let value = text_of(&quote!(#name));
                            prefix.push(syn::parse_quote!(
                                ::gust::trace::__iteration(#at, #label, #value);
                            ));
                        }
                    }
                    None => prefix.push(self.untraced(&looped.for_token, "a `for` pattern")),
                }
                prefix.append(&mut looped.body.stmts);
                looped.body.stmts = prefix;
                out.push(Stmt::Expr(Expr::ForLoop(looped), semi));
            }
            Expr::Loop(mut looped) => {
                self.block(&mut looped.body);
                out.push(Stmt::Expr(Expr::Loop(looped), semi));
            }
            Expr::Block(mut inner) => {
                self.block(&mut inner.block);
                out.push(Stmt::Expr(Expr::Block(inner), semi));
            }
            Expr::Return(ret) => {
                let at = self.at(&ret);
                let walked: Stmt = match &ret.expr {
                    Some(value) => {
                        let text = text_of(&quote!(__gust_r));
                        syn::parse_quote!({
                            let __gust_r = #value;
                            ::gust::trace::__return(#at, ::core::option::Option::Some(#text));
                            return __gust_r;
                        })
                    }
                    None => syn::parse_quote!({
                        ::gust::trace::__return(#at, ::core::option::Option::None);
                        return;
                    }),
                };
                out.push(walked);
            }
            Expr::Macro(item) => {
                self.macro_statement(item.mac, item.attrs, semi, out);
            }
            // `texture.store(x, y, value)`: a method call named `store` with three arguments on a single name. The
            // walker sees tokens, not types, so any such call reads as a texture store. Each operand is evaluated
            // once, in source order (x, y, value); the event follows the store.
            Expr::MethodCall(call)
                if call.method == "store"
                    && call.args.len() == 3
                    && single_name(&call.receiver).is_some() =>
            {
                let at = self.at(&call);
                let receiver = (*call.receiver).clone();
                let label = tidy(&receiver.to_token_stream());
                let mut operands = call.args.iter();
                let (x, y, value) = (operands.next(), operands.next(), operands.next());
                let (x, y, value) = (x.expect("three"), y.expect("three"), value.expect("three"));
                let x_text = text_of(&quote!(__gust_x));
                let y_text = text_of(&quote!(__gust_y));
                let value_text = text_of(&quote!(__gust_v));
                out.push(syn::parse_quote!({
                    let __gust_x = #x;
                    let __gust_y = #y;
                    let __gust_v = #value;
                    let __gust_xt = #x_text;
                    let __gust_yt = #y_text;
                    let __gust_t = #value_text;
                    #receiver.store(__gust_x, __gust_y, __gust_v);
                    ::gust::trace::__texture_store(#at, #label, __gust_xt, __gust_yt, __gust_t);
                }));
            }
            Expr::Break(_) | Expr::Continue(_) => out.push(Stmt::Expr(expression, semi)),
            Expr::Match(mut matched) => {
                let scrutinee = tidy(&matched.expr.to_token_stream());
                for arm in &mut matched.arms {
                    self.arm(&scrutinee, arm);
                }
                out.push(Stmt::Expr(Expr::Match(matched), semi));
            }
            other => {
                out.push(self.untraced(&other, "a statement the walker does not read"));
                out.push(Stmt::Expr(other, semi));
            }
        }
    }

    /// One arm of a statement `match`: its body becomes a block that starts with the event naming the arm (after the
    /// guard, so only the arm taken records one), then the arm's own statements, walked. A block body is walked as a
    /// block. A body that is a statement form (an assignment, a store, an `if`, a loop, a macro, `return`, `break`,
    /// `continue`) is walked as the statement it is, except that an `if`, `match` or `loop` body gets no `;`, so its
    /// value stays the block's tail. Any other body keeps its value as the block's tail, with an
    /// `Untraced` event before it.
    fn arm(&self, scrutinee: &str, arm: &mut syn::Arm) {
        let at = self.at(&arm.pat);
        let mut pattern = tidy(&arm.pat.to_token_stream());
        if let Some((_, guard)) = &arm.guard {
            pattern.push_str(" if ");
            pattern.push_str(&tidy(&guard.to_token_stream()));
        }
        let mut statements: Vec<Stmt> = vec![syn::parse_quote!(
            ::gust::trace::__arm(#at, #scrutinee, #pattern);
        )];
        let body = std::mem::replace(&mut *arm.body, syn::parse_quote!(()));
        match body {
            Expr::Block(mut inner) if inner.label.is_none() => {
                self.block(&mut inner.block);
                statements.append(&mut inner.block.stmts);
            }
            // These can give a value, so no `;` is added: the walked form stays the block's tail and the arm keeps the
            // value it had (the other arms of a valued `match` need not be `()`).
            Expr::If(_) | Expr::Match(_) | Expr::Loop(_) => {
                self.expression_statement(body, None, &mut statements);
            }
            Expr::Assign(_)
            | Expr::While(_)
            | Expr::ForLoop(_)
            | Expr::Return(_)
            | Expr::Macro(_)
            | Expr::Break(_)
            | Expr::Continue(_) => {
                self.expression_statement(
                    body,
                    Some(syn::Token![;](arm.pat.span())),
                    &mut statements,
                );
            }
            Expr::MethodCall(call) if is_texture_store(&call) => {
                self.expression_statement(
                    Expr::MethodCall(call),
                    Some(syn::Token![;](arm.pat.span())),
                    &mut statements,
                );
            }
            Expr::Binary(binary) if compound(&binary.op) => {
                self.expression_statement(
                    Expr::Binary(binary),
                    Some(syn::Token![;](arm.pat.span())),
                    &mut statements,
                );
            }
            other => {
                statements.push(self.untraced(&other, "an arm body the walker does not read"));
                statements.push(Stmt::Expr(other, None));
            }
        }
        *arm.body = syn::parse_quote!({ #(#statements)* });
    }

    /// An assignment (`left = right`, or `left op= right` for `op`), with `original` as written.
    #[allow(clippy::too_many_arguments)]
    fn assignment(
        &self,
        original: Expr,
        left: &Expr,
        op: Option<BinOp>,
        right: &Expr,
        at: TokenStream,
        semi: Option<syn::Token![;]>,
        out: &mut Vec<Stmt>,
    ) {
        let left = strip_parens(left);
        match left {
            // `buffer[index] = value`, or `buffer[index].a.b = value`: each operand is evaluated once, the right
            // one first. A field path adds its text to the event (`__store_field`).
            place if store_target(place).is_some() => {
                let (base, position, members) = store_target(place).expect("checked by the guard");
                let label = tidy(&base.to_token_stream());
                let index_text = text_of(&quote!(__gust_i));
                let field = tidy(&quote!(#(#members).*));
                let element = quote!(#base[__gust_i] #(.#members)*);
                let record = |value: TokenStream| -> TokenStream {
                    if members.is_empty() {
                        quote!(::gust::trace::__store(#at, #label, #index_text, #value);)
                    } else {
                        quote!(::gust::trace::__store_field(#at, #label, #index_text, #field, #value);)
                    }
                };
                let store: Stmt = match op {
                    None => {
                        let value_text = text_of(&quote!(__gust_v));
                        let record = record(quote!(__gust_t));
                        syn::parse_quote!({
                            let __gust_v = #right;
                            let __gust_i = #position;
                            let __gust_t = #value_text;
                            #element = __gust_v;
                            #record
                        })
                    }
                    Some(op) => {
                        let record = record(text_of(&element));
                        syn::parse_quote!({
                            let __gust_v = #right;
                            let __gust_i = #position;
                            #element #op __gust_v;
                            #record
                        })
                    }
                };
                out.push(store);
            }
            // A local or a field of one: the statement as written, then the place's new value.
            place if is_local_place(place) => {
                let label = tidy(&place.to_token_stream());
                let value = text_of(&quote!(#place));
                out.push(Stmt::Expr(original, Some(semi.unwrap_or_default())));
                out.push(syn::parse_quote!(::gust::trace::__assign(#at, #label, #value);));
            }
            _ => {
                out.push(self.untraced(
                    &original,
                    "an assignment to a place the walker does not read",
                ));
                out.push(Stmt::Expr(original, semi));
            }
        }
    }

    /// An `if` statement with its condition's value recorded, and its branches walked.
    fn if_expression(&self, mut branch: syn::ExprIf, tail: bool) -> Expr {
        let at = self.at(&branch);
        self.walk_block(&mut branch.then_branch, tail);
        branch.else_branch = branch.else_branch.take().map(|(token, other)| {
            let walked = match *other {
                Expr::If(inner) if is_false(&inner.cond) => Expr::If(inner),
                Expr::If(inner) => self.if_expression(inner, tail),
                Expr::Block(mut block) => {
                    self.walk_block(&mut block.block, tail);
                    Expr::Block(block)
                }
                other => other,
            };
            // An `else if` becomes `else { <the traced if> }`.
            let walked: Expr = match walked {
                Expr::Block(block) => Expr::Block(block),
                other => syn::parse_quote!({ #other }),
            };
            (token, Box::new(walked))
        });
        if has_let(&branch.cond) {
            let marker = self.untraced(&branch.if_token, "if let");
            return syn::parse_quote!({ #marker #branch });
        }
        let condition = tidy(&branch.cond.to_token_stream());
        let cond = (*branch.cond).clone();
        *branch.cond = syn::parse_quote!(__gust_c);
        syn::parse_quote!({
            let __gust_c = #cond;
            ::gust::trace::__branch(#at, "if", #condition, __gust_c);
            #branch
        })
    }

    fn macro_statement(
        &self,
        mac: syn::Macro,
        attrs: Vec<syn::Attribute>,
        semi: Option<syn::Token![;]>,
        out: &mut Vec<Stmt>,
    ) {
        let at = self.at(&mac);
        let name = mac
            .path
            .segments
            .last()
            .map(|segment| segment.ident.to_string())
            .unwrap_or_default();
        let arguments = mac
            .parse_body_with(syn::punctuated::Punctuated::<Expr, syn::Token![,]>::parse_terminated)
            .ok();
        let original = |mac: syn::Macro, semi: Option<syn::Token![;]>| {
            Stmt::Macro(syn::StmtMacro {
                attrs: attrs.clone(),
                mac,
                semi_token: semi,
            })
        };
        match (name.as_str(), arguments) {
            ("gpu_assert", Some(arguments)) if !arguments.is_empty() => {
                let mut arguments = arguments.into_iter();
                let condition_expr = arguments.next().expect("a first argument");
                let condition = tidy(&condition_expr.to_token_stream());
                let rest: Vec<Expr> = arguments.collect();
                let path = &mac.path;
                out.push(syn::parse_quote!({
                    let __gust_c: bool = #condition_expr;
                    ::gust::trace::__assert(#at, #condition, __gust_c);
                    // The condition is spelled again, so the failure message is the twin's own (`assertion failed:
                    // <condition>`), not the name of the local that holds its value.
                    #path!(#condition_expr #(, #rest)*);
                }));
            }
            ("gpu_log", Some(arguments)) if !arguments.is_empty() => {
                let mut arguments = arguments.into_iter();
                let format = arguments.next().expect("a format");
                let texts: Vec<TokenStream> = arguments
                    .map(|argument| text_of(&quote!(#argument)))
                    .collect();
                let literal = match &format {
                    Expr::Lit(syn::ExprLit {
                        lit: syn::Lit::Str(text),
                        ..
                    }) => Some(text.value()),
                    _ => None,
                };
                out.push(original(mac, Some(semi.unwrap_or_default())));
                match literal {
                    Some(literal) => out.push(syn::parse_quote!(
                        ::gust::trace::__log(#at, #literal, &[#(#texts),*]);
                    )),
                    None => out.push(self.untraced(&format, "a `gpu_log!` format")),
                }
            }
            _ => {
                out.push(self.untraced(&mac, &format!("the macro `{name}!`")));
                out.push(original(mac, semi));
            }
        }
    }
}

fn strip_parens(expression: &Expr) -> &Expr {
    match expression {
        Expr::Paren(inner) => strip_parens(&inner.expr),
        other => other,
    }
}

/// The name of a path expression of one segment.
fn single_name(expression: &Expr) -> Option<&syn::Ident> {
    match strip_parens(expression) {
        Expr::Path(path) if path.qself.is_none() => path.path.get_ident(),
        _ => None,
    }
}

/// Whether `call` is a texture store, `texture.store(x, y, value)`: a method named `store` with three arguments on a
/// single name. The walker sees tokens, not types, but the label is always right: the validator admits a method
/// `store` only on a texture (`MethodNameClash` refuses any other `fn store`, another receiver is
/// `MethodNotInDialect`), so no kernel has a `store` call that is not a texture store.
fn is_texture_store(call: &syn::ExprMethodCall) -> bool {
    call.method == "store" && call.args.len() == 3 && single_name(&call.receiver).is_some()
}

/// A store target: `name[index]` followed by any number of field accesses. The name, the index expression and the
/// fields in source order (none for a plain element).
fn store_target(expression: &Expr) -> Option<(&Expr, &Expr, Vec<&syn::Member>)> {
    let mut members = Vec::new();
    let mut current = strip_parens(expression);
    loop {
        match current {
            Expr::Field(field) => {
                members.push(&field.member);
                current = strip_parens(&field.base);
            }
            Expr::Index(index) if single_name(&index.expr).is_some() => {
                members.reverse();
                return Some((&index.expr, &index.index, members));
            }
            _ => return None,
        }
    }
}

/// A local (one segment) or a field chain rooted at one.
fn is_local_place(expression: &Expr) -> bool {
    match strip_parens(expression) {
        Expr::Field(field) => is_local_place(&field.base),
        other => single_name(other).is_some(),
    }
}

fn compound(op: &BinOp) -> bool {
    matches!(
        op,
        BinOp::AddAssign(_)
            | BinOp::SubAssign(_)
            | BinOp::MulAssign(_)
            | BinOp::DivAssign(_)
            | BinOp::RemAssign(_)
            | BinOp::BitXorAssign(_)
            | BinOp::BitAndAssign(_)
            | BinOp::BitOrAssign(_)
            | BinOp::ShlAssign(_)
            | BinOp::ShrAssign(_)
    )
}

fn is_false(expression: &Expr) -> bool {
    matches!(
        expression,
        Expr::Lit(syn::ExprLit {
            lit: syn::Lit::Bool(syn::LitBool { value: false, .. }),
            ..
        })
    )
}

/// An `if let` or `while let` condition, or a `let` chain.
fn has_let(expression: &Expr) -> bool {
    match expression {
        Expr::Let(_) => true,
        Expr::Binary(binary) => has_let(&binary.left) || has_let(&binary.right),
        Expr::Paren(inner) => has_let(&inner.expr),
        _ => false,
    }
}

/// The names a pattern binds, in order: identifiers, tuples of them and typed or parenthesised ones. `None` for a
/// pattern the walker does not read.
fn bound_names(pattern: &Pat) -> Option<Vec<syn::Ident>> {
    match pattern {
        Pat::Ident(binding) if binding.subpat.is_none() => Some(vec![binding.ident.clone()]),
        Pat::Wild(_) => Some(Vec::new()),
        Pat::Type(typed) => bound_names(&typed.pat),
        Pat::Paren(inner) => bound_names(&inner.pat),
        Pat::Tuple(tuple) => {
            let mut names = Vec::new();
            for element in &tuple.elems {
                names.extend(bound_names(element)?);
            }
            Some(names)
        }
        _ => None,
    }
}

enum Piece {
    Atom(String),
    Open(char),
    Close(char),
    Op(String),
}

fn flatten(tokens: TokenStream, out: &mut Vec<Piece>) {
    let mut operator = String::new();
    let flush = |operator: &mut String, out: &mut Vec<Piece>| {
        if !operator.is_empty() {
            out.push(Piece::Op(std::mem::take(operator)));
        }
    };
    for token in tokens {
        match token {
            TokenTree::Punct(punct) => {
                operator.push(punct.as_char());
                if punct.spacing() == Spacing::Alone {
                    flush(&mut operator, out);
                }
            }
            other => {
                flush(&mut operator, out);
                match other {
                    TokenTree::Group(group) => {
                        let (open, close) = match group.delimiter() {
                            Delimiter::Parenthesis => ('(', ')'),
                            Delimiter::Brace => ('{', '}'),
                            Delimiter::Bracket => ('[', ']'),
                            Delimiter::None => {
                                flatten(group.stream(), out);
                                continue;
                            }
                        };
                        out.push(Piece::Open(open));
                        flatten(group.stream(), out);
                        out.push(Piece::Close(close));
                    }
                    TokenTree::Ident(ident) => out.push(Piece::Atom(ident.to_string())),
                    TokenTree::Literal(literal) => out.push(Piece::Atom(literal.to_string())),
                    TokenTree::Punct(_) => unreachable!("handled above"),
                }
            }
        }
    }
    flush(&mut operator, out);
}

/// The source of an expression's tokens with one fixed spacing (`a.b`, `f(x)`, `a < b && c`, `0u32..8u32`), whatever
/// spacing the compiler's token printer would give.
fn tidy(tokens: &TokenStream) -> String {
    let mut pieces = Vec::new();
    flatten(tokens.clone(), &mut pieces);
    let unary = |index: usize| -> bool {
        let Piece::Op(op) = &pieces[index] else {
            return false;
        };
        matches!(op.as_str(), "-" | "*" | "&" | "&&" | "!")
            && (index == 0
                || matches!(&pieces[index - 1], Piece::Open(_))
                || matches!(&pieces[index - 1], Piece::Op(previous) if previous != "?"))
    };
    let mut out = String::new();
    for (index, piece) in pieces.iter().enumerate() {
        let previous = index.checked_sub(1).map(|before| &pieces[before]);
        let space = match (previous, piece) {
            (None, _) | (_, Piece::Close(_)) | (Some(Piece::Open(_)), _) => false,
            (Some(Piece::Op(op)), _) if matches!(op.as_str(), "." | "::" | ".." | "..=") => false,
            (Some(Piece::Op(_)), _) if unary(index - 1) => false,
            (_, Piece::Op(op))
                if matches!(op.as_str(), "." | "::" | "," | ";" | "?" | ".." | "..=") =>
            {
                false
            }
            (Some(Piece::Atom(_)), Piece::Op(op)) if op == "!" => false,
            (Some(Piece::Atom(_) | Piece::Close(_)), Piece::Open('(' | '[')) => false,
            (Some(Piece::Op(op)), Piece::Open('(' | '[')) if op == "!" => false,
            _ => true,
        };
        if space {
            out.push(' ');
        }
        match piece {
            Piece::Atom(text) | Piece::Op(text) => out.push_str(text),
            Piece::Open(c) | Piece::Close(c) => out.push(*c),
        }
    }
    out
}

#[cfg(test)]
#[path = "../tests/trace.rs"]
mod tests;
