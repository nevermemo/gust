//! The traced copy of a kernel's twin body (spike m15.t1, `Captured::trace_element`).
//!
//! Under `GUST_DEBUG=1`, in the builds that have `capture`, the module holds a second copy of the portable body,
//! `__gust_trace_<kernel>`, with a call into `gust::trace` after each traced statement. Only `trace_element` runs it; the
//! ordinary twin and the shadow function are untouched. The walker sees tokens, not types: it records what a statement
//! binds, assigns or stores, the value of each `if` and `while` condition, the loop variable of each `for` iteration,
//! `return`, `gpu_assert!` and `gpu_log!`. A statement form it does not handle becomes an `Untraced` event, never a
//! silent gap; what is inside an expression (a `let` initialiser, a closure, a call) is not walked.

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

/// The `TraceValue` impl of one struct of the module (named, tuple or unit), or nothing for a generic one.
pub(super) fn value_impl(item: &syn::ItemStruct) -> TokenStream {
    if !item.generics.params.is_empty() {
        return TokenStream::new();
    }
    let name = &item.ident;
    let label = name.unraw().to_string();
    let field_text = |member: TokenStream| text_of(&quote!(self.#member));
    let body = match &item.fields {
        syn::Fields::Named(fields) => {
            let names: Vec<_> = fields
                .named
                .iter()
                .map(|field| field.ident.clone().expect("a named field"))
                .collect();
            let holes = names
                .iter()
                .map(|field| format!("{}: {{}}", field.unraw()))
                .collect::<Vec<_>>()
                .join(", ");
            let format = format!("{label} {{{{ {holes} }}}}");
            let texts = names.iter().map(|field| field_text(quote!(#field)));
            if names.is_empty() {
                quote!(::std::string::String::from(#label))
            } else {
                quote!(::std::format!(#format, #(#texts),*))
            }
        }
        syn::Fields::Unnamed(fields) => {
            let indices = (0..fields.unnamed.len()).map(syn::Index::from);
            let holes = vec!["{}"; fields.unnamed.len()].join(", ");
            let format = format!("{label}({holes})");
            let texts = indices.map(|index| field_text(quote!(#index)));
            quote!(::std::format!(#format, #(#texts),*))
        }
        syn::Fields::Unit => quote!(::std::string::String::from(#label)),
    };
    quote! {
        #[cfg(any(test, gust_dual))]
        impl ::gust::trace::TraceValue for #name {
            fn trace_text(&self) -> ::std::string::String {
                #body
            }
        }
    }
}

/// The text of the value of `expr` as the trace spells it (`TraceValue`, or `<not shown>`).
fn text_of(expr: &TokenStream) -> TokenStream {
    quote! {
        {
            use ::gust::trace::{__NotShown as _, __Shown as _};
            (&::gust::trace::__Probe(&(#expr))).__text()
        }
    }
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
        let statements = std::mem::take(&mut block.stmts);
        let mut walked = Vec::with_capacity(statements.len() * 2);
        for statement in statements {
            self.statement(statement, &mut walked);
        }
        block.stmts = walked;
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
                let walked = self.if_expression(branch);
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
            Expr::Break(_) | Expr::Continue(_) => out.push(Stmt::Expr(expression, semi)),
            Expr::Match(_) => {
                out.push(self.untraced(&expression, "match"));
                out.push(Stmt::Expr(expression, semi));
            }
            other => {
                out.push(self.untraced(&other, "a statement the walker does not read"));
                out.push(Stmt::Expr(other, semi));
            }
        }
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
            // `buffer[index] = value`: each operand is evaluated once, the right one first.
            Expr::Index(index) if single_name(&index.expr).is_some() => {
                let base = &index.expr;
                let label = tidy(&base.to_token_stream());
                let position = &index.index;
                let index_text = text_of(&quote!(__gust_i));
                let store: Stmt = match op {
                    None => {
                        let value_text = text_of(&quote!(__gust_v));
                        syn::parse_quote!({
                            let __gust_v = #right;
                            let __gust_i = #position;
                            let __gust_t = #value_text;
                            #base[__gust_i] = __gust_v;
                            ::gust::trace::__store(#at, #label, #index_text, __gust_t);
                        })
                    }
                    Some(op) => {
                        let value_text = text_of(&quote!(#base[__gust_i]));
                        syn::parse_quote!({
                            let __gust_v = #right;
                            let __gust_i = #position;
                            #base[__gust_i] #op __gust_v;
                            ::gust::trace::__store(#at, #label, #index_text, #value_text);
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
    fn if_expression(&self, mut branch: syn::ExprIf) -> Expr {
        let at = self.at(&branch);
        self.block(&mut branch.then_branch);
        branch.else_branch = branch.else_branch.take().map(|(token, other)| {
            let walked = match *other {
                Expr::If(inner) if is_false(&inner.cond) => Expr::If(inner),
                Expr::If(inner) => self.if_expression(inner),
                Expr::Block(mut block) => {
                    self.block(&mut block.block);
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
mod tests {
    use super::*;

    /// The kernels of the spike's correctness test, as the macro sees them.
    pub(super) const CORPUS: &[(&str, &str)] = &[
        (
            "agents",
            "mod agents {\n pub struct Particle { pub pos: float, pub vel: float, pub tag: uint }\n #[kernel(workgroup_size(64, 1, 1))]\n pub fn step(id: SV_DispatchThreadID, input: StructuredBuffer<Particle>, mut out: RWStructuredBuffer<Particle>) {\n  let i = id.x;\n  if i < out.len() && i < input.len() {\n   let p = input[i];\n   let d = Vec2::new(p.pos, p.vel);\n   let q = Particle { pos: d.x + d.y, vel: p.vel, tag: p.tag + 1u32 };\n   if p.vel > 1.0f32 {\n    out[i] = Particle { pos: q.pos, vel: 1.0f32, tag: q.tag };\n   } else {\n    out[i] = q;\n   }\n  }\n }\n}",
        ),
        (
            "sums",
            "mod sums {\n #[kernel(workgroup_size(64, 1, 1))]\n pub fn eight(id: SV_DispatchThreadID, input: StructuredBuffer<uint>, mut out: RWStructuredBuffer<uint>) {\n  let i = id.x;\n  if i < out.len() && i < input.len() {\n   let mut acc = 0u32;\n   for k in 0u32..8u32 {\n    acc += k * input[i];\n   }\n   out[i] = acc;\n  }\n }\n}",
        ),
        (
            "shares",
            "mod shares {\n fn share(total: uint, n: uint) -> uint {\n  if n == 0u32 { 0u32 } else { total / n }\n }\n #[kernel(workgroup_size(64, 1, 1))]\n pub fn split(id: SV_DispatchThreadID, input: StructuredBuffer<uint>, mut out: RWStructuredBuffer<uint>) {\n  let i = id.x;\n  if i < out.len() && i < input.len() {\n   let t = input[i];\n   let r = share(t, i % 4u32);\n   out[i] = r;\n  }\n }\n}",
        ),
        (
            "logged",
            "mod logged {\n #[kernel(workgroup_size(64, 1, 1))]\n pub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<uint>) {\n  let i = id.x;\n  gpu_log!(\"v {u}\", i);\n  gpu_assert!(i < 1000u32);\n  out[i] = 1u32;\n }\n}",
        ),
        (
            "untwinned",
            "mod untwinned {\n #[kernel(workgroup_size(64, 1, 1), cpu = \"unsupported\")]\n pub fn zero(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<uint>) {\n  let i = id.x;\n  if i < out.len() { out[i] = 0u32; }\n }\n}",
        ),
    ];

    /// FNV-1a of the expansion of each corpus module with the switch off, taken on main (kernel `Other` profile, then
    /// the `cpu` profile) before the traced copy existed: kill rule 1 of the spike.
    const MAIN_HASHES: &[(&str, u64, u64)] = &[
        ("agents", 0x0ab4_3586_7edf_addc, 0x5817_1393_408f_5ce2),
        ("sums", 0x71e4_46b1_2a64_6564, 0xe1b1_69c8_2b9d_0a21),
        ("shares", 0x230c_e0e6_54a8_5535, 0x723a_2401_7e9f_aae5),
        ("logged", 0xe612_00ee_af23_3719, 0x92f1_15a0_e1b5_7e62),
        ("untwinned", 0x54be_8790_7e2a_2bf0, 0xd322_f35e_388b_204e),
    ];

    fn environment() -> Environment {
        Environment {
            manifest_dir: None,
            export_dir: None,
            package: Some("demo".to_owned()),
            reported_file: None,
        }
    }

    fn expansion(source: &str, profile: Profile) -> String {
        let module: syn::ItemMod = crate::diagnostics::testing::parse_str(source).unwrap();
        expand_in(module, &environment(), profile)
            .unwrap_or_else(|error| panic!("{error}"))
            .to_string()
    }

    fn fnv(text: &str) -> u64 {
        text.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        })
    }

    #[test]
    fn dump_hashes() {
        let _off = crate::slang::debug::force_switch(false);
        for (name, source) in CORPUS {
            for profile in [Profile::Other, Profile::Cpu] {
                let text = expansion(source, profile);
                eprintln!(
                    "HASH {name} {profile:?} {:#018x} len {}",
                    fnv(&text),
                    text.len()
                );
            }
        }
    }

    fn token_count(tokens: TokenStream) -> usize {
        tokens
            .into_iter()
            .map(|tree| match tree {
                TokenTree::Group(group) => 1 + token_count(group.stream()),
                _ => 1,
            })
            .sum()
    }

    /// Measured, not ruled (spike m15.t1): the tokens of a module's expansion with the switch off and on.
    #[test]
    fn measure_token_growth() {
        for (name, source) in CORPUS {
            let count = |on: bool| {
                let _forced = crate::slang::debug::force_switch(on);
                let source = source.replace(
                    "workgroup_size(64, 1, 1)",
                    "workgroup_size(64, 1, 1), debug = \"off\"",
                );
                let module: syn::ItemMod = crate::diagnostics::testing::parse_str(&source).unwrap();
                let tokens = expand_in(module, &environment(), Profile::Other)
                    .unwrap_or_else(|error| panic!("{error}"));
                (token_count(tokens.clone()), tokens.to_string().len())
            };
            let (off, off_bytes) = count(false);
            let (on, on_bytes) = count(true);
            eprintln!(
                "GROWTH {name}: off {off} tokens ({off_bytes} bytes), on {on} tokens ({on_bytes} bytes), +{} tokens (+{:.1}%)",
                on as i64 - off as i64,
                (on as f64 / off as f64 - 1.0) * 100.0
            );
        }
    }

    #[test]
    fn with_the_switch_off_every_expansion_is_main_s() {
        let _off = crate::slang::debug::force_switch(false);
        for (name, source) in CORPUS {
            let (_, other, cpu) = *MAIN_HASHES.iter().find(|row| row.0 == *name).unwrap();
            let text = expansion(source, Profile::Other);
            assert!(!text.contains("__gust_trace") && !text.contains("with_trace"));
            assert_eq!(fnv(&text), other, "{name} changed with the switch off");
            let text = expansion(source, Profile::Cpu);
            assert_eq!(fnv(&text), cpu, "{name} (cpu) changed with the switch off");
        }
    }

    #[test]
    fn the_switch_on_adds_the_traced_copy_to_a_twinned_kernel_only() {
        let _on = crate::slang::debug::force_switch(true);
        for (name, source) in CORPUS {
            let text = expansion(source, Profile::Other);
            let traced = text.contains("__gust_trace_");
            assert_eq!(traced, *name != "untwinned", "{name}");
            let cpu = expansion(source, Profile::Cpu);
            assert!(!cpu.contains("__gust_trace"), "{name} (cpu)");
        }
    }

    #[test]
    fn tidy_spells_expressions_one_way() {
        let spell = |source: &str| tidy(&source.parse::<TokenStream>().unwrap());
        assert_eq!(
            spell("i<out . len ()&&i<input.len()"),
            "i < out.len() && i < input.len()"
        );
        assert_eq!(spell("p.vel>1.0f32"), "p.vel > 1.0f32");
        assert_eq!(spell("! done && -x < *y"), "!done && -x < *y");
        assert_eq!(spell("a[ i + 1 ] . x"), "a[i + 1].x");
        assert_eq!(spell("f ( a , b ) . 0"), "f(a, b).0");
        assert_eq!(spell("0u32 .. 8u32"), "0u32..8u32");
        assert_eq!(spell("a::b(c)"), "a::b(c)");
    }
}
