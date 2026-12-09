//! The lowering of a stage of a batch (m14.dx21u, a split of `task.rs`): the capture list in kernel terms, the
//! enums and structs it declares a private copy of, and the rewrite of its body.

use proc_macro2::TokenStream;
use quote::{ToTokens, format_ident, quote, quote_spanned};
use syn::{ext::IdentExt as _, spanned::Spanned as _, visit_mut::VisitMut};

use super::{
    BatchClause, BatchStage, View, batch_form, enum_decoder, is_atomic_call,
    is_compound_assignment, type_argument, width_name,
};
use crate::{
    diagnostics::{self, Code},
    par_for::{RawBinding, StructElement},
    slang::debug::visit_call_arguments_mut,
};

/// A stage of a batch lowered to what the kernel sees: its list in kernel terms, and what its captures are.
pub(super) struct Lowered {
    pub(super) list: Vec<RawBinding>,
    /// The type the result buffer is bound as, when it is not the type written (an enum result is bound as `u32`).
    pub(super) result: Option<syn::Type>,
    pub(super) stage: BatchStage,
}

/// The handles and parameters `gpu_batch!` wrote into a stage's list (`h: Stage<T>`, `p: Param<T>`, `t: &mut
/// Stage<T>`), and the body lowered: a 2-D view `h[(x, y)]` is a flat `h[y * w + x]` over the width `par_for_w_h` that
/// the extent record holds, and `p.get()` is the scalar `p`.
pub(super) fn lower_batch(
    clause: BatchClause,
    list: Vec<RawBinding>,
    result: Option<&syn::Type>,
    scatter: &[syn::Ident],
    stmts: &mut [syn::Stmt],
    tail: &mut Option<syn::Expr>,
    facts: crate::fusion::Facts,
) -> syn::Result<Lowered> {
    let mut entries = Vec::new();
    let mut views = Vec::new();
    let mut params = Vec::new();
    let mut scalars = Vec::new();
    let mut book = EnumBook::default();
    let mut struct_book = StructBook::default();
    let mut enum_params = Vec::new();
    let mut enum_views = Vec::new();
    for entry in list {
        let RawBinding { name, ty } = entry;
        if let Some(element) = type_argument(&ty, "Stage") {
            views.push(View {
                name: name.clone(),
                rank: 1,
                target: false,
                scatter: false,
            });
            // A view of enum elements: the kernel binds the words, and a load decodes them.
            if let Some((path, definition)) = enum_named(&clause.enums, element) {
                require_zero_word(element, definition)?;
                book.take(path, definition)?;
                enum_views.push((name.clone(), definition.ident.clone()));
                entries.push(RawBinding {
                    name,
                    ty: syn::parse_quote!(&[u32]),
                });
                continue;
            }
            // A view of structs: the kernel binds the structs themselves, under the name the stage declares them by.
            if let Some((path, definition)) = struct_named(&clause.structs, element) {
                struct_book.take(path, definition)?;
                let element = &definition.ident;
                entries.push(RawBinding {
                    name,
                    ty: syn::parse_quote!(&[#element]),
                });
                continue;
            }
            let element = element.clone();
            entries.push(RawBinding {
                name,
                ty: syn::parse_quote!(&[#element]),
            });
            continue;
        }
        if let syn::Type::Reference(reference) = &ty {
            if let (Some(_), Some(element)) = (
                reference.mutability,
                type_argument(&reference.elem, "Stage"),
            ) {
                views.push(View {
                    name: name.clone(),
                    rank: 1,
                    target: true,
                    scatter: scatter.contains(&name),
                });
                // An in-place target of enum elements: the kernel binds the words, a load decodes them and a store
                // encodes the value (D275).
                if let Some((path, definition)) = enum_named(&clause.enums, element) {
                    require_zero_word(element, definition)?;
                    book.take(path, definition)?;
                    enum_views.push((name.clone(), definition.ident.clone()));
                    entries.push(RawBinding {
                        name,
                        ty: syn::parse_quote!(&mut [u32]),
                    });
                    continue;
                }
                // An in-place target of structs: a field or the whole element is stored as written.
                if let Some((path, definition)) = struct_named(&clause.structs, element) {
                    struct_book.take(path, definition)?;
                    let element = &definition.ident;
                    entries.push(RawBinding {
                        name,
                        ty: syn::parse_quote!(&mut [#element]),
                    });
                    continue;
                }
                let element = element.clone();
                entries.push(RawBinding {
                    name,
                    ty: syn::parse_quote!(&mut [#element]),
                });
                continue;
            }
            if matches!(*reference.elem, syn::Type::Slice(_)) {
                return Err(batch_form(
                    &ty,
                    format!(
                        "`{}` is a host slice, and a batch captures the handles of its block and scalars: a host slice \
                         arrives in a later release (s2g); upload it into an `input` and write the input",
                        name.unraw()
                    ),
                ));
            }
        }
        if let Some(element) = type_argument(&ty, "Param") {
            // An enum the block's derive handed over: the record holds its word, and the kernel decodes it.
            if let Some((path, definition)) = enum_named(&clause.enums, element) {
                params.push(name.clone());
                enum_params.push((name.clone(), definition.ident.clone()));
                book.take(path, definition)?;
                entries.push(RawBinding {
                    name,
                    ty: syn::parse_quote!(u32),
                });
                continue;
            }
            if let Some((_, definition)) = struct_named(&clause.structs, element) {
                return Err(diagnostics::error(
                    Code::BatchStructParam,
                    element,
                    format!(
                        "`{}` is a struct, and a `Param` holds a scalar or an enum: a struct is the element of a handle \
                         (`b.input::<{0}>(..)`), which a stage reads and writes by field",
                        definition.ident.unraw()
                    ),
                ));
            }
            if !clause.enums.is_empty() && crate::batch::is_user_type(element) {
                let handed: Vec<String> = clause
                    .enums
                    .iter()
                    .map(|definition| format!("`{}`", definition.ident.unraw()))
                    .collect();
                return Err(batch_form(
                    element,
                    format!(
                        "`{}` is not the name of an enum the block's derives handed over ({}): write the enum's own \
                         name as the type of a parameter or an element (a `use .. as` rename and a `type` alias are not \
                         supported)",
                        element.to_token_stream(),
                        handed.join(", ")
                    ),
                ));
            }
            if !is_scalar_type(element) {
                return Err(batch_form(
                    element,
                    format!(
                        "`{}` is a parameter a body cannot read: only a `u32`, `i32`, `f32`, `bool` or enum parameter \
                         is read (a `(u32, u32)` parameter is a shape, which sizes a stage)",
                        name.unraw()
                    ),
                ));
            }
            params.push(name.clone());
            let element = element.clone();
            entries.push(RawBinding { name, ty: element });
            continue;
        }
        if is_scalar_type(&ty) {
            scalars.push(name.clone());
        }
        entries.push(RawBinding { name, ty });
    }
    // A result of enum elements: the kernel stores its word.
    let mut enum_result = None;
    let mut result_word = None;
    if let Some(ty) = result
        && let Some((path, definition)) = enum_named(&clause.enums, ty)
    {
        require_zero_word(ty, definition)?;
        book.take(path, definition)?;
        enum_result = Some((ty.clone(), definition.ident.clone()));
        result_word = Some(syn::parse_quote!(u32));
    }
    // A result of structs: the kernel stores the struct, bound under the name the stage declares it by.
    if let Some(ty) = result
        && let Some((path, definition)) = struct_named(&clause.structs, ty)
    {
        struct_book.take(path, definition)?;
        let name = &definition.ident;
        result_word = Some(syn::parse_quote!(#name));
    }
    let mut lowering = Lowering {
        views: views
            .iter()
            .map(|view| {
                let decoder = enum_views
                    .iter()
                    .find(|(name, _)| *name == view.name)
                    .map(|(_, definition)| (enum_decoder(definition), definition.clone()));
                (view.name.clone(), view.target, None, decoder)
            })
            .collect(),
        params: params.clone(),
        lvalue: false,
        error: None,
    };
    for statement in stmts.iter_mut() {
        lowering.visit_stmt_mut(statement);
    }
    if let Some(tail) = tail {
        lowering.visit_expr_mut(tail);
    }
    if let Some(error) = lowering.error {
        return Err(error);
    }
    for (view, (_, _, rank, _)) in views.iter_mut().zip(&lowering.views) {
        view.rank = rank.unwrap_or(1);
        if view.rank == 2 {
            entries.push(RawBinding {
                name: width_name(&view.name),
                ty: syn::parse_quote!(u32),
            });
        }
    }
    Ok(Lowered {
        list: entries,
        result: result_word,
        stage: BatchStage {
            builder: clause.builder,
            name: clause.name,
            views,
            params,
            scalars,
            enums: book.enums,
            enum_params,
            enum_checks: book.checks,
            enum_views,
            enum_result,
            structs: struct_book.structs,
            struct_elements: struct_book.elements,
            facts,
            chain: None,
        },
    })
}

/// Whether `ty` is `u32`, `i32`, `f32` or `bool`.
fn is_scalar_type(ty: &syn::Type) -> bool {
    matches!(ty, syn::Type::Path(path) if path.qself.is_none()
        && path.path.get_ident().is_some_and(|ident| matches!(ident.to_string().as_str(), "u32" | "i32" | "f32" | "bool")))
}

/// The function that decodes the word of `definition`: an `if` and `return` per discriminant, the last variant being
/// what any other word gives. A parameter's word is always a variant's (`set` takes the enum); a stored element's word is
/// whatever a stage or the host put there, so the last variant is the rule for it too (D275).
fn enum_decoder_fn(definition: &syn::ItemEnum) -> syn::Result<syn::ItemFn> {
    let name = &definition.ident;
    let variants = enum_variants(definition)?;
    let Some(((last, _), earlier)) = variants.split_last() else {
        unreachable!("`enum_variants` refuses an enum with no variant")
    };
    let decoder = enum_decoder(name);
    let (words, idents): (Vec<u32>, Vec<&syn::Ident>) =
        earlier.iter().map(|(ident, word)| (*word, ident)).unzip();
    Ok(syn::parse_quote! {
        #[allow(non_snake_case)]
        fn #decoder(word: u32) -> #name {
            #(
                if word == #words {
                    return #name::#idents;
                }
            )*
            #name::#last
        }
    })
}

/// The variants of a handed-over enum with their words, in order: each has a discriminant that is an integer literal
/// (the derive writes them all out), and there is at least one.
fn enum_variants(definition: &syn::ItemEnum) -> syn::Result<Vec<(syn::Ident, u32)>> {
    let name = &definition.ident;
    let mut variants = Vec::new();
    for variant in &definition.variants {
        let word = match &variant.discriminant {
            Some((
                _,
                syn::Expr::Lit(syn::ExprLit {
                    lit: syn::Lit::Int(literal),
                    ..
                }),
            )) => literal.base10_parse::<u32>()?,
            _ => {
                return Err(batch_form(
                    variant,
                    "an enum a batch parameter holds has a discriminant written on each variant: derive it with \
                     `#[derive(GpuEnum)]`",
                ));
            }
        };
        variants.push((variant.ident.clone(), word));
    }
    if variants.is_empty() {
        return Err(batch_form(
            name,
            "an enum a batch parameter holds has a variant",
        ));
    }
    Ok(variants)
}

/// The statements, in the user's scope, that check the enum a parameter's type names against the copy a stage was
/// given: every variant of the copy is a variant of `path` with the same word (`P::V as u32 == W`), and every variant of
/// `path` is one of the copy's (an exhaustive `match` in a `const fn`). The copy came from the macro that carries the
/// enum's name, and rustc resolves a macro and a type apart, so the two can differ (a `type` alias, a glob import, the
/// hidden form written by hand): the decoder would then read the words of one enum as the variants of another, with
/// no error at all. This is a compile error at the parameter's type instead.
fn enum_copy_check(path: &syn::Path, variants: &[(syn::Ident, u32)]) -> TokenStream {
    let (idents, words): (Vec<&syn::Ident>, Vec<u32>) =
        variants.iter().map(|(ident, word)| (ident, *word)).unzip();
    quote_spanned! {path.span()=>
        const _: () = {
            #(::core::assert!(#path::#idents as ::core::primitive::u32 == #words);)*
            #[allow(dead_code)]
            const fn __gust_enum_variants(value: #path) {
                match value {
                    #(#path::#idents => {})*
                }
            }
        };
    }
}

/// The enums a stage declares a private copy of, and the checks of each copy against the user's enum: once per enum
/// name, and once per path the enum is written with.
#[derive(Default)]
struct EnumBook {
    enums: Vec<(syn::ItemEnum, syn::ItemFn)>,
    checks: Vec<TokenStream>,
    paths: Vec<String>,
}

impl EnumBook {
    /// Declare the copy of `definition`, the enum that `path` names, unless it is declared already.
    fn take(&mut self, path: &syn::Path, definition: &syn::ItemEnum) -> syn::Result<()> {
        if !self
            .enums
            .iter()
            .any(|(copy, _)| copy.ident == definition.ident)
        {
            let decoder = enum_decoder_fn(definition)?;
            let mut copy = definition.clone();
            copy.attrs.push(syn::parse_quote!(#[derive(PartialEq)]));
            self.enums.push((copy, decoder));
        }
        let written = path.to_token_stream().to_string();
        if !self.paths.contains(&written) {
            self.checks
                .push(enum_copy_check(path, &enum_variants(definition)?));
            self.paths.push(written);
        }
        Ok(())
    }
}

/// The structs a stage declares, one per name, and how each is reached on the host.
#[derive(Default)]
struct StructBook {
    structs: Vec<syn::ItemStruct>,
    elements: Vec<StructElement>,
    /// The path each struct was first written with, as text: a stage reaches one type per name.
    written: Vec<String>,
}

impl StructBook {
    /// Declare `definition`, the struct that `path` names, unless it is declared already.
    fn take(&mut self, path: &syn::Path, definition: &syn::ItemStruct) -> syn::Result<()> {
        let written = path.to_token_stream().to_string();
        if let Some(index) = self
            .structs
            .iter()
            .position(|copy| copy.ident == definition.ident)
        {
            if self.written[index] != written {
                return Err(batch_form(
                    path,
                    format!(
                        "`{}` is written with two paths in one stage (`{}` and `{written}`): a stage reaches one type \
                         per name, so write the struct with one path",
                        definition.ident.unraw(),
                        self.written[index]
                    ),
                ));
            }
            return Ok(());
        }
        let host = host_path(path);
        self.structs.push(struct_copy(definition, &host));
        self.elements.push(StructElement {
            name: definition.ident.clone(),
            host,
        });
        self.written.push(written);
        Ok(())
    }
}

/// The marker a stage's struct carries in front of the path to the user's type (a doc attribute, which every pass leaves
/// alone). The expansion of the module reads it and declares `use <path>;` in place of the struct (D279).
const HOST_PATH_MARKER: &str = "__gust_host_path:";

/// The path to the user's type that a stage's struct is marked with ([`struct_copy`]), when it is.
pub(crate) fn host_path_of(item: &syn::ItemStruct) -> Option<syn::Path> {
    item.attrs.iter().find_map(|attribute| {
        let syn::Meta::NameValue(pair) = &attribute.meta else {
            return None;
        };
        if !pair.path.is_ident("doc") {
            return None;
        }
        let syn::Expr::Lit(syn::ExprLit {
            lit: syn::Lit::Str(text),
            ..
        }) = &pair.value
        else {
            return None;
        };
        let text = text.value();
        let path = text.strip_prefix(HOST_PATH_MARKER)?;
        let tokens = path.parse::<TokenStream>().ok()?;
        diagnostics::parse2(Code::TaskForm, tokens).ok()
    })
}

/// The struct as a stage's module declares it: the definition the derive handed over, public (the kernel's signature
/// names it) and marked with the path to the user's own type.
fn struct_copy(definition: &syn::ItemStruct, host: &TokenStream) -> syn::ItemStruct {
    let mut copy = definition.clone();
    copy.vis = syn::parse_quote!(pub);
    let marker = format!("{HOST_PATH_MARKER}{host}");
    copy.attrs.push(syn::parse_quote!(#[doc = #marker]));
    copy
}

/// The path from a stage's module to the type the user wrote as `path` at the call. The module is declared in the
/// block of the call, one level inside the scope the call is in, so a relative path is reached through `super` (the
/// type, or the `use` that brings it in, is an item of the module the call is in); a path from the crate root is
/// reached as written.
fn host_path(path: &syn::Path) -> TokenStream {
    let first = path
        .segments
        .first()
        .map(|segment| segment.ident.to_string());
    match first.as_deref() {
        _ if path.leading_colon.is_some() => quote!(#path),
        Some("crate" | "$crate") => quote!(#path),
        Some("self") => {
            let rest = path.segments.iter().skip(1);
            quote!(super #(:: #rest)*)
        }
        _ => quote!(super::#path),
    }
}

/// The struct, among those the block's derives handed over, that `ty` is: a plain path whose last segment is the
/// struct's name.
pub(super) fn struct_named<'a>(
    structs: &'a [syn::ItemStruct],
    ty: &'a syn::Type,
) -> Option<(&'a syn::Path, &'a syn::ItemStruct)> {
    let syn::Type::Path(path) = ty else {
        return None;
    };
    let last = path.path.segments.last().filter(|_| path.qself.is_none())?;
    if !last.arguments.is_none() {
        return None;
    }
    structs
        .iter()
        .find(|definition| definition.ident == last.ident)
        .map(|definition| (&path.path, definition))
}

/// GUST-E1012: an enum stored as an element has a variant whose word is 0, because a buffer starts (and is resized) as
/// zeros. Raised at the element type's token. `definition` is the enum a handed-over derive wrote, so each variant has a
/// literal word.
pub(crate) fn require_zero_word(ty: impl ToTokens, definition: &syn::ItemEnum) -> syn::Result<()> {
    if enum_variants(definition)?
        .iter()
        .any(|(_, word)| *word == 0)
    {
        return Ok(());
    }
    Err(diagnostics::error(
        Code::BatchEnumNoZero,
        ty,
        format!(
            "`{0}` is stored as the element of a buffer, and a buffer starts as zeros (and a resize makes zeroed \
             buffers), so `{0}` needs a variant whose word is 0 (`Name = 0`): add one, or keep `{0}` a parameter",
            definition.ident.unraw()
        ),
    ))
}

/// The enum, among those the block's parameters name, that `ty` is: a plain path (`Mode`, `types::Mode`, no generics)
/// whose last segment is the enum's name. The stage's module declares the enum under that name, so a body writes
/// `Mode::Linear` whatever path the parameter's type was written with.
pub(super) fn enum_named<'a>(
    enums: &'a [syn::ItemEnum],
    ty: &'a syn::Type,
) -> Option<(&'a syn::Path, &'a syn::ItemEnum)> {
    let syn::Type::Path(path) = ty else {
        return None;
    };
    let last = path.path.segments.last().filter(|_| path.qself.is_none())?;
    if !last.arguments.is_none() {
        return None;
    }
    enums
        .iter()
        .find(|definition| definition.ident == last.ident)
        .map(|definition| (&path.path, definition))
}

/// A handle of a batch stage as the lowering sees it: its name, whether it is the in-place target, the rank the body
/// indexes it with, and (for enum elements) the decoder's name and the enum's own name.
type LoweredView = (
    syn::Ident,
    bool,
    Option<usize>,
    Option<(syn::Ident, syn::Ident)>,
);

/// The body of a batch stage, rewritten in place, and the first rule it breaks.
struct Lowering {
    /// Each handle: its name, whether it is the in-place target, the rank the body indexes it with, and the function
    /// that decodes a load, with the enum's name, when its elements are enums.
    views: Vec<LoweredView>,
    params: Vec<syn::Ident>,
    /// The expression being visited is the place of an assignment: a store, not a load.
    lvalue: bool,
    error: Option<syn::Error>,
}

impl Lowering {
    fn refuse(&mut self, code: Code, tokens: impl ToTokens, message: impl std::fmt::Display) {
        if self.error.is_none() {
            self.error = Some(diagnostics::error(code, tokens, message));
        }
    }

    fn slot(&self, expression: &syn::Expr) -> Option<usize> {
        let mut expression = expression;
        while let syn::Expr::Paren(paren) = expression {
            expression = &paren.expr;
        }
        let syn::Expr::Path(path) = expression else {
            return None;
        };
        let name = path.path.get_ident().filter(|_| path.qself.is_none())?;
        self.views
            .iter()
            .position(|(view, ..)| view.unraw() == name.unraw())
    }

    /// The enum whose elements the in-place target `place` indexes (`place` is `target[i]` of an enum target).
    fn enum_target(&self, place: &syn::Expr) -> Option<syn::Ident> {
        let mut place = place;
        while let syn::Expr::Paren(paren) = place {
            place = &paren.expr;
        }
        let syn::Expr::Index(index) = place else {
            return None;
        };
        let (_, target, _, decoder) = &self.views[self.slot(&index.expr)?];
        decoder
            .as_ref()
            .filter(|_| *target)
            .map(|(_, name)| name.clone())
    }

    fn is_param(&self, expression: &syn::Expr) -> bool {
        matches!(expression, syn::Expr::Path(path) if path.qself.is_none()
            && path.path.get_ident().is_some_and(|name| self.params.iter().any(|param| param.unraw() == name.unraw())))
    }
}

impl VisitMut for Lowering {
    /// The arguments of a `gpu_assert!` or a `gpu_log!` mean what they mean anywhere else in the body (m15.dbg1s): a pair
    /// index is the flat index, an enum load is decoded, `.get()` is the scalar, and the rank of a view is recorded. The
    /// condition then prints in this lowered form in a report (SEMANTICS 20).
    fn visit_macro_mut(&mut self, mac: &mut syn::Macro) {
        if !visit_call_arguments_mut(self, mac) {
            syn::visit_mut::visit_macro_mut(self, mac);
        }
    }

    fn visit_expr_mut(&mut self, expression: &mut syn::Expr) {
        // Only the node that is the place of an assignment is a store; what is inside it is read.
        let store = core::mem::take(&mut self.lvalue);
        match expression {
            syn::Expr::Assign(assign) => {
                self.visit_expr_mut(&mut assign.right);
                self.lvalue = true;
                self.visit_expr_mut(&mut assign.left);
                // A store into an enum target writes the value's word. The value is bound with its type first (a
                // `match` value needs one, as in a stage's result).
                if let Some(enum_name) = self.enum_target(&assign.left) {
                    let (left, right) = (&assign.left, &assign.right);
                    let local = format_ident!("par_for_enum_store");
                    *expression = syn::parse_quote!({
                        let #local: #enum_name = #right;
                        #left = #local as u32;
                    });
                }
                return;
            }
            syn::Expr::Binary(binary) if is_compound_assignment(&binary.op) => {
                if let Some(enum_name) = self.enum_target(&binary.left) {
                    self.refuse(
                        Code::EnumShape,
                        &binary.left,
                        format!(
                            "an element of `{enum_name}` is assigned with `=` only: a compound assignment is arithmetic, \
                             which an enum has none of (store the new variant: `target[i] = ..`)"
                        ),
                    );
                    return;
                }
                self.visit_expr_mut(&mut binary.right);
                self.lvalue = true;
                self.visit_expr_mut(&mut binary.left);
                return;
            }
            // An atomic on an element of an enum target is arithmetic on the word: refused before the load wrap
            // rewrites its operand.
            syn::Expr::Call(call) if is_atomic_call(call) => {
                if let Some(syn::Expr::Reference(place)) = call.args.first()
                    && let Some(enum_name) = self.enum_target(&place.expr)
                {
                    self.refuse(
                        Code::EnumShape,
                        &place.expr,
                        format!(
                            "an element of `{enum_name}` is assigned with `=` only: an atomic is arithmetic on the \
                             word, which an enum has none of (store the new variant: `target[i] = ..`)"
                        ),
                    );
                    return;
                }
            }
            _ => {}
        }
        syn::visit_mut::visit_expr_mut(self, expression);
        let mut replacement = None;
        match expression {
            syn::Expr::Index(index) => {
                if let Some(slot) = self.slot(&index.expr) {
                    let mut at = &*index.index;
                    while let syn::Expr::Paren(paren) = at {
                        at = &paren.expr;
                    }
                    let (name, target, seen, decoder) = self.views[slot].clone();
                    let rank = match at {
                        syn::Expr::Tuple(tuple) => tuple.elems.len(),
                        _ => 1,
                    };
                    if rank == 0 || (rank == 1 && matches!(at, syn::Expr::Tuple(_))) {
                        self.refuse(
                            Code::TaskIndexRank,
                            &index.index,
                            format!(
                                "`{}` is indexed with one index, `{0}[i]`, or a pair, `{0}[(x, y)]`",
                                name.unraw()
                            ),
                        );
                    } else if rank > 2 {
                        self.refuse(
                            Code::BatchBody,
                            &index.index,
                            format!(
                                "`{}` is indexed with {rank} indices: a view of rank 3 is not in this release; index it \
                                 with one index or a pair",
                                name.unraw()
                            ),
                        );
                    } else if rank == 2 && target {
                        self.refuse(
                            Code::TaskIndexRank,
                            &index.index,
                            format!(
                                "`{}` is the in-place target, which is a flat view of rank 1 in this release: index it \
                                 with its own index",
                                name.unraw()
                            ),
                        );
                    } else if seen.is_some_and(|seen| seen != rank) {
                        self.refuse(
                            Code::TaskIndexRank,
                            &index.index,
                            format!(
                                "`{}` is indexed with one index in one place and with a pair in another: a view has one \
                                 rank",
                                name.unraw()
                            ),
                        );
                    } else {
                        self.views[slot].2 = Some(rank);
                        if let syn::Expr::Tuple(tuple) = at {
                            let (x, y) = (&tuple.elems[0], &tuple.elems[1]);
                            let width = width_name(&name);
                            let flat: syn::Expr = syn::parse_quote!(((#y) * #width + (#x)));
                            *index.index = flat;
                        }
                        // A load of an enum element decodes the word; a store stays as written (its value is
                        // encoded by the assignment that holds it).
                        if let (Some((decoder, _)), false) = (&decoder, store) {
                            let load = syn::Expr::Index(index.clone());
                            replacement = Some(syn::parse_quote!(#decoder(#load)));
                        }
                    }
                }
            }
            syn::Expr::MethodCall(call) => {
                if call.method == "late" {
                    self.refuse(
                        Code::BatchBody,
                        &call.method,
                        "`.late()` (a read of a stage's value that is still being written) is not in this release",
                    );
                } else if call.method == "get"
                    && call.args.is_empty()
                    && self.is_param(&call.receiver)
                {
                    replacement = Some((*call.receiver).clone());
                }
            }
            _ => {}
        }
        if let Some(replacement) = replacement {
            *expression = replacement;
        }
    }
}
