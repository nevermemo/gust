//! Generic helpers and generic inherent methods with trait bounds (M9 plan 2.7, slice m9.g2): static specialisation only.
//!
//! A free helper or a method of an inherent `impl` (one with a receiver) may declare type parameters, bounded by traits
//! of the module and `Copy`, inline or in a `where` clause: `fn total<T: Shape + Named>(a: T, b: T) -> u32`. The Slang
//! text is `uint total<T : Shape & Named>(T a, T b)`, and slangc specialises it for each instantiation. This module
//! holds the checks of the generic list ([`check_signature`]) and the map of bounds the emitter reads ([`bounds`]).
//!
//! - **Bounds** are traits of the module, or `Copy`, which says nothing on the GPU and is dropped. Any other bound is
//!   GUST-E0125 (a std trait such as `Add` or `PartialEq`, `Sized`, `?Sized`, `Fn(..)`, a trait the module does not
//!   declare, a bound with arguments).
//! - **Type arguments are inferred only.** A call with a turbofish is GUST-E0123 (the call checks live in the parent
//!   module), and so is a type parameter that is not the type of some parameter: nothing in a call would fix it.
//! - **A `T` is typed where it is written** (a parameter, a result, `let x: T`) and only as the whole type: a `T` inside
//!   `[T; N]`, a tuple, `Option<T>` or a reference is refused (GUST-E0114), because slangc would have to infer the
//!   element type the way rustc does. A closure that names a generic is refused too (the hoisted function has no
//!   generic list).
//! - **Method calls on a `T`** are judged by name like every method call (D156); the bound traits' impls are methods of
//!   the module, so the macro's tables already hold them, and the call graph already draws an edge to every method of
//!   the name (D162), a superset of the implementors of the bound traits.

use std::collections::HashSet;

use syn::ext::IdentExt as _;
use syn::visit::{self, Visit};

use super::traits::{self, Traits};
use crate::diagnostics::{self, Code};
use crate::names::peel_type;

/// Whether a signature declares anything generic: type, lifetime or const parameters, or a `where` clause.
pub(crate) fn is_generic(signature: &syn::Signature) -> bool {
    !signature.generics.params.is_empty() || signature.generics.where_clause.is_some()
}

/// The names of the items of a module: structs, enums, traits and functions. A generic parameter must not take one.
pub(crate) fn item_names(items: &[syn::Item]) -> HashSet<String> {
    items
        .iter()
        .filter_map(|item| match item {
            syn::Item::Struct(item) => Some(item.ident.unraw().to_string()),
            syn::Item::Enum(item) => Some(item.ident.unraw().to_string()),
            syn::Item::Trait(item) => Some(item.ident.unraw().to_string()),
            syn::Item::Fn(item) => Some(item.sig.ident.unraw().to_string()),
            _ => None,
        })
        .collect()
}

/// Whether `path` is the marker `Copy`: `Copy`, `core::marker::Copy` or `std::marker::Copy`.
fn is_copy_path(path: &syn::Path) -> bool {
    if path
        .segments
        .iter()
        .any(|segment| !segment.arguments.is_none())
    {
        return false;
    }
    let names: Vec<String> = path
        .segments
        .iter()
        .map(|segment| segment.ident.unraw().to_string())
        .collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    matches!(
        names.as_slice(),
        ["Copy"] | ["core" | "std", "marker", "Copy"]
    )
}

/// The trait a bound names, when the module declares it (`T` or `self::T`).
fn module_trait(path: &syn::Path, traits: &Traits) -> Option<String> {
    traits::trait_path_name(path).filter(|name| traits.contains_key(name))
}

/// The bounds of every type parameter of `generics`, in the order the parameters are declared, as the Slang generic list
/// reads them: the inline bounds first, then the `where` predicates, each trait once, `Copy` and everything the
/// validator refuses left out. The validator ran first, so this never sees a bound it refused.
pub(crate) fn bounds(generics: &syn::Generics) -> Vec<(String, Vec<String>)> {
    let mut map: Vec<(String, Vec<String>)> = generics
        .type_params()
        .map(|parameter| {
            let mut found = Vec::new();
            for bound in &parameter.bounds {
                push_bound(&mut found, bound);
            }
            (parameter.ident.unraw().to_string(), found)
        })
        .collect();
    if let Some(clause) = &generics.where_clause {
        for predicate in &clause.predicates {
            let syn::WherePredicate::Type(predicate) = predicate else {
                continue;
            };
            let syn::Type::Path(path) = &predicate.bounded_ty else {
                continue;
            };
            let Some(ident) = path.path.get_ident() else {
                continue;
            };
            let name = ident.unraw().to_string();
            if let Some((_, found)) = map.iter_mut().find(|(declared, _)| *declared == name) {
                for bound in &predicate.bounds {
                    push_bound(found, bound);
                }
            }
        }
    }
    map
}

fn push_bound(found: &mut Vec<String>, bound: &syn::TypeParamBound) {
    let syn::TypeParamBound::Trait(bound) = bound else {
        return;
    };
    let Some(name) = traits::trait_path_name(&bound.path) else {
        return;
    };
    if name != "Copy" && !found.contains(&name) {
        found.push(name);
    }
}

/// Std traits named in the message of a refused bound, so the text can say what the bound would have meant.
const STD_BOUNDS: &[&str] = &[
    "Add",
    "Sub",
    "Mul",
    "Div",
    "Rem",
    "Neg",
    "Not",
    "BitAnd",
    "BitOr",
    "BitXor",
    "Shl",
    "Shr",
    "AddAssign",
    "SubAssign",
    "MulAssign",
    "DivAssign",
    "PartialEq",
    "Eq",
    "PartialOrd",
    "Ord",
    "Clone",
    "Default",
    "Debug",
    "Display",
    "Hash",
    "Sized",
    "Send",
    "Sync",
    "Into",
    "From",
    "Iterator",
    "Fn",
    "FnMut",
    "FnOnce",
];

/// Checks the generic list of the free helper or inherent method `signature` with the body `block`.
///
/// `traits` are the traits of the module and `items` its items (for the names a parameter must not take). The first
/// problem found is the error.
pub(crate) fn check_signature(
    signature: &syn::Signature,
    block: &syn::Block,
    traits: &Traits,
    items: &[syn::Item],
) -> syn::Result<()> {
    let declared = check_list(signature, traits, items, true)?;
    let mut scan = Scan {
        declared: &declared,
        nesting: 0,
        kernel: false,
        errors: diagnostics::Collector::default(),
    };
    for argument in &signature.inputs {
        if let syn::FnArg::Typed(argument) = argument {
            scan.visit_type(&argument.ty);
        }
    }
    scan.visit_return_type(&signature.output);
    scan.visit_block(block);
    scan.errors.finish()
}

/// Checks the generic list of a kernel that an instance list monomorphises (slice m14.g1, P1 and P3 of the ruling) and
/// returns the names of its type parameters, in order. The list is judged as a helper's is (bounds, names, no
/// lifetimes, constants or defaults), except that no parameter has to be the type of a parameter (the instance list
/// fixes the type, so nothing is inferred), and `T` may also be the view of a `Columns<T>` group (slice m14.c1g; an
/// `RWColumns<T>` passes this scan too, so that the column pass refuses it per instance, GUST-E0129) or the element
/// type of a `StructuredBuffer` or an `RWStructuredBuffer` parameter. In the signature and the body `T` stands as a
/// whole type only, and a path through it (`T::f()`, `T { .. }`, `T::Item`), a closure or a macro call that names it
/// is refused (GUST-E0114): the rewrite of the instance lowers single-segment type paths only.
pub(crate) fn check_kernel_signature(
    signature: &syn::Signature,
    block: &syn::Block,
    traits: &Traits,
    items: &[syn::Item],
) -> syn::Result<Vec<String>> {
    let declared = check_list(signature, traits, items, false)?;
    let mut scan = Scan {
        declared: &declared,
        nesting: 0,
        kernel: true,
        errors: diagnostics::Collector::default(),
    };
    for argument in &signature.inputs {
        if let syn::FnArg::Typed(argument) = argument {
            scan.visit_parameter(&argument.ty);
        }
    }
    scan.visit_return_type(&signature.output);
    scan.visit_block(block);
    scan.errors.finish()?;
    Ok(declared)
}

/// The checks of a generic list: parameters, bounds and `where` predicates. `inferred` is true for a helper, whose type
/// arguments are inferred from its arguments, so each parameter must be the whole type of one of them (GUST-E0123).
/// Returns the names of the type parameters.
fn check_list(
    signature: &syn::Signature,
    traits: &Traits,
    items: &[syn::Item],
    inferred: bool,
) -> syn::Result<Vec<String>> {
    let generics = &signature.generics;
    let taken = item_names(items);
    let mut declared: Vec<String> = Vec::new();
    for parameter in &generics.params {
        match parameter {
            syn::GenericParam::Lifetime(lifetime) => {
                return Err(diagnostics::error(
                    Code::ExternOrGenericFunction,
                    lifetime,
                    "a lifetime parameter is not part of the dialect: a GPU function takes values, not references",
                ));
            }
            syn::GenericParam::Const(constant) => {
                return Err(diagnostics::error(
                    Code::ExternOrGenericFunction,
                    constant,
                    "a const generic parameter is not part of the dialect: a type parameter takes the traits of the module as bounds, and an array length is a literal",
                ));
            }
            syn::GenericParam::Type(parameter) => {
                if parameter.eq_token.is_some() || parameter.default.is_some() {
                    return Err(diagnostics::error(
                        Code::ExternOrGenericFunction,
                        parameter,
                        "a default type for a type parameter is not part of the dialect: type arguments are inferred from the arguments of the call",
                    ));
                }
                let name = parameter.ident.unraw().to_string();
                if let Some(problem) = name_problem(&name, &taken) {
                    return Err(diagnostics::error(
                        Code::MethodNameClash,
                        &parameter.ident,
                        problem,
                    ));
                }
                for bound in &parameter.bounds {
                    check_bound(bound, traits)?;
                }
                declared.push(name);
            }
        }
    }
    if let Some(clause) = &generics.where_clause {
        for predicate in &clause.predicates {
            let syn::WherePredicate::Type(predicate) = predicate else {
                return Err(diagnostics::error(
                    Code::ExternOrGenericFunction,
                    predicate,
                    "a lifetime predicate is not part of the dialect",
                ));
            };
            let bounded = match &predicate.bounded_ty {
                syn::Type::Path(path) if path.qself.is_none() => {
                    path.path.get_ident().map(|ident| ident.unraw().to_string())
                }
                _ => None,
            };
            if predicate.lifetimes.is_some()
                || !bounded.as_ref().is_some_and(|name| declared.contains(name))
            {
                return Err(diagnostics::error(
                    Code::ExternOrGenericFunction,
                    predicate,
                    "a `where` predicate bounds a type parameter of the function (`where T: Shape`): other predicates have no meaning in the dialect",
                ));
            }
            for bound in &predicate.bounds {
                check_bound(bound, traits)?;
            }
        }
    }
    // Every type parameter is the whole type of some parameter, so the call infers it (rustc and slangc agree on that).
    for name in &declared {
        let fixed = !inferred
            || signature.inputs.iter().any(|argument| match argument {
                syn::FnArg::Typed(argument) => is_bare(&argument.ty, name),
                syn::FnArg::Receiver(_) => false,
            });
        if !fixed {
            return Err(diagnostics::error(
                Code::TurbofishOnGenericCall,
                generics,
                format!(
                    "the type parameter `{name}` is not the type of any parameter, so a call would have to spell it out (`f::<X>(..)`) or rely on the expected type: type arguments are inferred from the arguments only, so give a parameter the type `{name}`"
                ),
            ));
        }
    }
    // Every type parameter has a trait of the module among its bounds (`Copy` is dropped and does not count): that is
    // what keeps a type argument a struct or an enum of the module (GUST-E0121 for the impls), and keeps a primitive,
    // a tuple or an array, whose Slang type an unsuffixed literal would fix differently, out of `T`.
    let bounded = bounds(generics);
    for name in &declared {
        let has_trait = bounded
            .iter()
            .any(|(declared, found)| declared == name && !found.is_empty());
        if !has_trait {
            return Err(diagnostics::error(
                Code::StdTraitBound,
                generics,
                format!(
                    "the type parameter `{name}` needs a trait of this module as a bound (`{name}: Shape`): with no bound, or with `Copy` alone, it could be a number, a tuple or an array, and the dialect specialises a generic for the structs and enums of the module only"
                ),
            ));
        }
    }
    Ok(declared)
}

/// Why a type parameter cannot be called `name`, or `None`.
fn name_problem(name: &str, taken: &HashSet<String>) -> Option<String> {
    let dialect = matches!(
        name,
        "Self"
            | "f32"
            | "float"
            | "i32"
            | "int"
            | "u32"
            | "uint"
            | "bool"
            | "Option"
            | "Result"
            | "Workgroup"
            | "SV_DispatchThreadID"
            | "SV_GroupThreadID"
            | "SV_GroupID"
            | "LocalId"
            | "GroupId"
    ) || super::UNSUPPORTED_PRIMITIVES.contains(&name)
        || crate::math_types::math_type(name).is_some();
    if dialect {
        return Some(format!(
            "`{name}` is a type of the dialect, and a type parameter of that name would hide it in the function: choose another name (`T`, `Item`)"
        ));
    }
    if taken.contains(name) {
        return Some(format!(
            "`{name}` is also the name of an item of this module, and a type parameter of that name would hide it in the function, where the Slang text would read the item: choose another name"
        ));
    }
    None
}

/// Whether `ty` is exactly the name `name` (parentheses aside).
fn is_bare(ty: &syn::Type, name: &str) -> bool {
    match peel_type(ty) {
        syn::Type::Path(path) => {
            path.qself.is_none()
                && path
                    .path
                    .get_ident()
                    .is_some_and(|ident| ident.unraw() == name)
        }
        _ => false,
    }
}

fn check_bound(bound: &syn::TypeParamBound, traits: &Traits) -> syn::Result<()> {
    let syn::TypeParamBound::Trait(trait_bound) = bound else {
        return Err(diagnostics::error(
            Code::ExternOrGenericFunction,
            bound,
            "a lifetime bound is not part of the dialect: a GPU function takes values, not references",
        ));
    };
    if trait_bound.lifetimes.is_some() {
        return Err(diagnostics::error(
            Code::StdTraitBound,
            bound,
            "a `for<'a>` bound is not part of the dialect",
        ));
    }
    if !matches!(trait_bound.modifier, syn::TraitBoundModifier::None) {
        return Err(diagnostics::error(
            Code::StdTraitBound,
            bound,
            "`?Sized` is a std bound: the dialect accepts the traits of the module and `Copy` only",
        ));
    }
    if module_trait(&trait_bound.path, traits).is_some() || is_copy_path(&trait_bound.path) {
        return Ok(());
    }
    let written = trait_bound
        .path
        .segments
        .last()
        .map(|segment| segment.ident.unraw().to_string())
        .unwrap_or_default();
    let message = if STD_BOUNDS.contains(&written.as_str()) {
        format!(
            "`{written}` is a std trait: a generic bound is a trait of this module or `Copy`, because the arithmetic and comparison traits have no GPU lowering yet; declare a trait with the methods you need (`trait Combine {{ fn combine(&self, other: Self) -> Self; }}`) and implement it for the types"
        )
    } else {
        format!(
            "`{written}` is not a trait declared in this module: a generic bound is a trait of this `#[gpu_module]` module or `Copy` (a bound with arguments, a trait from elsewhere and a std trait are refused)"
        )
    };
    Err(diagnostics::error(Code::StdTraitBound, bound, message))
}

/// The scan of a generic function's signature and body: a type parameter stands as a whole type only, and a closure does
/// not name one.
struct Scan<'a> {
    declared: &'a [String],
    /// How many compound types (arrays, tuples, references, paths with arguments) enclose the type being visited.
    nesting: usize,
    /// Whether the function is a kernel that an instance list monomorphises (slice m14.g1): its buffer parameters may
    /// take `T` as the element type, and the body may not reach `T` any way but as a whole type (`T::f()`, `T { .. }`,
    /// a macro call that names it), because the rewrite of an instance lowers single-segment type paths only.
    kernel: bool,
    errors: diagnostics::Collector,
}

impl<'ast> Scan<'_> {
    fn names(&self, ident: &syn::Ident) -> bool {
        let name = ident.unraw().to_string();
        self.declared.contains(&name)
    }

    /// Whether `path` starts with a type parameter and goes on (`T::f`) or is `T` followed by nothing in a struct form.
    fn starts_with_declared(&self, path: &syn::Path) -> bool {
        path.segments
            .first()
            .is_some_and(|first| self.names(&first.ident))
    }

    /// A parameter type of a kernel: `T` may be the element type of a `StructuredBuffer` or `RWStructuredBuffer`
    /// (P1) or the view of a column group, `Columns<T>` (slice m14.c1g: the spelling `Columns` or `gust::Columns`, as
    /// the column pass reads it; `RWColumns<T>` is admitted here too, and the column pass refuses it, GUST-E0129);
    /// every other position is judged by [`Visit::visit_type`], so `Columns<[T; N]>` and `Columns<Option<T>>` stay
    /// refused.
    fn visit_parameter(&mut self, ty: &'ast syn::Type) {
        if let syn::Type::Path(path) = ty
            && path.qself.is_none()
            && let Some(last) = path.path.segments.last()
            && match path.path.segments.len() {
                1 => matches!(
                    last.ident.unraw().to_string().as_str(),
                    "StructuredBuffer" | "RWStructuredBuffer" | "Columns" | "RWColumns"
                ),
                2 => {
                    path.path.segments[0].ident.unraw() == "gust"
                        && matches!(
                            last.ident.unraw().to_string().as_str(),
                            "Columns" | "RWColumns"
                        )
                }
                _ => false,
            }
            && let syn::PathArguments::AngleBracketed(arguments) = &last.arguments
        {
            for argument in &arguments.args {
                let bare = matches!(
                    argument,
                    syn::GenericArgument::Type(element)
                        if self.declared.iter().any(|name| is_bare(element, name))
                );
                if !bare {
                    self.nesting += 1;
                    self.visit_generic_argument(argument);
                    self.nesting -= 1;
                }
            }
            return;
        }
        self.visit_type(ty);
    }
}

impl<'ast> Visit<'ast> for Scan<'_> {
    fn visit_type(&mut self, ty: &'ast syn::Type) {
        match ty {
            syn::Type::Paren(inner) => self.visit_type(&inner.elem),
            syn::Type::Group(inner) => self.visit_type(&inner.elem),
            syn::Type::Path(path) if path.qself.is_none() && path.path.get_ident().is_some() => {
                let ident = path.path.get_ident().expect("checked");
                if self.nesting > 0 && self.names(ident) {
                    self.errors.push(diagnostics::error(
                        Code::ExternOrGenericFunction,
                        ty,
                        format!(
                            "the type parameter `{ident}` stands as a whole type (a parameter, a result or a `let` annotation), not inside an array, a tuple, an `Option` or a reference (as the element of a buffer it stands bare, `StructuredBuffer<T>`, and as the view of a column group it stands bare, `Columns<T>`, never `Columns<[T; N]>` or `Columns<Option<T>>`): slangc would have to infer that type the way rustc does"
                        ),
                    ));
                }
            }
            _ => {
                self.nesting += 1;
                visit::visit_type(self, ty);
                self.nesting -= 1;
            }
        }
    }

    fn visit_type_path(&mut self, ty: &'ast syn::TypePath) {
        // `T::Item` and `<T as A>::Item`: no trait of the dialect has an associated type, so rustc refuses these too;
        // refuse them here with the reason.
        if let Some(first) = ty.path.segments.first()
            && self.names(&first.ident)
            && ty.path.segments.len() > 1
        {
            self.errors.push(diagnostics::error(
                Code::ExternOrGenericFunction,
                ty,
                "a path through a type parameter (`T::Item`) is not part of the dialect: a trait declares methods only",
            ));
            return;
        }
        visit::visit_type_path(self, ty);
    }

    fn visit_expr_closure(&mut self, closure: &'ast syn::ExprClosure) {
        let mentions = quote::ToTokens::to_token_stream(closure)
            .into_iter()
            .any(|tree| mentions_declared(&tree, self.declared));
        if mentions {
            self.errors.push(diagnostics::error(
                Code::ExternOrGenericFunction,
                closure,
                "a closure in a generic function cannot name the type parameter: the closure becomes a function of its own in the Slang text, with no generic list; give the closure concrete types or call a generic helper from it",
            ));
        }
    }

    fn visit_expr_path(&mut self, path: &'ast syn::ExprPath) {
        if self.kernel
            && path.qself.is_none()
            && path.path.segments.len() > 1
            && self.starts_with_declared(&path.path)
        {
            self.errors.push(diagnostics::error(
                Code::ExternOrGenericFunction,
                path,
                "a path through a type parameter (`T::f()`) is not part of the dialect for a generic kernel: the instance \
                 rewrite lowers types only; call a method on a value of the type (`value.f()`)",
            ));
            return;
        }
        visit::visit_expr_path(self, path);
    }

    fn visit_expr_struct(&mut self, literal: &'ast syn::ExprStruct) {
        if self.kernel && self.starts_with_declared(&literal.path) {
            self.errors.push(diagnostics::error(
                Code::ExternOrGenericFunction,
                literal,
                "a struct literal of a type parameter (`T { .. }`) is not part of the dialect for a generic kernel: a \
                 value of `T` comes from a buffer element; write the literal in a trait method",
            ));
            return;
        }
        visit::visit_expr_struct(self, literal);
    }

    fn visit_pat_struct(&mut self, pattern: &'ast syn::PatStruct) {
        if self.kernel && self.starts_with_declared(&pattern.path) {
            self.errors.push(diagnostics::error(
                Code::ExternOrGenericFunction,
                pattern,
                "a pattern of a type parameter (`T { .. }`) is not part of the dialect for a generic kernel",
            ));
            return;
        }
        visit::visit_pat_struct(self, pattern);
    }

    fn visit_pat_tuple_struct(&mut self, pattern: &'ast syn::PatTupleStruct) {
        if self.kernel && self.starts_with_declared(&pattern.path) {
            self.errors.push(diagnostics::error(
                Code::ExternOrGenericFunction,
                pattern,
                "a pattern of a type parameter (`T(..)`) is not part of the dialect for a generic kernel",
            ));
            return;
        }
        visit::visit_pat_tuple_struct(self, pattern);
    }

    fn visit_macro(&mut self, call: &'ast syn::Macro) {
        if self.kernel
            && call
                .tokens
                .clone()
                .into_iter()
                .any(|tree| mentions_declared(&tree, self.declared))
        {
            self.errors.push(diagnostics::error(
                Code::ExternOrGenericFunction,
                call,
                "a macro call in a generic kernel cannot name the type parameter: the instance rewrite does not read \
                 inside a macro call; name the type outside the macro",
            ));
        }
    }
}

fn mentions_declared(tree: &proc_macro2::TokenTree, declared: &[String]) -> bool {
    match tree {
        proc_macro2::TokenTree::Ident(ident) => declared.contains(&ident.unraw().to_string()),
        proc_macro2::TokenTree::Group(group) => group
            .stream()
            .into_iter()
            .any(|inner| mentions_declared(&inner, declared)),
        _ => false,
    }
}
