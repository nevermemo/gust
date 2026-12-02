//! Generic kernels by declared instances (slice m14.g1): one `#[kernel]` function with type parameters and an
//! `instances(..)` list becomes one ordinary concrete `#[kernel]` function per instance, before the module is validated.
//!
//! ```text
//! #[kernel(workgroup_size(64, 1, 1), instances(place_a(K = KeyA), place_b(K = KeyB)))]
//! pub fn place<K: Key + Copy>(id: SV_DispatchThreadID, rows: StructuredBuffer<K>, mut out: RWStructuredBuffer<u32>) { .. }
//! ```
//!
//! [`lower`] runs first in [`super::prepare_user_module`], before [`super::variant::lower`] and before
//! [`super::pad::apply`], so the pad pass, the declared limits and the validator read the structs each instance reaches
//! and everything after it (the validator, the classifier, the Slang emitter, the descriptor, the typed call, the CPU
//! twin, the artifacts and the export records) sees ordinary kernels, as it does for the bodies of a variant. An
//! instance is the kernel written by hand with the type parameters replaced by the types of its type map; its name is
//! the name the author gave it, which is its handle type and, through `gpu_{module}_{name}`, its entry point, so two
//! instances never share an artifact key. The generic kernel itself has no handle, entry point, descriptor, artifact or
//! record.
//!
//! The rewrite is a `syn` rewrite of single-segment type paths (`K` where it is a type, never token text): a
//! position it could not reach (`K::f()`, `K { .. }`, a macro call or a closure that names `K`) is refused before it
//! runs (`validate::generics::check_kernel_signature`, GUST-E0114).
//!
//! The generic function as the author wrote it is also emitted for rustc, as a private function that nothing calls,
//! beside the typecheck functions of the kernels (the `extra` items of the expansion): a body that is not valid
//! against its bounds alone (a field or an inherent method of one instance type that no bound gives) is then a rustc
//! error, so the generic source means what each instance means. The twin of an instance calls the instance's own
//! typecheck function (the substituted text), as a kernel written by hand does, so what the twin runs does not depend
//! on the generic original. A proof per instance, `let _ = __gpu_typecheck_generic::<Type>;`, makes rustc check the bounds of each type.
//!
//! The instance list is part of one attribute and names every type parameter by name; its errors are GUST-E0128.

use std::collections::{HashMap, HashSet};

use proc_macro2::TokenStream;
use quote::{ToTokens, format_ident, quote, quote_spanned};
use syn::{
    ext::IdentExt as _,
    visit::{self, Visit},
    visit_mut::{self, VisitMut},
};

use super::kernel_attributes::{InstanceAttribute, instance_attribute, names_instances};
use crate::{
    diagnostics::{self, Code},
    validate::{generics, traits},
};

#[cfg(test)]
#[path = "../tests/instances.rs"]
mod tests;

/// One instance a list made, for the errors the validator reports in it.
#[derive(Clone, Debug)]
pub(crate) struct Instance {
    /// The instance's name: its handle, and the name of its kernel function.
    pub name: String,
    /// The generic kernel it is an instance of.
    pub generic: String,
    /// `(type parameter, type)` of its type map, in the order of the generic kernel's parameters.
    pub types: Vec<(String, String)>,
}

impl Instance {
    /// What an error found in the instance says of it: its name, its generic kernel and its type map.
    fn suffix(&self) -> String {
        let map: Vec<String> = self
            .types
            .iter()
            .map(|(parameter, ty)| format!("{parameter} = {ty}"))
            .collect();
        format!(
            "(in instance `{}` of the generic kernel `{}`: {})",
            self.name,
            self.generic,
            map.join(", ")
        )
    }
}

/// What [`lower`] made of a module.
pub(crate) struct Lowered {
    /// The module with each generic kernel replaced, where it stood, by its instances.
    pub module: syn::ItemMod,
    /// The generic originals and the proofs of their instances, for the `extra` items of the expansion.
    pub kept: TokenStream,
    /// The instances, in source order.
    pub instances: Vec<Instance>,
}

fn is_kernel_attribute(attribute: &syn::Attribute) -> bool {
    attribute.path().is_ident("kernel")
}

/// The function's own `#[kernel]` attribute and its position, when it has one.
fn kernel_attribute(function: &syn::ItemFn) -> Option<(usize, &syn::Attribute)> {
    function
        .attrs
        .iter()
        .enumerate()
        .find(|(_, attribute)| is_kernel_attribute(attribute))
}

/// The kernel a `#[variant(of = ..)]` names. A malformed attribute is the business of `variant::lower`.
fn variant_target(attribute: &syn::Attribute) -> Option<syn::Ident> {
    if !attribute.path().is_ident("variant") {
        return None;
    }
    let mut of = None;
    // A failure of the walk is left for `variant::lower`, which reports it.
    let _ = diagnostics::parse_nested_meta(attribute, Code::InstanceList, |meta| {
        if meta.path.is_ident("of") {
            of = Some(meta.value()?.parse::<syn::Ident>()?);
        } else if meta.input.peek(syn::token::Paren) {
            let content;
            syn::parenthesized!(content in meta.input);
            content.parse::<TokenStream>()?;
        } else if meta.input.peek(syn::Token![=]) {
            meta.value()?.parse::<syn::Expr>()?;
        }
        Ok(())
    });
    of
}

/// The names of a module's items and fields, for the checks of the names an instance list and a type parameter take.
struct Names {
    /// Structs, enums, traits, functions and consts: a name an instance or a type parameter must not take.
    items: HashSet<String>,
    /// The structs and enums, which are the types an instance may name.
    types: HashSet<String>,
    /// The field names of every struct.
    fields: HashSet<String>,
}

fn names_of(items: &[syn::Item]) -> Names {
    let mut names = Names {
        items: generics::item_names(items),
        types: HashSet::new(),
        fields: HashSet::new(),
    };
    for item in items {
        match item {
            syn::Item::Struct(item) => {
                names.types.insert(item.ident.unraw().to_string());
                for field in &item.fields {
                    if let Some(name) = &field.ident {
                        names.fields.insert(name.unraw().to_string());
                    }
                }
            }
            syn::Item::Enum(item) => {
                names.types.insert(item.ident.unraw().to_string());
            }
            syn::Item::Const(item) => {
                names.items.insert(item.ident.unraw().to_string());
            }
            _ => {}
        }
    }
    names
}

/// The names a function binds: its parameters, its `let` patterns and its closure parameters.
fn bound_names(function: &syn::ItemFn) -> HashSet<String> {
    struct Bindings(HashSet<String>);
    impl<'ast> Visit<'ast> for Bindings {
        fn visit_pat_ident(&mut self, pattern: &'ast syn::PatIdent) {
            self.0.insert(pattern.ident.unraw().to_string());
            visit::visit_pat_ident(self, pattern);
        }
    }
    let mut bindings = Bindings(HashSet::new());
    bindings.visit_item_fn(function);
    bindings.0
}

/// Replaces a type parameter by its type where it is a whole type: a single-segment `Type::Path` with no arguments.
struct Substitute<'a> {
    types: &'a HashMap<String, syn::Type>,
}

impl VisitMut for Substitute<'_> {
    fn visit_type_mut(&mut self, ty: &mut syn::Type) {
        if let syn::Type::Path(path) = ty
            && path.qself.is_none()
            && path.path.leading_colon.is_none()
            && path.path.segments.len() == 1
            && let Some(segment) = path.path.segments.first()
            && segment.arguments.is_none()
            && let Some(replacement) = self.types.get(&segment.ident.unraw().to_string())
        {
            *ty = replacement.clone();
            return;
        }
        visit_mut::visit_type_mut(self, ty);
    }
}

/// The type of a type map as a plain name of a struct or an enum of the module, or the error.
fn module_type_name(ty: &syn::Type, names: &Names) -> syn::Result<String> {
    let plain = match ty {
        syn::Type::Path(path)
            if path.qself.is_none()
                && path.path.leading_colon.is_none()
                && path.path.segments.len() == 1 =>
        {
            path.path.get_ident().map(|ident| ident.unraw().to_string())
        }
        _ => None,
    };
    match plain {
        Some(name) if names.types.contains(&name) => Ok(name),
        Some(name) => Err(diagnostics::error(
            Code::InstanceList,
            ty,
            format!(
                "`{name}` is not a struct or an enum of this module: an instance takes a struct or a field-less enum \
                 of the `#[gpu_module]` module that implements the bounds (a scalar needs a wrapper struct)"
            ),
        )),
        None => Err(diagnostics::error(
            Code::InstanceList,
            ty,
            "a type of an instance is the plain name of a struct or a field-less enum of this module (`K = KeyA`): a \
             path, a tuple, an array, a reference or a type with arguments is not one",
        )),
    }
}

/// Lowers every generic kernel of `module` to its instances. A module with no generic kernel and no `instances(..)`
/// comes back as it is, with nothing kept: no expansion without the feature changes.
pub(crate) fn lower(mut module: syn::ItemMod) -> syn::Result<Lowered> {
    let unchanged = |module: syn::ItemMod| Lowered {
        module,
        kept: TokenStream::new(),
        instances: Vec::new(),
    };
    let Some((_, items)) = module.content.as_mut() else {
        return Ok(unchanged(module));
    };
    let touched = items.iter().any(|item| {
        matches!(item, syn::Item::Fn(function)
        if kernel_attribute(function).is_some_and(|(_, attribute)| {
            !function.sig.generics.params.is_empty() || names_instances(attribute)
        }))
    });
    if !touched {
        return Ok(unchanged(module));
    }
    let names = names_of(items);
    let trait_table = traits::trait_table(items);
    // The generic kernels and the instance names their lists make, for `#[variant(of = ..)]`. A malformed list is
    // reported where the kernel is lowered, so it is skipped here.
    let mut generic_kernels: HashSet<String> = HashSet::new();
    let mut instance_kernels: HashSet<String> = HashSet::new();
    for item in items.iter() {
        let syn::Item::Fn(function) = item else {
            continue;
        };
        let Some((_, attribute)) = kernel_attribute(function) else {
            continue;
        };
        if function.sig.generics.params.is_empty() {
            continue;
        }
        generic_kernels.insert(function.sig.ident.unraw().to_string());
        if let Ok(Some(list)) = instance_attribute(attribute) {
            instance_kernels.extend(
                list.entries
                    .iter()
                    .map(|entry| entry.name.unraw().to_string()),
            );
        }
    }
    for item in items.iter() {
        let syn::Item::Fn(function) = item else {
            continue;
        };
        for attribute in &function.attrs {
            let Some(target) = variant_target(attribute) else {
                continue;
            };
            let target_name = target.unraw().to_string();
            if generic_kernels.contains(&target_name) {
                return Err(diagnostics::error(
                    Code::InstanceList,
                    &target,
                    format!(
                        "`{target}` is a generic kernel, and a generic kernel has no variants in this release: its \
                         instances are ordinary kernels, and a variant of an instance is not a thing yet"
                    ),
                ));
            }
            if instance_kernels.contains(&target_name) {
                return Err(diagnostics::error(
                    Code::InstanceList,
                    &target,
                    format!(
                        "`{target}` is an instance of a generic kernel, and an instance has no variants in this \
                         release: a variant of an instance is not a thing yet"
                    ),
                ));
            }
        }
    }

    let mut lowered_items: Vec<syn::Item> = Vec::with_capacity(items.len());
    let mut kept = TokenStream::new();
    let mut instances = Vec::new();
    // Every instance name of the module, so that two generic kernels cannot make one.
    let mut instance_names: HashSet<String> = HashSet::new();
    let snapshot = items.clone();
    for item in items.drain(..) {
        let syn::Item::Fn(function) = item else {
            lowered_items.push(item);
            continue;
        };
        let Some((position, attribute)) = kernel_attribute(&function) else {
            lowered_items.push(syn::Item::Fn(function));
            continue;
        };
        let generic = !function.sig.generics.params.is_empty();
        let attribute = attribute.clone();
        let list = instance_attribute(&attribute)?;
        let list = match (generic, list) {
            (false, None) => {
                lowered_items.push(syn::Item::Fn(function));
                continue;
            }
            (false, Some(list)) => {
                return Err(diagnostics::error(
                    Code::InstanceList,
                    &list.list,
                    format!(
                        "`{}` has no type parameter, so it has no instances: write `instances(..)` on a generic \
                         kernel, or drop it",
                        function.sig.ident
                    ),
                ));
            }
            (true, None) => {
                return Err(diagnostics::error(
                    Code::InstanceList,
                    &function.sig.ident,
                    format!(
                        "the generic kernel `{0}` needs the list of its instances on its attribute: \
                         `#[kernel(instances({0}_a(T = TypeA), {0}_b(T = TypeB)))]`",
                        function.sig.ident
                    ),
                ));
            }
            (true, Some(list)) => list,
        };
        let made = expand_kernel(
            &function,
            position,
            list,
            &snapshot,
            &names,
            &trait_table,
            &mut instance_names,
        )?;
        for function in made.functions {
            lowered_items.push(syn::Item::Fn(function));
        }
        kept.extend(made.kept);
        instances.extend(made.instances);
    }
    if let Some((_, items)) = module.content.as_mut() {
        *items = lowered_items;
    }
    Ok(Lowered {
        module,
        kept,
        instances,
    })
}

/// What one generic kernel became.
struct Made {
    functions: Vec<syn::ItemFn>,
    kept: TokenStream,
    instances: Vec<Instance>,
}

/// The instances of one generic kernel, and its original kept for rustc.
fn expand_kernel(
    function: &syn::ItemFn,
    position: usize,
    list: InstanceAttribute,
    items: &[syn::Item],
    names: &Names,
    trait_table: &traits::Traits,
    instance_names: &mut HashSet<String>,
) -> syn::Result<Made> {
    let generic = function.sig.ident.unraw().to_string();
    if let Some(word) = &list.requires {
        return Err(diagnostics::error(
            Code::InstanceList,
            word,
            format!(
                "the generic kernel `{generic}` has no `requires(..)` in this release: its instances are ordinary \
                 kernels with the portable body, and a body that needs a capability is a kernel of its own"
            ),
        ));
    }
    if list.entries.is_empty() {
        return Err(diagnostics::error(
            Code::InstanceList,
            &list.list,
            format!("`instances()` of the generic kernel `{generic}` names no instance"),
        ));
    }
    // The generic list and the positions of `T` (E0114, E0125, E0328), judged before the instances are made.
    let declared =
        generics::check_kernel_signature(&function.sig, &function.block, trait_table, items)?;
    // A type parameter may not take the name of a field or a local: nothing would be wrong in Rust, but the rewrite
    // and the author both read a name two ways.
    let bound = bound_names(function);
    for parameter in function.sig.generics.type_params() {
        let name = parameter.ident.unraw().to_string();
        if names.fields.contains(&name) || bound.contains(&name) {
            return Err(diagnostics::error(
                Code::MethodNameClash,
                &parameter.ident,
                format!(
                    "`{name}` is also the name of a field or a local of this module, and a type parameter of that \
                     name would be read two ways in the instance: choose another name"
                ),
            ));
        }
        // The signature check refused the names of structs, enums, traits and functions; a `const` is left.
        if names.items.contains(&name) {
            return Err(diagnostics::error(
                Code::MethodNameClash,
                &parameter.ident,
                format!(
                    "`{name}` is also the name of a `const` of this module, and a type parameter of that name would \
                     be read two ways beside it: choose another name"
                ),
            ));
        }
    }

    let mut functions = Vec::new();
    let mut made = Vec::new();
    let mut proofs = TokenStream::new();
    let typecheck = format_ident!("__gpu_typecheck_{}", function.sig.ident);
    for entry in &list.entries {
        let name = entry.name.unraw().to_string();
        if name == generic {
            return Err(diagnostics::error(
                Code::InstanceList,
                &entry.name,
                format!(
                    "the instance `{name}` has the name of its generic kernel: name the instances apart from it"
                ),
            ));
        }
        if names.items.contains(&name) {
            return Err(diagnostics::error(
                Code::InstanceList,
                &entry.name,
                format!(
                    "the instance name `{name}` is also the name of an item of this module: choose another name"
                ),
            ));
        }
        if !instance_names.insert(name.clone()) {
            return Err(diagnostics::error(
                Code::InstanceList,
                &entry.name,
                format!(
                    "the instance name `{name}` is used twice: every instance has a name of its own"
                ),
            ));
        }
        let mut chosen: HashMap<String, syn::Type> = HashMap::new();
        for (parameter, ty) in &entry.types {
            let key = parameter.unraw().to_string();
            if !declared.contains(&key) {
                return Err(diagnostics::error(
                    Code::InstanceList,
                    parameter,
                    format!(
                        "`{key}` is not a type parameter of `{generic}` (its parameters are {})",
                        declared
                            .iter()
                            .map(|name| format!("`{name}`"))
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                ));
            }
            if chosen.contains_key(&key) {
                return Err(diagnostics::error(
                    Code::InstanceList,
                    parameter,
                    format!("the type parameter `{key}` is given twice in the instance `{name}`"),
                ));
            }
            module_type_name(ty, names)?;
            chosen.insert(key, ty.clone());
        }
        if let Some(missing) = declared.iter().find(|name| !chosen.contains_key(*name)) {
            return Err(diagnostics::error(
                Code::InstanceList,
                &entry.name,
                format!(
                    "the instance `{name}` gives no type for the type parameter `{missing}` of `{generic}`"
                ),
            ));
        }

        // The instance: the kernel written by hand with the types in place of the parameters.
        let mut instance = function.clone();
        instance.sig.ident = entry.name.clone();
        instance.sig.generics = syn::Generics::default();
        let written = &function.attrs[position];
        let span = written.pound_token.spans[0];
        let options = &list.options;
        instance.attrs[position] = if options.is_empty() {
            syn::parse_quote_spanned!(span=> #[kernel])
        } else {
            syn::parse_quote_spanned!(span=> #[kernel(#(#options),*)])
        };
        Substitute { types: &chosen }.visit_item_fn_mut(&mut instance);
        functions.push(instance);

        let ordered: Vec<&syn::Type> = declared.iter().map(|key| &chosen[key]).collect();
        proofs.extend(quote_spanned! {entry.name.span()=>
            const _: () = {
                let _ = #typecheck::<#(#ordered),*>;
            };
        });
        made.push(Instance {
            name,
            generic: generic.clone(),
            types: declared
                .iter()
                .map(|key| (key.clone(), chosen[key].to_token_stream().to_string()))
                .collect(),
        });
    }

    // The generic function as written, for rustc only: a private function nothing calls, named as the typecheck
    // function of a kernel is.
    let mut original = function.clone();
    original
        .attrs
        .retain(|attribute| !is_kernel_attribute(attribute));
    original.sig.ident = typecheck;
    original.vis = syn::Visibility::Inherited;
    let kept = quote! {
        #original
        #proofs
    };
    Ok(Made {
        functions,
        kept,
        instances: made,
    })
}

/// What names an instance in an error the expansion raises: the kernel's name and the error in, the error out (the
/// hook of `module::KernelErrors`, which knows nothing of generics). It serves the errors raised after the validation
/// and also the column-group pass, which runs before it.
pub(crate) type Attribution = Box<dyn Fn(&str, syn::Error) -> syn::Error>;

/// The hook for a module whose generic kernels made `instances`: an error raised while one of them is expanded (the
/// column-group pass, which runs before the validation, the classifier, the Slang emitter, the descriptor, the twin,
/// the records' parameter layouts) names the instance as the validator's errors do, with the same suffix on every part
/// of the error; an error of any other kernel, or of no kernel, is returned as it is, and so is every error of a
/// module without instances.
pub(crate) fn attribution(instances: Vec<Instance>) -> Attribution {
    Box::new(
        move |kernel, error| match instances.iter().find(|instance| instance.name == kernel) {
            Some(instance) => diagnostics::annotate(&error, &instance.suffix()),
            None => error,
        },
    )
}

/// `module` without the kernels named in `drop`.
fn without_kernels(module: &syn::ItemMod, drop: &HashSet<&str>) -> syn::ItemMod {
    let mut module = module.clone();
    if let Some((_, items)) = module.content.as_mut() {
        items.retain(|item| {
            !matches!(item, syn::Item::Fn(function)
                if drop.contains(function.sig.ident.unraw().to_string().as_str()))
        });
    }
    module
}

/// The error the validator found in `module`, which holds the kernels of `instances`: every part of it that one
/// instance alone also produces, and that the module without any instance does not, is repeated with that instance
/// named. The validator reads a module as a whole, so the instance is found by validating the module with that
/// instance's kernel alone, which runs only on the error path. Every part of the original error stays, in its order
/// and with its whole message; parts that stand in no instance (or in a kernel that is not an instance) stay as they
/// were, and nothing the original error does not have is added. Without instances, or when no part is named, the error
/// comes back as it is.
pub(crate) fn name_the_instance(
    error: syn::Error,
    module: &syn::ItemMod,
    instances: &[Instance],
) -> syn::Error {
    if instances.is_empty() {
        return error;
    }
    let all: HashSet<&str> = instances
        .iter()
        .map(|instance| instance.name.as_str())
        .collect();
    let texts = |module: &syn::ItemMod| -> HashSet<String> {
        crate::validate::validate_module_in(&crate::profile::GRID, module)
            .err()
            .into_iter()
            .flat_map(|error| {
                error
                    .into_iter()
                    .map(|part| part.to_string())
                    .collect::<Vec<_>>()
            })
            .collect()
    };
    let baseline = texts(&without_kernels(module, &all));
    // What each instance alone produces.
    let probes: Vec<(&Instance, HashSet<String>)> = instances
        .iter()
        .map(|instance| {
            let others: HashSet<&str> = all
                .iter()
                .copied()
                .filter(|name| *name != instance.name)
                .collect();
            (instance, texts(&without_kernels(module, &others)))
        })
        .collect();
    let mut named = false;
    let mut parts: Vec<syn::Error> = Vec::new();
    for part in error.clone() {
        let text = part.to_string();
        let owners: Vec<String> = if baseline.contains(&text) {
            Vec::new()
        } else {
            probes
                .iter()
                .filter(|(_, found)| found.contains(&text))
                .map(|(instance, _)| instance.suffix())
                .collect()
        };
        if owners.is_empty() {
            parts.push(part);
        } else {
            named = true;
            parts.push(diagnostics::annotate(&part, &owners.join(" ")));
        }
    }
    if !named {
        return error;
    }
    let mut parts = parts.into_iter();
    let mut combined = parts.next().expect("the error has a part");
    for part in parts {
        combined.combine(part);
    }
    combined
}
