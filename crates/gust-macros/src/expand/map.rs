//! The map generator (M7, D60, slice m7.a1): `#[gpu_fn]` on a free scalar function, or (m14.mapw1, D221) on a function
//! inside a `#[gpu_module]` module, whose own structs it may take and return.
//!
//! ```text
//! #[gpu_fn]
//! pub fn saxpy(a: f32, x: f32, y: f32) -> f32 { a * x + y }
//! ```
//!
//! stays a plain Rust function and gains a module of the same name (a function and a module live in different
//! namespaces) with the kernel and the host functions of the call:
//!
//! ```text
//! pub mod saxpy {
//!     fn saxpy(a: f32, x: f32, y: f32) -> f32 { a * x + y }   // the lowered copy (the user's tokens)
//!     #[kernel(workgroup_size(256, 1, 1))]
//!     pub fn map_kernel(__gust_gid, a: StructuredBuffer<f32>, .., mut __gust_out: RWStructuredBuffer<f32>) { .. }
//!     pub const DESCRIPTOR: KernelDescriptor = ..;
//!     pub fn map(..) / map_on(..) / map_gpu(..) / map_gpu_on(..) / map_async(..) / map_on_async(..)
//! }
//! ```
//!
//! The generator does not emit a second pipeline. It builds the module above as syntax (the user's function validated
//! as a helper of a module, the kernel written in the dialect around it) and hands it to the expansion that every
//! `#[gpu_module]` module goes through, so the Slang, the descriptor, the typed calls, the CPU `Run` impl and the
//! artifact handling are the ones of any kernel, and `extra` carries the host functions. The kernel is the grid-stride
//! form of spike m7.s1: every buffer is bound `Independent`, the element count is the output's length, a dispatch has
//! `min(n, CEILING)` invocations, and each invocation covers `ceil(n / CEILING)` rounds. An input buffer of length 1 is
//! a [`Broadcast`](https://docs.rs/) argument and is read at index 0, so one kernel serves every mix of vectors and
//! broadcasts.
//!
//! A function may return a flat tuple of 2 to 8 elements (m14.mapmo1, D221): the kernel has one output buffer per
//! element (`__gust_out0`, `__gust_out1`, ..), calls the function once, destructures the tuple and stores element `i`
//! into buffer `i`, and the host calls return a tuple of `Vec`s (or of `GpuVec`s). A plain result keeps the one buffer
//! `__gust_out` and its tokens as before.
//!
//! Profiles. Under `GUST_PROFILE=cpu` the host functions name only `::gust::cpu` (no GPU API), `map_gpu` and
//! `map_async` are not emitted, and `map_on` and `map_on_async` are concrete over `CpuDevice` and run the CPU-only
//! chunk body of the plan's section 6 (`__gust_map_cpu_chunk`) in parallel pieces of the output through
//! `gust::cpu::parallel` (m7.c). Under every other profile `map`, `map_on`, `map_gpu`, `map_gpu_on`, `map_async` and
//! `map_on_async` are emitted; the blocking ones are not emitted on `wasm32` (nothing may block there, D69).

use std::collections::HashSet;

use proc_macro2::{Literal, TokenStream};
use quote::{format_ident, quote};
use syn::ext::IdentExt as _;

use super::{Environment, Identity, Profile, expand_validated_routed, routing};
use crate::{
    diagnostics::{self, Code},
    math_types,
    profile::GRID,
};

/// The name of the generated kernel, and so of its handle struct in the function's module.
const KERNEL: &str = "map_kernel";

/// Names the generator defines in the function's module; the function (whose lowered copy is a module item too) may
/// not be called any of them.
const GENERATED_NAMES: [&str; 10] = [
    "DESCRIPTOR",
    "MODULE_DESCRIPTOR",
    KERNEL,
    "map",
    "map_on",
    "map_gpu",
    "map_gpu_on",
    "map_async",
    "map_on_async",
    "OWN_INDEX",
];

/// The 1D ceiling of the grid-stride kernel: 65 535 workgroups of 256 (`gust::map::CEILING`, which a test in `gust`
/// pins to this number).
const CEILING: u32 = 65_535 * 256;

/// The types one element type is spelled with: the result of the lookup `element_types`, which the map generator (a
/// parameter or result of a map function) and `par_for!` (a buffer binding) share.
#[derive(Clone)]
pub(crate) struct ElementTypes {
    /// The element type as the kernel spells it (a plain name of the dialect): `bool` is `u32` there.
    pub(crate) kernel: TokenStream,
    /// The same type as host code spells it (an absolute path).
    pub(crate) buffer: TokenStream,
    /// The type of the value in host code: `bool` stays `bool`.
    pub(crate) host: TokenStream,
    /// Whether the type looked up is `bool`. A map function takes it; `par_for!` has no `bool` buffer element and
    /// refuses it at its own site (a `bool` there is a scalar binding).
    pub(crate) boolean: bool,
}

struct Parameter {
    /// The parameter's name as the user wrote it (without `mut`).
    name: syn::Ident,
    element: ElementTypes,
}

/// A map function understood: its name, the name of its kernel, parameters and result.
struct Signature {
    name: syn::Ident,
    /// The generated kernel: `map_kernel` in the module of a free function, `<name>_map_kernel` in the module a
    /// `#[gpu_fn]` function is written in.
    kernel: syn::Ident,
    parameters: Vec<Parameter>,
    /// The elements of the result, one per output buffer in tuple order (m14.mapmo1, D221): exactly one for a plain
    /// result, two to eight for a tuple.
    results: Vec<ElementTypes>,
    /// Whether the result is written as a tuple. A plain result is the one-element list with this off, and takes the
    /// names and tokens it always had (`__gust_out`, no tuple access).
    tuple: bool,
}

impl Signature {
    /// The name of the `index`th local or buffer built from `base`: `base` itself for a plain result, `base` and the
    /// index for a tuple (`__gust_out`, `__gust_out0`, `__gust_out1`, ..).
    fn numbered(&self, base: &str, index: usize) -> syn::Ident {
        if self.tuple {
            format_ident!("{}{}", base, index)
        } else {
            format_ident!("{}", base)
        }
    }

    /// The output buffers' names in order.
    fn outputs(&self) -> Vec<syn::Ident> {
        (0..self.results.len())
            .map(|index| self.numbered("__gust_out", index))
            .collect()
    }

    /// The type a call returns on success when each element is `wrap<element>`: the one type for a plain result, a
    /// tuple of them for a tuple.
    fn result_type(&self, wrap: impl Fn(&ElementTypes) -> TokenStream) -> TokenStream {
        let types: Vec<TokenStream> = self.results.iter().map(wrap).collect();
        if self.tuple {
            quote!((#(#types),*))
        } else {
            quote!(#(#types)*)
        }
    }
}

/// What the generator makes of one function: the module to expand (the kernel around the user's function) and the
/// host functions that go inside it. Tests emit the module's Slang from it.
#[cfg(test)]
pub(crate) struct MapKernel {
    pub(crate) module: syn::ItemMod,
    #[allow(dead_code)]
    pub(crate) host: TokenStream,
}

/// The module the generator builds around `function`, and the host functions, for a function that passed
/// [`check_signature`] and validation.
#[cfg(test)]
pub(crate) fn map_kernel(function: &syn::ItemFn, profile: Profile) -> syn::Result<MapKernel> {
    let signature = check_signature(function, &HashSet::new(), format_ident!("{}", KERNEL))?;
    validate(function)?;
    let (module, host) = build(function, &signature, profile, false);
    Ok(MapKernel { module, host })
}

/// The module a `#[gpu_module]` module with `#[gpu_fn]` functions is expanded from: validated, with the generated
/// kernels added after its own items.
#[cfg(test)]
pub(crate) fn map_module_kernels(
    module: syn::ItemMod,
    profile: Profile,
) -> syn::Result<syn::ItemMod> {
    let environment = Environment {
        manifest_dir: None,
        export_dir: None,
        package: None,
        reported_file: None,
    };
    prepare_module(module, &environment, profile, &routing::Request::none())
        .map(|prepared| prepared.module)
}

/// Expands `#[gpu_fn]` for `profile`, on one of two items. A free function: the function as written, then its module;
/// it may carry a route (`#[gpu_fn(route = "tag")] fn`, M8, D65 to D67). A `#[gpu_module]` module that holds
/// `#[gpu_fn]` functions (m14.mapw1, D221): the module with their kernels, and a module of host calls for each.
pub(crate) fn expand_map_routed(
    item: syn::Item,
    profile: Profile,
    request: &routing::Request<'_>,
) -> syn::Result<TokenStream> {
    let environment = Environment::from_process();
    match item {
        syn::Item::Fn(function) => expand_map_in_routed(function, &environment, profile, request),
        syn::Item::Mod(module) => expand_module_in_routed(module, &environment, profile, request),
        other => Err(diagnostics::error(
            Code::ItemNotModule,
            &other,
            "`#[gpu_fn]` goes on a free scalar function, or inside a `#[gpu_module]` module",
        )),
    }
}

/// [`expand_map_routed`] for a free function whose attribute says `debug = "off"` or not (`debug_off`, m15.dbg1a).
pub(crate) fn expand_map_fn_routed(
    function: syn::ItemFn,
    profile: Profile,
    request: &routing::Request<'_>,
    debug_off: bool,
) -> syn::Result<TokenStream> {
    let environment = Environment::from_process();
    expand_map_in_routed_with(function, &environment, profile, request, debug_off)
}

/// The profile the host functions of a map are built for: the build's, or the one the route resolves to (the `cpu`
/// family under a CPU route). A malformed manifest is GUST-E0753 at `at`.
fn built_for(
    environment: &Environment,
    profile: Profile,
    request: &routing::Request<'_>,
    at: proc_macro2::Span,
) -> syn::Result<Profile> {
    if request.tag.is_none() {
        return Ok(profile);
    }
    let declarations = crate::manifest::read_dir(environment.manifest_dir.as_deref())
        .map_err(|error| diagnostics::error_at(Code::GustMetadata, at, error.to_string()))?
        .unwrap_or_default();
    Ok(
        routing::resolve(request, environment, &declarations, profile)?
            .map_or(profile, |route| route.effective(profile)),
    )
}

/// [`expand_map_routed`] with the environment given and no route, as the module expansion has it.
#[cfg(test)]
pub(super) fn expand_map_in(
    function: syn::ItemFn,
    environment: &Environment,
    profile: Profile,
) -> syn::Result<TokenStream> {
    expand_map_in_routed(function, environment, profile, &routing::Request::none())
}

/// [`expand_map_in`] with the route the attribute named. The host functions depend on the profile (the `cpu` family
/// under the CPU target), so the route is resolved here first and `build` gets the profile the module is built for;
/// the expansion resolves it again for the kernel's own items (the same answer, the manifest read twice). A malformed
/// manifest is GUST-E0753 at the function's name, as the module expansion reports it at the module's.
pub(crate) fn expand_map_in_routed(
    function: syn::ItemFn,
    environment: &Environment,
    profile: Profile,
    request: &routing::Request<'_>,
) -> syn::Result<TokenStream> {
    expand_map_in_routed_with(function, environment, profile, request, false)
}

/// [`expand_map_in_routed`] for a function whose attribute says `debug = "off"` (`debug_off`, m15.dbg1a): its generated
/// kernel has no automatic checks under `GUST_DEBUG=1`.
pub(crate) fn expand_map_in_routed_with(
    function: syn::ItemFn,
    environment: &Environment,
    profile: Profile,
    request: &routing::Request<'_>,
    debug_off: bool,
) -> syn::Result<TokenStream> {
    let signature = check_signature(&function, &HashSet::new(), format_ident!("{}", KERNEL))?;
    validate(&function)?;
    let (module, host) = build(&function, &signature, profile, debug_off);
    // The portable floor (m11.floor): the generated kernel binds one storage buffer per parameter and one for the
    // result. Checked before the route is resolved and whatever it says, as for a written kernel (m8.r1); the kernel
    // item does not depend on the profile, only the module's documentation does.
    crate::validate::limits::check_generated(
        &module,
        environment.manifest_dir.as_deref(),
        &function.sig,
        &format!("{}::{KERNEL}", function.sig.ident.unraw()),
    )?;
    let built_for = built_for(environment, profile, request, function.sig.ident.span())?;
    let (module, host) = if built_for == profile {
        (module, host)
    } else {
        build(&function, &signature, built_for, debug_off)
    };
    let expanded = expand_validated_routed(
        module,
        environment,
        profile,
        &GRID,
        &host,
        Identity::Module,
        request,
    )?;
    Ok(quote! {
        #function

        #expanded
    })
}

// ---------------------------------------------------------------------------------------------------------------
// `#[gpu_fn]` inside a `#[gpu_module]` module (m14.mapw1, D221).
// ---------------------------------------------------------------------------------------------------------------

fn is_map_attribute(attribute: &syn::Attribute) -> bool {
    crate::validate::gpu_attribute_name(attribute) == Some("gpu_fn")
}

/// The one argument a `#[gpu_fn]` inside a `#[gpu_module]` module takes, `debug = "off"` (m15.dbg1a, D240; provisional,
/// D344): whether it is there. Any other argument is GUST-E0701, as before, and a malformed `debug` is GUST-E0764.
fn debug_off_argument(attribute: &syn::Attribute) -> syn::Result<bool> {
    let refused = || {
        diagnostics::error(
            Code::GpuArguments,
            attribute,
            "`#[gpu_fn]` inside a `#[gpu_module]` module takes no arguments but `debug = \"off\"`: the module's own \
             `route` and `crate` apply to it",
        )
    };
    let syn::Meta::List(list) = &attribute.meta else {
        return if matches!(attribute.meta, syn::Meta::Path(_)) {
            Ok(false)
        } else {
            Err(refused())
        };
    };
    // A malformed `debug` is GUST-E0764; anything else the attribute says is the old in-module refusal, in its old words.
    let parsed = routing::parse_attribute(list.tokens.clone()).map_err(|error| {
        if error.to_string().contains(Code::DebugOffForm.text()) {
            error
        } else {
            refused()
        }
    })?;
    if parsed.tag.is_some()
        || parsed.krate.is_some()
        || parsed.lib.is_some()
        || parsed.include.is_some()
    {
        return Err(refused());
    }
    Ok(parsed.debug_off.is_some())
}

/// Takes the `#[gpu_fn]` attribute off every function of `module` and returns those functions (as written, without
/// it). They stay in the module as helpers, which is what the module's validation and lowering see.
fn lift(module: &mut syn::ItemMod) -> syn::Result<Vec<(syn::ItemFn, bool)>> {
    let mut lifted = Vec::new();
    let Some((_, items)) = module.content.as_mut() else {
        return Ok(lifted);
    };
    for item in items {
        let syn::Item::Fn(function) = item else {
            continue;
        };
        let Some(position) = function.attrs.iter().position(is_map_attribute) else {
            continue;
        };
        let attribute = function.attrs.remove(position);
        if let Some(again) = function
            .attrs
            .iter()
            .find(|attribute| is_map_attribute(attribute))
        {
            return Err(diagnostics::error(
                Code::MapSignature,
                again,
                "`#[gpu_fn]` is written once on a function",
            ));
        }
        let debug_off = debug_off_argument(&attribute)?;
        if function
            .attrs
            .iter()
            .any(|attribute| attribute.path().is_ident("cfg"))
        {
            return Err(diagnostics::error(
                Code::MapSignature,
                &function.sig,
                "a `#[gpu_fn]` inside a module cannot carry `#[cfg]`: its kernel is part of the module, so gate the \
                 module instead",
            ));
        }
        lifted.push((function.clone(), debug_off));
    }
    Ok(lifted)
}

/// Expands a `#[gpu_module]` module that holds `#[gpu_fn]` functions. The module is expanded as any module is (the
/// variants, the `#[pad]` structs, the limits and the validation of `expand_in_routed`, with each function a helper),
/// and each function adds a generated kernel `<name>_map_kernel` to it, which sees the module's structs, so the
/// Slang, the descriptor, `GpuPod`, the layout assertions and the CPU twin are the module's own. The host calls of a
/// function (`map`, `map_on`, ..) go in a module of its name inside this one: `module::function::map(..)`.
pub(crate) fn expand_module_in_routed(
    module: syn::ItemMod,
    environment: &Environment,
    profile: Profile,
    request: &routing::Request<'_>,
) -> syn::Result<TokenStream> {
    let prepared = prepare_module(module, environment, profile, request)?;
    super::expand_validated_with(
        prepared.module,
        environment,
        profile,
        &GRID,
        &prepared.extra,
        Identity::Module,
        &prepared.plan,
        request,
        &prepared.attribution,
        None,
        &[],
    )
}

/// A module with maps, validated and with the kernels added, and what goes beside them.
struct Prepared {
    module: syn::ItemMod,
    plan: super::variant::VariantPlan,
    /// The `#[pad]` constructors and the host modules, emitted inside the module.
    extra: TokenStream,
    /// Names an instance in an error raised while a kernel of the module is expanded (m14.g1d).
    attribution: super::instances::Attribution,
}

/// The steps of [`expand_module_in_routed`] before the expansion itself; tests read the Slang of the kernels from it.
fn prepare_module(
    mut module: syn::ItemMod,
    environment: &Environment,
    profile: Profile,
    request: &routing::Request<'_>,
) -> syn::Result<Prepared> {
    let functions = lift(&mut module)?;
    let structs = module_structs(&module);
    let names = module_item_names(&module);
    let mut signatures = Vec::new();
    for (function, _) in &functions {
        let kernel = format_ident!("{}_map_kernel", function.sig.ident.unraw());
        if let Some((_, items)) = &module.content
            && items
                .iter()
                .any(|item| matches!(item, syn::Item::Fn(other) if other.sig.ident == kernel))
        {
            return Err(diagnostics::error(
                Code::MapNameCollision,
                &function.sig.ident,
                format!(
                    "the module already defines `{kernel}`, which `#[gpu_fn]` names the kernel of this function; \
                     rename one of them"
                ),
            ));
        }
        let signature = check_signature(function, &structs, kernel)?;
        // The kernel of every function carries all the module's items as Slang globals beside its own buffers, so a
        // parameter (a global buffer there) named like another item is a redeclaration that slangc refuses (E30200).
        for parameter in &signature.parameters {
            if names.contains(&parameter.name.unraw().to_string()) {
                return Err(diagnostics::error(
                    Code::MapNameCollision,
                    &parameter.name,
                    format!(
                        "the parameter `{}` has the name of an item of the module, which the generated kernel \
                         declares beside its buffers; rename the parameter",
                        parameter.name.unraw()
                    ),
                ));
            }
        }
        signatures.push(signature);
    }
    let (mut module, plan, mut extra, attribution) =
        super::prepare_user_module(module, environment)?;
    for ((function, debug_off), signature) in functions.iter().zip(&signatures) {
        let kernel = kernel_function(signature, *debug_off);
        let probe: syn::ItemMod = syn::parse_quote!(mod __gust_probe { #kernel });
        crate::validate::limits::check_generated(
            &probe,
            environment.manifest_dir.as_deref(),
            &function.sig,
            &format!("{}::{}", function.sig.ident.unraw(), signature.kernel),
        )?;
        let built_for = built_for(environment, profile, request, function.sig.ident.span())?;
        if let Some((_, items)) = module.content.as_mut() {
            items.push(syn::Item::Fn(kernel));
        }
        extra.extend(host_module(function, signature, built_for));
    }
    Ok(Prepared {
        module,
        plan,
        extra,
        attribution,
    })
}

/// The names of the structs a module declares: the user types a `#[gpu_fn]` inside it may take and return.
fn module_structs(module: &syn::ItemMod) -> HashSet<String> {
    module
        .content
        .iter()
        .flat_map(|(_, items)| items)
        .filter_map(|item| match item {
            syn::Item::Struct(item) => Some(item.ident.unraw().to_string()),
            _ => None,
        })
        .collect()
}

/// The names of the functions, constants, statics, structs and enums of a module: what a map parameter may not be named.
fn module_item_names(module: &syn::ItemMod) -> HashSet<String> {
    module
        .content
        .iter()
        .flat_map(|(_, items)| items)
        .filter_map(|item| match item {
            syn::Item::Fn(item) => Some(item.sig.ident.unraw().to_string()),
            syn::Item::Const(item) => Some(item.ident.unraw().to_string()),
            syn::Item::Static(item) => Some(item.ident.unraw().to_string()),
            syn::Item::Struct(item) => Some(item.ident.unraw().to_string()),
            syn::Item::Enum(item) => Some(item.ident.unraw().to_string()),
            _ => None,
        })
        .collect()
}

/// The module `module::function` of the host calls of one function, which sees what the module does (the helper, the
/// structs and the kernel's handle).
fn host_module(function: &syn::ItemFn, signature: &Signature, profile: Profile) -> TokenStream {
    let name = &signature.name;
    let visibility = &function.vis;
    let attributes = module_attributes(function, signature, profile);
    let host = host_items(signature, profile);
    quote! {
        #(#attributes)*
        #visibility mod #name {
            #[allow(unused_imports)]
            use super::*;

            #host
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The signature.
// ---------------------------------------------------------------------------------------------------------------

/// The signature rules (GUST-E0714, GUST-E0715, and GUST-E0204 for a 3-wide type): at least one parameter, each a
/// plain identifier with a scalar, vector or matrix type that can be a buffer element, a result of such a type or a
/// flat tuple of 2 to 8 of them (m14.mapmo1; one output buffer per element), no `#[kernel]`, and a name the generated
/// module does not use itself. Everything else about the function (its body, `async`, generics, `self`) is the
/// validator's, which sees the function as a helper of a module.
fn check_signature(
    function: &syn::ItemFn,
    structs: &HashSet<String>,
    kernel: syn::Ident,
) -> syn::Result<Signature> {
    let name = function.sig.ident.clone();
    if function
        .attrs
        .iter()
        .any(|attribute| attribute.path().is_ident("kernel"))
    {
        return Err(diagnostics::error(
            Code::MapSignature,
            &function.sig,
            "a map function is not a `#[kernel]`: `#[gpu_fn]` on a function generates the kernel; write a kernel \
             inside `#[gpu_module] mod name { .. }` to control it",
        ));
    }
    let unraw = name.unraw().to_string();
    if GENERATED_NAMES.contains(&unraw.as_str()) {
        return Err(diagnostics::error(
            Code::MapNameCollision,
            &name,
            format!(
                "the module `{unraw}` that `#[gpu_fn]` generates for this function would define `{unraw}` twice: \
                 the generated names are {}; rename the function",
                GENERATED_NAMES
                    .iter()
                    .map(|name| format!("`{name}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        ));
    }
    let mut parameters = Vec::new();
    for input in &function.sig.inputs {
        let syn::FnArg::Typed(input) = input else {
            return Err(diagnostics::error(
                Code::SelfParameter,
                input,
                "GPU functions cannot use self",
            ));
        };
        let syn::Pat::Ident(pattern) = input.pat.as_ref() else {
            return Err(diagnostics::error(
                Code::ParameterNeedsIdentifier,
                &input.pat,
                "GPU parameters need identifier names",
            ));
        };
        let parameter = pattern.ident.unraw().to_string();
        if parameter == unraw {
            return Err(diagnostics::error(
                Code::MapNameCollision,
                &pattern.ident,
                format!(
                    "the parameter `{parameter}` has the function's name, so the generated kernel could not call the \
                     function; rename the parameter"
                ),
            ));
        }
        match input.ty.as_ref() {
            syn::Type::Tuple(tuple) if !tuple.elems.is_empty() => {
                return Err(diagnostics::error(
                    Code::MapSignature,
                    &input.ty,
                    format!(
                        "parameter `{parameter}` is a tuple, which a map function cannot take: the inputs of a map \
                         are separate parameters, one buffer each; write one parameter per value"
                    ),
                ));
            }
            syn::Type::Reference(reference) if reference.mutability.is_some() => {
                return Err(diagnostics::error(
                    Code::MapSignature,
                    &input.ty,
                    format!(
                        "parameter `{parameter}` is a `&mut` out parameter, which a map function cannot take: a \
                         helper takes values only; return a tuple of the values instead, one output buffer each"
                    ),
                ));
            }
            _ => {}
        }
        let element = element(&input.ty, &format!("parameter `{parameter}`"), structs)?;
        parameters.push(Parameter {
            name: pattern.ident.clone(),
            element,
        });
    }
    if parameters.is_empty() {
        return Err(diagnostics::error(
            Code::MapSignature,
            &function.sig,
            "a map function needs at least one parameter: the element count of a call comes from its arguments",
        ));
    }
    let (results, tuple) = match &function.sig.output {
        syn::ReturnType::Type(_, ty) => match ty.as_ref() {
            // A tuple result (m14.mapmo1, D221): a flat tuple of two to eight elements, one output buffer each.
            syn::Type::Tuple(tuple) if !tuple.elems.is_empty() => {
                (tuple_results(ty, tuple, structs)?, true)
            }
            _ => (vec![element(ty, "the return type", structs)?], false),
        },
        syn::ReturnType::Default => {
            return Err(diagnostics::error(
                Code::MapSignature,
                &function.sig,
                "a map function returns one value per element; this one returns `()`",
            ));
        }
    };
    Ok(Signature {
        name,
        kernel,
        parameters,
        results,
        tuple,
    })
}

/// The most elements a tuple result of a map function has: one output buffer each.
const MAX_TUPLE: usize = 8;

/// The elements of a tuple result: a flat tuple of 2 to [`MAX_TUPLE`] map elements, each worded in its own refusal
/// ("element 1 of the result"). Nested tuples, a 1-tuple and a longer tuple are GUST-E0714.
fn tuple_results(
    ty: &syn::Type,
    tuple: &syn::TypeTuple,
    structs: &HashSet<String>,
) -> syn::Result<Vec<ElementTypes>> {
    let count = tuple.elems.len();
    if !(2..=MAX_TUPLE).contains(&count) {
        return Err(diagnostics::error(
            Code::MapSignature,
            ty,
            format!(
                "the return type is a tuple of {count} element{}: a map function returns one value, or a flat \
                 tuple of 2 to {MAX_TUPLE} values (one output buffer each)",
                if count == 1 { "" } else { "s" }
            ),
        ));
    }
    let mut results = Vec::new();
    for (index, elem) in tuple.elems.iter().enumerate() {
        if matches!(elem, syn::Type::Tuple(inner) if !inner.elems.is_empty()) {
            return Err(diagnostics::error(
                Code::MapSignature,
                elem,
                format!(
                    "element {} of the result is a tuple: the result is a flat tuple of 2 to {MAX_TUPLE} values, \
                     not a nested one",
                    index + 1
                ),
            ));
        }
        results.push(element(
            elem,
            &format!("element {} of the result", index + 1),
            structs,
        )?);
    }
    Ok(results)
}

/// The element a map parameter or result of type `ty` is: `f32`, `i32`, `u32`, `bool` (or their dialect spellings
/// `float`, `int`, `uint`) and the vector and matrix types that can be buffer elements (GUST-E0714 otherwise,
/// GUST-E0204 for a 3-wide type or `Mat3`).
fn element(ty: &syn::Type, what: &str, structs: &HashSet<String>) -> syn::Result<ElementTypes> {
    // A struct the `#[gpu_module]` module declares (m14.mapw1): the kernel, the host calls and the CPU chunk spell it
    // as the module does, and the module's own expansion gives it its Slang declaration, `GpuPod` and layout checks.
    if let syn::Type::Path(path) = ty
        && path.qself.is_none()
        && let Some(ident) = path.path.get_ident()
        && structs.contains(&ident.unraw().to_string())
    {
        let name = quote!(#ident);
        return Ok(ElementTypes {
            kernel: name.clone(),
            buffer: name.clone(),
            host: name,
            boolean: false,
        });
    }
    element_types(ty).map_err(|reject| match reject {
        ElementReject::Unsupported => diagnostics::error(
            Code::MapSignature,
            ty,
            format!(
                "{what} has a type a map function cannot take: use `f32`, `i32`, `u32`, `bool`, `Vec2`, `Vec4`, \
                 `IVec2`, `IVec4`, `UVec2`, `UVec4`, `Mat2` or `Mat4`, or a struct declared in the same \
                 `#[gpu_module]` module as the function (write the function inside that module), by value"
            ),
        ),
        ElementReject::ThreeWide(name) => diagnostics::error(
            Code::ThreeWideInBuffer,
            ty,
            format!(
                "{what} is `{name}`, which a map call cannot take: a map's arguments and results are buffer \
                 elements, and 3-wide types have stride 16 in a buffer and no Rust layout that matches in \
                 every position; use the 4-wide type or scalars"
            ),
        ),
    })
}

/// Why a type is not an element. The lookup names the reason only; each caller words it in its own diagnostic.
pub(crate) enum ElementReject {
    /// Not a plain type name, or a name that is none of the element types.
    Unsupported,
    /// A 3-wide vector or `Mat3` (the type's name), which has no matching layout in a buffer.
    ThreeWide(&'static str),
}

/// The element types a plain type name stands for, shared by the map generator and `par_for!`: `f32`, `i32`, `u32`,
/// `bool` (`ElementTypes::boolean`; a caller that has no `bool` element refuses it) and the buffer-element vector and
/// matrix types, with the dialect spellings `float`, `int`, `uint`.
pub(crate) fn element_types(ty: &syn::Type) -> Result<ElementTypes, ElementReject> {
    let syn::Type::Path(path) = ty else {
        return Err(ElementReject::Unsupported);
    };
    let Some(ident) = path.path.get_ident().filter(|_| path.qself.is_none()) else {
        return Err(ElementReject::Unsupported);
    };
    let name = ident.unraw().to_string();
    let scalar = |kernel: TokenStream, buffer: TokenStream| ElementTypes {
        kernel,
        host: buffer.clone(),
        buffer,
        boolean: false,
    };
    Ok(match name.as_str() {
        "f32" | "float" => scalar(quote!(f32), quote!(::core::primitive::f32)),
        "i32" | "int" => scalar(quote!(i32), quote!(::core::primitive::i32)),
        "u32" | "uint" => scalar(quote!(u32), quote!(::core::primitive::u32)),
        "bool" => ElementTypes {
            kernel: quote!(u32),
            buffer: quote!(::core::primitive::u32),
            host: quote!(::core::primitive::bool),
            boolean: true,
        },
        other => {
            let Some(math) = math_types::math_type(other) else {
                return Err(ElementReject::Unsupported);
            };
            if !math.buffer {
                return Err(ElementReject::ThreeWide(math.name));
            }
            let path = format_ident!("{}", math.name);
            scalar(quote!(#path), quote!(::gust::math::#path))
        }
    })
}

/// The validator's verdict on the function, as a helper of a module of its own (the context its body is lowered in).
fn validate(function: &syn::ItemFn) -> syn::Result<()> {
    // The attributes belong to the function as plain Rust (`#[inline]`, `#[must_use]`, `#[cfg]`); the lowered copy
    // has none.
    let mut function = function.clone();
    function.attrs.clear();
    let module: syn::ItemMod = syn::parse_quote! {
        mod __gust_validated {
            #function
        }
    };
    // This front end never passes through `columns::lower`: refuse a `Columns<..>` in the body here (E0129).
    super::columns::refuse_angle(&module)?;
    crate::validate::validate_module_in(&GRID, &module)
}

// ---------------------------------------------------------------------------------------------------------------
// The module.
// ---------------------------------------------------------------------------------------------------------------

/// The attributes of the function that carry over to the generated module: `cfg` (a gated function has a gated
/// module) and the function's documentation is not copied (the module has its own).
fn module_attributes(
    function: &syn::ItemFn,
    signature: &Signature,
    profile: Profile,
) -> Vec<syn::Attribute> {
    let mut attributes: Vec<syn::Attribute> = function
        .attrs
        .iter()
        .filter(|attribute| attribute.path().is_ident("cfg"))
        .cloned()
        .collect();
    let name = &signature.name;
    let calls = if profile == Profile::Cpu {
        "`map` and `map_on` take one argument per parameter (a slice or a `gust::map::Broadcast`) and return the \
         results as a `Vec`; `map_on_async` does not block"
    } else {
        "`map` and `map_on` take one argument per parameter (a slice, a `gust::map::Broadcast`, or a resident \
         buffer) and return the results as a `Vec`; `map_gpu` and `map_gpu_on` keep them on the GPU; `map_async` \
         and `map_on_async` do not block"
    };
    // A tuple result: the results are a tuple of `Vec`s, one output buffer each (m14.mapmo1).
    let calls = if signature.tuple {
        assert!(
            calls.contains("results as a `Vec`"),
            "the base text of the module doc changed: {calls}"
        );
        calls.replace("results as a `Vec`", "results as a tuple of `Vec`s")
    } else {
        calls.to_owned()
    };
    let text = format!(
        "The element-wise calls of [`{name}`] and its generated kernel (`#[gpu_fn]` on a function, D60): {calls}. All \
         arguments of one call that have a length must be equally long."
    );
    attributes.push(syn::parse_quote!(#[doc = #text]));
    attributes
}

/// The synthesised module around the user's function and the host functions that go inside it.
fn build(
    function: &syn::ItemFn,
    signature: &Signature,
    profile: Profile,
    debug_off: bool,
) -> (syn::ItemMod, TokenStream) {
    let name = &signature.name;

    // The user's function as a private helper of the module: their tokens, so errors in the body point at their code.
    let mut helper = function.clone();
    // Only `allow` stays, so that a lint the user silenced on the function stays silent on its copy (`expect` is not
    // carried over: a known limit).
    helper
        .attrs
        .retain(|attribute| attribute.path().is_ident("allow"));
    helper.vis = syn::Visibility::Inherited;

    let kernel = kernel_function(signature, debug_off);
    let module_name = name.clone();
    let visibility = &function.vis;
    let attributes = module_attributes(function, signature, profile);
    let module: syn::ItemMod = syn::parse_quote! {
        #(#attributes)*
        #visibility mod #module_name {
            #helper

            #kernel
        }
    };
    let host = host_items(signature, profile);
    (module, host)
}

/// The generated kernel of `signature`: the grid-stride loop over the output that calls the user's function with the
/// element of each argument at the invocation's index (an argument of length 1 is a broadcast and is read at 0).
fn kernel_function(signature: &Signature, debug_off: bool) -> syn::ItemFn {
    let name = &signature.name;
    let kernel = &signature.kernel;
    let kernel_parameters = signature.parameters.iter().map(|parameter| {
        let (name, element) = (&parameter.name, &parameter.element.kernel);
        quote!(#name: StructuredBuffer<#element>)
    });
    let indices = (0..signature.parameters.len()).map(|index| {
        let (parameter, local) = (
            &signature.parameters[index],
            format_ident!("__gust_i{}", index),
        );
        let name = &parameter.name;
        quote! {
            let mut #local = __gust_j;
            if #name.len() == 1u32 {
                #local = 0u32;
            }
        }
    });
    let values = signature
        .parameters
        .iter()
        .enumerate()
        .map(|(index, parameter)| {
            let (name, index_local, value) = (
                &parameter.name,
                format_ident!("__gust_i{}", index),
                format_ident!("__gust_v{}", index),
            );
            if parameter.element.boolean {
                quote!(let #value = #name[#index_local] != 0u32;)
            } else {
                quote!(let #value = #name[#index_local];)
            }
        });
    let arguments = (0..signature.parameters.len()).map(|index| format_ident!("__gust_v{}", index));
    let outputs = signature.outputs();
    let output_parameters = outputs
        .iter()
        .zip(&signature.results)
        .map(|(output, result)| {
            let element = &result.kernel;
            quote!(mut #output: RWStructuredBuffer<#element>)
        });
    let first_output = &outputs[0];
    // A plain result is `let __gust_r = f(..); __gust_out[__gust_j] = __gust_r;`; a tuple destructures the call's value
    // and stores one element into each output (`as u32` for a `bool`).
    let result_locals: Vec<syn::Ident> = (0..signature.results.len())
        .map(|index| signature.numbered("__gust_r", index))
        .collect();
    let bind = if signature.tuple {
        quote!(let (#(#result_locals),*) = #name(#(#arguments),*);)
    } else {
        quote!(let __gust_r = #name(#(#arguments),*);)
    };
    let stores = outputs
        .iter()
        .zip(&result_locals)
        .zip(&signature.results)
        .map(|((output, local), result)| {
            if result.boolean {
                quote!(#output[__gust_j] = #local as u32;)
            } else {
                quote!(#output[__gust_j] = #local;)
            }
        });
    let ceiling = Literal::u32_suffixed(CEILING);
    // `GUST_DEBUG=1` (m15.dbg1a, D240): with the switch unset the kernel says `debug = "off"`, today's tokens exactly (it
    // has no effect there). With it on the kernel is a debug kernel, with an inert marker that names `#[gpu_fn]` in the
    // errors, unless the function says `debug = "off"`.
    let instrumented = crate::slang::debug::switch_on() && !debug_off;
    let debug_option = if instrumented {
        TokenStream::new()
    } else {
        quote!(, debug = "off")
    };
    let debug_marker: Vec<syn::Attribute> = if instrumented {
        let marker = crate::slang::debug::generated_marker("#[gpu_fn]");
        vec![syn::parse_quote!(#[doc = #marker])]
    } else {
        Vec::new()
    };
    syn::parse_quote! {
        #(#debug_marker)*
        #[kernel(workgroup_size(256, 1, 1) #debug_option)]
        pub fn #kernel(
            __gust_gid: SV_DispatchThreadID,
            #(#kernel_parameters,)*
            #(#output_parameters,)*
        ) {
            let __gust_n = #first_output.len();
            let __gust_rounds = __gust_n / #ceiling + (__gust_n % #ceiling != 0u32) as u32;
            for __gust_round in 0u32..__gust_rounds {
                let __gust_j = __gust_gid.x + __gust_round * #ceiling;
                if __gust_j < __gust_n {
                    #(#indices)*
                    #(#values)*
                    #bind
                    #(#stores)*
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The host functions.
// ---------------------------------------------------------------------------------------------------------------

/// The generics, parameters and where clause of one host function, written once for all of them.
struct Shape {
    /// `__GustA0, __GustA1, ..`
    argument_types: Vec<syn::Ident>,
    /// `a: __GustA0, x: __GustA1, ..`
    parameters: Vec<TokenStream>,
    /// `__GustA0: MapArg<E0, D>, ..` for the device type `device`.
    bounds: Vec<TokenStream>,
    /// The user's parameter names, for forwarding.
    names: Vec<syn::Ident>,
}

fn shape(signature: &Signature, device: &TokenStream) -> Shape {
    let argument_types: Vec<syn::Ident> = (0..signature.parameters.len())
        .map(|index| format_ident!("__GustA{}", index))
        .collect();
    let mut parameters = Vec::new();
    let mut bounds = Vec::new();
    let mut names = Vec::new();
    for (parameter, argument) in signature.parameters.iter().zip(&argument_types) {
        let (name, element) = (&parameter.name, &parameter.element.host);
        parameters.push(quote!(#name: #argument));
        bounds.push(quote!(#argument: ::gust::map::MapArg<#element, #device>));
        names.push(name.clone());
    }
    Shape {
        argument_types,
        parameters,
        bounds,
        names,
    }
}

/// Everything after the arguments are known: the element count, the bindings, the output, the dispatch and the
/// final step (`sync`: read back and return; otherwise return the output buffer, a `GpuVec`, and the caller decides).
/// `device` is the expression of type `&D` that names the device. `asynchronous` submits without waiting and awaits
/// the read-back.
fn call_body(
    signature: &Signature,
    shape: &Shape,
    device_type: &TokenStream,
    device: &TokenStream,
    finish: Finish,
) -> TokenStream {
    let kernel = &signature.kernel;
    let counted: Vec<TokenStream> = signature
        .parameters
        .iter()
        .zip(&shape.argument_types)
        .map(|(parameter, _)| {
            let (name, label) = (&parameter.name, parameter.name.unraw().to_string());
            let element = &parameter.element.host;
            quote!((#label, ::gust::map::MapArg::<#element, #device_type>::shape(&#name)))
        })
        .collect();
    let bound: Vec<syn::Ident> = (0..signature.parameters.len())
        .map(|index| format_ident!("__gust_b{}", index))
        .collect();
    let bindings = signature
        .parameters
        .iter()
        .zip(&bound)
        .map(|(parameter, local)| {
            let (name, element) = (&parameter.name, &parameter.element.host);
            quote! {
                let #local = ::gust::map::MapArg::<#element, #device_type>::bind(#name, #device)?;
            }
        });
    let resources = signature
        .parameters
        .iter()
        .zip(&bound)
        .zip(&shape.argument_types)
        .map(|((parameter, local), argument)| {
            let element = &parameter.element.host;
            quote!(::gust::Independent(
                ::gust::map::resource::<#element, #device_type, #argument>(&#local)
            ))
        })
        .collect::<Vec<_>>();
    // One output buffer per element of the result (`__gust_out`, or `__gust_out0`, `__gust_out1`, .. for a tuple).
    let outputs = signature.outputs();
    let independents: Vec<TokenStream> = outputs
        .iter()
        .map(|output| quote!(::gust::Independent(&#output)))
        .collect();
    let allocations = outputs.iter().zip(&signature.results).map(|(output, result)| {
        let result = &result.buffer;
        match finish {
            Finish::GpuVec => quote! {
                let #output = ::gust_wgpu::GpuVec::<#result>::zeroed_on(__gust_handle, __gust_n)
                    .map_err(<#device_type as ::gust::map::MapHost>::map_error)?;
            },
            _ => quote! {
                let #output = <#device_type as ::gust::map::MapHost>::zeroed::<#result>(#device, __gust_n)
                    .map_err(<#device_type as ::gust::map::MapHost>::map_error)?;
            },
        }
    });
    let output = quote!(#(#allocations)*);
    let launch = match finish {
        Finish::Await => quote! {
            let __gust_job = #kernel::submit(
                #device,
                __gust_n.min(::gust::map::CEILING),
                #(#resources,)*
                #(#independents,)*
            )
            .map_err(<#device_type as ::gust::map::MapHost>::map_error)?;
        },
        // On wasm32 nothing may block (D69): submit and drop the job. The result is a resident `GpuVec` that the caller
        // reads with `to_vec_async`, and queue order makes that read see the kernel's writes. The `cfg` is evaluated in
        // the user's crate; the native expansion is the `dispatch` below, as before.
        Finish::GpuVec => quote! {
            #[cfg(target_arch = "wasm32")]
            let __gust_job = #kernel::submit(
                #device,
                __gust_n.min(::gust::map::CEILING),
                #(#resources,)*
                #(#independents,)*
            )
            .map_err(<#device_type as ::gust::map::MapHost>::map_error)?;
            #[cfg(target_arch = "wasm32")]
            ::core::mem::drop(__gust_job);
            #[cfg(not(target_arch = "wasm32"))]
            #kernel::dispatch(
                #device,
                __gust_n.min(::gust::map::CEILING),
                #(#resources,)*
                #(#independents,)*
            )
            .map_err(<#device_type as ::gust::map::MapHost>::map_error)?;
        },
        Finish::Return => quote! {
            #kernel::dispatch(
                #device,
                __gust_n.min(::gust::map::CEILING),
                #(#resources,)*
                #(#independents,)*
            )
            .map_err(<#device_type as ::gust::map::MapHost>::map_error)?;
        },
    };
    // The read-back of each output, with a `bool` element converted from its words. A tuple returns the converted
    // `Vec`s (or the resident buffers) as a tuple; any failure above is an `Err` and no partial tuple is returned.
    let hosts: Vec<syn::Ident> = (0..outputs.len())
        .map(|index| signature.numbered("__gust_host", index))
        .collect();
    let converted: Vec<TokenStream> = hosts
        .iter()
        .zip(&signature.results)
        .map(|(host, result)| {
            if result.boolean {
                quote!(
                    #host
                        .into_iter()
                        .map(|__gust_word| __gust_word != 0u32)
                        .collect()
                )
            } else {
                quote!(#host)
            }
        })
        .collect();
    let tupled = |values: &[TokenStream]| -> TokenStream {
        if signature.tuple {
            quote!((#(#values),*))
        } else {
            quote!(#(#values)*)
        }
    };
    let converted = tupled(&converted);
    let resident: Vec<TokenStream> = outputs.iter().map(|output| quote!(#output)).collect();
    let resident = tupled(&resident);
    // An empty call dispatches nothing: a `Vec` call returns an empty `Vec` (a tuple of empty `Vec`s); a resident call
    // returns an empty `GpuVec` per output (created before the bindings, so the empty arguments are never uploaded).
    let empty =
        match finish {
            Finish::GpuVec if !signature.tuple => {
                let result = &signature.results[0].buffer;
                quote! {
                    return ::gust_wgpu::GpuVec::<#result>::zeroed_on(__gust_handle, 0u32)
                        .map_err(<#device_type as ::gust::map::MapHost>::map_error);
                }
            }
            Finish::GpuVec => {
                let empties = outputs.iter().zip(&signature.results).map(|(output, result)| {
                let result = &result.buffer;
                quote! {
                    let #output = ::gust_wgpu::GpuVec::<#result>::zeroed_on(__gust_handle, 0u32)
                        .map_err(<#device_type as ::gust::map::MapHost>::map_error)?;
                }
            });
                quote! {
                    #(#empties)*
                    return ::core::result::Result::Ok(#resident);
                }
            }
            _ if signature.tuple => {
                let vectors = outputs.iter().map(|_| quote!(::std::vec::Vec::new()));
                quote!(return ::core::result::Result::Ok((#(#vectors),*));)
            }
            _ => quote!(return ::core::result::Result::Ok(::std::vec::Vec::new());),
        };
    let readbacks = |read: TokenStream, wait: TokenStream| -> TokenStream {
        let reads = hosts.iter().zip(&outputs).zip(&signature.results).map(
            |((host, output), result)| {
                let result = &result.buffer;
                quote! {
                    let #host = <#device_type as ::gust::map::MapHost>::#read::<#result>(#device, &#output)
                        #wait
                        .map_err(<#device_type as ::gust::map::MapHost>::map_error)?;
                }
            },
        );
        quote!(#(#reads)*)
    };
    let finish_tokens = match finish {
        Finish::Return => {
            let reads = readbacks(quote!(readback), quote!());
            quote! {
                #reads
                ::core::result::Result::Ok(#converted)
            }
        }
        Finish::Await => {
            let reads = readbacks(quote!(readback_async), quote!(.await));
            quote! {
                #reads
                ::core::mem::drop(__gust_job);
                ::core::result::Result::Ok(#converted)
            }
        }
        Finish::GpuVec => quote!(::core::result::Result::Ok(#resident)),
    };
    quote! {
        let __gust_n = ::gust::map::element_count(&[#(#counted),*])?;
        if __gust_n == 0u32 {
            #empty
        }
        #(#bindings)*
        #output
        #launch
        #finish_tokens
    }
}

/// How a call ends.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Finish {
    /// Dispatch, wait, read back, return the `Vec`.
    Return,
    /// Submit, await the read-back, return the `Vec`.
    Await,
    /// Dispatch and return the output `GpuVec` (resident).
    GpuVec,
}

fn host_items(signature: &Signature, profile: Profile) -> TokenStream {
    let name = &signature.name;
    let kernel = &signature.kernel;
    let count = signature.parameters.len() + signature.results.len();
    // What a call returns on success: the `Vec` of the element (a tuple of `Vec`s for a tuple result), and the
    // resident `GpuVec`s likewise.
    let result_host = signature.result_type(|result| {
        let host = &result.host;
        quote!(::std::vec::Vec<#host>)
    });
    let result_buffer = signature.result_type(|result| {
        let buffer = &result.buffer;
        quote!(::gust_wgpu::GpuVec<#buffer>)
    });
    let tuple = signature.tuple;
    let not_wasm = quote!(#[cfg(not(target_arch = "wasm32"))]);
    let cpu = profile == Profile::Cpu;

    let generic_device = quote!(__GustD);
    let generic = shape(signature, &generic_device);
    let generic_arguments = &generic.argument_types;
    let generic_parameters = &generic.parameters;
    let generic_bounds = &generic.bounds;
    let sync_body = call_body(
        signature,
        &generic,
        &generic_device,
        &quote!(__gust_device),
        Finish::Return,
    );
    let async_body = call_body(
        signature,
        &generic,
        &generic_device,
        &quote!(__gust_device),
        Finish::Await,
    );
    let run_bound = quote!(__GustD: ::gust::map::MapHost + ::gust::Run<#kernel, #count>);

    // The concrete device of `map`, and the device `map` opens.
    let (concrete_device, open_device) = if cpu {
        (
            quote!(::gust::cpu::CpuDevice),
            quote!(let __gust_device = ::gust::cpu::CpuDevice::new();),
        )
    } else {
        (
            quote!(::gust_wgpu::HeadlessDevice),
            quote! {
                let __gust_device = ::gust_wgpu::default_device().map_err(::gust::map::Error::device)?;
            },
        )
    };
    let concrete = shape(signature, &concrete_device);
    let concrete_parameters = &concrete.parameters;
    let concrete_bounds = &concrete.bounds;
    let concrete_arguments = &concrete.argument_types;
    let forwarded = &concrete.names;
    let deref_device = if cpu {
        quote!(&__gust_device)
    } else {
        quote!(&*__gust_device)
    };

    let (vec_words, empty_words) = if tuple {
        ("a tuple of `Vec`s", "a tuple of empty `Vec`s")
    } else {
        ("a `Vec`", "an empty `Vec`")
    };
    let doc_on = format!(
        "[`{name}`] over the elements of the arguments on `device`, with the results read back into {vec_words}. \
         `Err` before any device work when the lengths differ (`gust::map::Error::LengthMismatch`) or the count \
         does not fit `u32`; an empty call returns {empty_words} without dispatching."
    );
    let doc_map = if cpu {
        format!(
            "[`{name}`] over the elements of the arguments on the CPU (`GUST_PROFILE=cpu`), as {vec_words}."
        )
    } else {
        format!(
            "[`{name}`] over the elements of the arguments on the GPU (the default device), as {vec_words}."
        )
    };
    let doc_async = format!(
        "[`map_on`] that does not block: submit, then await the read-back, as {vec_words}."
    );

    // `map_on` and `map_on_async`. The `cpu` profile has one device, so they are concrete there and the work is the
    // parallel chunked run of `gust::cpu::parallel` (m7.c); every other profile is generic over the device and goes
    // through the kernel's `Run` impl, which on the CPU twin stays sequential.
    let on_items = if cpu {
        let device = quote!(::gust::cpu::CpuDevice);
        let cpu_shape = shape(signature, &device);
        // A tuple result (m14.mapmo2) runs the same parallel chunked path: the chunk body writes element `i` of every
        // output at once, and the pieces are unzipped into one `Vec` per element afterwards.
        let cpu_body = cpu_body(signature, &cpu_shape);
        let (cpu_arguments, cpu_parameters, cpu_bounds) = (
            &cpu_shape.argument_types,
            &cpu_shape.parameters,
            &cpu_shape.bounds,
        );
        let doc_on_cpu = format!(
            "[`{name}`] over the elements of the arguments on `device`, as {vec_words}, in parallel chunks of the output \
             (`GUST_CPU_THREADS`, see `docs/SEMANTICS.md`): the result is the one a single thread gives, and if \
             elements panic, the panic of the lowest index is raised. `Err` before any work when the lengths differ \
             (`gust::map::Error::LengthMismatch`), the count does not fit `u32` or `GUST_CPU_THREADS` is invalid; an \
             empty call returns {empty_words}."
        );
        let doc_async_cpu = "[`map_on`] as an `async fn`: the CPU work runs inside the first poll, since there is \
             nothing to wait for.";
        quote! {
            #[doc = #doc_on_cpu]
            #not_wasm
            #[allow(clippy::too_many_arguments)]
            pub fn map_on<#(#cpu_arguments),*>(
                __gust_device: &#device,
                #(#cpu_parameters),*
            ) -> ::core::result::Result<#result_host, ::gust::map::Error>
            where
                #(#cpu_bounds,)*
            {
                #cpu_body
            }

            #[doc = #doc_async_cpu]
            #[allow(clippy::too_many_arguments, clippy::unused_async)]
            pub async fn map_on_async<#(#cpu_arguments),*>(
                __gust_device: &#device,
                #(#cpu_parameters),*
            ) -> ::core::result::Result<#result_host, ::gust::map::Error>
            where
                #(#cpu_bounds,)*
            {
                #cpu_body
            }
        }
    } else {
        quote! {
            #[doc = #doc_on]
            #not_wasm
            #[allow(clippy::too_many_arguments)]
            pub fn map_on<#generic_device, #(#generic_arguments),*>(
                __gust_device: &#generic_device,
                #(#generic_parameters),*
            ) -> ::core::result::Result<#result_host, ::gust::map::Error>
            where
                #run_bound,
                #(#generic_bounds,)*
            {
                #sync_body
            }

            #[doc = #doc_async]
            #[allow(clippy::too_many_arguments)]
            pub async fn map_on_async<#generic_device, #(#generic_arguments),*>(
                __gust_device: &#generic_device,
                #(#generic_parameters),*
            ) -> ::core::result::Result<#result_host, ::gust::map::Error>
            where
                #run_bound,
                #(#generic_bounds,)*
            {
                #async_body
            }
        }
    };

    let mut items = TokenStream::new();
    items.extend(quote! {
        /// The descriptor of the generated kernel.
        pub const DESCRIPTOR: ::gust::KernelDescriptor =
            <#kernel as ::gust::Kernel>::DESCRIPTOR;

        // The stamp (D60, plan section 6): the kernel writes only `out[i]` for its own element index.
        #[doc(hidden)]
        pub const OWN_INDEX: bool = true;
        impl ::gust::map::OwnIndex for #kernel {}

        #on_items

        #[doc = #doc_map]
        #not_wasm
        #[allow(clippy::too_many_arguments)]
        pub fn map<#(#concrete_arguments),*>(
            #(#concrete_parameters),*
        ) -> ::core::result::Result<#result_host, ::gust::map::Error>
        where
            #(#concrete_bounds,)*
        {
            #open_device
            map_on(#deref_device, #(#forwarded),*)
        }
    });
    if !cpu {
        let gpu = shape(signature, &quote!(::gust_wgpu::HeadlessDevice));
        let gpu_parameters = &gpu.parameters;
        let gpu_bounds = &gpu.bounds;
        let gpu_arguments = &gpu.argument_types;
        let gpu_names = &gpu.names;
        let gpu_body = call_body(
            signature,
            &gpu,
            &quote!(::gust_wgpu::HeadlessDevice),
            &quote!(&**__gust_handle),
            Finish::GpuVec,
        );
        let resident_words = if signature.tuple {
            "a tuple of `gust_wgpu::GpuVec`s"
        } else {
            "a `gust_wgpu::GpuVec`"
        };
        let doc_gpu = format!(
            "[`{name}`] over the arguments on the default GPU device (`gust_wgpu::default_device`), leaving the \
             results there as {resident_words} (no read-back: pass it to the next call). Every resident \
             argument must live on the default device too (`gust::map::Error::MixedDevices` otherwise); for \
             another device use [`map_gpu_on`]. In the browser (wasm32) `default_device` is `NoAdapter` until \
             `gust_wgpu::default_device_async` has run, so open the device first or call [`map_async`]. On wasm32 \
             nothing blocks: this returns as soon as the work is submitted, before it finishes, and the `GpuVec` is \
             read with `GpuVec::to_vec_async`."
        );
        let doc_gpu_on = "[`map_gpu`] on `__gust_handle`, any device (the default one included), which must be the \
             device of every resident argument (`gust::map::Error::MixedDevices` otherwise). On wasm32 nothing \
             blocks: this returns as soon as the work is submitted, before it finishes, and the `GpuVec` is read \
             with `GpuVec::to_vec_async`.";
        let doc_map_async = format!(
            "[`{name}`] over the arguments on the default GPU device without blocking: the device opens on the \
             first call (in the browser too, through `gust_wgpu::default_device_async`), and the results are awaited."
        );
        items.extend(quote! {
            #[doc = #doc_gpu_on]
            #[allow(clippy::too_many_arguments)]
            pub fn map_gpu_on<#(#gpu_arguments),*>(
                __gust_handle: &::gust_wgpu::DeviceHandle,
                #(#gpu_parameters),*
            ) -> ::core::result::Result<#result_buffer, ::gust::map::Error>
            where
                #(#gpu_bounds,)*
            {
                #gpu_body
            }

            #[doc = #doc_gpu]
            #[allow(clippy::too_many_arguments)]
            pub fn map_gpu<#(#gpu_arguments),*>(
                #(#gpu_parameters),*
            ) -> ::core::result::Result<#result_buffer, ::gust::map::Error>
            where
                #(#gpu_bounds,)*
            {
                let __gust_handle = ::gust_wgpu::default_device().map_err(::gust::map::Error::device)?;
                map_gpu_on(&__gust_handle, #(#gpu_names),*)
            }

            #[doc = #doc_map_async]
            #[allow(clippy::too_many_arguments)]
            pub async fn map_async<#(#gpu_arguments),*>(
                #(#gpu_parameters),*
            ) -> ::core::result::Result<#result_host, ::gust::map::Error>
            where
                #(#gpu_bounds,)*
            {
                let __gust_handle = ::gust_wgpu::default_device_async()
                    .await
                    .map_err(::gust::map::Error::device)?;
                map_on_async(&*__gust_handle, #(#gpu_names),*).await
            }
        });
    } else {
        items.extend(cpu_chunk(signature));
    }
    items
}

/// The body of a `cpu` profile `map_on` and `map_on_async` (slice m7.c): the checks and the binding of every other map
/// call, but the work is `gust::cpu::parallel::run_map_into_vec` over [`cpu_chunk`]. The inputs are borrowed as
/// whole-length slices (a broadcast is the slice of one element, a `bool` the converted `u32` words) and shared by
/// every chunk; the output is the zeroed buffer of the device, split into disjoint pieces by the runner. Lengths and
/// the thread count are checked before anything is uploaded, so an error leaves nothing behind.
fn cpu_body(signature: &Signature, shape: &Shape) -> TokenStream {
    let kernel = &signature.kernel;
    let device_type = quote!(::gust::cpu::CpuDevice);
    let map_error = quote!(<#device_type as ::gust::map::MapHost>::map_error);
    let count = signature.parameters.len();
    let counted: Vec<TokenStream> = signature
        .parameters
        .iter()
        .map(|parameter| {
            let (name, label) = (&parameter.name, parameter.name.unraw().to_string());
            let element = &parameter.element.host;
            quote!((#label, ::gust::map::MapArg::<#element, #device_type>::shape(&#name)))
        })
        .collect();
    let bound: Vec<syn::Ident> = (0..count)
        .map(|index| format_ident!("__gust_b{}", index))
        .collect();
    let borrowed: Vec<syn::Ident> = (0..count)
        .map(|index| format_ident!("__gust_r{}", index))
        .collect();
    let slices: Vec<syn::Ident> = (0..count)
        .map(|index| format_ident!("__gust_s{}", index))
        .collect();
    let bindings = signature.parameters.iter().zip(&bound).map(|(parameter, local)| {
        let (name, element) = (&parameter.name, &parameter.element.host);
        quote! {
            let #local = ::gust::map::MapArg::<#element, #device_type>::bind(#name, __gust_device)?;
        }
    });
    let reads = signature
        .parameters
        .iter()
        .zip(&shape.argument_types)
        .zip(bound.iter().zip(borrowed.iter().zip(&slices)))
        .map(|((parameter, argument), (local, (borrow, slice)))| {
            let (host, buffer) = (&parameter.element.host, &parameter.element.buffer);
            let label = parameter.name.unraw().to_string();
            quote! {
                let #borrow = ::gust::cpu::parallel::input::<#buffer, _>(
                    __gust_device,
                    ::gust::map::resource::<#host, #device_type, #argument>(&#local),
                    #label,
                )
                .map_err(#map_error)?;
                let #slice: &[#buffer] = &#borrow;
            }
        });
    let (empty, work) = if signature.tuple {
        cpu_tuple_work(signature, &map_error, &slices)
    } else {
        // A plain result: the zeroed buffer of the device is split by the runner and comes back as the `Vec`.
        let result_element = &signature.results[0];
        let result = &result_element.buffer;
        let convert = if result_element.boolean {
            quote!(
                __gust_host
                    .into_iter()
                    .map(|__gust_word| __gust_word != 0u32)
                    .collect()
            )
        } else {
            quote!(__gust_host)
        };
        (
            quote!(::std::vec::Vec::new()),
            quote! {
                let __gust_out = <#device_type as ::gust::map::MapHost>::zeroed::<#result>(__gust_device, __gust_n)
                    .map_err(#map_error)?;
                let __gust_host = ::gust::cpu::parallel::run_map_into_vec(
                    __gust_out,
                    __gust_threads,
                    |__gust_lo, __gust_hi, __gust_chunk, __gust_cur| {
                        __gust_map_cpu_chunk(__gust_lo, __gust_hi, #(#slices,)* __gust_chunk, __gust_cur)
                    },
                )
                .map_err(#map_error)?;
                ::core::result::Result::Ok(#convert)
            },
        )
    };
    quote! {
        let __gust_n = ::gust::map::element_count(&[#(#counted),*])?;
        let __gust_threads = ::gust::cpu::parallel::map_threads(__gust_n).map_err(#map_error)?;
        if __gust_n == 0u32 {
            return ::core::result::Result::Ok(#empty);
        }
        ::gust::cpu::parallel::require_own_index::<#kernel>();
        #(#bindings)*
        #(#reads)*
        #work
    }
}

/// The empty result and the work of a `cpu` tuple map after the inputs are borrowed: one run of tuples of the buffer
/// types (zero elements, from `gust::cpu::parallel::zero`) is split by `run_map_chunked` and filled by the chunk body,
/// which writes element `i` of every output at once; then one pass unzips it into one `Vec` per element, converting
/// a `bool` element from its `u32` word as the plain path does. The unzip is one extra copy of the outputs, on the
/// `cpu` profile only.
fn cpu_tuple_work(
    signature: &Signature,
    map_error: &TokenStream,
    slices: &[syn::Ident],
) -> (TokenStream, TokenStream) {
    let buffers: Vec<&TokenStream> = signature
        .results
        .iter()
        .map(|result| &result.buffer)
        .collect();
    let hosts: Vec<syn::Ident> = (0..buffers.len())
        .map(|index| format_ident!("__gust_host{}", index))
        .collect();
    let parts: Vec<syn::Ident> = (0..buffers.len())
        .map(|index| format_ident!("__gust_part{}", index))
        .collect();
    let empties = buffers.iter().map(|_| quote!(::std::vec::Vec::new()));
    let zeros = buffers
        .iter()
        .map(|buffer| quote!(::gust::cpu::parallel::zero::<#buffer>(__gust_device)));
    let pushes = hosts
        .iter()
        .zip(&parts)
        .zip(&signature.results)
        .map(|((host, part), result)| {
            if result.boolean {
                quote!(#host.push(#part != 0u32);)
            } else {
                quote!(#host.push(#part);)
            }
        });
    let work = quote! {
        let __gust_zero: (#(#buffers,)*) = (#(#zeros,)*);
        let mut __gust_out: ::std::vec::Vec<(#(#buffers,)*)> = ::std::vec![__gust_zero; __gust_n as usize];
        ::gust::cpu::parallel::run_map_chunked(
            &mut __gust_out,
            __gust_threads,
            |__gust_lo, __gust_hi, __gust_chunk, __gust_cur| {
                __gust_map_cpu_chunk(__gust_lo, __gust_hi, #(#slices,)* __gust_chunk, __gust_cur)
            },
        )
        .map_err(#map_error)?;
        #(let mut #hosts = ::std::vec::Vec::with_capacity(__gust_n as usize);)*
        for (#(#parts,)*) in __gust_out {
            #(#pushes)*
        }
        ::core::result::Result::Ok((#(#hosts),*))
    };
    (quote!((#(#empties),*)), work)
}

/// The CPU-only chunk body of the plan's section 6 (`cpu` profile only; the parallel `map_on` of [`cpu_body`] runs it):
/// the function over the element indexes `lo..hi`, reading whole-length input slices at the global index (a
/// one-element slice at index 0, a broadcast) and writing only `chunk[i - lo]`, the invocation's own element. The
/// generator owns `i`. It sets `cur` to `i` before it evaluates element `i`, so that the runner can name the element
/// of a panic and re-raise the lowest one.
fn cpu_chunk(signature: &Signature) -> TokenStream {
    let name = &signature.name;
    let inputs: Vec<syn::Ident> = (0..signature.parameters.len())
        .map(|index| format_ident!("__gust_in{}", index))
        .collect();
    let slices = signature
        .parameters
        .iter()
        .zip(&inputs)
        .map(|(parameter, input)| {
            let element = &parameter.element.buffer;
            quote!(#input: &[#element])
        });
    let reads =
        signature
            .parameters
            .iter()
            .zip(&inputs)
            .enumerate()
            .map(|(index, (parameter, input))| {
                let value = format_ident!("__gust_x{}", index);
                let read = quote!(#input[if #input.len() == 1 { 0 } else { __gust_i as usize }]);
                if parameter.element.boolean {
                    quote!(let #value = #read != 0;)
                } else {
                    quote!(let #value = #read;)
                }
            });
    let arguments = (0..signature.parameters.len()).map(|index| format_ident!("__gust_x{}", index));
    // A tuple result is one tuple of the buffer types per element, written whole (`bool` elements as `u32` words).
    let (chunk_element, call, store) = if signature.tuple {
        let buffers = signature.results.iter().map(|result| &result.buffer);
        let parts: Vec<syn::Ident> = (0..signature.results.len())
            .map(|index| format_ident!("__gust_r{}", index))
            .collect();
        let stored = parts.iter().zip(&signature.results).map(|(part, result)| {
            if result.boolean {
                quote!(u32::from(#part))
            } else {
                quote!(#part)
            }
        });
        (
            quote!((#(#buffers,)*)),
            quote!(let (#(#parts,)*) = #name(#(#arguments),*);),
            quote!((#(#stored,)*)),
        )
    } else {
        let chunk_element = &signature.results[0].buffer;
        let store = if signature.results[0].boolean {
            quote!(u32::from(__gust_r))
        } else {
            quote!(__gust_r)
        };
        (
            quote!(#chunk_element),
            quote!(let __gust_r = #name(#(#arguments),*);),
            store,
        )
    };
    quote! {
        #[doc(hidden)]
        #[allow(clippy::too_many_arguments)]
        pub fn __gust_map_cpu_chunk(
            __gust_lo: u32,
            __gust_hi: u32,
            #(#slices,)*
            __gust_chunk: &mut [#chunk_element],
            __gust_cur: &::core::cell::Cell<u32>,
        ) {
            for __gust_i in __gust_lo..__gust_hi {
                __gust_cur.set(__gust_i);
                #(#reads)*
                #call
                __gust_chunk[(__gust_i - __gust_lo) as usize] = #store;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expand::artifact::{TWIN_TEXT, tests::Scratch};

    /// The export records of a `#[gpu_fn] fn` hold no CPU twin text (GUST-E0712): the map kernel's dispatch id is not
    /// spelled `__gust_id`, the marker the guard reserves for the twin, so `cargo gust build` can export a map.
    #[test]
    fn the_export_records_of_a_gpu_fn_pass_the_twin_text_guard() {
        let function: syn::ItemFn = crate::diagnostics::testing::parse_str(
            "pub fn saxpy(a: f32, x: f32, y: f32) -> f32 { a * x + y }",
        )
        .unwrap();
        let scratch = Scratch::new("map-records");
        let records = scratch.0.join("records");
        let environment = Environment {
            manifest_dir: None,
            export_dir: Some(records.clone()),
            package: Some("demo-crate".to_owned()),
            reported_file: None,
        };
        let expanded = expand_map_in(function, &environment, Profile::Other)
            .unwrap_or_else(|error| panic!("a map must export: {error}"));
        // A record with twin text is refused (GUST-E0712) as a `compile_error!` beside the item, not as an `Err`, so
        // the failure names the code instead of a missing directory.
        let text = expanded.to_string();
        assert!(!text.contains("compile_error"), "{text}");
        assert!(text.contains("map_kernel"));
        let mut checked = 0;
        for entry in std::fs::read_dir(records.join("demo-crate")).unwrap() {
            let record = std::fs::read_to_string(entry.unwrap().path()).unwrap();
            for marker in TWIN_TEXT {
                assert!(!record.contains(marker), "{marker} in {record}");
            }
            checked += 1;
        }
        assert_eq!(
            checked, 4,
            "one .slang and one .kernel.json for the body and for its split (D209)"
        );
    }
}
