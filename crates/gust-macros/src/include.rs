//! Shared modules (m14.g1inc, D240; provisional, D344): `#[gpu_module(lib)]` and `#[gpu_module(include(path))]`.
//!
//! A `lib` module is expanded once, like a module with no kernel, and is the only place GUST validates its items. It
//! also leaves a hidden callback `macro_rules!` that carries its real tokens, so an importer gets the compiler's own
//! spans (`span().file()` names the shared file) with no file read, no hash and nothing to keep in step. An importer
//! expands to a call of that callback, which calls [`import`] with the shared tokens and the importer's own: the Slang
//! and the line records are made from both, and the Rust output drops the shared items and imports them
//! (`use path::*;`), so rustc reports a Rust error in them once, in the shared file. The glob import sees only what the
//! `lib` module made `pub` or `pub(crate)`, so a shared item that is private is not found by the importer.
//!
//! The callback, the importer's call and `__gust_import!` pass the importer's own `route` and `crate` options along in
//! square brackets, because they take effect where the importer is expanded.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::ext::IdentExt as _;

use crate::diagnostics::{self, Code};
use crate::expand::{self, routing};
use crate::{forward, recover, validate, without_nested_gpu};

/// The name of the callback macro of the `lib` module called `module`.
fn callback_name(module: &syn::Ident) -> syn::Ident {
    format_ident!("__gust_lib_{}", module.unraw())
}

/// The first function of `module` whose attributes include one that `wanted` accepts.
fn function_with(
    module: &syn::ItemMod,
    wanted: impl Fn(&syn::Attribute) -> bool,
) -> Option<&syn::ItemFn> {
    module
        .content
        .iter()
        .flat_map(|(_, items)| items)
        .find_map(|item| match item {
            syn::Item::Fn(function) if function.attrs.iter().any(&wanted) => Some(function),
            _ => None,
        })
}

fn is_map_function(attribute: &syn::Attribute) -> bool {
    validate::gpu_attribute_name(attribute) == Some("gpu_fn")
}

/// The refusal of a `lib` module that the shared-module rules make: an entry point (GUST-E0772) or a map function
/// (GUST-E0771) in it.
fn lib_error(module: &syn::ItemMod) -> Option<syn::Error> {
    if let Some(function) = function_with(module, |attribute| {
        attribute.path().is_ident("kernel") || attribute.path().is_ident("variant")
    }) {
        return Some(diagnostics::error(
            Code::LibKernel,
            &function.sig,
            "a `#[gpu_module(lib)]` module holds helpers, structs and constants, never a `#[kernel]` or `#[variant]` \
             function: put the entry point in the module that includes it",
        ));
    }
    function_with(module, is_map_function).map(|function| {
        diagnostics::error(
            Code::IncludeUse,
            &function.sig,
            "a `#[gpu_fn]` map function in a `#[gpu_module(lib)]` module is not supported yet: write it in the module \
             that needs it",
        )
    })
}

/// The refusal of an importer that the shared-module rules make: a map function in it (GUST-E0771).
fn importer_error(module: &syn::ItemMod) -> Option<syn::Error> {
    function_with(module, is_map_function).map(|function| {
        diagnostics::error(
            Code::IncludeUse,
            &function.sig,
            "a `#[gpu_fn]` map function in a module that takes `include(<path>)` is not supported yet: put it in a \
             module of its own",
        )
    })
}

/// The hidden callback `macro_rules!` named `name` with the one rule `rule`, and its crate-visible re-export.
fn callback(name: &syn::Ident, rule: &TokenStream) -> TokenStream {
    quote! {
        #[doc(hidden)]
        #[allow(unused_macros)]
        macro_rules! #name { #rule }
        #[doc(hidden)]
        #[allow(unused_imports)]
        pub(crate) use #name;
    }
}

/// The callback of a `lib` module that was refused: it hands each importer back as written, without a diagnostic of its
/// own, because the module's error is the one error.
fn refused_rule() -> TokenStream {
    quote! {
        (($($path:tt)*) [$($options:tt)*] $($rest:tt)*) => {
            ::gust::__gust_refused! { ($($path)*) [$($options)*] $($rest)* }
        };
    }
}

/// The output for a `lib` module that is refused with `error`: the error once, the module as written without the GUST
/// attributes, and the callback of a refused module.
pub(crate) fn refused_lib(
    error: syn::Error,
    item: &TokenStream,
    module: syn::ItemMod,
) -> TokenStream {
    let name = callback_name(&module.ident);
    let mut tokens = recover::beside_error(error, item, Some(without_nested_gpu(module)));
    tokens.extend(callback(&name, &refused_rule()));
    tokens
}

/// The output for a module whose arguments are refused as a whole (`error`) but name `lib`: it is still a shared
/// module, so the callback of a refused module is left, and no importer adds an error of its own.
pub(crate) fn refused_lib_arguments(
    error: syn::Error,
    item: &TokenStream,
    parsed: syn::Result<syn::Item>,
) -> TokenStream {
    match parsed {
        Ok(syn::Item::Mod(module)) => refused_lib(error, item, module),
        _ => recover::beside_error(error, item, None),
    }
}

/// `#[gpu_module(lib)]`: the module's ordinary expansion plus the callback. A refused module leaves a callback that
/// returns each importer as written, without a diagnostic of its own: the module's error is the one error.
pub(crate) fn lib(
    parsed: syn::Result<syn::Item>,
    item: &TokenStream,
    profile: expand::Profile,
    request: &routing::Request<'_>,
) -> TokenStream {
    let module = match parsed {
        Ok(syn::Item::Mod(module)) => module,
        Ok(other) => {
            let error = diagnostics::error(
                Code::ItemNotModule,
                &other,
                "`#[gpu_module(lib)]` goes on an inline module (`#[gpu_module(lib)] mod name { .. }`)",
            );
            return recover::beside_error(error, item, None);
        }
        Err(error) => return recover::beside_error(error, item, None),
    };
    if let Some(error) = lib_error(&module) {
        return refused_lib(error, item, module);
    }
    let items: Vec<&syn::Item> = module
        .content
        .as_ref()
        .map(|(_, items)| items.iter().collect())
        .unwrap_or_default();
    let shared = quote!(#(#items)*);
    let rule = quote! {
        (($($path:tt)*) [$($options:tt)*] $($rest:tt)*) => {
            ::gust::__gust_import! { ($($path)*) [$($options)*] { #shared } $($rest)* }
        };
    };
    let name = callback_name(&module.ident);
    match expand::expand_with_routed(module.clone(), profile, request) {
        Ok(mut tokens) => {
            tokens.extend(callback(&name, &rule));
            tokens
        }
        Err(error) => refused_lib(error, item, module),
    }
}

/// `#[gpu_module(include(path))]` on an importer module: a call of the callback of the `lib` module at `path`, which is
/// a sibling of that module, with the path and the importer's own `route` and `crate` options.
pub(crate) fn include(
    parsed: syn::Result<syn::Item>,
    item: &TokenStream,
    path: &syn::Path,
    tag: Option<&routing::Tag>,
    krate: Option<&syn::Path>,
) -> TokenStream {
    let module = match parsed {
        Ok(syn::Item::Mod(module)) => module,
        Ok(other) => {
            let error = diagnostics::error(
                Code::ItemNotModule,
                &other,
                "`#[gpu_module(include(..))]` goes on an inline module (`#[gpu_module(include(path))] mod name { .. }`)",
            );
            return recover::beside_error(error, item, None);
        }
        Err(error) => return recover::beside_error(error, item, None),
    };
    if let Some(error) = importer_error(&module) {
        let recovered = without_nested_gpu(with_import(module, path));
        return recover::beside_error(error, item, Some(recovered));
    }
    let mut callback = path.clone();
    let last = callback
        .segments
        .last_mut()
        .expect("`include(..)` holds a path with segments");
    last.ident = callback_name(&last.ident);
    let route = tag.map(|tag| {
        let text = syn::LitStr::new(&tag.text, tag.span);
        quote!(route = #text,)
    });
    let krate = krate.map(|krate| quote!(crate = #krate,));
    quote! {
        #callback! { (#path) [#route #krate] #module }
    }
}

/// The input of `__gust_refused!`: the importer's `include` path, its own options and its module.
struct Refused {
    path: syn::Path,
    options: TokenStream,
    module: syn::ItemMod,
}

impl syn::parse::Parse for Refused {
    fn parse(input: syn::parse::ParseStream<'_>) -> syn::Result<Self> {
        let (path, options) = head(input)?;
        Ok(Self {
            path,
            options,
            module: input.parse()?,
        })
    }
}

/// The start of both inputs: `(<include path>) [<the importer's route and crate options>]`.
fn head(input: syn::parse::ParseStream<'_>) -> syn::Result<(syn::Path, TokenStream)> {
    let path;
    syn::parenthesized!(path in input);
    let path = path.call(syn::Path::parse_mod_style)?;
    let options;
    syn::bracketed!(options in input);
    Ok((path, options.parse()?))
}

/// The input of `__gust_import!`: the head, the shared items and the importer's module. The shared items are parsed
/// apart from the rest, so that an error in them still leaves the importer's module to hand back.
struct Input {
    path: syn::Path,
    options: TokenStream,
    shared: syn::Result<Vec<syn::Item>>,
    module: syn::ItemMod,
}

impl syn::parse::Parse for Input {
    fn parse(input: syn::parse::ParseStream<'_>) -> syn::Result<Self> {
        let (path, options) = head(input)?;
        let content;
        syn::braced!(content in input);
        let shared = content
            .call(<syn::File as syn::parse::Parse>::parse)
            .map(|file| file.items)
            .map_err(|error| diagnostics::wrap(Code::IncludeUse, error));
        if shared.is_err() {
            // The tokens the parse left are not an error of their own.
            content.parse::<TokenStream>()?;
        }
        Ok(Self {
            path,
            options,
            shared,
            module: input.parse()?,
        })
    }
}

/// What goes out for an input that did not parse as a whole: the error once, and nothing else (the input is the
/// callback's own tokens, not code the user wrote).
fn unparsed(error: syn::Error) -> TokenStream {
    recover::beside_error(error, &TokenStream::new(), None)
}

/// `__gust_import!`: the importer's expansion. The first `count` items of the module it builds are the shared ones.
pub(crate) fn import(input: TokenStream, profile: expand::Profile) -> TokenStream {
    let Input {
        path,
        options,
        shared,
        mut module,
    } = match diagnostics::parse2(Code::IncludeUse, input) {
        Ok(parsed) => parsed,
        Err(error) => return unparsed(error),
    };
    let own = module.clone();
    // What goes back when the importer cannot be expanded: its own module beside `use <path>::*;`.
    let recovered = |error: syn::Error, own: syn::ItemMod| {
        let own = without_nested_gpu(with_import(own, &path));
        recover::beside_error(error, &TokenStream::new(), Some(own))
    };
    let shared = match shared {
        Ok(shared) => shared,
        Err(error) => return recovered(error, own),
    };
    let (tag, krate) = match routing::parse_attribute(options) {
        Ok(options) => (options.tag, options.krate),
        Err(error) => return recovered(error, own),
    };
    let shared_module = expand::Shared {
        count: shared.len(),
        path: path.clone(),
    };
    let Some((_, items)) = module.content.as_mut() else {
        let error = diagnostics::error(
            Code::ItemNotModule,
            &module,
            "an importer is an inline module",
        );
        return recovered(error, own);
    };
    items.splice(0..0, shared);
    let request = routing::Request {
        tag,
        variables: &routing::process_variable,
    };
    let tokens = match expand::expand_in_shared(
        module,
        &expand::Environment::from_process(),
        profile,
        &request,
        Some(&shared_module),
    ) {
        Ok(tokens) => tokens,
        Err(error) => recovered(error, own),
    };
    match krate {
        Some(path) => forward::forward_crate(tokens, &path),
        None => tokens,
    }
}

/// `__gust_refused!`: the callback of a `lib` module whose own expansion failed. The error is the module's, once, so the
/// importer reports nothing of its own: it goes back as written beside `use <path>::*;`, with the attributes rustc does
/// not know removed, and rustc's own follow-on errors at uses of what it would have generated are expected.
pub(crate) fn refused(input: TokenStream) -> TokenStream {
    let Refused {
        path,
        options,
        module,
    } = match diagnostics::parse2(Code::IncludeUse, input) {
        Ok(parsed) => parsed,
        Err(error) => return unparsed(error),
    };
    let module = without_nested_gpu(with_import(module, &path));
    let krate = match routing::parse_attribute(options) {
        Ok(options) => options.krate,
        Err(error) => return recover::beside_error(error, &TokenStream::new(), Some(module)),
    };
    let recovered = recover::recovered_module(module)
        .map(quote::ToTokens::into_token_stream)
        .unwrap_or_default();
    match krate {
        Some(path) => forward::forward_crate(recovered, &path),
        None => recovered,
    }
}

/// `module` with `use <path>::*;` as its first item.
fn with_import(mut module: syn::ItemMod, path: &syn::Path) -> syn::ItemMod {
    if let Some((_, items)) = module.content.as_mut() {
        items.insert(0, syn::parse_quote! { use #path::*; });
    }
    module
}
