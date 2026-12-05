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

/// The attributes a `lib` module may carry: the importer reads the lib's tokens as written and cannot run an attribute
/// that changes them. These are the ones that leave the item as it is, or that GUST itself reads (`derive`, `repr` of an
/// enum, `#[pad]`, `#[differentiable]`).
fn lib_attribute_allowed(attribute: &syn::Attribute) -> bool {
    [
        "doc",
        "allow",
        "warn",
        "deny",
        "forbid",
        "expect",
        "derive",
        "repr",
        "pad",
        "differentiable",
    ]
    .iter()
    .any(|name| attribute.path().is_ident(name))
}

/// The first attribute in a `lib` module (on the module, an item, a field, a statement) outside the allowed set.
struct TransformingAttribute<'ast>(Option<&'ast syn::Attribute>);

impl<'ast> syn::visit::Visit<'ast> for TransformingAttribute<'ast> {
    fn visit_attribute(&mut self, attribute: &'ast syn::Attribute) {
        if self.0.is_none() && !lib_attribute_allowed(attribute) {
            self.0 = Some(attribute);
        }
    }
}

/// The span of the first `$` among `tokens`, however deep: the lib's tokens travel inside a `macro_rules!` callback, in
/// which a `$` would be read as a metavariable.
fn dollar_in(tokens: &TokenStream) -> Option<proc_macro2::Span> {
    tokens.clone().into_iter().find_map(|tree| match tree {
        proc_macro2::TokenTree::Punct(punct) if punct.as_char() == '$' => Some(punct.span()),
        proc_macro2::TokenTree::Group(group) => dollar_in(&group.stream()),
        _ => None,
    })
}

/// `tokens` with every `$` taken out, however deep.
fn without_dollars(tokens: &TokenStream) -> TokenStream {
    tokens
        .clone()
        .into_iter()
        .filter_map(|tree| match tree {
            proc_macro2::TokenTree::Punct(punct) if punct.as_char() == '$' => None,
            proc_macro2::TokenTree::Group(group) => {
                let mut inner =
                    proc_macro2::Group::new(group.delimiter(), without_dollars(&group.stream()));
                inner.set_span(group.span());
                Some(proc_macro2::TokenTree::Group(inner))
            }
            other => Some(other),
        })
        .collect()
}

/// Whether `item` is an item once its `$` tokens are out: a `$` is then what the parser stopped at.
fn parses_without_dollar(item: &TokenStream) -> bool {
    diagnostics::parse2::<syn::Item>(Code::LibTransformed, without_dollars(item)).is_ok()
}

/// The name in the first `mod <name>` of `tokens` at the top level, when it is there to be read.
fn module_name_in(tokens: &TokenStream) -> Option<syn::Ident> {
    let trees: Vec<proc_macro2::TokenTree> = tokens.clone().into_iter().collect();
    trees.windows(2).find_map(|pair| match pair {
        [
            proc_macro2::TokenTree::Ident(keyword),
            proc_macro2::TokenTree::Ident(name),
        ] if keyword == "mod" => Some(name.clone()),
        _ => None,
    })
}

/// The error of a `$` at `span` in a `lib` module (GUST-E0773).
fn dollar_error(span: proc_macro2::Span) -> syn::Error {
    diagnostics::error_at(
        Code::LibTransformed,
        span,
        "a `$` in a `#[gpu_module(lib)]` module: its tokens are handed to the modules that include it through a \
         macro, which would read the `$` as its own",
    )
}

/// The refusal of a `lib` module an importer could not read as written (GUST-E0773): a `$` in its tokens, or an
/// attribute outside the allowed set.
fn transformed_error(module: &syn::ItemMod, item: &TokenStream) -> Option<syn::Error> {
    if let Some(span) = dollar_in(item) {
        return Some(dollar_error(span));
    }
    let mut seek = TransformingAttribute(None);
    syn::visit::Visit::visit_item_mod(&mut seek, module);
    seek.0.map(|attribute| {
        diagnostics::error(
            Code::LibTransformed,
            attribute,
            "an attribute that can change the item (`cfg`, `cfg_attr` and any other outside `doc`, a lint level, \
             `derive`, `repr`, `#[pad]` and `#[differentiable]`) in a `#[gpu_module(lib)]` module: the modules that \
             include it read its tokens as they stand and cannot run it",
        )
    })
}

/// The names an item introduces into its module's scope: a struct, enum, union, constant, static, function, type
/// alias, trait or module by its identifier, and a `use` by each name it renames (`use a::b as c;`). A plain `use a::b;`
/// adds `b` as well, in Rust. The validator refuses `use`, a nested `mod`, a macro, a static and a type alias in a GPU
/// module anyway, so those kinds only choose which code fires first (this one, before the merge, or the validator's):
/// the check that matters in practice is the struct, enum, constant and function names.
fn item_names(item: &syn::Item) -> Vec<syn::Ident> {
    fn renamed(tree: &syn::UseTree, names: &mut Vec<syn::Ident>) {
        match tree {
            syn::UseTree::Rename(rename) => names.push(rename.rename.clone()),
            syn::UseTree::Path(path) => renamed(&path.tree, names),
            syn::UseTree::Group(group) => group.items.iter().for_each(|tree| renamed(tree, names)),
            syn::UseTree::Name(_) | syn::UseTree::Glob(_) => {}
        }
    }
    match item {
        syn::Item::Struct(item) => vec![item.ident.clone()],
        syn::Item::Enum(item) => vec![item.ident.clone()],
        syn::Item::Union(item) => vec![item.ident.clone()],
        syn::Item::Const(item) => vec![item.ident.clone()],
        syn::Item::Static(item) => vec![item.ident.clone()],
        syn::Item::Fn(item) => vec![item.sig.ident.clone()],
        syn::Item::Type(item) => vec![item.ident.clone()],
        syn::Item::Trait(item) => vec![item.ident.clone()],
        syn::Item::Mod(item) => vec![item.ident.clone()],
        syn::Item::Use(item) => {
            let mut names = Vec::new();
            renamed(&item.tree, &mut names);
            names
        }
        _ => Vec::new(),
    }
}

/// The first item of the importer `module` whose name is one of the `shared` items' (GUST-E0774), at the importer's
/// item. A local item would shadow the glob import of the shared module in rustc (and be ambiguous with it in some
/// forms, E0659), and the Slang would declare the name twice, so the importer is refused before the two are merged.
fn collision(shared: &[syn::Item], module: &syn::ItemMod) -> Option<syn::Error> {
    let taken: std::collections::HashSet<String> = shared
        .iter()
        .flat_map(item_names)
        .map(|name| name.unraw().to_string())
        .collect();
    module
        .content
        .iter()
        .flat_map(|(_, items)| items)
        .flat_map(item_names)
        .find(|name| taken.contains(&name.unraw().to_string()))
        .map(|name| {
            diagnostics::error(
                Code::NameCollision,
                &name,
                format!(
                    "`{name}` is also an item of the shared module this module includes: a second item of that name \
                     would shadow the shared one in Rust and declare it twice in the Slang; rename one of them"
                ),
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
        // A `$` is reported when it is what the parser stopped at (the item parses without it), else the parser's own
        // error stands. The module is still a shared one when its name can be read from its tokens, so its importers
        // get the callback of a refused module and no second error.
        Err(error) => {
            let error = match dollar_in(item) {
                Some(span) if parses_without_dollar(item) => dollar_error(span),
                _ => error,
            };
            let mut tokens = recover::beside_error(error, item, None);
            if let Some(name) = module_name_in(item) {
                tokens.extend(callback(&callback_name(&name), &refused_rule()));
            }
            return tokens;
        }
    };
    if let Some(error) = lib_error(&module).or_else(|| transformed_error(&module, item)) {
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
    match expand::expand_lib_routed(module.clone(), profile, request) {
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
    if let Some(error) = collision(&shared, &module) {
        return recovered(error, own);
    }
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
