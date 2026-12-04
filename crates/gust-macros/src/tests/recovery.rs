//! Recovery of a refused `#[gpu_module]` in the macro (slices M1.4 and its review fixes, m11.diag and m11.r8fix): the
//! `compile_error!` first, then the user's module with its attributes and visibility and with the kernel attributes
//! stripped, the stand-ins of its structs, the facade path after refused arguments, the error alone for `mod m;`, an
//! item that is not a module returned as it came, and an accepted module equal to its expansion.

use crate::diagnostics::{Code, testing::assert_rendered_code};

/// The items of a macro output, parsed back as a file so assertions look at structure,
/// not at token spacing.
fn output_items(output: proc_macro2::TokenStream) -> Vec<syn::Item> {
    crate::diagnostics::testing::parse2::<syn::File>(output)
        .expect("recovery output must parse as items")
        .items
}

/// Asserts the first item is a `compile_error!`, and, with `Some(code)`, that its message
/// carries `code`.
#[track_caller]
fn assert_leading_compile_error(items: &[syn::Item], code: Option<Code>) {
    let syn::Item::Macro(item) = &items[0] else {
        panic!("first item must be compile_error!, got {:?}", items[0]);
    };
    let name = item.mac.path.segments.last().unwrap();
    assert_eq!(name.ident, "compile_error");
    if let Some(code) = code {
        assert_rendered_code(&item.mac.tokens.to_string(), code);
    }
}

fn recovered_module(items: &[syn::Item]) -> &syn::ItemMod {
    assert_eq!(items.len(), 2, "error plus the module only");
    let syn::Item::Mod(module) = &items[1] else {
        panic!("second item must be the module, got {:?}", items[1]);
    };
    module
}

const REJECTED_MODULE: &str = "mod demo { \
    #[kernel] pub fn run(id: SV_DispatchThreadID) { \
        let value: Result<uint, uint> = Ok(1u32); let x = value.unwrap(); \
    } \
    pub fn helper(x: uint) -> uint { x } \
}";

#[test]
fn rejected_module_is_returned_beside_the_error_without_kernel_attributes() {
    let item: proc_macro2::TokenStream = REJECTED_MODULE.parse().unwrap();
    let items = output_items(crate::gpu_impl(proc_macro2::TokenStream::new(), item));
    assert_leading_compile_error(&items, Some(Code::UnwrapPanics));
    let module = recovered_module(&items);
    assert_eq!(module.ident, "demo");
    let content = &module.content.as_ref().unwrap().1;

    // The prelude import comes first, exactly as in a successful expansion.
    let expected: syn::Item = syn::parse_quote!(
        use ::gust::prelude::*;
    );
    assert_eq!(content[0], expected);
    // The user's functions are all still there, and none keeps #[kernel].
    let functions: Vec<&syn::ItemFn> = content
        .iter()
        .filter_map(|item| match item {
            syn::Item::Fn(function) => Some(function),
            _ => None,
        })
        .collect();
    let names: Vec<String> = functions.iter().map(|f| f.sig.ident.to_string()).collect();
    // The kernel gets the success path's private shadow name; other functions are untouched.
    assert_eq!(names, ["__gpu_typecheck_run", "helper"]);
    assert!(matches!(functions[0].vis, syn::Visibility::Inherited));
    assert!(matches!(functions[1].vis, syn::Visibility::Public(_)));
    for function in functions {
        assert!(
            function
                .attrs
                .iter()
                .all(|attribute| !attribute.path().is_ident("kernel")),
            "{:?}",
            function.attrs
        );
    }
    // Warning noise from the unfinished module is silenced.
    let allow: syn::Attribute = syn::parse_quote! {
        #[allow(dead_code, unused_variables, unused_mut, unused_imports)]
    };
    assert_eq!(module.attrs, [allow]);
}

const REJECTED_MODULE_WITH_STRUCTS: &str = "mod demo { \
    pub struct Params { pub low: uint, pub high: uint } \
    #[derive(Clone)] pub struct Own { pub a: uint } \
    pub struct Wrapper<T> { pub inner: T } \
    pub struct Pair(pub uint, pub uint); \
    pub struct Nested { pub p: Params, pub xs: [uint; 4], pub v: Vec2 } \
    pub struct Heavy { pub values: Vec<uint> } \
    pub struct Holder { pub heavy: Heavy } \
    pub struct Mine { pub a: uint } \
    impl Clone for Mine { fn clone(&self) -> Self { Mine { a: self.a } } } \
    impl Copy for Mine {} \
    #[kernel] pub fn run(id: SV_DispatchThreadID) { \
        let value: Result<uint, uint> = Ok(1u32); let x = value.unwrap(); \
    } \
}";

/// Host code that needs `GpuPod` of a struct of a refused module must not add a rustc error beside the macro's
/// (the struct is fine): the recovery gives the struct the derives and the impl the expansion would have.
#[test]
fn rejected_module_keeps_the_pod_impls_of_its_structs() {
    let item: proc_macro2::TokenStream = REJECTED_MODULE_WITH_STRUCTS.parse().unwrap();
    let items = output_items(crate::gpu_impl(proc_macro2::TokenStream::new(), item));
    assert_leading_compile_error(&items, Some(Code::ManualCloneCopy));
    let content = &recovered_module(&items).content.as_ref().unwrap().1;
    let derived = |name: &str| -> Vec<String> {
        content
            .iter()
            .filter_map(|item| match item {
                syn::Item::Struct(item) if item.ident == name => Some(
                    item.attrs
                        .iter()
                        .map(|attribute| quote::ToTokens::to_token_stream(attribute).to_string())
                        .collect(),
                ),
                _ => None,
            })
            .next()
            .unwrap()
    };
    assert_eq!(
        derived("Params"),
        ["# [derive (Clone)]", "# [derive (Copy)]"]
    );
    // A derive the user wrote is a refusal of its own and is not written twice.
    assert_eq!(derived("Own"), ["# [derive (Clone)]", "# [derive (Copy)]"]);
    let impls: Vec<String> = content
        .iter()
        .filter_map(|item| match item {
            syn::Item::Impl(item)
                if item.trait_.as_ref().is_some_and(|(_, path, _)| {
                    path.segments
                        .last()
                        .is_some_and(|last| last.ident == "GpuPod")
                }) =>
            {
                Some(quote::ToTokens::to_token_stream(&*item.self_ty).to_string())
            }
            _ => None,
        })
        .collect();
    // No impl for a generic struct or a tuple struct, which the expansion gives none either, nor for a struct with a
    // field that is not known to be `Copy` (a derive would be an error of its own), nor for one that holds such a
    // struct. A struct that implements `Clone` and `Copy` by hand (refused, and handed back) gets no derive, only
    // the `GpuPod` stand-in; its own impls are the user's, and the stand-in is the only one added.
    assert_eq!(impls, ["Params", "Own", "Nested", "Mine"]);
    assert_eq!(derived("Nested").len(), 2);
    assert!(derived("Heavy").is_empty());
    assert!(derived("Holder").is_empty());
    assert!(derived("Mine").is_empty());
    assert!(derived("Wrapper").is_empty());
}

/// The attributes (as text) of the struct `name` of a recovered module.
fn struct_attributes(content: &[syn::Item], name: &str) -> Vec<String> {
    content
        .iter()
        .find_map(|item| match item {
            syn::Item::Struct(item) if item.ident == name => Some(
                item.attrs
                    .iter()
                    .map(|attribute| quote::ToTokens::to_token_stream(attribute).to_string())
                    .collect(),
            ),
            _ => None,
        })
        .unwrap()
}

/// The `GpuPod` impls of a recovered module: the self type and the attributes, as text.
fn pod_stand_ins(content: &[syn::Item]) -> Vec<(String, Vec<String>)> {
    content
        .iter()
        .filter_map(|item| match item {
            syn::Item::Impl(item)
                if item.trait_.as_ref().is_some_and(|(_, path, _)| {
                    path.segments
                        .last()
                        .is_some_and(|last| last.ident == "GpuPod")
                }) =>
            {
                Some((
                    quote::ToTokens::to_token_stream(&*item.self_ty).to_string(),
                    item.attrs
                        .iter()
                        .map(|attribute| quote::ToTokens::to_token_stream(attribute).to_string())
                        .collect(),
                ))
            }
            _ => None,
        })
        .collect()
}

const REFUSED_KERNEL: &str = "#[kernel] pub fn run(id: SV_DispatchThreadID) { \
    let value: Result<uint, uint> = Ok(1u32); let x = value.unwrap(); }";

/// A struct with a hand-written `Drop` impl cannot be `Copy` (E0184), so the recovery gives it no `Copy` derive and no
/// `GpuPod` stand-in, and a struct that holds it gets neither: the derive would add a second error.
#[test]
fn a_refused_module_gives_a_struct_with_a_drop_impl_no_copy_derive_and_no_stand_in() {
    let item: proc_macro2::TokenStream = format!(
        "mod demo {{ \
            pub struct Guard {{ pub a: uint }} \
            impl Drop for Guard {{ fn drop(&mut self) {{}} }} \
            pub struct Holds {{ pub guard: Guard }} \
            pub struct Plain {{ pub a: uint }} \
            {REFUSED_KERNEL} }}"
    )
    .parse()
    .unwrap();
    let items = output_items(crate::gpu_impl(proc_macro2::TokenStream::new(), item));
    assert_leading_compile_error(&items, None);
    let content = &recovered_module(&items).content.as_ref().unwrap().1;
    assert!(struct_attributes(content, "Guard").is_empty());
    assert!(struct_attributes(content, "Holds").is_empty());
    assert_eq!(
        struct_attributes(content, "Plain"),
        ["# [derive (Clone)]", "# [derive (Copy)]"]
    );
    let stand_ins: Vec<String> = pod_stand_ins(content)
        .into_iter()
        .map(|(target, _)| target)
        .collect();
    assert_eq!(stand_ins, ["Plain"]);
}

/// The `GpuPod` stand-in of a struct carries the struct's `cfg` conditions (a struct compiled out has no impl to
/// name it), and a derive inside a `cfg_attr` counts as the derive: no second one is added.
#[test]
fn the_stand_in_of_a_cfg_struct_carries_its_cfg_and_a_cfg_attr_derive_counts() {
    let item: proc_macro2::TokenStream = format!(
        "mod demo {{ \
            #[cfg(feature = \"extra\")] pub struct Gated {{ pub a: uint }} \
            #[cfg_attr(feature = \"extra\", derive(Clone, Copy))] pub struct Wrapped {{ pub a: uint }} \
            #[cfg_attr(unix, cfg(not(windows)))] pub struct Nested {{ pub a: uint }} \
            #[cfg_attr(unix, derive(Debug))] pub struct Other {{ pub a: uint }} \
            {REFUSED_KERNEL} }}"
    )
    .parse()
    .unwrap();
    let items = output_items(crate::gpu_impl(proc_macro2::TokenStream::new(), item));
    assert_leading_compile_error(&items, None);
    let content = &recovered_module(&items).content.as_ref().unwrap().1;
    // The derives stay on the struct, so they are as conditional as the struct is.
    assert_eq!(
        struct_attributes(content, "Gated"),
        [
            "# [cfg (feature = \"extra\")]",
            "# [derive (Clone)]",
            "# [derive (Copy)]"
        ]
    );
    // `Clone` and `Copy` are there already, under the `cfg_attr`.
    assert_eq!(
        struct_attributes(content, "Wrapped"),
        ["# [cfg_attr (feature = \"extra\" , derive (Clone , Copy))]"]
    );
    // A `cfg_attr` with another attribute does not count.
    assert_eq!(struct_attributes(content, "Other").len(), 3);
    let stand_ins = pod_stand_ins(content);
    let attributes_of = |name: &str| {
        stand_ins
            .iter()
            .find(|(target, _)| target == name)
            .unwrap_or_else(|| panic!("{name}: {stand_ins:?}"))
            .1
            .clone()
    };
    assert_eq!(attributes_of("Gated"), ["# [cfg (feature = \"extra\")]"]);
    assert!(attributes_of("Wrapped").is_empty());
    assert_eq!(
        attributes_of("Nested"),
        ["# [cfg_attr (unix , cfg (not (windows)))]"]
    );
    assert!(attributes_of("Other").is_empty());
}

/// When the arguments of `#[gpu_module(..)]` are refused as a whole, the recovered code names the facade as the
/// expansion would: a well-formed `crate = <path>` among them forwards the prelude import and the stand-ins to it, and
/// with none they keep `::gust::`.
#[test]
fn recovery_after_refused_arguments_uses_the_facade_path_the_expansion_would() {
    let module = "mod demo { pub struct Params { pub a: uint } }";
    let run = |attribute: &str| {
        let items = output_items(crate::gpu_impl(
            attribute.parse().unwrap(),
            module.parse().unwrap(),
        ));
        assert_leading_compile_error(&items, Some(Code::GpuArguments));
        recovered_module(&items).content.clone().unwrap().1
    };
    let content = run("route = 3, crate = ::inner::gust");
    let prelude: syn::Item = syn::parse_quote!(
        use ::inner::gust::prelude::*;
    );
    assert_eq!(content[0], prelude);
    let stand_in = quote::ToTokens::to_token_stream(content.last().unwrap()).to_string();
    assert!(
        stand_in.contains(":: inner :: gust :: GpuPod")
            && stand_in.contains(":: inner :: gust :: TypeLayout"),
        "{stand_in}"
    );
    let default_prelude: syn::Item = syn::parse_quote!(
        use ::gust::prelude::*;
    );
    assert_eq!(run("route = 3")[0], default_prelude);
    // A `crate` argument that is itself refused forwards nothing.
    assert_eq!(run("route = 3, crate = inner::gust")[0], default_prelude);
}

#[test]
fn recovery_strips_kernel_attributes_from_nested_modules_and_impls() {
    let item: proc_macro2::TokenStream = "mod demo { \
        mod inner { #[kernel] fn deep() {} } \
        struct S; impl S { #[kernel] fn method(&self) {} } \
        #[kernel] struct Marked { x: uint } #[kernel] const LIMIT: uint = 1; \
        #[kernel(workgroup_size(8, 1, 1))] fn run(id: SV_DispatchThreadID) { loop {} } \
    }"
    .parse()
    .unwrap();
    let items = output_items(crate::gpu_impl(proc_macro2::TokenStream::new(), item));
    assert_leading_compile_error(&items, None);
    let text = quote::ToTokens::to_token_stream(recovered_module(&items)).to_string();
    assert!(!text.contains("kernel"), "{text}");
    for name in ["deep", "method", "__gpu_typecheck_run"] {
        assert!(text.contains(&format!("fn {name}")), "{name}: {text}");
    }
    assert!(text.contains("struct Marked"), "{text}");
    assert!(text.contains("const LIMIT"), "{text}");
}

#[test]
fn recovery_keeps_the_users_module_attributes_and_visibility() {
    let item: proc_macro2::TokenStream = "#[doc = \"mine\"] pub(crate) mod demo { \
        #[kernel] fn run(id: SV_DispatchThreadID) { let value: u64 = 1; } \
    }"
    .parse()
    .unwrap();
    let items = output_items(crate::gpu_impl(proc_macro2::TokenStream::new(), item));
    assert_leading_compile_error(&items, None);
    let module = recovered_module(&items);
    let doc: syn::Attribute = syn::parse_quote!(#[doc = "mine"]);
    let allow: syn::Attribute = syn::parse_quote! {
        #[allow(dead_code, unused_variables, unused_mut, unused_imports)]
    };
    assert_eq!(module.attrs, [doc, allow]);
    let visibility: syn::Visibility = syn::parse_quote!(pub(crate));
    assert_eq!(module.vis, visibility);
}

#[test]
fn module_without_inline_content_gets_the_error_alone() {
    // `mod m;` would make rustc look for a file; nothing may be re-emitted.
    for (attribute, code) in [("", Code::InlineModuleRequired), ("x", Code::GpuArguments)] {
        let item: proc_macro2::TokenStream = "mod m;".parse().unwrap();
        let items = output_items(crate::gpu_impl(attribute.parse().unwrap(), item));
        assert_eq!(items.len(), 1, "{items:?}");
        assert_leading_compile_error(&items, Some(code));
    }
}

#[test]
fn attribute_arguments_error_keeps_the_module() {
    let item: proc_macro2::TokenStream = "mod m {}".parse().unwrap();
    let items = output_items(crate::gpu_impl("x".parse().unwrap(), item));
    assert_leading_compile_error(&items, Some(Code::GpuArguments));
    let module = recovered_module(&items);
    assert_eq!(module.ident, "m");
    let expected: syn::Item = syn::parse_quote!(
        use ::gust::prelude::*;
    );
    assert_eq!(module.content.as_ref().unwrap().1, [expected]);
}

#[test]
fn non_module_item_is_returned_unchanged_beside_the_error() {
    let item: proc_macro2::TokenStream = "struct S;".parse().unwrap();
    let items = output_items(crate::gpu_impl(proc_macro2::TokenStream::new(), item));
    assert_eq!(items.len(), 2);
    assert_leading_compile_error(&items, Some(Code::ItemNotModule));
    let expected: syn::Item = syn::parse_quote!(
        struct S;
    );
    assert_eq!(items[1], expected);
}

#[test]
fn unparsable_item_tokens_are_returned_verbatim_after_the_error() {
    // Valid tokens, but not an item: the raw tokens must follow the error untouched.
    let item: proc_macro2::TokenStream = "mod m { fn ( ) } #[kernel] 7".parse().unwrap();
    let output = crate::gpu_impl(proc_macro2::TokenStream::new(), item.clone()).to_string();
    let item = item.to_string();
    assert!(output.starts_with(":: core :: compile_error !"), "{output}");
    assert_rendered_code(&output, Code::ItemNotModule);
    assert!(output.ends_with(&item), "{output}");
}

#[test]
fn accepted_module_is_identical_to_the_expansion_and_has_no_error() {
    let source = "mod demo { \
        #[kernel] fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<uint>) { \
            out[id.x] = id.x; \
        } \
    }";
    let item: proc_macro2::TokenStream = source.parse().unwrap();
    let module: syn::ItemMod = crate::diagnostics::testing::parse_str(source).unwrap();
    let expected = crate::expand::expand(module).unwrap().to_string();
    let actual = crate::gpu_impl(proc_macro2::TokenStream::new(), item).to_string();
    assert!(!actual.contains("compile_error"), "{actual}");
    assert_eq!(actual, expected);
}
