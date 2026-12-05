//! Shared modules (m14.g1inc, step 2a; provisional, D344): the options `lib` and `include(<path>)`, the callback a
//! `lib` module leaves, the call an importer expands to, and the codes of this step, GUST-E0771 and GUST-E0772.

use proc_macro2::{LineColumn, TokenStream};

use crate::{
    diagnostics::{
        Code,
        testing::{assert_code, assert_rendered_code, parse_str},
    },
    expand::{
        Profile,
        routing::{self, Request},
    },
    gpu_impl, include,
};

fn attribute(arguments: &str) -> syn::Result<routing::Attribute> {
    routing::parse_attribute(arguments.parse::<TokenStream>().expect("tokens"))
}

fn no_variables(_: &str) -> Option<String> {
    None
}

const LIB: &str = "pub mod common { pub fn double(v: f32) -> f32 { v * 2.0 } }";

/// The text of a token stream with its spaces as `quote` writes them, so that `contains` is not about layout.
fn text(tokens: &TokenStream) -> String {
    tokens.to_string()
}

#[test]
fn lib_and_include_parse() {
    let lib = attribute("lib").unwrap();
    assert!(lib.lib.is_some() && lib.include.is_none());
    let include = attribute("include(crate::shared::common)").unwrap();
    let path = include.include.expect("a path");
    assert_eq!(
        quote::quote!(#path).to_string(),
        "crate :: shared :: common"
    );
    // The importer's own options still parse beside it.
    let both = attribute("include(crate::common), route = \"physics\"").unwrap();
    assert!(both.include.is_some() && both.tag.is_some());
    let own = attribute("route = \"physics\"").unwrap();
    assert!(own.lib.is_none() && own.include.is_none());
}

#[test]
fn the_sharing_options_that_are_not_allowed_are_e0771() {
    for arguments in [
        "lib, lib",
        "lib, include(crate::a::b)",
        "include(crate::a::b), lib",
        "lib, route = \"x\"",
        "include(crate::a::b), include(crate::a::c)",
        "include(a::b)",
        "include(::a::b)",
        "include(crate)",
        "include()",
        "include(other_crate::shared::common)",
        // From the crate root only: a `self::` or `super::` path would be read in two places, one level apart.
        "include(self::common)",
        "include(super::common)",
        "include(super::super::common)",
    ] {
        let error = attribute(arguments)
            .err()
            .unwrap_or_else(|| panic!("`{arguments}` is accepted"));
        assert_code(&error, Code::IncludeUse);
    }
}

#[test]
fn a_super_path_is_refused_whatever_follows_it() {
    let error = attribute("include(super::shared::common)")
        .err()
        .expect("a `super::` path is refused in this stage");
    assert_code(&error, Code::IncludeUse);
    assert!(error.to_string().contains("starts with `crate`"), "{error}");
}

#[test]
fn a_sharing_option_on_a_function_is_e0771() {
    let tokens = gpu_impl(
        "lib".parse().unwrap(),
        "fn f(x: f32) -> f32 { x }".parse().unwrap(),
    );
    assert_rendered_code(&text(&tokens), Code::IncludeUse);
}

#[test]
fn a_kernel_in_a_lib_module_is_e0772_and_the_callback_is_the_refused_one() {
    let module = "pub mod common { #[kernel(workgroup_size(64, 1, 1))] pub fn run(id: SV_DispatchThreadID, \
                  mut out: RWStructuredBuffer<float>) { let i = id.x; if i < out.len() { out[i] = 1.0; } } }";
    let tokens = text(&gpu_impl("lib".parse().unwrap(), module.parse().unwrap()));
    assert_rendered_code(&tokens, Code::LibKernel);
    assert!(
        tokens.contains("macro_rules ! __gust_lib_common"),
        "{tokens}"
    );
    assert!(tokens.contains("__gust_refused !"), "{tokens}");
    assert!(!tokens.contains("__gust_import !"), "{tokens}");
}

#[test]
fn a_variant_in_a_lib_module_is_e0772() {
    let module = "pub mod common { #[variant(vulkan)] pub fn run(v: f32) -> f32 { v } }";
    let tokens = text(&gpu_impl("lib".parse().unwrap(), module.parse().unwrap()));
    assert_rendered_code(&tokens, Code::LibKernel);
}

/// A generic kernel with `instances(..)` in a lib is refused as any kernel is, before the instance list is looked at
/// (the importer's `count` of shared items never meets an instance).
#[test]
fn a_generic_kernel_with_instances_in_a_lib_module_is_e0772() {
    let module = "pub mod common { \
                  pub trait Key { fn key(&self) -> u32; } \
                  pub struct KeyA { pub ty: u32 } \
                  impl Key for KeyA { fn key(&self) -> u32 { self.ty } } \
                  #[kernel(workgroup_size(64, 1, 1), instances(place_a(K = KeyA)))] \
                  pub fn place<K: Key + Copy>(id: SV_DispatchThreadID, rows: StructuredBuffer<K>, \
                  mut out: RWStructuredBuffer<u32>) { let i = id.x; if i < rows.len() { out[i] = 1u32; } } }";
    let tokens = text(&gpu_impl("lib".parse().unwrap(), module.parse().unwrap()));
    assert_rendered_code(&tokens, Code::LibKernel);
    assert!(tokens.contains("__gust_refused !"), "{tokens}");
    assert!(!tokens.contains("__gust_import !"), "{tokens}");
}

/// `lib` counts at the start of an argument only: a path that holds the word is not a `lib` module.
#[test]
fn names_lib_counts_the_word_at_the_start_of_an_argument_only() {
    let names = |arguments: &str| routing::names_lib(&arguments.parse::<TokenStream>().unwrap());
    assert!(names("lib"));
    assert!(names("lib, route = \"x\""));
    assert!(names("route = \"x\", lib"));
    assert!(names("crate = ::gust, lib, bogus"));
    assert!(!names("crate = ::lib::gust, bogus"));
    assert!(!names("crate = ::inner::lib"));
    assert!(!names("route = \"lib\", bogus"));
    assert!(!names(""));
    // A module whose bad arguments only hold the word in a path leaves no callback.
    let tokens = text(&gpu_impl(
        "crate = ::lib::gust, bogus".parse().unwrap(),
        LIB.parse().unwrap(),
    ));
    assert!(!tokens.contains("__gust_lib_common"), "{tokens}");
}

/// A `#[gpu_fn(lib, ..)]` function gets the words of a function, not those of a module's option combination.
#[test]
fn a_function_that_names_lib_with_other_options_gets_the_function_message() {
    let tokens = gpu_impl(
        "lib, route = \"x\"".parse().unwrap(),
        "fn f(x: f32) -> f32 { x }".parse().unwrap(),
    );
    let tokens = text(&tokens);
    assert_rendered_code(&tokens, Code::IncludeUse);
    assert!(tokens.contains("not on a `#[gpu_fn]` function"), "{tokens}");
    assert!(!tokens.contains("no kernel to route"), "{tokens}");
}

#[test]
fn a_map_function_in_a_lib_or_an_importer_is_e0771() {
    let in_lib = "pub mod common { #[gpu_fn] pub fn twice(x: f32) -> f32 { x * 2.0 } }";
    let tokens = text(&gpu_impl("lib".parse().unwrap(), in_lib.parse().unwrap()));
    assert_rendered_code(&tokens, Code::IncludeUse);
    assert!(tokens.contains("__gust_refused !"), "{tokens}");
    let in_importer = "pub mod update { #[gpu_fn] pub fn twice(x: f32) -> f32 { x * 2.0 } }";
    let tokens = text(&gpu_impl(
        "include(crate::shared::common)".parse().unwrap(),
        in_importer.parse().unwrap(),
    ));
    assert_rendered_code(&tokens, Code::IncludeUse);
    // The importer goes back beside the import, so the error is not followed by a missing-name error.
    assert!(
        tokens.contains("use crate :: shared :: common :: *"),
        "{tokens}"
    );
}

#[test]
fn a_lib_refused_at_attribute_level_still_leaves_the_refused_callback() {
    for arguments in [
        "lib, route = \"x\"",
        "lib, lib",
        "lib, include(crate::a::b)",
    ] {
        let tokens = text(&gpu_impl(arguments.parse().unwrap(), LIB.parse().unwrap()));
        assert_rendered_code(&tokens, Code::IncludeUse);
        assert!(
            tokens.contains("macro_rules ! __gust_lib_common"),
            "{arguments}: {tokens}"
        );
        assert!(tokens.contains("__gust_refused !"), "{arguments}: {tokens}");
    }
    // Arguments that do not name `lib` leave no callback.
    let tokens = text(&gpu_impl("debug".parse().unwrap(), LIB.parse().unwrap()));
    assert!(!tokens.contains("__gust_lib_common"), "{tokens}");
}

#[test]
fn a_lib_module_leaves_the_callback_next_to_its_expansion() {
    let module: syn::Item = parse_str(LIB).unwrap();
    let item: TokenStream = LIB.parse().unwrap();
    let request = Request {
        tag: None,
        variables: &no_variables,
    };
    let text = text(&include::lib(Ok(module), &item, Profile::Other, &request));
    assert!(text.contains("macro_rules ! __gust_lib_common"), "{text}");
    assert!(text.contains("__gust_import !"), "{text}");
    assert!(text.contains("pub (crate) use __gust_lib_common"), "{text}");
    assert!(text.contains("pub fn double"), "{text}");
}

#[test]
fn a_refused_lib_module_leaves_a_callback_that_adds_no_error() {
    let source = "pub mod common { pub fn bad(v: f32) -> f32 { loop {} } }";
    let module: syn::Item = parse_str(source).unwrap();
    let item: TokenStream = source.parse().unwrap();
    let request = Request {
        tag: None,
        variables: &no_variables,
    };
    let text = text(&include::lib(Ok(module), &item, Profile::Other, &request));
    assert!(text.contains("compile_error"), "{text}");
    assert!(text.contains("__gust_refused !"), "{text}");
}

#[test]
fn the_refused_callback_returns_the_importer_beside_its_import() {
    let input = "(crate::shared::common) [] pub mod update { \
                 #[kernel(workgroup_size(64, 1, 1))] pub fn run(id: SV_DispatchThreadID, \
                 mut out: RWStructuredBuffer<float>) { let i = id.x; if i < out.len() { out[i] = 1.0; } } }";
    let text = text(&include::refused(input.parse().unwrap()));
    assert!(
        text.contains("use crate :: shared :: common :: *"),
        "{text}"
    );
    assert!(text.contains("pub mod update"), "{text}");
    // The kernel is stripped of its attribute (rustc would call it an unknown one) and adds no error of its own.
    assert!(!text.contains("# [kernel"), "{text}");
    assert!(!text.contains("compile_error"), "{text}");
}

#[test]
fn an_importer_calls_the_callback_of_the_lib_with_its_own_options() {
    let importer = "pub mod update { }";
    let module: syn::Item = parse_str(importer).unwrap();
    let item: TokenStream = importer.parse().unwrap();
    let path: syn::Path = parse_str("crate::shared::common").unwrap();
    let text = text(&include::include(Ok(module), &item, &path, None, None));
    assert!(
        text.starts_with("crate :: shared :: __gust_lib_common !"),
        "{text}"
    );
    assert!(text.contains("(crate :: shared :: common)"), "{text}");
    assert!(text.contains("pub mod update"), "{text}");
}

const KERNEL: &str = "#[kernel(workgroup_size(64, 1, 1))] pub fn run(id: SV_DispatchThreadID, \
                      mut out: RWStructuredBuffer<float>) { let i = id.x; if i < out.len() { out[i] = double(out[i]); } }";

#[test]
fn the_import_expands_the_shared_items_with_the_importer() {
    let input = format!(
        "(crate::shared::common) [] {{ pub fn double(v: f32) -> f32 {{ v * 2.0 }} }} pub mod update {{ {KERNEL} }}"
    );
    let text = text(&include::import(input.parse().unwrap(), Profile::Other));
    // The importer imports the shared items for Rust and does not repeat them.
    assert!(
        text.contains("use crate :: shared :: common :: *"),
        "{text}"
    );
    assert!(!text.contains("pub fn double"), "{text}");
    // The Slang has the shared helper.
    assert!(text.contains("float double(float v)"), "{text}");
}

/// The importer's own struct and helper stay in the module, and the shared items (any number of them) are the ones
/// dropped: `count` keeps the right items.
#[test]
fn an_importer_keeps_its_own_items_and_drops_exactly_the_shared_ones() {
    let shared = "pub const SCALE: f32 = 2.0; \
                  pub fn double(v: f32) -> f32 { v * SCALE } \
                  pub fn halve(v: f32) -> f32 { v * 0.5 }";
    let own = "#[derive(Debug, PartialEq)] pub struct Own { pub a: f32, pub b: f32 } \
               pub fn triple(v: f32) -> f32 { v * 3.0 } \
               #[kernel(workgroup_size(64, 1, 1))] pub fn run(id: SV_DispatchThreadID, \
               mut out: RWStructuredBuffer<float>) { let i = id.x; if i < out.len() { out[i] = triple(double(halve(out[i]))); } }";
    let input = format!("(crate::shared::common) [] {{ {shared} }} pub mod update {{ {own} }}");
    let text = text(&include::import(input.parse().unwrap(), Profile::Other));
    assert!(!text.contains("compile_error"), "{text}");
    // Dropped: the three shared items.
    for name in ["pub const SCALE", "pub fn double", "pub fn halve"] {
        assert!(!text.contains(name), "`{name}` is repeated: {text}");
    }
    // Kept: the importer's struct and helper, and its kernel's module.
    for name in ["struct Own", "pub fn triple", "pub mod update"] {
        assert!(text.contains(name), "`{name}` is gone: {text}");
    }
    // All of them are in the Slang.
    for name in ["float double(", "float halve(", "float triple("] {
        assert!(text.contains(name), "`{name}` is not in the Slang: {text}");
    }
}

/// Hygiene: the statements GUST builds for a closure in an importer's kernel do not break against the shared items.
#[test]
fn a_closure_in_an_importer_expands() {
    let kernel = "#[kernel(workgroup_size(64, 1, 1))] pub fn run(id: SV_DispatchThreadID, \
                  mut out: RWStructuredBuffer<float>) { let i = id.x; \
                  let scale = |a: f32, b: f32| -> f32 { a * b }; \
                  if i < out.len() { out[i] = scale(double(out[i]), 3.0); } }";
    let input = format!(
        "(crate::shared::common) [] {{ pub fn double(v: f32) -> f32 {{ v * 2.0 }} }} pub mod update {{ {kernel} }}"
    );
    let text = text(&include::import(input.parse().unwrap(), Profile::Other));
    assert!(!text.contains("compile_error"), "{text}");
    assert!(text.contains("float double("), "{text}");
}

/// A shared file that cannot be parsed leaves the importer's own module beside the error, not the callback's input.
#[test]
fn an_input_that_does_not_parse_leaves_a_module_not_the_raw_input() {
    let input = "(crate::shared::common) [] { pub fn double } pub mod update { pub fn run() {} }";
    let text = text(&include::import(input.parse().unwrap(), Profile::Other));
    assert_rendered_code(&text, Code::IncludeUse);
    assert!(text.contains("pub mod update"), "{text}");
    assert!(
        text.contains("use crate :: shared :: common :: *"),
        "{text}"
    );
    assert!(!text.contains("pub fn double"), "{text}");
}

/// The place of a span that GUST builds (`Span::call_site()`) is told from a place in the importer's own text.
#[test]
fn the_call_site_place_is_told_from_a_true_line() {
    let at = |line, column| LineColumn { line, column };
    let call = ("crates/x/src/shared.rs", at(6, 0));
    // The same file and the same start: the call site.
    assert!(crate::slang::same_place(call, call));
    // The importer's own text, in another file, is not.
    assert!(!crate::slang::same_place(
        ("crates/x/src/update.rs", at(6, 0)),
        call
    ));
    // A line of the shared file other than the attribute's is not.
    assert!(!crate::slang::same_place(
        ("crates/x/src/shared.rs", at(9, 4)),
        call
    ));
}
