//! Generic kernels by declared instances (m14.g1, GUST-E0128): the instance list, the refusals, the lowering to ordinary
//! kernels, the golden byte identity with the kernels written by hand, and what each instance has of its own (handle,
//! entry point, artifact key, record) while the generic kernel has none.

use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};

use proc_macro2::TokenStream;
use quote::ToTokens;

use super::{Lowered, attribution, lower, name_the_instance};
use crate::{
    diagnostics::{
        Code,
        testing::{assert_code, assert_code_for, parse_str},
    },
    expand::{Environment, Profile, content_key, expand_in, kernel_options},
    regression_tests::assert_golden,
    slang::emit_kernel,
    validate::validate_module,
};

const FIXTURE: &str = include_str!("../../../../tests/fixtures/generic_kernel.rs");
const GOLDEN: &str = include_str!("../../../../tests/fixtures/generic_kernel.slang");

/// The trait and the two pools every module of these tests has.
const PRELUDE: &str = "
    pub trait Key {
        fn live(&self) -> bool;
        fn key(&self) -> u32;
    }
    pub struct KeyA { pub hp: u32, pub ty: u32 }
    pub struct KeyB { pub state: u32, pub ty: u32, pub grp: u32 }
    impl Key for KeyA {
        fn live(&self) -> bool { self.hp != 0u32 }
        fn key(&self) -> u32 { self.ty }
    }
    impl Key for KeyB {
        fn live(&self) -> bool { self.state != 0u32 }
        fn key(&self) -> u32 { self.ty * 16u32 + (self.grp & 15u32) }
    }";

const BODY: &str = "{
        let i = id.x;
        if i < rows.len() {
            let row: K = rows[i];
            if row.live() { keys[i] = row.key(); } else { keys[i] = 4294967295u32; }
        }
    }";

const PARAMETERS: &str =
    "id: SV_DispatchThreadID, rows: StructuredBuffer<K>, mut keys: RWStructuredBuffer<u32>";

/// A module of the prelude and `rest`.
fn module_with(rest: &str) -> String {
    format!("mod m {{ {PRELUDE} {rest} }}")
}

/// The generic kernel `place` with the attribute list `attribute` (inside `#[kernel(..)]`) and the generics `generics`.
fn generic_kernel(attribute: &str, generics: &str) -> String {
    format!("#[kernel({attribute})] pub fn place{generics}({PARAMETERS}) {BODY}")
}

const GOOD_LIST: &str = "workgroup_size(64, 1, 1), instances(place_a(K = KeyA), place_b(K = KeyB))";
const BOUNDS: &str = "<K: Key + Copy>";

fn good() -> String {
    module_with(&generic_kernel(GOOD_LIST, BOUNDS))
}

fn lowered(source: &str) -> syn::Result<Lowered> {
    lower(parse_str(source).unwrap())
}

fn rejected(source: &str) -> syn::Error {
    match lowered(source) {
        Ok(_) => panic!("accepted: {source}"),
        Err(error) => error,
    }
}

fn assert_instance_error(source: &str) {
    assert_code_for(&rejected(source), Code::InstanceList, source);
}

fn with_list(list: &str) -> String {
    module_with(&generic_kernel(
        &format!("workgroup_size(64, 1, 1), {list}"),
        BOUNDS,
    ))
}

fn names_of_functions(module: &syn::ItemMod) -> Vec<String> {
    module
        .content
        .as_ref()
        .unwrap()
        .1
        .iter()
        .filter_map(|item| match item {
            syn::Item::Fn(function) => Some(function.sig.ident.to_string()),
            _ => None,
        })
        .collect()
}

#[test]
fn a_generic_kernel_becomes_one_kernel_per_instance_in_its_place() {
    let made = lowered(&good()).unwrap();
    assert_eq!(names_of_functions(&made.module), ["place_a", "place_b"]);
    assert_eq!(made.instances.len(), 2);
    assert_eq!(made.instances[0].name, "place_a");
    assert_eq!(made.instances[0].generic, "place");
    assert_eq!(
        made.instances[1].types,
        [("K".to_owned(), "KeyB".to_owned())]
    );
    // An instance is an ordinary kernel with no generics, the options of the list and the type in place of `K`.
    let first = made
        .module
        .content
        .as_ref()
        .unwrap()
        .1
        .iter()
        .find_map(|item| match item {
            syn::Item::Fn(function) if function.sig.ident == "place_a" => Some(function),
            _ => None,
        })
        .unwrap();
    assert!(first.sig.generics.params.is_empty());
    assert_eq!(
        kernel_options(first).unwrap().unwrap().workgroup_size,
        [64, 1, 1]
    );
    let text = first.to_token_stream().to_string();
    assert!(text.contains("StructuredBuffer < KeyA >"), "{text}");
    assert!(text.contains("let row : KeyA"), "{text}");
    assert!(!text.contains(" K "), "{text}");
}

#[test]
fn a_module_without_a_generic_kernel_comes_back_untouched() {
    let source = module_with(
        "#[kernel(workgroup_size(64, 1, 1))] pub fn plain(id: SV_DispatchThreadID, keys: StructuredBuffer<u32>, mut out: RWStructuredBuffer<u32>) { if id.x < out.len() { out[id.x] = keys[id.x]; } }",
    );
    let made = lowered(&source).unwrap();
    assert!(made.kept.is_empty());
    assert!(made.instances.is_empty());
    let before: syn::ItemMod = parse_str(&source).unwrap();
    assert_eq!(
        before.to_token_stream().to_string(),
        made.module.to_token_stream().to_string()
    );
}

#[test]
fn the_generic_original_is_kept_for_rustc_and_each_instance_is_proven() {
    let made = lowered(&good()).unwrap();
    let kept = made.kept.to_string();
    assert!(
        kept.contains("fn __gpu_typecheck_place < K : Key + Copy >"),
        "{kept}"
    );
    // Private, and without the kernel attribute.
    assert!(!kept.contains("pub fn"), "{kept}");
    assert!(!kept.contains("kernel"), "{kept}");
    assert!(kept.contains("__gpu_typecheck_place :: < KeyA >"), "{kept}");
    assert!(kept.contains("__gpu_typecheck_place :: < KeyB >"), "{kept}");
}

// ---- E0128: the list ----

#[test]
fn a_generic_kernel_without_a_list_is_refused() {
    assert_instance_error(&module_with(&generic_kernel(
        "workgroup_size(64, 1, 1)",
        BOUNDS,
    )));
}

#[test]
fn a_list_on_a_kernel_without_a_type_parameter_is_refused() {
    assert_instance_error(&module_with(
        "#[kernel(workgroup_size(64, 1, 1), instances(a(K = KeyA)))] pub fn plain(id: SV_DispatchThreadID, keys: StructuredBuffer<u32>) { let i = id.x; }",
    ));
}

#[test]
fn an_empty_list_and_an_entry_without_a_type_map_are_refused() {
    assert_instance_error(&with_list("instances()"));
    assert_instance_error(&with_list("instances(place_a)"));
}

#[test]
fn an_instance_name_may_not_repeat_or_take_the_name_of_an_item() {
    for list in [
        "instances(a(K = KeyA), a(K = KeyB))",
        "instances(place(K = KeyA))",
        "instances(KeyA(K = KeyB))",
        "instances(Key(K = KeyB))",
    ] {
        assert_instance_error(&with_list(list));
    }
    let source = module_with(&format!(
        "pub fn helper(x: u32) -> u32 {{ x }} {}",
        generic_kernel(
            "workgroup_size(64, 1, 1), instances(helper(K = KeyA))",
            BOUNDS
        )
    ));
    assert_instance_error(&source);
}

#[test]
fn two_generic_kernels_may_not_make_the_same_instance_name() {
    let second = generic_kernel("workgroup_size(64, 1, 1), instances(a(K = KeyB))", BOUNDS)
        .replacen("fn place", "fn other", 1);
    let source = module_with(&format!(
        "{} {second}",
        generic_kernel("workgroup_size(64, 1, 1), instances(a(K = KeyA))", BOUNDS)
    ));
    assert_instance_error(&source);
}

#[test]
fn the_type_map_names_each_parameter_once_and_only_declared_ones() {
    for list in [
        "instances(a(L = KeyA))",
        "instances(a())",
        "instances(a(K = KeyA, K = KeyB))",
    ] {
        assert_instance_error(&with_list(list));
    }
}

#[test]
fn a_type_that_is_not_the_plain_name_of_a_struct_of_the_module_is_refused() {
    for ty in [
        "u32",
        "f32",
        "Unknown",
        "super::KeyA",
        "(KeyA, KeyB)",
        "[KeyA; 2]",
        "&KeyA",
        "Option<KeyA>",
    ] {
        assert_instance_error(&with_list(&format!("instances(a(K = {ty}))")));
    }
}

#[test]
fn a_generic_kernel_has_no_variants_and_no_requires_yet() {
    let variant = "#[variant(of = place, requires(subgroups))] pub fn place_sg(id: SV_DispatchThreadID, rows: StructuredBuffer<KeyA>, mut keys: RWStructuredBuffer<u32>) { let i = id.x; }";
    assert_instance_error(&module_with(&format!(
        "{} {variant}",
        generic_kernel(GOOD_LIST, BOUNDS)
    )));
    assert_instance_error(&module_with(&generic_kernel(
        "workgroup_size(64, 1, 1), requires(subgroups), instances(a(K = KeyA))",
        BOUNDS,
    )));
}

#[test]
fn a_variant_of_an_instance_is_refused_like_a_variant_of_the_generic_kernel() {
    let variant = "#[variant(of = place_a, requires(subgroups))] pub fn place_sg(id: SV_DispatchThreadID, rows: StructuredBuffer<KeyA>, mut keys: RWStructuredBuffer<u32>) { let i = id.x; }";
    let source = module_with(&format!("{} {variant}", generic_kernel(GOOD_LIST, BOUNDS)));
    let error = rejected(&source);
    assert_code_for(&error, Code::InstanceList, &source);
    assert!(
        error
            .to_string()
            .contains("an instance of a generic kernel"),
        "{error}"
    );
}

#[test]
fn a_duplicate_instances_option_is_refused() {
    assert_instance_error(&module_with(&generic_kernel(
        "workgroup_size(64, 1, 1), instances(a(K = KeyA)), instances(b(K = KeyB))",
        BOUNDS,
    )));
}

// ---- the positions of the type parameter and the bounds ----

#[test]
fn a_type_parameter_is_the_bare_element_of_a_buffer_and_nothing_else() {
    for parameters in [
        "id: SV_DispatchThreadID, rows: StructuredBuffer<[K; 2]>",
        "id: SV_DispatchThreadID, rows: StructuredBuffer<(K, u32)>",
        "id: SV_DispatchThreadID, rows: StructuredBuffer<Option<K>>",
        "id: SV_DispatchThreadID, rows: StructuredBuffer<&K>",
        "id: SV_DispatchThreadID, rows: StructuredBuffer<u32>, extra: Uniform<K>",
    ] {
        let source = module_with(&format!(
            "#[kernel(workgroup_size(64, 1, 1), instances(a(K = KeyA)))] pub fn place<K: Key + Copy>({parameters}) {{ let i = id.x; }}"
        ));
        assert_code_for(&rejected(&source), Code::ExternOrGenericFunction, &source);
    }
}

#[test]
fn a_path_through_the_type_parameter_a_struct_form_and_a_pattern_are_refused() {
    for body in [
        "let k = K::default();",
        "let r = K { hp: 1u32, ty: 2u32 };",
        "let K { hp, ty } = rows[i];",
    ] {
        let source = module_with(&format!(
            "#[kernel(workgroup_size(64, 1, 1), instances(a(K = KeyA)))] pub fn place<K: Key + Copy>({PARAMETERS}) {{ let i = id.x; {body} }}"
        ));
        assert_code_for(&rejected(&source), Code::ExternOrGenericFunction, &source);
    }
}

/// A generic kernel `place` with the options `attribute`, the generics `generics`, the parameters `parameters` and the
/// body `body` (a block).
fn kernel_of(attribute: &str, generics: &str, parameters: &str, body: &str) -> String {
    format!("#[kernel({attribute})] pub fn place{generics}({parameters}) {body}")
}

const ONE_INSTANCE: &str = "workgroup_size(64, 1, 1), instances(a(K = KeyA))";

#[test]
fn a_type_parameter_named_like_an_item_of_the_module_is_refused() {
    // A trait, a struct, a helper, the kernel itself and a `const`: each would be read two ways in the function.
    for name in ["Key", "KeyA", "helper", "place", "LIMIT"] {
        let source = module_with(&format!(
            "pub const LIMIT: u32 = 4096; pub fn helper(x: u32) -> u32 {{ x }} {}",
            kernel_of(
                &format!("workgroup_size(64, 1, 1), instances(a({name} = KeyA))"),
                &format!("<{name}: Key + Copy>"),
                &PARAMETERS.replace("StructuredBuffer<K>", &format!("StructuredBuffer<{name}>")),
                &BODY.replace("let row: K", &format!("let row: {name}")),
            )
        ));
        assert_code_for(&rejected(&source), Code::MethodNameClash, &source);
    }
}

#[test]
fn a_type_parameter_with_no_trait_bound_is_refused() {
    for generics in ["<K>", "<K: Copy>"] {
        let source = module_with(&generic_kernel(ONE_INSTANCE, generics));
        assert_code_for(&rejected(&source), Code::StdTraitBound, &source);
    }
}

#[test]
fn a_macro_a_closure_an_associated_type_and_a_pattern_that_name_the_parameter_are_refused() {
    for body in [
        "{ let i = id.x; assert!(core::mem::size_of::<K>() > 0usize); }",
        "{ let i = id.x; debug_assert!(i < 4u32, \"{}\", core::any::type_name::<K>()); }",
        "{ let i = id.x; let f = |value: K| value; }",
        "{ let i = id.x; let x: K::Item = rows[i]; }",
        "{ let i = id.x; let K(first) = rows[i]; }",
    ] {
        let source = module_with(&kernel_of(ONE_INSTANCE, BOUNDS, PARAMETERS, body));
        assert_code_for(&rejected(&source), Code::ExternOrGenericFunction, &source);
    }
}

#[test]
fn a_bare_value_parameter_of_the_type_parameter_is_accepted_by_the_rewrite_and_judged_as_a_kernel_parameter()
 {
    // `k: K` is a whole type, so the rewrite writes `k: KeyA`; what a kernel may take by value is the validator's rule.
    let source = module_with(&kernel_of(
        ONE_INSTANCE,
        BOUNDS,
        "id: SV_DispatchThreadID, k: K, mut keys: RWStructuredBuffer<u32>",
        "{ let i = id.x; keys[i] = k.key(); }",
    ));
    let made = lowered(&source).unwrap();
    let text = made.module.to_token_stream().to_string();
    assert!(text.contains("k : KeyA"), "{text}");
    assert!(!text.contains("k : K ,"), "{text}");
    // The validator accepts the instance, as it accepts the kernel written by hand; the emitter refuses both, with the
    // same code (a kernel entry point takes resources and the dispatch id only).
    validate_module(&made.module).unwrap();
    let error = expansion_error(&source);
    assert_code_for(&error, Code::EntryPointParameter, &source);
    let by_hand = module_with(
        "#[kernel(workgroup_size(64, 1, 1))] pub fn a(id: SV_DispatchThreadID, k: KeyA, mut keys: RWStructuredBuffer<u32>) { let i = id.x; keys[i] = k.key(); }",
    );
    let by_hand = expansion_error(&by_hand);
    assert_code_for(
        &by_hand,
        Code::EntryPointParameter,
        "the kernel written by hand",
    );
}

/// The error of the whole expansion of `source` (no crate directory, so nothing is exported).
fn expansion_error(source: &str) -> syn::Error {
    expand_in(
        parse_str(source).unwrap(),
        &Environment {
            manifest_dir: None,
            export_dir: None,
            package: Some("demo".to_owned()),
            reported_file: None,
        },
        Profile::Other,
    )
    .expect_err(source)
}

#[test]
fn an_element_write_of_the_type_parameter_is_lowered_and_emitted_per_instance() {
    let source = format!(
        "mod copy_pool {{ {PRELUDE} {} }}",
        kernel_of(
            "workgroup_size(64, 1, 1), instances(copy_a(K = KeyA), copy_b(K = KeyB))",
            BOUNDS,
            "id: SV_DispatchThreadID, rows: StructuredBuffer<K>, mut out: RWStructuredBuffer<K>",
            "{ let i = id.x; if i < rows.len() { let row: K = rows[i]; out[i] = row; } }",
        )
        .replace("fn place", "fn copy")
    );
    let made = lowered(&source).unwrap();
    validate_module(&made.module).unwrap();
    let text = made.module.to_token_stream().to_string();
    assert!(text.contains("RWStructuredBuffer < KeyA >"), "{text}");
    assert!(text.contains("RWStructuredBuffer < KeyB >"), "{text}");
    let slang = emit_every_kernel(&made.module);
    assert!(slang.contains("RWStructuredBuffer<KeyA> out"), "{slang}");
    assert!(slang.contains("RWStructuredBuffer<KeyB> out"), "{slang}");
    assert!(slang.contains("StructuredBuffer<KeyA> rows"), "{slang}");
    assert!(!slang.contains("<K>"), "{slang}");
}

#[test]
fn a_method_of_an_instance_type_named_like_an_inherent_method_is_refused() {
    // `key` is a method of `Key` for `KeyA`, and `KeyA` also has an inherent `key`: in Slang `row.key()` would reach
    // the inherent one, in the generic original the trait's (D170, the ruling's P3 condition).
    let source = module_with(&format!(
        "impl KeyA {{ pub fn key(&self) -> u32 {{ self.ty + 1u32 }} }} {}",
        generic_kernel(GOOD_LIST, BOUNDS)
    ));
    let error = expansion_error(&source);
    assert_code_for(&error, Code::MethodNameClash, &source);
    let text = error.to_string();
    assert!(
        text.contains("`key`") && text.contains("inherent"),
        "{text}"
    );
}

#[test]
fn two_traits_that_share_a_method_name_on_an_instance_type_are_refused() {
    let source = module_with(&format!(
        "pub trait Other {{ fn key(&self) -> u32; }} impl Other for KeyA {{ fn key(&self) -> u32 {{ self.hp }} }} {}",
        generic_kernel(GOOD_LIST, BOUNDS)
    ));
    let error = expansion_error(&source);
    assert_code_for(&error, Code::MethodNameClash, &source);
    let text = error.to_string();
    assert!(text.contains("`Key`") && text.contains("`Other`"), "{text}");
}

#[test]
fn a_bound_outside_the_traits_of_the_module_is_refused() {
    let source = module_with(&generic_kernel(
        "workgroup_size(64, 1, 1), instances(a(K = KeyA))",
        "<K: Key + core::fmt::Debug>",
    ));
    assert_code(&rejected(&source), Code::StdTraitBound);
}

#[test]
fn a_type_parameter_named_like_a_field_or_a_local_is_refused() {
    for name in ["hp", "row"] {
        let source = module_with(
            &generic_kernel(
                &format!("workgroup_size(64, 1, 1), instances(a({name} = KeyA))"),
                &format!("<{name}: Key + Copy>"),
            )
            .replace("StructuredBuffer<K>", &format!("StructuredBuffer<{name}>"))
            .replace("let row: K", &format!("let row: {name}")),
        );
        assert_code_for(&rejected(&source), Code::MethodNameClash, &source);
    }
}

// ---- the errors of the validator name the instance ----

#[test]
fn an_error_the_validator_finds_in_an_instance_names_the_instance() {
    // `Flagged` is fine as a struct, and the body of `place_f` reads a field it has no such thing as.
    let source = format!(
        "mod m {{ {PRELUDE}
            pub struct Flagged {{ pub on: u32, pub ty: u32 }}
            impl Key for Flagged {{ fn live(&self) -> bool {{ self.on != 0u32 }} fn key(&self) -> u32 {{ self.ty }} }}
            {} }}",
        generic_kernel(
            "workgroup_size(64, 1, 1), instances(place_a(K = KeyA), place_f(K = Flagged))",
            BOUNDS,
        )
    );
    let made = lowered(&source).unwrap();
    // Valid as written; the attribution is exercised with an error made for the instance `place_f`.
    validate_module(&made.module).unwrap();
    let mut module = made.module.clone();
    if let Some((_, items)) = module.content.as_mut() {
        for item in items.iter_mut() {
            if let syn::Item::Fn(function) = item
                && function.sig.ident == "place_f"
            {
                // A call of a function nothing declares: only this instance has it.
                function.block = syn::parse_quote!({
                    let i = id.x;
                    let z = nothing_declares_this(i);
                });
            }
        }
    }
    let error = validate_module(&module).expect_err("the edited instance is invalid");
    let named = name_the_instance(error, &module, &made.instances);
    let text = named.to_string();
    assert!(
        text.contains("in instance `place_f` of the generic kernel `place`: K = Flagged"),
        "{text}"
    );
    assert!(!text.contains("instance `place_a`"), "{text}");
    // An error with no instances to name comes back as it was.
    let plain = crate::diagnostics::error(
        Code::InstanceList,
        proc_macro2::Ident::new("x", proc_macro2::Span::call_site()),
        "x",
    );
    let text = plain.to_string();
    assert_eq!(
        name_the_instance(plain, &made.module, &[]).to_string(),
        text
    );
}

/// A module with the instances `place_a` and `place_f` and a plain kernel `broken`, which is invalid in every module that
/// holds it (a call nothing declares). The kernel `place_f` is then edited to be invalid on its own, with an error of
/// another message (a type outside the dialect).
fn broken_module() -> (syn::ItemMod, Vec<super::Instance>) {
    let source = format!(
        "mod m {{ {PRELUDE}
            pub struct Flagged {{ pub on: u32, pub ty: u32 }}
            impl Key for Flagged {{ fn live(&self) -> bool {{ self.on != 0u32 }} fn key(&self) -> u32 {{ self.ty }} }}
            {}
            #[kernel(workgroup_size(64, 1, 1))]
            pub fn broken(id: SV_DispatchThreadID, keys: StructuredBuffer<u32>) {{ let i = id.x; let z = other_missing(i); }}
        }}",
        generic_kernel(
            "workgroup_size(64, 1, 1), instances(place_a(K = KeyA), place_f(K = Flagged))",
            BOUNDS,
        )
    );
    let made = lowered(&source).unwrap();
    let mut module = made.module.clone();
    if let Some((_, items)) = module.content.as_mut() {
        for item in items.iter_mut() {
            if let syn::Item::Fn(function) = item
                && function.sig.ident == "place_f"
            {
                function.block = syn::parse_quote!({
                    let i = id.x;
                    let z: u64 = 1u64;
                });
            }
        }
    }
    (module, made.instances)
}

/// The messages of every part of a combined error, one per line (`Display` shows the first part only).
fn every_part(error: &syn::Error) -> String {
    error
        .clone()
        .into_iter()
        .map(|part| part.to_string())
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn naming_the_instance_never_adds_an_error_the_module_does_not_have_and_keeps_every_part() {
    let (module, instances) = broken_module();
    let all: HashSet<&str> = HashSet::from(["place_a", "place_f"]);
    // The module without its instances has an error of its own (the plain kernel's), which the full error may or may
    // not carry; here it does not. The error under test holds the instance's alone, as if the validator had stopped
    // there: the plain kernel's error must not come back into it.
    let baseline = every_part(
        &validate_module(&super::without_kernels(&module, &all)).expect_err("`broken` is invalid"),
    );
    let alone = super::without_kernels(&module, &HashSet::from(["broken"]));
    let only_instance = validate_module(&alone).expect_err("`place_f` is invalid");
    let original = every_part(&only_instance);
    assert_ne!(
        baseline, original,
        "the two errors must differ for this test"
    );
    let named = every_part(&name_the_instance(
        only_instance.clone(),
        &module,
        &instances,
    ));
    assert!(
        named.contains("in instance `place_f` of the generic kernel `place`: K = Flagged"),
        "{named}"
    );
    assert!(
        !named.contains(&baseline),
        "an error the module does not have came back: {named}"
    );
    assert!(!named.contains("instance `place_a`"), "{named}");
    // The whole original message stays in front of the instance.
    assert!(named.starts_with(&original), "{named}");

    // A part no instance produces stays as it was, beside the one that is named.
    let mut with_stranger = only_instance.clone();
    with_stranger.combine(crate::diagnostics::error(
        Code::InstanceList,
        proc_macro2::Ident::new("stranger", proc_macro2::Span::call_site()),
        "a part that stands in no instance",
    ));
    let named = every_part(&name_the_instance(with_stranger, &module, &instances));
    assert!(
        named.contains("in instance `place_f` of the generic kernel `place`"),
        "{named}"
    );
    let stranger = named
        .lines()
        .find(|line| line.contains("a part that stands in no instance"))
        .unwrap_or_else(|| panic!("the part was dropped: {named}"));
    assert!(!stranger.contains("in instance"), "{named}");

    // An error none of the instances produces comes back as it was.
    let alien = crate::diagnostics::error(
        Code::InstanceList,
        proc_macro2::Ident::new("alien", proc_macro2::Span::call_site()),
        "an error from nowhere",
    );
    let text = alien.to_string();
    assert_eq!(
        name_the_instance(alien, &module, &instances).to_string(),
        text
    );
}

// ---- golden identity with the hand-written kernels ----

fn emit_every_kernel(module: &syn::ItemMod) -> String {
    let mut actual = String::new();
    for item in &module.content.as_ref().unwrap().1 {
        let syn::Item::Fn(function) = item else {
            continue;
        };
        let Some(options) = kernel_options(function).unwrap() else {
            continue;
        };
        actual.push_str(&format!("// ==== kernel {} ====\n", function.sig.ident));
        actual.push_str(
            &emit_kernel(module, function, options)
                .unwrap()
                .source
                .replace("\r\n", "\n"),
        );
    }
    actual
}

fn fixture_module() -> syn::ItemMod {
    parse_str(FIXTURE.trim()).unwrap()
}

#[test]
fn the_fixture_instances_match_the_golden() {
    let made = lower(fixture_module()).unwrap();
    validate_module(&made.module).unwrap();
    assert_eq!(made.instances.len(), 2);
    let actual = emit_every_kernel(&made.module);
    assert_eq!(actual.matches("// ==== kernel ").count(), 2);
    assert_golden(
        &actual,
        "generic_kernel.slang",
        &GOLDEN.replace("\r\n", "\n"),
    );
}

/// The two kernels written by hand, an independent literal: with the helper calls written out, the Slang of an
/// instance is the Slang of this text.
const HAND_WRITTEN: &str = "mod generic_kernel {
    pub trait Key {
        fn live(&self) -> bool;
        fn key(&self) -> u32;
    }
    pub struct KeyA { pub hp: u32, pub ty: u32 }
    pub struct KeyB { pub state: u32, pub ty: u32, pub grp: u32 }
    impl Key for KeyA {
        fn live(&self) -> bool { self.hp != 0u32 }
        fn key(&self) -> u32 { self.ty }
    }
    impl Key for KeyB {
        fn live(&self) -> bool { self.state != 0u32 }
        fn key(&self) -> u32 { self.ty * 16u32 + (self.grp & 15u32) }
    }

    #[kernel(workgroup_size(64, 1, 1))]
    pub fn place_a(
        id: SV_DispatchThreadID,
        rows: StructuredBuffer<KeyA>,
        mut keys: RWStructuredBuffer<u32>,
        mut bins: RWStructuredBuffer<u32>,
    ) {
        let i = id.x;
        if i < rows.len() {
            let row: KeyA = rows[i];
            if row.live() {
                let k = row.key();
                keys[i] = k;
                atomic_add(&mut bins[k & 255u32], 1u32);
            } else {
                keys[i] = 4294967295u32;
            }
        }
    }

    #[kernel(workgroup_size(64, 1, 1))]
    pub fn place_b(
        id: SV_DispatchThreadID,
        rows: StructuredBuffer<KeyB>,
        mut keys: RWStructuredBuffer<u32>,
        mut bins: RWStructuredBuffer<u32>,
    ) {
        let i = id.x;
        if i < rows.len() {
            let row: KeyB = rows[i];
            if row.live() {
                let k = row.key();
                keys[i] = k;
                atomic_add(&mut bins[k & 255u32], 1u32);
            } else {
                keys[i] = 4294967295u32;
            }
        }
    }
}";

#[test]
fn an_instance_emits_the_slang_of_the_kernel_written_by_hand() {
    let made = lower(fixture_module()).unwrap();
    let generic = emit_every_kernel(&made.module);
    let hand: syn::ItemMod = parse_str(HAND_WRITTEN).unwrap();
    validate_module(&hand).unwrap();
    let by_hand = emit_every_kernel(&hand);
    // The module name is the one thing the two texts could differ in; they are the same module, so the text is the same.
    assert_eq!(generic, by_hand);
}

// ---- what each instance has of its own ----

static COUNTER: AtomicUsize = AtomicUsize::new(0);

struct Crate(PathBuf);

impl Crate {
    fn new() -> Self {
        let serial = COUNTER.fetch_add(1, Ordering::Relaxed);
        let directory =
            std::env::temp_dir().join(format!("gust-m14g1-{}-{serial}", std::process::id()));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory).unwrap();
        fs::write(
            directory.join("Cargo.toml"),
            "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
        )
        .unwrap();
        Self(directory)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Crate {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn environment(directory: &Path, export: &Path) -> Environment {
    Environment {
        manifest_dir: Some(directory.to_path_buf()),
        export_dir: Some(export.to_path_buf()),
        package: Some("demo".to_owned()),
        reported_file: None,
    }
}

fn squashed(tokens: &TokenStream) -> String {
    tokens
        .to_string()
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect()
}

#[test]
fn each_instance_has_a_handle_an_entry_point_a_key_and_a_record_and_the_generic_kernel_has_none() {
    let scratch = Crate::new();
    let export = scratch.path().join("exports");
    let tokens = expand_in(
        fixture_module(),
        &environment(scratch.path(), &export),
        Profile::Other,
    )
    .unwrap();
    let text = squashed(&tokens);
    for name in ["place_a", "place_b"] {
        assert!(
            text.contains(&format!("structplace_{}", &name[6..])),
            "{name}"
        );
        assert!(
            text.contains(&format!("\"gpu_generic_kernel_{name}\"")),
            "{name}"
        );
    }
    // No handle and no entry point of the generic kernel; only its typecheck function exists.
    assert!(!text.contains("structplace;"), "a handle `place`");
    assert!(
        !text.contains("\"gpu_generic_kernel_place\""),
        "an entry point `place`"
    );
    assert!(text.contains("__gpu_typecheck_place<"), "the kept original");

    let mut records = Vec::new();
    for entry in fs::read_dir(export.join("demo")).unwrap() {
        let path = entry.unwrap().path();
        if path.to_string_lossy().ends_with(".kernel.json") {
            let record = fs::read_to_string(&path).unwrap();
            if record.contains("\"split_of\"") {
                continue;
            }
            let entry_point = record
                .lines()
                .find_map(|line| line.trim().strip_prefix("\"entry_point\": \""))
                .map(|rest| rest.trim_end_matches(['"', ',']).to_owned())
                .unwrap();
            records.push((entry_point, record));
        }
    }
    records.sort();
    assert_eq!(
        records
            .iter()
            .map(|(entry, _)| entry.as_str())
            .collect::<Vec<_>>(),
        ["gpu_generic_kernel_place_a", "gpu_generic_kernel_place_b"]
    );
    // Each record has the element of its own instance.
    assert!(
        records[0].1.contains("KeyA") && !records[0].1.contains("KeyB"),
        "{}",
        records[0].1
    );
    assert!(
        records[1].1.contains("KeyB") && !records[1].1.contains("KeyA"),
        "{}",
        records[1].1
    );
    // The artifact key of a kernel is `content_key(entry point, its own Slang text)` (what the expansion writes to the
    // record as "key"). Each instance's record carries a key of its own, and it is the key of the kernel written by hand.
    let hand: syn::ItemMod = parse_str(HAND_WRITTEN).unwrap();
    let keys: Vec<String> = records
        .iter()
        .map(|(_, record)| {
            record
                .lines()
                .find_map(|line| line.trim().strip_prefix("\"key\": \""))
                .map(|rest| rest.trim_end_matches(['"', ',']).to_owned())
                .expect("a record has a key")
        })
        .collect();
    assert_ne!(keys[0], keys[1], "two instances share an artifact key");
    for ((entry_point, _), key) in records.iter().zip(&keys) {
        let name = entry_point.strip_prefix("gpu_generic_kernel_").unwrap();
        assert_eq!(
            key,
            &content_key(entry_point, &kernel_source(&hand, name)),
            "{entry_point}"
        );
    }
}

/// The Slang text of the kernel `name` of `module`, as the expansion keys it.
fn kernel_source(module: &syn::ItemMod, name: &str) -> String {
    let function = module
        .content
        .as_ref()
        .unwrap()
        .1
        .iter()
        .find_map(|item| match item {
            syn::Item::Fn(function) if function.sig.ident == name => Some(function),
            _ => None,
        })
        .unwrap();
    let options = kernel_options(function).unwrap().unwrap();
    emit_kernel(module, function, options).unwrap().source
}

#[test]
fn the_refusals_reach_the_user_through_the_whole_expansion() {
    // `#[gpu_module]` runs the pass inside the expansion, so the code is the user's, not the pass's.
    for source in [
        module_with(&generic_kernel("workgroup_size(64, 1, 1)", BOUNDS)),
        with_list("instances(a(K = u32))"),
        with_list("instances(a(K = KeyA), a(K = KeyB))"),
    ] {
        assert_code_for(&expansion_error(&source), Code::InstanceList, &source);
    }
}

/// A generic kernel whose bare `k: K` the validator accepts and the expansion refuses (a kernel takes resources and the
/// dispatch id only), with the instances `place_a(K = KeyA)` and `place_b(K = KeyB)`.
fn bare_value_kernel() -> String {
    module_with(&kernel_of(
        "workgroup_size(64, 1, 1), instances(place_a(K = KeyA), place_b(K = KeyB))",
        BOUNDS,
        "id: SV_DispatchThreadID, k: K, mut keys: RWStructuredBuffer<u32>",
        "{ let i = id.x; keys[i] = k.key(); }",
    ))
}

#[test]
fn an_error_raised_after_the_validation_in_an_instance_names_the_instance() {
    let source = bare_value_kernel();
    let error = expansion_error(&source);
    assert_code_for(&error, Code::EntryPointParameter, &source);
    // The first instance the expansion walks is the one it refuses; the suffix is the validator's, so the one reading of
    // a message is the same before and after the validation.
    let text = error.to_string();
    assert!(
        text.ends_with("(in instance `place_a` of the generic kernel `place`: K = KeyA)"),
        "{text}"
    );
    assert!(!text.contains("place_b"), "{text}");
    // The caret stays where the error was raised: the type of that instance's own entry of the list.
    let entry = source.find("place_a(K = KeyA)").unwrap() + "place_a(K = ".len();
    let before = &source[..entry];
    let line = before.matches('\n').count() + 1;
    let column = before.rsplit('\n').next().unwrap().chars().count();
    let start = error.span().start();
    assert_eq!((start.line, start.column), (line, column), "{text}");
    // The kernel written by hand has the same error without the suffix.
    let by_hand = expansion_error(&module_with(
        "#[kernel(workgroup_size(64, 1, 1))] pub fn place_a(id: SV_DispatchThreadID, k: KeyA, mut keys: RWStructuredBuffer<u32>) { let i = id.x; keys[i] = k.key(); }",
    ));
    assert!(!by_hand.to_string().contains("in instance"), "{by_hand}");
    assert!(text.starts_with(&by_hand.to_string()), "{text} / {by_hand}");
}

#[test]
fn the_attribution_names_an_instance_only_and_is_the_identity_without_instances() {
    let made = lowered(&bare_value_kernel()).unwrap();
    let raised = || {
        crate::diagnostics::error(
            Code::EntryPointParameter,
            proc_macro2::Ident::new("x", proc_macro2::Span::call_site()),
            "a message",
        )
    };
    let hook = attribution(made.instances.clone());
    let named = hook("place_b", raised()).to_string();
    assert!(
        named.ends_with("(in instance `place_b` of the generic kernel `place`: K = KeyB)"),
        "{named}"
    );
    // A kernel that is no instance, and an error of no kernel at all, come back as they are.
    assert_eq!(hook("another", raised()).to_string(), raised().to_string());
    assert_eq!(hook("place", raised()).to_string(), raised().to_string());
    assert_eq!(
        attribution(Vec::new())("place_b", raised()).to_string(),
        raised().to_string()
    );
}

#[test]
fn a_hand_written_kernel_in_a_module_with_instances_is_reported_without_naming_an_instance() {
    // The kernel `solo` is walked before the generic one, and the emitter refuses its bare `k: KeyA` (GUST-E0801); the
    // module also has instances, but the error is not raised while an instance is walked, so no instance is named.
    let source = module_with(&format!(
        "#[kernel(workgroup_size(64, 1, 1))] pub fn solo(id: SV_DispatchThreadID, k: KeyA, mut keys: RWStructuredBuffer<u32>) {{ let i = id.x; keys[i] = k.key(); }} {}",
        generic_kernel(GOOD_LIST, BOUNDS)
    ));
    let error = expansion_error(&source);
    assert_code_for(&error, Code::EntryPointParameter, &source);
    let text = error.to_string();
    assert!(!text.contains("in instance"), "{text}");
    assert!(
        !text.contains("place_a") && !text.contains("place_b"),
        "{text}"
    );
}

// ---- `gpu_assert!` in a generic kernel (m14.g3a1 with m14.g1) ----

/// The generic kernel with a `gpu_assert!` on its own line, over several lines so the site's line is checkable.
fn asserting_generic_kernel() -> String {
    let body = "{\n        let i = id.x;\n        if i < rows.len() {\n            let row: K = rows[i];\n            gpu_assert!(row.live());\n            if row.live() { keys[i] = row.key(); } else { keys[i] = 4294967295u32; }\n        }\n    }";
    module_with(&format!(
        "#[kernel({GOOD_LIST})] pub fn place{BOUNDS}({PARAMETERS}) {body}"
    ))
}

/// Every kernel of `module`, emitted: its name, Slang text and assert sites.
fn emitted_kernels(
    module: &syn::ItemMod,
) -> Vec<(String, String, Vec<crate::slang::debug::AssertSite>)> {
    module
        .content
        .as_ref()
        .unwrap()
        .1
        .iter()
        .filter_map(|item| match item {
            syn::Item::Fn(function) => kernel_options(function)
                .unwrap()
                .map(|options| (function, options)),
            _ => None,
        })
        .map(|(function, options)| {
            let emitted = emit_kernel(module, function, options).unwrap();
            (
                function.sig.ident.to_string(),
                emitted.source.replace("\r\n", "\n"),
                emitted.sites,
            )
        })
        .collect()
}

#[test]
fn a_gpu_assert_in_a_generic_kernel_is_per_instance_when_on_and_gone_when_off() {
    let source = asserting_generic_kernel();
    let line = source
        .lines()
        .position(|text| text.contains("gpu_assert!"))
        .unwrap()
        + 1;
    // Switch on: each instance declares its own debug buffer and carries one site, at the line of the assert.
    {
        let _on = crate::slang::debug::force_switch(true);
        let made = lowered(&source).unwrap();
        validate_module(&made.module).unwrap();
        let kernels = emitted_kernels(&made.module);
        assert_eq!(kernels.len(), 2);
        for (name, text, sites) in &kernels {
            assert_eq!(text.matches("__gust_debug;").count(), 1, "{name}:\n{text}");
            // The assert is one site; the indexed accesses of the body are automatic sites of their own.
            let asserts: Vec<_> = sites
                .iter()
                .filter(|site| site.kind == crate::slang::debug::SiteKind::Assert)
                .collect();
            assert_eq!(asserts.len(), 1, "{name}");
            assert_eq!(asserts[0].line as usize, line, "{name}");
        }
        assert_eq!(kernels[0].0, "place_a");
        assert_eq!(kernels[1].0, "place_b");
        // Through the whole expansion: the hidden parameter and `with_debug` are made for each instance.
        let expanded = expand_in(
            parse_str(&source).unwrap(),
            &Environment {
                manifest_dir: None,
                export_dir: None,
                package: Some("demo".to_owned()),
                reported_file: None,
            },
            Profile::Other,
        )
        .unwrap()
        .to_string();
        assert!(expanded.matches("with_debug").count() >= 2, "{expanded}");
    }
    // Switch off: both instances are the kernels written by hand without the assert, byte for byte.
    let _off = crate::slang::debug::force_switch(false);
    let made = lowered(&source).unwrap();
    validate_module(&made.module).unwrap();
    // `BODY` types the row `K`; the hand-written kernels name the instance type instead.
    let hand = module_with(&format!(
        "#[kernel(workgroup_size(64, 1, 1))] pub fn place_a(id: SV_DispatchThreadID, rows: StructuredBuffer<KeyA>, mut keys: RWStructuredBuffer<u32>) {} \
         #[kernel(workgroup_size(64, 1, 1))] pub fn place_b(id: SV_DispatchThreadID, rows: StructuredBuffer<KeyB>, mut keys: RWStructuredBuffer<u32>) {}",
        BODY.replace("row: K =", "row: KeyA ="),
        BODY.replace("row: K =", "row: KeyB ="),
    ));
    let hand: syn::ItemMod = parse_str(&hand).unwrap();
    validate_module(&hand).unwrap();
    let generic_text: Vec<(String, String)> = emitted_kernels(&made.module)
        .into_iter()
        .map(|(name, text, sites)| {
            assert!(sites.is_empty(), "{name}");
            assert!(!text.contains("__gust_debug"), "{name}:\n{text}");
            (name, text)
        })
        .collect();
    let hand_text: Vec<(String, String)> = emitted_kernels(&hand)
        .into_iter()
        .map(|(name, text, _)| (name, text))
        .collect();
    assert_eq!(generic_text, hand_text);
}

#[test]
fn a_gpu_assert_written_with_the_path_of_its_export_is_the_same_statement() {
    let bare = "mod m {\n#[kernel]\npub fn run(id: SV_DispatchThreadID, values: StructuredBuffer<u32>, mut out: RWStructuredBuffer<u32>) {\n    gpu_assert!(values[id.x] < 10u32);\n    out[id.x] = values[id.x];\n}\n}";
    let path = bare.replace("gpu_assert!", "gust::gpu_assert!");
    for switch in [false, true] {
        let _forced = crate::slang::debug::force_switch(switch);
        let module = |text: &str| -> syn::ItemMod { parse_str(text).unwrap() };
        let (bare, path) = (module(bare), module(&path));
        validate_module(&bare).unwrap();
        validate_module(&path).unwrap();
        let [(_, bare_text, bare_sites)] = &emitted_kernels(&bare)[..] else {
            panic!("one kernel")
        };
        let [(_, path_text, path_sites)] = &emitted_kernels(&path)[..] else {
            panic!("one kernel")
        };
        assert_eq!(bare_text, path_text, "switch {switch}");
        assert_eq!(bare_sites.len(), path_sites.len());
    }
}

#[test]
fn a_debug_error_raised_while_an_instance_is_walked_names_the_instance() {
    // GUST_DEBUG=1 with an export directory is GUST-E0763, raised by the walk of the first kernel that has an assert, so
    // it is named like any error of that walk (m14.g1d with m14.g3a1). The error of the instance is the one reported.
    let _on = crate::slang::debug::force_switch(true);
    let source = asserting_generic_kernel();
    let error = expand_in(
        parse_str(&source).unwrap(),
        &Environment {
            manifest_dir: None,
            export_dir: Some(PathBuf::from("exports")),
            package: Some("demo".to_owned()),
            reported_file: None,
        },
        Profile::Other,
    )
    .expect_err(&source);
    assert_code_for(&error, Code::DebugWithExport, &source);
    let text = error.to_string();
    assert!(
        text.ends_with("(in instance `place_a` of the generic kernel `place`: K = KeyA)"),
        "{text}"
    );
    assert!(!text.contains("place_b"), "{text}");
}

// ---- instance naming of GUST-E0761 and GUST-E0762 (m14.g3a2) ----

/// What `source` expands to under the default environment, with the switch as `switch`.
fn expanded(source: &str, switch: bool) -> syn::Result<TokenStream> {
    let _forced = crate::slang::debug::force_switch(switch);
    expand_in(
        parse_str(source).unwrap(),
        &Environment {
            manifest_dir: None,
            export_dir: None,
            package: Some("demo".to_owned()),
            reported_file: None,
        },
        Profile::Other,
    )
}

/// `place` (a generic kernel with two instances) or `place_a` (a kernel written by hand) with the eight storage buffers
/// of the portable limit and an assert, so that the debug buffer would be the ninth.
fn eight_buffer_kernel(generic: bool) -> String {
    let extra = (2..8)
        .map(|n| format!("b{n}: StructuredBuffer<u32>"))
        .collect::<Vec<_>>()
        .join(", ");
    let body = "{ gpu_assert!(keys[id.x] < b2[id.x]); keys[id.x] = b7[id.x]; }";
    if generic {
        module_with(&format!(
            "#[kernel({GOOD_LIST})] pub fn place{BOUNDS}({PARAMETERS}, {extra}) {body}"
        ))
    } else {
        module_with(&format!(
            "#[kernel(workgroup_size(64, 1, 1))] pub fn place_a(id: SV_DispatchThreadID, rows: StructuredBuffer<KeyA>, mut keys: RWStructuredBuffer<u32>, {extra}) {body}"
        ))
    }
}

/// A kernel written by hand with the eight storage buffers of the portable limit and an assert, named `hand`.
fn hand_eight_buffer_kernel() -> String {
    let extra = (2..8)
        .map(|n| format!("b{n}: StructuredBuffer<u32>"))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "#[kernel(workgroup_size(64, 1, 1))] pub fn hand(id: SV_DispatchThreadID, rows: StructuredBuffer<KeyA>, mut keys: RWStructuredBuffer<u32>, {extra}) {{ gpu_assert!(keys[id.x] < b2[id.x]); keys[id.x] = b7[id.x]; }}"
    )
}

#[test]
fn the_debug_binding_budget_error_names_the_instance_and_a_hand_written_kernel_keeps_its_text() {
    let source = eight_buffer_kernel(true);
    expanded(&source, false)
        .unwrap_or_else(|error| panic!("the switch off is not bound by the budget: {error}"));
    let error = expanded(&source, true).expect_err(&source);
    assert_code_for(&error, Code::DebugBindingBudget, &source);
    let text = error.to_string();
    assert!(
        text.ends_with("(in instance `place_a` of the generic kernel `place`: K = KeyA)"),
        "{text}"
    );
    assert!(!text.contains("place_b"), "{text}");
    // A kernel written by hand beside the instances (the generic kernel is under the budget) keeps its plain text.
    let hand = module_with(&format!(
        "{} {}",
        hand_eight_buffer_kernel(),
        generic_kernel(GOOD_LIST, BOUNDS)
    ));
    expanded(&hand, false)
        .unwrap_or_else(|error| panic!("the switch off is not bound by the budget: {error}"));
    let error = expanded(&hand, true).expect_err(&hand);
    assert_code_for(&error, Code::DebugBindingBudget, &hand);
    let text = error.to_string();
    assert!(!text.contains("in instance"), "{text}");
}

#[test]
fn a_gpu_assert_in_a_closure_of_a_generic_kernel_names_the_instance_only_there() {
    // A closure is judged like a helper, so the assert in it is GUST-E0761, whichever switch (D313).
    let body = "{\n        let i = id.x;\n        let check = |x: u32| -> u32 { gpu_assert!(x < 10u32); x };\n        if i < rows.len() {\n            keys[i] = check(i);\n        }\n    }";
    let generic = module_with(&format!(
        "#[kernel({GOOD_LIST})] pub fn place{BOUNDS}({PARAMETERS}) {body}"
    ));
    // The same kernel written by hand, beside a generic kernel with instances that is itself clean.
    let hand = module_with(&format!(
        "#[kernel(workgroup_size(64, 1, 1))] pub fn hand(id: SV_DispatchThreadID, rows: StructuredBuffer<KeyA>, mut keys: RWStructuredBuffer<u32>) {body} {}",
        generic_kernel(GOOD_LIST, BOUNDS)
    ));
    for switch in [false, true] {
        let error = expanded(&generic, switch).expect_err(&generic);
        assert_code_for(&error, Code::GpuAssertPlace, &generic);
        let text = error.to_string();
        assert!(
            text.contains("(in instance `place_a` of the generic kernel `place`: K = KeyA)"),
            "switch {switch}: {text}"
        );
        assert!(
            text.contains("(in instance `place_b` of the generic kernel `place`: K = KeyB)"),
            "switch {switch}: {text}"
        );
        let error = expanded(&hand, switch).expect_err(&hand);
        assert_code_for(&error, Code::GpuAssertPlace, &hand);
        assert!(!error.to_string().contains("in instance"), "{error}");
    }
}

#[test]
fn a_gpu_assert_in_a_helper_that_several_kernels_share_keeps_the_plain_text() {
    // The helper is part of the module, not of an instance: the assert in it is GUST-E0761 and names no instance, even
    // though a generic kernel and a hand-written kernel both call it.
    let helper = "fn shared(x: u32) -> u32 { gpu_assert!(x < 10u32); x }";
    let hand = "#[kernel(workgroup_size(64, 1, 1))] pub fn hand(id: SV_DispatchThreadID, mut keys: RWStructuredBuffer<u32>) { keys[id.x] = shared(id.x); }";
    let generic = format!(
        "#[kernel({GOOD_LIST})] pub fn place{BOUNDS}({PARAMETERS}) {{ let i = id.x; if i < rows.len() {{ let row: K = rows[i]; keys[i] = shared(row.key()); }} }}"
    );
    let source = module_with(&format!("{helper} {hand} {generic}"));
    for switch in [false, true] {
        let error = expanded(&source, switch).expect_err(&source);
        assert_code_for(&error, Code::GpuAssertPlace, &source);
        assert!(
            !error.to_string().contains("in instance"),
            "switch {switch}: {error}"
        );
    }
}

#[test]
fn every_instance_of_a_generic_kernel_with_debug_off_is_a_plain_kernel_under_the_switch() {
    let _on = crate::slang::debug::force_switch(true);
    let list = format!("{GOOD_LIST}, debug = \"off\"");
    let made = lowered(&module_with(&generic_kernel(&list, BOUNDS))).unwrap();
    validate_module(&made.module).unwrap();
    let kernels = emitted_kernels(&made.module);
    assert_eq!(kernels.len(), 2);
    for (name, text, sites) in &kernels {
        assert!(sites.is_empty(), "{name}: {sites:?}");
        assert!(!text.contains("__gust_debug"), "{name}:\n{text}");
    }
    // Without the option the instances are debug kernels, so the test above is not vacuous.
    let made = lowered(&good()).unwrap();
    for (name, text, sites) in &emitted_kernels(&made.module) {
        assert!(!sites.is_empty(), "{name}");
        assert!(text.contains("__gust_debug"), "{name}:\n{text}");
    }
}

#[test]
fn a_gpu_log_error_in_a_generic_kernel_names_the_instances_and_a_hand_written_kernel_does_not() {
    // GUST-E0776 (a closure) and GUST-E0775 (a hole short of its argument) are judged by the validator, with the switch
    // off too, and name each instance like the assert's errors do (m14.g4log).
    let place = |body: &str| {
        module_with(&format!(
            "#[kernel({GOOD_LIST})] pub fn place{BOUNDS}({PARAMETERS}) {body}"
        ))
    };
    let closure = place(
        "{ let i = id.x; let note = |x: u32| -> u32 { gpu_log!(\"{u}\", x); x }; if i < rows.len() { keys[i] = note(i); } }",
    );
    let form = place("{ let i = id.x; gpu_log!(\"{u} {u}\", i); keys[i] = i; }");
    let hand = module_with(
        "#[kernel(workgroup_size(64, 1, 1))] pub fn hand(id: SV_DispatchThreadID, mut keys: RWStructuredBuffer<u32>) { let i = id.x; gpu_log!(\"{u} {u}\", i); keys[i] = i; }",
    );
    for switch in [false, true] {
        for (source, code) in [(&closure, Code::GpuLogPlace), (&form, Code::GpuLogForm)] {
            let error = expanded(source, switch).expect_err(source);
            assert_code_for(&error, code, source);
            let text = error.to_string();
            for name in ["place_a", "place_b"] {
                assert!(
                    text.contains(&format!(
                        "(in instance `{name}` of the generic kernel `place`"
                    )),
                    "switch {switch}: {text}"
                );
            }
        }
        let error = expanded(&hand, switch).expect_err(&hand);
        assert_code_for(&error, Code::GpuLogForm, &hand);
        assert!(!error.to_string().contains("in instance"), "{error}");
    }
}

#[test]
fn a_gpu_log_in_a_generic_kernel_is_per_instance_when_on_and_gone_when_off() {
    let source = asserting_generic_kernel().replace(
        "gpu_assert!(row.live());",
        "gpu_log!(\"live {u}\", rows.len());",
    );
    {
        let _on = crate::slang::debug::force_switch(true);
        let made = lowered(&source).unwrap();
        validate_module(&made.module).unwrap();
        let mut seen = 0;
        for item in &made.module.content.as_ref().unwrap().1 {
            let syn::Item::Fn(function) = item else {
                continue;
            };
            let Some(options) = kernel_options(function).unwrap() else {
                continue;
            };
            let emitted = emit_kernel(&made.module, function, options).unwrap();
            assert_eq!(emitted.log_sites.len(), 1, "{}", function.sig.ident);
            assert_eq!(emitted.log_sites[0].format, "live {u}");
            assert_eq!(emitted.source.matches("__gust_debug_log(0u,").count(), 1);
            seen += 1;
        }
        assert_eq!(seen, 2, "one log per instance");
    }
    let _off = crate::slang::debug::force_switch(false);
    let made = lowered(&source).unwrap();
    for (name, text, _) in emitted_kernels(&made.module) {
        assert!(!text.contains("__gust_debug"), "{name}:\n{text}");
    }
}
