//! Column groups (slice m14.c1): the lowering of `keys: Columns<K>` to one buffer per field, the identity of the
//! lowered kernel with the hand-flattened one (as tokens and as Slang, byte for byte), the golden of the fixture and
//! every refusal (GUST-E0129).

use std::{
    fs,
    path::{Path, PathBuf},
};

use quote::ToTokens;

use crate::{
    diagnostics::{
        Code,
        testing::{assert_code_for, parse_str},
    },
    expand::{self, columns, kernel_options},
    regression_tests::assert_golden,
    slang::emit_kernel,
    validate::validate_module,
};

const FIXTURE: &str = include_str!("../../../../tests/fixtures/column_group.rs");
const GOLDEN: &str = include_str!("../../../../tests/fixtures/column_group.slang");

/// The pairs of the fixture: the kernel with a group and its hand-flattened twin.
const PAIRS: [(&str, &str); 4] = [
    ("place_a", "place_a_flat"),
    ("place_b", "place_b_flat"),
    ("peek", "peek_flat"),
    ("count_live", "count_live_flat"),
];

fn fixture() -> syn::ItemMod {
    parse_str(FIXTURE).unwrap()
}

/// The naming hook of a module with no instance: the error as it is.
fn plain(_kernel: &str, error: syn::Error) -> syn::Error {
    error
}

fn lowered_fixture() -> syn::ItemMod {
    columns::lower(fixture(), &plain).unwrap().0
}

fn function<'a>(module: &'a syn::ItemMod, name: &str) -> &'a syn::ItemFn {
    module
        .content
        .as_ref()
        .unwrap()
        .1
        .iter()
        .find_map(|item| match item {
            syn::Item::Fn(function) if function.sig.ident == name => Some(function),
            _ => None,
        })
        .unwrap_or_else(|| panic!("no function {name}"))
}

/// `argument` without its attributes: the column parameters the pass makes carry `#[allow(unused_variables)]`, which
/// the hand-flattened kernels do not (one test below pins it), so the identity tests compare the parameters without it.
fn without_attributes(argument: &syn::FnArg) -> syn::FnArg {
    let mut argument = argument.clone();
    if let syn::FnArg::Typed(typed) = &mut argument {
        typed.attrs.clear();
    }
    argument
}

/// The Slang of the kernel `name`, with the kernel's own name replaced by `K`.
fn slang_of(module: &syn::ItemMod, name: &str) -> String {
    let function = function(module, name);
    let options = kernel_options(function).unwrap().expect("a kernel");
    emit_kernel(module, function, options)
        .unwrap()
        .source
        .replace("\r\n", "\n")
        .replace(name, "K")
}

// ---- the lowering ----

#[test]
fn a_group_becomes_one_buffer_per_field_in_field_order() {
    let (module, groups) = columns::lower(fixture(), &plain).unwrap();
    let inputs = |name: &str| -> Vec<String> {
        function(&module, name)
            .sig
            .inputs
            .iter()
            .map(|argument| without_attributes(argument).to_token_stream().to_string())
            .collect()
    };
    assert_eq!(
        inputs("place_a"),
        [
            "id : SV_DispatchThreadID",
            "keys_hp : StructuredBuffer < u32 >",
            "keys_ty : StructuredBuffer < u32 >",
            "mut out : RWStructuredBuffer < uint >",
        ]
    );
    assert_eq!(
        inputs("place_b")[1..4],
        [
            "keys_state : StructuredBuffer < u32 >",
            "keys_ty : StructuredBuffer < u32 >",
            "keys_grp : StructuredBuffer < u32 >",
        ]
    );
    assert_eq!(
        inputs("count_live"),
        [
            "id : SV_DispatchThreadID",
            "pool_hp : StructuredBuffer < u32 >",
            "mut out : RWStructuredBuffer < uint >",
        ]
    );
    assert_eq!(
        groups.of("place_b"),
        [(
            "keys".to_owned(),
            "KeyB".to_owned(),
            vec![
                "keys_state".to_owned(),
                "keys_ty".to_owned(),
                "keys_grp".to_owned()
            ]
        )]
    );
    // A kernel of the fixture without a group is not in the plan.
    assert!(groups.of("place_a_flat").is_empty());
}

#[test]
fn every_lowered_kernel_is_the_hand_flattened_kernel_token_for_token() {
    let module = lowered_fixture();
    for (columns, flat) in PAIRS {
        let (lowered, written) = (function(&module, columns), function(&module, flat));
        // The pass spells a column as its field is written (`u32`), the hand-flattened kernel in the Slang name
        // (`uint`), and the written list ends in a comma: the lists are compared without either difference.
        let parameters = |f: &syn::ItemFn| {
            f.sig
                .inputs
                .iter()
                .map(without_attributes)
                .collect::<syn::punctuated::Punctuated<_, syn::Token![,]>>()
                .to_token_stream()
                .to_string()
                .replace("< u32 >", "< uint >")
                .trim_end_matches(',')
                .trim_end()
                .to_owned()
        };
        assert_eq!(
            parameters(lowered),
            parameters(written),
            "{columns}: parameters"
        );
        let body = |f: &syn::ItemFn| {
            f.block
                .to_token_stream()
                .to_string()
                .replace(" , }", " }")
                .replace("  ", " ")
        };
        assert_eq!(body(lowered), body(written), "{columns}: body");
    }
}

#[test]
fn every_lowered_kernel_emits_the_slang_of_the_hand_flattened_kernel_byte_for_byte() {
    let module = lowered_fixture();
    validate_module(&module).unwrap();
    for (columns, flat) in PAIRS {
        let (lowered, written) = (slang_of(&module, columns), slang_of(&module, flat));
        assert!(lowered.contains("StructuredBuffer<uint>"), "{lowered}");
        assert_eq!(lowered, written, "{columns} against {flat}");
    }
}

#[test]
fn the_fixture_matches_its_golden() {
    let module = lowered_fixture();
    validate_module(&module).unwrap();
    let mut text = String::new();
    for item in &module.content.as_ref().unwrap().1 {
        let syn::Item::Fn(function) = item else {
            continue;
        };
        let Some(options) = kernel_options(function).unwrap() else {
            continue;
        };
        text.push_str(&format!("// ==== kernel {} ====\n", function.sig.ident));
        text.push_str(
            &emit_kernel(&module, function, options)
                .unwrap()
                .source
                .replace("\r\n", "\n"),
        );
    }
    assert_eq!(text.matches("// ==== kernel ").count(), 8);
    assert_golden(&text, "column_group.slang", &GOLDEN.replace("\r\n", "\n"));
}

#[test]
fn the_fixture_expands_whole() {
    expand::expand_with_directories(fixture(), None, None, None).unwrap();
}

#[test]
fn a_module_without_a_group_comes_back_unchanged() {
    let source = "mod m { pub struct S { pub v: u32 } \
        #[kernel] pub fn run(id: SV_DispatchThreadID, a: StructuredBuffer<uint>, mut out: RWStructuredBuffer<uint>) { \
        out[id.x] = a[id.x]; } }";
    let module: syn::ItemMod = parse_str(source).unwrap();
    let before = module.to_token_stream().to_string();
    let (after, groups) = columns::lower(module, &plain).unwrap();
    assert_eq!(after.to_token_stream().to_string(), before);
    assert!(groups.of("run").is_empty());
}

/// A module whose kernel takes the groups in `params`, with `items` beside it and `body` as the body.
fn module_text(items: &str, params: &str, body: &str) -> String {
    format!(
        "mod m {{ pub struct KeyA {{ pub hp: u32, pub ty: u32 }} {items} \
         #[kernel(workgroup_size(64, 1, 1))] pub fn run(id: SV_DispatchThreadID, {params}, \
         mut out: RWStructuredBuffer<uint>) {{ {body} }} }}"
    )
}

fn lowered(source: &str) -> syn::Result<(syn::ItemMod, columns::Groups)> {
    columns::lower(parse_str(source)?, &plain)
}

/// The whole expansion of `source`.
fn expanded(source: &str) -> syn::Result<proc_macro2::TokenStream> {
    expand::expand_with_directories(parse_str(source)?, None, None, None)
}

/// Asserts that `source` is refused with GUST-E0129 by the whole expansion.
fn refused(source: &str) {
    let error = expanded(source).expect_err(source);
    assert_code_for(&error, Code::ColumnGroup, source);
}

#[test]
fn a_group_in_a_variant_body_is_lowered_like_the_kernel() {
    let source = "mod m { pub struct KeyA { pub hp: u32, pub ty: u32 } \
        #[kernel(workgroup_size(64, 1, 1))] pub fn sum(id: SV_DispatchThreadID, keys: Columns<KeyA>, \
         mut out: RWStructuredBuffer<uint>) { let k: KeyA = keys[id.x]; out[id.x] = k.hp; } \
        #[variant(of = sum, requires(subgroups))] pub fn sum_sub(id: SV_DispatchThreadID, keys: Columns<KeyA>, \
         mut out: RWStructuredBuffer<uint>) { let k: KeyA = keys[id.x]; out[id.x] = k.hp + 0u32; } }";
    let (module, groups) = lowered(source).unwrap();
    let signature = |name: &str| {
        function(&module, name)
            .sig
            .inputs
            .to_token_stream()
            .to_string()
    };
    assert_eq!(signature("sum"), signature("sum_sub"));
    assert!(signature("sum").contains("keys_hp"));
    assert_eq!(groups.of("sum").len(), 1);
    assert_eq!(groups.of("sum_sub").len(), 1);
}

#[test]
fn two_groups_in_one_kernel_keep_their_parameter_positions() {
    let source = module_text(
        "pub struct KeyB { pub state: u32 }",
        "a: Columns<KeyA>, b: Columns<KeyB>",
        "let x: KeyA = a[id.x]; let y: KeyB = b[id.x]; out[id.x] = x.hp + y.state;",
    );
    let (module, _) = lowered(&source).unwrap();
    let names: Vec<String> = function(&module, "run")
        .sig
        .inputs
        .iter()
        .filter_map(|argument| match argument {
            syn::FnArg::Typed(typed) => Some(typed.pat.to_token_stream().to_string()),
            syn::FnArg::Receiver(_) => None,
        })
        .collect();
    assert_eq!(names, ["id", "a_hp", "a_ty", "b_state", "mut out"]);
    expanded(&source).unwrap();
}

#[test]
fn a_bound_column_the_kernel_never_reads_is_accepted() {
    // Breeze's observation: an unread field of the view is not flagged.
    expanded(&module_text(
        "",
        "keys: Columns<KeyA>",
        "let k: KeyA = keys[id.x]; out[id.x] = k.hp;",
    ))
    .unwrap();
}

#[test]
fn the_index_forms_a_group_accepts() {
    for body in [
        "let r = id.x; let k: KeyA = keys[r]; out[r] = k.ty;",
        "let k: KeyA = keys[0u32]; out[id.x] = k.ty;",
        "let k: KeyA = keys[id.x]; out[id.x] = k.ty;",
        "out[id.x] = keys[id.x].hp + keys[0u32].ty;",
        "if id.x < keys.len() { out[id.x] = keys[id.x].ty; }",
        "let mut k: KeyA = keys[id.x]; k.hp = 7u32; out[id.x] = k.hp;",
    ] {
        expanded(&module_text("", "keys: Columns<KeyA>", body))
            .unwrap_or_else(|error| panic!("{body}: {error}"));
    }
}

#[test]
fn field_types_a_buffer_holds_are_accepted() {
    // Each accepted kind of element goes through the whole expansion (the validator and the emitter included), not the
    // pass alone: a 32-bit scalar, a vector and a matrix with a buffer layout, and a struct of the module.
    for field in [
        "f32", "i32", "u32", "float", "int", "uint", "Vec2", "Vec4", "IVec2", "IVec4", "UVec2",
        "UVec4", "Mat2", "Mat4", "Inner",
    ] {
        let source = format!(
            "mod m {{ pub struct Inner {{ pub a: u32 }} pub struct Row {{ pub v: {field} }} \
             #[kernel(workgroup_size(64, 1, 1))] pub fn run(id: SV_DispatchThreadID, cols: Columns<Row>, \
             mut out: RWStructuredBuffer<uint>) {{ out[id.x] = cols.len(); }} }}"
        );
        expanded(&source).unwrap_or_else(|error| panic!("{field}: {error}"));
    }
    let source = "mod m { pub struct Inner { pub a: u32 } \
        pub struct Wide { pub pos: Vec4, pub inner: Inner, pub w: f32, pub i: i32, pub u: u32 } \
        #[kernel(workgroup_size(64, 1, 1))] pub fn run(id: SV_DispatchThreadID, cols: Columns<Wide>, \
         mut out: RWStructuredBuffer<uint>) { out[id.x] = cols.len(); } }";
    expanded(source).unwrap();
    let (module, _) = lowered(source).unwrap();
    let inputs = function(&module, "run")
        .sig
        .inputs
        .to_token_stream()
        .to_string();
    for column in [
        "cols_pos : StructuredBuffer < Vec4 >",
        "cols_inner : StructuredBuffer < Inner >",
        "cols_w : StructuredBuffer < f32 >",
        "cols_i : StructuredBuffer < i32 >",
        "cols_u : StructuredBuffer < u32 >",
    ] {
        assert!(inputs.contains(column), "{column}\n{inputs}");
    }
}

#[test]
fn a_bool_or_an_enum_field_is_not_a_buffer_element() {
    // Neither is a buffer element (a buffer holds 32-bit words; an enum in a buffer is GUST-E0211 elsewhere), so the
    // group refuses them itself, with what to write instead, and not a generated parameter later.
    for (items, field) in [
        ("", "bool"),
        (
            "#[derive(PartialEq, Eq)] pub enum Mode { Idle, Busy }",
            "Mode",
        ),
    ] {
        let source = format!(
            "mod m {{ {items} pub struct Wide {{ pub w: u32, pub f: {field} }} \
             #[kernel(workgroup_size(64, 1, 1))] pub fn run(id: SV_DispatchThreadID, cols: Columns<Wide>, \
             mut out: RWStructuredBuffer<uint>) {{ out[id.x] = cols.len(); }} }}"
        );
        let error = expanded(&source).expect_err(&source);
        assert_code_for(&error, Code::ColumnGroup, &source);
        let message = error.to_string();
        assert!(
            message.contains("not a buffer element") && message.contains("decode it in the kernel"),
            "{field}: {message}"
        );
    }
}

#[test]
fn only_a_struct_enum_or_trait_named_columns_shadows_the_group_type() {
    // A value-namespace item of the name does not shadow the type: the group is still lowered.
    for items in ["fn Columns() -> u32 { 1u32 }", "const Columns: u32 = 1;"] {
        let (module, groups) = lowered(&module_text(
            items,
            "keys: Columns<KeyA>",
            "out[id.x] = keys.len();",
        ))
        .unwrap();
        assert_eq!(groups.of("run").len(), 1, "{items}");
        assert!(
            function(&module, "run")
                .sig
                .inputs
                .to_token_stream()
                .to_string()
                .contains("keys_hp"),
            "{items}"
        );
    }
    // A type of the name does, and a path through the crate still spells the group type: the kernel parameter
    // `gust::Columns<KeyA>` of a module that declares its own `Columns` is lowered. (Only a first segment `gust` is
    // recognised: a path through a re-export crate, `#[gpu_module(crate = ..)]`, does not override the module's own
    // `Columns`.)
    let (_, groups) = lowered(&module_text(
        "pub struct Columns { pub n: u32 }",
        "keys: gust::Columns<KeyA>",
        "out[id.x] = keys.len();",
    ))
    .unwrap();
    assert_eq!(groups.of("run").len(), 1);
    refused(&module_text(
        "pub struct Columns { pub n: u32 } fn helper(c: gust::Columns<KeyA>) -> u32 { 1u32 }",
        "keys: gust::Columns<KeyA>",
        "out[id.x] = keys.len();",
    ));
}

#[test]
fn a_module_that_declares_its_own_columns_keeps_it() {
    let source = "mod m { pub struct Columns { pub n: u32 } \
        #[kernel] pub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<uint>) { out[id.x] = 1u32; } \
        fn helper(c: Columns) -> u32 { c.n } }";
    let module: syn::ItemMod = parse_str(source).unwrap();
    let before = module.to_token_stream().to_string();
    let (after, groups) = columns::lower(module, &plain).unwrap();
    assert_eq!(after.to_token_stream().to_string(), before);
    assert!(groups.of("run").is_empty());
}

// ---- the refusals (GUST-E0129) ----

#[test]
fn a_group_outside_a_kernel_parameter_is_refused() {
    // A helper parameter, a helper result, a method parameter, a method of a trait, a closure parameter, a `let`
    // type, a nested type, a struct field.
    for items in [
        "fn helper(c: Columns<KeyA>) -> u32 { 1u32 }",
        "fn helper() -> Columns<KeyA> { loop {} }",
        "pub struct S { pub v: u32 } impl S { fn m(&self, c: Columns<KeyA>) -> u32 { 1u32 } }",
        "pub trait T { fn m(&self, c: Columns<KeyA>) -> u32; }",
        "pub struct Holder { pub c: Columns<KeyA> }",
    ] {
        refused(&module_text(
            items,
            "keys: Columns<KeyA>",
            "out[id.x] = keys.len();",
        ));
    }
    for body in [
        "let f = |c: Columns<KeyA>| 1u32; out[id.x] = f(keys);",
        "let c: Columns<KeyA> = keys; out[id.x] = 1u32;",
        // An expression path that carries the type's arguments.
        "let c = Columns::<KeyA>::new(&[]); out[id.x] = 1u32;",
        "let c = RWColumns::<KeyA>::new(&[]); out[id.x] = 1u32;",
    ] {
        refused(&module_text("", "keys: Columns<KeyA>", body));
    }
    refused(&module_text(
        "fn helper() -> u32 { let c = Columns::<KeyA>::new(&[]); 1u32 }",
        "keys: Columns<KeyA>",
        "out[id.x] = keys.len();",
    ));
    for params in [
        "keys: &Columns<KeyA>",
        "keys: Option<Columns<KeyA>>",
        "keys: [Columns<KeyA>; 2]",
    ] {
        refused(&module_text("", params, "out[id.x] = 1u32;"));
    }
}

#[test]
fn a_gpu_fn_of_the_module_with_a_group_parameter_is_e0714_on_the_full_path() {
    // `#[gpu_fn]` inside a `#[gpu_module]` runs its signature rule before the pass, so the user reads GUST-E0714 (the
    // exception to E0129 that the docs list), never the code of the pass.
    let source = module_text(
        "#[gpu_fn] pub fn twice(c: Columns<KeyA>) -> u32 { 2u32 }",
        "keys: Columns<KeyA>",
        "out[id.x] = keys.len();",
    );
    let error = expand::map_module_kernels(parse_str(&source).unwrap(), expand::Profile::Other)
        .map(|_| ())
        .expect_err(&source);
    assert_code_for(&error, Code::MapSignature, &source);
    assert!(error.to_string().starts_with("[GUST-E0714]"), "{error}");
}

#[test]
fn a_gpu_fn_helper_of_the_module_is_a_helper_to_the_pass() {
    // The pass alone (the module a `#[gpu_fn]` is lifted from still holds it as a helper): a `Columns` parameter of
    // the helper is refused as any helper's is, with the code of the pass.
    let source = module_text(
        "pub fn twice(c: Columns<KeyA>) -> u32 { 2u32 }",
        "keys: Columns<KeyA>",
        "out[id.x] = keys.len();",
    );
    let error = lowered(&source).map(|_| ()).expect_err(&source);
    assert_code_for(&error, Code::ColumnGroup, &source);
}

#[test]
fn a_free_gpu_fn_cannot_take_a_group() {
    // The free function goes through the map generator's own signature rule, never through this pass: GUST-E0714.
    let function: syn::ItemFn =
        parse_str("#[gpu_fn] pub fn f(c: Columns<KeyA>) -> u32 { 1u32 }").unwrap();
    let error =
        expand::expand_map_with_directories(function, None).expect_err("a map over a group");
    assert_code_for(&error, Code::MapSignature, "a free gpu_fn over a group");
    assert!(error.to_string().starts_with("[GUST-E0714]"), "{error}");
}

#[test]
fn the_view_must_be_a_struct_of_this_module_with_named_fields() {
    for (items, view) in [
        ("pub struct Pair(u32, u32);", "Pair"),
        ("pub struct Unit;", "Unit"),
        (
            "#[derive(PartialEq, Eq)] pub enum Mode { Idle, Busy }",
            "Mode",
        ),
        ("", "Unknown"),
        ("", "other::KeyA"),
        ("", "self::KeyA"),
        ("", "u32"),
        ("pub struct Boxed<T> { pub v: T }", "Boxed"),
        ("pub struct Empty {}", "Empty"),
    ] {
        refused(&module_text(
            items,
            &format!("keys: Columns<{view}>"),
            "out[id.x] = 1u32;",
        ));
    }
}

#[test]
fn a_type_parameter_that_nothing_replaced_is_refused() {
    let source = "mod m { pub trait Key { fn key(&self) -> u32; } \
        #[kernel(workgroup_size(64, 1, 1))] pub fn run<K: Key>(id: SV_DispatchThreadID, keys: Columns<K>, \
         mut out: RWStructuredBuffer<uint>) { out[id.x] = 1u32; } }";
    // G1's instance pass meets the generic kernel first: no `instances(..)` is GUST-E0128, not E0129.
    let error = expanded(source).expect_err(source);
    assert_code_for(&error, Code::InstanceList, source);
}

#[test]
fn a_field_that_a_buffer_cannot_hold_is_refused() {
    for field in [
        "[u32; 2]",
        "(u32, u32)",
        "Option<u32>",
        "Result<u32, u32>",
        "&'static u32",
        "Vec3",
        "u8",
        "f64",
        "usize",
        "Box<u32>",
        "Unknown",
    ] {
        refused(&format!(
            "mod m {{ pub struct Bad {{ pub f: {field} }} #[kernel(workgroup_size(64, 1, 1))] \
             pub fn run(id: SV_DispatchThreadID, cols: Columns<Bad>, mut out: RWStructuredBuffer<uint>) {{ \
             out[id.x] = 1u32; }} }}"
        ));
    }
}

#[test]
fn the_parameter_is_a_plain_read_only_name_with_one_type_argument() {
    for params in [
        "mut keys: Columns<KeyA>",
        "(a, b): Columns<KeyA>",
        "ref keys: Columns<KeyA>",
        "keys: Columns",
        "keys: Columns<KeyA, KeyA>",
        "keys: Columns<'static, KeyA>",
        "keys: Columns<[u32; 2]>",
        "keys: Columns<&KeyA>",
        "keys: RWColumns<KeyA>",
        "mut keys: RWColumns<KeyA>",
    ] {
        refused(&module_text("", params, "out[id.x] = 1u32;"));
    }
}

#[test]
fn a_whole_row_is_read_only_as_an_annotated_let() {
    for body in [
        // No annotation, the wrong annotation, a pattern, a `let .. else`.
        "let k = keys[id.x]; out[id.x] = k.hp;",
        "let k: u32 = keys[id.x]; out[id.x] = 1u32;",
        "let (a, b) = keys[id.x]; out[id.x] = 1u32;",
        // Used as a value elsewhere.
        "out[id.x] = f(keys[id.x]);",
        "let k: KeyA = KeyA { hp: 1u32, ty: 2u32 }; out[id.x] = keys[id.x].live() + k.hp;",
        "let k: KeyA = keys[id.x]; let j: KeyA = keys[id.x + 1u32]; out[id.x] = k.hp + j.hp;",
        // The group itself.
        "out[id.x] = f(keys);",
        "out[id.x] = u32::from(keys.is_empty());",
        "let g = keys; out[id.x] = 1u32;",
        // An unknown field, a tuple field.
        "out[id.x] = keys[id.x].nope;",
        "out[id.x] = keys[id.x].0;",
    ] {
        refused(&module_text(
            "fn f(v: KeyA) -> u32 { v.hp }",
            "keys: Columns<KeyA>",
            body,
        ));
    }
}

#[test]
fn a_column_is_never_written() {
    for body in [
        "keys[id.x].hp = 3u32;",
        "keys[id.x].hp += 1u32;",
        "let r = &mut keys[id.x].hp; out[id.x] = *r;",
    ] {
        refused(&module_text("", "keys: Columns<KeyA>", body));
    }
}

#[test]
fn the_index_must_be_a_local_a_literal_or_a_field_path() {
    for body in [
        "out[id.x] = keys[id.x + 1u32].hp;",
        "out[id.x] = keys[(id.x)].hp;",
        "out[id.x] = keys[f(id.x)].hp;",
        "out[id.x] = keys[keys.len() - 1u32].hp;",
        "let k: KeyA = keys[id.x * 2u32]; out[id.x] = k.hp;",
        "let k: KeyA = keys[[1u32, 2u32][0usize]]; out[id.x] = k.hp;",
        // An index that names the group itself.
        "out[id.x] = keys[keys.hp].ty;",
        "let k: KeyA = keys[keys.hp]; out[id.x] = k.ty;",
        "out[id.x] = keys[keys].ty;",
    ] {
        let error = expanded(&module_text(
            "fn f(v: u32) -> u32 { v }",
            "keys: Columns<KeyA>",
            body,
        ))
        .expect_err(body);
        assert_code_for(&error, Code::ColumnGroup, body);
        assert!(
            error
                .to_string()
                .contains("bind the index to a local first"),
            "{body}\n{error}"
        );
    }
}

#[test]
fn a_binding_that_shadows_the_group_and_a_macro_that_names_it_are_refused() {
    for body in [
        "let keys = 1u32; out[id.x] = keys;",
        "let f = |keys: u32| keys + 1u32; out[id.x] = f(1u32);",
        // The row read itself binds the group's name: used later or not, it shadows.
        "let keys: KeyA = keys[id.x]; out[id.x] = keys.hp;",
        "let keys: KeyA = keys[id.x]; out[id.x] = 1u32;",
        "assert!(keys.len() > 0u32); out[id.x] = 1u32;",
        "out[id.x] = u32::from(matches!(keys.len(), 1u32));",
    ] {
        refused(&module_text("", "keys: Columns<KeyA>", body));
    }
}

#[test]
fn a_generated_name_that_clashes_is_refused() {
    // Another parameter, an item of the module, a name written in the kernel, and another group's generated name.
    refused(&module_text(
        "",
        "keys: Columns<KeyA>, keys_hp: StructuredBuffer<uint>",
        "out[id.x] = keys_hp[id.x];",
    ));
    refused(&module_text(
        "fn keys_ty() -> u32 { 1u32 }",
        "keys: Columns<KeyA>",
        "out[id.x] = keys.len();",
    ));
    refused(&module_text(
        "",
        "keys: Columns<KeyA>",
        "let keys_ty = 1u32; out[id.x] = keys.len() + keys_ty;",
    ));
    refused(&module_text(
        "pub struct P { pub x_y: u32 } pub struct Q { pub y: u32 }",
        "a: Columns<P>, a_x: Columns<Q>",
        "out[id.x] = 1u32;",
    ));
}

/// A scratch crate directory with a `Cargo.toml` that declares `limits = "portable"`, removed on drop.
struct Portable(PathBuf);

impl Portable {
    fn new(name: &str) -> Self {
        let directory =
            std::env::temp_dir().join(format!("gust-m14c1-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory).unwrap();
        fs::write(
            directory.join("Cargo.toml"),
            "[package]\nname = \"demo\"\nversion = \"0.0.0\"\n\n[package.metadata.gust]\nlimits = \"portable\"\n",
        )
        .unwrap();
        Self(directory)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Portable {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn the_portable_buffer_limit_names_the_kernel_and_the_group() {
    // Three columns and six more buffers and the output: ten storage buffers, over the floor of eight.
    let source = "mod m { pub struct KeyB { pub state: u32, pub ty: u32, pub grp: u32 } \
        #[kernel(workgroup_size(64, 1, 1))] pub fn run(id: SV_DispatchThreadID, keys: Columns<KeyB>, \
         a: StructuredBuffer<uint>, b: StructuredBuffer<uint>, c: StructuredBuffer<uint>, \
         d: StructuredBuffer<uint>, e: StructuredBuffer<uint>, f: StructuredBuffer<uint>, \
         mut out: RWStructuredBuffer<uint>) { out[id.x] = keys.len(); } }";
    let crate_directory = Portable::new("limit");
    let error = expand::expand_with_directories(
        parse_str(source).unwrap(),
        Some(crate_directory.path()),
        None,
        Some("demo"),
    )
    .expect_err("ten storage buffers under the portable floor");
    let message = error.to_string();
    assert!(
        message.starts_with("[GUST-E0746] kernel `run` is over the portable floor"),
        "{message}"
    );
    assert!(
        message.contains("its storage buffer count is 10"),
        "{message}"
    );
    assert!(
        message.contains(
            "The column group `keys: Columns<KeyB>` of kernel `run` binds 3 of them, one per field of `KeyB`: \
             `keys_state`, `keys_ty`, `keys_grp`"
        ),
        "{message}"
    );
    // A kernel with a group that stays within the floor is accepted, and a kernel without one is as before.
    expand::expand_with_directories(
        parse_str(&module_text(
            "",
            "keys: Columns<KeyA>",
            "out[id.x] = keys.len();",
        ))
        .unwrap(),
        Some(crate_directory.path()),
        None,
        Some("demo"),
    )
    .unwrap();
}

/// The expansion of a `par_for!` body that names a group, or its error.
fn par_for_result(input: &str) -> Result<String, String> {
    let environment = crate::expand::Environment {
        manifest_dir: None,
        export_dir: None,
        package: None,
        reported_file: Some("src/lib.rs".to_owned()),
    };
    crate::par_for::expand_input(
        input.parse().unwrap(),
        &environment,
        crate::expand::Profile::Other,
        1,
        &mut crate::par_for::Form::default(),
    )
    .map(|tokens| tokens.to_string())
    .map_err(|error| error.to_string())
}

/// The text of a `gpu_task!` expansion of `input`, or its `compile_error!` text.
fn task_text(input: &str) -> String {
    let environment = crate::expand::Environment {
        manifest_dir: None,
        export_dir: None,
        package: None,
        reported_file: Some("src/lib.rs".to_owned()),
    };
    crate::task::gpu_task_in(
        input.parse().unwrap(),
        &environment,
        crate::expand::Profile::Other,
        1,
    )
    .to_string()
}

#[test]
fn a_group_in_a_par_for_body_a_gpu_task_body_or_a_free_gpu_fn_is_refused_before_the_validator() {
    // These front ends build a module of their own and never pass through `columns::lower`; each refuses the
    // angle-bracket spelling itself. Every case is pinned to the exact code that fires.
    for (input, what) in [
        (
            "i in 0..n, [out: &mut [u32]] { let f = |c: Columns<KeyA>| -> u32 { 1u32 }; out[i] = 1u32; }",
            "par_for closure parameter",
        ),
        (
            "i in 0..n, [out: &mut [u32]] { let c: Columns<KeyA> = 0u32; out[i] = 1u32; }",
            "par_for let type",
        ),
        (
            "i in 0..n, [out: &mut [u32]] { let c: RWColumns<KeyA> = 0u32; out[i] = 1u32; }",
            "par_for RWColumns let type",
        ),
    ] {
        let message = par_for_result(input).expect_err(what);
        assert!(message.starts_with("[GUST-E0129]"), "{what}: {message}");
    }
    // A binding `[keys: Columns<KeyA>]` is not a kernel parameter of this front end: refused by its binding list.
    let message =
        par_for_result("i in 0..n, [keys: Columns<KeyA>, out: &mut [u32]] { out[i] = 1u32; }")
            .expect_err("par_for binding");
    assert!(
        message.starts_with("[GUST-E0720]"),
        "par_for binding: {message}"
    );
    // `gpu_task!`: a closure parameter and a `let` type in its body.
    for (input, what) in [
        (
            "n, |i| -> u32 { let f = |c: Columns<KeyA>| -> u32 { 1u32 }; i }",
            "gpu_task closure parameter",
        ),
        (
            "n, |i| -> u32 { let c: Columns<KeyA> = 0u32; i }",
            "gpu_task let type",
        ),
    ] {
        let text = task_text(input);
        assert!(text.contains("compile_error"), "{what}: {text}");
        assert!(text.contains("GUST-E0129"), "{what}: {text}");
    }
    // A free `#[gpu_fn]`: the parameter is refused by the signature rule first (E0714), the body positions by this pass.
    for (source, code, what) in [
        (
            "#[gpu_fn] pub fn f(c: Columns<KeyA>) -> u32 { 1u32 }",
            "[GUST-E0714]",
            "gpu_fn parameter",
        ),
        (
            "#[gpu_fn] pub fn f(x: u32) -> u32 { let g = |c: Columns<KeyA>| -> u32 { 1u32 }; g(x) }",
            "[GUST-E0129]",
            "gpu_fn closure parameter",
        ),
        (
            "#[gpu_fn] pub fn f(x: u32) -> u32 { let c: Columns<KeyA> = x; 1u32 }",
            "[GUST-E0129]",
            "gpu_fn let type",
        ),
    ] {
        let function: syn::ItemFn = parse_str(source).unwrap();
        let message = expand::expand_map_with_directories(function, None)
            .expect_err(what)
            .to_string();
        assert!(message.starts_with(code), "{what}: {message}");
    }
}

#[test]
fn a_bare_columns_of_the_user_in_a_par_for_body_is_not_a_column_group() {
    // No module context here: only the angle-bracket spelling is the group type, so a user's own `Columns` keeps its
    // meaning (it is refused or accepted by the validator as any other name, never as GUST-E0129).
    let result =
        par_for_result("i in 0..n, [out: &mut [u32]] { let c: Columns = 0u32; out[i] = 1u32; }");
    // Pinned: it expands, and the text keeps the user's `Columns` as it was written. The same body with the angle
    // spelling is refused, so the body did reach the refusal and the bare name passed it.
    let text = result.expect("a bare `Columns` is the user's own name here");
    assert!(
        text.contains("let c : Columns = 0u32"),
        "the expansion keeps the bare name: {text}"
    );
    assert!(!text.contains("GUST-E0129"), "{text}");
    let message = par_for_result(
        "i in 0..n, [out: &mut [u32]] { let c: Columns<KeyA> = 0u32; out[i] = 1u32; }",
    )
    .expect_err("the angle spelling of the same body");
    assert!(message.starts_with("[GUST-E0129]"), "{message}");
}

#[test]
fn a_macro_that_names_the_group_is_refused_and_the_local_form_is_accepted_with_the_switch_on_and_off()
 {
    // `gpu_assert!` (m14.g3a1) cannot name a group: the tokens of a macro are not rewritten.
    for on in [false, true] {
        let _switch = crate::slang::debug::force_switch(on);
        let refused_form = module_text(
            "",
            "keys: Columns<KeyA>",
            "gpu_assert!(keys[id.x].hp < 64u32); out[id.x] = 1u32;",
        );
        let error = expanded(&refused_form).expect_err(&refused_form);
        assert_code_for(&error, Code::ColumnGroup, &refused_form);
        assert!(
            error.to_string().contains("names the column group"),
            "{error}"
        );
        let local_form = module_text(
            "",
            "keys: Columns<KeyA>",
            "let hp: u32 = keys[id.x].hp; gpu_assert!(hp < 64u32); out[id.x] = hp;",
        );
        expanded(&local_form).unwrap_or_else(|error| panic!("switch {on}: {error}"));
    }
}

#[test]
fn a_bare_columns_path_in_a_body_is_refused_in_a_module() {
    // The expression rule refuses the bare spelling as the type rule does (module mode): `Columns::new(..)`.
    refused(&module_text(
        "",
        "keys: Columns<KeyA>",
        "let r = Columns::new(0u32); out[id.x] = keys.len();",
    ));
}

/// The head of the generic modules below: a bound, two structs of different widths and types, and the generic kernel
/// with `view` as the type of its group and `instances` as its list.
fn generic_module(view: &str, instances: &str, extra: &str) -> String {
    format!(
        "mod m {{ pub trait Key {{ fn live(&self) -> bool; }} \
         pub struct KeyA {{ pub hp: u32, pub ty: u32 }} \
         pub struct KeyB {{ pub state: u32, pub ty: i32, pub weight: f32 }} \
         pub struct Flag {{ pub on: bool }} #[derive(PartialEq, Eq)] pub enum Mode {{ Idle, Busy }} \
         impl Key for KeyA {{ fn live(&self) -> bool {{ self.hp != 0u32 }} }} \
         impl Key for KeyB {{ fn live(&self) -> bool {{ self.state != 0u32 }} }} \
         impl Key for Flag {{ fn live(&self) -> bool {{ self.on }} }} \
         {extra} \
         #[kernel(workgroup_size(64, 1, 1), instances({instances}))] \
         pub fn run<K: Key + Copy>(id: SV_DispatchThreadID, keys: {view}, mut out: RWStructuredBuffer<uint>) {{ \
         let i = id.x; if i < keys.len() {{ let k: K = keys[i]; \
         if k.live() {{ out[i] = 1u32; }} else {{ out[i] = 0u32; }} }} }} }}"
    )
}

/// The generic module after the instance pass and the column pass.
fn generic_lowered(source: &str) -> syn::Result<syn::ItemMod> {
    let made = expand::instances::lower(parse_str(source)?)?;
    let naming = expand::instances::attribution(made.instances.clone());
    Ok(columns::lower(made.module, &*naming)?.0)
}

#[test]
fn a_generic_kernel_with_a_group_is_accepted_and_each_instance_is_the_hand_flattened_kernel() {
    // Slice m14.c1g: `Columns<K>` is a position of the type parameter. Two instances over two structs of different
    // widths and types; the hand-flattened kernels are written out as an independent literal.
    let flat = "#[kernel(workgroup_size(64, 1, 1))] \
        pub fn run_a_flat(id: SV_DispatchThreadID, keys_hp: StructuredBuffer<uint>, keys_ty: StructuredBuffer<uint>, \
         mut out: RWStructuredBuffer<uint>) { let i = id.x; if i < keys_hp.len() { \
         let k: KeyA = KeyA { hp: keys_hp[i], ty: keys_ty[i] }; \
         if k.live() { out[i] = 1u32; } else { out[i] = 0u32; } } } \
        #[kernel(workgroup_size(64, 1, 1))] \
        pub fn run_b_flat(id: SV_DispatchThreadID, keys_state: StructuredBuffer<uint>, keys_ty: StructuredBuffer<int>, \
         keys_weight: StructuredBuffer<float>, mut out: RWStructuredBuffer<uint>) { let i = id.x; \
         if i < keys_state.len() { \
         let k: KeyB = KeyB { state: keys_state[i], ty: keys_ty[i], weight: keys_weight[i] }; \
         if k.live() { out[i] = 1u32; } else { out[i] = 0u32; } } }";
    for view in ["Columns<K>", "gust::Columns<K>"] {
        let source = generic_module(view, "run_a(K = KeyA), run_b(K = KeyB)", flat);
        let module = generic_lowered(&source).unwrap_or_else(|error| panic!("{view}: {error}"));
        validate_module(&module).unwrap();
        for (instance, written) in [("run_a", "run_a_flat"), ("run_b", "run_b_flat")] {
            let (lowered, by_hand) = (slang_of(&module, instance), slang_of(&module, written));
            assert!(
                lowered.contains("StructuredBuffer<uint> keys_"),
                "{lowered}"
            );
            assert_eq!(lowered, by_hand, "{view}: {instance} against {written}");
        }
        // The column names follow the instance's struct, not the generic kernel's.
        let slang = slang_of(&module, "run_b");
        for column in ["keys_state", "keys_ty", "keys_weight"] {
            assert!(slang.contains(column), "{slang}");
        }
        assert!(!slang_of(&module, "run_a").contains("keys_state"));
        expanded(&source).unwrap_or_else(|error| panic!("{view}: whole expansion: {error}"));
    }
}

#[test]
fn an_instance_whose_struct_a_group_cannot_hold_is_refused_by_the_non_generic_rule_naming_the_instance()
 {
    // The columns pass judges each instance as it judges the kernel written by hand, so the refusal is the one of the
    // non-generic form (GUST-E0129), and it ends in the suffix of every error raised for an instance (D315).
    for (instances, name, map, why) in [
        ("run_f(K = Flag)", "run_f", "K = Flag", "bool"),
        (
            "run_a(K = KeyA), run_m(K = Mode)",
            "run_m",
            "K = Mode",
            "enum",
        ),
    ] {
        let source = generic_module("Columns<K>", instances, "");
        let error = expanded(&source).expect_err(&source);
        assert_code_for(&error, Code::ColumnGroup, &source);
        let message = error.to_string();
        let suffix = format!("(in instance `{name}` of the generic kernel `run`: {map})");
        assert!(message.ends_with(&suffix), "{why}: {message}");
        // The hand-written kernel is refused with the same text and no suffix at all.
        let by_hand = module_text(
            "pub struct Flag { pub on: bool } pub enum Mode { Idle, Busy }",
            &format!(
                "keys: Columns<{}>",
                if why == "bool" { "Flag" } else { "Mode" }
            ),
            "out[id.x] = 1u32;",
        );
        let written = expanded(&by_hand).expect_err(&by_hand).to_string();
        assert!(!written.contains("(in "), "{why}: {written}");
        assert_eq!(message, format!("{written} {suffix}"), "{why}");
    }
}

#[test]
fn a_hand_written_kernel_beside_an_instance_keeps_the_plain_text_of_its_column_error() {
    // The generic kernel is fine (`KeyA`); the hand-written `bad` takes a group over a struct with a `bool`, so its
    // error is the one of a module with no instance, with no instance named.
    let source = generic_module(
        "Columns<K>",
        "run_a(K = KeyA)",
        "#[kernel(workgroup_size(64, 1, 1))] pub fn bad(id: SV_DispatchThreadID, keys: Columns<Flag>, \
         mut out: RWStructuredBuffer<uint>) { out[id.x] = 1u32; }",
    );
    let error = expanded(&source).expect_err(&source);
    assert_code_for(&error, Code::ColumnGroup, &source);
    let message = error.to_string();
    assert!(!message.contains("(in "), "{message}");
    assert!(message.contains("`on`"), "{message}");
}

#[test]
fn an_instance_over_a_scalar_is_refused_as_the_instance_rule_says() {
    // A scalar is not an instance type (SEMANTICS 19), so the instance pass refuses it before the group is looked at.
    let source = generic_module("Columns<K>", "run_u(K = u32)", "");
    let error = expanded(&source).expect_err(&source);
    assert_code_for(&error, Code::InstanceList, &source);
    assert!(error.to_string().contains("u32"), "{error}");
}

#[test]
fn a_write_group_in_a_generic_kernel_is_the_column_pass_refusal_per_instance() {
    // `RWColumns<K>` passes the signature scan of the generic kernel as `Columns<K>` does, so the column pass refuses
    // it for each instance with the text of the non-generic form (GUST-E0129), and the instance is named.
    for view in ["RWColumns<K>", "gust::RWColumns<K>"] {
        let source = generic_module(view, "run_a(K = KeyA)", "");
        let error = expanded(&source).expect_err(&source);
        assert_code_for(&error, Code::ColumnGroup, &source);
        let message = error.to_string();
        assert!(
            message.contains("`RWColumns` is not supported"),
            "{view}: {message}"
        );
        assert!(
            message.ends_with("(in instance `run_a` of the generic kernel `run`: K = KeyA)"),
            "{view}: {message}"
        );
    }
}

#[test]
fn a_nested_type_parameter_in_a_group_stays_gust_e0114() {
    for view in ["Columns<[K; 2]>", "Columns<Option<K>>", "Columns<(K, K)>"] {
        let source = generic_module(view, "run_a(K = KeyA)", "");
        let error = expanded(&source).expect_err(&source);
        assert_code_for(&error, Code::ExternOrGenericFunction, &source);
        // The text names the forms that are accepted, so that the refusal says what to write instead.
        let message = error.to_string();
        assert!(
            message.contains("`StructuredBuffer<T>`") && message.contains("`Columns<T>`"),
            "{view}: {message}"
        );
    }
}

#[test]
fn a_kernel_that_reads_one_of_two_columns_allows_the_unread_one_on_the_generated_parameters_only() {
    // The unread column `keys_ty` is an unused parameter of the lowered kernel; the attribute keeps rustc quiet about a
    // name the user did not write, and it sits on the generated parameters only, so the user's own unused names in a
    // kernel with a group warn as they do in a hand-written one. The Slang is unchanged by it (the kernel is the
    // hand-flattened one, which the identity tests compare), and the GPU test file `generic_column_group.rs` builds a
    // kernel of this shape under `clippy -D warnings`.
    let source = module_text("", "keys: Columns<KeyA>", "out[id.x] = keys[id.x].hp;");
    let (lowered, _) = lowered(&source).unwrap();
    let kernel = function(&lowered, "run");
    let allows = |attributes: &[syn::Attribute]| {
        attributes
            .iter()
            .map(|a| a.to_token_stream().to_string())
            .any(|text| text.contains("allow (unused_variables)"))
    };
    assert!(!allows(&kernel.attrs), "the kernel itself carries no allow");
    let parameters: Vec<(String, bool)> = kernel
        .sig
        .inputs
        .iter()
        .filter_map(|argument| match argument {
            syn::FnArg::Typed(typed) => Some((
                typed.pat.to_token_stream().to_string(),
                allows(&typed.attrs),
            )),
            syn::FnArg::Receiver(_) => None,
        })
        .collect();
    assert_eq!(
        parameters,
        [
            ("id".to_owned(), false),
            ("keys_hp".to_owned(), true),
            ("keys_ty".to_owned(), true),
            ("mut out".to_owned(), false),
        ]
    );
    let tokens = expanded(&source).unwrap().to_string();
    assert!(
        tokens.contains("unused_variables"),
        "the expansion keeps the attribute"
    );
    validate_module(&lowered).unwrap();
    assert!(!slang_of(&lowered, "run").contains("unused"));
}

#[test]
fn a_type_parameter_that_is_a_group_view_and_a_buffer_element_follows_both_rules() {
    // `K` as the view of a group and as the element of a buffer in the same kernel: both are positions of `K`, and each
    // instance is the kernel written by hand with a group of `KeyA` and a buffer of `KeyA`.
    let source = "mod m { pub trait Key { fn live(&self) -> bool; } \
        pub struct KeyA { pub hp: u32, pub ty: u32 } \
        impl Key for KeyA { fn live(&self) -> bool { self.hp != 0u32 } } \
        #[kernel(workgroup_size(64, 1, 1), instances(run_a(K = KeyA)))] \
        pub fn run<K: Key + Copy>(id: SV_DispatchThreadID, keys: Columns<K>, rows: StructuredBuffer<K>, \
         mut out: RWStructuredBuffer<uint>) { let i = id.x; let k: K = keys[i]; let r: K = rows[i]; \
         if k.live() { out[i] = 1u32; } else { if r.live() { out[i] = 2u32; } } } }";
    let module = generic_lowered(source).unwrap();
    validate_module(&module).unwrap();
    let slang = slang_of(&module, "run_a");
    assert!(slang.contains("StructuredBuffer<KeyA> rows"), "{slang}");
    assert!(slang.contains("StructuredBuffer<uint> keys_hp"), "{slang}");
}

#[test]
fn a_generic_kernel_with_a_group_and_no_instance_list_is_still_gust_e0128() {
    let source = "mod m { pub trait Key { fn key(&self) -> u32; } \
        pub struct KeyA { pub hp: u32 } impl Key for KeyA { fn key(&self) -> u32 { self.hp } } \
        #[kernel(workgroup_size(64, 1, 1))] \
        pub fn run<K: Key>(id: SV_DispatchThreadID, keys: Columns<K>, mut out: RWStructuredBuffer<uint>) { \
         out[id.x] = 1u32; } }";
    let error = expanded(source).expect_err(source);
    assert_code_for(&error, Code::InstanceList, source);
}

#[test]
fn a_gpu_log_that_names_the_column_group_is_refused_and_the_local_form_is_accepted() {
    // The tokens of a macro are not rewritten, so a `gpu_log!` argument cannot name a group (m14.g4log).
    for on in [false, true] {
        let _switch = crate::slang::debug::force_switch(on);
        let refused_form = module_text(
            "",
            "keys: Columns<KeyA>",
            "gpu_log!(\"{u}\", keys[id.x].hp); out[id.x] = 1u32;",
        );
        let error = expanded(&refused_form).expect_err(&refused_form);
        assert_code_for(&error, Code::ColumnGroup, &refused_form);
        let local_form = module_text(
            "",
            "keys: Columns<KeyA>",
            "let hp: u32 = keys[id.x].hp; gpu_log!(\"{u}\", hp); out[id.x] = hp;",
        );
        expanded(&local_form).unwrap_or_else(|error| panic!("switch {on}: {error}"));
    }
}
