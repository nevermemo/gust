//! The typed host API in the macro (slices m2.d1, m7.d and m6.u2; D34, D80, D85, D102): the generated `call`, `submit`
//! and `dispatch` and their extent forms, the bindings and bounds each one names, the descriptor arity assertion, the
//! uniform kernel's typed call, user parameters that clash with the generated names, and the handle's documentation.

use crate::{
    diagnostics::{Code, testing::assert_code},
    regression_tests::{UNIFORM_KERNEL, VECTOR_ADD, count, expansion, typed_fn, typed_impl},
};

// ---- typed host API (roadmap M2, slice m2.d1): the generated `call`, `submit` and `dispatch` ----

#[test]
fn a_kernel_gets_call_submit_and_dispatch_with_prefixed_generated_names() {
    let output = expansion(VECTOR_ADD);
    let item = typed_impl(&output, "add").expect("typed impl of `add`");
    let (_, call) = typed_fn(&item, "call");
    let (_, submit) = typed_fn(&item, "submit");
    let (_, dispatch) = typed_fn(&item, "dispatch");
    assert_eq!(call, ["__gust_element_count", "a", "b", "out"]);
    assert_eq!(
        submit,
        ["__gust_device", "__gust_element_count", "a", "b", "out"]
    );
    assert_eq!(
        dispatch,
        ["__gust_device", "__gust_element_count", "a", "b", "out"]
    );
    // The multi-dimensional forms (m7.d): the same three over `gust::Extent` in place of the element count.
    let (_, call_extent) = typed_fn(&item, "call_extent");
    let (_, submit_extent) = typed_fn(&item, "submit_extent");
    let (_, dispatch_extent) = typed_fn(&item, "dispatch_extent");
    assert_eq!(call_extent, ["__gust_extent", "a", "b", "out"]);
    assert_eq!(
        submit_extent,
        ["__gust_device", "__gust_extent", "a", "b", "out"]
    );
    assert_eq!(
        dispatch_extent,
        ["__gust_device", "__gust_extent", "a", "b", "out"]
    );
    assert_eq!(item.items.len(), 6);
}

#[test]
fn the_extent_forms_take_a_gust_extent_and_bind_like_the_one_dimensional_ones() {
    let output = expansion(VECTOR_ADD);
    let item = typed_impl(&output, "add").unwrap();
    let (extent, _) = typed_fn(&item, "call_extent");
    assert!(
        extent.contains("__gust_extent : :: gust :: Extent"),
        "{extent}"
    );
    let (one_dimensional, _) = typed_fn(&item, "call");
    // The same bindings after the count, through `Call::new_extent` instead of `Call::new`.
    let bindings = |function: &str, constructor: &str, first: &str| {
        function
            .split_once(constructor)
            .unwrap_or_else(|| panic!("no {constructor} in {function}"))
            .1
            .replacen(first, "", 1)
    };
    assert_eq!(
        bindings(&extent, "Call :: new_extent", "__gust_extent"),
        bindings(&one_dimensional, "Call :: new", "__gust_element_count")
    );
    for name in ["submit_extent", "dispatch_extent"] {
        let (function, _) = typed_fn(&item, name);
        assert!(
            function.contains("Self :: call_extent (__gust_extent , a , b , out)"),
            "{name}: {function}"
        );
        assert!(function.contains("Run < Self , 3 >"), "{name}: {function}");
    }
}

#[test]
fn call_binds_each_storage_parameter_with_its_access_in_declaration_order() {
    let output = expansion(VECTOR_ADD);
    let item = typed_impl(&output, "add").unwrap();
    let (call, _) = typed_fn(&item, "call");
    let body = call
        .split_once("Call :: new")
        .unwrap_or_else(|| panic!("no Call::new in {call}"))
        .1;
    assert_eq!(
        body,
        " (__gust_element_count , [:: core :: convert :: Into :: into (a) . bind (:: gust :: Access :: ReadOnly) , \
         :: core :: convert :: Into :: into (b) . bind (:: gust :: Access :: ReadOnly) , \
         :: core :: convert :: Into :: into (out) . bind (:: gust :: Access :: ReadWrite)]) }"
    );
    assert!(call.contains(":: gust :: Call < 'r ,"), "{call}");
    assert!(call.contains(", Self , 3 >"), "{call}");
}

#[test]
fn every_bound_names_the_element_type_the_device_and_the_call_lifetime() {
    let output = expansion(VECTOR_ADD);
    let item = typed_impl(&output, "add").unwrap();
    for name in ["call", "submit", "dispatch"] {
        let (function, _) = typed_fn(&item, name);
        // Three resources, three bounds on `float`, and each bound ends in `+ 'r` (S0 decision A).
        assert_eq!(
            function.matches("Resource < Element = float").count(),
            3,
            "{name}"
        );
        assert_eq!(function.matches("> + 'r").count(), 3, "{name}: {function}");
        // The two later arguments must be buffers of the first argument's device type.
        assert_eq!(
            function
                .matches("Device = < __GustR0 as :: gust :: Resource > :: Device")
                .count(),
            2,
            "{name}"
        );
    }
    for name in ["submit", "dispatch"] {
        let (function, _) = typed_fn(&item, name);
        assert!(
            function.contains(":: gust :: Run < Self , 3 >"),
            "{name}: {function}"
        );
    }
}

#[test]
fn submit_and_dispatch_call_the_run_methods_by_path() {
    // Neither `Run` nor `Device` is in the user's module, so a method call would not resolve.
    let output = expansion(VECTOR_ADD);
    let item = typed_impl(&output, "add").unwrap();
    let (submit, _) = typed_fn(&item, "submit");
    let (dispatch, _) = typed_fn(&item, "dispatch");
    assert!(submit.contains(":: submit_call ("), "{submit}");
    assert!(!submit.contains(". submit_call"), "{submit}");
    assert!(dispatch.contains(":: dispatch_call ("), "{dispatch}");
    assert!(!dispatch.contains(". dispatch_call"), "{dispatch}");
}

#[test]
fn the_storage_parameter_count_is_asserted_in_a_non_generic_const() {
    let output = expansion(VECTOR_ADD);
    let module: syn::ItemMod = crate::diagnostics::parse2(Code::ItemNotModule, output).unwrap();
    let constants: Vec<String> = module
        .content
        .unwrap()
        .1
        .into_iter()
        .filter_map(|item| match item {
            syn::Item::Const(item) if item.ident == "_" => {
                assert!(item.generics.params.is_empty());
                Some(quote::ToTokens::to_token_stream(&item).to_string())
            }
            _ => None,
        })
        .collect();
    // `add` has one invocation parameter and three storage parameters. The module also holds one element
    // layout `const _` per storage parameter (m2.d2); those are not this assertion.
    let counts: Vec<&String> = constants
        .iter()
        .filter(|constant| constant.contains("storage_parameter_count"))
        .collect();
    let [constant] = counts.as_slice() else {
        panic!("expected one count assertion in the module: {constants:?}");
    };
    assert!(
        constant.contains(
            "< add as :: gust :: Kernel > :: DESCRIPTOR . storage_parameter_count () + < add as :: gust :: Kernel > :: DESCRIPTOR . uniform_parameter_count () == 3 ,"
        ),
        "{constant}"
    );
}

#[test]
fn a_kernel_without_storage_parameters_takes_the_device_type_as_a_parameter() {
    let output = expansion(
        "mod empty { #[kernel] pub fn nothing(id: SV_DispatchThreadID) { let i = id.x; if i < 1u32 {} } }",
    );
    let item = typed_impl(&output, "nothing").expect("typed impl of `nothing`");
    let (call, parameters) = typed_fn(&item, "call");
    assert_eq!(parameters, ["__gust_element_count"]);
    assert!(
        call.contains(":: gust :: Call < 'r , __GustD , Self , 0 >"),
        "{call}"
    );
    let (dispatch, parameters) = typed_fn(&item, "dispatch");
    assert_eq!(parameters, ["__gust_device", "__gust_element_count"]);
    assert!(
        dispatch.contains(":: gust :: Run < Self , 0 >"),
        "{dispatch}"
    );
    let (call_extent, parameters) = typed_fn(&item, "call_extent");
    assert_eq!(parameters, ["__gust_extent"]);
    assert!(
        call_extent.contains(":: gust :: Call < 'r , __GustD , Self , 0 >"),
        "{call_extent}"
    );
    let (_, parameters) = typed_fn(&item, "submit_extent");
    assert_eq!(parameters, ["__gust_device", "__gust_extent"]);
    let (_, parameters) = typed_fn(&item, "dispatch_extent");
    assert_eq!(parameters, ["__gust_device", "__gust_extent"]);
    assert!(
        output
            .to_string()
            .contains("uniform_parameter_count () == 0 ,")
    );
}

#[test]
fn a_kernel_with_a_uniform_parameter_gets_a_typed_call_with_one_argument_per_resource() {
    let output = expansion(UNIFORM_KERNEL);
    let item = typed_impl(&output, "run").expect("typed impl of `run`");
    let (call, parameters) = typed_fn(&item, "call");
    // Parameter order, the uniform in the place it was declared.
    assert_eq!(
        parameters,
        ["__gust_element_count", "settings", "input", "out"]
    );
    let (_, parameters) = typed_fn(&item, "submit");
    assert_eq!(
        parameters,
        [
            "__gust_device",
            "__gust_element_count",
            "settings",
            "input",
            "out"
        ]
    );
    // The uniform is bound read-only, with the kind the bound names.
    assert!(
        call.contains(":: gust :: Call :: new (__gust_element_count , [")
            && call.contains("settings) . bind (:: gust :: Access :: ReadOnly)"),
        "{call}"
    );
    let text = output.to_string();
    assert!(text.contains("ParameterKind :: Uniform"));
    // Three resources: the arity of the call and of the descriptor assertion count storage plus uniform.
    assert!(call.contains("Self , 3 >"), "{call}");
}

/// Every generated bound names the kind of its parameter (D57), so a uniform where a buffer is expected, or a buffer
/// where a uniform is, is a compile error. The `tests/ui` case `typed-call-kind-mismatch` is the compile-level half.
#[test]
fn every_generated_bound_names_the_kind_of_its_parameter() {
    let text = expansion(UNIFORM_KERNEL).to_string();
    let bound = |element: &str, kind: &str| {
        format!(
            "Resource < Element = {element} , Device = < __GustR0 as :: gust :: Resource > :: Device , Kind = :: gust :: kind :: {kind} >"
        )
    };
    assert!(
        text.contains("__GustR0 : :: gust :: Resource < Element = Settings , Kind = :: gust :: kind :: Uniform >"),
        "{text}"
    );
    assert!(text.contains(&bound("float", "Storage")), "{text}");
    // Three bounds per function, one function each for `call`, `submit` and `dispatch` and the same three over an
    // extent (`call_extent`, `submit_extent`, `dispatch_extent`): the uniform once, two storage.
    assert_eq!(count(&text, "kind :: Uniform >"), 6, "{text}");
    assert_eq!(count(&text, "kind :: Storage >"), 12, "{text}");
    // No bound without a kind.
    assert_eq!(count(&text, "Resource < Element ="), 18, "{text}");
}

#[test]
fn the_call_arity_assertion_counts_storage_and_uniform_parameters() {
    let text = expansion(UNIFORM_KERNEL).to_string();
    assert!(
        text.contains(
            "< run as :: gust :: Kernel > :: DESCRIPTOR . storage_parameter_count () + < run as :: gust :: Kernel > :: DESCRIPTOR . uniform_parameter_count () == 3 ,"
        ),
        "{text}"
    );
    // A kernel with only a uniform: the count is one, and the first resource is the uniform.
    let only = expansion(
        "mod odd { pub struct Settings { pub gain: float, pub bias: float, pub pad0: float, pub pad1: float } \
         #[kernel] pub fn run(id: SV_DispatchThreadID, settings: Uniform<Settings>) { \
         let i = id.x; if settings.gain > 0.0 && i < 1u32 {} } }",
    )
    .to_string();
    assert!(only.contains("uniform_parameter_count () == 1 ,"), "{only}");
}

#[test]
fn a_plain_value_parameter_never_reaches_the_typed_call() {
    // The emitter rejects it first (GUST-E0801), so `typed_call_items` never sees a `Value` flavour;
    // its guard for that flavour is defensive.
    let module: syn::ItemMod = crate::diagnostics::testing::parse_str(
        "mod odd { #[kernel] pub fn run(id: SV_DispatchThreadID, scale: float, \
         mut out: RWStructuredBuffer<float>) { let i = id.x; if i < out.len() {} } }",
    )
    .unwrap();
    let error = crate::expand::expand(module).unwrap_err();
    assert_code(&error, Code::EntryPointParameter);
}

#[test]
fn user_parameters_named_element_count_and_device_are_kept() {
    let output = expansion(
        "mod clash { #[kernel] pub fn run(id: SV_DispatchThreadID, element_count: StructuredBuffer<float>, \
         mut device: RWStructuredBuffer<float>) { let i = id.x; if i < device.len() {} } }",
    );
    let item = typed_impl(&output, "run").unwrap();
    let (_, call) = typed_fn(&item, "call");
    assert_eq!(call, ["__gust_element_count", "element_count", "device"]);
    let (_, dispatch) = typed_fn(&item, "dispatch");
    assert_eq!(
        dispatch,
        [
            "__gust_device",
            "__gust_element_count",
            "element_count",
            "device"
        ]
    );
}

#[test]
fn the_element_type_is_the_type_written_in_the_module() {
    let output = expansion(
        "mod pool { pub struct Particle { pub x: float } \
         #[kernel] pub fn step(id: SV_DispatchThreadID, input: StructuredBuffer<Particle>, \
         mut out: RWStructuredBuffer<super::Outside>) { let i = id.x; if i < out.len() {} } }",
    );
    let item = typed_impl(&output, "step").unwrap();
    let (call, _) = typed_fn(&item, "call");
    assert!(
        call.contains("Resource < Element = Particle , Kind = :: gust :: kind :: Storage >"),
        "{call}"
    );
    assert!(
        call.contains("Resource < Element = super :: Outside ,"),
        "{call}"
    );
}

#[test]
fn the_handle_and_its_calls_document_the_rules_users_hit() {
    let add = expansion(VECTOR_ADD).to_string();
    assert!(
        add.contains("Handle of the GUST kernel `add`, with the typed host API"),
        "{add}"
    );
    assert!(!add.contains("call::<Device>"), "{add}");
    assert!(!add.contains("(D15)"), "{add}");
    // `u32` is spelled by path, so a user's own `u32` cannot shadow it.
    assert!(
        add.contains("__gust_element_count : :: core :: primitive :: u32"),
        "{add}"
    );

    let nothing = expansion(
        "mod empty { #[kernel] pub fn nothing(id: SV_DispatchThreadID) { let i = id.x; if i < 1u32 {} } }",
    )
    .to_string();
    assert!(nothing.contains("call::<Device>(..)"), "{nothing}");

    let uniform = expansion(UNIFORM_KERNEL).to_string();
    assert!(
        uniform
            .contains("one argument per storage buffer or uniform parameter, in parameter order"),
        "{uniform}"
    );
    assert!(!uniform.contains("has no typed"), "{uniform}");
}
