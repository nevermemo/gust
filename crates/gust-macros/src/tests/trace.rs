//! The traced copy of a kernel's twin body (m15.t1, `Captured::trace_element`): the walker's output for each statement
//! form and for each form it leaves `Untraced`, the value impls of the module's structs and enums and of the two
//! derives, and the rule that with the switch off none of it exists.
//!
//! The walker is run on a parsed function, not through the module expansion, so the forms the validator would refuse
//! (`if let`, `let else`, `while let`) can be checked too: the traced copy must never fail to build on a form the
//! walker does not read. Output is compared with all white space removed.

use super::*;

/// The tokens of `value` with every white space character removed.
fn squash(value: impl ToString) -> String {
    value
        .to_string()
        .chars()
        .filter(|character| !character.is_whitespace())
        .collect()
}

/// The traced copy of `fn k() { <body> }`, squashed.
fn traced(body: &str) -> String {
    let function: syn::ItemFn =
        crate::diagnostics::testing::parse_str(&format!("fn k() {{ {body} }}")).unwrap();
    squash(traced_copy(
        &function,
        format_ident!("__gust_trace_k"),
        "src/k.rs",
    ))
}

/// Whether `text` (squashed) holds `needle` (squashed).
fn has(text: &str, needle: &str) -> bool {
    text.contains(&squash(needle))
}

/// The squashed call `::gust::trace::<name>(` of a traced copy.
fn call(name: &str) -> String {
    format!("::gust::trace::{name}(")
}

/// Where `needle` first stands in `text`, both squashed.
fn at(text: &str, needle: &str) -> usize {
    text.find(&squash(needle))
        .unwrap_or_else(|| panic!("`{needle}` is not in {text}"))
}

fn untraced_with(text: &str, what: &str) -> bool {
    has(text, &format!("{}\"src/k.rs\"", call("__untraced"))) && has(text, &format!("\"{what}\""))
}

// ---- The statement forms ----

#[test]
fn the_copy_is_the_kernel_with_the_gate_the_name_and_the_file() {
    let text = traced("let a = 1u32;");
    assert!(text.starts_with(
        "#[cfg(any(test,gust_dual))]#[allow(unused,unreachable_code)]fn__gust_trace_k()"
    ));
    assert!(has(&text, "\"src/k.rs\""));
    // With no recorded file the events say so.
    let function: syn::ItemFn =
        crate::diagnostics::testing::parse_str("fn k() { let a = 1u32; }").unwrap();
    let text = squash(traced_copy(&function, format_ident!("__gust_trace_k"), ""));
    assert!(has(&text, "\"<unknown>\""));
}

#[test]
fn a_let_records_each_name_it_binds_in_order() {
    let text = traced("let a = 1u32; let (b, c) = (1u32, 2u32); let d: u32 = 3u32;");
    for name in ["a", "b", "c", "d"] {
        assert!(has(&text, &format!("\"{name}\",{{")), "{name}: {text}");
    }
    assert!(at(&text, "\"a\",{") < at(&text, "\"b\",{"));
    assert!(at(&text, "\"b\",{") < at(&text, "\"c\",{"));
    assert!(at(&text, "\"c\",{") < at(&text, "\"d\",{"));
    assert_eq!(text.matches(&squash(call("__let"))).count(), 4);
    // The value is read through the probe: a type without `TraceValue` prints `<not shown>`, never an error.
    assert!(has(&text, "::gust::trace::__Probe(&(a))"));
}

#[test]
fn a_let_without_a_value_or_with_a_wild_pattern_records_nothing() {
    let text = traced("let a: u32; a = 1u32; let _ = f();");
    assert_eq!(text.matches(&squash(call("__let"))).count(), 0, "{text}");
    // The later assignment is recorded.
    assert!(has(&text, &format!("{}\"src/k.rs\"", call("__assign"))));
}

#[test]
fn an_assignment_to_a_local_or_a_field_records_the_place_after_it() {
    let text = traced("a = 1u32; p.x = 2.0f32; acc += 3u32; p.v.y *= 2.0f32;");
    for place in ["a", "p.x", "acc", "p.v.y"] {
        assert!(has(&text, &format!("\"{place}\",{{")), "{place}: {text}");
    }
    assert_eq!(text.matches(&squash(call("__assign"))).count(), 4);
    // The statement itself comes first, as written.
    assert!(at(&text, "acc += 3u32;") < at(&text, "\"acc\",{"));
}

#[test]
fn a_store_runs_each_operand_once_right_first_and_records_index_and_value() {
    let text = traced("out[i + 1u32] = a + b;");
    assert!(has(
        &text,
        "{ let __gust_v = a + b; let __gust_i = i + 1u32;"
    ));
    assert!(has(&text, "out[__gust_i] = __gust_v;"));
    assert!(has(&text, &format!("{}\"src/k.rs\"", call("__store"))));
    assert!(has(&text, "\"out\","));
    // A compound store reads the element back after it.
    let text = traced("out[i] += 2u32;");
    assert!(has(&text, "out[__gust_i] += __gust_v;"));
    assert!(has(&text, "::gust::trace::__Probe(&(out[__gust_i]))"));
}

#[test]
fn an_if_records_the_value_of_its_condition_and_walks_both_branches() {
    let text = traced("if a < b { x = 1u32; } else if c { x = 2u32; } else { x = 3u32; }");
    assert_eq!(text.matches(&squash(call("__branch"))).count(), 2, "{text}");
    assert!(has(&text, "\"if\",\"a < b\",__gust_c"));
    assert!(has(&text, "\"if\",\"c\",__gust_c"));
    assert_eq!(text.matches(&squash(call("__assign"))).count(), 3);
    // `if false` is not a branch the kernel takes; it is left as written.
    let text = traced("if false { x = 1u32; }");
    assert_eq!(text.matches(&squash(call("__branch"))).count(), 0, "{text}");
}

#[test]
fn a_while_records_its_condition_each_time_and_walks_the_body() {
    let text = traced("while n > 0u32 { n -= 1u32; }");
    assert!(has(&text, "while { let __gust_c = n > 0u32;"));
    assert!(has(&text, "\"while\",\"n > 0u32\",__gust_c"));
    assert_eq!(text.matches(&squash(call("__assign"))).count(), 1);
}

#[test]
fn a_for_records_its_loop_variable_at_the_start_of_each_iteration() {
    let text = traced("for k in 0u32..8u32 { acc += k; }");
    assert!(has(&text, &format!("{}\"src/k.rs\"", call("__iteration"))));
    assert!(at(&text, "\"k\",{") < at(&text, "acc += k;"));
    let text = traced("for (a, b) in pairs { s += a; }");
    assert!(has(&text, "\"a\",{"));
    assert!(has(&text, "\"b\",{"));
    assert_eq!(text.matches(&squash(call("__iteration"))).count(), 2);
}

#[test]
fn a_loop_and_a_block_are_walked_and_break_and_continue_are_left_alone() {
    let text = traced("loop { x = 1u32; if x > 0u32 { break; } continue; } { y = 2u32; }");
    assert!(has(&text, "\"x\",{"));
    assert!(has(&text, "\"y\",{"));
    assert!(has(&text, "break;"));
    assert!(has(&text, "continue;"));
    assert!(!has(&text, "__untraced"), "{text}");
}

#[test]
fn a_return_records_its_value_once_and_returns_it() {
    let text = traced("return 5u32;");
    assert!(has(&text, "let __gust_r = 5u32;"));
    assert!(has(
        &text,
        "::core::option::Option::Some({use ::gust::trace::{__NotShown as _, __Shown as _};"
    ));
    assert!(has(&text, "return __gust_r;"));
    let text = traced("return;");
    assert!(has(&text, "::core::option::Option::None"));
    assert!(has(&text, "return;"));
}

#[test]
fn gpu_assert_records_the_condition_and_then_runs_the_macro_as_written() {
    let text = traced("gpu_assert!(i < 10u32, \"too far\");");
    assert!(has(&text, "let __gust_c: bool = i < 10u32;"));
    assert!(has(&text, "\"i < 10u32\",__gust_c"));
    // The macro is spelled again with its own condition and message, so a failure reads as the twin's.
    assert!(has(&text, "gpu_assert!(i < 10u32, \"too far\");"));
}

#[test]
fn gpu_log_records_its_line_with_each_argument_in_the_value_spelling() {
    let text = traced("gpu_log!(\"cell {u} at {v}\", i, p);");
    assert!(has(&text, "gpu_log!(\"cell {u} at {v}\", i, p);"));
    assert!(has(&text, &format!("{}\"src/k.rs\"", call("__log"))));
    assert!(has(&text, "\"cell {u} at {v}\",&["));
    assert!(has(&text, "::gust::trace::__Probe(&(i))"));
    assert!(has(&text, "::gust::trace::__Probe(&(p))"));
}

// ---- A statement `match` ----

#[test]
fn a_match_records_the_arm_taken_after_its_guard_and_walks_the_arm() {
    let text = traced(
        "match mode { Mode::A => { x = 1u32; } Mode::B | Mode::C if n > 2u32 => { x = 2u32; out[i] = x; } _ => { } }",
    );
    assert_eq!(text.matches(&squash(call("__arm"))).count(), 3, "{text}");
    assert!(has(&text, "\"mode\",\"Mode::A\""));
    assert!(has(&text, "\"mode\",\"Mode::B | Mode::C if n > 2u32\""));
    assert!(has(&text, "\"mode\",\"_\""));
    // The event is the first statement of its arm, ahead of the arm's own events.
    assert!(at(&text, "\"mode\",\"Mode::A\"") < at(&text, "\"x\",{"));
    // The guard is the original one, so the arm taken is the arm the kernel takes.
    assert!(has(&text, "Mode::B | Mode::C if n > 2u32 => {"));
    assert_eq!(text.matches(&squash(call("__assign"))).count(), 2);
    assert_eq!(text.matches(&squash(call("__store"))).count(), 1);
    assert!(!has(&text, "__untraced"), "{text}");
}

#[test]
fn a_match_arm_without_a_block_is_walked_as_its_statement() {
    let text =
        traced("match m { 0u32 => x = 1u32, 1u32 => return, 2u32 => break, _ => y += 1u32, }");
    assert_eq!(text.matches(&squash(call("__arm"))).count(), 4, "{text}");
    assert!(has(&text, "\"x\",{"));
    assert!(has(&text, "\"y\",{"));
    assert!(has(&text, "return;"));
    assert!(has(&text, "break;"));
    assert!(!has(&text, "__untraced"), "{text}");
}

#[test]
fn a_match_arm_that_is_a_value_keeps_its_value_and_says_untraced() {
    let text = traced("match m { 0u32 => helper(x), _ => { } }");
    assert!(untraced_with(&text, "an arm body the walker does not read"));
    // The call stays the block's tail, so the arm still has its value.
    assert!(has(&text, "helper(x) }"));
}

#[test]
fn a_nested_match_walks_its_own_arms_and_one_in_expression_position_stays_out() {
    let text =
        traced("match a { 0u32 => { match b { 1u32 => { x = 1u32; } _ => { } } } _ => { } }");
    assert_eq!(text.matches(&squash(call("__arm"))).count(), 4, "{text}");
    assert!(has(&text, "\"b\",\"1u32\""));
    let text = traced("let v = match m { 0u32 => 1u32, _ => 2u32 };");
    assert_eq!(text.matches(&squash(call("__arm"))).count(), 0, "{text}");
    assert!(has(&text, "match m { 0u32 => 1u32, _ => 2u32 }"));
    // The `let` still shows the value the match gave.
    assert_eq!(text.matches(&squash(call("__let"))).count(), 1);
}

#[test]
fn a_match_at_the_tail_of_the_body_keeps_its_place() {
    let text = traced("x = 1u32; match m { 0u32 => { y = 1u32; } _ => { } }");
    // The `match` is the last item of the body, with no `;` after it: the arm's last statement, the `match`, the `fn`.
    assert!(text.ends_with(";}}}"), "{text}");
    assert!(!has(&text, "__untraced"), "{text}");
}

// ---- The `Untraced` forms ----

/// Every form the walker leaves `Untraced`, with the words its event carries (plan 3.4: a macro test per form).
const UNTRACED: &[(&str, &str)] = &[
    ("let Some(x) = o else { return; };", "let-else"),
    (
        "let S { a } = s;",
        "a `let` pattern the walker does not read",
    ),
    ("if let Some(x) = o { y = x; }", "if let"),
    ("while let Some(x) = o { y = x; }", "while let"),
    ("for Some(a) in rows { y = a; }", "a `for` pattern"),
    ("f(x);", "a statement the walker does not read"),
    ("x.step();", "a statement the walker does not read"),
    (
        "*p = 1u32;",
        "an assignment to a place the walker does not read",
    ),
    (
        "out[i].x = 1.0f32;",
        "an assignment to a place the walker does not read",
    ),
    (
        "(a, b) = (1u32, 2u32);",
        "an assignment to a place the walker does not read",
    ),
    ("debug_note!(x);", "the macro `debug_note!`"),
    ("gpu_log!(fmt, x);", "a `gpu_log!` format"),
    (
        "match m { 0u32 => helper(x), _ => { } }",
        "an arm body the walker does not read",
    ),
];

#[test]
fn each_untraced_form_gets_an_untraced_event_and_keeps_its_statement() {
    for (source, what) in UNTRACED {
        let text = traced(source);
        assert!(untraced_with(&text, what), "{source}: {text}");
    }
}

#[test]
fn an_untraced_form_still_has_its_statement_in_the_copy_as_written() {
    for source in [
        "f(x);",
        "x.step();",
        "debug_note!(x);",
        "if let Some(x) = o { y = x; }",
        "while let Some(x) = o { y = x; }",
        "for Some(a) in rows { y = a; }",
    ] {
        let text = traced(source);
        let head = squash(source.split(['{', '(']).next().unwrap());
        assert!(text.contains(&head), "{source}: {text}");
    }
    // The statements around an untraced form are traced all the same.
    let text = traced("a = 1u32; f(x); b = 2u32;");
    assert!(has(&text, "\"a\",{") && has(&text, "\"b\",{"), "{text}");
}

#[test]
fn an_item_in_the_body_is_left_alone() {
    let text = traced("fn helper(a: u32) -> u32 { a + 1u32 } let y = helper(2u32);");
    assert!(has(&text, "fn helper(a: u32) -> u32 { a + 1u32 }"));
    assert_eq!(text.matches(&squash(call("__let"))).count(), 1);
    assert!(!has(&text, "__untraced"), "{text}");
}

#[test]
fn text_spells_expressions_one_way() {
    let spell = |source: &str| tidy(&source.parse::<TokenStream>().unwrap());
    assert_eq!(
        spell("i<out . len ()&&i<input.len()"),
        "i < out.len() && i < input.len()"
    );
    assert_eq!(spell("p.vel>1.0f32"), "p.vel > 1.0f32");
    assert_eq!(spell("! done && -x < *y"), "!done && -x < *y");
    assert_eq!(spell("a[ i + 1 ] . x"), "a[i + 1].x");
    assert_eq!(spell("f ( a , b ) . 0"), "f(a, b).0");
    assert_eq!(spell("0u32 .. 8u32"), "0u32..8u32");
    assert_eq!(spell("a::b(c)"), "a::b(c)");
    assert_eq!(
        spell("Mode :: B | Mode::C if n>2u32"),
        "Mode::B | Mode::C if n > 2u32"
    );
    assert_eq!(spell("x @ 1 ..= 3"), "x @ 1..=3");
}

// ---- The value impls ----

fn parse_struct(source: &str) -> syn::ItemStruct {
    crate::diagnostics::testing::parse_str(source).unwrap()
}

#[test]
fn a_struct_prints_its_name_and_its_fields_in_declaration_order() {
    let named = squash(value_impl(&parse_struct(
        "struct Particle { pos: f32, vel: f32, tag: u32 }",
    )));
    // No `cfg` on the impl: a library crate's struct is shown in the traced copy of another crate's kernel.
    assert!(named.starts_with("impl::gust::trace::TraceValueforParticle"));
    assert!(named.contains(&squash("\"Particle {{ pos: {}, vel: {}, tag: {} }}\"")));
    assert!(named.find("self.pos").unwrap() < named.find("self.vel").unwrap());
    assert!(named.find("self.vel").unwrap() < named.find("self.tag").unwrap());
    let tuple = squash(value_impl(&parse_struct("struct Pair(f32, u32);")));
    assert!(tuple.contains(&squash("\"Pair({}, {})\"")));
    assert!(tuple.contains("self.0") && tuple.contains("self.1"));
    let unit = squash(value_impl(&parse_struct("struct Marker;")));
    assert!(unit.contains(&squash("String::from(\"Marker\")")));
    // A generic struct has no impl: its layout is not a GPU struct's.
    assert!(value_impl(&parse_struct("struct Wrap<T> { a: T }")).is_empty());
}

#[test]
fn an_enum_prints_its_variant_and_its_fields_if_it_has_any() {
    let plain: syn::ItemEnum =
        crate::diagnostics::testing::parse_str("enum Mode { A, B = 3, C }").unwrap();
    let text = squash(enum_impl(&plain));
    assert!(text.starts_with("impl::gust::trace::TraceValueforMode"));
    for variant in ["A", "B", "C"] {
        assert!(
            text.contains(&squash(format!(
                "Self::{variant} => ::std::string::String::from(\"{variant}\")"
            ))),
            "{variant}: {text}"
        );
    }
    let data: syn::ItemEnum = crate::diagnostics::testing::parse_str(
        "enum Shape { Dot, Circle(f32), Rect { w: f32, h: f32 } }",
    )
    .unwrap();
    let text = squash(enum_impl(&data));
    assert!(text.contains(&squash("\"Circle({})\"")), "{text}");
    assert!(
        text.contains(&squash("\"Rect {{ w: {}, h: {} }}\"")),
        "{text}"
    );
    assert!(text.contains("Self::Rect{w,h}=>"), "{text}");
}

// ---- With the switch off nothing exists; with it on the module and the derives carry the impls ----

fn environment() -> Environment {
    Environment {
        manifest_dir: None,
        export_dir: None,
        package: Some("demo".to_owned()),
        reported_file: None,
    }
}

fn expansion(source: &str, profile: Profile) -> String {
    let module: syn::ItemMod = crate::diagnostics::testing::parse_str(source).unwrap();
    squash(
        expand_in(module, &environment(), profile)
            .unwrap_or_else(|error| panic!("{error}"))
            .to_string(),
    )
}

/// A module with a struct, an enum, a statement `match` on the enum and a kernel in the `cpu` form's reach.
const MODULE: &str = "mod demo {\n #[derive(PartialEq, Eq)]\n pub enum Mode { A, B = 3, C }\n pub struct Row { pub a: float, pub b: uint }\n #[kernel(workgroup_size(64, 1, 1))]\n pub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<Row>) {\n  let i = id.x;\n  let m = Mode::B;\n  if i < out.len() {\n   match m {\n    Mode::A => { out[i] = Row { a: 1.0f32, b: 1u32 }; }\n    Mode::B | Mode::C => { out[i] = Row { a: 2.0f32, b: 2u32 }; }\n   }\n  }\n }\n}";

#[test]
fn with_the_switch_off_the_expansion_has_no_trace_of_the_trace() {
    let _off = crate::slang::debug::force_switch(false);
    for profile in [Profile::Other, Profile::Cpu] {
        let text = expansion(MODULE, profile);
        for word in ["__gust_trace", "with_trace", "gust::trace", "TraceValue"] {
            assert!(!text.contains(word), "{word} in the {profile:?} expansion");
        }
    }
}

#[test]
fn with_the_switch_on_the_module_holds_the_traced_copy_and_the_value_impls() {
    let _on = crate::slang::debug::force_switch(true);
    let text = expansion(MODULE, Profile::Other);
    assert!(text.contains("fn__gust_trace_run("), "{text}");
    assert!(text.contains(".with_trace(__gust_replay_traced)"), "{text}");
    assert!(text.contains("::gust::trace::TraceValueforRow"), "{text}");
    assert!(text.contains("::gust::trace::TraceValueforMode"), "{text}");
    assert!(text.contains(&squash("Self::A => ::std::string::String::from(\"A\")")));
    assert!(text.contains(&squash("\"Row {{ a: {}, b: {} }}\"")));
    assert!(!text.contains(&squash(
        "#[cfg(any(test, gust_dual))] impl ::gust::trace::TraceValue"
    )));
    // The traced copy names the arm taken.
    assert!(
        text.contains(&squash("\"m\",\"Mode::B | Mode::C\"")),
        "{text}"
    );
    // The `cpu` profile has no `capture`, so it has no traced copy and no impls.
    let cpu = expansion(MODULE, Profile::Cpu);
    assert!(
        !cpu.contains("__gust_trace") && !cpu.contains("TraceValue"),
        "{cpu}"
    );
}

const ROW: &str = "#[repr(C)] struct Row { a: f32, b: u32 }";
const MODE: &str = "#[repr(u32)] enum Mode { A, B = 3, C }";

#[test]
fn the_struct_and_enum_derives_add_a_value_impl_under_the_switch_only() {
    let _off = crate::slang::debug::force_switch(false);
    assert!(!squash(crate::gpu_struct::derive(ROW.parse().unwrap())).contains("TraceValue"));
    assert!(!squash(crate::gpu_enum::derive(MODE.parse().unwrap())).contains("TraceValue"));
    drop(_off);
    let _on = crate::slang::debug::force_switch(true);
    let row = squash(crate::gpu_struct::derive(ROW.parse().unwrap()));
    assert!(row.contains("impl::gust::trace::TraceValueforRow"), "{row}");
    assert!(row.contains(&squash("\"Row {{ a: {}, b: {} }}\"")));
    // A library struct is shown in the traced copy of a kernel of another crate: its impl has no `cfg` of its own.
    assert!(!row.contains("gust_dual") && !row.contains("cfg(test)"));
    let mode = squash(crate::gpu_enum::derive(MODE.parse().unwrap()));
    assert!(
        mode.contains("impl::gust::trace::TraceValueforMode"),
        "{mode}"
    );
    assert!(mode.contains(&squash("Self::C => ::std::string::String::from(\"C\")")));
    assert!(!mode.contains("gust_dual"));
}
