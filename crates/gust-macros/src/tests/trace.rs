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
fn a_store_to_a_field_of_an_element_records_the_field_path_with_index_and_value() {
    let text = traced("agents[i + 1u32].x = a + b;");
    assert!(has(
        &text,
        "{ let __gust_v = a + b; let __gust_i = i + 1u32;"
    ));
    assert!(has(&text, "agents[__gust_i].x = __gust_v;"));
    assert!(has(
        &text,
        &format!("{}\"src/k.rs\"", call("__store_field"))
    ));
    assert!(has(&text, "\"agents\","));
    assert!(has(&text, "\"x\","));
    // The store runs first, then the record, whose value is the temp read before the store.
    assert!(at(&text, "agents[__gust_i].x = __gust_v;") < at(&text, "__store_field("));
    assert!(has(&text, "\"x\", __gust_t)"));
    assert_eq!(text.matches(&squash(call("__store"))).count(), 0, "{text}");
    assert!(!has(&text, "__untraced"), "{text}");
    // A nested path keeps every field, in order, and a tuple field its number.
    let text = traced("agents[i].a.b = v;");
    assert!(has(&text, "agents[__gust_i].a.b = __gust_v;"));
    assert!(has(&text, "\"a.b\","));
    assert!(!has(&text, "__untraced"), "{text}");
    let text = traced("agents[i].0.y = v;");
    assert!(has(&text, "agents[__gust_i].0.y = __gust_v;"));
    assert!(has(&text, "\"0.y\","));
    // A compound store reads the field back after it.
    let text = traced("agents[i].x += 2u32;");
    assert!(has(&text, "agents[__gust_i].x += __gust_v;"));
    assert!(has(&text, "::gust::trace::__Probe(&(agents[__gust_i].x))"));
    assert!(has(&text, "\"x\","));
    assert!(!has(&text, "__untraced"), "{text}");
}

#[test]
fn a_texture_store_runs_each_operand_once_in_order_and_records_texel_and_value() {
    let text = traced("tex.store(i + 1u32, j, a + b);");
    assert!(has(
        &text,
        "{ let __gust_x = i + 1u32; let __gust_y = j; let __gust_v = a + b;"
    ));
    // The store runs as written on the temporaries, then the event follows it.
    assert!(has(&text, "tex.store(__gust_x, __gust_y, __gust_v);"));
    assert!(has(
        &text,
        &format!("{}\"src/k.rs\"", call("__texture_store"))
    ));
    assert!(has(&text, "\"tex\","));
    assert!(at(&text, "tex.store(__gust_x") < at(&text, "__texture_store("));
    assert!(has(&text, "__gust_xt, __gust_yt, __gust_t)"));
    assert!(!has(&text, "__untraced"), "{text}");
    // A braceless `match` arm body is walked the same way.
    let text = traced("match m { 0u32 => tex.store(i, j, v), _ => {} }");
    assert!(has(&text, "tex.store(__gust_x, __gust_y, __gust_v);"));
    assert!(has(&text, "__texture_store("));
    assert!(!has(&text, "__untraced"), "{text}");
    // Other method calls, a store with another arity and a receiver that is not a name stay untraced.
    for source in [
        "x.step();",
        "tex.store(1u32, 2u32);",
        "a.b.store(1u32, 2u32, 3u32);",
    ] {
        let text = traced(source);
        assert!(
            untraced_with(&text, "a statement the walker does not read"),
            "{source}: {text}"
        );
        assert_eq!(text.matches(&squash(call("__texture_store"))).count(), 0);
    }
}

#[test]
fn a_plain_element_store_keeps_its_old_call_and_a_local_struct_field_stays_an_assign() {
    let text = traced("out[i].x = 1u32; out[i] = 2u32; p.x = 3u32;");
    assert_eq!(text.matches(&squash(call("__store_field"))).count(), 1);
    assert_eq!(text.matches(&squash(call("__store"))).count(), 1);
    assert_eq!(text.matches(&squash(call("__assign"))).count(), 1);
    assert!(!has(&text, "__untraced"), "{text}");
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
fn an_arm_that_is_an_if_a_match_or_a_loop_keeps_its_value_with_no_semicolon() {
    // Legal Rust whose value is dropped: the arms agree only if the walked arm stays the block's tail. (The macro test
    // reads the parsed function, not the module, so it does not say whether the validator admits the form.)
    let text = traced("match m { 0u32 => if c { 1u32 } else { 2u32 }, _ => 0u32 };");
    assert_eq!(text.matches(&squash(call("__arm"))).count(), 2, "{text}");
    // The `if` ends its arm (its branches carry an `Untraced` event of their own before the value).
    assert!(text.contains("2u32}}},_=>"), "{text}");
    assert!(!text.contains("2u32}};"), "{text}");
    let text = traced("match m { 0u32 => match n { 0u32 => 5u32, _ => 6u32 }, _ => 0u32 };");
    assert!(text.contains("6u32}}}"), "{text}");
    assert!(!text.contains("6u32}};"), "{text}");
    let text = traced("match m { 0u32 => loop { break; }, _ => { } }");
    assert!(has(&text, "loop { break ; } }"), "{text}");
    assert!(!has(&text, "loop { break ; } ; }"), "{text}");
    // An assignment, a `while` and a `for` still end in `;`, as before.
    let text = traced("match m { 0u32 => x = 1u32, _ => { } }");
    assert!(has(&text, "x = 1u32 ; "), "{text}");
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
        "out[i].x[j] = 1.0f32;",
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
    // No `cfg` on the impl, so the type prints wherever a traced kernel holds it (none holds a derived type today).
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

/// Kernels with a sampled texture and a sampler, a storage texture and a write-only texture (m15.texcap lifts the
/// exclusion of the traced copy for them).
const TEXTURES: &str = "mod pics {\n #[kernel(workgroup_size(8, 1, 1))]\n pub fn sampled(id: SV_DispatchThreadID, tex: Texture2D<Vec4>, smp: Sampler, mut out: RWStructuredBuffer<Vec4>) {\n  let i = id.x;\n  if i < out.len() {\n   let v = tex.load(i, 0u32);\n   out[i] = v + tex.sample(smp, 0.5f32, 0.5f32);\n  }\n }\n #[kernel(workgroup_size(8, 1, 1))]\n pub fn stored(id: SV_DispatchThreadID, mut tex: StorageTexture2D<R32Uint>) {\n  let v = tex.load(id.x, 0u32);\n  tex.store(id.x, 0u32, v + 1u32);\n }\n #[kernel(workgroup_size(8, 1, 1))]\n pub fn written(id: SV_DispatchThreadID, mut out: WriteTexture2D<Rgba16Float>) {\n  out.store(id.x, 0u32, Vec4::splat(1.0f32));\n }\n}";

#[test]
fn with_the_switch_on_a_texture_kernel_has_a_traced_copy_and_with_it_off_none() {
    let on = {
        let _on = crate::slang::debug::force_switch(true);
        expansion(TEXTURES, Profile::Other)
    };
    for name in ["sampled", "stored", "written"] {
        assert!(
            on.contains(&format!("fn__gust_trace_{name}(")),
            "{name}: {on}"
        );
    }
    assert_eq!(on.matches(".with_trace(__gust_replay_traced)").count(), 3);
    assert!(on.contains("capture_texture_sampled"), "{on}");
    let off = {
        let _off = crate::slang::debug::force_switch(false);
        expansion(TEXTURES, Profile::Other)
    };
    for word in ["__gust_trace", "with_trace", "TraceValue"] {
        assert!(!off.contains(word), "{word} in the switch-off expansion");
    }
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
    // The impl has no `cfg` of its own, so the type prints wherever a traced kernel holds it.
    assert!(!row.contains("gust_dual") && !row.contains("cfg(test)"));
    let mode = squash(crate::gpu_enum::derive(MODE.parse().unwrap()));
    assert!(
        mode.contains("impl::gust::trace::TraceValueforMode"),
        "{mode}"
    );
    assert!(mode.contains(&squash("Self::C => ::std::string::String::from(\"C\")")));
    assert!(!mode.contains("gust_dual"));
}

// ---- Rule 1 of the spike: with the switch unset every expansion is main's ----

/// The kernels of the spike's correctness test, as the macro sees them: a struct and a branch, a loop, a helper, a
/// `gpu_log!` and `gpu_assert!` kernel, and a `cpu = "unsupported"` kernel.
const CORPUS: &[(&str, &str)] = &[
    (
        "agents",
        "mod agents {\n pub struct Particle { pub pos: float, pub vel: float, pub tag: uint }\n #[kernel(workgroup_size(64, 1, 1))]\n pub fn step(id: SV_DispatchThreadID, input: StructuredBuffer<Particle>, mut out: RWStructuredBuffer<Particle>) {\n  let i = id.x;\n  if i < out.len() && i < input.len() {\n   let p = input[i];\n   let d = Vec2::new(p.pos, p.vel);\n   let q = Particle { pos: d.x + d.y, vel: p.vel, tag: p.tag + 1u32 };\n   if p.vel > 1.0f32 {\n    out[i] = Particle { pos: q.pos, vel: 1.0f32, tag: q.tag };\n   } else {\n    out[i] = q;\n   }\n  }\n }\n}",
    ),
    (
        "sums",
        "mod sums {\n #[kernel(workgroup_size(64, 1, 1))]\n pub fn eight(id: SV_DispatchThreadID, input: StructuredBuffer<uint>, mut out: RWStructuredBuffer<uint>) {\n  let i = id.x;\n  if i < out.len() && i < input.len() {\n   let mut acc = 0u32;\n   for k in 0u32..8u32 {\n    acc += k * input[i];\n   }\n   out[i] = acc;\n  }\n }\n}",
    ),
    (
        "shares",
        "mod shares {\n fn share(total: uint, n: uint) -> uint {\n  if n == 0u32 { 0u32 } else { total / n }\n }\n #[kernel(workgroup_size(64, 1, 1))]\n pub fn split(id: SV_DispatchThreadID, input: StructuredBuffer<uint>, mut out: RWStructuredBuffer<uint>) {\n  let i = id.x;\n  if i < out.len() && i < input.len() {\n   let t = input[i];\n   let r = share(t, i % 4u32);\n   out[i] = r;\n  }\n }\n}",
    ),
    (
        "logged",
        "mod logged {\n #[kernel(workgroup_size(64, 1, 1))]\n pub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<uint>) {\n  let i = id.x;\n  gpu_log!(\"v {u}\", i);\n  gpu_assert!(i < 1000u32);\n  out[i] = 1u32;\n }\n}",
    ),
    (
        "untwinned",
        "mod untwinned {\n #[kernel(workgroup_size(64, 1, 1), cpu = \"unsupported\")]\n pub fn zero(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<uint>) {\n  let i = id.x;\n  if i < out.len() { out[i] = 0u32; }\n }\n}",
    ),
];

/// FNV-1a of the expansion of each corpus module with the switch off, taken on main before the traced copy existed
/// (the `Other` profile, then the `cpu` profile). To re-pin after a change of main's expansion that is not the trace's:
/// set the switch off, print `fnv` of `raw_expansion` for each row and profile (the `dump_hashes` recipe: a throwaway
/// test with `eprintln!`), check on the commit before the change that the old values matched, and paste the new ones.
/// Re-pinned once (m15.texcap, T7): the four `Other` values of the twinned kernels moved for one doc sentence of the
/// generated `capture` ("Textures and samplers are not supported yet." became false); the `cpu` values and the
/// untwinned row did not move.
/// Re-pinned again (m15.indlen): the same four `Other` values moved for one added doc sentence of the generated `capture`
/// (a buffer bound with `gust::Independent` is copied whole); the `cpu` values and the untwinned row did not move.
const MAIN_HASHES: &[(&str, u64, u64)] = &[
    ("agents", 0xeabf_7ffc_5cf3_fcd2, 0x5817_1393_408f_5ce2),
    ("sums", 0xab6e_ed3f_9e4c_11e4, 0xe1b1_69c8_2b9d_0a21),
    ("shares", 0xd7cf_a4d7_562c_d7f5, 0x723a_2401_7e9f_aae5),
    ("logged", 0xdcf1_1c73_6f2d_dc73, 0x92f1_15a0_e1b5_7e62),
    ("untwinned", 0x54be_8790_7e2a_2bf0, 0xd322_f35e_388b_204e),
];

fn fnv(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// The expansion as the compiler's token printer spells it, white space kept.
fn raw_expansion(source: &str, profile: Profile) -> String {
    let module: syn::ItemMod = crate::diagnostics::testing::parse_str(source).unwrap();
    expand_in(module, &environment(), profile)
        .unwrap_or_else(|error| panic!("{error}"))
        .to_string()
}

#[test]
fn with_the_switch_off_every_expansion_is_mains() {
    let _off = crate::slang::debug::force_switch(false);
    for (name, source) in CORPUS {
        let (_, other, cpu) = *MAIN_HASHES.iter().find(|row| row.0 == *name).unwrap();
        let text = raw_expansion(source, Profile::Other);
        assert!(!text.contains("__gust_trace") && !text.contains("with_trace"));
        assert_eq!(fnv(&text), other, "{name} changed with the switch off");
        let text = raw_expansion(source, Profile::Cpu);
        assert_eq!(fnv(&text), cpu, "{name} (cpu) changed with the switch off");
    }
}

#[test]
fn the_switch_on_adds_the_traced_copy_to_a_twinned_kernel_only() {
    let _on = crate::slang::debug::force_switch(true);
    for (name, source) in CORPUS {
        let text = raw_expansion(source, Profile::Other);
        assert_eq!(
            text.contains("__gust_trace_"),
            *name != "untwinned",
            "{name}"
        );
        let cpu = raw_expansion(source, Profile::Cpu);
        assert!(!cpu.contains("__gust_trace"), "{name} (cpu)");
    }
}

// ---- m15.gentrace: a `#[gpu_fn]` kernel and the instances of a generic kernel are traced like a written one ----

/// A free `#[gpu_fn]` function, expanded as the attribute macro does.
const MAP: &str = "pub fn scale(a: f32, x: f32) -> f32 { a * x }";

/// A `#[gpu_module]` module with a generic kernel and two declared instances.
const INSTANCES: &str = "mod pools {\n pub trait Key { fn key(&self) -> u32; }\n pub struct KeyA { pub ty: u32 }\n pub struct KeyB { pub ty: u32, pub grp: u32 }\n impl Key for KeyA { fn key(&self) -> u32 { self.ty } }\n impl Key for KeyB { fn key(&self) -> u32 { self.ty * 16u32 + self.grp } }\n #[kernel(workgroup_size(64, 1, 1), instances(place_a(K = KeyA), place_b(K = KeyB)))]\n pub fn place<K: Key + Copy>(id: SV_DispatchThreadID, rows: StructuredBuffer<K>, mut keys: RWStructuredBuffer<u32>) {\n  let i = id.x;\n  if i < rows.len() {\n   let row: K = rows[i];\n   keys[i] = row.key();\n  }\n }\n}";

fn map_expansion(profile: Profile) -> String {
    let item: TokenStream = MAP.parse().unwrap();
    squash(crate::gpu_impl_with(TokenStream::new(), item, profile).to_string())
}

#[test]
fn a_gpu_fn_kernel_has_a_traced_copy_under_the_switch_and_none_without_it() {
    let on = {
        let _on = crate::slang::debug::force_switch(true);
        map_expansion(Profile::Other)
    };
    assert!(on.contains("fn__gust_trace_map_kernel("), "{on}");
    assert_eq!(on.matches(".with_trace(__gust_replay_traced)").count(), 1);
    // The generator's marker is stripped from the traced copy, and its scaffold is walked like any statement: the
    // result of the call is a `let`, and the store into the output is a `store` event.
    assert!(!on.contains("__gust_generated"), "{on}");
    assert!(on.contains(&squash("\"__gust_r\"")), "{on}");
    assert!(on.contains(&call("__store")), "{on}");
    // The `cpu` profile has no `capture`, so no traced copy.
    let cpu = {
        let _on = crate::slang::debug::force_switch(true);
        map_expansion(Profile::Cpu)
    };
    assert!(!cpu.contains("__gust_trace"), "{cpu}");
    // Without the switch there is no trace text at all.
    let _off = crate::slang::debug::force_switch(false);
    for profile in [Profile::Other, Profile::Cpu] {
        let off = map_expansion(profile);
        for word in ["__gust_trace", "with_trace", "gust::trace", "TraceValue"] {
            assert!(!off.contains(word), "{word} in the {profile:?} expansion");
        }
    }
}

#[test]
fn each_instance_of_a_generic_kernel_has_its_own_traced_copy() {
    let _on = crate::slang::debug::force_switch(true);
    let text = expansion(INSTANCES, Profile::Other);
    for name in ["place_a", "place_b"] {
        assert!(text.contains(&format!("fn__gust_trace_{name}(")), "{text}");
    }
    // The generic original has no traced copy, no handle and no capture.
    assert!(!text.contains("fn__gust_trace_place("), "{text}");
    assert_eq!(text.matches(".with_trace(__gust_replay_traced)").count(), 2);
    let _off = crate::slang::debug::force_switch(false);
    assert!(!expansion(INSTANCES, Profile::Other).contains("__gust_trace"));
}

// ---- m15.fnbody (D409): the function a `#[gpu_fn]` kernel calls has a traced copy under the switch ----

/// `source` (a `#[gpu_fn]` function, free) expanded with the switch on.
fn fn_expansion_on(source: &str) -> String {
    let _on = crate::slang::debug::force_switch(true);
    let item: TokenStream = source.parse().unwrap();
    squash(crate::gpu_impl_with(TokenStream::new(), item, Profile::Other).to_string())
}

/// The `__return` events of the expansion (the kernel's scaffold records none).
fn returns(text: &str) -> usize {
    text.matches(&squash(call("__return"))).count()
}

#[test]
fn the_traced_kernel_calls_a_traced_copy_of_the_function_and_the_tail_value_is_a_return_event() {
    let on = fn_expansion_on("pub fn scale(a: f32, x: f32) -> f32 { let p = a * x; p + 1.0f32 }");
    assert!(on.contains("fn__gust_trace_scale("), "{on}");
    // Only the call of the traced kernel is redirected: the ordinary kernel still calls the function.
    assert_eq!(on.matches("let__gust_r=__gust_trace_scale(").count(), 1);
    assert_eq!(on.matches("let__gust_r=scale(").count(), 1, "{on}");
    // The statement of the body is an event, the tail value is one `return` with its value, and the tail is not
    // `Untraced`.
    assert!(has(&on, "\"p\",{"), "{on}");
    assert_eq!(returns(&on), 1, "{on}");
    assert!(!on.contains(&squash("a statement the walker does not read")));
    // The copy is gated like the traced kernel.
    assert!(on.contains(&squash(
        "#[cfg(any(test, gust_dual))] #[allow(unused, unreachable_code)] fn __gust_trace_scale"
    )));
}

#[test]
fn a_tail_if_and_an_early_return_each_record_their_value_as_a_return_event() {
    let branch =
        fn_expansion_on("pub fn pick(a: f32, x: f32) -> f32 { if a > x { a } else { x } }");
    assert_eq!(returns(&branch), 2, "{branch}");
    assert!(has(&branch, "\"if\",\"a > x\""), "{branch}");
    let chained = fn_expansion_on(
        "pub fn pick(a: f32, x: f32) -> f32 { if a > x { a } else if a < x { x } else { 0.0f32 } }",
    );
    assert_eq!(returns(&chained), 3, "{chained}");
    // A `match` that gives a value cannot be the tail of a function (GUST-E0419), so no tail `match` arrives.
    let matched = fn_expansion_on(
        "pub fn pick(n: u32, x: f32) -> f32 { match n { 0u32 => x, _ => 0.0f32 } }",
    );
    assert!(matched.contains("GUST-E0419"), "{matched}");
    let early = fn_expansion_on("pub fn pick(a: f32, x: f32) -> f32 { if a > x { return a; } x }");
    assert_eq!(returns(&early), 2, "{early}");
}

#[test]
fn a_tuple_and_a_bool_result_have_a_traced_copy_and_the_call_binds_as_before() {
    let tuple = fn_expansion_on("pub fn split(a: f32) -> (f32, u32) { (a * 2.0f32, 1u32) }");
    assert!(tuple.contains("fn__gust_trace_split("), "{tuple}");
    assert!(
        tuple.contains("let(__gust_r0,__gust_r1)=__gust_trace_split("),
        "{tuple}"
    );
    assert_eq!(returns(&tuple), 1, "{tuple}");
    let boolean =
        fn_expansion_on("pub fn both(n: u32, flag: bool) -> bool { (n & 1u32) == 0u32 && flag }");
    assert!(
        boolean.contains("let__gust_r=__gust_trace_both("),
        "{boolean}"
    );
    assert_eq!(returns(&boolean), 1, "{boolean}");
}

#[test]
fn an_in_module_gpu_fn_has_a_traced_function_copy() {
    let _on = crate::slang::debug::force_switch(true);
    let source = "mod maps { #[gpu_fn] pub fn mscale(a: f32, x: f32) -> f32 { a * x } }";
    let item: TokenStream = source.parse().unwrap();
    let on = squash(crate::gpu_impl_with(TokenStream::new(), item, Profile::Other).to_string());
    assert!(on.contains("fn__gust_trace_mscale("), "{on}");
    assert!(on.contains("let__gust_r=__gust_trace_mscale("), "{on}");
    assert_eq!(returns(&on), 1, "{on}");
}

#[test]
fn a_written_kernels_helper_has_no_traced_copy_and_with_the_switch_off_there_is_none_at_all() {
    let _on = crate::slang::debug::force_switch(true);
    let source = "mod demo {\n fn twice(x: u32) -> u32 { x * 2u32 }\n #[kernel(workgroup_size(64, 1, 1))]\n pub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {\n  let i = id.x;\n  if i < out.len() {\n   let v = twice(i);\n   out[i] = v;\n  }\n }\n}";
    let on = expansion(source, Profile::Other);
    assert!(on.contains("fn__gust_trace_run("), "{on}");
    assert!(!on.contains("__gust_trace_twice"), "{on}");
    let _off = crate::slang::debug::force_switch(false);
    let off = fn_expansion_off("pub fn scale(a: f32, x: f32) -> f32 { a * x }");
    for word in ["__gust_trace", "with_trace", "gust::trace", "__return"] {
        assert!(!off.contains(word), "{word} in the switch-off expansion");
    }
}

/// `source` expanded with the switch off.
fn fn_expansion_off(source: &str) -> String {
    let _off = crate::slang::debug::force_switch(false);
    let item: TokenStream = source.parse().unwrap();
    squash(crate::gpu_impl_with(TokenStream::new(), item, Profile::Other).to_string())
}

#[test]
fn the_traced_function_copy_is_the_rust_sides_function_in_a_module_with_a_trait() {
    let _on = crate::slang::debug::force_switch(true);
    let source = "mod shapes { pub struct S { pub k: f32 } pub trait Scale { fn apply(&self, a: f32) -> f32; } impl Scale for S { fn apply(&self, a: f32) -> f32 { self.k * a } } #[gpu_fn] pub fn f(s: S, a: f32) -> f32 { Scale::apply(&s, a) } }";
    let item: TokenStream = source.parse().unwrap();
    let on = squash(crate::gpu_impl_with(TokenStream::new(), item, Profile::Other).to_string());
    assert!(!on.contains("compile_error"), "{on}");
    assert!(on.contains("fn__gust_trace_f("), "{on}");
    // The call the user wrote is in the original function and again in its traced copy (the trait desugaring only
    // rewrites the Slang side).
    assert_eq!(on.matches("Scale::apply(&s,a)").count(), 2, "{on}");
}
