//! Enums and `match` in the macro (slices m9.e1 and m9.e2, D157): the Slang enum and the `switch` of the statement form, the
//! value form of `match` and the integer-literal patterns, their goldens and refusals, and the review of m9.e2.

use crate::{
    diagnostics::{Code, testing::assert_code_for},
    regression_tests::{ORDER_ITEMS, assert_golden, assert_rejected, translate, with_kernel},
};

// ---- Enums and the statement `match` on them (slice m9.e1, M9 plan 2.2, D157) ----

#[test]
fn enums_golden() {
    let source = translate(include_str!("../../../../tests/fixtures/enums.rs")).unwrap();
    assert_golden(
        &source.replace("\r\n", "\n"),
        "enums.slang",
        &include_str!("../../../../tests/fixtures/enums.slang").replace("\r\n", "\n"),
    );
}

const MODE_ENUM: &str = "#[derive(PartialEq, Eq)] pub enum Mode { A, B = 3, C }";

fn with_mode(items: &str, body: &str) -> String {
    with_kernel(&format!("{MODE_ENUM} {items}"), body)
}

#[test]
fn an_enum_is_a_slang_enum_with_its_discriminants_and_a_match_is_a_switch() {
    let source = translate(&with_mode(
        "fn f(m: Mode) -> u32 { let mut o = 1u32; match m { Mode::A => { o += 1u32; } Mode::B | Mode::C => { o += 2u32; } } o }",
        "out[id.x] = f(Mode::C) + (Mode::B as u32);",
    ))
    .unwrap()
    .replace("\r\n", "\n");
    assert!(
        source.contains("enum Mode : uint { A, B = 3, C };"),
        "{source}"
    );
    // Grouped alternatives are adjacent labels of one body; every arm ends in `break`; the scrutinee is written once.
    assert!(
        source.contains(
            "switch (m)\n    {\n        case Mode::A:\n        {\n            (o += uint(1));\n            break;\n        }\n        default:\n        {\n            (o += uint(2));\n            break;\n        }\n    }"
        ),
        "{source}"
    );
    assert!(source.contains("f(Mode::C)"), "{source}");
    assert!(source.contains("uint(Mode::B)"), "{source}");
}

#[test]
fn a_signed_enum_is_an_int_enum_with_negative_discriminants() {
    let source = translate(&with_kernel(
        "#[derive(PartialEq, Eq)] #[repr(i32)] pub enum Sign { Neg = -2, Mid, Pos = 5 }",
        "let s = Sign::Mid; out[id.x] = (s as i32) as u32;",
    ))
    .unwrap();
    assert!(
        source.contains("enum Sign : int { Neg = -2, Mid, Pos = 5 };"),
        "{source}"
    );
    assert!(source.contains("int(s)"), "{source}");
}

#[test]
fn a_match_in_the_tail_of_a_function_with_a_result_ends_in_default_unless_it_has_one() {
    // Measured: WGSL refuses a `switch` whose arms all return when it has no `default` (slangc 41009), and rustc has
    // proven the arms exhaustive, so the last arm is the `default`.
    let tail = "fn g(m: Mode) -> u32 { match m { Mode::A => { return 1u32; } Mode::B => { return 2u32; } Mode::C => { return 3u32; } } }";
    let source = translate(&with_mode(tail, "out[id.x] = g(Mode::A);"))
        .unwrap()
        .replace("\r\n", "\n");
    assert!(
        source.contains("case Mode::B:\n        {\n            return uint(2);\n        }\n        default:\n        {\n            return uint(3);\n        }"),
        "{source}"
    );
    assert!(!source.contains("case Mode::C"), "{source}");
    // With a `_` arm the labels stay; a `break` is not written after a `return`.
    let wild =
        "fn g(m: Mode) -> u32 { match m { Mode::A => { return 1u32; } _ => { return 2u32; } } }";
    let source = translate(&with_mode(wild, "out[id.x] = g(Mode::A);")).unwrap();
    assert!(source.contains("case Mode::A:"), "{source}");
    assert!(!source.contains("break;"), "{source}");
    // Any enum `match` without a `_` ends in `default`, wherever it stands: the last arm's alternatives fold into it.
    let early = "fn g(m: Mode) -> u32 { match m { Mode::A => { return 1u32; } Mode::B | Mode::C => { } } 7u32 }";
    let source = translate(&with_mode(early, "out[id.x] = g(Mode::A);")).unwrap();
    assert!(source.contains("case Mode::A:"), "{source}");
    assert!(source.contains("default:"), "{source}");
    assert!(!source.contains("case Mode::C:"), "{source}");
    // A tail `match` with a trailing `;` (slangc 41009 without the `default`).
    let semicolon = "fn g(m: Mode) -> u32 { match m { Mode::A => { return 1u32; } Mode::B => { return 2u32; } Mode::C => { return 3u32; } }; }";
    let source = translate(&with_mode(semicolon, "out[id.x] = g(Mode::A);")).unwrap();
    assert!(source.contains("default:"), "{source}");
    assert!(!source.contains("case Mode::C"), "{source}");
    // A `match` that is the tail of an arm of a tail `match`: both switches end in `default`.
    let nested = "fn g(m: Mode, n: Mode) -> u32 { match m { Mode::A => { match n { Mode::A => { return 1u32; } Mode::B => { return 2u32; } Mode::C => { return 3u32; } } } _ => { return 4u32; } } }";
    let source = translate(&with_mode(nested, "out[id.x] = g(Mode::A, Mode::B);"))
        .unwrap()
        .replace("\r\n", "\n");
    assert!(source.contains("case Mode::B:"), "{source}");
    assert!(!source.contains("case Mode::C"), "{source}");
    assert_eq!(source.matches("default:").count(), 2, "{source}");
}

#[test]
fn enum_declaration_shapes_outside_the_contract_are_gust_e0122() {
    let cases = [
        // A data-carrying variant, a tuple one and a struct one.
        "#[derive(PartialEq, Eq)] pub enum E { A(u32), B }",
        "#[derive(PartialEq, Eq)] pub enum E { A { x: u32 }, B }",
        // A discriminant that is not an integer literal, and a negative one without a signed repr.
        "#[derive(PartialEq, Eq)] pub enum E { A = 1 + 2, B }",
        "#[derive(PartialEq, Eq)] pub enum E { A = -1, B }",
        "#[derive(PartialEq, Eq)] pub enum E { A = 1.5, B }",
        // `PartialEq` missing, or only another trait derived.
        "pub enum E { A, B }",
        "#[derive(Debug)] pub enum E { A, B }",
        // Generics, no variants, a repr the Slang enum has no type for, manual Clone and Copy, a variant attribute.
        "#[derive(PartialEq, Eq)] pub enum E<T> { A, B }",
        "#[derive(PartialEq, Eq)] pub enum E {}",
        "#[derive(PartialEq, Eq)] #[repr(u8)] pub enum E { A, B }",
        "#[derive(PartialEq, Eq)] #[repr(u32, C)] pub enum E { A, B }",
        "#[derive(PartialEq, Eq, Clone, Copy)] pub enum E { A, B }",
        "#[derive(PartialEq, Eq)] pub enum E { #[default] A, B }",
    ];
    for items in cases {
        assert_rejected(&with_kernel(items, "out[id.x] = id.x;"), Code::EnumShape);
    }
    // Casting to the other integer type, to a float, or a variant to the other integer type.
    for items in [
        "fn f(m: Mode) -> i32 { m as i32 }",
        "fn f(m: Mode) -> f32 { m as f32 }",
        "fn f() -> i32 { Mode::A as i32 }",
        "fn h() -> Mode { Mode::A } fn f() -> i32 { h() as i32 }",
    ] {
        assert_rejected(&with_mode(items, "out[id.x] = id.x;"), Code::EnumShape);
    }
    // The signed enum casts to `i32` only.
    assert_rejected(
        &with_kernel(
            "#[derive(PartialEq, Eq)] #[repr(i32)] pub enum S { A = -1, B } fn f(s: S) -> u32 { s as u32 }",
            "out[id.x] = id.x;",
        ),
        Code::EnumShape,
    );
}

#[test]
fn an_enum_is_never_stored_gust_e0211() {
    // A struct field; an `Option` or `Result` result (a struct field of `Option` type is GUST-E0501 first).
    for items in [
        "pub struct S { pub m: Mode }",
        "fn f() -> Option<Mode> { Some(Mode::A) }",
        "fn f() -> Result<Mode, Mode> { Ok(Mode::A) }",
    ] {
        assert_rejected(&with_mode(items, "out[id.x] = id.x;"), Code::EnumInResource);
    }
    let kernel = |parameter: &str| {
        format!(
            "mod m {{ {MODE_ENUM} #[kernel] pub fn run(id: SV_DispatchThreadID, {parameter}, mut out: RWStructuredBuffer<uint>) {{ out[id.x] = 1u32; }} }}"
        )
    };
    for parameter in [
        "modes: StructuredBuffer<Mode>",
        "mut modes: RWStructuredBuffer<Mode>",
        "setting: Uniform<Mode>",
        // Workgroup memory used to stop at the workgroup shape check (E0210) before the enum check ran.
        "mut scratch: Workgroup<[Mode; 4]>",
    ] {
        assert_rejected(&kernel(parameter), Code::EnumInResource);
    }
}

#[test]
fn a_match_arm_on_an_enum_takes_no_guard_gust_e0418() {
    assert_rejected(
        &with_mode(
            "",
            "match Mode::A { Mode::A if id.x > 1u32 => { out[id.x] = 1u32; } _ => { out[id.x] = 2u32; } }",
        ),
        Code::EnumMatchGuard,
    );
}

#[test]
fn a_break_or_continue_in_an_arm_aimed_at_the_loop_is_gust_e0417() {
    for jump in ["break;", "continue;"] {
        let body = format!(
            "for k in 0u32..4u32 {{ match Mode::A {{ Mode::A => {{ out[id.x] = k; {jump} }} _ => {{ }} }} }}"
        );
        assert_rejected(&with_mode("", &body), Code::JumpInMatchArm);
    }
    // Nested: the arm of an inner `match` still binds to its own `switch`.
    assert_rejected(
        &with_mode(
            "",
            "for k in 0u32..4u32 { match Mode::A { Mode::A => { match Mode::B { Mode::B => { break; } _ => { } } } _ => { } } }",
        ),
        Code::JumpInMatchArm,
    );
    // A `for` inside the arm is its own target; a jump after the `match` is the loop target.
    translate(&with_mode(
        "",
        "for k in 0u32..4u32 { match Mode::A { Mode::A => { for j in 0u32..2u32 { if j == 1u32 { break; } out[id.x] = j; } } _ => { } } if k == 2u32 { break; } }",
    ))
    .unwrap();
}

#[test]
fn other_arm_patterns_scrutinees_and_bodies_of_an_enum_match_are_refused() {
    // A binding, a literal, a wildcard inside `|`, an unknown variant, a repeated variant, an arm after `_`, another enum.
    let arms = [
        "match Mode::A { Mode::A => { } other => { out[id.x] = 1u32; } }",
        "match Mode::A { Mode::A => { } 1u32 => { } _ => { } }",
        "match Mode::A { Mode::A | _ => { } }",
        "match Mode::A { Mode::A => { } Mode::Z => { } _ => { } }",
        "match Mode::A { Mode::A => { } Mode::A => { } _ => { } }",
        "match Mode::A { _ => { } Mode::A => { } }",
        "match Mode::A { Mode::A => { } Other::A => { } _ => { } }",
    ];
    for arm in arms {
        assert_rejected(&with_mode("", arm), Code::MatchPattern);
    }
    // The scrutinee: a field.
    assert_rejected(
        &with_mode("", "match id.x { Mode::A => { } _ => { } }"),
        Code::MatchScrutinee,
    );
    // An arm that is not a block.
    assert_rejected(
        &with_mode(
            "",
            "match Mode::A { Mode::A => out[id.x] = 1u32, _ => { } }",
        ),
        Code::MatchArmBlock,
    );
    // A tail expression in an arm of a statement `match` makes it a value: the typed `let` is the value form (m9.e2).
    assert_rejected(
        &with_mode("", "match Mode::A { Mode::A => { 1u32 } _ => { 2u32 } }"),
        Code::MatchAsValue,
    );
    translate(&with_mode(
        "",
        "let x: u32 = match Mode::A { Mode::A => { 1u32 } _ => { 2u32 } }; out[id.x] = x;",
    ))
    .unwrap();
}

#[test]
fn an_impl_on_an_enum_is_gust_e0121_and_says_why() {
    let source = with_mode(
        "impl Mode { fn one(&self) -> u32 { 1u32 } }",
        "out[id.x] = 1u32;",
    );
    let error = translate(&source).expect_err(&source);
    assert_code_for(&error, Code::ImplForeignType, &source);
    assert!(error.to_string().contains("methods on an enum"), "{error}");
}

#[test]
fn enum_values_are_locals_parameters_and_results_and_compare_with_eq_and_ne() {
    translate(&with_mode(
        "fn pick(m: Mode, n: Mode) -> Mode { if m == n { return n; } if m != Mode::A { return m; } Mode::C }",
        "let m = pick(Mode::A, Mode::B); let n: Mode = Mode::C; if m != n { out[id.x] = pick(n, m) as u32; }",
    ))
    .unwrap();
}

#[test]
fn an_enum_local_is_scoped_to_its_block_loop_and_if_let() {
    // `m as i32` is refused for an unsigned enum and fine for a plain integer, so it tells which one `m` is.
    let cast = "out[id.x] = (m as i32) as u32;";
    // Shadowed in an inner block, a loop or an `if let`, the name is a plain integer there ..
    translate(&with_mode(
        "",
        &format!(
            "let m = Mode::A; {{ let m = 5u32; {cast} }} for m in 0u32..2u32 {{ {cast} }} if let Some(m) = Some(3u32) {{ {cast} }}"
        ),
    ))
    .unwrap();
    // .. and the outer enum is an enum again afterwards.
    for after in [
        "{ let m = 5u32; out[id.x] = m; }",
        "for m in 0u32..2u32 { out[id.x] = m; }",
        "if let Some(m) = Some(3u32) { out[id.x] = m; }",
    ] {
        assert_rejected(
            &with_mode("", &format!("let m = Mode::A; {after} {cast}")),
            Code::EnumShape,
        );
    }
}

#[test]
fn only_variants_of_an_enum_of_the_module_are_two_segment_values() {
    // The emitter prints any two-segment value path as `A::B`; this pins that the validator lets nothing else
    // through: an unknown variant, a path of a type that is no enum of the module, an associated constant.
    for value in ["Mode::Z", "Other::A", "u32::MAX", "f32::INFINITY"] {
        let body = format!("let x = {value}; out[id.x] = 1u32;");
        assert!(translate(&with_mode("", &body)).is_err(), "{value}");
    }
    assert_rejected(
        &with_mode("", "let x = Other::A; out[id.x] = 1u32;"),
        Code::ForeignPath,
    );
    translate(&with_mode("", "let x = Mode::A; out[id.x] = 1u32;")).unwrap();
}

#[test]
fn a_match_of_only_a_wildcard_on_an_enum_is_an_enum_match() {
    let source = translate(&with_mode(
        "",
        "let m = Mode::B; match m { _ => { out[id.x] = 1u32; } }",
    ))
    .unwrap();
    assert!(source.contains("switch (m)"), "{source}");
    assert!(source.contains("default:"), "{source}");
    assert!(!source.contains("case "), "{source}");
    // Not an enum value: the enum message, not the `Result` one.
    assert_rejected(
        &with_mode("", "let n = 3u32; match n { _ => { out[id.x] = 1u32; } }"),
        Code::MatchScrutinee,
    );
}

#[test]
fn a_return_in_an_arm_of_a_helper_is_legal() {
    translate(&with_mode(
        "fn g(m: Mode) -> u32 { match m { Mode::A => { return 1u32; } _ => { } } 0u32 }",
        "out[id.x] = g(Mode::B);",
    ))
    .unwrap();
}

#[test]
fn an_enum_name_that_slang_reserves_is_renamed_in_every_position() {
    // `class` is a Slang keyword: the declaration, the label and the value all go through `emit_name`.
    let source = translate(&with_kernel(
        "#[derive(PartialEq, Eq)] pub enum class { new, other }",
        "let c = class::new; match c { class::new => { out[id.x] = 1u32; } _ => { } }",
    ))
    .unwrap();
    assert!(
        source.contains("case __gust_r_class::__gust_r_new:"),
        "{source}"
    );
    assert!(source.contains("enum __gust_r_class : uint"), "{source}");
}

// ---- The value form of `match` and integer-literal patterns (slice m9.e2, M9 plan 2.2, D157) ----

#[test]
fn match_value_golden() {
    let source = translate(include_str!("../../../../tests/fixtures/match_value.rs")).unwrap();
    assert_golden(
        &source.replace("\r\n", "\n"),
        "match_value.slang",
        &include_str!("../../../../tests/fixtures/match_value.slang").replace("\r\n", "\n"),
    );
}

#[test]
fn a_value_match_declares_the_local_and_assigns_it_in_every_arm() {
    let source = translate(&with_mode(
        "fn f(m: Mode) -> u32 { let w: u32 = match m { Mode::A => 1u32, Mode::B | Mode::C => { let t = m as u32; t * 10u32 } }; w + 1u32 }",
        "out[id.x] = f(Mode::C);",
    ))
    .unwrap()
    .replace("\r\n", "\n");
    // Declared without a value (WGSL zero-initialises it, measured), assigned by each arm; no `_`, so the last arm is
    // the `default` and the assignment is total.
    assert!(
        source.contains("    uint w;\n    // @gust construct: match #0\n    switch (m)\n"),
        "{source}"
    );
    assert!(
        source.contains(
            "case Mode::A:\n        {\n            w = uint(1);\n            break;\n        }"
        ),
        "{source}"
    );
    assert!(
        source.contains("default:\n        {\n            var t = uint(m);\n            w = (t * uint(10));\n            break;\n        }"),
        "{source}"
    );
    assert!(source.contains("return (w + uint(1));"), "{source}");
}

#[test]
fn integer_literal_patterns_become_case_labels_in_both_forms() {
    let source = translate(&with_kernel(
        "",
        "let v = id.x; \
         let a: u32 = match v { 0 => 1u32, 1 | 2u32 => 2u32, 3000000000 => 3u32, 4000000000u32 => 4u32, _ => 5u32 }; \
         let s = v as i32; \
         let b: i32 = match s { -2 => 1i32, -1i32 => 2i32, -2147483648i32 => 3i32, 2147483647 => 4i32, _ => 5i32 }; \
         match v { 7 => { out[id.x] = a; } _ => { out[id.x] = b as u32; } }",
    ))
    .unwrap();
    for label in [
        "case 0:",
        "case 1:",
        "case uint(2):",
        "case uint(3000000000):",
        "case uint(4000000000):",
        "case int(-2):",
        "case int(-1):",
        "case int(-2147483648):",
        "case 2147483647:",
        "case 7:",
    ] {
        assert!(source.contains(label), "{label}\n{source}");
    }
    assert_eq!(source.matches("default:").count(), 3, "{source}");
}

#[test]
fn a_match_that_gives_a_value_outside_a_let_or_without_a_visible_type_is_gust_e0419() {
    for body in [
        // An untyped `let` whose arms show no type (unsuffixed literals, calls, a struct literal), an argument, an
        // operand, an assigned value, a returned value, a bound. An untyped `let` whose arms show a type is accepted
        // (slice m13.matchu, `value_match_untyped.rs`).
        "let x = match id.x { 0 => 1, _ => 2 }; out[id.x] = x as u32;",
        "let x = match id.x { 0 => f(1u32), _ => f(2u32) }; out[id.x] = x;",
        "let p = match id.x { 0 => P { a: 1u32 }, _ => P { a: 2u32 } }; out[id.x] = p.a;",
        "out[id.x] = match id.x { 0 => 1u32, _ => 2u32 };",
        "let x: u32 = f(match id.x { 0 => 1u32, _ => 2u32 }); out[id.x] = x;",
        "let x: u32 = 1u32 + match id.x { 0 => 1u32, _ => 2u32 }; out[id.x] = x;",
        "let mut x = 0u32; x = match id.x { 0 => 1u32, _ => 2u32 }; out[id.x] = x;",
        "for i in 0u32..match id.x { 0 => 1u32, _ => 2u32 } { out[i] = i; }",
        "let m = Mode::A; let x = match m { Mode::A => 1, _ => 2 }; out[id.x] = x as u32;",
        "let x: u32 = (match id.x { 0 => 1u32, _ => 2u32 }) + 1u32; out[id.x] = x;",
    ] {
        assert_rejected(
            &with_mode(
                "pub struct P { pub a: u32 } fn f(v: u32) -> u32 { v }",
                body,
            ),
            Code::ValueMatchForm,
        );
    }
    // `return match ..` in a helper.
    assert_rejected(
        &with_mode(
            "fn g(v: u32) -> u32 { return match v { 0 => 1u32, _ => 2u32 }; }",
            "out[id.x] = g(id.x);",
        ),
        Code::ValueMatchForm,
    );
    // A `Result` match as a value keeps its own code.
    assert_rejected(
        &with_mode(
            "",
            "let r: Result<u32, u32> = Ok(1u32); let x: u32 = match r { Ok(v) => { v } Err(e) => { e } }; out[id.x] = x;",
        ),
        Code::MatchAsValue,
    );
}

#[test]
fn the_pattern_forms_an_integer_match_refuses_are_gust_e0521() {
    let refused = [
        // A range, a binding, a constant, a `bool`, a float, a character.
        "match id.x { 0u32..=3u32 => { } _ => { } }",
        "match id.x { 0 => { } n => { out[id.x] = n; } }",
        "match id.x { 0 => { } u32::MAX => { } _ => { } }",
        "match id.x { 0 => { } true => { } _ => { } }",
        "match id.x { 0 => { } 1.5f32 => { } _ => { } }",
        "match id.x { 0 => { } 'a' => { } _ => { } }",
        // Another integer type, outside the 32-bit range, a negative `u32`.
        "match id.x { 0 => { } 1u8 => { } _ => { } }",
        "match id.x { 0 => { } 5000000000 => { } _ => { } }",
        "match id.x { 0 => { } -1u32 => { } _ => { } }",
        // Repeated, in two spellings, after `_`, or with `_` joined by `|`.
        "match id.x { 1 => { } 1u32 => { } _ => { } }",
        "match id.x { 1 | 2 => { } 2 => { } _ => { } }",
        "match id.x { _ => { } 1 => { } }",
        "match id.x { 1 | _ => { } }",
        // No `_`: no list of literals covers a 32-bit integer.
        "match id.x { 0 => { } 1 => { } }",
        // An enum variant mixed with a literal.
        "match id.x { 0 => { } Mode::A => { } _ => { } }",
        "match Mode::A { Mode::A => { } 0 => { } _ => { } }",
    ];
    for body in refused {
        assert_rejected(&with_mode("", body), Code::MatchPattern);
    }
    // The same patterns in the value form.
    for body in [
        "let x: u32 = match id.x { 0u32..=3u32 => 1u32, _ => 2u32 }; out[id.x] = x;",
        "let x: u32 = match id.x { 0 => 1u32, n => n }; out[id.x] = x;",
        "let x: u32 = match id.x { 0 => 1u32, 1 => 2u32 }; out[id.x] = x;",
        "let x: u32 = match id.x { u32::MAX => 1u32, _ => 2u32 }; out[id.x] = x;",
    ] {
        assert_rejected(&with_mode("", body), Code::MatchPattern);
    }
    // A guard keeps its code.
    assert_rejected(
        &with_mode("", "match id.x { 0 if id.x > 1u32 => { } _ => { } }"),
        Code::EnumMatchGuard,
    );
}

#[test]
fn an_integer_match_takes_any_scrutinee_and_an_enum_match_still_takes_the_few_it_did() {
    translate(&with_mode(
        "fn f(v: u32) -> u32 { v }",
        "match (id.x % 4u32) + f(id.x) { 0 => { out[id.x] = 1u32; } _ => { out[id.x] = 2u32; } }",
    ))
    .unwrap();
    // A path that is no enum of the module is a constant used as a pattern, whatever the scrutinee.
    assert_rejected(
        &with_mode("", "match id.x { Other::A => { } _ => { } }"),
        Code::MatchPattern,
    );
    assert_rejected(
        &with_mode("", "match id.x { Mode::A => { } _ => { } }"),
        Code::MatchScrutinee,
    );
}

#[test]
fn the_arms_of_a_value_match_give_a_value() {
    // Expression arms, block arms with a tail, a nested value `match` as an arm and as a tail, a `return` arm.
    let source = translate(&with_mode(
        "fn f(v: u32, m: Mode) -> u32 { \
            let x: u32 = match v { \
                0 => { return 9u32; } \
                1 => match m { Mode::A => 10u32, _ => 11u32 }, \
                2 => { let y = v + 1u32; match y { 3 => 30u32, _ => 31u32 } } \
                _ => { { v + 5u32 } } \
            }; \
            x + 1u32 }",
        "out[id.x] = f(id.x, Mode::B);",
    ))
    .unwrap()
    .replace("\r\n", "\n");
    // The `return` arm has no `break` after it; the nested `switch`es assign the same local.
    assert!(
        source.contains("            return uint(9);\n        }\n"),
        "{source}"
    );
    assert_eq!(source.matches("x = ").count(), 5, "{source}");
    assert_eq!(source.matches("switch (").count(), 3, "{source}");
    // An arm that gives no value: a block ending in a statement, an empty block.
    for arm in ["0 => { out[id.x] = 1u32; }", "0 => {}"] {
        assert_rejected(
            &with_mode(
                "",
                &format!("let x: u32 = match id.x {{ {arm} _ => 2u32 }}; out[id.x] = x;"),
            ),
            Code::MatchArmBlock,
        );
    }
    // A `break` in an arm aimed at the loop around the `match` binds to the `switch`.
    assert_rejected(
        &with_mode(
            "",
            "for k in 0u32..4u32 { let x: u32 = match k { 0 => { if k > 0u32 { break; } 1u32 } _ => 2u32 }; out[id.x] = x; }",
        ),
        Code::JumpInMatchArm,
    );
}

#[test]
fn a_struct_valued_arm_is_built_in_a_temporary_and_assigned() {
    let source = translate(&with_kernel(
        "pub struct P { pub a: u32, pub b: u32 }",
        "let p: P = match id.x { 0 => P { a: 1u32, b: 2u32 }, _ => { let t = id.x; P { a: t, b: 3u32 } } }; out[id.x] = p.a + p.b;",
    ))
    .unwrap()
    .replace("\r\n", "\n");
    assert!(source.contains("P p;"), "{source}");
    assert!(source.contains("p = __gust_struct_0;"), "{source}");
    assert!(source.contains("p = __gust_struct_1;"), "{source}");
    assert_eq!(source.matches("P __gust_struct_").count(), 2, "{source}");
}

#[test]
fn a_value_match_that_names_its_local_assigns_a_temporary() {
    // The `match` reads the outer `k` (and an arm declares an `x` of its own): assigning the new local directly would
    // read it before it is set, or assign the arm's own variable.
    let source = translate(&with_kernel(
        "",
        "let k = id.x; if k < 100u32 { let k: u32 = match k { 0 => k + 10u32, _ => { let x = 1u32; x + k } }; out[id.x] = k; } \
         let x: u32 = match id.x { 0 => 1u32, _ => { let x = 4u32; x + 1u32 } }; out[id.x] = x;",
    ))
    .unwrap()
    .replace("\r\n", "\n");
    assert!(source.contains("uint __gust_match_2_0;"), "{source}");
    assert!(source.contains("uint k = __gust_match_2_0;"), "{source}");
    assert!(source.contains("uint x = __gust_match_1_2;"), "{source}");
    // A name the `match` does not mention is the target itself.
    let plain = translate(&with_kernel(
        "",
        "let y: u32 = match id.x { 0 => 1u32, _ => 2u32 }; out[id.x] = y;",
    ))
    .unwrap();
    assert!(
        plain.contains("uint y;") && !plain.contains("__gust_match"),
        "{plain}"
    );
}

#[test]
fn a_barrier_in_a_value_arm_is_refused_like_the_statement_form() {
    // D154: an arm is divergent control flow, and the barrier walk reaches the arm of a `let`'s initializer.
    assert_rejected(
        &with_kernel(
            "",
            "let x: u32 = match id.x { 0 => { workgroup_barrier(); 1u32 } _ => 2u32 }; out[id.x] = x;",
        ),
        Code::BarrierPosition,
    );
    assert_rejected(
        &with_kernel("", "match id.x { 0 => { workgroup_barrier(); } _ => { } }"),
        Code::BarrierPosition,
    );
}

#[test]
fn a_value_match_on_an_enum_without_a_wildcard_ends_in_default() {
    let source = translate(&with_mode(
        "fn f(m: Mode) -> u32 { let w: u32 = match m { Mode::A => 1u32, Mode::B => 2u32, Mode::C => 3u32 }; w + 0u32 }",
        "out[id.x] = f(Mode::C);",
    ))
    .unwrap();
    assert_eq!(source.matches("default:").count(), 1, "{source}");
    assert_eq!(source.matches("case ").count(), 2, "{source}");
}

#[test]
fn a_value_match_keeps_the_enum_a_typed_local_holds() {
    // `let m: Mode = match ..` is an enum local: `m as i32` is refused for an unsigned enum, and a later `match m` is fine.
    assert_rejected(
        &with_mode(
            "",
            "let m: Mode = match id.x { 0 => Mode::A, _ => Mode::B }; out[id.x] = (m as i32) as u32;",
        ),
        Code::EnumShape,
    );
    translate(&with_mode(
        "",
        "let m: Mode = match id.x { 0 => Mode::A, _ => Mode::B }; match m { Mode::A => { out[id.x] = 1u32; } _ => { out[id.x] = 2u32; } }",
    ))
    .unwrap();
}

#[test]
fn the_evaluation_order_of_the_value_form_is_the_order_of_the_statements() {
    // Nothing is refused for order (plan 2.2; probe p2): the scrutinee is one expression of the `switch`, an arm's
    // value is one assignment to a fresh local, and an operand that reads a local before a call changes it is read first
    // by Slang (the GPU test executes these against hand-written values).
    translate(&with_kernel(
        ORDER_ITEMS,
        "let mut c = C { n: 5u32 }; \
         let a: u32 = match c.n { 5 => c.n + c.next(), _ => 0u32 }; \
         let b: u32 = match c.next() { 7 => c.next() * 10u32, _ => 0u32 }; \
         out[id.x] = a + b;",
    ))
    .unwrap();
    // The place of an assignment inside an arm keeps E0421.
    assert_rejected(
        &with_kernel(
            ORDER_ITEMS,
            "let mut c = C { n: 5u32 }; let a: u32 = match id.x { 0 => { out[c.next()] = c.next(); 1u32 } _ => 2u32 }; out[id.x] = a;",
        ),
        Code::ForBoundSideEffect,
    );
}

// ---- Review r1 of m9.e2 ----

#[test]
fn a_match_that_gives_a_value_as_the_tail_of_a_function_is_gust_e0419() {
    // S1: the commonest Rust form is the same refusal as the other value positions, with the typed `let` named.
    for items in [
        // An integer match with expression arms, an enum match with expression arms, block arms that end in values.
        "fn f(v: u32) -> u32 { match v { 0 => 1u32, _ => 2u32 } }",
        "fn f(m: Mode) -> u32 { match m { Mode::A => 1u32, _ => 2u32 } }",
        "fn f(m: Mode) -> u32 { match m { Mode::A => { 1u32 } Mode::B | Mode::C => { let t = 3u32; t } } }",
        "fn f(v: u32) -> u32 { match v { 0 => { 1u32 } _ => { 2u32 } } }",
        // One arm gives a value, the other returns.
        "fn f(v: u32) -> u32 { match v { 0 => { return 7u32; } _ => 2u32 } }",
    ] {
        let error = translate(&with_mode(items, "out[id.x] = f(id.x);")).expect_err(items);
        assert_code_for(&error, Code::ValueMatchForm, items);
        assert!(
            error
                .to_string()
                .contains("an untyped `let` whose arms show the type takes it too"),
            "{error}"
        );
    }
    // The e1 statement form stays: a tail `match` whose arms return, or are unit blocks, in a helper and a kernel.
    translate(&with_mode(
        "fn f(m: Mode) -> u32 { match m { Mode::A => { return 1u32; } _ => { return 2u32; } } }",
        "out[id.x] = f(Mode::A);",
    ))
    .unwrap();
    translate(&with_mode(
        "fn f(v: u32) -> u32 { match v { 0 => { return 1u32; } _ => { return 2u32; } } }",
        "out[id.x] = f(id.x);",
    ))
    .unwrap();
    translate(&with_mode(
        "",
        "match Mode::A { Mode::A => { out[id.x] = 1u32; } _ => { out[id.x] = 2u32; } }",
    ))
    .unwrap();
    // The typed `let` form with the local returned is the way.
    translate(&with_mode(
        "fn f(v: u32) -> u32 { let r: u32 = match v { 0 => 1u32, _ => 2u32 }; r }",
        "out[id.x] = f(id.x);",
    ))
    .unwrap();
}

#[test]
fn every_value_position_the_docs_list_is_gust_e0419() {
    for body in [
        // A condition, a struct field, an index, a method argument, a unary operand, a cast, a comparison.
        "if (match id.x { 0 => 1u32, _ => 2u32 }) == 1u32 { out[0u32] = 1u32; }",
        "let p = P { a: match id.x { 0 => 1u32, _ => 2u32 }, b: 0u32 }; out[id.x] = p.a;",
        "out[match id.x { 0 => 1u32, _ => 2u32 }] = 1u32;",
        "let x: u32 = 5u32.wrapping_add(match id.x { 0 => 1u32, _ => 2u32 }); out[id.x] = x;",
        "let x: i32 = -(match id.x { 0 => 1i32, _ => 2i32 }); out[id.x] = x as u32;",
        "let x: f32 = (match id.x { 0 => 1u32, _ => 2u32 }) as f32; out[id.x] = x as u32;",
        "let x: bool = (match id.x { 0 => 1u32, _ => 2u32 }) == 2u32; out[id.x] = x as u32;",
        // As the value of a compound assignment and as the right side of a typed `let` inside another expression.
        "let mut y = 0u32; y += match id.x { 0 => 1u32, _ => 2u32 }; out[id.x] = y;",
        "let t: (u32, u32) = (match id.x { 0 => 1u32, _ => 2u32 }, 1u32); out[id.x] = t.0;",
    ] {
        let source = with_kernel("pub struct P { pub a: u32, pub b: u32 }", body);
        let error = translate(&source).expect_err(body);
        assert!(
            error.to_string().contains("[GUST-E0419]"),
            "{body}: {error}"
        );
    }
}

#[test]
fn a_literal_free_integer_match_names_the_integer_rule_in_gust_e0515() {
    // N3: `match v { _ => .. }` on a `u32` is not an enum match.
    let error = translate(&with_mode(
        "",
        "match id.x + 1u32 { _ => { out[id.x] = 1u32; } }",
    ))
    .expect_err("an _-only match");
    assert_code_for(&error, Code::MatchScrutinee, "an _-only match");
    assert!(error.to_string().contains("`u32` or `i32`"), "{error}");
}

#[test]
fn two_mutating_calls_in_one_arm_and_in_two_struct_fields_run_in_the_order_of_rust() {
    // N4: Slang evaluates binary operands left to right, and the struct literal is assigned field by field in order.
    let source = translate(&with_kernel(
        &format!("{ORDER_ITEMS} pub struct Q {{ pub a: u32, pub b: u32 }}"),
        "let mut c = C { n: 0u32 }; \
         let a: u32 = match id.x { 0 => c.next() * 10u32 + c.next(), _ => 0u32 }; \
         let q: Q = match id.x { 0 => Q { a: c.next(), b: c.next() }, _ => Q { a: 0u32, b: 0u32 } }; \
         out[id.x] = a + q.a + q.b;",
    ))
    .unwrap()
    .replace("\r\n", "\n");
    assert!(
        source.contains("((c.next() * uint(10)) + c.next())")
            || source.contains("c.next() * uint(10)"),
        "{source}"
    );
    let first = source.find("__gust_struct_0.a = c.next()").expect(&source);
    let second = source.find("__gust_struct_0.b = c.next()").expect(&source);
    assert!(first < second, "{source}");
}
