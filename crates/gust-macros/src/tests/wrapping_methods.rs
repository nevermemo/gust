//! Wrapping methods and the method table in the macro (slice m7.w and its review round 1; D87): `wrapping_add`,
//! `wrapping_sub`, `wrapping_mul` and `wrapping_neg` lowered to the plain operators, the name, argument-count and
//! type-argument checks, the "not in the dialect" text and the table of accepted methods.

use crate::{
    diagnostics::Code,
    regression_tests::{
        assert_rejected, kernel_with_body, matrix_module, names_in_fn, translate, vector_module,
    },
};

#[test]
fn wrapping_methods_lower_to_the_plain_operators_even_in_a_matrix_module() {
    // The macro sees no types, so `wrapping_neg` is `0 - a` (WGSL has no negation of a `u32`; slangc types the literal
    // as the operand's own type). A plain `*` in the same module goes through the overloads, the wrapping form never.
    let source = translate(&matrix_module(
        "",
        "let a = i.wrapping_mul(7u32); let b = i.wrapping_add(a).wrapping_sub(1u32); let c = a.wrapping_neg(); \
         let d = a * b; out[i] = 1.0;",
    ))
    .unwrap();
    for expected in [
        "var a = (i * uint(7));",
        "var b = ((i + a) - uint(1));",
        "var c = (0 - a);",
        "var d = __gust_mul(a, b);",
    ] {
        assert!(source.contains(expected), "missing `{expected}`:\n{source}");
    }
    // Without a matrix in the module, the same methods give the same text.
    let source = translate(&vector_module(
        "",
        "let a = i.wrapping_mul(7u32); let c = a.wrapping_neg().wrapping_add(2u32); out[i] = 1.0;",
    ))
    .unwrap();
    for expected in ["var a = (i * uint(7));", "var c = ((0 - a) + uint(2));"] {
        assert!(source.contains(expected), "missing `{expected}`:\n{source}");
    }
    assert!(!source.contains("__gust_"), "{source}");
}

#[test]
fn wrapping_methods_are_checked_by_name_and_argument_count() {
    for body in [
        "let y = x.wrapping_add(1u32);",
        "let y = x.wrapping_sub(out[0u32]);",
        "let y = x.wrapping_mul(x).wrapping_mul(3u32);",
        "let y = x.wrapping_neg();",
        "let y = 5u32.wrapping_neg().wrapping_add(x);",
    ] {
        translate(&kernel_with_body(body)).unwrap_or_else(|error| panic!("{body}: {error}"));
    }
    // A wrong argument count is E0304, like the vector and matrix methods.
    for body in [
        "let y = x.wrapping_add();",
        "let y = x.wrapping_add(1u32, 2u32);",
        "let y = x.wrapping_neg(1u32);",
        "let y = x.wrapping_mul();",
    ] {
        assert_rejected(&kernel_with_body(body), Code::BuiltinArguments);
    }
    assert_rejected(
        &kernel_with_body("let y = x.wrapping_add::<u32>(1u32);"),
        Code::BuiltinTypeArguments,
    );
    // Division has no wrapped result for a zero divisor, so neither method exists; nor does anything else with
    // arguments. With no arguments the old code stays.
    for body in [
        "let y = x.wrapping_div(1u32);",
        "let y = x.wrapping_rem(1u32);",
        "let y = x.wrapping_pow(2u32);",
        "let y = x.powi(3);",
        "let y = x.checked_add(1u32);",
        "let y = x.saturating_sub(1u32);",
    ] {
        assert_rejected(&kernel_with_body(body), Code::MethodNotInDialect);
    }
    for body in [
        "let y = x.count_zeros();",
        "let y = x.wrapping_abs();",
        "let y = x.count_ones();",
    ] {
        assert_rejected(&kernel_with_body(body), Code::UnsupportedMethod);
    }
    // A built-in with arguments is still E0304, not "not in the dialect".
    assert_rejected(
        &kernel_with_body("let y = out.len(1u32);"),
        Code::BuiltinArguments,
    );
    assert_rejected(
        &kernel_with_body("let y = id.global_id(1u32);"),
        Code::BuiltinArguments,
    );
}

#[test]
fn the_not_in_the_dialect_text_lists_the_accepted_methods() {
    let error = translate(&kernel_with_body("let y = x.wrapping_div(2u32);")).unwrap_err();
    let text = error.to_string();
    assert!(text.contains("[GUST-E0325]"), "{text}");
    assert!(
        text.contains("`.wrapping_div(..)` is not in the dialect"),
        "{text}"
    );
    for accepted in [
        ".global_id()",
        ".len()",
        ".is_some()",
        ".unwrap_or(default)",
        ".wrapping_add(b)",
        ".wrapping_sub(b)",
        ".wrapping_mul(b)",
        ".wrapping_neg()",
        ".dot(v)",
        ".transpose()",
    ] {
        assert!(text.contains(accepted), "missing `{accepted}`: {text}");
    }
    // The old text said built-ins "do not accept arguments"; that is no longer the message for a non-built-in.
    assert!(!text.contains("do not accept arguments"), "{text}");
    // E0305 lists the same methods.
    let text = translate(&kernel_with_body("let y = x.count_zeros();"))
        .unwrap_err()
        .to_string();
    assert!(
        text.contains("[GUST-E0305]") && text.contains(".wrapping_mul(b)"),
        "{text}"
    );
}

#[test]
fn every_method_table_name_has_an_emitter_arm_and_is_in_the_accepted_text() {
    let validate = include_str!("../validate/tables.rs");
    let math = include_str!("../math_types.rs");
    let accepted = translate(&kernel_with_body("let y = x.count_zeros();"))
        .unwrap_err()
        .to_string();
    let wrapping = names_in_fn(validate, "pub(crate) fn wrapping_arity");
    assert!(wrapping.len() >= 4, "{wrapping:?}");
    for name in &wrapping {
        // `wrapping_arity` knows the name, so the emitter must lower it: an arm missing there would panic.
        let arity = crate::validate::wrapping_arity(name).expect("a table name has an arity");
        let arguments = if arity == 0 { "" } else { "1u32" };
        let body = format!("let y = x.{name}({arguments});");
        let source =
            translate(&kernel_with_body(&body)).unwrap_or_else(|error| panic!("{body}: {error}"));
        assert!(source.contains("var y = ("), "{name}: {source}");
        assert!(
            accepted.contains(&format!(".{name}(")),
            "`.{name}(` is missing from the accepted text: {accepted}"
        );
    }
    // The vector and matrix methods are listed by example (`.mul_vec4(v)`, `.mul_mat4(m)`), so check the stems.
    for name in names_in_fn(math, "pub(crate) fn method_arity") {
        let stem = name.trim_end_matches(|c: char| c.is_ascii_digit());
        assert!(
            accepted.contains(&format!(".{stem}")),
            "`.{name}` is missing from the accepted text: {accepted}"
        );
    }
}

#[test]
fn a_type_argument_on_a_method_outside_the_dialect_reports_the_method() {
    // A name outside the dialect is E0325 (with arguments) or E0305 (without), never the built-ins' E0303.
    assert_rejected(
        &kernel_with_body("let y = x.checked_add::<u32>(1u32);"),
        Code::MethodNotInDialect,
    );
    assert_rejected(
        &kernel_with_body("let y = x.count_zeros::<u32>();"),
        Code::UnsupportedMethod,
    );
    let text = translate(&kernel_with_body("let y = x.checked_add::<u32>(1u32);"))
        .unwrap_err()
        .to_string();
    assert!(!text.contains("built-ins"), "{text}");
    // A dialect method keeps E0303.
    assert_rejected(
        &kernel_with_body("let y = x.wrapping_neg::<u32>();"),
        Code::BuiltinTypeArguments,
    );
}
