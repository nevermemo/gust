//! Scalar math methods in the macro (slices m11.math, m11.math2, m11.math3 and m11.za): the lowered text of every method
//! written by hand, the argument counts, the unsuffixed-literal refusals, the reserved method names, and the rename of a
//! user name that collides with an intrinsic the lowering emits.

use crate::{
    diagnostics::Code,
    regression_tests::{assert_rejected, kernel_with_body, names_in_fn, translate},
};

/// Slice m11.math: the lowered text of every scalar math method, written by hand from the rules of the brief and
/// independent of the emitter's table.
#[test]
fn scalar_math_methods_lower_to_the_slang_intrinsics() {
    for (body, expected) in [
        ("let y = f.abs();", "var y = abs(f);"),
        ("let y = f.min(1.0);", "var y = min(f, 1.0);"),
        ("let y = f.max(1.0);", "var y = max(f, 1.0);"),
        ("let y = f.clamp(0.0, 1.0);", "var y = clamp(f, 0.0, 1.0);"),
        ("let y = f.floor();", "var y = floor(f);"),
        ("let y = f.ceil();", "var y = ceil(f);"),
        ("let y = f.trunc();", "var y = trunc(f);"),
        ("let y = f.sqrt();", "var y = sqrt(f);"),
        ("let y = f.sin();", "var y = sin(f);"),
        ("let y = f.cos();", "var y = cos(f);"),
        ("let y = f.tan();", "var y = tan(f);"),
        ("let y = f.atan();", "var y = atan(f);"),
        ("let y = f.exp();", "var y = exp(f);"),
        ("let y = f.exp2();", "var y = exp2(f);"),
        ("let y = f.log2();", "var y = log2(f);"),
        ("let y = f.ln();", "var y = log(f);"),
        ("let y = f.powf(2.0);", "var y = pow(f, 2.0);"),
        // The receiver is y: `y.atan2(x)` is `atan2(y, x)`.
        ("let y = f.atan2(1.0);", "var y = atan2(f, 1.0);"),
        // Rust's `fract` is `x - x.trunc()`, not Slang's `frac` (`x - floor(x)`), and the receiver is written once.
        ("let y = f.fract();", "var y = __gust_fract(f);"),
        ("let y = x.min(3u32);", "var y = min(x, uint(3));"),
        (
            "let y = x.max(1u32).clamp(2u32, 9u32);",
            "var y = clamp(max(x, uint(1)), uint(2), uint(9));",
        ),
        ("let y = std::f32::consts::PI;", "var y = float(3.1415927);"),
        (
            "let y = core::f32::consts::TAU;",
            "var y = float(6.2831855);",
        ),
        ("let y = std::f32::consts::E;", "var y = float(2.7182817);"),
    ] {
        let source = translate(&kernel_with_body(&format!("let f = 2.5f32; {body}")))
            .unwrap_or_else(|error| panic!("{body}: {error}"));
        assert!(source.contains(expected), "{body}: {source}");
        assert_eq!(
            source.contains("float __gust_fract(float x) { return x - trunc(x); }"),
            body.contains("fract"),
            "{body}: the fract helper is defined exactly when used"
        );
        assert!(!source.contains("frac("), "{body}: {source}");
    }
}

#[test]
fn the_constants_round_trip_as_f32() {
    for (text, value) in [
        ("3.1415927", std::f32::consts::PI),
        ("6.2831855", std::f32::consts::TAU),
        ("2.7182817", std::f32::consts::E),
    ] {
        assert_eq!(text.parse::<f32>().unwrap().to_bits(), value.to_bits());
    }
    // Only these three, and only the `std` and `core` paths.
    for body in [
        "let y = std::f32::consts::LN_2;",
        "let y = f32::consts::PI;",
        "let y = std::f64::consts::PI;",
        "let y = f32::EPSILON;",
    ] {
        assert!(translate(&kernel_with_body(body)).is_err(), "{body}");
    }
}

#[test]
fn every_scalar_math_name_has_an_emitter_arm_and_is_in_the_accepted_text() {
    let validate = include_str!("../validate/tables.rs");
    let accepted = translate(&kernel_with_body("let y = x.count_zeros();"))
        .unwrap_err()
        .to_string();
    let names = names_in_fn(validate, "pub(crate) fn scalar_math_arity");
    assert_eq!(names.len(), 29, "{names:?}");
    for name in &names {
        let arity = crate::validate::scalar_math_arity(name).expect("a table name has an arity");
        let arguments = ["", "1.0", "0.0, 1.0"][arity];
        let body = format!("let f = 2.5f32; let y = f.{name}({arguments});");
        // The emitter panics on a name without an arm, so this fails when one is missing.
        let source =
            translate(&kernel_with_body(&body)).unwrap_or_else(|error| panic!("{body}: {error}"));
        assert!(source.contains("var y = "), "{name}: {source}");
        assert!(
            accepted.contains(&format!(".{name}(")),
            "`.{name}(` is missing from the accepted text: {accepted}"
        );
    }
}

#[test]
fn scalar_math_methods_check_their_argument_counts() {
    for body in [
        "let y = f.sqrt(1.0);",
        "let y = f.min();",
        "let y = f.clamp(1.0);",
        "let y = f.atan2();",
    ] {
        assert_rejected(
            &kernel_with_body(&format!("let f = 2.5f32; {body}")),
            Code::BuiltinArguments,
        );
    }
    assert_rejected(
        &kernel_with_body("let f = 2.5f32; let y = f.sqrt::<f32>();"),
        Code::BuiltinTypeArguments,
    );
}

#[test]
fn an_unsuffixed_integer_literal_operand_of_min_max_and_clamp_is_refused() {
    // Slang types `3` `int`; rustc types it `u32` from the receiver: the two differ (GUST-E0326's trap).
    for body in [
        "let y = x.min(3);",
        "let y = x.max(3);",
        "let y = x.clamp(1, 9u32);",
        "let y = x.clamp(1u32, 9);",
        "let y = x.min((3));",
        "let y = x.min(1 + 2);",
        "let y = 3.min(x);",
    ] {
        assert_rejected(&kernel_with_body(body), Code::UnsuffixedLiteralLet);
    }
    let text = translate(&kernel_with_body("let y = x.min(3);"))
        .unwrap_err()
        .to_string();
    assert!(text.contains("add a suffix"), "{text}");
    // A suffix, an annotation-free float literal and a typed operand are accepted.
    for body in [
        "let y = x.min(3u32);",
        "let f = 2.5f32; let y = f.min(3.0);",
        "let y = x.min(x + 1u32);",
        "let y = x.min(7u32 as u32);",
    ] {
        translate(&kernel_with_body(body)).unwrap_or_else(|error| panic!("{body}: {error}"));
    }
}

#[test]
fn the_names_of_the_scalar_math_methods_are_reserved_for_module_methods() {
    for name in ["abs", "min", "sqrt", "fract", "atan2", "powf", "ln"] {
        let source = format!(
            "mod bad {{ pub struct S {{ pub a: f32 }} impl S {{ pub fn {name}(&self) -> f32 {{ self.a }} }} \
             #[kernel] pub fn run(id: SV_DispatchThreadID) {{}} }}"
        );
        assert_rejected(&source, Code::MethodNameClash);
    }
}

/// How many times `needle` occurs in `text` not preceded by a letter, digit or underscore (so `sqrt(` does not match
/// inside `__gust_r_sqrt(`).
fn count_unprefixed(text: &str, needle: &str) -> usize {
    text.match_indices(needle)
        .filter(|&(at, _)| {
            !text[..at]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_alphanumeric() || c == '_')
        })
        .count()
}

/// Slice m11.za: a user helper, local or parameter named like an intrinsic that the math lowering emits is renamed, and
/// the emitted call still reaches Slang's intrinsic.
#[test]
fn a_user_name_like_a_math_intrinsic_is_renamed_and_the_call_stays_the_intrinsic() {
    let source = "mod m { \
        fn sqrt(x: float) -> float { x } \
        fn f(pow: float) -> float { pow.powf(2.0f32) } \
        #[kernel] fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<float>) { \
            let log = 4.0f32; let a = log.sqrt(); let b = sqrt(a); \
            out[id.x] = b + log.ln() + f(a); } }";
    let text = translate(source).unwrap_or_else(|error| panic!("{error}"));
    // The user helper is declared and called under the renamed spelling.
    assert!(
        text.contains("float __gust_r_sqrt(float x)"),
        "helper declaration:\n{text}"
    );
    assert!(
        text.contains("var b = __gust_r_sqrt(a);"),
        "helper call:\n{text}"
    );
    // The user local and the parameter are renamed.
    assert!(text.contains("var __gust_r_log = "), "local:\n{text}");
    assert!(text.contains("float __gust_r_pow"), "parameter:\n{text}");
    // The method calls are the unqualified intrinsics, with the renamed names as operands.
    assert!(
        text.contains("var a = sqrt(__gust_r_log);"),
        "sqrt call:\n{text}"
    );
    assert!(
        text.contains("log(__gust_r_log)"),
        "ln lowers to log:\n{text}"
    );
    assert!(
        text.contains("pow(__gust_r_pow, "),
        "powf lowers to pow:\n{text}"
    );
    // No unrenamed user spelling is left: every `sqrt(`, `log(` and `pow(` that is not an intrinsic call written by
    // the lowering sits behind the prefix, and no declaration or binding uses the bare name.
    for bare in ["float sqrt(", "var log ", "float pow)", "float pow,"] {
        assert!(!text.contains(bare), "{bare} survived:\n{text}");
    }
    // Exactly one bare call of each: the intrinsic written by the lowering.
    for call in ["sqrt(", "log(", "pow("] {
        assert_eq!(count_unprefixed(&text, call), 1, "{call}:\n{text}");
    }
}

/// Slice m11.za: the intrinsics the emitter writes outside the math methods (bit casts, `countbits`, the subgroup
/// operations, the barrier) are in the rename table too, so a user helper of that name is renamed.
#[test]
fn a_user_helper_named_like_a_bit_or_subgroup_intrinsic_is_renamed() {
    let source = "mod m { \
        fn countbits(x: u32) -> u32 { x } \
        fn asuint(x: u32) -> u32 { x } \
        fn WaveActiveSum(x: u32) -> u32 { x } \
        #[kernel] fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<uint>) { \
            out[id.x] = countbits(asuint(WaveActiveSum(id.x))); } }";
    let text = translate(source).unwrap_or_else(|error| panic!("{error}"));
    for name in ["countbits", "asuint", "WaveActiveSum"] {
        assert!(
            text.contains(&format!("uint __gust_r_{name}(uint x)")),
            "{name} declaration:\n{text}"
        );
        assert_eq!(
            count_unprefixed(&text, &format!("{name}(")),
            0,
            "{name}:\n{text}"
        );
    }
    assert!(
        text.contains("__gust_r_countbits(__gust_r_asuint(__gust_r_WaveActiveSum("),
        "{text}"
    );
}

/// Slice m11.za: the capture case. A user helper `WaveActiveSum` and a user helper `countbits` sit beside the
/// subgroup operations whose lowering writes those names; the user names are renamed and the emitter's own calls stay
/// the bare intrinsics.
#[test]
fn the_emitters_own_subgroup_calls_stay_bare_beside_user_helpers_of_the_same_names() {
    let source = "mod m { \
        fn countbits(x: u32) -> u32 { x } \
        fn WaveActiveSum(x: u32) -> u32 { x } \
        #[kernel(workgroup_size(64, 1, 1), requires(subgroups))] \
        fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<uint>) { \
            let a = WaveActiveSum(id.x); \
            let b = countbits(a); \
            let c = subgroup_add(b); \
            let d = subgroup_count(c > 0u32); \
            out[id.x] = d; } }";
    let text = translate(source).unwrap_or_else(|error| panic!("{error}"));
    for name in ["countbits", "WaveActiveSum"] {
        assert!(
            text.contains(&format!("uint __gust_r_{name}(uint x)")),
            "{name} declaration:\n{text}"
        );
    }
    assert!(
        text.contains("var a = __gust_r_WaveActiveSum(id.x);"),
        "{text}"
    );
    assert!(text.contains("var b = __gust_r_countbits(a);"), "{text}");
    // The emitter's own `WaveActiveSum(` (the lowering of `subgroup_add`) is not renamed, and neither is the
    // `countbits(` in the body of `__gust_subgroup_count`.
    assert_eq!(count_unprefixed(&text, "WaveActiveSum("), 1, "{text}");
    assert!(text.contains("= WaveActiveSum(b);"), "{text}");
    assert_eq!(count_unprefixed(&text, "countbits("), 4, "{text}");
    assert!(text.contains("return countbits(ballot.x)"), "{text}");
}

/// Slice m11.math2 (more math methods for compute kernels): the lowered text of the new methods, written by hand from
/// the rules of the brief. The helpers are defined exactly in a module that calls them.
#[test]
fn the_math2_methods_lower_to_helpers_and_intrinsics() {
    let round = "float __gust_round(float x) { float t = trunc(x); return (abs(x - t) >= 0.5) ? (t + (((asuint(x) >> 31u) != 0u) ? -1.0 : 1.0)) : t; }";
    let signum = "float __gust_signum(float x) { return ((asuint(x) >> 31u) != 0u) ? -1.0 : 1.0; }\nint __gust_signum(int x) { return (x > 0) ? 1 : ((x < 0) ? -1 : 0); }";
    let rem_euclid = [
        "float __gust_fmod(float a, float b) { float x = abs(a); float y = abs(b); float r = x; if (x >= y) { float s = y; for (int i = 0; i < 254 && s <= (r - s); i++) { s = s * 2.0; } bool done = false; for (int j = 0; j < 255; j++) { if (!done) { if (r >= s) { r = r - s; } if (s == y) { done = true; } else { s = s * 0.5; } } } } return ((asuint(a) >> 31u) != 0u) ? -r : r; }",
        "float __gust_rem_euclid(float a, float b) { float r = __gust_fmod(a, b); return (r < 0.0) ? (r + abs(b)) : r; }",
        "int __gust_rem_euclid(int a, int b) { int r = __gust_rem(a, b); return (r < 0) ? (r + abs(b)) : r; }",
        "uint __gust_rem_euclid(uint a, uint b) { return __gust_rem(a, b); }",
    ]
    .join("\n");
    for (body, expected, helper) in [
        ("let y = f.round();", "var y = __gust_round(f);", round),
        ("let y = f.signum();", "var y = __gust_signum(f);", signum),
        ("let y = i.signum();", "var y = __gust_signum(i);", signum),
        // `std` multiplies by the constant: `PI / 180.0` and `57.29577951308232_f32`, as `f32`.
        (
            "let y = f.to_radians();",
            "var y = (f * float(0.017453292));",
            "",
        ),
        (
            "let y = f.to_degrees();",
            "var y = (f * float(57.29578));",
            "",
        ),
        ("let y = f.asin();", "var y = asin(f);", ""),
        ("let y = f.acos();", "var y = acos(f);", ""),
        (
            "let y = f.rem_euclid(3.0);",
            "var y = __gust_rem_euclid(f, 3.0);",
            rem_euclid.as_str(),
        ),
        (
            "let y = x.rem_euclid(3u32);",
            "var y = __gust_rem_euclid(x, uint(3));",
            rem_euclid.as_str(),
        ),
    ] {
        let source = translate(&kernel_with_body(&format!(
            "let f = 2.5f32; let i = -3i32; {body}"
        )))
        .unwrap_or_else(|error| panic!("{body}: {error}"));
        assert!(source.contains(expected), "{body}: {source}");
        for (name, text) in [
            ("__gust_round", round),
            ("__gust_signum", signum),
            ("__gust_rem_euclid", rem_euclid.as_str()),
        ] {
            assert_eq!(
                source.contains(text),
                helper == text,
                "{body}: the `{name}` helper is defined exactly when used: {source}"
            );
        }
        // `rem_euclid` rests on the division helpers, which are defined before it.
        if helper == rem_euclid {
            let rem = source.find("__gust_rem(float a").expect("the rem helper");
            assert!(
                rem < source.find("__gust_rem_euclid(float a").unwrap(),
                "{source}"
            );
        } else {
            assert!(!source.contains("__gust_rem("), "{body}: {source}");
        }
        assert_eq!(
            count_unprefixed(&source, "round("),
            0,
            "{body}: no bare round: {source}"
        );
    }
}

#[test]
fn the_angle_factors_are_the_std_constants() {
    // `core::f32::<impl f32>::to_radians` is `consts::PI / 180.0` and `to_degrees` is `57.2957795130823208767981548141051703_f32`
    // (library/core/src/num/f32.rs of the installed toolchain).
    assert_eq!(
        "0.017453292".parse::<f32>().unwrap().to_bits(),
        (std::f32::consts::PI / 180.0).to_bits()
    );
    assert_eq!(
        "57.29578".parse::<f32>().unwrap().to_bits(),
        "57.2957795130823208767981548141051703"
            .parse::<f32>()
            .unwrap()
            .to_bits()
    );
}

#[test]
fn an_unsuffixed_integer_literal_operand_of_rem_euclid_is_refused() {
    for body in ["let y = x.rem_euclid(3);", "let y = 7.rem_euclid(x);"] {
        assert_rejected(&kernel_with_body(body), Code::UnsuffixedLiteralLet);
    }
    for body in [
        "let y = x.rem_euclid(3u32);",
        "let y = x.rem_euclid(x + 1u32);",
    ] {
        translate(&kernel_with_body(body)).unwrap_or_else(|error| panic!("{body}: {error}"));
    }
    // The argument counts, and the methods that stay refused.
    assert_rejected(
        &kernel_with_body("let y = x.rem_euclid();"),
        Code::BuiltinArguments,
    );
    assert_rejected(
        &kernel_with_body("let y = x.signum(1u32);"),
        Code::BuiltinArguments,
    );
    for body in [
        "let f = 2.5f32; let y = f.powi(2);",
        "let y = x.wrapping_pow(2u32);",
        "let y = x.checked_pow(2u32);",
    ] {
        assert_rejected(&kernel_with_body(body), Code::MethodNotInDialect);
    }
}

#[test]
fn the_names_of_the_math2_methods_are_reserved_for_module_methods() {
    for name in [
        "round",
        "signum",
        "to_radians",
        "to_degrees",
        "asin",
        "acos",
        "rem_euclid",
    ] {
        let source = format!(
            "mod bad {{ pub struct S {{ pub a: f32 }} impl S {{ pub fn {name}(&self) -> f32 {{ self.a }} }} \
             #[kernel] pub fn run(id: SV_DispatchThreadID) {{}} }}"
        );
        assert_rejected(&source, Code::MethodNameClash);
    }
}

/// Slice m11.math2: a user helper named `asin` or `acos` is renamed, so the intrinsic calls of the emitter stay; `sign`
/// is not emitted, so a user `sign` is untouched.
#[test]
fn a_user_helper_named_like_the_math2_intrinsics_is_renamed() {
    let source = "mod m { \
        fn sign(x: float) -> float { x } \
        fn asin(x: float) -> float { x } \
        fn acos(x: float) -> float { x } \
        #[kernel] fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<float>) { \
            let a = 0.5f32; out[id.x] = sign(a) + asin(a) + a.asin() + a.acos() + a.signum(); } }";
    let text = translate(source).unwrap_or_else(|error| panic!("{error}"));
    assert!(text.contains("float sign(float x)"), "{text}");
    assert!(text.contains("float __gust_r_asin(float x)"), "{text}");
    assert!(text.contains("float __gust_r_acos(float x)"), "{text}");
    // One bare `asin(` and one `acos(`: the method calls.
    assert_eq!(count_unprefixed(&text, "asin("), 1, "{text}");
    assert_eq!(count_unprefixed(&text, "acos("), 1, "{text}");
}

/// Slice m11.math3: the lowered text of `hypot`, `mul_add` and the integer `pow`, written by hand from the rules of the
/// brief. A helper is defined exactly in a module that calls it, and `mul_add` is the unqualified `fma` intrinsic.
#[test]
fn the_math3_methods_lower_to_fma_and_helpers() {
    let hypot = "float __gust_hypot(float x, float y) { float m = max(abs(x), abs(y)); float n = min(abs(x), abs(y)); if (m == 0.0) { return 0.0; } float q = n / m; return m * sqrt(1.0 + q * q); }";
    let pow = [
        "uint __gust_pow(uint b, uint e) { uint r = 1u; for (int i = 0; i < 32 && e != 0u; i++) { if ((e & 1u) != 0u) { r = r * b; } e = e >> 1u; if (e != 0u) { b = b * b; } } return r; }",
        "int __gust_pow(int b, uint e) { int r = 1; for (int i = 0; i < 32 && e != 0u; i++) { if ((e & 1u) != 0u) { r = r * b; } e = e >> 1u; if (e != 0u) { b = b * b; } } return r; }",
    ]
    .join("\n");
    for (body, expected, helper) in [
        (
            "let y = f.mul_add(1.5, 2.0);",
            "var y = fma(f, 1.5, 2.0);",
            "",
        ),
        (
            "let y = f.hypot(3.0);",
            "var y = __gust_hypot(f, 3.0);",
            hypot,
        ),
        (
            "let y = x.pow(3u32);",
            "var y = __gust_pow(x, uint(uint(3)));",
            pow.as_str(),
        ),
        (
            "let y = x.pow(2);",
            "var y = __gust_pow(x, uint(2));",
            pow.as_str(),
        ),
        (
            "let y = i.pow(x);",
            "var y = __gust_pow(i, uint(x));",
            pow.as_str(),
        ),
        (
            "let y = (x + 1u32).pow(x);",
            "var y = __gust_pow(((x + uint(1))), uint(x));",
            pow.as_str(),
        ),
    ] {
        let source = translate(&kernel_with_body(&format!(
            "let f = 2.5f32; let i = -3i32; {body}"
        )))
        .unwrap_or_else(|error| panic!("{body}: {error}"));
        assert!(source.contains(expected), "{body}: {source}");
        for (name, text) in [("__gust_hypot", hypot), ("__gust_pow", pow.as_str())] {
            assert_eq!(
                source.contains(text),
                helper == text,
                "{body}: the `{name}` helper is defined exactly when used: {source}"
            );
        }
        // `fma` is the intrinsic, never a helper or a `mad`.
        assert_eq!(
            count_unprefixed(&source, "fma("),
            usize::from(body.contains("mul_add")),
            "{body}: {source}"
        );
    }
}

#[test]
fn the_math3_methods_check_their_argument_counts() {
    for body in [
        "let y = f.hypot();",
        "let y = f.hypot(1.0, 2.0);",
        "let y = f.mul_add(1.0);",
        "let y = f.mul_add();",
        "let y = f.mul_add(1.0, 2.0, 3.0);",
        "let y = x.pow();",
        "let y = x.pow(1u32, 2u32);",
    ] {
        assert_rejected(
            &kernel_with_body(&format!("let f = 2.5f32; {body}")),
            Code::BuiltinArguments,
        );
    }
}

#[test]
fn an_unsuffixed_integer_literal_base_of_pow_is_refused() {
    for body in [
        "let y = 3.pow(x);",
        "let y = (3).pow(x);",
        "let y = (-3).pow(x);",
        "let y = (1 + 2).pow(x);",
    ] {
        assert_rejected(&kernel_with_body(body), Code::UnsuffixedLiteralLet);
    }
    let text = translate(&kernel_with_body("let y = 3.pow(x);"))
        .unwrap_err()
        .to_string();
    assert!(text.contains("add a suffix"), "{text}");
    // A suffix, a typed operand and an unsuffixed literal exponent are accepted.
    for body in [
        "let y = 3u32.pow(x);",
        "let y = (-3i32).pow(x);",
        "let y = x.pow(2);",
        "let y = x.pow(x + 1u32);",
    ] {
        translate(&kernel_with_body(body)).unwrap_or_else(|error| panic!("{body}: {error}"));
    }
}

#[test]
fn the_names_of_the_math3_methods_are_reserved_for_module_methods() {
    for name in ["hypot", "mul_add", "pow"] {
        let source = format!(
            "mod bad {{ pub struct S {{ pub a: f32 }} impl S {{ pub fn {name}(&self) -> f32 {{ self.a }} }} \
             #[kernel] pub fn run(id: SV_DispatchThreadID) {{}} }}"
        );
        assert_rejected(&source, Code::MethodNameClash);
    }
}

/// Slice m11.math3: a user helper, local or parameter named `fma` is renamed, and the call `mul_add` lowers to stays the
/// intrinsic.
#[test]
fn a_user_name_like_fma_is_renamed_and_the_mul_add_call_stays_the_intrinsic() {
    let source = "mod m { \
        fn fma(x: float) -> float { x } \
        #[kernel] fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<float>) { \
            let a = 1.5f32; let b = fma(a); \
            out[id.x] = a.mul_add(b, 2.0) + fma(b); } }";
    let text = translate(source).unwrap_or_else(|error| panic!("{error}"));
    assert!(
        text.contains("float __gust_r_fma(float x)"),
        "helper declaration:\n{text}"
    );
    assert!(
        text.contains("var b = __gust_r_fma(a);"),
        "helper call:\n{text}"
    );
    assert!(text.contains("fma(a, b, 2.0)"), "intrinsic call:\n{text}");
    // Exactly one bare `fma(`: the intrinsic written by the lowering.
    assert_eq!(count_unprefixed(&text, "fma("), 1, "{text}");
    // A user local named `fma` is renamed too.
    let local = "mod m { \
        #[kernel] fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<float>) { \
            let fma = 1.5f32; out[id.x] = fma.mul_add(fma, 2.0); } }";
    let text = translate(local).unwrap_or_else(|error| panic!("{error}"));
    assert!(text.contains("var __gust_r_fma = "), "{text}");
    assert!(
        text.contains("fma(__gust_r_fma, __gust_r_fma, 2.0)"),
        "{text}"
    );
    assert_eq!(count_unprefixed(&text, "fma("), 1, "{text}");
}
