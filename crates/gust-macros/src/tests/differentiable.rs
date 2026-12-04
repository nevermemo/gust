//! `#[differentiable]` on a helper (m15.adsupport, D345; provisional, D344): the text it asks slangc for, the module
//! that has none emitted as it always was, the placement and loop-bound refusals (GUST-E0770, GUST-E0818), and the
//! expansion that leaves the twin an ordinary function.

use proc_macro2::TokenStream;

use crate::{
    diagnostics::Code,
    expand::Profile,
    regression_tests::{assert_rejected, translate, translate_with_lines, with_kernel},
};

const KERNEL: &str = "out[id.x] = id.x;";

/// A helper with a literal-range loop and a division by a variable (so the module defines `__gust_div`).
const LOSS: &str = "#[differentiable] pub fn loss(w: f32, x: f32, y: f32) -> f32 { let mut acc: f32 = 0.0f32; \
    for k in 0u32..4u32 { acc += w * x; } let r = acc / y; r * r }";

/// `items` with the marker removed, which is the same module without it.
fn unmarked(items: &str) -> String {
    items.replace("#[differentiable] ", "")
}

#[test]
fn a_marked_helper_is_differentiable_and_its_loop_has_a_limit() {
    let text = translate(&with_kernel(LOSS, KERNEL)).unwrap();
    assert!(
        text.contains("\n[Differentiable] float loss(float w, float x, float y)\n"),
        "{text}"
    );
    assert!(
        text.contains("    [MaxIters(4)] for (var k = uint(0); k < __gust_end_"),
        "{text}"
    );
    // The scalar row of the division table is marked, and no other row is.
    assert!(
        text.contains("\n[Differentiable] float __gust_div(float a, float b) { return a / b; }\n"),
        "{text}"
    );
    assert!(
        text.contains("\nfloat2 __gust_div(float2 a, float2 b) { return a / b; }\n"),
        "{text}"
    );
    assert!(
        text.contains("\nint __gust_div(int a, int b) { return a / b; }\n"),
        "{text}"
    );
    assert_eq!(text.matches("[Differentiable] ").count(), 2, "{text}");
    assert_eq!(text.matches("[MaxIters(").count(), 1, "{text}");
}

#[test]
fn nothing_else_of_the_text_changes_and_no_line_moves() {
    let marked = translate_with_lines(&with_kernel(LOSS, KERNEL)).unwrap();
    let plain = translate_with_lines(&with_kernel(&unmarked(LOSS), KERNEL)).unwrap();
    // The text with the three additions taken out is the text of the module without the marker, byte for byte.
    let stripped = marked
        .source
        .replace("[Differentiable] ", "")
        .replace("[MaxIters(4)] ", "");
    assert_eq!(stripped, plain.source);
    assert_eq!(marked.source.lines().count(), plain.source.lines().count());
    // The line table is the same: the additions stand on lines the text already had.
    assert_eq!(marked.lines.len(), plain.lines.len());
    assert!(!plain.source.contains("[Differentiable]"));
    assert!(!plain.source.contains("[MaxIters"));
}

#[test]
fn a_loop_of_an_unmarked_helper_keeps_any_bound_and_gets_no_limit() {
    let items = "pub fn count(n: u32) -> u32 { let mut s = 0u32; for k in 0u32..n { s += k; } s } \
                 pub fn four(n: u32) -> u32 { let mut s = n; for k in 0u32..4u32 { s += k; } s }";
    let text = translate(&with_kernel(items, KERNEL)).unwrap();
    assert!(!text.contains("[MaxIters"), "{text}");
    assert!(!text.contains("[Differentiable]"), "{text}");
}

#[test]
fn the_limit_is_the_number_of_trips_and_at_least_one() {
    let items = "#[differentiable] pub fn f(a: f32) -> f32 { let mut s = a; \
                 for i in 2u32..7u32 { s += a; } for j in 4u32..2u32 { s += a; } for m in (0u32)..(3u32) { s += a; } s }";
    let text = translate(&with_kernel(items, KERNEL)).unwrap();
    assert!(text.contains("[MaxIters(5)] for (var i = "), "{text}");
    assert!(text.contains("[MaxIters(1)] for (var j = "), "{text}");
    assert!(text.contains("[MaxIters(3)] for (var m = "), "{text}");
}

#[test]
fn the_float_helpers_a_marked_module_defines_are_differentiable_where_they_can_be() {
    let items = "#[differentiable] pub fn f(a: f32, b: f32) -> f32 { a.fract() * b + a.hypot(b) + a.round() + a.signum() } \
                 pub fn g(a: f32) -> f32 { a.round() }";
    let text = translate(&with_kernel(items, KERNEL)).unwrap();
    assert!(
        text.contains(
            "\n[Differentiable] float __gust_fract(float x) { return x - no_diff(trunc(x)); }\n"
        ),
        "{text}"
    );
    assert!(
        text.contains("\n[Differentiable] float __gust_hypot(float x, float y) {"),
        "{text}"
    );
    // `round` and `signum` are not marked: a call in the marked helper is under `no_diff`, a call elsewhere is not.
    assert!(text.contains("\nfloat __gust_round(float x) {"), "{text}");
    assert!(text.contains("\nfloat __gust_signum(float x) {"), "{text}");
    assert_eq!(
        text.matches("no_diff(__gust_round(a))").count(),
        1,
        "{text}"
    );
    assert_eq!(
        text.matches("no_diff(__gust_signum(a))").count(),
        1,
        "{text}"
    );
    assert!(text.contains("return __gust_round(a);"), "{text}");
    // `f`, `fract` and `hypot`.
    assert_eq!(text.matches("[Differentiable] ").count(), 3, "{text}");
}

#[test]
fn the_same_helpers_are_emitted_as_before_in_a_module_with_no_marker() {
    let items =
        "pub fn f(a: f32, b: f32) -> f32 { a.fract() * b + a.hypot(b) + a.round() + a.signum() }";
    let text = translate(&with_kernel(items, KERNEL)).unwrap();
    assert!(
        text.contains("\nfloat __gust_fract(float x) { return x - trunc(x); }\n"),
        "{text}"
    );
    assert!(
        text.contains("\nfloat __gust_hypot(float x, float y) {"),
        "{text}"
    );
    assert!(!text.contains("no_diff"), "{text}");
    assert!(!text.contains("[Differentiable]"), "{text}");
}

#[test]
fn a_module_that_names_a_matrix_marks_the_scalar_product_and_negation() {
    let items = "pub fn names_a_matrix(_m: Mat2, a: f32) -> f32 { a } \
                 #[differentiable] pub fn t(a: f32, b: f32) -> f32 { -a * b }";
    let text = translate(&with_kernel(items, KERNEL)).unwrap();
    assert!(
        text.contains("\n[Differentiable] float __gust_mul(float a, float b) { return a * b; }\n"),
        "{text}"
    );
    assert!(
        text.contains("\n[Differentiable] float __gust_neg(float a) { return -a; }\n"),
        "{text}"
    );
    assert!(
        text.contains("\nfloat2 __gust_mul(float2 a, float b) { return a * b; }\n"),
        "{text}"
    );
    // `t`, the scalar product and the scalar negation.
    assert_eq!(text.matches("[Differentiable] ").count(), 3, "{text}");
}

#[test]
fn the_marker_is_refused_where_it_is_not_a_plain_helper() {
    let kernel = "mod m { #[differentiable] #[kernel] pub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<uint>) \
                  { out[id.x] = 1u32; } }";
    assert_rejected(kernel, Code::DifferentiablePlacement);
    for items in [
        "pub struct S { pub n: u32 } impl S { #[differentiable] fn get(&self) -> u32 { self.n } }",
        "#[differentiable] pub struct S { pub n: u32 }",
        "#[differentiable(forward)] pub fn f(a: f32) -> f32 { a }",
        "#[differentiable] pub fn f<T: Copy>(a: T) -> T { a }",
    ] {
        assert_rejected(&with_kernel(items, KERNEL), Code::DifferentiablePlacement);
    }
}

#[test]
fn a_loop_of_a_marked_helper_needs_literal_bounds() {
    for items in [
        "#[differentiable] pub fn f(n: u32) -> u32 { let mut s = 0u32; for k in 0u32..n { s += k; } s }",
        "#[differentiable] pub fn f(n: u32) -> u32 { let mut s = 0u32; for k in n..8u32 { s += k; } s }",
        "const N: u32 = 4u32; #[differentiable] pub fn f(a: f32) -> f32 { let mut s = a; for k in 0u32..N { s += a; } s }",
    ] {
        assert_rejected(&with_kernel(items, KERNEL), Code::DifferentiableLoopBound);
    }
}

#[test]
fn nested_loops_and_an_underscore_variable_each_get_their_own_limit() {
    let items = "#[differentiable] pub fn f(a: f32) -> f32 { let mut s = a; \
                 for i in 0u32..3u32 { for _ in 0u32..5u32 { s += a * (i as f32); } for j in 1u32..3u32 { s += a; } } s }";
    let text = translate(&with_kernel(items, KERNEL)).unwrap();
    assert!(text.contains("    [MaxIters(3)] for (var i = "), "{text}");
    assert!(
        text.contains("        [MaxIters(5)] for (var __gust_iter_"),
        "{text}"
    );
    assert!(
        text.contains("        [MaxIters(2)] for (var j = "),
        "{text}"
    );
    assert_eq!(text.matches("[MaxIters(").count(), 3, "{text}");
}

#[test]
fn a_negated_literal_bound_is_a_literal_bound() {
    let items = "#[differentiable] pub fn f(a: f32) -> f32 { let mut s = a; \
                 for i in -4i32..4i32 { s += a; } for j in -6i32..-2i32 { s += a; } \
                 for m in (-(3i32))..(2i32) { s += a; } for n in 3i32..-3i32 { s += a; } s }";
    let text = translate(&with_kernel(items, KERNEL)).unwrap();
    assert!(text.contains("[MaxIters(8)] for (var i = "), "{text}");
    assert!(text.contains("[MaxIters(4)] for (var j = "), "{text}");
    assert!(text.contains("[MaxIters(5)] for (var m = "), "{text}");
    // A reversed range runs no trips and still gets the limit of 1.
    assert!(text.contains("[MaxIters(1)] for (var n = "), "{text}");
}

#[test]
fn an_integer_signum_is_under_no_diff_too() {
    let items = "#[differentiable] pub fn f(a: f32, s: i32) -> f32 { (s.signum() as f32) * a }";
    let text = translate(&with_kernel(items, KERNEL)).unwrap();
    assert!(text.contains("no_diff(__gust_signum(s))"), "{text}");
}

#[test]
fn the_marker_on_other_items_is_refused_where_the_module_names_them() {
    for items in [
        "#[differentiable] pub enum E { A, B }",
        "#[differentiable] pub const N: u32 = 4u32;",
        "pub trait T { #[differentiable] fn f(&self) -> f32; }",
    ] {
        assert_rejected(&with_kernel(items, KERNEL), Code::DifferentiablePlacement);
    }
    // On an `impl` block the attribute list is judged first: GUST-E0115.
    assert_rejected(
        &with_kernel(
            "pub struct S { pub n: u32 } #[differentiable] impl S { fn get(&self) -> u32 { self.n } }",
            KERNEL,
        ),
        Code::UnsupportedAttribute,
    );
    // `#[gpu_fn]` inside a module is refused as GUST-E0716 before the other attribute is looked at.
    assert_rejected(
        &with_kernel(
            "#[gpu_fn] #[differentiable] pub fn f(a: f32) -> f32 { a }",
            KERNEL,
        ),
        Code::NestedGpuFunction,
    );
}

const FIXTURE: &str = include_str!("../../../../tests/fixtures/differentiable.rs");
const GOLDEN: &str = include_str!("../../../../tests/fixtures/differentiable.slang");

#[test]
fn the_fixture_matches_its_golden() {
    // `translate` looks for a kernel named `run`; the fixture's kernel is `grad`, so the steps are written out.
    let module: syn::ItemMod = crate::diagnostics::testing::parse_str(FIXTURE).unwrap();
    crate::validate::validate_module(&module).unwrap();
    let kernel = module
        .content
        .as_ref()
        .unwrap()
        .1
        .iter()
        .find_map(|item| match item {
            syn::Item::Fn(function) if function.sig.ident == "grad" => Some(function),
            _ => None,
        })
        .unwrap();
    let options = crate::expand::kernel_options(kernel)
        .unwrap()
        .expect("a kernel");
    let text = crate::slang::emit_kernel(&module, kernel, options)
        .unwrap()
        .source;
    crate::regression_tests::assert_golden(
        &text.replace("\r\n", "\n"),
        "differentiable.slang",
        &GOLDEN.replace("\r\n", "\n"),
    );
}

/// The expansion of a module given as source without its attribute.
fn expansion(source: &str, profile: Profile) -> String {
    let item: TokenStream = source.parse().unwrap();
    crate::gpu_impl_with(TokenStream::new(), item, profile)
        .to_string()
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect()
}

#[test]
fn the_expansion_leaves_the_twin_a_plain_function() {
    let source = with_kernel(LOSS, KERNEL);
    for profile in [Profile::Other, Profile::Cpu] {
        let expanded = expansion(&source, profile);
        assert!(
            !expanded.starts_with("::core::compile_error!"),
            "{expanded}"
        );
        assert!(
            expanded.contains("pubfnloss(w:f32,x:f32,y:f32)->f32"),
            "{expanded}"
        );
        assert!(!expanded.contains("differentiable"), "{expanded}");
    }
}

#[test]
fn a_rejected_module_goes_back_without_the_marker() {
    let source = with_kernel(
        "#[differentiable] pub fn f(n: u32) -> u32 { n } #[differentiable(x)] pub fn g(n: u32) -> u32 { n }",
        KERNEL,
    );
    let expanded = expansion(&source, Profile::Other);
    assert!(expanded.starts_with("::core::compile_error!"), "{expanded}");
    // The message names the attribute, so look for it in front of an item: the module went back without it.
    assert!(!expanded.contains("#[differentiable]pubfn"), "{expanded}");
    assert!(
        !expanded.contains("#[differentiable(x)]pubfn"),
        "{expanded}"
    );
    assert!(expanded.contains("pubfnf(n:u32)->u32"), "{expanded}");
}
