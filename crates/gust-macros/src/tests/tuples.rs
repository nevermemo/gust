//! Tuples in the macro (slice m9.t, M9 plan 2.3, D158): the golden of the fixture, the Slang tuple and the destructuring
//! lowering, the refusal codes of shapes, patterns and resources, the reserved names, and the review follow-ups of m9.t.

use crate::{
    diagnostics::Code,
    regression_tests::{assert_golden, assert_rejected, translate, with_kernel},
};

// ---- Tuples (slice m9.t, M9 plan 2.3, D158) ----

#[test]
fn tuples_golden() {
    let source = translate(include_str!("../../../../tests/fixtures/tuples.rs")).unwrap();
    assert_golden(
        &source.replace("\r\n", "\n"),
        "tuples.slang",
        &include_str!("../../../../tests/fixtures/tuples.slang").replace("\r\n", "\n"),
    );
}

const PAIR_FN: &str = "fn pair(v: u32) -> (u32, f32) { (v + 1u32, 0.5f32) }";

#[test]
fn a_tuple_is_a_slang_tuple_and_a_destructuring_is_one_temporary_then_one_local_per_element() {
    let source = translate(&with_kernel(
        PAIR_FN,
        "let (a, b) = pair(id.x); let (c, d): (u32, f32) = pair(a); let mut t = pair(c); t.0 = t.0 + 1u32; \
         out[id.x] = a + c + t.0 + (b + d + t.1) as u32;",
    ))
    .unwrap()
    .replace("\r\n", "\n");
    assert!(
        source.contains("Tuple<uint, float> pair(uint v)"),
        "{source}"
    );
    assert!(source.contains("return makeTuple("), "{source}");
    // An unannotated destructuring: `var` for the temporary and the locals, `._k` for the elements.
    assert!(
        source.contains("var __gust_tuple_0 = pair(id.x);\n    var a = __gust_tuple_0._0;\n    var b = __gust_tuple_0._1;\n"),
        "{source}"
    );
    // An annotated one: the types are written.
    assert!(
        source.contains(
            "Tuple<uint, float> __gust_tuple_1 = pair(a);\n    uint c = __gust_tuple_1._0;\n    float d = __gust_tuple_1._1;\n"
        ),
        "{source}"
    );
    // An element is a place.
    assert!(source.contains("t._0 = (t._0 + uint(1));"), "{source}");
}

#[test]
fn a_tuple_of_tuples_and_a_tuple_argument_and_a_method_result_are_accepted() {
    let source = translate(&with_kernel(
        "pub struct C { pub n: u32 } \
         impl C { \
           pub fn pair(&self) -> (u32, u32) { (self.n, self.n + 1u32) } \
           pub fn shift(&mut self, t: (u32, u32)) -> u32 { self.n += t.0; self.n + t.1 } \
         } \
         fn nest(v: u32) -> ((u32, u32), u32) { ((v, v + 1u32), v + 2u32) }",
        "let mut c = C { n: 1u32 }; let (inner, z) = nest(id.x); let q = nest(z); \
         out[id.x] = c.shift((inner.0, inner.1)) + c.pair().1 + q.0.1;",
    ))
    .unwrap()
    .replace("\r\n", "\n");
    assert!(
        source.contains("Tuple<Tuple<uint, uint>, uint> nest(uint v)"),
        "{source}"
    );
    assert!(source.contains("makeTuple(makeTuple("), "{source}");
    assert!(source.contains("c.shift(makeTuple("), "{source}");
    assert!(source.contains("Tuple<uint, uint> pair()"), "{source}");
    assert!(source.contains("c.pair()._1"), "{source}");
    assert!(source.contains("q._0._1"), "{source}");
}

#[test]
fn a_comparison_operand_that_would_need_keep_is_wrapped_in_a_tuple_literal() {
    // `a < b` followed by another element could parse as the start of a generic argument list in Slang.
    let source = translate(&with_kernel(
        "",
        "let a = id.x; let b = id.x + 1u32; let t = (a < b, a); out[id.x] = t.1;",
    ))
    .unwrap();
    assert!(source.contains("makeTuple(__gust_keep("), "{source}");
}

#[test]
fn the_tuple_refusals_carry_their_codes() {
    let cases: [(&str, &str, Code); 17] = [
        // A struct field (E0212); the buffer case is below.
        (
            "pub struct S { pub p: (u32, f32) }",
            "out[id.x] = 1u32;",
            Code::TupleInResource,
        ),
        // Shape (E0213).
        (
            "fn f() -> (u32, u32, u32, u32, u32, u32, u32, u32, u32) { (1u32, 1u32, 1u32, 1u32, 1u32, 1u32, 1u32, 1u32, 1u32) }",
            "out[id.x] = 1u32;",
            Code::TupleShape,
        ),
        ("", "let t = (id.x,); out[id.x] = t.0;", Code::TupleShape),
        (
            "fn f(v: u32) -> ([u32; 2], u32) { ([v, v], v) }",
            "out[id.x] = 1u32;",
            Code::TupleShape,
        ),
        (
            "fn f(v: u32) -> (Option<u32>, u32) { (Some(v), v) }",
            "out[id.x] = 1u32;",
            Code::TupleShape,
        ),
        (
            "",
            "let t = (id.x, id.x); out[id.x] = t.8;",
            Code::TupleShape,
        ),
        (
            "",
            "let t = (id.x, id.x); let u = (id.x, id.x); let mut r = 0u32; if t == u { r = 1u32; } out[id.x] = r;",
            Code::TupleShape,
        ),
        (
            PAIR_FN,
            "let mut r = 0u32; if pair(id.x) != pair(1u32) { r = 1u32; } out[id.x] = r;",
            Code::TupleShape,
        ),
        (
            "",
            "let t = Some((id.x, id.x)); out[id.x] = 1u32;",
            Code::TupleShape,
        ),
        (
            "",
            "let (a, b): (u32, u32, u32) = (id.x, id.x); out[id.x] = a + b;",
            Code::TupleShape,
        ),
        // Patterns (E0319).
        (
            "",
            "let ((a, b), c) = ((id.x, id.x), id.x); out[id.x] = a + b + c;",
            Code::LetNeedsIdentifier,
        ),
        (
            "",
            "let (a, _) = (id.x, id.x); out[id.x] = a;",
            Code::LetNeedsIdentifier,
        ),
        (
            "",
            "let (a, ..) = (id.x, id.x, id.x); out[id.x] = a;",
            Code::LetNeedsIdentifier,
        ),
        // A tuple is not a `match` scrutinee (E0515).
        (
            "",
            "let t = (id.x, id.x); match t { (0, _) => { out[id.x] = 1u32; } _ => { out[id.x] = 2u32; } }",
            Code::MatchScrutinee,
        ),
        // An unsuffixed integer element (E0326).
        (
            "",
            "let t = (1, id.x); out[id.x] = t.1;",
            Code::UnsuffixedLiteralLet,
        ),
        // A tuple struct (E0104).
        (
            "pub struct P(u32, f32);",
            "out[id.x] = 1u32;",
            Code::StructNeedsNamedFields,
        ),
        // A barrier or a subgroup call is not an element: the existing codes.
        (
            "",
            "let t = (workgroup_barrier(), 1u32); out[id.x] = t.1;",
            Code::BarrierForm,
        ),
    ];
    for (items, body, code) in cases {
        assert_rejected(&with_kernel(items, body), code);
    }
}

#[test]
fn a_buffer_or_workgroup_memory_of_tuples_is_gust_e0212() {
    for parameter in [
        "input: StructuredBuffer<(u32, u32)>",
        "mut input: RWStructuredBuffer<(u32, u32)>",
    ] {
        assert_rejected(
            &format!(
                "mod m {{ #[kernel] pub fn run(id: SV_DispatchThreadID, {parameter}, mut out: RWStructuredBuffer<uint>) {{ out[id.x] = 1u32; }} }}"
            ),
            Code::TupleInResource,
        );
    }
}

#[test]
fn a_tuple_name_that_slang_reserves_is_renamed() {
    // `Tuple` and `makeTuple` are the names the lowering emits (collision class 2).
    let source = translate(&with_kernel(
        "pub struct Tuple { pub n: u32 }",
        "let makeTuple = Tuple { n: id.x }; let t = (makeTuple.n, id.x); out[id.x] = t.1;",
    ))
    .unwrap();
    assert!(source.contains("struct __gust_r_Tuple"), "{source}");
    assert!(source.contains("__gust_r_makeTuple"), "{source}");
    assert!(
        source.contains("makeTuple(__gust_r_makeTuple.n, "),
        "{source}"
    );
}

#[test]
fn a_destructured_name_takes_the_reserved_prefix_check() {
    // Review m9.t M1: `__gust_r_new` would capture the local `new`, which the collision renaming gives that name.
    assert_rejected(
        &with_kernel(
            "",
            "let new = id.x + 9u32; { let (__gust_r_new, z) = (5u32, 6u32); out[id.x] = new + z; }",
        ),
        Code::ReservedPrefix,
    );
    // Without the reserved name, the same shape is accepted and the renamed local stays what it was.
    let source = translate(&with_kernel(
        "",
        "let new = id.x + 9u32; { let (w, z) = (5u32, 6u32); out[id.x] = new + z + w; }",
    ))
    .unwrap();
    assert!(source.contains("__gust_r_new"), "{source}");
}

#[test]
fn a_tuple_element_must_be_a_value_type() {
    // Review m9.t M2: a resource in a tuple would let a helper reach a buffer (E0111, D154).
    let cases: [(&str, &str); 6] = [
        (
            "fn read(t: (StructuredBuffer<u32>, u32)) -> u32 { t.0[t.1] }",
            "out[id.x] = read((input, id.x));",
        ),
        (
            "fn write(mut t: (RWStructuredBuffer<u32>, u32)) { t.0[t.1] = 7u32; }",
            "write((out, id.x));",
        ),
        ("", "let t = (input, id.x); out[id.x] = t.1;"),
        (
            "",
            "let t: (Storage<u32>, u32) = (input, id.x); out[id.x] = t.1;",
        ),
        (
            "fn f(t: (Texture2D<f32>, u32)) -> u32 { t.1 }",
            "out[id.x] = 1u32;",
        ),
        (
            "fn f(t: (Sampler, u32)) -> u32 { t.1 }",
            "out[id.x] = 1u32;",
        ),
    ];
    for (items, body) in cases {
        assert_rejected(
            &format!(
                "mod m {{ {items} #[kernel] pub fn run(id: SV_DispatchThreadID, input: StructuredBuffer<uint>, mut out: RWStructuredBuffer<uint>) {{ {body} }} }}"
            ),
            Code::TupleInResource,
        );
    }
}

#[test]
fn an_unannotated_destructuring_loses_only_the_enum_cast_check() {
    // Review m9.t S2: `match` on an enum bound by an unannotated destructuring works (the first arm names the enum).
    let items = "#[derive(PartialEq, Eq)] pub enum Mode { Low = 1, High } \
                 fn pick(v: u32) -> (Mode, u32) { if v == 0u32 { (Mode::Low, v) } else { (Mode::High, v) } }";
    let source = translate(&with_kernel(
        items,
        "let (m, w) = pick(id.x); let mut r = w; match m { Mode::Low => { r += 1u32; } _ => { r += 2u32; } } out[id.x] = r;",
    ))
    .unwrap();
    assert!(source.contains("__gust_tuple_"), "{source}");
    // The cast check (E0122) is the one thing lost: the cast of an untracked enum is accepted.
    translate(&with_kernel(
        items,
        "let (m, w) = pick(id.x); out[id.x] = (m as u32) + w;",
    ))
    .unwrap();
}

#[test]
fn a_parenthesized_annotation_of_a_destructuring_is_accepted() {
    // Review m9.t N1: the emission looks through the parentheses the validator looks through.
    let source = translate(&with_kernel(
        PAIR_FN,
        "let (a, b): ((u32, f32)) = pair(id.x); out[id.x] = a + b as u32;",
    ))
    .unwrap();
    assert!(source.contains("uint a = __gust_tuple_0._0;"), "{source}");
}

#[test]
fn a_destructuring_takes_no_match_initializer() {
    // Review m9.t N6.
    assert_rejected(
        &with_kernel(
            "",
            "let (a, b): (u32, u32) = match id.x { 0 => (1u32, 2u32), _ => (3u32, 4u32) }; out[id.x] = a + b;",
        ),
        Code::ValueMatchForm,
    );
}
