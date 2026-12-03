//! Uniforms in the macro (slice m6.u2, M6): the refusals of a uniform element, of a struct that is both a uniform and a
//! storage element, of the types and the padding a constant buffer cannot hold, and of a whole-value read, the
//! `repr(C, align(16))` and Std140V1 asserts of the expansion, and the uniforms golden with its model offsets.

use crate::{
    diagnostics::Code,
    regression_tests::{UNIFORM_KERNEL, assert_golden, assert_rejected, expansion, translate},
};

// ---- uniforms (M6, slice m6.u2) ----

/// A module with `items` and one kernel `run` that reads the uniform `u: Uniform<S>` into `out` of `float`.
fn uniform_module(items: &str, body: &str) -> String {
    format!(
        "mod m {{ {items} #[kernel] pub fn run(id: SV_DispatchThreadID, u: Uniform<S>, \
         mut out: RWStructuredBuffer<float>) {{ let i = id.x; {body} }} }}"
    )
}

#[test]
fn a_uniform_element_that_is_not_a_module_struct_is_e0206() {
    for element in [
        "float",
        "uint",
        "Vec4",
        "Mat4",
        "Elsewhere",
        "super::Outside",
        "r#float",
    ] {
        for wrapper in ["Uniform", "ConstantBuffer"] {
            assert_rejected(
                &format!(
                    "mod m {{ struct S {{ a: f32, b: f32, c: f32, d: f32 }} \
                     #[kernel] pub fn run(id: SV_DispatchThreadID, u: {wrapper}<{element}>, \
                     mut out: RWStructuredBuffer<float>) {{ let i = id.x; }} }}"
                ),
                Code::UniformElement,
            );
        }
    }
    // The message names the fix.
    let message = translate(
        "mod m { #[kernel] pub fn run(id: SV_DispatchThreadID, u: Uniform<float>, \
         mut out: RWStructuredBuffer<float>) { let i = id.x; } }",
    )
    .unwrap_err()
    .to_string();
    assert!(message.contains("`Uniform<Params>`"), "{message}");
    // A struct of the module, in either spelling, is the one thing that works.
    for wrapper in ["Uniform", "ConstantBuffer"] {
        translate(&format!(
            "mod m {{ struct S {{ a: f32, b: f32, c: f32, d: f32 }} \
             #[kernel] pub fn run(id: SV_DispatchThreadID, u: {wrapper}<S>, \
             mut out: RWStructuredBuffer<float>) {{ let i = id.x; out[i] = u.a; }} }}"
        ))
        .unwrap();
    }
}

#[test]
fn a_struct_reachable_from_a_uniform_and_a_storage_element_is_e0207() {
    let four = "a: f32, b: f32, c: f32, d: f32";
    for (items, kernel) in [
        // The same struct as the uniform and as a storage element of one kernel.
        (
            format!("struct S {{ {four} }}"),
            "pub fn run(id: SV_DispatchThreadID, u: Uniform<S>, b: StructuredBuffer<S>, mut out: RWStructuredBuffer<float>) { out[id.x] = u.a; }",
        ),
        // Through a field of the uniform struct.
        (
            format!("struct Inner {{ {four} }} struct S {{ inner: Inner }}"),
            "pub fn run(id: SV_DispatchThreadID, u: Uniform<S>, b: StructuredBuffer<Inner>, mut out: RWStructuredBuffer<float>) { out[id.x] = u.inner.a; }",
        ),
        // Through a field of the storage struct.
        (
            format!(
                "struct Inner {{ {four} }} struct Wrap {{ inner: Inner }} struct S {{ {four} }}"
            ),
            "pub fn run(id: SV_DispatchThreadID, u: Uniform<Inner>, b: RWStructuredBuffer<Wrap>) { }",
        ),
    ] {
        let source = format!("mod m {{ {items} #[kernel] {kernel} }}");
        assert_rejected(&source, Code::UniformAndStorageStruct);
    }
    // Two kernels of one module count: the struct is reachable from a uniform in one and a storage element in another.
    assert_rejected(
        &format!(
            "mod m {{ struct S {{ {four} }} \
             #[kernel] pub fn run(id: SV_DispatchThreadID, u: Uniform<S>, mut out: RWStructuredBuffer<float>) {{ }} \
             #[kernel] pub fn other(id: SV_DispatchThreadID, b: StructuredBuffer<S>, mut out: RWStructuredBuffer<float>) {{ }} }}"
        ),
        Code::UniformAndStorageStruct,
    );
    // The message names the struct and the fix.
    let message = translate(&format!(
        "mod m {{ struct S {{ {four} }} #[kernel] pub fn run(id: SV_DispatchThreadID, u: Uniform<S>, \
         b: StructuredBuffer<S>, mut out: RWStructuredBuffer<float>) {{ }} }}"
    ))
    .unwrap_err()
    .to_string();
    assert!(
        message.contains("`S`") && message.contains("declare a separate struct"),
        "{message}"
    );
    // Separate structs are fine, and so is one struct used by two uniforms.
    translate(&format!(
        "mod m {{ struct S {{ {four} }} struct P {{ {four} }} \
         #[kernel] pub fn run(id: SV_DispatchThreadID, u: Uniform<S>, v: Uniform<S>, b: StructuredBuffer<P>, \
         mut out: RWStructuredBuffer<float>) {{ out[id.x] = u.a + v.b; }} }}"
    ))
    .unwrap();
}

#[test]
fn mat2_and_bool_in_a_struct_a_uniform_reaches_are_e0205() {
    for (items, field) in [
        ("", "m: Mat2, v: Vec2"),
        ("", "v: Vec2, m: Mat2"),
        ("", "a: f32, b: bool, c: f32, d: f32"),
        // Through a nested module struct.
        ("struct Inner { m: Mat2, v: Vec2 }", "i: Inner, v: Vec4"),
        ("struct Inner { m: Mat2, v: Vec2 }", "v: Vec4, i: Inner"),
    ] {
        assert_rejected(
            &uniform_module(&format!("{items} struct S {{ {field} }}"), "out[i] = 1.0;"),
            Code::UniformFieldType,
        );
    }
    let message = translate(&uniform_module(
        "struct S { m: Mat2, v: Vec2 }",
        "out[i] = 1.0;",
    ))
    .unwrap_err()
    .to_string();
    assert!(
        message.contains("`Mat2`") && message.contains("Mat4"),
        "{message}"
    );
    // As a storage element, or in a struct no uniform reaches, a `Mat2` is fine (StorageV2).
    translate(
        "mod m { struct S { m: Mat2, v: Vec2 } #[kernel] pub fn run(id: SV_DispatchThreadID, \
         b: StructuredBuffer<S>, mut out: RWStructuredBuffer<float>) { out[id.x] = b[id.x].v.x; } }",
    )
    .unwrap();
    // A 4x4 matrix is the matrix a uniform may hold.
    translate(&uniform_module(
        "struct S { m: Mat4 }",
        "out[i] = u.m.mul_vec4(Vec4::splat(1.0)).x;",
    ))
    .unwrap();
}

#[test]
fn std140_padding_in_a_struct_a_uniform_reaches_is_e0209() {
    let four = "x: f32, y: f32, z: f32, w: f32";
    for (items, fields) in [
        // A tail: the size rounds up to 16 (a struct with a 16-aligned field is E0208 first: Rust pads it too).
        ("", "a: f32"),
        ("", "a: Vec2"),
        ("", "a: f32, b: f32, c: f32"),
        ("", "a: Vec2, b: Vec2, c: Vec2"),
        // A gap a nested struct causes (it has alignment 16 in a constant buffer, 4 in Rust).
        (
            "struct Inner { x: f32, y: f32, z: f32, w: f32 }",
            "a: f32, inner: Inner",
        ),
        // The nested struct is itself padded.
        (
            "struct Inner { x: f32, y: f32, z: f32 }",
            "inner: Inner, a: f32",
        ),
    ] {
        assert_rejected(
            &uniform_module(&format!("{items} struct S {{ {fields} }}"), "out[i] = 1.0;"),
            Code::UniformPadding,
        );
    }
    // The gap message names the field, the offset and the explicit padding to write.
    let gap = translate(&uniform_module(
        &format!("struct Inner {{ {four} }} struct S {{ a: f32, inner: Inner }}"),
        "out[i] = 1.0;",
    ))
    .unwrap_err()
    .to_string();
    for needle in [
        "`inner` of `S`",
        "byte 16",
        "12 bytes",
        "ends at byte 4",
        "3 `f32` fields",
    ] {
        assert!(gap.contains(needle), "{needle}: {gap}");
    }
    // The tail message names the struct, its rounded size and the padding.
    let tail = translate(&uniform_module("struct S { a: Vec2 }", "out[i] = 1.0;"))
        .unwrap_err()
        .to_string();
    for needle in [
        "`S` ends at byte 8",
        "rounded up to 16 bytes",
        "8 bytes",
        "2 `f32` fields",
    ] {
        assert!(tail.contains(needle), "{needle}: {tail}");
    }
    let one = translate(&uniform_module(
        "struct S { a: f32, b: f32, c: f32 }",
        "out[i] = 1.0;",
    ))
    .unwrap_err()
    .to_string();
    assert!(
        one.contains("4 bytes") && one.contains("one `f32` field"),
        "{one}"
    );

    // Padding-free in a constant buffer: whole 16-byte rows, vectors that pack, a nested struct that fills its rows.
    for (items, fields) in [
        ("", "a: f32, b: f32, c: f32, d: f32"),
        ("", "v: Vec4"),
        ("", "a: Vec2, b: Vec2"),
        ("", "a: Vec2, b: f32, c: f32"),
        ("", "m: Mat4, v: Vec4, a: f32, b: u32, c: i32, d: f32"),
        ("", "a: u32, b: i32, v: IVec2, u: UVec2, c: f32, d: f32"),
        (
            "struct Inner { x: f32, y: f32, z: f32, w: f32 }",
            "inner: Inner, v: Vec4",
        ),
        (
            "struct Inner { x: f32, y: f32, z: f32, w: f32 }",
            "v: Vec4, inner: Inner, a: Vec2, b: Vec2",
        ),
    ] {
        translate(&uniform_module(
            &format!("{items} struct S {{ {fields} }}"),
            "out[i] = 1.0;",
        ))
        .unwrap_or_else(|error| panic!("{items} {fields}: {error}"));
    }
    // The rule is for structs a uniform reaches: the same padded struct is fine as a storage element, and in a
    // struct no kernel parameter reaches.
    translate(
        "mod m { struct P { a: f32 } struct Q { a: f32, b: f32, c: f32 } \
         #[kernel] pub fn run(id: SV_DispatchThreadID, b: StructuredBuffer<P>, mut out: RWStructuredBuffer<float>) { \
         out[id.x] = b[id.x].a; } }",
    )
    .unwrap();
}

#[test]
fn a_uniform_parameter_is_read_one_field_at_a_time_e0321() {
    let ok = "struct S { a: f32, b: f32, c: f32, d: f32 }";
    for body in [
        "let p = u; out[i] = 1.0;",
        "let p = *u; out[i] = 1.0;",
        "out[i] = (*u).a;",
        "out[i] = (u).a + helper(u);",
        "let p = (u); out[i] = 1.0;",
    ] {
        assert_rejected(
            &uniform_module(&format!("{ok} fn helper(s: f32) -> f32 {{ s }}"), body),
            Code::UniformWholeValue,
        );
    }
    // The wrapper's own field `.0` reaches the whole struct (the twin could write through it), and a `mut`
    // parameter would make the copy writable: both are E0321 too.
    for body in [
        "out[i] = u.0.a;",
        "let p = u.0; out[i] = 1.0;",
        "u.0.a = 5.0; out[i] = u.a;",
    ] {
        assert_rejected(&uniform_module(ok, body), Code::UniformWholeValue);
    }
    let mutable = uniform_module(ok, "out[i] = u.a;").replace("u: Uniform<S>", "mut u: Uniform<S>");
    assert!(mutable.contains("mut u: Uniform<S>"), "{mutable}");
    assert_rejected(&mutable, Code::UniformWholeValue);
    // `.len()` of a uniform stays E0306, and a local cannot shadow the parameter.
    assert_rejected(
        &uniform_module(ok, "out[i] = u.len() as f32;"),
        Code::LenReceiver,
    );
    assert_rejected(
        &uniform_module(ok, "let u = 1.0; out[i] = u;"),
        Code::ShadowedParameter,
    );
    // Field reads, nested field reads and method calls on a field are the uses that work.
    let source = translate(&uniform_module(
        "struct Inner { m: Mat4 } struct S { inner: Inner, v: Vec4 }",
        "out[i] = u.inner.m.mul_vec4(u.v).x + (u).v.y;",
    ))
    .unwrap();
    assert!(source.contains("mul(u.inner.m, u.v)"), "{source}");
    assert!(source.contains("(u).v.y"), "{source}");
}

#[test]
fn a_struct_a_uniform_reaches_is_repr_c_align_16_with_std140_asserts() {
    let text = expansion(UNIFORM_KERNEL).to_string();
    assert!(
        text.contains("# [repr (C , align (16))] # [derive (Clone , Copy)] pub struct Settings"),
        "{text}"
    );
    // The model the macro computed is named in each message: offsets 0, 4, 8, 12 and the size 16.
    for (field, offset) in [("gain", 0), ("bias", 4), ("pad0", 8), ("pad1", 12)] {
        assert!(
            text.contains(&format!(
                "GUST Std140V1: field `{field}` of `Settings` is not at byte {offset} of the constant-buffer layout"
            )),
            "{field}: {text}"
        );
    }
    assert!(
        text.contains(
            "GUST Std140V1: `Settings` is not 16 bytes, the size of its constant-buffer layout"
        ),
        "{text}"
    );
    assert!(
        text.contains("GUST Std140V1: `Settings` layout is not Std140V1"),
        "{text}"
    );
    assert!(
        text.contains("GUST Std140V1: `Settings` has padding"),
        "{text}"
    );
    assert!(text.contains("is_std140_v1 ()"), "{text}");
    // The struct is not asserted as StorageV2.
    assert!(
        !text.contains("`Settings` layout is not StorageV2"),
        "{text}"
    );
    // A nested struct is reached through its field and gets the same attribute; a storage struct keeps `repr(C)`.
    let nested = expansion(
        "mod m { struct Inner { x: f32, y: f32, z: f32, w: f32 } struct S { inner: Inner, v: Vec4 } \
         struct P { a: f32, b: f32 } \
         #[kernel] pub fn run(id: SV_DispatchThreadID, u: Uniform<S>, b: StructuredBuffer<P>, \
         mut out: RWStructuredBuffer<float>) { out[id.x] = u.inner.x + b[id.x].a; } }",
    )
    .to_string();
    for name in ["Inner", "S"] {
        assert!(
            nested.contains(&format!(
                "# [repr (C , align (16))] # [derive (Clone , Copy)] struct {name}"
            )),
            "{name}: {nested}"
        );
    }
    assert!(
        nested.contains("# [repr (C)] # [derive (Clone , Copy)] struct P"),
        "{nested}"
    );
    assert!(nested.contains("`P` layout is not StorageV2"), "{nested}");
}

#[test]
fn the_uniforms_golden_expands_with_the_model_offsets() {
    let text = expansion(include_str!("../../../../tests/fixtures/uniforms.rs")).to_string();
    // `Frame`: view 0, tint 64, light 80, offset 112, scale 120, count 124, 128 bytes.
    for (field, offset) in [
        ("view", 0),
        ("tint", 64),
        ("light", 80),
        ("offset", 112),
        ("scale", 120),
        ("count", 124),
    ] {
        assert!(
            text.contains(&format!(
                "field `{field}` of `Frame` is not at byte {offset} of the constant-buffer layout"
            )),
            "{field}: {text}"
        );
    }
    assert!(text.contains("`Frame` is not 128 bytes"), "{text}");
    assert!(text.contains("`Light` is not 32 bytes"), "{text}");
}

#[test]
fn uniforms_golden() {
    let source = translate(include_str!("../../../../tests/fixtures/uniforms.rs")).unwrap();
    assert_golden(
        &source.replace("\r\n", "\n"),
        "uniforms.slang",
        &include_str!("../../../../tests/fixtures/uniforms.slang").replace("\r\n", "\n"),
    );
}
