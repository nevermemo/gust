//! Traits and generic helpers in the macro (slices m9.g1 and m9.g2, D170): a trait and its impls as a Slang interface and
//! extensions, the path-call spellings, the refused trait shapes, and generic helpers and methods with trait bounds,
//! their goldens and refusals.

use crate::{
    diagnostics::{Code, testing::assert_code_for},
    regression_tests::{assert_golden, assert_rejected, expansion_for, translate, with_kernel},
};

// ---- Traits as Slang interfaces, static dispatch (slice m9.g1, D170) ----

/// One trait with the three receiver kinds, and a struct that implements it.
const TRAIT_ITEMS: &str = "pub trait T { fn get(&self) -> u32; fn inc(&mut self, by: u32); fn twice(self) -> Self; } \
    pub struct S { pub v: u32 } \
    impl T for S { fn get(&self) -> u32 { self.v } fn inc(&mut self, by: u32) { self.v += by; } \
    fn twice(self) -> S { let r = S { v: self.v * 2u32 }; r } } ";

fn trait_module(extra_items: &str, body: &str) -> String {
    with_kernel(&format!("{TRAIT_ITEMS}{extra_items}"), body)
}

#[test]
fn traits_golden() {
    let source = translate(include_str!("../../../../tests/fixtures/traits.rs")).unwrap();
    assert_golden(
        &source.replace("\r\n", "\n"),
        "traits.slang",
        &include_str!("../../../../tests/fixtures/traits.slang").replace("\r\n", "\n"),
    );
}

#[test]
fn a_trait_and_its_impls_lower_to_an_interface_and_extensions() {
    let source = translate(&with_kernel(
        "pub trait Tg { fn tag(&self) -> u32; } #[derive(PartialEq, Eq)] pub enum K { A, B } \
         impl Tg for K { fn tag(&self) -> u32 { match self { K::A => { return 1u32; } K::B => { return 2u32; } } } } ",
        "out[id.x] = K::B.tag();",
    ))
    .unwrap();
    assert!(source.contains("interface Tg"), "{source}");
    assert!(source.contains("extension K : Tg"), "{source}");
    let source = translate(&trait_module(
        "",
        "let mut s = S { v: 1u32 }; s.inc(2u32); out[id.x] = s.twice().get();",
    ))
    .unwrap();
    assert!(source.contains("interface T"), "{source}");
    assert!(source.contains("[mutating]"), "{source}");
    assert!(source.contains("This twice()"), "{source}");
    assert!(source.contains("extension S : T"), "{source}");
}

#[test]
fn a_trait_method_is_callable_from_a_helper_a_method_and_a_closure() {
    translate(&trait_module(
        "fn via_helper(s: S) -> u32 { s.get() } \
         pub struct W { pub s: S } impl W { pub fn read(&self) -> u32 { self.s.get() } } ",
        "let q0 = S { v: 1u32 }; let w = W { s: q0 }; \
         let f = |q: S| -> u32 { q.get() + via_helper(q) }; \
         out[id.x] = f(w.s) + w.read();",
    ))
    .unwrap();
}

#[test]
fn each_path_call_spelling_lowers_to_the_method_call() {
    for call in [
        "T::get(&s)",
        "T::get(s)",
        "<S as T>::get(&s)",
        "<S as T>::get(s)",
        "<S as self::T>::get(&s)",
    ] {
        let body = format!("let s = S {{ v: 1u32 }}; out[id.x] = {call};");
        let source =
            translate(&trait_module("", &body)).unwrap_or_else(|error| panic!("{call}: {error}"));
        assert!(source.contains("s.get()"), "{call}: {source}");
    }
    let source = translate(&trait_module(
        "",
        "let mut s = S { v: 1u32 }; T::inc(&mut s, 2u32); out[id.x] = T::twice(s).v;",
    ))
    .unwrap();
    assert!(source.contains("s.inc(uint(2))"), "{source}");
    // A field is a place too.
    translate(&trait_module(
        "pub struct W { pub s: S } ",
        "let q0 = S { v: 1u32 }; let w = W { s: q0 }; out[id.x] = T::get(&w.s);",
    ))
    .unwrap();
}

#[test]
fn the_cpu_twin_and_the_typecheck_item_keep_the_trait_path_call_as_written() {
    let source = "mod m { pub trait T { fn get(&self) -> u32; } pub struct S { pub v: u32 } \
        impl T for S { fn get(&self) -> u32 { self.v } } \
        #[kernel] pub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) { \
        let s = S { v: 1u32 }; out[id.x] = T::get(&s); } }";
    for profile in [crate::expand::Profile::Other, crate::expand::Profile::Cpu] {
        let text = expansion_for(source, profile).to_string();
        assert!(
            text.contains("T :: get (& s)"),
            "the path call as written survives: {text}"
        );
        assert!(
            text.contains("trait T"),
            "the trait reaches the output: {text}"
        );
        assert!(
            text.contains("impl T for S"),
            "the impl reaches the output: {text}"
        );
    }
}

#[test]
fn each_trait_refusal_carries_its_code() {
    let blank = "out[id.x] = 1u32;";
    let impl_of = |ty: &str| {
        format!(
            "impl T for {ty} {{ fn get(&self) -> u32 {{ 1u32 }} fn inc(&mut self, by: u32) {{ }} fn twice(self) -> {ty} {{ self }} }} "
        )
    };
    let cases: Vec<(&str, String, Code)> = vec![
        // E0218: no dynamic dispatch, no `impl Trait`, no trait-typed value
        (
            "dyn",
            with_kernel(
                &format!("{TRAIT_ITEMS} fn f(x: &dyn T) -> u32 {{ 1u32 }} "),
                blank,
            ),
            Code::TraitTypeUse,
        ),
        (
            "impl arg",
            with_kernel(
                &format!("{TRAIT_ITEMS} fn f(x: impl T) -> u32 {{ 1u32 }} "),
                blank,
            ),
            Code::TraitTypeUse,
        ),
        (
            "impl ret",
            with_kernel(
                &format!("{TRAIT_ITEMS} fn f() -> impl T {{ S {{ v: 1u32 }} }} "),
                blank,
            ),
            Code::TraitTypeUse,
        ),
        (
            "field",
            with_kernel(
                &format!("{TRAIT_ITEMS} pub struct H {{ pub t: T }} "),
                blank,
            ),
            Code::TraitTypeUse,
        ),
        (
            "local",
            trait_module("", "let a: T = S { v: 1u32 }; out[id.x] = 1u32;"),
            Code::TraitTypeUse,
        ),
        // E0124: only receiver-method signatures
        (
            "default body",
            with_kernel("pub trait U { fn m(&self) -> u32 { 1u32 } } ", blank),
            Code::TraitFeature,
        ),
        (
            "assoc type",
            with_kernel("pub trait U { type X; fn m(&self) -> u32; } ", blank),
            Code::TraitFeature,
        ),
        (
            "assoc const",
            with_kernel("pub trait U { const N: u32; fn m(&self) -> u32; } ", blank),
            Code::TraitFeature,
        ),
        (
            "supertrait",
            with_kernel(
                &format!("{TRAIT_ITEMS} pub trait U: T {{ fn m(&self) -> u32; }} "),
                blank,
            ),
            Code::TraitFeature,
        ),
        (
            "generic trait",
            with_kernel("pub trait U<A> { fn m(&self) -> u32; } ", blank),
            Code::TraitFeature,
        ),
        (
            "generic method",
            with_kernel("pub trait U { fn m<A>(&self) -> u32; } ", blank),
            Code::TraitFeature,
        ),
        (
            "no receiver",
            with_kernel("pub trait U { fn m() -> u32; } ", blank),
            Code::TraitFeature,
        ),
        (
            "&mut self in an enum impl",
            with_kernel(
                "pub trait U { fn bump(&mut self); } #[derive(PartialEq, Eq)] pub enum K { A, B } \
                 impl U for K { fn bump(&mut self) { } } ",
                blank,
            ),
            Code::TraitFeature,
        ),
        (
            "unsafe trait",
            with_kernel("pub unsafe trait U { fn m(&self) -> u32; } ", blank),
            Code::TraitFeature,
        ),
        (
            "auto trait",
            with_kernel("pub auto trait U { } ", blank),
            Code::TraitFeature,
        ),
        (
            "attribute on a trait",
            with_kernel("#[inline] pub trait U { fn m(&self) -> u32; } ", blank),
            Code::UnsupportedAttribute,
        ),
        (
            "assoc item in impl",
            with_kernel(
                &format!(
                    "{TRAIT_ITEMS} pub struct R {{ pub v: u32 }} impl T for R {{ const N: u32 = 1u32; fn get(&self) -> u32 {{ 1u32 }} fn inc(&mut self, by: u32) {{ }} fn twice(self) -> R {{ self }} }} "
                ),
                blank,
            ),
            Code::TraitFeature,
        ),
        // E0126: the receiver of a path call
        (
            "path call on a call",
            trait_module(
                "fn mk() -> S { S { v: 1u32 } } ",
                "out[id.x] = T::get(&mk());",
            ),
            Code::TraitPathReceiver,
        ),
        (
            "path call by value on a call",
            trait_module(
                "fn mk() -> S { S { v: 1u32 } } ",
                "out[id.x] = T::get(mk());",
            ),
            Code::TraitPathReceiver,
        ),
        (
            "path call with no argument",
            trait_module("", "out[id.x] = T::get();"),
            Code::TraitPathReceiver,
        ),
        // E0121: only module types
        (
            "foreign type",
            with_kernel(&format!("{TRAIT_ITEMS} {}", impl_of("u32")), blank),
            Code::ImplForeignType,
        ),
        (
            "blanket impl",
            with_kernel(
                &format!(
                    "{TRAIT_ITEMS} impl<A> T for A {{ fn get(&self) -> u32 {{ 1u32 }} fn inc(&mut self, by: u32) {{ }} fn twice(self) -> A {{ self }} }} "
                ),
                blank,
            ),
            Code::ImplForeignType,
        ),
        // E0328: one name, one meaning (P18)
        (
            "inherent name",
            trait_module("impl S { pub fn get(&self) -> u32 { 2u32 } } ", blank),
            Code::MethodNameClash,
        ),
        (
            "two traits, one method",
            with_kernel(
                &format!(
                    "{TRAIT_ITEMS} pub trait U {{ fn get(&self) -> u32; }} impl U for S {{ fn get(&self) -> u32 {{ 2u32 }} }} "
                ),
                blank,
            ),
            Code::MethodNameClash,
        ),
        // E0333: a `&mut self` trait method on storage
        (
            "mut method on storage",
            format!(
                "mod m {{ {TRAIT_ITEMS} #[kernel] pub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<uint>, mut bufs: RWStructuredBuffer<S>) {{ bufs[id.x].inc(1u32); out[id.x] = 1u32; }} }}"
            ),
            Code::MutatingMethodOnSharedPlace,
        ),
        // E0120: recursion through an impl
        (
            "recursion",
            with_kernel(
                "pub trait U { fn m(&self) -> u32; } pub struct R { pub v: u32 } impl U for R { fn m(&self) -> u32 { self.m() } } ",
                "let r = R { v: 1u32 }; out[id.x] = r.m();",
            ),
            Code::RecursiveCall,
        ),
        // D154: a barrier in an impl method
        (
            "barrier in an impl",
            with_kernel(
                "pub trait U { fn m(&self) -> u32; } pub struct R { pub v: u32 } impl U for R { fn m(&self) -> u32 { workgroup_barrier(); 1u32 } } ",
                "let r = R { v: 1u32 }; out[id.x] = r.m();",
            ),
            Code::BarrierPosition,
        ),
    ];
    let mut misses = Vec::new();
    for (label, source, code) in &cases {
        match translate(source) {
            Ok(_) => misses.push(format!("{label}: accepted")),
            Err(error) => {
                let codes = crate::diagnostics::testing::codes_of(&error);
                if codes.first() == Some(code) {
                    assert_code_for(&error, *code, label);
                } else {
                    misses.push(format!("{label}: wanted {code:?}, got {codes:?}: {error}"));
                }
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn a_mutating_trait_method_obeys_the_order_rules_of_an_inherent_one() {
    // The ledger sees the desugared call: a `&mut self` trait method in the bound of a `for` is E0421, like `tick()`.
    assert_rejected(
        &trait_module(
            "pub struct Cnt { pub n: u32 } pub trait Bump { fn bump(&mut self) -> u32; } \
             impl Bump for Cnt { fn bump(&mut self) -> u32 { self.n += 1u32; self.n } } ",
            "let mut c = Cnt { n: 0u32 }; for i in 0u32..c.bump() { out[id.x] = i; }",
        ),
        Code::ForBoundSideEffect,
    );
    // The same through the path call.
    assert_rejected(
        &trait_module(
            "pub struct Cnt { pub n: u32 } pub trait Bump { fn bump(&mut self) -> u32; } \
             impl Bump for Cnt { fn bump(&mut self) -> u32 { self.n += 1u32; self.n } } ",
            "let mut c = Cnt { n: 0u32 }; for i in 0u32..Bump::bump(&mut c) { out[id.x] = i; }",
        ),
        Code::ForBoundSideEffect,
    );
}

#[test]
fn a_user_trait_named_like_a_stdlib_interface_is_renamed() {
    let source = translate(&with_kernel(
        "pub trait IFloat { fn half(&self) -> u32; } pub struct S { pub v: u32 } \
         impl IFloat for S { fn half(&self) -> u32 { self.v / 2u32 } } ",
        "let s = S { v: 4u32 }; out[id.x] = s.half();",
    ))
    .unwrap();
    assert!(!source.contains("interface IFloat "), "{source}");
    assert!(source.contains("interface __gust_r_IFloat"), "{source}");
}

#[test]
fn a_trait_method_name_obeys_the_method_name_rules() {
    // A name of the dialect, and a field of an implementing struct (E0328, D154 and the P18 ruling).
    assert_rejected(
        &with_kernel(
            "pub trait U { fn len(&self) -> u32; } ",
            "out[id.x] = 1u32;",
        ),
        Code::MethodNameClash,
    );
    assert_rejected(
        &with_kernel(
            "pub trait U { fn v(&self) -> u32; } pub struct R { pub v: u32 } \
             impl U for R { fn v(&self) -> u32 { 1u32 } } ",
            "out[id.x] = 1u32;",
        ),
        Code::MethodNameClash,
    );
    // A trait method of one name in two types is fine, and so is a struct that implements two traits.
    translate(&with_kernel(
        "pub trait A { fn a(&self) -> u32; } pub trait B { fn b(&self) -> u32; } \
         pub struct R { pub v: u32 } pub struct Q { pub v: u32 } \
         impl A for R { fn a(&self) -> u32 { self.v } } impl B for R { fn b(&self) -> u32 { self.v } } \
         impl A for Q { fn a(&self) -> u32 { self.v + 1u32 } } ",
        "let r = R { v: 1u32 }; let q = Q { v: 2u32 }; out[id.x] = r.a() + r.b() + q.a();",
    ))
    .unwrap();
}

#[test]
fn a_trait_path_call_in_a_storage_place_is_refused_like_the_method_call() {
    let source = format!(
        "mod m {{ {TRAIT_ITEMS} #[kernel] pub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<uint>, mut bufs: RWStructuredBuffer<S>) {{ T::inc(&mut bufs[id.x], 1u32); out[id.x] = 1u32; }} }}"
    );
    assert_rejected(&source, Code::MutatingMethodOnSharedPlace);
}

#[test]
fn a_trait_declaration_alone_and_a_missing_impl_method_are_not_the_macros_business() {
    // A trait with no impl is accepted; the macro emits an interface nothing conforms to.
    let source = translate(&with_kernel(
        "pub trait Unused { fn m(&self) -> u32; } ",
        "out[id.x] = 1u32;",
    ))
    .unwrap();
    assert!(source.contains("interface Unused"), "{source}");
    // An impl that leaves out a method of its trait is rustc's E0046: the macro accepts it and the twin keeps the
    // impl as written, so the CPU build fails in rustc, never in slangc.
    let text = expansion_for(
        "mod m { pub trait T { fn a(&self) -> u32; fn b(&self) -> u32; } pub struct S { pub v: u32 } \
         impl T for S { fn a(&self) -> u32 { self.v } } \
         #[kernel] pub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) { \
         let s = S { v: 1u32 }; out[id.x] = s.a(); } }",
        crate::expand::Profile::Cpu,
    )
    .to_string();
    assert!(text.contains("impl T for S"), "{text}");
}

#[test]
fn a_trait_path_call_is_rewritten_inside_a_closure_a_helper_and_a_method() {
    let source = translate(&trait_module(
        "fn h(s: S) -> u32 { T::get(&s) } \
         pub struct W { pub s: S } impl W { pub fn read(&self) -> u32 { T::get(&self.s) } } ",
        "let f = |q: S| -> u32 { T::get(&q) }; let s = S { v: 1u32 }; let w = W { s: s }; \
         out[id.x] = f(s) + h(s) + w.read();",
    ))
    .unwrap();
    assert!(source.contains("q.get()"), "{source}");
    assert!(source.contains("s.get()"), "{source}");
    assert!(source.contains("this.s.get()"), "{source}");
}

#[test]
fn a_trait_mutating_call_in_an_indexed_place_is_refused_like_an_inherent_one() {
    // Plan case (d), second half: `out[c.n] = c.bump()` for a trait `&mut self` method, both spellings.
    let items = "pub struct Cnt { pub n: u32 } pub trait Bump { fn bump(&mut self) -> u32; } \
                 impl Bump for Cnt { fn bump(&mut self) -> u32 { self.n += 1u32; self.n } } ";
    assert_rejected(
        &with_kernel(items, "let mut c = Cnt { n: 0u32 }; out[c.n] = c.bump();"),
        Code::ForBoundSideEffect,
    );
    assert_rejected(
        &with_kernel(
            items,
            "let mut c = Cnt { n: 0u32 }; out[c.n] = Bump::bump(&mut c);",
        ),
        Code::ForBoundSideEffect,
    );
}

#[test]
fn a_closure_in_a_trait_impl_method_and_an_empty_trait_are_accepted() {
    translate(&with_kernel(
        "pub trait U { fn m(&self, k: u32) -> u32; } pub trait Empty { } pub struct R { pub v: u32 } \
         impl U for R { fn m(&self, k: u32) -> u32 { let f = |a: u32, b: u32| -> u32 { a * b }; f(self.v, k) } } \
         impl Empty for R { } ",
        "let r = R { v: 2u32 }; out[id.x] = r.m(3u32);",
    ))
    .unwrap();
}

// ---- Generic helpers and methods with trait bounds (slice m9.g2, D170) ----

/// Two traits, two structs, and impls: `S` implements both traits, `Q` the first.
const GENERIC_ITEMS: &str = "pub trait A { fn a(&self) -> u32; } pub trait B { fn b(&self) -> u32; } \
    pub struct S { pub v: u32 } pub struct Q { pub v: u32 } \
    impl A for S { fn a(&self) -> u32 { self.v } } impl B for S { fn b(&self) -> u32 { self.v + 1u32 } } \
    impl A for Q { fn a(&self) -> u32 { self.v * 2u32 } } ";

fn generic_module(extra_items: &str, body: &str) -> String {
    with_kernel(&format!("{GENERIC_ITEMS}{extra_items}"), body)
}

#[test]
fn generics_golden() {
    let source = translate(include_str!("../../../../tests/fixtures/generics.rs")).unwrap();
    assert_golden(
        &source.replace("\r\n", "\n"),
        "generics.slang",
        &include_str!("../../../../tests/fixtures/generics.slang").replace("\r\n", "\n"),
    );
}

#[test]
fn a_generic_helper_lowers_to_a_slang_generic_with_its_bounds() {
    let cases = [
        // Inline bounds, two of them.
        (
            "fn f<T: A + B>(t: T) -> u32 { t.a() + t.b() } ",
            "uint f<T : A & B>(T t)",
        ),
        // The same bounds in a `where` clause.
        (
            "fn f<T>(t: T) -> u32 where T: A + B { t.a() + t.b() } ",
            "uint f<T : A & B>(T t)",
        ),
        // Inline and `where` bounds merge, each trait once, in order.
        (
            "fn f<T: A>(t: T) -> u32 where T: B + A { t.a() + t.b() } ",
            "uint f<T : A & B>(T t)",
        ),
        // `Copy` says nothing on the GPU and is dropped, in each spelling.
        (
            "fn f<T: A + Copy + Copy>(t: T) -> u32 { t.a() } ",
            "uint f<T : A>(T t)",
        ),
        (
            "fn f<T: Copy + A>(t: T) -> u32 { t.a() } ",
            "uint f<T : A>(T t)",
        ),
        // A bound named by `self::`.
        (
            "fn f<T: self::A>(t: T) -> u32 { t.a() } ",
            "uint f<T : A>(T t)",
        ),
        // No user bound at all: a bare generic, and `-> T`.
        ("fn keep<T: A>(t: T) -> T { t } ", "T keep<T : A>(T t)"),
        (
            "fn keep<T: Copy + A>(t: T) -> T { t } ",
            "T keep<T : A>(T t)",
        ),
        // Two type parameters.
        (
            "fn f<T: A, U>(t: T, u: U) -> u32 where U: B { t.a() + u.b() } ",
            "uint f<T : A, U : B>(T t, U u)",
        ),
    ];
    for (items, expected) in cases {
        let source = translate(&generic_module(items, "out[id.x] = 1u32;"))
            .unwrap_or_else(|error| panic!("{items}: {error}"));
        assert!(source.contains(expected), "{items}\n{source}");
    }
}

#[test]
fn a_generic_method_lowers_inside_its_struct() {
    let source = translate(&generic_module(
        "impl S { pub fn g<T: A + B>(&self, t: T) -> u32 { self.v + t.a() + t.b() } } ",
        "let s = S { v: 1u32 }; out[id.x] = s.g(s);",
    ))
    .unwrap();
    assert!(source.contains("uint g<T : A & B>(T t)"), "{source}");
    // A `&mut self` method with a type parameter is `[mutating]` with the generic list after the name.
    let source = translate(&generic_module(
        "impl S { pub fn h<T: A>(&mut self, t: T) -> u32 { self.v += t.a(); self.v } } ",
        "let mut s = S { v: 1u32 }; let q = Q { v: 2u32 }; out[id.x] = s.h(q);",
    ))
    .unwrap();
    assert!(source.contains("[mutating] uint h<T : A>(T t)"), "{source}");
}

#[test]
fn a_generic_helper_can_call_methods_generics_and_be_called_from_a_closure_and_a_method() {
    translate(&generic_module(
        "fn inner<T: A>(t: T) -> u32 { t.a() } \
         fn outer<T: A + B + Copy>(t: T) -> u32 { inner(t) + t.b() + inner(t) } \
         fn same<T: A>(t: T) -> T { let c: T = t; c } \
         impl S { pub fn via(&self) -> u32 { let q = Q { v: self.v }; inner(q) } } ",
        "let s = S { v: 1u32 }; let f = |q: S| -> u32 { outer(q) + inner(q) }; \
         let t = same(s); out[id.x] = f(s) + s.via() + t.a();",
    ))
    .unwrap();
}

#[test]
fn a_generic_named_like_a_slang_interface_or_type_is_renamed() {
    let source = translate(&generic_module(
        "fn f<IFloat: A, float4: B>(x: IFloat, y: float4) -> u32 { x.a() + y.b() } ",
        "out[id.x] = 1u32;",
    ))
    .unwrap();
    assert!(
        source.contains(
            "uint f<__gust_r_IFloat : A, __gust_r_float4 : B>(__gust_r_IFloat x, __gust_r_float4 y)"
        ),
        "{source}"
    );
}

#[test]
fn the_cpu_twin_and_the_typecheck_item_keep_the_generics_as_plain_rust() {
    let source = format!(
        "mod m {{ {GENERIC_ITEMS} fn f<T: A + B + Copy>(t: T) -> u32 {{ t.a() + t.b() }} \
         impl S {{ pub fn g<T>(&self, t: T) -> T where T: A {{ t }} }} \
         #[kernel] pub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {{ \
         let s = S {{ v: 1u32 }}; out[id.x] = f(s) + s.g(s).a(); }} }}"
    );
    for profile in [crate::expand::Profile::Other, crate::expand::Profile::Cpu] {
        let text = expansion_for(&source, profile).to_string();
        assert!(
            text.contains("fn f < T : A + B + Copy > (t : T) -> u32"),
            "{text}"
        );
        assert!(
            text.contains("fn g < T > (& self , t : T) -> T where T : A"),
            "{text}"
        );
    }
}

#[test]
fn each_generic_refusal_carries_its_code() {
    let blank = "out[id.x] = 1u32;";
    let cases: Vec<(&str, String, Code)> = vec![
        // E0123: no explicit type arguments, and every type parameter fixed by a parameter
        (
            "turbofish on a helper",
            generic_module(
                "fn f<T: A>(t: T) -> u32 { t.a() } ",
                "let s = S { v: 1u32 }; out[id.x] = f::<S>(s);",
            ),
            Code::TurbofishOnGenericCall,
        ),
        (
            "turbofish on a method",
            generic_module(
                "impl S { pub fn g<T: A>(&self, t: T) -> u32 { t.a() } } ",
                "let s = S { v: 1u32 }; out[id.x] = s.g::<S>(s);",
            ),
            Code::TurbofishOnGenericCall,
        ),
        (
            "a type parameter no parameter fixes",
            generic_module("fn f<T: A>(n: u32) -> u32 { n } ", blank),
            Code::TurbofishOnGenericCall,
        ),
        // E0125: bounds
        (
            "std bound Add",
            generic_module("fn f<T: Add<Output = T>>(t: T) -> T { t } ", blank),
            Code::StdTraitBound,
        ),
        (
            "two std bounds",
            generic_module("fn f<T: PartialEq + PartialOrd>(t: T) -> T { t } ", blank),
            Code::StdTraitBound,
        ),
        (
            "std bound in a where clause",
            generic_module("fn f<T>(t: T) -> T where T: Clone { t } ", blank),
            Code::StdTraitBound,
        ),
        (
            "Sized",
            generic_module("fn f<T: Sized>(t: T) -> T { t } ", blank),
            Code::StdTraitBound,
        ),
        (
            "maybe Sized",
            generic_module("fn f<T: ?Sized>(t: T) -> T { t } ", blank),
            Code::StdTraitBound,
        ),
        (
            "a trait the module does not declare",
            generic_module("fn f<T: Unknown>(t: T) -> T { t } ", blank),
            Code::StdTraitBound,
        ),
        (
            "Fn bound",
            generic_module("fn f<T: Fn(u32) -> u32>(t: T) -> T { t } ", blank),
            Code::StdTraitBound,
        ),
        // E0114: the generic list outside the contract
        (
            "lifetime parameter",
            generic_module("fn f<'x>(n: u32) -> u32 { n } ", blank),
            Code::ExternOrGenericFunction,
        ),
        (
            "lifetime bound",
            generic_module("fn f<T: A + 'static>(t: T) -> T { t } ", blank),
            Code::ExternOrGenericFunction,
        ),
        (
            "const generic",
            generic_module("fn f<const N: usize>(n: u32) -> u32 { n } ", blank),
            Code::ExternOrGenericFunction,
        ),
        (
            "generic method with a const generic",
            generic_module(
                "impl S { pub fn f<const N: usize>(&self) -> u32 { 1u32 } } ",
                blank,
            ),
            Code::ExternOrGenericFunction,
        ),
        (
            "a predicate on a type that is not a parameter",
            generic_module("fn f<T: A>(t: T) -> T where u32: A { t } ", blank),
            Code::ExternOrGenericFunction,
        ),
        (
            "the parameter inside an Option",
            generic_module("fn f<T: A>(t: T, o: Option<T>) -> T { t } ", blank),
            Code::ExternOrGenericFunction,
        ),
        (
            "the parameter inside an array result",
            generic_module("fn f<T: A + Copy>(t: T) -> [T; 2] { [t, t] } ", blank),
            Code::ExternOrGenericFunction,
        ),
        (
            "a closure that names the parameter",
            generic_module(
                "fn f<T: A>(t: T) -> u32 { let c = |x: T| -> u32 { 1u32 }; 1u32 } ",
                blank,
            ),
            Code::ExternOrGenericFunction,
        ),
        (
            "generic kernel",
            format!(
                "mod m {{ {GENERIC_ITEMS} #[kernel] pub fn run<T: A>(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {{ out[id.x] = 1u32; }} }}"
            ),
            Code::ExternOrGenericFunction,
        ),
        (
            "generic impl",
            generic_module("impl<T> S { } ", blank),
            Code::ExternOrGenericFunction,
        ),
        (
            "generic associated function",
            generic_module(
                "impl S { pub fn make<T: A>(t: T) -> u32 { t.a() } } ",
                blank,
            ),
            Code::ExternOrGenericFunction,
        ),
        // E0103: generic structs stay refused
        (
            "generic struct",
            generic_module("pub struct G<T> { pub v: T } ", blank),
            Code::GenericStruct,
        ),
        // E0124: trait methods are not generic
        (
            "generic trait method",
            generic_module("pub trait U { fn m<X: A>(&self, x: X) -> u32; } ", blank),
            Code::TraitFeature,
        ),
        (
            "generic method in a trait impl",
            generic_module(
                "pub trait U { fn m(&self) -> u32; } impl U for S { fn m<X>(&self) -> u32 { 1u32 } } ",
                blank,
            ),
            Code::TraitFeature,
        ),
        (
            "a trait named Copy",
            generic_module("pub trait Copy { fn m(&self) -> u32; } ", blank),
            Code::TraitFeature,
        ),
        // E0218: `impl Trait` stays
        (
            "impl Trait argument",
            generic_module("fn f(t: impl A) -> u32 { 1u32 } ", blank),
            Code::TraitTypeUse,
        ),
        // E0328: a parameter named like an item or a type of the dialect
        (
            "parameter named like a struct",
            generic_module("fn f<S: A>(t: S) -> S { t } ", blank),
            Code::MethodNameClash,
        ),
        (
            "parameter named like a trait",
            generic_module("fn f<A: B>(t: A) -> A { t } ", blank),
            Code::TraitTypeUse,
        ),
        // M1 (review m9.g2): every type parameter needs a trait of the module; `Copy` does not count.
        (
            "unbounded type parameter",
            generic_module("fn f<T>(t: T) -> T { t } ", blank),
            Code::StdTraitBound,
        ),
        (
            "Copy alone",
            generic_module("fn f<T: Copy>(t: T) -> T { t } ", blank),
            Code::StdTraitBound,
        ),
        (
            "Copy alone in a where clause",
            generic_module("fn f<T>(t: T) -> T where T: Copy { t } ", blank),
            Code::StdTraitBound,
        ),
        (
            "unbounded type parameter of a method",
            generic_module("impl S { pub fn g<T>(&self, t: T) -> T { t } } ", blank),
            Code::StdTraitBound,
        ),
        (
            "second type parameter unbounded",
            generic_module("fn f<T: A, U>(t: T, u: U) -> u32 { t.a() } ", blank),
            Code::StdTraitBound,
        ),
        // A literal as the argument of an unbounded `T` (the review's shift scenario) never reaches slangc.
        (
            "unsuffixed literal through an unbounded identity",
            generic_module(
                "fn keep<T: Copy>(t: T) -> T { t } ",
                "out[id.x] = (keep(1) << 31u32) >> 31u32;",
            ),
            Code::StdTraitBound,
        ),
        // S4: the spellings the emitter maps to `uint3`.
        (
            "parameter named GroupId",
            generic_module("fn f<GroupId: A>(t: GroupId) -> u32 { t.a() } ", blank),
            Code::MethodNameClash,
        ),
        (
            "parameter named LocalId",
            generic_module("fn f<LocalId: A>(t: LocalId) -> u32 { t.a() } ", blank),
            Code::MethodNameClash,
        ),
        (
            "parameter named SV_DispatchThreadID",
            generic_module(
                "fn f<SV_DispatchThreadID: A>(t: SV_DispatchThreadID) -> u32 { t.a() } ",
                blank,
            ),
            Code::MethodNameClash,
        ),
        (
            "parameter named like a vector type",
            generic_module("fn f<Vec4: A>(t: Vec4) -> Vec4 { t } ", blank),
            Code::MethodNameClash,
        ),
        (
            "parameter named u32",
            generic_module("fn f<u32: A>(t: u32) -> u32 { t } ", blank),
            Code::MethodNameClash,
        ),
        // E0120: recursion through a generic, and through the impl of a bound
        (
            "direct recursion",
            generic_module(
                "fn f<T: A>(t: T, n: u32) -> u32 { f(t, n) } ",
                "let s = S { v: 1u32 }; out[id.x] = f(s, 1u32);",
            ),
            Code::RecursiveCall,
        ),
        (
            "recursion through a bound's impl",
            with_kernel(
                "pub trait U { fn m(&self) -> u32; } pub struct R { pub v: u32 } \
                 impl U for R { fn m(&self) -> u32 { h(R { v: self.v }) } } \
                 fn h<T: U>(t: T) -> u32 { t.m() } ",
                "let r = R { v: 1u32 }; out[id.x] = h(r);",
            ),
            Code::RecursiveCall,
        ),
        // D154: a barrier reached only through a bound's impl is refused at the impl
        (
            "barrier in the impl of a bound",
            with_kernel(
                "pub trait U { fn m(&self) -> u32; } pub struct R { pub v: u32 } \
                 impl U for R { fn m(&self) -> u32 { workgroup_barrier(); 1u32 } } \
                 fn h<T: U>(t: T) -> u32 { t.m() } ",
                "let r = R { v: 1u32 }; out[id.x] = h(r);",
            ),
            Code::BarrierPosition,
        ),
    ];
    let mut misses = Vec::new();
    for (label, source, code) in &cases {
        match translate(source) {
            Ok(_) => misses.push(format!("{label}: accepted")),
            Err(error) => {
                let codes = crate::diagnostics::testing::codes_of(&error);
                if codes.first() != Some(code) {
                    misses.push(format!("{label}: wanted {code:?}, got {codes:?}: {error}"));
                } else {
                    assert_code_for(&error, *code, label);
                }
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn operators_on_a_type_parameter_are_rustcs_to_refuse() {
    // With no std bound a `T` has no operators in Rust, so rustc refuses these on the twin and the typecheck item (the UI
    // fixture generic-arith pins the error); the macro lets the text through and no Slang from it is ever built.
    translate(&generic_module(
        "fn f<T: A + Copy>(t: T) -> T { t + t } ",
        "out[id.x] = 1u32;",
    ))
    .unwrap();
}
