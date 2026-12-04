//! The `__gust_keep` helper in the macro (slices fx.wgsl and m9.f1; D72): the wrapper around a `<` comparison that is
//! followed by another element of a list, where it is added and where it is not, its definition for every list kind,
//! and its gating on use.

use crate::regression_tests::translate;

/// A kernel body in a module that has the `both` helper, translated for the `__gust_keep` tests.
fn keep_module(body: &str) -> String {
    translate(&format!(
        "mod m {{
            fn both(x: bool, y: bool) -> bool {{ if x {{ return y; }} return false; }}
            fn all3(x: bool, y: bool, z: bool) -> bool {{ if x {{ if y {{ return z; }} }} return false; }}
            #[kernel] fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<uint>) {{
                let a: uint = out[0];
                let b: uint = out[1];
                let c: int = out[2] as int;
                let d: int = out[3] as int;
                let t: bool = a == b;
                {body}
            }}
        }}"
    ))
    .unwrap()
}

/// WGSL reads `name < .. >` as a template list and slangc drops the parentheses around a comparison argument, so a
/// `<` comparison that is followed by another element of the same list goes through the gated `__gust_keep` helper
/// (naga's lexer and the fx.wgsl probes). The call arguments and the array elements are the lists; the operands of `^`
/// are not (a `^` has no comma, and the comparison stays inside its own parentheses).
#[test]
fn less_than_list_elements_go_through_keep() {
    let source = keep_module(
        "let r: bool = both(a < b, c > d);
         let s: bool = both((a < b), c >= d);
         let u: bool = all3(t, a < b, c > d);
         let v: bool = (a < b) ^ (c > d);
         let w: bool = both(both(a < b, t), c > d);
         let x: bool = both(a < b && t, c > d);
         let y: bool = both(t && a < b, c > d);
         let z: bool = both(t || (a < b), c > d);
         out[4] = a;",
    );
    assert!(
        source.contains("bool __gust_keep(bool value) { return value; }"),
        "{source}"
    );
    for wrapped in [
        "both(__gust_keep((a < b)), (c > d))",
        "both(__gust_keep(((a < b))), (c >= d))",
        "all3(t, __gust_keep((a < b)), (c > d))",
        // The inner list is wrapped as well: its `<` is followed by `t`.
        "both(both(__gust_keep((a < b)), t), (c > d))",
    ] {
        assert!(source.contains(wrapped), "missing {wrapped}\n{source}");
    }
    // The operands of `^` are not a list: the comparison stays in its own parentheses, with no `__gust_keep`.
    assert!(source.contains("(((a < b)) ^ ((c > d)))"), "{source}");
    // A `&&` ends a candidate, so it is not a list element that is a `<`.
    assert!(source.contains("both(((a < b) && t), (c > d))"), "{source}");
    // A `<` after a `&&` or `||` stays pending until a later `>`, so the whole element is wrapped.
    for wrapped in [
        "both(__gust_keep((t && (a < b))), (c > d))",
        "both(__gust_keep((t || ((a < b)))), (c > d))",
    ] {
        assert!(source.contains(wrapped), "missing {wrapped}\n{source}");
    }

    // The helper is declared once, before its first use.
    assert_eq!(source.matches("bool __gust_keep(").count(), 1, "{source}");
    assert!(
        source.find("bool __gust_keep(") < source.find("void gpu_m_run"),
        "{source}"
    );
}

/// Elements that cannot open a candidate that a later `>` closes stay as they are.
#[test]
fn keep_is_not_added_where_the_list_cannot_misparse() {
    let source = keep_module(
        "let r1: bool = both(c > d, a < b);
         let r2: bool = both(a <= b, c > d);
         let r3: bool = both(a > b, t);
         let r4: bool = all3(t, c > d, a < b);
         let r5: bool = both(a < b, t);
         let r6: bool = (a < b) & (c > d);
         let r7: bool = (a < b) == (c > d);
         let r8: bool = (a < b) && (c > d);
         let r9: bool = a < b;
         let q: bool = (a >= b) ^ (c <= d);
         if a < b { out[4] = a; }
         out[5] = a;",
    );
    // `r5` has a `<` that another element follows, so it is the only wrapped list.
    assert_eq!(source.matches("__gust_keep(").count(), 2, "{source}");
    assert!(source.contains("both(__gust_keep((a < b)), t)"), "{source}");
    for plain in [
        "both((c > d), (a < b))",
        "both((a <= b), (c > d))",
        "both((a > b), t)",
        "all3(t, (c > d), (a < b))",
        "(((a >= b)) ^ ((c <= d)))",
    ] {
        assert!(source.contains(plain), "missing {plain}\n{source}");
    }
}

/// Every list kind that wraps an element defines the helper on its own (m9.f1: the scan missed method calls, so a
/// module whose only wrapped list was a method call failed in slangc with an undefined `__gust_keep`). Each module
/// here has exactly one wrapped list, so the helper's definition must come from that list alone. The macro crate has
/// no slangc (the compile tests live in `gust-compute-wgpu`, which depends on it), so this test is textual: slangc
/// compiles the method-only module (`keep_methods`) and the all-kinds module (`keep_calls`) in
/// `crates/gust-wgpu/tests/m9_methods_mut.rs`. Arrays are not in the dialect before m9 r1, and constructor and
/// subgroup operands are not `bool`, so those lists have no case here.
#[test]
fn keep_helper_is_defined_for_each_list_kind() {
    let module = |extra: &str, body: &str| {
        translate(&format!(
            "mod m {{
                pub struct S {{ pub n: uint }}
                impl S {{
                    pub fn get(&self, x: bool, y: bool) -> uint {{ if x {{ if y {{ return 1u32; }} }} self.n }}
                    pub fn put(&mut self, x: bool, y: bool) {{ if x {{ if y {{ self.n = 1u32; }} }} }}
                    pub fn make(x: bool, y: bool) -> uint {{ if x {{ if y {{ return 1u32; }} }} 0u32 }}
                    {extra}
                }}
                fn plain(x: bool, y: bool) -> uint {{ if x {{ if y {{ return 1u32; }} }} 0u32 }}
                #[kernel] fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<uint>) {{
                    let a: uint = out[0];
                    let mut s = S {{ n: a }};
                    {body}
                }}
            }}"
        ))
        .unwrap()
    };
    for (kind, body, wrapped) in [
        (
            "method call, &self",
            "out[1] = s.get(a < 3u32, a > 1u32);",
            "s.get(__gust_keep(",
        ),
        (
            "method call, &mut self",
            "s.put(a < 3u32, a > 1u32); out[1] = s.n;",
            "s.put(__gust_keep(",
        ),
        (
            "associated function",
            "out[1] = S::make(a < 3u32, a > 1u32);",
            "make(__gust_keep(",
        ),
        (
            "Self:: call in a method",
            "out[1] = s.again(a);",
            "make(__gust_keep(",
        ),
        (
            "function call",
            "out[1] = plain(a < 3u32, a > 1u32);",
            "plain(__gust_keep(",
        ),
    ] {
        let extra = "pub fn again(&self, a: uint) -> uint { Self::make(a < 3u32, a > 1u32) }";
        let source = module(if kind.starts_with("Self") { extra } else { "" }, body);
        assert_eq!(
            source.matches("bool __gust_keep(bool value)").count(),
            1,
            "{kind}: no helper definition\n{source}"
        );
        assert!(
            source.contains(wrapped),
            "{kind}: missing {wrapped}\n{source}"
        );
        // The helper is defined before its first use.
        assert!(
            source.find("bool __gust_keep(bool") < source.find("(__gust_keep("),
            "{kind}: {source}"
        );
    }
    // A `<` in the last argument defines nothing.
    let none = module(
        "",
        "out[1] = s.get(a > 1u32, a < 3u32); s.put(a > 1u32, a <= 3u32); out[2] = S::make(a > 1u32, a < 3u32);",
    );
    assert!(!none.contains("__gust_keep"), "{none}");
}

/// `__gust_keep` is emitted only in a module that has a list with a wrapped element, like the other `__gust_*`
/// helpers, wherever that list is (here in a helper function, which the kernel calls).
#[test]
fn keep_helper_is_gated_on_use() {
    let without = keep_module(
        "let r: bool = both(c > d, a < b);
         let s: bool = (a < b) == (c > d);
         if both(t, a <= b) { out[4] = a; }
         out[5] = a;",
    );
    assert!(!without.contains("__gust_keep"), "{without}");

    let helper_only = translate(
        "mod m {
            fn wide(a: uint, b: uint, c: int, d: int) -> bool {
                (a < b) ^ (c > d)
            }
            #[kernel] fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<uint>) {
                if wide(out[0], out[1], 1i32, 2i32) { out[2] = 1u32; }
            }
        }",
    )
    .unwrap();
    // `^` on two comparisons is no list (m14.xorrm): it asks for no keep helper and no xor helper.
    assert!(!helper_only.contains("__gust_keep"), "{helper_only}");
    assert!(!helper_only.contains("__gust_xor"), "{helper_only}");
    assert!(
        helper_only.contains("(((a < b)) ^ ((c > d)))"),
        "{helper_only}"
    );

    // `Some`, `Ok`, `Err` and the atomic calls build their own argument lists and never use it.
    let constructors = translate(
        "mod m {
            #[kernel] fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<uint>) {
                let a: uint = out[0];
                let o: Option<bool> = Some(a < 5u32);
                if o.unwrap_or(a > 1u32) { out[1] = 1u32; }
            }
        }",
    )
    .unwrap();
    assert!(!constructors.contains("__gust_keep"), "{constructors}");
}
