//! `gpu_assert!` and the `GUST_DEBUG=1` switch in the macro (slices m14.g3a1, m14.g3a2 and m14.wgcmp, D240): the kernel
//! with the switch off and on, the form and place rules, the condition rules, the workgroup array comparison, the
//! binding budget, the export-mode refusal and the refusals in a closure, a method and a pixel kernel.

use crate::{
    diagnostics::{
        Code,
        testing::{assert_code, assert_code_for, assert_rendered_code},
    },
    expand::kernel_options,
    regression_tests::{
        assert_rejected, expanded_pixel_kernel, translate, translate_with_lines, with_kernel,
    },
    slang::emit_kernel,
};

// --- `gpu_assert!` and the `GUST_DEBUG=1` switch (m14.g3a1, D240) ---

/// A kernel with one assert, on line 5, column 5.
const ASSERT_KERNEL: &str = "mod m {\n#[kernel]\npub fn run(id: SV_DispatchThreadID, values: StructuredBuffer<u32>, mut out: RWStructuredBuffer<u32>) {\n    let i = id.x;\n    gpu_assert!(values[i] < 10u32);\n    out[i] = values[i];\n}\n}";
/// The same kernel without the assert.
const NO_ASSERT_KERNEL: &str = "mod m {\n#[kernel]\npub fn run(id: SV_DispatchThreadID, values: StructuredBuffer<u32>, mut out: RWStructuredBuffer<u32>) {\n    let i = id.x;\n    out[i] = values[i];\n}\n}";

#[test]
fn gpu_assert_with_the_switch_off_is_the_kernel_without_it() {
    let _off = crate::slang::debug::force_switch(false);
    let with = translate_with_lines(ASSERT_KERNEL).unwrap();
    let without = translate_with_lines(NO_ASSERT_KERNEL).unwrap();
    assert_eq!(
        with.source, without.source,
        "the Slang is byte for byte the same"
    );
    assert!(!with.source.contains("__gust_debug"));
    assert!(with.sites.is_empty());
    // The statement after the assert keeps its record: the lines map to the Rust lines of the kernel with the assert,
    // which are the same up to the line the assert took.
    assert_eq!(with.lines.len(), without.lines.len());
    // A statement that is last and a tail: the assert leaves no gap in the statement indices either.
    let tail = "mod m {\n#[kernel]\npub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {\n    out[id.x] = 1u32;\n    gpu_assert!(id.x < 100u32);\n}\n}";
    let tail_without = "mod m {\n#[kernel]\npub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {\n    out[id.x] = 1u32;\n}\n}";
    assert_eq!(translate(tail).unwrap(), translate(tail_without).unwrap());
}

#[test]
fn gpu_assert_with_the_switch_on_declares_the_buffer_and_lowers_to_a_closed_if() {
    let _on = crate::slang::debug::force_switch(true);
    let emitted = translate_with_lines(ASSERT_KERNEL).unwrap_or_else(|error| panic!("{error}"));
    let text = &emitted.source;
    // Two bindings of the kernel, so the debug buffer is binding 2.
    assert!(
        text.contains("[[vk::binding(2, 0)]] RWStructuredBuffer<Atomic<uint>> __gust_debug;"),
        "{text}"
    );
    assert!(
        text.contains("void __gust_debug_fault(uint site, uint3 element)"),
        "{text}"
    );
    assert!(text.contains("if (!("), "{text}");
    assert!(text.contains("__gust_debug_fault(0u, id);"), "{text}");
    assert_eq!(emitted.sites.len(), 1);
    let site = &emitted.sites[0];
    assert_eq!((site.line, site.column), (5, 5));
    assert_eq!(site.text.replace(' ', ""), "values[i]<10u32");
    // The statement after the assert is still emitted: record, then run unchanged.
    assert!(text.contains("out[i] = values[i];"), "{text}");
    // The line table still maps every statement.
    assert!(!emitted.lines.is_empty());
}

#[test]
fn a_kernel_without_an_assert_is_the_same_with_the_switch_on() {
    let off = {
        let _off = crate::slang::debug::force_switch(false);
        translate_with_lines(NO_ASSERT_KERNEL).unwrap()
    };
    let _on = crate::slang::debug::force_switch(true);
    let on = translate_with_lines(NO_ASSERT_KERNEL).unwrap();
    assert_eq!(off.source, on.source);
    assert!(on.sites.is_empty());
}

#[test]
fn gpu_assert_takes_exactly_one_expression() {
    for body in [
        "gpu_assert!();",
        "gpu_assert!(values[i] < 10u32, \"message\");",
        "gpu_assert!(values[i] < 10u32,);",
        "gpu_assert!(values[i] <);",
    ] {
        let source = format!(
            "mod m {{\n#[kernel]\npub fn run(id: SV_DispatchThreadID, values: StructuredBuffer<u32>) {{\n    let i = id.x;\n    {body}\n}}\n}}"
        );
        assert_rejected(&source, Code::GpuAssertForm);
    }
}

#[test]
fn gpu_assert_stands_in_a_kernel_body_only() {
    let helper = "mod m {\nfn check(x: u32) {\n    gpu_assert!(x < 10u32);\n}\n#[kernel]\npub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {\n    check(id.x);\n    out[id.x] = 1u32;\n}\n}";
    assert_rejected(helper, Code::GpuAssertPlace);
    // The condition is judged like any other expression of the body, with the switch off too.
    let bad = "mod m {\n#[kernel]\npub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {\n    gpu_assert!(Vec::new().is_empty());\n    out[id.x] = 1u32;\n}\n}";
    let _off = crate::slang::debug::force_switch(false);
    assert_rejected(bad, Code::UnsupportedMethod);
}

#[test]
fn a_gpu_assert_condition_is_accepted_alike_with_the_switch_on_and_off() {
    // m14.g3a2: a `return`, `break` or `continue` that leaves the condition is GUST-E0760 by name; any other construct
    // the emitter refuses in a condition (GUST-E0811) is refused with the switch off as well, with the same text.
    let kernel = |condition: &str| {
        format!(
            "mod m {{\n#[kernel]\npub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {{\n    \
             gpu_assert!({condition});\n    out[id.x] = 1u32;\n}}\n}}"
        )
    };
    let outcome = |source: &str, switch: bool| {
        let _forced = crate::slang::debug::force_switch(switch);
        translate(source)
            .map(drop)
            .map_err(|error| error.to_string())
    };
    for (condition, word) in [
        ("{ if id.x > 3u32 { return; } true }", "return"),
        ("{ if id.x > 3u32 { break; } true }", "break"),
        ("{ if id.x > 3u32 { continue; } true }", "continue"),
        // a labelled jump to a label the condition does not declare, and a `return` inside a loop of its own
        ("{ if id.x > 3u32 { break 'outer; } true }", "break"),
        (
            "{ for k in 0u32..4u32 { if k > 2u32 { return; } } true }",
            "return",
        ),
        // the iterable of a `for` and the test of a `while` belong to the code around the loop
        (
            "{ for k in 0u32..({ if id.x > 3u32 { break; } 4u32 }) { } true }",
            "break",
        ),
        (
            "{ while ({ if id.x > 3u32 { continue; } false }) { } true }",
            "continue",
        ),
    ] {
        let source = kernel(condition);
        for switch in [false, true] {
            let _forced = crate::slang::debug::force_switch(switch);
            let error = translate(&source).expect_err(&source);
            assert_code_for(&error, Code::GpuAssertForm, &source);
            let text = error.to_string();
            assert!(
                text.contains(&format!("cannot `{word}` out of itself")),
                "{text}"
            );
        }
    }
    // A block that does not jump, a macro that might (`my_exit!` stands for a `macro_rules!` of the code around the
    // module that expands to `return`; the translator sees its tokens only), a nested `fn` with a `return` and a closure
    // with a `return`: the same outcome with the switch on and off. A block, a statement macro and a closure in a
    // block are the emitter's GUST-E0811 in both builds, the call of a nested `fn` is the validator's GUST-E0302, a
    // labelled block is its label rule GUST-E0403, and none of them is GUST-E0760: a nested item and a closure keep their own `return`.
    for (condition, code) in [
        ("{ let mut x = id.x; x += 1u32; x < 4u32 }", "GUST-E0811"),
        ("{ my_exit!(); true }", "GUST-E0811"),
        (
            "{ fn inner(x: u32) -> bool { if x > 2u32 { return false; } true } inner(id.x) }",
            "GUST-E0302",
        ),
        (
            "{ let f = |x: u32| -> bool { if x > 2u32 { return false; } true }; f(id.x) }",
            "GUST-E0811",
        ),
        (
            "{ 'a: { if id.x > 3u32 { break 'a; } } true }",
            "GUST-E0403",
        ),
    ] {
        let source = kernel(condition);
        let off = outcome(&source, false);
        let on = outcome(&source, true);
        assert_eq!(off, on, "{condition}");
        let text = off.expect_err(condition);
        assert!(text.contains(code), "{condition}: {text}");
        assert!(!text.contains("out of itself"), "{condition}: {text}");
    }
    // A bare block as the iterable of a `for` parses as the loop body (an open range, GUST-E0411): the same in both
    // builds, and the jump in it stays inside the loop it belongs to.
    let bare = kernel("{ for k in 0u32..{ if id.x > 3u32 { break; } 4u32 } { } true }");
    assert_eq!(outcome(&bare, false), outcome(&bare, true));
    let text = outcome(&bare, false).expect_err(&bare);
    assert!(text.contains("GUST-E0411"), "{text}");
    // An array comparison is the emitter's GUST-E0811 with the switch on; the validator hands it the same tables, so
    // the switch off refuses it with the same text (a local, a constant and a field of a struct).
    let arrays = |item: &str, setup: &str, condition: &str| {
        format!(
            "mod m {{\n{item}\n#[kernel]\npub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {{\n    \
             {setup}\n    gpu_assert!({condition});\n    out[id.x] = 1u32;\n}}\n}}"
        )
    };
    let two = "let a: [u32; 2] = [1u32, 2u32]; let b: [u32; 2] = [out[id.x], 2u32];";
    for source in [
        arrays("", two, "a == b"),
        arrays(
            "const EXPECTED: [u32; 2] = [1u32, 2u32];",
            two,
            "b == EXPECTED",
        ),
        arrays(
            "pub struct S { pub items: [u32; 2] }",
            "let s: S = S { items: [1u32, 2u32] }; let t: S = S { items: [out[id.x], 2u32] };",
            "s.items == t.items",
        ),
    ] {
        let off = outcome(&source, false);
        assert_eq!(off, outcome(&source, true), "{source}");
        let text = off.expect_err(&source);
        assert!(text.contains("GUST-E0811"), "{source}: {text}");
        assert!(text.contains("arrays are not compared"), "{source}: {text}");
    }
    // The same condition without the block is accepted by both builds.
    for switch in [false, true] {
        let _forced = crate::slang::debug::force_switch(switch);
        translate(&kernel("id.x < 4u32")).unwrap_or_else(|error| panic!("{error}"));
    }
    // A jump that stays inside a loop or a labelled block of the condition is not the jump rule's concern.
    for condition in [
        "{ let mut n = 0u32; for k in 0u32..4u32 { if k > 2u32 { break; } n += k; } n < 10u32 }",
        "{ let mut n = 0u32; 'a: for k in 0u32..4u32 { if k > 2u32 { continue 'a; } n += k; } n < 10u32 }",
        "{ let v: u32 = 'a: { if true { break 'a 1u32; } 2u32 }; v < 4u32 }",
        "{ let f = |x: u32| -> bool { if x > 2u32 { return false; } true }; f(1u32) }",
        "{ fn inner() -> bool { return true; } inner() }",
        "{ let f = async { return 1u32; }; true }",
    ] {
        let expression = crate::diagnostics::testing::parse_str::<syn::Expr>(condition).unwrap();
        assert_eq!(
            crate::slang::debug::escaping_exit(&expression),
            None,
            "{condition}"
        );
    }
}

#[test]
fn a_workgroup_array_compared_in_a_gpu_assert_is_refused_alike_with_the_switch_on_and_off() {
    // m14.wgcmp: under the `spirv-route` guards the emitter's table holds the `Workgroup<[T; N]>` parameters, so it
    // refuses a comparison of one with another array (GUST-E0811); the validator hands the same table to its check, so
    // the switch off refuses it with the same text (a local, a constant and a parameter on the other side).
    let _guards = crate::slang::guards::Forced::new(true);
    let shell = |item: &str, body: &str| {
        format!(
            "mod m {{\n{item}\n#[kernel(workgroup_size(64, 1, 1), cpu = \"unsupported\")]\npub fn run(id: SV_DispatchThreadID, \
             mut wg: Workgroup<[u32; 2]>, mut other: Workgroup<[u32; 2]>, mut out: RWStructuredBuffer<u32>) {{\n    \
             {body}\n    out[id.x] = 1u32;\n}}\n}}"
        )
    };
    let kernel = |item: &str, setup: &str, condition: &str| {
        shell(item, &format!("{setup}\n    gpu_assert!({condition});"))
    };
    let outcome = |source: &str, switch: bool| {
        let _forced = crate::slang::debug::force_switch(switch);
        translate(source)
            .map(drop)
            .map_err(|error| error.to_string())
    };
    // The emitter alone (no validator) with the switch on: its own refusal, to compare with the validator's.
    let emitted = |source: &str| {
        let _forced = crate::slang::debug::force_switch(true);
        let module: syn::ItemMod = crate::diagnostics::testing::parse_str(source).unwrap();
        let function = module
            .content
            .as_ref()
            .unwrap()
            .1
            .iter()
            .find_map(|item| match item {
                syn::Item::Fn(function) if function.sig.ident == "run" => Some(function),
                _ => None,
            })
            .unwrap();
        let options = kernel_options(function)
            .unwrap()
            .expect("kernel has #[kernel] attribute");
        emit_kernel(&module, function, options)
            .map(drop)
            .map_err(|error| error.to_string())
    };
    let local = "let a: [u32; 2] = [1u32, 2u32];";
    for source in [
        kernel("", local, "wg == a"),
        kernel("", local, "a != wg"),
        kernel(
            "const EXPECTED: [u32; 2] = [1u32, 2u32];",
            "",
            "wg == EXPECTED",
        ),
        // a constant of another length is an array operand all the same
        kernel(
            "const EXPECTED: [u32; 3] = [1u32, 2u32, 3u32];",
            "",
            "wg != EXPECTED",
        ),
        kernel("", "", "wg == other"),
        kernel("", "", "wg < other"),
        // the assert inside a loop and inside a block
        shell("", "for k in 0u32..2u32 { gpu_assert!(wg == other); }"),
        shell("", "if id.x < 2u32 { gpu_assert!(wg == other); }"),
    ] {
        let off = outcome(&source, false);
        assert_eq!(off, outcome(&source, true), "{source}");
        let text = off.clone().expect_err(&source);
        assert!(text.contains("GUST-E0811"), "{source}: {text}");
        assert!(text.contains("arrays are not compared"), "{source}: {text}");
        // The validator's text is the emitter's own, not merely the same code.
        assert_eq!(emitted(&source), off, "{source}");
    }
    // A local that shares the parameter's name makes the name ambiguous: both builds accept it alike, and the emitter's
    // own table keeps the local (`or_insert`).
    let shadow = kernel("", "let wg: [u32; 3] = [1u32, 2u32, 3u32];", "wg == other");
    assert_eq!(outcome(&shadow, false), outcome(&shadow, true), "{shadow}");
    // With the guards off neither table holds the parameter: both builds accept the comparison alike.
    {
        let _off = crate::slang::guards::Forced::new(false);
        let source = kernel("", local, "wg == a");
        assert_eq!(outcome(&source, false), outcome(&source, true), "{source}");
        outcome(&source, false).unwrap_or_else(|error| panic!("{error}"));
    }
    // A comparison of one element stays accepted by both builds.
    for condition in ["wg[0u32] == other[1u32]", "wg[id.x % 2u32] < 4u32"] {
        let source = kernel("", "", condition);
        for switch in [false, true] {
            outcome(&source, switch).unwrap_or_else(|error| panic!("{condition}: {error}"));
        }
    }
}

#[test]
fn a_debug_kernel_with_eight_storage_buffers_has_no_binding_left() {
    let params = (0..8)
        .map(|n| format!("b{n}: StructuredBuffer<u32>"))
        .collect::<Vec<_>>()
        .join(", ");
    let source = format!(
        "mod m {{\n#[kernel]\npub fn run(id: SV_DispatchThreadID, {params}) {{\n    gpu_assert!(b0[id.x] < 10u32);\n}}\n}}"
    );
    {
        let _off = crate::slang::debug::force_switch(false);
        translate(&source)
            .unwrap_or_else(|error| panic!("the switch off is not bound by the budget: {error}"));
    }
    let _on = crate::slang::debug::force_switch(true);
    assert_rejected(&source, Code::DebugBindingBudget);
}

#[test]
fn the_debug_build_is_refused_in_export_mode_and_costs_nothing_without_an_assert() {
    use crate::expand::{Environment, Profile, expand_in};
    let environment = |export: Option<&str>| Environment {
        manifest_dir: None,
        export_dir: export.map(std::path::PathBuf::from),
        package: Some("demo".to_owned()),
        reported_file: None,
    };
    let module =
        || -> syn::ItemMod { crate::diagnostics::testing::parse_str(ASSERT_KERNEL).unwrap() };
    let _on = crate::slang::debug::force_switch(true);
    let error = expand_in(module(), &environment(Some("records")), Profile::Other)
        .expect_err("export mode");
    assert_code(&error, Code::DebugWithExport);
    // Outside export mode the expansion carries the debug facts, the hidden parameter and the debug-assertions check.
    let expanded = expand_in(module(), &environment(None), Profile::Other)
        .unwrap()
        .to_string();
    for needle in [
        "__gust_debug_parameter",
        "with_debug",
        "debug_assertions",
        "DebugSite",
    ] {
        assert!(
            expanded.contains(needle),
            "{needle} is missing from the expansion"
        );
    }
    drop(_on);
    // Switch off: none of it.
    let _off = crate::slang::debug::force_switch(false);
    let plain = expand_in(module(), &environment(None), Profile::Other)
        .unwrap()
        .to_string();
    assert!(!plain.contains("__gust_debug"), "{plain}");
    assert!(!plain.contains("with_debug"), "{plain}");
}

#[test]
fn gpu_assert_is_refused_in_a_closure_a_method_and_a_pixel_kernel() {
    for switch in [false, true] {
        let _forced = crate::slang::debug::force_switch(switch);
        let closure = with_kernel(
            "",
            "let f = |x: u32| -> u32 { gpu_assert!(x < 10u32); x }; out[id.x] = f(id.x);",
        );
        assert_rejected(&closure, Code::GpuAssertPlace);
        let method = with_kernel(
            "pub struct S { pub n: u32 } impl S { fn check(&self) { gpu_assert!(self.n < 10u32); } }",
            "out[id.x] = id.x;",
        );
        assert_rejected(&method, Code::GpuAssertPlace);
    }
    // A pixel kernel has no debug buffer. The shape classifier knows no rule for the macro, so it keeps such a kernel
    // `grid`-only: a `pixel` pin is refused as E0723, with the switch on or off (the E0761 branch of the emitter is
    // the defence behind that, reached by no source today).
    let body = "gpu_assert!(input[id.x] < 1.0f32); out[id.x] = input[id.x];";
    for switch in [false, true] {
        let _forced = crate::slang::debug::force_switch(switch);
        assert_rendered_code(&expanded_pixel_kernel(body), Code::ShapeExcluded);
    }
}

#[test]
fn a_gpu_assert_condition_cannot_hold_a_barrier_or_a_subgroup_call() {
    // The barrier and uniformity rules read the syntax tree, not a macro's tokens, so the condition is refused.
    for switch in [false, true] {
        let _forced = crate::slang::debug::force_switch(switch);
        for condition in [
            "subgroup_all(id.x < 4u32)",
            "{ workgroup_barrier(); true }",
            "id.x < 2u32 && subgroup_any(id.x < 1u32)",
        ] {
            let source = format!(
                "mod m {{ #[kernel(requires(subgroups))] pub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<uint>) {{ if id.x < 8u32 {{ gpu_assert!({condition}); }} out[id.x] = 1u32; }} }}"
            );
            assert_rejected(&source, Code::GpuAssertForm);
        }
    }
}
