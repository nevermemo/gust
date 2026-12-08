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
    // The sites are numbered in the order the emitter meets them: the assert's own read of `values`, the assert, then
    // the store to `out` and the read of `values`.
    assert!(text.contains("__gust_debug_fault(1u, id);"), "{text}");
    assert_eq!(emitted.sites.len(), 4);
    let asserts: Vec<_> = emitted
        .sites
        .iter()
        .filter(|site| site.kind == crate::slang::debug::SiteKind::Assert)
        .collect();
    assert_eq!(asserts.len(), 1);
    let site = asserts[0];
    assert_eq!((site.line, site.column), (5, 5));
    assert_eq!(site.text.replace(' ', ""), "values[i]<10u32");
    // The statement after the assert is still emitted: record, then run unchanged.
    assert!(
        text.contains("out[__gust_chk(i, __gpu_len_out, 2u, id)] = values[__gust_chk(i, __gpu_len_values, 3u, id)];"),
        "{text}"
    );
    // The line table still maps every statement.
    assert!(!emitted.lines.is_empty());
}

#[test]
fn a_kernel_with_nothing_to_check_is_the_same_with_the_switch_on() {
    // No asserts and no indexed access or division: nothing for the switch to add (m14.g3fault).
    let plain = "mod m {\n#[kernel]\npub fn run(id: SV_DispatchThreadID) {\n    let i = id.x;\n    let j = i + 1u32;\n}\n}";
    let off = {
        let _off = crate::slang::debug::force_switch(false);
        translate_with_lines(plain).unwrap()
    };
    let _on = crate::slang::debug::force_switch(true);
    let on = translate_with_lines(plain).unwrap();
    assert_eq!(off.source, on.source);
    assert!(on.sites.is_empty());
}

#[test]
fn a_kernel_with_debug_off_is_the_same_with_the_switch_on() {
    let off_kernel = NO_ASSERT_KERNEL.replace("#[kernel]", "#[kernel(debug = \"off\")]");
    let off = {
        let _off = crate::slang::debug::force_switch(false);
        translate_with_lines(&off_kernel).unwrap()
    };
    let plain = {
        let _off = crate::slang::debug::force_switch(false);
        translate_with_lines(NO_ASSERT_KERNEL).unwrap()
    };
    let _on = crate::slang::debug::force_switch(true);
    let on = translate_with_lines(&off_kernel).unwrap();
    assert_eq!(off.source, on.source);
    assert_eq!(off.source, plain.source, "the attribute changes no Slang");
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
fn the_export_mode_text_of_a_written_kernel_offers_removing_an_assert_and_keeps_its_old_opt_out_text()
 {
    // m15.dbg1d, ruling Q3.6: the E0763 text of a written kernel with an assert or a log says to remove it (the opt-out
    // is no way out for it); the text of a written kernel with automatic sites only is as it was, byte for byte.
    use crate::expand::{Environment, Profile, expand_in};
    let environment = Environment {
        manifest_dir: None,
        export_dir: Some(std::path::PathBuf::from("records")),
        package: Some("demo".to_owned()),
        reported_file: None,
    };
    let _on = crate::slang::debug::force_switch(true);
    let text_of = |source: &str| {
        let module: syn::ItemMod = crate::diagnostics::testing::parse_str(source).unwrap();
        let error = expand_in(module, &environment, Profile::Other).expect_err(source);
        assert_code(&error, Code::DebugWithExport);
        error.to_string()
    };
    let with_assert = text_of(ASSERT_KERNEL);
    assert!(
        with_assert.contains(
            "build without `GUST_DEBUG` to export (or remove the `gpu_assert!` or `gpu_log!`)"
        ),
        "{with_assert}"
    );
    assert!(
        !with_assert.contains("add `debug = \"off\"`"),
        "{with_assert}"
    );
    let automatic_only = text_of(NO_ASSERT_KERNEL);
    assert!(
        automatic_only.contains(
            "build without `GUST_DEBUG` to export (or add `debug = \"off\"` to a kernel that has no `gpu_assert!` or `gpu_log!`)"
        ),
        "{automatic_only}"
    );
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
fn a_store_inside_an_assert_condition_is_refused_with_the_switch_on_or_off() {
    // m15.dbg1d, Q4 item 2: the written kernel's answer, which the stages of `par_for!`, `gpu_task!` and `gpu_batch!`
    // share (a block with a store has no lowering in a condition). A store in an assert is never invisible.
    for switch in [false, true] {
        let _forced = crate::slang::debug::force_switch(switch);
        let source = with_kernel("", "gpu_assert!({ out[id.x] = 1u32; true });");
        assert_rejected(&source, Code::UnsupportedExpression);
    }
}

#[test]
fn an_atomic_call_inside_an_assert_or_a_log_is_refused_with_the_switch_on_or_off() {
    // m15.dbg1d fix round 1 (S2, ruling Q4 item 2): the written kernel's answers, which a `par_for!` body shares (see
    // `tests/par_for.rs`). An atomic call has no value in an expression position (GUST-E0606), and a block that holds
    // the call has no lowering in a condition or an argument (GUST-E0811). As a plain statement the call is accepted.
    let kernel = |body: &str| {
        format!(
            "mod m {{ #[kernel] pub fn run(id: SV_DispatchThreadID, mut counter: RWStructuredBuffer<uint>, mut out: RWStructuredBuffer<uint>) {{ {body} out[id.x] = id.x; }} }}"
        )
    };
    for switch in [false, true] {
        let _forced = crate::slang::debug::force_switch(switch);
        translate(&kernel("atomic_add(&mut counter[0u32], 1u32);"))
            .unwrap_or_else(|error| panic!("a plain atomic statement is accepted: {error}"));
        for (body, code) in [
            (
                "gpu_assert!(atomic_add(&mut counter[0u32], 1u32) < 100u32);",
                Code::AtomicAsValue,
            ),
            (
                "gpu_assert!(atomic_min(&mut counter[0u32], 1u32) < 100u32);",
                Code::AtomicAsValue,
            ),
            (
                "gpu_assert!(atomic_max(&mut counter[0u32], 1u32) < 100u32);",
                Code::AtomicAsValue,
            ),
            (
                "gpu_assert!(atomic_exchange(&mut counter[0u32], 1u32) < 100u32);",
                Code::AtomicAsValue,
            ),
            (
                "gpu_assert!(atomic_compare_exchange(&mut counter[0u32], 0u32, 1u32) < 100u32);",
                Code::AtomicAsValue,
            ),
            (
                "gpu_assert!({ atomic_add(&mut counter[0u32], 1u32); true });",
                Code::UnsupportedExpression,
            ),
            (
                "gpu_log!(\"{u}\", atomic_add(&mut counter[0u32], 1u32));",
                Code::AtomicAsValue,
            ),
            (
                "gpu_log!(\"{u}\", atomic_exchange(&mut counter[0u32], 1u32));",
                Code::AtomicAsValue,
            ),
            (
                "gpu_log!(\"{u}\", { atomic_add(&mut counter[0u32], 1u32); 3u32 });",
                Code::UnsupportedExpression,
            ),
        ] {
            assert_rejected(&kernel(body), code);
        }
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

// --- The automatic index and zero-divisor checks (m14.g3fault, D240; provisional, D344) ---

/// The sites of `source` with the switch on, as (kind, line, column, text without spaces).
fn automatic_sites(source: &str) -> Vec<(crate::slang::debug::SiteKind, u32, u32, String)> {
    let _on = crate::slang::debug::force_switch(true);
    translate_with_lines(source)
        .unwrap_or_else(|error| panic!("{error}"))
        .sites
        .into_iter()
        .map(|site| {
            (
                site.kind,
                site.line,
                site.column,
                site.text.replace(' ', ""),
            )
        })
        .collect()
}

const DIVIDE_KERNEL: &str = "mod m {\n#[kernel]\npub fn run(id: SV_DispatchThreadID, num: StructuredBuffer<u32>, den: StructuredBuffer<u32>, mut out: RWStructuredBuffer<u32>) {\n    let i = id.x;\n    out[i] = num[i] / den[i];\n}\n}";

#[test]
fn an_index_and_a_division_are_sites_with_their_own_text_line_and_kind() {
    use crate::slang::debug::SiteKind::{Divisor, Index};
    let sites = automatic_sites(DIVIDE_KERNEL);
    let of = |kind| sites.iter().filter(|site| site.0 == kind).count();
    assert_eq!((of(Index), of(Divisor)), (3, 1), "{sites:?}");
    let division = sites.iter().find(|site| site.0 == Divisor).unwrap();
    assert_eq!(
        (division.1, division.2, division.3.as_str()),
        (5, 14, "num[i]/den[i]")
    );
    let texts: Vec<&str> = sites
        .iter()
        .filter(|site| site.0 == Index)
        .map(|site| site.3.as_str())
        .collect();
    for wanted in ["out[i]", "num[i]", "den[i]"] {
        assert!(texts.contains(&wanted), "{wanted} not in {texts:?}");
    }
    // The switch off: the same kernel, and no site.
    let _off = crate::slang::debug::force_switch(false);
    let plain = translate_with_lines(DIVIDE_KERNEL).unwrap();
    assert!(plain.sites.is_empty());
    for helper in ["__gust_debug", "__gust_chk", "__gust_zchk"] {
        assert!(!plain.source.contains(helper), "{}", plain.source);
    }
}

#[test]
fn a_literal_divisor_needs_no_site_and_a_float_division_has_one_that_records_nothing() {
    use crate::slang::debug::SiteKind::Divisor;
    let literal = DIVIDE_KERNEL.replace("num[i] / den[i]", "num[i] / 4u32");
    assert!(
        automatic_sites(&literal)
            .iter()
            .all(|site| site.0 != Divisor)
    );
    // The macro sees no types, so a float division is wrapped like an integer one and has its site (SEMANTICS section
    // 20); the float overload of the check records nothing at run time.
    let float = DIVIDE_KERNEL.replace("u32>", "f32>");
    let sites = automatic_sites(&float);
    assert_eq!(
        sites.iter().filter(|site| site.0 == Divisor).count(),
        1,
        "{sites:?}"
    );
}

#[test]
fn a_compound_division_and_a_rem_euclid_are_one_site_each() {
    use crate::slang::debug::SiteKind::Divisor;
    let compound = "mod m {\n#[kernel]\npub fn run(id: SV_DispatchThreadID, den: StructuredBuffer<u32>, mut data: RWStructuredBuffer<u32>) {\n    data[id.x] /= den[id.x];\n}\n}";
    let sites = automatic_sites(compound);
    assert_eq!(
        sites.iter().filter(|site| site.0 == Divisor).count(),
        1,
        "the place of a compound division is `inout`, emitted once, and its divisor is checked once: {sites:?}"
    );
    let euclid = "mod m {\n#[kernel]\npub fn run(id: SV_DispatchThreadID, den: StructuredBuffer<u32>, mut data: RWStructuredBuffer<u32>) {\n    data[id.x] = id.x.rem_euclid(den[id.x]);\n}\n}";
    let sites = automatic_sites(euclid);
    assert_eq!(sites.iter().filter(|site| site.0 == Divisor).count(), 1);
    let _on = crate::slang::debug::force_switch(true);
    let text = translate_with_lines(euclid).unwrap().source;
    assert!(text.contains("__gust_zchk("), "{text}");
}

#[test]
fn a_helper_is_instrumented_and_its_sites_come_first() {
    use crate::slang::debug::SiteKind::{Divisor, Index};
    // m14.helpers1: a helper's divisor is a site, checked against the private global that holds the element. The helper's
    // site is numbered first (helper mode opens before the first method), the two indexed accesses of the body follow.
    let source = "mod m {\nfn share(a: u32, b: u32) -> u32 {\n    a / b\n}\n#[kernel]\npub fn run(id: SV_DispatchThreadID, den: StructuredBuffer<u32>, mut out: RWStructuredBuffer<u32>) {\n    out[id.x] = share(id.x, den[id.x]);\n}\n}";
    let sites = automatic_sites(source);
    assert_eq!(sites.len(), 3, "{sites:?}");
    assert_eq!((sites[0].0, sites[0].1), (Divisor, 3), "{sites:?}");
    assert!(sites[1..].iter().all(|site| site.0 == Index), "{sites:?}");
    let _on = crate::slang::debug::force_switch(true);
    let text = translate_with_lines(source).unwrap().source;
    assert!(text.contains("static uint3 __gust_element;"), "{text}");
    assert!(
        text.contains("__gust_div(a, __gust_zchk(b, 0u, __gust_element))"),
        "{text}"
    );
    assert!(text.contains("    __gust_element = id;\n"), "{text}");
    assert!(text.contains("__gust_chk("), "{text}");
}

#[test]
fn a_helper_alone_makes_the_kernel_a_debug_kernel() {
    use crate::slang::debug::SiteKind::Divisor;
    // No index into a buffer, no assert: the only site is the helper's.
    let source = "mod m {\nfn share(a: u32, b: u32) -> u32 {\n    a / b\n}\n#[kernel]\npub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {\n    let v = share(id.x, id.y + 1u32);\n    let w = v + 1u32;\n}\n}";
    let sites = automatic_sites(source);
    assert_eq!(sites.len(), 1, "{sites:?}");
    assert_eq!(sites[0].0, Divisor);
    let _on = crate::slang::debug::force_switch(true);
    let text = translate_with_lines(source).unwrap().source;
    assert!(text.contains("__gust_debug;"), "{text}");
}

#[test]
fn a_helper_called_by_a_helper_is_instrumented() {
    use crate::slang::debug::SiteKind::Divisor;
    let source = "mod m {\nfn inner(a: u32, b: u32) -> u32 {\n    a / b\n}\nfn outer(a: u32, b: u32) -> u32 {\n    inner(a, b) % (b + 1u32)\n}\n#[kernel]\npub fn run(id: SV_DispatchThreadID, den: StructuredBuffer<u32>, mut out: RWStructuredBuffer<u32>) {\n    out[id.x] = outer(id.x, den[id.x]);\n}\n}";
    let sites = automatic_sites(source);
    assert_eq!(
        sites.iter().filter(|site| site.0 == Divisor).count(),
        2,
        "{sites:?}"
    );
}

#[test]
fn a_helper_reached_only_from_an_assert_condition_or_a_log_argument_is_instrumented() {
    use crate::slang::debug::SiteKind::Divisor;
    // The call graph has no edge from a macro's tokens; the reachable set reads them (a superset, on purpose).
    let in_assert = "mod m {\nfn share(a: u32, b: u32) -> u32 {\n    a / b\n}\n#[kernel]\npub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {\n    gpu_assert!(share(id.x, id.y + 1u32) < 100u32);\n}\n}";
    let sites = automatic_sites(in_assert);
    assert_eq!(
        sites.iter().filter(|site| site.0 == Divisor).count(),
        1,
        "{sites:?}"
    );
    let in_log = "mod m {\nfn share(a: u32, b: u32) -> u32 {\n    a / b\n}\n#[kernel]\npub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {\n    gpu_log!(\"{u}\", share(id.x, id.y + 1u32));\n}\n}";
    let sites = automatic_sites(in_log);
    assert_eq!(
        sites.iter().filter(|site| site.0 == Divisor).count(),
        1,
        "{sites:?}"
    );
    let _on = crate::slang::debug::force_switch(true);
    let text = translate_with_lines(in_log).unwrap().source;
    assert!(text.contains("static uint3 __gust_element;"), "{text}");
}

#[test]
fn a_helper_parameter_named_like_a_kernel_buffer_gets_no_index_check() {
    // Helper mode has an empty resource list: the index check keys on the name alone, so without it the array parameter
    // `values` of the helper would be checked against the length of the kernel's buffer `values`.
    let source = "mod m {\nfn pick(values: [u32; 4], i: u32, d: u32) -> u32 {\n    values[i] / d\n}\n#[kernel]\npub fn run(id: SV_DispatchThreadID, values: StructuredBuffer<u32>, mut out: RWStructuredBuffer<u32>) {\n    let arr: [u32; 4] = [1u32, 2u32, 3u32, 4u32];\n    out[id.x] = pick(arr, id.x, values[id.x]);\n}\n}";
    let _on = crate::slang::debug::force_switch(true);
    let text = translate_with_lines(source).unwrap().source;
    let start = text.find("uint pick(").expect("the helper is emitted");
    let end = start + text[start..].find("\n}\n").expect("the helper ends");
    let helper = &text[start..end];
    assert!(!helper.contains("__gust_chk"), "{helper}");
    assert!(helper.contains("__gust_zchk("), "{helper}");
    // The kernel's own indexed access of `values` is still checked.
    assert!(text.contains("__gpu_len_values"), "{text}");
}

#[test]
fn the_declarations_without_helper_mode_are_the_bytes_of_d365() {
    // The text of `declarations(7, with_logs)` on main before m14.helpers1 (commit e9e55733), pinned by length and FNV-1a:
    // 2326 bytes without the log helper and 2989 with it. Helper mode adds to the text only when asked for.
    fn fnv(text: &str) -> u64 {
        text.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        })
    }
    let plain = crate::slang::debug::declarations_for(7, false, false, false);
    assert_eq!((plain.len(), fnv(&plain)), (2326, 0x6674_e22a_e067_a43c));
    let logs = crate::slang::debug::declarations_for(7, true, false, false);
    assert_eq!((logs.len(), fnv(&logs)), (2989, 0x48be_cfec_0648_fc04));
}

#[test]
fn a_kernel_with_no_reachable_helper_site_has_no_element_global() {
    let _on = crate::slang::debug::force_switch(true);
    // A helper with a literal divisor, one that nothing calls, and a plain kernel: no helper mode in any of them.
    let literal = "mod m {\nfn half(a: u32) -> u32 {\n    a / 2u32\n}\n#[kernel]\npub fn run(id: SV_DispatchThreadID, den: StructuredBuffer<u32>, mut out: RWStructuredBuffer<u32>) {\n    out[id.x] = half(den[id.x]);\n}\n}";
    let uncalled = "mod m {\nfn share(a: u32, b: u32) -> u32 {\n    a / b\n}\n#[kernel]\npub fn run(id: SV_DispatchThreadID, den: StructuredBuffer<u32>, mut out: RWStructuredBuffer<u32>) {\n    out[id.x] = den[id.x];\n}\n}";
    for source in [literal, uncalled, DIVIDE_KERNEL] {
        let text = translate_with_lines(source).unwrap().source;
        assert!(!text.contains("__gust_element"), "{text}");
    }
    // The uncalled helper stays plain: its site is not one.
    let sites = automatic_sites(uncalled);
    assert!(
        sites
            .iter()
            .all(|site| site.0 == crate::slang::debug::SiteKind::Index),
        "{sites:?}"
    );
}

#[test]
fn debug_off_leaves_the_helpers_plain() {
    let _on = crate::slang::debug::force_switch(true);
    let source = "mod m {\nfn share(a: u32, b: u32) -> u32 {\n    a / b\n}\n#[kernel(debug = \"off\")]\npub fn run(id: SV_DispatchThreadID, den: StructuredBuffer<u32>, mut out: RWStructuredBuffer<u32>) {\n    out[id.x] = share(id.x, den[id.x]);\n}\n}";
    let emitted = translate_with_lines(source).unwrap();
    assert!(emitted.sites.is_empty());
    for helper in ["__gust_debug", "__gust_zchk", "__gust_element"] {
        assert!(!emitted.source.contains(helper), "{}", emitted.source);
    }
}

#[test]
fn a_pixel_kernel_that_reaches_a_helper_site_is_refused_naming_the_helper() {
    let _on = crate::slang::debug::force_switch(true);
    let source = "mod m {\nfn share(a: f32, b: f32) -> f32 {\n    a / b\n}\n#[kernel(shape = pixel)]\npub fn paint(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<f32>) {\n    out[id.x] = share(1.0f32, 3.0f32);\n}\n}";
    let Err(error) = emit_pixel_module(source, "paint") else {
        panic!("a pixel kernel has no debug buffer");
    };
    assert_code(&error, Code::DebugPixelChecks);
    let text = error.to_string();
    assert!(text.contains("`share`"), "{text}");
    // The false-hit hint of E0762: the reader counts by name.
    assert!(
        text.contains("a local variable named like a helper can cause this"),
        "{text}"
    );
    assert!(
        text.contains("debug = \\\"off\\\"") || text.contains("debug = \"off\""),
        "{text}"
    );
    // With the option it builds as a plain kernel.
    let plain = emit_pixel_module(
        &source.replace("shape = pixel", "shape = pixel, debug = \"off\""),
        "paint",
    )
    .unwrap_or_else(|error| panic!("{error}"));
    assert!(plain.sites.is_empty());
}

#[test]
fn debug_off_removes_the_automatic_checks_and_keeps_the_asserts() {
    let _on = crate::slang::debug::force_switch(true);
    let off = DIVIDE_KERNEL.replace("#[kernel]", "#[kernel(debug = \"off\")]");
    let emitted = translate_with_lines(&off).unwrap();
    assert!(emitted.sites.is_empty());
    for helper in ["__gust_debug", "__gust_chk", "__gust_zchk"] {
        assert!(!emitted.source.contains(helper), "{}", emitted.source);
    }
    // With an assert the kernel is still a debug kernel, and only the assert is a site.
    let asserting = ASSERT_KERNEL.replace("#[kernel]", "#[kernel(debug = \"off\")]");
    let emitted = translate_with_lines(&asserting).unwrap();
    assert_eq!(emitted.sites.len(), 1);
    assert_eq!(emitted.sites[0].kind, crate::slang::debug::SiteKind::Assert);
    assert!(emitted.source.contains("__gust_debug_fault(0u, id);"));
    assert!(
        !emitted.source.contains("__gust_chk(i, "),
        "{}",
        emitted.source
    );
}

#[test]
fn the_budget_error_of_an_automatic_only_kernel_names_the_debug_option() {
    let params = (0..8)
        .map(|n| format!("b{n}: StructuredBuffer<u32>"))
        .collect::<Vec<_>>()
        .join(", ");
    let source = format!(
        "mod m {{\n#[kernel]\npub fn run(id: SV_DispatchThreadID, {params}) {{\n    let x = b0[id.x];\n}}\n}}"
    );
    let _on = crate::slang::debug::force_switch(true);
    let error = translate(&source).expect_err("no binding left");
    assert_code(&error, Code::DebugBindingBudget);
    assert!(error.to_string().contains("debug = \"off\""), "{error}");
    // With the option the kernel builds.
    let off = source.replace("#[kernel]", "#[kernel(debug = \"off\")]");
    translate(&off).unwrap_or_else(|error| panic!("{error}"));
}

#[test]
fn a_malformed_debug_option_is_refused_with_the_switch_on_and_off() {
    for switch in [false, true] {
        let _forced = crate::slang::debug::force_switch(switch);
        for option in [
            "debug",
            "debug = \"on\"",
            "debug = true",
            "debug = \"off\", debug = \"off\"",
        ] {
            let source = NO_ASSERT_KERNEL.replace("#[kernel]", &format!("#[kernel({option})]"));
            let module: syn::ItemMod = crate::diagnostics::testing::parse_str(&source).unwrap();
            let function = module
                .content
                .as_ref()
                .unwrap()
                .1
                .iter()
                .find_map(|item| match item {
                    syn::Item::Fn(function) => Some(function),
                    _ => None,
                })
                .unwrap();
            let error = kernel_options(function).expect_err(option);
            assert_code(&error, Code::DebugOffForm);
        }
    }
}

/// The full text of GUST-E0765 (without its code): pinned, because it is what tells a user the way out.
const E0765_TEXT: &str = "`GUST_DEBUG=1` cannot instrument a pixel kernel (it has no debug buffer), and this kernel has an index into a storage buffer (other than the write of its output at its own index) or a division by a value that is not a literal (a float division included) to check: add `debug = \"off\"` to this kernel's `#[kernel(..)]` (it then builds as a plain kernel without automatic checks) or build without `GUST_DEBUG`";

/// Asserts that `error` is GUST-E0765 with its full text.
fn assert_pixel_checks_error(error: &syn::Error, what: &str) {
    assert_code(error, Code::DebugPixelChecks);
    assert!(error.to_string().contains(E0765_TEXT), "{what}: {error}");
}

/// The parameters of the pixel kernels of the tests below: one input and one output.
const PIXEL_PARAMS: &str =
    "id: SV_DispatchThreadID, input: StructuredBuffer<f32>, mut out: RWStructuredBuffer<f32>";
/// Two outputs and no input.
const TWO_OUTPUTS: &str = "id: SV_DispatchThreadID, mut out: RWStructuredBuffer<f32>, mut second: RWStructuredBuffer<f32>";
/// A vector output.
const VECTOR_OUTPUT: &str = "id: SV_DispatchThreadID, mut tint: RWStructuredBuffer<Vec2>";

/// Pixel kernels (parameters, body) that have no check site under the switch: the write of every output at the own
/// index in each spelling the classifier accepts, and literal divisors only.
const PIXEL_PLAIN: [(&str, &str); 10] = [
    (PIXEL_PARAMS, "out[id.x] = 1.0f32;"),
    (PIXEL_PARAMS, "out[id.global_id().x] = 1.0f32;"),
    (PIXEL_PARAMS, "out[(id.x)] = 1.0f32;"),
    (PIXEL_PARAMS, "let i = id.x; out[i] = 1.0f32;"),
    (PIXEL_PARAMS, "let i: u32 = id.x; out[i] = 1.0f32;"),
    (
        PIXEL_PARAMS,
        "let i = id.x; out[i] = 4.0f32 / 2.0f32; let k = i / 8u32; let m = i % 4u32;",
    ),
    (PIXEL_PARAMS, "if id.x < out.len() { out[id.x] = 1.0f32; }"),
    (TWO_OUTPUTS, "out[id.x] = 1.0f32; second[id.x] = 2.0f32;"),
    (
        PIXEL_PARAMS,
        "let c = id.x < 4u32; if c { out[id.x] = 1.0f32; } else { out[id.x] = 2.0f32; }",
    ),
    (VECTOR_OUTPUT, "tint[id.x] = Vec2::new(1.0f32, 2.0f32);"),
];

/// Pixel kernels (parameters, body) with an index of a storage buffer that is not the write of an output at the own
/// index: each is GUST-E0765 under the switch. Some are kernels the shape classifier refuses first, so they are driven
/// through the emitter.
const PIXEL_INDEX_SITES: [(&str, &str); 12] = [
    // An input read: any other buffer.
    (PIXEL_PARAMS, "out[id.x] = input[id.x];"),
    // A read of the input at a literal index is still a site.
    (PIXEL_PARAMS, "out[id.x] = 1.0f32; let n = input[0u32];"),
    // A read of the output buffer.
    (PIXEL_PARAMS, "out[id.x] = 1.0f32; let v = out[id.x];"),
    (PIXEL_PARAMS, "out[id.x] = out[id.x] * 2.0f32;"),
    // A compound write and a component write are not the write the shape requires.
    (PIXEL_PARAMS, "out[id.x] += 1.0f32;"),
    (VECTOR_OUTPUT, "tint[id.x].x = 1.0f32;"),
    // An output index that is not the own index.
    (PIXEL_PARAMS, "out[id.x + 1u32] = 1.0f32;"),
    // A `mut` alias is not the own index.
    (PIXEL_PARAMS, "let mut i = id.x; out[i] = 1.0f32;"),
    // An alias whose name is bound again, and a second alias.
    (
        PIXEL_PARAMS,
        "let i = id.x; { let i = 0u32; out[i] = 1.0f32; }",
    ),
    (PIXEL_PARAMS, "let i = id.x; let j = id.x; out[j] = 1.0f32;"),
    // The write of one output is exempt, the read of the other is not.
    (TWO_OUTPUTS, "out[id.x] = 1.0f32; second[id.x] = out[id.x];"),
    // A write to a buffer that is not the kernel's output.
    (PIXEL_PARAMS, "out[id.x] = 1.0f32; let n = input[id.x];"),
];

/// Pixel kernels (parameters, body) with a divisor that is not a literal: each is GUST-E0765 under the switch.
const PIXEL_DIVISOR_SITES: [(&str, &str); 5] = [
    // An integer divisor and a float one: the macro sees no types, so both are sites.
    (
        PIXEL_PARAMS,
        "let w = id.x + 1u32; out[id.x] = 1.0f32; let k = id.x / w;",
    ),
    (
        PIXEL_PARAMS,
        "let w = 2.0f32 * 3.0f32; out[id.x] = 1.0f32 / w;",
    ),
    (
        PIXEL_PARAMS,
        "let w = id.x + 1u32; out[id.x] = 1.0f32; let m = id.x % w;",
    ),
    (
        PIXEL_PARAMS,
        "let w = id.x + 1u32; out[id.x] = 1.0f32; let m = id.x.rem_euclid(w);",
    ),
    (
        PIXEL_PARAMS,
        "let mut c = id.x; let w = id.x + 1u32; c /= w; out[id.x] = 1.0f32;",
    ),
];

#[test]
fn a_plain_pixel_kernel_is_the_same_kernel_under_the_switch() {
    // Owner proxy ruling (m14.e0765): the write of the output at the own index, which D120 requires of a pixel kernel,
    // is not a check site (it is in bounds by construction: the host refuses a pixel output whose length is not exactly
    // the call's element count, D127). A kernel with that write and literal divisors only is the kernel without the
    // switch, byte for byte, in every spelling of the own index the classifier accepts.
    for (params, body) in PIXEL_PLAIN {
        let off = {
            let _off = crate::slang::debug::force_switch(false);
            emit_pixel_with("#[kernel]", params, body)
                .unwrap_or_else(|error| panic!("{body}: {error}"))
        };
        let on = {
            let _on = crate::slang::debug::force_switch(true);
            emit_pixel_with("#[kernel]", params, body)
                .unwrap_or_else(|error| panic!("{body}: {error}"))
        };
        assert_eq!(on.source, off.source, "{body}");
        assert!(on.sites.is_empty(), "{body}: {:?}", on.sites);
        assert!(!on.source.contains("__gust_debug"), "{body}");
        // The whole expansion, the shape classifier included: the pin takes the kernel (the own index the exemption
        // follows is the classifier's own, `classify::own_index`), and nothing of the debug build is in it.
        let _on = crate::slang::debug::force_switch(true);
        let text = expand_pixel_with("shape = pixel", params, body);
        assert!(!text.contains("GUST-E0"), "{body}: {text}");
        assert!(!text.contains("compile_error"), "{body}: {text}");
        assert!(!text.contains("__gust_debug"), "{body}: {text}");
    }
}

#[test]
fn a_pixel_kernel_with_another_storage_index_is_refused_under_the_switch() {
    let _on = crate::slang::debug::force_switch(true);
    for (params, body) in PIXEL_INDEX_SITES {
        let Err(error) = emit_pixel_with("#[kernel]", params, body) else {
            panic!("{body}: a pixel kernel has no debug buffer");
        };
        assert_pixel_checks_error(&error, body);
    }
    // Through the whole expansion the error is the one compile error of the module. The check is loose on purpose: the
    // expansion is a token string, so it pins the code and that the text names the option (its quotes are escaped
    // there); the exact text is pinned through the emitter above.
    let text = expanded_pixel_kernel("out[id.x] = input[id.x];");
    assert_rendered_code(&text, Code::DebugPixelChecks);
    assert!(text.contains("debug = "), "{text}");
}

#[test]
fn a_pixel_kernel_with_a_divisor_that_is_not_a_literal_is_refused_under_the_switch() {
    let _on = crate::slang::debug::force_switch(true);
    for (params, body) in PIXEL_DIVISOR_SITES {
        let Err(error) = emit_pixel_with("#[kernel]", params, body) else {
            panic!("{body}: a pixel kernel has no debug buffer");
        };
        assert_pixel_checks_error(&error, body);
    }
}

#[test]
fn a_pixel_kernel_with_checks_builds_plain_with_debug_off() {
    let _on = crate::slang::debug::force_switch(true);
    for (params, body) in PIXEL_INDEX_SITES.into_iter().chain(PIXEL_DIVISOR_SITES) {
        let off = emit_pixel_with("#[kernel(debug = \"off\")]", params, body)
            .unwrap_or_else(|error| panic!("{body}: {error}"));
        assert!(off.sites.is_empty(), "{body}: {:?}", off.sites);
        for helper in ["__gust_debug", "__gust_chk", "__gust_zchk"] {
            assert!(!off.source.contains(helper), "{body}:\n{}", off.source);
        }
        // It is the kernel of the build without the switch, byte for byte.
        let _unset = crate::slang::debug::force_switch(false);
        let plain = emit_pixel_with("#[kernel(debug = \"off\")]", params, body)
            .unwrap_or_else(|error| panic!("{body}: {error}"));
        assert_eq!(off.source, plain.source, "{body}");
    }
    // The expansion too, the shape pin and the option together.
    let text = expand_pixel(
        "out[id.x] = input[id.x] / input[id.x + 1u32];",
        ", debug = \"off\"",
    );
    assert!(!text.contains("GUST-E0"), "{text}");
    assert!(!text.contains("compile_error"), "{text}");
    assert!(!text.contains("__gust_debug"), "{text}");
}

#[test]
fn the_guide_listing_of_a_pixel_kernel_with_a_divisor_needs_debug_off() {
    // The listing of crates/gust-wgpu/src/guide/04-running-kernels-3.md (a position divided by a width): E0765 without
    // the option, a plain kernel with it. Keep the two in step.
    let body = "let i = id.x; let width = image.width(); out[i] = ((i % width) as f32 + 0.5f32) / (width as f32);";
    let source = |attribute: &str| {
        format!(
            "mod m {{ {attribute} pub fn column(id: SV_DispatchThreadID, image: Texture2D<f32>, mut out: RWStructuredBuffer<f32>) {{ {body} }} }}"
        )
    };
    let _on = crate::slang::debug::force_switch(true);
    let text = crate::gpu_impl_with(
        proc_macro2::TokenStream::new(),
        source("#[kernel(shape = pixel)]").parse().unwrap(),
        crate::expand::Profile::Other,
    )
    .to_string();
    assert_rendered_code(&text, Code::DebugPixelChecks);
    let text = crate::gpu_impl_with(
        proc_macro2::TokenStream::new(),
        source("#[kernel(shape = pixel, debug = \"off\")]")
            .parse()
            .unwrap(),
        crate::expand::Profile::Other,
    )
    .to_string();
    assert!(!text.contains("GUST-E0"), "{text}");
    assert!(!text.contains("compile_error"), "{text}");
}

#[test]
fn a_pixel_kernel_with_the_switch_unset_has_no_error() {
    let _off = crate::slang::debug::force_switch(false);
    for body in [
        "let k = id.x / (id.x + 1u32); out[id.x] = input[k];",
        "out[id.x + 1u32] = 1.0f32 / (input[0u32]);",
    ] {
        // The second body is a kernel the shape classifier refuses (a write at another index), so only the emitter
        // takes it; the first goes through the whole expansion too.
        if body.starts_with("let k") {
            let text = expanded_pixel_kernel(body);
            assert!(!text.contains("GUST-E07"), "{text}");
            assert!(!text.contains("compile_error"), "{text}");
            assert!(!text.contains("__gust_debug"), "{text}");
        }
        let emitted = emit_pixel("#[kernel]", body).unwrap_or_else(|error| panic!("{error}"));
        assert!(emitted.sites.is_empty(), "{:?}", emitted.sites);
    }
}

#[test]
fn a_pixel_kernel_is_judged_the_same_on_every_route_and_every_pass_of_the_emitter() {
    // The SPIR-V route's guards change the text of a division and an index, not the decision; the emitter's second pass
    // (`automatic_allowed = false`, used for a compute kernel whose first pass found no site) never runs for a pixel
    // kernel, so the error comes from the first pass either way. The decision is the macro's, so a CPU-target build
    // (the same expansion with the CPU profile) gets it too: the switch is a compile-time switch.
    let _on = crate::slang::debug::force_switch(true);
    for route in [false, true] {
        let _route = crate::slang::guards::Forced::new(route);
        let Err(error) = emit_pixel("#[kernel]", "out[id.x] = input[id.x];") else {
            panic!("route {route}: a pixel kernel has no debug buffer");
        };
        assert_pixel_checks_error(&error, &format!("route {route}"));
        let plain = emit_pixel("#[kernel]", "out[id.x] = 1.0f32;")
            .unwrap_or_else(|error| panic!("route {route}: {error}"));
        assert!(plain.sites.is_empty(), "route {route}");
        let off = emit_pixel("#[kernel(debug = \"off\")]", "out[id.x] = input[id.x];")
            .unwrap_or_else(|error| panic!("route {route}: {error}"));
        assert!(off.sites.is_empty(), "route {route}");
    }
    // CPU-target build, through the whole expansion.
    for profile in [crate::expand::Profile::Other, crate::expand::Profile::Cpu] {
        let source = "mod shade { #[kernel(shape = pixel)] pub fn paint(id: SV_DispatchThreadID, input: StructuredBuffer<f32>, mut out: RWStructuredBuffer<f32>) { out[id.x] = input[id.x]; } }";
        let text = crate::gpu_impl_with(
            proc_macro2::TokenStream::new(),
            source.parse().unwrap(),
            profile,
        )
        .to_string();
        assert_rendered_code(&text, Code::DebugPixelChecks);
    }
}

/// The expansion of a pixel kernel `paint` with `body` and `extra` after `shape = pixel` in its attribute.
fn expand_pixel(body: &str, extra: &str) -> String {
    expand_pixel_with(&format!("shape = pixel{extra}"), PIXEL_PARAMS, body)
}

/// The expansion of a kernel `paint` with the options `options` of its `#[kernel(..)]`, `params` and `body`.
fn expand_pixel_with(options: &str, params: &str, body: &str) -> String {
    let source =
        format!("mod shade {{ #[kernel({options})] pub fn paint({params}) {{ {body} }} }}");
    let item: proc_macro2::TokenStream = source.parse().unwrap();
    crate::gpu_impl_with(
        proc_macro2::TokenStream::new(),
        item,
        crate::expand::Profile::Other,
    )
    .to_string()
}

/// A pixel kernel `paint` with `attribute` and `body`, emitted with the pixel profile handed to the emitter directly
/// (the way the pixel tests of `profile.rs` drive the stage).
fn emit_pixel(attribute: &str, body: &str) -> syn::Result<crate::slang::EmittedKernel> {
    emit_pixel_with(attribute, PIXEL_PARAMS, body)
}

/// [`emit_pixel`] with the parameters `params`.
fn emit_pixel_with(
    attribute: &str,
    params: &str,
    body: &str,
) -> syn::Result<crate::slang::EmittedKernel> {
    let source = format!("mod m {{ {attribute} pub fn paint({params}) {{ {body} }} }}");
    emit_pixel_module(&source, "paint")
}

/// The kernel `name` of the module `source`, emitted with the pixel profile.
fn emit_pixel_module(source: &str, name: &str) -> syn::Result<crate::slang::EmittedKernel> {
    let module: syn::ItemMod = crate::diagnostics::testing::parse_str(source)?;
    emit_pixel_lowered(&module, name)
}

#[test]
fn every_variant_of_a_pixel_kernel_is_judged_like_the_kernel() {
    // The variants of a kernel share its `shape` and its `debug = "off"` (`variant::lowered_attribute`), so a pixel
    // kernel and each of its bodies are refused under the switch for the same reason, and a `debug = "off"` on the
    // kernel makes every body a plain kernel.
    let module = |attribute: &str| {
        format!(
            "mod shade {{
    {attribute}
    pub fn paint({PIXEL_PARAMS}) {{ out[id.x] = input[id.x]; }}
    #[variant(of = paint, requires(subgroups))]
    pub fn paint_subgroups({PIXEL_PARAMS}) {{ out[id.x] = input[id.x]; }}
}}"
        )
    };
    let _on = crate::slang::debug::force_switch(true);
    let emit_each = |source: &str| -> Vec<(String, syn::Result<crate::slang::EmittedKernel>)> {
        let parsed: syn::ItemMod = crate::diagnostics::testing::parse_str(source).unwrap();
        let (lowered, _plan) = crate::expand::variant::lower(parsed).unwrap();
        let names: Vec<String> = lowered
            .content
            .as_ref()
            .unwrap()
            .1
            .iter()
            .filter_map(|item| match item {
                syn::Item::Fn(function) if kernel_options(function).ok().flatten().is_some() => {
                    Some(function.sig.ident.to_string())
                }
                _ => None,
            })
            .collect();
        assert_eq!(names.len(), 2, "{names:?}");
        names
            .into_iter()
            .map(|name| {
                let emitted = emit_pixel_lowered(&lowered, &name);
                (name, emitted)
            })
            .collect()
    };
    for (name, emitted) in emit_each(&module("#[kernel(shape = pixel)]")) {
        let Err(error) = emitted else {
            panic!("{name}: a pixel body has no debug buffer");
        };
        assert_pixel_checks_error(&error, &name);
    }
    for (name, emitted) in emit_each(&module("#[kernel(shape = pixel, debug = \"off\")]")) {
        let emitted = emitted.unwrap_or_else(|error| panic!("{name}: {error}"));
        assert!(emitted.sites.is_empty(), "{name}");
        assert!(!emitted.source.contains("__gust_debug"), "{name}");
    }
}

/// The kernel `name` of an already lowered module, emitted with the pixel profile.
fn emit_pixel_lowered(
    module: &syn::ItemMod,
    name: &str,
) -> syn::Result<crate::slang::EmittedKernel> {
    use crate::{
        expand::KernelOptions,
        profile::{PIXEL, StageProfile},
        slang::emit_kernel_in,
    };
    crate::validate::validate_module(module)?;
    let function = module
        .content
        .as_ref()
        .unwrap()
        .1
        .iter()
        .find_map(|item| match item {
            syn::Item::Fn(function) if function.sig.ident == name => Some(function),
            _ => None,
        })
        .unwrap();
    let options = KernelOptions {
        workgroup_size: PIXEL.options().default_workgroup,
    };
    emit_kernel_in(&PIXEL, module, function, options)
}

#[test]
fn a_kernel_whose_only_candidates_are_literals_is_a_plain_kernel() {
    // M1 of the fix round: the macro counts a check only for a divisor or a `rem_euclid` argument that is not a literal,
    // and a kernel whose emission found no site declares no debug buffer, so a literal-only kernel is the kernel
    // without the switch.
    let _on = crate::slang::debug::force_switch(true);
    // Both texts of a literal `%` and `rem_euclid`: the default route and the SPIR-V route's guards.
    for route in [false, true] {
        let _route = crate::slang::guards::Forced::new(route);
        for body in [
            "let a = id.x.rem_euclid(2u32); let b = id.x % 4u32; let c = id.x / 8u32;",
            "let c = (id.x / 8u32).rem_euclid(2u32);",
            "let mut c = id.x; c /= 2u32; c %= 3u32;",
        ] {
            let source = with_kernel("", body);
            let emitted = translate_with_lines(&source).unwrap_or_else(|error| panic!("{error}"));
            assert!(
                emitted.sites.is_empty(),
                "route {route}, {body}: {:?}",
                emitted.sites
            );
            for helper in ["__gust_debug", "__gust_chk", "__gust_zchk"] {
                assert!(
                    !emitted.source.contains(helper),
                    "route {route}, {body}:\n{}",
                    emitted.source
                );
            }
        }
    }
    // Through the whole expansion: no hidden parameter either.
    use crate::expand::{Environment, Profile, expand_in};
    let source = with_kernel("", "let c = (id.x / 8u32).rem_euclid(2u32);");
    let module: syn::ItemMod = crate::diagnostics::testing::parse_str(&source).unwrap();
    let expanded = expand_in(
        module,
        &Environment {
            manifest_dir: None,
            export_dir: None,
            package: Some("demo".to_owned()),
            reported_file: None,
        },
        Profile::Other,
    )
    .unwrap()
    .to_string();
    assert!(!expanded.contains("__gust_debug"), "{expanded}");
}

#[test]
fn a_closure_and_a_method_are_instrumented_too() {
    use crate::slang::debug::SiteKind::Divisor;
    let closure = "mod m {\n#[kernel]\npub fn run(id: SV_DispatchThreadID, den: StructuredBuffer<u32>, mut out: RWStructuredBuffer<u32>) {\n    let f = |a: u32, b: u32| -> u32 { a / b };\n    out[id.x] = f(id.x, den[id.x]);\n}\n}";
    let sites = automatic_sites(closure);
    assert_eq!(
        sites.iter().filter(|site| site.0 == Divisor).count(),
        1,
        "{sites:?}"
    );
    assert_eq!(sites.len(), 3, "{sites:?}");
    let method = "mod m {\npub struct S { pub n: u32 }\nimpl S { fn share(&self, b: u32) -> u32 { self.n / b } }\n#[kernel]\npub fn run(id: SV_DispatchThreadID, den: StructuredBuffer<u32>, mut out: RWStructuredBuffer<u32>) {\n    let s = S { n: id.x };\n    out[id.x] = s.share(den[id.x]);\n}\n}";
    let sites = automatic_sites(method);
    assert_eq!(
        sites.iter().filter(|site| site.0 == Divisor).count(),
        1,
        "{sites:?}"
    );
    assert_eq!(sites.len(), 3, "{sites:?}");
    let _on = crate::slang::debug::force_switch(true);
    let text = translate_with_lines(method).unwrap().source;
    assert!(
        text.contains("__gust_zchk(b, 0u, __gust_element)"),
        "{text}"
    );
}

// --- Helpers, closures and methods: one test per call form (m14.helpers1, S2) ---

/// The number of divisor sites among `sites`.
fn divisors(sites: &[(crate::slang::debug::SiteKind, u32, u32, String)]) -> usize {
    sites
        .iter()
        .filter(|site| site.0 == crate::slang::debug::SiteKind::Divisor)
        .count()
}

#[test]
fn a_helper_reached_only_from_a_closure_body_is_instrumented() {
    let source = "mod m {\nfn share(a: u32, b: u32) -> u32 {\n    a / b\n}\n#[kernel]\npub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {\n    let f = |a: u32| -> u32 { share(a, a + 1u32) };\n    let v = f(id.x);\n}\n}";
    let sites = automatic_sites(source);
    assert_eq!(divisors(&sites), 1, "{sites:?}");
    assert_eq!(
        sites[0].1, 3,
        "the site is the helper's own line: {sites:?}"
    );
}

#[test]
fn a_helper_reached_only_by_a_method_call_is_instrumented() {
    let source = "mod m {\npub struct S { pub n: u32 }\nimpl S {\n    fn share(&self, b: u32) -> u32 {\n        self.n / b\n    }\n}\n#[kernel]\npub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {\n    let s = S { n: id.x };\n    let v = s.share(id.y + 1u32);\n}\n}";
    let sites = automatic_sites(source);
    assert_eq!((divisors(&sites), sites.len()), (1, 1), "{sites:?}");
    assert_eq!(sites[0].1, 5, "{sites:?}");
}

#[test]
fn a_helper_reached_only_by_a_type_path_call_is_instrumented() {
    let source = "mod m {\npub struct S { pub n: u32 }\nimpl S {\n    fn share(a: u32, b: u32) -> u32 {\n        a / b\n    }\n}\n#[kernel]\npub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {\n    let v = S::share(id.x, id.y + 1u32);\n}\n}";
    let sites = automatic_sites(source);
    assert_eq!((divisors(&sites), sites.len()), (1, 1), "{sites:?}");
    assert_eq!(sites[0].1, 5, "{sites:?}");
}

#[test]
fn a_helper_reached_only_by_a_trait_path_call_is_instrumented() {
    let source = "mod m {\npub trait Shape {\n    fn area(&self) -> u32;\n}\npub struct R { pub w: u32, pub h: u32 }\nimpl Shape for R {\n    fn area(&self) -> u32 {\n        self.w / self.h\n    }\n}\n#[kernel]\npub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {\n    let r = R { w: id.x, h: id.y + 1u32 };\n    let v = Shape::area(&r);\n}\n}";
    let sites = automatic_sites(source);
    assert_eq!((divisors(&sites), sites.len()), (1, 1), "{sites:?}");
    assert_eq!(sites[0].1, 8, "{sites:?}");
}

#[test]
fn a_helper_reached_only_from_a_variant_body_is_judged_like_its_kernel() {
    // The base body calls nothing; the variant's body calls the helper. Each body is its own kernel and is judged on its
    // own: the helper's site belongs to the variant only.
    let source = "mod m {\nfn share(a: u32, b: u32) -> u32 {\n    a / b\n}\n#[kernel]\npub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {\n    let v = id.x + 1u32;\n}\n#[variant(of = run, requires(subgroups))]\npub fn run_sub(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {\n    let v = share(id.x, id.y + 1u32);\n}\n}";
    let _on = crate::slang::debug::force_switch(true);
    let parsed: syn::ItemMod = crate::diagnostics::testing::parse_str(source).unwrap();
    let (lowered, _plan) = crate::expand::variant::lower(parsed).unwrap();
    let mut found = Vec::new();
    for item in &lowered.content.as_ref().unwrap().1 {
        let syn::Item::Fn(function) = item else {
            continue;
        };
        let Some(options) = kernel_options(function).unwrap() else {
            continue;
        };
        let emitted = emit_kernel(&lowered, function, options).unwrap_or_else(|e| panic!("{e}"));
        found.push((function.sig.ident.to_string(), emitted.sites.len()));
    }
    found.sort();
    assert_eq!(found.len(), 2, "{found:?}");
    let base = found.iter().find(|(name, _)| name == "run").unwrap();
    let variant = found.iter().find(|(name, _)| name != "run").unwrap();
    assert_eq!((base.1, variant.1), (0, 1), "{found:?}");
}

#[test]
fn a_helper_of_a_shared_module_names_its_own_file_and_the_kernels_sites_name_the_kernels() {
    // A unit test has no second real file, so the file of each span comes from the seam, keyed by line: the helper on lines
    // 2 to 4 is the shared module's, the kernel after it is the importer's (m14.g1inc).
    let source = "mod m {\nfn share(a: u32, b: u32) -> u32 {\n    a / b\n}\n#[kernel]\npub fn run(id: SV_DispatchThreadID, den: StructuredBuffer<u32>, mut out: RWStructuredBuffer<u32>) {\n    out[id.x] = share(id.x, den[id.x]);\n}\n}";
    let _on = crate::slang::debug::force_switch(true);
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
    let options = kernel_options(function).unwrap().unwrap();
    let emitted = crate::slang::with_span_file(
        |span| {
            if span.start().line <= 4 {
                "src/shared.rs".to_owned()
            } else {
                "src/own.rs".to_owned()
            }
        },
        || crate::slang::emit_kernel_files(&crate::profile::GRID, &module, function, options, true),
    )
    .unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(emitted.sites.len(), 3, "{:?}", emitted.sites);
    assert_eq!(emitted.sites[0].file.as_deref(), Some("src/shared.rs"));
    assert!(
        emitted.sites[1..]
            .iter()
            .all(|site| site.file.as_deref() == Some("src/own.rs")),
        "{:?}",
        emitted.sites
    );
}

#[test]
fn the_real_call_graph_and_the_reader_of_helpers_agree_on_a_module_with_methods_and_trait_impls() {
    // The guard of `helper_sites` compares the real graph's set with the reader's on every emission (an `Err` of GUST-E0777
    // otherwise); this module has a helper chain, a method, a type path call and a trait impl, and its emission under
    // the switch must succeed while the graph's set is the four names.
    let _on = crate::slang::debug::force_switch(true);
    let source = "mod m {\npub trait Shape {\n    fn area(&self) -> u32;\n}\npub struct R { pub w: u32 }\nimpl Shape for R {\n    fn area(&self) -> u32 {\n        self.w\n    }\n}\nimpl R {\n    fn make(a: u32) -> R {\n        let r = R { w: a };\n        r\n    }\n}\nfn inner(a: u32) -> u32 {\n    a\n}\nfn outer(a: u32) -> u32 {\n    inner(a)\n}\nfn alone(a: u32) -> u32 {\n    a\n}\n#[kernel]\npub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {\n    let r = R::make(outer(id.x));\n    let v = r.area();\n}\n}";
    let module: syn::ItemMod = crate::diagnostics::testing::parse_str(source).unwrap();
    let items = &module.content.as_ref().unwrap().1;
    let kernel = items
        .iter()
        .find_map(|item| match item {
            syn::Item::Fn(function) if function.sig.ident == "run" => Some(function),
            _ => None,
        })
        .unwrap();
    let mut names: Vec<String> = crate::validate::callgraph::reached_names(items, kernel)
        .into_iter()
        .collect();
    names.sort();
    assert_eq!(names, ["area", "inner", "make", "outer"]);
    translate_with_lines(source).expect("the reader of helpers reaches every name of the graph");
}

#[test]
fn a_helper_nothing_calls_is_instrumented_in_a_helper_mode_kernel_but_does_not_start_one() {
    let source = "mod m {\nfn share(a: u32, b: u32) -> u32 {\n    a / b\n}\nfn spare(a: u32, b: u32) -> u32 {\n    a % b\n}\n#[kernel]\npub fn run(id: SV_DispatchThreadID, den: StructuredBuffer<u32>, mut out: RWStructuredBuffer<u32>) {\n    out[id.x] = share(id.x, den[id.x]);\n}\n}";
    // `spare` is not reached, but the kernel is in helper mode through `share`, so every helper body is emitted with its checks.
    assert_eq!(divisors(&automatic_sites(source)), 2);
    // With no reachable site there is no helper mode, and the uncalled helper stays plain.
    let only_spare = source.replace("share(id.x, den[id.x])", "den[id.x]");
    assert_eq!(divisors(&automatic_sites(&only_spare)), 0);
}

#[test]
fn a_function_the_graph_reaches_and_the_reader_misses_is_a_coded_error_naming_the_way_out() {
    // The guard cannot fire on real code today (the readers agree), so its error is built from a made-up set.
    let module: syn::ItemMod = crate::diagnostics::testing::parse_str(
        "mod m {\n#[kernel]\npub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {\n    out[id.x] = id.x;\n}\n}",
    )
    .unwrap();
    let kernel = match &module.content.as_ref().unwrap().1[0] {
        syn::Item::Fn(function) => function,
        other => panic!("{other:?}"),
    };
    assert!(crate::slang::debug::reader_gap_for_test(&[], kernel).is_none());
    let error = crate::slang::debug::reader_gap_for_test(&["zeta", "alpha"], kernel).unwrap();
    let text = error.to_string();
    assert_code(&error, Code::DebugReaderGap);
    assert!(text.starts_with("[GUST-E0777]"), "{text}");
    assert!(text.contains("`alpha`, `zeta`"), "{text}");
    assert!(text.contains("debug = \"off\""), "{text}");
}

#[test]
fn the_reader_gap_error_names_the_opt_out_in_the_spelling_of_each_generator() {
    for (marker, wanted) in [
        ("par_for!", "in front of the loop of this `par_for!`"),
        ("gpu_task!", "in front of this `gpu_task!`"),
        ("gpu_batch!", "in front of this stage of the `gpu_batch!`"),
        ("#[gpu_fn]", "to this `#[gpu_fn(..)]`"),
    ] {
        let source = format!(
            "mod m {{\n#[doc = \"__gust_generated:{marker}\"]\n#[kernel]\npub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {{\n    out[id.x] = id.x;\n}}\n}}"
        );
        let module: syn::ItemMod = crate::diagnostics::testing::parse_str(&source).unwrap();
        let kernel = match &module.content.as_ref().unwrap().1[0] {
            syn::Item::Fn(function) => function,
            other => panic!("{other:?}"),
        };
        let error = crate::slang::debug::reader_gap_for_test(&["alpha"], kernel).unwrap();
        let text = error.to_string();
        assert_code(&error, Code::DebugReaderGap);
        assert!(text.contains(wanted), "{marker}: {text}");
        assert!(!text.contains("`#[kernel(..)]`"), "{marker}: {text}");
    }
}

#[test]
fn the_kernel_and_a_helper_count_the_same_divisor_forms() {
    // One predicate for both readers (`is_divisor_binary`, `is_divisor_method`): a form that one counted and the other did
    // not would be a silent skip.
    let forms: [(&str, usize); 9] = [
        ("c = c / b;", 1),
        ("c = c % b;", 1),
        ("c /= b;", 1),
        ("c %= b;", 1),
        ("c = c.rem_euclid(b);", 1),
        ("c = c / 4u32;", 0),
        ("c = c.rem_euclid(4u32);", 0),
        ("c = (c + 1u32) / (b + 1u32);", 1),
        ("c = c / b / b;", 2),
    ];
    for (statement, wanted) in forms {
        let own = format!(
            "mod m {{\n#[kernel]\npub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {{\n    let mut c = id.x;\n    let b = id.y + 1u32;\n    {statement}\n    out[id.x] = c;\n}}\n}}"
        );
        let helper = format!(
            "mod m {{\nfn h(a: u32, b: u32) -> u32 {{\n    let mut c = a;\n    {statement}\n    c\n}}\n#[kernel]\npub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {{\n    out[id.x] = h(id.x, id.y + 1u32);\n}}\n}}"
        );
        assert_eq!(
            divisors(&automatic_sites(&own)),
            wanted,
            "the kernel's own body: {statement}"
        );
        assert_eq!(
            divisors(&automatic_sites(&helper)),
            wanted,
            "a helper: {statement}"
        );
    }
}

#[test]
fn a_local_variable_named_like_a_helper_makes_a_debug_kernel_and_the_budget_error_says_why() {
    // The reader of helpers is a superset on purpose: a function counts when its name appears in the kernel's tokens. A
    // local variable called `share` is a false hit, and the kernel is a debug kernel for it.
    let false_hit = "mod m {\nfn share(a: u32, b: u32) -> u32 {\n    a / b\n}\n#[kernel]\npub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {\n    let share = id.x + 1u32;\n    let v = share;\n}\n}";
    let sites = automatic_sites(false_hit);
    assert_eq!(divisors(&sites), 1, "{sites:?}");
    // With every storage binding taken the error names the helper and its line, and says the kernel is a debug kernel
    // for a name, not for a call.
    let params = (0..8)
        .map(|n| format!("b{n}: StructuredBuffer<u32>"))
        .collect::<Vec<_>>()
        .join(", ");
    let full = format!(
        "mod m {{\nfn share(a: u32, b: u32) -> u32 {{\n    a / b\n}}\n#[kernel]\npub fn run(id: SV_DispatchThreadID, {params}) {{\n    let share = id.x + 1u32;\n}}\n}}"
    );
    let _on = crate::slang::debug::force_switch(true);
    let error = translate(&full).expect_err("no binding left");
    assert_code(&error, Code::DebugBindingBudget);
    let text = error.to_string();
    assert!(text.contains("`share`"), "{text}");
    assert!(text.contains("line 3"), "{text}");
    assert!(
        text.contains("local variable named like a helper"),
        "{text}"
    );
    assert!(text.contains("debug = \"off\""), "{text}");
    // A real call gets the same naming.
    let called = full.replace(
        "let share = id.x + 1u32;",
        "let v = share(id.x, id.y + 1u32);",
    );
    let error = translate(&called).expect_err("no binding left");
    assert_code(&error, Code::DebugBindingBudget);
    assert!(error.to_string().contains("`share`"), "{error}");
}

#[test]
fn a_kernel_with_checks_and_no_assert_is_refused_in_export_mode_with_the_way_out() {
    use crate::expand::{Environment, Profile, expand_in};
    let _on = crate::slang::debug::force_switch(true);
    let module: syn::ItemMod = crate::diagnostics::testing::parse_str(DIVIDE_KERNEL).unwrap();
    let error = expand_in(
        module,
        &Environment {
            manifest_dir: None,
            export_dir: Some(std::path::PathBuf::from("records")),
            package: Some("demo".to_owned()),
            reported_file: None,
        },
        Profile::Other,
    )
    .expect_err("export mode");
    assert_code(&error, Code::DebugWithExport);
    let text = error.to_string();
    assert!(text.contains("an index or a divisor"), "{text}");
    assert!(text.contains("debug = \"off\""), "{text}");
}

#[test]
fn the_const_assert_and_strict_texts_of_an_assert_kernel_leave_the_opt_out_out() {
    // m15.dbg1a: `debug = "off"` leaves a kernel with a `gpu_assert!` a debug kernel, so the two texts that refuse a
    // debug kernel in a release or a strict build must not advise it; a kernel with only automatic checks gets the advice.
    let _on = crate::slang::debug::force_switch(true);
    let expand_module = |source: &str| {
        crate::gpu_impl_with(
            proc_macro2::TokenStream::new(),
            source.parse().unwrap(),
            crate::expand::Profile::Other,
        )
        .to_string()
    };
    let asserting = expand_module(ASSERT_KERNEL);
    assert!(
        asserting.contains("needs debug assertions: build with a profile that has debug-assertions = true, or unset GUST_DEBUG"),
        "{asserting}"
    );
    assert!(
        asserting.contains("cannot build it: build with GUST_PROFILE=dev, or unset GUST_DEBUG"),
        "{asserting}"
    );
    assert!(
        !asserting.contains("then has no automatic checks"),
        "{asserting}"
    );
    let checked = expand_module(DIVIDE_KERNEL);
    assert!(
        checked.contains("debug-assertions = true, add `debug = \\\"off\\\"` to this kernel's `#[kernel(..)]` (it then has no automatic checks), or unset GUST_DEBUG"),
        "{checked}"
    );
    assert!(
        checked.contains("cannot build it: add `debug = \\\"off\\\"` to this kernel's `#[kernel(..)]` (it then has no automatic checks), build with GUST_PROFILE=dev, or unset GUST_DEBUG"),
        "{checked}"
    );
}
