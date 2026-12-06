//! `gpu_log!` in the macro (slice m14.g4log step 2a, D240, D344): the kernel with the switch off and on, the log helper
//! and the site table, the conversions and padding, the form and place rules, the refusals, the expansion tokens and
//! the format grammar golden table that `gust::debug` shares.

use crate::{
    diagnostics::{
        Code,
        testing::{assert_code, assert_rendered_code},
    },
    expand::{Environment, Profile, expand_in},
    regression_tests::{
        assert_rejected, expanded_pixel_kernel, translate, translate_with_lines, with_kernel,
    },
};

/// A kernel with one log, on line 5, column 5.
const LOG_KERNEL: &str = "mod m {\n#[kernel]\npub fn run(id: SV_DispatchThreadID, values: StructuredBuffer<u32>, mut out: RWStructuredBuffer<u32>) {\n    let i = id.x;\n    gpu_log!(\"v {u}\", id.x);\n    out[i] = 1u32;\n}\n}";
/// The same kernel without the log.
const NO_LOG_KERNEL: &str = "mod m {\n#[kernel]\npub fn run(id: SV_DispatchThreadID, values: StructuredBuffer<u32>, mut out: RWStructuredBuffer<u32>) {\n    let i = id.x;\n    out[i] = 1u32;\n}\n}";

fn kernel_with(statements: &str) -> String {
    format!(
        "mod m {{\n#[kernel]\npub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {{\n    {statements}\n    out[id.x] = 1u32;\n}}\n}}"
    )
}

fn environment(export: Option<&str>) -> Environment {
    Environment {
        manifest_dir: None,
        export_dir: export.map(std::path::PathBuf::from),
        package: Some("demo".to_owned()),
        reported_file: None,
    }
}

fn expansion(source: &str, export: Option<&str>) -> syn::Result<String> {
    let module: syn::ItemMod = crate::diagnostics::testing::parse_str(source).unwrap();
    expand_in(module, &environment(export), Profile::Other).map(|tokens| tokens.to_string())
}

#[test]
fn gpu_log_with_the_switch_off_is_the_kernel_without_it() {
    let _off = crate::slang::debug::force_switch(false);
    let with = translate_with_lines(LOG_KERNEL).unwrap();
    let without = translate_with_lines(NO_LOG_KERNEL).unwrap();
    assert_eq!(with.source, without.source);
    assert!(!with.source.contains("__gust_debug"));
    assert!(with.sites.is_empty());
    assert!(with.log_sites.is_empty());
    assert_eq!(with.lines.len(), without.lines.len());
    // A log as the last statement leaves no gap either.
    let tail = kernel_with("gpu_log!(\"x\");");
    let tail_without = kernel_with("");
    assert_eq!(translate(&tail).unwrap(), translate(&tail_without).unwrap());
}

#[test]
fn gpu_log_with_the_switch_on_declares_the_buffer_the_helper_and_one_site() {
    let _on = crate::slang::debug::force_switch(true);
    let emitted = translate_with_lines(LOG_KERNEL).unwrap_or_else(|error| panic!("{error}"));
    let text = &emitted.source;
    assert!(
        text.contains("[[vk::binding(2, 0)]] RWStructuredBuffer<Atomic<uint>> __gust_debug;"),
        "{text}"
    );
    assert!(
        text.contains("void __gust_debug_log(uint site, uint3 element, uint4 words)"),
        "{text}"
    );
    assert!(
        text.contains("__gust_debug_log(0u, id, uint4(uint(id.x), 0u, 0u, 0u));"),
        "{text}"
    );
    assert_eq!(emitted.log_sites.len(), 1);
    let site = &emitted.log_sites[0];
    assert_eq!((site.line, site.column), (5, 5));
    assert_eq!(site.format, "v {u}");
}

#[test]
fn a_log_only_kernel_is_a_debug_kernel_and_debug_off_keeps_the_log() {
    let _on = crate::slang::debug::force_switch(true);
    // Nothing to check but the log: no index, no divisor.
    let emitted = translate_with_lines(&with_kernel("", "gpu_log!(\"x\");")).unwrap();
    assert!(emitted.sites.is_empty(), "{:?}", emitted.sites);
    assert_eq!(emitted.log_sites.len(), 1);
    assert!(emitted.source.contains("__gust_debug;"));
    // A kernel with an index: the automatic checks are there, and `debug = "off"` drops them but keeps the log.
    let checked = translate_with_lines(&kernel_with("gpu_log!(\"x\");")).unwrap();
    assert!(
        checked.source.contains("[__gust_chk("),
        "{}",
        checked.source
    );
    let off = kernel_with("gpu_log!(\"x\");").replace("#[kernel]", "#[kernel(debug = \"off\")]");
    let kept = translate_with_lines(&off).unwrap();
    assert_eq!(
        kept.log_sites.len(),
        1,
        "debug = off only drops the automatic checks"
    );
    assert!(kept.sites.is_empty(), "{:?}", kept.sites);
    // The helper's definition is in the text; a call of it at an index is not.
    assert!(!kept.source.contains("[__gust_chk("), "{}", kept.source);
    assert!(
        kept.source.contains("    __gust_debug_log("),
        "{}",
        kept.source
    );
}

#[test]
fn the_conversions_and_the_padding_follow_the_holes() {
    let _on = crate::slang::debug::force_switch(true);
    let source = "mod m {\n#[kernel]\npub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {\n    let a = id.x;\n    let b = 2i32;\n    let c = 1.5f32;\n    gpu_log!(\"{u} {i} {f} {x}\", a, b, c, a);\n    gpu_log!(\"{u2}\", UVec2::new(a, a));\n    gpu_log!(\"{f3} {u}\", Vec3::new(c, c, c), a);\n    out[id.x] = 1u32;\n}\n}";
    let emitted = translate_with_lines(source).unwrap_or_else(|error| panic!("{error}"));
    let text = &emitted.source;
    assert!(
        text.contains("uint4(uint(a), asuint(int(b)), asuint(float(c)), uint(a))"),
        "{text}"
    );
    assert!(text.contains("uint4(uint2("), "{text}");
    assert!(text.contains("asuint(float3("), "{text}");
    assert_eq!(emitted.log_sites.len(), 3);
    assert_eq!(emitted.log_sites[1].format, "{u2}");
}

#[test]
fn log_sites_are_numbered_apart_from_the_fault_sites() {
    let _on = crate::slang::debug::force_switch(true);
    let source = "mod m {\n#[kernel]\npub fn run(id: SV_DispatchThreadID, values: StructuredBuffer<u32>, mut out: RWStructuredBuffer<u32>) {\n    gpu_log!(\"a\");\n    gpu_assert!(values[id.x] < 10u32);\n    gpu_log!(\"b {u}\", id.x);\n    out[id.x] = 1u32;\n}\n}";
    let without = "mod m {\n#[kernel]\npub fn run(id: SV_DispatchThreadID, values: StructuredBuffer<u32>, mut out: RWStructuredBuffer<u32>) {\n    gpu_assert!(values[id.x] < 10u32);\n    out[id.x] = 1u32;\n}\n}";
    let emitted = translate_with_lines(source).unwrap_or_else(|error| panic!("{error}"));
    let plain = translate_with_lines(without).unwrap();
    // The fault sites are the ones the kernel has without its logs, in the same order and numbered the same.
    let shape = |sites: &[crate::slang::debug::AssertSite]| {
        sites
            .iter()
            .map(|site| (site.kind, site.text.clone()))
            .collect::<Vec<_>>()
    };
    assert_eq!(shape(&emitted.sites), shape(&plain.sites));
    assert_eq!(emitted.log_sites.len(), 2);
    assert!(
        emitted.source.contains("__gust_debug_log(0u, id,"),
        "{}",
        emitted.source
    );
    assert!(
        emitted.source.contains("__gust_debug_log(1u, id,"),
        "{}",
        emitted.source
    );
    assert!(!emitted.sites.is_empty());
    // The fault helper's site numbers did not move for the logs between them.
    assert!(
        emitted.source.contains("__gust_debug_fault(1u, id);"),
        "{}",
        emitted.source
    );
}

#[test]
fn the_log_helper_is_declared_only_for_a_kernel_with_a_log() {
    let _on = crate::slang::debug::force_switch(true);
    let without = crate::slang::debug::declarations(2, false);
    let with = crate::slang::debug::declarations(2, true);
    assert!(!without.contains("__gust_debug_log"));
    assert!(with.starts_with(&without));
    assert!(with.contains("__gust_debug_log"));
    // A kernel with an assert and no log carries no log helper.
    let assert_only = translate(&kernel_with("gpu_assert!(id.x < 4u32);")).unwrap();
    assert!(!assert_only.contains("__gust_debug_log"), "{assert_only}");
}

#[test]
fn an_argument_asks_for_its_helpers_only_with_the_switch_on() {
    // A division by a non-literal and a unary `!` in the arguments: the helpers they call are defined with the switch on
    // (the log is code) and not with it off (the log emits nothing, so it asks for no helper).
    let source = kernel_with(
        "gpu_log!(\"{u}\", id.x / (id.x + 1u32));\n    gpu_log!(\"{u}\", id.x % (id.x + 2u32));\n    gpu_log!(\"{u}\", !id.x);",
    );
    let off = {
        let _off = crate::slang::debug::force_switch(false);
        translate(&source).unwrap()
    };
    for helper in ["__gust_div(", "__gust_rem(", "__gust_not("] {
        assert!(
            !off.contains(helper),
            "{helper} with the switch off:\n{off}"
        );
    }
    let _on = crate::slang::debug::force_switch(true);
    let on = translate(&source).unwrap();
    for helper in ["__gust_div(", "__gust_rem(", "__gust_not("] {
        assert!(
            on.contains(helper),
            "{helper} missing with the switch on:\n{on}"
        );
    }
    assert!(on.contains("__gust_debug_log"), "{on}");
}

#[test]
fn an_index_or_a_divisor_in_a_log_argument_is_a_check_site_of_a_log_only_kernel() {
    // `count_checks` reads the arguments of a log (m14.g4log): a kernel whose only index is inside a log is a debug kernel
    // with an automatic site, and `debug = "off"` drops that site and keeps the log.
    let index = "mod m {\n#[kernel]\npub fn run(id: SV_DispatchThreadID, values: StructuredBuffer<u32>) {\n    gpu_log!(\"{u}\", values[id.x]);\n}\n}";
    let divisor = "mod m {\n#[kernel]\npub fn run(id: SV_DispatchThreadID, values: StructuredBuffer<u32>) {\n    let d = id.x + 1u32;\n    gpu_log!(\"{u}\", 7u32 / d);\n}\n}";
    {
        let _off = crate::slang::debug::force_switch(false);
        for source in [index, divisor] {
            let emitted = translate_with_lines(source).unwrap();
            assert!(emitted.sites.is_empty() && emitted.log_sites.is_empty());
            assert!(!emitted.source.contains("__gust_"), "{}", emitted.source);
        }
    }
    let _on = crate::slang::debug::force_switch(true);
    let emitted = translate_with_lines(index).unwrap();
    assert_eq!(emitted.log_sites.len(), 1);
    assert_eq!(emitted.sites.len(), 1, "{:?}", emitted.sites);
    assert_eq!(emitted.sites[0].kind, crate::slang::debug::SiteKind::Index);
    assert!(
        emitted.source.contains("[__gust_chk("),
        "{}",
        emitted.source
    );
    let emitted = translate_with_lines(divisor).unwrap();
    assert_eq!(emitted.sites.len(), 1, "{:?}", emitted.sites);
    assert_eq!(
        emitted.sites[0].kind,
        crate::slang::debug::SiteKind::Divisor
    );
    let off = index.replace("#[kernel]", "#[kernel(debug = \"off\")]");
    let kept = translate_with_lines(&off).unwrap();
    assert!(kept.sites.is_empty(), "{:?}", kept.sites);
    assert_eq!(kept.log_sites.len(), 1);
    assert!(!kept.source.contains("[__gust_chk("), "{}", kept.source);
}

#[test]
fn a_log_inside_an_if_and_a_for_is_accepted() {
    for switch in [false, true] {
        let _forced = crate::slang::debug::force_switch(switch);
        let source = kernel_with(
            "if id.x < 4u32 { gpu_log!(\"small {u}\", id.x); }\n    for k in 0u32..2u32 { gpu_log!(\"k {u}\", k); }",
        );
        translate(&source).unwrap_or_else(|error| panic!("switch {switch}: {error}"));
    }
}

#[test]
fn gpu_log_forms_are_refused_with_the_switch_on_and_off() {
    let bodies = [
        "gpu_log!();",
        "gpu_log!(5u32);",
        "gpu_log!(\"{u}\");",
        "gpu_log!(\"x\", id.x);",
        "gpu_log!(\"{q}\", id.x);",
        "gpu_log!(\"{i3}\", id.x);",
        "gpu_log!(\"{x2}\", id.x);",
        "gpu_log!(\"{u\", id.x);",
        "gpu_log!(\"{u4} {u}\", id.x, id.x);",
        "gpu_log!(\"{u} {u} {u} {u} {u}\", id.x, id.x, id.x, id.x, id.x);",
    ];
    for switch in [false, true] {
        let _forced = crate::slang::debug::force_switch(switch);
        for body in bodies {
            let source = kernel_with(body);
            let error = translate(&source).expect_err(body);
            assert_code(&error, Code::GpuLogForm);
        }
    }
}

#[test]
fn a_log_argument_cannot_hold_a_barrier_a_subgroup_call_or_an_exit() {
    for switch in [false, true] {
        let _forced = crate::slang::debug::force_switch(switch);
        for body in [
            "gpu_log!(\"{u}\", { workgroup_barrier(); id.x });",
            "gpu_log!(\"{u}\", { return; });",
        ] {
            let error = translate(&kernel_with(body)).expect_err(body);
            assert_code(&error, Code::GpuLogForm);
        }
    }
}

#[test]
fn a_log_argument_cannot_hold_a_subgroup_call() {
    // The barrier and uniformity rules read the syntax tree; the argument runs only under the switch (D369).
    for switch in [false, true] {
        let _forced = crate::slang::debug::force_switch(switch);
        for argument in [
            "subgroup_all(id.x < 4u32)",
            "{ if subgroup_any(id.x < 1u32) { 1u32 } else { 2u32 } }",
        ] {
            let source = format!(
                "mod m {{ #[kernel(requires(subgroups))] pub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<uint>) {{ if id.x < 8u32 {{ gpu_log!(\"{{u}}\", {argument}); }} out[id.x] = 1u32; }} }}"
            );
            assert_rejected(&source, Code::GpuLogForm);
        }
    }
}

#[test]
fn a_log_argument_cannot_break_or_continue_out_of_the_statement() {
    // A jump that leaves the argument would skip the rest of the loop only under the switch: refused, switch on and off.
    for switch in [false, true] {
        let _forced = crate::slang::debug::force_switch(switch);
        for argument in [
            "{ if k == 1u32 { continue; } k }",
            "{ if k == 1u32 { break; } k }",
        ] {
            let body = format!("for k in 0u32..4u32 {{ gpu_log!(\"{{u}}\", {argument}); }}");
            let error = translate(&kernel_with(&body)).expect_err(&body);
            assert_code(&error, Code::GpuLogForm);
        }
    }
}

#[test]
fn a_name_used_as_the_format_is_refused() {
    // The format is one string literal: a constant or any other name has no text for the host to hold (E0775).
    for switch in [false, true] {
        let _forced = crate::slang::debug::force_switch(switch);
        for body in [
            "gpu_log!(FORMAT, id.x);",
            "gpu_log!(FORMAT);",
            "gpu_log!(m::FORMAT, id.x);",
        ] {
            let source = format!(
                "mod m {{ const FORMAT: u32 = 1u32;\n#[kernel]\npub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {{\n    {body}\n    out[id.x] = 1u32;\n}}\n}}"
            );
            let error = translate(&source).expect_err(body);
            assert_code(&error, Code::GpuLogForm);
        }
    }
}

#[test]
fn gpu_log_stands_in_a_kernel_body_only() {
    let helper = "mod m {\nfn note(x: u32) {\n    gpu_log!(\"{u}\", x);\n}\n#[kernel]\npub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {\n    note(id.x);\n    out[id.x] = 1u32;\n}\n}";
    let method = "mod m {\npub struct S { pub n: u32 }\nimpl S { fn note(&self) { gpu_log!(\"{u}\", self.n); } }\n#[kernel]\npub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {\n    let s = S { n: id.x };\n    s.note();\n    out[id.x] = 1u32;\n}\n}";
    for switch in [false, true] {
        let _forced = crate::slang::debug::force_switch(switch);
        assert_rejected(helper, Code::GpuLogPlace);
        assert_rejected(method, Code::GpuLogPlace);
    }
}

#[test]
fn a_pixel_kernel_with_a_log_is_a_shape_error_not_a_log_error() {
    let body = "gpu_log!(\"{f}\", input[id.x]); out[id.x] = input[id.x];";
    for switch in [false, true] {
        let _forced = crate::slang::debug::force_switch(switch);
        let text = expanded_pixel_kernel(body);
        assert_rendered_code(&text, Code::ShapeExcluded);
        // Not the assert's pixel code and not the log's place code: the shape classifier answers first.
        assert!(!text.contains("[GUST-E0765]"), "switch {switch}: {text}");
        assert!(!text.contains("[GUST-E0776]"), "switch {switch}: {text}");
    }
}

#[test]
fn the_binding_budget_error_names_the_log() {
    let params = (0..8)
        .map(|n| format!("b{n}: StructuredBuffer<u32>"))
        .collect::<Vec<_>>()
        .join(", ");
    let source = format!(
        "mod m {{\n#[kernel]\npub fn run(id: SV_DispatchThreadID, {params}) {{\n    gpu_log!(\"{{u}}\", b0[id.x]);\n}}\n}}"
    );
    {
        let _off = crate::slang::debug::force_switch(false);
        translate(&source).unwrap();
    }
    let _on = crate::slang::debug::force_switch(true);
    let error = translate(&source).expect_err("no binding left");
    assert_code(&error, Code::DebugBindingBudget);
    let text = error.to_string();
    assert!(
        text.contains("a `gpu_assert!` or a `gpu_log!` or an index"),
        "{text}"
    );
    assert!(
        text.contains(
            "remove a buffer, remove the `gpu_assert!` or `gpu_log!`, or build without `GUST_DEBUG`"
        ),
        "{text}"
    );
    // An assert alone gets the same advice line, and a kernel of automatic checks only keeps its `debug = \"off\"` one.
    let assert_only = source.replace(
        "gpu_log!(\"{u}\", b0[id.x]);",
        "gpu_assert!(b0[id.x] < 4u32);",
    );
    let text = translate(&assert_only)
        .expect_err("no binding left")
        .to_string();
    assert!(
        text.contains("remove a buffer, remove the `gpu_assert!` or `gpu_log!`, or build without"),
        "{text}"
    );
    let automatic = source.replace("gpu_log!(\"{u}\", b0[id.x]);", "let x = b0[id.x];");
    let text = translate(&automatic)
        .expect_err("no binding left")
        .to_string();
    assert!(text.contains("debug = \"off\""), "{text}");
}

#[test]
fn a_log_only_kernel_with_seven_buffers_builds_and_one_more_does_not() {
    let kernel = |buffers: usize| {
        let params = (0..buffers)
            .map(|n| format!("b{n}: StructuredBuffer<u32>"))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "mod m {{\n#[kernel]\npub fn run(id: SV_DispatchThreadID, {params}) {{\n    gpu_log!(\"{{u}}\", id.x);\n}}\n}}"
        )
    };
    let _on = crate::slang::debug::force_switch(true);
    // Seven buffers and the hidden one are the eight the portable limit allows.
    let emitted = translate_with_lines(&kernel(7)).unwrap_or_else(|error| panic!("{error}"));
    assert!(
        emitted
            .source
            .contains("[[vk::binding(7, 0)]] RWStructuredBuffer<Atomic<uint>> __gust_debug;"),
        "{}",
        emitted.source
    );
    assert_eq!(emitted.log_sites.len(), 1);
    assert_code(
        &translate(&kernel(8)).expect_err("eight buffers and the hidden one"),
        Code::DebugBindingBudget,
    );
}

#[test]
fn a_kernel_with_a_log_is_refused_in_export_mode_and_names_the_log() {
    let _on = crate::slang::debug::force_switch(true);
    let error = expansion(LOG_KERNEL, Some("records")).expect_err("export mode");
    assert_code(&error, Code::DebugWithExport);
    assert!(error.to_string().contains("gpu_log!"), "{error}");
}

#[test]
fn the_expansion_has_the_log_table_only_for_a_kernel_with_a_log() {
    let on = {
        let _on = crate::slang::debug::force_switch(true);
        (
            expansion(LOG_KERNEL, None).unwrap(),
            expansion(
                "mod m {\n#[kernel]\npub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {\n    gpu_assert!(id.x < 4u32);\n    out[id.x] = 1u32;\n}\n}",
                None,
            )
            .unwrap(),
        )
    };
    for needle in ["with_debug_logs", "DebugLogSite", "__new"] {
        assert!(on.0.contains(needle), "{needle} is missing: {}", on.0);
        assert!(!on.1.contains(needle), "{needle} is present: {}", on.1);
    }
    assert!(on.1.contains("with_debug"));
    let _off = crate::slang::debug::force_switch(false);
    let plain = expansion(LOG_KERNEL, None).unwrap();
    assert!(!plain.contains("with_debug"), "{plain}");
    assert!(!plain.contains("DebugLogSite"), "{plain}");
}

/// The text of the expansion from the twin's `submit_call` on, without any white space (how the token stream prints its
/// spaces is not the point).
fn twin_loop(expansion: &str) -> String {
    let squeezed: String = expansion.split_whitespace().collect();
    let start = squeezed
        .find("fnsubmit_call")
        .unwrap_or_else(|| panic!("no twin in {squeezed}"));
    squeezed[start..].to_owned()
}

#[test]
fn the_twin_of_a_kernel_with_a_log_opens_a_log_scope_only_with_the_switch_on() {
    let on = {
        let _on = crate::slang::debug::force_switch(true);
        expansion(LOG_KERNEL, None).unwrap()
    };
    let twin = twin_loop(&on);
    // The scope opens after the acquisitions and before the loop; the element is set first in each iteration.
    let scope = twin
        .find(
            "let__gust_log=::gust::cpu::log_scope(self,__gust_call.kernel(),__GUST_TWIN_LOGS_run);",
        )
        .unwrap_or_else(|| panic!("no log scope in {twin}"));
    let loop_start = twin.find("for__gust_idin").expect("the loop");
    let at = twin.find("__gust_log.at(__gust_id);").expect("the element");
    let body = twin.find("__gpu_typecheck_run(").expect("the body call");
    assert!(scope < loop_start && loop_start < at && at < body, "{twin}");
    // With the switch off the kernel has no log site, and the twin is the one it always was.
    let off = {
        let _off = crate::slang::debug::force_switch(false);
        expansion(LOG_KERNEL, None).unwrap()
    };
    let off = twin_loop(&off);
    for needle in ["log_scope", "__gust_log"] {
        assert!(!off.contains(needle), "{needle} in {off}");
    }
    assert!(off.contains("for__gust_idin"), "{off}");
    // The twin of the kernel with the log, with the switch off, is the twin of the kernel without it, text for text.
    let plain = {
        let _off = crate::slang::debug::force_switch(false);
        twin_loop(&expansion(NO_LOG_KERNEL, None).unwrap())
    };
    assert_eq!(off, plain);
}

/// A module of the kernel `run` with a `#[variant]` body: `kernel_attribute` and `kernel_log` are the kernel's own
/// attribute and log, `variant_attribute` and `variant_log` the variant's.
fn variant_module(
    kernel_attribute: &str,
    kernel_log: &str,
    variant_attribute: &str,
    variant_log: &str,
) -> String {
    format!(
        "mod m {{\n{kernel_attribute}\npub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {{\n    {kernel_log}\n    out[id.x] = 1u32;\n}}\n{variant_attribute}\npub fn run_other(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {{\n    {variant_log}\n    out[id.x] = 2u32;\n}}\n}}"
    )
}

#[test]
fn the_twin_takes_the_log_table_of_the_portable_body_when_the_kernel_itself_is_the_portable_body() {
    // Case A: the portable body logs and a variant with a requirement logs somewhere else (or not at all). The twin
    // runs the portable body, so the scope and the table are the portable body's (before the fix, the table was the
    // selected body's and the first line panicked).
    let _on = crate::slang::debug::force_switch(true);
    for variant_log in ["gpu_log!(\"other {u}\", id.x);", ""] {
        let source = variant_module(
            "#[kernel]",
            "gpu_log!(\"mine {u}\", id.x);",
            "#[variant(of = run, requires(subgroups))]",
            variant_log,
        );
        let text: String = expansion(&source, None)
            .unwrap()
            .split_whitespace()
            .collect();
        assert!(text.contains("const__GUST_TWIN_LOGS_run:&["), "{text}");
        assert!(
            text.contains("log_scope(self,__gust_call.kernel(),__GUST_TWIN_LOGS_run)"),
            "{text}"
        );
        let table = text.split("const__GUST_TWIN_LOGS_run:").nth(1).unwrap();
        assert!(table.contains("mine"), "{table}");
        assert!(!table[..table.len().min(400)].contains("other"), "{table}");
    }
}

#[test]
fn the_twin_logs_when_only_the_portable_variant_logs_and_not_when_only_the_kernel_does() {
    // Case B: the kernel's own body needs subgroups and has no log; the empty-set variant is the portable body and logs.
    // Before the fix the flag came from the kernel's own body and the lines were dropped silently.
    let _on = crate::slang::debug::force_switch(true);
    let source = variant_module(
        "#[kernel(requires(subgroups))]",
        "",
        "#[variant(of = run)]",
        "gpu_log!(\"portable {u}\", id.x);",
    );
    let text: String = expansion(&source, None)
        .unwrap()
        .split_whitespace()
        .collect();
    assert!(text.contains("const__GUST_TWIN_LOGS_run:&["), "{text}");
    assert!(
        text.contains("log_scope(self,__gust_call.kernel(),__GUST_TWIN_LOGS_run)"),
        "{text}"
    );
    // The mirror: the kernel's own body (which needs subgroups) logs and the portable variant does not. The twin has
    // no scope and no table.
    let source = variant_module(
        "#[kernel(requires(subgroups))]",
        "gpu_log!(\"mine {u}\", id.x);",
        "#[variant(of = run)]",
        "",
    );
    let text: String = expansion(&source, None)
        .unwrap()
        .split_whitespace()
        .collect();
    for needle in ["log_scope", "__GUST_TWIN_LOGS_run", "__gust_log"] {
        assert!(!text.contains(needle), "{needle} in {text}");
    }
}

#[test]
fn a_kernel_without_a_log_has_the_same_twin_with_the_switch_on() {
    let assert_only = "mod m {\n#[kernel]\npub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {\n    gpu_assert!(id.x < 4u32);\n    out[id.x] = 1u32;\n}\n}";
    let plain = "mod m {\n#[kernel]\npub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<u32>) {\n    out[id.x] = 1u32;\n}\n}";
    for source in [assert_only, plain, NO_LOG_KERNEL] {
        for switch in [false, true] {
            let _forced = crate::slang::debug::force_switch(switch);
            let text = twin_loop(&expansion(source, None).unwrap());
            for needle in ["log_scope", "__gust_log"] {
                assert!(!text.contains(needle), "{needle} in {text}");
            }
        }
    }
}

#[test]
fn gpu_log_is_refused_in_a_closure_of_a_kernel_with_the_switch_on_and_off() {
    for switch in [false, true] {
        let _forced = crate::slang::debug::force_switch(switch);
        let closure = with_kernel(
            "",
            "let f = |x: u32| -> u32 { gpu_log!(\"{u}\", x); x }; out[id.x] = f(id.x);",
        );
        assert_rejected(&closure, Code::GpuLogPlace);
    }
}

#[test]
fn gpu_log_is_refused_in_a_gpu_fn_function_with_the_switch_on_and_off() {
    for switch in [false, true] {
        let _forced = crate::slang::debug::force_switch(switch);
        let function: syn::ItemFn = crate::diagnostics::testing::parse_str(
            "#[gpu_fn] pub fn f(x: u32) -> u32 { gpu_log!(\"{u}\", x); x }",
        )
        .unwrap();
        let error = crate::expand::expand_map_with_directories(function, None)
            .expect_err("a log in a map function");
        assert_code(&error, Code::GpuLogPlace);
    }
}

/// The text `declarations(binding, false)` had on main before `gpu_log!` existed, line by line (the kill rule: a kernel
/// without a log declares exactly this, whatever else changes).
const MAIN_DECLARATIONS: &[&str] = &[
    "[[vk::binding(2, 0)]] RWStructuredBuffer<Atomic<uint>> __gust_debug;",
    "",
    "void __gust_debug_record(uint site, uint kind, uint3 element, uint a, uint b)",
    "{",
    "    uint capacity = __gust_debug[1].load();",
    "    if (__gust_debug[3].load() >= 2147483648u)",
    "    {",
    "        return;",
    "    }",
    "    uint slot = __gust_debug[3].add(1u);",
    "    if (slot < capacity)",
    "    {",
    "        uint at = 8u + slot * 8u;",
    "        __gust_debug[at].store(site);",
    "        __gust_debug[at + 1u].store(element.x);",
    "        __gust_debug[at + 2u].store(element.y);",
    "        __gust_debug[at + 3u].store(element.z);",
    "        __gust_debug[at + 4u].store(kind);",
    "        __gust_debug[at + 5u].store(a);",
    "        __gust_debug[at + 6u].store(b);",
    "    }",
    "}",
    "",
    "void __gust_debug_fault(uint site, uint3 element) { __gust_debug_record(site, 0u, element, 0u, 0u); }",
    "",
    "uint __gust_chk(uint i, uint len, uint site, uint3 element) { if (i >= len) { __gust_debug_record(site, 1u, element, i, len); } return i; }",
    "int __gust_chk(int i, uint len, uint site, uint3 element) { if (uint(i) >= len) { __gust_debug_record(site, 1u, element, uint(i), len); } return i; }",
    "uint __gust_zchk(uint b, uint site, uint3 element) { if (b == 0u) { __gust_debug_record(site, 2u, element, 0u, 0u); } return b; }",
    "int __gust_zchk(int b, uint site, uint3 element) { if (b == 0) { __gust_debug_record(site, 2u, element, 0u, 0u); } return b; }",
    "uint2 __gust_zchk(uint2 b, uint site, uint3 element) { if (any(b == uint2(0u))) { __gust_debug_record(site, 2u, element, 0u, 0u); } return b; }",
    "uint3 __gust_zchk(uint3 b, uint site, uint3 element) { if (any(b == uint3(0u))) { __gust_debug_record(site, 2u, element, 0u, 0u); } return b; }",
    "uint4 __gust_zchk(uint4 b, uint site, uint3 element) { if (any(b == uint4(0u))) { __gust_debug_record(site, 2u, element, 0u, 0u); } return b; }",
    "int2 __gust_zchk(int2 b, uint site, uint3 element) { if (any(b == int2(0))) { __gust_debug_record(site, 2u, element, 0u, 0u); } return b; }",
    "int4 __gust_zchk(int4 b, uint site, uint3 element) { if (any(b == int4(0))) { __gust_debug_record(site, 2u, element, 0u, 0u); } return b; }",
    "float __gust_zchk(float b, uint site, uint3 element) { return b; }",
    "float2 __gust_zchk(float2 b, uint site, uint3 element) { return b; }",
    "float3 __gust_zchk(float3 b, uint site, uint3 element) { return b; }",
    "float4 __gust_zchk(float4 b, uint site, uint3 element) { return b; }",
];

#[test]
fn the_declarations_without_logs_are_main_s_text_byte_for_byte() {
    let expected = format!("{}\n\n", MAIN_DECLARATIONS.join("\n"));
    assert_eq!(crate::slang::debug::declarations(2, false), expected);
    // And a kernel with an assert and no log carries exactly that text in its source.
    let _on = crate::slang::debug::force_switch(true);
    let source = translate(&kernel_with("gpu_assert!(id.x < 4u32);")).unwrap();
    let text = source.replace("\r\n", "\n");
    assert!(
        text.contains(&expected.replace("binding(2, 0)", "binding(1, 0)")),
        "{text}"
    );
}

#[test]
fn an_assert_only_kernel_expands_to_the_tokens_it_had_before_logs_existed() {
    // The pieces of the expansion of `ASSERT_KERNEL` of the dump taken on main (kill rule 1): the debug constant with its
    // four sites, the descriptor's `.with_debug(..)` call, and no trace of the log table.
    const ASSERT_KERNEL: &str = "mod m {\n#[kernel]\npub fn run(id: SV_DispatchThreadID, values: StructuredBuffer<u32>, mut out: RWStructuredBuffer<u32>) {\n    let i = id.x;\n    gpu_assert!(values[i] < 10u32);\n    out[i] = values[i];\n}\n}";
    let _on = crate::slang::debug::force_switch(true);
    let text = expansion(ASSERT_KERNEL, None).unwrap();
    let constant = "# [allow (non_upper_case_globals)] const __GUST_DEBUG_run : :: gust :: debug :: DebugInfo = :: gust :: debug :: DebugInfo { binding : 2u32 , sites : & [:: gust :: debug :: DebugSite { id : 0u32 , file : \"\" , line : 5u32 , column : 17u32 , text : \"values [i]\" , } , :: gust :: debug :: DebugSite { id : 1u32 , file : \"\" , line : 5u32 , column : 5u32 , text : \"values [i] < 10u32\" , } , :: gust :: debug :: DebugSite { id : 2u32 , file : \"\" , line : 6u32 , column : 5u32 , text : \"out [i]\" , } , :: gust :: debug :: DebugSite { id : 3u32 , file : \"\" , line : 6u32 , column : 14u32 , text : \"values [i]\" , }] , } ;";
    assert!(text.contains(constant), "{text}");
    let chain = ". with_debug (:: core :: option :: Option :: Some (& __GUST_DEBUG_run)) ; }";
    assert!(text.contains(chain), "{text}");
    for absent in [
        "__GUST_LOGS_",
        "DebugLogSite",
        "with_debug_logs",
        "__log_lanes",
    ] {
        assert!(!text.contains(absent), "{absent} in {text}");
    }
}

#[test]
fn a_log_in_the_twin_is_followed_by_a_never_run_width_check_and_only_there() {
    for switch in [false, true] {
        let _forced = crate::slang::debug::force_switch(switch);
        let with = expansion(
            &kernel_with("gpu_log!(\"{u} {f2}\", id.x, Vec2::new(1.0f32, 2.0f32));"),
            None,
        )
        .unwrap();
        assert!(with.contains("__log_lanes :: < 1 , _ >"), "{with}");
        assert!(with.contains("__log_lanes :: < 2 , _ >"), "{with}");
        // A log with no argument has nothing to check, and a kernel with no log is untouched.
        let bare = expansion(&kernel_with("gpu_log!(\"x\");"), None).unwrap();
        assert!(!bare.contains("__log_lanes"), "{bare}");
        let none = expansion(NO_LOG_KERNEL, None).unwrap();
        assert!(!none.contains("__log_lanes"), "{none}");
    }
}

#[test]
fn the_pinned_helper_kernel_builds_with_a_log_in_a_plain_kernel() {
    let _on = crate::slang::debug::force_switch(true);
    let source = with_kernel("", "gpu_log!(\"{u}\", id.x);");
    translate(&source).unwrap_or_else(|error| panic!("{error}"));
}

/// The golden table of the format grammar, identical to the one in `gust::debug` (the two copies cannot share code:
/// `gust-macros` cannot depend on `gust`). Each entry is the format and, when it parses, a summary of its pieces.
const LOG_FORMAT_TABLE: &[(&str, Option<&str>)] = &[
    ("", Some("")),
    ("plain", Some("T(plain)")),
    ("cell {u} at {f2}", Some("T(cell ),H(u),T( at ),H(f2)")),
    ("{{}}", Some("T({})")),
    ("a{{b}}c{x}", Some("T(a{b}c),H(x)")),
    ("{u}{i}{f}{x}", Some("H(u),H(i),H(f),H(x)")),
    ("{u2}{u3}{u4}", Some("H(u2),H(u3),H(u4)")),
    ("{i2}{i4}", Some("H(i2),H(i4)")),
    ("{f2}{f3}{f4}", Some("H(f2),H(f3),H(f4)")),
    ("caf\u{e9} {u}", Some("T(caf\u{e9} ),H(u)")),
    ("{}", None),
    ("{0}", None),
    ("{name}", None),
    ("{u:x}", None),
    ("{q}", None),
    ("{x2}", None),
    ("{i3}", None),
    ("{u1}", None),
    ("{f5}", None),
    ("{U}", None),
    ("{ u}", None),
    ("{", None),
    ("}", None),
    ("{u", None),
    ("{{{", None),
    ("a}b", None),
];

#[test]
fn the_format_grammar_golden_table_holds() {
    use crate::slang::debug::{LogKind, LogPiece, parse_log_format};
    let summary = |pieces: &[LogPiece]| -> String {
        pieces
            .iter()
            .map(|piece| match piece {
                LogPiece::Text(text) => format!("T({text})"),
                LogPiece::Hole(hole) => {
                    let letter = match hole.kind {
                        LogKind::Unsigned => "u",
                        LogKind::Signed => "i",
                        LogKind::Float => "f",
                        LogKind::Hex => "x",
                    };
                    if hole.lanes == 1 {
                        format!("H({letter})")
                    } else {
                        format!("H({letter}{})", hole.lanes)
                    }
                }
            })
            .collect::<Vec<_>>()
            .join(",")
    };
    for (format, wanted) in LOG_FORMAT_TABLE {
        let parsed = parse_log_format(format);
        match wanted {
            Some(wanted) => assert_eq!(
                summary(&parsed.unwrap_or_else(|error| panic!("{format:?}: {error}"))),
                *wanted,
                "{format:?}"
            ),
            None => assert!(parsed.is_err(), "{format:?} was accepted"),
        }
    }
}
