//! The CPU twin and the build profile in the macro (slices m3.c, m5.e1 and m6.u2; D26, D41, D51, D80, D137): the gated
//! `impl Run<kernel, N> for CpuDevice` and its exact shape, the `cpu = "unsupported"` opt-out and its refusals, the
//! `cpu` profile that ungates the impl and drops `capture`, and the twin of a uniform kernel.

use crate::{
    diagnostics::{Code, testing::assert_code},
    regression_tests::{
        UNIFORM_KERNEL, VECTOR_ADD, expansion, expansion_for, typed_fn, typed_impl,
    },
    validate::validate_module,
};

// ---- CPU twin (roadmap M3, slice m3.c): the `impl Run<kernel, N> for gust::cpu::CpuDevice` ----

/// The twin `impl` text opens with this attribute (`proc_macro2` spacing), directly before the impl.
const TWIN_CFG: &str = "# [cfg (any (test , gust_dual))] impl :: gust :: Run <";

/// `text` without its twin `impl`, from the `cfg` attribute to the closing brace of the impl.
fn without_twin(text: &str) -> String {
    let start = text.find(TWIN_CFG).expect("a twin");
    let rest = &text[start..];
    let mut depth = 0_usize;
    for (offset, character) in rest.char_indices() {
        match character {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return format!("{}{}", &text[..start], &rest[offset + 1..]);
                }
            }
            _ => {}
        }
    }
    panic!("unbalanced twin in {text}");
}

/// A text with all whitespace removed, for comparing two token streams that differ in spacing only.
fn squeezed(text: &str) -> String {
    text.split_whitespace().collect()
}

#[test]
fn a_storage_kernel_gets_exactly_one_twin_behind_the_dual_cfg() {
    let text = expansion(VECTOR_ADD).to_string();
    assert_eq!(text.matches("impl :: gust :: Run <").count(), 1, "{text}");
    assert_eq!(text.matches(TWIN_CFG).count(), 1, "{text}");
    assert!(
        text.contains(&format!(
            "{TWIN_CFG} add , 3 > for :: gust :: cpu :: CpuDevice"
        )),
        "{text}"
    );
    // The twin and the `capture` beside it (g2.cap) are the only places that name the cfg: the host API and the
    // descriptor are not gated.
    assert_eq!(text.matches("any (test , gust_dual)").count(), 2, "{text}");
    assert_eq!(text.matches("cfg (").count(), 2, "{text}");
    let twin_only = without_capture(&text, "add");
    assert_eq!(twin_only.matches("any (test , gust_dual)").count(), 1);
    assert_eq!(twin_only.matches("cfg (").count(), 1);
}

#[test]
fn the_twin_has_the_exact_shape_of_the_hand_written_one_in_gust_cpu() {
    // `crates/gust/src/cpu.rs` (its tests) holds the specification: validate, destructure, acquire, loop,
    // complete; elided lifetimes; the shadow body called as written, once per invocation.
    let text = expansion(VECTOR_ADD).to_string();
    let expected = quote::quote! {
        #[cfg(any(test, gust_dual))]
        impl ::gust::Run<add, 3> for ::gust::cpu::CpuDevice {
            fn submit_call(
                &self,
                __gust_call: &::gust::Call<'_, Self, add, 3>,
            ) -> ::core::result::Result<::gust::cpu::CpuJob, ::gust::cpu::Error> {
                ::gust::cpu::validate(self, __gust_call)?;
                let [a, b, out] = *__gust_call.bindings();
                let a = ::gust::cpu::read::<float>(a, "a")?;
                let b = ::gust::cpu::read::<float>(b, "b")?;
                let mut out = ::gust::cpu::write::<float>(out, "out")?;
                for __gust_id in
                    ::gust::cpu::invocations(__gust_call.kernel(), __gust_call.extent())
                {
                    __gpu_typecheck_add(
                        <SV_DispatchThreadID as ::gust::cpu::FromGlobalId>::from_global_id(__gust_id),
                        ::gust::Storage::new(&a),
                        ::gust::Storage::new(&b),
                        ::gust::StorageMut::new(&mut out)
                    );
                }
                ::core::result::Result::Ok(::gust::cpu::CpuJob::complete())
            }
        }
    }
    .to_string();
    assert!(text.contains(&expected), "{expected}\n---\n{text}");
    // No lifetime parameter of its own (Revision 5), and no downcast in the emitted code.
    assert!(!text.contains("'__gust_d"), "{text}");
    assert!(!text.contains("downcast"), "{text}");
}

#[test]
fn the_twin_acquires_read_only_with_read_and_read_write_with_write() {
    let whole = expansion(VECTOR_ADD).to_string();
    // The twin acquires them, and the replay of `capture` (g2.cap) acquires them the same way: each count doubles.
    assert_eq!(
        whole.matches(":: cpu :: read :: < float > (").count(),
        4,
        "{whole}"
    );
    assert_eq!(
        whole.matches(":: cpu :: write :: < float > (").count(),
        2,
        "{whole}"
    );
    let text = without_capture(&whole, "add");
    assert_eq!(
        text.matches(":: cpu :: read :: < float > (").count(),
        2,
        "{text}"
    );
    assert_eq!(
        text.matches(":: cpu :: write :: < float > (").count(),
        1,
        "{text}"
    );
    assert!(
        text.contains("let mut out = :: gust :: cpu :: write :: < float > (out , \"out\") ?"),
        "{text}"
    );

    let swap = expansion(
        "mod swapping { #[kernel] pub fn swap(id: SV_DispatchThreadID, mut x: RWStructuredBuffer<float>, \
         mut y: RWStructuredBuffer<float>) { let i = id.x; if i < x.len() && i < y.len() {} } }",
    )
    .to_string();
    let swap_twin = without_capture(&swap, "swap");
    assert_eq!(
        swap_twin.matches(":: cpu :: write :: <").count(),
        2,
        "{swap}"
    );
    assert_eq!(
        swap_twin.matches(":: cpu :: read :: <").count(),
        0,
        "{swap}"
    );
    assert!(swap.contains("impl :: gust :: Run < swap , 2 >"), "{swap}");
}

#[test]
fn the_invocation_argument_is_built_by_from_global_id_for_every_spelling() {
    for spelling in ["SV_DispatchThreadID", "Invocation", "UVec3"] {
        let text = expansion(&format!(
            "mod m {{ #[kernel] pub fn run(id: {spelling}, mut out: RWStructuredBuffer<float>) {{ \
             let i = 0u32; if i < out.len() {{}} }} }}"
        ))
        .to_string();
        let expected = format!(
            "< {spelling} as :: gust :: cpu :: FromGlobalId > :: from_global_id (__gust_id)"
        );
        // Once in the twin; the replay of `capture` (g2.cap) calls the same shadow body and so builds it once more.
        assert_eq!(text.matches(&expected).count(), 2, "{spelling}: {text}");
        let twin_only = without_capture(&text, "run");
        assert_eq!(twin_only.matches(&expected).count(), 1, "{spelling}");
    }
}

#[test]
fn twin_arguments_follow_the_parameter_order_and_the_written_element_types() {
    // The invocation parameter is not first, and the element types are the ones written in the module.
    let text = expansion(
        "mod pool { pub struct Particle { pub x: float } \
         #[kernel] pub fn step(input: StructuredBuffer<Particle>, id: SV_DispatchThreadID, \
         mut out: RWStructuredBuffer<super::Outside>) { let i = id.x; if i < out.len() {} } }",
    )
    .to_string();
    assert!(
        text.contains("let input = :: gust :: cpu :: read :: < Particle > (input , \"input\") ?"),
        "{text}"
    );
    assert!(
        text.contains(
            "let mut out = :: gust :: cpu :: write :: < super :: Outside > (out , \"out\") ?"
        ),
        "{text}"
    );
    assert!(
        text.contains(
            "__gpu_typecheck_step (:: gust :: Storage :: new (& input) , \
             < SV_DispatchThreadID as :: gust :: cpu :: FromGlobalId > :: from_global_id (__gust_id) , \
             :: gust :: StorageMut :: new (& mut out))"
        ),
        "{text}"
    );
    assert!(
        text.contains("let [input , out] = * __gust_call . bindings ()"),
        "{text}"
    );
}

#[test]
fn a_kernel_without_storage_parameters_gets_a_twin_over_no_bindings() {
    let text = expansion(
        "mod empty { #[kernel] pub fn nothing(id: SV_DispatchThreadID) { let i = id.x; if i < 1u32 {} } }",
    )
    .to_string();
    assert!(
        text.contains(&format!("{TWIN_CFG} nothing , 0 >")),
        "{text}"
    );
    assert!(
        text.contains("let [] = * __gust_call . bindings ()"),
        "{text}"
    );
}

#[test]
fn a_uniform_kernel_gets_a_twin_that_reads_the_uniform_by_copy() {
    let text = expansion(UNIFORM_KERNEL).to_string();
    // Three bindings, the uniform first; it is read once, by copy, and each invocation gets `Uniform(copy)`.
    assert!(
        text.contains("impl :: gust :: Run < run , 3 > for :: gust :: cpu :: CpuDevice"),
        "{text}"
    );
    assert!(text.contains(TWIN_CFG), "{text}");
    assert!(
        text.contains("let [settings , input , out] = * __gust_call . bindings () ;"),
        "{text}"
    );
    assert!(
        text.contains(
            "let settings = :: gust :: cpu :: read_uniform :: < Settings > (settings , \"settings\") ? ;"
        ),
        "{text}"
    );
    assert!(
        text.contains(
            ":: gust :: cpu :: FromGlobalId > :: from_global_id (__gust_id) , :: gust :: Uniform (settings) , :: gust :: Storage :: new (& input) , :: gust :: StorageMut :: new (& mut out))"
        ),
        "{text}"
    );
    // The opt-out still removes the twin of a kernel with a uniform.
    let opted_out =
        expansion(&UNIFORM_KERNEL.replace("#[kernel]", "#[kernel(cpu = \"unsupported\")]"))
            .to_string();
    assert!(!opted_out.contains("impl :: gust :: Run"), "{opted_out}");
}

// ---- the build profile (roadmap M5, slice m5.e1): `cpu` makes the CPU impl production code ----

/// The impl text without the `cfg` attribute: what the twin looks like when it is ungated.
const UNGATED_IMPL: &str = "impl :: gust :: Run <";

#[test]
fn under_cpu_the_impl_is_ungated_and_no_cfg_copy_exists() {
    let text = expansion_for(VECTOR_ADD, crate::expand::Profile::Cpu).to_string();
    assert_eq!(text.matches(UNGATED_IMPL).count(), 1, "{text}");
    assert!(
        text.contains("impl :: gust :: Run < add , 3 > for :: gust :: cpu :: CpuDevice"),
        "{text}"
    );
    // No gate of any spelling: not on the impl and not on a second copy (the handle doc names the dual cfg in prose).
    assert!(!text.contains("any (test , gust_dual)"), "{text}");
    assert!(!text.contains("any (test"), "{text}");
    assert_eq!(text.matches("cfg (").count(), 0, "{text}");
    assert!(!text.contains(TWIN_CFG), "{text}");
}

#[test]
fn the_ungated_impl_has_the_exact_shape_of_the_gated_one() {
    let text = expansion_for(VECTOR_ADD, crate::expand::Profile::Cpu).to_string();
    let expected = quote::quote! {
        impl ::gust::Run<add, 3> for ::gust::cpu::CpuDevice {
            fn submit_call(
                &self,
                __gust_call: &::gust::Call<'_, Self, add, 3>,
            ) -> ::core::result::Result<::gust::cpu::CpuJob, ::gust::cpu::Error> {
                ::gust::cpu::validate(self, __gust_call)?;
                let [a, b, out] = *__gust_call.bindings();
                let a = ::gust::cpu::read::<float>(a, "a")?;
                let b = ::gust::cpu::read::<float>(b, "b")?;
                let mut out = ::gust::cpu::write::<float>(out, "out")?;
                for __gust_id in
                    ::gust::cpu::invocations(__gust_call.kernel(), __gust_call.extent())
                {
                    __gpu_typecheck_add(
                        <SV_DispatchThreadID as ::gust::cpu::FromGlobalId>::from_global_id(__gust_id),
                        ::gust::Storage::new(&a),
                        ::gust::Storage::new(&b),
                        ::gust::StorageMut::new(&mut out)
                    );
                }
                ::core::result::Result::Ok(::gust::cpu::CpuJob::complete())
            }
        }
    }
    .to_string();
    assert!(text.contains(&expected), "{expected}\n---\n{text}");
}

#[test]
fn the_cpu_expansion_is_the_other_expansion_without_the_gate_and_nothing_else() {
    use crate::expand::Profile;
    let other = expansion_for(VECTOR_ADD, Profile::Other).to_string();
    let cpu = expansion_for(VECTOR_ADD, Profile::Cpu).to_string();
    assert_ne!(other, cpu);
    // Besides the gate, the `cpu` profile is the CPU target (D137, review r1 S1): the descriptor says `Cpu` and there
    // is no `GpuKernel` impl.
    assert_eq!(
        squeezed(&cpu),
        squeezed(&cpu_target_of(
            &without_capture(&other, "add").replace(TWIN_CFG, UNGATED_IMPL)
        ))
    );
    // `capture` is the one thing the `cpu` profile lacks besides the gate: there is no GPU to capture from.
    assert!(other.contains("pub fn capture"), "{other}");
    assert!(!cpu.contains("pub fn capture"), "{cpu}");
}

/// `text` without the gated `capture` item of `kernel` (g2.cap): the `impl <kernel> { .. }` that stands beside the twin
/// under the same gate. What is left is the expansion as it was before `capture` existed.
fn without_capture(text: &str, kernel: &str) -> String {
    let marker = format!("# [cfg (any (test , gust_dual))] impl {kernel} {{");
    let start = text.find(&marker).expect("a capture item");
    let rest = &text[start..];
    let mut depth = 0_usize;
    for (offset, character) in rest.char_indices() {
        match character {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return format!("{}{}", &text[..start], &rest[offset + 1..]);
                }
            }
            _ => {}
        }
    }
    panic!("unbalanced capture item in {text}");
}

#[test]
fn every_value_but_exactly_cpu_keeps_the_gated_twin() {
    use crate::expand::Profile;
    for (value, gated) in [
        (Some("cpu"), false),
        (None, true),
        (Some("dev"), true),
        (Some("native"), true),
        (Some("web"), true),
        (Some("CPU"), true),
        (Some("cpu+simd"), true),
        (Some(""), true),
        (Some("bogus"), true),
    ] {
        let text = expansion_for(VECTOR_ADD, Profile::from_value(value)).to_string();
        assert_eq!(
            text.matches(TWIN_CFG).count(),
            usize::from(gated),
            "{value:?}: {text}"
        );
        assert_eq!(
            text.matches(UNGATED_IMPL).count(),
            1,
            "{value:?}: exactly one impl either way: {text}"
        );
    }
}

#[test]
fn the_entry_point_takes_the_profile_as_an_argument() {
    use crate::expand::Profile;
    let item: proc_macro2::TokenStream = VECTOR_ADD.parse().unwrap();
    let cpu = crate::gpu_impl_with(proc_macro2::TokenStream::new(), item.clone(), Profile::Cpu)
        .to_string();
    let other = crate::gpu_impl(proc_macro2::TokenStream::new(), item.clone()).to_string();
    let explicit =
        crate::gpu_impl_with(proc_macro2::TokenStream::new(), item, Profile::Other).to_string();
    assert!(!cpu.contains("compile_error"), "{cpu}");
    assert_eq!(cpu.matches(TWIN_CFG).count(), 0, "{cpu}");
    assert_eq!(other.matches(TWIN_CFG).count(), 1, "{other}");
    assert_eq!(other, explicit, "`gpu_impl` is the `Other` path");
}

#[test]
fn kernels_without_a_twin_have_none_under_cpu_either() {
    use crate::expand::Profile;
    // `cpu = "unsupported"`: no impl, so a dispatch on `CpuDevice` is the existing E0277 under every profile.
    let opted_out = "mod vector_add { \
        #[kernel(cpu = \"unsupported\")] \
        pub fn add(id: SV_DispatchThreadID, a: StructuredBuffer<float>, b: StructuredBuffer<float>, \
                   mut out: RWStructuredBuffer<float>) { \
            let i = id.x; \
            if i < out.len() { out[i] = a[i] + b[i]; } \
        } \
    }";
    let cpu = expansion_for(opted_out, Profile::Cpu).to_string();
    let other = expansion_for(opted_out, Profile::Other).to_string();
    assert!(!cpu.contains("impl :: gust :: Run"), "{cpu}");
    assert!(!cpu.contains(":: cpu :: CpuDevice"), "{cpu}");
    // The `GPU` build has the `capture` that says there is no twin (g2.cap); the `cpu` build has no `capture` at all.
    assert!(
        other.contains(":: gust :: capture :: Error :: NoTwin"),
        "{other}"
    );
    assert!(!cpu.contains("capture"), "{cpu}");
    assert_eq!(
        squeezed(&cpu),
        squeezed(&cpu_target_of(&without_capture(&other, "add")))
    );
}

/// `text`, an expansion for a GPU build, without the split variants (m11.g4a): the `const __GUST_SPLIT_<kernel>`
/// descriptor items are removed and the kernels' `split` field says `None`, which is what a build for the CPU has.
fn without_split_variants(text: &str) -> String {
    const ITEM: &str = "# [doc (hidden)] # [allow (non_upper_case_globals)] const __GUST_SPLIT_";
    let mut text = text.to_owned();
    while let Some(start) = text.find(ITEM) {
        // The item ends at the `;` after the braces of its `__gust_descriptor ! { .. }`, which hold Slang text in a
        // string literal: braces inside a literal do not count.
        let open = start + text[start..].find('{').expect("the descriptor's braces");
        let (mut depth, mut in_string, mut escaped) = (0usize, false, false);
        let mut close = None;
        for (offset, c) in text[open..].char_indices() {
            if in_string {
                match (escaped, c) {
                    (true, _) => escaped = false,
                    (false, '\\') => escaped = true,
                    (false, '"') => in_string = false,
                    _ => {}
                }
            } else {
                match c {
                    '"' => in_string = true,
                    '{' => depth += 1,
                    '}' => {
                        depth -= 1;
                        if depth == 0 {
                            close = Some(open + offset + 1);
                            break;
                        }
                    }
                    _ => {}
                }
            }
        }
        let close = close.expect("the descriptor's closing brace");
        let end = close + text[close..].find(';').expect("the item's semicolon") + 1;
        text.replace_range(start..end, "");
    }
    // The kernel's own descriptor names the variant by its constant.
    let mut result = String::new();
    let mut rest = text.as_str();
    let field = "split : :: core :: option :: Option :: Some (& __GUST_SPLIT_";
    while let Some(at) = rest.find(field) {
        result.push_str(&rest[..at]);
        let after = &rest[at + field.len()..];
        result.push_str("split : :: core :: option :: Option :: None");
        rest = &after[after.find(')').expect("the borrow's closing parenthesis") + 1..];
    }
    result.push_str(rest);
    result
}

/// `text`, an expansion for a GPU build, as the `cpu` profile has it besides the gate: `Target::Cpu` in the descriptor
/// and no `GpuKernel` impl (the marker is the one empty impl of the expansion).
fn cpu_target_of(text: &str) -> String {
    let text = without_split_variants(text);
    let text = text.replace("Target :: Gpu", "Target :: Cpu");
    let text = text.replace(":: routed :: OnGpu", ":: routed :: OnCpu");
    let marker = "impl :: gust :: target :: GpuKernel for ";
    let Some(start) = text.find(marker) else {
        return text;
    };
    let end = start + text[start..].find('}').expect("the marker's closing brace") + 1;
    format!("{}{}", &text[..start], &text[end..])
}

/// A uniform parameter is no reason for a kernel to lack a twin since D57: under `cpu` it is the same ungated impl.
#[test]
fn a_uniform_kernel_has_an_ungated_twin_under_cpu() {
    let text = expansion_for(UNIFORM_KERNEL, crate::expand::Profile::Cpu).to_string();
    assert_eq!(text.matches(UNGATED_IMPL).count(), 1, "{text}");
    assert!(
        text.contains("impl :: gust :: Run < run , 3 > for :: gust :: cpu :: CpuDevice"),
        "{text}"
    );
    assert!(
        text.contains(":: gust :: cpu :: read_uniform :: < Settings >"),
        "{text}"
    );
    assert!(!text.contains(TWIN_CFG), "{text}");
}

#[test]
fn a_kernel_without_storage_parameters_gets_an_ungated_impl_over_no_bindings_under_cpu() {
    let text = expansion_for(
        "mod empty { #[kernel] pub fn nothing(id: SV_DispatchThreadID) { let i = id.x; if i < 1u32 {} } }",
        crate::expand::Profile::Cpu,
    )
    .to_string();
    assert!(
        text.contains("impl :: gust :: Run < nothing , 0 >"),
        "{text}"
    );
    assert!(!text.contains("cfg ("), "{text}");
}

#[test]
fn cpu_unsupported_emits_no_twin_and_keeps_the_typed_host_api() {
    let output = expansion(
        "mod vector_add { \
            #[kernel(cpu = \"unsupported\")] \
            pub fn add(id: SV_DispatchThreadID, a: StructuredBuffer<float>, b: StructuredBuffer<float>, \
                       mut out: RWStructuredBuffer<float>) { \
                let i = id.x; \
                if i < out.len() { out[i] = a[i] + b[i]; } \
            } \
        }",
    );
    let text = output.to_string();
    assert!(!text.contains("impl :: gust :: Run"), "{text}");
    // The only gated item is the `capture` that says there is no twin (g2.cap).
    assert_eq!(text.matches("any (test , gust_dual)").count(), 1, "{text}");
    assert!(
        text.contains(":: gust :: capture :: Error :: NoTwin"),
        "{text}"
    );
    assert!(!text.contains(":: cpu :: CpuDevice"), "{text}");
    let item = typed_impl(&output, "add").expect("typed impl of `add`");
    for name in ["call", "submit", "dispatch"] {
        let _ = typed_fn(&item, name);
    }
    assert!(text.contains("impl :: gust :: Kernel for add"), "{text}");
    // The option changes nothing else: the same module without it is this one plus the twin.
    assert_eq!(
        squeezed(&without_capture(&text, "add")),
        squeezed(&without_capture(
            &without_twin(&expansion(VECTOR_ADD).to_string()),
            "add"
        ))
    );
}

#[test]
fn cpu_and_workgroup_size_combine_in_either_order() {
    for options in [
        "workgroup_size(8, 1, 1), cpu = \"unsupported\"",
        "cpu = \"unsupported\", workgroup_size(8, 1, 1)",
    ] {
        let text = expansion(&format!(
            "mod m {{ #[kernel({options})] pub fn run(id: SV_DispatchThreadID, \
             mut out: RWStructuredBuffer<float>) {{ let i = id.x; if i < out.len() {{}} }} }}"
        ))
        .to_string();
        assert!(
            text.contains("workgroup_size : [8u32 , 1u32 , 1u32]"),
            "{options}: {text}"
        );
        assert!(!text.contains("impl :: gust :: Run"), "{options}: {text}");
    }
    // `workgroup_size` alone keeps the twin and the written size.
    let text = expansion(
        "mod m { #[kernel(workgroup_size(8, 1, 1))] pub fn run(id: SV_DispatchThreadID, \
         mut out: RWStructuredBuffer<float>) { let i = id.x; if i < out.len() {} } }",
    )
    .to_string();
    assert!(
        text.contains("workgroup_size : [8u32 , 1u32 , 1u32]"),
        "{text}"
    );
    assert!(text.contains("impl :: gust :: Run < run , 1 >"), "{text}");
}

#[test]
fn the_cpu_option_has_one_cause_per_rejection() {
    use crate::diagnostics::testing::assert_codes;
    for (options, code) in [
        ("cpu = \"off\"", Code::UnknownCpuValue),
        ("cpu = \"\"", Code::UnknownCpuValue),
        ("cpu = \"Unsupported\"", Code::UnknownCpuValue),
        (
            "workgroup_size(8, 1, 1), cpu = \"cpu\"",
            Code::UnknownCpuValue,
        ),
        // The first problem is the one reported: a bad value before the repeat.
        (
            "cpu = \"off\", cpu = \"unsupported\"",
            Code::UnknownCpuValue,
        ),
        (
            "cpu = \"unsupported\", cpu = \"unsupported\"",
            Code::DuplicateCpuOption,
        ),
        (
            "cpu = \"unsupported\", cpu = \"off\"",
            Code::DuplicateCpuOption,
        ),
        (
            "cpu = \"unsupported\", workgroup_size(8, 1, 1), cpu = \"unsupported\"",
            Code::DuplicateCpuOption,
        ),
        // A value that is not a string literal, or no value at all, is `syn`'s own failure.
        ("cpu = 1", Code::MalformedKernelAttribute),
        ("cpu", Code::MalformedKernelAttribute),
        // Other options are still unknown.
        (
            "cpu = \"unsupported\", threads(64)",
            Code::UnknownKernelOption,
        ),
    ] {
        let source =
            format!("mod bad {{ #[kernel({options})] fn run(id: SV_DispatchThreadID) {{}} }}");
        let module: syn::ItemMod = crate::diagnostics::testing::parse_str(&source).unwrap();
        let error = crate::expand::expand(module).unwrap_err();
        assert_codes(&error, &[code]);
    }
}

#[test]
fn the_cpu_option_is_checked_by_validation_too() {
    // `validate_module` calls `kernel_options`, so a bad value is reported before the emitter runs.
    let module: syn::ItemMod = crate::diagnostics::testing::parse_str(
        "mod bad { #[kernel(cpu = \"off\")] fn run(id: SV_DispatchThreadID) {} }",
    )
    .unwrap();
    assert_code(
        &validate_module(&module).unwrap_err(),
        Code::UnknownCpuValue,
    );
}

#[test]
fn the_handle_documents_the_twin_and_its_opt_out() {
    let add = expansion(VECTOR_ADD).to_string();
    assert!(
        add.contains(
            "Under `cfg(test)` of the crate that defines the kernel, or `--cfg gust_dual`, the kernel also runs on \
             `gust::cpu::CpuDevice` (its CPU twin), unless `#[kernel(cpu = \\\"unsupported\\\")]`."
        ),
        "{add}"
    );
    // The production CPU target (m5.e1) is named in the same doc.
    assert!(
        add.contains("Under `GUST_PROFILE=cpu` it runs on `gust::cpu::CpuDevice` in every build of the crate."),
        "{add}"
    );
}

#[test]
fn the_module_allows_the_unexpected_cfg_lint_for_the_dual_cfg() {
    let text = expansion(VECTOR_ADD).to_string();
    assert!(
        text.contains("# [allow (dead_code)] # [allow (unexpected_cfgs)] mod vector_add"),
        "{text}"
    );
}
