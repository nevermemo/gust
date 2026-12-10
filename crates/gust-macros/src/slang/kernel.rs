//! The kernel entry point: one `emit_kernel_in` call turns a validated module and its kernel into Slang.

use std::fmt::Write as _;

use syn::ext::IdentExt as _;

use super::arrays::{ArrayScope, FieldScope, array_field_lengths, array_lengths};
use super::calls::KEEP_USED;
use super::closures::{ClosureNamesScope, ClosureScope, closure_names};
use super::declarations::{
    emit_enum, emit_extension, emit_helper, emit_hoisted_closures, emit_interface, emit_struct,
};
use super::differentiable;
use super::helpers::{
    FRACT_HELPER, HYPOT_HELPER_TEXT, KEEP_HELPER, POW_HELPER_TEXT, REM_EUCLID_HELPER_TEXT,
    ROUND_HELPER_TEXT, SIGNUM_HELPER_TEXT, dot_overload_text, subgroup_helper_text,
};
use super::lowering::{LoweringScope, SelfScope, module_lowering};
use super::records::{EmittedKernel, LineTable};
use super::statements::emit_statements;
use super::types::{
    ParameterFlavor, emit_ident, emit_type, emit_value_type, parameter_flavor_in, typed_argument,
    wrapper_element_type,
};
use super::usage::Usage;
use super::{consts, div_table, guards, mul_table, neg_table, texture};
#[cfg(test)]
use crate::profile::GRID;
use crate::{
    diagnostics::{self, Code},
    expand::KernelOptions,
    profile::{DerivedId, KernelFacts, StageProfile},
};

/// [`emit_kernel_in`] for the `grid` profile, the entry point of the tests; the expander passes its profile.
#[cfg(test)]
pub fn emit_kernel(
    module: &syn::ItemMod,
    kernel: &syn::ItemFn,
    options: KernelOptions,
) -> syn::Result<EmittedKernel> {
    emit_kernel_in(&GRID, module, kernel, options)
}

/// Emits the Slang of one kernel of `module`, every line recorded in the kernel's own file ([`emit_kernel_files`] with
/// no shared items): a body written in one file.
pub(crate) fn emit_kernel_in(
    stage: &dyn StageProfile,
    module: &syn::ItemMod,
    kernel: &syn::ItemFn,
    options: KernelOptions,
) -> syn::Result<EmittedKernel> {
    emit_kernel_files(stage, module, kernel, options, false)
}

/// Emits the Slang of one kernel of `module`. Everything that depends on the execution shape (the stage attribute and
/// the entry signature, which parameters are the invocation and which take a binding slot, the statements before and
/// after the body, the resources the shape adds) comes from `stage`; the rest is the dialect's. `shared` says that the
/// module holds items written in another file (the shared module an importer includes, m14.g1inc): the line records
/// then name the file of each span, and `EmittedKernel::files` lists the files other than the kernel's own. Without it
/// every record is in the kernel's file, whatever the spans say.
pub(crate) fn emit_kernel_files(
    stage: &dyn StageProfile,
    module: &syn::ItemMod,
    kernel: &syn::ItemFn,
    options: KernelOptions,
    shared: bool,
) -> syn::Result<EmittedKernel> {
    // The `DebugBindingBudget` pre-check (E0762) runs inside this first emission, before the wrapper decides anything.
    let emitted = emit_kernel_with(stage, module, kernel, options, shared, true)?;
    // Defensive, and without a unit test: `count_checks` mirrors the emitter's own tests, so no source reaches this
    // branch today, and forcing it would take a production hook. It keeps the invariant if the two ever diverge.
    // The one source of "is a debug kernel" is the sites the emission found (m14.g3fault, fix round gf_h): a kernel that
    // took the debug buffer for automatic checks and found none is emitted again as a plain kernel, so it never
    // declares a buffer with no site (which would also move the split variant's launch-base binding).
    // A log site is a site too (m14.g4log): a kernel with only a `gpu_log!` has no fault site and keeps its buffer.
    if emitted.sites.is_empty()
        && emitted.log_sites.is_empty()
        && emitted.source.contains(super::debug::DEBUG_BUFFER)
    {
        return emit_kernel_with(stage, module, kernel, options, shared, false);
    }
    Ok(emitted)
}

/// [`emit_kernel_files`] with the automatic checks allowed or not.
fn emit_kernel_with(
    stage: &dyn StageProfile,
    module: &syn::ItemMod,
    kernel: &syn::ItemFn,
    options: KernelOptions,
    shared: bool,
    automatic_allowed: bool,
) -> syn::Result<EmittedKernel> {
    // A trait path call is emitted as the method call it stands for (slice m9.g1); the copy keeps the kernel's name.
    let desugared = crate::validate::traits::desugar(module)?;
    let module = desugared.as_ref().unwrap_or(module);
    let kernel = desugared
        .as_ref()
        .and_then(|copy| copy.content.as_ref())
        .and_then(|(_, items)| {
            items.iter().find_map(|item| match item {
                syn::Item::Fn(function) if function.sig.ident == kernel.sig.ident => Some(function),
                _ => None,
            })
        })
        .unwrap_or(kernel); // no trait: the caller's kernel is the module's own
    let rules = stage.binding_rules();
    let (_, items) = module.content.as_ref().expect("validated inline module");
    let lowering = module_lowering(module);
    let _scope = LoweringScope::enter(lowering);
    // The array fields of the module's structs, for `s.items.len()` in the kernel, the helpers and the methods.
    let _fields = FieldScope::enter(array_field_lengths(items));
    let _const_arrays = consts::ConstArrayScope::enter(items);
    // The Slang names of the module's closures (slice m9.c).
    let _closure_names = ClosureNamesScope::enter(closure_names(items));
    let mut output = String::new();
    let mut table =
        LineTable::new(shared.then(|| super::records::span_file(kernel.sig.ident.span())));
    writeln!(
        output,
        "// Generated by GUST from Rust syntax. Slang is the compiler backend."
    )
    .unwrap();
    writeln!(output).unwrap();

    // Slang overload resolution distinguishes Rust's boolean and bitwise `!`.
    // Forwarding `!` verbatim would silently turn integer complement into a test.
    let used = Usage::of_module(module);
    let in_kernel = Usage::of_function(kernel);
    if used.not {
        writeln!(output, "bool __gust_not(bool value) {{ return !value; }}").unwrap();
        writeln!(output, "int __gust_not(int value) {{ return ~value; }}").unwrap();
        writeln!(output, "uint __gust_not(uint value) {{ return ~value; }}\n").unwrap();
    }

    // Rust `^` and `^=` are emitted as they are (m14.xorrm): Slang 2026.22 writes a `bool ^` as `!=` in its
    // WGSL (the fix of Slang PR 14324), so no helper is needed for the `bool` case any more.

    // WGSL reads `name < .. >` as a template list, and slangc drops the parentheses around a comparison that is an
    // argument, so `f(a < b, c > d)` reaches WGSL with the same text and fails to parse. An identity call keeps
    // the `<` away from the list: the comparison sits inside its own parentheses.
    // Nothing in the source is scanned for it: `emit_list` records that it wrote a `__gust_keep(` call, and the
    // definition is inserted here, once the whole kernel is emitted, exactly when one was written.
    KEEP_USED.with(|used| used.set(false));
    let keep_at = output.len();

    // The subgroup operations that need a helper (M8, D140): overloads by operand type for the bitwise reductions, the
    // inclusive scans and the count. Only the kernel is scanned: a helper function holds none (GUST-E0745).
    output.push_str(&subgroup_helper_text(&in_kernel.subgroups));

    // Rust `Option<T>` lowers to Slang's `Optional<T>`. Generic helpers let the
    // payload type be inferred at each use instead of requiring annotations.
    if used.option {
        writeln!(
            output,
            "Optional<T> __gust_some<T>(T value) {{ return value; }}"
        )
        .unwrap();
        writeln!(
            output,
            "T __gust_unwrap_or<T>(Optional<T> value, T fallback) {{ if (value.hasValue) {{ return value.value; }} return fallback; }}\n"
        )
        .unwrap();
    }

    if used.result {
        writeln!(output, "struct __GustResult<T> {{ bool isOk; T value; }}").unwrap();
        writeln!(
            output,
            "__GustResult<T> __gust_ok<T>(T value) {{ __GustResult<T> result; result.isOk = true; result.value = value; return result; }}"
        )
        .unwrap();
        writeln!(
            output,
            "__GustResult<T> __gust_err<T>(T value) {{ __GustResult<T> result; result.isOk = false; result.value = value; return result; }}"
        )
        .unwrap();
        writeln!(
            output,
            "T __gust_unwrap_or<T>(__GustResult<T> result, T fallback) {{ if (result.isOk) {{ return result.value; }} return fallback; }}\n"
        )
        .unwrap();
    }

    // Rust `*` on a matrix is the matrix product, which Slang's `*` is not, and the macro does not know which operand
    // is a matrix. A module that names one sends every `*` and `*=` through the overloads of `__gust_mul`, one per
    // operand pair of the product table, and slangc resolves each call by the operand types.
    // A module with a `#[differentiable]` helper marks the float overloads it can differentiate (m15.adsupport): the
    // scalar rows of `__gust_div`, `__gust_mul` and `__gust_neg`, `__gust_hypot`, and `__gust_fract` with `no_diff` on
    // the `trunc`. Any other module is emitted as it always was.
    let differentiable = crate::validate::differentiable::module_has_differentiable(items);
    let mark = |text: String, name: &str| {
        if differentiable {
            differentiable::mark_scalar_float(&text, name)
        } else {
            text
        }
    };
    if lowering.mul {
        output.push_str(&mark(mul_table::overload_text(), "mul"));
    }

    // Unary `-` on a matrix is not valid WGSL in slangc's own lowering (`mat4x4<f32>(0) - m`), so a module that names
    // a matrix sends every unary `-` through the overloads of `__gust_neg` (see `neg_table`).
    if lowering.neg {
        output.push_str(&mark(neg_table::overload_text(), "neg"));
    }

    // slangc folds integer `/` and `%` and refuses a divisor that folds to zero, even in dead code (D74), so every `/`
    // and `%` with a divisor that is not a literal is a call to `__gust_div` or `__gust_rem` (see `div_table`).
    if used.div {
        output.push_str(&mark(
            div_table::module_overload_text("div", "/", div_table::DIV_ROWS),
            "div",
        ));
    }
    if used.rem {
        output.push_str(&div_table::module_overload_text(
            "rem",
            "%",
            div_table::REM_ROWS,
        ));
    }

    if used.fract {
        // `trunc` has no derivative: the whole part is held constant, so the derivative of `fract(x)` is that of `x`.
        let (marker, whole) = if differentiable {
            ("[Differentiable] ", "no_diff(trunc(x))")
        } else {
            ("", "trunc(x)")
        };
        writeln!(
            output,
            "{marker}float {FRACT_HELPER}(float x) {{ return x - {whole}; }}\n"
        )
        .unwrap();
    }

    // The helpers of `round`, `signum` and `rem_euclid` (slice m11.math2), each defined only in a module that calls it.
    // `__gust_rem_euclid` calls `__gust_rem`, which `Usage::rem` has made the module define above.
    if used.round {
        output.push_str(ROUND_HELPER_TEXT);
    }
    if used.signum {
        output.push_str(SIGNUM_HELPER_TEXT);
    }
    if used.rem_euclid {
        output.push_str(REM_EUCLID_HELPER_TEXT);
    }
    // The helpers of `hypot` and the integer `pow` (slice m11.math3), defined only in a module that calls them.
    if used.hypot {
        if differentiable {
            output.push_str("[Differentiable] ");
        }
        output.push_str(HYPOT_HELPER_TEXT);
    }
    if used.pow {
        output.push_str(POW_HELPER_TEXT);
    }

    // The integer `dot` as a sum of products (see `dot_overload_text`); `.dot` is `__gust_dot` in such a module.
    if lowering.dot {
        output.push_str(&dot_overload_text());
    }

    // The module-level constants (slice m11.g3): plain scalars, so before everything that could read one.
    consts::emit_consts(&mut output, items)?;

    // Decide first, then emit (m14.helpers1). Step 1: the kernel's parameters are read into the resource lists and the
    // invocation name, and their declarations are held in `params_text` (they are pushed to `output` where they always
    // went, after the structs and before the helpers); nothing is written to `output` here.
    let mut params_text = String::new();
    let mut binding = 0_u32;
    let mut resources = Vec::new();
    // The read-write storage buffers among them: the outputs a pixel kernel writes at its own index.
    let mut writable: Vec<String> = Vec::new();
    // The texture parameters, by emitted name, in parameter order.
    let mut textures: Vec<String> = Vec::new();
    let mut invocation = None;
    // The invocation parameter as written, for the own-index recognition of a pixel kernel's checks.
    let mut invocation_written = String::new();
    // The ids derived from the dispatch-thread id (name, whether it is the group id), in parameter order.
    let mut derived_ids: Vec<(String, bool)> = Vec::new();
    // The `Workgroup<[T; N]>` parameters (name, Slang element type, length), for the guards of the SPIR-V route.
    let mut workgroup_arrays: Vec<guards::WorkgroupArray> = Vec::new();
    for argument in &kernel.sig.inputs {
        let (rust_ident, ty) = typed_argument(argument)?;
        let rust_name = rust_ident.unraw().to_string();
        let name = emit_ident(rust_ident);
        let flavor = parameter_flavor_in(stage, ty);
        match flavor {
            ParameterFlavor::Invocation => {
                invocation = Some(name);
                invocation_written.clone_from(&rust_name);
            }
            ParameterFlavor::LocalId => derived_ids.push((name, false)),
            ParameterFlavor::GroupId => derived_ids.push((name, true)),
            ParameterFlavor::Workgroup => {
                let (element, length) = crate::validate::workgroup_array(ty)
                    .map_err(|message| diagnostics::error(Code::WorkgroupShape, ty, message))?;
                let element_type = emit_type(element)?;
                writeln!(params_text, "groupshared {element_type} {name}[{length}];").unwrap();
                workgroup_arrays.push(guards::WorkgroupArray {
                    name: name.clone(),
                    rust_name,
                    element: element_type,
                    length,
                });
            }
            // A resource the shape numbers (`gets_slot`, the rule of the descriptor and the record) is declared
            // with the next binding; one it leaves out is not declared at all.
            ParameterFlavor::StorageRead | ParameterFlavor::StorageReadWrite
                if rules.gets_slot(flavor) =>
            {
                let element = wrapper_element_type(ty)?;
                let wrapper = if flavor == ParameterFlavor::StorageRead {
                    "StructuredBuffer"
                } else {
                    "RWStructuredBuffer"
                };
                // Buffers used with atomic operations need `Atomic<T>` element types in Slang so WGSL emits
                // `array<atomic<T>>` storage.
                let element_type = if in_kernel.atomic_buffers.contains(&name) {
                    format!("Atomic<{}>", emit_type(element)?)
                } else {
                    // A buffer of arrays is `StructuredBuffer<T[N]>` (slice m9.r2a); the validator checked the length
                    // and the element before this point.
                    emit_value_type(element)?
                };
                writeln!(
                    params_text,
                    "[[vk::binding({binding}, 0)]] {wrapper}<{element_type}> {name};",
                )
                .unwrap();
                if flavor == ParameterFlavor::StorageReadWrite {
                    writable.push(name.clone());
                }
                resources.push(name);
                binding += 1;
            }
            ParameterFlavor::Uniform if rules.gets_slot(flavor) => {
                let element = wrapper_element_type(ty)?;
                writeln!(
                    params_text,
                    "[[vk::binding({binding}, 0)]] ConstantBuffer<{}> {name};",
                    emit_type(element)?
                )
                .unwrap();
                binding += 1;
            }
            // A texture or a sampler (slice mx.t3) is declared with the next binding, like a buffer. Textures are
            // remembered for the prologue that reads their size.
            ParameterFlavor::SampledTexture
            | ParameterFlavor::StorageTexture
            | ParameterFlavor::WriteTexture
            | ParameterFlavor::Sampler
                if rules.gets_slot(flavor) =>
            {
                writeln!(
                    params_text,
                    "{}",
                    texture::declaration(flavor, ty, &name, binding)?
                )
                .unwrap();
                if flavor.is_texture() {
                    textures.push(name);
                }
                binding += 1;
            }
            ParameterFlavor::StorageRead
            | ParameterFlavor::StorageReadWrite
            | ParameterFlavor::Uniform
            | ParameterFlavor::SampledTexture
            | ParameterFlavor::StorageTexture
            | ParameterFlavor::WriteTexture
            | ParameterFlavor::Sampler => {}
            ParameterFlavor::Value => {
                return Err(diagnostics::error(
                    Code::EntryPointParameter,
                    ty,
                    rules.value_refusal,
                ));
            }
        }
    }
    writeln!(params_text).unwrap();

    // Step 2: the decision, before any helper text. The debug buffer of `GUST_DEBUG=1` (m14.g3a1) is declared only for a
    // kernel with an assert, a log or an automatic check, after the kernel's own bindings; the switch off emits nothing
    // of it.
    //
    // m14.g3fault: under the switch a kernel is a debug kernel when it has a `gpu_assert!` or, unless it says
    // `debug = "off"`, a site for an automatic check (an index into a storage buffer, a division whose divisor is not a
    // literal). m14.helpers1: the divisor sites of the helpers, methods and closures the kernel can reach count too
    // (`debug::helper_sites`, a superset on purpose: when in doubt a helper is reachable), so a kernel whose only site is
    // in a helper is a debug kernel.
    //
    // A pixel kernel has no debug buffer, so it cannot be instrumented. Under the switch one with an automatic check site
    // is GUST-E0765 naming `debug = "off"`, never a silent skip (m14.e0765, D240); with the option it builds as a plain
    // kernel. The one write of its output at its own index (D120) is not a site: it is in bounds by construction, since
    // the host refuses a pixel read-write output whose length is not exactly the call's element count (D127), so there
    // is no check to skip. The exemption is decided in `debug::count_checks` (its `pixel` argument: the own index of `classify::own_index` and the read-write buffers).
    let asserts = super::debug::count_asserts(&kernel.block);
    let logs = super::debug::count_logs(&kernel.block);
    let is_compute = stage.slang_stage() == "compute";
    let debug_off = super::debug::debug_off(&kernel.attrs);
    let switch_on = super::debug::switch_on();
    let helper_sites = if switch_on && automatic_allowed && !debug_off {
        super::debug::helper_sites(items, kernel)?
    } else {
        Vec::new()
    };
    // A pixel kernel with a `gpu_assert!` keeps its refusal below (GUST-E0761; the shape classifier refuses it first).
    let pixel_under_switch =
        !is_compute && asserts == 0 && logs == 0 && automatic_allowed && !debug_off && switch_on;
    if pixel_under_switch {
        // The own index as the shape classifier recognises it (one definition, `classify::own_index`).
        let own = crate::validate::classify::own_index(kernel, &invocation_written);
        let own_checks = super::debug::count_checks(
            &kernel.block,
            &resources,
            &textures,
            Some((&own, &writable)),
        );
        if own_checks > 0 || !helper_sites.is_empty() {
            // Empty when the kernel reaches no helper site. With no check of its own the hint says the reader can hit
            // falsely, as the E0762 text does.
            let reached = helper_sites.first().map_or_else(String::new, |site| {
                let hint = if own_checks > 0 {
                    ""
                } else {
                    "; the reader of helpers counts every function whose name appears in the kernel, so a local variable named like a helper can cause this"
                };
                format!(
                    "; it also reaches a division by a value that is not a literal in `{}` (line {}){hint}",
                    site.function, site.line
                )
            });
            let what = if own_checks > 0 {
                "this kernel has an index into a storage buffer (other than the write of its output at its own index) or a division by a value that is not a literal (a float division included) to check"
            } else {
                "this kernel reaches a helper, a method or a closure with a division by a value that is not a literal (a float division included) to check"
            };
            return Err(diagnostics::error(
                Code::DebugPixelChecks,
                &kernel.sig,
                format!(
                    "`GUST_DEBUG=1` cannot instrument a pixel kernel (it has no debug buffer), and {what}{}: add \
                     `debug = \"off\"` to this kernel's `#[kernel(..)]` (it then builds as a plain kernel without \
                     automatic checks) or build without `GUST_DEBUG`",
                    reached
                ),
            ));
        }
    }
    let automatic_wanted = automatic_allowed && is_compute && !debug_off;
    let automatic = automatic_wanted
        && (super::debug::count_checks(&kernel.block, &resources, &textures, None) > 0
            || !helper_sites.is_empty());
    let wants_debug = (asserts > 0 || logs > 0 || automatic) && switch_on;
    if wants_debug {
        if !is_compute {
            // Defence only: the validator already refuses a pixel kernel's `gpu_log!` (E0723).
            return Err(if asserts > 0 || logs == 0 {
                diagnostics::error(
                    Code::GpuAssertPlace,
                    &kernel.sig,
                    "`gpu_assert!` is available in a `grid` kernel only: a pixel kernel has no debug buffer",
                )
            } else {
                diagnostics::error(
                    Code::GpuLogPlace,
                    &kernel.sig,
                    "`gpu_log!` is available in a `grid` kernel only: a pixel kernel has no debug buffer",
                )
            });
        }
        let max_storage_buffers = crate::validate::limits::max_storage_buffers();
        if resources.len() >= max_storage_buffers {
            // A kernel that is a debug kernel only through a helper site says which one, so the message does not read as
            // if the kernel's own body had something to check (m14.helpers1).
            let through_helper = if asserts == 0
                && logs == 0
                && super::debug::count_checks(&kernel.block, &resources, &textures, None) == 0
            {
                helper_sites.first().map_or_else(String::new, |site| {
                    format!(
                        " (it is a debug kernel only because it reaches a division by a value that is not a literal in \
                         `{}`, line {}; the reader of helpers counts every function whose name appears in the kernel, so \
                         a local variable named like a helper can cause this)",
                        site.function, site.line
                    )
                })
            } else {
                String::new()
            };
            let advice = if asserts > 0 || logs > 0 {
                "remove a buffer, remove the `gpu_assert!` or `gpu_log!`, or build without `GUST_DEBUG`".to_owned()
            } else if let Some(opt_out) = super::debug::generated_opt_out(&kernel.attrs) {
                // A generated kernel: the user never wrote `#[kernel(..)]`, so the text names the generator's spelling
                // (m15.dbg1a, D240).
                format!(
                    "{opt_out} (it then has no automatic checks), pass fewer buffers, or build without `GUST_DEBUG`"
                )
            } else {
                "add `debug = \"off\"` to this kernel's `#[kernel(..)]` (it then has no automatic checks), remove a \
                 buffer, or build without `GUST_DEBUG`"
                    .to_owned()
            };
            return Err(diagnostics::error(
                Code::DebugBindingBudget,
                &kernel.sig,
                format!(
                    "`GUST_DEBUG=1` adds one storage buffer to a kernel with a `gpu_assert!` or a `gpu_log!` or an index or \
                     divisor to check, and this kernel already has {} of the {max_storage_buffers} that \
                     `max_storage_buffers_per_shader_stage` allows{through_helper}: {advice}",
                    resources.len()
                ),
            ));
        }
    }
    // Step 3: helper mode opens before the first method is emitted, and only when a helper site is reachable. A debug
    // kernel with none opens no helper mode, so its text is what it was.
    let helper_mode = wants_debug && automatic_wanted && !helper_sites.is_empty();
    let helper_scope = helper_mode.then(super::debug::DebugScope::enter_helper);

    // Enums first, in source order: a function and a switch name them, and a struct cannot (GUST-E0211).
    for item in items {
        if let syn::Item::Enum(item) = item {
            emit_enum(&mut output, &mut table, item)?;
        }
    }
    for item in items {
        if let syn::Item::Struct(item) = item {
            let methods = methods_of(items, item);
            // The closures of the methods are free functions before the struct (slice m9.c); `Self` in them is the struct.
            {
                let _self_scope = SelfScope::enter(&item.ident.unraw().to_string());
                for method in &methods {
                    emit_hoisted_closures(&mut output, &mut table, &method.block)?;
                }
            }
            emit_struct(&mut output, &mut table, item, &methods)?;
        }
    }
    // The interfaces of the traits, then the extensions that conform to them (slice m9.g1): after the structs and enums
    // whose names they mention, before the helpers and the kernel that call through them.
    for item in items {
        if let syn::Item::Trait(item) = item {
            emit_interface(&mut output, &mut table, item)?;
        }
    }
    for item in items {
        if let syn::Item::Impl(block) = item
            && block.trait_.is_some()
        {
            emit_extension(&mut output, &mut table, block)?;
        }
    }

    // The kernel's parameters were read before the first method was emitted (m14.helpers1: decide first, then emit);
    // their declarations stand here, where they always stood.
    output.push_str(&params_text);

    for item in items {
        let syn::Item::Fn(function) = item else {
            continue;
        };
        // A sibling kernel is recognised by its attribute alone: its options are checked under its own profile (the
        // validator runs every kernel of the module), not under this one, which may refuse them (`workgroup_size`).
        if function.sig.ident == kernel.sig.ident
            || function
                .attrs
                .iter()
                .any(|attribute| attribute.path().is_ident("kernel"))
        {
            continue;
        }
        emit_hoisted_closures(&mut output, &mut table, &function.block)?;
        emit_helper(&mut output, &mut table, function)?;
    }
    emit_hoisted_closures(&mut output, &mut table, &kernel.block)?;

    let invocation = invocation.ok_or_else(|| {
        diagnostics::error(
            Code::EntryPointDispatchParameter,
            &kernel.sig,
            rules.missing_dispatch_emit,
        )
    })?;
    let entry_point = format!("gpu_{}_{}", module.ident, kernel.sig.ident);
    let derived_ids = derived_ids
        .into_iter()
        .map(|(name, group)| DerivedId { name, group })
        .collect::<Vec<_>>();
    let mut facts = KernelFacts {
        entry_point: &entry_point,
        workgroup_size: options.workgroup_size,
        invocation: &invocation,
        resources: &resources,
        derived_ids: &derived_ids,
        next_binding: binding,
    };
    // Step 4: the debug declarations and the scope for the kernel's own statements (the decision was made above). In helper
    // mode the scope that has been open since before the first method keeps its sites and switches to the kernel's
    // invocation and buffers; the private global is declared only then.
    let debug_scope = if wants_debug {
        output.push_str(&super::debug::declarations_for(
            facts.next_binding,
            logs > 0,
            helper_mode,
            helper_mode && differentiable,
        ));
        facts.next_binding += 1;
        if automatic_wanted && super::debug::has_texel_site(&kernel.block, &textures) {
            output.push_str(&super::debug::texel_declaration());
        }
        Some(match helper_scope {
            Some(scope) => {
                scope.to_kernel(facts.invocation, &resources, automatic_wanted);
                scope
            }
            None => super::debug::DebugScope::enter(facts.invocation, &resources, automatic_wanted),
        })
    } else {
        None
    };
    // The resources the shape declares beside the kernel's own take the next binding slots, in order.
    for extra in stage.extra_bindings(&facts) {
        output.push_str(&extra.declaration);
        writeln!(
            output,
            "[[vk::binding({}, 0)]] ConstantBuffer<{}> {};",
            facts.next_binding, extra.slang_type, extra.name
        )
        .unwrap();
        facts.next_binding += 1;
    }
    writeln!(
        output,
        "// @rust kernel: {}::{}",
        module.ident, kernel.sig.ident
    )
    .unwrap();
    writeln!(output, "[shader(\"{}\")]", stage.slang_stage()).unwrap();
    writeln!(output, "{}", stage.entry_signature(&facts)).unwrap();
    writeln!(output, "{{").unwrap();
    output.push_str(&stage.prologue(&facts));
    // The element of the invocation, for the zero-divisor checks of the helpers (m14.helpers1): one store at entry.
    if helper_mode {
        writeln!(
            output,
            "    {} = {};",
            super::debug::ELEMENT_GLOBAL,
            facts.invocation
        )
        .unwrap();
    }
    if guards::enabled() && stage.slang_stage() == "compute" {
        output.push_str(&guards::workgroup_zeroing(
            &workgroup_arrays,
            facts.invocation,
            facts.workgroup_size,
        ));
    }
    output.push_str(&texture::dimension_prologue(
        &textures,
        kernel,
        debug_scope.is_some() && automatic_wanted,
    ));
    let mut kernel_arrays = array_lengths(&kernel.sig.inputs, &kernel.block);
    // A `Workgroup<[T; N]>` parameter is an array of known length: its dynamic indices are clamped like a local array's.
    // Only with the guards on: with them off the tables, and with them every diagnostic and text, are what they were.
    for array in workgroup_arrays.iter().filter(|_| guards::enabled()) {
        kernel_arrays
            .entry(array.rust_name.clone())
            .or_insert(Some(array.length));
    }
    let _arrays = ArrayScope::enter(kernel_arrays);
    let _closures = ClosureScope::enter(&kernel.block);
    emit_statements(&mut output, &mut table, &kernel.block.stmts, 1, false)?;
    let (sites, log_sites) = debug_scope
        .map(super::debug::DebugScope::finish)
        .unwrap_or_default();
    output.push_str(&stage.epilogue(&facts));
    writeln!(output, "}}").unwrap();
    let mut records = table.records;
    let files = table.files;
    if KEEP_USED.with(std::cell::Cell::get) {
        // The definition goes where it always went, before every struct, function and kernel that may call it. It is
        // written after them, so the records of every line from there on move down by the lines it adds. The text
        // is inserted, never searched for, so its own `__gust_keep(` cannot make the check true.
        let helper = format!("bool {KEEP_HELPER}(bool value) {{ return value; }}\n\n");
        let at_line = output.as_bytes()[..keep_at]
            .iter()
            .filter(|byte| **byte == b'\n')
            .count() as u32
            + 1;
        let added = helper.matches('\n').count() as u32;
        output.insert_str(keep_at, &helper);
        for record in &mut records {
            if record.slang_start >= at_line {
                record.slang_start += added;
                record.slang_end += added;
            }
        }
    }
    Ok(EmittedKernel {
        source: output,
        lines: records,
        files,
        sites,
        log_sites,
    })
}

/// The functions of the `impl` blocks of `item`, in source order (slices m9.a1 and m9.a2): the validator accepts any
/// number of inherent blocks per struct, and a Slang struct holds its member functions.
fn methods_of<'a>(items: &'a [syn::Item], item: &syn::ItemStruct) -> Vec<&'a syn::ImplItemFn> {
    items
        .iter()
        .filter_map(|candidate| match candidate {
            syn::Item::Impl(block)
                if block.trait_.is_none()
                    && crate::validate::impl_self_name(block)
                        .is_some_and(|name| item.ident.unraw() == name) =>
            {
                Some(block)
            }
            _ => None,
        })
        .flat_map(|block| &block.items)
        .filter_map(|inner| match inner {
            syn::ImplItem::Fn(method) => Some(method),
            _ => None,
        })
        .collect()
}
