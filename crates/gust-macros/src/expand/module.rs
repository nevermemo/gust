//! The expansion of one validated module: its kernels, bodies and splits.

use super::*;

// The traced copy of a kernel's twin body, under `GUST_DEBUG=1` (m15.t1). A `#[path]` module so that
// `expand/mod.rs` stays as it is.
#[path = "trace.rs"]
mod trace;

/// One body of a kernel as the expansion built it (M8, D139): the pieces of its descriptor that differ from body to
/// body. Every body is built in every build; the descriptor of the kernel takes the selected one's.
pub(super) struct BuiltBody {
    /// The kernel the body belongs to.
    pub(super) kernel: String,
    /// The function's name.
    pub(super) function: String,
    /// Whether the build selected this body.
    pub(super) selected: bool,
    /// The variant function's name, `""` for the kernel's own body.
    pub(super) variant: String,
    pub(super) requires: CapabilitySet,
    pub(super) entry_point: String,
    pub(super) slang_source: String,
    pub(super) source_origin: TokenStream,
    /// The `.with_source_files(..)` call of a body from several Rust files, else nothing (m14.g1map).
    pub(super) source_files: TokenStream,
    pub(super) artifacts: TokenStream,
    pub(super) strict_artifact: TokenStream,
    pub(super) export_error: TokenStream,
    /// The split variant of the body (m11.g4a): `Some` for every body of a `grid` kernel built for the GPU; only the
    /// selected body's is in the descriptor.
    pub(super) split: Option<SplitBody>,
    /// The debug facts of a `GUST_DEBUG=1` kernel with a `gpu_assert!`, a `gpu_log!` or an automatic check (m14.g3a1,
    /// m14.g4log): the hidden binding, the file the sites are recorded under and the sites.
    pub(super) debug: Option<DebugFacts>,
    /// The renamed function (`__gpu_typecheck_*`), for the proof that a variant has its kernel's signature.
    pub(super) typecheck: syn::Ident,
}

/// What a debug kernel's descriptor records (m14.g3a1, m14.g4log).
pub(super) struct DebugFacts {
    /// The binding of the hidden buffer.
    pub(super) binding: u32,
    /// The file the sites are recorded under.
    pub(super) file: String,
    /// The fault sites (`gpu_assert!` and the automatic checks).
    pub(super) sites: Vec<crate::slang::debug::AssertSite>,
    /// The `gpu_log!` sites, a table of their own.
    pub(super) log_sites: Vec<crate::slang::debug::LogSite>,
    /// How to leave this kernel without automatic checks, for the texts that refuse a debug kernel (the const assert and
    /// the strict profile): the generator's spelling for a generated kernel, `#[kernel(debug = "off")]` for a written
    /// one (m15.dbg1a, D240). The kernel's `gpu_assert!` and `gpu_log!` stay checked either way.
    pub(super) opt_out: Option<String>,
    /// Whether the kernel's own `require_artifact(false)` is emitted (the selected body, not routed to the CPU, no
    /// artifact found): only then does the debug kernel emit its second strict-profile check (proxy Q15).
    pub(super) strict_check: bool,
}

/// The split variant of a body: the kernel's Slang with the hidden launch-base uniform (m11.g4a).
pub(super) struct SplitBody {
    pub(super) source: String,
    /// The key of the variant's artifacts: [`artifact::content_key`] of the body's entry point and the variant's text.
    pub(super) key: String,
    /// What `gust-artifacts/` holds under that key, as this build sees it (m11.psplit-a, D209).
    pub(super) lookup: Lookup,
    /// The `SourceOrigin` of the variant's own text, whose lines are one or two further down than the base's.
    pub(super) origin: TokenStream,
    /// The variant's own table over every file it names (m14.g1map).
    pub(super) table: Option<FileTable>,
    /// The binding of the hidden uniform: the first one after the kernel's own.
    pub(super) binding: u32,
}

/// What a kernel's expansion keeps for the end of the walk, when every body of it has been built.
pub(super) struct PendingKernel {
    pub(super) name: syn::Ident,
    pub(super) typecheck: syn::Ident,
    pub(super) visibility: syn::Visibility,
    pub(super) handle_doc: String,
    pub(super) module_name: String,
    pub(super) shape_path: TokenStream,
    pub(super) compatible_shapes: Vec<TokenStream>,
    pub(super) workgroup_size: [u32; 3],
    pub(super) parameter_descriptors: Vec<TokenStream>,
    pub(super) typed_calls: TokenStream,
    pub(super) cpu_twin: TokenStream,
    /// The twin with a log scope around its loop, for a portable body that has `gpu_log!` sites.
    pub(super) cpu_twin_logged: TokenStream,
    /// The function of the body the twin runs (`None`: the kernel has no twin).
    pub(super) portable_function: Option<String>,
    pub(super) element_assertions: TokenStream,
}

/// What a caller makes of an error found while one kernel of the module is expanded: the kernel's name and the error
/// in, the error to report out (m14.g1d). The module form of the expansion hands the instances a generic kernel made
/// through it, so that the error names the instance; the expansion itself knows nothing of generics.
pub(super) type KernelErrors<'a> = &'a dyn Fn(&str, syn::Error) -> syn::Error;

/// The hook of a module that has no instances: the error as it is.
pub(super) fn no_attribution(_kernel: &str, error: syn::Error) -> syn::Error {
    error
}

/// [`expand_validated`] for a module whose variants [`variant::lower`] has lowered, with the `plan` it made, and the
/// route the module carries (`request`, M8): a module routed to the CPU is expanded as the CPU target is, for its own
/// kernels only. An error raised while one kernel is expanded (its classification, its Slang, its descriptor, its twin
/// and its records' parameter layouts) goes through `attribution` with that kernel's name; an error of the module as a whole, or raised
/// once every kernel is walked, comes back as it is.
#[allow(clippy::too_many_arguments)]
pub(super) fn expand_validated_with(
    module: syn::ItemMod,
    environment: &Environment,
    profile: Profile,
    stage: &dyn StageProfile,
    extra: &TokenStream,
    identity: Identity,
    plan: &variant::VariantPlan,
    request: &routing::Request<'_>,
    attribution: KernelErrors<'_>,
    shared: Option<&Shared>,
    constant_buffer: &[String],
) -> syn::Result<TokenStream> {
    let mut walking: Option<String> = None;
    expand_kernels(
        module,
        environment,
        profile,
        stage,
        extra,
        identity,
        plan,
        request,
        shared,
        constant_buffer,
        &mut walking,
    )
    .map_err(|error| match &walking {
        Some(kernel) => attribution(kernel, error),
        None => error,
    })
}

/// The expansion [`expand_validated_with`] wraps. `walking` names the kernel the per-kernel walk is in, and is `None`
/// outside it, so the wrapper can tell which kernel an error came from.
#[allow(clippy::too_many_arguments)]
fn expand_kernels(
    mut module: syn::ItemMod,
    environment: &Environment,
    profile: Profile,
    stage: &dyn StageProfile,
    extra: &TokenStream,
    identity: Identity,
    plan: &variant::VariantPlan,
    request: &routing::Request<'_>,
    shared: Option<&Shared>,
    constant_buffer: &[String],
    walking: &mut Option<String>,
) -> syn::Result<TokenStream> {
    // What the classifier and the emitter read: the module with every trait path call written as the method call it
    // lowers to (slice m9.g1). The twin and the typecheck item keep the tokens as the user wrote them.
    let original_module =
        crate::validate::traits::desugar(&module)?.unwrap_or_else(|| module.clone());
    // An importer (m14.g1inc): the shared items stay in `original_module` for the Slang and the line records, and
    // leave the Rust output, which imports the shared module instead, so rustc sees them once, in their own file.
    if let Some(shared) = shared {
        let (_, items) = module.content.as_mut().expect("validated inline module");
        items.drain(..shared.count);
        let path = &shared.path;
        items.insert(0, syn::parse_quote! { use #path::*; });
    }
    let module_name = module.ident.to_string();
    let manifest_dir = environment.manifest_dir.as_deref();
    // The crate's declarations (`[package.metadata.gust]`): read in every build, a CPU build included, because the
    // declared profiles bind it too (m8.b1). A malformed table is GUST-E0753 at the module; no `Cargo.toml` (a unit
    // test's scratch crate) declares nothing and tracks nothing.
    let declarations = crate::manifest::read_dir(manifest_dir).map_err(|error| {
        diagnostics::error_at(Code::GustMetadata, module.ident.span(), error.to_string())
    })?;
    let manifest_tracking = declarations
        .as_ref()
        .map(|_| crate::manifest::tracking())
        .unwrap_or_default();
    let declarations = declarations.unwrap_or_default();
    // The module's route, resolved nearest first (D66): the profile, the tag's variable, the tag's default and its
    // ancestors', then the GPU. A module routed to the CPU is built as the CPU target is for everything below that
    // depends on the profile: the ungated impl, no artifact, no manifest check, the portable body (D137). The
    // portable floor was checked before this, whatever the route says (`expand_in_routed`).
    let route = routing::resolve(request, environment, &declarations, profile)?;
    let profile = route
        .as_ref()
        .map_or(profile, |route| route.effective(profile));
    // A tag that resolved to `cpu` (a CPU route): the module needs no artifact and no manifest check.
    let routed_cpu = route
        .as_ref()
        .is_some_and(|route| route.target == routing::Target::Cpu);
    // The module's kernels share one target: the CPU's when the effective profile is `cpu`, that is when the build is
    // the `cpu` profile (every item, tagged or not: D137's first level) or the module's tag resolved to `cpu`; else
    // the GPU's. An untagged module under `cpu` keeps its no-op `require_artifact(false)`, as it had before routing.
    let cpu_target = profile == Profile::Cpu;
    // Every declared GPU profile has a body of every kernel (E0744), and the profile of this build has one (E0750).
    let declared = variant::Declared::new(declarations.profiles.as_deref());
    declared.check(plan)?;
    let export_mode = environment.export_dir.is_some();
    // Export mode (`cargo gust build`) builds under a fixed profile and writes every body, so a kernel no body of which
    // that profile can use is not an error there: the build is never shipped (M8, D139).
    let selected = plan.select(profile, export_mode)?;
    let manifest_present = profile != Profile::Cpu && artifact::manifest_present(manifest_dir);
    let record_directory = environment.record_directory();
    // The kernel whose line carries the module's one `require_manifest` check: the first with a complete pair.
    let mut manifest_span: Option<proc_macro2::Span> = None;
    let structs: HashMap<String, &syn::ItemStruct> = original_module
        .content
        .iter()
        .flat_map(|(_, items)| items)
        .filter_map(|item| match item {
            syn::Item::Struct(item) => Some((item.ident.unraw().to_string(), item)),
            _ => None,
        })
        .collect();
    let (_, items) = module.content.as_mut().expect("validated inline module");
    // `#[differentiable]` is read by the emitter, from `original_module`; the module the twin and rustc see is the
    // helper as written without it (m15.adsupport).
    for item in items.iter_mut() {
        if let syn::Item::Fn(function) = item {
            function
                .attrs
                .retain(|attribute| !crate::validate::differentiable::is_differentiable(attribute));
        }
    }
    // The functions of the Rust side (after the strip above, before the module's other rewrites): a `#[gpu_fn]`
    // kernel's traced function copy is made from the one the twin runs, not from `original_module`, which the trait
    // desugaring has rewritten (m15.fnbody). Only under the switch.
    let rust_functions: HashMap<String, syn::ItemFn> = if crate::slang::debug::switch_on() {
        items
            .iter()
            .filter_map(|item| match item {
                syn::Item::Fn(function) => Some((function.sig.ident.to_string(), function.clone())),
                _ => None,
            })
            .collect()
    } else {
        HashMap::new()
    };
    // A `gpu_log!` in the twin is checked for width (m14.g4log): the macro_rules cannot read its format, so beside each log
    // that has arguments the module keeps a never-run call that fails to compile when a hole's width and its argument's
    // differ. The Slang reads `original_module`, which has none of it.
    {
        let mut widths = LogWidths;
        for item in items.iter_mut() {
            syn::visit_mut::VisitMut::visit_item_mut(&mut widths, item);
        }
    }
    // A struct a batch stage got from the user's derive (D279) is the user's own type: the validator and the Slang have
    // read its definition above, and the Rust side is a `use` of the type, so that the handles the user holds and the
    // kernel's element are one type (the twin and the typed call tell elements apart by type, not by layout).
    for item in items.iter_mut() {
        if let syn::Item::Struct(structure) = item
            && let Some(path) = crate::task::host_path_of(structure)
        {
            *item = syn::parse_quote!(use #path;);
        }
    }
    let mut generated = Vec::new();
    let mut descriptor_paths = Vec::new();
    // The bodies of the module's kernels, every one built, and the kernels themselves, finished once all bodies are.
    let mut bodies: Vec<BuiltBody> = Vec::new();
    let mut pending: Vec<PendingKernel> = Vec::new();

    // The structs a constant buffer reaches are `#[repr(C, align(16))]` and carry the `Std140V1` assertions (D57); the
    // validator guarantees no struct is also a storage element.
    let original_items = &original_module
        .content
        .as_ref()
        .expect("validated inline module")
        .1;
    // A `lib` module's marked structs count as reached by a uniform: the module has no kernel to reach them, and an
    // importer's `Uniform<T>` of one needs the constant-buffer layout of the Rust struct it imports (D239).
    let structs_by_name = crate::uniform::module_structs(original_items);
    let mut uniform_structs = crate::uniform::reach(stage, original_items)?.uniform;
    uniform_structs.extend(crate::uniform::close_over_fields(
        constant_buffer.iter().cloned(),
        &structs_by_name,
    ));
    for item in items.iter_mut() {
        let syn::Item::Struct(item) = item else {
            continue;
        };
        let name = item.ident.unraw().to_string();
        if uniform_structs.contains(&name) {
            item.attrs.push(syn::parse_quote!(#[repr(C, align(16))]));
        } else {
            item.attrs.push(syn::parse_quote!(#[repr(C)]));
        }
        item.attrs.push(syn::parse_quote!(#[derive(Clone, Copy)]));
        let rules = if uniform_structs.contains(&name) {
            PodRules::Std140(crate::uniform::std140_struct(
                structs_by_name[&name],
                &structs_by_name,
                0,
            ))
        } else {
            PodRules::Storage
        };
        generated.push(gpu_pod_impl(item, &rules)?);
        if crate::slang::debug::switch_on()
            && !profile.is_cpu()
            && !matches!(identity, Identity::Site { .. })
        {
            generated.push(trace::value_impl(item));
        }
    }

    // A field-less enum is `#[repr(u32)]` unless it says `repr(i32)`, and `Clone` and `Copy`; the user derives the
    // comparison (m9.e1, D157). There is no `GpuPod`: an enum is never stored (GUST-E0211).
    for item in items.iter_mut() {
        let syn::Item::Enum(item) = item else {
            continue;
        };
        if !item
            .attrs
            .iter()
            .any(|attribute| attribute.path().is_ident("repr"))
        {
            item.attrs.push(syn::parse_quote!(#[repr(u32)]));
        }
        item.attrs.push(syn::parse_quote!(#[derive(Clone, Copy)]));
        // Under `GUST_DEBUG=1` the enum prints in a trace as its variant's name (m15.t1), like the structs above.
        if crate::slang::debug::switch_on()
            && !profile.is_cpu()
            && !matches!(identity, Identity::Site { .. })
        {
            generated.push(trace::enum_impl(item));
        }
    }

    for item in items.iter_mut() {
        let syn::Item::Fn(function) = item else {
            continue;
        };
        *walking = Some(function.sig.ident.unraw().to_string());
        let Some((options, cpu, attribute_facts)) = kernel_attribute_facts(stage, function)? else {
            continue;
        };
        let original_name = function.sig.ident.clone();
        let original_name_text = original_name.to_string();
        // `ScatterMut` is the target type of a scatter stage's kernel, which a `gpu_task!` writes (`Identity::Site`); a
        // kernel of a user's module or `#[gpu_fn]` that takes it has no stage to check its stores against, whatever
        // its attributes say.
        if matches!(identity, Identity::Module)
            && function.sig.inputs.iter().any(
                |input| matches!(input, syn::FnArg::Typed(typed) if is_scatter_type(&typed.ty)),
            )
        {
            return Err(diagnostics::error_at(
                Code::BatchScatterForm,
                original_name.span(),
                format!(
                    "`ScatterMut` is the type of a scatter target of a `gpu_task!` stage, which the batch writes itself; \
                     the kernel `{original_name_text}` of a module cannot take it (use `StorageMut`)"
                ),
            ));
        }
        // A variant is built like a kernel and belongs to the kernel it names (M8, D139); `selected` says which body of
        // a kernel with several this build uses. A function the plan does not know is one portable body.
        let owner = plan.owner_of(&original_name_text);
        let body_facts = plan.body_of(&original_name_text);
        let kernel_name =
            owner.map_or_else(|| original_name_text.clone(), |owner| owner.kernel.clone());
        // The kernel's `cpu` option belongs to its portable body, which is lowered with it; the own body of a kernel
        // that requires a capability is lowered with `cpu = "unsupported"`, so a kernel of the plan reads its `cpu`
        // from the bodies, not from its own attribute (M8, D139).
        let cpu = plan
            .kernel(&original_name_text)
            .map_or(cpu, |bodies| bodies.cpu);
        let is_selected = selected
            .get(&kernel_name)
            .is_none_or(|chosen| *chosen == original_name_text);
        if owner.is_none() {
            declared.check_cpu_form(&original_name, cpu, plan.kernel(&original_name_text))?;
            if let Some(route) = &route {
                // The CPU form is the portable body's, as `declared.check_cpu_form` has it.
                let has_cpu_form = cpu != CpuTwin::Unsupported
                    && plan
                        .kernel(&original_name_text)
                        .is_none_or(|bodies| bodies.portable().is_some());
                route.check_kernel(&original_name, has_cpu_form)?;
            }
        }
        let entry_point = format!("gpu_{}_{}", module_name, original_name_text);
        let typecheck_name = format_ident!("__gpu_typecheck_{}", original_name);
        let visibility = function.vis.clone();
        let original_kernel = find_function(&original_module, &original_name_text);
        // The shapes the kernel can take (D63, plan 5.1) and the check of the pin (5.3). The descriptor lists the
        // result; the shape the kernel is built as is its pin's: a kernel pinned `pixel` that the classifier accepts is
        // built with the `pixel` profile (slice mx.p1a), every other kernel with the module's.
        let helpers = crate::validate::helper_names(&original_module);
        let classification = classify::classify(stage, &helpers, original_kernel, &attribute_facts);
        let mut stage: &dyn StageProfile = stage;
        if let Some(pin) = &attribute_facts.shape {
            classify::check_pin(original_kernel, &classification, pin)?;
            if pin.shape != classify::Shape::from_profile(stage.shape()) {
                stage = profile_of(pin.shape);
            }
        }
        let parameter_descriptors = parameter_descriptors(stage, &function.sig.inputs)?;
        let compatible_shapes: Vec<TokenStream> = classification
            .shapes
            .iter()
            .map(|shape| shape.tokens())
            .collect();
        // The workgroup size the descriptor and the record carry: what the reflection of the shape expects (D17). A
        // fragment has none; `[1, 1, 1]` stands for it, since the twin and the runtime refuse a size of 0.
        let workgroup_size = match stage.reflection() {
            ReflectionKind::Compute => options.workgroup_size,
            ReflectionKind::Fragment => stage.options().default_workgroup,
        };
        let emitted = crate::slang::emit_kernel_files(
            stage,
            &original_module,
            original_kernel,
            KernelOptions { workgroup_size },
            shared.is_some(),
        )?;
        // The shape the profile gives the kernel: the descriptor's `shape`, and the export record's when it is not
        // `grid` (mx.k).
        let shape = stage.shape();
        let shape_path = shape_tokens(shape);
        let reported = reported_file(original_kernel, environment);
        // The table over every file the body names (m14.g1map); `Some` with one file for every body today.
        let table = reported.as_deref().and_then(|reported| {
            file_table(
                reported,
                manifest_dir.and_then(Path::to_str),
                &emitted.files,
                &emitted.lines,
            )
        });
        // `source` holds the lines of the own file: by recorded path, so a shared file that records as the body's own
        // path counts as it (the table's numbering), and with no table (an unknown origin) there is none.
        let source_origin = source_origin(
            reported.as_deref(),
            manifest_dir,
            table
                .as_ref()
                .map_or(&emitted.lines[..], |table| &table.lines[..]),
        );
        let source_files = source_files_chain(table.as_ref());
        let slang_source = emitted.source;
        // The `GUST_DEBUG=1` build of a kernel with a `gpu_assert!` (m14.g3a1): its Slang declares one more buffer after
        // the kernel's own bindings, and the descriptor says so. The export record has no schema for it yet, so export
        // mode refuses it, and a debug kernel has no split variant (a launch past the device's limit is refused).
        let debug_sites = emitted.sites;
        let debug_log_sites = emitted.log_sites;
        let is_debug_kernel = !debug_sites.is_empty() || !debug_log_sites.is_empty();
        if is_debug_kernel && export_mode {
            // A kernel that has an assert or a log of its own stays a debug kernel under `debug = "off"` (the option
            // removes only the automatic checks), so the opt-out is no way out for it: the text offers removing the
            // macro instead (m15.dbg1d). The text of a kernel without one is as it was.
            let has_assert_or_log = debug_sites
                .iter()
                .any(|site| site.kind == crate::slang::debug::SiteKind::Assert)
                || !debug_log_sites.is_empty();
            let opt_out = if has_assert_or_log {
                "remove the `gpu_assert!` or `gpu_log!`".to_owned()
            } else {
                match crate::slang::debug::generated_opt_out(&function.attrs) {
                    // A generated kernel: the generator's spelling (m15.dbg1a, D240).
                    Some(spelling) => format!(
                        "{spelling}, which has no `gpu_assert!` or `gpu_log!` of its own, to leave it without automatic checks"
                    ),
                    None => {
                        "add `debug = \"off\"` to a kernel that has no `gpu_assert!` or `gpu_log!`"
                            .to_owned()
                    }
                }
            };
            return Err(diagnostics::error(
                Code::DebugWithExport,
                &function.sig,
                format!(
                    "`GUST_DEBUG=1` and `GUST_EXPORT_DIR` together: the export record has no layout for the hidden debug \
                     buffer yet, so a kernel with a `gpu_assert!` or a `gpu_log!`, or with an index or a divisor that \
                     `GUST_DEBUG=1` checks, cannot be exported: build without `GUST_DEBUG` to export (or {opt_out})"
                ),
            ));
        }
        let debug_binding = if !is_debug_kernel {
            None
        } else {
            let facts = parameter_facts(stage, &function.sig.inputs)?;
            let binding = u32::try_from(facts.iter().filter(|fact| fact.binding.is_some()).count())
                .expect("a kernel has fewer than 2^32 parameters");
            let declared = format!(
                "[[vk::binding({binding}, 0)]] RWStructuredBuffer<Atomic<uint>> __gust_debug;"
            );
            assert!(
                slang_source.contains(&declared),
                "internal error: the debug buffer's binding differs from the descriptor's"
            );
            Some(binding)
        };
        // The artifact pair of a key as this build sees it: a CPU build looks at no artifact: nothing is embedded and
        // nothing is tracked. Nor does a build look at the artifact of a body it does not use: only the selected body is
        // in the crate (M8, D139). Export mode is how `cargo gust build` writes the missing half, and it expands this
        // crate to do so: a half pair must not stop that expansion, so it counts as absent there (and only there).
        let find_artifact = |key: &str| match artifact::lookup(manifest_dir, key) {
            _ if profile == Profile::Cpu || !is_selected => Lookup::Absent,
            Lookup::Incomplete { .. } if export_mode => Lookup::Absent,
            other => other,
        };
        // The split variant of a body of a `grid` kernel built for the GPU (m11.g4a): the same Slang with one hidden
        // uniform. In export mode every such body has one, selected or not, so that its record is written and a later
        // build that selects another body finds the split artifact of that one (m11.psplit-a, D209); outside export
        // mode only the selected body emits one. Only the selected body's is embedded. It has a key of its own, from
        // its own text, and the pair under that key is its artifact.
        let split = if !cpu_target
            && shape == Shape::Grid
            && debug_binding.is_none()
            && (is_selected || export_mode)
        {
            let facts = parameter_facts(stage, &function.sig.inputs)?;
            let binding = u32::try_from(facts.iter().filter(|fact| fact.binding.is_some()).count())
                .expect("a kernel has fewer than 2^32 parameters");
            let variant = crate::slang::emit_kernel_files(
                &GRID_SPLIT,
                &original_module,
                original_kernel,
                KernelOptions { workgroup_size },
                shared.is_some(),
            )?;
            // The binding the descriptor names is the one the emitter wrote: a mismatch would be a variant the
            // runtime's reflection check refuses at run time, so it is a build error here (an internal one: no
            // user input can make the two differ).
            let declared = format!(
                "[[vk::binding({binding}, 0)]] ConstantBuffer<__GustLaunchBase> __gust_launch_base;"
            );
            assert!(
                variant.source.contains(&declared),
                "internal error: the split variant's binding differs from the descriptor's"
            );
            let key = artifact::content_key(&entry_point, &variant.source);
            let lookup = find_artifact(&key);
            let split_table = reported.as_deref().and_then(|reported| {
                file_table(
                    reported,
                    manifest_dir.and_then(Path::to_str),
                    &variant.files,
                    &variant.lines,
                )
            });
            Some(SplitBody {
                origin: self::source_origin(
                    reported.as_deref(),
                    manifest_dir,
                    split_table
                        .as_ref()
                        .map_or(&variant.lines[..], |table| &table.lines[..]),
                ),
                table: split_table,
                key,
                lookup,
                source: variant.source,
                binding,
            })
        } else {
            None
        };
        // The key hashes the clean text, so it is computed here: the Slang text is final, and the CPU twin (below)
        // never reaches it.
        let key = artifact::content_key(&entry_point, &slang_source);
        let lookup = find_artifact(&key);
        let artifacts = artifact::artifact_tokens(&key, &lookup);
        // A kernel routed to the CPU has no artifact to require, in a strict profile (`native`, `web`) too: it is a CPU
        // body in a GPU build (D137).
        let mut strict_artifact = if is_selected && !routed_cpu {
            artifact_check_items(&lookup, original_name.span())
        } else {
            TokenStream::new()
        };
        // The split's artifact is never required: without it the launch keeps its `DeviceLimit` refusal (D208). A half
        // pair is the same error as a body's, and in export mode it counted as absent above.
        if is_selected
            && !routed_cpu
            && let Some(split) = &split
            && matches!(split.lookup, Lookup::Incomplete { .. })
        {
            strict_artifact.extend(artifact_check_items(&split.lookup, original_name.span()));
        }
        if lookup == Lookup::Present && manifest_span.is_none() {
            manifest_span = Some(original_name.span());
        }
        // The second compile-time check of a debug kernel in a strict profile (m15.dbg1a, proxy Q15) is emitted only
        // where the kernel's own `require_artifact(false)` is: the body is the selected one, the kernel is not routed to
        // the CPU, and its lookup found no artifact. So it fails only where `require_artifact` already fails.
        // A half artifact pair (`Lookup::Incomplete`) gets the artifact error and no opt-out text on purpose: that build
        // already fails, and Q15 forbids this check from failing anywhere else. Do not widen the condition.
        let strict_check = is_selected && !routed_cpu && lookup == Lookup::Absent;
        let export_error = match &record_directory {
            Ok(None) => TokenStream::new(),
            Ok(Some(directory)) => {
                let parameters =
                    parameter_records(stage, &function.sig.inputs, &structs, &structs_by_name)?;
                // The file and the lines come from the one table the descriptor's `source` is made from, so the record
                // and the descriptor cannot disagree (N1): no table, no file and no lines.
                let file = table.as_ref().map(|table| table.files[0].as_str());
                // Schema 4 for a body that needs a capability or is a variant: the record names the kernel it
                // belongs to and, by `variant`, which of its bodies it is (M8, D139).
                let requires_names = body_facts.map_or_else(Vec::new, |body| body.requires.names());
                let variant_record = body_facts
                    .filter(|body| !body.requires.is_empty() || !body.variant.is_empty())
                    .map(|body| artifact::VariantRecord {
                        requires: &requires_names,
                        variant: body.variant,
                    });
                // A stage of a batch carries what it does to each buffer (schema 6); the split variant copies it.
                // Only a kernel the macro generated (a `gpu_task!` or `par_for!` site) is read: a `__gust_reach` doc on a
                // kernel of a user's `#[gpu_module]` is ignored (and stripped like the generated ones).
                let reach = if matches!(identity, Identity::Site { .. }) {
                    crate::fusion::reach_of(&function.attrs)
                } else {
                    None
                };
                // A body from several files writes the whole table and the file list (schema 7); every other body
                // writes the lines it always did.
                let multi = table.as_ref().filter(|table| table.files.len() > 1);
                let record = artifact::KernelRecord {
                    key: &key,
                    module: &module_name,
                    name: &kernel_name,
                    entry_point: &entry_point,
                    workgroup_size,
                    parameters: &parameters,
                    file: file.unwrap_or_default(),
                    // The table's lines (renumbered, files with no safe path dropped), so the record's own-file lines
                    // are the descriptor's `source`.
                    lines: table
                        .as_ref()
                        .map_or(&[][..], |table| table.lines.as_slice()),
                    files: multi.map_or(&[][..], |table| table.files.as_slice()),
                    shape: record_shape(shape),
                    variant: variant_record,
                    split_of: None,
                    reach: reach.as_deref(),
                };
                let write = |record: &artifact::KernelRecord<'_>, slang: &str| match identity {
                    Identity::Module => {
                        artifact::write_records(directory, record.key, slang, &record.json())
                    }
                    // A `par_for!` call: the record carries no origin (equal bodies write equal bytes) and the
                    // call's own file and line table go to its sidecar (R1.1 M5).
                    Identity::Site { call_line } => {
                        let site = artifact::SiteRecord {
                            key: record.key,
                            file: record.file,
                            lines: record.lines,
                        };
                        artifact::write_site_records(
                            directory,
                            record.key,
                            slang,
                            &record.json_without_source(),
                            &artifact::site_file_name(record.key, record.file, call_line),
                            &site.json(),
                        )
                    }
                };
                let mut written = write(&record, &slang_source);
                // The split of the body is a record of its own (schema 5, m11.psplit-a): the body's parameters and the
                // hidden uniform, the split's key and text, the body's `requires` and `variant`.
                if let (Ok(()), Some(split)) = (&written, &split) {
                    let mut split_parameters = parameters.clone();
                    split_parameters.push(artifact::launch_base_parameter(split.binding));
                    let split_file = split.table.as_ref().map(|table| table.files[0].as_str());
                    let split_multi = split.table.as_ref().filter(|table| table.files.len() > 1);
                    let split_record = artifact::KernelRecord {
                        key: &split.key,
                        parameters: &split_parameters,
                        file: split_file.unwrap_or_default(),
                        lines: split
                            .table
                            .as_ref()
                            .map_or(&[][..], |table| table.lines.as_slice()),
                        files: split_multi.map_or(&[][..], |table| table.files.as_slice()),
                        // A schema 5 record always names the body's `requires` and `variant`: none, for a plain body.
                        variant: Some(variant_record.unwrap_or(artifact::VariantRecord {
                            requires: &[],
                            variant: "",
                        })),
                        split_of: Some(&key),
                        ..record
                    };
                    written = write(&split_record, &split.source);
                }
                match written {
                    Ok(()) => TokenStream::new(),
                    Err(message) => artifact::error_item(
                        Code::ExportWriteFailed,
                        original_name.span(),
                        &message,
                    ),
                }
            }
            Err(message) => {
                artifact::error_item(Code::ExportPackageName, original_name.span(), message)
            }
        };
        bodies.push(BuiltBody {
            kernel: kernel_name,
            function: original_name_text.clone(),
            selected: is_selected,
            variant: body_facts.map_or_else(String::new, |body| body.variant.to_owned()),
            requires: body_facts.map_or(CapabilitySet::EMPTY, |body| body.requires),
            entry_point,
            slang_source,
            source_origin,
            source_files,
            artifacts,
            strict_artifact,
            export_error,
            split,
            debug: debug_binding.map(|binding| {
                let recorded = reported
                    .as_deref()
                    .map(|reported| {
                        origin::recorded_path(reported, manifest_dir.and_then(Path::to_str))
                    })
                    .unwrap_or_default();
                // A site in another file than the kernel's (a helper of a shared `lib` module, m14.helpers1) is
                // named by that file in the same recorded form; a site in the kernel's own file keeps `None` and
                // takes `recorded`.
                let mut debug_sites = debug_sites;
                for site in &mut debug_sites {
                    site.file = site_file_record(
                        site.file.take(),
                        reported.as_deref(),
                        &recorded,
                        manifest_dir.and_then(Path::to_str),
                    );
                }
                // A kernel with a `gpu_assert!` or a `gpu_log!` stays a debug kernel under `debug = "off"`, so the
                // opt-out is no way out for it and the texts leave it out (as GUST-E0762 and GUST-E0763 do).
                let has_assert_or_log = debug_sites
                    .iter()
                    .any(|site| site.kind == crate::slang::debug::SiteKind::Assert)
                    || !debug_log_sites.is_empty();
                let opt_out = (!has_assert_or_log).then(|| {
                    crate::slang::debug::generated_opt_out(&function.attrs).unwrap_or_else(|| {
                        "add `debug = \"off\"` to this kernel's `#[kernel(..)]`".to_owned()
                    })
                });
                DebugFacts {
                    binding,
                    file: recorded,
                    sites: debug_sites,
                    log_sites: debug_log_sites,
                    opt_out,
                    strict_check,
                }
            }),
            typecheck: typecheck_name.clone(),
        });
        if owner.is_some() {
            // A variant has no handle, descriptor, typed call or CPU twin of its own: they are its kernel's.
            retire_kernel(function, typecheck_name);
            continue;
        }
        let (handle_doc, typed_calls) =
            typed_call_items(stage, &original_name, &function.sig.inputs)?;
        let element_assertions =
            element_layout_assertions(stage, &original_name, &function.sig.inputs)?;
        // The twin and the `cpu` form are the portable body's, whichever body the build selects (M8, D139): the body
        // whose set is empty, which is the kernel's own or its empty-set variant (GUST-E0743 makes it unique). A kernel
        // none of whose bodies is portable has no CPU form and no twin.
        let portable = match plan.kernel(&original_name_text) {
            None => Some(original_name_text.clone()),
            Some(bodies) => bodies
                .portable()
                .map(|index| bodies.function(index).to_owned()),
        };
        // The traced copy of the twin body (m15.t1): only under `GUST_DEBUG=1`, only where `capture` replays a
        // twin (not the `cpu` profile), and only when the portable body is this function (a variant's body is not
        // traced yet). A kernel with a texture or a sampler is traced too (m15.texcap, T7): `capture` copies its
        // textures and records its samplers. With the switch off nothing below runs.
        let traced = (crate::slang::debug::switch_on()
            && !profile.is_cpu()
            && cpu != CpuTwin::Unsupported
            && portable.as_deref() == Some(original_name_text.as_str())
            // A generated kernel (`par_for!`, `gpu_task!`, `gpu_batch!`) has its `capture` in a module the user
            // cannot name, so it has nothing to trace (D407). A `#[gpu_fn]` kernel is the exception
            // (m15.gentrace): its module is the function's own, so `capture` is reachable and the kernel is traced
            // like a written one.
            && crate::slang::debug::generated_form(&function.attrs)
                .is_none_or(|form| form == "#[gpu_fn]")
            && !matches!(identity, Identity::Site { .. })
            && function.sig.inputs.iter().all(|input| match input {
                syn::FnArg::Typed(input) => !matches!(
                    parameter_flavor_in(stage, &input.ty),
                    ParameterFlavor::Workgroup | ParameterFlavor::Value
                ),
                syn::FnArg::Receiver(_) => false,
            }))
        .then(|| {
            let name = format_ident!("__gust_trace_{}", original_name);
            let recorded = reported
                .as_deref()
                .map(|reported| {
                    origin::recorded_path(reported, manifest_dir.and_then(Path::to_str))
                })
                .unwrap_or_default();
            // A `#[gpu_fn]` kernel calls the user's function, which has a traced copy too (m15.fnbody, D409).
            let helper = (crate::slang::debug::generated_form(&function.attrs).as_deref()
                == Some("#[gpu_fn]"))
            .then(|| trace::gpu_fn_callee(function))
            .flatten()
            .and_then(|callee| rust_functions.get(&callee.to_string()));
            generated.push(match helper {
                Some(helper) => trace::traced_gpu_fn(function, helper, name.clone(), &recorded),
                None => trace::traced_copy(function, name.clone(), &recorded),
            });
            name
        });
        // Whether the twin opens a log scope is the portable body's fact, which may be a variant function later in the
        // source (m14.g4log, step 2d): both forms of the twin are built here and the end of the walk keeps the one the
        // portable body's log sites call for.
        let twin_of = |logs: bool| -> syn::Result<TokenStream> {
            match &portable {
                Some(portable) => {
                    let portable = syn::Ident::new(portable, original_name.span());
                    cpu_twin_items(
                        stage,
                        &original_name,
                        &format_ident!("__gpu_typecheck_{}", portable),
                        &function.sig.inputs,
                        workgroup_size,
                        cpu,
                        profile,
                        &scatter_stage_of(&function.attrs),
                        logs,
                        traced.as_ref(),
                    )
                }
                // No twin, but a call can still be captured: `capture` says so (`NoTwin`).
                None => {
                    capture::no_twin_items(stage, &original_name, &function.sig.inputs, profile)
                }
            }
        };
        let cpu_twin = twin_of(false)?;
        let cpu_twin_logged = twin_of(true)?;
        retire_kernel(function, typecheck_name.clone());
        pending.push(PendingKernel {
            name: original_name,
            typecheck: typecheck_name,
            visibility,
            handle_doc,
            module_name: module_name.clone(),
            shape_path,
            compatible_shapes,
            workgroup_size,
            parameter_descriptors,
            typed_calls,
            cpu_twin,
            cpu_twin_logged,
            portable_function: portable,
            element_assertions,
        });
    }
    *walking = None;

    // Every body is built; each kernel now takes the body this build selected. A kernel built for the GPU carries the
    // marker the GPU runtime bounds its typed entry points on; one routed to the CPU does not, so `HeadlessDevice`
    // refuses it at the call site (D137).
    let target_path = if cpu_target {
        quote!(::gust::target::Target::Cpu)
    } else {
        quote!(::gust::target::Target::Gpu)
    };
    for kernel in pending {
        let PendingKernel {
            name,
            typecheck,
            visibility,
            handle_doc,
            module_name,
            shape_path,
            compatible_shapes,
            workgroup_size: [x, y, z],
            parameter_descriptors,
            typed_calls,
            cpu_twin,
            cpu_twin_logged,
            portable_function,
            element_assertions,
        } = kernel;
        let kernel_text = name.to_string();
        let of_kernel = || bodies.iter().filter(|body| body.kernel == kernel_text);
        // The twin runs the portable body, so its log table is that body's, not the selected body's (which a variant
        // may be): the scope numbers and finds the sites the twin's own `gpu_log!` calls are. With the portable body
        // selected the table is the descriptor's. Log sites exist only in a `GUST_DEBUG=1` build.
        let twin_log_sites = portable_function
            .as_deref()
            .and_then(|portable| of_kernel().find(|body| body.function == portable))
            .and_then(|body| body.debug.as_ref())
            .filter(|facts| !facts.log_sites.is_empty());
        let (cpu_twin, twin_logs_item) = match twin_log_sites {
            Some(facts) => {
                let table = format_ident!("__GUST_TWIN_LOGS_{}", name);
                let recorded = &facts.file;
                let entries = facts.log_sites.iter().enumerate().map(|(id, site)| {
                    let id = id as u32;
                    let (line, column, format) = (site.line, site.column, &site.format);
                    quote! {
                        ::gust::debug::DebugLogSite::__new(#id, #recorded, #line, #column, #format)
                    }
                });
                (
                    cpu_twin_logged,
                    quote! {
                        #[doc(hidden)]
                        #[allow(non_upper_case_globals, dead_code)]
                        const #table: &[::gust::debug::DebugLogSite] = &[#(#entries),*];
                    },
                )
            }
            None => (cpu_twin, TokenStream::new()),
        };
        let body = of_kernel()
            .find(|body| body.selected)
            .expect("each kernel has a selected body");
        let BuiltBody {
            variant,
            entry_point,
            slang_source,
            source_origin,
            source_files,
            artifacts,
            strict_artifact,
            ..
        } = body;
        let requires = body.requires.tokens();
        // What the plan chose is the one thing the descriptor says of the others; their errors are theirs.
        let export_errors: Vec<&TokenStream> = of_kernel().map(|body| &body.export_error).collect();
        // One signature for every body: the token rule of `variant::lower` says it, and rustc proves it here, by
        // making the two functions the elements of one array, which is a type error unless their fn-item types coerce
        // to one fn pointer type (a mismatch is E0308 at the variant).
        let signature_proofs: Vec<TokenStream> = of_kernel()
            .filter(|other| other.function != kernel_text)
            .map(|other| {
                let other = &other.typecheck;
                quote_spanned! {other.span()=>
                    const _: () = {
                        let _ = [#typecheck, #other];
                    };
                }
            })
            .collect();

        descriptor_paths.push(name.clone());
        let gpu_marker = if cpu_target {
            TokenStream::new()
        } else {
            quote!(impl ::gust::target::GpuKernel for #name {})
        };
        // The kernel's target as a type, for `gust::routed::RoutedDevice` (m9.h1): the side the marker above implies.
        let routed_side = if cpu_target {
            quote!(::gust::routed::OnCpu)
        } else {
            quote!(::gust::routed::OnGpu)
        };
        // The split variant's descriptor (m11.g4a): an ordinary descriptor of its own, whose parameters are the
        // kernel's and the hidden launch-base uniform. It is a constant of its own so that the kernel's descriptor can
        // borrow it for `'static`; a kernel without a variant says `None`.
        // The kernel's parameters are written once, as a constant of their own, and both descriptors take them from it:
        // what a parameter's type has to satisfy (`GpuPod`) is then checked, and reported, once.
        let split_ident = format_ident!("__GUST_SPLIT_{}", name);
        let params_ident = format_ident!("__GUST_PARAMS_{}", name);
        let parameter_count = parameter_descriptors.len();
        let parameter_indices: Vec<syn::Index> =
            (0..parameter_count).map(syn::Index::from).collect();
        let params_item = quote! {
            #[doc(hidden)]
            #[allow(non_upper_case_globals)]
            const #params_ident: [::gust::ParameterDescriptor; #parameter_count] =
                [#(#parameter_descriptors),*];
        };
        let (split_item, split_field) = match &body.split {
            Some(split) => {
                let SplitBody {
                    source,
                    origin,
                    binding,
                    key: split_key,
                    lookup: split_lookup,
                    table: split_table,
                    ..
                } = split;
                let split_files = source_files_chain(split_table.as_ref());
                // The variant's own artifact pair when the crate holds it, else none: a host compiles the variant at
                // run time, or refuses the launch (D208, D209).
                let split_artifacts = artifact::artifact_tokens(split_key, split_lookup);
                let split_value = quote! {
                    ::gust::__gust_descriptor! {
                        module: #module_name,
                        name: stringify!(#name),
                        entry_point: #entry_point,
                        shape: #shape_path,
                        compatible_shapes: &[#(#compatible_shapes),*],
                        workgroup_size: [#x, #y, #z],
                        parameters: &[
                            #(#params_ident[#parameter_indices],)*
                            ::gust::KernelDescriptor::__gust_launch_base_parameter(#binding)
                        ],
                        slang_source: #source,
                        source: #origin,
                        artifacts: #split_artifacts,
                        variant: #variant,
                        requires: &[#(#requires),*],
                        target: #target_path,
                        split: ::core::option::Option::None,
                    }
                };
                let split_value = if split_files.is_empty() {
                    split_value
                } else {
                    quote!((#split_value) #split_files)
                };
                let item = quote! {
                    #[doc(hidden)]
                    #[allow(non_upper_case_globals)]
                    const #split_ident: ::gust::KernelDescriptor = #split_value;
                };
                (item, quote!(::core::option::Option::Some(&#split_ident)))
            }
            None => (TokenStream::new(), quote!(::core::option::Option::None)),
        };
        // The debug facts of a `GUST_DEBUG=1` kernel (m14.g3a1): the hidden parameter ends the descriptor's parameters,
        // and a constant of its own holds the binding and the assert sites for the descriptor to borrow.
        let debug_ident = format_ident!("__GUST_DEBUG_{}", name);
        let (debug_item, parameters_tokens, debug_chain) = match &body.debug {
            Some(DebugFacts {
                binding,
                file: recorded,
                sites: debug_sites,
                log_sites,
                opt_out,
                strict_check,
            }) => {
                // The log sites are a table of their own, in a second constant, only for a kernel that has some: a
                // kernel without a `gpu_log!` expands to the tokens it always did (m14.g4log).
                let log_ident = format_ident!("__GUST_LOGS_{}", name);
                let way_out = opt_out.as_ref().map_or_else(String::new, |opt_out| {
                    format!("{opt_out} (it then has no automatic checks), ")
                });
                let debug_assertions_text = format!(
                    "GUST_DEBUG=1 builds a debug kernel (a kernel with a gpu_assert!, a gpu_log! or an index or divisor to \
                     check) and needs debug assertions: build with a profile that has debug-assertions = true, {way_out}or \
                     unset GUST_DEBUG"
                );
                let strict_text = format!(
                    "a debug kernel (built with GUST_DEBUG=1) has no precompiled artifact, so a strict profile (GUST_PROFILE \
                     native or web) cannot build it: {way_out}build with GUST_PROFILE=dev, or unset GUST_DEBUG"
                );
                let strict_assert = if *strict_check {
                    quote! {
                        const _: () = ::core::assert!(
                            !::gust::profile::STRICT,
                            #strict_text
                        );
                    }
                } else {
                    TokenStream::new()
                };
                let log_entries = log_sites.iter().enumerate().map(|(id, site)| {
                    let id = id as u32;
                    let (line, column, format) = (site.line, site.column, &site.format);
                    quote! {
                        ::gust::debug::DebugLogSite::__new(#id, #recorded, #line, #column, #format)
                    }
                });
                let log_item = if log_sites.is_empty() {
                    TokenStream::new()
                } else {
                    quote! {
                        #[doc(hidden)]
                        #[allow(non_upper_case_globals)]
                        const #log_ident: &[::gust::debug::DebugLogSite] = &[#(#log_entries),*];
                    }
                };
                let log_chain = if log_sites.is_empty() {
                    TokenStream::new()
                } else {
                    quote!(.with_debug_logs(#log_ident))
                };
                let sites = debug_sites.iter().enumerate().map(|(id, site)| {
                    let id = id as u32;
                    let (line, column, text) = (site.line, site.column, &site.text);
                    let site_file = site.file.as_ref().unwrap_or(recorded);
                    quote! {
                        ::gust::debug::DebugSite {
                            id: #id,
                            file: #site_file,
                            line: #line,
                            column: #column,
                            text: #text,
                        }
                    }
                });
                (
                    quote! {
                        #[doc(hidden)]
                        #[allow(non_upper_case_globals)]
                        const #debug_ident: ::gust::debug::DebugInfo = ::gust::debug::DebugInfo {
                            binding: #binding,
                            sites: &[#(#sites),*],
                        };
                        #log_item
                        // `GUST_DEBUG=1` is a debug build's switch: the buffer's checks and the host's reading of it
                        // belong to `debug_assertions`, so a build without them refuses it (design 3.3).
                        //
                        // m15.dbg1a (ruling Q14, D240): the texts name the way out. A debug kernel has no precompiled
                        // artifact (its key is its own, and export mode refuses it: GUST-E0763), so a strict profile
                        // refuses it too, and says so beside the artifact check's own text.
                        const _: () = ::core::assert!(
                            ::core::cfg!(debug_assertions),
                            #debug_assertions_text
                        );
                        #strict_assert
                    },
                    quote! {
                        &[
                            #(#params_ident[#parameter_indices],)*
                            ::gust::KernelDescriptor::__gust_debug_parameter(#binding)
                        ]
                    },
                    quote!(.with_debug(::core::option::Option::Some(&#debug_ident)) #log_chain),
                )
            }
            None => (
                TokenStream::new(),
                quote!(&#params_ident),
                TokenStream::new(),
            ),
        };
        // `KernelDescriptor` is `#[non_exhaustive]`, so the expansion cannot write a literal; the hidden macro takes the
        // same named fields and builds the descriptor (see its documentation).
        let descriptor_value = quote! {
            ::gust::__gust_descriptor! {
                module: #module_name,
                name: stringify!(#name),
                entry_point: #entry_point,
                shape: #shape_path,
                compatible_shapes: &[#(#compatible_shapes),*],
                workgroup_size: [#x, #y, #z],
                parameters: #parameters_tokens,
                slang_source: #slang_source,
                source: #source_origin,
                artifacts: #artifacts,
                // The selected body: `""` and no capability for the portable one. The target is the module's
                // route (m8.r1): the CPU for a CPU-routed module and for the `cpu` profile, else the GPU.
                variant: #variant,
                requires: &[#(#requires),*],
                target: #target_path,
                split: #split_field,
            }
        };
        let descriptor_value = if debug_chain.is_empty() {
            descriptor_value
        } else {
            quote!((#descriptor_value) #debug_chain)
        };
        let descriptor_value = if source_files.is_empty() {
            descriptor_value
        } else {
            quote!((#descriptor_value) #source_files)
        };
        generated.push(quote! {
            #params_item

            #split_item

            #debug_item

            #[doc = #handle_doc]
            #[allow(non_camel_case_types)]
            #visibility struct #name;

            impl #name {
                /// The descriptor of this kernel.
                pub const DESCRIPTOR: ::gust::KernelDescriptor =
                    <Self as ::gust::Kernel>::DESCRIPTOR;
            }

            impl ::gust::Kernel for #name {
                const DESCRIPTOR: ::gust::KernelDescriptor = #descriptor_value;
            }

            #gpu_marker

            impl ::gust::routed::Routed for #name {
                type Side = #routed_side;
            }

            #typed_calls

            #strict_artifact

            #(#export_errors)*

            #(#signature_proofs)*

            #twin_logs_item

            #cpu_twin

            #element_assertions
        });
    }

    items.insert(0, syn::parse_quote! { use ::gust::prelude::*; });
    // The route variable of a routed module is read the way `GUST_PROFILE` is, so that cargo re-expands the module when
    // it changes; an untagged module reads none (its expansion text is what it was before routing).
    // It also reads `GUST_ROUTED_PROFILE` and, when `cargo gust` set it, checks it against the profile `gust` was built
    // for (`Resolved::guard`).
    let tracked_environment = {
        let base = tracked_environment();
        let routes = route
            .as_ref()
            .map(routing::Resolved::tracking)
            .unwrap_or_default();
        let routed = (request.variables)(routing::ROUTED_PROFILE_VARIABLE);
        let guard = route
            .as_ref()
            .map(|route| route.guard(routed.as_deref()))
            .unwrap_or_default();
        quote!(#base #routes #guard)
    };
    let manifest_include = artifact::manifest_tokens(manifest_present);
    // One check per module, not per kernel: the manifest is a property of the crate, so N kernels with a pair and no
    // manifest are one cause and one error, spanned at the first kernel of them.
    let manifest_check = manifest_span
        .map(|span| require_manifest_item(manifest_present, span))
        .unwrap_or_default();
    let module_ident = &module.ident;
    let module_vis = &module.vis;
    let module_attrs = &module.attrs;
    let content = &module.content.as_ref().expect("inline module").1;
    Ok(quote! {
        #(#module_attrs)*
        #[allow(dead_code)]
        #[allow(unexpected_cfgs)]
        #module_vis mod #module_ident {
            #(#content)*
            #(#generated)*

            #extra

            #tracked_environment

            #manifest_tracking

            #manifest_include

            #manifest_check

            /// The descriptors of the kernels of this module.
            pub const MODULE_DESCRIPTOR: ::gust::ModuleDescriptor =
                ::gust::ModuleDescriptor::new(
                    #module_name,
                    &[#(#descriptor_paths::DESCRIPTOR),*],
                );
        }
    })
}

/// The kernel function as the module keeps it once it is expanded: a private type-checking shadow, so that a callable
/// host function is never offered, and no `#[kernel]` for rustc to ask about.
pub(super) fn retire_kernel(function: &mut syn::ItemFn, typecheck: syn::Ident) {
    function.attrs.retain(|attribute| {
        !attribute.path().is_ident("kernel")
            && !crate::fusion::is_reach_marker(attribute)
            && !crate::slang::debug::is_generated_marker(attribute)
    });
    function.sig.ident = typecheck;
    function.vis = syn::Visibility::Inherited;
}

/// The profile that builds a kernel pinned to `shape`.
pub(super) fn profile_of(shape: classify::Shape) -> &'static dyn StageProfile {
    match shape {
        classify::Shape::Grid => &GRID,
        classify::Shape::Pixel => &PIXEL,
    }
}

/// The path of `gust::Shape` for the descriptor of a kernel of `shape`.
pub(super) fn shape_tokens(shape: Shape) -> TokenStream {
    match shape {
        Shape::Grid => quote!(::gust::Shape::Grid),
        Shape::Pixel => quote!(::gust::Shape::Pixel),
    }
}

/// The shape's name in the export record, or `None` for `grid`: only a kernel of another shape has a `shape` key and
/// so a schema 3 record (D89); a `grid` kernel's record stays what it was, byte for byte.
pub(super) fn record_shape(shape: Shape) -> Option<&'static str> {
    match shape {
        Shape::Grid => None,
        Shape::Pixel => Some("pixel"),
    }
}

/// Adds, after each `gpu_log!` statement of a block, one never-run width check per argument (m14.g4log):
/// `if false { ::gust::debug::__log_lanes::<N, _>(&(argument)); }`, where `N` is the width of the argument's hole. The
/// call needs `argument: LogLanes<N>`, so `{u2}` given a scalar or `{u}` given a vector is a type error at the argument.
/// A block without a `gpu_log!` is left as it was, token for token.
struct LogWidths;

impl syn::visit_mut::VisitMut for LogWidths {
    fn visit_block_mut(&mut self, block: &mut syn::Block) {
        syn::visit_mut::visit_block_mut(self, block);
        let has_log = |statement: &syn::Stmt| matches!(statement, syn::Stmt::Macro(item) if crate::slang::debug::is_log(&item.mac));
        if !block.stmts.iter().any(has_log) {
            return;
        }
        let statements = std::mem::take(&mut block.stmts);
        for mut statement in statements {
            let mut checks = Vec::new();
            if let syn::Stmt::Macro(item) = &mut statement
                && crate::slang::debug::is_log(&item.mac)
                && let Ok(call) = crate::slang::debug::parse_log(&item.mac)
            {
                for (hole, argument) in call.holes().zip(&call.arguments) {
                    let lanes = proc_macro2::Literal::usize_unsuffixed(usize::from(hole.lanes));
                    let span = syn::spanned::Spanned::span(argument);
                    let check: syn::Stmt = syn::parse_quote_spanned! { span =>
                        if false { ::gust::debug::__log_lanes::<#lanes, _>(&(#argument)); }
                    };
                    checks.push(check);
                }
                if !checks.is_empty() {
                    item.semi_token.get_or_insert_with(Default::default);
                }
            }
            block.stmts.push(statement);
            block.stmts.extend(checks);
        }
    }
}

/// The file a debug site records (m14.helpers1): `None` when the site is in the kernel's own file (the descriptor's
/// `file` is used then), when its name is not a file (`<...>`) or when it records no usable path, otherwise the file in
/// the recorded form of [`origin::recorded_path`]. `reported` is the kernel's own reported file, `recorded` its recorded
/// form.
fn site_file_record(
    file: Option<String>,
    reported: Option<&str>,
    recorded: &str,
    manifest_dir: Option<&str>,
) -> Option<String> {
    file.filter(|file| Some(file.as_str()) != reported && !file.starts_with('<'))
        .map(|file| origin::recorded_path(&file, manifest_dir))
        .filter(|file| !file.is_empty() && file != recorded)
}

#[cfg(test)]
mod site_file_tests {
    use super::*;

    #[test]
    fn a_site_in_the_kernels_own_file_records_none() {
        assert_eq!(
            site_file_record(
                Some("src/gpu.rs".to_owned()),
                Some("src/gpu.rs"),
                "src/gpu.rs",
                None
            ),
            None
        );
    }

    #[test]
    fn a_site_in_another_file_records_that_file_in_the_recorded_form() {
        let expected = origin::recorded_path("src/shared.rs", None);
        assert!(!expected.is_empty());
        assert_eq!(
            site_file_record(
                Some("src/shared.rs".to_owned()),
                Some("src/gpu.rs"),
                &origin::recorded_path("src/gpu.rs", None),
                None
            ),
            Some(expected)
        );
    }

    #[test]
    fn a_site_whose_name_is_not_a_file_records_none() {
        assert_eq!(
            site_file_record(
                Some("<proc-macro>".to_owned()),
                Some("src/gpu.rs"),
                "src/gpu.rs",
                None
            ),
            None
        );
        assert_eq!(
            site_file_record(None, Some("src/gpu.rs"), "src/gpu.rs", None),
            None
        );
    }
}
