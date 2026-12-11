use std::{
    env, fs,
    io::{self, Read},
    path::PathBuf,
    time::Instant,
};

use crate::{
    json::json_string,
    process::{
        command_exists, print_command, require_command, run_capture, run_checked, run_counted,
        run_counted_captured, run_direct, run_direct_args, without_colors, workspace_command,
    },
    shader::{
        ExportOptions, clear_exports, compare_manifests, doctor_smoke, export_golden_spirv,
        hash_manifest,
    },
    validation::compact_validation_summary,
    verify::{DEBUG_ASSERT_CLIPPY, VerifyMode, prepare_helper, verify},
    workspace::{EXAMPLES, NO_EXPORT_EXAMPLES, changed_paths, workspace_root, workspace_test_args},
};

mod dual;
pub(crate) use dual::*;

/// The cargo calls of `check-feature reflection` after the native helper is built (the
/// Reflect suite). Kept as data so a test can require `--locked` on each.
pub(crate) const REFLECTION_TESTS: &[&[&str]] = &[
    &[
        "test",
        "--locked",
        "-p",
        "gust-compute",
        "--test",
        "reflection",
    ],
    &[
        "test",
        "--locked",
        "-p",
        "gust-compute-wgpu",
        "--test",
        "reflection",
    ],
    // The schema-3 output of the helper on the committed probe inputs (mx.t0a): an ignored test of cargo-gust.
    &[
        "test",
        "--locked",
        "-p",
        "cargo-gust",
        "--",
        "--ignored",
        "schema_3_output",
    ],
    // The naga layout gate (mx.n): the WGSL of every fixture kernel against the descriptors' layouts. Needs slangc and
    // the native helper, no adapter; the Slangc suite runs it too (the CI job `slang`).
    &[
        "test",
        "--locked",
        "-p",
        "gust-compute-wgpu",
        "--test",
        "naga_layout",
    ],
];

/// The `gust-wgpu` integration tests of `check-feature gpu-semantics`, by file name under crates/gust-wgpu/tests. Kept
/// as data so a test can pin the list (the scalar coretests of m5.d2 are one of them).
pub(crate) const GPU_SEMANTICS_TESTS: [&str; 8] = [
    "semantics",
    "numeric",
    "option",
    "result",
    "loops",
    "struct_assignment",
    "mismatch",
    "coretests",
];

/// The test modules of `gust-macros` that `check-feature dispatch` runs, as name filters (`par_for_tests` is the module
/// of `tests/par_for.rs`: the `par_for!` expansion, its golden, the export records and GUST-E0719/E0720; `grid_tests`
/// that of `tests/grid.rs`: the multi-dimensional kernels and their golden). Each is its own cargo call, counted.
pub(crate) const DISPATCH_MACRO_MODULES: [&str; 2] = ["par_for_tests::", "grid_tests::"];

/// The name filters of the `gust` library tests of `check-feature dispatch`, each its own counted call (a filter that
/// matches nothing fails by itself): the `dispatch` module (`Extent` and the extent of a call), the CPU buffer sized by
/// the product of the extent, and the CPU invocations of a two- and three-dimensional extent (one test each, by full
/// name, so that a rename fails here).
pub(crate) const DISPATCH_CORE_FILTERS: [&str; 3] = [
    "dispatch::",
    "cpu::tests::a_shared_buffer_holds_the_product_of_the_extent",
    "cpu::tests::invocations_cover_whole_workgroups_in_two_and_three_dimensions",
];

/// The `gust-wgpu` integration tests of `check-feature dispatch`, by file name under crates/gust-wgpu/tests: `par_for!`
/// on the GPU, multi-dimensional grids, concurrent calls and the asynchronous readback.
pub(crate) const DISPATCH_GPU_TESTS: [&str; 4] =
    ["par_for", "grid", "concurrency", "async_readback"];

/// The name filters of the `gust-macros` tests of `check-feature vectors` (libtest ORs them): the vector and matrix
/// types, the product and negation overloads, the goldens and their rejections.
pub(crate) const VECTOR_MACRO_FILTERS: [&str; 8] = [
    "vector",
    "matri",
    "product",
    "negation",
    "unary_minus",
    "star_assign",
    "swizzle",
    "dot_is",
];

/// The goldens of `tests/fixtures` that `check-feature vectors` and `verify` (`check-artifacts`, the Spirv suite,
/// `check-full`) compile to SPIR-V, and the names of the files that must come out of them (`<golden>__<kernel>.spv`,
/// sorted). They are kept apart from `EXPECTED_SPIRV`, which names what the examples write to `generated-wgpu`; a
/// golden that gains a kernel changes its list in the same commit.
pub(crate) const VECTOR_GOLDEN_STEMS: [&str; 2] = ["vectors", "products"];
pub(crate) const VECTOR_GOLDEN_SPIRV: [&str; 2] = ["products__run.spv", "vectors__run.spv"];

/// The name filters of the `gust-macros` tests of `check-feature uniforms`: the uniform parameters, the Std140 layout
/// asserts and the `ConstantBuffer` alias.
pub(crate) const UNIFORM_MACRO_FILTERS: [&str; 3] = ["uniform", "std140", "constant_buffer"];

/// The golden of `check-feature uniforms` and its SPIR-V name, as [`VECTOR_GOLDEN_STEMS`].
pub(crate) const UNIFORM_GOLDEN_STEMS: [&str; 1] = ["uniforms"];
pub(crate) const UNIFORM_GOLDEN_SPIRV: [&str; 1] = ["uniforms__run.spv"];

/// The goldens of M7 (`tests/fixtures`) that `verify` compiles to SPIR-V and validates, with the names of the files
/// that must come out of them, sorted. A golden that holds several kernels is compiled one section at a time
/// (`shader::golden_sections`); an entry that does not carry the golden's name keeps its own
/// (`map__<function>_map_kernel`, `par_for__<hashed module>_run`, see `shader::golden_file_name`). A golden that gains
/// or loses a kernel changes its list in the same commit; the `par_for` list also changes when a lowering change
/// re-hashes a body (the module name is the hash of the lowered Slang). The unit tests of xtask catch both.
pub(crate) const MAP_GOLDEN_STEMS: [&str; 1] = ["map"];
pub(crate) const MAP_GOLDEN_SPIRV: [&str; 9] = [
    "map__add_one_map_kernel.spv",
    "map__clamp_signed_map_kernel.spv",
    "map__even_and_map_kernel.spv",
    "map__mirror_map_kernel.spv",
    "map__records_item_total_map_kernel.spv",
    "map__records_scale_item_map_kernel.spv",
    "map__saxpy_map_kernel.spv",
    "map__wide_frame_mix_map_kernel.spv",
    "map__wide_slot_step_map_kernel.spv",
];

pub(crate) const GRID_GOLDEN_STEMS: [&str; 1] = ["grid"];
pub(crate) const GRID_GOLDEN_SPIRV: [&str; 3] =
    ["grid__cells.spv", "grid__corner.spv", "grid__volume.spv"];

/// The golden of the textures (mx.t3): one file per kernel, "textures__<kernel>.spv".
pub(crate) const TEXTURES_GOLDEN_STEMS: [&str; 1] = ["textures"];
pub(crate) const TEXTURES_GOLDEN_SPIRV: [&str; 8] = [
    "textures__accumulate.spv",
    "textures__blur.spv",
    "textures__gather.spv",
    "textures__invert.spv",
    "textures__shift.spv",
    "textures__write_floats.spv",
    "textures__write_ints.spv",
    "textures__write_uints.spv",
];

/// The golden of the `pixel` profile (mx.p1a): fragment entries, one file per kernel, "pixel__<kernel>.spv".
pub(crate) const PIXEL_GOLDEN_STEMS: [&str; 1] = ["pixel"];
pub(crate) const PIXEL_GOLDEN_SPIRV: [&str; 3] =
    ["pixel__pack.spv", "pixel__row.spv", "pixel__shade.spv"];

/// The golden of the variants fixture (m8.b1): one section per body, "variant__<kernel>.spv".
pub(crate) const VARIANT_GOLDEN_STEMS: [&str; 1] = ["variant"];
pub(crate) const VARIANT_GOLDEN_SPIRV: [&str; 2] =
    ["variant__double.spv", "variant__double_subgroups.spv"];

/// The golden of the subgroup operations fixture (m8.s): one section per body, "subgroup__<kernel>.spv".
pub(crate) const SUBGROUP_GOLDEN_STEMS: [&str; 1] = ["subgroup"];
pub(crate) const SUBGROUP_GOLDEN_SPIRV: [&str; 12] = [
    "subgroup__count_if.spv",
    "subgroup__count_if_subgroups.spv",
    "subgroup__lanes_f32.spv",
    "subgroup__lanes_f32_subgroups.spv",
    "subgroup__lanes_i32.spv",
    "subgroup__lanes_i32_subgroups.spv",
    "subgroup__lanes_u32.spv",
    "subgroup__lanes_u32_subgroups.spv",
    "subgroup__partial_sums.spv",
    "subgroup__partial_sums_subgroups.spv",
    "subgroup__votes.spv",
    "subgroup__votes_subgroups.spv",
];

/// The golden of the methods fixture (m9.a1): one kernel, "methods__run.spv".
pub(crate) const METHODS_GOLDEN_STEMS: [&str; 1] = ["methods"];
pub(crate) const METHODS_GOLDEN_SPIRV: [&str; 1] = ["methods__run.spv"];

/// The golden of the mutating-methods fixture (m9.a2): one kernel, "methods_mut__run.spv".
pub(crate) const METHODS_MUT_GOLDEN_STEMS: [&str; 1] = ["methods_mut"];
pub(crate) const METHODS_MUT_GOLDEN_SPIRV: [&str; 1] = ["methods_mut__run.spv"];

/// The golden of the enums fixture (m9.e1): one kernel, "enums__run.spv".
pub(crate) const ENUMS_GOLDEN_STEMS: [&str; 1] = ["enums"];
pub(crate) const ENUMS_GOLDEN_SPIRV: [&str; 1] = ["enums__run.spv"];

/// The golden of the value-match fixture (m9.e2): one kernel, "match_value__run.spv".
pub(crate) const MATCH_VALUE_GOLDEN_STEMS: [&str; 1] = ["match_value"];
pub(crate) const MATCH_VALUE_GOLDEN_SPIRV: [&str; 1] = ["match_value__run.spv"];

/// The golden of the tuples fixture (m9.t): one kernel, "tuples__run.spv".
pub(crate) const TUPLES_GOLDEN_STEMS: [&str; 1] = ["tuples"];
pub(crate) const TUPLES_GOLDEN_SPIRV: [&str; 1] = ["tuples__run.spv"];

/// The golden of the arrays fixture (m9.r1): one kernel, "arrays__run.spv".
pub(crate) const ARRAYS_GOLDEN_STEMS: [&str; 1] = ["arrays"];
pub(crate) const ARRAYS_GOLDEN_SPIRV: [&str; 1] = ["arrays__run.spv"];

/// The golden of the arrays-in-storage fixture (m9.r2a): four kernels, sorted by name.
pub(crate) const ARRAYS_STORAGE_GOLDEN_STEMS: [&str; 1] = ["arrays_storage"];
pub(crate) const ARRAYS_STORAGE_GOLDEN_SPIRV: [&str; 4] = [
    "arrays_storage__fields.spv",
    "arrays_storage__orders.spv",
    "arrays_storage__roundtrip.spv",
    "arrays_storage__wide.spv",
];

/// The golden of the closures fixture (m9.c): one kernel, "closures__run.spv".
pub(crate) const CLOSURES_GOLDEN_STEMS: [&str; 1] = ["closures"];
pub(crate) const CLOSURES_GOLDEN_SPIRV: [&str; 1] = ["closures__run.spv"];

/// The golden of the traits fixture (m9.g1): one kernel, "traits__run.spv".
pub(crate) const TRAITS_GOLDEN_STEMS: [&str; 1] = ["traits"];
pub(crate) const TRAITS_GOLDEN_SPIRV: [&str; 1] = ["traits__run.spv"];

/// The golden of the generics fixture (m9.g2): one kernel, "generics__run.spv".
pub(crate) const GENERICS_GOLDEN_STEMS: [&str; 1] = ["generics"];
pub(crate) const GENERICS_GOLDEN_SPIRV: [&str; 1] = ["generics__run.spv"];

pub(crate) const WORKGROUP_GOLDEN_STEMS: [&str; 1] = ["workgroup"];
pub(crate) const WORKGROUP_GOLDEN_SPIRV: [&str; 2] =
    ["workgroup__block_sum.spv", "workgroup__local_ids.spv"];

pub(crate) const PAR_FOR_GOLDEN_STEMS: [&str; 1] = ["par_for"];
pub(crate) const PAR_FOR_GOLDEN_SPIRV: [&str; 10] = [
    "par_for____gust_pf_0ed359173a83349f_run.spv",
    "par_for____gust_pf_58ff63fbf2b09015_run.spv",
    "par_for____gust_pf_610d503f9f8cc550_run.spv",
    "par_for____gust_pf_630275d089043ce5_run.spv",
    "par_for____gust_pf_7e03716763028642_run.spv",
    "par_for____gust_pf_93f80c0c6a554f60_run.spv",
    "par_for____gust_pf_e626553f08c28179_run.spv",
    "par_for____gust_pf_f38e4a1a0a82c685_run.spv",
    "par_for____gust_pf_fd9f3f4a5ddb914a_run.spv",
    "par_for____gust_pf_fee81667ae515719_run.spv",
];

pub(crate) const REDUCE_GOLDEN_STEMS: [&str; 1] = ["reduce"];
pub(crate) const REDUCE_GOLDEN_SPIRV: [&str; 30] = [
    "reduce__max_f32_block.spv",
    "reduce__max_f32_final.spv",
    "reduce__max_f32_pass.spv",
    "reduce__max_i32_block.spv",
    "reduce__max_i32_final.spv",
    "reduce__max_i32_pass.spv",
    "reduce__max_u32_block.spv",
    "reduce__max_u32_final.spv",
    "reduce__max_u32_pass.spv",
    "reduce__min_f32_block.spv",
    "reduce__min_f32_final.spv",
    "reduce__min_f32_pass.spv",
    "reduce__min_i32_block.spv",
    "reduce__min_i32_final.spv",
    "reduce__min_i32_pass.spv",
    "reduce__min_u32_block.spv",
    "reduce__min_u32_final.spv",
    "reduce__min_u32_pass.spv",
    "reduce__sum_f32_block.spv",
    "reduce__sum_f32_final.spv",
    "reduce__sum_f32_pass.spv",
    "reduce__sum_i32_block.spv",
    "reduce__sum_i32_final.spv",
    "reduce__sum_i32_pass.spv",
    "reduce__sum_u32_block.spv",
    "reduce__sum_u32_final.spv",
    "reduce__sum_u32_pass.spv",
    "reduce__sum_wrapping_u32_block.spv",
    "reduce__sum_wrapping_u32_final.spv",
    "reduce__sum_wrapping_u32_pass.spv",
];

pub(crate) const SCAN_GOLDEN_STEMS: [&str; 1] = ["scan"];
pub(crate) const SCAN_GOLDEN_SPIRV: [&str; 11] = [
    "scan__add_back_exclusive_u32.spv",
    "scan__add_back_inclusive_u32.spv",
    "scan__add_back_sums_u32.spv",
    "scan__add_carry_u32.spv",
    "scan__scan_chunks_u32.spv",
    "scan__scan_sums_u32.spv",
    "scan__scan_tiles_exclusive_u32.spv",
    "scan__scan_tiles_inclusive_u32.spv",
    "scan__scan_tiles_sums_u32.spv",
    "scan__scan_tiles_top_u32.spv",
    "scan__scan_top_u32.spv",
];

pub(crate) const COMPACT_GOLDEN_STEMS: [&str; 1] = ["compact"];
pub(crate) const COMPACT_GOLDEN_SPIRV: [&str; 5] = [
    "compact__flags_to_mask_u32.spv",
    "compact__gather_f32.spv",
    "compact__gather_i32.spv",
    "compact__gather_u32.spv",
    "compact__scatter_indices_u32.spv",
];

/// The golden of the binning fixture (m14.bin1): six kernels, sorted by name.
pub(crate) const BIN_GOLDEN_STEMS: [&str; 1] = ["bin"];
pub(crate) const BIN_GOLDEN_SPIRV: [&str; 6] = [
    "bin__clear_bins.spv",
    "bin__count_keys.spv",
    "bin__scatter_gather_f32.spv",
    "bin__scatter_gather_i32.spv",
    "bin__scatter_gather_u32.spv",
    "bin__scatter_keys.spv",
];

/// Every golden set `verify` exports and validates after the examples' SPIR-V: the area (the directory under the
/// target directory's `golden-spirv`), the fixture stems and the expected file names.
pub(crate) const GOLDEN_SPIRV_SETS: [(&str, &[&str], &[&str]); 24] = [
    ("vectors", &VECTOR_GOLDEN_STEMS, &VECTOR_GOLDEN_SPIRV),
    ("uniforms", &UNIFORM_GOLDEN_STEMS, &UNIFORM_GOLDEN_SPIRV),
    ("map", &MAP_GOLDEN_STEMS, &MAP_GOLDEN_SPIRV),
    ("grid", &GRID_GOLDEN_STEMS, &GRID_GOLDEN_SPIRV),
    (
        "workgroup",
        &WORKGROUP_GOLDEN_STEMS,
        &WORKGROUP_GOLDEN_SPIRV,
    ),
    ("par_for", &PAR_FOR_GOLDEN_STEMS, &PAR_FOR_GOLDEN_SPIRV),
    ("reduce", &REDUCE_GOLDEN_STEMS, &REDUCE_GOLDEN_SPIRV),
    ("scan", &SCAN_GOLDEN_STEMS, &SCAN_GOLDEN_SPIRV),
    ("compact", &COMPACT_GOLDEN_STEMS, &COMPACT_GOLDEN_SPIRV),
    ("bin", &BIN_GOLDEN_STEMS, &BIN_GOLDEN_SPIRV),
    ("textures", &TEXTURES_GOLDEN_STEMS, &TEXTURES_GOLDEN_SPIRV),
    ("pixel", &PIXEL_GOLDEN_STEMS, &PIXEL_GOLDEN_SPIRV),
    ("variant", &VARIANT_GOLDEN_STEMS, &VARIANT_GOLDEN_SPIRV),
    ("subgroup", &SUBGROUP_GOLDEN_STEMS, &SUBGROUP_GOLDEN_SPIRV),
    ("methods", &METHODS_GOLDEN_STEMS, &METHODS_GOLDEN_SPIRV),
    (
        "methods_mut",
        &METHODS_MUT_GOLDEN_STEMS,
        &METHODS_MUT_GOLDEN_SPIRV,
    ),
    ("enums", &ENUMS_GOLDEN_STEMS, &ENUMS_GOLDEN_SPIRV),
    (
        "match_value",
        &MATCH_VALUE_GOLDEN_STEMS,
        &MATCH_VALUE_GOLDEN_SPIRV,
    ),
    ("tuples", &TUPLES_GOLDEN_STEMS, &TUPLES_GOLDEN_SPIRV),
    ("arrays", &ARRAYS_GOLDEN_STEMS, &ARRAYS_GOLDEN_SPIRV),
    (
        "arrays_storage",
        &ARRAYS_STORAGE_GOLDEN_STEMS,
        &ARRAYS_STORAGE_GOLDEN_SPIRV,
    ),
    ("closures", &CLOSURES_GOLDEN_STEMS, &CLOSURES_GOLDEN_SPIRV),
    ("traits", &TRAITS_GOLDEN_STEMS, &TRAITS_GOLDEN_SPIRV),
    ("generics", &GENERICS_GOLDEN_STEMS, &GENERICS_GOLDEN_SPIRV),
];

/// The cargo calls of `cargo xtask check-cpu` (a step of the Unit suite): the non-ignored,
/// GPU-free tests of the examples, which run each kernel's CPU twin against its host reference.
/// Later slices append their examples. Kept as data so a test can require `--locked` on each.
pub(crate) const CPU_TESTS: &[&[&str]] = &[
    &["test", "--locked", "-p", "vector-add"],
    &["test", "--locked", "-p", "polynomial"],
    &["test", "--locked", "-p", "signal-pipeline"],
    &["test", "--locked", "-p", "particle-step"],
    &["test", "--locked", "-p", "typed-pipeline"],
    &["test", "--locked", "-p", "atomic-counter"],
    &["test", "--locked", "-p", "staged-graph"],
    &["test", "--locked", "-p", "component-pool"],
    &["test", "--locked", "-p", "map-chain"],
    &["test", "--locked", "-p", "texture-threshold"],
    &["test", "--locked", "-p", "shape-bench"],
    &["test", "--locked", "-p", "hash-rng"],
    &["test", "--locked", "-p", "polar-transform"],
    &["test", "--locked", "-p", "buffer-handoff"],
    &["test", "--locked", "-p", "mc-histogram"],
    &["test", "--locked", "-p", "field-relax"],
    &["test", "--locked", "-p", "cell-bins"],
    &["test", "--locked", "-p", "walker-steer"],
    &["test", "--locked", "-p", "walker-transport"],
    &["test", "--locked", "-p", "walker-life"],
    &["test", "--locked", "-p", "event-drain"],
    &["test", "--locked", "-p", "task-basics"],
    &["test", "--locked", "-p", "batch-basics"],
];

/// The tests that `cargo xtask check-cpu` requires to be reported `ok` by name, per package of [`CPU_TESTS`] (same
/// order): the non-ignored twin tests (`twin_*`) and, where the example has one, the guard that its inputs stay inside
/// the derivation domain of its tolerances. The count guard alone passes while a sibling test still runs, so a
/// deleted, renamed or `#[ignore]`d twin test would go unnoticed. The pin tests in `tests/cpu_pins.rs` read the
/// example sources, so a new non-ignored `twin_*` or derivation-domain test must be added here.
pub(crate) const CPU_REQUIRED_TESTS: &[(&str, &[&str])] = &[
    (
        "vector-add",
        &[
            "app::tests::twin_matches_host_reference",
            "app::tests::twin_checks_buffer_aliasing_like_the_gpu_backend",
        ],
    ),
    ("polynomial", &["app::tests::twin_matches_host_reference"]),
    (
        "signal-pipeline",
        &[
            "app::tests::inputs_stay_inside_the_derivation_domain",
            "app::tests::twin_matches_host_reference",
        ],
    ),
    (
        "particle-step",
        &[
            "app::tests::inputs_stay_inside_the_derivation_domain",
            "app::tests::twin_matches_host_references_for_every_kernel",
        ],
    ),
    (
        "typed-pipeline",
        &[
            "app::tests::inputs_stay_inside_the_derivation_domain",
            "app::tests::twin_chain_matches_host_reference",
        ],
    ),
    ("atomic-counter", &["tests::twin_counts_every_invocation"]),
    (
        "staged-graph",
        &[
            "app::tests::inputs_stay_inside_the_derivation_domain",
            "app::tests::twin_chain_matches_host_reference",
        ],
    ),
    (
        "component-pool",
        &[
            "app::tests::the_derivation_domain_holds_for_the_settings_and_the_spawned_particles",
            "app::tests::twin_classify_counts_the_spawned_live_slots",
            "app::tests::twin_compacting_frames_match_host_reference",
            "app::tests::twin_frames_match_host_reference",
            "app::tests::twin_gather_and_scatter_follow_the_compaction_indices",
            "app::tests::twin_mark_live_flags_the_spawned_unretired_slots",
        ],
    ),
    (
        "map-chain",
        &[
            "app::tests::inputs_stay_inside_the_derivation_domain",
            "app::tests::twin_chain_matches_host_reference",
            "app::tests::twin_steps_run_in_order",
        ],
    ),
    ("texture-threshold", &["tests::twin_matches_host_reference"]),
    ("shape-bench", &["tests::twin_matches_host_reference"]),
    ("hash-rng", &["app::tests::twin_matches_reference"]),
    (
        "polar-transform",
        &["app::tests::twin_matches_host_reference"],
    ),
    ("buffer-handoff", &["tests::twin_matches_host_reference"]),
    (
        "mc-histogram",
        &[
            "app::tests::the_inputs_stay_inside_the_derivation_domain",
            "app::tests::twin_matches_host_reference",
        ],
    ),
    (
        "field-relax",
        &[
            "app::tests::the_inputs_stay_inside_the_derivation_domain",
            "app::tests::twin_matches_the_references_at_the_large_size",
            "app::tests::twin_matches_the_references_on_every_step",
        ],
    ),
    (
        "cell-bins",
        &[
            "app::tests::twin_all_elements_in_one_cell",
            "app::tests::twin_empty_grid",
            "app::tests::twin_far_and_infinite_positions_go_to_the_last_cell",
            "app::tests::twin_hash_spread_past_a_workgroup",
            "app::tests::twin_last_row_and_column",
            "app::tests::twin_rebuilds_into_the_same_bins",
        ],
    ),
    (
        "walker-steer",
        &[
            "app::tests::the_inputs_stay_inside_the_derivation_domain",
            "app::tests::twin_matches_the_host_on_the_medium_grid",
            "app::tests::twin_matches_the_host_on_the_small_grid",
        ],
    ),
    (
        "walker-transport",
        &[
            "app::tests::the_inputs_stay_inside_the_derivation_domain",
            "app::tests::twin_a_crowd_above_the_walker_count_is_the_rule_off",
            "app::tests::twin_matches_the_host_on_the_medium_grid",
            "app::tests::twin_matches_the_host_on_the_small_grid",
        ],
    ),
    (
        "walker-life",
        &[
            "app::tests::twin_a_population_at_the_capacity_is_cut_by_slot",
            "app::tests::twin_a_population_that_dies_out_stays_empty",
            "app::tests::twin_matches_the_host_on_the_medium_grid",
            "app::tests::twin_matches_the_host_on_the_small_grid",
            "app::tests::twin_more_walkers_than_a_workgroup",
        ],
    ),
    (
        "event-drain",
        &[
            "app::tests::twin_a_quiet_step_leaves_an_empty_queue",
            "app::tests::twin_counts_the_events_that_do_not_fit",
            "app::tests::twin_matches_the_host",
        ],
    ),
    (
        "task-basics",
        &[
            "app::tests::twin_a_submitted_task_is_ready_after_its_polls_and_the_target_holds_the_answer",
            "app::tests::twin_an_empty_shape_runs_nothing",
            "app::tests::twin_matches_the_host_with_dispatch",
            "app::tests::twin_matches_the_host_with_submit",
        ],
    ),
    (
        "batch-basics",
        &[
            "app::tests::twin_a_batch_started_inside_a_build_is_nested",
            "app::tests::twin_a_builder_kept_beyond_its_block_is_sealed",
            "app::tests::twin_a_dropped_frame_fails_its_tickets_and_the_next_frame_is_exact",
            "app::tests::twin_a_dropped_frame_after_a_read_resolves_not_submitted_at_once",
            "app::tests::twin_a_frame_before_the_last_is_over_is_refused",
            "app::tests::twin_a_handle_of_another_batch_is_foreign",
            "app::tests::twin_a_handle_the_block_did_not_return_is_not_an_output",
            "app::tests::twin_a_stage_reading_what_it_writes_is_a_hazard",
            "app::tests::twin_a_write_of_another_length_and_a_new_shape_are_mismatches",
            "app::tests::twin_a_write_to_a_stage_is_not_an_input",
            "app::tests::twin_matches_the_host_over_three_frames",
            "app::tests::twin_the_batch_reports_its_stages_in_order",
            "app::tests::twin_the_report_counts_the_buffers_and_their_bytes",
            "app::tests::twin_the_blocking_form_reads_the_frame_it_ran",
            // The integration tests of `tests/in_flight.rs` and `tests/encode.rs` are named by their bare function.
            "twin_a_dropped_encoded_with_a_submitted_encoder",
            "twin_a_failed_submission_leaves_no_discarded_set",
            "twin_a_refused_set_holds",
            "twin_a_refused_set_holds_when_the_next_frame_sets_the_other_parameter",
            "twin_a_refused_write_is_lost",
            "twin_a_stream_of_encoded_frames_records_each_parameter_once",
            "twin_a_submitted_frame_confirms_what_it_recorded",
            "twin_a_stream_that_sets_one_parameter_every_frame_records_one_stage",
            "twin_a_refused_set_is_recorded_again_in_an_encoded_stream",
            "twin_a_dropped_encoded_is_recorded_again_in_an_encoded_stream",
            "twin_a_late_confirmation_does_not_clear_a_later_set",
            "twin_a_dropped_encoder_is_never_confirmed_by_a_later_job",
            "twin_an_unchanged_stage_is_not_re_recorded",
            "twin_dropped_frames_and_claims",
            "twin_encode_equals_submit",
            "twin_overlapping_frames_are_exact",
            "twin_the_three_refusals_are_not_submitted",
            // `tests/view.rs`: a caller's view of a batch's buffers (m14.s2v).
            "twin_a_two_dimensional_view_keeps_its_extents",
            "twin_a_view_is_after_encode_the_frame_and_before_it_the_frame_before",
            "twin_a_view_of_an_input_and_of_a_stage_holds_what_the_frame_left",
            "twin_a_view_refuses_a_foreign_handle_and_one_the_block_did_not_return",
            "twin_the_generation_is_equal_across_three_frames_and_with_two_in_flight",
            // `tests/counted.rs`: a counted stage (m14.s2i).
            "twin_counts_match_the_model_over_the_whole_buffer",
            "twin_the_count_above_the_capacity_equals_the_capacity",
            "twin_a_count_that_changes_every_frame",
            "twin_the_count_of_compact_counts_a_stage",
            "twin_resize_follows_the_capacity",
            "twin_a_count_of_many_elements_is_refused",
            "twin_a_wrong_sized_write_after_a_resize_is_refused",
            "twin_a_count_remade_by_a_resize_runs_zero_rows",
            // `tests/limits.rs`: a stage over the device's storage buffer limit (m14.lim-b).
            "twin_the_ten_column_stage_matches_the_model",
            // `tests/resize.rs`: a set of a size parameter resizes what depends on it (m14.s2b).
            "cpu_a_dropped_resize_changes_nothing",
            "cpu_a_frame_the_device_refuses_leaves_the_resize_undone",
            "cpu_a_resize_to_a_zero_extent_is_exact",
            "cpu_a_resize_with_a_frame_in_flight",
            "cpu_a_shape_set_after_a_ticket_is_refused",
            "cpu_a_shape_set_after_a_write_is_refused",
            "cpu_a_shape_set_and_set_back_resizes_nothing",
            "cpu_a_view_taken_before_a_resize_is_stale_after_it",
            "cpu_an_encoded_resize_moves_the_generation_before_encode_returns",
            "cpu_resize_across_frames_is_exact",
            // `tests/reduce.rs`: the library ops written in a build block (m14.s2f2c).
            "twin_a_stage_writing_an_op_output_is_refused_at_the_seal",
            "twin_macro_ops_equal_the_builder_api_and_the_host",
            // `tests/enum_param.rs`: an enum parameter and a `match` in a stage (m14.s2e2b).
            "twin_an_enum_parameter_and_a_match_equal_the_host",
            "twin_an_enum_parameter_set_back_to_its_value_changes_nothing",
            "twin_an_enum_parameter_with_two_frames_in_flight_equals_the_host",
            // `tests/enum_element.rs`: an enum stored as the element of a batch (m14.s2e2c).
            "twin_a_word_that_is_no_variant_reads_as_the_last_variant_in_a_body",
            "twin_an_enum_input_mapped_through_a_match_to_an_enum_result_equals_the_host",
            // `tests/enum_store.rs`: an enum target written in place, and a 2-D enum result (m14.s2e2d).
            "twin_a_bad_word_decoded_in_place_is_stored_as_a_valid_word",
            "twin_an_enum_target_keeps_its_stored_enums_across_frames_and_a_resize",
            // `tests/struct_element.rs`: a struct stored as the element of a batch (m14.s2s).
            "twin_a_struct_element_is_read_stored_and_updated_in_place_like_the_host",
            "twin_counted_rows_from_n_keep_the_sentinel",
            "twin_a_resize_zero_fills_the_rows",
            // `tests/struct_compact.rs`: whole struct rows gathered through the indices of `compact` (m14.s2s2).
            "twin_compact_gathers_whole_struct_rows",
            "twin_compact_rows_at_the_edges",
            "twin_compact_rows_through_a_view",
            "twin_compact_rows_with_pad_fields",
            "twin_compact_gather_uses_four_bindings_whatever_the_fields",
            "twin_compact_rows_with_an_in_place_consumer",
            "twin_compact_rows_follow_a_resize",
            "twin_gather_rows_through_a_stage_built_permutation",
            // `tests/scatter.rs`: the scatter stage (m14.s2sc).
            "twin_scatter_permutes_struct_rows",
            "twin_counted_scatter_runs_the_live_rows_only",
            "twin_scatter_place_is_a_computed_expression",
            "twin_scatter_path_that_stores_nothing_keeps_the_slot",
            "twin_scatter_stores_several_targets_with_a_set_per_path",
            "twin_scatter_extent_moves_while_every_buffer_keeps_its_size",
            "twin_scatter_panics_on_a_repeated_place",
            "twin_scatter_panics_on_a_place_out_of_range",
            "twin_scatter_repeating_a_place_on_two_stage_runs_is_fine",
            "twin_scatter_over_live_and_created_rows",
            "twin_scatter_extent_follows_a_parameter",
            "twin_scatter_stores_an_enum_element",
            "twin_scatter_second_target_follows_a_resize",
            "twin_scatter_lists_every_target_in_the_stages",
            "twin_scatter_refuses_an_op_output_as_a_second_target",
            // `tests/deferred.rs`: deferred writes at a computed place (m14.defer1a).
            "twin_a_bad_build_raises_not_deferred_and_deferred_writer",
            "twin_a_flush_before_the_only_reader_and_writer",
            "twin_a_flush_in_the_middle_of_a_carried_target",
            "twin_a_host_write_of_a_carried_target_replaces_what_was_pending",
            "twin_a_rows_resize_applies_what_was_pending",
            "twin_a_same_frame_and_a_carried_target_are_both_read_merged",
            "twin_a_struct_element_is_merged_whole",
            "twin_a_target_resize_clears_the_pending_writes",
            "twin_a_ticket_of_a_carried_target_is_merged",
            "twin_a_view_of_a_carried_target_is_pending",
            "twin_an_op_stage_reads_a_deferred_target_merged",
            "twin_carried_reader_sees_the_frame_before",
            "twin_carried_two_writers_merge_the_last_ones_values",
            "twin_deferred_says_what_the_batch_holds_of_each_target",
            "twin_dispatch_returns_a_carried_target_merged",
            "twin_enum_target_after_a_flush",
            "twin_enum_target_carried_into_the_next_frame",
            "twin_enum_target_carried_ticket_host_write_dispatch_and_resize",
            "twin_enum_target_last_row_stores_word_zero_after_nonzero_stores",
            "twin_enum_target_same_frame_reader",
            "twin_enum_target_two_writers_the_last_wins",
            "twin_flush_merges_before_the_frame_ends",
            "twin_same_frame_reader_sees_the_last_row",
            "twin_sibling_fusion_never_takes_a_writer_or_a_sync",
            "twin_the_spare_sync_is_no_stage_of_the_reports",
            "twin_two_carried_targets_with_interleaved_writers",
            "twin_two_same_frame_targets_with_interleaved_writers",
            "twin_two_writers_two_targets_a_float_and_a_counted_writer",
            "twin_writer_reader_writer_reader_is_merged_each_time",
            // `tests/atomic.rs`: the atomic stage (m14.s2sa).
            "twin_atomic_histogram_equals_the_host",
            "twin_atomic_over_many_rows_is_whole",
            "twin_counts_scan_rank_and_scatter_sort_like_the_host",
            "twin_counted_atomic_runs_the_live_rows_only",
            "twin_a_target_persists_across_frames_and_the_zero_stage_clears_it",
            "twin_min_max_and_wrapping_adds_equal_the_host",
            "twin_two_targets_and_the_old_value_give_the_host_totals",
            "twin_the_atomic_extent_follows_the_rows_not_the_target",
            "twin_panics_on_a_key_out_of_range",
            "twin_atomic_over_more_rows_than_the_workgroup_limit",
            "twin_atomic_refuses_an_op_output_as_a_target",
            // `tests/struct_layout.rs`: three std430 layouts of a struct element (m14.s2s fix round 1).
            "twin_a_struct_of_two_vec2_and_two_scalars_matches_the_host",
            "twin_a_struct_of_vec4_vec2_and_two_pads_matches_the_host",
            "twin_a_struct_of_a_mat4_and_scalars_matches_the_host",
            // `tests/resize_ops.rs`: the library ops follow a resize (m14.s2b2).
            "cpu_a_failed_frame_after_a_staged_op_resize_leaves_the_old_plan",
            "cpu_a_min_over_nothing_refuses_the_frame_and_the_batch_recovers",
            "cpu_a_plan_is_kept_for_the_last_two_lengths",
            "cpu_a_resize_replaces_the_outputs_that_follow_the_operand",
            "cpu_an_encoded_op_resize_is_exact",
            "cpu_an_op_resize_with_a_frame_in_flight",
            "cpu_the_ops_follow_every_resize",
            // `tests/frame_time.rs`: the frame timing hook on the twin (m14.pfft).
            "twin_frame_time_is_none_and_the_frames_are_unchanged",
            // `tests/fused.rs`: a fused pair of stages written by hand (pf.sib M, slice 1).
            "twin_a_fused_pair_runs_as_its_members_and_equals_the_unfused_batch",
            "twin_the_fused_kernel_on_the_cpu_equals_its_members_over_whole_buffers",
            "twin_a_pair_over_a_shared_row_input_runs_the_fused_kernel_and_equals_its_members",
            "twin_the_fused_chain_on_the_cpu_equals_its_members_over_whole_buffers",
            "twin_an_f32_chain_equals_its_members_bit_for_bit_and_the_shape_is_not_vacuous",
            "twin_f32_chains_with_a_difference_and_a_product_then_add_equal_their_members_and_are_not_vacuous",
            // `tests/grouped.rs`: pairs the block fuses by itself (pf.sib M, slice 2).
            "twin_a_grouped_pair_equals_the_block_with_fuse_off_and_describes_the_stages_as_written",
            "twin_a_grouped_pair_is_one_fused_kernel_on_a_twin_that_fuses_and_equals_its_members",
            "twin_an_f32_and_a_row_pair_is_one_fused_kernel_on_a_twin_that_fuses_and_equals_its_members",
            "twin_a_pair_over_a_shared_row_input_is_one_fused_kernel_and_equals_its_members",
            "twin_a_block_without_fuse_on_is_not_grouped_on_a_twin_that_fuses",
            "twin_a_grouped_chain_equals_the_block_with_fuse_off_and_describes_the_stages_as_written",
            "twin_a_grouped_chain_is_one_fused_kernel_on_a_twin_that_fuses_and_equals_its_members",
            "twin_a_chain_under_fuse_auto_and_a_block_without_fuse_on_stay_as_written_on_a_twin_that_fuses",
            "twin_a_chain_whose_consumer_reads_another_input_at_another_index_is_one_kernel_and_equals_its_members",
            "twin_a_chain_over_the_binding_cap_stays_two_stages",
            "twin_a_gather_chain_over_a_struct_result_is_one_kernel_and_equals_the_block_as_written",
            "twin_an_i32_chain_with_negative_values_is_one_kernel_and_equals_its_members",
            "twin_an_elided_chain_equals_the_block_with_fuse_off_over_every_frame",
            "twin_a_chain_read_by_a_later_stage_keeps_its_store",
            "twin_a_chain_whose_first_result_is_returned_stays_readable",
            "twin_an_elided_i32_chain_with_negative_values_equals_the_block_with_fuse_off",
            "twin_an_elided_gather_chain_with_a_struct_result_equals_the_block_with_fuse_off",
            "twin_an_f32_chain_with_no_later_reader_keeps_its_store_and_equals_the_block_with_fuse_off_bit_for_bit",
            // `tests/guarded.rs`: pairs `fuse(auto);` guards by the frame's rows (m14.pfg1, slice G1).
            "twin_auto_runs_the_stages_as_written_on_the_default_twin_and_one_kernel_on_a_twin_that_fuses",
            "twin_a_deferred_target_read_by_an_auto_pair_reports_the_places_of_the_stages_as_written",
        ],
    ),
];

/// The package of a `cargo test --locked -p <package>` call of [`CPU_TESTS`].
pub(crate) fn cpu_test_package<'a>(args: &[&'a str]) -> Option<&'a str> {
    let at = args.iter().position(|arg| *arg == "-p")?;
    args.get(at + 1).copied()
}

/// Judges the captured output of one [`CPU_TESTS`] call: every test of [`CPU_REQUIRED_TESTS`] for `package` must be
/// reported `ok`. A package without an entry is an error too, so a new example cannot be added to `CPU_TESTS` unpinned.
pub(crate) fn check_cpu_output(package: &str, stdout: &str) -> Result<(), String> {
    let Some((_, required)) = CPU_REQUIRED_TESTS.iter().find(|(name, _)| *name == package) else {
        return Err(format!(
            "check-cpu: no required tests are listed for `{package}` in CPU_REQUIRED_TESTS (xtask/src/checks.rs)"
        ));
    };
    let missing = tests_not_ok(stdout, required);
    if missing.is_empty() {
        return Ok(());
    }
    Err(format!(
        "check-cpu: cargo test -p {package}: the required test(s) `{}` did not run and pass (renamed, deleted, ignored or failed?)",
        missing.join("`, `")
    ))
}

/// The one `cargo test --locked --no-run -p a -p b ...` call that builds the test binaries of every [`CPU_TESTS`] package
/// at once, so the counted per-package calls find them fresh instead of compiling one package after another.
pub(crate) fn cpu_prebuild_args() -> Result<Vec<&'static str>, String> {
    let mut args = vec!["test", "--locked", "--no-run"];
    for call in CPU_TESTS {
        let package = cpu_test_package(call)
            .ok_or_else(|| format!("check-cpu: no `-p <package>` in the call {call:?}"))?;
        args.extend(["-p", package]);
    }
    Ok(args)
}

/// `cargo xtask check-cpu`: the CPU-twin evidence, needing neither slangc nor a GPU.
pub(crate) fn check_cpu() -> Result<(), String> {
    let root = workspace_root()?;
    run_direct(&root, "cargo", &cpu_prebuild_args()?)?;
    // Counted: `cargo test` exits 0 with no test at all, so a package whose tests vanished (or were
    // all marked `#[ignore]`) must fail here instead of passing. The twin tests are also required by name:
    // the count passes while a sibling test of the package still runs.
    for args in CPU_TESTS {
        let (_, stdout) = run_counted_captured(&root, args)?;
        let package = cpu_test_package(args)
            .ok_or_else(|| format!("check-cpu: no `-p <package>` in the call {args:?}"))?;
        check_cpu_output(package, &stdout)?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "tests/cpu_pins.rs"]
mod cpu_pins_tests;

pub(crate) fn check_feature(area: Option<&str>) -> Result<(), String> {
    let root = workspace_root()?;
    let area = area.ok_or("check-feature needs an area")?;
    match area {
        "macro" => run_direct(&root, "cargo", &["test", "-p", "gust-compute-macros"]),
        "core" => {
            run_direct(&root, "cargo", &["test", "-p", "gust-compute", "--lib"])?;
            run_direct(
                &root,
                "cargo",
                &["test", "-p", "gust-compute", "--test", "diagnostics"],
            )
        }
        "wgpu" => verify(VerifyMode::Gpu, false),
        "gpu-smoke" => run_direct(
            &root,
            "cargo",
            &["test", "-p", "gust-compute-wgpu", "--lib"],
        ),
        "gpu-semantics" => {
            for test in GPU_SEMANTICS_TESTS {
                run_direct(
                    &root,
                    "cargo",
                    &["test", "-p", "gust-compute-wgpu", "--test", test],
                )?;
            }
            Ok(())
        }
        "gpu-runtime" => run_direct(
            &root,
            "cargo",
            &[
                "test",
                "-p",
                "gust-compute-wgpu",
                "--test",
                "reflection",
                "--test",
                "limits",
                "--test",
                "typed",
                "--test",
                "graph",
                "--test",
                "subgroup",
                "--test",
                "capabilities",
            ],
        ),
        "reflection" => {
            prepare_helper(&root, None)?;
            for args in REFLECTION_TESTS {
                run_direct(&root, "cargo", args)?;
            }
            Ok(())
        }
        "loops" => {
            run_counted(&root, &["test", "-p", "gust-compute-macros", "loops"])?;
            run_direct(
                &root,
                "cargo",
                &["test", "-p", "gust-compute-wgpu", "--test", "loops"],
            )
        }
        "result" => {
            run_counted(
                &root,
                &["test", "-p", "gust-compute-macros", "--", "result"],
            )?;
            run_direct(
                &root,
                "cargo",
                &["test", "-p", "gust-compute-wgpu", "--test", "result"],
            )
        }
        "map" => {
            run_direct(
                &root,
                "cargo",
                &["test", "-p", "gust-compute", "--lib", "map::"],
            )?;
            run_counted(
                &root,
                &["test", "-p", "gust-compute-macros", "--lib", "map_tests"],
            )?;
            // The parallel CPU map (m7.c, D119): the runner's unit tests and the integration tests of the thread
            // count, the lowest failing index and the bit equality with one thread. Counted: no adapter is needed.
            run_counted(
                &root,
                &["test", "-p", "gust-compute", "--lib", "cpu::parallel"],
            )?;
            run_counted(&root, &["test", "-p", "gust-compute", "--test", "parallel"])?;
            run_direct(
                &root,
                "cargo",
                &[
                    "test",
                    "-p",
                    "gust-compute-wgpu",
                    "--test",
                    "map",
                    "--test",
                    "gpu_vec",
                    "--test",
                    "device_options",
                    "--test",
                    "limits",
                ],
            )
        }
        "dispatch" => {
            // The macros: each module is its own call, so a module that lost its tests fails by itself.
            for module in DISPATCH_MACRO_MODULES {
                run_counted(
                    &root,
                    &["test", "-p", "gust-compute-macros", "--lib", module],
                )?;
            }
            // Extent and the dispatch types of gust (the recording device, the extent of a call, the CPU
            // invocations of a multi-dimensional extent).
            for filter in DISPATCH_CORE_FILTERS {
                run_counted(&root, &["test", "-p", "gust-compute", "--lib", filter])?;
            }
            // The GPU tests, one binary per call: a binary that ran no test fails by itself.
            for test in DISPATCH_GPU_TESTS {
                run_counted(&root, &["test", "-p", "gust-compute-wgpu", "--test", test])?;
            }
            Ok(())
        }
        "workgroup" => {
            run_counted(
                &root,
                &["test", "-p", "gust-compute-macros", "--lib", "workgroup"],
            )?;
            run_counted(&root, &["test", "-p", "gust-compute", "--lib", "workgroup"])?;
            run_direct(
                &root,
                "cargo",
                &["test", "-p", "gust-compute-wgpu", "--test", "workgroup"],
            )
        }
        "algo" => run_counted(&root, &["test", "-p", "gust-algo"]).map(drop),
        "vectors" => {
            let mut macros = vec!["test", "-p", "gust-compute-macros", "--"];
            macros.extend(VECTOR_MACRO_FILTERS);
            run_counted(&root, &macros)?;
            run_counted(&root, &["test", "-p", "gust-compute", "--lib", "math::"])?;
            run_counted(
                &root,
                &[
                    "test",
                    "-p",
                    "gust-compute",
                    "--test",
                    "diagnostics",
                    "--",
                    "vectors_golden",
                    "products_golden",
                ],
            )?;
            export_golden_spirv(&root, "vectors", &VECTOR_GOLDEN_STEMS, &VECTOR_GOLDEN_SPIRV)?;
            run_counted(
                &root,
                &["test", "-p", "gust-compute-wgpu", "--test", "vectors"],
            )
            .map(drop)
        }
        "uniforms" => {
            let mut macros = vec!["test", "-p", "gust-compute-macros", "--"];
            macros.extend(UNIFORM_MACRO_FILTERS);
            run_counted(&root, &macros)?;
            run_counted(
                &root,
                &["test", "-p", "gust-compute", "--test", "uniforms_twin"],
            )?;
            run_counted(
                &root,
                &[
                    "test",
                    "-p",
                    "gust-compute",
                    "--test",
                    "diagnostics",
                    "--",
                    "uniforms_golden",
                ],
            )?;
            export_golden_spirv(
                &root,
                "uniforms",
                &UNIFORM_GOLDEN_STEMS,
                &UNIFORM_GOLDEN_SPIRV,
            )?;
            run_counted(
                &root,
                &["test", "-p", "gust-compute-wgpu", "--test", "uniforms"],
            )?;
            // The uniform cases of the typed-call and graph tests (m6.u1): their names say `uniform`.
            run_counted(
                &root,
                &[
                    "test",
                    "-p",
                    "gust-compute-wgpu",
                    "--test",
                    "typed",
                    "--test",
                    "graph",
                    "--",
                    "uniform",
                ],
            )
            .map(drop)
        }
        "examples" => verify(VerifyMode::Examples, false),
        "artifacts" => verify(VerifyMode::Artifacts, false),
        "full" => verify(VerifyMode::Full, true),
        _ => Err(format!("unknown feature area `{area}`")),
    }
}

pub(crate) fn check_workspace() -> Result<(), String> {
    let root = workspace_root()?;
    run_direct_args(&root, "cargo", &workspace_test_args())
}

pub(crate) fn check_format() -> Result<(), String> {
    run_direct(
        &workspace_root()?,
        "cargo",
        &["fmt", "--all", "--", "--check"],
    )
}

pub(crate) fn check_lints() -> Result<(), String> {
    let root = workspace_root()?;
    run_direct(
        &root,
        "cargo",
        &[
            "clippy",
            "--locked",
            "--workspace",
            "--all-targets",
            "--",
            "-D",
            "warnings",
        ],
    )?;
    // `tests/debug_assert.rs` is `test = false`, which `--all-targets` skips (m14.g3a1).
    run_direct(&root, "cargo", &DEBUG_ASSERT_CLIPPY)
}

pub(crate) fn check_changed() -> Result<(), String> {
    let paths = changed_paths()?;
    if paths.is_empty() {
        println!("No changed files; suggested check: cargo xtask check-fast");
        return Ok(());
    }
    println!("Changed files:");
    for path in &paths {
        println!("  {path}");
    }
    for check in select_changed_checks(&paths) {
        match check {
            ChangedCheck::Fast => {
                println!("Selected check: cargo xtask check-fast");
                verify(VerifyMode::Fast, false)?;
            }
            ChangedCheck::Feature(area) => {
                println!("Selected check: cargo xtask check-feature {area}");
                check_feature(Some(area))?;
            }
            ChangedCheck::Workspace => {
                println!("Selected check: cargo xtask check-workspace");
                check_workspace()?;
            }
        }
    }
    Ok(())
}

#[derive(Debug, PartialEq, Eq)]
enum ChangedCheck {
    Fast,
    Feature(&'static str),
    Workspace,
}

fn select_changed_checks(paths: &[String]) -> Vec<ChangedCheck> {
    if paths.is_empty() {
        return Vec::new();
    }
    let has = |prefix: &str| paths.iter().any(|path| path.starts_with(prefix));
    let any = |needles: &[&str]| {
        paths
            .iter()
            .any(|path| needles.iter().any(|needle| path.contains(needle)))
    };

    if any(&[
        "Cargo.toml",
        "Cargo.lock",
        "xtask/",
        ".cargo/",
        ".github/",
        ".vscode/",
        "AGENTS.md",
    ]) {
        return vec![ChangedCheck::Fast];
    }

    let mut checks = Vec::new();
    if any(&["tests/fixtures/loops", "crates/gust-wgpu/tests/loops.rs"]) {
        checks.push(ChangedCheck::Feature("loops"));
    }
    if any(&[
        "tests/fixtures/workgroup",
        "crates/gust-wgpu/tests/workgroup.rs",
        "crates/gust-macros/src/validate/barrier.rs",
        "crates/gust-macros/src/tests/workgroup.rs",
    ]) {
        checks.push(ChangedCheck::Feature("workgroup"));
    }
    // M7 areas. A specific area is added to the broader check the path already had (macro, wgpu, core), never
    // instead of it; a golden fixture alone selects only its area, as the workgroup and loops fixtures do, while
    // a fixture of another golden still selects `macro` ([`unclaimed_fixture`] below).
    let fixture = |stems: &[&str]| {
        paths.iter().any(|path| {
            path.strip_prefix("tests/fixtures/").is_some_and(|rest| {
                stems.iter().any(|stem| {
                    rest.strip_prefix(stem)
                        .is_some_and(|tail| tail.starts_with('.'))
                })
            })
        })
    };
    if has("crates/gust-algo/") || fixture(&["reduce", "scan", "compact"]) {
        checks.push(ChangedCheck::Feature("algo"));
    }
    if fixture(&["map"])
        || any(&[
            "crates/gust/src/map.rs",
            "crates/gust/src/cpu/parallel.rs",
            "crates/gust/tests/parallel.rs",
            "crates/gust-macros/src/expand/map.rs",
            "crates/gust-macros/src/tests/map.rs",
            "crates/gust-wgpu/src/map_host.rs",
            "crates/gust-wgpu/tests/map.rs",
            "crates/gust-wgpu/tests/gpu_vec.rs",
            "crates/gust-wgpu/tests/device_options.rs",
        ])
    {
        checks.push(ChangedCheck::Feature("map"));
    }
    if fixture(&["par_for", "grid"])
        || any(&[
            "crates/gust/src/dispatch",
            "crates/gust-macros/src/par_for.rs",
            "crates/gust-macros/src/tests/par_for.rs",
            "crates/gust-macros/src/tests/grid.rs",
            "crates/gust-wgpu/tests/par_for.rs",
            "crates/gust-wgpu/tests/grid.rs",
            "crates/gust-wgpu/tests/concurrency.rs",
            "crates/gust-wgpu/tests/async_readback.rs",
        ])
    {
        checks.push(ChangedCheck::Feature("dispatch"));
    }
    // A changed fixture that no fixture rule above claims (loops, workgroup, the M7 stems) is pinned by the macro
    // suite, whatever else changed: it selects `macro` even when another path selected an area first.
    let unclaimed_fixture = paths.iter().any(|path| {
        path.strip_prefix("tests/fixtures/").is_some_and(|rest| {
            !(rest.starts_with("loops")
                || rest.starts_with("workgroup")
                || ["reduce", "scan", "compact", "map", "par_for", "grid"]
                    .iter()
                    .any(|stem| {
                        rest.strip_prefix(stem)
                            .is_some_and(|tail| tail.starts_with('.'))
                    }))
        })
    });
    if has("crates/gust-macros/") || unclaimed_fixture {
        checks.push(ChangedCheck::Feature("macro"));
    }
    if any(&[
        "crates/gust/src/reflect/",
        "reflect.rs",
        "reflection.rs",
        "scripts/probes/",
    ]) {
        checks.push(ChangedCheck::Feature("reflection"));
    }
    if has("crates/gust-wgpu/") {
        checks.push(ChangedCheck::Feature("wgpu"));
    }
    if has("crates/gust/")
        && !has("crates/gust/src/reflect/")
        && !any(&["reflect.rs", "reflection.rs"])
    {
        checks.push(ChangedCheck::Feature("core"));
    }
    // The examples that depend on gust-algo (component-pool) are built and tested beside the crate's own area.
    if has("examples/") || has("generated-wgpu/") || has("crates/gust-algo/") {
        checks.push(ChangedCheck::Feature("examples"));
    }
    if checks.is_empty() {
        vec![ChangedCheck::Workspace]
    } else {
        checks
    }
}

#[cfg(test)]
#[path = "tests/check_routing.rs"]
mod check_routing_tests;

#[cfg(test)]
#[path = "tests/feature_areas.rs"]
mod feature_areas_tests;

pub(crate) fn status() -> Result<(), String> {
    let root = workspace_root()?;
    println!("Repository: {}", root.display());
    print_command(&root, "git", &["status", "--short", "--branch"])?;
    if let Ok(text) = fs::read_to_string(root.join("docs/development/STATUS.md")) {
        let active = text.lines().find(|line| line.starts_with("## Active:"));
        if let Some(active) = active {
            println!("{active}");
        }
        for line in text.lines().skip_while(|line| !line.starts_with("```text")) {
            println!("{line}");
            if line == "```" {
                break;
            }
        }
    }
    if let Ok(text) = fs::read_to_string(root.join(".ai/VALIDATION.json")) {
        println!("Validation: {}", compact_validation_summary(&text));
    }
    println!("Suggested clean-tree check: cargo xtask check-fast");
    Ok(())
}

/// Reports tool readiness and fails when a required tool is missing. `--smoke` also compiles
/// a hand-written Slang kernel to WGSL and SPIR-V and validates the SPIR-V.
pub(crate) fn doctor(args: &[String]) -> Result<(), String> {
    let smoke = match args {
        [] => false,
        [flag] if flag == "--smoke" => true,
        _ => return Err("doctor takes only `--smoke`".into()),
    };
    let mut missing = Vec::new();
    println!("Toolchain doctor:");
    for command in ["cargo", "rustc", "slangc"] {
        if command_exists(command) {
            println!("  {command}: found");
        } else {
            println!("  {command}: missing");
            missing.push(command);
        }
    }
    println!(
        "  spirv-val: {}",
        if command_exists("spirv-val") {
            "found"
        } else {
            "missing (needed for artifacts/full)"
        }
    );
    match workspace_root().and_then(|root| prepare_helper(&root, None)) {
        Ok(()) => println!("  gust-slang-reflect: ready"),
        Err(error) => {
            println!("  gust-slang-reflect: not ready ({error})");
            missing.push("gust-slang-reflect");
        }
    }
    println!(
        "  Vulkan/wgpu adapter: run `cargo xtask check-feature gpu-smoke` for a cheap runtime check"
    );
    if !missing.is_empty() {
        return Err(format!(
            "required tools missing or not ready: {}",
            missing.join(", ")
        ));
    }
    if smoke {
        doctor_smoke(&workspace_root()?)?;
    } else {
        println!("  Slang compile smoke: run `cargo xtask doctor --smoke`");
    }
    Ok(())
}

pub(crate) fn list_tests() -> Result<(), String> {
    let root = workspace_root()?;
    let output = run_capture(
        workspace_command("cargo")
            .args(["test", "--workspace", "--", "--list"])
            .current_dir(&root),
        "cargo test -- --list",
    )?;
    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).into_owned());
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut total_tests = 0usize;
    let mut doctests = 0usize;
    let mut ignored_examples = 0usize;
    for line in stdout.lines() {
        if line.ends_with(": test") {
            total_tests += 1;
            if line.contains("tests::") && line.contains("example validation") {
                ignored_examples += 1;
            }
        }
        if line.contains(" - (line ") {
            doctests += 1;
        }
    }
    println!("cargo test --workspace -- --list");
    println!("  listed Rust tests: {total_tests}");
    println!("  listed doctests: {doctests}");
    println!("  example tests are ignored by attribute and run by `cargo xtask check-examples`");
    println!(
        "  categories: macro golden/rejection, core bridge/reflection, wgpu GPU/runtime, ignored examples, doctests"
    );
    if ignored_examples > 0 {
        println!("  ignored example test-name matches in list: {ignored_examples}");
    }
    Ok(())
}

pub(crate) fn explain_check(area: Option<&str>) -> Result<(), String> {
    println!("{}", explanation(area)?);
    Ok(())
}

/// The text `explain-check` prints for `area`, or the refusal for an unknown one.
pub(crate) fn explanation(area: Option<&str>) -> Result<&'static str, String> {
    let area = area.unwrap_or("all");
    let message = match area {
        "macro" => "macro: validator/emitter/golden changes; fastest compiler-front-end proof",
        "core" => {
            "core: ABI, Slang bridge, reflection parser, diagnostic mapping, SPIR-V structure helpers"
        }
        "wgpu" => "wgpu: all runtime/GPU integration tests; about 10s on this machine",
        "gpu-smoke" => "gpu-smoke: wgpu crate unit tests only; cheap runtime/cache sanity",
        "gpu-semantics" => {
            "gpu-semantics: semantics/numeric/option/loops/struct assignment GPU differential tests, the known-mismatch ledger and the scalar coretests"
        }
        "gpu-runtime" => {
            "gpu-runtime: reflection gate, cache/runtime mismatch tests, launch-limit checks and buffer layout assertions, typed calls and derived graph edges, device capabilities (a kernel's `requires` and `target` against the device, m8.w1; the build's default capability set, m8.w2)"
        }
        "reflection" => {
            "reflection: native Slang helper + core/wgpu reflection contract + the naga layout gate (the WGSL of every golden against the descriptors' layouts)"
        }
        "loops" => "loops: bounded-loop golden/rejection test plus real-GPU loop differential test",
        "result" => {
            "result: Result lowering/match regressions plus WGSL, SPIR-V, and real-GPU Result tests"
        }
        "map" => {
            "map: the map calls of `#[gpu_fn]` on a function and their device side: gust::map unit tests, the gust-macros map tests (expansion, diagnostics and the golden of the generated kernels), the parallel CPU map of m7.c (the gust::cpu::parallel unit tests and crates/gust/tests/parallel.rs: thread count, bit equality with one thread, the lowest failing index; counted, no adapter needed), the map calls on the GPU against their CPU twins (crates/gust-wgpu/tests/map.rs), then GpuVec and the buffer pool, device options and adapter choice, and the launch and buffer limits on the GPU"
        }
        "dispatch" => {
            "dispatch: multi-dimensional dispatch and `par_for!` (m7.p, m7.d), each call counted so that a missing test file fails by itself: the gust-macros tests `par_for_tests::` (expansion, golden, export records, GUST-E0719 and E0720) and `grid_tests::` (the multi-dimensional kernels and their golden), the gust library tests of Extent (the `dispatch::` module, the CPU buffer sized by the extent and the CPU invocations of a two- and three-dimensional extent, each filter its own counted call), then crates/gust-wgpu/tests/par_for.rs, grid.rs, concurrency.rs and async_readback.rs on the first Vulkan adapter"
        }
        "workgroup" => {
            "workgroup: workgroup shared memory, the workgroup barrier and the local and group ids (m7.g1): the gust-macros workgroup tests (validator rules, expansion, the golden of the generated kernels, one rejection per diagnostic), the gust unit tests of the Workgroup runtime type, then crates/gust-wgpu/tests/workgroup.rs on the first Vulkan adapter (a block reduce against an independent host sum, the derived ids, the barrier in the SPIR-V validated with spirv-val and in the WGSL)"
        }
        "algo" => {
            "algo: the device-resident algorithms of gust-algo (m7.r1 reduce, m7.r2 scan and sum_wrapping, m7.r3 compaction): the schedule and bound arithmetic, the goldens of the reduce, scan and compact kernels and the CPU twins against independent references (no adapter needed), then the same cases on the first Vulkan adapter with the per-level float bound asserted, the dispatch counts of a scan and of a compaction, the empty and over-limit inputs and the pooled buffers"
        }
        "vectors" => {
            "vectors: the vector and matrix types (M6): the gust-macros tests of the types, products and negation, the gust::math unit tests, the vectors and products goldens on slangc, their SPIR-V (made here from the goldens, since no example uses a vector) validated with spirv-val for Vulkan 1.2 with an informational OpCopyLogical count, as check-artifacts does too; then the GPU tests of crates/gust-wgpu/tests/vectors.rs"
        }
        "uniforms" => {
            "uniforms: the uniform parameters (M6): the gust-macros tests of Uniform<T>, Std140 and ConstantBuffer, the uniforms_twin test, the uniforms golden on slangc and its SPIR-V validated as for vectors, then the GPU tests of crates/gust-wgpu/tests/uniforms.rs and the uniform cases of the typed and graph tests"
        }
        "examples" => {
            "examples: every example test (ordinary and ignored, `--include-ignored`; a package that runs no test fails) and example binaries; use for major behavior confidence"
        }
        "artifacts" => {
            "artifacts: example binaries plus exported SPIR-V validation (the examples' files and the goldens of vectors, products, uniforms, map, grid, workgroup, par_for, reduce, scan and compact, compiled here one section at a time), each module with an informational OpCopyLogical count (never a failure)"
        }
        "full" => {
            "full: release evidence (the Full mode of verify, as `cargo xtask check-full [--skip-web]`): everything above, check-dual in full mode, the artifact export with spirv-val, then the whole check-precompiled and check-web; writes .ai/VALIDATION.json, with `skipped_checks` naming a check that --skip-web left out"
        }
        "changed" => "changed: route dirty files to the cheapest likely sufficient check",
        "workspace" => {
            "workspace: non-example workspace tests via --exclude; example tests stay in check-examples"
        }
        "format" => "format: rustfmt only",
        "lints" => "lints: strict Clippy over workspace/all targets",
        "lint" => {
            "lint: no tracked shell scripts (D27) and no machine-specific paths in tracked text (home paths include WSL spellings), and every committed `compiler` and `slang` tag of the reflection documents and artifact manifests (examples included) equals SLANG_PIN, and so does the tag of every `{` line (one reflection document each) of the probe expectations `testdata/**/expected.txt`; a tagged file that is not UTF-8 text, or holds a NUL, is a problem, not a skip; also part of check-fast"
        }
        "docs-check" => {
            "docs-check: relative Markdown links resolve to project files (anchors and external links are not checked), no merge-conflict markers, DECISIONS ids unique and increasing; also part of check-fast"
        }
        "check-arch" => {
            "check-arch: per-crate dependency allow-list (D02), no IR module or file outside future/, no SPIR-V library in the compiler crates; also part of check-fast"
        }
        "check-ui" => {
            "check-ui: cargo check of each tests/ui fixture crate; a crate with an expected.txt must fail with exactly one error satisfying every key (`code: none` names a macro error without a rustc code and needs a `message:`), or, with `build-error:` lines instead, must fail in the build script of gust with those texts in cargo's stderr; an env.txt gives a fixture its own environment variables (for example GUST_PROFILE=native, set after the workspace's dev); also part of check-fast and the Unit suite"
        }
        "check-cpu" => {
            "check-cpu: `cargo test --locked` of the examples with a CPU twin (vector-add, polynomial, signal-pipeline, particle-step, typed-pipeline, atomic-counter, staged-graph, component-pool, map-chain, texture-threshold, shape-bench, hash-rng, polar-transform, buffer-handoff, mc-histogram, field-relax, cell-bins, walker-steer, walker-transport, walker-life, event-drain, task-basics, batch-basics), running the non-ignored twin tests against the host references (a package that runs no test fails, and each package's twin tests and derivation-domain guard must be reported `ok` by name); needs neither slangc nor a GPU; a step of the Unit suite"
        }
        "check-dual" => {
            "check-dual: the dual test build (`--cfg gust_dual`, D26) and its cross-crate proof, with one target directory per build state (<target>/dual with the cfg, <target>/dual-nocfg without it, <target>/dual-native for E5): tests/dual is formatted (`cargo fmt --check`) and passes clippy with -D warnings (the root fmt and CI clippy do not reach that workspace), as do vector-add and polynomial with the cfg (CI's clippy compiles their dual code out); the workspace builds with the cfg; in tests/dual a consumer's test (E1) and production binary (E3) each fail with exactly one E0277 for the missing CPU twin of the dependency `kernel-lib` without the cfg, and with it (E2) the test passes; a production binary that dispatches a module routed to the CPU (E4: `GUST_ROUTE__kernel_lib__physics=cpu`, no cfg) builds and runs on `gust::cpu::CpuDevice`, and the same source without the route fails with exactly one E0277 (E4-control). Without `--check-only` it then runs `cargo run` of vector-add and polynomial with the cfg, which must print the `CPU twin: matches (N elements, max ULP k)` line (polynomial also the twin's time beside run_cpu's), and of vector-add without the cfg, which must not mention the twin; that part needs a Vulkan GPU, and `check-full` runs it; `--check-only` builds those three binaries in the same states first, so `--runs-only` (only the three runs, not combinable with `--check-only`) compiles nothing and prints any `Compiling` line it does see, then cargo's `Finished` line; a run whose cargo prints no `Finished` line fails the step (each step sets CARGO_TERM_QUIET and CARGO_TERM_VERBOSE to false; `GUST_DUAL_VERBOSE=1` is a measurement aid, off by default, that sets CARGO_TERM_VERBOSE to true on every step but the example runs and the cargo tree step, so cargo's Dirty lines show why a step rebuilds and its Fresh lines what did not; the captured Fail and Routed steps print only Dirty lines). Refuses to run while RUSTFLAGS, CARGO_ENCODED_RUSTFLAGS or CARGO_BUILD_RUSTFLAGS is set (it delivers the cfg through CARGO_ENCODED_RUSTFLAGS). `--check-only` is the CPU-only mode CI runs; `--check-only --narrow` (D417, provisional, opt-in) leaves out the workspace build with the cfg and keeps every other step, which use only tests/dual, vector-add, polynomial and tests/precompiled, for the light gate's touched-based form only (D417); it does not prove that other crates, examples and test targets compile under --cfg gust_dual, and it is no substitute for the default; it needs cargo only"
        }
        "check-cpu-target" => {
            "check-cpu-target: the production CPU target (D21, D51) on the fixture workspace tests/cpu-target, with cargo only (no slangc, no GPU), in <target>/cpu-target, cpu-target-dual and cpu-target-flip: E-a builds `app` in release under GUST_PROFILE=cpu and runs it (one `CPU target: matches` line per kernel, the `CPU target: map calls match (..)` line of the map case (which includes the parallel map of m7.c) and the `CPU target: par_for calls match (..)` line of the par_for case, each exactly once, the final line); E-b scans that binary for slangc, gust-slang-reflect, wgpu and vulkan (any letter case, with a control string) and reads `cargo tree -e features -p app`; E-c builds and runs it under cpu with --cfg gust_dual; E-d to E-g judge the four refusals on tests/cpu-target/e-*-expected.txt (E-e is the E0080 of gust-wgpu's require_gpu_target); E-h flips the profile cpu, unset, cpu, unset, cpu, unset in one directory; E-i runs cargo test -p kernels under cpu. Stops at the first failing step and names it. The Cpu suite is this command; CI's unit job runs it"
        }
        "check-routing" => {
            "check-routing: the routing driver (m8.r2, D65 to D67, D137) on the fixture workspace tests/routing, copied to <target>/routing-scratch and built in <target>/routing-fixture: plain cargo gives the macro's source defaults; seven gust.toml and profile states give the same targets in the probe, in routes.json and in a golden table, and a rerun gives the same bytes; nine bad gust.toml files are refused with exit 2, file, line and tag before cargo starts; `cargo gust test` passes where plain `cargo test` fails with the E0277 \"cannot run the kernel\" and `cargo gust run` runs the CPU-routed kernel; the route variable is flipped unset, set and defaulted in one warm target directory, in both directions twice (with the macro's route tracking removed the flip case must fail: run `--case flip` against that macro by hand); the fixture is rustfmt-clean and passes clippy with -D warnings per package under its own route (the lint case, also in `--check-only`); without `--check-only` the GPU-routed kernel also runs on the adapter the machine has (named in the output; needs slangc, its helper and Vulkan) and fails to compile when routed to the CPU, and handle-app (one source that calls the kernel through a RoutedDevice, m9.h1) is built and run under both routes and must print Gpu and then Cpu with the same values (the printed target is the build's own fact, `DESCRIPTOR.target`; the run itself needs the adapter, so `--check-only`, which CI runs, proves the CPU route by compiling and linting it, not by running it). `--check-only` is the mode CI runs; it needs cargo only"
        }
        "check-share" => {
            "check-share: shared GPU modules (m14.g1inc, provisional) on the fixture workspace tests/share, copied to <target>/share-scratch and built in <target>/share-fixture with cargo only (no GPU, no slangc): the content keys of two importers of one `lib` module are printed by the leaf crate; a helper edit changes both keys and, with no clean between builds, logs `Compiling` for the fixture crates only (R5); a comment-only edit that keeps the line numbers leaves both keys equal; a refused construct (`let bad = &a;`) in the shared file gives exactly one GUST diagnostic, at that file and token (R2); a type error there (`let bad: u32 = 1.5f32;`) gives exactly one rustc error, at that file and token (R1)"
        }
        "bless" => {
            "bless: reruns the Slang golden tests with BLESS_GOLDEN=1, which rewrites changed fixtures and fails with the diff; review before committing"
        }
        "test" => {
            "test: `cargo xtask test --suite Unit|Cpu|Slangc|Spirv|Reflect|Gpu|Full` runs one evidence tier of VALIDATION.md"
        }
        "all" => {
            "known areas: macro, core, wgpu, gpu-smoke, gpu-semantics, gpu-runtime, reflection, loops, result, vectors, uniforms, map, dispatch, workgroup, algo, examples, artifacts, full, changed, workspace, format, lints, lint, docs-check, check-arch, check-ui, check-cpu, check-dual, check-cpu-target, check-share, bless, test"
        }
        _ => return Err(format!("unknown check area `{area}`")),
    };
    Ok(message)
}

/// `export-artifacts [--hash-manifest PATH] [--compare PATH]`. The dispatcher in `main.rs` calls this without the
/// arguments, so they are read from the process arguments here (`cargo xtask export-artifacts ...`).
pub(crate) fn export_artifacts() -> Result<(), String> {
    let args = env::args().skip(2).collect::<Vec<_>>();
    export_artifacts_with(&args)
}

/// Runs every example, which exports its Slang, WGSL and SPIR-V to `generated-wgpu/`. With `--hash-manifest PATH`
/// or `--compare PATH` the `.slang`, `.rs`, `.wgsl` and `.spv` files of that directory are deleted first (so a stale
/// file cannot survive), and afterwards the SHA-256 of each is written to PATH (sorted) and/or compared with the
/// manifest at PATH,
/// which fails on any missing, unexpected or changed file. The byte-identical gate of mx.p0 (plan section 2.3).
pub(crate) fn export_artifacts_with(args: &[String]) -> Result<(), String> {
    let options = ExportOptions::parse(args)?;
    let root = workspace_root()?;
    let directory = root.join("generated-wgpu");
    if options.hashes() {
        clear_exports(&directory)?;
    }
    // The examples of `NO_EXPORT_EXAMPLES` (the shape bench, hash-rng, polar-transform, buffer-handoff, mc-histogram, field-relax, cell-bins, walker-steer, walker-transport, walker-life, event-drain, task-basics) export nothing, so a GPU smoke of them
    // here would only slow the export down (`verify` still runs them).
    for example in EXAMPLES
        .iter()
        .filter(|example| !NO_EXPORT_EXAMPLES.contains(example))
    {
        println!("Exporting artifacts via {example}");
        run_direct(&root, "cargo", &["run", "--quiet", "-p", example])?;
    }
    if options.hashes() {
        let manifest = hash_manifest(&directory)?;
        let recorded = manifest.lines().count();
        if let Some(path) = &options.hash_manifest {
            fs::write(path, &manifest).map_err(|error| format!("{}: {error}", path.display()))?;
            println!(
                "Wrote the hash manifest of {recorded} exports to {}",
                path.display()
            );
        }
        if let Some(path) = &options.compare {
            let baseline =
                fs::read_to_string(path).map_err(|error| format!("{}: {error}", path.display()))?;
            compare_manifests(&baseline, &manifest)?;
            println!(
                "The {recorded} exports equal the baseline manifest {}",
                path.display()
            );
        }
    }
    Ok(())
}

pub(crate) fn measure_tests(args: &[String]) -> Result<(), String> {
    let root = workspace_root()?;
    let mut json_path = None;
    let mut command_args = Vec::new();
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--json" => {
                index += 1;
                json_path = Some(PathBuf::from(args.get(index).ok_or("--json needs a path")?));
            }
            other => command_args.push(other.to_owned()),
        }
        index += 1;
    }
    let commands = if command_args.is_empty() {
        let mut workspace = vec!["cargo".to_owned()];
        workspace.extend(workspace_test_args());
        vec![
            vec![
                "cargo".into(),
                "test".into(),
                "-p".into(),
                "gust-compute-macros".into(),
            ],
            vec![
                "cargo".into(),
                "test".into(),
                "-p".into(),
                "gust-compute".into(),
                "--lib".into(),
            ],
            vec![
                "cargo".into(),
                "test".into(),
                "-p".into(),
                "gust-compute-wgpu".into(),
            ],
            workspace,
        ]
    } else {
        vec![command_args]
    };
    let mut records = Vec::new();
    for command in commands {
        if command.is_empty() {
            return Err("measure-tests command cannot be empty".into());
        }
        println!("== {}", command.join(" "));
        let start = Instant::now();
        let status = workspace_command(&command[0])
            .args(&command[1..])
            .current_dir(&root)
            .status()
            .map_err(|error| format!("could not launch {}: {error}", command[0]))?;
        let elapsed = start.elapsed().as_millis();
        let exit = status.code().unwrap_or(-1);
        println!("elapsed_ms={elapsed} exit={exit}");
        records.push((command.join(" "), elapsed, exit));
        if !status.success() {
            return Err(format!("{} failed", command.join(" ")));
        }
    }
    if let Some(path) = json_path {
        let mut json = String::from("{\n  \"schema_version\": 1,\n  \"measurements\": [\n");
        for (index, (command, elapsed, exit)) in records.iter().enumerate() {
            if index != 0 {
                json.push_str(",\n");
            }
            json.push_str(&format!(
                "    {{ \"command\": {}, \"elapsed_ms\": {elapsed}, \"exit_code\": {exit} }}",
                json_string(command)
            ));
        }
        json.push_str("\n  ]\n}\n");
        fs::write(path, json).map_err(|error| error.to_string())?;
    }
    Ok(())
}

pub(crate) fn hook_format_rust_after_edit() -> Result<(), String> {
    let mut input = String::new();
    io::stdin()
        .read_to_string(&mut input)
        .map_err(|error| error.to_string())?;
    if !input.contains("PostToolUse") || !input.contains(".rs") {
        return Ok(());
    }
    let edit_tool = [
        "create_file",
        "replace_string_in_file",
        "multi_replace_string_in_file",
        "insert_edit_into_file",
        "edit_file",
        "apply_patch",
    ]
    .iter()
    .any(|tool| input.contains(tool));
    if edit_tool {
        run_direct(&workspace_root()?, "cargo", &["fmt", "--all"])?;
    }
    Ok(())
}

pub(crate) fn self_test() -> Result<(), String> {
    require_command("cargo")?;
    require_command("rustc")?;
    require_command("slangc")?;
    let root = workspace_root()?;
    let mut checks = Vec::new();
    run_checked(&root, &mut checks, "rustc", &["--version"])?;
    if checks.len() != 1 || !checks[0].stdout.contains("rustc") {
        return Err("command capture self-test failed".into());
    }
    println!("PASS: xtask command capture and tool lookup work.");
    Ok(())
}

/// `$CARGO_HOME`, or `~/.cargo`.
pub(crate) fn cargo_home() -> Option<PathBuf> {
    env::var_os("CARGO_HOME").map(PathBuf::from).or_else(|| {
        env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" })
            .map(|home| PathBuf::from(home).join(".cargo"))
    })
}

/// The names of `tests` that `stdout` of `cargo test` does not report as `ok`.
pub(crate) fn tests_not_ok<'a>(stdout: &str, tests: &[&'a str]) -> Vec<&'a str> {
    let stdout = without_colors(stdout);
    tests
        .iter()
        .copied()
        .filter(|name| {
            let wanted = format!("test {name} ... ok");
            !stdout.lines().any(|line| line.trim() == wanted)
        })
        .collect()
}

#[cfg(test)]
#[path = "tests/dual.rs"]
mod dual_tests;
