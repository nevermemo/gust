use crate::{
    arch::check_arch,
    checks::{check_cpu, check_feature, tests_not_ok},
    cpu_target::check_cpu_target,
    difftest::check_difftest,
    docs::docs_check,
    gpu_jobs::{
        DEFAULT_GPU_JOBS, route_step_label, run_parallel_gpu_suite, run_parallel_route_suite,
        step_label,
    },
    lint::lint,
    process::{
        require_command, run_capture, run_cargo_test_captured_env, run_cargo_test_captured_under,
        run_counted, run_counted_tool_free, run_direct, without_colors, workspace_command,
    },
    ui::check_ui,
    verify::{
        ADAPTER_INFO_ARGS, ALGO_GPU_CALL, GPU_ROUTE_CALL, GPU_ROUTE_ENV, GPU_SUITE_CALL,
        GPU_SUITE_PIN, ProfileTestRunner, VerifyMode, check_algo_gpu_counts,
        check_gpu_route_counts, check_gpu_suite_counts, check_gpu_target_profile,
        gpu_route_env_prefix, gpu_target_pin, name_adapter, prepare_helper, run_gpu_profile_suite,
        run_gpu_target, verify,
    },
    workspace::workspace_root,
};
use std::{
    path::Path,
    time::{Duration, Instant},
};

/// An evidence tier of docs/development/VALIDATION.md, runnable as one command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Suite {
    Unit,
    Cpu,
    Slangc,
    Spirv,
    Reflect,
    Gpu,
    Full,
    /// The `gust-compute-wgpu` tests with the `spirv-route` feature on, on a real adapter (m14.rsuite): the guarded
    /// SPIR-V route, which no other suite and no CI job with a hardware adapter runs. Opt-in by name only: it is not part
    /// of `Gpu`, `Full`, `check-full`, any default `xtask test` run or CI (the non-required lavapipe job `spirv-route`
    /// runs the same call on a software adapter). Listed last for that reason.
    GpuRoute,
}

/// Runs a `cargo test` call in a directory, under a `GUST_PROFILE` when one is given, and returns its totals and
/// captured standard output ([`run_cargo_test_captured_under`]).
type TestRunner<'a> = ProfileTestRunner<'a>;

/// A `cargo test` call whose output must report each test of `names` as `ok` (`test <name> ... ok`), under `profile`
/// when it is given. The name is the one libtest prints, module path included, so a renamed, moved, ignored or deleted
/// test fails the step even when other tests of the call still pass. `lines` are the beginnings of lines that the output
/// must also hold (the call has `--show-output`, so a passing test's prints are in it): the proof that the `profile`
/// reached the build, for tests that pass under any profile. A line is found when a trimmed line of the output starts
/// with it.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct NamedTests {
    pub(crate) args: &'static [&'static str],
    pub(crate) names: &'static [&'static str],
    pub(crate) profile: Option<&'static str>,
    pub(crate) lines: &'static [&'static str],
}

/// One step of a suite. Every step is an existing command or a `cargo test` call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Step {
    /// `cargo <args>` in the workspace root.
    Cargo(&'static [&'static str]),
    /// `cargo test <filter>` in the workspace root that must run at least one test (a filter that
    /// matches nothing exits 0 in cargo).
    CountedCargo(&'static [&'static str]),
    /// [`Step::CountedCargo`] in the environment of the CI job `unit`, which has no Slang, no reflection helper and no
    /// GPU driver ([`crate::process::tool_free_environment`]): the Unit doc tests that must not need them are run the
    /// way CI runs them, also on a machine that has them. `hide_vulkan` points the Vulkan loader at no driver too.
    ToolFreeCargo {
        args: &'static [&'static str],
        hide_vulkan: bool,
    },
    /// [`GPU_SUITE_CALL`] with the `test result:` lines checked against [`GPU_SUITE_PIN`], as `verify --mode gpu`
    /// does (m5.f1): the same guard, so `test --suite Gpu` cannot pass with a dropped Gpu test file.
    GpuSuite,
    /// [`GPU_ROUTE_CALL`] under [`GPU_ROUTE_ENV`], its `test result:` lines checked against `GPU_ROUTE_PIN` with exactly
    /// one ignored test (m14.rsuite). Runs in parts like [`Step::GpuSuite`]; in parts its listing is `--lib --tests`
    /// (`GPU_ROUTE_LISTING_TARGETS`, m14.rsuite2), so no example is built. The single call (`--gpu-jobs 1`) is the plain
    /// call, which cargo also builds the examples for (and `--doc` cannot be mixed with target selectors).
    GpuRoute,
    /// [`ALGO_GPU_CALL`], every test of `gust-algo`, with its `gpu::` tests required by name (`ALGO_GPU_TESTS` in
    /// verify.rs), as `verify --mode gpu` does (m7.r1). Not a Unit step: the `unit` CI job stays free of wgpu (R4.10).
    AlgoGpuSuite,
    /// A `cargo test` call with named tests required (`NamedTests`), run in the workspace root: the helper-backed
    /// tests of `cargo-gust` and its variant gate (m8.x1), and the adapter tests of `gust-bench` in the Gpu suite (m14.benchgpu).
    Named(&'static NamedTests),
    /// [`DEBUG_GPU_ARGS`] under `GUST_DEBUG=1` (m14.g3b): the `gpu_assert!` tests of `gust-compute-wgpu` on the adapter with
    /// the debug switch on, each by name, and the run-time report text in the output. The file is `test = false`, so no
    /// other step builds it (the shared target never sees the unit with the variable unset).
    DebugGpu,
    /// Prints the adapter the Gpu suite's tests will open (`adapter_info`), so a log names the device it ran on.
    NameAdapter,
    /// A tool on `PATH`; a missing tool fails the suite by name.
    RequireTool(&'static str),
    Lint,
    DocsCheck,
    CheckArch,
    /// `cargo xtask check-ui`: `cargo check` of the fixture crates under tests/ui.
    CheckUi,
    /// `cargo xtask check-cpu`: the examples' CPU-twin tests (`checks::CPU_TESTS`).
    CheckCpu,
    /// `cargo xtask check-cpu-target`: the production CPU target on the fixture `tests/cpu-target`.
    CheckCpuTarget,
    /// `cargo xtask check-difftest <args>`: the differential test harness (m5.c2). Without `--cpu-only` it needs an
    /// adapter and Slang.
    CheckDifftest(&'static [&'static str]),
    /// `cargo xtask check-feature <area>`.
    Feature(&'static str),
    /// `cargo xtask verify --mode <mode>`, recording only when the flag is set.
    Verify(VerifyMode, bool),
}

const MACROS_TESTS: Step = Step::Cargo(&["test", "--locked", "-p", "gust-compute-macros"]);
const XTASK_TESTS: Step = Step::Cargo(&["test", "--locked", "-p", "xtask"]);
const CORE_LIB_TESTS: Step = Step::Cargo(&["test", "--locked", "-p", "gust-compute", "--lib"]);
/// The `gust::cpu` runtime tests (the CPU twin's device, `ulps`, call checks). They need neither slangc nor a GPU
/// (the `gust` crate has no build script and no GPU dependency), but share the library test binary with tests that
/// do need slangc, so the name filter carves them out for the Unit suite and CI.
const CORE_CPU_TESTS: Step = Step::CountedCargo(&[
    "test",
    "--locked",
    "-p",
    "gust-compute",
    "--lib",
    "cpu::tests::",
]);
/// The `gust::artifact` tests (`verify_artifact` on the committed precompiled vector-add fixture, the identity and layout
/// negatives, `content_key` vectors). Pure: no slangc, no process, no GPU. The integration test file is whole; the
/// library tests are carved out by name and counted, as `cpu::tests::` is.
const CORE_ARTIFACT_TESTS: Step = Step::Cargo(&[
    "test",
    "--locked",
    "-p",
    "gust-compute",
    "--test",
    "artifact",
]);
/// The scalar coretests transcription on the CPU twin (m5.d3): every case of docs/development/CORETESTS.md against its
/// literal, with the id guards. Pure: no slangc, no process, no GPU (the GPU half is `check-feature gpu-semantics`).
const CORE_CORETESTS_TWIN: Step = Step::Cargo(&[
    "test",
    "--locked",
    "-p",
    "gust-compute",
    "--test",
    "coretests_twin",
]);
/// The uniforms fixture (m6.u2) compiled with rustc and run on the CPU twin against a hand reference, with the
/// `Std140V1` size and offsets of its structs. Pure: no slangc, no process, no GPU.
const CORE_UNIFORMS_TWIN: Step = Step::Cargo(&[
    "test",
    "--locked",
    "-p",
    "gust-compute",
    "--test",
    "uniforms_twin",
]);
/// The off state of the `slang-runtime` feature (D44). The workspace build unifies the feature on (the examples and the
/// self dev-dependencies ask for it), so these two calls, which build `gust` and `gust-wgpu` alone and without default
/// features, are the only observers of the bridge's cfg attributes: they fail when something the precompiled path needs
/// slips behind the feature, or when something behind the feature leaks into the off state. They need cargo only.
const OFF_STATE_CLIPPY: Step = Step::Cargo(&[
    "clippy",
    "--locked",
    "-p",
    "gust-compute",
    "-p",
    "gust-compute-wgpu",
    "--no-default-features",
    "--lib",
    "--",
    "-D",
    "warnings",
]);
const OFF_STATE_CHECK: Step = Step::Cargo(&[
    "check",
    "--locked",
    "-p",
    "gust-compute",
    "-p",
    "gust-compute-wgpu",
    "--no-default-features",
    "--lib",
]);
const CORE_ARTIFACT_UNIT_TESTS: Step = Step::CountedCargo(&[
    "test",
    "--locked",
    "-p",
    "gust-compute",
    "--lib",
    "artifact::tests::",
]);
/// The `gust::debug` tests (the debug buffer's decoding, m14.g3b, and the host twin of an asserting kernel, m14.g3a2).
/// Pure: no slangc, no GPU.
const CORE_DEBUG_TESTS: Step = Step::CountedCargo(&[
    "test",
    "--locked",
    "-p",
    "gust-compute",
    "--lib",
    "debug::tests::",
]);
const CORE_DIAGNOSTICS_TESTS: Step = Step::Cargo(&[
    "test",
    "--locked",
    "-p",
    "gust-compute",
    "--test",
    "diagnostics",
]);
/// The naga layout gate (slice mx.n): every fixture's WGSL through wgpu's own naga against the descriptors' layouts.
/// It needs slangc and the native reflection helper but no adapter, so it runs here (the CI job `slang`) as well as in
/// `check-feature reflection` and, counted in `GPU_SUITE_PIN`, in `verify --mode gpu` (the job `gpu-software`).
const NAGA_LAYOUT_GATE: Step = Step::Cargo(&[
    "test",
    "--locked",
    "-p",
    "gust-compute-wgpu",
    "--test",
    "naga_layout",
]);
/// The routed device handle without a GPU runtime (m9.h1): `RoutedDevice<NoGpu>` runs a CPU-routed kernel, refuses a
/// GPU-routed one with `Error::NoGpu`, and refuses a buffer of another handle. Counted. The GPU half is the
/// `device_handle` test of `gust-compute-wgpu` (Gpu suite, `GPU_SUITE_PIN`).
const CORE_ROUTED_HANDLE: Step = Step::CountedCargo(&[
    "test",
    "--locked",
    "-p",
    "gust-compute",
    "--test",
    "routed_handle",
]);
/// The test binaries of `gust-compute` that need neither Slang nor the helper nor an adapter, and were in no suite
/// (m8.x1, the survey of m8.p): the pixel and texture twins on the CPU device, the parallel CPU dispatch, the toolchain
/// discovery tests (one ignored child process test stays ignored). Each runs in the `unit` CI job, which has no slangc.
/// The doc tests of the crate are separate steps (see [`CORE_DOC_TESTS_TOOL_FREE`]). Counted: a filter or a deleted
/// file that leaves nothing to run fails.
const CORE_PIXEL_TWIN: Step = Step::CountedCargo(&[
    "test",
    "--locked",
    "-p",
    "gust-compute",
    "--test",
    "pixel_twin",
]);
const CORE_TEXTURES_TWIN: Step = Step::CountedCargo(&[
    "test",
    "--locked",
    "-p",
    "gust-compute",
    "--test",
    "textures_twin",
]);
const CORE_PARALLEL_TESTS: Step = Step::CountedCargo(&[
    "test",
    "--locked",
    "-p",
    "gust-compute",
    "--test",
    "parallel",
]);
const CORE_TOOLCHAIN_TESTS: Step = Step::CountedCargo(&[
    "test",
    "--locked",
    "-p",
    "gust-compute",
    "--test",
    "toolchain",
]);
/// The doc tests of `gust-compute` that need no tool (m10.k2): every one but the twelve whose examples launch slangc or
/// the native reflection helper (`slang::compile*`, `reflect::compile::compile_reflected*`,
/// `reflect::model::CompiledReflection`, `reflect::compile::CleanCompilation`, `reflect::compile::reflect` and
/// `artifact::Verified`), which the `--skip` filters (substrings of
/// the test names, nothing broader) leave out because the `unit` CI job has neither. The `compile_fail` type-safety pins
/// and the rest stay here, so the required check still guards them. The skipped twelve run in the Slangc tier, in
/// [`CORE_DOC_TESTS`]. The step names `slang-runtime` (the docs.rs feature) instead of relying on the self
/// dev-dependency. Counted, and run in the tool-free environment of the `unit` job ([`Step::ToolFreeCargo`]), so a
/// machine with Slang gets the same doc tests as the CI runner.
const CORE_DOC_TESTS_TOOL_FREE: Step = Step::ToolFreeCargo {
    args: CORE_DOC_TESTS_TOOL_FREE_ARGS,
    hide_vulkan: false,
};
const CORE_DOC_TESTS_TOOL_FREE_ARGS: &[&str] = &[
    "test",
    "--locked",
    "-p",
    "gust-compute",
    "--features",
    "slang-runtime",
    "--doc",
    "--",
    "--skip",
    "slang::compile",
    "--skip",
    "reflect::compile::compile_reflected",
    "--skip",
    "reflect::model::CompiledReflection",
    "--skip",
    "reflect::compile::CleanCompilation",
    "--skip",
    "reflect::compile::reflect",
    "--skip",
    "artifact::Verified",
];
/// The doc tests of `gust-compute-wgpu` (m10.k2) that need no adapter: the guide (programs that compile `no_run` or have
/// an empty `main`) and four others (`device::AdapterChoice`, `GpuBuffer<T>`, `GpuUniform<T>` and
/// `HeadlessDevice::read_typed_buffer_async`, whose `compile_fail` or compile-only examples never open one). Each
/// positional filter after `--` is a substring of the test names (without a space: rustdoc splits its test arguments on
/// whitespace), and a test runs if it matches any. The other doc tests
/// of the crate open an adapter (`NoAdapter` in the `unit` and `slang` CI jobs); they run in the Gpu suite, through
/// [`GPU_SUITE_CALL`], and are counted in `GPU_SUITE_PIN`. Counted, and run in the tool-free environment of the `unit`
/// job with the Vulkan loader pointed at no driver ([`Step::ToolFreeCargo`]), so a machine with Slang and a GPU gets
/// the same doc tests as the CI runner.
const WGPU_DOC_TESTS_ADAPTER_FREE: Step = Step::ToolFreeCargo {
    args: WGPU_DOC_TESTS_ADAPTER_FREE_ARGS,
    hide_vulkan: true,
};
const WGPU_DOC_TESTS_ADAPTER_FREE_ARGS: &[&str] = &[
    "test",
    "--locked",
    "-p",
    "gust-compute-wgpu",
    "--features",
    "slang-runtime",
    "--doc",
    "--",
    "guide",
    "device::AdapterChoice",
    "GpuBuffer<T>",
    "GpuUniform<T>",
    "HeadlessDevice::read_typed_buffer_async",
];
/// All doc tests of `gust-compute` (m10.k2), unfiltered: the twelve that [`CORE_DOC_TESTS_TOOL_FREE`] leaves out call
/// slangc or the native reflection helper, so this step runs in the Slangc tier, after the Unit steps.
const CORE_DOC_TESTS: Step = Step::CountedCargo(&[
    "test",
    "--locked",
    "-p",
    "gust-compute",
    "--features",
    "slang-runtime",
    "--doc",
]);
/// The name filter of the tests of `cargo-gust` that build the stored artifacts with the native helper (the one of
/// `testdata::variant` is not `#[ignore]`d, the one of `export::uniform_tests` is).
const HELPER_BUILD_TEST: &str = "the_helper_builds_the_stored_artifacts";
/// Every test of `cargo-gust` that needs neither Slang nor the helper (295 tests: 292 pass, one is ignored for the helper
/// and two are skipped by their full names with `--exact`, so a test that merely has the text in its name is not
/// dropped; the helper-backed ones are left to [`CARGO_GUST_HELPER_TESTS`] and [`CARGO_GUST_VARIANT_GATE`]).
const CARGO_GUST_TESTS: Step = Step::CountedCargo(&[
    "test",
    "--locked",
    "-p",
    "cargo-gust",
    "--",
    "--skip",
    "export::uniform_tests::the_helper_builds_the_stored_artifacts",
    "--skip",
    "testdata::variant::the_helper_builds_the_stored_artifacts",
    "--exact",
]);
/// The three helper-backed tests of `cargo-gust` (the Slangc tier: slangc and the reflection helper are on `PATH`; the
/// `#[ignore]`d two run through `--include-ignored`): the real compile step on the stored records of the export and of
/// the variant fixture, and the schema 3 output of the built helper against the committed expectations.
const CARGO_GUST_HELPER_TESTS: NamedTests = NamedTests {
    args: &[
        "test",
        "--locked",
        "-p",
        "cargo-gust",
        "--",
        "--include-ignored",
        HELPER_BUILD_TEST,
        "schema_3_output",
    ],
    names: &[
        "export::uniform_tests::the_helper_builds_the_stored_artifacts",
        "helper::tests::schema_3_output_of_the_built_helper_matches_the_committed_expectations",
        "testdata::variant::the_helper_builds_the_stored_artifacts",
    ],
    profile: None,
    lines: &[],
};
/// The `dev+subgroups` variant gate (m8.b2 R2): the variant fixture of `cargo-gust` (`testdata::variant`, six tests,
/// the helper-backed one included) under the build that selects the subgroup bodies, so the stored four artifacts and
/// the macro's selection agree under the capability as well as without it. These tests pass under any profile (they are
/// "driven by key", testdata.rs), so their `ok` lines do not show that the capability reached the build; the call has
/// `--show-output` and the output must hold the print the fixture makes of the capabilities it checked under.
const CARGO_GUST_VARIANT_GATE: NamedTests = NamedTests {
    args: &[
        "test",
        "--locked",
        "-p",
        "cargo-gust",
        "--",
        "--include-ignored",
        "--show-output",
        "testdata::variant::",
    ],
    names: &[
        "testdata::variant::the_helper_builds_the_stored_artifacts",
        "testdata::variant::the_macro_makes_today_what_the_stored_selected_bodies_are",
        "testdata::variant::the_plan_of_the_stored_records_is_the_stored_manifest_byte_for_byte",
        "testdata::variant::the_stored_manifest_reads_back_and_is_what_the_sources_give",
        "testdata::variant::the_stored_records_are_the_macros_and_carry_the_facts_of_their_bodies",
        "testdata::variant::without_the_variants_the_same_kernel_gives_a_schema_1_manifest",
    ],
    profile: Some("dev+subgroups"),
    lines: &["checked under capabilities [Subgroups]: "],
};
/// The Unit tier's differential batch (R1-13): seeds 1 to 4, 64 programs, the interpreter against the CPU twin. No
/// adapter and no Slang; it builds the generated crate (`gust` and `gust-wgpu`) with cargo.
const DIFFTEST_CPU: Step = Step::CheckDifftest(&["--cpu-only", "--seeds", "1-4"]);
/// The harness crate `tests/difftest` is a workspace of its own, so the root's `cargo fmt`, `clippy` and `test` never
/// reach it: its own format check, clippy (all targets, warnings denied) and tests (the generator, interpreter, emitter
/// and shrinker unit tests, the corpus pin and the CPU `short_circuit` test) are Unit steps of their own (m5.c2).
const DIFFTEST_FMT_ARGS: &[&str] = &[
    "fmt",
    "--manifest-path",
    "tests/difftest/Cargo.toml",
    "--",
    "--check",
];
const DIFFTEST_CLIPPY_ARGS: &[&str] = &[
    "clippy",
    "--locked",
    "--manifest-path",
    "tests/difftest/Cargo.toml",
    "--all-targets",
    "--",
    "-D",
    "warnings",
];
const DIFFTEST_TESTS_ARGS: &[&str] = &[
    "test",
    "--locked",
    "--manifest-path",
    "tests/difftest/Cargo.toml",
];
/// The fixture workspace `tests/precompiled` is a workspace of its own too (the root's fmt and clippy never reach it);
/// the CI job `precompiled` checks it with these two commands, so the Unit suite does the same and a machine's gate
/// catches what that job would (m14.s9). Not harness steps: `--skip-difftest` keeps them.
const PRECOMPILED_FMT: Step = Step::Cargo(&[
    "fmt",
    "--manifest-path",
    "tests/precompiled/Cargo.toml",
    "--all",
    "--",
    "--check",
]);
const PRECOMPILED_CLIPPY: Step = Step::Cargo(&[
    "clippy",
    "--locked",
    "--manifest-path",
    "tests/precompiled/Cargo.toml",
    "--workspace",
    "--all-targets",
    "--",
    "-D",
    "warnings",
]);
/// The benchmark workspace `bench/` is a workspace of its own as well (m14.benchfmt): the root's fmt and clippy never reach
/// it, and only `budget-kit` had a nightly check. The Unit suite checks all its members, runs the CPU tests of
/// `gust-bench` (default features; counted) and `cargo gust check` of the precompiled variant `gust-bench-pre` (the
/// stored artifacts against its sources; with `--allow-slang-mismatch`, since the `unit` CI job has no reflection helper
/// to read the installed Slang version; the hashes, strays and the artifact checks are pure Rust). Each step prints its
/// seconds like every suite step.
const BENCH_FMT: Step = Step::Cargo(&[
    "fmt",
    "--manifest-path",
    "bench/Cargo.toml",
    "--all",
    "--",
    "--check",
]);
const BENCH_CLIPPY: Step = Step::Cargo(&[
    "clippy",
    "--locked",
    "--manifest-path",
    "bench/Cargo.toml",
    "--workspace",
    "--all-targets",
    "--",
    "-D",
    "warnings",
]);
/// The 14 tests of `gust-bench` that open an adapter ("an adapter is needed"; the `gust_gpu` and `wgsl_wgpu` GPU tests),
/// by their libtest names. One list for both uses, so the two cannot drift: the Unit step skips them
/// ([`BENCH_TESTS`]) and the Gpu suite runs exactly them on the adapter ([`BENCH_GPU_TESTS`], m14.benchgpu). A new
/// adapter test of `gust_gpu.rs` or `wgsl_wgpu.rs` that calls one of the four opener patterns directly and is missing here
/// fails a unit test of xtask that reads those two files (a scan of their test modules, not a proof). A test that opens
/// the adapter some other way (through a new helper, in another file or folder) is caught by the tool-free Unit step
/// instead, which has no driver. Renaming a test takes three edits: its source, this list and the literal Unit-step pin in
/// `xtask/src/tests/suite.rs`.
pub(crate) const BENCH_ADAPTER_TESTS: [&str; 14] = [
    "gust_gpu::tests::a_cold_start_records_the_route_that_ran",
    "gust_gpu::tests::a_w6_graph_reports_a_gpu_time_for_one_run_and_for_a_repeated_batch",
    "gust_gpu::tests::a_w7_sum_is_one_batch_and_its_gpu_time_follows_the_adapter",
    "gust_gpu::tests::every_gust_stage_is_inside_its_own_bound_in_both_forms",
    "gust_gpu::tests::every_workload_passes_its_bound_on_gust_and_an_undispatched_output_fails",
    "gust_gpu::tests::pfonepass_rows_pass_the_w6_bound_and_record_the_passes_they_name",
    "gust_gpu::tests::the_bound_falls_back_to_the_looser_of_v0_and_v1_where_v1_is_not_admitted",
    "wgsl_wgpu::tests::a_w7_batch_reads_one_timestamp_pair_per_repeat",
    "wgsl_wgpu::tests::ablation_backends_flip_one_switch_and_have_their_own_ids",
    "wgsl_wgpu::tests::all_on_has_every_switch_on_and_a_fresh_vec_like_percall",
    "wgsl_wgpu::tests::each_switch_changes_exactly_what_it_claims",
    "wgsl_wgpu::tests::every_hand_stage_is_inside_its_own_bound_on_the_gpu",
    "wgsl_wgpu::tests::every_workload_passes_its_bound_on_hand_wgsl_in_both_modes",
    "wgsl_wgpu::tests::the_unchecked_rows_have_their_own_ids_and_the_host_shape_of_their_twin",
];
/// The arguments both bench test calls start with: `cargo test` of `gust-bench`, then libtest's `--exact`.
const BENCH_TEST_HEAD: [&str; 8] = [
    "test",
    "--locked",
    "--manifest-path",
    "bench/Cargo.toml",
    "-p",
    "gust-bench",
    "--",
    "--exact",
];
/// The tests above fail where no adapter exists (the `unit` CI job, the no-GPU gate stages), so this CPU step skips
/// them by name (`--exact`, so a longer test name that merely contains one is kept); the Gpu suite runs them
/// ([`BENCH_GPU_TESTS`]). The step runs in the tool-free environment of the `unit` job with the Vulkan loader pointed
/// at no driver ([`Step::ToolFreeCargo`]), so a new adapter test that misses the list fails here as it does in CI.
const BENCH_TESTS: Step = Step::ToolFreeCargo {
    args: BENCH_TESTS_ARGS,
    hide_vulkan: true,
};
/// The argv of both bench test calls from the one list: the head, then each adapter test (after `--skip` when `skip`).
/// `N` must be exactly the length that results; a wrong length fails the build (an index out of range in a constant).
const fn bench_argv<const N: usize>(skip: bool) -> [&'static str; N] {
    let mut argv = [""; N];
    let mut at = 0;
    while at < BENCH_TEST_HEAD.len() {
        argv[at] = BENCH_TEST_HEAD[at];
        at += 1;
    }
    let mut test = 0;
    while test < BENCH_ADAPTER_TESTS.len() {
        if skip {
            argv[at] = "--skip";
            at += 1;
        }
        argv[at] = BENCH_ADAPTER_TESTS[test];
        at += 1;
        test += 1;
    }
    assert!(at == N);
    argv
}
const BENCH_TESTS_ARGV: [&str; BENCH_TEST_HEAD.len() + 2 * BENCH_ADAPTER_TESTS.len()] =
    bench_argv(true);
const BENCH_TESTS_ARGS: &[&str] = &BENCH_TESTS_ARGV;
/// The same 14 tests, run on the adapter by the Gpu suite (m14.benchgpu): `--exact` with their names only, each
/// required `ok` by its libtest name, so a renamed, deleted or filtered test fails the step. The bench is the evidence
/// source of the speed decisions; before this step these tests ran in no gate.
pub(crate) const BENCH_GPU_TESTS: NamedTests = NamedTests {
    args: &BENCH_GPU_ARGV,
    names: &BENCH_ADAPTER_TESTS,
    profile: None,
    lines: &[],
};
/// How the Full mode of `verify` records the step that runs [`BENCH_GPU_TESTS`] (`.ai/VALIDATION.json`).
pub(crate) const BENCH_GPU_CHECK: &str = "test --suite Gpu (gust-bench adapter tests)";

/// Runs [`BENCH_GPU_TESTS`] on the adapter exactly as the Gpu suite's step does (the same constant, the same judging of
/// the output), for the Full mode of `verify`: one place, so the two cannot differ.
pub(crate) fn run_bench_adapter_tests(root: &Path) -> Result<String, String> {
    Step::Named(&BENCH_GPU_TESTS).run_in(root, &run_cargo_test_captured_under)?;
    Ok(format!(
        "the {} adapter tests of gust-bench passed, each by name\n",
        BENCH_ADAPTER_TESTS.len()
    ))
}
/// How the Full mode of `verify` records the step that runs [`Step::DebugGpu`] (`.ai/VALIDATION.json`).
pub(crate) const DEBUG_GPU_CHECK: &str = "test --suite Gpu (GUST_DEBUG=1 gpu_assert! tests)";

/// Runs [`Step::DebugGpu`] exactly as the Gpu suite does (the same constants, the same judging of the output), for the
/// Full mode of `verify`: one place, so the two cannot differ. Full's other cargo calls never build the `debug_assert`
/// unit (the file is `test = false`), so the variable flips no shared unit.
pub(crate) fn run_debug_adapter_tests(root: &Path) -> Result<String, String> {
    Step::DebugGpu.run_in(root, &run_cargo_test_captured_under)?;
    Ok(format!(
        "the {} gpu_assert! and gpu_log! tests of gust-compute-wgpu passed under GUST_DEBUG=1, each by name\n",
        DEBUG_GPU_TESTS.len() + DEBUG_LOG_TESTS.len()
    ))
}
/// `cargo xtask check-debug-gpu` (m15.lavadbg): [`Step::DebugGpu`] alone, with the same constants and the same judging
/// of the output as the Gpu suite and the Full mode, for the nightly list of the `gpu-software` workflow (the software
/// adapter's `GUST_DEBUG=1` evidence). Needs `slangc`, the reflection helper (prepared as `verify` does) and a Vulkan
/// adapter, and is evidence only for the adapter the test output names.
pub(crate) fn check_debug_gpu(args: &[String]) -> Result<(), String> {
    if !args.is_empty() {
        return Err("check-debug-gpu takes no arguments".to_owned());
    }
    require_command("slangc")?;
    let root = workspace_root()?;
    prepare_helper(&root, None)?;
    println!("{}", run_debug_adapter_tests(&root)?.trim_end());
    Ok(())
}

/// How the Full mode of `verify` records the clippy run of [`debug_switch_clippy_args`] (`.ai/VALIDATION.json`).
pub(crate) const DEBUG_CLIPPY_CHECK: &str =
    "clippy -D warnings under GUST_DEBUG=1 (the DebugGpu targets)";

/// The clippy call under the switch (m15.dbgbuild): exactly the packages and `--test` targets of [`DEBUG_GPU_ARGS`]
/// (the `debug_*` binaries of `gust-compute-wgpu` and gust-algo's `debug_frame`), built from that list so the two
/// cannot drift apart, with `-D warnings`. No gate lints the traced copy of a kernel body otherwise: every other clippy
/// call runs with the switch unset. It is not a workspace call on purpose: `GUST_DEBUG=1` refuses some kernels by
/// design (GUST-E0762, GUST-E0765), so a workspace build under the switch is not a goal.
pub(crate) fn debug_switch_clippy_args() -> Vec<String> {
    let mut call: Vec<String> = DEBUG_GPU_ARGS
        .iter()
        .take_while(|arg| **arg != "--")
        .map(|arg| (*arg).to_owned())
        .collect();
    call[0] = "clippy".to_owned();
    call.extend(["--", "-D", "warnings"].map(str::to_owned));
    call
}

/// Runs [`debug_switch_clippy_args`] with `GUST_DEBUG=1`, for the Full mode of `verify`.
pub(crate) fn run_debug_switch_clippy(root: &Path) -> Result<String, String> {
    let call = debug_switch_clippy_args();
    let mut command = workspace_command("cargo");
    command.env("GUST_DEBUG", "1").args(&call).current_dir(root);
    let output = run_capture(&mut command, "cargo")?;
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    // Cargo prints clippy's findings and progress on stderr; show it, and keep it in the record.
    print!("{}", String::from_utf8_lossy(&output.stdout));
    eprint!("{stderr}");
    if !output.status.success() {
        return Err(format!(
            "GUST_DEBUG=1 cargo {} failed (exit {})\n{stderr}",
            call.join(" "),
            output.status.code().unwrap_or(-1)
        ));
    }
    Ok(format!(
        "{stderr}clippy passed under GUST_DEBUG=1 on the targets of the DebugGpu step\n"
    ))
}
const BENCH_GPU_ARGV: [&str; BENCH_TEST_HEAD.len() + BENCH_ADAPTER_TESTS.len()] = bench_argv(false);
/// Its nested `cargo check` runs without `--locked`, so it relies on [`BENCH_CLIPPY`] having run first on the same lock.
const BENCH_PRE_CHECK: Step = Step::Cargo(&[
    "run",
    "--locked",
    "--quiet",
    "-p",
    "cargo-gust",
    "--",
    "check",
    "--manifest-path",
    "bench/gust-bench-pre/Cargo.toml",
    "--allow-slang-mismatch",
]);
/// The steps of the benchmark workspace `bench/` in the Unit and Slangc suites that `--skip-bench` leaves out and
/// `--only-bench` runs alone, in suite order: its format check, clippy, the tool-free tests of `gust-bench` and the
/// `cargo gust check` of `gust-bench-pre`. They are contiguous in the suite and keep their order (the check relies on
/// the clippy having run first on the same lock). The fixture workspace `tests/precompiled` is not in the group: it is
/// another workspace with a CI job of its own (`precompiled`), not part of `bench/`, so both flags leave its two steps
/// where they are. The 14 adapter tests of the Gpu suite ([`BENCH_GPU_TESTS`]) are not in it either.
pub(crate) const BENCH_UNIT_STEPS: [Step; 4] =
    [BENCH_FMT, BENCH_CLIPPY, BENCH_TESTS, BENCH_PRE_CHECK];
const DIFFTEST_FMT: Step = Step::Cargo(DIFFTEST_FMT_ARGS);
const DIFFTEST_CLIPPY: Step = Step::Cargo(DIFFTEST_CLIPPY_ARGS);
const DIFFTEST_TESTS: Step = Step::Cargo(DIFFTEST_TESTS_ARGS);
/// The three cargo calls of the harness crate (its own workspace, which the root's fmt, clippy and test never reach),
/// as the Full mode of `verify` (`check-full`) runs them after the workspace tests.
pub(crate) const DIFFTEST_CARGO_CALLS: [&[&str]; 3] =
    [DIFFTEST_FMT_ARGS, DIFFTEST_CLIPPY_ARGS, DIFFTEST_TESTS_ARGS];
/// The steps of the harness crate in the Unit and Slangc suites that `--skip-difftest` leaves out, in order: clippy,
/// the tests and the batch. The format check ([`DIFFTEST_FMT`]) is cheap and is a Unit step that always runs, so the
/// `unit` and `slang` CI jobs, which pass the flag, also catch what the job `difftest` would. That job runs all four
/// as steps of its own, and so the other two keep their time (R4.10); a local run of the suite without the flag runs
/// them all.
pub(crate) const DIFFTEST_UNIT_STEPS: [Step; 3] = [DIFFTEST_CLIPPY, DIFFTEST_TESTS, DIFFTEST_CPU];
/// The Gpu tier's differential batch: all eight seeds on the first adapter, and the `short_circuit` GPU test.
const DIFFTEST_GPU: Step = Step::CheckDifftest(&[]);
/// The `cargo test` call of [`Step::DebugGpu`]: the `gpu_assert!` tests (`debug_assert`, `DEBUG_GPU_TESTS`), the
/// `gpu_log!` tests (`debug_log`, `DEBUG_LOG_TESTS`), the generated-kernel tests (`debug_generated`, thirty of
/// `DEBUG_GPU_TESTS`: twenty-nine before the capture and graph names, one after the m15.dbgforms block), the capture
/// tests (`debug_capture`, twelve of it)
/// and the staged-graph tests (`debug_graph`, nine of it) and the step-through trace tests (`debug_trace`, fifteen
/// of it) and the texture-capture tests (`debug_capture_textures`, eleven of it) and the indirect-count check tests
/// (`debug_indirect`, thirteen of it, m15.indcheck) of `gust-compute-wgpu`, and the
/// frame test of `gust-algo` (`debug_frame`, the last name; the one test of that crate that this call builds), one
/// thread (the default-device tests of `debug_generated` need it), with the output of passing tests shown (the report
/// text is in it).
pub(crate) const DEBUG_GPU_ARGS: [&str; 27] = [
    "test",
    "--locked",
    "-p",
    "gust-compute-wgpu",
    "-p",
    "gust-algo",
    "--test",
    "debug_assert",
    "--test",
    "debug_log",
    "--test",
    "debug_generated",
    "--test",
    "debug_capture",
    "--test",
    "debug_graph",
    "--test",
    "debug_trace",
    "--test",
    "debug_capture_textures",
    "--test",
    "debug_indirect",
    "--test",
    "debug_frame",
    "--",
    "--test-threads=1",
    "--show-output",
];
/// The tests of `tests/debug_assert.rs` (eleven of them for the frame stages of a batch, m15.dbg2b, and the report cap's stderr line, m15.dbgforms), then the
/// thirty of `tests/debug_generated.rs` (m15.dbg1a, m15.dbg1b, m15.dbg1c, m15.dbg1d, m15.dbg1s, m15.dbgforms, m15.inflightdbg), then the twelve of `tests/debug_capture.rs`
/// (m15.capdbg), then the nine of `tests/debug_graph.rs` (m15.dbg2c, m15.dbgbind, m15.dbgforms, m15.graphpos), then the fifteen of `tests/debug_trace.rs`
/// (m15.t1, m15.traceuntil, m15.gentrace, m15.fnbody), then the eleven of `tests/debug_capture_textures.rs` (m15.texcap, m15.texstore, m15.dbgforms, m15.texelchk), then the thirteen of
/// `tests/debug_indirect.rs` (m15.indcheck), then the one of gust-algo's
/// `tests/debug_frame.rs` (m15.dbg1c), each of which must pass under `GUST_DEBUG=1`. The seven names of m15.dbgforms
/// (two in `debug_generated`, two in `debug_graph`, one each in `debug_indirect`, `debug_capture_textures` and
/// `debug_assert`) are a trailing block just before gust-algo's name, not in their files' groups; the counts above include them. The name of m15.inflightdbg (in `debug_generated`) follows that block, and the name of m15.texelchk (in `debug_capture_textures`) follows it.
pub(crate) const DEBUG_GPU_TESTS: [&str; 156] = [
    "a_failing_assert_reports_its_site_and_element",
    "a_passing_assert_reports_nothing",
    "the_cpu_twin_panics_on_a_failing_element_like_assert",
    "more_failures_than_the_buffer_holds_are_counted_and_the_rest_not_recorded",
    "a_two_dimensional_launch_reports_x_and_y",
    "a_batch_of_three_debug_dispatches_reports_the_failing_middle_one",
    "encode_batch_reports_two_failing_debug_kernels_after_the_jobs_wait",
    "a_frame_loop_reports_the_failures_of_each_frame_only",
    "take_debug_reports_keeps_its_behaviour_for_a_single_dispatch",
    "a_staged_graph_runs_a_debug_kernel_and_reports_its_fault",
    "the_debug_path_error_names_the_way_out_and_the_supported_paths",
    "dropping_an_encoded_job_before_submission_retires_its_debug_buffers",
    "the_debug_buffers_return_to_the_pool_after_a_wait_and_after_a_dropped_job",
    "wait_timeout_reads_the_debug_reports_when_the_job_is_complete",
    "a_batch_of_eight_reports_only_its_failing_dispatches_in_order",
    "a_zero_extent_debug_dispatch_reports_clean_through_both_paths",
    "a_prepared_batch_of_eight_reports_only_its_failing_dispatches_every_frame",
    "a_prepared_frame_loop_reports_each_frames_own_faults",
    "overlapping_prepared_frames_report_their_own_faults",
    "the_pool_sees_a_prepared_debug_batch_for_its_lifetime_and_its_frames",
    "a_paired_batch_with_a_debug_kernel_reports_each_step",
    "a_zero_extent_prepared_debug_dispatch_reports_clean_through_both_paths",
    "a_lost_device_refuses_a_debug_batch_before_it_leases_anything",
    "an_index_past_the_buffer_reports_r0001_and_the_access_runs_on",
    "an_out_of_bounds_store_reports_r0001",
    "a_zero_integer_divisor_reports_r0002_for_division_and_remainder",
    "a_zero_divisor_of_a_compound_assignment_reports_r0002",
    "a_float_zero_divisor_is_not_a_fault",
    "an_assert_and_an_index_fault_share_one_report",
    "more_index_faults_than_the_buffer_holds_are_counted",
    "a_kernel_with_debug_off_has_no_debug_buffer_and_no_report",
    "a_batch_with_checked_and_unchecked_kernels_reports_only_the_checked",
    "a_workgroup_barrier_kernel_with_checks_runs_and_reports",
    "guarded_accesses_past_the_length_report_nothing",
    "an_importer_kernel_of_a_shared_module_reports_its_own_assert",
    "a_zero_divisor_in_a_helper_reports_the_helpers_own_line",
    "a_zero_divisor_in_a_method_reports_the_methods_own_line",
    "a_zero_divisor_in_a_closure_reports_the_closures_own_line",
    "a_zero_divisor_in_a_generic_helper_reports_the_helpers_own_line",
    "the_lowest_faulting_element_of_a_helper_is_the_one_the_cpu_twin_stops_at",
    "the_gradient_of_a_differentiable_helper_is_bit_equal_with_the_checks_on_and_off",
    "a_zero_divisor_in_a_lib_helper_reports_the_libs_own_line",
    // m15.dbg2a: read-back batches, the indirect encoding and the timed batch.
    "an_indirect_dispatch_reports_its_planted_fault_at_the_jobs_wait",
    "a_refused_indirect_debug_dispatch_gives_its_lease_back",
    "submit_batch_read_returns_the_values_and_the_report_through_wait_and_finish",
    "encode_batch_read_returns_the_values_and_the_report_through_wait_and_finish",
    "an_encoded_read_dropped_before_submitted_retires_its_debug_buffers",
    "a_pending_read_dropped_unread_returns_its_debug_buffers",
    "dispatch_batch_timed_reports_and_gives_a_gpu_time",
    "the_report_list_keeps_4096_and_counts_the_dropped",
    "the_read_back_values_keep_their_auto_traits",
    "a_refused_debug_read_back_gives_its_lease_back_and_takes_no_batch_number",
    "two_batches_read_at_once_keep_the_report_list_whole",
    // m15.dbg2b: the frame stages of a batch.
    "the_frames_of_a_batch_with_a_library_op_and_a_written_stage_report_per_frame",
    "completion_and_wait_both_deliver_the_reports_of_a_frame",
    "frames_in_flight_reported_out_of_order_keep_their_own_reports",
    "a_timed_frame_with_debug_stages_reports_and_gives_its_time",
    "an_encoded_frame_reports_when_its_submission_is_waited_for",
    "a_dropped_unsubmitted_batch_frame_retires_its_debug_buffers",
    "overlapping_stage_frames_in_one_encoder_and_out_of_order_report_their_own_faults",
    "the_pool_sees_a_debug_stage_for_its_lifetime_and_its_frames",
    "a_lost_device_refuses_a_debug_stage_before_it_leases_anything",
    "two_waiters_on_one_cloned_submission_read_the_reports_once_and_none_returns_early",
    "a_counted_stage_with_debug_kernels_reports_the_args_and_the_counted_dispatch",
    "a_par_for_store_past_the_end_reports_r0001_with_the_bodys_line_and_the_element",
    "a_par_for_with_a_zero_integer_divisor_reports_r0002",
    "a_par_for_with_debug_off_has_no_debug_buffer_and_no_report",
    "a_par_for_on_the_default_device_reports_on_the_default_device",
    "a_par_for_reports_on_the_device_it_ran_on_and_not_on_the_default_one",
    // m15.dbg1d: `gpu_assert!` and `gpu_log!` in a `par_for!` body.
    "a_par_for_gpu_assert_reports_r0003_at_the_planted_elements_with_its_own_line",
    "a_par_for_gpu_assert_on_the_default_device_reports_on_the_default_device",
    "a_par_for_gpu_log_records_the_lines_in_element_order",
    "an_opted_out_par_for_still_reports_its_assert_and_nothing_automatic",
    "the_cpu_twin_of_a_par_for_with_an_assert_panics_and_with_a_log_records_the_lines",
    "a_gpu_fn_divisor_that_is_zero_reports_r0002_at_the_functions_line_through_every_call",
    "a_gpu_fn_with_debug_off_has_no_debug_buffer_and_no_report",
    "a_gpu_fn_in_a_module_takes_debug_off_too",
    // m15.dbg1b: `gpu_task!` kernels.
    "a_gpu_task_dispatch_reports_a_planted_fault_before_the_values_return",
    "a_gpu_task_submit_reports_a_planted_fault_when_its_read_back_completes",
    "a_gpu_task_with_debug_off_has_no_debug_buffer_and_no_report",
    "a_gpu_task_on_the_default_device_reports_on_the_default_device",
    // m15.dbg1s: `gpu_assert!` and `gpu_log!` in a `gpu_task!` closure and in a `gpu_batch!` stage.
    "a_gpu_task_assert_and_log_report_at_the_planted_elements_and_an_opted_out_stage_keeps_them",
    "a_gpu_batch_stage_assert_and_log_report_in_the_frame_and_the_values_are_unchanged",
    "the_cpu_twin_of_a_gpu_task_and_a_batch_stage_with_a_log_records_the_lines",
    // m15.dbg1c: the stages of a `gpu_batch!`.
    "a_gpu_batch_frame_reports_a_planted_fault_in_each_frame_that_has_one",
    "a_counted_gpu_batch_stage_reports_clean_args_and_counted_dispatches_and_an_empty_count_is_refused",
    "an_opted_out_stage_beside_a_checked_one_runs_unfused_under_fuse_on_and_only_the_checked_one_reports",
    "the_spare_sync_of_a_carried_target_is_a_plain_kernel_and_the_frames_report_only_their_own_stages",
    "a_set_that_resizes_a_carried_writer_runs_the_spare_sync_and_the_frames_still_report_their_own_dispatches",
    // m15.dbgnames: a fused pair's name and the frame number in the reports.
    "a_fused_kernels_report_names_its_members_and_every_report_carries_the_frame_number",
    "a_fused_pair_keeps_its_name_in_the_frames_after_a_resize_re_prepares_its_stages",
    // m15.capdbg: `capture` of a debug kernel's call, in `tests/debug_capture.rs`.
    "the_switch_decides_whether_the_kernels_are_debug_kernels",
    "capture_of_a_checked_kernel_succeeds_and_run_element_gives_the_right_values",
    "run_element_of_a_faulting_element_unwinds_like_the_twin_and_the_next_replay_is_clean",
    "a_fault_the_gpu_reported_is_replayed_without_a_report_of_the_replay",
    "capture_and_run_element_work_on_a_gpu_log_kernel_and_open_no_log_scope",
    "a_wrong_kind_gives_the_error_the_batch_gives",
    "a_wrong_length_gives_the_error_the_batch_gives",
    "a_wrong_access_gives_the_error_the_batch_gives",
    "a_buffer_from_another_device_gives_the_error_the_batch_gives",
    "a_wrong_count_is_the_captures_binding_count_error",
    "an_earlier_dispatchs_error_comes_before_a_later_debug_dispatch_one_binding_short",
    "a_refused_capture_leaves_no_lease_and_no_report",
    // m15.dbg2c: staged graphs.
    "a_graph_with_debug_run_and_run_indirect_nodes_reports_each_node_untimed_and_timed",
    "a_graph_with_no_debug_node_under_the_switch_reports_nothing_and_takes_no_batch",
    "a_debug_graph_node_one_binding_short_is_a_binding_count_error",
    "a_debug_graph_refused_by_validation_returns_its_leases_and_takes_no_batch",
    "a_dispatch_indirect_node_with_a_debug_kernel_reports_its_planted_fault",
    "the_same_graphs_give_the_same_values_with_or_without_the_switch",
    // m15.graphpos: a graph report names its node.
    "a_graph_report_names_its_node_as_well_as_its_dispatch_position",
    // m15.t1: the step-through view of one element, in `tests/debug_trace.rs`.
    "agents_step_traces_four_elements_exactly",
    "sums_eight_traces_the_loop_exactly",
    "shares_split_traces_a_helper_call_as_the_value_of_its_let",
    "a_gpu_log_kernel_traces_its_log_events_in_statement_order",
    "a_gpu_assert_kernel_traces_a_held_assert_and_keeps_the_trace_of_a_failed_one",
    "a_fault_the_gpu_reports_is_traced_up_to_the_reported_line",
    "trace_until_failure_finds_the_first_failed_assert_and_none_for_a_clean_dispatch",
    "a_match_kernel_traces_the_arm_taken_and_a_module_enum_prints_its_variant",
    "a_store_to_a_field_of_a_buffer_element_traces_its_field_path_index_and_value",
    "a_long_array_prints_its_first_sixteen_elements_and_its_total",
    "a_struct_and_an_enum_outside_a_module_print_under_the_switch",
    // m15.gentrace: a `#[gpu_fn]` kernel and the instances of a generic kernel are traced.
    "a_gpu_fn_kernel_is_traced_with_its_scaffold_at_the_attribute_and_its_function_body_at_its_own_lines",
    "each_instance_of_a_generic_kernel_is_traced_with_its_own_row_type",
    "an_in_module_gpu_fn_kernel_is_traced_like_a_free_one",
    // m15.fnbody: a fault inside the body of a `#[gpu_fn]` is traced at its lines and found.
    "a_fault_inside_a_gpu_fn_body_is_traced_at_its_lines_and_found_by_trace_until_failure",
    // m15.texcap: capture of texture kernels, in `tests/debug_capture_textures.rs`.
    "the_switch_decides_whether_the_texture_kernels_are_debug_kernels",
    "a_debug_texture_kernel_is_captured_and_replays_the_gpu_result",
    "a_texture_store_is_a_store_event_in_the_element_trace",
    "a_storage_texture_store_traces_its_texel_and_computed_value",
    "a_let_of_a_loaded_texel_traces_the_host_texel_for_f32_vec4_and_u32",
    "a_debug_storage_texture_is_restored_before_each_replay",
    "a_let_of_a_nearest_sample_traces_the_host_texel",
    "a_storage_texture_traced_twice_starts_from_the_captured_texels_both_times",
    "a_load_past_the_texture_gives_a_trace_with_the_panic_and_the_events_before_it",
    // m15.indcheck: the check of an indirect count above the device limit, in `tests/debug_indirect.rs`.
    "an_encoded_indirect_count_is_read_at_every_offset_class",
    "an_encoded_indirect_x_above_the_limit_reports_one_r0006_and_runs_no_thread",
    "an_encoded_indirect_count_at_the_limit_or_zero_is_clean_and_runs",
    "an_encoded_indirect_y_or_z_above_the_limit_reports_r0006",
    "a_run_indirect_node_above_the_limit_reports_r0006",
    "a_dispatch_indirect_node_above_the_limit_reports_r0006",
    "a_graph_count_at_the_limit_or_zero_is_clean_through_both_nodes",
    "an_adopted_device_asked_for_four_groups_names_limit_four",
    "an_adopted_device_without_the_validation_flag_still_reports_r0006",
    "a_kernel_with_no_debug_descriptor_records_the_same_passes",
    "a_debug_off_kernel_with_a_gpu_assert_is_checked_and_reports_r0006",
    "a_lowered_limit_reports_against_the_emulated_limit_and_shares_one_report_with_a_kernel_fault",
    // m15.dbgforms: the debug forms the rows named without a test of their own (D403).
    "an_in_place_gpu_task_reports_its_failing_assert_and_still_writes_its_target",
    "a_two_dimensional_gpu_task_reports_the_failing_elements_by_x_and_y",
    "a_debug_node_added_through_graph_dispatch_reports_its_planted_fault_untimed_and_timed",
    "a_gpu_log_in_a_graph_node_is_reported_with_its_text_element_and_site",
    "an_indirect_launch_of_a_debug_texture_kernel_reports_its_assert_and_an_oversized_count",
    "a_level_and_a_layer_bound_to_a_debug_kernel_are_reported_at_their_own_size",
    "the_report_cap_prints_one_stderr_line_for_a_dropped_fault_and_none_for_clean_reports",
    // m15.inflightdbg: a debug frame's wait returns while the next frame runs, in `tests/debug_generated.rs`.
    "a_frames_wait_returns_and_reads_its_reports_while_the_next_frame_is_still_running",
    // m15.texelchk: a texel load and store past the texture are GUST-R0001 faults, in `tests/debug_capture_textures.rs`.
    "a_texel_load_and_store_past_the_texture_are_reported_with_their_axis_and_site",
    // m15.dbg1c: gust-algo's `tests/debug_frame.rs`, in the same call.
    "the_frames_of_a_batch_of_gust_algo_ops_have_their_reports_read_when_they_are_waited_for",
];
/// The tests of `tests/debug_log.rs` (m14.g4log), each of which must pass under `GUST_DEBUG=1` in the same call. The last
/// three before the new last one are step 2d's: the GPU against the CPU twin's log sink; the last three are m15.sealrb's (m15.dbgbig added two; its second, the per-frame refusal of a batch that fit alone, was replaced by the seal refusal test, D410).
pub(crate) const DEBUG_LOG_TESTS: [&str; 18] = [
    "one_invocation_logs_every_letter_a_vector_and_braces_with_exact_text",
    "more_than_4096_logs_keep_4096_count_the_rest_and_name_r0004",
    "two_hundred_lines_are_all_read_sorted_with_nothing_dropped",
    "a_three_dimensional_launch_logs_each_lines_own_element",
    "lines_are_ordered_by_element_then_site_then_values_whatever_their_arrival",
    "an_assert_a_log_and_an_index_fault_in_one_kernel_keep_separate_cursors",
    "a_batch_of_log_and_plain_kernels_reports_the_logs_only_of_the_log_kernels",
    "a_prepared_batch_of_log_and_plain_kernels_resets_both_headers_every_frame",
    "overlapping_prepared_frames_report_their_own_lines",
    "a_lost_device_refuses_a_log_batch_before_it_leases_anything",
    "a_plain_debug_kernel_keeps_its_lease_size_and_a_log_kernel_leases_the_log_buffer",
    "gpu_and_twin_lines_are_equal_for_race_free_kernels",
    "past_the_capacity_gpu_and_twin_agree_on_the_counts_and_the_r0004_line_only",
    "the_twin_of_a_log_kernel_records_lines_only_under_the_switch",
    "a_debug_batch_over_the_read_back_limit_is_refused_with_a_named_error",
    "a_gpu_batch_whose_debug_stages_fit_alone_but_not_together_is_refused_at_seal",
    "a_zero_row_gpu_batch_with_log_stages_seals_on_a_lowered_limit",
    "a_fuse_auto_pair_whose_prepared_stages_together_exceed_the_limit_seals_and_runs",
];
/// The beginning of the run-time report line a failing assert prints (GUST-R0003): present only if the switch was on.
pub(crate) const DEBUG_GPU_REPORT_LINE: &str = "GUST-R0003 assertion failed";

const ALL: [Suite; 8] = [
    Suite::Unit,
    Suite::Cpu,
    Suite::Slangc,
    Suite::Spirv,
    Suite::Reflect,
    Suite::Gpu,
    Suite::Full,
    Suite::GpuRoute,
];

impl Suite {
    pub(crate) fn parse(value: &str) -> Result<Self, String> {
        ALL.iter()
            .copied()
            .find(|suite| suite.name().eq_ignore_ascii_case(value))
            .ok_or_else(|| {
                format!(
                    "unknown suite `{value}`; expected {}",
                    Self::names().join("|")
                )
            })
    }

    pub(crate) fn names() -> Vec<&'static str> {
        ALL.iter().map(|suite| suite.name()).collect()
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Unit => "Unit",
            Self::Cpu => "Cpu",
            Self::Slangc => "Slangc",
            Self::Spirv => "Spirv",
            Self::Reflect => "Reflect",
            Self::Gpu => "Gpu",
            Self::Full => "Full",
            Self::GpuRoute => "GpuRoute",
        }
    }

    /// What a pass of this suite shows.
    pub(crate) fn covers(self) -> &'static str {
        match self {
            Self::Unit => {
                "macro validation and translation tests, xtask tests, lint, docs-check, check-arch, check-ui, check-cpu (the CPU twins of the examples against their host references), the gust::cpu unit tests, the gust::artifact tests (verify_artifact on a real precompiled fixture), the gust::debug tests (the debug buffer's decoding), the coretests_twin test (the scalar Rust core test cases on the CPU twin against their literals), the uniforms_twin test (the uniforms fixture on the CPU twin against a hand reference), the pixel_twin, textures_twin, parallel, routed_handle (the routed device handle without a GPU runtime) and toolchain test binaries, the doc tests of gust-compute that need no tool (every one but the twelve whose examples launch slangc or the native reflection helper; they run in Slangc) and the adapter-free doc tests of gust-compute-wgpu (its guide and four more; the rest of that crate's doc tests need an adapter and run in Gpu); both doc-test steps run in the environment of the CI job `unit` whatever the machine has: no Slang variable, no reflection helper, no PATH folder with a Slang tool, an empty GUST_SLANG_HOME, and for the wgpu one no Vulkan driver; the tests of cargo-gust that need no helper, clippy and check of gust and gust-wgpu without default features (the slang-runtime off state), the format check and clippy of the fixture workspace tests/precompiled (CI runs them in the job `precompiled`), the format check, clippy, tests of gust-bench (with no Vulkan driver) and `cargo gust check --allow-slang-mismatch` of gust-bench-pre (the unit job has no helper to read the Slang version) in the benchmark workspace bench/ (a workspace of its own; those four steps are the group that `--skip-bench` leaves out and `--only-bench` runs alone, in the same order and environment), the format check, clippy and tests of the harness crate tests/difftest (a workspace of its own; CI runs them in the job `difftest`, and `--skip-difftest` leaves all but the format check out of the `unit` and `slang` jobs), and the differential batch of seeds 1 to 4 in its CPU-only mode (64 generated kernels: an independent interpreter against the CPU twin, report.json judged by cargo xtask check-difftest); no external tools"
            }
            Self::Cpu => {
                "the production CPU target (GUST_PROFILE=cpu) on the fixture tests/cpu-target: the kernels build in release, run on gust::cpu::CpuDevice and equal independent host references; the binary holds no compiler, helper or GPU runtime; gust-wgpu refuses the profile; the cfg(test) and --cfg gust_dual builds keep one impl; the profile flips rebuild correctly; cargo only"
            }
            Self::Slangc => {
                "Unit, plus all the doc tests of gust-compute (the twelve that Unit skips call slangc or the native reflection helper), the gust library tests and the diagnostics integration test, which compile generated Slang with slangc, and the naga layout gate (every fixture's WGSL, from slangc and from the native reflection helper, parsed and validated by wgpu's naga and compared with the descriptors' layouts; no adapter), the three helper-backed tests of cargo-gust (the real compile step on the stored export and variant records, the helper's schema 3 output), and the variant fixture of cargo-gust again under GUST_PROFILE=dev+subgroups"
            }
            Self::Spirv => {
                "the example binaries export SPIR-V and spirv-val accepts every file (vulkan1.2)"
            }
            Self::Reflect => {
                "the D17 layout gate: native reflection helper, core and wgpu reflection tests, and the naga layout gate (every fixture's WGSL checked by wgpu's naga against the descriptors' layouts)"
            }
            Self::Gpu => {
                "the adapter named in the log (adapter_info), all gust-wgpu tests (the doc tests of that crate included) on the first Vulkan adapter wgpu finds (their `test result:` lines checked against GPU_SUITE_PIN, as in verify --mode gpu), then all gust-algo tests (the reduce and scan calls, their dispatch counts and the float bound on the adapter; its `gpu::` tests are pinned by name), then the 14 tests of gust-bench that open an adapter (the `gust_gpu` and `wgsl_wgpu` tests of the benchmark workspace bench/, each required ok by name), then `tests/debug_assert.rs` under `GUST_DEBUG=1` (the `gpu_assert!` tests with the switch on, each ok by name and a GUST-R0003 line in the output; the file is `test = false`, so this step is the only one that builds it), then the differential batch of all 8 seeds (128 generated kernels: interpreter, CPU twin and GPU compared; report.json judged by cargo xtask check-difftest), the short_circuit GPU test of tests/difftest and the same batch again under GUST_PROFILE=dev+subgroups (judged the same way; every program must report the `subgroups` capability from its own build, and its exported records must be byte for byte those of the `dev` batch). The dev+subgroups batch opens its device with the subgroups capability, so the first Vulkan adapter must offer subgroup operations or the suite fails with MissingCapability"
            }
            Self::GpuRoute => {
                "the adapter named in the log (adapter_info), then all gust-wgpu tests with the `spirv-route` feature on and GUST_REQUIRE_SPIRV_ROUTE=1 (the doc tests included): the target `spirv_route`, the unit tests of the route's SPIR-V scan, and the route assertions of workgroup_zero, loop_exits, pixel, subgroup, precompiled, driver_sentinel, mismatch and coretests, whose route assertions are empty or differ without the feature (the route the kernels take is what differs, not the device); their `test result:` lines are checked against GPU_ROUTE_PIN, with exactly one ignored test (the DX12 one)"
            }
            Self::Full => {
                "the release gate: lint, fmt, clippy, workspace tests, the fmt, clippy and tests of the harness crate tests/difftest, the release-profile Slang tests of the gust library and the release-profile known-mismatch ledger, examples (including `subgroup-reduce`, run under GUST_PROFILE=native+subgroups from its committed artifacts, which also needs an adapter with subgroup operations), the whole Gpu suite again under GUST_PROFILE=dev+subgroups (the pinned gust-wgpu targets, then all of gust-algo, so that its subgroup body runs in the release gate), artifacts and SPIR-V validation, check-dual in full mode, then the whole check-precompiled, the whole check-web (Chrome with a WebGPU adapter; a missing one fails the suite, only `cargo xtask check-full --skip-web` goes without, and records that) and, last, check-difftest (all 8 seeds on the adapter, the short_circuit GPU test and the dev+subgroups batch with its byte compare); the 14 adapter tests of gust-bench run once on the adapter, after the dev+subgroups Gpu pass, through the same list as the Gpu suite; the rest of bench/ (its fmt, clippy and tool-free tests, check-bench) is not run; writes .ai/VALIDATION.json"
            }
        }
    }

    /// What a pass of this suite does not show.
    pub(crate) fn not_covered(self) -> &'static str {
        match self {
            Self::Unit => {
                "that generated Slang compiles, SPIR-V validity, reflection layouts, or any GPU execution (the differential batch runs CPU-only here: the interpreter and the twin agreeing says nothing about an adapter)"
            }
            Self::Cpu => {
                "anything about a GPU or an adapter, the Unit tier's tests, or the shadow-semantics twin under cfg(test); a CPU result is never GPU evidence (D42)"
            }
            Self::Slangc => "SPIR-V validation, the reflection gate, or any GPU execution",
            Self::Spirv => {
                "unit tests, lint, the reflection gate, or GPU execution against host references"
            }
            Self::Reflect => "unit tests, SPIR-V validation, or GPU readback of kernel results",
            Self::Gpu => {
                "SPIR-V validation or lint; the device is whatever wgpu picks, so name it in the run record, and the dev+subgroups batch needs that adapter to offer subgroup operations (a first adapter without them fails the suite instead of skipping the batch); the plain suite is a `dev` build, so the gust-wgpu targets and the gust-algo tests under dev+subgroups are the profile form (`--suite Gpu --profile dev+subgroups`), which runs the pinned gust-wgpu targets and then all of gust-algo with the capabilities line of each build required, and is not part of the plain suite"
            }
            Self::GpuRoute => {
                "the default build (the Gpu suite, with its own pin, is the feature-off evidence), gust-algo (its golden `*.spirv-route.slang` files and its adapter tests on the route need `--features gust-wgpu/spirv-route` on that package and are not run here), the ignored DX12 test, or any adapter that is not a hardware Vulkan one (a software adapter runs but the hardware assertions are exempt); the suite is opt-in by name: not part of Gpu, Full, check-full, a default run or CI"
            }
            Self::Full => {
                "nothing named here is skipped, but a software adapter is only Gpu (software); the dev+subgroups batch and the subgroup-reduce example need an adapter with subgroup operations, and the Chrome WebGPU backend maps no subgroup feature, so the web check shows only that the request is refused; of bench/, only the 14 adapter tests run (not its fmt, clippy, tool-free tests or check-bench)"
            }
        }
    }

    pub(crate) fn steps(self) -> Vec<Step> {
        let unit = [
            MACROS_TESTS,
            XTASK_TESTS,
            Step::Lint,
            Step::DocsCheck,
            Step::CheckArch,
            Step::CheckUi,
            Step::CheckCpu,
            CORE_CPU_TESTS,
            CORE_ARTIFACT_UNIT_TESTS,
            CORE_DEBUG_TESTS,
            CORE_ARTIFACT_TESTS,
            CORE_CORETESTS_TWIN,
            CORE_UNIFORMS_TWIN,
            CORE_PIXEL_TWIN,
            CORE_TEXTURES_TWIN,
            CORE_PARALLEL_TESTS,
            CORE_ROUTED_HANDLE,
            CORE_TOOLCHAIN_TESTS,
            CORE_DOC_TESTS_TOOL_FREE,
            WGPU_DOC_TESTS_ADAPTER_FREE,
            CARGO_GUST_TESTS,
            OFF_STATE_CLIPPY,
            OFF_STATE_CHECK,
            PRECOMPILED_FMT,
            PRECOMPILED_CLIPPY,
            BENCH_FMT,
            BENCH_CLIPPY,
            BENCH_TESTS,
            BENCH_PRE_CHECK,
            DIFFTEST_FMT,
            DIFFTEST_CLIPPY,
            DIFFTEST_TESTS,
            DIFFTEST_CPU,
        ];
        match self {
            Self::Unit => unit.to_vec(),
            Self::Cpu => vec![Step::CheckCpuTarget],
            Self::Slangc => {
                let mut steps = vec![Step::RequireTool("slangc")];
                steps.extend(unit);
                steps.push(CORE_DOC_TESTS);
                steps.push(CORE_LIB_TESTS);
                steps.push(CORE_DIAGNOSTICS_TESTS);
                steps.push(NAGA_LAYOUT_GATE);
                steps.push(Step::Named(&CARGO_GUST_HELPER_TESTS));
                steps.push(Step::Named(&CARGO_GUST_VARIANT_GATE));
                steps
            }
            Self::Spirv => vec![Step::Verify(VerifyMode::Artifacts, false)],
            Self::Reflect => vec![Step::Feature("reflection")],
            Self::Gpu => vec![
                Step::RequireTool("slangc"),
                Step::NameAdapter,
                Step::GpuSuite,
                Step::AlgoGpuSuite,
                Step::Named(&BENCH_GPU_TESTS),
                Step::DebugGpu,
                DIFFTEST_GPU,
            ],
            Self::Full => vec![Step::Verify(VerifyMode::Full, true)],
            Self::GpuRoute => vec![
                Step::RequireTool("slangc"),
                Step::NameAdapter,
                Step::GpuRoute,
            ],
        }
    }
}

impl Step {
    fn label(self) -> String {
        match self {
            Self::Cargo(args) | Self::CountedCargo(args) => format!("cargo {}", args.join(" ")),
            Self::ToolFreeCargo { args, hide_vulkan } => format!(
                "cargo {} [tool-free environment: no Slang, no helper{}]",
                args.join(" "),
                if hide_vulkan {
                    ", no Vulkan driver"
                } else {
                    ""
                }
            ),
            Self::GpuSuite => format!("cargo {}", GPU_SUITE_CALL.join(" ")),
            Self::GpuRoute => format!(
                "{}cargo {}",
                gpu_route_env_prefix(),
                GPU_ROUTE_CALL.join(" ")
            ),
            Self::AlgoGpuSuite => format!("cargo {}", ALGO_GPU_CALL.join(" ")),
            Self::Named(tests) => match tests.profile {
                Some(profile) => format!("GUST_PROFILE={profile} cargo {}", tests.args.join(" ")),
                None => format!("cargo {}", tests.args.join(" ")),
            },
            Self::DebugGpu => format!("GUST_DEBUG=1 cargo {}", DEBUG_GPU_ARGS.join(" ")),
            Self::NameAdapter => format!("name the adapter: cargo {}", ADAPTER_INFO_ARGS.join(" ")),
            Self::RequireTool(tool) => format!("require {tool} on PATH"),
            Self::Lint => "cargo xtask lint".to_owned(),
            Self::DocsCheck => "cargo xtask docs-check".to_owned(),
            Self::CheckArch => "cargo xtask check-arch".to_owned(),
            Self::CheckUi => "cargo xtask check-ui".to_owned(),
            Self::CheckCpu => "cargo xtask check-cpu".to_owned(),
            Self::CheckCpuTarget => "cargo xtask check-cpu-target".to_owned(),
            Self::CheckDifftest([]) => "cargo xtask check-difftest".to_owned(),
            Self::CheckDifftest(args) => format!("cargo xtask check-difftest {}", args.join(" ")),
            Self::Feature(area) => format!("cargo xtask check-feature {area}"),
            Self::Verify(mode, _) => format!("cargo xtask verify --mode {}", mode.as_str()),
        }
    }

    fn run(self) -> Result<(), String> {
        let root = workspace_root()?;
        self.run_in(&root, &run_cargo_test_captured_under)
    }

    /// [`Step::run`] in `root`, with the runner of the steps that judge a captured `cargo test` output (the Gpu
    /// suite) given, so that a test can show which of them a step uses.
    fn run_in(self, root: &Path, test_runner: &TestRunner<'_>) -> Result<(), String> {
        let root = root.to_path_buf();
        match self {
            Self::Cargo(args) => run_direct(&root, "cargo", args),
            Self::CountedCargo(args) => run_counted(&root, args).map(|_| ()),
            Self::ToolFreeCargo { args, hide_vulkan } => {
                run_counted_tool_free(&root, args, hide_vulkan).map(|_| ())
            }
            Self::GpuSuite => {
                let call = GPU_SUITE_CALL.map(str::to_owned);
                let (_, stdout) = test_runner(&root, &call, None)?;
                check_gpu_suite_counts(&call, &stdout, GPU_SUITE_PIN)
            }
            Self::GpuRoute => {
                let call = GPU_ROUTE_CALL.map(str::to_owned);
                let (_, stdout) = run_cargo_test_captured_env(&root, &call, &GPU_ROUTE_ENV)?;
                check_gpu_route_counts(&call, &stdout)
            }
            Self::AlgoGpuSuite => {
                let call = ALGO_GPU_CALL.map(str::to_owned);
                let (_, stdout) = test_runner(&root, &call, None)?;
                check_algo_gpu_counts(&call, &stdout)
            }
            Self::Named(tests) => {
                let call: Vec<String> = tests.args.iter().map(|arg| (*arg).to_owned()).collect();
                let (_, stdout) = test_runner(&root, &call, tests.profile)?;
                let missing = tests_not_ok(&stdout, tests.names);
                if !missing.is_empty() {
                    return Err(format!(
                        "cargo {}: the test(s) `{}` did not run and pass (renamed, moved, ignored, deleted or filtered out? NamedTests in xtask/src/suite.rs names them)",
                        call.join(" "),
                        missing.join("`, `")
                    ));
                }
                let plain = without_colors(&stdout);
                let absent: Vec<&str> = tests
                    .lines
                    .iter()
                    .copied()
                    .filter(|wanted| !plain.lines().any(|line| line.trim().starts_with(wanted)))
                    .collect();
                if absent.is_empty() {
                    return Ok(());
                }
                Err(format!(
                    "cargo {}{}: the output has no line starting `{}`; the tests passed, but nothing shows that GUST_PROFILE reached the build (or `--show-output`, or the print, is gone)",
                    call.join(" "),
                    tests
                        .profile
                        .map_or_else(String::new, |profile| format!(" (GUST_PROFILE={profile})")),
                    absent.join("`, `")
                ))
            }
            Self::DebugGpu => {
                let call: Vec<String> =
                    DEBUG_GPU_ARGS.iter().map(|arg| (*arg).to_owned()).collect();
                let (_, stdout) =
                    run_cargo_test_captured_env(&root, &call, &[("GUST_DEBUG", "1")])?;
                let mut missing = tests_not_ok(&stdout, &DEBUG_GPU_TESTS);
                missing.extend(tests_not_ok(&stdout, &DEBUG_LOG_TESTS));
                if !missing.is_empty() {
                    return Err(format!(
                        "GUST_DEBUG=1 cargo {}: the test(s) `{}` did not run and pass (DEBUG_GPU_TESTS and DEBUG_LOG_TESTS in xtask/src/suite.rs name them)",
                        call.join(" "),
                        missing.join("`, `")
                    ));
                }
                let plain = without_colors(&stdout);
                if plain
                    .lines()
                    .any(|line| line.trim().starts_with(DEBUG_GPU_REPORT_LINE))
                {
                    return Ok(());
                }
                Err(format!(
                    "GUST_DEBUG=1 cargo {}: the tests passed, but no output line starts `{DEBUG_GPU_REPORT_LINE}`: nothing shows that the switch reached the build",
                    call.join(" ")
                ))
            }
            Self::NameAdapter => {
                println!("   {}", name_adapter(&root)?);
                Ok(())
            }
            Self::RequireTool(tool) => require_command(tool),
            Self::Lint => lint(&root, &mut Vec::new()),
            Self::DocsCheck => docs_check(&root, &mut Vec::new()),
            Self::CheckArch => check_arch(&root, &mut Vec::new()),
            Self::CheckUi => check_ui(&root, &mut Vec::new()),
            Self::CheckCpu => check_cpu(),
            Self::CheckCpuTarget => check_cpu_target(&[]),
            Self::CheckDifftest(args) => {
                check_difftest(&args.iter().map(|arg| (*arg).to_owned()).collect::<Vec<_>>())
            }
            Self::Feature(area) => check_feature(Some(area)),
            Self::Verify(mode, record) => verify(mode, record),
        }
    }
}

/// What `cargo xtask test` was asked to run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum TestRequest {
    /// A whole suite, with or without `--skip-difftest`, with `--skip-bench` or `--only-bench` (never both), and for
    /// the Gpu suite with the `--gpu-jobs` it was given.
    Suite {
        suite: Suite,
        skip_difftest: bool,
        bench: BenchSelect,
        gpu_jobs: Option<usize>,
    },
    /// One gust-wgpu test target of the Gpu suite under a `GUST_PROFILE` (m8.w2): `--suite Gpu --profile <p> --test <t>`.
    Target { profile: String, target: String },
    /// The pinned gust-wgpu targets and then `gust-algo`, all under a `GUST_PROFILE` (m8.x1): `--suite Gpu --profile <p>`.
    Profile { profile: String },
}

/// What the bench flags ask of the steps of [`BENCH_UNIT_STEPS`]: all of them run with the rest (no flag), they are left
/// out (`--skip-bench`), or they are the only steps that run (`--only-bench`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BenchSelect {
    All,
    Skip,
    Only,
}

/// Reads the arguments of `cargo xtask test`. The profile form is fixed in shape and checked here, so a bad profile or
/// an unpinned target fails before anything is built.
pub(crate) fn parse_test_args(args: &[String]) -> Result<TestRequest, String> {
    let usage = || {
        format!(
            "usage: cargo xtask test --suite {} [--skip-difftest] [--skip-bench | --only-bench] [--gpu-jobs <n> (Gpu and GpuRoute only)]\n       cargo xtask test --suite Gpu --profile <dev|dev+capability> [--test <gust-wgpu test target>]",
            Suite::names().join("|")
        )
    };
    let gpu_only = |suite: Suite| {
        if suite == Suite::Gpu {
            Ok(())
        } else {
            Err(format!(
                "--profile (and --test) run the pinned gpu tests under a profile and exist for --suite Gpu only, not {}",
                suite.name()
            ))
        }
    };
    match args {
        [flag, name, profile_flag, profile, test_flag, target]
            if flag == "--suite" && profile_flag == "--profile" && test_flag == "--test" =>
        {
            gpu_only(Suite::parse(name)?)?;
            check_gpu_target_profile(profile)?;
            gpu_target_pin(target)?;
            Ok(TestRequest::Target {
                profile: profile.clone(),
                target: target.clone(),
            })
        }
        [flag, name, profile_flag, profile] if flag == "--suite" && profile_flag == "--profile" => {
            gpu_only(Suite::parse(name)?)?;
            check_gpu_target_profile(profile)?;
            Ok(TestRequest::Profile {
                profile: profile.clone(),
            })
        }
        [flag, name, flags @ ..] if flag == "--suite" => {
            let suite = Suite::parse(name)?;
            let (skip_difftest, bench, gpu_jobs) = parse_suite_flags(flags).ok_or_else(usage)??;
            if gpu_jobs.is_some() && !matches!(suite, Suite::Gpu | Suite::GpuRoute) {
                return Err(format!(
                    "--gpu-jobs sets how many test binaries of the Gpu suite run at a time and exists for --suite Gpu and GpuRoute only, not {}",
                    suite.name()
                ));
            }
            Ok(TestRequest::Suite {
                suite,
                skip_difftest,
                bench,
                gpu_jobs,
            })
        }
        _ => Err(usage()),
    }
}

/// The refusal of `--skip-bench` with `--only-bench`.
const SKIP_AND_ONLY_BENCH: &str = "--skip-bench and --only-bench cannot be combined: the first leaves out the benchmark-workspace steps, the second runs only them";
/// The refusal of `--only-bench` with `--skip-difftest`, from the parser and from [`plan_suite`].
const ONLY_BENCH_SKIP_DIFFTEST: &str = "--only-bench and --skip-difftest cannot be combined: the benchmark-workspace steps hold no differential-test step to skip";

/// What [`parse_suite_flags`] reads: `--skip-difftest`, the bench flag and `--gpu-jobs`, in that order.
type SuiteFlags = (bool, BenchSelect, Option<usize>);

/// The flags that follow `--suite <name>` in the whole-suite form, in any order and each once: `--skip-difftest`,
/// `--skip-bench` or `--only-bench` (not both: they are opposites, and `--only-bench` with `--skip-difftest` would
/// leave the second nothing to skip) and `--gpu-jobs <n>`. `None` is a flag it does not know, a repeated one or a missing
/// value (the usage error); the inner error is a value that is not a number of at least 1, or a refused combination.
fn parse_suite_flags(flags: &[String]) -> Option<Result<SuiteFlags, String>> {
    let mut skip_difftest = false;
    let mut bench = BenchSelect::All;
    let mut gpu_jobs = None;
    let mut rest = flags.iter();
    while let Some(flag) = rest.next() {
        match flag.as_str() {
            "--skip-difftest" if !skip_difftest => skip_difftest = true,
            "--skip-bench" if bench == BenchSelect::All => bench = BenchSelect::Skip,
            "--only-bench" if bench == BenchSelect::All => bench = BenchSelect::Only,
            "--skip-bench" if bench == BenchSelect::Only => {
                return Some(Err(SKIP_AND_ONLY_BENCH.to_owned()));
            }
            "--only-bench" if bench == BenchSelect::Skip => {
                return Some(Err(SKIP_AND_ONLY_BENCH.to_owned()));
            }
            "--gpu-jobs" if gpu_jobs.is_none() => {
                let value = rest.next()?;
                match value.parse::<usize>() {
                    Ok(count) if count >= 1 => gpu_jobs = Some(count),
                    _ => {
                        return Some(Err(format!(
                            "--gpu-jobs takes a whole number of at least 1, not `{value}`"
                        )));
                    }
                }
            }
            _ => return None,
        }
    }
    if bench == BenchSelect::Only && skip_difftest {
        return Some(Err(ONLY_BENCH_SKIP_DIFFTEST.to_owned()));
    }
    Some(Ok((skip_difftest, bench, gpu_jobs)))
}

/// `cargo xtask test --suite <Unit|Cpu|Slangc|Spirv|Reflect|Gpu|Full> [--skip-difftest] [--skip-bench | --only-bench]
/// [--gpu-jobs <n>]` (the last for Gpu only: how many parts of the `gust-compute-wgpu` call run at a time, 1 being
/// the single call), or
/// `cargo xtask test --suite Gpu --profile <dev|dev+capability> --test <target>` (m8.w2): one test target of
/// gust-compute-wgpu on the adapter under that `GUST_PROFILE`, counted against `GPU_TARGET_PINS`. m8.s runs
/// `--profile dev+subgroups --test subgroup`; the whole Gpu suite (its pin, `GPU_SUITE_PIN`, describes `dev`) is
/// run without the two flags. Without `--test` the profile form runs every pinned target and then every test of
/// gust-algo under the profile (m8.x1: its evidence tests select the body of the capability).
pub(crate) fn test_command(args: &[String]) -> Result<(), String> {
    match parse_test_args(args)? {
        TestRequest::Suite {
            suite,
            skip_difftest,
            bench,
            gpu_jobs,
        } => run_suite(
            suite,
            skip_difftest,
            bench,
            gpu_jobs.unwrap_or(DEFAULT_GPU_JOBS),
        ),
        TestRequest::Target { profile, target } => run_profile_target(&profile, &target),
        TestRequest::Profile { profile } => run_profile_suite(&profile),
    }
}

/// The steps of the profile form without a target: `slangc` on `PATH`, the adapter named, the pinned gust-wgpu targets
/// and `gust-algo`, each judged against its pin and its capabilities line ([`run_gpu_profile_suite`]).
fn run_profile_suite(profile: &str) -> Result<(), String> {
    println!(
        "== suite Gpu under GUST_PROFILE={profile} (the pinned gust-wgpu targets, then gust-algo)"
    );
    println!("-- require slangc on PATH");
    require_command("slangc").map_err(|error| format!("suite Gpu failed: {error}"))?;
    let root = workspace_root()?;
    println!("-- name the adapter");
    println!(
        "   {}",
        name_adapter(&root).map_err(|error| format!("suite Gpu failed: {error}"))?
    );
    let mut announce = |call: &str| println!("-- {call}");
    run_gpu_profile_suite(
        &root,
        profile,
        &run_cargo_test_captured_under,
        &mut announce,
    )
    .map_err(|error| format!("suite Gpu failed: {error}"))?;
    println!(
        "Suite Gpu passed under GUST_PROFILE={profile} for the pinned gust-wgpu targets and gust-algo. It does not cover the other gust-wgpu targets, the differential batches or the whole-suite count (GPU_SUITE_PIN is for dev)."
    );
    Ok(())
}

/// The steps of the profile form: `slangc` on `PATH` (the tests compile kernels at run time), then the target.
fn run_profile_target(profile: &str, target: &str) -> Result<(), String> {
    println!("== suite Gpu, target {target} under GUST_PROFILE={profile}");
    println!("-- require slangc on PATH");
    require_command("slangc").map_err(|error| format!("suite Gpu failed: {error}"))?;
    let root = workspace_root()?;
    let label = format!("cargo test --locked -p gust-compute-wgpu --test {target}");
    println!("-- {label} (GUST_PROFILE={profile})");
    run_gpu_target(&root, profile, target, &run_cargo_test_captured_under)
        .map_err(|error| format!("suite Gpu failed at `{label}`: {error}"))?;
    println!(
        "Suite Gpu passed for the target {target} under GUST_PROFILE={profile}. It does not cover the other targets or the whole-suite count (GPU_SUITE_PIN is for dev)."
    );
    Ok(())
}

/// The steps a run executes and the steps `--skip-difftest` leaves out (those of [`DIFFTEST_UNIT_STEPS`], and the batch of
/// the Gpu suite, [`DIFFTEST_GPU`], which `check-difftest --prepare` and `--runs-only` can run outside and inside the GPU
/// lock instead). The flag on
/// a suite that has none of them is an error, so it can never be a silent no-op. `--skip-bench` likewise leaves out the
/// steps of [`BENCH_UNIT_STEPS`] and `--only-bench` keeps only them (the second tuple element is then the rest of the
/// suite, which does not run); both are errors on a suite without those steps, and `--only-bench` with `--skip-difftest`
/// is refused. The steps of the two parts together are the steps of the suite, each once, in the suite's order.
pub(crate) fn plan_suite(
    suite: Suite,
    skip_difftest: bool,
    bench: BenchSelect,
) -> Result<(Vec<Step>, Vec<Step>), String> {
    let steps = suite.steps();
    let is_difftest = |step: &Step| DIFFTEST_UNIT_STEPS.contains(step) || *step == DIFFTEST_GPU;
    let is_bench = |step: &Step| BENCH_UNIT_STEPS.contains(step);
    if skip_difftest && !steps.iter().any(is_difftest) {
        return Err(format!(
            "--skip-difftest: suite {} has no differential-test step to skip (only Unit, Slangc and Gpu have)",
            suite.name()
        ));
    }
    if bench != BenchSelect::All && !steps.iter().any(is_bench) {
        let flag = if bench == BenchSelect::Skip {
            "--skip-bench"
        } else {
            "--only-bench"
        };
        return Err(format!(
            "{flag}: suite {} has no benchmark-workspace step (only Unit and Slangc have)",
            suite.name()
        ));
    }
    if bench == BenchSelect::Only {
        if skip_difftest {
            return Err(ONLY_BENCH_SKIP_DIFFTEST.to_owned());
        }
        let (only, rest): (Vec<Step>, Vec<Step>) = steps.into_iter().partition(is_bench);
        return Ok((only, rest));
    }
    let (skipped, run): (Vec<Step>, Vec<Step>) = steps.into_iter().partition(|step| {
        (skip_difftest && is_difftest(step)) || (bench == BenchSelect::Skip && is_bench(step))
    });
    Ok((run, skipped))
}

/// Whether `step` runs as parts, `gpu_jobs` at a time, rather than as the step's own call: only the Gpu suite's
/// `gust-compute-wgpu` call does, and not with `--gpu-jobs 1`.
fn runs_in_parts(step: Step, gpu_jobs: usize) -> bool {
    matches!(step, Step::GpuSuite | Step::GpuRoute) && gpu_jobs > 1
}

/// What the log and a failure call `step` when it runs with `gpu_jobs`: its own label, or the parallel form's.
fn run_label(step: Step, gpu_jobs: usize) -> String {
    if runs_in_parts(step, gpu_jobs) {
        if step == Step::GpuRoute {
            route_step_label(gpu_jobs)
        } else {
            step_label(gpu_jobs)
        }
    } else {
        step.label()
    }
}

/// Runs `step`: the Gpu suite's call as its test binaries and doc tests, `gpu_jobs` at a time (`in_parts`, given the
/// number), unless `gpu_jobs` is 1, which is exactly [`GPU_SUITE_CALL`] (`whole`, the step's own run, the rollback);
/// every other step runs as it is.
fn run_step_with(
    step: Step,
    gpu_jobs: usize,
    in_parts: &dyn Fn(usize) -> Result<(), String>,
    whole: &dyn Fn(Step) -> Result<(), String>,
) -> Result<(), String> {
    if runs_in_parts(step, gpu_jobs) {
        in_parts(gpu_jobs)
    } else {
        whole(step)
    }
}

fn run_step(step: Step, gpu_jobs: usize) -> Result<(), String> {
    run_step_with(
        step,
        gpu_jobs,
        &|width| {
            if step == Step::GpuRoute {
                run_parallel_route_suite(&workspace_root()?, width)
            } else {
                run_parallel_gpu_suite(&workspace_root()?, width)
            }
        },
        &|step| step.run(),
    )
}

/// How many of the slowest steps a passing suite lists.
const SLOWEST_STEPS: usize = 5;

/// The line printed right after a step returns: its seconds (one decimal) and its label.
fn step_time_line(label: &str, elapsed: Duration) -> String {
    format!("   step {:.1} s: {label}", elapsed.as_secs_f64())
}

/// The lines closing a passing suite: the slowest steps, slowest first (ties keep step order), then the summed step
/// seconds against the suite's wall seconds.
fn timing_summary(timings: &[(String, Duration)], wall: Duration) -> Vec<String> {
    let mut ranked: Vec<&(String, Duration)> = timings.iter().collect();
    ranked.sort_by_key(|timing| std::cmp::Reverse(timing.1));
    let mut lines: Vec<String> = ranked
        .into_iter()
        .take(SLOWEST_STEPS)
        .map(|(label, elapsed)| format!("   slowest: {:.1} s {label}", elapsed.as_secs_f64()))
        .collect();
    let sum: Duration = timings.iter().map(|(_, elapsed)| *elapsed).sum();
    lines.push(format!(
        "   steps {:.1} s of {:.1} s",
        sum.as_secs_f64(),
        wall.as_secs_f64()
    ));
    lines
}

fn run_suite(
    suite: Suite,
    skip_difftest: bool,
    bench: BenchSelect,
    gpu_jobs: usize,
) -> Result<(), String> {
    let name = suite.name();
    let (steps, skipped) = plan_suite(suite, skip_difftest, bench)?;
    println!("== suite {name}");
    if bench == BenchSelect::Only {
        println!(
            "-- ONLY the benchmark-workspace steps (--only-bench): the other {} step(s) of the suite do not run (`--skip-bench` runs them), so the coverage of the suite does not apply to this run",
            skipped.len()
        );
    } else {
        println!("   covers: {}", suite.covers());
        println!("   does not cover: {}", suite.not_covered());
        for step in &skipped {
            if BENCH_UNIT_STEPS.contains(step) {
                println!(
                    "-- SKIPPED by --skip-bench (left to `--only-bench`): {}",
                    step.label()
                );
            } else {
                println!(
                    "-- SKIPPED by --skip-difftest (left to the CI job `difftest`, or to `check-difftest --runs-only` for the Gpu batch): {}",
                    step.label()
                );
            }
        }
    }
    let suite_start = Instant::now();
    let mut timings: Vec<(String, Duration)> = Vec::new();
    for step in steps {
        let label = run_label(step, gpu_jobs);
        println!("-- {label}");
        let step_start = Instant::now();
        let result = run_step(step, gpu_jobs);
        let elapsed = step_start.elapsed();
        println!("{}", step_time_line(&label, elapsed));
        result.map_err(|error| format!("suite {name} failed at `{label}`: {error}"))?;
        timings.push((label, elapsed));
    }
    for line in timing_summary(&timings, suite_start.elapsed()) {
        println!("{line}");
    }
    if bench == BenchSelect::Only {
        println!(
            "Suite {name} passed for its benchmark-workspace steps only (--only-bench): the other {} step(s) were not run, so this is no pass of the suite.",
            skipped.len()
        );
    } else if skipped.is_empty() {
        println!(
            "Suite {name} passed. It does not cover {}.",
            suite.not_covered()
        );
    } else {
        println!(
            "Suite {name} passed with {} step(s) skipped by --skip-difftest or --skip-bench, which this run does not cover. \
             It does not cover {}.",
            skipped.len(),
            suite.not_covered()
        );
    }
    Ok(())
}

#[cfg(test)]
#[path = "tests/suite.rs"]
mod suite_tests;
