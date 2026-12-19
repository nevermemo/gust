use std::{
    env,
    ffi::OsString,
    fs,
    path::{Path, PathBuf},
    process::Command,
    time::Duration,
};

use crate::{
    arch::check_arch,
    check_cfg::check_cfg_report,
    checks::{GOLDEN_SPIRV_SETS, check_dual, tests_not_ok},
    difftest::check_difftest_report,
    docs::docs_check,
    gallery::check_gallery_gpu_report,
    gpu_jobs::{EXAMPLE_JOBS_VARIABLE, JobOutput, example_jobs, run_example_calls},
    lint::lint,
    precompiled::check_precompiled_report,
    process::{
        CheckRecord, HELPER_VARIABLE, TestTotals, report_check, repository_helper, require_command,
        require_tests_ran, run_capture, run_cargo_test_captured, run_cargo_test_captured_under,
        run_checked, run_checked_owned, run_direct_args, step_time_line, sum_test_results,
        without_colors, workspace_command,
    },
    reflect::{BuildOptions, build_slang_reflect},
    release::check_release_report,
    shader::{compile_golden_spirv, copy_logical_note},
    suite::{
        BENCH_GPU_CHECK, DEBUG_CLIPPY_CHECK, DEBUG_GPU_CHECK, DIFFTEST_CARGO_CALLS,
        run_bench_adapter_tests, run_debug_adapter_tests, run_debug_switch_clippy,
    },
    time::now_utc,
    ui::check_ui,
    validation::{AdapterRecord, ArtifactRecord, GitStamp, RunInfo, sha256_hex, write_validation},
    web::{check_web_report, preflight_tools},
    workspace::{EXAMPLES, EXPECTED_SPIRV, SMOKE_EXAMPLES, workspace_root, workspace_test_args},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VerifyMode {
    Smoke,
    Fast,
    Gpu,
    Examples,
    Artifacts,
    Full,
}

impl VerifyMode {
    pub(crate) fn from_name(value: &str) -> Result<Self, String> {
        match value.to_ascii_lowercase().as_str() {
            "smoke" => Ok(Self::Smoke),
            "fast" => Ok(Self::Fast),
            "gpu" => Ok(Self::Gpu),
            "examples" => Ok(Self::Examples),
            "artifacts" => Ok(Self::Artifacts),
            "full" => Ok(Self::Full),
            _ => Err(format!("unknown verify mode `{value}`")),
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Smoke => "smoke",
            Self::Fast => "fast",
            Self::Gpu => "gpu",
            Self::Examples => "examples",
            Self::Artifacts => "artifacts",
            Self::Full => "full",
        }
    }
}

pub(crate) struct VerifyCommand {
    pub(crate) mode: VerifyMode,
    pub(crate) record: bool,
    /// `--skip-web`: the Full mode leaves out `check-web` (see [`integration_checks`]).
    pub(crate) skip_web: bool,
}

/// The flag that lets the Full mode go without the browser run, on a machine that has no Chrome or no WebGPU adapter.
pub(crate) const SKIP_WEB_FLAG: &str = "--skip-web";

impl VerifyCommand {
    pub(crate) fn parse(args: &[String]) -> Result<Self, String> {
        let mut mode = VerifyMode::Smoke;
        let mut record = None;
        let mut skip_web = false;
        let mut index = 0;
        while index < args.len() {
            match args[index].as_str() {
                SKIP_WEB_FLAG => skip_web = true,
                "--full" | "-Full" | "--Full" => mode = VerifyMode::Full,
                "--mode" | "-Mode" => {
                    index += 1;
                    let Some(value) = args.get(index) else {
                        return Err("--mode needs a value".into());
                    };
                    mode = VerifyMode::from_name(value)?;
                }
                "--record" => record = Some(true),
                "--no-record" => record = Some(false),
                other => mode = VerifyMode::from_name(other)?,
            }
            index += 1;
        }
        if skip_web && mode != VerifyMode::Full {
            return Err(format!(
                "{SKIP_WEB_FLAG} applies to the full mode only (the other modes never run check-web)"
            ));
        }
        Ok(Self {
            mode,
            record: record.unwrap_or(mode == VerifyMode::Full),
            skip_web,
        })
    }
}

/// One of the integration checks that the Full mode runs after its own steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Integration {
    /// Run `cargo xtask <name>` in process and record it.
    Run(&'static str),
    /// Leave it out because the caller asked to (`--skip-web`); the skip is printed and recorded.
    Skip(&'static str),
}

/// The integration checks of a mode, in order (plan M4 section 14, item 3; plan M5 R1-13). The Full mode runs the
/// whole `check-precompiled`, the whole `check-web` and, last, `check-difftest` (all eight seeds on the hardware
/// adapter, plus the `short_circuit` GPU test: m5.c2), with no silent skip: a machine without Chrome or a WebGPU
/// adapter fails the web check, naming the cause, unless `skip_web` turns it into a recorded [`Integration::Skip`].
/// The batch comes last because it is the only one of the three whose verdict depends on generated programs, so a
/// disagreement it finds does not hide whether the other two passed. The artifact export and `spirv-val` checks of
/// `check-artifacts` are part of the Full mode's own steps. The other modes run none of these.
pub(crate) fn integration_checks(mode: VerifyMode, skip_web: bool) -> Vec<Integration> {
    if mode != VerifyMode::Full {
        return Vec::new();
    }
    vec![
        Integration::Run("check-precompiled"),
        Integration::Run("check-release"),
        if skip_web {
            Integration::Skip("check-web")
        } else {
            Integration::Run("check-web")
        },
        Integration::Run("check-difftest"),
    ]
}

/// `cargo xtask check-full [--skip-web]`: the Full mode, always recorded.
pub(crate) fn check_full(args: &[String]) -> Result<(), String> {
    match args {
        [] => verify(VerifyMode::Full, true),
        [flag] if flag == SKIP_WEB_FLAG => verify_with(VerifyMode::Full, true, true),
        _ => Err(format!(
            "check-full takes no argument except {SKIP_WEB_FLAG}"
        )),
    }
}

pub(crate) fn verify(mode: VerifyMode, record: bool) -> Result<(), String> {
    verify_with(mode, record, false)
}

/// What a run leaves out on request: the browser check of the Full mode (`--skip-web`) and the fixture goldens of
/// `check-artifacts` (`--skip-goldens`). Only the Full mode takes the first ([`VerifyCommand::parse`] refuses it
/// elsewhere); the second is `check-artifacts` alone.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RunSkips {
    pub(crate) web: bool,
    pub(crate) goldens: bool,
}

/// [`verify`] with `--skip-web`.
pub(crate) fn verify_with(mode: VerifyMode, record: bool, skip_web: bool) -> Result<(), String> {
    verify_run(
        mode,
        record,
        RunSkips {
            web: skip_web,
            goldens: false,
        },
    )
}

/// The flag that makes `check-artifacts` compile and validate the fixture goldens only: no example runs, no adapter.
pub(crate) const GOLDENS_ONLY_FLAG: &str = "--goldens-only";

/// The flag that makes `check-artifacts` run the examples and validate their own SPIR-V files only.
pub(crate) const SKIP_GOLDENS_FLAG: &str = "--skip-goldens";

/// The name of the left-out half in the closing line of a `--skip-goldens` run (see [`closing_line`]).
pub(crate) const SKIPPED_GOLDENS: &str = "the fixture goldens of check-artifacts (--skip-goldens)";

/// The name of the left-out half in the closing line of a `--goldens-only` run.
pub(crate) const SKIPPED_EXAMPLES: &str = "the examples part of check-artifacts (--goldens-only)";

/// The line a `--skip-goldens` run prints where it leaves the goldens out, as `--skip-web` prints its skip.
pub(crate) fn skipped_goldens_notice() -> String {
    format!(
        "check-artifacts: the fixture goldens are SKIPPED on request ({SKIP_GOLDENS_FLAG}); \
         `cargo xtask check-artifacts {GOLDENS_ONLY_FLAG}` checks them and needs no adapter. \
         This run is not the full artifact check"
    )
}

/// The line a `--goldens-only` run prints at its start: the examples part was not run.
pub(crate) fn skipped_examples_notice() -> String {
    format!(
        "check-artifacts: the examples part is NOT RUN ({GOLDENS_ONLY_FLAG}); \
         `cargo xtask check-artifacts {SKIP_GOLDENS_FLAG}` runs the examples and needs an adapter. \
         This run is not the full artifact check"
    )
}

/// Which part of `check-artifacts` the command line names. The three parts are told apart by the type, so the adapter
/// path ([`verify_run`]) can never be handed `--goldens-only`: [`check_artifacts`] sends each part to its own function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ArtifactPart {
    /// Both parts in one call, as `check-artifacts` without a flag and the Full mode do.
    Both,
    /// The fixture goldens of [`GOLDEN_SPIRV_SETS`] only (`--goldens-only`).
    GoldensOnly,
    /// The examples' runs and the validation of their own `.spv` files only (`--skip-goldens`).
    SkipGoldens,
}

impl ArtifactPart {
    pub(crate) fn parse(args: &[String]) -> Result<Self, String> {
        match args {
            [] => Ok(Self::Both),
            [flag] if flag == GOLDENS_ONLY_FLAG => Ok(Self::GoldensOnly),
            [flag] if flag == SKIP_GOLDENS_FLAG => Ok(Self::SkipGoldens),
            _ => Err(format!(
                "check-artifacts takes no argument, {GOLDENS_ONLY_FLAG} or {SKIP_GOLDENS_FLAG} (not both)"
            )),
        }
    }
}

/// `cargo xtask check-artifacts [--goldens-only | --skip-goldens]`. The check writes no `.ai/VALIDATION.json` in any
/// form, so a split run never replaces the record of a full one.
pub(crate) fn check_artifacts(args: &[String]) -> Result<(), String> {
    match ArtifactPart::parse(args)? {
        ArtifactPart::Both => verify_run(VerifyMode::Artifacts, false, RunSkips::default()),
        ArtifactPart::SkipGoldens => verify_run(
            VerifyMode::Artifacts,
            false,
            RunSkips {
                web: false,
                goldens: true,
            },
        ),
        ArtifactPart::GoldensOnly => check_goldens_only(),
    }
}

/// The goldens part of `check-artifacts` alone. Its child processes are `slangc` (`-version`, and one compile per
/// golden entry), `spirv-val` (`--version`, and one validation per file) and `spirv-dis` (the `OpCopyLogical` count of
/// each file, in `copy_logical_note`), plus the `/?` probes of `require_command`. It runs no cargo call, no
/// `adapter_info`, no example and no browser, and no code that creates a wgpu instance or device, so it needs no
/// adapter on any backend. The Slang pin is checked as in `verify_inner`; the reflection helper is not needed (the
/// goldens are compiled with `slangc` directly) and is not built.
fn check_goldens_only() -> Result<(), String> {
    let root = workspace_root()?;
    require_command("slangc")?;
    require_command("spirv-val")?;
    println!("{}", skipped_examples_notice());
    let mut checks = Vec::new();
    let mut artifacts = Vec::new();
    run_checked(&root, &mut checks, "slangc", &["-version"])?;
    let slangc_output = checks.last().map(printed_text).unwrap_or_default();
    check_slangc_pin(&slangc_output, &pin_rule(&root)?)?;
    run_checked(&root, &mut checks, "spirv-val", &["--version"])?;
    let mut goldens = Vec::new();
    for (area, stems, expected) in GOLDEN_SPIRV_SETS {
        goldens.extend(compile_golden_spirv(&root, area, stems, expected)?);
    }
    validate_spirv_files(&root, &mut checks, &mut artifacts, goldens)?;
    println!("{}", closing_line(&[SKIPPED_EXAMPLES.to_owned()]));
    Ok(())
}

/// `spirv-val` for Vulkan 1.2 on each file, in order, with the artifact record (name and SHA-256), the `Validated`
/// line and the `OpCopyLogical` note of each.
fn validate_spirv_files(
    root: &Path,
    checks: &mut Vec<CheckRecord>,
    artifacts: &mut Vec<ArtifactRecord>,
    files: Vec<PathBuf>,
) -> Result<(), String> {
    for artifact in files {
        let path = artifact.to_string_lossy().into_owned();
        run_checked(
            root,
            checks,
            "spirv-val",
            &["--target-env", "vulkan1.2", &path],
        )?;
        let file = artifact
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("<invalid>")
            .to_owned();
        let bytes = fs::read(&artifact).map_err(|error| error.to_string())?;
        artifacts.push(ArtifactRecord {
            file: file.clone(),
            sha256: sha256_hex(&bytes),
        });
        println!("Validated {file}");
        println!("  {}", copy_logical_note(&artifact));
    }
    Ok(())
}

fn verify_run(mode: VerifyMode, record: bool, skips: RunSkips) -> Result<(), String> {
    let root = workspace_root()?;
    let started = now_utc();
    // Taken before the checks run: the record names the tree they ran against.
    let git = GitStamp::read(&root);
    let mut checks = Vec::new();
    let mut artifacts = Vec::new();
    let mut adapter = None;
    let mut skipped = Vec::new();
    let result = verify_inner(
        &root,
        mode,
        skips,
        &mut checks,
        &mut artifacts,
        &mut adapter,
        &mut skipped,
    );
    if record {
        let run = RunInfo {
            mode,
            started: &started,
            git: &git,
            adapter: adapter.as_ref(),
            skipped: &skipped,
        };
        write_validation(&root, &run, result.as_ref().err(), &checks, &artifacts)?;
    }
    result?;
    println!("{}", closing_line(&skipped));
    Ok(())
}

/// The start of the name of each wasm32 build that `check-cfg` skipped for want of the standard library (Fast mode).
pub(crate) const WASM_SKIP_PREFIX: &str = "check-cfg skipped: ";

/// The last line of a passing run. Checks left out on request (`--skip-web`) and wasm32 builds skipped for want of the
/// target are named apart: the first make the run "not the full release record", the second ask for `--require-wasm`.
pub(crate) fn closing_line(skipped: &[String]) -> String {
    let (wasm, requested): (Vec<&String>, Vec<&String>) = skipped
        .iter()
        .partition(|name| name.starts_with(WASM_SKIP_PREFIX));
    let mut line = String::from("GUST verification passed");
    if !requested.is_empty() {
        let names: Vec<&str> = requested.iter().map(|name| name.as_str()).collect();
        line.push_str(&format!(
            ", with {} skipped on request: this is not the full release record",
            names.join(", ")
        ));
    }
    if !wasm.is_empty() {
        line.push_str(&format!(
            ", {} wasm32 builds skipped (the target is not installed; install it, pass --require-wasm or run check-full)",
            wasm.len()
        ));
    }
    line.push('.');
    line
}

/// Run `check-cfg` in process and record it; its skipped wasm32 builds join `skipped`.
fn run_check_cfg(
    root: &Path,
    require_wasm: bool,
    checks: &mut Vec<CheckRecord>,
    skipped: &mut Vec<String>,
) -> Result<(), String> {
    let outcome = check_cfg_report(root, require_wasm).map(|report| {
        skipped.extend(
            report
                .skipped
                .iter()
                .map(|name| format!("{WASM_SKIP_PREFIX}{name}")),
        );
        format!("{}\n", report.line)
    });
    run_integration(checks, "check-cfg", outcome)
}

/// The name `--skip-web` records for the browser entry of the gallery's GPU part (beside `check-web`).
pub(crate) const GALLERY_BROWSER_SKIP: &str = "check-gallery web-hello browser run";

/// The tools of `check-web` are looked up at the start of a Full run that will run it, with `probe` (check-web's own
/// lookups). Every other run, including Full with `--skip-web`, does not look: it never runs `check-web`.
fn web_preflight(
    mode: VerifyMode,
    skip_web: bool,
    probe: impl FnOnce() -> Result<(), String>,
) -> Result<(), String> {
    if mode != VerifyMode::Full || skip_web {
        return Ok(());
    }
    probe().map_err(|error| {
        format!(
            "{error}\n  check-full runs check-web, which needs this tool; install it, or pass {SKIP_WEB_FLAG} \
             (the run is then recorded as not the full release record)"
        )
    })
}

/// Run one integration check in process and record it like `check-dual`. On failure the returned error carries the
/// check's own message (the cause), not the generic "found 1 problem".
fn run_integration(
    checks: &mut Vec<CheckRecord>,
    name: &'static str,
    outcome: Result<String, String>,
) -> Result<(), String> {
    let cause = outcome.as_ref().err().cloned();
    report_check(checks, name, outcome.map_err(|error| vec![error])).map_err(
        |generic| match cause {
            Some(cause) if cause.starts_with(name) => cause,
            Some(cause) => format!("{name} failed: {cause}"),
            None => generic,
        },
    )
}

fn verify_inner(
    root: &Path,
    mode: VerifyMode,
    skips: RunSkips,
    checks: &mut Vec<CheckRecord>,
    artifacts: &mut Vec<ArtifactRecord>,
    adapter: &mut Option<AdapterRecord>,
    skipped: &mut Vec<String>,
) -> Result<(), String> {
    let skip_web = skips.web;
    // Before anything else: a missing tool of check-web must not show up after the long steps.
    web_preflight(mode, skip_web, preflight_tools)?;
    // Cheapest checks first; they need only git, and check-ui needs cargo (no slangc, no GPU).
    if matches!(
        mode,
        VerifyMode::Smoke | VerifyMode::Fast | VerifyMode::Full
    ) {
        lint(root, checks)?;
        docs_check(root, checks)?;
        check_arch(root, checks)?;
        check_ui(root, checks)?;
    }
    require_command("cargo")?;
    require_command("rustc")?;
    require_command("slangc")?;
    if matches!(mode, VerifyMode::Artifacts | VerifyMode::Full) {
        require_command("spirv-val")?;
    }
    run_checked(root, checks, "rustc", &["--version"])?;
    run_checked(root, checks, "slangc", &["-version"])?;
    let slangc_output = checks.last().map(printed_text).unwrap_or_default();
    prepare_helper(root, Some(&slangc_output))?;
    // A bad width fails here, before any GPU step.
    let example_width = mains_width(mode, env::var(EXAMPLE_JOBS_VARIABLE).ok().as_deref())?;
    // Before the first GPU step: no adapter, or one that cannot be named, fails the run here and the record says null.
    *adapter = Some(record_adapter(root, checks)?);
    clear_generated_output(root, mode)?;
    for step in cargo_steps(mode) {
        let args = match step {
            CargoStep::Mains => {
                run_example_mains(root, mode, example_width, checks)?;
                continue;
            }
            CargoStep::Call(args) => args,
        };
        run_checked_owned(root, checks, "cargo", &args)?;
        if let Some(record) = checks.last_mut()
            && let Err(error) = guard_call(mode, &args, &record.stdout)
        {
            // The process exited 0, so the record must not say success: no exit status, and the reason.
            record.exit_code = None;
            record
                .stderr
                .push_str(&format!("test-count guard: {error}\n"));
            return Err(error);
        }
        // The runtime crates per feature set and for wasm32 (m13.sfix2): no workspace-wide build compiles them, so a
        // gated unused import or a broken cfg showed only in CI. Fast and Full only (Smoke stays small), right after the
        // seconds-long format check. Full requires the wasm32 standard library as CI does; Fast skips the wasm32 runs
        // when it is missing, and the closing line says so ([`closing_line`]).
        if args.first().is_some_and(|name| name == "fmt")
            && matches!(mode, VerifyMode::Fast | VerifyMode::Full)
        {
            run_check_cfg(root, mode == VerifyMode::Full, checks, skipped)?;
        }
    }
    if matches!(mode, VerifyMode::Examples | VerifyMode::Full) {
        // The strict proof of the subgroups capability (M8, slice m8.e): its own cargo calls, one of them under a
        // profile of its own, so it runs in process and is recorded like the other xtask checks.
        let outcome = check_strict_subgroups_example(root)
            .map(|summary| format!("{summary}\n"))
            .map_err(|error| vec![error]);
        report_check(checks, STRICT_SUBGROUPS_PACKAGE, outcome)?;
    }
    if mode == VerifyMode::Full {
        // The whole Gpu suite under the `dev+subgroups` profile (M8, m8.z, S3 of the M8 sanity checks): the pinned
        // gust-wgpu targets and then every test of gust-algo, whose subgroup body is selected only by that profile. The
        // workspace tests above are the plain run (`dev`: the portable bodies), so without this step nothing in the
        // release gate ran that body. It runs in process and is recorded like the other xtask checks.
        let outcome = check_gpu_suite_under_profile(root, FULL_GPU_PROFILE)
            .map(|summary| format!("{summary}\n"))
            .map_err(|error| vec![error]);
        report_check(checks, FULL_GPU_PROFILE_CHECK, outcome)?;
        // The adapter tests of the benchmark workspace (m14.benchgpu), the same list and judging as the Gpu suite's step.
        // Full runs the Gpu tier on one adapter, so they run once, here, as one recorded step.
        let outcome = run_bench_adapter_tests(root).map_err(|error| vec![error]);
        report_check(checks, BENCH_GPU_CHECK, outcome)?;
        // The `gpu_assert!` tests under `GUST_DEBUG=1` (m14.g3a1), the Gpu suite's own step: without it the release gate
        // would never run the debug build on the adapter. Nothing else builds that unit, so the variable flips nothing.
        let outcome = run_debug_adapter_tests(root).map_err(|error| vec![error]);
        report_check(checks, DEBUG_GPU_CHECK, outcome)?;
        // Clippy under the switch on the same targets (m15.dbgbuild). The switch flips the fingerprint of every crate
        // that uses the macros, so the cost falls on the next run's switch-off clippy calls, which rebuild them.
        let outcome = run_debug_switch_clippy(root).map_err(|error| vec![error]);
        report_check(checks, DEBUG_CLIPPY_CHECK, outcome)?;
    }
    if runs_check_dual(mode) {
        // The dual build and the example runs with the CPU twin (D26): its cargo calls are its own, with their own
        // target directory and rustflags, so it runs in process and is recorded like the other xtask checks.
        let outcome = check_dual(&[])
            .map(|()| "check-dual passed (full mode)\n".to_owned())
            .map_err(|error| vec![error]);
        report_check(checks, "check-dual", outcome)?;
    }
    if matches!(mode, VerifyMode::Artifacts | VerifyMode::Full) {
        run_checked(root, checks, "spirv-val", &["--version"])?;
        let mut spv = fs::read_dir(root.join(GENERATED_DIR))
            .map_err(|error| error.to_string())?
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| path.extension().is_some_and(|extension| extension == "spv"))
            .collect::<Vec<_>>();
        spv.sort();
        let found = spv
            .iter()
            .filter_map(|path| path.file_name())
            .map(|name| name.to_string_lossy().into_owned())
            .collect::<Vec<_>>();
        compare_artifact_names(EXPECTED_SPIRV, &found)?;
        // The goldens of tests/fixtures (M6: vectors, products, uniforms; M7: map, grid, workgroup, par_for, reduce,
        // scan, compact) are compiled here and validated like the examples' files: no example uses a vector or a
        // uniform, and the M7 kernels are exported by tests and libraries, so nothing else covers their SPIR-V. A
        // golden of several kernels is compiled one section at a time (shader::golden_sections). Their expected names
        // are kept apart from EXPECTED_SPIRV.
        // `--skip-goldens` leaves them to a `--goldens-only` call (which needs no adapter), says so and records it.
        if skips.goldens {
            println!("{}", skipped_goldens_notice());
            skipped.push(SKIPPED_GOLDENS.to_owned());
        } else {
            for (area, stems, expected) in GOLDEN_SPIRV_SETS {
                spv.extend(compile_golden_spirv(root, area, stems, expected)?);
            }
        }
        validate_spirv_files(root, checks, artifacts, spv)?;
    }
    // Last: the slowest checks, and the ones that need the most (a registry download, Chrome with a WebGPU adapter).
    for step in integration_checks(mode, skip_web) {
        match step {
            Integration::Run("check-difftest") => {
                let outcome = check_difftest_report(&[]).map(|summary| format!("{summary}\n"));
                run_integration(checks, "check-difftest", outcome)?;
            }
            Integration::Run("check-precompiled") => {
                let outcome = check_precompiled_report(&[]).map(|summary| format!("{summary}\n"));
                run_integration(checks, "check-precompiled", outcome)?;
            }
            Integration::Run("check-release") => {
                let outcome = check_release_report(&[]).map(|summary| {
                    format!(
                        "{summary}
"
                    )
                });
                run_integration(checks, "check-release", outcome)?;
            }
            Integration::Run("check-web") => {
                let outcome = check_web_report(&[]).map(|summary| format!("{summary}\n"));
                run_integration(checks, "check-web", outcome)?;
            }
            Integration::Run(other) => return Err(format!("unknown integration check `{other}`")),
            Integration::Skip(name) => {
                println!(
                    "{name}: SKIPPED on request ({SKIP_WEB_FLAG}); this run is not the full release record, \
                     and VALIDATION.json says so"
                );
                skipped.push(name.to_owned());
            }
        }
    }
    // The GPU part of `check-gallery` (m10.g0): `cargo run --release` per gallery program on the adapter, and the page of
    // `web-hello` in headless Chrome through the runner of `check-web` (m10.g9). It is not part of `integration_checks`:
    // that list is pinned by tests, and only this part of the gallery check belongs to the full gate (the Slang and
    // no-Slang parts run in CI). `--skip-web` leaves the browser entry out like it leaves out `check-web`: the part
    // prints the skip, the record names it, and Chrome is not needed.
    if mode == VerifyMode::Full {
        let outcome = check_gallery_gpu_report(!skip_web).map(|summary| format!("{summary}\n"));
        run_integration(checks, "check-gallery", outcome)?;
        if skip_web {
            skipped.push(GALLERY_BROWSER_SKIP.to_owned());
        }
    }
    Ok(())
}

/// The helper file `GUST_SLANG_REFLECT` names, when it is set and the file exists. Anything else (unset, empty, a
/// missing file) is `None`, and the caller builds the helper into the default place as before.
pub(crate) fn environment_helper(value: Option<OsString>) -> Option<PathBuf> {
    let path = PathBuf::from(value.filter(|value| !value.is_empty())?);
    path.is_file().then_some(path)
}

/// What `verify` does about the reflection helper.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum HelperPlan {
    /// Build it into the default place, `<root>/target/slang-reflect`, refreshing it when it is out of date.
    Build,
    /// Use this file, which `GUST_SLANG_REFLECT` names; it is checked against `slangc` first ([`check_helper_tag`]).
    Use(PathBuf),
}

/// A helper that `GUST_SLANG_REFLECT` names is used as it is, except when it is the default output of this checkout
/// (`<root>/target/slang-reflect/gust-slang-reflect`): that one is still built, so it follows a change of the helper
/// source or of Slang as before (the local wrapper names exactly that file). Anything else, or no variable, or a
/// missing file, builds into the default place.
pub(crate) fn helper_plan(root: &Path, value: Option<OsString>) -> HelperPlan {
    let Some(path) = environment_helper(value) else {
        return HelperPlan::Build;
    };
    let default = repository_helper(root);
    match (fs::canonicalize(&path), fs::canonicalize(&default)) {
        (Ok(named), Ok(default)) if named == default => HelperPlan::Build,
        _ => HelperPlan::Use(path),
    }
}

/// The file that holds the pin, the one place the version lives: `gust::toolchain` (D109, mr.t2).
const PIN_SOURCE: &str = "crates/gust/src/toolchain.rs";

/// The declaration of the constant that holds the pin in [`PIN_SOURCE`].
const PIN_DECLARATION: &str = "pub const SLANG_PIN: &str = \"";

/// The declaration of the list of validated builds in [`PIN_SOURCE`].
const VALIDATED_DECLARATION: &str = "pub const VALIDATED_BUILDS: &[&str] = &[";

/// The Slang version `cargo gust` is pinned to: the string of the one `SLANG_PIN` constant in `source`. `None` when
/// there is not exactly one such line or its value is empty.
pub(crate) fn slang_pin(source: &str) -> Option<String> {
    let mut found = source.lines().filter_map(|line| {
        let line = line.trim();
        line.strip_prefix(PIN_DECLARATION)?
            .strip_suffix("\";")
            .map(str::to_owned)
    });
    let pin = found.next()?;
    (found.next().is_none() && !pin.is_empty() && !pin.contains('"')).then_some(pin)
}

/// The other `slangc -version` tags that count as the pin: the strings of the `VALIDATED_BUILDS` list of `source`
/// (empty when the list is empty). Together with [`slang_pin`] this is the rule of `matches_pin` in `gust::toolchain`,
/// read from the same source so the two cannot drift: adding a validated build there admits it here too. `None`
/// when the constant is missing or not closed.
pub(crate) fn slang_validated_builds(source: &str) -> Option<Vec<String>> {
    let rest = source.split_once(VALIDATED_DECLARATION)?.1;
    let list = rest.split_once("];")?.0;
    let mut builds = Vec::new();
    for line in list.lines() {
        let line = line.split("//").next().unwrap_or_default();
        for piece in line.split('"').skip(1).step_by(2) {
            builds.push(piece.to_owned());
        }
    }
    Some(builds)
}

/// The pin of `cargo gust` and the extra tags that count as it, from [`PIN_SOURCE`].
pub(crate) struct PinRule {
    pub(crate) pin: String,
    pub(crate) validated: Vec<String>,
}

impl PinRule {
    /// The rule of `matches_pin` in `gust::toolchain`: the tag is the pin, or it extends the pin and is a validated
    /// build.
    pub(crate) fn admits(&self, tag: &str) -> bool {
        tag == self.pin || (tag.starts_with(&self.pin) && self.validated.iter().any(|v| v == tag))
    }
}

pub(crate) fn pin_rule_of(source: &str) -> Result<PinRule, String> {
    Ok(PinRule {
        pin: slang_pin(source)
            .ok_or_else(|| format!("cannot read the one SLANG_PIN constant of {PIN_SOURCE}"))?,
        validated: slang_validated_builds(source)
            .ok_or_else(|| format!("cannot read the VALIDATED_BUILDS list of {PIN_SOURCE}"))?,
    })
}

pub(crate) fn pin_rule(root: &Path) -> Result<PinRule, String> {
    let source = fs::read_to_string(root.join(PIN_SOURCE))
        .map_err(|error| format!("cannot read {PIN_SOURCE}: {}", error.kind()))?;
    pin_rule_of(&source)
}

/// The reflection schema xtask requires of the helper: `schema=3` (mx.t0a) or the later `schema=4` (m9.r2h, which adds
/// arrays and writes them only when a program has one). Since mx.k every compile passes the
/// kernel's stage as a seventh argument, which a helper of schema 2 refuses with its usage text, so an older helper is
/// refused here, at the gate, and not at its first compile.
const HELPER_SCHEMA: &str = "3";
/// The schemas a helper may print: [`HELPER_SCHEMA`] and the one that adds arrays.
const HELPER_SCHEMAS: [&str; 2] = [HELPER_SCHEMA, "4"];

/// Fails unless the helper writes the schema xtask reads and was built against the Slang the pin names (the pin
/// itself, or a validated build, see [`PinRule`]). `which` says what the helper is, for the message, which names both
/// tags and how to get a helper of the pin.
pub(crate) fn check_helper_pin(
    helper_output: &str,
    rule: &PinRule,
    which: &str,
) -> Result<(), String> {
    let Some(tag) = helper_tag(helper_output) else {
        return Err(format!("{which} printed no `slang=<tag>` for `--version`"));
    };
    let pin = &rule.pin;
    if !rule.admits(tag) {
        return Err(format!(
            "{which} was built against Slang `{tag}`, but the pin is `{pin}`; use the helper of the managed install, \
             `<root>/helper/{pin}/gust-slang-reflect{suffix}` (`cargo gust slang install`, then `cargo gust slang \
             build-helper`; the root is GUST_SLANG_HOME, by default `<CARGO_HOME or ~/.cargo>/gust/slang`), and \
             name it with {HELPER_VARIABLE}, with SLANG_SDK pointing at that install when xtask builds the helper \
             itself; do not overwrite a helper that other builds share",
            suffix = env::consts::EXE_SUFFIX
        ));
    }
    let schema = helper_output
        .split_whitespace()
        .find_map(|word| word.strip_prefix("schema="));
    if !schema.is_some_and(|schema| HELPER_SCHEMAS.contains(&schema)) {
        return Err(format!(
            "{which} prints `schema={}`, but xtask needs `schema=3` or `schema=4` (a helper of an older schema \
             cannot take the stage argument); rebuild it with the current `cargo gust slang build-helper --force` \
             (`cargo xtask build-slang-reflect --force` in the GUST repository)",
            schema.unwrap_or("<none>")
        ));
    }
    Ok(())
}

/// Fails unless `slangc -version` reports the pin (or a validated build, see [`PinRule`]). It runs on every path of
/// [`prepare_helper`], so a managed `SLANG_SDK` and a helper of the pin do not hide an older `slangc` that comes first
/// on `PATH`: the tools would run as a mixed toolchain.
pub(crate) fn check_slangc_pin(slangc_output: &str, rule: &PinRule) -> Result<(), String> {
    let Some(tag) = slangc_output
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
    else {
        return Err("`slangc -version` printed nothing".to_owned());
    };
    if rule.admits(tag) {
        return Ok(());
    }
    Err(format!(
        "`slangc -version` is `{tag}`, but the pin is `{}`; put the pinned slangc first on PATH (`cargo gust slang \
         install`, then the `bin` directory of `cargo gust slang locate`) and point SLANG_SDK at that install",
        rule.pin
    ))
}

/// Makes the reflection helper ready for the checks that follow (`verify`, `check-feature reflection`, `doctor`).
///
/// A helper that `GUST_SLANG_REFLECT` names (see [`helper_plan`]) is used as it is: it is not rebuilt, and nothing
/// is built into `target/slang-reflect`. It must carry the pin's Slang build tag, and, when `slangc_output` is given
/// (the output of `slangc -version`), that compiler's tag as well; a helper of another build is refused with a
/// message that names the tags. Otherwise the helper is built from `SLANG_SDK` or `VULKAN_SDK` into the default
/// place, and the result must carry the pin too, so a Slang SDK of another version is refused instead of being used
/// silently. On every path the `slangc` on `PATH` must report the pin as well: `slangc_output` when the caller ran
/// `slangc -version` already, else it is run here (a `PATH` without `slangc` is not an error here: the callers that
/// need one require it themselves). The helper's path is not printed: it is a machine path.
pub(crate) fn prepare_helper(root: &Path, slangc_output: Option<&str>) -> Result<(), String> {
    prepare_helper_with(
        root,
        env::var_os(HELPER_VARIABLE),
        slangc_output,
        &|| build_slang_reflect(BuildOptions::default()),
        &helper_version_output,
        &path_slangc_version,
    )
}

/// What `slangc -version` on `PATH` prints (standard output and error), or `None` when it cannot be run.
fn path_slangc_version() -> Option<String> {
    let output = Command::new("slangc").arg("-version").output().ok()?;
    Some(format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    ))
}

/// [`prepare_helper`] with the variable, the build, the `--version` run of a helper and the `slangc -version` run on
/// `PATH` given, so the tests can judge each path.
pub(crate) fn prepare_helper_with(
    root: &Path,
    variable: Option<OsString>,
    slangc_output: Option<&str>,
    build: &dyn Fn() -> Result<(), String>,
    version_of: &dyn Fn(&Path) -> Result<String, String>,
    slangc_now: &dyn Fn() -> Option<String>,
) -> Result<(), String> {
    let rule = pin_rule(root)?;
    let pin = &rule.pin;
    let slangc = slangc_output.map(str::to_owned).or_else(slangc_now);
    if let Some(slangc) = &slangc {
        check_slangc_pin(slangc, &rule)?;
    }
    match helper_plan(root, variable) {
        HelperPlan::Build => {
            build()?;
            let built = version_of(&repository_helper(root))?;
            check_helper_pin(&built, &rule, "the helper built into target/slang-reflect")
        }
        HelperPlan::Use(helper) => {
            let named = version_of(&helper)?;
            check_helper_pin(
                &named,
                &rule,
                &format!("the helper named by {HELPER_VARIABLE}"),
            )?;
            if let Some(slangc) = &slangc {
                check_helper_tag(&named, slangc)?;
            }
            let schema = named
                .split_whitespace()
                .find_map(|word| word.strip_prefix("schema="))
                .unwrap_or("?");
            println!(
                "Using the reflection helper named by {HELPER_VARIABLE}: its Slang tag is the pin `{pin}`, its reflection schema is {schema}."
            );
            Ok(())
        }
    }
}

/// The output of `<helper> --version`. A failure names the variable, not the path, and hides the path in the helper's
/// own message.
fn helper_version_output(helper: &Path) -> Result<String, String> {
    let output = Command::new(helper)
        .arg("--version")
        .output()
        .map_err(|error| {
            format!(
                "could not run `--version` of the helper named by {HELPER_VARIABLE}: {}",
                error.kind()
            )
        })?;
    let stderr = String::from_utf8_lossy(&output.stderr)
        .replace(helper.to_string_lossy().as_ref(), "<helper>");
    if !output.status.success() {
        return Err(format!(
            "`--version` of the helper named by {HELPER_VARIABLE} failed (exit {}): {}",
            output.status.code().unwrap_or(-1),
            stderr.trim()
        ));
    }
    Ok(format!(
        "{}\n{stderr}",
        String::from_utf8_lossy(&output.stdout)
    ))
}

/// Everything a finished check printed. `slangc -version` prints its version on standard error (Linux, release
/// archive), so the standard output alone can be empty.
pub(crate) fn printed_text(record: &CheckRecord) -> String {
    format!("{}\n{}", record.stdout, record.stderr)
}

/// The Slang build tag a helper reports: the `slang=<tag>` word of `gust-slang-reflect schema=3 slang=2026.20`.
pub(crate) fn helper_tag(output: &str) -> Option<&str> {
    output
        .split_whitespace()
        .find_map(|word| word.strip_prefix("slang="))
        .filter(|tag| !tag.is_empty())
}

/// Fails unless the helper was built against the compiler `slangc -version` names: its tag must equal the first
/// line of that output exactly (a release prints the bare pin, a source build its own tag, and the helper reports
/// the same one for the same install). The message names both tags.
pub(crate) fn check_helper_tag(helper_output: &str, slangc_output: &str) -> Result<(), String> {
    let Some(helper) = helper_tag(helper_output) else {
        return Err(format!(
            "the helper named by {HELPER_VARIABLE} printed no `slang=<tag>` for `--version`"
        ));
    };
    let Some(slangc) = slangc_output
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
    else {
        return Err("`slangc -version` printed nothing".to_owned());
    };
    if helper == slangc {
        return Ok(());
    }
    Err(format!(
        "the helper named by {HELPER_VARIABLE} was built against Slang `{helper}`, but `slangc -version` is `{slangc}`; \
         rebuild it (`cargo gust slang build-helper`) or unset {HELPER_VARIABLE}"
    ))
}

/// The directory the examples export their Slang, WGSL and SPIR-V to (ignored by git, never committed).
const GENERATED_DIR: &str = "generated-wgpu";

/// The cargo call that prints the selected adapter as one JSON line (`crates/gust-wgpu/examples/adapter_info.rs`).
pub(crate) const ADAPTER_INFO_ARGS: [&str; 7] = [
    "run",
    "--locked",
    "--quiet",
    "-p",
    "gust-compute-wgpu",
    "--example",
    "adapter_info",
];

/// Runs [`ADAPTER_INFO_ARGS`] and reads the adapter from its output. A failed run, a run that prints nothing, and
/// output that does not name an adapter all fail the step; the record of the check then carries no exit code.
fn record_adapter(root: &Path, checks: &mut Vec<CheckRecord>) -> Result<AdapterRecord, String> {
    run_checked(root, checks, "cargo", &ADAPTER_INFO_ARGS)?;
    let Some(record) = checks.last_mut() else {
        return Err("the adapter step left no check record".to_owned());
    };
    adapter_from_check(record)
}

/// Reads the adapter from the captured output of the finished adapter check. When the output does not name one, the
/// process still exited 0, so the record must not say success: no exit code, and the reason on stderr.
pub(crate) fn adapter_from_check(record: &mut CheckRecord) -> Result<AdapterRecord, String> {
    AdapterRecord::parse(&record.stdout).inspect_err(|error| {
        record.exit_code = None;
        record.stderr.push_str(&format!("adapter guard: {error}\n"));
    })
}

/// Whether a mode checks the exported artifacts and so starts from an empty [`GENERATED_DIR`].
pub(crate) fn clears_generated_output(mode: VerifyMode) -> bool {
    matches!(mode, VerifyMode::Artifacts | VerifyMode::Full)
}

/// Empties [`GENERATED_DIR`] under `root` before the examples export into it, for the modes that check the
/// artifacts. The directory is ignored by git and survives between runs, so without this a file of a deleted or
/// renamed kernel would still satisfy the name check and pass `spirv-val`. A missing directory is fine (the examples
/// create it); any other failure fails the step, because stale files would then remain.
pub(crate) fn clear_generated_output(root: &Path, mode: VerifyMode) -> Result<(), String> {
    if !clears_generated_output(mode) {
        return Ok(());
    }
    let directory = root.join(GENERATED_DIR);
    // `remove_dir_all` removes a symlink or junction itself, not its target.
    match fs::remove_dir_all(&directory) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(format!("could not clear {GENERATED_DIR}: {error}")),
    }
    fs::create_dir_all(&directory)
        .map_err(|error| format!("could not recreate {GENERATED_DIR}: {error}"))
}

/// The Slang tests of the core library in the release profile (the Full mode and suite).
/// `cfg(not(debug_assertions))` tests, such as the source-map fallback, run only here. The two filters after `--`
/// are ORed by libtest: `slang` (everything under the Slang emitter, as before) and the one release-only `gust::cpu`
/// test, which the `slang` substring does not match.
pub(crate) const RELEASE_SLANG_TESTS: [&str; 9] = [
    "test",
    "--locked",
    "--release",
    "-p",
    "gust-compute",
    "--lib",
    "--",
    "slang",
    "cpu::tests::invocations_are_capped_at_the_id_range_in_release",
];

/// The known-mismatch ledger in the release profile (the Full mode). The ledger asserts the plain-Rust outcome
/// of every row for the `overflow-checks` mode it detects at run time (D38); the debug run (Gpu suite) covers
/// checks on, this run covers checks off, so both branches of every mode-keyed row run on every full gate.
/// `--nocapture` (m5.f1, review) lets the run print, on stderr, the adapter, the detected overflow mode and the `S2 |`
/// rows of the ledger: that is the release evidence in the log. The tests print to stderr only, so the `test .. ok`
/// lines of standard output, which the guard reads ([`check_counted_call`]), stay whole.
pub(crate) const RELEASE_LEDGER_TEST: [&str; 9] = [
    "test",
    "--locked",
    "--release",
    "-p",
    "gust-compute-wgpu",
    "--test",
    "mismatch",
    "--",
    "--nocapture",
];

/// The tests of `crates/gust-wgpu/tests/mismatch.rs`, all of which the release ledger call must report `ok`. A count
/// alone would pass with one of them `#[ignore]`d, renamed or deleted, because the others still run; the guard
/// ([`check_counted_call`]) therefore also requires `0 ignored` and each of these names (m5.f1, sanity checks of M5).
/// Adding, renaming or removing a test of that file changes this list in the same commit.
pub(crate) const RELEASE_LEDGER_TESTS: [&str; 6] = [
    "known_mismatches_pin_the_gpu_the_plain_rust_and_the_cpu_twin_outcome",
    "every_pinned_ledger_id_is_documented_and_every_documented_id_is_pinned",
    "the_emitted_wgsl_uses_plain_operators_and_conversions",
    "the_ledger_mode_is_the_overflow_mode_of_this_crate",
    "the_out_of_bounds_store_twin_stops_at_the_store_after_a_load_that_succeeded",
    "a_kernel_without_storage_parameters_runs_on_the_twin",
];

/// The clippy call for `crates/gust-wgpu/tests/debug_assert.rs`, `debug_log.rs`, `debug_generated.rs`,
/// `debug_capture.rs`, `debug_graph.rs`, `debug_trace.rs`, `debug_capture_textures.rs` (m15.texcap) and
/// `debug_indirect.rs` (m15.indcheck). Each file is
/// declared `test = false` in the crate's manifest (so the plain Gpu step never builds it with the switch off, m14.g3a1),
/// and `--all-targets` selects only targets with `test = true`; this call names them, so the workspace clippy call
/// before it does not leave them unlinted.
///
/// This call runs with the switch unset, like every other clippy call of a gate and of CI. The traced copy of a kernel
/// body (`GUST_DEBUG=1`, m15.t1) is linted by the Full mode's own step, [`DEBUG_CLIPPY_CHECK`] (m15.dbgbuild), over the
/// targets of the debug GPU step.
pub(crate) const DEBUG_ASSERT_CLIPPY: [&str; 23] = [
    "clippy",
    "--locked",
    "-p",
    "gust-compute-wgpu",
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
    "--",
    "-D",
    "warnings",
];

/// Every cargo call a mode makes after its prerequisite checks, in order, as the arguments
/// after `cargo`. `verify_inner` runs exactly this list, so a test of it is a test of the mode:
/// the Full mode is the release gate and must not lose a step unnoticed.
pub(crate) fn cargo_calls(mode: VerifyMode) -> Vec<Vec<String>> {
    let owned = |args: &[&str]| args.iter().map(|arg| (*arg).to_owned()).collect::<Vec<_>>();
    let mut calls = Vec::new();
    if matches!(
        mode,
        VerifyMode::Smoke | VerifyMode::Fast | VerifyMode::Full
    ) {
        calls.push(owned(&["fmt", "--all", "--", "--check"]));
    }
    if matches!(mode, VerifyMode::Smoke | VerifyMode::Full) {
        calls.push(owned(&[
            "clippy",
            "--locked",
            "--workspace",
            "--all-targets",
            "--",
            "-D",
            "warnings",
        ]));
        calls.push(owned(&DEBUG_ASSERT_CLIPPY));
    }
    match mode {
        VerifyMode::Fast => {
            calls.push(owned(&["test", "--locked", "-p", "gust-compute-macros"]));
            calls.push(owned(&["test", "--locked", "-p", "gust-compute", "--lib"]));
            calls.push(owned(&["test", "--locked", "-p", "gust-compute-wgpu"]));
        }
        VerifyMode::Gpu => {
            calls.push(owned(&GPU_SUITE_CALL));
            calls.push(owned(&ALGO_GPU_CALL));
        }
        VerifyMode::Smoke => calls.push(workspace_test_args()),
        VerifyMode::Full => {
            calls.push(workspace_test_args());
            // The harness crate is a workspace of its own: format, clippy and its tests (m5.c2, fix round 2).
            calls.extend(DIFFTEST_CARGO_CALLS.iter().map(|args| owned(args)));
            calls.push(owned(&RELEASE_SLANG_TESTS));
            calls.push(owned(&RELEASE_LEDGER_TEST));
        }
        VerifyMode::Examples | VerifyMode::Artifacts => {}
    }
    if matches!(mode, VerifyMode::Examples | VerifyMode::Full) {
        for example in EXAMPLES {
            // `--include-ignored`, not `--ignored`: the examples' ordinary tests (the CPU twin against the host
            // reference, the derivation-domain guards) run here too, next to the GPU tests they gate.
            calls.push(owned(&["test", "-p", example, "--", "--include-ignored"]));
        }
    }
    for example in examples_to_run(mode) {
        calls.push(owned(&example_run_args(example)));
    }
    calls
}

/// The examples whose mains a mode runs, in order (the last calls of [`cargo_calls`]).
fn examples_to_run(mode: VerifyMode) -> &'static [&'static str] {
    match mode {
        VerifyMode::Smoke => SMOKE_EXAMPLES,
        VerifyMode::Examples | VerifyMode::Artifacts | VerifyMode::Full => EXAMPLES,
        VerifyMode::Fast | VerifyMode::Gpu => &[],
    }
}

/// Whether a mode runs its example mains together ([`run_example_mains`]): the modes that check the artifacts or the
/// whole examples. The smoke mode runs two and keeps them one after another.
fn runs_mains_together(mode: VerifyMode) -> bool {
    matches!(
        mode,
        VerifyMode::Examples | VerifyMode::Artifacts | VerifyMode::Full
    )
}

/// Whether a cargo call is one [`example_run_args`] builds.
fn is_example_run(call: &[String]) -> bool {
    call.first().is_some_and(|name| name == "run")
}

/// One step of the cargo calls of a mode: a call of its own, or the example mains run together.
#[derive(Clone, Debug, PartialEq, Eq)]
enum CargoStep {
    Call(Vec<String>),
    Mains,
}

/// The cargo calls of `mode` ([`cargo_calls`]) as steps: in the modes that run their mains together the example mains
/// (the last calls) become one [`CargoStep::Mains`] at the place of the first of them; every other call stays a step.
fn cargo_steps(mode: VerifyMode) -> Vec<CargoStep> {
    let mut steps = Vec::new();
    let mut mains_seen = false;
    for call in cargo_calls(mode) {
        if runs_mains_together(mode) && is_example_run(&call) {
            if !mains_seen {
                mains_seen = true;
                steps.push(CargoStep::Mains);
            }
        } else {
            steps.push(CargoStep::Call(call));
        }
    }
    steps
}

/// The width at which `mode` runs its example mains for the value of [`EXAMPLE_JOBS_VARIABLE`]; a bad value is an error
/// in the modes that run them together and ignored in the others.
fn mains_width(mode: VerifyMode, value: Option<&str>) -> Result<usize, String> {
    if runs_mains_together(mode) {
        example_jobs(value)
    } else {
        Ok(1)
    }
}

/// The example mains of `mode` as `cargo run` calls, at most `width` at a time (see [`EXAMPLE_JOBS_VARIABLE`]; 1 is
/// one after another). The calls, arguments, environment and directory are the ones `run_checked` used. Each main's
/// output is buffered and printed whole in the order of [`EXAMPLES`], then its step line, so the log reads as one after
/// another. A main that fails does not stop the others: all run and print, each record is kept, and the error names
/// every failure ([`judge_example_mains`]).
fn run_example_mains(
    root: &Path,
    mode: VerifyMode,
    width: usize,
    checks: &mut Vec<CheckRecord>,
) -> Result<(), String> {
    let calls = examples_to_run(mode)
        .iter()
        .map(|example| {
            example_run_args(example)
                .iter()
                .map(|argument| (*argument).to_owned())
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let results = run_example_calls(root, &calls, width, |index, (output, elapsed)| {
        print!("{}", output.stdout);
        eprint!("{}", output.stderr);
        println!(
            "{}",
            step_time_line(*elapsed, "cargo", &calls[index].join(" "))
        );
    });
    let (records, outcome) = judge_example_mains(&calls, results);
    checks.extend(records);
    outcome
}

/// The records and the verdict for the example mains `calls` and their results (in the order of `calls`): one record
/// per main that ran, with its exit code when the status has one, in order; the error names every main that failed and
/// every one that did not run, and there is none when all passed.
fn judge_example_mains(
    calls: &[Vec<String>],
    results: Vec<Option<(JobOutput, Duration)>>,
) -> (Vec<CheckRecord>, Result<(), String>) {
    let mut records = Vec::new();
    let mut failures = Vec::new();
    let mut results = results.into_iter();
    for call in calls {
        let Some((output, _)) = results.next().flatten() else {
            failures.push(format!("cargo {} did not run", call.join(" ")));
            continue;
        };
        let exit_code = output
            .status
            .strip_prefix("exit ")
            .and_then(|code| code.parse::<i32>().ok());
        if !output.success {
            failures.push(format!(
                "cargo {} failed ({})",
                call.join(" "),
                output.status
            ));
        }
        records.push(CheckRecord {
            program: "cargo".to_owned(),
            arguments: call.clone(),
            exit_code,
            stdout: output.stdout,
            stderr: output.stderr,
        });
    }
    let outcome = if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("; "))
    };
    (records, outcome)
}

/// Whether a mode also runs `cargo xtask check-dual` (full mode, GPU): only the release gate does, after its cargo
/// calls. It is not part of [`cargo_calls`] because it is a check of its own, not one cargo call.
pub(crate) fn runs_check_dual(mode: VerifyMode) -> bool {
    mode == VerifyMode::Full
}

/// Whether a cargo call of a mode must run at least one test: the examples' tests (`--include-ignored`, which
/// also must leave nothing ignored), the name-filtered release Slang tests and the release ledger (`0 ignored` and
/// every name of [`RELEASE_LEDGER_TESTS`]). The unfiltered package and the other integration-target calls are not
/// counted here; they have no filter that can match nothing.
fn counts_tests(call: &[String]) -> bool {
    call.iter().any(|arg| arg == "--include-ignored")
        || call.iter().map(String::as_str).eq(RELEASE_SLANG_TESTS)
        || is_release_ledger(call)
}

/// Whether `call` is [`RELEASE_LEDGER_TEST`].
fn is_release_ledger(call: &[String]) -> bool {
    call.iter().map(String::as_str).eq(RELEASE_LEDGER_TEST)
}

/// `cargo xtask check-ledger`: runs exactly [`RELEASE_LEDGER_TEST`] and judges its output with the guard of the Full
/// mode ([`check_counted_call`]), so that the release gate and the nightly list of the `gpu-software` workflow share
/// one guard. Needs `slangc`, the reflection helper (prepared as `verify` does) and a Vulkan adapter, and is
/// evidence only for the adapter the ledger lines name.
pub(crate) fn check_ledger(args: &[String]) -> Result<(), String> {
    if !args.is_empty() {
        return Err("check-ledger takes no arguments".to_owned());
    }
    require_command("slangc")?;
    let root = workspace_root()?;
    // As `verify` does before its first GPU step: the helper named by `GUST_SLANG_REFLECT` must match the Slang on
    // `PATH`, or is built when the variable is unset.
    prepare_helper(&root, None)?;
    let call = owned_args(&RELEASE_LEDGER_TEST);
    let (_, stdout) = run_cargo_test_captured(&root, &call)?;
    check_counted_call(&call, &stdout)?;
    println!(
        "check-ledger passed: the release ledger ran {} named tests, 0 ignored",
        RELEASE_LEDGER_TESTS.len()
    );
    Ok(())
}

fn owned_args(args: &[&str]) -> Vec<String> {
    args.iter().map(|arg| (*arg).to_owned()).collect()
}

/// The cargo call of the Gpu mode: every test of `gust-wgpu`, the unit tests of the library, each integration test
/// file and the doc tests.
pub(crate) const GPU_SUITE_CALL: [&str; 4] = ["test", "--locked", "-p", "gust-compute-wgpu"];

/// The cargo call of the device-resident algorithms (m7.r1): every test of `gust-algo`, the `gpu::` ones on the first
/// adapter. Run after [`GPU_SUITE_CALL`] in the Gpu mode and by the Gpu suite, so the lavapipe job runs it too.
pub(crate) const ALGO_GPU_CALL: [&str; 4] = ["test", "--locked", "-p", "gust-algo"];

/// The adapter tests of `gust-algo`, by name: the `gpu::` tests of `tests::gpu`, the `gpu_` tests of `tests::record`
/// (the recording form on an adapter), those of `tests::batch` (the ops of a batch, m14.s2f2a) and those of its child
/// module `tests::gpu::binning` (the binning operation, m14.bin1). Each must be
/// reported `ok`, and no other test of those three modules whose name starts `gpu` may exist
/// ([`check_algo_gpu_counts`]), so a deleted or an unpinned adapter test fails the gate. The twins would still satisfy
/// a plain "at least one test ran". Adding or removing such a test changes this list in the same commit.
pub(crate) const ALGO_GPU_TESTS: [&str; 90] = [
    "tests::batch::gpu_an_identity_rule_over_nothing_writes_its_value_through_submit_and_encode",
    "tests::batch::gpu_an_op_reads_the_output_of_another_op_in_the_same_frame",
    "tests::batch::gpu_compact_over_frames_with_a_shrinking_count",
    "tests::batch::gpu_every_op_of_a_batch_equals_the_immediate_functions_over_three_frames",
    "tests::batch::gpu_min_and_max_over_zero_elements_are_refused_by_submit_and_encode",
    "tests::batch::gpu_n_frames_make_n_submissions_after_the_seal",
    "tests::batch::gpu_ops_over_zero_elements_give_their_identities_and_empty_outputs",
    "tests::batch::gpu_stages_lists_each_output_of_a_compaction_with_its_view_and_ticket",
    "tests::batch::gpu_the_wrapping_sum_wraps_past_two_to_the_32",
    "tests::batch::gpu_two_frames_in_flight_each_equal_their_own_immediate_results",
    // The binning tests (m14.bin1) are a child module of `tests::gpu`, so they carry its prefix.
    "tests::gpu::binning::gpu_a_binning_list_is_one_batch_and_rebuilds_take_no_new_buffers",
    "tests::gpu::binning::gpu_a_plan_past_the_binding_limit_is_a_device_limit_error_before_any_buffer",
    "tests::gpu::binning::gpu_a_plan_refuses_an_empty_shape_and_operands_of_the_wrong_length",
    "tests::gpu::binning::gpu_an_out_of_range_key_is_skipped_and_nothing_is_written_out_of_bounds",
    "tests::gpu::binning::gpu_binning_equals_the_host_counting_sort_at_every_boundary",
    "tests::gpu::binning::gpu_binning_past_a_lowered_workgroup_limit_is_split_and_equals_the_host_reference",
    "tests::gpu::binning::gpu_each_gather_writes_its_payload_in_cell_order_at_every_boundary",
    "tests::gpu::gpu_a_compaction_chain_runs_on_the_device_with_the_device_count",
    "tests::gpu::gpu_a_compaction_past_a_lowered_workgroup_limit_is_split_and_equals_the_host_reference",
    "tests::gpu::gpu_a_compaction_past_the_binding_limit_is_a_device_limit_error_before_any_dispatch",
    "tests::gpu::gpu_a_first_pass_past_a_lowered_workgroup_limit_is_split_and_equals_the_host_reference",
    "tests::gpu::gpu_a_gather_guards_the_index_bound_and_the_count",
    "tests::gpu::gpu_a_gather_refuses_a_count_that_is_not_one_element_and_buffers_of_another_device",
    "tests::gpu::gpu_a_reused_scan_output_holds_no_stale_data",
    "tests::gpu::gpu_a_scan_into_a_buffer_of_the_wrong_length_is_refused",
    "tests::gpu::gpu_a_scan_into_a_callers_buffer_equals_the_host_reference",
    "tests::gpu::gpu_a_scan_into_past_a_lowered_workgroup_limit_is_split_and_equals_the_host_reference",
    "tests::gpu::gpu_a_scan_into_the_input_buffer_itself_is_refused",
    "tests::gpu::gpu_a_scan_is_one_batch_of_three_five_or_seven_dispatches",
    "tests::gpu::gpu_a_scan_past_a_lowered_workgroup_limit_is_split_and_equals_the_host_reference",
    "tests::gpu::gpu_a_scan_past_the_binding_limit_is_a_device_limit_error_before_any_dispatch",
    "tests::gpu::gpu_a_user_kernel_gathers_structs_by_the_compaction_indices",
    "tests::gpu::gpu_an_empty_compaction_has_a_resident_zero_count",
    "tests::gpu::gpu_an_input_past_the_binding_limit_is_a_device_limit_error_before_any_dispatch",
    "tests::gpu::gpu_big_2_pow_24_plus_1000_compaction_equals_the_host_reference",
    "tests::gpu::gpu_big_2_pow_24_plus_1000_scans_equal_the_host_reference",
    "tests::gpu::gpu_big_2_pow_24_plus_1000_sum_wrapping_equals_the_host_reference",
    "tests::gpu::gpu_compaction_dispatch_counts_are_the_mask_the_reduction_the_scan_and_the_scatter",
    "tests::gpu::gpu_compaction_is_exact_at_every_boundary",
    "tests::gpu::gpu_compaction_leaves_the_flags_alone_and_returns_its_buffers",
    "tests::gpu::gpu_empty_inputs",
    "tests::gpu::gpu_evidence_block_sum_equals_the_reference_and_v1_whichever_body_the_build_selects",
    "tests::gpu::gpu_float_min_and_max_are_exact",
    "tests::gpu::gpu_float_sum_of_the_tie_ladder_is_within_the_bound",
    "tests::gpu::gpu_float_sums_are_within_the_per_level_bound",
    "tests::gpu::gpu_integer_sums_min_and_max_are_exact_at_every_boundary",
    "tests::gpu::gpu_integer_sums_past_the_domain_wrap",
    "tests::gpu::gpu_min_of_an_empty_vector_is_empty_and_max_too",
    "tests::gpu::gpu_non_zero_flags_count_as_set",
    "tests::gpu::gpu_reductions_leave_the_input_alone_and_return_their_buffers",
    "tests::gpu::gpu_runs_the_deepest_compaction",
    "tests::gpu::gpu_runs_the_deepest_scans",
    "tests::gpu::gpu_runs_the_deepest_schedule",
    "tests::gpu::gpu_scans_are_exact_at_every_boundary",
    "tests::gpu::gpu_scans_leave_the_input_alone_and_return_their_buffers",
    "tests::gpu::gpu_scans_past_the_domain_wrap",
    "tests::gpu::gpu_sum_on_device_keeps_the_result_resident",
    "tests::gpu::gpu_timed_calls_return_the_untimed_values_and_report_one_batch",
    "tests::gpu::gpu_timed_empty_error_and_other_threads",
    "tests::gpu::gpu_timed_multi_batch_operations_sum_their_batches",
    "tests::gpu::gpu_timed_own_batch_and_reduce_share_one_scope",
    "tests::gpu::gpu_untimed_calls_are_unaffected_by_earlier_timed_scopes",
    "tests::gpu::gpu_v0_float_min_and_max_are_exact",
    "tests::gpu::gpu_v0_float_sums_are_within_the_per_level_bound",
    "tests::gpu::gpu_v0_integer_sums_min_and_max_are_exact_at_every_boundary",
    "tests::gpu::gpu_v0_runs_the_deepest_schedules",
    "tests::gpu::gpu_v0_scans_are_exact_at_every_boundary",
    "tests::gpu::gpu_v0_wrapping_sums_are_defined_modulo_2_32_for_every_input",
    "tests::gpu::gpu_v1_dispatch_counts_follow_the_schedules",
    "tests::gpu::gpu_v1_empty_inputs",
    "tests::gpu::gpu_v1_float_min_and_max_are_exact",
    "tests::gpu::gpu_v1_float_sum_of_the_tie_ladder_is_within_the_bound",
    "tests::gpu::gpu_v1_float_sums_are_within_the_per_level_bound",
    "tests::gpu::gpu_v1_integer_sums_min_and_max_are_exact_at_every_boundary",
    "tests::gpu::gpu_v1_runs_past_a_lowered_workgroup_limit_and_falls_back_to_v0_only_for_workgroup_memory",
    "tests::gpu::gpu_v1_runs_the_deepest_schedules",
    "tests::gpu::gpu_v1_scans_are_exact_at_every_boundary",
    "tests::gpu::gpu_v1_wrapping_sums_are_defined_modulo_2_32_for_every_input",
    "tests::gpu::gpu_variants_leave_the_input_alone_and_return_their_buffers",
    "tests::gpu::gpu_wrapping_sums_are_defined_modulo_2_32_for_every_input",
    "tests::record::gpu_a_plan_held_without_a_borrow_appends_over_any_operand",
    "tests::record::gpu_a_recorded_compaction_list_equals_the_immediate_results",
    "tests::record::gpu_a_recorded_list_runs_in_order_and_runs_again",
    "tests::record::gpu_a_recorded_reduction_list_equals_the_immediate_results",
    "tests::record::gpu_a_recorded_scan_list_equals_the_immediate_results",
    "tests::record::gpu_plans_refuse_operands_of_the_wrong_length_and_empty_shapes",
    "tests::record::gpu_recording_refuses_what_it_cannot_record",
    "tests::record::gpu_runs_of_one_plan_submitted_before_any_wait_equal_their_own_results",
    // The integration tests of `crates/gust-algo/tests/compact_split_flags.rs` (m14.lim-b): no module prefix.
    "gpu_nine_buffers_on_a_default_device_are_refused_and_the_packed_form_runs",
    "gpu_nine_buffers_on_a_raised_device_equal_the_packed_form_and_the_reference",
];

/// The shape of [`GPU_SUITE_CALL`]'s output: `passed` is the sum over every `test result:` line, `result_lines`
/// the number of those lines (one per test binary and doc-test run), which catches drift that cancels out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GpuSuitePin {
    pub(crate) passed: u64,
    pub(crate) result_lines: u64,
}

/// The pinned shape of [`GPU_SUITE_CALL`]'s output (D52, plan M5 R1-6), checked in the Gpu mode on every adapter and by
/// the Gpu suite (`cargo xtask test --suite Gpu`, m5.f1). Every `test result:` line must also read `ok` with
/// `0 failed; 0 ignored`.
///
/// This is the only place the numbers live (the `gpu-software` workflow only calls `verify --mode gpu`). Every
/// slice that adds or removes a Gpu test or test file bumps them in the same commit; drift fails loudly, by
/// design. Measured: 140 passed over 18 lines on the RTX 5090 at the m4.e1 merge (first CI run 123/17); 146 over
/// 20 is the value the workflow pinned at 672c5ca, moved here by slice m5.a2. To recompute them, on any adapter and
/// any OS, at the commit to be merged (a skipped assertion inside a test does not change the count; a failing test
/// does, so fix failures first):
///
/// ```text
/// GUST_PROFILE=dev cargo test --locked -p gust-compute-wgpu --no-fail-fast 2>&1 \
///   | grep '^test result:' | awk '{ sum += $4; n++ } END { print sum, n }'
/// ```
///
/// prints `<passed> <lines>`; the output must also show no line other than `0 failed; 0 ignored`.
///
/// Slice m9.rt2: 450 over 48 became 452 over 49. The new target `tests/workgroup_zero.rs` (two tests) runs on both
/// routes, so it is in this count. `tests/spirv_route.rs` needs the `spirv-route` feature (`required-features`), so a
/// build without it has no such target and prints no line; its tests are not in this count.
///
/// Slice m9.z: 452 over 49 became 453 over 49. One new test in `tests/coretests.rs`, which checks that the known route
/// limitation widens only the `CastInt` slots of CT-80 and CT-84 by the source integer (it needs no adapter and runs
/// with the feature off too). The two route tests that changed (`spirv_route.rs`, `workgroup_zero.rs`) keep their
/// count.
///
/// Slice m10.api1: 453 over 49 became 454 over 49. One new test in `tests/limits.rs`, the O5 pin: the infallible
/// `create_typed_buffer` above `max_buffer_size` panics in wgpu (it needs an adapter).
///
/// Slice m10.api2a.1 (W18): 454 over 49 became 458 over 49. Four new tests:
/// `timed_typed_transfers_report_their_bytes_and_round_trip` and
/// `pool_reserve_grows_geometrically_and_keeps_the_live_prefix` in `tests/typed.rs`, and
/// `enumerate_async_lists_the_adapters_enumerate_lists` and
/// `coherent_storage_is_reported_only_when_the_adapter_offers_it` in `tests/device_options.rs`.
/// (`create_zeroed_buffer_async` exists on `wasm32` only, so no native test reaches it; since m10.zb the browser check
/// `cargo xtask check-web` calls it and reads the buffer back as all zeros.)
///
/// Slice m10.k0: 458 over 49 became 459 over 49. One new doctest in `gust_wgpu`: the `gust_wgpu::guide` page compiles
/// the whole hello-gust program (`no_run`), counted on the existing `Doc-tests gust_wgpu` result line. The merge of k0
/// missed it because its PR did not run the lavapipe workflow; the push run on `main` caught it.
///
/// Slice m10.g3b: 459 over 49 became 464 over 49. Five new doctests in `gust_wgpu`, on the same result line: the
/// programs of guide chapters 4 (G2, G4) and 5 (G5, G6, G10), compiled `no_run`. Chapter 6's program is a plain-text
/// block, not an ignored test (the suite requires 0 ignored).
///
/// Slice m10.k1: 464 over 49 became 465 over 49. One new doctest in `gust_wgpu`, on the same result line: the first
/// block of guide chapter 9 (the kernel and host reference of the browser page, a `rust` block with an empty `main`,
/// compiled and run). The browser-side listing of that chapter is a plain-text block, not an ignored test.
///
/// Slice m10.k2: 465 over 49 became 504 over 49. Thirty-nine new doctests in `gust_wgpu`, on the same result line: one
/// example for each public host type of the crate (the device and policy types, the buffer, uniform, texture and
/// sampler types, the pool, graph and report types, the error and the job). They compile and run on the adapter, like
/// the other doctests of the crate.
///
/// Slice m10.ts2: 504 over 49 became 512 over 49. One unit test (`stamp_slots` in `graph.rs`), six new tests in
/// `tests/graph.rs` (the timed graph: same outputs as an untimed one, indirect passes, `pixel` passes, no dispatch
/// pass, zero-element dispatches at both ends, and the shared profiler under two threads) and one new doctest,
/// `HeadlessDevice::execute_graph_timed`; 504 + 1 + 6 + 1 = 512.
///
/// Slice m11.math: 512 over 49 became 516 over 50. The new test file `tests/float_math.rs` holds four tests and adds
/// one `test result:` line. Updated by count, not from a full Gpu suite run.
///
/// Slice m11.math2: 516 over 50 became 520 over 50. Four new tests in `tests/float_math.rs` (the exact group, `f32`
/// `rem_euclid`, the integer methods, `asin` and `acos`; the file runs eight tests, the one `test result:` line is
/// unchanged). Updated by count, not from a full Gpu suite run.
///
/// Slice m11.fetch: 520 over 50 became 524 over 51 (522 in the first round, four tests after the fix round). The new test file `tests/fetch.rs` holds four tests (the scatter by
/// the old value of `atomic_add` in 1-wide and 64-wide workgroups, the signed ticket cell, the wrapping `u32` ticket cell) and adds one `test result:` line. Updated by count, not from
/// a full Gpu suite run. A full Gpu suite on the m11.zf tree then counted 524 over 51 on the Radeon 890M and the RTX 5090.
///
/// Slice m11.tx: 524 over 51 became 525 over 51. One new test in `tests/textures.rs` (user structs named like the
/// Slang texture and sampler types, and a kernel parameter named `Texture2D`). Updated by count, not from a full Gpu
/// suite run.
///
/// Slice m11.g3: 525 over 51 became 528 over 52. The new test file `tests/consts.rs` holds three tests (module-level
/// `const` items read by kernels, the literal forms including `i32::MIN`, and a struct method and a closure that read
/// a const) and adds one `test result:` line. Updated by count, not from a full Gpu suite run. A full Gpu suite on the merged tree then counted
/// 528 over 52 on the Radeon 890M and the RTX 5090.
///
/// Slice m11.ld: 528 over 52 became 529 over 52. One new test in `tests/driver_sentinel.rs` (the float-compare
/// loop exit on the RTX 5090). Updated by count, not from a full Gpu suite run.
///
/// Slice m11.math3: 529 over 52 became 532 over 53. The new test file `tests/math3.rs` holds three tests (`mul_add`,
/// `hypot` and integer `pow`) and adds one `test result:` line. Updated by count, not from a full Gpu suite run.
///
/// Slice m11.g4a: 532 over 53 became 539 over 54. The new test file `tests/split.rs` holds seven tests (launches
/// split by hand through the split variant of a kernel) and adds one `test result:` line. Updated by count, not
/// from a full Gpu suite run. A full Gpu suite on the merged tree then counted 539 over 54 on both adapters.
///
/// Slice m11.g4b: 539 over 54 became 556 over 54. Nine more tests in `tests/split.rs` (the host splits) and eight
/// unit tests in `gust_wgpu` (the piece planner and the variant check), on existing `test result:` lines. A full
/// Gpu suite on the merged tree then counted 556 over 54 on both adapters.
///
/// Slice m11.r4fix: 556 over 54 became 560 over 54. One unit test in `gust_wgpu` (the run-time compiler decision)
/// and three tests in `tests/split.rs` (the hidden uniform's binding size, a split kernel with a module constant,
/// `mul_add` and `hypot`, a staged graph node), on existing `test result:` lines. Updated by count.
///
/// Slice m11.loops: 560 over 54 became 564 over 55. The new test file `tests/loop_exits.rs` holds four tests (the
/// loop-exit workaround forms of the m11.ld defect) and adds one `test result:` line. Updated by count.
///
/// Slice m11.xsplice: 564 over 55 became 566 over 56. The new test file `tests/shared_splice.rs` holds two tests
/// (two modules sharing items through a user-side `macro_rules!` splice, on the GPU and in each module's Slang text)
/// and adds one `test result:` line. Updated by count.
///
/// Slice m11.cexpr: 566 over 56 became 568 over 56. Two more tests in `tests/consts.rs` (the Rust values of the
/// constant expressions, and the expressions on the GPU against them), on an existing `test result:` line. The full
/// Gpu suite on dev `085a6e9` on the Radeon 890M matched 568 over 56 (recorded in STATUS, "Round 6 end").
///
/// Slice m11.psplit-a: 568 over 56 became 569 over 56. One more test in `crates/gust-wgpu/tests/split.rs` (a split
/// launch runs the variant's own precompiled artifact and equals the unsplit launch), on an existing line.
///
/// Slice m12.ifx: 569 over 56 became 571 over 57. The new test file `tests/value_if.rs` holds two tests (a value
/// `if` on the GPU and in the CPU twin, one branch per element) and adds one `test result:` line. Updated by count.
///
/// Slice m12.carr: 571 over 57 became 574 over 58. The new test file `tests/const_arrays.rs` holds three tests (the
/// host expectation, tables of 16, 8 and 4 entries read at dynamic indices in a loop, and a helper, a method, a closure,
/// a `bool` table and `.len()`, each on the GPU and on the CPU twin) and adds one `test result:` line. Updated by count.
///
/// Slice m13.matchu: 574 over 58 became 576 over 59. The new test file `tests/value_match_untyped.rs` holds two tests
/// (the host expectation, and an untyped value `match` on the GPU and in the CPU twin) and adds one `test result:`
/// line. Updated by count; the merge gate's full Gpu suite on the RTX 5090 checks it.
///
/// Slice m14.pad: 576 over 59 became 578 over 60. The new test file `tests/uniform_pad.rs` holds two tests (the
/// reflection record of three `#[pad]` uniforms against their padded Rust structs, and the structs built with the
/// generated `new` and read field by field on the GPU and on the CPU twin) and adds one `test result:` line. Updated by
/// count, then checked by full Gpu suite runs on the Radeon 890M (lane) and the RTX 5090 (merge gate).
///
/// Slice g2.insp: 578 over 60 became 591 over 61. The buffer inspector adds five unit tests to the library (layout
/// decoding, JSON rows, the bit-for-bit diff), one `no_run` doc test, and the new test file `tests/inspect.rs` with
/// seven GPU tests, which adds one `test result:` line. Updated by count; the merge gate's full Gpu suite on the RTX
/// 5090 checks it.
///
/// Slice m14.devshare.1: 591 over 61 became 604 over 65. The device-sharing slice adds new test files and library
/// unit tests (the coordinator measured 603 over 64 on the Radeon 890M at lane commit 90aadb2), and its fix round adds
/// `tests/device_share_default_opened.rs` (one test, one `test result:` line). Checked by a full Gpu suite run on the
/// Radeon 890M (lane).
///
/// Slice m14.encb: 604 over 65 became 618 over 66. The encode slice adds `tests/encode_batch.rs` (thirteen GPU tests,
/// one `test result:` line) and one doc test (the `encode_batch` example). Checked by a full Gpu suite run on the
/// Radeon 890M (lane); the RTX 5090 run is owed at the merge.
///
/// Slice g2.cap: 618 over 66 became 629 over 67. The capture slice adds `tests/capture.rs` (ten GPU tests, one
/// `test result:` line) and the `DeviceOptions::with_capture` doc test. Checked by a full Gpu suite run on the
/// Radeon 890M (lane); the RTX 5090 run is owed at the merge.
///
/// Slice m14.rtfix1: 629 over 67 became 642 over 67. The graph fixes add six unit tests to the library (the node
/// set, the hazard history twice, the random-graph oracle, the kept bind group of a node, the groups of two nodes) and
/// seven GPU tests to `tests/graph.rs` (a graph of forty-four nodes, the lowest producer named for a missing edge, an
/// overwrite after many readers, the pooled read-back staging buffers, a read-back buffer larger than its data, a
/// read-back above the staging ceiling, a read-back inside it), on existing lines. Checked by a full Gpu suite run
/// on the Radeon 890M at the merge; the RTX 5090 run is owed.
///
/// Slice m14.mapw1: 642 over 67 became 647 over 67. The struct-map slice adds five GPU tests to the existing
/// `tests/map.rs` (no new test file, so the `test result:` lines stay). Checked by a full Gpu suite run on the
/// Radeon 890M at the merge; the RTX 5090 run is owed.
///
/// Slice m14.enumr: 647 over 67 became 650 over 67. The adapter enumeration retry adds three unit tests to the
/// library's `headless::adapter` module (an empty list retried and logged once, an empty list after the attempts, a
/// first list returned at once), on existing lines. Checked by a full Gpu suite run on the Radeon 890M after the
/// merge; the RTX 5090 run is owed.
///
/// Slice m14.mapw2: 650 over 67 became 652 over 67 (the lane counted 647 to 649 on its older base). The wide-field
/// slice adds two GPU tests to `tests/map.rs` (a struct with a `Vec4` and a `Mat4` field, a struct that holds it), on
/// an existing line. Checked by a full Gpu suite run on the Radeon 890M at the merge; the RTX 5090 run is owed.
///
/// Slice m14.s2v: 652 over 67 became 657 over 68. The batch view slice adds the new test file `tests/batch_view.rs`
/// (five GPU tests, one `test result:` line). Checked by a full Gpu suite run on the Radeon 890M (lane); the RTX 5090
/// run is owed.
///
/// Slice m14.pfbg2: 657 over 68 became 661 over 68. The bind group reuse slice adds four library unit tests to
/// `dispatch::prepare` (identical consecutive dispatches share a group, a differing binding or kernel gets its own, a batch that
/// shares a group gives the same results), on existing lines. Checked by full Gpu suite runs on the Radeon 890M and
/// the RTX 5090 (lane).
///
/// Slice m14.lim-a: 661 over 68 became 673 over 69. The storage buffer option adds two library unit tests (the stated
/// number against faked adapter limits, nine to seventeen buffers against a raised limit), one `no_run` doc test
/// (`DeviceOptions::with_storage_buffers`) and the new test file `tests/storage_buffers.rs` (nine GPU tests, one
/// `test result:` line). Updated by count; checked by a full Gpu suite run on the Radeon 890M (lane).
///
/// Slice m14.pftrust1: 673 over 69 became 680 over 70. The unchecked-kernels option adds three unit tests to the library's
/// `compile::modules` module (the setting selects wgpu's checks all on or all off; only the `unsafe` constructor turns
/// them off; the module call passes the device's setting to wgpu, which needs an adapter) and the new test file `tests/unchecked_kernels.rs` (four GPU tests, one `test result:` line). Counted from
/// the test lists on the merged tree (rebased on m14.lim-a); a full Gpu suite run on both adapters is owed at
/// the merge.
///
/// Correction after the merges of m14.s2i and m14.pftrust1: 680 over 70 became 681 over 70. Slice m14.s2i added one
/// library unit test to `batch::counted` (`an_adapter_without_indirect_execution_takes_the_bounded_launch`) and left
/// the count unchanged, so the count above started one short. Checked by a full Gpu suite run on the Radeon 890M (a
/// merge gate on dev), which printed 681 over 70.
///
/// Slice m14.lazyts, merged on 681 over 70: 681 over 70 became 684 over 71. The lazy timestamp slice adds the new test
/// file `tests/lazy_timestamps.rs` (three GPU tests, one `test result:` line). Updated by count; the file passed on
/// both adapters in the lane, and the full Gpu suite is owed at the merge gate.
///
/// Slice m14.onepass, merged on 684 over 71: 684 over 71 became 696 over 72. The one-pass slice adds the new test file
/// `tests/one_pass.rs` (twelve GPU tests, one `test result:` line) and changes no other test count (`tests/pixel.rs`
/// gains an assertion in an existing test). Updated by count; the full Gpu suite run on the Radeon 890M at the merge
/// confirms it.
///
/// Slice m14.lim-b, merged on 696 over 72: 696 over 72 became 698 over 72. The batch refusal adds two library unit
/// tests to `check::limits` (`the_storage_buffer_refusal_names_the_count_the_limit_and_both_cures` and
/// `the_device_open_refusal_has_its_own_wording_without_the_launch_cures`), on an existing line; its other tests are
/// `#[ignore]`d example tests and a `gust-algo` integration test, which this call does not run. Updated by count; the
/// full Gpu suite run on the Radeon 890M after the merge confirms it.
///
/// Slice m14.s2s, merged on 698 over 72: 698 over 72 became 699 over 72. The struct element slice adds one GPU test to
/// `tests/limits.rs` (nine column buffers are a `DeviceLimit` against eight, the same data as one struct is two bindings)
/// on an existing line. Updated by count; the full
/// Gpu suite run on the Radeon 890M after the merge confirms it (the RTX 5090 ran the struct and limits tests, not the full
/// suite).
///
/// Slice m14.onepassts, merged on 699 over 72: 699 over 72 became 703 over 73. The inside-pass timestamp slice adds the
/// new test file `tests/inside_pass_timestamps.rs` (four GPU tests, one `test result:` line) and changes no other
/// test count (`tests/one_pass.rs` renames and widens one existing test, `tests/device_share.rs` gains a feature in its
/// hand-written request). Updated by count; the full Gpu suite run at the merge confirms it.
///
/// Slice m14.s2imerge, on 703 over 73: 703 over 73 became 704 over 73. The counted-stage pass slice adds one GPU test
/// to the existing `tests/inside_pass_timestamps.rs` (a device without stamps inside passes times a counted stage as
/// one pass of its own) and changes no other test count (`tests/one_pass.rs` and the mixed test of
/// `inside_pass_timestamps.rs` gain an assertion for the forced form). Updated by count (the four affected test files
/// ran on both adapters in the lane); the full Gpu suite run at the merge confirms it.
///
/// Slice m14.bzpre, on 703 over 73: 703 over 73 became 720 over 74 in the lane. `HeadlessDevice::precompile` adds
/// two library unit tests (`compile::precompile`, on the existing line), one doc test (the method's example, on the
/// existing doc-test line) and the new test file `tests/precompile.rs` (eleven GPU tests, one `test result:` line);
/// the two-level pipeline cache adds three unit tests to `cache` (the content key), on the existing line. Merged on
/// 704 over 73 (m14.s2imerge and m14.s2sc first): 721 over 74, measured by the full Gpu suite on the merged tree on
/// the Radeon 890M and on the RTX 5090.
///
/// Slice m14.bzview, on 703 over 73 (2026-11-27): 703 over 73 became 726 over 74. The buffer view slice adds four unit
/// tests to the library's `buffers::view` module (the length and the two rules, on layouts alone), four doc tests
/// (`GpuBufferView`, `BufferBinding::read_only_view`, and the compile-fail and control pair on `Resource for
/// GpuBufferView`) and the new test file `tests/buffer_view.rs` (fifteen GPU tests, one `test result:` line). The first
/// full `cargo test -p gust-compute-wgpu` of the lane printed 725 over 74 on the Radeon 890M and on the RTX 5090, with
/// fourteen tests in the new file; a review round added one (the reverse store at a split launch), so the pin is that
/// count plus one, and the new file alone printed 15 passed on both adapters. Merged on 721 over 74 (m14.bzpre
/// first): 744 over 75, measured by the full Gpu suite on the merged tree on the Radeon 890M and on the RTX 5090.
///
/// Slice m14.xchg, on 744 over 75: 744 over 75 became 749 over 75. The old value of `atomic_exchange` adds five tests
/// to the existing `tests/fetch.rs` (the contended cell in 64-wide workgroups, the signed cell, the list push, the
/// twin's own order, the emitted WGSL), so the one `test result:` line of that file is unchanged. Updated by count, not
/// from a full Gpu suite run.
///
/// Slice m14.g3a1 merged on dev with m14.g1: 749 over 75 became 750 over 76. m14.g1 adds `tests/generic_kernel.rs` (one
/// GPU test, one `test result:` line); `tests/debug_assert.rs` is `test = false` and counts in no plain run. Measured by
/// the whole Gpu suite on the merged tree on the RTX 5090 (the Radeon 890M half is owed).
///
/// Slice m14.c1 merged on dev: 750 over 76 became 752 over 77. The column group slice adds `tests/column_group.rs` (two
/// GPU tests, one `test result:` line). Measured by the whole Gpu suite on the merged tree on the RTX 5090 (the Radeon
/// 890M half is owed).
///
/// Slice m14.c1g: 752 over 77 became 754 over 78. It adds `tests/generic_column_group.rs` (two GPU tests, one
/// `test result:` line). Measured by the whole Gpu suite on the merged tree on the RTX 5090 (the Radeon 890M half is
/// owed).
///
/// Slice m14.mapmo1: 754 over 78 became 758 over 78. It adds four tests to the existing `tests/map.rs` (tuple results),
/// so the number of `test result:` lines is unchanged. The 758 is the measured sum of the whole Gpu suite on the RTX
/// 5090 (78 lines, 0 failed), not the arithmetic 754 + 4 (the Radeon 890M half is owed).
///
/// Slice m14.tmaw: 758 over 78 became 759 over 78. It adds one test to the existing `tests/math3.rs` (the observation of
/// `a * b + c`), so the number of `test result:` lines is unchanged. The 759 is the count the whole Gpu suite printed on
/// the RTX 5090 (78 lines, 0 failed): the first run passed 759 tests and failed only the pin check, and a rerun on the new
/// pin passed. The Radeon 890M half is owed.
///
/// Slice m14.arrlen: 759 over 78 became 760 over 78. It adds one test to the existing `tests/gpu_vec.rs` (a
/// hand-built bind group of `as_binding()` shows a pooled `GpuVec`'s live length), so the number of `test result:`
/// lines is unchanged. The 760 is the count the whole Gpu suite printed on the RTX 5090 (78 lines, 0 failed). The
/// Radeon 890M half is owed.
///
/// Slice m14.wgname: 760 over 78 became 761 over 78. It adds one test to the existing `tests/workgroup_zero.rs` (a
/// renamed `Workgroup<[T; N]>` parameter read past its length gives the clamped value), so the number of `test result:`
/// lines is unchanged. The 761 is the count the whole Gpu suite printed on the RTX 5090. The Radeon 890M half is owed.
///
/// Slice m14.dbuf: 761 over 78 became 766 over 79. The double-buffer slice adds the new test file
/// `tests/paired_batch.rs` (four GPU tests, one `test result:` line) and one unit test to the library's
/// `dispatch::prepared` module (the bind-group counter), on the existing library line. The 766 over 79 is what the whole
/// Gpu suite printed on the RTX 5090 (the Radeon 890M half is owed). [`GPU_ROUTE_PIN`] moved 774 over 79 to 779 over 80
/// in the same change, and the `GpuRoute` suite printed 80 result lines and 779 passed on the RTX 5090 (measured, not
/// counted).
///
/// Slice m14.renderuse (2026-12-04): 761 over 78 became 771 over 79. `RenderUse` adds two unit tests (the library's
/// line), one doc test (the type's example, the doc-test line) and the new test file `tests/render_use.rs` (seven GPU
/// tests, one `test result:` line). Updated by count; the full Gpu suite run on the RTX 5090 confirms it (the Radeon
/// 890M half is owed).
///
/// Merge of m14.renderuse onto m14.dbuf (2026-12-04): 766 over 79 became 776 over 80, the sum of both slices (761 plus
/// five and ten passed, 78 plus one test file each). The merge gate's Gpu suite on the RTX 5090 checks it.
///
/// Slice m14.fmt16 (2026-12-04): 761 over 78 became 768 over 79. The 16-bit float formats add the new test file
/// `tests/textures16.rs` (seven GPU tests at the first build, one `test result:` line); the one library unit test that
/// walked every format as a storage texture is replaced by one that states each format's uses, so the library's count
/// is unchanged. Updated by count, then measured: the whole Gpu suite on the RTX 5090 passed on 768 over 79 (the Radeon
/// 890M half is owed). The route pin moved with it, 774 over 79 to 781 over 80, and `cargo xtask test --suite GpuRoute`
/// on the RTX 5090 passed on it. The review round then added two GPU tests to `tests/textures16.rs` (the edge values
/// through a kernel store, and a nearest sample), so a tree with the round is 770 over 79 and 783 over 80 against this
/// base; the constants here are the first build's, to be recomputed at the merge.
///
/// Merge of m14.fmt16 onto main (2026-12-04): 776 over 80 became 785 over 81, main's measured count plus the slice's
/// nine `tests/textures16.rs` tests and its one result line. [`GPU_ROUTE_PIN`] moved 789 over 81 to 798 over 82 by
/// the same nine and one. The merge gate's Gpu suite and a `GpuRoute` run on the RTX 5090 check both.
///
/// Slice m15.adsupport (2026-12-04): the slice's delta over its base (761 over 78) is +3 passed and +1 result line. It
/// adds the test file `tests/differentiable.rs` (three tests: the marks in the emitted text, both targets compile the
/// text, and the gradient against finite differences on the GPU), so one more `test result:` line. The 764 over 79 below
/// is what the whole Gpu suite printed on the RTX 5090 before the review fixes (which add no test to this crate: the
/// new golden only adds a row to the existing `naga_layout` tests). Main has moved on since the base, so these two
/// constants are the slice's base plus its delta, not the merged numbers: the merge re-sums and measures them. The
/// Radeon 890M half is owed.
///
/// Merge of m15.adsupport onto main (2026-12-04): 785 over 81 became 788 over 82, main's measured count plus the
/// slice's three `tests/differentiable.rs` tests and its one result line. [`GPU_ROUTE_PIN`] moved 798 over 82 to
/// 801 over 83 by the same three and one. The merge gate's Gpu suite and a `GpuRoute` run on the RTX 5090 check both.
///
/// Slice m14.indenc (2026-12-04): 776 over 80 became 790 over 81, the slice's delta over b9f0f3de.
/// `HeadlessDevice::encode_dispatch_indirect` adds the new test file `tests/indirect_encoder.rs` (thirteen GPU tests,
/// one `test result:` line) and one doc test (its example, on the doc-test line). The first build of the slice
/// measured 789 over 81 on the RTX 5090 with twelve GPU tests (the Radeon 890M half is owed); the thirteenth was added
/// in the fix round and counted, not measured, and the merge re-sums and measures it. [`GPU_ROUTE_PIN`] moved 789 over
/// 81 to 803 over 82 in the same change.
///
/// Merge of m14.indenc onto main (2026-12-04): 788 over 82 became 802 over 83, main's measured count plus the
/// slice's fourteen (thirteen `tests/indirect_encoder.rs` tests and one doc test) and its one result line.
/// [`GPU_ROUTE_PIN`] moved 801 over 83 to 815 over 84 by the same fourteen and one. The merge gate's Gpu suite and a
/// `GpuRoute` run on the RTX 5090 check both.
///
/// Slice m14.assertbatch (2026-12-05): 788 over 82 became 789 over 82. The slice adds one test to an existing file,
/// `tests/encode_batch.rs` (a batch with no `GUST_DEBUG=1` kernel makes one submission and leases no pooled buffer),
/// and no test file, so no `test result:` line. Its other tests are in `tests/debug_assert.rs`, which is `test = false`
/// and counts in no plain run (ten tests now, seven before; the debug step names them in `DEBUG_GPU_TESTS`).
/// Measured: the Gpu suite on the RTX 5090 printed 789 passed. The Radeon 890M half is owed.
///
/// Main merged into m14.assertbatch (2026-12-05): main's 802 over 83 (m14.indenc merged) plus the slice's one
/// `tests/encode_batch.rs` test is 803 over 83; [`GPU_ROUTE_PIN`] 815 over 84 plus one is 816 over 84. Counted
/// here; the merge gate's Gpu suite and a `GpuRoute` run on the RTX 5090 measure both.
///
/// Fix round of m14.assertbatch (2026-12-05): 803 over 83 became 804 over 83, one plain test added to the existing
/// `tests/gpu_vec.rs` (a job and an encoded job are `Send` and `Sync` on native), no new result line.
/// `tests/debug_assert.rs` has 13 tests now (counted in no plain run; `DEBUG_GPU_TESTS` names them). Measured: the Gpu
/// suite on the RTX 5090 printed 804 passed over 83 result lines. The Radeon 890M half is owed.
///
/// Slice m14.devlost (2026-12-05): 804 over 83 became 815 over 84, counted: the new test file `tests/device_lost.rs`
/// (six GPU tests, one `test result:` line), three unit tests of the library's `headless::lost` module (on the
/// library's line) and two `no_run` doc tests (the examples of `HeadlessDevice::note_device_lost` and of
/// `HeadlessDevice::adopt`, on the doc-test line). The merge gate's Gpu suite on the RTX 5090 measures it; the Radeon
/// 890M half is owed.
///
/// Fix round of m14.devlost (2026-12-05): two more GPU tests in `tests/device_lost.rs` (a readback and a timed upload
/// right after `destroy`), so 815 over 84 became 817 over 84. Counted, not measured.
///
/// Slice m14.drain (2026-12-05): the pins stay 817 over 84. The slice adds two tests to `tests/debug_assert.rs` (a batch
/// of eight debug dispatches reports only the failing ones, in order, with one submission; a zero-extent debug dispatch
/// reports clean through both paths), which is `test = false` and counts in no plain run: the file has 15 tests now and
/// `DEBUG_GPU_TESTS` names all of them.
///
/// Slice m14.prepdbg (2026-12-05): the pins stay 817 over 84. The slice adds seven tests to `tests/debug_assert.rs`
/// (prepared batches with debug kernels: a batch of eight over three frames, a frame loop, overlapping frames, the pool's
/// view of the batch and its frames, a paired batch, a zero-extent dispatch, a lost device) and removes none; the file is
/// `test = false` and counts in no plain run, it has 22 tests now and `DEBUG_GPU_TESTS` names all of them. Counted, not
/// measured.
///
/// Slice m14.g1inc, step 2a (2026-12-05): 817 over 84 became 821 over 85, counted: the new test file `tests/share.rs`
/// (four GPU tests, one `test result:` line: the two importers' dispatches against a host reference, and the line
/// table and the Slang-error annotation of a shared module). [`GPU_ROUTE_PIN`] moved 830 over 85 to 834 over 86 by the
/// same four and one. The Gpu suite on the RTX 5090 measures both.
///
/// Slice m14.g1inc, fix round 2 of step 2a (2026-12-05): 821 over 85 became 824 over 85, counted: three more tests in
/// `tests/share.rs` (a `lib` and its importer in one file: the line table and a dispatch; and one test that runs a
/// scatter store, a barrier kernel and a `gpu_assert!` kernel of an importer through the typed host call). The file
/// is the same one result line. [`GPU_ROUTE_PIN`] moved 834 over 86 to 837 over 86 by the same three. The Gpu suite on
/// the RTX 5090 measures the first.
///
/// Slice m14.g3fault (2026-12-05): the pins stay 824 over 85 (it merged after step 2a of m14.g1inc). The slice adds
/// eleven tests to `tests/debug_assert.rs`
/// (index and divisor faults, a compound division, a float divisor, an assert beside an index fault, the record
/// capacity, `debug = "off"`, a mixed batch, a workgroup barrier kernel with checks and guarded accesses that report
/// nothing) and removes none; the file is `test = false` and counts in no plain run, it has 33 tests now and
/// `DEBUG_GPU_TESTS` names all of them. Its unit test in `gust` and its tests in `gust-compute-macros` are in no
/// pinned call. Counted, not measured.
///
/// Slice m14.g1inc, step 2b (2026-12-05): 824 over 85 became 825 over 85, measured by the Gpu suite on the RTX 5090: the
/// one new test of `tests/share.rs` (a `Uniform<T>` of a shared `#[pad]` struct read by an importer's kernel), in the
/// same result line. [`GPU_ROUTE_PIN`] moved 837 over 86 to 838 over 86 by the same one.
///
/// Fix round of step 2b (2026-12-05): 825 over 85 became 826 over 85, measured by the Gpu suite on the RTX 5090: the
/// one new test of `tests/share.rs` (a `#[pad]` struct nested in a `#[pad]` struct of a lib, read field by field by an
/// importer's kernel), in the same result line. [`GPU_ROUTE_PIN`] moved 838 over 86 to 839 over 86 by the same one.
///
/// Step 2c of m14.g1inc (2026-12-05): the pins stay 826 over 85. The step adds one test to `tests/debug_assert.rs` (an
/// importer kernel of a shared module under `GUST_DEBUG=1` reports its own failing assert) and removes none; the file is
/// `test = false` and counts in no plain run, it has 34 tests now and `DEBUG_GPU_TESTS` names all of them.
///
/// Step 1a of m15.dbgfin: the pins stay 826 over 85. The step adds eight tests in a new file, `tests/debug_generated.rs`
/// (`par_for!` and `#[gpu_fn]` kernels under `GUST_DEBUG=1`); it is `test = false` like `debug_assert`, counts in no plain
/// run, and `DEBUG_GPU_TESTS` names its eight (after step 2a's 52: 60 names in all).
///
/// Step 1b of m15.dbgfin: the pins stay 826 over 85. The step adds four tests to `tests/debug_generated.rs` (a `gpu_task!`
/// `dispatch` and `submit` that report a planted fault, the `debug = "off";` clause, and a task on the default device);
/// the file is `test = false`, so they count in no plain run, and `DEBUG_GPU_TESTS` names them (64 names in all).
///
/// Slice m15.capdbg (2026-12-07): 826 over 85 became 827 over 85, measured by the Gpu suite of merge gate t168 on the
/// RTX 5090. The slice adds one unit test of `gust-compute-wgpu`'s library (the hidden debug parameter's name in
/// `check/validation/tests.rs`); its eleven GPU tests are in a new file, `tests/debug_capture.rs` (`test = false`),
/// counted in no plain run (75 `DEBUG_GPU_TESTS` names in all after the merge).
///
/// Step 2c of m15.dbgfin (slice m15.dbg2c, 2026-12-07): the pins stay 827 over 85, measured by the slice's Gpu suite
/// on the RTX 5090. The step adds a new file, `tests/debug_graph.rs` (`test = false`), counted in no plain
/// run, with five tests; it also replaces one test of `tests/debug_assert.rs` with two (the file is `test = false`
/// too). `DEBUG_GPU_TESTS` names them all (81 names in all).
///
/// Step 2b of m15.dbgfin (slice m15.dbg2b, 2026-12-07): 827 over 85 becomes 831 over 85, counted: the four unit
/// tests of the library's `debug::tests` module (the shared read of a frame's debug reports, no device), on the
/// library's line (the lane measured 826 to 830 on its own base). The step also adds eleven tests to
/// `tests/debug_assert.rs` (debug kernels in the frame stages of a batch), which is `test = false` and counts in no
/// plain run; `DEBUG_GPU_TESTS` names them (92 names in all after the merge).
///
/// Slice m15.tex0 (2026-12-08): 831 over 85 becomes 843 over 86, counted from the new test file
/// `tests/textures_frame.rs` (twelve GPU tests, one `test result:` line); no doc test is added. The lane's own run of
/// that file on the RTX 5090 printed twelve passed; the Gpu suite measures the sum.
/// Stage 3 Land of m15.t1 (2026-12-08): the slice moves no pin. Its own Gpu suite, on a base without m15.tex0,
/// measured 85 test result lines and 831 passed on the RTX 5090; merged after m15.tex0 the pins stay 843 over 86. The slice adds nine tests in a new file,
/// `tests/debug_trace.rs` (`test = false`, counted in no plain run), and `DEBUG_GPU_TESTS` names them (101 names in
/// all); the unit tests of the new `gust::trace` module sit in the `gust` library, which this suite does not count.
/// Step 1c of m15.dbgfin (slice m15.dbg1c, 2026-12-08): the slice moves no pin. Its own Gpu suite, on a base without
/// m15.tex0, measured `85 test result lines (pinned 85), 831 passed (pinned 831)` on the RTX 5090; merged after
/// m15.tex0 and m15.t1 the pins stay 843 over 86. The step adds five tests to
/// `tests/debug_generated.rs` (`test = false`, in no plain run) and one test file to `gust-algo`
/// (`tests/debug_frame.rs`), which runs in the call of `gust-algo` (no pin) and, with the switch on, in the same call
/// as `DEBUG_GPU_TESTS` (107 names in all with m15.t1's nine, `DEBUG_GPU_ARGS` names `-p gust-algo --test debug_frame` too).
/// Step 1d of m15.dbgfin (slice m15.dbg1d, 2026-12-08): the slice moves no pin. It adds tests to `tests/debug_generated.rs`
/// (`test = false`, in no plain run), which `DEBUG_GPU_TESTS` names (the `par_for!` half: five with the twin test, 112
/// names in all).
/// Step 1d, stage half (slice m15.dbg1s): the slice adds three tests to `tests/debug_generated.rs` (`test = false`, in
/// no plain run), so `DEBUG_GPU_TESTS` names 115 and the Gpu pins stay as measured at the base.
///
/// Slice m15.texpool (2026-12-08): 843 over 86 becomes 864 over 87 (fix round 1 added two tests to the first count of
/// 862): the fifteen GPU tests and the one `test result:`
/// line of the new `tests/texture_pool.rs` (a plain Gpu-suite file, no `test = false`), one library unit test
/// (`pool/texture.rs`, the key's mip levels and layers) and five doc tests (`TexturePoolStats`, `TexturePool`,
/// `OwnedTexture2d`, `TextureOptions`, the guide's pool section). Measured by the Gpu suite on the RTX 5090 (see the
/// slice's hand-back for the printed pin line).
///
/// Slice m15.fmt16b (2026-12-08): 864 over 87 becomes 874 over 88, from the new test file `tests/textures_16b.rs` (ten
/// GPU tests, one `test result:` line); no unit test or doc test of `gust-compute-wgpu` is added (the `gust` library's
/// are not in this suite). The sum was counted on main's pin (m15.texpool's 864 over 87); the Gpu suite then
/// measured 874 over 88 on the merged tree, on the RTX 5090 (the Radeon 890M half is owed). [`GPU_ROUTE_PIN`] below
/// was counted, not measured.
///
/// Slice m15.texshare (2026-12-08): 864 over 87 becomes 875 over 88, measured by the Gpu suite on the RTX 5090: the eight
/// GPU tests and the one `test result:` line of the new `tests/texture_adopt.rs` (a plain Gpu-suite file), one library
/// unit test (`texture/adopt.rs`) and two doc tests (`adopt_texture_2d` and the guide's adoption section, both
/// `no_run`).
///
/// Merged (2026-12-08): m15.fmt16b then m15.texshare on main give 885 over 89 (874 over 88 plus the
/// eleven tests and one result line of m15.texshare), counted; the merge gate's Gpu suite measures it.
///
/// Slice m15.texsub (2026-12-08): +16 tests and +1 result line on the base it was built on (864 over 87 became 880 over 88
/// there, measured), the same on top of main: 885 over 89 becomes 901 over 90. The sixteen are the fourteen GPU tests of
/// the new `tests/texture_sub.rs`, the lib unit test `raw_tells_the_levels_and_layers_of_one_texture_apart`, and two
/// `no_run` doc tests (of `GpuSubTexture2d` and of the guide's levels-and-layers section), less the `TextureOptions` doc
/// test that moved to `gust` with the type (14 + 1 + 2 - 1 = 16); the result line is the one of `tests/texture_sub.rs`.
/// The Gpu suite on the merged tree on the RTX 5090 is what sets the number (see the slice's hand-back for the printed
/// pin line).
///
/// Slice m15.texcap (2026-12-08, merged with main 2026-12-09): on top of main's 901 over 90 (m15.texsub), counted from
/// the new test file `tests/capture_textures.rs` (21 GPU tests, one `test result:` line); no unit test or doc test of
/// `gust-compute-wgpu` is added (the `gust` library's are not in this suite), and `tests/debug_capture_textures.rs` is
/// `test = false` and counts in no plain run (`DEBUG_GPU_TESTS` names its eight, 120 names in all). 901 + 21 is 922
/// over 91, counted; the Gpu suite on the merged tree measured 922 over 91 (the pin matched).
///
/// Slice m15.cntlimit (2026-12-09): on the base it was built on, 885 over 89 became 894 over 90 (measured on the RTX
/// 5090): the eight GPU tests and the one `test result:` line of the new `tests/counted_limit.rs`, and one library unit
/// test (`batch/counted.rs`, the limit rule). On top of main's 922 over 91 (m15.texcap) that is 931 over 92, counted;
/// the merge gate's Gpu suite measures it.
///
/// Slice m15.texpaths (slice T5a): 901 over 90 becomes 908 over 91, the seven GPU tests and the one `test result:` line of
/// the new `tests/texture_indirect.rs` (a plain Gpu-suite file; the seventh, the sampler `BindingCount` case, came in
/// fix round 1); no library unit test or doc test is added, and the indirect part of the one `tests/texture_sub.rs`
/// test changed without a count change. The Gpu suite on the RTX 5090 is what sets the number (see the slice's
/// hand-back for the printed pin line). On top of main's 931 over 92 (m15.cntlimit; m15.dbg1s adds no plain test) that
/// is 938 over 93, counted; the merge gate's Gpu suite measured 938 over 93 (the pin matched).
///
/// Slice m15.texcap2 (2026-12-09): one more GPU test in `tests/capture_textures.rs` (a direct `capture_texture` of a
/// whole chain or array is refused), no new result line; on its base 922 + 1 is 923 over 91, and the Gpu suite on
/// the RTX 5090 measured 923 over 91 (the pin matched). On top of main's 938 over 93 that is 939 over 93, counted;
/// the merge gate's Gpu suite measures it.
///
/// Slice m15.indcheck (2026-12-09): on top of main's 939 over 93 (m15.texcap2) it is 940 over 93, counted: the one library
/// unit test of `debug.rs` (the check shader holds the layout numbers of the report buffer). On its own base the lane's
/// Gpu suite measured 939 over 93 (938 plus this test). The twelve GPU tests of the new
/// `tests/debug_indirect.rs` are in no plain run (`test = false`; `DEBUG_GPU_TESTS` names them, 135 names in all), and
/// its four unit tests are in `gust`'s own suite, which this pin does not count. The Gpu suite on the RTX 5090 is what
/// sets the number (see the slice's hand-back for the printed pin line).
///
/// Slice m15.tracefield (2026-12-10): no pin moves. The one new GPU test, in `tests/debug_trace.rs` (`test = false`,
/// counted in no plain run), is named by `DEBUG_GPU_TESTS`, which is 136 names in all after it.
///
/// Slice m15.traceuntil (2026-12-10): no pin moves. The one new GPU test, in `tests/debug_trace.rs` (`test = false`,
/// counted in no plain run), is named by `DEBUG_GPU_TESTS`, which is 149 names in all after it.
///
/// Slice m15.gentrace (2026-12-10): no pin moves. The three new GPU tests, in `tests/debug_trace.rs` (`test = false`,
/// counted in no plain run), are named by `DEBUG_GPU_TESTS`, which is 153 names in all after them (three new ones). The macro tests are
/// unit tests of `gust-compute-macros`, which the Gpu pins do not count.
///
/// Slice m15.texio (slice T3, 2026-12-09; fix round 1): the thirteen GPU tests and the one `test result:` line of
/// the new `tests/texture_io.rs`, and one doc test (the guide's region and in-frame read example). On its own base
/// the lane's Gpu suite measured 953 over 94 (939 over 93 plus these); on top of main's 940 over 93 (m15.indcheck) it
/// is 954 over 94, counted; the merge gate's Gpu suite measures it.
/// Slice m15.texfilter (slice S6, 2026-12-09; fix round 1): the ten GPU tests and the one `test result:` line of
/// the new `tests/texture_filter.rs` (seven, then three in fix round 1: the prepared and the indirect launch of a
/// linear 16-bit sample, and the `precompile` and nearest-launch cache test), and one GPU test added to
/// `tests/capture_textures.rs` (a linear 16-bit sample is captured on a plain device), no new result line there; the
/// one changed test of `tests/texture_sub.rs` keeps its count. On its own base the lane's Gpu suite measured 949 over
/// 94 before the indirect test went back in (939 over 93 plus ten); on top of main's 954 over 94 (m15.texio) it is
/// 965 over 95, counted; the merge gate's Gpu suite measures it. The twin test added to the `gust` crate's
/// `tests/textures_twin.rs` is not in this suite.
///
/// Slice m15.devlost (2026-12-10): the four GPU tests and the one `test result:` line of the new
/// `tests/device_lost_textures.rs` (a recorded loss refused by the texture calls, a pending texture read on a destroyed
/// device, a frame's `finished` on a destroyed device, a direct `capture_texture` of a buffer binding). On top of main's
/// 965 over 95 (m15.texfilter) it is 969 over 96, counted; the `dl3_gpu` run on the RTX 5090 passed the four tests.
///
/// Slice m15.pooledlost (2026-12-10): the four GPU tests and the one `test result:` line of the new
/// `tests/device_lost_buffers.rs` (a recorded loss refused by a frame ticket and the pooled reads,
/// a frame ticket read of an encoded frame and a pending batch read on a destroyed device). On top of main's 969 over
/// 96 (m15.devlost) it is 973 over 97, counted; the listing step measured it.
///
/// Slice m15.dbgnames (2026-12-10): on top of main's 973 over 97 (m15.pooledlost) it is 975 over 97, counted: the two
/// library unit tests of `debug.rs` (a launch names its frame only when it has one; a labelled set keeps its first
/// label), no new result line. The two GPU tests of `tests/debug_generated.rs` (`test = false`, in no plain run) are
/// named by `DEBUG_GPU_TESTS`, which is 138 names in all after them. Counted from the listing of the library tests
/// (`cargo test -p gust-compute-wgpu --lib -- --list`), which names both new tests.
///
/// Slice m15.indlen (2026-12-10): on top of main's 975 over 97 (m15.dbgnames) it is 976 over 97, counted: the one GPU
/// test `a_one_word_control_buffer_is_independent_and_captured_whole` added to the existing `tests/capture.rs` (a plain
/// Gpu-suite file: no `test = false`, no feature gate), no new result line. Counted by the listing step
/// (`cargo test -p gust-compute-wgpu --test capture -- --list`: ten tests before, eleven after).
///
/// Slice m15.typedenc (2026-12-10): on top of main's 976 over 97 (m15.indlen) it is 978 over 97, counted: the one GPU
/// test `typed_calls_into_the_callers_encoder_share_one_texture_in_recording_order` added to the existing
/// `tests/texture_pool.rs` (a plain Gpu-suite file: no `test = false`, no feature gate) and the one `no_run` doctest
/// of `HeadlessDevice::encode_batch` ("Typed calls in your own encoder", compiled, never run), no new result line.
/// Counted by the listing step (`cargo test -p gust-compute-wgpu --test texture_pool -- --list` and
/// `--doc -- --list`).
///
/// Slice m15.texstore (2026-12-10): no pin moves. The one new GPU test, in `tests/debug_capture_textures.rs`
/// (`test = false`, counted in no plain run), is named by `DEBUG_GPU_TESTS`, which is 139 names in all after it.
///
/// Slice m15.dbgbind (2026-12-10): on top of main's 978 over 97 (m15.typedenc) it is 979 over 97, measured by the
/// t203 pin pre-check: the one library unit test `a_launch_that_never_binds_the_hidden_buffer_is_a_debug_path_error`
/// in `src/check/validation/tests.rs` (not feature-gated, so this call runs it), no new result line. The slice first
/// said no pin moves; the merge gate's listing caught it. The two new GPU tests,
/// `an_earlier_dispatchs_error_comes_before_a_later_debug_dispatch_one_binding_short` in `tests/debug_capture.rs` and
/// `a_debug_graph_node_one_binding_short_is_a_binding_count_error` in `tests/debug_graph.rs` (both `test = false`,
/// counted in no plain run), are named by `DEBUG_GPU_TESTS`, which is 141 names in all after them.
///
/// Slice m15.indorder (2026-12-10): on top of main's 979 over 97 (m15.dbgbind) it is 980 over 97, counted: the one
/// GPU test `the_order_contract_holds_through_encode_dispatch_indirect` added to the existing
/// `tests/textures_frame.rs` (a plain Gpu-suite file: no `test = false`, no feature gate), no new result line.
/// Counted by the listing step (`cargo test -p gust-compute-wgpu --test textures_frame -- --list`: twelve tests
/// before, thirteen after).
///
/// Slice m15.waitscope (2026-12-10): on top of main's 980 over 97 (m15.indorder) it is 981 over 97, counted: the one
/// library unit test `a_recorded_frames_blocking_read_makes_no_device_wide_wait` in `debug.rs` (test-only counter of
/// device-wide read-back waits, `readback/mapping.rs`), no new result line. Counted by the listing step
/// (`cargo test -p gust-compute-wgpu --lib -- --list`: 157 tests after, 156 without the new one).
///
/// Slice m15.dbgforms (2026-12-10): no pin moves; [`GPU_SUITE_PIN`] stays 981 over 97 and [`GPU_ROUTE_PIN`] 994 over 98 (as m15.waitscope set them). The
/// seven new tests (D403) are in `tests/debug_generated.rs` (two), `tests/debug_graph.rs` (two),
/// `tests/debug_indirect.rs`, `tests/debug_capture_textures.rs` and `tests/debug_assert.rs`, all `test = false` files that
/// count in no plain run; `DEBUG_GPU_TESTS` names them, 148 names in all.
///
/// Slice m15.dbgbig (2026-12-10): on top of m15.dbgforms' 981 over 97 it is 982 over 97, counted: the one library unit
/// test `a_read_back_above_the_buffer_limit_is_a_named_device_limit_error` in `debug.rs` (a fake limit, no device), no new
/// result line. Counted by the listing step (`cargo test -p gust-compute-wgpu --lib -- --list`: 158 tests after, 157
/// without the new one). The GPU test of the slice, `a_debug_batch_over_the_read_back_limit_is_refused_with_a_named_error`,
/// and the frame test `the_frames_of_a_gpu_batch_whose_debug_stages_fit_alone_but_not_together_are_refused` are in
/// `tests/debug_log.rs` (`test = false`, counted in no plain run); `DEBUG_LOG_TESTS` names them, 16 names in all
/// (`DEBUG_GPU_TESTS` stays at 148).
///
/// Slice m15.graphpos (2026-12-10): no pin moves; [`GPU_SUITE_PIN`] stays 982 over 97 and [`GPU_ROUTE_PIN`] 995 over 98. The lib
/// unit test `a_launch_names_its_frame_only_when_it_has_one` in `debug.rs` was renamed and extended, not added (the
/// listing step still counts 158). The new GPU test `a_graph_report_names_its_node_as_well_as_its_dispatch_position` is in
/// `tests/debug_graph.rs` (`test = false`, counted in no plain run); `DEBUG_GPU_TESTS` names it, 150 names in all.
/// Slice m15.records (2026-12-10): the four library unit tests of `check/validation/tests.rs` for the binding-count
/// rules with a hidden debug binding (`binding_count_error`, no device) take it from 982 over 97 to 986 over 97, counted
/// by the listing step (`cargo test -p gust-compute-wgpu --lib -- --list`: 162 tests after, 158 without them), no new
/// result line.
/// Slice m15.collectwait (2026-12-10): the library unit test of `debug.rs`
/// `collect_blocking_waits_for_its_own_copy_and_makes_no_device_wide_wait` (D412) takes it from 986 over 97 to 987
/// over 97, counted by the listing step of light gate t220, no new result line.
/// Slice m15.pcache (2026-12-10, D414): the one library unit test of `disk_cache.rs` and the seven tests of the new
/// `tests/pipeline_disk_cache.rs` (no ignored test: the timing is the example `pipeline_cache_timing`, which no suite
/// runs) take it from 987 over 97 to 995 over 98, counted by the listing steps (`--lib -- --list`: 163 tests before,
/// 164 after; the new binary lists 7); the binary adds one result line, and its fresh-process child prints its own
/// result line into a captured pipe, not into the run.
/// Slice m15.pcadopt (2026-12-11, D415): the one library unit test of `disk_cache.rs` (a save under a file) and the three
/// new tests of `tests/pipeline_disk_cache.rs` take it from 995 over 98 to 999 over 98, counted by the listing steps
/// (`--lib -- --list`: 164 tests before, 165 after; the binary lists 7 before, 10 after), no new result line.
/// Slice m15.pctmp (2026-12-11, D416): the one library unit test of `disk_cache.rs` (stale temp cleanup) and the one new
/// test of `tests/pipeline_disk_cache.rs` take it from 999 over 98 to 1001 over 98, counted by the listing steps
/// (`--lib -- --list`: 165 tests before, 166 after; the binary lists 10 before, 11 after), no new result line.
/// Slice m15.cachesave (2026-12-19): the two library unit tests of `disk_cache.rs` (the skip decision and overlapping
/// saves) and the two new tests of `tests/pipeline_disk_cache.rs` take it from 1001 over 98 to 1005 over 98, measured by
/// `--suite Gpu` on the RTX 5090 and counted by the listing steps (`--lib -- --list`: 166 tests before, 168 after; the
/// binary lists 11 before, 13 after); no new result line.
///
/// A test of `gust-compute-wgpu` added or removed also changes [`GPU_ROUTE_PIN`] (the same call with the `spirv-route`
/// feature on, run by `cargo xtask test --suite GpuRoute`); bump both in the same commit, a test behind the feature
/// only the route pin.
pub(crate) const GPU_SUITE_PIN: GpuSuitePin = GpuSuitePin {
    passed: 1005,
    result_lines: 98,
};

/// The cargo call of the `GpuRoute` suite (m14.rsuite): [`GPU_SUITE_CALL`] with the `spirv-route` feature on, so that the
/// feature-only test files, the unit tests of the route's SPIR-V scan and the route assertions that are no-ops without the
/// feature all run. `--no-fail-fast` as the CI job `spirv-route` has it. No Gpu mode or Gpu suite step makes this call.
pub(crate) const GPU_ROUTE_CALL: [&str; 7] = [
    "test",
    "--locked",
    "--no-fail-fast",
    "-p",
    "gust-compute-wgpu",
    "--features",
    "spirv-route",
];

/// The target selectors of the `GpuRoute` suite's `--no-run` listing (m14.rsuite2): the library and the test targets, so
/// that the two example executables (whose file names carry no hash on windows-msvc, so that the feature-on and
/// feature-off builds overwrite each other) are never rebuilt by the route's feature. The test executables the call runs
/// are the same 78 with or without them; the doc-test call stays [`GPU_ROUTE_CALL`] plus `--doc`, because cargo refuses
/// `--doc` mixed with target selectors. A gate's prebuild is `cargo` + [`GPU_ROUTE_CALL`] + these + `--no-run`
/// ([`crate::gpu_jobs::listing_call`] without `--message-format=json`).
pub(crate) const GPU_ROUTE_LISTING_TARGETS: [&str; 2] = ["--lib", "--tests"];

/// The variables the `GpuRoute` suite sets on its call and on every part of it, as the CI job `spirv-route` does:
/// a software adapter may no longer fall back to WGSL where a test needs the route.
pub(crate) const GPU_ROUTE_ENV: [(&str, &str); 1] = [("GUST_REQUIRE_SPIRV_ROUTE", "1")];

/// [`GPU_ROUTE_ENV`] as it is written before a command in a label: `NAME=value ` for each variable.
pub(crate) fn gpu_route_env_prefix() -> String {
    GPU_ROUTE_ENV
        .iter()
        .map(|(name, value)| format!("{name}={value} "))
        .collect()
}

/// The pinned shape of [`GPU_ROUTE_CALL`]'s output, checked by the `GpuRoute` suite ([`check_gpu_route_counts`]): the
/// `passed` sum and the number of `test result:` lines, as [`GPU_SUITE_PIN`] has them for the call without the feature.
/// Against the Gpu suite it adds the target `spirv_route` (one line), the unit tests of the route's SPIR-V scan (inside
/// the library's line), and `precompiled`'s route test, and loses the test that only exists without the feature
/// (`unchecked_kernels`). Every slice that adds or removes a test or test file of `gust-compute-wgpu` bumps this pin and
/// [`GPU_SUITE_PIN`] in the same commit, a test behind the feature only this one.
///
/// Slices m14.dbuf and m14.renderuse (2026-12-04): 774 over 79 became 789 over 81. The double-buffer slice's 779 over
/// 80 was measured on the RTX 5090; the render-use slice adds the ten tests the Gpu pin gained (two unit tests, one doc
/// test, seven GPU tests) and its test file's `test result:` line. The `GpuRoute` suite run on the merge measures it.
///
/// Slice m14.indenc (2026-12-04): 789 over 81 became 803 over 82, the slice's delta over b9f0f3de: the fourteen tests and
/// the one test file the Gpu pin gained (thirteen GPU tests and one doc test). The first build of the slice measured 802
/// over 82 on the RTX 5090 with twelve GPU tests; the thirteenth was added in the fix round and counted, not measured.
/// The merge re-sums and measures it.
///
/// Recompute it on a hardware adapter at the commit to be merged:
///
/// ```text
/// GUST_PROFILE=dev GUST_REQUIRE_SPIRV_ROUTE=1 cargo test --locked --no-fail-fast -p gust-compute-wgpu \
///   --features spirv-route 2>&1 | grep '^test result:' | awk '{ sum += $4; n++ } END { print sum, n }'
/// ```
///
/// Slice m15.adsupport (2026-12-04): the slice's delta over its base (774 over 79) is +3 passed and +1 result line, the
/// three tests and the one result line of `tests/differentiable.rs`, as for [`GPU_SUITE_PIN`]. The 777 over 80 below is
/// what the `GpuRoute` suite printed on the RTX 5090 before the review fixes (they add no test to this crate). Main has
/// moved on since the base, so the merge re-sums and measures the merged numbers. The Radeon 890M half is owed.
///
/// Slice m14.assertbatch (2026-12-05): 801 over 83 became 802 over 83, the one test of `tests/encode_batch.rs` the Gpu
/// pin gained (no new result line). Measured by the `GpuRoute` suite on the RTX 5090; the Radeon 890M half is owed.
///
/// Fix round of m14.assertbatch (2026-12-05): 816 over 84 became 817 over 84, the one `tests/gpu_vec.rs` test the Gpu
/// pin gained. Measured by the `GpuRoute` suite on the RTX 5090; the Radeon 890M half is owed. The merge step in
/// between took this pin from 802 to 816 over 84 (main's 815 plus the slice's one test), see [`GPU_SUITE_PIN`].
///
/// Slice m14.devlost (2026-12-05): 817 over 84 became 828 over 85, the eleven tests and the one result line the Gpu pin
/// gained (six GPU tests and a new test file, three unit tests, two doc tests). Counted; the merge gate's `GpuRoute`
/// run on the RTX 5090 measures it, and the Radeon 890M half is owed. Its fix round added two more tests to
/// `tests/device_lost.rs`, so 828 over 85 became 830 over 85 (counted).
///
/// Slice m14.g1inc, step 2a (2026-12-05): 830 over 85 became 834 over 86, the four tests and the one result line of the
/// new `tests/share.rs` that the Gpu pin gained. Counted; the `GpuRoute` suite on the RTX 5090 measures it.
///
/// The fix round 2 of the same step (2026-12-05) added three tests to `tests/share.rs` (see [`GPU_SUITE_PIN`]): 834 over
/// 86 became 837 over 86, counted.
///
/// Step 2b of the same slice (2026-12-05): the one new `tests/share.rs` test (see [`GPU_SUITE_PIN`]) takes it from 837 to
/// 838 over 86, counted.
///
/// Fix round of step 2b (2026-12-05): the one new `tests/share.rs` test (a nested shared `#[pad]` uniform, see
/// [`GPU_SUITE_PIN`]) takes it from 838 to 839 over 86, counted.
///
/// Slice m15.capdbg (2026-12-07): its one library unit test (see [`GPU_SUITE_PIN`]) takes it from 839 to 840 over 86,
/// counted, not yet run; the next `GpuRoute` run checks it.
///
/// Step 2b of m15.dbgfin (slice m15.dbg2b): the four unit tests of the library's `debug::tests` (see
/// [`GPU_SUITE_PIN`]) take it from 840 to 844 over 86, counted.
///
/// Slice m15.tex0 (2026-12-08): the twelve tests and the one result line of the new `tests/textures_frame.rs` (see
/// [`GPU_SUITE_PIN`]) take it from 844 over 86 to 856 over 87, counted; the next `GpuRoute` run checks it.
///
/// Slice m15.texpool (2026-12-08): the twenty-one tests and the one result line of the slice (see [`GPU_SUITE_PIN`])
/// take it from 856 over 87 to 877 over 88, counted (the Gpu pin's measured change, plus the same two tests of fix
/// round 1); the next `GpuRoute` run checks it.
///
/// Slice m15.fmt16b (2026-12-08): the ten tests and the one result line of the new `tests/textures_16b.rs` (see
/// [`GPU_SUITE_PIN`]) take it from 877 over 88 to 887 over 89, counted, not measured (the Gpu pin's change is the same
/// ten and one); the next `GpuRoute` run checks it.
///
/// Slice m15.texshare (2026-12-08): the eleven tests and the one result line of the slice (see [`GPU_SUITE_PIN`]) take it
/// from 877 over 88 to 888 over 89, counted; the next `GpuRoute` run checks it.
///
/// Merged (2026-12-08): both slices on main give 898 over 90, counted; the next `GpuRoute` run checks it.
///
/// Slice m15.texsub (2026-12-08): the same sixteen tests and the one result line the Gpu pin gained (see
/// [`GPU_SUITE_PIN`] for the decomposition) take it from 898 over 90 to 914 over 91, counted; the next `GpuRoute` run
/// checks it.
///
/// Slice m15.texcap (2026-12-08, merged with main 2026-12-09): the 21 tests and the one result line of the new
/// `tests/capture_textures.rs` (see [`GPU_SUITE_PIN`]) take it from 914 over 91 to 935 over 92, counted; the
/// next `GpuRoute` run checks it.
///
/// Slice m15.cntlimit (2026-12-09): the nine tests and the one result line of the slice (see [`GPU_SUITE_PIN`]) take it
/// from 935 over 92 to 944 over 93, counted; the next `GpuRoute` run checks it.
///
/// Slice m15.texpaths (slice T5a): the same seven tests and the one result line of `tests/texture_indirect.rs` (see
/// [`GPU_SUITE_PIN`]) take it from 944 over 93 to 951 over 94, counted; the next `GpuRoute` run checks it.
///
/// Slice m15.texcap2 (2026-12-09): the one added test of the Gpu pin (see [`GPU_SUITE_PIN`]) takes it from 951 over 94 to
/// 952 over 94, counted; the next `GpuRoute` run checks it.
///
/// Slice m15.indcheck (2026-12-09): the one library unit test of `debug.rs` (see [`GPU_SUITE_PIN`]) takes it, on top of
/// main's 952 over 94 (m15.texcap2), to 953 over 94, counted; the next `GpuRoute` run checks it.
/// Slice m15.texio (slice T3, 2026-12-09; fix round 1): the same thirteen tests, one doc test and one result line
/// of the Gpu pin (see [`GPU_SUITE_PIN`]) take it, on top of main's 953 over 94 (m15.indcheck), to 967 over 95,
/// counted; the next `GpuRoute` run checks it.
/// Slice m15.texfilter (slice S6, 2026-12-09; fix round 1): the same eleven tests and one result line of the Gpu
/// pin (see [`GPU_SUITE_PIN`]) take it, on top of main's 967 over 95 (m15.texio), to 978 over 96, counted; the next
/// `GpuRoute` run checks it.
///
/// Slice m15.devlost (2026-12-10): the four tests and the one result line of the new `tests/device_lost_textures.rs`
/// (see [`GPU_SUITE_PIN`]; the file is not feature-gated and `test = false` is not set, so this call runs it) move it
/// from 978 over 96 to 982 over 97; the `dl3_gpu` run measured the four tests ok on the RTX 5090, and the next
/// `GpuRoute` run checks the pin.
///
/// Slice m15.pooledlost (2026-12-10): the four tests and the one result line of the new
/// `tests/device_lost_buffers.rs` (see [`GPU_SUITE_PIN`]; the file is not feature-gated, so this call runs it) move it
/// from 982 over 97 to 986 over 98, counted; the next `GpuRoute` run checks the pin.
///
/// Slice m15.dbgnames (2026-12-10): the two library unit tests of `debug.rs` (see [`GPU_SUITE_PIN`]) take it from 986
/// over 98 to 988 over 98, counted; the next `GpuRoute` run checks the pin.
///
/// Slice m15.indlen (2026-12-10): the one test added to `tests/capture.rs` (see [`GPU_SUITE_PIN`]) takes it from 988 over
/// 98 to 989 over 98, counted; the next `GpuRoute` run checks the pin.
///
/// Slice m15.typedenc (2026-12-10): the one test added to `tests/texture_pool.rs` and the one `no_run` doctest of
/// `encode_batch` (see [`GPU_SUITE_PIN`]) take it from 989 over 98 to 991 over 98, counted; the next `GpuRoute` run
/// checks the pin.
///
/// Slice m15.dbgbind (2026-12-10): the one library unit test of `check/validation/tests.rs` (see [`GPU_SUITE_PIN`])
/// takes it from 991 over 98 to 992 over 98, counted; the next `GpuRoute` run checks the pin.
///
/// Slice m15.indorder (2026-12-10): the one test added to `tests/textures_frame.rs` (see [`GPU_SUITE_PIN`]) takes it
/// from 992 over 98 to 993 over 98, counted; the next `GpuRoute` run checks the pin.
///
/// Slice m15.waitscope (2026-12-10): the one library unit test of `debug.rs`
/// `a_recorded_frames_blocking_read_makes_no_device_wide_wait` takes it from 993 over 98 to 994 over 98, counted; the
/// next `GpuRoute` run checks the pin.
///
/// Slice m15.dbgbig (2026-12-10): the one library unit test of `debug.rs`
/// `a_read_back_above_the_buffer_limit_is_a_named_device_limit_error` (see [`GPU_SUITE_PIN`]) takes it from 994 over 98 to
/// 995 over 98, counted; the next `GpuRoute` run checks the pin.
///
/// Slice m15.records (2026-12-10): the four library unit tests of `check/validation/tests.rs` (see [`GPU_SUITE_PIN`])
/// take it from 995 over 98 to 999 over 98, counted; the next `GpuRoute` run checks the pin.
///
/// Slice m15.collectwait (2026-12-10): the one library unit test of `debug.rs` (see [`GPU_SUITE_PIN`]) takes it from 999
/// over 98 to 1000 over 98, not counted; the next `GpuRoute` run checks the pin.
///
/// Slice m15.pcache (2026-12-10, D414): the library unit test of `disk_cache.rs` and the seven tests of the new
/// `tests/pipeline_disk_cache.rs` (see [`GPU_SUITE_PIN`]) take it from 1000 over 98 to 1008 over 99, counted; the next
/// `GpuRoute` run checks the pin.
///
/// Slice m15.pcadopt (2026-12-11, D415): the library unit test of `disk_cache.rs` and the three new tests of
/// `tests/pipeline_disk_cache.rs` (see [`GPU_SUITE_PIN`]) take it from 1008 over 99 to 1012 over 99, counted; the next
/// `GpuRoute` run checks the pin.
///
/// Slice m15.pctmp (2026-12-11, D416): the library unit test of `disk_cache.rs` and the one new test of
/// `tests/pipeline_disk_cache.rs` (see [`GPU_SUITE_PIN`]) take it from 1012 over 99 to 1014 over 99, counted; the next
/// `GpuRoute` run checks the pin.
///
/// Slice m15.cachesave (2026-12-19): the two library unit tests of `disk_cache.rs` and the two new tests of
/// `tests/pipeline_disk_cache.rs` (see [`GPU_SUITE_PIN`]) take it from 1014 over 99 to 1018 over 99, counted; the next
/// `GpuRoute` run checks the pin.
pub(crate) const GPU_ROUTE_PIN: GpuSuitePin = GpuSuitePin {
    passed: 1018,
    result_lines: 99,
};

/// How many tests the call of [`GPU_ROUTE_CALL`] reports ignored: the one DX12 test of `tests/spirv_route.rs`, which only
/// makes sense on a DX12 device and never runs here. A second `#[ignore]` (or a dropped one) fails the suite.
pub(crate) const GPU_ROUTE_IGNORED: u64 = 1;

/// Whether a cargo call of a mode is the one whose output [`GPU_SUITE_PIN`] describes: [`GPU_SUITE_CALL`] in the Gpu
/// mode. The Fast mode makes the same call, but it is not the evidence the pin belongs to; the Gpu suite has its
/// own step ([`crate::suite::Step::GpuSuite`]) that applies the same check.
pub(crate) fn pins_gpu_counts(mode: VerifyMode, call: &[String]) -> bool {
    mode == VerifyMode::Gpu && call.iter().map(String::as_str).eq(GPU_SUITE_CALL)
}

/// Whether a cargo call of a mode is [`ALGO_GPU_CALL`] in the Gpu mode, whose output [`check_algo_gpu_counts`] judges.
pub(crate) fn judges_algo_gpu(mode: VerifyMode, call: &[String]) -> bool {
    mode == VerifyMode::Gpu && call.iter().map(String::as_str).eq(ALGO_GPU_CALL)
}

/// The guards on a finished cargo call, in order: the examples and release Slang tests must run tests
/// ([`check_counted_call`]), the Gpu suite must match [`GPU_SUITE_PIN`] ([`check_gpu_suite_counts`]).
fn guard_call(mode: VerifyMode, call: &[String], stdout: &str) -> Result<(), String> {
    if counts_tests(call) {
        check_counted_call(call, stdout)
    } else if pins_gpu_counts(mode, call) {
        check_gpu_suite_counts(call, stdout, GPU_SUITE_PIN)
    } else if judges_algo_gpu(mode, call) {
        check_algo_gpu_counts(call, stdout)
    } else {
        Ok(())
    }
}

/// The guard for the Gpu suite on its captured `stdout`: at least one `test result:` line; every line readable, `ok`,
/// `0 failed; 0 ignored`; the `passed` sum and the number of lines equal to `pin`. All findings are reported
/// together, and a count mismatch names the number found and the number pinned.
pub(crate) fn check_gpu_suite_counts(
    call: &[String],
    stdout: &str,
    pin: GpuSuitePin,
) -> Result<(), String> {
    check_pinned_counts(call, stdout, pin, 0, "GPU_SUITE_PIN")
}

/// [`check_gpu_suite_counts`] for the `GpuRoute` suite: [`GPU_ROUTE_PIN`], and exactly [`GPU_ROUTE_IGNORED`] ignored test.
pub(crate) fn check_gpu_route_counts(call: &[String], stdout: &str) -> Result<(), String> {
    check_pinned_counts(
        call,
        stdout,
        GPU_ROUTE_PIN,
        GPU_ROUTE_IGNORED,
        "GPU_ROUTE_PIN",
    )
}

/// [`check_gpu_suite_counts`] for any pin: `pin_name` is how the messages call the constant that holds `pin`, and
/// `ignored` is the number of ignored tests the output must report (the sum over its lines).
fn check_pinned_counts(
    call: &[String],
    stdout: &str,
    pin: GpuSuitePin,
    ignored: u64,
    pin_name: &str,
) -> Result<(), String> {
    let plain = without_colors(stdout);
    let printed = plain
        .lines()
        .filter(|line| line.trim_start().starts_with("test result:"))
        .count() as u64;
    let totals = sum_test_results(&plain);
    let mut problems = Vec::new();
    if printed == 0 {
        problems.push("no `test result:` line in the output".to_owned());
    }
    if totals.summaries != printed {
        problems.push(format!(
            "{} of {printed} `test result:` line(s) could not be read",
            printed - totals.summaries
        ));
    }
    if totals.failed > 0 || totals.ignored != ignored {
        problems.push(format!(
            "the result lines are not all `ok` with `0 failed; {ignored} ignored` ({} failed, {} ignored)",
            totals.failed, totals.ignored
        ));
    }
    if totals.passed != pin.passed {
        problems.push(format!(
            "{} tests passed, the pinned count is {} ({pin_name}.passed)",
            totals.passed, pin.passed
        ));
    }
    if printed != pin.result_lines {
        problems.push(format!(
            "{printed} test result lines, the pinned number is {} ({pin_name}.result_lines)",
            pin.result_lines
        ));
    }
    if problems.is_empty() {
        println!(
            "{printed} test result lines (pinned {}), {} passed (pinned {})",
            pin.result_lines, totals.passed, pin.passed
        );
        return Ok(());
    }
    Err(format!(
        "cargo {}: {}. If a Gpu test or test file was added or removed on purpose, change {pin_name} in xtask/src/verify.rs in the same commit",
        call.join(" "),
        problems.join("; ")
    ))
}

/// The gust-wgpu test targets that `cargo xtask test --suite Gpu --profile <p> --test <target>` runs, with the number of
/// tests each must pass (m8.w2). The whole suite is pinned by [`GPU_SUITE_PIN`] under `dev` only; a profile run is one
/// target, so its count is pinned here. Adding or removing a test of a listed target changes its entry in the same commit,
/// and a target that is not listed cannot be run under a profile.
pub(crate) const GPU_TARGET_PINS: [(&str, u64); 3] = [
    ("capabilities", 6),
    ("subgroup", 17),
    ("device_share_default", 1),
];

/// The cargo call of one gust-wgpu test target ([`GPU_TARGET_PINS`]). `--show-output` makes the harness print the
/// output of the passing tests too, which is where [`BUILD_CAPABILITIES_TARGET`] reports the capabilities of the build.
pub(crate) fn gpu_target_call(target: &str) -> Vec<String> {
    owned_args(&[
        "test",
        "--locked",
        "-p",
        "gust-compute-wgpu",
        "--test",
        target,
        "--",
        "--show-output",
    ])
}

/// The test target whose `the_builds_capabilities_follow_the_profile_variable` prints `capabilities of this build:
/// <set>` (crates/gust-wgpu/tests/capabilities.rs). Every test of every target passes under any profile, so a pin on
/// the counts cannot tell a build that received `--profile` from one that did not; this line, read from the build's own
/// `gust::capability::enabled()`, can.
pub(crate) const BUILD_CAPABILITIES_TARGET: &str = "capabilities";

/// The line that [`BUILD_CAPABILITIES_TARGET`] must print for `profile` (`Debug` of the slice `enabled()` returns):
/// `capabilities of this build: []` under `dev`, `capabilities of this build: [Subgroups]` under `dev+subgroups`. A
/// capability name is the profile's word with its first letter in upper case.
pub(crate) fn build_capabilities_line(profile: &str) -> String {
    let names: Vec<String> = profile
        .split('+')
        .skip(1)
        .map(|word| {
            let mut chars = word.chars();
            chars
                .next()
                .map(|first| first.to_ascii_uppercase().to_string() + chars.as_str())
                .unwrap_or_default()
        })
        .collect();
    format!("capabilities of this build: [{}]", names.join(", "))
}

/// The pin of `target`, or the error that lists the targets that have one.
pub(crate) fn gpu_target_pin(target: &str) -> Result<GpuSuitePin, String> {
    GPU_TARGET_PINS
        .iter()
        .find(|(name, _)| *name == target)
        .map(|&(_, passed)| GpuSuitePin {
            passed,
            result_lines: 1,
        })
        .ok_or_else(|| {
            let known: Vec<&str> = GPU_TARGET_PINS.iter().map(|(name, _)| *name).collect();
            format!(
                "no pinned count for the gust-wgpu test target `{target}`; the targets with one (GPU_TARGET_PINS in xtask/src/verify.rs) are {}",
                known.join(", ")
            )
        })
}

/// Whether `profile` may be given to `--profile`: `dev`, or `dev+` and capabilities. The gust-wgpu tests compile kernels
/// at run time, which every other target refuses at build time (crates/gust/build.rs). Only the shape is checked here;
/// the grammar and its real errors stay the build script's.
pub(crate) fn check_gpu_target_profile(profile: &str) -> Result<(), String> {
    let shaped = profile
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '_' | '-'));
    let dev = profile == "dev"
        || profile
            .strip_prefix("dev+")
            .is_some_and(|capabilities| !capabilities.is_empty());
    if shaped && dev {
        Ok(())
    } else {
        Err(format!(
            "--profile `{profile}`: the gust-wgpu tests need the run-time compiler, which only the `dev` target allows; give `dev` or `dev+<capability>` (for example `dev+subgroups`)"
        ))
    }
}

/// The runner of [`run_gpu_target`]: a `cargo test` call under a `GUST_PROFILE`, with its totals and captured output
/// ([`crate::process::run_cargo_test_captured_under`]).
pub(crate) type ProfileTestRunner<'a> =
    dyn Fn(&Path, &[String], Option<&str>) -> Result<(TestTotals, String), String> + 'a;

/// One gust-wgpu test target under a `GUST_PROFILE`: `cargo test --locked -p gust-compute-wgpu --test <target>` through
/// `runner`, judged against the target's pin ([`GPU_TARGET_PINS`]): one `test result:` line, `ok`, `0 failed; 0 ignored`,
/// the pinned number passed.
pub(crate) fn run_gpu_target(
    root: &Path,
    profile: &str,
    target: &str,
    runner: &ProfileTestRunner<'_>,
) -> Result<(), String> {
    check_gpu_target_profile(profile)?;
    let pin = gpu_target_pin(target)?;
    let call = gpu_target_call(target);
    let (_, stdout) = runner(root, &call, Some(profile))?;
    check_pinned_counts(&call, &stdout, pin, 0, "GPU_TARGET_PINS")?;
    if target == BUILD_CAPABILITIES_TARGET {
        require_capabilities_line(
            &call,
            &stdout,
            profile,
            "the_builds_capabilities_follow_the_profile_variable in crates/gust-wgpu/tests/capabilities.rs",
        )?;
    }
    Ok(())
}

/// Requires that `stdout` (a `--show-output` run) has the line [`build_capabilities_line`] gives for `profile`: the proof
/// that the profile reached the build of the crate under test. `print_site` names the test whose print is read, for the
/// message when the line is missing.
fn require_capabilities_line(
    call: &[String],
    stdout: &str,
    profile: &str,
    print_site: &str,
) -> Result<(), String> {
    let wanted = build_capabilities_line(profile);
    let plain = without_colors(stdout);
    if plain.lines().any(|line| line.trim().ends_with(&wanted)) {
        return Ok(());
    }
    Err(format!(
        "cargo {}: the output has no line ending `{wanted}`; the build did not receive GUST_PROFILE={profile} (or `--show-output`, or the print of {print_site}, is gone)",
        call.join(" ")
    ))
}

/// The test of `gust-algo` whose print [`require_capabilities_line`] reads in [`run_algo_under_profile`].
const ALGO_CAPABILITIES_PRINT_SITE: &str = "the_evidence_pair_selects_the_body_of_the_profile_and_the_shipped_set_does_not_move in crates/gust-algo/src/tests/variant.rs";

/// The cargo call of `gust-algo` under a profile (m8.x1): [`ALGO_GPU_CALL`] and `--show-output`, so that the output
/// carries the capabilities line of the build.
pub(crate) fn algo_profile_call() -> Vec<String> {
    let mut call = owned_args(&ALGO_GPU_CALL);
    call.extend(owned_args(&["--", "--show-output"]));
    call
}

/// Every test of `gust-algo` under `GUST_PROFILE=<profile>` through `runner`, judged as the plain Gpu suite judges it
/// ([`check_algo_gpu_counts`]: the `gpu::` tests by name) and, besides, by the capabilities line the crate's own build
/// prints, so that a profile that did not reach this crate cannot pass as the profile's run (ruling 2 of m8.x1: the
/// gust-algo evidence pair selects its body by the build's capabilities).
pub(crate) fn run_algo_under_profile(
    root: &Path,
    profile: &str,
    runner: &ProfileTestRunner<'_>,
) -> Result<(), String> {
    check_gpu_target_profile(profile)?;
    let call = algo_profile_call();
    let (_, stdout) = runner(root, &call, Some(profile))?;
    check_algo_gpu_counts(&call, &stdout)?;
    require_capabilities_line(&call, &stdout, profile, ALGO_CAPABILITIES_PRINT_SITE)
}

/// The gust-wgpu targets of [`GPU_TARGET_PINS`], then `gust-algo` ([`run_algo_under_profile`]), all under `profile`:
/// `cargo xtask test --suite Gpu --profile <profile>` without `--test`. `announce` is told each call before it runs.
pub(crate) fn run_gpu_profile_suite(
    root: &Path,
    profile: &str,
    runner: &ProfileTestRunner<'_>,
    announce: &mut dyn FnMut(&str),
) -> Result<(), String> {
    check_gpu_target_profile(profile)?;
    for (target, _) in GPU_TARGET_PINS {
        announce(&format!(
            "cargo {} (GUST_PROFILE={profile})",
            gpu_target_call(target).join(" ")
        ));
        run_gpu_target(root, profile, target, runner)?;
    }
    announce(&format!(
        "cargo {} (GUST_PROFILE={profile})",
        algo_profile_call().join(" ")
    ));
    run_algo_under_profile(root, profile, runner)
}

/// The adapter line the Gpu suite prints (m8.x1: a log names the device it ran on): name, type, backend and driver.
pub(crate) fn adapter_line(adapter: &AdapterRecord) -> String {
    let driver = [adapter.driver.as_str(), adapter.driver_info.as_str()]
        .into_iter()
        .filter(|part| !part.trim().is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    format!(
        "adapter: {} ({}, {}, driver {})",
        adapter.name,
        adapter.device_type,
        adapter.backend,
        if driver.is_empty() {
            "unnamed"
        } else {
            &driver
        }
    )
}

/// Runs [`ADAPTER_INFO_ARGS`] and returns [`adapter_line`] of the adapter it names (`HeadlessDevice` picks the first
/// Vulkan adapter, the one the Gpu suite's tests open). A run that fails or names no adapter is an error.
///
/// The `GpuRoute` suite names the adapter this way too, feature off: its listing builds `--lib --tests` only
/// ([`GPU_ROUTE_LISTING_TARGETS`]), so the example executables (one file each, no hash, so a feature switch rebuilds
/// them) keep the feature-off state the Gpu suite's build left, and no step of either suite rebuilds them.
pub(crate) fn name_adapter(root: &Path) -> Result<String, String> {
    let output = run_capture(
        workspace_command("cargo")
            .args(ADAPTER_INFO_ARGS)
            .current_dir(root)
            .stdin(std::process::Stdio::null())
            .stderr(std::process::Stdio::inherit()),
        "cargo",
    )?;
    if !output.status.success() {
        return Err(format!(
            "cargo {} failed (exit {})",
            ADAPTER_INFO_ARGS.join(" "),
            output.status.code().unwrap_or(-1)
        ));
    }
    let record = AdapterRecord::parse(&String::from_utf8_lossy(&output.stdout))?;
    Ok(adapter_line(&record))
}

/// The guard for [`ALGO_GPU_CALL`] on its captured `stdout`: tests ran and none failed or was ignored, every test of
/// [`ALGO_GPU_TESTS`] is reported `ok`, and no `tests::gpu::`, `tests::record::gpu_`, `tests::batch::gpu_` or integration
/// `gpu_` (a `crates/gust-algo/tests/` file) test
/// outside the list ran.
pub(crate) fn check_algo_gpu_counts(call: &[String], stdout: &str) -> Result<(), String> {
    let plain = without_colors(stdout);
    let totals = sum_test_results(&plain);
    require_tests_ran(call, &totals)?;
    let mut problems = Vec::new();
    if totals.ignored > 0 {
        problems.push(format!("{} test(s) reported ignored", totals.ignored));
    }
    let missing = tests_not_ok(&plain, &ALGO_GPU_TESTS);
    if !missing.is_empty() {
        problems.push(format!(
            "the adapter test(s) `{}` did not run and pass (renamed, deleted, ignored or failed?)",
            missing.join("`, `")
        ));
    }
    let ran = plain
        .lines()
        .filter(|line| {
            let line = line.trim();
            (line.starts_with("test tests::gpu::")
                || line.starts_with("test tests::record::gpu_")
                || line.starts_with("test tests::batch::gpu_")
                || line.starts_with("test gpu_"))
                && line.ends_with("... ok")
        })
        .count();
    if ran != ALGO_GPU_TESTS.len() {
        problems.push(format!(
            "{ran} adapter test(s) passed, the pinned number is {} (ALGO_GPU_TESTS)",
            ALGO_GPU_TESTS.len()
        ));
    }
    if problems.is_empty() {
        println!(
            "{ran} gust-algo adapter tests passed (pinned {})",
            ALGO_GPU_TESTS.len()
        );
        return Ok(());
    }
    Err(format!(
        "cargo {}: {}. If an adapter test was added or removed on purpose, change ALGO_GPU_TESTS in xtask/src/verify.rs in the same commit",
        call.join(" "),
        problems.join("; ")
    ))
}

/// The release-only tests the release `--lib` step exists for (`cfg(not(debug_assertions))`, so they run nowhere
/// else). A count alone would still pass if one were moved, renamed or dropped from the filters, because dozens of
/// other tests remain; each must be reported `ok`.
pub(crate) const RELEASE_ONLY_SLANG_TEST: &str = "slang::source_map::tests::unparsable_match_marker_number_falls_back_to_the_map_ordinal_in_release";
pub(crate) const RELEASE_ONLY_CPU_TEST: &str =
    "cpu::tests::invocations_are_capped_at_the_id_range_in_release";
pub(crate) const RELEASE_ONLY_TESTS: [&str; 2] = [RELEASE_ONLY_SLANG_TEST, RELEASE_ONLY_CPU_TEST];

/// The guard for a call of [`counts_tests`] on its captured `stdout`: tests ran, and the release call also
/// reported every one of [`RELEASE_ONLY_TESTS`] as `ok`; the ledger call reported `0 ignored` and every one of
/// [`RELEASE_LEDGER_TESTS`] as `ok`.
fn check_counted_call(call: &[String], stdout: &str) -> Result<(), String> {
    let totals = sum_test_results(stdout);
    require_tests_ran(call, &totals)?;
    if is_release_ledger(call) {
        if totals.ignored > 0 {
            return Err(format!(
                "cargo {}: {} test(s) reported ignored; the release ledger runs every test of its file",
                call.join(" "),
                totals.ignored
            ));
        }
        let missing = tests_not_ok(stdout, &RELEASE_LEDGER_TESTS);
        if !missing.is_empty() {
            return Err(format!(
                "cargo {}: the ledger test(s) `{}` did not run and pass (ignored, renamed, removed, or filtered out? \
                 RELEASE_LEDGER_TESTS in xtask/src/verify.rs names them)",
                call.join(" "),
                missing.join("`, `")
            ));
        }
    }
    if call.iter().map(String::as_str).eq(RELEASE_SLANG_TESTS) {
        let missing = tests_not_ok(stdout, &RELEASE_ONLY_TESTS);
        if !missing.is_empty() {
            return Err(format!(
                "cargo {}: the release-only test(s) `{}` did not run and pass (moved, renamed, ignored, or left out of the filters?)",
                call.join(" "),
                missing.join("`, `")
            ));
        }
    }
    crate::examples_gpu::check_pinned_example_tests(call, stdout)
}

/// The cargo call that runs one example binary and exports its SPIR-V (the Spirv suite).
pub(crate) fn example_run_args(example: &str) -> [&str; 5] {
    ["run", "--locked", "--quiet", "-p", example]
}

/// The profile of the standing run of the profile form of the Gpu suite in the Full mode (m8.z, S3 of the M8 sanity
/// checks): `cargo xtask test --suite Gpu --profile dev+subgroups`, after the workspace tests, which are the plain run.
pub(crate) const FULL_GPU_PROFILE: &str = "dev+subgroups";

/// How that step is named in the record (`.ai/VALIDATION.json`) and in the failure message of the Full mode.
pub(crate) const FULL_GPU_PROFILE_CHECK: &str = "test --suite Gpu --profile dev+subgroups";

/// The profile form of the Gpu suite under `profile`, as `cargo xtask test --suite Gpu --profile <profile>` runs it
/// ([`run_gpu_profile_suite`]) with the cargo runner of the Gpu suite. The adapter is the one the Full mode already
/// named, so it is not named again.
fn check_gpu_suite_under_profile(root: &Path, profile: &str) -> Result<String, String> {
    let mut announce = |call: &str| println!("-- {call}");
    run_gpu_profile_suite(root, profile, &run_cargo_test_captured_under, &mut announce)
        .map_err(|error| format!("suite Gpu under GUST_PROFILE={profile} failed: {error}"))?;
    Ok(format!(
        "suite Gpu passed under GUST_PROFILE={profile}: the pinned gust-wgpu targets and then gust-algo, each with the capabilities line of its own build"
    ))
}

/// The package of the strict proof of the `subgroups` capability (M8, slice m8.e; plan section 2.1): not one of
/// [`EXAMPLES`], because it runs under a profile of its own and writes no SPIR-V.
pub(crate) const STRICT_SUBGROUPS_PACKAGE: &str = "subgroup-reduce";

/// The profile it is built and run under: a strict one (the committed `gust-artifacts/`, no Slang at build or run
/// time) with the capability.
pub(crate) const STRICT_SUBGROUPS_PROFILE: &str = "native+subgroups";

/// The cargo call of the strict run (run under [`STRICT_SUBGROUPS_PROFILE`] in a target directory of its own).
pub(crate) fn strict_subgroups_args() -> Vec<String> {
    owned_args(&["run", "--locked", "--quiet", "-p", STRICT_SUBGROUPS_PACKAGE])
}

/// The profile of the portable build of the same example: `native` is strict as [`STRICT_SUBGROUPS_PROFILE`] is, without
/// the capability, so the build selects the portable bodies and embeds their committed artifacts (m8.x1).
pub(crate) const STRICT_PORTABLE_PROFILE: &str = "native";

/// The cargo call of the recompile check: `cargo gust check -p subgroup-reduce --recompile`, the command that ci.yml
/// runs for tests/precompiled. It runs under the workspace profile (`dev`), which collects every body of the example,
/// the portable and the subgroup ones, builds each with the pinned Slang and compares the committed artifacts byte for
/// byte. It needs slangc and the reflection helper, as the rest of check-examples does.
pub(crate) fn strict_subgroups_recompile_args() -> Vec<String> {
    owned_args(&[
        "run",
        "--locked",
        "--quiet",
        "-p",
        "cargo-gust",
        "--",
        "check",
        "-p",
        STRICT_SUBGROUPS_PACKAGE,
        "--recompile",
    ])
}

/// The cargo call of the portable build (run under [`STRICT_PORTABLE_PROFILE`], in the target directory of the strict
/// run). It only builds: a strict profile looks the committed artifact up by the key of the body's source, and the macro
/// refuses a body that has none, so a portable body edited without `cargo gust build` fails here although the strict
/// run, which selects the subgroup bodies, never embeds the portable artifacts (shown by changing the portable body
/// of the example: `native` fails with "needs a precompiled artifact", `native+subgroups` builds).
pub(crate) fn strict_subgroups_portable_args() -> Vec<String> {
    owned_args(&[
        "build",
        "--locked",
        "--quiet",
        "-p",
        STRICT_SUBGROUPS_PACKAGE,
    ])
}

/// The cargo call that runs the example's tests under `dev`, the ignored one included: the host model against
/// hand-built words, and the program on the adapter with the portable body (a `dev` build has no capability).
pub(crate) fn strict_subgroups_test_args() -> Vec<String> {
    owned_args(&[
        "test",
        "--locked",
        "-p",
        STRICT_SUBGROUPS_PACKAGE,
        "--",
        "--include-ignored",
    ])
}

/// What is wrong with the output of the strict run: the three checks of the example must have passed on the subgroup
/// body, and the portable body must not be what ran.
pub(crate) fn strict_subgroups_problems(stdout: &str) -> Vec<String> {
    let mut problems = Vec::new();
    for needle in [
        "subgroup-reduce: OK body=subgroups",
        "subgroup-reduce: lane count ",
        "subgroup-reduce: ballot popcount: ",
        "subgroup-reduce: prefix sum: ",
    ] {
        if !stdout.contains(needle) {
            problems.push(format!(
                "the strict run printed no line with `{needle}`, so the subgroup body was not shown to run"
            ));
        }
    }
    if stdout.contains("body=portable") {
        problems.push(
            "the strict run ran the portable body: the build did not select the subgroup body"
                .to_owned(),
        );
    }
    problems
}

/// Runs the cargo call `args` under `GUST_PROFILE=<profile>` in `target` and fails with the cargo output when it fails.
fn run_strict_build(
    root: &Path,
    target: &Path,
    profile: &str,
    args: &[String],
) -> Result<(), String> {
    println!("-- GUST_PROFILE={profile} cargo {}", args.join(" "));
    let output = run_capture(
        Command::new("cargo")
            .args(args)
            .current_dir(root)
            .env("GUST_PROFILE", profile)
            .env("CARGO_TARGET_DIR", target)
            .stdin(std::process::Stdio::null()),
        "cargo",
    )?;
    if output.status.success() {
        return Ok(());
    }
    Err(format!(
        "GUST_PROFILE={profile} cargo {} failed (exit {}); the portable artifacts of {STRICT_SUBGROUPS_PACKAGE} are stale if the output below says a precompiled artifact is needed (run `cargo gust build` on the example):\n{}{}",
        args.join(" "),
        output.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    ))
}

/// Builds and runs `examples/subgroup-reduce` under `GUST_PROFILE=native+subgroups`: a strict profile, so the build
/// embeds the committed WGSL and cannot call Slang (the package does not enable `slang-runtime`, which a strict profile
/// refuses), and the capability, so the build selects the subgroup body. The program opens the machine's default
/// device, checks the lane count, the ballot popcount and the prefix sum it wrote against a host model, and prints
/// `subgroup-reduce: OK body=subgroups`; [`strict_subgroups_problems`] requires those lines. First the example's
/// tests under `dev`, which need an adapter too (the portable body writes zeros), then a build under plain `native`
/// ([`strict_subgroups_portable_args`]), which looks up the portable bodies' committed artifacts, so a stale portable
/// artifact fails here and not only in a user's build, then `cargo gust check --recompile`
/// ([`strict_subgroups_recompile_args`]), which rebuilds every body with Slang and compares the bytes of both committed
/// artifacts (the example has two bodies, each a WGSL file with its reflection record), so a portable artifact with
/// wrong bytes under an unchanged key fails too.
fn check_strict_subgroups_example(root: &Path) -> Result<String, String> {
    let call = strict_subgroups_test_args();
    let (_, stdout) = run_cargo_test_captured(root, &call)?;
    crate::examples_gpu::check_pinned_example_tests(&call, &stdout)?;
    let target = crate::workspace::cargo_target_dir(root).join("strict-subgroups");
    run_strict_build(
        root,
        &target,
        STRICT_PORTABLE_PROFILE,
        &strict_subgroups_portable_args(),
    )?;
    let recompile = strict_subgroups_recompile_args();
    println!("-- cargo {}", recompile.join(" "));
    run_direct_args(root, "cargo", &recompile).map_err(|error| {
        format!(
            "the committed artifacts of {STRICT_SUBGROUPS_PACKAGE} differ from a recompile with the pinned Slang (run `cargo gust build -p {STRICT_SUBGROUPS_PACKAGE}` and review the diff): {error}"
        )
    })?;
    let args = strict_subgroups_args();
    println!(
        "-- GUST_PROFILE={STRICT_SUBGROUPS_PROFILE} cargo {}",
        args.join(" ")
    );
    let output = run_capture(
        Command::new("cargo")
            .args(&args)
            .current_dir(root)
            .env("GUST_PROFILE", STRICT_SUBGROUPS_PROFILE)
            .env("CARGO_TARGET_DIR", &target)
            .stdin(std::process::Stdio::null()),
        "cargo",
    )?;
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    print!("{stdout}");
    eprint!("{}", String::from_utf8_lossy(&output.stderr));
    if !output.status.success() {
        return Err(format!(
            "GUST_PROFILE={STRICT_SUBGROUPS_PROFILE} cargo {} failed (exit {})",
            args.join(" "),
            output.status.code().unwrap_or(-1)
        ));
    }
    let problems = strict_subgroups_problems(&stdout);
    if !problems.is_empty() {
        return Err(problems.join("\n"));
    }
    Ok(format!(
        "{STRICT_SUBGROUPS_PACKAGE} passed: its tests under dev, a build under GUST_PROFILE={STRICT_PORTABLE_PROFILE} (the portable bodies find their committed artifacts), `cargo gust check --recompile` (both committed artifacts, WGSL and reflection, equal a recompile with the pinned Slang), and the program under GUST_PROFILE={STRICT_SUBGROUPS_PROFILE} from committed artifacts: lane count, ballot popcount and prefix sum equal the host model on the adapter it names"
    ))
}

/// Compares the exported SPIR-V file names with the expected kernels and names the
/// differences separately: a renamed kernel is one missing and one unexpected file.
fn compare_artifact_names(expected: &[&str], found: &[String]) -> Result<(), String> {
    let mut missing = expected
        .iter()
        .copied()
        .filter(|name| !found.iter().any(|found| found == name))
        .collect::<Vec<_>>();
    let mut unexpected = found
        .iter()
        .map(String::as_str)
        .filter(|name| !expected.contains(name))
        .collect::<Vec<_>>();
    if missing.is_empty() && unexpected.is_empty() {
        return Ok(());
    }
    missing.sort_unstable();
    unexpected.sort_unstable();
    let mut message = format!(
        "Exported SPIR-V kernels differ from the {} expected ({} found).",
        expected.len(),
        found.len()
    );
    if !missing.is_empty() {
        message.push_str(&format!(" Missing: {}.", missing.join(", ")));
    }
    if !unexpected.is_empty() {
        message.push_str(&format!(" Unexpected: {}.", unexpected.join(", ")));
    }
    message.push_str(
        " Update EXPECTED_SPIRV in xtask/src/workspace.rs deliberately for new examples.",
    );
    Err(message)
}

#[cfg(test)]
#[path = "tests/artifact_names.rs"]
mod artifact_names_tests;

#[cfg(test)]
#[path = "tests/gpu_counts.rs"]
mod gpu_counts_tests;

#[cfg(test)]
#[path = "tests/verify_integration.rs"]
mod verify_integration_tests;

#[cfg(test)]
#[path = "tests/verify_generated.rs"]
mod verify_generated_tests;

#[cfg(test)]
#[path = "tests/verify_steps.rs"]
mod verify_steps_tests;
