//! `check-dual`: the dual test build (`--cfg gust_dual`), its steps as data and the judging of each step. Moved from
//! `checks.rs`; the items keep their paths through `pub(crate) use dual::*` there.

use std::{
    env,
    ffi::OsString,
    fs, io,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

use super::{cargo_home, tests_not_ok};
use crate::{
    precompiled::PRECOMPILED_DIR,
    process::{PROFILE_VARIABLE, cargo_program, exit_code, set_workspace_profile, without_colors},
    ui::{Expectation, judge, parse_expected},
    workspace::{cargo_target_dir, workspace_root},
};

// ---- check-dual (m3.f1): the dual test build and its cross-crate fixture ----

/// The fixture workspace of the cross-crate proof, relative to the repository root. It has a `[workspace]` of its
/// own, so the root workspace neither contains it nor builds it with `--workspace`.
pub(crate) const DUAL_DIR: &str = "tests/dual";

/// The value of `CARGO_ENCODED_RUSTFLAGS` that delivers `--cfg gust_dual`: two flags joined by the unit separator
/// (0x1f) that cargo splits that variable at.
pub(crate) const DUAL_RUSTFLAGS: &str = "--cfg\u{1f}gust_dual";

/// The variable that carries the cfg to the child cargo processes.
pub(crate) const DUAL_RUSTFLAGS_VARIABLE: &str = "CARGO_ENCODED_RUSTFLAGS";

/// The environment variables that decide rustflags. `check-dual` refuses to run while any of them is present, even
/// with an empty value, because it sets `CARGO_ENCODED_RUSTFLAGS` itself and that takes precedence over the rest.
pub(crate) const RUSTFLAGS_VARIABLES: [&str; 3] = [
    "RUSTFLAGS",
    "CARGO_ENCODED_RUSTFLAGS",
    "CARGO_BUILD_RUSTFLAGS",
];

/// The tests of `consumer` that E2 requires to run and pass: the twin on a dependency's kernel, the overflow mode
/// that a dependent with a per-package override reports, and what the twins do with an overflowing addition: the one
/// of a dependency's kernel follows the dependency's mode, the one of the dependent's own kernel follows the
/// dependent's.
pub(crate) const DUAL_TESTS: &[&str] = &[
    "tests::twin_runs",
    "tests::overflow_mode_is_the_dependents_own",
    "twin_overflow::a_twin_follows_the_overflow_mode_of_the_package_that_defines_the_kernel",
    "twin_overflow::a_twin_defined_in_the_dependent_follows_the_dependents_own_mode",
    "vector_overflow::an_integer_vector_add_panics_only_where_gust_and_the_kernels_package_both_check",
];

/// What `cargo xtask check-dual` runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DualMode {
    /// `--check-only`: CPU only, no GPU; the mode CI runs.
    CheckOnly,
    /// `--check-only --narrow` (D417, provisional): [`DualMode::CheckOnly`] without the `build` step, the workspace
    /// build `cargo build --workspace --all-targets` with the cfg. Every later step stays; they use only the
    /// `tests/dual` fixture, `vector-add`, `polynomial` and the `tests/precompiled` fixture. Opt-in: the default stays
    /// the workspace build, and the full gate and CI keep it. For the light gate's touched-based form only (D417): it
    /// does not prove that other crates, examples and test targets compile under `--cfg gust_dual`, and it is no
    /// substitute for the default.
    CheckOnlyNarrow,
    /// No argument: the same steps, then the example runs of [`dual_run_steps`], which need the GPU.
    Full,
    /// `--runs-only`: only the example runs of [`dual_run_steps`] (the steps that open an adapter), in the same target
    /// directories as [`DualMode::Full`], so that a `--check-only` run before it leaves them warm.
    RunsOnly,
}

impl DualMode {
    /// Whether the mode runs the `--check-only` steps and nothing that opens an adapter.
    fn is_check_only(self) -> bool {
        matches!(self, DualMode::CheckOnly | DualMode::CheckOnlyNarrow)
    }
}

/// Whether the mode runs the strict-plus-dual steps of the precompiled fixture (E5), last: every mode but
/// `--runs-only`, the narrow one included.
pub(crate) fn runs_precompiled_dual(mode: DualMode) -> bool {
    mode != DualMode::RunsOnly
}

/// How one step of `check-dual` is judged.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum DualKind {
    /// Must succeed; its output goes to the terminal.
    Build,
    /// Must fail with exactly the one error of the expectation file (relative to [`DUAL_DIR`]) on the cargo target
    /// `target` of the package in the directory `case`, judged by `ui::judge` like a `check-ui` fixture.
    Fails {
        case: &'static str,
        target: &'static str,
        expected: &'static str,
    },
    /// E2, first half: must compile with the cfg. A failure means the cfg did not reach the dependency.
    Compiles,
    /// E2, second half: must succeed, and each named test must be reported `ok` (a run that finds no test passes
    /// vacuously, so the names are required).
    Passes { tests: &'static [&'static str] },
    /// An example's `cargo run` (Full mode; needs the GPU). It must succeed. With `twin` its output must hold exactly
    /// one `CPU twin: matches (N elements, max ULP k)` line with N above zero, and, on lines that start with
    /// `CPU twin`, each substring of `also`; without `twin` (the build without the cfg) no line may mention
    /// `CPU twin` at all.
    Runs {
        twin: bool,
        also: &'static [&'static str],
    },
    /// E5 of `check-precompiled` (`cargo tree -e features`): must succeed, list the crates that carry the feature,
    /// and show no `slang-runtime` ([`crate::precompiled::tree_problems`]). It builds nothing and takes no
    /// `--target-dir`.
    Tree,
    /// E4 (m8.r1, D65 to D67): a production binary that dispatches a routed module on `CpuDevice`, built with no
    /// `--cfg gust_dual` and with the tag routed to the CPU by the variable `variable` set to `value` (the one `cargo
    /// gust` sets from the app's `gust.toml`, m8.r2). It must run, and its standard output must hold the line `line`
    /// exactly. The same source without the variable is the one E0277 of `e4-expected.txt` (a [`DualKind::Fails`]
    /// step).
    Routed {
        variable: &'static str,
        value: &'static str,
        line: &'static str,
    },
}

/// One cargo call of `check-dual`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DualStep {
    /// `fmt`, `build`, `clippy`, `clippy-examples`, `E1`, `E2-compile`, `E2-run`, `E3`, `E4-routed`, `E4-control`, the
    /// builds `build-vector-add`,
    /// `build-polynomial` and `build-vector-add-no-cfg` or, in Full and `--runs-only` mode,
    /// `run-vector-add`, `run-polynomial` or `run-vector-add-no-cfg`; the steps of the precompiled fixture
    /// ([`precompiled_dual_steps`]) are `E5-build`, `E5-test` and `E5-tree`.
    pub(crate) id: &'static str,
    /// The arguments after `cargo`. Every step has exactly one `--target-dir <dir>` pair (before any `--`), except
    /// `fmt`, which builds nothing, and `E5-tree`.
    pub(crate) args: Vec<String>,
    /// Whether the child gets `CARGO_ENCODED_RUSTFLAGS` with `--cfg gust_dual`.
    pub(crate) cfg: bool,
    /// The `GUST_PROFILE` this step builds under, set after the `dev` of the workspace steps ([`dual_command`]);
    /// `None` keeps `dev`. Only the steps of the precompiled fixture are strict (R4.2).
    pub(crate) profile: Option<&'static str>,
    pub(crate) kind: DualKind,
}

impl DualStep {
    /// The suffix of this step's target directory after `dual`: one directory per build state (cfg and profile), so
    /// that no step flips the state of another's cache: empty (cfg, `dev`), `-nocfg` (no cfg, `dev`) or `-native`
    /// (cfg, strict profile of E5).
    pub(crate) fn state_suffix(&self) -> String {
        let mut suffix = String::new();
        if !self.cfg {
            suffix.push_str("-nocfg");
        }
        if let Some(profile) = self.profile {
            suffix.push('-');
            suffix.push_str(profile);
        }
        suffix
    }

    /// This step with its `--target-dir` (if it has one) set to `base` plus [`DualStep::state_suffix`].
    pub(crate) fn in_state_dir(mut self, base: &str) -> Self {
        let directory = format!("{base}{}", self.state_suffix());
        if let Some(at) = self.args.iter().position(|arg| arg == "--target-dir") {
            self.args[at + 1] = directory;
        }
        self
    }

    /// The environment this step adds to the child's: the cfg (E1 and E3 build without it) and, for the fixture, the
    /// strict profile. The workspace steps add no profile and keep the `dev` of [`set_workspace_profile`].
    pub(crate) fn env(&self) -> Vec<(&'static str, &'static str)> {
        let mut env = Vec::new();
        if self.cfg {
            env.push((DUAL_RUSTFLAGS_VARIABLE, DUAL_RUSTFLAGS));
        }
        if let Some(profile) = self.profile {
            env.push((PROFILE_VARIABLE, profile));
        }
        if let DualKind::Routed {
            variable, value, ..
        } = &self.kind
        {
            env.push((*variable, *value));
        }
        env
    }

    /// The command line for the terminal: the arguments with the target directory (a machine-specific path) replaced
    /// by `<target>/dual` plus the suffix of the step's state ([`DualStep::state_suffix`]).
    pub(crate) fn shown(&self) -> String {
        let mut env = String::new();
        if self.cfg {
            env.push_str("CARGO_ENCODED_RUSTFLAGS=\"--cfg gust_dual\" ");
        }
        if let Some(profile) = self.profile {
            env.push_str(&format!("{PROFILE_VARIABLE}={profile} "));
        }
        if let DualKind::Routed {
            variable, value, ..
        } = &self.kind
        {
            env.push_str(&format!("{variable}={value} "));
        }
        let placeholder = format!("<target>/dual{}", self.state_suffix());
        let mut shown: Vec<&str> = Vec::with_capacity(self.args.len());
        let mut args = self.args.iter().map(String::as_str);
        while let Some(arg) = args.next() {
            shown.push(arg);
            if arg == "--target-dir" {
                args.next();
                shown.push(&placeholder);
            }
        }
        format!("{env}cargo {}", shown.join(" "))
    }
}

/// `check-dual`'s own target directory: `<cargo target dir>/dual`, so that the changed rustflags never invalidate
/// the cache of the normal build. It is the directory of the cfg and `dev` state; the steps without the cfg build in
/// `dual-nocfg` and E5 (strict profile) in `dual-native` beside it ([`DualStep::state_suffix`]), so no step flips the
/// build state of another's cache. A relative `CARGO_TARGET_DIR` is read against the repository root, where the
/// child cargo processes run.
pub(crate) fn dual_target_dir(root: &Path) -> PathBuf {
    dual_dir_under(root, &cargo_target_dir(root))
}

/// `<target>/dual` for the cargo target directory `target` (absolute, or relative to `root`).
pub(crate) fn dual_dir_under(root: &Path, target: &Path) -> PathBuf {
    root.join(target).join("dual")
}

/// The cargo calls of `check-dual --check-only`, in order: `cargo fmt --check` of the `tests/dual` fixture, the
/// workspace build with the cfg, clippy of the fixture and of the two examples that have a dual `main` (both with
/// the cfg), then E1, E2, E3 and E4 on the fixture, and last the builds of the three example binaries that the run
/// steps run ([`dual_run_steps`]), in exactly their states. Every call that builds is `--locked`. Kept as data so a
/// test can require the exact lists.
///
/// The fixture is a workspace of its own, so neither the root `cargo fmt --all` nor the clippy of CI (both of the root
/// workspace) look at it; `fmt` and `clippy` here are what cover it. Clippy runs with the cfg because `kernel-lib`'s
/// twin and the `prod` binary only compile with it (E1 and E3 prove exactly that).
pub(crate) fn dual_steps(target_dir: &str) -> Vec<DualStep> {
    let target_dir = target_dir.to_owned();
    let manifest = format!("{DUAL_DIR}/Cargo.toml");
    let strings = |args: &[&str]| -> Vec<String> {
        let mut args: Vec<String> = args.iter().map(|arg| (*arg).to_owned()).collect();
        args.push("--target-dir".to_owned());
        args.push(target_dir.clone());
        args
    };
    vec![
        DualStep {
            id: "fmt",
            args: [
                "fmt",
                "--manifest-path",
                &manifest,
                "--all",
                "--",
                "--check",
            ]
            .iter()
            .map(|arg| (*arg).to_owned())
            .collect(),
            cfg: false,
            profile: None,
            kind: DualKind::Build,
        },
        DualStep {
            id: "build",
            args: strings(&["build", "--locked", "--workspace", "--all-targets"]),
            cfg: true,
            profile: None,
            kind: DualKind::Build,
        },
        DualStep {
            id: "clippy",
            args: [
                "clippy",
                "--locked",
                "--manifest-path",
                &manifest,
                "--workspace",
                "--all-targets",
                "--target-dir",
                &target_dir,
                "--",
                "-D",
                "warnings",
            ]
            .iter()
            .map(|arg| (*arg).to_owned())
            .collect(),
            cfg: true,
            profile: None,
            kind: DualKind::Build,
        },
        // The root workspace's code that only exists with the cfg (the examples' `report_twin`, the macro's twins
        // outside `cfg(test)`) is compiled out of CI's clippy, and the `build` step above allows warnings.
        DualStep {
            id: "clippy-examples",
            args: [
                "clippy",
                "--locked",
                "-p",
                "vector-add",
                "-p",
                "polynomial",
                "--all-targets",
                "--target-dir",
                &target_dir,
                "--",
                "-D",
                "warnings",
            ]
            .iter()
            .map(|arg| (*arg).to_owned())
            .collect(),
            cfg: true,
            profile: None,
            kind: DualKind::Build,
        },
        // E1: without the cfg the consumer's own `cfg(test)` does not give `kernel-lib` its twin.
        DualStep {
            id: "E1",
            args: strings(&[
                "test",
                "--locked",
                "--color",
                "never",
                "--manifest-path",
                &manifest,
                "-p",
                "consumer",
                "--lib",
                "--no-run",
                "--message-format",
                "json",
            ]),
            cfg: false,
            profile: None,
            kind: DualKind::Fails {
                case: "consumer",
                target: "consumer",
                expected: "e1-expected.txt",
            },
        },
        // E2: with the cfg the same test builds, and runs.
        DualStep {
            id: "E2-compile",
            args: strings(&[
                "test",
                "--locked",
                "--manifest-path",
                &manifest,
                "-p",
                "consumer",
                "--lib",
                "--no-run",
            ]),
            cfg: true,
            profile: None,
            kind: DualKind::Compiles,
        },
        DualStep {
            id: "E2-run",
            args: strings(&[
                "test",
                "--locked",
                "--manifest-path",
                &manifest,
                "-p",
                "consumer",
                "--lib",
            ]),
            cfg: true,
            profile: None,
            kind: DualKind::Passes { tests: DUAL_TESTS },
        },
        // E3: without the cfg a production binary gets no twin.
        DualStep {
            id: "E3",
            args: strings(&[
                "check",
                "--locked",
                "--color",
                "never",
                "--manifest-path",
                &manifest,
                "-p",
                "consumer",
                "--bin",
                "prod",
                "--message-format",
                "json",
            ]),
            cfg: false,
            profile: None,
            kind: DualKind::Fails {
                case: "consumer",
                target: "prod",
                expected: "e3-expected.txt",
            },
        },
        // E4 (m8.r1): a module routed to the CPU is a CPU body in a production build. `prod-routed` dispatches
        // `kernel-lib`'s `routed` module on `CpuDevice`; with the tag routed to the CPU it builds without the cfg and
        // runs, and without the route the same source is E3's error for the GPU kernel. E4-control is a `cargo build`
        // (JSON), not a `cargo check`, so that it is a cpu-to-unset flip of the very unit E4-routed built: a macro
        // that did not track the route variable would leave `kernel-lib` stale and the control would compile.
        DualStep {
            id: "E4-routed",
            args: strings(&[
                "run",
                "--locked",
                "--color",
                "never",
                "--manifest-path",
                &manifest,
                "-p",
                "consumer",
                "--bin",
                "prod-routed",
            ]),
            cfg: false,
            profile: None,
            kind: DualKind::Routed {
                variable: ROUTE_VARIABLE,
                value: "cpu",
                line: ROUTED_LINE,
            },
        },
        DualStep {
            id: "E4-control",
            args: strings(&[
                "build",
                "--locked",
                "--color",
                "never",
                "--manifest-path",
                &manifest,
                "-p",
                "consumer",
                "--bin",
                "prod-routed",
                "--message-format",
                "json",
            ]),
            cfg: false,
            profile: None,
            kind: DualKind::Fails {
                case: "consumer",
                target: "prod-routed",
                expected: "e4-expected.txt",
            },
        },
        // The builds of the three binaries that the run steps of the full mode (and `--runs-only`) run, in exactly
        // their state and flags, so that the runs under the adapter only run and compile nothing.
        DualStep {
            id: "build-vector-add",
            args: strings(&["build", "--locked", "-p", "vector-add"]),
            cfg: true,
            profile: None,
            kind: DualKind::Build,
        },
        DualStep {
            id: "build-polynomial",
            args: strings(&["build", "--locked", "-p", "polynomial"]),
            cfg: true,
            profile: None,
            kind: DualKind::Build,
        },
        DualStep {
            id: "build-vector-add-no-cfg",
            args: strings(&["build", "--locked", "-p", "vector-add"]),
            cfg: false,
            profile: None,
            kind: DualKind::Build,
        },
    ]
}

/// The variable E4 sets: the route of the tag `physics` of the package `kernel-lib`
/// (`gust::routes::variable_name("kernel-lib", "physics")`).
pub(crate) const ROUTE_VARIABLE: &str = "GUST_ROUTE__kernel_lib__physics";

/// What `consumer`'s `prod-routed` prints when the routed module ran on `CpuDevice`: the doubled input.
pub(crate) const ROUTED_LINE: &str = "routed: [2.0, 4.0, 6.0]";

/// The problems of a [`DualKind::Routed`] step for the outcome of its `cargo run`: none when it succeeded and printed
/// the line exactly once.
pub(crate) fn routed_run_problems(
    id: &str,
    line: &str,
    success: bool,
    stdout: &str,
    stderr: &str,
) -> Vec<String> {
    let mut problems = Vec::new();
    if !success {
        problems.push(format!(
            "check-dual {id}: `cargo run` of the routed binary failed; with the tag routed to the CPU it must build and run without --cfg gust_dual:\n{stderr}"
        ));
        return problems;
    }
    let found = without_colors(stdout)
        .lines()
        .filter(|printed| printed.trim() == line)
        .count();
    if found != 1 {
        problems.push(format!(
            "check-dual {id}: expected the line `{line}` exactly once on standard output, found it {found} time(s); output was: {}",
            stdout.trim()
        ));
    }
    problems
}

/// The example runs of the full mode, in order (debug profile, so debug sizes): `vector-add` and `polynomial` with the
/// cfg must each print the `CPU twin: matches` line, and `vector-add` without it must not mention the twin (a normal
/// build prints nothing new). They run in the target directory of their state (`dual` with the cfg, `dual-nocfg`
/// without it), where the
/// `build-*` steps of `--check-only` have built the same binaries. They need the GPU.
pub(crate) fn dual_run_steps(target_dir: &str) -> Vec<DualStep> {
    let run = |package: &str| -> Vec<String> {
        ["run", "--locked", "-p", package, "--target-dir", target_dir]
            .iter()
            .map(|arg| (*arg).to_owned())
            .collect()
    };
    vec![
        DualStep {
            id: "run-vector-add",
            args: run("vector-add"),
            cfg: true,
            profile: None,
            kind: DualKind::Runs {
                twin: true,
                also: &[],
            },
        },
        DualStep {
            id: "run-polynomial",
            args: run("polynomial"),
            cfg: true,
            profile: None,
            kind: DualKind::Runs {
                twin: true,
                also: &["CPU twin time: ", "debug profile, single-threaded"],
            },
        },
        DualStep {
            id: "run-vector-add-no-cfg",
            args: run("vector-add"),
            cfg: false,
            profile: None,
            kind: DualKind::Runs {
                twin: false,
                also: &[],
            },
        },
    ]
}

/// The test of the fixture `app` that E5 requires to run and pass: the CPU twin of the fixture's own kernel against
/// the host reference. It exists only under `--cfg gust_dual` (`tests/precompiled/app/src/lib.rs`), so a build
/// without the cfg runs nothing, reports no such test, and fails.
pub(crate) const PRECOMPILED_TWIN_TESTS: &[&str] =
    &["tests::the_cpu_twin_matches_the_host_reference"];

/// The profile of E5: the strict one the fixture is built under (R4.2).
pub(crate) const PRECOMPILED_PROFILE: &str = "native";

/// The cargo calls of E5 (`check-precompiled`, strict plus dual, R4.2) on the fixture `tests/precompiled`, built
/// through [`dual_command`] like every other step here: no rustflags variable but the cfg, the dual target
/// directory, and `GUST_PROFILE=native` instead of the `dev` of the workspace steps. Each step has the cfg and the
/// strict profile; the fixture has `default-features = false` and no feature, so the bridge is absent, and its
/// committed artifacts satisfy the strict assert. Kept as data so a test can require the exact lists.
///
/// 1. `E5-build`: the whole fixture builds (all targets), `kernels` with its twin and its embedded artifact.
/// 2. `E5-test`: `app`'s unit test dispatches the twin on `gust::cpu::CpuDevice` and compares it with the host
///    reference; it exists only under the cfg, so dropping the cfg makes this step fail on the missing test.
/// 3. `E5-tree`: `cargo tree -e features` of `app` shows no `slang-runtime`.
pub(crate) fn precompiled_dual_steps(target_dir: &str) -> Vec<DualStep> {
    let manifest = format!("{PRECOMPILED_DIR}/Cargo.toml");
    let owned =
        |args: &[&str]| -> Vec<String> { args.iter().map(|arg| (*arg).to_owned()).collect() };
    let with_target = |args: &[&str]| -> Vec<String> {
        let mut args = owned(args);
        args.push("--target-dir".to_owned());
        args.push(target_dir.to_owned());
        args
    };
    let steps = vec![
        DualStep {
            id: "E5-build",
            args: with_target(&[
                "build",
                "--locked",
                "--manifest-path",
                &manifest,
                "--workspace",
                "--all-targets",
            ]),
            cfg: true,
            profile: Some(PRECOMPILED_PROFILE),
            kind: DualKind::Build,
        },
        DualStep {
            id: "E5-test",
            args: with_target(&[
                "test",
                "--locked",
                "--manifest-path",
                &manifest,
                "-p",
                "app",
                "--lib",
            ]),
            cfg: true,
            profile: Some(PRECOMPILED_PROFILE),
            kind: DualKind::Passes {
                tests: PRECOMPILED_TWIN_TESTS,
            },
        },
        DualStep {
            id: "E5-tree",
            args: owned(&[
                "tree",
                "--locked",
                "--color",
                "never",
                "-e",
                "features",
                "--manifest-path",
                &manifest,
                "-p",
                "app",
            ]),
            cfg: true,
            profile: Some(PRECOMPILED_PROFILE),
            kind: DualKind::Tree,
        },
    ];
    // `target_dir` is `<target>/dual`; the strict profile builds in its own directory, `<target>/dual-native`.
    steps
        .into_iter()
        .map(|step| step.in_state_dir(target_dir))
        .collect()
}

/// Every step of a mode, in order: the `--check-only` steps, then in the full mode the example runs; `--runs-only` has
/// only the example runs. `target_dir` is `<target>/dual`, the directory of the cfg and `dev` state; each step builds
/// in the directory of its own state ([`DualStep::in_state_dir`]).
pub(crate) fn dual_steps_for(mode: DualMode, target_dir: &str) -> Vec<DualStep> {
    let mut steps = Vec::new();
    if mode != DualMode::RunsOnly {
        steps.extend(dual_steps(target_dir));
    }
    if mode == DualMode::CheckOnlyNarrow {
        steps.retain(|step| step.id != "build");
    }
    if !mode.is_check_only() {
        steps.extend(dual_run_steps(target_dir));
    }
    steps
        .into_iter()
        .map(|step| step.in_state_dir(target_dir))
        .collect()
}

/// The `(elements, max ULP)` of a line `CPU twin: matches (N elements, max ULP k)`, or `None` for any other text.
pub(crate) fn parse_twin_match(line: &str) -> Option<(usize, u64)> {
    let inner = line
        .strip_prefix("CPU twin: matches (")?
        .strip_suffix(')')?;
    let (elements, ulps) = inner.split_once(" elements, max ULP ")?;
    let digits = |text: &str| text.bytes().all(|byte| byte.is_ascii_digit()) && !text.is_empty();
    if !digits(elements) || !digits(ulps) {
        return None;
    }
    Some((elements.parse().ok()?, ulps.parse().ok()?))
}

/// The lines of cargo's own status output (colors already removed, indentation trimmed) that start with `prefix`:
/// only those before cargo's first `Running ` line, so the stderr of the example it then runs cannot match.
fn cargo_lines(clean_stderr: &str, prefix: &str) -> Vec<String> {
    clean_stderr
        .lines()
        .map(str::trim)
        .take_while(|line| !line.starts_with("Running "))
        .filter(|line| line.starts_with(prefix))
        .map(str::to_owned)
        .collect()
}

/// The `Compiling` lines of a cargo run's standard error (colors removed): a compile under the adapter's lock.
pub(super) fn compile_lines(clean_stderr: &str) -> Vec<String> {
    cargo_lines(clean_stderr, "Compiling ")
}

/// The `Finished` lines of a cargo run's standard error (colors removed), one per cargo invocation; without one, no
/// `Compiling` line proves nothing.
pub(super) fn finished_lines(clean_stderr: &str) -> Vec<String> {
    cargo_lines(clean_stderr, "Finished ")
}

/// What a [`DualKind::Runs`] step prints of cargo's standard error: the `Compiling` lines, then the `Finished` lines.
pub(super) fn run_status_lines(stderr: &str) -> Vec<String> {
    let clean = without_colors(stderr);
    let mut lines = compile_lines(&clean);
    lines.extend(finished_lines(&clean));
    lines
}

/// The reason to refuse a successful `cargo run` whose [`run_status_lines`] hold no `Finished` line.
pub(super) fn missing_finished_problem(id: &str, status_lines: &[String]) -> Option<String> {
    (!status_lines.iter().any(|line| line.starts_with("Finished "))).then(|| {
        format!(
            "check-dual {id}: cargo printed no `Finished` line, so the absence of `Compiling` lines proves nothing; the step forces cargo's quiet and verbose terminal settings off, so cargo's output format may have changed"
        )
    })
}

/// The problems of a [`DualKind::Runs`] step for the standard output of its successful `cargo run`; empty when the
/// output is what the step requires.
pub(crate) fn twin_run_problems(id: &str, twin: bool, also: &[&str], stdout: &str) -> Vec<String> {
    let stdout = without_colors(stdout);
    let mentions: Vec<&str> = stdout
        .lines()
        .map(str::trim)
        .filter(|line| line.contains("CPU twin"))
        .collect();
    let mut problems = Vec::new();
    if !twin {
        if !mentions.is_empty() {
            problems.push(format!(
                "check-dual {id}: a build without --cfg gust_dual printed twin output, which only the dual build may print: {}",
                mentions.join(" | ")
            ));
        }
        return problems;
    }
    let matches: Vec<(usize, u64)> = mentions
        .iter()
        .filter_map(|line| parse_twin_match(line))
        .collect();
    match matches.as_slice() {
        [] => problems.push(format!(
            "check-dual {id}: the run printed no `CPU twin: matches (N elements, max ULP k)` line, so the twin did not run (is --cfg gust_dual reaching the example?)"
        )),
        [(0, _)] => problems.push(format!(
            "check-dual {id}: the twin matched 0 elements, which proves nothing"
        )),
        [_] => {}
        _ => problems.push(format!(
            "check-dual {id}: the run printed {} `CPU twin: matches` lines, expected exactly one",
            matches.len()
        )),
    }
    for wanted in also {
        if !mentions.iter().any(|line| line.contains(wanted)) {
            problems.push(format!(
                "check-dual {id}: no line mentioning `CPU twin` contains `{wanted}`"
            ));
        }
    }
    problems
}

/// `--check-only`, `--check-only --narrow` (either order), `--runs-only`, or no argument for the full mode.
pub(crate) fn parse_dual_args(args: &[String]) -> Result<DualMode, String> {
    let has = |flag: &str| args.iter().any(|arg| arg == flag);
    match args {
        [] => Ok(DualMode::Full),
        [flag] if flag == "--check-only" => Ok(DualMode::CheckOnly),
        [_, _] if has("--check-only") && has("--narrow") => Ok(DualMode::CheckOnlyNarrow),
        _ if has("--narrow") && !has("--check-only") => Err(
            "check-dual: `--narrow` only goes with `--check-only` (`--check-only --narrow`)".into(),
        ),
        [flag] if flag == "--runs-only" => Ok(DualMode::RunsOnly),
        [_, _] if has("--check-only") && has("--runs-only") => Err(
            "check-dual: `--check-only` and `--runs-only` exclude each other; run neither for the full mode".into(),
        ),
        _ => Err(
            "check-dual takes only `--check-only` (CPU only, what CI runs, optionally with `--narrow`) or `--runs-only` (only the example runs on the adapter)".into(),
        ),
    }
}

/// Refuses while any of [`RUSTFLAGS_VARIABLES`] is present in the environment, even with an empty value
/// (`lookup` answers `Some(..)` for a variable that is set). The error names every one that is.
pub(crate) fn refuse_preset_rustflags(
    lookup: impl Fn(&str) -> Option<OsString>,
) -> Result<(), String> {
    let set: Vec<&str> = RUSTFLAGS_VARIABLES
        .iter()
        .copied()
        .filter(|name| lookup(name).is_some())
        .collect();
    if set.is_empty() {
        return Ok(());
    }
    Err(format!(
        "check-dual refuses to run because {} {} set in the environment (an empty value counts). It delivers `--cfg gust_dual` through {DUAL_RUSTFLAGS_VARIABLE}, which takes precedence over the other rustflags sources, so flags set there would be dropped from the dual build, and a set {DUAL_RUSTFLAGS_VARIABLE} would be replaced; unset {} and run it again",
        set.join(", "),
        if set.len() == 1 { "is" } else { "are" },
        if set.len() == 1 { "it" } else { "them" },
    ))
}

/// The cargo config files that mention `rustflags`, described without machine paths: the workspace's own
/// `.cargo/config.toml`, those of its parent directories (cargo reads them all) and `config.toml` of `cargo_home`.
/// `CARGO_ENCODED_RUSTFLAGS` replaces such `build.rustflags` and `target.*.rustflags` settings, so on a machine with
/// one the dual build differs from a normal build in those flags.
pub(crate) fn rustflags_config_files(root: &Path, cargo_home: Option<&Path>) -> Vec<String> {
    let mentions = |path: &Path| {
        fs::read_to_string(path).is_ok_and(|text| text.to_ascii_lowercase().contains("rustflags"))
    };
    let mut found = Vec::new();
    for (level, directory) in root.ancestors().enumerate() {
        for name in ["config.toml", "config"] {
            if mentions(&directory.join(".cargo").join(name)) {
                let place = match level {
                    0 => "the workspace".to_owned(),
                    1 => "1 level above the workspace".to_owned(),
                    n => format!("{n} levels above the workspace"),
                };
                found.push(format!("{place}: .cargo/{name}"));
            }
        }
    }
    if let Some(home) = cargo_home {
        for name in ["config.toml", "config"] {
            if mentions(&home.join(name)) {
                found.push(format!("CARGO_HOME: {name}"));
            }
        }
    }
    found
}

/// The measurement aid `GUST_DUAL_VERBOSE=1` (exactly `1`; unset or any other value leaves everything as it was):
/// `check-dual` runs its cargo steps, but the `Runs` and `Tree` ones, with `CARGO_TERM_VERBOSE=true`, so that cargo's
/// `Dirty` lines name the reason a step rebuilds. Off by default.
pub(crate) const DUAL_VERBOSE_VARIABLE: &str = "GUST_DUAL_VERBOSE";

/// Whether [`DUAL_VERBOSE_VARIABLE`] is exactly `1`.
pub(crate) fn dual_verbose(lookup: impl Fn(&str) -> Option<OsString>) -> bool {
    lookup(DUAL_VERBOSE_VARIABLE).is_some_and(|value| value == "1")
}

/// The `CARGO_TERM_VERBOSE` value of `step`: `true` only under the verbose switch, and never for a
/// [`DualKind::Runs`] step, whose `Compiling`/`Finished` extraction ([`cargo_lines`]) stops at the first `Running ` line
/// that a verbose cargo prints for every rustc call, so it would lose the `Finished` line and refuse a good run. A
/// [`DualKind::Tree`] step builds nothing (no `Dirty` line to see) and its standard output is parsed, so it stays as it was.
fn verbose_value(step: &DualStep, verbose: bool) -> &'static str {
    if verbose && !matches!(step.kind, DualKind::Runs { .. } | DualKind::Tree) {
        "true"
    } else {
        "false"
    }
}

pub(crate) fn dual_command(root: &Path, step: &DualStep) -> Command {
    dual_command_with(root, step, false)
}

/// [`dual_command`], with cargo's verbose output when `verbose` ([`dual_verbose`]) and the step may take it.
pub(crate) fn dual_command_with(root: &Path, step: &DualStep, verbose: bool) -> Command {
    let mut command = Command::new(cargo_program());
    command
        .args(&step.args)
        .current_dir(root)
        .stdin(Stdio::null());
    // Absent, not inherited: whatever the parent has, the child starts without any rustflags variable, then gets
    // the cfg on the steps that build with it.
    for name in RUSTFLAGS_VARIABLES {
        command.env_remove(name);
    }
    // A quiet cargo prints no `Compiling` and no `Finished` line, which the `Runs` steps rely on to show a compile, and
    // a verbose one prints `Running` lines among them. The environment overrides `term.quiet` and `term.verbose` of
    // any cargo config file.
    command.env("CARGO_TERM_QUIET", "false");
    command.env("CARGO_TERM_VERBOSE", verbose_value(step, verbose));
    // The workspace builds under `dev` whatever the parent has (R4.2); a step's own environment, applied next, may
    // still choose another profile (the strict-plus-dual gate of m4.e2 does).
    set_workspace_profile(&mut command);
    for (name, value) in step.env() {
        command.env(name, value);
    }
    command
}

/// The `CARGO_TARGET_<TRIPLE>_RUSTFLAGS` variables among `names` (upper-cased and sorted): cargo config given
/// through the environment, which `CARGO_ENCODED_RUSTFLAGS` replaces like the config files.
pub(crate) fn target_rustflags_variables(names: impl Iterator<Item = OsString>) -> Vec<String> {
    let mut found: Vec<String> = names
        .filter_map(|name| name.into_string().ok())
        .map(|name| name.to_ascii_uppercase())
        .filter(|name| {
            name.len() > "CARGO_TARGET__RUSTFLAGS".len()
                && name.starts_with("CARGO_TARGET_")
                && name.ends_with("_RUSTFLAGS")
        })
        .collect();
    found.sort();
    found.dedup();
    found
}

/// The line that `check-dual` prints when it passes. The workspace clause follows the mode: the narrow form did not
/// build the workspace, and the line says so instead of claiming it.
pub(crate) fn dual_pass_summary(mode: DualMode) -> String {
    let workspace = if mode == DualMode::CheckOnlyNarrow {
        "the workspace build with --cfg gust_dual was skipped (--narrow; only tests/dual, vector-add, polynomial and tests/precompiled were built with it); "
    } else {
        "the workspace built with --cfg gust_dual; "
    };
    format!(
        "check-dual passed: tests/dual is formatted and passes clippy with -D warnings; {workspace}without it the tests/dual consumer's test (E1) and binary (E3) each failed with exactly one E0277 for the missing CPU twin of the dependency `kernel-lib`, and with it (E2) the test dispatched on `gust::cpu::CpuDevice` and passed, and a production binary with a module routed to the CPU (E4) ran on `CpuDevice` with no cfg while the unrouted source (E4-control) failed with exactly one E0277, together with the overflow-mode test of a package with its own override and the two tests that dispatch an overflowing integer kernel (the dependency's twin followed the dependency's mode, the twin of the dependent's own kernel the dependent's). Last, the precompiled fixture tests/precompiled (E5 of check-precompiled) built with the cfg under GUST_PROFILE=native, its `app` test ran the CPU twin of the fixture's own kernel against the host reference, and `cargo tree -e features` of `app` showed no slang-runtime."
    )
}

/// `cargo xtask check-dual [--check-only [--narrow] | --runs-only]`: the dual test build (`--cfg gust_dual`, D26) and
/// its cross-crate proof. `--check-only` needs cargo only (no slangc, no GPU); the full mode also runs two examples on the
/// GPU; `--runs-only` runs only those example runs (the two options exclude each other).
///
/// `--check-only --narrow` (D417, provisional, opt-in) skips step 2, the workspace build, and runs the rest. The later
/// steps use only `tests/dual` (consumer, kernel-lib), `vector-add`, `polynomial` and `tests/precompiled`, so the
/// narrow form no longer proves that every other crate and example compiles under `--cfg gust_dual`; the full gate
/// and CI keep the workspace build, which stays the default. It is for the light gate's touched-based form only
/// (D417); it does not prove that other crates, examples and test targets compile under `--cfg gust_dual`, and it is
/// no substitute for the default.
///
/// 1. `tests/dual` is formatted (`cargo fmt --check`; the root `cargo fmt --all` does not reach that workspace).
/// 2. The workspace builds with the cfg (all targets) in `<target dir>/dual`.
/// 3. The fixture, and the two examples with a dual `main`, pass clippy with `-D warnings`, with the cfg (CI's
///    clippy covers the root workspace without it).
/// 4. E1 (no cfg): `tests/dual`'s `consumer` test fails with exactly one E0277, the missing twin of the dependency.
/// 5. E2 (cfg): the same test compiles and passes, which is the proof that the cfg reached `kernel-lib`.
/// 6. E3 (no cfg): a production binary fails with exactly that one error.
/// 7. E4 (no cfg): a module routed to the CPU runs on `CpuDevice` in a production binary; unrouted it is E3's error.
/// 8. Full mode only: `cargo run -p vector-add` and `-p polynomial` with the cfg print the `CPU twin: matches` line,
///    and `-p vector-add` without it prints nothing about the twin.
pub(crate) fn check_dual(args: &[String]) -> Result<(), String> {
    let mode = parse_dual_args(args)?;
    refuse_preset_rustflags(|name| env::var_os(name))?;
    let root = workspace_root()?;
    let configs = rustflags_config_files(&root, cargo_home().as_deref());
    if !configs.is_empty() {
        println!(
            "note: {DUAL_RUSTFLAGS_VARIABLE} replaces `build.rustflags` and `target.*.rustflags` of cargo config files, and these mention rustflags ({}); the dual build here differs from a normal build in those flags",
            configs.join("; ")
        );
    }
    let verbose = dual_verbose(|name| env::var_os(name));
    if verbose {
        println!(
            "note: {DUAL_VERBOSE_VARIABLE}=1: cargo runs verbose (its Dirty lines show why a step rebuilds and its Fresh lines what did not; the captured Fail and Routed steps print only Dirty lines), except the example runs and the cargo tree step, which stay as they were; a measurement aid"
        );
    }
    let target_variables = target_rustflags_variables(env::vars_os().map(|(name, _)| name));
    if !target_variables.is_empty() {
        println!(
            "note: {DUAL_RUSTFLAGS_VARIABLE} also replaces the rustflags of {}, so the dual build differs from a normal build in those flags",
            target_variables.join(", ")
        );
    }
    // Cargo takes the directory as an argument, so a path that is not valid UTF-8 would be altered, not passed.
    let target_dir = dual_target_dir(&root);
    let target_dir = target_dir.to_str().ok_or_else(|| {
        "check-dual: the cargo target directory is not valid UTF-8; set CARGO_TARGET_DIR to a plain path".to_owned()
    })?;
    for step in dual_steps_for(mode, target_dir) {
        println!("check-dual {}: {}", step.id, step.shown());
        run_dual_step_with(&root, &step, verbose)?;
    }
    // The strict-plus-dual build of the precompiled fixture (E5 of `check-precompiled`), last: it is the only part
    // here that builds under another profile than `dev`.
    if runs_precompiled_dual(mode) {
        for step in precompiled_dual_steps(target_dir) {
            println!("check-dual {}: {}", step.id, step.shown());
            run_dual_step_with(&root, &step, verbose)?;
        }
    }
    if mode == DualMode::RunsOnly {
        println!(
            "check-dual --runs-only: with --cfg gust_dual `cargo run` of vector-add and polynomial (debug profile, on the GPU) each printed the `CPU twin: matches` line, and without it vector-add printed nothing about the twin; the other steps were skipped (run `--check-only` for them)"
        );
        return Ok(());
    }
    println!("{}", dual_pass_summary(mode));
    // `--runs-only` returned above, with its own summary.
    if mode == DualMode::CheckOnlyNarrow {
        println!(
            "check-dual --check-only --narrow: needs cargo only; no slangc and no GPU was involved, the example runs of the full mode were skipped, and the workspace build with --cfg gust_dual (step 2) was skipped too"
        );
    } else if mode == DualMode::CheckOnly {
        println!(
            "check-dual --check-only: needs cargo only; no slangc and no GPU was involved, and the example runs of the full mode were skipped"
        );
    } else {
        println!(
            "check-dual full mode: with --cfg gust_dual `cargo run` of vector-add and polynomial (debug profile, on the GPU) each printed the `CPU twin: matches` line, and without it vector-add printed nothing about the twin"
        );
    }
    Ok(())
}

/// The problems of a `Fails` step (E1 or E3) for the outcome of its cargo call: none when it failed with exactly the
/// one error of the step's expectation file. Any other kind of step has no expectation.
pub(crate) fn dual_problems(
    root: &Path,
    step: &DualStep,
    success: bool,
    stdout: &str,
    stderr: &str,
) -> Result<Vec<String>, String> {
    let DualKind::Fails {
        case,
        target,
        expected,
    } = &step.kind
    else {
        return Err(format!("check-dual {}: has no expectation file", step.id));
    };
    let id = step.id;
    let text = fs::read_to_string(root.join(DUAL_DIR).join(expected))
        .map_err(|error| format!("check-dual {id}: {DUAL_DIR}/{expected}: {error}"))?;
    let wanted = parse_expected(&text)
        .map_err(|error| format!("check-dual {id}: {DUAL_DIR}/{expected}: {error}"))?;
    Ok(judge(
        case,
        target,
        &Expectation::Fails(wanted),
        success,
        stdout,
        stderr,
    ))
}

pub(crate) fn run_dual_step(root: &Path, step: &DualStep) -> Result<(), String> {
    run_dual_step_with(root, step, false)
}

/// The `Dirty` lines of a verbose cargo's standard error (colors removed, indentation trimmed): why a unit rebuilds.
pub(crate) fn dirty_lines(stderr: &str) -> Vec<String> {
    without_colors(stderr)
        .lines()
        .map(str::trim)
        .filter(|line| line.starts_with("Dirty "))
        .map(str::to_owned)
        .collect()
}

/// The lines `step` prints for its cargo's `Dirty` lines under the switch: only the steps that capture their standard
/// error and otherwise print none of it on success (`Fails`, `Routed`) do, and only when `verbose`; the others pass the
/// whole stderr on (`Build`, `Compiles`, `Passes`) or stay quiet (`Runs`, `Tree`).
pub(crate) fn dirty_report(step: &DualStep, verbose: bool, stderr: &[u8]) -> Vec<String> {
    if !verbose || !matches!(step.kind, DualKind::Fails { .. } | DualKind::Routed { .. }) {
        return Vec::new();
    }
    dirty_lines(&String::from_utf8_lossy(stderr))
        .into_iter()
        .map(|line| format!("  check-dual {}: {line}", step.id))
        .collect()
}

/// Prints [`dirty_report`].
fn print_dirty_lines(step: &DualStep, verbose: bool, stderr: &[u8]) {
    for line in dirty_report(step, verbose, stderr) {
        println!("{line}");
    }
}

/// [`run_dual_step`]; with `verbose` ([`dual_verbose`]) every step but the `Runs` and `Tree` ones runs a verbose cargo. The
/// `Build`, `Compiles` and `Passes` steps pass cargo's whole standard error on (inherited, or printed); the steps that
/// capture it and print none of it on success (`Fails`, `Routed`) print its `Dirty` lines; `Runs` and `Tree` stay quiet.
pub(crate) fn run_dual_step_with(
    root: &Path,
    step: &DualStep,
    verbose: bool,
) -> Result<(), String> {
    let id = step.id;
    let launch = |error: io::Error| format!("check-dual {id}: could not launch cargo: {error}");
    match &step.kind {
        DualKind::Build | DualKind::Compiles => {
            let status = dual_command_with(root, step, verbose)
                .stdout(Stdio::inherit())
                .stderr(Stdio::inherit())
                .status()
                .map_err(launch)?;
            if status.success() {
                return Ok(());
            }
            let code = exit_code(status);
            if step.kind == DualKind::Compiles {
                return Err(format!(
                    "check-dual {id}: cfg did not reach `kernel-lib`, or the fixture failed to compile for another reason; see the cargo output above (the consumer's test did not compile with {DUAL_RUSTFLAGS_VARIABLE} set to `--cfg gust_dual`, cargo exit {code}). Stop: there is no fallback delivery. Run the same cargo command with {DUAL_RUSTFLAGS_VARIABLE} set and `-vv` to see the rustc flags it passed"
                ));
            }
            Err(format!("check-dual {id}: cargo failed (exit {code})"))
        }
        DualKind::Fails { .. } => {
            let output = dual_command_with(root, step, verbose)
                .output()
                .map_err(launch)?;
            print_dirty_lines(step, verbose, &output.stderr);
            let problems = dual_problems(
                root,
                step,
                output.status.success(),
                &String::from_utf8_lossy(&output.stdout),
                &String::from_utf8_lossy(&output.stderr),
            )?;
            if problems.is_empty() {
                return Ok(());
            }
            Err(format!(
                "check-dual {id} found {} problem(s):\n{}",
                problems.len(),
                problems.join("\n")
            ))
        }
        DualKind::Runs { twin, also } => {
            // Never verbose, whatever the switch ([`verbose_value`]).
            let output = dual_command_with(root, step, verbose)
                .output()
                .map_err(launch)?;
            let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
            if !output.status.success() {
                // What the example printed before it stopped, then its own panic message (an unavailable
                // adapter, a failed twin assertion), which is on stderr.
                print!("{stdout}");
                eprint!("{}", String::from_utf8_lossy(&output.stderr));
                return Err(format!(
                    "check-dual {id}: cargo run failed (exit {}); the example needs a Vulkan adapter and its own assertions must hold",
                    exit_code(output.status)
                ));
            }
            // A compile here, under the adapter's lock, would be invisible otherwise: print cargo's `Compiling` lines,
            // and its `Finished` line to show that cargo ran.
            let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
            let status_lines = run_status_lines(&stderr);
            for line in &status_lines {
                println!("  {line}");
            }
            if let Some(problem) = missing_finished_problem(id, &status_lines) {
                eprint!("{stderr}");
                return Err(problem);
            }
            // The whole output of an example is long (the generated Slang); the lines about the twin are the point.
            for line in without_colors(&stdout)
                .lines()
                .filter(|line| line.contains("CPU twin"))
            {
                println!("  {line}");
            }
            let problems = twin_run_problems(id, *twin, also, &stdout);
            if problems.is_empty() {
                return Ok(());
            }
            Err(problems.join("\n"))
        }
        DualKind::Routed { line, .. } => {
            let output = dual_command_with(root, step, verbose)
                .output()
                .map_err(launch)?;
            print_dirty_lines(step, verbose, &output.stderr);
            let problems = routed_run_problems(
                id,
                line,
                output.status.success(),
                &String::from_utf8_lossy(&output.stdout),
                &String::from_utf8_lossy(&output.stderr),
            );
            if problems.is_empty() {
                return Ok(());
            }
            Err(problems.join("\n"))
        }
        DualKind::Tree => {
            // Never verbose ([`verbose_value`]).
            let output = dual_command_with(root, step, verbose)
                .output()
                .map_err(launch)?;
            if !output.status.success() {
                return Err(format!(
                    "check-dual {id}: cargo failed (exit {}):\n{}{}",
                    exit_code(output.status),
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                ));
            }
            let tree = String::from_utf8_lossy(&output.stdout).into_owned();
            let problems = crate::precompiled::tree_problems(&tree);
            if problems.is_empty() {
                return Ok(());
            }
            Err(format!(
                "check-dual {id}: cargo tree -e features -p app: {}",
                problems.join("; ")
            ))
        }
        DualKind::Passes { tests } => {
            let output = dual_command_with(root, step, verbose)
                .output()
                .map_err(launch)?;
            let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
            print!("{stdout}");
            eprint!("{}", String::from_utf8_lossy(&output.stderr));
            if !output.status.success() {
                return Err(format!(
                    "check-dual {id}: cargo failed (exit {})",
                    exit_code(output.status)
                ));
            }
            let missing = tests_not_ok(&stdout, tests);
            if missing.is_empty() {
                return Ok(());
            }
            Err(format!(
                "check-dual {id}: cargo succeeded but did not report these tests as ok: {}",
                missing.join(", ")
            ))
        }
    }
}
