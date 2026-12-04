use std::{
    ffi::{OsStr, OsString},
    io::{self, BufRead, BufReader, Write},
    path::Path,
    process::{Command, Output, Stdio},
    sync::Once,
    time::{Duration, Instant},
};

use crate::{
    precompiled::{StripReport, child_environment, directory_has_slang_tool},
    test_exact::parse_result_line,
};

/// The variable that selects the profile `gust` is built under (D44, plan M4 R4.2).
pub(crate) const PROFILE_VARIABLE: &str = "GUST_PROFILE";

/// The profile the repository's own workspace builds under. The examples and the tests depend on the
/// `slang-runtime` feature, which a strict profile (`native`, `web`) refuses by design, and the workspace is not a
/// release artefact. So every cargo child of a workspace command gets this value, whatever the parent has.
pub(crate) const WORKSPACE_PROFILE: &str = "dev";

/// The exit code of a child for a message: its number, or `?` when it ended without one (a signal).
pub(crate) fn exit_code(status: std::process::ExitStatus) -> String {
    status
        .code()
        .map_or_else(|| "?".to_owned(), |code| code.to_string())
}

/// What is printed when the parent environment has a `GUST_PROFILE` other than [`WORKSPACE_PROFILE`]; `None` when
/// there is nothing to say. A preset strict value is overridden, not refused: unlike a preset rustflags variable it
/// cannot corrupt a measurement, so the override is only logged.
pub(crate) fn profile_override_note(preset: Option<&OsStr>) -> Option<String> {
    let preset = preset?;
    (preset != WORKSPACE_PROFILE).then(|| {
        format!(
            "xtask: {PROFILE_VARIABLE}={} is set in the environment; workspace builds run under {PROFILE_VARIABLE}={WORKSPACE_PROFILE} instead",
            preset.to_string_lossy()
        )
    })
}

/// The variable that names the native reflection helper (`gust::toolchain::HELPER_VARIABLE`, D109).
pub(crate) const HELPER_VARIABLE: &str = "GUST_SLANG_REFLECT";

/// The helper that `cargo xtask build-slang-reflect` writes by default:
/// `<root>/target/slang-reflect/gust-slang-reflect`.
pub(crate) fn repository_helper(root: &Path) -> std::path::PathBuf {
    root.join("target").join("slang-reflect").join(format!(
        "gust-slang-reflect{}",
        std::env::consts::EXE_SUFFIX
    ))
}

/// The value xtask exports as `GUST_SLANG_REFLECT` to its cargo children: the repository's own helper
/// ([`repository_helper`] of `root`) when the parent environment does not name one (`preset` is `None`) and that file
/// exists. A named helper, even a wrong one, is the parent's decision and is passed on untouched, and with no helper
/// built there is nothing to export (the children then follow `gust::toolchain`'s rules).
pub(crate) fn helper_export(preset: Option<&OsStr>, root: &Path) -> Option<std::path::PathBuf> {
    if preset.is_some() {
        return None;
    }
    let helper = repository_helper(root);
    helper.is_file().then_some(helper)
}

/// Gives `command`, a cargo child that builds workspace crates, `GUST_PROFILE=dev` and, when the repository's
/// reflection helper exists and the parent names none, `GUST_SLANG_REFLECT` ([`helper_export`]); logs once per process
/// when the profile overrides a different value of the parent.
pub(crate) fn set_workspace_profile(command: &mut Command) -> &mut Command {
    static NOTED: Once = Once::new();
    NOTED.call_once(|| {
        let preset = std::env::var_os(PROFILE_VARIABLE);
        if let Some(note) = profile_override_note(preset.as_deref()) {
            eprintln!("{note}");
        }
    });
    if let Ok(root) = crate::workspace::workspace_root()
        && let Some(helper) = helper_export(std::env::var_os(HELPER_VARIABLE).as_deref(), &root)
    {
        command.env(HELPER_VARIABLE, helper);
    }
    command.env(PROFILE_VARIABLE, WORKSPACE_PROFILE)
}

/// `Command::new(program)`, with [`set_workspace_profile`] applied when the program is cargo (by file stem, so a
/// full path from `$CARGO` counts). Any other program, such as `git` or `slangc`, is left alone.
pub(crate) fn workspace_command(program: impl AsRef<OsStr>) -> Command {
    let program = program.as_ref();
    let mut command = Command::new(program);
    if Path::new(program)
        .file_stem()
        .is_some_and(|stem| stem == "cargo")
    {
        set_workspace_profile(&mut command);
    }
    command
}

/// Runs `command` to completion and captures its output. When it cannot be started the error is
/// `could not launch {program}: {error}`, where `program` is the name shown (not always the command's own program).
pub(crate) fn run_capture(command: &mut Command, program: &str) -> Result<Output, String> {
    command
        .output()
        .map_err(|error| format!("could not launch {program}: {error}"))
}

/// [`run_capture`] for a step of a named check: the error is `{context}: could not launch {program}: {error}`, where
/// `context` is the check (and step) that failed, such as `check-precompiled E2`.
pub(crate) fn run_capture_in(
    command: &mut Command,
    context: &str,
    program: &str,
) -> Result<Output, String> {
    run_capture(command, program).map_err(|error| format!("{context}: {error}"))
}

/// The line printed after each step of a run (`run_checked`, and each example main of `check-artifacts`): how long it took.
/// It starts with [`STEP_TIME_PREFIX`], so a comparison of two logs can leave the timings out.
pub(crate) fn step_time_line(elapsed: Duration, program: &str, arguments: &str) -> String {
    format!(
        "{STEP_TIME_PREFIX}{:.1} s: {program} {arguments}",
        elapsed.as_secs_f64()
    )
}

/// What every line of [`step_time_line`] starts with.
pub(crate) const STEP_TIME_PREFIX: &str = "step time ";

pub(crate) struct CheckRecord {
    pub(crate) program: String,
    pub(crate) arguments: Vec<String>,
    pub(crate) exit_code: Option<i32>,
    pub(crate) stdout: String,
    pub(crate) stderr: String,
}

pub(crate) fn run_checked(
    root: &Path,
    checks: &mut Vec<CheckRecord>,
    program: &str,
    args: &[&str],
) -> Result<(), String> {
    let started = Instant::now();
    let output = run_capture(
        workspace_command(program).args(args).current_dir(root),
        program,
    )?;
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    print!("{stdout}");
    eprint!("{stderr}");
    println!(
        "{}",
        step_time_line(started.elapsed(), program, &args.join(" "))
    );
    let exit_code = output.status.code();
    checks.push(CheckRecord {
        program: program.to_owned(),
        arguments: args.iter().map(|arg| (*arg).to_owned()).collect(),
        exit_code,
        stdout,
        stderr,
    });
    if output.status.success() {
        Ok(())
    } else {
        Err(format!(
            "{} {} failed (exit {})",
            program,
            args.join(" "),
            exit_code.unwrap_or(-1)
        ))
    }
}

pub(crate) fn run_checked_owned(
    root: &Path,
    checks: &mut Vec<CheckRecord>,
    program: &str,
    args: &[String],
) -> Result<(), String> {
    let borrowed = args.iter().map(String::as_str).collect::<Vec<_>>();
    run_checked(root, checks, program, &borrowed)
}

pub(crate) fn run_direct(root: &Path, program: &str, args: &[&str]) -> Result<(), String> {
    run_direct_args(
        root,
        program,
        &args.iter().map(|arg| (*arg).to_owned()).collect::<Vec<_>>(),
    )
}

pub(crate) fn run_direct_args(root: &Path, program: &str, args: &[String]) -> Result<(), String> {
    let status = workspace_command(program)
        .args(args)
        .current_dir(root)
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .map_err(|error| format!("could not launch {program}: {error}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!(
            "{} {} failed (exit {})",
            program,
            args.join(" "),
            status.code().unwrap_or(-1)
        ))
    }
}

pub(crate) fn print_command(root: &Path, program: &str, args: &[&str]) -> Result<(), String> {
    let output = run_capture(Command::new(program).args(args).current_dir(root), program)?;
    print!("{}", String::from_utf8_lossy(&output.stdout));
    eprint!("{}", String::from_utf8_lossy(&output.stderr));
    if output.status.success() {
        Ok(())
    } else {
        Err(format!(
            "{} {} failed (exit {})",
            program,
            args.join(" "),
            output.status.code().unwrap_or(-1)
        ))
    }
}

pub(crate) fn require_command(program: &str) -> Result<(), String> {
    if command_exists(program) {
        Ok(())
    } else {
        Err(format!(
            "required command `{program}` was not found on PATH"
        ))
    }
}

pub(crate) fn command_exists(program: &str) -> bool {
    Command::new(program)
        .arg(if cfg!(windows) { "/?" } else { "--version" })
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok()
}

/// `$CARGO` when set (it is under `cargo xtask`), else `cargo`.
pub(crate) fn cargo_program() -> OsString {
    std::env::var_os("CARGO").unwrap_or_else(|| OsString::from("cargo"))
}

/// Whether the shell of the platform finds `slangc` with the `PATH` of `environment`: `Ok(())` when it does not, an
/// error when it does or when the lookup itself fails. The lookup is `where slangc` under `cmd` on Windows and
/// `command -v slangc` under `/bin/sh` elsewhere. It runs through a shell because `Command::new("slangc")` is no test:
/// on Windows std falls back to the parent's `PATH` after the one it was given, so it would find the tool that the
/// stripping removed from the child. The shell is named by an absolute path on Unix: the probe runs under
/// `env_clear`, so a bare `sh` would be looked up in the stripped `PATH` (without one, libc falls back to a default
/// search path), which makes the lookup of the shell depend on the very variable under test; a program name that
/// contains `/` is never searched for.
pub(crate) fn slangc_cannot_be_found(environment: &[(OsString, OsString)]) -> Result<(), String> {
    let mut probe = if cfg!(windows) {
        let mut probe = Command::new("cmd");
        probe.args(["/d", "/c", "where", "slangc"]);
        probe
    } else {
        let mut probe = Command::new("/bin/sh");
        probe.args(["-c", "command -v slangc"]);
        probe
    };
    probe
        .env_clear()
        .envs(environment.iter().map(|(name, value)| (name, value)))
        .stdin(Stdio::null());
    let output = probe
        .output()
        .map_err(|error| format!("could not run the lookup of `slangc`: {error}"))?;
    let code = output.status.code();
    // `where` answers 1 when it finds nothing and 2 for an error; `command -v` answers non-zero when it finds nothing.
    let absent = if cfg!(windows) {
        code == Some(1)
    } else {
        !output.status.success()
    };
    if absent {
        return Ok(());
    }
    if output.status.success() {
        return Err(format!(
            "`slangc` is found with the stripped environment: {}",
            String::from_utf8_lossy(&output.stdout).trim()
        ));
    }
    Err(format!(
        "the lookup of `slangc` failed (exit {}): {}",
        exit_code(output.status),
        String::from_utf8_lossy(&output.stderr).trim()
    ))
}

/// Prints the outcome of an in-process check and records it like a command run, so lint-style
/// checks appear in `.ai/VALIDATION.json` beside the cargo steps. `Ok` carries the summary,
/// `Err` one line per problem; the returned error is a one-line count.
pub(crate) fn report_check(
    checks: &mut Vec<CheckRecord>,
    subcommand: &str,
    outcome: Result<String, Vec<String>>,
) -> Result<(), String> {
    let (stdout, stderr, exit_code, result) = match outcome {
        Ok(summary) => (summary, String::new(), 0, Ok(())),
        Err(problems) => {
            let message = format!("{subcommand} found {} problem(s)", problems.len());
            (String::new(), problems.join("\n"), 1, Err(message))
        }
    };
    print!("{stdout}");
    if !stderr.is_empty() {
        eprintln!("{stderr}");
    }
    checks.push(CheckRecord {
        program: "cargo".to_owned(),
        arguments: vec!["xtask".to_owned(), subcommand.to_owned()],
        exit_code: Some(exit_code),
        stdout,
        stderr,
    });
    result
}

/// The totals of every libtest `test result:` line of one `cargo test` call: each test binary
/// (lib, bin, integration target) and the doc-tests print one line, and this sums them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TestTotals {
    pub(crate) passed: u64,
    pub(crate) failed: u64,
    pub(crate) ignored: u64,
    /// How many `test result:` lines were read.
    pub(crate) summaries: u64,
}

/// `text` without ANSI colour sequences (`ESC [ ... m`), which libtest prints around `ok` when colour is forced
/// (`CARGO_TERM_COLOR=always`, as CI sets it).
pub(crate) fn without_colors(text: &str) -> String {
    let mut plain = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' && chars.peek() == Some(&'[') {
            for skipped in chars.by_ref() {
                if skipped.is_ascii_alphabetic() {
                    break;
                }
            }
        } else {
            plain.push(c);
        }
    }
    plain
}

/// Sums the `test result: ok. N passed; M failed; K ignored; ...` lines of `output`. A
/// `test result:` line that cannot be read counts as nothing, so it can only make a gate stricter.
pub(crate) fn sum_test_results(output: &str) -> TestTotals {
    let mut totals = TestTotals::default();
    for line in without_colors(output).lines() {
        if let Some(counts) = parse_result_line(line) {
            totals.passed += u64::from(counts.passed);
            // A line that is not `ok` counts as a failure even when it names none.
            totals.failed += u64::from(counts.failed).max(u64::from(!counts.ok));
            totals.ignored += u64::from(counts.ignored);
            totals.summaries += 1;
        }
    }
    totals
}

/// Whether the cargo test arguments run the ignored tests as well (`-- --include-ignored`).
fn includes_ignored(args: &[String]) -> bool {
    args.iter().any(|arg| arg == "--include-ignored")
}

/// Fails when a `cargo test` call, which exits 0 with no test at all, ran nothing: the sum of its
/// passed tests must be above zero and nothing may have failed. A call with `--include-ignored`
/// must also report no ignored test (every ignored test ran, so an `ignored` count means the
/// harness did not run it).
pub(crate) fn require_tests_ran(args: &[String], totals: &TestTotals) -> Result<(), String> {
    let call = format!("cargo {}", args.join(" "));
    if totals.failed > 0 {
        return Err(format!("{call}: {} test(s) failed", totals.failed));
    }
    if totals.passed == 0 {
        return Err(format!(
            "{call}: ran 0 tests ({} test result line(s) read, none with a passed test); a gate that runs no test proves nothing, so a filter or an attribute that matches nothing fails",
            totals.summaries
        ));
    }
    if includes_ignored(args) && totals.ignored > 0 {
        return Err(format!(
            "{call}: {} test(s) reported ignored although --include-ignored was given",
            totals.ignored
        ));
    }
    Ok(())
}

/// Runs `cargo <args>` (a `cargo test` call) like [`run_direct_args`], streaming its output to the
/// console as it arrives, then requires that tests really ran ([`require_tests_ran`]).
pub(crate) fn run_cargo_test_counted(root: &Path, args: &[String]) -> Result<TestTotals, String> {
    run_cargo_test_captured(root, args).map(|(totals, _)| totals)
}

/// [`run_cargo_test_counted`], also returning the captured standard output, for a caller that requires named tests
/// to be reported `ok` ([`crate::checks::tests_not_ok`]).
pub(crate) fn run_cargo_test_captured(
    root: &Path,
    args: &[String],
) -> Result<(TestTotals, String), String> {
    run_cargo_test_captured_under(root, args, None)
}

/// The cargo child of [`run_cargo_test_captured_under`], before its arguments: a [`workspace_command`] whose
/// `GUST_PROFILE` is replaced by `profile` when it is `Some`. `None` keeps the [`WORKSPACE_PROFILE`] that every
/// workspace cargo child gets; the profile is set after [`workspace_command`], so it wins. A function of its own so that
/// a unit test can read the environment the child will get (the tests of a gust-wgpu target pass under any profile, so
/// their result alone does not show that the profile reached the build).
pub(crate) fn cargo_test_command(profile: Option<&str>) -> Command {
    let mut command = workspace_command("cargo");
    if let Some(profile) = profile {
        command.env(PROFILE_VARIABLE, profile);
    }
    command
}

/// [`run_cargo_test_captured_under`] with more variables set on the child (m14.g3b: the Gpu suite's `GUST_DEBUG=1`
/// run of the `debug_assert` test file).
pub(crate) fn run_cargo_test_captured_env(
    root: &Path,
    args: &[String],
    env: &[(&str, &str)],
) -> Result<(TestTotals, String), String> {
    let mut command = cargo_test_command(None);
    for (name, value) in env {
        command.env(name, value);
    }
    run_cargo_test_command(command, root, args)
}

/// [`run_cargo_test_captured`] with the `GUST_PROFILE` of the child replaced by `profile` when it is `Some` (m8.w2:
/// `cargo xtask test --suite Gpu --profile dev+subgroups --test <target>`); see [`cargo_test_command`].
pub(crate) fn run_cargo_test_captured_under(
    root: &Path,
    args: &[String],
    profile: Option<&str>,
) -> Result<(TestTotals, String), String> {
    run_cargo_test_command(cargo_test_command(profile), root, args)
}

/// What a child changes in the parent's environment to see what the helper-less, GPU-less runner of the CI job `unit`
/// sees: no variable that names Slang, a reflection helper that is a path that does not exist (not an unset variable:
/// the lookup would then fall back to a helper built in the checkout, which a checkout may have and CI
/// has not), no `PATH` folder that holds a Slang tool, a `GUST_SLANG_HOME` that names an empty directory (the default
/// cache is not consulted), and, with `hide_vulkan`, the Vulkan loader pointed at no driver. `GUST_PROFILE`, the
/// rustflags variables and the rest are left alone, so the build is the workspace's own (the strict profile of the
/// precompiled consumer would refuse `slang-runtime`).
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ToolFreeEnvironment {
    /// The variables the child does not get.
    pub(crate) unset: Vec<OsString>,
    /// The variables the child gets with these values (`PATH` without its Slang folders, the empty Slang home, the
    /// missing Vulkan driver files). Applied after `unset`.
    pub(crate) set: Vec<(OsString, OsString)>,
    /// How many `PATH` folders were dropped.
    pub(crate) dropped_folders: usize,
}

/// [`ToolFreeEnvironment`] of `parent`, from the stripping that `check-precompiled` E1 does ([`child_environment`]):
/// its report names the variables and the folders to take out. `home` is the empty directory for `GUST_SLANG_HOME`.
pub(crate) fn tool_free_environment(
    parent: &[(OsString, OsString)],
    has_tool: &dyn Fn(&Path) -> bool,
    home: &Path,
    hide_vulkan: bool,
) -> ToolFreeEnvironment {
    let mut report = StripReport::default();
    let stripped = child_environment(parent, has_tool, &mut report);
    // The helper variable is set below to a missing path: `gust::toolchain::helper_path_in` returns an explicit path as
    // `GUST_SLANG_HOME` is set below too, to the empty home.
    // given, while an unset variable falls back to the checkout's own helper (`checkout_helper`). `workspace_command`
    // exports the repository's helper when the parent names none, so the variable is set whether or not the parent
    // has it.
    let mut unset: Vec<OsString> = report
        .variables
        .iter()
        .filter(|name| {
            !name.eq_ignore_ascii_case(HELPER_VARIABLE)
                && !name.eq_ignore_ascii_case("GUST_SLANG_HOME")
        })
        .map(OsString::from)
        .collect();
    let mut set: Vec<(OsString, OsString)> = stripped
        .into_iter()
        .filter(|(name, _)| name.eq_ignore_ascii_case("PATH"))
        .collect();
    set.push((
        OsString::from("GUST_SLANG_HOME"),
        home.as_os_str().to_owned(),
    ));
    set.push((
        OsString::from(HELPER_VARIABLE),
        home.join("no-helper")
            .join("gust-slang-reflect")
            .into_os_string(),
    ));
    if hide_vulkan {
        let nowhere = home.join("no-vulkan-driver").into_os_string();
        for name in ["VK_DRIVER_FILES", "VK_ICD_FILENAMES"] {
            set.push((OsString::from(name), nowhere.clone()));
        }
        // The loader adds these drivers even when the variables above name none.
        unset.push(OsString::from("VK_ADD_DRIVER_FILES"));
    }
    ToolFreeEnvironment {
        unset,
        set,
        dropped_folders: report.directories.len(),
    }
}

impl ToolFreeEnvironment {
    pub(crate) fn apply(&self, command: &mut Command) {
        for name in &self.unset {
            command.env_remove(name);
        }
        for (name, value) in &self.set {
            command.env(name, value);
        }
    }
}

/// The cargo child of [`run_counted_tool_free`]: [`cargo_test_command`] with the environment changes of
/// [`tool_free_environment`] for `parent` applied, and those changes. A function of its own so that a unit test can
/// read the environment the child will get (that the step applies the stripping at all is what it pins).
pub(crate) fn tool_free_command(
    parent: &[(OsString, OsString)],
    home: &Path,
    hide_vulkan: bool,
) -> (Command, ToolFreeEnvironment) {
    let environment = tool_free_environment(parent, &directory_has_slang_tool, home, hide_vulkan);
    let mut command = cargo_test_command(None);
    environment.apply(&mut command);
    (command, environment)
}

/// [`run_counted`] in the tool-free environment of [`tool_free_environment`] (m14.s9): the doc-test steps that the
/// `unit` CI job runs without Slang and without a GPU driver behave the same on a machine that has both. The empty
/// Slang home is a fresh directory of the temporary folder, removed afterwards.
pub(crate) fn run_counted_tool_free(
    root: &Path,
    args: &[&str],
    hide_vulkan: bool,
) -> Result<TestTotals, String> {
    let home =
        std::env::temp_dir().join(format!("gust-tool-free-slang-home-{}", std::process::id()));
    match std::fs::remove_dir_all(&home) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => {
            return Err(format!("cannot clear {}: {error}", home.display()));
        }
        _ => {}
    }
    std::fs::create_dir_all(&home)
        .map_err(|error| format!("cannot create {}: {error}", home.display()))?;
    let parent: Vec<(OsString, OsString)> = std::env::vars_os().collect();
    let (command, environment) = tool_free_command(&parent, &home, hide_vulkan);
    println!(
        "   tool-free environment: {} variable(s) unset ({}), {} PATH folder(s) with a Slang tool dropped, \
         GUST_SLANG_HOME is set to an empty directory, GUST_SLANG_REFLECT to a file that does not exist{}",
        environment.unset.len(),
        environment
            .unset
            .iter()
            .map(|name| name.to_string_lossy())
            .collect::<Vec<_>>()
            .join(", "),
        environment.dropped_folders,
        if hide_vulkan {
            ", the Vulkan loader finds no driver"
        } else {
            ""
        }
    );
    let args: Vec<String> = args.iter().map(|arg| (*arg).to_owned()).collect();
    let outcome = run_cargo_test_command(command, root, &args).map(|(totals, _)| totals);
    // Best effort: a leftover empty folder of the temporary directory is harmless.
    let _ = std::fs::remove_dir_all(&home);
    outcome
}

/// Runs `command` (a cargo child) with `args` in `root`, streaming and capturing its output as
/// [`run_cargo_test_captured_under`] does.
fn run_cargo_test_command(
    mut command: Command,
    root: &Path,
    args: &[String],
) -> Result<(TestTotals, String), String> {
    let mut child = command
        .args(args)
        .current_dir(root)
        .stdin(Stdio::inherit())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|error| format!("could not launch cargo: {error}"))?;
    let stdout = child
        .stdout
        .take()
        .ok_or("could not capture the cargo test output")?;
    let mut reader = BufReader::new(stdout);
    let mut captured = Vec::new();
    let mut line = Vec::new();
    let mut read_error = None;
    loop {
        line.clear();
        match reader.read_until(b'\n', &mut line) {
            Ok(0) => break,
            Ok(_) => {
                // Echoing is best effort; the captured copy is what the guard reads.
                let _ = io::stdout().write_all(&line);
                captured.extend_from_slice(&line);
            }
            Err(error) => {
                read_error = Some(error);
                break;
            }
        }
    }
    if let Some(error) = read_error {
        let _ = child.kill();
        let _ = child.wait();
        return Err(format!("could not read the cargo test output: {error}"));
    }
    let status = child
        .wait()
        .map_err(|error| format!("could not wait for cargo: {error}"))?;
    if !status.success() {
        return Err(format!(
            "cargo {} failed (exit {})",
            args.join(" "),
            status.code().unwrap_or(-1)
        ));
    }
    let stdout = String::from_utf8_lossy(&captured).into_owned();
    let totals = sum_test_results(&stdout);
    require_tests_ran(args, &totals)?;
    Ok((totals, stdout))
}

/// [`run_cargo_test_counted`] for a borrowed argument list.
pub(crate) fn run_counted(root: &Path, args: &[&str]) -> Result<TestTotals, String> {
    run_cargo_test_counted(
        root,
        &args.iter().map(|arg| (*arg).to_owned()).collect::<Vec<_>>(),
    )
}

/// [`run_cargo_test_captured`] for a borrowed argument list.
pub(crate) fn run_counted_captured(
    root: &Path,
    args: &[&str],
) -> Result<(TestTotals, String), String> {
    run_cargo_test_captured(
        root,
        &args.iter().map(|arg| (*arg).to_owned()).collect::<Vec<_>>(),
    )
}

#[cfg(test)]
#[path = "tests/test_counts.rs"]
mod test_counts_tests;

#[cfg(test)]
#[path = "tests/tool_free.rs"]
mod tool_free_tests;

#[cfg(test)]
#[path = "tests/workspace_profile.rs"]
mod workspace_profile_tests;

#[cfg(test)]
mod cargo_test_command_tests {
    use std::{
        ffi::{OsStr, OsString},
        process::Command,
    };

    use super::{PROFILE_VARIABLE, cargo_test_command, workspace_command};

    /// What `command` sets `GUST_PROFILE` to in its child, read from the command itself; `None` when it leaves it alone.
    fn profile_of(command: &Command) -> Option<OsString> {
        command
            .get_envs()
            .find(|(name, _)| *name == OsStr::new(PROFILE_VARIABLE))
            .and_then(|(_, value)| value.map(ToOwned::to_owned))
    }

    #[test]
    fn the_profile_of_a_profile_run_reaches_its_one_cargo_child() {
        // The profile wins over the `dev` that every workspace cargo child is given first.
        let command = cargo_test_command(Some("dev+subgroups"));
        assert_eq!(profile_of(&command), Some(OsString::from("dev+subgroups")));
        assert_eq!(
            command
                .get_envs()
                .filter(|(name, _)| *name == OsStr::new(PROFILE_VARIABLE))
                .count(),
            1,
            "one value, not two"
        );
        assert_eq!(command.get_program(), OsStr::new("cargo"));
    }

    #[test]
    fn a_run_without_a_profile_and_every_other_child_keep_dev() {
        assert_eq!(
            profile_of(&cargo_test_command(None)),
            Some(OsString::from("dev"))
        );
        assert_eq!(
            profile_of(&workspace_command("cargo")),
            Some(OsString::from("dev"))
        );
    }
}

#[cfg(test)]
mod run_capture_tests {
    use std::process::Command;

    use super::{run_capture, run_capture_in};

    const MISSING: &str = "gust-xtask-no-such-program";

    #[test]
    fn a_program_that_cannot_start_is_named_in_the_launch_error() {
        let error = run_capture(&mut Command::new(MISSING), "cargo tree").unwrap_err();
        assert!(
            error.starts_with("could not launch cargo tree: "),
            "{error}"
        );
    }

    #[test]
    fn the_context_of_a_step_leads_the_launch_error() {
        let plain = run_capture(&mut Command::new(MISSING), "cargo").unwrap_err();
        let error = run_capture_in(&mut Command::new(MISSING), "check-precompiled E2", "cargo")
            .unwrap_err();
        assert_eq!(error, format!("check-precompiled E2: {plain}"));
        assert!(
            error.starts_with("check-precompiled E2: could not launch cargo: "),
            "{error}"
        );
    }
}

#[cfg(test)]
mod helper_export_tests {
    use std::{ffi::OsStr, fs};

    use super::{helper_export, repository_helper};

    fn scratch(name: &str) -> std::path::PathBuf {
        let root =
            std::env::temp_dir().join(format!("gust-xtask-helper-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        root
    }

    #[test]
    fn the_repository_helper_is_exported_only_when_it_exists_and_the_parent_names_none() {
        let root = scratch("export");
        // Nothing built: nothing to export.
        assert_eq!(helper_export(None, &root), None);
        let helper = repository_helper(&root);
        fs::create_dir_all(helper.parent().unwrap()).unwrap();
        fs::write(&helper, "x").unwrap();
        assert_eq!(helper_export(None, &root), Some(helper.clone()));
        // The path is `<root>/target/slang-reflect/gust-slang-reflect` with the platform's suffix.
        assert_eq!(
            helper,
            root.join("target").join("slang-reflect").join(format!(
                "gust-slang-reflect{}",
                std::env::consts::EXE_SUFFIX
            ))
        );
        // A helper the parent names, even an empty or missing one, is the parent's decision.
        for preset in ["", "elsewhere"] {
            assert_eq!(
                helper_export(Some(OsStr::new(preset)), &root),
                None,
                "{preset:?}"
            );
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_directory_with_the_helper_name_is_not_a_helper() {
        let root = scratch("directory");
        fs::create_dir_all(repository_helper(&root)).unwrap();
        assert_eq!(helper_export(None, &root), None);
        let _ = fs::remove_dir_all(&root);
    }
}
