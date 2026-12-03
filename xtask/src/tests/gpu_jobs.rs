//! The parallel run of the Gpu suite's `gust-compute-wgpu` call (m14.s8g): the pure parts. No adapter is opened.

use super::{
    End, GPU_PARALLEL, JOB_TIME_LIMIT, Job, JobOutput, Process, ROUTE_PARALLEL, block, call_from,
    is_package_variable, job_command, judge, library_path, package_of, plan_jobs, refuse_call,
    run_in_order, start_order, supervise, test_executables,
};
use crate::{process::sum_test_results, verify::GPU_SUITE_CALL};
use std::path::Path;

/// One line of `cargo ... --message-format=json` for a `compiler-artifact`.
fn artifact(
    manifest: &str,
    kind: &str,
    name: &str,
    source: &str,
    executable: Option<&str>,
    test: bool,
) -> String {
    let executable = executable.map_or("null".to_owned(), |path| format!("\"{path}\""));
    format!(
        "{{\"reason\":\"compiler-artifact\",\"package_id\":\"x\",\"manifest_path\":\"{manifest}\",\"target\":{{\"kind\":[\"{kind}\"],\"name\":\"{name}\",\"src_path\":\"{source}\"}},\"profile\":{{\"opt_level\":\"0\",\"test\":{test}}},\"executable\":{executable},\"fresh\":true}}"
    )
}

const PACKAGE_DIR: &str = "C:/work/crates/wgpu";
const PACKAGE_MANIFEST: &str = "C:/work/crates/wgpu/Cargo.toml";

fn cargo_output() -> String {
    [
        // Cargo's order of completion is not its run order; the library's own build is not a test build.
        artifact(
            PACKAGE_MANIFEST,
            "test",
            "zeta",
            "C:/work/crates/wgpu/tests/zeta.rs",
            Some("C:/work/target/debug/deps/zeta-1.exe"),
            true,
        ),
        artifact(
            PACKAGE_MANIFEST,
            "lib",
            "gust_wgpu",
            "C:/work/crates/wgpu/src/lib.rs",
            None,
            false,
        ),
        artifact(
            PACKAGE_MANIFEST,
            "test",
            "alpha",
            "C:/work/crates/wgpu/tests/alpha.rs",
            Some("C:/work/target/debug/deps/alpha-2.exe"),
            true,
        ),
        // Another package's test build, a build script and a non-JSON line are not ours.
        artifact(
            "C:/work/crates/other/Cargo.toml",
            "test",
            "beta",
            "C:/work/crates/other/tests/beta.rs",
            Some("C:/work/target/debug/deps/beta-3.exe"),
            true,
        ),
        artifact(
            PACKAGE_MANIFEST,
            "custom-build",
            "build-script-build",
            "C:/work/crates/wgpu/build.rs",
            Some("C:/work/target/debug/build/b.exe"),
            false,
        ),
        "   Finished `test` profile [unoptimized + debuginfo] target(s) in 0.1s".to_owned(),
        "{\"reason\":\"build-finished\",\"success\":true}".to_owned(),
        artifact(
            PACKAGE_MANIFEST,
            "lib",
            "gust_wgpu",
            "C:/work/crates/wgpu/src/lib.rs",
            Some("C:/work/target/debug/deps/gust_wgpu-4.exe"),
            true,
        ),
        // The same executable named twice counts once.
        artifact(
            PACKAGE_MANIFEST,
            "test",
            "alpha",
            "C:/work/crates/wgpu/tests/alpha.rs",
            Some("C:/work/target/debug/deps/alpha-2.exe"),
            true,
        ),
    ]
    .join("\n")
}

/// The executables are those of the package's test builds, once each, in cargo's order: the unit tests, then the
/// integration targets by name; the doc tests are the last job. A header names the source like cargo's `Running` line.
#[test]
fn the_test_executables_are_read_from_cargos_json_in_cargos_order() {
    let found = test_executables(&cargo_output(), Path::new(PACKAGE_DIR)).unwrap();
    let names: Vec<&str> = found
        .iter()
        .map(|executable| executable.name.as_str())
        .collect();
    assert_eq!(names, ["gust_wgpu", "alpha", "zeta"]);
    assert_eq!(
        found[0].header,
        "     Running unittests src/lib.rs (C:/work/target/debug/deps/gust_wgpu-4.exe)"
    );
    assert_eq!(
        found[1].header,
        "     Running tests/alpha.rs (C:/work/target/debug/deps/alpha-2.exe)"
    );
    assert_eq!(
        found[2].path,
        Path::new("C:/work/target/debug/deps/zeta-1.exe")
    );
    let jobs = plan_jobs(found);
    assert_eq!(jobs.len(), 4);
    assert_eq!(jobs[3], Job::Doc);
    assert_eq!(jobs[3].header(), "   Doc-tests gust_wgpu");
    // No executable at all is an error, so a changed format cannot make the suite a run of nothing.
    let error = test_executables(
        "{\"reason\":\"build-finished\"}\nnot json",
        Path::new(PACKAGE_DIR),
    )
    .unwrap_err();
    assert!(error.contains("no test executable"), "{error}");
    let error = test_executables(&cargo_output(), Path::new("C:/elsewhere")).unwrap_err();
    assert!(error.contains("no test executable"), "{error}");
}

const METADATA: &str = r#"{"packages":[
  {"name":"other","version":"9.9.9","manifest_path":"C:/work/crates/other/Cargo.toml"},
  {"name":"gust-compute-wgpu","version":"1.2.3-rc.1+build.5","authors":["A <a@x>","B"],"description":"d",
   "homepage":null,"repository":"https://example.test/r","license":"MIT","license_file":null,"rust_version":"1.90",
   "readme":"README.md","manifest_path":"C:/work/crates/wgpu/Cargo.toml"}]}"#;

/// The environment of a test run is read from `cargo metadata`: the directory, every `CARGO_PKG_*` variable (empty when
/// the manifest has no value, as in cargo) and the manifest path; a package with a build script is refused.
#[test]
fn the_package_environment_comes_from_cargo_metadata() {
    let package = package_of(METADATA, "gust-compute-wgpu").unwrap();
    assert_eq!(package.manifest_dir, Path::new(PACKAGE_DIR));
    let value = |name: &str| {
        package
            .environment
            .iter()
            .find_map(|(key, value)| (*key == name).then_some(value.as_str()))
            .unwrap_or_else(|| panic!("{name} is not set"))
    };
    assert_eq!(value("CARGO_MANIFEST_DIR"), PACKAGE_DIR);
    assert_eq!(value("CARGO_PKG_NAME"), "gust-compute-wgpu");
    assert_eq!(value("CARGO_PKG_VERSION"), "1.2.3-rc.1+build.5");
    assert_eq!(
        [
            value("CARGO_PKG_VERSION_MAJOR"),
            value("CARGO_PKG_VERSION_MINOR"),
            value("CARGO_PKG_VERSION_PATCH"),
            value("CARGO_PKG_VERSION_PRE")
        ],
        ["1", "2", "3", "rc.1"]
    );
    assert_eq!(value("CARGO_PKG_AUTHORS"), "A <a@x>:B");
    assert_eq!(value("CARGO_PKG_HOMEPAGE"), "");
    assert_eq!(value("CARGO_PKG_LICENSE_FILE"), "");
    assert_eq!(value("CARGO_PKG_RUST_VERSION"), "1.90");
    assert_eq!(value("CARGO_PKG_README"), "README.md");
    assert_eq!(
        value("CARGO_MANIFEST_PATH"),
        "C:/work/crates/wgpu/Cargo.toml"
    );
    let error = package_of(METADATA, "missing").unwrap_err();
    assert!(error.contains("no package `missing`"), "{error}");
    assert!(package_of("{", "x").is_err());
}

/// The executable's `deps` directory and its parent go in front of the existing `PATH`.
#[test]
fn the_library_path_puts_the_deps_directory_and_its_parent_first() {
    let existing = std::env::join_paths(["first", "second"]).unwrap();
    let joined = library_path(Path::new("target/debug/deps/t-1.exe"), Some(existing)).unwrap();
    let folders: Vec<_> = std::env::split_paths(&joined).collect();
    assert_eq!(
        folders,
        [
            Path::new("target/debug/deps"),
            Path::new("target/debug"),
            Path::new("first"),
            Path::new("second")
        ]
    );
    // No existing PATH: the two folders alone. No parent directories: nothing to add.
    let alone = library_path(Path::new("target/debug/deps/t-1.exe"), None).unwrap();
    assert_eq!(std::env::split_paths(&alone).count(), 3);
    assert_eq!(library_path(Path::new("t.exe"), None), None);
}

fn finished(success: bool, stdout: &str, stderr: &str) -> JobOutput {
    JobOutput {
        success,
        status: if success { "exit 0" } else { "exit 101" }.to_owned(),
        stdout: stdout.to_owned(),
        stderr: stderr.to_owned(),
    }
}

/// A block is the header, the whole standard output and then standard error, each ending in a newline, so two blocks
/// never run together; the judged text is the headers and the standard outputs of the jobs that ran, in job order, and
/// a failure names every failing binary and the jobs that never started.
#[test]
fn the_output_of_the_jobs_is_assembled_in_job_order_and_a_failure_names_the_binary() {
    let jobs = plan_jobs(test_executables(&cargo_output(), Path::new(PACKAGE_DIR)).unwrap());
    let ok = |text: &str| finished(true, text, "");
    assert_eq!(
        block(
            &jobs[1],
            &finished(true, "test result: ok. 2 passed", "warning\n")
        ),
        format!("{}\ntest result: ok. 2 passed\nwarning\n", jobs[1].header())
    );
    let results = vec![
        Some(ok("test result: ok. 1 passed; 0 failed; 0 ignored\n")),
        Some(ok("test result: ok. 2 passed; 0 failed; 0 ignored")),
        Some(ok("test result: ok. 3 passed; 0 failed; 0 ignored\n")),
        Some(ok("test result: ok. 4 passed; 0 failed; 0 ignored\n")),
    ];
    let counted = judge(&jobs, &results).unwrap();
    let headers: Vec<_> = counted
        .lines()
        .filter(|line| line.trim_start().starts_with("Running") || line.contains("Doc-tests"))
        .collect();
    assert_eq!(headers.len(), 4);
    // The judge of the single call reads the concatenation: one line per job, the sum of the passed tests.
    let totals = sum_test_results(&counted);
    assert_eq!((totals.summaries, totals.passed, totals.failed), (4, 10, 0));
    // A failure names the binary and its exit; later jobs that never started are counted.
    let mut failed = results.clone();
    failed[1] = Some(finished(
        false,
        "test result: FAILED. 0 passed; 1 failed; 0 ignored\n",
        "",
    ));
    failed[3] = None;
    let error = judge(&jobs, &failed).unwrap_err();
    assert!(
        error.contains("tests/alpha.rs")
            && error.contains("exit 101")
            && error.contains("1 job(s) were not started"),
        "{error}"
    );
    assert!(
        !error.contains("zeta") && !error.contains("Doc-tests"),
        "{error}"
    );
}

/// The package variables inherited from `cargo xtask` are recognised (and the ones that are not about the package are
/// not), a package with a build script is refused for the parallel form, and the doc-test job is started first.
#[test]
fn the_inherited_package_variables_and_a_build_script_are_handled() {
    for name in [
        "CARGO_MANIFEST_DIR",
        "CARGO_MANIFEST_PATH",
        "CARGO_PKG_NAME",
        "cargo_pkg_version",
        "CARGO_PRIMARY_PACKAGE",
        "CARGO_CRATE_NAME",
        "CARGO_BIN_NAME",
        "CARGO_TARGET_TMPDIR",
        "CARGO_BIN_EXE_tool",
    ] {
        assert!(is_package_variable(name), "{name}");
    }
    for name in [
        "CARGO",
        "CARGO_HOME",
        "CARGO_TARGET_DIR",
        "CARGO_TERM_COLOR",
        "PATH",
        "GUST_PROFILE",
    ] {
        assert!(!is_package_variable(name), "{name}");
    }
    let with_script = METADATA.replace(
        r#""readme":"README.md","#,
        r#""readme":"README.md","targets":[{"kind":["lib"]},{"kind":["custom-build"]}],"#,
    );
    let error = package_of(&with_script, "gust-compute-wgpu").unwrap_err();
    assert!(
        error.contains("build script") && error.contains("--gpu-jobs 1"),
        "{error}"
    );
    let without_script = METADATA.replace(
        r#""readme":"README.md","#,
        r#""readme":"README.md","targets":[{"kind":["lib"]},{"kind":["test"]}],"#,
    );
    assert!(package_of(&without_script, "gust-compute-wgpu").is_ok());
    let jobs = plan_jobs(test_executables(&cargo_output(), Path::new(PACKAGE_DIR)).unwrap());
    assert_eq!(start_order(&jobs), [3, 0, 1, 2]);
}

/// Both calls of the parallel form carry every argument of `GPU_SUITE_CALL` (one source), and a call with `--`
/// arguments is refused for the parallel form with the way out.
#[test]
fn the_parallel_calls_are_built_from_the_suite_call_and_a_call_with_test_arguments_is_refused() {
    for extra in [&["--no-run", "--message-format=json"][..], &["--doc"][..]] {
        let call = call_from(&GPU_SUITE_CALL, extra);
        assert!(
            GPU_SUITE_CALL
                .iter()
                .all(|argument| call.iter().any(|have| have == argument)),
            "{call:?}"
        );
        assert_eq!(
            call[..GPU_SUITE_CALL.len()],
            GPU_SUITE_CALL.map(str::to_owned)
        );
        assert_eq!(
            call[GPU_SUITE_CALL.len()..],
            extra.iter().map(|a| (*a).to_owned()).collect::<Vec<_>>()
        );
    }
    assert!(GPU_SUITE_CALL.contains(&"gust-compute-wgpu"));
    assert_eq!(refuse_call(&GPU_SUITE_CALL), Ok(()));
    let error = refuse_call(&["test", "-p", "x", "--", "--nocapture"]).unwrap_err();
    assert!(error.contains("--gpu-jobs 1"), "{error}");
}

/// The doc-test job prints its header once: cargo's own `Doc-tests` line on standard error is left out of its block, and
/// only for that job.
#[test]
fn the_doc_test_block_prints_its_header_once() {
    let text = block(
        &Job::Doc,
        &finished(
            true,
            "test result: ok. 1 passed\n",
            "   Doc-tests gust_wgpu\nnote\n",
        ),
    );
    assert_eq!(text.matches("Doc-tests").count(), 1, "{text}");
    assert!(text.ends_with("note\n"), "{text}");
    let jobs = plan_jobs(test_executables(&cargo_output(), Path::new(PACKAGE_DIR)).unwrap());
    let other = block(&jobs[0], &finished(true, "", "   Doc-tests gust_wgpu\n"));
    assert!(other.contains("Doc-tests"), "{other}");
}

/// The scheduler runs jobs at most `width` at a time and really in parallel (a serial scheduler fails the `>= 2`), hands
/// the results to `emit` in job order whatever the order of completion, and starts jobs in the order it is given.
#[test]
fn the_scheduler_runs_in_parallel_within_the_width_and_emits_in_job_order() {
    use std::{
        sync::{
            Mutex,
            atomic::{AtomicUsize, Ordering},
        },
        thread::sleep,
        time::Duration,
    };
    let jobs: Vec<u64> = (0..8).collect();
    let identity: Vec<usize> = (0..8).collect();
    let running = AtomicUsize::new(0);
    let widest = AtomicUsize::new(0);
    let mut emitted = Vec::new();
    // Earlier jobs take longer, so completion order is the reverse of job order.
    let results = run_in_order(
        &jobs,
        &identity,
        3,
        &|job: &u64| {
            let now = running.fetch_add(1, Ordering::SeqCst) + 1;
            widest.fetch_max(now, Ordering::SeqCst);
            sleep(Duration::from_millis(20 * (8 - job)));
            running.fetch_sub(1, Ordering::SeqCst);
            *job * 10
        },
        &|_: &u64| false,
        |index, result| emitted.push((index, *result)),
    );
    assert_eq!(
        emitted,
        (0..8).map(|n| (n, n as u64 * 10)).collect::<Vec<_>>()
    );
    assert_eq!(
        results,
        (0..8).map(|n| Some(n as u64 * 10)).collect::<Vec<_>>()
    );
    let widest = widest.load(Ordering::SeqCst);
    assert!((2..=3).contains(&widest), "{widest} jobs at once");
    // Started in the order given (one at a time, so the order is exact), printed in job order.
    let starts = [5usize, 0, 1, 2, 3, 4, 6, 7];
    let begun = Mutex::new(Vec::new());
    let mut printed = Vec::new();
    run_in_order(
        &jobs,
        &starts,
        1,
        &|job: &u64| {
            begun.lock().unwrap().push(*job);
            *job
        },
        &|_: &u64| false,
        |index, _| printed.push(index),
    );
    assert_eq!(*begun.lock().unwrap(), [5, 0, 1, 2, 3, 4, 6, 7]);
    assert_eq!(printed, [0, 1, 2, 3, 4, 5, 6, 7]);
    // No job at all, and a width above the number of jobs, are fine.
    assert!(
        run_in_order(
            &[] as &[u64],
            &[],
            4,
            &|job: &u64| *job,
            &|_: &u64| false,
            |_, _| {}
        )
        .is_empty()
    );
    assert_eq!(
        run_in_order(
            &[7u64],
            &[0],
            9,
            &|job: &u64| *job,
            &|_: &u64| false,
            |_, _| {}
        ),
        [Some(7)]
    );
}

/// Waits until `count` jobs have started, for at most 5 s: a scheduler that never reaches the width ends the wait and
/// fails the caller's asserts instead of hanging the test run.
fn wait_for_started(started: &std::sync::atomic::AtomicUsize, count: usize) {
    use std::{
        sync::atomic::Ordering,
        thread::sleep,
        time::{Duration, Instant},
    };
    let deadline = Instant::now() + Duration::from_secs(5);
    while started.load(Ordering::SeqCst) < count && Instant::now() < deadline {
        sleep(Duration::from_millis(1));
    }
}

/// After a failure no job starts, and the jobs that were running are awaited and handed on, so every failure is
/// there to be named and the judged result is an error: one at a time, and three at a time with two jobs still running
/// when the first fails.
#[test]
fn a_failure_stops_new_jobs_awaits_the_running_ones_and_names_every_failure() {
    use std::{
        sync::atomic::{AtomicUsize, Ordering},
        thread::sleep,
        time::Duration,
    };
    let jobs: Vec<u64> = (0..8).collect();
    let identity: Vec<usize> = (0..8).collect();
    let started = AtomicUsize::new(0);
    let mut seen = Vec::new();
    let results = run_in_order(
        &jobs,
        &identity,
        1,
        &|job: &u64| {
            started.fetch_add(1, Ordering::SeqCst);
            *job
        },
        &|result: &u64| *result == 2,
        |index, _| seen.push(index),
    );
    assert_eq!(started.load(Ordering::SeqCst), 3);
    assert_eq!(seen, [0, 1, 2]);
    assert_eq!(results[..3], [Some(0), Some(1), Some(2)]);
    assert!(results[3..].iter().all(Option::is_none));
    // Width 3: job 0 fails at once, jobs 1 and 2 are still running and both fail later; nothing after them starts.
    let started = AtomicUsize::new(0);
    let mut seen = Vec::new();
    let results = run_in_order(
        &jobs,
        &identity,
        3,
        &|job: &u64| {
            started.fetch_add(1, Ordering::SeqCst);
            if *job == 0 {
                // Fail only once the other two are running (bounded; the asserts below report a serial scheduler).
                wait_for_started(&started, 3);
            } else {
                sleep(Duration::from_millis(150));
            }
            *job
        },
        &|result: &u64| *result <= 2,
        |index, _| seen.push(index),
    );
    assert_eq!(started.load(Ordering::SeqCst), 3);
    assert_eq!(seen, [0, 1, 2]);
    assert_eq!(results[..3], [Some(0), Some(1), Some(2)]);
    assert!(results[3..].iter().all(Option::is_none));
    // The jobs of such a run are all named, and the run is an error.
    let jobs = plan_jobs(test_executables(&cargo_output(), Path::new(PACKAGE_DIR)).unwrap());
    let outcome = vec![
        Some(finished(false, "", "")),
        Some(finished(false, "", "")),
        Some(finished(
            true,
            "test result: ok. 1 passed; 0 failed; 0 ignored\n",
            "",
        )),
        None,
    ];
    let error = judge(&jobs, &outcome).unwrap_err();
    assert!(
        error.contains("2 of the 4 jobs") && error.contains("lib.rs") && error.contains("alpha.rs"),
        "{error}"
    );
}

/// A fake process: it ends after `ends_after` checks (never when `None`), and records that it was killed.
struct FakeProcess {
    ends_after: Option<u32>,
    checks: u32,
    killed: bool,
}

impl Process for FakeProcess {
    type Exit = u32;

    fn exit(&mut self) -> Option<u32> {
        self.checks += 1;
        self.ends_after
            .filter(|after| self.checks > *after)
            .map(|_| 7)
    }

    fn kill(&mut self) {
        self.killed = true;
    }
}

/// A process is awaited until it ends; one that outlasts the limit is killed and reported as timed out; one that is
/// cancelled is killed at the next check. The kill never happens for a process that finished.
#[test]
fn a_job_that_outlasts_its_limit_or_is_cancelled_is_killed() {
    use std::{sync::atomic::AtomicBool, time::Duration};
    let limit = Duration::from_secs(30);
    let poll = Duration::from_millis(1);
    let never = AtomicBool::new(false);
    let mut quick = FakeProcess {
        ends_after: Some(3),
        checks: 0,
        killed: false,
    };
    assert_eq!(supervise(&mut quick, limit, poll, &never), End::Finished(7));
    assert!(!quick.killed);
    let mut hung = FakeProcess {
        ends_after: None,
        checks: 0,
        killed: false,
    };
    assert_eq!(
        supervise(&mut hung, Duration::from_millis(30), poll, &never),
        End::TimedOut
    );
    assert!(hung.killed && hung.checks > 1);
    let mut doomed = FakeProcess {
        ends_after: None,
        checks: 0,
        killed: false,
    };
    assert_eq!(
        supervise(&mut doomed, limit, poll, &AtomicBool::new(true)),
        End::Cancelled
    );
    assert!(doomed.killed);
    // A process that has already ended is reported as finished even when the run was cancelled meanwhile.
    let mut done = FakeProcess {
        ends_after: Some(0),
        checks: 0,
        killed: false,
    };
    assert_eq!(
        supervise(&mut done, limit, poll, &AtomicBool::new(true)),
        End::Finished(7)
    );
    assert!(!done.killed);
    assert!(JOB_TIME_LIMIT >= Duration::from_secs(300));
}

/// When the job that was started first (the doc-test job, last in job order) fails and another running job ends
/// cancelled, both blocks are emitted, in job order, though a gap (a job never started) lies between them.
#[test]
fn a_run_that_stops_early_still_emits_every_finished_job_in_job_order() {
    use std::{
        sync::atomic::{AtomicUsize, Ordering},
        thread::sleep,
        time::Duration,
    };
    let jobs: Vec<u64> = (0..4).collect();
    let starts = [3usize, 0, 1, 2];
    let started = AtomicUsize::new(0);
    let mut emitted = Vec::new();
    let results = run_in_order(
        &jobs,
        &starts,
        2,
        &|job: &u64| {
            started.fetch_add(1, Ordering::SeqCst);
            if *job == 3 {
                wait_for_started(&started, 2);
            } else {
                sleep(Duration::from_millis(100));
            }
            *job
        },
        &|result: &u64| *result == 3,
        |index, _| emitted.push(index),
    );
    assert_eq!(emitted, [0, 3]);
    assert_eq!(results, [Some(0), None, None, Some(3)]);
}

/// Each part of the parallel `GpuRoute` run (a test executable and the doc-test call) gets `GUST_REQUIRE_SPIRV_ROUTE=1`
/// and the workspace profile; the doc-test call carries the feature; the Gpu suite's parts get neither.
#[test]
fn the_parts_of_the_gpu_route_run_get_the_route_variable_and_the_feature() {
    let package = package_of(METADATA, "gust-compute-wgpu").unwrap();
    let jobs = plan_jobs(test_executables(&cargo_output(), Path::new(PACKAGE_DIR)).unwrap());
    assert!(jobs.contains(&Job::Doc) && jobs.len() > 1);
    let env_of = |command: &std::process::Command, name: &str| {
        command
            .get_envs()
            .find(|(key, _)| *key == name)
            .map(|(_, value)| value.map(|v| v.to_string_lossy().into_owned()))
    };
    for job in &jobs {
        let route = job_command(Path::new("ROOT"), &package, job, &ROUTE_PARALLEL);
        assert_eq!(
            env_of(&route, "GUST_REQUIRE_SPIRV_ROUTE"),
            Some(Some("1".to_owned())),
            "{job:?}"
        );
        assert_eq!(
            env_of(&route, "GUST_PROFILE"),
            Some(Some("dev".to_owned())),
            "{job:?}"
        );
        let plain = job_command(Path::new("ROOT"), &package, job, &GPU_PARALLEL);
        assert_eq!(env_of(&plain, "GUST_REQUIRE_SPIRV_ROUTE"), None, "{job:?}");
    }
    let doc = job_command(Path::new("ROOT"), &package, &Job::Doc, &ROUTE_PARALLEL);
    let args: Vec<String> = doc
        .get_args()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        args,
        call_from(&super::GPU_ROUTE_CALL, &["--doc"]),
        "the doc-test call is the route call and --doc"
    );
    let plain_doc = job_command(Path::new("ROOT"), &package, &Job::Doc, &GPU_PARALLEL);
    assert!(
        !plain_doc
            .get_args()
            .any(|arg| arg == "--features" || arg == "spirv-route")
    );
}
