//! `cargo xtask check-share`: the rebuild behaviour and the diagnostics of shared GPU modules (slice m14.g1inc, step 2c;
//! provisional, D344) against the fixture workspace `tests/share`, with cargo only (no GPU, no slangc).
//!
//! The fixture has one `lib` module (`kernels/src/parts/shared_lib.rs`, a `#[path]` file) and two importers of it
//! (`alpha`, `beta`), and a leaf crate that prints the content key and the file table of each importer's kernel. The check
//! copies it to `<target>/share-scratch/workspace`, builds it in `<target>/share-fixture` and edits the shared file in the
//! copy; the repository stays unchanged. Every child starts without `GUST_PROFILE`, `GUST_DEBUG`, `GUST_EXPORT_DIR` and
//! rustflags variables. The builds are warm: no step cleans. The edits keep the line ends of the file, so a CRLF
//! checkout (`core.autocrlf`) is edited as CRLF and a column counts the same.
//!
//! - baseline: both importers have a key, the keys differ, and the file table of each is `[own file, shared file]`.
//! - R5, comment: a comment appended to a helper line (no line moves) leaves both keys equal, and the build recompiled the
//!   fixture (so the equality is not the equality of an unbuilt tree).
//! - R5, edit: a changed number in a helper changes both keys; every `Compiling` line of that rebuild names a fixture crate
//!   (the lib and its importers share a crate, so one helper edit recompiles that crate and nothing upstream).
//! - R2: a construct GUST refuses (`let bad = &a;`) in a helper gives exactly one error, the GUST one, at the shared file
//!   and at the token, and none from the importers.
//! - R1: a type error that only rustc finds (`let bad: u32 = 1.5f32;`) gives exactly one error, rustc's, at the shared file
//!   and at the token.

use std::{
    env,
    ffi::OsString,
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::Instant,
};

use crate::{
    process::{cargo_program, exit_code, run_capture, without_colors},
    routing::{rewrite_manifest, tail},
    workspace::{cargo_target_dir, workspace_root},
};

/// The fixture workspace, relative to the repository root. It is a workspace of its own.
pub(crate) const FIXTURE_DIR: &str = "tests/share";

/// The shared file, relative to the fixture workspace (`/` paths).
pub(crate) const SHARED_FILE: &str = "kernels/src/parts/shared_lib.rs";

/// The text of the one line of the shared file that the check edits (after trimming).
pub(crate) const TAIL_LINE: &str = "0.5 * a.vel * a.vel";

/// The packages of the fixture: the only ones a rebuild after an edit of the shared file may compile.
pub(crate) const FIXTURE_CRATES: [&str; 2] = ["share-kernels", "share-keys"];

/// What `share-keys` prints a key line with, and a file-table line with.
const KEY_PREFIX: &str = "key ";
const FILES_PREFIX: &str = "files ";

/// Variables every child starts without.
const CLEARED: [&str; 8] = [
    "GUST_PROFILE",
    "GUST_DEBUG",
    "GUST_EXPORT_DIR",
    "GUST_ROUTED_PROFILE",
    "RUSTFLAGS",
    "CARGO_ENCODED_RUSTFLAGS",
    "CARGO_BUILD_RUSTFLAGS",
    "RUSTDOCFLAGS",
];

/// What `share-keys` printed: the content key and the file table of each importer's kernel.
#[derive(Debug, PartialEq)]
pub(crate) struct Keys {
    pub(crate) alpha: String,
    pub(crate) beta: String,
    pub(crate) alpha_files: Vec<String>,
    pub(crate) beta_files: Vec<String>,
}

/// The keys and file tables in `text`, the output of `share-keys`.
pub(crate) fn parse_keys(text: &str) -> Result<Keys, String> {
    let mut keys: Vec<(String, String)> = Vec::new();
    let mut files: Vec<(String, Vec<String>)> = Vec::new();
    for line in text.lines().map(str::trim) {
        if let Some(rest) = line.strip_prefix(KEY_PREFIX) {
            let (name, key) = rest
                .split_once(' ')
                .ok_or_else(|| format!("a key line without a key: `{line}`"))?;
            let valid = key.len() == 16 && key.bytes().all(|byte| byte.is_ascii_hexdigit());
            if !valid {
                return Err(format!("`{key}` is not a 16-digit key (`{line}`)"));
            }
            keys.push((name.to_owned(), key.to_owned()));
        } else if let Some(rest) = line.strip_prefix(FILES_PREFIX) {
            let (name, list) = rest
                .split_once(' ')
                .ok_or_else(|| format!("a files line without files: `{line}`"))?;
            let list = list.split(',').map(str::to_owned).collect();
            files.push((name.to_owned(), list));
        }
    }
    let key = |name: &str| -> Result<String, String> {
        match keys.iter().filter(|(found, _)| found == name).count() {
            1 => Ok(keys
                .iter()
                .find(|(found, _)| found == name)
                .unwrap()
                .1
                .clone()),
            count => Err(format!("{count} key lines for `{name}`, wanted one")),
        }
    };
    let table = |name: &str| -> Result<Vec<String>, String> {
        match files.iter().filter(|(found, _)| found == name).count() {
            1 => Ok(files
                .iter()
                .find(|(found, _)| found == name)
                .unwrap()
                .1
                .clone()),
            count => Err(format!("{count} files lines for `{name}`, wanted one")),
        }
    };
    Ok(Keys {
        alpha: key("alpha")?,
        beta: key("beta")?,
        alpha_files: table("alpha")?,
        beta_files: table("beta")?,
    })
}

/// The package names of the `Compiling` lines of a cargo run's output, in order.
pub(crate) fn compiling_crates(output: &str) -> Vec<String> {
    output
        .lines()
        .filter_map(|line| {
            let rest = line.trim_start().strip_prefix("Compiling ")?;
            Some(rest.split_whitespace().next()?.to_owned())
        })
        .collect()
}

/// One error of `--message-format short`: `<file>:<line>:<column>: error...: <text>`.
#[derive(Debug, PartialEq)]
pub(crate) struct Diagnostic {
    pub(crate) file: String,
    pub(crate) line: u32,
    pub(crate) column: u32,
    pub(crate) text: String,
}

/// The errors that have a place in the short-format output of cargo `output`; the summary lines of cargo
/// (`error: could not compile ...`) have none and are not listed. `\` in a file name is read as `/`.
pub(crate) fn diagnostics(output: &str) -> Vec<Diagnostic> {
    let mut found = Vec::new();
    for line in output.lines() {
        let Some(at) = line.find(": error") else {
            continue;
        };
        let mut parts = line[..at].rsplitn(3, ':');
        let (Some(column), Some(row), Some(file)) = (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        let (Ok(column), Ok(row)) = (column.parse(), row.parse()) else {
            continue;
        };
        found.push(Diagnostic {
            file: file.replace('\\', "/"),
            line: row,
            column,
            text: line[at + 2..].to_owned(),
        });
    }
    found
}

/// How the check changes the one line of the shared file whose trimmed text is [`TAIL_LINE`].
#[derive(Clone, Copy, Debug)]
pub(crate) enum Edit {
    /// `0.5` becomes `0.25` on the line; no line moves.
    Number,
    /// ` // comment only` is appended to the line; no line moves.
    Comment,
    /// A statement is put on a line of its own before the line, with the same indent.
    Insert(&'static str),
}

/// `text` with `edit` made, and the 1-based line and column at which `token` of an inserted statement starts (`None` for
/// the two edits that insert nothing). The tail line must be in `text` exactly once.
pub(crate) fn edited(
    text: &str,
    edit: Edit,
    token: &str,
) -> Result<(String, Option<(u32, u32)>), String> {
    let lines: Vec<&str> = text.split_inclusive('\n').collect();
    let hits: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter(|(_, line)| line.trim() == TAIL_LINE)
        .map(|(index, _)| index)
        .collect();
    let [at] = hits.as_slice() else {
        return Err(format!(
            "the shared file has {} lines of `{TAIL_LINE}`, wanted exactly one",
            hits.len()
        ));
    };
    let line = lines[*at];
    let ending = if line.ends_with("\r\n") {
        "\r\n"
    } else if line.ends_with('\n') {
        "\n"
    } else {
        ""
    };
    let body = line.trim_end_matches(['\r', '\n']);
    let indent = &body[..body.len() - body.trim_start().len()];
    let mut out = String::new();
    for earlier in &lines[..*at] {
        out.push_str(earlier);
    }
    let mut place = None;
    match edit {
        Edit::Number => out.push_str(&format!("{}{ending}", body.replacen("0.5", "0.25", 1))),
        Edit::Comment => out.push_str(&format!("{body} // comment only{ending}")),
        Edit::Insert(statement) => {
            let inserted = format!("{indent}{statement}");
            let column = inserted
                .find(token)
                .ok_or_else(|| format!("`{token}` is not in `{statement}`"))?;
            place = Some((
                u32::try_from(at + 1).map_err(|error| error.to_string())?,
                u32::try_from(column + 1).map_err(|error| error.to_string())?,
            ));
            out.push_str(&format!("{inserted}{ending}{body}{ending}"));
        }
    }
    for later in &lines[*at + 1..] {
        out.push_str(later);
    }
    Ok((out, place))
}

/// What a child printed and how it ended.
struct Done {
    success: bool,
    code: String,
    stdout: String,
    stderr: String,
}

impl Done {
    fn everything(&self) -> String {
        format!("{}\n{}", self.stdout, self.stderr)
    }
}

fn exec(mut command: Command, label: &str) -> Result<Done, String> {
    let output = run_capture(command.stdin(Stdio::null()), label)?;
    Ok(Done {
        success: output.status.success(),
        code: exit_code(output.status),
        stdout: without_colors(&String::from_utf8_lossy(&output.stdout)),
        stderr: without_colors(&String::from_utf8_lossy(&output.stderr)),
    })
}

/// The prepared scratch copy of the fixture.
struct Check {
    cargo: OsString,
    workspace: PathBuf,
    target: PathBuf,
}

impl Check {
    fn command(&self, program: impl AsRef<std::ffi::OsStr>) -> Command {
        let mut command = Command::new(program);
        command
            .current_dir(&self.workspace)
            .env("CARGO_TARGET_DIR", &self.target)
            .env("CARGO_TERM_COLOR", "never")
            // A `quiet` or `verbose` in the user's cargo configuration or environment would hide or change the
            // `Compiling` lines that the check reads.
            .env("CARGO_TERM_QUIET", "false")
            .env("CARGO_TERM_VERBOSE", "false");
        for name in CLEARED {
            command.env_remove(name);
        }
        command
    }

    /// `cargo build --locked -p share-keys` with the short message format, which keeps one line per error.
    fn build(&self) -> Result<Done, String> {
        let mut command = self.command(&self.cargo);
        command.args([
            "build",
            "--locked",
            "--color",
            "never",
            "--message-format",
            "short",
            "-p",
            "share-keys",
        ]);
        exec(command, "cargo build -p share-keys")
    }

    fn build_ok(&self, step: &str) -> Result<Done, String> {
        let done = self.build()?;
        if !done.success {
            return Err(format!(
                "{step}: cargo build failed (exit {}):\n{}",
                done.code,
                tail(&done.everything(), 30)
            ));
        }
        Ok(done)
    }

    fn keys(&self, step: &str) -> Result<Keys, String> {
        let binary = self
            .target
            .join("debug")
            .join(format!("share-keys{}", env::consts::EXE_SUFFIX));
        let done = exec(self.command(&binary), "share-keys")?;
        if !done.success {
            return Err(format!(
                "{step}: share-keys failed (exit {}):\n{}",
                done.code,
                tail(&done.everything(), 20)
            ));
        }
        parse_keys(&done.stdout).map_err(|error| format!("{step}: {error}:\n{}", done.stdout))
    }

    fn shared(&self) -> PathBuf {
        self.workspace.join(SHARED_FILE)
    }

    fn write_shared(&self, text: &str) -> Result<(), String> {
        fs::write(self.shared(), text)
            .map_err(|error| format!("cannot write {}: {error}", self.shared().display()))
    }
}

/// The packages of the fixture that are not in `names`: after an edit of the shared file the lib's crate and the leaf
/// crate that depends on it must both have been compiled.
pub(crate) fn not_compiled(names: &[String]) -> Vec<&'static str> {
    FIXTURE_CRATES
        .into_iter()
        .filter(|krate| !names.iter().any(|name| name == krate))
        .collect()
}

/// The names in `names` that are no package of the fixture.
fn foreign(names: &[String]) -> Vec<&String> {
    names
        .iter()
        .filter(|name| !FIXTURE_CRATES.contains(&name.as_str()))
        .collect()
}

impl Check {
    fn baseline(&self, original: &str) -> Result<Keys, String> {
        self.write_shared(original)?;
        self.build_ok("baseline")?;
        let keys = self.keys("baseline")?;
        if keys.alpha == keys.beta {
            return Err(format!(
                "baseline: the two importers have the same key {}",
                keys.alpha
            ));
        }
        for (name, own, files) in [
            ("alpha", "kernels/src/alpha.rs", &keys.alpha_files),
            ("beta", "kernels/src/beta.rs", &keys.beta_files),
        ] {
            let sound = files.len() == 2
                && files[0].replace('\\', "/").ends_with(own)
                && files[1].replace('\\', "/").ends_with("parts/shared_lib.rs");
            if !sound {
                return Err(format!(
                    "baseline: the file table of {name} is {files:?}, wanted [.../{own}, .../parts/shared_lib.rs]"
                ));
            }
        }
        Ok(keys)
    }

    /// R5, comment: the keys stay, the fixture recompiled.
    fn comment(&self, original: &str, base: &Keys) -> Result<String, String> {
        let (text, _) = edited(original, Edit::Comment, "")?;
        self.write_shared(&text)?;
        let done = self.build_ok("comment-only edit")?;
        let compiled = compiling_crates(&done.everything());
        let missing = not_compiled(&compiled);
        if !missing.is_empty() {
            return Err(format!(
                "comment-only edit: the build did not recompile {missing:?} (compiled: {compiled:?}); the equal keys prove nothing"
            ));
        }
        let foreign = foreign(&compiled);
        if !foreign.is_empty() {
            return Err(format!(
                "comment-only edit: the build compiled packages outside the fixture: {foreign:?}"
            ));
        }
        let keys = self.keys("comment-only edit")?;
        if keys != *base {
            return Err(format!(
                "comment-only edit: the keys or file tables moved: {base:?} became {keys:?}"
            ));
        }
        Ok(format!(
            "a comment appended to a helper line (no line moves) left both keys unchanged (alpha {}, beta {}); recompiled {compiled:?}",
            base.alpha, base.beta
        ))
    }

    /// R5, edit: both keys change, only the fixture crates are compiled.
    fn helper_edit(&self, original: &str, base: &Keys) -> Result<String, String> {
        let (text, _) = edited(original, Edit::Number, "")?;
        self.write_shared(&text)?;
        let done = self.build_ok("helper edit")?;
        let compiled = compiling_crates(&done.everything());
        let missing = not_compiled(&compiled);
        if !missing.is_empty() {
            return Err(format!(
                "helper edit: the build did not recompile {missing:?} (compiled: {compiled:?})"
            ));
        }
        let foreign = foreign(&compiled);
        if !foreign.is_empty() {
            return Err(format!(
                "helper edit: the rebuild compiled packages outside the fixture: {foreign:?} (R5 wants the fixture crates only)"
            ));
        }
        let keys = self.keys("helper edit")?;
        let mut problems = Vec::new();
        if keys.alpha == base.alpha {
            problems.push(format!("alpha kept its key {}", keys.alpha));
        }
        if keys.beta == base.beta {
            problems.push(format!("beta kept its key {}", keys.beta));
        }
        if !problems.is_empty() {
            return Err(format!("helper edit: {}", problems.join("; ")));
        }
        Ok(format!(
            "a helper edit changed both keys (alpha {} -> {}, beta {} -> {}); the rebuild compiled {compiled:?} and nothing else",
            base.alpha, keys.alpha, base.beta, keys.beta
        ))
    }

    /// R1 and R2: exactly one error, at the shared file and the token; `wanted` must be in its text.
    fn refused(
        &self,
        original: &str,
        step: &str,
        statement: &'static str,
        token: &str,
        wanted: &str,
    ) -> Result<String, String> {
        let (text, place) = edited(original, Edit::Insert(statement), token)?;
        let (line, column) = place.ok_or("an insert has a place")?;
        self.write_shared(&text)?;
        let done = self.build()?;
        if done.success {
            return Err(format!(
                "{step}: the build passed with `{statement}` in the shared file"
            ));
        }
        let all = done.everything();
        let errors = diagnostics(&all);
        let [error] = errors.as_slice() else {
            return Err(format!(
                "{step}: {} errors with a place, wanted exactly one:\n{}",
                errors.len(),
                tail(&all, 30)
            ));
        };
        let at_shared = error.file.ends_with("parts/shared_lib.rs");
        if !at_shared || error.line != line || error.column != column {
            return Err(format!(
                "{step}: the error is at {}:{}:{}, wanted .../parts/shared_lib.rs:{line}:{column}:\n{}",
                error.file,
                error.line,
                error.column,
                tail(&all, 30)
            ));
        }
        if !error.text.contains(wanted) {
            return Err(format!(
                "{step}: the error text `{}` does not contain `{wanted}`",
                error.text
            ));
        }
        Ok(format!(
            "`{statement}` in the shared file gave one error, at .../parts/shared_lib.rs:{line}:{column}: {}",
            error.text
        ))
    }
}

/// Copies the fixture to `to`, skipping build output, with the manifests' repository paths rewritten to `root`.
fn copy_fixture(from: &Path, to: &Path, root: &str) -> Result<(), String> {
    fs::create_dir_all(to).map_err(|error| format!("cannot create {}: {error}", to.display()))?;
    let entries =
        fs::read_dir(from).map_err(|error| format!("cannot read {}: {error}", from.display()))?;
    for entry in entries {
        let entry = entry.map_err(|error| error.to_string())?;
        let name = entry.file_name();
        let source = entry.path();
        let target = to.join(&name);
        if source.is_dir() {
            if name != "target" {
                copy_fixture(&source, &target, root)?;
            }
        } else if name == "Cargo.toml" {
            let text = fs::read_to_string(&source)
                .map_err(|error| format!("cannot read {}: {error}", source.display()))?;
            fs::write(&target, rewrite_manifest(&text, root))
                .map_err(|error| format!("cannot write {}: {error}", target.display()))?;
        } else {
            fs::copy(&source, &target)
                .map_err(|error| format!("cannot copy {}: {error}", source.display()))?;
        }
    }
    Ok(())
}

fn prepare(root: &Path) -> Result<Check, String> {
    let target = root.join(cargo_target_dir(root));
    let scratch = target.join("share-scratch");
    if scratch.exists() {
        fs::remove_dir_all(&scratch)
            .map_err(|error| format!("cannot remove {}: {error}", scratch.display()))?;
    }
    let workspace = scratch.join("workspace");
    let root_text = root.to_string_lossy().replace('\\', "/");
    copy_fixture(&root.join(FIXTURE_DIR), &workspace, &root_text)?;
    Ok(Check {
        cargo: cargo_program(),
        workspace,
        target: target.join("share-fixture"),
    })
}

/// `cargo xtask check-share`.
pub(crate) fn check_share(args: &[String]) -> Result<(), String> {
    if !args.is_empty() {
        return Err("check-share takes no arguments".into());
    }
    let root = workspace_root()?;
    let check = prepare(&root)?;
    let original = fs::read_to_string(check.shared())
        .map_err(|error| format!("cannot read {}: {error}", check.shared().display()))?;
    let started = Instant::now();
    let say = |name: &str, step: Instant, summary: String| {
        println!(
            "check-share {name}: ok ({:.1} s) {summary}",
            step.elapsed().as_secs_f64()
        );
    };
    let step = Instant::now();
    let base = check
        .baseline(&original)
        .map_err(|error| format!("check-share baseline failed: {error}"))?;
    say(
        "baseline",
        step,
        format!(
            "two importers of one lib module built; keys alpha {} and beta {}; each file table is [own file, shared file]",
            base.alpha, base.beta
        ),
    );
    let step = Instant::now();
    let summary = check
        .comment(&original, &base)
        .map_err(|error| format!("check-share R5 (comment) failed: {error}"))?;
    say("R5 comment", step, summary);
    let step = Instant::now();
    let summary = check
        .helper_edit(&original, &base)
        .map_err(|error| format!("check-share R5 (edit) failed: {error}"))?;
    say("R5 edit", step, summary);
    let step = Instant::now();
    let summary = check
        .refused(&original, "R2", "let bad = &a;", "&a", "[GUST-E0316]")
        .map_err(|error| format!("check-share R2 failed: {error}"))?;
    say("R2", step, summary);
    let step = Instant::now();
    let summary = check
        .refused(
            &original,
            "R1",
            "let bad: u32 = 1.5f32;",
            "1.5f32",
            "error[E0308]",
        )
        .map_err(|error| format!("check-share R1 failed: {error}"))?;
    say("R1", step, summary);
    // Leave the scratch copy as it was copied.
    check.write_shared(&original)?;
    println!(
        "check-share passed in {:.1} s: one lib module and two importers rebuilt as the design says (keys, recompiled crates) and refused code in the shared file is reported once, at the shared file",
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
#[path = "tests/share.rs"]
mod share_tests;
