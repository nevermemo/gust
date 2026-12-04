//! Records which source the binary was built from, so that a run can tell a binary built from other source than the
//! commit now checked out, or from a tree that no commit holds (the harness's publishable judgement blocks both).
//! Shared by `gust-bench-pre` (`build = "../gust-bench/build.rs"`).
//!
//! Identity is by source tree, not by commit (D309): `GUST_BENCH_BUILD_TREES` holds `git rev-parse HEAD:<path>` for each
//! path of `COVERED_PATHS` (`build_paths.rs`), as `path=id;path=id;...`, and a path git cannot answer for is written
//! with an empty id (the run is then not publishable). Git tree ids are content hashes, so equal ids mean equal content.
//! A commit that changes none of the covered paths (a docs-only commit) changes the commit and none of the ids, so it
//! does not invalidate a binary and does not rerun this script. The commit a run file names is the run-time one
//! (`source.start.head`), as before.
//!
//! The covered paths are every in-repository input of the bench binaries (D309; checked 2026-12-01 by listing every
//! non-test `include_str!`, `include_bytes!` and `include!` of `crates/` and `bench/` that resolves outside the two,
//! and every build script and `fs`/`env` read of the path-dependency crates `gust`, `gust-wgpu`, `gust-algo` and
//! `gust-macros`):
//! - `crates`: the path dependencies (`gust-compute`, `gust-compute-wgpu`, `gust-algo`, `gust-macros` and what they use);
//! - `bench`: the harness itself, its kernels, shaders, precompiled artifacts and `Cargo.lock` (a workspace of its own);
//! - `Cargo.toml`: the root manifest, whose `[workspace.package]` and `[workspace.dependencies]` the path-dependency
//!   crates inherit (`version.workspace`, `gust.workspace = true`, ...);
//! - `rust-toolchain.toml`: the pinned toolchain, which every build of the tree uses;
//! - `.cargo`: cargo's configuration of the tree (`config.toml`: the linker, the `xtask` alias);
//! - `tests/fixtures`: `crates/gust-algo` includes `reduce.rs`, `scan.rs` and `compact.rs` from it (`include!`), and
//!   `gust-bench` links `gust-algo` (W7).
//!
//! Not covered, because no bench build reads them: the root `Cargo.lock` (the bench has its own, under `bench/`),
//! `docs/`, `examples/`, `gallery/`, `xtask/`, `scripts/`, `.github/`, the remaining `tests/`, the markdown files and
//! `clippy.toml`. Their uses in `crates/` and `bench/` are all in `#[cfg(test)]` code.
//!
//! Not covered either (all of these were already so before this change): equal ids mean equal content only up to
//! these limits.
//! - The toolchain actually installed, environment variables, the Slang install and the files an edit changes between
//!   this script and rustc's read.
//! - Checkout filters: with `core.autocrlf=true` the checkout holds CRLF where another holds LF (an `include_str!` of a
//!   shader embeds the working-tree bytes), with the same ids.
//! - The `assume-unchanged` and `skip-worktree` bits: `git status` reports clean while the working tree differs.
//! - Files hidden by `.git/info/exclude` or a global excludes file (the repository's own `.gitignore` hides only
//!   `target/` directories and `.cargo/registry`, `.cargo/git` under the covered paths; `gust-artifacts/` is not
//!   ignored, so an untracked artifact pair is seen as an untracked file).
//! - An edit that keeps its mtime, in one crate, together with an ordinary edit elsewhere that reruns this script: the
//!   ids become the new HEAD's but the crate with the kept mtime is not recompiled.
//!
//! The dirty flag (`GUST_BENCH_BUILD_DIRTY`, `1` or `0`) is `git status --porcelain --untracked-files=all` limited to
//! the covered paths (top-anchored pathspecs `:(top)<path>`, so it does not depend on the working directory) being
//! non-empty. It sees tracked edits, staged changes and untracked files in the covered paths (an untracked
//! `gust-artifacts/` pair or `build.rs` can change the binary without a tracked edit); it does not see ignored files
//! (none of them is a build input, see above) and does not look outside the covered paths (an edit there cannot change
//! the binary). A flag of `1` is fail-closed, and so is an empty one when git cannot answer. The script re-runs when
//! anything under a covered path changes, so an edit, a build and a revert leave a binary marked dirty until it is
//! rebuilt, and every change that can flip the flag is watched. It watches `.git/HEAD`, the branch ref, `packed-refs`
//! and the index only when the flag is not `0`: a clean tree watches nothing in `.git`, so a commit does not rebuild
//! the binary, and a binary built dirty is marked clean again by the first rebuild after the change is committed
//! (those watches fire). Every git call runs with `GIT_OPTIONAL_LOCKS=0`, so `git status` does not refresh the index.
//!
//! What is watched under `bench`: the whole directory when `OUT_DIR` is outside it (a target directory of its own, as
//! every gate uses), so that a top-level entry added after the build reruns the script (the id of `bench` changes with
//! it, and an unwatched entry would leave the judgement refusing a binary cargo calls Fresh). When the target
//! directory is `bench/target` itself, `bench` is watched entry by entry without `target/`: cargo scans a watched
//! directory for newer files, and every build writes to `bench/target/`, so a whole watch would rerun the script on
//! every build. In that case a new top-level entry is not watched; the blocker text says to touch `bench/Cargo.toml`.
//!
//! It also records the cargo profile directory the build went to (`GUST_BENCH_CARGO_PROFILE`, from `OUT_DIR`; `unknown`
//! when the path has another shape), because `debug_assertions` cannot tell `release` from `functional`.

use std::{
    path::{Path, PathBuf},
    process::Command,
};

include!("build_paths.rs");

fn manifest_dir() -> PathBuf {
    PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default())
}

/// The repository root: two levels above the manifest directory of `gust-bench` and of `gust-bench-pre`.
fn repository_root() -> PathBuf {
    manifest_dir().join("..").join("..")
}

fn git(args: &[&str]) -> Option<String> {
    let output = Command::new("git")
        .args(["-c", "safe.directory=*"])
        .args(args)
        .env("GIT_OPTIONAL_LOCKS", "0")
        .current_dir(manifest_dir())
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn watch(git_path: &str) {
    if let Some(path) = git(&["rev-parse", "--git-path", git_path]) {
        let path = PathBuf::from(path);
        let path = if path.is_absolute() {
            path
        } else {
            manifest_dir().join(path)
        };
        // A missing path counts as changed to cargo and would rerun the script on every build (a packed ref, no
        // packed-refs file); packing deletes the watched loose ref, which triggers the one rerun that drops it.
        if path.exists() {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
}

/// Whether `inner` is `dir` or lies under it, by canonical paths (`root` has `..` in it). `true` when either cannot be
/// resolved: the entry-by-entry watch is the one that never reruns the script for the build's own output.
pub fn is_inside(inner: &Path, dir: &Path) -> bool {
    match (inner.canonicalize(), dir.canonicalize()) {
        (Ok(inner), Ok(dir)) => inner.starts_with(dir),
        _ => true,
    }
}

/// The paths the script watches for the covered paths, under `root`, for a build whose `OUT_DIR` is `out_dir`: each
/// covered path that exists (a missing path would count as changed to cargo and rerun the script on every build).
/// `bench` is watched whole when `out_dir` is outside it (a target directory of its own, as every gate uses), so a new
/// top-level entry of `bench` reruns the script and cannot be hashed (it is in the id of `bench`) but not watched. When
/// `out_dir` is under `bench` (its own `bench/target`), `bench` is watched entry by entry, leaving out `target/`: cargo
/// scans a watched directory for newer files, and every build writes to `bench/target/`, so a whole watch would rerun
/// the script on every build.
pub fn rerun_paths(root: &Path, out_dir: &Path) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    for covered in COVERED_PATHS {
        let path = root.join(covered);
        if covered == "bench" && is_inside(out_dir, &path) {
            if let Ok(entries) = std::fs::read_dir(&path) {
                paths.extend(
                    entries
                        .flatten()
                        .filter(|entry| entry.file_name() != "target")
                        .map(|entry| entry.path()),
                );
            }
        } else if path.exists() {
            paths.push(path);
        }
    }
    paths
}

/// The arguments of the build's dirty check: `git status --porcelain --untracked-files=all` limited to the covered
/// paths, each as a top-anchored pathspec (`:(top)<path>`), so the answer does not depend on the working directory.
pub fn dirty_status_args() -> Vec<String> {
    let mut args: Vec<String> = ["status", "--porcelain", "--untracked-files=all", "--"]
        .map(str::to_owned)
        .into();
    args.extend(COVERED_PATHS.iter().map(|path| format!(":(top){path}")));
    args
}

/// A git object id as the embedded value and the judgement take it: hexadecimal and not empty.
fn is_object_id(text: &str) -> bool {
    !text.is_empty() && text.chars().all(|c| c.is_ascii_hexdigit())
}

/// The value of `GUST_BENCH_BUILD_TREES` for the answers of `git`: `path=id` for each covered path, in the order of
/// `COVERED_PATHS`, joined by `;`. A path git cannot answer for has an empty id.
pub fn tree_ids_value(git: &dyn Fn(&[&str]) -> Option<String>) -> String {
    COVERED_PATHS
        .iter()
        .map(|path| {
            let id = git(&["rev-parse", &format!("HEAD:{path}")])
                .filter(|id| is_object_id(id))
                .unwrap_or_default();
            format!("{path}={id}")
        })
        .collect::<Vec<_>>()
        .join(";")
}

/// The cargo profile directory of this build (`debug`, `release`, `functional`, ...), from `OUT_DIR`, which is
/// `<target>[/<triple>]/<profile>/build/<package>-<hash>/out`: the name three levels above the package's own folder.
/// `unknown` when the path has another shape (the harness's publishable judgement refuses it), never a guess.
pub fn profile_of_out_dir(out_dir: &Path) -> String {
    let mut ancestors = out_dir.ancestors().skip(2);
    let build = ancestors.next().and_then(Path::file_name);
    let profile = ancestors.next().and_then(Path::file_name);
    match (build, profile) {
        (Some(build), Some(profile)) if build == "build" => profile.to_string_lossy().into_owned(),
        _ => "unknown".to_owned(),
    }
}

fn main() {
    let out_dir = std::env::var("OUT_DIR").unwrap_or_default();
    println!(
        "cargo:rustc-env=GUST_BENCH_CARGO_PROFILE={}",
        profile_of_out_dir(Path::new(&out_dir))
    );
    for path in rerun_paths(&repository_root(), Path::new(&out_dir)) {
        println!("cargo:rerun-if-changed={}", path.display());
    }
    println!(
        "cargo:rustc-env=GUST_BENCH_BUILD_TREES={}",
        tree_ids_value(&git)
    );
    let status_args = dirty_status_args();
    let status_args: Vec<&str> = status_args.iter().map(String::as_str).collect();
    let dirty = match git(&status_args) {
        Some(status) if status.is_empty() => "0",
        Some(_) => "1",
        None => "",
    };
    println!("cargo:rustc-env=GUST_BENCH_BUILD_DIRTY={dirty}");
    // A clean tree watches nothing in `.git`: a commit that changes no covered path must not rerun the script. The
    // watches stay for a dirty or unknown build, so that committing the change and rebuilding re-reads the flag.
    if dirty != "0" {
        watch("HEAD");
        watch("packed-refs");
        watch("index");
        if let Some(reference) = git(&["symbolic-ref", "-q", "HEAD"]) {
            watch(&reference);
        }
    }
}
