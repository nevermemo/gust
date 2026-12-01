# Release checklist: publishing the GUST crates to crates.io

**Current state (D226, owner, 2026-11-22).** GUST is prerelease and no release line is maintained: the 0.1 and 0.2
plans are abandoned, and a first release waits for maturity. The release hold (D189, kept by D199) stays in force, so
nothing is published. The branch `release/0.1` still exists (it was never published and has no tag); removing it is
the owner's decision. The `semver` CI job is retired until the first release (see "The semver baseline"). The version
`0.2.0` in the manifests is a prerelease version number, not a release plan.

What follows is the procedure for the first release when it comes (the text says 0.2.0 where it was written for the
planned first release; read it as "the first release version"), and the template for later ones. The parts that
assumed a 0.1 or 0.2 line (the release lines, the 0.2.0 checklist and the `semver` baseline) are marked superseded
by D226 below and kept for reference.
Publishing, tagging, the GitHub release and yanking are the owner's acts (D115, amended by D177); the coordinator
prepares everything up to a green gate and the commands below. The crate names are the published ones (D48, D106):
`gust-compute-macros`, `gust-compute`, `gust-compute-wgpu` and `cargo-gust`. This is the release checklist of the
roadmap row MR ([ROADMAP](../ROADMAP.md)); the decisions behind it are D106 to D115 and D177 in
[DECISIONS](../DECISIONS.md).

## Who does what

The coordinator prepares, before step 0:

- the rename of the packages (mr.n) and the last code slice, merged, with the closing commit `<C>` recorded;
- `cargo xtask check-full` and the full `cargo xtask check-release` green on `<C>`, recorded in [STATUS](STATUS.md);
- `CHANGELOG.md` on `<C>`: the 0.2.0 heading reads `## 0.2.0` (no "Unreleased") and its text matches the tree; the
  0.1.0 entry stays as history ("never published").
- the release candidate merged to `main`: for 0.2.0 the packages are published from that commit, so `<C>` is a commit
  of `main` and not of a release branch. (A later patch is published from its release branch, see "Release lines".)

The owner does, in this order:

- step 0, once: require the checks `unit`, `msrv` and `release` on `main` (owner decision Q4; `slang` later);
- step 1: confirm the commit and the clean tree, and run the full gate again on that checkout;
- steps 2 to 4: `cargo login`, `cargo publish`, `cargo yank`;
- steps 5 and 6: the post-publish consumer (the coordinator may run it for the record), the tag, the GitHub release.

After the publish, the coordinator will record the outcome: docs.rs status (step 7), the report of step 8 in STATUS,
the DECISIONS rows and the ROADMAP row MR. Nothing is published yet: the owner's release hold (D189, kept by D198)
is in force, and the m10.r3 slice that would have done this is carried to the review milestone M11.

Never put a registry token in the repository, in a file the agents read, in a command line, or in a chat. `cargo login`
asks for it on the owner's terminal and stores it in the owner's cargo home.

## What the gate proves

`cargo xtask check-release` (D113) is the release gate. CI runs `--check-only` on every pull request and push (the job
`release`); `check-full` and the owner's step 1 run the full command. It works on the packages that `cargo metadata`
says are publishable, so it needs no edit when a package is renamed.

- R1: one `cargo package --locked` call for all four packages, with verification (cargo builds each unpacked package).
- R2: the file list of each package against the allow-list: `src/**` without test modules, `README.md`,
  `LICENSE-MIT`, `LICENSE-APACHE`, `build.rs` for `gust-compute`, `assets/**` for `cargo-gust`, no test data.
- R3 and R4: the metadata fields, one version for the four, every internal dependency exact
  (`=<version>`, `=0.2.0` for the first release), and every other workspace member `publish = false`.
- R5: `cargo doc --no-deps` of the library crates with rustdoc warnings denied, on stable and on nightly with the docs.rs
  features and `--cfg docsrs`, once for each target the docs.rs metadata names (`x86_64-unknown-linux-gnu` when it
  names none; `gust-compute-wgpu` adds `wasm32-unknown-unknown`). The full run fails when the nightly toolchain or a
  target is missing and says how to install it; `--check-only` runs the host only and skips a missing nightly.
  Every one of these `cargo doc` runs builds in `doc` under the target directory (`CARGO_TARGET_DIR`, else `target`), so
  that removing `GUST_PROFILE` for them does not make the next dev build rerun the build script of `gust`.
- R6: each `.crate` file under 2 MiB.
- R7: the README recipe ("Install from crates.io") built word for word from the unpacked `.crate` files, plus a
  `cargo install` of the unpacked `cargo-gust`. The full mode also runs `cargo gust build`, builds the release form
  and runs both on the GPU. `--check-only` prints what it did not run.
- R8: `cargo publish --dry-run --locked` for the four packages in one call.

It cannot prove that the crates.io index accepts the upload, that docs.rs builds the pages, or that the owner's token
has the right scope; steps 2, 3 and 7 are where those show.

## Steps

The candidate `83124ad` was the gated one (full `check-full` and `check-release` passed on it), but `main` has moved
past it and it stays unpublished under the hold. A publish therefore starts from a new candidate commit `<C>`, with a
fresh `check-full` and a full `check-release` on that commit (NEXT_TASKS, "M10 follow-ups"). The first release also
restores the `semver` job and reruns it on that commit ("The semver baseline").

Run from a clean checkout of `<C>`, not from a worktree that lanes use. Step 1 needs the pinned Slang and the reflection
helper, and `cargo xtask` does not read the managed cache for either: the `slangc` of the pin must be first on `PATH`,
and the helper is the file `GUST_SLANG_REFLECT` names or the one `cargo xtask doctor` builds into `target/slang-reflect`
(through `cargo gust slang build-helper`), which needs `SLANG_SDK` (the managed `<cache>/<pin>` works) or
`VULKAN_SDK`, and a C++ compiler. The full `check-release` then uses that variable, or that built file.

```sh
# 0. On GitHub: branch protection on main requires the checks unit, msrv and release (owner decision Q4). Once.

# 1. Confirm the commit, the clean tree and the full gate (needs Slang, the helper, a GPU and the registry)
git status --short --branch            # clean, on main at <C> (for 0.2.0; a patch runs this on its release branch)
cargo xtask doctor                     # checks the slangc and helper pins, builds a missing helper (no cargo-gust here)
cargo --locked xtask check-release     # the full gate: packaging, docs, dry run, the README recipe built and run

# 2. Log in once: a token from https://crates.io/settings/tokens, scope publish-update, for the four crates
cargo login

# 3. Publish in dependency order; cargo waits for the index between crates
cargo publish --locked -p gust-compute-macros
cargo publish --locked -p gust-compute
cargo publish --locked -p gust-compute-wgpu
cargo publish --locked -p cargo-gust
#    One call is possible too (cargo 1.90 or newer): cargo publish --locked --workspace. The per-crate form can be
#    stopped between crates, which is why it is the default.

# 4. Yank the 0.0.0 placeholders now that 0.2.0 is up (owner decision Q7; D177: the yanks follow 0.2.0)
cargo yank --version 0.0.0 gust-compute-macros
cargo yank --version 0.0.0 gust-compute
cargo yank --version 0.0.0 gust-compute-wgpu
cargo yank --version 0.0.0 cargo-gust
```

### 5. Post-publish verification

From an empty directory, on a machine with no checkout and no `slangc` on `PATH`, repeat the README as a user would.
This is the same recipe that R7 built from the packaged files, now from crates.io.

```sh
cargo install cargo-gust --locked --version "~0.2"
cargo gust slang install
cargo gust slang build-helper          # prints the helper path
cargo gust slang locate                # prints the slangc that cargo gust and the run-time compile will use
#    No environment variable is set: the run-time bridge (D109) finds the managed slangc and helper in the cache itself.
#    R7 exports GUST_SLANG_REFLECT and needs slangc on PATH, so this is the first run of that variable-free path: a
#    failure here is a report to the coordinator, not a surprise.
cargo new --bin hello-gust && cd hello-gust
#    replace Cargo.toml and src/main.rs with the README's two blocks of "Install from crates.io", word for word
cargo run --features gust-dev          # development path: run-time compile through the managed toolchain
cargo gust build -p hello-gust         # release path: writes gust-artifacts/
cargo build --release && ./target/release/hello-gust
cargo gust doctor
```

Both runs must print `hello-gust: [11.0, 22.0, 33.0, 44.0]`. Note the adapter that ran them. The two blocks are
the ones that R7 builds from the packaged files; if they do not build against the published crates, the gate and
the registry disagree, so stop and tell the coordinator.

```sh
# 6. Tag the published commit as soon as any crate of the release is on the registry (do not wait for all four: the
#    READMEs and the `documentation` URL of the published crates link to this tag), then the GitHub release (owner
#    decision Q6; public acts)
git tag -a v0.2.0 -m "GUST 0.2.0: first public release"
git push origin v0.2.0
#    Create the GitHub release v0.2.0 with the text of the 0.2.0 entry of CHANGELOG.md.
```

7. docs.rs: <https://docs.rs/gust-compute>, <https://docs.rs/gust-compute-macros> and
   <https://docs.rs/gust-compute-wgpu> build green. `cargo-gust` is binary-only and has no docs.rs page; its
   `documentation` field points at its README. A docs.rs failure is a finding for the next patch release, not a reason
   to yank.
8. Report to the coordinator: the four versions, the yank, the tag, the required checks, the docs.rs status and the
   adapter of step 5. The coordinator records them in STATUS (the m10.r3 close).

## If a step fails

crates.io keeps every uploaded version forever: nothing published can be retracted, only yanked.

- A transient failure (network, an index delay) with no change needed in the repository:
  resume from the command that failed.
  Cargo refuses a version that is already up, so running the whole block again would stop at the first crate that is
  already published.
- A failure that needs a change (a packaging error, a broken crate, a half-finished publish):
  - Before any crate is published, the candidate is still on `main`: fix it there, merge, and run the gate again.
  - After the publish (0.2.0 is up, in whole or in part), the owner tags `v0.2.0` on `<C>` at once if it is not tagged
    yet (the READMEs and the `documentation` URL of the crates already up link to that tag, and crates.io cannot change
    them), then the coordinator cuts `release/0.2` at `<C>` first if it does not exist yet (next section). Make the fix
    on `release/0.2`, release 0.2.1 from there for all four crates, and forward-port the fix to `main`. The four
    packages share one version and pin each other exactly (D107), so 0.2.1 is published for the remaining crates and for
    the ones already up, and the procedure restarts at step 1 on `release/0.2`.
  - Never fix a published 0.2.0 on `main` and publish from `main`: `main` has moved on to the next `-dev` version.
- Yank a version only when that crate is broken for users, and for the 0.0.0 placeholders. Never yank to fix a name or
  a metadata mistake; a patch release fixes those.

## Release lines

**Superseded by D226 (2026-11-22): no release line is maintained, and `release/0.2` is not planned.** The text below
is kept as the plan that D177 made; nothing follows it until the owner plans a first release.

0.2.0 is to be the first public release (D177, owner, 2026-11-14), and it is not published: the release hold D189,
kept by D198, stops every publish until the owner lifts it. 0.1.0 is never published: `release/0.1` stays a branch
with no tag and no `v0.1.0`, and nothing below uses it except as the semver baseline until 0.2.0 is on the registry.

- **Before the publish**, `main` is the development line (`0.2.0-dev` until the release candidate merges, `0.2.0`
  from then until the publish) and the release candidate lives on it. Lanes keep
  merging into `main` while the candidate is prepared (slice m10.r3); the packages are published from the candidate
  commit `<C>` on `main`, and that commit is the one the gate ran on.
- **After the owner's publish**, the coordinator cuts `release/0.2` at the published commit (a push, pre-approved) and
  moves `main` to `0.3.0-dev`: the `-dev` version literals and the three exact pins, the lockfiles, the per-release
  literals (the `blob/v0.2.0` links of the four crate READMEs, the `documentation` URL of `crates/cargo-gust/Cargo.toml`
  and the "This is 0.2.0" note of the README, which must not say 0.2.0 on a `0.3.0-dev` tree), and the semver
  baseline (`--baseline-version 0.2.0`, next section). The line is cut at the published commit, not at `main`'s tip,
  because lanes may have merged after `<C>`.
- **A 0.2.x fix** (docs.rs, the first-user path, a half-finished publish) is made on `release/0.2`, released from there as
  0.2.1 for all four crates, and forward-ported to `main`.
- **The tag** is `v0.2.0` on the published commit, and the 0.0.0 placeholders are yanked after 0.2.0 is up (D115 and
  its yanks, amended by D177). Publishing, tags, the GitHub release and the yanks are the owner's acts.

## Later releases

A later release repeats steps 1 to 8 with the new version: bump `[workspace.package]` and the three exact pins in
`[workspace.dependencies]` together, move the per-release literals (the `blob/v<version>` links of the crate READMEs,
the `documentation` URL of `cargo-gust` and the version note of the README; `rg -n 'blob/v[0-9]'` finds them), add the
`CHANGELOG.md` entry, run the full gate on the commit, and publish in the
same order. A breaking change bumps the minor version of all four (D111). A patch comes from the release branch of its
line (`release/0.2` for 0.2.x), a minor from `main`.

### Releasing 0.2.0 from `main`

**First-release checklist.** Use it when a first release is planned, with the version of that day in place of 0.2.0
(D226 abandoned 0.2.0 as the planned version). One more item: restore the `semver` job in `.github/workflows/ci.yml`
(the placeholder comment names where) with a baseline that exists on that day, per "The semver baseline", and
replace the test `the_semver_job_is_retired_and_its_place_cites_d226` in `xtask/src/tests/suite.rs`.

This is the checklist of slice m10.r3. Besides the bump, change every `0.2.0-dev` requirement to the released form (a
caret requirement does not match a pre-release, so the development line names the pre-release and the release must not).
The proof that none is left is `rg -n '0\.2\.0-dev|~0\.1' --glob '!target'`; the per-release literals that name
`v0.2.0` (the crate READMEs' links and `cargo-gust`'s `documentation`) are listed by `rg -n 'blob/v0\.2\.0' --glob
'!target'`:

- the `toml` block of the README's "A first program" and `xtask/src/release/hello-gust/Cargo.toml` (the same text,
  which a unit test compares) go from `"0.2.0-dev"` to `"0.2"`, and the sentence under that block is reworded;
- the README's two install lines (`cargo install cargo-gust --locked --version 0.2.0-dev`, at "Try it" and "Set up the
  tools") become `--version "~0.2"`, and so do the `--version "~0.1"` lines of `crates/gust/README.md` (the
  install bullet) and `crates/cargo-gust/README.md` (its code block) and the doc comment `--version ~0.1` of
  `crates/cargo-gust/src/main.rs` (the install line of its module doc); the note at the top of the README that names
  `0.2.0-dev` (slice m10.r2 rewrote it to say that 0.2.0 will be the first public release) becomes a sentence about
  the released version. The install hint of
  `crates/cargo-gust/src/doctor.rs` and its test need no edit: since m8.x1 the hint derives `~0.x` from the package
  version (`CARGO_PKG_VERSION_MAJOR` and `_MINOR`), so the bump changes it;
- the README's version literals of 0.1.0: the renamed-dependency example in "Renamed dependencies and name clashes"
  (`version = "0.1"`, becomes `"0.2"`), the "Not supported as of 0.2.0-dev" bullet of "Platforms" and the "known limit of
  0.1.0" sentence of "Textures and samplers" (each says which release the statement was last checked for: re-check,
  then name 0.2.0), and the README's "Version" note and "Install from crates.io" sentence, which m10.r2 reworded for
  the first release (read them once);
- the "not published yet" prose that slice m10.z added, which would otherwise ship to docs.rs saying that no usable
  version exists: the opening paragraph of `crates/gust/src/guide/02-install-a.md` (the guide is rustdoc of
  `gust-compute`, so docs.rs shows it for 0.2.0), the "No release commit exists yet" sentence at the start of the
  CHANGELOG's 0.2.0 entry and the "as a record of that commit" sentences of its "Compatibility with the unpublished
  0.1.0 line" part, and the similar "(not yet published)" and "not published" wording of this file (read them once);
- `tests/precompiled/kernels/Cargo.toml`: the `version = "0.2.0-dev"` of its `gust` path dependency becomes `"0.2.0"`;
- `CHANGELOG.md`: "Unreleased (0.2.0)" becomes "0.2.0" and loses its sentence about the workspace version (the
  opening, that 0.2.0 is the first public release, stays). The 0.1.0 entry stays as history and already says it was
  never published. The "Compatibility with the unpublished 0.1.0 line" part (the `semver` report and the list of
  crates) is a record of one commit: rerun the job on the release commit and update its run id and counts;
- the `semver` job, which is retired (D226) and returns with the first release: see the next section.

The list above misses these literals (audit of slice m10.r0): the comment of `crates/cargo-gust/Cargo.toml` that says
the pin is `=0.2.0-dev` until the release and the "(0.2.0-dev)" label of the M9 entry in `docs/DIAGNOSTICS.md`.
Prose that names the literal `0.2.0-dev` on purpose (this file, the CHANGELOG, the README's description of the development
line) shows up in the `rg` proof too: read each hit and keep only the ones that are true of the release. The version
bump also regenerates every committed `Cargo.lock` that names the GUST packages, nine besides the root one
(`bench`, `gallery`, `tests/cpu-target`, `tests/difftest/template`, `tests/dual`, `tests/precompiled`,
`tests/reexport`, `tests/routing` and `tests/ui`; `bench`, `gallery` and `tests/reexport` were missing from the list of
m10.r2), since their suites, and the build that `bench/README.md` gives, use `--locked`, as the m8.v bump did. Find
them with `rg -l 'name = "gust-compute' --glob 'Cargo.lock'`.

R7 cannot see most of this, with one exception: when the workspace version has no pre-release part, it fails if the
`hello-gust` fixture still names a pre-release requirement. That is the guard against a missed edit; search the
repository for `0.2.0-dev` and for `~0.1` as well.

### The semver baseline

**Retired by D226 (2026-11-22).** The `semver` job was removed from `.github/workflows/ci.yml` because it has no
meaningful baseline: its baseline was the branch `release/0.1`, which is abandoned, and nothing is published. A
comment in the workflow marks its place. It returns with the first release, with a baseline that exists then (a
published version, or a tag). If `semver` is listed among the required checks of `main`, the owner drops it there. The
description below is of the retired job, kept as the design to restore.

The `semver` job of `.github/workflows/ci.yml` reported what a branch breaks against the line below it, for
`gust-compute` and `gust-compute-wgpu`. 0.1.0 was never published (D177), so the baseline is the git ref `release/0.1`
(`--baseline-rev release/0.1`) until 0.2.0 is on the registry. After that it is `--baseline-version 0.2.0`, the
published version of the line below `main` (D148 amended by D177), and `main` is then `0.3.0-dev`. Move it in the
commit that moves `main` to `0.3.0-dev`, and keep the job's comment true. The job runs on
pull requests and on pushes to `main` only; on a release branch a patch release must not break anything, so a job added
there would use `--release-type patch` against the latest `vX.Y.*` tag and its findings would fail it.
