# GUST — GPU <3 rUST

GUST is growing toward a heterogeneous Rust execution compiler and, eventually,
a GPU-centric ECS game engine. **Today it is a working experimental Rust → Slang
compute subsystem**. There is no ECS,
renderer, rustc semantic integration, or execution-graph compiler yet.

> **Version.** GUST is prerelease and no release line is maintained: the 0.1 and 0.2 plans are abandoned and a first
> release waits for maturity (D226). The manifests say 0.2.0 as a version number only. **No usable version is
> published:** the four package names on crates.io hold only empty 0.0.0 placeholders (D48), and the release hold
> stays (D189, D199). A 0.1.0 was prepared on the branch `release/0.1`; it was not published and has no tag, and the
> owner decides whether the branch is removed.

Rust supplies the higher-level language and checking environment; Slang owns GPU
code generation; GUST will connect intentional CPU and GPU execution. We preserve
the working subsystem while proving that larger model incrementally.

Start with [current status](docs/development/STATUS.md),
[next tasks](docs/development/NEXT_TASKS.md), and
[the handoff](docs/development/HANDOFF.md). Engineering agents should read
[AGENTS.md](AGENTS.md).
The [vision](docs/VISION.md), [roadmap](docs/ROADMAP.md), and
[Hurricane engine destination](docs/ENGINE_HURRICANE.md) distinguish implementation from plans.
Development conventions live in [repository structure](docs/development/REPO_STRUCTURE.md),
[validation strategy](docs/development/VALIDATION.md), and
[agent workflow](docs/development/AGENT_WORKFLOW.md).

The current executable path is:

```text
#[gpu_module] Rust module
        │
        ├─ rustc checks the shadow Rust types and kernel body
        │
        └─ proc macro translates the syn syntax tree directly to Slang
                                      │
                                      ├─ gust-slang-reflect (Slang API) ─> WGSL + layout ─> headless wgpu
                                      ├─ slangc -target wgsl ──> exported .wgsl
                                      └─ slangc -target spirv -> .spv / SPIRV-Tools
```

There is no custom shader IR and no hand-written SPIR-V emitter in this path. A
kernel descriptor stores generated Slang source plus macro-assigned binding metadata.
On its first pipeline-cache miss the wgpu backend runs the native reflection helper,
which compiles the kernel and reflects the *same linked program* through Slang's
layout API. The runtime refuses to create the pipeline unless the descriptor's
names, bindings, access modes, workgroup size, and every nested field offset, size,
alignment, and stride equal what the compiler reports; on success it caches the
shader module, bind-group layout, pipeline layout, and compute or render pipeline.

## Try it

Requirements (for authors and for this repository's checks; a crate that builds with committed `gust-artifacts/` under
a strict profile needs neither Slang nor the helper, D45):

- The stable Rust toolchain: 1.90 or newer (the `msrv` CI job type-checks the workspace on 1.90.0);
  this checkout's checks ran on stable 1.98.0 (see "Minimum Rust")
- Outside this checkout, once a release is on crates.io (none is, D226), `cargo install cargo-gust --locked --version
  "~0.2"` installs the `cargo gust` tool; it works without `GUST_PROFILE` ("Install from crates.io" has the whole
  setup for a crate of your own)
- `slangc` on `PATH`: the Slang release that `cargo gust` pins, 2026.23.1 (`cargo gust slang install` installs it, and
  `cargo gust doctor` names a `slangc` of another version). `cargo gust` finds its managed install itself (in
  `GUST_SLANG_HOME` when set), and so does the run-time bridge, but `cargo xtask` launches plain `slangc`, so put the
  install's `bin` directory first on `PATH`
- The native reflection helper, built once with
  `cargo xtask build-slang-reflect`. It needs the Slang
  SDK headers and import library (from `VULKAN_SDK` or `SLANG_SDK`) and a C++
  toolchain (MSVC on Windows). The runtime finds it through `GUST_SLANG_REFLECT`, in the managed cache that
  `cargo gust slang build-helper` writes, or in `target/slang-reflect/`; without it every pipeline creation fails with an
  explicit error rather than skipping the layout check
- A Vulkan compute adapter for the headless execution tests
- Optional: `spirv-val` from SPIRV-Tools for external SPIR-V validation

Run the smallest end-to-end example:

```sh
cargo run -p vector-add
```

It executes real code on the selected GPU and writes four local, ignored artifacts to
`generated-wgpu/`:

- `vector_add__add.slang` — direct Rust-to-Slang output
- `vector_add__add.wgsl` — Slang-generated WGSL used by wgpu
- `vector_add__add.spv` — Slang-generated SPIR-V
- `vector_add__add.rs` — readable descriptor-specialized wgpu host code

Run the normal development suite:

```sh
cargo test --workspace
```

Example crate tests are intentionally ignored by default. They remain available for
major changes and release validation, but the ordinary workspace loop prioritizes
compiler/runtime feedback over full example proofs.

Compiling a kernel at run time (launching `slangc` and the native reflection helper) is the
`slang-runtime` feature of `gust-compute` and `gust-compute-wgpu`, off by default (D44). Eleven of the thirteen examples
(all but `web-vector-add` and `subgroup-reduce`) enable it in their manifests, and `gust-compute` and
`gust-compute-wgpu` enable it for their own tests through a dev-dependency on themselves, so `cargo run -p vector-add`,
`cargo test -p gust-compute-wgpu` and `cargo test --workspace` need no flag. A crate of your own that runs kernels this
way during development has a feature of its own, `gust-dev = ["gust-compute-wgpu/slang-runtime"]` ("Install from
crates.io"), or passes `--features gust-compute-wgpu/slang-runtime`, so that its normal dependencies, and a release
build, hold no process-spawning compiler. A `[dev-dependencies]` entry with the feature serves `cargo test` and
examples, but never `cargo run` of a binary. Check that state with
`cargo check -p gust-compute -p gust-compute-wgpu --no-default-features --lib` (the Unit suite runs it).

The SPIR-V route is the opt-in feature `spirv-route` of `gust-compute-wgpu` (off by default, Vulkan only): compute and
pixel kernels are built from slangc's own SPIR-V and fall back to WGSL where the backend, the device or the kernel
cannot take it. It works with run-time compilation only (a build with `slang-runtime`, which `native` and `web` refuse):
those builds, and a kernel with a precompiled artifact, stay on WGSL, so enabling it does not move a shipped binary off
WGSL (its kernels still carry the guards). It adds index, division and workgroup-zeroing guards to the generated Slang
(`docs/SEMANTICS.md`, section 15). Cargo unifies features: one crate of the build that enables it changes the Slang of
every kernel in that build, and with it the content keys of precompiled artifacts, so build the artifacts and the
program with the same features.

Build profiles (D44, D51): the environment variable `GUST_PROFILE` is `dev`, `native`, `web` or `cpu`, and `gust`'s
build script reads it (any other value, including an empty one, fails the build). `native` and `web` are strict: every
GUST kernel must have a precompiled artifact, or the build fails with a compile error at the kernel, and the
`slang-runtime` feature is refused, so the build holds no run-time Slang bridge (wgpu and the driver still compile the
shipped WGSL or SPIR-V when the pipeline is created). `dev` has neither rule. A release build is strict even without the
variable: with `GUST_PROFILE` unset, `cargo build --release` of a crate with GUST kernels is treated as `web` for
`wasm32` and `native` for every other target, and prints
`warning: gust-compute@<version>: gust: release build without GUST_PROFILE treated as native` (or `web`; cargo shows a
build script's warning only for path and workspace packages, or with `-vv`). The one exception is the internal
`cargo-gust-bridge` feature (D108, D117): where `cargo-gust` is in the graph (`cargo install cargo-gust`, a workspace
that has it as a member, or a mistaken `cargo-gust` entry under `[dependencies]`), a release build without the variable
is `dev` and warns `gust: cargo-gust-bridge treats a release build without GUST_PROFILE as dev`, which cargo shows only
for path and workspace builds. A release build that wants the run-time bridge, such as the benchmark examples below,
sets `GUST_PROFILE=dev` explicitly (`GUST_PROFILE=dev cargo run --release -p polynomial`; in PowerShell
`$env:GUST_PROFILE = "dev"` first). The repository's `cargo xtask` commands run their cargo children under
`GUST_PROFILE=dev`, whatever the parent environment holds (a different value is logged and overridden), which covers
`check-full`'s release tests. A strict build needs the artifacts of its kernels, committed in `gust-artifacts/` (written
by `cargo gust build` and re-checked by `cargo gust check`, D45); without them the build fails at the kernel by design.

The `cpu` profile (D21, D51) is the production CPU target. It is never inferred: a release build without the variable
stays `native`, so choosing the CPU is always explicit (`GUST_PROFILE=cpu cargo build --release`). The `#[gpu_module]` macro
then emits each kernel's `Run` impl for `gust::cpu::CpuDevice` in every build and uses no artifact, so a program can
call `dispatch` on the CPU and run the kernel as plain Rust. A build holds one target: `gust-wgpu` fails to compile
under `cpu` (a compile error that names the profile), and the `slang-runtime` feature is refused, so the binary
contains no Slang bridge, helper or GPU runtime. A kernel marked `#[kernel(cpu = "unsupported")]` has no CPU form, and a
`dispatch` on it does not compile. Kernels run on one thread, in ascending `global_id.x`, with one exception: the calls
of an element-wise map (`#[gpu_fn]` on a function) run in parallel chunks of the output (see "Current subset").
`cargo xtask check-cpu-target` is the evidence (the `Cpu` tier).

The debug build (D240, `docs/SEMANTICS.md` section 20). `GUST_DEBUG=1` in the environment of the build turns the
`gpu_assert!(condition);` statements of a kernel body on: the kernel gets one hidden storage buffer, a failed assert
records its site and the failing element in it and the invocation carries on, and `HeadlessDevice::take_debug_reports`
returns what a dispatch recorded (the text starts with `GUST-R0003`). It needs debug assertions (a crate without them
fails to compile when it has an assert), runs a kernel as any dispatch of `submit_batch`, `dispatch_batch` and
`encode_batch` on a native device (the remaining launch paths refuse it), and is refused with
`GUST_EXPORT_DIR` (GUST-E0763). Unset, `gpu_assert!` emits nothing to the shader and is `assert!` on the CPU twin.

Capabilities (D138). `GUST_PROFILE` may name capabilities after its target, `<target>(+<capability>)*`, for example
`native+subgroups`. The one capability of this release is `subgroups`. `f16` and `atomics64` are reserved names that
the build script refuses as not supported, `cpu` takes none, and `web+subgroups` is refused because wgpu 30.0 (the
requirement is 30.0.1 or newer in that line, a floor and not a pin) cannot request the feature in a browser. The build
script sets `cfg(gust_capability = "subgroups")`, and `gust::capability::enabled()` lists the capabilities of the build. `dev+subgroups` is the profile that the tests of
subgroup kernels use, because `dev` keeps the run-time compiler that a strict profile refuses; `native+subgroups` is the
strict form that ships. A crate declares what it builds for under `[package.metadata.gust]` in its own `Cargo.toml`:
`profiles` (the build profiles it supports, `["native", "web", "cpu"]` when absent), `limits = "portable"` and `routes`
(see "Capability variants and subgroup operations" and "Routing kernels to the CPU or the GPU at build time"). The
macro reads that table with the `toml` crate; a table it cannot read is GUST-E0753, and the message gives the line and
column in `Cargo.toml`.

For the full release-readiness check (including ignored example tests, every example,
and mandatory external validation of the SPIR-V files of the examples (`EXPECTED_SPIRV` in `xtask/src/workspace.rs`, 21
files) and of the golden sets (`GOLDEN_SPIRV_SETS` in `xtask/src/checks.rs`, 13 sets)):

```sh
cargo xtask check-full
```

It also runs the format check, clippy and tests of the differential-test harness (`tests/difftest`, a workspace of
its own), the whole Gpu suite again under `GUST_PROFILE=dev+subgroups` (the pinned `gust-compute-wgpu` targets and
`gust-algo`, so the subgroup bodies run; it needs an adapter with subgroup operations), the whole `check-precompiled` (the fixture `tests/precompiled`, with a GPU, Slang and the crates.io
registry), the whole `check-release` (packaging, docs and the crates.io recipe run on the GPU, with the registry), the
whole `check-web` (the browser WebGPU run: wasm32 target, `wasm-bindgen-cli`, Chrome with a WebGPU adapter) and, last,
`check-difftest` (generated kernels on an interpreter, the CPU twin and the GPU: all 8 seeds, 136 programs, and the
`short_circuit` GPU test). Nothing is skipped silently: a missing tool or adapter fails the run and names the cause,
and the tools of `check-web` are looked up first, so a missing one fails in seconds. On a machine without a browser,
`cargo xtask check-full --skip-web` leaves out `check-web` only, says so, and records `skipped_checks` in the file
below; `cargo xtask status` then shows `skipped=check-web`.

It writes `.ai/VALIDATION.json` with command exit codes, stdout, artifact hashes,
the skipped checks and explicit untested targets. This is local debug validation, not release benchmark
evidence or cross-platform certification.

Purpose-built check commands keep the inner loop honest:

| Command | Purpose | Runs |
| --- | --- | --- |
| `cargo xtask check-feature macro` | Macro/validator/emitter work | `cargo test -p gust-compute-macros` |
| `cargo xtask check-feature reflection` | Reflection/layout work | helper version check, core reflection tests, wgpu reflection tests |
| `cargo xtask check-feature loops` | Bounded-loop work | loop golden/rejection test plus GPU loop test |
| `cargo xtask check-feature gpu-smoke` | Cheapest wgpu runtime sanity | wgpu crate unit tests only |
| `cargo xtask check-feature gpu-semantics` | GPU semantic differential work | semantics, numeric, option, loops, struct-assignment tests |
| `cargo xtask check-feature gpu-runtime` | Runtime/reflection gate work | wgpu `reflection`, `limits`, `typed` and `graph` integration tests |
| `cargo xtask check-feature result` | Result lowering and match work | gust-macros `result` tests, then wgpu `result` |
| `cargo xtask check-feature vectors` | Vector and matrix types (StorageV2 buffers); needs slangc, `spirv-val`, the reflection helper and an adapter | gust-macros vector tests, `gust::math` unit tests, the `vectors` and `products` goldens, their SPIR-V made and validated with `spirv-val`, then wgpu `vectors` |
| `cargo xtask check-feature uniforms` | Uniform parameters (`Uniform<T>`, Std140); as for `vectors` | gust-macros uniform tests, `uniforms_twin`, the `uniforms` golden, its SPIR-V validated, then wgpu `uniforms` and the uniform cases of `typed` and `graph` |
| `cargo xtask check-feature map` | Element-wise maps, `GpuVec`, device options and the parallel CPU map | `gust` unit tests of `map::` and `cpu::parallel`, `gust` `tests/parallel.rs`, gust-macros map tests, wgpu `map`, `gpu_vec`, `device_options` and `limits` |
| `cargo xtask check-feature workgroup` | Workgroup memory, barriers, `LocalId` and `GroupId` | gust-macros and `gust` unit tests named `workgroup`, then wgpu `workgroup` (the block reduce, the derived ids and the barrier in the SPIR-V) |
| `cargo xtask check-feature algo` | The `gust-algo` library (reduce, scan, compact) | every `gust-algo` test: schedule, bound and golden tests and the CPU twins without an adapter, then the same cases on the first Vulkan adapter |
| `cargo xtask check-feature dispatch` | `par_for!` and multi-dimensional dispatch (`Extent`) | gust-macros tests `par_for_tests::` and `grid_tests::`, the `gust` library tests of `dispatch::` and of the CPU invocations of a multi-dimensional extent (each module or filter its own counted call), then wgpu `par_for`, `grid`, `concurrency` and `async_readback` |
| `cargo xtask check-changed` | Dirty-tree routing | chooses focused checks from changed paths: `macro`, `core`, `wgpu`, `reflection` and `examples` by crate or directory, and `loops`, `workgroup`, `algo`, `map` and `dispatch` by their fixtures, tests and sources (a build, CI or `xtask` change selects `check-fast`; no match, `check-workspace`) |
| `cargo xtask check-format` | Formatting only | `cargo fmt --all -- --check` |
| `cargo xtask check-lints` | Strict lints | workspace Clippy with warnings denied (`--locked`) |
| `cargo xtask lint` | Policy lint | no tracked shell or PowerShell scripts (D27) and no machine-specific paths in tracked text (Windows, Unix and WSL home paths; two test files may spell placeholder names only); scans tracked files only. Also the release rules, with package names read from `cargo metadata`: every package that can be published has `description`, `license`, `repository`, `documentation`, `readme`, `keywords` and `categories`, its own `README.md`, and byte-equal copies of `LICENSE-MIT` and `LICENSE-APACHE`; and every `path =` dependency on a package under `crates/` calls it by that package's name (or `package =`), so a manifest written before the crate rename fails here; and the `compiler` and `slang` tags of every tracked reflection document and artifact manifest equal the Slang pin |
| `cargo xtask check-release [--check-only] [--work-dir DIR]` | Release gate (D113); `--check-only` needs no Slang and no adapter | packages every publishable crate in one `cargo package --locked` call with verification, judges the file lists, metadata, equal versions, exact internal pins and `publish` flags, builds the rustdoc of the library crates with warnings denied, checks each `.crate` size, builds the "Install from crates.io" recipe word for word from the unpacked `.crate` files (installing `cargo-gust` from its unpacked package too) and ends with `cargo publish --dry-run --locked`. The full mode also runs the recipe on a GPU and builds its release form; needs the crates.io registry. CI runs the `--check-only` form as the job `release`; `check-full` runs the full one. Steps for an actual release: [RELEASE](docs/development/RELEASE.md) |
| `cargo xtask docs-check` | Docs consistency | relative Markdown links in project `.md` files resolve to project files (anchors and external links are not checked), no merge-conflict markers, `docs/DECISIONS.md` ids unique and increasing with the right "Next id"; also sees untracked files that are not ignored |
| `cargo xtask check-arch` | Architecture guardrails (D02) | per-crate dependency allow-list read from `cargo metadata`, allow-listed external packages must resolve from crates.io in `Cargo.lock` (catches `[patch]`/`[replace]` redirects), no `ir` / `*_ir` module or file under `crates/` outside a `future/` path, no SPIR-V library in the compiler crates; also sees untracked files that are not ignored |
| `cargo xtask check-ui` | Diagnostic text for misuse (D27) | compiles each crate of the separate `tests/ui` workspace (the crates without `env.txt`, `build-error:` or `features` in one shared `cargo check --keep-going`, whose JSON is split per package; the crates with an `env.txt` in one such call per set of variables (a set of one crate runs alone, without `--keep-going`), and those with `features` or a `build-error:` expectation each in a call of its own); a crate with `expected.txt` must fail with exactly one error (read from cargo's JSON) that satisfies every listed key (`code`, `file`, `line`, `message`, `label`; `code: none` matches a macro error without a rustc code and needs a `message:`), one without it must compile |
| `cargo xtask check-cpu` | CPU-twin evidence (no slangc, no GPU) | `--locked` tests of the examples with CPU twins (`vector-add`, `polynomial`, `signal-pipeline`, `particle-step`, `typed-pipeline`, `atomic-counter`, `staged-graph`, `component-pool`, `map-chain`, `texture-threshold`, `shape-bench`, `hash-rng`, `polar-transform`, `buffer-handoff`, `mc-histogram`, `field-relax`, `cell-bins`, `walker-steer`, `walker-transport`, `walker-life`, `event-drain`), whose non-ignored tests run each macro-emitted CPU twin against its host reference; part of the Unit suite. Each call fails when it reports no passed test (the test-count guard), and when a twin test or derivation-domain guard of the example is not reported `ok` by name |
| `cargo xtask check-difftest [--seeds <list\|range\|random:N>] [--cpu-only] [--report PATH]` | Differential test of generated scalar kernels (`tests/difftest`, `docs/development/DIFFTEST.md`); `--cpu-only` needs no slangc and no GPU | runs `difftest-run` and fails unless its report has the requested seeds and mode, `programs_executed` equal to 17 times the seeds, no mismatch (named by seed) and, without `--cpu-only`, an adapter; without `--cpu-only` it also runs the `short_circuit` GPU test. `--cpu-only --seeds 1-4` is the last step of the Unit suite; the Gpu suite and `check-full` run all 8 seeds |
| `cargo xtask check-dual [--check-only]` | Cross-crate dual-build evidence; `--check-only` needs no slangc and no GPU | refuses a preset `RUSTFLAGS`, `CARGO_ENCODED_RUSTFLAGS` or `CARGO_BUILD_RUSTFLAGS`; checks `tests/dual` with fmt and clippy, builds the workspace with `--cfg gust_dual` (through `CARGO_ENCODED_RUSTFLAGS`) in `<target>/dual`, runs clippy `-D warnings` on vector-add and polynomial with the cfg, then checks the `tests/dual` fixture: without the cfg a dependent's own `cfg(test)` (E1) and a production binary (E3) get no CPU twin of a library kernel (one E0277 each); with it the twin test runs and passes (E2). The full mode (GPU) also runs vector-add and polynomial with the cfg, which must print `CPU twin: matches (N elements, max ULP k)`, and vector-add without it, which must not. CI's `unit` job runs `--check-only`; `check-full` runs the full mode |
| `cargo xtask check-window-example` | `examples/window-share` (m14.devshare.1) builds; compile-only, runs nothing | `cargo fmt --check`, `cargo build --locked` and `cargo clippy -D warnings` of the separate `examples/window-share` workspace (winit; not in the root workspace), into `<target>/window-share`; the window run is manual, with `GUST_WINDOW_ADAPTER=<name>` and a display, and prints `GUST_OK frames=60 adapter=<name>` |
| `cargo xtask check-cpu-target` | Production CPU target evidence (`Cpu` tier; no slangc, no GPU) | builds the fixture `tests/cpu-target` in release under `GUST_PROFILE=cpu` and runs it against host references (E-a); scans the binary for `slangc`, `gust-slang-reflect`, `wgpu` and `vulkan` and reads `cargo tree -e features` (E-b); builds with `--cfg gust_dual` (E-c); checks four refusals (E-d to E-g: the missing twin without the profile, `gust-wgpu` under `cpu`, the bridge feature under `cpu`, an opted-out kernel); flips the profile six times in one target directory (E-h); runs `cargo test -p kernels` under `cpu` (E-i). Stops at the first failing step and names it. CI runs it as the job `cpu-target`, beside `unit` |
| `cargo xtask check-routing [--check-only] [--case NAME]` | Routing driver evidence (cargo only with `--check-only`; CI job `routing`) | copies the fixture `tests/routing` to a scratch directory and checks plain cargo, seven `gust.toml` and profile states (the probe's targets, `routes.json` and a golden table agree), nine refused files (file, line and tag), `cargo gust test` and `run` (the plain-cargo control must fail with the E0277 "cannot run the kernel"), the flip of the route variable in both directions in one target directory, and rustfmt and clippy on the fixture, each package under its own route; without `--check-only` the GPU-routed kernel also runs on the adapter the machine has (named in the output) |
| `cargo xtask check-share` | Shared-module rebuild and diagnostics evidence (cargo only, no slangc, no GPU; CI job `routing`) | copies `tests/share` to `<target>/share-scratch`, builds it warm in `<target>/share-fixture`; baseline keys and file tables, R5 comment and edit, R2, R1 |
| `cargo xtask check-gallery [--slang] [--no-slang] [--gpu] [--skip-web]` | Example gallery `gallery/` (M10; D181) | three parts, no flag runs all: the Slang part (`cargo gust build` into a scratch copy, byte-equal to the committed artifacts), the no-Slang part (release build and tests with Slang proved absent, anchors and guide listings in sync) and the GPU part (each program on the adapter, `web-hello` in Chrome); `--skip-web` (refused unless the GPU part is selected; no part flag selects it) leaves out the browser page, which then has no browser evidence; `check-full` runs the GPU part |
| `cargo xtask check-bench --functional \| --budget-kit \| --render` | Benchmark harness `bench/` (M10; D179) | `--functional` runs a quick check of every backend against the CPU reference and times nothing for publication; `--budget-kit` runs `bench/budget-kit --small` (every workload at its smallest size, each row checked against the host; needs a Vulkan GPU) and fails on a non-zero exit, a missing row or probe line, a failed check or a missing `0 row(s) FAILED` summary; `--render` renders `docs/BENCHMARKS.md` from filed publishable results (none are filed); not part of `check-full` |
| `cargo xtask bless` | Update reviewed Slang goldens | reruns the golden tests with `BLESS_GOLDEN=1`, which rewrites changed `tests/fixtures/*.slang`, prints a line diff and fails the test; lists changed fixtures with `git diff --stat`. Exits non-zero whenever a fixture changed: review the diff, then run `cargo xtask check-feature macro` |
| `cargo xtask test --suite Unit\|Cpu\|Slangc\|Spirv\|Reflect\|Gpu\|Full [--skip-difftest] [--skip-bench \| --only-bench]` | One evidence tier as one command; `--skip-difftest` (CI) leaves out the differential harness steps, which have their own job; `--skip-bench` leaves out the four steps of the benchmark workspace `bench/` (Unit and Slangc) and `--only-bench` runs only them | Unit: macro and xtask tests, lint, docs-check, check-arch, check-ui, check-cpu, the `gust::cpu` unit tests, the fmt, clippy, tool-free tests and pre check of `bench/`, the format check, clippy and tests of `tests/difftest`, the CPU-only differential batch. Cpu: `check-cpu-target`. Slangc: Unit plus `gust` library tests. Spirv: `check-artifacts`. Reflect: `check-feature reflection`. Gpu: all `gust-wgpu` tests, all `gust-algo` tests (its `gpu::` tests required by name), then the differential batch of 8 seeds. Full: `check-full`. Each suite prints what it does not cover; a missing tool or adapter fails it |
| `cargo xtask check-fast` | Fast routine confidence | policy lint, docs-check, check-arch, check-ui, helper version check, fmt check, macro tests, core lib tests, wgpu tests (all `--locked`) |
| `cargo xtask check-workspace` | Default workspace confidence | `--locked` workspace tests with example packages excluded entirely |
| `cargo xtask check-examples` | Major example behavior confidence | every example test (`-- --include-ignored`, counted: no passed test or an ignored one fails it) plus example binaries |
| `cargo xtask check-artifacts` | Artifact/export confidence | example binaries plus external SPIR-V validation of their files (`EXPECTED_SPIRV`) and of the files of the golden sets (`GOLDEN_SPIRV_SETS`: vectors and products, uniforms, map, grid, workgroup, `par_for`, reduce, scan, compact, textures, pixel, variant, subgroup), with an `OpCopyLogical` count each |
| `cargo xtask check-full [--skip-web]` | Release confidence | full staged verification, the Gpu suite again under `dev+subgroups`, then the whole `check-precompiled` and `check-web`, then `check-difftest`; `--skip-web` leaves out `check-web` only and records it |
| `cargo xtask status` | Resume context | git status, active claim, validation summary, suggested check |
| `cargo xtask doctor` | Environment readiness | required tools and reflection helper status; exits non-zero when cargo, rustc, slangc or the helper is missing |
| `cargo xtask doctor --smoke` | Toolchain smoke test | doctor, then a hand-written Slang kernel compiled to WGSL and SPIR-V in a fresh target directory and the SPIR-V validated; the Rust frontend and GPU execution are not run |
| `cargo xtask slangc <file.slang> --entry <name> --target wgsl\|spirv --out <path>` | One reproducible slangc compile | refuses an existing output, fails on a missing or empty artifact, records version, arguments and SHA-256 in `<path>.command.json` |
| `cargo xtask spirv-val <file.spv> --target-env <env>` | One SPIR-V validation | length and magic check, then `spirv-val`; prints the SHA-256 and validator version |
| `cargo xtask test-exact -p <package> --test <target> <name>` | One exact test, ignored or not | lists the tests, requires the name exactly once, runs it with `--include-ignored`, fails unless one test executed and passed |
| `cargo xtask list-tests` | Test inventory | summarizes test categories from Cargo's test list |
| `cargo xtask explain-check <area>` | Command intent | prints why/when to use a check |
| `cargo xtask measure-tests --json target/test-times.json` | Profiling before pruning | timed default test commands or one custom command |

`cargo xtask verify --mode fast|gpu|examples|artifacts|full` exposes the same staged
checks. Routine verify modes do not rewrite `.ai/VALIDATION.json` unless passed
`--record`; `check-full` and `verify --mode full` record by default. The native
reflection helper build is gated by content: a stamp beside the helper holds the hash of its C++ source, and
the helper's `--version` must give the Slang tag of the SDK, so repeated checks do not relink an unchanged helper
and a helper built against another Slang is rebuilt.

CI also runs the Gpu suite on Mesa lavapipe (`.github/workflows/gpu-software.yml`): `Gpu (software)` evidence, never hardware evidence and never a required check ([VALIDATION](docs/development/VALIDATION.md)).

The same checks are exposed as VS Code tasks: `GUST: check fast`, `GUST: check
feature`, `GUST: check changed`, `GUST: check examples`, `GUST: check artifacts`, and
`GUST: check full`.
Do not introduce shared `HeadlessDevice` fixtures until `cargo xtask measure-tests` shows
adapter/device setup is the bottleneck; cache-stat tests intentionally use isolated
devices.

## Install from crates.io

> **No usable version yet.** No version of the four packages below is usable: the names on crates.io hold only empty
> 0.0.0 placeholders (D48), which a bare `cargo add` would fetch. GUST is prerelease and releases wait for maturity
> (D226; the hold of D189 and D199 stays), so the `0.2` requirements and `cargo install` commands in this section
> resolve nothing until a first release. This section is the recipe for the day a first release is published; to try
> GUST before that, build from this repository (the programs in `gallery/`
> use path dependencies on it).

The two code blocks below are the recipe that `cargo xtask check-release` builds word for word from the packaged
crates.

GUST will be released as four packages that always share one version (the first release waits for maturity, D226; a
0.1.0 was never published):

| Package | Library name | What it is |
| --- | --- | --- |
| `gust-compute` | `gust` | The `#[gpu_module]` attribute, `par_for!`, typed buffers and calls, the CPU runtime |
| `gust-compute-wgpu` | `gust_wgpu` | The headless wgpu backend that runs the kernels |
| `gust-compute-macros` | `gust_macros` | The proc macros; `gust-compute` uses them and you never depend on them |
| `cargo-gust` | none (a binary) | The `cargo gust` tool: precompiled artifacts and the pinned Slang |

The package name and the library name differ, so you add one and write the other: `cargo add gust-compute
gust-compute-wgpu`, then `use gust::gpu_module;` and `use gust_wgpu::...` in the code. Every `use gust::` snippet in this
README assumes that `cargo add` line. Do not run `cargo add gust`: that name belongs to an unrelated crate.

A kernel runs in one of two ways (D44, D45). During development it is compiled at run time through Slang, which needs
the pinned Slang release and a native helper (set up below). In a release build it was compiled ahead of time by
`cargo gust build` and is embedded from the committed `gust-artifacts/` directory, so the release binary needs neither
Slang, nor the helper, nor `cargo-gust`.

### Set up the tools

```sh
cargo install cargo-gust --locked --version "~0.2"
cargo gust slang install        # downloads Slang 2026.23.1, checks its SHA-256, unpacks it into the cargo home
cargo gust slang build-helper   # compiles the native reflection helper against that Slang and prints its path
cargo gust doctor               # names whatever is still missing
```

`cargo install` needs no environment variable. Slang is downloaded from its own release page and never shipped inside
the crates ([licence notes](docs/development/LICENSES-SLANG.md)). `build-helper` compiles one C++ file, so it needs a
C++ compiler: MSVC on Windows, g++ or clang++ elsewhere. Only the development path and the author who runs
`cargo gust build` need the last three commands; a release build of your crate, and the people who run it, need none
of this.

The run-time compiler and `cargo gust` look in that cache themselves: `slangc` from the install, then the first one on
`PATH`, and the helper that `build-helper` wrote, so no environment variable is needed. `GUST_SLANG_HOME` moves the
cache, and `GUST_SLANG_REFLECT` names another helper. Tools that do not know the cache, such as `cargo xtask` in a
checkout of this repository, take the first `slangc` on `PATH`; `cargo gust slang locate` prints the `slangc`, and its
folder goes there:

```sh
export PATH="<the folder of the slangc that `cargo gust slang locate` prints>:$PATH"
```

In PowerShell write `$env:PATH = "<folder>;$env:PATH"`.

### A first program

Make a binary crate (`cargo new hello-gust`) and give it this `Cargo.toml`. The `Cargo.toml` and `src/main.rs` blocks of
this section are the recipe that `cargo xtask check-release` builds from the packaged crates; its full mode also runs
them on a GPU.

```toml
[package]
name = "hello-gust"
version = "0.1.0"
edition = "2024"

[dependencies]
gust-compute = "0.2"
gust-compute-wgpu = "0.2"

[features]
# Run-time compile through the Slang toolchain, for development only (`cargo run --features gust-dev`).
gust-dev = ["gust-compute-wgpu/slang-runtime"]
```

`gust-dev` is a feature of your own crate that turns on the backend's run-time compiler, and it has to be your own
feature. A `slang-runtime` feature on the dependency line makes `cargo build --release` fail, because a release build
refuses the run-time compiler (D68). One on a `[dev-dependencies]` entry never reaches `cargo run`, which then stops
with "built without the `slang-runtime` feature". The dependencies say `0.2` and nothing more: the library crates pin each other to one exact
version, so a range cannot mix two releases.

And this `src/main.rs`:

```rust
use gust::gpu_module;
use gust_wgpu::{GpuBufferAccess, HeadlessDevice};

#[gpu_module]
mod vector_add {
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn add(
        id: SV_DispatchThreadID,
        a: StructuredBuffer<float>,
        b: StructuredBuffer<float>,
        mut out: RWStructuredBuffer<float>,
    ) {
        let i = id.x;
        if i < out.len() {
            out[i] = a[i] + b[i];
        }
    }
}

fn main() {
    let a = [1.0f32, 2.0, 3.0, 4.0];
    let b = [10.0f32, 20.0, 30.0, 40.0];
    let device = HeadlessDevice::new().expect("a Vulkan compute adapter");
    let ga = device.create_typed_buffer("a", &a, GpuBufferAccess::ReadOnly);
    let gb = device.create_typed_buffer("b", &b, GpuBufferAccess::ReadOnly);
    let out = device.create_typed_buffer("out", &[0.0; 4], GpuBufferAccess::ReadWrite);
    vector_add::add::dispatch(&device, 4, &ga, &gb, &out).expect("dispatch");
    let result = device.read_typed_buffer(&out).expect("read back");
    println!("hello-gust: {result:?}");
}
```

### Run it while you develop

```sh
cargo run --features gust-dev
```

The first call of the kernel compiles it through Slang, so this needs the tools set up above (no
environment variable) and a Vulkan compute adapter (see "Platforms"). It prints `hello-gust: [11.0, 22.0, 33.0, 44.0]`.

### Build it for release

```sh
cargo gust build -p hello-gust    # compiles the kernels with Slang, verifies them and writes gust-artifacts/
cargo build --release
./target/release/hello-gust       # target\release\hello-gust.exe on Windows
```

A release build with `GUST_PROFILE` unset is the strict `native` profile (`web` on wasm32): every GUST kernel needs
its artifact, and the binary holds no Slang bridge (the build profiles are described under "Try it"; unless
`cargo-gust` is listed as a dependency, which cargo flags as invalid: that build is `dev`, D117). Commit
`gust-artifacts/`; `cargo gust check` fails when it no longer matches the sources. The first `cargo gust build` of a
crate runs `cargo clean -p` for it once and says so.

### Renamed dependencies and name clashes

The macro writes `::gust::` and `::gust_wgpu::` paths into your crate, and they resolve because the libraries are
called `gust` and `gust_wgpu`. Two things follow.

- If you rename a dependency in your manifest, for example `g = { package = "gust-compute", version = "0.2" }`, add
  `extern crate g as gust;` at the root of your crate. If `gust-compute-wgpu` is renamed too (say to `gw`), also add
  `extern crate gw as gust_wgpu;`. A doctest that uses `#[gpu_module]` needs the same lines inside it. The crate-path spike
  (D106) built and ran a consumer with one and with both dependencies renamed this way, on the GPU, and passed such a
  doctest.
- Two direct dependencies whose library is called `gust` cannot be used together: `gust-compute` and the unrelated
  crate `gust`. Cargo resolves them, but rustc stops at the first `use gust::...` with `error[E0464]: multiple
  candidates for rmeta dependency gust found`. The remedy is to rename the other dependency with `package =` in your
  manifest; the spike measured the error, not that remedy. With a stand-in crate named `gust` (the real one does not
  build on current stable for an unrelated reason), a transitive dependency on it built, and `cargo doc` of both only
  warned about an output filename collision.
- A crate that reaches `gust` only through another crate (the other one says `pub use gust;`) has no `::gust` of its
  own: name the path with `#[inner::gust::gpu_module(crate = ::inner::gust)]` (or `gpu_fn`), in either order with `route = ".."`, or with
  `crate(::inner::gust);` as one of the clauses before the loop of `par_for!` (any order, each at most once). The
  macro then rewrites each `::gust::` of its output that begins a path to that path: one after a path segment (as in
  `::inner::gust::`) or in a qualified path (`<T as X>::gust::`) is left alone; one after a keyword, `->`, a lifetime or
  the end of generics (`impl<T> ::gust::Tr`) is rewritten, and so is one after a `>` with no `<` before it in the same
  group, and so are tokens you wrote yourself that spell one. A `::gust` right after any other `>` is left as written,
  which includes a comparison when an earlier `<` (an operator too, in this or an earlier statement of the block) is
  still unmatched, as in `a < b && d > ::gust::K`: rustc then reports E0433 for it, and `d > (::gust::K)` avoids that.
  Spacing is ignored (`S<T> ::gust::x` and `S<T>::gust::x` are alike). The `::gust_wgpu::` paths
  stay literal, so the function form, `#[gpu_fn]`, and `par_for!` still need a direct dependency on `gust-compute-wgpu`;
  the module form does not. `tests/reexport` compiles all four forms this way.

## Routing kernels to the CPU or the GPU at build time

A kernel crate declares route tags in its `Cargo.toml`, and a module opts in with `#[gust::gpu_module(route = "physics")]`:

```toml
[package.metadata.gust.routes]
physics = { targets = ["gpu", "cpu"], default = "gpu" }
"physics.broadphase" = {}          # a child tag follows an entry or a default of its parent
```

The application that builds the crate chooses, in a `gust.toml` beside the `Cargo.toml` of the package that `cargo gust`
works on. The key is the Cargo package name and the tag, the value is `"gpu"`, `"cpu"` or a table keyed by build profile:

```toml
[routes]
"kernel-lib::physics" = "cpu"
"kernel-lib::physics.broadphase" = { native = "gpu", web = "cpu" }   # dev uses the native key
```

`cargo gust run` and `cargo gust test` are `cargo run` and `cargo test` with the variables set: they are the driver's
commands that compile a binary, and they read the `gust.toml` beside the package they build (the application). `cargo gust
build` and `cargo gust check` are the artifact exporter and its checker: they read the `gust.toml` beside the package they
work on, which is usually the kernel crate (`cargo gust build -p kernel-lib` does not read the application's file), and
they set the same variables on the `cargo check` that collects the kernels. All four check every entry against what the
crates of the build declare, and give cargo one variable `GUST_ROUTE__<package>__<tag>` per declared tag.

`run` and `test` pass every other argument to cargo unchanged. They read the build profile from `GUST_PROFILE`, else
from `--release` and `--target wasm32...` (set `GUST_PROFILE` when a custom cargo profile decides it), and
`--features`, `--all-features`, `--no-default-features`, `--locked`, `--frozen`, `--offline` and `--config` also go to
the `cargo metadata` call that reads the declarations. `--workspace` and `--all` are refused when any member they
select (all, less the `--exclude`d ones) has a `gust.toml`, which the error names (the driver routes one package at a
time; name one package with `-p`), and pass through unchanged when no selected member has one. The same check applies
with no `-p` at a workspace root whose default members are several packages (a virtual root, or `default-members`),
where plain cargo builds all of them.

The resolved table, with the level that decided each tag (`profile`, `entry`, `default` or `fallback`), is written to
`gust-artifacts/routes.json` by `build`, `run` and `test`. It is a build output that changes with the profile, so ignore
it in git; without a `gust.toml` the driver removes an old one. A summary of one line per tag goes to standard error, with
a note when a `GUST_ROUTE__*` variable you set differs from the driver's value or matches no declared tag (the driver's
value wins). The order is the one the `#[gpu_module]` macro uses: under `GUST_PROFILE=cpu` every tag goes to the CPU; otherwise
the nearest `gust.toml` entry, then the nearest `default` in the declarations, then the GPU.

A mistake (an unknown tag, a target outside the tag's `targets`, two packages whose names give one variable) is an
error with file, line and tag before cargo builds (`cargo metadata` runs to read the declarations). A route that names
a capability profile is refused in this release. Two versions of one package share their variables, so they are
accepted only when their whole `routes` tables are equal (`targets` compared as sets); otherwise they are refused
(unify the versions). Two limits of the checks: a tag's own entry is checked against its `targets` for every profile
key, but an entry a child inherits from its parent only for the build's profile (`"solver" = { web = "cpu" }` passes
under `dev` and fails under `web`); and every package of the build that declares routes is validated, even one whose
tags the application never uses, so a malformed declaration in a dependency fails every `cargo gust` command that has
a `gust.toml`.

Without a `gust.toml`, nothing changes and plain cargo's rules apply. Plain `cargo build` sets no variable, and no
`cargo gust` command yet builds a routed release binary: only `run` and `test` compile a binary under the driver.
Changing the `gust.toml` rebuilds the crates that use a tag, in both directions (measured by `cargo xtask
check-routing`: a route that goes from unset to set recompiles too).
A route flip is a call-site change when a kernel call names its device: a kernel routed to the CPU is called on
`CpuDevice` and one routed to the GPU on `HeadlessDevice`, and only the generated element-wise map (`name::map`) is
the same on both ("Code built against `release/0.1`"). A `gust::routed::RoutedDevice` (M9, D165) is the exception: one
handle whose calls run each kernel on the target its build resolved, so the same call-site source covers a flip
(storage-buffer kernels only, and not with a GPU on wasm32; see `gust::routed`).
`cargo xtask check-routing` is the evidence (see the command table near the top); everything it runs but its `gpu`
case is `Cpu` evidence.

## Platforms

- **Supported:** Vulkan on Windows and Linux. The native backend asks wgpu for Vulkan only, so
  `HeadlessDevice::new()` needs a Vulkan compute adapter. In the browser the backend uses WebGPU through
  `wasm32-unknown-unknown` (`examples/web-vector-add` and `examples/web-batch-frames`, the two pages of `cargo xtask check-web`, and
  `gallery/web-hello`, a second page that `cargo xtask check-gallery` runs through the same runner; both use the strict
  `web` profile). A browser cannot block: the generated `map` and `map_on` are not emitted on `wasm32` (use
  `map_async`; `map_gpu` and `map_gpu_on` exist there and return once the work is submitted), and the generated
  `dispatch` exists there but returns its wait error after submitting.
- **Subgroups (M8):** a `+subgroups` build needs a Vulkan adapter that offers subgroup operations. Its tests ran on the
  RTX 5090 (subgroup size 32) and on lavapipe in CI (size 8), the two m8.z forms of `subgroup_broadcast`
  included (gpu-software run 42573264225, `dev+subgroups` step); the Radeon 890M is a spike and `gust-algo`
  observation, not a test run
  ([SEMANTICS](docs/SEMANTICS.md)). In the browser `web+subgroups` is refused at build time, and a device
  opened with a capability there is `Error::MissingCapability`: wgpu 30.0 cannot request the feature, so a web
  build runs the portable body. `check-web` shows that refusal in Chrome 156; it says nothing about the adapter.
- **Not supported as of 0.2.0:** macOS and Metal (no Metal backend is compiled), and DX12 is not claimed (the spike
  S3 probe ran DX12, but `gust-compute-wgpu` does not compile it). Software adapters such as Mesa lavapipe run the GPU
  tests in CI as `Gpu (software)` evidence; they are not a target.
- **CPU:** a `GUST_PROFILE=cpu` build contains no GPU runtime and runs the kernels as plain Rust (see "Try it").
- **SPIR-V:** SPIR-V is exported (`cargo gust build --format spirv`) and validated with `spirv-val` when that is on
  `PATH`; the runtime executes the WGSL by default. The opt-in `spirv-route` feature (the paragraph near the top, D172
  and D174) builds Vulkan compute and pixel pipelines from slangc's own SPIR-V instead (wgpu passthrough) and falls back
  to WGSL, recording the reason in `HeadlessDevice::route_events`, on any other backend, on a device without passthrough
  shaders, for a precompiled WGSL artifact (so a `native` or `web` build, which has no run-time compiler, never takes
  the route) and for a module with push constants. The measurements of the route name the RTX 5090 and the Radeon 890M
  ([SEMANTICS](docs/SEMANTICS.md) section 15). Mesa lavapipe ran the route's tests in CI (the `spirv-route`
  workflow, not a required check; its first green run, 43561965483, ran the route tests and the coretests with
  `GUST_REQUIRE_SPIRV_ROUTE=1`, so no route test passed by falling back to WGSL). The earlier run had one failing test
  target, the scalar coretests, where `(x as f32) as i32` for `x = 16777217` and `-16777217` gives `x` itself and
  not the neighbour Rust gives (the WGSL route on lavapipe is right).
  That is a documented limitation, not chased (SEMANTICS section 15); no other adapter is measured.
- **Known issue: an NVIDIA driver defect on the default WGSL route (D168, D169).** On the NVIDIA GeForce RTX 5090
  through Vulkan, driver 610.88, a function-scope array in a kernel has one or more elements read as 0 after an element
  at a dynamic index is loaded and written back with a value the driver can prove unchanged (`a[k] -= 0`, `a[k] = a[k]`,
  or an operand that folds to 0). Arrays of length 3, 4, 5, 8, 16 and 17 whose elements hold one value were measured to fail;
  length 2 never did, and programs that write a real change are not affected ([SEMANTICS](docs/SEMANTICS.md), section
  7, has the full pattern). The generated Slang, WGSL and SPIR-V are correct and the AMD Radeon 890M computes Rust's
  values, so GUST does not refuse the form. This was measured on one device and driver and has not been run on another
  NVIDIA architecture. The opt-in cure is the `spirv-route` feature: with the route taken the defect did not reproduce
  on the RTX 5090. It needs run-time compilation and Vulkan, so a shipped `native` or `web` build, or a kernel with a
  precompiled artifact, stays on the WGSL route and can meet the defect where the pattern occurs. The route has its
  own documented result differences (SEMANTICS section 15).

## Stability

GUST is an experimental compiler and prerelease: no release line is maintained, and a first public release waits for
maturity (D226; nothing is published, and a 0.1.0 was prepared and never published). This is the promise it will
carry. It follows SemVer for 0.x (D111): a change
that breaks existing code bumps the minor version (0.2 to 0.3), and a patch release only adds or fixes: a construct may
be added to the `#[gpu_module]` language in a patch and is refused only in a minor. The four packages are released together at
one version and depend on each other with exact versions, so upgrade them together. Each release is described in
[CHANGELOG](CHANGELOG.md). GUST is pre-1.0: nothing here promises that the API stops changing between minors, only how a
change is made and announced.

The promise covers:

- the public API of `gust-compute` and `gust-compute-wgpu`: every item that is not `#[doc(hidden)]`, including
  `#[gpu_module]` and `par_for!`, the typed call surface, the buffer, device and map types, the CPU runtime and the artifact types. Every public enum is `#[non_exhaustive]`
  except `MatrixLayout` and `Access` (`gust-compute`) and `TransferDirection`, `GpuBufferAccess` and the binding enums
  (`gust-compute-wgpu`), which are closed sets, and the uninhabited marker types, which have no variants: a
  `#[non_exhaustive]` enum may gain variants, so match it with a wildcard arm. A minor bump may grow `Access` (a
  write-only access, say);
- the `#[gpu_module]` language: the set of accepted constructs with their lowering contract ([SEMANTICS](docs/SEMANTICS.md));
- the commands of `cargo-gust` and the lines they print, which scripts and CI read (the output of `cargo gust fusion` is
  excluded: it is a report for people, and its wording, layout and files may change);
- the file formats: `gust-artifacts/manifest.json` (schema 4, with `split_of` linking a grid kernel's split artifact
  to its body), the record files (schemas 5 and 6) and the reflection records
  (schemas 1 to 4); a newer release reads every older schema (D82, D89, D91, D139);
- `gust.toml`, the `[package.metadata.gust]` table and `GUST_PROFILE`'s grammar including the `+capability` suffix;
- the modules `gust::capability`, `gust::limits`, `gust::target`, `gust::routes` and `gust::routed` (`RoutedDevice`
  and its buffers, D165), the hidden marker `gust::target::GpuKernel` with the line that a hand-written `Kernel` adds
  (below), the `spirv-route` items `Route`, `RouteEvent`, `HeadlessDevice::route_events` and `SPIRV_ROUTE` (D172,
  D174), and the array layout kinds (`TypeLayoutKind::Array`, `ReflectedTypeKind::Array`, `TypeLayout::array`, D159);
- the diagnostic codes, `GUST-E....` ([DIAGNOSTICS](docs/DIAGNOSTICS.md)): a code keeps its meaning, the message text
  may be reworded; a code is never renumbered after the first release (D33);
- two Cargo features, by name and meaning: `slang-runtime` (run-time compilation; off by default) and `spirv-route`
  (the opt-in SPIR-V route; off by default, Vulkan only, D172). The behaviour of `spirv-route` may change in a minor
  release, its name does not. No other feature is promised;
- seven environment variables: `GUST_PROFILE` (its grammar), `GUST_SLANG_HOME`, `GUST_SLANG_REFLECT`, `GUST_ROUTE__*`,
  `GUST_CPU_THREADS`, and `GUST_EXPORT_DIR` and `GUST_ROUTED_PROFILE`. The last two are set by `cargo gust` for the
  macros of the crates it builds (a protocol between an installed `cargo gust` and a project of another version): do
  not set them yourself.

It does not cover the support surface, which is public only because generated code or `cargo-gust` needs it:
`gust::profile`, `gust::spirv`, `gust::slang::probe`, `gust_wgpu::render_wgpu_source`, the `__gust_*` names that the
macro emits, the hidden `descriptor;` form of `par_for!`, the internal `cargo-gust-bridge` feature and
the toolchain support (the rules for finding Slang that `cargo-gust` shares with the run-time bridge, D109). It does
not cover either:

- the other `GUST_*` environment variables: `GUST_SPIRV_ROUTE_LOG` and the ones that only tests read;
- the Slang text of a kernel: the content key of a precompiled artifact may change in a minor release (B4 did), while a
  patch release keeps committed artifacts valid;
- the guide modules `gust::guide` and `gust_wgpu::guide` and the chapter modules inside them, which are the only
  documentation-only modules: their chapter set may change, the guide modules hold nothing but empty chapter
  modules, and the chapter modules hold only documentation;
- the `cargo xtask` commands and the evidence tiers, which belong to this repository and are not published.

The minimum Rust version is 1.90 for the 0.2 line ("Minimum Rust" below). The promise is that the four crates build on
that toolchain with the dependency versions available at publish time (the `msrv` CI job and a build of the
`hello-gust` fixture on 1.90 without a lockfile check it). A later dependency release that raises its own minimum Rust
is outside the promise, and is answered by a patch that caps the range when the resolver cannot route around it.
Raising `rust-version` is a minor release, never a patch. A Slang pin bump is a minor release when it changes the key of a committed artifact (the bump from 2026.20 to 2026.22
did), and the CHANGELOG entry names the pinned Slang version. The platforms are Vulkan on Windows and Linux and
WebGPU in Chrome ("Platforms"); nothing else is claimed (D112).

`pixel` kernels, `Shape` and the texture and sampler types are in the published surface and under the promise above, so
a 0.x release may change them like the rest. Their evidence is narrower than the rest: a GUST `pixel` or texture kernel
has run on one hardware adapter, the RTX 5090 (Vulkan), and on the lavapipe software adapter, and on no other hardware.
Headless Chrome on that same NVIDIA GPU has run a `pixel` kernel and no texture kernel. Another vendor's GPU, or a
phone, may show a difference the tests have not seen ([Shapes](#shapes-grid-and-pixel) lists what has run).

### Code built against `release/0.1`

This section is for code built against the branch `release/0.1` or this repository's earlier history. It is not an
upgrade guide for registry users: 0.1.0 was never published, and no release line is maintained (D226), so there is
nothing to upgrade from on crates.io. Against `release/0.1`, 0.2.0 has seven listed breaks, B1 to B7. B1 to B4
came with M8 and M9: B1, in two parts (the descriptor constructor and setters, and the `GpuKernel` bound), which is the
last one of its kind; B2, reserved subgroup function names; B3, recursion refused; and B4, more renamed names. The API
audit of m10.api1 added B5 to B7 (record structs and `Route` marked `#[non_exhaustive]`, three more structs likewise,
and two items hidden from the docs). The [CHANGELOG](CHANGELOG.md) lists all seven with their
migrations. The rest of M8 and M9 only adds (the CHANGELOG has the full
list; the `semver` CI job that covered the public API against that branch is retired, D226).

- **B1, part 1: `KernelDescriptor` is `#[non_exhaustive]`.** A struct literal, or a struct update from a base value, no
  longer compiles outside `gust-compute`, because the descriptor gained `variant`, `requires` and `target`. Build one
  with `KernelDescriptor::new(module, name, entry_point, workgroup_size, parameters, slang_source)`, which sets the grid
  shape, no capability and the GPU target, and change a field with its `with_*` setter (`with_shape`, `with_source`,
  `with_artifacts` and the others). A later field is not a break again. Kernels written with `#[gpu_module]` need no change.
- **B1, part 2: the `GpuKernel` bound.** A hand-written `Kernel` implementation that runs on `HeadlessDevice` also adds
  one line, `impl gust::target::GpuKernel for MyKernel {}`; without it the call is an E0277 that says the device
  cannot run the kernel. The semver tool does not list that line, because the marker is `#[doc(hidden)]`.
- **B2: subgroup names are reserved (GUST-E0745).** A function of a `#[gpu_module]` module can no longer be named like one of
  the 21 subgroup operations (`subgroup_add`, `subgroup_size` and the rest); the call of such a name is that operation.
  Rename the function. The macro makes this check, so the semver tool cannot list it.
- **B3: recursion is refused (GUST-E0120).** A cycle in the module's call graph, built from names (`f(..)`, `x.m(..)` to
  every method named `m`, `S::f(..)`), is an error wherever the module is validated, also in a module routed to the CPU
  and in a helper that was never dispatched, which 0.1.0 let through. Rewrite the recursion as a `for` loop with a fixed
  trip count, and rename a method that calls another struct's method of the same name.
- **B4: more names are renamed in the Slang text.** `Tuple`, `makeTuple`, `this`, `interface`, `extension` and the 46
  names of Slang's standard interfaces (`IFloat`, `IInteger`, `__BuiltinType` and so on) are emitted as
  `__gust_r_<name>`, like the other reserved
  names (D81), wherever a user name has that spelling (a struct, field, local, helper or parameter). Source needs no
  change, but such a module gets another Slang text and so another content key: run `cargo gust build` again and
  commit `gust-artifacts/` (`cargo gust check` fails for the stale artifacts until you do).
- **A route flip is a call-site change (documented, not a
  break).** Routing sends a kernel to the CPU or the GPU for a whole build (see "Routing kernels to the CPU or the GPU
  at build time"), and a typed call names its device. A kernel routed to the CPU has no `GpuKernel` impl, so its
  `HeadlessDevice` calls stop compiling (E0277) and its `CpuDevice` calls start to; flipping the route back reverses
  both. Only the calls of a generated element-wise map (`name::map`) do not name a device and are the same on either
  target. No 0.1.0 kernel is routed, so none breaks. The device handle that follows the route is
  `gust::routed::RoutedDevice` (M9, D165), an addition.
- **A new dependency.** `gust-compute-macros` depends on `toml` 1 (no default features; `std` and `parse`) to read
  `[package.metadata.gust]`, which adds four more crates to a build of `gust-compute`: `toml_parser`, `toml_datetime`,
  `serde_spanned` and `winnow`. All five are MIT or Apache-2.0 (`winnow` is MIT) and declare a minimum Rust of 1.85
  or lower, under the workspace's 1.90. The reason is that `cargo publish` rewrites a manifest (headers for inline
  tables, literal strings), so a hand-written reader of the source form would refuse the form a published crate
  carries.
- **Changed behaviour.** `DeviceOptions::default()` and `HeadlessDevice::new()` now request
  `gust::capability::enabled()`. In a build without a capability that is the empty set, as before; in a `+subgroups`
  build they open a device with the feature, or fail with `Error::MissingCapability`. The pinned Slang is 2026.23.1
  (D150); `cargo gust check` refuses artifacts built with an earlier pin (2026.20, for the 0.1 line) until `cargo gust build` is run again.

## Minimum Rust

The minimum Rust version is 1.90 (`rust-version` in all four packages, D30). The `msrv` CI job runs `cargo check
--workspace --all-targets --locked` on exactly 1.90.0, so it shows that the code type-checks there; it runs no tests.
The release checklist makes that job a required check on `main` ([RELEASE](docs/development/RELEASE.md)). The
repository's other checks run on current stable, 1.98.0 at the time of writing. A project of your own resolves its own
dependency versions, which can be newer than this repository's lockfile; if one of them needs a newer compiler, cargo
says so.

## Authoring model

The preferred source vocabulary deliberately resembles Slang (the snippet needs `cargo add gust-compute`, once a release
is published; the library is named `gust`):

```rust
use gust::gpu_module;

#[gpu_module]
mod vector_add {
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn add(
        id: SV_DispatchThreadID,
        a: StructuredBuffer<float>,
        b: StructuredBuffer<float>,
        mut out: RWStructuredBuffer<float>,
    ) {
        let i = id.x;
        if i < out.len() {
            out[i] = a[i] + b[i];
        }
    }
}
```

`#[gpu_module]` automatically imports the shader prelude. The names `float`, `int`,
`uint`, `SV_DispatchThreadID`, `StructuredBuffer<T>`, and
`RWStructuredBuffer<T>` are lightweight Rust shadow types: they let rustc parse,
resolve, and type-check the source while the macro translates the original syntax
tree to Slang.

For compatibility with the first prototype, `f32`, `i32`, `u32`, `Invocation`,
`Storage<T>`, and `StorageMut<T>` are still accepted and map to the same Slang
types. New code should prefer the Slang-shaped spellings.

The macro turns each public kernel name into a zero-sized host handle:

```rust
let descriptor = vector_add::add::DESCRIPTOR;
println!("{}", descriptor.slang_source);
println!("entry point: {}", descriptor.entry_point);
```

The source function is retained as a private Rust shadow that rustc type-checks. It
is not a public CPU execution API (there is no `.cpu(...)` wrapper). In a test build
(`cfg(test)` of the crate that defines the kernel) or a dual build (`--cfg gust_dual`,
see "Development and next milestones") the macro also emits a CPU twin that runs this
shadow body on `gust::cpu::CpuDevice`; `#[kernel(cpu = "unsupported")]` leaves a kernel
without one. A production build contains no twin. CPU comparisons in the benchmark
examples are ordinary, independent Rust implementations outside the `#[gpu_module]` module, and
they stay the expected values in tests.

A generic kernel lists the types it is built for with `instances(..)` on its `#[kernel]` attribute, and a parameter
`keys: Columns<K>` reads a group of columns as rows of a struct `K`; both contracts are in
[SEMANTICS](docs/SEMANTICS.md), sections 19 and 21.

### Shapes: `grid` and `pixel`

A kernel has a shape, which says how its elements map onto the hardware (D61, D63; `gust::Shape`). `grid`, the
default, is the compute dispatch used so far. `pixel` runs the same kind of body in the fragment stage: the host draws a
full-screen triangle, and each fragment computes one element and stores its outputs, which stay ordinary storage
buffers, at its own index. It is computation, not a graphics API: GUST owns no blend, depth or raster state. A kernel
opts in with a pin:

```rust
#[kernel(shape = pixel)]
pub fn scale(id: SV_DispatchThreadID, input: StructuredBuffer<float>, mut out: RWStructuredBuffer<float>) {
    let i = id.x;
    out[i] = input[i] * 2.0f32;
}
```

The typed `call`, `submit` and `dispatch` are the same (without the `_extent` forms), the entry point is
`[shader("fragment")]`, and `id.x` is the element index (the fragment's `y * 8192 + x`; `id.y` and `id.z` are 0).
Nothing infers a shape at run time: a kernel is `grid` unless it pins `pixel`. The classifier
(`crates/gust-macros/src/validate/classify.rs`, run in the expansion for every kernel before the profile is chosen)
works out which shapes a kernel could take, lists them in
`KernelDescriptor::compatible_shapes` (information only) and checks a pin against them. Its rules are syntactic and
conservative, and whatever it does not recognise makes a kernel `grid`-only. A kernel is `grid`-only when it:

- has workgroup memory, a barrier, `LocalId` or `GroupId`, an atomic, a storage or write-only texture, or an explicit
  `workgroup_size`;
- writes an output at an index other than its own, reads an output, does not write every output on every path (an
  `if` without `else` counts only when its condition is `own < out.len()`), or has a `return`;
- has a `mut` invocation parameter, no output buffer, or an output element that is not a `u32`, `i32`, `f32` or a 2- or
  4-wide vector of them. The map generator's and `par_for!`'s kernels are `grid`-only by these rules.

A pin the kernel cannot take is a build error that names the construct (GUST-E0723 to E0728 in
[DIAGNOSTICS](docs/DIAGNOSTICS.md)); `shape = cpu` is E0722, because `cpu` is a build target (`GUST_PROFILE=cpu`), not
a shape. The CPU twin and the `cpu` target run `pixel` kernels too.

What a `pixel` call cannot do, each refused before any GPU work: it is one-dimensional (an extent call, an indirect
launch, the one-shot `dispatch_f32` and `dispatch_u32` (deprecated) and the generated host snippet are `Error::ShapeUnsupported`);
every output is bound `Shared` (an `Independent` read-write output is `Error::ShapeIndependentOutput`); and it covers
at most 2^26 elements (`gust::PIXEL_MAX_ELEMENTS`) on every device, which `grid` does not (`DeviceLimit` named
`pixel_max_elements`). It also needs an adapter whose fragment stage can write storage buffers
(`FRAGMENT_WRITABLE_STORAGE`); a native adapter without it is `ShapeUnsupported`. In the browser wgpu reports every
such capability, so GUST cannot refuse there; what an adapter without it does has not been observed.

Evidence is narrow. On the RTX 5090 (Vulkan), `pixel`, `grid` and an independent host replay gave identical words for
`u32`, `i32`, `f32`, `Vec2` and `Vec4` outputs at sizes from 0 up to about 1.7e7 elements (the row width and its
neighbours, `8192k + 1` for k up to 1000, and the squares up to 4097^2; `crates/gust-wgpu/tests/pixel.rs`); only `u32`
also ran at the cap of 2^26. In headless Chrome 156 on the same GPU, `examples/web-vector-add` ran the pixel form at
1000 and 8197 elements and matched the host and the `grid` form bit for bit; no other browser adapter has run it. That
is evidence for those bodies, not a proof for every kernel. The contract differs by type: integer outputs are
bit-identical between the shapes, while an `f32` output keeps only the float bounds of SEMANTICS section 4, because a
device may fuse or round differently in the compute and the fragment stage, so the shapes may differ in bits (D128; the
bodies of these tests did not differ; an earlier bench body did, by up to 4 ulp on the RTX 5090). The full contract is
in [SEMANTICS](docs/SEMANTICS.md) and the evidence labels in [VALIDATION](docs/development/VALIDATION.md).

### Textures and samplers

A kernel can take 2-D textures (D64, D90) through four parameter types:

| Parameter | Access | Methods |
| --- | --- | --- |
| `Texture2D<T>` | sampled; `T` is `f32`, `u32`, `i32` or a 2- or 4-wide vector of them | `load`, `sample` (float `T` only), `width`, `height` |
| `StorageTexture2D<F>` | read-write; `F` is `R32Float`, `R32Uint` or `R32Sint` | `load`, `store`, `width`, `height` |
| `WriteTexture2D<F>` | write-only; `F` is any of the ten formats with a storage use (not `R16Float`, `Rg16Float` or `R16Uint`) | `store`, `width`, `height` |
| `Sampler` | none | the first argument of `sample` |

The formats are `R32`, `Rg32` and `Rgba32` in `Float`, `Uint` and `Sint`, the 16-bit floats `R16Float`, `Rg16Float` and
`Rgba16Float`, and the 16-bit integer `R16Uint` (`gust::texture::Format`). A 16-bit float texture is seen as `f32`, `Vec2`
or `Vec4` by a kernel and the host and stored as `f16`: sampled and a render target for all three, write-only storage
for `Rgba16Float` only. `R16Float`, `Rg16Float` and `R16Uint` have no storage use in GUST, so a kernel cannot write them
on core WebGPU and `WriteTexture2D<R16Float>` (and the other two) is GUST-E0731; the portable choices are `R32Float`,
`Rg32Float`, `Rgba16Float` and `R32Uint`. `R16Uint` is seen as `u32` and a value above 65535 keeps its low 16 bits. The
twin quantizes on write; a value representable in
`f16` is exact, other kernel stores, overflow, NaN payloads and filtered samples may differ on a GPU, a documented
limitation. A linear `sample` of a 16-bit float texture needs no device feature (the 16-bit formats filter on every
device), where one of an `f32` texture needs `float32-filterable`.
Texel addresses are `u32` and `sample` takes normalised `f32` coordinates. Three-wide texels and the other converting
formats (8-bit, normalised, sRGB) are not admitted. On the host, `gust_wgpu::GpuTexture2d<F>` comes from
`create_texture_2d` with a `TextureUse` (`SAMPLED` or `STORAGE`), and `write_texture`, `read_texture` and `read_texture_async` move texels;
`GpuSampler` comes from `create_sampler(SamplerOptions)` (nearest or linear, clamp or repeat). The twin has
`CpuTexture2d<F>` and `CpuSampler`. A typed call takes textures and samplers in parameter order, and a buffer where a
texture belongs, or the reverse, is a compile error; use and format are checked at submit. This is the host side of
`examples/texture-threshold`:

```rust
let image: GpuTexture2d<R32Float> = device.create_texture_2d(WIDTH, HEIGHT, TextureUse::STORAGE)?;
device.write_texture(&image, texels)?;
let mask: GpuTexture2d<R32Uint> = device.create_texture_2d(WIDTH, HEIGHT, TextureUse::STORAGE)?;
let bright = device.create_typed_buffer("bright", &[0u32; 1], GpuBufferAccess::ReadWrite);
threshold::mark::dispatch_extent(device, Extent::new(WIDTH, HEIGHT, 1), &image, Independent(&bright), &mask)?;
let mask = device.read_texture(&mask)?;
```

`load` and `store` are inside the exact contract; `sample` is not, and its bound is in [SEMANTICS](docs/SEMANTICS.md).
The linear bound assumes a sampler that quantises the sub-texel position and the filter weights to 8 bits, rounded to
the nearest step. No specification gives that: WebGPU states no number, and Vulkan requires `subTexelPrecisionBits` of
at least 4 in core and of at least 8 of a Vulkan 1.4 or Roadmap 2022 implementation, so the exposure is a device that
reports fewer than 8 (the value is what the device reports). The bound was measured on one adapter (the RTX 5090),
and an adapter that quantises worse can exceed the bound; the test enforces the bound and fails there. That is a known
limit of 0.2.0.

A linear sample of an `f32` texture needs the device feature `float32-filterable`, which a native
`DeviceOptions::default()` requests when the adapter has it and `HeadlessDevice::new()` and the browser do not; without
it a linear sampler in a launch that binds an `f32` texture is `Error::TextureFilter` at submit (a launch that binds only
16-bit float textures filters without it). Binding one texture to two parameters of a call is refused, and
the staged graph refuses kernels with a texture or sampler parameter. A `pixel` kernel takes sampled textures and
samplers, not storage ones. The reflection gate checks each texture binding against the compiler (schema 3 of the
helper, see [architecture](docs/ARCHITECTURE.md)).

## Running a kernel: typed calls

Typed calls are the primary dispatch path. For every kernel handle the macro generates `call`, `submit` and
`dispatch`: `call(element_count, buffers...)`
builds a reusable `gust::Call`, `submit(device, element_count, buffers...)` starts
it and returns a job, and `dispatch(device, element_count, buffers...)` runs it and
waits. The resources follow the kernel's storage and uniform parameters, one reference
each, in parameter order: a buffer for a storage parameter, and a `GpuUniform<T>`
from `create_uniform` for a `Uniform<T>` or `ConstantBuffer<T>` parameter (a texture and a sampler go the same
way for the parameters of "Textures and samplers"). Passing
a buffer where a uniform is expected, or the reverse, is a compile error (E0271).
This is `add_on_gpu` from `examples/vector-add` for the kernel above:

```rust
let a = device.create_typed_buffer("vector add a", a, GpuBufferAccess::ReadOnly);
let b = device.create_typed_buffer("vector add b", b, GpuBufferAccess::ReadOnly);
let out = device.create_typed_buffer("vector add out", seed, GpuBufferAccess::ReadWrite);
vector_add::add::dispatch(device, seed.len() as u32, &a, &b, &out)?;
let result = device.read_typed_buffer(&out)?;
```

The generated functions check these things when the program is compiled: every
argument is a buffer of the element type its parameter declares, all buffers
belong to one device type, there is one argument per storage parameter, and that
device type can run the kernel (`gust::Run`). They do not check:

- access: a read-only buffer passed where the kernel writes compiles and fails
  with a run-time error (`Error::PersistentBufferAccess`) before any GPU work;
- argument order among buffers of the same element type (two read-only `f32`
  buffers of `signal-pipeline` can be swapped without a compile error);
- which device instance a buffer came from: a buffer of another `HeadlessDevice`
  is rejected at submit.

At submit the backend also checks every binding against the kernel descriptor
(access, element layout, device instance, length) and the launch against the
device limits, before anything is compiled or encoded. One buffer may be bound
twice only when both bindings are read-only; if either side writes, the call is
rejected at run time before it writes anything.

A buffer must hold exactly `element_count` elements unless the argument is
wrapped as `Independent(&buffer)` at the call site (a settings buffer, a
reduction's input or output); the kernel must then guard that buffer with its own
`.len()`, and an empty independent buffer is rejected when the dispatch has work.

A one-word control buffer (a counter or a flag) beside an N-element buffer is the usual case. Neither pad it to N nor
split the kernel; bind it as independent in the call (which `capture` takes) and in the dispatch, and guard it in the
kernel. `capture` exists only in a test build or a dual build (`--cfg gust_dual`, see above); it and `dispatch` return
different error types:

```rust,ignore
let agents = device.create_typed_buffer("agents", &start, GpuBufferAccess::ReadWrite); // N elements
let control = device.create_typed_buffer("control", &[0u32], GpuBufferAccess::ReadWrite); // one word
let call = sim::tick::call(n, &agents, Independent(&control));
let captured = sim::tick::capture(&device, &call)?; // test or gust_dual builds only; copies the word whole, length one
sim::tick::dispatch(&device, n, &agents, Independent(&control))?;
// in the kernel: `if i < agents.len() { .. }`, and index `control` only inside `control.len()`
// (index 0 is always safe: an empty independent buffer is refused when the dispatch has work)
```

On the twin and in a replay the buffer is a whole buffer of its own length. Indexing it past its length panics on the
twin and is unspecified on the GPU (a documented limitation, D39), so the `.len()` guard is the kernel's job.

Launch limits come from the device `HeadlessDevice` opened (m7.a0, D84).
`HeadlessDevice::new()` requests wgpu's default limits, the portable ones the
browser always gets. `HeadlessDevice::with_options` takes `DeviceOptions`, whose
`LimitsPolicy::Adapter` asks for the adapter's own `max_buffer_size`, storage
binding size and workgroups per dimension; that is the native default of
`DeviceOptions::default()` and so of the process's `default_device()` (the device
of the calls that take none, such as `GpuVec::from_slice` and `par_for!` without
`on(..)`). `HeadlessDevice::with_limits` can only lower the limits to emulate a
weaker target. A launch whose workgroup size on any axis, invocations per
workgroup, workgroups per dimension, storage buffer count, binding index or
binding size exceeds them is `Error::DeviceLimit`.

Dispatch can be one-, two- or three-dimensional (exists, m7.d, D102): the typed
`call_extent`, `submit_extent` and `dispatch_extent` take an `Extent { x, y, z }`,
and the one-dimensional forms mean `Extent { x: n, y: 1, z: 1 }`. A one-dimensional
launch of a `grid` kernel is not capped by the device's workgroups per dimension
(`gust_wgpu::DEFAULT_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION`, 65 535 on default limits): since m11.g4b the host
cuts a launch that needs more into pieces, each invocation still running once with the ids of an unsplit
launch (up to `gust_wgpu::MAX_SPLIT_DISPATCHES` pieces; a staged graph node keeps the `DeviceLimit`, and so does a
kernel whose split has neither a precompiled artifact (D209) nor a run-time compiler to build it; the host never
checks an indirect dispatch's count). On both backends the invocation total, with each axis rounded up to
whole workgroups, is at most 2^32 (past it is `DeviceLimit` for
`global_invocation_id`); a zero axis dispatches nothing and returns `Ok(())`.
Staged graphs stay one-dimensional. Evidence (exists, m7.d): on the RTX 5090 a
launch of exactly 2^32 invocations is accepted and runs (the 2D launch reads back its last cell, the 3D one shows
acceptance and invocation 0), and one past it is refused; the 16x16 and 4x4x4 kernels equal a host reference on
the GPU and the twin.

`max_buffer_size` is checked before any wgpu call by the fallible allocations
(`try_create_typed_buffer`, `create_zeroed_buffer` and `GpuVec`), which return
`Error::DeviceLimit`, and an allocation the adapter cannot serve is
`Error::OutOfMemory` on native (exists, m7.a0, D84; the out-of-memory case has a unit
test only, not a hardware run). The infallible `create_typed_buffer` does not
check it.

The older slice paths (`dispatch_f32`, `dispatch_u32`, `F32Binding`, `U32Binding`) and the `*_f32_*` helpers
(`create_f32_buffer`, `read_f32_buffer` and the rest) are deprecated since 0.2.0: they still work and the typed calls
above replace them. A `BufferDispatch` built by hand is not deprecated.

## Generated Slang

The kernel above becomes source in this shape:

```slang
[[vk::binding(0, 0)]] StructuredBuffer<float> a;
[[vk::binding(1, 0)]] StructuredBuffer<float> b;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> out;

[shader("compute")]
[numthreads(64, 1, 1)]
void gpu_vector_add_add(uint3 id : SV_DispatchThreadID)
{
    uint __gpu_len_out;
    uint __gpu_stride_out;
    out.GetDimensions(__gpu_len_out, __gpu_stride_out);
    var i = id.x;
    if (i < __gpu_len_out)
    {
        out[i] = a[i] + b[i];
    }
}
```

Resource bindings are assigned in parameter order. Entry points receive a
prefixed `gpu_<module>_<kernel>` name because source names such as `step`
can collide with Slang intrinsics. SPIR-V compilation uses
`-fvk-use-entrypoint-name` so the descriptor's entry point reaches the backend.
These prefixes are not a general hygienic name-resolution system.

Buffer `.len()` calls lower to Slang `GetDimensions` queries. The helper locals are
generated per resource, so bounds checks continue to describe the actual bound
buffer rather than a separately supplied element count.

## Runtime and artifacts

`gust::slang` is the compiler bridge:

```rust
let spirv_words = gust::slang::compile_spirv(&descriptor)?;
let wgsl = gust::slang::compile_wgsl(&descriptor)?;
```

Each invocation exclusively creates an isolated temporary directory, captures Slang
diagnostics, checks SPIR-V structure, and attempts cleanup on every return path. Missing
`slangc` and compiler failures are reported as normal Rust errors.

`gust::reflect` is the layout gate. `compile_reflected` runs the native helper
(`scripts/probes/slang-layout.cpp`, built by `cargo xtask build-slang-reflect`) to
compile one entry point and reflect the identical linked program; the result carries
the artifact, its hashes, the compiler build tag, and complete layouts (`StorageV1`
buffers; schema 2 adds vectors, matrices and constant buffers, matrices column-major; schema 3 adds 2D
textures, samplers and fragment entries, and the helper writes it only when a program has one of those, so every
compute kernel over buffers still gets its schema 1 or 2 document unchanged; schema 4 adds fixed-size arrays in
structured-buffer elements, written only when a program has one, and an array in a constant buffer is refused).
`Reflection::cross_check_kernel` compares that evidence against the descriptor and
fails on any difference. The SPIR-V it produces is byte-identical to `compile_spirv`,
and its WGSL differs from `compile_wgsl` only in line endings. The older
`reflect`/`Reflection::from_json` path reads `slangc -reflection-json`, which omits
aggregate size, alignment, and stride; it remains available as explicit partial
evidence and is not used by the runtime.

The headless backend currently feeds Slang-generated WGSL into wgpu. This keeps
whole-struct copies compatible with wgpu's shader frontend; Slang-generated SPIR-V
is still a first-class export and is validated by the integration tests with
SPIRV-Tools. A future backend can consume the SPIR-V artifact directly where the
driver/API path supports the emitted instruction set.

Pipeline compilation remains lazy and cached per device. Repeated and batched
dispatches reuse:

- the Slang-generated target shader;
- the wgpu shader module;
- the bind-group layout;
- the pipeline layout;
- the compute or render pipeline.

Persistent typed buffers, heterogeneous struct/scalar bindings, batched command
encoding, asynchronous jobs, and GPU timestamp queries remain available from
`gust-wgpu`.

`StagedGraph` is the first execution-graph slice: upload, dispatch, and readback
nodes, run as one ordered submission in insertion order. The typed methods
(`write`, `run` for a typed `Call`, `run_indirect`, `read`) derive each node's
edges from the buffers it touches and the access the kernel declares: for every
buffer, the latest earlier writer, and for a buffer the node writes, every earlier
node that touched it since that writer. The set is conservative, not a transitive
reduction. Edges are derived from typed calls' declared reads and writes, never
from kernel bodies; explicit edges remain available through `upload`, `dispatch`,
`dispatch_indirect` and `readback`, which take host-declared dependencies, and
the two styles can be mixed. Execution rejects a graph, derived or declared, whose
edges do not cover the buffer hazards its nodes create (a derived node never
repairs an invalid explicit one), and the report gives upload/readback bytes, the
bytes that stayed resident, dispatch, indirect dispatch and workgroup counts, and
how many edges were derived and how many declared. This is the staged-graph
example's graph:

```rust
let mut graph = StagedGraph::new();
// `transform` and `summarize` are typed `Call`s built before the graph.
graph.write(&settings, &new_settings);
graph.run(&transform);
graph.run(&summarize);
let read = graph.read(&summaries);
let output = device.execute_graph(&graph)?;
let summaries = output.readback::<Summary>(read)?;
```

`Independent(&buffer)` at the call site opts one argument out of the shared
element-count rule for settings buffers and reductions; the kernel must then guard
that buffer with its own `.len()`. The explicit
`BufferBinding::independent_length()` does the same for hand-built dispatches.

`GpuPool<T>` is the first growable resident collection: explicit capacity, a
host-tracked logical length mirrored into a one-element count buffer for kernels,
and host-driven geometric growth that copies the live prefix GPU-to-GPU (never a
readback) and retires the old allocation behind the copy's fence. A buffer from
`create_indirect_buffer` can drive `StagedGraph::run_indirect` (typed) or
`dispatch_indirect` (explicit), whose workgroup count the GPU derives. The host
never sees that count, so it is not checked: with wgpu's default instance flags
(`InstanceFlags::VALIDATION_INDIRECT_CALL`, which `HeadlessDevice` keeps) wgpu
silently zeroes a count above the real device's per-dimension limit on Vulkan
(wgpu-core also needs the adapter's `INDIRECT_EXECUTION` and `COMPUTE_SHADERS`
downlevel flags, which Vulkan adapters set); without that
flag the count reaches the GPU unvalidated. A limit lowered with `with_limits` does
not apply to it, and the kernel that writes the arguments must clamp. See the contract in
[docs/ENGINE_HURRICANE.md](docs/ENGINE_HURRICANE.md).

## Element-wise maps

`#[gpu_fn]` on a free function of scalars (or vectors) generates the kernel, the buffers, the bounds handling and the
dispatch of an element-wise call (D60). The function stays an ordinary Rust function; its module of the same name
holds the calls (this snippet needs `cargo add gust-compute` too, once a release is published):

```rust
use gust::{gpu_fn, map::Broadcast};

#[gpu_fn]
pub fn saxpy(a: f32, x: f32, y: f32) -> f32 { a * x + y }

let out: Vec<f32> = saxpy::map(Broadcast(2.0), &xs, &ys)?;          // host slices in, a Vec out
let on_device = saxpy::map_gpu(Broadcast(2.0), &gpu_xs, &gpu_ys)?;  // GpuVec in, GpuVec out, no read-back
```

`map_on` and `map_gpu_on` take a device explicitly, and `map_async` and `map_on_async` do not block (in the browser
the blocking `map` and `map_on` are not emitted). Mismatched lengths are an error, never a truncation. The example
`examples/map-chain` runs three such maps as a resident chain and as host-slice calls.

Map is for resident chains and compute-dense functions. For a cheap function (one multiply-add per element) a map over
host slices did not beat the CPU at any size measured, up to 4.2e6 elements; the planning break-even of the design study
was about 1e7 elements.

These are M7 measurements that predate the release hold (D189); the review decides whether they stay.
Measured 2026-11-04 on an NVIDIA GeForce RTX 5090 (Vulkan) with 24 logical cores, release build with
`-C target-cpu=native`: two runs of an out-of-repository probe (`plans/m7/probe/a2` of the work area) built against
`ea258f9`, in a quiet window (no other build, test or GPU job of this project ran; the GPU was at 0 % before each run).
3 warm-up and 11 timed rounds per cell (5 at 4.2e6), the backends interleaved per round, median of the timed rounds;
each result gives run 1 / run 2. Every map time includes the zero-fill of the map's output buffer, which the generated
call does before the kernel runs; "faster than the CPU" below means a time under 0.9 of the best CPU form (one thread,
or rayon on 24 threads):

| Measurement | n | Result (median, run 1 / run 2) |
|---|---|---|
| map over host slices (`a + b`) versus a hand-written typed dispatch | 1e3 to 4.2e6 (six sizes) | map / hand 0.93 / 0.90 at 1e3, 0.88 / 0.93 at 1e4, 0.84 / 0.89 at 6.6e4, 0.83 / 0.72 at 1e5, 0.64 / 0.64 at 1e6 and 0.61 / 0.62 at 4.2e6; at 4.2e6 map 13.5 / 13.1 ms and hand 22.3 / 21.0 ms (map reuses pooled buffers, the hand-written path allocates three per call) |
| resident three-step chain versus the same chain over host slices | 1e3 to 4.2e6 (six sizes) | host slices / resident 1.54 / 1.32 at 1e3, rising to 2.59 / 2.49 at 1e6 and 2.86 / 2.79 at 4.2e6 (resident 10.5 / 10.7 ms, host slices 30.1 / 29.9 ms) |
| per-call floor (whole call, host slice in, `Vec` out) | 1 / 256 | 0.33 / 0.36 and 0.30 / 0.33 ms (minimum 0.22 to 0.23) |
| break-even, 1 multiply-add per element | up to 4.2e6 | none: map takes 1.97 / 2.00 times the best CPU time at 1e6 and 2.92 / 2.99 at 4.2e6 |
| break-even, 64 multiply-adds per element | 1e3 to 4.2e6 | map is faster from 1e4 (0.79 / 0.58 of the best CPU time) to 1e6 (0.27 / 0.29) and slower at 1e3 (4.24 / 3.07); at 4.2e6 it is not faster (1.36 / 0.97): map takes 70.0 / 50.9 ms there against 4.0 / 4.4 ms at 1e6, three to four times linear scaling, also seen in the smoke run of 2026-11-03 and not explained |
| break-even, 256 multiply-adds per element | 1e3 to 4.2e6 | map is faster from 6.6e4 (0.37 / 0.15 of the best CPU time) to 4.2e6 (0.40 / 0.37); at 1e4 the runs disagree (1.24 / 0.60) and at 1e3 it is not faster (2.08 / 1.02) |

What the runs checked: for the rows that compare map with hand-written code and with the CPU (the first and the
break-even rows), one call per cell was compared with the plain Rust function on the CPU (the dense loops with a
tolerance of 1e-4 that is not derived), not every timed result. The resident-versus-host-slices row compared the two GPU
chains with each other only, and the per-call floor row checked nothing.

A function may also return a flat tuple of 2 to 8 elements, and the map then returns one vector per element; the
contract is in [SEMANTICS](docs/SEMANTICS.md), section 1.

## `par_for!`

`gust::par_for!` runs a dialect body once for every index of a one-, two- or three-dimensional range that starts at 0
(exists, m7.p, D103). It is a function-like macro, not an attribute; the bindings are an explicit typed list:

```rust
gust::par_for!(on(device); (x, y) in (0..w, 0..h), [img: &[f32], out: &mut [f32], w: u32] {
    out[y * w + x] = img[y * w + x] * 0.5;
})?;
```

`i in 0..n`, `(x, y) in (0..w, 0..h)` and `(x, y, z) in (0..w, 0..h, 0..d)` give the arity. A binding is `&[T]`,
`&mut [T]`, `&GpuVec<T>`, `&mut GpuVec<T>` or a scalar (`u32`, `i32`, `f32`, `bool`). `on(device);` names the
device (without it the call opens the process's default device) and `workgroup_size(x, y, z);` overrides the
defaults (256x1x1, 16x16x1, 8x8x4). The call is blocking and returns `Result<(), gust::map::Error>`.

- The body is validated as a `#[gpu_module]` kernel (the same dialect and codes), and the macro adds a bounds guard on all
  three axes, so a workgroup larger than the loop runs nothing outside it. A zero extent returns `Ok(())` without a
  launch; an extent past `u32` or past the 2^32 invocation cap (D102) is an `Err` before any device work.
- Every buffer is an independent binding, and the iterations run in no defined order. A body whose iteration reads what
  another writes is a user error that nothing diagnoses ([SEMANTICS](docs/SEMANTICS.md)).
- Bodies that are equal after lowering share one generated kernel and one artifact. Under `GUST_PROFILE=cpu` the loop
  runs sequentially in ascending index order.
- Evidence (exists, m7.p): 26 tests (14 on the RTX 5090 and 12 on the CPU twin) run ten calls against independent
  host references (1D, 2D, 3D, extents off the workgroup, zero and over-cap extents, scalars, the default device,
  resident `GpuVec`); a Slang golden, byte goldens of the export records and a cpu-target case run without a GPU.
  `gust-wgpu/tests/par_for.rs` and `tests/fixtures/par_for.rs` hold them.
- Not yet: `cargo gust doctor` and `check` list only the first call site of a body, the naga layout gate skips
  `par_for!` kernels, and the over-cap error is `map::Error::Device` rather than a variant of its own.

## Tasks and batches

`gust::gpu_task!` is the stage form of a kernel: it hands its result back as a value (a fresh `Vec`) instead of
filling a buffer you own, or updates one slice in place. `gust::gpu_batch!` seals several stages into one batch: its
build block runs once and declares the buffers, the parameters and the stages, and the batch then runs as frames,
each frame one queue submission on the GPU device whose tickets read the results back. Its options are `on(..);`,
`in_flight(n);`, `fuse(on|off|auto);` and `crate(..);`. A stage can also be counted, a scatter, an atomic
accumulation or a deferred last-writer store; the guide has each. Chapter 5 of the guide (`gust::guide`) teaches both.

## Workgroup memory and barriers

A kernel can declare workgroup memory and synchronise a workgroup (exists, m7.g1, D100 and D101):

```rust
#[kernel(workgroup_size(256, 1, 1), cpu = "unsupported")]
pub fn block_sum(
    id: SV_DispatchThreadID,
    lid: LocalId,
    gid: GroupId,
    input: StructuredBuffer<f32>,
    mut partial: RWStructuredBuffer<f32>,
    mut scratch: Workgroup<[f32; 256]>,
) { /* write scratch[lid.x], workgroup_barrier(), a tree of rounds, partial[gid.x] = scratch[0] */ }
```

- `Workgroup<[T; N]>` is a kernel parameter (not a local, field or helper parameter) and becomes a `groupshared` array
  of the entry point; `N` is a nonzero literal, `T` a scalar or vector, and all of a kernel's arrays together are at
  most 16 KiB (E0718). Its contents start unspecified, so a kernel writes an element before it reads it.
- `LocalId` and `GroupId` (also spelled `SV_GroupThreadID` and `SV_GroupID`) are derived from the dispatch id and the
  workgroup size as `id % size` and `id / size` per axis.
- `workgroup_barrier()` is a statement, allowed only at the top level of the kernel body or of a top-level literal-range
  `for`, because every invocation of the workgroup must reach it (E0414). A kernel with a barrier has no `return`, no
  `break` or `continue` in a loop that holds a barrier, and no labelled jump or `?` (E0415, E0416).
  Helpers cannot take `Workgroup` (E0119). A barrier orders one workgroup only; nothing orders different workgroups.
- Such a kernel has no CPU twin: it must say `cpu = "unsupported"` (E0717), and `cpu = "lockstep"` is rejected (E0709).
  No CPU strategy for barrier kernels exists: a threaded lockstep twin measured about 2.9 ms per barrier round of 256
  threads, 102 to 104 s for a block reduce over 1e6 elements, so the lockstep twin was dropped (D118). Under
  `GUST_PROFILE=cpu` such a kernel has no `Run` implementation.
- Evidence (exists, m7.g1): on the RTX 5090 a 256-wide block reduce equals an integer host sum bit for bit at 1, 255,
  256, 257 and 65 537 elements, every invocation's ids equal `id % 256` and `id / 256`, and the barrier is an
  `OpControlBarrier` in the compiled SPIR-V (`gust-wgpu/tests/workgroup.rs`); 12 compile-fail fixtures and a passing
  control pin the new diagnostics. One adapter only; a read of workgroup memory the validator cannot see is
  outside the defined domain and no test can observe it ([SEMANTICS](docs/SEMANTICS.md)).

## Capability variants and subgroup operations

A kernel can have another body for devices that offer a capability (exists, M8, D23, D139). The `#[kernel]` function is
the kernel and its portable body; a `#[variant]` function beside it is an alternative with the same signature, token for
token, and no options of its own (the workgroup size, the shape and the `cpu` option are the kernel's):

```rust
#[kernel(workgroup_size(64, 1, 1))]
pub fn double(id: SV_DispatchThreadID, data: StructuredBuffer<u32>, mut out: RWStructuredBuffer<u32>) { /* portable */ }

#[variant(of = double, requires(subgroups))]
pub fn double_subgroups(id: SV_DispatchThreadID, data: StructuredBuffer<u32>, mut out: RWStructuredBuffer<u32>) {
    /* the form for a device with subgroup operations */
}
```

- A build uses one body: the one with the largest `requires` set that the capabilities of `GUST_PROFILE` contain, else
  the portable body. The names `vulkan` (the set `subgroups`) and `webgpu` (the empty set) are aliases. Every body is
  validated and lowered in every build, and `cargo gust build` exports the artifact of every body (record schema 4 and
  manifest schema 3, written only for a kernel with a variant or a required capability; a grid kernel's split artifact
  is record schema 5 and manifest schema 4, with `split_of`; a crate with neither keeps its bytes). The CPU twin and
  the `cpu` target always use the portable body. The codes are GUST-E0740 to E0744 and E0750
  ([DIAGNOSTICS](docs/DIAGNOSTICS.md)).
- A crate's `profiles` list is checked for exhaustiveness: every declared GPU profile needs a body for every kernel
  (GUST-E0744). A kernel that says `cpu = "unsupported"` meets the `cpu` entry of the default list, so a 0.1.0 crate
  needs no manifest change; an explicit `profiles` list that names `cpu` is stricter and refuses such a kernel.
- Subgroup operations are 21 functions (`subgroup_add`, `subgroup_ballot`, `subgroup_shuffle`, `subgroup_size()`,
  `subgroup_lane()` and the rest; [SEMANTICS](docs/SEMANTICS.md) lists them with their types). They are accepted only
  in the body of a kernel that requires `subgroups`, never in a helper (GUST-E0745), only where every invocation of the
  subgroup reaches them (the placement rule of `workgroup_barrier()`, GUST-E0747), and in a kernel whose invocation
  count per workgroup is a multiple of 64 (GUST-E0751). The macro is the only uniformity check: the GPU compiler stack
  checks none. The lane count is a property of the pipeline, so a kernel reads `subgroup_size()` and never assumes one.
  The WGSL that Slang writes for these operations is repaired for the pinned naga by a text fix-up (D141).
- On the host, `HeadlessDevice::new()` and `DeviceOptions::default()` open the device with the capabilities of the build
  (`gust::capability::enabled()`), and `DeviceOptions::with_capabilities` chooses another set. An adapter that lacks a
  requested capability gives `Error::MissingCapability` when the device is opened; in a browser any non-empty set is
  that refusal, because wgpu 30.0 cannot request it there. A kernel whose `requires` the device was not opened
  with is the same error at launch, and a workgroup that is not whole subgroups is `Error::SubgroupSize`.
  `HeadlessDevice::subgroup_sizes()` is the adapter's range as wgpu reports it.
- Evidence is narrow and labelled *measured*: a subgroup body has no CPU twin. The tests of `gust-compute-wgpu` ran on
  the RTX 5090 (subgroup size 32) and, in CI, on Mesa lavapipe (size 8); the Radeon 890M ran the spike's cells and the
  `gust-algo` evidence kernel but not these tests, and no browser has run a subgroup kernel
  ([SEMANTICS](docs/SEMANTICS.md) has the table). `examples/subgroup-reduce` builds under the strict `native+subgroups`
  profile from committed artifacts.
  The subgroup form of the `gust-algo` reduction was not faster than the shipped one, so `gust_algo::evidence` keeps it
  outside the variant set (D146).
- The portable floor is opt-in. A crate that sets `limits = "portable"` under `[package.metadata.gust]` has every
  `#[kernel]` of its `#[gpu_module]` modules checked against `gust::limits::PORTABLE`, WebGPU's default limits (256 invocations
  per workgroup, 8 storage buffers, 16 KiB of workgroup memory and the rest of the table), and an overshoot is
  GUST-E0746. Element-wise maps and `par_for!` are not checked, and a crate without the setting is not checked at all.

## Examples

The workspace contains twelve runnable programs (every directory of `examples/` but `web-vector-add` and `web-batch-frames`, which are
browser modules run by `cargo xtask check-web`; the first also runs a `pixel` form of its kernel).
Beside them, `gallery/` holds ten complete programs shaped like a user's crate, in a workspace of its own (`hello-gust`
to `web-hello`, the browser page; each has a README, and `cargo xtask check-gallery` checks them), and the rustdoc guide
(`gust::guide` and `gust_wgpu::guide`, documentation only) walks the same ground in chapters. The twelve programs:

- `vector-add` uses the preferred Slang-shaped Rust vocabulary, runs through the
  generated typed `dispatch`, and demonstrates artifact export.
- `polynomial` evaluates a multi-step cubic expression and compares independent
  CPU and GPU implementations, including persistent, batched, timed, and async
  execution.
- `signal-pipeline` performs centering, gain, bias, normalization, energy, and a
  final adjustment across six buffers, with the same benchmark modes.
- `particle-step` exercises nested POD structs, integer metadata, whole-struct
  copies, field updates, heterogeneous typed buffers, and dependent batched
  kernels.
- `typed-pipeline` uses six distinct storage structs, three helper functions,
  three compute kernels, and one ordered `calibrate → classify → finalize` batch.
  Every stage consumes the previous stage's typed output and exports its own
  Slang, WGSL, SPIR-V, and readable wgpu host code.
- `staged-graph` runs one CPU settings write → `transform` → `summarize` → summary
  read as a `StagedGraph` whose edges derive from typed calls, keeping the samples
  and the intermediate resident and asserting the exact edge sets, transfer byte
  counts, ordering across settings updates, and rejection of explicit graphs that
  omit a dependency.
- `component-pool` grows a `GpuPool<Particle>` every frame while GPU-authored
  positions survive each GPU-to-GPU copy, and integrates through an indirect
  dispatch (`run_indirect`) whose active count and workgroup arguments a
  one-invocation kernel derives on the GPU, clamped to the allocation and a
  settings budget; the graph is rebuilt every frame, and its derived edges are
  printed and asserted by the tests.
- `atomic-counter` has 257 invocations increment one shared counter with
  `atomic_add` and checks the total against the host count.
- `map-chain` chains three `#[gpu_fn] fn` maps two ways, as a GPU-resident chain
  (`GpuVec` in, `map_gpu_on` three times, one read-back) and as host-slice calls
  (`map_on` three times), checks both against an independent `f64` reference within a
  float bound derived in the example, asserts that the resident chain takes the device pool's hand-outs of
  one upload and one read-back (a read-back that bypasses the pool would not be counted), and prints both
  times with their conditions. See
  [Element-wise maps](#element-wise-maps).
- `texture-threshold` reads an `r32float` storage texture (37 by 21 texels, not a multiple of the workgroup),
  counts the texels brighter than one half into a buffer with `atomic_add`, and writes a 0 or 1 mask to a
  write-only `r32uint` texture. It checks the mask and the count against a host loop on the GPU and on the CPU
  twin, and exports its Slang, WGSL, SPIR-V and readable wgpu host code.
- `shape-bench` writes the same five kernels as `grid` and as `pixel` kernels, asserts that every variant writes
  every element and that the integer kernel gives the same bits in both shapes, and prints the time of each shape.
  It asserts no duration; the table of `--full` is a measurement, not a gate.
- `subgroup-reduce` writes one kernel twice: the portable body, and the body that a build with the `subgroups`
  capability gets (lane count, lane, ballot popcount and inclusive prefix sum of each subgroup). It checks the words
  against a host model that is rebuilt from the subgroup size the adapter reports. It enables no `slang-runtime`:
  `GUST_PROFILE=native+subgroups cargo run -p subgroup-reduce` runs the committed artifacts. Under a profile without
  the capability it says so and checks nothing.

Release-mode benchmark examples use fixed sizes selected in each example's
`main` function, kept within the default limit of 65 535 workgroups per dispatch
dimension (`gust_wgpu::DEFAULT_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION`; a unit test
in each affected example checks it); there is currently no
environment-variable size override. The examples enable `slang-runtime`, which a release build refuses unless
`GUST_PROFILE=dev` is set (see the build profiles above):

```sh
GUST_PROFILE=dev cargo run --release -p polynomial
GUST_PROFILE=dev cargo run --release -p signal-pipeline
GUST_PROFILE=dev cargo run --release -p typed-pipeline
GUST_PROFILE=dev cargo run --release -p map-chain
```

CPU numbers in those examples measure separate host implementations. That makes
the comparison explicit: the shader frontend does not promise that one Rust function
has identical CPU and GPU operational semantics outside a defined domain. The CPU twin
of a kernel agrees with the GPU inside that domain and may differ outside it; the
[semantics contract](docs/SEMANTICS.md) states the domain, the float bounds and the
known-mismatch ledger.

## Benchmarks

`bench/` is a workspace of its own and is not published: a harness that times GUST kernels against comparators on the
same workloads. The workloads are eight families: vector add, saxpy, a Horner polynomial, a `u32` histogram, a
particle step, a staged pipeline of six kernels, a sum and a naive matrix product, each checked on every sample
against a reference, exactly where the result is integer or bit-exact and inside a derived error bound where it is
floating point. It times four quantities apart (end to end, a host-timed dispatch,
the GPU time of one dispatch and the GPU time per dispatch in a batch) and never mixes them in one column. The GUST
routes it measures are the default WGSL route, the opt-in SPIR-V route (`spirv-route`), the CPU twin and the
production `cpu` target. The comparators are rayon,
hand-written WGSL on wgpu, CubeCL on its wgpu runtime and rust-gpu through wgpu's SPIR-V passthrough; the last two are
built only by an optional feature, and a comparator that does not build is reported as not measured. They run inside
GUST's harness with the settings it states, not in their authors' recommended configuration. **No benchmark
table is published, and this section makes no speed claim**: a table needs three runs in a quiet window and the
owner's review first (D189, D198). The older measurements elsewhere in this README (the "Element-wise maps" table,
the `gust-algo` and parallel CPU map statements, the subgroup form "not faster" statements and the lockstep twin
timing) are M7 and M8 results that predate the release hold, and so are the W3 figures in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md) ("An observation, beside the method": the SPIR-V route at 0.80 and 0.70 of
hand WGSL, and the word "faster" there); they stay for
now, and the review decides whether they remain (D189). [docs/BENCHMARKS.md](docs/BENCHMARKS.md) has the method, the
rules a result must pass and the known limits, and `bench/README.md` has the commands; `cargo xtask check-bench` runs
the harness's functional check and renders that page.

## Current subset

The direct syntax translator currently supports:

- inline `#[gpu_module]` modules containing named-field structs and functions;
- compute kernels with one dispatch-thread parameter and structured-buffer
  resources;
- `float`/`f32`, `int`/`i32`, `uint`/`u32`, booleans, and nested POD structs;
- local bindings (including explicit type annotations), arithmetic and comparison operators, assignments, indexing,
  field access, `if`/`else`, returns, casts, and calls to helpers in the same module;
- implicit helper returns (including tail `if`/`else` and blocks), 32-bit numeric
  suffixes/radix literals, Rust expression grouping, and boolean/integer `!` and `^`;
- struct literals as a `let` initializer or the right side of an assignment (D07);
- methods and `impl` blocks (M9, m9.a1 and m9.a2, D154): `impl S { .. }` of a struct of the module, any number of
  blocks, with `&self`, `&mut self` and `self` methods and associated functions without a receiver (`S::make(..)`,
  `Self::make(..)`). A method is a member of the Slang struct (`[mutating]` for `&mut self`, `static` for an associated
  function). A `&mut self` method is callable on a `let mut` local (or a field or element of one) only; neither it nor a
  `self` method may be called on a storage, uniform, workgroup or invocation-id place (GUST-E0333). No inherent `impl`
  for an enum, a type outside the module, or with generics (GUST-E0121, E0114), no `mut self` or typed receiver
  (GUST-E0116), a method name that clashes with a built-in (GUST-E0328), and no `&mut self` call whose order of
  evaluation on the GPU would differ from Rust's (GUST-E0421); see [SEMANTICS](docs/SEMANTICS.md) sections 14 and 16;
- field-less enums and `match` (M9, m9.e1 and m9.e2, D157): `enum E { A, B = 3 }` (a `u32` or `#[repr(i32)]` repr, the
  user derives `PartialEq`), compared with `==` and `!=`, cast with `as` to the repr type, and matched as a Slang
  `switch`: a statement `match` on an enum or an integer, and a value `match` as the initializer of a `let` (typed, or untyped when an arm shows the type). No
  enum with data or a discriminant that is not a literal (GUST-E0122), no enum in a struct field, buffer, uniform or
  `Option` (GUST-E0211), no guard (GUST-E0418), no `break` or `continue` in an arm (GUST-E0417), and no value `match`
  outside a `let` initializer, or in an untyped `let` whose arms show no type (GUST-E0419); see [SEMANTICS](docs/SEMANTICS.md) section 9;
- tuples (M9, m9.t, D158): `(a, b)` of two to eight elements (scalars, vectors, matrices, structs, enums, tuples) as a
  local, a parameter or a result of a helper or method, with `t.0` and destructuring `let (a, b) = ..;`. Not stored in a
  struct field, buffer, uniform or workgroup memory (GUST-E0212), no tuple comparison (GUST-E0213); see
  [SEMANTICS](docs/SEMANTICS.md) section 10;
- fixed-size arrays `[T; N]` (M9, m9.r1 and m9.r2a, D159): `N` is a literal above zero; a typed local, parameter or
  result, literals and repeats `[e; N]`, indexing with `as usize`, `.len()`, and a struct field or a storage buffer
  element `[T; N]` for the lengths of the `GpuPod` set (1 to 32 and powers of two to 4096). No nested arrays or arrays
  of tuples (GUST-E0217), no `for x in a`, no array in a uniform (GUST-E0215), no `==` on arrays and no untyped array
  `let` (GUST-E0811). An out-of-range index is outside the defined domain. On the RTX 5090 with the NVIDIA driver 610.88
  a function-scope array can read zeros after an element is written back unchanged (a driver defect, D168 and D169).
  The GPU test `driver_sentinel` only watches the driver for it and fails when the defect goes away or changes; it does
  not protect your program: the default WGSL route still computes the wrong values on that driver for such a pattern,
  and the cure is the opt-in `spirv-route`, which did not reproduce it there (a build feature, Vulkan only,
  run-time compilation only; [SEMANTICS](docs/SEMANTICS.md) sections 11 and 15);
- non-capturing closures (M9, m9.c, D160): `let f = |x: f32, y: f32| -> f32 { .. };` with every parameter typed, an
  explicit result type and a block body, bound immutably and called as `f(a, b)` after its `let`, in a kernel, a helper
  or a method. A closure captures nothing (it uses its parameters, its own locals, the helpers and the methods of the
  module), is not a value (it is not passed, returned or stored) and holds no closure; each one becomes a hoisted Slang
  function. GUST-E0329 to E0332 in [DIAGNOSTICS](docs/DIAGNOSTICS.md); see [SEMANTICS](docs/SEMANTICS.md) section 12;
- traits with static dispatch (M9, m9.g1, D170):
  `trait T { fn m(&self) -> R; fn n(self) -> Self; fn k(&mut self, ..); }` (methods with a receiver and no body) and
  `impl T for S` of a struct or field-less enum of the module. A trait becomes a Slang `interface` and each impl an
  `extension S : T`; a call is the call of the concrete method, by method syntax or by the path forms `T::m(&s, a)`,
  `T::m(s, a)` and `<S as T>::m(&s, a)` on a place. No `dyn`, no `impl Trait`, no default bodies, associated items,
  supertraits or generic traits. GUST-E0124, E0126 and E0218 in [DIAGNOSTICS](docs/DIAGNOSTICS.md); see
  [SEMANTICS](docs/SEMANTICS.md) section 13;
- generic helpers and methods with trait bounds (M9, m9.g2, D170): `fn f<T: A + B>(t: T) -> T`, a `where` clause, and
  `impl S { fn m<T: A>(&self, t: T) }`. Every type parameter needs at least one trait of the module as a bound
  (GUST-E0125; `Copy` may be added and is dropped); type arguments are inferred (no turbofish) and `T` is a whole
  parameter, result or `let` type. Static specialisation in slangc (`T f<T : A & B>(T t)`); the CPU twin keeps the
  generic as plain Rust. No generic kernels, structs, enums or trait methods, no std-trait bounds or arithmetic on `T`,
  no const generics. GUST-E0123 and E0125 (and E0114 for the rest) in [DIAGNOSTICS](docs/DIAGNOSTICS.md); see
  [SEMANTICS](docs/SEMANTICS.md) section 14;
- `Option<T>` and `Result<T, T>` as local and helper values, including `if let` and
  a statement-only `match` with `Ok(x)`/`Err(e)` block arms (D14);
- the vector and matrix types of `gust::math` (`Vec2` to `Vec4`, `IVec2` to `IVec4`, `UVec2` to `UVec4`, `Mat2` to
  `Mat4`) in `#[gpu_module]` code, with swizzles, `dot`, `from_cols`, `from_rows`, `mul_vecN`, `mul_matN` and `transpose`,
  lowered to Slang vector and matrix operations, column-major (M6 m6.m1). In a module that names a matrix type, `*`
  and `*=` between matrices, vectors and scalars lower to one overloaded Slang helper, so `m * v` is the matrix times
  the vector as on the CPU side, and unary `-` works on matrices (m6.m2, m6.n; E0323 and E0324 in
  [DIAGNOSTICS](docs/DIAGNOSTICS.md)). Typed buffers of them (`Vec2`, `Vec4`, `Mat2`, `Mat4` and padding-free
  structs of these) are created, dispatched on the GPU and checked against the CPU twin (M6 m6.g1, StorageV2);
  3-wide vectors and `Mat3` are locals and helper values only. Limitations: the constants `Mat2::IDENTITY` and
  `Mat3::IDENTITY` crash the runner when their SPIR-V is handed to wgpu on slangc 2026.20 (not re-measured on 2026.21;
  the faulting layer is not isolated; the executed WGSL route is fine, and no M6 GPU case executes SPIR-V); see
  [SEMANTICS](docs/SEMANTICS.md) section 4;
- uniform parameters, `Uniform<T>` or its alias `ConstantBuffer<T>`, whose `T` is a struct of the module: read one
  field at a time and laid out `Std140V1` with explicit padding, or with the padding GUST inserts into a struct marked
  `#[pad]` (M6 m6.u2, m14.pad; E0205 to E0209, E0219 and E0321 in
  [DIAGNOSTICS](docs/DIAGNOSTICS.md)). The host creates them with `create_uniform`, updates them with
  `write_uniform` (also as a `StagedGraph` node) and binds them in parameter order (m6.u1, m6.g2);
- a user name that collides with a Slang or WGSL keyword, a prelude name or a spelling GUST emits is renamed to
  `__gust_r_<name>` in the Slang text and in the descriptors (`ParameterDescriptor.name`, `StructFieldLayout.name`),
  which carry the emitted names; `rust_type` and your Rust source keep the spelling you wrote (m6.k, D17);
- atomics on `RWStructuredBuffer<u32/i32>` elements: `atomic_add`,
  `atomic_exchange`, and `atomic_compare_exchange`, plus unsigned-only
  `atomic_min`/`atomic_max` (T10); statements, except that the old value of `atomic_add` or `atomic_exchange` may be the
  initializer of a `let` (m11.fetch, m14.xchg);
- bounded `for i in start..end` loops whose bounds type-check as 32-bit integers,
  with `break`/`continue` (the end bound is evaluated once; see D18);
- `wrapping_add`, `wrapping_sub`, `wrapping_mul` and `wrapping_neg` on `u32` and `i32` (m7.w, D87): the plain Slang
  operator on the GPU and Rust's own `wrapping_*` on the CPU twin, so both wrap the same way for every input, and they
  are how a kernel asks for wrapping (a plain `+` that overflows is outside the defined domain). A method call with
  arguments that the dialect does not accept is E0325, whose message lists the accepted ones: `x.wrapping_div(y)`,
  `x.wrapping_pow(2)`, `x.checked_add(y)` and `x.saturating_sub(y)` are rejected. From m11.math3 `mul_add`, `hypot` and the integer `pow` are accepted (`powi`, `wrapping_pow` and `checked_pow` stay refused). Float math for compute kernels
  (m11.math): `abs`, `min`, `max`, `clamp`, `floor`, `ceil`, `trunc`, `fract`, `sqrt`, `sin`, `cos`, `tan`, `atan`,
  `atan2`, `exp`, `exp2`, `ln`, `log2` and `powf` on `f32` (the integer `min`, `max`, `clamp` and `abs` too), and, from
  m11.math2, `round`, `signum`, `to_radians`, `to_degrees`, `asin`, `acos` and `rem_euclid` (`signum` and `rem_euclid`
  on `i32` too, `rem_euclid` on `u32`), and
  `std::f32::consts::PI`, `TAU` and `E`; an unsuffixed integer literal operand of `min`, `max` or `clamp` is E0326.
  The transcendentals are within the WGSL accuracy table, not bit-equal to the CPU twin (SEMANTICS section 4).
  Related: an unannotated `let`
  whose initializer is only unsuffixed integer literals is E0326, which asks for a suffix or a type annotation (D96;
  both in [DIAGNOSTICS](docs/DIAGNOSTICS.md));
- one-, two- and three-dimensional runtime dispatch (`Extent`, m7.d, D102; see "Running a kernel") with explicit
  three-dimensional Slang workgroup sizes in descriptors;
- workgroup memory (`Workgroup<[T; N]>`), `LocalId`/`GroupId` and `workgroup_barrier()` (m7.g1, D100, D101), and
  `par_for!` loops (m7.p, D103): see their sections above;
- execution shapes (MX, D61, D63): `grid` by default and `pixel` by `#[kernel(shape = pixel)]`, with the classifier that
  decides which a kernel can take and the pin errors GUST-E0721 to E0728 (E0729 is the profile's own refusal); see
  "Shapes: `grid` and `pixel`" for what makes a kernel `grid`-only and for the limits of `pixel` (one-dimensional calls,
  `Shared` outputs, at most 2^26 elements, fragment-stage storage writes);
- 2-D textures and samplers (MX, D64, D90): `Texture2D<T>`, `StorageTexture2D<F>` (the three `r32` formats),
  `WriteTexture2D<F>` (ten formats) and `Sampler` parameters with `load`, `store`, `sample`, `width` and `height`
  (GUST-E0731 to E0736); see "Textures and samplers". Three-wide texels, converting formats, 1-D, 3-D, cube, array and
  multisampled textures, comparison samplers and mip levels other than 0 are not in the dialect;
- capability variants and subgroup operations (M8, D139, D140): `#[variant(of = .., requires(..))]` bodies, the 21
  `subgroup_*` functions in a body that requires `subgroups`, and the opt-in portable floor (`limits = "portable"`);
  GUST-E0740 to E0747, E0750, E0751 and E0753; see "Capability variants and subgroup operations";
- build-time routing (M8, D65 to D67, D137): `#[gpu_module(route = "<tag>")]` on a module or a `#[gpu_fn] fn` sends it to the CPU
  or the GPU for a whole build, chosen by `GUST_ROUTE__*` variables that `cargo gust` sets from a `gust.toml`;
  GUST-E0748 and E0749; see "Routing kernels to the CPU or the GPU at build time".

The validator intentionally rejects allocation, standard-library access, macros, closures that capture, escape or carry
a different form (`move`, untyped, nested, passed or returned), async/await, references (other than an atomic's
`&mut buffer[index]` receiver), `while`/`loop`/inclusive ranges, a `match` outside the forms above (an enum or integer
scrutinee with literal or variant patterns) and `?`, `unwrap`/`expect`, unsafe code, recursion (GUST-E0120), `dyn` and
`impl Trait`, arbitrary method calls, and external function calls inside GPU modules. These restrictions describe the
implemented translator, not limits of Slang itself.

Struct literals in other expression positions, nested struct literals, and record update syntax (`..base`) are rejected;
whole-struct buffer copies and field updates work. Option and Result values cannot be struct fields or buffer elements.
Booleans are expression values, not host-shareable `GpuPod` fields. A buffer element is a 32-bit scalar, a 2- or 4-wide
vector, a 2x2 or 4x4 matrix or a struct of these. `StorageV2` describes the padding that natural alignment implies, but
a `GpuPod` type is the padding-free subset, so a struct with implicit padding is E0208 and no uninitialised byte is
uploaded. A uniform is a `Std140V1` struct whose padding is written as fields, or inserted by GUST into a struct marked
`#[pad]` (anywhere else a gap or tail is E0209), and holds no `Mat2` (E0205).
3-wide vectors and `Mat3` are not buffer elements (E0204). An array `[T; N]` is a buffer element or a struct field
(storage only; see E0214, E0215 and E0216 in docs/DIAGNOSTICS.md); `GpuPod` is implemented for `[T; N]` with the lengths
of that set. Since m7.lv (D116) the macro also writes these layouts into the export record, `storage_v2` for an element
that holds a vector or a matrix and `std140_v1` for a uniform, and `cargo gust build` and `check` compare each with the
reflection (a layout the macro cannot describe, an alias or a type from outside the module, is filled from the
reflection and listed in `export_unchecked` instead); before it, a `Vec4` or `Mat4` element failed `cargo gust build`
and a uniform was not checked at export (D104, retired by D116). See [architecture](docs/ARCHITECTURE.md) for known
semantic gaps (and [SEMANTICS](docs/SEMANTICS.md) for limits); successful Rust checking does not prove equivalence to
Slang inference.

Around the translator, the host side currently provides:

- generated typed `call`, `submit` and `dispatch` per kernel (a kernel with a
  uniform parameter takes one uniform resource per such parameter), implemented for the
  headless wgpu device only; compile-time checks of element type, device type and
  resource count, and run-time checks of access, layout, device instance,
  length and aliasing (see "Running a kernel");
- compile-time assertions emitted with `#[gpu_module]` that every buffer element type and
  struct field is a padding-free layout (StorageV1, or StorageV2 where a vector or matrix is involved) matching Rust's
  size and alignment (a failing one is rustc error E0080 that names the field or the
  parameter), and a run-time StorageV1 assertion when a typed buffer,
  pool buffer or indirect-arguments buffer is created for a hand-written `GpuPod`;
- launch-limit checks (`Error::DeviceLimit`) against the opened device's limits or
  lower ones from `with_limits`, before compilation and encoding;
- `StagedGraph` nodes with derived or declared edges, executed in insertion order
  and checked against the buffer hazards, with a report of transfers, residency and
  edge counts;
- `GpuPool<T>` and indirect dispatch whose workgroup count the GPU writes and the
  host does not check;
- `GpuVec<T>` and the buffer pool (m7.a0): a vector resident on one device, taken from that device's `BufferPool`
  (size classes, a 1 GiB cap on idle bytes that evicts the least recently returned first) and returned on
  drop. `from_slice` and `zeroed` use the default device, their `_on` forms a device you hold; `to_vec` and
  `to_vec_async` read it back; `&gpu_vec` goes where a typed call takes a buffer, and bindings show the logical length,
  not the pooled size. Resident arguments of two devices are `Error::MixedDevices`. Tests: `gust-wgpu/tests/gpu_vec.rs`;
- device options (m7.a0, D84): `HeadlessDevice::with_options(DeviceOptions)` chooses the adapter (`AdapterChoice`:
  `HighPerformance`, `LowPower`, `Index(n)` of `HeadlessDevice::enumerate`, or `NameContains(text)`) and the limits
  (`LimitsPolicy::Default`, wgpu's portable ones, or `Adapter`, the adapter's own buffer size, storage binding size
  and workgroups per dimension). `default_device()` opens `DeviceOptions::default()` once per process (native:
  Vulkan, high-performance, adapter limits), and `set_default_options` changes that before the first use (after it,
  `Error::DefaultDeviceOpened`); a renderer that owns the device hands it over with `HeadlessDevice::adopt` (features
  and limits from `DeviceOptions::device_request`) and `set_default_device`, and `examples/window-share` shows it with
  a window (`cargo xtask check-window-example` builds it; the 60-frame run is manual). Since M8 (D142) the options also carry the capabilities the device is opened with
  (`with_capabilities`; `default()` and `HeadlessDevice::new()` take `gust::capability::enabled()`), and a capability
  the adapter lacks is `Error::MissingCapability` at open. Tests: `gust-wgpu/tests/device_options.rs` and
  `capabilities.rs`;
- fallible buffer constructors (m7.a0, D84): `try_create_typed_buffer`, `create_zeroed_buffer` and `GpuVec` check
  `max_buffer_size` before any wgpu call (`Error::DeviceLimit`), and on native an allocation the adapter cannot serve is
  `Error::OutOfMemory` (a unit test only, no hardware run); `create_typed_buffer` stays infallible and unchecked (it
  keeps its signature, with no `max_buffer_size` pre-check: an allocation the adapter cannot serve panics in wgpu's
  uncaptured-error handler);
- textures and the `pixel` runtime (MX): `GpuTexture2d<F>` and `GpuSampler` with the errors `TextureUse`, `TextureFormat`,
  `TextureFilter`, `TextureSize` and `SamplerOptions`, and bind-group layouts built per device with or without
  `float32-filterable`. A `pixel` call is one render pass of its own, in batch order, over an 8192-wide `r8unorm`
  attachment that nothing writes, with at most two scissored draws (the full rows, then the tail row); the kernel's
  fragments write the output buffers (`crates/gust-wgpu/src/render.rs`, D120, D127). Tests: `gust-wgpu/tests/textures.rs`,
  `pixel.rs` and `shape_refusal.rs`;
- `gust-algo` (m7.r1 to m7.r4; a workspace crate with `publish = false`, D110): device-resident algorithms over
  `GpuVec`, every one a GUST kernel. `reduce::sum`, `min` and `max` (`u32`, `i32`, `f32`) and `reduce::sum_wrapping`
  (`u32`) read one element back, `reduce::sum_on_device` keeps it on the device; `scan::inclusive` and `exclusive`
  (`u32`) return a new vector; `compact::count`, `indices` and `gather_u32`, `gather_i32` and `gather_f32` keep the count
  on the device. Each reduction and scan has a v0 form (block-strided, with CPU twins in test and dual builds) and a v1
  form (`Workgroup<[T; 256]>` and barriers, `cpu = "unsupported"`). The public functions run v1 for all six operations
  (`gust_algo::variant::shipped`; D121: v1 was faster than v0 at 1e6, 1e7 and 1e8 elements on the RTX 5090 and on the
  Radeon 890M) and fall back to v0 for an input or a device whose v1 launch does not fit; the `*_with` functions of
  `reduce` and `scan` ask for either (a v1 request falls back the same way). Integer sums and scans are exact where no
  partial sum (or prefix) overflows, `sum_wrapping` is defined modulo 2^32 for every input, and `min` and `max` are
  exact. A float sum is within the per-level bound of `gust_algo::bound` (`f32_sum_bound_v1` for v1, `f32_sum_bound`
  for v0) of the exact sum, not a bit pattern; the two variants may differ in the last bits, and the tests compare
  each with a reference, never with each other. The kernels compile at run time through the crate's `slang-runtime`
  feature; it ships no precompiled artifacts. `gust_algo::evidence` holds the subgroup form of the reduction's block
  step as measured evidence: it was not faster than v1 in any of six cells on the RTX 5090 and the Radeon 890M, so it
  is not a variant of the shipped kernel (D146) and not part of what the crate offers. Tests:
  `cargo xtask check-feature algo` (the adapter cases are pinned by name in the Gpu suite, see
  [VALIDATION](docs/development/VALIDATION.md)).

Its CPU backend, `gust::cpu`, runs the Rust body of each kernel that has a typed call, unless it opts out with
`#[kernel(cpu = "unsupported")]`: as a test twin (emitted under
`cfg(test)` or `--cfg gust_dual`) and, under `GUST_PROFILE=cpu`, as the production CPU target described above.
The twin is test evidence next to the GPU and the independent host
reference, never in place of them, and never GPU evidence; where it may differ from the
GPU, [SEMANTICS](docs/SEMANTICS.md) lists the limitation. The compile-time portable limit floor is opt-in
(`limits = "portable"`, GUST-E0746; "Capability variants and subgroup operations"), and no access mode exists in the
buffer type yet. A kernel with workgroup memory or a barrier has no CPU twin and says
`cpu = "unsupported"` (E0717): no CPU strategy for barriers exists, and `cpu = "lockstep"` is rejected (E0709), because
the threaded lockstep twin measured far too slow (S7.4, D118).

Under `GUST_PROFILE=cpu` the calls of a generated map (`map`, `map_on` and `map_on_async`) run in parallel chunks of the
output on scoped `std` threads (m7.c, D119). Each chunk writes only its own elements, so the result equals a single
thread's bit for bit; if elements panic, the panic of the lowest index is raised and nothing is returned. The thread
count is `GUST_CPU_THREADS` (a positive integer; anything else is an error that names the value) or else the machine's
parallelism, then bounded by `min(threads, max(1, n / 2^18))`, so a short call stays on one thread; `wasm32` has one.
Everything else on the CPU stays sequential: `par_for!` bodies, user-written kernels and the dual twin. The source
comment of `gust::cpu::parallel::ELEMENTS_PER_THREAD` records the measurement behind the 2^18 (24 logical cores):
vector-add within 10 % of one thread from 2^16 to 1e6 elements, and the 64-step polynomial map 16 times faster than one
thread at 1e8. Tests: `gust/tests/parallel.rs` (equality with one thread, the lowest-index panic, the variable's
parsing through functions that take the value) and the map case of `cargo xtask check-cpu-target`, which does not set
`GUST_CPU_THREADS`.

## Workspace

```text
crates/
  gust/                 shadow types, descriptors, ABI metadata, slangc bridge, reflection
  gust-macros/          validation and direct syn AST -> Slang translation
  gust-wgpu/            cached headless wgpu execution, buffers, StagedGraph, GpuPool
  cargo-gust/           the `cargo gust` subcommand: init, build, check, run, test, doctor and the pinned-Slang manager
  gust-algo/            device-resident algorithms on GUST kernels over GpuVec (reduce: sum, min, max, sum_wrapping; scan: inclusive, exclusive; compact: count, indices, gather_u32/i32/f32); publish = false
examples/
  vector-add/
  polynomial/
  signal-pipeline/
  particle-step/
  typed-pipeline/
  staged-graph/
  component-pool/
  atomic-counter/
  map-chain/
  texture-threshold/
  web-vector-add/
  web-batch-frames/     a gpu_batch! with two frames in flight in a browser (cargo xtask check-web)
  shape-bench/          the same kernels as grid and pixel kernels: bit identity and timing (cargo run -p shape-bench)
  subgroup-reduce/      a subgroup kernel under the strict native+subgroups profile (D138)
  hash-rng/             a stateless hash random number generator, the same numbers on the CPU twin and the GPU
  polar-transform/      float math in a kernel: polar coordinates and rotation
  buffer-handoff/       a GUST output buffer consumed by another wgpu compute pass on the same device, no CPU round trip
  mc-histogram/         a sampled histogram (integer atomics) smoothed by diffusion, checked against host references
  field-relax/          three scalar fields and an exact u32 channel relaxing on one wrapping grid, parameters in one uniform
  cell-bins/            elements binned by grid cell (count, scan, scatter), rebuilt each step into the same buffers
  walker-steer/         walkers that sense a field ahead, turn, move and deposit; exact on host, twin and GPU
  walker-transport/     bins, walkers with a crowding rule and an exact field spread in one step; exact on host, twin and GPU
  walker-life/          walkers that retire and spawn, kept dense by a scan; exact on host, twin and GPU
  event-drain/          a bounded GPU-to-host event queue (atomic head, overflow count), drained late without blocking
gallery/                workspace of its own: ten complete programs shaped like a user's crate (cargo xtask check-gallery)
bench/                  workspace of its own: the benchmark harness (unpublished)
  budget-kit/           how much compute work of a few common shapes fits in one frame (GUST_PROFILE=dev cargo run --release --manifest-path bench/Cargo.toml -p budget-kit -- --out FILE; cargo xtask check-bench --budget-kit)
tests/fixtures/         reviewed golden Slang and GPU semantics fixtures
tests/reexport/         workspace of its own: the facade-path check (a crate that re-exports `gust-compute`; cargo xtask check-ui)
tests/routing/          workspace of its own: the routing driver check (cargo xtask check-routing)
tests/ui/               compile-fail fixtures for the stable diagnostics (check-ui)
tests/dual/             workspace of its own: the dual-build (CPU twin) check
tests/cpu-target/       workspace of its own: the production CPU target check
tests/precompiled/      workspace of its own: a consumer of precompiled kernels
tests/difftest/         workspace of its own: the differential-test harness
scripts/probes/         native Slang reflection helper source
xtask/                  project automation and validation commands
generated-wgpu/         ignored local artifacts emitted by examples
docs/
  ARCHITECTURE.md
  development/          status, task queue, contracts, handoff
```

## Development and next milestones

```sh
cargo xtask check-fast
cargo test --workspace
```

Use focused checks first. `cargo test --workspace` skips ignored example tests;
`cargo xtask check-full` runs them with `--include-ignored`, runs each example binary, and
validates exported SPIR-V artifacts. Per-feature compile-smoke tests use WGSL only;
SPIR-V structure/semantic validation is centralized in full verification.

Dual test builds contain the GPU pipeline and the CPU twins together, chosen at build
time and never through a Cargo feature (D26). `cfg(test)` gives a crate the twins of its
own kernels; `--cfg gust_dual` gives them to a dependent crate's tests and to binaries.
Do not set the flag by hand: `cargo xtask check-dual` sets it through
`CARGO_ENCODED_RUSTFLAGS`, builds into a separate target directory, and proves with the
`tests/dual` fixture that a dependent crate sees the twin only with the flag
(`--check-only` needs no GPU). `cargo xtask check-cpu` runs the twin tests of the
examples without a GPU. The workspace declares `gust_dual` to rustc's `unexpected_cfgs` lint.

Golden Slang and a real-GPU semantics fixture live in `tests/fixtures/`; update
expected output only after reviewing the change and testing both target compilers.
The [roadmap](docs/ROADMAP.md) prioritizes correctness, actionable diagnostics ([stable codes](docs/DIAGNOSTICS.md)),
ABI/capability evidence, and then a small explicit staged-execution proof.
Slang reflection now gates every pipeline for the StorageV1, StorageV2 and Std140V1 layouts (D17) and for 2-D textures and samplers (D91); broader
resource layouts need the same compiler evidence before they enter the runtime.
New ECS work starts with a small GPU-resident component pool, not a full engine rewrite.

See [the architecture note](docs/ARCHITECTURE.md) for the boundary decisions and
their rationale. What comes next is in the [roadmap](docs/ROADMAP.md), which names milestone M11, Realignment, before
any release.

Licensed under MIT or Apache-2.0.

Since 0.2.0 the dependencies of `gust-compute-macros` include `toml` and the four crates it brings in. Their licences:
`toml`, `toml_parser`, `toml_datetime` and `serde_spanned` are MIT or Apache-2.0, and `winnow` is MIT. The Slang
toolchain that `cargo gust slang install` downloads is separate and has its own notices
([licence notes](docs/development/LICENSES-SLANG.md)).
