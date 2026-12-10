# Next tasks

This is the active queue, plus closed items marked "Closed" in place until the next archive. Completed narrative is
archived in [history/NEXT_TASKS-2026-09-09.md](history/NEXT_TASKS-2026-09-09.md) (that file is a dated 2026-09-09
snapshot, so items closed since are marked in place and dropped at the next archive); feature
contracts live in [tasks/](tasks/README.md).

Claim one bounded task in [STATUS.md](STATUS.md) before editing. A task is not
active until its owner, scope, and focused check appear there.

The ordered plan is [ROADMAP.md](../ROADMAP.md). Its "Now and next" table lists the
claimable items of the current milestone; this file keeps deferred work and task detail
that does not fit there.

## Claimable DX

### DX20: Internal ownership splits

Split the largest modules only where a named responsibility can move without
changing public APIs: macro validation by concern, macro regressions by feature,
or wgpu runtime internals by ownership. Use a no-behavior-change contract and
one focused check per move. Start with extracting the Result/Result-match
regressions from `crates/gust-macros/src/tests/regression.rs` into a feature-owned
test module; do not mix that mechanical move with behavior changes. The Result move is
done (m14.dx20, now `crates/gust-macros/src/tests/result.rs`), and so is the Option
move (m14.dx20c, now `crates/gust-macros/src/tests/option.rs`). The atomics
regressions moved too (m14.dx20f, now `crates/gust-macros/src/tests/atomics.rs`). The
matrix and vector operator overloads followed (m14.dx20h, now
`crates/gust-macros/src/tests/operators.rs`). The arrays regressions came next
(m14.dx20j, now `crates/gust-macros/src/tests/arrays.rs`). The regressions of methods
in `impl` blocks followed (m14.dx20o, now `crates/gust-macros/src/tests/methods.rs`).
The regressions of traits and generic helpers came next (m14.dx20q, now
`crates/gust-macros/src/tests/traits.rs`). The regressions of enums and `match`
followed (m14.dx20r, now `crates/gust-macros/src/tests/enums.rs`). The scalar math
regressions came next (m14.dx20s, now `crates/gust-macros/src/tests/math.rs`). The
regressions of non-capturing closures followed (m14.dx20u, now
`crates/gust-macros/src/tests/closures.rs`). The regressions of `gpu_assert!` and the
`GUST_DEBUG=1` switch came next (m14.dx20v, now
`crates/gust-macros/src/tests/gpu_assert.rs`). The regressions of textures and
samplers followed (m14.dx20n, now `crates/gust-macros/src/tests/textures.rs`). The
tuple regressions came next (m14.dx21a, now `crates/gust-macros/src/tests/tuples.rs`).
The uniform regressions followed (m14.dx21c, now
`crates/gust-macros/src/tests/uniforms.rs`). The vector and matrix regressions came
next (m14.dx21g, now `crates/gust-macros/src/tests/vectors.rs`). The raw-identifier
regressions followed (m14.dx21h, now
`crates/gust-macros/src/tests/raw_identifiers.rs`). The CPU twin and build profile
regressions came next (m14.dx21j, now `crates/gust-macros/src/tests/cpu_twin.rs`). The
typed host API regressions followed (m14.dx21k, now
`crates/gust-macros/src/tests/typed_host_api.rs`). The const layout assertion
regressions came next (m14.dx21m, now
`crates/gust-macros/src/tests/layout_asserts.rs`). The `__gust_keep` regressions
followed (m14.dx21n, now `crates/gust-macros/src/tests/keep.rs`). The wrapping-method
regressions came next (m14.dx21p, now
`crates/gust-macros/src/tests/wrapping_methods.rs`). The module-recovery regressions
followed (m14.dx21r, now `crates/gust-macros/src/tests/recovery.rs`). The line-table
regressions came next (m14.dx21s, now `crates/gust-macros/src/tests/line_tables.rs`);
the E0811 array example joined `crates/gust-macros/src/tests/arrays.rs`.
The `task.rs` split of the plan emission (the fused kernel, the kernel body
statements, the host function and the value of the call, for a single stage and for a
stage of a batch, now `task/emit.rs`) is done (m14.dx20b, m14.dx20d). The batch
lowering (`lower_batch`, the enum decoder, the enum and struct books, the host path
helpers and the body rewrite, now `task/lowering.rs`) followed (m14.dx21u, m14.dx21x).
The test module of the artifact expansion (content keys, layouts, kernel and site
records and their goldens) moved from `crates/gust-macros/src/expand/artifact.rs` to
the sibling `expand/artifact_tests.rs`, wired with `#[path]` so that its
`include_str!` paths and its `expand::artifact::tests::` paths stay as they were; like
`fusion_tests.rs`, it is kept out of the package (m14.dx21w). Macro validation by
concern has started: the call checks of the restricted-body visitor (`visit_expr_call`
and `visit_expr_method_call`) moved from `validate/visit_impl.rs` to
`validate/calls.rs` (m14.dx20e), its statement and `let` checks (`visit_stmt` and
`visit_local`) to `validate/statements.rs` (m14.dx20g), its type checks
(`visit_type_path`, `visit_type_array`, `visit_type_slice` and `visit_type_tuple`) to
`validate/type_checks.rs` (m14.dx20i), its control-flow checks (`if`, `match` and
`let` expressions, loops, blocks, ranges, `break`, `continue` and `.await`) to
`validate/control_flow.rs` (m14.dx20k), and its operator and cast checks
(`visit_expr_binary`, `visit_expr_unary`, `visit_expr_assign` and `visit_expr_cast`)
to `validate/operators.rs` (m14.dx20l). That ends the visitor split: the rest of
`validate/visit_impl.rs` (names, paths, fields, indexes, tuples and arrays) stays
where it is. Macro validation by concern went on in the shape classifier: its
vocabulary (`Shape`, `AttributeFacts`, `ShapePin`, `Why`, `Exclusion` and
`Classification`) moved from `validate/classify.rs` to `validate/classify/model.rs`
(m14.dx20m). The wgpu runtime internals move by ownership has started too: the device
options and the policies that shape them moved from `crates/gust-wgpu/src/device.rs`
to `device/options.rs` (m14.dx20w). The pooled readback (`PooledReadback`,
`StagedReadback` and the `HeadlessDevice` methods that start and read them) moved from
`crates/gust-wgpu/src/pool.rs` to `pool/readback.rs` (m14.dx20p). The texture binding
(the coherence of texture and sampler parameter descriptors, their layout entries
under the device's layout variant and the submit-time checks of their bindings) moved
from `crates/gust-wgpu/src/texture.rs` to `texture/binding.rs` (m14.dx20t). The error
messages (the `Display` impl of the public `Error`, one arm per variant) moved from
`crates/gust-wgpu/src/error.rs` to `error/display.rs` (m14.dx20x). A follow-up gave
`device/options.rs` and `pool/readback.rs` explicit imports in place of `use super::*`
and moved `HeadlessDevice::float32_filterable` from `texture/binding.rs` to
`headless/accessors.rs`, among the other device capability accessors (m14.dx20y). The
hazard check of the staged graph (the set and history types it runs on, the edges a
typed node derives and the validation of every node and edge) moved from
`crates/gust-wgpu/src/graph.rs` to `graph/hazards.rs` (m14.dx20z). The default device
(the process-wide handle on native and in the browser, its options, its setters and
the capability check of a set device) moved from `crates/gust-wgpu/src/device.rs` to
`device/default.rs` (m14.dx21d). The texture calls of the device (creating, writing
and reading back a texture, and creating a sampler) moved from
`crates/gust-wgpu/src/texture.rs` to `texture/calls.rs` (m14.dx21f). The graph
executor of the device (`execute_graph`, `execute_graph_timed` and the encode, submit
and read-back path they share) moved from `crates/gust-wgpu/src/graph.rs` to
`graph/execute.rs`, and the texture read-back (`TextureReadback`) joined the texture
calls in `texture/calls.rs` (m14.dx21i). The growable typed pool (`GpuPool`,
`GrowthRecord` and the pool calls of the device, with `create_indirect_buffer`, which
shared their impl block) moved from `crates/gust-wgpu/src/pool.rs` to
`pool/growable.rs`, re-exported from `pool` (m14.dx21l). In the core crate, the test
module of the CPU runtime (its hand-written kernels, the specification the macro's CPU
twin follows) moved from `crates/gust/src/cpu.rs`, the crate's largest module, to
`cpu/tests.rs`, under the same `cpu::tests::` paths (m14.dx21o).
`create_indirect_buffer` then moved on from `pool/growable.rs` to `buffers/io.rs`,
next to `create_typed_buffer`, and the `pool.rs` head names both pools and their files
(m14.dx21q). In xtask, the tests of the parallel Gpu-suite runner (its job planner,
output judge, scheduler and process supervisor) moved from `xtask/src/tests/suite.rs`,
the tool's largest file, to `xtask/src/tests/gpu_jobs.rs`, the new test module of
`gpu_jobs.rs`; their 12 paths changed from `suite::suite_tests::` to
`gpu_jobs::gpu_jobs_tests::` (m14.dx21t). Back in the core crate, the sealed batch
(`Batch` and the state its handles share: `Core`, `StageRec`, `RunState` and the
buffer and parameter records) moved from `crates/gust/src/batch/mod.rs`, then the
crate's largest file, to `batch/state.rs`, re-exported from `batch` (m14.dx21v). Back
in xtask, the `check-dual` command (its steps as data, the judging of each step and
the cargo command builder that E5 of `check-precompiled` shares) moved from
`xtask/src/checks.rs`, then the tool's largest file outside its tests, to
`checks/dual.rs`, re-exported from `checks` (m14.dx21y). Back in the core crate, the
test module of the typed call surface (its hand-written kernels, the recording device
and the CPU `Run` impls in the macro's shape) moved from
`crates/gust/src/dispatch.rs`, then the crate's largest file, to `dispatch/tests.rs`,
under the same `dispatch::tests::` paths (m14.dx21z). Next, the test module of the
Slang runtime access (its `slangc` pin and retry checks, the diagnostic mapping and
the `#line` copy) moved from `crates/gust/src/slang/mod.rs`, then the crate's largest
file, to `slang/tests.rs`, under the same `slang::tests::` paths (m14.dx22a). Then the
error type of the CPU runtime (`Error` with its `Display`) moved from
`crates/gust/src/cpu.rs` to `cpu/error.rs`, re-exported from `cpu` (m14.dx22c).
Stopped on 2026-12-04 (D337): no further split is started on its own; a split rides along only with a slice
that changes the file for another reason.

## Later engine proofs

- Closed: GPU active count to indirect dispatch (T13) landed in m7.t13; retirement and compaction landed in m7.t14.
- component-pool after m7.t14: the pool's host length never shrinks and retired slots are never reused, so under a
  running emitter each frame's cost (mark, scan, gather, scatter) grows with every particle ever spawned. Options: a
  freelist, a double-buffered dense pool (the pool itself becomes the prefix), or a deferred host truncation from an
  async readback that decides no work in its own frame (m7.t14 review).
- m7.g1 follow-ups: m7.d keeps the derived ids exact (D100) if it folds a 1D launch into y; S7.4 ended C (D118), so
  there is no lockstep twin in M7 and `cpu = "unsupported"` stays mandatory for barrier kernels (D101); bool
  and vector `Workgroup` elements are accepted but never compiled through slangc or run; the SPIR-V test's storage
  class check is weak (`contains("Workgroup")`); one adapter only (m7.g1 review).
- gust-algo passes as graph nodes, so an order such as compaction before `prepare` is declared in the graph instead
  of resting on blocking calls; a non-blocking `dispatch_batch` would remove it silently today (m7.t14 review).
- Culling -> compacted visibility -> indirect arguments -> rendering.
- Entity identity/lifecycle and storage choices, guided by measured workloads.
- The rendered host snippet (`render_wgpu_source`) is not compiled or run anywhere in the repository; only its text is
  asserted (m14.arrlen, D330). A compile-and-run harness (render, write to a scratch crate, build, run on a GPU) would
  let a test reach the generated `encode` itself.

## M2 follow-ups (filed at M2 close, D37)

- O5: `max_buffer_size` is not checked; buffer creation is infallible, so an oversized
  buffer is still a wgpu panic. Take the error-scope route (`push_error_scope` /
  `on_uncaptured_error`) rather than another host pre-check, with a test that pins
  today's panic first. M10 API pass at the latest. Partly closed in m7.a0 (D84):
  `try_create_typed_buffer`, `create_zeroed_buffer` and `GpuVec` are checked (`Error::DeviceLimit`,
  `Error::OutOfMemory`); `create_typed_buffer` itself keeps its signature and stays infallible and unchecked.
- O8: closed in M10 (m10.api2a.2, `09dbc47`): the f32/u32 compatibility calls and the
  `F32Binding`/`U32Binding` types are deprecated since 0.2.0, removal planned for 1.0.
- O4: access typestate on `GpuBuffer` (`GpuBuffer<T, A>`) so a read-only buffer passed
  as read-write fails at compile time; changes every `create_*` signature and the pool.
- O3: a `#[gpu_module]` parameter attribute for independent length, still only an idea. The call-site
  `Independent(&buf)` (D15) covers a typed call and `capture` (a one-word control buffer, Breeze friction 4,
  closed by docs, m15.indlen); revisit only if a kernel needs the rule declared on the kernel side.
- Kernels with a `Uniform<T>`/`ConstantBuffer<T>` parameter have no generated typed call,
  and the headless runtime rejects them (`Error::UnsupportedParameter`); plain value
  parameters are rejected by the macro. Resolved at M3 close (D40): uniform kernels stay
  without a typed call and without a CPU twin until M6's uniform work, which decides
  both together. Closed, done in M6: m6.u1 (host side) and m6.u2 (merge `1b592a1`) give them typed calls and twins.

## M3 follow-ups (filed at M3 close)

- Closed, done in M7 (m7.w, D87): explicit `wrapping_add`, `wrapping_sub`, `wrapping_mul` and
  `wrapping_neg` methods; D39 still drops any wrapping rewrite of twin bodies.
- A debug write-set race checker in `gust::cpu`: the twin runs invocations one after
  another, so a kernel in which two invocations write one location gives a clean twin
  result and proves nothing about the GPU (SEMANTICS section 5). The checker would
  record the written indices of a call in debug builds and report a repeated one.
  Still open after M7: m7.c (D119) parallelises only generator-stamped map kernels, whose one write is the
  invocation's own index by construction; the same checker (or a per-kernel proof) is what a chunked `par_for!`
  or a parallel user kernel would need (see "m7.c follow-ups").
- CPU limits (open after M5): decide whether the production CPU target emulates the device limits
  (workgroup count per dimension, invocations per workgroup, storage binding size) or
  keeps documenting the difference; today the CPU backend rejects only a launch above
  2^32 invocations and a workgroup size with a zero axis (D102; D39 documents the rest).
- No CPU strategy for barrier kernels (D118, D101): a kernel with `Workgroup` memory or `workgroup_barrier()` has no
  CPU twin and uses `#[kernel(cpu = "unsupported")]` (E0717; `cpu = "lockstep"` is E0709; SEMANTICS section 5). Spike
  S7.4 measured a lockstep twin at about 2.9 ms per barrier round and D118 dropped it; v0 stays every CPU form of
  gust-algo. A thread-free twin is the unplanned idea "A lockstep twin without threads" below. The one parallel CPU
  path today is the element-wise map (`gust::cpu::parallel`, D119).
- M8, capability-gated tests that fail rather than skip: a test that needs a capability
  the adapter lacks is a failure of its tier, never a skipped or ignored pass.
- M10, benchmark fairness: bounds checking and panic behaviour must be equal on the
  compared implementations (the GUST CPU target, rayon, CubeCL, rust-gpu) before a
  benchmark is reported.
- Test pinning by name (known limitation of m3.g's test-count guard): a counted call
  fails when it reports no passed test, but deleting one test, or marking it
  `#[ignore]` outside an `--include-ignored` call, while its siblings still run passes.
  check-dual's E2, the release call's two release-only tests and, since m3.h, the twin
  and derivation-domain tests of each check-cpu example (`CPU_REQUIRED_TESTS`) are required
  by name; the example calls of `check-examples` and `check-full` and the filtered
  check-feature calls are still counted only.
- The module-wide `#[allow(unexpected_cfgs)]` that the `#[gpu_module]` expansion carries also
  silences a user's cfg typos inside the `#[gpu_module]` module; narrow it to the emitted twin
  items.
- `invocations` in `gust::cpu` (done in m7.d, D102): it walks the rounded grid in all three axes, caps its range at
  2^32 ids and debug-asserts that `validate` already refused a larger launch (it uses `launch_invocations`). The twin
  at 2^32 invocations has still not run; the cap tests assert the decision of `validate` only.
- If kernels ever become generic, re-check that a defining crate's overflow checks survive instantiation in an
  unchecked crate (the defining-crate rule is measured for non-generic shadow bodies only).
- Optional: `cargo test -- --color never` in the counted calls would remove the ANSI
  stripping (`without_colors`) from the count guard.

## M4 follow-ups (filed at M4 close)

- `gust::slang` checks `slangc -version` against the pin (D72). Then remove the `__gust_keep` wrapper behind the
  naga comparison and a GPU read-back (m4.z measured that 2026.20 no longer needs it; 13.1 fails 13 of 30 shapes).
- The wasm32 `disallowed-methods` ban (`std::thread::sleep`, `Instant::now`) for `gust` and `web-vector-add`, as
  `gust-wgpu` has it (m4.z).
- Browser automation in CI (S4, D69): measure a software WebGPU adapter on a Linux runner first.
- `layout: null` element types are exported unchecked (D71): describe them from the type, or refuse them.
- M10 publication: `cargo publish` strips self dev-dependencies (D68); registry users see no inferred-profile
  warning. Closed: the docs.rs metadata (`package.metadata.docs.rs` in `crates/gust/Cargo.toml` and
  `crates/gust-wgpu/Cargo.toml`) and `doc(cfg)` (`crates/gust-wgpu/src/lib.rs`) exist (m10.r1).
- `xtask/src/bless.rs` hashes only `tests/fixtures/*.slang`, so blessing other goldens reports a false failure.

## M5 follow-ups (filed during M5)

- Closed: lower integer `/` and `%` through `__gust_div`/`__gust_rem` helpers so slangc cannot fold a zero divisor (D74):
  done in m6.dv (merge `94baab5`, D77). Format 5 keeps no divisor-rule discard (the 13 of format 4 are gone), so
  no class needs naming.
- The StorageV1/StorageV2 wording mix in the struct layout asserts (pinned in xtask ui tests).
- gpu-software installs Mesa from one Ubuntu snapshot; m5.f1 added retries, but a long snapshot.ubuntu.com outage
  (three failures on 2026-11-02) still stops it. A tested fallback source (wgpu's CI uses `gfx-rs/ci-build`) would
  need its own identity assertions (D52).
- Closed: done in M8 (m8.r1, D137 and D145, which amend D26's proofs): D65 (CPU bodies in `dev`, `native` and `web` production
  builds) is reconciled with D26 and its fixtures (`typed-call-no-cpu-twin`, check-dual E1 and E3 stay for untagged and
  GPU-routed kernels; `typed-call-routed-*` and check-dual E4 prove the routed case) and with the macro's process-wide
  profile read (the target is resolved per kernel at expansion, nearest first).

## M6 follow-ups (filed during M6)

- `cargo xtask check-artifacts` does not export the `#[gpu_module]` modules of integration tests (for example
  `crates/gust-wgpu/tests/vectors.rs`); their kernels are checked only where the tests run them (m6.g1). Done
  in m6.x for the three golden modules (products, vectors, uniforms); other test modules are still unexported.
- A constant float2x2 or float3x3 (`Mat2::IDENTITY`, `Mat3::IDENTITY`) crashes the runner when its SPIR-V is
  handed to wgpu (exit 139). The faulting layer is **not isolated**: the M6 probe notes say naga's module creation
  passed and `create_compute_pipeline` crashed, so "naga's SPIR-V front end" is not established. Isolate the layer,
  then reduce it to an upstream report (naga, wgpu or the driver) or lower such constants another way (m6.g1;
  sanity-fable and sanity-opus, 2026-11-02, both asked for "not isolated").
- **Literal-local typing: fixed as a compile error by m6.z2 (GUST-E0326, D96); kept for the record.** An
  unannotated `let` whose initializer is an integer literal was emitted as Slang `var x = 7`, which is `int`, whereas
  rustc types the local from its later uses. Measured: `let mut d = 7; d /= y` with `y: u32` divides signed, so for
  `y >= 2^31` Rust gives 0 and the GPU gives `0xFFFFFFF9` (found in the m6.dv review; older than m6.dv). Signed
  comparisons (`d < y`), `>>` and casts of such a local very likely go wrong the same way; that part is inferred from
  the lowering (`slang/statements.rs` emits `var` for every unannotated local), **not measured**. It is a silent
  difference inside D22's domain, not a D39 edge case. The difftest emitter always annotates its `let`s
  (`tests/difftest/src/emit.rs:207`), so no gate sees this class. Decided approach: type the local from its uses
  when they agree, otherwise a compile error asking for a suffix or an annotation; a GPU regression case for
  `d /= y` with `y >= 2^31`, a signed comparison and `>>`; the difftest emitter writes some unannotated lets
  (sanity-opus, widened and made a blocker for m7.a; sanity-fable, scheduled before MR; 2026-11-02).
- shader-slang/slang#14324 (open, opened by a Slang maintainer on 2026-11-04): WGSL emits `^` on `bool` and `vecN<bool>`
  operands, which WGSL does not define; the PR makes it `!=`. It carries the owner's fix from shader-slang/slang#14198
  unchanged, with its authorship kept, and replaces that PR's emitted-text test with a run-time test on every target;
  #14198 was closed in its favour. Once it is in a Slang release the pin adopts, the bool overloads of `__gust_xor` and
  `__gust_xor_assign` can go (a pin bump with the usual re-bless; D46). Until then the overloads stay. Recorded here
  because the repository did not mention it (sanity-fable and sanity-opus, 2026-11-02). Done: the pin has the PR and
  the overloads are removed (m14.xorrm, D333).
- Gate the layouts of the emitted WGSL with naga's validator and `proc::Layouter`: closed, done in mx.n (merge `4d4dafe`,
  D98), through `wgpu::naga`, so the D02 allow-list is unchanged; it replaces m6.m2's by-hand run. Left: exported
  WGSL (`compile_reflected_clean`) is gated only through the one committed precompiled file.
- `encase` or `crevice` (MIT OR Apache-2.0, licence not yet checked) as an independent Std140V1/StorageV2 oracle for
  the macro's computed offsets, and `bytemuck`'s `Pod` derive to replace the hand-written padding check behind
  `pod_slice_as_bytes` (the m6.g1 must-fix patched it by hand). Both dev-dependencies only, never in a production
  edge (D02), and a licence check first. Follow-ups, not M6 (sanity-fable and sanity-opus, 2026-11-02).
- "Default limits" has two meanings since m7.a0: `HeadlessDevice::new()` keeps wgpu's portable defaults
  (`LimitsPolicy::Default`), while `DeviceOptions::default()` and so `default_device()` take the adapter's own limits on
  native (`LimitsPolicy::Adapter`; `LimitsPolicy` and `DeviceOptions` in `crates/gust-wgpu/src/device/options.rs`). A
  kernel validated through one entry point can exceed the other's limits, for example in a browser. For 0.1.0 the docs
  of both name the difference and nothing else changes (D132); whether they should agree stays in M8's portable-floor
  work (sanity-fable and sanity-opus, 2026-11-02).
- The crate-path question before m7.p: the macro writes `::gust::` in about 90 places
  (`crates/gust-macros/src`, tests excluded), MR renames the crates (D48) and m7.p adds more generated paths.
  Decide between `[lib] name = "gust"` on the renamed crate and a macro that resolves the imported crate path (the ROADMAP's MR row
  says the latter), before m7.p writes more of them (sanity-opus, 2026-11-02). Since m7.a1 the map code also names
  `::gust_wgpu` under GPU profiles (D99), so a user crate needs a direct `gust-wgpu` dependency; `cargo gust doctor`
  could name that for rustc's E0433.

## M7 follow-ups (filed during M7)

- Done (m14.arrlen, D330): generated host code bound a buffer with `as_entire_binding()`, so a pooled `GpuVec` passed
  through `as_buffer().as_wgpu_buffer()` showed its whole size class to the kernel (`arrayLength`, the previous
  owner's tail). The generated `encode` now takes a `wgpu::BufferBinding<'_>` per buffer parameter (storage and
  uniform) and binds it with `wgpu::BindingResource::Buffer`; a GUST buffer passes `buffer.as_binding()` and a
  `GpuVec` passes `vec.as_buffer().as_binding()`. Evidence: text assertions on the rendered snippet and one GPU test
  of a hand-built bind group of that form (`tests/gpu_vec.rs`); the generated text itself was not run. The open
  compile-and-run harness is filed under "Later engine proofs".
- Before MR publishes (D132): nothing left but the closing gates and the owner's publish (RELEASE.md). Done:
  `#[non_exhaustive]` with builders (mr.b3) and the wasm32 `Job` contract (mr.b4, D131), the CPU texture ownership and
  the classifier's ledger (mr.b5, D133), the filtering assumption and the default-limits docs (mr.p, D134), the fixes of
  the MR sanity check (mr.f, D135). Moved out of 0.1.0 (D132): the query of which gust-algo variant ran, with
  gust-algo's publication.
- mr.b2 follow-ups (Opus review): two examples call items mr.b2 hid (`render_wgpu_source`,
  `gust::spirv::words_as_le_bytes`), which works but teaches support surface; and struct variants of the public error
  enums can still be built and destructured outside the crate (gust-algo builds `DeviceLimit`), so a new field is
  breaking: variant-level `#[non_exhaustive]` is not taken for 0.1.0 (D132; a new field is a minor bump), so revisit it
  before 1.0.
- mr.b5 follow-ups (Opus re-check): the ledger's pattern probes have no match-arm position (`PATTERN_POSITIONS`, add one
  refused with `MatchPattern`); a classifier unit test of the map kernel passes an empty helper set and so sees a
  spurious `Unrecognised` (pass `helper_names` of the module); `Error::Borrowed`'s doc in `gust::cpu` still says "the
  buffer"; `expand` computes `helper_names` once per kernel instead of once per module.
- Done in M8 (m8.v, D132) and retired by D226 (2026-11-22): the CI job `semver` ran `cargo-semver-checks` for
  `gust-compute` and `gust-compute-wgpu` against the branch `release/0.1`. It has no baseline now (nothing is
  published, no release line is maintained) and returns with the first release (RELEASE.md, "The semver baseline").
- mr.t2 follow-ups (Opus review): xtask still starts the helper without the ETXTBSY retry (the two launches in
  `xtask/src/verify.rs`; xtask has no `gust` dependency); a third copy of `HELPER_VARIABLE` and `default_helper` is left
  in `xtask/src/release.rs`; `gust::slang` now checks the `slangc` version, so D72's `__gust_keep` follow-up can be
  revisited; a managed helper built before schema 3 is now picked first outside xtask, so rebuild it with
  `cargo gust build-helper`.
- `HeadlessDevice::enumerate(Backends::VULKAN)` returned no adapter once (the M6 close gates, `gpu-verify` at
  `f452a37`), then passed in `check-full` of the same run and 20 of 20 reruns. Seen again in m7.w's fix round
  (`an_adapter_that_does_not_exist_is_no_adapter` in check-fast, "index 0 is one past the adapters"; green on
  rerun). Find out whether an empty enumeration is transient on this driver under concurrent load, and whether
  `enumerate` or the test should report or retry it (m7.a1). (The `Error::Map` m7.r1 saw is a separate readback
  race, fixed in m7.rb, D97.) Third sighting: m7.rb's fix round (`an_adapter_is_chosen_by_index_and_by_name`, 12 of
  12 reruns passed); m7.rb's probe of about 360 concurrent enumerations found none empty. Further sightings: the pad
  gate of 2026-11-22 (RTX 5090) and gate t14c of 2026-11-24 (Radeon 890M). m14.enumr is the mitigation: `enumerate`
  and `enumerate_async` ask again when the list is empty (three attempts, as device creation does); whether it
  absorbs the real transient is unproven. Gaps that remain: raw `enumerate_adapters` calls bypass the retry
  (`device_options.rs` `coherent_storage_is_reported_only_when_the_adapter_offers_it`, `textures.rs`
  `adapter_offers_float32_filterable`, `device_share.rs`, gust-bench `wgsl_wgpu.rs`); a partial list (one of two
  adapters missing) is not retried; libtest captures the retry's `eprintln!` for passing tests, so a gate shows it
  only with `--nocapture`.
- mx.t0b: drop schema 2 from xtask's `check_helper_pin` once every helper in use reports schema 3 (mx.t0a accepts
  both so lanes on older trees keep working).
- The mutex that serialised gust-algo's GPU tests is gone (m7.r3; heavy tests share one lock). The first
  gpu-software run after `8027169` is the first lavapipe run of the parallel set: if it flakes, widen the heavy lock,
  do not bring the full mutex back.
- A generic POD gather (`gather<T>` for a user struct) needs generic GPU functions (M9's traits or a macro-level
  monomorphisation); until then the user writes the block-strided gather kernel (compact.rs docs, m7.r3).
- `compact::indices` makes four submissions and reduces the mask twice; the scatter could write the total
  (`positions[n-1] + mask[n-1]`) itself (m7.r3 review N3; m7.r4).
- `reduce` zero-clears its partials buffers although every lane writes its slot; skipping the clear needs a
  non-zeroing `GpuVec` constructor in gust-wgpu (m7.r1 review item 11; m7.r4 or m7.p). The scan's `out` is
  zero-filled the same way (one clear of n elements per call, 2 GiB at 2^29; m7.r2 review), and so is the map's
  output (`map_on`, `map_gpu`; m7.a1 review N2: name it in m7.a2's timing conditions).
- Tidy follow-ups (m7.t1): the `element()` lookup is shared (m7.t2) and the ETXTBSY flake is fixed (m7.f1); the
  rest of the cleanup scout's list waits for the M7 close.
- gust-algo GPU lib tests: twice, on `1278b61` and on `88ac459`, the test binary died with STATUS_ACCESS_VIOLATION
  (0xc0000005) while `gpu_v1_float_sum_of_the_tie_ladder_is_within_the_bound` and `gpu_v1_runs_the_deepest_schedules`
  ran (over 60 s each, other lanes' builds on the machine, about 2.7 GB of video memory spilled to shared memory the
  second time). Both times the same tests passed later in the same gate run, and on `88ac459` the binary alone passed
  with one thread and twice with default threads. Not reproduced alone, so the faulting test is unknown. Next: a
  slice that runs the deepest GPU tests serially (one device, or a test lock), and a run under a second GPU process.
  Both runs were re-run green at their merges. This is the probe slice (M7 sanity, Fable/Opus): the deepest gust-algo
  GPU tests serially, and beside a second GPU process. It also times the dense64 cell (m7.a2 follow-ups).
- mx.p1b follow-ups: each pixel call creates its own attachment (64 MiB at n = 2^26), which wgpu zero-fills before the
  pass, so a batch of k cap-sized calls holds k times that until the submission ends; the cheap form is one attachment
  per batch, sized to its largest call (no pass writes it), and a cached one later (dropped, never `destroy`ed). Since
  mr.b3 the attachment is created in an out-of-memory scope, so running out of memory there is `Error::OutOfMemory`. The
  generated host refuses pixel kernels (`ShapeUnsupported`); MX ships no pixel snippet. Twice in this slice's runs, a
  Gpu-suite test failed once with `NoAdapter` (`limits`, `device_options`) and passed alone and on rerun: adapter
  enumeration can fail transiently while other GPU work runs.
- mx.p1c follow-ups: a mismatch-ledger row (DIFFTEST §7) for `pixel` against `grid` in `f32`, if a corpus program ever
  shows a bit difference (D128 records it as an observation). The grid-only rebuild path of `--shapes`
  (`execute_shapes`) is tested only in parts, because the corpus has no program the classifier refuses. The shape-bench
  smoke once showed K3L at 1024 elements at 0.42 ms as `pixel` against 0.023 ms as `grid` (about 18 times); the
  quiet-window run of the MX close settled it as real, not noise: `pixel` takes 8.5 to 21 times the best `grid` width
  for K3L, and 6.5 to 11 times for K3 at 1024 and above (the render pass's time, STATUS MX close record iii). Closed.
- m7.av follow-ups (the access violation above; STATUS m7.av to m7.av4c): the crash is in the Vulkan validation layer of
  Vulkan SDK 1.4.357.0 (its bundled mimalloc 3.3.2), needs concurrent tests, and disappears with the layer disabled; it
  is a fault of the test environment, not of GUST, wgpu or the driver. Gates keep validation on, because the layer
  catches API misuse; a Gpu-step crash with rc 0xc0000005 is rerun alone, as before. Mitigated on the development PC by
  D149 (a newer layer through `VK_ADD_LAYER_PATH`, 30 of 30 clean); retired by an owner install of a Vulkan SDK whose
  layer bundles mimalloc 3.4.1 or later. An upstream issue is not needed: mimalloc 3.4.1 fixed it. Not needed now: the
  shared test-device helper per binary (m7.av2's change stays; fewer devices presumably start fewer of the layer's queue
  threads), and crash-dump capture. If a crash ever shows a stack outside the layer, reopen this. dense64 (m7.a2
  follow-ups, below): the dispatch is tiny (0.015 ms); the whole call takes about 14 ms warm and 37 to 68 ms after about
  3 s of GPU idle, whether the CPU sleeps or spins. A guess, not a finding: the idle PCIe link or power state slows the
  copies. Next: one run of the probe with no other GPU work, then fix the README cell text and add a warm-up to the
  README bench.
- m7.p follow-ups: `doctor` and `check` list only a `par_for!` kernel's origin site (`Record.sites` holds them all);
  the naga layout gate skips `par_for!` kernels (take their descriptors through the hidden `descriptor;` form, or
  delete it); the over-cap error is `map::Error::Device`, not an extent variant (needs `Extent` in
  `crates/gust/src/map.rs`); a `macro_rules!` that passes one body in from two sites gives two calls with one call
  line; the GPU tests of a taller workgroup cannot see a missing axis in the guard (only the twin can); xtask does not
  check the cpu-target `par_for` line.
- Gate honesty (M7 sanity, Fable/Opus): xtask does not assert the cpu-target `par_for` line (m7.p, above); the
  lavapipe schedule skip shows only on stderr, so put it in the gate summary.
- m7.d follow-ups: staged graphs are 1D only, and graph/hazards.rs validates with the x axis before `prepare_node`, so a
  16x16 dispatch with a shared buffer fails with `BufferLength` and a zero y or z axis is refused rather than `Ok`
  (still open); `Call::element_count()` is the x axis only, a trap for buffer sizing; for m7.g2 the
  twin walks the grid x-fastest, so a 2D workgroup is not contiguous and a lockstep twin must group by workgroup;
  the twin at 2^32 invocations has not run (validate only).
- m7.r4 follow-ups: a pre-registered statistic for any re-run (the 890M half, D121, kept v1 on a reading chosen
  after the run); re-measure if the pool's zeroing or an unzeroed `GpuVec` constructor
  lands (the small-size win is per-call overhead); a public way to learn which variant (and so which f32 bound) ran
  (filed under "Before MR publishes"). Measure the cost of the map output's zero-fill: per r4's notes, v1's small-size
  win is mostly one zeroing fewer (M7 sanity, Fable/Opus).
- m7.c follow-ups: the `cpu` map copies its host slices once in `bind` before the chunked read; borrowing them
  would cut vector-add's serial part (m7.c review). `par_for!` and user kernels stay sequential on the `cpu` target
  (D119); a chunked `par_for!` would need its own write-set proof. Parallel CPU map (M7 sanity, Fable/Opus): the
  chunk floor F = 2^18 is counted in elements, not work, so the 64-step polynomial gets 3 threads at 1e6. Benchmark
  against rayon (the a2 bench has `cpun`), and consider a work hint.
- m7.a2 follow-ups: the README map table's 64-multiply-add cell at 4.2e6 takes three to four times linear
  scaling from 1e6 in all three runs (smoke and two published) while 1 and 256 multiply-adds scale linearly
  (not investigated). Probe slice (M7 sanity, Fable/Opus): time the dense64 cell at 4.2e6 with timestamp queries; in
  run 1 dense64 took 69.95 ms and dense256 took 69.88 ms, and across runs the cell took 43.6, 50.9 and 70.0 ms.
  Also: a `#[gpu_fn] fn` from an artifact under `native` (the workspace profile pin requires
  `slang-runtime` on every
  example's gust-wgpu, and `native` refuses it; tests/precompiled has no `#[gpu_fn] fn`); `map_async` runs in
  headless Chrome inside `check-web` (web-vector-add awaits `double_add::map_async` and fails unless the page logs
  `GUST_OK`), on one adapter and browser only, and it opens a second device through
  `default_device_async` beside the explicit one; the resident chain's count sees only pooled buffers, so a
  submission or read-back counter would close the gap (m7.a2 review).
- m7.a1 follow-ups: a `#[diagnostic::on_unimplemented]` on `MapArg` so a type mismatch
  reads in GUST's words (re-pin the two check-ui fixtures); `missing_docs` fires on generated constants of both
  `#[gpu_module] mod` and `#[gpu_fn] fn` (older); `TooLong` is unit-tested only.
- m7.a0 follow-ups (filed at the M7 close): only `create_zeroed_buffer` has an `_async` sibling, and only on wasm32;
  `try_create_typed_buffer` has none, and the wasm32 synchronous forms apply the size pre-check without the
  out-of-memory scope. The out-of-memory path is unit-test only (no allocation was driven to a real device
  out-of-memory), and the branch that reports a non-out-of-memory scope error as `Error::Poll` was never observed on
  hardware (D123).
- Storage barriers (`storageBarrier`: a workgroup barrier over storage memory): M7 has `workgroup_barrier()` only
  (D100, D101); the storage form was planned for M8 and moved out of it (D147 records that it left M8: recorded, not
  built; M8 shipped subgroup operations, variants, routing and the opt-in floor instead). It orders the accesses of one
  workgroup and gives no ordering between workgroups of a dispatch.
- docs/ARCHITECTURE.md: the paragraphs "Shapes" (mx.k) and "Layouts in the record" (m7.lv) sit under `### gust-algo`
  and belong with `gust-macros` and `cargo gust`; move them (m7.x3 review, older text). STATUS tidy (M7 sanity,
  Fable/Opus): the "Latest DX evidence" section is dated 2026-10-23 and needs the same cleanup.
- Oracles to adopt (M7 sanity, Fable/Opus): naga's uniformity analysis, as a second rejecter for D101; the WebGPU CTS
  barrier and memory-model tests; Decoupled Fallback (Smith, Levien and Owens), whose bounded spin may fit a reworded
  no-forward-progress rule; cubecl-reduce, for speed only; wgpu's `util` helpers for readback staging.
- The a2 bench's log header template says "base ... plus the working tree" and "shared machine: yes ...
  provisional", but the published runs were built on a clean `ea258f9` in a quiet window; fix the template text
  (M7 sanity, Fable/Opus).
- A decoupled look-back scan: not built. It needs an inter-workgroup wait, which AGENTS.md rules out ("No GPU
  inter-workgroup spin waits"). `gust-algo`'s scan stays the multi-dispatch form of 2k + 1 dispatches (v0 and v1).
- The scan `_wrapping` form the M7 plan promises after m7.w: not built. The GPU scan already wraps (plain `+` on
  `u32` lowers to the same Slang as `wrapping_add`, D87); only the twin differs, and the debug twin panics on
  overflow where `reduce::sum_wrapping` wraps (`crates/gust-algo/src/cpu.rs:91`). Add `scan::inclusive_wrapping` and
  `exclusive_wrapping` (twins only) in its own slice or with M9.
- M8: naga 30 rejects an `i32` lane id in `subgroupShuffle`, `subgroupBroadcast` and `quadBroadcast`, which WGSL
  allows and Slang emits; filed by the owner as https://github.com/gfx-rs/wgpu/issues/10818. The M8-S1 workaround
  rewrites the id to `u32` in the exported WGSL; drop it when a fixed naga is pinned.
- Type inference for an unannotated literal `let` from its uses (M6 close ruling 3, D96): m6.z2 ships GUST-E0326
  alone because no kernel, fixture or example has such a let and inference needs a typer the lowering does not have
  (estimated 600 to 800 lines; plans m6/z2-measure, 2026-11-02). Inference would also close the float case D96
  documents (rustc's `f64` fallback for an unconstrained float literal against Slang's `float`).
- `crates/gust/tests/diagnostics.rs` `scripted_failing_helper` writes a shell script and runs it at once; on Linux a
  sibling test thread's `fork` can inherit the still-open write handle, and the exec fails with `ETXTBSY` ("Text file
  busy", `HelperUnavailable`). Seen once in CI on `0b0cfaf` (Slangc tier, green on rerun). Retry on `ETXTBSY` in the
  test, or write every scripted helper before any test spawns.

## MX follow-ups (filed at the MX close)

- Phone and tile-based GPU measurement: the hypothesis that a fragment pass beats compute on a tiled GPU (X-S1 notes)
  is untested, and no document claims it (D95, plan F9). `examples/web-vector-add` is the browser vehicle (mobile
  Chrome on a WebGPU-capable phone); `examples/shape-bench` is native only (`slang-runtime`, no wasm32 build), so it
  would need a native Android/Vulkan build of shape-bench. Needs a device; until one is in the hardware set, no speed
  claim about `pixel` is made anywhere.
- User-owned render targets (Breeze, P2): `pixel` outputs are fragment storage writes (D120), so no call takes a
  `GpuTexture2d` as an output. `TextureUse::TARGET` exists as a flag and maps to a render attachment, but nothing
  consumes it. A user-provided target as a `pixel` output (and depth, stencil, blend, `discard`, interpolated inputs)
  waits for Breeze's `vertex` and `raster_fragment` shapes and the reserved `Body` tier.
- Converting texture formats: the dialect has the nine 32-bit formats (`R32/Rg32/Rgba32` x `Uint/Sint/Float`), and
  `StorageTexture2D` read-write only for the three `r32` ones (D90, D120). Unorm, snorm, 8- and 16-bit formats, sRGB,
  and read-write on wider formats (an adapter-specific wgpu feature) are not built; each needs a twin conversion rule,
  a golden and a ledger row. Texture arrays, 3-D and cube textures and mip levels are not built either.
- Pixel outputs as render targets: not a task. Storage-write `pixel` is adopted (D120, X-S3 outcome B: 0 differing
  words against `grid` and render targets on the RTX 5090 and the Radeon 890M, and cheaper per call). Render-target
  outputs return only with the user-owned targets above.
- 2-D `pixel` calls: a call is one-dimensional (`y` and `z` other than 1 are `ShapeUnsupported`, also in a graph node
  and on the twin), and the element is `y * 8192 + x`. `(x, y)` ids need an output width rule; one option is a buffer
  that knows its width (a texture target, so it would go with the user-owned targets), another a `Shared` output of
  `x * y` elements. The extent form of `pixel` is open.
- The preservation mode: a `pixel` kernel must write every output on every path (E0726), so a kernel that leaves an
  element unwritten, or reads its own output, is `grid`-only. Preserving the old value (copy the buffer in first, or
  rely on the in-place storage write) would widen `compatible_shapes`; relaxing the rule needs a DECISIONS row. The
  classifier's reach is the cost: of the ten examples that set a workgroup size, 4 of 21 kernels are `pixel`-eligible
  and 17 are not (DIFFTEST, "Shapes"). The reasons a preservation mode would move are E0726 (2) and some of E0728 (8:
  output reads and component writes); E0725's three scatters stay `grid`-only. A `return` lowering needs a second
  hook, which the profile's kill rule forbids today (D88).
- `GpuVec` textures: there is no texture in `GpuVec`, the buffer pool or the staged graph. A graph refuses a kernel
  with a texture or sampler parameter (`Error::UnsupportedParameter`), and a texture is created and written by hand
  (`create_texture_2d`, `write_texture`). A resident texture type with pooled storage, and graph nodes that carry
  textures, are open.
- SPIR-V execution of the goldens, after 0.1.0 (slice mr.v: D95 placed it in MR, the MR plan's Q5 deferred it to 0.1.x,
  D132; it replaces the M6 follow-up of the same gap, sanity-opus 2026-11-02, ruling 4). `gust-wgpu` executes WGSL only
  (D82). A passthrough needs `Features::PASSTHROUGH_SHADERS` (wgpu 30), a second `create_shader_module` path and a
  per-adapter record, all in `gust-wgpu/src/compile/` and `gust-wgpu/src/headless/`. 0.1.0 ships the exported SPIR-V to Vulkan users, and MX adds
  nothing that executes it: the SPIR-V of the golden sets (`textures` and `pixel` among the eleven) is validated with
  `spirv-val` and nothing more. The same gap leaves the matrix and uniform layout decorations unexecuted (SEMANTICS
  section 4).
- Classifier test gaps (mx.x review of part 1, item 14): five rejection reasons have no `check-ui` fixture. Four are
  pinned by `validate/classify/tests.rs` only (workgroup memory, `LocalId`/`GroupId`, a write to one component of an
  output, a `StorageMut` that is never written), and `OutputOther` (E0728 for an output rebound or passed to a helper)
  has no test at all. A small validator slice: one unit test for `OutputOther`, and a fixture each for the four where
  rustc adds no second error (add them to `tests/ui/shape-*`).
- Pixel-vs-grid `f32` in the ledger: D128 makes a bit difference between the shapes an observation. SEMANTICS section 7
  has no row for it (the record is in section 1 and DIFFTEST, "Shapes"; the K3 form that showed 4 ulp was not kept).
  File a row with a kernel of that shape (an unfused multiply-add chain after a division) and pin the observation per
  adapter kind, so a driver change shows up as a NOTE, as the other unenforced rows do.
- Owner-run on the Radeon 890M (not a gate, and none may stand in for the RTX 5090):
  `cargo test -p gust-compute-wgpu --test pixel --test textures --test shape_refusal` (cheap), which would be the first
  GUST `pixel` or texture kernel on that adapter; and `examples/shape-bench`'s 890M row, with the 890M as a second
  adapter for the identity test. The RTX 5090 table of the bench is done (a quiet window, STATUS MX close record iii;
  the table file is in the work area, not in the repository).
- The cross-shape batch on lavapipe is a step of the `gpu-software` workflow since slice mx.z (VALIDATION, "The
  differential batch"): `check-difftest --seeds 1-2 --shapes grid,pixel`, on the pull-request list and the nightly
  list. It took 25 s including its build on a warm runner (lavapipe run 42071043309, 32 programs as `pixel`, 0
  mismatches). The workflow header's five-minute rule for pull-request steps admits it as the one exception, by the MX
  close (close ruling 4, recorded as D129); if the pull-request job's time becomes a problem, give the step the
  nightly condition.
- The bit-for-bit `f32` gates and D128: the `f32`, `Vec2` and `Vec4` identity tests of `tests/pixel.rs` and `check-web`
  compare bits, and their bodies (moves and one correctly rounded `f32` addition) leave the driver no freedom, so they
  agree with D128 today. Keep it so: a new `f32` body with a division or a multiply-add belongs in the difftest's
  interval judgement, not in a bit gate.
- Pixel gaps in the evidence (SEMANTICS section 1 states each): integer vector outputs (`IVec2`, `UVec4`, ...) are
  admitted by the classifier and have never run as `pixel` outputs; a linear `sample` in a fragment has not run (the
  nearest sampler has, against the twin); `bool`, struct and 3-wide outputs are `grid`-only "for now" (the list is
  mx.c's, kept after D120 removed its reason); the browser run of the `pixel` form covers one hardware adapter and not
  the software one (`check-web --chrome-arg` for SwiftShader); and the browser has no typed refusal for an adapter
  without fragment storage writes (the next item).
- No typed refusal in a browser for missing fragment storage writes, and probably no case for one. WebGPU has the limit
  `maxStorageBuffersInFragmentStage` (W3C Working Draft, section 3.6.2 "Limits"). In core WebGPU it equals
  `maxStorageBuffersPerShaderStage` (default 8), so a core adapter has fragment-stage storage buffers. In compatibility
  mode Dawn defaulted it to 0 when it added the limit (Dawn commit `ac380332`), and a later Dawn change ("Compat:
  unlower limits") may have raised it; the current value per browser is not checked. So only a compatibility-mode device
  could lack them. `wgpu::Limits` has no field for the limit (wgpu-types 30.0.1; wgpu's own `webgpu_sys` declares it and
  nothing reads it), and wgpu 30's WebGPU backend sets no `featureLevel` and reports every downlevel flag, so
  `fragment_storage` is true in a browser and `require_fragment_storage` (`crates/gust-wgpu/src/render.rs`) never
  refuses there; a native adapter without `FRAGMENT_WRITABLE_STORAGE` gets `ShapeUnsupported`. If a browser adapter ever
  lacked the writes, it is expected to fail when the pipeline is created, as a WebGPU validation error in the console,
  and `examples/web-vector-add` would end in `GUST_FAIL ... no fragment wrote the output` (its sentinel finds the output
  unwritten), not a typed `Error`. That chain is expected, not observed, and the README's Pixel section says only that.
  If a typed refusal is wanted after all: read the limit through `web_sys` on wasm32 before the first `pixel` call, or a
  canary dispatch; each is its own slice. Reporting the missing `Limits` field to wgpu is a public act and an owner
  decision; nothing is filed.
- Linear `sample` against the device's filter precision. D92 and `linear_error_bound` assume the filter weights are
  quantised to 8 bits (the `2^-8` term); Vulkan guarantees only 4 `subTexelPrecisionBits` (from the specification, not
  read from any device here). The RTX 5090 already reaches 0.977 of the bound under repeat (VALIDATION, `textures`
  row), so the margin is thin. Not measured on any other device. Before a second vendor (the 890M, an Intel or a phone
  GPU) runs the linear `sample` tests, compare the bound with that device's `subTexelPrecisionBits`, or measure its
  weights the way the WebGPU CTS's `textureSample*` tests do (the CTS harness itself is not adopted).
- Tidy: the `pixel` lowering emits a dead `_S1` line in the fragment WGSL (harmless; mx.w review nit 6). The per-call
  attachment, the missing pixel snippet in the generated host code and the out-of-memory panic of the attachment are
  already filed under "mx.p1b follow-ups". Two code comments contradict the code or the docs: `cpu/texture.rs:139`
  says "A nearest read has no tolerance: compare it exactly", while SEMANTICS and the textures test allow a 1/128 band
  next to a texel edge; and the usage text at `xtask/src/main.rs:136` lists `check-difftest` before `check-precompiled`,
  while `check-full` runs it last (`verify.rs:141`).

## MR follow-ups (filed at the MR close, D135)

- `gust-compute-algo`: D110 left `gust-algo` unpublished in 0.1.0 and D124 records the library as built. Publishing
  it needs a package name in D48's scheme (`gust-compute-algo`, library name kept), the query of which variant ran
  (moved out of 0.1.0 by D132), its own stability section, and check-release with five packages.
- A prebuilt reflection helper per platform: `cargo gust slang build-helper` compiles the helper with a C++ compiler
  against the managed Slang. A prebuilt binary per platform, fetched and checked like the Slang pin, would drop the
  compiler from the first-user path (MR plan, mr.z).
- `#[gpu_module(crate = ..)]` and a `$crate` forwarder in `par_for!`: generated code names `::gust::` and `::gust_wgpu::`
  (D106), so a consumer that renames a dependency adds `extern crate <name> as gust;`. A `crate = ..` argument, and
  `par_for!` forwarding `$crate`, would remove that step.
- Release tooling for 0.1.x (the Fable and Codex sanity checks): `cargo-semver-checks` (done in M8 as the CI job
  `semver`, above, D132; superseded by D226: the `semver` job is retired) and still open `cargo-release` or `release-plz` for the four-way version bump RELEASE.md does
  by hand; `cargo-msrv` adds nothing the MSRV gate lacks. check-release stays the gate: no tool builds the README
  recipe from the unpacked crates.
- check-release R5 against docs.rs: closed by m10.r1 (R5's full run builds each docs.rs target on nightly, wasm32 for
  gust-compute-wgpu included, and fails without the nightly or a target; `doc(cfg)` makes `--cfg docsrs` do something).
  Still open: nightly cargo warns that `crates/gust-macros/Cargo.toml` has no `[lints]`; the opt-out
  from the workspace lints is deliberate, and an empty `[lints]` table would say so, but the gust-macros test
  `only_this_file_allows_the_barred_syn_items` bars any lints table there, so that test changes with it.
- The README recipe prints no adapter name, so a run of RELEASE.md step 5 does not say which adapter ran it (probe
  mr.e). Printing the adapter's name in the fixture `xtask/src/release/hello-gust/` and README's block (R7 keeps them
  equal) would.

## M8 follow-ups (filed during M8)

- wgpu trunk has `max_storage_buffers_in_fragment_stage` and `max_storage_textures_in_fragment_stage`; wgpu 30.0.1
  does not. Adopt them in `gust::limits::PORTABLE` (m8.f) at the next wgpu bump.
- gfx-rs/wgpu#10876 (filed 2026-11-07): an opt-in `REQUIRE_FULL_SUBGROUPS` for compute pipelines on Vulkan. Until
  it lands, D140's full-subgroup assumption rests on the behaviour of the six adapters tested.
- Subgroup evidence (the m8.s review): an end-to-end `cargo gust build` of a body that calls a subgroup operation;
  a Radeon 890M run of tests/subgroup.rs (the tests open the first Vulkan adapter); a check that shows which body a
  CPU dispatch ran (the one-lane shadows give the portable output); a literal lane of 128 or more refused in the
  macro. `i32` broadcast with a literal lane and `f32` broadcast with a computed
  lane ran on the RTX 5090 and on lavapipe (run 42573264225) but never on the 890M (m8.z added the two cells to
  tests/subgroup.rs).
- For the 0.2.0 release (the m8.v re-check; done in m8.x2): RELEASE.md's "Releasing 0.2.0 from main" now lists every
  version literal (the README's renamed-dependency example, "Not supported in 0.1.0" and "known limit of 0.1.0", the two
  crate READMEs' `~0.1`, the doc comment of `cargo-gust`'s `main.rs`), and CHANGELOG's `toml` text left "may break" for
  its own section (superseded by D226; the `semver` job is retired). Open at release: rerun the `semver` job and update the "Compatibility with the unpublished 0.1.0 line" part of the
  CHANGELOG entry (run id and counts).
- The routed device handle (D136, D137; spike m9.h, built in m9.h1 as `gust::routed::RoutedDevice`, additive, `Run` and
  `Call` unchanged) is built for storage buffers only. What remains: uniforms, textures and samplers through the handle
  (the `GpuUniform` and `SampledCall` paths need the same two-sided mirroring); asynchronous submission (every call
  through the handle finishes inside `submit_call`, so there is no GPU overlap); transfers (a call that changes side
  copies the whole buffer, and D35's transfer insertion is the real answer); and a measured cost, the transfer cost and
  the handle's overhead against a direct call, which no run has measured.
  Review nits left open (m9.h1 re-check): the `Error::NoGpu` rustdoc still says "or its buffer was made before a GPU
  existed" (that case is now `ForeignBuffer`); `routed_handle`'s panic test passes on the code before the
  mark-before-dispatch fix too (the GPU test proves the fix; say so or drop the claim); a wait that fails after
  submission is untested; `SideRun`'s `on_unimplemented` message is untested; the `map_on` limit could say that
  `name::map` already follows the route (D65). The closing evidence must record the wasm32 check's command
  (`GUST_PROFILE=web`, `wasm32-unknown-unknown`): m9.h1's log was a cache replay.
- The reflection helper's schema 4 (m9.r2h re-check nits): wrap the helper's lines 175-177 at 120 characters; add a
  test that a `ConstantBuffer` bound before a `StructuredBuffer<float[4]>` does not leak the constant-buffer flag;
  print the schema on xtask's build-into-target path too (only the `GUST_SLANG_REFLECT` path prints it).
- Re-probe browser subgroups (the dropped slice m8.u; probe u0) when a wgpu release above 30.0.1 exists. At 30.0.1 the
  WebGPU backend does not map `SUBGROUP`, naga refuses `enable subgroups;` and a non-`u32` lane id, and trunk has
  moved (MSRV 1.95 against GUST's 1.90). Open upstream: gfx-rs/wgpu#10876, #10818 and #5555. A pin bump also retires
  or re-exports the WGSL fix-up (`gust::slang::wgsl::fixup_subgroups`).
- The `device_options` adapter-enumeration flake: `an_adapter_that_does_not_exist_is_no_adapter` (gust-wgpu
  `tests/device_options.rs:86`) failed once on the two-adapter development PC (enumerate returned 0, then index 0
  opened). The mx.p1b note above records the same family: a Gpu-suite test (`limits`, `device_options`) failed with
  `NoAdapter` in two runs while other GPU work ran, and passed alone and on rerun. Not caused by M8. Fix when it
  recurs: retry the enumeration, or fail with a message that names the empty enumeration (a test is never skipped
  silently, AGENTS.md).
- The portable floor (`limits = "portable"`, GUST-E0746) checks `#[kernel]` functions only. It does not check the
  `#[gpu_fn] fn` element-wise maps or `par_for!` calls, which stay with the launch checks of `gust-compute-wgpu`
  (`DeviceLimit` at run time). README's "The portable floor is opt-in" bullet, SEMANTICS' "The portable floor (opt-in,
  m8.f, D143)" and DIAGNOSTICS' GUST-E0746 entry say so. A build-time check for them is open and filed with no slice.
- A run of `crates/gust-wgpu/tests/subgroup.rs` on the Radeon 890M with adapter selection (`DeviceOptions` by index or
  name; the tests open the first Vulkan adapter, so the 890M column of SEMANTICS' subgroup table is "not run"). About
  fifteen minutes; it closes that column.
- `crates/gust-algo/examples/sg_ab.rs` (the subgroup A/B program of m8.e; VALIDATION.md, "Subgroup evidence") is
  compiled by the workspace builds and never run by a suite, so its table rests on the hand runs recorded there. Run it
  from a suite (or from `check-full` on an adapter) if the table is to stay checked; filed with no slice (after M8).
- Subgroup evidence leftovers (the m8.e review and re-check); both are open and filed with no slice (after M8):
  - `evidence::sum_u32`'s size guard puts the device's minimum in `DeviceLimit.maximum` (the limit is now spelled
    `subgroup_min_size`; `DeviceLimit` has no field for a minimum);
  - the gate scripts' START lines name the commit but not a hash of the uncommitted tree.
- Routing driver leftovers (the m8.r2 review and re-checks):
  - no `cargo gust` command builds a routed release binary (only `run` and `test` compile one); add one, or a
    `cargo gust build --bin` mode (owner's call: it extends D67's command list);
  - no test fails if `build` stops using `routed_runner` (accepted for M8: exported artifacts do not depend on
    the route).

## M9 follow-ups (filed during M9)

- The SPIR-V route on Mesa lavapipe gives a wrong `(x as f32) as i32` (m9.z; CI run 43535559010, workflow
  `spirv-route`, Mesa 25.2.8, LLVM 20.1.2): CT-80 and CT-84 `CastInt` return `x` itself for `x = 16777217` and
  `-16777217` where Rust gives 16777216 and -16777216; the `CastFloat` half is right, and the same rows pass through
  the route on the RTX 5090 and through WGSL on lavapipe. Triage on the CPU (scratch under `run/spikes/m9.z/`):
  slangc 2026.22's SPIR-V for the `casts` kernel is a plain `OpConvertSToF` then `OpConvertFToS` of its result, with no
  decoration (`RelaxedPrecision`, `FPFastMathMode`) and no fold; naga 30.0.1's writer (read, not run: no naga CLI was
  built) puts an `FClamp` between the two. Cause: a hypothesis, that Mesa's optimiser folds the undecorated pair to
  `x`. Policy (D39, the edge-case policy): a documented limitation (SEMANTICS section 15, README), not chased; the
  coretests accept `x` itself for those two slots only on a software adapter with the route taken. What would close
  it: a one-kernel probe of the pair on lavapipe alone, the same module through `spirv-opt` and `spirv-reduce`, a
  Mesa report if the fold is confirmed.
  The `continue-on-error` of the `spirv-route` workflow is gone since the first green run (43561965483, m9.z round 2).
  The earlier run was the first lavapipe measurement of the route: only the coretests target failed. Filed, not fixed:
  the variable rule is repeated in `workgroup_zero.rs` instead of shared with `software_adapter_verdict`, and the wiring
  of the variable has no test (only lavapipe CI runs it).
- A pattern binding, a `for` variable or a closure parameter that shadows a value parameter still gets a false
  GUST-E0333 on a `&mut self` call (m9.z round 3 fixed the `let` shadow and its block scope only; Opus round 3 N5).
  The validator keys the by-value parameters by name and removes a name only at a `let`.
- m9.x3 nits (Opus review and re-check): the comment on the raw Option/Result method test
  (`crates/gust-macros/src/tests/raw_identifiers.rs`) says it covers the Option and Result usage scans, which it cannot
  (any program calling `is_some` or `is_ok` names the type elsewhere); drop the redundant method arms of those
  scans or reword the comment; `names.rs` has a 143-column line; the rc records of revert experiments say rc=0
  whatever the tests did (only the logs show it).
- One M9-feature program has run in a browser (Tint): the gallery's `state-machine` (G7, an enum and `match` program)
  ran once through the `check-web` runner in headless Chrome 156 on the RTX 5090, Tint took the artifact and every
  record equalled (m10.g9; `gallery/state-machine/README.md`, STATUS). The other M9 fixtures (methods, tuples, arrays,
  closures, traits and generics) have no Tint run (Opus sanity check of M9, which asked for one `check-web` of them).
  The rest was not started in m9.z.
- m9.r2b re-check nits: two of the mutation checks reach only the array check, two `ArrayOf::ELEMENT_OK`
  assertions have no doctest, and the stride message names `Vec3` where it means any 12-byte element.
- m9.e1 re-check nits: an enum local named like the binding of an `Ok(m)` arm in a `Result` match gets a false
  E0122; a malformed enum that is also a field reports E0211 before its E0122.
- m9.e2 re-check nits: a value `match` in the tail of a nested block or `if` is still E0518 rather than E0419; a
  `return 1u32` arm in a tail `match` gets E0419's "gives a value" wording.
- m9.f1 re-check nits: no test has two kernels where only one wraps a list in `__gust_keep`; seed 31 (where the
  bug was first seen) was not rerun alone after the fix (the 64-seed run covers it).
- m9.t limitations and nits: tuple comparisons are refused (E0213) although slangc lowers them with Rust's
  semantics, a slice with GPU cases can admit them; an enum bound by an unannotated destructuring loses the E0122
  cast check; a workgroup array parameter and the invocation id are not yet refused as tuple literal elements
  (no wrong value); the element check uses the GRID profile's parameter types only; a helper named like a known
  method (`len`, `min`) that returns a tuple can over-refuse `==` by name.
- m9.d1b re-check nits: `return` inside a `match` arm is written in 24 programs of the wide run but runs in only
  4; DIFFTEST.md says a build-failure shrink needs no GPU dispatch, but the measured shrink took 514 s for 60
  candidates; a GPU-free slangc sweep is a candidate CI step; the summary parser in `xtask/src/difftest.rs` has
  no unit test; the rc file's iteration lines are unlabelled.
- m9.r1 follow-ups: in the GPU test, `ops_local` and `ops_param` weigh their last two elements `e[3] * 10 + e[4]`,
  so some wrong pairs of `%=` and `^=` results alias (use `* 100`; re-check R-N2); the OOB ledger has no KM row for
  a function-scope array (KM-11 covers buffers; a row needs `mismatch.rs`); a plain-`=` hoist of the value into a
  temporary would let E0421 accept `out[c.n] = c.next()` in Rust's order (not compound: `Vec*`/`Mat*` `op=` reads
  the place first).
- m9.d1c follow-ups: the shrinker has no identity class for a wgpu/naga validation failure (N6, carried by m9.d1d); the
  mutant batch pin counts any compound set, not only the tuple element shape; builders overwrote failing logs (keep
  `.failN.log`).
- m9.shift follow-ups: a folded constant amount (a `let` local holding a literal, a sum of literals, a float
  literal cast) passes GUST-E0335, slangc folds it and naga rejects the WGSL; mask or fold the amount in the
  emitter, or refuse it with a small constant folder. Re-check nits: the hint could print the amount; KM-04
  claims negative run-time amounts mask, not measured on a GPU; a negated literal too large for `i128` is shown
  raw; the `int` cast alias and `as (u32)` have no test.
- Order audit follow-ups: `&&` and `||` short circuit has no named compiler test (the difftest covers it); the
  storage-place order shape belongs to m9.d1d. `out[atomic_add(&mut ctr[0], 1u32) as usize] =
  atomic_add(&mut ctr[0], 10u32)` on the same cell: Slang takes the index's atomic first, Rust the value's; recorded
  in SEMANTICS section 11 (m9.z) as a known difference with its rewrite, with no code change. E0421's mutating-call
  search still sees module methods only, not atomics; refusing an atomic in both the index and the value would
  replace the note (and the form was not run on a GPU in m9.z, only read in slangc's WGSL).
- Remove `__gust_xor`: with Slang 2026.22 (#14324) bool `^` is valid WGSL from naga's view; emit `^` directly and
  re-bless the goldens that change (D173). Done (m14.xorrm, D333); needs slangc 2026.22 or newer, so release/0.1
  (2026.20) must not take it.
- Let `^=` match `+=` in the E0421 rule (`validate/operators.rs`): measure the evaluation order of the plain `^=` on an
  indexed place with a `&mut self` call on the right with a GPU order test, then drop `BitXorAssign` from the rule and
  from the difftest generator (`tests/difftest/src/generator/array_gen.rs`, which mirrors it).
- m9.x1 nits (the compiler-tag check now reads the `{` lines of `crates/cargo-gust/src/testdata/schema3/expected.txt`
  and counts a tagged file that is not UTF-8 or holds a NUL as a problem, m9.z): a JSON top level that is not an
  object passes the tag check; no test shows that `lint_tracked_files` calls it (the pure `compiler_tag_check` is
  tested, the loop is not); exact equality would reject artifacts of a future
  `VALIDATED_BUILDS` entry (say so in the help). A test process left from a killed run could append to the new route
  log after the delete (a per-run log name closes it; the delete's doc comment gives another reason). New lines over
  120 columns in driver_sentinel.rs, spirv_route.rs, lint.rs and DIFFTEST.md. DIFFTEST.md: cite the gust-macros
  regression test that expands a generic method returning `T` (the compiler accepts it), write "rustc's E0499 /
  E0502", say that `--shrink` refuses `--export-dir`, and `bump_once` is a result field of the m9_arrays GPU test.
- m9.d2 nits (the DIFFTEST.md wording, the shape rename and the five lost vector forms were done in m9.x1): thin
  floors (mut-through-T 1 of 3 executing, self-root 2 of 5). A lowering that reverses only impl-call arguments may
  pass G5 and be caught only by the wide run.
- m9.g2 nits (the documentation ones were fixed in m9.x2). Left from round 1: `T::m(&t)` gets E0302's generic text
  (suggest `t.m()`; pin a unit case); a kernel with a `where` clause and no generics is still accepted; no fixture has a
  generic inherent method on an enum impl.
- m9.p nits: the licence evidence names its search strings. (SEMANTICS's "131 of 131" count now says how it was counted
  and gives 133 for the current tree, m9.x2.)
- m9.g1 nits: the review's N4-N6 were left as reasoned there (the garbled comment and the prefix-only UI expectation
  were fixed in m9.x1).
- m9.pa nits: the array testdata records are pinned by key and layouts, not byte for byte, and `check-precompiled`
  does not regenerate them; a struct with tail padding after an array gets no macro layout (the fill supplies it).
- m9.r2a re-check 2 nits: the component-name exemption of the E0811 array comparison takes any 1 to 4 letters of
  `xyzwrgba` (`math_types::is_swizzle` is narrower) (DIAGNOSTICS E0811 now says that with `&&` a
  comparison where only one side resolves to an array reaches slangc, m9.x2).
- The NVIDIA array defect (D168, D169): the expected-failure sentinel landed (m9.sen,
  `crates/gust-wgpu/tests/driver_sentinel.rs`). Left: a run on the RTX 3070 (another NVIDIA architecture) to scope it,
  recorded in D168/D169's envelope; the NVIDIA report is the owner's call
  (a draft can be prepared); the difftest's guard is removed when a fixed driver is measured. Partly settled in M9:
  slangc's own SPIR-V, passed to Vulkan, computed the right values on the RTX 5090 where slangc's WGSL through naga did
  not, and the opt-in `spirv-route` feature (m9.rt2, D172, D174) takes that route, but only with run-time compilation: a
  shipped `native` or `web` build and a precompiled artifact stay on WGSL. Still open: a production route (SPIR-V
  artifacts). The feature is off by default, so the difftest guard stays.
- m9.d1e re-check nits: the `CLOSURE_INFO` registry (`tests/difftest/src/ast/shapes_more.rs`) is thread-local state that
  `bin_shape` and `closure_call_names` depend on silently (pass it explicitly); the high closure mutant counts come
  mostly from the fixed kernel-result probes, so measure order and by-value observation for closures bound in
  helpers and methods apart; the self-assignment scan should check that a plain dynamic set's value reads nothing
  from the same array, not only that it is not the same place; the closure parameter shape counts a write and a
  read, not a changed value.
- m9.d1d re-check 2 nits: make the place-first order count causal (a mutant only on indexed places) and require at
  least 1 batch program; print and pin value differences apart from `Violation` counts in `ARRAY-MUTANT`; cite
  m9.r1's GPU test `bump_once` (`m9_arrays.rs`) in DIFFTEST.md as the GPU coverage of repeat-once (done in m9.x1); the
  key shape `SHAPE_ARRAY_SET_CALL` fell to 1 batch program, and struct-field `|=` sets on arrays of
  length 3 or 5 always take a literal index (the wide uniformity set is not needed for fresh struct variables); a
  periodic array-space-only wide run.
- m9.c re-check nits: a helper named as a value in a closure body is E0329 with capture text (and the same form
  outside closures predates m9.c and reaches slangc: give it a code); the capture table's "type-only" row also uses
  the name as a struct literal (rename or split it); E0120's message has no note when the recursion closes through
  a closure body (N3).
- Difftest set-aside fix nits: `prepare_rebuild`'s doc should name the run crate's validated package name
  (`lock_for`) as the delete's guard, not xtask's fresh export directory; document the discard on
  `execute_shapes` and `Options.export_dir` (`--shrink` with `--export-dir` is refused since m9.x1). GUST-E0712's message says "same Slang text" when only
  the `.kernel.json` record differs (gust-macros `collision_message`).

## M10 follow-ups (filed at the M10 close, D185)

M10 closed without publishing anything (D198): the release hold D189 stays in force until the owner lifts it at the
joint review, which is milestone M11, Realignment. Everything below that waits for the hold carries to M11 and the
milestones after it. Ids written "pack D1", "pack V1" and so on are the review pack's (work area, plans/review/pack.md),
not rows of docs/DECISIONS.md.

- The 0.2.0 candidate and the release lines (m10.r3; D177, D189, D198). Superseded by D226 (2026-11-22): the 0.1 and
  0.2 plans are abandoned, no release line is maintained, and the first release waits for maturity; the text below is
  the record of what was open. The candidate `83124ad` (PR #54) passed the full
  `check-release` and `check-full` and stays gated and unpublished. Not done: RELEASE.md steps 0 to 8 (publish the four
  packages, post-publish verification, the `v0.2.0` tag and the GitHub release, the 0.0.0 yanks after 0.2.0 is up),
  cutting `release/0.2` at the published commit, moving `main` to the next `-dev` version, and the `semver` job's
  baseline switching from `release/0.1` to the published version. All are the owner's acts or follow them. Main has
  merged more since `83124ad` (STATUS lists the slices): the commit that is published needs its own `check-full`, full
  `check-release` and `semver` rerun. docs.rs hosts the guide only after the publish, so the guide has no hosted copy
  yet. The four crate READMEs and `crates/cargo-gust/Cargo.toml`'s `documentation` field link to `blob/v0.2.0/...`,
  a tag that does not exist until the owner tags after the publish (m10.r3 wrote them for the candidate; RELEASE.md
  lists them): they are dead links until then, and the review can decide whether they stay as they are while the
  hold lasts.
- api2b and api3 (D189's held list; plan section 5; the API audit, work area plans/m10/api-audit.md). api2b is the
  read-back and prepared-call API (reusable read-back, no fresh `Vec` per call) that b0's host-side finding named
  (D184; the profile slice m10.b0p later found GUST's host work per call equal to the hand-written per-call path, so the
  case for a break is open). The audit's deferred list is api2b's input, with a 0.3.0 if any item is a break:
  `ParameterDescriptor` hardening (G7b: 123 literal sites and a constructor design), `ResourceBinding`, `LineSpan`,
  `TypeLayout` and `StructFieldLayout` kept open as complete values (G7c, G9), the `with_limits` name overlap, `--json`
  output and a `gust.toml` version key, and `RoutedDevice`'s uniform and texture paths (D183). api3 is the 0.3.0
  candidate and release lines, only if api2b carried a break. The 1.0 list stays: remove the deprecated f32 and u32
  call family, settle the deferred hardening (D183).
- m10.b5, the publishable benchmark runs (plan section 5; D179, D187, D188, D197), none done. D188 says to revisit its
  record (the batch-path gap, outcome D; W1 1048576 is listed, not counted) before a published batch-time table. No
  result is filed, so `docs/BENCHMARKS.md` has no table. What b5 needs:
  - three quiet-window runs per route on the RTX 5090, against the thresholds version 1 that `docs/BENCHMARKS.md` states
    (`T_gpu` 5.0, `T_cpu` not set, 5 attempts per cell, 3 runs, a 12 hour session span), each run's commit carrying the
    `Quiet-window attestation:` line; the quiet windows are the coordinator's to arrange;
  - D197's condition: a publishable rust-gpu row requires the `vulkanMemoryModel` feature on the device it ran on. The
    bench is to enable it on a device it creates itself (no upstream wgpu change). Not done: today the backend only
    gates on an adapter that reports Vulkan 1.3 or later, where the feature must be supported, and wgpu-hal creates
    the device with the feature off. The device creation and the real feature query need `ash` as a bench dependency
    (m10.b4 re-check of fix 2, nit 4; plans/m10/review-m10b4-opus.md). The `rust-gpu` feature also makes a run not
    publishable until the backend cannot disturb the other rows (`bench/README.md`);
  - the placement of the `rustgpu-wgpu` row (the publishable group of a `rust-gpu` build, or the `spirv` group) is the
    owner's call, open. xtask refuses a publishable file that holds a `cubecl-` or `rustgpu-` row (m10.b2f), so showing
    either row needs a rule change first, and the CubeCL feature needs rustc 1.95 and turns on wgpu's default features
    for every row, so a CubeCL run is not publishable as it stands;
  - the W7 kill-rule watch (D194, D195): W7's two GPU-time ratios are inside the kill rule and compare the public sum
    against a hand-written tree, so a W7 cell can re-open C on the public sum's speed alone, without any GUST overhead.
    The first non-publishable samples suggest it will. Watch the first publishable run for it; what a W7 verdict means
    is a review item (D195);
  - the Radeon 890M table (the coordinator's; only a functional pass with no timing exists), then `check-bench --render`
    and the README paragraph's table text. W8 (inclusive prefix sum) and the tiled W9 are not built;
  - before b5, the build identity of a run (Codex sanity check, m10.z): the publishable rule's "release build" test is
    `!cfg!(debug_assertions)` (`bench/gust-bench/src/main.rs` near line 893 and `meta.rs` near 443), which an
    unoptimised build with debug assertions switched off also satisfies (for example a dev profile with
    `CARGO_PROFILE_DEV_DEBUG_ASSERTIONS=false`). Record the build profile, the opt-level and the compiler identity in
    the run file, and bind the aggregation to them (every run of one aggregate must agree, and a non-release profile
    or opt-level is not publishable; the aggregate's `check_labels` in `report.rs` already compares the `build` key
    across runs, so adding those fields to `build` binds the aggregation through it);
  - before b5, test the quiet rule against a known WSL or vLLM load (Opus sanity check): `vmmem` was never observed in
    any run, so whether the sampler sees WSL's CPU load is unproven. Start a known load (a vLLM or WSL job), run the
    sampler, and record whether the window is judged not quiet;
  - before any table that shows a CubeCL row, cross-check the CubeCL rows once against CubeCL's own benchmark suite (the
    "Why the harness is its own" paragraph of `docs/BENCHMARKS.md` says why no timing library is adopted);
  - a risk to carry: the sampler reads Windows counters only, so a run on any other operating system can never be
    publishable (Fable and Opus sanity checks). A Linux or macOS sampler, or a decision that publishable runs are
    Windows-only, belongs to the review;
  - the single-dispatch observations of the b1q runs (Opus sanity check; listed in `docs/BENCHMARKS.md`, "Known
    outcome: the batch path"). On the wgsl build: W3-d4 at 1M elements at 1.144 and 1.103 (two of three seeds), W3-d4
    at 4M at 1.122 and W1 at 64K at 1.110. On the spirv build: W3-d4 at 1M at 1.115, W2 at 64K at 1.180 (the largest
    single-dispatch value of the six runs) and W2 at 1M at 1.121. W3-d4 at 1M offends in three of the six runs. They
    are listed, not counted (none recurred in 3/3 seeds of one build); re-read them together with D188 before a
    published `gpu_single` table.
- D189's held items, for the review (rulings become new decision rows): the project's self-description (pack V1;
  README's opening paragraph and `docs/VISION.md` still describe the engine direction); the source vocabulary (pack D1:
  Slang-shaped and Rust-shaped spellings); the `spirv-route` Cargo feature's unification across a dependency graph (pack
  D5; D178 would promise the feature name); the two meanings of "default limits" (pack D6); the read-back API (api2b,
  above); and public speed claims (pack D8; D180 names third-party projects in a published table, the owner's call;
  README's map table under "Element-wise maps" carries measured map-versus-CPU and map-versus-hand ratios from M7's
  quiet-window runs on `ea258f9`, which predate the hold: the review decides whether they stay). D192 and D193 answered
  Q13 and Q14, and D197 answered one b5 question; the pack's other items are open.
- Revisit at the review, as D195 says: D190 (per-backend unit roundoff, the stated W7 weakness), D191 (W6-graph's
  six-stage reading) and D194 (opt-in GPU timestamps), with D195 that carried D194 out. The kill-rule exclusions of
  D190 and D191 are already gone (D195), so the open part is whether the algorithm comparison for W7 belongs inside the
  kill rule at all, and whether D193's separate group for the SPIR-V route (the answer to Q14) stays as it is.
- gfx-rs/wgpu issue 7696 (optional): modules that naga compiles to SPIR-V trigger VUID-StandaloneSpirv-None-10684
  under the validation layer (workgroup arrays at every SPIR-V version; function and private structs and arrays from
  1.5), so every naga-compiled module with those patterns inherits it: the hand-written WGSL rows of the bench (the W7
  hand reductions among them), GUST's WGSL route, `gust-algo`'s workgroup-memory kernels and the W5 struct
  copy. The cause is naga 30.0.1's SPIR-V backend, not GUST: the generated WGSL is legal and the slangc SPIR-V route
  did not trigger it on the bench kernels checked (recorded in SEMANTICS and `bench/README.md`, m10.b3e; trace in the
  work area, plans/m10/probe/r10684/). A comment on the upstream issue is a public act, and so is an upstream wgpu
  change that would enable `vulkanMemoryModel` for passthrough modules (D197): the owner says yes per item.
- Open items from the M10 slices:
  - the m10.b2g review nits (plans/m10/review-m10b2g-opus.md): a future mention of "CubeCL" followed by a number that
    is not a version fails the version test loudly (a false failure, never a silent pass); rare forms, such as `v0.x`,
    a lower-case "cubecl" and a bare backtick before the number, are not scanned.
- What M10 cut or did not reach (plan section 3.4 and STATUS): the benchmark tables and the 890M column (above), W8 and
  the tiled W9, and every public speed claim. Also not reached: the RTX 3070 run (plan m10.r2, F12), which would scope
  the NVIDIA array defect (the M9 follow-up above still lists it; the CHANGELOG says it was not run on another NVIDIA
  architecture), and the gallery's GPU part on lavapipe (plan section 4; no workflow runs it, and `check-full` is its
  only gate). Nothing in the gallery or the guide was cut: all ten entries and all twelve chapters are written. Items
  in earlier sections that M10 closed are marked in place (O8 under M2 follow-ups, the docs.rs metadata under M4,
  check-release R5 under MR); the M9 Tint item names m10.g9; the other M9 follow-ups are open.

## M15 follow-ups

- Caller resources in a batch (Breeze adoption frame, friction 1): recipe documented (m15.callerres); a read-only, fixed-size `Builder::import` of a `GpuBuffer` is parked until a real stage needs caller data per frame (bz.f1 pays no copy today: zero bytes per frame in steady state, Breeze 2026-12-10); textures in stages are a non-goal without a new D row.
- D401 wait scope, the `collect_blocking` half: done (m15.collectwait, D412). Its wait is scoped to the copy it submits, or to nothing when the copies came with the caller's own, already waited-for, submission. Not covered: no GPU test shows a non-frame read returning while later work runs (only the library counter guard); the graph execution's own device-wide poll in `graph/execute.rs` is a separate wait and stays.
- Generated kernels are not traced (D407; narrowed by m15.gentrace). `#[gpu_fn]` kernels are traced at kernel level and the instances of a generic kernel are traced (tests in `debug_trace.rs`). Still `NotTraced`: `par_for!`, `gpu_task!` and `gpu_batch!` kernels (`crates/gust/src/capture.rs`). Their `capture` is emitted in a hash-named module inside the macro's block, so no caller can reach it and a trace has no capture to run on. Plan B (`par_for!` and standalone `gpu_task!`, about 330 lines, needs a D-row for the new public debug API): an opt-in arm that makes the generated `launch` capture before it dispatches, deposited as a type-erased capture with `trace_element`, `trace_until_failure`, `run_element` and `buffer`; then lift the `Identity::Site` exclusions in `module.rs`. Plan C (`gpu_batch!` stages, fused and deferred kernels): capture at frame time over resident buffers after earlier stages ran, its own design. Plan A2 is done (m15.fnbody, D409): the traced `#[gpu_fn]` kernel calls a traced copy of the user's function, so its statements are events at their own lines and a tail value is a `return` event. Plan B is deferred per D409 (reopen when Breeze or the owner names a `par_for!`, `gpu_task!` or stage kernel it needed to trace; then design it with plan C as one capture mechanism); to trace such a body today, write it as a `#[kernel]` in a `#[gpu_module]` or as a `#[gpu_fn]`.
- Debug read-back of a `gpu_batch!` after the seal (D407, D410). The seal refuses what the first frame at the built extents would refuse; a later `set` that resizes the batch or flips a `fuse(auto);` guard is still judged per frame, so such a batch can be accepted at seal and refused on a frame.
- Generated host `new` and `float32_filterable` (D400 open, D407): done (m15.hostfilter, D413). The argument is renamed `filterable_layout` and documented as the layout variant, not the device feature, because the snippet fixes its layout before textures are known and a device-derived value would deny the 16-bit linear case; no cross-check is added (D36).
- Clippy under `GUST_DEBUG=1` (D407): done for the DebugGpu binaries (m15.dbgbuild): the full gate lints exactly the targets of `Step::DebugGpu` with the switch on.
- Test binaries under `GUST_DEBUG=1` outside the DebugGpu list (m15.dbgbuild survey, D407). `GUST_DEBUG=1 cargo build --workspace --all-targets --keep-going` fails in 23 targets (builder survey, `cargo build --keep-going`), all designed refusals and none a bug: GUST-E0765 (a pixel kernel with an indexed storage buffer: `tests/fixtures/pixel.rs`, `tests/fixtures/vectors.rs`, several tests of `crates/gust-wgpu/tests/`) and GUST-E0762 (a kernel already at the 8-buffer cap, so the switch's extra buffer does not fit: `tests/fixtures/numeric.rs`, `crates/gust-wgpu/tests/limits.rs`, `crates/gust-wgpu/tests/storage_buffers.rs` and examples such as `examples/batch-basics`, `examples/walker-life`, `examples/web-batch-frames` and `examples/shape-bench`), among them tests that exist to hit the limit. A workspace build under the switch is not a goal; a user crate gets the same refusals with the error's own remedy (`debug = "off"`). Nothing to do unless a binary outside the list should run under the switch.
- Debug on lavapipe (D407): added (m15.lavadbg); first nightly result owed. The scheduled `gpu-software` workflow has a second job, `gpu-software-debug`, that runs `cargo xtask check-debug-gpu` (the Gpu suite's debug step alone, every name of `DEBUG_GPU_TESTS` and `DEBUG_LOG_TESTS` required to pass) on lavapipe, on the nightly list only, with its own 50-minute timeout. Read the first scheduled run (and a dispatch with `extended`) for the real time and for any test that fails on a software adapter; a failing one gets a printed-reason skip there (its assertions stay as they are on hardware), or a ledger row if it is an adapter difference.

## Deferred language/runtime breadth

Additional binding groups and
specialized layouts each require their own reflected ABI evidence. `while`,
inclusive ranges, `match` beyond an enum or integer scrutinee (those exist since M9), `?`, and broader Result APIs need
explicit semantic contracts before implementation.

### Idea (not planned): rounds of `par_for!` until a GPU-written condition

Owner, 2026-11-03: noted as a potential idea only. A `par_while!`-like construct (name open, for example
`par_for!(..).until(..)` or `par_rounds!`) would repeat a `par_for!` round until a flag or active count the
kernel writes says done: rounds in sequence, invocations parallel within a round, the twin running rounds in
order. It would need a mandatory round budget, ping-pong buffers instead of in-place stencils, a condition check
every k rounds (or GPU-driven through T13's indirect dispatch), and D39 wording for float convergence that takes
a different round count on CPU and GPU. It is the `while_gpu` candidate of EXECUTION_GRAPH.md. Measure first: a
host loop over resident `GpuVec` bindings with a one-word readback per round may already be enough.

### Idea (not planned): a lockstep twin without threads

S7.4 (D118) measured a threaded lockstep twin at about 2.9 ms per barrier round of 256 threads, far too slow. E0414
already allows a barrier only at the body's top level or at the top level of a top-level literal-range `for`, so
the macro could split the body at its barriers into phases and run each phase for every invocation of a workgroup
in a plain loop (the "work-item loop" of CPU OpenCL implementations), keeping the locals that live across a barrier
in per-invocation arrays: no condvar rounds, one thread per workgroup, workgroups in parallel. A spike would have to
settle locals across a split, loops around a barrier, panics and early returns, and the D22 contract for it.
