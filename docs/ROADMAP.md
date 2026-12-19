# Roadmap

This is the ordered plan the project follows. It was agreed with the owner on
2026-10-23. Milestones run in order; work inside a milestone may run in parallel
lanes. Decisions behind it are D21–D27 in [DECISIONS](DECISIONS.md). Claimable task
detail lives in [NEXT_TASKS](development/NEXT_TASKS.md) and task contracts in
[tasks/](development/tasks/README.md). Current state and evidence live in
[STATUS](development/STATUS.md).

## How to use this file

- Read **Now and next** first, including after a context compaction.
- Status words are facts: `planned`, `ready`, `in progress`, `done (<tier>, <commit>)`.
  A status never moves to `done` without a run record at the stated evidence tier
  (see [VALIDATION](development/VALIDATION.md)).
- Change the order or content of milestones only with an owner decision recorded in
  DECISIONS.
- Milestones carry no kill rules (owner, 2026-10-23); scope is reviewed at milestone
  boundaries instead. Spikes do carry kill rules since D227 (owner, 2026-11-22).

## Direction

GUST is a published compute crate for writing GPU code in Rust: "Slang with Rust
syntax and rustc checking". It covers as much Rust syntax as can be lowered with a
written contract, and brings GPU concepts (vector types, SIMT dispatch, workgroup
memory, capability-specific code) into Rust. The target hardware and platform are
chosen at build time; GPU and CPU builds follow one semantics contract (D21, D22).
Kernels may also run in non-compute GPU stages as computation (execution shapes,
D61); GUST owns no rendering state.
GUST is the foundation for two later projects: Breeze, a rendering and interaction
framework, and Hurricane, the game engine (destination in
[ENGINE_HURRICANE](ENGINE_HURRICANE.md)). Their scope is defined when GUST is ready.

## Now and next

Updated 2026-12-19, later in the day (D419). This section is the current state; the paragraphs under "Milestone notes" below
it are history, kept as they were written.

Pre-flight state: main pushed and full-green at the merge of this records slice's parent (91527a4d), no lane running,
the open owner questions unchanged.

**Where things stand, in short.** M15 items 1 and 2 landed with named limits (D403, D404, D407). Items 3 (the G13
spike) and 4 (run-time fusion) are parked on owner questions: is a GPU-less server required, and is run-time fusion
opened as work or kept closed. Nothing in M15 can be built until the owner answers, and the last product merge was on
2026-12-11. While those questions are open, GUST works the gap list Breeze sent: bugs and documentation gaps first, no
new public surface without a registered Breeze need (D418, open to the owner's veto). Hardware, release and
cache-form questions stay the owner's. Two things changed that this file had not said.
The merge gates have two tiers: a light gate for every merge and a full gate twice a day or when behaviour merges sit
past the last full-green; the numbers and their conditions are in STATUS. And the pipeline cache landed, opt in and
off by default: a device can keep a file of compiled pipelines for precompiled grid kernels
(`DeviceOptions::with_pipeline_cache_dir`, `save_pipeline_cache`, `HeadlessDevice::adopt_with_options` for an adopted
device; D414 to D416, provisional). D408 to D413 were debugging and texture follow-ups: waits scoped to the frame or
read that needs them, traced copies of `#[gpu_fn]` kernels, a refusal at seal for an oversized debug read-back, texel
bounds checks under `GUST_DEBUG=1`, and the generated host's `filterable_layout` argument. D417 added an opt-in
narrow form of the dual check for the light gate.

**Where GUST is.** M14's API surface, group (2) of D242, has landed: the D237 rename, `gpu_task!` and `gpu_batch!`
with frames and tickets (D243, D244), device sharing for a renderer (D247) and `encode_batch` (D251), `#[pad]`
(D239), the runtime fixes of D223, `map` over structs and with multiple outputs (D221), and D240's debugging minimum
up to `gpu_assert!` (D313; since D355 an asserting kernel may be any dispatch of `submit_batch`, `dispatch_batch`
and `encode_batch`; the prepared, read-back and timed batches, indirect encoding and staged graphs still refuse it). Later rulings, most of them by the owner's proxy from
D258 on, added more: generic kernels (D312), column groups (D314), deferred writes (D298), the `fuse` options (D299,
D305, D316, D332) and the unchecked route (D339).

Landed is not stable. Breeze uses part of the surface: on the raw tier `#[gpu_module]` kernels, `dispatch_batch` and
`encode_batch`, and in the bz-f1 frame prototype `gpu_batch!`, textures and debug reports. Generic kernels, column groups and device adoption are not called (Breeze, 2026-12-10). The rest of the batch tier and the additions after group (2)
have no Breeze call site, and Breeze's spikes pin GUST commits from before them. M14 closed on 2026-12-05 as landed,
not stable (D358): the owner's answers to the provisional list in STATUS are a condition for a stable surface.

**Hardware.** The Radeon 890M is away. Merge gates take the RTX 5090 lock: a light gate for every merge, and a full
gate twice a day or when behaviour merges sit past the last full-green; lavapipe runs in CI and the nightly. M13 and
M14 close on the RTX 5090 plus lavapipe without waiting for the 890M (D341); everything that still owes an 890M run is
on one standing list in STATUS, run when the 890M is back. The `GpuRoute` suite runs nightly and at milestone closes, not in merge gates
(D342).

**Owner's answers of 2026-12-04.** GUST does not build the D230 prototype; refining the API for its users belongs to
the Breeze session and the owner (D343). Building goes on while the review of proxy-added API waits for Breeze: every
public item the proxy added is listed as provisional in STATUS, and new things are added rather than existing
signatures changed (D344). Gradients have no CPU twin; they are checked against finite differences on the host
(D346). M11 is retired; no release without the owner's word stays as a plain rule (D347). Work lands on `main` from
2026-12-04: `dev` is merged into `main` once, and lanes merge into `main` through the same gates afterwards (D348).

**Performance track (D273).** Done: bind groups reused across a batch (D325), timestamp objects made lazily, one
compute pass per batch, sibling fusion as an opt-in with `fuse(auto);` as a written option (D299 to D310),
producer-consumer chains with the store kept (D316) and elided (D332), the unchecked route for trusted kernels, and
the cost of CPU-equivalent float semantics (D326). The default stays unfused; details are in the milestone notes.

**Next, in order.**

1. Done 2026-12-05: the sanity check's fixes (D338). The digest of the rulings on public surface since D258 is the
   provisional list in STATUS (D344), for the owner's answers; m14.docbatch gave the batch tier its own place in the
   guide, the `gpu_batch!` rustdoc and the README.
2. Done 2026-12-04: the owner's group (3), in this order (D345): the winning binning operation of the sort spike in
   `gust-algo` (D235, landed as D351); the option that lets GUST buffers serve directly as vertex, index and
   indirect-draw buffers (D229, D350); a pair of buffers that swap each frame (D232, D349); 16-bit texture formats
   R16Float and Rgba16Float (D232, Breeze gap G4, D352); the compiler support autodiff needs, the loop limit and
   division marks (D245, D246, D353). Each owes its 890M half (D341).
3. Done 2026-12-05: Breeze's open gaps unblocked by D344: indirect dispatch into a caller's encoder on the raw tier (landed 2026-12-04, D354), and `gpu_assert!`
   in a frame of several dispatches (landed 2026-12-05, D355); host overhead per batch measured with no change needed
   on the RTX 5090 host (D356: a repeating frame uses `prepare_batch` and `encode_prepared`; the HX370 rerun is
   owed).
4. Done 2026-12-04: M13's close (D249), `check-full` on the RTX 5090 plus lavapipe (D341).
5. Done 2026-12-05: M14's close as landed, not stable (D358), on the RTX 5090 plus lavapipe.

**After M14** (the owner's proxy queue of 2026-12-05, recorded with D358; each item is provisional by D344):

1. Done 2026-12-05: a diagnostic for a lost device (Breeze gap G17, D360): `Error::DeviceLost` and
   `HeadlessDevice::lost`, the loss recorded for devices GUST opens and forwarded by the caller for adopted devices.
2. Done 2026-12-05: index and zero-divisor checks under `GUST_DEBUG` (D238, D240, D242 group (3); D365), on by
   default under the switch (D359); helpers, closures and methods are a later stage after a spike.
3. Done 2026-12-06: sharing GPU code across crates (D238, D240): a file index in the line table (done 2026-12-05, D362), then shared
   modules (landed 2026-12-05 and 2026-12-06, D364, D366, D367), then their documentation (the guide's chapter 3, "Sharing code between modules", with a compiled example).
4. Done 2026-12-06: `gpu_log!` (D238, D240): the macro and host halves (D369), the cost measurement and its documentation (D370, one cursor kept), and the CPU twin's sink (D371).

Done 2026-12-06: zero-divisor checks in helpers, closures and methods (D373). Next (D372, owner proxy, 2026-12-06): a plan and spike only for Breeze gap G13 (parallel CPU dispatch for routed kernels); pf.w3gap closed UNDECIDED after its one repeat window (D374). Gate time and the debug read path were measured and dropped the same day (D372); gate time became work again in December (the two tiers above).

**M15, engine readiness** (the owner, 2026-12-06, D375; no stabilisation milestone yet, the provisional list stays open). In order: (1) finish the debugging system, (2) textures as resident engine resources with more formats, (3) the Breeze gap G13 spike, (4) the hand-splice spike that gates runtime fusion of batch stages. Each step's decision row is in DECISIONS, D376 to D417; the debugging steps are D376 to D403, the texture slices D381 to D404, and the follow-ups of 2026-12-10 and after are D407 to D417.

What a user can do now. Under `GUST_DEBUG` the kernels GUST generates (`par_for!`, `#[gpu_fn]`, `gpu_task!`, the stages of `gpu_batch!`) are checked like written ones, with `debug = "off";` as the opt-out; read-back, indirect, timed and frame-stage batches, staged graphs and `capture` take debug kernels; `gpu_assert!` and `gpu_log!` work in `par_for!` bodies and stages; an indirect count above the device limit is reported; `trace_element` and `trace_until_failure` step through one element on the CPU twin. Textures are resident resources: pooled owned textures, 16-bit formats, mip levels and array layers, adopting a caller's texture, region transfers and reads in the caller's encoder, capture of texture kernels and indirect launches of them.

What is left. Items 1 and 2 are closed with named limits (D403, D404, D407; RTX 5090 only, the 890M and browser halves are owed, D341); the 8-bit formats and the staged graph's texture half are in the parking lot (D400). Item 3: stage 0 passed (D402); stage 1 is the last stage and a build needs the owner's word; the item is parked until the owner says whether a GPU-less server is required. Item 4: measured on the RTX 5090 and closed with findings, UNDECIDED (D405, D406); run-time fusion is not proposed as a slice, and the item is parked until the owner opens it or keeps it closed (the lavapipe cross-check is owed only if it opens). No release without the owner's word (D347).

Entity lifecycle and slot reuse in the component pool are with the owner and the Breeze session, not GUST lanes.

DX20 ownership splits stopped on 2026-12-04 (D337). Merges that change no behaviour are gated together.

## Milestone notes

**Done: M7, GPU concepts in Rust** (closed 2026-11-04, D126; plan adopted 2026-11-02, owner-delegated).
Its runtime prerequisites are done (m7.a0, merge `bcb4da4`: device options, adapter limits, fallible buffers,
the buffer pool, `GpuVec`, `MapHost`).
Done: m7.w (wrapping arithmetic and GUST-E0325, D87, merge `4797013`) and m7.r1 (reduce v0 in the new crate
`gust-algo`, merge `b5d2c68`), m6.z2 (GUST-E0326 for an unsuffixed literal `let`, D96, merge `a496968`) and
m7.rb (blocking readbacks wait for their own completion, D97, merge `893d959`), m7.t13 (T13 active count, merge
`b88bfb0`), m7.r2 (scan v0, merge `09203ae`), m7.r3 (compaction v0, merge `8027169`), m7.a1 (the map API, D99,
merge `5609536`), m7.t14 (compaction in component-pool, merge `f96aff1`) and m7.g1 (shared memory and barriers,
D100 and D101, merge `1516c94`) and m7.a2 (map examples, merge `44299e5`; its README table now comes
from two quiet-window runs) and m7.r4 (shared-memory v1, merge `d6b425f`; v1 ships for all six operations, kept after
the Radeon 890M half, D121) and m7.d (multi-dimensional dispatch, D102, merge `853aade`) and m7.p (`par_for!`, D103,
merge `910ee1c`) and m6.u2f (`cargo gust build` on uniform kernels, D104) and m7.t1 (tidy pass 1, merge
`1278b61`) and m7.f1 (ETXTBSY retry, merge `96051c8`) and m7.lv (uniform and vector layouts in the export
record, D116, merge `9d47f67`) and m7.t2 (one element-type lookup, merge `6b0d59a`). S7.4 ended C (D118: no
lockstep twin, m7.g2 dropped) and S7.5 ended A (D119), and m7.c (parallel CPU map, merge `88ac459`) shipped.
m7.x (the close-out wiring and docs, merges `3ebd368`, `1e648b7` and `07b851d`) shipped, and the README
map table comes from two quiet-window runs on `ea258f9`. The close: `check-full` on `dd74689`, the five records
filled in `db837b9`, and the sanity-check fixes in slice m7.z2 (D126). `map_async` reached the browser in M7 without
`Job`: the browser page awaits it directly. The wasm32 `Job` contract (D69) landed in MR
(mr.b4, D131).

**Done: M8, capability variants (0.2.0)** (plan adopted 2026-11-06, D136 to D147; closed 2026-11-09, D153). The owner deferred the 0.1.0
publish (2026-11-07, D148): `release/0.1` holds the publishable 0.1.0 line, and main is `0.2.0-dev`. Merged to main
at `e11a3f0`: m8.d, m8.a, m8.w1, m8.b1, m8.w2, m8.f, m8.b2, m8.s (subgroup operations) and m8.v (the release line,
the version and the `semver` job). The Slang pin moved to 2026.21 after the premise spike SL21 ("GO WITH CHANGES";
slice m8.p, merge `b6d7c61`, D150); `release/0.1` stays on 2026.20. Routing at expansion
(m8.r1, merge `b859af7`, D137 amended) resolves each kernel's target in the macro. Subgroup evidence (m8.e,
merge `e9150ad`): the subgroup sum was faster in none of six measured cells, so it ships as an evidence kernel and
the shipped sum stays portable. The routing driver (m8.r2, merge `5238deb`, D151): `cargo gust` reads
`gust.toml` and routes each declared tag. The tidy pass's code half (m8.x1, merge `c245266`) puts every
test binary under a suite step and its first Linux run. The prose half (m8.x2, merge `4219bb5`, D152) brings
README, the references, AGENTS.md, the skills and CHANGELOG 0.2.0 up to what M8 built. The close fixes (m8.z,
merge `2f96e69`) answer the two sanity checks: `cargo gust` exports the profile it resolved and a routed
kernel refuses a build whose profile differs, `check-full` runs the subgroup Gpu suite, and the two subgroup forms
that had run nowhere ran on the RTX 5090 and lavapipe. M8 is closed (D153).

**M13, tidy, then M14, the API surface** (the plan of D242, 2026-11-22; where it stands is in Now and next), inside M11's design phase. M13 finishes the build and test speed work and the cleanup: the difftest cache, a quiet-machine rerun of the merged test binary, the Slang 2026.22.1 pin if its spike says GO, the remaining duplication and split candidates, and a close with `check-full` on both adapters after the M13 sanity check. M14 then settles the surface that Breeze and Hurricane code will use: `#[pad]` (D239), the runtime fixes of D223, `map` with structs and multiple outputs (D221), D240's debugging minimum; D243 puts the D237 rename first and the stage and batch surface (`gpu_task!`, `gpu_batch!`) second. Everything else in the old M14 list waits. Done in M13 so far: the rulings records, every example's GPU tests gated per adapter, SEMANTICS and DIAGNOSTICS consolidated (D241 keeps their size), shared helpers in the proc macro and the runtime tests, the Slang emitter split, `check-cfg`, `check-ui` from one shared cargo call, budget-kit in `bench/`, faster dev builds (line tables, `rust-lld` on Windows MSVC), and the trail-step record.

**M14 performance track** (owner request, 2026-11-26, D273), from the comparison of GUST with hand-written kernels
([BENCHMARKS](BENCHMARKS.md), outcome D, D188). Speed work comes first in the lane order, so these items take lanes
ahead of the rest of M14, in this order:

1. **Bind groups reused across the passes of a batch (pf.bg): closed (D325).** Built as m14.pfbg2: consecutive
   dispatches of a batch that run the same kernel over the same resources share one bind group, inside
   `dispatch_batch`, which stays (D244); the batch frame path prepares each stage's bind group once at build. No
   GPU-time gain on W1 1M on the RTX 5090 (three seeds; host medians 5 to 11 % lower, a side reading); not
   measured on the Radeon 890M. A frame-path row for outcome D's cells and further reuse ideas are parked (D325).
2. **How GUST opens the device (pf.dev): done.** The spike pf.dev2 (quiet window qw2, RTX 5090, W1 1M) found
   the gain in the timed path only: creating the timestamp objects after the data buffers (D282). m14.lazyts
   makes them at the first timed batch instead of at open (merged); its follow-up reading did not hold its floor,
   so nothing more is concluded and no further runs are ordered.
3. **One compute pass per batch (pf.onepass), then fusion of batch stages (pf.fuse).** Quiet window qw2 showed that
   recording a batch's dispatches in one compute pass recovers most of what fused kernels gain at small sizes, so
   pf.onepass comes first, and fusion is measured against one pass, not against a pass per dispatch. Fusion's own value
   is at the sizes where memory traffic dominates. It comes in two kinds, each with its own pre-registered kill rule on
   both adapters at small and large sizes:
   - *Producer-consumer chains:* a stage fused with the stage that reads its output, so the consumer takes the value
     from a register instead of reloading it. The output is still stored while the caller or another stage can read it.
   - *Sibling fusion with shared reads:* stages that do not depend on each other run as one kernel. The gain at large
     sizes comes from inputs they share, read once instead of once per stage, as in an ECS frame whose systems read the
     same component columns. Siblings with disjoint inputs move the same bytes either way, so a hand-written spike
     measures a shared-input and a disjoint-input case apart before any sibling code generation.
   Both are legal only when every read of a buffer written inside the group is at the reader's own index; neighbour
   reads, reductions, gathers and scans end a group. Staged: legality diagnostics for both kinds, then two-stage fusion
   (one kind at a time), then full groups with reordering. It also needs the CPU twin's equivalence, the content hash
   and D251's one submission per frame. Macro-time fusion comes first; its legality diagnostics are also the metadata
   that runtime fusion (After the first release) needs.
   State: the legality facts are merged, and sibling fusion, first step, is merged as an opt-in (`fuse(on)`, D299).
   Measured gain 25 to 32 % of GPU time for light shared-input pairs at 2^22 rows and above (on the RTX 5090 from
   2^24; 2^22 there reads between 0.89 and 1.01 across windows), nothing at 1000 rows, and named losses for heavy
   pairs at 1024 rows and for one row pair at 2^20 rows on the RTX 5090. The "pf.sib default"
   spike read "scaling" (D300): a heavy pair at small sizes loses more the heavier its bodies are, so the default
   stays off until a size guard at build is designed (L). The guard is built as the written option `fuse(auto);`
   (D305, D306). Its closing series, RTX 5090 half, read FAIL on host time at 2^20 rows with every GPU claim held
   (D307): `fuse(auto);` stays opt-in and the default (G3) is closed. Owed: the Radeon 890M half under its own
   registration. m14.pfg2h, the bench-only host reading at 2^20 rows on the RTX 5090, read no cost (D310).
   Reopening the default needs the 890M half, or the owner's word. Reordering, in-place members, rank 2 and
   groups of three stay in L.
   pf.onepass is merged (m14.onepass). Producer-consumer chains: the pair with the store kept is built under
   `fuse(on);` (D316), and the elided store is built and reads ELIDED PAYS on the RTX 5090 (D332).
4. **An unchecked route for trusted kernels (pf.trust): built.** m14.pftrust1: the unsafe opt-in
   `DeviceOptions::unchecked_kernels` builds the WGSL route's shader modules without wgpu's runtime checks, with its
   safety contract; the default stays checked. Closing series: unchecked/checked 0.80 to 0.81 on loop-heavy kernels
   on the RTX 5090, no gain and no loss on the Radeon 890M.
5. **The cost of CPU-equivalent float semantics (pf.fma): measured, contract unchanged (D326).** GUST does not
   forbid contraction, and both measured adapters fuse `a * b + c` on both routes today, so nothing is paid for it;
   the difference from the CPU twin is a documented limitation (SEMANTICS section 4). Forbidding it (possible on the
   SPIR-V route only) cost about 33 % on the RTX 5090 and about 87 % on the Radeon 890M in a loop of only
   multiply-adds, about 1 % in the Horner kernel and nothing measurable in saxpy (a scratch spike outside the
   repository, three seeds per adapter, one driver each). A strict mode stays the owner's decision (D21, D22); none
   is planned.

**M11, realignment** (from 2026-11-17, D198; open while the joint review and the release hold last). The owner's joint review of the whole project: the review pack
(decisions, misalignments with the owner's vision, drift between docs and code) is refreshed for the M10 close, the
owner holds the session, and the rulings are recorded as decision rows and folded into this roadmap. The release hold
(D189) stays until the owner lifts it. The milestones after M11 follow its rulings.
Rulings so far (2026-11-20 and 2026-11-21): no release until GUST is mature, and the current phase is design (D199;
M11 and the design phase name the same work, D206). A game that uses GPU resources and ECS well drives the design
(D200), under drift guards: the plain `#[gpu_fn]` and `map` path stays the front door, every new concept reaches a GPU
run in its first slice, and gate examples carry no game wording (D201). Work landed on the `dev` branch (D202) until 2026-12-04 and lands on `main` since (D348); the GPU
for a run is the owner's call per night (D202, D207, D212). Kernel-language additions so far: float math, a
deterministic hash generator shared by CPU and GPU, the old value of `atomic_add` (D203), module-level `const` items
(D205; constant expressions, D210), `rem_euclid` and `mul_add`, and launches past the per-dimension workgroup
limit split by the host (D208; precompiled-only builds run them from a precompiled split artifact, D214, and
browser builds get them before the design phase is called done, D209). `gust-algo` drops the workgroup half of
its launch pre-check (D211). The budget-kit benchmark (`bench/budget-kit`) measures game-shaped workloads on both development GPUs.
Done on 2026-11-21 and 22: the round-5 and round-6 sanity fixes, D210, D211, D209 for precompiled-only
builds (D214), and neutral examples for the engine pieces a large agent simulation needs: grid fields with
diffusion and decay (`field-relax`), binning by cell (`cell-bins`) and per-agent update steps (`walker-steer`).
A composite of them runs too (`walker-transport`), and so do walkers that retire and spawn, kept dense by a scan
(`walker-life`); a refused construct no longer adds a misleading error (m11.diag). The RTX 5090 is back (D215):
the full Gpu suite and the GPU tests of those five examples passed there on 2026-11-22. Done since: the browser
half of D209 (m11.web), `if`/`else` as a `let` value (D216), array constants (D219), the event-drain example
(D217), difftest format 14, the m12 sanity fixes (m12.sfix), the untyped value `match` (D220) and the runtime
split into modules (m13.split-rt).

**Owner rulings of 2026-11-22 (D221 to D238)** set the path: GUST matures, then a game prototype test, then the
GUST/Breeze boundary, then the changes that make GUST a standalone crate (D230). Everything is prerelease and the
0.1 and 0.2 plans are abandoned (D226). M13 and M14 carry this path in the order of D242 (see Now); the debugging design was accepted as D240 and the padding form is `#[pad]` (D239). No hardware class is targeted (D236).

**Done: M10, publication** (closed 2026-11-17, D185, under the release hold: nothing published; plan adopted 2026-11-14,
D177 to D183; the owner chose the release sequence of D177: 0.2.0 first, 0.1.0 never published). Three lanes: releases
and the API audit (the first public release is 0.2.0 after the audit), benchmarks (the harness from spike B1, a premise
re-measurement first), and the example gallery with a rustdoc guide. The roadmap row: benchmarks against rayon,
hand-written WGSL with wgpu, CubeCL and rust-gpu; a "Rust program to GPU" example gallery; docs and a book; the API
stability pass toward 1.0; the crates.io releases after MR's first (each publish is the owner's act, D148). What M9
carried out is in NEXT_TASKS, "M9 follow-ups". The owner's rulings of 2026-11-17: M10 closes now by its own procedure
with the release hold in force, and the joint review becomes M11, Realignment (D198); a publishable rust-gpu row
requires `vulkanMemoryModel` (D197).

**Done: M9, language breadth II** (closed 2026-11-14, D176; plan adopted 2026-11-09, D154 to D164). The fix slice
m9.0 (merge `65e6bac`)
closed what M8's last sanity pass filed: E0751's product cannot overflow, the routed-profile guard refuses a value
that is not a profile, and the web-server test no longer depends on its port staying free. Phase 1 adds methods,
field-less enums with `match`, tuples, fixed-size arrays and non-capturing closures, each lowered to Slang with
the macro still the only authority on uniformity (D154: new callees take values and hold no cross-invocation
construct). Phase 1 was checkpointed at m9.k; phase 2 added traits as Slang interfaces with static dispatch and
generic helpers and methods bounded by module traits, with a driver lane beside it (D170): the expected-failure
sentinel for the NVIDIA array defect (D168, D169) and the opt-in `spirv-route` feature, which runs slangc's own
SPIR-V on Vulkan (D172, D174, D175). The sanity checks (Fable, Opus, Codex) all said "proceed with fixes"; the
fixes are slices m9.z (merge `9c38524`) and m9.x3 (merge `ef2a73b`), and `check-full` passed on `ef2a73b`. M9
lands as 0.2.0-dev on main (D155); the 0.2.0 publish stays the owner's act (D148).

**Deferred: MR, the first public release** (plan adopted, D106 to D115). Every slice is merged, the last mr.f
(D135). The publish is the owner's act and is deferred (D148); D226 (2026-11-22) abandoned the 0.1 and 0.2 release
plans, so no release line is maintained and the first release waits for maturity (RELEASE.md).

**Done: MX, execution shapes and textures** (closed 2026-11-05, D129; plan adopted 2026-11-03, D88 to D95). Every slice
merged (the last, mx.x, at `e769077`); `check-full` at `27a461a`; the sanity check by Fable and Opus in the Codex slot
(both "proceed with fixes"), the fixes in mx.z (merge `a586386`) and mr.b3.

**Done: M6, language breadth I** (closed 2026-11-02, D86). Plan adopted 2026-11-01 (owner-delegated) after an Opus
review, one revision and a re-check; decisions D77 to D85. Sanity check by Fable and by Opus in the Codex slot (owner
decision, Codex quota out; both "proceed with fixes"); the fixes are slice m6.z1 (merge `c8799b3`) and m6.z2, which
runs in M7 before m7.a1. Codex confirms when its quota returns.

| Item | Work | Status |
| --- | --- | --- |
| S6.3b, S6.1 | Spikes: the keyword sweep; vec3 and the matrix layout defaults (V1) | done (Slangc probes) |
| m6.a2 | Pure-Rust math types | done (Unit, `56b5ecd`) |
| m6.a1 | Layout model, `GpuPod`, schema-2 reader | done (Unit, Reflect, `b60fca2`) |
| m6.k | Collision-only renaming (D81) | done (Unit, Slangc, Reflect, `ce17eb2`) |
| m6.r | Reflection schema 2 in the helper (D82) | done (Reflect, byte-identical artifacts, `fe42f3f`) |
| m6.m1, m6.m2 | Matrix products and `__gust_mul` (D79) | done (Unit, Slangc, `6dc36ef`, `71ab804`) |
| m6.g1 | GPU evidence for vectors and matrices (D78) | done (Gpu RTX 5090, WGSL; Spirv validation, `5033b22`) |
| m6.n | Matrix negation | done (Gpu, `86f728c`) |
| m6.u1, m6.u2 | Uniforms: host side, macro side, typed calls and twins (D80, D85) | done (Unit, Slangc, `8d88b6d`, `1b592a1`) |
| m6.g2 | Uniform kernels on the GPU | done (Gpu, `475e2b1`) |
| m6.dv | `/` and `%` through `__gust_div`/`__gust_rem` (D77) | done (Gpu, Slangc, `94baab5`) |
| m6.d | Difftest vectors and matrices (`DIFFTEST_FORMAT` 6) | done (Gpu, `f452a37`) |
| m6.x | M6 wiring, goldens in `check-artifacts`, docs | done (Full, `8f069fb`) |
| m6.z1 | Sanity-check record fixes, D78 to D86 | done (docs, `c8799b3`) |
| m6.z2 | Literal-local typing (D86) | done (D96, merge `a496968`) |

**Done: M5, CPU target and evidence breadth** (closed 2026-11-02, D76). Plan adopted 2026-11-01 (owner-delegated)
after a Codex review (adopt with changes) and one revision; decisions D51 and D52. Sanity check by Fable and Codex
(both "proceed with fixes"); the fixes are slice m5.f1, and the first green nightly `gpu-software` list is run
41442659698.

| Item | Work | Status |
| --- | --- | --- |
| S5.1 | Spike: the Gpu suite on Mesa lavapipe in WSL | done (decision A: 110/110 on llvmpipe 25.2.8, a WSL measurement) |
| m5.b0 | Probe: the ledger on lavapipe, debug and release | done (passes on lavapipe in both profiles; 20 of 132 rows differ from the RTX 5090) |
| m5.a | `gpu-software` CI job: Mesa pinned through the Ubuntu snapshot, adapter record asserted (D52) | done (`00ad885`) |
| m5.d1, m5.d2, m5.d3 | Scalar `coretests` cases: fixture and twin; on the GPU; golden and registration | m5.d1 done (`d2378ce`); d2 done (`ce17199`; 84 cases on the RTX 5090 and lavapipe); d3 done (`e249ae5`, merge `d879f33`) |
| m5.c1a, m5.c1a2, m5.c1b, m5.c1c | Differential generator in `tests/difftest/`: integers, floats v1 (interval bounds), harness, bounded shrinking | m5.c1a done (`3bcebaf`); c1a2 done (`f60f516`); c1b done (harness, S5.3 outcome A; Gpu: RTX 5090; `a3a7798`); c1c done (Gpu: RTX 5090; `a41ba93`) |
| S5.4 | Spike: expansion-time profile and cached rebuild transitions | done (decision A: both tracking paths suffice on their own) |
| m5.b | Ledger on two adapters (per-kind observation pins) | done (`236780b`; 18 software pins) |
| m5.e1, m5.e2 | Production `cpu` profile (D51); `check-cpu-target` and the `Cpu` tier | m5.e1 done (Unit, CPU only; Opus keep after one fix round; `f60c1b4`); m5.e2 done (Cpu: `check-cpu-target` E-a to E-i in the close gates and CI's `cpu-target` job; merge `f9fdd24`) |
| m5.c2, m5.a2 | `check-difftest` wiring; `gpu-software` on the Slang manager | m5.a2 done (Gpu (software): lavapipe; Opus merge after one fix round; `e098f2f`); m5.c2 done (`82c59d2`, fix rounds `f2a9410`, merge `68c6f40`; D74) |
| m5.f1 | Sanity-check fixes: the release ledger guarded by name in Full and in the new `check-ledger` (the nightly step), the Gpu pin in `test --suite Gpu`, `--locked` on three CI steps, apt retries for the Mesa snapshot | done (Gpu: RTX 5090; Opus merge after one fix round; merge `7dd9c3d`) |
| M5 close | `check-full` on the RTX 5090; sanity check by Fable and Codex; D76 | done (D76; Fable and Codex: proceed with fixes; `check-full` at `7dd9c3d` after m5.f1, clean tree) |

**Done: M4, build-time targets and distribution** (closed 2026-11-02, D73). Plan adopted 2026-11-01 (owner-delegated) after a Codex review
(rework), two Opus re-reviews and three revisions; decisions D44 to D47. S1, m4.0 and m4.h run in parallel on disjoint
files; everything after S2 runs on one lane. Stop rules: a kill rule stops M4, an undiagnosed read-back mismatch stops
its slice, and two fix rounds per slice.

| Item | Work | Status |
| --- | --- | --- |
| M4 plan | Plan with pre-registered spikes; Fable plan, Codex review (rework), Opus re-reviews in the Codex slot, three revisions | done (D44 to D47) |
| S1 | Spike: one precompiled, reflection-verified kernel (vector-add) runs without Slang installed and keeps D17's identity (kill: identity cannot be kept without shipping Slang, or the artifact path needs a custom IR) | done (decision A, Gpu: RTX 5090 with no Slang reachable; local spike commit, not merged) |
| m4.0 | Weak compare-exchange: uncontended success set-valued on the GPU, exact on the twin (D47) | done (Gpu: RTX 5090, debug and release; Opus keep after one fix round; `8d49412`) |
| m4.h | M3 follow-ups: `check-artifacts` clears stale generated output first; the adapter name in `VALIDATION.json` | done (Gpu: RTX 5090, `check-full` and `check-artifacts`; Opus keep after one fix round; `b26bccd`) |
| S2 | Spike: the `GUST_PROFILE` mechanism composes with `check-dual` and Cargo's rebuild tracking (D44) | done (decision A; local spike commit, not merged; `check-dual` must set `GUST_PROFILE=dev` for the dual fixture) |
| m4.a | `gust::artifact`: `Artifact`, `verify_artifact`, `content_key`, `KernelDescriptor::artifacts` | done (Unit; Opus keep after one fix round; `2dcb9e3`) |
| m4.b1, m4.b2 | `slang-runtime` feature, off by default; build profiles in `gust`'s build script, strict-profile refusals | m4.b1 done (Unit + Gpu; Opus keep after one fix round; `cbbf35a`); m4.b2 done (Unit + Gpu; Opus keep after one fix round; `41b6ff9`) |
| m4.c | Macro: content key, artifact and manifest embedding, export mode | done (`dba0e97`) |
| m4.d | `cargo-gust`: `init`, `build` (isolated collection, D17 at export for WGSL and SPIR-V), `check`, `doctor` (D46) | done (`e7dd73d`) |
| m4.e1, m4.e2 | `gust-wgpu` precompiled path and cache key; precompiled fixture, `check-precompiled`, packaged-consumer proof without Slang | m4.e1 done (Gpu: RTX 5090; Opus keep after one fix round; `894ab0e`); m4.e2a done (fixture, `check-precompiled` E1 to E4; Gpu: RTX 5090 with no Slang in the environment; Opus keep after one fix round; `29cfc58`); m4.e2b done (E5 to E8: strict plus dual, build-script refusals, re-expansion, `cargo package` allow-lists and a relocated registry-style consumer; Gpu: RTX 5090; CI `precompiled` job runs `--check-only` plus a NoAdapter run; Opus keep after one fix round; `3c95f8a`) |
| m4.f | Pinned-Slang manager with licence audit; CI `slang` job | licence audit done (all three platforms accepted, [LICENSES-SLANG](development/LICENSES-SLANG.md)); manager done (`cargo gust slang` install, locate and build-helper; Opus keep after one fix round; `9b42958`); CI `slang` job green on Linux (`9a5c529`; Reflect tier left to gpu-software) |
| m4.g1, m4.g2 | Completion model (async read-back); wasm32 and the first browser WebGPU run | m4.g1 done (Gpu: RTX 5090; moved ahead of m4.e1; Opus keep after one fix round; `671b3dd`); m4.g2 done (Gpu: WebGPU in Chrome 156 on the RTX 5090; Opus keep after two fix rounds; `4e096f5`) |
| m4.r | Slang pin bump to v2026.20 (fixes the WGSL template-list bug, shader-slang/slang 13566) and re-bless of every committed set (owner, 2026-11-01) | done (Gpu: RTX 5090; Slangc, Spirv, Reflect on 2026.20; Opus keep after one fix round; `12ab066`) |
| m4.z | Repository cleanup before the M4 sanity check: dead code, the `__gust_keep` workaround if m4.r makes it redundant, STATUS consolidation, stale docs (owner, 2026-11-01) | done (CPU gates; Opus merge after two review rounds; `6354747`, merge `c964222`) |
| M4 close | `check-full` on the RTX 5090; close rows D68 to D72; sanity check by Fable and Codex | done (D73; Fable and Codex: proceed with fixes; `check-full` at `27b342b` after m4.i) |
| m4.i | Sanity-check fixes: `CXX=cl` selects MSVC flags; the consumer tells NoAdapter from other errors; `check-full` runs `check-precompiled`, `check-web` and `check-artifacts` (plan §14 item 3); stale prose | done (Gpu: RTX 5090 and Gpu (WebGPU, Chrome 156.0.8078.74) through `check-full`; Opus merge after one fix round; merge `27b342b`) |

**Done: M3, dual test builds** (closed 2026-11-01, D43). Plan adopted 2026-10-24 (owner-delegated); slices ran one at a
time. The M2 sanity check (D37) kept M3's scope and fixed the order inside it.

| Item | Work | Status |
| --- | --- | --- |
| M3 plan | Plan with pre-registered spikes; Fable plan, Codex review (adopt with changes), two revisions, Opus re-review in the Codex slot; overflow decision D38 | done (D38, confirmed by the owner in D39) |
| S1 | Spike: a minimal `gust::cpu` and a macro-emitted `impl Run` for vector-add, compared with the host reference and the GPU (kill: `unsafe`, a new dependency, or the downcast leaking into generated code) | done (decision A: no kill rule; twin == host reference == GPU exactly at counts 1, 63, 64, 65, 257; local spike commit, not merged; m3.b and m3.c build on it) |
| m3.a1 | Known-mismatch ledger: GPU edge-case probes (S2, incl. NaN, subnormal, out-of-bounds), fixture and ledger test keyed on the run-time overflow mode, release ledger pass in `check-full` | done (Gpu: ledger test debug and release, RTX 5090; Opus keep after one fix round; `96ec90b`) |
| m3.a2 | `docs/SEMANTICS.md`: the executable-semantics contract with spec-allowed, measured and proven labels, per-operation float bounds with input domains, memory preconditions | done (docs only; Opus keep after one fix round; `cc88b1a`) |
| m3.b | `gust::cpu`: `CpuDevice`, `CpuBuffer`, bindings, jobs, validation, `overflow_checks()` | done (Unit; Opus keep after two fix rounds; `a7dcb95`) |
| m3.c | Macro-emitted CPU twins under `cfg(any(test, gust_dual))`, `#[kernel(cpu = "unsupported")]`, vector-add and polynomial twin assertions with derived bounds | done (Unit + Gpu: check-ui exclusion fixture, vector-add exact, polynomial within 48u on RTX 5090; Opus keep after two fix rounds; `732c774`) |
| m3.c2 | `cargo xtask check-cpu` in the Unit suite; check-ui mode for macro errors without a rustc code, with E0709 and E0710 fixtures | done (Unit; Opus keep; `35eb2a5`) |
| m3.d | Shadow-type breadth (T01-T12): executable atomics, twin assertions in the fixture tests, ledger twin column | done (Gpu: RTX 5090, debug and release ledger; Opus keep after one fix round; `0f2ff27`) |
| m3.e1, m3.e2 | Remaining examples: per-kernel twins or explicit opt-outs (graph examples use read-back intermediates) | m3.e1 done (Gpu: RTX 5090; Opus keep after one fix round; `41b4d0e`); m3.e2 done (Gpu: RTX 5090; Opus keep after one fix round; `00127a4`) |
| m3.f1, m3.f2 | `--cfg gust_dual`: a cross-crate fixture proving the twin is absent from production builds, `check-dual`, check-cfg lints, example mains, CI step | m3.f1 done (Unit, CPU only; Opus keep after one fix round; `5c5a9ad`); m3.f2 done (Unit + Gpu: RTX 5090; Opus keep after one fix round; `98acabc`) |
| m3.g | Gates that cannot pass by skipping (plan Revision 7): examples with `--include-ignored` in `check-full`, a test-count guard, release-only tests required by name, NaN-propagating error folds, pinned check-ui fixtures, `gust::cpu` unit tests in the Unit suite | done (Unit; Opus keep after two fix rounds; `95c5514`); `check-full` PASS at `96e4b9d` (clean tree, RTX 5090) |
| M3 sanity check | Fable and Codex, read-only, on `69b2bf3..1380913` | done (both "proceed with fixes"; D43) |
| m3.h | Sanity fixes: KM-11 store rows reach the store, cross-crate overflow proof in `check-dual`, `check-cpu` requires twin tests by name, documentation drift | done (Unit + Gpu: RTX 5090; Opus keep after one fix round; `a169bec`); `check-full` PASS at `5971c12` (clean tree, RTX 5090) |

**Done: M2, typed host API** (closed 2026-10-24, D37). Plan adopted after two Codex reviews (owner-delegated); slices
ran one at a time, and each landed slice is recorded in STATUS.

| Item | Work | Status |
| --- | --- | --- |
| S0 | Spike outside the repository: the typed call surface executes on a CPU-shaped device with safe Rust, and pins aliasing (read/read accepted, read/write and write/write rejected at run time) | done (decision A: the planned shape stands; `'r` bounds on generated signatures) |
| m2.b | Launch-limit checks: workgroup width, invocations, storage-buffer count, workgroup count and binding size checked against the opened device before any compile, returning `Error::DeviceLimit` instead of a wgpu panic; `HeadlessDevice::with_limits` lowers limits | done (Gpu: check-fast RTX 5090; Opus keep after fixes; `151ef56`) |
| m2.a | Typed call surface in `gust`: `TypedDevice` (extends `Device`), `Resource`, `Arg`, `Independent`, `Call`, the `Run<K, N>` hook; the backend contract checks bindings against the kernel at submit | done (Unit + check-fast; Opus keep after one fix round; `3060072`) |
| m2.c | `gust-wgpu` implements the typed surface: `HeadlessDevice` is a `TypedDevice` and runs `Call`s through the existing binding validation; one buffer bound twice is rejected when either binding writes; binding indices checked against the device limit | done (Gpu: check-fast and check-examples RTX 5090; Opus keep after one fix round; `119ece3`) |
| m2.d0 | `check-ui` on JSON diagnostics: a failing case has exactly one error, pinned by `code`, `file`, `line`, `message` and `label` keys on one primary span (D33, M1 risk 6) | done (Unit: check-ui and xtask tests; Opus keep after one fix round; `a8b074f`) |
| m2.d1 | Generated `call`, `submit`, `dispatch` on every storage-only kernel handle (uniform kernels get none), with a per-kernel const assert of the storage count; spike S3: a five-parameter kernel infers without turbofish | done (Unit: check-ui fixtures, expansion tests, bless unchanged; Opus keep after one fix round; `a83a96e`) |
| m2.d2 | Const layout assertions: per-field padding-free offsets, no tail padding, alignment 4 and `is_storage_v1` per struct; per-parameter element layout against its Rust size, alignment and stride; check-ui follows macro expansion to the user's line | done (Unit: check-ui fixtures `layout-outside-*`, expansion tests, bless unchanged; Opus keep after two fix rounds; `adeb7be`) |
| m2.e | `StagedGraph::{write, run, run_indirect, read}` derive dependencies from typed calls (RAW, WAW, WAR; conservative, validated, insertion order kept); `validate` runs the limit pass for every node before any compile and rejects a read-write binding of an indirect node's arguments buffer | done (Gpu: graph tests, check-examples RTX 5090; spike S4 matched the pre-registered sets; Opus keep; `229bfbf`) |
| m2.g | A hand-written `KernelDescriptor` that fails in slangc maps to its Rust line through `slang::compile`, both reflect paths and the native helper, independent of validator gaps (D33, M1 risk 5) | done (Slangc + Reflect; Opus keep after one fix round; `c6571d5`) |
| m2.f1 | Examples vector-add, atomic-counter, polynomial, signal-pipeline on generated typed calls; `gust-wgpu`'s typed tests use the generated call | done (Gpu: check-examples, release runs of polynomial and signal-pipeline, RTX 5090; Spirv: check-artifacts; Opus keep; `ef52d86`) |
| m2.f2 | Examples particle-step, typed-pipeline, staged-graph, component-pool on typed calls and derived graphs | done (Gpu: check-examples and four release runs, RTX 5090; Spirv: check-artifacts; derived sets as pre-registered; Opus keep; `2a4f3f6`) |
| close-out | Shared workgroup-limit constant, pool-buffer layout assert, README/ARCHITECTURE/EXECUTION_GRAPH/VALIDATION, D34-D36, `check-full`, M2 sanity check | done (Gpu: check-full RTX 5090 at `634a50e`; Opus keep after fixes; D34-D36; `009f86a`) |
| sanity | Two sanity reviews (Fable and Codex: proceed with fixes, D37) and their fixes: indirect launches skip only the workgroup-count check, `DeviceLimit` docs, the uniform-kernel exception named, the instance-flag condition on indirect-count zeroing | done (Gpu: graph test with mutations, check-fast RTX 5090; Opus keep after fixes; `2d1880b`) |

**Done: M1, diagnostics** (closed 2026-10-23, D33). Plan adopted 2026-10-23 (owner-delegated); slice details are in the
coordinator's plan file, and each landed slice is recorded in STATUS.

| Item | Work | Status |
| --- | --- | --- |
| M1.0 | Minimum Rust 1.90 (D29, D30) plus an `msrv` CI job; validation records stamped with the commit and dirty state; `check-arch` reads dependencies through `cargo metadata`; structured Full-step test | done (Unit: CI unit + msrv on Rust 1.90.0 green at 0e5df0a; Codex review keep after fixes) |
| M1.1 | Rust line table: statement-level source lines recorded by the emitter; sidecar schema v2 with Rust lines; one shared diagnostic annotation for both compile paths (CLI and reflection helper) | done (Slangc + Reflect: diagnostics 9, reflection 4 on RTX 5090; Codex reviews of 5cd2c85, adbd050, a4dabb1, 2197e6c, last verdict keep) |
| M1.2 | `#[diagnostic::on_unimplemented]` on the shadow-type traits; `cargo xtask check-ui` over a fixture workspace | done (Unit: check-ui, 122 xtask tests; Codex keep) |
| M1.3 | `#line` markers injected into the compile-time Slang copy only, so errors name the Rust file and line; exported `.slang` stays clean | done (Slangc + Reflect: 10 of 10 failures on the right Rust line; Codex keep; `8fcf944`, `7007827`) |
| M1.4 | Original tokens kept beside `compile_error!` so IDEs keep context | done (Unit; Fable keep after fixes, fixed; `e01b82c`, `f507ab4`) |
| M1.5 | Stable diagnostic codes (`[GUST-E0401]`), `docs/DIAGNOSTICS.md`, tests assert codes | done (Unit: 111 codes, every code tested or listed unreachable, three guards; Fable keep, fixes `f20d313`; `df07122`, `6e195bc`) |
| M1.6 | Sanity-check fixes (Opus and Fable, D33): clippy `disallowed-methods` replaces the uncoded-error scanner; the code guard counts assertions, not mentions; `resolver = "3"`; one `#line` path rule for macro and compiler; docs | done (Unit + Slangc + Reflect on the merged tree; Opus keep after two fix rounds; `1f961fc`) |

**Done: M0, close-out and housekeeping** (closed 2026-10-23, D28; M0.15 done 2026-11-01).

| Item | Work | Status |
| --- | --- | --- |
| M0.1 | DX19 close-out: `cargo xtask check-full` and an independent review | done (Gpu: check-full RTX 5090 at `71f8d71`; review fixes `027eef7` with check-fast; two Fable reviews) |
| M0.2 | Replace the six PowerShell skill scripts with xtask commands (`slangc`, `spirv-val`, `doctor --smoke`, `test-exact`; `--locked` on existing checks); delete `Test-VerticalSlice.ps1`; fix the stale `.ps1` reference in `crates/gust/src/reflect/mod.rs` | done (Unit, 3ae37e2; check-fast Gpu RTX 5090) |
| M0.3 | Lint that fails when a `.ps1`, `.bat`, `.cmd` or `.sh` file is tracked (D27) | done (Unit, 3ae37e2; check-fast Gpu RTX 5090) |
| M0.4 | `cargo xtask doctor` exits non-zero when a required tool is missing | done (Unit, 3ae37e2; check-fast Gpu RTX 5090) |
| M0.5 | Artifact check compares expected file names, not a count | done (Unit, 3ae37e2; check-fast Gpu RTX 5090) |
| M0.6 | `cargo xtask docs-check`: relative links, conflict markers, decision ids | done (Unit, efc4c2a; check-fast Gpu RTX 5090) |
| M0.7 | Machine-path lint for tracked files | done (Unit, 3ae37e2; check-fast Gpu RTX 5090) |
| M0.8 | Explicit `BLESS_GOLDEN=1` for reviewed goldens, never automatic | done (Unit, efc4c2a; check-fast Gpu RTX 5090) |
| M0.9 | `cargo xtask check-arch`: no custom shader IR (dependency allowlist, no IR modules outside a `future/` path) | done (Unit, efc4c2a; check-fast Gpu RTX 5090) |
| M0.10 | Suites named by evidence tier: `cargo xtask test --suite Unit\|Slangc\|Spirv\|Reflect\|Gpu\|Full` over existing commands | done (Unit, efc4c2a; check-fast Gpu RTX 5090) |
| M0.11 | Thin `CLAUDE.md`: read AGENTS.md first, role mapping, compaction instructions, skills list | done (docs) |
| M0.12 | Skill fixes: GUST does not use trybuild; "host reference" instead of "CPU oracle"; vertical-slice skill points at `check-artifacts`/`check-full` | done (Unit, 3ae37e2) |
| M0.13 | DECISIONS tidy: header with next id, trailing prose moved under a heading | done (docs) |
| M0.14 | Independent review of the 2026-10-23 `xtask` redaction and CI changes | done (Fable review: keep, three should-fixes landed in 3ae37e2) |
| M0.16 | Bounded retry for a transient Vulkan `NoAdapter` in `HeadlessDevice::new`; `NoAdapter` stays a failure, never a skip (seen twice in parallel atomics tests, 2026-10-23) | done (Gpu: check-fast RTX 5090; review keep) |
| M0.17 | DX19 scanner follow-ups: `else` prefix matching, balanced braces in conditions, `match` label numbering, contract note on the heuristic | done (Gpu: check-fast RTX 5090; review keep) |
| M0.18 | Slice B review fixes: check-arch reads root `[workspace.dependencies]` renames; `--locked` wording in VALIDATION.md or flags on Reflect/Spirv suites; xtask `rust-version`; nits | done (Unit, 5503e5a; Codex review: keep after fixes -> M0.20) |
| M0.19 | No silent GPU skips: examples fail on `NoAdapter`; `else if` header braces; `match` ordinal scope in the DX19 contract; retry visibility | done (Gpu: check-examples on RTX 5090, 3296885; Codex review keep) |
| M0.20 | check-arch: quoted TOML keys and basic-string escapes (Codex review of M0.18) | done (Gpu: check-full RTX 5090 2026-10-23T13:24Z at 8200431; Codex review keep) |
| M0.15 | Make the CI `unit` job a required check after a week of green runs (from 2026-10-30) | done (2026-11-01: branch protection on `main` requires `unit`; admins exempt, no required reviews; green since 2026-10-23) |

## Milestones

| Milestone | Content | Status |
| --- | --- | --- |
| M0 Close-out and housekeeping | See Now and next | done (D28; M0.15 done 2026-11-01) |
| M1 Diagnostics | `#line` markers so Slang errors point at Rust file and line (extends DX19); stable diagnostic codes; `#[diagnostic::on_unimplemented]` on shadow-type traits; original tokens kept beside `compile_error!` | done (D33; M1.0 to M1.6) |
| M2 Typed host API | Typed per-kernel dispatch, designed backend-neutral so the same call runs on the GPU or a CPU twin; const `offset_of!`/`size_of` layout assertions; StagedGraph deriving dependencies from typed reads and writes; launch-limit checks | done (D37) |
| M3 Dual test builds | Executable shadow types under the semantics contract (D22); CPU dispatch; CPU twins emitted under `cfg(test)`; `--cfg gust_dual` for cross-crate tests and benchmarks; per-kernel opt-out (`#[kernel(cpu = "unsupported")]`); existing GPU tests gain CPU-versus-GPU checks while semantics fixtures keep independent host references (D26). From M2 (D34): the CPU backend implements `TypedDevice` once and `Run<K, N>` per kernel, keeps the alias contract, and `#[kernel(cpu = "unsupported")]` is the absence of the `Run` impl | done (D43) |
| M4 Build-time targets and distribution | Build profiles (target plus capability set) chosen at build time; hash-keyed artifact manifest; D17 at export time for WGSL and SPIR-V; runtime `slangc` behind a development feature; a pinned-Slang manager for crate users; first browser WebGPU run. Note: first spike: choose the build-profile mechanism (build.rs env, `--config`, or a cfg namespace) so it composes with check-dual's `CARGO_ENCODED_RUSTFLAGS` and its refusal; the artifact manifest hashes Slang output only (the twin never enters it or the published crate) | done (closed 2026-11-02, D73; plan D44 to D47; close rows D68 to D72). Capability sets are deferred to M8 (plan); D17 holds at export for describable layouts, and `layout: null` types are exported unchecked and checked at run time (D71) |
| M5 CPU target and evidence breadth | Production `cpu` build target and runtime; lavapipe CI job labelled `Gpu (software)`; differential program generator with shrinking; scalar `coretests` cases on the GPU. Note: the known-mismatch ledger and the semantics contract exist since M3 and are not new M5 work; M5 adds the production target, lavapipe and the generator | done (D76; closed 2026-11-02; sanity fixes m5.f1; `check-full` at `7dd9c3d`) |
| M6 Language breadth I | Vectors and matrices (vec3 and mat3 rejected in buffers at first; `m * v` lowers to `mul`); collision-only identifier renaming; uniforms (`ConstantBuffer<T>`). Note: uniform typed calls were decided in M3 (D40): such kernels have no typed call and no CPU twin until this milestone | done (D86; closed 2026-11-02) |
| M7 GPU concepts in Rust | First, m7.a: element-wise calls from a plain scalar `#[gpu] fn` (`name::map` over slices, GPU-resident `GpuVec` values, `map_async` for the browser), owner direction 2026-11-01, D60, spikes m7.s1 and m7.s2 first; `par_for!` reuses its kernel generator. Then `par_for!` SIMT dispatch on both pipelines; workgroup shared memory and barriers, including a CPU strategy; reduce, scan and compaction primitives (T13 lands here). Multi-dimensional dispatch lifts the `max_compute_workgroups_per_dimension` ceiling (D36). Note: `#[kernel(cpu = "unsupported")]` is the opt-out for barrier kernels until a CPU strategy exists; a validator rule rejects a construct with cross-invocation meaning unless the kernel carries `cpu = "unsupported"` or a declared twin strategy (D42) | done (2026-11-04); plan adopted 2026-11-02 (owner-delegated): Codex review (rework), Revision 1, an Opus re-review in the Codex slot (adopt with changes), R1.1; spikes m7.s1, m7.s2 and m7.s3 (CUDA comparison, owner request) done; m7.a0 merged (`bcb4da4`). S7.4 ended C (D118): barrier kernels keep `cpu = "unsupported"`, m7.g2 is dropped. `map_async` reached the browser without `Job` (the page awaits it directly); the wasm32 `Job` contract (D69) stayed open and landed in MR (mr.b4, D131). The close: `check-full` on `dd74689`, the records filled in `db837b9`, the sanity fixes in m7.z2; D126. Amendments recorded in M7: D21 (by D60, D65), D36 (by D84, D102, D123), D42 (implemented by D101, lockstep dropped by D118) and D60 (by D99, D122). |
| MX Execution shapes and textures | After M7, before MR (D75). Shapes beyond `grid` (D61 to D63) and textures (D64), in the order of the planning notes: P0, the compute path behind the stage-profile interface of D63 (gate: byte-identical Slang for every fixture); textures as a GUST resource (storage textures for `grid`, render-target outputs for `pixel`, sampled textures with samplers; reflection, D17 and the twin's texture carrier); P1, the `pixel` shape (the same kernel as `grid` and `pixel`, bit-identical on the exact formats of D62, a cross-shape difftest, a per-shape performance test and the attachment bound in the validator; kill rule: `pixel` forces special cases into the emitter core beyond the profile hooks); the shape classifier and the shape pin of D63. Spike X-S1 (outcome A) measured the premise on the RTX 5090 and the 890M. Not in MX: `vertex` and `raster_fragment` (P2, with Breeze's first milestone) and shape inference with routing (P3, with M8's routing) | done (2026-11-05, D129); plan adopted 2026-11-03 (owner-delegated; Fable R1 and R1.1 after a Codex rework and an Opus re-review, adopt with changes; decisions D88 to D95; a Codex confirming pass when its quota returns). Spikes X-S2 and X-S3 and slice mx.t0a may run beside M7. Done beside M7: X-S2 (outcome A), mx.t0a (helper schema 3, merge `754e439`) mx.n (the naga layout gate, D98, merge `4d4dafe`) mx.p0 (P0, the stage-profile trait, merge `7ed260f`) and mx.k (the shape in the descriptor and records, merge `289d958`), mx.t1 (texture and sampler types, the twin's texture carrier, merge `00b72c7`), mx.t0b (helper schema 3 on the Rust side: texture and sampler reflection, the D17 cross-check, `texture_v1`, merge `3bea3a3`), mx.c (the shape classifier, the `shape` pin and `compatible_shapes`, merge `c349a68`), mx.t2 (textures in gust-wgpu, `DeviceOptions.features`, merge `db28395`), mx.t3 (textures in the macro, E0731 to E0736, merge `c234b67`), mx.t4 (texture evidence, `texture-threshold`, KM-12 to KM-14, merge `fbe52e5`), mx.p1a (the `pixel` profile in the macro, Option S (D127), merge `6bb4dff`), mx.p1b (the `pixel` runtime, merge `61c31f6`), mx.w (the `pixel` form in Chrome, X-S4 outcome A, merge `7dc0dc1`), mx.p1c (the cross-shape difftest and the shape benchmark, D128, merge `eb009af`) and mx.x (the MX docs, merge `e769077`); the close records are in STATUS; changed by decision: render-target outputs became storage writes (D120) and the attachment bound the fragment-stage storage limit (D129), `f32` pixel-against-grid is an observation (D128); the close: `check-full` on `27a461a`, the sanity fixes in mx.z and mr.b3 |
| MR First public release | After MX (D75), so publishing does not wait for M8 to M10. SPIR-V execution of the goldens deferred to 0.1.x (mr.v; D95, Q5, D132); crate names per D48, renamed in mr.n with D130 (`gust-compute`, `gust-compute-macros`, `gust-compute-wgpu`, `cargo-gust`; the library names stay `gust`, `gust_macros` and `gust_wgpu`, so the generated `::gust::` paths resolve unchanged, D106); the published surface and its pre-1.0 stability promise; README, crate docs and a getting-started path that work from crates.io (the Slang pin and the reflection helper through `cargo-gust`); licence metadata; `cargo publish --dry-run` and a docs.rs-style build for every crate in dependency order, and a consumer built from the packaged crates. The coordinator prepares the release; the owner publishes to crates.io | plan adopted 2026-11-03 (D106 to D115); preparation runs in parallel with M7 and MX (D105); the rename landed in mr.n (D130); the sanity check (Fable and Codex, publish after fixes) and its fixes in mr.f (D135); the publish is the owner's (RELEASE.md) and is deferred (2026-11-07, D148; `release/0.1`); plans abandoned, D226 |
| M8 Capability variants | Capability-keyed variants with platform aliases; exhaustiveness checked against the crate's declared target list, with CPU as a target; one rustc-checked signature; subgroup operations first (D23). Compile-time portable floor for workgroup size and storage counts; `with_limits` is the runtime half (D36). Build-time routing per function tag (D65 to D67) lands alongside, after m7.a. Precondition (M5 sanity check): decide how D65's CPU bodies in `dev`, `native` and `web` production builds meet D26 (the `typed-call-no-cpu-twin` fixture, check-dual E1 and E3) and the macro's one process-wide profile read | done (2026-11-09, D153); plan adopted 2026-11-06 (D136 to D147; owner-delegated): Fable plan, Codex rework, Opus adopt with changes, revisions 1 and 1.1; ships as 0.2.0; spikes M8-S0, S1 and S3 done; slices: m8.d, m8.a, m8.w1, m8.b1, m8.w2, m8.f, m8.b2, m8.s and m8.v merged (`e11a3f0`, D148), the Slang 2026.21 pin m8.p (`b6d7c61`, D150), routing at expansion m8.r1 (`b859af7`), subgroup evidence m8.e (`e9150ad`), the routing driver m8.r2 (`5238deb`, D151), the tidy pass's code half m8.x1 (`c245266`), the prose half m8.x2 (`4219bb5`, D152), the close fixes m8.z (`2f96e69`) |
| M9 Language breadth II | Methods in `impl` blocks; user enums with `match`; tuples; fixed-size arrays; non-capturing closures; then traits mapped to Slang interfaces and generics | done (2026-11-14, D176); plan adopted 2026-11-09 (D154 to D164; owner-delegated); slices: m9.0 (`65e6bac`), m9.s0 (probes), m9.r2h (`80a0cf9`), m9.a1 (`cd44fa5`), m9.h1 (`b4ddc53`, D165), m9.a2 (`4f477ad`), m9.r1m (measurement), m9.r2b (`ea13399`), m9.e1 (`0f9bc16`), m9.d1a (`cce661d`), m9.e2 (`f6b6156`), m9.f1 (`b2d6826`), m9.t (`8a69d82`), m9.d1b (`ccc829e`), m9.r1 (`6d8ec45`), m9.d1c (`c0d5d27`), m9.r2a (`f8fef97`), m9.d1d (`c4a35ba`), m9.c (`ab19167`), m9.d1e (`13d2651`), m9.k (checkpoint), m9.shift (`bedb1de`), m9.sen (`92e8312`), m9.pa (`28eaf73`), m9.g1 (`6c875d6`), m9.p (`48b3bf3`), m9.g2 (`4090483`), m9.rt2 (`0e05776`), m9.d2 (`6e6d79c`), m9.x2 (`cfc5241`), m9.x1 (`ce0cf5c`), m9.z (`9c38524`), m9.x3 (`ef2a73b`) |
| M10 Publication | Benchmarks against rayon, hand-written WGSL with wgpu, CubeCL and rust-gpu; a "Rust program to GPU" example gallery; docs and a book; the API stability pass toward 1.0; the crates.io releases after MR's first | done: closed 2026-11-17 (D185); plan adopted 2026-11-14 (D177 to D183) |
| M11 Realignment | The owner's joint review of the whole project (D189, D198): its decisions, misalignments with the owner's vision, and drift between docs and code; the rulings recorded as decision rows and folded into the roadmap; the release hold lifted or kept by the owner. The milestones after M11 follow its rulings | retired 2026-12-04 (D347): the joint review never ran; no release without the owner's word stays as a plain rule (D189) |
| M13 Tidy | Build and test speed, duplication and file splits, gates for the runtime feature sets and wasm32, documentation consolidation, the Slang pin, closed with `check-full` on both adapters (D221 to D241, D242) | closed 2026-12-04 (D249): `check-full` on the RTX 5090 plus lavapipe by the owner's 890M waiver (D341), the 890M runs on the standing list; DX20 splits stopped 2026-12-04 (D337) |
| M14 API surface | The D237 rename, the stage and batch surface, `#[pad]`, the runtime fixes of D223, `map` with structs and multiple outputs, the debugging minimum of D240; the rest of the maturity list after it (D242, D243); the stage and batch design is D244; device sharing for a renderer (D247); the performance track of D273 | closed 2026-12-05 as landed, not stable (D358): `check-full` and the `GpuRoute` suite on the RTX 5090 plus lavapipe by the owner's 890M waiver (D341); the API surface of D242 group (2) (D337), its sanity check's fixes (D338), group (3) in the owner's order (D345), Breeze's open gaps (D354 to D356); the owner's answers to the provisional list (D344) are a condition for a stable surface; the 890M runs are on the standing list |
| M15 Engine readiness | Finish the debugging system, textures as resident resources, the G13 spike, the runtime fusion spike, in that order (D375) | items 1 and 2 done with named limits (D403, D404, D407); items 3 and 4 parked on owner questions; GUST works Breeze's gap list meanwhile (D418) |

Order after M5 (owner, 2026-11-02, D75): M6, M7, MX (execution shapes and textures), MR (the first public
crates.io release), then M8, M9 and M10. MX and MR keep letters so that the decisions naming M8 to M10 stay
valid. M11, Realignment, follows M10: the owner's joint review (D198), before any release or new milestone.

## After the first release

1. **Runtime fusion of batch stages.** GUST builds every WGSL module from a string at run time, so a batch can also
   be fused when it is built, by splicing its stages' artifact shaders: each piece's names prefixed, bindings
   renumbered from the reflection files within the device's limits, each entry point turned into a function called in
   order by a small generated entry point, the piece bodies untouched. Legality comes from per-buffer facts the macro
   writes into the artifact metadata (the same facts as macro-time fusion's diagnostics), never from parsing shader
   text. Unlike macro-time fusion it can use runtime facts: which outputs are read this frame, real sizes, device
   limits and measured costs, so an intermediate that nothing else reads can stay in a register. The CPU twin still
   runs stage by stage as the independent check. Open: whether a runtime generator beside slangc fits Slang as the
   compiler of record (the owner's decision), whether slangc can emit plain functions to WGSL, and the compile cost per
   fused variant. The spike that splices two artifact shaders by hand is measured, not future work: it read UNDECIDED on the RTX 5090 and closed with findings (D405, D406); the lavapipe half and the 890M are owed, and the item opens only on the owner's word.

## Parking lot

- GPU builds with a CPU fallback (D21 leaves this open as a future option).
- WebGL2 (out of scope for GUST compute, D24; revisit for Breeze).
- Slang automatic differentiation.
- An optional nightly-pinned THIR checker behind a cargo subcommand.
- Per-API SPIR-V, MSL and DXIL builds for native-only capabilities.
- Breeze and Hurricane scope.
- More texture formats, out of M15 (D400): the 8-bit formats (`Rgba8Unorm`, `R8Unorm`, then `Rgba8UnormSrgb`) with their exactness spike, `Rgba8Uint`, and depth (needs F2 first). They return on a named consumer or at the first public release; the owner may reverse the parking.
- An external node for the staged graph (a caller's render pass between graph nodes, T5's graph half), out of M15 (D400): Breeze uses the encode paths around its render node.
- Release-size example runs in a check: xtask runs examples in debug only, which hid the 65 536-workgroup release bug fixed in `5c34e22`; M2 launch-limit checks (m2.b) make it a typed error.

## Completed foundation (before 2026-10-23)

- **S0, preserve and re-anchor (2026-09-07):** baseline verified, scope documented,
  repeatable full verification.
- **S1, translation and runtime stability:** golden translation and GPU semantics
  fixtures; silent translation errors fixed; entrypoint cache identity and compiler
  process lifecycle hardened.
- **S2, portable contract and language breadth (partial):** target probes,
  kernel-level diagnostics, bounded struct construction, `Option`/`Result`, bounded
  loops, atomics; reflection gates every StorageV1 pipeline (D17).
- **S3, explicit execution model (first proof):** `StagedGraph` with checked explicit
  dependencies and transfer reports; validated indirect dispatch.
- **S4, engine-shaped proofs:** `GpuPool<T>` with GPU-copy growth and GPU-derived
  indirect arguments.

Details are in [history/COMPLETED_TASKS](development/history/COMPLETED_TASKS.md).
