# Current status

## Active: M15, engine readiness (D375; items 1 and 2 closed with named limits, D403, D404, D407; items 3 and 4 parked on owner questions); M14 closed 2026-12-05 as landed, not stable (D358); M13 closed 2026-12-04 (D249); both on the RTX 5090 plus lavapipe, D341; M11 retired (D347)

Since 2026-11-22 (D226) everything is prerelease and no 0.1 or 0.2 release line is maintained; the dated records below
that mention those lines are history. The `semver` CI job is retired until the first release (RELEASE.md).

Work lands on `main` from 2026-12-04 (D348); `dev` is kept on GitHub as it was at the merge.

Where M15 is (2026-12-19, D375; RTX 5090 only, the 890M is owed, D341; release hold D347):

1. Debugging: closed with named limits (D403; the follow-ups of 2026-12-10 in D407).
2. Textures: closed with named limits (D404; D407).
3. G13 spike (parallel CPU dispatch for routed kernels): stage 0 done and passed (D402). Parked on an owner question: is a GPU-less server required? If yes, stage 1 (the last stage; a build needs the owner's word, D402) runs; if no, the item closes. Nothing runs on it meanwhile.
4. Fusion splice spike: measured on the RTX 5090 and closed with findings, UNDECIDED (D405, D406). Parked on an owner question: open run-time fusion as work, or keep it closed and drop the lavapipe cross-check (the host has no software Vulkan adapter). Nothing runs on it meanwhile.
5. Every new public item is provisional (D344); the 890M and browser halves are owed (the two lists below); no release without the owner's word (D347).
6. Since 2026-12-19 (D418, the owner's proxy, open to the owner's veto): while the owner questions are open, GUST works the gap list Breeze sent (bugs and documentation gaps first; no new public surface without a Breeze need that is registered), plus a spike of a library Slang compile cache (evidence only, no merge) and one small fix to the pipeline cache save (skip the rewrite when nothing was built). Hardware, release and cache-form questions stay the owner's. The last product merge landed on 2026-12-11; the merges since then were gate tooling and its documentation.
7. State of 2026-12-19 (later in the day; D419, the owner's proxy, open to the owner's veto). Last full gate: t238 ALL-GREEN on 91527a4d (RTX 5090 only; the 890M lock-stage steps and the gallery GPU part are owed while the 890M is away); wall to end 1912 s, 5090 lock 928 s. Gap item 1 (build time per kernel) measured in a local spike, not merged: `cargo gust build` produces artifacts serially, one helper process per kernel and format, each starting a fresh Slang global session. On web-batch-frames (22 kernels, WGSL, debug cargo-gust) the artifact step grows linearly, about 0.38 s per kernel, about 84 % of it the per-process startup; output byte-identical across runs, and an unchanged build writes nothing. The registered stop rule on the startup share fired, so no threaded build was tried; session reuse versus parallel kernels is an open owner question. Slang cache spike B (local, not merged): with a warm cache the helper process time summed over the Gpu suite fell from about 850-990 s to 3-5 s and the suite passed in all runs, but its registered wall-time stop rule fired (the spread of the cache-off runs included a build-carrying run); stopped, the evidence is with the owner, and the spike is not followed up (D419). Gap items: 10 and 9 documented (0a79cfc4), 8 dropped (no 65536 loop cap exists), 5c first half landed (91527a4d). Note on m15.cachesave: a skipped save now returns `path: None` with a non-zero `entries`; a caller that reads `path.is_none()` as "cache off" or "not written by this call" must read `entries` or `bytes` too (D419).

Gate tooling (m15.dualnarrow, D417, provisional): `cargo xtask check-dual --check-only --narrow` (opt-in) skips the workspace build with `--cfg gust_dual` and keeps every other step (tests/dual, vector-add, polynomial, tests/precompiled). It is for the light gate's touched-based form only; the default form, the full gate and CI keep the workspace build. A narrowed gate gives up that gust-algo, cargo-gust's `collect.rs`, the test targets of gust and gust-macros, and the dual app code of 10 examples compile under the cfg. Evidence: plan tests in `xtask/src/tests/dual.rs` (the narrow plan is the default plan minus `build`; the default plan is unchanged; the E5 steps still run; the pass line does not claim the workspace build), and real runs of narrow form 455 s with cold dual target dirs and 23 s with warm ones; the default took 452 s with warm dual dirs, of which about 430 s was its own workspace build (cold, since the narrow runs never build it); no cold default was timed. The merge gate's light tier uses the narrow form only when the change touches none of: a file other than Markdown that mentions `gust_dual`, `crates/gust`, `crates/gust-macros`, `crates/gust-algo`, `crates/cargo-gust`, `examples`, `tests/fixtures`, the dual, precompiled, cpu-target, routing, share, ui, reexport and difftest test folders, or any Cargo manifest, lock, cargo config or toolchain file; uncommitted changes and an unreadable diff also select the full form. A change to `crates/gust-wgpu` sources alone is narrowed: that is the named risk, covered by CI's dual step and the full gate. Gate numbers, with their sample sizes and conditions (restated 2026-12-19 after the review of 2026-12-12; all on the RTX 5090 lock, the 890M not used). Two kinds of merge gate exist: the light tier (it skips the plain Gpu suite, D407) for every merge, and the full tier twice a day or when behaviour merges sit past the last full-green. Light tier, 28 gates in the 2026-12-10 to 2026-12-12 stretch: 29,384 s of wall and 3,520 s of lock in all; four of the 28 carried no merge (4,649 s of wall). Full tier, three gates: 4,888 s of wall and 2,485 s of lock in all; the last (2026-12-11) took about 1,680 s of wall and 868 s of lock. At the earlier review a full gate took 2,714 to 3,826 s of wall and 917 to 1,171 s of lock, so the light tier is the real gain. The "after" figure of the dual-check work, 775 to 789 s of wall and 80 to 81 s of lock for a cold light gate, comes from two calibration gates on a quiet machine; the "before" figure, 1,266 to 1,468 s and 156 to 170 s, comes from three merge gates run beside three lanes and Breeze builds. Two samples against three, under different load: the direction is real, the size is not established. The lock "before" was the overlapping-lock layout of the gate; light gates earlier on 2026-12-10 held 105 to 128 s, so the lock gain is nearer 115 s to 80 s. The after-figure holds only for diffs that get the narrow dual form, about 36 % of the light gates. Step readings are sounder: the dual check step alone fell from 309 to 587 s to 60 to 93 s. A docs-only light gate (2026-12-12) took 303 s of wall and 70 s of lock. These numbers are to be re-measured on the first three real cold merges; calibration gates are no longer run. Two other trials missed their registered rules: the test prewarm was dropped; the example prebuild stayed after its first rule failed, and is judged again, on lock seconds, at the next real cold gate. One light gate let a regression through to CI (D407, 2026-12-10).

What a user can do now. Under `GUST_DEBUG=1` the kernels GUST generates (`par_for!`, `#[gpu_fn]`, a standalone `gpu_task!`, the stages of `gpu_batch!`) are checked like written ones, with `debug = "off";` as the opt-out; read-back, indirect, timed and frame-stage batches, staged graphs, and `capture` and replay take debug kernels; `gpu_assert!` and `gpu_log!` work in `par_for!` bodies and in stages; an indirect count above the device limit is reported (GUST-R0006); `Captured::trace_element` and `trace_until_failure` give the step-through view of one element on the CPU twin, for written kernels and at kernel level for `#[gpu_fn]` ones; a report names its batch, frame or graph node. Textures are resident resources: an owned texture from a pool, the 16-bit formats (`R16Float`, `Rgba16Float`, and `Rg16Float` and `R16Uint` sampled and as render targets only), mip levels and array layers bound one at a time, adopting a caller's texture, region transfers and reads in the caller's encoder, capture of texture and sampler kernels, indirect launches of texture kernels, and the filterable layout chosen by the bound format. A device can keep an on-disk pipeline cache for precompiled grid kernels, opt in and off by default (`DeviceOptions::with_pipeline_cache_dir`, `save_pipeline_cache`, `HeadlessDevice::adopt_with_options` for adopted devices; D414 to D416, provisional). History: the D rows D376 to D418 in DECISIONS.

What is left. The limits of items 1 and 2 stay named in D403, D404 and D407 (among them: the graph execution keeps its own device-wide poll in `graph/execute.rs` (`collect_blocking` is scoped since m15.collectwait, D412), `par_for!`, `gpu_task!` and `gpu_batch!` kernels have no traced copy (m15.gentrace traced `#[gpu_fn]`, m15.fnbody its function's body, D409; plan B deferred); the two limits that said no gate lints the debug build and no debug test runs on lavapipe are closed by D407: `check-full` lints the debug test targets under the switch, and the nightly `gpu-software-debug` job runs the debug GPU tests on lavapipe); the 8-bit formats and the staged graph's texture half are in the parking lot (D400). G13 stage 1 is the last stage of its spike; a build needs the owner's word (D402), and the item waits on the owner's question above. The splice spike has no slice behind it (D406); its lavapipe half is owed and waits on the owner's question above. Timings at 2^20 and above on the RTX 5090 carry a per-build offset (D405): compare over several builds with rotated creation order and an A/A arm. Compile cost of a splice (D406's spike, one 5090 hold, 2026-12-10, 18 variants x 10 fresh processes, warm medians): a spliced module plus its pipeline took 1.06 to 1.30 ms, below the sum of the unfused modules (1.34 to 2.17 ms) in all 7 cells and within 0.3 ms of the macro-fused kernel (0.97 to 1.69 ms; the splice was cheaper on c3l, rows and sh4l), so compile cost does not argue against a splice; no rule reads these numbers.

Slang pin (2026-12-08, m15.pin2231; D392): the pinned Slang moves from 2026.22.1 to
2026.23.1 (SLANG_PIN, the three archive hashes and sizes, CI comment, README, guide, skill and VALIDATION text, the
pin tests). Spike first: every committed `.slang` file (239 entries) compiled to WGSL and SPIR-V with both compilers
and the flags of `check-artifacts`: 478 of 478 outputs byte-identical, slangc's own reflection JSON identical, no new
error or diagnostic. Every artifact set built from a `#[gpu_module]` crate was regenerated with `cargo gust build` on
2026.23.1; the others (the copies and the testdata sets, which no `.slang` file or crate builds) were retagged by a
script checked against those regenerations, and xtask's web tests hold the web-vector-add copy equal to the kernels
set. No `.wgsl`, `.slang`, `.spv` or golden file changed; the reflection records and manifests carry the new compiler
tag and the hashes that follow from it. Gates on the RTX 5090 (no TDR event after any step): check-artifacts,
check-precompiled, check-difftest and the Gpu suite (89 test result lines pinned 89, 885 passed pinned 885). The D46
licence audit of `LICENSES-SLANG.md` was done for all three 2026.23.1 archives (digests, listings, notice texts against
2026.22.1, the GPL string scan of `bin/` and `lib/`, the `mi_malloc` counts): no licence or notice change. Not run in
this slice: the Radeon 890M half, check-examples, check-gallery, check-web and check-full. Only the Windows archive
of 2026.23.1 was executed; the Linux archive is first run by CI's `slang` job, and the macOS archive has no job and
stays unexecuted (both are digest and size entries compared with GitHub's published values, and audited as above).

CI fix (2026-12-07, m15.lpflake): the scheduled `gpu-software` run (the nightly list, which adds `check-examples`
on lavapipe) had failed every night since the dev merge (2026-12-05 to 12-07) while every push run passed. Two
causes came with the merge. The batch-basics test `gpu_frame_n_is_pending_when_n_plus_1_is_submitted` never saw
frame N pending on lavapipe (0 of 10 attempts in the CI log); it now skips only its three timing assertions on a
`DeviceType::Cpu` adapter and prints why, every value check still runs, as the async read-back test does (D52;
docs/development/VALIDATION.md). The nightly bench step ran `cargo fmt` and `cargo clippy` on a minimal toolchain;
it now adds both components first. A manual nightly run on the lane branch passed, every example included. Opus
review: merge after fixes (compare with `wgpu::DeviceType`), fixed.

CI fix (2026-12-04, m14.cisort): the `ci` workflow had failed on every push since the deferred-write slice (D298,
2026-11-29). Two batch golden tests in gust-compute-macros joined the exported Slang files in `read_dir` order, which is
sorted on NTFS and hash order on ext4, so the goldens written on Windows failed only on the Linux runner (the
diagnostics completeness test failed as a consequence). The test helper now sorts the paths, as the `par_for` and
`task` helpers do; the goldens are unchanged. Opus review: merge; no other `read_dir` use in the workspace is
order-sensitive for its result. Merge gate t130 all green (890M steps and the gallery GPU part owed). The check-in now
reads CI on the pushed head, since local gates run on Windows only.

### Owed on the Radeon 890M (standing list, D341)

M13 and M14 close on the RTX 5090 plus lavapipe; these runs are done when the 890M is back (2026-12-04).

One full run at head when the 890M returns: `check-full` on the 890M (with the lock-stage steps of every merge gate that ran with the RTX 5090 as its adapter, marked `OWED t<n>_lock890m` in the gate output), the Gpu suite, the examples and the gallery's GPU part, and the files that run only under `GUST_DEBUG=1` (they are `test = false` and are named in `DEBUG_GPU_TESTS`, so they need their own debug-switch gate). That run covers the 890M halves of the slices tmaw, gsb1, s2f2d, arrlen, wgcmp, pfcm1b, pfcm2, xorrm, wgname, rsuite, rsuite2, dbuf, renderuse, bin1, fmt16, adsupport, indenc, assertbatch, indlen, devlost (D360), drain (D361), prepdbg (D363), g1inc steps 2a (D364), 2b (D366) and 2c (D367), g3fault (D365), g4log steps 2a, 2b (D369) and 2d (D371), m14.helpers1, m15.cntlimit (D394), indcheck (D398), dbg2a, dbg2b (D382), dbg2bcost (D401), dbg2c (D380), dbg1a, dbg1b, dbg1c (D386), dbg1d half 1 (D390), dbg1s (D395), capdbg (D379), tex0 (D383), t1 (D385), fmt16b (D388), texio (D399), texpaths (D396), texpool (D387), texsub (D391), texshare (D389), pin2231 (D392), texcap (D393) and texfilter (D400). Builder-reported GPU runs of all of them were on the RTX 5090 only. The browser halves are under their own heading below.

Items that need special handling on the 890M (everything else in the run is routine). Two entries are records, not 890M work: the D414 limits measured and m15.exdirect (killed as registered):

- Spike P1 (the texture pool's host-time gain, m15.texpool, D387): its rule (a) passed on the RTX 5090 with a small margin, 0.472 against 0.5, so the spike is rerun on the 890M. Creation order is rotated in every 890M comparison.
- The local spikes of 2026-12-04, each with its registered rule: autodiff, MLP inference (rule (b)), neuroevolution, the sort spike's three rounds (creation order rotated; the three-word pass), render interop (also the browser), and the walker step (two signals at 2^20: median at most 4.0 ms, p95 at most 8.0 ms, creation order rotated).
- The Gpu suite's `--gpu-jobs 5` setting was measured on the RTX 5090 only (890M gates keep the default).
- `check-full` and `check-web` on the 890M for the M13 and M14 closes (waived for the close itself, D341), and `check-web` on the RTX 5090 (the M13 and M14 closes ran `check-full --skip-web`, D249, D358).
- Breeze gap G16 (host overhead per batch): a quiet rerun with at least 15 runs, and the `hostcost` example of D356 on the HX370 host (D356 measured the RTX 5090 host only).
- m14.helpers1 (S2): an untested private global (`__gust_element`) after a workgroup barrier or in a subgroup kernel; the "two of 16 slots" backward-mode claim for a differentiable helper under checks is documented as untested.
- m15.cntlimit: the eight tests of `crates/gust-wgpu/tests/counted_limit.rs`; the GUST-opened and the validated adopted cases assert 0 threads, the unvalidated adopted one prints, since wgpu documents it as undefined.
- m15.indcheck: the 890M has its own `min_storage_buffer_offset_alignment`, so the window cases (start 0 and start above 0) of `tests/debug_indirect.rs` need their own run. Native only. Since m15.dbgforms (RTX 5090, light merge gate) that file launches a sampled owned texture through the debug indirect path (`encode_debug_indirect`); the plain form's lease and samplers are tested.
- m15.dbg1d half 1: not covered by a standing twin test is the switch-off half of the twin (a `par_for!` with an assert or a log run on `CpuDevice` with the switch unset). The file is `test = false` and builds without the switch only under clippy; the same test ran once by hand without `GUST_DEBUG` (builder-reported) and passed, and the macro tests (the Slang and the module name equal those of the body without the macro) are the standing evidence.
- m15.dbg1s: the switch-unset run of `debug_generated.rs` (builder-reported, step `m_unset`, all 25 passed on the RTX 5090) is the only GPU evidence that a stage binding a buffer only its assert names runs with the switch unset. m15.capdbg: the switch-unset branches of `debug_capture.rs` run only by hand (the slice's builder ran them once).
- m15.dbg2bcost (D401): the `debug_assert`, `debug_generated` and gust-algo `debug_frame` files ran on the RTX 5090 with the switch on and off; `collect_blocking` keeps its device-wide wait; m15.waitscope added one library unit guard that a recorded frame's blocking read makes no device-wide wait (RTX 5090, light merge gate); m15.inflightdbg added a `debug_generated` test that shows a frame's wait returning while the next frame runs (RTX 5090, 2026-12-10: the first attempt saw the next frame still running).
- m15.lavadbg (D407): the `gpu-software` nightly has a second job, `gpu-software-debug`, that runs the debug GPU tests under `GUST_DEBUG=1` on lavapipe (`cargo xtask check-debug-gpu`, 50-minute timeout, nightly list only); its first scheduled run, on 2026-12-11, was green (recorded by the coordinator; a later nightly passed too).
- m15.dbgbuild (D407): `check-full` runs clippy with `-D warnings` under `GUST_DEBUG=1` on the targets of `Step::DebugGpu` (built from `DEBUG_GPU_ARGS`, recorded as one step after the debug adapter tests); the survey of a workspace build under the switch (23 failing targets, builder survey, `cargo build --keep-going`; all designed refusals) is in NEXT_TASKS. No GPU run.
- m15.texelchk (D407): a texel `load` or `store` outside the texture is a GUST-R0001 under `GUST_DEBUG=1` (`debug_capture_textures`, `a_texel_load_and_store_past_the_texture_are_reported_with_their_axis_and_site`, DEBUG_GPU_TESTS 155). RTX 5090, 2026-12-10: `debug_indirect` 13/13, `debug_graph` 9/9, and `debug_capture_textures` with the new test's reports right on the first run (one assertion on text spacing was fixed); after the review fixes, `debug_capture_textures` 11/11, `debug_indirect` 13/13 and `textures` 41/41 with the switch on (the out-of-range store left the texels unchanged on this adapter, printed, not asserted: KM-12). The 890M is owed (D341). The expected Slang of every compute kernel with a texture `load` or `store` moves under the switch; with the switch unset it does not.
- m15.pcache (D414, provisional): on-disk pipeline cache (`DeviceOptions::with_pipeline_cache_dir`, `save_pipeline_cache`, `pipeline_disk_cache_stats`) for precompiled grid kernels; on the RTX 5090 `pipeline_disk_cache` 7/7 (warm and fresh-process runs `Loaded`, every pipeline known) and the precompiled-route, device and lib tests pass. Kill rule met in the out-of-repo spike: a fresh process creating 30 sampled kernels from a 44 MB, 9,677-pipeline file took 1.5-1.8 s instead of 2.8-3.1 s (open 0.07 s), and 300 kernels 2.0-2.4 s instead of 15.7-18.2 s. The `pipeline_cache_timing` example rebuilds one kernel, so it shows the path works, not the size of the saving. The 890M is owed (D341), as are kernels over 14 KB.
- m15.pcadopt (D415, provisional): `HeadlessDevice::adopt_with_options` opens the disk pipeline cache on an adopted device (pair it with `options.device_request`); `Error::PipelineCacheSave` replaces `Error::Map` in the save. On the RTX 5090 `pipeline_disk_cache` 10/10 (the adopted fresh-process child loads the file and knows its pipeline; a device requested without the directory is Unsupported on an adapter that offers the feature), `device_share`, `device_options` and the lib tests pass. The 890M is owed (D341).
- m15.pctmp (D416, provisional): `save_pipeline_cache` removes its own key's `<key>.<pid>.<n>.tmp` files over one hour old after its own rename; failures ignored, open deletes nothing. Unit test passes; the `pipeline_disk_cache` test `a_save_removes_its_own_keys_stale_temp_file_only` and the concurrent-saves test await the RTX 5090.
- m15.cachesave (provisional, D418): `save_pipeline_cache` writes nothing when the file, as the device last loaded or wrote it, already holds every pipeline identity the device knows (no new identity since); it returns no path, 0 bytes and the file's entry count. Decided on GUST's index and the file is not read again, so a driver blob that grew on hits alone, or a file another process changed or deleted, is not rewritten until a new identity appears (D414 concurrent limit); overlapping saves of one device make the next save write. RTX 5090, 2026-12-19: `pipeline_disk_cache` 13/13 and the Gpu suite pass (pins 1005 over 98); the 890M is owed (D341). Concurrent savers' lost additions are unchanged (D414 limit).
- D414 limits measured (RTX 5090, 2026-12-11, spikes outside the repo, no code change): a first (uncached) creation of a big precompiled grid kernel is almost all the driver's pipeline compile (2.1 MB of WGSL: 259 of 274 s; about 280 KB: 9.7 of 12 s; 133 KB: 3.0 of 5.1 s), which the disk cache does not shorten; with a warm cache the remainder at 2.1 MB (about 13 s of 15.6 s) is naga's WGSL parse in `create_shader_module`, which the SPIR-V passthrough route skips (2.3 s warm). In GUST as written the passthrough route and the disk cache exclude each other (the disk cache goes to kernels with a preferred precompiled artifact; `spirv_module` refuses precompiled WGSL artifacts). Below about 280 KB the route makes no difference (under 0.2 s). The passthrough SPIR-V of that spike was naga's, not slangc's.
- m15.exdirect (gate speed, killed as registered): launching the examples from one build instead of one `cargo run` each saved 5.5 s per merge gate against a 12 s line on the RTX 5090 (warm, 84 output files identical); not merged.
- m15.collectwait (D412): `DetachedDebug::collect_blocking` waits for the submission of its own copy only (or polls for its mapping when the copies came with the caller's waited-for submission); library unit test `collect_blocking_waits_for_its_own_copy_and_makes_no_device_wide_wait` (runs `collect_blocking` itself on a frame with one lease and no staging buffer; passed on the RTX 5090, 2026-12-10, with `a_recorded_frames_blocking_read_makes_no_device_wide_wait`); under `GUST_DEBUG=1` `debug_graph` 9/9, `debug_assert` 65/65, `debug_generated` 30/30, `debug_capture` 12/12 and `debug_log` 18/18 on the RTX 5090; the 890M is owed (D341).
- m15.fnbody: the `#[gpu_fn]` function-body trace texts of `debug_trace.rs` (`scale`, `maps::mscale`, a zero divisor inside a body found by `trace_until_failure`) ran on the RTX 5090 only (2026-12-10, GUST_DEBUG=1: debug_trace 15 of 15, debug_generated 30 of 30, after one fix of the zero-divisor test's hand-written line offsets).
- m15.gentrace: the `#[gpu_fn]` trace tests of `debug_trace.rs` (a free and an in-module `#[gpu_fn]`, two generic instances; DEBUG_GPU_TESTS 154 with m15.inflightdbg; 155 with m15.fnbody) ran on the RTX 5090 only (2026-12-10, 14 of 14).
- m15.sealrb (D410): the seal refusal of an oversized `gpu_batch!` debug read-back (`debug_log.rs`: `a_gpu_batch_whose_debug_stages_fit_alone_but_not_together_is_refused_at_seal`, `a_zero_row_gpu_batch_with_log_stages_seals_on_a_lowered_limit`, `a_fuse_auto_pair_whose_prepared_stages_together_exceed_the_limit_seals_and_runs`; DEBUG_LOG_TESTS 18) ran on the RTX 5090 only (2026-12-10, `GUST_DEBUG=1`: debug_log 18 of 18; counted_limit and limits passed without the switch). The switch-off branch of the seal test runs in no gate (`debug_log` runs only under `Step::DebugGpu`, with the switch on); the switch-off evidence is the plain Gpu suite, which seals every batch through `seal_stages` with empty debug lists.
- m15.tex0: the blended `R32Float` test skips on a software adapter that lacks `FLOAT32_BLENDABLE` and fails on a hardware one; which branch it takes on lavapipe (run or skip) is unknown until a `--nocapture` run on lavapipe. Texel addresses of texture loads and stores of a compute kernel are checked under `GUST_DEBUG=1` since m15.texelchk (the list above); a pixel kernel's are not.
- m15.texsub and m15.texcap: the `Rgba16Float` store rounding is a D39 ledger row, a limitation and never a gate: the test prints, per level, how many channels equal nearest even, round toward zero and round up. On the RTX 5090 (Vulkan): level 1, of 64 channels nearest even 28, toward zero 64, up 1; level 2, of 16, 10, 16 and 7; level 3, of 4, 4, 4 and 1. So the store matched round toward zero on every measured channel. The 890M and the browser are unmeasured; on lavapipe the plain texture files pass in CI (gpu-software on 02c55299) and only the `f16` rounding counts are unread there. The twin rounds to nearest even, so the m15.texcap test holds the two to one `f16` ulp and prints how often the GPU rounded up; the nearest-`sample` replays at texel centres and the `Rgba16Float` carrier are the parts most likely to differ on another adapter. Since m15.dbgforms (RTX 5090, light merge gate) a level and a layer bound to a debug kernel run under `GUST_DEBUG=1` (`debug_capture_textures.rs`, a `test = false` file); `capture` with a level bound ran in m15.texcap (its three sub-resource tests).
- m15.texshare: the other-device observation (a texture of a second device of one adapter panics in wgpu's default handler at `create_bind_group`) was made on the RTX 5090 with wgpu 30.0.2; other backends may word or place it differently.
- m15.texpaths: the graph half of T5 (graph nodes that carry textures, the external node) is out of M15 and waits for a named consumer: the staged graph still refuses a texture or sampler parameter.
- m15.texfilter (slice S6, D400): open item of the slice (the generated host's `new` argument is now `filterable_layout`, m15.hostfilter, D413): a launch that binds a 32-bit float texture keeps the refusal for every linear sampler of the kernel.
- m15.pin2231 (the Slang pin move to 2026.23.1): check-artifacts, check-precompiled, check-difftest and the Gpu suite on the 890M with the new slangc and helper, and the gallery and examples GPU parts.

Native only (no browser form, and the D341 owed run is the 890M run alone): `encode_dispatch_indirect` and every test through it (indenc, indlen, texpaths, indcheck, dbg2a), graphs (dbg2c), and debug kernels, which wasm32 refuses (dbg2b when a stage is sealed, t1: Chrome and wasm32 are not covered).

Recorded here, not an 890M run: clippy under the switch (m15.t1, Q16.3 item 4): when this was written no gate or CI job ran clippy with `GUST_DEBUG=1`; since m15.dbgbuild (D407) `check-full` lints the debug test targets under the switch, and the rest of the workspace is still not linted under it (the survey is in the m15.dbgbuild item above). Land ran the clippy call of `DEBUG_ASSERT_CLIPPY` and workspace clippy under the switch once (builder-reported; the workspace call fails only on the refusals that the switch gives main too, GUST-E0762 and GUST-E0765, and on the errors that follow from them: E0433 in `shape-bench` module `px` and E0432 in `cargo-gust` `export_vector_tests.rs`). Fix round 1 repeated the `DEBUG_ASSERT_CLIPPY` call under the switch. Walker-life E0762 (pre-existing, not changed by m14.helpers1; nothing owed): the example's `compact` kernel indexes its own eight storage buffers, so it is a debug kernel through its own body and already hit E0762 on main. Its helper chain (`draw2`, `hash`, `mix`) has no divisor. The error shows twice in the lane log because the example instantiates `life_program!` twice; main's short-format log folded the two into one.

Inherited by the next texture slices (written by m15.texsub). **T3** (region transfers and a readback recorded in the caller's encoder) takes a `GpuSubTexture2d` where it takes a texture: a level is the unit of every call, its size is the level's own, and a whole chain is `Error::TextureSubresource`. **T1** (adopting a caller's texture): adoption refuses a texture with more than one mip level or layer (`TextureAdoption`, checks `mip levels` and `layers`), so an adopted texture is always one level and one layer (`subs: None`); its `level(0)` is the texture, the whole-chain refusal never fires for it, and the sub-resource host copies check its copy usages like the whole-texture ones. Adopting a caller's chain is not built. **T5** (the graph or hazard side): the identity of a texture binding is (texture, level, layer) (`Raw::Texture(&Texture, level, layer)`; a plain texture is (0, 0)), and a hazard edge or an alias check keyed by the texture alone would be wrong for levels.

### Owed in a browser (D341)

Owner: coordinator, when a page that opens its own device exists (the rows say "needs a page that opens its own device"; devlost needs an adopted device's loss; texshare needs a canvas texture). Nothing listed here has run in a browser.

- The browser halves of renderuse, bin1, fmt16, adsupport, devlost (D360), tex0 (D383), fmt16b (D388), texio (D399), texpool (D387), texsub (D391), texshare (D389) and texfilter (D400), and the render interop spike. The gallery's GPU part with its browser page needs both adapter locks, and `check-web` runs on both adapters (listed above).
- m15.texio: in the browser `read_texture_region_async` is the readback and `wait` does not exist.
- m15.fmt16b: whether `R16Uint` and `Rg16Float` render targets behave the same in Chrome is not measured.
- m15.texfilter: a page that opens the default device and samples a 16-bit float texture linearly (the slice mainly serves that device).
- Mip levels and layers (m15.texsub, T4) rest on a spike whose kill rule can still fire in Chrome or on lavapipe (D404); a refusal there sends T4 back to the proxy.

### Known downsides of `GUST_DEBUG=1` for generated kernels (m15.dbg1a, owner proxy ruling 3.1 and the Q14 follow-up)

Never read as "no working program starts failing". After m15.dbg1a a program that built and ran under the switch can
start failing, loudly and with a text that names the way out, at one of these:

- a release-profile build (no `debug-assertions`) with a `par_for!`, `#[gpu_fn]` or `gpu_task!` kernel that has a site (the const
  assert);
- a `par_for!` or `gpu_task!` with eight or more storage buffers (GUST-E0762);
- export mode, `GUST_EXPORT_DIR` with the switch (GUST-E0763);
- a wasm32 build (`Error::DebugUnsupported` at run time, as for a written kernel);
- a precompiled or strict-profile build (`GUST_PROFILE` native or web): a debug kernel has no precompiled artifact. The
  unchanged lane already refused a written debug kernel there (builder-reported: `GUST_DEBUG=1 cargo xtask
  check-precompiled` failed at the fixture's `vector_add`); the gate keeps running with the switch unset.

The kernels of `gpu_batch!` stages (a `gpu_task!` written inside the block included) are debug kernels under the switch since m15.dbg1c (step 1c of M15 item 1), unless the stage says `debug = "off";`; the syncs a batch generates for a deferred target stay plain kernels. The standalone `gpu_task!` is a debug kernel since m15.dbg1b.

### Provisional public API (D344)

Every public item added by a ruling of the owner's proxy, marked provisional until the later review that follows
Breeze (D344). New items are added here when they land; new things are added rather than existing signatures
changed.

The "Breeze call site" column came from one exchange with Breeze on 2026-12-10, by a grep of Breeze's code at 13:06Z, where macro expansions are invisible; it is still to be confirmed by Breeze. "yes (<crate> @<commit>)" names the Breeze crate that calls the item (bz-f1 moves to c11e7a30 next); "none (Breeze, 2026-12-10)" is Breeze's answer that it does not call the item; a row Breeze did not mention stays "none recorded". Breeze's pins predate many items, so "none" can mean "not available at that pin"; an item that only appeared in old compile probes does not count. ROADMAP says Breeze uses, on the raw tier, `#[gpu_module]` kernels, `dispatch_batch` and `encode_batch`, plus the bz-f1 frame prototype's `gpu_batch!`, textures and debug reports; generic kernels, column groups and device adoption are not called. The CHANGELOG names `encode_batch` with a typed call (m15.typedenc, adoption-frame friction 5), and NEXT_TASKS names caller resources in a batch (m15.callerres, friction 1) and a one-word control buffer (friction 4). The table is grouped by family; no row was dropped or reworded.

#### Batch and frames

| Item | Kind | Decision row | Date | Breeze call site | Note |
| --- | --- | --- | --- | --- | --- |
| `gust::batch::FrameRun::encode`, `gust::batch::Encoded` (`::submitted`) | method, type | D251 | 2026-11-23 | yes (bz-f1) | sealed frame's caller-encoder form (slice s2a2e) |
| `gust::batch::Batch::view`, `gust::batch::View` | method, type | D261 | 2026-11-24 | none recorded | stable GPU view of a batch input or stage result; read-only by documentation |
| `gust::batch::FrameTiming { Off, Frame, Passes }`, `Batch::frame_timing(level)` | type, method | D277 | 2026-11-26 | none (Breeze, 2026-12-10) | batch is built with a timing level |
| `gust::batch::FrameRun::time`, `gust::batch::FrameTime` | method, type | D277, D283, D288 | 2026-11-26 | none recorded | non-blocking frame time ticket; also resolves in the browser (D288) |
| `count(n);` clause of `gpu_task!` and `gpu_batch!` stages | macro clause | D278, D281, D285, D289 | 2026-11-26 | none (Breeze, 2026-12-10) | counted stage with indirect launch; amends the owner's D244 |
| `#[derive(GpuStruct)]`, `gust::GpuStruct` | derive, trait | D279 | 2026-11-26 | none (Breeze, 2026-12-10) | user struct as batch element |
| `scatter(&mut ..)` stage clause; `gust::ScatterMut` | macro clause, type | D290 | 2026-11-27 | none (Breeze, 2026-12-10) | scatter at a computed place; `ScatterMut` is exported and in the prelude but a user may not write it as a kernel target (E1024) |
| `atomic(&mut ..)` stage clause | macro clause | D296 | 2026-11-27 | none (Breeze, 2026-12-10) | atomic add/min/max at a computed place |
| `gust::Batch::deferred`, `gust::Batch::flush`, `gust::LastWriter`, `deferred(&mut t)` stage clause, `gust::batch::Error::Pending` | methods, type, macro clause, error variant | D298, D303 | 2026-11-29 | none (Breeze, 2026-12-10) | deferred writes; owner ruled the go-ahead (D297), proxy ruled the form |
| `#[derive(GpuEnum)]`, `gust::GpuEnum`, `gust::EnumWordError` | derive, trait, type | D270, D275 | 2026-11-25, 2026-11-26 | none (Breeze, 2026-12-10) | user enum as batch element; invalid word decodes as last variant |

#### Library operations (gust-algo)

| Item | Kind | Decision row | Date | Breeze call site | Note |
| --- | --- | --- | --- | --- | --- |
| `gust_algo::record::Recording` and `record::Operand`; owned plans `ReducePlan`, `ScanPlan`, `CountPlan`, `CompactPlan`, `SumWrappingPlan` | types, trait | D259 | 2026-11-24 | none (Breeze, 2026-12-10) | recording form; plans append to any GPU resource; D329 lets runs overlap |
| `gust_algo::batch::{Sum, SumWrapping, Min, Max, Reduce, Count, Scan, Compact}` (via `b.op(..)`) | types | D262 | 2026-11-24 | none (Breeze, 2026-12-10) | library ops inside a batch build block (there is no `gust::sum` function) |
| `gust_algo::batch::Host` and the hidden `gust::batch` op support (`Op`, `OpDraft`, `Outputs`, `Empty`) (hidden) | trait, types | D262 | 2026-11-24 | none (Breeze, 2026-12-10) | op trait gust declares and gust-algo implements |
| `gust_wgpu::HeadlessDevice::prepare_list`, `gust::CpuDevice::prepare_fn` | methods | D262 | 2026-11-24 | none recorded | public stage constructors that ops use |
| `gust_algo::bin` (`BinPlan`: `new`, `len`, `is_empty`, `cells`, `append`, `append_gather_{u32,i32,f32}`), `gust_algo::bin_kernels` (six kernels) | modules, type, methods | D351 | 2026-12-04 | none (Breeze, 2026-12-10) | binning by key; order inside a cell unspecified |

#### Device, buffers and the raw tier

| Item | Kind | Decision row | Date | Breeze call site | Note |
| --- | --- | --- | --- | --- | --- |
| `gust_wgpu::HeadlessDevice::encode_batch` | method | D251 | 2026-11-23 | yes (bz-x14 @6e3a84de; bz-f1 @74253d1b) | raw tier: encode a batch into a caller's `wgpu::CommandEncoder` |
| `gust_wgpu::EncodedJob` (`::submitted` -> `WgpuJob`) | type, method | D251 | 2026-11-23 | yes (bz-x14 @6e3a84de; bz-f1 @74253d1b) | job that becomes a `WgpuJob` once the caller reports its submission |
| `gust_wgpu::DeviceOptions::with_storage_buffers` | method | D280, D284 | 2026-11-26, 2026-11-27 | yes (bz-x14; stage 4 probe @6e3a84de) | more than 8 storage buffers; amends D84, same rule on wasm |
| `gust_wgpu::HeadlessDevice::precompile`, `gust_wgpu::Precompiled` | method, type | D293 | 2026-11-27 | yes (stage 4 probe) | create kernels ahead of use; content-keyed pipeline cache |
| `gust_wgpu::GpuBuffer::view_as`, `GpuVec::view_as`, `gust_wgpu::GpuBufferView`, `gust_wgpu::Error::BufferViewSize` | methods, type, error variant | D294 | 2026-11-27 | none (Breeze, 2026-12-10) | one buffer viewed as two element types |
| `gust_wgpu::GpuBuffer::as_binding` (and `GpuVec::as_buffer().as_binding()`) | method | D261, D330 | 2026-12-02 | none (Breeze, 2026-12-10) | live-length `BufferBinding`; D330 makes generated host text use it |
| `gust_wgpu::DeviceOptions::unchecked_kernels` (`unsafe`), `ShaderChecks`, `DeviceOptions::shader_checks`, `HeadlessDevice::shader_checks` | method, enum, accessors | D339 (D273 item 4) | 2026-12-04 | none recorded | recorded after the fact; owner asked for the track, no proxy row at build time |
| `gust_wgpu::PreparedBatch`, `HeadlessDevice::{prepare_batch, encode_prepared, submit_prepared}`, `gust_wgpu::PairedBatch` (`new`, `encode`, `submit`), `gust::DoubleBuffer` | types, methods | D349 | 2026-12-04 | none (Breeze, 2026-12-10) | batch prepared once and run every frame; two halves alternated; ping-pong state |
| `gust_wgpu::RenderUse` (`NONE`, `VERTEX`, `INDEX`, `INDIRECT`, `contains`, `is_empty`, `BitOr`, `BitOrAssign`), `GpuVec::{from_slice_with_use_on, zeroed_with_use_on, render_use}` | type, consts, methods | D350 | 2026-12-04 | yes (bz-x14) | vector bound directly as vertex, index or indirect-draw buffer |
| `gust_wgpu::HeadlessDevice::encode_dispatch_indirect`, `gust_wgpu::Error::IndirectArgsRange` | method, error variant | D354 | 2026-12-04 | yes (bz-x14) | indirect compute dispatch into a caller's encoder, native only; args in a `RenderUse::INDIRECT` `GpuVec<u32>` or a `create_indirect_buffer` buffer, at a byte offset; the text of the existing `Error::IndirectArgsLayout` is extended |
| (no new item) error order of an indirect dispatch's binding check; text and meaning of `gust_wgpu::Error::IndirectBindingLength` | behaviour | D357 | 2026-12-05 | none recorded | a binding without `independent_length` is refused first, whatever its length |
| `gust_wgpu::Error::DeviceLost`, `gust_wgpu::DeviceLostInfo`, `gust_wgpu::HeadlessDevice::lost`, `gust_wgpu::HeadlessDevice::note_device_lost` | error variant, type, methods | D360 | 2026-12-05 | none recorded | a lost device as a typed error; also changes existing calls on a lost device: `Error::DeviceLost` where `Error::Poll`, a silent `Ok` or a wgpu panic came before; `create_typed_buffer` panics with GUST's text |

#### Fusion

| Item | Kind | Decision row | Date | Breeze call site | Note |
| --- | --- | --- | --- | --- | --- |
| `fuse(on);` option of `gpu_batch!` | macro option | D299, D300 | 2026-11-29 | yes (bz-f1) | sibling fusion, opt-in |
| `cargo gust fusion` | cargo subcommand | D299, D303 | 2026-11-29 | none recorded | fusion report; gained `scatter` and `deferred` lines in D303 |
| `fuse(auto);` option of `gpu_batch!`; `gust::CpuDevice::fusing` | macro option, method | D306 (D305, D307, D310) | 2026-11-30 | none recorded | per-frame choice at 2^22 rows; `fusing()` runs fused always on the twin |
| Chains under `fuse(on);` (kept store; first store dropped when unnamed afterwards) | macro behaviour | D316, D320, D332 | 2026-12-01 to 2026-12-02 | yes (bz-f1) | no new name; changes what `fuse(on);` does (sanity check S3, S4) |

#### Macros, kernels and shared modules

| Item | Kind | Decision row | Date | Breeze call site | Note |
| --- | --- | --- | --- | --- | --- |
| `atomic_exchange` returning the old value in `#[gpu_module]` kernels | semantics of existing fn | D302 | 2026-11-29 | none recorded | `gust::atomic_exchange` is old; observing its result is the added form |
| `#[kernel(.., instances(name(T = Type), ..))]`; GUST-E0128 | attribute option, diagnostic | D312, D315 | 2026-12-01 | none (Breeze, 2026-12-10) | generic kernels by declared instances |
| `gust::Columns` (kernel parameter `Columns<K>`); GUST-E0129 | type, diagnostic | D314, D317 | 2026-12-01 | none (Breeze, 2026-12-10) | column groups, one storage buffer per field; generic form in D317 |
| `#[gpu_fn]` returning a flat tuple of 2 to 8; tuple results of `map`, `map_on`, `map_async`, `map_on_async`, `map_gpu`, `map_gpu_on` | language form, fns | D319, D324 | 2026-12-02 | none recorded | multiple-output map; owner asked for the item in D221, proxy ruled the form |
| `#[differentiable]` on a helper of a `#[gpu_module]`; GUST-E0770, GUST-E0818 | attribute, diagnostics | D353 | 2026-12-04 | none recorded | m15.adsupport: `[Differentiable]`, `[MaxIters(n)]` and float helper marks; no gradient call form yet (SEMANTICS section 22) |
| `gust::FileLine`, `gust::SourceFiles`, `gust::KernelDescriptor::source_files`, `gust::KernelDescriptor::with_source_files` | types, methods | D362 | 2026-12-05 | none recorded | a file index in the line table; export record schema 7 for a body from several files; unused by the macro until g1.inc |
| `#[gpu_module(lib)]`, `#[gpu_module(include(crate::path))]`, hidden `gust::__gust_import!` and `gust::__gust_refused!`; GUST-E0771, GUST-E0772 | attribute options, hidden macros, diagnostics | D364 | 2026-12-05 | none recorded | shared GPU modules within one crate, step 2a; E0773, E0774 and uniforms of shared structs follow in step 2b |
| GUST-E0773, GUST-E0774; `#[pad]` structs of a `lib` module usable as an importer's `Uniform<T>` | diagnostics, layout rule | D366 | 2026-12-05 | none recorded | shared GPU modules within one crate, step 2b; `check-share` and the R1, R2, R5 pins follow in step 2c |

#### Textures

| Item | Kind | Decision row | Date | Breeze call site | Note |
| --- | --- | --- | --- | --- | --- |
| `gust::texture::Format::{R16Float, Rgba16Float}`, markers `texture::R16Float`, `texture::Rgba16Float` (prelude), `TextureFormat::{quantize, encode, decode}` (provided, sealed trait) | enum variants, types, methods | D352 | 2026-12-04 | none (Breeze, 2026-12-10) | 16-bit float textures; stored f16, seen as f32; also changes existing items: `TextureFormat::BYTES` is the stored texel size (same value for the nine 32-bit formats), `Error::TextureFormat` can also come at compile or precompile, `Error::TextureUse` refuses `R16Float` with `STORAGE` |
| `gust_wgpu::GpuTexture2d::as_wgpu_view` (the texture's default view, for a raw render pass of the caller that samples it or renders into it); (no new item) the order contract on the encode paths: GUST tracks nothing across calls and reorders nothing, the caller's encoder order is the dependency order | method, documented behaviour | D383 | 2026-12-08 | none recorded | lane m15.tex0 (slice T0), `tests/textures_frame.rs` on the RTX 5090; the 890M and browser halves are owed (D341) |
| `gust_wgpu::GpuSubTexture2d` (a borrowed one-level one-layer sub-resource: `width`, `height`, `level`, `layer`, `uses`, `format`, `device_id`, `parent`, `as_wgpu_view`, `as_wgpu_texture`, and a `Resource` impl of kind texture), `GpuTexture2d::{sub, level, layer}` and `OwnedTexture2d::{sub, level, layer, mip_levels, layers}` and `GpuTexture2d::{mip_levels, layers}`, `HeadlessDevice::{create_texture_2d_with, write_subtexture, read_subtexture, read_subtexture_async}`, `Error::TextureSubresource { operation, reason }`; `gust::texture::{TextureOptions (moved here from `gust_wgpu`; `gust_wgpu::TextureOptions` stays as a re-export), TextureOptions::{with_mip_levels, with_layers, mip_levels, layers}, full_mip_levels}`, `gust::texture::SamplerOptions::mip_filter` (a new public field of the `#[non_exhaustive]` struct) with `SamplerOptions::with_mip_filter`; on the twin `gust::cpu::texture::CpuTexture2dSet` and `CpuDevice::{texture_2d_set, texture_2d_set_uncleared, texture_2d_set_poisoned}`; (no new item) the identity of a texture binding for the aliasing rule is (texture, level, layer), a whole chain or array is refused at bind and transfer with `Error::TextureSubresource`, a linear mip filter on the non-filtering layout is `Error::TextureFilter`, the pool carries the sub-view cache with an idle texture, and `GpuTexture2d`/`OwnedTexture2d` creation with levels and layers (the key already had both fields) | types, struct, methods, field, behaviour | D391 | 2026-12-08 | none (Breeze, 2026-12-10) | lane m15.texsub (slice T4), `tests/texture_sub.rs` on the RTX 5090 and `crates/gust/tests/textures_twin.rs`; the 890M and browser halves are owed (D341) |
| `gust_wgpu::{OwnedTexture2d, TextureOptions, TexturePool, TexturePoolStats, DEFAULT_TEXTURE_POOL_BYTES_MAX}` (the owned texture with `zeroed_on`, `uncleared_on`, `from_texels_on`, `read`, `read_async`, `write`, `as_texture`, `as_wgpu_view`, `as_wgpu_texture`, `device`, `device_id`, `width`, `height`, `uses`, `format`, and a `Resource` impl; the `#[non_exhaustive]` options builder with `new`, `with_uses`, `uses` and `From<TextureUse>`; the pool with `stats`, `set_max_bytes`, `clear`, `release_idle_size`), `HeadlessDevice::texture_pool`, `gust::cpu::CpuDevice::{texture_2d_uncleared, texture_2d_poisoned}` (twin-only poison constructor); (no new item) a private lease in `GpuTexture2d` and in `PreparedBatch` (a prepared batch holds the lease of every pooled texture it binds), the pool serves uncleared hand-outs only and a zeroed one is always a fresh creation, no hand-out makes a GUST submission | types, struct, methods, behaviour | D387 | 2026-12-08 | yes (bz-f1) | lane m15.texpool (slice T2), `tests/texture_pool.rs` and the unit test of `pool/texture.rs` on the RTX 5090; the 890M and browser halves are owed (D341) |
| `gust::texture::Format::Rg16Float` and `Format::R16Uint` (variants), the sealed markers `gust::texture::Rg16Float` and `gust::texture::R16Uint` (also in the prelude), `Format::has_storage_use`; the `gust-compute-wgpu` mapping to `wgpu::TextureFormat::Rg16Float` and `R16Uint`; sampled and render target only, `WriteTexture2D` and `StorageTexture2D` of them (and of `R16Float`) are GUST-E0731 | enum variants, types, const method | D388 | 2026-12-08 | none (Breeze, 2026-12-10) | lane m15.fmt16b (slice F-c'), `crates/gust-wgpu/tests/textures_16b.rs` on the RTX 5090; the 890M and browser halves are owed (D341) |
| `gust_wgpu::HeadlessDevice::adopt_texture_2d::<F>(wgpu::Texture) -> Result<GpuTexture2d<F>, Error>`; `Error::TextureAdoption { check, reason }` and `Error::TextureCopyUsage { operation, missing }` (`write_texture` and `read_texture` of a texture without `COPY_DST` or `COPY_SRC`); (no new item) an adopted texture has no pool lease and never returns to the pool, and has no twin | method, error variants, behaviour | D389 | 2026-12-08 | none (Breeze, 2026-12-10) | lane m15.texshare (slice T1), `tests/texture_adopt.rs` on the RTX 5090; the precondition "the texture comes from this device" is the caller's (a texture of a second device of one adapter panicked in wgpu at `create_bind_group`); the 890M and browser halves are owed (D341) |
| `gust::capture::{CaptureTextures, CaptureSamplers, TextureBytes}` (the device traits and the stored-bytes struct a device's texture copy returns), `Captured::texture::<F>(name)` and `Captured::sampler(name)`; the generated `capture` of a kernel with texture or sampler parameters now works (it returned `Error::Unsupported` before) and needs `CaptureTextures` (and `CaptureSamplers` with a sampler) of the device where it needed `CaptureDevice`: the one tightened bound, texture kernels only; `HeadlessDevice` implements both; a texture without `COPY_SRC` is `capture::Error::Read` with `Error::TextureCopyUsage { operation: "capture", .. }`; a texture store is a `texture_store` event in `trace_element` since m15.texstore (the texel and the value passed, before a 16-bit float format rounds it) | traits, struct, methods, behaviour, one bound | D393 | 2026-12-08 | yes (bz-f1, test and gust_dual builds only) | lane m15.texcap (slice T7), `tests/capture_textures.rs` and `tests/debug_capture_textures.rs` on the RTX 5090; the 890M half is owed (D341) |
| `gust_wgpu::HeadlessDevice::{write_texture_region, read_texture_region, read_texture_region_async, encode_read_texture}`, `gust_wgpu::EncodedTextureRead` (`submitted`), `gust_wgpu::PendingTextureRead` (`finish`, `wait`), `gust::cpu::texture::CpuTexture2d::{write_region, read_region}`; (no new item) `read_texture`, `read_texture_async`, `read_subtexture` and `read_subtexture_async` stage through the buffer pool up to the 64 MiB class (a lease taken and returned, `PoolStats::returned`) instead of a fresh buffer, an `EncodedTextureRead` dropped before `submitted` retires its lease | methods, type, behaviour | D399 | 2026-12-09 | none (Breeze, 2026-12-10) | lane m15.texio (slice T3), `tests/texture_io.rs` on the RTX 5090 and the region tests of `crates/gust/tests/textures_twin.rs`; the 890M and browser halves are owed (D341) |
| (no new item) a linear sampler, or a linear mip filter, over `R16Float`, `Rg16Float` or `Rgba16Float` textures binds on a device without `float32-filterable`; `Error::TextureFilter` stays for a launch that binds a 32-bit float texture | behaviour (a refusal narrows) | D400 | 2026-12-09 | none recorded | lane m15.texfilter (slice S6), `tests/texture_filter.rs` on the RTX 5090; the 890M and browser halves are owed (D341) |

#### Debugging and capture

| Item | Kind | Decision row | Date | Breeze call site | Note |
| --- | --- | --- | --- | --- | --- |
| `gust::debug::LaunchFault` (`non_exhaustive`, `IndirectCount { words, limit }`), `gust::debug::{LAUNCH_FAULT_SITE, KIND_INDIRECT_COUNT}`, `DebugReport::launch_faults`, run-time text GUST-R0006 | type, constants, field, diagnostic | D398 | 2026-12-09 | none recorded | m15.indcheck: a debug indirect launch records one extra one-thread check pass and reports a count above the device limit; a kernel with no debug descriptor is not checked |
| `gust_wgpu::DebugLaunch`, `gust_wgpu::HeadlessDevice::take_debug_launches` | type, method | D355 | 2026-12-05 | yes (bz-f1) | `gpu_assert!` reports per dispatch of a batch; `DebugLaunch` is `#[non_exhaustive]`; existing items change: `Error::DebugBatch` is no longer returned, `WgpuJob::wait` and a `wait_timeout` that returns `Complete` read the reports |
| `gust_wgpu::DebugLaunch::frame`; `gust::batch::BatchDevice::{frame_number, label_stage}` (defaulted, `#[doc(hidden)]`) | field, trait methods | D344 | 2026-12-10 | none recorded (the note names Breeze friction 7 and 8) | lane m15.dbgnames (Breeze friction 7 and 8): `frame` is the batch's own frame number from 1 for a `gpu_batch!` frame and `None` elsewhere; the line reads `batch B, frame F, dispatch D` only when it is set; a fused pair's `report.kernel` reads `fused(first+second) __gust_pf_<hash>::run`, so a tool comparing it with `qualified_name()` no longer matches fused kernels |
| `gust_wgpu::DebugLaunch::node` | field | D344 | 2026-12-10 | none recorded | lane m15.graphpos (D380, D403): `Option<usize>` (a `NodeId::index()`; `StagedGraph` is native only), `Some` for the reports of an executed `StagedGraph` (the node's `index()`, transfer nodes counted) and `None` elsewhere; a graph's line reads `batch B, node N, dispatch D`; `dispatch` keeps its meaning |
| `gust::batch::BatchDevice::seal_stages` (defaulted, `#[doc(hidden)]`) | trait method | D410 | 2026-12-10 | none recorded | lane m15.sealrb: called once by `build()` with the stages a frame at the built extents records (guard mask applied, unrequested spare sync and zero-row stages left out); the GPU device refuses an over-limit `GUST_DEBUG=1` read-back there as `Error::StageDevice` holding the `DeviceLimit`; a later resize or guard flip is judged per frame |
| `gust::debug::FaultKind`; `gust::debug::DebugFault` `#[non_exhaustive]` with `kind` and `args` (changed); `#[kernel(.., debug = "off")]`; GUST-E0764; run-time texts GUST-R0001, GUST-R0002 | enum, changed struct, attribute option, diagnostic, texts | D365 | 2026-12-05 | none recorded | index and zero-divisor checks under `GUST_DEBUG`; the one existing item changed in place rather than added beside (`DebugFault`, D313) |
| GUST-E0765 (a pixel kernel with an automatic check site under `GUST_DEBUG=1`) | diagnostic | D368 | 2026-12-06 | none recorded | restores D240 for pixel kernels; the own-index output write is not a site |
| `gpu_log!` (prelude), `gust::debug::{DebugLogSite, DebugLogLine, LOG_ARGUMENT_WORDS, LOG_WORDS, LOG_CAPACITY, LOG_BUFFER_WORDS, header_with_logs, initial_words_with_logs, decode_with_logs}`, `KernelDescriptor::debug_logs`, `with_debug_logs`, `DebugReport::{logs, log_attempts, has_logs}` and `DebugReport` `#[non_exhaustive]` (changed); GUST-E0775, GUST-E0776; texts GUST-R0004, GUST-R0005 | macro, types, functions, changed struct, diagnostics, texts | D369 | 2026-12-06 | none (Breeze, 2026-12-10) | `gpu_log!` steps 2a and 2b; cost and docs (2c) and the CPU twin's sink (2d) follow |
| `CpuDevice::{take_debug_reports, debug_reports_dropped}`; `gust::cpu::log_scope` and `gust::debug::TwinLogScope` (hidden, for the macro) | functions | D371 | 2026-12-06 | none recorded | the CPU twin's `gpu_log!` sink |
| GUST-E0777 (the reader of helpers missed a function the call graph reaches; cannot fire today); (no new item) `GUST_DEBUG=1` zero-divisor checks inside helpers, closures and methods; `DebugSite.file` names a `lib` helper's own file; E0765 and E0762 texts name the helper and its line; hidden `__gust_element` global | behaviour | D365, D368 | 2026-12-06 | none recorded | lane m14.helpers1 S2; an assert or `gpu_log!` in a helper stays GUST-E0761 / GUST-E0776; cost numbers in SEMANTICS 20 are builder-reported |
| `gust_wgpu::HeadlessDevice::debug_reports_dropped`; (no new item) `GUST_DEBUG=1` kernels on `submit_batch_read`, `encode_batch_read` (with `PendingRead::wait` and `finish`), `encode_dispatch_indirect` and `dispatch_batch_timed`; the device keeps at most 4096 untaken debug reports (`take_debug_launches`), dropping the oldest of an earlier batch | method, behaviour | D376 | 2026-12-06 | none recorded | lane m15.dbg2a (step 2a); `Error::DebugPath` stays, its text lists the new paths; timings under the switch measure the instrumented kernels |
| `debug = "off";` clause of `par_for!` (also parsed on `gpu_task!` and `gpu_batch!` stages; it has an effect on a standalone `gpu_task!` since m15.dbg1b and is inert on a `gpu_batch!` stage until 1c); `#[gpu_fn(debug = "off")]` (top level and inside a `#[gpu_module]`); the generated kernels of `par_for!` and `#[gpu_fn]` as debug kernels under `GUST_DEBUG=1`; GUST-E0764 for the new places; the generator spellings in GUST-E0762, GUST-E0763, GUST-E0777 and in the const assert text, the texts of `Error::DebugPath` and `Error::DebugUnsupported` naming the generator spellings, and a second compile-time check beside the strict-profile check (`gust::profile`'s own text is unchanged; ratified, proxy Q15; emitted only where the kernel's own `require_artifact(false)` is, so it fails only where that already fails) | macro clause, attribute argument, behaviour under the switch, diagnostic texts | D377 | 2026-12-06 | none recorded | `debug_generated.rs` under `GUST_DEBUG=1` on the RTX 5090; the 890M half is owed |
| (no new item) the kernel of a standalone `gpu_task!` as a debug kernel under `GUST_DEBUG=1` (reports read in `Task::dispatch` or the future `Task::submit` returns; the clause `debug = "off";` in front of its shape is its opt-out and now has an effect); the `Error::DebugPath` text adds `gpu_log!` | behaviour under the switch, diagnostic text | D378 | 2026-12-07 | none recorded | `debug_generated.rs` under `GUST_DEBUG=1` on the RTX 5090; the 890M half is owed; the stages of `gpu_batch!` stay `debug = "off"` until step 1c |
| `gust::batch::BatchDevice::frame_stages_begin` (defaulted trait method, called once per frame before its stages); (no new item) `GUST_DEBUG=1` kernels in the frame stages of a `gpu_batch!` (a library op's or a written kernel's dispatches, counted stages included, timed frames too): leased once at the seal, header resets before the passes and copies after, read at `Submitted::wait` or `finished` | trait method, behaviour | D382 | 2026-12-07 | none recorded | lane m15.dbg2b (step 2b); `Error::DebugPath` stays, its text lists the supported paths; the kernels `gpu_batch!` generates stay `debug = "off"` until step 1c |
| `gust::capture::Captured::trace_element`; `ReplayError::NotTraced`; `gust::trace::{ElementTrace, TraceEvent, TraceKind, TraceValue, MAX_EVENTS, ARRAY_SHOWN}` (re-exported from `gust::debug`; `ElementTrace` has `to_json`); the hidden `Captured::with_trace` and the `gust::trace::__*` support items (functions, `__Probe`, `__Shown`, `__NotShown`); (no new item) `GUST_DEBUG=1` adds the traced copy `__gust_trace_<kernel>` and a `TraceValue` impl for each struct and enum of a module and for each `GpuStruct` and `GpuEnum` derive | method, error variant, types, trait, constants, behaviour under the switch | D385 | 2026-12-08 | yes (bz-f1, test and gust_dual builds only) | lane m15.t1 (stage 3 Land); the display text is for people and not stable, the JSON fields (`kind` and the parts of each kind) are the provisional contract (m15.tracefield, 2026-12-10: `TraceKind::Store` gained `field`, and a store to a field of a buffer element adds a `field` key); no traced copy for `par_for!`, `gpu_task!` and `gpu_batch!` kernels (m15.gentrace, 2026-12-10: a `#[gpu_fn]` kernel is traced at kernel level, the scaffold's events at the `#[gpu_fn]` or enclosing `#[gpu_module]` attribute line; m15.fnbody, D409: the user function's body is traced too, a traced copy `__gust_trace_<fn>` whose events sit at the user's own lines and whose tail value is a `return` event, no new item), for a kernel with workgroup memory or a by-value parameter, or for a kernel whose portable body is a variant function; the 890M half is owed |
| `gust::capture::Captured::{trace_until_failure, trace_until_failure_in}` (`Result<Option<ElementTrace>, ReplayError>`; the bounded form takes `first` and `count` as linear element indices; no new type, no macro output) | method | D407 | 2026-12-10 | none recorded | lane m15.traceuntil (RTX 5090, light merge gate; D403 named it `trace_until`); the first element, in the twin's order without padding, whose traced replay panics, its `trace_element` trace; each element replayed alone over the captured state with one restore per element; the 890M half is owed |
| (no new item) the kernels of the stages of a `gpu_batch!` (a counted stage's two kernels included) as debug kernels under `GUST_DEBUG=1`, opt-out `debug = "off";` in front of the stage's extent; the syncs a batch generates (the list's and the spare one) stay plain; under the switch two stages with different debug settings are not fused, and a pair that would need a ninth binding is not fused (and is not GUST-E0762); GUST-E0762, GUST-E0763 and GUST-E0777 name the `gpu_batch!` spelling; `gust-algo`'s `tests/compact_split_flags.rs` kernels `split9` and `packed8` say `debug = "off"` (test file only) | behaviour under the switch, diagnostic texts | D386 | 2026-12-08 | none recorded | lane m15.dbg1c (step 1c); `debug_generated.rs` (five tests) and gust-algo's `debug_frame.rs` under `GUST_DEBUG=1` on the RTX 5090; the 890M half is owed (D341) |
| (no new item) `gpu_assert!` and `gpu_log!` accepted as statements in the body of a `par_for!` (a debug kernel under `GUST_DEBUG=1`, and `debug = "off";` keeps the asserts and logs of the body); the `GUST-E0763` text for a kernel with an assert or a log says to remove it; the `GUST-E0761` and `GUST-E0776` texts for a `gpu_task!` closure or a `gpu_batch!` stage name the `par_for!` way out | behaviour under the switch, diagnostic texts | D390 | 2026-12-08 | none recorded | lane m15.dbg1d (half 1, `par_for!` only; the closures of `gpu_task!` and the stages of `gpu_batch!` still refuse both macros); `debug_generated.rs` (four GPU tests and the CPU twin test) under `GUST_DEBUG=1` on the RTX 5090; not run by the lane: the 890M half (D341), the GpuRoute suite, and a standing switch-off twin test (none; the twin test ran once by hand without the switch, and the macro tests pin the switch-off Slang and module name) |

#### Errors

| Item | Kind | Decision row | Date | Breeze call site | Note |
| --- | --- | --- | --- | --- | --- |
| `gust::batch::Error::NotSubmitted` | error variant | D251 | 2026-11-23 | none recorded | ticket of a never-submitted frame |
| `gust::batch::Error::InvalidEnum` | error variant | D270, D275 | 2026-11-26 | none recorded | invalid stored word at ticket or `read` |
| `gust::batch::Error::ShapeMismatch` | error variant | D272 | 2026-11-26 | none recorded | set a shape parameter before writing buffers it sizes |
| `gust_wgpu::Error::DeviceLimit` (open-time refusal added by D280) | error variant | D280, D284 | 2026-11-26 | none recorded | adapter offers fewer than the requested n |

The roadmap agreed with the owner is in [ROADMAP.md](../ROADMAP.md). M0 closed on
2026-10-23 after a two-reviewer sanity check (D28): every M0 item is done; M0.15
(the CI `unit` job is a required check on `main`) followed on 2026-11-01. M1 (diagnostics) closed on
2026-10-23 (D33): M1.0 to M1.6 are done (per-item evidence in the roadmap), after a
sanity check by Fable and Opus (both "proceed with fixes") and the full validation
below. M2 (typed host API) closed on 2026-10-24 (D37) after a sanity check by Fable and
Codex (both "proceed with fixes") and `check-full` at `634a50e`. M3 (dual test builds) closed
on 2026-11-01 (D43) after a sanity check by Fable and Codex (both "proceed with fixes"), the
fixes in slice m3.h and `check-full` on a clean tree at `5971c12` (RTX 5090, 06:28-06:31Z).
M4 (build-time targets and distribution): plan adopted 2026-11-01 (owner-delegated) after a
Codex review (rework), two Opus re-reviews and three revisions; D44 (build profiles through
`GUST_PROFILE`), D45 (committed, re-verified artifacts), D46 (`cargo-gust` and the Slang pin)
and D47 (weak compare-exchange). M4 closed on 2026-11-02 (D73; close rows D68 to D72) after a sanity
check by Fable and Codex (both "proceed with fixes"), the fixes in slice m4.i and `check-full` at `27b342b`.
M5 (CPU target and evidence breadth): plan adopted early on 2026-11-01 (owner-delegated) after a
Codex review (adopt with changes) and one revision. D51 makes `cpu` a production profile with a
sequential contract, and D52 sets the rules for software-adapter evidence. M5 closed on
2026-11-02 (D76) after a sanity check by Fable and Codex (both "proceed with fixes"), the fixes in slice m5.f1 and
`check-full` at `7dd9c3d`. The M6 layout spike V1 (decision
C, a scratch probe on the RTX 5090) found:
- vec3 must be rejected in buffers;
- the matrix layout defaults differ between Slang's CLI and its API, so M6 pins column-major;
- `m * v` lowers to `mul`;
- uniforms take std140 padding.

M6 (language breadth I): plan adopted early on 2026-11-01 (owner-delegated) after an Opus review
(in the Codex slot), one revision and an Opus re-check. `m * v` ships in M6 through a
`__gust_mul` overload table, enabled only in modules that name a `Mat` type; the reflection
reader accepts schema 1 and 2, and the helper keeps schema 1 for scalar-only programs, so
committed artifacts stay byte-identical. The keyword and construct spikes and the pure-Rust math
types ran beside M4; M6 closed on 2026-11-02 (D86) after two sanity checks; its decisions are
D77 to D85, and slice m6.z2 (literal-local typing) follows m7.w.

M7 (GPU concepts in Rust) closed on 2026-11-04 (D126). MX (execution shapes and textures) closed on 2026-11-05 (D129)
after a sanity check by Fable and Opus in the Codex slot (both "proceed with fixes"), the fixes in slices mx.z and
mr.b3, and `check-full` at `27a461a`; a Codex confirming pass followed (proceed with fixes, nothing reopens MX; D132).
MR (the first public release): every slice is merged, the last mr.f, the fixes of the MR sanity check (Fable and
Codex, both "publish after fixes"; D135). The owner deferred the publish (2026-11-07, D148); `release/0.1` keeps
0.1.0 publishable. M8 (capability variants, 0.2.0; D136 to D147) is active: m8.d, m8.a, m8.w1, m8.b1, m8.w2, m8.f,
m8.b2, m8.s and m8.v are merged (merge `e11a3f0`; the 27 main gates on the merged tree on the RTX 5090, 16:29Z to
17:44Z; lavapipe green on every lane; main's CI green, ci 42397829562 and gpu-software 42397829548). The
`semver` job's first run reports B1 only (`KernelDescriptor` `#[non_exhaustive]`; nothing for gust-compute-wgpu).
Subgroup operations (m8.s): tests/subgroup.rs passed on the RTX 5090 at subgroup size 32 and on lavapipe at size 8
(run 42378261589); not run on the Radeon 890M. Local gates load a newer Vulkan validation layer (D149). The Slang
pin is 2026.21 (D150; spike SL21, slice m8.p, merge `b6d7c61`; 26 main gates green on the merge, 2026-11-08T01:07Z; lavapipe runs 42421531994 and 42427279802 green); `release/0.1` stays on
2026.20. The bump found test binaries that no suite or CI job runs (NEXT_TASKS, M8 follow-ups). Routing at
expansion is in (m8.r1, merge `b859af7`; 26 main gates green on the merge, 2026-11-08T06:13Z; lavapipe runs 42442568375 and 42448880812 green): the macro resolves each kernel's target from the `cpu`
profile, the route variable and the manifest's `routes`, and a CPU-routed kernel has no `GpuKernel` impl (D137,
amended). check-cpu-target E-j's flips now fail on a stale expansion: with the route's `option_env!` removed, the
gate failed. A release wasm32 build with no `GUST_PROFILE` and a CPU route builds (no E0752). Subgroup evidence
is in (m8.e, merge `e9150ad`; 26 main gates green on the merge, 2026-11-08T10:34Z; lavapipe runs 42461935960 and 42466622279 green). Measured first under a pre-registered rule (faster only when the
subgroup form's slowest of three interleaved runs beats v1's fastest), the subgroup sum was faster in none of six
cells (RTX 5090 and Radeon 890M, Vulkan, 1e6 to 1e8 elements), so it ships as `gust_algo::evidence`, outside the
variant set, and the shipped `sum` is unchanged. check-difftest now runs a `dev+subgroups` batch whose results must
report the profile's capabilities and whose records must equal the `dev` batch's byte for byte (RTX 5090 and
lavapipe); `examples/subgroup-reduce` is the strict `native+subgroups` proof. The routing
driver is in (m8.r2, merge `5238deb`, D151; 27 main gates green on the merge, 2026-11-08T15:17Z; lavapipe runs 42486455270 and 42487784359 green): `cargo gust build|check|run|test` read `gust.toml`,
validate it against `cargo metadata`'s declarations, set one route variable per declared tag and write
`routes.json`. check-routing measured the rebuild in both directions (with the route tracking removed, the
unset-to-set flip failed) and ran its GPU case on the RTX 5090; the CI `routing` job runs the GPU-free cases. Not
covered in the first round: its rc lines were deleted (the stop-rule logs remain), and check-dual ran
`--check-only`; the fix rounds ran check-dual in full. The tidy pass's code half is in (m8.x1, merge
`c245266`; 27 main gates green on the merge, 2026-11-08T20:07Z; pull request CI 42511073744 and lavapipe 42511073531 green on a630103): Unit runs gust-compute's `pixel_twin`, `textures_twin`, `parallel`, `toolchain`
and doc tests and cargo-gust's tests; Slangc runs the helper-backed cargo-gust tests and `testdata::variant`
under `dev+subgroups`, requiring each named test and the capability line; `--suite Gpu --profile` also runs
gust-algo; check-examples builds `subgroup-reduce` under plain `native` and runs its recompile check; `targets = []`
is E0753; the difftest result format is 7. Their first Linux run (a draft pull request, nevermemo/gust#4) failed
two cargo-gust tests that judged Windows paths; both were fixed in test code. The builder once moved round 0's rc
file aside, so lines of a superseded batch are lost; every final gate has its line. The prose half is in (m8.x2,
merge `4219bb5`; 27 main gates green on the merge, 2026-11-09T00:17Z; pull request CI 42532267792 and lavapipe 42532267814 green on a1f91ca): README, ARCHITECTURE, SEMANTICS, DIAGNOSTICS, AGENTS.md,
VALIDATION, DIFFTEST, RELEASE.md, NEXT_TASKS and the seven skills describe M8 as built; CHANGELOG 0.2.0 carries the
semver report (one break, B1, in two parts) and the compatibility list (113 manifests on `release/0.1`: 94 unchanged,
4 derived-only, 15 changed, each built by a main gate). The Opus review (0/3/13, re-check MERGE) found stale counts
and a NEXT_TASKS pointer to an item never filed; both fixed. D152 corrects D138's licence wording.

- M8 close records (M8 plan §4 row "close"; 2026-11-09; D153). (i) `cargo xtask check-full` passed at `2f96e69`
  (2026-11-09, 05:11 to 05:53Z, NVIDIA GeForce RTX 5090 / Vulkan, driver 610.88, Slang v2026.21; clean tree), with the
  `dev+subgroups` Gpu step m8.z added; `check-full` and `check-release --check-only` had also passed on the first
  closing candidate `c0c89c1` (00:21 to 01:12Z). (ii) The 27 main gates passed on the m8.z merge `2f96e69` (03:50 to
  05:10Z). (iii) Linux and lavapipe: main CI 42569921459 green on `2f96e69` (attempt 3; attempts 1 and 2 failed in the
  slang job on GitHub release-download 504s), pull request CI 42557064111 green on its rerun on `62ea3b4`, and
  gpu-software run 42569921556 green on `2f96e69`. (iv) The sanity checks, Fable (plans/m8/sanity-fable.md) and Opus in
  the Codex slot (plans/m8/sanity-opus.md; Codex was out of quota until 05:37Z), both said "proceed with fixes"; Codex's
  confirming pass on `2f96e69` (plans/m8/sanity-codex.md) said the same, found S1 to S4 closed by m8.z and one new item,
  filed in NEXT_TASKS: E0751's invocation product can overflow. Nothing reopened M8. Opus found what Fable missed:
  `cargo gust` inferred the profile from its command line only, so a target from cargo config or a custom profile could
  route a kernel for the wrong profile silently. (v) Slice m8.z (merge `2f96e69`; Opus review 0/3/6, re-check MERGE)
  fixed it with `GUST_ROUTED_PROFILE`, checked in the code the macro writes for a routed module after a measurement
  (with the check in `gust`'s build script a plain-cargo/driver switch recompiled three crates in the routing fixture,
  `gust` among them; in the macro's output two), added check-routing's `guard` case through the real driver, restored
  the flip's unset-to-set mutation proof, ran the two never-run subgroup broadcast forms on the RTX 5090 and lavapipe,
  put the `dev+subgroups` Gpu suite (gust-algo included) into `check-full`, and named the E0745 subgroup-name break in
  CHANGELOG.
- M9 (language breadth II) began 2026-11-09.
- m9.0, the fixes M8's last sanity pass filed (merge `65e6bac`; Opus review MERGE AFTER FIXES 0/1/4, re-check MERGE).
  E0751 multiplies the workgroup dimensions in `u128` (a UI fixture pins the exact product; a `u64` mutation panicked
  as Codex predicted); the other workgroup arithmetic was audited and none can panic. The routed-profile guard refuses
  a `GUST_ROUTED_PROFILE` that is not a profile, empty included; a rustc probe in the coordinator's work area showed
  two routed modules in one crate each refuse a mismatch (not a repository test). The web-server test reads the
  server's own listener state (20 of 20 loop runs; a `stop()` that does not stop fails it). SEMANTICS, CHANGELOG,
  README and the rustdoc now say the two m8.z broadcast forms ran on lavapipe (gpu-software run 42573264225,
  `dev+subgroups` step, size 8). Gates: 27 main gates green on the merge, 2026-11-09, 11:31 to 12:52Z; pull request CI
  42608293459 and 42609507515 and lavapipe 42608293727, 42609507406 and 42608290355 green on the lane.
- The M9 plan (Revision 1.2, Fable; Codex review REVISE, re-check REVISE 2/2/1, the last items checked by the
  coordinator) is adopted as D154 to D164.
- m9.s0, the Slang and naga probes (report in the coordinator's work area; slangc 2026.21, the naga of wgpu 30.0.1,
  spirv-val). P1 to P7 came out A: methods (`[mutating]`, `static`), enums lowered to `switch`, tuples, arrays as
  values and in buffers, interfaces and generics compile and validate on WGSL and SPIR-V, and the runs that executed
  match hand-computed values on both; P7 also showed that Slang accepts a barrier or subgroup operation inside a
  callee under divergent control without a diagnosis, so the macro stays the authority (D154). P8 (lambdas) came out
  B. P9's measured evaluation order fits no pre-registered outcome exactly and confirms the E0421 refusal (a `for`
  bound that calls a `&mut self` method). P10 came out C for the schema-3 reflection helper, which refuses arrays,
  so the helper's array arm was pulled ahead as m9.r2h.
- m9.r2h, the helper half of slice r2b (merge `80a0cf9`; Opus review MERGE AFTER FIXES 0/4/7, re-check MERGE 0/0/3).
  The reflection helper's schema 4 reports an array's element count, element stride and element type instead of
  refusing it; arrays in a constant buffer are still refused; the reader bounds-checks stride, alignment and size;
  schema-3 documents keep their bytes, and cargo-gust and xtask accept helper schema 3 and 4. The array tests fail on
  a schema-3 helper unless `GUST_REFLECT_SCHEMA3_COMPAT=1`, so CI's green run (pull request CI 42662678984, lavapipe
  42662658567) used the schema-4 helper it built with g++ from the lane's source, the first g++ build of the helper.
  27 main gates green on the merge with the schema-4 helper, 2026-11-09, 17:52 to 19:00Z.
- m9.a1, methods minimal (merge `cd44fa5`; Opus review MERGE AFTER FIXES 2/3/6, re-check MERGE 0/0/2). `&self` methods
  in `impl` blocks on module structs lower to Slang struct members (`self` to `this`, and a user `this` is renamed so
  it cannot shadow the receiver). A method call on a storage, uniform or workgroup place is E0333 (fixture X1,
  pre-registered by m9.s0, gives exactly one error); a texture receiver is E0735; E0121 and E0328 cover unknown
  impl targets and reserved names. The GPU test's expected values are hand-written and ran on the RTX 5090. Pull
  request CI 42669427301 and gpu-software 42669427276 green; 27 main gates green on the merge, 19:01 to 20:12Z.
- m9.h1, the routed device handle (merge `b4ddc53`; spike m9.h outcome A; Opus review MERGE AFTER FIXES 1/5/8,
  re-check MERGE 0/0/5; D165). `gust::routed::RoutedDevice` runs each kernel on the target its build resolved: the
  macro emits `impl Routed for K { type Side = OnGpu | OnCpu }`, so a route flip in gust.toml no longer changes call
  sites. It is additive (explicit-device calls are unchanged), `gust` still does not depend on `gust-wgpu`, and it is
  not built on wasm32. A GPU-routed kernel on a handle with no GPU returns `Error::NoGpu` before any copy or write;
  a buffer from another handle is `Error::ForeignBuffer`. Storage buffers only, synchronous, whole-buffer copies
  when a call changes side (NEXT_TASKS lists what remains). Pull request CI 42682136785 (all 10 jobs, wasm
  included) and lavapipe 42682128305 green; 27 main gates green on the merge, 2026-11-09, 20:14 to 21:28Z.
- m9.a2, methods II (merge `4f477ad`; Opus review MERGE AFTER FIXES 2/3/6, re-check r1 MERGE AFTER FIXES, re-check
  r2 MERGE). `&mut self` methods lower to Slang `[mutating]` members on local places, `self` by value and associated
  functions (`static`), `Self`, several `impl` blocks and methods calling methods are accepted. A conservative,
  name-based call graph refuses recursion (E0120, D162). The reviews found three evaluation-order bugs by hand,
  where the GPU and the CPU twin would silently disagree; each is refused rather than reordered (no golden moved):
  E0421 covers a `&mut self` call in a `for` bound, in the place of `=`/`op=`, in the value of `/=`, `%=` or `^=`
  on an indexed place (Slang lowers these through an `inout` helper that copies the place first) and in the value
  of a matrix-module `*=`; `self` used as a value in a `&mut self` method is E0116. 27 main gates green on the
  merge, 2026-11-09, 23:23Z to 2026-11-10, 00:41Z (GPU pin 422/39).
- m9.r1m, the measurement before the array impls (report in the coordinator's work area): 39 `GpuPod for [T; N]`
  impls (1 to 32 and the powers of two to 4096) cost nothing measurable (the median build of gust-compute was
  0.38 s faster with them, inside 1.34 s of noise), so the set stays at 39 and no blanket impl is needed.
- m9.r2b, the runtime half of fixed-size arrays in buffers (merge `ea13399`; Opus review MERGE 0/2/6, fixed;
  re-check MERGE 0/0/3; D159). `TypeLayoutKind::Array` and `TypeLayout::array`, the 39 impls, a compile-time
  element rule with one message per failing condition, std140 arrays refused (E0215), the reflection cross-check
  and gust-wgpu's binding checks for arrays, and a Reflect test against the schema-4 helper. Additive
  (`TypeLayoutKind` is `#[non_exhaustive]`). The macro half (a `#[gpu]` module naming an array) is m9.r2a, which
  must carry a GPU round-trip of an array. 27 main gates green on the merge, 2026-11-10, 00:42 to 01:59Z (pin
  423/39).
- m9.e1, user enums and the statement `match` (merge `0f9bc16`; Opus review MERGE AFTER FIXES 0/4/8, re-check
  MERGE 0/0/2; D157). Field-less enums with a `u32` or `i32` repr and literal discriminants lower to Slang
  `enum E : uint|int`; a statement `match` lowers to `switch`, and every enum `match` without `_` ends in
  `default` (rustc's exhaustiveness makes that sound, and the WGSL path needs a taken case). Enums in fields,
  buffers, uniforms, workgroup memory, `Option` or `Result` are E0211 (an invalid bit pattern could reach a
  `switch`); guards E0418, bindings E0521, `break`/`continue` aimed at an outer loop E0417 (Slang's `break` binds to
  the `switch`). Fixture X2 (`return` in an arm of a barrier kernel) is exactly one E0415 as pre-registered. Slang
  evaluates the scrutinee once and `==` on two calls left to right, as Rust does. PR CI and lavapipe 42732814709
  green; 27 main gates green on the merge, 2026-11-10, 04:40 to 06:01Z (pin 425/40).
- m9.d1a, the difftest learns methods (merge `cce661d`; format 8; D166; Opus review MERGE AFTER FIXES, re-check
  MERGE). Its first review found that the order-sensitive shapes the methods reviews had found by hand were
  almost never generated; the fix round biases the generator toward them and pins that each is reached. 27 main
  gates green on the merge, 2026-11-10, 06:55 to 08:16Z (pin 425/40).
- m9.e2, the value-form `match` and integer-literal patterns (merge `f6b6156`; Opus review MERGE AFTER FIXES
  0/3/4, re-check MERGE 0/0/2). A value `match` is accepted as the initializer of a typed `let` and lowers to
  `T x;` and a `switch` whose arms assign `x`; in any other position it is E0419 (the review found the tail of a
  function still gave E0518; fixed). 27 main gates green on the merge, 08:18 to 09:50Z (pin 427/41).
- m9.f1, `__gust_keep` for method-call arguments (merge `b2d6826`; Opus review MERGE 0/1/4, re-check MERGE
  0/0/2). The difftest m9.d1b found it: `v.m(a < b, c)` failed in slangc (undefined `__gust_keep`) because a
  text scan that decided whether to define the helper had no method-call arm. The fix removes the scan: the
  emitter records each use as it writes it, and the kernel gets the helper exactly when it is used, so a new
  list form (tuples, arrays) cannot drift from the definition. 27 main gates green on the merge, ending
  17:14Z after a rerun (the first run was stopped for an owner quiet window; pin 433/41).
- m9.t, tuples (merge `8a69d82`; Opus review MERGE AFTER FIXES 2/3/7, re-check MERGE 0/0/3). Two to eight
  elements in locals, parameters, helper and method results and method arguments; `t.0`, element assignment,
  `f().1` and destructuring `let`; lowered to Slang `Tuple`, `makeTuple` and `._N`, elements in Rust's order
  (11 cases measured on the GPU). The review found a reserved-prefix binding in a destructuring that captured a
  renamed local (a wrong value, no error; now E0901) and resources as tuple elements (now E0212). Tuple
  comparisons stay refused (E0213, "not supported yet"); slangc 2026.21 lowers them with Rust's semantics, the
  basis for a later slice. 27 main gates green on the merge, ending 18:37Z (pin 435/42).
- m9.d1b, the difftest learns enums and `match` (merge `ccc829e`; format 9; Opus review MERGE AFTER FIXES
  2/5/7, re-check MERGE). A slangc build failure is a shrinkable mismatch, and the harness crate's fmt, clippy
  and tests are gates. Wide run after m9.f1: seeds 1 to 64, 1 024 programs (192 enum programs), 0 mismatches in
  `dev` and `dev+subgroups` on the RTX 5090. Lavapipe failed twice on an Ubuntu snapshot outage (502/503 on the
  Mesa install), green on rerun. 27 main gates green on the merge, ending 19:59Z (pin 435/42).
- m9.r1, arrays as values (merge `6d8ec45`; Opus review MERGE AFTER FIXES 1/3/5, re-check MERGE 0/0/2).
  Typed `[T; N]` locals, parameters, results and arguments; literals, single-evaluation repeats, `a[i as usize]`
  (lowered to `uint(i)`), element and compound element assignment, `.len()`; E0216, E0217, E0334. The review
  confirmed a silent wrong-value bug on main since m9.a2: Slang 2026.21 reads an indexed place's index before
  the assigned value, Rust the value first, so `out[c.n] = c.next()` stored at the old index. E0421 now refuses
  every indexed place (storage, workgroup, field of an index, every operator) whose index the value can change.
  The earlier claim that it matched Rust came from the `slangc` on PATH (13.1), not the pin. An order audit of
  every other claim (plans in the coordinator's work area) found them sound and GPU-pinned. 27 main gates green
  on the merge, ending 01:52Z on 2026-11-11 (pin 437/43).
- m9.d1c, the difftest learns value `match`, integer patterns and tuples (merge `c0d5d27`; format 10; Opus
  review MERGE AFTER FIXES 0/4/6, re-check 1/0/4 docs only, fixed in the lane). The tuple element-set shape now
  writes an order the GPU can show (a compound set of a tuple element's field with a `&mut self` call on that
  element), with a mutation that fails the batch pin; the static filter's compound-set rule covers every space.
  Wide run seeds 1 to 64: 1 024 programs, 0 mismatches. 30 main gates (27 plus the harness crate's fmt, clippy
  and tests) green on the merge, ending 03:29Z on 2026-11-11 (pin 437/43).
- m9.r2a, arrays in struct fields and storage buffers, the macro half (merge `f8fef97`; Opus review MERGE AFTER
  FIXES 1/4/7, re-check 0/1/2, re-check 2 MERGE 0/0/2). `[T; N]` fields lower to `T a[N];` and `Storage<[T; N]>`
  elements to `RWStructuredBuffer<T[N]>`, N in the 39 `GpuPod` lengths (E0216); E0214 for Vec3/UVec3/Mat3 elements,
  E0215 for arrays in uniforms. The review found a `.len()` of a field or element receiver that dropped the
  receiver's side effects on the GPU (now E0306 when the receiver runs code). The helper, the Layouter and Rust
  agree for every admitted type (the helper is cross-checked on the fixture). GPU round-trip on the RTX 5090 and
  the twin; stored arrays do not yet build through the precompiled path. 30 main gates green on the merge, ending
  07:24Z on 2026-11-11 (pin 439/44).
- m9.d1d, the arrays difftest, format 11 (merge `c4a35ba`; Opus review MERGE AFTER FIXES 1/4/6, re-check 1
  MERGE AFTER FIXES 0/3/3, re-check 2 MERGE 0/0/4). It generates m9.r1's arrays as values (literals, repeats,
  reads, `.len()`, sets and compound sets, copies, array arguments and results, element method calls, the indexed
  output store). Its first wide run found an NVIDIA shader-compiler defect (D168): a uniformly filled local array
  with an identity write-back at a dynamic index reads element 0 as 0 on the RTX 5090 (driver 610.88) through Vulkan
  and D3D12 (D169 corrects this: the D3D12 result held only for that program under debug flags); the Radeon
  890M is correct; GUST's Slang, slangc's WGSL and naga's SPIR-V are correct. The generator
  avoids the trigger per operator (a non-identity operand for `+ - ^ * / << >>`, a literal index for `|= &= %=` and
  for element calls on uniformly filled arrays); DIFFTEST.md documents the hole. Four order and copy mutations each
  fail their named test; N6 gives validation failures a shrink identity. Wide run seeds 1-64: 1024 programs, 0
  mismatches in dev and dev+subgroups. Lavapipe then showed a latent harness bug it exposed: with `--shapes
  grid,pixel` the rebuild after setting aside refused `k_px` kernels reused the export directory, so the first
  build's shifted `.kernel.json` records were refused as GUST-E0712; the harness now discards them first (merge `bb83d74`; Opus re-check MERGE 0/0/4). The main gates run the grid shape only, so lanes touching the difftest
  also run `check-difftest --seeds 1-2 --shapes grid,pixel` before merging.
- m9.c, non-capturing closures (merge `ab19167`; Opus review MERGE AFTER FIXES 1/3/5, re-check MERGE 0/0/3).
  `let f = |x: T, ..| -> R { .. };` called as `f(a, b)` lowers to a hoisted free Slang function
  `__gust_cl_<owner>_<n>` (D160); captures, `move`, closures as values, untyped, unit and nested closures are refused
  (E0329 to E0332). The review found a missed capture: a local named like a helper, read as a value in a closure
  body, reached slangc (loud, no wrong value); the scan now exempts helper and dialect names only as callees, and a
  22-row capture table pins it. Argument order matches Rust on slangc 2026.21 and is pinned on the GPU, with
  by-value array and struct parameters. 30 main gates green on the two merges, ending 13:53Z on 2026-11-11
  (pin 441/45).
- m9.d1e, the closures difftest, format 12 (merge `13d2651`; Opus review MERGE AFTER FIXES 1/3/2, re-check
  MERGE AFTER FIXES 0/3/5, doc fixes verified). It generates m9.c's closures in kernels, helpers and methods, with
  order shapes that count only where the order or the copy is observable; three mutants (right-to-left arguments,
  by-reference parameters, a memoised body) each change 81 to 92 of 128 batch programs and fail a named test. Its
  wide run found the D168 NVIDIA defect outside D168's recorded envelope (a length-4 array after a dynamic store
  and a copy); the investigation widened it (D169) and the generator's guard now covers every local array of every
  length. Wide run seeds 1-64: 1024 programs, 0 mismatches in dev and dev+subgroups. 31 main gates green (the
  pixel shape added), ending 01:39Z on 2026-11-12. With m9.d1e every phase-1 lowering has difftest coverage.
- Phase-1 checkpoint (m9.k), 2026-11-12. Plan Revision 1.3 (coordinator; Fable review ADOPT WITH CHANGES, all
  findings applied) records phase 1 against the plan and details phase 2. Merged: methods (a1, a2), enums (e1,
  e2), tuples (t), arrays (r1, r2h, r2b, r2a), closures (c), plus m9.0, h1, f1 and r1m. Each lowering has its own
  difftest format (8 to 12, D166), each wide run 0 mismatches after the D168/D169 guard. Since `89f02c5`: Slang
  goldens 22 to 30, UI fixtures 134 to 212, SPIR-V golden sets 13 to 21, eight m9 GPU test files, GPU pin 441/45,
  main gates 27 to 31 steps. The d1 kill rule fired twice (D168, D169): an NVIDIA driver defect, recorded as a
  limitation; a user's correct program can still compute wrong values on the RTX 5090 through the WGSL route.
  Open GUST defects, none a phase-2 premise: the constant over-wide shift (m9.shift building), stored arrays
  through the precompiled path, an atomic-index order form, review nits. Phase 2's premise (P5, P6, P7 = A on the
  current pins) stands; phase 2 is g0 (probes P11 to P18), g1 (traits, E0126 new), g2 (generics), d2 (format
  13), x. Not measured: the Radeon 890M and lavapipe for most slices, a browser check, usage per slice. The
  go/no-go (D170) is the owner's call. The owner chose Go with a driver lane (D170, 2026-11-12).
- m9.shift (merge `bedb1de`; Opus review MERGE AFTER FIXES 1/2/5, re-check MERGE with three nits): GUST-E0335
  refuses a constant shift amount outside 0..32 (`x << 34u32`, `x >>= 40`, through parentheses, unary minus and
  `as u32`/`i32`/`uint`/`int` casts), as rustc's `arithmetic_overflow` does when building; before, the macro
  passed it and naga rejected the WGSL. Run-time amounts still mask on the GPU. Gap, documented: an amount the
  macro does not see as a literal (a `let` local, a literal sum, a float cast) passes, slangc folds it and naga
  rejects it (loud, not a wrong value). Five UI fixtures (pin 217), a unit test. 31 main gates green, ending
  06:18Z on 2026-11-12 (pin 441/45).
- m9.sen (merge `92e8312`; Opus review MERGE AFTER FIXES 0/3/4, coordinator re-check MERGE with one nit): the
  D168/D169 expected-failure GPU sentinel, `crates/gust-wgpu/tests/driver_sentinel.rs`, the first piece of D170's
  driver lane. Three `#[gpu]` kernels follow the investigations' shapes (D168 with N=3 and N=5, D169's length-4
  copy); the expected values are hand-written. Only the measured device (NVIDIA, Vulkan, a name containing
  "RTX 5090") expects the defect's values: if it computes Rust's values or anything else, the test fails once,
  after printing every program's verdict, and says to re-measure before removing the difftest guard
  (`Gen::guard_set`, `scan_driver_hole`). Another NVIDIA adapter or backend passes on Rust's values or the
  defect's with a note to record the result; every other adapter expects Rust's values. Measured: RTX 5090
  (610.88) defect values on all three, Radeon 890M and lavapipe (CI) Rust's values. 31 main gates green, ending
  12:14Z on 2026-11-12 (pin 442/46).
- m9.pa (merge `28eaf73`; Opus review MERGE AFTER FIXES 0/3/4, re-check MERGE AFTER FIXES 1/1/2, coordinator
  re-check MERGE): kernels whose buffer element is or holds a fixed-size array build through `cargo gust build`
  and run from their precompiled artifact, closing m9.r2a's S4. The record gains an `array` layout kind, the fill
  reads it from the reflection (a nested array or a stride other than the element size is refused), and record
  schema 1 stands (D171). Evidence: four GPU tests on precompiled fixtures with hand-written values; export
  cross-check tests on three macro-written array records, a null record filled from reflection and five tampered
  layouts; the macro's array layouts checked against Rust's `size_of`/`align_of`/`offset_of!`. The re-check
  caught `testdata/array` without `* -text` (a CRLF checkout would have broken the stored hashes); fixed. 31
  main gates green, ending 17:52Z on 2026-11-12 (pin 446/46).
- m9.g1 (merge `6c875d6`; Opus review MERGE AFTER FIXES 1/4/7, re-check MERGE): traits with static dispatch. A
  trait whose methods have a receiver and no body lowers to a Slang `interface`, each `impl T for S` (a module
  struct or field-less enum) to an `extension S : T`; method calls and the path forms `T::m(&s, a)`, `T::m(s, a)`,
  `<S as T>::m(..)` are accepted (path calls rewritten to `s.m(a)` for validation and Slang only; the CPU twin keeps
  them). Default bodies, associated items, supertraits, generic traits, `&mut self` on an enum (GUST-E0124), a
  receiver that is not a place (E0126), `dyn`/`impl Trait`/a trait as a type (E0218, new) are refused by name.
  Argument order matches Rust on slangc 2026.21 (a by-value `self` copied first, then left to right; `Mix::mix`
  gives (x+1)*1000+12, the wrong order +21). Evidence: fixture `traits.rs` with golden Slang and SPIR-V, the GPU
  test `m9_traits.rs` with hand-written values on the RTX 5090 and the twin (an inherent method calling trait
  methods, array parameters, tuple results), a UI fixture per refusal. No existing golden changed. 31 main gates green,
  ending 23:18Z on 2026-11-12 (pin 448/47).
- m9.p (merge `48b3bf3`; Opus review MERGE AFTER FIXES 2/5/4, re-check MERGE): the Slang pin is 2026.22 (D173).
  The committed artifacts carrying the compiler tag are regenerated (no `.wgsl` or SPIR-V byte change); the pin
  prose, the SEMANTICS statements made of the current pin, and the D46 licence audit follow. Evidence: SL22's
  131/131 identical goldens and the traits golden; the D167 order probes and the GPU order tests unchanged. The
  review caught licence listings truncated by a `head` in the pipeline (counts corrected; verdict unchanged) and
  that m9.g1 had not run on 2026.22 (it does, unchanged). 31 main gates green on 2026.22, ending 02:56Z on
  2026-11-13 (pin 448/47).
- m9.g2 (merge `4090483`; Opus review MERGE AFTER FIXES 1/4/6, re-check MERGE): generic helpers and inherent
  methods whose type parameters are bounded by module traits (`T: A`, `T: A + B`, inline or `where`), lowered to
  Slang generics constrained by the interfaces. Refused by name before slangc: turbofish and uninferable `T`
  (E0123), a parameter with no module-trait bound or std bounds only (E0125), generic trait methods (E0124),
  `impl<T>` (E0114), and generic names that collide with items or built-in id types (E0328). The review's must-fix:
  an unbounded `T` could be a primitive inferred from an unsuffixed literal, bypassing D86; now refused. Evidence:
  fixture `generics.rs` with golden Slang and SPIR-V, ten UI fixtures, the GPU test `m9_generics.rs` with
  hand-written values on the RTX 5090 and the twin, including side-effecting argument order through a generic
  method. No existing golden changed. 31 gates green on 2026.22 on the lane's tree, ending 09:46Z on
  2026-11-13 (pin 450/48); the merge commit's tree is byte-identical to it.
- m9.rt1 (spike, never merged): GO WITH CHANGES (D174). Slang's own SPIR-V through wgpu passthrough, with explicit
  guards and dense bindings, gives Rust's values where naga's WGSL path hits the D168/D169 NVIDIA defect.
  plans/m9/spike-rt1.md has the measurements; slice m9.rt2 builds the opt-in feature.
- m9.rt2 (merge `0e05776`; Opus review MERGE AFTER FIXES 1/4/6, re-check MERGE): the SPIR-V route as the opt-in
  Cargo feature `spirv-route` on gust-compute-wgpu (forwarded by `gust` and `gust-macros`), off by default (D172,
  D174, D175). Vulkan only, with the fallback reasons recorded in `route_events()`; guards always on with the
  route (index clamp, the div/rem helpers); sparse bindings densified; workgroup memory zeroed by a loop and a
  barrier (the Vulkan extension is unusable: slangc refuses a groupshared initializer, E30623), cost within noise
  on both GPUs. Evidence: route-on suites 466 passed on the RTX 5090 and the Radeon 890M; `check-difftest` with
  `GUST_SPIRV_ROUTE=1` asserts every build took SPIR-V (128/128 dev, 2/2 short-circuit, 128/128 subgroups);
  route-only goldens for reduce, scan and compact; a non-blocking CI job. The default route's Slang, WGSL and
  goldens are unchanged. 37 lane gates (31 plus 6 route-on) green on 2026.22 ending 18:24Z on 2026-11-13
  (pin 452/49); the merge adds only main's records docs, and docs-check, lint and check-arch passed on it.
- m9.d2 (merge `6e6d79c`; Opus review MERGE AFTER FIXES 3/5/6, re-check MERGE): difftest format 13, traits and
  generic helpers. The generator writes module traits with two impls on struct and enum receivers, `&mut self` on
  structs, path and qualified calls, `-> Self`, one- and two-bound generics (inline and `where`), and generic
  `&self` and `&mut self` methods on structs; every trait program calls one generic helper with two implementing
  types, both executed. Evaluation-order shapes are counted only when written and executed and can change the
  result; on the 128 trait programs of seeds 1-64 every shape executes in at least 3 programs, with floors pinned.
  The interpreter's dispatch, `T` binding and order come from the Rust Reference (D42). Mutants wrong-impl, generic
  reuse and right-to-left trait arguments are caught by 28, 26 and 50 of the 128 programs (3, 2 and 3 of G5's 8).
  The trait slots come from the float and vector spaces (the vector batch writes 62 of 72 forms, was 67); enum and
  value coverage is unchanged and no shape row lost programs. Wide run 1-64: 1024 of 1024, 0 mismatches. 33 lane
  gates green on 2026.22 ending 19:19Z on 2026-11-13 on the tree rebased onto m9.rt2, which equals this merge
  apart from main's records docs, including format 13 through the SPIR-V route (128/128 SPIR-V, 0 mismatches).
- m9.x2 (merge `cfc5241`; Opus review MERGE AFTER FIXES, two fix rounds): the M9 tidy pass, prose half. README's
  current subset, stability and the opt-in `spirv-route` feature; SEMANTICS's M9 sections and a new section on
  methods; DIAGNOSTICS for every code M9 added or changed; CHANGELOG 0.2.0 with break B4 (the identifiers `Tuple`,
  `makeTuple`, `this` and 46 Slang standard interface names are renamed `__gust_r_*`, which changes artifact content
  keys; no B5, the routed device handle is additive); ARCHITECTURE, five skills and NEXT_TASKS. Code changes are
  comments only. Gates on the lane: docs-check, lint, check-fast, fmt and clippy after the last edit.
- m9.x1 (merge `ce0cf5c`; Opus review MERGE, one should-fix filed): the M9 tidy pass, code half. `check-difftest`
  fails when an old SPIR-V route log cannot be deleted (anything but NotFound), and each route-log line is one
  write; the format 13 shape that counts calls changing the enclosing method's `self` is renamed, and DIFFTEST.md
  fixes the format 13 wording; the driver sentinel and difftest comments cite D168/D169; the m9.g1 nits;
  `cargo xtask lint` checks that the `compiler` and `slang` tags of the 41 tracked reflection documents and artifact
  manifests equal `SLANG_PIN`; `difftest-run` refuses `--shrink` with `--export-dir`. 34 lane gates green on 2026.22
  ending 00:32Z on 2026-11-14 (pin 452/49), including both difftest runs and the gust-compute-wgpu tests through the
  SPIR-V route on the RTX 5090; the merge adds only m9.x2's files (prose and comments), and docs-check, lint and
  check-arch passed on it.
- m9.z, the M9 sanity-check fixes (merge `9c38524`; four review rounds, the last Opus re-check MERGE). Round 1 made
  the rulings: the coretests accept `x` itself for CT-80/CT-84 `CastInt` only on a software adapter with the route
  taken (the lavapipe cast, NEXT_TASKS); `GUST_REQUIRE_SPIRV_ROUTE=1` makes every route test fail when the route was
  not taken; `interface` and `extension` join the collision list (B4); the lint scans 53 documents. Round 2 removed
  the `spirv-route` workflow's `continue-on-error` after PR run 43561965483, the first green lavapipe run of the
  route. Round 3 answered Codex's confirming pass: raw identifiers bypassed GUST-E0421 (`a[r#c.n as usize] =
  r#c.bump();`) and E0333; the route-log check compares the programs that ran, not only the events. Round 4
  closed the class: `names.rs` compares without the `r#` prefix in every rule (with `shape = pixel` a raw `r#out`
  had escaped the pixel output rules, D63/D94), raw type names (`r#RWStructuredBuffer<u32>`) read as the type,
  and the route-log check compares program sets per seed. Each new test was red before its fix (run records in
  the work area). 35 lane gates green on `d51a0bc` (Gpu pin 453/49), including both difftest batches and the
  gust-compute-wgpu tests through the route; the merge tree equals the gated tree.
- m9.x3, the raw-name tail (merge `ef2a73b`; Opus review MERGE, re-check MERGE). Method names and the invocation's
  field members compare without the prefix in the validator and the emitter (a raw `a.r#len()` had been refused
  as E0334 while the plain one passed; raw and plain spellings now emit identical Slang), and the E0421 hint spells
  `self`, `Self`, `super`, `crate` and `_` bare and `gen` as `r#gen`. 35 lane gates green on `bfb25b8` (Gpu pin
  453/49); the merge tree equals the gated tree.
- M9 close records (2026-11-14; D176). (i) `cargo xtask check-full` and the full `check-release` passed on `f613b32`
  (00:39 to 02:07Z) and on `ef2a73b`, the merge of the close fixes (16:16 to 17:40Z, clean tree); NVIDIA GeForce RTX 5090 / Vulkan, driver 610.88,
  Slang 2026.22. (ii) Main CI on `9c38524`: ci 43600889946, gpu-software 43600889955, spirv-route 43600889990,
  all green; on `ef2a73b`: ci 43614513807, gpu-software 43614513819, spirv-route 43614513892, all green. (iii) The sanity checks at `f613b32`, Fable (plans/m9/sanity-fable.md), Opus
  (plans/m9/sanity-opus.md) and Codex (work area codex/m9-sanity2), all said "proceed with fixes"; Codex alone
  found the raw-identifier escapes. Codex's confirming pass on `ef2a73b` (work area
  codex/m9-sanity3) said "close after fixes, documentation and closure records only": every correctness finding is
  closed (the raw-name escapes, the lavapipe cast as a documented limitation, the vacuous route tests, B4's names,
  the semver evidence); the route-log check still passes a same-seed substitution (documented); its sweep found no
  raw-name comparison left that escapes a rule or miscompiles (attribute paths, variant targets and repr names fail
  closed); the stale VALIDATION, HANDOFF, ROADMAP and STATUS lines and a CHANGELOG line for the same-cell atomic
  order are fixed in these records. (iv) What carries out of M9 is in NEXT_TASKS, "M9 follow-ups".
- M10 plan adopted (2026-11-14; D177 to D183). Revision 1.1 (Fable), reviewed by Opus in the Codex slot (Codex
  was out of quota): "adopt with changes", every finding accepted. The guide is rustdoc on docs.rs (mdBook's
  MPL-2.0 would need an exception to D46); the read-only API audit runs before the first publish; `release/0.2`
  is cut at the publish. D177 (0.2.0 first, 0.1.0 never published) is the owner's choice (2026-11-14).
  First slices: m10.r0 (release literals and the diagnostic-code freeze review), m10.b0 (the bench harness onto
  main and the premise re-measurement), m10.g0 (the gallery skeleton).
- M10 slices merged (2026-11-14 to 15), each after an Opus review and the coordinator's gates on the merged tip:
  m10.r0 (`e81f0df`), m10.b0a (`56acd54`, the bench onto main), m10.r1 (`ef1b024`, PR #40), m10.g0 (`9fef575`,
  PR #39, the gallery workspace and `check-gallery`), m10.g1 (`9305ada`, PR #41) and m10.g2 (`c72ebdf`, PR #43,
  gallery entries G1 to G6), m10.api1 (`d5ea2ee`, PR #42, the read-only API audit: 63 items, 17 cheap; rustdoc
  coverage gust-compute 713/713, gust-compute-wgpu 335/335; the O5 panic pinned by a test), m10.api2a.1 (`2c9fe4b`,
  PR #44, the 0.2.0 hardening: `#[non_exhaustive]` record structs and descriptors with constructors, two hides,
  `Debug` impls, `downcast_gpu`, W18 tests; the semver job, run 43660662918, lists exactly the audit's breaks and B1),
  m10.b0b (`421faba`, PR #45, the paired, seeded random-order harness and the premise measurement; D184). The GPU
  suite pin is 458 over 49 (measured at api2a.1).
- The b0 premise measurement (D184): a quiet window on 2026-11-15, 01:48 to 02:13Z, three runs and the precompiled
  cold start at `6e833ed`, RTX 5090; results and their reading in the work area (plans/m10/probe/b0-results.md,
  b0c/notes.md). Outcome C on one cell, open (SPIR-V step in m10.b1a); the host-side gap stands, B not claimed
  until the profile slice m10.b0p; the precompiled cold start meets 10 ms. The plan is at Revision 1.2.
- M10 slices merged (2026-11-15), each after an Opus review and the coordinator's gates on the merged tip:
  m10.k0 (`640415d`, PR #46, the rustdoc guide skeleton `gust_wgpu::guide`, chapters 1 and 2; its `no_run`
  doctest raised the GPU suite pin to 459 over 49 in `63cf7de`, caught by the lavapipe run on `main`),
  m10.api2a.3 (`4ee51d4`, PR #47, `#[gpu(crate = ..)]` and `par_for!`'s `crate(..)` clause, D48), m10.g3a
  (`3f62e99`, PR #48, gallery entries G7 state-machine, G8 routed, G10 variants), m10.b1a (`bb5c0b1`, PR #49,
  workloads W3 and W4, the cpu and SPIR-V builds, groups and the kill rule), m10.api2a.2 (`09dbc47`, PR #50, the
  f32/u32 compatibility calls deprecated, every call site on the typed calls), m10.r2 (`9ff1f95`, PR #51, the
  release texts for 0.2.0 as the first public release: the CHANGELOG, the promise in README "Stability" and the
  crate READMEs, the NVIDIA known issue, RELEASE.md's 0.2.0 procedure and release lines).
- The publishable GPU-time run (m10.b1q, D187): a quiet window on 2026-11-15, 08:03 to 09:45Z, `bb5c0b1`, seeds
  31 to 33, the `wgsl` and `spirv` builds, RTX 5090. The pre-registered kill rule fired in all six runs: batched
  GPU time on W1 (1048576, 4194304) and W2 (1048576) is 1.10 to 1.24 times the hand-written WGSL on both routes,
  with the identical-kernel control at 0.99 to 1.00 on those cells and single dispatches at parity; the SPIR-V
  route is 0.65 to 0.83 on W3-d16 and W3-d64. Outcome C is re-opened; m10.b1c (trace diff of the batch path)
  comes before b1b; no GPU-time table is published before it reports. The plan is at Revision 1.3. Results in the
  work area (plans/m10/probe/b1q/, sanity-b1q-ruling-fable.md).
- The 0.2.0 release candidate (m10.r3, D177): `<C>` = `83124ad` (PR #54, merged 2026-11-15T14:07Z), the workspace
  at 0.2.0 with the three `=0.2.0` pins, every install line and fixture at `~0.2`/`"0.2"`, the crate READMEs and
  cargo-gust's `documentation` linking `blob/v0.2.0`, the root and nine fixture lockfiles at 0.2.0, RELEASE.md (the
  owner tags as soon as any crate is up) and the CHANGELOG semver record (run 43719222853 on `9895659`). Opus:
  accept after fixes, then accept. On a clean detached checkout of `83124ad`, RTX 5090, 2026-11-15: the full
  `cargo xtask check-release` passed (780 s; R5 on stable and on nightly with `--cfg docsrs` for
  `x86_64-unknown-linux-gnu` and `wasm32-unknown-unknown`; R8 the dry run of the four packages) and `cargo xtask
  check-full` passed (6480 s; every gallery entry on the GPU, `web-hello` in Chrome through WebGPU), the tree clean
  after both. The packages are not published: steps 0 to 8 of RELEASE.md are the owner's. Also merged on
  2026-11-15: before `<C>`, m10.g9 (`a0d676b`, PR #52, gallery G9 `web-hello` in the browser, G7 through Tint once)
  and m10.b0p (`ea5c1ae`, PR #53, the host-side profile: GUST's host work per call matches the hand-written
  per-call path); after it, m10.g3b (`deaec08`, PR #55, guide chapters 3 to 6 and 8; GPU suite pin 464 over 49),
  which a later release carries (none is published yet, D189).
- Release hold (D189, owner, 2026-11-15): nothing is published, tagged or branched for release until the joint
  project review; `<C>` = `83124ad` stays gated and unpublished. Merged on 2026-11-15 after `<C>`, besides g3b:
  m10.b1c (`9b618c0`, PR #56; outcome D for the batch-path GPU-time excess, D188; per-cell route evidence, the
  reproducibility clause, p5-p95 and the two-state flag in the bench) and m10.k1 (`6dfeb3d`, PR #57; guide chapters
  7, 9, 11 and 12; GPU suite pin 465 over 49; every public item documented, items with an example: gust-compute
  about 2.5 %, gust-compute-wgpu 0.8 % on x86_64 and 1.3 % on wasm32, on rustdoc's denominator, guide excluded).
- Merged 2026-11-15 to 16, still under the release hold: m10.d1 (`9ffc0c9`, PR #58; drift between the docs and
  the code fixed: SEMANTICS §11 and its intro, README, crate READMEs, ARCHITECTURE, two design notes, NEXT_TASKS,
  the web-hello README, and the xtask PATH probe through `/bin/sh` off Windows); m10.b1b (`f22f492`, PR #59; the
  bench's publishable rule set from recorded quiet-window data, `check-bench --functional --quick` and
  `--render`, docs/BENCHMARKS.md with no result tables, a functional check-bench step on lavapipe; a follow-up
  fix builds the sampler on Linux, and the bench gates now include Linux-target clippy); m10.k3 (`fba5757`,
  PR #61; guide chapter 10, benchmarks, with BENCHMARKS.md's header mirrored and checked); m10.b3a (`ec22a23`,
  PR #62; workloads W7 sum and W9 naive matmul with derived bounds, unit roundoff `2^-23` on GPU backends and
  `2^-24` on CPU backends, W3 corrected the same way, the kill-rule exclusion of D190); m10.k2 (`3e8a505`,
  PR #60; one example per public type; doctests run where their resources exist: the required Unit check runs
  the gust-compute doctests that need no slangc (191 and 18 `compile_fail`) and the adapter-free
  gust-compute-wgpu ones (11 and 2), Slangc runs all gust-compute doctests, the gpu-software job the adapter
  ones; GPU suite pin 504 over 49). Two research probes, no code merged: m10.b2p (CubeCL 0.11.4 builds on
  rustc 1.95, not 1.90, and runs on the RTX 5090 over Vulkan; two unmodified MPL-2.0 dependencies, `buildid`
  and `option-ext`, wait for the owner's licence answer before b2) and m10.b4p (rust-gpu 0.11.0 on
  nightly-2026-08-15 builds W1 and W2 to one SPIR-V module that passes `spirv-val` and matches the CPU loop at
  2^20 through wgpu passthrough; b4 may proceed).
- Merged 2026-11-16, still under the release hold: m10.zb (`e1d9b07`, PR #63; the web page creates the `grid`
  form's output buffer zeroed with `create_zeroed_buffer_async` and checks that it reads back zero; the example's
  module doc is the one list of what the page checks); m10.b3b (`74ab631`, PR #64; W2's bound re-derived under
  D190, `--adapter "<name substring>"` with both devices on the chosen adapter and a run-time check that they
  are, and W5, the particle step, with a bound that holds for any grouping on GPU backends; W5's GUST end-to-end
  ratio is not shown because the read-back converts the struct); m10.b3c (`03d8c8f`, PR #65; W6, the staged
  pipeline: signal-pipeline's `transform` split into six stage kernels, `W6-graph` through `StagedGraph` and
  `W6-hand` in one `dispatch_batch`, per-stage bounds, W6-graph's GPU-time quantities excluded from the kill rule
  (D191), end-to-end bandwidth counted at 24 bytes per element). A functional run with `--adapter 890M` over
  every workload passed all 90 cells on the Radeon 890M; no timing is recorded.
  m10.b4 (`ef1b8bf`, PR #66; a rust-gpu comparator, `rustgpu-wgpu`, behind the off-by-default bench feature
  `rust-gpu`: a committed SPIR-V module built with rust-gpu 0.11.0, rebuilt byte for byte, checked by `spirv-val`
  and by `xtask lint` against its manifest, loaded through wgpu's SPIR-V passthrough on Vulkan 1.3 or later with a
  typed refusal elsewhere; the row stays unpublished, because W4 needs `vulkanMemoryModel`, which wgpu-hal 30.0.2
  does not enable); m10.ts1 (`60fc2b1`, PR #67; D194: `gust_algo::timing::timed` adds the GPU time of every
  gust-algo call inside its closure, `None` without timestamp queries); m10.ts2 (`481f259`, PR #68; D194:
  `HeadlessDevice::execute_graph_timed`, whose `GraphReport.gpu_elapsed` sums the graph's compute passes, read-back
  mapping outside the span; GPU suite pin 512 over 49); m10.b3d (`19b148c`, PR #69; D193: the `spirv`
  group, GUST's SPIR-V route against hand WGSL with runtime checks off, built only with the `spirv-route` feature,
  whose kill rule tells a slower offender (re-opens C) from a faster one (a reading step); the publishable group's
  pre-registered rule is unchanged). VUID-StandaloneSpirv-None-10684 under the validation layer comes from naga
  30.0.1's SPIR-V backend (upstream gfx-rs/wgpu issue 7696), not from GUST's code; it is recorded as a documented
  limitation in m10.b3e. m10.b3e (`e6d1f5b`, PR #70; D194 and D195: W7 times a batch of public sums in one
  `timed` span against per-repeat hand timestamp pairs, W6-graph runs through `execute_graph_timed`, and the D190
  and D191 kill-rule exclusions are removed, so a W7 cell can re-open C on the public sum alone); m10.b2
  (`ecc0026`, PR #71; a CubeCL 0.11.4 comparator behind the off-by-default bench feature `cubecl`: rows
  `cubecl-wgpu` (checked launch, line size 1) and `cubecl-wgpu-tuned` (unchecked launch, line size 4) for W1 to
  W4, W7 and W9 naive on a device of its own on the bench's adapter, outside the publishable group and the kill
  rule; the feature needs rustc 1.95 and turns on wgpu's default features for every row, so its runs are not
  publishable; `buildid` is MPL-2.0 under D192). Functional CubeCL runs on the RTX 5090 and the Radeon 890M
  passed; no timing is recorded.
- Merged 2026-11-17, under the release hold: m10.b2f (`4ed440d`, PR #72; follow-ups from the m10.b2 review: the
  CubeCL `wgpu_features` note is stated as of the pinned version, the task budget is asserted against the batch
  size, and `xtask` refuses a publishable file that holds a `cubecl-` or `rustgpu-` row) and m10.b2g (`1508dc2`,
  PR #73; two tests under the `cubecl` feature keep the CubeCL version a run file records equal to the
  `Cargo.toml` pin and to every live mention in the code, `bench/README.md` and `docs/BENCHMARKS.md`). Owner
  rulings the same day: a publishable rust-gpu row requires `vulkanMemoryModel` (D197); M10 closes now and the
  joint review becomes M11, Realignment (D198).
- M10 close records (2026-11-17; D185). (i) `cargo xtask check-full` and the full `check-release` passed on `575a13c`
  (07:13 to 09:14Z) and on `0b51612`, the merge of the close fixes (11:32 to 12:39Z, clean tree); NVIDIA GeForce RTX
  5090 / Vulkan, driver 610.88, Slang 2026.22; on the merge, `web-hello` ran in Chrome 157 through WebGPU on the adapter
  Chrome chose, reported as `amd rdna-3`. (ii) Main CI on the merge: ci 44074861272, gpu-software 44074861322,
  spirv-route 44074861287, all green. (iii) The sanity checks at `9105913`, Fable, Opus and Codex, all said "proceed
  with fixes"; m10.z (PR #75; Opus review, one fix round, re-check "merge") made the fixes. The CHANGELOG census against
  `release/0.1` is now 88 unchanged, 4 derived-only and 21 changed (the M8 record above said 94 and 15 before
  m10.api2a.2). (iv) Nothing is published; no benchmark table is publishable. Rustdoc coverage: gust-compute 712
  documented (100 %), 181 with examples; gust-compute-wgpu 342 (100 %), 44 with examples. (v) What carries is in
  NEXT_TASKS, "M10 follow-ups"; M11 is next.
- M11 design phase, merged into `dev` 2026-11-21 (D199 to D202; not pushed, release hold unchanged). Each slice had an
  Opus review and one fix round. GPU evidence is from the AMD Radeon 890M (Vulkan) only, per D202; other adapters are
  unmeasured.
  - m11.rng (`962a6d7`, fixes `204d915`, merge `bba576a`): `examples/hash-rng`, a counter-based hash and a `[0, 1)`
    map, bit-equal between a host reference, the CPU twin and the GPU over 4096 indices and three seeds.
  - m11.kit (`8891c16`, fixes `de4c442`, merge `a5a7a63`): `examples/budget-kit`, a one-machine design aid that times
    six workload shapes and checks each against the CPU; its output stays outside the repository (no figures here).
    API gaps it found: `atomic_add`'s old value (E0606), `floor`, `fract` and `rem_euclid` at the time, shared `const`
    across kernels, linear dispatch past 65,535 workgroups in a `#[kernel]`, one timing scope across own kernels and
    `gust-algo`.
  - m11.math (`6f13b7a`, fixes `630afa8`, merge `2d085b9`): 19 `f32` methods, `u32`/`i32` `min`/`max`/`clamp`,
    `i32::abs`, `PI`/`TAU`/`E`; an unsuffixed integer literal operand of `min`/`max`/`clamp` is refused (E0326).
    Bounds in SEMANTICS cite the WGSL accuracy table; observed errors are within them. `GPU_SUITE_PIN` is 516 over 50,
    updated by count; the full Gpu suite was not run.
  - `docs/DECISIONS.md` header fixed to the next id (`4168cc8`).
  - Merged-tree gate on `2d085b9`: fmt, workspace clippy, macros tests, `check-ui`, `docs-check`, `check-arch`, `lint`,
    the `float_math` GPU test, the three examples on the GPU (`budget-kit --small`), and the Unit suite all passed.
    One GPU test needed a second adapter request after a transient NoAdapter.
  - End-of-run review fixes and one library addition, merged the same night:
    - m11.zb (`70836f0`, fixes `c182524`, merge `69dd0e7`): `hash-rng` and `polar-transform` are registered in the
      example, CPU-test and workspace-exclude lists, with twin tests in `check-cpu` and GPU tests under the
      full-verification ignore convention; `budget-kit` stays unlisted (no tests, needs `--out`). budget-kit W4 starts
      from poisoned counts, W2, W3 and W5 require finite values, and the hash `mix` is pinned to lowbias32 known answers.
    - m11.scope (`bd4cace`, fixes `09854af`, merge `3c08fc6`): `gust_algo::dispatch_batch_in_scope` counts a caller's
      own batch in the enclosing `timed` scope; `ALGO_GPU_TESTS` is 55.
    - m11.za (`ab46b4e`, fixes `8917d08` and `275a616`, merge `abef534`): user names equal to an intrinsic the emitter
      writes unqualified (the 18 math names, `asint`, `asuint`, `countbits`, `GroupMemoryBarrierWithGroupSync` and 18
      `Wave*` names) are renamed, so they no longer capture the emitted call; the texture and sampler type names are not
      in the table. m11.zc measured at the validator (test in `collision_tests.rs`): a user struct named `Texture2D`
      or `Sampler` is refused (E0736), but `Texture2D` and `Sampler` are accepted as function, local, field and
      parameter names, and nothing refuses a struct, helper function, local, field or parameter
      named `RWTexture2D`, `WTexture2D` or `SamplerState`, and the emitted text then spells the user's struct and the
      texture declaration alike. Not measured with slangc, and left for the owner to decide.
  - Merged-tree gate on `abef534`: fmt, workspace clippy, macros tests, the diagnostics tests (slangc tier), xtask
    tests, `docs-check`, `check-ui`, `check-arch`, `lint`, on the GPU `float_math`, `polar-transform`, `hash-rng`,
    `gust-algo` and `budget-kit --small`, and the Unit suite all passed.
  - Two more slices the same night:
    - m11.kit2 (`b62fb0e`, fixes `5aea4a8`, merge `e1937fe`): budget-kit W4 times its own kernels and the
      `gust-algo` scan in one `timed` scope through `dispatch_batch_in_scope`. A probe row shows that a linear
      launch of 65536 workgroups fails with `DeviceLimit` (maximum 65535 per dimension, limits policy Default) and
      that the remedy, a 4096-wide `Extent` over `2^24 - 1000` elements (not a multiple of the width) with a bounds
      check, is exact, sentinels past the end kept.
    - m11.math2 (`2dae994`, fixes `ab6b5ae`, merge `316be62`): `round` (half away from zero), `signum` on `f32`
      and `i32`, `to_radians`, `to_degrees`, `asin`, `acos`, and `rem_euclid` on `f32`, `i32` and `u32`. `f32`
      `rem_euclid` uses an exact long-division helper because plain float `%` was off at exact multiples on the
      Radeon 890M (79 of 5000 rows, which WGSL permits). `asin` and `acos` are held to the WGSL bound (the worse
      of an absolute error and the inherited `atan2` bound). `GPU_SUITE_PIN` is 520 by count.
    - m11.zc (end-sanity fixes): the `__gust_fmod` doubling test is `s <= (r - s)` (no overflow near `f32::MAX`) with
      six new `f32::MAX` rows (two with a nonzero remainder; commits `937a1f0`, `6db0997`, merge `47427c5`); the float table separates WGSL's "correctly rounded" (either neighbour) from what the
      890M was observed to do; the `asin`/`acos` ULP measure uses the larger magnitude and `asin` at zero is judged
      by the absolute bound; the `to_degrees` overflow row is not judged; budget-kit's G4 probe accepts only the
      intended `DeviceLimit` or a verified success; README example lists, CHANGELOG line, comment fixes.
  - Merged-tree gate on `316be62`: fmt, workspace clippy, macros tests, the diagnostics tests, xtask tests,
    `docs-check`, `check-ui`, `check-arch`, `lint`, on the GPU `float_math`, `polar-transform`, `hash-rng`,
    `gust-algo` and `budget-kit --small` (with the probe and remedy rows), and the Unit suite all passed.
  - Gate on `47427c5` (tree equal to the m11.zc lane, whose gates ran fmt, clippy, macros, diagnostics,
    `docs-check`, `lint`, `float_math` and `budget-kit` on the GPU, and the Unit suite): xtask tests, `check-arch`,
    `check-ui`, `docs-check`, `lint`, and on the GPU `float_math`, `polar-transform`, `hash-rng`, `gust-algo` and
    `budget-kit --small` all passed.
  - Merged on 2026-11-21, on `dev` (owner rulings D203 to D208):
    - m11.handoff (`278292f`, fixes `1f4a182`, merge `4d0cd34`): `HeadlessDevice::wgpu_device` and `wgpu_queue`,
      and `examples/buffer-handoff`, where a compute pass the example owns reads GUST's histogram buffer on the same
      queue and only one `u32` is read back.
    - m11.fetch (`ccdeace`, fixes `88bd3a5`, merge `3c97774`; D203): `let old = atomic_add(..);` binds the old value
      (`u32`, `i32`); `tests/fetch.rs` scatters by it in 1-wide and 64-wide workgroups and checks a signed and a
      wrapping `u32` ticket cell. `GPU_SUITE_PIN` 524 over 51 by count.
    - The first full Gpu suite on `dev` (`da247e2`) failed on both adapters: on the Radeon 890M the
      `float_math` fixture had no Slang golden (`the_goldens_are_the_fixtures_directory`), and on the RTX 5090 `f32`
      `rem_euclid` was grossly wrong for large quotients. The merge gates had run `--test float_math`, not the suite.
    - m11.zd (`35228e2`, merge `4bf98e4`): the `float_math` golden, its golden test and its `naga_layout` row.
    - m11.fm (`08a7356`, merge `e1c9b2b`): measured on the RTX 5090 (NVIDIA 610.88, Vulkan) that a loop whose exit
      is a float-compare `break` misbehaves past 128 iterations (with `==` the break never fires, with `<` the loop
      leaves at 128), while integer-compare breaks, the flag form and loop-invariant bounds are right; the 890M is
      right in every form. The cause (a trip-count or unroll fault in the driver) is inferred. `__gust_fmod`'s
      halving loop now ends by a flag; new rows need 127 and 128 halvings (`2.0e38` and `f32::MAX` by `1.3`). The
      same exposure in user loops is documented in SEMANTICS since m11.ld; a repro for NVIDIA waits on the owner.
    - m11.zf (`bb7d27f`, merge `e0297f1`): `float_math.slang` re-blessed after m11.fm (only the halving loop
      changed) and the `fetch` fixture's golden; `naga_layout` holds 31 goldens and 120 entries.
  - Full Gpu suite on the m11.zf tree (equal to `e0297f1`): Radeon 890M 812 s and RTX 5090 538 s, 524 passed over
    51 result lines on each, so `GPU_SUITE_PIN` held as a measured count, not only by count.
    - m11.tx (`eeba3bd`, fixes `5710ec4`; D204): measured with slangc 2026.22 (WGSL and SPIR-V),
      a user struct or global named `Texture2D`, `RWTexture2D` or `WTexture2D` breaks the emitted declaration and
      `SamplerState` too; renamed, all compile. The four names join the rename table, which replaces the inferred
      clash recorded for m11.zc. Tests: a Slangc-tier diagnostics test, exact-line collision tests, and a GPU test
      (Radeon 890M) whose kernel has a parameter named `Texture2D`. Unit suite on the lane green; `GPU_SUITE_PIN`
      525 over 51 by count.
    - m11.g3 (`f7b911e`, fixes `0c9657d` and `15b5f61`; D205): module-level scalar `const` items lowered to
      `static const` (`slang/consts.rs`); `GUST-E0127` refuses other forms, name clashes with types, methods,
      fields and prelude names, and binding patterns that name a const (rustc would compare, the lowering would
      bind). GPU tests in `tests/consts.rs` (literal forms with `i32::MIN`, a struct method and a closure reading a
      const) on the Radeon 890M and the RTX 5090. Two Opus reviews (merge after fixes); Unit suite on the lane
      green; `GPU_SUITE_PIN` 528 over 52, confirmed by full Gpu suites on the merged tree (890M 695 s, RTX 5090 527 s).
    - m11.ld (`7f64c80`, fixes `34a84cf`): the NVIDIA float-compare loop-exit defect pinned by a second test in
      `driver_sentinel` (RTX 5090, 610.88: `<` form `[100,127,128,128,128,128]`, `==` form `[100,127,0,0,0,0]` for
      breaks due at 100, 127, 128, 129, 200 and 250; the SPIR-V route the same; the Radeon 890M and the twin give
      Rust's values) and a SEMANTICS paragraph. Opus review: merge after fixes. `GPU_SUITE_PIN` 529 over 52 by count.
    - m11.math3 (`1fe0df4`, fixes `60d9d05`; D205): `mul_add` (`fma`), `hypot` (scaled helper) and integer `pow`
      (square and multiply, an integer loop exit, unlike the m11.ld form). Measured over 5000 rows per method:
      `pow` exact on the Radeon 890M and the RTX 5090; `hypot` at most 1.72 ULP (890M) and 2.45 ULP (5090) against
      the 22 ULP bound; `mul_add` within 0.5 ULP, and all 5000 rows bit-equal to Rust's fused result on both (printed,
      not asserted). Opus review: merge after fixes. `GPU_SUITE_PIN` 532 over 53 by count.
    - m11.g4a (`87a99b5`; D208): the split variant of every GPU `grid` kernel (`GRID_SPLIT`, a hidden
      `__gust_launch_base` uniform at the next free binding, added to the id before the derived ids and the
      workgroup zeroing) and `KernelDescriptor::split`. `tests/split.rs` launches it split by hand: 4+4+4+1 pieces,
      2x2 pieces with x and y bases, and 65,535+1 workgroups of 256 (16,777,216 elements), each invocation once with
      the ids of an unsplit run and of the twin; with the base forced to 0, three of the seven tests fail. Opus
      review: merge; the `with_split` doc, a pixel descriptor that inherits a grid split (artifact.rs), a z-base GPU
      test and the binary-size cost go to m11.g4b. `GPU_SUITE_PIN` 539 over 54, confirmed by full Gpu suites on the merged
      tree (Radeon 890M 585 s, RTX 5090 512 s), which also confirms m11.ld and m11.math3.
    - m11.g4b (`57c8867`, fixes `cb0b28f`; D208): the host splits a `grid` launch past the per-dimension limit
      (`split_pieces`, `split_variant_matches`, `MAX_SPLIT_DISPATCHES` 4096, bases in one uniform buffer at the
      device's offset alignment). Tests: planner unit tests (near 2^32, 4096 and 4097 pieces, a 21x18x19 extent),
      the automatic split equal to the hand split on x, y, z and all three, an unguarded invocation counter (an
      over-dispatch mutation failed it), batches, typed `submit`, refusals with a cold cache, and real sizes
      (5,000,000 at workgroup 64 and 2^24 + 1000 at 256, exact) on the Radeon 890M and the RTX 5090. budget-kit's G4
      probe now succeeds and matches the host; its variant-text row reads 33,193 bytes of split text beside 31,121
      of base text over 8 kernels. Two Opus reviews. `GPU_SUITE_PIN` 556 over 54, confirmed by full Gpu suites on the
      merged tree (Radeon 890M 563 s, RTX 5090 522 s).
    - m11.r4fix (`e5d1035`): the round-4 sanity fixes. A split launch is refused when the variant's hidden 16-byte
      uniform exceeds `max_uniform_buffer_binding_size` (a mutation that skipped the check failed the new test);
      the run-time compiler decision is a function with a unit test for both builds; GPU tests of a split kernel
      with a module constant, `mul_add` and `hypot` (split equals unsplit bit for bit, within the SEMANTICS bounds
      on the Radeon 890M and the RTX 5090) and of a staged graph node past the limit (refused at validation, cold
      cache). SEMANTICS: the measured math rows named, the status of each "Launch size" claim, the m11.ld
      sentinel's real expectation and the runs behind it. budget-kit's row width is a module const (its
      variant-text row now reads 33,385 bytes of split text beside 31,313 of base text). Opus review.
      `GPU_SUITE_PIN` 560 over 54 by count.
    - m11.loops (`3805abf`): the workaround forms of the m11.ld loop defect as GPU tests (`tests/loop_exits.rs`):
      a done flag behind the `<` and the `==` exit, the `<` break with a bound read per invocation, and a
      constant-bound loop that breaks on an integer counter (`while` is GUST-E0402). On the sentinel's inputs all
      four gave Rust's values on the Radeon 890M, the RTX 5090 and the RTX 5090 with the SPIR-V route; SEMANTICS
      names them and narrows the integer-exit advice. Opus review. `GPU_SUITE_PIN` 564 over 55 by count.
    - m11.mc (`63e2f53`): the example `mc-histogram`, the first program using this milestone's additions together:
      the hash generator, `atomic_add`, module consts, `rem_euclid`, `mul_add`, the map path and a split launch.
      The histogram is exact (integers only on the path to the cell) and bit-equal on the host reference, the twin,
      the Radeon 890M and the RTX 5090; 2^24 + 1000 samples needed 65,540 workgroups and were split by the host on
      both; 8 diffusion steps stay within the derived bound (about 64 single-precision roundings, from the GPU
      model of SEMANTICS), with the largest observed error about 21 times under it. Opus review: the first bound
      charged one rounding per GPU addition and was corrected. Examples sit outside `GPU_SUITE_PIN`.
    - m11.kit3 (`9ebbae1`): budget-kit's W4 scatter row (the old value of `atomic_add` places each particle; every
      cell's range checked as a set, `order` poisoned; a mutation that wrote every particle to its cell's first
      slot failed the row) and W7, a sustained composite step (GPU median, p95, maximum; the host time of the
      blocking timed batch and of `submit_batch` returning). 0 rows failed on the Radeon 890M and the RTX 5090;
      figures stay in the private output files. Opus review: the W7 particle reference now uses the GPU's field.
      Round end at this merge: the full Gpu suite passed on the Radeon 890M (576 s) and the RTX 5090 (556 s),
      confirming `GPU_SUITE_PIN` at 564 passed over 55 result lines on both.
    - m11.vsize (measurement only, nothing merged; tree `450f654`): what the split variant of D208 costs, measured by
      building with and without it (a throwaway one-line patch that gave every kernel `split: None`, reverted).
      Release builds, `GUST_PROFILE=dev` native and `GUST_PROFILE=web` wasm32: budget-kit (8 kernels) 100,352 bytes
      (1.61 %), vector-add (1 kernel) 4,608 bytes (0.08 %), the `web-vector-add` wasm (1 kernel) 9,056 bytes (0.50 %);
      budget-kit compile time within noise (3 runs each). Not measured: stripped or LTO sizes, the wasm after
      `wasm-bindgen`, `wasm-opt` or compression. D209 cites the wasm figure.
    - m11.xmod (read-only scout, nothing merged; tree `d8e739c`): ways to share a helper, a const or a struct between
      `#[gpu]` modules. `#[gpu]` sees only its own module's tokens, so sharing needs a design; the leading option's
      premise (macro expansion order) is not measured yet and comes before any build.
    - m11.algolift (`294649e`, D211, D213): `gust-algo`'s `limits::check` keeps only the storage-binding half; `admits`
      decides v1 against v0 on workgroup memory and the storage binding, so v0 is now the fallback for too little
      workgroup memory only. Reduce, scan and compaction launch through the host path that splits (read, then run).
      Tests at a workgroup limit lowered to 3 now check that the split result equals the host reference (reduce
      v0 and v1, both scans, count, indices and gather), and the v1 test keeps its dispatch counts so a regressed
      `admits` fails; the storage-limit refusals stay. Three size tests at 2^24 + 1000 elements (the widest launch
      is about 4,097 workgroups, so nothing splits at a limit of 65,535 or more). `gust-algo` adapter tests 55 to 58
      (`ALGO_GPU_TESTS`). Radeon 890M only; RTX 5090 pending. Opus review: dispatch counts restored, size-test
      wording, v0 in the large scan.
    - m11.r5fix (`43d77e3`): the round-5 sanity fixes (Fable and Codex, both "proceed with fixes"). SEMANTICS
      "Launch size": an indirect dispatch is neither split nor refused by the host (wgpu may zero an over-limit
      count). `loop_exits` asserts the SPIR-V route under `spirv-route`, and that route ran on the Radeon 890M: the
      four workaround forms gave Rust's values there (new; m11.loops had it on the RTX 5090 only). map-chain's float
      bound is re-derived under the GPU model: nine rounding terms at up to 2u each, 18u (the 9u of the m11.mc-era
      entries above was too tight for a GPU that may round to either neighbour); the worst error on the 890M over
      the large input was 8.2e-8, about 0.08 of the bound (a temporary probe, not kept). budget-kit W7 now checks
      its second step against the host reference, and a mutation that swapped the second batch's buffers failed
      it. mc-histogram prints what it computes about the split, and its README names `GUST_PROFILE=dev`. Radeon
      890M only; RTX 5090 pending. Opus review: the indirect wording, the SEMANTICS map-chain row, seven roundings.
    - m11.xsplice (`2b9278d`, spike): sharing a helper, a const and a struct between two `#[gpu]` modules with a
      plain user-side `macro_rules!` that splices them into each module before `#[gpu]` sees it works with no GUST
      change (`tests/shared_splice.rs`: both kernels and twins equal a host reference at four counts on the Radeon
      890M; each module's Slang carries its own copy). Ten injected errors all pointed at a usable line, with three
      weaknesses: an error in a shared item is reported once per module, a validation error can be buried under
      trait-bound errors on host lines, and rustc points at the macro definition. A struct shared this way is two
      Rust types (inferred from Rust typing). Whether GUST should offer its own sharing form is the owner's call.
      `GPU_SUITE_PIN` 566 over 56 by count. Radeon 890M only; RTX 5090 pending.
    - m11.cexpr (`ff4d13a`, D210): module `const` initializers may be expressions of literals and earlier consts
      (forward and self references, casts, calls and mixed types are GUST-E0127). The same expression goes to rustc
      and slangc; a GPU test compares 16 `u32`, 13 `i32`, 8 `f32` and 4 `bool` consts with the Rust items, bit-equal
      on the Radeon 890M, including divisions by negatives and shifts across the sign bit. slangc folds the `f32`
      values itself (so they depend on its version too); non-finite and subnormal `f32` results compiled and read
      back bit-equal there once (a scratch probe), documented under D39. Literal-only modules emit the same Slang
      as before. Radeon 890M only; RTX 5090 pending. Opus review: the integer-only overflow sentence, the
      non-finite measurement, five more folding forms.
    - m11.fric1b (`a62a85a`): `gust_algo::scan::exclusive_into` / `inclusive_into` write into a caller's buffer (one
      code path with the allocating forms; same v1/v0 choice, storage refusal and D211 split). A wrong length is
      `Error::Length` with no dispatch (asserted by batch count); the input passed as the output is refused as an
      aliased binding. budget-kit makes the scan's output buffer (and, in the scatter row, the scatter call)
      before the timed steps, while the scan itself runs inside each step; its `Workload` is a boxed
      closure (rows unchanged apart from timings; its wall-clock fallback no longer includes that setup). Five GPU
      tests; `ALGO_GPU_TESTS` 58 to 63. Radeon 890M only; RTX 5090 pending. m11.fric1 (dispatch from a shared
      device handle) stopped at its kill rule: generated `dispatch` takes the resource's `Device` type, so it needs a
      generated-API change (a `Deref`/`Borrow` device parameter or a handle newtype); held as a design item.
    - m11.field (`2f434c8`): the example `field-relax`: three scalar fields with their own rates from one
      `Uniform<Params>` (eight `f32`, two pads) on a wrapping grid at sides 512 and 32, and an exact `u32` channel.
      Per-step bound about 12u (six roundings, the `mul_add` sum charged as SEMANTICS states), checked for one
      step from the device's own state and for sixteen steps against an `f64` trajectory; the worst observed
      one-step error on the Radeon 890M is under a third of the bound. The `u32` channel is bit-equal on host,
      twin and GPU and conserves its sum. Two mutations fail as intended. Wired into `check-cpu` like
      `mc-histogram` (twin tests and the domain guard required by name); outside `GPU_SUITE_PIN`. Opus review
      fixes: gate wiring, `twin_*` names, constant expressions (`MASK`, `CELLS`), the carry wording. Radeon 890M
      only; RTX 5090 pending.
    - m11.bins (`d280de2`): the example `cell-bins` with a reusable `Bins` (made once; `rebuild` reuses its buffers,
      and the scan's temporaries come from the device pool from the second rebuild on). Per-cell sets exact, order
      inside a cell unspecified (stated in rustdoc and README); the checks sort each cell. Cases: empty, all in one
      cell, the last row and column, positions far past the grid and `+inf` (clamped in `f32`), a hash spread past
      a workgroup, seven rebuilds into one `Bins`. Two mutations fail as intended. Wired into `check-cpu` (six twin
      tests by name). Whether binning becomes a `gust-algo` operation stays the owner's question. Radeon 890M
      only; RTX 5090 pending.
    - m11.steer (`b07d53d`): the example `walker-steer`: a `walk` kernel per walker (sense `dist` ahead in headings
      `h - 1`, `h`, `h + 1`; straight wins ties, then `h - 1`; a hash turn with probability `prob / 2^16`; move;
      `atomic_add` deposit) and a `relax` kernel per cell (`f - (f >> s) + deposit`). Host, twin and GPU bit-equal
      after every step on 16x16 and 128x128, including all walkers in one cell and `prob` 0 and `2^16`; each cell
      stays at most `amount * walkers * 2^s` (proved in the module doc, asserted per step). Two mutations fail as
      intended. Probes: `RangeInclusive::contains` in a kernel is GUST-E0325 and also yields a misleading E0277 on
      the uniform struct; an untyped array literal is GUST-E0811 (typed local arrays work). Wired into `check-cpu`.
      Radeon 890M only; RTX 5090 pending.
    - m11.psplit-a (`472b97a`, D209, D214): a precompiled split artifact per `grid` kernel. Kernel record schema 5
      (required `split_of`), manifest schema 4 (optional `split_of` on split entries); the split pair is keyed on
      the split Slang text and verified like any artifact (a tampered split artifact gives the identity error).
      The 16 precompiled sets are re-blessed (manifests changed, split files added, no existing artifact changed).
      The precompiled app (no compiler) runs a launch past a lowered limit as pieces of the split artifact, equal
      to the host, and gets `DeviceLimit` when the split's artifacts are absent; check-precompiled requires both
      lines. One new test in `crates/gust-wgpu/tests/split.rs`: `GPU_SUITE_PIN` 568 to 569 over 56. Opus review
      fixes: E3 picks the body artifact by manifest, the web fixture test keys copies by manifest, a shared split
      link check, stale `DeviceLimit` docs. Radeon 890M only; the browser half (check-web) and RTX 5090 pending.
    - Round 6 end (dev `085a6e9`, 2026-11-22): the full Gpu suite on the Radeon 890M (AMD driver 26.11.2, LLPC)
      passed in 637 s: `GPU_SUITE_PIN` 568 over 56 (set by m11.cexpr), 63 pinned `gust-algo` adapter tests, the
      difftest batches. The RTX 5090 half is pending.
    - m11.r6fix (`e1ac7ec`): the round-6 sanity fixes (Fable, "proceed with fixes"). The field-relax and
      walker-steer run commands set `GUST_PROFILE=dev`; SEMANTICS says slangc's `f32` folding was observed once on
      the WGSL route and states finite `f32` constant expressions as a documented difference (D39), equal for the
      forms the cexpr test measures; the scan-into test now asserts that a second same-size call takes no new pool
      miss (cell-bins' docs cite it); field-relax's domain test covers both grid sizes; walker-steer's asserts
      `s < 32`; cell-bins passes `side` in a `Uniform` made once. No new test, so the pins stay. Radeon 890M only; RTX 5090 pending.
    - m11.transport (`19abffc`): the example `walker-transport`, the first composite of this round's pieces: per
      step the bins of `cell-bins` (copied, integer cells), `walker-steer`'s walk plus a crowding rule (a walker in
      a cell holding more than `crowd` walkers takes the hash-chosen turn), `field-relax`'s exact spread on
      `field + deposit`, and a cleared deposit; four stages (the bins stage dispatches clear, count, scan and
      scatter), one `Uniform` written per step. Host reference, twin and GPU bit-equal after every step (the bins'
      walkers grouped by cell equal per cell as sets after sorting, since the raw order is unspecified on the GPU)
      for six cases (fewer and more walkers than a workgroup, one crowded cell
      with and without one heading, `crowd = 0`, and a crowd above the walker count that equals a host run without
      the rule); the contention check rests on a derived bound. Both mutations fail. Opus review fixes: the run
      command, `crowd < walkers`, the bound's derivation, a zero-cell guard. Helpers are still copied between
      examples (sharing between modules is an open item). Radeon 890M only; RTX 5090 pending.
    - m11.r6c (`bf52e99`): the Codex half of the round-6 sanity check ("proceed with fixes"; the items m11.r6fix
      had not closed). The `_into` allocation claims say what is kept (the result buffer) and what each call still
      builds; cell-bins promises the clamp for finite positions only (`+inf` is fed by a test, not promised, as
      SEMANTICS 15.7.2 allows a GPU to assume no infinity); the non-finite const note says no committed test
      reproduces it; the cexpr pin note cites the round-6 end suite; the empty-scan exception to the alias and
      foreign-device refusals is documented. Wording only.
    - m11.diag (`21d804c`): a refused module is handed back (`gust-macros` `recover.rs`) with the `Clone`/`Copy` derives
      and a stand-in `GpuPod` impl (empty layout; the `compile_error!` always comes first, so no build succeeds with
      it) for structs whose fields are all known `Copy` types and that have no hand-written impl, and `Clone`/`Copy`
      for field-less enums. Four new `tests/ui` fixtures, each exactly one error: a refusal followed by an upload of
      a uniform (E0325), of a buffer element (E0402), with a hand-written `impl Clone` (E0102) and with a struct that
      holds a data enum (E0211). `GUST-E0811`'s message shows `let a: [u32; 3] = [1, 2, 3];`, and a unit test
      compiles that exact example. Opus review: sound; its fixes (hand-written impls, non-`Copy` fields) are in.
    - m11.life (`e8af7c1`): the example `walker-life`: `act` over the capacity's slots (a live walker turns, moves,
      loses energy, decides to retire or spawn; slots past the live count write 0), `exclusive_into` over the
      counts, a host read-back of the last start and count, and `compact` (a kept walker to its start, its child
      next; slots at or past the capacity dropped). The host reference is a push-and-truncate loop. Twin and GPU
      bit-equal per step for cases that die out, stay steady, hit the capacity, and exceed a workgroup; two
      mutations fail. Finding: `compact` with separate keep and count buffers needs 9 storage buffers in one stage
      and was refused with `DeviceLimit`: GUST opens devices with wgpu's default of 8 for that limit
      (`LimitsPolicy` raises only buffer size, binding size and workgroups per dimension), not the adapter's; the
      example packs two bits into one `flags` buffer. Raising that limit is an open design item. Radeon 890M only;
      RTX 5090 pending.
    - Round 8 end (dev `f5e7446`, 2026-11-22): the full Gpu suite on the Radeon 890M (AMD driver 26.11.2, LLPC)
      passed in 620 s: `GPU_SUITE_PIN` 569 over 56 (set by m11.psplit-a), 63 pinned `gust-algo` adapter tests, the
      difftest batches. The RTX 5090 half is pending.
    - m11.r8fix (`d3183dd`): the rounds 7-8 sanity fixes (Fable and Codex, both "proceed with fixes"). `check-web`
      no longer counts manifest entries with `split_of` as bodies a page may select: a report naming a split key
      is refused (`a_page_that_selects_the_split_key_of_a_kernel_is_refused`). The refused-module recovery gives
      a struct with a hand-written `Drop` no `Copy` derive and no stand-in, carries a struct's `cfg` and
      `cfg_attr` to its stand-ins (a derive inside `cfg_attr` counts), and on refused `#[gpu(..)]` arguments
      names the facade the expansion would (`crate = ..`); three `gust-macros` regression tests. The example
      READMEs' GPU claims say "Radeon 890M only; RTX 5090 pending"; walker-transport's bins are equal per cell as
      sets, in four stages; walker-life and its entry above put the read-back after `compact`. No GPU test added,
      so the pins stay.
    - m11.floor (`34a93ff`, owner proxy round 9): the portable floor (GUST-E0746, crates that set
      `limits = "portable"`) covers the kernel of a `#[gpu]` function (checked before the route is resolved) and
      of a `par_for!` call (reported at the call as kernel `par_for!`), not only `#[kernel]` items; crates without
      the setting are unchanged. Five unit tests in `validate/limits.rs` (over and at the floor per form, none
      without the setting, a `par_for!` workgroup size over the floor) and two `tests/ui` fixtures
      (`limits-map-storage-buffers`, `limits-par-for-storage-buffers`; 259 pinned). Opus review: no must-fix; its
      fixes are in. No device or `LimitsPolicy` change: raising GUST's storage buffer limit of 8 per stage stays an
      open owner item.
    - m11.kit4 (`69b0013`, owner proxy round 10): budget-kit row W8, a whole step in one timed scope of four
      batches on a 1024 x 1024 field (diffuse, step, bin clear, count, scan and scatter, a deposit into a `u32`
      grid folded into the field, retire by hash, a scan of alive flags, compaction and spawn) at 2^17 and 2^20
      particles, 600 sustained steps. Checked against a host model (integer intermediates and the lifecycle
      exactly, float values within the tolerances its README gives) after steps 1 and 2, the first step
      the capacity clamps and the last; storage buffers per kernel are read from the generated descriptors (at
      most 4). Opus review: no must-fix; its fixes are in. Small and full runs green on the Radeon 890M; RTX 5090
      pending. Measured times stay outside the repository.
    - m11.cost (`93989e8`, owner proxy round 11): budget-kit W8 is built from a list of parts grouped into
      batches; its note gains a per-batch and a per-kernel GPU time pass after the sustained runs. New rows W8a
      (no bins), W8b (bins on 256 x 256), W8c (step, count and deposit fused into one kernel) and W8d (the
      lifecycle every 4th step, amortised over whole rounds), each checked against the host model. Opus review:
      no must-fix; its fixes are in. Small and full runs green on the Radeon 890M; RTX 5090 pending. Measured
      times stay outside the repository.
    - RTX 5090 back (D215, 2026-11-22): the full Gpu suite on dev `e6322af` on the RTX 5090 counted 569 over 56
      (the pin), difftest 128 programs with 0 mismatches, and the GPU tests of field-relax, cell-bins,
      walker-steer, walker-transport and walker-life passed.
    - m12.ifx (`4372a49`, owner proxy round 12, D216): `if`/`else` as the whole initializer of a `let`, for
      scalars and non-matrix vectors, lowered to a Slang local assigned in each branch (SEMANTICS section 18).
      The remaining forms stay GUST-E0811, each with its own message and test. A GPU and CPU twin test shows
      one branch per element; GPU_SUITE_PIN 571 over 57, confirmed by the full Gpu suite on the merged tree
      (RTX 5090); the slice's GPU test also ran on the Radeon 890M.
      Opus review: two must-fix (the pin; inference through operators), both fixed with the should-fixes.
    - m11.events (`6aa2437`, owner proxy round 11; kept by the owner, D217): example event-drain, a bounded
      GPU-to-host event queue drained late without blocking (a ring of LAG + 1 queues, one non-blocking poll per
      frame); events checked per step as a set against the host, head and overflow exactly. Opus review fixes in.
      Its GPU tests passed on the Radeon 890M and the RTX 5090 (merge gate).
    - m11.web (`830ec08`; Chrome run approved by the owner, D218): the browser page of
      web-vector-add runs a launch past a lowered workgroup limit from the split artifact, and the fallback as
      `DeviceLimit` naming the per-dimension limit; `check-web` requires both and passed on headless Chrome 158
      (WebGPU adapter reported as nvidia blackwell, the RTX 5090).
      Opus review fixes in (the split launch's job is checked; a gallery label with split parts is refused).
    - m11.dt2 (`559cf9c`): the difftest generator gains scalar math methods and module constants
      (DIFFTEST_FORMAT 14, 17 programs per seed, 136 at 8 seeds; math programs are grid-only); the soundness test
      checks both forms of `mul_add`. The three recorded reports were regenerated with the real harness at
      17 per seed and keep their pass assertions. Opus review fixes in. `check-difftest` passed on the Radeon
      890M and the RTX 5090 at the merge.
    - m12.carr (`6776dab`): module-level array constants, read-only, indexed with the local-array rule
      (SEMANTICS section 17); stores through plain, compound and destructuring assignment and whole-array uses
      are GUST-E0127. GPU test indices from the element id, buffer data and a loop counter; GPU_SUITE_PIN 574
      over 58, confirmed by the full Gpu suite on the merged tree (RTX 5090); the slice's GPU test also ran on the
      Radeon 890M. Opus review: merge, two should-fix items fixed. Decision row D219.
    - m13.dedup-xtask (`a5c6dbc`, tidy round approved by the owner): xtask's process and JSON helpers get one
      home each (`process::cargo_program`, `process::run_capture`, one `slangc_cannot_be_found`, JSON accessors
      in `json.rs`), about 40 lines fewer; behaviour unchanged (xtask tests 672 before and after; Opus review:
      every changed message compared, merge).
    - m13.matchu (`9c7a856`, owner proxy round 13, D220): an untyped value `match` takes its type from an arm by
      the m12.ifx rule (a suffixed literal or a typed binding in one arm is enough) and lowers as the typed form;
      with no typed arm it stays GUST-E0419 and the message names both forms. An arm ending in `break` or
      `continue`, and a value `match` as the tail of a value `if` branch, stay refused, typed or untyped
      (SEMANTICS sections 9 and 18). GPU_SUITE_PIN 576 over 59, confirmed by the full Gpu suite on the merged tree
      (RTX 5090); the slice's GPU test also ran on the Radeon 890M. Opus review: merge after fixes, fixes in.
    - m13.split-rt (`b427881`, tidy round approved by the owner): the runtime's `lib.rs` (6,422 lines) split into
      modules by concern (`check`, `buffers`, `dispatch`, `headless`, `compile`, `readback`, `typed_call`); lib.rs
      keeps 157 lines of re-exports and root items. Moves only: no body changed, the same public items at the same
      paths, 58 unit tests before and after (Opus review, line-by-line comparison). The review found three builds
      the first round had not compiled (default features, `spirv-route`, wasm32); fixed, and the merge gate now
      also checks the library alone, without default features, with each feature, for wasm32 and the docs build.
      Full Gpu suite on the merged tree (RTX 5090) 576 over 59.
    - m12.sfix (`66e0300`, the m12 sanity-check fixes): current difftest counts at 17 programs per seed (68, 34,
      136, 1224) with the grid-only split from the committed report; RTX 5090 records named where STATUS has a
      run; a store into an array constant through a struct or tuple-struct destructuring assignment is now
      GUST-E0127 (test with nine cases, failing on the old code); every scalar math method is grid-only under the
      pixel shape (E0723; `.abs()` tested); SEMANTICS rests the driver-defect argument on D169's trigger; xtask
      follow-ups; CI workflows also run on pushes to `dev`. Opus review: merge after fixes, fixes in.
    - m13.dedup-tests (`13432f6`, tidy round approved by the owner): the runtime's integration tests share one
      `tests/common/mod.rs` (device setup and its adapter logging, `assert_cold`, `drive`, `ulp`, the CPU-adapter
      check, the SPIR-V route check); 477 lines removed, 394 added; 415 tests and every test binary kept; the
      constructor tests keep their own calls. Opus review: merge. Full Gpu suite on the merged tree (RTX 5090) 576
      over 59; the lane's Gpu suite also passed on the Radeon 890M.
    - m13.docs1a (`e4a36da`, D227 document diet, first part): SEMANTICS reads as a contract. Section 1 is one
      bullet per feature with its rules kept, launch limits are section 5a, sections 9-18 share one shape, and dated
      run records moved word for word to `docs/development/VALIDATION.md` appendix A1-A8. Every code, D id and
      anchor kept; the stale GUST-E0813 statement on arrays now matches the code. The 1,500-line target was not met
      (2,150 lines, and SEMANTICS started at 2,134, so its line count rose while its bytes fell): the section 1 rules
      exist nowhere else, so the diet moves to a later slice. Opus review: merge
      after fixes; fixed.
    - m13.exgpu (`cc284e5`, m12 sanity follow-up): every example's ignored GPU tests are pinned by name (69 in 21
      packages, subgroup-reduce included); check-examples and check-full fail on a missing, failed or still-ignored
      test and on a per-package passed count that differs from its pin. `cargo xtask check-examples --gpu` names the
      adapter and runs them on their own. Opus review: merge, with small fixes done. Runs at merge: Radeon 890M and
      RTX 5090, 69 of 69 each.
    - m13.dedup-macros (tidy round approved by the owner): the proc-macro crate shares one `peel_expr` and one
      `peel_type` (names.rs), one `diagnostics::Collector` for combined errors, and one `Usage` walk in place of nine
      visitors; 508 lines removed, 315 added. Emitted Slang and line tables byte-identical for 379 modules (444
      kernels, texture and pixel kernels included) with the SPIR-V route's guards off and on. Opus review: merge.
      Full Gpu suite on the merged tree (RTX 5090) at the pins.
    - m13.docs1b (D227 document diet, second part): DIAGNOSTICS entries share one shape, slice attributions go
      (decision ids stay), the accepted methods are listed once (GUST-E0305), and evidence moved word for word to
      `docs/development/VALIDATION.md` appendix B1-B5. Stale facts fixed against the code (GUST-E0723, GUST-E0746,
      GUST-E0326, D81). Every heading, code and id kept. Size 184,782 to 176,298 bytes: the quarter cut was not met
      because the rest is rules, so the diet goes to the owner as a choice. Opus review: merge after fixes; fixed.
    - m13.gates-rt (m12 sanity follow-up): `cargo xtask check-cfg [--require-wasm]` lints the runtime crates per
      feature set and for wasm32 (eight single-package clippy builds), which no workspace build or local merge gate
      compiled; each of m13.split-rt's three broken cfg builds is caught, one shown by a negative test. CI runs it in
      the wasm job. Opus review: merge, with small fixes done.
    - m13.prerel (D226): nothing assumes a 0.1 or 0.2 release line. RELEASE.md opens with the prerelease state
      (hold D189/D199 stays; `release/0.1` still exists, its removal is the owner's), keeps the procedure for the
      first release and marks the 0.1/0.2 plans superseded. The `semver` CI job is retired with a comment in its
      place; a suite test pins the retirement and the first-release checklist restores both. Group (a) lines in
      README, ROADMAP, HANDOFF, NEXT_TASKS changed; history and manifests (0.2.0) kept. Opus review: merge after
      fixes; fixed.
    - m13.t1b (tidy round): the macro crate's Slang emitter `slang/mod.rs` (4,197 lines) is split by concern into
      15 submodules (kernel, statements, expressions, value_if, declarations, calls, control, arrays, types,
      closures, helpers, operators, usage, lowering, records); mod.rs keeps 169 lines. Moves only: 108 private items
      became `pub(super)`, nothing wider; emitted Slang for 379 modules and 444 kernels is byte-identical with the
      guards off and on. Doc pointers follow. Opus review: merge after fixes (pointers); fixed.
    - m13.uifast (build-time spike m13.btime, R5): `cargo xtask check-ui` judges the 229 plain fixtures from one
      shared `cargo check --workspace --keep-going` call split per package; the 30 fixtures with `env.txt` or
      dependency features (all 7 `build-error:` ones among them) keep their own call. A fixture missing from the
      stream fails, and the shared call's stderr is then reported once. Verdicts unchanged (215 fail, 7 build-fail,
      37 compile of 259); about 500 s to about 70 s on a busy machine (a coordinator-side measurement of the spike
      m13.btime, not kept in the repository). Opus review: merge after fixes; fixed.
    - m13.exmove (m12 sanity follow-up): budget-kit moved to `bench/budget-kit` (bench workspace, history kept);
      main.rs (2,983 lines) split into setup, measure, report, the kernel module and one module per W row, moves
      only; masked before/after output identical on the Radeon 890M. `cargo xtask check-bench --budget-kit` runs
      `--small` and fails on a non-zero exit, a missing row or probe line, a failed check or no `ok` row; the
      nightly bench step lints the kit. Host wall-clock figures after the move are not comparable with earlier
      ones (the bench workspace's release profile: codegen-units 1, thin LTO). Opus review: merge after fixes; fixed.
    - m13.profile (build-time spike m13.btime, R1-R2): dev builds keep line tables only (`[profile.dev] debug =
      "line-tables-only"`, backtraces keep file:line) and the Windows MSVC target links with the toolchain's
      `rust-lld`; the spike measured the incremental macro-edit and runtime-edit gates 25-31 % faster. The variant
      with full debug info for workspace crates saved 19.8 %, under the pre-registered 20 %, so the fallback was
      taken (both figures are coordinator-side measurements of the spike m13.btime, not kept in the repository).
      The release and bench profiles are unchanged, but every Windows MSVC build of the checkout
      (release and `bench/` included) links with `rust-lld`; Linux and wasm32 builds are unchanged.
      Coordinator review (config only).
    - m13.rulings (`db3a60b`): the owner's rulings of 2026-11-22 recorded as D221 to D238 in DECISIONS, and ROADMAP's
      next steps follow them. Records only (DECISIONS and ROADMAP).
    - m13.sortres: work area only.
    - m13.fixtures: closed; done by m13.dedup-tests (above), which holds the shared test fixtures.
    - m13.trail2rec (D4): `bench/README.md` records the walker step of a game prototype test (a local spike, code
      not in the repository): two signals at 2^20 walkers on the Radeon 890M ran 8.06 / 9.00 ms (median / p95)
      against the pre-registered 4.0 / 8.0 ms, so the rule failed; 2^18 fits (2.85 / 3.24 ms); the RTX 5090 ran
      0.39 / 0.66 ms. No threshold reset, no tuning toward one adapter.
    - m13.dtcache: the difftest trait, closure and array modules take each generated batch from a test-only
      cache (one generation per (space or full, seed) per test binary, shared read-only). Seeds, ranges,
      assertions and test counts are unchanged; a hash of the programs at every access (1000 accesses, 256
      batches) is identical before and after. One before/after pair on a loaded machine: the three modules
      500 s to 396 s (-21 %); generation dominated their time (summed over threads, so not a wall-clock
      share). The other modules can reuse the cache in a follow-up. Opus review: merge.
    - m14.pad (D239): `#[pad]` on a struct a uniform reaches makes GUST insert the private padding fields
      std140 needs and generate a `const fn new` taking the user fields in declaration order (pads zero).
      Misuse is E0219; E0208 and E0209 name `#[pad]` for a struct a uniform reaches, not for a storage-only
      one. Eight ui fixtures, unit cases per gap kind, and `tests/uniform_pad.rs` (reflection layout against
      the padded Rust structs, values built with `new` read back on the GPU and the CPU twin). Generated
      Slang for unmarked modules is unchanged. Gpu suite 578 over 60 on the Radeon 890M (lane) and the
      RTX 5090 (merge gate). Opus review: merge after fixes; fixed.
    - m13.splitr: the `gust` crate's `reflect/mod.rs` (5,147 lines) is split by concern, moves only: a 72-line
      `mod.rs` (module docs, `mod` lines, re-exports) and `error`, `model`, `compile`, `read`, `check`, `pod`
      and `json` modules, with the tests under `tests/` by schema (largest file 652 lines). Public paths are
      unchanged through re-exports; 21 items became `pub(super)`. Unit tests 355 and doctests 203 (1 ignored)
      before and after; a token comparison finds every original item exactly once. Opus review: merge.
    - g2.insp (D240, G2): `gust_wgpu::inspect`, a buffer inspector. `device.inspect(&buffer)` reads a buffer
      back and decodes it through the module's type layout into named columns (nested structs, vectors,
      matrices, arrays; padding never becomes a column): a text table and JSON rows (`{"index":..,"values":
      {..}}`) over an index range, per-field statistics (NaN-aware) and a bit-for-bit diff of two snapshots
      (an unchanged NaN is no change, `0.0` to `-0.0` is one). CPU tests decode planted bytes and fail when
      either offset computation is broken; seven GPU tests on the Radeon 890M (lane) and the RTX 5090 (merge
      gate). `wasm32` check clean; the browser path is not exercised. `GPU_SUITE_PIN` 591 over 61 by count.
      Opus review: merge after fixes; fixed.
    - m13.sfix2 (the M13 sanity checks' remaining fixes): `check-cfg` is a step of `check-fast` and
      `check-full`, right after the format check (the full mode with `--require-wasm`; the fast mode's closing
      line names the wasm32 builds it skipped) and gains `gust-algo` without `slang-runtime`; AGENTS lists
      `check-cfg`, `check-bench --budget-kit` and `check-examples --gpu`; VALIDATION names
      `CARGO_PROFILE_DEV_DEBUG=full`; the records above gained the lines and corrections the reviews asked for;
      CHANGELOG and ROADMAP follow D226 and D227; the difftest workspace's rustfmt drift is fixed. Opus review:
      merge after fixes; fixed.
    - m14.rename (D237, D243; group 2's first slice, alone): `#[gpu]` is now `#[gpu_module]` on a module and
      `#[gpu_fn]` on a function, through one expansion path; either attribute on the wrong item is GUST-E0702,
      whose message names the attribute that fits (three unit tests). Diagnostics, DIAGNOSTICS, docs, guide,
      examples, templates and fixtures use the new spellings; decision rows, history and earlier STATUS entries
      keep the old one. The difftest corpus hashes `lib.rs`, so `DIFFTEST_FORMAT` is 15; older formats are
      read with the old spelling and no pin changed (a test pins the format-14 hashes). The misuse errors have
      ui fixtures. Gates on the Radeon 890M (lane and merge gate: the crate profile, the Gpu suite, check-difftest,
      check-examples and check-gallery); the RTX 5090 Gpu suite and check-difftest passed on the merge before the
      review fixes, which changed no emitted code. RTX 5090: owed (quiet window 2026-11-22, D250): check-examples,
      check-web and the Gpu suite on the fixed merge. `GPU_SUITE_PIN` 591 over 61. Opus review: merge after fixes;
      fixed.
    - m13.pin2221 (D242 group 1, after spike m13.sl221; alone, right after the rename): the Slang pin is 2026.22.1.
      Every committed set was regenerated with the real 2026.22.1 toolchain (map-chain, web-vector-add,
      tests/precompiled and its fixture copies, the ten gallery sets, subgroup-reduce, gust-bench-pre, the schema-3
      dump, and the cargo-gust array, uniform and variant testdata with the gust-wgpu array copies, rebuilt from their
      modules in scratch crates; the variant manifest keeps its pre-split entries). No golden, `.wgsl`, `.slang` or
      `.spv` file changed; the reflection records and manifests name the new compiler. SEMANTICS 15.7.2 and 15.7.6
      and the edge-case ledger record that constant out-of-range float-to-int casts now fold at compile time
      (neither route saturates like Rust, D39) and that float vector negation yields `-0.0` (inferred from IEEE, not
      observed on a GPU). The pin-boundary tests gained the old pin as a prefix case. The D46 licence audit of the
      three release archives passed (LICENSES-SLANG). Gates on the Radeon 890M (lane and merge gate, Reflect and
      Slangc suites included). RTX 5090: owed (quiet window 2026-11-22, D250): check-full and check-web; the spike
      ran this compiler's Gpu suite and difftest on the 5090 the same day. Opus review: merge after fixes; fixed.
    - m14.s2r0 (D244 step A): the staged graph's upload copy, readback staging copy and indirect dispatch pass are
      shared helpers in a new crate-private `encode.rs`; `graph.rs` calls them. No behaviour or public change (the
      review compared usages, labels, sizes, offsets, timestamp writes, encoder order and staging lifetimes with the
      old loop). The helpers take a caller's encoder and never submit, the shape D251's caller-encoder batches build
      on. Gates on the Radeon 890M (lane and merge gate: the Gpu suite, check-examples and check-bench). RTX 5090:
      owed (quiet window 2026-11-22, D250): the Gpu suite. `GPU_SUITE_PIN` 591 over 61. Opus review: merge; nits
      fixed.
    - m13.splitm (D242 group 1, step A): the macros' `validate/mod.rs` (6,936 lines) and `expand/mod.rs` (5,822
      lines) are split into modules by concern, moves only: 14 validator modules and 11 expansion modules with their
      tests beside them; moved items became `pub(super)`, nothing wider. Tests that read source text by path follow
      the new files. Three files stay over 700 lines because moves alone cannot cut them (one `impl Visit`, one
      659-line function, one former inline module). Emitted Slang compared byte-identical before and after over
      5,406 macro-test emissions and 1,331 workspace emissions (builder hook, reverted); the review verified the
      moves statically (removed and added lines balance; 1,258 tests before and after). Gates on the Radeon 890M
      (lane and merge gate, check-artifacts, check-difftest, check-gallery and the Gpu suite included). RTX 5090:
      owed (quiet window 2026-11-22, D250): the Gpu suite. Opus review: merge; comment pointers fixed.
    - m13.xproc (D242 group 1, step A): xtask's "could not launch" errors that return go through one helper,
      `process::run_capture_in` (18 sites; every message text unchanged, review-checked site by site; two tests pin
      the format); sites that use `.status()`, handle the error, or say "could not run" stay as they were. No
      `run_tar` helper: both callers already share the command builder and differ in failure handling.
      `precompiled.rs` (3,190 lines) is split into nine modules by concern, moves only, with its tests in matching
      files (52 tests before and after). Gates on the Radeon 890M (lane and merge gate, the full check-precompiled,
      check-artifacts, check-gallery and check-difftest included). RTX 5090: owed (quiet window 2026-11-22, D250):
      none beyond the head run. Opus review: merge after fixes; fixed.
    - m14.devshare1 (D247, D248; group 2, step A): a renderer can share GUST's device. `DeviceOptions::
      device_request` returns the features and limits GUST would ask for (`DeviceRequest`, the one source the open
      also uses); `HeadlessDevice::adopt` takes a caller's adapter, device and queue with the capabilities to check
      (`MissingFeatures`, `AdapterMismatch`, `MissingCapability`; it never changes the caller's device);
      `set_default_device` installs a device as the default before first use (`DefaultDeviceOpened` after,
      `DefaultDeviceCapability` for a device that lacks a default capability); `gust_wgpu::wgpu` is re-exported.
      `examples/window-share` (its own workspace, one wgpu version) presents 60 frames to a window from an adopted
      device and exits non-zero on a deadline; `cargo xtask check-window-example` builds and lints it and CI runs it.
      Tests 1-7 of the plan on the Radeon 890M (test 2 a hand-written oracle; the real-pair case of test 5 is opt-in,
      `GUST_DEVSHARE_REAL_PAIR=1`), and the default-capability refusal under `dev+subgroups`. The window run printed
      `GUST_OK frames=60` on the 890M. Browser adoption is not claimed (slice 1w). `GPU_SUITE_PIN` 604 over 65.
      RTX 5090: owed (quiet window 2026-11-22, D250): the Gpu suite, the window run, test 5's real pair and
      presentation on DX12. Opus review: merge after fixes; fixed (two rounds).
    - m14.s2a1 (D244, group 2 step B): a stage, `gpu_task!`, as a free task: a 1-D extent, a 2-D `(w, h)` shape
      (row-major result) and an in-place `&mut target` form (1-D), with a written capture list of host slices and
      scalars. It lowers through `par_for!`'s generator (same artifacts, record kind, routing and twin; existing
      emitted code unchanged). `task.submit()` returns a future of the result on every target, `task.dispatch()`
      waits on native. New codes E1001 (form), E1002 (a capture the macro cannot see, naming the list entry to
      write), E1003 (a write to a capture), E1007 (index rank), E1008 (an in-place stage touching its target at
      another index, including through a rebound index or an alias), each with a ui fixture or macro test.
      `examples/task-basics` is exact against host code and the twin on the Radeon 890M. Known gap against D251: a
      submit makes 2 queue submissions (3 on a recycled zeroed output), all made by `gust::task::submit_and_read`,
      which slice m14.encb replaces with a one-submission path without changing generated code. RTX 5090: owed
      (quiet window 2026-11-22, D250): task-basics and the Gpu suite. Opus review: merge after fixes; fixed (two
      rounds).
    - m14.encb (D251, group 2 step B): GUST batches recorded into a caller's command encoder.
      `HeadlessDevice::encode_batch` records and never submits (fallible work before the first pass, except a
      `pixel` attachment: discard the encoder on `Err`); `EncodedJob::submitted(&index)` gives the `WgpuJob`;
      `submit_batch` uses the same path. `submit_batch_read` / `encode_batch_read` put dispatch, clear and a
      read-back copy in one submission (3 before); a dropped `EncodedRead` retires its staging buffer.
      `gust_submissions()` counts every GUST `queue.submit` (one wrapper, a source-scan test). Ordering rules in
      the guide ("Batches in your own encoder"). Measured on the Radeon 890M (median of 400 frames, 2^12
      elements): encode form 0.0095 ms over one raw submission. `GPU_SUITE_PIN` 618 over 66. Not yet done:
      `gust::task::submit_and_read` still makes 2-3 submissions; its switch to `submit_batch_read` is the next
      slice. RTX 5090: owed (quiet window 2026-11-22, D250): encode_batch tests and the Gpu suite. Opus review:
      merge after fixes; fixed; re-read MERGE.
    - g2.cap (D240, debugging design r2 section 2.5): capture one GPU call and replay it on the CPU twin. Generated
      `capture(&gpu, &call)` (test builds and `--cfg gust_dual`) validates the call with the device's own dispatch
      validation, copies every bound buffer and uniform, and returns `gust::capture::Captured` with `run_element`
      (one invocation), `run_until` (twin order up to an id) and `run_all` (the twin's whole launch, padding
      included). `DeviceOptions::with_capture` makes read-only storage copyable; without it the error names the
      option. Textures and samplers: a typed `Unsupported`; no twin (or no portable body): `NoTwin`. Limit stated:
      replay is the twin's order, not the GPU's history; a kernel with variants replays its portable body. Capture's
      read-back goes through the counted submit path. Radeon 890M: capture tests 10, `GPU_SUITE_PIN` 629 over 67.
      RTX 5090: owed (quiet window 2026-11-22, D250). Opus review: merge after fixes; fixed; re-read MERGE.
    - m14.taskone (D251): a `gpu_task!` submit is one queue submission on the GPU device. `gust::task::submit_and_read`
      calls `MapHost::start_read`, a provided hook that `HeadlessDevice` overrides with `submit_batch_read`, so the
      dispatch, the clear of a recycled output and the read-back copy share one command buffer. One corner keeps its
      own submission: an empty captured slice on a recycled pool buffer is cleared through `MapArg::bind` before the
      task refuses it (`IndependentLengthEmpty`); documented and pinned by a test. Radeon 890M: task-basics GPU tests
      and `check-examples --gpu` pass. RTX 5090: owed (quiet window, D250). Opus review: merge after fixes; fixed;
      re-read MERGE (follow-ups: a test for the hook dropping its clear list, round 1 zero hits in the recycled test).
    - m14.gskip (faster gates S3): `check-gallery --skip-web` leaves the web-hello browser run out when the GPU part
      is selected (refused otherwise) and reports the page as no browser evidence, never a pass; the skipped line
      names the command that asked for it (`check-full --skip-web` or `check-gallery --skip-web`). A gate that holds
      only one adapter can now run the native gallery GPU entries and leave the browser page to a both-adapter run.
      Opus review: merge after fixes; fixed.
    - m14.rtfix1 (Breeze gap G16, graph overhead): `ComputeGraph::validate` checks hazards against a per-buffer
      history (amortized linear, a reachability bitset per node) instead of the pairwise loop; a seeded oracle checks
      it against the old loop. A node keeps its bind group between runs. Read-back staging buffers come from the
      device's buffer pool up to a 64 MiB class (pooled, uncleared, counted in the stats and the cap); larger
      transfers and every upload use a fresh staging buffer (upload pooling measured no gain and was reverted).
      `GPU_SUITE_PIN` 642 over 67 (Radeon 890M, merge gate). RTX 5090: owed. Opus review: merge after fixes; fixed;
      re-check merge after fixes; fixed.
    - m14.cifix: dev's GitHub CI, red since 2026-11-22, fixed at the causes. After m13.splitr the tool-free doctest
      step's `--skip` substrings no longer named the moved reflect items, so CI's helper-less `unit` runner ran six
      helper doctests; the skips use the post-split paths and a guard test checks that every skip names an item of
      the crate. Two stable rustdoc links (`release` job R5), thirteen wasm32-unresolved links in gust-wgpu (nightly
      docs.rs build) and the precompiled fixture's formatting (`precompiled` job) are fixed. CI stopped each job at
      its first failure, so the later steps of those jobs are proven by the first CI run after the merge. Opus
      review: merge after fixes; fixed.
    - m13.splitd: the difftest crate's three largest files (ast, generator, interp) split into module directories.
      A move only: every old line lands in exactly one new file in its old order; no behaviour change. Opus review:
      merge.
    - m14.s9 (gates S9): CI parity inside xtask. The Unit suite's two tool-free doctest steps strip their own child
      environment, so a machine with Slang runs them as CI's helper-less unit job does; `check-release --docs-only`
      runs only R5's stable rustdoc pass; the tests/precompiled fixture's fmt and clippy are Unit steps, and the
      tests/difftest format check runs even with `--skip-difftest`. Opus review: merge after fixes; fixed, re-checked.
    - m14.optlvl (gates): `gust-algo` builds at opt-level 3 in the dev profile, so its CPU-side test loops stop
      dominating the Unit and Gpu suites. An opt-level change for gust-compute-wgpu is a later spike. Opus review: merge.
    - m14.s5a (gates S5a): `check-precompiled --prepare` and `--adapter-runs`. Prepare builds and checks everything that
      needs no adapter and stamps HEAD, a tree hash (incl. untracked files) and each GPU binary's sha256; adapter-runs
      refuses a stale stamp, runs E1's Slang-free checks, then the E1, E3 and E8 runs. Prepare 299 s outside the GPU
      lock, adapter runs 6 s under it (890M), against 382 s for the full run. Opus review: merge after fixes; fixed,
      re-checked (merge).
    - m14.mapw1 (D253, D254): `#[gpu_fn]` inside a `#[gpu_module]` module maps over the module's own structs. New
      refusals E0701, E0714, E0715; CPU-profile execution in tests/cpu-target; SPIR-V goldens for the struct maps
      validated by spirv-val. The builder's last map runs skipped the GPU lock and name no adapter; the merge gate's
      890M Gpu suite is their evidence. Vec4/Mat4 and nested structs follow after s2a2 (D254). Opus review: merge after
      fixes; fixed, re-checked (merge).
    - m14.dualsplit (gates): `check-dual --runs-only` runs only the example runs that open an adapter, in the target
      directories `--check-only` leaves warm, which now also builds the run binaries in exactly their states (one
      directory per build state: `dual`, `dual-nocfg`, `dual-native`, so no step flips another's cache). Runs-only
      prints any cargo `Compiling` line, so a compile under the GPU lock is visible. check-only about 40-67 s outside
      the lock, runs-only 10-12 s under it. Opus review: merge after fixes; fixed, re-checked (merge).
    - m14.s2a2 (Breeze): `gpu_batch!("name", on(&device); in_flight(1); |b| { .. })` and `gust::batch`. A batch of
      stages is validated once and sealed; each stage's pass (pipeline, bind group, workgroup counts) is prepared at
      seal time, and a frame (`begin`, `write`, `set`, `ticket`, `submit`) encodes the prepared passes and read copies
      and submits once. Tickets are `Send` on native; `Batch` and `FrameRun` stay on the thread that built them (D257).
      CPU twin on `CpuDevice`; GUST-E1005/E1006; UI fixtures batch-body, batch-form, batch-scope (pin 280). GPU:
      batch-basics on the 890M and the RTX 5090 (18 passed each), check-examples --gpu 80 pinned; mutation M3 (no
      abandon) caught on the GPU and the twin. SB1 host-span ratios (0.74-0.83) are from a fixed-order harness and
      light 890M kernels may measure the clock state (Breeze); not a speed claim. Opus review: merge after fixes;
      fixed, re-checked (merge).
    - m14.s5c (gates S5c): the golden SPIR-V compiles of `check-artifacts` (and of `check-feature vectors` and
      `uniforms`) run in a bounded pool of slangc processes; results are collected in job order, so the first error
      and the file names are the serial run's, and two jobs that would write one output file are refused before any
      compile. Golden phase 113 s to 33 s on the 890M; check-artifacts about 330 s to 270 s. Opus review: merge after
      fixes; fixed, re-checked (merge).
    - m14.s8b1 (gates S8b): more threads for the host work of the two slowest gust-wgpu GPU test binaries:
      naga_layout's shader compiles use half the hardware threads (4 to 8, was at most 4) and pixel builds its host
      reference on scoped threads with the same cap. 890M: naga_layout 26.8 s to 17.0 s, pixel 31.4 s to 12.0 s;
      uncapped runs were slower. The RTX 5090 run is owed (no-5090 window). Opus review: merge after fixes; fixed,
      re-checked (merge).
    - m14.dualf (gates): each `check-dual --runs-only` step prints cargo's `Finished` line beside any `Compiling`
      line, reads only up to cargo's first `Running` line, and fails when no `Finished` line appears, since a quiet
      cargo would otherwise prove nothing; m14.dualf2 forces cargo's quiet and verbose settings off for every
      check-dual step, so a cargo config cannot hide or cut those lines. Live 890M runs: one `Finished` and no
      `Compiling` line per step. Opus review: merge after fixes; fixed, re-checked twice (merge).
    - m14.s2e part 1 (Breeze): in a stage of a `gpu_batch!`, a `Stage<bool>` entry or a `bool` result type is
      GUST-E1004 (a buffer holds a `bool` as a `u32` word); a stand-alone `gpu_task!`, `map` and `par_for!` are
      unchanged. UI fixture batch-bool (pin 281). Enum elements (part 2) follow s2c. Opus review: merge after fixes;
      fixed, re-checked (merge).
    - m14.s8f (gates S8f): `cargo xtask check-bench --functional` builds gust-bench in a new `functional` profile
      (release settings without cross-crate LTO, 16 codegen units); publishable runs keep `release`. The rebuild a
      merge gate pays fell from about 115 s to 53.5 s on the 890M, with identical functional results; the merge
      gate's prebuild builds the same profile. The RTX 5090 run is owed. Opus review: merge after fixes; fixed,
      re-checked (merge).
    - m14.s8c (gates S8c): `cargo xtask check-difftest --prepare` does the adapter-free part of the GPU differential
      test (generation, CPU oracle, both test executables) and stamps HEAD, a tree hash read before the builds, the
      seeds, a fresh records directory and each executable's sha256; `--runs-only` refuses a stale or changed stamp,
      compiles nothing and runs both batches and `short_circuit` on the adapter. The Gpu suite takes
      `--skip-difftest`, so a merge gate prepares outside the GPU lock. 890M: whole 260 s, prepare 62 s outside the
      lock, runs-only 162 s under it (98 s less lock time); 136 of 136 programs, 0 mismatches, 544 records identical.
      The RTX 5090 run is owed. Opus review: merge after fixes; fixed, re-checked (merge).
    - m14.enumr: `HeadlessDevice::enumerate` and `enumerate_async` retry an empty adapter list with the attempts and
      pauses of device creation (`retry_empty_list` is built on `retry_no_adapter`), since wgpu's Vulkan enumeration
      returned an empty list a few times in test runs; NEXT_TASKS keeps the remaining gaps. device_options 10 of 10
      on the 890M; the RTX 5090 run is owed. Opus review: merge after fixes; fixed, re-checked (merge).
    - m14.enumr follow-up: the next merge gate's full Gpu suite run on the Radeon 890M counted 650 passed over 67
      result lines, all green, against a pin of 647: the three new enumeration unit tests had not moved
      `GPU_SUITE_PIN`. The pin is now 650 over 67.
    - m14.e8cache (gates T2): `cargo xtask check-precompiled` E8 builds its consumer in a persistent target
      directory, so the dependencies stay built between runs; packaging, unpacked sources and the lock stay fresh per
      run, and the four packaged crates and the consumer are cleaned before each build, so they always rebuild. E8
      verdicts identical, cache size flat. 890M: build step 125 s cold, 28 s and 26 s warm; the RTX 5090 run is
      owed. Opus review: merge after fixes; fixed, re-checked (merge).
    - m14.galw (faster gates): `cargo xtask check-gallery`'s Slang part builds in one target directory again, and the
      scratch copy carries the repository's `.cargo/config.toml`, so cargo reads the same configuration there as in
      `gallery/`; before, every switch between the two source trees rebuilt the dependency graph (the linker setting
      is the likely cause, inferred from timings). Every `$` step prints its elapsed seconds; `copy_gallery` and the
      scratch-artifacts guard have tests. 890M: Slang part 905 to 1010 s before, 73 to 101 s warm after, all ten
      entries byte-identical; `--no-slang` 70 s; the RTX 5090 run is owed. Opus review: merge after fixes; fixed,
      re-checked (merge), plus a follow-up so the config copy is skipped when the repository has none.
    - m14.mapw2 (wide fields in `map`): two GPU tests in `crates/gust-wgpu/tests/map.rs` run `map` over a struct with
      `u32`, `Vec4`, `Mat4` and fill fields and over a struct that holds it, every field compared exactly against a
      host reference; at every size no matrix is symmetric and each matrix times its `dir` differs from its transpose
      times `dir`, so a wrong orientation would show in the values. The fixture gains `frame_mix` and `slot_step`
      (golden reblessed), the CPU target gains `map_case.rs`, and `naga_layout` covers the struct-matrix arm. A layout
      mutation (`row_major float4x4`) was caught by the run-time reflection check before any value comparison; the
      value check alone was not shown on the GPU. `GPU_SUITE_PIN` 650 to 652 at the merge. Radeon 890M only; the
      RTX 5090 run is owed. Opus review: merge after fixes; fixed, re-checked (merge), plus the orientation check.
    - m14.s2f1 (gust-algo recording, D259): owned `'static` plans (`ReducePlan`, `SumWrappingPlan`, `ScanPlan`,
      `CountPlan`, `CompactPlan`) made from a device, a variant and a length append their dispatches to a public
      `record::Sink` over borrowed operands of any `record::Operand` (`GpuVec`, `GpuBuffer`); a wrong length is
      `Error::Length` with nothing appended, length 0 is `Error::Empty`. `record::Recording` is built on them.
      Differences from D259, named by the lane: `Operand` adds `operand_len()` because `Resource` has no length, and
      operands are `Kind = Storage`; S4(a) was dropped because `check-cfg --require-wasm -p gust-algo` fails under
      the strict web profile (its kernels need precompiled artifacts the crate does not include), which is also what
      keeps gust-algo out of s2f2's check-web. Seven record GPU tests pinned (70 gust-algo adapter tests); four
      mutations (exclusive flag, max as min, scatter removed, length check removed) each failed their test on the
      890M. Open for s2f2: the plan docs say two runs must not be in flight at once, against D259's frames in
      flight. Radeon 890M only; the RTX 5090 run is owed. Opus review: merge after fixes; fixed, re-checked (merge).
    - m14.prepiso (faster gates): `cargo xtask check-precompiled --prepare` builds E6a to E6j in one target
      directory per profile and release setting and E6i in its own, so E6d no longer flips `GUST_PROFILE` on the
      release unit that E3 shares; E7b builds in a persistent export target that outlives the run (E6k to E6o stay
      on the shared scratch target). 890M: `--prepare` median 168 s before, 125 s after (E3 15 to 3-4 s, E7b 35 to
      5-6 s, E6 unchanged); verdicts and the final summary line identical; about 1.35 GB of new directories inside
      the lane or gate target; each target pays one cold `--prepare` (about 400 s) after the merge. The stamp's
      binary hashes differ between runs of the same code, so a hash comparison was void, not passed. Follow-ups:
      fold the refusal-only E6 directories, and read CI's cold `precompiled` job after the push. The RTX 5090 run
      is owed. Opus review: merge; should-fix wording and a unit test of the directory choice done.
    - m14.s2c (frames in flight, D258): `in_flight(n)` takes 1 to 4 over the batch's one set of buffers, kept apart
      by queue order; `begin` waits only when `n` frames are in flight, for the oldest. `FrameRun::encode` records a
      frame into the caller's encoder and `Encoded::submitted` reports the caller's submission; a frame recorded
      that way counts by its report (a reported frame's `set`s hold, a dropped frame's are discarded and the next
      frame re-records every parameter). Twin and GPU tests for the persistence rule, refused sets and writes,
      dropped encoded frames and staging-lease retirement; a removed `Claim` requeue failed its test. SB1p
      (`in_flight(2)` against 1, Radeon 890M): 1.462 at 2^10 (likely clock-bound), 1.292 at 2^16, 0.997 at 2^20; no
      speed claim. Breeze's harness found `in_flight(2)` at 100 % activity slow and unsteady on the 890M (its D4b,
      measured, cause open). Follow-ups: pin the eight `twin_*` tests in `CPU_REQUIRED_TESTS` (and read `tests/` in
      the pin check), a GPU test counting the staging retirement in `finish_if_ran`, and re-recording only the
      parameters that changed in the encode form. Radeon 890M only; the RTX 5090 run is owed. Opus review: merge
      after fixes; fixed, re-checked (merge).
    - m14.s8g (faster gates): the Gpu suite takes `--gpu-jobs <n>` (default 3; 1 keeps the old single call). One
      `cargo test --no-run` lists gust-compute-wgpu's test executables; the runner starts them longest first, three
      at a time, each with the package environment cargo would give it (inherited package variables removed; a
      build script is refused with a pointer to `--gpu-jobs 1`), prints each job's output as one block in job
      order, also every finished job's block after an early stop, and kills the running jobs on a failure or the
      900 s job limit. 890M: 302 s with one call, 169, 187 and 209 s with three jobs; 650 passed over 67 on its
      base, 652 with m14.mapw2. A fix-round run took 260 s while another lane's Unit suite shared the CPU and the
      lane's `--no-run` built two crates under the lock; not a regression. The RTX 5090 run is owed. Opus review:
      merge after fixes; fixed, re-checked twice (merge).
    - m14.difftpar (faster gates): `check-difftest --runs-only` runs its three parts at once on the prepared
      executables: the dev batch, the `short_circuit` test and the dev+subgroups batch, each with its own report and
      state directory (the two batches get distinct run paths). Parts are joined in the serial order and each part's
      output is printed as one block when it ends; a failing or panicking part fails the step after all three
      finished, and the exported-record comparison follows both batches as before. A whole run keeps the serial
      order, because it builds. 890M: 181 s median before, 87 s after; every judged line identical (136 programs,
      the `short_circuit` verdict, 544 exported records). The RTX 5090 run is owed. Opus review: merge after fixes;
      fixed in two rounds, re-checked (merge).
    - m14.utime (faster gates, measurement): every step of `cargo xtask test --suite <name>` prints its seconds when
      it returns (also a failing step, before the error), and a passing run prints its five slowest steps and the
      summed step seconds against the wall. No step, order or exit code changes. One cold Unit run put check-cpu
      and check-ui first (builds included); the merge gates' Unit logs give the warm split. Opus review: merge.
    - m14.expar (faster gates): `cargo xtask check-examples --gpu` builds every example's test executables first
      (`cargo test --no-run`; `--prebuild` does only that, so a gate can build them before it takes the GPU lock)
      and runs them three at a time through the shared GPU job runner instead of one `cargo test` per example in a
      row. Examples keep their feature sets (a test checks each group's manifest features), an example that builds
      its own kernels keeps its own group, stale executables are refused, each example's run is bounded and each
      group's output prints as one block. 890M, interleaved: 117 s median before, 43 s after; the same 92 test
      names and passed line. The RTX 5090 run is owed. Opus review: merge after fixes; fixed, re-checked (merge).
    - m14.s2cf (frames in flight, the open items of m14.s2c's review): a frame recorded into a caller's encoder
      records again only the extent records of the stages whose parameters were set in it or left stale by an
      earlier such frame, and a frame made by `submit()` clears that list (this narrows m14.s2c's "re-records every
      parameter"); a hidden counter (`Batch::extent_records`, test support, D111) lets tests see it. A dropped CPU
      frame whose submission failed after its records ran marks its parameters stale. The ten CPU twin tests are
      required by `check-cpu`, whose pin check reads a package's `tests/` folder (a renamed test failed it); a GPU test
      counts the staging retirement. Not closed: in a stream of encoded frames only (Breeze's steady form) the list
      never empties, so those frames keep re-recording every parameter ever set; a follow-up clears it by the
      encoder's confirmation (measure first). One early mutation run passed without a recorded cause; the tests in the
      final tree catch the plausible edits (read, not run). Radeon 890M only; the RTX 5090 run is owed. Opus review:
      merge after fixes; fixed, re-checked (merge).
    - m14.goldout (faster gates): `cargo xtask check-artifacts --goldens-only` compiles and validates the fixture
      goldens (slangc, spirv-val, spirv-dis) and opens no adapter, so a merge gate runs it outside the GPU lock;
      `--skip-goldens` runs the rest (the examples part needs an adapter). Together they check what one plain run
      checks; each form names the half it left out, and the options refuse each other. The adapter-reaching
      verification paths take a type that cannot carry `--goldens-only`, and a source test pins that the goldens
      path calls no cargo, adapter, example, helper or browser step. `verify --mode artifacts --record` and
      check-full still run both parts. 890M: check-artifacts under the lock 202 s median before, 123 s after (the
      goldens move outside, about 45 to 52 s with no GPU). Opus review: merge after fixes; fixed, re-checked (merge).
    - m14.benchw (faster gates): `check-bench --functional` passes `--warmup-secs 0` (its verdict never reads the
      warm-up), and on an adapter that is not NVIDIA gust-bench makes no `nvidia-smi` query, says so in one line
      and records those fields as null (`p0_reached` unknown rather than missed). NVIDIA runs are unchanged.
      890M: 64.3 s before, 24.2 s after; part of that saving was the skipped `nvidia-smi` calls, so an NVIDIA gate
      saves less. Opus review: merge.
    - m14.benchfix (a failing bench test): `cargo test -p gust-bench` failed since m11.psplit-a, because the
      particles layout test counted reflections whose entry point is `gpu_kernel_step` and found the step kernel's
      body and its split form (D209, D214). Neither artifact is stale (`cargo gust check` matches all 24 kernels).
      The test now selects the body and its split through the manifest's `split_of`, asserts exactly one of each,
      and runs the unchanged layout checks on both. Not closed: nothing automated runs this crate's tests or
      `cargo gust check` on `bench/gust-bench-pre`. Opus review: merge.
    - Gate t22 (dev `b15fb30b`, Radeon 890M, every check green): the first gate with the fixture goldens outside
      the lock (57 s) and without building the example binaries ahead (R3 killed: check-artifacts took 203 s and
      222 s with it, 210 s without, 165 s here). The 890M lock was held 647 s after a 415 s wait behind other holders, the
      both-lock gallery step 67 s; about 44 minutes wall. Owner rulings D263 to D267 recorded after it.
    - m14.uigroup (faster gates): check-ui runs two or more fixtures that share an env.txt in one `cargo check
      --keep-going` call, as it already did for the fixtures without one; fixtures with
      features or a `build-error:` expectation keep their own call. 281 fixtures: 240 in the shared call, 15 own
      calls (groups of 23, 3 and 3; 5 single-env fixtures; 7 `build-error:` fixtures). Every call carries a label,
      so a failure names its call. Warm check-ui 89 s before, 49 s after. The verdict set over all fixtures is the
      same as dev's. A mutation (one fixture's expected line changed) failed and named only that fixture, but it
      ran before a last edit of `ui.rs`; the final tree passed check-ui and was not mutated again. Not closed:
      README.md says each set of variables shares one call, but a set of one fixture runs alone; one doc line in
      `ui_stream.rs` is 129 columns wide.
      Opus review: merge after fixes; fixed, re-checked (merge).
    - m14.s2v (D261): `Batch::view(&handle)` gives a stable `View` of an input or a stage result, and
      `GpuBuffer::as_binding()` binds its live elements (one zeroed placeholder element for an empty buffer). GPU
      tests view both the input and the output across frames and check what a pass before and after `encode`
      reads; a write that bypasses the frame's encoder fails two of them. The API allows one encoded frame that is
      not yet reported, so the test of two frames in flight is sequential, and that mutation is caught only at
      `in_flight(1)`. A CPU twin checks the before-and-after reads. Radeon 890M and RTX 5090: 5 of 5 view tests
      each. Opus review: merge after fixes; fixed, re-checked (merge; three doc nits fixed by the coordinator).
    - m14.s2f2a (D262): the route from a batch to gust-algo's plans. `gust` declares the hidden op trait
      (`Op`, `OpDraft`, `Outputs`, `Empty` in `batch/ops.rs`); gust-algo implements sum, sum-wrapping, min, max,
      reduce, count, scan and compact for the GPU device (`HeadlessDevice::prepare_list`, plans built in the
      build block) and as a host form for the CPU device (`CpuDevice::prepare_fn`). Builder-API tests run each
      op on both devices, two frames in flight, an op reading another op's output, a wrapping sum past 2^32 and
      a zero-length stage refused with its name; three mutations were each caught. The macro forms arrive with
      s2f2c. Radeon 890M and RTX 5090: 147 + 6 gust-algo tests each. Opus review: merge after fixes; fixed,
      re-checked (merge; doc wording on the CPU form's length and two line wraps fixed by the coordinator).
    - m14.nits1: leftover review nits from m14.s2v and m14.uigroup. Test 3 of `batch_view` now records a pass
      before `encode_frame` that reads frame A's outputs (the depth-2 ruling); a `write_buffer` mutation makes it
      fail on the Radeon 890M. The read view doc takes the ruled wording; xtask ui gains a `group_call` helper
      with a test. Passed on the Radeon 890M, the RTX 5090 and the CPU twin.
    - m14.artex: `cargo xtask check-artifacts` runs its example mains three at a time by default
      (`GUST_EXAMPLE_JOBS=1` runs them one after another). A pure function judges the batch: every main that failed
      or never ran is named and later mains keep their records; the width is parsed before any GPU step. A soak on
      the Radeon 890M saw no start-up failure of a main.
    - m14.s2f2b (D262): the core rules of reductions in a batch. A stage sealed at length 0 follows its op's
      rule before any upload: Identity writes the op's identity in the frame's encoder, Nothing skips the stage,
      Refuse returns `Error::Empty` with nothing encoded. `StageRec::len` is the one place the length is read (the
      seam for s2b); the hazard check covers every buffer an op writes and `Error::Overwrite` names a later stage
      that writes an op output. Passed on the Radeon 890M, the RTX 5090 and the CPU device.
    - m14.s2f2c (D262): reductions in a batch, the macro form. A build block's `let total = gust::sum(&x);` (and
      `sum_wrapping`, `min`, `max`, `reduce`, `count`, `scan`, `scan_exclusive`, `let (idx, n) = gust::compact(&f);`)
      records the gust-algo op as a stage; `GUST-E1009` refuses an op that is not the whole init of a named `let`,
      `GUST-E1010` an op in a crate whose manifest names no `gust-algo` dependency (a renamed one does not count). The
      macro form equals the builder API and the host, twin and GPU. Native only: the op kernels have no precompiled
      artifacts, so a batch with an op needs `gust-wgpu`'s `slang-runtime`; in a browser batch they stay unavailable,
      where the build block returns the run-time compile error. Passed on the Radeon 890M, the RTX 5090 and
      the CPU device. Opus review: merge; two fix rounds.
    - SB1p, the RTX 5090 half (D269): `in_flight(2)` against `in_flight(1)` at 2^10, 2^16 and 2^20 gave 1.74 to
      1.80, 1.81 to 1.91 and 0.96 to 1.02 over three runs at 201b097e. By the rule registered before the run
      (at least 1.3x on one adapter) frames in flight are kept as designed. No speed claim while D189 holds.
    - m14.s2e2a (D270, D271): `#[derive(GpuEnum)]` and the `gust::GpuEnum` trait for a field-less `#[repr(u32)]` enum
      (`from_word`, `to_word`, a validating `TryFrom<u32>`, each a `match` over the discriminants); `GUST-E1011`
      refuses every other shape at its token. `Copy` and `PartialEq` come from the supertraits. Nothing in a batch uses
      it yet (s2e2b). Evidence: Unit, doc and ui tests; mutations caught (a wrong mapping, a dropped supertrait). Opus
      review: approve with fixes; one fix round.
    - m14.s2c-web: `examples/web-batch-frames`, a second check-web page. A `gpu_batch!` with `in_flight(2)` in
      headless Chrome records and submits frame N+1 while frame N's ticket is pending (its first `begin` must return at
      once), a third `begin` must wait, and every ticket equals the host exactly. Mutations to `in_flight(1)` and
      `in_flight(3)` fail with the page's own messages. Evidence: Gpu (WebGPU, Chrome 158.0.8127.37, nvidia blackwell),
      the adapter Chrome picked. Opus review: merge after fixes; one fix round.
    - m14.s2b1 (D261, D272): a batch is resized between frames for kernel stages. `FrameRun::set` of a shape
      parameter (or a `Derived` value: `p.map(..)`, `p.count()`) stages new zeroed buffers and re-prepared stages;
      they commit, and `Batch::generation` moves, only when the device took the frame, so a failed or dropped frame
      leaves the batch as it was. A `set` that would change a buffer the frame already wrote or reserved is
      `Error::ShapeMismatch` (D272: set the shape first); a resize that reaches a library op stage is
      `Error::OpResize` until s2b2. Radeon 890M and RTX 5090 (resize tests; the last wording round re-ran the 890M
      only), CPU device; mutations caught. Opus review: merge after fixes; three fix rounds.
    - m14.judgeprof: the bench judge refuses a run built with a cargo profile other than `release` (from the s8f
      review). `build.rs` derives the profile from `OUT_DIR` (`unknown` when the layout is not recognised), the run
      file records it as `build.profile`, and the two `profile` fields no longer claim `release` for a `functional`
      build. The judge checks the profile name, not its settings. Unit tests and a mutation; no GPU run. Opus review:
      merge; one fix round. Found on the way: the bench workspace has no fmt or clippy check beyond `budget-kit`.
    - m14.s2e2b (D270): a batch stage body reads a `Param<E>` of a `#[derive(GpuEnum)]` enum and `match`es on it.
      The derive hands a private copy of the enum to a second `gpu_batch!` expansion step, which emits it and a decoder
      into the stage's Slang (so the content hash covers it) and checks the copy against the type the host packs
      (per-variant asserts and an exhaustive match: a mismatched copy is a compile error). A renamed import and a
      same-name clash get their own messages; an alias or a generic parameter type is not accepted (E1005); the enum
      must be in the same crate. A block with no user type expands token for token as before (golden test).
      Radeon 890M and RTX 5090 (enum_param), check-examples on the 890M; mutations caught. Opus review: merge after
      fixes; one fix round, re-check merge. Notes for later: the decoder's last-variant fallback is for parameters only
      (stored elements follow D270: the twin panics, the ticket reports InvalidEnum, s2e2c); the blanket
      `impl<E: GpuEnum> ParamType` rules out a second blanket on `ParamType`, so a D254 struct gets a per-type impl
      from its derive.
    - m14.s2b2 (D262, D274): a batch with library op stages is resized between frames. A `set` of a shape parameter
      re-plans each op stage for the new length (`Error::OpResize` is gone); the plan joins the staged state and commits
      with it, so a refused or dropped frame keeps the old plan, and the two most recent plans per op stage are kept
      (measured on the 890M: a back-and-forth resize builds no plan twice). A plan binds the frame's own buffers; scan
      and compact outputs follow their input and move the D261 generation, reductions keep one-element outputs. A `set`
      may take submissions of its own; the frame after it is one. Radeon 890M and RTX 5090 (resize_ops, gust-algo batch
      tests), check-examples on the 890M, CPU device; mutation caught. Opus review: merge after fixes; one fix round,
      re-check merge.
    - m14.pfbg2 (D273 performance track, proxy ruling qw1): consecutive dispatches of a batch that run the same
      kernel over exactly the same resources share one bind group (pipeline entry and every binding compared; split
      launches and graph-slot reuse reset the run). Measured on W1 1M on the RTX 5090, three seeds: no GPU-time gain
      (docs/BENCHMARKS.md, outcome D); merged for the host-side saving, a side reading. Radeon 890M and RTX 5090 (full
      Gpu suite), kernel-guard mutation caught. Opus review: merge after fixes; should-fixes in the tree before merge.
    - m14.s2e2c (D275): a batch input, a stage result and a `Stage<E>` handle may hold a `GpuEnum`. A stored word
      that is no variant decodes as the last variant on the CPU twin and the GPU alike, through one decoder per module
      shared with parameters; a ticket or `read` reports `Error::InvalidEnum { batch, stage, index, word }` for the
      lowest bad index. An enum element needs a variant of word 0 (GUST-E1012, enforced by the macro only). `Stage::words()`
      is raw, also after `retype`, and `FrameRun::write` refuses it. A user struct as a `gpu_batch!` input is now taken
      for an enum (documented; `gust::batch::build` is the way around). Radeon 890M and RTX 5090 (enum_element incl. the
      fallback test), check-examples on the 890M, CPU twin; mutations caught. Opus review: merge after fixes; one fix
      round, re-check merge. Open for s2e2d: in-place targets, `state` and host slice captures of enum elements; `view`
      is still `GpuPod`-only; the ticket clones the stage name; no 2-D `-> Phase` test.
    - m14.benchfmt: the gates format, lint and test the bench workspace. The fmt and clippy steps also run over
      bench/Cargo.toml (all members and targets, -D warnings); the Unit stage runs the gust-bench CPU tests tool-free
      with the Vulkan driver hidden (adapter tests skipped by exact name) and a `cargo gust check` of gust-bench-pre
      with --allow-slang-mismatch. Bench files reformatted only. Open: adapter bench tests in a gate (m14.benchgpu);
      the added cold-build cost in CI is unmeasured. Opus review: merge after fixes; one fix round, re-check merge.
    - m14.s2e2d (D276): an in-place target `&mut Stage<E>` may hold a `GpuEnum`. A store writes the variant's word,
      a load decodes through the one decoder (last-variant fallback, D275), the zero-word rule (GUST-E1012) applies at
      the target, and compound assignment and atomics on it are GUST-E0122. `Batch::view` takes any element type and
      returns a view of the stored word; ticket names are shared. `state` has no batch form and host slices stay
      GUST-E1005 for every element type (D276). Radeon 890M and RTX 5090 (batch-basics incl. enum_store, frames and a
      resize), check-examples on the 890M, CPU twin; store-encode and E0122 mutations caught. Opus review: merge after
      fixes; one fix round, re-check merge.
    - m14.pfft (D277): frame timing on the batch frame path. `FrameTiming { Off, Frame, Passes }` at batch build,
      `FrameRun::time()` per frame, a non-blocking `FrameTime` from the submitted frame (one span from the first pass's
      begin to the last pass's end; at `Passes` one entry per stage), `Batch::frame_timing()` up front; `Ok(None)` on
      the CPU twin, without timestamp queries, on wasm32 and for `Off`, which creates nothing. The span agrees with the
      bench's per-dispatch quantity (probe C5) on the Radeon 890M and the RTX 5090; timing on costs about 0.4 ms per timed
      frame on the 5090 and a few percent on the 890M (probe C6, in the guide). Both adapters (frame_time, batch-basics),
      the no-timestamp route; span-end and Off mutations caught. Opus review: merge after fixes; one fix round, re-check
      merge. Open: pf.ft2 (split the per-frame cost; batched resolve and map), pf.ftweb.
    - m14.lim-a (D280): `DeviceOptions::with_storage_buffers(n)`, off by default, asks for n storage buffers per
      shader stage at open; an adapter offering fewer is `DeviceLimit` before any device exists, n below 8 and wasm32
      are refused by name, `device_request` carries n, adopt raises nothing, launches compare against the opened
      limits, and the exported snippet of a kernel over 8 names the limit it needs. wgpu 30.0.1 reports 429391872 (Radeon
      890M) and 524288 (RTX 5090) storage buffers per stage; a device opened with 16 got 16 on both. Both adapters
      (storage_buffers, limits); open-check, option-ignored, request/launch mismatch and off-by-one mutations caught.
      Opus review: merge after fixes; one fix round, re-check merge. Limitation: `par_for!` and `map` stage their slices
      in pooled buffers before the launch check, so a refused launch has taken and returned them (nothing outstanding,
      no pipeline). Open: lim-b (batch-build refusal, `compact` with separate keep and count buffers, check-web over 8,
      the raised-device precompiled case), m14.lim-web.
    - m14.s2i (D278, D281): counted batch stages. `gpu_task!(count(n); ..)` keeps the stage's extent as its capacity
      and runs over `0 .. min(n, capacity)` of a one-element `u32` handle a stage of the block wrote; rows from the
      count on keep their values, the count is clamped, the CPU twin reads n. Native: a one-invocation args kernel and
      an indirect launch on a two-dimensional grid in the frame's one submission; wasm32 and adapters without indirect
      execution: the bounded launch, same kernel and result. Frame timing records counted stages. Codes GUST-E1013 to
      E1015. Radeon 890M and RTX 5090 (batch-basics counted, frame timing, resize), check-precompiled (a counted
      binary), check-web (a counted stage on the page), CPU twin; mutations caught. Opus review: merge after fixes;
      one fix round, re-check merge. Open: s2i.m2 (pre-registered small-cell timing), the downlevel flag in place of
      the backend check, s2i2 (the indirect launch on the page), a vacuous timed test on adapters without timestamps.
    - m14.pftrust1: `unsafe fn DeviceOptions::unchecked_kernels` and `ShaderChecks` build the WGSL route's shader modules
      without wgpu's runtime checks (bounds, loop bounding, integer division guards), with the safety contract in its
      `# Safety` section; the default stays checked, adopted devices stay checked, the SPIR-V route and wasm32 ignore
      it. Closing series (quiet window qw2, both adapters, three seeds, device order rotated): CLOSE by its rule on the
      RTX 5090 (unchecked/checked 0.80 to 0.81 at both loop depths, the hand pair 0.80 to 0.81), no gain and no loss
      on the Radeon 890M (medians 1.02 and 0.97). Opus review: merge after two fix rounds. Measured on loop-heavy kernels
      on the RTX 5090 only, a ratio of two GUST rows in the bench group.
    - Quiet window qw2 also read: pf.fuse K1 and K2 (one compute pass for a batch's dispatches recovers most of what
      fused kernels gain at small sizes on both adapters: next slice pf.onepass, fusion deferred, its design scouted),
      pf.dev2 GAIN in the timed path only (D282; slice pf.lazyts), pf.alone0 not reproduced at W1 1M; pf.alone0 at 16M
      and pf.split0 lost their floors to a factor near 1.9 between identical processes on the RTX 5090 (reruns owed).
    - Merge gate t37 found two problems on dev: GPU_SUITE_PIN one short (m14.s2i added a gust-wgpu unit test without
      moving it; corrected to the printed count) and the batch-basics poll bound for a ticket nobody waited for, which
      failed under machine load on the Radeon 890M and passed on quiet reruns. m14.pollsflake prints that count instead of
      bounding it (a ticket that never resolves still fails at the polling deadline; waited tickets keep their bound).
      Opus review: merge after one fix (VALIDATION wording). Gate t38 all green on the corrected pin.
    - m14.lazyts merged: a headless device makes its timestamp query set and buffers at the first timed dispatch batch
      or graph run instead of at open; untimed devices make none, and frame timing is unchanged. Opus review: merge
      after fixes, none must-fix (count inside the profiler constructor, native-only members gated instead of a wasm32
      dead-code allow); frame timing objects made at batch seal were ruled out of scope. Merged on dev with the pf.trust
      bench probes kept; GPU_SUITE_PIN 684 over 71 by count, the full Gpu suite is the merge gate's.
      Gate t39 all green on it.
    - m14.onepass merged: a batch or frame records its plain dispatches, bounded counted stages and library ops in one
      compute pass; an indirect counted stage and a non-compute dispatch end the run, and frame timing at level
      `Passes` keeps a pass per dispatch. Opus review: merge after fixes (one must-fix: the default form was untested
      on the frame path, now caught by mutation); ordering tests at 2^20 elements. Its bench rows met dev's pf.trust
      probes in a dev merge resolved in the lane; GPU_SUITE_PIN 696 over 72, printed by a full Gpu suite run on the
      Radeon 890M. BENCHMARKS says W6-hand on GUST now records one compute pass.
      Gates t40 and t41 each found a gap the lane had not run: the GPU bench test it added was missing from the
      tool-free bench step's adapter skip list, and its new bench kernels had no gust-bench-pre artifacts. Both were
      fixed (the skip list and its count test; artifacts regenerated with the pinned Slang), and gate t42 is all green.
    - m14.lim-b merged: a batch stage, counted stage or library op whose kernel needs more storage buffers than the
      device was opened with is refused at build as the new `batch::Error::StageDevice` (the enum is non-exhaustive),
      naming the batch and the stage and both cures; the device-open refusal keeps its own wording. Contract, ruled by
      the coordinator: before any pipeline or bind group of the stage, and before a counted stage's args buffer and
      pipeline; the stage's result buffer and op scratch buffers may exist. A stage built empty is refused by name at its
      first resize over the limit. The edits in gust's batch code and the new public variant went beyond the brief's
      file list and were accepted as the slice's design. Opus review: merge after fixes (counted order, cure text, the
      gust-algo GPU tests pinned, the empty stage). GPU_SUITE_PIN 698 over 72, printed by a full Gpu suite run.
      Gate t43 failed clippy on lim-b's wide stage in the browser example (its generated kernel function takes one
      argument per buffer); the allow was added and gate t44 is all green.
    - m14.s2s merged (D279): `#[derive(GpuStruct)]` on a `#[repr(C)]` struct of named scalar, vector and matrix fields
      with no implicit padding makes it the element of a batch's buffers: `b.input::<Row>(n)`, stages typed `-> Row`,
      field reads, compound field writes and whole-row stores in a stage body. A batch of rows binds one storage buffer
      per element type instead of one per column. A struct as a library op operand, a `Param` type or a count is refused
      by code. Radeon 890M (struct element and layout tests, limits, check-precompiled, check-examples, check-web on
      Chrome 158). Opus review: merge after fixes, one fix round. Its dev merge was resolved in the lane (both
      manifests regenerated with the pinned Slang); GPU_SUITE_PIN 699 over 72, printed by a full Gpu suite run on the
      Radeon 890M. Not run in the lane: the full Gpu suite on the RTX 5090.
    - m14.s2i-nits merged: a counted stage reads the adapter's `DownlevelFlags::INDIRECT_EXECUTION` (read when the
      device is built) instead of inferring it from the backend; the timed counted test asserts that a device with
      timestamp queries times `Frame` and `Passes`; SEMANTICS says a count of several elements is read as its first
      after a resize. Both adapters (counted tests).
    - Gate t45 green on the records commit (32 steps).
    - m14.s2i.m2 merged (probe only, no timed reading yet): an opt-in test in batch-basics' counted measurements
      (`GUST_S2I_M2_PROBE=1`, cells `small` or `all`) times a counted chain launched indirect against the same chain
      bounded, as the frame span, with the median of the middle rounds and every round printed. Its five-run reading
      per adapter waits for a quiet window.
    - Gate t46 green on the s2i.m2 records (32 steps).
    - m14.onepass-ts merged (D283 amends D277): where the adapter offers `TIMESTAMP_QUERY_INSIDE_PASSES`, a frame
      timed at `Passes` keeps its plain stages in one compute pass and stamps each stage inside it; indirect counted
      and `pixel` stages keep their own passes; without the feature, or with the pass-per-dispatch form forced, a pass
      per stage as before. New test file `inside_pass_timestamps.rs` (four GPU tests) ran on the Radeon 890M and the
      RTX 5090; the pin is 703 over 73 by count, and the merge gate's full Gpu suite confirms it.
    - m14.lim-web merged (D284 amends D280): `with_storage_buffers(n)` follows one rule on every target, so a page
      may ask for more than 8 storage buffers per stage; a browser device without the option keeps 8. `check-web`'s
      batch page refuses a wide stage on the default 8 and runs it exactly on a device that asked for 16 (Chrome 158,
      Radeon 890M). Other browsers are unmeasured.
    - Quiet window qw3 read four pre-registered measurements. s2i.m2 (counted stages, GPU span, five runs per cell,
      both adapters): the two launches of a counted stage rank in opposite directions on the two adapters below 16M
      rows, so by proxy ruling no launch hint is added and the default stays Indirect (D285); the pass structure of
      several indirect counted stages is queued as speed spike s2i.pass. pf.fma (fused multiply-add, a scratch spike
      outside the repo, three seeds per adapter): closed by D326; on both adapters the default route already
      contracts `a*b+c`, and forbidding contraction cost time in the multiply-add-bound cells; any change to the
      semantics contract is the owner's. pf.alone0 rerun: not reproduced at W1 1M; at 16M the floor was not held
      again (identical processes differ by a factor near 1.2 to 1.9 on the RTX 5090), nothing concluded, and the
      isolation slice that depended on it is not ordered. pf.split0 rerun (seeds 11 and 33, as ruled): KILL, the step
      does not reproduce through GUST's path; no pf.split slice. Seed 22, outside the ruling, showed the same factor
      near 1.9 between cells.
    - m14.s2s2 merged (D286 corrects D279): whole struct rows go through `compact` by the form the ruling names.
      `gust::compact` stays over `u32` flags; a counted stage gathers `rows[idx[i]]` through the index handle, and a
      struct operand of an op stays GUST-E1022 with a message naming that form. Tests compare whole buffers against a
      host model at the edges 0, 1, CAP-1 and CAP, plus a stage-built permutation, on both adapters and in the browser
      example. The three planned mutations ran on the CPU twin only, and each failed the twin tests; the GPU tests use
      the same assertion functions, so they would catch the GPU-side form, but that is inferred, not run. Two review
      points go into m14.s2sc: the browser example's `build(n)` assumes `n == LENGTH`, and the refusal test at three
      buffers does not name the refused stage.
    - Quiet window qw4 read six pre-registered measurements. The CPU-stage chains (D287 amends D268) stay the default
      on the whole-stage wall of one clean pair; the statistic registered first is withdrawn because both legs lose
      time at every stage boundary, and a second pair is owed once that time is removed. Spike s2i.pass (the passes of
      several indirect counted stages merged into one) survived its kill rule on both adapters, and by proxy ruling it
      becomes a slice with the merged layout as the only one, honouring the forced pass-per-dispatch form; its D-row is
      written at merge. Spike pf.sib (sibling stages fused into one kernel): siblings that read the same inputs gain on
      both adapters at the larger sizes, siblings with disjoint inputs lose, so by proxy ruling fusion goes ahead for
      shared-input siblings only, in three staged slices, and disjoint siblings are never fused. pf.ft2 (the cost of
      reading frame times) closes by its K1 rule, with a guide sentence; the pf.onepass closing series closes with all
      clauses held on both adapters; pf.lazyts held its floors in three of six runs, so those runs and their partner
      legs run again in the next window.
    - m14.ftweb merged (D288 amends D277 and D283): batch frame timing works on wasm32 when the browser grants
      timestamp queries, and the browser example reads and checks the third frame's time (check-web label `frame time
      read` in headless Chrome 158 on the Radeon 890M; the RTX 5090 has not run the browser check). The quantum the
      browser applies, 65536 ns, was measured by a step-zero probe outside the repo; the page does not measure it.
      The guide states the pf.ft2 result (a read that does not block costs the batch less, on both adapters) without
      figures. The plan's SEMANTICS sentence was not needed: SEMANTICS has no frame-timing paragraph. Native timing
      tests pass on both adapters.
    - m14.s2imerge merged (D289 amends D278, D281 and D283): an indirect counted stage now records its args and
      indirect dispatches into the frame's shared compute pass, and only a `pixel` stage ends the run. The spike's
      split layout and its knob are gone; the hidden pass-per-dispatch form keeps two passes. Tests are exact against
      the CPU twin on both adapters, at count 0, mid and capacity, with frames in flight and a flag pattern that
      changes every frame. Without stamps inside passes a timed frame gives the stage a pass of its own and an untimed
      frame does not, as for plain stages. wgpu validation was on with no error; the Vulkan validation layer loaded
      in a debug run but its messages were not captured, so the frame is not checked by that layer. The closing
      series runs in the next quiet window.
    - m14.s2sc merged (D290): a batch stage can store rows at places its body computes, through `scatter(&mut a, ..)`
      over one or several targets, each element stored whole at most once per path. A repeated slot is a race the
      GPU does not check and the CPU twin panics on; unwritten slots keep their bytes. A scatter target on a user's
      module kernel is refused (GUST-E1024). Tests compare against the CPU twin on both adapters at sizes up to
      capacity, across resizes, with a second target and an op output refused as one; the browser example has a
      scatter stage, checked on the Radeon 890M. The mutations ran on the CPU twin only.
    - Quiet-window readings, 2026-11-27: the CPU chains stay (D291, the second pair D287 asked for). The closing
      series of m14.s2imerge holds both clauses: on the RTX 5090, six indirect stages in the shared pass cost under
      half of what the forced two-pass form adds over the bounded launch, and no cell is resolved worse than the
      forced form on either adapter (the Radeon 890M runs were interleaved, without a pre-heat). The timer spike
      pf.lazyts did not hold its floor in its rerun, so nothing is concluded and no further runs are ordered. pf.bgratio is void and parked (D292).
    - m14.bzprecompile merged (D293): `HeadlessDevice::precompile` creates named kernels ahead of use and reports
      per kernel whether it was a hit or compiled and how long the call took on the CPU. The pipeline cache now
      finds a kernel by content when its addresses differ, so a typed call after a precompile of its `DESCRIPTOR`
      is a hit, and `entries` counts kernels. Tests pass on both adapters natively and in the browser example.
    - m14.bzview merged (D294): `view_as::<U>()` gives a buffer a second element type over the same bytes, for typed
      calls, bindings and staged graph nodes, readable or writable. To the aliasing and ordering checks a view and its
      source are one buffer. GPU only, with no CPU twin. SEMANTICS section 5 says how the memory rules read through a
      view. Tests pass on both adapters.
    - m14.uitarget merged (D295): `check-ui` builds in its own target directory, so the Unit suite no longer
      rebuilds `gust-compute` after it in a warm target.
    - m14.s2sa merged (D296): a batch stage can count at a computed index with `atomic(&mut counts, ..)` and
      `atomic_add`, `atomic_min` or `atomic_max`; later stages read the counts as plain words. Tests pass on the
      CPU twin and on both adapters, including a split launch of 65539 workgroups.
    - m14.pfsibS merged (legality facts for batch-stage fusion, ROADMAP item 3): each stage kernel's record
      (schema 6) carries per-buffer read and write facts, and `cargo gust fusion` reports the chain and sibling
      pairs that may fuse and names the stages it cannot read. Facts reach the record only; no run-time reading
      path. The registered order rule chose sibling fusion first (2 sibling pairs, 4 chains in the rule set).
    - m14.pfsib0 and m14.pfsibM1 merged (pf.sib M slices 0 and 1): retype views of every handle keep their
      buffer; a fused sibling pair runs as one kernel through a hidden clause, equal to its members on the CPU
      twin and on both adapters; no batch fuses yet (slice 2 adds the grouping). Early gate (kill only) not
      killed: on the Radeon 890M the fused pair took 0.71 to 0.78 of its members' time at 2^22 and 2^24 rows;
      the RTX 5090 run was void by its speed-state probe. Owner, not blocking: the AC power overlay reads
      best power efficiency and the vendor profiles were not read; timed series record it.
    - m14.pfsibM2 merged (pf.sib M slice 2, D299): `fuse(on);` in a `gpu_batch!` block groups a directly
      consecutive pair of free 1-D stages that read the same inputs into one fused kernel on a device that fuses;
      without it, with `fuse(off);` and on the CPU twin the stages run as written. Opt-in by the owner's proxy
      (verdict OPT-IN, case B after pooling): the closing series and its rerun on both adapters, every whole buffer
      equal to the CPU batch and the CPU fused twin. The series ran with the grouping on by default; the merged
      tree differs in the default only, and a smoke on both adapters covers the flip. Gains for light pairs at
      2^22 rows and above; losses named in the guide (890M heavy pair at 1024 rows; 5090 heavy pairs at 1024 and
      16 384 rows; 5090 f32 + Row pair at 2^20 rows, confined to that size and adapter). The rerun covered the
      5090 at 2^20 and 2^22 with six seeds and the 890M at 2^10 with three; no cell is left not read. The
      repository's own batches stay as written. Queue: priority 1, the "pf.sib default" spike (loop weight at
      small sizes, per-pass record), which gates any default-on; priority 2, what sets the times of a single frame
      at 2^20 on the RTX 5090. For the owner, not blocking: after the first window the proxy relaxed two clauses
      of its own rule (OPT-IN's bar and REVERT on a single confined cell), with reasons in D299.
    - m14.pfdflt merged (the "pf.sib default" spike, bench only, D300): `fusion run --cells d` times a heavy pair
      grouped with `fuse(on);` at 1024 and 4096 rows with 64, 256 and 1024 loop steps. Reading "scaling" on both
      adapters (the loss grows with the bodies' weight), so a default-on is closed until a size guard at build is
      designed (L). The pass record could not show the suspected overlap of two small dispatches.
    - m14.pfsibfu merged (tests and test data only): the macro's sited stage record with reach is a golden, with a
      byte-equal copy in cargo-gust's reach testdata; the sited join and refusal tests read it, so no fixture is made
      by deleting `source` any more. Retype tests check that views of an annotated input, of a view, of an op output
      and of an in-place result resolve to the receiver's buffer and that a write through one blocks a reorder of
      its readers; each assertion was shown to fail under a mutation.
    - Deferred writes (D297, D298): the premise spike, hand-written kernels on a local branch, never merged, opened
      the gate for defer1. The last-writer form cost 1.2 to 1.4 times the atomic add in every usable judged cell on
      both adapters (limit 4), every arm exact against a sequential host loop; one seed, a stand-in for Breeze's
      own measurement, which governs if it disagrees. The first-reading report for defer1a read "go"; the proxy
      added three files with bounds and a reviewed checkpoint before the frame work. m14.defer1a merged (the
      first slice, `LastWriter` on 1-D targets): each writer gets a sync kernel placed at seal, a ticket or
      `dispatch()` syncs a carried target, a view of one is `Error::Pending`, and a host write or resize replaces
      what was pending. Elements are `u32`, `i32`, `f32` or a batch struct stored whole; enums (GUST-E1028) and
      the fusion report's sync lines come with defer1b. Whole buffers match a host loop on the twin, the Radeon
      890M and the RTX 5090. The fold of the sync into a reader is held, not built (D298): hand-written kernels
      read about even with a separate sync where its kill rule asks for a gain.
    - m14.p2a merged (the 5090 2^20 question, first spike, bench only, D301): `fusion run --order O1..O5` fixes
      the device creation order and adds a second fused arm (F2); `fusion cells` lists a set's ids without a GPU.
      The spike read NOT REPRODUCED by its registered rule, which read only one order; in the other four the loss
      was there. Instance levels moved in steps with the place in the creation order, for both kinds and between
      two copies of one kernel, so whether the loss is the fused kernel's or the creation order's is not
      established. The guide's sentence stays, the cell is no input to a size guard and the second stage is not
      opened; a repeat with the time order reversed is to be registered first.
    - m14.xchg merged (D302, extending D203): `let old = atomic_exchange(&mut c[i], v);` binds the old value in
      module kernels, for `u32` and `i32` cells, only as the whole initializer of a `let`; min, max and
      compare-exchange values stay GUST-E0606 and a batch stage keeps GUST-E1027. GPU tests on the Radeon 890M and
      the RTX 5090 check that old values with the final value permute the initial value and the stores, and that a
      keyed list push reaches every writer once; the twin's order is tested on its own. Breeze's linked-list form
      of its ALL rule can now be written.
    - m14.iftail merged (review of m14.xchg, S-1): an atomic call written as a block's last expression without `;`
      was taken as the statement form, so a value `if` branch could bind the old value of any atomic; it is now
      GUST-E0606 and the statement form needs its `;`. m14.nagafix: the naga_layout pins for the fetch golden
      (missed by m14.xchg; merge gate t67 caught it on the 890M).
    - m14.d1sync merged (defer1b part 1, report only): `cargo gust fusion` prints a `scatter` line per scatter
      target and a `deferred` line per deferred target (its rule, each sync with the stage it precedes and the
      frame, separate while the fold is held (D298), the dispatches added). The macro replays the builder's
      placement on its summaries; a writer counts only for its own target.
    - m14.d1enum merged (defer1b part 2, D303): a deferred target holds an enum of the batch as its word; whole
      targets match a host loop on the twin, the Radeon 890M and the RTX 5090 (same frame, carried, flush, two
      writers, a carried ticket with a host write, dispatch and resizes). A type named only by `b.deferred` is now
      collected for the block. The fold stays held (D298).
    - The 5090 2^20 question closed (D304): the registered repeat in a second window read not separable in this
      bench, cause not established; D299 stays as measured.
    - The size guard's premise spike read "rows suffice" (m14.pfg, D305): the row count alone with a bound of 2^22
      is the variable of a written option `fuse(auto);`. G1 (the option) is next; the default is unchanged.
    - m14.benchgpu merged: the 14 gust-bench tests that open an adapter (seven gust_gpu, seven wgsl_wgpu; a 14th
      was added after m14.benchfmt) run as a named step of the Gpu suite, after the algorithm suite, from the same
      list the Unit stage skips; each must report ok. check-full's Full mode runs the step after its Gpu pass. Pin
      tests guard the list, the step and its place. All 14 pass on the Radeon 890M and the RTX 5090 by hand; the
      merge gate runs the Gpu suite on the 890M; no check-full has run the step yet. Opus review: merge after fixes;
      one fix round, re-check merge.
    - m14.pfg1 merged (G1, D306): `fuse(auto);` groups an eligible sibling pair per frame at or above the
      device's row bound (2^22 native; none on wasm32 and the default twin), else runs the members as written.
      Twin, check-cpu, check-cfg (wasm32 built), GPU tests and check-examples green on the RTX 5090; the
      Radeon 890M runs are owed (890M away). Opus review: merge after fixes; one fix round, re-check merge.
      Open: a unit test of the hidden clause's refusal, a golden of the `fused("c", auto)` expansion, a few
      redundant asserts (review nits).
    - m14.pfg1n merged: those nits. A unit test of the hidden clause's refusal; goldens of the clause's choice code
      only (the chooser and its two member drafts, kernel module names numbered), bless writes on a mismatch and
      fails; debug-only checks that a guard is followed by its two drafts (before sync placement) and that the
      alternate dims agree; the twin test's stage count is now relative. Each new test was shown to fail when its
      guarded code was broken. Guarded GPU tests, ignored ones included, green on the RTX 5090 after the last edit;
      890M owed. Opus review: merge after fixes; one fix round, re-check merge.
    - m14.benchnits merged: two text nits of m14.benchgpu. The Full suite's not-covered text says that of bench/
      only the adapter tests run, the Full covers text is pinned like the Gpu one, and the pin test's doc comment
      matches what it checks. The new pin was shown to fail when the phrase was dropped. Opus review: ready.
    - m14.dualvb merged: `GUST_DUAL_VERBOSE=1` makes check-dual's cargo steps verbose (all but the example runs
      and the cargo tree step) and prints each capturing step's Dirty lines, so a gate log shows why a step
      rebuilds. Unset or any other value keeps the old environment byte for byte; no verdict reads the extra
      output. Tests pin the exact switch value and the per-kind environment. Opus review: ready, nits fixed.
    - m14.bzdiag merged: GUST-E0102's module-item message now names a macro call as a module item next to a
      nested `mod`, both refused by the item loop's catch-all arm. A regression test fails on the old text.
      Opus review: ready; three text nits left open (test name, the message's double "and", no fix line for
      a nested `mod` in DIAGNOSTICS).
    - m14.doctarget merged (D308): the release doc runs, the merge gate's docs-only step among them, build in
      `doc` under the target directory, so their removal of GUST_PROFILE no longer makes the next dev build
      rebuild gust-compute. In a warm lane target a dev build of gust-compute is Fresh after a doc run; the
      new directory costs one cold doc build. Opus review: ready; the rename to `doc-target` was declined (D308).
    - m14.benchprov merged (D309): a bench record's provenance is the source-tree identity of the covered paths
      at the run-time HEAD, read HEAD first; the binary carries a build-time dirty flag that sees untracked
      files in those paths, and the build script watches `bench` whole in the gate setting. Shown in a scratch
      tree: a docs-only commit leaves gust-bench Fresh, an untracked file under crates/ marks the build dirty,
      a new top-level file under bench/ reruns the script. Opus review: two rounds, ready; text nits open.
    - m14.pfg2h read (D310): the 2^20 host reading on the RTX 5090, six seeds, five pairs: no cost at this
      resolution (G/U 0.997 to 1.013, U2/U 0.986 to 1.009). `fuse(auto);` stays opt-in until the 890M half.
    - m14.pfpc0 read (D311, bench only, not merged; pinned binary of the lane): producer-consumer chains on the
      RTX 5090 read BUILD-M with elision a candidate (light chain of 2 at 2^24 rows: K 0.827, E 0.609; chain of 3:
      K 0.800, E 0.517). The kept-store chain may be built as an opt-in, default off; the 890M half is owed. A first
      start was refused at its first call by the coordinator's own quiet-window file before anything was timed;
      the series was started again from nothing and the refused attempt's records are kept.
    - m14.g1 merged (D312): generic kernels by declared instances, one ordinary kernel per instance before
      validation; GUST-E0128; golden identity, spirv-val of both entry points, RTX 5090 exact at 1000 and 777 rows.
      P5 narrowed (classifier and emitter errors do not name the instance; follow-up m14.g1d). The 890M half is owed.
    - m14.g3a1 merged (D313): `gpu_assert!` with the `GUST_DEBUG=1` build, SEMANTICS section 20; the merge fixed dev's
      Gpu suite after m14.g1 (generic_kernel golden registered in the naga layout walk, pin 750/76 measured on the
      RTX 5090). Merge gate t76 on the m14.g1 head had failed on exactly that. The 890M half is owed.
    - m14.c1 merged (D314): read-only column groups `Columns<K>` in kernels, SEMANTICS section 21, GUST-E0129; a
      generic kernel with a group is GUST-E0114 until a later round. Gpu suite pin 752/77 measured on the RTX 5090
      (column_group golden registered). The 890M half is owed.
    - m14.g1d merged (D315, amends D312 P5): errors raised while an instance is walked (classifier, emitter,
      descriptor, twin, debug errors) name the instance; errors before validation and `compile_error!` items do not.
    - m14.pfcm merged (D316): the chain pair with the store kept under `fuse(on);` (u32, i32, f32; f32 bit-equal
      for the tested shapes on the RTX 5090 only); gust-bench W-rows F now three passes. Next: the 1b reading of
      the built kernel (registered, judge built), then slice 2 (store elision). The 890M half is owed.
    - m14.c1g merged (D317): generic `Columns<K>` in a kernel with an instance list, each instance lowered as the
      hand-written kernel; column-pass errors of an instance carry D315's suffix. The 890M half is owed.
    - m14.s2cs merged (D318): encoded frames re-record a stale parameter only until its encoder ran (epoch word,
      `BatchDevice::encoder_ran`); RTX 5090 dev profile: 8 / 32 stale stages 1.79 / 4.64 ms per frame before,
      0.97 / 1.64 ms after, not slower than the `submit()` bound (q 1.023 / 0.994, bound 1.03, nine rounds).
      The late-confirmation order is covered by unit tests only. The 890M half is owed.
    - m14.mapmo1 merged (D319): a `#[gpu_fn]` may return a flat tuple of 2 to 8 map elements, one output buffer per
      element; host calls return tuples of `Vec`s or resident `GpuVec`s; GUST-E0714 for the refused shapes; the `cpu`
      profile runs a tuple map on one thread (slice 2: the parallel path). RTX 5090: four GPU tests and the
      gust-compute-wgpu suite (758 over 78). The 890M half and the browser run of a tuple `map_async` are owed.
    - m14.pfcm1b read AS BUILT (5090 half) and merged (D320), 2026-12-02: `fuse(on);` chain of two, GPU time 0.84 of
      as written at 2^24 light, 0.98 heavy; host time unchanged at size; `gust-bench chain` is in dev. Slice 2 (store
      elision, M form) is open to start. Owed: the 890M half of the built chain (its own registration first); the
      f32 word is read again in slice 2.
    - m14.gsp1 merged (D321): `cargo xtask check-cpu` builds all its test binaries in one cargo call before the
      counted runs; coverage unchanged. Timing informational only (358 s before, 89 to 140 s after, lane runs).
    - m14.fxcr merged (D322): the macro tests' batch census leaves the chain bench out of its rule set; dev was red
      on the macro tests from D320 until this fix.
    - m14.g3a2 merged (D323): `gpu_assert!` conditions are judged alike with the switch on and off (GUST-E0760 for
      jumps, GUST-E0811 for what the emitter refuses, arrays included); corrects D315 on GUST-E0761 in a helper.
      Limit: `Workgroup<[T; N]>` comparisons under the `spirv-route` guards with the switch off. 890M half owed.
    - m14.mapmo2 merged (D324): under the `cpu` profile a tuple map runs in parallel chunks like a plain result
      (unzip, one extra copy); D319's one-thread note is superseded. CPU path only; no speed claim.
    - Merge gate, the owner's proxy ruling of 2026-12-02: the gallery's Slang and no-Slang parts run outside the GPU
      lock when the no-GPU wrapper's driver check is younger than 30 days (was 7) and its key (wrapper, drivers,
      loader) matches; the check reruns at the first both-lock window after the Radeon 890M returns, and at 30
      days with the 890M away the proxy is asked again. Gate t84 (all green): the 5090 lock stage took 687 s
      against about 970 s in t81, about 280 s saved per gate. The older merge script still uses 7 days.
    - pf.bg closed as built by m14.pfbg2 (D325, proxy ruling): no GPU-time gain on the RTX 5090, not measured on
      the Radeon 890M and not owed; the roadmap's performance track now matches the records.
    - pf.fma closed as a report (D326, proxy ruling): GUST forbids no contraction and both measured adapters fuse
      `a * b + c` on both routes; SEMANTICS section 4 gains the contraction limitation; a strict mode is not
      planned. A never-failing GPU observation test of the fused emission is in slice m14.tmaw, with the browser
      run of a tuple `map_async` that D319 owes. Next speed question: the W3 degree-64 remainder (pf.w3gap),
      planned as an untimed check and then a zero-code timed reading after the pfcm2 series (proxy ruling).
    - pf.w3gap T1 closed UNDECIDED (D374, 5090 half): two windows of three seeds. The degree-64 ratio, the
      SPIR-V route over hand WGSL with the checks off on both, was 0.86 to 0.89 in all six runs. The degree-16
      ratio was 0.94 to 0.99, so it was not level in either window. BENCHMARKS is unchanged; T2 is not planned.
    - m14.gsb1 merged (D327): `--skip-bench` and `--only-bench` split the Unit suite's four `bench/` steps from
      the rest, so the merge gate can run them on its second CPU chain. Opus review: merge after fixes; one fix
      round. The bench half alone took about 150 to 260 s in the lane.
    - m14.tmaw merged (D328): the browser page runs a tuple `map_async` exactly (RTX 5090, Chrome 158), and a GPU
      test observes `a * b + c` as fused, unfused or the other neighbour (RTX 5090 WGSL: all fused). Opus review:
      merge after fixes; one fix round. The Radeon 890M halves are owed.
    - m14.s2f2d merged (D329): gust-algo's plan docs allow runs of one plan in flight together (they behave as if
      run in submission order); a GPU test submits four runs before any wait (RTX 5090). Opus review: merge after
      fixes; one fix round. This closes the in-flight question the s2f2 entry left open; the 890M half is owed.
    - m14.arrlen merged (D330): the hidden generated host code takes buffer bindings, so a pooled `GpuVec` shows a
      kernel its live length as `arrayLength`; a GPU test checks a hand-built bind group (RTX 5090). Opus review:
      merge after fixes; one fix round. The 890M half is owed.
    - m14.wgcmp merged (D331): a `gpu_assert!` comparison of a `Workgroup<[T; N]>` parameter under the
      `spirv-route` guards is refused alike with the switch on and off (closes D323's limit). Opus review: merge
      after fixes; one fix round. Queued: the emitter's guards table keys renamed `Workgroup` parameters wrongly.
    - m14.pfcm2 read ELIDED PAYS (5090 half) and merged (D332): elided `fuse(on);` chain, GPU time 0.73 of the
      kept form and 0.62 of as written at 2^24 light, 0.99 and 0.97 heavy; host time unchanged at size. Owed:
      the 890M half.
    - m14.xorrm merged (D333): `^` and `^=` emitted plainly, the xor helper overloads removed; content keys change
      where `^` is used. Needs slangc 2026.22 or newer (release/0.1 keeps the helpers). Opus review: merge after
      fixes; one fix round; merged after pfcm2 under the proxy's three conditions. The 890M half is owed.
    - m14.wgname merged (D334): a renamed `Workgroup<[T; N]>` parameter keeps its index clamp on the SPIR-V
      route (the old code read 0 past the end on the RTX 5090). Opus review: merge after fixes; one fix round.
      The guarded-route run was by hand; a merge gate step for `spirv-route` is queued. The 890M half is owed.
    - m14.dx20 and m14.dx20b merged (DX20, no behaviour change, no D-row): the six `Result` regression tests moved
      to `tests/result.rs`, and the single-stage plan emission of `task.rs` moved to `task/emit.rs` (verbatim, one
      visibility change; no golden moved). Opus reviews: merge; merge after fixes (a NEXT_TASKS conflict).
      m14.dx20c merged too: the two `Option` tests moved to `tests/option.rs` (Opus review: merge).
    - m14.dx20d, m14.dx20e, m14.dx20f and m14.dx20g merged (DX20, no behaviour change, no D-row): the batch
      emission joined `task/emit.rs`; the call checks of the restricted-body visitor moved to `validate/calls.rs`
      and its statement and `let` checks to `validate/statements.rs` (one-line delegates, bodies verbatim); the
      atomics regression tests moved to `tests/atomics.rs`. Opus reviews: merge, all four.
    - m14.dx20h and m14.dx20i merged (DX20, no behaviour change, no D-row): the matrix and vector operator-overload
      tests moved to `tests/operators.rs`, and the type checks of the restricted-body visitor to
      `validate/type_checks.rs`. Opus reviews: merge, both.
    - m14.dx20j and m14.dx20k merged (DX20, no behaviour change, no D-row): the arrays regression tests moved to
      `tests/arrays.rs` (with the product goldens and one star-assign test joining `tests/operators.rs`), and the
      control-flow checks of the restricted-body visitor to `validate/control_flow.rs`. Opus reviews: merge, both.
      Next: the operator and cast checks, the last visitor concern worth a move; then the wgpu runtime internals.
    - m14.dx20l and m14.dx20w merged (DX20, no behaviour change, no D-row): the operator and cast checks of the
      restricted-body visitor moved to `validate/operators.rs`, which ends the visitor split, and the device options
      with the policies that shape them moved from `crates/gust-wgpu/src/device.rs` to `device/options.rs`, the first
      wgpu runtime internals move (public API unchanged; Gpu and GpuRoute suites at their pins on the RTX 5090). Opus
      reviews: merge, both. Next: a `pool.rs` move.
    - m14.dx20p merged (DX20, no behaviour change, no D-row): the pooled readback moved from
      `crates/gust-wgpu/src/pool.rs` to `pool/readback.rs` (no widening; Gpu and GpuRoute suites at their pins on the
      RTX 5090). Opus review: merge. Next: a `texture.rs` move.
    - m14.dx20o merged (DX20, no behaviour change, no D-row): the regressions of methods in `impl` blocks (slices
      m9.a1 and m9.a2) moved from `tests/regression.rs` to `tests/methods.rs`; the shared `with_kernel` helper and the
      `ORDER_ITEMS` fixture stay in `regression.rs`. A first pick, the evaluation-order tests alone, stopped at its
      kill rule (169 lines over four sections). Opus review: merge after fixes; one fix round.
    - m14.dx20t and m14.dx20q merged (DX20, no behaviour change, no D-row): the texture binding moved from
      `crates/gust-wgpu/src/texture.rs` to `texture/binding.rs` (Gpu and GpuRoute suites at their pins on the RTX
      5090; one fix round restored a public doc line the move had changed), and the regressions of traits and generic
      helpers (slices m9.g1 and m9.g2) moved to `tests/traits.rs`, which the code-coverage test now counts as a
      pipeline test file. Opus reviews: merge after fixes, and merge.
    - m14.dx20r merged (DX20, no behaviour change, no D-row): the regressions of enums and `match` (slices m9.e1,
      m9.e2 and its review r1) moved to `tests/enums.rs`. The code-coverage test's list of pipeline test files gains
      it and the three files it missed (`methods.rs`, `value_if.rs`, `value_match_untyped.rs`). Opus review: merge.
    - m14.dx20x merged (DX20, no behaviour change, no D-row): the error messages (the `Display` impl of the public
      `Error`) moved from `crates/gust-wgpu/src/error.rs` to `error/display.rs`; Gpu and GpuRoute suites at their pins
      on the RTX 5090. Opus review: merge after fixes (a missing module doc line); one fix round.
    - m14.dx20y and m14.dx20s merged (DX20, no behaviour change, no D-row): `device/options.rs` and
      `pool/readback.rs` name their imports instead of `use super::*`, and `HeadlessDevice::float32_filterable` joined
      the device capability accessors in `headless/accessors.rs` (Gpu and GpuRoute suites at their pins on the RTX
      5090, wasm32 lint clean); the regressions of the scalar math methods and of user names that collide with
      intrinsics (slices m11.math, m11.za, m11.math2, m11.math3) moved to `tests/math.rs`. Opus reviews: merge, and
      merge.
    - m14.dx20u merged (DX20, no behaviour change, no D-row): the regressions of non-capturing closures (slice m9.c)
      moved to `tests/closures.rs`, which the code-coverage test now counts as a pipeline test file. Opus review:
      merge.
    - m14.dx20z and m14.dx20v merged (DX20, no behaviour change, no D-row): the hazard check of the staged graph
      (`NodeSet`, `Touches`, the derived edges and the validation of every node and edge, with their unit tests)
      moved from `crates/gust-wgpu/src/graph.rs` to `graph/hazards.rs` (Gpu and GpuRoute suites at their pins on the
      RTX 5090); the regressions of `gpu_assert!` and the `GUST_DEBUG=1` switch (slices m14.g3a1, m14.g3a2,
      m14.wgcmp) moved to `tests/gpu_assert.rs`. Opus reviews: merge, and merge.
    - m14.dx20m and m14.dx20n merged (DX20, no behaviour change, no D-row): the vocabulary of the shape classifier
      (`Shape`, `AttributeFacts`, `ShapePin`, `Why`, `Exclusion`, `Classification`) moved from
      `validate/classify.rs` to `validate/classify/model.rs`; the regressions of textures and samplers (slice
      mx.t3) moved to `tests/textures.rs`. Opus reviews: merge, and merge.
    - m14.dx21a and m14.dx21b merged (DX20, no behaviour change, no D-row): the regressions of tuples (slice m9.t)
      moved to `tests/tuples.rs`; the docs and failure message of the code-coverage test now name the listed
      pipeline test files, the `gpu_assert` and textures test modules name their slices, and the test-only `Code`
      import of the shape classifier moved to its tests. Opus reviews: merge, and merge after fixes (one fix
      round, a doc wording).
    - m14.dx21c merged (DX20, no behaviour change, no D-row): the regressions of uniforms (slice m6.u2) moved to
      `tests/uniforms.rs`; the shared expansion helper and the uniform kernel const became visible to it. Opus
      review: merge.
    - m14.dx21d and m14.dx21e merged (DX20, no behaviour change, no D-row): the default device (its handle,
      options, setters and capability check) moved from `crates/gust-wgpu/src/device.rs` to `device/default.rs`
      (Gpu and GpuRoute suites at their pins on the RTX 5090); the core scalar golden and the constant
      shift-amount refusal moved to their sections of `tests/regression.rs`. Opus reviews: merge, and merge.
    - m14.dx21g merged (DX20, no behaviour change, no D-row): the regressions of vector and matrix types (slice
      m6.m1) moved to `tests/vectors.rs`; the layout count helper became visible to it. The module name puts six
      more vector and matrix tests into `cargo xtask check-feature vectors` (47 macro tests, was 41). Opus
      review: merge after fixes (one fix round, a decision id in the module head).
    - m14.dx21f and m14.dx21h merged (DX20, no behaviour change, no D-row): the texture calls of the device moved
      from `crates/gust-wgpu/src/texture.rs` to `texture/calls.rs` (Gpu and GpuRoute suites at their pins on the
      RTX 5090); the raw-identifier regressions (slices m9.z and m9.x3) moved to `tests/raw_identifiers.rs`, and
      the order audit of indexed places stays in `tests/regression.rs`. Opus reviews: merge, and merge after fixes
      (one fix round, comments only).
    - m14.dx21j merged (DX20, no behaviour change, no D-row): the CPU twin and build profile regressions (slices
      m3.c, m5.e1 and m6.u2) moved to `tests/cpu_twin.rs`; two typed host helpers and the vector-add kernel
      became visible to it, and the validator coverage list names the new file. Opus review: merge.
    - m14.dx21i and m14.dx21k merged (DX20, no behaviour change, no D-row): the graph executor moved from
      `crates/gust-wgpu/src/graph.rs` to `graph/execute.rs` and the texture read-back joined the texture calls
      (Gpu and GpuRoute suites at their pins on the RTX 5090); the typed host API regressions (slices m2.d1, m7.d
      and m6.u2) moved to `tests/typed_host_api.rs` with no widening. Opus reviews: merge, and merge.
    - m14.dx21m merged (DX20, no behaviour change, no D-row): the const layout assertion regressions
      (`LAYOUT_MODULE` and seven tests of slices m2.d2, m6.m1 and m6.u2) moved to `tests/layout_asserts.rs`
      with no widening. Opus review: merge after fixes (one comment fix).
    - m14.dx21n merged (DX20, no behaviour change, no D-row): the `__gust_keep` regressions (`keep_module` and
      four tests of slices fx.wgsl and m9.f1) moved to `tests/keep.rs` with no widening. Opus review: merge
      after fixes (one comment fix).
    - m14.dx21l and m14.dx21o merged (DX20, no behaviour change, no D-row): the growable typed pool moved from
      `crates/gust-wgpu/src/pool.rs` to `pool/growable.rs`, re-exported from `pool` (Gpu and GpuRoute suites at
      their pins on the RTX 5090); the test module of the CPU runtime moved from `crates/gust/src/cpu.rs` to
      `cpu/tests.rs` under the same test paths, and the xtask check that finds two of its tests reads the new
      file. Opus reviews: merge, and merge.
    - m14.dx21p merged (DX20, no behaviour change, no D-row): the wrapping-method regressions (five tests of
      slice m7.w, D87; the old header said m6.n) moved to `tests/wrapping_methods.rs` with no widening, and the
      CPU twin comments point at `crates/gust/src/cpu/tests.rs`. Opus review: merge.
    - m14.dx21r merged (DX20, no behaviour change, no D-row): the module-recovery regressions (twelve tests of
      slices M1.4, m11.diag and m11.r8fix, with their private helpers) moved to `tests/recovery.rs` with no
      widening, and the diagnostics coverage check counts the new file as a pipeline test file. Opus review:
      merge.
    - m14.dx21q merged (DX20, no behaviour change, no D-row): `create_indirect_buffer` moved from
      `crates/gust-wgpu/src/pool/growable.rs` to `buffers/io.rs` next to `create_typed_buffer`, and the `pool.rs`
      head names both pools and their files, with its imports, child modules and re-exports regrouped (Gpu and
      GpuRoute suites at their pins on the RTX 5090). Opus review: merge.
    - m14.dx21s merged (DX20, no behaviour change, no D-row): the line-table regressions (slices M1.1 and m9.f1)
      moved to `tests/line_tables.rs` with no widening, the E0811 array example joined `tests/arrays.rs`, and the
      `recovery.rs` head names every case it covers. Opus review: merge.
    - m14.dx21u merged (DX20, no behaviour change, no D-row): the batch lowering of `gpu_task!` (`lower_batch`,
      the enum and struct books, the host path helpers and the body rewrite) moved from
      `crates/gust-macros/src/task.rs` to `task/lowering.rs` with six `pub(super)` widenings; emitted text is
      unchanged. Opus review: merge, with one follow-up (four helpers used only by the lowering move next).
    - m14.dx21t merged (DX20, no behaviour change, no D-row): the tests of the parallel Gpu-suite runner moved
      from `xtask/src/tests/suite.rs` to `xtask/src/tests/gpu_jobs.rs`, the test module of `gpu_jobs.rs`, with
      no widening; their 12 test paths changed module. Opus review: merge.
    - m14.dx21w merged (DX20, no behaviour change, no D-row): the test module of the artifact expansion moved
      from `crates/gust-macros/src/expand/artifact.rs` to the `#[path]` sibling `expand/artifact_tests.rs`
      (test paths and `include_str!` paths unchanged), excluded from the package like `fusion_tests.rs`. Opus
      review: merge after one fix (the package exclude), applied.
    - m14.dx21x merged (DX20 follow-up of m14.dx21u, no behaviour change, no D-row): the four helpers used only
      by the batch lowering (`is_scalar_type` and the enum decoder function, variant reader and copy check)
      moved from `task.rs` to `task/lowering.rs`; `is_scalar_type` and `HOST_PATH_MARKER` became private, with
      no widening. Opus review: merge.
    - m14.dx21v merged (DX20, no behaviour change, no D-row): the sealed batch (`Batch`, `Core`, `StageRec`,
      `RunState` and the buffer and parameter records) moved from `crates/gust/src/batch/mod.rs` to
      `batch/state.rs`, with `pub use state::Batch` keeping the public path; five `pub(super)` widenings
      (state.rs:125, 145, 175, 182, 189) keep the old in-`batch` reach. Rustdoc pass (`check-release
      --docs-only`) green on the lane. Opus review: merge.
    - m14.dx21y merged (DX20, no behaviour change, no D-row): the `check-dual` command moved from
      `xtask/src/checks.rs` to `checks/dual.rs`, re-exported from `checks` by a glob; four `pub(super)`
      widenings (dual.rs:675, 681, 686, 694) keep the reach of its test module, whose paths are unchanged.
      VALIDATION.md's E5 row follows. Opus review: merge.
    - m14.dx21z merged (DX20, no behaviour change, no D-row): the test module of `crates/gust/src/dispatch.rs`
      moved to `dispatch/tests.rs`, left as `mod tests;` with its test paths unchanged and no widening; the
      module head now says "the tests of this module". Opus review: merge after that one doc fix, applied.
      Follow-up, settled by m14.dx22b: xtask's feature-area routing named `dispatch.rs`, not the `dispatch/`
      folder (the moved tests still ran through the core area).
    - m14.dx22a merged (DX20, no behaviour change, no D-row): the test module of `crates/gust/src/slang/mod.rs`
      moved to `slang/tests.rs`, left as `mod tests;` with its test paths unchanged and no widening. Opus
      review: merge.
    - m14.dx22b merged (xtask follow-up of m14.dx21z, no behaviour change outside routing, no D-row): the dispatch
      needle of the feature-area routing of `cargo xtask check-changed` is now `crates/gust/src/dispatch`, so a
      change to `dispatch/tests.rs` alone selects the dispatch area beside core, pinned by a new row of the
      dispatch routing test; no other area needle names a file with a child module. `mod dual;` and its re-export
      moved to just after the `use` block of `xtask/src/checks.rs`. Opus review: merge.
    - m14.dx22c merged (DX20, no behaviour change, no D-row): the error type of `crates/gust/src/cpu.rs` (`Error`,
      its `Display` and `std::error::Error` impls and its doctest) moved to `cpu/error.rs`, re-exported from `cpu`
      with no widening; a `#[cfg(doc)]` import keeps its intra-doc links (rustdoc pass green on the lane). The
      comment of `the_flag_is_the_text_the_compile_paths_of_gust_pass` in `xtask/src/tests/shader.rs` (m14.dx22a
      review nit) now says where the unit tests keep their copies of the literal. Opus review: merge after one
      comment fix, applied.
    - Records of 2026-12-04 (D337, no code): D242 group (2) is recorded as landed, item by item, and D223's
      runtime fixes as done; M14's surface part closes with an outside sanity check of the whole surface, not
      run yet. DX20 ownership splits stop (m14.dx22d, `batch/mod.rs`, is not started). The roadmap's Now and
      next is one screen again, with the older paragraphs kept below it as milestone notes.
    - M14 surface sanity check (D338, D339, no code; an independent Fable read of the public surface at dev head):
      proceed with fixes. D337's sentence that Breeze had run on the surface is corrected: Breeze uses the raw
      tier (kernels, `dispatch_batch`, `encode_batch`, adoption, generics, column groups; since 2026-12-10 Breeze says generics, column groups and `adopt_texture_2d` are not called; Breeze corrected adoption the same day: bz-x14 at 6e3a84de calls `HeadlessDevice::adopt` (its unvalidated-device rows) and `DeviceOptions::device_request`), and its spikes pin
      older GUST commits. `gpu_assert!` also fails in a frame of several dispatches. Fixes: the owner's digest of
      the rulings on public surface since D258, and one docs slice for the batch tier. `unchecked_kernels` gets
      its decision row (D339).
    - m14.docbatch merged (docs only, no D-row; must-fix M3 of the surface sanity check, D338): the `gpu_batch!`
      rustdoc names all four options, with what `fuse(on|off|auto);` groups (chains under `on` only) and what
      `crate(..);` is for; the guide's chapter 5 teaches tasks and batches under their own headings; the guide
      index and the README name `gpu_task!` and `gpu_batch!`, and the README points to SEMANTICS for tuple maps,
      `instances(..)` and `Columns<K>`. Gated on the lane (fmt, docs, lint, rustdoc, both doctest runs) and
      covered by the next full merge gate. Opus review: merge after fixes; one fix round.
    - m14.rsuite merged (D335): `cargo xtask test --suite GpuRoute` runs the `spirv-route` tests on a real GPU against
      its own pin (774 passed over 79 lines, one ignored, on the RTX 5090); opt-in only. Opus review: merge after
      fixes; one fix round. A merge gate step for it waits for a measurement of the feature switch in one target
      directory (m14.rflip). The 890M half is owed.
    - m14.rsuite2 merged (D336): the GpuRoute suite builds and lists only the library and test targets and names the
      adapter with the feature off (option (a) of the m14.rflip measurement), so it alternates with the Gpu suite in
      one target directory with no "Compiling" line; on the RTX 5090 it passed twice at its pin after feature-off
      listings. Opus review: merge after fixes; one fix round. Next: the merge gate step that runs it.
    - m14.pfg2 (G2 of D305, bench only, not merged; the timed series ran from a pinned binary of the lane): the size
      guard's closing series, RTX 5090 half, registered and hashed before the run, reads FAIL on K4 (host time at
      2^20 rows in three of five pairs, 1.03 to 1.09, in a one-frame reading whose control scatters as much); no
      GPU-time failure in the 39 cells read. Proxy ruling (D307): `fuse(auto);` stays the written option, the
      default (G3) is closed, no rerun. Owed: the Radeon 890M half, and m14.pfg2h (a pooled host reading at 2^20
      rows on the RTX 5090, registered with a kill rule).

- M4 m4.i (`b508e42`, fix round `08914bc`, merge `27b342b`): the M4 sanity-check fixes. A `CXX` whose file stem
  is `cl` gets MSVC arguments; the precompiled consumer prints "no GPU adapter" only for `Error::NoAdapter`, so
  CI's NoAdapter step discriminates, and CI runs the consumer's unit test. `check-full` now runs the whole
  `check-precompiled` and `check-web` after its old steps, checks check-web's tools first and fails without them
  unless `--skip-web`, which is printed, recorded in `skipped_checks` and shown by `cargo xtask status`; the record
  holds check-precompiled's summary. Prose fixed in VALIDATION, CI, ARCHITECTURE, HANDOFF, README, AGENTS,
  cargo-gust `--help` and three skills. Evidence: Gpu (RTX 5090) and Gpu (WebGPU, Chrome 156.0.8078.74, nvidia
  blackwell) through `check-full` at `27b342b`. Opus merge after one fix round.
- M4 m4.z (`fa3f9a1`; fix round 1 and the prose pass on top of the merge `d7344b6`): the cleanup slice, with no change
  to compiler output (bless: 0 changed goldens). Helper freshness is judged by content: a build stamp beside the helper
  holds the SHA-256 of the packaged probe source and the schema and Slang tag, and no file time plays a part, so a
  helper built against an older Slang is rebuilt (the m4.r S6 gap) and two cargo-gust versions with the same probe
  source leave each other's helper alone. `cargo gust doctor` names both versions and the fix when the `slangc` first
  on `PATH` is not the pin. A byte test compares all five committed copies of the precompiled artifact set with the
  kernels fixture.
  The `__gust_keep` wrapper stays (measured on 30 comparison-in-list shapes: 2026.20 validates all in naga without it,
  13.1 fails 13, and `gust::slang` runs any `slangc` on `PATH`). `crates/gust-wgpu/clippy.toml` bans
  `std::thread::sleep` and `Instant::now` for wasm32 (the CI wasm32 clippy command; native code is allowed by a
  crate-level `cfg_attr` allow in `lib.rs` and `tests/async_readback.rs`); the crates `gust` and `web-vector-add` have
  no such ban yet (a follow-up). The slice entries of M1 to M4 moved to `history/STATUS-M1-M4.md`; the unused
  `Ty::is_float` went. Known gaps: `gust::slang` does not check `slangc -version` against the pin (then
  `__gust_keep` can go behind a GPU read-back); the managed helper has no stamp until `cargo gust slang build-helper`
  runs once more. Evidence: Unit, Slangc, Spirv and Reflect on 2026.20, check-ui, check-dual `--check-only`,
  check-precompiled `--check-only`, check-cpu-target; CPU only. Opus merge after two review rounds.
- M5 m5.c2 (`82c59d2`, fix round `f2a9410`, merge `68c6f40`): difftest in the gates. `cargo xtask check-difftest
  [--seeds] [--cpu-only]` runs the harness, checks the report by field (`programs_executed == 16 x seeds`, the
  per-seed table against the seed list, no mismatches, the harness exit status) and, on the Gpu tier, the
  `short_circuit` GPU test. The Unit suite runs 4 seeds on the CPU plus the harness's own fmt, clippy and tests; a
  separate CI job `difftest` runs the same (the `unit` and `slang` jobs use `--skip-difftest`, which prints each
  skipped step); gpu-software runs 2 seeds per PR and 72 nightly on lavapipe and uploads the report; `check-full`
  runs 8 seeds on the hardware adapter and the harness checks. Seed 4 found a slangc limitation (D74, retired by m6.dv and D77): slangc
  folds integer `/` and `%` and refuses a divisor that folds to zero (E30002), even in a dead branch; DIAGNOSTICS
  lists what folds, the generator discards such programs as `static` (`DIFFTEST_FORMAT` 4), and a Slangc-tier test
  pins the reproducer. Evidence: 8 seeds, 128 of 128 programs, 0 mismatches on the RTX 5090; 19 gate steps on main
  at `68c6f40` (11:30-11:58Z), including `verify --mode gpu` and `check-full` with no skips (RTX 5090, driver
  610.88, the browser run on Chrome 156). Opus merge after fixes; two fix rounds.
- M5 m5.d3 (merge `d879f33`, feature `e249ae5`): the coretests golden `tests/fixtures/coretests.slang` (blessed) with
  its regression entry and a slangc test of each section; `coretests` joins `check-feature gpu-semantics` and
  `coretests_twin` the Unit suite. `gpu-semantics` passed on the RTX 5090. Opus keep.
- M5 m5.e2 (`ea386f3`, merge `f9fdd24`): gust-wgpu refuses the `cpu` profile. It evaluates
  `gust::profile::require_gpu_target()` in a const item, so a `GUST_PROFILE=cpu` build that links it fails with E0080
  (E-e). `cargo xtask check-cpu-target` runs E-a to E-i on `tests/cpu-target` and takes each binary from cargo's JSON
  output (the stale-binary fix); the Cpu suite is this command. CI runs it as the job `cpu-target` beside `unit`: 61 s
  on the runner, against 2 m 57 s for `unit`. Evidence: Unit, Cpu and Gpu smoke (RTX 5090). Opus keep after one fix
  round.
- M7 m7.w (`389d263`, fix round `70e09fd`, merge `4797013`): wrapping arithmetic and GUST-E0325 (D87).
  `wrapping_add/sub/mul/neg` on `u32`/`i32` lower to the plain operator (`wrapping_neg` as `(0 - a)`); the twin
  calls Rust's `wrapping_*`. Fixtures numeric (scramble, step) and mismatch (uwrap, iwrap: 15 kernels); a 7×7 edge
  grid per op and type inside the ledger test (GPU against host `wrapping_*` and an `i128` oracle; failures
  counted with the ledger's), green in the dev run and in `check-ledger`; 36 DOMAIN ledger rows; check-ui
  fixtures `wrapping-ok` and `wrapping-div-rejected` (pinned fixtures 22 to 24). Pin 216/25 unchanged (no new test
  fn). Mutations: `wrapping_mul` as `+` fails 195 ledger expectations and the WGSL text test; accepting
  `wrapping_div` fails check-ui; the old E0304 text fails `wrapping-div-rejected`. Opus merge after one fix round.
  Main: 22 gate steps green on `4797013` (from 22:11Z, RTX 5090), including `gpu-verify` and `check-difftest`.
  One more empty Vulkan adapter list in the fix round (`an_adapter_that_does_not_exist_is_no_adapter`, check-fast;
  green on rerun): the second sighting of the M6 enumerate flake (NEXT_TASKS).
- M7 m7.r1 (`978a65c`, fix round `874b7ed`, merge `b5d2c68`): reduce v0 in the new crate `gust-algo`.
  `reduce::{sum, min, max}` and `sum_on_device` for `u32`, `i32` and `f32` over a `GpuVec` (block-strided
  per-invocation partials, one pooled buffer per pass, at most 4 passes in one batch), twins on `CpuDevice`, an `f64`
  and `i128` reference, the per-level float bound asserted; f32 `min`/`max` padding lanes copy `input[0]`; integer
  sums wrap past the domain (tested). 18 kernels in `tests/fixtures/reduce.*`. S7.7 on the RTX 5090 and the Radeon
  890M: every case inside the per-level bound, including a 2^24 + 1 uniform sum on the twin and the GPU. gust-algo
  is not in the Unit suite (its CI job stays free of wgpu); its 12 GPU tests run in the Gpu suite and in
  `verify --mode gpu` with their own pin. Its GPU tests share one device behind a mutex until m7.rb (a readback
  race under concurrent polls, found in review) lands. Opus merge after one fix round. Main: 22 gate steps green on
  `b5d2c68` (from 23:42Z, RTX 5090).
- M6 m6.z2 (`71314f1`, fix round `dcd46a6`, merge `a496968`): GUST-E0326 for an unsuffixed literal `let` (D96).
  The rule covers literal-only integer initializers, `Some`/`Ok`/`Err` of one, `unwrap_or` of two and `if let`
  scrutinees; an unsuffixed float `let` is documented in SEMANTICS (rustc's `f64` fallback against Slang's
  `float`), not rejected. GPU case `typed_locals` (u32 `/=` by y >= 2^31, an unsigned compare of two locals,
  `>>` on u32 and i32) against the twin and host Rust; check-ui fixtures `literal-let-rejected` and
  `literal-let-ok` (pinned 24 to 26). Pin 216/25 to 217/25. Mutations: the check off fails check-ui; annotated
  u32 locals emitted `int` fail the GPU case at y = 0x80000000. Opus merge after one fix round. Main: 22 gate
  steps green on `a496968`.
- M7 m7.rb (`a0b791e`, fix round `9a656e1`, merge `893d959`): blocking readbacks wait for their own map completion
  (D97, amends D69). A concurrency test (8 threads on one device) gave 8 `Error::Map` in 2 903 iterations before the
  fix and 0 in 3 153 after (RTX 5090); a mutation restoring the single check fails it. Pin 222/26 in the lane; 223/26
  on `main` with m6.z2's test. The empty-enumeration flake (D86) showed once more in the fix round (12 of 12 reruns
  passed); a probe of about 360 concurrent `enumerate(VULKAN)` calls did not reproduce it. Opus merge after one fix
  round.
- MX mx.t0a (`83a6148`, fix round `be46e44`, merge `754e439`): reflection helper schema 3 (D91), C++ side. Written
  only when a 2D texture, a sampler or a non-compute stage is present, so every committed artifact set stays
  byte-identical (`cargo gust check --recompile`; old and new helpers equal on 18 compared documents). Texture
  bindings report shape, access, result type and format (a sampled texture always `read` and `unknown`; a storage
  texture its declared or inferred format; no byte layout for texture results); samplers; the stage (argv,
  default `compute`); a fragment's targets in SV_Target order. Comparison samplers, 1D/3D/cube/array/multisampled
  and combined textures are refused by name. X-S2 outcome A: the API's facts equal slangc `-reflection-json`, so the
  helper is the D17 witness and the CLI facts are an optional agreement check. 11 probe inputs with expected output
  run in the Reflect suite. xtask's helper pin accepts schema 2 or 3 (mx.t0b drops 2). Opus merge after one fix
  round.
  Main: 22 gate steps green on `893d959` (01:59 to 02:29Z, RTX 5090) with the schema-3 helper; pin 223/26.
- M7 m7.t13 (`40726ea`, fix round `4275104`, merge `b88bfb0`): T13, the GPU active count to indirect dispatch, in
  `examples/component-pool`, re-typed by hand from the `WIP T13` stash's design (never applied). `classify` counts
  live particles with an atomic add, `prepare` clamps the GPU-written count to the allocation and the budget into
  the indirect arguments, the consumer guards `i < active && i < len`; every binding is independent and non-empty,
  the graph's edges are declared, and no readback decides work. Every stash test is kept. 14 exported kernels
  (`pool__classify`). The plan's `active_count` feature is not added: the stash's entry named a gust-wgpu test file
  that does not exist; the T13 GPU tests are ignored tests that `check-examples` and `check-full` run with
  `--include-ignored` (16 of 16 on the RTX 5090, Vulkan). Mutations fail them: the clamp, either guard, the count
  reset; a dropped edge is refused (`GraphMissingDependency`). Uncertainty: only the RTX 5090 has run them so far;
  the nightly gpu-software list runs `check-examples` on lavapipe; the 890M, DX12 and Metal are untried. Active
  particles stay a prefix of the pool, checked on the host only, until m7.t14 adds compaction. Opus merge after one
  fix round.
- M7 m7.r2 (`900068e`, fix round `88793a0`, merge `09203ae`): scan v0 in `gust-algo`: `scan::inclusive` and
  `scan::exclusive` over `u32` (plain `+`: the GPU wraps, the debug twin panics; `reduce::sum_wrapping`, which this
  slice adds, is the wrapping sum), `2k + 1` dispatches in
  one batch over `k` levels: 3 for n <= 65 536, 5 for n <= 2^24, 7 above. Deviation: the plan named 5 and 7 tiers
  only; a one-level input needs just 3. Golden `scan.slang` (6 entries) with its fixture; gust-algo GPU tests 12 to
  20 (`ALGO_GPU_TESTS`), including the 7-dispatch path at 2^25 on ones. Mutations fail a test: a skipped add-back,
  `exclusive` returning the inclusive sums, and plain `+` in `sum_wrapping` (by D87 the Slang is the same, so the
  twin and a source-text test catch it). Opus merge with no must-fix.
  Main: 22 gate steps green on `09203ae` (02:39 to 03:02Z, RTX 5090); pins 223/26 and gust-algo 20.
- MX mx.n (`cb528b2`, fix round `2d24624`, merge `4d4dafe`): the naga layout gate (M6 close ruling 4), a gust-wgpu
  test that needs no adapter. It parses and validates WGSL with the naga wgpu runs (`wgpu::naga` 30.0.1, the
  capabilities and flags of `create_shader_module`; a control test shows an f16 module that the all-capabilities
  default would pass) and compares the `proc::Layouter` size, alignment and offsets of every storage and uniform
  binding with the descriptor's `GpuPod::LAYOUT`, both ways. 120 modules: the 55 compute entries of the 13 goldens
  through the slangc CLI, the 65 fixture kernels through the reflection helper (the route `HeadlessDevice`
  compiles), and the committed precompiled WGSL. naga refuses none and no layout differs; nothing is allow-listed.
  It replaces m6.m2's by-hand naga run. It runs in the Slangc suite (CI job `slang`) and under the GPU pin (D98,
  amends D95): 223/26 to 232/27. Mutations: a shifted expected offset and the all-capabilities default each fail
  it. Exported WGSL (`compile_reflected_clean`) is gated only through the committed precompiled file. Opus merge
  after one fix round and a re-review.
  Main: 22 gate steps green on `4d4dafe` (03:45 to 04:14Z, RTX 5090); pin 232/27. CI's `msrv` job then failed on
  an `if let` match guard in the new test (not stable on Rust 1.90); fixed in `de289c5`, and the coordinator's main
  gates now run the same 1.90.0 check.
- M7 m7.r3 (`494bf32`, fix round `365722c`, merge `8027169`): compaction v0 in `gust-algo`. `compact::count` (a mask
  pass, then the exact on-device `reduce` sum; no readback, pinned by a source test), `compact::indices` (exclusive
  scan of the mask, then a scatter; `flags.len()` long, the first `count` entries are the positions, the tail is 0)
  and `gather_u32`, `gather_i32`, `gather_f32` (output `indices.len()` long, 0 from `count` on and wherever an index
  is past `values.len()`). Any non-zero flag counts as 1. The kernels are block-strided like reduce, because one
  invocation per element passes the 65 535-workgroup ceiling at 2^24 + 1. Golden `compact.slang` (5 entries; the
  naga gate now covers 130 modules). A user struct is gathered by the user's own block-strided kernel, shown in
  tests/struct_gather.rs; a generic POD gather is deferred to M9. gust-algo GPU tests 20 to 32. The mutex that
  serialised them is gone (D97): the light tests run in parallel and the 7 heavy ones (n >= 2^24 or at the binding
  limit) share one lock; 3 parallel runs passed 32 of 32, peaking about 2.5 GB above a 2.5 GB baseline (serial
  about 1.4 GB above, unlocked parallel 4 to 6 GB above). Mutations: a scatter to the element's own index and an
  off-by-one gather bound fail twin and GPU tests; a dropped gather guard fails the twin test only (the GPU test
  passes because out-of-range reads return 0 on this adapter). Opus merge after one fix round.
  Main: 23 gate steps (the 22 plus the Rust 1.90.0 check) green on `8027169` (05:16 to 05:42Z, RTX 5090); pins
  232/27 and gust-algo 32. CI's gpu-software ran the parallel gust-algo set on lavapipe (32 passed).
- M7 m7.a1 (`7ea07f4`, fix rounds `ffb5b76` and `d559e72`, merge `5609536`): the map API (D60, D99). `#[gpu] pub fn
  saxpy(a, x, y) -> f32` stays a plain function and gains `pub mod saxpy` with the generated kernel (grid-stride,
  workgroup 256, 16 776 960 invocations at most, a length-1 argument broadcast), `map`, `map_on`, `map_on_async`,
  `map_gpu`, `map_gpu_on` and `map_async`; under `GUST_PROFILE=cpu` only the CPU forms, with no `gust_wgpu`. Lengths
  are checked before any device work (`LengthMismatch`, `Empty`, `TooLong`). `map_async` exists on every target and
  the blocking calls are native only (D69, D97). GUST-E0714 (map signature), E0715 (name collision), E0716 (a nested
  `#[gpu]` function); 3-wide values reuse E0204. The dispatch id is a reserved name, so a parameter named `id`
  works. Map arguments are keyed on the host type, so a `bool` slice for a `u32` parameter fails to compile (two
  check-ui fixtures, 33 in all). Golden `map.slang` (5 entries; the naga gate covers 140 modules). check-cpu-target
  requires the map case's line; check-feature map runs the new tests. A wasm32 crate compiles `map_async` (dev
  profile; no browser run). Mutations: a dropped guard is caught only by the CPU twin (the GPU's robust bounds hide
  it); a skipped length check, a missing E0715 and a broadcast reading index i each fail tests. `TooLong` is
  unit-tested only (a real call needs more than 2^32 elements). Pin 232/27 to 244/28. Opus merge after two fix
  rounds and a re-review.
  Erratum (m7.a2): the map kernel named its dispatch id `__gust_id`, a reserved CPU-twin marker of the export
  guard, so from `5609536` until m7.a2 `cargo gust build` refused every `#[gpu] fn` (E0712). m7.a1's tests and
  its wasm32 build never ran export mode.
  Main: 23 gate steps green on `5609536` (06:06 to 06:42Z, RTX 5090); pins 244/28 and gust-algo 32.
- M7 m7.t14 (`c08e560`, fix round `dc7fc43`, merge `f96aff1`): retirement and compaction in component-pool. A
  particle retires when `steps >= lifetime` (a one-element device buffer), judged per slot, so in any slot order.
  Each frame: `mark_live`, then gust-algo `compact::indices`, then one graph that gathers the live particles into a
  dense prefix, runs `prepare` and the indirect `integrate` on it, and scatters them back. The pool stays sparse;
  retired and unspawned slots are never read or written. No readback decides work; the active-count readback only
  reports. The GPU result is checked every frame against an independent host filter: flags, count, indices, the
  dense prefix (and zeros after it), and every untouched slot byte for byte. Sizes 0 to 65 537, seven retirement
  patterns, two budgets, both release orders. This closes the T13 gap for the compacting path; the T13 path stays
  valid only on emitter-ordered pools where nothing retires (the two must not share a pool). The order from
  compaction to `prepare` rests on blocking waits (`dispatch_batch`, `execute_graph`), not on a graph edge: dropping
  the gather to `prepare` edge is refused as a resource hazard. gust-algo becomes a path dependency of the example
  (check-arch accepts it); exported kernels 14 to 17. Mutations: identity indices, a gather off by one, and a
  `mark_live` without the lifetime test each fail GPU tests. One adapter (RTX 5090, Vulkan). Opus merge after one
  fix round.
  Main: 23 gate steps green on `f96aff1` (07:09 to 07:40Z, RTX 5090); pins 244/28 and gust-algo 32.
- M7 m7.g1 (`944b2c6`, fix round `25b08fe`, merge `1516c94`): workgroup shared memory and barriers in the dialect
  (D100, D101). `Workgroup<[T; N]>` kernel parameters become per-kernel `groupshared` arrays (16 KiB per kernel at
  most); `LocalId`/`GroupId` are derived from the dispatch id; `workgroup_barrier()` lowers to
  `GroupMemoryBarrierWithGroupSync()` (SPIR-V `OpControlBarrier`, checked with spirv-val and spirv-dis). The
  validator follows plan §4.2 as a whitelist of barrier positions, and the barrier pass itself rejects `return`,
  `?`, labelled jumps and `break`/`continue` in a barrier loop, so it does not lean on the dialect's general bans.
  New diagnostics E0119, E0210, E0327, E0414 to E0416, E0717, E0718; E0709 now rejects `cpu = "lockstep"` (m7.g2).
  13 check-ui fixtures (46 pinned in all); the `?` fixture keeps its `?` in a helper because rustc adds its own
  error beside the macro's for one in the kernel body, so direct pass tests cover that case. GPU (RTX 5090): the
  block reduce of plan §4.1 is bit-equal to an integer host sum at 1, 255, 256, 257 and 65 537 elements, and every
  invocation's ids equal `id % 256` and `id / 256`. Mutations: dropping either barrier fails the block reduce
  (both gave the same wrong partial, 10701 for 12120, on this GPU); a barrier allowed in `if` lets three fixtures
  compile; `GroupId` as `id % size` fails the id test; no 16 KiB check lets its fixture compile. check-changed now
  runs the macro suite whenever gust-macros changes. The CPU twin's id derivation writes a size-1 axis out (clippy
  `modulo_one` in user crates). One adapter. Pin 244/28 to 249/29. Opus merge after one fix round.
  Main: 23 gate steps green on `1516c94` (08:57 to 09:32Z, RTX 5090); pins 249/29 and gust-algo 32;
  check-examples green after the merge (the validator now runs on every example kernel).
- M7 m7.a2 (`6afbd36` and `126363c`, coordinator merges `218c06e` and `2285111`, fix round `ab7097e`, merge
  `44299e5`): map examples and evidence. `examples/map-chain` runs three `#[gpu] fn` maps as a resident chain
  (`GpuVec` and `map_gpu_on`, one upload and one read-back counted as the device pool's hand-outs; a read-back that
  bypasses the pool would not be counted) and as host-slice calls, both against an independent `f64` reference
  within a derived 9u bound; tests from 0 to 65 537 elements and one large size. web-vector-add gains a `map_async`
  path behind `default_device_async` (compiled for wasm32 and checked by check-web's tree guard; the full check-web
  also runs it, see the erratum below). Committed artifacts for both examples; the web byte-copy test now accepts a
  superset manifest and still
  compares the shared kernels, `schema` and `slang`. It fixes the m7.a1 map kernel id (renamed `__gust_gid`, with a
  regression test over the exported `.slang` and record). Exported kernels 20 (m7.t14 and m7.a2 three each). The
  README map table is provisional: a smoke run on the shared RTX 5090, labelled with its conditions and with what
  it checked; map over host slices is 0.49 to 1.05 of a hand-written dispatch, and a cheap function never beat the
  CPU at the sizes measured. The published run waits for a quiet window. Under `native` a `#[gpu] fn` cannot run
  from an artifact yet (the workspace profile pin requires `slang-runtime` on every example). Mutations: a
  read-back between steps, swapped steps, a deleted artifact and the old id name each fail. Opus merge after one
  fix round.
  Main: 23 gate steps green on `44299e5` (10:23 to 10:57Z, RTX 5090); pins 249/29 and gust-algo 32;
  check-examples green.
  Erratum (M7 close): the full check-web ran this path in headless Chrome at m7.a2's own gate; the page logs `GUST_OK`
  only after `double_add::map_async` matches the host reference (lib.rs:145-160). The sentence "not run in a browser"
  above was wrong. This does not prove the wasm32 `Job` contract (D69), which stays open (NEXT_TASKS).
- M7 m7.r4 (`0c5d456`, fix round `b945ab0`, merge `d6b425f`): gust-algo v1 with shared memory. Block reduce (sum,
  min, max over u32/i32/f32 and the wrapping u32 sum) and tile scan (u32 inclusive and exclusive) with
  `Workgroup<[T; 256]>` and barriers, `cpu = "unsupported"` (D101); v0 stays the CPU form and the fallback
  (`limits::admits` picks v0 where a v1 launch or its 3072 bytes of workgroup memory do not fit). Public signatures
  unchanged; f32 sums now differ bit-wise from v0 (another grouping) within the bound of the variant that ran, and a
  caller may assert the larger of the two bounds. Measured end to end on the shared RTX 5090 (interleaved, 5
  warm-ups, 3 to 5 runs): median v0/v1 1.16 to 1.38 for reduce and 1.52 to 3.76 for scan at 1e6, 1e7 and 1e8, so
  `variant::shipped` picks v1 for all six operations. The choice is provisional: the statistic (median of per-run
  medians) was chosen after the runs, the lowest single run was 1.085 (min f32, 1e8), the small-size win is mostly
  one dispatch and one pooled zeroing fewer, and the Radeon 890M half of plan §5.5 is owed. The builder's own VRAM
  reached 4.3 GB at 1e8, over the slice's 1 GB limit (no other work was disturbed). component-pool's ignored GPU
  tests pass on v1. Mutations: a dropped barrier (17 tests fail), a dropped scan guard (8 fail; the validator
  accepts it), a flipped shipped variant (the observer test fails). Pin gust-algo 32 to 49; naga_layout goldens 67
  to 82. Opus merge after one fix round.
  Erratum (public CI on `a6a1546`): `gpu_v1_runs_the_deepest_schedules` bound 2^26 + 1 `u32` (256 MiB) on the
  adapter's own limits, and lavapipe allows 128 MiB, so gpu-software failed with `DeviceLimit` before any dispatch.
  `282ad27` (merge `9dda10d`): below that limit the test prints that the three-pass reduction did not run, asserts
  the `DeviceLimit` of the smallest input past the limit, and runs the deepest reduction that fits (2^25 elements, two
  passes) and the deep scans; unchanged on the RTX 5090.
  Main: 23 gate steps green on `d6b425f` (12:15 to 12:46Z, RTX 5090); pins 249/29 and gust-algo 49.
- M7 m7.d (`dfead07`, fix round `4428dca`, coordinator merge `36d78c2`, merge `853aade`; D102): multi-dimensional
  dispatch. `Extent { x, y, z }` with `call_extent`, `submit_extent` and `dispatch_extent` beside the 1D forms;
  `LengthRule::Shared` compares the checked product. The cap rule is one function on both backends
  (`Extent::rounded_total`: whole workgroups per axis, then the product, at most 2^32); the GPU also checks
  workgroup size y and z and workgroups per axis; a zero axis dispatches nothing. The CPU twin walks z, y, x with a
  1D fast path (check-cpu-target 160 s to 72 s). `BufferDispatch` keeps `element_count` public and its y and z
  private, so the old `d.element_count = n` pattern dispatches n (regression test). Evidence on the RTX 5090: 16x16
  and 4x4x4 kernels on the GPU and the twin against a host reference (1x1, 15x17, 256x256, 3D, zero axes,
  `LocalId`/`GroupId` exact in 2D); exactly 2^32 invocations run in 2D (the last cell read back) and in 3D
  (acceptance and invocation 0), one past refused. On a CPU adapter the giant dispatch is not run and a line says
  so; that branch first runs in public CI (lavapipe). The twin at 2^32 is checked through `cpu::validate` only.
  Staged graphs stay 1D (SEMANTICS says how they refuse); the generated host takes an extent for 2D and 3D kernels.
  Error texts no longer call y and z unsupported or name M7. Mutations a to d each fail a test. Pin 249/29 to
  270/30 (17 GPU and 4 host tests). Opus merge after one fix round; the reviewer's clippy on the wip was green.
  Main: 22 of 23 gate steps green on `853aade` (12:50 to 13:27Z, RTX 5090; pins 270/30 and gust-algo 49) and
  check-examples green; clippy-wasm refused four native-only 1D launch helpers as dead code on wasm32, fixed in
  `154102a` with the file's `cfg_attr` allow. With the m7.r4 lavapipe fix merged (`9dda10d`), fmt, clippy,
  clippy-wasm, check-web, gust-algo and MSRV green (13:32 to 13:35Z).
- M7 m7.p (`e2612b6`, fix round `2095066`, merge `910ee1c`; D103): `par_for!`. The macro lowers the body once under a
  placeholder, names the inner `#[gpu]` module by the hash of that Slang, and expands to a typed launch through
  `dispatch_extent`; schema 2 export records without `source` and one sidecar per call site, read by cargo-gust
  beside schema 1 (unchanged byte for byte). Evidence on the RTX 5090: 26 GPU and twin tests against host references
  (1D, 2D, 3D, non-multiple and zero extents, over the cap, scalars, the default device, resident `GpuVec`, and a
  `workgroup_size` taller or deeper than the loop), the ten-call Slang golden, hygiene (spelling, line, file and
  profile give one key; two equal bodies give one artifact and two sidecars), byte goldens for the schema 2 record
  and the sidecar, check-ui fixtures for E0719 and E0720, and a cpu-target case. The Opus review found that the
  guard compared only the named axes, so a taller workgroup ran the body more than once (probe: `[4, 4, ..]` for a
  +1 body); fixed, and the twin tests fail on the old guard. On the GPU those tests do not catch the old guard,
  because the racing `+ 1` writes all store 1. Pin 270/30 to 296/31. Not yet: `doctor`/`check` list only the
  origin site, the naga layout gate skips `par_for!` kernels, the over-cap error is `map::Error::Device`, and
  `cargo gust build` cannot export a `par_for!` kernel until m6.u2f. Opus merge after one fix round.
  Main: 23 gate steps green on `910ee1c` (16:55 to 17:33Z, RTX 5090; pins 296/31 and gust-algo 49) and
  check-examples green.
- M6 m6.u2f (`9dc3169`, fix round `e596bb7`, merge `bee193a`; D104): `cargo gust build` on uniform kernels.
  Before it, every kernel with a `Uniform<T>` failed the export with "missing descriptor element layout" (found by
  the m7.p builder, reproduced on a plain `#[gpu]` kernel): the macro writes no uniform layout and cargo-gust filled
  only storage ones. cargo-gust now fills a uniform from the reflection's `constantBuffer` element as `Std140V1`
  (fill.rs, export.rs), for `build` and `check`. Evidence: stored helper output for a uniform kernel and a nested
  one with padding builds through the export path, and the filled layouts equal the macro's descriptor layouts; bad
  offset, size, nested alignment, field name, rules and resource kind are refused; a std140-valid rename passes the
  export and fails `verify_artifact`; a probe crate ran `build`, `check`, `check --recompile` and a SPIR-V build.
  Mutations a and b fail tests. Not yet: vector and matrix elements (`Vec4`, `Mat4`) still fail `cargo gust build`
  for storage and uniforms ("unsupported element type `vector`"), and uniforms are not listed in `export_unchecked`
  (D104). Opus merge after one fix round.
  Main: 23 gate steps green on `bee193a` (17:40 to 18:12Z, RTX 5090; pins 296/31 and gust-algo 49) and
  check-examples green.
- M7 m7.t1 (`e1c2410`, fix round `fd7a7b6`, merge `1278b61`): tidy pass 1, the cleanup scout's "now" items. xtask
  has one `exit_code` helper (process.rs) for its five copies, behaviour unchanged. The README's limits and
  dispatch claims now match m7.a0 (D84) and m7.d (D102), and short `par_for!` and workgroup-memory sections mark
  each claim as its honesty table does. HANDOFF drops the T13 stash note; `.gitignore` drops the dead
  `/artifacts/generated-wgpu/` entry and ignores `/.claude/`. The `element()` dedupe in gust-macros waits for m7.lv,
  which edits the same expand files. Opus merge after one README fix round.
  Main: 22 of 23 gate steps green on `1278b61` (19:40 to 20:22Z, RTX 5090); gpu-verify died once in the
  gust-algo GPU tests (STATUS_ACCESS_VIOLATION, NEXT_TASKS) and passed alone (20:25 to 20:32Z); check-examples
  green.
- M7 m7.f1 (`754f12f`, fix round `64100b2`, merge `96051c8`): the Linux CI flake "Text file busy" (ETXTBSY) on
  `6be06d4`. A test wrote a helper script and ran it while another thread's `fork` still held the write
  descriptor. The four places in `gust` that start the reflection helper or `slangc` (slang/mod.rs `compile_at`,
  reflect/mod.rs `compile_reflected_with_helper`, the clean-compile closure and `reflect`) now go through one
  bounded retry on `ExecutableFileBusy` only (5 tries, 10 to 80 ms apart; every other result returned at once), so
  real programs that write or download a helper and run it are covered too. Tests inject the spawn: the bound, the
  waits, the last error returned, and no retry for other errors. Opus approved; one test nit fixed.
- MR mr.t1 (`448c52b`, fix round `069db3b`, merge `76cfeb0`; D109): `gust::toolchain`, the one owner of the
  toolchain-location rules, as a std-only `#[doc(hidden)]` module that is not wired yet (mr.t2 adds the `mod` line
  and points cargo-gust and the bridge at it). The cache root, the Slang pin and validated-build rule, the `slangc`
  and helper paths in the order `GUST_SLANG_REFLECT`, managed cache, checkout, and the version check. Stricter
  than cargo-gust's copy: a relative `GUST_SLANG_REFLECT` is refused, no current-directory or bare-name lookup,
  and the checkout fallback needs the `xtask/Cargo.toml` marker and `crates/gust` resolving to the crate's own
  directory (a vendored copy or a nested work directory finds nothing). The tests copy cargo-gust's tables case by
  case (slang_tests.rs) and run on hand-built environments; three mutations fail tests. Opus "merge"; the four
  should-fixes and two nits were taken. Not yet: the `slangc -version` launch is outside m7.f1's retry (mr.t2).
  Main: 23 gate steps green on `96051c8` (20:50 to 21:23Z, RTX 5090) and check-examples green.
- M7 m7.lv (`3d5d0c8`, fix round `9d7165e`, merge `9d47f67`; D116): uniform and vector layouts in the
  export record. The macro now writes `std140_v1` layouts for uniforms and `storage_v2` layouts for storage
  elements holding `Vec2`/`Vec4`/`IVec*`/`UVec*`/`Mat2`/`Mat4` (new `vector` and `matrix` kinds), so those kernels
  build with `cargo gust build` and every layout the macro describes is checked against the reflection at export;
  a null uniform is listed in `export_unchecked` (D104 retired). Records with only scalars and every existing
  golden are unchanged; new golden uniform.kernel.json. Evidence: a probe crate with five kernels (nested uniforms,
  `Frame` with `Mat4`/`Vec4`/`Vec2`, vector storage, and storage `Mat4`/`Mat2` and a struct holding a `Mat4`) ran
  `build`, `check` and `check --recompile` with no `export_unchecked` entry; a test rebuilds the macro's own
  descriptors from the records; tampered records are refused, both by the rules and, with valid rules, by the
  reflection comparison; the run-time check (D17) still refuses a std140-valid rename; mutations a to c fail
  tests. Opus "merge after fixes" (a torn error message, the run-time pin, a rules-valid tamper); fixed, plus a
  storage-matrix end-to-end case.
  Main: 23 gate steps green on `88b46d0` (21:29 to 22:08Z, RTX 5090) and check-examples green.
- MR mr.a (`c520795`, fix round `f2125ec`, merge `88b46d0`; D107, D110): packaging metadata. The workspace
  gains `repository`, `keywords` and `categories`; the four publishable crates (D110) set `documentation` and
  docs.rs metadata, and the internal dependencies are exact `=0.1.0` pins (D107). `cargo-gust` is publishable now
  and excludes its test modules and testdata; gust-macros excludes its collision tests; every example, gust-algo
  and xtask say `publish = false`. Each crate has a README and the two licence files; the root `LICENSE-APACHE` is
  now the full Apache License 2.0 text (it was the short notice), byte-equal in every copy. `cargo xtask lint`
  checks the metadata, the licence copies and that every `path` dependency on a `crates/*` package names it (or a
  matching `package =`), from `cargo metadata` (offline). Evidence: the four package lists hold no test, fixture or
  machine-specific file; packaging with verification of all four passes; lint mutations a to d fail. Opus "merge
  after fixes"; the six items ruled were fixed. Not yet: the crate READMEs' `cargo install cargo-gust --locked`
  works only after mr.c (today it stops at the `gust` build script without `GUST_PROFILE=dev`), and the root
  README's lint line is mr.d's.
- M7 m7.t2 (`1142a09`, fix round `6f37387`, merge `6b0d59a`): one element-type lookup in gust-macros.
  `map` and `par_for!` held two copies of the type-to-element rules; they differed on purpose in diagnostic code
  (`MapSignature` against `ParForBinding`), wording and `bool` (a map accepts it, a `par_for!` buffer does not).
  Now `element_types` (expand/map.rs) is the one pure lookup, returning the element types or a reason
  (`ElementReject`), and each site keeps its own code, text and `bool` rule. Output is byte-identical: no golden,
  expected or UI file changed. The review found nothing pinned `par_for!`'s own rejections, so two check-ui
  fixtures now do (`par-for-bool-buffer`, E0720; `par-for-three-wide`, E0204), and dropping the `bool` guard fails
  the first. Opus merge; that should-fix and a doc nit taken. Main gates then found xtask's fixture-name pins
  (tests/ui.rs) still without the two new fixtures; `6c83aab` adds them.
  Main: 20 of 23 gate steps green on `6b0d59a` (22:21 to 22:52Z, RTX 5090); xtask-test, unit and slangc failed
  on those pins and passed with fmt and clippy on the fix (22:55 to 23:05Z), and check-examples green.
- MR mr.c (`9c19a08`, fix round `e421426`, merge `e85e1b5`; D108, D117): the `cargo-gust-bridge` feature.
  `gust` gains the internal feature `cargo-gust-bridge`, which `cargo-gust` enables on its `gust` dependency, so
  `cargo install cargo-gust --locked` builds with `GUST_PROFILE` unset: a release build with the bridge infers `dev`
  (not on `wasm32`) and prints one warning, and an explicit `native`, `web` or `cpu` is unchanged. The kill rule did
  not fire: from `tests/precompiled/app` the feature is not in the graph. check-precompiled gains E6g (`dev` and the
  warning), E6h (refused under `native`), E6i (this repository's `--workspace --release` check is `dev` with the
  warning) and E6j (a mistaken `cargo-gust` dependency, D117). Install proof: with `GUST_PROFILE` unset,
  `cargo install --locked` into a scratch root, then `--version` and `doctor`. The review's must-fix was the record
  (D117); its should-fixes (the evidence line, the stale sentences in README, lib.rs and VALIDATION, every gate on
  the final tree) and three nits were taken, and the ci.yml comment is mr.r's.
  Main: 23 gate steps green on `e85e1b5` (2026-11-03 23:34 to 2026-11-04 00:16Z, RTX 5090) and check-examples green.
- MX mx.p0 (`d10c871`, fix round `c5a4ac2`, merge `7ed260f`; implements D63, plan §2): P0, the
  stage-profile trait. `StageProfile` (crates/gust-macros/src/profile/mod.rs) has fourteen methods and one
  implementation, `grid` (profile/grid.rs); the emitter, the validator, the expansion and the twin harness now read
  every stage-specific rule through it: the stage attribute, the entry signature, prologue and epilogue, extra
  bindings, invocation names, binding slots (the emitter numbers and declares a resource by the same slot rule as the
  descriptor; a Probe test pins it), value-parameter refusal, `#[kernel]` options and the default workgroup, the
  dispatch-parameter sentences, the twin's iterator and the reflected workgroup size. The byte-identical gate held:
  no golden, artifact or UI expectation changed, and `cargo xtask export-artifacts --compare` (new, with
  `--hash-manifest`) matched a manifest of 80 exports (`.slang`, `.rs`, `.wgsl`, `.spv`) captured at `6b0d59a`
  before any source edit. Kill rule (§2.4) clear: fourteen methods, no hook sees a syn body, no profile call in
  `emit_statements` or `emit_expression`. Not yet read by anything: `shape`, `lower_output_write` (mx.c's
  classifier), `contract_tier`; a shape refusal from `validate_body` uses E0811 as a placeholder until mx.c gives it
  a code; an extra binding has no descriptor entry yet (mx.p1a). Opus merge after fixes; the must-fix (slot
  numbering), three should-fixes and four nits were taken.
  Main: 23 gate steps green on `7ed260f` (2026-11-04 01:15 to 01:54Z, RTX 5090), check-examples and the export compare green.
- MR mr.r (`dadf4f5`, fix round `b521215`, merge `9cc2f60`; D107, plan §3.3):
  `cargo xtask check-release [--check-only] [--work-dir DIR]`, the permanent release gate (xtask/src/release.rs). It
  finds the publishable members and their names in `cargo metadata`, so it passes unchanged after the D48 rename, and
  runs: R1 one `cargo package --locked` of all four with verification; R2 each package's file list against one
  allow-list (E8 now uses the same list and the same work directory, which reports a failed deletion); R3 metadata, one
  version, exact internal pins; R4 every other member unpublished; R5 `cargo doc` with every warning an error on stable
  and `+nightly --cfg docsrs` for the host target, skipped with a note when no nightly toolchain is installed
  (`KNOWN_DOC_DEBT` empty since mr.b2; docs.rs also builds the `wasm32` target, NEXT_TASKS, "MR follow-ups"); R6 each
  `.crate` under 2 MiB; R7 the README's "Install from crates.io" recipe word for word (its blocks equal the fixture
  `xtask/src/release/hello-gust/`, users depend on `"0.1"` per D107) built against the unpacked crates, `cargo install`
  of the unpacked `cargo-gust` without `GUST_PROFILE`, `cargo gust build`, the release build and both runs on the GPU;
  R8 `cargo publish --dry-run --locked` (it warns that an unrelated `gust` 0.1.0 exists, as expected before the rename).
  `--check-only` skips what needs Slang or a GPU and prints each skip. CI runs it in a new `release` job; `check-full`
  runs it in full. Opus merge after fixes; no must-fix, five should-fixes and five nits taken. Main: 23 gate steps green
  on `9cc2f60` (2026-11-04 02:08 to 02:39Z, RTX 5090), check-examples and the full check-release green.
- MR mr.d (`7a925dc`, fix round `b9357d2`, merge `7598a3c`): docs that work from crates.io, prose only.
  The root README gains the "Install from crates.io" path around check-release's code blocks (the dev run with a
  user feature, the release build, renamed dependencies and the two-direct-`gust` clash), with a note that the
  packages are not on crates.io yet: the prose uses the release names (D48) and the blocks keep today's names until
  mr.n. New "Platforms", "Stability" and "Minimum Rust" (1.90, the `msrv` CI job; gates on stable 1.98.0) sections;
  `CHANGELOG.md` (0.1.0) and `docs/development/RELEASE.md` (the steps, which are the owner's acts, and the
  post-publish check) are new; ARCHITECTURE names package and library names; the crate READMEs install with
  `--version "~0.1"`. Opus merge after fixes: the must-fix (the README said the crates were published), three
  should-fixes and ten nits taken.
  Main: docs-check, lint, xtask tests and check-release --check-only green on `7598a3c` (2026-11-04 03:38 to 03:42Z; Markdown-only slice).
- MX mx.k (`59c47c6`, fix round `f2fe244`, merge `289d958`; D89, plan §5.4): the shape in the
  descriptor, the record and the manifest. `gust::Shape` (`#[non_exhaustive]`: `Grid`, `Pixel`) and
  `KernelDescriptor::shape`, which the macro sets from the stage profile; new public `Shape::{name, from_name,
  slang_stage}` and `gust::slang::compile_source_as`. Record schema 3 is schema 2's grammar plus an optional `shape`,
  written only for a non-grid kernel, so every grid record keeps schema 1 or 2 byte for byte; readers accept 1 to 3,
  read a missing `shape` as `grid` and refuse `shape` under 1 or 2. Manifest schema 2 (a `shape` on every kernel) is
  written only when a non-grid kernel exists; `cargo gust check` compares each entry's shape with its record's.
  `gust::slang`, `gust::reflect`, the helper's argv and cargo-gust take the Slang stage from the shape;
  `KernelCacheKey` has `shape`; `GOLDEN_KEYS` pins one body under two shapes as two keys. The helper is now required
  at schema 3 (xtask and cargo-gust refuse an older one with a rebuild hint, and gust's reflection names it), since
  an older helper cannot take the stage argument. No pixel kernel exists yet: a hand-written pixel descriptor fails
  closed at the helper. Byte-identical gate held (80 exports, every artifact, the schema 1 and 2 goldens). Opus merge
  after fixes; no must-fix, two should-fixes and two nits taken.
  Main: 20 of 23 gate steps green on `289d958` (2026-11-04 03:55 to 04:28Z, RTX 5090); the Gpu suite and verify --mode
  gpu failed on the pin, fixed in `c9862eb` (GPU_SUITE_PIN 297/31), then green with fmt, xtask test and lint (04:36 to
  04:45Z); check-examples and the 80-export compare green; check-release --check-only green in a fresh target directory
  (04:47 to 04:52Z; in the shared one cargo reused a stale gust build from its temporary registry, an mr.p item).
- M7 S7.4 (spike, D118; plan §1a): the lockstep barrier twin premise ended in outcome C. A hand-written threaded
  twin of the block reduce (256 scoped threads per workgroup, a `Mutex` + `Condvar` phase barrier, std only, no
  `unsafe`) handled every injected panic, barrier mismatch and timeout cleanly, but took 102 to 104 s at 1e6
  elements (A needs 2 s, C starts at 20 s; five runs, median, quiet window 2026-11-04 04:58 to 08:08Z, both output
  carriers alike): about 2.9 ms per barrier round, linear in the workgroup count. m7.g2 is dropped; barrier kernels
  keep `cpu = "unsupported"` (D101); m7.c no longer waits on m7.g2. The scratch crate stays local, never merged.
- M7 S7.5 (spike, D119; plan §1a, §6): the chunked CPU map ended in outcome A. The generator's chunk body over
  `std::thread::scope` (safe Rust, std only) gave the k = 64 polynomial 14.2x at 1e8 elements on 24 threads and
  9.6x at 1e7; vector-add 2 to 9x; every result bit-exact with one thread; the lowest failing index re-raised (48
  cases, 0 failed). Spawning costs about 0.1 ms per thread, so m7.c also bounds the thread count by the input and
  measures that bound (D119). Quiet window 2026-11-04 08:09Z, alone. The scratch crate stays local, never merged.
- MR mr.r2 (`62dc2fa`, fix round `e67a1b1`, merge `b719a30`): check-release packages in a target of its own.
  R1's one-call `cargo package` and R8's `cargo publish --dry-run` verify each crate against cargo's temporary
  registry, and cargo fingerprints a registry crate by name and version, so a build left in the caller's target by an
  earlier run was reused although the source changed (seen on the mx.k merge: cargo-gust built against a `gust`
  without `Shape`). Both now build in `<work>/package-target`, new each run. Cargo also unpacks that registry into
  `$CARGO_HOME/registry/src/<hash>/`; check-release deletes only the entry that its own build's dep-info names (so a
  concurrent run's entry is never touched) and fails, naming the entry, when that entry existed before the run (a
  reused `--work-dir`). Reproduced first as pre-registered: a probe constant used by cargo-gust failed R1 on the old
  code (E0425) and passed on the new. The fail-closed path is covered by a unit test only. Opus merge after fixes:
  the must-fix (concurrent runs deleting each other's entry), two should-fixes and the nits taken.
  Main: 23 gate steps green on `b719a30` (2026-11-04 09:49 to 10:20Z, RTX 5090) and check-release --check-only green in
  the shared main target (10:20 to 10:24Z; registry/src clean after).
- MX mx.t1 (`e9c83ca`, fix round `a836136`, merge `00b72c7`; D64, MX plan §3.1, §3.2, §3.5): textures and samplers in
  `gust`. `gust::texture` has the dialect types `Texture2D<T>`, `StorageTexture2D<F>` (the three r32 formats),
  `WriteTexture2D<F>` (all nine), `Sampler`, `Format`, `TextureUse` and `SamplerOptions`, and no wgpu type. A texture is
  a `Resource` of kind `Texture`; a sampler is its own call argument (`SamplerArg`, a sealed `SamplerSet` on a defaulted
  parameter of `Call`), so a typed call refuses a texture, a sampler or a buffer in the wrong place at compile time
  (five `tests/ui` fixtures; check-ui pin 59). The CPU twin has `CpuTexture2d<F>` and `CpuSampler` with `load`, `store`
  and `sample` (nearest and bilinear, clamp and repeat, the error domain of a linear sample), each convention tested
  with hand-worked values; `cpu::validate` refuses a sampler from another device. Descriptors carry a storage stand-in
  for textures until mx.t0b's `texture_v1`; cargo-gust's record reader and the artifact writer refuse the texture and
  sampler kinds until mx.t3. SEMANTICS §1, §4 and §5 gain the twin's texture rules; the ledger rows KM-12 to KM-14 wait
  for mx.t4's measurement (the id guard keeps 11 rows). Opus merge after fixes: no must-fix, three should-fixes taken,
  the fourth a plan edge (mx.t2 after mx.t0b). Main: 23 of 23 gates green on `00b72c7` (2026-11-04 14:00 to 14:44Z, RTX
  5090).
- MX mx.t0b (`8ba6482`, fix round `55c5072`, merge `3bea3a3`; D17, D91, D120, MX plan §3.3): helper schema 3 on the Rust
  side. The reflection reader reads schema 3's texture and sampler bindings, the entry point's stage and a fragment's
  targets; every schema-1 and schema-2 fixture reads as before. `cross_check_kernel` checks a sampled `Texture2D<T>` by
  slot, dimension, sample class and result width, a storage or write-only texture by slot, access, result type and exact
  format, a sampler by slot, and the stage against the descriptor's shape; each mismatch names the field.
  `ResourceLayout::texture_v1` carries the texture layout, the descriptor coherence check compares a format's channel
  count with the result width, and cargo-gust's `fill` learns the layout for `export_unchecked`. X-S2 ended A, so the
  helper's facts are the D17 witness and no CLI-JSON gate is built. Tamper tests (stage, target, access, format, sampler
  slot, result width) run over six schema-3 fixtures that are byte copies of the helper's output. mx.t1's storage
  stand-in for textures in descriptors stays until mx.t3, which also teaches cargo-gust's record reader and the artifact
  writer the texture kinds. Opus merge after fixes: one must-fix (a public doc linking a private item, which
  check-release R5 refuses), three should-fixes taken, the fourth owned by mx.t3. Tests: gust lib 292, reflection 24,
  cargo-gust 210. Main: 24 of 24 gates green on `3bea3a3` (2026-11-04 16:51 to 17:40Z, RTX 5090).
- MX mx.c (`db21129`, fix round `b51e378`, post-merge fix `de4a641`, merge `c349a68`; D63, MX plan §5.1 to §5.4): the
  shape classifier and the pin. `validate/classify.rs` sorts each kernel into `grid` or `pixel` by §5.1's conservative
  syntactic rules; anything the rules do not recognise is `grid`-only with the span named, and the map generator's and
  `par_for!`'s kernels are `grid`-only by the same rules (a test each). The kernel attribute takes
  `shape = grid | pixel` (default `grid`, at most once; `shape = cpu` is refused with the `GUST_PROFILE=cpu` hint), and
  a pin outside the compatible set is an error at the pin with a note at the excluding construct. Codes GUST-E0721 to
  E0730 (E0729 replaces the profile refusal's borrowed E0811; E0730, a pinned shape not available yet, holds `pixel`
  until mx.p1a), each in DIAGNOSTICS; the E0707 message names `shape`. The descriptor gains `compatible_shapes`, which
  nothing reads at run time yet. An explicit `workgroup_size` makes a kernel `grid`-only (§5.1), so today's difftest and
  example corpus is `grid`-only; mx.p1c must generate pixel-eligible variants. 19 `shape-*` ui fixtures pin every
  reachable reason (check-ui pin 78). Opus merge after fixes: one must-fix (the missing ui reasons), two should-fixes
  taken, the third kept by ruling (the `workgroup_size` rule). Tests: gust-macros 414, gust lib 292. Main: 24 of 24
  gates green on `c349a68` (2026-11-04 17:42 to 18:34Z, RTX 5090).
- MR mr.t2 (`470530d`, fix round `a835c95`, merge `f6c12e9`; D72, D109, MR plan §2.4): the toolchain wiring.
  `gust::toolchain` is now a module of `gust` (under `slang-runtime`), and `gust::slang` and `gust::reflect` find
  `slangc` and the helper through it; the guarded checkout fallback replaces the `CARGO_MANIFEST_DIR` one. cargo-gust's
  `slang`, `toolchain`, `tools` and `doctor` use the same rules (one PATH rule, no relative entries), `SLANG_VERSION` is
  `toolchain::SLANG_PIN`, and `doctor` prints the `gust-compute` version and the install line. Every helper and `slangc`
  launch in `gust` and cargo-gust goes through the one std-only ETXTBSY retry (5 tries, 10 to 80 ms). A
  `slangc -version` that differs from the pin is the typed `slang::Error::SlangVersionMismatch` naming both; a bad
  `GUST_SLANG_HOME`, `GUST_SLANG_REFLECT` or version probe is `slang::Error::Toolchain`; `slang::Error` and
  `toolchain::VersionError` are `#[non_exhaustive]`. `toolchain::require` refuses helper schemas 1 and 2. xtask exports
  `GUST_SLANG_REFLECT` to its cargo children when the repository helper exists, and `PinRule`, the CI `gpu-software` pin
  step, VALIDATION and the slang-language skill read the pin from `crates/gust/src/toolchain.rs`. The managed helper
  under the cache root is now used whenever the cache root is nameable, not only beside a managed `slangc` (cargo-gust
  still checks its schema and its tag against the located `slangc`). `cargo gust doctor`'s binary-path lines are
  byte-identical before and after. Opus merge after fixes: one must-fix (the CI pin step would have read an empty
  version), five should-fixes taken. Tests: gust lib 297, cargo-gust 213, xtask 505, Slangc 1525. Main: 24 of 24 gates
  green on `f6c12e9` (2026-11-04 20:26 to 21:25Z, RTX 5090).
- MX mx.t2 (`2435a49`, fix round `873d0bf`, merge `db28395`; D64, D90, D91, D120, MX plan §3.4): textures in gust-wgpu.
  `GpuTexture2d<F>` and `GpuSampler`, with `create_texture_2d`, `write_texture`, `read_texture` (native) and
  `read_texture_async`, and `create_sampler`; mx.t1's nine formats map to `wgpu::TextureFormat` through wgpu's
  `block_copy_size` and `sample_type`, and readback strips the 256-byte row padding. Texture, storage-texture and
  sampler bind-group entries come in both layout variants: with `float32-filterable` an `f32` sampled texture is
  filterable and takes a filtering sampler; without it the texture is unfilterable and a linear sampler is
  `Error::TextureFilter`. A wide write-only format is always bound write-only, and read-write is only for the r32
  formats (D120). `DeviceOptions` gains `features: FeaturesPolicy` (`Adapter` on native, as D90 has it for limits;
  `Default` on `wasm32` and in `HeadlessDevice::new`). `check_kernel_limits` covers sampled and storage textures,
  samplers and the 2D dimension of the opened device, and a sampled texture whose format's channel count differs from
  the declared result is refused on the untyped path too. New errors `TextureUse`, `TextureFormat`, `TextureFilter`,
  `TextureSize` and `SamplerOptions`; a texture larger than `max_buffer_size` reads back as `DeviceLimit`. The staged
  graph refuses texture kernels, and each texture carries a 4-byte identity buffer for the aliasing check until mx.p1b.
  The generated host takes `float32_filterable` when a kernel samples. Tests: 31 in `tests/textures.rs` (the nine
  formats round-trip bit-exactly at width 67, nearest and linear sampling within §3.5's bound, read-write r32 and
  write-only kernels from hand-built descriptors, limits, aliasing), which CI's `gpu-software` (lavapipe) also runs; Gpu
  pin 333/32. `#[gpu]` texture kernels arrive with mx.t3. Opus merge after fixes: one must-fix (a separate features knob
  broke D90), four should-fixes taken, the identity buffer deferred to mx.p1b. Main: 23 of 24 gates green on `db28395`
  (2026-11-04 22:00 to 22:51Z, RTX 5090); the Gpu step hit the known gust-algo STATUS_ACCESS_VIOLATION (the third time
  at a merge) and passed alone at 22:52 to 22:57Z (pin 333/32, gust-algo 49).
- MX mx.t3 (`2b6c6b4`, fix round `7f615a7`, merge `c234b67`; D62, D64, D91, D120, MX plan §3.1 to §3.3): textures in the
  macro. A `#[gpu]` kernel takes `Texture2D<T>`, `StorageTexture2D<F>` (the r32 formats), `WriteTexture2D<F>` and
  `Sampler` parameters, with `load`, `store`, `sample`, `width` and `height` under the coordinate rules of §3.1; the
  emitter declares them with `[format(..)]` where D91 and D120 need it, write-only textures as `WTexture2D`, and D62's
  format table is checked per shape. Descriptors carry mx.t0b's `texture_v1` in place of mx.t1's storage stand-in, so
  D17 compares real texture facts: it passes on the eight kernels of the new fixture `tests/fixtures/textures` (all nine
  write formats; a tenth golden SPIR-V set under `spirv-val`). The artifact writer and cargo-gust's record reader know
  the texture and sampler kinds (a writer golden `texture.kernel.json` that cargo-gust parses). The classifier keeps
  storage textures out of `pixel`. Codes GUST-E0731 to E0736 (a type outside the dialect, a wrong coordinate or arity,
  `sample` without a sampler, `sample` on integer texels, a method the texture lacks, a texture or sampler used as a
  value), each in DIAGNOSTICS; E0732 and E0734 are pinned by unit tests only, since rustc adds its own error. Six ui
  fixtures (check-ui pin 84). The macro-generated CPU twin runs in `crates/gust/tests/textures_twin.rs` (storage load
  and store, a write-only store, nearest and linear samples, against hand-worked values). Opus merge after fixes: one
  must-fix (`(t).width()` passed validation and emitted invalid Slang), five should-fixes and the nits taken. Tests:
  gust-macros 428, gust lib 292, cargo-gust 213. GPU runs of `#[gpu]` texture kernels are mx.t4's. Main: 24 of 24 gates
  green on `c234b67` (2026-11-04 22:59 to 23:47Z, RTX 5090).
- MX mx.t4 (`fbc43f0`, fix round `300bfbc`, merge `fbe52e5`; D52, D62, D64, D91, MX plan §3.5, §6): texture evidence,
  the first GPU runs of `#[gpu]` texture kernels. `crates/gust-wgpu/tests/textures.rs` (39 tests): `load` and `store`
  against the twin, bit-exact on all nine formats and in place on the three r32 formats; the fixture kernels against
  host loops, `shift` included (made race-free in the fix round: it read a texel its neighbour wrote, against SEMANTICS
  §5); a twin out-of-range `store` panics; binding one texture twice is `cpu::Error::Aliased` on the twin and
  `Error::AliasedBinding` on the GPU (not `Borrowed`: the alias is found before any borrow); nearest sampling exact away
  from an edge, and linear sampling and `blur`/`gather` within §3.5's bound against the twin and an f64 host reference
  (worst 0.865 of the bound clamp, 0.977 repeat). The nearest band was probed at 2^-20, 2^-12, 2^-9, 2^-8 and 2^-7 texel
  from an edge: on the RTX 5090 the GPU picked the neighbour only at 2^-20 (6 of 42 clamp, 6 of 60 repeat samples), so
  the test's 1/128 band is a tolerance, not a measurement, and widens §3.5's "within 1 ulp" for nearest sampling. New
  example `examples/texture-threshold` (storage texture in, a buffer and a write-only texture out; twin test,
  check-examples, `EXPECTED_SPIRV`); a `tests/cpu-target` texture kernel whose output line xtask now requires. Ledger
  rows KM-12 to KM-14 (guard 11 to 14), pinned on the RTX 5090 only; KM-13 asserts the `TextureFilter` refusal on an
  adapter without `float32-filterable`. Lavapipe (gpu-software with the nightly list, runs 41955449332 on `fbc43f0` and
  41965659661 on `300bfbc`): textures 39 passed, the ledger passed, and KM-13 printed D52's NOTE on llvmpipe (observed
  `0x40753f7c`, no software pin). `export-artifacts --compare` lists the four new `threshold__mark` exports (80 to 84),
  with no existing hash changed. Gpu pin 341/32. Opus merge after fixes: two must-fixes (VALIDATION said `shift` ran on
  the twin when it ran nowhere; KM-14 called the 1/128 band measured) and four should-fixes taken. In the fix round's
  check-fast, the gust-wgpu `textures` binary died once with STATUS_ACCESS_VIOLATION and passed on rerun: the first
  sighting outside gust-algo (see the m7.av follow-ups). Main: 24 of 24 gates green on `fbe52e5` (2026-11-05 04:08 to
  04:59Z, RTX 5090).
- MX mx.p1a (`5dfa505`, fix round `a523511`, merge `6bb4dff`; D61 to D63, D93, D120, D127, MX plan §4.1, §4.2, §4.6):
  the `pixel` profile in the macro. `crates/gust-macros/src/profile/pixel.rs` emits the fragment entry: each output is a
  storage write at the element's own index (D120), and the element is `y * 8192 + x` (D127, Option S).
  `gust::PIXEL_ROW_WIDTH` and `gust::PIXEL_MAX_ELEMENTS` sit beside `Shape` in `crates/gust/src/descriptor.rs`, and a
  twin test checks that every fixture kernel's Slang carries the width. Until mx.p1b, gust-wgpu refuses a kernel whose
  shape is not `grid` with `Error::ShapeUnsupported` before any pipeline is created
  (`crates/gust-wgpu/tests/shape_refusal.rs`), so pixel kernels run on the CPU twin (`crates/gust/tests/pixel_twin.rs`)
  and the `cpu` target only; a `tests/cpu-target` pixel kernel prints a line xtask now requires (`pixel_shade::shade`,
  1000 elements, max ULP 0). No new diagnostic code; E0730 is retired (two UI cases removed, `shape-pixel-ok` added;
  check-ui pin 83). The kill rule held: `slang/mod.rs` and `validate/mod.rs` have no changed line, the grid goldens are
  unchanged, and `export-artifacts --compare` on the lane's base listed all 80 exports equal. One doc-only edit outside
  the brief's files: the `is_pixel_output` comment in `crates/gust/src/reflect/mod.rs` now says the function is dead for
  MX until Breeze, because the never-written attachment is a host object the shader does not name. Opus merge after
  fixes: no must-fix; three should-fixes taken (the constants and their twin test, a typed refusal in place of a panic,
  extra gates); two nits deferred to mx.p1b. Gpu pin 343/33. Main: 24 of 24 gates green on `a3a8362`, the merge of
  mx.p1a and m7.av2 (2026-11-05 05:39 to 06:42Z, RTX 5090).
- M7 follow-up m7.av, m7.av2 (probe in the work area; wip `84808e8`, merge `a3a8362`): the gust-algo
  STATUS_ACCESS_VIOLATION. Probe m7.av: whole-binary runs with default threads crashed 3 times in 14 (alone 1 in 5,
  beside a second GPU process 1 in 5, with a helper holding 25.5 GiB of video memory 1 in 4); 98 one-test processes, the
  single-thread runs and the narrowing runs (the 11 heavy tests alone, the last three, the 49 GPU tests alone) had none.
  Every crash came after `gpu_v1_dispatch_counts_follow_the_schedules` finished, with the tie-ladder or
  deepest-schedules test still running, and no Windows event was logged. Slice m7.av2: the gust-algo GPU tests share two
  devices, taken in turns (`crates/gust-algo/src/tests/gpu.rs`), with no assertion changed. Its pre-registered loop had
  0 crashes in 30 whole-binary runs, default threads, no added load. The matched baseline was 1 in 5 (Fisher exact p ~
  0.14), and 3 in 14 over all default-thread conditions (p ~ 0.03); the 95 % upper bound on the per-run rate is 9.5 %.
  Runs also got faster (71 to 107 s, against 94 to 112 s), so timing changed as well and the cause is not established: a
  mitigation in gust-algo only. Four `with_limits` tests still create and drop 5 devices per run, and the loop sampled
  no video-memory peak (the shared devices now outlive the tests). mx.t4 saw the fault once in gust-wgpu's `textures`
  binary. Opus: merge as is. Main: 24 of 24 gates green on `a3a8362`, the merge of mx.p1a and m7.av2 (2026-11-05 05:39
  to 06:42Z, RTX 5090).
- MX mx.p1b (`2eacd00`, fix round `617af97`, merge `61c31f6`; D61, D93, D120, D127, MX plan §4.3 to §4.5): the `pixel`
  runtime in gust-wgpu. `crates/gust-wgpu/src/render.rs` encodes one render pass per call, in batch order: a fresh
  `R8Unorm` attachment 8192 wide and ceil(n / 8192) rows, `Load` and `Discard`, an empty write mask, and at most two
  scissored draws of the committed full-screen vertex module (`src/shapes/fullscreen.wgsl`; the plan's `.slang` copy was
  dropped). Outputs are fragment storage writes at the element's own index. The pipeline cache holds compute or render
  pipelines (`cache.rs`), and the graph's resource identity is now a `Raw` handle, so mx.t2's 4-byte identity buffer per
  texture is gone. Refusals, each before any pipeline is built: `ShapeUnsupported { kernel, shape, reason }` for a y or
  z other than 1 (also in a graph node), an indirect launch, the `dispatch_f32`/`dispatch_u32` family, the generated
  host and an adapter without fragment-stage storage writes; `ShapeIndependentOutput` for an `Independent` output;
  `DeviceLimit` for n over 2^26 (`pixel_max_elements`, decided before the binding sizes) and for
  `max_texture_dimension_2d`. The twin and the `cpu` target refuse the same calls (`cpu::Error::PixelExtent`,
  `PixelIndependentOutput`, the cap). Evidence on the RTX 5090 (`crates/gust-wgpu/tests/pixel.rs`, `shape_refusal.rs`,
  render.rs tests): pixel equals grid equals an independent host replay for u32, i32, f32, `Vec2` and `Vec4` outputs at
  28 sizes each (the squares up to 4097^2, 8192k + 1 and 1 000 003), with 0 differing words; the cap of 2^26 ran, and
  2^26 + 1 is refused end to end on adapter limits. Because robustBufferAccess2 drops out-of-bounds stores on these
  adapters, a stray fragment cannot show up as a wrong word, so a hand-written fragment counts launches with an atomic:
  the count equalled n at 1, 2, 8191 to 8194, 16385, 16386, 57345, 57346, 8192001, 8192002 and 2^26. A pixel call feeds
  a grid call inside one batch and inside a graph; two threads submit pixel batches on one device (a smoke test of the
  queue and the first compile: Option S shares no uniform). The fix round also fixed an mx.p1a macro bug: a module with
  an explicit-`workgroup_size` grid kernel beside a `pixel` kernel failed with E0707, because the emitter parsed sibling
  kernels' options under the pixel profile (`crates/gust-macros/src/slang/mod.rs`; two regression tests; goldens
  unchanged, no `Shape` branch added). Opus merge after fixes: two must-fixes (the cap test had only reached its skip
  branch; the stray-store test could not fail), the should-fixes and nits taken. Gpu pin 377/34. Main: 24 of 24 gates
  green on `61c31f6` (2026-11-05 08:17 to 09:27Z, RTX 5090).
- M7 follow-up m7.av3, m7.av4a to m7.av4c (probes in the work area, no repository change): the access violation is in
  the Vulkan validation layer. Debug builds of wgpu ask for `VK_LAYER_KHRONOS_validation`, and on this machine the
  loader inserts it from Vulkan SDK 1.4.357.0 in every run. A plain-wgpu release-build reproducer (m7.av3: devices
  created and dropped on 8 threads while 8 others dispatch, 27 runs of 90 s) never crashed; a release build loads no
  validation layer. The unchanged gust-wgpu `textures` test binary did: 3 of 25 whole-binary runs (m7.av4a). With a
  vectored exception handler added in a throwaway copy (m7.av4b), both crashes in 40 runs faulted at the same offset of
  `VkLayer_khronos_validation.dll`, a null read in the layer's bundled mimalloc (`_mi_subproc` from `mi_thread_init`, on
  the first allocation of a new `vvl::Queue::ThreadFunc` thread), symbolised with the SDK's own .pdb; no frame of GUST,
  wgpu, naga or the driver was on the stack. With one test thread, 0 of 25 runs crashed. With the layer disabled for the
  test process (`VK_LOADER_LAYERS_DISABLE=VK_LAYER_KHRONOS_validation`), 0 of 40 runs crashed (m7.av4c; about 4 % by
  luck at the rate seen). The layer's .pdb records mimalloc v3.3.2; a null dereference in `_mi_subproc` is reported
  fixed in mimalloc 3.4.1 upstream, which is a likely match but was not tested here. The gust-algo crashes had no stack,
  so their cause is presumed the same, not shown. Gates keep validation on.
- MX mx.w (`7d281c4`, fix round `d3066ba`, merge `7dc0dc1`; D61, D120, D127, MX plan §11, X-S4): the `pixel` form in the
  browser. `examples/web-vector-add` adds `add_pixel` (`#[kernel(shape = pixel)]`) to the module of its grid kernel and
  runs both forms at n = 1000 (one row, one draw) and n = 8197 (two draws, the second row), each pixel output first
  filled with -1e9. The page prints `GUST_OK` only when the pixel result equals the host reference and the grid result
  bit for bit, and a separate `GUST_FAIL` when no fragment wrote the output. In headless Chrome 156.0.8078.74 on the
  RTX 5090 (`nvidia blackwell`) both forms matched at both sizes: X-S4 ends in outcome A, and `pixel` runs in the
  browser. Only this hardware adapter has run it; the software adapter has not. wgpu 30's WebGPU backend reports every
  downlevel capability, so on WebGPU gust-wgpu cannot refuse a pixel kernel for a missing fragment-stage storage
  capability; such an adapter would fail as a wrong result. The example's manifest is now schema 2 with a `shape` on
  every entry, and the xtask test compares the fixture-shared entries exactly in their schema-2 form. A manual mutation
  (the pixel expectation shifted by one, not committed) made `check-web` print `GUST_FAIL`. Opus merge after fixes: one
  must-fix (a comment said browsers refuse with `ShapeUnsupported`), three should-fixes and the nits taken. Main: 24 of
  24 gates green on `7dc0dc1` (2026-11-05 09:35 to 10:22Z, RTX 5090).
- MX mx.p1c (`a704768`, fix round `5b5f1ac`, merge `eb009af`; D61, D62, D127, D128, MX plan §4.5): the cross-shape
  difftest and the shape benchmark. `cargo xtask check-difftest --shapes grid,pixel` runs every program that the
  classifier accepts a second time as a `pixel` kernel (`tests/difftest/src/shapes.rs`); a refusal E0723 to E0728 files
  the program as grid-only and rebuilds the module once without it. Only `check-full` asks for `pixel`, and a source pin
  in the xtask tests holds that; the default `check-difftest` and `k` are unchanged. Integer and `bool` outputs of the
  two shapes must be equal bit for bit; an `f32` output of each shape is judged against the interpreter's interval, and
  a bit difference is reported as an observation (D128). On the RTX 5090, seeds 1-8: 128 pixel programs, 0 grid-only, 0
  mismatches, and 0 of the 36 `f32` programs differed in a bit. Of the examples' 22 kernels (21 here before mr.b5
  counted again), the classifier accepts 5 and files 17 as grid-only (E0723 4, E0725 3, E0726 2, E0728 8).
  `examples/shape-bench` times X-S1's kernels K1 to K4 and K3L (K3 without `fma`, which the dialect lacks) as grid at
  widths 64, 128 and 256 against pixel; its smoke mode in check-examples asserts that every element was written and is
  finite, and bit equality for the integer kernel, with no time threshold. The smoke found the same bits in all 10
  cells; an earlier K3 form (an unfused multiply-add chain after a division, not kept) differed by up to 4 ulp with
  identical emitted code, which led to D128. The full bench table waits for a quiet GPU (MX close). Opus merge after
  fixes: three must-fixes (the `f32` comparison, the docs, an observed-maximum bound), seven should-fixes and the nits
  taken. Main: 24 of 24 gates green on `eb009af` (2026-11-05 11:47 to 12:43Z, RTX 5090).
- MX mx.x (part 1 `d4a5b38`, fix round `edd91bc`; part 2 `56096dc`, fix round `f5afd6e`; merge `e769077`; MX plan §11):
  the MX docs. Part 1: README (shapes, textures and the `pixel` call), ARCHITECTURE (the stage-profile trait, the
  `pixel` profile and runtime, textures from the type to the bind group, the classifier and the shape pin) and the
  skills rust-gpu-ast-validation, rust-to-slang-lowering, spirv-validation and wgpu-runtime. Part 2: SEMANTICS (the
  `pixel` contract: the element index, the refusals, D128 for `f32`; the texture contract: formats, access, `sample` and
  its bounds) and VALIDATION (the MX check labels, the golden sets, the naga layout gate's 19 of 20 goldens,
  check-full's order), and the MX follow-ups drafted for NEXT_TASKS (filed at the close). Opus merge after fixes on each
  part: one must-fix each (a wrong error variant in a skill; D128 read as universal while two gates still compare `f32`
  bits, now explained), and the should-fixes and nits taken. Docs only; the check-full of the close records below covers
  the merge.
- MX close records (MX plan §11; 2026-11-05). (i) `cargo xtask check-full` passed at `27a461a` (13:14 to 13:46Z,
  RTX 5090, Vulkan, driver 610.88, Slang v2026.20, clean tree): its difftest ran seeds 1 to 8 with `--shapes grid,pixel`
  (128 programs as `pixel`, 0 grid-only, 0 mismatches), and the run covered check-precompiled E1 to E8, check-artifacts,
  check-release and check-web (`GUST_OK nvidia blackwell`, grid and pixel at 1000 and 8197 elements). The run before it,
  at `e769077`, failed in the textures binary with the validation layer's access violation under concurrency
  (NEXT_TASKS, m7.av); `verify --mode gpu`, check-cpu-target and `check-feature reflection` passed there (12:49 to
  12:58Z). (ii) Gpu (software: llvmpipe, LLVM 20.1.2, Mesa 25.2.8; shapes grid, pixel): gpu-software run 42061990249,
  the extended list, on `6d7e89a`: the Gpu suite with the `pixel` and texture tests, check-examples (texture-threshold,
  the shape-bench smoke) and the ledger rows KM-12 to KM-14. On this `Cpu` adapter the identity tests skip sizes above
  1000003 and the 2^26 cap test dispatches nothing (VALIDATION). Corrected at the MX close: this record first cited run
  42033705296, a pull-request-list run, as the extended suite. Records (i) verify-gpu, (iii) and (vi) ran on `e769077`,
  which differs from `27a461a` only in tests/difftest. (iii) The shape benchmark in a quiet window (14:19 to 14:31Z on
  `27a461a`, release, 5 runs of 20 timed dispatches): in render-pass time (GPU timestamps of the pass, not the whole
  call), `pixel` takes 0.7 to 2 times the best `grid` width for the memory-bound K1, K2 and K4, 6.5 to 11 times for K3
  at 1024 and above and 8.5 to 21 times for K3L; all 25 cells had the same bits in both shapes; two cells varied widely
  between runs (K1 at 4096, 47 %; K2 at 8192, 77 %). This is X-S1's result on the RTX 5090, so `pixel` is not a speed
  path for ALU-bound kernels on this GPU; the table is in the work area (plans/shapes/probe/bench). The 890M row is
  owner-run only. (iv) In the same window, m7.av's dense64 timing: 13.1 ms warm at 4194304 elements; after an idle gap
  of 100 ms to 1 s about 15 ms (one 1 s row 37 ms), and after 3 s 68 ms whether the CPU slept or spun, with the GPU back
  at P8 and the PCIe link down-trained. So the slow call follows the GPU's idle state, not the CPU or GUST (the first
  row of that table, with no gap, also read 68 ms, unexplained; NEXT_TASKS, m7.av follow-ups). The sanity check and its
  fixes followed (D129, mx.z).
- MR mr.b1 (`7ad4aec`, fix round `0c57b76`, merge `440892b`; MR plan S2): `#[non_exhaustive]` on `gust::reflect::Error`
  and `gust_wgpu::Error` (`gust::slang::Error` had it since mr.t2), and a doc comment on every variant of the three,
  checked against the sites that return it. The dead `gust_wgpu::Error::Slang` is removed: nothing constructed it, and a
  run-time compile failure arrives as `Error::Reflection` (whose doc now names its three sources: the run-time compile,
  the descriptor cross-check and precompiled-artifact verification). No workspace `match` needed a new arm; with doc
  lines, the attribute and whitespace stripped, the three files are token-identical to their base apart from the removed
  variant. Variant-level `#[non_exhaustive]` on struct variants is left for mr.b2 or later (gust-algo builds
  `DeviceLimit`). Opus merge after fixes: one must-fix (the `Slang` doc described a path that does not exist), six
  should-fixes and the nits taken. Main: 24 of 24 gates green on `440892b` (2026-11-05 14:48 to 15:43Z, RTX 5090).
- MR mr.b2 (`3c0f22a`, fix round `633dfb2`, R5 text `81cb9ad`, merge `16d62b3`; MR plan §2.3, S3): the doc sweep and the
  support surface. `gust` and `gust-wgpu` carry `#![warn(missing_docs)]`, and every public item is documented (143 in
  gust, 135 in gust-wgpu). The support surface of §2.3 is `#[doc(hidden)]` and named in each crate root (`profile`,
  `spirv`, `slang::probe`, `TargetProbe`, `render_wgpu_source` and the macro's support items); each crate root has a
  stability paragraph with one wording for the support surface (no stability promise; a patch release may change it).
  The macro gives its generated `DESCRIPTOR` and `MODULE_DESCRIPTOR` a doc comment, so a user crate with
  `#![deny(missing_docs)]` compiles over `#[gpu]` modules and functions: check-ui fixtures `missing-docs-mod-ok`,
  `missing-docs-fn-ok` (cpu profile) and `missing-docs-fn-dev-ok` (dev profile, with `gust-wgpu`, which covers the
  generated map functions); without the generated docs all three fail (13 errors, a local negative run). check-release's
  R5 keeps its check with `KNOWN_DOC_DEBT` empty, so new rustdoc debt fails it. Opus merge after fixes: no must-fix,
  eight should-fixes (doc accuracy, the generated items, a dev-profile fixture) and the nits taken. Main: 24 of 24 gates
  green on `16d62b3` (2026-11-05 15:47 to 16:51Z, RTX 5090).
- MX mx.z (`6ef61cc`, fix round `fdcbddd`, merge `a586386`; D129): the MX close fixes. VALIDATION rows for
  `tests/pixel.rs`, `tests/shape_refusal.rs` and the `render.rs` fragment-count test, each with what a `Cpu` (software)
  adapter skips; NEXT_TASKS items the close records settled are closed, and new items filed (no typed refusal in a
  browser for missing fragment storage writes, which only a compatibility-mode device could lack; D92's 8-bit filter
  weights against Vulkan's guaranteed 4 `subTexelPrecisionBits`; the 890M run as an owner item); gpu-software runs
  `check-difftest --seeds 1-2 --shapes grid,pixel` on both lists (`if: !cancelled()`; 25 s on lavapipe, 32 programs as
  `pixel`, 0 mismatches), with the xtask pin renamed to `only_full_and_one_gpu_software_step_ask_for_pixel`; README
  Stability and CHANGELOG state the evidence of `pixel` and textures. Opus merge after fixes: no must-fix, four
  should-fixes and the nits taken. Main: 25 of 25 gates green on `4467dc4` (2026-11-05 18:13 to 19:15Z, RTX 5090).
- MR mr.b3 (`30628bc`, fix round `7b5efa9`, merge `4467dc4`; D129, close ruling 6): the pre-publish API items of the MX
  sanity check. A `pixel` call creates its attachment inside an out-of-memory error scope, as `create_texture_2d` does,
  so running out of memory there is `Error::OutOfMemory` with the label `GUST pixel attachment` and its size, not a wgpu
  panic (the scope's tail is `device::finish_popped_scope`, shared with the other allocations); the texture view and the
  bind group stay outside it, since neither allocates device memory of the attachment's size. A unit test runs the same
  scope with `ErrorFilter::Validation` over a texture one row taller than `max_texture_dimension_2d` and checks that the
  `Err` names the attachment and that no error reached the uncaptured-error handler; the out-of-memory filter itself is
  not forced. `DeviceOptions` and `SamplerOptions` are `#[non_exhaustive]`, built from `Default` with `with_*` methods
  (`with_backends`, `with_adapter`, `with_limits`, `with_features`; `with_filter`, `with_address`), and `FeaturesPolicy`
  is `#[non_exhaustive]`; the workspace tests and ARCHITECTURE use the builder form. Gpu pin 379/34 (`da62379`: the
  lane's gates had no `verify-gpu`, and lavapipe run 42078500116 caught the missing bump). Opus merge after fixes: no
  must-fix, three should-fixes (the test, the `Poll` text, the `OutOfMemory` doc for textures) and the nits taken but
  one (the view and the bind group, above). Main: 25 of 25 gates green on `4467dc4` (2026-11-05 18:13 to 19:15Z,
  RTX 5090).
- MR mr.b4 (`31eed30`, fix round `35fab2e`, merge `71a184a`; D131): the wasm32 `Job` contract. `WgpuJob::status` on
  `wasm32` reads a flag that `Queue::on_submitted_work_done` sets, registered in `submit_batch` right after
  `queue.submit`; `wait` and `wait_timeout` return the new `Error::WouldBlock` there (the work was submitted and runs;
  the payload names the refusing method). The trait methods and the macro's `dispatch` stay on every target (D69's
  "already gated" was wrong; the builder stopped at it and the coordinator ruled the run-time error); the four blocking
  `HeadlessDevice` helpers are `cfg(not(target_arch = "wasm32"))`. The review found that the generated `map_gpu` and
  `map_gpu_on` waited through `dispatch` and so always failed in the browser: on `wasm32` they now submit and drop the
  job (native expansion unchanged, no golden moved). The web example checks, strictly, `Pending` right after submit,
  `Complete` after the awaited readback, `WouldBlock` from `wait`, `wait_timeout` and the generated `dispatch`, and
  `map_gpu` read back with `to_vec_async`: `check-web` passed, `Gpu (WebGPU, Chrome 156.0.8078.74, nvidia blackwell)`.
  Native behaviour and the Gpu pin (379/34) are unchanged; lavapipe runs 42101881893 and 42110495808 green. Opus merge
  after fixes: one must-fix (`map_gpu` on `wasm32`), five should-fixes and the nits taken; a re-check of the fix round
  approved it with three nits, filed. Main: 25 of 25 gates green on `acdd53f` (2026-11-05 22:08 to 23:18Z, RTX 5090;
  `gpu-verify` passed when rerun alone, 23:20 to 23:26Z, after the known validation-layer access violation in the
  `textures` binary).
- MR mr.n (`b237924`, fix round `614e167`, merge `acdd53f`; D130): the rename to the D48 package names, `gust-compute`,
  `gust-compute-macros` and `gust-compute-wgpu`, with the library names kept. `package =` on 99 dependency lines (87
  `tests/ui` manifests and the cpu-target, dual, precompiled, difftest-template and hello-gust fixtures), every `-p` in
  xtask, its tests and CI, `CRATE_RULES`, the user-facing strings (`cargo tree -e features -i gust-compute`, the
  `gust-compute-macros` and `gust-compute-wgpu` hints), six hand-edited expected lines (the package name in a build
  error), and six lockfiles with names only. check-precompiled E8 failed on the rename: the packaged `kernels` lock
  resolved against crates.io, which had matched the unrelated `gust` crate before and found only the `gust-compute`
  0.0.0 placeholder after; it now patches the two packages onto this checkout through `--config` (no committed path; a
  root it cannot quote is refused; a unit test pins the arguments), with `tests/precompiled/Cargo.lock` unchanged and no
  unused-patch warning. The lane's own run of the main gate list passed 25 of 25 on `b237924`; the fix round ran on the
  merge with mr.b4. Opus merge after fixes: no must-fix, three should-fixes (the VALIDATION E8 and check-arch rows,
  package names in rustdoc and prose, the task files' `-p` lines) and the nits taken. Main: 25 of 25 gates green on
  `acdd53f` (2026-11-05 22:08 to 23:18Z, RTX 5090; `gpu-verify` passed when rerun alone, 23:20 to 23:26Z, after the
  known validation-layer access violation in the `textures` binary).
- MR mr.b5 (`6f7e876`, fix round `e391378`, merge `ce614ca`; D133): the two pre-publish fixes of the Codex confirming
  pass (D132). CPU textures: `CpuDevice::write_texture` and `read_texture` refuse a texture of another device with
  `WrongDevice { parameter: "texture" }`, as gust-compute-wgpu's do, `read_texture` returns `Result<Vec<_>, Error>`, and
  a borrowed texture is `Borrowed { parameter: "texture" }` from both; the CPU error texts say "resource". No caller
  outside the unit tests; binding a foreign texture to a call was already refused. The classifier: the ledger of D133,
  with probes for every `syn` expression, statement and pattern variant, every callee form and the two helper rules it
  relies on, each refused probe asserting its code. Classification is unchanged: the difftest, seeds 1-8 with both
  shapes, still 128 pixel, 0 grid-only, 0 mismatches; the examples' 22 kernels give 5 pixel-compatible and 17 grid-only
  with the same codes and none `Unrecognised` (a temporary probe test, deleted; the MX record's 21 and 4 missed one
  pixel-compatible kernel). Opus merge after fixes: one must-fix (free-function callees were outside the ledger), four
  should-fixes and the nits taken; a re-check of the fix round approved it with four nits, filed. Main: 25 of 25 gates
  green on `ce614ca` (2026-11-05 23:37Z to 2026-11-06 00:40Z, RTX 5090; `check-fast` passed when rerun alone, 00:41 to
  00:48Z, after the known validation-layer access violation in the `textures` binary).
- MR mr.p, the doc pass (`48c6526`, fix round `4737b0e`, re-check nits `f94c054`, merge `4c5bff9`; D134): the
  pre-publish documentation of D132 and the release checklist against the tree. The linear-filtering bound's assumption
  (D134) is stated once, in the same words, in README, SEMANTICS section 4, CHANGELOG's known limits and
  `gust::cpu::texture`. `HeadlessDevice::new`, `DeviceOptions::default` and `default_device` each name the other and the
  three limits that differ. The mr.b4 follow-ups: `WouldBlock`'s Display and docs say any submitted work will run and
  list `dispatch_extent`; the generated `map_gpu` and `map_gpu_on` docs say that on `wasm32` they return before the work
  finishes. RELEASE.md: step 1 uses `cargo xtask doctor` (a checkout has no installed cargo-gust) and states what it and
  the full check-release need (the pin's `slangc` first on `PATH`; the helper through `GUST_SLANG_REFLECT` or built into
  `target/slang-reflect`, which needs `SLANG_SDK` or `VULKAN_SDK` and a C++ compiler); step 5 sets no environment
  variable (the bridge of D109 finds the managed toolchain) and is the first run of that path, since R7 sets
  `GUST_SLANG_REFLECT`; README's setup text and `slang locate` follow. No behaviour change but the Display text, which
  no test pins; lavapipe runs 42133430222 and 42137303659 green. Opus merge after fixes: one must-fix (SEMANTICS still
  credited the 8-bit precision to WebGPU), four should-fixes and the nits taken; the re-check read both specifications
  and approved it with three nits, which the coordinator applied. Main: 25 of 25 gates green on `4c5bff9` (2026-11-06
  00:51 to 01:52Z, RTX 5090).
- MR mr.f, the fixes of the MR sanity check (`934676a`, fix rounds `cffa720` and `8af0647`, merge `1d8610b`; D135).
  CHANGELOG's heading is `## 0.1.0` and README reads as published. Every public enum but the closed sets is
  `#[non_exhaustive]` (twelve enums gained it: `AdapterChoice`, `LimitsPolicy`,
  `reflect::{Stage, ReflectedResourceKind, ReflectedTypeKind}`, `slang::Target`,
  `abi::{ScalarKind, TypeLayoutKind, TextureAccess, ShaderLayoutRules}`, `artifact::Format`, `JobStatus`); the macro's
  generated code only constructs them, and its one pattern is a `matches!`. Fallback arms in cargo-gust (an error where
  data flows in, `unreachable!` behind the `=0.1.0` pins) and gust-compute-wgpu (`padding_free` false, an unknown result
  shape refused, an in-memory cache key variant); `Format::ALL` and `ScalarKind::ALL` with tests in gust-compute and
  cargo-gust restore the completeness check the attribute removed. `cargo gust doctor`'s PATH warning names
  `cargo xtask` only as a tool of a GUST checkout. The 19 rustdoc links to native-only items resolve on both targets (an
  `_async` sibling, or a `cfg_attr` doc pair). Drift: README's environment-variable and examples lines, VALIDATION's
  SPIR-V line, SEMANTICS' browser refusal (expected, not observed) and `-p gust-compute`, the reflection recovery text
  (`cargo gust slang build-helper`), and old package names in rustdoc, log text and the generated-host header. Gates: 16
  local gates green on both rounds (including the wasm32 and native docs.rs-shaped builds at 0 gust-compute-wgpu
  warnings and MSRV); lavapipe runs 42157740335, 42164364077 and 42168641836 green. Opus merge, no must-fix; the
  should-fix (the doctor line) and seven nits taken, the eighth (an empty `[lints]` in gust-macros) filed, since a guard
  test bars it; the re-check: merge, its should-fix (`texture::Format::ALL` becomes a slice, so a new format changes no
  public type) and two wording nits taken in round 2. Main: 25 gate steps green on `1d8610b` (2026-11-06 05:44 to
  06:46Z, RTX 5090, no rerun).
- MR probe mr.e (no repository edits; D135): the first-user path and the docs.rs build rehearsed from the packaged
  crates at `4a4e8e1`. The README's crates.io blocks with fresh resolution (wgpu 30.0.1), no Slang variable and no
  `slangc` on `PATH`: `cargo gust slang install`, `build-helper`, `cargo run --features gust-dev`, `cargo gust build`,
  the release build and run and `cargo gust doctor`, all rc 0 on the RTX 5090 (the recipe prints no adapter name;
  filed). The managed cache went to `~/.cargo/gust` and was removed afterwards. docs.rs-shaped nightly builds
  (`DOCS_RS=1`, the metadata features, `--cfg docsrs`, offline): the three libraries on linux-gnu with 0 warnings;
  gust-compute-wgpu on `wasm32-unknown-unknown` with 19 unresolved-link warnings (fixed in mr.f); D68 does not fire; no
  source reads `docsrs`.
- M7 README map table, published run (replaces m7.a2's provisional smoke table). Two runs of the out-of-repository probe
  `plans/m7/probe/a2`, built against `ea258f9` in a detached worktree, in a quiet window (2026-11-04 13:48 to 13:50Z,
  55 s each, RTX 5090, Vulkan; 3 warm-up and 11 timed rounds, 5 at 4.2e6). Map over host slices is 0.61 to 0.93 of a
  hand-written dispatch; the resident chain is 1.3 to 2.9 times faster than host slices; a cheap function never beats
  the CPU up to 4.2e6; 64 multiply-adds win from 1e4 to 1e6 and 256 from 6.6e4 to 4.2e6. The 64-multiply-add cell at
  4.2e6 takes three to four times linear scaling from 1e6 in both runs and the smoke run (70.0 and 50.9 ms), so it is
  not faster there; unexplained, in NEXT_TASKS. The probe's header still prints the smoke run's base and "shared
  machine" lines; the README states the true conditions.
- M7 m7.x (the close-out, plan §11; three lanes). m7.x1 (`097c75f`, fix round `e61d237`, merge `3ebd368`): a
  feature area `dispatch` (the `par_for!` and multi-dimensional dispatch tests of gust-macros, gust and gust-wgpu,
  one counted call per filter so a filter that matches nothing fails); `map` also runs m7.c's tests; `check-changed`
  routes the gust-algo, map, dispatch and workgroup paths to their areas, and a changed fixture no rule claims keeps
  the `macro` suite; `check-artifacts` exports and `spirv-val`s the M7 goldens (map, grid, workgroup, par_for, reduce,
  scan, compact: 66 SPIR-V files) beside vectors and uniforms, splitting multi-kernel goldens at their marker lines
  (the earlier sets' bytes unchanged); `check-cpu-target` requires the `par_for!` line once; E0709 says GUST defines
  no CPU strategy for barrier kernels (D118). m7.x2 (`88abaeb`, rounds `eaa5647` and `66b682a`, merge `1e648b7`):
  README (the stale lockstep text, the check-feature table, the Current subset for M6 and M7), VALIDATION (command
  rows, the Cpu tier, the M7 runtime tests, the gust-algo Gpu step, the M7 golden sets) and REPO_STRUCTURE (cargo-gust
  and gust-algo, "publishable"). m7.x3 (`4811714`, round `b7b8bdd`, `f0551f3`, merge `07b851d`): a
  SEMANTICS map section and the M7 entries of "What is proven" (compaction's count and indices measured, as they run
  v1), ARCHITECTURE for map, the generator, `par_for!`, `GpuVec` and the pool, `cpu::parallel` and gust-algo,
  NEXT_TASKS (stale items, storage barriers and the decoupled look-back), three skills, and gust-algo's variant docs
  without "provisional" (D121). Opus merge after fixes on each; every must-fix taken. Main: 23 of 23 gates green on
  `1e648b7` (m7.x1 and m7.x2; 2026-11-04 13:01 to 13:41Z), and on the m7.x3 merge (docs and doc comments only) fmt,
  gust-algo lib and doc tests, docs-check, lint and clippy.
- M7 m7.c (`60e5aa3`, fix round `7f1b37f`, measured doc `3499303`, merge `88ac459`; D119): parallel CPU
  execution for generator-stamped map kernels. Under the `cpu` target the map generator emits a chunk body that
  `gust::cpu::parallel::run_map_chunked` runs over disjoint output chunks with `std::thread::scope` (safe Rust, std
  only); reads see the whole input, the only write is the invocation's own index, and the lowest failing index is
  re-raised. Threads: `GUST_CPU_THREADS`, else the machine's parallelism, bounded by
  `max(1, n / ELEMENTS_PER_THREAD)` with the factor 2^18 (one on wasm32); a bad value or a failed spawn is a
  `cpu::Error`. User kernels, `par_for!` and the test twin stay sequential, and under `cpu` `map_on` is concrete over
  `&CpuDevice`. Measured in a quiet window (2026-11-04 10:42 to 10:47Z, 24 logical cores, release): the k = 64
  polynomial 16.1x at 1e8 and 11.7x at 1e7 over one thread, vector-add 1.84x at 1e8; every result bit-exact with one
  thread. The first run's vector-add cell at 2^17 read 0.85 with one thread on both sides (the same code path), so
  the pre-registered re-run of the vector-add cells (21 runs) decided: 0.95 to 1.02 from 2^16 to 1e6, inside D119's
  10 %. Opus merge after fixes, no must-fix; five should-fixes and three nits taken. Main: 22 of 23 gates green on
  `88ac459` (2026-11-04 10:54 to 11:33Z); the Gpu suite step died with the gust-algo STATUS_ACCESS_VIOLATION a second
  time (NEXT_TASKS), while gpu-verify in the same run passed the same tests (297 pinned, gust-algo 49), and gust-algo's
  tests alone passed three times after (one thread, then default threads twice).
- MX X-S3 (spike, D120; MX plan §1a): the pixel output model ended in outcome B on both adapters. Grid, render
  targets with `LoadOp::Load` and two copies, and fragment storage writes gave bit-identical outputs on the RTX 5090
  and the Radeon 890M; the storage-write call took 0.12 to 0.76 of the render-target call on the 5090 and 0.45 to 0.81
  on the 890M (the copies are the difference). mx.p1b therefore writes pixel outputs as storage, with no transient
  textures. The validation cases came out as expected (a wider `read_write` format is refused, the layout variants
  hold, an overwritten uniform shows only its last value). Quiet window 2026-11-04 10:28 to 10:30Z. Hand-written WGSL
  in a scratch crate in the work area; nothing in the repository changed.
- M7 m7.r4, the Radeon 890M half (D121; plan §5.5): v0 against v1 on the integrated Radeon 890M (Vulkan,
  `AdapterChoice::LowPower`), 3 interleaved runs of 200 repetitions at 1e6, 1e7 and 1e8, release build of the m7.r4
  harness on `6d64fec` in a throwaway worktree. v1 was faster everywhere: the median over runs of v0 / v1 was 1.20
  to 1.26, 1.13 to 1.17 and 1.01 to 1.03 for the nine reductions at the three sizes (worst single run 1.003,
  `max_f32` at 1e8) and 9.8 to 67 for the two scans; every scan total matched the host sum for both variants. The
  reductions at 1e8 are memory-bound on shared system memory, so the brief's 10 % margin is not met there; D121 keeps
  v1 for all six operations. Quiet window 2026-11-04 10:30 to 10:42Z. The variant docs drop "provisional" in m7.x.
- M6 close (D86, 2026-11-02): Fable and Opus in the Codex slot (owner decision; Codex quota out until
  2026-11-05T06:32, then a confirming pass) both said "proceed with fixes" (plans: sanity-fable, sanity-opus,
  close-rulings). No delivery gap; the gaps were in the record, plus the older literal-local typing bug (m6.z2).
  `gpu-verify` re-run green on `b5b87e3` at 20:35Z (216 passed over 25 lines).
- M6 m6.z1 (`cd707b7`, merge `c8799b3`): the record fixes. Descriptor names (README, this file's m6.k entry), no M6
  GPU case executes SPIR-V (VALIDATION, ARCHITECTURE, DIFFTEST), the two meanings of the default limits
  (ARCHITECTURE, D84), NEXT_TASKS follow-ups (shader-slang/slang#14198, SPIR-V execution, a naga layout gate,
  encase/bytemuck oracles, the crate path before m7.p), the nightly `gpu-software` difftest on seeds 1 to 72
  (seeds 1 to 8 took 45.5 s of `difftest-run` on the runner), and decision rows D78 to D86. docs-check and lint.
- M6 m6.x (`0d5fc4c`, fix round `1b878d9`, merge `8f069fb`): M6 wiring. `check-feature vectors` and `uniforms`;
  `vectors`, `uniforms` and `map` in `FEATURE_AREAS` with a test that reads the real accepted set; the golden
  modules (products, vectors, uniforms) are compiled and spirv-val'd by `check-artifacts`, the Spirv suite and
  `check-full`; every SPIR-V check prints an informational `OpCopyLogical` count (0 in all 16 modules); a test
  pins the matrix-layout flag in the two shared slangc command builders; `vector_ops::blend` in tests/cpu-target
  is a required `matches` line; README, ARCHITECTURE, VALIDATION and three skills updated, stale uniform text
  and the typed-call `on_unimplemented` label corrected. Opus merge after one fix round.
- M6 m6.d (`b5e8744`, fix round `e02be45`, merge `f452a37`): vectors and matrices in the difftest space
  (`DIFFTEST_FORMAT` 6). Each seed writes 10 float programs (format 5's, byte for byte) and 6 vector programs;
  dot, `m * v` and `m * m` are left-to-right chains under the existing bound; a `Mat2` needs a direct f32 input
  read. Seeds 1 to 8: 128 of 128 on the RTX 5090 and on `--cpu-only`, 0 mismatches; they write 34 of the 72
  aggregate forms (the 38 others are listed in DIFFTEST). Seeds 1 to 64 on the GPU: 1024 of 1024, 0 mismatches,
  71 forms written. A CPU test proves the generator writes every form within 72 seeds. With the float intervals
  narrowed to the reference point the GPU batch fails (561 of 8589 f32 elements differ), so the comparison has
  load on this device. Opus merge after one fix round.
- M6 close gates: 27 steps on main at `f452a37` (19:32 to 20:12Z, RTX 5090, driver 610.88,
  Slang v2026.20). 26 are green, including `check-full` (rc 0), the 8-seed difftest and `check-feature
  vectors|uniforms`. `gpu-verify` failed once in `device_options::enumerate_lists_the_vulkan_adapters` (the
  Vulkan adapter list came back empty); the test passed inside `check-full` of the same run and in 20 of 20
  reruns alone (NEXT_TASKS, M7 follow-ups). Pin 216/25 unchanged.
- M6 m6.dv (`1d5662c`, fix round `f7498c4`, merge `94baab5`): D74's cure (D77). Every `/` and `%` whose divisor is
  not a literal lowers to `__gust_div`/`__gust_rem` (crates/gust-macros/src/slang/div_table.rs: 19 division and
  3 scalar remainder overloads with `_assign` forms), emitted once per module that uses them; literal divisors
  stay plain, and E0317 now sees a literal zero through parentheses, macro groups, `/=` and `%=`. Evidence: the
  D74 reproducer compiles on WGSL and SPIR-V; a 9-shape Slangc table compiles every emitted overload; the GPU
  grid `crates/gust-wgpu/tests/division.rs` checks i32 and u32 `/`, `%`, `/=` and `%=` against the host and the
  KM-01 to KM-03 ledger rows; goldens coretests, mismatch and semantics re-blessed; no committed artifact
  changed. `DIFFTEST_FORMAT` 5 drops `first_iteration_zero_divisor`: seeds 1 to 8 discard 507 (was 512), the
  counts equal format 3's label for label, and `s4_a26` runs again. Opus merge after one fix round; 22 gate
  steps on main at `94baab5` (17:16 to 17:43Z), including the 8-seed difftest on the RTX 5090, pin 216/25.
- M7 m7.a0 (`e9f67f6`, fix round `3ccadca`, merge `bcb4da4`): runtime prerequisites in gust-wgpu.
  `DeviceOptions` (adapter choice and `LimitsPolicy`; `DeviceOptions::default()` asks for the adapter's limits,
  `HeadlessDevice::new()` keeps the WebGPU defaults), `enumerate`, `try_create_typed_buffer` and
  `create_zeroed_buffer` with a `max_buffer_size` pre-check and, on native, an out-of-memory error scope that
  resolves without a device wait (measured; wgpu 30's scopes are per thread); `Error::{OutOfMemory, MixedDevices,
  Extent, DefaultDeviceOpened}`; `BufferPool` size classes with a 1 GiB LRU, zeroed hand-outs cleared and
  logical-length bindings; `GpuVec<T>`, `DeviceHandle`, `default_device`; the `gust::map::MapHost` trait with
  `readback_async` on both targets and the blocking `readback` native only (D69). S7.6: the limits rows hold on
  the RTX 5090 (adapter policy 4 GiB-1, binding 2 GiB-4) and the Radeon 890M (2 GiB, 2 GiB-4), a 1 GiB zeroed
  buffer is created on both, and 64 GiB, `usize::MAX` and `u32::MAX` elements return `DeviceLimit` before any wgpu
  call; the out-of-memory row is not shown on hardware (unit test only), and on lavapipe CI's gpu-software run
  of `8befcf6` passed (214/24), so the adapter policy stays the native default. The raw buffer behind a
  pooled `GpuVec` is the whole size class (documented); sized bindings in generated host code are m7.p's.
  Opus merge after one fix round.
- M6 m6.g2 (`76c998a`, fix round `b71365c`, merge `475e2b1`): GPU evidence for uniforms.
  `crates/gust-wgpu/tests/uniforms.rs` dispatches, from `#[gpu]` modules on the RTX 5090, the `uniforms` golden,
  a scalar, a `Vec4`, a non-symmetric `Mat4` and a nested-struct uniform, one `GpuUniform` bound to two kernels,
  and a `StagedGraph` that calls `write_uniform` between dispatches; each result equals an independent host
  reference and the twin exactly (the inputs are exact in f32, and the reference asserts it). The reflected
  `constantBuffer` sizes equal `size_of` (D17). Opus merge after one fix round. m6.g2 and m7.a0 shared one main
  gate run: 21 steps (the 19 plus wasm32 clippy and `check-web`) at `bcb4da4`, 16:36 to 17:00Z, pin 214/24.
- M6 m6.u2 (`88cc120`, fix round `33ece37`, merge `1b592a1`): uniforms in the macro. A `Uniform<T>` (or the
  `ConstantBuffer<T>` alias) parameter needs a module struct `T` (E0206); a struct reachable from a uniform and a
  storage element is E0207; `Mat2` in a uniform-reachable struct is E0205; a uniform is read one field at a time,
  so a whole-value use, `u.0` and a `mut` uniform parameter are E0321. Uniform-reachable structs get `#[repr(C,
  align(16))]` and Std140V1 const asserts; any gap or tail in their Std140 layout is E0209 (E0208 first where a
  field's own alignment pads it), so the user writes explicit padding fields and no uninitialised byte is uploaded.
  Every generated bound names its `Kind` (`Storage` or `Uniform`), so a buffer where a uniform is expected and the
  reverse are compile errors (E0271, two ui cases), and the per-kernel arity assert counts both kinds; the twin
  builds `::gust::Uniform` from `read_uniform`, so uniform kernels have typed calls and CPU twins (D40's wait
  ends). Evidence: Unit (the macro tests; `uniforms_twin.rs` runs the golden's twin against a hand reference and
  pins `Frame` at 128 bytes, align 16) and Slangc (the `uniforms` golden on WGSL and SPIR-V); GPU dispatch is
  m6.g2. Opus merge after one fix round; 19 gate steps on main at `1b592a1`.
- M5 m5.f1 (`c988328`, fix round `e76f61a`, merge `7dd9c3d`): the M5 sanity-check fixes. The release-profile
  ledger call names its 6 tests (`RELEASE_LEDGER_TESTS`) and must run them all, with 0 failed and 0 ignored,
  in Full and in the new `cargo xtask check-ledger`, which the gpu-software nightly list now calls; it keeps
  `--nocapture`, so the step log shows the detected overflow mode. `cargo xtask test --suite Gpu` enforces
  `GPU_SUITE_PIN` as `verify --mode gpu` does. ci.yml's check-dual, check-cpu-target and check-web steps run
  `--locked`; the Mesa install retries (`Acquire::Retries=5`, timeouts, the install once more after 60 s) with the
  snapshot and the identity assertions unchanged (D52). Evidence: Gpu (RTX 5090) through the 21 close gates and
  `check-full` at `7dd9c3d`. Opus merge after one fix round.
- M6 m6.u1 (`ff6e188`, fix round `82ed0b5`, pin `896571d`, merge `8d88b6d`): uniforms, host side. `gust` gains
  `BindingKind`, the markers `kind::{Storage, Uniform}` and `Resource::Kind` (every implementer names its kind),
  `Call::new` counting storage plus uniform parameters, `CpuUniform<T>` and `cpu::read_uniform`. `gust-wgpu` gains
  `GpuUniform<T>` (`create_uniform`), `BufferBindingType::Uniform` entries, the two uniform launch limits, and
  `StagedGraph::write_uniform`, an encoded copy from a staging buffer, so two updates between two dispatches are
  observed in order (D15, D35); the immediate `HeadlessDevice::write_uniform` is a `Queue::write_buffer`, so every
  dispatch of one later submission sees the last value written. A uniform type must be Std140V1, padding-free and
  match Rust's size and alignment on both the GPU path and the twin, so no uninitialised byte is uploaded; users
  write explicit padding fields. A uniform passed where a buffer is expected becomes a compile error once m6.u2
  names `Kind` in the generated bounds; until then `BindingKind` refuses it at submit. Evidence: typed and graph
  tests on the RTX 5090 dispatch an `f32` uniform and a struct of a `Vec4` and four `f32` through `create_uniform`;
  a lone `Vec4` or `Mat4` uniform reached the GPU only in the raw-wgpu probe (m6.g2 dispatches them);
  `GPU_SUITE_PIN` is 180 passed over 21 lines. Opus merge after one
  fix round; 19 gate steps on main at `8d88b6d`.
- M6 m6.n (`f7a8e4f`, fix round `f88de7a`, pin `f8644ce`, merge `86f728c`): matrix negation. slangc emitted
  `matN(0) - m` for `-m`, which naga refuses on WGSL. In a module the m6.m2 gate marks, unary `-` on a non-literal
  lowers to `__gust_neg(x)` from one data table (`slang/neg_table.rs`, 10 rows): scalars and vectors as `-a`,
  matrices as `a * -1.0`, bit-identical to negation under IEEE (D39 notes where Vulkan or WGSL may differ for a
  zero or a subnormal). `gust::math` gains `Neg` for `IVec2` and `IVec4` (lane by lane, the crate's overflow mode),
  so the products golden holds only code rustc accepts. A new GPU test negates matrices and a vector over signed
  zeros, subnormals and the smallest normal: on the RTX 5090 every lane equals the twin's sign flip, debug and
  release. `GPU_SUITE_PIN` is 160 passed over 21 lines. Ungated goldens are byte-identical. Opus merge after one
  fix round; 19 gate steps on main at `86f728c`.
- M6 m6.g1 (`118037e`, fix round `a064378`, pin `6130183`, merge `5033b22`): GPU evidence for vectors and
  matrices. `gust-wgpu` accepts vector and matrix storage buffers: `buffer_resource_layout` gives StorageV1 for
  scalars and StorageV2 for vectors and matrices, `validate_kernel` refuses a parameter whose layout does not match
  its element type, and `assert_pod_matches_storage_layout` adds a `const fn` padding-free check, so a padded
  hand-written `GpuPod` struct is refused instead of uploading uninitialised bytes (CPU unit tests for each rule).
  `crates/gust-wgpu/tests/vectors.rs` holds seven GPU tests that compare the vector and matrix forms with the CPU
  twin on the RTX 5090, debug and release; `GPU_SUITE_PIN` is 159 passed over 21 result lines. Known limitations
  (SEMANTICS §4): a constant float2x2 or float3x3 `IDENTITY` crashes the runner when its SPIR-V
  is handed to wgpu (exit 139, layer not isolated); no M6 GPU case executes SPIR-V;
  `-m` on a matrix did not build on WGSL until m6.n. Opus merge after one fix round; 19 gate
  steps on main at `5033b22`, including `verify --mode gpu`.
- M6 m6.m2 (`49f00f9`, fix round `fec79e8`, merge `71ab804`): operator syntax for products. In a module whose
  unrawed tokens name `Mat2`, `Mat3` or `Mat4`, `*` lowers to `__gust_mul(a, b)` and `*=` on a pure place to
  `(p = __gust_mul(p, r))` (E0323 otherwise); one data table (`slang/mul_table.rs`, 39 rows) drives both the
  prepended Slang overloads and the hidden `gust_mul_impls!` that generates every `Mul`/`MulAssign` impl of
  `gust::math`. A module with any `dot` gets `__gust_dot`, a component sum for the integer vectors, so integer
  `dot` no longer needs `Capability DotProduct` (its SPIR-V is Shader-only and passes naga spv-in with empty
  capabilities; float `dot` SPIR-V is byte-identical). The golden `tests/fixtures/products.{rs,slang}` writes every
  table pair as `a * b` and slangc compiles it on WGSL and SPIR-V; the seven ungated goldens are byte-identical.
  Naga was run by hand (no naga dependency). Evidence: Unit, Slangc (2026.20), check-ui, check-dual. Opus merge
  after one fix round. Open: the StorageV1/StorageV2 wording mix in the struct asserts (pinned in xtask ui tests).
- M6 m6.m1 (`31e6e99`, merge `6dc36ef`): vector and matrix types in `#[gpu]` code, column-major. `from_cols` lowers to
  `transpose(floatNxN(..))`, `from_rows` to `floatNxN(..)`, `mul_vecN` and `mul_matN` to `mul(m, x)`, `transpose` to
  `transpose(m)`; the struct layout asserts use StorageV2. The golden `tests/fixtures/vectors.{rs,slang}` covers every
  accepted form and a slangc test compiles it. Known limitations: the integer-vector `dot` lowered to
  `OpSDot`/`OpUDot` (capability `DotProduct`), which naga 30 refuses on the SPIR-V route (fixed in m6.m2); a constant `Mat2::IDENTITY` or `Mat3::IDENTITY` hits the known SPIR-V crash for constant
  float2x2 and float3x3, and no M6 GPU case executes SPIR-V (m6.g1 runs on WGSL). Evidence: Unit, Slangc (2026.20),
  check-ui and check-dual; CI green on `6dc36ef`. Opus keep after one fix round.
- CI timing note: `gpu-software` took 1 m 25 s warm (on `8080320`) against 1 m 42 s cold.
- M5 S5.4 (spike, local commit only): decision A. A lane-local prototype in which the macro drops
  the twin's cfg gate under `GUST_PROFILE=cpu` ran a non-test binary on `CpuDevice` with the host
  result, built with `--cfg gust_dual` without a duplicate impl, and passed `cargo test` under
  `cpu`. In warm target dirs, flips in both directions (`cpu`, unset, `cpu`, ...) were each
  correct by behaviour. Each tracking path suffices alone: the macro's `option_env!` line
  (kernel crate and dependents rebuild) or `gust`'s `rerun-if-env-changed` (`gust` rebuilds
  too); with both removed, expansions went stale. m5.e1 keeps both and guards them.
- Fix fx.bxor (`7463405`, found by the m5.d1 corpus): WGSL has no `^` on bool, so bool `^`
  and `^=` now lower through `__gust_xor` and `__gust_xor_assign` overloads (bool `!=`,
  integer `^`; the place is evaluated once), emitted only in modules that use them. A GPU test
  runs every input pair of the bool operators and `^=` on buffer elements, struct fields and
  in helpers against the twin. Known gap, fixed next in fx.wgsl: slangc drops the parentheses
  in `f(a < b, c > d)`, which WGSL then reads as a template list. Opus keep after one fix
  round; gates on main at `9cfdfe4`.
- Fix fx.wgsl (`60d36c2`): naga reads `a < b, c > d` in a call, a `^` operand pair or an array
  literal as a template list, since a `<` after an identifier opens a candidate that any later
  `>` at its depth closes. The macro wraps every `<` comparison in a list element other than the
  last (also through the right operand of `&&` and `||`) in `__gust_keep(bool)`, an identity
  helper emitted only in modules that need it. Unsuffixed integer literals from 2^31 to
  `u32::MAX` are emitted as `uint(N)`. Emitter tests pin the wrapped and unwrapped shapes; two
  Gpu tests in `wgsl_spelling.rs` check both bugs against the twin; `gpu-software` pins 142
  passed over 19 result lines. Follow-up: the validator should reject literals outside 32 bits
  (E0812). Opus keep after one fix round; gates on main at `709a86d`.
- M5 m5.b (`236780b`): the mismatch ledger runs on two adapter kinds (D52, D39). The kind comes
  from the adapter's device type (`Cpu` is software). Unenforced rows carry one observation pin
  per kind; the software pins are m5.b0's lavapipe values for 18 rows (KM-07 NaN bits and row
  100, KM-08 denormals), and the set-valued KM-09 rows keep their set rule. A NOTE compares an
  observation with the running kind's pin and names driver, backend and `driver_info`; nothing
  unenforced fails, and an enforced row has no per-kind value. Each run writes
  `ledger-<kind>.txt` under `CARGO_TARGET_TMPDIR` and asserts its 132 lines. On lavapipe the
  NOTE count fell from 7 to 0. Opus keep after two fix rounds; gates on main at `bee2c5d`.
- M5 m5.d2 (`ce17199`): the 84 scalar coretests cases run on the GPU and the twin, each compared
  with its Rust literal under its R1-7 set (exact integers, 2.5 ULP for float `/`). Guards: every
  CORETESTS.md id is executed exactly once, the table's columns and rows are checked, and each
  slot is asserted once; a host unit test covers the ULP and neighbour branches, because no
  transcribed row reaches them (both `/` rows divide exactly). 84 of 84 pass on the RTX 5090 and
  on lavapipe (llvmpipe, Mesa 25.2.8). `gpu-software` pins 146 passed over 20 result lines. Opus
  keep after one fix round; gates on main at `bee2c5d`.
- M6 m6.a1 (`b60fca2`): the layout model gains vectors and matrices (`StorageV2`, with
  `StorageV1` as its scalar sub-case, and `Std140V1`; column-major pinned by `MATRIX_LAYOUT`).
  The buffer-eligible math types implement `GpuPod` with const asserts on size and alignment;
  3-wide types and `Mat3` stay out, and `GpuPod` covers only padding-free layouts. The
  reflection reader keeps schema 1 unchanged and adds schema 2 (vector, matrix,
  `constantBuffer`, mandatory `matrixLayout`); every committed artifact set still verifies.
  Until m6.g1, `create_typed_buffer::<Vec4>` compiled and panicked at run time in the StorageV1
  check (fixed there). Opus keep after one fix round; gates on main at `38ebf29`.
- M6 m6.k (`ce17eb2`): collision-only identifier renaming. A user identifier that collides with a
  Slang or WGSL keyword, a prelude name or a GUST-reserved spelling is emitted as `__gust_r_<name>`
  at every name site (locals, parameters, fields, structs, invocation and ConstantBuffer sites);
  `annotate_diagnostics` strips the prefix from slangc messages at a word boundary, and descriptors
  carry the emitted names (`ParameterDescriptor.name` and `StructFieldLayout.name` hold `__gust_r_<name>`, which the
  D17 cross-check compares; `rust_type` and the Rust source keep the Rust spelling; checked in the Reflect tier on
  `class`, `new`, `This` and `operator`; corrected in m6.z1, D81).
  A sweep of about 156 words in four positions found that a local
  named `true` or `false` silently rebinds the literal (`true ? 7u : 9u` stored 9); both are now
  renamed, and `var` (loud, E30060) joined the table. The `__gust` prefix is reserved (new UI
  case). Bless: 0 changed goldens. Evidence: Unit, Slangc and Reflect on main. Deferred to m6.m1:
  raw `r#` kernel and module names (`gpu_m_r#k`, loud). Opus keep after three fix rounds.
- M5 m5.c1c (`a41ba93`): bounded shrinking for difftest. `difftest-run --shrink` reduces a failing
  program with an AST reducer; one clock started after the original run bounds the search and
  each candidate's cargo steps, and no candidate starts with under 1 s left. Measured on the RTX
  5090: one literal fault shrank in 119.0 s over 17 candidates (mean 6.58 s), 0 mismatches in both
  batches; the no-fault check exits 1. An interrupted `--shrink` can leave cargo running on Unix
  (DIFFTEST.md). Evidence: Gpu (RTX 5090). Opus merge after three rounds.
- M5 m5.e1 (`f60c1b4`): the production `cpu` target (D51). `GUST_PROFILE=cpu` is a fourth profile:
  never inferred, not strict, refuses `slang-runtime`, does no artifact lookup (`IS_CPU`; `STRICT`
  stays `native` or `web`). Under `cpu` the macro emits one ungated `impl Run<K, N>` for
  `CpuDevice` and no `cfg(any(test, gust_dual))` copy, also with `cfg(test)` or `gust_dual`; it
  emits `option_env!("GUST_PROFILE")` beside gust's `rerun-if-env-changed`, and a guard test fails
  if both go. Only the exact value `cpu` selects it. Fixture `tests/cpu-target` and check-ui
  `typed-call-cpu-target`; steps E-a to E-d and E-f to E-h pass by hand (E-h: 10 alternating
  builds). Not yet enforced: a GPU runtime refusing `cpu` (E-e) needs gust-wgpu to call
  `require_gpu_target`, which is m5.e2. S5.2 outcome A: `CpuDevice` dispatch within 1.20 to 1.64
  times (vector-add) and 1.31 to 1.92 times (polynomial) of a hand loop, release, five runs.
  Evidence: Unit, CPU only; main gates plus Reflect, check-ui and check-cpu green on the merge.
  Opus merge after one fix round.
- M6 m6.r (`fe42f3f`): the reflection helper reports vectors (`scalarType`, `elementCount`), matrices
  (rows, columns, layout and the column stride, size divided by columns) and constant buffers (the
  element's Uniform layout plus the `descriptorTableSlot` binding), with matrices pinned
  column-major in the helper (`defaultMatrixLayoutMode`) and at both slangc call sites
  (`-matrix-layout-column-major`). Schema 2, with a top-level `matrixLayout`, appears only when a
  resource holds one of those kinds, so all 11 files of the 5 committed artifact sets stay
  byte-identical; cargo-gust accepts helper schemas 1 and 2. Storage buffers are unchanged: a padded
  `float3` is still refused by `is_storage_v1`/`v2`, the macro's layouts and gust-wgpu. The CLI and
  native paths give the same bytes for a matrix kernel, and real helper output passes the
  cross-check as StorageV2 and Std140V1. Evidence: Unit, Reflect, Slangc and Spirv on main; the
  machine's shared helper is now schema 2. D17's "fails on anything outside StorageV1" is amended at
  the M6 close. Opus merge after one fix round.
- M5 m5.a2 (`e098f2f`): `gpu-software` takes Slang from the cargo-gust manager's pin (version and
  Linux sha256 read from slang.rs, one line each or fail) through `cargo gust slang install` and
  `build-helper`, runs `cargo gust doctor`, and never restores a helper from the cache. The test
  counts moved from YAML into `cargo xtask verify --mode gpu` (`GPU_SUITE_PIN` in verify.rs: 146
  passed over 20 lines), which also refuses a named helper whose Slang tag differs from slangc's. A
  nightly list (03:00 UTC, or dispatch with `extended`) adds check-examples and the release ledger;
  both ledgers are uploaded. Evidence: Gpu (software), lavapipe on GitHub: PR list 2m31s and nightly
  list 4m21s, both without caches (the warm time comes from the next run). Opus merge after one fix
  round.
- M5 m5.c1b (`a3a7798`): the difftest harness `difftest-run`. It writes one run crate per
  batch, builds it with `cargo test --locked` under `GUST_PROFILE=dev`, requires exactly one
  complete result file per program, and writes `report.json` with exact counts. The GPU f32 is
  compared by value inside the interpreter's interval; the CPU twin and every integer are
  compared bit for bit. DIFFTEST_FORMAT 3 fixes dead and one-sided float conditions (both-sided
  `if`s: 2 of 55 before, 58 of 94 after); the integer programs are unchanged. A short-circuit
  test checks that `&&` and `||` lower to a guarded if/else (Gpu tier, run by m5.c2). Batches:
  seeds 1-2 on the RTX 5090, 32 of 32 with 0 mismatches; seeds 1-8 CPU-only, 128 of 128. S5.3
  outcome A: a batch of 32 takes about 26 s warm and 101 s cold. Opus keep after one fix round;
  gates on main at `63c8e25`.
- M5 m5.d1 (`d2378ce`): 84 scalar cases transcribed from Rust 1.98.0's coretests
  (`library/coretests/tests/num`) into `docs/development/CORETESTS.md`, with acceptance sets
  (exact integers in the domain, WGSL's 2.5 ULP for float `/`) and exclusions; five `#[gpu]`
  kernels in `tests/fixtures/coretests.rs`; a CPU twin test that parses the table. They add 50
  new (operator, type, class) triples to the 20 already tested. The fixture found a compiler gap:
  `bool ^` lowers to WGSL `^`, which naga rejects (CT-30), so the GPU half (m5.d2) waits for the
  fix. Opus keep after one fix round; gates on main at `3ec3094`.
- M5 m5.c1a (`3bcebaf`): the differential generator core in `tests/difftest/` (std-only). It
  generates `#[gpu]` programs over `u32`, `i32` and `bool`, interprets them as the oracle inside
  D38's domain, discards anything outside it (including a static fold of constant
  subexpressions in dead code), and emits them with full parentheses, checked by a re-parse
  test. `seeds.txt` pins seeds 1 to 8 with hashes of the code and the inputs. Generated crates
  take unique package names, because cargo gives two crates of one name in one target dir a
  single fingerprint (reproduced without GUST). Opus keep after one fix round; gates on main at
  `c2df942`.
- M5 m5.c1a2 (`f60f516`): floats v1 in the generator. f32 inputs are 0 or in 2^-20..2^20;
  `+ - * /`, negation, comparisons, casts to and from `i32` and `u32`, loop accumulators and
  short chains. Each f32 output carries an interval that encloses the twin and every GPU result
  SEMANTICS allows; a chain of n roundings widens by (n-1) ULPs of S' = S + 2(n-1) ULP(S), so
  binade edges stay sound (an Opus probe found the edge case; the new soundness test, with
  adversarial neighbours and three groupings, now finds it on its own). Programs that cannot be
  bounded are discarded by class; comparisons need disjoint intervals. `DIFFTEST_FORMAT` 2; the
  integer space keeps the c1a programs (hashes pinned). Opus keep after one fix round; gates on
  main at `34baf39`.
- M5 m5.a (`00ad885`): the `gpu-software` workflow runs the whole Gpu suite on Mesa lavapipe on
  a hosted runner (D52), installing only from one Ubuntu snapshot URI (stricter than the plan:
  a `Snapshot:` field on the live archive still read live indices). It asserts the adapter
  record (device type `Cpu`, llvmpipe, the full Mesa and LLVM `driver_info`) and the pinned
  passed count and result-line count, and `cargo xtask status` prints `tier=Gpu (software)`.
  Software evidence is never hardware evidence. On lavapipe the first readback poll blocks until
  the kernel ends, so one async test skips only its pending-path check there (VALIDATION.md).
  Runs: 1m52s cold, 1m27s warm. Any slice that adds Gpu tests bumps the two pins. Opus keep after
  two CI fix rounds; gates on main at `00ad885`.
- M6 m6.a2 (`56b5ecd`): `gust::math` vector and matrix types in pure Rust (§2.1 of the M6 plan),
  with swizzles, and dual kernels that use them in `tests/dual`. Integer vector operations are
  `#[inline]`, so in incremental dev and test builds they panic on overflow only when both `gust`
  and the compiling crate have checks on (measured over nine profile runs); SEMANTICS §3 records
  it as a limitation (D39). The struct-literal dual kernels emit Slang that nothing compiles yet;
  m6.m1 makes them compile. Opus keep after one fix round; gates on main at `76c83d5`.

### Done slices of M7 (summary)

Map, residency, gust-algo, shared memory and barriers, multi-dimensional dispatch, `par_for!` and parallel CPU maps.
Tier: Gpu (RTX 5090, Vulkan) for the code slices (docs slices ran partial gates), lavapipe in CI, the Radeon 890M
for m7.r4 (D121) and the S7.6 limits.
Per-slice entries above carry the mutations and gate runs. Decisions D84, D87, D96, D97, D99 to D104, D116, D118,
D119, D121 to D125.
- Runtime: m7.a0 `bcb4da4` (D84; device options, pool, `GpuVec`, `default_device`, fallible buffers; S7.6 outcome A,
  limits measured on the 5090 and 890M, out-of-memory path unit-test only; D123). m7.rb `893d959` (D97; blocking
  readbacks wait for their own completion, 8 errors in 2 903 iterations before, 0 in 3 153 after).
- Dialect: m7.w `4797013` (D87; `wrapping_*`, GUST-E0325). m7.g1 `1516c94` (D100, D101; derived ids, `Workgroup`,
  `workgroup_barrier`). m7.d `853aade` (D102; `Extent`, multi-dimensional dispatch). m7.p `910ee1c` (D103;
  `par_for!`). m7.lv `9d47f67` (D116; uniform and vector layouts in the export record; retires D104).
  m6.z2 `a496968` (D96) and m6.u2f `bee193a` (D104) ran inside M7.
- Map and residency: m7.a1 `5609536` (D99, D122; `#[gpu]` on a scalar `fn` generates `map`, `map_on`, `map_gpu`,
  `map_gpu_on`, `map_async`, `map_on_async`). m7.a2 `44299e5` (examples `map-chain` and `web-vector-add`'s
  `map_async` path). README map table, published run on `ea258f9` (quiet window 2026-11-04 13:48 to 13:50Z): map
  over host slices 0.61 to 0.93 of a hand-written dispatch's time, resident chains 1.3 to 2.9x faster than host
  slices, no break-even for a cheap function up to 4.2e6 elements.
- gust-algo (D124): m7.r1 `b5d2c68` reduce v0. m7.r2 `09203ae` scan v0 and `sum_wrapping`. m7.r3 `8027169`
  compaction v0 (generic gather deferred to M9). m7.r4 `d6b425f` (lavapipe fix `9dda10d`) v1 with shared memory;
  890M half in D121 (v0/v1 1.01 to 1.26 for reductions, 9.8 to 67 for scans); v1 shipped for all six operations.
  Unpublished (D110).
- Component pool (D125): m7.t13 `b88bfb0` (GPU active count to indirect dispatch, re-typed from the stash design;
  no `active_count` check-feature entry) and m7.t14 `f96aff1` (retirement and compaction); the stash was dropped by
  the owner on 2026-11-03 (backup patches in the work area). Only the RTX 5090 has a recorded run of the T13 and T14
  GPU tests.
- Parallel CPU: m7.c `88ac459` (D119; chunked `run_map_chunked`; k = 64 polynomial 16.1x at 1e8 over one thread,
  vector-add 1.84x; bit-exact).
- Spikes: S7.4 lockstep twin, outcome C (D118; 102 to 104 s at 1e6, m7.g2 dropped, barrier kernels keep
  `cpu = "unsupported"`). S7.5 chunked CPU map, outcome A (D119). S7.6 limits (inside m7.a0). S7.7 (inside m7.r1).
  Pre-plan spikes m7.s1 to m7.s3 fed the plan.
- Tidy and close-out: m7.t1 `1278b61`, m7.f1 `96051c8` (Linux "Text file busy" retry), m7.t2 `6b0d59a`; m7.x1
  `3ebd368` (feature area `dispatch`, `check-artifacts` over the M7 goldens), m7.x2 `1e648b7` (README, VALIDATION,
  REPO_STRUCTURE), m7.x3 `07b851d` (SEMANTICS, ARCHITECTURE, NEXT_TASKS, skills, gust-algo docs).
- Records at the close (plan §11.2), on `dd74689`: (i) Gpu RTX 5090 `verify --mode gpu`, pin 297/31; (ii) Gpu
  (software): lavapipe `gpu-software`, GitHub Actions run 41871538616 on `db837b9`, green, llvmpipe (device type Cpu,
  Mesa 25.2.8); (iii) Cpu target `check-cpu-target`; (iv) web: `check-web` builds `web-vector-add` and runs it in
  headless Chrome, which includes the `map_async` path (`GUST_OK nvidia blackwell`, Chrome 156, passed); plan
  §11.2(iv) asked only for a compile-only web record, so the browser run goes beyond it; (v) precompiled:
  `check-precompiled` and `check-artifacts`. `check-cpu` is twin evidence. The CI push list does not run
  `check-examples`, so lavapipe never ran the T13 and T14 GPU tests; it also skips the deepest gust-algo schedules
  (128 MiB), and says so only on stderr.
- Open (also in NEXT_TASKS): the write-set race checker; storage barriers; decoupled look-back scan; generic gather
  (M9); the thread-free lockstep twin idea; `as_entire_binding()` in `generated_host.rs`; `gust-wgpu` `Error` is not
  `#[non_exhaustive]`; a `_wrapping` scan form; the 890M, DX12 and Metal are untried for T13 and T14; the browser run
  covers `map_async` on one adapter (RTX 5090, Chrome) only.

### Done slices of M1 to M4 (summary)

The slice entries of M1 to M4 moved verbatim to [history/STATUS-M1-M4.md](history/STATUS-M1-M4.md) on 2026-11-02
(slice m4.z); ROADMAP.md and DECISIONS.md hold the decisions and the per-item evidence. This summary keeps what
landed, the evidence tier, the commits, the numbers later work cites and every gap that is still open.

**M1, diagnostics.** Closed 2026-10-23 (D33), after a Fable and Opus sanity check. Tier: Unit, Slangc, Reflect; full
validation at `a6cbb8f`.
- Landed: `#line` directives on the compile-time copy only, never in exported `.slang` (M1.3; 10 of 10 deliberate
  failures land on the right Rust line on WGSL and SPIR-V, bytes identical with and without directives for three
  fixtures; `8fcf944`, `7007827`); a rejected `#[gpu]` module returned beside `compile_error!` (M1.4; `e01b82c`,
  `f507ab4`); 111 stable codes `[GUST-E0401]`, one DIAGNOSTICS.md section each, every code asserted or listed as
  unreachable (M1.5, D31; `df07122`, `6e195bc`, `f20d313`); clippy `disallowed-methods` confined to `diagnostics.rs`
  (M1.6; `1f961fc`); carry-overs (`fb257c9`); the `typed-pipeline` and `staged-graph` release sizes became `1 << 21`
  because 65 536 workgroups exceed wgpu's default of 65 535 (`5c34e22`).
- Open: columns stay Slang columns and only the first error is attributed; the editor benefit of M1.4 is not measured
  (one rustc error before and after, the same message); seven codes are unreachable through `#[gpu]`.

**M2, typed host API.** Closed 2026-10-24 (D37), after a Fable and Codex sanity check. Tier: Gpu (RTX 5090);
`check-full` at `634a50e` (05:44Z). Decisions D34 to D36.
- Landed (m2.a to m2.g, close-out `009f86a`, sanity fixes `2d1880b`): the typed call surface in `gust` (`TypedDevice`,
  `Resource`, `Arg`, `Independent`, `LengthRule`, `Call`, `Run<K, N>`; `3060072`); launch-limit checks returning
  `Error::DeviceLimit` on every dispatch path (`151ef56`; measured before: workgroup size 512 panicked at pipeline
  creation and 65 536 workgroups at dispatch); `gust-wgpu` implements it and rejects one buffer bound twice when
  either binding is read-write, `Error::AliasedBinding` (`119ece3`); `check-ui` judged by the keys `code`, `file`,
  `line`, `message` and `label` (`a8b074f`); generated `call`, `submit` and `dispatch` per kernel, a wrong element
  type is E0271 (`a83a96e`); const layout assertions, so a `#[gpu]` struct with an outside `GpuPod` field of
  alignment 8 is E0080 (`adeb7be`); `StagedGraph` derives dependencies from typed calls (RAW, WAW, WAR; `229bfbf`),
  and staged-graph and component-pool derive exactly `[[], [0], [0, 1], [2]]` and `[[], [0], [0, 1], [1]]`; the
  examples dispatch through typed calls (`ef52d86`, `2a4f3f6`); a hand-written descriptor's slangc error lands on the
  marked Rust line (`c6571d5`); `DEFAULT_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION` is pinned to
  `wgpu::Limits::default()`, and one runtime StorageV1 assertion guards typed, pool and indirect-argument buffers.
- Open: the dispatch of `render_wgpu_source` and buffers above `max_buffer_size` are not limit-checked (D36);
  indirect counts are known only on the GPU, and wgpu zeroes over-limit counts silently (under its default instance
  flags only), so `with_limits` does not apply to them; a kernel with a `Uniform<T>` or `ConstantBuffer<T>` parameter
  has no typed call (`UnsupportedParameter` at run time); the `Into` and `Run` `on_unimplemented` notes still point at
  `#[gust::gpu]`; a non-GUST argument gives two E0277 and has no fixture; without `// @rust kernel:` markers
  `slang::compile` names no kernel, while `reflect` and the helper add `originating Rust kernel`; the "GPU end-to-end"
  figure of polynomial and signal-pipeline waits twice since m2.f1 and no before and after number was measured.

**M3, dual test builds.** Closed 2026-11-01 (D43), after a Fable and Codex sanity check (both "proceed with fixes"),
the fixes of m3.h (`a169bec`, merge `5971c12`) and `check-full` on a clean tree at `5971c12` (RTX 5090, 06:28 to
06:31Z; the run before it was `96e4b9d`, 05:36 to 05:43Z: 13 SPIR-V modules validated, `check-dual` in full mode,
every example test with `--include-ignored`, both release-only tests by name). Decisions D38 to D43; D39: edge-case
differences are documented limitations, not to be matched. Tier: Unit, plus Gpu (RTX 5090) for the twin-versus-GPU
checks.
- Landed: the known-mismatch ledger (`96ec90b`: 13 kernels and a blessed golden; spike S2: 33 in-domain controls agree;
  outcomes that WGSL defines are enforced, while NaN, infinities, subnormals, `NaN != NaN` and out-of-bounds access are
  recorded one-adapter observations; `verify --mode full` adds a `--release` pass); `docs/SEMANTICS.md` (`cc88b1a`);
  `gust::cpu` (`a7dcb95`, `#![forbid(unsafe_code)]`, no new dependencies); the macro-emitted CPU twin for every
  typed-call kernel (`732c774`: vector-add equals the host and the GPU exactly; polynomial equals `run_cpu` bit for
  bit and stays within the derived `48 * 2^-24` of the GPU, observed 2.38e-7, the worked bound being 46u); `check-cpu`
  and `code: none` in `check-ui` (`35eb2a5`); the five atomics on the twin in ascending invocation order (`0f2ff27`);
  `check-dual --check-only` and `tests/dual` (`5c5a9ad`: first dual build 76 s, no-change rerun 11 s, dual target
  directory about 8 GB); twin assertions for every typed-call kernel of eight examples (`41b4d0e`, `00127a4`), with
  bounds derived per kernel and written in each test (signal-pipeline `transform` 900u; particle-step `step` 3u to
  98u; typed-pipeline `calibrate` up to 172u, `classify` 63u, `finalize` 14u; staged-graph `transform` 193u,
  `summarize` 3886u; component-pool `integrate` 19u to 73u per field; u = 2^-24; every observed maximum inside its
  bound and none used as a tolerance); `cfg(gust_dual)` declared through `[workspace.lints.rust] unexpected_cfgs` and
  the full `check-dual` mode in `check-full` (`98acabc`; CI 82 s, inside the 5-minute budget); gates that cannot pass
  by skipping (`95c5514`: `--include-ignored`, a zero-test guard, NaN-propagating max-error folds, the 30 `gust::cpu`
  unit tests in the Unit suite); m3.h: the KM-11 store rows, a twin follows the crate that defines the kernel (D43),
  required test names in `check-dual` and `check-cpu`. Spike S1 (`dc2ad87`, a local branch, not merged) proved the
  twin at counts 1, 63, 64, 65 and 257.
- Cost numbers: `check-cpu` 7 to 8 s warm and 67 s cold locally; the CI Unit step went from 12 s to 41 s.
- Open: the test-count guard counts per call, not per test (NEXT_TASKS); the zero-storage twin is only
  expansion-tested; MSRV is checked by CI only; the root `fmt` and CI clippy did not reach `tests/ui` when m3.f1
  landed (m3.f2 added `tests/dual`).

**M4, build-time targets and distribution.** The code chain is merged through m4.r; the cleanup slice m4.z (entry above)
is merged, and M4 closed on 2026-11-02 (D73) after the sanity check and its fixes (m4.i, entry above).
Plan adopted 2026-11-01; D44 to D47 (profiles,
committed and re-verified artifacts, `cargo-gust` and the Slang pin, weak compare-exchange).
Tier: Gpu (RTX 5090) except where noted.
- Landed: spike S1 (local commit): with no Slang reachable, a precompiled vector-add verified through D17 and equal to
  the host reference on the RTX 5090; spike S2: the compile-time refusal (E0080) fires in all three native-setting
  cases, and a release build without a profile becomes native, with `GUST_PROFILE=dev` as the escape; m4.0 weak
  compare-exchange (`8d49412`); m4.h `check-artifacts` empties `generated-wgpu/` and every verify mode records the
  adapter (`b26bccd`); m4.a `gust::artifact` (`2dcb9e3`); m4.b1 the `slang-runtime` feature, off by default
  (`cbbf35a`); m4.b2 profiles through `GUST_PROFILE` and `require_artifact` (`41b6ff9`); m4.g1 the completion model in
  native form (`671b3dd`); m4.c content key and embedded artifacts (`dba0e97`); m4.d `cargo-gust` with `init`,
  `build`, `check` and `doctor` (`e7dd73d`; rebuild identical, about 55 s cold); m4.e1 gust-wgpu prefers the verified
  artifact (`894ab0e`); m4.e2a `tests/precompiled` and E1 to E4 (`29cfc58`); m4.f the pinned-Slang manager
  (`9b42958`); m4.e2b E5 to E8 (`3c95f8a`; full `check-precompiled` rc 0 on the merged tree, 640 s); m4.g2 wasm32 and
  the first browser WebGPU run (`4e096f5`; Chrome 156.0.8078.74, nvidia blackwell); m4.r Slang pinned at v2026.20
  with every committed set re-blessed (`12ab066`). `**/gust-artifacts/** -text` is required, because
  `core.autocrlf` would convert committed WGSL.
- Numbers later work cites: with 2026.20, particle-step SPIR-V read-backs equal those of 13.1 byte for byte on the
  RTX 5090; the CI `slang` job recompiles `tests/precompiled` in 36 s locally, and its recompile step has run on Linux
  (the job was green on `af0c2b6`, the step took 5 s); the `gpu-software` pins were 140 passed over 18 result lines at
  m4.e1 and live in `GPU_SUITE_PIN` of `xtask/src/verify.rs` since m5.a2.
- Slang 2026.20 fixes the WGSL template-list bug (shader-slang/slang 13566). The `__gust_keep` wrapper of Fix fx.wgsl
  is therefore redundant under 2026.20 (slice m4.z, 2026-11-02: 30 comparison-in-list shapes all validate in naga
  without it) but needed under 13.1 (13 of the 30 fail), and `gust::slang` runs whatever `slangc` is on `PATH`, so it
  stays until the library enforces the pin.
- Open (filed in NEXT_TASKS at the M4 close; D71 records the manifest field names): `gust::Job`'s wasm-aware contract of
  D69 (done in mr.b4, D131); the wasm32 clippy ban on `std::thread::sleep` and `Instant::now` covers `gust-wgpu` only
  (m4.z), not `gust` or `web-vector-add`; a plain `cargo install cargo-gust` needs `GUST_PROFILE=dev`; CI's
  `precompiled` job runs `--check-only` plus a NoAdapter run of the release consumer, and E1, E3, E8 and E7b stay local;
  a GPU-side no-op compare-exchange is not detected by a GPU test and there is no signed ledger case (m4.0); S2 did not
  measure the wasm32-to-web inference (m4.g2 builds under an explicit `GUST_PROFILE=web`).
- Closed by m4.z: helper freshness judged by a source-hash stamp and the Slang tag, and a byte check of all five copies
  of the committed artifact set (the m4.r known gaps), a `cargo gust doctor` warning for a `PATH` `slangc` of another
  version, and the wasm32 clippy guard of `gust-wgpu`.

T13 landed in M7 (m7.t13 and m7.t14, D125). The owner dropped the git stash `WIP T13 active count deferred` on
2026-11-03; backup patches are in the work area, outside the repository.

```text
owner: Claude Code coordinator (monitored autonomy)
claim: roadmap M7 (m7.p merged) after the M6 close (D86); see the roadmap's Now
and next
next_focused_check: cargo xtask check-fast
full_check_needed_before_commit: no
```

## Current baseline

- Branch: `main`
- Last complete compiler feature: M9 (language breadth II: methods, field-less enums with `match`, tuples,
  fixed-size arrays, non-capturing closures, traits as Slang interfaces and generics, the opt-in SPIR-V route;
  D176); before it M8 (capability variants: `#[variant]`, `GUST_PROFILE` capabilities, subgroup
  operations, the portable floor, routing and `cargo gust`; D153); before it MX (execution shapes and textures: the
  stage-profile trait, the `pixel` shape, textures and samplers, the classifier and the shape pin; D129); before it M7
  (map generator, `GpuVec` residency, `par_for!`, shared memory and barriers, multi-dimensional dispatch, wrapping
  arithmetic, gust-algo; D126)
- Last full validation: `cargo xtask check-full` passed at `ef2a73b` (M9 close, 2026-11-14, 16:16 to 17:40Z, clean tree,
  NVIDIA GeForce RTX 5090 / Vulkan, driver 610.88, Slang 2026.22; clean tree), through the shared cargo slot wrapper:
  workspace tests, the release-only tests required by name, every example test with `--include-ignored`, `check-dual` in
  full mode, the SPIR-V artifacts through `spirv-val`, and `check-web` with the browser run, and since mx.p1c the
  difftest with `--shapes grid,pixel`. The step output, including the `GUST_OK` line, lives in the local
  `.ai/VALIDATION.json` record of that run, which is not committed. The runs before it were at `f613b32` (M9's last slice records, 2026-11-14,
00:39 to 02:07Z), `2f96e69` (M8 close, 2026-11-09, 05:11 to 05:53Z, Slang v2026.21), `dd74689` (M7 close,
  2026-11-04, 15:58 to 16:33Z), `f452a37` (M6 close, 2026-11-02, 19:32 to 20:12Z, driver 610.88, Slang v2026.20),
  `7dd9c3d` (M5 close after m5.f1, 2026-11-02, 13:49 to 14:01Z), `68c6f40` (m5.c2, 2026-11-02, one untracked log file),
  `27b342b` (M4 close after m4.i) and `c964222` (2026-11-02, before the M4 sanity fixes), then `5971c12` (M3 close,
  2026-11-01, clean tree), then `96e4b9d` (2026-11-01, before the M3 sanity fixes), then `634a50e` (M2 close,
  2026-10-24) and the one before that (M1) at `a6cbb8f`, together with the Slangc and Reflect suites. The local
  `.ai/VALIDATION.json` record stamps the commit and dirty state and contains no machine paths.
- DX19 is closed: full validation, two independent reviews, and fixes (`027eef7`,
  `08a4843`, `3296885`).
- CI (`unit` job: fmt, clippy, Unit suite; `msrv` job on Rust 1.90) passes on main;
  one push on 2026-10-23 (`10b2e06`) was red and was fixed in `3cdc607`.

## Current contracts

- Task acceptance criteria: [tasks/README.md](tasks/README.md)
- T10 atomics: [tasks/T10-atomics.md](tasks/T10-atomics.md)
- T11 Result lowering: [tasks/T11-result.md](tasks/T11-result.md)
- T12 Result match: [tasks/T12-result-match.md](tasks/T12-result-match.md)
- T13 active count (landed in M7, m7.t13 and m7.t14): [tasks/T13-active-count.md](tasks/T13-active-count.md)
- DX19 sidecar maps: [tasks/DX19-sidecar-diagnostic-maps.md](tasks/DX19-sidecar-diagnostic-maps.md)

## Latest DX evidence

- 2026-10-23 Unit-tier CI (`.github/workflows/ci.yml`, Rust pinned to 1.98.0): fmt,
  workspace clippy with warnings denied, `cargo test -p gust-macros` (54 passed) and
  `cargo test -p xtask` (6 passed) passed locally before the first push. Evidence tiers
  (Unit, Slangc, Spirv, Reflect, Gpu) are defined in `VALIDATION.md`. The DX tasks
  were renamed DX19/DX20 so decision ids continue at D21. History was rewritten to
  replace machine paths and the repository is now `nevermemo/gust`.
- 2026-10-23 approval and privacy policy: AGENTS.md gained an Approvals section
  (all actions pre-authorized by the owner) and a parallel-lane branch rule;
  `.ai/VALIDATION.json` is now untracked and xtask redacts the workspace root and home
  directory when writing it. `cargo fmt --all -- --check`, `cargo test -p xtask`
  (6 tests), `cargo clippy -p xtask -- -D warnings`, and `cargo xtask check-fast`
  passed through the shared cargo slot wrapper.
- 2026-10-23 cleanup: the stale T13-derived `generated-wgpu/pool__classify.*` exports
  were moved out of the tree, so `generated-wgpu/` again holds the 13 `.spv` files
  `check-full` expects. The T13 stash is untouched.
- 2026-10-22 documentation sync, no code changes: README, ARCHITECTURE,
  ENGINE_HURRICANE, NEXT_TASKS, HANDOFF, and the Copilot builder agent profile now
  record DX19 as committed with release evidence pending, point T13 at its stash, and
  list atomics (T10), Option/Result (D14), and bounded struct literals (D07) as
  supported. An independent read-only review checked each added claim against the
  validator, emitter, regressions, fixtures, GPU tests, and xtask (PASS);
  `git diff --check` passed.
- `cargo xtask check-feature core` passed (19 core tests), including sidecar-map
  schema/line-range coverage and construct-enriched compiler diagnostics.
- `cargo test -p xtask` passed (3 routing tests).
- `cargo xtask check-feature result` passed (6 macro plus 4 GPU/target tests).
- `cargo fmt --all -- --check` and `git diff --check` passed.
- DX19 writes temporary `kernel.map.json` files with stable Slang line/construct
  segments and appends mapped kernel/construct labels to Slang failures. Focused
  `cargo test -p gust --lib slang` passed (14).
- Full validation was not refreshed after DX19 because T13 changes were then in the
  working tree. They are now stashed; the `generated-wgpu/` blocker above remains.

## Archive

Completed task reports and superseded ownership records are preserved in
[history/STATUS-2026-09-09.md](history/STATUS-2026-09-09.md). The slice entries of M1 to M4
are in [history/STATUS-M1-M4.md](history/STATUS-M1-M4.md).
