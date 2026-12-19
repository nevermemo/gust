# Changelog

All notable changes to the published packages `gust-compute`, `gust-compute-macros`, `gust-compute-wgpu` and
`cargo-gust` are listed here. The four packages always share one version. GUST follows SemVer for 0.x: a change that
breaks existing code bumps the minor version, and the promise is described in the
[README](README.md#stability).

## Unreleased

- Internal tooling (m15.dualnarrow, D417; provisional): `cargo xtask check-dual --check-only --narrow` skips the
  workspace build with `--cfg gust_dual` and runs every other step, for the light gate's touched-based form only. The
  default form, the full gate and CI are unchanged.
- Changed (m15.cachesave; provisional, D344, D418): `HeadlessDevice::save_pipeline_cache` no longer rewrites the file when it
  already holds every pipeline identity the device knows, as the device last loaded or wrote it (nothing of a new
  identity was built since). Such a save returns `Ok` with no path, 0 bytes and the file's entry count. The decision uses
  GUST's own index and the file is not read again, so a driver blob that grew on hits alone is not written, and a file
  that another process changed or deleted since is not rewritten until a new identity appears (part of D414's
  concurrent-saver limit). Saves of one device that overlap make the next save write. The return type is unchanged.
- Changed (m15.pctmp, D416; provisional, D344): `HeadlessDevice::save_pipeline_cache`, after its own rename succeeds,
  removes the `<key>.<pid>.<n>.tmp` files of its own key that were last modified over one hour ago (left by a killed saver). Other keys'
  files, fresh temp files and open are untouched, and a failed cleanup is ignored.
- Added (m15.pcadopt, D415; provisional, D344): `HeadlessDevice::adopt_with_options(adapter, device, queue, &options)`
  adopts a device like `adopt(.., options.capabilities)` and opens the on-disk pipeline cache on
  `options.pipeline_cache_dir`. Request the device with `options.device_request(&adapter)` so that it has
  `PIPELINE_CACHE`; without the feature the state is `Unsupported`. It reads only `capabilities` and
  `pipeline_cache_dir`. `adopt` is unchanged and keeps the cache off. New `Error::PipelineCacheSave { path, reason }`.
- Changed (m15.pcadopt, D415; provisional, D344): a failed `save_pipeline_cache` is `Error::PipelineCacheSave` with the
  cache path and the file system's reason, where D414 returned `Error::Map`.
- Added (m15.pcache, D414; provisional, D344): an opt-in on-disk pipeline cache for kernels built from a verified
  precompiled artifact. `DeviceOptions::with_pipeline_cache_dir(dir)` makes the device ask for wgpu's `PIPELINE_CACHE`
  feature (Vulkan) and read `<dir>/<cache key>.gustpc` once at open; `HeadlessDevice::save_pipeline_cache()` writes it
  (temp file and rename; never on drop), and `pipeline_disk_cache_stats()` reports the state (`Off`, `Unsupported`,
  `Empty`, `Loaded`, `Rejected`) and how many pipelines the file's index knew. A corrupt or foreign file is ignored.
  Run-time-compiled kernels, `pixel` kernels and adopted devices do not use it. Without the option nothing changes. The
  directory is trusted input.
- Changed (m15.hostfilter, D413; provisional, D344): the generated host snippet of `render_wgpu_source` names the
  filter argument of `new` `filterable_layout` instead of `float32_filterable`, for a kernel with a sampler or a sampled
  float texture, and its emitted doc says it is the layout variant, not the device feature: pass
  `device.features().contains(wgpu::Features::FLOAT32_FILTERABLE)`, or `true` when every sampled float texture is
  16-bit. Emitted text only; the value a caller passed stays valid, and a caller that pasted the snippet renames the
  argument or keeps its copy. No behaviour, runtime path, golden, export or artifact changes.
- Added (m15.lavadbg, CI only): `cargo xtask check-debug-gpu` runs the debug GPU tests under `GUST_DEBUG=1` alone, and the
  nightly list of the `gpu-software` workflow runs it on Mesa lavapipe in a job of its own (`gpu-software-debug`). No
  library change.
- Changed (m15.collectwait, D412; provisional, D344): under `GUST_DEBUG=1` the blocking read of a debug job's reports
  (`PendingRead::wait`, the graph execution, the typed batch forms) no longer waits for the whole device: it waits for
  the submission of its own copy, or for its own mapping only when the copies were recorded with the caller's
  submission, so later work on the queue is not waited for. A device loss or poll error caused by later work is no longer reported by this read; that work's own wait reports it. With the switch unset
  nothing changes. No public item changes.

- Changed (m15.sealrb, D410; provisional, D344): under `GUST_DEBUG=1` a `gpu_batch!` whose debug stages, as a frame at
  the built extents records them, exceed the device's `max_buffer_size` together is refused once, at seal, with
  `Error::StageDevice` (naming the batch) holding the `DeviceLimit`, instead of at every frame. The new hidden hook
  `BatchDevice::seal_stages` (defaulted) carries it; the two sides of a `fuse(auto);` pair are not summed together, an
  unrequested spare sync and a stage over zero rows count nothing. A resize or a guard flip after the seal is judged per
  frame as before. With the switch off nothing changes.

- Added (m15.texelchk; provisional, D344): under `GUST_DEBUG=1` a `load` or `store` on a texture parameter of a
  compute kernel is checked against the extent of the bound view: a texel outside it records `GUST-R0001` (the
  coordinate and the extent of the first failing axis, the call and its position, the element) and the access then
  runs as in release, as for a buffer. `trace_until_failure` on the twin, which panics there, now has a GPU report to
  compare with. A compute kernel with a texture `load` or `store` is a debug kernel under the switch, so it takes the
  hidden debug buffer and binding; pixel kernels are not checked. With the switch unset nothing changes. No public
  item changes.
- Tests (m15.dbgbuild, D407): the full gate (`check-full`) runs clippy with `-D warnings` under `GUST_DEBUG=1` on the
  `debug_*` test binaries of `gust-compute-wgpu` and `gust-algo`'s `debug_frame` (the targets of the debug GPU step),
  which no gate linted with the switch on. No public item changes.
- Tests (m15.inflightdbg): `a_frames_wait_returns_and_reads_its_reports_while_the_next_frame_is_still_running`
  (`tests/debug_generated.rs`, run under `GUST_DEBUG=1` by `Step::DebugGpu`; RTX 5090, 2026-12-10: the first attempt
  saw the next frame still running) shows that `Submitted::wait` of a `gpu_batch!` frame with `in_flight(2)` returns
  and reads its reports while the next frame, a bounded spin, is still running (polled once after the wait, not
  timed). No public item changes.
- Added (m15.fnbody; provisional, D344, D409): under `GUST_DEBUG=1` the traced copy of a `#[gpu_fn]` kernel calls a
  traced copy of the user's function (`__gust_trace_<fn>`), so the function's own statements are events at their own
  lines, in sequence before the call's `let __gust_r`; a value in tail position (also in a tail `if`/`else` or a
  block) reads as a `return` event. No new event kind, field or public item; what the function calls stays
  unwalked and a written kernel's trace is unchanged. `ReplayError::NotTraced`'s text now names the way out (write the
  body as a `#[kernel]` in a `#[gpu_module]` or as a `#[gpu_fn]`).
- Added (m15.gentrace; provisional, D344): under `GUST_DEBUG=1`, `Captured::trace_element` and `trace_until_failure`
  now work for a `#[gpu_fn]` kernel (`<fn>::map_kernel::capture`, and `<module>::<fn>_map_kernel::capture` for a
  function inside a `#[gpu_module]` module). The trace shows the generator's own statements (the grid-stride loop, the
  `__gust_*` reads, the call as the value of `let __gust_r`, or `let (__gust_r0, ..)` for a tuple result, the store);
  the body of the user's function is a helper and is not walked. Every event of a free function's trace sits at the
  line of its `#[gpu_fn]` attribute, column 1; an in-module `#[gpu_fn]` trace sits at the `#[gpu_module]` attribute,
  column 1. `#[gpu_fn(debug = "off")]` has no marker, so it was already traced
  before this slice. The instances of a generic `instances(..)` kernel were already traced (each is an ordinary kernel
  before the walk); a test now covers it. `par_for!`, `gpu_task!` and `gpu_batch!` kernels stay `NotTraced` (no
  reachable capture). A macro test checks that the `#[gpu_fn]` expansion with the switch unset holds no trace text.
- Added (m15.graphpos; provisional, D344): under `GUST_DEBUG=1`, `DebugLaunch` gained `node: Option<usize>`, the
  `index()` of the `NodeId` of the node of an executed `StagedGraph` that ran the dispatch (`Some` for a graph's reports, `None` elsewhere), so a
  report is found in the graph by the id the graph returned (`NodeId::index` counts transfer nodes, which `dispatch`
  does not). The line of a graph's launch reads `batch B, node N, dispatch D: ...` (it was `batch B, dispatch D: ...`);
  `dispatch` keeps its meaning, and every other line is unchanged. With the switch unset nothing changes.
- Tests (m15.records): adapter-free unit tests of the binding-count check with a hidden debug binding.
- Fixed (m15.dbgbig, M15 follow-up; provisional, D344): under `GUST_DEBUG=1`, a batch, graph or frame whose debug
  read-back was larger than the device's `max_buffer_size` (a batch of 4096 `gpu_log!` dispatches needs 539 MB against a
  256 MiB limit) was a wgpu validation panic at the read-back buffer. It is now `Error::DeviceLimit` (limit
  `max_buffer_size`), returned before any debug buffer is leased or copied, with the number of debug dispatches, the bytes,
  the limit and the remedy (split the batch) in its text. A `gpu_batch!` whose debug stages fit alone but not together is
  accepted when it is sealed and refused on every frame. Nothing else changes: a batch within the limit reads as before.
- Added (m15.traceuntil; provisional, D344): `Captured::trace_until_failure()` (under `GUST_DEBUG=1`) traces the
  elements of a captured call in the twin's order and returns the trace of the first element whose body fails a check (a
  failed `gpu_assert!`, an index past a buffer, an overflow, a zero divisor), cut at the failing check, as
  `Ok(Some(ElementTrace))`; `Ok(None)` when no element fails, and `ReplayError::NotTraced` where `trace_element`
  returns it. `trace_until_failure_in(first, count)` searches a range of linear element indices (`x + extent.x * (y +
  extent.y * z)`). The trace is the one `trace_element` gives for that element. Each element is replayed alone over the
  captured state (unlike `run_all`, which accumulates), at the cost of one restore of the captured read-write buffers and
  storage textures per element. No macro output changed.
- Fixed (m15.dbgbind, M15 follow-up; provisional, D344): under `GUST_DEBUG=1`, a batch call whose binding list was one
  binding short of a debug kernel's parameters reported `Error::DebugPath`, because the batch appended the hidden debug
  buffer and the launch check then saw the list one short of the kernel's parameters, as for a path that never binds
  it. Every path that binds the hidden buffer (`submit_batch`, `dispatch_batch`, `encode_batch`, the prepared and
  paired batches, the read-back forms, `encode_dispatch_indirect`, the timed batch, staged graphs and the stages of a
  `gpu_batch!` frame) now marks the binding it appends, and the launch check gives `Error::BindingCount` with the
  counts the caller sees (the user parameters, not the hidden one), in the order of the dispatch's other checks, as
  without the switch (an earlier dispatch's error still comes first). A list one binding too many gave
  `BindingCount` before but with the hidden buffer counted in; it now reports the caller's counts too.
  `Error::DebugPath` is unchanged for a launch that never binds the hidden buffer. Nothing changes with `GUST_DEBUG`
  unset.
- Documented (m15.typedenc; Breeze adoption frame, friction 5): a generated typed call goes into your own encoder
  without a hand-ordered binding list: `device.encode_batch(&mut encoder, &[(&call).into()])` takes the `BufferDispatch`
  of a `kernel::call` or `call_extent` (`From<&Call>`, unchanged), buffers, textures, samplers (the sampled-call impl), `Independent` control
  buffers and extents included, and the types of the arguments are checked when the call is built. A new section of
  the `encode_batch` rustdoc and a test (`tests/texture_pool.rs`) cover one pooled `R32Float` texture bound as sampled
  and as read-write storage across calls of one batch, an extent call, a call that mixes an n-element buffer, the
  texture and a one-word control buffer, and a second call that sees the first's writes in recording order. No public
  item changed.
- Added (m15.dbgnames; provisional, D344): under `GUST_DEBUG=1`, the debug report of a fused kernel of a `gpu_batch!`
  names its members in front of the generated kernel, `fused(first+second) __gust_pf_<hash>::run`, so a report
  says what `fuse(on)` fused; and `DebugLaunch` gained `frame: Option<u64>`, the batch's own frame number counted from
  1 (`Some` for the reports of a `gpu_batch!` frame, `None` elsewhere). The line of a launch with a frame reads
  `batch B, frame F, dispatch D: ...`; with `None` it is unchanged. Two defaulted `#[doc(hidden)]` methods joined
  `BatchDevice`, `frame_number` and `label_stage`; a device that does not override them behaves as before. With the
  switch unset nothing changes.
- Changed (m15.texstore; provisional, D344): the step-through trace (`Captured::trace_element`, under `GUST_DEBUG=1`) records a
  texture `store(x, y, value)` as a `texture_store` event, where it was an `untraced` line. It is a new `TraceKind::TextureStore { texture, x, y, value }`
  (the enum is `#[non_exhaustive]`, so a match with a wildcard arm still compiles); the JSON kind is `texture_store` with the fields `texture`,
  `x`, `y` and `value`, and the text reads `tex[(x, y)] = value`. The operands are evaluated once, in the order written, and the event follows the
  store. The walker sees tokens, not types, which is enough: the validator admits a method `store` only on a texture. The event shows the value passed to `store`, before a 16-bit float format (`R16Float`, `Rg16Float`, `Rgba16Float`) rounds it (a D39 limitation; the quantized value is not traced). Other
  method calls stay `untraced`.
- Changed (m15.tracefield; provisional, D344): the step-through trace (`Captured::trace_element`, under
  `GUST_DEBUG=1`) records a store to a field path of an indexed buffer element (`buf[i].x = v`, `buf[i].a.b = v`, and
  the compound `buf[i].x += v`) as a `store` event, where it was an `untraced` line. `TraceKind::Store` gained a
  `field: Option<String>` (the path, `None` for a store of the whole element); code that builds or exhaustively matches
  `Store` must name it. The JSON adds `"field"` between `index` and `value` only when present, so the other events are
  unchanged. Other places the walker cannot read (`buf[i].x[j]`, a base that is not a single name) stay `untraced`.
- Fixed (m15.dbg2bcost, M15 item 1, D401; provisional, D344): under `GUST_DEBUG=1`, a blocking `Submitted::wait` of a
  `gpu_batch!` frame with debug stages waited for all work on the device when it read the frame's reports, so with
  `in_flight(n)` it also waited for every frame submitted after it. It now waits for its own submission and polls for
  its own mapping only. A device loss or poll error caused by later work no longer fails an earlier frame's blocking
  wait; the wait of that later frame reports it. The reports and the public items are unchanged; with the switch unset
  nothing changes. Native only. Evidence: the `debug_assert`, `debug_generated` and gust-algo `debug_frame` test files
  ran on the RTX 5090 (Vulkan) with the switch on and off; the 890M is owed (D341). No test counts waits, so the fix
  is confirmed by code review.
- Added (m15.indcheck, M15 item 1, D398; provisional, D344; owner D240): under `GUST_DEBUG=1`, an indirect launch
  of a kernel with a debug descriptor (`HeadlessDevice::encode_dispatch_indirect`, a staged graph's
  `run_indirect` and `dispatch_indirect`) checks the three workgroup counts it reads against the device's
  `max_compute_workgroups_per_dimension` and reports one above it as `GUST-R0006` in the new
  `DebugReport::launch_faults` (`LaunchFault::IndirectCount`; constants `LAUNCH_FAULT_SITE`,
  `KIND_INDIRECT_COUNT`). The check is one extra one-thread pass in the same encoder; the launch then runs as in
  release. A kernel with no debug descriptor is not checked and records nothing new. Evidence is on the RTX 5090
  (Vulkan) only; the 890M is owed (D341). Native only, as the calls.
- Added (m15.texio, M15 item 2 slice T3, D399; provisional, D344): region transfers and a texture read inside your own frame.
  `HeadlessDevice::write_texture_region`, `read_texture_region` (native) and `read_texture_region_async` take a
  `GpuSubTexture2d`, an origin and a size and move the texels of that rectangle, row-major over the region;
  `HeadlessDevice::encode_read_texture` records the read into a caller's encoder with no submission of GUST's own and
  returns an `EncodedTextureRead` whose `submitted` gives a `PendingTextureRead` (`finish`, `wait`), in the shape of
  `encode_batch_read` (`EncodedRead`, `PendingRead`); the read holds the lease of a pooled texture until it finishes;
  `CpuTexture2d::write_region` and `read_region` are the twin's. A region outside the level or with a zero side is
  `Error::TextureSize` (`Error::TextureCoordinate` and `Error::TextureSize` on the twin); a missing `COPY_SRC` or
  `COPY_DST` on an adopted texture is `Error::TextureCopyUsage`. Changed without a signature change: `read_texture`,
  `read_texture_async`, `read_subtexture` and `read_subtexture_async` now stage through the buffer pool up to the
  64 MiB class (`buffer_pool_stats` counts the lease and the return), as a staged graph's read-back does, and use an
  exact fresh buffer that the pool never sees above it, instead of a fresh buffer each time. A blocking whole read also
  waits for its own submission and maps a poll failure through `poll_failed`, so a lost device gives the device-lost
  error where `read_texture` gave `Error::Poll` before. Evidence is on the RTX 5090
  (Vulkan) only; the 890M and the browser are owed (D341).
- Changed (m15.texfilter, M15 item 2 slice S6, D400; provisional, D344: a refusal narrows, nothing is added): on a device
  without `float32-filterable` (the default policy, and the default browser device), a linear sampler, or a linear mip
  filter, over `R16Float`, `Rg16Float` or `Rgba16Float` textures now binds and filters, where it was
  `Error::TextureFilter`. A launch takes its layout variant from the bound formats: when every sampled float texture it
  binds is of a 16-bit format, the kernel runs a second layout variant (every sampled float entry filterable, every
  sampler filtering), built from the first one's shader module on the first launch that needs it (a launch of nearest samplers keeps the
  first layout) or by `precompile` for a kernel with a sampler, and cached beside the first (the cache counts it as one miss;
  `PipelineCacheStats::entries` is unchanged). `Error::TextureFilter` stays for a linear sampler in a launch that binds a
  32-bit float texture on such a device, whichever parameter the sampler is used with. No public item changes, and no
  golden, export or precompiled artifact. The prepared, the indirect (`encode_dispatch_indirect`) and the capture paths take the variant too. Open: the generated
  host's `new` still takes the caller's `float32_filterable`. Evidence is on the RTX
  5090 (Vulkan) only; the 890M and the browser are owed.
- Changed (m15.texpaths, M15 item 2 slice T5a, D396; provisional, D344): `HeadlessDevice::encode_dispatch_indirect` takes a kernel
  with texture and sampler parameters. Before, such a kernel was refused with `Error::UnsupportedParameter`; now it is
  checked as every other launch is (a texture's format, device, access and use, aliasing by the identity of texture, mip
  level and array layer, a sampler's device and filter), and the independence rule (`independent_length`, else
  `Error::IndirectBindingLength`) applies to the buffer bindings only, because a texture has no length. The returned
  `EncodedJob` holds the pool lease of every pooled texture the dispatch binds, as `encode_batch`'s does, and the
  samplers of the dispatch reach the bind group. A kernel that was accepted before behaves as before, with one
  exception: samplers given to a kernel that has no sampler parameter were ignored by the plain form and are now
  `Error::BindingCount`, as on `encode_batch` and the debug form (a defect fix). The staged graph
  still refuses a kernel with a texture or sampler parameter. No signature changes. Evidence is on the RTX 5090
  (Vulkan) only; the 890M is owed (D341). Native only, as the call itself.
- Added (m15.dbg1s, step 1d of the debugging finish, stage half, D395; provisional, D344; owner D240): a `gpu_assert!` or a
  `gpu_log!` may stand as a statement in the closure of a `gpu_task!` and in a stage of a `gpu_batch!` (a free stage,
  either closure of a fused pair, a counted stage, an in-place stage, the writer of a deferred target). A handle or
  parameter that only the call names is a capture of the stage, and a read there counts for the in-place, scatter and
  fusion rules like a read in a plain statement. A call that cannot be parsed is `GUST-E0760` or `GUST-E0775`. A
  closure written inside the body still gets `GUST-E0761` or `GUST-E0776`. With the switch unset the call emits nothing, but a handle, a parameter or a view width that only the call
  names is still bound by the stage, so its Slang and content key differ from the stage without the call; `debug = "off";` keeps the assert and log sites only. The kernel that syncs a deferred target stays plain and
  holds no user body. Changed: a `gpu_task!` or `gpu_batch!` stage with an assert or a log is no longer refused as
  `GUST-E0761` or `GUST-E0776`, so code that expected that error now builds.
- Fixed (m15.cntlimit, D394): a counted stage on a device whose `max_compute_workgroups_per_dimension` is below 65535 (an
  adopted device whose caller asked for fewer groups per dimension, or an adapter that grants fewer) now takes the
  bounded launch. Before, its indirect grid (up to 65535 groups along x, written by the GPU) was dropped by wgpu with no
  error and every row stayed 0. The bounded launch is checked and cut by the host like any direct dispatch, or refused
  as `DeviceLimit` when it needs too many pieces. The rule reads the device's own limits, so a device lowered with
  `with_limits` takes the launch a real device with that limit takes (before, it kept the indirect launch). Tested on
  the RTX 5090: an adopted device whose caller asked for four groups, a device lowered to four groups, and 65537 groups
  (y = 2), each against a host reference. `docs/EXECUTION_GRAPH.md` now says, from a measurement on the RTX 5090, what an
  indirect x above the limit does on a device GUST opened and on an adopted one. No public item changes; the 890M half
  is owed.
- Added (m15.texcap, M15 item 2 slice T7, D393; provisional, D344): `capture` of texture and sampler kernels. The generated
  `capture` of a kernel with `Texture2D`, `StorageTexture2D`, `WriteTexture2D` or `Sampler` parameters used to return
  `Error::Unsupported`; it now copies each bound texture whole (the mip level and array layer the call binds) and
  records each sampler, and `run_element`, `run_until` and `run_all` replay the twin over them. New items in
  `gust::capture`: the device traits `CaptureTextures` and `CaptureSamplers`, the stored-bytes struct `TextureBytes`, and
  `Captured::texture::<F>(name)` and `Captured::sampler(name)`; `HeadlessDevice` implements both traits. A sampled texture is held on the twin in the
  32-bit format of its texel type (`Rgba32Float` for `Vec4`, so a sampled `Rgba16Float` texture is read as
  `texture::<Rgba32Float>`); a storage or write-only texture is held in its own format and restored before every run.
  A texture without `COPY_SRC` (an adopted one) is `capture::Error::Read` with `Error::TextureCopyUsage { operation:
  "capture", missing: "COPY_SRC" }` and a hint, before that texture's copy is encoded (a parameter declared before it
  may already have been copied). `trace_element` shows a texture `store` as
  an `untraced` event. One bound is tightened: the generated `capture` of a texture or sampler kernel needs
  `CaptureTextures` (and `CaptureSamplers` with a sampler) of the device, where it needed `CaptureDevice`; a
  buffer-only kernel keeps `CaptureDevice` and its expansion does not change. The doc sentence in the generated
  `capture` changed, so four expansion hashes moved (the `Other` profile of the four twinned kernels). Evidence is on
  the RTX 5090 (Vulkan) only; the 890M is owed. Fixed (m15.texcap2, D397): a direct `CaptureTextures::capture_texture` call
  on a texture with more than one mip level or layer is `Error::TextureSubresource` in every build profile (it was a
  debug assertion, and a release build copied level 0).
- The pinned Slang is now 2026.23.1 (D392; `cargo gust slang install` fetches it; run `cargo gust build` again for a committed
  artifact set, whose reflection records and manifest name the compiler). Measured on the committed Slang sources
  (every fixture and golden entry, compiled to WGSL and SPIR-V with the flags of `check-artifacts`): no output byte
  differs from 2026.22.1 and slangc's own reflection output is identical, so the regenerated sets change only their
  compiler tag and the hashes that follow from it (m15.pin2231).
- Added (m15.texsub, M15 item 2 slice T4, D391; provisional, D344): mip levels and array layers as bindable sub-resources.
  `GpuSubTexture2d<'a, F>` (a borrowed one-level one-layer view of a texture, a `Resource` of kind texture with the level's own
  size), made by `level(k)`, `layer(i)` and `sub(level, layer)` on `GpuTexture2d` and `OwnedTexture2d`; the texture's
  `mip_levels()` and `layers()`; `HeadlessDevice::create_texture_2d_with`, `write_subtexture`, `read_subtexture` and
  `read_subtexture_async`; `Error::TextureSubresource`; `gust::texture::TextureOptions` gains `with_mip_levels` and
  `with_layers` (the type moved to `gust::texture`, and `gust_wgpu::TextureOptions` stays as a re-export);
  `gust::texture::full_mip_levels`; `SamplerOptions::mip_filter` and `with_mip_filter`; and on the twin
  `CpuTexture2dSet` with `CpuDevice::texture_2d_set`, `texture_2d_set_uncleared` and `texture_2d_set_poisoned`. The
  identity of a binding for the aliasing rule is (texture, level, layer): two levels or two layers of one texture are
  not aliases, the same one twice with a write is `Error::AliasedBinding`. A whole chain or array is refused where a
  texture is bound and where it is written or read (`Error::TextureSubresource`), as is `from_texels_on` of one. A linear
  mip filter binds only on a device with `float32-filterable` (`Error::TextureFilter` otherwise). Nothing existing
  changes except the `Debug` text of `SamplerOptions` and `TextureOptions`, which gain fields: a texture with one level
  and one layer behaves as before, its `level(0)` is the texture itself, and
  `SamplerOptions` (`#[non_exhaustive]`) gains a field that defaults to `Nearest`. Evidence is on the RTX 5090 (Vulkan)
  only; the 890M and the browser are owed.
- Added (m15.dbg1d, step 1d of the debugging finish, first half, D390; provisional, D344; owner D240): a `gpu_assert!` or a
  `gpu_log!` may stand as a statement in the body of a `par_for!`. With `GUST_DEBUG=1` it records a site like one in a
  written kernel; with the switch unset the kernel is the one it was. `debug = "off";` removes only the automatic
  checks, so a kernel with an assert or a log stays a debug kernel, and `GUST-E0763` then tells you to remove the
  assert or log. A closure written inside the body still gets `GUST-E0761` or `GUST-E0776`. The closure of a
  `gpu_task!` and a stage of a `gpu_batch!` still refuse both macros in this half. Under `GUST_DEBUG=1` a `par_for!` with
  an assert or a log keeps the limits of a debug kernel even with `debug = "off";`: eight or more storage buffers is
  `GUST-E0762`, a release-profile build and a strict-profile or precompiled build fail to compile, and export mode is
  `GUST-E0763`. Changed texts: `GUST-E0763` for any kernel with a `gpu_assert!` or `gpu_log!` (written kernels
  included) now says to remove it instead of offering `debug = "off"`.
- Added (m15.texshare, M15 item 2 slice T1, D389; provisional, D344): adopting a texture the caller created.
  `HeadlessDevice::adopt_texture_2d::<F>(wgpu::Texture) -> Result<GpuTexture2d<F>, Error>` wraps a
  renderer's target (or a surface texture whose format GUST has; `Bgra8Unorm` and the 8-bit formats are refused as
  `format`) so a kernel can sample, load or store it in the same encoder as the caller's passes. It refuses,
  before any use, a texture whose format is not `F`'s, that is not 2-D, that has more than one sample, mip level or
  layer, that exceeds `max_texture_dimension_2d`, or that has none of `TEXTURE_BINDING`, `STORAGE_BINDING` and
  `RENDER_ATTACHMENT`; the three map to `SAMPLED`, `STORAGE` and `TARGET`. Two new `Error` variants (the enum is
  `#[non_exhaustive]`): `TextureAdoption { check, reason }` for those refusals and `TextureCopyUsage { operation,
  missing }`, returned by `write_texture` and `read_texture` for a texture that lacks `COPY_DST` or `COPY_SRC` (only
  an adopted texture can). An adopted texture never goes to the texture pool. The texture must come from the device
  the `HeadlessDevice` wraps; GUST cannot check it, and a texture of another device of the same adapter was observed to
  panic in wgpu's default error handler at the first bind group. The CPU twin has no adopted texture. Evidence is on
  the RTX 5090 (Vulkan) only; the 890M and the browser are owed. Nothing existing changes.
- Added (m15.fmt16b, M15 item 2 slice F-c', D388; provisional, D344): two texture formats, sampled and render target only.
  `gust::texture::Format` gains `Rg16Float` (two `f16` channels, seen as `Vec2`) and `R16Uint` (one 16-bit unsigned
  channel, seen as `u32`), with the sealed markers `gust::texture::Rg16Float` and `gust::texture::R16Uint` (also in the
  prelude), the const method `Format::has_storage_use`, and the `gust-compute-wgpu` mapping to
  `wgpu::TextureFormat::Rg16Float` and `R16Uint`. `Rg16Float` uses the `f16` rules of `R16Float`. `R16Uint` values above
  65535 are outside its domain: a host write and the CPU twin keep the low 16 bits (D39). Neither format has a storage
  use (wgpu's guaranteed table): `WriteTexture2D` and `StorageTexture2D` of either, and of `R16Float`, are GUST-E0731
  (the text now says the format has no storage use and names the portable choices `R32Float`, `Rg32Float`,
  `Rgba16Float` and `R32Uint`), and a twin texture of
  either created with `STORAGE` is `Error::TextureUse`. The guide's chapter 5 states that a kernel cannot write
  `R16Float`, `Rg16Float` or `R16Uint` on core WebGPU. Evidence is on the RTX 5090 (Vulkan) only; the 890M and the
  browser are owed. No existing signature or accepted program changes; the GUST-E0731 text for
  `WriteTexture2D<R16Float>` and `StorageTexture2D<R16Float>` gains the portable choices.
- Added (m15.texpool, M15 item 2 slice T2, D387; provisional, D344): resident textures with pooled storage. New public items:
  `OwnedTexture2d<F>` (a texture that owns a `DeviceHandle`, as `GpuVec` does: `zeroed_on`, `uncleared_on`,
  `from_texels_on`, `read`, `read_async`, `write`, `as_texture`, `as_wgpu_view`, `as_wgpu_texture`, `width`, `height`,
  `uses`, `format`, `device`, `device_id`, and a `Resource` impl so it binds like `GpuTexture2d`); `TextureOptions`
  (`#[non_exhaustive]`: `new`, `with_uses`, `uses`, `From<TextureUse>`; mip levels and layers come later);
  `TexturePool` (`stats`, `set_max_bytes`, `clear`, `release_idle_size`, the resize call), `TexturePoolStats` and
  `DEFAULT_TEXTURE_POOL_BYTES_MAX`; `HeadlessDevice::texture_pool`; and, on the CPU twin,
  `CpuDevice::texture_2d_uncleared` and the twin-only `CpuDevice::texture_2d_poisoned`. The pool is a field of the
  device beside the buffer pool, keyed by format, size, mip levels, layers and usage bits, with an idle-byte cap (1 GiB
  by default) and least-recently-returned eviction. It serves **uncleared** textures only; a zeroed texture is always a
  fresh creation, is never recycled and is discarded when it drops (`TexturePoolStats::discarded`), so zeroed-only use
  never fills the idle list. No hand-out makes a submission of GUST's own. Reading an uncleared texture before writing it
  is a caller error on the GPU and on the twin, and its contents are unspecified (D39). A `PreparedBatch` now holds the
  lease of every pooled texture it binds, so a texture it can still run is not handed out again, and so does the
  `EncodedJob` of `encode_batch`, `encode_prepared` and `PairedBatch::encode`, which hands the leases to the job of your
  submission (held until that job drops); only a raw pass of your own through `as_wgpu_view` holds nothing, so keep the
  handle until you submit (private changes; no signature changes). Nothing existing changes: `GpuTexture2d` gains a private field only, and `create_texture_2d` behaves as
  before. Evidence is on the RTX 5090 (Vulkan) only; the 890M and the browser are owed.
- Added (m15.tex0, M15 item 2 slice T0, D383; provisional, D344): `GpuTexture2d::as_wgpu_view`, the texture's default view, so a
  render pass of your own can sample a GUST texture or render into it. A texture made with sampled, storage and
  render-target uses serves a kernel and your pass in one frame, one encoder, one submission, no copy (shown for
  `R32Float`, `R32Uint` and `Rgba32Float`; `Rgba16Float` allows the same uses by wgpu's table and is not tested here). The guide's chapter 5 states the order contract: on the encode paths GUST tracks
  nothing across calls and reorders nothing, and the caller's encoder order is the dependency order. Evidence is on the
  RTX 5090 (Vulkan) only; the 890M and the browser are owed. Nothing existing changes.
- Added (m15.t1, M15 item 1, the step-through view of one element, D385; provisional, D344; owner D238, D240):
  `Captured::trace_element(id)` runs one invocation of a captured call on the CPU twin under `GUST_DEBUG=1` and returns
  an `ElementTrace` (each `let`, assignment, store, `if` and `while` condition, statement `match` arm, `for` iteration,
  `return`, `gpu_assert!` and `gpu_log!`, with file, line and column; `Display` text and `to_json()`, whose events carry
  the fields of their kind, then `text`). New public items: the module `gust::trace` (`ElementTrace`, `TraceEvent`,
  `TraceKind`, `TraceValue`, `MAX_EVENTS`, `ARRAY_SHOWN`, and hidden macro support), their re-export from
  `gust::debug`, `ReplayError::NotTraced`, and the hidden `Captured::with_trace`. Values print in one spelling: a
  variant of a module enum prints its name, an array its first 16 elements and then `... (N total)`; the types that
  derive `GpuStruct` or `GpuEnum` implement `TraceValue` under the switch too (a derived type reaches no traced kernel
  today). Limits: a trace shows the twin's values (D39), not the GPU's; `panic = "abort"` cannot keep it; a form the
  walker does not read is one `Untraced` event; a generated kernel, a kernel with workgroup memory or a by-value
  parameter, and a kernel whose portable body is a variant function have no traced copy and return `NotTraced`; a
  `gpu_log!` hole shows the argument's value in the trace's spelling, not converted by the hole's letter; the
  condition of a `gpu_assert!` and the arguments of a `gpu_log!` are evaluated twice in the traced copy. With
  `GUST_DEBUG` unset the macro output is unchanged and no existing signature changes (the library gains the always
  compiled `gust::trace` module, the `#[non_exhaustive]` variant and one field of `Captured`).
- Added (m15.dbg1c, step 1c of the debugging finish, D386; provisional, D344; owner D240): with `GUST_DEBUG=1` the kernels of the
  stages of a `gpu_batch!` (a `gpu_task!` written inside the block included, a counted stage's args kernel and counted
  kernel too) are debug kernels, checked like a written one (`GUST-R0001`, `GUST-R0002`, the user's own line for the
  body), and their reports are read when the frame's submission is waited for, as m15.dbg2b made possible. The opt-out
  is the clause `debug = "off";` in front of the stage's extent, which already parsed. The syncs the batch generates for
  a deferred target (the list's and the spare one) stay plain kernels: they hold no expression of the caller's, and the
  spare one also runs on its own before a resize, in a submission nobody waits for. Fusion under the switch: two stages that the grouping would join are joined
  only when their debug settings are equal, and a pair that would need a ninth storage binding is not joined instead
  of failing with `GUST-E0762` (with the switch unset every grouping decision is today's). `GUST-E0762`, `GUST-E0763`
  and `GUST-E0777` name `debug = "off";` in front of this stage of the `gpu_batch!`. Changed: under the switch a stage
  of a `gpu_batch!` can now fail to build where it built before, for the reasons of m15.dbg1a (a single stage with eight
  or more storage buffers, export mode, a release-profile build, a precompiled or strict-profile build, wasm32 at run
  time), all loud. In `gust-algo`, only a test file changes: `tests/compact_split_flags.rs`, whose two limit-test
  kernels (nine and eight buffers) now say `debug = "off"`. No existing signature or auto trait changes, and with
  `GUST_DEBUG` unset the expansion is the tokens of before.
- Added (m15.dbg2b, step 2b of the debugging finish, D382; provisional, D344): the frame stages of a `gpu_batch!` (a stage
  over a written kernel or a library op's dispatches, a counted stage's counted kernel included; timed frames too) now
  take a kernel built with `GUST_DEBUG=1`. A stage leases its debug buffers once, when the batch is sealed
  (`HeadlessDevice::prepare_list`, `BatchDevice::prepare`, `CountedDevice::prepare_counted`); each frame resets their
  headers before its passes and copies them out after, one staging buffer and one mapping per frame, and the reports
  are read when the frame's submission is waited for (`Submitted::wait`) or completes (`Submitted::finished`). A
  submission is `Clone`: the first waiter reads, and a second waiter returns after that read ends. New public item, a
  defaulted trait method (no existing method changes): `gust::batch::BatchDevice::frame_stages_begin`, which the batch calls
  once per frame before it records the stages; the GPU device overrides it, and a device that does not behaves as before.
  `Error::DebugPath` stays as a variant and only its text changes. The kernels `gpu_batch!` generates for its own stages
  are still `debug = "off"` under the switch. With `GUST_DEBUG` unset nothing changes. No existing signature or auto
  trait changes (compile-time checks of `Send` and `Sync` for `GpuFrame`, `GpuEncoded` and `GpuSubmission` are in the
  crate).
- Added (m15.dbg2c, step 2c of the debugging finish, D380; provisional, D344; owner D240): a kernel built with `GUST_DEBUG=1`
  now runs in the `run`, `dispatch`, `run_indirect` and `dispatch_indirect` nodes of a `StagedGraph`, with
  `execute_graph` and `execute_graph_timed`. Graph validation counts the hidden debug buffer; each execution leases one
  buffer per debug node and binds it in a bind group of its own (a debug node keeps no bind group between executions),
  records the copies after the last node and reads them after the wait the graph already makes, with one mapping per
  execution. One execution is one batch, and a report's `dispatch` is the position of its node among the dispatch nodes
  of the graph. It reuses the detached debug frame of m15.dbg2a. `Error::DebugPath` stays as a variant; its text now
  lists the staged graph among the supported paths, and its rustdoc no longer says graphs refuse. No existing signature changes, and with `GUST_DEBUG` unset, or for a
  graph with no debug kernel, nothing changes.
- Added (m15.dbg1b, step 1b of the debugging finish, D378; provisional, D344; owner D240): with `GUST_DEBUG=1` the kernel of a
  standalone `gpu_task!` is a debug kernel, checked like a written one (`GUST-R0001`, `GUST-R0002`, the user's own line
  for the body). Its reports are read in `Task::dispatch` or in the future `Task::submit` returns, before the values
  come back, through `submit_batch_read` (one extra staging read per call); a fault is not an error. The opt-out is the
  clause `debug = "off";` in front of the shape, which already parsed. The texts of `GUST-E0762`, `GUST-E0763`,
  `GUST-E0777`, the const assert and the second strict-profile check name it for a `gpu_task!`, and the `Error::DebugPath`
  text now says "no `gpu_assert!` or `gpu_log!`". Changed: under the switch a `gpu_task!` can now fail to build where it
  built before, for the reasons listed under m15.dbg1a (release profile, eight or more storage buffers, export mode,
  precompiled or strict profile, wasm32 at run time), all loud. The stages of a `gpu_batch!` (a `gpu_task!` written
  inside the block included) still carry `debug = "off"`. With `GUST_DEBUG` unset the expansion is the tokens of before.
- Changed (m15.capdbg, M15 item 1, D379; provisional, D344): with `GUST_DEBUG=1` the generated `capture` of a debug kernel now
  accepts the call, so `run_element` and `run_until` replay a debug kernel on the CPU twin (they were refused with
  `Error::DebugPath` for every debug kernel). The call check leaves the kernel's hidden debug buffer out, because a
  capture launches nothing: no buffer is leased, no report is made and nothing is dispatched. Every other mistake keeps
  its error (a wrong kind, length, access or device gives what `submit_batch` gives, and a wrong count is
  `Error::BindingCount`). A replay of a debug kernel makes no GPU fault report and opens no log scope. No signature
  changes, `Error::DebugPath` stays as a variant, and with `GUST_DEBUG` unset nothing changes.
- Added (m15.dbg2a, step 2a of the debugging finish, D376; provisional, D344): a kernel built with `GUST_DEBUG=1` now runs on
  `HeadlessDevice::submit_batch_read`, `encode_batch_read` (the reports are read by `PendingRead::wait` or `finish`, after
  the values), `encode_dispatch_indirect` (read at the job's wait, dispatch index 0) and `dispatch_batch_timed` (the
  copies come after the last pass, so `gpu_elapsed` covers the instrumented passes only and timings under the switch
  measure the instrumented kernels). Each adds one copy per debug dispatch and one mapping per call. Changed: the device keeps at most 4096
  untaken debug reports and drops the oldest of an earlier batch past that, never one of the batch being read (it
  was unbounded); the first dropped report that held a fault or log lines prints one line to stderr. New public item:
  `HeadlessDevice::debug_reports_dropped()`. `Error::DebugPath` stays as a variant and only its text changes (it lists
  the new paths); staged graphs and the stages of `gpu_task!` and `gpu_batch!` frames still refuse a debug kernel. No
  existing signature changes, and with `GUST_DEBUG` unset nothing changes.
- Added (m15.dbg1a, D377; provisional, D344; owner D240): with `GUST_DEBUG=1` the kernels that `par_for!` and `#[gpu_fn]`
  generate are debug kernels, checked like a written kernel (index and zero-divisor faults, `GUST-R0001` and
  `GUST-R0002`, with the user's own line for the body and for the `#[gpu_fn]` function; the scaffold's accesses are
  checked too). New opt-outs: the clause `debug = "off";` in front of a `par_for!` loop (also parsed in front of a
  `gpu_task!` and a stage of a `gpu_batch!`, where it does nothing yet) and the argument `#[gpu_fn(debug = "off")]`, at
  top level and inside a `#[gpu_module]`; a malformed one is `GUST-E0764`. With the switch unset the generators emit the
  tokens they always did. `GUST-E0762`, `GUST-E0763`, `GUST-E0777` and the text of the debug-assertions const assert
  name the generator's spelling (a written kernel with no `gpu_assert!` or `gpu_log!` gets the same advice naming
  `#[kernel(debug = "off")]`), a second compile-time check beside the strict-profile check names the opt-out
  (`gust::profile`'s own text is unchanged), and the texts of `Error::DebugPath` and `Error::DebugUnsupported` name the
  generator spellings. Changed: under the switch a `par_for!` or `#[gpu_fn]` kernel can now fail to build where it built
  before: a release-profile build, a `par_for!` with eight or more storage buffers, export mode, a precompiled or
  strict-profile build, and a wasm32 build at run time, all loud. `gpu_task!` and `gpu_batch!` kernels still carry
  `debug = "off"`.
- Added (m14.helpers1, S1 and S2, D373; provisional, D344): with `GUST_DEBUG=1` the zero-divisor check (`GUST-R0002`) now covers
  an integer `/`, `%`, `/=`, `%=` or `rem_euclid` with a divisor that is not a literal inside a helper function, a
  method, a closure and a helper of a shared `lib` module that a kernel reaches, a differentiable helper included. A fault
  there names the helper's own line, not the call's, and the element of the invocation, read from a private global that
  the kernel's entry stores. The reader of helpers is a superset by identifier (a local variable named like a helper can
  make its kernel a debug kernel), and the macro refuses with the new GUST-E0777 (an invariant that cannot fire today) if the real call graph reaches a function that the reader missed.
  Changed: a kernel that only reaches such a divisor is now a debug kernel (it takes the debug buffer, so it counts against
  the eight storage buffers, GUST-E0762, and is refused in export mode, GUST-E0763, unless it says `debug = "off"`); a
  `pixel` kernel that reaches one is GUST-E0765 naming `debug = "off"`, and both messages name the helper and its line;
  the site ids of such a kernel are shifted (a helper's sites come first); `DebugSite::file` of a site in a `lib` module
  in another file names that file; `AssertSite` (macro-internal) gains a `file` field. With `GUST_DEBUG` unset nothing
  changes, and a debug kernel with no reachable helper site has the Slang it had. No public item or signature changes.
  Cost, builder-reported on one RTX 5090 (not a promise): 1.22 at 2^20 elements for a kernel with 13 sites, 1.35 to 1.56
  at 2^16 and 256 for a deliberately heavy helper chain (`docs/SEMANTICS.md` section 20).
- Added (m14.g4log, steps 2a to 2d, D369, D370, D371, D238, D240; provisional, D344): `gpu_log!("cell {u} at {f2}", cell, position);`, a
  bounded `printf`-style line recorded from a kernel under `GUST_DEBUG=1` (holes `{u}` `{i}` `{f}` `{x}` and the vectors
  `{u2}` to `{f4}`, at most four argument words, 4096 lines per dispatch; nothing is emitted with the switch unset). New
  codes GUST-E0775 (malformed `gpu_log!`) and GUST-E0776 (`gpu_log!` outside a kernel body), and the run-time texts
  GUST-R0004 (log lines dropped past 4096) and GUST-R0005 (faults dropped past the 16 records; it replaces "(N more not
  recorded)"). New public items: `gpu_log!` (in the prelude), `gust::debug::{DebugLogLine, DebugLogSite, LOG_CAPACITY,
  LOG_WORDS, LOG_BUFFER_WORDS, LOG_ARGUMENT_WORDS, header_with_logs, initial_words_with_logs, decode_with_logs}`,
  `KernelDescriptor::debug_logs`, and the `DebugReport` fields `logs` and `log_attempts` with `has_logs()`. Changed:
  `DebugReport` is now `#[non_exhaustive]`, which breaks downstream code that builds it with a struct literal or
  matches it exhaustively; its headline says "assertion failure(s)" only when no fault was dropped and every recorded
  fault is an assert, otherwise "fault(s)" (a dropped fault may be an index or a divisor fault). Known cost: a log
  lease takes a 256 KiB pool class for the 131,616 bytes (about 129 KiB) it needs, and each frame creates an unpooled
  staging buffer of that size for each log lease; reading a log dispatch costs the host about 0.1 ms at 256 elements and
  0.4 to 0.7 ms at 2^20 elements (mostly the decode of 4096 lines). The host twin evaluates the arguments of a `gpu_log!` always; the
  GPU evaluates them only under the switch, so an argument with a side effect is not portable
  (`docs/SEMANTICS.md` section 20).
- Added (m14.g4log, step 2d, D369, D240; provisional, D344): the CPU twin of a kernel with a `gpu_log!` records its lines under
  `GUST_DEBUG=1` in a bounded sink (the same 4096-line capacity, drop count and GUST-R0004 text as the GPU's), read with
  `CpuDevice::take_debug_reports()` as the GPU's are with `HeadlessDevice::take_debug_reports()`; for a race-free kernel
  with up to 4096 lines the GPU's and the twin's lines are equal in text and order. New public items:
  `CpuDevice::take_debug_reports` and `CpuDevice::debug_reports_dropped` (the process keeps at most 256 twin reports,
  oldest dropped). With the switch unset the twin is unchanged (`docs/SEMANTICS.md` section 20).
- Changed (m14.e0765, D368, D240; provisional, D344): under `GUST_DEBUG=1` a `pixel` kernel with an automatic check site
  (an index into a storage buffer other than the write of its output at its own index, which is in bounds by
  construction; any divisor that is not a literal, since the macro sees no types: in a grid kernel a float division is
  wrapped but never records a fault) is now the compile error GUST-E0765 naming `debug = "off"`, instead of building silently
  uninstrumented; with `debug = "off"` it builds as a plain kernel, and a pixel kernel with no site is the kernel of the
  build without the switch. With the switch unset nothing changes.
- Documented (m14.g1doc, D364, D366, D367; provisional, D344): chapter 3 of the `gust` guide has a section "Sharing code
  between modules" for `#[gpu_module(lib)]` and `#[gpu_module(include(..))]` (GUST-E0771 to GUST-E0774), with a compiled
  example.
- Changed (m14.g3fault, D365; provisional, D344): `gust::debug::DebugFault` is now `#[non_exhaustive]` and gains the fields
  `kind: FaultKind` and `args: [u32; 2]`, which breaks downstream code that builds it with a struct literal or matches
  it exhaustively; `DebugReport`'s clean text is now "no fault recorded" (it was "no assertion failed"), and its
  headline says "fault(s)" when a fault is not an assert. A kernel built with the switch on and no `gpu_assert!` may now
  be a debug kernel, so `Error::DebugPath` and GUST-E0762 and GUST-E0763 can name kernels they did not before.
- Added (m14.g3fault, D365, D240; provisional, D344): with `GUST_DEBUG=1` an indexed access of a storage buffer in a kernel's
  own body (not every one: see the limits in `docs/SEMANTICS.md` section 20) is checked against the buffer's length
  (`GUST-R0001`) and every integer `/`, `%`, `/=`, `%=` and `rem_euclid` with a divisor that is not a literal against
  zero (`GUST-R0002`), record then run unchanged, so a kernel needs no `gpu_assert!` to be a debug kernel. New public
  items: `gust::debug::FaultKind`, and the fields `kind` and `args` of `DebugFault` (now `#[non_exhaustive]`); the
  `debug = "off"` option of `#[kernel(..)]` (GUST-E0764 for any other form) turns the automatic checks off for one
  kernel; a `pixel` kernel is not instrumented. The kernels that `par_for!`, `gpu_task!`, `gpu_batch!` and `#[map]`
  generate carry `debug = "off"`. Helpers, closures and methods were not instrumented here (their divisors are since
  m14.helpers1, above). With `GUST_DEBUG` unset nothing
  changes; a kernel built with the switch on that had no assert now gets the debug buffer, so it counts against the
  eight storage buffers (GUST-E0762) and is refused in export mode (GUST-E0763) unless it says `debug = "off"`.
- Added (m14.g1inc, step 2a, D364, D240; provisional, D344): shared GPU modules within one crate. `#[gpu_module(lib)]` marks a
  module of shared items with no kernel, and `#[gpu_module(include(crate::path::common))]` makes an importer module whose
  kernels use them: the Slang is made from both, the Rust output imports the shared items (`use ..::*;`) instead of
  repeating them, and the line table of an importer names the shared file (the `m14.g1map` table). One `include(..)` per
  module in this stage; the path starts with `crate` (a `self::` or `super::` path is refused), and the shared items an
  importer uses must be `pub` or `pub(crate)`. New codes GUST-E0771 (a sharing option this stage does not take) and
  GUST-E0772 (a `#[kernel]` or `#[variant]` in a `lib` module).
  The two options and the two hidden helper macros `gust::__gust_import!` and `gust::__gust_refused!` (`#[doc(hidden)]`)
  are provisional. A module with neither option expands exactly as before: every golden, record and artifact is
  byte-identical.
- Added (m14.g1inc, step 2b, D366, D240; provisional, D344): a shared `lib` module is checked as the importers will read it.
  GUST-E0773 refuses an attribute outside `doc`, the lint levels, `derive`, `repr`, `#[pad]` and `#[differentiable]`
  (`cfg` and `cfg_attr` included) and a `$` in a `lib` module; GUST-E0774 refuses an importer item with the name of a
  shared item, at the importer's item. A `#[pad]` struct of a `lib` module is padded and laid out for a constant buffer
  there, so an importer's `Uniform<T>` of a shared `#[pad]` struct works, and using one as a storage element is
  GUST-E0219. A `Uniform<T>` of an unmarked shared struct has no compile-time Std140 check (unlike a plain module) and
  fails only at `create_uniform` at run time: mark it `#[pad]` in the lib. The export record's file of a body is the
  first entry of the table the descriptor's `source` is made from, and two different files that record to one name no
  longer share a table entry (the second file's lines are dropped, as those of a file with no safe path are).
- Added (m14.g1inc, step 2c, D367; provisional, D344): `cargo xtask check-share`, the rebuild and diagnostics check of shared
  modules on the fixture workspace `tests/share` (cargo only, no GPU): an edit of a shared helper changes the content
  key of both importers and recompiles only the fixture's crates, a comment-only edit that moves no line leaves the keys
  equal, and a construct GUST refuses, or a type error rustc finds, in the shared file gives one error at that file and
  token. `GUST_DEBUG=1`: an importer kernel of a shared module is a debug kernel (one runs under the switch in
  `tests/debug_assert.rs`); the divisors in the helpers of a `lib` module are checked since m14.helpers1, above
  (`docs/SEMANTICS.md` section 20). No public item or signature changes.
- Changed (m14.prepdbg, D363): a kernel built with `GUST_DEBUG=1` may now be in a prepared batch: `prepare_batch`,
  `encode_prepared`, `submit_prepared` and `PairedBatch` accept it instead of refusing it with `Error::DebugPath`
  (additive, as D355 amended D313). The prepared batch leases the debug buffers once and keeps them until it is
  dropped; each frame resets the headers inside its own commands and reports its own faults, with a batch number per
  frame (`DebugLaunch`). `submit_prepared` blocks and reads, as `submit_batch` does; `encode_prepared` reads at the
  job's `wait`. No public item or signature changes; nothing changes with `GUST_DEBUG` unset.
- Added (m14.g1map): the line table of a kernel body can name more than one Rust file, so a body that includes a shared
  module can map its Slang lines to several files in compile diagnostics (`#line` directives of the compile copy, on the
  compile and both reflection paths) and in the source map. The macro emits no second file yet: that comes with the
  include slice (g1.inc), so today every body has one file and the new table is empty. New public items:
  `gust::FileLine` (with `FileLine::new`), `gust::SourceFiles` (with `SourceFiles::new` and `SourceFiles::NONE`),
  `KernelDescriptor::source_files` and `KernelDescriptor::with_source_files`; both types are `#[non_exhaustive]` and
  every item is provisional (D344). `SourceOrigin`, `LineSpan` and every existing signature are unchanged, and `source`
  of a multi-file body holds the own-file lines only. The export record is schema 7 for such a body (`source.files` and
  a fourth number per line, read by `cargo gust`; schemas 1 to 6 are written exactly as before), and the source-map
  sidecar stays schema 2 with an optional `rust_file` on a segment whose file differs. The `par_for!` call-site sidecars
  (schema 2) stay single-file. Nothing changes for a body from one file: every golden, record and artifact is
  byte-identical.
- Changed (m14.drain, D361): under `GUST_DEBUG`, the debug buffers of a batch are read back with one staging
  buffer and one map: their copies ride in the batch's own submission (`submit_batch`, `dispatch_batch`) or in
  the caller's encoder (`encode_batch`), instead of one submission and one map per buffer. No public item changed.
- Added (m14.devlost, D360; provisional, D344): a lost device is a GUST diagnostic. `Error::DeviceLost { reason, message }`,
  `gust_wgpu::DeviceLostInfo`, `HeadlessDevice::lost` and `HeadlessDevice::note_device_lost` are new. A device GUST
  opens records its loss (a device-lost callback installed at open); the launch, `submit_batch`, `encode_batch`,
  prepared-batch, `create_zeroed_buffer`, `create_uniform`, `create_indirect_buffer`, `try_create_typed_buffer`, pool
  and texture-readback allocation, upload (`write_typed_buffer`, `write_uniform`), `execute_graph` and
  `read_typed_buffer` calls then return `DeviceLost` before any wgpu call. The waits of jobs, timed batches, graphs,
  timestamp reads, one-shot dispatches, the pool reclaim, batch frames and pending reads, and the typed readback poll
  once after a failure and return it when the loss is recorded (a typed readback whose map fails after that poll too);
  the waits of `GpuVec` and other pooled readbacks, texture readbacks and `inspect` keep `Poll`/`Map`.
  `create_typed_buffer` cannot return an error: on a lost device it panics with GUST's text (with empty `values` that
  panic is new). An adopted device gets no callback from GUST on native: forward yours with `note_device_lost`, or its
  failures stay `Error::Poll`. wgpu-core runs the `Destroyed` callback from a device poll, and only once the queue is
  empty, so a loss that no poll has seen yet still reads as `Poll`, and on an RTX 5090 a `read_typed_buffer` or timed
  launch made in that state panics inside wgpu (`map_async` on an already invalid staging buffer); a concurrent poll
  that has taken the callback but not yet run it can also leave a failed wait as `Poll`. The browser path is
  unverified until a `check-web` run (owed). Nothing else changes.
- Changed (m14.indlen, D357): a binding of an indirect dispatch (`encode_dispatch_indirect` and the staged graph's
  `dispatch_indirect` and `run_indirect`) that is not bound with `independent_length()` is
  `Error::IndirectBindingLength` whatever the buffer's length, after the kernel checks and the binding count and
  before the binding's kind, layout, device, access and aliasing checks; before, only a one-element buffer was, and
  any other length was `Error::BufferLength`.
- Added (m14.hostcost, D356): the `gust-wgpu` example `hostcost` times on the host `encode_batch`, `encode_prepared`,
  `submit_batch` and `submit_prepared` against a plain wgpu pass. No library change.
- Added (m14.assertbatch, D355): `gpu_assert!` kernels built with `GUST_DEBUG=1` can be any number of the
  dispatches of `HeadlessDevice::submit_batch`, `dispatch_batch` and `encode_batch`, each with a debug buffer of its
  own. `gust_wgpu::DebugLaunch` (the report of one dispatch with its dispatch index and batch number) and
  `HeadlessDevice::take_debug_launches` are new; `take_debug_reports` is unchanged. A job from `encode_batch` reads its
  reports in `WgpuJob::wait` (or a `wait_timeout` that returns `Complete`), and a job dropped without it loses them;
  an `EncodedJob` dropped before `submitted` retires its debug buffers. `Error::DebugBatch` is no longer returned (the
  variant stays); the prepared batches, the read-back batches, `encode_dispatch_indirect`, the timed batch and staged
  graphs still refuse a debug kernel with `Error::DebugPath`. Nothing changes with `GUST_DEBUG` unset. The items are
  provisional (D344).
- Added (m14.indenc, D354): `HeadlessDevice::encode_dispatch_indirect` records one indirect compute dispatch
  of a kernel into the caller's `wgpu::CommandEncoder` (native only), with the workgroup count read on the GPU from three
  `u32` words at a byte offset of a buffer another kernel wrote: a `GpuVec<u32>` created with `RenderUse::INDIRECT`, or a
  buffer from `create_indirect_buffer`. It returns the `EncodedJob` of `encode_batch`. `Error::IndirectArgsRange` is the
  refusal of a misaligned or out-of-range offset. No existing signature changes and the staged graph still takes only
  `create_indirect_buffer` buffers, but the text of `Error::IndirectArgsLayout` is extended to name the new form; the
  items are provisional (D344).
- Added (m15.adsupport, D353): `#[differentiable]` on a plain helper of a `#[gpu_module]` writes the helper as
  `[Differentiable]` Slang with `[MaxIters(n)]` on its literal-range loops, so slangc can differentiate it. There
  is no Rust gradient call yet. New diagnostics GUST-E0770 and GUST-E0818. Provisional (D344).
- Internal tooling (m14.e6speed): `check-precompiled`'s E6 step builds in two target directories (one debug, one
  release) instead of six, in an order that keeps each `GUST_PROFILE` value together, so after a change to the macro
  crate or its dependencies the proc-macro is rebuilt three times (debug, release, and release for the workspace case
  E6i, whose root workspace hashes it differently) instead of six; every case, its flags and its expected text are
  unchanged.
- Internal tooling (m14.e6time): each `cargo check` of `check-precompiled`'s E6 step prints its wall seconds after
  the existing line, so a gate log shows which checks carry a rebuild.
- Added (m14.bin1, D351): `gust_algo::bin::BinPlan` sorts items into cells by a `u32` key on the GPU (clear, count,
  exclusive scan, scatter), with gather forms that carry a `u32`, `i32` or `f32` payload, and the kernels are in
  `gust_algo::bin_kernels`. Keys outside the cell range are skipped; the order inside a cell is unspecified.
  Nothing existing changes; the items are provisional (D344).
- Added (m14.dbuf, D349): a batch can be prepared once and then encoded or submitted every frame with
  `HeadlessDevice::prepare_batch`, `encode_prepared` and `submit_prepared` (`gust_wgpu::PreparedBatch`);
  `gust_wgpu::PairedBatch` alternates two prepared halves, and `gust::DoubleBuffer` holds ping-pong state. GUST's
  checks, pipelines and bind groups are built once; wgpu still records the compute passes each frame. Nothing
  existing changes; the items are provisional (D344).
- Added (m14.renderuse, D350): `RenderUse` (`NONE`, `VERTEX`, `INDEX`, `INDIRECT`, combined with `|`), and
  `GpuVec::from_slice_with_use_on`, `GpuVec::zeroed_with_use_on` and `GpuVec::render_use`. A vector created with a
  render use can be bound directly as a vertex buffer, an index buffer or the arguments of an indirect draw in a render
  pass of the caller, with no copy; the buffer pool keeps one idle list per usage. Nothing existing changes; the items
  are provisional (D344).
- Added (m14.fmt16, D352): the 16-bit float texture formats. `gust::texture::Format` gains `R16Float` and
  `Rgba16Float`, with the sealed markers `gust::texture::R16Float` (texel `f32`) and `gust::texture::Rgba16Float` (texel
  `Vec4`), also in the prelude; the sealed `TextureFormat` gains the provided methods `quantize`, `encode` and `decode`.
  A kernel and the host see `f32` lanes and the texture stores `f16`; the CPU twin quantizes on every write and store.
  Both formats are sampled and render targets; `Rgba16Float` is also write-only storage (`WriteTexture2D<Rgba16Float>`),
  while `R16Float` has no storage use (GUST-E0731 for `WriteTexture2D<R16Float>`, `Error::TextureUse` for a texture
  created with `STORAGE`). A linear `sample` of a 16-bit texture needs `float32-filterable`, as for any float texture.
  `TextureFormat::BYTES` now means the size of one stored texel, which is half of `size_of::<Texel>()` for the two new
  formats. A storage parameter whose format the device cannot bind is refused with `Error::TextureFormat` when the
  kernel is compiled or precompiled. No existing signature changes, and `BYTES` keeps its value for the nine 32-bit
  formats; the items are provisional (D344).
- Internal tooling (m14.rsuite, m14.rsuite2; D335, D336): `cargo xtask test --suite GpuRoute` runs the
  `gust-compute-wgpu` tests with the `spirv-route` feature and the route required on a real GPU, with its own pin of
  passed, ignored and result-line counts. It runs only when named: not in the Gpu suite, `--suite Full`, `check-full` or
  CI. The `gust-algo` half of the route tests is left out. The suite builds only the library and test targets and names
  the adapter with the feature off, so it alternates with the Gpu suite in one target directory without a rebuild.
- Fixed: on the SPIR-V route (the `spirv-route` feature), a dynamic index into a `Workgroup<[T; N]>` parameter whose
  name GUST renames for Slang (a name of a Slang built-in such as `max`, `min` or `dot`) was not clamped to the array
  length, so an index past the end read or wrote outside the array instead of reaching the last element as on the WGSL
  route; it is clamped now, like every other workgroup array. Without the feature nothing changes (m14.wgname, D334).
- Changed: `^` and `^=` are emitted as the plain operators, and the `__gust_xor` and `__gust_xor_assign` helpers are
  gone, because the pinned Slang (2026.22.1) writes `^` on `bool` as `!=` in its WGSL. Every kernel of a module that uses `^` or `^=`
  anywhere (a helper function counts) is a few lines smaller and its generated Slang text changes, so its content key
  changes: run `cargo gust build` again under the strict profile to refresh the committed precompiled artifacts. A
  `bool ^` needs slangc 2026.22 or newer; the release/0.1 line (2026.20) keeps the helpers (m14.xorrm, D333). The fused chain kernels' text changes too, after the readings of D320 and D332, which timed the kernels with the helper; no timing is claimed for the new text.
- A `fuse(on);` chain of `u32` or `i32` stages drops the store of the first result when nothing after the pair
  mentions it in code or in a string literal (m14.pfcm2). Such a block gets a different fused kernel, so under the
  strict profile it needs `cargo gust build` again. The report line reads `fused chain: a->b, first result not stored`;
  the first buffer is still allocated and bound and the member fallback still works. A block that returns or later
  reads the first result expands as before. An `include!` under another name or inside another macro, or a name that
  a proc macro builds, is not seen: rustc refuses the block, or an earlier binding of that name is read. An `f32`
  chain keeps its store: without it the fused kernel contracted across the stage boundary on the RTX 5090 (288 of 1000
  rows differed for a sum). Measured as built (D332), on the RTX 5090 only, `u32` columns: at 2^24 rows the GPU time of
  a light pair with the store dropped read 0.73 of the same pair with the store kept (seeds 0.714 to 0.742) and 0.99
  for a pair of 64-step stages. This is GPU time of the pass, not a frame, host or end-to-end time; the Radeon 890M is
  not measured.
- Fixed: a comparison of arrays in a `gpu_assert!` condition where one side is a `Workgroup<[T; N]>` parameter is
  refused with GUST-E0811 with `GUST_DEBUG` off as well, under the `spirv-route` guards, with the text the switch-on
  build gives; before, only the switch-on build refused it (m14.wgcmp, D331). No accepted program's output changes;
  a guarded program that compared a Workgroup parameter whose name the emitter renames (for example `max`) now gets
  the macro's refusal instead of a later one.
- Changed: the hidden generated host code (`render_wgpu_source`) takes a `wgpu::BufferBinding` for every buffer
  parameter instead of a `&wgpu::Buffer`, so a pooled `GpuVec` passed as `vec.as_buffer().as_binding()` shows a kernel
  its live length as `arrayLength`, not its size class (m14.arrlen, D330); a uniform or a raw exact-size buffer passes
  `as_entire_buffer_binding()`.
  The generated text is not compiled or run in the repository.
- Docs and a test (m14.s2f2d, D329): the plans of `gust-algo` (`ReducePlan`, `ScanPlan`, `CountPlan`) say that runs
  appended from one plan may be in flight together and behave as if they ran in the order they were submitted, and a
  GPU test submits four runs of one plan before waiting for any; no behaviour change.
- Tests only (m14.tmaw, D328): the browser page of `web-vector-add` runs the `map_async` of a function with a
  tuple result (the run D319 owed), and a GPU test observes `a * b + c` as fused, unfused or rounded to the other
  neighbour (D326); no library or emitter change.
- Internal tooling (m14.gsb1, D327): `cargo xtask test --suite Unit` and `--suite Slangc` take `--skip-bench`, which
  leaves out the four steps of the benchmark workspace `bench/`, and `--only-bench`, which runs only them.
- `map` with several outputs, slice 2 (m14.mapmo2, D324): under `GUST_PROFILE=cpu` a map whose function
  returns a tuple now runs in parallel chunks of the output like a plain result, with the same `GUST_CPU_THREADS` rule
  and errors and the same lowest-index panic rule; each chunk writes element `i` of every output at once and the
  pieces are unzipped into one `Vec` per element (one extra copy, `cpu` profile only). The values are the ones one
  thread gives. CPU path only: the Radeon 890M and every GPU path are not involved, and no speed is claimed.
- Changed: `gpu_assert!` closes four of its open limits (m14.g3a2, D323). A condition that leaves itself with `return`,
  `break` or `continue` (`gpu_assert!({ if c { return; } true })`) is refused by name, GUST-E0760, with the switch on or
  off; before, the switch off accepted it and the twin returned from the function. Any other condition that the
  switch-on build refuses (a block, whatever it holds, an `if` that gives a value, a comparison of arrays) is now
  refused the same way with the switch off, with the same code and text (GUST-E0811); a macro as the whole condition
  is GUST-E0313 in both builds. One array is not seen with the switch off: a `Workgroup<[T; N]>` parameter under the
  `spirv-route` guards. GUST-E0761 (an assert in a closure of a generic kernel) and GUST-E0762 (no binding left) raised
  inside an instance already named it since D315; that is now pinned by tests next to a hand-written kernel that
  keeps its plain text. The host `assert!` twin of an asserting kernel now runs in the Unit suite, and the closure refusals of
  GUST-E0761 (`par_for!`, `gpu_task!`, `gpu_batch!`) have `check-ui` fixtures. The switch-off build emits what it did
  before; only a condition it used to accept and the switch-on build refuses is a new error.
- Internal tooling (m14.gsp1, D321): `cargo xtask check-cpu` builds the test binaries of all its packages in one
  cargo call before the counted runs.
- Added the `chain` command to `gust-bench` and read the built `fuse(on);` chain with it (m14.pfcm1b, D320). Measured
  as built, on the RTX 5090 only, `u32` columns: at 2^24 rows the GPU time of the fused pair read 0.84 of the block as
  written for a light pair (seeds 0.826 to 0.851) and 0.98 for a pair of 64-step stages. This is GPU time of the pass,
  not a frame, host or end-to-end time; `f32` chains were not timed and the Radeon 890M is not measured.
- `map` with several outputs, slice 1 (m14.mapmo1, D319): a `#[gpu_fn]` function, free or inside a `#[gpu_module]`
  module, may return a flat tuple of 2 to 8 elements, each an element a single result may be (`f32`, `i32`, `u32`,
  `bool`, a vector or matrix buffer element, and a struct of the module). One kernel runs the function once per
  element and stores element `i` of the tuple into output buffer `i`. `map`, `map_on`, `map_async` and `map_on_async`
  return a tuple of `Vec`s in tuple order (`bool` stays `bool`), `map_gpu` and `map_gpu_on` a tuple of resident
  `GpuVec`s that the next map takes without a round trip; a failed call returns `Err` and no partial tuple. A nested
  tuple, a 1-tuple, more than 8 elements, a tuple parameter and a `&mut` out parameter are GUST-E0714; the refusals of
  a result element are worded per element. A single result is unchanged, byte for byte in its Slang. Under
  `GUST_PROFILE=cpu` a tuple map runs on one thread (the parallel chunks of several outputs are not built yet); the
  values are the same. Run on the GPU (RTX 5090) equal to the CPU twin and to a host reference; the Radeon 890M half
  and the browser run of a tuple `map_async` are owed.
- Encoded frames stop re-recording every parameter (m14.s2cs, D318): a frame recorded into a caller's encoder
  (`FrameRun::encode`) used to record again, in every later frame, the extent records of each parameter that an encoded
  frame had set, until a frame made by `submit` cleared the list. Now the parameters of a reported frame are recorded
  again only until the epoch word of that frame, or of a later one, says that its encoder ran; the device is asked
  without waiting (on the CPU twin the answer is known at the next frame, on the GPU a few frames later). A stream of
  encoded frames that reserves no ticket and reads through a `View` therefore stops recording parameters it has
  already put on the device. A frame that was dropped or failed needs a frame after it, and a refused one is never
  confirmed. New provided, hidden method `BatchDevice::encoder_ran` (default `None`: the stale parameters are then
  recorded in every frame, as before, and up to four submissions are kept alive). `FrameRun::encode` and `submit` may
  now poll the device (at most one non-blocking poll per watched frame), which runs the mapping and work-done
  callbacks of other users of the device on the calling thread. Behaviour change: a dropped or refused encoder that is
  submitted after a later frame was begun (which breaks the order rule of D258) can now leave a parameter wrong until
  its next `set`; the next frame no longer repairs it. Speed: on the RTX 5090, dev profile: 8 stale stages cost 1.79 ms
  against 0.97 ms per frame with the fix, 32 stages 4.64 ms against 1.64 ms; not slower than a stream that uses
  `submit()` (nine rounds, median ratio 1.023 and 0.994, bound 1.03); the Radeon 890M half is owed.
- The generic form of a read-only column group (m14.c1g, D317): a generic kernel with an instance list may take `keys:
  Columns<K>` with `K` a type parameter (also spelled `gust::Columns<K>`). Each instance is lowered as the kernel
  written by hand over its own struct, so `place_a(K = KeyA)` and `place_b(K = KeyB)` bind the columns of `KeyA` and of
  `KeyB`, in the same Slang, byte for byte, as the hand-flattened kernels. `K` nested in another type (`Columns<[K;
  N]>`, `Columns<Option<K>>`) stays GUST-E0114, and an instance whose struct a group cannot hold (also `RWColumns<K>`)
  is GUST-E0129 with the text of the non-generic form, ending in the suffix of every instance error (m14.g1d, D315):
  ``(in instance `x` of the generic kernel `g`: K = T)``. The messages of a hand-written kernel are unchanged, with no
  suffix. One exception: `let c: Columns<K>` (or `RWColumns<K>`) in the body of a generic kernel stays GUST-E0114, where
  a hand-written kernel gets GUST-E0129 for the same line. A column that a kernel never reads is allowed to be unused on
  the generated column parameter only (`#[allow(unused_variables)]`, no effect on the Slang), so the user's own unused
  names in a kernel with a group warn as they do in a hand-written one. Run on the GPU (RTX 5090) bit-identical to the
  CPU twin and to the hand-flattened kernels; the Radeon 890M half is owed.
- Changed: `fuse(on);` in `gpu_batch!` now also groups a chain (m14.pfcm, D316). An adjacent pair of free stages where
  the second reads the first one's result at its own index, with a `u32`, `i32` or `f32` first result, runs as one
  kernel that keeps the first value in a register and still stores it; the first result stays a result. A block that had
  such a pair gets a new fused kernel and, under a strict profile, needs its artifact (`cargo gust build`).
  `fuse(auto);` keeps a chain as written and says why in `cargo gust fusion` (a chain has no measured bound);
  `fuse(off);` and a block with no clause are unchanged. Measured as built (m14.pfcm1b, below), on the RTX 5090 only,
  `u32` columns; the Radeon 890M is not measured, so chains have no default and no row bound. For an `f32` chain
  the fused kernel was read equal to the stages as written, bit for bit, on the RTX 5090 (slangc 2026.22.1) for the
  tested shapes (`p + z`, `p - z` and `p * w + z` over a producer that ends in a product); that is not promised on
  another adapter, driver or compiler, and slice 2, which drops the kept store, must read `f32` again. In this
  repository the W-rows cell of `gust-bench` (`fusion`, Form W) now runs `rev` and `gathered` as one kernel in its
  `fuse(on);` arm: three passes where earlier readings (D299, D307) measured four. Its W-frames cell is unchanged.
- An error raised while an instance of a generic kernel is expanded (the classifier, the Slang emitter, the descriptor,
  the twin) now names the instance, its generic kernel and its type map, as the validator's errors do (m14.g1d, D315);
  the text of every other error, and the Slang, descriptors and artifacts of every kernel, are unchanged.
- A read-only column group in kernels (m14.c1, D314): a parameter `keys: Columns<K>`, with `K` a struct of the module,
  is lowered by the macro to one read-only buffer per field of `K`, named `{param}_{field}` in field order (`keys_hp`,
  `keys_ty`), and read as `let k: K = keys[i];`, `keys[i].field` or `keys.len()` with an index that is a local name, a
  literal or a field path. The lowered kernel is the hand-flattened kernel (same Slang, byte for byte), and a view
  struct binds exactly the columns it names.
  A column is a 32-bit scalar, a buffer-layout vector or matrix, or a struct of the
  module (`bool` and enums are refused). A macro that names the group, such as `gpu_assert!(keys[i].hp < 64u32)`, is
  refused: read the column into a local first. New code GUST-E0129 for the column group errors (a `#[gpu_fn]`
  parameter is GUST-E0714 and a `par_for!` binding GUST-E0720 as before); new type `gust::Columns<'a, T>` (the Rust shadow of a
  group: a slice of rows, never built by the twin).
  Read-only: `RWColumns` is refused. The generated parameter names are permanent surface. Integer columns only were run
  on the GPU (RTX 5090); the Radeon 890M half is owed.
- `gpu_assert!(condition);` in a kernel body (m14.g3a1, D313): with `GUST_DEBUG` unset it emits nothing (kernel
  text, content key, goldens and records unchanged); with `GUST_DEBUG=1` a failing invocation records its site and
  element and runs on, and the host reports `GUST-R0003` lines through `HeadlessDevice::take_debug_reports`. On the
  CPU twin it is `assert!`. New codes GUST-E0760 to GUST-E0763. Limits: one native dispatch the host waits for, a
  `grid` kernel, no split variant, no export mode. Measured on the RTX 5090 only; Radeon 890M not measured, owed.
- Generic kernels by declared instances (m14.g1, D312): `#[kernel(.., instances(place_a(K = KeyA), place_b(K = KeyB)))]
  pub fn place<K: Key + Copy>(..)` becomes one ordinary kernel per instance in `#[gpu_module]`, before validation; each
  instance has its own handle, descriptor, entry point (`gpu_{module}_{name}`), artifact and record, and the Slang of an
  instance is the Slang of the kernel written by hand. The generic function is kept as a private function that rustc
  checks against its bounds. New code GUST-E0128 (instance list); a generic kernel with no list, which was
  GUST-E0114, is now GUST-E0128. No other kernel's Slang or artifact key changes. Limits: `T` is a whole type (the element of a
  buffer, a `let` annotation, or a whole value parameter, which the emitter then refuses with GUST-E0801 as it
  does for the kernel written by hand; no `T::f()`, `T { .. }`, patterns or macros on it), a scalar needs a wrapper struct, no `#[variant]` or
  `requires(..)` on a generic kernel or its instances. Measured on the RTX 5090 only; Radeon 890M not measured, owed.
- `fuse(auto);` in `gpu_batch!` (m14.pfg1, D306): an eligible sibling pair runs as one fused kernel only in a
  frame of at least 2^22 rows on a native GPU, else as the two stages written; on wasm32 and the default CPU twin
  it runs as written. `fuse(on);` and the default are unchanged.
  It stays opt-in (D307). Measured on the RTX 5090 only (m14.pfg2): from 2^22 rows a guarded pair runs the fused
  kernel and reads as `fuse(on);` does (light pairs about 0.67 to 0.72 of the as-written GPU frame time, host frame
  time about 0.78 to 0.94); below 2^22 rows it runs the stages as written, and GPU time read level with an unguarded
  block in every cell read, including the heavy pairs where `fuse(on);` costs up to 1.49. Limits: at 2^20 rows host
  frame time read 1.03 to 1.09 of the unguarded block in three of five pairs, in a one-frame reading whose own
  control scatters as much (not established as a cost, not excluded); the frame that resizes a guarded pair down
  cost about 1.4 times the unguarded one in host time; the two light shared-input pairs at 2^22 rows were not read
  (control out of band; every seed under 1.00 against both unguarded copies). Radeon 890M: not measured, owed.
- A deferred target can hold an enum of the batch (m14.d1enum, D303): `b.deferred::<E, LastWriter>(n)` stores and
  merges the enum's word and reads decode it; the enum needs a variant of word 0 (GUST-E1012). Before, an enum
  element was GUST-E1028.
- `cargo gust fusion` gains lines for scatter and deferred targets (m14.d1sync): per scatter target "distinct by
  declaration; checked on the twin only"; per deferred target its rule, each sync with the stage it precedes (same
  frame or next), "separate" (the fold is held, D298) and the dispatches added. A report only; a batch with neither
  prints what it printed before.
- The old value of `atomic_exchange` in kernels (m14.xchg, D302): `let old = atomic_exchange(&mut c[i], v);` binds
  the value the cell held before this invocation's store (`u32`, `i32`; only as the whole initializer of a `let`).
  Which invocation gets which old value is unspecified on the GPU, so compare sets or walk a list, never a
  per-invocation value. The values of `atomic_min`, `atomic_max` and `atomic_compare_exchange` stay refused.
- An atomic call written as the last expression of a block without `;` (the tail of a value `if` branch, a block
  initializer, or a statement `if`/`else` branch) is now `GUST-E0606` (m14.iftail). Before, a value `if` branch could
  give away the old value of any atomic, including `atomic_min` and `atomic_compare_exchange`. The statement form
  with `;` is unchanged; if a kernel stops compiling, end the call with `;`.
- Deferred writes in a batch (m14.defer1a): `b.deferred::<T, LastWriter>(n)` declares a handle and `gpu_task!(.., deferred(&mut
  owner), |i| { owner[place] = value; })` writes it at places its rows compute, several rows to one place, the last row
  winning (`T` is `u32`, `i32`, `f32` or a struct of the batch). GUST places the merging sync before the first stage that
  touches the target, in the same frame or the next; `b.flush(&t)`, tickets and `dispatch()` merge it too, and
  `Batch::view` of a target that can be pending is the new `Error::Pending`. New codes `GUST-E1028` and `GUST-E1029`,
  `Batch::deferred()`. Nothing changes for a batch that declares no deferred handle.
- `gpu_batch!` takes a block option `fuse(on);` (m14.pfsibM2): it runs two directly consecutive free stages that read
  the same inputs, each at its own index, as one kernel with two results. The grouping is opt-in: a block without the
  option (or with `fuse(off);`, the default written out) runs every stage as written, as before, and there is nothing
  to do on upgrade unless a block says `fuse(on);`. The pair is still two stages in `Batch::stages()`,
  `Batch::report()` and the errors, and the CPU twin runs them one by one. A pair that is offered and not fused says
  why in `cargo gust fusion`. A crate with a `fuse(on);` block that fuses a pair must run `cargo gust build` again
  (the fused kernel has its own artifact; under the strict profile a missing one is a build error that names
  `cargo gust build`, or removing `fuse(on);`). The guide names the cases where `fuse(on);` was
  measured to lose.
- Internal plumbing for fused pairs of stages (m14.pfsibM1): two free 1-D stages that share their inputs can be one kernel with two
  results, and the batch device says whether it runs the pair as
  one kernel (the GPU, within its launch limits) or as the two stages (the CPU twin, or a device whose limits the fused
  kernel exceeds). `Batch::stages()` and `Batch::report()` list the stages as written on every device, and only frame
  timing names a fused pair (`a+b`). `gpu_batch!` groups nothing yet, so no existing batch, kernel or artifact changes.
- Fusion legality facts for the stages of a batch (m14.pfsibS): in export mode the kernel record of a `gpu_batch!` stage
  is schema 6 and says, for each storage parameter, how the stage reaches that buffer (`reach`: `read` and `write`, each
  `none`, `own` or `any`), and `gpu_batch!` writes a report of the pairs of its stages that a fused kernel could take,
  which `cargo gust fusion` prints. Nothing is fused yet; the generated Slang, the keys and the manifests are unchanged.
- An atomic stage in a batch (m14.s2sa): `gpu_task!(count(n); CAP, atomic(&mut counts, &mut sums), |i| {
  atomic_add(&mut counts[key[i]], 1u32); })` accumulates into one or several `u32` or `i32` handles of the block at any
  `u32` index. A target is touched only by `atomic_add` (`u32` or `i32`), `atomic_min` and `atomic_max` (`u32`) at
  `&mut target[place]`; a read of a target is `GUST-E1008`, any other use, `atomic_exchange` and `atomic_compare_exchange`
  included, is the new `GUST-E1027`, and any other form of the clause is the new `GUST-E1026`. A target persists from
  frame to frame, so the author clears it with an in-place stage. The CPU twin equals the GPU over the whole target when
  each cell receives one kind of operation and no atomic is steered by a bound old value; a stage that binds the old
  value has set-level equality only. The gpu_ tests of the atomic stage passed on the Radeon 890M and the RTX 5090.
- One buffer, two element types (m14.bzview): `GpuBuffer<T>::view_as::<U>()` and `GpuVec<T>::view_as::<U>()` return a
  borrowed, `Copy` `GpuBufferView<U>` over the same bytes, for a store of whole `UVec4` elements into a `u32` buffer that
  later stages read word by word, or the other way round. It binds as a `GpuBuffer<U>` does (typed call,
  `BufferBinding::read_only_view` and `read_write_view`, staged graph) and may be written when its source may; to the
  aliasing rule and the staged graph it is one buffer with its source. A source that is not a whole number of `U`, or an
  element type whose layout stride differs from its Rust size, is the new `Error::BufferViewSize`; its `rule`
  (`BufferViewRule::Tail` or `Stride`) says which. GPU only, with no CPU
  twin and no host read or write through a view. Tested on the Radeon 890M and the RTX 5090.
- Kernels can be created ahead of use (m14.bzpre): `HeadlessDevice::precompile(&[&KernelDescriptor])` runs the
  device-level checks of a launch and creates each named kernel's shader module, layouts and pipeline in the device's
  pipeline cache, in order, stopping at the first error with the earlier entries kept. A later dispatch of the same
  descriptor, typed or batched, is a cache hit. The pipeline cache now keeps a second level by content (entry point,
  source, parameters, workgroup size, shape, `requires` and artifact, compared in full): a descriptor at an address the
  cache has not seen is looked up by content once and then aliased, so two copies of one descriptor are one entry
  and `PipelineCacheStats::entries` counts kernels, not addresses. `precompile` returns one `Precompiled` per
  descriptor: `PrecompileOutcome::Hit` or `Compiled`, and the CPU time the call took for it (`None` on `wasm32`). The
  split variant of an oversized launch is
  created only when named (`KernelDescriptor::split`). "Created" is the promise: a driver or a browser may defer part of
  its own compile, so a short time does not prove the pipeline is fully built; bind groups are still made at use. There
  is no warm submission, no `Batch` call and no CPU-device counterpart. A stage sealed over an empty extent still
  compiles at its first non-empty frame. Tested on the Radeon 890M and the RTX 5090 (native), and in Chrome on the
  Radeon 890M.
- A scatter stage in a batch (m14.s2sc): `gpu_task!(count(n); CAP, scatter(&mut out, &mut other), |i| { out[dst[i]] =
  rows[i]; })` stores at places its body computes, into one or several handles of the block. The stage is 1-D with no
  result type; a store is `target[place] = value;` (any `u32` expression as the place), at most once on every path, and a
  path may store any subset of the targets or none. A read of a target is `GUST-E1008`, a field or compound store or a
  store in a loop is the new `GUST-E1025`, and any other form of the clause is the new `GUST-E1024`. Two invocations of
  one run must not name the same slot: the CPU twin panics on a repeated slot, naming the stage, the target and the slot,
  and on the GPU the winner of such a race is unspecified. `ScatterMut`, the type of a stage's target, is refused on a kernel
  of a user's `#[gpu_module]` (`GUST-E1024`). The browser page (`web-batch-frames`) has a scatter stage too. Atomics at a
  computed index are not part of this slice.
- An indirect counted stage joins the frame's compute pass (m14.s2imerge): its args dispatch and its indirect dispatch
  are recorded, in stage order, into the pass the plain stages share, so only a `pixel` call ends a run (this replaces
  "an indirect counted stage and a `pixel` call keep their own passes" in the m14.onepassts and m14.onepass entries
  below, which now hold for `pixel` alone). A count another stage wrote earlier in the frame reaches the args dispatch
  and the indirect launch in order. At `FrameTiming::Passes` on a device with `TIMESTAMP_QUERY_INSIDE_PASSES` the stage
  is stamped inside the shared pass, one entry from before its args dispatch to after its indirect dispatch (wgpu's own
  validation dispatch for the indirect launch falls inside that entry); without the feature it is one pass of its own
  holding both dispatches. The hidden `force_pass_per_dispatch` keeps the old form, two passes a stage. The bounded
  launch, the browser and the CPU twin are unchanged. Checked on the Radeon 890M and the RTX 5090.
- Frame timing in the browser (m14.ftweb): `FrameTiming::Frame` and `Passes` now compile and run on `wasm32`. Where the
  browser grants `timestamp-query` a frame's `f.time()` resolves to the span and, at `Passes`, one entry per stage that
  has a pass (pass boundaries only: WebGPU has no stamps inside passes); where it does not, the time is `Ok(None)` and
  `batch.frame_timing()` is `None`, as before. The batch states a tick of 1 ns, and the browser quantizes the values
  (measured 65536 ns on headless Chrome 158, Radeon 890M only; RTX 5090 pending), so a span is a multiple of that step
  and a frame shorter than it can read as 0. The `DeviceTiming` handle of the macro-support types is an `Rc` on `wasm32` and stays an
  `Arc` elsewhere. `cargo xtask check-web` runs it on the batch page, whose label now says `frame time read` or
  `frame time absent`.
- Whole struct rows through `compact` in a batch (m14.s2s2): there is no op over rows. `gust::compact` stays an op over
  `u32` flags (built in a stage from a field); the rows are gathered by a counted stage through the indices,
  `gpu_task!(count(n); CAP, |i| -> Row { rows[idx[i]] })`, or through any other index handle, one a stage built included.
  The gather binds four storage buffers whatever the number of fields, and rows from the count on keep what the earlier
  frame left. `gust::compact(&rows)` stays `GUST-E1022`, with a message that now names this form. A move of rows to a
  computed place is a `scatter` stage, committed as the next slice (m14.s2sc). The browser page (`web-batch-frames`) and the precompiled app gather through an index built by a stage (a reversal), not through `compact`; that form is covered by the batch-basics tests, not by those two examples. The new tests ran on the Radeon 890M and the RTX 5090 (both counted launches).
- A frame timed at `FrameTiming::Passes` is now the frame that runs untimed (m14.onepassts): on a device with
  `TIMESTAMP_QUERY_INSIDE_PASSES` (`DeviceOptions::device_request` now asks for it where the adapter offers it) the
  stages share compute passes as they do untimed and each stage's begin and end are timestamps inside the pass, so the
  per-stage times of stages in a shared pass no longer include a pass boundary of their own (an indirect counted stage
  and a `pixel` call keep their own passes, as untimed). A device without the feature (a browser device, or one a
  caller opened without it) keeps a pass per stage at this level.
- One compute pass for a batch of `grid` dispatches (m14.onepass): `dispatch_batch` and the frame path of a `gpu_batch!`
  record the plain `grid` dispatches of neighbouring entries (stages, library ops, a bounded counted stage) in one
  compute pass, in order, on by default; an indirect counted stage and a `pixel` call keep their own passes. A frame
  timed at `Passes` keeps a compute pass per stage on a device that cannot stamp inside a pass (see the entry above),
  so there its per-stage times include the pass boundary and can sum to more than the `Frame` span. New provided
  `BatchDevice::frame_stages` and `frame_stages_timed` hooks (the default loops `frame_stage`).
- `unsafe fn DeviceOptions::unchecked_kernels` and `ShaderChecks` (m14.pftrust1): a device-level opt-in that builds the
  WGSL route's shader modules without wgpu's runtime checks (bounds, loop bounding, integer division guards), with the
  safety contract in its `# Safety` section. The default stays checked; `HeadlessDevice::shader_checks` and
  `DeviceOptions::shader_checks` report the setting. A device adopted with `HeadlessDevice::adopt` stays checked, the
  SPIR-V route is unaffected and `wasm32` ignores the option. Measured on loop-heavy kernels on the RTX 5090 only;
  no gain on the Radeon 890M.
- A `HeadlessDevice` makes its timestamp query set and buffers at the first timed dispatch batch, or timed graph run
  (m14.lazyts), not when it opens; an untimed device creates none, and the device times come back as before.
- `DeviceOptions::with_storage_buffers(n)` (m14.lim-a, m14.lim-web) opens a device with `n` storage buffers per shader
  stage instead of 8; off by default, and an adapter that offers fewer than `n` is `Error::DeviceLimit` at open. It
  works in a browser too: the page asks for `n` and gets it where the browser's adapter offers it (16 measured in
  Chrome 158 on two adapters; other browsers unmeasured), and a browser device opened without the option still has 8.
- A `gpu_batch!` stage over the device's storage buffer limit is refused when the batch is built, and a device error
  raised while a stage is built is now the new `batch::Error::StageDevice`, which names the batch and the stage (it was
  `Error::Device`); the `DeviceLimit` text for storage buffers names both cures, rows of one struct or
  `DeviceOptions::with_storage_buffers`.
- A counted batch stage (m14.s2i, D278): `gpu_task!(count(n); capacity, |i| -> T { .. })` in a `gpu_batch!` runs over
  the rows `0 .. min(n, capacity)` of a one-element `u32` handle `n` that a stage wrote (a result, the count of
  `compact`, an in-place counter), with no readback; a count above the capacity is clamped, the rows from the count on
  keep their values, and the CPU twin is equal over the whole buffer. The GPU launches it indirectly in the frame's one
  submission (the grid is two-dimensional, so 65535 workgroups is no ceiling; a browser runs the same stage without the
  indirect pass). A count that a resize remakes is zero, so the stage then runs zero rows. New codes `GUST-E1013` to
  `GUST-E1015`.
- Frame timing for a `gpu_batch!` (m14.pfft): `b.frame_timing(FrameTiming::Frame)` or `::Passes` in the build block
  (default `Off`, which makes no timestamp object), `FrameRun::time()` returning a ticket-like `FrameTime` future of
  `Option<FrameTimes>` (also reachable as `Submitted::frame_time`), and `Batch::frame_timing()` for the level and the
  adapter's tick. The span runs from the begin of the frame's first pass to the end of its last, with the frame's upload
  and ticket copies outside it; level `Passes` adds one entry per stage that has a pass. A batch on a device without
  timestamp queries (the CPU twin, `wasm32`) gives `Ok(None)`. A frame that does not ask records no timestamp, resolve
  or copy. Checked on the Radeon 890M and the RTX 5090.
- Every batch entry point (`dispatch_batch`, `dispatch_batch_timed`, `submit_batch`, `encode_batch`,
  `submit_batch_read`, `encode_batch_read`, and the stages of a `gpu_batch!` that hold several dispatches; m14.pfbg2):
  consecutive dispatches of a batch that run the same kernel over exactly the same resources now share one bind group
  instead of creating one per pass (a dispatch over an empty extent in between does not break the run). Results are
  unchanged; an API trace of such a batch shows one bind group creation where it showed one per pass. Split launches
  and any dispatch that differs in a kernel or a binding keep their own groups.
- An in-place enum target in a batch stage (m14.s2e2d): `gpu_task!(&mut phase, |i| { phase[i] = .. })` over a
  `Stage<Phase>` of a `#[derive(GpuEnum)]` enum. A load decodes the word and a store writes `e as u32`; a compound
  assignment or an atomic on it is `GUST-E0122`. A host slice of enums now gets the general `GUST-E1005`.
  `Batch::view` takes `T: Element` and returns `View<D, T::Word>`, so an enum handle gives a view of its `u32` words.
- `#[derive(GpuEnum)]` and the `gust::GpuEnum` trait (m14.s2e2a): for a field-less `#[repr(u32)]` enum with literal or
  implicit discriminants that fit in `u32`, the derive implements `from_word`, `to_word` and a validating
  `TryFrom<u32>` (error `gust::EnumWordError`, which carries the word), each a `match` over the discriminants. The enum
  must derive `Clone`, `Copy` and `PartialEq` itself (the supertraits of `GpuEnum` make rustc say so). Any other
  shape is `GUST-E1011`.
- An enum parameter and a `match` in a `gpu_batch!` stage (m14.s2e2b): `b.param::<Mode>(..)` with `Mode` deriving
  `GpuEnum`, `frame.set(&mode, Mode::Curve)`, and `match mode.get() { .. }` in a stage body, equal to the host and
  the CPU twin. `GpuEnum` implies `ParamType`; a missing derive names the fix.
- An enum stored as the element of a batch's buffers (m14.s2e2c): `b.input::<Phase>(n)` and a stage typed `-> Phase`,
  read in a stage body with `phase[i]` through a `match`. The host writes and reads `Phase` itself (`frame.write`,
  `ticket`, `Blocking::read`) through the new `gust::batch::Element` trait, whose blanket impl keeps every `GpuPod`
  element as it was; the device holds one `u32` word per element. A word that is no variant reads as the last variant
  in a body, and `Error::InvalidEnum` names the lowest such index on the host read. The enum needs a variant whose word
  is 0 (`GUST-E1012`). An enum operand of a library op is refused by name.
  A struct of your own as `b.input::<Particle>(n)` inside a `gpu_batch!` block needs `#[derive(GpuStruct)]` (below);
  with no derive, rustc names the type ("not a GPU enum or a GPU struct") with the derive to add, and also says
  "cannot find macro `Particle` in this scope".
- A struct stored as the element of a batch's buffers (m14.s2s, D279): `#[derive(GpuStruct)]` on a `#[repr(C)]` struct of
  named scalar, vector and matrix fields with no implicit padding (anything else is refused at the derive) gives
  `b.input::<Row>(n)`, a stage typed `-> Row`, and `rows[i].life`, `rows[i].life += x` and `rows[i] = Row { .. }` in a
  stage body. The device holds the struct itself, so a batch of rows binds one storage buffer per element type instead
  of one per column. A struct as a library op operand is `GUST-E1022`, as a `Param` type `GUST-E1023`, and as a count
  `GUST-E1015`; an atomic on a field is `GUST-E0609` (the ruling said `GUST-E0122`). The struct must be declared or
  imported at module level of the call.
- `cargo xtask check-web` runs a second page, `examples/web-batch-frames` (m14.s2c): a `gpu_batch!` with `in_flight(2)`
  in headless Chrome records and submits frame N+1 while frame N's ticket is still pending, then checks both frames and
  a third one against the host computation exactly. Browser run only, on the adapter Chrome picks.
- A batch can be resized between frames (m14.s2b part 1, kernel stages; Radeon 890M and RTX 5090):
  `FrameRun::set` of a parameter that sizes an input or a stage (or a `Derived` value, new: `p.map(|v| -> T { .. })`
  and `p.count()`) makes the new, zeroed buffers, prepares the stages that bind them again and, when the frame is
  submitted or encoded, moves `Batch::generation`; no GPU pass counts anything. A `set` that would change a buffer the
  frame already wrote or read is `Error::ShapeMismatch`. Library op stages follow a resize too (m14.s2b2;
  both adapters): the op's plan for the new length is built inside the `set` and committed with the frame (a
  refused frame keeps the old plan), the batch keeps the plans of the last two lengths per op stage, the outputs of `scan`
  and `compact` follow their operand and move `Batch::generation`, and a length of zero runs the op's empty rule. The
  frame after a `set` is one submission; the `set` may take submissions of its own. `Stage::shape` (macro support) is
  gone: an in-place stage takes `&target` as its shape.
- Reductions in a `gpu_batch!` (m14.s2f2c, D262): `gust::sum`, `sum_wrapping`, `min`, `max`, `reduce`, `count`, `scan`,
  `scan_exclusive` and `let (idx, n) = gust::compact(&flags);` written as the whole init of a `let` in the build block,
  each output a handle named by its `let`. They need a `gust-algo` dependency and the native `slang-runtime` build;
  `GUST-E1009` (an op that is not a named `let` init) and `GUST-E1010` (no `gust-algo`) refuse the rest.
- A stage of a `gpu_batch!` refuses a `bool` element (m14.s2e part 1): a `Stage<bool>` it reads or writes, or a
  `bool` result type, is `GUST-E1004` with `u32` as the fix. `map`, `par_for!` and a stand-alone `gpu_task!` are
  unchanged.
- `HeadlessDevice::enumerate` and `enumerate_async` ask again when the adapter list is empty (three attempts, with
  the pauses device creation uses), so a transient empty answer from wgpu's Vulkan enumeration no longer reads as
  "no adapter" (m14.enumr). A machine or backend with no adapter still gets the empty list, about half a second
  later on native; a retry that finds adapters logs one line to stderr.
- Tests: a `map` over a struct with `Vec4` and `Mat4` fields and over a struct that holds it now runs on the GPU and
  the CPU twin, every field compared (m14.mapw2; Radeon 890M, RTX 5090 pending). No behaviour change.
- `map` takes and returns user structs (m14.mapw1, D221): write `#[gpu_fn]` on a function inside the
  `#[gpu_module]` module that declares the struct and call `module::f::map(..)` (and `map_on`, `map_gpu`,
  `map_async`, ..) with slices, arrays, `Broadcast` values or resident buffers of the struct. The GUST-E0716 error
  for `#[gpu_fn]` inside a module is lifted.
- A sealed batch of stages (m14.s2a2; frames in flight above one: the m14.s2c entry below). New in `gust-compute`:
  `gpu_batch!("name", on(&device); in_flight(1); |b| { .. })` returns a `gust::Batch` and the handles of its block; a
  frame is `begin().await`, `write`, `set`, `ticket`, `submit()` (one queue submission on the GPU device) and
  `ticket.await`. New public names:
  `gust::{Batch, FrameRun, Submitted, Ticket}` and, in `gust::batch`, `Builder`, `Stage`, `Param`, `StageInfo`,
  `Report`, `D1`, `D2`, `Rank`, `IntoShape`, `ParamType`, `BoxFuture`, `Error` (with `NotInput` and `FrameLive`) and the
  native `Blocking` (`dispatch()`, whose every `read` is a submission of its own). `in_flight` above 4 is GUST-E1005;
  GUST-E1006 refuses a body or a place a batch stage does not take. Runs on `CpuDevice` and `HeadlessDevice`.
- In the unpublished `gust-algo` (m14.s2f1, D259): owned `'static` plans (`reduce::ReducePlan`, `SumWrappingPlan`,
  `scan::ScanPlan`, `compact::CountPlan`, `CompactPlan`) whose `append` takes borrowed operands of any
  `record::Operand` and adds the dispatches to a `record::Sink`, with `Error::Length` for an operand of the wrong
  length; `record::Recording`, built on them, records `sum`, `min`, `max`, `sum_wrapping`, `inclusive`, `exclusive`,
  `count` and `indices` and runs them as one batch; `reduce::Op::identity`. Past `count`, a recorded `indices` is
  unspecified after a rerun (only the immediate `compact::indices` promises zeros). The crate compiles for `wasm32`
  under the `dev` profile only: the strict web profile refuses it, because its kernels need precompiled artifacts the
  crate does not include yet, so nothing runs there (the immediate functions, `timed` and `evidence` are
  native-only). Checked on the Radeon 890M only; RTX 5090: owed.
- Frames in flight above one and the caller's encoder (m14.s2c, m14.s2a2e). `in_flight(n)` takes 1 to 4: `begin`
  waits only when `n` frames are in flight, for the oldest; above 4 is GUST-E1005. `FrameRun::encode(&mut encoder)`
  records a frame into the caller's encoder (`wgpu::CommandEncoder` on the GPU device) and
  `Encoded::submitted(&token)` reports the caller's submission, which makes the tickets live; a ticket of a frame that
  never ran resolves to `Error::NotSubmitted`. A batch has one set of buffers whatever `n` is (D258): an input or
  parameter that a frame does not write or set holds the value of the last frame that reached the queue; a frame
  recorded into a caller's encoder counts by its report (a reported frame's `set`s hold, a dropped frame's are
  discarded). SB1p (frames per second of `in_flight(2)` against `in_flight(1)`): Radeon 890M 1.462 at 2^10 (likely
  clock-bound), 1.292 at 2^16 and 0.997 at 2^20; RTX 5090 1.74 to 1.80 at 2^10, 1.81 to 1.91 at 2^16 and 0.96 to
  1.02 at 2^20 (three runs, D269). One-machine figures, not a speed claim (D189). New public names: `gust::batch::Encoded`
  and `gust::cpu::CpuEncoder`. Follow-up (m14.s2cf): a frame recorded into a caller's encoder records again only the
  extent records of the stages whose parameters were set in it or left stale by an earlier such frame (a frame made by
  `submit` clears the list; since m14.s2cs it is also cleared once the device says that the encoder of that frame or of
  a later one ran), counted by a hidden counter for tests; the names of the eight CPU twin tests of the
  frames-in-flight and encode scenarios, and of two for these follow-ups, are required by `check-cpu`, and xtask's
  pin check now reads a package's `tests/` folder too; a dropped CPU frame whose submission failed after its records
  ran also marks its parameters stale; the retirement of a staging buffer is counted on the GPU. Radeon 890M only;
  RTX 5090 pending.
- A caller reads a batch's buffers on the GPU through a stable view (m14.s2v, D261). New public names:
  `gust::batch::View` (`buffer`, `len`, `is_empty`, `width`, `height`, `generation`), `Batch::view(&handle)` (an input
  or a stage result the block returned; `Error::Foreign` and `Error::NotOutput` as for a ticket),
  `Batch::generation()` (one counter per batch, `0` until a later slice replaces a buffer) and
  `GpuBuffer::as_binding()` in `gust-compute-wgpu` (offset 0 and the live elements' bytes, never the size class; a
  buffer of no element binds one zeroed placeholder element). A view is the batch's own buffer, so a bind group built
  once serves every frame; keep the view and the batch alive as long as any bind group built over it (a bind group
  does not keep the buffer's pool lease alive). What a pass sees follows the queue order of D258 (a pass recorded
  after `FrameRun::encode` reads that frame, one recorded before it the frame before) and is documented, and a view is
  to be bound as read-only storage (a documented rule, not a check). Verified on the Radeon 890M and the RTX 5090.
- Groundwork for reductions in a batch (m14.s2f2a, D262): `HeadlessDevice::prepare_list` builds a batch stage
  from a list of dispatches and `CpuDevice::prepare_fn` from a host step, and gust-algo's sum, min, max, reduce,
  count, scan and compact plans can be recorded in a build block through hidden macro-support types. The
  `gust::sum(..)` style forms arrive with the macro (s2f2c).
- Core rules for reductions in a batch (m14.s2f2b, D262): `gust::batch::Error::Empty` is returned by `submit` and
  `encode` before anything is encoded for a `min` or `max` over zero elements, a sum or a count over none writes its
  identity and a scan over none records nothing; `batch.stages()` lists one entry per output of an op; and a later
  stage that writes an op's output is refused at build with the new `Error::Overwrite`. Radeon 890M and RTX 5090.

- Capture one GPU call and replay chosen invocations on the CPU twin (g2.cap). Every kernel with a twin gets a generated
  `capture(&gpu, &call)` (test builds and `--cfg gust_dual`) returning a `gust::capture::Captured` with
  `run_element(id)`, `run_until(id)` and `run_all()` (a call the device refuses is not captured);
  new `DeviceOptions::capture` / `with_capture` lets read-only buffers be copied.
  A replay reproduces the twin's order, not the GPU's schedule.

- A batch can be recorded into the caller's command encoder (m14.encb, D251). New in `gust-compute-wgpu`:
  `HeadlessDevice::encode_batch(&mut encoder, &dispatches)` records without submitting and
  `EncodedJob::submitted(&index)` returns the job after the caller's `queue.submit`; `submit_batch_read` and
  `encode_batch_read` run a batch and read one buffer back in one submission, with `uncleared_buffer` and `PendingRead`;
  `gust_submissions()` counts GUST's own submissions. Radeon 890M only; the RTX 5090 run is pending.

- A renderer can share GUST's device (m14.devshare.1, D247, D248). New in `gust-compute-wgpu`:
  `HeadlessDevice::adopt(&adapter, device, queue, capabilities)` wraps a device the caller opened in its own
  `wgpu::Instance`; `DeviceOptions::device_request(&adapter)` returns the `DeviceRequest` (features and limits) that
  GUST's own open asks for, to merge your own into; `set_default_device(handle)` makes a shared handle the default
  device; `gust_wgpu::wgpu` re-exports the wgpu behind the handles. New errors: `MissingFeatures`, `AdapterMismatch` and
  `DefaultDeviceCapability`. The text of `DefaultDeviceOpened` and of the launch refusal of a missing capability changed
  to name `set_default_device` and `adopt`. Radeon 890M only; the RTX 5090 run is pending.

- A `gpu_task!` submit is one queue submission on the GPU device (m14.taskone, D251): the dispatch, the clear of a
  recycled output and the read-back copy share one command buffer, through a new provided method of the `MapHost`
  device trait that `HeadlessDevice` overrides (an empty captured slice on a recycled pool buffer is still cleared
  in a submission of its own, in a task that is then refused). Radeon 890M only; the RTX 5090 run is pending.

- Added `gpu_task!`, a stage written at the call site and run as a free task: a 1-D, 2-D or in-place stage over host
  slices and scalars, returned as a `gust::task::Task` with `submit()` (an asynchronous read-back) and `dispatch()`.
  The example `task-basics` and the diagnostics GUST-E1001, E1002, E1003, E1007 and E1008 go with it (m14.s2a1).

- The pinned Slang is now 2026.22.1 (`cargo gust slang install` fetches it; run `cargo gust build` again for a committed
  artifact set). Two emitted differences: float and signed-integer vector negation is `-a` instead of `0 - a`, and a
  constant out-of-range float-to-integer cast folds at compile time to another value than before (m13.pin2221).
- Renamed the attribute: `#[gpu]` on an inline module is now `#[gpu_module]` and `#[gpu]` on a free function (the
  element-wise map) is now `#[gpu_fn]`, with the same arguments (`route`, `crate`) and behaviour. `gust::gpu` is no
  longer exported and there is no alias. `#[gpu_module]` on a function, or `#[gpu_fn]` on a module or any other item,
  is `GUST-E0702` and the message names the attribute that fits. The generated Slang is unchanged (m14.rename,
  D237, D243).
- Added `#[pad]` for a struct of a `#[gpu_module]` module that a uniform reaches: `#[gpu_module]` inserts the `f32`
  padding fields `_pad0`, `_pad1`, ... of its constant-buffer layout and generates `new(<your fields>)`; a misplaced
  `#[pad]` is the new `GUST-E0219`, and an unmarked struct keeps `GUST-E0209` (m14.pad, D239).

## 0.2.0

Nothing here has been published, and no release is planned yet: D226 abandoned the 0.1 and 0.2 plans, and releases
wait for maturity (the hold of D189 and D199 stays). Older sentences below that say 0.2.0 will be the first public
release, or wait for it to reach crates.io, record the plan of their time and are superseded by D226.
A 0.1.0 was prepared on the branch `release/0.1` and was never
published: it has no tag and is not on crates.io, so there is nothing to upgrade from, and a reader of a future first
release can skip "Changed, and may break code written for the unpublished 0.1.0 line" and "Compatibility with the
unpublished 0.1.0 line" below. Those two parts are kept for this repository's own fixtures and for anyone who built
from `release/0.1`. This list describes `main` as of the M10 close: what the milestones M8, M9 and M10 merged. No
release commit exists yet, and the semver report below will be rerun on the commit that is published.
Against `release/0.1` the tree has seven listed breaks, B1 to B7: B1 to B4 came with M8 and M9, and the API audit of
m10.api1 added B5 to B7 (below; they break no released version, because none exists). B1, below, in two
parts (the descriptor constructor and setters, and the `GpuKernel` bound), is the last of its kind: the descriptor is
`#[non_exhaustive]` from now on. B2 is a function name in a `#[gpu]` module that is now reserved (the 21 subgroup
operations). B3 is that recursion is refused (`GUST-E0120`). B4 is that more names are renamed in the emitted Slang,
which changes the content key of a precompiled artifact of a module that uses one (`Tuple`, `makeTuple`, `this`,
`interface`, `extension` and the 46 names of Slang's standard interfaces). The public API that M9 adds is additive
(D165 and the route types). The `semver` job of CI ran on `f613b32` (run 43535559023): cargo-semver-checks 0.51.0
against `release/0.1`, `--release-type patch`, the `dev` profile and the default features, 229 checks for each of
`gust-compute` and `gust-compute-wgpu` (31 skipped). Its one finding is the `#[non_exhaustive]` on `KernelDescriptor`
in `gust-compute` (B1, already listed); for `gust-compute-wgpu` it found nothing ("no semver update required"). After
m10.api2a.1 the same job (run 43660662918) lists, for `gust-compute`, `struct_marked_non_exhaustive` on
`KernelDescriptor` (B1), `ModuleDescriptor`, `Artifact` and `Verified` (B6); for `gust-compute-wgpu`,
`struct_marked_non_exhaustive` on the six record structs of B5, `inherent_method_now_doc_hidden` on
`HeadlessDevice::check_same_device` and `pub_module_level_const_now_doc_hidden` on `EXACT_CLASS_BYTES` (B7). It does
not judge the macro language, and it does not check items that were already `#[doc(hidden)]`, so the list is not a
proof.

### Known issues

- **An NVIDIA driver defect gives wrong values for one array pattern on the default WGSL route** (D168, D169; not a
  GUST bug: the generated Slang, slangc's WGSL and naga's SPIR-V are correct, and the AMD Radeon 890M computes Rust's
  values). Measured on one device only: an NVIDIA GeForce RTX 5090 through Vulkan, driver 610.88. In a kernel, a
  function-scope array has one or more elements read as 0 after an element at a dynamic index is loaded and written
  back with a value the driver can prove unchanged (`a[k] -= 0`, `a[k] ^= 0`, `a[k] <<= 0`, `a[k] &= !0`,
  `a[k] = a[k]`, or an operand that folds to 0 through `%` or a call). Arrays of length 3, 4, 5, 8, 16 and 17 whose
  elements all hold one value were measured to fail, and any array after an earlier dynamic store and a copy; length 2
  never failed, a zero read from buffer data never triggered it, and programs that write a real change are not
  affected. A stored array in a struct field is affected the same way; arrays in storage buffers were not measured.
  GUST does not refuse or rewrite the form (D39). It was not run on another NVIDIA architecture, so whether the defect
  appears on another NVIDIA GPU or driver is unknown. The GPU test `driver_sentinel`
  (`crates/gust-wgpu/tests/driver_sentinel.rs`) expects the defect's values on that device, so a driver change that
  fixes it fails the test, which is the cue to re-measure. Details: [SEMANTICS](docs/SEMANTICS.md), section 7.
  - **The opt-in cure is the `spirv-route` feature** (D172, listed under Added): with it on and the route taken, the
    defect did not reproduce on the RTX 5090. The route needs run-time compilation and Vulkan, so it is no cure for a
    shipped build: a precompiled artifact keeps its WGSL, and a build with the `native` or `web` profile (which has no
    run-time compiler) stays on the WGSL route and meets the defect where the pattern occurs. The route has its own
    documented result differences (SEMANTICS section 15).
- **An NVIDIA driver defect ends some float-compare loops at the wrong iteration** (m11.ld; observed on one device
  only: an NVIDIA GeForce RTX 5090 through Vulkan, driver 610.88). In a loop with a constant bound whose exit is a
  `break` on a float comparison, a `<` break due after iteration 128 is taken at 128, and an `==` break due at
  iteration 128 or later never runs. The SPIR-V route (`spirv-route`) shows the same values; the AMD Radeon 890M
  computes Rust's values. GUST does not refuse or rewrite the form (D39); a done flag or an integer exit avoids it,
  and GUST's own `rem_euclid` helper uses a flag since m11.fm. The GPU test `driver_sentinel` expects these values
  on that device, so a driver change fails it. Details: [SEMANTICS](docs/SEMANTICS.md), section 7.

### Added

- The old value of `atomic_add` in kernels (m11.fetch, D203): `let old = atomic_add(&mut c[i], v);` binds the value
  the cell held before this invocation's add (`u32`, `i32`; only as the whole initializer of a `let`). The other
  atomics, and `atomic_add` in any other position, stay `GUST-E0606`.
- `HeadlessDevice::wgpu_device` and `HeadlessDevice::wgpu_queue` (m11.handoff): the device and queue behind a
  `HeadlessDevice`, an advanced escape hatch like `GpuBuffer::as_wgpu_buffer`, so a caller's own wgpu pass can read a
  GUST buffer on the same queue without a readback (example `examples/buffer-handoff`).
- User names spelled like Slang's texture and sampler types (m11.tx, D204): a struct, global or kernel parameter
  named `RWTexture2D`, `WTexture2D` or `SamplerState`, and a global or kernel parameter named `Texture2D`, is
  renamed in the emitted Slang
  (`__gust_r_SamplerState`); before, slangc refused the module. A program that uses one of those names gets new
  emitted text and a new artifact content key. A struct named `Texture2D` or `Sampler` stays `GUST-E0736`.
- Module-level `const` items in a `#[gpu]` module (m11.g3, D205): `const NAME: T = <literal>;` with `T` one of `u32`,
  `i32`, `f32` and `bool` is shared by every kernel, helper, method and closure of the module and by the host; it
  lowers to a `static const` line and nothing is evaluated. Other forms, and a const whose name is also a type,
  method, field or prelude name of the module or is used as a binding pattern, are the new `GUST-E0127`.
- Constant expressions in module-level `const` items (m11.cexpr, D210): an initializer may combine literals and
  earlier consts of the module (`u32` and `i32` arithmetic, bit operators and shifts; `f32` `+ - * /` and negation;
  `bool` `! && ||`). rustc and slangc compile the same expression; nothing is evaluated by the macro. GPU
  checks: Radeon 890M and RTX 5090.
- Module-level array constants (m12.carr): `const NAME: [T; N] = [e0, e1, ..];` with `T` one of `u32`, `i32`, `f32`,
  `bool` and `N` a literal from 1 to 256 lowers to one `static const` array line per kernel and is read as `NAME[i]` or
  `NAME.len()`; a whole-array use, a store, a nested array and other element types are `GUST-E0127`.
- Differential test format 14 (m11.dt2): the generated programs gain scalar math methods and module constants,
  and a batch is 17 programs per seed (136 for the 8 default seeds). Under `--shapes grid,pixel` 104 of the 136
  also run as `pixel`; the other 32 stay `grid`-only for the reasons the classifier reports (an unrecognised construct,
  a write at another index, a use of an output).
- Launches past the per-dimension workgroup limit run (m11.g4b, D208): a `grid` launch whose workgroup count on an
  axis exceeds `max_compute_workgroups_per_dimension` is split by the host into pieces (at most
  `MAX_SPLIT_DISPATCHES`, 4096) in one compute pass, and every invocation runs once with the ids of an unsplit
  launch, so `id` stays the global index and kernels need no edit. Graphs, the deprecated `dispatch_f32`/`_u32`,
  pixel kernels, hand-built descriptors without a macro-made variant and builds without run-time compilation
  (precompiled-only, the browser) keep `DeviceLimit`; the 2^32 invocation cap is unchanged.
- Split launches in precompiled-only builds (m11.psplit-a, D209, D214): `cargo gust build` and `bless` also write a
  precompiled pair for the split form of each `grid` kernel, keyed on its own Slang text and named in the manifest
  by an optional `split_of` (manifest schema 4; kernel records schema 5). A launch past the per-dimension limit then
  runs that artifact after the usual identity check; with neither it nor a run-time compiler it is still refused
  with `DeviceLimit`. A crate with no `grid` GPU kernel keeps its manifest bytes; the committed artifact sets were
  re-blessed with split entries added and no existing artifact changed, and older schemas still load. The browser
  half is m11.web (below). The split launch test ran on the Radeon 890M and, in the full Gpu suite, on the RTX 5090;
  the precompiled half has no RTX 5090 record.
- budget-kit rows (m11.kit3): W4 binning with the scatter (count, scan, and placement by the old value of
  `atomic_add`, checked per cell against a host counting sort) and W7, a sustained composite step with its GPU
  median, p95 and maximum and two host-side costs (the blocking timed batch, the return of `submit_batch`).
- Example `mc-histogram` (m11.mc): hash-sampled points deposited into a fixed-point histogram with `atomic_add`
  (bit-equal on the host reference, the twin and the GPU), a density through the map API, and diffusion steps with
  `rem_euclid` and `mul_add` checked within a bound derived from the GPU model of SEMANTICS; its large run is a
  launch the host splits.
- Example `field-relax` (m11.field): three scalar fields relax on one wrapping grid, each with its own spread and
  keep factor from one `Uniform` struct, checked within a per-step bound derived from the GPU model of SEMANTICS
  (one step and sixteen steps), plus an exact `u32` channel that conserves its sum (bit-equal on the host
  reference, the twin and the GPU). Its grid constants are constant expressions of the side. Radeon 890M and RTX 5090.
- Example `cell-bins` (m11.bins): a reusable binning of elements by grid cell (count with `atomic_add`, an
  exclusive scan into a kept buffer with `gust_algo::scan::exclusive_into`, scatter by the old value of a cursor).
  The set of elements of each cell is exact; their order inside a cell is unspecified on the GPU. Checked per cell
  as sets against a host counting sort, on the twin and the GPU. Radeon 890M and RTX 5090.
- Example `walker-steer` (m11.steer): walkers sense a `u32` field ahead in three headings, turn toward the largest
  (a stated tie rule, and a hash-chosen turn with a set probability), move one wrapping cell and deposit with
  `atomic_add`; a cell kernel then relaxes the field by a shift. All integer: host reference, twin and GPU are
  bit-equal after every step, with a proven `u32` bound. Radeon 890M and RTX 5090.
- Example `walker-transport` (m11.transport): one composite step of the three pieces above on one grid (bins of
  walkers by cell, a walk step with a crowding rule that reads the bin counts, an exact spread of the field and a
  cleared deposit; four stages, the bins stage dispatching clear, count, scan and scatter), 24 steps, all integer:
  host reference, twin and GPU are bit-equal after every step (field, walkers and the per-cell bin counts; the walkers
  grouped by cell are equal per cell as sets after sorting), with a proven `u32` bound. Radeon 890M and RTX 5090.
- Example `walker-life` (m11.life): walkers that move, lose energy, retire and spawn children, kept dense in their
  buffers by an exclusive scan of per-walker counts and a compaction kernel (no atomic append, so the order of
  spawned walkers does not depend on scheduling; the population is clamped at the capacity by slot). Host
  reference, twin and GPU are bit-equal after every step. Radeon 890M and RTX 5090.
- The portable floor covers every kernel form (m11.floor): a crate with `limits = "portable"` now gets GUST-E0746
  for the kernel of a `#[gpu]` function and of a `par_for!` call too, not only for `#[kernel]` items of a `#[gpu]`
  module. Crates without the setting are unchanged.
- budget-kit row W8 (m11.kit4): a whole step (diffuse, step, binning with the scatter, a deposit folded into the
  field, retire, a scan of alive flags, compaction and spawn) as one timed scope, checked against a host model
  including a step where the capacity clamps; the note lists the storage buffers each kernel binds.
- budget-kit cost split (m11.cost): W8's note gives the GPU time per batch and per kernel, and rows W8a-W8d
  time the step without bins, with coarser bins, with one fused particle kernel and with the lifecycle every 4th
  step.
- One error for a refused `#[gpu]` module (m11.diag): when the macro refuses a module, the structs it hands back
  keep the `Clone`, `Copy` and `GpuPod` impls a successful expansion adds (where no impl was written by hand and every
  field is a known `Copy` type), so host code that uploads one of them no longer adds a misleading E0277 "not a GUST
  GPU POD type" next to the GUST error. `GUST-E0811` now shows a typed binding (`let a: [u32; 3] = [1, 2, 3];`).
- `if`/`else` as the whole initializer of a `let` (m12.ifx): `let w: u32 = if c { a } else if d { b } else { e };`
  (typed, or untyped when a branch tail shows the type) lowers to a local declared before the `if` and assigned in
  each branch, so the condition is evaluated once and exactly one branch runs. Scalar (`bool`, `i32`, `u32`, `f32`)
  and vector values only; an `if` without `else`, an `if let`, an `if` anywhere but the whole initializer of a `let`,
  and an array, struct or matrix value stay `GUST-E0811`.
- An untyped value `match` (m13.matchu): `let x = match e { 0 => 1u32, _ => 2u32 };` takes its type from an arm by the
  rule of an untyped value `if`, and lowers as the typed form does. When no arm shows a type, it stays `GUST-E0419`
  and the message names the typed form.
- Example event-drain (m11.events): a bounded GPU-to-host event queue that the host drains late, without
  blocking the frame.
- The browser page of web-vector-add (m11.web) runs a launch past a lowered workgroup limit from the split
  artifact, and reports the fallback as `DeviceLimit` with the per-dimension limit; `check-web` checks both.
- `KernelDescriptor::split` (m11.g4a, D208): every GPU `grid` kernel carries a split variant, compiled only when used,
  with one hidden launch-base uniform that its entry point adds to the invocation id. It is the ground for launches
  past the per-dimension workgroup limit (used by the host since m11.g4b). The kernel's own Slang,
  bindings, content key and artifacts do not change.
- `mul_add`, `hypot` and integer `pow` in compute kernels (m11.math3, D205): `a.mul_add(b, c)` lowers to `fma` (a
  driver may fuse it or not; judged by the bound of the unfused evaluation, D39), `x.hypot(y)` to a scaled helper
  (bound 22 ULP; infinite, NaN and subnormal operands are outside the domain) and `b.pow(e)` on `u32` and `i32` to a
  square-and-multiply helper (exact inside the no-overflow domain). The three names are now reserved as method names
  (`GUST-E0328`), so a struct method named `pow`, `hypot` or `mul_add` in a `#[gpu]` module is refused, and a user
  name `fma` is renamed in the emitted Slang (`__gust_r_fma`, a new artifact content key for a program that has one).
- More math methods for compute kernels (m11.math2): `round` (half-way cases away from zero), `signum` (`f32` and
  `i32`), `to_radians`, `to_degrees`, `asin`, `acos` and `rem_euclid` (`f32`, `i32`, `u32`). `round`, `signum` and
  `rem_euclid` lower to `__gust_`-prefixed helpers defined only in a module that calls them. The seven names are
  reserved as method names (`GUST-E0328`), and an unsuffixed integer literal operand of `rem_euclid` is `GUST-E0326`.
  A user helper, local or parameter named `asin` or `acos` is renamed in the emitted Slang (`__gust_r_asin`), so a
  program that uses one of those names gets new emitted text and a new artifact content key. `hypot`, `mul_add` and integer `pow` came in m11.math3. The `f32` `rem_euclid` helper ends its halving loop by a
  flag, not by a float-compare `break` (m11.fm): on the RTX 5090 with NVIDIA driver 610.88 that form ran a loop of
  more than 128 steps the wrong number of times, so remainders of large quotients were wrong.
- `gust_algo::dispatch_batch_in_scope` (m11.scope; in the unpublished `gust-algo`): dispatches a caller's own batch
  and counts it in the enclosing `timed` scope.
- `gust_algo::scan::exclusive_into` and `inclusive_into` (m11.fric1b; in the unpublished `gust-algo`): a scan into
  an output buffer the caller owns, so a caller that scans every step need not allocate the result per step (each call
  still builds its schedule, calls and host-side values, and a cold device pool can allocate the scan's temporaries);
  `exclusive` and `inclusive` now allocate and call them. A wrong output length is the new `Error::Length` (`Error` is
  `#[non_exhaustive]`), refused before any dispatch.
- `#[gpu(crate = <path>)]` and the `crate(<path>);` clause of `par_for!` (audit S6, D48): for a crate that reaches
  `gust` through another crate's `pub use gust;`, the macro rewrites the `::gust::` paths of its output to the given
  path (`::inner::gust`). `::gust_wgpu` stays literal, so the function form and `par_for!` still need a direct
  `gust-compute-wgpu` dependency. An addition, not a break; a malformed or repeated `crate = ..` is `GUST-E0701`.
- The SPIR-V route (m9.rt2, D172, D174): the opt-in Cargo feature `spirv-route` of `gust-compute-wgpu` and
  `gust-compute` builds Vulkan compute and pixel pipelines from slangc's SPIR-V (wgpu passthrough shaders) and falls
  back to WGSL, with a recorded reason (`HeadlessDevice::route_events`, `Route`, `RouteEvent`, `SPIRV_ROUTE`), when the
  device or the kernel cannot take it. With the feature on, the generated Slang clamps array indices, guards integer
  division and remainder, and zeroes workgroup memory; the WGSL text does not change with the feature off. The route
  needs run-time compilation (a build with `slang-runtime`, which the `native` and `web` profiles refuse): precompiled
  artifacts and those builds stay on WGSL. See SEMANTICS section 15.
- Capabilities in the build profile. `GUST_PROFILE` takes `<target>(+<capability>)*`, and `subgroups` is the first
  capability (`dev+subgroups` is the test profile, `native+subgroups` the strict one; `web+subgroups` and a capability
  on `cpu` are refused, `f16` and `atomics64` are reserved names). `gust::capability` (`Capability`, `enabled()`) and
  `cfg(gust_capability = "..")` read it.
- `[package.metadata.gust]` in a kernel crate's `Cargo.toml`: `profiles` (the build profiles the crate declares; the
  default is `["native", "web", "cpu"]`), `limits = "portable"` and `routes`. A malformed table is `GUST-E0753` with the
  line and column.
- Variants. `#[variant(of = kernel, requires(..))]` gives a kernel another body for devices that have a capability
  (the aliases `vulkan` and `webgpu` are the sets `subgroups` and none), and the macro checks that every declared
  profile has a body (`GUST-E0740` to `GUST-E0744`, `GUST-E0750`). `cargo gust` reads and writes artifact record
  schema 4 and manifest schema 3 for them; kernels without variants keep the bytes they had.
- Subgroup operations (21, as shadow functions such as `subgroup_add`, `subgroup_ballot`, `subgroup_shuffle`), accepted
  only in a body that requires `subgroups` and only where every invocation reaches them (`GUST-E0745`, `GUST-E0747`,
  `GUST-E0751`). The WGSL that Slang writes for them is repaired for the pinned `naga` by a text fix-up, in the
  run-time compiler, the reflected bridge and `cargo gust build`. They ran on an RTX 5090 (subgroup size 32) and on
  lavapipe in CI (size 8), the two m8.z forms of `subgroup_broadcast` (`i32` with a literal lane, `f32` with a computed
  lane) included (gpu-software run 42573264225, `dev+subgroups` step); no browser has run one, and the Radeon 890M has
  not run the fixtures.
- `gust-compute-wgpu` opens its devices with the capabilities of the build (`DeviceOptions::capabilities` and
  `with_capabilities`, `HeadlessDevice::capabilities()` and `subgroup_sizes()`), refuses a request the adapter cannot
  meet when the device opens, and refuses a kernel whose `requires` the device does not meet before launch
  (`Error::MissingCapability`, `Error::KernelTarget`, `Error::SubgroupSize`; the enum is `#[non_exhaustive]`).
- An opt-in portable floor: `limits = "portable"` checks every `#[kernel]` of a `#[gpu]` module against
  `gust::limits::PORTABLE`, WebGPU's default limits (`GUST-E0746`).
- Build-time routing. `#[gpu(route = "tag")]` on a module or a function sends its kernels to the CPU or the GPU for a
  whole build; the tags are declared in `[package.metadata.gust.routes]` (`GUST-E0748`, `GUST-E0749`) and chosen by a
  `gust.toml` beside the application's manifest. `cargo gust build`, `check`, `run` and `test` read it, set one
  `GUST_ROUTE__<package>__<tag>` variable per tag and write `gust-artifacts/routes.json`; `cargo gust run` and `test`
  are new. Without a `gust.toml` and without route tags a build is exactly what it was. The driver reads the profile
  from its command line and environment, so it also sets `GUST_ROUTED_PROFILE` to the profile it resolved the routes
  for, and the `#[gpu]` expansion of a routed module fails the compilation of its crate, naming both profiles, when
  cargo's own view differs (a target from `build.target` or `CARGO_BUILD_TARGET`, a custom profile that inherits
  `release`, a `GUST_PROFILE` set only in the config's `[env]`) instead of routing the kernels for another profile.
  Plain cargo sets nothing and is unchanged; a switch between plain cargo and `cargo gust` rebuilds the routed crates
  and the application, not `gust`. A `GUST_ROUTED_PROFILE` set by hand to anything but `dev`, `native`, `web` or `cpu`
  (an empty value included) is a compile error of its own that names the variable, the value and the four profiles.
- A hidden `gust::profile::is_profile` (the check the `#[gpu]` macro writes for a routed module; not public API).
- New public modules of `gust-compute`: `gust::capability`, `gust::limits`, `gust::target` (`Target`, and the hidden
  `GpuKernel` marker), `gust::routes` (`variable_name`, `VARIABLE_PREFIX`) and `gust::routed` (below).
- Methods (M9, slice a1). A `#[gpu]` module may hold one `impl S { .. }` block per struct, with `&self` methods that
  take value parameters and return a value; a call `recv.m(args)` works on a storage element (a read-write one
  included), a field of a uniform or a local (the method reads a copy); a whole uniform is `GUST-E0321`. In Slang the
  methods are members of the struct. Part 2 below adds the rest. In this first part (a1): `&mut self` and `self`
  methods are `GUST-E0116` in this part (part 2 below accepts them), a call of one on a storage, uniform or
  workgroup place is `GUST-E0333` (a texture receiver is `GUST-E0735`), an `impl` for a type the module does not
  define is `GUST-E0121` and a method named like a built-in method, a swizzle, a Slang member keyword or a field of
  its struct is `GUST-E0328`.
- A device handle that follows the route. `gust::routed::RoutedDevice` is one device type whose calls run each kernel on
  the target its build resolved, so a kernel call is the same source whether `gust.toml` routes the kernel to the CPU or
  to the GPU (`RoutedDevice::with_gpu(HeadlessDevice::new()?)`, or `RoutedDevice::<NoGpu>::cpu_only()`; buffers from
  `device.buffer(&[..])`, read with `buffer.read(&device)`). The `#[gpu]` macro writes one more line per kernel, an
  `impl gust::routed::Routed` that names the kernel's side (`OnGpu` or `OnCpu`); a GPU-routed kernel on a handle with no
  GPU is `Error::NoGpu { kernel }`, never a panic. It is additive: `CpuDevice`, `HeadlessDevice` and every
  explicit-device call are unchanged, and `gust` still does not depend on `gust-wgpu`. Limits: storage buffers only (no
  uniforms, textures or samplers), calls are synchronous, a call that changes side copies the whole buffer, and there is
  no GPU backend on wasm32 (`RoutedDevice<NoGpu>` works there).
- Methods, part 2 (M9, slice a2). `&mut self` methods (lowered as Slang `[mutating]`; callable on a `let mut` local, a
  field or an element of one, and on nothing else: a storage, uniform, workgroup or invocation-id place stays
  `GUST-E0333`, so do a `let mut c = out[i]; c.bump(); out[i] = c;`), `self` by value, associated functions without a
  receiver (`static` in Slang, called `S::make(..)` or `Self::make(..)`), `Self` as the name of the struct in types,
  literals and paths, several `impl` blocks for a struct, `impl self::S`, and calls between methods and helpers in both
  directions. `GUST-E0421` refuses a `&mut self` call whose order of evaluation on the GPU would differ from Rust's: in
  the bound of a `for` range (the Slang loop evaluates its end bound first), anywhere in the place of an assignment
  or compound assignment (Slang evaluates the call in the index first), in the value of `/=`, `%=` or `^=` whose
  place has an index (Slang lowers them to helpers that compute the place first), and in the value of `*=` in a
  module that names a matrix. In a `&mut self` method, `self` as a value (`let c = self;`) is `GUST-E0116`: Rust binds a
  reference there and Slang copies. A helper named like a method, or like a field of the struct whose method calls it,
  is `GUST-E0328`
  (Slang resolves an unqualified call to the member first). An attribute on an `impl` block is `GUST-E0115`.
- Fixed-size array layouts (m9.r2b, D159). `gust::TypeLayoutKind::Array { element, count }` and
  `TypeLayout::array(element, count)` describe `[T; N]` (size `element.stride * count`, the element's alignment). 39
  `GpuPod` impls, `[T; N]` for `N` in 1 to 32 and 64, 128, 256, 512, 1024, 2048 and 4096 (no blanket impl, so `[T; 0]`
  has none), when `T: GpuPod`, `T`'s std430 stride equals its Rust size and `T` is not an array; a hand-written element
  that breaks the rule fails when `LAYOUT` is used (E0080; a post-monomorphisation constant, so `cargo build` reports it
  and `cargo check` may not), `Vec3`, `IVec3`, `UVec3` and `Mat3` are not `GpuPod`, and the `on_unimplemented` note
  names the lengths. Arrays are `StorageV1` or `StorageV2` types (an array of vectors, matrices or structs of them) and
  never `Std140V1` (D159's scope: uniform arrays are refused for now, E0215). The reflection cross-check compares a host
  array with the schema-4 reflection (count, element stride, element, size), and `gust-compute-wgpu`'s binding checks
  accept the array kind. The enum is `#[non_exhaustive]` on `release/0.1` too, so the new variant is not a break (a
  `match` outside the crate already needs a wildcard arm). No `#[gpu]` module can name an array yet; that is the macro
  half of the slice (r2a).
- Enums and the statement `match` (M9, slice e1). A `#[gpu]` module may hold a field-less `enum`
  (`enum E { A, B = 3, C }`; the macro adds `Clone`, `Copy` and `#[repr(u32)]`, `#[repr(i32)]` is allowed, the user
  derives `PartialEq, Eq`). Values are locals, parameters and results of helpers, compared with `==` and `!=`, and cast
  with `as u32` (`as i32` for a signed enum) only. A statement `match` on an enum (`E::A => { .. }`,
  `E::A | E::B => { .. }`, `_ => { .. }`) becomes a Slang `switch`; a `return` in an arm is legal in a helper and stays
  `GUST-E0415` in a kernel with workgroup memory or a barrier. Refused: a data variant, a computed discriminant, a
  missing `PartialEq` or an `as` to another type (`GUST-E0122`), an enum in a struct field, a buffer, a uniform,
  workgroup memory, an `Option` or a `Result` (`GUST-E0211`), a `break` or `continue` in an arm aimed at the loop around
  the `match` (`GUST-E0417`), a guard (`GUST-E0418`), bindings and other patterns (`GUST-E0521`), other scrutinees
  (`GUST-E0515`) and methods on an enum (`GUST-E0121`). The value form of `match` is in slice e2 below. On an RTX 5090
  the fixture runs equal to a hand-written table, and the evaluation order of calls in a scrutinee, in `==` and `!=`,
  and in enum arguments is Rust's.
- The value form of `match` and integer patterns (M9, slice e2). `let x: T = match e { .. };` with a typed `let` is
  accepted for an enum, `u32` or `i32` scrutinee; an arm is an expression, or a block that ends in an expression or a
  `return`, and the result may be a struct. An integer `match` (statement or value) takes literal patterns (`0`,
  `1 | 2`, `3u32`, `-1i32`, within 32 bits) and needs a final `_`. It lowers to `T x;` and a `switch` whose arms assign
  `x`. A `match` that gives a value anywhere else, a function's tail included, is `GUST-E0419`; ranges, bindings and
  constants as patterns stay `GUST-E0521`. The scrutinee is read once and the operands of an arm are evaluated in the
  order of Rust (measured), so nothing is refused for order. On an RTX 5090 the fixture runs equal to hand-written
  tables on the GPU and the CPU twin.
- Tuples (M9, slice t). A tuple value `(a, b)` and type `(u32, f32)` of two to eight elements (scalars, vectors,
  matrices, structs, enums, or a tuple of tuples) is a local, a parameter, the result of a helper or a method and a
  method argument; `t.0`, `t.0 = e`, `f().1`, `let (x, y) = f();` and `let (x, y): (u32, f32) = f();` are accepted. It
  lowers to Slang's `Tuple<uint, float>`, `makeTuple(a, b)` and `._0`; `Tuple` and `makeTuple` join the renamed names.
  Refused: a tuple in a struct field, a buffer, a uniform or workgroup memory, or a resource as an element
  (`GUST-E0212`); more than eight elements, one element, an array, reference, `Option` or `Result` element, a comparison
  of a visible tuple (not supported yet), `Some((..))` and `.8` (`GUST-E0213`); a tuple struct (`GUST-E0104`); a nested
  pattern, `_` or `..` in a destructuring (`GUST-E0319`, whose text now allows the tuple pattern); a tuple as a `match`
  scrutinee (`GUST-E0515`). The elements are evaluated in the order of Rust (measured), so nothing is refused for order.
  On an RTX 5090 the fixture runs equal to hand-written tables on the GPU and the CPU twin.
- Arrays as values (M9, slice r1). `[T; N]` with a literal `N` above zero and a scalar, vector, matrix, struct or enum
  element is a typed local, a parameter, the result of a helper or a method, and an argument; literals `[a, b]`, repeats
  `[e; N]` (one temporary, then `{ t, t, .. }` up to 16 elements and a fill loop above), `a[i as usize]` and `a[2]`,
  `a[i] = e`, `a[i] += e` and `a.len()` are accepted. `usize` is accepted as the cast of an index only (`GUST-E0334`; it
  was `GUST-E0201` and `GUST-E0202`). Refused: a zero or non-literal length (`GUST-E0216`), a nested array or a tuple,
  `Option`, `Result` or reference element (`GUST-E0217`), a slice (`GUST-E0111`), `for x in a` (`GUST-E0409`), an array
  in a struct field, buffer, uniform or workgroup memory (`GUST-E0813`), an array in a tuple (`GUST-E0213`), and an
  assignment to an element whose index a `&mut self` call in the value changes (`GUST-E0421`: Rust runs the value first,
  Slang the index). The same `GUST-E0421` rule now covers a storage or workgroup element (`out[c.n] = c.next()`,
  `out[c.n] += c.next()`, `wg[w.n] = w.bump()`), which earlier slices accepted: that form gave another element than the
  CPU twin on the GPU with the pinned Slang (2026.21 reads the index first; 2026.20 called first), so this refuses a
  form that main accepted. On an RTX 5090 the fixture runs equal to hand-written tables on the GPU and the CPU twin.
- Arrays in structs and storage (M9, slice r2a, macro half). A struct field `[T; N]` and a buffer element `[T; N]`
  (`RWStructuredBuffer<[T; N]>`, `StructuredBuffer<[T; N]>`) are accepted, `N` in 1..=32 or 64..=4096 by powers of two
  and `T` a scalar, a 2- or 4-wide vector, `Mat2`, `Mat4` or a struct of the module. New: `GUST-E0214` (a `Vec3`,
  `UVec3` or `Mat3` element) and `GUST-E0215` (an array in a uniform); `GUST-E0216` also names the stored length set.
  `.len()` of a field or an element is its constant (a receiver with a call is `GUST-E0306`); `==` on them is
  `GUST-E0811`. A field of array type was `GUST-E0813` before. The `GUST-E0421` rule already covered every indexed
  place; field arrays of storage elements are covered by tests and a fixture.
- Non-capturing closures (M9, slice c, D160). `let f = |x: f32, y: f32| -> f32 { .. };` with typed parameters, an
  explicit result type and a block body, bound immutably and called as `f(a, b)` in a kernel, a helper or a method. Each
  closure is hoisted to a Slang function `__gust_cl_<owner>_<n>` with its parameters by value. A closure captures
  nothing and is not a value. New: `GUST-E0329` (a capture, or `move`; an earlier closure is a capture), `GUST-E0330` (a
  closure used as a value, `let mut f`, an annotation), `GUST-E0331` (a missing type), `GUST-E0332` (a closure in a
  closure); `GUST-E0314` now names only the forms with no lowering (`async`, `static`, `const`, `for<..>`, attributes);
  `GUST-E0328` also covers the name of a closure; `GUST-E0421` also covers a closure call in a `for` bound. A closure
  body is judged as a helper (no barrier, subgroup, atomic, `Workgroup` or resource). A closure was `GUST-E0314` before.
  On the RTX 5090 the fixture runs equal to hand-written tables on the GPU and the CPU twin, including the order of the
  arguments of a closure call.
- Added (m9.sen): the GPU test `driver_sentinel` for the NVIDIA array defect (D168, D169). It runs three `#[gpu]`
  kernels shaped like the investigations' programs and expects the defect's wrong values on the RTX 5090 (Vulkan) and
  Rust's values on other non-NVIDIA adapters, so a driver or toolchain change that makes these programs compute Rust's
  values fails the test, the cue to re-measure.
- Traits with static dispatch (M9, slice g1, D170).
  `trait T { fn m(&self) -> R; fn n(self) -> Self; fn k(&mut self, ..); }` with methods that have a receiver and no
  body, and `impl T for S` for a struct or a field-less enum of the module. A trait lowers to a Slang `interface` and
  each impl to an `extension S : T`; a call is the concrete method, by method syntax or by `T::m(&s, a)`, `T::m(s, a)`
  and `<S as T>::m(&s, a)` on a place (the path forms are rewritten to `s.m(a)` for validation and Slang only; the CPU
  twin keeps the call as written). New: `GUST-E0124` (a trait form outside the contract: a default body, an associated
  item, a supertrait, a generic trait or method, `&mut self` on an enum), `GUST-E0126` (a path call whose receiver is
  not a place) and `GUST-E0218` (`dyn`, `impl Trait`, a trait used as a type). `GUST-E0121` also covers a trait impl for
  a foreign type and a blanket impl; `GUST-E0328` also covers a trait method named like an inherent method of an
  implementing type, or declared by two traits one type implements. A trait impl was `GUST-E0102` or `GUST-E0121`
  before. The Slang names of the stdlib interfaces (`IFloat`, `IInteger`, ..) are renamed in a user trait.
- Generic helpers and methods with trait bounds, static specialisation (M9, slice g2, D170).
  `fn f<T: A + B>(t: T) -> T`, `fn f<T>(t: T) where T: A`, and `impl S { fn m<T: A>(&self, t: T) }` take type parameters
  bounded by traits of the module (`Copy` is accepted and dropped); the type arguments are inferred from the arguments,
  and `T` is written as a whole parameter, result or `let x: T` type. A struct, a unit enum or a struct with array
  fields can be the argument. Slang gets `T f<T : A & B>(T t)` and specialises it. New: `GUST-E0123` (a turbofish, or a
  type parameter no argument determines) and `GUST-E0125` (a bound that is not a trait of the module nor `Copy`: a std
  trait, `?Sized`, `for<..>`). `GUST-E0114` now means a generic kernel, closure, associated function without a receiver,
  const generic, lifetime or default, or `T` nested in an array, tuple or reference; `GUST-E0328` also covers a type
  parameter named like an item of the module, a dialect type or an id type. A generic trait method is `GUST-E0124`, and
  every type parameter needs a trait of the module as a bound (`Copy` alone, or none, is `GUST-E0125`). Calls through a
  bound are covered by the by-name call graph (`GUST-E0120`, D154), so every impl is validated as a helper. Generic
  structs and enums stay `GUST-E0103`.
- Fixed (m9.f1): a method call with a `<` comparison argument before another argument, such as `s.m(a < b, c)`, failed
  in slangc with an undefined `__gust_keep`, because the scan that defines that helper did not visit method calls.
- Fixed (m9.shift): a constant shift amount outside 0..32 (`x << 34u32`, `v >>= 32`) is refused with `GUST-E0335`;
  rustc refuses it when building, and naga used to reject the generated WGSL with an error that was not a GUST
  diagnostic. Known gap: an amount the macro does not see as constant (a literal sum, a local bound to a literal) is
  folded by Slang and still rejected by naga. A run-time amount is unchanged and masks to its low 5 bits (KM-04).
- Fixed (m9.pa): a kernel whose buffer element is or holds a fixed-size array (`RWStructuredBuffer<[u32; 4]>`, a struct
  with an array field, arrays of vectors and of structs) now builds through `cargo gust build` and runs from its
  precompiled artifact. The record has an `array` layout kind (`count` and a nested `element`), and the fill reads it
  from the reflection. An array of arrays is `GUST-E0217` in the macro (the tool refuses one too). The record
  schema stays 1: an older tool refuses the unknown kind by name.
- `gust::routed::Error::downcast_gpu::<E>()` (m10.api2a.1, G17) returns the GPU backend's own error when the error
  is `Error::Gpu`, as `gust::map::Error::downcast_ref` does for the map functions:
  `error.downcast_gpu::<gust_wgpu::Error>()`.
- `Debug` for the `gust-compute-wgpu` handles (m10.api2a.1, W2): `HeadlessDevice`, `GpuBuffer<T>`, `GpuUniform<T>`,
  `GpuPool<T>`, `StagedGraph`, `BufferDispatch` and `WgpuJob` print ids, lengths and counts, never a raw wgpu handle.
- `Artifact::with_format`, `with_key`, `with_bytes`, `with_reflection`, `Artifact::new` and `ModuleDescriptor::new`
  (m10.api2a.1): the constructors that the `#[non_exhaustive]` structs of B6 need (B5's record structs get none; only
  the crate builds them).
- `HeadlessDevice::execute_graph_timed` (m10.ts2, D194) runs a `StagedGraph` like `execute_graph` and also reports
  `GraphReport::gpu_elapsed`, the GPU time from the beginning of the first dispatch pass (compute, indirect or `pixel`)
  to the end of the last; copies between dispatches are inside, uploads before and read-backs after are not. `None`
  on an adapter without timestamp queries or for a graph that ran no dispatch pass, and always `None` from
  `execute_graph`, which takes no lock and is otherwise unchanged. Native only. An addition: `GraphReport` is
  `#[non_exhaustive]`. If reading the timestamps fails, the device's timestamp read-back buffer can stay mapped and a
  later timed call on that device can fail (also true of `dispatch_batch_timed`).
- The guide (m10.k0 to m10.k3, D182): the documentation-only modules `gust::guide` and `gust_wgpu::guide`, written as
  rustdoc chapters (why GUST, install and a first program, the authoring model, running kernels, GPU concepts,
  profiles and routing, semantics and the twin, the newer language features, the browser, benchmark methods,
  stability and platforms, and internals for contributors). Each listing is a doctest or a copy of a region of a
  gallery program, and every public type has an example (m10.k2). The modules hold nothing but empty chapter modules,
  and the chapter set carries no semver promise. The ten gallery programs (`gallery/`) belong to the repository, not to
  the packages.

### Deprecated

- The f32/u32 compatibility family (m10.api2a.2, audit W3): 13 functions and 6 types are `#[deprecated(since = "0.2.0")]`.
  They still work and are **removed at 1.0**. A call or a `use` of one warns, so a build with `-D warnings` needs the
  typed call. Each has a typed replacement that already exists:

  | Deprecated | Use instead |
  | --- | --- |
  | `HeadlessDevice::create_f32_buffer` | `create_typed_buffer` |
  | `write_f32_buffer`, `write_f32_buffer_timed` | `write_typed_buffer`, `write_typed_buffer_timed` |
  | `read_f32_buffer`, `read_f32_buffer_timed` | `read_typed_buffer`, `read_typed_buffer_timed` |
  | `submit_f32_buffers` | `submit_buffers` with `BufferBinding` |
  | `dispatch_f32_buffers`, `dispatch_f32_buffers_timed` | `dispatch_buffers`, `dispatch_buffers_timed` with `BufferBinding` |
  | `submit_f32_batch` | `submit_batch` with `BufferDispatch` |
  | `dispatch_f32_batch`, `dispatch_f32_batch_timed` | `dispatch_batch`, `dispatch_batch_timed` |
  | `dispatch_f32`, `dispatch_u32` | `create_typed_buffer`, then `dispatch_buffers` (or the kernel's typed `dispatch`), then `read_typed_buffer` |
  | `F32Binding`, `U32Binding`, `F32BufferBinding` | a `GpuBuffer<T>` and `BufferBinding` |
  | `F32BufferDispatch` | `BufferDispatch` |
  | `DispatchOutput`, `U32DispatchOutput` | `read_typed_buffer` on the buffers |

### Changed, and may break code written for the unpublished 0.1.0 line

These are the differences from `release/0.1`, the branch that was prepared as 0.1.0 and never published. They matter to
code built from that branch and to this repository's fixtures; code written for the registry starts at 0.2.0.

- **B1, part 1: `KernelDescriptor` is `#[non_exhaustive]`** and has new fields (`variant`, `requires`, `target`).
  A struct literal, or a struct update from a base value, no longer compiles outside `gust-compute`. Migration: build
  one with `KernelDescriptor::new(module, name, entry_point, workgroup_size, parameters, slang_source)`, which sets the
  grid shape, no artifacts, the portable variant, no capability and the GPU target, and change a field with its
  `with_*` setter (`with_shape`, `with_source`, `with_artifacts`, `with_variant`, `with_requires`, `with_target` and
  the others). Kernels written with `#[gpu]` need no change. `cargo semver-checks` lists this one.
- **B1, part 2: the `GpuKernel` bound.** The generic entry points of `gust-compute-wgpu` and the runs of `StagedGraph`
  require the `GpuKernel` marker. `#[gpu]` kernels get the marker from the macro, so they need no change. A
  hand-written `Kernel` impl that runs on `HeadlessDevice` adds `impl gust::target::GpuKernel for MyKernel {}`;
  without it the call is E0277 with a message that says so. The semver tool does not list this change (the marker is
  `#[doc(hidden)]`).
- **Subgroup names are reserved in a `#[gpu]` module** (`GUST-E0745`). A function of a `#[gpu]` module, a kernel or a
  helper, can no longer be named like one of the 21 subgroup operations (`subgroup_add`, `subgroup_size`,
  `subgroup_ballot` and the rest, listed in `docs/SEMANTICS.md`), because a call of the name is that operation. A 0.1.0
  module that has a helper with one of these names no longer compiles, with an error on the function. Migration:
  rename the function. It is not part of B1 (the semver tool cannot see it: it is a macro check); no example or fixture
  of this repository had such a name (the unit test that pins the error is the one place that writes one).
- **B3: recursion is refused in every `#[gpu]` module** (`GUST-E0120`). The validator builds a conservative call graph
  from names (`f(..)` to the helper, `x.m(..)` to every method named `m`, `S::f(..)` to the function of `S`) and refuses
  a cycle. A 0.1.0 module that routed a kernel to the CPU and kept a recursive helper compiled before, because a
  CPU-routed module is not translated, and so did a GPU-routed module whose recursive helper was never dispatched
  (slangc ran only at dispatch); with 0.2.0 the same source is `GUST-E0120`, because the check runs wherever the
  `#[gpu]` module is validated. Migration: rewrite the recursion as a `for` loop with a fixed trip count. No example of
  this repository had a recursive function; `crates/gust/tests/diagnostics.rs` had three recursive helpers (fixtures for
  the Slang line table), which were rewritten to put the recursive call into the Slang text. A call `x.m(..)` also
  counts as a call of every method named `m` of another struct, so rename a method that calls another struct's method of
  the same name.
- **B4: more names are renamed in the emitted Slang** (`Tuple`, `makeTuple`, `this`, `interface`, `extension`, and the
  46 interface names of Slang's standard module, `IFloat`, `IInteger`, `IComparable`, `__BuiltinType` and the rest,
  `STDLIB_INTERFACES` in `crates/gust-macros/src/slang/collisions.rs`). M9 uses `Tuple<..>` and `makeTuple` for tuples
  and `this` for method receivers, and emits a user `trait` as an `interface` and an impl as an `extension`, so a user
  name equal to one of these is emitted as `__gust_r_<name>`, as the 0.1.0 names of the collision table already were
  (D81). A 0.1.0 module with any user name of one of these spellings (a struct, field, local, helper or parameter; 0.1.0
  had no enums) gets other Slang text, hence another content key for its precompiled artifacts. Migration: run
  `cargo gust build` again and commit `gust-artifacts/`; the source needs no change, and a slangc message shows the
  Rust spelling again. Measured on slangc 2026.22 for `interface` and `extension`: as a local, field, helper,
  parameter or struct on its own the word compiles, and a user struct, helper or global of that name placed before an
  emitted `interface` or `extension` fails (E20001); the rename removes that. Not measured: how many 0.1.0 modules use
  such a name (no example of this repository does; the tests that use one are the renaming's own). The same table now
  also holds the 18 scalar math intrinsics the float math methods emit (`abs`, `atan`, `atan2`, `ceil`, `clamp`, `cos`,
  `exp`, `exp2`, `floor`, `log`, `log2`, `max`, `min`, `pow`, `sin`, `sqrt`, `tan`, `trunc`) and the other Slang
  intrinsics the emitter writes unqualified (`asint`, `asuint`, `countbits`, `GroupMemoryBarrierWithGroupSync` and
  `WaveActiveAllTrue`, `WaveActiveAnyTrue`, `WaveActiveBallot`, `WaveActiveBitAnd`, `WaveActiveBitOr`,
  `WaveActiveBitXor`, `WaveActiveMax`, `WaveActiveMin`, `WaveActiveProduct`, `WaveActiveSum`, `WaveBroadcastLaneAt`,
  `WaveGetLaneCount`, `WaveGetLaneIndex`, `WavePrefixProduct`, `WavePrefixSum`, `WaveReadLaneAt`,
  `WaveReadLaneFirst`, `WaveShuffle`), so a user local, parameter or helper of one of these names no longer captures
  the emitted call. A program with such a name now gets different emitted text and a different artifact content key
  (a program without one is unchanged); run `cargo gust build` again and commit `gust-artifacts/`.
- **B5: the record structs and `Route` of `gust-compute-wgpu` are `#[non_exhaustive]`** (m10.api2a.1, W8 and W13).
  `PipelineCacheStats`, `PoolStats`, `DispatchTiming`, `TransferTiming`, `GrowthRecord`, `TransferRecord`, `RouteEvent`
  and the enum `Route`. A struct literal or a struct update of one of the structs no longer compiles outside the crate,
  and a `match` on `Route` needs a wildcard arm (reading fields and `==` on a `Route` are unchanged). Migration: only
  the crate builds them, so a reader changes nothing; code that built one starts from `Default` where the type has it
  (`let mut t = TransferTiming::default(); t.bytes = ..;`, as `examples/signal-pipeline` now does) or compares the
  fields (as `examples/component-pool` now does for `GrowthRecord`, which has no `Default`). `cargo semver-checks`
  lists the six structs; `Route` and `RouteEvent` are new in 0.2.0 (not in the `release/0.1` baseline) and behind
  `spirv-route`, so they break no released version and the tool does not list them.
- **B6: `ModuleDescriptor`, `Artifact` and `Verified` are `#[non_exhaustive]`** (m10.api2a.1, G7a and G20), with
  constructors in the pattern of `KernelDescriptor`. Migration: `Artifact { format, key, bytes, reflection }` becomes
  `Artifact::new(format, key, bytes, reflection)`, `Artifact { bytes, ..BASE }` becomes `BASE.with_bytes(bytes)` (also
  `with_format`, `with_key`, `with_reflection`), and `ModuleDescriptor { name, kernels }` becomes
  `ModuleDescriptor::new(name, kernels)`. `#[gpu]` modules and `cargo gust` need no change (the macro and the tool
  emit the constructors); `Verified` is only produced by `verify_artifact`. `cargo semver-checks` lists these three.
- **B7: `HeadlessDevice::check_same_device` and `pool::EXACT_CLASS_BYTES` are `#[doc(hidden)]`** (m10.api2a.1, W1
  and W10). Both stay callable and keep their paths, so no program stops compiling; the semver tool lists a hide as a
  removal. Migration: none (the first is a support function of the tests, the second an allocator detail with no use
  outside the crate).
- `DeviceOptions::default()` and `HeadlessDevice::new()` now request `gust::capability::enabled()`. In a build with no
  capability that is the empty set, as before; in a `+subgroups` build they open a device with the feature or fail with
  `Error::MissingCapability`.
- Documented, not a break of 0.1.0 code: a route flip changes which device a kernel's call sites compile against. A
  kernel call names its device, so a kernel routed to the CPU has no `GpuKernel` impl (its `HeadlessDevice` calls are
  E0277) and has `CpuDevice` calls instead, and flipping the route back reverses both. Only the calls of a generated
  element-wise map (`name::map`) are the same on either target. No 0.1.0 kernel is routed. The device handle that
  follows the route is `gust::routed::RoutedDevice` (m9.h1, D165), listed under Added.
- The pinned Slang is 2026.22 (`cargo gust slang install` fetches it); the 0.1.0 line stays on 2026.20. Artifacts
  built with 2026.20 fail `cargo gust check` ("the manifest was built with Slang `2026.20` but the installed helper
  reports `2026.22`"); run `cargo gust build` again (or pass `--allow-slang-mismatch`). The emitted WGSL of one
  kernel kind changes visibly: a compare-exchange now retries after a spurious failure (Slang #13918, read from the
  emitted text). That stays inside the weak contract of `atomic_compare_exchange`, but it is a change in GPU behaviour.
- A known departure from Rust, documented rather than refused: in an assignment whose index and value are atomics on
  the same cell (`out[atomic_add(&mut c[i], 1u32) as usize] = atomic_add(&mut c[i], 10u32);`) the GPU runs the index
  first (slangc 2026.22, read from the emitted WGSL; not run on a GPU), where Rust and the CPU twin run the value
  first, so the two store different values (SEMANTICS, "Known departure from Rust: two atomics on one cell in an
  assignment"; D176). Whether Slang 2026.20, the 0.1.0 line, ran the value first was not measured.

### A new dependency

`gust-compute-macros` depends on `toml` 1 (no default features; `std` and `parse`) to read `[package.metadata.gust]`.
It brings four more crates, so a build of `gust-compute` compiles five that 0.1.0 did not: `toml`, `toml_parser`,
`toml_datetime` and `serde_spanned` (MIT or Apache-2.0) and `winnow` (MIT). Each declares a minimum Rust of 1.85 or
lower, under the workspace's 1.90. The reason is that `cargo publish` rewrites a manifest, so a reader of the source
form that was written by hand would refuse the form a published crate carries. This is not a code break.

### Compatibility with the unpublished 0.1.0 line

The `semver` job of CI compares `gust-compute` and `gust-compute-wgpu` with the branch `release/0.1` (the unpublished
0.1.0; it is the baseline until 0.2.0 is on crates.io) with `cargo-semver-checks` 0.51.0, `--release-type patch`. On
the commit `9895659` (`ci.yml` run 43719222853, job `semver`; the job treats its findings as expected and stays green;
the commit after it changed this record only, so the counts hold), the job found, as a record of that commit and not of
the commit that will be published (the semver job will be run again on that one):

- `gust-compute`: 229 checks, 228 passed, 31 skipped, 1 failed: `struct_marked_non_exhaustive` for `KernelDescriptor`
  (B1), `ModuleDescriptor`, `Artifact` and `Verified` (B6). The tool says a new major version is required (for 0.x,
  a minor bump).
- `gust-compute-wgpu`: 229 checks, 224 passed, 31 skipped, 5 failed: `struct_marked_non_exhaustive` for the six record
  structs of B5; `inherent_method_now_doc_hidden` for `HeadlessDevice::check_same_device` and
  `pub_module_level_const_now_doc_hidden` for `EXACT_CLASS_BYTES` (B7); `type_marked_deprecated` (six types) and
  `type_method_marked_deprecated` (13 methods) for the f32/u32 compatibility family, which is deprecated, not removed
  (a warning, not a break).
- What the job cannot see: the `GpuKernel` bound (hidden from the docs), the changed defaults above, the `toml`
  dependency, and `cargo-gust` (a binary).

The tree holds 113 package and workspace manifests of examples, fixtures and tests (`examples/`, `tests/` and
`crates/gust-algo`) that already exist on `release/0.1`. This is what `git diff release/0.1 main` says of each, and
which gate of `main` builds it (`check-examples` builds the examples but `web-vector-add`, which `check-web` builds;
`check-cpu` their twins; `check-ui` the `tests/ui` fixtures; `check-dual`, `check-cpu-target`, `check-precompiled` and
`check-difftest` the fixture workspaces of the same names; `check-feature algo` and the Gpu suite `gust-algo`):

- **88 unchanged**: no file in the crate's directory differs. (Method, recounted at the M10 close: for each of the 113
  manifests, `git diff --name-only release/0.1 <commit> -- <the manifest's directory>` is empty. A nested crate
  counts in its parent's directory too.)
- **4 changed only in derived files**, source untouched: `examples/map-chain` (its committed artifacts, written again
  for Slang 2026.21), `tests/difftest/template` (its `Cargo.lock`) and the `tests/ui` crates `profile-native-artifact`
  and `profile-native-no-manifest` (one artifact file each).
- **21 changed in a source file or a manifest.**
  - Four are the B1 migration (both parts), the only edits that existing code needed: the `tests/ui` crates
    `typed-call-buffer-for-sampler`, `typed-call-buffer-for-texture`, `typed-call-sampler-for-buffer` and
    `typed-call-texture-ok` wrote a `KernelDescriptor` literal and now call `KernelDescriptor::new(..)` and add `impl
    gust::target::GpuKernel for Blur {}` (three of the `expected.txt` files only change a line number).
  - One is a version literal: `tests/precompiled/kernels` named its `gust` path dependency `0.2.0-dev` (it is `0.2.0`
    in the release); its manifest and one reflection file are also written again by the new Slang.
  - Six are deprecation migrations of slice m10.api2a.2 (the W3 deprecations): `examples/component-pool`,
    `examples/particle-step`, `examples/polynomial`, `examples/signal-pipeline`, `examples/vector-add` and
    `tests/precompiled/app` moved their `create_f32_buffer`, `read_f32_buffer` and `_timed` calls to the typed
    ones. The old calls still compile (deprecated, not removed), so these edits were not needed for 0.1.0 code to build.
  - Ten only gained things (and `tests/difftest` a re-stamped seed file): `crates/gust-algo` (the `evidence` module,
    an example, and opt-in GPU timestamps: `timed`, `Timed` and `GpuTime` report the summed GPU time of the batches
    that a closure of gust-algo calls dispatches on its thread, D194; additive; not published), `examples/web-vector-add` (an added `check-web` assertion that a subgroup
    request is refused, and re-written artifacts), `tests/cpu-target` and its `kernels` (a `routed` crate and a
    `variant` module), `tests/dual` with its `consumer` and `kernel-lib` (a routed module and binary), `tests/difftest`
    (the format 7 harness and the profile flags; `seeds.txt` takes the new format stamp and all eight program hashes),
    `tests/precompiled` (an expectation file) and the `tests/ui` workspace (new members and fixture crates).

By this comparison the only source edits that 0.1.0 code needed are the four B1 migrations. That is a statement about
the diff, not about a run: whether each gate is green on a commit is recorded in STATUS, and the gates that 0.2.0 adds
(`check-routing`, the `dev+subgroups` batches) only add fixtures.

## 0.1.0 (never published)

History, kept as a record. 0.1.0 was prepared as the first release and was never published (D177, the owner's choice of
2026-11-14): the packages named 0.1.0 are not on crates.io, there is no `v0.1.0` tag, and `release/0.1` stays a branch
with no tag. 0.2.0 will be the first public release and will build on it, with the changes its own entry lists (the
pinned Slang below is 2026.20; 0.2.0 pins 2026.22). The entry describes the state of that branch, an experimental
compiler from a restricted subset of Rust to Slang for compute kernels.

### What you can do

- Write a kernel as a Rust module marked `#[gpu]`. Rustc checks it as ordinary Rust, and the macro translates the
  syntax tree directly to readable Slang. Constructs outside the supported subset are rejected with a stable
  diagnostic code, `GUST-E....`, listed in [DIAGNOSTICS](docs/DIAGNOSTICS.md).
- The supported subset covers scalars, nested plain structs, vectors and matrices, `Option` and `Result` values,
  bounded `for` loops, uniform parameters, atomics, workgroup memory with barriers, and one-, two- and
  three-dimensional dispatch. [README](README.md#current-subset) has the list.
- Call a kernel with a typed `call`, `submit` or `dispatch` that checks element types, resource counts, access,
  layouts, aliasing and device limits. `#[gpu]` on a free function of scalars or vectors generates an element-wise
  map, and `par_for!` writes a loop as a kernel.
- Run kernels on a Vulkan compute adapter, or on WebGPU in the browser from `wasm32-unknown-unknown`, with typed
  buffers, a pipeline cache, ordered batches (`StagedGraph`), device-resident pools and vectors (`GpuPool`, `GpuVec`)
  and asynchronous readback. Every pipeline is checked against the layout that Slang reports before it is created.
- Run the same kernels as plain Rust: a kernel has a CPU twin in test and dual builds unless it opts out, and a
  build with `GUST_PROFILE=cpu` is a production CPU target with no GPU runtime.
- Compile ahead of time. `cargo gust build` compiles the kernels with Slang, verifies their layouts and writes the
  `gust-artifacts/` directory, which you commit; `cargo gust check` fails when it is stale. A release build embeds the
  artifacts and needs neither Slang, nor the native helper, nor `cargo-gust`.
- Compile at run time during development, through a feature of your own crate that turns on `slang-runtime`.
- Manage the toolchain with `cargo-gust`: `init`, `build`, `check`, `doctor`, and `slang install`, `locate` and
  `build-helper` for the pinned Slang release (2026.20, downloaded and checked by SHA-256, never shipped in the
  crates).

### Execution shapes and textures

`pixel` kernels (`#[kernel(shape = pixel)]`: one fragment per element, outputs written as storage buffers), the `Shape`
type and the 2-D texture and sampler types are part of this release and of the 0.x promise, so a minor release may
change them. Their evidence is narrower than the rest: a GUST `pixel` or texture kernel has run on one hardware
adapter, the RTX 5090 (Vulkan), and on the lavapipe software adapter, and on no other hardware. Headless Chrome on that
NVIDIA GPU has run a `pixel` kernel and no texture kernel. README, "Stability", says the same.

### Platforms and requirements

- Vulkan on Windows and Linux, WebGPU in the browser. macOS and Metal are not supported, and DX12 is not claimed.
- Rust 1.90 or newer.
- A C++ compiler (MSVC on Windows, g++ or clang++ elsewhere) for `cargo gust slang build-helper`, needed only for the
  run-time compile path and for authors who export artifacts.

### Known limits

- The error bound of a linear texture `sample` assumes a sampler with 8-bit filter weights, rounded to the nearest
  step; no specification gives that (WebGPU states no number; Vulkan requires `subTexelPrecisionBits` of 4 in core and
  of 8 for Vulkan 1.4 or Roadmap 2022) and the evidence is one adapter, so the bound can be exceeded, and its test fail,
  on a device that reports fewer than 8 bits (SEMANTICS, section 4).
- In the browser (`wasm32`) nothing blocks: a job's `wait`, and so a kernel's `dispatch`, returns `Error::WouldBlock`
  (any work it submitted will run). Submit, then await a readback (`read_typed_buffer_async`, `GpuVec::to_vec_async`).
- SPIR-V is exported and validated with `spirv-val` when it is on `PATH`, but the runtime executes the WGSL.
  Running the exported SPIR-V was planned for a 0.1.x release, which will not exist; 0.2.0 has the opt-in
  `spirv-route` feature instead (listed under Added).
- A crate that depends directly on both `gust-compute` and the unrelated crate `gust` fails with rustc error
  E0464, because both libraries are called `gust`. Renaming a dependency needs an `extern crate ... as gust;` line.
- The packaged crates are not test-runnable: their tests read files of the repository. Run the tests from a checkout.
- Kernels that use workgroup memory or barriers have no CPU twin yet: they must say `cpu = "unsupported"`, and a
  `dispatch` on them does not compile under the `cpu` profile.
- The algorithms crate of the repository (`gust-algo`: reduce, scan, compact) and the examples are not published.
