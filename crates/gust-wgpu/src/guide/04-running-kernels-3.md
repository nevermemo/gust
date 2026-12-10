```

Floating-point results of a GPU kernel are within the bounds of section 4 of
[SEMANTICS](https://github.com/nevermemo/gust/blob/main/docs/SEMANTICS.md), not guaranteed bit for bit against the
CPU: a device may fuse a multiply and an add. G4 avoids the question by choosing powers of two and small integers, so
every value is exact; a program with arbitrary floats should compare with a tolerance, as G2's tests do.

## Batches in your own encoder

A program that records its own passes on a shared device (`HeadlessDevice::adopt`) should not pay a queue submission for
every GUST batch: each extra submission costs host time every frame. `device.encode_batch(&mut encoder, &dispatches)`
records a batch into the encoder you pass and never submits it, so a frame can be GUST batch, your own pass, GUST batch,
one `finish` and one `queue.submit`. `EncodedJob::submitted(&index)` takes the index that `queue.submit` returned and
gives back the same `WgpuJob` that `submit_batch` returns, which you wait on or poll. `submit_batch` is those steps with
an encoder of its own. `device.submit_batch_read(&dispatches, &clear, &buffer)` is the one-submission form of a dispatch
followed by a read-back (it also zeroes the buffers in `clear`, which saves the separate submission that a recycled
zeroed output otherwise costs, provided the output comes from `uncleared_buffer`: `GpuVec::zeroed_on` still clears in a
submission of its own); `encode_batch_read` is its encode form. `device.gust_submissions()` counts the submissions GUST
itself makes, so a test can state a budget; on a shared device your own submissions are not in it.

The rules are those of one wgpu queue, which GUST does not change:

- Submissions run as if in submission order, so a later submission sees the writes of an earlier one with no barrier of
  yours; that is an order, not completion. Inside one encoder the order is the order of recording.
- `queue.write_buffer` lands before the next submission, so a write you queue after recording a batch and before your
  `queue.submit` is seen by that batch.
- Completion callbacks and mappings fire when the device is polled (by a blocking GUST call, by your poll, or by wgpu
  itself, possibly inside `queue.submit`); a mapping on a buffer the encoding writes is requested after your submission.
- GUST submits on its own account in `submit_batch`, `submit_batch_read`, `dispatch_batch_timed`, the read-backs
  (including the inspect read-back), `write_typed_buffer_timed`, the deprecated `dispatch_f32` and `dispatch_u32`, a
  recycled zeroed buffer's clear, pool growth and `execute_graph`; `encode_batch` and `EncodedJob::submitted` submit
  nothing. There is no timed `encode_batch`: the timestamp profiler's lock would have to be held across your submission.
- GUST cannot check that your encoder belongs to the GUST device (the one-instance rule of `adopt`), and it does not
  detect a wrong or early submission index: the job then waits for the submission you named.
- Keep every buffer the batch binds, and the `read` and `clear` buffers of the read forms, alive until your
  `queue.submit`: a pooled buffer dropped earlier can be handed out again and written before your submission runs.
- `EncodedRead::submitted` requests the read-back at once, so call it after your `queue.submit`. Called early, your
  submission is rejected (a buffer with a mapping pending); called with no submission behind it, the read-back returns
  stale bytes of an earlier read-back and nothing detects it. Drop an `EncodedRead` and its staging buffer is retired
  (never reused), because your encoder still copies into it. `PendingRead::finish` and `wait` refuse a device other
  than the one that made it (`Error::ForeignPersistentBuffer`).
- An error from `encode_batch` leaves your encoder as it was, except for the attachment of a `pixel` call (out of
  memory), after which you discard the encoder.

*Recipe: a `gpu_batch!` frame, written kernels, your buffers and a raw pass in one encoder.* A stage of `gpu_batch!`
works only on data its batch owns: a `GpuBuffer` or an `OwnedTexture2d` of yours is not a stage input, and a texture
kernel or a written kernel is not a stage form (D224: CPU equality is promised per stage, and D251: a foreign node would
break it; a hidden `Op` can seal one, outside the promise, see below). So a frame that needs all of them is several
recordings into one encoder and one submission, and your buffers and textures go to the written kernels and the raw
pass. With `device` an `Arc<HeadlessDevice>` that wraps your wgpu device (`HeadlessDevice::adopt`) and `batch` a
`gust::Batch` built over it:

```text
let mut encoder = device.wgpu_device().create_command_encoder(&Default::default());
// 1. Written kernels over YOUR buffers and textures (a `GpuBuffer` binds as for any dispatch, for example
//    `BufferBinding::read_only(&mine)`; a texture kernel binds an `OwnedTexture2d` the same way).
let rule  = device.encode_batch(&mut encoder, &rule_dispatches)?;     // written kernel that samples a texture
let decay = device.encode_batch(&mut encoder, &decay_dispatches)?;    // written kernel that stores to a texture
// 2. The batch's frame: inputs in by a host copy, results out by ticket.
let mut run = pollster::block_on(batch.begin())?;                     // `Batch::begin` (async, `&mut self`)
run.write(&h.input, &host_slice)?;                                    // caller to batch: a host copy, recorded in the encoder
let ticket = run.ticket(&h.out)?;                                     // a reserved read-back, before encode
let frame = run.encode(&mut encoder)?;                                // `FrameRun::encode`: its stages, fused or not
// 3. Your own pass, after the frame in the same encoder, so it reads this frame's results:
let view = batch.view(&h.out)?;                                       // batch to caller: read-only (D261)
// bind `view.buffer().as_binding()` (a `GpuBuffer`; `view.buffer().as_wgpu_buffer()` is its raw wgpu buffer)
// as read-only storage in your bind group, built once while `batch.generation()` is unchanged.
// 4. One submission, then report it once per job.
let index = device.wgpu_queue().submit([encoder.finish()]);
let (rule, decay) = (rule.submitted(&index), decay.submitted(&index));
let frame = frame.submitted(&index);
```

The two ways data crosses between your resources and the batch are `FrameRun::write` (yours to the batch, a host copy of
a slice per frame) and `Batch::view(&handle)?.buffer()` (the batch's to you, read only and never written through, D261).
There is no GPU-to-GPU import of your `GpuBuffer` into a stage; a frame shaped so that its stages touch only batch-owned
data writes nothing in steady state, and your buffers feed the written kernels and the raw pass.

The ordering rule is the recording order in one encoder, and GUST tracks nothing across these calls: a later recording
sees what an earlier one wrote, as in any one encoder, and none of the three is told about the others. A pass recorded
before `run.encode` reads the frame before it; one recorded after reads this frame. `gust_submissions` does not change
in such a frame, and `submitted` is called after your `queue.submit`, once per job. Keep every buffer, texture, view and
job alive until then, as the rules above say. With `GUST_DEBUG=1`, each recording is one `batch` in a report (see below).

A kernel can also be launched with a workgroup count that another kernel wrote, from your own encoder (native only):
`device.encode_dispatch_indirect(&mut encoder, &dispatch, args.as_buffer(), offset)` records one indirect compute pass and
returns the same `EncodedJob`. `args` is a `GpuVec<u32>` created with `RenderUse::INDIRECT` (or a buffer from
`create_indirect_buffer`), `offset` is in bytes, a multiple of 4, with three words inside the buffer; the dispatch's
element count is ignored and every buffer binding must be `independent_length()`, so the kernel guards its own accesses
(a texture binding has no length and takes no such rule; a kernel with texture and sampler parameters is accepted, with the
checks of `encode_batch`). GUST does
not see or bound the count: the kernel that writes the arguments clamps it. An error leaves the encoder as it was.

## Prepared batches and a pair of buffers that swap

`submit_batch` and `encode_batch` validate their dispatches and build their bind groups on every call. A loop that runs the
same batch every frame can do that once: `device.prepare_batch(&dispatches)` returns a `PreparedBatch`, and
`device.submit_prepared(&batch)` or `device.encode_prepared(&mut encoder, &batch)` only record passes, as often as you
like. The bind groups inside keep the buffers they bind alive (a pooled lease you drop can still be recycled by its
pool). A kernel built with `GUST_DEBUG=1` may be in a prepared batch: see the `gpu_assert!` section below.

A frame that reads what the last frame wrote needs two buffers that exchange roles. `gust::DoubleBuffer` holds the two
buffers and one step counter (`read()` is the buffer at `steps % 2`, `write()` the other, `flip()` adds one), and
`PairedBatch::new(&device, &pair, |read, write| ...)` prepares the batch twice, once per direction, so that
`paired.submit(&device, &mut pair)` and `paired.encode(&device, &mut encoder, &mut pair)` record the right one and flip
the pair with no bind group built after the setup. The pair flips when a step is recorded (`encode` returned `Ok`), not
when you submit: several steps can go into one encoder, and an encoder you drop after `encode` is taken back with
`pair.set_steps(pair.steps().wrapping_sub(1))`. A step over an empty batch records nothing but still flips the pair. A `PairedBatch` must be used with the pair it was built from; GUST does not check it.
The same `DoubleBuffer` pairs the CPU twin's buffers, so a twin loop follows the very rule the device follows.

## `gpu_assert!` in a batch or a frame

A kernel built with `GUST_DEBUG=1` that has a `gpu_assert!` can be one of any number of dispatches in `submit_batch`,
`dispatch_batch` and `encode_batch`. The device gives each such dispatch a pooled debug buffer of its own, binds it as the
kernel's hidden last parameter, and reads and decodes it after the batch has run. `submit_batch` reads after its own wait.
`encode_batch` hands the buffers to the `EncodedJob`, and the job that `submitted(&index)` returns reads them in
`wait()` (or in a `wait_timeout` that returns `Complete`): **a job dropped without `wait` loses its reports**, and says
so with one line on stderr. **Keep the `EncodedJob` until your `queue.submit`:** dropping it before `submitted` retires
its debug buffers, because your encoder still binds them. Take the reports with `device.take_debug_launches()`, one
`DebugLaunch` per debug dispatch, each with the `dispatch` index in your slice, the `batch` number and the `DebugReport`
with its GUST-R0003 lines; `take_debug_reports()` gives the reports alone. A report line reads
`batch B, dispatch D: kernel: ...`: `batch` counts debug batches on the device (one number per call or frame that has
a debug kernel, shared by the launches of that call or frame), so one program frame that runs three batches spans three
numbers. A frame of a `gpu_batch!` also has `DebugLaunch::frame`, the batch's own frame number
counted from 1, and its line reads `batch B, frame F, dispatch D: ...`. The generated kernel of a fused pair
(`fuse(on)`) has a hash for its module name, so its report names its members in front: `fused(first+second)
__gust_pf_<hash>::run`. An unfused stage keeps its own kernel name (m15.dbgnames, provisional).

Under `GUST_DEBUG=1` a kernel needs no assert to be a debug kernel (m14.g3fault, provisional): an indexed access of a
storage buffer past its length is a GUST-R0001 line and an integer division by zero is a GUST-R0002 line
(`DebugFault::kind` tells the three apart: `FaultKind::Assert`, `Index`, `ZeroDivisor`). The access or division still
runs as the GPU runs it. Only the kernel's own body is checked, not a helper, a closure or a method. A kernel that must
not be checked takes `#[kernel(.., debug = "off")]`. Any divisor that is not a literal counts as a check (the macro sees
no types): in a grid kernel a float division is wrapped like the others but never records a fault.

The kernels that `par_for!`, `#[gpu_fn]` and a standalone `gpu_task!` generate are debug kernels under the switch too
(m15.dbg1a and m15.dbg1b, provisional): the
body's accesses and divisors are checked, and so are the generated scaffold's own reads and stores. **A fault is not an
error:** `launch` and `map` return `Ok`, and the reports wait on the device the call ran on, which for `par_for!`
without `on(..)` and for the map calls without a device is `gust_wgpu::default_device()`. Take them there:

```text
gust::par_for!(i in 0..n, [values: &[u32], out: &mut [u32]] {
    out[i + 1u32] = values[i]; // the last element is past `out`
})?;
for report in gust_wgpu::default_device()?.take_debug_reports() {
    eprintln!("{report}"); // GUST-R0001 index out of bounds ... at src/main.rs:2:5, element (n-1, 0, 0)
}
```

A loop that must not be checked says `debug = "off";` in front of it (`par_for!(debug = "off"; i in 0..n, ..)`), and a
map function says `#[gpu_fn(debug = "off")]`, a `gpu_task!` says `gpu_task!(debug = "off"; n, [..], |i| -> T { .. })`. A
`gpu_task!` is read before its values return: `Task::dispatch`, and the future that `Task::submit` returns, read the
reports before they hand back the values; they then wait on the device the task ran on, so take them there with
`take_debug_reports()` as above. The stages of a `gpu_batch!` are debug kernels under the switch too (m15.dbg1c): a
stage says `debug = "off";` in front of its extent to opt out (`gpu_task!(debug = "off"; n, |i| -> T { .. })` inside
the block), and its reports are read when its frame's submission is waited for (see the frame stages below). Under the
switch a debug `par_for!`, `gpu_task!`, `gpu_batch!` stage or `#[gpu_fn]` kernel has these loud downsides, each with a
text that names the way out (or, for a loop, a `gpu_task!` closure or a batch stage with a `gpu_assert!` or `gpu_log!` in its body, removing it, which
`debug = "off";` does not do): a release-profile build fails to compile (it needs debug assertions); a `par_for!`,
`gpu_task!` or batch stage with eight or more storage buffers is GUST-E0762 (two stages that the grouping would join and
that need a ninth binding together are simply not joined, and neither are two stages whose debug settings differ); export mode is
GUST-E0763; a wasm32 build refuses the kernel at run time (`Error::DebugUnsupported`); and a precompiled or
strict-profile build fails to compile, because a debug kernel has no precompiled artifact.

A `pixel` kernel has no debug buffer, so under `GUST_DEBUG=1` it cannot be checked, and one with a check site is the
compile error GUST-E0765 that names `debug = "off"`; it is never skipped silently. The one write of the output at the
kernel's own index that the shape requires is not a site (it is in bounds by construction: the host refuses a pixel
output whose length is not exactly the call's element count). Any other index of a storage buffer, a read of an input
included, and any divisor that is not a literal, floats included, is a site. A pixel kernel that divides a position by a
resolution therefore says so:

```text
#[kernel(shape = pixel, debug = "off")]
pub fn column(id: SV_DispatchThreadID, image: Texture2D<f32>, mut out: RWStructuredBuffer<f32>) {
    let i = id.x;
    let width = image.width();
    out[i] = ((i % width) as f32 + 0.5f32) / (width as f32);
}
```

E0765 is reported in a CPU-target build too: `GUST_DEBUG` is a compile-time switch of the macro.

The list comes out in the order the reports were read (when `submit_batch` returns, or at the wait of a job), so two jobs
waited in the opposite order of their `encode_batch` calls list in that opposite order; `batch` numbers follow the
order of the calls. Batch numbers count the device's debug batches from 0 and can skip: they are taken after
validation, so a call that fails after validation, or an encoding that is never submitted, uses one up. A read that
fails partway drops the reports it had not yet read. Every frame leases re-cleared pooled buffers, so a frame never sees
the failures of the one before. With `GUST_DEBUG` unset nothing of this exists: the kernels, the bindings and the
submissions are what they were.

*Reading the kernel name and the numbers.* The kernels that `gpu_batch!` and `par_for!` generate have no name of your
own: a report names one `__gust_pf_<hash>::run`, where `<hash>` is the content key of the lowered Slang. A kernel that
two stages fused into one (`fuse(on);`) is one such kernel, so one report line stands for both stages. `cargo gust
fusion` does not print the hash. It prints which stages the macro fused (`fused: a+c`), so map a report to stages by
counting: `dispatch` is the index among the dispatches of the frame's stages in stage order, and a fused pair is one
dispatch. Count dispatches, not stages: a library op, a counted stage and a deferred sync can each add more than one.
A kernel you wrote in a `#[gpu_module]` keeps its own `module::kernel` name. The `batch` and `dispatch` numbers
count per recording, not per frame of your program: each `encode_batch` call and each `FrameRun::encode` call is one
batch, so a frame of three recordings in one encoder reports three batches, and the line carries no frame number of your
own. To tie reports to your frames, wait that frame's jobs and its `Submitted` (a job dropped without `wait` loses its
reports), then take the reports once per frame (`take_debug_launches`) and keep the number yourself.

*What `fuse(on);` fused.* Run `cargo gust fusion -p <crate>` (add `--all-targets` to count tests, examples and
benches). It prints one block per `gpu_batch!` block, with a line for each pair it offered (`fused: a+c`,
`grouped at or above the device's row bound: a+c` under `fuse(auto);`, `fused chain: a->b`, which may end in
`, first result not stored`, or `not fused: <reason> (a+c)`), and a totals table. It is a report and not a gate, its
wording may change, and it has no `--json`. It shows what the macro's analysis decided; a device whose launch limit
(such as storage buffers) is below what the fused kernel needs runs the two stages instead, and the report does not say
so. The dispatch count of a debug report
tells you what ran.

A prepared batch (`prepare_batch`, then `encode_prepared` or `submit_prepared`, and so `PairedBatch`) leases its debug
buffers once, at `prepare_batch`, and keeps them until it is dropped (the pool's `outstanding` count is higher by the
number of debug dispatches plus one meanwhile; the one is a small constant buffer the headers are reset from, and a
`PairedBatch` adds that many for each of its two batches). Each frame resets the headers with copies recorded in its own
encoder before its passes and copies the buffers out after them, so a frame reports only its own faults, even when
several frames are recorded before any is waited for. `encode_prepared` reads like `encode_batch` (at the job's `wait`,
one `batch` number per frame); `submit_prepared` blocks like `submit_batch` and has read when it returns. If you drop a
frame's `EncodedJob` before it was submitted, the batch retires its debug buffers when its last owner goes, as for
`encode_batch`.

Three more paths take a debug kernel (provisional, D344). `submit_batch_read` and `encode_batch_read` lease and bind the
buffers as `submit_batch` does and record their copy after the read's own copy; the reports are read by `PendingRead::wait`
or `finish`, after the values (a debug read that fails after the values are ready returns the error, and a `PendingRead`
dropped unread prints the "dropped unread" line and gives the buffers back; an `EncodedRead` dropped before `submitted`
retires them). `encode_dispatch_indirect` binds the buffer too, with an independent length, and reads like `encode_batch`
at the job's `wait`; its report has dispatch index 0. `dispatch_batch_timed` records the copies after the last pass, so
`gpu_elapsed` covers the instrumented passes only, and its `host_elapsed` includes the read of the reports.
**Timings under the switch measure the instrumented kernels**, so do not compare them with a build without it. Each of
these paths adds one copy per debug dispatch and one mapping per call.

The stages of a `gpu_batch!` frame take a debug kernel too (m15.dbg2b, provisional, D344): a stage over a written kernel
or over the dispatches of a library op (`prepare_list`) leases its debug buffers once, when the batch is sealed, and
keeps them until the stage is dropped (a `set` that resizes prepares the stage again, with new leases; one buffer per debug dispatch and one constant header per stage, a counted
stage's counted kernel included). A frame resets the headers with copies at the start of its encoder, before its
passes, and copies the buffers out after them, one staging buffer and one mapping per frame, so a frame reports only its
own faults, also when frames are in flight. The reports are read when the frame's submission is waited for
(`Submitted::wait`, blocking) or completes (`Submitted::finished`, and the `begin` that waits for the oldest frame when
the batch has `in_flight(n)` frames in flight), by the first waiter; a submission is `Clone`, and a second waiter returns
after that read ends and gets `Ok` whatever the read gave. A blocking `wait` waits for its own frame's submission and
then polls for its own mapping; it does not wait for the frames submitted after it (m15.dbg2bcost, provisional,
D344). Drive a `finished()` future to its end or drop it: while one that began the read is held and not polled, a
`wait` on the same submission blocks. A frame that nobody waits for loses its reports and prints the "dropped unread"
line. In a report, `batch` is the frame's own number (one per frame that has a debug stage, taken
when it is recorded) and `dispatch` is the index among the dispatches of the stages the frame recorded, in stage order.
A timed frame reads the same way: its timestamps cover the instrumented passes, and the copies come after the last one.
A frame recorded into your own encoder (`FrameRun::encode`) and dropped before `Encoded::submitted` retires the stages'
buffers (the encoder may still bind them), and one reported with a submission that did not carry its encoder is not read.
The kernels that `gpu_batch!` generates for its own stages report the same way (m15.dbg1c), as do the stages an `Op`
prepares with `prepare_list` over written kernels, as `gust-algo`'s ops do (a written kernel reaches a stage only
through a hand-written `Op`, D111). The syncs a batch generates for a deferred target stay plain kernels under the
switch: none of them holds an expression of yours to check, and the spare one (the merge of a carried target, recorded
at the end of a frame that reads the target and also run by `set` on its own before a resize, in a submission nobody
waits for) would there have its report read by nobody; the syncs in the list are the same kernel, so they stay plain
too. That is a known limit of the switch: the deferred sync kernel stays plain, and a fault inside a sync (only a GUST
bug could cause one) is not reported. The writer stage that holds your body is a debug kernel. No `gust-algo` op can fault from a caller's input, so its frames
report clean; `crates/gust-algo/tests/debug_frame.rs` waits for the frames of a sum, a scan and a compaction and finds
their reports. The device that runs the batch
needs the new `BatchDevice::frame_stages_begin` hook (the GPU device has it; a device that does not override it behaves
as before). The same device refuses at the seal, through `BatchDevice::seal_stages` (m15.sealrb, D410), a batch whose debug
read-back, summed over the stages a frame at the built extents records, is above `max_buffer_size`: the error is
`Error::StageDevice` naming the batch and holding the `DeviceLimit`. A later `set` that resizes the batch or flips the
guard of a `fuse(auto);` pair is judged per frame, as before.

The device keeps at most 4096 untaken reports. A report that would pass the limit drops the oldest report of an earlier
batch, never one of the batch being read. `debug_reports_dropped()` counts the dropped ones, and the first dropped report
that held a fault or log lines prints one line to stderr. Take the reports often (`take_debug_launches`) in a loop that
runs for long.

A `StagedGraph` takes a debug kernel in its `run`, `dispatch`, `run_indirect` and `dispatch_indirect` nodes, with
`execute_graph` and `execute_graph_timed` (provisional, D344). Give a node its bindings without the hidden buffer, as
everywhere. Each execution leases one buffer per debug node, binds it in a bind group of its own (a debug node keeps no
bind group from one execution to the next, so a graph run again never binds a buffer that went back to the pool),
records the copies after the last node and reads them after the wait the graph already makes: one mapping per
execution. One execution is one `batch`, a report's `dispatch` is the position of its node among the dispatch nodes
of the graph, counting the ones with no debug kernel, and its `node` is the `index()` of the `NodeId` the graph returned, so the line reads
`batch B, node N, dispatch D: ...` with `N` from `NodeId::index` (transfer nodes count). A graph with no debug kernel is run exactly as before.

A wasm32 build refuses a debug kernel with `Error::DebugUnsupported`, a stage of a batch included.

## Staged graphs

`StagedGraph` is a graph of uploads, dispatches and read-backs, for programs that mix them. A node is an
upload (`write`), a typed call (`run`), an indirect call (`run_indirect`) or a read-back (`read`), and the graph derives
each node's edges from the buffers it touches and the access the kernel declares, so a later node waits for the last
writer of a buffer it reads, and a writer waits for the earlier readers. Explicit edges are available too, and the two
styles may be mixed. `device.execute_graph(&graph)` runs the nodes in insertion order as one submission, rejects a graph
whose edges do not cover the hazards its nodes create, and returns a report with the transfer bytes, the bytes that
stayed resident and the dispatch and edge counts. `device.execute_graph_timed(&graph)` runs the same graph and also
reports `gpu_elapsed`, the GPU time from the first dispatch pass to the end of the last (`None` without timestamp
queries or without a dispatch pass); `execute_graph` takes no timestamps and costs nothing extra. Uniforms can be
written as nodes; a kernel with a texture or sampler parameter cannot be a node.

## Resident data: `GpuVec`, pools and indirect dispatch

- `GpuVec<T>` is a vector that lives on one device. It is taken from that device's `BufferPool` (size classes, a 1 GiB
  cap on idle bytes, evicting the least recently returned first) and returned on drop. `from_slice` and `zeroed` use
  the default device and their `_on` forms a device you hold; `to_vec` reads it back; `&gpu_vec` goes where a typed
  call takes a buffer, and its binding shows the logical length, not the pooled size. Resident arguments of two devices
  are `Error::MixedDevices`.
- `GpuVec::from_slice_with_use_on` and `GpuVec::zeroed_with_use_on` take a `RenderUse` (`VERTEX`, `INDEX`, `INDIRECT`,
  combined with `|`) so a renderer can bind the vector a kernel wrote as a vertex buffer, an index buffer or the
  arguments of `draw_indirect` / `draw_indexed_indirect` in a render pass of its own, with no copy. The pool keeps one
  idle list per usage, so a plain vector never receives such a buffer. A draw-arguments vector is a `GpuVec<u32>` of
  four words (five for an indexed draw) and is not a `dispatch_indirect` buffer. The same flags apply in the browser;
  keep `first_instance` in the arguments at 0 unless the device was opened with the `indirect-first-instance`
  feature, which GUST's own device request does not ask for. The rules and layout are on `RenderUse`.
- `GpuPool<T>` is a growable resident collection with an explicit capacity, a host-tracked logical length mirrored into
  a one-element count buffer for kernels, and geometric growth that copies the live prefix on the GPU, never through
  the host.
- A buffer from `create_indirect_buffer` can drive `StagedGraph::run_indirect`, where the GPU writes the workgroup
  count. The host never sees that count, so it is not checked: the kernel that writes the arguments must clamp. The
  contract is in
  [ENGINE_HURRICANE](https://github.com/nevermemo/gust/blob/main/docs/ENGINE_HURRICANE.md).

## Errors, limits and the older paths

Failures are `gust_wgpu::Error` values: a missing adapter, `DeviceLimit` (a workgroup size, a workgroup count, a buffer
or a binding over the device's limit, checked before compilation), `MissingCapability` (a capability the adapter lacks,
see [chapter 5][`crate::guide::gpu_concepts_running`]), the access and device-instance errors above and the like. The
earlier paths that take slices (`dispatch_f32`, `dispatch_u32`, `F32Binding`, `U32Binding` and the `*_f32_*` helpers) are
deprecated since 0.2.0 and still work; the typed calls replace them. A `BufferDispatch` built by hand is not
deprecated.

Next, [chapter 5][`crate::guide::gpu_concepts_running`] runs textures, workgroup memory and subgroup variants, and
[chapter 6][`crate::guide::profiles_artifacts_routing`] says how a kernel gets from source to a binary that needs no
Slang.
