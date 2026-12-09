```

`load` and `store` are exact; `sample` is not, and its bound is in SEMANTICS. A linear sample of an `f32` texture needs
the device feature `float32-filterable`. `DeviceOptions::default()` (and so `default_device()`) requests it on native
when the adapter has it; `HeadlessDevice::new()` and a browser device do not, and a linear sampler over an `f32` texture
on such a device is `Error::TextureFilter` at submit. A 16-bit float texture (`R16Float`, `Rg16Float`, `Rgba16Float`)
filters on every device.

## `par_for!`

`gust::par_for!` is a loop that runs a body once for every index of a one-, two- or three-dimensional range starting at
0. It is a function-like macro that writes a kernel at the call site, with an explicit typed list of bindings
(`&[T]`, `&mut [T]`, a `GpuVec`, or a scalar), and it returns `Result<(), gust::map::Error>`. The iterations run in no
defined order. A complete program with a `par_for!` is in [chapter 4][ch4]; the macro is documented in the README
section of the same name.

## Tasks and batches

When the loop should produce a value instead of filling a buffer you own, `gust::gpu_task!` is the stage form of the
same kernel: `gpu_task!(n, [a: &[f32], k: f32], |i| -> f32 { a[i] * k })` is a `gust::task::Task` whose `submit()`
returns the read-back as a future and whose `dispatch()` waits for it, with a fresh `Vec<f32>` as the result. A
`(w, h)` shape gives a 2-D stage with a row-major result, and `gpu_task!(&mut data, [data: &mut [f32]], |i| { .. })`
updates a slice in place. On the GPU device a `submit()` is one queue submission, the dispatch and the read-back copy
together (counted on the Radeon 890M; the RTX 5090 run is pending). The example `examples/task-basics` runs all
three, and GUST-E1001, E1002, E1003, E1007 and E1008 are its diagnostics.

### Sealed batches

Several stages that belong together can be one sealed batch. `gust::gpu_batch!("name", on(&device); in_flight(1); |b| {
.. })` runs its block once: `b.input::<T>(shape)` declares a buffer that frames write, `b.param::<T>(value)` a scalar
that frames set, and each `gpu_task!` in the block is a stage that reads the handles and parameters declared by name
(no capture list for them; the macro reads each `let`'s type). The block returns the handles that frames use, and the
batch is sealed: the structure is frozen, the data stays writable. A frame is `batch.begin().await?`, then
`write`, `set` and `ticket`, then `submit()` (one queue submission on the GPU device, however many stages and tickets),
then `ticket.await`. A frame dropped before `submit` makes no submission and gives `Err(NotSubmitted)` to its tickets.
`in_flight(n)` (1 to 4; 1 when left out) lets `begin` return while up to n-1 earlier frames still run; outside 1 to 4 it
is GUST-E1005. The frames share one set of buffers, so the data persists from frame to frame: an input or parameter that a
frame does not write or set holds the value of the last frame that reached the queue, whatever n is. `examples/batch-basics` has a three-stage
batch (1-D, 2-D and in place) with two tickets, and GUST-E1005 and E1006 are the diagnostics of the form.

### Counted stages

A stage can be counted: `gpu_task!(count(n); capacity, |i| -> T { .. })` (or `gpu_task!(count(n); &mut target, |i| { .. })`)
keeps its ordinary extent as its capacity, and runs over the rows `0 .. min(n, capacity)`, where `n` is a one-element `u32`
handle of the same block that a stage before it wrote: a stage result, the count of `gust::compact` or `gust::count`, or an
in-place counter. A count above the capacity is clamped, not reported, and the rows from the count on are not written: they
keep what they held (zeros in a new buffer). Nothing reads the count back, so a count that changes every frame costs no
readback and no second submission. How the GPU launches the stage is the runtime's choice and gives the same result
everywhere (where the device can, it dispatches from a grid that a one-invocation kernel writes from the count, inside the
frame's one submission); the grid is two-dimensional, so a count is not limited to 65535 workgroups. A count of 0 runs no
row, and so does a count that a resize remakes: a resize makes the buffer new, and a new buffer holds zeros, so a count
the frame does not write again after the resize reads 0. The CPU twin reads `n` from its own buffer and loops over the
same rows. A counted stage is 1-D and its workgroup is along x (GUST-E1014); `count(..)` is a clause of a stage of a
batch (GUST-E1013) and names a handle of `u32`s of the block (GUST-E1015). `examples/batch-basics/tests/counted.rs` has the
checks.

Whole struct rows move through a batch by the same pieces; there is no op over rows. `gust::compact` is an op over `u32`
flags and gives `(idx, n)`: a stage builds the flags from a field (`let v: u32 = if rows[i].life > 0.0 { 1u32 } else {
0u32 }; v`), `compact` turns them into the indices, and a counted stage gathers the rows, `gpu_task!(count(n); CAP, |i| ->
Row { rows[idx[i]] })`. Any index handle does for the gather, one a stage built included (a reversal, the order of a
counting sort). The gather binds the rows, the indices, the count and its result, four storage buffers whatever the number
of fields; rows from the count on keep what the earlier frame left. `gust::compact(&rows)` is `GUST-E1022`, and its message
names this form. `examples/batch-basics/tests/struct_compact.rs` has the checks.

### Scatter, atomic and deferred stages

A move of a row to a place the stage computes is a scatter stage: `gpu_task!(count(n); CAP, scatter(&mut out), |i| {
out[dst[i]] = rows[i]; })`. The targets are handles of the block, named `&mut name` after the extent (one or several);
the stage is 1-D and has no result type. A store is `target[place] = value;` with any `u32` expression as the place, at
most once on every path of the body, and a path may store any subset of the targets or none (a slot no path stores keeps
what it held). A field store, a compound store, a store in a loop or a read of a target is refused (`GUST-E1025`,
`GUST-E1008`), and so is a scatter clause in any other form (`GUST-E1024`). The caller keeps the places apart: two
invocations of one run must not name the same slot. The CPU twin checks it and panics on a repeated slot, naming the
stage, the target and the slot; on the GPU the winner of such a race is unspecified. A counted scatter runs the rows
`0 .. min(n, CAP)` as any counted stage does. Rows that a stage made next to the live ones are scattered in the same
way: the count `n` holds `live + created` (a stage over one-element handles adds them), and the body branches on the row,
`let mut v: Row = rows[i]; if i >= live[0u32] { v = Row { .. }; } out[i] = v;`. A scatter stage has the value `()`, so a
`let` that names it (the name the twin's panic message prints) trips `clippy::let_unit_value`: allow it where the stage is
written. `examples/batch-basics/tests/scatter.rs` has the checks.

An accumulation at a place the stage computes is an atomic stage: `gpu_task!(count(n); CAP, atomic(&mut counts, &mut
sums), |i| { atomic_add(&mut counts[key[i]], 1u32); atomic_add(&mut sums[key[i]], val[i]); })`. The targets are `u32` or
`i32` handles of the block, named `&mut name` after the extent (one or several), and the stage is 1-D with no result
type; its extent and its count are those of the rows, not of a target. A target is touched only by `atomic_add` (a
`u32` or `i32` target), `atomic_min` and `atomic_max` (a `u32` target) at `&mut target[place]`, with any `u32`
expression as the place, any number of times on any path and in loops. A read of a target is refused (`GUST-E1008`), so
is any other use, `atomic_exchange` and `atomic_compare_exchange` included (`GUST-E1027`), and so is the clause in any
other form, `scatter(..)` in the same stage included (`GUST-E1026`). A target persists from frame to frame like any
buffer: the stage adds to what it holds, so the author clears it. The counting sort of a batch is the worked example, in
the order the stages run: `let _zero = gpu_task!(&mut counts, |k| { counts[k] = 0u32; });` clears the counters,
`let _count = gpu_task!(count(live); CAP, atomic(&mut counts), |i| { atomic_add(&mut counts[key[i]], 1u32); });` counts
them, `let starts = gust::scan_exclusive(&counts);` turns the counts into the first slot of each key, a stage gives each
row its slot (`starts[key[i]]` plus the number of earlier rows with its key), and a scatter stage stores the rows
there. The clear is a dispatch of its own, one extra dispatch per frame over the counters: a stage cannot write its
in-place target and a second target, and the scan is a library op with its own output, so a scan that also zeroes the
next frame's counters (two banks of counters, one scanned while the other is cleared) is not written in this form;
write the zeroing of the other bank as an in-place stage and count its dispatch. **What the CPU twin promises.** The
twin equals the GPU over the whole target when every cell receives one kind of operation (only adds, only mins or only
maxes) and no index, operand or condition of an atomic depends on a bound old value; a counts buffer built like the
one above is bit-equal on both and the tests compare whole buffers. A stage that binds `let old = atomic_add(..);`
has set-level equality only: the per-cell totals of the first add are exact, and anything steered by `old` (a distinct
count, a slot) is one member of a set on the GPU and the row order's on the twin, so such a stage is tested by its
totals. A cell that receives two kinds of operation (an add and a max) is order dependent and is the author's: the check
does not see it. A place outside the target panics on the twin and is open on the GPU (D39). An uncounted stage (a
direct launch) over more than 65535 workgroups on an axis is cut into pieces like any kernel, and the pieces add into
one target. A counted stage under the indirect launch is neither split nor refused for its workgroup count (section 5a
of SEMANTICS), and no test launches one above the limit. `examples/batch-basics/tests/atomic.rs` has the checks.

A write at a place the stage computes, where several rows may store one place and the last row should win, is a deferred
write. Declare the handle with `b.deferred::<T, LastWriter>(n)` (`T` is `u32`, `i32`, `f32` or a struct of the batch) and
write it with `deferred(&mut owner)` after the extent:

```text
let cell = b.input::<u32>(ROWS);
let owner = b.deferred::<u32, LastWriter>(CELLS);
let _w: () = gpu_task!(ROWS, deferred(&mut owner), |i| { owner[cell[i]] = i * 3u32 + 7u32; });
let seen = gpu_task!(CELLS, |k| -> u32 { owner[k] });
```

The stores take effect in the order frame, stage, row, so `seen` holds, at each place, the value of the highest row that
stored there. GUST places a sync before `seen`; had no stage read `owner` after the writer, the sync would run before the
first stage that touches it in the next frame, and a ticket of `owner` or `dispatch()` would merge it in their frame
(`b.flush(&owner);` places one at a chosen point, and a view of a target that can be pending is `Error::Pending`). The body
stores the whole element once on every path and never reads the target (`GUST-E1029`); `scatter(..)` and `atomic(..)`
on a deferred handle are `GUST-E1028`. A writer binds one storage buffer more than the scatter stage it replaces.
`Batch::deferred()` says, per target, whether writes can be pending when a frame ends, where each sync stands and how many
bytes the hidden bins take. At timing level `Passes` a frame that reads a carried target shows a second entry named like the
placed sync: the spare one that a ticket or `dispatch()` asked for.
`examples/batch-basics/tests/deferred.rs` has the checks, whole buffers against a host loop.

### Storage buffers per stage

A stage binds one storage buffer for each handle it reads or writes, and a device allows a fixed number of them per
shader stage (8 unless the device was opened with more). A stage over that number is refused when the batch is built, not
at the first frame: the build returns `Error::StageDevice`, which names the batch and the stage and wraps the device's
`DeviceLimit` (the count the stage needs and the limit the device has). A counted stage counts its count buffer among its
buffers, and its args kernel binds the count and the args buffer. The cures are to keep columns that are read together
as the rows of one struct (`#[derive(GpuStruct)]`, one buffer), or to open the device with more through
`DeviceOptions::with_storage_buffers` (a browser page asks the same way and gets the number where its adapter offers
it: 16 in Chrome 158 on the two adapters measured, other browsers unmeasured; without the option a browser device has
8). `examples/batch-basics/tests/limits.rs` has the checks.

### Fusion: sibling pairs and chains

Two stages that follow each other directly in the block and read exactly the same inputs, each at its own index, can
run as one kernel with two results. This is opt-in: a block groups them only when it says `fuse(on);` or `fuse(auto);`
among its options, written like `on(..)` and `in_flight(..)`. A block without either runs every stage as written, on
every device, and `fuse(off);` says the same thing out loud; a block takes one `fuse(..)` option, and two of them are a
compile error. With `fuse(on);`, over a run of plain `let name = gpu_task!(..)` statements, the macro takes the stages left to
right in pairs that do not overlap (a run of three groups the first two and leaves the third alone; a run of four
groups two pairs). Only a plain statement at the top of the block counts: a free, one-dimensional stage with no
attribute or type on its `let`, which is not counted, in place, a scatter or an atomic stage. Stages that share only
some of their inputs, or none, are never offered as siblings; a stage that reads the first one's result is a chain
(below). The pair is still two stages to everything you read: `stages()`, `report()` and the errors name `a` and `c` as
written, the CPU twin runs them one by one, and only a frame's timing calls the pass `a+c`. A pair that is offered
and cannot be one kernel stays two stages, and `cargo gust fusion` prints a line for it, `fused: a+c` or
`not fused: <reason> (a+c)`: the reasons are a shared input read at an index other than the stage's own, the fused
kernel's storage buffers (every input and both results) over the 8 of a default device, a scalar of one name bound
with two types, an enum parameter or element, a different workgroup size, a different extent or one the macro cannot
compare, an extent written two ways, and two stages of one name. A device opened with fewer storage buffers than the
fused kernel needs runs the two stages instead. A crate whose `fuse(on);` block holds a fused pair needs
`cargo gust build` again, because the fused kernel has an artifact of its own (both stages' artifacts stay); under
the strict profile a missing one is a build error that names `cargo gust build`, or removing `fuse(on);`, as the two
cures. `examples/batch-basics/tests/grouped.rs` has the checks.

`fuse(auto);` groups the same pairs, in the same places, but keeps the choice of kernel for each frame: `fuse(auto);`
groups an eligible pair only in a frame whose launch has at least 4 194 304 rows (2^22); below that the frame runs the
stages as written. The bound comes from readings on two adapters (an RTX 5090 and a Radeon 890M) at 2^22 and 2^24 rows.
There, grouped pairs with bodies from a few operations up to an integer loop of 1024 steps per element read at most 1.03
times the GPU time of the same pair as written. The heaviest body read is that 1024-step loop; heavier bodies, other
sizes, other adapters and the browser were not read. `fuse(off);` keeps the stages as written at every size.
`fuse(on);` keeps its meaning (always, where the device runs the fused kernel) and a block with nothing written stays
as written. On a browser device `fuse(auto);` runs the stages as written. For a pair that `fuse(auto);` groups,
`cargo gust fusion` prints `grouped at or above the device's row bound: a+c` in place of `fused: a+c`; the fused
kernel has its artifact, so the crate needs `cargo gust build` again, and under the strict profile a missing one is a
build error that names `cargo gust build`, or writing `fuse(off);`, as the two cures.

Under `fuse(on);` the same grouping also takes a chain: two directly consecutive stages where the second reads the
first one's result by its name and every such read is at the second's own index (`q[i] = p[i] + z[i]`). The kernel
keeps the first stage's value in a register, stores it to the first result as before, and the second stage takes it
from the register where it would have loaded it again, so the first result is still a result: it can be returned,
read by a ticket or read by a later stage. The first stage's element has to be `u32`, `i32` or `f32`; a struct, an
enum or a vector element is not grouped, and neither is a second stage that reads the first one's result at another
index, through a copy or passed on. The second stage may read other inputs at any index. The pair is two stages to
everything you read, as a sibling pair is, and the same limits apply (the 8 storage buffers, one launch shape, an
artifact of its own for the fused kernel). `fuse(auto);` keeps a chain as written, because a chain has no measured
bound for the row count: `cargo gust fusion` prints `not fused: a chain has no measured bound (a->b)`, and a fused
chain prints `fused chain: a->b`. A block that had such a pair under `fuse(on);` before this change gets a new fused
kernel. Measured as built, on the RTX 5090 only, `u32` columns, GPU time of the pass: at 2^24 rows a light chain of
two stages read 0.84 of the stages as written (seeds 0.826 to 0.851) and a heavy one (64 loop steps in each stage)
read 0.98; the Radeon 890M was not measured, so chains have no default and no row bound. For `f32`, the tests compare
the fused kernel with the stages as written bit for bit for the tested shapes on the RTX 5090 with slangc 2026.22.1,
and a chain over `f32` is not a promise of that equality on another adapter, driver or compiler.

When nothing after the pair mentions the first stage's name, in code or in a string literal (`"{a}"` counts; an
`include!` counts too, but one under another name or inside another macro, or a name that a proc macro builds, is not
seen, and rustc refuses the block or an earlier binding of that name is read), and the chain is `u32` or `i32`, the
fused kernel does not store the first value: `cargo gust fusion` prints
`fused chain: a->b, first result not stored`. The first buffer is still allocated and bound, and a device that cannot
run the fused kernel still runs both stages. A block that returns the first result or reads it in a later statement is
expanded as before. An elided block gets a different fused kernel from the one it had, so under the strict profile it
needs `cargo gust build` again. An `f32` chain keeps its store: without it the compiler may contract the product
across the stage boundary (288 of 1000 rows differed in a test on the RTX 5090), so that form is refused. Measured as
built on the RTX 5090 only, `u32` columns, GPU time of the pass: at 2^24 rows a light pair with the store dropped read
0.73 of the same pair with the store kept and 0.62 of the stages as written; a pair of 64-step stages read 0.99 and
0.97, so stages that do real work save little. The Radeon 890M was not measured, and there is no default and no row
bound.

The names that frame timing gives the passes of one batch can differ between two of its frames. A pair that
`fuse(auto);` guards is the pass `a+c` in a frame whose launch has at least the bound and the passes `a` and `c`
in a frame below it, so a `set` that takes a shape across the bound changes the names the next frame carries.
`stages()` and `report()` read the same either way, and name the stages as written. Code that keys on pass names has to
expect both forms.

`fuse(on);` is opt-in because it does not always pay. It was measured to cost in these cases, so a block that groups
a pair of heavy stages, or any pair at a small size, should be timed both ways first. On the Radeon 890M, a heavy
pair (64 loop steps in each stage, `u32`) at 1024 rows ran about 1.5 times slower fused, with equal host frame time,
and not at 16 384 rows or above. On the RTX 5090, heavy pairs at 1024 and 16 384 rows ran about 4 percent slower
fused. The cause of the 1024-row loss is not established. On the RTX 5090, a pair that reads one struct input, an
`f32` stage and a stage that returns a whole row, ran about 13 percent slower fused at 1 048 576 rows in GPU time
(about 2 µs on a 15 µs pass, host frame time equal); the same pair at 65 536 and 4 194 304 rows, and on the Radeon
890M, did not. That cause is not established either.
The two batches in the repository (`web-batch-frames`, `tests/precompiled/app`) gain nothing at 1000 rows, so they
stay as written, without `fuse(on);`.

### Frame timing

A batch can report the GPU time of its frames. It is opt-in at the build: `b.frame_timing(FrameTiming::Frame)` (or
`FrameTiming::Passes`) in the block makes the timestamp objects once, when the batch is sealed, and only on a device
with timestamp queries; a batch built without it (the default, `Off`) makes none, and `batch.frame_timing()` says up
front what a batch can tell (`None`, or the level and the adapter's tick). A frame then asks with `f.time()`, before
`submit`, and reads the answer like a ticket, by polling, never by waiting: `FrameTimes { span, passes }`. Only the
frames that ask record timestamps, so a timed batch's other frames cost nothing. The **span** runs from the begin of
the frame's first pass to the end of its last pass, whatever lies between them; the frame's upload copies (before the
first pass) and its ticket copies (after the last) are **outside** it. It is the quantity the benchmarks call
`gpu_batch_per_dispatch` times the number of passes. At level `Passes` the result also holds one entry per stage that
has a pass: an entry is per **stage**, from the begin of the stage's first pass to the end of its last (a stage that
records several passes, or a launch split into pieces, which share one pass, is still one entry); a stage over zero
elements has none. The plan for fused passes is one entry per fused group, naming all its stages. The GPU device
records the plain `grid` dispatches of neighbouring stages in one compute pass when a frame is untimed or at `Frame`,
and so it does at `Passes` where the device can write a timestamp inside a pass (`TIMESTAMP_QUERY_INSIDE_PASSES`:
native devices that have it; GUST asks for it where the adapter offers it): each stage's begin and end are stamps
inside the shared pass. Where the device cannot (a browser device, or a native one a caller opened without the feature)
every stage keeps a compute pass of its own at `Passes`, so a per-stage time includes the pass boundary and the times
can sum to more than the `Frame` span. In a browser a batch times its frames where the browser grants the
`timestamp-query` feature (headless Chrome 158 granted it on the one adapter measured, with default flags), at pass
boundaries only, so `Passes` is the only per-stage form there and a short stage reads as one pass boundary. The browser
quantizes the values, so a span is a multiple of its step and a frame shorter than the step can read as 0: 65536 ns on
headless Chrome 158, Radeon 890M only; RTX 5090 pending. `batch.frame_timing()` states a tick of 1 ns there, which is
not the step. A time is `Ok(None)`, never an error, for a batch built `Off`, a device without timestamp queries (the CPU
twin, an adopted device that did not ask for them, a browser that does not grant the feature), a frame with no pass,
and a frame for which no read-back buffer was free (the batch keeps a bounded set of them and replaces any that a
dropped or unread frame cost, so this is rare, and a caller that never reads its frames' times does not use the set
up). A frame that was never submitted is `Err(NotSubmitted)`, and so
is a frame whose copy was recorded into a caller's encoder that never ran; only a frame that recorded no timestamp
(a batch built `Off`, no pass) gives `Ok(None)` there. `submit` and `encode` with `Encoded::submitted` both work; the
frame is still one submission. What a caller can tell from noise, measured on 2026-11-26 over 200 identical frames of
a four-stage batch: on a Radeon 890M the span of one frame lies between about 5 to 7 percent below and 10 to 13
percent above the median of the frames, on an RTX 5090 between about 2 percent below and 1 to 3 percent above it. A
timed frame costs a roughly fixed extra wall clock of about 0.4 ms (0.3 to 0.5 ms on the 890M, 0.39 ms on the 5090;
measured with a blocking wait per frame), so the cost relative to an untimed batch depends
on the frame length, per adapter: wall clock 1.04 to 1.05 times that of untimed frames for frames of about 7 ms on the
890M, 1.20 to 1.24 times for frames of about 0.4 ms of span on the 5090 (1.22 to 1.23 for `Passes`). For short frames
it is above the 1.05 that GUST calls "free". That extra is the price of a blocking read of every frame: a read
that does not block (polling a frame's time later, or never reading it) costs the batch less, on both adapters
measured. Compare spans of the same adapter and the same size, never across machines.

## Workgroup memory and barriers

The invocations of one workgroup can share fast memory and wait for each other. `Workgroup<[T; N]>` is a kernel
parameter, never a local, field or helper parameter, that becomes a `groupshared` array of the entry point; `N` is a
nonzero literal and all of a kernel's arrays together are at most 16 KiB (GUST-E0718). Its contents start unspecified,
so a kernel writes an element before it reads it. `workgroup_barrier()` waits for the whole workgroup, and it orders one
workgroup only. It is allowed only at the top level of the kernel body or of a top-level `for` over two literals,
because every invocation must reach it (GUST-E0414). Helpers cannot take `Workgroup` (GUST-E0119).

A kernel with workgroup memory or a barrier has no CPU twin, so it says `cpu = "unsupported"` (GUST-E0717); no CPU
strategy for barriers exists, and a threaded lockstep twin was measured and dropped as far too slow (D118). Such a
kernel is checked against an independent host reference on the GPU instead, which is what G6, `reduce-scan`, does. The
first kernel sums a tile of 64 elements with a tree of six rounds; the second is an inclusive scan of a tile; the third
adds each tile's offset and has no workgroup memory, so it has a twin:

```rust,no_run
# use gust::gpu_module;
