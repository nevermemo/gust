# Semantics contract and known limitations

This page states what a `#[gpu_module]` kernel means on every GUST target, where the targets are allowed to differ, and
how sure each statement is. It is the executable-semantics contract of D22, narrowed to a defined domain by D38 and
confirmed by the owner in D39. The cases outside the domain are written as limitations for users: the owner's
position is that such differences are expected edge cases that developers avoid anyway, so GUST documents them and
does not try to make the targets match.

The CPU twin exists: `gust::cpu` (slice m3.b) is its backend and the `#[gpu_module]` macro emits the twin of every kernel with
a typed call (slice m3.c). The fixture tests assert the twin next to the GPU and the independent host reference, the
atomic functions run for real on the twin, and the ledger has a twin column (slice m3.d). `cargo xtask check-cpu`
(slice m3.c2) is a step of the Unit suite and runs the locked, GPU-free tests of the vector-add, polynomial,
signal-pipeline, particle-step, typed-pipeline, atomic-counter (slice m3.e1), staged-graph and component-pool (slice
m3.e2) examples, of map-chain (slice m7.a2), whose twin runs the plain bodies of its three `#[gpu_fn] fn` maps, and of
texture-threshold (slice mx.t4) and shape-bench (slice mx.p1c) (the list is `CPU_TESTS` in `xtask/src/checks.rs`).
`cargo xtask check-dual` (slices m3.f1 and m3.f2) proves across crates that the twin is absent from a
production build and present in a `--cfg gust_dual` build, and, with an integer kernel whose `+` overflows, that a twin
runs in the overflow mode of the package that defines its kernel: the twin of a dependency's kernel panics when the
dependency has checks on while the dependent has them off, and the twin of a kernel the dependent defines itself wraps
(the dependent's own override does not reach a dependency's twin). The label **planned** is kept for a statement about behaviour that does not run yet; a planned statement
describes the intended behaviour and is not evidence.

## 1. Scope

One paragraph per feature: what it is, the rule in brief, and where the full rule sits. The dated run records that
used to stand beside these rules are in the appendix "SEMANTICS run narratives (m13.docs1a)" of
[VALIDATION](development/VALIDATION.md); the tests and adapters named here are the evidence.

- **GPU target (exists).** A `#[gpu_module]` module is translated directly from the Rust syntax tree to Slang, `slangc`
  compiles the Slang to WGSL, and wgpu runs the WGSL. The measured adapter is NVIDIA GeForce RTX 5090 on Vulkan,
  driver 610.88, slangc 2026.20, 2026-11-01 (the later slangc pins and runs are in the appendix). The WGSL
  specification is the portable reference. The contract does not extend to Slang's other targets: Slang itself leaves,
  for example, integer division by zero undefined. Lowering a user can observe:
  - Every `/`, `%`, `/=` and `%=` whose divisor is not a literal lowers to the overloaded helper `__gust_div` or
    `__gust_rem` (`__gust_div_assign` and `__gust_rem_assign` with the place `inout`, so it is evaluated once), whose
    body is the plain operator, because slangc folds integer division and refuses a divisor that folds to zero even in
    code that no invocation runs (D74, cured in slice m6.dv). slangc keeps each helper as a WGSL function, so the WGSL
    calls `_gust_div_0(..)` and `_gust_rem_0(..)` where the operator stood; a literal divisor stays a plain operator (a
    literal zero is rejected by the validator, E0317); the results do not change (`crates/gust-wgpu/tests/division.rs`
    compares them with a host reference and with KM-01 to KM-03). The test
    `the_emitted_wgsl_uses_plain_operators_and_conversions` checks that shifts, signed subtraction and multiplication,
    negation and the float-to-integer casts reach the WGSL as plain operators and `i32()` / `u32()` conversions, and
    that the bodies of the division helpers are the plain `/` and `%` on the helper's own parameters, in modules that
    name no matrix. It does not check `+`, unsigned arithmetic or the float operators.
  - A module that names `Mat2`, `Mat3` or `Mat4` lowers every `*` and `*=` to the overloaded helper `__gust_mul`,
    whose body is the same `*` for scalars and component-wise products and `mul` for a matrix product, and every unary
    `-` on a non-literal to `__gust_neg`, whose body is `-a` for scalars and vectors and `a * -1.0` for a matrix,
    because slangc's own `-m` is WGSL that naga refuses (`mat4x4<f32>(0) - m`) and `m * -1.0` equals negation bit for
    bit under IEEE arithmetic for every value but NaN (a device that drops the sign of a zero, which Vulkan allows
    without `SignedZeroInfNanPreserve`, or flushes a subnormal in a multiply, may differ from the twin's sign flip: D39,
    measured in section 4). slangc keeps each helper as a WGSL function, so the WGSL of such a module calls `_gust_mul_0(..)` where
    the plain `*` stood, and the WGSL of every other module is byte-identical to what it was before that lowering,
    apart from the division helpers above.
  - slangc's WGSL for a float vector `-v` is `vec3<f32>(0) - v`, so by the IEEE rules a `+0` lane comes out `+0` where
    the twin gives `-0`, an edge-case difference left as it is (D39; not run on a GPU).
- **CPU twin (exists).** In a test build (`cfg(test)` of the crate that defines the kernel, or `--cfg gust_dual`, D26)
  the macro emits an `impl Run` for `gust::cpu::CpuDevice` that runs the rustc-checked body of each kernel, one
  invocation at a time in ascending `global_id.x`. A production build holds one target (D21): the twin is absent from
  it, which the check-ui fixture `typed-call-no-cpu-twin` proves for the defining crate and the `tests/dual` fixture of
  `check-dual` proves for a dependent crate (m3.f1). Under `GUST_PROFILE=cpu` the twin is the production CPU target
  (next item). Tests of the translator keep an independent host reference as the expected value (D26); the twin is a
  third party in those tests, never the oracle.
- **Production CPU target (exists, m5.e1 and m5.e2, D51).** `GUST_PROFILE=cpu` (never inferred) makes the CPU the one
  target of a build (D21). The macro emits the twin's `Run` impl for `CpuDevice` in every build and uses no artifact.
  The build holds no Slang compiler, helper or GPU runtime: the build script of `gust` refuses `slang-runtime`, and
  `gust-wgpu` fails to compile (`require_gpu_target`). The contract is the twin's, stated once for production:
  - *Execution.* One thread per dispatch (a generated map is the exception, see *Parallelism*). Invocations run in
    ascending `global_id.x`, in whole workgroups, as in the twin (sections 5 and 6). A result that is order-dependent
    on the GPU (a contended exchange or compare-exchange) is the sequential member of the GPU's set. Compare-exchange
    never fails spuriously here.
  - *Integers.* The same as the GPU inside the domain (section 3). Outside it the target follows the `overflow-checks`
    of the crate that defines the kernel (D43). In the default release profile `+ - *`, negation and shift amounts
    wrap and mask as the GPU does, and in a checked build they panic. Zero divisors and `MIN / -1` panic in every
    profile. Out-of-range float-to-integer casts saturate. These are the limitations of section 3 (D39).
  - *Floats.* IEEE 754 binary32, round to nearest even, in the written order, with no fusion (the twin column of
    section 4). Subnormals are kept, and NaN and infinity propagate. KM-07 and KM-08 differ from the GPU and stay
    unspecified there.
  - *Memory.* An out-of-bounds index panics (KM-11). A racy kernel cannot race here, so its CPU result is deterministic
    and proves nothing about the GPU (section 5).
  - *Limits.* Only the `u32` id range is enforced. The GPU's workgroup and storage limits are not emulated (section 5a).
  - *Panics.* A panic in a kernel body follows the build's panic strategy. It unwinds out of `dispatch` and `submit`
    under `panic = "unwind"` and aborts the process under `panic = "abort"`. Nothing catches it.
  - *Parallelism (exists, m7.c).* The calls of a generated map (`#[gpu_fn]` on a function: `map`, `map_on`,
    `map_on_async`) run in parallel chunks of the output on scoped `std` threads: each chunk is a range of element
    indexes that the generator owns and writes only its own elements, so the result is bit for bit the one a single
    thread gives. If elements panic, the panic of the lowest index is raised with its own payload and nothing is
    returned (under `panic = "abort"` the process aborts at the first panic, as everywhere). The thread count is
    `GUST_CPU_THREADS` (a positive integer; anything else is an `Err` naming the variable and the value) or else the
    machine's parallelism, then bounded by the input: `min(threads, max(1, n / 2^18))` (the factor is
    `gust::cpu::parallel::ELEMENTS_PER_THREAD`), so a short call stays on one thread; `wasm32` has one. If the
    operating system cannot start a worker thread the call is an `Err`. A map with a tuple result (m14.mapmo2) takes the
    same path: each chunk writes element `i` of every output at once into one run of tuples, which is unzipped into
    one `Vec` per element afterwards (one extra copy of the outputs, and the run of tuples carries the padding of a Rust
    tuple, so peak memory can be more than twice the outputs), so the rules above hold for it. Everything else
    is sequential: `par_for!` bodies, user-written kernels, a direct dispatch of the generated `map_kernel`, and the
    dual twin (so `check-dual` keeps its meaning). Independent dispatches on independent devices still run on any
    thread the caller owns.
  - *Evidence.* `cargo xtask check-cpu-target` builds a fixture in release under `cpu`, runs three kernels against
    independent host references, scans the binary for the compiler, the helper and the GPU runtime, and checks the
    refusals. That is `Cpu` evidence, never GPU evidence (D42).
- **A fused pair is two stages to the twin and to every description (pf.sib M).** In a block that says `fuse(on);`,
  `gpu_batch!` groups two directly consecutive plain `let x = gpu_task!(..)` stages (free, one-dimensional, not
  counted, in place, scatter or atomic, not under a block, an `if` or a `match`) into one kernel with two results when
  the analysis of `cargo gust fusion` calls them siblings over the same inputs: both read every input of the other,
  none at an index that is not its own, with one launch shape, and the fused kernel binds at most the 8 storage
  buffers of a default device (every input and both results). Under `fuse(on);` only, a chain is grouped the same
  way: the second stage reads the first one's result by its name and every such read is at its own index, and the
  first result's element is `u32`, `i32` or `f32`. The kernel keeps the first stage's value in a local of its own,
  stores it to the first result as before, and the second stage takes its reads of that result from the local; the first
  result stays a result (returned, read by a ticket or by a later stage). When nothing after the pair mentions the first
  stage's name, in code or in a string literal that holds the name as a word (the macro scans the tokens of every later
  statement and of the block's tail, and `include!` counts as a mention; an `include!` under another name or inside
  another macro, or a name that a proc macro builds, is not seen: rustc refuses the block, or an earlier binding of
  that name is read), the kernel does not store the first value at all and the report line says
  `first result not stored`; the first buffer is still allocated and bound, and the member fallback still runs both
  stages. A `u32` or `i32` chain only: an `f32` chain keeps its store, because without it the compiler contracted the
  product across the stage boundary (read as built on the RTX 5090, slangc 2026.22.1: 288 of 1000 rows differed for a
  sum, 268 for a difference, none for a multiply-add). Measured as built, on the RTX 5090 only, `u32` columns: at 2^24
  rows the GPU time of a light pair with the store dropped read 0.73 of the same pair with the store kept (seeds 0.714
  to 0.742) and 0.62 of the block as written; for a pair of 64-step stages it read 0.99 of the kept form and 0.97 of
  the block as written, which is the limit of the saving when the stages do real work. This is GPU time of the pass;
  the frame's host time read the same in the bench at that size, and at 1024 rows the two fused forms read alike. Not
  measured on the Radeon 890M. The twin runs both stages as written, so it still computes the first
  result. A chain whose first result is named after the pair runs as one kernel that still stores both results.
  Measured as built, on the RTX 5090 only, `u32` columns: at 2^24 rows the fused pair's GPU time of that kept form read
  0.84 of the block as
  written for a light pair (seeds 0.826 to 0.851) and 0.98 for a pair of 64-step stages. This is GPU time of the pass;
  the frame's host time read the same in the bench at that size. `f32` chains are offered and were not timed. Not
  measured on the Radeon 890M. There is no default and no bound: `fuse(auto);` keeps a chain as written (its
  report line says a chain has no measured bound). A run is taken left to right in pairs that do not
  overlap, so the third stage of a run of three stays alone and a refused pair does not move the pairs after it.
  Nothing a pair reads or writes differs from the two stages: the twin runs each stage as written (the twin that fuses
  is a hidden test helper), so a fused pair is compared with the twin over whole buffers like any two stages, the
  floats under the rule of section 4, and `Batch::stages()`, `Batch::report()` and every error name the stages as
  written (only frame timing calls the pass `a+c`). For an f32 chain that means: equal bit for bit to the stages as
  written as read on the RTX 5090 (slangc 2026.22.1) for the tested shapes (`p + z`, `p - z` and `p * w + z` over a
  producer that ends in a product), and not promised on another adapter, driver or compiler; the
  store is kept for `f32` for that reason. A device whose storage-buffer limit is below the fused kernel's
  count runs the two stages. Grouping is opt-in: a block without `fuse(on);`, or with `fuse(off);` (the default
  written out), keeps every stage separate. A block that says `fuse(auto);` groups the same pairs, and a frame runs
  such a pair as the one kernel only when its launch has at least the device's row bound (4 194 304 rows on a native
  GPU adapter, never on a browser device, always on the twin that fuses and never on the twin that does not), and as
  the two stages as written below it; `stages()` and `report()` read the same either way, and only frame timing
  names the pass `a+c` or the passes `a` and `c` by the frame's rows.
- **Counted batch stages are twin-run (D278).** A stage of a `gpu_batch!` that names a count (`count(n);`) runs over
  the rows `0 .. min(n, capacity)` on the GPU, launched indirectly or over the grid of the capacity (both mean the
  same), and on the twin, which reads `n` from its own buffer when the stage runs and loops over the same rows. A count
  above the capacity is clamped on both, as the rule and not as an edge case; rows from the count on are not written on
  either, so the whole buffer is equal. The seal refuses a count handle of more than one element (`NotCount`); after a
  resize the handle is not checked again and a count of several elements is read as its first element (`[3, 99]` gives
  3). This is the one exception to the next item for the batch surface: the raw
  indirect dispatch and the staged graph stay GPU-only.
- **Not executed by the twin.** Indirect dispatch and staged graphs stay GPU-only. A kernel can opt out explicitly with
  `#[kernel(cpu = "unsupported")]` (D26). The examples that use them carry kernel-level twin evidence only (exists,
  m3.e2): `staged-graph` and `component-pool` run the twin of each of their kernels on the GPU's inputs to that kernel
  (read back where an earlier kernel produced them) and label each such test "kernel-level twin evidence; graph and indirect dispatch GPU-only". The graph, its derived
  dependency edges, the indirect launch that consumes the arguments and the pool growth are executed on the GPU alone,
  and no twin test covers them. The twin of `prepare_dispatch` does compute the arguments, and the test compares them
  with the GPU's. Every other kernel with a typed call in the examples runs on the twin next to the GPU and a host
  reference (the per-kernel list, with each kernel's exact or derived-bound label, is appendix A1 of
  [VALIDATION](development/VALIDATION.md); section 4, "Derived kernels", has the bounds); none uses the opt-out.
  Integer, struct and copied outputs are exact; float outputs use the bound derived in section 4.
- **Build-time routing (exists, m8.r1, D65 to D67, D137).** `#[gpu_module(route = "<tag>")]` on a module or `#[gpu_fn(route = "<tag>")]` on a function sends
  that item to one target for the whole build, where `GUST_PROFILE=cpu` sends every item. The tag is declared in the
  owning crate's `[package.metadata.gust.routes]` (a tag is used only by the crate that declares it, GUST-E0748
  otherwise), and the target is the first of these that is set: `GUST_PROFILE=cpu`; the variable
  `GUST_ROUTE__<package>__<tag>` (the package name with `-` as `_`, the tag with `.` as `__`; the value `gpu` or `cpu`);
  the tag's `default`, then the `default` of each dotted ancestor of the tag; else the GPU. A `default = "gpu"` yields to
  `GUST_PROFILE=cpu`, and under it every kernel, tagged or not, is `Target::Cpu`. Plain cargo reads the variable of the
  tag by its exact name only: an empty value, or one that is not valid text, is unset, and a variable of an ancestor
  (`GUST_ROUTE__p__physics`) does not route `physics.broadphase`, which takes only its ancestors' `default`s. A
  variable `gpu` under `GUST_PROFILE=cpu` is GUST-E0749, and so is a target outside the tag's set (an explicit
  `targets`, else GPU and CPU for a kernel with a CPU form and the GPU only for one without; GUST-E0744 when `targets`
  names `cpu` for a kernel that has no CPU form). The macro tracks the variable, so changing it rebuilds the crate. A
  CPU-routed module is expanded as under `GUST_PROFILE=cpu`: it has `Run` for `CpuDevice`, no artifact lookup and no
  manifest check, its descriptor says `Target::Cpu`, and it has no `GpuKernel` implementation, so a call on
  `HeadlessDevice` fails to compile (E0277). A route flip therefore changes which device the kernel's call sites compile
  against: a kernel call names its device, so a flip is a call-site change, and only a generated element-wise map
  (`name::map`) is the same on either target (D137, D145; the handle that follows the route is
  `gust::routed::RoutedDevice`, D165). A CPU-routed kernel is still held to the GPU portable floor: the
  `limits = "portable"` check (GUST-E0746) and every other check that does not depend on the target run under every
  profile and every route, so the kernel's source raises no new validation error (E07xx) when a build moves it back to
  the GPU. That move still needs the GPU form: under a strict profile (`native` or `web`) the kernel needs its
  precompiled artifact (`cargo gust build`), a tag whose `targets` lacks `gpu` is GUST-E0749, and every `CpuDevice` call
  site is then E0277. Evidence is `cargo xtask check-dual` E4 (a routed kernel library and its consumer; the unrouted
  control is a `cargo build` of the same unit, so it also fails if the variable were not tracked) and
  `cargo xtask check-cpu-target` E-j (the crate `routed` under `native`, a CPU-routed kernel and a CPU-routed
  `#[gpu_fn(route = ..)] fn` map built and run, then the same `cargo build --release` flipped set, unset, set, unset in one
  warm directory, where each unset state must recompile and fail like the control); both are `Cpu` evidence, never GPU
  evidence.
  - **The routing driver (exists, m8.r2, D151)** is where an application sets the variables without writing them:
    `cargo gust build`, `check`, `run` and `test` read a `gust.toml` beside the selected package (`[routes]`, entries
    `"<package>::<tag>" = "gpu" | "cpu"` or a table keyed by the build profile `dev`, `native`, `web`), validate it
    against the `[package.metadata.gust.routes]` tables that `cargo metadata` reports, resolve each declared tag the way
    the macro does (the `cpu` profile, the nearest entry, the declaring crate's defaults, the GPU), set one
    `GUST_ROUTE__<package>__<tag>` variable per tag on the cargo it starts, and write the resolved table to
    `gust-artifacts/routes.json` (a build output; removed when no `gust.toml` applies). The driver resolves the profile
    from its own command line and process environment only (`--release`, `-r`, `--profile release`, `--target wasm32-..`
    and `GUST_PROFILE`), while `gust`'s build script infers it from what cargo hands it (`PROFILE` and the target
    architecture), which also see `build.target` in `.cargo/config.toml`, `CARGO_BUILD_TARGET`, a custom profile that
    inherits `release` and a `GUST_PROFILE` set in the `[env]` table of the config. So the driver also sets
    `GUST_ROUTED_PROFILE` to the profile it resolved the routes for (m8.z), and the code the `#[gpu_module]` macro writes for a
    module with a route tag reads it with `option_env!` and compares it with the profile `gust` was built for (a hidden
    `gust::profile::is_profile`). When they differ, that crate does not compile: the error is at the route's literal and
    names both profiles and the likely cause, so a kernel is never routed for a profile the build is not. Only a module
    with a route tag can be misrouted, so only those carry the check; the build script of `gust` does not read the
    variable. Plain cargo sets no `GUST_ROUTED_PROFILE`, nothing is compared, and it behaves as before (D67); a driver
    run that applies no `gust.toml` removes a stale inherited value. A switch between plain cargo (or rust-analyzer) and
    `cargo gust` in one target directory rebuilds the routed kernel crates and the application only, as a route change
    does (measured in m8.z for the routing fixture; in a real application every crate that depends on `gust` would
    rebuild, inferred from Cargo's rule that a rerun build script rebuilds its dependents, not measured). A routed
    kernel crate compiled for the host as a build dependency of a `wasm32` release build infers `native` where the
    driver resolved `web`, and is refused too; set `GUST_PROFILE=web` in the environment then, so that both copies infer
    `web`. A change to the `gust.toml` rebuilds in both directions, as `cargo xtask check-routing` measured (with the
    route tracking removed, the unset-to-set flip fails). A route to a capability profile is refused; `--workspace`,
    `--all` and a workspace root's default selection are refused when any selected member has a `gust.toml`; no
    `cargo gust` command builds a routed release binary yet (NEXT_TASKS). Without `--check-only` the check also runs a
    GPU step that names its adapter, and only that step is GPU evidence.
- **Uniforms (exist, m6.u1 host API and m6.u2 macro).** A uniform is one value in a constant buffer, bound to a
  `Uniform<T>` (alias `ConstantBuffer<T>`) parameter through a resource of kind `gust::kind::Uniform` (`GpuUniform<T>`
  on the GPU, `CpuUniform<T>` on the twin). The generated call names `Resource::Kind` in every bound (`Storage` for a
  buffer parameter, `Uniform` for a uniform one), so a uniform where a buffer is expected, or the reverse, is a compile
  error (the `typed-call-kind-mismatch` case of `tests/ui`); a hand-built call is still refused at submit
  (`BindingKind`). A uniform is read-only for the kernel and one element long whatever the dispatch's element count.
  `T` is a struct of the same `#[gpu_module]` module (GUST-E0206), declared `#[repr(C, align(16))]` by the macro with const
  assertions of its `Std140V1` offsets and size. A struct a uniform reaches is not also a storage element
  (GUST-E0207), holds no `Mat2` or `bool` (GUST-E0205), and is read one field at a time, never as a whole value
  (GUST-E0321). The twin runs the kernel with a copy of the value. Its ABI is `Std140V1` (`std140-v1` in the generated
  host text): scalars, 2- and 4-wide vectors, 4x4 matrices and structs of them rounded up to 16 bytes. `T` must also
  be padding-free, because the upload copies the bytes of the Rust value and padding is uninitialised: `create_uniform`
  and `CpuDevice::uniform` refuse a padded `T` with a message that names the fix, explicit padding fields, and the twin
  also refuses a uniform parameter whose rule is not `Std140V1`. GUST inserts padding only into a struct marked
  `#[pad]` (D239): `#[gpu_module]` adds private `f32` fields `_pad0`, `_pad1`, ... for every gap and for the tail of the
  constant-buffer layout, and a Rust-only `const fn new(<the fields you wrote>)` that sets them to `0.0`; the `_padN`
  names appear in the reflection record. Anywhere else a gap before a field or a tail is still GUST-E0209, naming the
  explicit padding fields to write or the attribute; a misplaced `#[pad]` is GUST-E0219.
  A value is replaced by `HeadlessDevice::write_uniform` (`Queue::write_buffer`: after every earlier submission, before
  the next, so all dispatches of one later submission see the last value) or, ordered among the dispatches of one
  submission, by the copy node `StagedGraph::write_uniform` (a write of the uniform for the derived edges and the
  hazard check). Evidence (exists, m6.g2): `crates/gust-wgpu/tests/uniforms.rs` dispatches, on the RTX 5090, kernels
  with scalar, `Vec4`, `Mat4` and nested-struct uniforms, the golden `tests/fixtures/uniforms.rs` kernel, one
  `GpuUniform` bound to two kernels, and a graph update between two dispatches, each against an independent host
  reference and the twin, and checks that the reflected `constantBuffer` size equals Rust's `size_of` of the element
  (D17; that check has no host reference).
- **Element-wise map (exists, m7.a1, D99).** `#[gpu_fn]` on a free function whose parameters and result are scalars,
  `Vec2`, `Vec4`, `IVec2`, `IVec4`, `UVec2`, `UVec4`, `Mat2` or `Mat4` generates a kernel and the calls `map`, `map_on`,
  `map_gpu`, `map_gpu_on`, `map_async` and `map_on_async` in a module of the function's name
  (`crates/gust-macros/src/expand/map.rs`). The function body is the dialect, so sections 3 and 4 apply to it as to any
  kernel. The `cpu` target runs these calls in parallel chunks (*Parallelism* above is the contract).
  - *Kernel.* One kernel at workgroup size 256 (`gust::map::WORKGROUP_SIZE`) in the grid-stride form. A call launches
    `min(n, CEILING)` invocations with `CEILING = 65535 * 256 = 16776960` (`gust::map::CEILING`, pinned by the test
    `the_ceiling_is_65535_workgroups_of_256`), and each invocation handles element `i`, then `i + CEILING`, and so on
    below `n`, the length of the output. No call has an element limit below `u32::MAX`; the test
    `more_elements_than_one_round_takes_a_second_round` runs `CEILING + 1000` elements. Every buffer is bound
    `Independent`, so a one-element buffer passes the length rule (in a typed call or `capture` the same opt-in is
    `Independent(&buffer)`, see the README).
  - *Arguments.* An argument is a `MapArg` keyed on the host type of its parameter. It is a host slice (`&[T]`,
    `&Vec<T>` or `&[T; N]`), uploaded; a `Broadcast(T)`, one value that every element sees, uploaded as a one-element
    buffer; or `&R` for a buffer that is already on the device (`GpuVec`, `GpuBuffer`, `CpuBuffer`), bound without a
    copy. The kernel reads any input buffer of length 1 at index 0, so a call whose other arguments are longer than one
    element cannot take a real vector for a broadcast (they must all have the call's length). The keying means that a
    `&[bool]` for a `u32` parameter, and a `&[u32]` for a `bool` parameter, do not compile (the check-ui fixtures
    `tests/ui/map-bool-for-u32` and `tests/ui/map-u32-for-bool`, STATUS m7.a1).
  - *Checks.* `gust::map::element_count` takes the count from the first slice-shaped argument and compares every later
    one: `LengthMismatch` names the later parameter, `Empty` means the call holds only broadcasts, and `TooLong` means
    more than `u32::MAX` elements. The generated body makes this check before it uploads or dispatches anything
    (`call_body` in the generator; no test counts device work). `map` and `map_gpu` open the default device first and
    then check, `map_on` and `map_gpu_on` check at once. A count of 0 is not an error: the call returns an empty `Vec`
    or an empty `GpuVec` and uploads and dispatches nothing. Tests: `lengths_must_agree_and_the_count_must_exist`
    (`crates/gust-wgpu/tests/map.rs`) and the unit tests of `crates/gust/src/map.rs`; `TooLong` has the unit test only.
  - *Output.* The output buffer is allocated zero-filled (`MapHost::zeroed`; a recycled pooled buffer is cleared in a
    submission of its own before it is handed out, `GpuVec::zeroed_on`). The kernel writes every element, so the fill
    shows in no result. It costs one clear of `n` elements per call (NEXT_TASKS, M7 follow-ups).
  - *`bool`.* A `bool` parameter or result travels as a `u32` word, 0 or 1. The kernel reads `word != 0` (any non-zero
    word of a resident vector counts as true) and writes `result as u32`. There is no `GpuVec<bool>`: a resident 0/1
    vector is a `GpuVec<u32>`, which serves a `bool` and a `u32` parameter alike.
  - *Calls.* `map` runs on the default device (`gust_wgpu::default_device`) and returns a `Vec`. `map_on(&device, ..)`
    takes any device that is `MapHost` and `Run` for the kernel. Neither is emitted on `wasm32`, where nothing may
    block (D69). `map_gpu` and `map_gpu_on(&DeviceHandle, ..)` leave the result on the device as a `GpuVec`; resident
    arguments must all live on the device that runs the call, or the call is `Error::MixedDevices` (D99).
    `map_async` and `map_on_async` do not block and exist on every target; `map_async` runs in headless Chrome inside
    the web check (STATUS m7.a2). Under `GUST_PROFILE=cpu` only `map`, `map_on` and `map_on_async` exist, and
    `map_on` is concrete over `&CpuDevice` (D119).
  - *Twin.* In a test or dual build `map_on` over `CpuDevice` runs the generated kernel through its twin: the same
    grid-stride body, with the user's function called as plain Rust, one invocation at a time in ascending id and in
    whole workgroups, so a missing bound check in the kernel panics there even where the GPU's robust buffer access
    hides it (`crates/gust-wgpu/tests/map.rs`). The twin is compared with a host reference and is never the oracle
    (D26). Section 8 lists what the map tests pin.
  - *Tuple result (exists, m14.mapmo1, D221).* The function may return a flat tuple of 2 to 8 elements (each an element
    a single result may be; mixed types are the point). The kernel calls the function once per element, destructures
    the tuple and stores element `i` into output buffer `i` (`__gust_out0`, `__gust_out1`, .., in tuple order; a `bool`
    element as its word), so a call is one dispatch with one output buffer per element. `map`, `map_on`, `map_async`
    and `map_on_async` return a tuple of `Vec`s (a `bool` element is a `Vec<bool>`), `map_gpu` and `map_gpu_on` a tuple
    of resident `GpuVec`s (a `bool` element a `GpuVec<u32>`) that the next map takes as it is; an empty call returns a
    tuple of empty `Vec`s (or `GpuVec`s) and dispatches nothing; any failed allocation, dispatch or read-back is an
    `Err` with no partial tuple. A single result is unchanged. Refusals are GUST-E0714 (see its entry). "One dispatch
    instead of two maps" is a statement about structure; no speed is
    claimed. Under `GUST_PROFILE=cpu` a tuple map runs in parallel chunks of the output like a plain result
    (m14.mapmo2): the same `GUST_CPU_THREADS` rule and the same lowest-index panic rule, with the values of any thread
    count. The evidence ran on the RTX 5090 only; the Radeon 890M half is owed.
- **`par_for!` (exists, m7.p).** `par_for!(PATTERN in RANGES, [bindings] { body })` runs the body once for every
  index of a one-, two- or three-dimensional range that starts at 0, on the device named by `on(..)` or the default
  one. The loop variable is the invocation's global id on that axis and the body is the `#[gpu_module]` dialect (the same
  validator, the same codes). The macro adds a guard on all three axes (an unused axis has extent 1), so the invocations
  of a workgroup that lie outside the extent, along any axis, run nothing; an extent of 0 on any axis runs nothing and
  returns `Ok(())`. An extent that does not fit `u32` is an `Err`, and so is a launch past the invocation cap of
  `Extent::MAX_INVOCATIONS` (2^32 after rounding each axis up to the workgroup, D102): both are checked by the
  generated code before the uniform is created or anything is uploaded, and with the default device before it is
  opened. They are the `Device` variant of `gust::map::Error` carrying the backend's error; a variant of its own
  for an extent needs `map::Error::Extent` in `crates/gust/src/map.rs`, which this slice does not touch. Every buffer is
  an independent binding: the body may not rely on two bindings being the same memory, and a `&mut [T]` binding is
  uploaded before and read back after the loop. Scalars (`f32`, `i32`, `u32`, `bool`) travel in the extent record. The
  iterations run in no defined order and in parallel on the GPU; the CPU twin runs them in ascending index order, which
  is one of the allowed orders. A body whose iteration reads what another iteration writes (a loop-carried dependence,
  a reduction into one element, a write to `out[i + 1]` read at `out[i]`) is a user error: the dialect does not forbid
  it and nothing diagnoses it, and the two backends may differ. Indexing a buffer past its length is a D39
  limitation: the twin panics, the GPU drops the write; that difference is documented, not chased. Evidence (exists,
  m7.p): `crates/gust-wgpu/tests/par_for.rs` runs the ten calls of `tests/fixtures/par_for.rs` on the GPU and on the
  twin against independent host references (dimensions, extents off the workgroup, a zero extent, an over-cap extent,
  an extent past `u32`, scalars of every kind, the default device, resident `GpuVec` bindings; detail in section 8);
  `tests/cpu-target` runs a one- and a two-dimensional loop under `GUST_PROFILE=cpu` against host loops; the macro's
  tests pin the Slang golden `tests/fixtures/par_for.slang`, the export records (a schema 2 record without `source`
  and the call-site sidecars, byte for byte) and the attribution of body errors.
- **Language subset.** 32-bit `f32`, `i32`, `u32`, `bool` and module structs of them (README, "Current subset"). Float
  arithmetic is `+ - * /`, comparisons and casts, and the float math methods of slice m11.math (one row each in the
  table of section 4, with the bound the WGSL accuracy table allows and the error observed): the validator accepts no
  other method than `.len()`, `.global_id()`, the `Option` / `Result` helpers, the vector and matrix methods, the
  integer-only `wrapping_*` methods (section 3, slice m7.w) and those math methods (slices m11.math, m11.math2 and
  m11.math3; the last adds `mul_add`, `hypot` and the integer `pow`, which have rows in that table too), so there is
  no `powi` or `cbrt` to bound. The validator accepts `%` on floats (it rejects only an integer-literal zero as the
  right operand of `/`, `%`, `/=` and `%=`), and no bound is stated for it.
- **Textures and samplers on the CPU twin (slice mx.t1; D64).** The twin has a texture carrier, `CpuTexture2d<F>`
  (a row-major `Vec` of the texels of format `F`, created by `CpuDevice::texture_2d` with the `TextureUse` it is
  for), and a sampler, `CpuSampler`. A texture is a `Resource` of kind `Texture`, so a typed call rejects it where
  the kernel has a buffer at compile time, and a buffer where it has a texture; a sampler is a `SamplerArg`, not a
  `Resource`, and is rejected the same way both ways (`tests/ui/typed-call-*-for-*`). The backend checks the kind,
  the texel layout, the texture's use against the parameter's access (read-only needs `SAMPLED`, read-write needs
  `STORAGE`) and the device instance at submit. Formats are the thirteen of `gust::texture::Format`
  (`R32/Rg32/Rgba32` x `Uint/Sint/Float`, then `R16Float`, `Rgba16Float`, `Rg16Float` and `R16Uint`);
  `StorageTexture2D` (read-write) exists for the three r32 formats only, `WriteTexture2D` (write-only) for ten of the
  thirteen: `R16Float`, `Rg16Float` and `R16Uint` have no storage use in GUST (wgpu guarantees none and GUST reads only
  the guaranteed table), so a kernel cannot write them on core WebGPU, the macro refuses `WriteTexture2D<R16Float>`,
  `WriteTexture2D<Rg16Float>` and `WriteTexture2D<R16Uint>` (GUST-E0731), and the twin refuses such a texture created
  with `STORAGE`. The portable choices are `R32Float`, `Rg32Float`, `Rgba16Float` and `R32Uint`.
  *`Rg16Float` and `R16Uint` (m15.fmt16b, provisional, D344).* `Rg16Float` is two `f16` lanes seen as `Vec2` and uses
  the `f16` rules below. `R16Uint` is the first 16-bit integer format: a kernel and the host see `u32`, the texture
  keeps 16 bits. A value above 65535 is outside its domain (documented, not chased, D39): a host write and the twin keep
  the low 16 bits, so 65536 reads back as 0. A render pass that writes a value above 65535 to `R16Uint` is outside the
  contract; GUST masks host writes only. Both are sampled and render targets; `R16Uint` is neither filterable
  nor blendable.
  *The 16-bit float formats (D232).* A kernel and the host see `f32` lanes (`f32`, `Vec2`, `Vec4`); the texture stores `f16`.
  The twin stores the `f32` form and quantizes it (round to nearest, ties to even) on every write and store, so
  `read` gives what the GPU texture would hold. Exact on the GPU and the twin: every value representable in `f16`,
  including both zeros, subnormals and the infinities, through a host write, a kernel store, a kernel `load`, a
  nearest `sample` and a readback. Measured on the RTX 5090 (Vulkan) only, in `crates/gust-wgpu/tests/textures16.rs`:
  the edge values (negative zero, 2^-24, 1023 * 2^-24, 2^-14, 65504 and both infinities) came back bit for bit
  through a kernel store from a buffer and a kernel load, and no subnormal was flushed there; the same was measured
  for `Rg16Float` (host write, kernel `load`, nearest `sample`, render-pass clear and render, readback) in
  `crates/gust-wgpu/tests/textures_16b.rs`. `Rg16Float` has no kernel store, so on the GPU only the host (which
  quantizes) or a render pass writes it. The Radeon 890M and a
  software adapter are not measured, and a device that flushes subnormals would differ (a documented limitation, D39).
  Outside the exact contract and documented, not chased (D39): the rounding of a kernel store or a render-pass write
  of a value that is not an `f16` (WGSL leaves the rounding to the device), overflow past 65504, NaN payloads, and the precision of a filtered
  `sample` of a 16-bit texture.
  *As built on the GPU (slices mx.t2 to mx.t4; measured on the adapter above).* A `#[gust::gpu_module]` kernel takes
  `Texture2D<T>` (sampled), `StorageTexture2D<R32*>`, `WriteTexture2D<F>` and `Sampler` parameters, and the typed
  `dispatch` and `dispatch_extent` take `gust_wgpu::GpuTexture2d<F>` and `GpuSampler` for them. `load` and `store` are
  exact: on all nine 32-bit formats the GPU and the twin agree bit for bit and with an independent host expectation, and
  `read_texture` returns what `write_texture` stored (`crates/gust-wgpu/tests/textures.rs`); so do the region calls
  (`write_texture_region`, `read_texture_region`, `encode_read_texture`; provisional, D344): a rectangle of a level is
  written and read back bit for bit against a host model, the 256-byte padding of a readback row is removed, and the
  twin's `write_region` and `read_region` are the same host model (`crates/gust-wgpu/tests/texture_io.rs`). `sample` is outside the
  exact contract (D92; section 4 has the formula and the bound): the twin implements the WebGPU formula in `f32`, so a
  `sample` has a twin, and a GPU result is accepted inside the stated bound
  `|gpu - twin| <= 2^-8 * (max - min of the four texels) + 2 * ulp(max |texel|)` for a linear read
  (`cpu::texture::linear_error_bound`; the bound is an assumed 8-bit weight precision (section 4), not read from a
  device). A nearest read is the formula's texel except within 1/128 of a texel edge (the test's tolerance). The
  bound is documented and never chased (D39). It is tested for `grid` kernels (`textures.rs`) and, for a nearest
  sampler only, for a `pixel` kernel (`tests/pixel.rs`, `row`); a linear `sample` in a fragment has the same formula
  and bound and has not been run. The difftest generator has no texture construct, so it never emits `sample`, and the
  production CPU target's texture kernel uses `load` and `store` only. A 32-bit float texture is linearly filterable
  only on a device that enabled `float32-filterable` (a `FeaturesPolicy::Adapter` device on an adapter that offers it);
  without it a linear sampler over one is `Error::TextureFilter` (D64). A 16-bit float texture (`R16Float`,
  `Rg16Float`, `Rgba16Float`) is linearly filterable on every device: on a device without the feature a launch takes the
  layout variant by its bound formats (m15.texfilter). When every sampled float texture it binds is of a 16-bit format
  the kernel runs a second, filterable layout variant (every sampled float entry filterable, every sampler filtering),
  built on first need (a launch whose samplers are all nearest keeps the first layout) or by `precompile`, and cached.
  If the launch binds any 32-bit float texture, it keeps the device's own variant, and
  a linear sampler (or a linear mip filter) in it is `Error::TextureFilter` whichever parameter the sampler is used
  with, because a layout per parameter would be a variant per combination. `capture` judges a call the same way
  (`check_sampled_call`); `encode_dispatch_indirect` takes the variant as a launch does.
  Binding one texture to two parameters of a call is
  refused before anything runs (`cpu::Error::Aliased` on the twin, `Error::AliasedBinding` on the GPU). What the GPU
  does where the specification leaves it open is the ledger rows KM-12 (a texel address outside the texture), KM-13
  (the weights of a linear read) and KM-14 (a nearest read next to a texel edge). `examples/texture-threshold` and the
  `texture_ops` kernel of `tests/cpu-target` run textures end to end, on the GPU and on the production CPU target.
  *Mip levels and array layers (slice m15.texsub; provisional, D344).* A texture with more than one mip level or array
  layer is used one sub-resource at a time. The unit that is bound, written and read is one (level, layer): on the GPU a
  `GpuSubTexture2d` (`level(k)`, `layer(i)`, `sub(level, layer)`), on the twin a cell of a `CpuTexture2dSet` (one plain
  `CpuTexture2d` per (level, layer)). Its size is the level's own, `max(1, width >> level)` by `max(1, height >> level)`,
  so `width()`, `height()`, `load`, `store` and `sample` in a kernel are that level's; `sample` has no level of detail.
  The identity for the aliasing rule is (texture, level, layer): the same one twice with a write is refused
  (`Error::AliasedBinding` on the GPU, `cpu::Error::Aliased` on the twin), two levels or two layers of one texture are
  not aliases. A whole chain or array is not a resource: bound, written or read whole it is `Error::TextureSubresource`
  on the GPU (the twin's set is simply not a resource, and its out-of-range accessors return `None`). The twin holds at
  most 256 layers (a GPU device may hold more; D39). A linear mip filter in `SamplerOptions` binds on a device with
  `float32-filterable` and, like a linear filter, over 16-bit float textures on any device (never in a launch that binds
  a 32-bit float texture without it), and no kernel reads it (a raw pass of the caller's may); the twin ignores it. The `f16` store
  of an `Rgba16Float` level is rounded to nearest even on the twin; on the RTX 5090 the GPU's store matched round
  toward zero on every measured channel (64 of 64, 16 of 16 and 4 of 4 on levels 1 to 3, where nearest even matched 28,
  10 and 4; `crates/gust-wgpu/tests/texture_sub.rs`) and is a D39 limitation, never a gate; other adapters are not
  measured. Measured on the RTX 5090 only (the lavapipe half comes from the continuous-integration
  run of the spike's probe, and T4's own tests run on lavapipe in the merge's CI run; the 890M and the browser halves are
  owed).
- **The `pixel` shape at run time (slices mx.p1b and mx.p1c; D61, D62, D120, D127, D128).** A `pixel` kernel is the body
  of a `grid` kernel run once for each element of a one-dimensional call, as a fragment shader. The contract below is
  what the code does and what the tests ran. Every run it cites is
  *measured* (section 2): the RTX 5090 of this section, driver 610.88, and one headless Chrome run, never another
  adapter. The statements are not entries of section 8.
  - *The element index.* The host draws one full-screen triangle into an 8192-wide attachment (`gust::PIXEL_ROW_WIDTH`),
    scissored to the `n` live texels with at most two draws: the full rows, then the tail row. The element of a fragment
    is `y * 8192 + x`. The kernel's invocation parameter is `uint3(y * 8192 + x, 0, 0)`, so `id.x` is the element and
    `id.y` and `id.z` are 0. The body runs once for each `i` in `0..n` and nowhere else: there are no padding or guard
    fragments, and a helper invocation cannot store. As on `grid` there is no order between elements; the twin and the
    `cpu` target run them in ascending index. A call covers at most 2^26 elements (`gust::PIXEL_MAX_ELEMENTS`, which
    `grid` does not have), and `n = 0` is `Ok` and does nothing.
  - *Which outputs, and how they are written.* An output is a `RWStructuredBuffer` whose element is `u32`, `i32`, `f32`
    or a 2- or 4-wide vector of them. It is written in place by a storage write from the fragment stage (`out[i] = v` at
    the element's own index), not through a render target, so no blending, sRGB or format conversion can touch the
    value; the one attachment of the pass is never written. The classifier (`compatible_shapes`, in
    `validate/classify.rs`; the codes are DIAGNOSTICS E0721 to E0728) admits a kernel as `pixel` only when all of these
    hold: the invocation parameter is not `mut` and is never assigned; the own index has one spelling (`id.x`,
    `id.global_id().x`, or exactly one immutable `let i = <that>;` bound nowhere else); each output (a `StorageMut` that
    is written) is used only as `out[own] = v` and `out.len()`, so it is never read, compound-assigned, written by
    component, rebound, passed to a helper or written at another index, and a `StorageMut` that is never written is an
    input; every output is written on every path (an `if` without `else` counts only under the guard `i < out.len()`);
    there is no `return`; and there is no workgroup memory, barrier, `LocalId`, `GroupId`, atomic, storage or write-only
    texture or explicit `workgroup_size`, and at least one output. A kernel outside those rules is `grid`-only and has
    no `pixel` contract at all. No scalar math method (`abs`, `floor`, `ceil`, `trunc`, `min`, `max`, `clamp`,
    `mul_add`, `sqrt`, `sin`, `powf`, `fract` and the rest of the dialect's list) has an entry in the classifier's
    ledger yet, so a kernel that calls one is `grid`-only and a `shape = pixel` pin on it is GUST-E0723 (D94). The
    classifier test that pins this runs `.abs()`, with the validator out of the way; the other names follow the same
    rule by the same ledger lookup, not by a test of their own. Every output is bound `Shared`, so its length is `n`. A
    sampled `Texture2D` and a `Sampler` may be read in a fragment; `sample` there has the contract of section 4 and is
    outside the exact one, as on `grid`.
  - *Integer outputs: bit identity.* For `u32` and `i32` outputs (and a `bool` result, which travels as a `u32` word)
    the same body gives the same bits as `grid`, as the twin and as an independent host replay (D62). Evidence:
    `tests/pixel.rs` (sizes from 0 up to 16 785 409 and the cap of 2^26) and the cross-shape difftest
    (`check-difftest --shapes grid,pixel`, seeds 1 to 8; DIFFTEST, "Shapes"), with no integer or boolean bit that
    differs from `grid`; the programs that stay `grid`-only are classified under E0723, E0725 and E0728. Integer vector
    outputs (`IVec2`, `UVec4` and so on) are admitted by the classifier and have not been run as `pixel` outputs.
  - *`f32` outputs: the bits may differ from `grid` (D128).* `pixel` keeps section 4's bounds, not `grid`'s bits: a
    device may fuse `a * b + c` and round `x / y` within 2.5 ulp differently in the compute and the fragment stage. So
    each shape is judged against the interpreter's interval, and a bit difference between the two shapes is an
    observation, never a mismatch (D39: documented, not chased). This is the contract. Two gates compare the bits all
    the same: the `f32`, `Vec2` and `Vec4` identity tests of `tests/pixel.rs` and `check-web`. Their bodies leave the
    driver no freedom to differ: no multiply (so nothing to fuse) and no division, only moves and one `f32` addition,
    which is exact when the sum is representable and otherwise may land on either neighbour (WGSL "correctly rounded",
    15.7.4), so two shapes are guaranteed alike only for a representable sum; the tests observed equal bits. The `u32` to `f32` conversion of the index is exact below 2^24 elements; the last
    squares of the tests (4097^2 is above 2^24) rely on both stages converting alike, which they did. A body with
    a division or a contractible multiply-add is not held to the bits (the measured record, up to 4 ulp between the
    shapes on the RTX 5090 for an unfused multiply-add chain after a division, is in the appendix).
  - *Outside the contract.* (1) A fragment that runs outside `0..n`, or twice. The scissor and the single triangle are
    meant to prevent both, but a value test cannot see either (robustBufferAccess2 drops an out-of-bounds store, and the
    corpus kernels carry their own guard), so the claim rests on the fragment-count test of `render.rs`, which counts
    the launched fragments with an atomic in a hand-written module and found `n` at 1, 2, 8191 to 8194, `8192k + 1` and
    `8192k + 2` for k = 1, 2, 7 and 1000, and 2^26. (2) `f32` bits against `grid`, above. (3) An output element the body
    does not write: none exists, because the classifier requires a definite write, and there is no preservation mode
    (NEXT_TASKS). (4) The browser: wgpu's WebGPU backend reports every downlevel capability, so a browser adapter that
    could not write storage buffers from a fragment would get no typed error. It is expected to fail at pipeline
    creation and to end `examples/web-vector-add` in `GUST_FAIL` ("no fragment wrote the output"); that chain is
    expected, not observed (NEXT_TASKS).
  - *Refusals.* A call is refused, identically on the twin and the `cpu` target, when it has a y or z other than 1
    (`ShapeUnsupported`, `cpu::Error::PixelExtent`), when `n` is over 2^26 (`DeviceLimit` named `pixel_max_elements`) or
    when a read-write output is bound `Independent` (`ShapeIndependentOutput`, `cpu::Error::PixelIndependentOutput`).
    Only the GPU adds the texture dimension of the device, the fragment-stage storage capability
    (`FRAGMENT_WRITABLE_STORAGE`) and the storage-binding size, and a `pixel` kernel has no indirect launch.
  - *Evidence.* RTX 5090: `crates/gust-wgpu/tests/pixel.rs` (the identity tests for `u32`, `i32`, `f32`, `Vec2` and
    `Vec4`, the cap, the nearest-sampler kernel against the twin) and `shape_refusal.rs`; the difftest above. Headless
    Chrome 156 on the same GPU: `examples/web-vector-add` ran the `pixel` form and matched the host and `grid` bit for
    bit (X-S4, outcome A). On a software adapter the identity tests skip the sizes above 1 000 003 and the run is Gpu
    (software), never hardware. The `cpu` target runs a `pixel` kernel as a plain loop (`tests/cpu-target`,
    `pixel_shade::shade`).

WGSL section numbers and quotes on this page come from the WGSL editor's draft (gpuweb.github.io/gpuweb/wgsl), copy
read on 2026-10-24. A superscript in the spec is written with `^` here.

## 2. Labels

Every statement about GPU behaviour carries one of these, and they are never merged:

- **spec-allowed**: the WGSL specification defines the result or the allowed set, cited by section. Portable across
  adapters that run the WGSL that slangc emits for GUST. The test enforces the GPU value where the spec fixes one.
- **unspecified**: WGSL leaves the outcome open (indeterminate value, implementation-dependent, or a dynamic error;
  for example NaN converted to an integer). The GPU value in the ledger is an observation and not a requirement;
  the test prints a NOTE when it changes (shown with `--nocapture`, not in a default run) and never fails on it.
- **measured**: one adapter, one driver, one date (the adapter in section 1). Not portable.
- **proven**: a test pins the result on both targets and the pinned value lies inside the spec-allowed set. The
  statements that carry it are listed in section 8, each with its test; one matching observation never promotes a
  line. A GPU run against an independent host reference alone is labelled measured.
- **planned**: the twin will behave this way; nothing runs yet.

"Rust" in the ledger is the plain-Rust result in the crate that compiled the test. "Checks on" and "checks off" mean
the consuming build has `overflow-checks` enabled or not (D38); the test reads the mode at run time with the macro
`gust::cpu::overflow_checks!()`, which expands in the test crate, and asserts the matching column. The twin is
compiled in the crate that defines the kernel and so follows that build's mode; GUST pins no profile. The ledger is
one workspace profile, so the macro, the function `gust::cpu::overflow_checks()` and the twin agree there. The
cross-crate evidence is in `tests/dual`, run by `check-dual`: `overflow_mode_is_the_dependents_own` (m3.f1) shows that
a dependent with a per-package override sees its own mode through the macro, and the two `twin_overflow` tests show
what the twins do with `u32::MAX + 1`: the twin of the dependency's kernel follows the dependency's mode (a panic in
the dev profile, where only the dependent has checks off), the twin of the dependent's own kernel follows the
dependent's. Both outcomes are asserted per mode, in the dev profile; in the release profile every package wraps.

## 3. The defined domain, and what lies outside it

D22 said integers are bit-exact across targets. D38 narrows that: the guarantee holds on the defined domain below
and nowhere else. Outside it the targets diverge, no diagnostic can prevent it because the operands are run-time
values, and GUST records both outcomes in the ledger (section 7) instead of removing the divergence.

D22 also said that entries of the known-mismatch file fail when an outcome changes. D39 narrows that for outcomes the
WGSL specification leaves open (NaN and infinity, subnormals, NaN conversions, out-of-bounds access), float edge cases
included: they are recorded as one-adapter observations and never fail a test. Outcomes the specification fixes, and
the plain-Rust outcomes, are still pinned and fail the test when they change.

Inside the domain the GPU and the twin give the same bits for integers and `bool` values and take the same
control-flow path, with two exceptions that the domain does not remove. A decision derived from a float value (a
float-to-integer cast, a comparison or a branch on a float, even with every operand finite, normal and inside the
float bounds of section 4, as in the threshold guard at the end of that section) is exact only while no value lies
within its bound of the decision point, because the float results themselves differ by up to that bound, and the
integers and booleans computed from such a decision inherit the difference. Contended atomics are the second
exception: the twin runs the invocations in ascending order and yields one member of the set that the GPU may give
(section 6). The final value of a cell that receives only `atomic_add`, only `atomic_min` or only `atomic_max`
does not depend on the order and is identical; a cell that receives different kinds of operation is order-dependent.
The outcome of a contended `atomic_exchange` and of any `atomic_compare_exchange`, contended or not, is set-valued
on the GPU (it may fail spuriously, section 6; KM-09). The float rules of section 4 apply. The domain is:

1. `+`, `-`, `*` and unary `-` on `u32` and `i32` give a result that fits the type (KM-10). The methods `wrapping_add`,
   `wrapping_sub`, `wrapping_mul` and `wrapping_neg` have no such condition: their result is inside the domain for
   every input.
2. Divisors are not zero, and `i32::MIN / -1` and `i32::MIN % -1` do not occur (KM-01 to KM-03).
3. Run-time shift amounts are in 0..32 (KM-04). "Run-time" means an amount Slang cannot fold to a constant (from a
   buffer, a parameter, a loop variable). A constant amount outside 0..32 that the macro sees (a literal, through
   parentheses, a negation and casts) is a compile error, GUST-E0335; one it does not see (a literal sum, a local bound
   to a literal) is folded by Slang and rejected by naga, a known gap. Bits shifted out by an in-range amount, such as
   `1u32 << 31`, are lost on both targets and are inside the domain.
4. `f32 as i32` and `f32 as u32` have a finite operand whose truncated value fits the target type (KM-05, KM-06).
5. Float operands, intermediate values and results are finite, and each is zero or normal (KM-07, KM-08).
6. Every index into a storage buffer is below its `len()`, and no two invocations race (section 5; KM-11).

What happens outside the domain, in one line each (the table has the exact values and the labels):

- Overflow: the GPU wraps modulo 2^32 and never reports it. WGSL section 6.2.3: "Expressions on concrete integer
  types that overflow produce a result that is modulo 2^bitwidth". Rust panics when `overflow-checks` is on and
  wraps when it is off.
- Division and remainder by zero, `MIN / -1`, `MIN % -1`: the GPU returns the dividend, 0, the dividend and 0
  (section 8.8). Rust panics in every profile.
- Shift by a run-time amount outside 0..32: the GPU uses the amount modulo 32; section 8.10: "The number of bits to
  shift is the value of e2, modulo the bit width of e1." Rust panics when checks are on and masks when they are off.
  A constant amount outside 0..32 that the macro sees is refused at compile time (GUST-E0335), as rustc refuses it
  when building (`arithmetic_overflow`, not under `cargo check`); WGSL refuses a constant amount of the width or more.
- Out-of-range or NaN float-to-integer casts: Rust saturates to the integer's extremes with NaN as 0. The GPU clamps
  to the range that both types represent, so the top end differs (`2147483520`, `4294967040`), and NaN is
  indeterminate (section 15.7.6).
- Out-of-bounds access: the GPU raises a dynamic error and the outcome is open (section 6.5.7); Rust panics.

The production CPU target (`GUST_PROFILE=cpu`, D51) reads the lines above like this. Overflow and shifts follow the
`overflow-checks` of the crate that defines the kernel (D43): in the default release profile they wrap and mask as
the GPU does, and in a checked build they panic. Division and remainder by zero and `MIN / -1` panic in every
profile. Float-to-integer casts saturate, as in Rust. An out-of-bounds access panics. These differences stay
documented limitations (D39); GUST does not try to match them.

What users should do: keep run-time operands inside the domain by construction, or guard them in the kernel (test a
divisor before dividing, clamp before casting). A literal zero divisor is rejected at the Rust boundary with a
diagnostic; a run-time zero is not. Where wrapping is what the program means (hashes, random number generators,
counters), write `a.wrapping_add(b)`, `a.wrapping_sub(b)`, `a.wrapping_mul(b)` or `a.wrapping_neg()` on `u32` and
`i32`, as in Rust (slice m7.w). The lowering emits the plain Slang operator, which wraps modulo 2^32 (WGSL section
6.2.3; `wrapping_neg` is `0 - a`), and the twin calls Rust's own method, so the result is the same on the GPU, on the
twin and in plain Rust, with checks on and with checks off. There is no `wrapping_div` or `wrapping_rem`: a zero
divisor, or `MIN / -1`, has no wrapped result (GUST-E0325 names the accepted methods). The plain operators keep their
meaning, so an overflow that is a mistake still wraps silently on the GPU and panics in a checked twin. Do not rely on
the twin to detect overflow on the GPU path: the GPU wraps silently whatever the twin does.

**Limitation: arithmetic inside `gust` follows `gust`'s own overflow mode.** Rust fixes overflow behaviour when a
crate is compiled. An integer operation that the shadow body writes is compiled in the crate that defines the kernel
and follows that crate's mode (`gust::cpu::overflow_checks!()` written there; a dependent that runs the twin of a
dependency's kernel gets the dependency's mode, not its own). An integer operation that `gust` itself implements (a shadow
function or type provided by the library, as opposed to the kernel's own `+`) is compiled in `gust` and follows
`gust`'s mode (the function `gust::cpu::overflow_checks()`). The two modes differ only when a profile overrides
`overflow-checks` for one of the two packages. Apart from the vector operations below, the only such operation is
`atomic_add`. It never panics on overflow, not even in a checked twin, unlike the kernel's own `+`: it wraps modulo
2^32 in every build, exactly as the GPU does (the other atomic functions cannot overflow). So the case does not arise
for atomics. This is documented, not fixed (D39).

**Rule (slice m6.z2, D86): an unannotated `let` whose initializer is only unsuffixed integer literals is a compile
error.** The lowering emits an unannotated local as Slang `var`, and a bare integer literal makes that `int`, while
rustc types the local from its later uses. `let mut d = 7; d /= y` with `y: u32` would divide signed, so for
`y >= 2^31` Rust gives 0 and the GPU `0xFFFFFFF9` (measured, m6.dv review); signed comparisons, `>>` and casts of
such a local would differ the same way (not measured, because the construct is refused). The macro refuses the `let`
with GUST-E0326 and asks for a suffix (`let mut d = 7u32;`) or an annotation (`let mut d: u32 = 7;`). The check is
syntactic: it covers a bare literal (through parentheses and unary `-` or `!`), arithmetic or bitwise operators whose
operands are all such literals (`1 + 2`), a shift whose left operand is one (`1 << n`), `Some`, `Ok` and `Err` of
one, and `X.unwrap_or(Y)` with both literal-only (`Some(7).unwrap_or(0)`). The same check runs on the scrutinee of an
`if let` (`if let Some(mut v) = Some(7)`), which binds a local too; `while let` and `let .. else` are rejected
elsewhere (E0402, E0320). It does not infer a type from the uses: a `let` with a typed operand (`3 * i`, `id.x + 1`, a
cast, a call of a module function) is accepted as before, because that operand fixes the type on both sides. The
typed path is measured at the edge in `typed_locals` (`tests/fixtures/numeric.rs`,
`crates/gust-wgpu/tests/numeric.rs`): `u32` division by a divisor of `2^31` or more, an unsigned comparison of two
locals and a logical `>>` of a value with the top bit set, and the signed counterparts, each equal on the GPU, on the
twin and in plain Rust.

**Not covered: an unsuffixed float literal** (`let x = 0.0;`), and the difference is not small. rustc falls back to
`f64` for a float literal that nothing constrains to `f32`, and `as`, arithmetic with other literals and comparisons
with literals do not constrain it. The twin follows rustc, so such a local is `f64` there, while the lowering emits a
Slang `float`, which is `f32`. The result is then not bounded by the float bounds of section 4, and control flow can
differ. Example: `let a = 16777217.0; let b = a - 16777216.0; out[i] = b as f32;` is 1.0 in Rust and on the twin and
0.0 on the GPU, because `float` rounds 16777217.0 to 16777216.0. `0.1 + 0.2 == 0.3` is false in `f64` and true in
`f32`, so a branch on it diverges. A local that meets an `f32` (a store into an `f32` buffer, arithmetic with an `f32`
value) is `f32` on both sides and is unaffected. This is documented, not refused (coordinator ruling on the review of
m6.z2): write `0.0f32` or `let x: f32 = 0.0;`. Inferring the type from the uses, for either case, is not built
(`docs/development/NEXT_TASKS.md`).

**Limitation: vector operations follow two overflow modes.** The integer vector operations of `gust::math` (the
lane-wise arithmetic operators and `dot` on `u32` and `i32` lanes) are `#[inline]` functions in `gust`, so each crate
that uses one compiles its own copy. Measured in incremental dev and test builds (m6.a2): such an operation panics on
overflow only when both `gust` and the crate that compiles the copy have `overflow-checks` on; otherwise it wraps
modulo 2^32, as the GPU does. With one workspace profile the two modes agree, and a vector operation behaves like the
scalar operation beside it. Optimized non-incremental builds may inline code across crates differently, so a profile
that overrides `overflow-checks` for one of the two packages can see either mode there. This is documented, not fixed
(D39).

The ledger test also runs controls inside the domain (integer cases, and float cases on exactly representable values,
so they say nothing about rounding). They must agree between the GPU and plain Rust in both overflow modes; a
disagreement there fails the test, because it would mean the domain is wrong.

## 4. Floats

D22 gives each float operation a documented error bound, because GPU `f32` is not strictly IEEE. The GPU column
below is what WGSL allows; the twin column is Rust's IEEE 754 binary32 with round-to-nearest-even, and Rust does not
fuse `a * b + c` by itself.

Quotes (WGSL editor's draft, section numbers as read):

- 15.7.4 (accuracy): "the result may be rounded up or down". The table in 15.7.4.1 lists `x + y`, `x - y`, `x * y`
  and `-x` as "Correctly rounded", and `x / y` as "2.5 ULP for |y| in the range [2^-126, 2^126]". Comparisons are
  "Correct result".
- 15.7.4 (definition of "correctly rounded"): "The correctly rounded result of the operation for floating point type T
  is: x, when x is in T; otherwise: the smallest value in T greater than x, or the largest value in T less than x." So
  "correctly rounded" means exact when the result is representable and either neighbour otherwise, not
  round-to-nearest: a row below that calls an operation correctly rounded is portable only to within 1 ULP of Rust's
  result, unless the exact result is representable. What one adapter does is a separate, observed claim.
- 15.7.5 (fusion and reassociation): "An implementation may fuse operations if the transformed expression is at least
  as accurate as the original formulation." and "An implementation may reassociate operations."
- 15.7.2 (NaN and infinity): "Implementations may assume that overflow, infinities, and NaNs are not present during
  shader execution." A runtime expression that overflows or yields one then gives an indeterminate value (15.7.3),
  which section 8.2 defines as "some arbitrary implementation-chosen value of the static type".
- 15.7.2 (subnormals): inputs or outputs of the operations of 15.7.4 "may be flushed to zero". Other operations "are
  required to preserve subnormal numbers"; the arithmetic of this subset is in the first group. The same section
  lets an implementation ignore the sign of a zero. Since the 2026.22.1 pin, slangc emits the negation of a float
  vector as `-a` (it was `0 - a`, which gives `+0.0` for `+0.0`), so the vector now yields `-0.0` for `+0.0` like Rust;
  this is inferred from IEEE 754 and was not run on a GPU, and an adapter may still ignore the sign of a zero.
- 15.7.6 (conversions): "for non-NaN cases, floating point to integer conversion clamps the value to be within the
  range of the target type, then rounds toward zero." For NaN: "If X is a NaN, the result is an indeterminate value
  in T." For integer to float, when the value is not representable: "WGSL does not specify whether the higher or
  lower representable value is chosen". Since the 2026.22.1 pin, slangc folds a constant out-of-range float to `i32` or
  `u32` conversion at compile time, so such an expression no longer reaches this conversion and gives other values than
  on 2026.22 (measured on the RTX 5090 in spike SL221: `int4(float4(1e20, -1e20, 2147483648.0, -2147483904.0))` gave
  `2147483520 INT_MIN 2147483520 INT_MIN` on 2026.22 and `0 0 INT_MIN 2147483392` folded; `uint4(float4(-1.0, 1e20,
  4294967296.0, 3.9))` gave `0 0xffffff00 0xffffff00 3` and then `0xffffffff 0 0 3`). Neither route saturates like Rust;
  this is a D39 limitation of the out-of-domain case, not a promise (rows KM-05 and KM-06). In-range constants fold to
  the same value as before.

Per-operation bounds, with their input domains. "Domain" means finite operands and a finite result, each zero or
normal, unless the row says more. ULP is the unit in the last place of the result (15.7.4).
The last column is a spec-allowed
bound, not an observation.

| Operation | Domain | CPU twin | GPU, spec-allowed | Twin versus GPU |
| --- | --- | --- | --- | --- |
| `x + y`, `x - y`, `x * y` | domain | Nearest rounding: within 0.5 ULP of the exact result. | "Correctly rounded": either neighbour of the exact result, so within 1 ULP. | At most 1 ULP; identical when the exact result is representable. |
| `-x` | domain | Exact. | Exact ("Correctly rounded"). | Identical, except that the sign of a zero may differ (15.7.2). |
| `x / y` | domain, and `abs(y)` in `[2^-126, 2^126]` | Within 0.5 ULP. | Within 2.5 ULP. | At most 3 ULP. |
| `a * b + c`, any product feeding a sum | domain | Two roundings. | May be fused into one rounding (15.7.5). | No constant: derive it by error propagation (below).; observed fused on both measured adapters, see the contraction limitation below. |
| a chain of additions or subtractions | domain | Evaluated in the written order. | May be regrouped, with no accuracy condition (15.7.5). | No constant: derive it over the worst grouping (below). |
| `x == y`, `x != y`, `x < y`, `x <= y`, `x > y`, `x >= y` | no NaN operand, no subnormal operand | IEEE 754. | "Correct result". | Identical truth values. |
| `i32 as f32`, `u32 as f32` | any | Nearest, ties to even. | Exact when the value is representable (all `abs(x)` up to 2^24); otherwise either neighbour (15.7.6). | Identical up to 2^24 in magnitude; above it at most 1 ULP, not measured. |
| `f32 as i32`, `f32 as u32` | truncated value fits the target type | Truncates toward zero. | Truncates toward zero (15.7.6). | Identical. Only in-range `f32 as i32` has a test (`numeric`, against a host reference, on the GPU and on the twin); no test covers `f32 as u32` inside the domain. |
| float `%` | accepted by the validator, not covered | Not stated. | WGSL inherits it from `x - y * trunc(x/y)` (15.7.4.1). | No bound stated. Observed off on the Radeon 890M: 79 of 5000 rows of the rem_euclid inputs, `7.0 % 7.0` among them, which WGSL permits because `x / y` may be off by 2.5 ULP. For an exact remainder use `rem_euclid` (m11.math2), which does not use `%`. |
| `x.abs()`, `a.min(b)`, `a.max(b)`, `x.clamp(lo, hi)`, `x.floor()`, `x.ceil()`, `x.trunc()` (`f32`; m11.math) | domain; `lo <= hi`, no NaN | Exact. | "Correctly rounded" (WGSL 15.7.4.1; `clamp` may differ when `lo > hi`, outside the domain). | Largest error observed 0 over 5000 inputs including edges (equal as values; the sign of a zero is not compared). Since m11.fm the same test also reads error 0 on the RTX 5090 (with the flag-form halving loop); other adapters unmeasured. |
| `x.fract()` (`f32`; m11.math) | domain | Rust's `x - x.trunc()`, exact. | The helper `x - trunc(x)`: exact subtraction of an exact result. The spec row (WGSL 15.7.4.1) is inherited from `x - floor(x)`, which differs below zero, so ours is a deliberate own helper. | Largest error observed 0 (same inputs as above, negative values included). Since m11.fm the same test also reads error 0 on the RTX 5090 (with the flag-form halving loop); other adapters unmeasured. |
| `min`, `max`, `clamp` on `u32` and `i32`, and `abs` on `i32` only (m11.math; Rust has no `u32::abs`, m11.za) | any value; `lo <= hi`; `abs` not of `i32::MIN` | Exact. | Exact integer result (the Slang intrinsic of the same name). | Identical in 5000 inputs including `u32::MAX`, `i32::MAX`, `i32::MIN` (as a bound) and `2^31`. Since m11.fm the same test also reads error 0 on the RTX 5090 (with the flag-form halving loop); other adapters unmeasured. |
| `x.sqrt()` (m11.math) | `x >= 0`, normal | The `std` call (IEEE square root, correctly rounded). | Inherited from `1.0 / inverseSqrt(x)` (WGSL 15.7.4.1; `inverseSqrt` 2 ULP, division 2.5 ULP). The test uses 6.5 ULP of the exact value: the 2 ULP of the reciprocal root is up to 4 ULP of its inverse, plus 2.5. | Largest error observed 0.84 ULP of the exact value over 5000 inputs in `(0.001, 10000)`. Since m11.fm the same test also reads error 0 on the RTX 5090 (with the flag-form halving loop); other adapters unmeasured. |
| `x.sin()`, `x.cos()` (m11.math) | `abs(x) <= pi` | The `std` call; held to the GPU's bound in the test, its own error not measured. | Absolute error at most `2^-11` on `[-pi, pi]` (WGSL 15.7.4.1). | Largest absolute error observed 2.48e-7 (`sin`) and 2.39e-7 (`cos`). Since m11.fm the same test also reads error 0 on the RTX 5090 (with the flag-form halving loop); other adapters unmeasured. |
| `x.tan()` (m11.math) | `abs(x) <= 1.2` | The `std` call; held to the GPU's bound in the test, its own error not measured. | Inherited from `sin(x) / cos(x)` (WGSL 15.7.4.1); the test propagates `2^-11` through the quotient and adds 3 ULP. | Largest absolute error observed 8.26e-7. Since m11.fm the same test also reads error 0 on the RTX 5090 (with the flag-form halving loop); other adapters unmeasured. |
| `x.atan()`, `y.atan2(x)` (m11.math; `y.atan2(x)` lowers to `atan2(y, x)`, receiver first) | `abs(x) <= 50` for `atan`; `abs(x)` in `[2^-126, 2^126]`, `y` finite and normal for `atan2` (the test uses `abs(x) >= 0.01`, `abs(y) >= 0.01`, `abs(x), abs(y) <= 10`) | The `std` call; held to the GPU's bound in the test, its own error not measured. | 4096 ULP (WGSL 15.7.4.1; `atan2` on the domain stated). | Largest error observed 325 ULP (`atan`) and 336 ULP (`atan2`). Since m11.fm the same test also reads error 0 on the RTX 5090 (with the flag-form halving loop); other adapters unmeasured. |
| `x.exp()`, `x.exp2()` (m11.math) | `abs(x) <= 10` for `exp`, `abs(x) <= 14` for `exp2` | The `std` call; held to the GPU's bound in the test, its own error not measured. | `3 + 2 * abs(x)` ULP (WGSL 15.7.4.1). | Largest error observed 7.6 ULP (`exp`) and 0.75 ULP (`exp2`). Since m11.fm the same test also reads error 0 on the RTX 5090 (with the flag-form halving loop); other adapters unmeasured. |
| `x.ln()`, `x.log2()` (m11.math) | `x` in `(0.001, 10000)` | The `std` call; held to the GPU's bound in the test, its own error not measured. | Absolute error `2^-21` on `[0.5, 2]`, else 3 ULP (WGSL 15.7.4.1). | Largest error observed 1.8 ULP (`ln`) and 1.0 ULP (`log2`) outside `[0.5, 2]`; absolute 5.4e-8 (`ln`) and 5.6e-8 (`log2`) inside it, over a sweep of 300 inputs in `[0.5, 2]`. Since m11.fm the same test also reads error 0 on the RTX 5090 (with the flag-form halving loop); other adapters unmeasured. |
| `b.powf(e)` (m11.math) | `b` in `[0.25, 8]`, `e` in `[-3, 3]` | The `std` call; held to the GPU's bound in the test, its own error not measured. | Inherited from `exp2(e * log2(b))` (WGSL 15.7.4.1). The test derives it from the `exp2` row (`3 + 2 * abs(z)` ULP, `z = e * log2(b)`) plus the `log2` error carried through `e` and the product rounding (`powf_bound_ulps` in `float_math.rs`). | Largest error observed 10.9 ULP. Since m11.fm the same test also reads error 0 on the RTX 5090 (with the flag-form halving loop); other adapters unmeasured. |
| `std::f32::consts::{PI, TAU, E}` (m11.math) | any | The `f32` constants. | The same bits (a literal that round-trips). | Bit-equal on the GPU and the twin. Since m11.fm the same test also reads error 0 on the RTX 5090 (with the flag-form halving loop); other adapters unmeasured. |
| `x.round()` (`f32`; m11.math2) | finite `x` | Half-way cases away from zero. | The helper `__gust_round`: `t = trunc(x)`, then `t` plus or minus 1 by the sign bit when `abs(x - t) >= 0.5`. `x - trunc(x)` is exact, so the test is exact (`0.49999997` stays down), and WGSL `round` (half to even) is never emitted. Exact, except the sign of a zero result: it comes from `trunc`, and WGSL may not keep the sign of a zero (15.7.2). | Largest error observed 0; observed bit-equal, the sign of a zero included, over 5000 inputs: every `k + 0.5` for `k` in `[-1024, 1024)`, `+-0.49999997`, `+-0.50000006`, `+-4194303.5`, `+-8388607.5`, `+-8388608`, `+-0.0`. Since m11.fm the same test also reads error 0 on the RTX 5090 (with the flag-form halving loop); other adapters unmeasured. |
| `x.signum()` (`f32` and `i32`; m11.math2) | `f32`: not NaN; `i32`: any | `f32`: `1.0` for `+0.0` and positives, `-1.0` for `-0.0` and negatives; `i32`: `-1`, `0`, `1`. | `f32`: the helper `__gust_signum(float)` reads the sign bit (Slang and WGSL `sign` is 0 for a zero, so it is not used). `i32`: an overload, a comparison chain. Exact. | Bit-equal over 5000 `f32` inputs (`+-0.0` included) and identical over 5000 `i32` inputs (zero, `i32::MIN`, `i32::MAX`). Since m11.fm the same test also reads error 0 on the RTX 5090 (with the flag-form halving loop); other adapters unmeasured. |
| `x.to_radians()`, `x.to_degrees()` (`f32`; m11.math2) | finite `x` with a finite result | `x` times the `f32` constants of `std` (`library/core/src/num/f32.rs`): `PI / 180.0` and `57.2957795130823208767981548141051703_f32`, read from the installed toolchain's `rust-src`. | `(x * float(K))` with the same two constants. `x * y` is "correctly rounded" in WGSL's sense (either neighbour, see above), so the portable result is within 1 ULP of Rust's, not bit-equal. | Observed on the Radeon 890M: largest error 0, bit-equal over 5000 inputs. Since m11.fm the same test also reads error 0 on the RTX 5090 (with the flag-form halving loop); other adapters unmeasured. |
| `x.asin()`, `x.acos()` (`f32`; m11.math2) | `abs(x) <= 0.9` | The `std` call; held to the GPU's bound in the test, its own error not measured. | WGSL 15.7.4.1: `asin` is "the worse of" an absolute error of 6.81e-5 and the error inherited from `atan2(x, sqrt(1.0 - x * x))`; `acos` is "the worse of" an absolute error of 6.77e-5 and the error inherited from `atan2(sqrt(1.0 - x * x), x)`; `atan2` is 4096 ULP for `abs(x)` in `[2^-126, 2^126]` with `y` finite and normal. The test accepts the larger of the absolute bound and `4096 + 32` times the ULP at the larger of the exact and the actual magnitude (conservative where the spacing doubles, near a power of two such as `asin(x) = 0.5`; the 32 covers a few ULP from the argument `sqrt(1 - x * x)`, which is at least 0.43 on `abs(x) <= 0.9`). WGSL states no bound at `x = 0` or a subnormal `x` through the inherited row (`atan2` needs `y` finite and normal, and `y = x`): for `acos` the test runs those inputs and does not judge them, for `asin` it judges them by the absolute bound alone. | Largest error observed 346.7 ULP (`asin`) and 1310.1 ULP (`acos`; `x = 0` excluded) over 5000 inputs. Since m11.fm the same test also reads error 0 on the RTX 5090 (with the flag-form halving loop); other adapters unmeasured. |
| `a.rem_euclid(b)` on `i32` and `u32` (m11.math2) | `b != 0`; not `i32::MIN.rem_euclid(-1)` | The non-negative remainder (`u32`: `%`; `i32`: `r = a % b`, plus `b.abs()` (wrapping) when `r < 0`). | The overloads of `__gust_rem_euclid` over `__gust_rem`, the helper that stands for `%` (the SPIR-V guards included), plus `abs(b)` when `r < 0`. Exact. | Identical to `i64` and `u64` arithmetic over 5000 inputs each, including every pair of the edge values (`MIN`, `MAX`, `+-1`, `+-2`, `+-3`, `+-7`, `2^24`, `2^31`, `u32::MAX`). Since m11.fm the same test also reads error 0 on the RTX 5090 (with the flag-form halving loop); other adapters unmeasured. |
| `a.rem_euclid(b)` on `f32` (m11.math2) | `a` zero or normal, `b` normal with `abs(b) >= 2^-100`, `abs(a / b) < 2^254` | The `std` method: `a % b` (exact `fmod`), plus `b.abs()` when negative. | A helper, not the float `%`: WGSL `%` is inherited from `x - y * trunc(x / y)`, and on the Radeon 890M it returned a wrong whole divisor at exact multiples (a first version using `%` failed 79 of 5000 rows, among them `7.0 % 7.0`). `__gust_fmod` is `fmod` by binary long division (doubling and halving are exact, `x - s` for `s = y * 2^k <= x` is exact), then the sign of `a` and the one addition. `__gust_fmod` is exact on normal operands (each subtraction is exact, hence representable, whatever the rounding rule); the final `r + abs(b)` is a "correctly rounded" addition, so it may land on either neighbour (for example `(-1.0).rem_euclid(2^25)`): portable within 1 ULP of Rust's when `r < 0`, exact otherwise. The doubling test is `s <= (r - s)`, which cannot overflow for `abs(a)` near `f32::MAX` (m11.zc). The halving loop is deliberately the flag form (a `done` flag, no `break`): the same loop with a `break` was miscompiled by NVIDIA driver 610.88 (Vulkan, RTX 5090) once it needed 128 or more iterations (observed on 12 of 24 probe rows, and 3 rows of the test; the cause is inferred); do not simplify it back (m11.fm). Cost: up to about 509 loop iterations (254 doublings and 255 halvings) for the largest quotients, and the trip count depends on the data, so neighbouring invocations diverge; a typical quotient needs a few. | Observed on the Radeon 890M: largest error 0 over 5000 inputs, 377 of them whole multiples of the divisor, at both signs, with quotients up to about `2^226` (`1e30 / 0.7`, `3e38 / 1.5e-30`), and the m11.zc rows at `f32::MAX`. Since m11.fm the same test also reads error 0 on the RTX 5090 (with the flag-form halving loop); other adapters unmeasured. |
| `b.pow(e)` on `i32` and `u32` (m11.math3) | the result fits the type (and `e` is a `u32`) | Exact; panics on overflow in a debug build. | The overloads of `__gust_pow(b, uint(e))`: square and multiply over the bits of `e` (at most 32 trips; the loop exit is an integer compare in the loop condition, and the base is not squared after the last bit). Integer arithmetic, so exact when the result fits; an overflowing result wraps modulo 2^32 (WGSL section 6.2.3, as for `*`; see the overflow line of the outside-the-domain list). | Identical to `i64` arithmetic over 5000 `u32` rows and 5000 `i32` rows each (770 `u32` results above `2^31`, `(-2)^31 = i32::MIN` among the `i32` rows, bases `-1`, `0` and `1` with exponents up to `u32::MAX`, `e = 0`), on the GPU and the twin, no overflowing row. `0.pow(0)` is `1` on both (the base-0 row with exponent 0 and every `e = 0` row). Observed on the Radeon 890M and the RTX 5090. |
| `x.hypot(y)` (`f32`; m11.math3) | `x` and `y` zero or normal, `max(abs(x), abs(y))` in `[2^-126, 2^126]`, finite result | The `std` call (no intermediate overflow). | The helper `__gust_hypot`: `m * sqrt(1.0 + q * q)` for `m = max(abs(x), abs(y))`, `q = n / m`, `n` the smaller magnitude, and `0.0` when `m` is zero; `length(float2(x, y))` is not used, because WGSL inherits its accuracy from `sqrt(dot(v, v))`, whose square overflows near `1e30`. Derived bound (the test comment has the steps): `x / y` 2.5 ULP, `q * q` and `1 + q * q` "correctly rounded" (either neighbour), the `sqrt` row of this table (6.5 ULP), the last product either neighbour: relative error at most `11 * 2^-23`, so at most 22 ULP, measured at the spacing of the larger of the exact and the actual result. Not bit-equal to Rust's `hypot` (D39). | Largest error observed over 5000 inputs (pairs near `1e30` and `1e-30`, a zero operand, equal operands, magnitudes `2^-110` to `2^120`): 1.72 ULP on the Radeon 890M (4315 rows equal to the rounded exact value) and 2.45 ULP on the RTX 5090 (4262 rows); the twin 0.5 ULP (all 5000 equal to the rounded exact value). |
| `a.mul_add(b, c)` (`f32`; m11.math3) | `a`, `b`, `c` normal with a normal product and a normal or zero result | A fused multiply-add: one rounding of `a * b + c`. | `fma(a, b, c)` (slangc 2026.22 lowers it to WGSL `fma`). WGSL: accuracy "Inherited from `x * y + z`", and the builtin's note allows "an ordinary multiply to the target type followed by an ordinary addition", so the portable claim is unfused: within one ULP of the product `a * b` plus one ULP at the larger of the exact and the actual result (`x * y` is "correctly rounded", either neighbour; then the sum). A result is not promised bit-equal to Rust's. | The twin equals the `f64` reference rounded once on every row (no tie row needed skipping). Over 5000 rows, 1696 of them cancelling (`c` within three ULP of `-a * b`): the GPU was bit-equal to the fused result on all 5000 rows on both the Radeon 890M and the RTX 5090, with a largest error of 0.5 ULP at the result (0.497 of the allowed error). Observed, not promised. |
| NaN, infinity, subnormal operands or results, out-of-range casts | outside the domain | IEEE 754, kept subnormals, saturating casts. | Indeterminate, flushable, clamped (15.7.2, 15.7.6). | Ledger rows KM-05 to KM-08. |

Nothing in this table has been measured on a GPU except through the ledger rows and the exceptions named in this
paragraph, and no row is a promise for any one device. The measured exceptions are the `hypot`,
`mul_add` and integer `pow` rows of slice m11.math3 (`crates/gust-wgpu/tests/math3.rs`, observed on the Radeon 890M
and the RTX 5090, as each row's last column says: observed, not promised) and the float math rows described below.
Several existing tests compare float results exactly with a host value (for example
`translated_semantics_execute_on_gpu` and two tests in `typed.rs`), but on exactly representable inputs, so those
tests do not exercise float rounding. The first test that did is the polynomial example's twin-versus-GPU assertion
(m3.c, below). None of this makes a row above proven. The rows of the float math methods (slices m11.math and m11.math2) are the
exception to "nothing measured": `crates/gust-wgpu/tests/float_math.rs` ran on the Radeon 890M only, and its bounds are the f32
rows of the WGSL accuracy table (15.7.4.1, read from the gpuweb editor's draft source), the inherited ones derived from
the rows the specification names, never fitted to observations.

**Edges of the float math methods (slice m11.math; D39: documented, never chased).** None of these inputs is fed to the
twin or the GPU by a test. `min` and `max` on a `bool`, `Option` or array receiver pass rustc but are not supported: the lowering emits the Slang call
unchanged and whatever slangc does is unspecified. `a.min(b)` and `a.max(b)` with a NaN operand: the twin returns the other operand, the GPU is
unspecified. `x.clamp(lo, hi)` with `lo > hi` or a NaN bound: the twin panics, the GPU is unspecified. `i32::MIN.abs()`:
the twin panics in a debug build, the GPU is unspecified. `b.powf(e)` with a negative `b`: the twin gives NaN or the
`pow` rule, the GPU is unspecified (WGSL inherits it from `exp2(e * log2(b))`). `ln` and `log2` of zero and of a negative:
the twin gives `-inf` and NaN, the GPU is unspecified. `sin`, `cos` and `tan` outside `[-pi, pi]` (and `tan` near its
poles), `sqrt` of a negative, `atan2` with both operands zero, and any NaN, infinity or subnormal operand: outside the
domain of the bounds above. An unsuffixed integer literal operand of `min`, `max` or `clamp` is refused (GUST-E0326),
because Slang types it `int` where rustc may type it `u32`.

**Edges of the math methods of slice m11.math2 (D39: documented, never chased).** None of these inputs is fed to the
twin or the GPU by a test. `a.rem_euclid(0)` on an integer: the twin panics, the GPU gives 0 (the divisor guard of
`__gust_rem`) when the SPIR-V guards are on and is unspecified otherwise. `i32::MIN.rem_euclid(-1)`: the twin panics, the
GPU is unspecified. `f32::rem_euclid` with a zero divisor, an infinite or NaN operand, a subnormal operand or a result
below `2^-126`: the twin follows IEEE (NaN for a zero divisor), the GPU is unspecified (the loops of `__gust_fmod` are
bounded, so it ends). `round` and `signum` of NaN: the twin gives NaN, the GPU gives some value (`signum` of NaN is
`+-1.0` by the sign bit); `round` of an infinity is the infinity on both. `to_radians` and `to_degrees` of an infinity
or NaN: the product follows the GPU's multiplication rules (15.7.2). `asin` and `acos` outside `[-1, 1]`: the twin
gives NaN, the GPU is unspecified; inside `[-1, 1]` but beyond `abs(x) = 0.9` (and near it) the bound above is not
claimed, because `1 - x * x` loses digits there. An unsuffixed integer literal operand of `rem_euclid` is refused
(GUST-E0326), as for `min`.

**Edges of the math methods of slice m11.math3 (D39: documented, never chased).** None of these inputs is fed to the
twin or the GPU by a test; all are outside the documented domains. Integer `b.pow(e)` whose result does not fit the
type: the twin panics in a debug build (and wraps in a release build, as `*` does), the GPU follows the rule the overflow
line above states for `*` (the result wraps modulo 2^32). A NaN, an infinity or a subnormal operand of `hypot`,
`max(abs(x), abs(y))` outside `[2^-126, 2^126]`, and a result above `f32::MAX`: the twin follows IEEE (`hypot` has no
intermediate overflow), the GPU is unspecified. The helper's own text decides some of these, even on an IEEE-exact GPU:
`hypot(inf, inf)` has `q = inf / inf = NaN`, so it returns NaN where Rust returns infinity. Inferred, not measured: with
a `max` and `min` that ignore a NaN, `hypot(NaN, 1.0)` may be about 1.414 rather than NaN; with flush-to-zero, two
subnormal operands may reach `0 / 0` and give NaN. `mul_add` with a
NaN, an infinity, a subnormal operand or product, or an intermediate product that overflows while the fused result is
finite: the twin is the single fused rounding, the GPU is unspecified (WGSL may compute an ordinary multiply, which
overflows, then an addition). An unsuffixed integer literal base of `pow` is refused (GUST-E0326), as for `min`; the
exponent is always a `u32`, so a literal exponent needs no suffix.

**Limitation: reassociation.** WGSL 15.7.5 lets an implementation regroup a chain of additions with no accuracy
condition, so the GPU may add in a different order than the source. The twin adds in the written order.
Two correct programs can therefore differ by more than the per-operation bounds suggest, and a bound must be derived
over the worst grouping.

**Limitation: contraction (D22, D39, D326).** GUST does not forbid the GPU from fusing a product into a following
sum or difference: the generated Slang carries no `precise` qualifier, slangc is called without a floating-point
mode, and WGSL, the default route, has no way to forbid it (15.7.5 allows it). The CPU twin never fuses: Rust rounds
`a * b` and then the sum. So `a * b + c` on the GPU may be the single rounding of a fused multiply-add where the
twin has two, and a result may differ from the twin by the rounding of the product; where the product nearly
cancels the addend, that is many units in the last place of the small result. Observed, not promised (a
measurement of 2026-11-27, D326): on the NVIDIA RTX 5090 (driver 610.88) and the AMD
Radeon 890M (driver 26.11.2), on the WGSL route and on the SPIR-V route, every probed `a * b + c` gave the fused
result, in a multiply-add loop, in the Horner kernel of the polynomial benchmark and in saxpy; another driver,
adapter or expression shape may differ, and a driver may fuse one occurrence and not another. Writing
`a.mul_add(b, c)` asks for the fused form on both sides. There is no way today to ask for the unfused form on the
GPU; forcing it on the SPIR-V route was measured to cost time in kernels bound by multiply-adds (D326).
A GPU test in `crates/gust-wgpu/tests/math3.rs` (D328) prints which form each of its rows took and fails only on a
result that is none of the fused form, the unfused form, or the product rounded to its other neighbour; on the
RTX 5090, WGSL route, every row was fused.

**Deriving a tolerance for a kernel (done for polynomial in m3.c and for the float kernels of the other examples in m3.e1 and m3.e2,
see "Derived kernels" below).** An
expression-level tolerance is derived per test from these bounds and the test's input domain, and written in the test's doc comment. It is never an observed
maximum. Method: list the kernel's operations in order; mark the exact ones (multiplication by a power of two,
addition of 0, negation); bound each intermediate's magnitude from the input domain; give each inexact operation a
relative error of at most `u = 2^-24` on the twin and at most `2u` on the GPU for `+ - *` (one ULP of a normal
value is at most `2^-23` of its magnitude), and at most `5u` for `/` (2.5 ULP); propagate to first order; for
each chain of additions take the grouping with the largest partial sums on the GPU side (fusion never raises a bound;
reassociation can); the twin-versus-GPU bound is the sum of the two sides.
Observed maxima from measurement runs are recorded separately as observations on the measured adapter and never
become a tolerance. A sign flip near a root that stays inside the derived absolute bound is rounding, not a defect.

**Worked example (arithmetic on the kernel text, not a measurement).** The `evaluate` kernel of
`examples/polynomial` computes `squared = v * v`, `cubed = squared * v`, `curved = cubed - (2.0 * squared)`,
`linear = 0.5 * v` and `(curved + linear) + 1.0`, with inputs `k / 2048 - 1`, so `abs(v)` is at most 1. Multiplying by a
power of two is exact. Twin, in the written order: `squared` u, `cubed` 2u, `2.0 * squared` 2u, `curved` 7u (2u + 2u
plus u times its magnitude bound 3), plus `linear` 10.5u, plus 1.0 15u. GPU, with the worst grouping of the four
terms (magnitudes 1, 2, 0.5, 1): `squared` 2u, `cubed` 4u and `2.0 * squared` 4u from the products, then three
additions whose partial sums have magnitude at most 3, 4 and 4.5, costing 2u each time that magnitude, so 8u +
23u = 31u. The twin-versus-GPU bound is 15u + 31u = 46u, about 2.74e-6 absolute. The polynomial example's test
(slice m3.c) asserts 48u = 48 * 2^-24, about 2.86e-6, where the extra 2u is the margin for second-order terms.
Observation, not a tolerance: on the RTX 5090 the largest absolute twin-versus-GPU difference over the whole input
domain was 2.38e-7 (4u), and the twin equalled the host reference to the last bit.

**Derived kernels (slices m3.e1 and m3.e2).** The same method, per kernel, with the per-operation numbers of the table above (a
rounding of at most `u` times the result's magnitude on the twin, `2u` on the GPU for `+ - *`, `u` and `5u` for `/`
with the divisor in `[2^-126, 2^126]`), the GPU side without fusion, first-order propagation, and each input's range
asserted by a test of the example (the ranges that the later stages of typed-pipeline and staged-graph receive from
the GPU, in their ignored tests, and the state that a component-pool frame starts from). The asserted bound is the derived sum rounded up to a whole `u` plus
1u for the second-order terms. The step-by-step tables are in the doc comment of each example's bound constant. The
last column is an observation on the RTX 5090 (debug profile, 2026-11-01), printed by the
ignored tests (`--nocapture`) and kept in the m3.e1 and m3.e2 slice logs; it is not a tolerance and no test uses it.

| Kernel (example) | Output | Derived | Asserted, absolute | Observed twin versus GPU |
| --- | --- | --- | --- | --- |
| `evaluate` (polynomial, slice m3.c) | `out` | 46u | 48u = 2.86e-6 | 2.38e-7 |
| `transform` (signal-pipeline) | `out` | 898.46u | 900u = 5.36e-5 | 7.63e-6 |
| `step` (particle-step) | `velocity.x` | 1.79u | 3u = 1.79e-7 | 0 |
| `step` (particle-step) | `velocity.y` | 6.57u | 8u = 4.77e-7 | 0 |
| `step` (particle-step) | `position.x` | 96.08u | 98u = 5.84e-6 | 1.49e-8 |
| `step` (particle-step) | `position.y` | 6.30u | 8u = 4.77e-7 | 0 |
| `step` (particle-step) | `energy` | 85.75u | 87u = 5.19e-6 | 4.77e-7 |
| `calibrate` (typed-pipeline) | `temperature` | 170.16u | 172u = 1.03e-5 | 1.91e-6 |
| `calibrate` (typed-pipeline) | `humidity` | 5.13u | 7u = 4.17e-7 | 5.96e-8 |
| `calibrate` (typed-pipeline) | `quality` | 8.03u | 10u = 5.96e-7 | 5.96e-8 |
| `classify` (typed-pipeline) | `score` | 60.96u | 63u = 3.76e-6 | 0 |
| `finalize` (typed-pipeline) | `adjusted_score` | 12.78u | 14u = 8.34e-7 | 0 |
| `transform` (staged-graph) | `intermediate` | 192u | 193u = 1.15e-5 | 1.19e-7 |
| `summarize` (staged-graph) | `total` | 3885u | 3886u = 2.32e-4 | 0 |
| `integrate` (component-pool) | `vy` | 18u | 19u = 1.13e-6 | 2.98e-8 |
| `integrate` (component-pool) | `x` | 52.5u | 54u = 3.22e-6 | 3.73e-9 |
| `integrate` (component-pool) | `y` | 72u | 73u = 4.35e-6 | 1.86e-9 |
| three-step map chain (map-chain, slice m7.a2) | result | 18u | 18u * (1 + 2^-20) = 1.07e-6, relative | not recorded; `main` prints the worst error |

The map-chain row differs from the others: its bound is relative to an independent `f64` reference of the whole chain,
not to a twin-versus-GPU comparison, and it holds for the twin, the resident GPU chain and the materialised GPU chain
alike. It is derived in the doc comment at the top of `examples/map-chain/src/app.rs` (the module documentation, section "The float bound"): nine
rounding terms at up to 2u each (the GPU model: either neighbour; seven roundings, rescale's two counted twice through
`x * x`) for `x * gain + offset`, `x * x * k + x` and `(x + shift) * scale` in turn, with the slack `2^-20` covering the `f64`
reference's own error and the second-order terms the first-order argument drops.

Two properties of these kernels are worth stating. A chain of products has the same relative error in any grouping, and
every sum in them has two operands, so reassociation (15.7.5) cannot raise a bound; fusing a product into a sum only
removes a rounding. The one exception is `total` of staged-graph's `summarize`, which adds eight values: its bound is
derived over the left-deep grouping, the one with the largest partial sums, and the first addition (`0.0 + value`) is
exact. The kernels of the two graph examples are compared on identical inputs only (the twin is fed the GPU's
inputs to each kernel), so a bound covers one kernel's own roundings and not the rounding of the stage before. In the
staged-graph test the settings with exactly representable scale and offset give no rounding at all (observed 0); the
third set (scale 0.1, offset 0.3) is the one that rounds. A decision on a float (`severity` in `classify`, which compares `score` with 0.8 and 2.4) is
exact only while no value lies within the bound of its threshold; the typed-pipeline test checks that on the data it
uses, and a different input set could make the targets disagree on `severity`, as the ledger's float rows allow.

**Vectors and matrices (slice m6.g1).** The component-wise operators, `dot`, `mul_vec4` and the matrix products are
the scalar operations above applied lane by lane, so no new per-operation constant exists: a component-wise `+ - *`
is one rounding per lane (twin `u`, GPU `2u`, times the result's magnitude), `/` is `u` and `5u`, and negation,
`transpose`, swizzles, constructors, `from_cols` and `from_rows` move bits and are exact. A dot product and one
element of a matrix product (`m * v`, `m * m`, `mul_vec4`, `transpose(m) * v`) are sums of N products and take the
derivation of the doc comment of `crates/gust-wgpu/tests/vectors.rs`, over the worst grouping on the GPU side. The
test compares the GPU, the twin and an independent `f64` host reference, with integers exact.

| Operation (operands of magnitude at most 1 unless stated) | Derived twin | Derived GPU | Asserted twin, GPU | Observed twin versus GPU |
| --- | --- | --- | --- | --- |
| `a + b`, `a - b` per lane, `abs(r)` at most 2.5 | 2.5u | 5u | 2.5u, 5u | 0 |
| `a * b`, `a * k`, `k * a` per lane, `abs(r)` at most 1.5 | 1.5u | 3u | 1.5u, 3u | 0 |
| `a / b`, `a / k` per lane, `abs(r)` at most 2 | 2u | 10u | 2u, 10u | 2u |
| `dot`, `m * v`, `mul_vec4`, one element of `m * m`, N = 4 | 13u | 26u | 14u, 27u | 4u |
| the same with N = 3 (`Mat3`) | 8u | 16u | 9u, 17u | 4u |
| the same with N = 2 (`Mat2`, `Vec2` dot) | 4u | 8u | 5u, 9u | 2u |
| `-v`, `-m`: exact except the sign of a zero lane on WGSL (§1, D39); `transpose`, swizzles, `from_cols`, `from_rows`, integer vector operators | 0 | 0 | exact | 0 |

The last column is an observation on the RTX 5090 (debug profile, 2026-11-02), printed by `vectors` with
`--nocapture`; it is not a tolerance. A matrix product through a struct field and the `Vec4`/`Mat4` fields of a
`#[repr(C)]` struct (112 bytes, no padding) use the same bounds.

**Negation and the sign of zero (D39).** A module that names a matrix lowers `-m` to `m * -1.0` (section 1), which is the
twin's sign flip under IEEE arithmetic; `-v` is slangc's `vec(0) - v` on WGSL, which by IEEE would turn a `+0` lane into
`+0`. The test `matrix_negation_keeps_signed_zeros_and_subnormals_on_gpu` negates `Mat2`, `Mat4`, a `Mat3` column and a
`Vec4` whose lanes are zeros of both signs, subnormals of both signs, the smallest normal and ordinary values, and
compares bit for bit. Measured on the RTX 5090 (Vulkan, driver 610.88, slangc 2026.20, 2026-11-02, debug and release):
every `-m` lane equals the twin's sign flip, subnormals kept, and `-v` of `+0` gave `-0` and of `-0` gave `+0` (115
lanes), so this device shows no difference in either; another device or driver may.

**Limitation (D39): constant `Mat2::IDENTITY` and `Mat3::IDENTITY` on the SPIR-V pipeline.** On slangc 2026.20 (not
re-measured on 2026.21; the SPIR-V of the `vectors` golden, which holds these constants, is byte-identical on 2026.21 in
spike SL21, so the crash is expected to be unchanged) a kernel that multiplies by a compile-time constant `float2x2` or
`float3x3` (what `Mat2::IDENTITY` and `Mat3::IDENTITY` lower to) emits SPIR-V that crashes the process (segmentation
fault, exit 139 in a probe harness on the RTX 5090) when its SPIR-V is handed to wgpu (the faulting layer is not
isolated: the probe notes say naga's module creation passed and `create_compute_pipeline` crashed). The same source is
correct as WGSL, correct through SPIR-V passthrough, correct with a runtime `float3x3`, and correct for a constant
`float4x4`. The executed route of `gust-wgpu` is WGSL, which is why the `vectors` test uses the constants. No M6 GPU
case executes SPIR-V (the Spirv tier is `spirv-val` of the exported modules), so the matrix and uniform layout
decorations of the SPIR-V have never been executed. The exported SPIR-V of that module is valid (`spirv-val`, vulkan1.2,
checked by hand for the six kernels of `vectors`) but must not be dispatched through the SPIR-V ingestion path. This is
a difference of toolchain behavior, documented and not chased.

**Texture sampling (slice mx.t1).** `Texture2D::sample(sampler, u, v)` is outside the exact contract (D22): the CPU twin
computes the formula below in `f32`, and a GPU result is accepted inside the error domain below. A `load` or `store` is
exact.

**Coordinates.** `u` and `v` are normalised: `(0, 0)` is the top-left *corner* of texel `(0, 0)` and `(1, 1)` the
bottom-right corner of the last texel, so the centre of texel `(i, j)` is `((i + 0.5) / width, (j + 0.5) / height)`.
The unnormalised position is `x = u * width`, `y = v * height`.

**Address mode, applied first.** `ClampToEdge` clamps the coordinate to `[0, 1]`; a NaN coordinate becomes 0 on the
twin. `Repeat` uses `u - floor(u)`, so `1.0` wraps to `0.0`. For a linear read the mode is also applied to the
neighbouring texel *indices*: clamped to `[0, n - 1]`, or wrapped modulo `n`.
[`clamp_to_edge_clamps_the_coordinate_to_zero_one`, `repeat_wraps_with_u_minus_floor_u`,
`linear_with_clamp_repeats_the_edge_texel_past_the_first_and_last_centre`, `linear_with_repeat_wraps_to_the_far_edge`]

**Nearest** reads texel `(min(floor(x), width - 1), min(floor(y), height - 1))`; it is exact on the twin. A GPU may
pick the neighbouring texel when `x` is within an ulp of an integer; this is documented and not chased (D39).
[`nearest_picks_the_texel_the_coordinate_falls_in`, `nearest_follows_v_down_the_rows`]
The test (slice mx.t4) does not assert the formula's texel within 1/128 of a texel edge: there it asserts only that the
read is the formula's texel or one of the texels around it. This **widens** the statement above, which allows a
neighbour only "within an ulp" of an integer. The 1/128 is the test's tolerance, not a measurement. It is a choice
that assumes a sampler quantising the sub-texel position to 8 bits (steps of 1/256, so 1/128 is two steps); that
count was not read from any device (inferred). Vulkan guarantees only 4 sub-texel bits in core (a step of 1/16; 8 of
Vulkan 1.4 and Roadmap 2022), which this
tolerance would not cover; a device that needs the wider band fails the test, and the finding is then recorded here
(D52), not hidden by a looser assertion.
Where the nearest read of a GPU differs from the formula, the evidence is a probe of the band around each texel
edge: the largest observed distance was about a millionth of a texel on the measured adapter, four orders of
magnitude inside the 1/128 tolerance, which is therefore slack and not a measurement of this device; the probes have
not been run on another adapter (appendix A5 of [VALIDATION](development/VALIDATION.md) has the run record).
[`nearest_sampling_picks_the_texel_of_the_formula_under_clamp_and_repeat`]

**Linear** (bilinear) computes `x' = x - 0.5`, `i0 = floor(x')`, `fx = x' - i0` (and `y` likewise), reads the four
texels `(i0, j0)`, `(i0 + 1, j0)`, `(i0, j0 + 1)`, `(i0 + 1, j0 + 1)` after the address mode, and returns
`lerp(lerp(t00, t10, fx), lerp(t01, t11, fx), fy)` in `f32` in that written order, with
`lerp(a, b, t) = a + (b - a) * t` per channel (a vector texel is filtered channel by channel).
[`linear_at_a_texel_centre_is_that_texel`, `linear_between_centres_interpolates_with_the_distance`,
`bilinear_weights_the_four_texels_and_matches_the_hand_computed_sum`, `vector_texels_interpolate_channel_by_channel`]

**Error domain** of a GPU `sample` against that formula, per channel:
`|gpu - twin| <= 2^-8 * (max - min of the four texels) + 2 * ulp(max |texel|)`
(`cpu::texture::linear_error_bound`; the `2^-8` is an assumed 8-bit precision of the filter weights, see below; D52).
[`the_linear_error_bound_is_a_256th_of_the_range_plus_two_ulps_of_the_largest_texel`,
`ulp_is_the_gap_to_the_next_magnitude`]
The `2^-8` assumes a sampler that quantises the sub-texel position and the filter weights to 8 bits (steps of 1/256),
rounded to the nearest step. That is an assumption, not a guarantee, and no specification gives it. The WebGPU
specification (section "GPUSamplerDescriptor" and the sections near it) and the WGSL specification (section "Texture
Built-in Functions") state no number of bits for the weights. Vulkan requires `subTexelPrecisionBits` of at least 4 in
core (a step of 1/16) and of at least 8 of an implementation of Vulkan 1.4 or of the Roadmap 2022 profile (the Vulkan
specification, chapter "Limits", section "Limit Requirements", table "Required Limits"). The exposure is therefore a
device that reports fewer than 8, such as one that reports an earlier Vulkan version; the value is what the device
reports, and this repository has not recorded the RTX 5090's. Why the rounding matters (derived, not measured): a weight
error moves the result by at most that error times the range of the texels, per axis; rounding to the nearest 1/256 step
gives at most `2^-9` per axis, so `2^-8` of the range over both axes, whereas truncated steps (an error up to `2^-8` per
axis) could reach `2^-7`. A sampler that quantises worse than this leaves the bound, and the test then fails on it. The
bound is not widened for that (D92, D132: documented, not chased, D39); the evidence is the one adapter of section 1,
and a second adapter's `subTexelPrecisionBits` has not been compared.
Measured on the adapter of section 1 (slice mx.t4, 533 coordinates on each of three formats, so 1599 samples, per address mode, on a
Measured on the adapter of section 1 on a `float32-filterable` device, the largest `|gpu - twin|` was 0.865 of the
bound under ClampToEdge and 0.977 of it under Repeat, so no sample left the domain; the ratios are one adapter's
observation, not a requirement, and the bound itself is enforced on every adapter (appendix A5).
[`linear_sampling_is_within_the_error_domain_under_clamp_and_repeat`,
`the_fixture_kernels_that_sample_agree_with_the_twin_within_the_bound`]
NaN and infinite texels, and coordinates with `|u| > 2^24` or `|v| > 2^24`, are outside the domain: the twin does
not panic there (Clamp and Repeat both tested) and what it returns is unspecified. Only float textures have `sample`
at all (neither filter exists for an integer texture, a compile error); an integer texture is read with `load`.

## 5. Memory preconditions

A kernel is inside the contract only if both of these hold. A sequential CPU twin hides violations of the second.

- **In bounds.** Every index into a storage parameter is below its `len()`. A dispatch is rounded up to whole
  workgroups, so a kernel must guard the tail (the fixtures write `if i < out.len()`). An out-of-bounds access on the
  GPU is a dynamic error: WGSL section 6.5.7: "Executing an out-of-bounds access generates a dynamic error." The
  outcome is open: the invocation may trap, the load may return any value of the buffer or zero, the store may be
  dropped or may land in another location of the buffer. Memory accesses stay within the module's variables and the
  bound resources (section 2.2). Rust panics. KM-11 pins the observation (load returned 0, store dropped, with a
  4-element buffer and index 4).
- **Race-free.** Within one dispatch no two invocations write the same location, and no invocation reads a location
  that another writes (an element of a buffer or a texel of a texture; a texture bound to two parameters is refused, so a kernel reads its neighbours from a separate texture), except through the atomic functions. On the GPU a race is a dynamic error, which section 2.2
  says "may or may not be detectable"; after a dynamic error the program "may not behave as described in the rest of
  this specification". Parameter alias rejection (D34) is a different guarantee and does not prevent this.
- **Scatter stages (slice m14.s2sc).** A scatter stage of a `gpu_batch!` stores at a place its body computes
  (`target[place] = value;`, any `u32` expression), so the race-free rule is the caller's: within one run of the stage
  no two invocations may name the same slot of one target. The CPU twin checks it and panics on a repeated slot, naming
  the stage, the target and the slot (one bit per slot per target per run; a second run of the stage starts clean). On
  the GPU a repeated slot is a race and the winner is unspecified, so the dialect promises nothing for it; KM-15 of
  the ledger in section 7 records what a plain store from many invocations did. A place outside the target is the
  out-of-bounds rule above: the twin panics, the GPU drops the store or lands it elsewhere. A path of the body may store
  any subset of the targets or none, and a slot no path stores keeps its previous contents. The stage's extent is the
  one its shape names (`N`, or `count(n); CAP` as for any counted stage), never a target's length.
- **Atomic stages (slice m14.s2sa).** An atomic stage of a `gpu_batch!` (`atomic(&mut counts)` after the extent) is the
  sanctioned exception to "a stage's written places are distinct": its targets are touched only by `atomic_add`,
  `atomic_min` and `atomic_max` at `&mut target[place]`, where rows may name the same cell on purpose, so the race-free
  rule is met by the atomic functions (the exception the first paragraph of this section already makes). The stage never
  reads a target (GUST-E1008): a read would see a cell other rows are updating. Its extent is its rows', as for a scatter
  stage. Section 6 has what the twin and the GPU share.
- **Fused pairs (slice m14.pfsibM1).** Two free 1-D stages of one batch that share their inputs can be one kernel with
  two results, through plumbing that only hand-written tests and benches use (`gpu_batch!` groups nothing yet). The
  batch's device decides: the GPU runs the pair as one kernel and one dispatch, the CPU twin runs the two stages as
  written, and a device whose launch limits (as opened or lowered with `with_limits`) the fused kernel exceeds while
  the members pass runs the members, so fusion never makes a batch that builds refused. Each stage keeps its own body
  and locals; the results are element for element those of the two separate stages. `Batch::stages()` and
  `Batch::report()` describe the stages as written on every device (a pair is two entries, each with its own reads);
  only frame timing names a fused pair, as one pass called `a+b`, which covers stages `a` and `b`.
- **Views (slice m14.bzview, D294).** `view_as::<U>()` on a `GpuBuffer<T>` or a `GpuVec<T>` is a second element type
  over the same bytes, GPU-only (the CPU twin has no views). Both rules above apply to the bytes, not to the element
  type: a location is a byte range, so a store through a `UVec4` view writes four `u32` elements of the source, and
  the race-free rule counts a write through the view and a read through the source of an overlapping range in one
  dispatch as a race. Binding a view and its source to two parameters of one call with a writer is refused
  (`Error::AliasedBinding`), and a staged graph orders a writer through one and a reader through the other as one
  buffer. A view exists only when the live bytes are a whole number of `U` (`Error::BufferViewSize`), and its
  `len()` counts `U` elements, so the in-bounds rule reads indices of the view in units of `U`.
- **Texel addresses.** `Texture2D::load`, `StorageTexture2D::load` and `::store` and `WriteTexture2D::store` take
  texel coordinates `(x, y)` with `(0, 0)` the top-left texel, `x` to the right, `y` downward, stored row-major.
  They are exact and inside the contract only while `x < width` and `y < height`. Outside, the twin panics with
  "index out of bounds" (the same message as KM-11, and a coordinate past the width panics even when the flat index
  would exist, `a_texel_address_past_the_width_is_out_of_bounds_even_if_the_flat_index_exists`); the host methods of
  the carrier return `cpu::Error::TextureCoordinate`. On the GPU the outcome is open (row KM-12): WGSL `textureLoad`
  with an out-of-range coordinate returns an unspecified value (a texel of the texture, a zero value, or for a
  texture with an alpha channel a vector such as (0, 0, 0, 1)) and `textureStore` may be dropped. Measured on the
  adapter of section 1 (slice mx.t4), in a 4 x 2 `r32uint` storage texture at `(4, 0)` and at `(0, 2)`: the load
  returned 0 and the store changed no texel. A texture with an alpha channel and the other formats were not measured.
- **Why the twin cannot help.** The twin runs invocations one at a time in ascending `global_id.x`, so it
  produces one definite order. A racy kernel gives a clean twin result that matches a reference computed in the same
  order and proves nothing about the GPU, where the order is unspecified. Every reference in a fixture or example is
  therefore order-independent by construction: each written index has exactly one writer, or the kernel uses
  atomics.
- **What the twin does not model (later constructs).** The twin finishes one invocation before it starts the next, so
  it has no notion of a construct whose meaning spans invocations: workgroup barriers, subgroup operations and
  deliberate races (roadmap M7 plans barriers and shared memory, M8 subgroup operations). Before such a construct is accepted into the dialect, it needs a twin
  strategy written into this contract (what the twin does, and where it may differ from the GPU), or the kernels that
  use it must carry `#[kernel(cpu = "unsupported")]`, which leaves them without a twin. Running such a kernel
  one invocation at a time would give a clean result that says nothing about the GPU. Workgroup barriers and
  workgroup memory (m7.g1) took the second way: a kernel with a `Workgroup<[T; N]>` parameter or a
  `workgroup_barrier()` must say `cpu = "unsupported"` (GUST-E0717), and `cpu = "lockstep"` is rejected (GUST-E0709):
  a threaded lockstep twin measured far too slow (S7.4, D118), so no CPU strategy for barrier kernels is defined.
  Under `GUST_PROFILE=cpu` such a kernel has no `Run` implementation. Subgroup operations (m8.s) took the second way
  as well, through capability variants: see "Subgroup operations" below.
- **Workgroup memory starts as zeros (D174).** A `Workgroup<[T; N]>` parameter is a `groupshared` array of one workgroup,
  and every element reads as zero (`false` for a `bool`) until some invocation of the workgroup writes it, on every
  route this crate runs. On the WGSL route that is WGSL's own rule (naga zero-initialises workgroup variables); on the
  SPIR-V route (section 15) slangc's module has no such rule, because Slang refuses an initialiser on `groupshared`
  (E30623), so the emitted Slang zeroes the arrays itself, the invocations of the group sharing the work, and puts a
  barrier after it, before the kernel's first statement (measured on the RTX 5090 and the Radeon 890M:
  `crates/gust-wgpu/tests/spirv_route.rs`, 256 groups, three rounds, with a dispatch that fills the same memory with a
  pattern before; without the zeroing the 5090 showed the previous dispatch's pattern and the 890M garbage). A kernel
  that reads a workgroup element before it writes it is therefore inside the domain and reads zero. The CPU twin has
  nothing to say: a kernel with workgroup memory has no twin (`cpu = "unsupported"`, GUST-E0717), so there is no
  twin value to differ from this contract. A SPIR-V file exported by `cargo gust build` from a build without the
  feature has no zeroing (SPIR-V artifacts for precompiled kernels are not covered). A read of an element another
  invocation wrote with no `workgroup_barrier()` between the write and the read is still outside the defined domain.
  The validator checks the position of each barrier (every invocation of the workgroup must reach it), not this
  precondition.
- **Workgroup races.** Two invocations of a workgroup that write the same element of workgroup memory, or one that
  writes an element another reads, with no `workgroup_barrier()` between the accesses, are a race and outside the
  domain, as for storage parameters above. Workgroup memory is private to its workgroup: a barrier orders the
  invocations of one workgroup only, and no construct orders invocations of different workgroups within a dispatch.
  An index at or above the length of a `Workgroup` array is outside the domain, as an out-of-bounds index into a
  storage parameter is (the first row of this section); the GPU gives no trap to rely on. The size of all `Workgroup`
  arrays of a kernel is limited to 16384 bytes (GUST-E0718): the default of WebGPU's `maxComputeWorkgroupStorageSize`
  and the least that Vulkan's `maxComputeSharedMemorySize` guarantees.
- **Local and group ids.** `LocalId` (`SV_GroupThreadID`) and `GroupId` (`SV_GroupID`) are derived from
  `SV_DispatchThreadID` and the declared `workgroup_size(X, Y, Z)`: the local id is the dispatch id modulo the size per
  axis and the group id is the dispatch id divided by it. The twin of a kernel that uses only these ids derives them the
  same way, so such a kernel keeps its CPU twin.
- **Visibility.** The writes of a dispatch are visible after the dispatch completes. Within a dispatch, an invocation
  must not depend on another invocation's non-atomic writes.
- **Production CPU target (D51).** Under `GUST_PROFILE=cpu` the kernels run on `gust::cpu::CpuDevice` in every build,
  one thread per dispatch. A racy kernel is still outside the contract: it gives one deterministic result that proves
  nothing about the GPU. The launch rule below holds as written, and the limits of the GPU are not emulated.
- **Subgroup operations (m8.s, D140).** A subgroup is the set of invocations of a workgroup that the hardware runs
  together, and a subgroup operation combines the values of the invocations of the calling invocation's subgroup.
  The dialect has 21: the reductions `subgroup_add`, `subgroup_mul`, `subgroup_min` and `subgroup_max` (`u32`, `i32`,
  `f32`), `subgroup_and`, `subgroup_or` and `subgroup_xor` (`u32`, `i32`), `subgroup_all` and `subgroup_any` (`bool`),
  `subgroup_ballot` (a `UVec4`: bit `i` of the 128-bit mask is lane `i`, and the lanes at or past the subgroup size are
  0), `subgroup_broadcast_first(v)`, `subgroup_broadcast(v, lane)` and `subgroup_shuffle(v, lane)`, the exclusive scans
  `subgroup_exclusive_add` and `subgroup_exclusive_mul`, `subgroup_size()` and `subgroup_lane()`; and four derived in
  the dialect because their intrinsics do not build on every target: `subgroup_elect()` (the lane is the first lane;
  naga has no `subgroupElect`), `subgroup_count(bool)` (the popcount of the ballot) and `subgroup_inclusive_add` and
  `subgroup_inclusive_mul` (the exclusive scan combined with the invocation's own value). No cell of the S3 matrix is
  left out; the forms beyond its cells are listed, with where they ran, under "Forms beyond S3's cells" below. The twin
  cannot run them (see "What the twin does not model" above), so the rule is the second one: a body that calls an
  operation must require `subgroups` (a `#[variant(of = k, requires(subgroups))]` body, or a kernel that says
  `requires(subgroups)`), every body with a non-empty `requires` is lowered with `cpu = "unsupported"` (D139), and the
  CPU form of a kernel that has a subgroup variant is its portable body, the one with an empty `requires`. A call in a
  portable body or in a helper is GUST-E0745, and a function may not take the name of an operation.
  - **Where a call may stand (GUST-E0747).** Every invocation of the subgroup has to reach the call, as for a barrier:
    it is the whole value of a `let`, an assignment or a compound assignment (or an operand of arithmetic, a comparison,
    a cast or a unary operator there, or the argument of another operation) at the top level of the body or of a
    top-level `for a..b` loop with two literal bounds. Not under an `if`, `&&`, `||`, in an index, as a method receiver
    or in a loop with a run-time bound. A kernel that calls one has no `return` and no `break` or `continue` in a loop
    that holds one (GUST-E0415, E0416), and its invocation count is a multiple of 64 (GUST-E0751), so a workgroup is
    whole subgroups on every device measured (the check at launch is `Error::SubgroupSize`). A bounds guard is a
    statement `if` around the loads and the stores, never around the operation: an invocation past the end of the data
    holds a value of the author's choice and still takes part.
  - **The subgroup size is a property of the pipeline, not of the adapter.** `subgroup_size()` read in the shader gave
    32 on the RTX 5090 and 64 on the Radeon 890M through Vulkan, 4 on WARP and 8 on lavapipe (read in the shader, CI run
    42216215411), and on
    one device under DX12 (the 890M) two kernels of one process got different values (64 and 32). A kernel must not
    assume a size: read `subgroup_size()` and `subgroup_lane()`. Subgroups are consecutive runs of `size` invocations of
    a one-dimensional workgroup (`lane == index % size`) on every adapter measured; the tests check this before they use
    it. `subgroup_broadcast(v, lane)` and `subgroup_shuffle(v, lane)` with a lane at or past the size are outside the
    defined domain and were not measured.
  - **Lowering notes that a user can observe.** `subgroup_broadcast(v, lane)` with an integer literal lane is
    `WaveBroadcastLaneAt`; with any other lane it is `WaveReadLaneAt`, the same value (slangc refuses a run-time lane
    for the broadcast, E40012). `subgroup_and/or/xor` of an `i32` reduce the bits of the `u32` and convert back
    (`asint(WaveActiveBitAnd(asuint(v)))`): the plain `i32` reduction does not build on DX12 with naga 30.0.1. The
    exclusive scans give the identity at lane 0 (0 for the sum, 1 for the product), as measured on the adapters of the
    probe. The `f32` operations are bounded and not exact; the next item states the bounds.
  - **The `f32` contract (D39).** An `f32` `subgroup_add`, `subgroup_mul` or scan combines the lanes in an order the
    hardware chooses and the dialect does not specify, so the result is held to a bound that holds for any order, with
    `u = 2^-23` (two units of roundoff of `2^-24` per operation, the GPU's error for `+` and `*` of section 4) and `n`
    the number of terms (`n = subgroup_size()` for a reduction, `k` for the exclusive scan at lane `k`, `k + 1` for the
    inclusive scan; `n` is a run-time value, so the bound is stated over `subgroup_size()`). The probe measured the
    results within the bounds written with `u = 2^-24`, which are half as wide:
    - **sum** (`subgroup_add`, `subgroup_exclusive_add`, `subgroup_inclusive_add`): the result is within
      `gamma_(n-1) * sum(|x_i|)` of the exact sum of the `n` terms, `gamma_m = m*u / (1 - m*u)`. This is the
      order-free bound of a sum of `n` terms (the family of section 4 and of the float sums of `gust-algo` below), the
      one the probe held every adapter to;
    - **product** (`subgroup_mul`, `subgroup_exclusive_mul`, `subgroup_inclusive_mul`): the relative error is at most
      `(1 + u)^(n - 1) - 1`;
    - integers are exact within the domain (the sums and products wrap), and the exclusive scans give the identity at
      lane 0.
    The tests of this repository use powers of two, whose sums and products are exact in any order, so they pin the
    lane arithmetic and not these bounds; the probe is what held the bounds.
  - **Limitation: `min`/`max` of `f32` with a NaN or a signed zero (D39).** `subgroup_min` and `subgroup_max` of `f32`
    were measured exact on finite inputs. A NaN operand (WGSL section 15.7.2 lets an implementation assume there is
    none) and the order of `+0.0` and `-0.0` (the sign of a zero result is not specified) are outside the domain, as
    for the other float operations of section 4: the dialect promises nothing for them, they were not measured, and
    they are not a row of the ledger of section 7.
  - **Forms beyond S3's cells (ruling 4).** S3 ran `broadcast_first`, `broadcast` and `shuffle` on `u32` only, and its
    computed-lane cell was `WaveReadLaneAt`. The dialect also takes `i32` and `f32` for the three (`SubgroupScalar`),
    and `subgroup_shuffle` with a computed lane lowers to `WaveShuffle`. These forms are exercised by
    `crates/gust-wgpu/tests/subgroup.rs` (`lanes_u32`, `lanes_i32`, `lanes_f32`, and, since m8.z, the two cells
    `broadcast_literal_i32` and `broadcast_computed_f32` of its own `subgroup_forms` module) and ran on the adapters
    that appendix A6 of [VALIDATION](development/VALIDATION.md) names for each cell (a cell that did not run on an
    adapter says so there).

    The table of the forms beyond S3's cells, with the adapter and run each ran on, is appendix A6 of
    [VALIDATION](development/VALIDATION.md). The tests open the first Vulkan adapter, so the Radeon 890M was not
    selected in this slice, and no cell has run on it.
  - **The WGSL fix-up.** wgpu 30 rejects what slangc writes for a subgroup kernel in two places (the `enable subgroups;`
    line, wgpu issue 5555, and an `i32` lane argument of `subgroupShuffle` and `subgroupBroadcast`, issue 10818), so
    `gust::slang::wgsl::fixup_subgroups` edits the text: it removes the `enable` line and rewrites the lane argument
    `i32(expr)` to `u32(expr)` (a literal to `3u`). It is a text edit with no parse, the identity on any other text, it
    keeps CRLF, and it runs where GUST hands WGSL to wgpu (the run-time compiler and the reflected bridge) and in
    `cargo gust build`, which also updates the `artifactHash` of the reflection document, so the stored artifact
    verifies. A WGSL file that is not UTF-8 is left alone.
  - **Non-uniform use.** The macro is the only authority on uniformity: the GPU compiler does not check it and the
    dialect cannot write a non-uniform call (GUST-E0747). Hand-written kernels outside the dialect that called an
    operation under a condition, measured in the probe on five adapters (two vendors, a software adapter, two backends),
    all gave the sum over the lanes that reached the call, with no error from naga or a driver. That is an observation
    and not a promise (D39); it is not a row of the ledger of section 7, which `mismatch.rs` pins case by case.
  - **Contract of a kernel with two bodies.** GUST does not compare the portable body with the subgroup body. The two
    may write different elements as long as the caller's contract holds: the `partial_sums` and `count_if` kernels of
    `tests/fixtures/subgroup.rs` have the sum of the output as their contract, which the portable body (a copy, or a
    flag per element) and the subgroup body (one total per subgroup, written by its elected lane) both keep.
  - **What ran where.** The probe ran its 43 cells on the RTX 5090 and the Radeon 890M through Vulkan, on lavapipe in
    CI (43 of 43 of the plain cells passed; the three `i32` bitwise cells in the `asuint` form were added after that run
    and did not run on lavapipe), and on four DX12 entries (the RTX 5090, the 890M twice and WARP), where only 40 of 43
    passed for the plain forms: the three `i32` bitwise cells failed in naga's HLSL step and passed in the `u32` form the
    dialect lowers to. DX12 is not compiled into `gust-wgpu`. Not measured: Metal, the browser and
    workgroup sizes other than 64. The run record is appendix A6 of [VALIDATION](development/VALIDATION.md).

## 5a. Launch limits

The rules about the size of a launch: the extent, the cap, the split, the portable floor and graphs. The section
numbers of this page are kept, so this section carries the number 5a.

- **Launch extent and size (m7.d).** A launch covers an `Extent { x, y, z }` (the typed call's `call_extent`,
  `submit_extent` and `dispatch_extent`; the one-dimensional `call`, `submit` and `dispatch` mean `Extent { x: n, y: 1,
  z: 1 }`). Every axis is rounded up to whole workgroups of the kernel's `workgroup_size`, and the invocation id is
  `(x, y, z)` below the rounded axes, so `LocalId` and `GroupId` (`id % size`, `id / size` per axis) are exact in two
  and three dimensions. A buffer with the shared length rule holds exactly `x * y * z` elements; the product is
  checked, not wrapped (an overflow of a `u64` is `Error::Extent` on the GPU and the cap below on the twin).
- **Zero extents.** An extent with a zero axis has no invocations: the call is `Ok(())` on both backends, nothing runs
  and no buffer is touched, and no launch limit is checked, the workgroup-size limits (x, y, z and their product)
  included. The length rule still applies, with a product of 0.
  A kernel whose workgroup size has a zero axis is rejected whatever the extent.
- **The invocation cap (CPU and GPU).** The product of the three rounded axes must be at most 2^32
  (`Extent::MAX_INVOCATIONS`), because global ids are `u32`: `DeviceLimit` with the limit `global_invocation_id`,
  the requested count saturated to a `u64`, on both backends and for exactly the same extents. The cap is on the
  rounded product, not the raw one: 65537 x 65535 is 4294967295 elements, below 2^32, but 4296015872 invocations at a
  16 x 16 workgroup, so it is rejected, while 65536 x 65535 and 65536 x 65536 (exactly 2^32) are accepted.
- **Launch size (GPU only, m11.g4b).** The GPU backend enforces the device's workgroup size limits on all three axes
  (`max_compute_workgroup_size_x`, `_y`, `_z`) and `max_compute_invocations_per_workgroup` for their checked product.
  The workgroups per dimension (`max_compute_workgroups_per_dimension`, 65535 under wgpu's default limits; any lower
  `with_limits` value applies) are no limit on the size of a launch of a `grid` kernel: when a launch needs more
  workgroups on an axis, the host cuts it into pieces of at most that many per axis. The promise: every invocation of
  the rounded extent runs exactly once, with the `SV_DispatchThreadID`, `LocalId` and `GroupId` of an unsplit launch
  (`id.x` stays the global index; a piece's base is a whole number of workgroups, so the local and group ids are
  unchanged); the host encodes the pieces in one submission (x innermost, then y, then z), and a split launch is one of
  the schedules an unsplit launch may already have (neither that encoding order nor the order of invocations is part of
  the contract). For example
  5,000,000 elements at workgroup width 64 need 78125 workgroups and run as 65535 + 12590, and a 2^28 x 1 extent at a
  16 x 16 workgroup is exactly the cap and runs as 257 pieces. What remains a `DeviceLimit` (checked before anything is
  compiled): the 2^32 invocation cap above, on both backends; more than `gust_wgpu::MAX_SPLIT_DISPATCHES` (4096)
  pieces (limit `split dispatches`); a staged graph node and the
  deprecated `dispatch_f32`/`dispatch_u32` (they are not cut); a kernel with no split variant (a hand-built descriptor,
  a `pixel` kernel); a build that has neither the run-time compiler (`slang-runtime`) nor a precompiled artifact of
  the kernel's split variant (D209: `cargo gust build` writes that artifact beside the kernel's own, under a key of
  its own, so a native build with the committed artifacts splits without any compiler, and an artifact is used before
  a compile at run time, as for every kernel; the browser build splits the same way, from the artifact alone, and
  without it the launch keeps the `DeviceLimit`: `examples/web-vector-add` runs both under `check-web`, with the
  limit lowered by `with_limits`); and a variant that exceeds another limit of the device (its one extra uniform, its
  binding index, the 16 bytes of the hidden uniform against `max_uniform_buffer_binding_size`), which keeps the plain
  refusal of the workgroup limit. So graphs (staged graph nodes, whose launches are checked when the graph is
  validated), the deprecated `dispatch_f32`/`dispatch_u32`, `pixel` kernels and builds with no shader source for
  the variant all keep the plain refusal. An indirect
  dispatch is neither split nor refused by the host for its workgroup count: the host never sees that count (the GPU
  reads it from the arguments buffer), so the count is unchecked by the host (the other limit checks of the launch
  still apply). With wgpu's default instance flags, wgpu itself may silently zero a count past the real device's
  per-dimension limit on Vulkan, and a limit lowered with `with_limits` never applies to it (the note on
  `run_indirect` in `gust-wgpu`'s graph module); the kernel that writes the arguments must clamp. A kernel built for the CPU is
  `KernelTarget` on a GPU device. The error of an axis over the limit still names
  the axis (the limit string ends in `(y)` or `(z)` for those two). The macro-emitted twin uses the CPU backend (m3.c)
  and visits the invocations in ascending z, then y, then x.

  Status of the claims above (m11.r4fix). *Contract:* every invocation of the rounded extent runs exactly once with
  the ids of an unsplit launch, and the refusals listed. *Tested* (`crates/gust-wgpu/tests/split.rs`): the ids and
  the single run of every element on x, y and z (`the_host_split_equals_the_hand_split_on_x_y_z_and_all_three`,
  `a_split_launch_runs_exactly_the_rounded_extent_and_no_invocation_more`,
  `the_host_split_of_a_two_dimensional_launch_equals_the_twin`), at the real limit
  (`the_host_split_at_real_size_runs_every_element_once`), through the typed submit and a batch
  (`a_typed_submit_of_a_split_launch_runs_every_element_once`, `a_batch_of_two_split_calls_runs_in_order`), a kernel
  with a module constant, `mul_add` and `hypot`
  (`a_split_launch_of_a_kernel_with_a_constant_mul_add_and_hypot_equals_the_unsplit_launch`); and the refusals before
  compilation: the piece cap (`a_launch_of_more_than_the_most_pieces_is_refused_before_compiling`), the invocation
  cap (`an_extent_over_the_invocation_cap_is_refused_as_global_invocation_id_on_both`), a variant over the uniform
  count (`a_variant_over_the_uniform_limit_keeps_the_plain_refusal`) and over the uniform binding size
  (`a_hidden_uniform_over_the_uniform_binding_limit_keeps_the_plain_refusal`), and a staged graph node of a kernel that
  carries a variant (`a_staged_graph_node_past_the_workgroup_limit_is_refused_not_split`: the graph checks every
  dispatch node's launch when it is validated, before anything is prepared or compiled). Two refusals have unit tests
  only, not a GPU launch: a `pixel` kernel has no variant
  (`a_gpu_grid_kernel_has_a_variant_and_a_cpu_or_pixel_kernel_has_none` in `crates/gust-macros/src/tests/profile.rs`),
  and a build without the run-time compiler plans no split
  (`a_split_variant_is_planned_only_in_a_build_with_the_run_time_compiler` in `crates/gust-wgpu/src/compile/source.rs`).
  *Not claimed:* the order of the pieces and any visibility between them (one piece reading what another
  wrote, atomics across pieces, except the one atomic histogram of a batch stage in section 6).
  *Inferred, not tested:* the plain refusal of a split-capable `#[gpu_module]` kernel through
  the deprecated `dispatch_f32`/`dispatch_u32`, which no test exercises with a kernel that
  carries a variant (`crates/gust-wgpu/tests/limits.rs` tests the refusal of hand-built descriptors, which have none,
  on that path). An indirect launch is not in that list: it is neither split nor refused by the host for its workgroup
  count (read in `check_indirect_launch` and `prepare_indirect` in `crates/gust-wgpu/src/dispatch/prepare.rs`; m11.r5fix), and
  no test here launches a split-capable kernel indirectly.
- **The portable floor (opt-in, m8.f, D143).** A crate that sets `limits = "portable"` in `[package.metadata.gust]` has every
  `#[kernel]` body, and the kernel of each `#[gpu_fn]` function and `par_for!` call (m11.floor), checked when it compiles against `gust::limits::PORTABLE`, the WebGPU defaults: a workgroup of at most
  256 x 256 x 64 and 256 invocations, 8 storage buffers, 12 uniform buffers, 16 sampled textures, 4 storage textures,
  16 samplers and 16384 bytes of workgroup memory per kernel. A kernel over one limit is GUST-E0746 (which stands where
  E0718 would for such a crate). Without the setting nothing is checked at compile time and the launch checks above stay
  the only ones. The check counts what a kernel's source decides; the limits that depend on a launch (binding and buffer
  sizes, workgroups per dimension) are not in the table. No
  GUST device opens with more than these values for the limits in the table (`gust-compute-wgpu` asserts it), so a kernel
  over the floor already fails at launch with `DeviceLimit`; the floor moves that failure to the build. **The floor does
  not settle D84's two meanings of "default"**: those are about `max_buffer_size`, `max_storage_buffer_binding_size` and
  `max_compute_workgroups_per_dimension`, which `LimitsPolicy::Adapter` raises on a native adapter and the table does not
  hold. Default enforcement of the floor is a later decision.
- **Staged graphs and the generated host (m7.d).** A staged graph (`StagedGraph`) supports one-dimensional dispatches
  only. A node with a y or z extent above 1 is refused with `Error::Extent` when the graph runs, but the graph checks
  the length of a shared buffer first and from the x axis only, so with a shared-length buffer the error may be
  `BufferLength` instead; and a node with a zero y or z axis is refused, not `Ok` as in every other path. Graph nodes
  with a y or z extent are a follow-up. The host code that `render_wgpu_source` generates takes `element_count: u32`
  for a kernel with a one-dimensional workgroup (no y or z extent can be given to it) and `extent: [u32; 3]` for a
  kernel with a two- or three-dimensional workgroup; it checks no launch limit. Each buffer parameter (storage and
  uniform) is a `wgpu::BufferBinding<'_>` bound as `wgpu::BindingResource::Buffer(..)` (m14.arrlen, D330): a GUST
  buffer passes `buffer.as_binding()` and a `GpuVec` passes `vec.as_buffer().as_binding()`, so a kernel's
  `arrayLength` is the live length and not the pooled size class; a uniform passes
  `uniform.as_wgpu_buffer().as_entire_buffer_binding()`, and so does a raw `wgpu::Buffer` of exactly its data's size
  (`buffer.as_entire_buffer_binding()`). Textures and samplers are unchanged. The rendered text is not compiled or run anywhere in the repository.
- **A device shared with a renderer (m14.devshare.1, D247, D248).** `HeadlessDevice::adopt` wraps a device the caller
  opened, so that a renderer presents from the device GUST runs on. Surface, adapter, device and queue must come from
  one `wgpu::Instance`: a device from another instance given to `Surface::configure` panics inside wgpu-core, or
  silently binds the surface to an unrelated device of the surface's own instance, and GUST cannot detect either. A
  device GUST opened itself lives in a private instance and is never given to a surface. The adopted device keeps the
  semantics of an opened one, with these differences: its limits are the device's own; an optional feature the caller
  did not enable degrades (timestamps, coherent storage and `float32-filterable` report false, a linear sampler over a
  32-bit float texture is `Error::TextureFilter`, the SPIR-V route falls back to WGSL) and a capability whose feature is missing is
  `Error::MissingFeatures`; GUST's blocking calls wait for every submission on the queue, including the renderer's;
  an error scope the caller holds on the same thread also catches the errors of GUST's infallible paths; GUST never
  calls `destroy`. Adopting one device twice makes two GUST devices whose buffers refuse to mix. `set_default_device`
  makes the shared handle the default device, and refuses one that lacks a capability of the build
  (`Error::DefaultDeviceCapability`). Evidence: Radeon 890M on Vulkan; the RTX 5090, DX12 and the browser are pending.

## 6. Atomics

- **GPU (exists).** `atomic_add`, `atomic_min`, `atomic_max`, `atomic_exchange` and `atomic_compare_exchange` are
  statement-only calls on `RWStructuredBuffer<u32>` or `<i32>` elements (`i32` has no min or max), with two exceptions:
  the old value of `atomic_add` and of `atomic_exchange` may be bound by a `let` (`m11.fetch`, `m14.xchg`, below).
  WGSL section 17.8:
  "All atomic built-in functions use a relaxed memory ordering." and "No synchronization or ordering guarantees apply
  between atomic and non-atomic memory accesses". Ordering holds only among atomic operations on the same location,
  and GUST offers no stronger ordering. Do not use an atomic to publish non-atomic data to another invocation in the
  same dispatch.
- **The ordering rule.** An atomic whose final result does not depend on the order of the contending invocations
  gives the same result on both targets: `atomic_add` (it wraps modulo 2^32 on both targets by definition, its
  specification body in 17.8.3.1 is `old + v`, and the twin's version uses `wrapping_add`, unit-tested at
  `u32::MAX` and `i32::MAX` in `runtime.rs`; no kernel test drives an atomic add past the limit), `atomic_min` and
  `atomic_max`. A result that depends on which invocation goes first (`atomic_exchange`, a contended
  `atomic_compare_exchange`) is set-valued on the GPU: any invocation may win. The twin runs invocations in ascending
  order and so yields one member of that set: the exchange of 257 invocations ends at 256, the contended
  compare-exchange from 999 to `id + 1` at 1 (KM-09). That is the twin's order rule and nothing else: tests of such
  kernels accept the whole set on the GPU, never the twin's value, and the twin's value is asserted separately.
- **The CPU twin (exists, m3.d).** `atomic_add`, `atomic_min`, `atomic_max`, `atomic_exchange` and
  `atomic_compare_exchange` in `crates/gust/src/runtime.rs` are real sequential operations on `u32` and `i32`
  through a sealed helper trait, so a float receiver stays a rustc error (the validator already rejects it). Because the
  twin runs one invocation at a time, a plain read-modify-write is atomic. The shadow functions return the old value
  (the exchange and the arithmetic ones) or whether the swap happened (compare-exchange); in a kernel only the old
  value of `atomic_add` and of `atomic_exchange` is observable (`m11.fetch`, `m14.xchg`, below), the others are
  statement-only. The twin's
  compare-exchange never fails spuriously.
- **Deferred writes in a batch stage (slice m14.defer1a, D298).** `b.deferred::<T, LastWriter>(n)` declares a handle that
  a stage with `deferred(&mut owner)` writes at places its rows compute, several rows to one place: `owner[place] =
  value;`, a whole element (a number, a struct or an enum of the batch; an enum travels as its word), once on every
  path, never read in the writer. **The meaning is the sequential loop: the stores take effect in the order frame,
  stage, row**, so the last row to store at a place wins, and a place no row stored keeps its bytes. GUST generates
  the writer (each row's value in a hidden buffer, and per place the highest row number plus one by `atomic_max` in hidden bins) and a sync (one thread per place copies the winner's whole value and
  clears the mark; with nothing pending it changes nothing). The builder places a sync when the block is sealed, before
  the first stage that touches the target after a writer: in the same frame, or, when no stage of the list touches the
  target after its last writer (a carried target), in the next frame, so a write is pending across at most one frame that
  reaches the queue. `b.flush(&owner);` is a sync at its place in the block. A ticket of a carried target and
  `dispatch()` merge it in their frame, after the stages; a view of one is `Error::Pending`; a host `write` replaces the
  target and what was pending; a resize of the target makes it and its bins again, zeroed, and a resize of the rows of
  its last writer applies what was pending first, in a submission of its own. The CPU twin runs the same generated
  writer and syncs through the same frame code, so a missing or misplaced sync shows on the twin; the tests compare the
  whole target of the twin and of the GPU with a host loop. A place outside the target panics on the twin and is open on
  the GPU (D39). A writer binds one storage buffer more than the scatter stage it replaces (its row values and its
  bins), and a writer has fewer than `u32::MAX` rows.
- **Atomics in a batch stage (slice m14.s2sa).** `gpu_task!(count(n); ROWS, atomic(&mut counts, &mut sums), |i| {
  atomic_add(&mut counts[key[i]], 1u32); })` accumulates into handles of the block at any `u32` index, with
  `atomic_add` on `u32` and `i32` targets and `atomic_min` and `atomic_max` on `u32` targets; `atomic_exchange` and
  `atomic_compare_exchange` stay in a `#[gpu_module]` kernel (GUST-E1027). The stage adds to what a target holds: a
  target persists from frame to frame like any buffer (and is zeroed when a resize makes it again), so the author
  clears it, for example with an in-place stage `gpu_task!(&mut counts, |k| { counts[k] = 0u32; })` before the
  counting stage. **What equality means.** The twin equals the GPU over the whole target when every cell receives one
  kind of operation (only adds, only mins or only maxes) and no index, operand or condition of an atomic depends on a
  bound old value: the final value of such a cell does not depend on the order of the rows (the ordering rule above), so
  the whole target is bit-equal and the tests compare whole buffers. A stage that binds `old` (`let old =
  atomic_add(..);`, legal as in a module, `m11.fetch`) has the set-level equality of D203 only: per-cell totals of the
  first add are exact on both targets, and anything steered by `old` is a member of a set on the GPU, where the twin's
  is the row order's. A cell that receives two kinds of operation (an add and a max) is order dependent and is the
  author's: the check does not see it. An index out of the target is the out-of-bounds rule (KM-11, D39): the twin panics
  and the GPU is open. The twin runs a stage's rows in ascending order with the shadow functions, so each operation is
  atomic; the classifier's `Why::Atomic` only keeps such a kernel out of the `pixel` shape. An uncounted stage (a direct
  launch) over more than `max_compute_workgroups_per_dimension` workgroups on an axis is cut into pieces like any `grid`
  kernel (the split above), and the pieces add into one target: `gpu_atomic_over_more_rows_than_the_workgroup_limit`
  (`examples/batch-basics/tests/atomic.rs`) runs a histogram over 65535 * 256 + 1000 rows and compares the whole counts
  buffer with the host's, on the Radeon 890M and the RTX 5090. This is a test of that one stage over two adapters, not
  the claim that the pieces see each other's writes: atomics on one cell commute, so the order of the pieces is not
  needed. On a device whose real limit is at least 65535, a counted stage runs under the indirect launch, which is
  neither split nor refused for its workgroup count (5a): a counted atomic stage above the limit is not tested. A
  counted stage's grid is two-dimensional, x at most 65535 and the rest along y, written by the GPU, so a device whose
  per-dimension limit is below 65535 takes the bounded launch for every counted stage, so that the indirect grid is
  never one the device would drop (`m15.cntlimit`). The limit read is the device's own, which `with_limits` may lower
  (never above the real one), so a lowered device predicts the launch a real device with that limit takes. The bounded
  launch is cut into pieces like any direct dispatch, or refused as `DeviceLimit` (`split dispatches`) when the pieces
  are too many. Tested on the RTX 5090 (`crates/gust-wgpu/tests/counted_limit.rs`): 65537 groups (x = 65535, y = 2) with
  every row against the host reference on both launches, a device lowered to four groups with either launch wanted
  (bounded, no args buffer), and the refusal for too many pieces. The real-limit rule is also tested on a device whose
  caller asked for four groups per dimension and GUST adopted: the counted stage takes the bounded launch, gives the
  host reference, and the stage that needs too many pieces is refused (`split dispatches`); a unit test covers the rule
  itself.
- **The old value of `atomic_add` (`m11.fetch`).** `let old = atomic_add(&mut c[i], 1u32);` (also `i32`, and with a
  type annotation) binds the value the cell held before this invocation's add; the call must be the whole initializer
  of the `let`. It lowers to the same Slang call as the statement form, `c[i].add(..)` (Slang's `Atomic<T>.add` returns
  the old value), with the result bound to the local. With n adds to one cell in one dispatch, the old values returned
  are, for a cell that receives only `atomic_add` in the dispatch, a permutation of the prefix sums that the adds
  produce in some order, modulo 2^32 (for adds of 1 to a cell that held 0: the values 0 to n-1, each once; a cell that
  also receives another kind of operation has no such statement); which invocation gets which value is schedule-dependent and unspecified on the GPU and
  on the twin, and the per-cell total stays exact. The twin runs one invocation at a time in ascending order, so it
  returns the prefix sums in invocation order (the invocation with id k gets k for adds of 1 to a cell that held 0):
  one member of the set, its own order and nothing else. Tests of such kernels compare sets (the multiset of values or of the ids written by slot, with
  every slot below the count filled and none above), never a per-invocation GPU value, and never the twin's slot against
  the GPU's. The value of `atomic_min`, `atomic_max` and `atomic_compare_exchange`, and the value of `atomic_add` or
  `atomic_exchange` in any other position (an operand, an index, an argument, an assignment, a condition), stay
  `GUST-E0606`.
- **The old value of `atomic_exchange` (`m14.xchg`).** `let old = atomic_exchange(&mut c[i], v);` (also `i32`, and with
  a type annotation) binds the value the cell held before this invocation's store, under the same position rule as
  `atomic_add`: the call is the whole initializer of a `let`. It lowers to `c[i].exchange(..)` (Slang's
  `Atomic<T>.exchange` returns the old value; the emitted WGSL binds the result of `atomicExchange`). For a cell that
  receives only `atomic_exchange` in the dispatch, the old values returned, together with the cell's final value, are a
  permutation of the cell's initial value together with the values stored: every stored value is seen by exactly one
  later invocation or is the final value. Which invocation gets which is unspecified on the GPU (WGSL 17.8: ordering
  holds among the atomic operations on one location). This is not the prefix-sum statement of `atomic_add`. The twin
  gives each invocation the value stored by the one before it in ascending order (the first gets the initial value) and
  the last store stays, so a list pushed this way is exactly descending by row on the twin and some permutation on the
  GPU: tests compare the permutation, or the set of ids reached from each list head, never a per-invocation GPU value
  and never the twin's order with the GPU's, and the twin cannot show a reader that reverses where it should sort. A
  store of the old value (`next[i] = old;`) is a non-atomic store, so it is not visible to another invocation of the
  same dispatch: walk such a list in a later dispatch (or on the host) only. In a batch atomic stage `atomic_exchange`
  stays `GUST-E1027`.
- **Compare-exchange may fail spuriously.** WGSL's only compare-exchange is `atomicCompareExchangeWeak` (17.8.5):
  "The equality comparison may spuriously fail on some implementations." So even an uncontended compare-exchange
  that should succeed is not guaranteed to, and in the contended case the unchanged value (999 in the ledger case)
  is also a spec-allowed result. The contract (D47): on the GPU the success case is set-valued, the cell ends at the new
  value or stays unchanged (`{7, 11}` for 7 to 11, `{-5, 11}` for -5 to 11); on the twin it is exact (11). The failure
  case (compare against a value the cell does not hold) is exact on both, because a spurious failure only adds failures.
  The returned flag is never part of the contract: the GPU form is statement-only. On the pinned Slang the emitted
  WGSL retries after a spurious failure (Slang #13918: a retry loop around `atomicCompareExchangeWeak`, read from the
  emitted text; not re-measured on a GPU), so the spurious failure that the contract allows is not expected there.
  The contract stays weak because it covers other pins and targets; the assertions are not tightened (the golden
  counts of spike SL22 are appendix A7 of [VALIDATION](development/VALIDATION.md)).
- **Tested (GPU measured, twin exact).** `crates/gust-wgpu/tests/atomics.rs` checks a contended `atomic_add` sum, the
  contended minimum and maximum, the compare-exchange failure case, and signed add and exchange exactly, on the GPU
  and on the twin, and the uncontended compare-exchange success cases (unsigned and signed) as a set on the GPU and
  exactly on the twin. The twin's final cell is compared directly with the GPU's in the contended add, min and max
  tests and the failure case, and not in the contended exchange and compare-exchange or the two success cases. In
  the signed sequence (add, exchange, compare-exchange on one cell) the add and exchange steps are pinned to the same
  literals (-4, -5) on both sides without comparing the sides, and the compare-exchange step is the set `{-5, 11}`
  on the GPU and 11 on the twin. For the contended
  exchange the GPU must end in 0 to 256 and for the contended compare-exchange in 1 to 257 or at the unchanged 999
  (the weak compare-exchange may fail every attempt); the twin is asserted at 256 and at 1 respectively, and never
  compared with the GPU there. The returned old value of an atomic is observable in GPU code for `atomic_add`
  (`m11.fetch`) and `atomic_exchange` (`m14.xchg`) only (`crates/gust-wgpu/tests/fetch.rs`: the scatter and the signed
  ticket, compared as sets; the exchange permutation and the list push); for the others
  it is not (statement-only), and the twin returns it and `runtime.rs` unit-tests it.
- **Weak compare-exchange on the GPU (D47).** The compare-exchange success cases (a single invocation, 7 to 11 and -5 to
  11) are asserted as the set `{7, 11}` and `{-5, 11}` on the GPU, because WGSL allows a spurious failure there too
  (17.8.5); on the twin they are asserted at 11, by definition. The RTX 5090 took the exchange branch in every measured
  run, so the spurious branch is exercised only by the GPU-free test of the two check functions that the GPU tests call,
  never by an adapter. On the 2026.23.1 pin (and on 2026.22.1, 2026.22 and 2026.21 before it; m15.pin2231 spike, identical WGSL) the emitted WGSL is a retry loop (see the bullet
  above), so the set is probably wider than that pin's WGSL produces; it stays because the contract is weak. Because the
  unchanged value is accepted in every compare-exchange case, a GPU compare-exchange that did nothing would pass all of
  the GPU assertions. The twin assertion catches a no-op twin; the failure case (exact, at 7, on both sides) catches a
  compare-exchange that always swaps, but cannot tell a no-op GPU from a correct one. A GPU compare-exchange that does
  nothing is therefore not detected by these tests; that is accepted for the same reason the set is (KM-09). At the
  emission level, the unit test `atomic_compare_exchange_on_rw_u32_is_accepted` in `gust-macros` checks that the call
  lowers to `.compareExchange()`; the `atomics` Slang golden covers the `atomic_add` kernel only and does not guard the
  compare-exchange.

## 7. Known-mismatch ledger

The ledger lists the constructs where the GPU and plain Rust (which the CPU target follows) give different results,
or where the GPU's result is unspecified, and that no diagnostic can prevent because the operands are run-time
values. Differences like these are expected and acceptable (D39): they are documented here, not removed.

Each row is pinned by `crates/gust-wgpu/tests/mismatch.rs`, which runs every case on the GPU, as plain Rust and on the
CPU twin (the macro-emitted twin of the same ledger kernel, called through the typed `dispatch`, one case per dispatch);
an id guard in that file keeps this table and the test in step. The column "Rust (and CPU twin)" holds the plain-Rust
result, and the test asserts that the twin's outcome is accepted by that same expectation, in the overflow mode of the
test crate: the twin runs the shadow body compiled in that crate, so it panics or wraps exactly as the Rust column does.
The twin is compared with Rust and never with the GPU, which D39 allows to differ. Each row's twin outcome is therefore
pinned, including for the rows where the specification leaves the GPU open (KM-05 to KM-08, KM-11 to KM-15), where the
GPU value stays an unenforced observation. A kernel without storage parameters is covered by a separate test in the same
file. Labels are defined in section 2. No ledger row is **proven**: a row records a difference, and the proven label
needs the two targets to agree.

| Id | Case | Rust (and CPU twin) | GPU | Label |
| --- | --- | --- | --- | --- |
| KM-01 | `x / 0` for `u32` and `i32` | Panics "attempt to divide by zero" in every profile. | Returns the dividend: `7 / 0 == 7`, `u32::MAX / 0 == u32::MAX`, `-7 / 0 == -7` (WGSL section 8.8). | spec-allowed, measured |
| KM-02 | `x % 0` for `u32` and `i32` | Panics "attempt to calculate the remainder with a divisor of zero" in every profile. | Returns 0 (WGSL section 8.8). | spec-allowed, measured |
| KM-03 | `i32::MIN / -1` and `i32::MIN % -1` | Panic "attempt to divide with overflow" and "attempt to calculate the remainder with overflow" in every profile. | `MIN / -1 == i32::MIN` and `MIN % -1 == 0` (WGSL section 8.8). | spec-allowed, measured |
| KM-04 | Shift by a run-time amount outside 0..32 (`<<`, `>>` on `u32` and `i32`; run-time: Slang cannot fold it to a constant; a constant amount the macro sees is refused, GUST-E0335) | Checks on: panics "attempt to shift left with overflow" or "attempt to shift right with overflow". Checks off: the amount is masked to its low 5 bits. | The amount is masked to its low 5 bits (WGSL section 8.10): `1 << 32 == 1`, `1 << 33 == 2`, `1 << 64 == 1`, `0x8000_0000 >> 33 == 0x4000_0000`, `-8i32 >> 33 == -4`. | spec-allowed, measured |
| KM-05 | `f32 as i32` of a value outside the `i32` range, and of NaN | Saturates: `1.0e10 -> i32::MAX`, `-1.0e10 -> i32::MIN`, `NaN -> 0`, in every profile. | Finite values: the `i32` value closest to the truncated source that `f32` represents exactly (WGSL section 15.7.6), which differs from Rust at the top end: `1.0e10 -> 2147483520` and `2^31 -> 2147483520` (not `i32::MAX`), `-1.0e10 -> i32::MIN`. NaN: indeterminate; observed `i32::MIN`. Since the 2026.22.1 pin a constant operand that slangc folds gives other values (see the note under section 15.7.6 above: `1.0e20` gave 0 and `2147483648.0` gave `i32::MIN` in the spike probe), so this row describes run-time operands; neither route saturates like Rust. | spec-allowed (finite), unspecified (NaN), measured |
| KM-06 | `f32 as u32` of a negative, too large or NaN value | Saturates: negative and NaN give 0, `1.0e10` and `2^32` give `u32::MAX`, in every profile. | Finite values (WGSL section 15.7.6, as KM-05): negatives such as `-1.0`, `-3.99` and `-1.0e10` give 0; `1.0e10` and `2^32` give 4294967040 (`0xffffff00`), not `u32::MAX`. NaN: indeterminate; observed 0. Since the 2026.22.1 pin a constant operand that slangc folds gives other values (see the note under section 15.7.6 above: `-1.0` gave `0xffffffff` and `1.0e20` gave 0 in the spike probe), so this row describes run-time operands; neither route saturates like Rust. | spec-allowed (finite), unspecified (NaN), measured |
| KM-07 | NaN and infinity through arithmetic and comparison | IEEE 754: NaN propagates, `NaN != NaN` is true, ordered comparisons with NaN are false, `1.0 / 0.0` is `+inf`. | Unspecified (an operation that would produce NaN or infinity may give an indeterminate value; comparisons with NaN are not guaranteed to be unordered). Observed: NaN and infinity propagate and compare as in IEEE for every case except `NaN != NaN`, which is false. The sign and payload of a NaN are not preserved either: the GPU produced `0x7fffffff` in every case, Rust produces `0x7fc00000` or `0xffc00000`. Division by a divisor above 2^126 is also outside WGSL's division accuracy range: `3.0e38 / 3.0e38` gave 0 on the GPU, Rust gives 1. | unspecified, measured |
| KM-08 | Denormal (subnormal) `f32` operands and results | Kept: `1.0e-40 * 1.0` is `1.0e-40`, `1.0e-40 == 0.0` is false. | Unspecified (flushing to zero is allowed). Observed: operands and results flushed to zero (`1.0e-40 * 1.0`, `+ 0.0`, `* 2.0`, `/ 2.0` and `4.0e-38 / 4.0` give 0), and `1.0e-40 == 0.0` is true. | unspecified, measured |
| KM-09 | Contended `atomic_exchange` and `atomic_compare_exchange` (257 invocations, one cell), and the uncontended `atomic_compare_exchange` (one invocation) | Sequential, ascending invocation id: the exchange ends at 256; the compare-exchange from 999 to `id + 1` ends at 1. | Set-valued: the exchange ends at some id in 0 to 256, the compare-exchange at some value in 1 to 257, or at 999 (unchanged) because the weak compare-exchange may fail spuriously (WGSL section 17.8.5); the test accepts all of that set. The uncontended case (one invocation, `compare-exchange(cell, 999, id + 1)`) is set-valued too: the cell ends at 1 or stays 999 (WGSL section 17.8.5, D47), and the Rust and twin columns end at 1. On the 2026.23.1 pin (identical WGSL in the m15.pin2231 spike), as on 2026.22.1, 2026.22 and 2026.21 before it (131 of 131 golden WGSL entries identical, spike SL22; 189 of 190 on 2026.22.1, the one difference being `products`, spike SL221), the emitted WGSL retries after a spurious failure (a retry loop around `atomicCompareExchangeWeak`, Slang #13918, read from the text), so the spurious failure is not expected there; the contract stays weak because it covers other pins and targets, and the tests accept the same set. Observed on the 2026.20 pin (before #13918; not re-measured on 2026.21), over 32 dispatches per run, three runs: 1 to 10 distinct final values per run, and, in the contended cases, never the sequential result (the exchange ended between 1 and 251, the compare-exchange between 7 and 137). The uncontended case ended at 1, the sequential result, in every dispatch, in both overflow modes. | spec-allowed (the set), measured |
| KM-10 | Overflow of the plain operators `+`, `-`, `*` and unary `-` on `u32` and `i32`. The methods `wrapping_add`, `wrapping_sub`, `wrapping_mul` and `wrapping_neg` are the way to ask for the wrapped result (slice m7.w): they are `DOMAIN` controls in the ledger test, not part of this row | Checks on: panics ("attempt to add with overflow" and so on). Checks off: wraps modulo 2^32. The `wrapping_*` methods wrap in every profile. | Wraps modulo 2^32 (WGSL section 6.2.3): `u32::MAX + 1 == 0`, `i32::MAX + 1 == i32::MIN`, `0u32 - 1 == u32::MAX`, `-i32::MIN == i32::MIN`. The `wrapping_*` methods lower to the same plain operators (`wrapping_neg` is `0 - a`) and give these values. | spec-allowed, measured |
| KM-11 | Out-of-bounds index equal to the buffer length | Panics "index out of bounds" in every profile. | Unspecified (a dynamic error, WGSL section 6.5.7). Observed with index 4: a load from a 4-element buffer returned 0, and a store into a 4-element buffer was dropped (the buffer was unchanged); the store is measured alone, with a longer `source` so that the kernel's own load is in bounds, and the twin's store row panics at the store because its load is in bounds. | unspecified, measured |
| KM-12 | A texel address outside a texture: `load` or `store` at `(width, 0)` or `(0, height)` of a 4 x 2 `r32uint` storage texture (slice mx.t4) | Panics "index out of bounds" in every profile: the twin says "index out of bounds: the texel is (4, 0) but the texture is 4x2" (a coordinate past the width panics although the flat index exists), and a `Vec<Vec<u32>>` indexed the same way panics too. | Unspecified (WGSL `textureLoad` and `textureStore` with an out-of-range coordinate). Observed at both addresses: the load returned 0 and the store changed no texel. One format, one adapter. | unspecified, measured |
| KM-13 | Linear `sample` of a 3 x 2 `r32float` texture under clamp-to-edge, at (0.37, 0.61) and (0.93, 0.08) (slice mx.t4) | The formula of section 4 in `f32`, in its written order; the twin and plain Rust agree bit for bit (0x40753f7c, about 3.8319, at the first point; 0x40800000, 4.0, at the second). | Inside the error domain of section 4 (`linear_error_bound`), which the test enforces on every adapter; the value inside it is the hardware's. Observed: 0x40760000 (3.84375) at the first point, where the formula gives about 3.8319, and 0x40800000 (equal to the formula) at the second. Needs a device with `float32-filterable`; the test fails, it does not skip, on an adapter without it. | unspecified, measured |
| KM-14 | Nearest `sample` of a 4 x 1 `r32float` texture of 10, 20, 30, 40 under clamp-to-edge, within one ulp of a texel edge: u = 0.5 - 1 ulp, 0.5, 0.75 - 1 ulp and 0.25 + 1 ulp (slice mx.t4) | The texel `min(floor(u * 4), 3)`: 20, 30, 30 and 20 (a coordinate just below an edge reads the texel on its left). | A GPU may pick the neighbouring texel (D39). Observed: the formula's texel for all four probes (the 4-wide edges, with exact products). The 5-wide probes of `textures.rs` (edges at k/5, one ulp of u either side) picked a neighbour in 24 of 63 cases under clamp. The 1/128 texel band of that test is its tolerance, not a measurement; the direct probes found a neighbour only at 2^-20 texel and none from 2^-12 (section 4, *Nearest*). | unspecified, measured |
| KM-15 | 257 invocations (one per workgroup) each store their own id into one cell with a plain store, `cell[0] = id` (a place repeated within one dispatch, as in a scatter stage whose places collide; slice m14.s2sc) | Sequential, ascending invocation id: the cell ends at 256 (the twin of a module kernel and plain Rust; the twin of a scatter stage panics on the repeated place instead, section 5). | A race, so a dynamic error (section 5): the cell ends at some id that stored it, or the dispatch behaves as WGSL section 6.5.7 leaves open; the test records the observation and enforces no value (D39). Observed on the Radeon 890M (Vulkan): over 32 runs of the dispatch, 4 distinct final values, all between 224 and 239. Not measured on the RTX 5090 in this slice. | unspecified, measured |

Reading the table: the Rust column and every GPU value that the specification fixes (labelled spec-allowed) are
enforced, so the test fails when one changes and the row is edited in the same change. A value marked unspecified is
an observation: the test prints a NOTE when it changes and never fails (D39). Adding a construct to the ledger means
adding
its `KM-nn` row here and its case in `crates/gust-wgpu/tests/mismatch.rs`; the id guard fails if only one is done.

Two kinds of adapter run the ledger, told apart by `device_type`: hardware, and software (`Cpu`, Mesa lavapipe in the
`gpu-software` job). The kind never changes what is enforced: the spec-allowed GPU values, the Rust column, the twin
column and every `DOMAIN` control hold on both, and a deviation of one of them on lavapipe is a red test, never a second
observation. Only the observations of the unenforced rows (KM-07, KM-08, KM-11 to KM-15 and the NaN casts of KM-05 and
KM-06) are kept per kind. The exception inside them is KM-13, whose value must also lie inside the error domain of
section 4 on every adapter, so that bound is enforced like a `DOMAIN` control. The GPU column above is the hardware
observation (RTX 5090, NVIDIA 610.88, Vulkan), except KM-15, whose observation is the Radeon 890M's (AMD proprietary
driver 26.11.2, Vulkan). The software column is a separate pin, set only where lavapipe differs from it, and the test
prints a NOTE, with the driver, backend and `driver_info` of the adapter, when the running kind's
own pin changes. A row without a software pin (the hardware pin accepted m5.b0's value) is then compared only with the
hardware pin, the NOTE says "no software pin (the hardware pin accepted m5.b0's value)" for a difference from it, and
nothing fails. The software pins of the NaN rows record m5.b0's exact payload bits, so a lavapipe payload change prints
a NOTE, while the hardware pin accepts any NaN; neither ever fails, because the payload is not part of the contract.
Measured on lavapipe (llvmpipe, Mesa) the NaN payloads and the denormal and large-quotient rows differ from the
RTX 5090 (appendix A8 of [VALIDATION](development/VALIDATION.md) has the values). KM-09 keeps its set rule on both
kinds and gets no per-kind value: its observations vary between runs. KM-12 to KM-14 were measured on the RTX 5090
only (slice mx.t4); they have no software pin yet, so a lavapipe run compares them with the hardware pin and prints a
NOTE where they differ, and nothing fails except the KM-13 bound. KM-15 was measured on the Radeon 890M only. All of
these are unspecified, measured observations of one driver version each, not requirements, and the Rust and twin
columns are unchanged.

**Known driver defect (D168, D169), not a ledger row.** On the RTX 5090 with NVIDIA driver 610.88 through Vulkan,
a function-scope array has one or more elements read as 0 after an element at a dynamic index is loaded and
written back with a value the compiler can prove unchanged (`a[k] -= 0`, `a[k] ^= 0`, `a[k] <<= 0`, `a[k] &= !0`,
`a[k] = a[k]`, or an operand that folds to 0 through `%` or a call). Measured: arrays of length 3, 4, 5, 8, 16
and 17 whose elements all hold one value, and any array after an earlier dynamic store and a copy; length 2
never failed, and a zero read from buffer data never triggered it. Through D3D12 it depends on the HLSL compiler
and its flags. The generated Slang, WGSL and SPIR-V are correct and the AMD Radeon 890M computes Rust's values,
so GUST does not refuse or rewrite the form. Programs that write a real change are not affected. A stored array in
a struct field is affected the same way; arrays in storage buffers were not measured. The GPU test
`driver_sentinel` (m9.sen) runs three `#[gpu_module]` kernels shaped like the investigations' programs (the D168 kernels read
`v[0]` directly) and expects these wrong values on the RTX 5090 and Rust's elsewhere; if their results change on the
5090, it fails, the cue to re-measure before touching the difftest guard. With the `spirv-route` feature on and the
route taken (section 15), the defect did not reproduce on the RTX 5090: the sentinel reads the route of its kernels
and then expects Rust's values on every adapter, and a defect's values on the route are a new finding. The difftest
guard stays, because the WGSL route is the default.

**Known driver defect (m11.ld), not a ledger row.** On the RTX 5090 with NVIDIA driver 610.88 through Vulkan, a loop
with a constant bound (`for j in 0..255`) whose exit is a `break` on a float comparison misbehaves when the break is due
late. Measured with `s` halved each step: with `if s < thr { n = j + 1; break; }` a break due at iteration 129, 200 or
250 is taken at 128 instead (n = 128), while 100, 127 and 128 are right; with `if s == y { n = j + 1; break; }` a break
due at iteration 128 or later never ran (n keeps its start value; that the loop then ran all 255 iterations is inferred
from that), while 100 and 127 are right. The AMD Radeon 890M computes Rust's values in both forms from the same emitted
WGSL, and the CPU twin does too, so GUST does not refuse or rewrite the form (D39). Unlike D168 and D169, the
`spirv-route` feature does not avoid it: the same wrong values were measured with the route taken (the m11.ld sentinel
test below, run with the `spirv-route` feature on the RTX 5090, with the route of its kernels read as taken). That points at the
driver rather than at GUST's output (inferred; the emitted Slang, WGSL and SPIR-V of these kernels were not inspected).
During m11.fm a probe run on the RTX 5090 (WGSL kernels) measured other forms of the loop right: an integer-compare exit, a
done flag (`if !done { ..; if s == y { done = true; } }`) and a bound read per invocation. The GPU tests in
`loop_exits` (m11.loops) run these forms on the sentinel's inputs: the `<` exit and the `==` exit each behind a done
flag, the `<` break with its bound read per invocation, and a constant-bound loop whose `break` compares an integer
counter (no float in the loop). Each expects Rust's values on every adapter and on either route, and each gave them
in the pairs that ran: the WGSL route on the Radeon 890M and on the RTX 5090, and the SPIR-V route (`spirv-route`
feature) on the RTX 5090 (m11.loops), and, added by m11.r5fix, the SPIR-V route on the Radeon 890M (the test now fails
under the feature when the route is not taken, and it gave Rust's values there). The workaround for
users is a done flag, or an integer exit where the exit iteration can be counted in integers. GUST's own helper `__gust_fmod` uses the flag form
since m11.fm. The GPU test `the_nvidia_float_break_loop_defect_is_still_there_or_absent_elsewhere` in `driver_sentinel`
(m11.ld) runs one `<` kernel and one `==` kernel with start values built from bits, and expects the wrong values
above on an adapter whose name contains "RTX 5090" (case-sensitive) through Vulkan, on either route (a failure names
the route). On any other NVIDIA adapter, or that card through another backend, it accepts Rust's values or the
defect's values and prints a note to record the result; on a non-NVIDIA adapter it expects Rust's values (the defect's
values there are a new finding), and a result that is neither fails everywhere. If the 5090's values change, it fails,
the cue to re-measure. Observed on driver 610.88 only; the cause (a trip-count or
unroll fault in the driver) is inferred, not seen.

**Known validation-layer message (VUID 10684), not a ledger row.** Under the Khronos Vulkan validation layer, modules that
naga compiled to SPIR-V report `VUID-StandaloneSpirv-None-10684` ("invalid explicit layout decorations"). It appears for
`Workgroup` arrays at every SPIR-V version, and for `Function` and `Private` structs and arrays from SPIR-V 1.5 on;
wgpu-hal requests SPIR-V 1.6 on Vulkan 1.3 and later devices. The cause is naga 30.0.1's SPIR-V backend, which decorates every array
and struct member with `ArrayStride` and `Offset` whatever the storage class of the variable that uses the type (upstream
gfx-rs/wgpu issue 7696; fixes are open and not merged). GUST's generated WGSL is legal and the slangc SPIR-V route is not the
cause: the SPIR-V that slangc produced for the bench kernels and for the `gust-algo` kernels that were checked (a sample
compiled from the golden fixtures, not every variant) passed `spirv-val`. No result is affected: the
bench cells that ran with the layer on (the W5 and W7 hand and GUST cells among them) passed their checks, and the message is the
only symptom. This is a documented limitation and not something GUST works around (workgroup memory cannot be avoided in
generated WGSL; avoiding struct copies would distort the benchmarks). The cells that ran with the layer on passed their
checks; that the decorations are harmless on the RTX 5090 and the Radeon 890M is an inference (the layouts are hints on memory
the driver lays out itself, and the strides equal the natural sizes), not a proof, and no other driver was tested. Re-run the
validation layer after a wgpu bump that includes the naga fix.

## 8. What is proven

A statement here has the **proven** label of section 2: one test asserts the same result on the GPU, on the CPU twin
and against an independent host reference, on the inputs the test uses, and the result lies inside the set that the
WGSL specification allows. It is a statement about those inputs and operations inside the defined domain (section 3),
not a general theorem. The twin half is `cfg(test)` code of the test crate (slice m3.d); the GPU half ran on the
adapter in section 1, except the old value of `atomic_add` (`fetch.rs`, `m11.fetch`), whose GPU half ran on the AMD
Radeon 890M only.

- **Integer, `bool` and control-flow results of the fixture kernels**, with element counts 1, 63, 64, 65 and 257:
  `semantics` (`translated_semantics_execute_on_gpu`: integers and the float branches on small exactly representable
  values), `numeric` (signed and unsigned division and remainder with non-zero divisors, the in-range `f32 as i32`
  cast, struct construction), `option`, `result` (the `ok` and `err` input sets), `loops` and `struct_assignment`.
- **Atomics** (`atomics.rs`): the contended `atomic_add` sum, the contended `atomic_min` and `atomic_max`, the failing
  compare-exchange, and signed `atomic_add` and `atomic_exchange`. Not proven: the succeeding compare-exchange (single
  and signed), because a weak compare-exchange may fail spuriously on the GPU (section 6), and the contended
  exchange and compare-exchange, where the targets are allowed to differ (KM-09). The old value of `atomic_add`
  (`fetch.rs`, `m11.fetch`): a scatter of items to cells by the slot that the old value gives (one invocation per
  workgroup and a 64-wide workgroup with a bounds check, which exercises wave-aggregated atomics), a signed ticket cell,
  and a `u32` ticket cell that wraps past 2^32, compared as sets on the GPU (Radeon 890M only) and on the twin. The old
  value of `atomic_exchange` (`fetch.rs`, `m14.xchg`): one contended `u32` cell in 64-wide workgroups and one signed cell
  (the old values and the final value are a permutation of the initial value and the stores), and a keyed list push
  (`head`, `next`) whose host walk reaches every writer of each key once and ends at 0.
- **The wrapping methods** (slice m7.w): `wrapping_add`, `wrapping_sub`, `wrapping_mul` and `wrapping_neg` on `u32` and
  `i32`, asserted equal on the GPU, on the twin, in plain Rust's own `wrapping_*` and against exact `i128` arithmetic
  reduced modulo 2^32, over every operation on every pair of seven edge values per type, including `u32::MAX`,
  `i32::MIN`, `i32::MAX`, 0 and -1 (`wrapping_edge_grid`, run at the end of the ledger test in `mismatch.rs`), in
  both overflow modes: the dev run of that test and `cargo xtask check-ledger` (the release ledger, checks off); and
  the helpers `scramble` and `step` of the
  `numeric` fixture (hash and congruential step, whose products overflow for most elements). Wrapping modulo 2^32 is
  the WGSL result (section 6.2.3), so the set the specification allows contains the pinned value.
- **Exact example kernels** (m3.c to m3.e2), each asserted equal on the GPU, on the twin and against a host reference:
  `vector-add` `add` on inputs whose sums are exact in `f32` (`twin_matches_reference_and_gpu`, counts 4, 65 and
  200); `atomic-counter` `increment`, a contended `atomic_add` of 1 whose sum does not depend on the order
  (`twin_matches_reference_and_gpu`, 1, 64, 257 and 1000 invocations); `particle-step` `scalar_order`, `field_order`
  (sums of multiples of 1/16, exact in `f32`) and `snapshot`, whose GPU output buffers are seeded with zeroed
  particles so that a kernel that wrote nothing or copied part of a struct would fail
  (`twin_matches_reference_and_gpu_for_the_exact_kernels`, counts 1, 63, 64, 65 and 257); `component-pool`
  `prepare_dispatch` (integer-only: the active count and the three indirect arguments equal on the GPU, on the twin
  and against a host formula over ten frames that clamp to the budget and to the live count,
  `twin_matches_reference_and_gpu_within_the_derived_bounds`; the clamp to the allocation has a twin-versus-host test
  only, `twin_frames_match_host_reference`). These statements are kernel level: the graph and the indirect launch
  that consume the arguments are GPU-only.
- **Scalar coretests** (`tests/fixtures/coretests.rs`, slice m5.d1): the scalar integer, `bool` and float cases
  transcribed from the Rust core tests, one per row in `docs/development/CORETESTS.md`, which also holds the pin, the
  exclusions and the acceptance of each row. Slice m5.d2 runs the same kernels on the GPU
  (`crates/gust-wgpu/tests/coretests.rs`, part of `check-feature gpu-semantics`): all 84 cases equal their literal on
  the CPU twin and on the GPU, on the RTX 5090 and on Mesa lavapipe (llvmpipe). A row is a statement of this section
  under the acceptance that page gives: exact integers, the 2.5 ULP set of float `/`, and the two-neighbour set of
  `i32 as f32` beyond +/-2^24.

The M7 entries that follow each name their label and tier, because not all of them meet the definition above: a kernel
with workgroup memory has no twin (GUST-E0717), and the parallel CPU map is not a GPU statement at all. Every Gpu entry
ran on the NVIDIA GeForce RTX 5090 (Vulkan) named in the STATUS record of its slice; no entry here claims another
adapter. In the `par_for!` and gust-algo entries the GPU and the twin are two tests of one case
function (or one scenario set), each against the reference, in one cargo call, not one test that asserts all three; the
coretests entry above has the same shape.

- **The element-wise map** (m7.a1, D99; `crates/gust-wgpu/tests/map.rs`; Gpu). Label: **proven** on the inputs used. The
  GPU, the CPU twin (`map_on` over `CpuDevice`) and an independent host reference agree for `saxpy` at 0, 1, 2, 255,
  256, 257, 1000 and 65537 elements (`saxpy_on_every_size_matches_the_host_and_the_cpu_twin`), for a broadcast in each
  argument position (`a_broadcast_is_read_at_index_zero_in_any_position`), for `bool` arguments and results
  (`bool_arguments_and_results_are_bool_vectors`), for `i32` branches (`signed_integers_and_branches`) and for `Vec2`
  elements (`vector_elements`). The float inputs are small integer-valued numbers, so every comparison is exact; the
  tests say nothing about float rounding. Elements above `CEILING`
  (`more_elements_than_one_round_takes_a_second_round`) and resident chains are GPU against a host reference, without a
  twin comparison. `MixedDevices` is an error assertion (`resident_arguments_of_two_devices_are_mixed_devices`), not a
  comparison with a reference. Tuple results (m14.mapmo1) are **proven** on the inputs used, on the RTX 5090: the GPU,
  the CPU twin and a host reference agree exactly for a `(u32, f32, bool)` result at 0, 1, 2, 255, 256, 257, 1000 and
  65537 elements and with a broadcast (`a_tuple_of_three_types_matches_the_host_and_the_cpu_twin_on_every_size`), for
  `(S, f32, bool)` from a struct and a broadcast scalar inside a `#[gpu_module]` module
  (`a_tuple_of_a_struct_a_scalar_and_a_bool_from_a_module_function`); `map_gpu` returns resident vectors that feed
  the next maps, GPU against a host reference (`map_gpu_of_a_tuple_returns_resident_vectors_that_feed_the_next_map`);
  the async calls return the same tuple and the descriptor lists one output per element
  (`the_async_calls_return_the_tuple_and_the_descriptor_has_every_output`). The `cpu` profile runs three tuple maps
  against host references in `tests/cpu-target` (`check-cpu-target`): `divmod` (with a `bool` element and a broadcast
  argument), `records::bump_flag` (a struct, a `bool` and a scalar element, with a broadcast argument) and `both_pair`
  (the panic case). They run at 0, 1, 1000 and `MANY` elements with `GUST_CPU_THREADS` forced to 1, 3 and 4, the panic
  of the lowest index is checked with two panics in different chunks, and a bad setting is an `InvalidThreads` `Err`,
  also for an empty call. The Radeon 890M half and the browser run of a tuple `map_async` are owed.
- **Multi-dimensional dispatch and the 2^32 rule** (m7.d, D102; `crates/gust-wgpu/tests/grid.rs`; Gpu). Label:
  **proven** for the cells, and for the zero extents.
  `cells_match_the_host_reference_on_the_gpu_and_on_the_twin` (ten two-dimensional extents, on and off the 16 x 16
  workgroup on one or both axes), `a_three_dimensional_extent_runs_on_the_gpu_and_on_the_twin` (six extents) and
  `a_zero_dimension_is_ok_and_dispatches_nothing_on_both_backends` assert the GPU, the twin and a host reference.
  `local_and_group_ids_are_exact_in_two_dimensions` is the GPU against the identity `id = group * 16 +
  local` (**measured**; no twin).
  - The cap has its own labels. The accept and reject decisions at 2^32 rounded invocations and one past are
    **proven** on both backends (`the_invocation_cap_is_the_same_on_the_gpu_and_the_twin_at_its_boundary` and
    `the_invocation_cap_counts_all_three_axes`: the same decisions and the same `DeviceLimit` numbers); the twin's
    decision comes from `gust::cpu::validate`, because a twin run of 2^32 invocations takes days. The execution of the
    accepted launches is **measured**, GPU only (65536 x 65536, 65536 x 65535 and, in three dimensions,
    2048 x 2048 x 1024; in the last only invocation 0 writes a cell, so it shows acceptance and not that every
    invocation ran). On a software adapter (`device_type: Cpu`) the 2^32 dispatch is not run and the test says so; the
    accept decision is still asserted. The public CI job `gpu-software` (Mesa lavapipe) is that adapter, so the
    accepted 2^32 launches ran only on the RTX 5090.
  - The 2^28 x 1 extent is accepted by the twin and, since m11.g4b, by the GPU, which splits it (257 pieces) and
    reaches the last cell (`the_per_dimension_workgroup_limit_is_no_longer_the_gpus_alone_and_the_cap_is_both`;
    measured, not run on a software adapter). The split launches of `crates/gust-wgpu/tests/split.rs` (20 x 20 x 20 at a
    limit of 4 on every axis and all three at once, a real size past 65535 workgroups at workgroups of 64 and 256) are
    **measured** on the AMD Radeon 890M and the NVIDIA RTX 5090: every invocation counted once, with the ids of an unsplit
    launch, equal to the host and to the twin.
- **`par_for!`** (m7.p, D103; `crates/gust-wgpu/tests/par_for.rs`; Gpu). Label: **proven** on the inputs used. One set
  of scenarios, written once and instantiated for the GPU (`gpu::`) and the twin (`twin::`), asserts each against a
  host reference: one-, two- and three-dimensional loops with extents off the workgroup, `workgroup_size` overrides, a
  guard on each axis, scalars of every kind, a zero extent, an extent past the cap and an extent past `u32`. The
  default device (`without_on_the_default_device_runs_the_loop`) and resident `GpuVec` bindings
  (`resident_bindings_are_bound_where_they_are`) are tested once, against a host reference, without a twin comparison.
  The float inputs are small integers, so the comparison is exact. The tests
  `a_workgroup_taller_than_the_loop_runs_each_element_once` and
  `a_workgroup_deeper_than_the_loop_runs_each_cell_once` catch a guard that names too few axes on the twin only: on the
  GPU every racing write stores the same value (STATUS m7.p). `tests/cpu-target` adds a one- and a two-dimensional loop
  under `GUST_PROFILE=cpu` (Cpu).
- **The workgroup block reduce and the derived ids** (m7.g1, D100, D101; `crates/gust-wgpu/tests/workgroup.rs`; Gpu).
  Label: **measured**, not proven, because a kernel with `Workgroup` memory or a barrier has no twin.
  `block_reduce_matches_the_host_sum` compares the 256-wide block reduce bit for bit with a host sum in `u64` at 1, 255,
  256, 257 and 65537 elements; the inputs are whole numbers whose partial sums stay below 2^24, so every addition order
  is exact and the test needs no rounding bound.
  `local_and_group_ids_are_the_dispatch_id_modulo_and_over_the_group_size` checks `id % 256` and `id / 256` for six
  counts. The kernel that uses only the ids keeps its twin, and
  `the_kernel_with_ids_only_keeps_its_cpu_twin_and_agrees_with_the_gpu` compares twin and GPU at 700 elements. The
  barrier itself is checked in the SPIR-V and the WGSL
  (`the_barrier_is_an_op_control_barrier_in_the_spirv_and_a_workgroup_barrier_in_the_wgsl`), which is compilation
  evidence and not execution evidence.
- **Subgroup operations** (m8.s, D140; `crates/gust-wgpu/tests/subgroup.rs`, `tests/fixtures/subgroup.rs`; Gpu under
  `dev` and under `dev+subgroups`). Label: **measured**, not proven, because a subgroup body has no twin. Under
  `dev+subgroups` (`cargo xtask test --suite Gpu --profile dev+subgroups --test subgroup`) the `_subgroups` bodies run
  on the RTX 5090 (subgroup size 32, Vulkan): `lanes_u32`, `lanes_i32`, `lanes_f32` and `votes` write every result word
  of every invocation beside the subgroup size and lane they ran with, and the tests compare the words with a host model
  rebuilt from those two (sum, product, minimum, maximum, the three bitwise reductions, both exclusive and both
  inclusive scans, the first lane, a literal-lane broadcast, a broadcast of a computed lane, a shuffle by a neighbour
  and by a computed lane, `all`, `any`, the four ballot words, `count`, `elect`, size and lane) at 256 and at 300
  elements (the last workgroup ragged, its padded invocations holding 0 and taking part). `partial_sums` and `count_if`
  keep the sum of their output in both builds. Under `dev` the same file judges the portable bodies, which write zeros,
  copies or flags. The CPU twin and the `cpu` target run the portable bodies of `partial_sums` and `count_if`
  (`tests/cpu-target/kernels/src/variant.rs`, three launches each). The Slang of the twelve bodies is pinned by
  `tests/fixtures/subgroup.slang`, their SPIR-V validates with `spirv-val`, and the fix-up is tested on the WGSL slangc
  writes for them. **Ran on**: the RTX 5090 (subgroup size 32) and lavapipe (the CI `dev+subgroups` step, subgroup
  size 8); the run record (adapters, CI runs, probe cells) is appendix A6 of
  [VALIDATION](development/VALIDATION.md). The forms beyond S3's cells (`i32` and `f32` `broadcast_first`,
  `broadcast` and `shuffle`, and `shuffle` with a computed lane) are **not run on the Radeon 890M**. **Not run**:
  subgroup sizes other than 8 and 32 in these tests, and workgroup sizes other than 64.
- **gust-algo, integers** (m7.r1 to m7.r4; `crates/gust-algo/src/tests/gpu.rs`, `twin.rs` and `common.rs`; Gpu, with
  the twin tests in the same cargo call). Reduce `sum`, `min` and `max` of `u32` and `i32`, `sum_wrapping`, the `u32`
  scans, and compaction (`count`, `indices`, the gathers) are exact against an independent reference (an `i128` sum,
  `Iterator::min` and `max`, a sequential scan), at the boundaries of the schedules (the length lists
  in the test files) and at the deepest schedules. The sums and scans are exact only while no
  partial sum or prefix overflows (the domain, SEMANTICS section 3); `sum_wrapping` and the scan wrap modulo 2^32 past
  it. The labels differ by variant, because the public functions run v1 (`variant::shipped`) and the twins are v0.
  - Reduce and scan, v0: **proven**. The twin tests (`twin_integer_sums_min_and_max_are_exact_at_every_boundary`,
    `twin_wrapping_sums_are_defined_modulo_2_32_for_every_input`, `twin_scans_are_exact_at_every_boundary`) and the
    GPU tests pinned to v0 (`gpu_v0_integer_sums_min_and_max_are_exact_at_every_boundary`,
    `gpu_v0_wrapping_sums_are_defined_modulo_2_32_for_every_input`, `gpu_v0_scans_are_exact_at_every_boundary`) run the
    same case functions, each against the reference and never against each other.
  - Reduce and scan, v1: **measured**, because its kernels carry `cpu = "unsupported"`
    (`gpu_v1_integer_sums_min_and_max_are_exact_at_every_boundary`, `gpu_v1_scans_are_exact_at_every_boundary`,
    `gpu_v1_wrapping_sums_are_defined_modulo_2_32_for_every_input`). The wrap past the domain is pinned once on the
    public functions, so on v1 (`gpu_integer_sums_past_the_domain_wrap`, `gpu_scans_past_the_domain_wrap`).
  - Compaction `count` and `indices`: **measured**. They run the public sum and scan, so the GPU test
    (`gpu_compaction_is_exact_at_every_boundary`, and `gpu_runs_the_deepest_compaction`) is v1 against the reference;
    the twin (`twin_compaction_is_exact_at_every_boundary`) runs the v0 chain against the same reference. No GPU test
    runs a v0 compaction.
  - The gathers (`gather_u32`, `gather_i32`, `gather_f32`): **proven** on those inputs. They are one kernel on both
    backends, and the twin and the GPU each compare them with the independent `reference_gather`
    (`twin_a_gather_guards_the_index_bound_and_the_count`, `gpu_a_gather_guards_the_index_bound_and_the_count` and the
    gathers inside the compaction tests).

  Where the GPU runs these: `cargo xtask test --suite Gpu` and `verify --mode gpu` run
  `cargo test --locked -p gust-algo` as a step of their own, which requires every `gpu::` test by name
  (`ALGO_GPU_TESTS` in `xtask/src/verify.rs`); the Unit suite does not run the crate.
- **gust-algo, float sums** (the same files; Gpu, with the twin tests in the same cargo call). Label: **measured
  against a derived bound**, not proven. The distance of an `f32` sum from an independent `f64` accumulation stays
  within `gamma_K * S` for the per-addition error `c` of the target (2^-24 on the twin, 2^-23 on the GPU) plus the
  `f64` reference's own error, where `K` is the longest chain of additions of the schedule that ran and `S` is the sum
  of the absolute inputs (`crates/gust-algo/src/bound.rs`, derived from the per-operation bounds of section 4). Each
  variant is held to its own bound: `gpu_v0_float_sums_are_within_the_per_level_bound` to v0's
  (`bound::f32_sum_bound`), and `gpu_v1_float_sums_are_within_the_per_level_bound` and
  `gpu_v1_float_sum_of_the_tie_ladder_is_within_the_bound` to v1's (`bound::f32_sum_bound_v1`). The tests of the public
  functions (`gpu_float_sums_are_within_the_per_level_bound` and `gpu_float_sum_of_the_tie_ladder_is_within_the_bound`)
  run the shipped variant, v1, against v0's bound (the larger one at these sizes), as the crate documents for a caller
  who cannot tell which variant ran. `min` and `max` of floats are exact (`gpu_float_min_and_max_are_exact`, with a v0
  and a v1 form). The bound holds for finite inputs, normal or zero, and says nothing about the relative error of a
  sum of mixed signs; v0 and v1 sums need not be bit-equal to each other or across adapters (STATUS m7.r4).
- **The parallel CPU map** (m7.c, D119; `crates/gust/tests/parallel.rs`, and `tests/cpu-target` through
  `cargo xtask check-cpu-target`; Cpu). Not a GPU statement and not compared with one. Label: none of section 2's;
  these are tests that need no adapter, for the runner's promises. No step of the Unit suite runs
  `crates/gust/tests/parallel.rs`: `cargo xtask check-feature map` and the workspace test do (`cargo xtask
  check-workspace`, `verify --mode smoke` and `verify --mode full`, so `check-full`). The unit tests inside
  `cpu/parallel.rs` run in `check-feature map`, `verify --mode fast` and the Slangc suite (`cargo test -p gust-compute
  --lib`), and the Cpu half runs in the Cpu suite.
  `every_thread_count_gives_the_bits_of_one_thread` runs a chain of dependent `f32` operations over twelve lengths
  from 0 to 1 000 003, around `ELEMENTS_PER_THREAD`, and compares the bits of 1, 2, 3, 4, 7 and the machine's threads
  with those of one thread. The panic of the lowest failing index comes out with its own payload and nothing is returned
  (`panics_at_777_and_9_report_9_for_every_thread_count_with_no_output`,
  `the_payload_is_the_one_of_the_lowest_index_unchanged`), and `GUST_CPU_THREADS` is a positive integer or an error
  (`gust_cpu_threads_is_a_positive_integer_or_an_error`). The Cpu half is `tests/cpu-target/kernels/src/map_case.rs`: a
  `scale_add` map and an `is_multiple` map over 4 * 2^18 + 7 elements equal host references, a `both` map reports the
  lower of two panics (placed in different chunks when the machine has three threads or more) and a clean call after
  the panic is correct. The number of chunks depends on the machine's parallelism, and the case does not assert how
  many it used.

Everything else on this page stays **spec-allowed**, **unspecified**, **measured** or **planned**. The floats of
section 4 remain derived and measured on the examples listed under "Derived kernels" (polynomial, signal-pipeline,
particle-step, typed-pipeline, staged-graph, component-pool) and on the gust-algo float sums above only. Those bounds
are spec-allowed arithmetic checked by one GPU run, not a proof of the GPU's rounding; the floats are not **proven**.

## 9. `match` on an enum or an integer (M9, D157)

### Accepted

A `match` is a Slang `switch`. This section states what is accepted, what each form lowers to, the order of evaluation,
and what is refused on purpose.

**Two forms.** The statement form (`match e { 0 => { .. } 1 | 2 => { .. } _ => { .. } }`) has a block for each arm. The
value form is accepted in one place only, the initializer of a `let`:
`let x: T = match e { 0 => 1u32, _ => { let t = e + 1u32; t * 2u32 } };`. An arm is an expression, or a block that ends
in an expression or in a `return`, or a nested value `match`; the result may be a struct. **Untyped (m13.matchu).**
The `let` may leave out the type when an arm shows it, by the rule of an untyped value `if` (section 18): the first arm
whose tail shows a type gives it (a suffixed integer or `f32` literal, a `bool`, a comparison, an `as` cast, a vector
constructor), a block arm by its tail, a nested value `match` by its own arms (a value `if` as an arm is
`GUST-E0811`, typed or not), through operators only when both
sides agree or one is a vector; an arm that ends in `return` shows nothing (an arm that ends in `break` or `continue`
is refused, section 18). The result is a
`bool`, `i32`, `u32`, `f32` or a vector; a struct result, whose literal shows no type by this rule, needs the typed
form. When no arm shows a type (`let x = match e { 0 => 1, _ => 2 };`, a call in each arm, a struct literal) the `let`
is `GUST-E0419`: write `let x: T = match e { .. };`. The lowering is the typed one. A `match` that gives a value in any
other position is `GUST-E0419`: an argument, an operand, the value of an assignment, a
`return`, a bound, a condition, and the tail of a function with a result type
(`fn f(v: u32) -> u32 { match v { 0 => 1u32, _ => 2u32 } }`; write `let r: u32 = match v { .. }; r`). A tail `match`
whose arms `return`, or whose arms are unit blocks, is the statement form and stays accepted.

### Lowering

**Lowering.** The value form becomes `T x;` followed by a `switch` whose arms assign `x` and `break`. With no `_` the
last arm is the `default`, so every path assigns `x` (an enum is closed; an integer `match` must end in `_`, because no
list of 32-bit literals is exhaustive). When the `match` names the let's own name, the arms assign a temporary
`__gust_match_<n>_<k>` that `x` takes after the `switch`.

### Differences from Rust and the CPU twin

**Order of evaluation** (measured on Slang 2026.21, WGSL and SPIR-V, and re-run on the pinned 2026.22 by the GPU test,
m9.p; the GPU test `m9_match_value` runs the cases against hand-written values). The scrutinee is read once, before the
arms. The operands of an arm are evaluated left to right as in Rust: `match c.n { 5 => c.n + c.tick(), .. }` reads `c.n`
before `tick` runs, `c.tick() + c.n` after it, two calls in one arm run in order, and a struct-literal arm assigns its
fields in the order written. A `&mut self` method called in the scrutinee and again in an arm runs once in each place,
in that order, and only the arm taken runs its call. Nothing is refused for order; the place of an assignment inside an
arm keeps `GUST-E0421`.

**Edge cases.** The integer arithmetic inside an arm has the wrapping contract of section 3 (D39). Tests:
`crates/gust-wgpu/tests/m9_match_value.rs` (GPU and CPU twin at 1, 63, 64, 65 and 257 invocations) and the macro tests
of the value form in `crates/gust-macros/src/tests/enums.rs` and `subgroup.rs`.

### Refused, with codes

**Shadowing.** The temporary keeps the `match` from reading the new local, but a `let` that shadows a name of the same
Slang scope is not supported for any `let`: slangc refuses the second declaration (E30200, "conflicting declaration"),
and the macro has no GUST code for it. The value form does not change that. Put the shadowing `let` in a block of its
own (`if cond { let k: u32 = match k { .. }; .. }`), as the `match_value` fixture does.

**Patterns.** An integer `match` takes literals of `u32` or `i32` (`0`, `1 | 2`, `3u32`, `-1i32`, `3000000000` on a
`u32`), each value once, and a final `_`. Ranges, bindings, constants (`u32::MAX`), a `bool`, float or character
literal, another integer type, and a guard are refused (`GUST-E0521`, `GUST-E0418`). An enum `match` takes `E::A` of an
enum of the module and does not mix with literals.

**Uniformity (D154).** An arm runs for some invocations only. A barrier in an arm is `GUST-E0414`, a subgroup operation
in an arm is `GUST-E0747` (without `requires(subgroups)` `GUST-E0745`), and one reached through a helper is refused at
the helper like any helper that holds one. A subgroup operation in the scrutinee is also `GUST-E0747`, although every
invocation evaluates the scrutinee: a `match` is not an approved position for an operation. This is a deliberate
over-refusal; bind the result to a local first (`let s = subgroup_add(v);` then `match s { .. }`).

## 10. Tuples (M9, D158)

### Accepted

A tuple is a value of the invocation: two to eight elements, each a scalar, a vector, a matrix, a struct or an enum of
the module, or a tuple. It is accepted as a local, a parameter, the result of a helper or a method, and an argument of
a helper or a method (`&self` and `&mut self`). It is never stored: a struct field, a buffer, a uniform and workgroup
memory refuse it (`GUST-E0212`). An element is a value type: a buffer, uniform, workgroup array, texture, sampler or
invocation id type as an element (in a type or a parameter) is `GUST-E0212` too, because a helper takes values only
(D154) and a tuple would carry the resource in. In a tuple literal, a buffer, uniform, texture or sampler parameter is
refused the same way; a workgroup array parameter (`(scratch, 0u32)`) and the invocation id (`(id, 1u32)`) are not yet
(review m9.t re-check R1): the first copies the array into the tuple, the second is a `UVec3` value, and neither gives
a wrong value.

**Forms.** A literal `(a, b)`; the type `(u32, f32)`; the element `t.0` (and `t.1.0` on a tuple of tuples), also as a
place (`t.0 = e;`, `t.1 += e;`) and on a call result (`f().1`); the destructuring `let (x, y) = f(..);` and
`let (x, y): (u32, f32) = f(..);`, with plain names only (`mut` is allowed). Unsuffixed integer literals in a literal
are `GUST-E0326`, as in a `let` (Slang would type them `int`).

### Lowering

**Lowering.** `(A, B)` is `Tuple<A, B>`, `(a, b)` is `makeTuple(a, b)` and `t.0` is `t._0` (spike M9.s0, P3: Slang
infers the types, so the macro needs none). A destructuring is one temporary, then one local per element:
`var __gust_tuple_<n> = f(..); var x = __gust_tuple_<n>._0; var y = __gust_tuple_<n>._1;`; with an annotation the
temporary and the locals carry the types.

### Differences from Rust and the CPU twin

**Order of evaluation** (measured on Slang 2026.21, WGSL and SPIR-V, and re-run on the pinned 2026.22 by the GPU test,
m9.p; the GPU test `m9_tuples` runs the cases against hand-written values). The elements of a literal run left to right,
each completely before the next, and a struct element is copied at its place in the order: `(c.n, c.tick())` reads `c.n`
before `tick` runs, `(c.tick(), c.n)` after it, `(c, c.tick())` copies `c` before the call and `(c.tick(), c)` after it.
A destructuring of a literal of two calls runs them in order, a tuple argument built from calls runs its elements in
order before the method, and `c.pair().1 + c.tick()` and `c.tick() + c.pair().1` give Rust's values. An element place
against a `&mut self` call runs the value first, as Rust does for a primitive place: `t.0 += g.tick()`,
`t.1 = t.0 + g.tick()`, `t.0.n += t.0.tick()`, `t.0.n /= t.0.tick()` and `c.n + c.tick_pair().1` are run on the GPU and
the twin against hand-written values. Nothing is refused for order.

**Known limitation.** An enum bound by an unannotated destructuring is not tracked by name as an enum, so the cast check
(`GUST-E0122`) does not see `m as u32`; a `match m { Mode::Low => .. }` still works (the macro takes the enum the first
arm names), and `GUST-E0211` is type-based. No accepted program computes a wrong value: the cast of a `repr(u32)` enum
has the bits of Rust's `as`. Annotating the `let` (`let (m, w): (Mode, u32) = f();`) restores the check.

**Edge cases.** The arithmetic inside an element has the wrapping contract of section 3 (D39). Tests:
`crates/gust-wgpu/tests/m9_tuples.rs` (GPU and CPU twin at 1, 63, 64, 65 and 257 invocations) and the macro tests in
`crates/gust-macros/src/tests/tuples.rs`.

### Refused, with codes

**Refused on purpose.** A tuple in a struct field, a buffer, a uniform or workgroup memory (`GUST-E0212`). More than
eight elements, one element, an element that is an array, a reference, an `Option` or a `Result`, `Some((..))`,
`Ok((..))` and `Err((..))`, a comparison of a tuple the macro can see (`==`, `!=` and the orderings: a scope choice of
this slice, not a limit of Slang), and `.8` on a tuple (`GUST-E0213`). A tuple struct (`GUST-E0104`). A nested pattern,
`_` and `..` in a destructuring (`GUST-E0319`). A tuple as a `match` scrutinee (`GUST-E0515`: there are no tuple
patterns). The macro sees no types: a comparison of a tuple behind a name it cannot follow (a tuple from an indexed
element, say) is not caught by the macro; slangc either compiles it with Rust's meaning or refuses it (a struct
element). Review m9.t measured slangc 2026.21: it lowers `==`, `!=` and `<`, `<=`, `>`, `>=` on a `Tuple`
lexicographically with Rust's `PartialEq` and `PartialOrd` semantics, NaN included (`<=` gives `a0 <= b0` when the first
elements differ or are unordered, else `a1 <= b1`); only a struct element fails (E39999). That is the basis for
admitting tuple comparisons in a later slice, with GPU cases. A helper or method whose name is also a method name the
macro knows (`len`, `min`) and that returns a tuple can make `input.len() == n` an `GUST-E0213` by name (it
over-refuses, never misses).

**Uniformity (D154).** A barrier inside an element is `GUST-E0327` (a barrier is a statement of its own) and a subgroup
operation inside an element is `GUST-E0747` (a tuple literal is not an approved position for an operation); bind the
result to a local first.

## 11. Arrays as values (M9, D159)

### Accepted

A fixed-size array `[T; N]` is a value of the invocation: `N` is an integer literal above zero (`GUST-E0216`) and `T` is
a scalar, a vector, a matrix, or a struct or enum of the module (an enum element is accepted and runs; the GPU test
`m9_arrays` has `[Mode; 2]`). It is accepted as a typed local, a parameter, the result of a helper or a method and an
argument of either. It copies on assignment and when passed, as Rust does for `Copy` elements (`bump_all` changes its
own copy). An array local needs its annotation (`let a: [u32; 4] = ..;`): `let a = [1u32, 2u32];` is `GUST-E0811`,
because slangc cannot infer the array type of an initializer list.

**Forms.** A literal `[a, b, c]` and a repeat `[e; N]`; indexing `a[i as usize]` and `a[2]`; `a[i] = e;`, `a[i] += e;`,
`a[i].f = e;` and `a[i].m()`; `a.len()`, which is the constant `N`. A literal is accepted as the initializer of a typed
`let`, the right side of an assignment, a returned or tail value and an argument; a repeat as the whole initializer of a
typed `let`, the whole right side of an assignment statement, or a returned or tail value (anywhere else
`GUST-E0811`). `usize` is accepted in one place, the cast of an index (`GUST-E0334` elsewhere, including a `usize`
local or parameter and `.len()` outside an index or a direct `as u32`).

**Arrays in structs and storage (m9.r2a, D159).** A struct field `a: [T; N]` lowers to `T a[N];` and a buffer element
`RWStructuredBuffer<[T; N]>` to `RWStructuredBuffer<T[N]>`. `N` is in the `GpuPod` set (1 to 32 and the powers of two
from 64 to 4096; another length is `GUST-E0216`) and `T` is a scalar, a 2- or 4-wide vector, `Mat2`, `Mat4` or a struct
of the module (`Vec3`, `UVec3` and `Mat3` are `GUST-E0214`; a nested array or non-value is `GUST-E0217`). The places
`els[i].a[j]`, `cells[i][j]`, `els[i].a`, `cells[i]`, `s.a = t`, `let t: [T; N] = els[i].a;`, a literal for a field in a
struct literal and `.len()` of a field or an element (its constant `N`) follow the rules for local arrays (Accepted, Lowering and Differences above in this section); `[e; N]` is not a struct
field value (`GUST-E0811`). A struct with an array field must not leave implicit padding (`GUST-E0208`, the size of a
field is `N` times the element). An array in a uniform (a direct element or a field of a struct a uniform reaches) is
`GUST-E0215`; `Workgroup<[[T; N]; M]>` and `Workgroup<[S; M]>` stay `GUST-E0210`, and an atomic on an array element
stays refused. `.len()` of a field name that two structs give two lengths (or an array and a non-array) is `GUST-E0306`.
The `GUST-E0421` rule covers every indexed place, field arrays of storage elements and of locals included
(`rows[c.n].a[1] = c.next()`): Slang 2026.21 reads the index first. The order cases that match Rust and are accepted are
pinned by the GPU test: `m.ring[1] += m.bump()` (call first), `m.ring[1] = m.ring[1] + m.bump()` (left operand first),
`m.ring = [m.bump(), ..]`, `[m.ring[0], m.bump(), m.ring[1], m.bump()]` and `f(m.ring[1], m.bump())`. Limitations: `==`,
`!=` and the orderings on array fields and buffer elements are refused (`GUST-E0811`), as on local arrays. `.len()` of a
field or element whose receiver contains a call is refused (`GUST-E0306`): the emitter writes the constant and would
drop the call. An out-of-range dynamic index on a stored array is not checked: the CPU twin panics, and on the GPU the
access clamps, reads zero or drops the store by the target's rules (a constant-sized inner array is not measured; KM-11
measured the runtime-sized buffer level). Array validation runs before struct validation, so a field `Option<[u32; 33]>`
reports `GUST-E0216` before the `Option` refusal. A stored array builds through the precompiled and native path too
(m9.pa): the record has an `array` layout kind and the fill reads it from the reflection (`GUST-E0217` keeps arrays of
arrays out). Tests: `crates/gust-wgpu/tests/m9_arrays_storage.rs` (GPU and CPU twin at 1, 63, 64, 65 and 257), the
`naga_layout` table and, for the precompiled run, `crates/gust-wgpu/tests/precompiled.rs`.

### Lowering

**Lowering.** `[T; N]` is `T[N]`; `[a, b]` is `{ a, b }`; `a[i as usize]` is `a[uint(i)]` (the cast is lowered like
`as u32`, so a `bool` or signed source indexes as in Rust). A repeat evaluates its operand once into a temporary,
`T __gust_rep_<k> = e;`, and then `{ t, t, .. }` for `N <= 16`; above 16 it declares the array and fills it with a loop
(`__gust_fill_<k>`). A repeat that is returned with `N > 16` is `GUST-E0811` (bind it to a local first). The names with
the `__gust_` prefix are reserved (`GUST-E0901`).

### Differences from Rust and the CPU twin

**Order of evaluation** (Rust measured with rustc, Slang 2026.21 read on the WGSL target, and re-read on the pinned
2026.22 with the same result, m9.p; the GPU test `m9_arrays` runs every accepted case against hand-written values).
Accepted because they match: the elements of a literal left to right (`[s.bump(), s.bump(), s.bump()]` is `[1, 2, 3]`),
an array argument built from calls, two reads of one table with indexes that call, an index on a call result
(`make3(s.bump())[1]`), a method on an element whose index calls another counter, an element assigned from its
neighbours, and a repeat (`[s.bump(); 4]` runs `bump` once). Refused with `GUST-E0421`: an assignment or compound
assignment to an element whose index reads a root that a `&mut self` call in the value changes
(`a[s.n as usize] = s.bump()`, `a[s.get() as usize] += s.bump()`); Rust runs the value first, Slang the index first.
Write `let v = s.bump(); a[s.n as usize] = v;`. The rule covers every indexed place, a storage buffer and workgroup
memory included (`out[c.n] = c.next()`, `out[c.n] += c.next()`, `wg[w.n] = w.bump()`; fix round 1): slangc 2026.21 reads
the index of those first, where 2026.20 called first, so the order of Slang for an indexed place changed between two
versions and GUST refuses the form rather than rely on it. Before this round slice a2 accepted the storage forms, which
gave another element than the CPU twin on the GPU with the pinned Slang.

**Out of bounds (D39).** An index outside `0..N` panics in Rust; on the GPU the access is clamped or undefined by
target, so such a program is outside the defined domain of section 3 (KM-11 is the observation for a buffer index; no
row is measured for a function-scope array, whose clamping or undefined access the target decides, so nothing is pinned
there). Nothing checks it at run time; keep the index in range. A constant index past the end is not diagnosed by the
macro; rustc rejects it when the body is compiled (the `unconditional_panic` lint), and `cargo check` does not.

**Index casts and width (D39).** `x as usize` in an index is `uint(x)`, a 32-bit unsigned value. A `bool` source and a
non-negative signed source index as in Rust. A negative source differs in the 32/64-bit width class: Rust's
`-1i32 as usize` is 2^64 - 1 and the GPU's `uint(-1)` is 2^32 - 1. Used directly as an index both are out of range,
but arithmetic on the cast value can bring them back into range with different results: `(x as usize) % 7` with
`x = -1` reads index 1 in Rust and index 3 on the GPU. A float source converts like `as u32`: Rust saturates (a
negative or NaN source gives 0), while the GPU's result for an out-of-range float depends on the target. Keep index
sources non-negative and in range; these cases are not tested on the GPU.

### Refused, with codes

**Two atomics on one cell in an assignment are refused (m9.z).** The old value of an atomic is not an operand in a
`#[gpu_module]` body (the CPU twin returns it; section 6; the exceptions are the old value of `atomic_add` since
`m11.fetch` and of `atomic_exchange` since `m14.xchg`, each as the whole initializer of a `let`), so `out[atomic_add(&mut c[i], 1u32) as usize] = atomic_add(&mut c[i], 10u32);`
and `let i = atomic_add(&mut c[i], 1u32) + 1u32;` are refused with `GUST-E0606` (an atomic as a value). Any ordinary read or
write of a buffer that the kernel also uses atomically, an index that reads the atomic cell among them, is refused with
`GUST-E0607`; the regression test
`an_atomic_operation_never_stands_in_an_order_sensitive_value` pins both. The form never reaches the order rules, which
matters because the two orders differ: Rust runs the value first (Rust Reference, assignment expressions: the right
operand, then the place), while slangc 2026.22 runs the index first (read on the CPU in m9.z: the WGSL has
`_S1 = atomicAdd(c[i], 1)`, then `_S2 = atomicAdd(c[i], 10)`, then `o[_S1] = _S2`; not run on a GPU). The statement
form `atomic_add(&mut c[i], 10u32);` has one order on both targets, and atomics on different cells do not interact.

**Refused on purpose.** A nested array or an element that is a tuple, `Option`, `Result`, reference or resource
(`GUST-E0217`); a slice type (`GUST-E0111`); `for x in a` (`GUST-E0409`); an array in a
uniform (`GUST-E0215`), a nested array or a struct element in `Workgroup<[T; N]>` (`GUST-E0210`; a struct field and a
buffer element are accepted, see the m9.r2a paragraph under Accepted in this section), an array as the payload of an
`Option` or `Result` (`GUST-E0813`); an array as a
tuple element (`GUST-E0213`); `==` and `!=` on arrays (`GUST-E0811`); a barrier inside a literal or an index
(`GUST-E0327`) and a subgroup operation there (`GUST-E0747`).

### Evidence

Tests: `crates/gust-wgpu/tests/m9_arrays.rs` (GPU and CPU twin at 1, 63, 64, 65 and 257 invocations) and the macro tests
in `crates/gust-macros/src/tests/arrays.rs`.

## 12. Closures (M9, D154, D160)

### Accepted

A closure is a local function that captures nothing: `let f = |x: f32, y: f32| -> f32 { .. };`. Every parameter is
`name: Type`, the result type follows `->` and is not `()`, the body is a block (`GUST-E0331` otherwise), and the `let`
is immutable and has no annotation (`GUST-E0330`). It is called as `f(a, b)` after its binding, in the body of a kernel,
a helper or a method. It is not a value: it is not passed, returned, stored, rebound or named without a call
(`GUST-E0330`), and a closure inside a closure is `GUST-E0332`. The parameter types are the types of a helper (scalars,
vectors, matrices, structs and enums of the module, tuples and arrays); the GPU test runs one closure for each.

**What a closure may use.** Its parameters, the locals it declares itself, the helper functions and methods of the
module, the paths of the module (`Vec2::new`, `Mode::A`, `Mat4::IDENTITY`) and struct literals. It may not use any other
name of the surrounding function (`GUST-E0329`): a local, a parameter, a buffer, the invocation id, workgroup memory, a
loop variable, `self`, or an earlier closure (spike X4: a closure that calls a closure is the same error, and the
message says so). `move` is `GUST-E0329` too. The check is syntactic and exact: a module holds functions, structs, enums
and `impl` blocks only, so a single free identifier in the body is a name of the surrounding function, except as the
callee of a call (a helper, `Some`, the barrier, subgroup and atomic names): a local that shadows a helper name and is
used as a value is a capture. The 22 rows (11 that capture, 11 that do not) and two method bodies of the capture table
are the test `the_capture_table_of_closure_bodies`. A closure is judged as a helper (D154): no barrier, subgroup
operation, atomic, `Workgroup` parameter or resource parameter, with the helper rule's codes and messages that say
"closure". A call cycle through a closure body is the recursion of the function that holds it (`GUST-E0120`).

### Lowering

**Lowering (D160).** A closure is hoisted to a free Slang function `__gust_cl_<owner>_<n>`, with its parameters by
value, placed before the function that holds it (a method's closures before the struct), and the `let` emits no line.
`<owner>` is the function (`<Struct>_<method>` for a method) and `<n>` counts the closures of the module in source
order, so a name never repeats (the plan numbered per owner; a global count is what keeps a helper `S_m` and a method
`S::m` apart). `f(a, b)` becomes `__gust_cl_run_2(a, b)`. Slang lambdas are not used. A closure in a method is a free
function, which is why `self` is a capture: pass `self.x` as an argument. The prefix `__gust_` is reserved (`GUST-E0901`
for a closure with a name in it). A closure name is unique in its function and differs from every helper, method,
dialect name and other binding (`GUST-E0328`); the same name in two functions is fine, and a Slang keyword is fine
because the closure's own name is never emitted.

### Differences from Rust and the CPU twin

**Order of evaluation.** Measured with rustc and with slangc 2026.21 (then the pinned one; the GPU test `m9_closures`
was re-run on the pinned 2026.22, m9.p, with the same values), on the WGSL and the SPIR-V target: the arguments of a
call of a hoisted function with by-value parameters run left to right, as in Rust. `pair(c.tick(), c.tick())`,
`pair(c.n, c.tick())`, `pair(c.tick(), c.n)` and the nested `pair(pair(c.tick(), c.tick()), c.tick())` give what Rust
gives (the GPU test `m9_closures` pins 1002, 1, 1001 and 1002003). A closure cannot mutate anything outside itself,
because it captures nothing and its parameters are copies, so a closure call has no effect to reorder and the
`GUST-E0421` places need no arm for it: `out[f(c.n)] = f(c.bump())` is refused through the `&mut self` call of its
argument, exactly like `out[c.n] = c.bump()`. The one added case is the bound of a `for` range: a closure call there is
`GUST-E0421`, kept conservative (`for-bound-closure`). A closure in the index and another in the value of one assignment
(`scratch[slot(i)] = odd(i)`) run and agree with the CPU twin.

**Edge cases.** The arithmetic inside a closure has the contract of section 3 (D39), the same as in a helper. Closure
parameters and results are the types of a helper, so the limits of those types apply (no `Option` of a buffer, no
resource). Tests: `crates/gust-wgpu/tests/m9_closures.rs` (GPU and CPU twin at 1, 63, 64, 65 and 257 invocations, the
values written by hand), the macro tests in `crates/gust-macros/src/tests/closures.rs`, the fixture
`tests/fixtures/closures.rs` and its golden, and the UI fixtures `closure-*`, `x4-closure-calls-closure` and
`for-bound-closure`.

## 13. Traits with static dispatch (M9, D170)

### Accepted

A `#[gpu_module]` module may declare `trait T { fn m(&self, ..) -> R; fn n(self, ..) -> Self; fn k(&mut self, ..); }`: methods
with a receiver and no body (`GUST-E0124` for anything else: a default body, an associated item, a supertrait, a generic
trait or method). `impl T for S` is accepted for a struct or a field-less enum of the module (`GUST-E0121` for a foreign
type or a blanket impl; `GUST-E0124` for `&mut self` on an enum). A trait is not a type (`GUST-E0218`: `dyn`,
`impl Trait`, a trait-typed local, field or parameter). Dispatch is static: a call names the method of the concrete type
of its receiver.

### Lowering

**Lowering.** `interface T { R m(A a); This n(..); [mutating] void k(..); }` and, for each impl,
`extension S : T { .. }` (the same spelling for a struct and an enum; spike m9.g0 P5, P11, P15). `Self` in a trait
signature is `This`. The interfaces and extensions are emitted after the structs and before the helpers; the closures of
a trait-impl method are hoisted before the extension. A call `s.m(a)` is the Slang call `s.m(a)`; the call graph (D162)
has a node for each trait-impl method, and `x.m(..)` reaches every method named `m`, so the by-name rule of recursion
covers traits (a wrapper whose `area` calls `inner.area()` is a cycle, `GUST-E0120`, until one is renamed).

**Method resolution.** By name, as for inherent methods (D156): a method call is a call of the methods of that name, and
Slang resolves it by the type of the receiver. One name has one meaning in a module (`GUST-E0328`, the P18 ruling of
spike m9.g0, where slangc accepted an inherent method and an extension method of one name silently): a trait method may
not be named like an inherent method or a field of an implementing type, a reserved name or a name of the dialect, and
two traits that declare one method name may not be implemented by one type.

**Path calls.** `T::m(&s, a)`, `T::m(s, a)`, `<S as T>::m(&s, a)` and `<S as self::T>::m(&s, a)` are rewritten to
`s.m(a)` when the first argument is a place (a local, a parameter, a field or an element, optionally under one `&` or
`&mut`); any other first argument is `GUST-E0126`. `T::m(s, a)` is by-value `self` and `T::m(&s, a)` is `&self`; rustc
still checks the spelling the user wrote, because only the copy of the module that validation and Slang emission read is
rewritten; the CPU twin and the typecheck item keep the tokens as written (test
`the_cpu_twin_and_the_typecheck_item_keep_the_trait_path_call_as_written`). The rewrite also reaches the bodies of
closures. Everything downstream sees a method call, so `GUST-E0333` (a `&mut self` trait method on storage, uniform or
workgroup places), the order rules of `GUST-E0421` and the barrier, subgroup and atomic refusals of D154 apply to a
trait method as to an inherent one. A trait method is validated as a helper: it may call helpers and inherent methods.

### Differences from Rust and the CPU twin

**Order of evaluation.** Measured with rustc (through the CPU twin) and with slangc 2026.21 (then the pinned one; the
GPU test `m9_traits` was re-run on the pinned 2026.22, m9.p, with the same values) on the RTX 5090: the arguments of a
call run left to right, and a by-value `self` receiver is copied before the arguments run. For a counter `d` with
`d.n = x`: `d.plus(d.bump())` with `plus(self, k) = self.n * 100 + k` is `101x + 1` (the receiver is read before
`bump`), by method syntax and by `Plus::plus(d, d.bump())`. For a trait method with two arguments,
`s.mix(c.bump(), c.bump())` and `Mix::mix(&s, c2.bump(), c2.bump())` with `mix(&self, a, b) = side * 1000 + a * 10 + b`
give `side * 1000 + 12`: the first `bump` is the first argument. The GPU test `m9_traits` pins all four, on the GPU and
on the twin, with hand-written expectations (`order_self`, `order_self_path`, `order_args`, `order_args_path`).

**Shapes in signatures and calls.** A trait method may take an array (`fn sum2(&self, v: [u32; 2])`, Slang `uint[2]`)
and return a tuple (`-> (u32, u32)`, Slang `Tuple<uint, uint>`); the GPU test runs both (`pack_sum`, `pack_both`).
`Self` inside a tuple or array (`-> (Self, u32)`) needs `Self: Sized` in Rust, which a trait of this dialect cannot say
(a supertrait and a `where` clause are `GUST-E0124`), so rustc refuses it with E0277 (UI fixture `trait-self-in-tuple`).
An inherent method may call trait methods (`Rect::score` calls `self.area()` and `self.tag()`; it is emitted inside the
struct, above the extensions that declare the callee, and slangc accepts it: `method_score`).

**Edge cases.** The arithmetic in a trait method has the contract of section 3, as in a helper. Slang's standard
module declares interfaces (`IFloat`, `IInteger`, ..); a user trait of such a name is renamed `__gust_r_<name>`
(`STDLIB_INTERFACES`, measured: the user's interface shadows the standard one on slangc 2026.21, so this is hygiene,
not a class-1 failure). A missing impl method is rustc's E0046 on the twin, not a Slang error. Generics and bounds:
section 14. Tests: `crates/gust-wgpu/tests/m9_traits.rs` (GPU and CPU twin at 1, 63, 64, 65 and 257 invocations), the
macro tests in `crates/gust-macros/src/tests/traits.rs`, the fixture `tests/fixtures/traits.rs` and its golden,
and the UI fixtures `trait-*`.

## 14. Generic helpers and methods with trait bounds (M9, D170)

### Accepted

A free function or an inherent method with a receiver may take type parameters: `fn f<T: A + B>(t: T) -> T`,
`fn f<T>(t: T) where T: A`, `impl S { fn m<T: A>(&self, t: T) -> u32 }`. A bound is a trait of the module, inline or in
a `where` clause; `Copy` is accepted and dropped (every GPU value is a copy), and does not count as a bound: every type
parameter needs at least one trait of the module (`GUST-E0125` otherwise), which keeps `T` a struct or enum of the
module and a number, tuple or array out of it. Type arguments are inferred from the arguments (`GUST-E0123` for a
turbofish or a parameter nothing determines) and `T` is written as a whole type: a parameter, a result, `let x: T`. `T`
nested in an array, tuple, `Option` or reference, a generic kernel, closure or associated function without a receiver,
const generics, lifetimes and defaults are `GUST-E0114` (a generic trait method is `GUST-E0124`); a generic struct or
enum is `GUST-E0103`; a bound that is not a trait of the module or `Copy` is `GUST-E0125`. Arithmetic, comparison and
literals on a `T` are not checked by the macro: a module trait has no operators, so rustc refuses them on the CPU twin
and the typecheck item (UI fixture `generic-arith`, rustc's own error), and no Slang is produced from that program.

### Lowering

**Lowering.** `T f<T : A & B>(T t)`; inline and `where` bounds merge and are deduplicated, `Copy` is dropped.
A generic method is a member of its struct (`[mutating] uint h<T : A>(T t)`). The specialisation is slangc's, per
instantiation, statically (spike m9.g0). The names of generics go through the same renaming as other names
(`collisions::emit_name`), so a `T` named `IFloat` or `float4` is safe in Slang. A type parameter named like an item of
the module (a struct, enum, trait or function), like a type of the dialect (`Vec4`, `u32`, `bool`, `Option`, `Result`,
`Workgroup`) or like one of the five id types that the emitter maps to `uint3` (`SV_DispatchThreadID`,
`SV_GroupThreadID`, `SV_GroupID`, `LocalId`, `GroupId`), or named `Self`, is `GUST-E0328`; a type parameter named like a
trait of the module reports `GUST-E0218` first, because the trait is not a type (test `parameter named like a trait`).
The CPU twin and the typecheck item keep the generics as plain Rust.

### Differences from Rust and the CPU twin

**Order of evaluation.** The same as for non-generic calls (section 13), measured with rustc and slangc 2026.21
(first), re-measured on the pinned 2026.22 by the GPU test, and pinned on the RTX 5090 with hand-written expectations:
arguments run left to right (`gmix(s, c.bump(), c.bump())`, `e.run_with(s)` whose body calls
`t.mix(self.bump(), self.bump())`, `gmix_local`, and the generic method `h.weigh(s, c2.bump(), c2.bump())` with a fresh
counter `c2`, where `weigh(&self, t, a, b)` is `t.mix(a, b) + self.k`: the values are `1011x + 1017`, and swapped
arguments would give `1011x + 1026`), and a by-value `T` argument is copied before a later argument mutates its source
(`gplus(d, d.bump())` is `101x + 1`). A `&mut self` method through `T` is called on a local copy
(`let mut c: T = t; c.grow(by);`), because a by-value parameter is not a mutation root.

### Refused, with codes

**Call graph, uniformity, ledger.** A call `t.m()` on a `T` is an edge to every method named `m` (D162, by name), a
superset of the impls of any bound, so recursion through a bound and its impl is `GUST-E0120` (UI fixture
`generic-recursion`) and every impl a bound can reach is validated as a helper (D154): a barrier, subgroup operation,
atomic or storage access in it is refused where it is written (UI fixture `generic-barrier`, `GUST-E0414`). The ledger
rows of D133 apply to the impls as to any helper.

### Evidence

Tests: `crates/gust-wgpu/tests/m9_generics.rs` (GPU and CPU twin at 1, 63, 64, 65 and 257 invocations), the macro tests
in `crates/gust-macros/src/tests/traits.rs`, the fixture `tests/fixtures/generics.rs` and its golden, and the UI
fixtures `generic-*`.

## 15. The SPIR-V route (M9, m9.rt2, D172, D174)

### Accepted

The Cargo feature `spirv-route` of `gust-compute-wgpu` (forwarded by `gust-compute`; off by default; Vulkan only) builds
a compute or pixel (fragment) pipeline from slangc's own SPIR-V through wgpu's `create_shader_module_passthrough`,
instead of the WGSL that naga checks and rewrites. A kernel stays on the WGSL route, and the device records the reason
(`HeadlessDevice::route_events`), when:

- the build has no `slang-runtime` (there is no SPIR-V to compile); with the feature off none of this exists and
  nothing is recorded;
- the kernel is a precompiled WGSL artifact (its bytes are the contract);
- the backend is not Vulkan ("backend is not Vulkan": DX12, Metal and GL advertise `PASSTHROUGH_SHADERS` but take no
  SPIR-V, so the device does not request the feature there);
- the device lacks `PASSTHROUGH_SHADERS`;
- the SPIR-V compile fails;
- the module has a push-constant block, or the binding check fails. `check_bindings` (`passthrough.rs`) reads the
  module's entry points and resource variables and requires that the kernel's entry point exists at the execution model
  of its stage (compute, or fragment for a `pixel` kernel) and that every resource binding the module declares is in
  set 0 and in the layout under the same binding number with a compatible kind (a uniform buffer, a storage buffer, or a
  texture or sampler variable against any texture, storage-texture or sampler entry: sampled and storage images are not
  told apart). It does not compare the visibility of a layout entry. A layout binding the kernel does not touch is
  dropped by slangc and is not an error.

wgpu renumbers a bind group layout densely, so the route rewrites each `Binding` decoration to its rank in the layout;
a sparse layout (bindings 3, 999, or 0 and 999) ran on both adapters. `GUST_SPIRV_ROUTE_LOG=<file>`, read at run
time by every build with the feature on, appends one line `<kernel> <Spirv|Wgsl> <reason>` per kernel build to that
file; `check-difftest` uses it to show which route the generated crates took, and nothing else reads it.

The feature is a property of the build graph, not of one crate: Cargo unifies features, so one dependency that enables
`gust-compute-wgpu/spirv-route` changes the emitted Slang of every kernel in that build (the guards below). The values
stay the same, but the content key of a kernel's artifact hashes its Slang, so artifacts built by `cargo gust build`
without the feature do not match a build with it (under `GUST_PROFILE=native` or `web` the build then fails for lack of
an artifact), and the reverse. Build the artifacts and the program with the same set of features.

### Lowering

Passthrough has none of naga's run-time guards, so with the feature on the macro emits them as Slang, in the text
both routes share (a kernel that falls back gets the same guarded text; with the feature off the text does not
change). They are on whenever the feature is on, never a run-time switch (D174c):

- an index that is not a literal, into an array whose length the macro knows (a typed local or parameter, an array
  field, an element array of a buffer, a workgroup array), is clamped to the last element (`min(idx, len-1)`), as
  naga does;
- an integer `/` or `%` with a divisor that is not a literal goes through the helpers `__gust_div` and `__gust_rem`
  (D74), and `%` goes through `__gust_rem` for a literal divisor too (a plain `/` by a literal stays plain: a literal
  zero is refused, and `MIN / -1` panics in Rust). A zero divisor, and `MIN / -1`, divide by one, and a signed `%` is
  `a - d * (a / d)` because `OpSRem` is poison for negative operands on Vulkan (wgpu issue 8191);
- workgroup memory is zeroed (D174a): the group's invocations store zeros in a strided loop and then meet at a
  barrier, before the first statement. This holds on every route, because the WGSL route gets the same text. The
  extension `VK_KHR_zero_initialize_workgroup_memory` is not usable: Slang 2026.22 refuses an initializer on
  `groupshared` (E30623). A kernel with workgroup memory has no CPU twin (`GUST-E0717`), so the twin has nothing to
  match. The cost was measured once on a 256-invocation kernel with a `[u32; 256]` workgroup array over 4M elements,
  route on, with the zeroing present and then removed from the emitted Slang by a temporary local change (median of 7
  runs of 200 dispatches): 0.989 ms against 1.001 ms on the RTX 5090, and 1.566 ms against 1.509 ms on the Radeon
  890M. That is inside the noise on NVIDIA and about 4 % on the AMD part; the kernel is memory bound, so a kernel that
  is not may pay more.

### Differences from Rust and the CPU twin

Differences that remain, as D39 limitations (each is an out-of-range index, which panics in Rust and so is outside the
domain): an index into a storage buffer is not clamped by GUST; it keeps the device's behaviour, which is naga-like
where `robustBufferAccess2` exists (D174b). The clamp reaches only an array whose length the macro tracks: a local or
parameter declared `[T; N]` and bound only that way in its function, an array field (judged by its name), the inner
index of `out[i][j]` for a storage buffer whose element is an array (the index `i` into the buffer is not clamped), and
a `Workgroup<[T; N]>` parameter. It does not reach a local bound by an untyped `let` of a helper's array result
(`let a = make4();`), a name bound twice in one function with different lengths or once as a non-array, or a field name
that two structs declare with different lengths (or one of them as a non-array): `array_lengths` and
`array_field_lengths` map those to no length. Out of range on the route is undefined there (possibly a device loss)
where naga clamps, and it is outside the domain like every out-of-range index. The conversion of a float to an integer
saturates as Rust does on the route, where the WGSL route gave `0x7fffff80` and `0xffffff00` (rows KM-05 and KM-06; the
mismatch test pins the route's values), a NaN converts to 0, and `NaN != NaN` is true. A float result may differ by an
ulp where the driver contracts a multiply and an add.

**Known limitation on a software adapter (m9.z; CI run 43535559010, Mesa lavapipe 25.2.8, LLVM 20.1.2).** With the
route taken, `(x as f32) as i32` for `x = 16777217` and `x = -16777217` gives `x` itself (16777217, -16777217), where
Rust gives the neighbour that `x as f32` rounds to (16777216, -16777216), and where the WGSL rule of section 4 allows
only a neighbour; the `i32 as f32` half is right. The same coretests (CT-80, CT-84) pass through the route on the
RTX 5090 and through WGSL on lavapipe. What slangc 2026.22 emits for the pair, read on the CPU (`spirv-dis` of the
`casts` kernel of the coretests fixture, with the route's flags): a plain `OpConvertSToF` followed by an `OpConvertFToS`
of its result, no `RelaxedPrecision`, no `FPFastMathMode`, no fold. naga's SPIR-V for the same kernel was not obtained
(no naga CLI was built); naga 30.0.1's writer, read and not run, puts an `FClamp` between the two conversions
(`back/spv/block.rs`, the float to integer cast), which is the likely reason the WGSL route is not affected. The cause
is a hypothesis, not a measurement: the driver's optimiser (Mesa's NIR or LLVM) folds the undecorated
`OpConvertFToS(OpConvertSToF(x))` pair to `x`, which holds only for `x` that fit in 24 bits. Nobody ran the pair on
lavapipe alone or looked at the optimised IR. Per the edge-case policy (D39) this is a documented limitation: the
emitter is not changed to force a match, and the route stays opt-in. The coretests accept `x` itself for those two
`CastInt` slots when, and only when, the SPIR-V route was taken on a software (CPU-type) adapter (`CORETESTS.md`). What
would close it: the isolated pair on lavapipe (a one-kernel probe), the same module through `spirv-opt` and
`spirv-reduce`, and a Mesa report if the fold is confirmed.

## 16. Methods and impl blocks (M9, D154)

### Accepted

An `impl S { .. }` block of a struct declared in the same module (several blocks per struct, and the path form
`impl self::S`, are accepted; GUST-E0121) turns its functions into members of the generated Slang struct. A function
with a receiver is a method: `&self` and `self` become a plain member function, `&mut self` becomes a member marked
`[mutating]`, and a call `c.bump()` is emitted as the same call. A function without a receiver is an associated
function, emitted `static`, and is called as `S::f(..)` or `Self::f(..)` (GUST-E0302 for the other path forms). `Self`
in a type or a struct literal is the struct. An inherent `impl` for an enum is refused (GUST-E0121, "methods on an enum
are not supported"); only a trait impl may name an enum (section 13).

What the contract says:

- A `&self` method only reads its receiver (the callee gets a copy on the GPU), and a `self` method works on a copy: the
  caller's receiver does not change. A `&mut self` method writes through the receiver, and a `let mut` local (or a field
  or an element of one) is the only receiver GUST accepts for it (a `self` method called by value on a shared place is
  GUST-E0333 too, as the validator counts it as mutating); a storage, uniform, workgroup or invocation-id place
  and a value that is not a place are GUST-E0333 (`let mut copy = out[i]; copy.bump(); out[i] = copy;`). The reason is
  that a write through a place shared by the invocations would not show in the kernel, and that Slang passes a by-value
  parameter as a read-only value.
- Method names are checked against the names the dialect, swizzles, Slang's struct keywords and the struct's own fields
  use (GUST-E0328), and a helper and a method must not share a name. The module call graph is built from names, so a
  method call `x.m()` is an edge to every method named `m`: a method that calls another struct's method of the same name
  is a cycle (GUST-E0120).
- Evaluation order: Rust evaluates the arguments of a call left to right and the assigned value of `=` before its
  place. Slang does not always do the same, so the forms where a `&mut self` call would be ordered differently are
  refused (GUST-E0421; section 14 treats the call `h.weigh(s, c2.bump(), c2.bump())`), and the forms that match
  Rust stay accepted.
- Names that a method, a trait or a type parameter would give to Slang's own members (`this`, `Tuple`, `makeTuple`,
  `interface`, `extension`, the standard interface names) are renamed by the emitter, with `__gust_r_` as the prefix
  (`interface` and `extension` since m9.z: a user struct of that name placed before an emitted trait or impl captures
  the keyword in slangc 2026.22). This changes the emitted text
  and so the content key of an artifact built from such a module (CHANGELOG, 0.2.0, break B4).

### Evidence

Evidence: the golden fixtures `methods.slang`, `methods_mut.slang`, `traits.slang`, `generics.slang` and `enums.slang`
under `tests/fixtures` (each with a Rust source twin that the `m9_*` GPU tests and the macro regression tests include),
and the UI fixtures named in DIAGNOSTICS under E0116, E0328, E0333 and E0421. GPU runs of those fixtures are recorded in
the status log, not here.

## 17. Module-level constants (m11.g3, D205; expressions m11.cexpr, D210)

### Accepted

A `const NAME: T = <literal>;` at the top of a `#[gpu_module]` module (`T` one of `u32`, `i32`, `f32`, `bool`; GUST-E0127 for
any other form) is one value read by the host, the CPU twin and every kernel of the module (for an `f32` constant
expression, see the documented difference under D39 below). The macro evaluates
nothing: it leaves the Rust item as written, so the host and the twin read the literal rustc compiles, and writes the
same literal as one `static const` line in the Slang text of each kernel, so the shader reads the value that literal has
in Slang (`uint(4294967295)` for a `u32` above `i32::MAX`). Each side takes the literal as its own compiler reads it
(rustc, slangc), so a difference would be a compiler's, and the GPU test compares the two. A `pub const` is usable by
the host as it is (`shared::WIDTH`).

**Expressions (m11.cexpr, D210).** The initializer may also be an expression of literals and constants of the same
module declared above it, every operand having the type of the item (an unsuffixed literal takes it). `u32` and `i32`:
`+ - * / %`, `& | ^`, `<< >>` (the amount is a `u32` literal or an earlier `u32` constant), `!` (bitwise not) and, for
`i32`, unary `-`. `f32`: `+ - * /` and unary `-`. `bool`: `!`, `&&`, `||`. Parentheses everywhere. An `as` cast, a call
or a path such as `u32::MAX`, a constant of another type, a name declared below the item or outside the module, a block,
an `if`, a tuple, an array and a comparison are GUST-E0127. The macro still evaluates nothing: the Rust item stays as
written, so rustc computes the value the host and the twin read (for integers rustc also refuses an overflow and a
zero divisor in a constant, so a program that compiles has neither; for `f32` it does not: `1.0 / 0.0`, `0.0 / 0.0`,
an overflow to infinity and a subnormal result all compile), and the Slang line holds the same expression, operator for operator
and fully parenthesised, so slangc computes the value the shader reads. Integer `/` and `%` are the plain Slang
operators (a constant initializer cannot call `__gust_div` or `__gust_rem`). A `u32` literal inside an expression is
written `uint(..)`, because a bare literal is an `int` in Slang and `(1 << 31) / 2` would otherwise be computed in
`int`. An item that is one literal, or `-` and one literal, is written as before, byte for byte.

**Arrays (m12.carr).** `const NAME: [T; N] = [e0, e1, ..];` at module level, `T` one of `u32`, `i32`, `f32`, `bool`
(or their aliases) and `N` an integer literal from 1 to 256 (a constant or an expression as the length, and zero, keep
`GUST-E0216`; above 256 is `GUST-E0127`). Each element is an expression the scalar form of the same `T` accepts
(literals, earlier scalar constants of type `T`, parentheses and the same operators), and the repeat `[e; N]` is
accepted with the same `N` (it writes `e` `N` times). The macro evaluates nothing here either: the Rust item stays as
written and the Slang text of every kernel gets one line, `static const uint NAME[N] = { e0, e1, .. };`, next to the
scalar constants and in source order, each element written as the scalar form writes the whole initializer of an item
(a literal bare or `uint(..)`, an operator application parenthesised). The name goes through the collision table as a
scalar constant's does.

A use is `NAME[i]` as a value, with `i` an index expression as for a local array (`i as usize`, a literal, arithmetic
on `usize` that is a cast or `.len()`), in a kernel, a helper, a method or a closure, and `NAME.len()`, which is the
constant `N` as for a local array (`GUST-E0334` where a local's would be). The bounds rule is the local array's (section
11 and 15): an index outside `0..N` panics in the CPU twin and is outside the defined domain on the GPU; with the
`spirv-route` feature on, a non-literal index of an array constant is clamped to the last element as a typed local's is,
and a literal index is not. `GUST-E0127`, each with its own message: a whole-array use (`let a = NAME;`, an argument, a
returned value, `for x in NAME`, `NAME == NAME`, any method other than `.len()`), a store (`NAME[i] = e;`, `NAME[i] += e;`,
`&mut NAME[i]`, a place in a destructuring assignment, also inside a struct or tuple-struct pattern), a nested array, an element that is a vector, a struct, a tuple, a reference or another scalar type
(`usize`, `u64`, `f64`), an element count that differs from `N`, an element that is a constant declared below the item,
and an array constant (or one of its elements) in the initializer of another constant, scalar or array. The scalar
rules are unchanged.

The read-only table cannot meet the D168 and D169 driver defect, which needs a dynamic-index store back into an array (the
trigger of D169; section 7); the emitted text has no store into an array constant, whatever the form of the access. This is an argument from the shape of the text, not a measurement:
the run on the RTX 5090 (the full Gpu suite on the merged tree of m12.carr) gave the expected values, which fits that
argument without proving it for every table. Evidence: the macro tests in
`crates/gust-macros/src/tests/consts.rs` (the exact lines, the guard, every refusal) and `crates/gust-wgpu/tests/const_arrays.rs`, which
reads a 16-entry `u32` table, an 8-entry `i32` table and a 4-entry `f32` table at dynamic indices from the element id,
from buffer data and from a loop counter, and a `u32` table through a helper, a method and a closure, a `bool` table as a
condition, `.len()` and a repeat-form `i32` table, on the GPU and on the twin, against the values the host computes
from the same items.

### Differences from Rust and the CPU twin

Documented difference (D39), finite `f32` constant expressions: rustc evaluates the expression the host and the twin
read, and slangc evaluates the one the shader reads, so the two are separate evaluations and nothing makes them equal.
They were equal for the forms the `cexpr` test measures (the `cexpr` evidence under Evidence in this section; Radeon 890M and RTX 5090); nothing else
was measured. Integer and `bool` constants stay one value on every side; an `f32` literal is read by each compiler on
its own (Accepted, first paragraph of this section), and its values were compared only for the literals of that test.

Documented difference (D39), non-finite and subnormal `f32` constants: rustc compiles `1.0 / 0.0`, `-1.0 / 0.0`,
`0.0 / 0.0`, `3.0e38 * 10.0` (infinity) and `1.0e-38 / 1000.0` (subnormal) and the macro accepts them, and nothing
proves the shader reads them as Rust does. Measured once on the Radeon 890M with slangc 2026.22 (a scratch probe;
no committed test reproduces it): slangc accepted the shader (it wrote `_slang_getInfinity` and `_slang_getNan` calls and a subnormal
literal), wgpu ran it, and the values read back were bit-equal to the host's (`0x7f800000`, `0xff800000`, `0x7fc00000`,
`0x7f800000`, `0x00001be0`). The subnormal survived on that adapter; another adapter may flush it, and a NaN payload is
not promised. Prefer finite normal constants.

### Evidence

Evidence: `crates/gust-wgpu/tests/consts.rs` compares a `u32`, a negative `i32`, an `f32`, a `bool` and a `u32` mask
read by two kernels and a helper, and, in a third kernel, `i32::MIN` written without and with the `i32` suffix, a
negative `f32` and `2f32`, a struct method that reads a constant and a closure that reads one, on the GPU and on the
twin, exactly against values the host computes from the same items.

Evidence: the `cexpr` module of `crates/gust-wgpu/tests/consts.rs` reads 16 `u32`, 13 `i32`, 8 `f32` and 4 `bool`
constants built from every accepted operator (a product of a constant by itself, a chain through three constants,
`u32` results above `i32::MAX`, `i32::MIN` reached as `-2147483647 - 1`, truncating `/` and `%` with a negative
operand, shifts by a constant, `!`, `!` followed by `/`, `%` and `>>` on a `u32`, and `(1 << 31) / 2` and
`(3 << 30) >> 1` on an `i32`) and compares each, on the GPU and, as a second assertion, on the twin, with the
value the host reads from the same Rust item. Measured on the Radeon 890M (Vulkan, slangc as installed on 2026-11-21)
and on no other adapter: every integer and `bool` value is equal, and every `f32` value is bit-equal, including `1.0 /
3.0`, `0.1 * 0.3`, `0.1 + 0.2`, a chain of two of these, `-(0.1 + 0.2)`, `16777216.0 + 1.0` and `1.0 - 0.9`, where a
rounding happens. In the WGSL slangc produced for one such kernel each constant was already a folded literal (observed
once, on the WGSL route, in a scratch run: no committed test reads the emitted text, and the SPIR-V route was not
observed), so the `f32` values are probably slangc's constant folding and depend on the slangc version (2026.22 here)
as well as the adapter. This promises nothing beyond what was measured: float results on other adapters and slangc
versions are unmeasured.

## 18. `if`/`else` as the value of a `let` (m12.ifx)

### Accepted

An `if .. { .. } else { .. }` is a value in one place: the whole initializer of a `let`
(`let w: u32 = if c { 1u32 } else { 2u32 };`). An `else if` chain is accepted, and so is an `if` that is the tail of
a branch (a nested value). Every branch is a block: its statements are ordinary kernel statements, and its last
expression, without `;`, is the value (a branch that ends in a `return` gives none). The value is a `bool`, `i32`,
`u32`, `f32` or a vector (`Vec2`, `Vec3`, `Vec4`, `IVec2`, `IVec4`, `UVec2`, `UVec3`, `UVec4`). The binding may be
typed or untyped. An untyped binding takes its type from the branch tails: a suffixed integer literal, an `f32`
literal, a `bool` literal, a comparison or `&&`/`||`, an `as` cast to a scalar, or `Vec2::new(..)`/`Vec2::splat(..)`
and the other vector constructors. When no tail shows a type (`let w = if c { 1 } else { 2 };`, a call in each
branch), the `let` is refused with `GUST-E0811`: annotate it. Rust checks that every branch has the same type.

### Lowering

**Lowering.** The value form becomes `T w;` followed by the `if`/`else`, and each branch assigns `w` as its last
step. The condition is evaluated once, then exactly one branch runs, the statements of that branch before its value,
as in Rust. Every `else if` is an `if` inside the `else` block. When the `if` names the let's own name (the condition
or a branch reads an outer local of that name), the branches assign a temporary `__gust_if_<n>_<k>` that `w` takes
after the `if`, so the `if` never reads the new local. The check is by name over the tokens, so a field `.x` of
another value counts as a mention of a local `x`; the temporary is then declared too, which changes nothing else. A
shadow in the same Slang scope as the outer local fails in slangc as for every `let` (section 9): put the shadowing
`let` in a block of its own. The CPU twin runs the Rust as written, so it has Rust's semantics by construction.

### Refused, with codes

**Refused (`GUST-E0811`).** An `if` as a value anywhere but the whole initializer of a `let`: an argument, an operand,
the right side of an assignment, a `return` value, a struct field, or one operand of an expression that initializes a
`let` (`let w: u32 = 1u32 + if c { 1u32 } else { 2u32 };`). An `if` as a value without an `else` (in an `else if`
chain too) and an `if let` as a value. A value that is an array, a struct, a matrix, a tuple or an `Option`: assign
those with `if`/`else` statements. The tail `if` of a function that returns a value is the older statement form and is
unchanged.

**Inference through operators.** An untyped `let` looks through parentheses, unary operators and binary operators in a
branch tail. A comparison, `&&` and `||` give `bool`; a shift gives the type of its left operand; any other operator
gives the common type when both operands show the same one, and a vector type when one operand is a vector (so
`Vec2::new(1.0, 2.0) * 0.5f32` and `0.5f32 * Vec2::new(1.0, 2.0)` are a `Vec2`). A scalar beside an operand that shows
nothing gives no type, because `v * 0.5f32` is a vector when `v` is one, and a matrix is never inferred: annotate the
`let` (a matrix value is refused, as above).

**Also refused.** A tuple pattern (`let (a, b) = if ..`): bind one local. A branch whose tail is a block that holds an
`if` (`{ { if .. } }`), and an annotation spelled with a path (`gust::Vec2`, which is GUST-E0324 as everywhere): write the `if` as the tail of the branch
itself, and the plain type name. A branch may end in `return`, `break` or `continue`, with or without the `;`; in a value
`match` arm only `return` ends the arm (without the `break` the `switch` would otherwise get): an arm that ends in
`break` or `continue` is refused (`GUST-E0518` with the `;`, `GUST-E0405` without it), typed or not. A branch whose
tail is a value `match` is refused as well (`GUST-E0518`, the tail `match` is a statement `match`): a value `match` is
the whole initializer of a `let`, and the type of an untyped `if` is never taken from one. A same-scope shadow
(`let x = 1u32; let x = if c { x } else { 2u32 };`) is not refused by the macro: the text declares `x` twice in one
Slang scope, which slangc refuses (section 9, measured for every `let`; not re-measured for this form).

## 19. Generic kernels by declared instances (m14.g1, GUST-E0128)

### Accepted

A kernel with type parameters lists its instances on its attribute (`instances(place_a(K = KeyA), place_b(K = KeyB))`),
each a name and a map from every type parameter to one struct or field-less enum of the module. The bounds are traits
of the module (GUST-E0125), as for a generic helper. `T` stands as a whole type only: the element type of a `StructuredBuffer` or
`RWStructuredBuffer` parameter, the view of a read-only column group (`Columns<T>`, section 21), the type of a `let`, a whole value parameter (`k: T`, which is then judged as the kernel written by hand is) and any other whole type of the body that the rewrite reaches;
the body uses it through the methods of its bounds. The other options of the attribute apply to every instance.

### Lowering

**Lowering.** Before the module is validated, `#[gpu_module]` replaces the generic kernel by one `#[kernel]` function
per instance: the same signature and body with each `T` that is a whole type (a single-segment type path) replaced by the
type of the map. The instance is then the kernel you would have written by hand, byte for byte in the Slang it emits
(the golden `tests/fixtures/generic_kernel.slang` is compared with the same kernels written by hand), and everything
after the pass reads ordinary kernels: the validator, the Slang emitter, the descriptor, the typed call, the CPU twin,
the artifact (key = entry point and Slang, so two instances never share one) and the export record. The generic
function is also emitted as a private function that nothing calls, `__gpu_typecheck_<name>`, so rustc checks the generic
source against its bounds alone; a field or an inherent method that no bound gives is a rustc error even when every
instance type has it. One proof per instance (`let _ = __gpu_typecheck_<name>::<Type>;`) makes rustc check the bounds
of each instance type. The twin of an instance runs the substituted text, as a hand-written kernel's twin does.

### Differences from Rust and the CPU twin

An instance is a distinct kernel: it has its own handle, descriptor, entry point and artifact, and the generic kernel
has none, so `place` is not callable and not dispatchable; `place_a` and `place_b` are. Generic code is not
monomorphised on demand: a type that is not on the list has no kernel. A scalar is not an instance type (a wrapper
struct is: `pub struct Id { pub v: u32 }`). The body cannot name `T` as a path (`T::f()`), build it (`T { .. }`),
match on it or pass it to a macro (GUST-E0114): reach it through the bound. An error found in an
instance names the instance, its generic kernel and its type map, whether the validator finds it or it is raised while the
kernel is expanded (the classifier, the emitter, the descriptor, the twin, the records' parameter layouts). An error that the
expansion writes into the generated code instead of returning it (a half artifact pair GUST-E0711, a failed record write GUST-E0712,
the package name GUST-E0713), and rustc's own errors on the generated items, is reported as for any kernel, as is an error of the module as a whole
(raised before or after the walk of its kernels), of the Slang compiler
or of the build script. An error raised before the validation is named by neither path, except one: the column groups
of section 21 are lowered after the instances and before the validation, and that pass is given the same hook, so an
error of it (GUST-E0129) for an instance ends in the same suffix, while the error of a hand-written kernel has no
suffix. A generic kernel may take a `Columns<K>` parameter (section 21). The
debug errors of section 20 (GUST-E0760 to GUST-E0763) name the instance in a generic kernel, found by the validator or by the walk. An
error the walk raises in a helper or a struct that several kernels share names whichever kernel was walked first; the
validator's error there (GUST-E0761 for an assert in a helper among them) keeps the plain text. A generic kernel and its instances have no `#[variant]` and no `requires(..)` in this
release. A method name that an instance type shares with an inherent method of its own, or with a method of another trait
it implements, is GUST-E0328 (a module-wide rule): that is what keeps `row.key()` the same method in the generic original
and in the Slang of each instance.

### Evidence

`crates/gust-macros/src/tests/instances.rs` (refusals, the lowering, golden identity, the per-instance handle, entry
point, key and record, and the instance named in an error raised after the validation, with its caret), the fixtures `tests/fixtures/generic_kernel.{rs,slang}` and `tests/ui/generic-kernel*`, and the
GPU test `crates/gust-wgpu/tests/generic_kernel.rs` (both instances, with different row counts, on the GPU, the twin and a
host reference); the SPIR-V of both instance entry points, made from the golden by `cargo xtask slangc`, passes
`cargo xtask spirv-val --target-env vulkan1.2` (structure only, not semantics). The
Radeon 890M half of the GPU evidence is owed. The instance form here is the row form: it proves the instance mechanism
for one buffer element per instance, not the layout of a column pool.

## 20. `gpu_assert!` and the `GUST_DEBUG=1` build (m14.g3a1, D240)

`gpu_assert!(condition);` is a debugging statement of a kernel body, first step of the debugging minimum of D240. It has
two builds, chosen when the module is expanded:

- **`GUST_DEBUG` unset (or not `1`): nothing.** The statement emits no Slang, no binding and no table line: the text of a
  kernel is byte for byte the text of the same kernel without the assert, so its content key, every golden and every
  export record are what they were (record schemas 1 to 6 are unchanged). The condition is still validated as an ordinary
  expression of the body, so the validation is the same with the switch on and off. What only the switch-on build checks
  is in the limits below: GUST-E0762 (no binding left), GUST-E0763 (export mode), the debug-assertions requirement, and
  any error of the Slang emitter in the condition, which an emitted-away assert never reaches.
- **`GUST_DEBUG=1`: record, then run unchanged.** The kernel gets one more storage buffer, `__gust_debug`, as its last
  parameter, after its own bindings, and each assert lowers to `if (!(condition)) { record }`: a closed `if` with no
  exit. An invocation that fails the assert writes one fault record (the site number and its dispatch-thread id) and
  carries on with the next statement, so everything the kernel writes is what it writes without the assert. The build
  needs debug assertions: a crate without them fails to compile when it has a kernel with an assert.

**What a failure reports.** `GUST-R0003`, the condition as its tokens print (`input [i] < 100u32`, spaced, not the
source text), the file, line and column of the `gpu_assert!` and the element (`x`, `y`, `z` of the dispatch-thread id).
The record is exact for the invocations it holds and says nothing about order: the buffer holds 16 records, every
failure is counted, the counter stops at 2^31 (it never wraps), and a host reports the records sorted by site and
element, not in the order the GPU reached them. "The first failure" is never claimed on the GPU; the CPU twin, which
runs the body in element order, stops at the first.

**On the twin.** `gpu_assert!(c)` is `assert!(c)` on the host, so the twin panics at the first failing element in
ascending id. That is a difference of reporting, not of values: the GPU keeps going and reports every failing element up
to the capacity. Under `GUST_DEBUG=1` the twin is unchanged, except that the twin of a kernel with a `gpu_log!` records
its lines in a bounded sink read by `CpuDevice::take_debug_reports` (below); `gpu_assert!` and the automatic checks are
unchanged (D39). With the switch off the twin of an asserting kernel runs
in the Unit suite (`gust::debug` test `the_twin_of_an_asserting_kernel_is_assert_and_otherwise_the_kernel_without_it`,
m14.g3a2): it panics on a failing element with the `assert!` text, and writes what the kernel without the assert writes
otherwise.

**In a batch (m14.assertbatch, D355).** A kernel built with `GUST_DEBUG=1` may be any number of the dispatches of
`HeadlessDevice::submit_batch`, `dispatch_batch` and `encode_batch`, each with a debug buffer of its own. `submit_batch`
and `dispatch_batch` read the reports before they return; the job of `encode_batch` reads them in `WgpuJob::wait` or in
a `wait_timeout` that returns `Complete`, so a job dropped without a wait loses its reports. The reports per dispatch
are in `HeadlessDevice::take_debug_launches` (`DebugLaunch`: the dispatch index, the batch number, the frame number of a `gpu_batch!` frame and the report);
`take_debug_reports` is unchanged. A prepared batch (`prepare_batch`, `encode_prepared`, `submit_prepared`, and so
`PairedBatch`) takes a kernel built with `GUST_DEBUG=1` too (m14.prepdbg): it leases the debug buffers once and keeps
them for its lifetime, and each frame resets the headers with copies in its own encoder before its passes and copies
the buffers out after them, so a frame reports only its own faults, also when frames overlap; `encode_prepared` reads at
the job's wait like `encode_batch`, `submit_prepared` before it returns like `submit_batch`. The read-back batches
(`submit_batch_read`, `encode_batch_read`), `encode_dispatch_indirect` and the timed batch (`dispatch_batch_timed`) take
a debug kernel too (m15.dbg2a, provisional, D344): each leases and binds the buffers and records one copy per debug
dispatch after the batch's passes, and reads them with one mapping per call. A read-back batch keeps the buffers in its `PendingRead` (or `EncodedRead`, until `submitted`) and reads
them in `wait` or `finish`, after the values; a `PendingRead` dropped unread loses its reports and returns its buffers, an
`EncodedRead` dropped before `submitted` retires them. `encode_dispatch_indirect` reads at the job's wait like
`encode_batch`, with dispatch index 0. The timed batch reads before it returns: `gpu_elapsed` covers the instrumented
passes only, `host_elapsed` includes the read, and timings under the switch measure the instrumented kernels, not those
of a build without it. The device keeps at most 4096 untaken reports: past that the oldest report of an earlier batch is
dropped, never one of the batch being read, `HeadlessDevice::debug_reports_dropped` counts them, and the first dropped
report that held a fault or log lines prints one line to stderr (provisional). The reports of one submission are read
through one buffer, so a batch, a graph or a frame (over all its debug stages) whose read-back would be above the
device's `max_buffer_size` is refused with `Error::DeviceLimit` (limit `max_buffer_size`, the text naming the number of
debug dispatches, the bytes and the limit, and saying to split the batch) before any debug buffer is leased or copied
(a frame's uploads and update hooks have run by then): a `gpu_log!` dispatch holds 131,616 bytes, so 2040 of them are over
a 256 MiB limit, 4096 need 539,099,136 bytes. The stages of a `gpu_batch!` are checked one stage at a time as each is prepared, and all together at the
seal: the seal sums the debug read-back of the stages a frame at the built extents records (a `fuse(auto);` pair counts
the side the frame records; an unrequested spare sync and a stage over zero rows count nothing) and refuses the batch
with `Error::StageDevice`, naming the batch and holding the `DeviceLimit`, when that is above the limit. A later `set`
that resizes the batch or flips a guard is judged per frame, as before, and refused on that frame; split the debug
stages into several batches (m15.dbgbig, m15.sealrb, provisional, D344, D410). The frame stages of a `gpu_batch!` take a
debug kernel too (m15.dbg2b, provisional, D344): a stage over a written kernel or a library op's dispatches
(`HeadlessDevice::prepare_list`; a counted stage's two kernels through `CountedDevice::prepare_counted`) leases its
debug buffers once, when the batch is sealed, and keeps them for its lifetime (one buffer per debug dispatch and one
constant header per stage). The batch calls the new defaulted `BatchDevice::frame_stages_begin` once per frame, before
it records the stages (timed frames included): the GPU device records into the frame's encoder the copies that reset the
headers of the frame's debug stages. After the stages, and the tickets' copies, it records one copy per leased buffer
into one staging buffer per frame, so a frame reports only its own faults, also with frames in flight, in one encoder,
or submitted out of order. The reports are read when the frame's submission is waited for (`Submitted::wait`) or
completes (`Submitted::finished`, or the `begin` that waits for the oldest of `in_flight(n)` frames), by the first
waiter of the submission (it is `Clone`): a second waiter returns after that read ends and gets `Ok` whatever the read
gave, and a read that fails returns its error to the waiter that read. The wait of a frame is the wait for its own
submission (a submission-scoped `PollType::Wait`, then a poll for its own mapping), never a wait for the device: with
`in_flight(n)`, `Submitted::wait` of frame N returns and reads frame N's reports while frame N+1 is still running, and
a device loss or poll error caused by later work is reported by the wait of that later frame (D401; since
m15.collectwait, D412, the debug job and graph paths, `collect_blocking`, wait for the submission of the copy they make
themselves or poll for their own mapping only; the graph execution keeps its own separate device-wide poll in
`graph/execute.rs`). Evidence:
`a_frames_wait_returns_and_reads_its_reports_while_the_next_frame_is_still_running` (`tests/debug_generated.rs`, RTX
5090, 2026-12-10: the first attempt saw the next frame still running; skipped on a software adapter, which cannot show
a frame still running). A `DebugLaunch` of a frame carries the frame's own
batch number (taken when the frame is recorded, one per frame that has a debug stage), the batch's own frame number
(`DebugLaunch::frame`, counted from 1 on each `gpu_batch!`, `None` for the reports of every other call) and the index of
the dispatch among the dispatches of the frame's stages, in stage order. The kernel of a fused pair is named
`fused(first+second) ` in front of its generated `module::name`, whose module is a hash (m15.dbgnames). A frame recorded into the caller's encoder and dropped before
`Encoded::submitted` retires the leases of its stages, and a frame reported with a submission that did not carry its
encoder (its epoch word says so) is not read and retires them. A frame nobody waits for loses its reports and prints the
"dropped unread" line. While a `finished()` future that began a read is held and not polled, a `wait` on the same
submission blocks, so drive it to its end or drop it. A spare sync (the merge of a deferred target that `set` runs on
its own before a resize) is a kernel `gpu_batch!` generates, and it stays a plain kernel under the switch (m15.dbg1c):
the batch calls the hook for it too, but that run is a submission of its own that nobody waits for, so a report it
made would be read by nobody (a silent skip, which D240 forbids), and it has no caller-supplied index to fault on (one
thread per cell merges the bins). The syncs in the list of stages and a spare sync that a ticket records at the end of a
frame are the same generated kernel, so they are plain too, although their frame is waited for. The writer stage, which holds the
caller's body, is a debug kernel like any other stage: in a test of a carried target each frame reports its reader and
its writer only (dispatches 1 and 2, the list sync being dispatch 0), the batch numbers run on without a gap, and the
debug buffers return to the pool when the batch is dropped. The kernels that `gpu_batch!` generates for its stages are debug kernels under the switch since m15.dbg1c (the
paragraph on generated kernels below), as are the stages an `Op` prepares with `prepare_list`, as `gust-algo`'s ops do
(a written kernel reaches a stage only through a hand-written `Op`, D111). Frames of `gust-algo` ops ran under the
switch with their buffers leased, but the tests of m15.dbg2b never waited for their submissions, so no report of a
`gust-algo` op was read; `crates/gust-algo/tests/debug_frame.rs` (m15.dbg1c) waits for five frames of a sum, a scan
and a compaction and finds ten clean reports of the frame's own batch number in each. No `gust-algo` op can fault from a
caller's input (every access of its kernels is guarded by the length of the buffer it touches, and the host refuses
buffers of unequal lengths first), so that test plants no fault: what it shows is that the reports were read. Cost, builder-reported on one RTX 5090 over six processes of 20 timed rounds each, on a
machine shared with other work (a measurement, not a promise): the read of a frame's reports, timed alone after the GPU
was idle, was 4 to 8 microseconds per debug dispatch in a frame of 8 stages and 30 to 59 microseconds for a frame of one;
the whole frame (recording, GPU run, copies and read) took 24 to 73 microseconds more per debug dispatch than the same
frame of `debug = "off"` kernels with 8 stages, and 27 to 446 microseconds more with one stage (three of the six
processes were above 183 microseconds, and the spread between processes was wide). With `GUST_DEBUG` unset a frame costs what it did: five alternating runs of each build of
the `hostcost` example and of a frame loop of 1, 4, 16 and 64 stages stayed within each build's own spread. A staged graph takes a debug kernel too
(m15.dbg2c, provisional, D344), in `run`, `dispatch`, `run_indirect` and `dispatch_indirect` nodes, in `execute_graph`
and `execute_graph_timed`: validation counts the hidden buffer, each execution leases one buffer per debug node and
binds it in a bind group of its own (a debug node keeps no bind group from one execution to the next), the copies are
recorded after the last node, and the reports are read after the wait the graph already makes, with one mapping per
execution; a timed graph's `host_elapsed` includes that read. One execution is one batch, and a report's `dispatch` is the
position of its node among the dispatch nodes of the graph, counting the ones with no debug kernel, and its `node` is the `index()` of the `NodeId` the graph returned for that node (m15.graphpos), so the line reads `batch B, node N, dispatch D: ...` with `N` the node's `index()`, transfer nodes counted. A graph with no debug kernel branches before any of this and runs as
it did. A wasm32 build keeps `Error::DebugUnsupported`.

`capture` takes a debug kernel's call too (m15.capdbg, provisional, D344). It launches nothing, so the hidden debug buffer
is not the call's to bind: the call check leaves it out and judges the buffers the call does bind. Every per-binding
check is the launch's own (kind, layout, device, access, length, aliasing). A wrong count is `Error::BindingCount`. No buffer is leased, no
report entry is made and nothing is dispatched. `run_element` and `run_until` then replay the kernel's CPU twin as for
any kernel. A replay of a debug kernel makes no GPU fault report and opens no log scope: a fault that the twin hits
unwinds as a panic through the replay call, and the GPU fault reports of the real launch are the ones
`take_debug_reports` returns. Tests: `crates/gust-wgpu/tests/debug_capture.rs`.

**Capture of texture and sampler kernels (m15.texcap, provisional, D344; D column: none yet, the coordinator adds it).**
`capture` copies every texture a call binds and records every sampler. A kernel with texture or sampler parameters is
captured as a buffer kernel is, and the replay runs the twin's body over the copies. The rules:

- *The copy is whole and exact.* A texture is copied whole at the mip level and array layer the call binds (a
  `GpuSubTexture2d` from `level(k)`, `layer(i)` or `sub(level, layer)`, at that level's own size; a plain texture is
  level 0, layer 0), as the GPU holds it at that moment; a whole chain or array bound to a parameter is refused by
  `capture` as by a dispatch (`Error::TextureSubresource`). The call blocks and is native only. Every texel is
  copied, written or not. The copy sees every submission made before it and never an encoder the caller has not yet
  submitted. An uncleared pooled texture is copied as the GPU holds it (its previous owner's data may be in it); the
  twin's own uncleared texture holds zeros.
- *The carrier of a sampled texture.* `Texture2D<T>` has no format in the kernel, so the twin holds its copy in the
  32-bit format of its texel type: `R32Float` for `f32`, `Rg32Float` for `Vec2`, `Rgba32Float` for `Vec4`, `R32Uint` for
  `u32`, `R32Sint` for `i32`, and the integer vectors likewise. A sampled `Rgba16Float` texture is therefore read with
  `Captured::texture::<Rgba32Float>`; the marker it was bound with gives `None`. The carrier holds the values the GPU
  would load (already rounded by the texture) and does not round again; an edit of the copy is not narrowed to `f16`.
  Like a read-only buffer it is not restored before a run.
- *Storage and write-only textures.* They are held in their own format. The twin rounds a store to that format to
  nearest, ties to even; the GPU's rounding of a store may differ by one `f16` ulp (the RTX 5090 rounds toward zero,
  D391's ledger row), so a replay of an `f16` store can differ from the GPU in the last bit (a D39 difference). The
  pre-call contents (every texel) are kept and restored before every run, like a read-write buffer, so a texel the
  kernel does not write keeps its captured value in the replay. The GPU tests run `StorageTexture2D<R32Float>` and
  `StorageTexture2D<R32Uint>` (read-write) and `WriteTexture2D<Rgba32Float>` and `WriteTexture2D<Rgba16Float>`.
- *Samplers* are recorded as their `SamplerOptions` (`Captured::sampler`) and rebound to a twin sampler of the same
  options. A call the device would refuse is refused by `capture` with the dispatch's error, including a linear sampler
  on a device without `float32-filterable` (`Error::TextureFilter`; a call that binds only 16-bit float textures is not refused,
  as its launch is not, m15.texfilter).
- *What the replay is.* A `load` is exact. A nearest `sample` is exact away from a texel edge; the twin's linear formula
  lies outside the exact contract (D92), so a replay of a linear `sample` can differ from the GPU's within the error
  domain of section 3.5. The twin checks every texel address: a `load` or `store` out of range panics ("index out of
  bounds"), which the GPU run does not (D39: a difference between the twin's checks and the GPU's behaviour is a
  documented limitation). A signaling-NaN `f16` texel becomes quiet in the twin's copy.
- *Refusals.* A texture without `COPY_SRC` (only an adopted texture can lack it) is `capture::Error::Read` carrying
  `Error::TextureCopyUsage { operation: "capture", missing: "COPY_SRC" }` and a hint, raised before that texture's
  copy is encoded (a parameter declared before it may already have been copied), never skipped and never replaced by
  zeros. A texel type that does not match the format of the bound texture is `capture::Error::Twin` carrying
  `cpu::Error::ElementType`, never a zero texture.
- *The bound that tightens.* The generated `capture` of a texture kernel now needs `CaptureTextures` (and
  `CaptureSamplers` when it has a sampler) of the device, where it needed `CaptureDevice` and returned an error before.
  This is the one signature change; a buffer-only kernel keeps the `CaptureDevice` bound and its expansion is unchanged.
- *The `pixel` shape.* A `pixel` kernel has the linear twin harness, so `capture` is generated for it like any other and
  replays the body per element on the CPU, with no rasterizer in the loop.

Tests: `crates/gust-wgpu/tests/capture_textures.rs` (the GPU against an independent host reference, with the twin beside
each) and, under `GUST_DEBUG=1`, `crates/gust-wgpu/tests/debug_capture_textures.rs`. Measured on the RTX 5090 (Vulkan)
only; the Radeon 890M half is owed.

**Limits of this slice.** A kernel built with `GUST_DEBUG=1` runs on a native device only. It has no split variant, so a
launch past the device's per-dimension workgroup limit is refused as for any kernel without one. A `grid` kernel only; a
kernel that already has eight storage buffers is refused (GUST-E0762) because the buffer would be the ninth; export mode
refuses a kernel with an assert (GUST-E0763) until its record has a layout. A fault in a helper is not reported:
`gpu_assert!` stands in the kernel body (GUST-E0761). The body of a `par_for!` is a kernel body (m15.dbg1d): an assert
there is checked and reported like one in a written kernel, and with `debug = "off";` in front of the loop the kernel
stays a debug kernel with the assert's own site only (the clause removes the automatic checks, never an assert the
user wrote). Such a kernel keeps every limit of a debug kernel listed here (GUST-E0762, export mode GUST-E0763, the
release-profile and strict-profile refusals); the way out is to remove the assert or log or to build without
`GUST_DEBUG`. In a closure inside that body it is GUST-E0761 as in a written kernel, and in an expression position
GUST-E0313. The closure of a `gpu_task!` and a stage of a `gpu_batch!` are kernel bodies too (m15.dbg1s, provisional,
D344): an assert or a log there is a statement of the generated kernel, in a free stage, in either closure of a fused
pair, in a counted stage, in an in-place stage and in the writer of a deferred target, with the verdicts of the
validator the same with the switch on or off. Every pass that reads a stage body (the captures, the lowering of the
index forms, the in-place and scatter rules, the fusion scan and the chain rewrite) reads the arguments of the call
through one helper, so a handle that only an assert names is a capture of the stage (with the switch unset too: the
stage then binds a buffer its Slang never reads, so its Slang and content key differ from those of the stage without
the call) and a read of it at another index can stop a fusion, with the switch on or off (the CPU twin runs the call
either way). A call the helper cannot parse stops with GUST-E0760 or GUST-E0775, never with "no reads". A stage
with `debug = "off";` and an assert stays a debug kernel with the assert and log sites only. The kernel the sync of a
deferred target runs is the macro's own and holds no user body. The condition text a fault reports is the lowered form
of the stage (a pair index `px[(x, y)]` reads as its flat index, a chain read as its local): a known limit of the
report, as the text is printed from the tokens the kernel was generated from. A pixel kernel with an assert is
refused by the shape classifier as GUST-E0723 in both builds; the emitter keeps its own refusal (GUST-E0761) as a
defence, which no source reaches through `#[gpu_module]`. In an instance of a generic kernel (section 19) each of these
errors names the instance, its generic kernel and its type map. Known limit (m15.dbg1c, D column: none yet, the
coordinator adds it): the deferred sync kernel of a `gpu_batch!` stays plain under the switch, so a fault inside a sync
(only a GUST bug could cause one) is not reported.

**Automatic index and divisor checks (m14.g3fault, provisional, D344).** With `GUST_DEBUG=1` a kernel is also checked
without any assert: each indexed access of a storage buffer (`buf[i]`, read, write, compound or atomic) records
`GUST-R0001` when the index is not below the buffer's length, and each integer `/`, `%`, `/=`, `%=` and `rem_euclid`
whose divisor is not a literal records `GUST-R0002` when the divisor is zero (a component of a vector divisor counts).
Both are record, then run unchanged (D240): nothing is skipped or clamped, so the access and the division run as the GPU
runs them, and the kernel writes what it writes without the check. The records share the buffer, the 16-record capacity
and the counting of GUST-R0003; a record's kind is word 4 and its two arguments (index and length) are words 5 and 6 (`DebugFault::args` has those two; word 7 is reserved). With
the switch unset nothing changes: no Slang, no binding, every golden and record as before. The facts of the limits:

- Texel checks (m15.texelchk, provisional, D344). A `load` or `store` on a texture parameter of a compute kernel, with the
  texture named as a bare parameter, is a site: the texel `(x, y)` is compared with the width and the height the
  prologue reads from `GetDimensions` of the bound view (the level or layer the host bound, at its own size), and a
  coordinate outside records `GUST-R0001` with the first failing axis: `index` is `x` and `length` the width, or, when `x`
  is inside, `y` and the height. It is record, then run, as for a buffer (D240): the access runs as in release, which
  the ledger row KM-12 measured as a load that returns 0 and a store that changes no texel (one format, one adapter;
  unspecified by WGSL). The twin panics at the first one with both coordinates and the whole extent ("index out of
  bounds: the texel is (4, 0) but the texture is 4x2"), so the twin stops at the first and names both axes while the
  GPU keeps running and names one axis per fault (D39; a difference, not chased). `sample` is not checked (it takes
  normalised coordinates and an address mode). A pixel kernel has no debug buffer, so its texel accesses are not
  checked, and they are not sites for the GUST-E0765 refusal either. The text of the site is the call as its tokens
  print, so the fault names the call and the Rust position of the call. A texture kernel with a `load` or a `store` is a
  debug kernel under the switch, so a compute kernel that had no other site now takes the hidden buffer and its binding
  (and is refused with GUST-E0762 when its storage buffers leave no binding); with the switch unset nothing changes.
- Divisor checks reach the helpers, methods and closures that a kernel can reach (m14.helpers1, provisional, D344). An
  integer `/`, `%`, `/=`, `%=` or `rem_euclid` with a divisor that is not a literal, in a helper function, a method of an
  `impl` (a trait impl and a generic helper included), a closure, or a helper of a shared `lib` module, records
  `GUST-R0002` like the same division in the kernel's own body. An access of a storage buffer cannot stand in a helper
  (D154), so a helper has divisor sites only, and an array parameter of a helper is never index checked.
  `gpu_assert!` still cannot stand in a helper, a method or a closure (GUST-E0761). The generated kernels of `par_for!`,
  `gpu_task!`, `gpu_batch!` and `#[map]` are the exception below (the body of a `par_for!` may hold an assert, m15.dbg1d).
- How a helper knows the element: a kernel with a helper site declares a private global `static uint3 __gust_element;`,
  and its entry stores the invocation into it before any statement. A helper's check reads that global. A kernel with no
  reachable helper site declares neither: its Slang is what it was without this feature, byte for byte, and with the
  switch unset nothing changes at all. The fault names the helper's own line and column and the element of the
  invocation that ran it, not the line of the call; the call chain is not recorded (a later slice may add it). The
  helper's sites are numbered before the kernel's own, so the site ids of a kernel that reaches a helper site are shifted
  by the number of helper sites against the build without the feature.
- Which helpers count: the reader takes every function whose name appears as an identifier in the kernel's tokens, a
  `gpu_assert!` condition and a `gpu_log!` argument included, then the same in every function it reaches. It is a superset
  on purpose, and the real call graph may not reach a function that the reader missed (the macro stops otherwise, so a
  call form never turns into a silent skip). The price is a false hit: a local variable that is named like a helper makes
  its kernel a debug kernel, with an extra buffer. The messages of GUST-E0762 and GUST-E0765 name the helper and the line
  that made the kernel a debug kernel, so the false hit shows. A helper that no kernel reaches does not make a kernel a
  debug kernel; in a kernel that is one it is instrumented but never runs.
- A differentiable helper (`#[differentiable]`) is instrumented too: its float check is a differentiable call. The
  gradient of the helper's output is the same bit for bit with the checks on and off (builder-reported, measured on the
  RTX 5090 by
  `the_gradient_of_a_differentiable_helper_is_bit_equal_with_the_checks_on_and_off` on one function and 256 inputs). In
  a backward pass the helper's primal part may run twice, so one zero divisor there may take two of the 16 record slots;
  that case is not tested. The macro does not generate a gradient kernel yet, so the test writes the `bwd_diff` kernel by
  hand.
- The first-element rule is a claim of one test, not a general rule (D39): on the input of
  `the_lowest_faulting_element_of_a_helper_is_the_one_the_cpu_twin_stops_at` the lowest element the GPU records is the
  element at which the CPU twin panics. The GPU records every fault and promises no order.
- `i32::MIN / -1` is not checked in a helper either (see below). A helper's division by a literal is not a site.
- A `lib` module's helper is checked in each importer's kernel that reaches it. The site names the file of the helper's
  own span in the recorded form, so a lib in another file is named by that file; a lib in the test file of a kernel is
  named by that file (the GPU test runs a lib in its own file only; the other file is a macro test). A `lib` module
  itself has no kernel and writes no debug facts. An importer's own kernel is a debug kernel like any other under the
  switch (`an_importer_kernel_of_a_shared_module_reports_its_own_assert` and
  `a_zero_divisor_in_a_lib_helper_reports_the_libs_own_line` of `tests/debug_assert.rs`). `GUST_DEBUG=1` with an export
  is still GUST-E0763.
- The kernels that `par_for!`, `#[gpu_fn]`, a standalone `gpu_task!` and the stages of a `gpu_batch!` generate are debug
  kernels under the switch (m15.dbg1a, m15.dbg1b and m15.dbg1c, provisional, D344;
  owner D240): they are checked like a written kernel, so every indexed storage access and every non-literal divisor in
  the body is a site, and so are the scaffold's own accesses (a map kernel's input reads and output stores are in bounds
  by construction and can fire only on a GUST bug; they are checked, with no exemption (the syncs of a `gpu_batch!`
  excepted, see the frame stages above)). A `#[gpu_fn]` function is a
  helper of its generated module, so its divisions are helper sites that name the function's own line. A fault in the
  body names the user's file and line (the body's own tokens); a fault in the scaffold is reported with the generated
  expression as its text (`__gust_out[__gust_j]`, pinned by a macro test that reads the site) and, inferred from the
  spans of the generated tokens and not tested, the line of the macro call (a scaffold fault fires only on a GUST bug).
  The element is the dispatch-thread id (in a counted `gpu_batch!` stage the launch is indirect and its grid is two
  dimensional, so the element is the grid id and not the row; inferred from the launch, not tested). A fault is not an error: `launch` and `map` still return `Ok`, and the reports wait on the device the call ran
  on (`gust_wgpu::default_device()` for `launch_default` and the map calls without a device); `map_async` blocks inside
  `submit` under the switch, as a debug `submit_batch` waits and reads before it returns. The opt-out is `debug =
  "off";` in front of the loop of a `par_for!` and `#[gpu_fn(debug = "off")]` (also inside a `#[gpu_module]`); with the
  switch unset the generators emit exactly the tokens they always did, `debug = "off"` included, so the clause changes
  nothing there. A malformed clause is GUST-E0764 in both builds. GUST-E0762, GUST-E0763 and GUST-E0777 name the
  generator's spelling (an inert marker the generator adds under the switch and the module expansion removes: it is in
  no Slang, key, record or rustdoc). The text of the const assert (release profile) names it too, and a second
  compile-time check beside the strict-profile check names the opt-out (`gust::profile`'s own text is unchanged; emitted
  only where the kernel's own `require_artifact(false)` is, so it fails only where that already fails); for a written
  kernel with a `gpu_assert!` or `gpu_log!` those two texts leave the opt-out out, because `debug = "off"` does not stop
  such a kernel being a debug kernel. The texts of `Error::DebugPath` and `Error::DebugUnsupported` name the generator
  spellings too. A standalone `gpu_task!` is the same kind of kernel (m15.dbg1b): `debug = "off";` in front of its shape
  is the opt-out, its errors say to add it in front of this `gpu_task!`, and its reports are read in `Task::dispatch` or
  in the future `Task::submit` returns, before the values come back (its host path is `submit_batch_read`, so a task
  under the switch takes the extra staging read of a read-back batch). A fault is not an error there either: the task
  returns its values and the reports wait on the device it ran on. A stage of a `gpu_batch!` is the same kind of kernel
  (m15.dbg1c): `debug = "off";` in front of the stage's extent is its opt-out, its errors say to add it in front of
  this stage of the `gpu_batch!`, and its reports are read when its frame's submission is waited for (see the frame
  stages above). The rules that are particular to a batch, all under the switch only (with it unset every expansion
  is the one it always was, and no decision of the grouping changes):
  - Two stages that the grouping would join into one kernel are joined only when both have the same debug setting. A
    checked stage beside an opted-out one runs as two kernels, and only the checked one reports; the grouping's
    decision line says so ("the two stages of a fused kernel have one debug setting under `GUST_DEBUG=1`").
  - The hidden debug buffer is one more storage binding. A fused pair that would need a ninth binding under the
    switch is not fused (the decision line says "binding cap", as it does without the switch) and is not GUST-E0762;
    a single stage that needs a ninth binding is GUST-E0762, which says to put `debug = "off";` in front of this stage
    of the `gpu_batch!`.
  - The syncs a batch generates (the list's and the spare one) stay plain kernels; see the frame stages above.
  - Export mode (`GUST_EXPORT_DIR`) refuses a checked stage as GUST-E0763 like any kernel with checks, and GUST-E0777
    names the same opt-out, both in the spelling of the `gpu_batch!` stage.
  - The count of a counted stage is one element when the batch is built, and a frame resized to an empty count buffer is refused before
    anything runs (`NotCount` at build, a device error at the resize), so the args kernel of a counted stage cannot be
    made to index past its count from a caller's input. The args kernel and the counted kernel are the dispatches 0 and
    1 of the stage and report clean, also for a count above the capacity (which is clamped).
  - `crates/gust-algo/tests/compact_split_flags.rs` has two kernels that need nine and eight storage buffers (the limit
    test of D280); both say `debug = "off"` since m15.dbg1c, because under the switch the debug buffer would be one
    more. This is the only change to `gust-algo` and it is in a test file.
  - Cost of the checks in a frame of eight chained stages of `par_for!`-g1's shape (six dependent table reads, a
    neighbour read, two divisions by a table value), builder-reported on one RTX 5090 on a machine shared with other
    work (a measurement, not a promise): the frame's device time from hardware timestamps, the median over three
    processes of the median of three repeats of 20 timed rounds, against the same frame with every stage opted out, was
    24.8 against 22.5 microseconds at 256 elements (ratio 1.10), 34.6 against 36.4 at 2^16 (0.95) and 73.1 against 71.2
    at 2^20 (1.04); the worst single process cell was 1.106. The number of reports (eight) and their cleanness were
    asserted, and the two frames' outputs were equal. The copies of the debug buffers and the read are outside that
    time; see the host costs above.
  A kernel with a `gpu_assert!` keeps the assert's own check either way.
- Known downsides of a debug `par_for!`, standalone `gpu_task!` or `#[gpu_fn]` kernel (m15.dbg1a, m15.dbg1b, owner proxy
  ruling 3.1 and the Q14 follow-up; all loud, none silent): a release-profile build (`debug-assertions` off) fails to
  compile through the const assert; a `par_for!` or `gpu_task!` with eight or more storage buffers is GUST-E0762; export mode (`GUST_EXPORT_DIR`) is GUST-E0763; a wasm32 build
  fails at run time with `Error::DebugUnsupported`; a precompiled or strict-profile build (`GUST_PROFILE` native or web)
  fails to compile, because a debug kernel has no precompiled artifact (its content key is its own, and export refuses
  it). The gate that checks precompiled builds runs with the switch unset. Each text names the opt-out or unsetting
  `GUST_DEBUG`. A program that worked under the switch before can therefore start failing, loudly, at one of these.
- A `pixel` kernel cannot be instrumented: it has no debug buffer. Under the switch a `pixel` kernel with at least one
  check site, one in a helper, a method or a closure that it reaches included (the message then names the helper and
  its line), is GUST-E0765, naming `debug = "off"` (D240: never a silent skip); with the option it builds as a plain
  kernel, and one with no site builds as the kernel of the build without the switch. The write of the output at the
  kernel's own index, which the shape requires (D120), is not a site: it is in bounds by construction, because the host
  refuses a pixel read-write output whose length is not exactly the call's element count (D127). Every other index of
  a storage buffer, and any divisor that is not a literal (the macro sees no types: in a grid kernel a float
  division is wrapped but never records a fault), is a site. The error is raised in a CPU-target build too (a compile-time switch). A
  `gpu_assert!` in a `pixel` kernel is refused as before (GUST-E0723, section 20 above).
- Not checked either: an index into a local, a workgroup or a uniform array, and the inner index of `buf[i][j]`. A
  `buf[i] = [e; N]` over the repeat limit checks `i` once for each of the `N` stores, so one site can record up to `N`
  faults of one element.
- `#[kernel(.., debug = "off")]` removes the automatic checks of one kernel (GUST-E0764 for any other form) and is
  without effect with the switch unset; it also leaves the helpers the kernel reaches plain. A kernel that already has
  eight storage buffers is GUST-E0762 under the switch, and the text names `debug = "off"` when the kernel has no
  assert, and the helper and its line when the kernel is a debug kernel only through a helper site.
- Cost of the helper checks (builder-reported, one RTX 5090, GUST_DEBUG=1 against a plain build of the same kernel, median
  of three, not a promise): a kernel with 13 sites that include a helper, a method and a closure ran 1.22 at 2^20
  elements, about 0.99 to 1.11 at 2^16 and 256 elements (the numbers 2^20, 2^16 and 256 count elements, that is, the
  invocations of one dispatch); a deliberately heavy kernel (an 8-trip loop over a three-deep helper
  chain, one division a level) ran 1.35 to 1.56 at 2^16 and 256 elements, and 0.77 to 0.81 at 2^20 where the plain
  kernel was the slower one, which the lane did not explain: a rerun with the pair's creation order swapped gave the
  same 0.81 and 0.77, and the WGSL text of each kernel is byte-identical across the two runs, so neither the order nor
  a changed text is the cause. The pair diff was run too (the debug and the plain WGSL of `update_deep`, dumped through
  `GUST_COST_WGSL_DIR` of `debug_cost`): the debug text adds the debug buffer, the record and check functions, the
  element global, a check call before each division and each buffer access, and the same loop and division functions
  otherwise; it showed no cause of the inversion, which stays unexplained. The switch is for debugging, not for timing.
- A kernel is a debug kernel when its emission found a site: one whose only candidates are a literal divisor or a
  literal `rem_euclid` argument gets no buffer. The macro sees no types, so a float division is wrapped like an integer
  one (and makes its kernel a debug kernel), but the float check records nothing: a float division is not a fault.
- `i32::MIN / -1` is not checked. A negative signed index is reported as its `u32` value. A literal divisor is not
  checked.
- Recording, then running the access, is safe only because wgpu's own run-time checks keep an out-of-bounds access
  inside its buffer. On a device opened with `DeviceOptions::unchecked_kernels` (D339) the access after a GUST-R0001
  record is undefined behaviour; do not use the switch with that option.
- Not tested: automatic checks in a subgroup kernel. A subgroup kernel needs a `dev+subgroups` profile, the
  `debug_assert` test crate builds under the default one (the kernel is GUST-E0744 there), so that case is uncovered. A
  workgroup barrier kernel with checks is tested and runs.
- The CPU twin is unchanged: it panics on an out-of-bounds index or a zero divisor as Rust does, while the GPU runs on
  with a value the hardware defines. That is the documented edge-case difference of D39, not something to match.
- A kernel with checks is a debug kernel, so every launch path that refuses a debug kernel refuses it
  (`Error::DebugPath` text names the paths and `debug = "off"`; a batch call with the wrong number of bindings is
  `Error::BindingCount` over the caller's own parameters, the hidden one not counted, m15.dbgbind), and export mode
  refuses it (GUST-E0763). A kernel with a `gpu_assert!` stays a debug kernel with `debug = "off"`: the option removes
  only the automatic checks.

**An indirect count above the device limit (m15.indcheck, provisional, D344).** The host never sees the three
workgroup-count words of an indirect launch, so in a release build nothing checks them. With `GUST_DEBUG=1`, a launch of
a kernel that has a debug descriptor (`KernelDescriptor::debug`) gets one extra compute pass of one thread, recorded in
the same encoder directly before the kernel's own pass: it reads the three words the launch will read (the same bytes,
from the same offset) and, when any is above the device's per-dimension workgroup limit, records one launch fault in the
kernel's report, `GUST-R0006`. It covers `encode_dispatch_indirect`, a staged graph's `run_indirect` and its
`dispatch_indirect`; all three go through the one check. The check records and does nothing else: no clamp, no refusal.
The launch runs as in release, so where wgpu validates indirect calls (`InstanceFlags::VALIDATION_INDIRECT_CALL`, the
default) it zeroes the dispatch and the report says why, and where it does not the behaviour is wgpu's undefined one
and the report still shows the fault.

- **The limit** is the device's own `limits().max_compute_workgroups_per_dimension`, as the device reports it. A device
  lowered with `with_limits` reports against the lowered number (the launch itself is never bound by it), and a device
  GUST adopted reports against the limits its caller asked for.
- **The record.** A record of the shared fault buffer (the 16 records and the cursor of word 3 are the kernel's own, so
  the capacity, the dropped count `GUST-R0005` and the `COUNTER_LIMIT` rule are shared with asserts and automatic checks)
  with the site word `0xFFFFFFFF` (`gust::debug::LAUNCH_FAULT_SITE`, no site), the three words read in words 1 to 3, the
  kind 3 (`gust::debug::KIND_INDIRECT_COUNT`) in word 4 and the limit in word 5. The layout `VERSION` stays 1: a kernel
  never writes kind 3, and a host that does not know it already rejects the record. The WGSL of the check is
  hand-written (`shapes/indirect_check.wgsl`), made once per device on the first debug indirect launch, and a unit test
  holds its constants to those of `gust::debug`.
- **What the host gets.** `DebugReport::launch_faults` (`LaunchFault::IndirectCount { words, limit }`, no site and no
  element). The fault counts in `attempts`, `is_clean()` is false, the headline says `fault(s)`, and the text has one
  line before the site faults: `GUST-R0006 indirect workgroup count above the device limit: read (x, y, z), limit L, at
  the launch`. The CPU twin never has one; a report has a text form only (no JSON form of a `DebugReport` exists).
- **Which kernels are checked.** A kernel is checked when it has a debug descriptor. Without `GUST_DEBUG=1` none is.
  Under the switch a kernel has none when it has `debug = "off"` and no `gpu_assert!` or `gpu_log!` of its own, and when
  the debug build found no check site in it at all (no index into a storage buffer, no division by a value that is not a
  literal, no assert, no log). A `debug = "off"` kernel that keeps a `gpu_assert!` or a `gpu_log!` has a report buffer
  and is checked. A kernel with no descriptor records exactly what it recorded before: no pass, no buffer, no pipeline.
- **The cost and the counts.** One pass, one bind group and a 16-byte uniform per debug indirect launch, on first use one
  pipeline per device. The pass takes no timestamp of its own and is not part of a graph's `dispatches`,
  `indirect_dispatches` or `workgroups`; in a timed graph a check that sits between two stamped passes lies inside the
  span, so the span of a debug graph can include it. `batch_passes_recorded` counts it as one pass. It never submits.
- **Not covered.** The indirect launch of a counted stage of a `gpu_batch!` (GUST writes and bounds that count itself,
  m15.cntlimit). Native only, as the three launches are.

**A condition with a side effect.** The condition is meant to be a pure test. If it has an effect (an atomic call), the
twin runs it always (`assert!` evaluates its condition), the GPU build with the switch off never runs it, and the GPU
build with the switch on runs it. The GPU result then differs from the twin's in the same build, and the two GPU builds
differ from each other. This slice does not refuse it; D39 allows a documented difference, and this is that
documentation. Write the effect as a statement before the assert and test the value it left.

**What a condition may be (m14.g3a2).** Both builds accept exactly the conditions the switch-on emitter accepts. The
validator runs the emitter's own check on the condition of every `gpu_assert!`, with the switch on or off, so a
construct the emitter has no lowering for is refused with the same code and text in both builds: a block, whatever it
holds (`gpu_assert!({ let y = x + 1u32; y < 4u32 })`, a statement macro inside it included), an `if` that gives a value
and a comparison of arrays (a local, a constant, a field or, under the `spirv-route` guards, a `Workgroup<[T; N]>`
parameter) are GUST-E0811 with the switch off as well, where before a block was accepted and ran on the twin only.
Without the guards the macro refuses a comparison of a `Workgroup<[T; N]>` parameter in neither build, and slangc does.
A macro as the whole condition is the validator's GUST-E0313 in both builds. A `return`, a `break` or a `continue` that
leaves the condition (`gpu_assert!({ if c { return; } true })`) keeps its own
text, GUST-E0760, in both builds: its meaning on the twin (a return from the kernel or a jump in its loop) has no
counterpart on the GPU. A `break` or `continue` in the iterable of a `for` or the test of a `while` belongs to the
code around that loop, so it leaves the condition. A loop or a labelled block written inside the condition keeps its
own jumps, and a closure, an `async` block or a nested item keeps its own `return`; the condition is then judged by the
emitter's check like any other (a block that holds them is GUST-E0811).

**`gpu_log!` (m14.g4log, steps 2a to 2d, D369; provisional, D344).** `gpu_log!("cell {u} at {f2}", cell, position);` is a
statement of a kernel body that records one formatted line under `GUST_DEBUG=1` and runs on, like `gpu_assert!`
(D238, D240: a bounded `printf`-style log read back by the host).

- **Where it is allowed.** In the body of a grid (`compute`) kernel, anywhere a statement may stand, an `if` or a `for`
  included, and in the body of a `par_for!` (m15.dbg1d). In a helper function, a method, a closure, or the closure of a
  `gpu_task!` or a stage of a `gpu_batch!` it is GUST-E0776, with the switch on or off (a helper is emitted before the debug declarations, so a
  log there would have no buffer; D240 says an explicit request is never silently skipped). In a `pixel` kernel the
  shape classifier refuses the kernel first, as GUST-E0723, in both builds. A kernel with a `gpu_log!` and nothing else
  is a debug kernel under the switch, also with `debug = "off"` (the option removes only the automatic checks), and it
  counts against the eight storage buffers (GUST-E0762, whose text names removing the macro) and is refused in export
  mode (GUST-E0763).
- **The form.** One string literal, then one argument for each hole. The holes are `{u}`, `{i}`, `{f}` and `{x}` (one word
  each: `uint(e)`, `asuint(int(e))`, `asuint(float(e))`, and `uint(e)` shown in hexadecimal) and the vectors `{u2}`,
  `{u3}`, `{u4}`, `{i2}`, `{i4}`, `{f2}`, `{f3}`, `{f4}` (that many words; there is no `{i3}`, `gust::math` has no `IVec3`).
  `{{` and `}}` are braces. A line carries at most four argument words in all. The macro sees no types, so the letter
  names the conversion; a letter that does not fit the argument is a value conversion, and one that slangc cannot make
  is slangc's error. A malformed form (no format, a format that is a name or `concat!`, a bad hole, a count that does not
  match, more than four words) and an argument that calls a barrier or subgroup operation or leaves itself with
  `return`, `break` or `continue` are GUST-E0775, with the switch on or off. The arguments are ordinary expressions of the
  kernel, judged as a `gpu_assert!` condition is (an index or a divisor in one is a check site of the switch-on build).
- **Switch unset: nothing.** No Slang, binding or table line; the kernel is byte for byte the kernel without the statement.
- **Switch on: record, then run unchanged.** The line is one record of 8 words: the log site, the element (`x`, `y`, `z`)
  and the four argument words. A kernel with a `gpu_log!` leases a larger debug buffer than a plain debug kernel: after
  the 16 fault records it holds 4096 log records (32,904 words, 131,616 bytes, against 136 words) and its own cursor in
  header word 4, so a log never pushes a fault out of its records or the other way round. The first 4096 lines by
  atomic arrival are kept and every line is counted, with no early-out and no approximate count: the cursor stops at
  2^31 as the fault cursor does. The GPU gives no order of arrival; "the first lines" is never claimed.
- **What the host gets.** `DebugReport::logs` (`DebugLogLine`: the site, the element and the four words, with `text()`
  formatting by the hole letters: `{u}` decimal, `{i}` as an `i32`, `{f}` as an `f32`, `{x}` as `{:#x}`, a vector as
  `(a, b, ..)`), `DebugReport::log_attempts` (the lines counted, 0 without a log) and `has_logs()`. `is_clean()` stays
  about faults only. The lines of one dispatch are sorted by element, then site, then argument words, never in GPU order, and
  the report prints each as `<file>:<line>:<column>: element (x, y, z): <text>` after the fault lines. A dispatch that
  logged more than 4096 lines ends its report with `GUST-R0004 log lines dropped: N (capacity 4096)`, N being the
  attempts minus the lines kept (`at least N` when the cursor reached its limit). `DebugReport` is `#[non_exhaustive]`
  since this change, which breaks a downstream struct literal or exhaustive pattern. `decode_with_logs` reads a buffer
  with a log region and the kernel's log sites (`KernelDescriptor::debug_logs`); a buffer whose log region is missing or
  shorter than its header claims, or a record that names a site the kernel does not have, is a decode error, never an
  empty report.
- **Fault overflow.** The fault records past the 16 kept are counted and reported as `GUST-R0005 faults dropped: N
  (capacity 16)` (it replaced "(N more not recorded)", which had no code); `at least N` at the limit. The headline of a
  report says "assertion failure(s)" only when no fault was dropped and every recorded fault is an assert (a dropped
  fault may have been an index or a divisor fault, and its kind is not recorded); any other report says "fault(s)".
- **The cost.** A log lease is a 131,616-byte buffer, which the pool rounds up to its 262,144-byte class, and every
  frame of a batch with a log lease creates one unpooled staging buffer of the leases' bytes (131,616 bytes for each log
  lease) for the read-back, where a plain debug lease is 544 bytes. Measured on the RTX 5090 at 2^20 elements
  (`bench/graph-overhead`, `debug_cost log`, hardware timestamps, repeated runs): a kernel with 13 automatic sites that
  never fire takes 258 us for a batch of eight dispatches; the same kernel with one `gpu_log!` per element (one cursor,
  every invocation adds to it, 4096 lines kept) takes 670 us, 2.6 times as long (2.0 times for one dispatch); with the
  log reached by one invocation in 64 it takes 349 us, 1.37 times (1.2 times for one dispatch). The host read of a log
  lease adds to that. At 256 elements it is about 80 to 130 us per log dispatch whatever the line count. At 2^20
  elements, in a prepared batch of eight, it is about 0.4 to 0.7 ms per log dispatch (the figure moved between runs by
  more than the 10 % first seen), with a line from every invocation and with one in 64 alike once the decode sort is
  unstable (before that change one in 64 cost about 0.9 to 1 ms). The measured cause is the host decode of the 4096
  kept lines (`decode_with_logs` alone: about 0.33 ms at 2^20 elements, 0.01 ms or less at 256), not the kernel; the
  decode, the copy and the map are not otherwise separated. See the decision row.
- **On the twin (step 2d).** Under `GUST_DEBUG=1` the twin of a kernel that has a `gpu_log!` records its lines in a
  bounded sink and keeps one report for each launch on its `CpuDevice`; `CpuDevice::take_debug_reports()` returns the
  reports of this device since the last call, oldest first (the list is emptied), as `HeadlessDevice::take_debug_reports`
  does for the GPU. The report is the GPU's: the same `DebugReport`, the same `logs`, `log_attempts` and text, the same
  4096-line bound with the rest counted and the same `GUST-R0004` line. It has no fault: the twin's `gpu_assert!` and
  automatic checks are Rust panics, as above. The twin is sequential, so the lines kept are the first 4096 in element
  order; the GPU keeps the first 4096 by arrival, which no rule fixes. **The two agree line for line (text and order)
  when no more than 4096 lines are logged and the kernel is race-free** (each element logs values that depend on that
  element only); past 4096 lines only the counts and the R0004 line agree. The line's site is found by its line and
  column in the kernel's log table, and a `gpu_log!` that is no site of the kernel (written inside another macro, or in
  a capability variant's body that the GPU build does not use) panics the twin with a message naming it, never a silent
  skip. The twin runs the portable body (the body whose `requires` set is empty), so both the decision to open a scope
  and the log table come from the portable body, whatever body the GPU build selects: a kernel whose own body needs a
  capability and has no log, with a portable variant that logs, has lines on the twin; a kernel whose portable body has
  no log has none, even if another body logs. The unknown-site panic therefore guards a state the expansion cannot
  produce. A hole converts its argument as the device does (`{u}` of a float is `uint(e)`, `{f}` of an integer is
  `float(e)`); a float outside the integer's range, and an integer past 2^24 shown as `{f}`, are D39 edge cases. The
  process keeps at most 256 finished reports, dropping the oldest first;
  `CpuDevice::debug_reports_dropped()` says how many of a device's were dropped. With the switch unset the twin opens no
  scope, and `gpu_log!` emits nothing: it behaves as before, and `take_debug_reports` returns an empty list. A kernel
  without a log site in its portable body opens no scope under the switch either. A kernel with one opens a scope per
  launch and writes a thread-local element per invocation; each `gpu_log!` call that runs first reads one process-wide
  counter of open scopes (a relaxed load, before any thread-local access) and returns when it is zero, so a
  `gpu_log!` called outside a launch (host code) does nothing, and the arguments are still evaluated. A report kept
  after a twin panic shows the lines logged before the panic and reads "no fault recorded", because the panic is not a
  fault of the report. The twin stops counting attempts exactly at 2^31, where the device can overshoot it by
  concurrent arrivals (a D39 edge). A replay of a captured call (`Captured::run_*`) opens no scope, so a `gpu_log!`
  in its body records nothing: the captured copy keeps its CPU device private, so a report could not be reached.
- **On the twin, the arguments.** `gpu_log!` is a call on the host: it evaluates its arguments. Because it is a call, **the host twin always evaluates the arguments of a
  `gpu_log!`, while the GPU evaluates them only when the build has `GUST_DEBUG=1`** (with the switch off the statement
  emits nothing, the arguments included). An argument with a side effect (an atomic call, say) therefore differs
  between the twin and the GPU, and between the two GPU builds, the way a `gpu_assert!` condition does (above). The
  validator does not refuse it yet; D39 allows a documented difference, and this is that documentation. Write the effect
  as a statement before the log and log the value it left.

### The step-through view of one element (m15.t1, D238, D240; provisional, D344)

`Captured::trace_element(id)` runs one invocation of a captured call on the CPU twin and returns an `ElementTrace`: the
statements it ran, in order, each with its file, line and column and what it did. It is the view "of one element through
the CPU twin" that D238 asks for, in text and JSON as D240 asks. It exists only under `GUST_DEBUG=1`.

- **What is built.** With the switch on, in the builds that have `capture` (a test build, or `--cfg gust_dual`; never the
  `cpu` profile), the module holds a second copy of the kernel's portable body, `__gust_trace_<kernel>`, with a call into
  `gust::trace` after each traced statement, and the capture holds a replay of it. The ordinary twin, the shadow function
  and every Slang text are untouched; with the switch unset the expansion has no trace of the trace (a macro test pins it).
  `trace_element` runs the copy on the calling thread and changes the captured read-write buffers as `run_element` does.
  Without the switch it returns `ReplayError::NotTraced`.
- **What is traced.** A `let` (every name it binds, ident and tuple patterns, with its value), an assignment or compound
  assignment to a local or a field of a local (the place's new value), a store `buffer[index] = value` or
  `buffer[index].a.b = value` (the index, the field path and the value stored, each operand evaluated once, the right
  one first as Rust does for scalars; for a compound assignment the element's or field's new
  value; for a compound store through a non-primitive `AddAssign`, Rust evaluates the place first while the traced copy
  evaluates the right side first, which shows only if both sides have side effects), the value of an `if` or `while`
  condition, the arm that a statement `match` took (after its guard, named by the
  matched expression and the arm's pattern as written), the loop variable at the start of each `for` iteration, a `return`
  (with its value), `gpu_assert!` (the condition's value; the macro then runs as written, so a failure panics with the
  twin's own message) and `gpu_log!` (its format with each hole filled by the argument's value in the trace's spelling, not
  converted by the hole's letter: a `{x}` hole shows decimal, an `{f}` hole of an integer shows the integer; a replay
  opens no log scope, so a trace is where the lines show). The blocks inside a `block`, `loop`, `if`, `else if`, `while`,
  `for` and `match` arm are walked. The condition of a `gpu_assert!` and the arguments of a `gpu_log!` are evaluated
  twice in the traced copy (once for the event, once by the macro); keep them free of effects. A texture store `texture.store(x, y, value)` (a method named `store` with three arguments on a single name; the walker sees
  tokens, not types) records the texel and the value stored, the operands evaluated once in the order written.
- **Value spelling.** A scalar as `Debug` (`3` and `3.0` differ; a float is the shortest text that reads back the same,
  `NaN` and `inf` as Rust prints them), a math vector or a tuple as `(a, b)`, an array as `[a, b]` with at most its first
  16 elements (a longer one ends `... (N total)`; the 16 is a choice, not a measurement), a struct as `Name { field: value }`
  in declaration order (a tuple struct as `Name(a, b)`), an enum as its variant's name, anything else as `<not shown>`
  (chosen by autoref specialisation, so a type never breaks the build). The structs and enums of a `#[gpu_module]`,
  and the types that derive `GpuStruct` or `GpuEnum`, get an impl of `gust::trace::TraceValue` under the switch, so
  the type prints wherever a traced kernel holds it. Today no traced kernel can hold a derived type (it reaches only
  generated stage kernels, which have no traced copy), and the shared `lib` module case has no test; a derived type
  prints only through a direct probe (tested). The enum of a GPU module has no
  fields, so a variant prints as its name alone. The spelling is for people.
- **The values are the twin's** (D39). A trace shows what the CPU computed; where the CPU and the GPU differ in an
  integer or float edge case, the trace shows the CPU's, and the difference is not chased.
- **A trace is kept up to a panic.** The body is run under `catch_unwind`. A failed `gpu_assert!`, an index past a buffer
  or a zero divisor ends the trace with the message in `ElementTrace::panicked` and, in `Display`, a last line
  `panicked: <message>`; the call is still `Ok`. A store's event comes after the store, and so does a `let`'s: the
  statement that panics has no event, and a fault on a line of its own has its last event on the line before it (a
  `gpu_assert!` event comes before the check, so a failed assert has its own, with `false`). The capture's state is
  `RefCell` cells whose guards the unwind releases, so a later trace starts clean (tested). **A build with
  `panic = "abort"` cannot keep the trace**: the process ends at the panic.
- **Up to the first failing check.** `Captured::trace_until_failure()` (m15.traceuntil; provisional, D344) traces the
  elements of the captured extent in the twin's order (`x` fastest, then `y`, then `z`; the padding of the launch is not
  visited) and returns `Ok(Some(trace))` for the first element whose body panics (a failed `gpu_assert!`, an index past a
  buffer, an overflow or a zero divisor: the failing checks of the twin), `Ok(None)` when none does, and
  `ReplayError::NotTraced` where `trace_element` returns it; an `Err(ReplayError::Twin)` from any element stops the walk. A texel address out of range panics in the twin, while the GPU does not check texel addresses under `GUST_DEBUG=1`, so a failure found here can be in no `DebugReport`.
  The trace is that of `trace_element` for the element: it ends at the failing check (for a `gpu_assert!` its own
  `held: false` event is the last event) with the message in `panicked`. `trace_until_failure_in(first, count)` is the
  same search over `count` elements from the linear element `first` (`x + extent.x * (y + extent.y * z)`, the order of
  the walk); `trace_until_failure()` is it over the whole extent.
  - **Each element alone.** Every element is replayed over the captured state, as `trace_element` does, not after the
    elements before it. The twin's own launch (`run_until`, `run_all`) accumulates state from one invocation to the next
    and visits the padding ids, so a kernel whose elements read what others write can fail in one and not the other, and
    a faulting unguarded padding id panics in the launch but is skipped here. The buffers end as the last replayed
    element left them, over the captured state (tested).
  - **The GPU's report.** `DebugReport` sorts its faults by site and then by element (`x` major) and keeps at most 16
    records, so its first record can be another element than this search finds, and the cap can leave this element out.
  - **Cost.** One replay per element up to the failing one (the whole extent for a clean dispatch), and each replay
    restores the captured read-write buffers and storage textures: elements times those bytes. Search a large dispatch
    in pieces with `trace_until_failure_in`, or trace the element a report names. It adds no macro output.
- **`Untraced`.** A form the walker does not read becomes an event `untraced: <what>` at its line, runs as written and
  never leaves a silent gap: `if let`, `while let`, `let` with `else`, a `let` or `for` pattern that is not a name or a
  tuple of names, an assignment to another place than a local, a field of a local, `buffer[index]` or a field path of
  it (a dereference, a destructuring assignment, `a[i].x[j]`, `a.b[i].x`), any macro but `gpu_assert!` and
  `gpu_log!`, a `gpu_log!` with a format that is not
  a string literal, a statement that is an expression only (a call, a method call, except a texture `store(x, y, value)`, traced since m15.texstore), and the body of a `match` arm that is an expression only (it keeps
  its value). Nothing inside an expression is walked: a `let` initialiser, a closure, a
  helper's or method's body, a `match` or `if` that gives a value. A helper's result shows as the value of the `let` that
  holds it (a written kernel's helper is not walked; a `#[gpu_fn]` function is the exception below). Each form has a
  macro test.
- **No traced copy.** A kernel that `par_for!`, `gpu_task!` or `gpu_batch!` writes has its
  `capture` in a module the user cannot name and no traced copy; a kernel whose portable body is a variant function has
  none either and returns `NotTraced`; so does a kernel with workgroup memory or a by-value parameter (its `capture`
  exists, the traced copy is skipped). A kernel with a texture or a sampler has a traced copy (m15.texcap). The first
  two of these may change. To trace such a body, write it as a `#[kernel]` in a `#[gpu_module]` or as a `#[gpu_fn]`.
  A `#[gpu_fn]` kernel is traced at kernel level (m15.gentrace, provisional): its module is the
  function's own, so `capture` is reachable (`<fn>::map_kernel::capture`, or `<module>::<fn>_map_kernel::capture` for a
  function inside a `#[gpu_module]` module), and the walker sees the generator's scaffold (the grid-stride loop, the
  index and value reads named `__gust_*`, the call as the value of `let __gust_r`, or `let (__gust_r0, ..)` for a tuple
  result, and the store). The generator's tokens have no line of their own, so the scaffold's events of a free
  function's trace are at the line of its `#[gpu_fn]` attribute, column 1, and those of an in-module `#[gpu_fn]` are at
  the line of the `#[gpu_module]` attribute, column 1 (a test pins both). The user's function is traced too
  (m15.fnbody, provisional, D409): the traced kernel calls `__gust_trace_<fn>`, a traced copy of the function made
  under the switch only, so its statements are events at their own file, line and column, in sequence between the
  `__gust_v*` reads and `let __gust_r`. There is no call or return marker and no nesting: the position is the marker.
  A value in tail position (the function block's tail, and recursively the tails of a tail `if` with an `else` or a
  block; a tail `match` is refused by the validator, GUST-E0419) is the existing `return` event with its value, evaluated once; an explicit `return` is the
  same event. What the function calls stays unwalked, as in a written kernel, and the written-kernel walk is unchanged
  (macro tests; the GPU tests pin the text). A
  `#[gpu_fn(debug = "off")]` has no marker and was already traced before m15.gentrace. The instances of a generic
  `#[kernel(.., instances(..))]` are ordinary kernels before the walk, so each has its own traced copy.
- **Bounded.** A trace keeps its first 65,536 events and counts the rest in `dropped`; `Display` then ends with a line
  naming the count (a constant of the code).
- **JSON.** `ElementTrace::to_json()` is one line: `kernel`, `element`, `dropped`, `events` and `panicked` (a string or
  `null`). Each event is an object with `file`, `line`, `column`, `kind`, the fields of its kind and the display `text`.
  The kinds and their fields: `let` (`name`, `value`), `assign` (`place`, `value`), `store` (`buffer`, `index`,
  `field` only for a store to a field of the element, `value`), `texture_store` (`texture`, `x`, `y`, `value`, the value passed to `store`, before a 16-bit float format rounds it),
  `branch` (`keyword`, `condition`, `taken`), `iteration` (`name`, `value`), `return` (`value`, a string or `null`),
  `assert` (`condition`, `held`), `log` (`message`, the formatted line), `arm` (`scrutinee`, `arm`) and `untraced`
  (`what`). A value is a string
  in the spelling above, so a non-finite float needs no special case; `taken` and `held` are JSON booleans. The `Display`
  text is not a stable format; the fields are the provisional contract (D344) and may change before 1.0.
- **Evidence.** `crates/gust-wgpu/tests/debug_trace.rs` (eleven tests, `GUST_DEBUG=1`, RTX 5090, text compared with
  hand-written expected traces): a struct and a branch, a loop, a helper call, a `gpu_log!` kernel, a `gpu_assert!`
  kernel held and failed, the end-to-end workflow (a planted fault in a debug kernel, the GPU's report from
  `submit_batch`, the trace of the element it names, whose last event sits on the report's line), a `match` on a module
  enum, a long array, `trace_until_failure` (the first failing element, none for a clean dispatch), and the derives'
  impls. The macro tests are in `crates/gust-macros/src/tests/trace.rs`, the unit tests of the search in
  `crates/gust/src/capture.rs`. The 890M half is owed (D341).

## 21. Column groups (m14.c1, D314)

### Accepted

A kernel parameter `keys: Columns<K>` is a read-only group of columns, where `K` is a struct of the module with named
fields. The macro lowers it before the module is validated, so everything after it (the validator, the Slang, the
descriptor, the typed call and the CPU twin) sees an ordinary kernel with several read-only buffers. The group is read
three ways: `let k: K = keys[i];` (the annotation is required), `keys[i].f` for one column, and `keys.len()`, the length
of the first column. The index is a local name, an integer literal or a field path of names (`id.x`), because it is
written once per column and the pass cannot introduce a temporary. A kernel may take several groups, and a `#[variant]`
body takes them as its kernel does. A field type is a 32-bit scalar (`f32`, `i32`, `u32`), a vector or matrix with a
buffer layout, or a struct of the module; a `bool` and an enum are not buffer elements, so a flag or an enum is its
integer in a `u32` field, decoded in the kernel (a struct of the module whose own fields are wrong stays refused by the
module's own codes). The group is read-only: a column that a kernel writes is that column's own
`RWStructuredBuffer` parameter.

**The view.** `K` is a view: it names the columns this kernel reads, not the whole pool, and views are per kernel. One
pool read by two kernels that need different columns has two view structs (a kernel that needs only liveness takes a
struct with that one field and binds one buffer). A bound column that the kernel never reads is accepted and costs a
buffer binding; whether a driver drops its loads is not assumed.

**The naming rule (permanent surface).** The parameter becomes one `StructuredBuffer<F>` per field, in field order, in
the position of the parameter, named `{param}_{field}`: `keys: Columns<KeyA>` over `KeyA { hp, ty }` is `keys_hp` then
`keys_ty`. These are the parameter names of the descriptor and the order of the typed call and of the bindings, so the
rule does not change without a new decision. A generated name that equals another parameter, an item of the module or
any name written in the kernel is refused (`GUST-E0129`), and so is a rename that would make two groups meet.

### Lowering

**Lowering.** `let k: KeyA = keys[i];` is `let k: KeyA = KeyA { hp: keys_hp[i], ty: keys_ty[i] };` (a struct literal
stands only as a `let` initializer or the right side of an assignment, which is why a whole row is read only in the
annotated `let`), `keys[i].hp` is `keys_hp[i]` and `keys.len()` is `keys_hp.len()`. The emitted Slang of a kernel with a
group is byte for byte the Slang of the hand-flattened kernel (golden `tests/fixtures/column_group.slang`, the pairs in
`tests/fixtures/column_group.rs`). The CPU twin runs the lowered text over one `Storage` per field; the
`gust::Columns<'a, T>` shadow type (a slice of rows, indexed by a `u32`) exists for the generic original of a kernel
that rustc checks against its bounds, and no twin builds it. Under `limits = "portable"` the lowered kernel counts one
storage buffer per column against the floor of eight (`GUST-E0746`), and the message names the kernel and the group.

### Differences from Rust and the CPU twin

The layout: the host binds one buffer per column, where the Rust shadow of the group is a slice of rows. Integer
columns give the same values on both targets; edge cases follow D39.

**The host binds every column of a group with the same length.** `keys.len()` reads the length of the first column, and a
whole-row read indexes every column at the same index; nothing checks that the buffers have one length (the typed call
does not know the group). Columns of unequal length are a CPU/GPU difference and a D39 limitation: with a later column
shorter than the first, the CPU twin panics on the out-of-range `Storage` index, and the GPU reads under its own
out-of-range rules. The Rust shadow (one slice, one length) cannot show the case. No check is added.

### Refused, with codes

Every column-group error is `GUST-E0129` except where the rule of another front end fires first: a struct field's own
errors and the portable limit, `GUST-E0746`, keep their codes, and the cases of the generic form below keep
`GUST-E0114`. `#[gpu_module]` lowers the group; `par_for!`, `gpu_task!` and the free `#[gpu_fn]`, which build a module
of their own, refuse the angle-bracket spelling `Columns<..>` / `RWColumns<..>` (a closure parameter or a `let` type in
their bodies). Two more exceptions: a `Columns<..>` parameter of a `#[gpu_fn]`, the free function and the function
inside a `#[gpu_module]` alike, is `GUST-E0714` (the signature rule runs before the pass), and a `par_for!` binding
`[keys: Columns<K>]` is `GUST-E0720` (its binding list).

The `GUST-E0129` errors: a `Columns` type anywhere but a kernel parameter (a call path that carries the type's
arguments, `Columns::<K>::new(..)`, included), `RWColumns`, a view that is not a plain struct of the module with
buffer-element fields (a `bool` or an enum field is refused), any use of the group in the body other than the three
forms, a write through it, an index that is not a local, a literal or a field path (an index that names the group
itself included), a binding that shadows the group (the pattern of the row read included), a macro call that names the
group, and a clash of a generated name.

**A macro that names the group is refused.** The tokens of a macro call are not rewritten, so
`gpu_assert!(keys[i].hp < 64u32)` in a kernel with a group is `GUST-E0129`. Read the column into a local first, then
assert on the local: `let hp: u32 = keys[i].hp; gpu_assert!(hp < 64u32);`. The local form is accepted with
`GUST_DEBUG` on and off (section 20).

**The generic form (m14.c1g).** A generic kernel (one with `instances(..)`, section 19) may take `keys: Columns<K>`
with `K` a type parameter: the signature rule admits a bare `K` as the view of a group the way it admits it
as the element of a buffer (the spelling `Columns<K>` or `gust::Columns<K>`). The instance pass replaces `K`
by each instance's struct, and the column pass then lowers each instance exactly as the kernel written by hand,
so the instance's columns are the fields of its own struct: `place_a(K = KeyA)` binds `keys_hp` and `keys_ty`,
`place_b(K = KeyB)` binds `keys_state`, `keys_ty` and `keys_weight`, and the Slang of each is byte for byte that of
the hand-flattened kernel. The refusals are those of the non-generic form, judged per instance, with one exception
named below: an instance whose struct a group cannot hold (a `bool` or an enum field, a struct that is an enum)
and an `RWColumns<K>` (the signature rule admits it so that the column pass gives its own text) are `GUST-E0129`,
with the text of the non-generic form followed by the suffix of every error raised for an instance (section 19,
D315): ``(in instance `run_f` of the generic kernel `run`: K = Flag)``. The error of a hand-written kernel has
exactly its plain text, with no suffix, in a module with instances as in any other. A scalar is not an instance
type at all (section 19, `GUST-E0128`). The exception: a `let c: Columns<K>` or `RWColumns<K>` in the body of
a generic kernel is `GUST-E0114` (the body scan counts the argument as a nested `K`), while the same line in
a hand-written kernel is `GUST-E0129`; the group is a kernel parameter in both forms. `K` stays a whole type:
`Columns<[K; N]>`, `Columns<Option<K>>` and `Columns<(K, K)>` are `GUST-E0114`, and a `K` that is both the view
of a group and the element of a buffer in one kernel is two positions that are each allowed. The generic original
is kept for rustc as the private `__gpu_typecheck_<name>` function, so rustc checks its body against the bounds
of `K` through `gust::Columns<'a, K>`. What the body of the generic kernel can use follows from that check:
`let k: K = keys[i];` (which needs `K: Copy`) and `keys.len()`, and the bound's methods on `k`; `keys[i].f`
is a rustc error in the generic form, where `K` has no fields (the bound reaches the fields through its methods).

### Evidence

Tests: the macro tests in `crates/gust-macros/src/tests/column_group.rs` (the lowering, token and Slang identity
with the hand-flattened kernels, every refusal), the fixture `tests/fixtures/column_group.rs` and its golden, the
descriptor check and the GPU test `crates/gust-wgpu/tests/column_group.rs` (bit-identical to the CPU twin, integer
keys), the generic form in the same macro test file and the GPU test `crates/gust-wgpu/tests/generic_column_group.rs`
(two instances over structs of different widths and types, an `i32` column with negative values, each
bit-identical to the CPU twin and to its hand-flattened kernel), and the UI fixtures `column-group-ok` and
`column-group-refused`. The Radeon 890M half is owed: nothing here ran on it.

## 22. `#[differentiable]` helpers (m15.adsupport, D345; provisional, D344)

This section does not say that GUST supports autodiff. It records the two things the m15.autodiff spike found slangc
needs from the emitted text, and what GUST now writes for them. Nothing else of autodiff exists in GUST: there is no
Rust spelling of a gradient call, no gradient buffer and no CPU twin of a gradient (D346).

### Accepted

`#[differentiable]` on a plain helper function of a `#[gpu_module]` (bare, not generic, not a kernel). The attribute is
read and removed by `#[gpu_module]`, so the CPU twin and every other build see an ordinary function.

### What it emits

- The helper's Slang function is written with `[Differentiable]` in front. Nothing else of the function changes.
- A `for` loop in that helper is written `[MaxIters(n)] for (..)` on the same line, where `n` is the number of trips of
  the literal range (the end minus the start, at least 1; a negated literal such as `-4i32` is a literal, so
  `-4i32..4i32` is `[MaxIters(8)]`). Nested loops and a `_` variable each get their own limit. slangc needs the limit
  because GUST's own bound is a local, `__gust_end_N` (E30510 in the spike).
- In a module that has such a helper, the float helper overloads slangc would otherwise refuse as unmarked callees
  (E41022) are marked `[Differentiable]`: the scalar rows of `__gust_div`, `__gust_mul` (when the module defines it) and
  `__gust_neg`, `__gust_hypot`, and `__gust_fract` written as `x - no_diff(trunc(x))`. A call of `round` or `signum`
  from the marked helper is written under `no_diff(..)`, because slangc has no derivative for them. `rem_euclid` and
  `fmod` are not marked yet. The vector rows of `__gust_div` are left as they were. The call of an integer `signum`
  (`s.signum()` on an `i32`) is written under `no_diff(..)` too, because the emitter sees no types; slangc accepts it
  (the fixture compiles for both targets).
- A module with no `#[differentiable]` helper is emitted byte for byte as before: every golden is unchanged.

### Refused

- GUST-E0770: the attribute anywhere but a plain helper (a kernel, a method, a struct, an enum, a trait, a constant,
  with arguments, on a generic helper). On an `impl` block itself the attribute list is judged first and the code is
  GUST-E0115; a `#[gpu_fn]` inside a module is GUST-E0716 whatever else it carries. A free `#[gpu_fn]` with `#[differentiable]` outside a module is not
  a form of this slice; the review found that rustc refuses it with no GUST code (not run here).
- GUST-E0818: a loop of a marked helper whose range does not have an integer literal at both ends.

### What slangc still refuses inside a marked helper

This slice adds no GUST refusal for these; slangc answers, and the answer is slangc's, not a GUST code. Measured by the
spike (E-numbers) where it says so; the others follow from what the emitter writes and are not yet measured.

- A call of a user helper that is not itself `#[differentiable]` (E41022): the user marks every callee.
- Closures and struct methods (a method of an `impl` block): not marked, so a call of one is E41022 as above.
- `while` and `loop` (E30510): only a `for` with literal bounds gets a limit.
- The vector rows of `__gust_mul` and `__gust_neg`, and the vector forms of `__gust_div`: left unmarked, so a call
  with a vector operand is E41022.
- `x /= y`, which is `__gust_div_assign` (not marked).
- `%`, `floor`, `ceil` and `trunc` (no derivative; only `fract` is wrapped, because its `trunc` is written by GUST).

### Differences from Rust and the CPU twin

A cast to an integer silently detaches the gradient in slangc (measured by the spike); the emitter does not warn. The
values of the helper are the same as without the attribute. A gradient is checked against finite differences on the
host, not against a twin (D346).

### Later

A Rust spelling of the gradient call, gradient buffers, `const` bounds for loops, `rem_euclid` and `fmod`, and the
Radeon 890M run are later slices. The GPU test `crates/gust-wgpu/tests/differentiable.rs` appends a hand-written Slang
tail (`diffPair`, `bwd_diff`, the gradient writes) because the call form is not yet expressible in Rust; that tail is
test scaffolding, and the emitted text of the helper has no hand edits.

### Evidence

The fixture `tests/fixtures/differentiable.rs` and its golden `tests/fixtures/differentiable.slang` (macros test
`the_fixture_matches_its_golden`; the naga layout gate walks it as one more golden). There is no
`differentiable.spirv-route.slang`: only the goldens of `gust-algo` have a route variant, and the macros crate's own
tests emit without the route's guards, so no existing path reads a variant for a fixture of this kind. The route's text
is covered by the GPU test, whose emitted-text and both-target compile tests run with the `spirv-route` feature on too.
The macros tests in `crates/gust-macros/src/tests/differentiable.rs` (marks, byte identity of a module with no marker,
nested loops, a negated bound, both refusals, the expansion), and the GPU test on the RTX 5090. The Radeon 890M half is
owed.
