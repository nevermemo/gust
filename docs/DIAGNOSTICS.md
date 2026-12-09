# GUST diagnostic codes

Every rejection `#[gpu_module]` or `#[gpu_fn]` reports starts with a stable code:

```text
error: [GUST-E0401] `loop` is not supported: its trip count is not fixed at entry, ...
```

## Stability

**Codes are stable; messages are not.** A code keeps its meaning and is never reused for
something else. The message text after it may be reworded, so match on the code, not on
the words. Renumbering or retiring a code needs a row in [DECISIONS.md](DECISIONS.md).
Search this page for the code to find what it rejects and what to write instead.
Decision: D31.

This page is not part of the published packages. If you installed GUST from crates.io, read it on GitHub
(<https://github.com/nevermemo/gust/blob/main/docs/DIAGNOSTICS.md>) and search it for the code in your error. The
codes come from the `#[gpu_module]` and `#[gpu_fn]` macros of the package `gust-compute-macros`, which you get by adding `gust-compute` (see
"Install from crates.io" in the [README](../README.md)).

The promise starts with the first crates.io release, 0.2.0 (D33, D177). Until then a code may still be
split or renumbered, and each change is listed here:

- E0730 ("pinned shape not available yet", D63) is retired: the `pixel` profile exists, so a `shape = pixel` pin is
  built as a fragment entry. The number is never reused. E0723 lost its 8-output and 32-byte bounds (D120).
- A `pixel` kernel runs on `gust-wgpu` as a render pass. The pixel cases with no path are run-time errors, not macro
  codes: `Error::ShapeUnsupported` (with a `reason`) refuses an extent call, an indirect launch, the one-shot v1
  functions, the generated host snippet and an adapter without fragment-stage storage writes, and
  `Error::ShapeIndependentOutput` refuses a read-write output bound `Independent`. The twin has
  `cpu::Error::PixelExtent` and `cpu::Error::PixelIndependentOutput`, and a call over 2^26 elements is a
  `DeviceLimit` named `pixel_max_elements`.
- M9 (0.2.0): a form that was refused is either accepted now (methods, enums, `match`, tuples, arrays, closures,
  traits and generics) or refused with a more specific code, and no code was retired or renumbered. A closure was
  E0314, which now names only `async`, `static`, `const`, `for<..>` and attribute closures (the rest are E0329 to
  E0332); `usize` was E0201 or E0202 and is E0334 (accepted as the cast of an index); a trait impl was E0102 or E0121
  and is E0121, E0124 or E0218 by shape; a tuple pattern in a `let` is allowed by E0319; an array in a struct field was
  E0813 and is accepted for the stored lengths (E0214 to E0217). New codes: E0120 to E0126, E0211 to E0218, E0328 to
  E0335, E0417 to E0419 and E0421.
- `f20d313`: E0602 narrowed from any wrong shape of an atomic's first argument to "not a
  reference"; the other shapes moved to the new codes E0608, E0609 and E0610.

Tests assert the code, not the wording. Every code appears once on this page and once in
the macro's code list; unit tests fail if the two disagree. A code counts as tested only
when a test assertion passed for it: the test binary runs again and the code helpers
(`assert_code`, `assert_codes`, `assert_rendered_code`) record what they checked, so a
`Code::X` that is only named in a test does not count.

Clippy keeps uncoded errors out. The workspace `clippy.toml` bars `syn::Error::new` and
`new_spanned`, the `error` methods of `ParseBuffer`, `StepCursor`, `ParseNestedMeta` and
`Lookahead1`, the `syn` parse functions (`parse`, `parse2`, `parse_str`, `parse_file`,
`Parser::parse*`, `Attribute::` and `MetaList::` `parse_args`, `parse_args_with`,
`parse_nested_meta`) and `parse_macro_input!`.
Only `diagnostics.rs` allows them, and it offers coded wrappers (`error`, `wrap`, `parse2`,
`parse_args_with`, `parse_nested_meta`); CI runs clippy with `-D warnings`, so any other use
fails the build. Clippy resolves the real item, so an alias or a renamed import is caught
too. Unit tests fail if `clippy.toml` drops an entry, if another source file names the
lints, their groups (`clippy::style`, `clippy::all`) or `allow(warnings`, if this crate's
manifest has lints in any form (a `[lints` table however spaced or quoted, or
`lints.workspace = true`), if the root manifest has lints other than `[workspace.lints.rust]`
with the single key `unexpected_cfgs` (the check-cfg declaration of `cfg(gust_dual)`; a
package-level `[lints`, a `clippy` or other group, another key, and the dotted or inline
spellings are all offenders), if the root `clippy.toml` is missing, if one sits in `crates/` or
`crates/gust-macros` (clippy takes the first it finds walking up), or if `CLIPPY_CONF_DIR` is
set. Not checked: `rustflags` in a `.cargo/config.toml` (for example
`-A clippy::disallowed_methods`) would silence the bar; keep such flags out of the repository.
The root `unexpected_cfgs` table cannot reach this crate: a workspace lints table applies
only to members that opt in with `lints.workspace = true`, this crate does not, and its own
manifest may have no lints at all, so the test above fails if it ever tried.
The limits of the guard: clippy cannot bar one type's `From` impl, so the
conversion `syn::Error::from(LexError)` is only checked as text (`LexError` and
`Error::from(` outside `diagnostics.rs`). It also does not see a `syn::Error` that arrives
through another `syn` call (for example `Parse::parse`, `base10_parse`, `LitStr::parse`)
and is propagated with `?`, nor one converted with `.into()`. Review new code
that handles a `syn::Result` by hand with that in mind.

The subset is deliberately small: the macro translates Rust syntax directly to Slang
without an intermediate representation (D02), and rejects what it cannot lower with a
proven meaning rather than guessing. Each entry names the decision or task that
records why. The same code is used wherever the same message is produced, whether the
validator or the emitter finds it; different messages have different codes, and a message
only the emitter produces has its own code in E08xx.

Each entry has the same parts: the meaning, the rejected forms, what to write instead, the
fixtures and the decisions. A fixture is a `tests/ui` case of `cargo xtask check-ui`; `(code: none)` after one means that
the case pins no rustc code, only the message. Each entry also says whether `#[gpu_module]` can produce the code. Most are reached through
`#[gpu_module]`. A few checks in the emitter and the expander are second lines of defence: the
validator rejects the same shape first, so the code appears only if a module skips
validation. Those say "Unreachable through `#[gpu_module]`: defence in depth", and a test keeps
this page and the macro's list of such codes in agreement.

| Family | Area |
| --- | --- |
| E01xx | Module and item shape: inline module, allowed items, structs, signatures, attributes |
| E02xx | Types: unsupported primitives, casts |
| E03xx | Expressions and calls: names, built-ins, paths, bindings |
| E04xx | Control flow and loops |
| E05xx | `Option` and `Result` |
| E06xx | Atomics |
| E07xx | Macro entry and `#[kernel]` options |
| E08xx | Emitter-only rejections |
| E09xx | Reserved names and shadowing |
| E10xx | Stages and batches (`gpu_task!`, `gpu_batch!`) |

## Slang compiler errors and Rust lines

The codes below are the macro's. An error that `slangc` reports later, in the emitted
Slang, is mapped back to a Rust line when the kernel's source file is known: the compile
copy of the Slang carries `#line <rust_line> "<file>"` directives, and the runtime reads
the location back from the compiler's message. A source file whose name fails the
directive whitelist (`directive_file_is_usable` in `crates/gust/src/slang/mod.rs`) gets
no Rust-line attribution: its errors name Slang lines of `kernel.slang` only. The macro
and the runtime check the same characters and the same structure. The macro records a path
only if every `/`-separated component is non-empty, is not made of dots only, and consists
of ASCII letters and digits, `_ . + -`, and non-ASCII characters with the Unicode
Alphabetic property; the directive check applies exactly that to each component, so no path
the macro records is refused, and hand-written origins with an empty, dot-only or leading
`/` component are refused as well. A path under a non-ASCII directory such as
`crates/ü/src/k.rs` therefore gets `#line` directives; slangc echoes a UTF-8 name back
unchanged (probed with two-, three- and four-byte characters). A decomposed accent (U+0301,
U+0308) is not Alphabetic, so a name in NFD form, as macOS file systems store accented
names, gets no `#line`. The name `kernel.slang` itself is excluded. The reason is Slang
string quoting: the file name is written into the directive's string literal, and a quote,
a backslash, a control character or a line break would end that string or the directive,
so no such name is ever injected. A file named like the compile copy would also make
Rust and Slang locations indistinguishable.

**Retired limitation: slangc refused a zero divisor that it could fold, in code that never runs** (D74). slangc
evaluates an integer `/` or `%` at compile time when it can fold the divisor to a constant and rejected a zero in a
branch that no invocation takes. The macro now lowers every `/` and `%` whose divisor is not a literal to the call
`__gust_div(a, b)` or `__gust_rem(a, b)` (`/=` and `%=` to `__gust_div_assign` and `__gust_rem_assign`, with the place
`inout`), a helper whose body is the plain operator and which slangc does not fold (the Slangc-tier test
`every_division_shape_slangc_folded_compiles_on_each_target` compiles every such shape on WGSL and on SPIR-V), and the
differential generator no longer refuses these shapes (DIFFTEST_FORMAT 5, [DIFFTEST](development/DIFFTEST.md)). A divisor that is zero at run
time keeps the results of D39 and KM-01 to KM-03 in [SEMANTICS](SEMANTICS.md) (measured with divisors read from a
buffer). What stays: a literal zero divisor is GUST's own error E0317 below, and a closed zero that is live
(`let zero = 0u32; 5 / zero`) goes through the helper and compiles, but no test executes it and the differential
generator discards it. slangc's behaviour for a zero divisor on the SPIR-V route is undefined in Slang and was not
executed (the WGSL route, which the GPU tests run, is defined by WGSL). The reproducer, the slangc version and the runs are in [VALIDATION](development/VALIDATION.md)
appendix B1.

## E01xx: module and item shape

### GUST-E0101 inline module required

`#[gpu_module]` needs the module body in the attribute's own item.
Reached through `#[gpu_module]`.
Rejected: `#[gpu_module] mod shaders;`.
Write instead: `#[gpu_module] mod shaders { ... }`.
Decision: D02.

### GUST-E0102 unsupported module item

A GPU module holds functions, plain structs, field-less enums (GUST-E0122), the inherent `impl` blocks of its structs (several blocks for one struct are allowed) and traits of the module (GUST-E0124) with their impls, and `const` items of one scalar value (a literal, or an expression of literals and earlier constants) or an array of such values (GUST-E0127).
Reached through `#[gpu_module]`.
Rejected: `static`, `use`, nested `mod`, a macro call as a module item (`helper!();`: the attribute sees the call unexpanded, so a macro may wrap a whole `#[gpu_module]` module but not sit inside one), type aliases; an `impl` that is an `unsafe impl`, a trait impl of a trait the module does not declare (`impl Clone for S`), a negative impl, an associated `const` or an associated type, a `Self` anywhere but inside an `impl` block (inside one it is the struct of the block, in a type, a struct literal or a path such as `Self::make()`). A path call of a function that has a receiver (`S::area(c)`; write `c.area()`) or of an associated function that no struct has (`S::nowhere()`) is GUST-E0302, not this code.
Write instead: a module-level `const NAME: u32 = 4096;` or `const CELLS: u32 = SIDE * SIDE;` for a constant (GUST-E0127 for its form); pass other values as uniform or value parameters, or write them inline; drop the `static` (a `static` has no GPU lowering) or the `use` (the prelude names are in scope).
Decision: D02, D133 (methods), D154, D205.

### GUST-E0103 generic struct

GPU structs cannot take generic parameters or a `where` clause.
Reached through `#[gpu_module]`.
Rejected: `struct Pair<T> { first: T }`.
Write instead: one concrete struct per payload type (generic helpers and methods exist, generic structs do not).
Fixture: `tests/ui/generic-struct` (code: none).
Decision: D02.

### GUST-E0104 struct needs named fields

A GPU struct is laid out field by field, so each field needs a name.
Reached through `#[gpu_module]`.
Rejected: `struct Pair(f32, f32);` and `struct Marker;`. A tuple struct is not a tuple: use a tuple value `(f32, f32)` for a pair that lives in the body, or a struct with named fields.
Write instead: `struct Pair { first: f32, second: f32 }`.
Fixture: `tests/ui/tuple-struct` (code: none).
Decision: D17.

### GUST-E0105 empty struct

A GPU struct needs at least one field to have a layout.
Reached through `#[gpu_module]`.
Rejected: `struct Empty {}`.
Write instead: give it a field, or remove it.
Decision: D17.

### GUST-E0106 manual repr

GPU structs receive `repr(C)` from the macro.
Reached through `#[gpu_module]`.
Rejected: `#[repr(C)] struct Params { ... }`.
Write instead: remove the attribute.
Decision: D17.

### GUST-E0107 manual Clone or Copy

The macro derives `Clone` and `Copy` for GPU structs.
Reached through `#[gpu_module]`.
Rejected: `#[derive(Clone, Copy)] struct Params { ... }`.
Write instead: remove those two derives; others such as `Debug` and `PartialEq` are allowed.
Decision: D17.

### GUST-E0108 malformed derive

The argument list of `#[derive(..)]` on a GPU struct does not parse. The message after
the code is `syn`'s own wording.
Reached through `#[gpu_module]`.
Rejected: `#[derive = "Debug"]`.
Write instead: `#[derive(Debug)]`.
Decision: D02.

### GUST-E0109 kernel dispatch parameter

A `#[kernel]` function takes exactly one dispatch-thread parameter. A kernel that takes `LocalId` or `GroupId` needs it too, since those ids are derived from the dispatch id and the workgroup size.
Reached through `#[gpu_module]`.
Rejected: `#[kernel] fn run() {}` and a kernel with two `SV_DispatchThreadID` parameters.
Write instead: `#[kernel] fn run(id: SV_DispatchThreadID) { ... }`.
Decision: D02.

### GUST-E0110 kernel return type

A kernel returns nothing; results go through buffers.
Reached through `#[gpu_module]`.
Rejected: `#[kernel] fn run(id: SV_DispatchThreadID) -> u32 { ... }`.
Write instead: write results to a `RWStructuredBuffer` parameter.
Decision: D02.

### GUST-E0111 helper resource parameter

Helper functions take value parameters only.
Reached through `#[gpu_module]`.
Rejected: `fn helper(b: StructuredBuffer<u32>) -> u32 { ... }`.
Write instead: read the buffer in the kernel and pass the value to the helper.
Decision: D02.

### GUST-E0112 async function

Async has no meaning on the GPU.
Reached through `#[gpu_module]`.
Rejected: `async fn f() {}`. Async is CPU-only.
Write instead: a plain `fn`.
Decision: D02.

### GUST-E0113 unsafe function

The subset has no unsafe code.
Reached through `#[gpu_module]`.
Rejected: `unsafe fn f() {}`.
Write instead: a plain `fn`.
Decision: D02.

### GUST-E0114 extern or generic function

Functions have the default ABI. A function or an inherent method may be generic (type parameters bounded by traits of the module, inferred at the call, GUST-E0123 and GUST-E0125); a kernel may be generic only with a list of declared instances (GUST-E0128, and there `T` stands as a whole type: the element of a `StructuredBuffer` or `RWStructuredBuffer`, the view of a read-only `Columns<T>` group (GUST-E0129), a `let` annotation, or a whole parameter such as `k: T`, and never nested, as a path, a literal, a pattern or a macro token); a closure, an associated function without a receiver and a generic named in a closure stay refused with this code (a generic trait method is GUST-E0124), and so do const generics, lifetime parameters and parameter defaults.
Reached through `#[gpu_module]`.
Rejected: `extern "C" fn f() {}`, `fn f<const N: usize>(..)`, `fn f<'a>(..)`, `impl S { fn make<T: Shape>() -> u32 }` (no receiver), `T` nested in an array, tuple, `Option` or reference (`[T; 2]`, `Columns<[T; 2]>`, `Columns<Option<T>>`; the message names the accepted forms `StructuredBuffer<T>` and `Columns<T>`), a closure that names `T`; in a generic kernel `T::f()`, `T { .. }`, a pattern on `T`, a macro that names `T`, `T` inside `Uniform<T>`, and `let c: Columns<K>` or `RWColumns<K>` in the body of a generic kernel (the body scan counts the argument as a nested `K`; the same line in a hand-written kernel is GUST-E0129).
Write instead: a plain `fn`, or a generic helper whose `T` is a whole parameter or result type; for a kernel, the instance list of GUST-E0128.
Fixture: none of its own now (the generic kernel without a list is GUST-E0128, `tests/ui/generic-kernel`); the unit tests of `crates/gust-macros/src/tests/instances.rs` hold each case, and those of a `Columns<..K..>` group are in `crates/gust-macros/src/tests/column_group.rs`.
Decision: D02.

### GUST-E0115 unsupported attribute

An attribute with no proven Rust-to-Slang meaning cannot be silently dropped.
Allowed attributes: `doc`, `allow`, `warn`, `deny`, `forbid`, `derive` (on structs),
and `kernel`. A `trait` takes `doc`, `allow`, `warn`, `deny` and `forbid` only.
Reached through `#[gpu_module]`.
Rejected: `#[cfg(..)]`, `#[inline]`, `#[must_use]` and every other attribute. On an `impl` block only `doc`, `allow`, `warn`, `deny` and `forbid` are accepted (`#[derive(..)]` and `#[kernel]` are errors in rustc there, `#[cfg(..)]` would let the Slang and the twin disagree about the methods).
Write instead: remove the attribute.
Decision: D02.

### GUST-E0116 `self` parameter

A free function has no receiver. A method takes `&self`, `&mut self` or `self` (a `&mut self` method is lowered with the Slang attribute `[mutating]` and can be called on a local place only, GUST-E0333 for a storage, uniform, workgroup or invocation-id place). A function of an `impl` block without a receiver is an associated function (`static` in Slang). The receivers `mut self` and the typed forms (`self: Box<Self>`, `self: &Self`) are refused at once, where they stand, with this code.
Reached through `#[gpu_module]`.
Rejected: `fn f(&self) -> u32` outside an `impl`, `impl S { fn bump(mut self) {} }`, `impl S { fn area(self: Box<Self>) {} }`.
Write instead: `&self` for a method that reads, `&mut self` for a method that changes its receiver, `self` for a method that consumes a copy; no `mut` on the receiver. In a `&mut self` method `self` is used only as the base of a field (`self.n`) or the receiver of a call (`self.bump()`): `let c = self;` binds the reference in Rust and copies in Slang, so it is this code too; write through `self.field` directly (a `self` or `&self` method may copy it, as in Rust).
Fixture: `tests/ui/method-self-mut-binding` (code: none).
Decision: D02, D154.

### GUST-E0117 parameter needs an identifier

Every parameter is a named binding that the emitted Slang can refer to.
Reached through `#[gpu_module]`.
Rejected: `fn f((a, b): (u32, u32))`, `fn f(_: u32)`.
Write instead: a plain `name: Type` parameter.
Decision: D02.

### GUST-E0118 POD struct needs named fields

Every struct in a `#[gpu_module]` module becomes a plain-old-data GPU type, laid out field by field, so every field needs a name.
Unreachable through `#[gpu_module]`: defence in depth. The validator rejects the same struct as E0104 first.
Rejected: `struct P(u32, u32);`.
Write instead: `struct P { a: u32, b: u32 }`.
Decision: D02.

### GUST-E0119 `Workgroup` parameter on a helper

Workgroup memory belongs to a kernel: a kernel's `Workgroup<[T; N]>` parameter becomes a `groupshared` array of its entry point, and a helper (or a map function) may be called under a condition, so it can neither declare the array nor receive it.
Reached through `#[gpu_module]`.
Rejected: `fn helper(mut s: Workgroup<[f32; 64]>) { .. }`.
Write instead: declare the array on the kernel and pass the helper the values it needs, `helper(s[lid.x])`.
Decision: D42.

### GUST-E0120 recursive call

Recursion has no GPU lowering, and the dialect keeps its call graph acyclic. The check builds a conservative graph of the module from names alone, without types: a call `f(..)` is an edge to the helper `f`, a call `x.m(..)` is an edge to every method named `m` of every `impl` block, and a path call `S::f(..)` or `Self::f(..)` is an edge to the function `f` of the blocks of `S`. The methods of trait impls are nodes like the methods of inherent blocks, and a trait path call `T::m(&x)` is the call `x.m()`, so a trait method that calls itself, or a wrapper whose `area` calls `inner.area()` (the same name, by name), is a cycle. A cycle is reported at the call that closes it, with the chain (`a -> b -> a`). Because the receiver's type is not known, a method that calls another struct's method of the same name is a cycle too (the message says so); rename one of them. The graph carries no uniformity: every callee is validated as a helper (value parameters only, no barrier, subgroup operation, atomic or buffer access), which keeps D154 closed.
Reached through `#[gpu_module]`.
Rejected: `fn f(n: u32) -> u32 { f(n - 1u32) }`, `fn a() { b() } fn b() { a() }`, `impl S { fn go(&self) { self.go() } }`, and a helper that calls a method that calls the helper.
Write instead: a `for` loop with a fixed trip count that does the same work.
Fixture: `tests/ui/method-recursion-direct`, `tests/ui/method-recursion-mutual`, `tests/ui/method-recursion-through` and `tests/ui/generic-recursion` (code: none). A generic helper adds nothing to the graph: `t.m()` on a `T` is an edge to every method named `m`, a superset of the impls of any bound, so every instantiation is covered, and `generic-recursion` closes the cycle through the impl of a bound.
Decision: D162.

### GUST-E0121 `impl` for a type the module does not define

An `impl` block of a GPU module must be an inherent block (`impl S { .. }`) of a struct declared in the same module, so that the methods become members of the generated Slang struct; a trait impl (`impl T for S { .. }`) has the same rule for its type, a struct or a field-less enum of the module. A blanket impl (`impl<T> Anything for T`), an impl for a type that is not a struct or enum of the module (a built-in scalar, vector or matrix, a tuple, a path to another module, an undeclared name) is rejected with this code. Several inherent blocks for one struct are accepted, and so is the path form `impl self::S`; an attribute on an `impl` block (`#[cfg(..)]`, `#[inline]`) is GUST-E0115. An `impl` with generic parameters, lifetimes or a `where` clause (`impl<T> S { .. }`) is GUST-E0114; a generic method of a plain `impl S` block is accepted when every type parameter has a trait of the module as a bound (GUST-E0123 and GUST-E0125 apply to it).
Reached through `#[gpu_module]`.
Rejected: `impl Elsewhere { .. }`, `impl Mat4 { .. }`, `impl<T> Anything for T { }`, `impl (u32, u32) { }`, `impl Shape for u32 { .. }`.
Write instead: declare the struct in the same `#[gpu_module]` module and put the methods in its `impl` block.
Fixture: `tests/ui/method-impl-foreign`, `tests/ui/trait-foreign-impl` and `tests/ui/trait-blanket-impl` (code: none).
Decision: D154.

An `impl` block for an enum of the module (`impl Mode { .. }`) is this code too, with the message "methods on an enum are not supported": an inherent `impl` is for a struct; write a free function that takes the enum, or implement a trait of the module for it.

### GUST-E0122 enum shape outside the contract

A `#[gpu_module]` module accepts a field-less `enum` whose variants become the values of a Slang `enum E : uint { A, B = 3, C };`. The macro adds `#[derive(Clone, Copy)]` and `#[repr(u32)]` itself (an explicit `#[repr(u32)]` or `#[repr(i32)]` is allowed, and `i32` makes a signed Slang enum); the user derives `PartialEq` (and `Eq`), because `==`, `!=` and `match` compare enum values and the CPU twin must be able to do the same. Discriminants are integer literals (`B = 3`, and `-2` with `#[repr(i32)]`); a variant without one counts up from the one before, in Rust and in Slang alike. An enum casts with `as` to its repr type only (`as u32`, or `as i32` for the signed enum). The check is by name: an enum parameter, a local declared with the enum, a variant path (`Mode::A as u32`) or a call of a helper that returns the enum; a cast of any other expression is not tracked.
Reached through `#[gpu_module]`.
Rejected: a variant with data (`A(u32)`, `A { x: u32 }`); a discriminant that is not an integer literal (`A = 1 + 2`, `A = 1.5`) or is negative without `#[repr(i32)]`; a missing `PartialEq` derive; a generic enum or one with no variants; a repr other than `u32` or `i32` (`#[repr(u8)]`, `#[repr(u32, C)]`); `Clone` or `Copy` derived by hand; an attribute on a variant other than documentation and lints; `m as i32`, `m as f32` or `Mode::A as i32` on a `repr(u32)` enum, and `s as u32` on a `repr(i32)` one.
Write instead: the shape above; for a value with data, use a struct and an integer tag, and convert at the cast.
Name collisions (not checked by the macro, loud in slangc, and the same for a struct): an enum named like a Slang modifier that the emitter does not rename, or like a function of the module, gives a slangc error at the declaration or a use, not a silent change; rename the enum. Names that every identifier shares (`class`, `new` ..) are renamed by the emitter and are no clash.
An element of an enum in-place target of a batch stage (`gpu_task!(&mut phase, ..)` over a `Stage<Phase>`, D275) is assigned with `=` only: a compound assignment (`phase[i] += ..`) or an atomic (`atomic_add(&mut phase[i], ..)`) on it is this code too, since an enum has no arithmetic.
Fixture: `tests/ui/enum-data-variant`, `tests/ui/enum-discriminant`, `tests/ui/enum-no-partialeq`, `tests/ui/enum-cast-type` and, for the batch target, `tests/ui/batch-enum-in-place` (code: none).
Decision: D157.

### GUST-E0123 explicit type arguments on a call

Type arguments of a generic helper or method are inferred from the arguments, never written (D170): a call with a turbofish, `f::<Sq>(x)` or `x.m::<Sq>(y)`, is refused with this code. A type parameter that is not the whole type of some parameter (it appears only in the result, in no parameter, or only nested in another type such as `Option<T>`) is refused too, because it could only be given by a turbofish or by the expected type; a `let` annotation does not help.
Reached through `#[gpu_module]`.
Rejected: `pick::<Sq>(s)`, `h.fits::<Sq>(s)`, `fn make<T: Shape>() -> T`.
Write instead: pass a value of the type and let it be inferred; write the concrete function when nothing can be inferred.
Fixture: `tests/ui/generic-turbofish` (code: none).
Decision: D170.

### GUST-E0124 trait form outside the contract

A `#[gpu_module]` module accepts a trait that declares methods with a receiver (`&self`, `&mut self` or `self`) and no body, and `impl Trait for S` of a struct or field-less enum of the module (D170). The trait lowers to a Slang `interface`, each impl to an `extension S : Trait`, and a call to the concrete method: dispatch is static. A `&mut self` method becomes `[mutating]`; `Self` in a signature is `This`. Everything else about a trait is refused with this code: an `unsafe` or `auto` trait, a default method body, an associated type, constant or function without a receiver, a supertrait (`trait B: A`), a generic trait or method, an `async`, `const`, `unsafe`, `extern` or variadic method, and in an impl any item that is not a method (an associated `const` or type). A `&mut self` method in the impl of an enum is this code too: an enum is a value of the module with no fields to write, and that form is not part of this slice.
Reached through `#[gpu_module]`.
Rejected: `trait T { fn m(&self) -> u32 { 1u32 } }`, `trait T { type X; }`, `trait T { const N: u32; }`, `trait B: A { .. }`, `trait T<A> { .. }`, `trait T { fn m<A>(&self); }`, `trait T { fn make() -> u32; }`, `impl T for E { fn bump(&mut self) { .. } }` for an enum `E`.
Write instead: declare the method without a body and implement it in each impl; share code with a helper function.
Fixture: `tests/ui/trait-default-body`, `tests/ui/trait-assoc-type`, `tests/ui/trait-supertrait`, `tests/ui/trait-generic` and `tests/ui/generic-trait-method` (code: none). A generic trait method stays refused with this code (the bound of a type parameter is a trait of the module, so the generic is a helper or an inherent method), and so does a trait named `Copy` (the bound `Copy` is accepted and dropped, and a module trait of that name would hide it).
Decision: D170.

### GUST-E0125 bound outside the contract

A type parameter of a generic helper or method needs at least one trait of the module as a bound (inline `T: A + B` or in a `where` clause), and may also have `Copy`, which is accepted and dropped (every value is a copy on the GPU) and does not count as that trait: with no module trait a `T` could be a number, a tuple or an array, and an unsuffixed literal would fix its Slang type differently from Rust's. A missing trait is this code too. Every other bound is refused with this code (D170): a std trait (`PartialOrd`, `PartialEq`, `Add`, `Default`, `Clone`, `Sized`, `Fn(..)`), `?Sized`, a higher-ranked `for<..>` bound and a trait the module does not declare. Operators, comparisons and literals on a `T` are left to rustc, which refuses them for a bound of the module (E0369 and its relatives) on the CPU twin and the typecheck item.
Reached through `#[gpu_module]`.
Rejected: `fn f<T: PartialOrd>(a: T)`, `fn f<T: Shape + core::ops::Add<Output = T>>(a: T)`, `fn f<T: Elsewhere>(a: T)`, `fn f<T>(a: T)`, `fn f<T: Copy>(a: T)`.
Write instead: a trait of the module with the method you need (`trait Order { fn less(&self, o: Self) -> bool; }`).
Fixture: `tests/ui/generic-std-bound` (two std bounds; the first is reported), `tests/ui/generic-unbounded` (`Copy` alone) and `tests/ui/generic-arith` (arithmetic on `T`: rustc's own error) (`cargo xtask check-ui`, `code: none` plus the message for the first; the second holds rustc's code).
Decision: D170.

### GUST-E0126 trait path call without a place receiver

A trait method may be called as a path, `T::m(&s, a)`, `T::m(s, a)` or `<S as T>::m(&s, a)` (also `<S as self::T>::m(..)`), and the call lowers to `s.m(a)`. The first argument is the receiver and must be a place: a local, a parameter, a field or an element of one, optionally under one `&` or `&mut`. `T::m(s, a)` is by-value `self` when `m` takes `self`, and `T::m(&s, a)` is `&self`. The rewrite runs on the copy that validation and Slang emission read; the CPU twin and the typecheck item keep the path call as written, so rustc checks it. A receiver that is a call, a literal or any other expression, and a call with no argument, is this code. The spelling `self::T::m(&s)` is not recognised and is GUST-E0302 (write `T::m(&s)`).
Reached through `#[gpu_module]`.
Rejected: `T::get(&make())`, `T::get(make())`, `T::get()`.
Write instead: bind the value to a local first, `let s = make(); T::get(&s)`.
Fixture: `tests/ui/trait-path-receiver` (code: none).
Decision: D170.

### GUST-E0127 module const form

A module-level `const NAME: T = <expr>;` (`pub` or private) is shared by every function of the module. `T` is `u32`, `i32`, `f32` or `bool` (or `uint`, `int`, `float`), or an array `[T; N]`; the initializer is a literal of `T`, `-` and one literal for `i32` and `f32`, or an expression whose operands all have the type of the item (an unsuffixed literal takes it): literals, constants of the same type declared above it, and parentheses, with `+ - * / %`, `& | ^`, `<< >>` (the shift amount a `u32` literal or an earlier `u32` constant) and the unary `!` (bitwise not) for `u32` and `i32`, the unary `-` for `i32` and `f32`, `+ - * /` for `f32`, and `!`, `&&`, `||` for `bool`. An array is `[e0, e1, ..]` or the repeat `[e; N]`, `N` a literal from 1 to 256 and every element an expression the scalar form of `T` accepts; a use is `NAME[i]` (a value, indexed as a local array is) or `NAME.len()`. Nothing is evaluated: the Rust item stays as written (rustc computes it and refuses an integer overflow or a zero divisor; an `f32` constant may be infinite, NaN or subnormal, see SEMANTICS section 17), and every kernel of the module gets the same expression, operator for operator and fully parenthesised, as one line before the enums (`static const uint WIDTH = 4096;`, an array as `static const uint NAME[N] = { e0, e1, .. };`), the name going through the collision table (`min` becomes `__gust_r_min` at the declaration and every use). Documentation and lint attributes are accepted; any other attribute is GUST-E0115.
Reached through `#[gpu_module]`.
Refused, by form of the constant: a type other than the four scalars and their arrays (a struct, a vector, `usize`, `u64`); an initializer outside the accepted expressions (an `as` cast, a call or method call such as `x.pow(2)`, a path such as `u32::MAX` or `std::f32::consts::PI`, a constant of another type, a constant declared below the item, the item itself, a name that is no constant of the module, a block, an `if`, a tuple, an array, a comparison, an operator the type does not take such as `%` on an `f32` or `-` on a `u32`, a shift amount that is not a `u32` literal or constant, a literal of another type or out of range); a generic `const` or `const _`. In the form of an array: more than 256 elements; a nested array; an element that is a vector, a struct, a tuple, a reference or another scalar type; an initializer that is no array literal or repeat, or whose element count is not `N` (a constant or an expression as the length, and zero, are GUST-E0216); an element that is a constant declared below the item or the item itself; an array constant, or an element of one, named in the initializer of another constant; a whole-array use (`let a = NAME;`, an argument, a returned value, `for x in NAME`, a comparison, a method other than `.len()`); a store (`NAME[i] = e;`, `NAME[i] += e;`, `&mut NAME[i]`). In its name: a struct, enum, trait or type parameter of the module (slangc would see a clash); a method, a trait method or a field of a struct of the module (inside a Slang struct the member would be read where Rust reads the constant); a name of the Rust prelude or of GUST's math and scalar prelude (`None`, `Some`, `Ok`, `Err`, `u32`, `i32`, `f32`, `Vec2`, `Mat4`, `uint`, `int`, `float`, `bool`). In a use: a pattern that is the bare name of a module constant (a `match` arm, also inside `Some(..)` or an or-pattern, an `if let`, a `let`, a `for`, a parameter or a closure parameter) (rustc compares a `match` arm with the constant where Slang would bind a new name; the others are errors of rustc as well). Elsewhere: a constant inside a function is GUST-E0804, an associated constant in an `impl` is GUST-E0102, and a constant is not an array length (GUST-E0216) or a `workgroup_size(..)` value (GUST-E0708).
Rejected: `const K: usize = 4;`, `const K: u32 = u32::MAX;`, `const K: u32 = A as u32;`, `const K: u32 = A.pow(2);`, `const K: u32 = LATER;`, `const K: bool = A < 2;` with `LATER` declared below, `const K<T>: u32 = 1;`, `match x { K => .. }`, `const T: [[u32; 2]; 2] = ..;`, `const T: [Vec2; 2] = ..;`, `const T: [u32; 3] = [1, 2];`, `const T: [u32; 257] = [0; 257];`, `const K: u32 = T[0];` with `T` an array constant, and in a function `let a = T;`, `T[0] = 1;`.
Write instead: the literal (`4294967295u32`), or an expression of literals and constants of the same type declared above (`const CELLS: u32 = SIDE * SIDE;`); one constant per value, with the type of the item (there is no `as`); `if x == K { .. }` for a comparison; or a uniform or a value parameter for any other type. For a table: `const WEIGHTS: [f32; 4] = [0.25, 0.5, 1.5, -2.0];` read as `WEIGHTS[i as usize]`; copy it to a local array (`let mut t: [f32; 4] = [0.0; 4]; ..`) to change or pass it whole.
Decision: D205, D210, D219.

### GUST-E0128 generic kernel instance list

A kernel with type parameters names its instances on its attribute: `#[kernel(workgroup_size(64, 1, 1), instances(place_a(K = KeyA), place_b(K = KeyB)))] pub fn place<K: Key + Copy>(..)`. Each entry is the name of an ordinary kernel and a map from every type parameter of the kernel, by name, to one struct or field-less enum of the module. `#[gpu_module]` writes each instance as the kernel you would have written by hand, with the type in place of the parameter (a rewrite of whole types, `K` as a type and never as a word of text), before the module is validated; so an instance has its own handle (its name), descriptor, entry point (`gpu_{module}_{name}`), artifact and export record, and the generic kernel has none of them. The other options of the attribute (`workgroup_size(..)` and the rest) apply to every instance. The generic function is also kept as a private function for rustc, so a body that is not valid against its bounds alone (a field or an inherent method that no bound gives) is a rustc error, and `let _ = __gpu_typecheck_place::<KeyA>;` proves each instance type against the bounds. An error found in an instance names it, whether the validator finds it or it is raised while the kernel is expanded (the classifier, the Slang emitter, the descriptor, the twin, the records' parameter layouts): the text "(in instance `place_b` of the generic kernel `place`: K = KeyB)" follows the message. An error raised at a substituted type or at the instance's name has its caret in that instance's own entry of the list; one raised at a body token has it in the generic source, and the text says which instance.
Reached through `#[gpu_module]`.
Refused: a generic kernel with no `instances(..)`; `instances(..)` on a kernel with no type parameter; an empty list, an entry without a type map; an instance name that repeats, or is the name of the generic kernel or of another item of the module; a type parameter that is unknown, missing or given twice in a map; a type that is not the plain name of a struct or enum of the module (a scalar such as `u32`, a path, a tuple, an array, a reference, a type with arguments, an unknown name); `requires(..)` on a generic kernel, a `#[variant(of = ..)]` of one or of one of its instances (not in this release). A type parameter named like an item of the module (a struct, an enum, a trait, a function, a `const`), a field or a local of the kernel is GUST-E0328, so is a method of an instance type that shares its name with an inherent method of the type or with a method of another trait it implements (the module-wide rule of GUST-E0328: the call in the Slang text and in the generic original would reach different methods), a bound outside the traits of the module GUST-E0125, and a position of `T` the rewrite cannot reach GUST-E0114.
Rejected: `#[kernel] fn place<K: Key>(..)` with no list, `instances(a(K = u32))`, `instances(a(K = KeyA), a(K = KeyB))`, `instances(place(K = KeyA))`, `instances(a(L = KeyA))`, `instances(a())`.
Write instead: name each instance and a struct of the module for each parameter; wrap a scalar in a one-field struct (`pub struct Id { pub v: u32 }`) to use it as an instance type.
Limits (m14.g1, m14.g1d): `T` is accepted as a whole type only: the element of a `StructuredBuffer` or `RWStructuredBuffer`, a `let x: T` annotation, or a bare `k: T` parameter (which is then judged as the kernel written by hand is: the validator accepts it and the emitter refuses a struct value parameter of an entry point with GUST-E0801, naming the instance); a position that would need `T` as a path, a literal, a pattern or a macro token in the body is refused (E0114), so the body reaches `T` through the bound's methods only; the instances are declared in the module of the generic kernel; the instance is named in every error raised while its own kernel is walked (the validator, the classifier, the emitter, the descriptor, the twin, the records' parameter layouts, GUST-E0801 among them), except an error that the expansion writes into the generated code instead of returning it (a half artifact pair GUST-E0711, a failed record write GUST-E0712, the package name GUST-E0713) and rustc's own errors on the generated items, which are reported as for any kernel, and an error that the walk raises in a helper or struct that several kernels share (the emitter's, the twin's) names whichever kernel was walked first when it was raised, while the validator's error in a helper or struct (GUST-E0761 for an assert in a helper among them) keeps the plain text; an error of the module as a whole, raised before or after the walk of the kernels (the route, the declared profiles and limits, the manifest, the uniform structs), and an error of the Slang compiler or the build script, is reported as for any kernel; an error raised before the validation is named by neither path, except one of the column-group pass (GUST-E0129), which is given the same hook: an error it raises for an instance of a generic kernel ends in the same suffix, ``(in instance `x` of the generic kernel `g`: K = T)``, and the error of a hand-written kernel has no suffix (m14.c1g, which amends D314 and D315); a generic kernel with a `Columns<K>` parameter is accepted (see GUST-E0129); the debug errors GUST-E0760 to GUST-E0763 name the instance in a generic kernel (D313); a type parameter that appears in no parameter and no type of the body is accepted (clippy's `extra_unused_type_parameters` did not flag the kept generic function of such a kernel in a crate under `-D warnings`, clippy 0.1.98).
Fixtures: `tests/ui/generic-kernel` (no list), `tests/ui/generic-kernel-instances` (a scalar type), `tests/ui/generic-kernel-instance-naming` (a bare `k: K` with two instances: the caret in the first instance's entry of the list and the instance in the message); `tests/ui/generic-kernel-bound` pins rustc's own error on the kept generic function.
Decision: D312.

### GUST-E0129 column group outside its form

A kernel parameter `keys: Columns<K>` is a read-only group of columns: `K` is a struct of the module with named fields, and the macro lowers the parameter to one `StructuredBuffer<F>` per field, in field order, named `{param}_{field}` (`keys_hp`, `keys_ty`), before the module is validated. The body reads it three ways: `let k: K = keys[i];` (the annotation is required, because a struct literal stands only as a `let` initializer or the right side of an assignment), `keys[i].f` (one column, `keys_f[i]`) and `keys.len()` (the length of the first column). The index is written once per column, so it is a local name, an integer literal or a field path such as `id.x`. The struct is a view: it names the columns this kernel reads, not the whole pool, and views are per kernel (a kernel that needs only liveness takes a narrower struct and binds fewer buffers). The generated names are the host-visible parameter names of the descriptor and the typed call, and the naming rule is permanent. The pass lowers `#[kernel]` and `#[variant]` functions; the other places a `Columns` type could stand are refused so that none reaches the validator.
Reached through `#[gpu_module]`, `par_for!`, `gpu_task!` and `#[gpu_fn]`. Only `#[gpu_module]` lowers a group; the other three build a module of their own and refuse the angle-bracket spelling `Columns<..>` / `RWColumns<..>` wherever it stands (a bare `Columns` keeps its meaning there). Two cases carry another code, because the rule of that front end fires first: a `Columns<..>` parameter of a `#[gpu_fn]`, the free function and the function inside a `#[gpu_module]` alike, is GUST-E0714 (the signature rule runs before this pass), and a `par_for!` binding `[keys: Columns<K>]` is GUST-E0720 (its binding list). A generic kernel with a group of the nested form (`Columns<[K; N]>`, `Columns<Option<K>>`) is GUST-E0114 (see the generic form below). Every other case is GUST-E0129.
Rejected: a `Columns<..>` anywhere but the type of a kernel parameter of a `#[gpu_module]` (in a `par_for!` or `gpu_task!` body a closure parameter or a `let` type, and in a free `#[gpu_fn]` a closure parameter or a `let` type; a helper, method or closure parameter, a field, a result, a `let` type, a call path that carries the type's arguments such as `Columns::<K>::new(..)`, nested as `&Columns<K>` or `Option<Columns<K>>`; a path through the crate, `gust::Columns<K>`, is the group type even where the module declares its own `Columns`); `mut keys: Columns<K>`, a parameter that is not a plain name, `Columns` with no argument or with more than one, a lifetime or a non-name argument; `RWColumns<K>` (the group is read-only; a kernel that writes a column takes that column as its own `RWStructuredBuffer`); a `K` that is not a struct of this module (an enum, a path with several segments, a struct of another module, an unknown name; a generic kernel with no instance list is GUST-E0128 before this pass runs), a tuple, unit, empty or generic struct; a field whose type a buffer cannot hold (an array, tuple, reference, `Option`, `Result`, `bool`, an enum, a 3-wide vector or matrix, a 64-bit or 8-bit type, any name that is not a 32-bit scalar (`f32`, `i32`, `u32`), a buffer-layout vector or matrix, or a struct of the module; a struct of the module whose own fields are wrong stays refused by the module's own codes (as the GUST-E0714 entry says for a `#[gpu_fn]` parameter)); in the body, a whole-row read other than the annotated `let` (`let k = keys[i];`, `f(keys[i])`, `keys[i].m()`), the group itself (`f(keys)`, `keys.is_empty()`), a field the struct does not have, a write or `&mut` through the group (`keys[i].hp = 1`), an index that is not a local name, a literal or a field path (`keys[i + 1]`), a binding that shadows the group (including the pattern of the row read, `let keys: K = keys[i];`), an index that names the group itself (`keys[keys.hp]`), a macro call that names it (`gpu_assert!(keys[i].hp < 64u32)`: the tokens of a macro cannot be rewritten); `Columns<[K; N]>` or `Columns<Option<K>>` in a generic kernel (GUST-E0114, see the generic form below); a generated buffer name that equals another parameter, an item of the module or any name written in the kernel (`keys_hp` beside a group `keys` over a view with a field `hp`; two groups whose generated names meet). Under `limits = "portable"` the lowered kernel is held to the floor of eight storage buffers as any kernel is (GUST-E0746); the message then names the kernel and the group and lists the buffers it binds.
Write instead: for a macro, read the column into a local first (`let hp: u32 = keys[i].hp; gpu_assert!(hp < 64u32);`, which works with `GUST_DEBUG` on and off); one `Columns<K>` per pool in the kernel, read as `let k: K = keys[i];` or `keys[i].f`, with the index bound to a local first; a value helper that takes the row (`fn live(k: K) -> bool`) for anything that needs the row elsewhere; a narrower view struct for a kernel that reads fewer columns; its own `RWStructuredBuffer` parameter for a column that is written. A scalar column is a struct field of its own (`pub hp: u32`); a column of a 3-wide type is a 4-wide one; a flag or an enum is its integer in a `u32` field, decoded in the kernel.
Generic form (m14.c1g): `Columns<K>` in a generic kernel (a kernel with `instances(..)`) is accepted: the signature rule of m14.g1 admits a bare `K` as the view, the instance pass replaces it by each instance's struct, and each instance is lowered as the kernel written by hand. A struct that a group cannot hold is GUST-E0129 per instance, with the text of the non-generic form and the suffix of every error raised for an instance (D315), ``(in instance `run_f` of the generic kernel `run`: K = Flag)``; the error of a hand-written kernel, in the same module or any other, keeps exactly its plain text, with no suffix. `RWColumns<K>` in a generic kernel is GUST-E0129 per instance as in the non-generic form (the signature rule admits it, so that the column pass gives that text). A scalar instance type is GUST-E0128; `K` nested in another type stays GUST-E0114, and so does a `let c: Columns<K>` or `RWColumns<K>` in the body of a generic kernel (the body scan counts the argument as a nested `K`, so the message says the opposite of what was written; the same line in a hand-written kernel is GUST-E0129, the one exception to "the text of the non-generic form"). Only a kernel parameter is admitted bare. The kept generic original is checked by rustc against the bounds, so the body reads the group as `let k: K = keys[i];` (which needs `K: Copy`) and `keys.len()`, and reaches the fields of `K` through the bound's methods on `k`; `keys[i].f` is a rustc error in the generic form, where `K` has no fields.
Fixture: `tests/ui/column-group-refused` (code: none); the control that compiles is `tests/ui/column-group-ok`.
Decision: D314.

## E02xx: types

### GUST-E0201 unsupported primitive type

GPU code uses the four-byte scalars only.
Reached through `#[gpu_module]`.
Rejected: `i8`, `i16`, `i64`, `i128`, `isize`, `u8`, `u16`, `u64`, `u128`,
`f16`, `f64`, `f128`, `char`, `str`.
Write instead: `f32`/`float`, `i32`/`int`, `u32`/`uint`, `bool`.
`usize` is GUST-E0334: it is accepted as the cast of an index only.
Decision: D06.

### GUST-E0202 unsupported cast target

`as` casts are proven only between the 32-bit scalars.
Reached through `#[gpu_module]`.
Rejected: `x as f64`, `x as bool`, `x as Pair`. (`x as usize` is GUST-E0334 outside an index.)
Write instead: cast to `f32`/`float`, `i32`/`int` or `u32`/`uint`.
Decision: D22 (numeric semantics).

### GUST-E0203 reserved type name

A struct named like a type the dialect maps to a Slang type itself would be emitted as that builtin while rustc resolves the user's struct.
Reached through `#[gpu_module]`.
Rejected: `struct Mat4 { .. }`, `struct r#Vec2 { .. }` (the comparison is on the unraw text), `struct float { .. }`; the reserved names are `bool`, `float`, `int`, `uint`, `Vec2`, `Vec3`, `Vec4`, `IVec2`, `IVec4`, `UVec2`, `UVec3`, `UVec4`, `Mat2`, `Mat3` and `Mat4`.
Write instead: another name, such as `Transform` or `Particle`.
Decision: D17, D31.

### GUST-E0204 3-wide type in a buffer

`Vec3`, `UVec3` and `Mat3` have stride 16 in a Slang buffer but size 12 (36) in Rust, so no Rust type matches them in every buffer position.
Reached through `#[gpu_module]`.
Rejected: a struct field `v: Vec3`, `m: Mat3`; a resource element `StructuredBuffer<Vec3>`, `RWStructuredBuffer<UVec3>`, `Storage<Mat3>`; a parameter or the result of a `#[gpu_fn]` map function (`#[gpu_fn] fn f(v: Vec3) -> f32`), whose arguments and results are buffer elements.
Write instead: `Vec4` or three scalars in buffers; the 3-wide types stay allowed as locals, helper parameters and helper results (also inside the body of a map function).
Decision: D17, D60.

### GUST-E0205 `Mat2` or `bool` in a uniform struct

A 2x2 matrix has column stride 16 in a constant buffer but 8 in Rust, and a `bool` has no layout a Rust type shares with the GPU's, so a struct a uniform reaches may hold neither.
Reached through `#[gpu_module]`.
Rejected: `struct Params { m: Mat2, v: Vec2 }` or `struct Params { on: bool, .. }` when a kernel has a `Uniform<Params>` parameter, also when the struct is a field of the uniform's struct. The same `Mat2` stays fine as a storage element and in a struct no uniform reaches.
Write instead: a `Mat4`, a `Vec4` holding the four entries, or a `u32` that is 0 or 1.
Decision: D17, D40.

### GUST-E0206 uniform element is not a module struct

A uniform holds one struct declared in the same `#[gpu_module]` module, so the macro can compute its constant-buffer layout and declare it `#[repr(C, align(16))]`.
Reached through `#[gpu_module]`.
Rejected: `Uniform<f32>`, `ConstantBuffer<Vec4>`, `Uniform<Mat4>`, `Uniform<super::Outside>`, `Uniform<Missing>`.
Write instead: a struct of the module with the value as a field, `struct Params { scale: f32, .. }` and `params: Uniform<Params>`.
Decision: D17, D40.

### GUST-E0207 struct used by a uniform and a storage buffer

A struct a uniform reaches (as the parameter's element or as a field of a struct that is) is declared `#[repr(C, align(16))]` with a constant-buffer layout, which differs from the storage layout of the same fields, and copying between the two crashes slangc on WGSL.
Reached through `#[gpu_module]`. The check covers every kernel of the module together: one struct may be the uniform of one kernel and the storage element of another.
Rejected: `Uniform<S>` with `StructuredBuffer<S>`, `Uniform<Params>` with `StructuredBuffer<Inner>` where `Params` has a field `Inner`.
Write instead: declare a separate struct for each use. Two uniforms may share a struct.
Decision: D17, D40.

### GUST-E0208 implicit padding in a struct

A struct whose fields leave padding (before a field, or at the tail) cannot be a `GpuPod` type: `pod_slice_as_bytes` would read the padding bytes, which are uninitialised.
Reached through `#[gpu_module]`. The check covers scalars, vectors, matrices and the module's own structs; a struct with a field type the macro cannot see into is left to the `const` assertions of the expansion, which fail compilation instead.
Rejected: `struct S { a: f32, v: Vec2 }` (`v` would sit at offset 8, after four padding bytes), `struct S { v: Vec2, a: f32 }` (the size is 16, the fields end at 12).
Write instead: order the fields by decreasing alignment and fill what is left with explicit fields, `struct S { v: Vec2, a: f32, pad: f32 }`. For a struct a uniform reaches, mark it `#[pad]` and GUST inserts the padding (the message of this code names the attribute for such a struct; test `e0208_for_a_struct_a_uniform_reaches_names_the_attribute_and_for_a_storage_struct_does_not`); a struct only a storage buffer reaches has no such mark, and the fix is the order.
Decision: D17, D239.

### GUST-E0209 implicit padding in a uniform struct

A struct a uniform reaches has a constant-buffer layout in which every struct is rounded up to 16 bytes (a nested struct also starts at a multiple of 16), so fields that are padding-free in Rust can still leave a gap before a field or a tail. GUST inserts padding only into a struct marked `#[pad]`; anywhere else a gap or tail is still GUST-E0209: the upload copies the bytes of the Rust value, and padding bytes are uninitialised, so the padding must be fields. The message names the field or struct, the bytes of explicit padding to write, and the attribute.
Reached through `#[gpu_module]`. A gap that a field's own alignment causes (and so `#[repr(C)]` has too) is GUST-E0208 first, as is a tail past the largest field alignment; a gap caused only by the 16-byte alignment of a nested struct, and a tail that only the rounding up to 16 causes, are GUST-E0209. A struct with a field type the macro cannot see into is left to the `const` assertions of the expansion, which fail compilation instead.
Rejected: `struct Params { a: f32 }` (ends at byte 4, a constant buffer rounds it up to 16), `struct Params { a: f32, b: f32, c: f32 }`, `struct Params { a: f32, inner: Inner }` where `Inner` is four `f32` (`inner` would sit at byte 16, 12 bytes after `a` ends), each when a `Uniform<Params>` parameter reaches it. The same structs are fine as storage elements.
Write instead: mark the struct `#[pad]` (`#[pad] struct Params { a: f32 }`; see GUST-E0219), or write explicit padding fields, `struct Params { a: f32, pad0: f32, pad1: f32, pad2: f32 }`, or order the fields so that whole 16-byte rows are filled.
Fixture: `tests/ui/pad-unmarked` (code: none; the message names `#[pad]`); the same struct marked `#[pad]` compiles, `tests/ui/pad-ok`.
Decision: D17, D40, D239.

### GUST-E0210 malformed `Workgroup` type

`Workgroup<[T; N]>` is the type of a kernel parameter and declares `N` elements of workgroup memory (`groupshared` in Slang) that every invocation of one workgroup shares. `N` is a nonzero integer literal, so the size is known when the macro runs, and `T` is `f32`, `i32`, `u32`, `bool` or a vector type (`Vec2`, `Vec3`, `Vec4`, `IVec2`, `IVec4`, `UVec2`, `UVec3`, `UVec4`); a matrix, a struct and a nested array are not accepted. The type stands nowhere but as the type of a kernel parameter: not as a local, a field, a helper parameter or a result. The macro sees no types, so `Workgroup`, `LocalId`, `GroupId`, `SV_GroupThreadID` and `SV_GroupID` are taken by their spelling, as `UVec3` is: a user type of one of these names is read as the dialect's type.
Reached through `#[gpu_module]`.
Rejected: `Workgroup<f32>`, `Workgroup<[f32; 0]>`, `Workgroup<[f32; LEN]>`, `Workgroup<[f64; 4]>`, `Workgroup<[Mat4; 4]>`, `Workgroup<[Item; 4]>`, `let s: Workgroup<[f32; 4]> = ..;`, `fn f() -> Workgroup<[f32; 4]>`.
Write instead: `mut scratch: Workgroup<[f32; 256]>` as a kernel parameter, with a literal length and a supported element.
Decision: D42.

### GUST-E0211 enum in a struct field, a buffer, a uniform, workgroup memory, an `Option` or a `Result`

An enum is a value of the invocation and is never stored: it has no `GpuPod` layout (a stored word could be none of its variants), and `Option` and `Result` have no proven layout for it. The enum lives in locals, parameters and results of helpers; store its integer (`mode as u32`) and match on it where it is read.
Reached through `#[gpu_module]`. An enum as a bare `map` argument or result is GUST-E0714 and as a `par_for!` buffer element GUST-E0720 (neither type is a buffer element); an enum field of a struct reaches this code. A stage or batch element is a separate surface that this code does not describe: an enum as the element of an input or of a stage's result in a `gpu_batch!` (D275) is accepted, because the buffer holds the enum's `u32` word and the stage decodes a load and encodes the store (see GUST-E1005 and GUST-E1012); outside a batch (a `gpu_task!` capture, a `par_for!` or `map` buffer) it is refused as a type a buffer cannot hold (GUST-E1002, GUST-E0720, GUST-E0714). An enum as a parameter of a batch (`b.param::<Mode>(..)`, D270) is accepted: the stage declares a private copy of the enum and the kernel decodes the parameter's word through it. An enum field of a struct, an array of enums, a tuple and an `Option` or `Result` of an enum stay refused (D254). A uniform, a workgroup array or a struct field of an enum type in a hand-written `#[gpu_module]` stays this error (fixture `tests/ui/enum-in-uniform` pins the uniform).
Rejected: `struct S { m: Mode }`, `StructuredBuffer<Mode>`, `RWStructuredBuffer<Mode>`, a uniform or `Workgroup<[Mode; N]>` parameter, `Option<Mode>` and `Result<Mode, Mode>` in a result or a local (a struct field of `Option` type is GUST-E0501 first).
Write instead: a `u32` (or `i32`) field or element holding `mode as u32`, and a helper that turns it back into the enum.
Fixture: `tests/ui/enum-in-field` and `tests/ui/enum-in-buffer` (code: none), and `tests/ui/enum-in-uniform` for a uniform.
Decision: D157.

### GUST-E0212 tuple in a struct field, a buffer, a uniform or workgroup memory; a resource in a tuple

A tuple is a value of the invocation and is never stored: it has no `GpuPod` layout. It lives in locals, parameters and results of helpers and methods; store its elements in the fields of a struct with named fields. A tuple element must be a value type: a buffer, uniform, workgroup array, texture, sampler or invocation id is a resource of the kernel, and a helper takes values only (D154, GUST-E0111), so a tuple may not carry one in . In a tuple literal, a workgroup array parameter and the invocation id are not refused yet; neither gives a wrong value.
Reached through `#[gpu_module]`.
Rejected: `struct S { p: (u32, f32) }`, `StructuredBuffer<(u32, u32)>`, `RWStructuredBuffer<(u32, u32)>`, a uniform or `Workgroup<[(u32, u32); N]>` parameter, `fn f(t: (StructuredBuffer<u32>, u32))`, `let t = (input, id.x);` with `input` a buffer parameter.
Write instead: a struct with a named field per element, or one buffer per element; pass the buffer to the kernel body, not through a tuple.
Fixture: `tests/ui/tuple-field`, `tests/ui/tuple-buffer` and `tests/ui/tuple-resource-element` (code: none).
Decision: D158.

### GUST-E0213 tuple shape and use

A tuple has two to eight elements; each element is a scalar, vector, matrix, struct, enum or tuple of the module (a tuple of tuples is accepted). Every shape this code refuses: a tuple with fewer than two or more than eight elements (a pattern, a type or a literal); an element of an array, reference, `Option` or `Result` type; a comparison with `==`, `!=`, `<`, `<=`, `>` or `>=` of a tuple the macro can see (a tuple literal, a local or parameter declared or initialized as a tuple, a call of a helper or method that returns one), which is a scope choice: comparisons on tuples are not supported yet (slangc lowers them with Rust's meaning, see SEMANTICS section 10, and a later slice may admit them); a tuple as the payload of `Some(..)`, `Ok(..)` or `Err(..)`; an annotation of a destructuring that is not a tuple type of the same length; and `.8` or higher on a tuple. The tuple returns are known by method name, so a helper or method that returns a tuple and is named like a method the macro knows (`len`, `min`, `dot`) can make a comparison with its name an error it need not be (an over-refusal, never a miss).
Reached through `#[gpu_module]`.
Rejected: `(u32, u32, u32, u32, u32, u32, u32, u32, u32)`, `(v,)`, `([u32; 2], u32)`, `(&u32, u32)`, `(Option<u32>, u32)`, `if t == u { .. }`, `Some((a, b))`, `let (a, b): (u32, u32, u32) = f();`.
Write instead: a struct with named fields for more than eight values, a separate local for an optional element, and a comparison of the elements (`t.0 == u.0 && t.1 == u.1`).
Limitation: an enum bound by a destructuring without an annotation is not tracked by name as an enum, so only the cast check (GUST-E0122) does not see it; `match` on it still works (the first arm names the enum). An annotated `let (m, w): (Mode, u32) = ..;` restores the check.
Fixture: `tests/ui/tuple-nine`, `tests/ui/tuple-one`, `tests/ui/tuple-element-array` and `tests/ui/tuple-compare` (code: none).
Decision: D158.

### GUST-E0214 stored array of a three-wide element

A stored array (a struct field or the element of a buffer) takes a scalar, a 2- or 4-wide vector, `Mat2`, `Mat4` or a struct of the module. `Vec3`, `UVec3` and `Mat3` are refused as its element: their stride (16, or 48 for `Mat3`) differs from their size (12, or 36), so the array would not be the tight run of elements a `GpuPod` array promises (D17, the `ELEMENT_OK` rule of `[T; N]`). A local array of a 3-wide type is a value and stays accepted.
Reached through `#[gpu_module]`.
Rejected: `struct S { c: [Vec3; 4] }`, `RWStructuredBuffer<[Mat3; 2]>`.
Write instead: `Vec4` with an unused lane, or one array per component.
Fixture: `tests/ui/array-vec3-field` (code: none).
Decision: D159.

### GUST-E0215 array in a uniform

A uniform does not hold an array: the std140 stride of an array element is rounded up to 16 bytes, which no `GpuPod` array promises, and D159 keeps uniform arrays out of scope. The rule covers `Uniform<[T; N]>`, a uniform struct with an array field, and a struct that such a uniform reaches through another struct field.
Reached through `#[gpu_module]`.
Rejected: `Uniform<[f32; 4]>`, `Uniform<P>` with `struct P { w: [f32; 4] }`, `ConstantBuffer<P>`.
Write instead: separate scalar fields, or a storage buffer (`StructuredBuffer<P>`), which takes the array.
Fixture: `tests/ui/array-uniform` (code: none).
Decision: D159.

### GUST-E0216 array length

An array type `[T; N]` and a repeat `[e; N]` take `N` as an integer literal above zero, so the size is known when the macro runs. An array literal has at least one element.
A stored array (a struct field or the element of a buffer) has a length the `GpuPod` impls cover: 1 to 32 and 64, 128, 256, 512, 1024, 2048 and 4096; any other length is refused there. Array validation runs before struct validation, so a field `Option<[u32; 33]>` reports this code before the `Option` refusal.
Reached through `#[gpu_module]`.
Rejected: `[u32; 0]`, `[u32; N]` with a `const`, `[u32; 2 + 2]`, `[e; 0]`, `[e; M]`, `[]`; and as a stored array `struct S { a: [u32; 33] }`, `RWStructuredBuffer<[u32; 100]>`.
Write instead: a literal length, `[u32; 4]`, and for a stored array a length of the set.
Fixture: `tests/ui/array-zero-len`, `tests/ui/array-const-len`, `tests/ui/array-field-len` and `tests/ui/array-buffer-len` (code: none).
Decision: D159.

### GUST-E0217 array element type

An array holds a scalar, a vector, a matrix, or a struct or enum of the module. A nested array, a tuple, an `Option`, a `Result`, a reference and a resource are refused as elements (nested arrays are not supported).
Reached through `#[gpu_module]`.
Rejected: `[[u32; 2]; 2]`, `[(u32, u32); 2]`, `[Option<u32>; 2]`, `[&u32; 2]`, `[[1u32, 2u32]; 2]`.
Write instead: a struct with a field per column, or one array per row.
Fixture: `tests/ui/array-nested` and `tests/ui/array-in-field` (code: none).
Decision: D159.

### GUST-E0218 trait used as a type

A trait of the module is not a type: dispatch is static (D170), so there is no trait object and no `impl Trait` argument or result. A `dyn Trait`, an `impl Trait` in any type position, and a module trait named as a type (a parameter, a field, a local annotation) are this code. A trait is a bound (`fn f<A: T>(a: A)`), not a type.
Reached through `#[gpu_module]`.
Rejected: `fn f(x: &dyn Shape)`, `fn f(x: impl Shape)`, `fn f() -> impl Shape`, `struct H { t: Shape }`, `let a: Shape = ..;`.
Write instead: the concrete struct or enum, `fn f(x: Rect)`; for several shapes, one function per type or a helper both call.
Fixture: `tests/ui/trait-dyn` and `tests/ui/trait-impl-arg` (code: none). A trait-typed field or local has no UI fixture, because rustc adds its own E0782 beside the macro's error and a fixture holds exactly one; the unit test `each_trait_refusal_carries_its_code` covers both.
Decision: D170.

### GUST-E0219 misplaced or malformed `#[pad]`

`#[pad]` goes on a struct of the `#[gpu_module]` module that a uniform reaches (as the parameter's element or as a field of a struct that is) and takes no arguments. `#[gpu_module]` reads it, after the variants are lowered and before the module is validated, and inserts private `f32` fields `_pad0`, `_pad1`, ... (the first numbers the struct does not use) for every gap and for the tail of the constant-buffer layout, a nested struct's 16-byte start and the 16-byte tail included. It also generates a Rust-only `pub const fn new(<the struct's own fields in declaration order>) -> Self` that sets the padding to `0.0` (with `#[allow(clippy::too_many_arguments)]`, spanned at the attribute). The padded struct is the one the validator, the layout assertions, the `GpuPod` impl, the reflection record and the Slang all see: the `_padN` names appear in the reflection record (`StructFieldLayout` and the reflected struct fields) and in the Slang struct, unchanged. A nested struct that is itself marked is padded first; an unmarked one keeps GUST-E0209. A field the layout cannot hold keeps its own code (`Mat2` GUST-E0205, an array GUST-E0215), and a struct with a field type whose layout the macro cannot compute (a type it cannot see into) gets no padding: the `const` assertions of the expansion report it.
Reached through `#[gpu_module]`.
Rejected: `#[pad(4)]` or `#[pad = ".."]` (arguments); `#[pad]` on a function, enum, `const`, `impl` or another item that is no struct, and on a struct without named fields; `#[pad]` on a struct no uniform parameter reaches (in a `lib` module every `#[pad]` struct is padded, and it may only reach uniforms: an importer that uses a shared `#[pad]` struct as a storage element is refused here, at its use), and on one only a storage buffer reaches (a storage gap is GUST-E0208, fixed by ordering the fields); a `new` in an inherent `impl` of a marked struct in the module, which would clash with the generated one. An `impl` with a `new` outside the module is invisible to the macro: rustc then reports its own E0592 on the generated function. Host code builds a marked struct with `new` only: the padding fields are private, so a struct literal is a rustc error that names `_pad0`.
Write instead: `#[pad] struct Params { a: f32 }` on a struct a `Uniform<Params>` parameter reaches, built as `Params::new(1.0)`; another name for your own `new`, or no `#[pad]` and the padding written as fields.
Fixture: `tests/ui/pad-args`, `tests/ui/pad-non-struct`, `tests/ui/pad-tuple-struct`, `tests/ui/pad-unreached`, `tests/ui/pad-storage-only` and `tests/ui/pad-new-clash` (code: none, one error each); the control that compiles is `tests/ui/pad-ok`.
Decision: D233, D239.

## E03xx: expressions and calls

### GUST-E0301 CPU-only name

Standard-library and thread names have no GPU meaning.
Reached through `#[gpu_module]`.
Rejected: `Vec`, `String`, `Box`, `Rc`, `Arc`, `HashMap`, `HashSet`, `std::..`,
`core::..`, `alloc::..`, `println`, `dbg`, `panic`, `thread`, `spawn`, `File`,
`TcpStream`.
Write instead: fixed-size values and buffers.
Decision: D02.

### GUST-E0302 call to something other than a helper

Only helpers declared in the same GPU module can be called, and `S::f(..)` or `Self::f(..)` for an associated function without a receiver of a struct of the module (a path of exactly two plain segments; the call lowers to `S.f(..)`, a `static` member). A trait path call (`T::m(&s, a)`, `<S as T>::m(&s, a)`) is rewritten to the method call before this check, and its own refusal is GUST-E0126.
Reached through `#[gpu_module]`.
Rejected: `foo(x)` where `foo` is outside the module, `(f)(x)`, `S::area(c)` for a function that has a receiver (the path form is for functions without one: write `c.area()`), `S::nowhere()` when no struct has that function, `self::S::make()` and `self::T::m(&s)` (a leading `self::` is not recognised: write `S::make()`).
Write instead: declare `fn foo` inside the module, or call the method as `value.method(..)`.
Decision: D02, D154.

### GUST-E0303 type arguments on a built-in

Built-in methods are not generic.
Reached through `#[gpu_module]`.
Rejected: `ctx.global_id::<u32>()`.
Write instead: `ctx.global_id()`.
Decision: D02.

### GUST-E0304 arguments on a built-in

`.global_id()` and `.len()` take no arguments. A swizzle (`.xy()`) and `.transpose()` take none, `.dot(v)`, `.mul_vecN(v)` and
`.mul_matN(m)` take one, `Vec4::new(..)` and `Mat4::from_cols(..)` take as many as the type has components or columns, and `splat` takes one.
`.wrapping_add(b)`, `.wrapping_sub(b)` and `.wrapping_mul(b)` take one argument and `.wrapping_neg()` takes none.
The float math methods take the counts of their `std` namesakes: `.abs()`, `.floor()`, `.sqrt()`, `.round()`, `.signum()`,
`.to_radians()`, `.to_degrees()`, `.asin()`, `.acos()` and the other unary ones none, `.min(b)`, `.max(b)`, `.atan2(x)`, `.powf(b)`,
`.rem_euclid(b)`, `.hypot(y)` and the integer `.pow(e)` one, `.clamp(lo, hi)` and `.mul_add(b, c)` two.
A method that is not a built-in at all is not this code: with arguments it is E0325, without
arguments E0305.
Reached through `#[gpu_module]`.
Rejected: `out.len(1)`, `v.xy(1)`, `m.transpose(m)`, `Vec4::new(1.0, 2.0)`, `x.wrapping_add()`, `x.wrapping_neg(1)`,
`x.sqrt(1.0)`, `x.clamp(0.0)`.
Write instead: `out.len()`, `v.xy()`, `m.transpose()`, `Vec4::new(1.0, 2.0, 3.0, 4.0)`, `x.wrapping_add(y)`,
`x.wrapping_neg()`.
Decision: D02.

### GUST-E0305 unsupported method

A method called without arguments that the dialect does not have; the same unknown method called with arguments is GUST-E0325. The accepted methods, which the message lists, are `.global_id()`, `.len()`, `.is_some()`, `.is_none()`, `.is_ok()`, `.is_err()`, `.unwrap_or(default)`; the wrapping integer methods `.wrapping_add(b)`, `.wrapping_sub(b)`, `.wrapping_mul(b)`, `.wrapping_neg()`; the float math methods `.abs()`, `.min(b)`, `.max(b)`, `.clamp(lo, hi)`, `.floor()`, `.ceil()`, `.trunc()`, `.fract()`, `.sqrt()`, `.sin()`, `.cos()`, `.tan()`, `.atan()`, `.atan2(x)`, `.exp()`, `.exp2()`, `.ln()`, `.log2()`, `.powf(b)`, `.round()`, `.signum()`, `.to_radians()`, `.to_degrees()`, `.asin()`, `.acos()`, `.rem_euclid(b)`, `.hypot(y)`, `.mul_add(b, c)` and the integer `.pow(e)`; and the vector and matrix methods (swizzles `.xy()`..`.wzyx()`, `.dot(v)`, `.mul_vec2/3/4(v)`, `.mul_mat2/3/4(m)`, `.transpose()`). Every other method has no lowering.
Integer `.dot`: the macro sees no types, so a module that contains a `dot` lowers every `.dot(v)` to the overloaded helper `__gust_dot(a, b)`, whose integer overloads are the sum of the component products in written order and whose float overloads call Slang's `dot`; a module without a `dot` keeps its text unchanged. The reason, measured on slangc, is in [VALIDATION](development/VALIDATION.md) appendix B2.
Reached through `#[gpu_module]`.
Rejected: `x.abs()`, `v.iter()`.
Write instead: write the operation with operators and helpers.
Decision: D02, D14.

### GUST-E0306 `.len()` receiver

`.len()` works on a storage parameter named directly.
Reached through `#[gpu_module]`.
Rejected: `id.len()`, `buffers.out.len()`, and `x.len()` where the name `x` is an array in one scope and something else in another of the same function; a receiver that contains a call or method call (`bags[c.next()].items.len()`, `cells[c.next()].len()`, `c.take_bag().items.len()`: the emitter writes the constant `N` and would drop the call on the GPU while the CPU twin runs it; bind the element to a local first), and a field name that two structs give two lengths or that one struct gives no array.
An array local or parameter has `.len()` too: it emits the declared length, and it stands in an index or under a direct `as u32`/`as i32` cast (GUST-E0334 otherwise). The array needs a written type (`let g: [f32; 4] = ..;`) for the macro to know its length.
On an array field or a buffer element `.len()` is the constant length: `s.items.len()`, `els[i].items.len()` and `cells[i].len()` (the buffer of arrays `cells`), judged by the field name alone because the macro sees no types. Pure index arithmetic in the receiver (`bags[i + 1u32].items.len()`) is accepted. Edge: a user method called `len` on a struct field is this code when another struct has an array field of that name.
Write instead: `out.len()` where `out` is a buffer parameter, or bind the element first (`let e = cells[c.next()]; e.len()`).
Fixture: `tests/ui/array-len-call` (code: none).
Decision: D02.

### GUST-E0307 `.global_id()` receiver

`.global_id()` works on the dispatch-thread parameter named directly.
Reached through `#[gpu_module]`.
Rejected: `other.global_id()`.
Write instead: `id.global_id()` where `id` is the kernel's dispatch-thread parameter.
Decision: D02.

### GUST-E0308 associated constant or foreign path

A path used as a value must be one local, parameter, helper or module `const` name (GUST-E0127), or `Mat2::IDENTITY`, `Mat3::IDENTITY` or `Mat4::IDENTITY`.
Reached through `#[gpu_module]`.
Accepted: `std::f32::consts::PI`, `TAU` and `E`, also under `core::`, spelled as the full path (a `use` is
GUST-E0102). They lower to `f32` literals that round-trip (`float(3.1415927)`); no other path constant is accepted (a constant of the module itself is a bare name).
Rejected: `f32::INFINITY`, `u32::MAX`, `core::f32::consts::LN_2`, `f32::consts::PI`, `Vec4::ZERO`.
Write instead: write the literal, for example `4294967295u32`.
Decision: D06.

### GUST-E0309 const block

A `const { .. }` block has no lowering.
Reached through `#[gpu_module]`.
Rejected: `const { 1u32 }`.
Write instead: write the value directly.
Decision: D02.

### GUST-E0310 struct update syntax

Struct update syntax would copy fields the translator cannot see.
Reached through `#[gpu_module]`.
Rejected: `Pair { first: 9u32, ..old }`.
Write instead: list every field: `Pair { first: 9u32, second: old.second }`.
Decision: D07.

### GUST-E0311 `?` operator

Early return through `?` has no lowering.
Reached through `#[gpu_module]`.
Rejected: `value?`.
Write instead: `if let Some(x) = value { .. }` or `unwrap_or`.
Decision: D14.

### GUST-E0312 unsafe block

The subset has no unsafe code.
Reached through `#[gpu_module]`.
Rejected: `unsafe { .. }`.
Write instead: safe code only.
Decision: D02.

### GUST-E0313 macro in expression position

Macros cannot run inside a GPU module. This code is for a macro used as an expression;
a macro used as a statement is E0805.
Reached through `#[gpu_module]`.
Rejected: `let v = vec![..];`, `let n = len!(x);`.
Write instead: plain expressions.
Decision: D02.

### GUST-E0314 closure

A closure form with no lowering. A closure that is written as `let f = |x: T| -> R { .. };` and captures nothing is accepted (D160); the forms that are not are `async`, `static` and `const` closures, a `for<..>` binder and an attribute on the closure. The other refusals have codes of their own: `move` and captured names GUST-E0329, a closure used as a value GUST-E0330, a missing type GUST-E0331, a closure in a closure GUST-E0332.
Reached through `#[gpu_module]`.
Rejected: `let f = async |x: u32| -> u32 { x };`, `let f = static || -> u32 { 1u32 };`.
Write instead: a plain closure with typed parameters and a result type, or a helper function in the module.
Decision: D02, D160.

### GUST-E0315 await

Async has no meaning on the GPU.
Reached through `#[gpu_module]`.
Rejected: `value.await`.
Write instead: GPU code is synchronous; do async work on the host.
Decision: D02.

### GUST-E0316 reference

References are not part of the value model.
Reached through `#[gpu_module]`.
Rejected: `&x`, `&mut x`. The one exception is the first argument of an atomic call,
`&mut buffer[index]` (see E06xx).
Write instead: pass and return values.
Decision: D02.

### GUST-E0317 division by a literal zero

Slang makes integer division by a literal zero a compile error while rustc treats it as
a runtime panic, so the boundary rejects it. Float division by zero is allowed.
Reached through `#[gpu_module]`.
Rejected: `x / 0u32`, `x % 0`, `x /= 0`, `x %= 0`, and the same zeros negated or in parentheses (`x / (0)`,
`x % -0`), including a zero a `macro_rules!` hands over in an invisible group.
Write instead: guard the divisor before dividing.
Decision: D22.

### GUST-E0318 reference or `@` binding

Binding modes other than a plain move or copy have no lowering.
Reached through `#[gpu_module]`.
Rejected: `let ref x = v;`, `let x @ _ = v;`, `for ref i in ..`, a `ref` parameter.
Write instead: a plain `let x = v;`.
Decision: D02.

### GUST-E0319 `let` pattern must be one identifier

A `let` binds one name, optionally typed, or destructures a tuple into two to eight plain names (`let (a, b) = f();`, `let (a, b): (u32, f32) = f();`, a `mut` name is fine). A nested pattern, `_` and `..` inside the tuple pattern are refused, and so is every other pattern.
Reached through `#[gpu_module]`.
Rejected: `let Pair { first, .. } = p;`, `let ((a, b), c) = t;`, `let (a, _) = t;`, `let (a, ..) = t;`, `let [a, b] = arr;`.
Write instead: `let a = pair.first;`, or bind each element to a name (`let (a, b, c) = t;`).
Fixture: `tests/ui/tuple-nested-pattern`, `tests/ui/tuple-wild-pattern` and `tests/ui/tuple-rest-pattern` (code: none).
Decision: D02, D158.

### GUST-E0320 let-else

`let .. else` needs control-flow lowering the translator does not have.
Reached through `#[gpu_module]`.
Rejected: `let v = x else { return; };`. A refutable pattern such as `let Some(x) = o else { .. };` is E0319.
Write instead: `if let Some(x) = o { .. }`.
Decision: D02.

### GUST-E0321 uniform used as a whole value

A uniform parameter is read one field at a time. Copying or passing the whole struct out of a constant buffer is the construct that crashes slangc on WGSL, and the CPU twin would accept what the GPU cannot compile.
Reached through `#[gpu_module]`.
Rejected: `*params`, `let p = params;`, `(params)` alone, `params` as a function argument, `params.0` (the wrapper's own field, which reaches the whole struct), and `mut params` (a constant buffer is read-only). `params.len()` is GUST-E0306, and a helper taking a uniform is GUST-E0111.
Write instead: read the fields, `params.scale`, `params.view.mul_vec4(p)`, or copy a field into a local.
Decision: D17, D40.

### GUST-E0323 `*=` on a place with a call

In a module that names `Mat2`, `Mat3` or `Mat4`, every `*` is the overloaded product `__gust_mul`, and `x *= y` is
written `x = __gust_mul(x, y)`, which names the place twice. Rust evaluates the place of `*=` once, so a place that is
more than names, fields, literals, indexing, arithmetic, `.global_id()` and `.len()` (a helper call, an `if` or a block
in an index) could not be lowered without evaluating it twice, and the macro refuses it. A module that names no matrix
keeps the plain `*=` and never meets this code.
Reached through `#[gpu_module]`.
Rejected: `out[pick(i)] *= s;` in a module that names a matrix, where `pick` is a helper and `s` a scalar.
Write instead: `out[pick(i)] = out[pick(i)] * m;`, or bind the index first: `let j = pick(i); out[j] *= m;`.
Decision: D17.

### GUST-E0324 qualified math path

The vector and matrix types are the prelude's; a module path to one is not mapped by its last segment, so a user type of the same name in another module cannot be mistaken for it.
Reached through `#[gpu_module]`.
Rejected: `super::Mat4`, `crate::Vec2`, `::Mat4`, `gust::math::Vec4::new(..)`, in a type, a struct literal or a call.
Write instead: the bare name, `Mat4`, `Vec4::new(..)`, `Mat4::IDENTITY`. A `use` item inside the module is still E0102.
Decision: D17, D31.

### GUST-E0325 method is not in the dialect

A method call with arguments whose name is not one the dialect accepts: the methods listed in GUST-E0305 (the message names the method and lists the accepted ones). The math methods not in that list (`powi`, `wrapping_pow`, `checked_pow`) stay refused. Before slice m7.w this case was E0304 with
the text "GPU built-ins do not accept arguments or type arguments", which blamed a built-in that was never called.
`wrapping_div` and `wrapping_rem` are deliberately absent: a divisor of zero (and `MIN / -1`) has no wrapped result, so a "wrapping" division would still leave the domain (KM-01 to KM-03 in [SEMANTICS](SEMANTICS.md)). The same unknown method called without arguments is E0305; a built-in called with arguments it does not take is E0304. A type argument on such a name (`x.checked_add::<u32>(y)`) is this code as well, not E0303.
Reached through `#[gpu_module]`.
Rejected: `x.wrapping_div(y)`, `x.wrapping_rem(y)`, `x.wrapping_pow(2)`, `f.powi(2)`, `x.checked_pow(2)`,
`x.checked_add(y)`, `x.saturating_sub(y)`.
Write instead: the operator or an `if` (`if y != 0 { x / y } else { 0 }`), or one of the accepted methods.
Decision: D22 (the dialect boundary), D87 (the wrapping methods and this code).

### GUST-E0326 unsuffixed integer-literal `let`

An unannotated `let` whose initializer is made only of integer literals without a suffix gives the local no type of
its own. Slang types it `int`, while rustc infers the type from the later uses (`u32` for `d /= y` with `y: u32`), and
the two differ for a division, a comparison, a shift or a cast of the local (`d /= y` with `y >= 2^31` is 0 in Rust and
`0xFFFFFFF9` on the GPU). The error points at the first literal and asks for a suffix or an annotation. Covered: a bare
literal, through parentheses and unary `-` or `!` (`let x = -(7);`); arithmetic and bitwise operators whose operands are
all such literals (`let x = 1 + 2;`); a shift whose left operand is one (`let x = 1 << 3;`, `let x = 1 << n;`, because
the result takes the left operand's type); `Some(..)`, `Ok(..)` or `Err(..)` of such a literal; and `X.unwrap_or(Y)`
with both literal-only (`Some(7).unwrap_or(0)`). The same check runs on the scrutinee of an `if let`
(`if let Some(mut v) = Some(7)`), where the span is again the literal. Not covered, because the initializer has a type
of its own or is not an integer: a suffix, a cast, a name, a field, an index, a call or a method anywhere in the
operands (`let x = 3 * i;`; the one literal-only method is `unwrap_or` above), and a comparison or a `bool`. A float
literal (`let x = 0.0;`) is not covered either, although rustc falls back to `f64` for it where Slang has `float`: see
the float paragraph in [SEMANTICS](SEMANTICS.md). An `if` is a value only as the whole initializer of a `let`, and its
literal arms need a suffix or an annotation to give the local a type (`let x = if c { 1 } else { 2 };` is E0811 for
that, see below; `let x = if c { 1u32 } else { 2u32 };` is fine), so there are no unsuffixed literal arms to cover. A
`match` as a value is GUST-E0419 (an enum or integer `match`) or GUST-E0513 (a `Result` `match`).
`while let` and `let .. else` are E0402 and E0320. The error alone was chosen over inferring the type from the
uses (D86).
The same code covers an operand of `.min(..)`, `.max(..)`, `.clamp(..)` or `.rem_euclid(..)`, receiver included, that is
made only of unsuffixed integer literals (`x.min(3)`, `x.clamp(1, 9u32)`, `3.min(x)`): the macro sees no types, Slang
types the literal `int` while rustc types it from the other operand, and for a `u32` operand the two differ. The message
asks for a suffix (`x.min(3u32)`). A float literal (`f.min(1.0)`) is not covered. The base of `.pow(e)`,
the receiver only, is covered the same way (`3.pow(x)`; the exponent is always a `u32`, so `x.pow(2)` is fine).
Reached through `#[gpu_module]`.
Rejected: `let mut acc = 0;`, `let x = -1;`, `let x = 1 + 2;`, `let x = 1 << 3;`, `let o = Some(7);`,
`let d = Some(7).unwrap_or(0);`, `if let Some(v) = Some(7) { .. }`.
Write instead: `let mut acc = 0u32;`, `let mut acc: u32 = 0;`, `let x: i32 = -1;`.
Decision: D86.

### GUST-E0327 `workgroup_barrier` is a statement with no arguments

`workgroup_barrier();` makes every invocation of the workgroup wait until all of them have reached it, and makes the workgroup memory they wrote visible to the others (`GroupMemoryBarrierWithGroupSync()` in Slang, `workgroupBarrier()` in WGSL, `OpControlBarrier` in SPIR-V). It is called as a statement of its own, ending in `;`, with no arguments; it is not a value, a function pointer or part of an expression.
Reached through `#[gpu_module]`.
Rejected: `workgroup_barrier(1u32);`, `let x = workgroup_barrier();`, `let f = workgroup_barrier;`, `if c { workgroup_barrier() }` (no `;`).
Write instead: `workgroup_barrier();`. Where the barrier may stand is GUST-E0414.
Decision: D42.

### GUST-E0328 method name clashes with a built-in

A method of a module struct becomes a member function of the generated Slang struct and is called as `recv.name(args)`, so its name must not be one that a call already means something else for: a method of the dialect (every name in the list of GUST-E0305, and `unwrap` and the texture methods `load`, `store`, `sample`, `width`, `height` and every other built-in method; GUST-E0325), a vector swizzle (every two to four letters of `x`, `y`, `z`, `w`), a word GUST reserves because it begins a member declaration of a Slang struct or names the struct (`This`, `init`, `property`, `subscript`, `this`), or the name of a field of its own struct (the getter pattern `fn radius(&self)` next to a field `radius`, where `s.radius` and `s.radius()` would collide as Slang members). A helper function and a method must not share a name, and a helper must not be named like a field of the struct whose method calls it: inside the Slang struct an unqualified call finds a member before a free function (measured on slangc 2026.21), so the call would reach the member or fail. The rule is a check of the module, the same for a name in the call of a method and in the call of a helper. Reserved Slang names that every identifier shares are renamed by the emitter and are no clash.
A trait method follows the same rule: its name must not be a name of the dialect or a reserved one, must not be a field of an implementing struct, and must not be the name of an inherent method of an implementing type, because slangc accepts an inherent method and an extension method of one name silently and the call would pick one of them; two traits that declare one method name must not be implemented by the same type. A type parameter follows it too: its name must not be the name of a struct, enum, trait, function or other item of the module, a dialect or primitive type (`Vec4`, `u32`, `bool`, `Option`), one of the id types the emitter maps to `uint3` (`SV_DispatchThreadID`, `SV_GroupThreadID`, `SV_GroupID`, `LocalId`, `GroupId`) or `Self`; a name that only collides in Slang is renamed instead (a generic called `IFloat`, or `float4`, is emitted as `__gust_r_IFloat`), and a type parameter named like a trait of the module is GUST-E0218 first. A closure binding follows it too: the name of a closure (`let f = |x: f32| -> f32 { .. };`) must not be a helper, a method, a name of the dialect (`Some`, `Ok`, `Err`, `None`, the barrier, the subgroup and atomic operations) or any other binding of its function (a parameter, a local, a loop variable, a pattern binding or another closure), so that a call `f(..)` has one meaning. Two closures of the same name in two different functions are fine, and a Slang keyword is no clash: the closure is hoisted under a generated name and its own name is never emitted.
Reached through `#[gpu_module]`.
Rejected: `impl S { fn len(&self) -> u32 { .. } }`, `fn xy(&self) -> f32`, `fn init(&self) -> u32`, `fn v(&self) -> u32` in `struct S { v: u32 }`; for a trait, `trait T { fn len(&self) -> u32; }`, `impl S { fn area(&self) -> u32 { .. } }` next to `impl Shape for S { fn area(&self) -> u32 { .. } }`, `trait A { fn go(&self); } trait B { fn go(&self); }` both implemented for `S`; for a closure, `let helper = |x: f32| -> f32 { x };` next to `fn helper`, `let x = 1.0f32; let x = |a: f32| -> f32 { a };`, two closures `f` in one function.
Write instead: another name, `length`, `radius_value`, `get_v`; for a trait, another name for the inherent method, or one trait method; for a closure, a name that only this closure has.
Fixture (code: none): `tests/ui/method-name-clash`; trait: `tests/ui/trait-inherent-clash` and `tests/ui/trait-reserved-name`; closure: none of its own, `each_closure_refusal_carries_its_code` in `tests/closures.rs` (the refusals; `closure_names_are_unique_per_function_and_a_slang_keyword_is_fine` is the acceptance).
Decision: D154; the trait rule is P18 of spike m9.g0.

### GUST-E0329 closure captures

A closure takes everything it uses as a parameter; it captures nothing. Rust would let the closure read the locals, parameters and buffers of the surrounding function (or `self`, or an earlier closure), but a captured value would be a hidden extra input of the hoisted Slang function, and GUST lowers a closure to a free function that is called with its arguments and nothing else (D160). The check is syntactic and exact: a single identifier in the body of the closure that no parameter, `let`, `for` variable, `if let` or `match` arm of the body binds, is a capture, with one exemption: as the callee of a call, a helper of the module and `Some`, `Ok`, `Err` or a barrier, subgroup or atomic operation are not captures (and `None` as a value, which no `let` can bind). A local that shadows a helper name (`let helper = 2.0f32;`) and is used as a value in the closure is therefore a capture. Paths of two segments (`Vec2::new`, `Mode::A`, `Mat4::IDENTITY`), the paths of struct literals and types, and the method names after a dot are items, not captures. One error is given per closure; it names every captured name, and says when one of them is an earlier closure (a closure cannot call a closure).
A `move` closure is the same error: `move` only decides how Rust captures.
Reached through `#[gpu_module]`.
Rejected: `let a = 2.0f32; let f = |x: f32| -> f32 { x * a };`, a closure that reads `out`, `id`, a `Workgroup` binding, an outer loop variable or `self`, `let quad = |x: f32| -> f32 { double(double(x)) };` with `double` a closure (spike X4), `let f = move |x: f32| -> f32 { x };`.
Write instead: pass the value as a parameter, `let f = |x: f32, a: f32| -> f32 { x * a };` and `f(1.0f32, a)`, or write a helper function in the module.
Fixtures: `tests/ui/x4-closure-calls-closure` and `tests/ui/closure-move` (code: none); the 22 rows (and two method bodies) of the capture table are `the_capture_table_of_closure_bodies` in `tests/closures.rs`.
Decision: D154, D160.

### GUST-E0330 closure used as a value

A closure is called by its name and nothing else: `f(a, b)` after its `let`. It is not a value, so it is not passed, returned, stored, rebound or mutated: the closure expression has to be the whole initializer of an immutable `let` with no type annotation, and the name stands only in call position. This keeps the lowering to one hoisted function per closure and one direct call per use.
Reached through `#[gpu_module]`.
Rejected: `(|x: f32| -> f32 { x })(1.0f32)` (a closure called where it is written), `let mut f = |x: f32| -> f32 { x };`, `let f: fn(f32) -> f32 = |x: f32| -> f32 { x };`, `g(f)` or `apply(|x: f32| -> f32 { x })`, `return f;`, `let h = f;`, a closure expression anywhere but the initializer of a `let` (a call argument, a field, an element, a tail), `f` named without a call.
Write instead: call it, `f(1.0f32)`, or write a helper function when the function has to be passed.
Fixture: `tests/ui/closure-value` (code: none).
Decision: D160.

### GUST-E0331 closure signature

The macro sees no types, so a closure states them all: every parameter is `name: Type`, the result type follows `->`, and the body is a block. A closure with a unit result is refused too, because a closure cannot change anything outside itself and gives its caller a value or nothing worth calling.
Reached through `#[gpu_module]`.
Rejected: `|x| x + 1u32`, `|x: f32| x * 2.0f32`, `|x: f32| -> f32 x`, `|(a, b): (f32, f32)| -> f32 { a }` (a pattern parameter), `|x: f32| -> () { }`.
Write instead: `let f = |x: f32| -> f32 { x * 2.0f32 };`.
Fixture: `tests/ui/closure-untyped` (code: none).
Decision: D160.

### GUST-E0332 closure inside a closure

Each closure is a function of its own, hoisted next to the function that holds it. A closure that holds another would need a function inside a function in the Slang, so the inner closure is refused: bind both in the surrounding function and pass the value of the first to the second as an argument (not the closure itself, GUST-E0330).
Reached through `#[gpu_module]`.
Rejected: `let f = |x: f32| -> f32 { let g = |y: f32| -> f32 { y }; g(x) };`.
Write instead: two `let` bindings in the surrounding function, `let g = |y: f32| -> f32 { y }; let f = |x: f32| -> f32 { x };` and `f(g(1.0f32))`.
Fixture: `tests/ui/closure-nested` (code: none).
Decision: D160.

### GUST-E0333 mutating method on a shared place

A method that takes `&mut self` or `self` would write through its receiver. On a storage buffer element, a uniform or a workgroup array that write is shared with the other invocations, and no statement of the kernel shows it, so a call whose receiver is rooted in such a parameter is rejected at the call. The validator decides from the first identifier of the receiver place (`out` in `out[i].bump()`), by the method name: a name that a `&mut self` or `self` method of any struct of the module has is a mutating call. A `&self` method may be called on any place, the callee reads a copy of the element. A `&mut self` method is accepted on a `let mut` local (and a field or element of one) only, so the same code covers a receiver that is not a place (`make().bump()`, a literal) and a root that is a by-value parameter (Slang passes it as a read-only value; write `let mut copy = c;` first).
Reached through `#[gpu_module]`.
Rejected: `out[0].bump()` and `out[i].bump()` for a storage parameter `out`, `u.bump()` for a uniform, `scratch[l].bump()` for a workgroup array, when a method `bump` takes `&mut self`; `lid.bump()` and `gid.bump()` (invocation ids) too. A texture receiver (`tex.bump()`) is GUST-E0735 instead, because the texture methods are checked first.
Write instead: copy the element to a local, call the method on the local and store the result, `let mut c = out[i]; c.bump(); out[i] = c;`.
Names are compared without a raw prefix (`r#out[0].bump()` is the same root as `out`), and a `let mut p = p;` in a block ends with that block: after it, `p` is the by-value parameter again.
A `&mut self` or `self` method of a trait impl counts like an inherent one, and so does a trait path call, which is the method call before the check runs: `Shape::grow(&mut bufs[i], 1u32)` is this code.
Fixture: `tests/ui/method-mut-on-storage` and `tests/ui/trait-mut-on-storage` (code: none).
Decision: D154.

### GUST-E0334 `usize` outside an index

`usize` has no GPU width, and the macro has no types to tell where it would be 32 bits. It is accepted in one position, as the cast of an index: `a[i as usize]`, `a[(i + 1u32) as usize]`, and `x[a.len() - 1]`; the emitter lowers the cast like `as u32` (`a[uint(i)]`, so a `bool` or a signed source indexes as in Rust). Every other `usize` is refused: a local, parameter, field or return type, a cast that is not the whole index, and `a.len()` outside an index (a `.len()` directly cast to `u32`, `i32` or `f32` is accepted too).
Reached through `#[gpu_module]`.
Rejected: `let n: usize = 3;`, `fn f(n: usize)`, `let n = i as usize; a[n]`, `a.len()` as a value of a `u32` place, `(i as usize) as u32`.
Write instead: keep the index a `u32` and cast it where it is used, `a[i as usize]`; write `a.len() as u32` for the length.
Fixture: `tests/ui/array-usize-local`, `tests/ui/array-usize-param` and `tests/ui/array-usize-cast` (code: none).
Decision: D159.

### GUST-E0335 constant shift amount outside the width

A shift whose right operand is a constant outside 0..32 (every integer of the dialect is 32 bits). rustc refuses the
same shift when building (its deny-by-default `arithmetic_overflow` lint; `cargo check` does not report it), and WGSL
refuses a constant shift amount of the width or more, so naga would reject the generated shader with an error that is
not a GUST diagnostic. The macro refuses it first. A constant amount is an integer literal with any suffix or none,
through parentheses, a negation and `as u32`, `as uint`, `as i32` or `as int` casts; a literal too large for any
integer is refused too.
Known gap: the macro folds no arithmetic. A constant it does not see (a sum such as `30u32 + 4u32`, a `let` local
bound to a literal, a float literal cast) passes the macro; Slang folds it to a constant, naga rejects the WGSL, and
rustc refuses it when building. Only an amount Slang cannot fold (from a buffer, a parameter, a loop variable) is
run-time, and only that kind is masked to its low 5 bits on the GPU (KM-04).
Reached through `#[gpu_module]`.
Rejected: `x << 34u32`, `x >> 32`, `v <<= 32u32`, `v >>= 33u32`, `x << ((40i32) as u32)`, `x << (40 as uint)`,
`v >> -1i32`.
Write instead: a smaller constant (`x << 31u32` is accepted), or the mask written out when wrapping is wanted:
`x << (34 & 31)` is `x << 2`.
Fixture: `tests/ui/shift-literal`, `tests/ui/shift-assign-suffixed`, `tests/ui/shift-cast-paren` and
`tests/ui/shift-negative` (code: none); `tests/ui/shift-ok` is the accepted
counterpart.
Decision: coordinator ruling, review m9.d1c S3.

## E04xx: control flow and loops

A GPU thread must always terminate and must never wait on another workgroup, so the
only loop is `for i in start..end` (D18).

### GUST-E0401 `loop`

A `loop` has no fixed trip count.
Reached through `#[gpu_module]`.
Rejected: `loop { .. }`.
Write instead: `for i in 0u32..n { .. break; }`.
Decision: D18.

### GUST-E0402 `while`

A `while` loop has no fixed trip count.
Reached through `#[gpu_module]`.
Rejected: `while cond { .. }`.
Write instead: `for i in 0u32..n { if !cond { break; } .. }`.
Decision: D18.

### GUST-E0403 loop label

Labelled jumps have no lowering.
Reached through `#[gpu_module]`.
Rejected: `'outer: for ..`, `break 'outer;`, `continue 'x;`.
Write instead: a flag variable or a helper function that returns early.
Decision: D18.

### GUST-E0404 `break` or `continue` outside a loop

A jump needs an enclosing `for` loop.
Reached through `#[gpu_module]`.
Rejected: `break;` or `continue;` with no enclosing `for`.
Write instead: remove it, or move it inside the loop.
Decision: D18.

### GUST-E0405 `break` or `continue` as a value

They are statements only.
Reached through `#[gpu_module]`.
Rejected: `let v = break;`.
Write instead: `break;` on its own line.
Decision: D18.

### GUST-E0406 `break` with a value

Only `loop` can break with a value, and `loop` is not supported.
Reached through `#[gpu_module]`.
Rejected: `break 3u32;`.
Write instead: assign to a `let mut` local, then `break;`.
Decision: D18.

### GUST-E0407 mutable loop variable

Slang's counter would diverge from Rust's fresh per-iteration binding.
Reached through `#[gpu_module]`.
Rejected: `for mut i in 0u32..n { i += 1u32; }`.
Write instead: `for i in 0u32..n { let mut j = i; j += 1u32; }`.
Decision: D18.

### GUST-E0408 loop variable pattern

The loop variable is one name.
Reached through `#[gpu_module]`.
Rejected: `for (a, b) in 0u32..n`.
Write instead: a single identifier or `_`.
Decision: D18.

### GUST-E0409 loop iterable

Only an exclusive integer range is iterable.
Reached through `#[gpu_module]`.
Rejected: `for v in input`, `for v in input.iter()`, `for x in a` for an array `a` (iterate the indexes, `for i in 0u32..4u32 { let x = a[i as usize]; .. }`).
Write instead: `for i in 0u32..input.len() { let v = input[i]; .. }`.
Decision: D18.

### GUST-E0410 inclusive range

When `end` is the type maximum the Slang counter never exceeds it and the loop would
not terminate.
Reached through `#[gpu_module]`.
Rejected: `for i in 0u32..=n`.
Write instead: `for i in 0u32..n + 1u32` (mind overflow at the type maximum).
Decision: D18.

### GUST-E0411 open range

The trip count must be fixed at loop entry.
Reached through `#[gpu_module]`.
Rejected: `for i in 0u32..`, `for i in ..n`.
Write instead: give both bounds.
Decision: D18.

### GUST-E0412 unsuffixed integer-literal bound

Slang would type a bare literal `int` where rustc may infer `u32`.
Reached through `#[gpu_module]`.
Rejected: `for i in 0..n`, `for i in 0u32..(-4)`.
Write instead: `for i in 0u32..n`.
Decision: D18.

### GUST-E0413 range as a value

Ranges exist only as the iterable of a `for`.
Reached through `#[gpu_module]`.
Rejected: `let r = 0u32..4u32;`.
Write instead: use the bounds directly.
Decision: D18.

### GUST-E0414 barrier at a position not every invocation reaches

A control barrier is undefined unless every invocation of the workgroup reaches it the same number of times. The dialect cannot prove that for arbitrary control flow, so it admits two positions in a kernel that uses workgroup memory or a barrier: a statement of the kernel body, and a statement of the body of a `for` loop that is itself a statement of the kernel body and whose range is two integer literals (`for round in 0u32..8u32`). Every invocation runs that loop for the same trip count. A barrier anywhere else is rejected: in an `if` or a block, in a loop whose bounds are not two literals, in a loop nested in another loop, and in a helper, a method or a map function (a helper or a method may be called under a condition). `while` and `loop` are rejected for their own sake (GUST-E0402, GUST-E0401), so a barrier in one is reported by that code and not by this one.
Reached through `#[gpu_module]`. The check runs when the rest of the function has been accepted, so a function holds one report, not two.
Rejected: `if lid.x < 8u32 { workgroup_barrier(); }`, `for r in 0u32..4u32 { if r == 1u32 { workgroup_barrier(); } }`, `for r in 0u32..4u32 { for q in 0u32..4u32 { workgroup_barrier(); } }`, `for r in 0u32..n { workgroup_barrier(); }`, `fn sync() { workgroup_barrier(); }`, `impl S { fn sync(&self) { workgroup_barrier(); } }`.
Fixture: `tests/ui/barrier-in-if`, `tests/ui/barrier-in-nested-for`, `tests/ui/barrier-in-helper`, and `tests/ui/barrier-in-while` (GUST-E0402; the `while` is rejected first) (code: none).
Write instead: do the guarded work in an `if` and call the barrier after it, at the top level of the kernel body or of a literal-range loop.
Decision: D42.

### GUST-E0415 `return` in a kernel with workgroup memory or a barrier

An invocation that returns early never reaches the barriers the others wait at, so a kernel that uses workgroup memory or a barrier has no `return`: its body ends by falling off the end. A `return` in a helper that such a kernel calls is fine; the helper contains no barrier. The `?` operator is an early exit too, so the barrier pass also rejects it in such a kernel with this code; today GUST-E0311 rejects `?` in every function first, so the pass is the default that holds if a later slice admits `?` (tested by calling the pass directly). A kernel that calls a subgroup operation (D140) is held to the same rule, because the operation is a rendezvous of the subgroup too; its message then leads with the subgroup case.
Reached through `#[gpu_module]`.
Rejected: `workgroup_barrier(); return;`, `if lid.x == 0u32 { return; }` in a kernel that has a `Workgroup` parameter, and a `return` in an arm of an enum `match` of such a kernel (a `return` in an arm of a helper is legal).
Fixture: `tests/ui/return-in-barrier-kernel` and `tests/ui/x2-return-in-match-arm` (code: none).
Write instead: guard the rest of the work with `if`.
Decision: D42.

### GUST-E0416 `break` or `continue` in a loop that holds a barrier

A `break` or `continue` lets some invocations leave a loop, or skip the rest of an iteration, while the others wait at a barrier inside it. The rule covers every unlabelled `break` and `continue`, conditional or not, whose innermost loop contains a `workgroup_barrier()`. A loop without a barrier may use its own `break` and `continue`. A labelled `break` or `continue` is rejected in a kernel with workgroup memory or a barrier by the barrier pass with this code, whichever loop holds the barrier; today a loop label is GUST-E0403 in every kernel and that error comes first, so the pass is the default that holds if a later slice admits labels (tested by calling the pass directly). The `?` operator is GUST-E0415 in such a kernel and GUST-E0311 in every function; no second report is made. The same holds for a loop that holds a subgroup operation (D140).
Reached through `#[gpu_module]`.
Rejected: `for r in 0u32..4u32 { if r == 2u32 { break; } workgroup_barrier(); }`, `for r in 0u32..4u32 { if r == 2u32 { continue; } workgroup_barrier(); }`.
Fixture: `tests/ui/break-in-barrier-loop`, `tests/ui/continue-in-barrier-loop`, `tests/ui/labelled-break-in-barrier-kernel` (GUST-E0403) and `tests/ui/question-mark-in-barrier-kernel` (GUST-E0311) (code: none).
Write instead: run the loop to its end and guard the work in each iteration with `if`.
Decision: D42.

### GUST-E0417 `break` or `continue` in an arm of an enum `match`

A statement `match` on an enum is a Slang `switch`, and in Slang a `break` ends the `switch`, not the loop around it, so a `break` written in an arm and aimed at an enclosing `for` loop would mean something else on the GPU than in Rust. A `continue` is refused for symmetry with `break`, not because it would go wrong: measured, Slang's `continue` inside a `switch` does continue the loop around it (the refusal is conservative, and can be lifted by a later slice). The rule covers an unlabelled `break` or `continue` whose innermost enclosing construct is an arm, however deep the `if`s inside it; a `for` loop inside the arm is its own target, and a jump after the `match` is the loop's.
Reached through `#[gpu_module]`.
Rejected: `for k in 0u32..4u32 { match m { Mode::A => { break; } _ => { } } }`, the same with `continue;`, and a `break` in an arm of a `match` nested in an arm.
Write instead: set a flag in the arm and test it after the `match`, `if done { break; }`, or move the `match` into a helper that returns.
Fixture: `tests/ui/match-break-in-arm` (code: none).
Decision: D157.

### GUST-E0418 guard on an enum `match` arm

A statement `match` on an enum lowers to a `switch`, which has no guards, and a guard (`Mode::A if x > 1 => ..`) would make the coverage of the arm depend on a run-time value. The arm takes no `if`.
Reached through `#[gpu_module]`.
Rejected: `match m { Mode::A if x > 1u32 => { .. } _ => { .. } }`.
Write instead: test the condition inside the arm with an `if`.
Fixture: `tests/ui/match-guard` (code: none).
Decision: D157.

### GUST-E0419 value `match` outside a `let`, or with no visible type

A `match` that gives a value is a Slang `switch` whose arms assign a local, and Slang needs the local declared with its type before the `switch`. So the value form is accepted in one place only, the initializer of a `let`: with a type (`let x: T = match e { .. };`), or without one when an arm shows the type by the rule of an untyped value `if` (a suffixed literal, a `bool`, a comparison, an `as` cast, a vector constructor; `let x = match v { 0 => 1u32, _ => 2u32 };` is a `u32`; SEMANTICS.md, sections 9 and 18). The same `match` as the initializer of an untyped `let` whose arms show no type (unsuffixed literals, a call in each arm, a struct literal), as an argument, an operand, the value of an assignment, a `return`, a `for` bound, a condition or the tail of a function with a result type (`fn f(v: u32) -> u32 { match v { 0 => 1u32, _ => 2u32 } }`) is refused with this code; a tail `match` whose arms `return` or are unit blocks is the statement form and stays accepted. A `match` on a `Result` in these places keeps GUST-E0513. Each arm gives a value: an expression, or a block whose last line is an expression without `;` (or a `return`), anything else is GUST-E0518.
Reached through `#[gpu_module]`.
Rejected: `let x = match v { 0 => 1, _ => 2 };`, `let x = match v { 0 => f(1u32), _ => f(2u32) };`, `out[i] = match v { .. };`, `f(match v { .. })`, `1u32 + match v { .. }`, and `match v { .. }` as the tail of a function that gives a `u32`.
Write instead: `let x: u32 = match v { 0 => 1, _ => 2 };`, or `let x: u32 = match v { 0 => f(1u32), _ => f(2u32) };`, or suffix one arm (`let x = match v { 0 => 1u32, _ => 2 };`), and use `x`; bind any other position to a local first.
Fixtures: `tests/ui/match-value-untyped`, `tests/ui/match-value-position` and `tests/ui/match-value-tail` (code: none); the control case is `tests/ui/match-value-ok`.
Decision: D157, D220.

### GUST-E0421 `&mut self` call whose evaluation order differs from Rust's

A call of a `&mut self` method is refused where the GPU would evaluate it in another order than Rust (a method that only reads, a `self` method and a helper have no effect to reorder). These places:
- the start or the end of a `for` range: the emitted Slang loop evaluates the end bound before the start bound, where Rust evaluates the start first (`for i in c.n..c.next()`); a call of a closure in a bound is refused too (a closure cannot change anything, but the bound is evaluated once by the loop and the rule is kept conservative; `for i in 0u32..f(n)`, fixture `tests/ui/for-bound-closure`);
- anywhere in the place (the assignee) of `=` or of a compound assignment: Rust evaluates the assigned value before the place, Slang evaluates a call inside the place first (`out[c.next()] = c.next()` writes another element, `out[d.bump()] = d.n` stores the new value);
- an indexed place whose index reads a root that a `&mut self` call in the assigned value changes, for `=` and every compound assignment: `a[s.n as usize] = s.bump()` on an array local, `out[c.n] = c.next()` and `out[c.n] += c.next()` on a storage buffer, `wg[w.n] = w.bump()` on workgroup memory. Rust evaluates the value first and the index after it; slangc evaluates the index first, and its order changed between releases, so GUST refuses the form instead of relying on either;
- the value of `*=` in a module that names `Mat2`, `Mat3` or `Mat4`: it is lowered to `place = __gust_mul(place, value)`, which reads the place before the call and loses the method's write;
- the value of `/=`, `%=` or `^=` on an indexed place: `/=` and `%=` lower to `inout` helpers (`__gust_div_assign`, `__gust_rem_assign`) and Slang computes the index before the call, so `out[c.n] /= c.next()` changes another element than Rust; `^=` is the plain operator since m14.xorrm and stays refused here as a conservative rule until its order is measured (a place with no index, `e.n /= e.bump()`, has no address to compute early; no other operator lowers through a helper).

A raw identifier is the same name as the plain one (`a[r#s.n as usize] = r#s.bump()` and the mixed spellings are refused like `a[s.n as usize] = s.bump()`; fixture `tests/ui/array-order-place-raw`).

Forms that already match Rust stay accepted: `c.n += c.bump()`, `e.n /= e.bump()` (a place with no index has no address to compute early), a struct literal that holds a call, an index that names no mutated root (`a[k as usize] = s.bump()`), and `*=` with a call in a module without a matrix. The measurements behind the order of Slang are in [VALIDATION](development/VALIDATION.md) appendix B3.
Reached through `#[gpu_module]`.
Rejected: `for i in 0u32..c.next() { .. }`, `for i in c.n..c.next() { .. }`, `out[c.next()] = v;`, `out[c.next()] += v;`, `out[c.n] /= c.next();` (also `%=`, `^=`), `c.n *= c.bump();` (with a matrix in the module), when `next` and `bump` take `&mut self`.
Write instead: call the method before the statement and use the value, `let n = c.next(); for i in 0u32..n { .. }` or `let k = c.next(); out[k] = v;`.
Fixture: `tests/ui/for-bound-mutating`, `tests/ui/method-mutating-in-assignee`, `tests/ui/array-order-place` (and `array-order-place-raw`, the raw spelling `a[r#s.n as usize] = r#s.bump()`) and `tests/ui/array-order-storage` and `tests/ui/array-order-field` (code: none).
Decision: D154.

## E05xx: Option and Result

`Option<T>` lowers to Slang `Optional<T>` and `Result<T, T>` to a tagged struct, bounded
to locals and helper signatures (D14).

### GUST-E0501 Option layout

`Option` has no proven storage layout, so it cannot sit in a struct field or a buffer
element type.
Reached through `#[gpu_module]`.
Rejected: `struct S { slot: Option<u32> }`, `RWStructuredBuffer<Option<u32>>`.
Write instead: keep `Option` values in locals and helper functions.
Decision: D14, D09.

### GUST-E0502 Option payload

The payload is a single supported scalar or module struct.
Reached through `#[gpu_module]`.
Rejected: `Option<Option<u32>>`, `Option<(u32, u32)>`, `Option<Storage<u32>>`.
Write instead: `Option<u32>` or `Option<MyStruct>`.
Decision: D14.

### GUST-E0503 Result layout

As E0501, for `Result`.
Reached through `#[gpu_module]`.
Rejected: `struct S { r: Result<u32, u32> }`, `RWStructuredBuffer<Result<u32, u32>>`.
Write instead: keep `Result` values in locals and helper functions.
Decision: D14, D09.

### GUST-E0504 Result shape

Slang cannot infer an absent type parameter, so both payloads must be the same type.
Reached through `#[gpu_module]`.
Rejected: `Result<u32, i32>`, `Result<Option<u32>, Option<u32>>`.
Write instead: `Result<u32, u32>`.
Decision: D14.

### GUST-E0505 `Some` arguments

`Some` wraps exactly one value.
Reached through `#[gpu_module]`.
Rejected: `Some(1u32, 2u32)`.
Write instead: `Some(1u32)`.
Decision: D14.

### GUST-E0506 `Ok` or `Err` arguments

`Ok` and `Err` wrap exactly one value.
Reached through `#[gpu_module]`.
Rejected: `Ok()`, `Err(1u32, 2u32)`.
Write instead: `Ok(1u32)`.
Decision: D14.

### GUST-E0507 variant used as a value

`Some`, `Ok` and `Err` exist only as calls.
Reached through `#[gpu_module]`.
Rejected: `let f = Some;`, `Ok` or `Err` without a call.
Write instead: call it with one argument.
Decision: D14.

### GUST-E0508 predicate arguments

The `is_*` predicates take no arguments.
Reached through `#[gpu_module]`.
Rejected: `o.is_some(1u32)`.
Write instead: `o.is_some()`.
Decision: D14.

### GUST-E0509 `unwrap_or` arguments

`unwrap_or` takes the default as its one argument.
Reached through `#[gpu_module]`.
Rejected: `o.unwrap_or(1u32, 2u32)`.
Write instead: `o.unwrap_or(1u32)`.
Decision: D14.

### GUST-E0510 `unwrap` and `expect`

GPU code cannot panic.
Reached through `#[gpu_module]`.
Rejected: `o.unwrap()`, `r.expect("msg")`.
Write instead: `o.unwrap_or(default)` or `if let Some(x) = o { .. }`.
Decision: D14.

### GUST-E0511 `if let` pattern

Only `Some(identifier)` and `Ok(identifier)` have a lowering.
Reached through `#[gpu_module]`.
Rejected: `if let Some(_) = o`, `if let None = o`, `if let Some(1) = o`.
Write instead: `if let Some(x) = o { .. }` or test with `is_none()`.
Decision: D14.

### GUST-E0512 `if let` position

`if let` is the whole condition of an `if`, not part of a larger expression.
Reached through `#[gpu_module]`.
Rejected: `if let Some(v) = o && v > 0u32 { .. }`.
Write instead: nest an `if` inside the `if let`.
Decision: D14.

### GUST-E0513 Result match as a value

A `match` on a `Result` is a statement, not an expression with a value (an enum or integer `match` that gives a value is GUST-E0419 outside a `let` initializer). For the statement form of an enum or integer `match` this also fires when an arm ends in a value (an expression without `;`, such as `Mode::A => { c.reset() }`): end the arm's last statement with `;`.
Reached through `#[gpu_module]`.
Rejected: `let x = match r { Ok(v) => { v } Err(e) => { e } };`.
Write instead: assign inside the arms to a `let mut` local, and end the match with `;`.
Decision: D14.

### GUST-E0514 Result match needs a terminating semicolon

A statement `match` on a `Result` ends with `;`.
Reached through `#[gpu_module]`.
Rejected: `match r { .. }` without a `;` in statement position.
Write instead: `match r { .. };`.
Decision: D14.

### GUST-E0515 match scrutinee

Only a known `Result<T, T>` local, parameter or same-module helper call can be matched in a `Result` match, and only a local, a parameter, a call or a variant of a known enum in an enum `match` (a larger expression is bound to a local first); an integer `match` takes any `u32` or `i32` expression.
Reached through `#[gpu_module]`.
Rejected: a match on an `Option`, `match a + b { E::A => { .. } .. }` (an enum pattern on a larger expression), a `match` of `_` alone on something that is not an enum, and a `match` on a tuple (there are no tuple patterns).
Write instead: bind the value to a `Result<T, T>` local first, or use `if let` for `Option`; destructure a tuple (`let (a, b) = t;`) and match on a part.
Fixture: `tests/ui/tuple-scrutinee` (code: none).
Decision: D14, D158.

### GUST-E0516 match arm attribute

A match arm carries no attributes, in a `Result` match or in an enum `match`.
Reached through `#[gpu_module]`.
Rejected: `#[allow(unused)] Ok(x) => { .. }`.
Write instead: remove the attribute.
Decision: D14.

### GUST-E0517 match guard

A match arm has no guard.
Reached through `#[gpu_module]`.
Rejected: `Ok(x) if x > 0u32 => { .. }`.
Write instead: test inside the arm body.
Decision: D14.

### GUST-E0518 match arm block

Each arm body is a block, in a `Result` match and in a statement `match` on an enum or an integer; in a value `match` an arm is an expression, or a block that ends in an expression without `;` (or in a `return`), and a value arm whose block ends any other way is this code too. A `match` that gives a value outside a `let` initializer is GUST-E0419, not this code, except in the tail of a nested block or an `if`, which still reports this code (an open nit in NEXT_TASKS).
Reached through `#[gpu_module]`.
Rejected: `Ok(x) => x`, `E::A => 1u32,` in a statement `match`, and in a value `match` an arm block that ends in a statement (`E::A => { let t = 1u32; }`).
Write instead: `Ok(x) => { .. }`, `E::A => { .. }`, and for a value arm an expression or a block that ends in one.
Decision: D14, D157.

### GUST-E0519 match binding

Bindings are plain identifiers.
Reached through `#[gpu_module]`.
Rejected: `Ok(mut x)`, `Ok(ref x)`, `Ok(x @ _)`.
Write instead: `Ok(x)` and copy into a `let mut` local when needed.
Decision: D14.

### GUST-E0520 match arm count

Exactly one `Ok` arm and one `Err` arm.
Reached through `#[gpu_module]`.
Rejected: a match with only `Ok`, or two `Ok` arms.
Write instead: one arm each.
Decision: D14.

### GUST-E0521 match pattern

In a `Result` match the arm patterns are `Ok(identifier)` and `Err(identifier)`; in an enum `match` they are `E::A`, `E::A | E::B` and `_` (the enum's own variants, each named once, none after `_`); in an integer `match` on a `u32` or `i32` they are integer literals (`0`, `1 | 2`, `3u32`, `-1i32`, within 32 bits, each value once) and a final `_`, which is required. A pattern of another shape is refused with this code: a range, a binding, a constant (`u32::MAX`), a `bool`, float or character literal, a literal of another integer type, a value out of range, a repeated or unreachable arm, a missing `_` in an integer `match`, and a mix of variants and literals.
Reached through `#[gpu_module]`.
Rejected: `_ => { .. }` in a `Result` match, `Ok((x, y)) => { .. }`, in an enum `match` a variant of another enum, a variant named twice or after `_`, a binding or a literal, and in an integer `match` `0u32..=3u32`, `n`, `u32::MAX` or no `_`.
Fixtures: `tests/ui/match-pattern-range`, `tests/ui/match-pattern-binding`, `tests/ui/match-pattern-const` and `tests/ui/match-pattern-repeat` (code: none).
Write instead: `Ok(x) => { .. }` and `Err(e) => { .. }`.
Decision: D14.

## E06xx: atomics

Atomics are statement calls on `&mut buffer[index]` of a `RWStructuredBuffer<u32>` or
`RWStructuredBuffer<i32>` (T10, see [the task](development/tasks/T10-atomics.md)).
The first argument has three shapes to get right, each with its own code: a reference
(E0602), a mutable one (E0608), to an indexed element (E0609) of a named buffer (E0610).

### GUST-E0601 atomic argument count

`atomic_add`, `atomic_min`, `atomic_max` and `atomic_exchange` take 2 arguments;
`atomic_compare_exchange` takes 3.
Reached through `#[gpu_module]`.
Rejected: `atomic_add(&mut c[0])`, `atomic_compare_exchange(&mut c[0], 1u32)`.
Write instead: pass the right number of arguments.
Decision: T10.

### GUST-E0602 atomic first argument is not a reference

The first argument of an atomic operation is a reference to a buffer element.
Reached through `#[gpu_module]`.
Rejected: `atomic_add(counter, 1u32)`, `atomic_add(0u32, 1u32)`.
Write instead: `atomic_add(&mut c[0], 1u32)`.
Decision: T10.

### GUST-E0603 atomic buffer parameter

The buffer must be a read-write buffer parameter.
Reached through `#[gpu_module]`.
Rejected: an atomic on a `StructuredBuffer` parameter or an unknown name.
Write instead: declare the parameter as `mut c: RWStructuredBuffer<u32>`.
Decision: T10.

### GUST-E0604 atomic element type

Atomics work on 32-bit integer elements only.
Reached through `#[gpu_module]`.
Rejected: an atomic on `RWStructuredBuffer<f32>`.
Write instead: use a `u32` or `i32` buffer.
Decision: T10.

### GUST-E0605 signed `atomic_min` or `atomic_max`

Slang and WGSL support them for unsigned elements only.
Reached through `#[gpu_module]`.
Rejected: `atomic_min(&mut c[0], 1i32)`.
Write instead: use a `u32` buffer.
Decision: T10.

### GUST-E0606 atomic as a value

Atomics are statements; the old value is not returned. The exceptions are `atomic_add` and `atomic_exchange` as the whole initializer of a `let`.
Reached through `#[gpu_module]`.
Rejected: `let old = atomic_min(&mut c[0], 1u32);`, `if atomic_compare_exchange(..) { .. }`, `out[atomic_add(&mut c[0], 1u32) as usize] = 1u32;`, `let old = atomic_add(&mut c[0], 1u32) + 1u32;`, `out[0] = atomic_exchange(&mut c[0], 1u32);`, `let old = if c { atomic_exchange(&mut c[0], 1u32) } else { 0u32 };` (a branch tail is not the whole initializer).
Write instead: call it as a statement on its own line; for the old value of `atomic_add` or `atomic_exchange`, `let old = atomic_exchange(&mut c[0], 1u32);` and use `old` afterwards.
Decision: T10.

### GUST-E0607 direct access to an atomic buffer

In a kernel that uses a buffer atomically, ordinary reads and writes of it are rejected.
Reached through `#[gpu_module]`.
Rejected: `out[id.x] = c[0];` after `atomic_add(&mut c[0], 1u32);`.
Write instead: use a separate non-atomic buffer, or read after the dispatch on the host.
Decision: T10.

### GUST-E0608 atomic reference is not mutable

The reference must be `&mut`, since the operation writes the element.
Reached through `#[gpu_module]`.
Rejected: `atomic_add(&c[0], 1u32)`.
Write instead: `atomic_add(&mut c[0], 1u32)`.
Decision: T10.

### GUST-E0609 atomic operand is not a buffer element

The reference must point at an indexed element, not a whole value.
Reached through `#[gpu_module]`.
Rejected: `atomic_add(&mut c, 1u32)`, `atomic_add(&mut local, 1u32)`.
Write instead: `atomic_add(&mut c[0], 1u32)`.
Decision: T10.

### GUST-E0610 atomic receiver is not a named buffer

The indexed value is a buffer parameter named directly.
Reached through `#[gpu_module]`.
Rejected: `atomic_add(&mut s.items[0], 1u32)`, `atomic_add(&mut (c)[0], 1u32)`.
Write instead: `atomic_add(&mut c[0], 1u32)`.
Decision: T10.

## E07xx: macro entry and `#[kernel]` options

### GUST-E0701 `#[gpu_module]` and `#[gpu_fn]` take `route = "<tag>"` and `crate = <path>`

The attribute has two options, each at most once and in either order: `route = "<tag>"` (build-time routing: GUST-E0748, GUST-E0749) and `crate = <path>`, where `gust` is for a crate that reaches it through another crate's `pub use gust;` (the path starts with `::` or `crate::`, has plain segments only and no generic arguments). Anything else, a repeated option and a malformed path included, is this error.
Reached through `#[gpu_module]`, and through a `#[gpu_fn(..)]` with arguments inside a `#[gpu_module]` module (it takes none: the module's own `route` and `crate` apply, m14.mapw1). A malformed `crate(..);` clause of `par_for!` is GUST-E0719 instead. The provisional options `lib` and `include(<path>)` of a module (shared modules, m14.g1inc) are accepted, and their own mistakes are GUST-E0771.
Rejected: `#[gpu_module(debug)] mod shaders { ... }`, `#[gpu_module(route = 5)]`, `#[gpu_module(route = "a", "b")]`, `#[gpu_module(route = "a", route = "b")]`, `#[gpu_module(crate = inner::gust)]`, `#[gpu_module(crate = ::inner::gust, crate = ::inner::gust)]`. Also rejected: `#[gpu_module] mod m { #[gpu_fn(route = "x")] pub fn f(x: f32) -> f32 { x } }`.
Write instead: `#[gpu_module] mod shaders { ... }`, `#[gpu_module(route = "physics")] mod shaders { ... }` with the tag declared in `Cargo.toml`, or `#[gpu_module(crate = ::inner::gust)] mod shaders { ... }`.
Decision: D02, D65, D48.

### GUST-E0702 item does not fit the attribute, or does not parse as an item

`#[gpu_module]` goes on an inline module whose body parses as Rust, and `#[gpu_fn]` on a free scalar function (the
map calls of D60, GUST-E0714). The message after the code is `syn`'s own parse error when the
tokens are not an item.
Reached through `#[gpu_module]` and `#[gpu_fn]`.
Rejected: `#[gpu_module] struct S;`, `#[gpu_module] const X: u32 = 1;`, `#[gpu_module] use ..;`, `#[gpu_module] fn f() {}` (the message names `#[gpu_fn]`), `#[gpu_fn] mod m {}` (the message names `#[gpu_module]`), `#[gpu_fn] struct S;`, a module with a syntax
error inside, or tokens that do not parse as an item.
Write instead: put the item inside `#[gpu_module] mod shaders { ... }` and fix the syntax error, or use the attribute that fits the item.
Decision: D02, D60.

### GUST-E0703 duplicate `#[kernel]`

A function is a kernel once.
Reached through `#[gpu_module]`.
Rejected: two `#[kernel]` attributes on one function.
Write instead: one `#[kernel]` or `#[kernel(workgroup_size(x, y, z))]`.
Decision: D02.

### GUST-E0704 duplicate `workgroup_size`

The workgroup size is stated once.
Reached through `#[gpu_module]`.
Rejected: `#[kernel(workgroup_size(8, 8, 1), workgroup_size(4, 4, 1))]`.
Write instead: state `workgroup_size` once.
Decision: D02.

### GUST-E0705 wrong workgroup dimension count

A workgroup has three dimensions.
Reached through `#[gpu_module]`.
Rejected: `#[kernel(workgroup_size(8, 8, 1, 1))]`.
Write instead: exactly three dimensions; use `1` for unused ones.
Decision: D02.

### GUST-E0706 zero workgroup dimension

A dimension of zero would dispatch no threads.
Reached through `#[gpu_module]`.
Rejected: `#[kernel(workgroup_size(0, 1, 1))]`.
Write instead: every dimension at least `1`.
Decision: D02.

### GUST-E0707 unknown `#[kernel]` option

`workgroup_size`, `cpu` and `shape` are the only `#[kernel]` options.
Reached through `#[gpu_module]`.
Rejected: `#[kernel(threads(64))]`.
Write instead: `#[kernel(workgroup_size(x, y, z))]`, `#[kernel(cpu = "unsupported")]` or `#[kernel(shape = grid)]`.
Decision: D02, D26.

### GUST-E0708 malformed `#[kernel]` attribute

Reported for attribute syntax that `syn` rejects before an option is recognised: a
missing comma, a dimension that is not an integer literal, fewer than three dimensions,
a `cpu` value that is not a string literal, a `cpu` without a value.
The message after the code is `syn`'s own.
Reached through `#[gpu_module]`.
Rejected: `#[kernel(workgroup_size(8, 8))]`, `#[kernel(workgroup_size(a, 1, 1))]`, `#[kernel(cpu = 1)]`,
`#[kernel(cpu)]`.
Write instead: `#[kernel(workgroup_size(8, 8, 1))]` or `#[kernel(cpu = "unsupported")]`.
Decision: D02.

### GUST-E0709 unknown `cpu` value

`cpu` opts a kernel out of its CPU twin, which the macro otherwise emits under `cfg(test)` or
`--cfg gust_dual`. The only value is `"unsupported"`. `"lockstep"` would name a CPU twin that runs a barrier kernel
one workgroup at a time on scoped threads; GUST defines no CPU strategy for barrier kernels (D118), so it is rejected
with the same code as any other unknown value, with a message of its own that says that.
Reached through `#[gpu_module]`.
Rejected: `#[kernel(cpu = "off")]`, `#[kernel(cpu = "lockstep")]`.
Fixture: `tests/ui/kernel-cpu-bad-value` and `tests/ui/kernel-cpu-lockstep` (code: none).
Write instead: `#[kernel(cpu = "unsupported")]`, or no `cpu` option to keep the twin.
Decision: D26, D40, D118.

### GUST-E0710 duplicate `cpu`

The `cpu` option is stated once.
Reached through `#[gpu_module]`.
Rejected: `#[kernel(cpu = "unsupported", cpu = "unsupported")]`.
Fixture: `tests/ui/kernel-cpu-duplicate` (code: none).
Write instead: state `cpu` once.
Decision: D26, D40.

### GUST-E0711 half an artifact pair

A kernel's precompiled artifact is two files in the kernel crate's `gust-artifacts/`
directory, `<key>.wgsl` and `<key>.wgsl.reflection.json`; only one of them exists. The macro
never turns that into an empty artifact list silently. Export mode (`GUST_EXPORT_DIR`, which
`cargo gust build` sets) treats a half pair as absent, so the build tool can repair it.
Reached through `#[gpu_module]`.
Rejected: a build outside `cargo gust build` while `gust-artifacts/` holds only one of the two files.
Write instead: delete the file that is left, then run `cargo gust build`, which writes both.
Decision: D45, D46.

### GUST-E0712 export records not written

Export mode (`GUST_EXPORT_DIR` set) writes `<key>.slang` and `<key>.kernel.json` for each
kernel, and the write failed: the directory or a file cannot be created, or a record held
CPU twin text (a bug in the macro; records never hold a twin), or a record with the same key but other bytes already exists.
Reached through `#[gpu_module]`.
Rejected: `GUST_EXPORT_DIR` pointing at a path that is a file, or at a read-only directory.
Also rejected: two kernels of one package with the same 64-bit key and different text; the second one fails here instead of overwriting the first one's record (the message names both kernels).
Also rejected (a known limitation): two `par_for!` calls with equal bodies that start on the same line of the same file with different line tables, which is what one `macro_rules!` definition makes when it expands the call twice (the expansions are reported on the line of the call inside the definition), because both would write one call-site record. Change the body of one, or move the call out of the macro into a function that the macro calls.
Write instead: point `GUST_EXPORT_DIR` at a writable directory, or let `cargo gust build` choose it.
Decision: D45, D46.

### GUST-E0713 export package name

Export mode names the record directory after `CARGO_PKG_NAME`, and the value is missing or is
not a plain cargo package name (ASCII letters, digits, `-` and `_`), so it could climb out of the
export directory.
Reached through `#[gpu_module]`.
Rejected: `GUST_EXPORT_DIR` set while `CARGO_PKG_NAME` is unset or contains a path separator.
Write instead: build through cargo, which sets `CARGO_PKG_NAME`.
Decision: D45, D46.

### GUST-E0714 map function signature

`#[gpu_fn]` on a free function generates a grid-stride kernel and the element-wise calls of the function (`saxpy::map`, `saxpy::map_on`, `saxpy::map_gpu`, `saxpy::map_async`, ..), so its signature must be one the generator can make a kernel of: at least one parameter, each a plain identifier of type `f32`, `i32`, `u32`, `bool`, a vector or matrix buffer element (`Vec2`, `Vec4`, `IVec2`, `IVec4`, `UVec2`, `UVec4`, `Mat2`, `Mat4`) or a struct declared in the same `#[gpu_module]` module as the function (the function is then written inside that module, with `#[gpu_fn]` on it; m14.mapw1), by value, a result of such a type or a flat tuple of 2 to 8 of them (one output buffer per element; m14.mapmo1), and no `#[kernel]` attribute. The body follows the rules of a helper function, so its own errors have the codes of those rules.
Reached through `#[gpu_fn]` and through `#[gpu_module]` (a `#[gpu_fn]` function inside a module). Also rejected in a module: `#[cfg(..)]` on the `#[gpu_fn]` function (its kernel is part of the module, so gate the module), and `#[gpu_fn] #[gpu_fn]` on one function.
Rejected: `#[gpu_fn] fn f() -> f32`, `#[gpu_fn] fn f(x: f32)` (no result), `x: f64`, `x: &f32`, `x: Option<f32>`, an array, a result of `()`, `#[gpu_fn] #[kernel] fn ..`, a tuple as a parameter (the inputs of a map are separate parameters, one buffer each), an out parameter `out: &mut f32` (a helper takes values only; return a tuple instead), and a tuple result of the wrong shape: a nested tuple `((A, B), C)` (the message says "element 1 of the result is a tuple"), a 1-tuple `(A,)` or a tuple of more than 8 elements (the message names the 2 to 8 rule), and an element that is not a map element (an array, a reference, an `Option`, an enum, a struct outside the module), worded per element ("element 2 of the result has a type a map function cannot take"; a 3-wide element stays GUST-E0204). Too many buffers has no map-specific rule. A crate that sets `limits = "portable"` gets GUST-E0746 when the parameters plus the outputs are over 8 storage buffers (fixture `limits-map-storage-buffers`, macro test `a_tuple_map_counts_its_outputs_against_the_portable_storage_buffer_floor`). A crate without the setting is not refused at compile time: the launch check of `gust-compute-wgpu` returns an `Err` on a device opened with the default 8 storage buffers, so on such a device the parameters plus the outputs must be at most 8 (`DeviceOptions::with_storage_buffers` opens a device with more). An 8-element tuple always has at least 9 buffers, so it never runs on a device at the default, the browser included. Fixtures: `tests/ui/map-tuple-ok` (compiles) and `tests/ui/map-tuple-refused` (the nested tuple; one error per fixture, the other refusals are macro tests, `a_tuple_result_of_the_wrong_shape_is_e0714_worded_for_the_element`). Also rejected: a struct the macro cannot see: a struct declared outside the module the function is written in, a path such as `super::Outside`, a generic instance `W<f32>`, or any struct on a free function (a free function has no module to declare it in). A struct of the module is accepted; what is wrong inside it is the module's own code (GUST-E0204 for a 3-wide field, GUST-E0208 for padding, GUST-E0211 for an enum field, GUST-E0214 for an array of 3-wide elements; a `bool` field has no `GpuPod` impl and is the rustc E0277 of the module's own assertion, fixture `tests/ui/map-struct-bool-field`; the macro test `the_module_refuses_what_a_struct_element_cannot_hold_with_its_own_codes`; fixture `tests/ui/map-struct-outside` for the struct outside the module).
Write instead: a function from scalars, vectors and the structs of its module to one value or a flat tuple of them; move the function into `#[gpu_module] mod name { pub struct S { .. } #[gpu_fn] pub fn f(s: S) -> S { .. } }` for a struct; write a `#[kernel]` inside `#[gpu_module] mod name { .. }` for anything else. A 3-wide type is GUST-E0204.
Related, not a GUST code: under a GPU profile (`dev`, `native`, ..) the generated `map`, `map_on`, `map_gpu`, `map_gpu_on`, `map_async` and `map_on_async` name `::gust_wgpu`, so the crate that writes `#[gpu_fn]` on a function must depend on `gust-wgpu` directly. Without it rustc reports E0433 (failed to resolve: use of unresolved module or unlinked crate `gust_wgpu`) at the attribute. Add `gust-wgpu` to that crate's dependencies. Under `GUST_PROFILE=cpu` the functions name only `::gust::cpu`, nothing GPU is named and no `gust-wgpu` is needed. An argument is also typed by the function's own parameter: a `bool` parameter takes `bool`s and a `u32` parameter takes `u32`s, so passing one for the other is rustc's E0277 (the trait bound `MapArg<u32, ..>` or `MapArg<bool, ..>` is not satisfied).
Decision: D60.

### GUST-E0715 map function name collides with the generated module

The module `#[gpu_fn]` generates for `fn name` is named `name` and defines `map`, `map_on`, `map_gpu`, `map_gpu_on`, `map_async`, `map_on_async`, `map_kernel`, `DESCRIPTOR`, `MODULE_DESCRIPTOR` and `OWN_INDEX`, and holds the function itself under its own name, so the function may not have one of those names and no parameter may have the function's name. Inside a `#[gpu_module]` module no parameter may take the name of a function, constant, static, struct or enum of the module either (the kernel declares them all beside the parameter's buffer, and slangc refuses the redeclaration: probed, `E30200`); fixture of the rule: the macro test `a_parameter_named_like_an_item_of_the_module_is_refused`.
Reached through `#[gpu_fn]` and through `#[gpu_module]` (a `#[gpu_fn]` function inside a module, where the generated kernel `<name>_map_kernel` may not take the name of an item the module already has). Rejected here also: `#[gpu_module] mod m { pub fn f_map_kernel(x: f32) -> f32 { x } #[gpu_fn] pub fn f(x: f32) -> f32 { x } }`.
Rejected: `#[gpu_fn] fn map(x: f32) -> f32`, `#[gpu_fn] fn DESCRIPTOR(..)`, `#[gpu_fn] fn f(f: f32) -> f32`.
Write instead: another name for the function or the parameter.
Decision: D60.

### GUST-E0716 `#[gpu_module]` on a function inside a module

`#[gpu_module]` goes on a module. Written on a function inside a module it is this error (the message says it goes on a module, and a map function takes `#[gpu_fn]`). `#[gpu_fn]` on a function inside a `#[gpu_module]` module is allowed since m14.mapw1 (D221): the function becomes a map over the module's structs, `module::f::map(..)`; before that slice it was this error.
Reached through `#[gpu_module]`.
Rejected: `#[gpu_module] mod m { #[gpu_module] pub fn f(x: f32) -> f32 { x } }`, also spelled `#[gust::gpu_module]`.
Write instead: drop the inner attribute and use the function as a helper, or write `#[gpu_fn]` on it for a map.
Decision: D60.

### GUST-E0717 barrier kernel without `cpu = "unsupported"`

A kernel that declares `Workgroup<[T; N]>` memory or calls `workgroup_barrier()` cannot run on the CPU twin: the twin runs the invocations one after the other, and a barrier needs all of them in flight together. GUST defines no CPU strategy for such a kernel (D118), so the kernel says so, with `cpu = "unsupported"`. It then has no `Run` impl for `CpuDevice` in any profile, so under `GUST_PROFILE=cpu` it behaves like every other unsupported kernel. `cpu = "lockstep"` is not a strategy either and is GUST-E0709. The message names the construct and the fix.
With variants (D139) the rule is about the body the twin is built from, the portable body (the one whose set is empty). A body that requires a capability, the kernel's own included, has no twin and may use a barrier. A `requires()` variant is the portable body, so a barrier in it is this error, and the fix is `cpu = "unsupported"` on the kernel (`#[kernel(.., requires(..), cpu = "unsupported")]`), not on the variant: on a variant that option is GUST-E0740. The message names the variant, and it cannot tell the two cases apart.
Reached through `#[gpu_module]`.
Rejected: `#[kernel(workgroup_size(256, 1, 1))]` on a kernel with a `Workgroup` parameter or a `workgroup_barrier();` call.
Fixture: `tests/ui/barrier-kernel-no-cpu-strategy` (code: none).
Write instead: `#[kernel(workgroup_size(256, 1, 1), cpu = "unsupported")]`.
Decision: D42, D118.

### GUST-E0718 workgroup memory over the limit

All `Workgroup` parameters of one kernel together may take 16384 bytes (16 KiB), the WebGPU default limit of `maxComputeWorkgroupStorageSize`. An element takes 4 bytes for a scalar or a `bool`, 8 for a 2-wide vector and 16 for a 3-wide or 4-wide one (the 3-wide types take 16 in workgroup memory). The macro adds the sizes up, so the check runs when the module expands, not at pipeline creation. A device with a smaller limit is a runtime question and not this code's.
Reached through `#[gpu_module]`.
Rejected: `Workgroup<[f32; 4097]>`, `Workgroup<[Vec4; 1025]>`, `Workgroup<[f32; 4096]>` with a second `Workgroup<[u32; 1]>`.
Fixture: `tests/ui/workgroup-over-16kib` (code: none).
Write instead: shorter arrays, a smaller element type, or fewer arrays; 16384 bytes exactly is accepted.
A crate that sets `limits = "portable"` gets GUST-E0746 for the same kernel, with the same count and the same limit (D143): the floor check runs first, so E0718 is reported only by a crate without the setting.
Decision: D42.

### GUST-E0719 `par_for!` call that is not one of its forms

A `par_for!` call is `par_for!([workgroup_size(x, y, z);] PATTERN in RANGES, [bindings] { body })`. The pattern is `i`, `(x, y)` or `(x, y, z)`, each name an identifier or `_` and each named once; the ranges are `0..n` for one variable or a tuple of them, one per variable, each starting at the literal 0 and ending before an extent expression; the bindings are a bracketed list; the body is one block and ends the call. A `workgroup_size` option has the codes of the same option on a kernel (E0704, E0705, E0706). The hidden options `on(device);` and `descriptor;` come before the pattern and are read the same way. So does the clause `crate(<path>);` (the path of `gust` for a crate that reaches it through another crate, as `#[gpu_module(crate = ..)]` takes it; the path starts with `::` or `crate::` and has plain segments and no generic arguments): it is at most once among the clauses, and a malformed path is this error too (GUST-E0701 is the same mistake on `#[gpu_module]`).
Reached through `#[gpu_module]`, raised by `par_for!` only (the function-like macro that shares the validator of `#[gpu_module]`).
Rejected: `par_for!(crate(inner::gust); i in 0..n, [] { })`, `par_for!(crate(::inner::gust); crate(::inner::gust); i in 0..n, [] { })`, `par_for!(i in 0..n, [])` (no body), `par_for!((x) in 0..n, [] { })`, `par_for!((x, y) in 0..n, [] { })`, `par_for!(i in 1..n, [] { })`, `par_for!(i in 0..=n, [] { })`, `par_for!((x, x) in (0..w, 0..h), [] { })`, `par_for!(i in 0..n, [] { } { })`.
Write instead: one of the forms above, for example `par_for!((x, y) in (0..w, 0..h), [out: &mut [f32], w: u32] { out[y * w + x] = 1.0; })`.
Decision: M7 plan 3.1.

### GUST-E0720 `par_for!` binding that cannot be one

A binding is `name: Type` with one of: `&[T]` (a buffer the body reads), `&mut [T]` (a buffer it writes, read back after the loop), `&GpuVec<T>` and `&mut GpuVec<T>` (a resident buffer, bound where it is), or a scalar `u32`, `i32`, `f32` or `bool` (a field of the extent record). `T` is a buffer element: `f32`, `i32`, `u32` or a 2- or 4-wide vector or a square matrix; a `bool` buffer is a `u32` buffer, and a 3-wide type is GUST-E0204. A name is used once among the loop variables and the bindings, and is not one the expansion defines in the block of the call (`run`, `launch`, `launch_default`, `DESCRIPTOR`; the others start with the reserved `__gust` prefix): a binding reads the variable of its own name, so such a name would read the expansion's item. Under `GUST_PROFILE=cpu` there is no GPU API, so a `GpuVec` binding is refused.
Reached through `#[gpu_module]`, raised by `par_for!` only (the function-like macro that shares the validator of `#[gpu_module]`).
Rejected: `a: Vec<f32>`, `a: &Vec<f32>`, `a: &[bool]`, `a: &mut f32`, `a: u64`, `a: &[f32], a: &[f32]`, `i: u32` in a loop over `i`, `launch: &mut [f32]`, `a: &GpuVec<f32>` under `GUST_PROFILE=cpu`.
Fixtures: `tests/ui/par-for-binding`, `tests/ui/par-for-reserved-name`, `tests/ui/par-for-enum-binding` (an enum as the element of a `par_for!` buffer).
Write instead: a slice or a `GpuVec` for a buffer, a scalar of the four types for a value, and distinct names that the expansion does not use (rename the variable of the call); the binding is read from the variable of that name at the call (`&a[..]`, `&mut out[..]`, `&*v`, or the scalar itself).
Decision: M7 plan 3.1.

### GUST-E0721 unknown kernel shape

The value of `#[kernel(shape = ..)]` is `grid` or `pixel`; any other name is unknown, and the names are case-sensitive.
Reached through `#[gpu_module]`.
Rejected: `#[kernel(shape = vulkan)]`, `#[kernel(shape = Grid)]`, `#[kernel(shape = compute)]`.
Fixture: `tests/ui/shape-unknown`.
Write instead: `shape = grid` or `shape = pixel`, or no `shape` at all (the default is `grid`).
Decision: D63.

### GUST-E0722 malformed `shape` option

The `shape` option is given at most once, with a value that is a bare name, and `cpu` is a target (`GUST_PROFILE=cpu`, D51), never a shape.
Reached through `#[gpu_module]`.
Rejected: `#[kernel(shape = cpu)]` (the message says to build with `GUST_PROFILE=cpu`), `#[kernel(shape = grid, shape = pixel)]`, `#[kernel(shape = "pixel")]`, `#[kernel(shape = 1)]`, `#[kernel(shape)]`.
Fixtures: `tests/ui/shape-cpu-pin`, `tests/ui/shape-twice`, `tests/ui/shape-not-a-name`.
Write instead: one `shape = grid` or `shape = pixel`; to run a kernel on the CPU, build with `GUST_PROFILE=cpu`.
Decision: D63.

### GUST-E0723 pinned shape excluded by the kernel's resources or attribute

A `shape` pin names a shape the kernel cannot take because of what it declares. `shape = pixel` is refused for workgroup memory, a workgroup barrier, an invocation id other than the global id (`LocalId`, `GroupId`), an atomic operation, a storage texture, an explicit `workgroup_size`, no output buffer, an output element `pixel` does not take (only `u32`, `i32`, `f32` and their 2- and 4-wide vectors are; `bool`, a struct and a 3-wide vector stay excluded: D120 removed the original reason, that they had no colour-target format, but the exclusion stays as it was fixed), and for a construct the classifier has no rule for (D94). The classifier is syntactic and conservative: its ledger lists only the built-in methods it has decided (`global_id`, `len`, the `is_*` methods, `unwrap_or`, the vector and matrix methods, the wrapping integer methods and the texture methods), so a kernel that calls any scalar math method (`abs`, `floor`, `ceil`, `trunc`, `min`, `max`, `clamp`, `mul_add`, `sqrt`, `sin`, ..) is `grid`-only, and so is any other form it does not recognise. The number of outputs is not bounded here: an output is a fragment storage write (D120), so the render-target bounds of D62 (8 outputs, 32 bytes) are gone, and what binds is the device's number of storage buffers per shader stage, checked when the kernel runs. The message names the construct that excludes the shape.
Reached through `#[gpu_module]`.
Rejected: `#[kernel(shape = pixel, workgroup_size(64, 1, 1))]`, `shape = pixel` on a kernel with a `Workgroup<[f32; 64]>` parameter or a struct output, `shape = pixel` on a kernel that calls `x.abs()` (a test covers `.abs()`).
Fixtures (each pins its reason with a second `message:`): `tests/ui/shape-pixel-workgroup-size`, `tests/ui/shape-pixel-barrier`, `tests/ui/shape-pixel-atomic`, `tests/ui/shape-pixel-struct-output`, `tests/ui/shape-pixel-no-output`, `tests/ui/shape-pixel-storage-texture`.
Write instead: drop the pin (the kernel stays `grid`), or remove the construct the message names.
Decision: D62, D63, D94, D120.

### GUST-E0724 pinned shape excluded by a mutable invocation

A `pixel` pin on a kernel whose invocation parameter is `mut`, or that assigns to the invocation or a field of it: the invocation id of a pixel is fixed.
Reached through `#[gpu_module]`.
Rejected: `#[kernel(shape = pixel)] fn k(mut id: SV_DispatchThreadID, ..)`, `id.x = 3;`.
Fixture: `tests/ui/shape-pixel-mutable-invocation`.
Write instead: declare the invocation without `mut` and compute any other index into a local.
Decision: D63.

### GUST-E0725 pinned shape excluded by the own index

A `pixel` pin on a kernel that writes an output at an index other than the element's own (`out[i] = v` with `i` the own index), or whose own-index alias is not one immutable `let i = id.x;` (or `id.global_id().x`) that is never bound again. The own index is `id.x`, `id.global_id().x`, or that one alias.
Reached through `#[gpu_module]`.
Rejected: `out[id.x + 1u32] = v`, `out[0u32] = v`, `let mut i = id.x;`, a second alias, `let i = id.x; for i in 0..3 { .. }`.
Fixtures: `tests/ui/shape-pixel-other-index`, `tests/ui/shape-pixel-second-alias`.
Write instead: write each output at the element's own index only, and bind the index once.
Decision: D63.

### GUST-E0726 pinned shape excluded by a conditional write

A `pixel` pin on a kernel that does not write every output on every path. The rule is ordinary definite assignment: a block writes if some statement does, `if` with `else` if both arms do, `match` if every arm does, a loop never, and an `if` without `else` only when its condition is a conjunction of `own < out.len()` comparisons (which a live pixel always satisfies).
Reached through `#[gpu_module]`.
Rejected: `if input[id.x] > 0.0 { out[id.x] = 1.0; }`, a write in a `for` loop, a guard on a length that is not an output's.
Fixture: `tests/ui/shape-pixel-conditional-write`.
Write instead: write the output in both arms, or in front of the branch, or guard with `if i < out.len()` only.
Decision: D63.

### GUST-E0727 pinned shape excluded by a return

A `pixel` pin on a kernel with a `return` in its body: a pixel kernel is written to its end.
Reached through `#[gpu_module]`.
Rejected: `if id.x >= out.len() { return; }`.
Fixture: `tests/ui/shape-pixel-return`.
Write instead: wrap the writes in `if id.x < out.len() { .. }`.
Decision: D63.

### GUST-E0728 pinned shape excluded by a use of an output

A `pixel` pin on a kernel that uses an output other than as `out[own] = v` and `out.len()`: it reads an element, assigns to it with a compound operator, writes one component of it, rebinds the buffer, passes it on, or never writes a `StorageMut` buffer (an input read through a mutable binding, which should be a plain `Storage` buffer).
Reached through `#[gpu_module]`.
Rejected: `out[id.x] = out[id.x] + 1.0;`, `out[id.x] += v;`, `out[id.x].x = 1.0;`, an unwritten `mut` buffer.
Fixtures: `tests/ui/shape-pixel-output-read`, `tests/ui/shape-pixel-output-compound`.
Write instead: compute the whole element into a local from the inputs and write it once; declare a buffer the kernel only reads without `mut`.
Decision: D63.

### GUST-E0729 construct the kernel's shape does not take

The execution shape of a kernel (its stage profile) refuses a construct the kernel declares: workgroup memory, a barrier or an atomic operation, as the profile decides. The message after the code is the profile's own sentence. The `grid` profile refuses nothing. The `pixel` profile refuses workgroup memory, barriers and atomics, but a `shape = pixel` pin on such a kernel is already refused by the classifier (GUST-E0723) before the profile runs, so the code is raised only by a profile test double.
Unreachable through `#[gpu_module]`: the `grid` profile refuses no construct, and the classifier refuses the `pixel` ones first.
Rejected: a barrier in a kernel of a profile whose `validate_body` forbids barriers.
Write instead: remove the construct the message names, or give the kernel a shape that takes it.
Decision: D63.

### GUST-E0731 texture or sampler type outside the dialect

A texture parameter with a texel type or a format the dialect does not have: `Texture2D<T>` takes `f32`, `u32`, `i32` and their 2- and 4-wide vectors (a 3-wide texel has no texture format); `StorageTexture2D<F>` takes `R32Float`, `R32Uint` or `R32Sint`, the formats a kernel may read and write; `WriteTexture2D<F>` takes the ten formats `R32`, `Rg32` and `Rgba32` in `Float`, `Uint` and `Sint`, and `Rgba16Float` (`R16Float`, `Rg16Float` and `R16Uint` have no storage use in GUST, D232, so they are sampled and a render target only; a kernel cannot write them on core WebGPU, and `R32Float`, `Rg32Float`, `Rgba16Float` and `R32Uint` are the portable choices); `Sampler` takes no type arguments. The message lists the accepted arguments.
Reached through `#[gpu_module]`.
Rejected: `Texture2D<Vec3>`, `Texture2D<bool>`, `Texture2D` without an argument, `StorageTexture2D<Rgba32Float>`, `WriteTexture2D<R16Float>`, `StorageTexture2D<R16Float>`, `WriteTexture2D<Rg16Float>`, `StorageTexture2D<Rg16Float>`, `WriteTexture2D<R16Uint>`, `StorageTexture2D<R16Uint>`, `WriteTexture2D<Rgba8Unorm>`, `WriteTexture2D<f32>`, `Sampler<f32>`.
Fixture: `tests/ui/texture-bad-format` (a 3-wide texel; the other spellings are also Rust type errors and have unit tests only); the accepted forms are `tests/ui/texture-ok` and `tests/fixtures/textures.rs`.
Write instead: a texel type or format from the lists above; `WriteTexture2D` for a format a kernel may only write.
Decision: D62, D64.

### GUST-E0732 texture method with a wrong coordinate

A texture method call with the wrong number of arguments, or with a coordinate that is visibly not the right type. A texel address (`load`, `store`) is two `u32`; a sample coordinate (`sample`) is two `f32`. The check is syntactic: a float literal or a float cast as an address, an integer literal or an integer cast as a sample coordinate, a negative address, a suffix of another type. Typing the rest is the Slang compiler's job.
Reached through `#[gpu_module]`.
Rejected: `image.load(0u32)`, `image.load(1.5f32, 0u32)`, `image.load(-1, 0u32)`, `image.store(0u32, 0u32)`, `image.sample(s, 1u32, 0.5f32)`, `image.width(1u32)`.
No `check-ui` fixture: rustc reports its own type error beside the macro's, and `check-ui` pins exactly one error. The unit tests of `crates/gust-macros/src/tests/textures.rs` assert it.
Write instead: `load(x, y)` and `store(x, y, v)` with `u32` addresses, `sample(sampler, u, v)` with `f32` coordinates.
Decision: D62.

### GUST-E0733 sample without a sampler

The first argument of `sample` is not a `Sampler` parameter of the kernel. A sampler is passed by its parameter name: it cannot be built, stored in a local or passed from a helper.
Reached through `#[gpu_module]`.
Rejected: `image.sample(id.x, 0.5f32, 0.5f32)`, `image.sample(0.5f32, 0.5f32, 0.5f32)`, `image.sample(image, ..)`.
Fixture: `tests/ui/texture-sample-argument`.
Write instead: declare a `filter: Sampler` parameter and call `image.sample(filter, u, v)`.
Decision: D64.

### GUST-E0734 sample of integer texels

A `sample` on a texture whose texels are integers (`u32`, `i32` and their vectors): integer textures are never filtered.
Reached through `#[gpu_module]`.
Rejected: `ids.sample(filter, 0.5f32, 0.5f32)` on a `Texture2D<u32>`, `Texture2D<UVec4>` or `Texture2D<IVec2>`.
No `check-ui` fixture: rustc reports its own type error beside the macro's, and `check-ui` pins exactly one error. The unit tests of `crates/gust-macros/src/tests/textures.rs` assert it.
Write instead: read the texel with `ids.load(x, y)`, or sample a texture of `f32`, `Vec2` or `Vec4` texels.
Decision: D62.

### GUST-E0735 method a texture does not have

A method call on a texture parameter that the texture's access does not have, or a name that is no texture method. A sampled `Texture2D` has `load`, `sample`, `width` and `height`; a `StorageTexture2D` has `load`, `store`, `width` and `height`; a `WriteTexture2D` has `store`, `width` and `height`. The message names the missing method and the texture that has it.
Reached through `#[gpu_module]`.
Rejected: `image.store(..)` on a `Texture2D`, `out.load(..)` on a `WriteTexture2D`, `image.sample(..)` on a `StorageTexture2D`, `image.gather(..)`, `image.depth()`.
Fixture: `tests/ui/texture-method` (`image.clone()`, which is valid Rust, so only the macro refuses it; the other spellings are also rustc errors and have unit tests only).
Write instead: use the access that has the method: `StorageTexture2D` to read and write, `WriteTexture2D` to write, `Texture2D` to read and sample.
Decision: D62, D64.

### GUST-E0736 texture or sampler used as a value

A texture or sampler parameter used other than as the receiver of a texture method (or the sampler argument of `sample`), or a texture or sampler type anywhere but a kernel parameter: copied to a local, passed to a helper, called with a method of its own, or written as the type of a `let` or a struct field.
Reached through `#[gpu_module]`.
Rejected: `let alias = image;`, `let size = image.width() + image;`, `filter.width()`, `let alias: Texture2D<Vec4> = ..;`.
Fixture: `tests/ui/texture-as-value`.
Write instead: call the method on the parameter by name; a helper function takes the texel values (`image.load(x, y)`) or the coordinates, not the texture.
Decision: D62, D64.

### GUST-E0740 malformed `#[variant]`

A `#[variant]` attribute the macro cannot read, or one in a place it does not belong (D139): no `of = <kernel>`, an option other than `of` and `requires(..)`, an option given twice (a second `requires(..)` on a `#[kernel]` too), a value that is not a name, a `#[variant]` that also carries `#[kernel]`, two `#[variant]` attributes on one function, a variant whose signature is not its kernel's token for token (the generics, the parameter names, patterns and types, and the return type), or `#[variant]` on anything but a function of the module (a struct, a constant, a `#[gpu_fn]` function, a macro, a function inside an `impl`, a `trait` or an `extern` block). A variant has no options of its own: the workgroup size and the shape are its kernel's, and it is lowered with its own `requires(..)`, so the kernel's `requires` is not its own. A variant with a non-empty set never has a CPU twin (it is lowered with `cpu = "unsupported"`); a `requires()` variant is the portable body, the body the kernel's twin is built from, and it is lowered with the kernel's `cpu` option, so it is judged as the twin's body (GUST-E0717).
Reached through `#[gpu_module]` on a module, and `#[gpu_fn]` on a function (the attribute is refused there and the function goes back without it).
Rejected: `#[variant]`, `#[variant(requires(subgroups))]`, `#[variant(of = sum, tier = 3)]`, `#[variant(of = "sum")]`, `#[variant(of = sum, workgroup_size(8, 1, 1))]`, a variant that renames a parameter or changes a buffer's element type, `#[variant(of = sum)]` on a `struct`.
Fixture: `tests/ui/variant-malformed`; the other forms are pinned by `crates/gust-macros/src/tests/variant.rs`. `tests/ui/variant-ok` compiles a pair, which also makes rustc prove the two signatures equal; `tests/ui/variant-ok-subgroups` builds under `GUST_PROFILE=dev+subgroups`, so rustc also compiles the selected variant and a kernel's own body that requires a capability.
Write instead: `#[variant(of = kernel_name, requires(subgroups))]` on a function with the kernel's signature and no other attribute; give the workgroup size, the shape and the CPU form to the `#[kernel]`.
Decision: D139.

### GUST-E0741 unknown capability in `requires(..)`

A name in `requires(..)`, on a `#[variant]` or a `#[kernel]`, that is not a capability or an alias. The capabilities of this release are `subgroups`; the aliases are `vulkan` (the set `subgroups`) and `webgpu` (the empty set). `f16` and `atomics64` are reserved names that this release does not support, so they are unknown here too, as in `GUST_PROFILE`.
Reached through `#[gpu_module]`.
Rejected: `requires(subgroup)`, `requires(Subgroups)`, `requires(f16)`, `requires(subgroups, simd)`.
Fixture: `tests/ui/variant-unknown-capability`.
Write instead: `requires(subgroups)`, or `requires(vulkan)`; an empty `requires()` (or `webgpu`) is the portable body.
Decision: D139.

### GUST-E0742 variant of nothing

`#[variant(of = name)]` where `name` is no `#[kernel]` function of the same module: a function that does not exist, a helper that has no `#[kernel]`, or another variant (a variant belongs to a kernel, and the kernel is the one that names the handle and the descriptor).
Reached through `#[gpu_module]`.
Rejected: `#[variant(of = prod)]` with no `prod` kernel; `#[variant(of = helper)]`; `#[variant(of = first)]` where `first` is itself a variant.
Fixture: `tests/ui/variant-no-kernel`.
Write instead: name the kernel; the kernel and its variants are in one `#[gpu_module]` module.
Decision: D139.

### GUST-E0743 two bodies a device cannot tell apart

Two bodies of one kernel (the kernel's own and its variants) for which some device has both sets: neither requires more than the other, and the device has both. The selection takes the body with the largest set the profile contains, so equal sets (`vulkan` and `subgroups` are the same set) and sets neither of which contains the other are a tie. The tie is checked over every subset of the capabilities, so it is an error in every build, the CPU build included, and not only in a build whose profile has the sets.
Reached through `#[gpu_module]`.
Rejected: two variants with `requires(subgroups)` (or one with `requires(vulkan)`); a variant with `requires()` beside a kernel whose own set is empty (it would be the same body twice).
Fixture: `tests/ui/variant-ambiguous`.
Write instead: give the bodies sets of different sizes, or one a superset of the other; a body with a smaller set is the fallback of the one with the larger set.
Decision: D139.

### GUST-E0744 declared profile not covered

A profile the crate declares in `[package.metadata.gust] profiles` that a kernel has no body for (D139, D23). The list is the exhaustiveness rule: for every declared GPU profile (`native`, `web`, each with its capabilities; a `dev` build is checked as `native`), every kernel needs a body whose `requires` the profile contains. Without a list the default is `["native", "web", "cpu"]`. The `cpu` entry is met by the kernel's CPU form, which is the portable body's (the body whose set is empty: the kernel's own, or its `requires()` variant): a kernel with `cpu = "unsupported"` has none, and so has a kernel every body of which requires a capability, and that is an error only when the crate wrote the list (an explicit list, even one equal to the default, is stricter than the absent key), because under the default list the kernel's own `cpu = "unsupported"` is the arm that meets the entry (and a kernel with no portable body is already refused at `native`). The message says when the profile is the default list (the manifest has no `profiles` key). The check runs in every build, the CPU build included.
The same code covers a route tag's set (D65): a `#[gpu_module(route = "tag")]` module whose tag lists `cpu` in `targets` (`[package.metadata.gust.routes]`) while one of its kernels has no CPU form (`cpu = "unsupported"`, or every body requires a capability) is refused at that kernel, in every build and whatever the tag is routed to, because the declaration is false. A tag with no `targets` key has no such declaration: its set is `gpu` and `cpu` for a kernel with a CPU form and `gpu` alone for one without (GUST-E0749 judges the route against it).
Reached through `#[gpu_module]`.
Rejected: a kernel with `requires(subgroups)` and no variant under the default list (`native` has no capability); the same under `profiles = ["native+subgroups", "web"]`; `cpu = "unsupported"` under `profiles = ["native", "cpu"]`; a kernel with `requires(subgroups)` and no `requires()` variant under `profiles = ["native+subgroups", "cpu"]`; `cpu = "unsupported"` in a module routed by a tag declared `targets = ["gpu", "cpu"]`.
Fixtures: `tests/ui/variant-not-covered` and `tests/ui/variant-cpu-unsupported`; the tag case is `tests/ui/typed-call-routed-no-cpu-form`.
Write instead: add a variant that requires less (`requires()` covers every profile), declare profiles with the capability, or drop `cpu` from `profiles` (or the `cpu = "unsupported"` from the kernel); for a tag, give the kernel a CPU form or drop `cpu` from the tag's `targets`.
Decision: D139, D138, D65.

### GUST-E0745 subgroup operation outside a body that requires subgroups

A subgroup operation (`subgroup_add`, `subgroup_ballot`, `subgroup_size` and the rest of the 21 in `docs/SEMANTICS.md`) is called where it has no meaning (D140): in a portable body (a `#[kernel]` without `requires(subgroups)`, which also runs on the CPU target and on a device with no subgroup operations), or in a helper function. A helper is called under conditions the helper cannot see, so whether every invocation of the subgroup reaches the operation is not decidable inside it; the operation belongs in the kernel body. A function of the module may not take the name of an operation either, because a call of that name is the operation. The message names the operation and says which of the three it is.
Reached through `#[gpu_module]`.
Rejected: `subgroup_add(x)` in the body of a `#[kernel]` with no `requires`; `subgroup_add(v)` in a `fn` helper; `fn subgroup_add(v: u32) -> u32` in a GPU module.
Fixtures: `tests/ui/subgroup-portable-body` and `tests/ui/subgroup-in-helper`; the unit tests are in `crates/gust-macros/src/tests/subgroup.rs`.
Write instead: put the operation in a `#[variant(of = k, requires(subgroups))]` body beside the portable one, and call it from the kernel body itself.
Decision: D140, D139.

### GUST-E0746 kernel over the portable floor

A kernel of a crate that sets `limits = "portable"` in `[package.metadata.gust]` is over one of the limits of `gust::limits::PORTABLE`, which are WebGPU's defaults (D143, D36). The check is opt-in: a crate without the setting is never checked against the table and gets the launch checks of `gust-compute-wgpu` (D36) only, and E0718 is unchanged. The macro counts what the source of each kernel decides, in this order, and reports the first that is over: the `workgroup_size` per axis (`max_compute_workgroup_size_x`, `_y` at 256 and `_z` at 64; a kernel with no option has the grid default of 64 x 1 x 1) and their product (`max_compute_invocations_per_workgroup`, 256); the storage buffers (`max_storage_buffers_per_shader_stage`, 8, read-only and read-write parameters together), uniform buffers (`max_uniform_buffers_per_shader_stage`, 12), sampled textures (`max_sampled_textures_per_shader_stage`, 16), storage textures (`max_storage_textures_per_shader_stage`, 4, read-write and write-only together) and samplers (`max_samplers_per_shader_stage`, 16); and the workgroup memory (`max_compute_workgroup_storage_size`, 16384 bytes, counted as E0718 counts it). A `shape = pixel` kernel has no workgroup, so only the resource counts apply to it. E0718 is folded into this code for such a crate: the check runs before the validator, so a portable crate gets E0746 where an ordinary crate gets E0718, with the same count and limit.
Message: `kernel `NAME` is over the portable floor: its <what> is <value>, over `<limit>` = <max>`, with the limit named as `wgpu` names it and both numbers (the two workgroup memory numbers carry "bytes"), then a sentence on the setting, spanned over the kernel's signature.
Reached through `#[gpu_module]` on a module (every kernel of it, a `#[variant]` body included), through `#[gpu_fn]` on a function and through `par_for!`, each checked over the kernel it generates (`check_declared` in `crates/gust-macros/src/expand/mod.rs`, `check_generated` in `crates/gust-macros/src/expand/map.rs` and `crates/gust-macros/src/par_for.rs`). The map kernel has one storage buffer per parameter and one per element of the result (one for a plain result, N for a flat tuple of N, m14.mapmo1) at `workgroup_size(256, 1, 1)` and is reported at the function's signature as kernel `NAME::map_kernel`; the `par_for!` kernel has one storage buffer per slice or `GpuVec` binding, one uniform buffer for the extent record and the call's workgroup size, and is reported at the call as kernel `par_for!`. A kernel routed to the CPU (`#[gpu_module(route = "tag")]`, GUST-E0748) is held to this floor too: the check runs before the route is resolved and does not consult it, because a route is a per-build choice that a variable flips, so the source must stay valid for the GPU in every build.
What it cannot count: a `Workgroup` array whose length is not an integer literal, or whose element is a type the macro cannot size (a user struct), counts as 0 bytes (as in E0718); a kernel attribute that does not parse is reported by its own code (E0703 to E0709) and not here; the limits that depend on a launch (binding and buffer sizes, workgroups per dimension, texture dimensions, bindings per group) are the runtime's (D36, D84). A malformed `[package.metadata.gust]` table is E0753; until it is fixed the floor is not checked, so a kernel over the workgroup memory limit in such a crate still gets E0718 from the validator, before E0753. The floor does not settle D84's two meanings of "default": `LimitsPolicy::Adapter` raises only `max_buffer_size`, `max_storage_buffer_binding_size` and `max_compute_workgroups_per_dimension`, none of which is in the table, so every GUST device opens with exactly these values for the limits the table holds.
Rejected (each with `limits = "portable"`): `workgroup_size(257, 1, 1)`, `workgroup_size(1, 257, 1)`, `workgroup_size(1, 1, 65)`, `workgroup_size(17, 16, 1)` (272 invocations), 9 storage buffers, 13 uniform buffers, 17 sampled textures, 5 storage textures, 17 samplers, `Workgroup<[f32; 4097]>` (16388 bytes).
Fixtures: `tests/ui/limits-workgroup-size-x`, `limits-workgroup-size-y`, `limits-workgroup-size-z`, `limits-invocations`, `limits-storage-buffers`, `limits-uniform-buffers`, `limits-sampled-textures`, `limits-storage-textures`, `limits-samplers`, `limits-workgroup-memory`, `limits-map-storage-buffers` (a `#[gpu_fn]` function) and `limits-par-for-storage-buffers` (a `par_for!` call) fail; `limits-at-floor` (every limit reached exactly) and `limits-not-portable` (an over-the-floor kernel in a crate without the setting) compile. The unit tests are in `crates/gust-macros/src/validate/limits.rs`.
Write instead: a smaller workgroup, fewer bindings, shorter `Workgroup` arrays, or remove `limits = "portable"` if the crate targets only devices with higher limits.
Decision: D143.

### GUST-E0747 subgroup operation in a position where not every invocation reaches it

A subgroup operation combines the invocations of a subgroup, so it is a rendezvous like `workgroup_barrier()` (D140): the macro is the only uniformity authority (the GPU compiler does not check it), and it approves a call only as the whole value of a `let`, an assignment or a compound assignment, or as an operand of arithmetic, a comparison, a cast or a unary operator there (and as the argument of another operation), at the top level of the kernel body or of a top-level `for a..b` loop with two literal bounds. Refused: under an `if` (a condition or either arm), under `&&` or `||` (short-circuit), in an index, as a method receiver, as a statement of its own, in a loop whose bounds are not literals, in a loop inside a loop, and as the value of an `if`. A call under a condition that differs per invocation would combine only the active invocations, and what that gives is a documented row, not a guarantee (D39, `docs/SEMANTICS.md`).
Reached through `#[gpu_module]`.
Rejected: `if p { let r = subgroup_add(x); }`, `let r = p && subgroup_all(p);`, `data[subgroup_add(x)]`, `for s in 0u32..x { .. subgroup_add(s) .. }`.
A `match` is not an approved position either: an operation in an arm of a statement or value `match` is refused with this code, and so is one in its scrutinee (`let x: u32 = match subgroup_add(v) { .. };`), although every invocation evaluates the scrutinee. That over-refusal is deliberate: bind the result to a local first, `let s = subgroup_add(v);` then `match s { .. }`.
Fixtures: `tests/ui/subgroup-in-if` and `tests/ui/subgroup-under-and`.
Write instead: compute the operation unconditionally at the top level of the body, and use its result under the condition.
Decision: D140.

### GUST-E0748 route tag ill-named or not declared

The `route = "<tag>"` of `#[gpu_module]` names a tag that cannot be used (D65 to D67). A tag is declared in the `[package.metadata.gust.routes]` table of the `Cargo.toml` of the crate that uses it, and **only that crate uses it**: the macro cannot read a dependency's manifest, so a tag declared by another crate is "not declared" here (the app routes a dependency's tag through `gust.toml`). The code covers: a tag that is not well-formed (segments of `[a-z0-9_]+` joined by single `.`, with no `__` anywhere, because `__` spells the `.` in the route variable `GUST_ROUTE__<package>__<tag>`, and no segment that begins or ends with `_`, because `a_.b` and `a._b` would name one variable; no empty segment, so no leading, trailing or doubled `.`); a key of the routes table that is not a well-formed tag (checked when a module is routed, as the tag itself is); and a tag that the crate's table does not declare, with the declared ones named. The error is spanned over the string literal.
Reached through `#[gpu_module]` on a module and `#[gpu_fn]` on a function.
Rejected: `#[gpu_module(route = "Physics")]`, `#[gpu_module(route = "a__b")]`, `#[gpu_module(route = "a_.b")]`, `#[gpu_module(route = "a..b")]`, `#[gpu_module(route = "")]`; `#[gpu_module(route = "render")]` in a crate whose table declares `physics`, or has no table.
Fixtures: `tests/ui/typed-call-routed-undeclared` and `tests/ui/typed-call-routed-ill-named`; the unit tests are in `crates/gust-macros/src/tests/routes.rs`, which also pins the macro's copy of `gust::routes::variable_name` and `is_valid_tag` against the golden table of `crates/gust/src/routes.rs`.
Write instead: declare the tag in `[package.metadata.gust.routes]` of the crate that uses it (`physics = {}`, a dotted tag as a quoted key), and name it with lower-case segments joined by `.`.
Decision: D65, D66, D67.

### GUST-E0749 route target not allowed

A `#[gpu_module(route = "tag")]` module or `#[gpu_fn(route = "tag")]` function resolves to a target that the build cannot honour (D65 to D67). The target is resolved once per module, nearest first: `GUST_PROFILE=cpu`; the variable `GUST_ROUTE__<package>__<tag>` (`-` in the package name is `_`, each `.` of the tag is `__`; an empty variable is unset); the tag's `default` in `Cargo.toml`, then each dotted ancestor's (`physics.broadphase`, then `physics`); then the GPU. A source `default = "gpu"` yields to `GUST_PROFILE=cpu` (a crate with the usual default still builds for the CPU); a variable does not. The error is reported for: a variable whose value is not `gpu` or `cpu`; a variable that says `gpu` under `GUST_PROFILE=cpu`, because the CPU build holds no GPU form; and a resolved target that is outside the tag's set, judged per kernel and spanned at the kernel. The set is the tag's `targets` as written, else `gpu` and `cpu` for a kernel with a CPU form and `gpu` alone for a kernel without (`cpu = "unsupported"`, or every body requires a capability). Under `GUST_PROFILE=cpu` the set is not consulted (the profile decides, as it does for an untagged GPU-only kernel, which has no impl in that build); a `targets` that lists `cpu` for a kernel with no CPU form is GUST-E0744.
A CPU-routed module is a CPU body in any build: `impl Run for CpuDevice` ungated, no artifact looked up or required, `Target::Cpu` in its descriptor and no `gust::target::GpuKernel` impl, so a `HeadlessDevice` call of its kernel fails at the call with `HeadlessDevice cannot run the kernel ..: it is routed to the CPU in this build`. A GPU-routed module, and an untagged one in a build other than `GUST_PROFILE=cpu`, keeps the GPU form, and `CpuDevice` calls need the dual build or the twin as before (D26); under `GUST_PROFILE=cpu` every module, tagged or not, is a CPU body with `Target::Cpu` and no `GpuKernel` impl. Flipping a route therefore changes which device the kernel's call sites compile against.
Reached through `#[gpu_module]` on a module and `#[gpu_fn]` on a function.
Rejected: `GUST_ROUTE__demo__physics=tpu`; `GUST_ROUTE__demo__physics=gpu` with `GUST_PROFILE=cpu`; `physics = { targets = ["gpu"] }` with the tag routed to `cpu`; `physics = { targets = ["cpu"] }` with nothing routing it (the GPU); a `cpu = "unsupported"` kernel in a module whose tag has no `targets` and is routed to `cpu`.
Fixtures: `tests/ui/typed-call-routed-outside-set` and `tests/ui/typed-call-routed-cpu-profile-gpu`; `typed-call-routed-cpu`, `typed-call-routed-default`, `typed-call-routed-gpu` and `typed-call-routed-headless` show the accepted routes and the call-site consequence; check-dual E4 and check-cpu-target E-j run a routed module.
Write instead: route the tag to a target in its set (unset the variable, or set it to `gpu` or `cpu`), or change the tag's `targets`.
Decision: D65, D66, D67, D137.

Related, not a GUST code: a routed build whose profile `cargo gust` and cargo disagree on stops at the route tag of the kernel crate. The driver resolves the routes of a `gust.toml` for the profile its command line and environment name (`--release`, `--target wasm32-..`, `GUST_PROFILE`) and sets `GUST_ROUTED_PROFILE` to it; the `#[gpu_module]` expansion of a module with a route tag compares it with the profile `gust` was built for (`gust` infers it from cargo's `PROFILE` and the target architecture) and the crate fails to compile, as a const evaluation error (E0080, "evaluation panicked") at the tag's literal, with a message that names both profiles (it begins "gust: `cargo gust` resolved the routes of this build for the profile X (GUST_ROUTED_PROFILE), but this build of gust is Y"), when X and Y differ. The causes are a target from `build.target` in `.cargo/config.toml` or from `CARGO_BUILD_TARGET`, a custom profile that inherits `release`, a `GUST_PROFILE` set only in the `[env]` table of the config, and a routed kernel crate built for the host as a build dependency of a `wasm32` release build (it infers `native`; set `GUST_PROFILE=web` in the environment so that both copies infer `web`). Write instead: give `cargo gust` the `--release` and `--target` of the build on its own command line, and set `GUST_PROFILE` in the process environment. Plain cargo sets no `GUST_ROUTED_PROFILE` and is not checked (D67); `unset GUST_ROUTED_PROFILE` if it is set in a shell that runs plain cargo (the driver itself removes a stale value when no `gust.toml` applies). The check lives in the routed crate and not in the build script of `gust`, so a switch between plain cargo and `cargo gust` rebuilds the routed crates and the application and not the `gust` cone. A `GUST_ROUTED_PROFILE` that is none of `dev`, `native`, `web` and `cpu` (a typo, text with a brace, an empty value; set by hand, since the driver never writes one) is a compile error of its own at the same literal and begins "gust: GUST_ROUTED_PROFILE is "X", which is not a build profile; the valid profiles are dev, native, web, cpu.".

### GUST-E0750 no body for the build profile

The build's own profile (`GUST_PROFILE`, or no capability when it is unset or unknown) has no body to use for a kernel: the kernel's own `requires(..)`, and every variant's, contain a capability the profile lacks. The CPU target never reports it, because it builds the portable body (the kernel's own when no body is portable). Neither does `cargo gust build`: it collects under a fixed `GUST_PROFILE=dev` and writes the record of every body, so a kernel with no body for `dev` is exported through its own body (that build is never shipped). A crate that declares the profile it builds for gets E0744 first; this one is the build that is outside the declared list. Plain `cargo check`, rust-analyzer and docs.rs set no `GUST_PROFILE`, so they see no capability: a crate whose kernel has no body without a capability gets this error there until the profile is set for them.
Reached through `#[gpu_module]`.
Rejected: a kernel with `requires(subgroups)` and no variant, in a crate that declares `profiles = ["native+subgroups"]` only, built under `GUST_PROFILE=dev` or `native`.
Fixture: `tests/ui/variant-no-body`.
Write instead: build with a profile that provides the capabilities (`GUST_PROFILE=native+subgroups`, `dev+subgroups`), set `GUST_PROFILE` in the `[env]` table of the crate's `.cargo/config.toml` so that every tool that builds the crate sees it (`[env]` `GUST_PROFILE = "dev+subgroups"`), or add a variant that requires less.
Decision: D139.

### GUST-E0751 subgroup operations in a workgroup of partial subgroups

A kernel that calls a subgroup operation has a `workgroup_size` whose product (x times y times z) is not a multiple of 64 (D140). The lane count of a subgroup is a property of the pipeline (per adapter: [VALIDATION](development/VALIDATION.md) appendix B4), so no workgroup size is correct for every device, but a multiple of 64 is a whole number of subgroups on each of them: an invocation count that is not leaves a part-filled subgroup whose operations combine fewer invocations than the kernel counts on. The rule applies to a body that calls an operation; a `requires(subgroups)` body that calls none, and a portable body, may have any size. The message names the kernel and its size, and is spanned over the signature.
Reached through `#[gpu_module]`.
Rejected: `workgroup_size(32, 1, 1)`, `(63, 1, 1)`, `(100, 1, 1)` and `(8, 4, 1)` with a subgroup operation in the body; `(64, 1, 1)`, `(128, 1, 1)`, `(8, 8, 1)` and `(16, 2, 2)` are accepted.
Fixtures: `tests/ui/subgroup-workgroup-size` and `tests/ui/subgroup-workgroup-size-overflow`; the second is `workgroup_size(4294967295, 4294967295, 4)`, whose product is over what a `u64` holds, and the message gives it exactly (73786976260478468100; the product is taken in `u128`).
Write instead: a `workgroup_size` whose product is a multiple of 64.
Decision: D140.

### GUST-E0753 malformed `[package.metadata.gust]` table

The `Cargo.toml` of a crate that uses `#[gpu_module]` or `par_for!` has a `[package.metadata.gust]` table the macro cannot read (D138): an unknown key, a value of the wrong kind, a `profiles` entry that is not a build profile (`<target>[+<capability>]`; `web+subgroups` and a capability on `cpu` are not), an empty `profiles` list, an entry listed twice, a `dev` entry (a dev build is checked as `native` with the same capabilities, so the list says `native...`), `limits` other than `"portable"`, a route that is not a table, names a target other than `gpu` and `cpu`, or has an empty `targets` list (reported at the key), a dotted tag written as a header table instead of a quoted key, or a manifest that is not valid TOML. The accepted forms are inline tables, dotted keys and headers (`[package.metadata.gust.routes.physics]`, the form `cargo package` writes), with basic or literal strings; the `gust` tables are the only part of the manifest that is read, and only `[package.metadata.gust]` (not `[workspace.metadata]`).
Reached through `#[gpu_module]` on a module and `#[gpu_fn]` on a function (an element-wise map), and through `par_for!`: all three read the manifest of the crate.
Message: `Cargo.toml:LINE:COLUMN: <what is wrong>`, with the 1-based line and the column in characters of the offending key or value; the path is always the bare file name. A proc macro has no span inside `Cargo.toml`, so rustc underlines the identifier of the `#[gpu_module]` module, the name of the `#[gpu_fn]` function, or the `par_for!` call, and the line and column are in the message only. The error cannot name one kernel, because the table belongs to the crate: every `#[gpu_module]` module, `#[gpu_fn]` function and `par_for!` call of the crate reports it once, and a crate with none never has its manifest read. The first problem found stops the read; which one that is, when a table has several, is not specified.
Rejected: `profile = ["native"]` (the key is `profiles`), `profiles = ["web+subgroups"]`, `profiles = []`, `profiles = ["native", "native"]`, `profiles = ["dev"]`, `limits = "device"`, `physics = "gpu"` under `routes`, `targets = ["gpu", "tpu"]`, `physics = { targets = [] }`.
Fixtures: `tests/ui/profile-manifest-malformed` and `tests/ui/profile-manifest-empty-targets`; the exact line, column and message of each case are pinned by `crates/gust-macros/src/tests/manifest.rs`, with the corpus of source forms and the manifest `cargo package` wrote.
Write instead: the keys are `profiles` (an array of profile strings), `limits = "portable"` and `routes` (a table of tags, each `{ targets = ["gpu", "cpu"], default = "gpu" }`); a dotted tag is a quoted key, `"physics.broadphase" = {}`; omit `targets` for the default instead of writing an empty list.
Decision: D138.

### GUST-E0760 `gpu_assert!` takes exactly one expression

`gpu_assert!(condition);` is one boolean expression and nothing else (m14.g3a1, D240): no message, no format arguments, no trailing comma, nor a body that does not parse as an expression. The host form is `assert!(condition)`, so an assert that the host would accept with a message is refused on the GPU rather than silently losing the text.
Reached through `#[gpu_module]`, `par_for!`, `gpu_task!` and `gpu_batch!`.
Rejected: `gpu_assert!();`, `gpu_assert!(x < 10u32, "message");`, `gpu_assert!(x < 10u32,);`, `gpu_assert!(x <);`, and a condition that calls `workgroup_barrier` or a subgroup operation (the barrier and subgroup rules read the syntax tree, not a macro's tokens, so the call is refused here: compute the value in a `let` before the assert), and a condition with a `return`, or a `break` or `continue` that leaves it (`gpu_assert!({ if c { return; } true });`, m14.g3a2: a block in the condition has no lowering that could give the jump a meaning in both builds; a loop written inside the condition may `break` and `continue` its own iterations, but a jump in the iterable of a `for` or the test of a `while` belongs to the code around the loop). A condition the emitter has no lowering for is GUST-E0811 with the switch on or off, with the same text: a block (whatever it holds, a statement macro included), an `if` that gives a value, a comparison of arrays; a macro as the whole condition is GUST-E0313 in both builds.
Fixtures: `tests/ui/gpu-assert-form`.
Write instead: `gpu_assert!(x < 10u32);` with a semicolon, and a comment for the message.
Decision: D240.

### GUST-E0761 `gpu_assert!` outside a kernel body

A `gpu_assert!` in a helper function, a method or a closure (a closure inside the body of a `par_for!`, the closure of a `gpu_task!` or a stage of a `gpu_batch!` included), or (with `GUST_DEBUG=1`) in a kernel of a shape that has no debug buffer (a `pixel` kernel). The record names the element that failed, which only a kernel knows: a helper has no dispatch-thread id of its own (the divisor checks that `GUST_DEBUG=1` adds to a helper read the element from a private global that the kernel's entry stores, m14.helpers1; an assert has no such path), and a `pixel` kernel has no binding for the buffer. The `pixel` branch is unreachable through `#[gpu_module]`: the shape classifier refuses the kernel first (GUST-E0723, with the switch on or off), so the emitter's own refusal is a defence that stops a fragment entry with an unbindable storage buffer if the classifier ever learns the macro.
Reached through `#[gpu_module]`, `par_for!`, `gpu_task!` and `gpu_batch!`.
Rejected: `fn check(x: u32) { gpu_assert!(x < 10u32); }` called from a kernel; a `gpu_assert!` in a closure or a method; a `gpu_assert!` in a closure written inside the body of a `par_for!`, inside the closure of a `gpu_task!` or inside a stage of a `gpu_batch!` (the validator refuses these, with the switch on or off, as it does in a written kernel). A `gpu_assert!` as a statement in the body of a `par_for!` is accepted since m15.dbg1d, and in the closure of a `gpu_task!` and in a stage of a `gpu_batch!` (either closure of a fused pair) since m15.dbg1s. A call the macro cannot parse there is GUST-E0760 at that call, and a store or a `let` inside its argument is GUST-E0811, as in a written kernel, unless a stage rule refuses it first (GUST-E1003 for a write to a capture, GUST-E1008 for the in-place target at another index, GUST-E1025 for a scatter target).
Fixtures: `tests/ui/gpu-assert-in-helper`, `tests/ui/gpu-assert-par-for` (a closure in the body), `tests/ui/gpu-assert-par-for-ok` (the accepted form, built with `GUST_DEBUG=1`), `tests/ui/gpu-assert-task`, `tests/ui/gpu-assert-batch` (m14.g3a2; a closure inside the stage since m15.dbg1s). Inside a generic kernel with instances (D315) the error of an assert in a closure of that kernel names the instances (every one, as the closure is in each, unless another GUST-E0761 of the module has the same text); an assert in a helper that several kernels share keeps the plain text; the error of a hand-written kernel beside the instances keeps the plain text.
Write instead: assert in the kernel, on the value the helper returned.
Decision: D240.

### GUST-E0762 no binding left for the debug buffer

`GUST_DEBUG=1` adds one storage buffer, `__gust_debug`, to a kernel that has a `gpu_assert!`, a `gpu_log!` or an index or a divisor to check (GUST-R0001, GUST-R0002; m14.g3fault). A kernel that already has the portable limit's eight storage buffers (`max_storage_buffers_per_shader_stage`) has no binding left for it. The switch off adds nothing and the same kernel builds. A kernel that is a debug kernel only because it reaches a divisor in a helper, a method or a closure (m14.helpers1) gets a text that names that helper and its line. The reader of helpers counts every function whose name is an identifier of the kernel, so a local variable named like a helper can cause the error too, and the text says so.
Reached through `#[gpu_module]`, with `GUST_DEBUG=1`.
Rejected: a kernel with eight storage buffer parameters and a `gpu_assert!`, a `gpu_log!`, or an indexed access of a buffer, under `GUST_DEBUG=1`.
Fixtures: `tests/ui/gpu-assert-budget` (built with `GUST_DEBUG=1`, see its `env.txt`). Inside an instance of a generic kernel the error ends in the instance's name, its generic kernel and its type map (D315, m14.g3a2); a kernel written by hand keeps the plain text.
Write instead: pass fewer buffers to the kernel for the debug run, remove the `gpu_assert!` or `gpu_log!`, build without `GUST_DEBUG`, or, for a kernel with no assert and no log, add `debug = "off"` to its `#[kernel(..)]` (the text names it).
A `par_for!` or `#[gpu_fn]` kernel is a debug kernel under the switch too (m15.dbg1a), and since m15.dbg1b so is a standalone `gpu_task!`. The text names the spelling the user can write: `debug = "off";` in front of the loop of a `par_for!`, `#[gpu_fn(debug = "off")]` on a `#[gpu_fn]`, `debug = "off";` in front of the `gpu_task!` clause list. Fixture: `tests/ui/debug-budget-par-for` (a `par_for!` with eight buffers, built with `GUST_DEBUG=1`); the `gpu_task!` text is pinned by a macro test. Since m15.dbg1c the stages of a `gpu_batch!` are debug kernels under the switch too, and the text of a stage kernel says to add `debug = "off";` in front of this stage of the `gpu_batch!` (pinned by a macro test). A fused pair that would need a ninth binding under the switch is not an error: it is not fused, and the grouping's decision line says "binding cap"; only a single stage with eight buffers of its own is this error. `crates/gust-algo/tests/compact_split_flags.rs` has two kernels at the limit (nine and eight buffers) and says `debug = "off"` on both.
Decision: D240.

### GUST-E0763 `GUST_DEBUG=1` with an export record

`GUST_DEBUG=1` together with `GUST_EXPORT_DIR` (`cargo gust` export mode) for a kernel that has a `gpu_assert!` or a `gpu_log!`. The export record has no layout for the hidden debug buffer yet, and a record that left the buffer out would describe a kernel the device cannot run. Since m14.g3fault the kernels that need the buffer are those with a `gpu_assert!` and those with an index or a divisor that `GUST_DEBUG=1` checks; a kernel with `debug = "off"` and no assert exports as it always did.
Reached through `#[gpu_module]`, with `GUST_DEBUG=1` and `GUST_EXPORT_DIR`.
Rejected: a kernel with `gpu_assert!` or `gpu_log!` expanded in export mode under `GUST_DEBUG=1`.
Write instead: export without `GUST_DEBUG`; add `debug = "off"` to a kernel with no assert and no log; run the debug build through the macro's own descriptor.
When the kernel has a `gpu_assert!` or a `gpu_log!` of its own, the text says to remove it, because `debug = "off"` does not take that site away (m15.dbg1d). Since m15.dbg1a this holds for the generated kernels of `par_for!` and `#[gpu_fn]` that have a site, since m15.dbg1b for a standalone `gpu_task!`, and since m15.dbg1c for the stages of a `gpu_batch!`, and the text names the generator's spelling (`debug = "off";` in front of the loop, the `gpu_task!` or the stage of the `gpu_batch!`, `#[gpu_fn(debug = "off")]`). A precompiled or strict-profile build under `GUST_DEBUG=1` meets the same rule from the other side: a debug kernel has no precompiled artifact, so the strict profile refuses it with a text that says so and names the opt-out where it applies, else `GUST_PROFILE=dev` or unsetting `GUST_DEBUG`.
Decision: D240.

### GUST-E0764 malformed `debug` option of `#[kernel]`, `par_for!` or `#[gpu_fn]`

`#[kernel(.., debug = "off")]` (m14.g3fault, provisional, D344) turns the automatic index and zero-divisor checks of `GUST_DEBUG=1` off for one kernel. It is the only accepted form: the value is the string `"off"`. A `debug` with no value, with another value or given twice is refused. With the switch unset the option has no effect, and a `gpu_assert!` in the kernel stays checked. The same option, one spelling per form (m15.dbg1a, provisional, D344): the clause `debug = "off";` in front of the loop of `par_for!` (and of a `gpu_task!`, where it is the opt-out since m15.dbg1b, and of a stage of a `gpu_batch!`, where it is since m15.dbg1c), and the argument `debug = "off"` of `#[gpu_fn]`, at top level and inside a `#[gpu_module]`. Every malformed form is this code, in both builds; a `debug == x` that is a shape is not read as the clause.
Reached through `#[gpu_module]`, `par_for!`, `#[gpu_fn]`, `gpu_task!` and the stages of `gpu_batch!`.
Rejected: `#[kernel(debug)]`, `#[kernel(debug = "on")]`, `#[kernel(debug = true)]`, `#[kernel(debug = "off", debug = "off")]`, `par_for!(debug = "on"; ..)`, `par_for!(debug = "off", ..)`, `#[gpu_fn(debug = "on")]`, `#[gpu_fn(debug = "off", debug = "off")]`.
Fixtures: `tests/ui/debug-option-form`, `tests/ui/debug-option-par-for`, `tests/ui/debug-option-gpu-fn`.
Write instead: `#[kernel(workgroup_size(64, 1, 1), debug = "off")]`, `par_for!(debug = "off"; i in 0..n, [..] { .. })`, `#[gpu_fn(debug = "off")]`, or no `debug` option.
Decision: D240.

### GUST-E0765 a pixel kernel that `GUST_DEBUG=1` cannot instrument

A `pixel` kernel has no debug buffer, so the automatic checks of `GUST_DEBUG=1` (GUST-R0001, GUST-R0002) cannot be added to it (m14.e0765, provisional, D344). A pixel kernel with at least one check site in its own body, or in a helper, a method or a closure that it reaches (m14.helpers1: the text then names the helper and its line), is a compile error under the switch, reported at the kernel's signature and naming `debug = "off"`: a kernel that cannot be instrumented is never silently skipped (D240). A site is an index into a storage buffer (an input read, a read of the output, a write at an index that is not the own index) or an `/`, `%`, `/=`, `%=` or `rem_euclid` whose divisor is not a literal: any non-literal divisor counts (the macro sees no types; in a grid kernel a float division is wrapped but never records a fault), so a pixel kernel dividing by a non-literal value, floats included, needs `debug = "off"` under the switch. The one exception is the write of the output at the kernel's own index (`out[id.x] = value`, in the spellings the shape classifier accepts), which D120 requires of every pixel kernel: it is in bounds by construction, because the host refuses a pixel read-write output whose length is not exactly the call's element count (D127), so there is no check to skip. With `debug = "off"` the kernel builds as a plain kernel, with no site and no buffer; a pixel kernel with no site builds as the kernel of the build without the switch; with the switch unset nothing changes. The error is raised in a CPU-target build too, because `GUST_DEBUG` is a compile-time switch of the macro. A `gpu_assert!` in a pixel kernel is still GUST-E0723 (the shape classifier keeps such a kernel `grid`-only).
Reached through `#[gpu_module]`, with `GUST_DEBUG=1`.
Rejected: `#[kernel(shape = pixel)] fn paint(id: SV_DispatchThreadID, input: StructuredBuffer<f32>, mut out: RWStructuredBuffer<f32>) { out[id.x] = input[id.x]; }` under `GUST_DEBUG=1` (the read of `input`), and a pixel kernel with `out[i] = a / width` for a `width` that is not a literal.
Fixtures: `tests/ui/debug-pixel-checks` and `tests/ui/debug-pixel-helper` (the check site is in a helper), both built with `GUST_DEBUG=1`, see their `env.txt`; the guide's pixel listing in chapter 4 shows the option on a kernel that divides by a width.
Write instead: `#[kernel(shape = pixel, debug = "off")]` (the text names it), or build without `GUST_DEBUG`.
Decision: D240, D368.

### GUST-E0770 `#[differentiable]` on something that is not a plain helper

`#[differentiable]` (m15.adsupport, provisional, D344) goes on a helper function of the module, bare and not generic. It is refused on a `#[kernel]` (the entry point is not differentiated), on a method, a struct, an enum, a trait or a constant, with arguments, and on a generic helper. On an `impl` block itself the attribute list is judged first and the code is GUST-E0115, and a `#[gpu_fn]` inside a module is GUST-E0716 whatever else it carries.
Reached through `#[gpu_module]`.
Rejected: `#[differentiable] #[kernel] fn run(..)`, `#[differentiable]` on a method of an `impl` block or on a `struct`, `#[differentiable(forward)] fn f(..)`, `#[differentiable] fn f<T: Copy>(a: T) -> T`.
Write instead: a concrete helper function, `#[differentiable] pub fn loss(w: f32, x: f32) -> f32 { .. }`, called from the kernel.
Decision: D345.

### GUST-E0771 a shared-module option that this stage does not take

`#[gpu_module(lib)]` and `#[gpu_module(include(<path>))]` (m14.g1inc, provisional, D344) share code between modules of one crate: a `lib` module has the shared items and no kernel, and an importer `include`s it. In this stage an importer takes exactly one `include(..)`, and the path names a `lib` module of the same crate: it starts with `crate` and has at least two segments (a module and the `lib` module in it). A `self::` or `super::` path is refused: the path is resolved where the importer is written, and the glob import is made one module down, so a relative path would name two different modules. The options are refused when `lib` is repeated or comes with `include(..)` or `route = ".."` (a `lib` module is expanded once, where it is written, and is the same for every importer), when a module has a second `include(..)`, when the path is empty, malformed, starts with `::`, `self` or `super`, or names another crate (sharing across crates is not supported yet), and when either goes on a `#[gpu_fn]` function instead of a module. A `#[gpu_fn]` map function inside a `lib` or an importer is refused with this code too (a map function is not shared in this stage).
The items of a `lib` module that an importer uses must be `pub` (or `pub(crate)`): the importer sees them through a glob import, and a private item is not visible. A `#[pad]` struct of a `lib` module is padded and laid out for a constant buffer in the `lib` (there is no kernel there to reach it), so an importer's `Uniform<T>` of it works, and the struct has the one `new` the `lib` makes; an importer that uses a shared `#[pad]` struct as a storage element (a buffer element, directly or inside its own storage struct) is refused with GUST-E0219 at its use. A `Uniform<T>` of an unmarked shared struct has no compile-time Std140 check here (a plain module has one): it fails only at `create_uniform` at run time, so mark the struct `#[pad]` in the `lib`. Two mistakes that are rustc's, not this code's: an `include(crate::x)` where `x` is no `lib` module (or does not exist) is reported by rustc as an unresolved macro, "cannot find macro `__gust_lib_x`" (the hidden callback that a `lib` module leaves, named after the module), at the path of the `include`; and when the `lib` module itself is refused (any GUST code, GUST-E0772 included) its importers go back as written beside `use <path>::*;`, with no error of their own, so rustc may report follow-on errors (a missing item, a missing function) at the uses of what the expansion would have made. The one GUST error of the `lib` module comes first and is the one to fix.
Where an error in a shared item is reported (pinned by `cargo xtask check-share` on the fixture `tests/share`, with cargo only): a construct GUST refuses in a helper of a `lib` module (`let bad = &a;`, GUST-E0316) gives one error, at that token of the shared file, and none from the importers; a type error that only rustc finds in it (`let bad: u32 = 1.5f32;`, E0308) gives one error, at the shared file too; an error that `slangc` reports in the emitted Slang of a shared line is mapped to the shared file and its line through the kernel's file table (not part of `check-share`: the test `r3_a_slang_only_error_names_the_shared_file_and_line` of `crates/gust-wgpu/tests/share.rs` pins it). Rebuilds: the `lib` and its importers are in one crate, so an edit of a shared helper recompiles that crate (and the leaf crates that depend on it) and nothing upstream, and the content key of every importer's kernel changes with it; a comment-only edit that moves no line leaves the keys unchanged and still recompiles the crate. A comment edit that moves lines changes the line tables of the descriptors (not the keys) and so recompiles dependants; that case is not measured.
Reached through `#[gpu_module]` and `#[gpu_fn]`.
Rejected: `#[gpu_module(lib, lib)]`, `#[gpu_module(lib, include(crate::a::b))]`, `#[gpu_module(include(crate::a::b), include(crate::a::c))]`, `#[gpu_module(include(a::b))]`, `#[gpu_module(include(self::b))]`, `#[gpu_module(include(super::b))]`, `#[gpu_module(include(::other::b))]`, `#[gpu_module(include(crate))]`, `#[gpu_fn(lib)] fn f(x: f32) -> f32 { x }`.
Fixtures: `tests/ui/include-twice`.
Write instead: one `include(crate::path::common)` per importer module (a second shared module waits for a later stage), with the `lib` module in the same crate, or `#[gpu_module(include(crate::path::common), route = "tag")]` to route the importer.
Guide: "Sharing code between modules" in chapter 3 of the `gust` guide (`gust::guide::authoring_model`).
Decision: D240, D344, D364.

### GUST-E0772 a `lib` module holds no kernel

A `#[gpu_module(lib)]` module (m14.g1inc, provisional, D344) holds helpers, structs and constants that importers share, never an entry point: a `#[kernel]` or `#[variant]` function in it is refused, with or without `instances(..)`. The entry point goes in the module that includes the `lib`.
Reached through `#[gpu_module]`.
Rejected: `#[gpu_module(lib)] pub mod common { #[kernel(workgroup_size(64, 1, 1))] pub fn run(..) { .. } }`.
Fixtures: `tests/ui/lib-with-kernel`.
Write instead: keep the helper in the `lib` module and put the `#[kernel]` function in an importer, `#[gpu_module(include(crate::common))]`.
Guide: "Sharing code between modules" in chapter 3 of the `gust` guide (`gust::guide::authoring_model`).
Decision: D240, D344, D364.

### GUST-E0773 a `lib` module its importers cannot read as written

The tokens of a `#[gpu_module(lib)]` module (m14.g1inc, provisional, D344) are handed to every importer inside a hidden macro, and the importer reads them as they stand. So an attribute that can change an item is refused, wherever it stands in the module (on the module, an item, a field or a statement): the allowed ones are `doc`, the lint levels (`allow`, `warn`, `deny`, `forbid`, `expect`), `derive`, `repr`, `#[pad]` and `#[differentiable]`, which GUST reads itself. `cfg` and `cfg_attr` are refused too: the importer cannot evaluate them. A `$` in the module is refused (a `macro_rules!` item is the usual way to have one): the macro that carries the tokens would read it as its own. The module is then refused as a whole, with the one error, and its importers go back as written beside their import, as for GUST-E0772. The check is made on the `lib` module, once.
Reached through `#[gpu_module]`.
Rejected: `#[gpu_module(lib)] pub mod common { #[cfg(unix)] pub fn f(v: f32) -> f32 { v } }`, `#[cfg_attr(test, inline)]` or `#[some_macro]` on an item, a `macro_rules!` item with `$v:expr`.
Fixtures: `tests/ui/lib-cfg-attribute`, `tests/ui/lib-dollar-macro`, `tests/ui/lib-refused-importer` (a refused `lib` with an importer).
Write instead: no conditional compilation in the shared module (put the choice in the importer, or in a route), and no macros: write the items out.
Guide: "Sharing code between modules" in chapter 3 of the `gust` guide (`gust::guide::authoring_model`).
Decision: D240, D344, D366.

### GUST-E0774 an importer item named like a shared item

An item of a module that takes `include(<path>)` (m14.g1inc, provisional, D344) with the name of an item of the `lib` module it includes: a struct, enum, union, constant, static, function, type alias, trait, module, or the new name of a `use .. as name;`. In Rust a local item shadows the glob import of the shared module (and is ambiguous with it in some forms, rustc E0659), and in the Slang the name would be declared twice, so the importer is refused before the two are merged, at the importer's item. The validator refuses `use`, a nested `mod`, a macro, a `static` and a type alias in a GPU module with its own code, so the `use .. as name;` form, a `mod` and the like are named here only to choose which code fires first.
Reached through `#[gpu_module]`.
Rejected: a `lib` with `pub fn twice(..)` and an importer with its own `pub fn twice(..)`, or its own `struct Agent` beside the shared `Agent`.
Fixtures: `tests/ui/include-name-collision`.
Write instead: rename one of the two, or drop the importer's copy and use the shared one.
Guide: "Sharing code between modules" in chapter 3 of the `gust` guide (`gust::guide::authoring_model`).
Decision: D240, D344, D366.

### GUST-E0775 malformed `gpu_log!`

A `gpu_log!` (m14.g4log, provisional, D344) whose form is wrong, with `GUST_DEBUG=1` on or off. The form is one string literal and then one argument per placeholder: `gpu_log!("cell {u} at {f2}", cell, position);`. The placeholders are `{u}`, `{i}`, `{f}` and `{x}` (one word each: unsigned, signed, float, and unsigned shown in hexadecimal) and `{u2}`, `{u3}`, `{u4}`, `{i2}`, `{i4}`, `{f2}`, `{f3}`, `{f4}` (a vector, that many words); `{{` and `}}` are braces. The macro sees no types, so the letter names the conversion of the argument; a letter that does not fit the argument is a conversion Slang may refuse. A line carries at most four argument words in all. There is no `{i3}`: `gust::math` has no `IVec3` yet, so no argument could have its type. The arguments run only when `GUST_DEBUG=1` is on, so one that calls `workgroup_barrier` or a subgroup operation, or that leaves itself with `return`, `break` or `continue`, is refused for the reason a `gpu_assert!` condition is (GUST-E0760), but with this code (GUST-E0775), in both builds.
Reached through `#[gpu_module]`, `par_for!`, `gpu_task!` and `gpu_batch!`.
Rejected: `gpu_log!();`, `gpu_log!(name);` and `gpu_log!(FORMAT, x);` (the format must be a string literal, not a constant), `gpu_log!(concat!("a", "b"));`, `gpu_log!("{}", x);`, `gpu_log!("{u:x}", x);`, `gpu_log!("{q}", x);`, `gpu_log!("{i3}", v);`, `gpu_log!("{", x);`, `gpu_log!("{u} {u}", x);` (one argument short), `gpu_log!("{u}", a, b);` (one too many), `gpu_log!("{u4} {u}", a, b);` (five words), `gpu_log!("{u}", subgroup_add(x));`.
Fixtures: `tests/ui/gpu-log-form`.
Write instead: a format with the placeholders above and one argument for each, at most four words. An argument is a `u32`, `i32`, `f32` or `bool` (one word), or a `UVec2`, `UVec3`, `UVec4`, `IVec2`, `IVec4`, `Vec2`, `Vec3` or `Vec4`. A hole and an argument of different widths (`{u2}` given a scalar) are not GUST-E0775: the host twin does not compile, with rustc's own trait-bound error at the argument (`tests/ui/gpu-log-width`).
Decision: D240, D344.

### GUST-E0776 `gpu_log!` outside a kernel body

A `gpu_log!` in a helper function, a method or a closure (a closure inside the body of a `par_for!`, the closure of a `gpu_task!` or a stage of a `gpu_batch!` included), with `GUST_DEBUG=1` on or off (m14.g4log, provisional, D344). A line records the element that logged it, which only a kernel knows, and a helper is emitted before the debug buffer's declarations (only the divisor checks of m14.helpers1 reach a helper, through a private global that holds the element), so a log there would have no buffer; an explicit log is a request, and D240 says a request is never silently skipped. The restriction is not lifted by the divisor checks. A `gpu_log!` in a `pixel` kernel is GUST-E0723 (the shape classifier refuses the kernel first), not this code.
Reached through `#[gpu_module]`, `par_for!`, `gpu_task!` and `gpu_batch!`.
Rejected: `fn note(x: u32) { gpu_log!("{u}", x); }` called from a kernel; a `gpu_log!` in a closure or a method; a `gpu_log!` in a closure written inside the body of a `par_for!`, inside the closure of a `gpu_task!` or inside a stage of a `gpu_batch!`; a `gpu_log!` in a `#[gpu_fn]` function (a helper of the generated module). A `gpu_log!` as a statement in the body of a `par_for!` is accepted since m15.dbg1d, and in the closure of a `gpu_task!` and in a stage of a `gpu_batch!` since m15.dbg1s. A call the macro cannot parse there is GUST-E0775 at that call.
Fixtures: `tests/ui/gpu-log-in-helper`, `tests/ui/gpu-log-par-for` (a closure in the body), `tests/ui/gpu-log-par-for-ok` (the accepted form, built with `GUST_DEBUG=1`).
Write instead: log in the kernel body, on the value the helper returned.
Decision: D240, D344.

### GUST-E0777 the reader of helpers of `GUST_DEBUG=1` missed a function the call graph reaches

An invariant of the macro, not a rule about your code (m14.helpers1, provisional, D344). Under `GUST_DEBUG=1` the zero-divisor checks reach every helper, method and closure that a kernel can call. The macro finds them by reading identifiers and compares its set with the real call graph of the validator; a function that the graph reaches and the reader does not would have its divisor checks skipped, and D240 says a check is never skipped silently. The error is reported at the kernel's signature and names the functions. No call form of today's dialect produces it (the two readers agree on all of them, pinned by tests); it exists so that a call form added later fails loudly until the reader learns it.
Unreachable through `#[gpu_module]`: defence in depth. The validator's call graph and the reader of helpers agree on every call form of the dialect today.
Rejected: nothing today. A unit test builds the error from a made-up set.
Fixtures: none (it cannot be reached from source).
Write instead: `#[kernel(.., debug = "off")]` on the kernel, or build without `GUST_DEBUG`, and report the call form. For a generated kernel (m15.dbg1a) the text names the generator's spelling instead: `debug = "off";` in front of the `par_for!` loop, the `gpu_task!` or the stage of a `gpu_batch!` (m15.dbg1c), `#[gpu_fn(debug = "off")]`.
Decision: D240, D344.

### GUST-R0003 assertion failed (run time)

Not a macro code: the text of a failed `gpu_assert!` that a `GUST_DEBUG=1` dispatch recorded and the host decoded (`gust::debug::DebugFault`): the line `GUST-R0003 assertion failed: <condition> at <file>:<line>:<column>, element (x, y, z)`, the condition between backticks. The file is the kernel module's recorded path, the position is the assert's own (counted from 1), and the element is the dispatch-thread id of the invocation that failed it. The invocation carries on (record, then run unchanged), a launch records at most 16 failures and counts the rest (`DebugReport::attempts`), and the recorded ones are ordered by site, then element, not in the order the GPU ran them. `HeadlessDevice::take_debug_reports` returns the reports.
Decision: D240.

### GUST-R0001 index out of bounds (run time)

Not a macro code: the text of an indexed access of a storage buffer, in a kernel's own body, whose index was not below the buffer's length, recorded by a `GUST_DEBUG=1` dispatch (m14.g3fault, provisional, D344): `GUST-R0001 index out of bounds: index I, length L, in `<expression>` at <file>:<line>:<column>, element (x, y, z)`. `DebugFault::kind` is `FaultKind::Index` and `args[0]`, `args[1]` are the index and the length. The access runs on as the GPU runs it (record, then run unchanged), so the CPU twin's panic and the GPU's continuation are an edge-case difference (D39). A negative signed index shows as its `u32` value. The check covers the accesses written in the kernel function itself (a `grid` kernel). An access of a storage buffer cannot stand in a helper function, a closure or a method (D154), so this code is a kernel-body code; the divisor checks of GUST-R0002 do reach them. Not instrumented: the syncs a `gpu_batch!` generates for a deferred target (they hold no caller expression, and the spare one's run before a resize is read by nobody, m15.dbg1c; the kernels of `par_for!` and `#[gpu_fn]` are checked under the switch since m15.dbg1a, their scaffold included, a standalone `gpu_task!` since m15.dbg1b and the stages of a `gpu_batch!` since m15.dbg1c); a `pixel` kernel with `debug = "off"` (it has no debug buffer: without the option a pixel kernel with a check site is GUST-E0765 under the switch); an index into a local, workgroup or uniform array; and the inner index of `buf[i][j]`. A `buf[i] = [e; N]` with `N` over the repeat limit checks `i` once for each of the `N` stores the lowering writes, so one site can record up to `N` faults of one element. Record-then-run is safe only because wgpu's own run-time checks keep the access in bounds: on a device opened with `DeviceOptions::unchecked_kernels` (D339) the access that follows a GUST-R0001 record is undefined behaviour. The same record limits as GUST-R0003 apply.
Decision: D240.

### GUST-R0002 zero divisor (run time)

Not a macro code: the text of an integer `/`, `%`, `/=`, `%=` or `rem_euclid` in a kernel's own body, or in a helper function, a method or a closure that the kernel reaches (m14.helpers1; the fault names the helper's own line, not the call's), whose divisor was zero (a component of a vector divisor counts), recorded by a `GUST_DEBUG=1` dispatch (m14.g3fault, provisional, D344): `GUST-R0002 zero divisor: `<expression>` at <file>:<line>:<column>, element (x, y, z)`; `DebugFault::kind` is `FaultKind::ZeroDivisor`. A literal divisor is not checked, a float division is not a fault, and `i32::MIN / -1` is not checked. The division runs on as the GPU runs it. The generated-kernel limitation of GUST-R0001 (the syncs of a `gpu_batch!`) holds here too, and so does its `pixel` kernel rule (GUST-E0765 under the switch unless the kernel says `debug = "off"`).
Decision: D240.

### GUST-R0004 log lines dropped (run time)

Not a macro code: the last line of the report of a `GUST_DEBUG=1` dispatch that logged more lines than its buffer holds (m14.g4log, provisional, D344): `GUST-R0004 log lines dropped: N (capacity 4096)`. A kernel with a `gpu_log!` has a log region of 4096 lines per dispatch; the first 4096 by arrival on the GPU are kept (`DebugReport::logs`) and every attempt is counted (`DebugReport::log_attempts`), so `N` is the attempts minus the lines kept. When the counter reached its limit (2^31) the text reads `at least N`, because the count stopped. Which lines were kept is by arrival, not by element, so a program that must see a given element's line logs from fewer elements (one `if` on the element id). The report prints the kept lines sorted by element, then site, then values. `decode_with_logs` returns the report; `HeadlessDevice::take_debug_reports` carries it to the host, and `CpuDevice::take_debug_reports` carries the CPU twin's report (the twin keeps the first 4096 in element order). A dropped line is never silent (D240).
Decision: D240, D369.

### GUST-R0005 faults dropped (run time)

Not a macro code: the line of the report of a `GUST_DEBUG=1` dispatch whose faults (asserts, index faults and zero divisors) outnumbered the 16 records of its buffer (m14.g4log, provisional, D344): `GUST-R0005 faults dropped: N (capacity 16)`, `N` being the attempts minus the records kept (`at least N` at the counter limit). It replaced the text "(N more not recorded)", which had no code. The kind of a dropped fault is not recorded, so a report with a dropped fault says "fault(s)" in its headline, not "assertion failure(s)", even when every kept record is an assert. Logs have their own records and cursor and cannot push a fault out (GUST-R0004 is their remainder).
Decision: D240, D369.

### GUST-R0006 indirect workgroup count above the device limit (run time)

Not a macro code: the line of the report of a `GUST_DEBUG=1` indirect launch (`HeadlessDevice::encode_dispatch_indirect`, a staged graph's `run_indirect` or `dispatch_indirect`) of a kernel with a debug descriptor, when one of the three workgroup-count words it reads (x, y, z) is above the device's per-dimension limit (m15.indcheck, provisional, D344): `GUST-R0006 indirect workgroup count above the device limit: read (x, y, z), limit L, at the launch`. The launch has no site and no element, so the fault is in `DebugReport::launch_faults` (`LaunchFault::IndirectCount { words, limit }`), not in `faults`; it counts in `attempts`, shares the 16 records with the other faults (GUST-R0005 counts what does not fit) and makes the headline say "fault(s)". `L` is the device's own `limits().max_compute_workgroups_per_dimension`: a device lowered with `with_limits` reports against the lowered number, and an adopted device against the limits its caller asked for. The check only records: the launch runs as in release, so wgpu zeroes the dispatch where it validates indirect calls (the default instance flags), and where it does not (an adopted device on an instance without `VALIDATION_INDIRECT_CALL`) the result is wgpu's undefined one and the report still shows the fault. A kernel with no debug descriptor (every build without `GUST_DEBUG=1`; under the switch a kernel with `debug = "off"` and no `gpu_assert!` or `gpu_log!`, and a kernel in which the debug build found no check site) is not checked, and its caller keeps the duty to bound the count. The report has a text form only: no JSON form of a `DebugReport` exists; a later form carries `launch_faults` in it. The CPU twin never reports it. Write instead: clamp the count in the kernel that writes the arguments, to `limits().max_compute_workgroups_per_dimension`.
Decision: D240, D398.

### A `GUST_DEBUG=1` build without debug assertions (rustc, not a macro code)

A crate built with `GUST_DEBUG=1` and `debug-assertions = false` fails to compile in a constant assertion that the expansion of a kernel with a `gpu_assert!` adds (rustc E0080, the message says that `GUST_DEBUG=1` needs debug assertions). The switch is a debug build's: a release build neither pays for the buffer nor reads it.
Fixtures: `tests/ui/debug-without-assertions` (built with `GUST_DEBUG=1` and `CARGO_PROFILE_DEV_DEBUG_ASSERTIONS=false`, see its `env.txt`).
Write instead: build with a profile that has `debug-assertions = true`, or unset `GUST_DEBUG`.
Decision: D240.

### Numbers in the M8 range that are not assigned, and the M8 errors that are not macro codes

E0737, E0738, E0739 and E0752 are not assigned and have no heading: the range was set aside for M8's slices, and they
ended without needing them (E0752 was the planned refusal of a CPU route on a web profile; spike S0 ended in the
answer that the route is allowed, D151). A number is never reused for something else, so they stay free for a later
check of the same family, and a code appears on this page only when the macro reports it. E0322 and E0420 are two
more numbers that were never assigned (the E03xx and E04xx ranges skip them); the same rule holds, and they stay
unassigned when the codes freeze at the first crates.io release (D33).

The driver (`cargo gust build`, `check`, `run`, `test` with a `gust.toml`, D151) reports its mistakes as plain errors
with the file, the line and the tag (an unknown tag, a target outside the tag's `targets`, a route that names a
capability profile, two packages that give one variable name, `--workspace` over a member with a `gust.toml`); they
have no code, because the driver is a tool and not the macro, and they happen before cargo builds.

Three run-time errors of `gust-compute-wgpu` belong to M8 and are values of `Error`, not macro codes:
`MissingCapability { capability, adapter, kernel }` (at open, when the device options request a capability the adapter
does not offer, `kernel` is `None`; at launch, when a kernel's `requires` names a capability the device was not opened
with; on `wasm32` every non-empty request is refused at open), `KernelTarget` (a kernel passed by its descriptor whose
target is not the GPU; the typed entry points refuse the same case at compile time with E0277) and `SubgroupSize` (a
subgroup kernel whose workgroup is not a multiple of the largest subgroup size wgpu reports for the adapter, which
GUST-E0751 checks against 64 at compile time). Decisions: D140, D142, D145.

## E08xx: emitter-only rejections

These are checked by the Slang emitter after the validator has accepted the module. The
validator does not check everything the emitter does, so most are reached through
`#[gpu_module]` (a kernel parameter that is not a resource, a `let` without an initializer, a
tuple expression, a struct literal in the wrong place). Those marked "Unreachable through
`#[gpu_module]`" are a second line of defence that keeps the emitter from producing wrong Slang if
the validator ever lets the shape through; unit tests call the emitter directly for them.
A rule that the validator and the emitter both enforce with the same message shares the
validator's code (for example E0116, E0117 and E0511); the codes below are for messages
only the emitter has.

### GUST-E0801 unsupported entry point parameter

Slang compute entry points accept resources and the dispatch thread id only.
Reached through `#[gpu_module]`.
Rejected: a kernel parameter whose type is not a resource or `SV_DispatchThreadID`.
Write instead: pass data through a buffer.
Decision: D02.

### GUST-E0802 kernel needs a dispatch id parameter

An emitted kernel has a dispatch-thread parameter to index its work.
Unreachable through `#[gpu_module]`: defence in depth. The validator rejects the same kernel as E0109 first.
Rejected: a `#[kernel]` function with no `SV_DispatchThreadID` (or legacy `Invocation`) parameter.
Write instead: add `id: SV_DispatchThreadID`.
Decision: D02.

### GUST-E0803 `let` needs an initializer

Slang locals are always initialised.
Reached through `#[gpu_module]`.
Rejected: `let x: u32;`.
Write instead: `let x: u32 = 0;`.
Decision: D02.

### GUST-E0804 item inside a function

Functions, structs and constants are declared in the module, not in a body.
Reached through `#[gpu_module]`.
Rejected: a `fn`, `struct` or `const` declared inside a kernel body.
Write instead: declare it in the module.
Decision: D02.

### GUST-E0805 macro statement

A macro invoked as a statement. The validator does not see statement macros, so the emitter
reports them; a macro used as an expression is E0313.
Reached through `#[gpu_module]`.
Rejected: `asm!("...");`.
Write instead: plain Rust statements.
Decision: D02.

### GUST-E0806 struct literal field needs a name

Struct literals name their fields.
Reached through `#[gpu_module]`.
Rejected: a tuple-style struct literal field.
Write instead: `Pair { first: a, second: b }`.
Decision: D02.

### GUST-E0807 unsupported `let` binding form

The emitter's own check of the `let` pattern.
Unreachable through `#[gpu_module]`: defence in depth. The validator applies the same check to every `let` and reports E0319 first.
Rejected: `let (a, b) = pair;`.
Write instead: one identifier, optionally typed: `let a: u32 = pair.first;`.
Decision: D02.

### GUST-E0808 atomic operand is not a mutable reference

The emitter's own check of an atomic call's first argument.
Unreachable through `#[gpu_module]`: defence in depth. The validator reports E0602 or E0608 first.
Rejected: `atomic_add(counter, 1u32)`.
Write instead: `atomic_add(&mut counter[0], 1u32)`.
Decision: T10.

### GUST-E0809 atomic operand is not a buffer element

The emitter's own check of an atomic call's reference.
Unreachable through `#[gpu_module]`: defence in depth. The validator reports E0609 first.
Rejected: `atomic_add(&mut counter, 1u32)`.
Write instead: `atomic_add(&mut counter[0], 1u32)`.
Decision: T10.

### GUST-E0810 struct literal in an unsupported position

A struct literal is a `let` initializer or the right side of an assignment.
Reached through `#[gpu_module]`.
Rejected: passing `Pair { first: 1, second: 2 }` directly as an argument.
Write instead: bind it to a local first, or copy a buffer element and update its fields.
Decision: D02.

### GUST-E0811 unsupported expression

An expression form the emitter has no lowering for. A tuple literal `(1u32, 2u32)`, an array literal or repeat in the positions below, and an `if`/`else` chain that gives a scalar or vector value as the whole initializer of a `let` (`let w: u32 = if c { 1u32 } else { 2u32 };`, see [SEMANTICS](SEMANTICS.md) section 18) are accepted; what stays here is the rest.
Reached through `#[gpu_module]`.
Rejected: an array literal or a repeat `[e; N]` where Slang cannot type it or the macro cannot keep its order: an untyped `let` (`let a = [1u32, 2u32];`, because slangc cannot infer the type of `{ .. }`), a position other than a typed `let`, an assignment, a call argument or a returned value (a literal), and a position other than the whole initializer of a typed `let`, the whole right side of an assignment statement or a returned or tail value (a repeat, so that `e` is evaluated once; a returned repeat longer than 16 elements, and a repeat as a struct field value, are refused too); a `match` as an array value (use `if`/`else` statements, or a helper that returns the array); `==`, `!=` and the orderings on arrays (locals, parameters, array fields and buffer elements; compare the elements); a block used as a value `{ 1u32 }`; an `if` as a value in any position but the whole initializer of a `let` (a call argument, an operand, the right side of an assignment, a `return` value, a struct field; the tail `if` of a function that returns a value is the statement form and stays accepted; `let w: u32 = 1u32 + if c { 1u32 } else { 2u32 };` is not the whole initializer), an `if` as a value without an `else` (at any `else if` of the chain too), an `if let` as a value, an `if` value whose type is not a `bool`, `i32`, `u32`, `f32` or a vector (an array, a struct, a matrix, a tuple, an `Option`), and an untyped `let` whose branches show no type (`let w = if c { 1 } else { 2 };`, `let w = if c { f(1u32) } else { f(2u32) };`: annotate it, `let w: u32 = ..`, or end a branch in a suffixed literal, a `bool`, a comparison, an `as` cast or a vector constructor `Vec2::new(..)`); the dereference `*x` (`*self` included: no value of the dialect is a reference, so write `self.field` or use a local copy).
Known edge of the array comparison: the macro refuses a comparison only when both operands resolve to arrays, because the test is `&&` over the two sides. An operand never resolves when it is a field whose name is one to four letters of `xyzwrgba` (the macro takes it for a vector component, so `id.x < n` is fine in a module with an array field `x`; the exemption is wider than the dialect's swizzles, which are `x`, `y`, `z` and `w`, so array fields named `a`, `b`, `ab` or `bag` are exempt too), or when its name is bound twice with different lengths or also as a non-array, or when two structs give a field name different lengths. A comparison where only one side resolves to an array, or where an array field has such a name (`a.x == b.x`), is therefore not refused by the macro and reaches slangc, which refuses every one of them (`E39999`, no overload of the operator for arrays; measured, see [VALIDATION](development/VALIDATION.md) appendix B5). The refusal is loud, never a wrong comparison.
Write instead: the supported expression forms listed in the validator codes above; bind an array to a typed local first (`let a: [u32; 3] = [1, 2, 3];`: the annotation carries the element type and the length, and typed elements such as `1u32` do not replace it).
Fixture: `tests/ui/unsupported-expression-array-untyped` (`cargo xtask check-ui`, `code: none` plus the whole message; the untyped `let a = [1u32, 2u32];`).
Decision: D02, D159, D216.

### GUST-E0812 unsupported literal

GPU literals are booleans and 32-bit numbers.
Reached through `#[gpu_module]`.
Rejected: `'a'`, `"text"`, `1u64`.
Write instead: `bool`, `i32`, `u32` or `f32` literals.
Decision: D02.

### GUST-E0813 type must be a named path

A type in a signature or `let` is a name the emitted Slang can use.
Reached through `#[gpu_module]`.
Rejected: tuple and reference types in a position that needs a named type, such as `(u32, u32)` or `&u32`.
Write instead: a named type such as `u32` or a struct from the module.
Decision: D02.

### GUST-E0814 `Result` needs a payload type

The emitter's own check of a `Result` type.
Unreachable through `#[gpu_module]`: defence in depth. The validator accepts `Result` only as `Result<T, T>` and reports E0504 first.
Rejected: `Result<>`.
Write instead: `Result<u32, u32>`.
Decision: D02.

### GUST-E0815 resource element type must be a path

The emitter's own check of a resource's element type.
Unreachable through `#[gpu_module]`: defence in depth. The emitter rejects a resource type that is not a path as E0813 first.
Rejected: `StructuredBuffer<*const u32>`.
Write instead: `StructuredBuffer<u32>`.
Decision: D02.

### GUST-E0816 resource needs one element type

A resource names its element type.
Reached through `#[gpu_module]`.
Rejected: `StructuredBuffer` with no generic arguments.
Write instead: `StructuredBuffer<u32>`.
Decision: D02.

### GUST-E0817 resource element type missing

A resource's generic argument is a type, not a lifetime.
Reached through `#[gpu_module]`.
Rejected: `StructuredBuffer<'a>`, a resource with only a lifetime argument.
Write instead: `StructuredBuffer<u32>`.
Decision: D02.

### GUST-E0818 a loop of a `#[differentiable]` helper has no literal bounds

A `for` in a `#[differentiable]` helper whose range does not have an integer literal at both ends (a negated literal such as `-4i32` is one; m15.adsupport, provisional, D344). slangc differentiates a loop only when it knows a limit on the trips, and GUST's own bound is a local, so the emitter writes `[MaxIters(n)]` in front of the `for` with `n` the number of trips of the literal range. A bound that is a variable, a field, a `const` or an expression gives it no `n`.
Reached through `#[gpu_module]`.
Rejected: `for k in 0u32..n`, `for k in n..8u32` and `for k in 0u32..N` (a `const`) inside a `#[differentiable]` helper. The same loop in a helper without the marker is as accepted as before.
Write instead: literal bounds (`0u32..4u32`), or take the loop out of the differentiable helper.
Decision: D345.

## E09xx: reserved names and shadowing

### GUST-E0901 reserved prefix

Names starting with `__gust_`, `__gpu_` or `__Gust` are generated shader symbols (`__GustResult`, the
generics of the typed call, and the `__gust_r_` prefix of renamed identifiers, see below). The check reads the
unrawed name, so `r#__gust_r_new` is rejected too.
Reached through `#[gpu_module]`.
Rejected: `fn __gust_not(x: u32) -> u32`, a parameter named `__gpu_len_out`, a local named `__GustCount`.
Write instead: any other name. The names bound by a tuple destructuring (`let (__gust_r_new, z) = ..;`) are checked too.
Fixture: `tests/ui/tuple-reserved-binding` (code: none).
Decision: D02.

### Renamed identifiers (not a diagnostic)

A few Rust names are valid in the Rust twin but cannot be Slang identifiers, or would capture a name the generated
Slang uses: `new`, `class`, `float4`, `mul`, `uint`, `none`, `var`, `true`, `false` and the rest of the collision table in
`crates/gust-macros/src/slang/collisions.rs`. The macro emits such a name as `__gust_r_<name>` at every site (local,
parameter, helper, struct, field, kernel parameter) and leaves every other name as written; a raw prefix (`r#new`) is
stripped first. Nothing is rejected, so there is no code, and the Rust source is unchanged. A raw `r#true` or `r#false` is renamed because, left alone, it would silently change what the `true` and `false` literals that GUST writes after it mean (slangc takes the program and stores the other value); a local named `var` would break every local after it.

- **Slangc messages** have the prefix deleted before they reach you, so an error about `__gust_r_new` says `new`. The
  rename only ever writes the prefix at the start of a name, so the deletion (at a word boundary, in front of a name) undoes it; a name that merely contains the text, such as `a__gust_r_b`, is left as written. The line mapping is unchanged.
- **naga and wgpu messages are not de-renamed.** slangc has already mangled the name, so a shader-creation error names
  `_gust_r_new_0` (a leading underscore, a trailing counter). Read `_gust_r_<name>_N` as the Rust name `<name>`.
- **Exported Slang, artifacts and reflection** keep the renamed text, because it is the compiled text. Kernel
  descriptors carry the emitted names (`ParameterDescriptor.name`, `StructFieldLayout.name`), so a layout-check
  message about a renamed parameter or field names `__gust_r_<name>`, which you can search for in the exported
  `.slang`. `rust_type` keeps the Rust spelling.

Decision: D81 (renaming is a build-time text rule).

### GUST-E0902 shadowed parameter

A local cannot reuse the name of a resource or dispatch-thread parameter, because the
emitted prologue and length symbols are keyed by it.
Reached through `#[gpu_module]`.
Rejected: `let out = 1u32;` when `out` is a buffer parameter, `for id in 0u32..n`.
Write instead: pick a different local name.
Decision: D02.

## E10xx: stages and batches

The codes of `gpu_task!`, the stage written at the call site (plan m14.s2, slice s2a1). A stage is lowered through the
generator of `par_for!`, so a mistake in the body is the code of the dialect (E03xx and the others), not one of these.

### GUST-E1001 `gpu_task!` call that is not one of its forms

A `gpu_task!` call is `gpu_task!([options;] SHAPE, [captures,] |params| [-> T] { body })`. The shape is an extent for a 1-D stage, a `(w, h)` pair for a 2-D one, or `&mut target` (a plain variable) for an in-place stage, which is 1-D only. The closure is not `move` or `async`, takes one plain parameter per axis, names the element type of the result with `-> T` for a free stage and has none for an in-place stage, and its body ends in the result expression of a free stage. A capture list is optional only when there are no captures. A `GpuVec` capture, the hidden `descriptor;` clause and any trailing tokens are refused.
Reached through `#[gpu_module]`, raised by `gpu_task!` only (the function-like macro that shares the validator of `#[gpu_module]`).
Rejected: `gpu_task!(n, |i| { i })` (no result type), `gpu_task!(n, [], move |i| -> u32 { 1u32 })`, `gpu_task!((w, h), |x| -> u32 { 1u32 })` (one parameter for two axes), `gpu_task!(&mut d, [d: &mut [f32]], |x, y| { })` (an in-place stage is 1-D), `gpu_task!(n, |i| -> u32 { let x = 1u32; })` (no result expression).
Fixture: `tests/ui/task-form`.
Write instead: one of the forms above, for example `gpu_task!(n, [a: &[f32], k: f32], |i| -> f32 { a[i] * k })`.
Decision: plan m14.s2, slice s2a1.

### GUST-E1002 `gpu_task!` capture the macro cannot type, or a capture missing from the list

Every capture is written in the list with its type, because a macro sees no types: a host slice `&[T]` of a buffer element type, or a scalar of the four types. The target of an in-place stage is a capture too, as `name: &mut [T]`; a target with no entry, or an entry that is not a `&mut` slice, is this error. So is a name that the body uses and that is not a closure parameter, a local of the body or an entry of the list (the kernel sees no variable of the call site, and without the entry the build would stop at rustc's "cannot find value"). The message names the entry to write. In a stage of a batch the stored enum elements are accepted: `b.input::<Mode>(..)`, a stage's `-> Mode`, a read of such a handle and an in-place target of enum elements (`&mut Stage<Mode>`; see GUST-E1005 and GUST-E1012). A host slice of enum elements (`&[Mode]`) is refused as every host slice of a batch is (GUST-E1005: upload it into an input).
Reached through `#[gpu_module]`, raised by `gpu_task!` only (the function-like macro that shares the validator of `#[gpu_module]`).
Rejected: `gpu_task!(&mut data, [], |i| { data[i] = 1u32; })`, `gpu_task!(n, [k: f32], |i| -> f32 { a[i] * k })` (`a` is not in the list), `gpu_task!(n, [a: &[bool]], |i| -> u32 { 1u32 })`, `gpu_task!(n, [a: Vec<f32>], |i| -> f32 { 1.0 })`, `gpu_task!(n, [a: &[u64]], |i| -> u32 { 1u32 })`.
Fixture: `tests/ui/task-capture`.
Write instead: the entry with its element type, `data: &mut [u32]`.
Decision: plan m14.s2, slice s2a1.

### GUST-E1003 write to a capture of a `gpu_task!`

A stage writes only its result buffer (the value of the closure, stored at the invocation's own index) or, in an in-place stage, its own target. Captures are read-only: an assignment or compound assignment to a capture, a `&mut` borrow of anything but the target, and a `&mut [T]` entry that is not the target are this error.
Reached through `#[gpu_module]`, raised by `gpu_task!` only (the function-like macro that shares the validator of `#[gpu_module]`).
Rejected: `a[i] = 1u32;` and `a[i] += 1u32;` for a capture `a`, `let r = &mut a[i];`, `gpu_task!(n, [out: &mut [u32]], |i| -> u32 { 1u32 })`.
Fixture: `tests/ui/task-write`.
Write instead: return the value as the tail of the closure, or make the buffer the target of an in-place stage with `gpu_task!(&mut data, [data: &mut [T]], |i| { data[i] = ..; })`.
Decision: plan m14.s2, slice s2a1.

### GUST-E1004 `bool` as the element of a stage of a batch

A buffer holds a `bool` as a `u32` word, so a stage of a batch has no `bool` element: a `Stage<bool>` that a stage reads or writes (an input or an earlier stage declared with `bool`) and a `bool` result type (`|i| -> bool { .. }`) are this error. The message names the fix, a `u32` holding `0` and `1`; a `#[derive(GpuEnum)]` enum is accepted as a parameter type and as an element of a batch (`b.param::<Mode>(..)`, `b.input::<Mode>(..)`, a stage's `-> Mode`: see GUST-E1005), which a `bool` is not. A `bool` parameter (`b.param::<bool>(..)`, read as `p.get()`) and a `bool` scalar capture are not elements and stay allowed. Outside a batch, `gpu_task!`, `map` and `par_for!` keep their own text for a `bool` buffer (GUST-E1002 for the `bool` slice entry of a stand-alone `gpu_task!`).
Reached through `#[gpu_module]`, raised by `gpu_task!` written inside a `gpu_batch!` (the function-like macros that share the validator of `#[gpu_module]`). The check is made where a stage is read, so one mistake can report more than once: a `-> bool` stage that a later stage reads is E1004 twice (once on the result type, once on the reader's handle), and a `b.input::<bool>(..)` that a stage reads is E1004 plus the compiler's own error (`bool` is not `GpuPod`); one that no stage reads is only the compiler's error. A later slice raises the check where the block declares the handle.
Rejected: `gpu_task!(n, |i| -> bool { i > 2u32 })` in a block, and a stage whose body reads `flags` after `let flags = b.input::<bool>(n);`.
Fixture: `tests/ui/batch-bool`.
Write instead: a `u32` holding `0` and `1`; a stage's last expression is not a value `if` (GUST-E0811), so bind it first: `|i| -> u32 { let v: u32 = if i > 2u32 { 1u32 } else { 0u32 }; v }`.
Decision: D157 as amended by D222 and D244, plan m14.s2, slice s2e.

### GUST-E1005 `gpu_batch!` form this release does not have, or a stage the macro cannot read

A `gpu_batch!` is `gpu_batch!("name", on(&device); [in_flight(n);] |b| { .. })`, and its stages are `gpu_task!` calls written directly in the block. The macro reads the block's `let`s to learn the type of each handle and parameter (`b.input::<T>(..)`, `b.param::<T>(..)`, a stage's `-> T`, an in-place target), so a stage names them with no capture list entry. It refuses: `in_flight` outside 1 to 4 (the message says "from 1 to 4 frames"), a call with no `on(..)`, a `gpu_task!` inside a closure or a function of the block, a block-declared name of a type the macro cannot see used in a stage (list it as a scalar, or give the `let` a turbofish or an annotation), a host slice in a stage's list (upload it into an `input`), `on(..)` on a stage (the stage runs on the batch's device), and a `(u32, u32)` parameter read in a body (it sizes stages; read the two numbers from scalars).
Reached through `#[gpu_module]`, raised by `gpu_batch!` and by `gpu_task!` written inside one (the function-like macros that share the validator of `#[gpu_module]`).
An enum parameter (`b.param::<Mode>(Mode::Linear)`, with `#[derive(GpuEnum)]` on `Mode`) and a value `match` on it (`let v: u32 = match mode.get() { Mode::Linear => .., .. };`, the dialect's rule: a `match` is the initializer of a typed `let`) are accepted in a stage. How it works: the derive also defines a hidden `macro_rules!` named `__gust_enum_<Name>` and re-exports it as `<Name>` next to the enum (`pub(crate) use`), and `gpu_batch!` expands in two steps: step one collects the type names of the block's parameters that are not a builtin calls the type's own macro, which hands its definition back, and step two checks each type by the kind its derive says (an enum is a `GpuEnum`, a struct a `GpuStruct` with the fields of its definition) and lowers the stage with a private copy of each enum in the stage's module. A body writes the enum's own name, whatever path the parameter's type was written with (`b.param::<types::Tint>(..)` and `Tint::Warm` in the body). The parameter's type is a primitive (`u32`, `i32`, `f32`, `bool`), `(u32, u32)`, or an enum deriving `GpuEnum` written by its own name (brought in by a `use`) or by a path (`types::Tint`), and the enum is declared in the same crate as the batch (an enum of a library crate used by a batch of another crate gets rustc's "macro `Mode` is private"). A type alias (`type Gain = f32`), a generic type parameter and a path such as `std::primitive::u32` are not accepted: step one takes any other plain path for an enum, so the block gets rustc's "cannot find macro" for it (a generic parameter of the enclosing function adds rustc's E0401). The stage's copy is checked against the type the parameter names: the expansion holds, per enum path, a `const _` block that asserts `P::V as u32 == W` for every variant of the copy and matches every variant of `P` in a `const fn`, so a copy that differs from the type (a `type` alias, a glob import that brings another enum's macro, a hand-written `@enums` form) is a compile error at the parameter's type (fixture `tests/ui/batch-enum-copy-mismatch`). A struct's copy is checked the same way (D279): the expansion destructures the user's struct by every field of the copy, types each field as its name stands for, and asserts with `offset_of!` that the copy lists the fields in the struct's own order, so a copy that differs is a compile error at the input's type (fixture `tests/ui/batch-struct-copy-mismatch`). An atomic on a field of a struct element (`atomic_add(&mut rows[i].flags, 1u32)`) is `GUST-E0609` from the validator (the ruling said `GUST-E0122`; E0609 is the code that already names an atomic operand that is not a buffer element; fixture `tests/ui/batch-struct-atomic-field`). `@enums` is the form the derive's macro calls: internal and unstable, not for hand-written code. An enum is also an element (D275): step one collects the type of `b.input::<Mode>(..)`, a `Stage<Mode>` annotation and a stage's `-> Mode` as it does a parameter's (a type that is none of the element types the macro knows, such as `f32` or `Vec4`, is taken for an enum), one private copy and one decoder per name shared with the parameters, and a struct of the user's, with `#[derive(GpuStruct)]`, as `b.input::<Row>(..)` is taken the same way (D279: the stage declares the struct for the validator and the Slang, binds it as `StructuredBuffer<Row>`, and reads or writes it by field, `rows[i].life`, with no decoder, word or retype; the Rust side of the stage's module is `use` of the user's own type, reached through `super` from the module of the call, so the struct is declared at the module level of the call or imported there, and its fields are visible from that module; a struct with no derive is named in "`Row` is not a GPU enum or a GPU struct" with the derive to add, then rustc's "cannot find macro `Row`" (fixture `tests/ui/batch-struct-missing-derive`); a struct of a `#[gpu_module]` is no GPU struct either, but not refused by name: the module keeps its structs, and it is the derive's hidden macro that is missing from it, so the block gets rustc's resolution error E0433 for `kernels::Row!`, and the named error for the type as well (a deviation from "refused by name": the refusal is rustc's resolution error; fixture `tests/ui/batch-struct-module`, two errors), and a struct declared in another crate gets rustc's "macro `Row` is private", because the derive's hidden macro is private to its crate (fixture `tests/ui/batch-struct-other-crate`)), and a name that hands over no enum is this code ("an enum a block's derives handed over ... the type of a parameter or an element"). In the stage the buffer is `u32` words: a load `h[i]` or `h[(x, y)]` goes through the decoder, a word that is no variant reading as the last variant on the CPU twin and the GPU alike, and the result is stored as `e as u32`; a stage reading a stored enum and a store that derives from a bad word therefore store a valid word. An in-place target of enum elements (`gpu_task!(&mut phase, |i| { phase[i] = match phase[i] { .. }; })`, D275) loads through the same decoder and stores `e as u32` (the value is bound with its type first, as a result is); a compound assignment to it (`phase[i] += ..`) is GUST-E0122 (an enum has no arithmetic), and a 2-D index of a target is the rank error as for any target (fixture `tests/ui/batch-enum-in-place`; tests `examples/batch-basics/tests/enum_store.rs`). There is no `state` or `Slot` form yet in a batch, and a host slice `&[Mode]` is refused as every host slice of a batch is (a later release, s2g: upload it into an input). Still refused, each by name: an enum handle as the operand of a library op (GUST-E1009), an enum without a variant of word 0 (GUST-E1012), an enum as a struct field, array element or tuple (GUST-E0211, E0212, E0213), and `map`, `par_for!` and raw kernels (unchanged). Limits: a batch with two enums of the same name, or one enum written by two spellings (`Mode` and `crate::Mode`), is refused by this code ("`Mode` names two enums among the parameter types of one batch (or one enum by two paths): a stage declares each enum under its own name, so rename one of the enums, and write the other by one path"; fixture `tests/ui/batch-enum-same-name`); an enum named `ParForExtent` collides with the extent record of the stage's module (rename it); an enum declared inside a function body is untested (the derive's `pub(crate) use` may not resolve at block scope: declare the enum at module level); a block without a user type expands exactly as before. A parameter or element type with neither derive gets two errors (fixture `tests/ui/batch-enum-missing-derive`, `errors: 2`): the named one, "`Mode` is not a GPU enum or a GPU struct" with the label "add `#[derive(GpuEnum)]` to an enum, or `#[derive(GpuStruct)]` to a struct" (step one asks each type of the block for the hidden marker trait `__GpuElementKind`, which both derives implement), and rustc's "cannot find macro `Mode` in this scope" (step one calls the type's own name as a macro, which the derive writes). Since D279 the `GpuEnum` bound itself is checked in step two, once the derive's macro has handed the definition over and the kind of the type is known (a struct is a `GpuStruct`, not a `GpuEnum`), so its `on_unimplemented` hint ("add `#[derive(GpuEnum)]` to the enum") appears only for a type whose macro exists but whose type is no `GpuEnum` (a stand-in macro, a `type` alias of another type). A `use`-renamed enum (`use m::Mode as M`, then `b.param::<M>(..)`) is not supported: the stage's copy is `Mode`, and a block that carries enums and has a parameter naming none of them says so ("`M` is not the name of an enum the block's derives handed over (`Mode`): write the enum's own name .."; fixture `tests/ui/batch-enum-renamed`). Fixtures: `tests/ui/batch-enum-ok`, `tests/ui/batch-no-enum-ok` (a block with no user type, unchanged), `tests/ui/batch-enum-missing-derive`, `tests/ui/batch-enum-renamed`, `tests/ui/batch-enum-same-name`, `tests/ui/batch-enum-copy-mismatch`, `tests/ui/batch-enum-element-ok`; tests: `examples/batch-basics/tests/enum_param.rs`, `examples/batch-basics/tests/enum_element.rs`. The zero-word rule of GUST-E1012 is enforced by the macro only: a plain `gust::batch::build` of an enum without a variant of word 0 reads `Error::Invalid[E]num` from any unwritten buffer.
Rejected: `in_flight(5);`, `let x = make(); gpu_task!(n, |i| -> f32 { x })`, `gpu_task!(n, [a: &[f32]], |i| -> f32 { a[i] })` in a block, `gpu_task!(on(&d); n, |i| -> u32 { i })` in a block, and `b.param::<a::Mode>(..)` with `b.param::<b::Mode>(..)` in one block (two enums named `Mode`).
Fixture: `tests/ui/batch-form`, and `tests/ui/batch-enum-same-name` for the two enums.
Write instead: `in_flight(2);`, handles declared with `b.input::<T>(..)`, and the stage written in the block itself.
Decision: plan m14.s2, slice s2a2.

### GUST-E1006 body of a batch stage that is not in this release

A stage of a batch takes the body of a `gpu_task!` with the handles of the block as views, and refuses what a later slice adds: `.late()` (a read of a value that is still being written), and a view indexed with three indices.
A stage is recorded once, when the block runs, so one inside an `async` block or a loop (recorded never, or once per turn) is refused too.
Reached through `#[gpu_module]`, raised by `gpu_task!` written inside a `gpu_batch!` (the function-like macro that shares the validator of `#[gpu_module]`).
Rejected: `a.late()` and `a[(x, y, z)]` in a stage of a batch, and a `gpu_task!` inside `async { .. }`, `for`, `while` or `loop`.
Fixtures: `tests/ui/batch-body` (a view indexed with three indices) and `tests/ui/batch-scope` (a stage in a loop).
Write instead: `if` for a choice, one index or a pair for a view, and the value of the other stage after it has run.
Decision: plan m14.s2, slice s2a2.

### GUST-E1007 index of the wrong rank in a `gpu_task!`

A host slice, and the target of an in-place stage, are flat views of rank 1: `a[i]`. A tuple index (`a[(x, y)]`) is refused, because a view of rank 2 is a stage's result, which a later slice lets a stage read.
Reached through `#[gpu_module]`, raised by `gpu_task!` only (the function-like macro that shares the validator of `#[gpu_module]`).
Rejected: `a[(i, 0u32)]` and `data[(i, 0u32)]`.
Fixture: `tests/ui/task-index-rank`.
Write instead: index the slice with one value, computed from the invocation indices, with the width in the capture list (`[a: &[u32], w: u32]` and `a[y * w + x]`).
Decision: plan m14.s2, slice s2a1.

### GUST-E1008 read or write of an in-place target away from its own index

An in-place stage runs its invocations in no defined order and in parallel, so it may read or write its target only at the invocation's own index (`data[i]` with `i` the closure's parameter): an access to another element races with the write of another invocation. The closure's parameter cannot be bound again in the body (a `let`, a `for` pattern, a closure parameter or a `match` arm named `i`), because the new `i` would hide a shifted index behind the name. A view (the target or a capture slice) cannot be bound to another name either (`let d = data;`, or a `match` or `if let` on it), because an index of the alias would reach the target where the check cannot see it.
Reached through `#[gpu_module]`, raised by `gpu_task!` only (the function-like macro that shares the validator of `#[gpu_module]`).
Rejected: `data[i] = data[i + 1u32];`, `data[i + 1u32] = 1.0;`, `data[i] = data[0u32];`, `let i = i + 1u32; data[i] = 0.0;`, `for i in 0..4u32 { data[i] = 0.0; }` and `let d = data; d[i + 1u32] = 0.0;`.
Fixture: `tests/ui/task-in-place-read`.
Write instead: read the neighbour from a copy passed as a host-slice capture (`prev: &[T]`), or use two stages; give a new value a name other than the closure's parameter.
Decision: plan m14.s2, slice s2a1.

### GUST-E1009 library op of a `gpu_batch!` that is not the whole init of a `let` with its names

The library ops `gust::sum`, `sum_wrapping`, `min`, `max`, `reduce`, `count`, `scan`, `scan_exclusive` and `compact` are written in a build block as the whole init of a `let`, and each output is a handle named by that `let`: `let total = gust::sum(&blocks);`, and for `compact` a tuple of two plain names, indices then count: `let (idx, n) = gust::compact(&flags);`. The macro refuses an op that is anything else: a statement, an operand of another expression, the block's tail, a `let` with `_`, `mut`, `ref` or any pattern other than the name (or, for `compact`, the two names), a tuple pattern on an op that gives one handle, the wrong number of arguments (`reduce` takes the operand and the operation: `gust::reduce(&values, Op::Max)`), and an op inside a closure, a function, an `async` block or a loop (the block records each op once, when it runs).
Reached through `#[gpu_module]`, raised by `gpu_batch!` only (the function-like macro that shares the validator of `#[gpu_module]`).
Rejected: `let indices = gust::compact(&flags);`, `let (a, b) = gust::sum(&s);`, `gust::sum(&s);`, `let t = gust::sum(&s) + 1;`, `let _ = gust::count(&flags);` and `for _ in 0..2 { let t = gust::sum(&s); }`.
Fixture: `tests/ui/batch-op-form`.
Write instead: bind the op to a name in the build block and use the name in a later stage (`gust::gpu_task!(.., |i| -> f32 { total[0u32] * x[i] })`), or in the block's tail.
Decision: D262, plan m14.s2, slice s2f2c.

### GUST-E1010 library op of a `gpu_batch!` in a crate without `gust-algo`

The ops of a batch are implemented by the `gust-algo` crate, and the code the macro writes names it (`::gust_algo::batch::..`). The macro reads the expanding crate's `Cargo.toml` (as it does for `[package.metadata.gust]`) and refuses an op when `[dependencies]`, `[dev-dependencies]` or the same tables under `[target.*]` list no dependency named `gust-algo` (a renamed one, `algo = { package = "gust-algo" }`, does not count: the emitted path is `::gust_algo`, so it would fail in rustc anyway). With `crate(<path>);` in the call, or a manifest the macro cannot read, there is no check and rustc reports the missing crate.
The kernels of the ops are compiled at run time (gust-algo ships no precompiled artifacts), so a batch with an op builds only with `gust-wgpu`'s `slang-runtime` feature (the native profile); on the `web` profile (wasm32, where gust-algo compiles but has no run-time compiler) the build block returns the "run-time compile unavailable" error.
Reached through `#[gpu_module]`, raised by `gpu_batch!` only (the function-like macro that shares the validator of `#[gpu_module]`).
Rejected: `let total = gust::sum(&values);` in a crate that depends on `gust` alone.
Fixture: `tests/ui/batch-op-crate`.
Write instead: add `gust-algo` (with its `slang-runtime` feature) to the crate's dependencies.
Decision: D262, plan m14.s2, slice s2f2c.

### GUST-E1011 `#[derive(GpuEnum)]` on something that is not a GPU enum of the contract

`#[derive(GpuEnum)]` (re-exported as `gust::GpuEnum`, next to the trait of the same name) implements `gust::GpuEnum` (`from_word`, `to_word`) and a validating `TryFrom<u32>` for a free-standing enum, so that a stage of a batch can hold the enum as one `u32` word. A derive cannot change the enum, so it checks the shape as written and refuses, each refusal once, at its own token and in source order: a variant with data (`A(u32)`, `A { x: u32 }`); no `#[repr(u32)]` (reported at the enum's name: the derive does not add it) or any other representation (`#[repr(i32)]`, `#[repr(u8)]`, `#[repr(C)]`, `#[repr(u32, C)]`, at the attribute); a discriminant that is not an integer literal with no suffix or `u32` (`A = 1 + 2`, `A = BASE`, `A = -1`, `A = 4294967296`), where a variant with no discriminant is fine and counts up from the one before, as in Rust; generics or a `where` clause; no variant at all; and the derive on a struct or union. This is the shape of D157 (GUST-E0122) with one difference: the representation is `u32` and written, because nothing rewrites the enum. The derive does not refuse what the module validator does: a reserved type name, a variant attribute other than documentation and lints (for example `#[default]`), and reserved name prefixes; those are refused when the enum is used in a `#[gpu_module]`. A batch stage's copy carries the name, `#[repr(u32)]` and the variants with their words only, so a variant attribute such as `#[default]` is dropped there, not refused; a reserved type name or prefix is still refused by the stage's copy, once for each stage that uses the enum. The enum must also derive `Clone`, `Copy` and `PartialEq` itself: the derive list that names `GpuEnum` is not visible to the derive, so the supertraits of `GpuEnum` (`Copy + PartialEq`) enforce them as rustc's own error at the enum. A `cfg` on a variant is applied by rustc before the derive runs, so it is not checked. Duplicate discriminants are rustc's E0081 and an implicit one past `u32::MAX` is its E0370.
The conversions are a `match` over the discriminants, never a `transmute` or an `as` from a word, so a word that is no variant is `None` from `from_word` and `Err(gust::EnumWordError)` (it carries the word) from `try_from`. A hand-written `TryFrom<u32>` or `From<u32>` for the enum conflicts with the derived one (E0119). A type that is not a `GpuEnum` where one is needed gets the `on_unimplemented` text of the trait, "add `#[derive(GpuEnum)]`".
Unreachable through `#[gpu_module]`: raised only by `#[derive(GpuEnum)]`, which checks an enum of its own and never reaches the validator of a module.
Rejected: `enum E { A(u32) }`, an enum with no `#[repr(u32)]`, `#[repr(i32)] enum E { A }`, `A = 1 + 2`, `enum E<T> { A }`.
Fixture: `tests/ui/gpu-enum-data-variant`, `tests/ui/gpu-enum-repr-missing`, `tests/ui/gpu-enum-repr-other`, `tests/ui/gpu-enum-discriminant` and `tests/ui/gpu-enum-generic` (code: none); the control that compiles is `tests/ui/gpu-enum-ok`.
Write instead: the enum in the shape above (`#[derive(Clone, Copy, PartialEq, GpuEnum)] #[repr(u32)] enum Mode { Linear = 0, Curve = 1 }`).
Decision: D157, plan m14.s2, slice s2e2a.

### GUST-E1012 an enum stored as the element of a batch has no variant whose word is 0

A buffer starts as zeros and a resize makes zeroed buffers, so an enum stored as the element of an input (`b.input::<Mode>(..)`) or of a stage's result (`|i| -> Mode { .. }`), or read by a stage as a view, needs a variant whose word is 0 (`Linear = 0`): otherwise safe code could hold a buffer in which every word is no variant. The error is raised at the element type's token. An enum that is only a parameter (`b.param::<Mode>(..)`) is not affected, because a parameter's word is always a variant's.
Reached through `#[gpu_module]`, raised by `gpu_batch!` and by `gpu_task!` written inside one (the function-like macros that share the validator of `#[gpu_module]`).
Rejected: `b.input::<Shade>(n)` and `|i| -> Shade { .. }` for `enum Shade { Dim = 2, Lit = 5 }`.
Fixture: `tests/ui/batch-enum-no-zero`.
Write instead: a variant with the word 0 (`Dim = 0`), or a parameter if the enum is never stored.
Decision: D275, plan m14.s2, slice s2e2c.

### GUST-E1013 `count(..)` outside a stage of a `gpu_batch!`, or given twice

A counted stage (D278) names the handle that holds its row count with the clause `count(n);` in front of its extent: `gpu_task!(count(n); capacity, |i| -> T { .. })` or `gpu_task!(count(n); &mut target, |i| { .. })`. The clause belongs to a stage of a `gpu_batch!`: a `gpu_task!` that runs alone has its own extent, and a `par_for!` has its loop's, so a body that wants fewer rows guards on its own data. The clause is also refused when it is given twice or does not take exactly one name.
Reached through `#[gpu_module]`, raised by `gpu_task!` and `par_for!` (the function-like macros that share the validator of `#[gpu_module]`), at the clause's name.
Rejected: `gpu_task!(count(n); 4u32, [n: &[u32]], |i| -> u32 { .. })` outside a batch, `par_for!(count(n); i in 0..4u32, ..)`, `count(n); count(m);`.
Fixture: `tests/ui/batch-count-outside`.
Write instead: the stage inside a `gpu_batch!` block, with `n` a handle of the block.
Decision: D278, plan m14.s2, slice s2i.

### GUST-E1014 body of a counted stage that this release does not have

A counted stage is 1-D and its workgroup is along x: the rows are the linear index `gid.y * (65535 * workgroup) + gid.x` over the two-dimensional grid of groups the runtime launches, so a counted `|x, y|` body (a 2-D stage with a host width) and a `workgroup_size(a, b, c)` with `b` or `c` other than 1 are a later release. There is no spelling of a counted library op (`gust::sum`, `scan`, `compact`: an op keeps its own count rule), and a user-filled args handle stays in the raw tier (`StagedGraph::run_indirect`); neither has a form to refuse; nor has a `pixel` batch stage, which has no spelling in `gpu_task!`.
Reached through `#[gpu_module]`, raised by `gpu_task!` inside a `gpu_batch!`, at the clause's name.
Rejected: `gpu_task!(count(n); &size, |x, y| -> u32 { .. })`, `gpu_task!(count(n); workgroup_size(8, 8, 1); ..)`.
Fixture: `tests/ui/batch-count-2d`.
Write instead: a 1-D counted stage over a flat buffer (index a 2-D layout by hand with a width parameter).
Decision: D278, plan m14.s2, slice s2i.

### GUST-E1015 count of a stage that is not a handle of `u32`s of the block

The count `n` of `count(n);` is a handle of the same block that holds `u32`s and that the stage only reads: a stage result, an input, the count handle of `gust::compact` or `gust::count`, or an in-place counter that another stage updates. One element is checked when the stage is recorded (`Error::NotCount` otherwise), and a handle of another batch is not a name of the block (no capture list names a count), so it is refused here too. A `Param`, a host value, a handle of another element type and the stage's own in-place target are refused at the name. A count above the capacity is clamped, not an error (SEMANTICS.md).
Reached through `#[gpu_module]`, raised by `gpu_task!` inside a `gpu_batch!`, at the name.
Rejected: `count(limit)` with `limit` a `Param<u32>`, `count(weights)` with `weights` a `Stage<f32>`, `gpu_task!(count(t); &mut t, ..)`.
Fixture: `tests/ui/batch-count-handle`, `tests/ui/batch-count-foreign` (a handle of another batch).
Write instead: write the count into a one-element `u32` handle (`b.input::<u32>(1u32)`, or a stage that writes it) and name that handle.
Decision: D278, plan m14.s2, slice s2i.

### GUST-E1020 `#[derive(GpuStruct)]` on something that is not a GPU struct of the contract

`#[derive(GpuStruct)]` (re-exported as `gust::GpuStruct`, next to the trait of the same name) implements the sealed marker `gust::GpuStruct` and `gust::GpuPod` (with the very impl and `const` assertions that `#[gpu_module]` writes for its own structs: a field sits at the sum of the sizes before it and the size is the sum of all, so no padding can hide), checks that each field type is the canonical type its name stands for (`type UVec2 = IVec2;` is rustc's E0308 at the field, fixture `tests/ui/gpu-struct-alias`; an alias of another size also fails the size assertions), all for a free-standing struct, so that a batch can hold it as a row. A derive cannot change the struct, so it checks the shape as written and refuses, each refusal once, at its own token and in source order: no `#[repr(C)]` (reported at the struct's name: the derive does not add it) or any other representation (`#[repr(C, align(16))]`, `#[repr(transparent)]`, `#[repr(u32)]`, at the attribute); generics or a `where` clause; a tuple or unit struct; a struct with no field; a size over 4 GiB; and the derive on an enum or a union. A field that is refused is GUST-E1021, GUST-E0204 or GUST-E0212, and a layout with a gap is GUST-E0208. The struct must also derive `Clone` and `Copy` itself: the derive list that names `GpuStruct` is not visible to the derive, so the supertraits of `GpuPod` enforce them as rustc's own error at the struct. The impl is `unsafe`, as the one `#[gpu_module]` writes; measured: a crate with `#![forbid(unsafe_code)]` still compiles the derive (fixture `tests/ui/gpu-struct-forbid-unsafe`, `cargo check`). The derive also writes a hidden `macro_rules!` named `__gust_struct_<Name>`, re-exported as `<Name>` next to the struct, which hands the struct's name and fields to a batch stage by the protocol of `#[derive(GpuEnum)]`; it carries no `#[repr]` and no derive, because the module that receives it adds its own and refuses a hand-written one (GUST-E0106, GUST-E0107). Same crate only.
Unreachable through `#[gpu_module]`: raised only by `#[derive(GpuStruct)]`, which checks a struct of its own and never reaches the validator of a module.
Rejected: a struct with no `#[repr(C)]`, `#[repr(C, align(16))] struct Row { a: f32 }`, `struct Row<T> { a: f32 }`, `struct Row(f32);`, `struct Row {}`.
Fixture: `tests/ui/gpu-struct-repr-missing` and `tests/ui/gpu-struct-generic` (code: none); the control that compiles is `tests/ui/gpu-struct-ok`.
Write instead: the struct in the shape above (`#[derive(Clone, Copy, GpuStruct)] #[repr(C)] struct Row { pos: Vec2, life: f32, flags: u32 }`).
Decision: D279, plan m14.s2, slice s2s (part a).

### GUST-E1021 a field of a `#[derive(GpuStruct)]` struct is not a scalar, vector or matrix

A field of a GPU struct is `f32`, `u32`, `i32`, a vector (`Vec2`, `Vec4`, `IVec2`, `IVec4`, `UVec2`, `UVec4`) or a matrix (`Mat2`, `Mat4`), written by its bare name. The derive sees only names, so any other type is refused at the field's type, whatever it names: an array (`[f32; 4]`), another struct, an enum (a stored enum word could be no variant), a `bool` or any other primitive (`usize`, `f64`, `u8`; a flag is a bit of a `u32`), a Slang spelling (`float`), a path or a generic type (`gust::prelude::Vec2`, `Option<u32>`), a reference, a pointer and `()`. Nested structs and arrays are not supported yet; an enum field is not either, and a `u32` field is the stand-in. Two shapes have codes a module gives them, so one mistake has one code on either route: a bare `Vec3`, `UVec3` or `Mat3` is GUST-E0204 and a non-empty tuple is GUST-E0212. A gap or a tail that the fields leave is GUST-E0208 (reported only when every field has a type of the list); its message gives the number of 4-byte fields to add and names the field they go after, for example `_pad0`.
Unreachable through `#[gpu_module]`: raised only by `#[derive(GpuStruct)]`, which checks a struct of its own and never reaches the validator of a module.
Rejected: `b: [f32; 4]`, `b: Inner` (a struct), `b: Mode` (an enum), `b: bool`, `b: gust::prelude::Vec2`.
Fixture: `tests/ui/gpu-struct-array-field`, `tests/ui/gpu-struct-nested` and `tests/ui/gpu-struct-enum-field` (code: none), with `tests/ui/gpu-struct-vec3` (GUST-E0204), `tests/ui/gpu-struct-tuple-field` (GUST-E0212) and `tests/ui/gpu-struct-padding` (GUST-E0208) for the shared codes.
Write instead: scalar, vector and matrix fields, with a `u32` for a flag or an index, and explicit pad fields where the layout has a gap.
Decision: D279, plan m14.s2, slice s2s (part a).

### GUST-E1022 a struct as the operand of a library op

A library op of a `gpu_batch!` (`sum`, `min`, `max`, `reduce`, `count`, `scan`, `compact`) reads a buffer of numbers. A handle whose elements are a `#[derive(GpuStruct)]` struct is refused at the operand: an op over rows is not in this release, and `compact` takes `u32` flags, not rows.
Reached through `#[gpu_module]`, raised by `gpu_batch!` at the operand.
Rejected: `let total = gust::sum(&rows);` and `let (idx, n) = gust::compact(&rows);` with `rows` a handle of `Row`.
Fixtures: `tests/ui/batch-struct-op-operand`, `tests/ui/batch-struct-compact-operand`.
Write instead: a stage that reads a field of each row into a number buffer (`gpu_task!(n, |i| -> f32 { rows[i].mass })` over `rows: Stage<Row>`, as the tests write it), and the op over that buffer. To compact rows, build `u32` flags in a stage, compact the flags, and gather the rows in a counted stage (`gpu_task!(count(n); CAP, |i| -> Row { rows[idx[i]] })`).
Decision: D279, plan m14.s2, slice s2s (part b).

### GUST-E1023 a struct as the type of a `Param`

A `Param<T>` holds a scalar (`u32`, `i32`, `f32`, `bool`) or a `#[derive(GpuEnum)]` enum, one value per frame. A struct is the element of a handle (`b.input::<Row>(n)`), which a stage reads and writes by field; a struct parameter is refused at the type.
Reached through `#[gpu_module]`, raised by `gpu_task!` inside a `gpu_batch!`, at the type.
Rejected: `let p = b.param::<Row>(Row { .. });` (a `Param<Row>` capture is the same refusal).
Fixture: none (a unit test of the macro reaches it, `a_struct_is_no_parameter`; the form is rare).
Write instead: one `Param` per scalar the body reads, or a one-element handle of `Row` that a stage reads at index 0.
Decision: D279, plan m14.s2, slice s2s (part b).

### GUST-E1024 a scatter clause that is not one of its forms

A scatter stage is `gpu_task!(count(n); CAP, scatter(&mut a, &mut b), |i| { a[place] = value; })` inside a `gpu_batch!`: one dimension, no result type (the value is `()`), and a list of `&mut name` entries that each name a handle of the block. The code is raised for a `scatter(..)` clause outside a batch, on a 2-D stage or a stage with `-> T`, on an in-place stage (`&mut target` as the shape), with an empty list, an entry that is not `&mut name` of a handle, a name twice, a target that is also the stage's count, for a declared target that no path of the body stores into, and for a `ScatterMut` parameter on a kernel of a user's `#[gpu_module]` (the type is the target of a stage's kernel, which the batch writes itself).
Reached through `#[gpu_module]`, raised by `gpu_task!` (and by `gpu_batch!` for an entry that is no handle), and by `#[gpu_module]` itself for a `ScatterMut` parameter on a kernel of a module.
Rejected: a scatter stage outside a batch, `|x, y| { .. }` with a scatter clause, a body that never stores into one of its targets, `mut out: ScatterMut<u32>` on a kernel of a module.
Fixtures: `tests/ui/batch-scatter-outside`, `tests/ui/batch-scatter-two-d`, `tests/ui/batch-scatter-unstored`, `tests/ui/batch-scatter-module`, with `tests/ui/batch-scatter-ok` as the control that compiles.
Write instead: name only the handles the body writes, keep the stage one-dimensional, and give a target that is written on one path only a store on that path.
Decision: slice m14.s2sc.

### GUST-E1025 a store to a scatter target that is not one place store

A store to a scatter target is `target[place] = value;`, where `place` is any `u32` expression and the store is a statement that runs at most once on every path of the body. A field store (`out[p].life = ..`), a compound store (`out[p] += ..`), a tuple index, `&mut out`, an atomic on a target (an `atomic(..)` clause takes those, GUST-E1026), a second store on one path, and a store inside a loop, a closure or a nested expression are refused at the store. A path may store any subset of its targets, or none; a read of a target is the existing GUST-E1008. A branch that diverges (`if c { out[a] = x; return; } out[b] = y;`) is not modelled, so that body is refused as two stores on one path; store in an `else` instead.
Reached through `#[gpu_module]`, raised by `gpu_task!` inside a `gpu_batch!`.
Rejected: `out[dst[i]].flags = 1u32;`, `out[dst[i]] += 1u32;`, two stores to `out` in one block, `for k in 0..2u32 { out[k] = v; }`.
Fixtures: `tests/ui/batch-scatter-field`, `tests/ui/batch-scatter-atomic`, `tests/ui/batch-scatter-loop`, `tests/ui/batch-scatter-two-stores` (and `tests/ui/batch-scatter-read` for GUST-E1008).
Write instead: build the whole value first (`let mut row = rows[i]; row.life = ..;`) and store it once; use a library op for an accumulation. On the CPU twin, a place written twice in one run of the stage panics naming the stage, the target and the slot; on the GPU the winner of such a race is unspecified.
Decision: slice m14.s2sc.

### GUST-E1026 an atomic clause that is not one of its forms

An atomic stage is `gpu_task!(count(n); CAP, atomic(&mut counts, &mut sums), |i| { atomic_add(&mut counts[key[i]], 1u32); })` inside a `gpu_batch!`: one dimension over the source rows, no result type (the value is `()`), and a list of `&mut name` entries that each name a handle of the block holding `u32` or `i32`. The extent and the optional `count(n)` are those of the rows, not of a target. The code is raised for an `atomic(..)` clause outside a batch, on a 2-D stage or a stage with `-> T`, on an in-place stage (`&mut target` as the shape), together with `scatter(..)` in one stage, with an empty list, an entry that is not `&mut name` of a handle, a name twice, a target that is also the stage's count, a target whose element is not `u32` or `i32`, and for a declared target that no atomic call of the body touches.
Reached through `#[gpu_module]`, raised by `gpu_task!` (and by `gpu_batch!` for an entry that is no handle).
Rejected: an atomic stage outside a batch, `|x, y| { .. }` with an atomic clause, `atomic(..)` and `scatter(..)` in one stage, a target of `f32`, a declared target the body never touches.
Fixtures: `tests/ui/batch-atomic-outside`, `tests/ui/batch-atomic-two-d`, `tests/ui/batch-atomic-with-scatter`, `tests/ui/batch-atomic-unused`, `tests/ui/batch-atomic-element`, with `tests/ui/batch-atomic-ok` as the control that compiles.
Write instead: keep the stage one-dimensional, name only the `u32` or `i32` handles the body updates, and put a scatter and an atomic accumulation in two stages. A target persists from frame to frame like any buffer: clear it with an in-place stage before the atomic stage.
Decision: slice m14.s2sa.

### GUST-E1027 a use of an atomic target other than one of the three atomic calls

An atomic target is touched only by `atomic_add` (a `u32` or `i32` target), `atomic_min` and `atomic_max` (a `u32` target), written `atomic_add(&mut target[place], value)` with `place` any `u32` expression, as a statement or as the initializer of a `let`, any number of times on any path and in loops. A plain store, a compound store, a field store, `&mut target` outside an atomic call, `atomic_exchange`, `atomic_compare_exchange`, and `atomic_min` or `atomic_max` on an `i32` target are refused. A read of a target is the existing GUST-E1008. The commuting operations keep the whole target equal on the GPU and the CPU twin when each cell receives one kind of operation and nothing steers an atomic by a bound old value; the two that return a value by a race stay in a `#[gpu_module]` kernel.
Reached through `#[gpu_module]`, raised by `gpu_task!` inside a `gpu_batch!`.
Rejected: `counts[key[i]] = 1u32;`, `counts[key[i]] += 1u32;`, `atomic_exchange(&mut counts[key[i]], 1u32);`, `atomic_add(&mut counts, 1u32);`, `atomic_max(&mut balance[key[i]], 1i32);`.
Fixtures: `tests/ui/batch-atomic-store`, `tests/ui/batch-atomic-compound`, `tests/ui/batch-atomic-exchange` (and `tests/ui/batch-atomic-read` for GUST-E1008).
Write instead: accumulate with `atomic_add`, `atomic_min` or `atomic_max`; read the counts in a later stage; do an exchange or a compare-exchange in a `#[gpu_module]` kernel.
Decision: slice m14.s2sa.

### GUST-E1028 a deferred target or its writer clause that is not one of its forms

A deferred target is declared with `b.deferred::<T, LastWriter>(n)` and written by a stage with the clause `deferred(&mut name)`: `gpu_task!(count(n); ROWS, deferred(&mut owner), |i| { owner[place] = value; })` inside a `gpu_batch!`, one dimension over the source rows, no result type (the value is `()`), and one target per writer. `T` is `u32`, `i32`, `f32`, an enum of the batch (its words are stored and merged; it needs a variant of word 0, GUST-E1012) or a struct of the batch. The code is raised for a `deferred(..)` clause outside a batch, on a 2-D stage, an in-place stage or a stage with `-> T`, with an empty list, an entry that is not `&mut name` of a handle, more than one target, a name that is no handle declared with `b.deferred`, any other element type, and for a 2-D `b.deferred`. It is also raised for `scatter(..)`, `atomic(..)` or an in-place stage on a handle declared with `b.deferred`: a deferred target is written by a deferred writer only, because the stage that merges its places is the one GUST places for that writer.
Reached through `#[gpu_module]`, raised by `gpu_task!` and `gpu_batch!` inside a `gpu_batch!`.
Rejected: `deferred(&mut a, &mut b)`, `scatter(&mut owner)` or `atomic(&mut owner)` on a handle made by `b.deferred`, `deferred(&mut plain)` on a `b.input`, a deferred target of an element type that is neither a number, an enum nor a struct of the batch (`b.deferred::<bool, LastWriter>(n)`), `b.deferred::<u32, LastWriter>((w, h))`.
Fixtures: `tests/ui/batch-defer-form` (two targets in one clause), `tests/ui/batch-scatter-on-deferred` and `tests/ui/batch-atomic-on-deferred`, with `tests/ui/batch-defer-ok` as the control that compiles.
Write instead: one writer stage per deferred target, and `b.input` for a handle that is written by `scatter`, `atomic` or in place. Under `limits = "portable"` a writer binds one storage buffer more than the scatter stage it replaces (its row values and its bins), so a writer that reads many handles is the first to meet the floor of 8.
Decision: D298, slice m14.defer1a.

### GUST-E1029 a use of a deferred target in its writer that the writer does not allow

The body of a deferred writer stores into its target as `target[place] = value;`, a whole element, `place` any `u32` expression, at most once on every path, and never reads the target (a read could see a place another row has stored on the GPU, and the merge has not run yet). A read of the target, a field store (`owner[p].kind = ..`), a compound store (`owner[p] += ..`), a tuple index, `&mut owner`, a second store on one path and a store inside a loop, a closure or a nested expression are refused at the use. A path may store or not.
Reached through `#[gpu_module]`, raised by `gpu_task!` inside a `gpu_batch!`.
Rejected: `let x = owner[i]; owner[cell[i]] = x;`, `owner[cell[i]] = a; owner[cell[i]] = b;`, `owner[cell[i]].life = 1.0;`, `for k in 0..2u32 { owner[k] = v; }`.
Fixtures: `tests/ui/batch-defer-use` (a read of the target) and `tests/ui/batch-defer-store-twice`.
Write instead: build the whole value first (`let mut row = rows[i]; row.life = ..;`), store it once, and read the target in another stage, which sees it merged.
Decision: D298, slice m14.defer1a.
