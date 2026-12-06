use core::fmt;

use crate::capability::Capability;
use crate::target::Target;

/// Marker implemented by the zero-sized host handle generated for each kernel.
///
/// The handle is the type that carries the kernel's name inside its `#[gpu_module]` module, so generic code can take a
/// kernel by type:
///
/// ```
/// use gust::{Kernel, gpu_module};
///
/// #[gpu_module]
/// mod ops {
///     #[kernel(workgroup_size(64, 1, 1))]
///     pub fn double(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<float>) {
///         let i = id.x;
///         if i < out.len() {
///             out[i] = out[i] * 2.0;
///         }
///     }
/// }
///
/// fn workgroup_size_of<K: Kernel>() -> [u32; 3] {
///     K::DESCRIPTOR.workgroup_size
/// }
///
/// assert_eq!(workgroup_size_of::<ops::double>(), [64, 1, 1]);
/// assert_eq!(ops::double::DESCRIPTOR, <ops::double as Kernel>::DESCRIPTOR);
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a GUST kernel handle",
    label = "pass the zero-sized handle that `#[gpu_module]` generates for a `#[kernel]` function; it implements `Kernel`"
)]
pub trait Kernel {
    /// The descriptor of the kernel this handle stands for.
    const DESCRIPTOR: KernelDescriptor;
}

/// A `#[gpu_module]` module as the macro describes it: its name and its kernels.
///
/// ```
/// use gust::{KernelDescriptor, ModuleDescriptor};
///
/// const RUN: KernelDescriptor = KernelDescriptor::new("demo", "run", "gpu_demo_run", [64, 1, 1], &[], "// slang");
/// const DEMO: ModuleDescriptor = ModuleDescriptor::new("demo", &[RUN]);
/// assert_eq!(DEMO.name, "demo");
/// assert_eq!(DEMO.kernels[0].name, "run");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ModuleDescriptor {
    /// The module's name.
    pub name: &'static str,
    /// The module's kernels.
    pub kernels: &'static [KernelDescriptor],
}

impl ModuleDescriptor {
    /// The descriptor of a module called `name` with `kernels`. The `#[gpu_module]` macro calls this for
    /// `MODULE_DESCRIPTOR`; the struct is `#[non_exhaustive]` (0.2.0), so a literal is no longer possible outside this
    /// crate: `ModuleDescriptor { name, kernels }` becomes `ModuleDescriptor::new(name, kernels)`.
    pub const fn new(name: &'static str, kernels: &'static [KernelDescriptor]) -> Self {
        Self { name, kernels }
    }
}

/// Everything the host knows about one kernel: where it lives, its Slang source, its workgroup size, its parameters,
/// its shape, its capabilities, its target and its precompiled artifacts. The `#[gpu_module]` macro builds one per
/// `#[kernel]` function.
///
/// API change (0.2.0, M8): the struct is `#[non_exhaustive]`, so a later field is not a breaking change again, and a
/// literal is no longer possible outside this crate. Build one with [`KernelDescriptor::new`] and the `with_*`
/// setters, each a `const fn`, so a descriptor can still be a `const`. The fields [`variant`](Self::variant),
/// [`requires`](Self::requires) and [`target`](Self::target) are new. Struct-update syntax
/// (`KernelDescriptor { shape, ..BASE }`) becomes `BASE.with_shape(shape)`.
///
/// ```
/// use gust::{KernelDescriptor, Shape};
///
/// const BASE: KernelDescriptor = KernelDescriptor::new("demo", "run", "gpu_demo_run", [64, 1, 1], &[], "// slang");
/// const PIXEL: KernelDescriptor = BASE.with_shape(Shape::Pixel).with_name("shade");
/// assert_eq!((BASE.module, BASE.name, BASE.workgroup_size), ("demo", "run", [64, 1, 1]));
/// assert_eq!(BASE.shape, Shape::Grid);
/// assert_eq!((PIXEL.shape, PIXEL.name), (Shape::Pixel, "shade"));
/// assert_eq!(BASE.qualified_name().to_string(), "demo::run");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct KernelDescriptor {
    /// The name of the `#[gpu_module]` module that holds the kernel.
    pub module: &'static str,
    /// The kernel function's name.
    pub name: &'static str,
    /// Prefixed entry point used in generated Slang and target binaries.
    pub entry_point: &'static str,
    /// How the kernel's invocations are laid out, and so which Slang stage its entry point has (D63, D89). Every
    /// kernel the macro emits today is [`Shape::Grid`].
    ///
    /// The derived `PartialEq`/`Eq` compare it. It is not part of the content key: the stage is already in the Slang
    /// text (D45), so one body under two shapes has two keys. [`KernelDescriptor::new`] sets [`Shape::Grid`];
    /// [`with_shape`](KernelDescriptor::with_shape) changes it.
    pub shape: Shape,
    /// Every shape the kernel can take, judged by the macro's conservative syntactic rules (decision D63, slice
    /// mx.c). `Shape::Grid` is always in it; `Shape::Pixel` is when nothing in the kernel rules a pixel out. It is
    /// information only: nothing reads it at run time, and it is not part of the content key. A descriptor rebuilt
    /// from an export record (`cargo-gust`) carries only the shape it was built as. The derived `PartialEq`/`Eq`
    /// compare it. [`KernelDescriptor::new`] sets `&[Shape::Grid]`.
    pub compatible_shapes: &'static [Shape],
    /// The workgroup size `[x, y, z]`.
    pub workgroup_size: [u32; 3],
    /// The kernel's parameters, in declaration order.
    pub parameters: &'static [ParameterDescriptor],
    /// Slang source emitted directly from the annotated Rust syntax tree.
    /// Backends compile this source to their preferred target on demand.
    pub slang_source: &'static str,
    /// Where the kernel's Rust source lives and which Slang lines came from
    /// which Rust line. Diagnostic metadata only: it never affects the emitted
    /// Slang, the pipeline cache identity or the runtime ABI. The derived `PartialEq`/`Eq` compare it too, so two
    /// descriptors that differ only in source metadata are not equal. [`KernelDescriptor::new`] sets
    /// [`SourceOrigin::UNKNOWN`].
    pub source: SourceOrigin,
    /// Precompiled artifacts of this kernel. Each is checked against the descriptor by
    /// [`verify_artifact`](crate::artifact::verify_artifact); the backend that uses them
    /// calls it before use (`gust-compute-wgpu`, slice m4.e1). The macro embeds the pair `gust-artifacts/<key>.wgsl`
    /// and `<key>.wgsl.reflection.json` of the kernel crate when both exist, and emits an empty slice otherwise.
    /// The derived `PartialEq`/`Eq` compare it. [`KernelDescriptor::new`] sets an empty slice.
    pub artifacts: &'static [crate::artifact::Artifact],
    /// The name of the variant whose body this descriptor describes, or `""` for the kernel's portable body (M8,
    /// D23). It is not part of the content key: different bodies have different Slang text and so different keys.
    pub variant: &'static str,
    /// The capabilities the selected body needs (M8, D23): empty for the portable body. A device that lacks one of
    /// them cannot run the kernel. The derived `PartialEq`/`Eq` compare it.
    pub requires: &'static [Capability],
    /// The target this kernel is built for in this build (M8, D65, D137): [`Target::Cpu`] for a kernel of a module
    /// routed to the CPU and for every kernel under `GUST_PROFILE=cpu`, else [`Target::Gpu`]. A GPU device refuses a
    /// kernel whose target is [`Target::Cpu`] (m8.w1).
    pub target: Target,
    /// The split variant of this kernel (m11.g4a), or `None`. A variant is an ordinary descriptor of the same kernel
    /// whose Slang has one more uniform, the launch base, at the first binding after the kernel's own: the shader adds
    /// its `x`, `y` and `z` to the dispatch-thread id before anything reads it. A host that has to cut one launch into
    /// several dispatches (a launch past the device's per-dimension workgroup limit) runs the variant, once per piece,
    /// with the id of the piece's first invocation in that uniform; a launch that needs no cut runs this descriptor
    /// as it always did. The variant's `parameters` are this descriptor's and then the hidden uniform
    /// (`__gust_launch_base`, 16 bytes, four `u32`: `x`, `y`, `z` and padding), its `artifacts` are its own
    /// precompiled ones, if the build embedded any (otherwise a backend compiles it at run time; with neither, a launch
    /// that needs the cut is refused with `DeviceLimit`) and its own `split` is `None`.
    ///
    /// `Some` for the selected body of a `grid` kernel built for the GPU, `None` for a `pixel` kernel, for a kernel
    /// built for the CPU, and for every descriptor built by hand ([`KernelDescriptor::new`]). A host runs a `split`
    /// only when it has the macro's shape (the kernel's parameters and the one hidden uniform; `gust-wgpu` checks this
    /// before it trusts it), so a hand-set one is ignored, not run. It is not part of the
    /// content key of this descriptor: the variant has a key of its own, from its own text. The derived
    /// `PartialEq`/`Eq` compare it.
    pub split: Option<&'static KernelDescriptor>,
    /// The debug facts of this kernel (m14.g3a1, D240), or `None`. `Some` only for a kernel built with `GUST_DEBUG=1`
    /// whose body has a `gpu_assert!`: its `parameters` then end with one hidden storage parameter, `__gust_debug`
    /// (the binding in [`DebugInfo::binding`](crate::debug::DebugInfo::binding)), which a typed call does not bind
    /// (it is not one of the call's `N` arguments) and which the host that runs the kernel fills in. `None` for every
    /// other kernel and for every descriptor built by hand ([`KernelDescriptor::new`]). The derived
    /// `PartialEq`/`Eq` compare it.
    pub debug: Option<&'static crate::debug::DebugInfo>,
    /// The `gpu_log!` sites of this kernel (m14.g4log, provisional, D344), indexed by their `id`
    /// ([`DebugLogSite`](crate::debug::DebugLogSite)): empty unless the kernel was built with `GUST_DEBUG=1` and has a `gpu_log!`, in which
    /// case [`debug`](Self::debug) is `Some` as well. Empty for every descriptor built by hand. The derived
    /// `PartialEq`/`Eq` compare it.
    pub debug_logs: &'static [crate::debug::DebugLogSite],
    /// The line table of a body whose Slang came from more than one Rust file (provisional, D344), or
    /// [`SourceFiles::NONE`]. Read it with [`source_files`](Self::source_files). The derived `PartialEq`/`Eq` compare it.
    pub(crate) source_files: SourceFiles,
}

/// The name of the hidden uniform of a split variant ([`KernelDescriptor::split`]), as its parameter descriptor and its
/// Slang declaration spell it.
const LAUNCH_BASE_NAME: &str = "__gust_launch_base";

/// The name of the hidden storage buffer of a debug kernel ([`KernelDescriptor::debug`]).
const DEBUG_NAME: &str = "__gust_debug";

/// The layout of the hidden uniform of a split variant: a struct of four `u32` (`x`, `y`, `z`, padding), 16 bytes.
const LAUNCH_BASE_LAYOUT: crate::TypeLayout = {
    const U32: crate::TypeLayout = crate::TypeLayout::scalar("u32", crate::ScalarKind::U32);
    const FIELDS: &[crate::StructFieldLayout] = &[
        crate::StructFieldLayout {
            name: "x",
            offset: 0,
            ty: U32,
        },
        crate::StructFieldLayout {
            name: "y",
            offset: 4,
            ty: U32,
        },
        crate::StructFieldLayout {
            name: "z",
            offset: 8,
            ty: U32,
        },
        crate::StructFieldLayout {
            name: "pad",
            offset: 12,
            ty: U32,
        },
    ];
    crate::TypeLayout::structure("__GustLaunchBase", 16, 16, FIELDS)
};

/// The `#[gpu_module]` macro's way to build a [`KernelDescriptor`] with named fields (support surface, hidden): it
/// calls [`KernelDescriptor::__gust_descriptor`], so a field added to the struct is a compile error in the expansion
/// until the macro sets it, and the names keep adjacent string arguments from being swapped.
///
/// Every slice and the origin is first bound to a constant of its own. The descriptor is built by a function call, and
/// the `'static` borrow of an argument is promoted only when the whole array is a constant expression, which the layout
/// blocks inside a parameter are not; a constant's own initializer extends its temporaries instead.
#[doc(hidden)]
#[macro_export]
macro_rules! __gust_descriptor {
    (
        module: $module:expr,
        name: $name:expr,
        entry_point: $entry_point:expr,
        shape: $shape:expr,
        compatible_shapes: $compatible_shapes:expr,
        workgroup_size: $workgroup_size:expr,
        parameters: $parameters:expr,
        slang_source: $slang_source:expr,
        source: $source:expr,
        artifacts: $artifacts:expr,
        variant: $variant:expr,
        requires: $requires:expr,
        target: $target:expr,
        split: $split:expr $(,)?
    ) => {{
        // These `__GUST_*` items are not hygienic (a user item of the same name is shadowed here); the reservation of
        // the `__gust_*` names (crate docs, "Support surface") covers them.
        const __GUST_COMPATIBLE_SHAPES: &[$crate::Shape] = $compatible_shapes;
        const __GUST_PARAMETERS: &[$crate::ParameterDescriptor] = $parameters;
        const __GUST_SOURCE: $crate::SourceOrigin = $source;
        const __GUST_ARTIFACTS: &[$crate::Artifact] = $artifacts;
        const __GUST_REQUIRES: &[$crate::capability::Capability] = $requires;
        $crate::KernelDescriptor::__gust_descriptor(
            $module,
            $name,
            $entry_point,
            $shape,
            __GUST_COMPATIBLE_SHAPES,
            $workgroup_size,
            __GUST_PARAMETERS,
            $slang_source,
            __GUST_SOURCE,
            __GUST_ARTIFACTS,
            $variant,
            __GUST_REQUIRES,
            $target,
            $split,
        )
    }};
}

/// The width of a row of fragments of a `pixel` call, in elements (slice mx.p1a, Option S, decisions D120 and D127): the
/// index of a fragment is `y * PIXEL_ROW_WIDTH + x`. The macro bakes this number into the Slang of every `pixel` kernel
/// (`gust-compute-macros` keeps its own copy, since a proc-macro crate cannot depend on `gust-compute`; a test of this
/// crate compares the emitted text with this constant), and the host draws attachments of this width, so the two must
/// be the same number. It is WebGPU's baseline `maxTextureDimension2D`, which every device has.
///
/// ```
/// use gust::PIXEL_ROW_WIDTH;
///
/// // Element `i` of a `pixel` call is the fragment at x = i % width, y = i / width.
/// let i = 8195u32;
/// assert_eq!((i % PIXEL_ROW_WIDTH, i / PIXEL_ROW_WIDTH), (3, 1));
/// ```
pub const PIXEL_ROW_WIDTH: u32 = 8192;

/// The most elements one `pixel` call covers (Option S): `PIXEL_ROW_WIDTH` columns by 8192 rows, the baseline texture
/// size in both directions. A host refuses a larger call by name.
///
/// ```
/// use gust::{PIXEL_MAX_ELEMENTS, PIXEL_ROW_WIDTH};
///
/// assert_eq!(PIXEL_MAX_ELEMENTS, PIXEL_ROW_WIDTH * 8192);
/// ```
pub const PIXEL_MAX_ELEMENTS: u32 = 1 << 26;

/// The execution shape of a kernel: how its invocations are laid out, and with it the Slang stage of its entry point
/// (decisions D63 and D89).
///
/// `cpu` is a target (D51), never a shape. The enum is `#[non_exhaustive]` so that a later shape is not a breaking
/// change for a `match` outside this crate.
///
/// ```
/// use gust::Shape;
///
/// assert_eq!(Shape::Grid.name(), "grid");
/// assert_eq!(Shape::from_name("pixel"), Some(Shape::Pixel));
/// assert_eq!(Shape::from_name("cpu"), None);
/// assert_eq!(Shape::Grid.slang_stage(), "compute");
/// assert_eq!(Shape::Pixel.slang_stage(), "fragment");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Shape {
    /// One compute thread per element of a dispatch grid (`[shader("compute")]`). The shape of every kernel until
    /// the pixel shape exists, and the one a record or manifest without a `shape` means.
    Grid,
    /// One fragment invocation per element, drawn by a full-screen pass (`[shader("fragment")]`).
    Pixel,
}

impl Shape {
    /// The shape's name in a record and a manifest: `grid` or `pixel`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Grid => "grid",
            Self::Pixel => "pixel",
        }
    }

    /// The shape named `name` (the inverse of [`Shape::name`]), or `None` for any other text.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "grid" => Some(Self::Grid),
            "pixel" => Some(Self::Pixel),
            _ => None,
        }
    }

    /// The Slang stage of the entry point: the argument of `slangc -stage` and the stage the reflection helper is
    /// told to expect.
    pub const fn slang_stage(self) -> &'static str {
        match self {
            Self::Grid => "compute",
            Self::Pixel => "fragment",
        }
    }
}

/// Rust source location of a kernel module and the line table that maps its
/// emitted Slang lines back to Rust lines (DX19).
///
/// The table is a line index over the generated text, not an IR.
///
/// ```
/// use gust::{KernelDescriptor, SourceOrigin};
///
/// const RUN: KernelDescriptor = KernelDescriptor::new("demo", "run", "gpu_demo_run", [64, 1, 1], &[], "// slang");
/// // A hand-written descriptor has no known Rust location.
/// assert_eq!(RUN.source, SourceOrigin::UNKNOWN);
/// assert!(RUN.source.file.is_empty() && RUN.source.lines.is_empty());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceOrigin {
    /// Rust source path with `/` separators, never absolute: a relative path as
    /// rustc reports it but normalised (`./src/lib.rs` becomes `src/lib.rs`), an
    /// absolute one under the expanding crate's manifest directory made relative
    /// to it, any other absolute one reduced to its file name. Every component is
    /// restricted to letters, digits and `_ . + -`; a path that cannot be made to
    /// fit has no origin. Empty when no location is known.
    pub file: &'static str,
    /// In emission order, outer construct first, so the innermost record
    /// containing a Slang line is the last match.
    pub lines: &'static [LineSpan],
}

impl SourceOrigin {
    /// No known Rust location, as for hand-written descriptors and probes.
    pub const UNKNOWN: Self = Self {
        file: "",
        lines: &[],
    };

    /// The Rust line of the innermost record containing `slang_line`.
    pub(crate) fn rust_line_at(&self, slang_line: u32) -> Option<u32> {
        self.lines
            .iter()
            .rev()
            .find(|span| span.slang_start <= slang_line && slang_line <= span.slang_end)
            .map(|span| span.rust_line)
    }
}

/// An inclusive, 1-based Slang line range generated from one Rust line.
///
/// ```
/// use gust::{Kernel, gpu_module};
///
/// #[gpu_module]
/// mod ops {
///     #[kernel(workgroup_size(64, 1, 1))]
///     pub fn double(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<float>) {
///         let i = id.x;
///         if i < out.len() {
///             out[i] = out[i] * 2.0;
///         }
///     }
/// }
///
/// // The macro records which Rust line each generated Slang line came from.
/// let origin = ops::double::DESCRIPTOR.source;
/// assert!(!origin.lines.is_empty());
/// assert!(origin.lines.iter().all(|span| span.slang_start <= span.slang_end && span.rust_line >= 1));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LineSpan {
    /// The first Slang line of the range.
    pub slang_start: u32,
    /// The last Slang line of the range (inclusive).
    pub slang_end: u32,
    /// The 1-based Rust line that those Slang lines were generated from.
    pub rust_line: u32,
}

/// An inclusive, 1-based Slang line range generated from one Rust line of one of several files (provisional, D344).
/// [`LineSpan`] with a file: `file` indexes [`SourceFiles::files`].
///
/// The struct is `#[non_exhaustive]`: build one with [`FileLine::new`].
///
/// ```
/// use gust::FileLine;
///
/// let line = FileLine::new(3, 4, 1, 17);
/// assert_eq!((line.slang_start, line.slang_end, line.file, line.rust_line), (3, 4, 1, 17));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct FileLine {
    /// The first Slang line of the range.
    pub slang_start: u32,
    /// The last Slang line of the range (inclusive).
    pub slang_end: u32,
    /// The index into [`SourceFiles::files`] of the Rust file that those Slang lines were generated from.
    pub file: u16,
    /// The 1-based Rust line, in that file.
    pub rust_line: u32,
}

impl FileLine {
    /// A range of Slang lines `slang_start..=slang_end` generated from line `rust_line` of file number `file`.
    pub const fn new(slang_start: u32, slang_end: u32, file: u16, rust_line: u32) -> Self {
        Self {
            slang_start,
            slang_end,
            file,
            rust_line,
        }
    }
}

/// The line table of a body whose Slang came from more than one Rust file, such as a kernel that includes a shared
/// module (provisional, D344). It is reached through [`KernelDescriptor::source_files`]; [`SourceOrigin`] and
/// [`LineSpan`] keep their shape and meaning.
///
/// When `lines` is empty ([`SourceFiles::NONE`], every descriptor of a body from one file) the table is
/// [`KernelDescriptor::source`] alone. When it has lines it is the complete table, outer construct first, so the
/// innermost record containing a Slang line is the last match, as for [`SourceOrigin::lines`]; `files[0]` is the body's
/// own file, equal to `source.file`, and `source` holds only the lines of that file, so a reader that does not know
/// this type sees a true but partial map and never a wrong file.
/// Like `source` it is diagnostic metadata only: it never affects the emitted Slang, the pipeline cache identity or
/// the runtime ABI.
///
/// The struct is `#[non_exhaustive]`: build one with [`SourceFiles::new`].
///
/// ```
/// use gust::{FileLine, KernelDescriptor, SourceFiles, SourceOrigin};
///
/// const FILES: SourceFiles = SourceFiles::new(
///     &["src/kernels.rs", "src/shared.rs"],
///     &[FileLine::new(1, 2, 1, 9), FileLine::new(3, 4, 0, 20)],
/// );
/// const RUN: KernelDescriptor = KernelDescriptor::new("demo", "run", "gpu_demo_run", [64, 1, 1], &[], "// slang")
///     .with_source_files(FILES);
/// assert_eq!(RUN.source_files().files[1], "src/shared.rs");
/// // A descriptor from one file has no table of this kind, and its `source` is untouched.
/// const PLAIN: KernelDescriptor = KernelDescriptor::new("demo", "run", "gpu_demo_run", [64, 1, 1], &[], "// slang");
/// assert_eq!(*PLAIN.source_files(), SourceFiles::NONE);
/// assert_eq!(PLAIN.source, SourceOrigin::UNKNOWN);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct SourceFiles {
    /// The Rust files; index 0 is the body's own file. The `#[gpu_module]` macro writes only relative, `/`-separated
    /// paths that are safe in a `#line` directive. A descriptor built by hand or read from an export record is not
    /// checked beyond that (the reader of a record refuses only an empty path), so the compile copy leaves a line
    /// unattributed when its file cannot appear in a directive (see [`SourceOrigin::file`]).
    pub files: &'static [&'static str],
    /// The complete line table, or empty when the body came from one file.
    pub lines: &'static [FileLine],
}

impl SourceFiles {
    /// No table over several files: the body's origin is [`KernelDescriptor::source`] alone.
    pub const NONE: Self = Self {
        files: &[],
        lines: &[],
    };

    /// A table of `lines` over `files`.
    pub const fn new(files: &'static [&'static str], lines: &'static [FileLine]) -> Self {
        Self { files, lines }
    }
}

/// What a reader of the line table of a kernel sees: its [`SourceOrigin`] and, when the body came from several files,
/// its [`SourceFiles`]. The one place that decides which of the two answers.
#[derive(Clone, Copy)]
pub(crate) struct LineOrigin<'a> {
    origin: &'a SourceOrigin,
    files: &'a SourceFiles,
}

/// A bare [`SourceOrigin`] is a line origin only in tests. Everywhere a kernel descriptor exists the origin must be built
/// from the descriptor (`LineOrigin::from(kernel)`), so a body from several files is never read through its own file's
/// lines alone by a slip; with no descriptor, [`LineOrigin::unknown`] is the origin.
#[cfg(test)]
impl<'a> From<&'a SourceOrigin> for LineOrigin<'a> {
    fn from(origin: &'a SourceOrigin) -> Self {
        Self {
            origin,
            files: &SourceFiles::NONE,
        }
    }
}

impl<'a> From<&'a KernelDescriptor> for LineOrigin<'a> {
    fn from(kernel: &'a KernelDescriptor) -> Self {
        Self {
            origin: &kernel.source,
            files: &kernel.source_files,
        }
    }
}

impl LineOrigin<'static> {
    /// The origin of source text that has no descriptor: no line to map.
    #[cfg(feature = "slang-runtime")]
    pub(crate) fn unknown() -> Self {
        Self {
            origin: &SourceOrigin::UNKNOWN,
            files: &SourceFiles::NONE,
        }
    }
}

impl<'a> LineOrigin<'a> {
    /// Whether there is no line to map.
    pub(crate) fn is_unmapped(&self) -> bool {
        self.files.lines.is_empty() && self.origin.lines.is_empty()
    }

    /// The body's own file, as [`SourceOrigin::file`].
    #[cfg(feature = "slang-runtime")]
    pub(crate) fn file(&self) -> &'static str {
        self.origin.file
    }

    /// The files a location may name: those of the table, else the body's own.
    #[cfg(feature = "slang-runtime")]
    pub(crate) fn files(&self) -> &'a [&'static str] {
        if self.files.lines.is_empty() {
            std::slice::from_ref(&self.origin.file)
        } else {
            self.files.files
        }
    }

    /// The Rust file and line of the innermost record containing `slang_line`. `None` when no record contains it or the
    /// record names a file the table does not have.
    pub(crate) fn location_at(&self, slang_line: u32) -> Option<(&'static str, u32)> {
        if self.files.lines.is_empty() {
            return self
                .origin
                .rust_line_at(slang_line)
                .map(|line| (self.origin.file, line));
        }
        let span = self
            .files
            .lines
            .iter()
            .rev()
            .find(|span| span.slang_start <= slang_line && slang_line <= span.slang_end)?;
        let file = *self.files.files.get(usize::from(span.file))?;
        Some((file, span.rust_line))
    }

    /// The lowest Slang line of any record generated from line `rust_line` of `file`.
    #[cfg(feature = "slang-runtime")]
    pub(crate) fn first_slang_line_of(&self, file: &str, rust_line: u32) -> Option<u32> {
        if self.files.lines.is_empty() {
            return self
                .origin
                .lines
                .iter()
                .filter(|span| span.rust_line == rust_line)
                .map(|span| span.slang_start)
                .min();
        }
        self.files
            .lines
            .iter()
            .filter(|span| {
                span.rust_line == rust_line
                    && self.files.files.get(usize::from(span.file)) == Some(&file)
            })
            .map(|span| span.slang_start)
            .min()
    }
}

impl KernelDescriptor {
    /// A descriptor with the fields every kernel has and the defaults of the rest: [`Shape::Grid`] (and
    /// `compatible_shapes` of `&[Shape::Grid]`), [`SourceOrigin::UNKNOWN`], no artifacts, the portable variant (`""`),
    /// no required capability and [`Target::Gpu`]. The `with_*` setters change the rest.
    ///
    /// ```
    /// use gust::{KernelDescriptor, Shape};
    ///
    /// const DESCRIPTOR: KernelDescriptor =
    ///     KernelDescriptor::new("demo", "run", "gpu_demo_run", [64, 1, 1], &[], "// slang")
    ///         .with_shape(Shape::Pixel)
    ///         .with_compatible_shapes(&[Shape::Grid, Shape::Pixel]);
    /// assert_eq!(DESCRIPTOR.shape, Shape::Pixel);
    /// assert_eq!(DESCRIPTOR.compatible_shapes, &[Shape::Grid, Shape::Pixel]);
    /// assert_eq!(DESCRIPTOR.workgroup_size, [64, 1, 1]);
    /// assert!(DESCRIPTOR.requires.is_empty());
    /// ```
    pub const fn new(
        module: &'static str,
        name: &'static str,
        entry_point: &'static str,
        workgroup_size: [u32; 3],
        parameters: &'static [ParameterDescriptor],
        slang_source: &'static str,
    ) -> Self {
        Self {
            module,
            name,
            entry_point,
            shape: Shape::Grid,
            compatible_shapes: &[Shape::Grid],
            workgroup_size,
            parameters,
            slang_source,
            source: SourceOrigin::UNKNOWN,
            artifacts: &[],
            variant: "",
            requires: &[],
            target: Target::Gpu,
            split: None,
            debug: None,
            debug_logs: &[],
            source_files: SourceFiles::NONE,
        }
    }

    /// The descriptor with `module` as its [`module`](Self::module).
    pub const fn with_module(mut self, module: &'static str) -> Self {
        self.module = module;
        self
    }

    /// The descriptor with `name` as its [`name`](Self::name).
    pub const fn with_name(mut self, name: &'static str) -> Self {
        self.name = name;
        self
    }

    /// The descriptor with `entry_point` as its [`entry_point`](Self::entry_point).
    pub const fn with_entry_point(mut self, entry_point: &'static str) -> Self {
        self.entry_point = entry_point;
        self
    }

    /// The descriptor with `workgroup_size` as its [`workgroup_size`](Self::workgroup_size).
    pub const fn with_workgroup_size(mut self, workgroup_size: [u32; 3]) -> Self {
        self.workgroup_size = workgroup_size;
        self
    }

    /// The descriptor with `parameters` as its [`parameters`](Self::parameters).
    pub const fn with_parameters(mut self, parameters: &'static [ParameterDescriptor]) -> Self {
        self.parameters = parameters;
        self
    }

    /// The descriptor with `slang_source` as its [`slang_source`](Self::slang_source).
    pub const fn with_slang_source(mut self, slang_source: &'static str) -> Self {
        self.slang_source = slang_source;
        self
    }

    /// The descriptor with `shape` as its [`shape`](Self::shape).
    pub const fn with_shape(mut self, shape: Shape) -> Self {
        self.shape = shape;
        self
    }

    /// The descriptor with `compatible_shapes` as its [`compatible_shapes`](Self::compatible_shapes).
    pub const fn with_compatible_shapes(mut self, compatible_shapes: &'static [Shape]) -> Self {
        self.compatible_shapes = compatible_shapes;
        self
    }

    /// The descriptor with `source` as its [`source`](Self::source).
    pub const fn with_source(mut self, source: SourceOrigin) -> Self {
        self.source = source;
        self
    }

    /// The line table over more than one Rust file (provisional, D344): [`SourceFiles::NONE`] unless the body's
    /// Slang came from several files. When it has lines it is the complete table and [`source`](Self::source) holds
    /// only the lines of the body's own file.
    pub const fn source_files(&self) -> &SourceFiles {
        &self.source_files
    }

    /// The descriptor with `source_files` as its [`source_files`](Self::source_files). It does not check that the table
    /// agrees with [`source`](Self::source): the caller keeps `source_files.files[0]` equal to `source.file` and puts
    /// only the lines of that file in `source`.
    pub const fn with_source_files(mut self, source_files: SourceFiles) -> Self {
        self.source_files = source_files;
        self
    }

    /// The descriptor with `artifacts` as its [`artifacts`](Self::artifacts).
    pub const fn with_artifacts(mut self, artifacts: &'static [crate::artifact::Artifact]) -> Self {
        self.artifacts = artifacts;
        self
    }

    /// The descriptor with `variant` as its [`variant`](Self::variant).
    pub const fn with_variant(mut self, variant: &'static str) -> Self {
        self.variant = variant;
        self
    }

    /// The descriptor with `requires` as its [`requires`](Self::requires).
    pub const fn with_requires(mut self, requires: &'static [Capability]) -> Self {
        self.requires = requires;
        self
    }

    /// The descriptor with `target` as its [`target`](Self::target).
    pub const fn with_target(mut self, target: Target) -> Self {
        self.target = target;
        self
    }

    /// The descriptor with `split` as its [`split`](Self::split). For the `#[gpu_module]` macro and tests: a host never
    /// trusts a variant that is not shaped like the macro's (a `gust-wgpu` host checks the parameters, the entry
    /// point and the workgroup size before it runs one), but a hand-made one has no meaning beyond that.
    #[doc(hidden)]
    pub const fn with_split(mut self, split: Option<&'static KernelDescriptor>) -> Self {
        self.split = split;
        self
    }

    /// The descriptor with `debug` as its [`debug`](Self::debug). For the `#[gpu_module]` macro and tests.
    #[doc(hidden)]
    pub const fn with_debug(mut self, debug: Option<&'static crate::debug::DebugInfo>) -> Self {
        self.debug = debug;
        self
    }

    /// The descriptor with `debug_logs` as its [`debug_logs`](Self::debug_logs). For the `#[gpu_module]` macro and tests.
    #[doc(hidden)]
    pub const fn with_debug_logs(
        mut self,
        debug_logs: &'static [crate::debug::DebugLogSite],
    ) -> Self {
        self.debug_logs = debug_logs;
        self
    }

    /// The parameter descriptor of the hidden debug buffer of a kernel built with `GUST_DEBUG=1`, at `binding` of group
    /// 0. The `#[gpu_module]` macro calls this; support surface, not covered by the stability promise.
    #[doc(hidden)]
    pub const fn __gust_debug_parameter(binding: u32) -> ParameterDescriptor {
        ParameterDescriptor {
            name: DEBUG_NAME,
            rust_type: "u32",
            kind: ParameterKind::Storage,
            access: Access::ReadWrite,
            resource_layout: Some(crate::ResourceLayout::storage_v1(
                crate::TypeLayout::scalar("u32", crate::ScalarKind::U32),
            )),
            binding: Some(ResourceBinding { group: 0, binding }),
        }
    }

    /// The parameter descriptor of the hidden uniform of a split variant, at `binding` of group 0. The `#[gpu_module]`
    /// macro calls this; support surface, not covered by the stability promise.
    #[doc(hidden)]
    pub const fn __gust_launch_base_parameter(binding: u32) -> ParameterDescriptor {
        ParameterDescriptor {
            name: LAUNCH_BASE_NAME,
            rust_type: "__GustLaunchBase",
            kind: ParameterKind::Uniform,
            access: Access::ReadOnly,
            resource_layout: Some(crate::ResourceLayout::std140_v1(LAUNCH_BASE_LAYOUT)),
            binding: Some(ResourceBinding { group: 0, binding }),
        }
    }

    /// The constructor the `#[gpu_module]` macro calls: every field at once, so that a field added later is a compile
    /// error in the macro's output until the macro sets it. Support surface: not covered by the stability promise.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub const fn __gust_descriptor(
        module: &'static str,
        name: &'static str,
        entry_point: &'static str,
        shape: Shape,
        compatible_shapes: &'static [Shape],
        workgroup_size: [u32; 3],
        parameters: &'static [ParameterDescriptor],
        slang_source: &'static str,
        source: SourceOrigin,
        artifacts: &'static [crate::artifact::Artifact],
        variant: &'static str,
        requires: &'static [Capability],
        target: Target,
        split: Option<&'static KernelDescriptor>,
    ) -> Self {
        Self {
            module,
            name,
            entry_point,
            shape,
            compatible_shapes,
            workgroup_size,
            parameters,
            slang_source,
            source,
            artifacts,
            variant,
            requires,
            target,
            split,
            debug: None,
            debug_logs: &[],
            source_files: SourceFiles::NONE,
        }
    }

    /// The kernel's `module::name`, as a value that implements `Display`.
    pub const fn qualified_name(&self) -> QualifiedName<'_> {
        QualifiedName(self)
    }
}

/// A kernel's `module::name`, from [`KernelDescriptor::qualified_name`].
///
/// ```
/// use gust::KernelDescriptor;
///
/// const RUN: KernelDescriptor = KernelDescriptor::new("demo", "run", "gpu_demo_run", [64, 1, 1], &[], "// slang");
/// let name = RUN.qualified_name();
/// assert_eq!(format!("{name}"), "demo::run");
/// ```
pub struct QualifiedName<'a>(&'a KernelDescriptor);

impl fmt::Display for QualifiedName<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}::{}", self.0.module, self.0.name)
    }
}

/// One kernel parameter: what it is, how the kernel uses it and where the shader binds it.
///
/// A `#[gpu_module]` kernel's descriptor lists them in declaration order:
///
/// ```
/// use gust::{Access, Kernel, ParameterKind, gpu_module};
///
/// #[gpu_module]
/// mod ops {
///     #[kernel(workgroup_size(64, 1, 1))]
///     pub fn double(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<float>) {
///         let i = id.x;
///         if i < out.len() {
///             out[i] = out[i] * 2.0;
///         }
///     }
/// }
///
/// let parameters = ops::double::DESCRIPTOR.parameters;
/// let out = parameters.iter().find(|parameter| parameter.name == "out").expect("the buffer");
/// assert_eq!((out.kind, out.access), (ParameterKind::Storage, Access::ReadWrite));
/// assert!(out.resource_layout.is_some());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParameterDescriptor {
    /// The parameter's name in the kernel.
    pub name: &'static str,
    /// The parameter's Rust type, as the token text of the source.
    pub rust_type: &'static str,
    /// What the parameter is, and so how the host binds it.
    pub kind: ParameterKind,
    /// How the kernel accesses the parameter.
    pub access: Access,
    /// Host/GPU element ABI for resource parameters supported by the runtime.
    pub resource_layout: Option<crate::ResourceLayout>,
    /// Shader resource location. Invocation and plain value parameters do not
    /// occupy a resource binding.
    pub binding: Option<ResourceBinding>,
}

/// Backend-neutral shader resource address assigned from a kernel parameter.
///
/// ```
/// use gust::{Kernel, ResourceBinding, gpu_module};
///
/// #[gpu_module]
/// mod ops {
///     #[kernel(workgroup_size(64, 1, 1))]
///     pub fn double(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<float>) {
///         let i = id.x;
///         if i < out.len() {
///             out[i] = out[i] * 2.0;
///         }
///     }
/// }
///
/// // The invocation id takes no binding; the one buffer is binding 0 of group 0.
/// let bindings: Vec<_> = ops::double::DESCRIPTOR.parameters.iter().filter_map(|parameter| parameter.binding).collect();
/// assert_eq!(bindings, [ResourceBinding { group: 0, binding: 0 }]);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceBinding {
    /// The bind group.
    pub group: u32,
    /// The binding index inside the group.
    pub binding: u32,
}

/// What a kernel parameter is, and so how the host binds it.
///
/// API change (mx.t1): the enum is `#[non_exhaustive]` and has two new variants, [`Texture`](Self::Texture) and
/// [`Sampler`](Self::Sampler). A `match` outside this crate must add a wildcard arm. Constructing a variant is
/// unchanged. Inside the workspace every such `match` already had one (`gust-compute-wgpu`'s `validate_kernel` and
/// `gust-compute`'s own `reflect`), so none of them changed, and both refuse the two new kinds. The `#[gpu_module]`
/// macro produces both kinds since mx.t3 (a `Texture2D<T>`, `StorageTexture2D<F>`, `WriteTexture2D<F>` or `Sampler`
/// kernel parameter), and `cargo-gust`'s record reader and the macro's artifact writer know the names `texture` and
/// `sampler`.
///
/// ```
/// use gust::ParameterKind;
///
/// let words = |kind: ParameterKind| match kind {
///     ParameterKind::Storage | ParameterKind::Uniform => "a buffer",
///     ParameterKind::Texture | ParameterKind::Sampler => "a texture or sampler",
///     // The enum is `#[non_exhaustive]`: a `match` outside this crate needs a wildcard arm.
///     _ => "not a resource",
/// };
/// assert_eq!(words(ParameterKind::Uniform), "a buffer");
/// assert_eq!(words(ParameterKind::Invocation), "not a resource");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ParameterKind {
    /// The invocation id parameter: not a resource, not bound.
    Invocation,
    /// A storage buffer, bound through a [`Resource`](crate::Resource) of kind `kind::Storage`.
    Storage,
    /// A uniform (constant) buffer, bound through a resource of kind `kind::Uniform`.
    Uniform,
    /// A plain value parameter (not a resource).
    Value,
    /// A 2-D texture: sampled (`Texture2D<T>`), storage read-write (`StorageTexture2D<F>`) or storage write-only
    /// (`WriteTexture2D<F>`), bound through a resource of kind `kind::Texture` (decision D64). It has a shader
    /// binding, and the typed call counts it among its `N` resource arguments.
    Texture,
    /// A sampler (`Sampler`). It has a shader binding but is not a [`Resource`](crate::Resource): it is the call's own
    /// argument kind ([`SamplerArg`](crate::SamplerArg)), counted separately from the resources.
    Sampler,
}

/// How a kernel accesses a parameter.
///
/// ```
/// use gust::{Access, Kernel, gpu_module};
///
/// #[gpu_module]
/// mod ops {
///     #[kernel(workgroup_size(64, 1, 1))]
///     pub fn copy(id: SV_DispatchThreadID, src: StructuredBuffer<float>, mut dst: RWStructuredBuffer<float>) {
///         let i = id.x;
///         if i < dst.len() {
///             dst[i] = src[i];
///         }
///     }
/// }
///
/// let access: Vec<Access> = ops::copy::DESCRIPTOR
///     .parameters
///     .iter()
///     .filter(|parameter| parameter.binding.is_some())
///     .map(|parameter| parameter.access)
///     .collect();
/// assert_eq!(access, [Access::ReadOnly, Access::ReadWrite]);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    /// The kernel only reads it: a read-only storage buffer, a uniform, or a sampled texture.
    ReadOnly,
    /// The kernel may read and write it: a read-write storage buffer, or a storage texture (including a write-only
    /// one).
    ReadWrite,
    /// The notion does not apply: the parameter is an invocation id, a plain value or a sampler.
    NotApplicable,
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: KernelDescriptor =
        KernelDescriptor::new("demo", "run", "gpu_demo_run", [64, 1, 1], &[], "// slang");

    #[test]
    fn the_constructor_sets_the_documented_defaults() {
        assert_eq!(BASE.module, "demo");
        assert_eq!(BASE.name, "run");
        assert_eq!(BASE.entry_point, "gpu_demo_run");
        assert_eq!(BASE.workgroup_size, [64, 1, 1]);
        assert!(BASE.parameters.is_empty());
        assert_eq!(BASE.slang_source, "// slang");
        assert_eq!(BASE.shape, Shape::Grid);
        assert_eq!(BASE.compatible_shapes, &[Shape::Grid]);
        assert_eq!(BASE.source, SourceOrigin::UNKNOWN);
        assert!(BASE.artifacts.is_empty());
        assert_eq!(BASE.variant, "");
        assert!(BASE.requires.is_empty());
        assert_eq!(BASE.target, Target::Gpu);
    }

    const PARAMETERS: &[ParameterDescriptor] = &[ParameterDescriptor {
        name: "id",
        rust_type: "uint3",
        kind: ParameterKind::Invocation,
        access: Access::NotApplicable,
        resource_layout: None,
        binding: None,
    }];
    const ORIGIN: SourceOrigin = SourceOrigin {
        file: "src/lib.rs",
        lines: &[LineSpan {
            slang_start: 1,
            slang_end: 2,
            rust_line: 3,
        }],
    };
    const ARTIFACTS: &[crate::artifact::Artifact] = &[crate::artifact::Artifact {
        format: crate::artifact::Format::Wgsl,
        key: "key",
        bytes: b"wgsl",
        reflection: "{}",
    }];

    #[test]
    fn each_setter_changes_its_field_only() {
        // One row per setter: the value differs from BASE's, and the result equals BASE with that one field replaced,
        // so a setter that wrote a neighbouring field (the string fields are easy to cross) fails its own row.
        macro_rules! row {
            ($setter:ident, $field:ident, $value:expr) => {{
                let value = $value;
                let expected = KernelDescriptor {
                    $field: value,
                    ..BASE
                };
                assert_ne!(
                    expected,
                    BASE,
                    "{}: the row's value must differ from BASE",
                    stringify!($field)
                );
                assert_eq!(BASE.$setter(value), expected, "{}", stringify!($setter));
            }};
        }
        row!(with_module, module, "other_module");
        row!(with_name, name, "other_name");
        row!(with_entry_point, entry_point, "other_entry");
        row!(with_workgroup_size, workgroup_size, [8, 4, 2]);
        row!(with_parameters, parameters, PARAMETERS);
        row!(with_slang_source, slang_source, "// other");
        row!(with_shape, shape, Shape::Pixel);
        row!(with_compatible_shapes, compatible_shapes, &[Shape::Pixel]);
        row!(with_source, source, ORIGIN);
        row!(with_artifacts, artifacts, ARTIFACTS);
        row!(with_variant, variant, "subgroups");
        row!(with_requires, requires, &[Capability::Subgroups]);
        row!(with_target, target, Target::Cpu);
        row!(with_split, split, Some(&BASE));
    }

    #[test]
    fn the_macro_constructor_and_the_builder_agree() {
        // Fourteen distinct values, so a name mapped to the wrong position (the five strings above all) differs.
        let chained = KernelDescriptor::new("m", "n", "e", [2, 3, 4], PARAMETERS, "s")
            .with_shape(Shape::Pixel)
            .with_compatible_shapes(&[Shape::Pixel, Shape::Grid])
            .with_source(ORIGIN)
            .with_artifacts(ARTIFACTS)
            .with_variant("v")
            .with_requires(&[Capability::Subgroups])
            .with_target(Target::Cpu)
            .with_split(Some(&BASE));
        let built = KernelDescriptor::__gust_descriptor(
            "m",
            "n",
            "e",
            Shape::Pixel,
            &[Shape::Pixel, Shape::Grid],
            [2, 3, 4],
            PARAMETERS,
            "s",
            ORIGIN,
            ARTIFACTS,
            "v",
            &[Capability::Subgroups],
            Target::Cpu,
            Some(&BASE),
        );
        assert_eq!(built, chained);
        let from_macro = crate::__gust_descriptor! {
            module: "m",
            name: "n",
            entry_point: "e",
            shape: Shape::Pixel,
            compatible_shapes: &[Shape::Pixel, Shape::Grid],
            workgroup_size: [2, 3, 4],
            parameters: PARAMETERS,
            slang_source: "s",
            source: ORIGIN,
            artifacts: ARTIFACTS,
            variant: "v",
            requires: &[Capability::Subgroups],
            target: Target::Cpu,
            split: Some(&BASE),
        };
        assert_eq!(from_macro, chained);
        assert_ne!(chained, BASE);
    }

    #[test]
    fn the_log_sites_default_to_none_and_a_builder_sets_them_and_equality_sees_them() {
        use crate::debug::DebugLogSite;
        const SITES: &[DebugLogSite] = &[DebugLogSite::__new(0, "src/k.rs", 4, 9, "cell {u}")];
        const BASE: KernelDescriptor =
            KernelDescriptor::new("m", "k", "gpu_m_k", [1, 1, 1], &[], "s");
        const LOGGING: KernelDescriptor = BASE.with_debug_logs(SITES);
        assert!(BASE.debug_logs.is_empty());
        assert_eq!(LOGGING.debug_logs, SITES);
        assert_ne!(BASE, LOGGING);
        // The macro's constructor leaves them empty: the expansion sets them with `with_debug_logs` after it.
        let built = KernelDescriptor::__gust_descriptor(
            "m",
            "k",
            "gpu_m_k",
            Shape::Grid,
            &[Shape::Grid],
            [1, 1, 1],
            &[],
            "s",
            SourceOrigin::UNKNOWN,
            &[],
            "",
            &[],
            Target::Gpu,
            None,
        );
        assert!(built.debug_logs.is_empty());
    }

    #[test]
    fn a_shape_has_a_name_that_reads_back_and_a_slang_stage() {
        for (shape, name, stage) in [
            (Shape::Grid, "grid", "compute"),
            (Shape::Pixel, "pixel", "fragment"),
        ] {
            assert_eq!(shape.name(), name);
            assert_eq!(Shape::from_name(name), Some(shape));
            assert_eq!(shape.slang_stage(), stage);
        }
        // Only the exact lower-case names read back: `cpu` is a target (D51), not a shape.
        for other in ["", "Grid", "PIXEL", "cpu", "compute", "grid "] {
            assert_eq!(Shape::from_name(other), None, "{other:?}");
        }
    }
}
