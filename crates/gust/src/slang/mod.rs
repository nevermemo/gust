//! Runtime access to the external Slang compiler.
//!
//! The procedural macro emits portable Slang source. Host backends call the
//! compiler only when they need a concrete target such as SPIR-V or WGSL.
//!
//! # The `slang-runtime` feature
//!
//! Everything that launches `slangc` (`compile`, `compile_spirv`, `compile_wgsl`, `compile_source`, `probe`) and the
//! helpers only those use (the temporary directory, the diagnostic mapping) exist only with the `slang-runtime`
//! feature, which is off by default (D44). `Target`, `Error`, `decode_spirv` and `compile_copy` stay outside
//! the feature, because [`crate::artifact`] verifies a precompiled artifact without a compiler.

use std::{
    error, fmt, fs,
    path::{Path, PathBuf},
};
#[cfg(feature = "slang-runtime")]
use std::{
    process::Command,
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

#[cfg(feature = "slang-runtime")]
use crate::Shape;
#[cfg(all(test, feature = "slang-runtime"))]
use crate::SourceOrigin;
use crate::{KernelDescriptor, descriptor::LineOrigin};
#[cfg(feature = "slang-runtime")]
use source_map::{SourceMap, SourceMapSegment};

#[cfg(feature = "slang-runtime")]
mod source_map;
/// The subgroup WGSL fix-up. Not part of the stable API: it exists for `cargo gust build` and the bridges, and it goes
/// away at a pin bump (D141, M8 plan section 2.3).
#[doc(hidden)]
pub mod wgsl;

#[cfg(feature = "slang-runtime")]
static NEXT_INVOCATION: AtomicU64 = AtomicU64::new(1);

/// Every launch of `slangc` or of the reflection helper goes through the one retry helper of [`crate::toolchain`],
/// which tries again while the executable is busy (`ETXTBSY`).
#[cfg(feature = "slang-runtime")]
pub(crate) use crate::toolchain::output_retrying_busy;

/// The `slangc` that `-version` has already shown to be the pinned Slang (or a listed build), so a compile costs no
/// extra process after the first. Only successes are kept: a mismatch is checked again, which is what an install of
/// the pin in the meantime needs.
#[cfg(feature = "slang-runtime")]
static VERIFIED_SLANGC: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());

/// The `slangc` to launch, and a proof that it is the pinned Slang (D72, D109): the managed one for the pin, else the
/// first on `PATH` ([`crate::toolchain::slangc_path`]), whose `-version` must be the pin or a listed validated build.
/// [`Error::CompilerNotFound`] when there is none; [`Error::SlangVersionMismatch`] naming both versions when it is
/// another Slang. The check runs once per `slangc` per process.
#[cfg(feature = "slang-runtime")]
pub(crate) fn pinned_slangc() -> Result<PathBuf, Error> {
    pinned_slangc_in(&crate::toolchain::Env::from_process())
}

/// [`pinned_slangc`] for a given environment, so a test names the `PATH` and the cache without touching the process's.
/// [`Error::Toolchain`] for an unusable `GUST_SLANG_HOME`.
#[cfg(feature = "slang-runtime")]
pub(crate) fn pinned_slangc_in(env: &crate::toolchain::Env) -> Result<PathBuf, Error> {
    let slangc = crate::toolchain::slangc_path_in(env)
        .map_err(Error::Toolchain)?
        .ok_or(Error::CompilerNotFound)?;
    verified_slangc(slangc)
}

/// The proof half of [`pinned_slangc_in`]: `slangc` itself when its `-version` is the pin or a listed build.
#[cfg(feature = "slang-runtime")]
fn verified_slangc(slangc: PathBuf) -> Result<PathBuf, Error> {
    use crate::toolchain;

    if VERIFIED_SLANGC
        .lock()
        .is_ok_and(|verified| verified.contains(&slangc))
    {
        return Ok(slangc);
    }
    pin_verdict(toolchain::check_slangc_version(&slangc))?;
    if let Ok(mut verified) = VERIFIED_SLANGC.lock() {
        verified.push(slangc.clone());
    }
    Ok(slangc)
}

/// [`crate::toolchain::check_slangc_version`]'s answer as this module's error.
#[cfg(feature = "slang-runtime")]
fn pin_verdict(verdict: Result<(), crate::toolchain::VersionError>) -> Result<(), Error> {
    use crate::toolchain::{SLANG_PIN, VersionError};

    match verdict {
        Ok(()) => Ok(()),
        Err(VersionError::Mismatch { slangc, found }) => Err(Error::SlangVersionMismatch {
            slangc,
            found,
            pinned: SLANG_PIN,
        }),
        Err(VersionError::Run(reason) | VersionError::Output(reason)) => {
            Err(Error::Toolchain(reason))
        }
    }
}

/// What the compile-time copy is called, and the name a `#line` directive returns
/// to for lines with no Rust origin.
pub(crate) const KERNEL_FILE: &str = "kernel.slang";
/// The clean text, written beside the copy when the copy carries directives.
#[cfg(feature = "slang-runtime")]
const EXPORT_FILE: &str = "kernel.export.slang";

/// A compile target of the Slang compiler.
///
/// ```
/// use gust::slang::Target;
///
/// // The enum is non-exhaustive: match it with a wildcard arm.
/// let name = match Target::Wgsl {
///     Target::Spirv => "spirv",
///     Target::Wgsl => "wgsl",
///     _ => "other",
/// };
/// assert_eq!(name, "wgsl");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Target {
    /// SPIR-V, the binary shader format of Vulkan.
    Spirv,
    /// WGSL, the shader language of the WebGPU API.
    Wgsl,
}

#[cfg(feature = "slang-runtime")]
impl Target {
    const fn slang_name(self) -> &'static str {
        match self {
            Self::Spirv => "spirv",
            Self::Wgsl => "wgsl",
        }
    }

    const fn extension(self) -> &'static str {
        match self {
            Self::Spirv => "spv",
            Self::Wgsl => "wgsl",
        }
    }
}

/// Every way running the Slang compiler can fail.
///
/// The enum is `#[non_exhaustive]`: a later release can add a variant without a breaking change, so a `match` in
/// another crate needs a wildcard arm.
///
/// ```
/// use gust::slang::Error;
///
/// let error = Error::CompilerNotFound;
/// assert!(error.to_string().starts_with("could not launch `slangc`"));
/// // The enum is non-exhaustive: match it with a wildcard arm.
/// let missing = match error {
///     Error::CompilerNotFound => true,
///     _ => false,
/// };
/// assert!(missing);
/// ```
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// `slangc` could not be launched: it is neither in the managed install nor on `PATH`.
    CompilerNotFound,
    /// Reading or writing a Slang artifact failed (the temporary directory, the source file, the compiler's output),
    /// `slangc` could not be launched for a reason other than not being found, or the compiler returned text that is
    /// not UTF-8.
    Io(std::io::Error),
    /// `slangc` ran and rejected the source. `diagnostics` is its output for the `target` that failed.
    CompilationFailed {
        /// The target that failed.
        target: Target,
        /// The compiler's output.
        diagnostics: String,
    },
    /// The compiled SPIR-V is not a whole number of 32-bit words. The number is its length in bytes.
    InvalidSpirvLength(usize),
    /// The compiled SPIR-V failed the structural check (its header or instruction stream). The text says which
    /// part.
    InvalidSpirv(&'static str),
    /// The toolchain cannot be located or asked: a bad `GUST_SLANG_HOME` or `GUST_SLANG_REFLECT`, or a `slangc` whose
    /// `-version` fails or prints no version. The text names the variable or the executable.
    Toolchain(String),
    /// The `slangc` that would run reports another Slang than the pinned one (D72). Both versions are named; the
    /// run-time bridge compiles with the pin only.
    SlangVersionMismatch {
        /// The executable that was asked.
        slangc: PathBuf,
        /// What its `-version` printed.
        found: String,
        /// The Slang version GUST is pinned to.
        pinned: &'static str,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CompilerNotFound => write!(
                formatter,
                "could not launch `slangc`; install the pinned Slang with `cargo gust slang install`, or make a slangc of it available on PATH"
            ),
            Self::Io(error) => write!(formatter, "Slang artifact I/O failed: {error}"),
            Self::Toolchain(reason) => write!(formatter, "Slang toolchain: {reason}"),
            Self::CompilationFailed {
                target,
                diagnostics,
            } => write!(
                formatter,
                "Slang failed to compile the {:?} target:\n{}",
                target,
                diagnostics.trim()
            ),
            Self::InvalidSpirvLength(bytes) => {
                write!(formatter, "Slang returned a {bytes}-byte SPIR-V artifact")
            }
            Self::InvalidSpirv(reason) => {
                write!(formatter, "Slang returned invalid SPIR-V: {reason}")
            }
            Self::SlangVersionMismatch {
                slangc,
                found,
                pinned,
            } => write!(
                formatter,
                "{} reports Slang `{found}`, not the pinned {pinned}; install the pin with \
                 `cargo gust slang install`",
                slangc.display()
            ),
        }
    }
}

impl error::Error for Error {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

/// Compile the Slang source of `kernel` to `target` with the pinned `slangc` and return the output bytes (WGSL text or
/// SPIR-V words as little-endian bytes). Needs the `slang-runtime` feature.
///
/// Fails with [`Error::CompilerNotFound`] or [`Error::SlangVersionMismatch`] when `slangc` is missing or is not the
/// pinned version, with [`Error::CompilationFailed`] when the compiler rejects the source (its diagnostics name the
/// Rust lines where the descriptor has a source origin), with [`Error::Toolchain`] when the toolchain cannot be located
/// or asked, and with [`Error::Io`] when a file cannot be read or written.
#[cfg(feature = "slang-runtime")]
#[cfg_attr(docsrs, doc(cfg(feature = "slang-runtime")))]
///
/// ```
/// use gust::gpu_module;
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
/// fn main() -> Result<(), Box<dyn std::error::Error>> {
///     use gust::slang::{Target, compile};
///
///     let wgsl = compile(&ops::double::DESCRIPTOR, Target::Wgsl)?;
///     assert!(String::from_utf8(wgsl)?.contains("double"));
///     Ok(())
/// }
/// ```
pub fn compile(kernel: &KernelDescriptor, target: Target) -> Result<Vec<u8>, Error> {
    compile_with_origin(
        kernel.slang_source,
        kernel.entry_point,
        kernel.into(),
        kernel.shape,
        target,
    )
}

/// Compile `kernel` to SPIR-V and decode the output to 32-bit words. Fails as [`compile`] does, and with
/// [`Error::InvalidSpirvLength`] or [`Error::InvalidSpirv`] when the output is not a whole number of words or fails the
/// structural check.
#[cfg(feature = "slang-runtime")]
#[cfg_attr(docsrs, doc(cfg(feature = "slang-runtime")))]
///
/// ```
/// use gust::gpu_module;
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
/// fn main() -> Result<(), Box<dyn std::error::Error>> {
///     use gust::slang::compile_spirv;
///
///     let words = compile_spirv(&ops::double::DESCRIPTOR)?;
///     // A SPIR-V module starts with its magic number.
///     assert_eq!(words[0], 0x0723_0203);
///     Ok(())
/// }
/// ```
pub fn compile_spirv(kernel: &KernelDescriptor) -> Result<Vec<u32>, Error> {
    let bytes = compile(kernel, Target::Spirv)?;
    decode_spirv(&bytes)
}

pub(crate) fn decode_spirv(bytes: &[u8]) -> Result<Vec<u32>, Error> {
    if !bytes.len().is_multiple_of(size_of::<u32>()) {
        return Err(Error::InvalidSpirvLength(bytes.len()));
    }
    // The length check above leaves no remainder.
    let (chunks, remainder) = bytes.as_chunks::<{ size_of::<u32>() }>();
    debug_assert!(remainder.is_empty());
    let words: Vec<_> = chunks.iter().copied().map(u32::from_le_bytes).collect();
    crate::spirv::validate_structure(&words).map_err(Error::InvalidSpirv)?;
    Ok(words)
}

/// Compile `kernel` to WGSL and return the text. Fails as [`compile`] does; output that is not UTF-8 is an
/// [`Error::Io`].
#[cfg(feature = "slang-runtime")]
#[cfg_attr(docsrs, doc(cfg(feature = "slang-runtime")))]
///
/// ```
/// use gust::gpu_module;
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
/// fn main() -> Result<(), Box<dyn std::error::Error>> {
///     use gust::slang::compile_wgsl;
///
///     let wgsl = compile_wgsl(&ops::double::DESCRIPTOR)?;
///     assert!(wgsl.contains("@compute"));
///     Ok(())
/// }
/// ```
pub fn compile_wgsl(kernel: &KernelDescriptor) -> Result<String, Error> {
    let bytes = compile(kernel, Target::Wgsl)?;
    String::from_utf8(bytes)
        .map_err(|error| Error::Io(std::io::Error::new(std::io::ErrorKind::InvalidData, error)))
}

/// Compile Slang text that has no descriptor: a `grid` (compute) entry point, as every kernel is today. A text of
/// another shape goes through [`compile_source_as`].
#[cfg(feature = "slang-runtime")]
#[cfg_attr(docsrs, doc(cfg(feature = "slang-runtime")))]
///
/// ```
/// use gust::gpu_module;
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
/// fn main() -> Result<(), Box<dyn std::error::Error>> {
///     use gust::slang::{Target, compile_source};
///
///     let kernel = &ops::double::DESCRIPTOR;
///     let wgsl = compile_source(kernel.slang_source, kernel.entry_point, Target::Wgsl)?;
///     assert!(!wgsl.is_empty());
///     Ok(())
/// }
/// ```
pub fn compile_source(source: &str, entry: &str, target: Target) -> Result<Vec<u8>, Error> {
    compile_source_as(source, entry, Shape::Grid, target)
}

/// [`compile_source`] for an entry point of `shape`: slangc gets that shape's `-stage`.
#[cfg(feature = "slang-runtime")]
#[cfg_attr(docsrs, doc(cfg(feature = "slang-runtime")))]
///
/// ```
/// use gust::gpu_module;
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
/// fn main() -> Result<(), Box<dyn std::error::Error>> {
///     use gust::slang::{Target, compile_source_as};
///
///     let kernel = &ops::double::DESCRIPTOR;
///     let wgsl = compile_source_as(kernel.slang_source, kernel.entry_point, kernel.shape, Target::Wgsl)?;
///     assert!(!wgsl.is_empty());
///     Ok(())
/// }
/// ```
pub fn compile_source_as(
    source: &str,
    entry: &str,
    shape: Shape,
    target: Target,
) -> Result<Vec<u8>, Error> {
    compile_with_origin(source, entry, LineOrigin::unknown(), shape, target)
}

#[cfg(feature = "slang-runtime")]
fn compile_with_origin(
    source: &str,
    entry: &str,
    origin: LineOrigin<'_>,
    shape: Shape,
    target: Target,
) -> Result<Vec<u8>, Error> {
    compile_in_directory(
        TemporaryDirectory::create()?,
        source,
        entry,
        origin,
        shape,
        target,
    )
}

#[cfg(feature = "slang-runtime")]
fn compile_in_directory<'a>(
    directory: TemporaryDirectory,
    source: &str,
    entry: &str,
    origin: impl Into<LineOrigin<'a>>,
    shape: Shape,
    target: Target,
) -> Result<Vec<u8>, Error> {
    // The guard removes the directory when this returns, on every path.
    compile_at(&directory.0, source, entry, origin, shape, target)
}

/// The `slangc` command up to the output options. The matrix layout is named, not left to the default: the command
/// line defaults to column-major today and the native API of the reflection helper to row-major (M6 spike V1), and
/// `abi::MATRIX_LAYOUT` is column-major, so both paths pin it (the helper through `defaultMatrixLayoutMode`). The
/// stage is the shape's, not a constant (mx.k): `compute` for a `grid` kernel.
#[cfg(feature = "slang-runtime")]
fn slangc_command(
    slangc: &Path,
    source: &Path,
    target: Target,
    entry: &str,
    shape: Shape,
) -> Command {
    let mut command = Command::new(slangc);
    command.arg(source).args([
        "-target",
        target.slang_name(),
        "-entry",
        entry,
        "-stage",
        shape.slang_stage(),
        "-matrix-layout-column-major",
    ]);
    if target == Target::Spirv {
        command.arg("-fvk-use-entrypoint-name");
    }
    command
}

#[cfg(feature = "slang-runtime")]
/// Compile inside `directory`, which the caller owns and removes.
fn compile_at<'a>(
    directory: &Path,
    source: &str,
    entry: &str,
    origin: impl Into<LineOrigin<'a>>,
    shape: Shape,
    target: Target,
) -> Result<Vec<u8>, Error> {
    compile_at_in(
        &crate::toolchain::Env::from_process(),
        directory,
        source,
        entry,
        origin,
        shape,
        target,
    )
}

/// [`compile_at`] with the environment that names the `slangc` given, so a test proves the compile asks for the pinned
/// one ([`pinned_slangc_in`]) before it launches anything.
#[cfg(feature = "slang-runtime")]
fn compile_at_in<'a>(
    env: &crate::toolchain::Env,
    directory: &Path,
    source: &str,
    entry: &str,
    origin: impl Into<LineOrigin<'a>>,
    shape: Shape,
    target: Target,
) -> Result<Vec<u8>, Error> {
    let origin: LineOrigin<'_> = origin.into();
    let source_path = directory.join(KERNEL_FILE);
    let map_path = directory.join("kernel.map.json");
    let output_path = directory.join(format!("kernel.{}", target.extension()));
    let source_map = SourceMap::from_slang(source);
    let line_directives = write_compile_inputs(directory, source, origin)? != source;
    fs::write(&map_path, source_map.json(origin, line_directives))?;

    let slangc = pinned_slangc_in(env)?;
    let mut command = slangc_command(&slangc, &source_path, target, entry, shape);
    let result = output_retrying_busy(command.arg("-o").arg(&output_path));
    let output = match result {
        Ok(output) => output,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(Error::CompilerNotFound);
        }
        Err(error) => {
            return Err(Error::Io(error));
        }
    };
    if !output.status.success() {
        let diagnostics = format!(
            "{}\n{}\ncompiler exit: {}",
            String::from_utf8_lossy(&output.stderr),
            String::from_utf8_lossy(&output.stdout),
            output.status
        );
        let diagnostics = annotate_diagnostics(origin, source, &source_map, &diagnostics);
        return Err(Error::CompilationFailed {
            target,
            diagnostics,
        });
    }
    let artifact = fs::read(&output_path)?;
    Ok(fix_up_wgsl(artifact, target))
}

/// The WGSL of `slangc` as the pinned `naga` takes it (M8, D140): the subgroup fix-up of [`wgsl`], which is the
/// identity on text without the patterns. SPIR-V, and WGSL that is not UTF-8, are returned as they were.
#[cfg(feature = "slang-runtime")]
pub(crate) fn fix_up_wgsl(artifact: Vec<u8>, target: Target) -> Vec<u8> {
    if target != Target::Wgsl {
        return artifact;
    }
    match String::from_utf8(artifact) {
        Ok(text) => wgsl::fixup_subgroups(&text).into_bytes(),
        Err(error) => error.into_bytes(),
    }
}

/// Characters a `#line` file name may contain: the set `gust-macros` restricts
/// every recorded path component to (ASCII letters and digits, `_ . + -`, and
/// non-ASCII characters with the Unicode Alphabetic property), plus the `/`
/// between components. slangc echoes a UTF-8 name back unchanged (probed with
/// two-, three- and four-byte characters). Anything else (a quote, a
/// backslash, a control character, a line break) could end the directive's
/// string or the directive itself, so a hand-written origin with such a path
/// gets no directives. The structure is the macro's as well (`is_valid_record` in
/// `gust-macros`): every `/`-separated component is non-empty and not made of
/// dots only, so a leading or trailing `/`, `//`, `.` and `..` are refused. The
/// macro never records such a path, so no macro-recorded file is affected. Keep
/// this in step with `is_valid_component` there.
fn directive_file_is_usable(file: &str) -> bool {
    let name = file.rsplit('/').next().unwrap_or(file);
    file.split('/').all(|component| {
        !component.is_empty()
            && !component.chars().all(|c| c == '.')
            && component.chars().all(|c| {
                c.is_ascii_alphanumeric()
                    || matches!(c, '_' | '.' | '+' | '-')
                    || (!c.is_ascii() && c.is_alphabetic())
            })
    })
        // A Rust file that looks like the compile copy would make its own
        // locations indistinguishable from the switch-back ones.
        && !name.eq_ignore_ascii_case(KERNEL_FILE)
}

/// The text the compiler reads: `source` with `#line` directives (M1.3).
///
/// Every Slang line that `origin` attributes to a Rust line gets
/// `#line <rust_line> "<file>"` in front of it, so a compiler error there names
/// the Rust file and line. The directive is repeated for each attributed line
/// because the lowering of one Rust statement often spans several Slang lines
/// (a `for` pair, a lowered `match`) that must all keep that statement's line
/// instead of counting up. A line without an origin that follows an attributed
/// one gets `#line <slang_line> "kernel.slang"` first, so the compiler returns to
/// Slang coordinates and the construct lookup of DX19 keeps working for it.
/// Lines before the first mapping are copied untouched.
///
/// A body that came from several files (`SourceFiles`) names the file of each line in its directive; a line whose
/// file cannot sit in a directive is left unattributed.
///
/// Directives also land inside struct and helper bodies, because those lines are
/// attributed too (a field line carries its struct's line). A directive is not a
/// token, so this changes no meaning for the source the emitter produces
/// (tested: identical WGSL and SPIR-V, including a struct body, a helper, a lowered
/// `match` and struct literals). The claim covers emitter-produced source only; a
/// hand-written `slang_source` with a table gets directives wherever its table
/// says, such as inside a multi-line comment or a macro continuation, where they
/// could change meaning.
///
/// With no file, no table, or a file name that cannot sit in a directive, the
/// copy equals `source` byte for byte (hand-written descriptors, probes). The
/// copy is a compile-time input only: exports, `KernelDescriptor::slang_source`
/// and the cache identity never see it.
#[cfg_attr(
    not(any(test, feature = "slang-runtime")),
    expect(
        dead_code,
        reason = "only the run-time bridge and a unit test of `artifact` call it"
    )
)]
pub(crate) fn compile_copy<'a>(source: &str, origin: impl Into<LineOrigin<'a>>) -> String {
    let origin: LineOrigin<'_> = origin.into();
    if origin.is_unmapped() {
        return source.to_owned();
    }
    let mut copy = String::with_capacity(source.len() + source.len() / 4);
    let mut previous_attributed = false;
    for (index, text) in source.split_inclusive('\n').enumerate() {
        let Ok(number) = u32::try_from(index + 1) else {
            copy.push_str(text);
            continue;
        };
        // A record for Rust line 0 is malformed (lines are 1-based): unattributed.
        // A file that cannot sit in a directive gives its lines no directive (all of them, for a body from one file).
        match origin
            .location_at(number)
            .filter(|(file, line)| *line > 0 && directive_file_is_usable(file))
        {
            Some((file, rust_line)) => {
                copy.push_str(&format!("#line {rust_line} \"{file}\"\n"));
                previous_attributed = true;
            }
            None => {
                if previous_attributed {
                    copy.push_str(&format!("#line {number} \"{KERNEL_FILE}\"\n"));
                }
                previous_attributed = false;
            }
        }
        copy.push_str(text);
    }
    copy
}

#[cfg(feature = "slang-runtime")]
/// Write what the compiler reads into `directory` as `kernel.slang` and, when
/// that differs from `source`, the clean text beside it as `kernel.export.slang`,
/// so the directory still shows the readable artifact. Returns the copy; it
/// carries `#line` directives exactly when it differs from `source`.
pub(crate) fn write_compile_inputs<'a>(
    directory: &Path,
    source: &str,
    origin: impl Into<LineOrigin<'a>>,
) -> Result<String, std::io::Error> {
    let copy = compile_copy(source, origin);
    fs::write(directory.join(KERNEL_FILE), &copy)?;
    if copy != source {
        fs::write(directory.join(EXPORT_FILE), source)?;
    }
    Ok(copy)
}

#[cfg(feature = "slang-runtime")]
/// Append the originating Rust kernel and construct (DX19), and the Rust source
/// location when the descriptor carries a line table, to a Slang failure.
/// Shared by every path that compiles a kernel, so none reports less than the
/// others. A diagnostic with no usable error location is returned unchanged.
pub(crate) fn annotate_diagnostics<'a>(
    origin: impl Into<LineOrigin<'a>>,
    slang_source: &str,
    source_map: &SourceMap,
    diagnostics: &str,
) -> String {
    let origin: LineOrigin<'_> = origin.into();
    let located = locate(origin, slang_source, source_map, diagnostics);
    // The macro renames the few user names that slangc cannot take as `__gust_r_<name>` (M6 plan 2.5). The location
    // above was found on the original text. naga and wgpu messages are not touched: they name slangc's mangled
    // `_gust_r_<name>_N`.
    let mut annotated = strip_rename_prefix(diagnostics);
    if let Some(segment) = located.segment {
        annotated.push_str(&format!(
            "\noriginating Rust kernel: {}\noriginating Rust construct: {} #{}",
            segment.kernel, segment.construct, segment.ordinal
        ));
    }
    if let Some((file, rust_line)) = located.rust_source {
        annotated.push_str(&format!("\noriginating Rust source: {file}:{rust_line}"));
    }
    if located.rust_location {
        annotated.push_str("\n(column is in the generated Slang)");
    }
    annotated
}

#[cfg(feature = "slang-runtime")]
/// The prefix the macro puts in front of a renamed user identifier (`gust-macros`, `slang/collisions.rs`; E0901 denies
/// the `__gust_` family to users). `crates/gust/tests/diagnostics.rs` pins that the two agree.
const RENAME_PREFIX: &str = "__gust_r_";

#[cfg(feature = "slang-runtime")]
/// Gives a slangc message the Rust spelling of the names the macro renamed: deletes [`RENAME_PREFIX`] where an emitted
/// renamed name starts, that is at a word boundary (not after a letter, digit or underscore) and in front of a name.
/// The macro only ever writes the prefix at the start of a name, so this undoes exactly its renames. A user name that
/// merely contains the text, such as `a__gust_r_b` (E0901 only denies a name that starts with `__gust_`), is left
/// alone.
fn strip_rename_prefix(text: &str) -> String {
    let is_word = |byte: u8| byte.is_ascii_alphanumeric() || byte == b'_';
    let bytes = text.as_bytes();
    let mut stripped = String::with_capacity(text.len());
    let mut copied = 0;
    let mut search = 0;
    while let Some(found) = text[search..].find(RENAME_PREFIX) {
        let start = search + found;
        let end = start + RENAME_PREFIX.len();
        let at_boundary = start == 0 || !is_word(bytes[start - 1]);
        let before_name = bytes
            .get(end)
            .is_some_and(|byte| byte.is_ascii_alphabetic() || *byte == b'_');
        if at_boundary && before_name {
            stripped.push_str(&text[copied..start]);
            copied = end;
        }
        search = end;
    }
    stripped.push_str(&text[copied..]);
    stripped
}

#[cfg(feature = "slang-runtime")]
/// Where a failure came from, as far as the descriptor can tell.
struct Located {
    /// The construct segment of the failing Slang line, if it has one.
    segment: Option<SourceMapSegment>,
    /// The Rust file and line, independent of the segment: a helper or struct above the
    /// first `// @rust kernel:` marker has a line record but no construct.
    rust_source: Option<(&'static str, u32)>,
    /// The compiler printed the Rust location itself (a `#line` directive took
    /// effect), so its column is a Slang column.
    rust_location: bool,
}

#[cfg(feature = "slang-runtime")]
fn locate(
    origin: LineOrigin<'_>,
    slang_source: &str,
    source_map: &SourceMap,
    diagnostics: &str,
) -> Located {
    let none = Located {
        segment: None,
        rust_source: None,
        rust_location: false,
    };
    let line_count = slang_source.lines().count();
    match parse_diagnostic_location_in(diagnostics, origin.files()) {
        Some((DiagnosticLocation::Slang(line), _)) if line <= line_count => Located {
            segment: source_map.origin_at(line),
            rust_source: u32::try_from(line)
                .ok()
                .and_then(|line| origin.location_at(line))
                .filter(|(file, _)| !file.is_empty()),
            rust_location: false,
        },
        Some((DiagnosticLocation::Rust(rust_line), index)) => {
            let file = origin.files().get(index).copied().unwrap_or_default();
            Located {
                // Many Slang lines can come from one Rust line; the lowest is the
                // outermost construct that starts on it, deterministically.
                segment: origin
                    .first_slang_line_of(file, rust_line)
                    .map(|line| usize::try_from(line).unwrap_or(usize::MAX))
                    .filter(|line| *line <= line_count)
                    .and_then(|line| source_map.origin_at(line)),
                rust_source: Some((file, rust_line)),
                rust_location: true,
            }
        }
        _ => none,
    }
}

#[cfg(feature = "slang-runtime")]
/// [`annotate_diagnostics`] for a kernel that is compiled without the sidecar
/// map, such as the reflection helper path.
pub(crate) fn annotate_kernel_diagnostics(kernel: &KernelDescriptor, diagnostics: &str) -> String {
    let map = SourceMap::from_slang(kernel.slang_source);
    annotate_diagnostics(kernel, kernel.slang_source, &map, diagnostics)
}

/// Map a `slangc` diagnostic to a generated construct segment. The sidecar
/// `kernel.map.json` is written for inspection and is never parsed back; the
/// in-memory map built from the same source does the lookup. A line outside
/// every construct segment maps to the nearest preceding kernel marker, so a
/// missing or unreadable segment degrades to kernel attribution. A location in
/// the Rust file (a `#line` directive took effect) maps through the lowest Slang
/// line generated from that Rust line.
#[cfg(test)]
fn map_slang_diagnostic<'a>(
    source_map: &SourceMap,
    origin: impl Into<LineOrigin<'a>>,
    slang_source: &str,
    diagnostic: &str,
) -> Option<SourceMapSegment> {
    locate(origin.into(), slang_source, source_map, diagnostic).segment
}

#[cfg(feature = "slang-runtime")]
/// Where a compiler error points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DiagnosticLocation {
    /// A line of the generated Slang (`kernel.slang`).
    Slang(usize),
    /// A line of the kernel's Rust file, reported through a `#line` directive.
    Rust(u32),
}

#[cfg(feature = "slang-runtime")]
/// Whether `path` names the compile copy or one of the kernel's Rust files. A Rust
/// file must match one of `rust_files` exactly: the compiler echoes the directive's
/// string verbatim, and the directive only ever holds `/` separators. The index of
/// the match is returned with it (0 for a Slang location). Any other file
/// stays unattributed. The same eligibility guard as injection applies
/// ([`directive_file_is_usable`]): a recorded file that gets no directives, such as
/// one named `kernel.slang`, can never be the origin of a location, so its name
/// cannot turn a Slang location into a Rust one.
fn classify_location(
    path: &str,
    line: usize,
    rust_files: &[&str],
) -> Option<(DiagnosticLocation, usize)> {
    if let Some(index) = rust_files
        .iter()
        .position(|file| directive_file_is_usable(file) && path == *file)
    {
        u32::try_from(line)
            .ok()
            .map(|line| (DiagnosticLocation::Rust(line), index))
    } else if path.rsplit(['/', '\\']).next()? == KERNEL_FILE {
        Some((DiagnosticLocation::Slang(line), 0))
    } else {
        None
    }
}

#[cfg(all(test, feature = "slang-runtime"))]
/// [`parse_diagnostic_location_in`] for a body from one file.
fn parse_diagnostic_location(diagnostic: &str, rust_file: &str) -> Option<DiagnosticLocation> {
    parse_diagnostic_location_in(diagnostic, &[rust_file]).map(|(location, _)| location)
}

#[cfg(feature = "slang-runtime")]
/// Select an error in this compilation unit, not an earlier warning or a filename
/// that merely ends with `kernel.slang`. Both `(line)` and `(line,column)` occur
/// in compiler diagnostics. A location in one of `rust_files` (empty for none) is a
/// Rust location, and the index of that file comes with it. Unrecognized locations
/// remain unmapped.
fn parse_diagnostic_location_in(
    diagnostic: &str,
    rust_files: &[&str],
) -> Option<(DiagnosticLocation, usize)> {
    let mut error_header = false;
    diagnostic.lines().find_map(|diagnostic| {
        let diagnostic = diagnostic.trim();
        // Current Slang prints an error header followed by a separate arrow
        // location. Track severity so an earlier warning cannot claim the error.
        if diagnostic.starts_with("error[") || diagnostic.starts_with("error:") {
            error_header = true;
        } else if ["warning[", "warning:", "note:", "help:"]
            .iter()
            .any(|prefix| diagnostic.starts_with(prefix))
        {
            error_header = false;
        }
        if error_header && let Some(location) = diagnostic.strip_prefix("--> ") {
            let (path_line, column) = location.rsplit_once(':')?;
            let (path, line) = path_line.rsplit_once(':')?;
            positive_coordinate(column)?;
            return classify_location(path, positive_coordinate(line)?, rust_files);
        }
        let (location, message) = diagnostic.trim().split_once("):")?;
        let message = message.trim_start();
        let message = message.strip_prefix("fatal ").unwrap_or(message);
        if !message.starts_with("error:") && !message.starts_with("error ") {
            return None;
        }
        let (path, position) = location.rsplit_once('(')?;
        let mut coordinates = position.split(',');
        let line = positive_coordinate(coordinates.next()?)?;
        if let Some(column) = coordinates.next() {
            positive_coordinate(column)?;
        }
        if coordinates.next().is_some() {
            return None;
        }
        classify_location(path, line, rust_files)
    })
}

#[cfg(feature = "slang-runtime")]
fn positive_coordinate(value: &str) -> Option<usize> {
    let value = value.trim();
    if !value.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    value.parse().ok().filter(|value| *value > 0)
}

/// A directory under the system temporary directory for one compiler run. It is removed with its contents when dropped.
#[cfg(feature = "slang-runtime")]
#[cfg_attr(docsrs, doc(cfg(feature = "slang-runtime")))]
///
/// ```
/// # #[cfg(feature = "slang-runtime")]
/// # {
/// use gust::slang::TemporaryDirectory;
///
/// let path = {
///     let directory = TemporaryDirectory::create()?;
///     std::fs::write(directory.path().join("note.txt"), "hello")?;
///     directory.path().to_path_buf()
/// };
/// // The directory is removed with its contents when the value is dropped.
/// assert!(!path.exists());
/// # }
/// # Ok::<(), std::io::Error>(())
/// ```
pub struct TemporaryDirectory(PathBuf);

#[cfg(feature = "slang-runtime")]
#[cfg_attr(docsrs, doc(cfg(feature = "slang-runtime")))]
impl TemporaryDirectory {
    /// The directory's path.
    pub fn path(&self) -> &Path {
        &self.0
    }

    /// Create a new, empty directory whose name is unique to this process. Fails with the I/O error of the creation, or
    /// with `AlreadyExists` when 128 names were taken.
    pub fn create() -> Result<Self, std::io::Error> {
        for _ in 0..128 {
            let id = NEXT_INVOCATION.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!("gust-slang-{}-{id}", std::process::id()));
            if let Some(directory) = Self::try_create(path)? {
                return Ok(directory);
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "could not reserve a Slang temporary directory after 128 attempts",
        ))
    }

    fn try_create(path: PathBuf) -> Result<Option<Self>, std::io::Error> {
        match fs::create_dir(&path) {
            Ok(()) => Ok(Some(Self(path))),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => Ok(None),
            Err(error) => Err(error),
        }
    }
}

#[cfg(feature = "slang-runtime")]
impl Drop for TemporaryDirectory {
    fn drop(&mut self) {
        // Only this exclusively created child is owned; never remove a collided path.
        // Cleanup is best effort and runs on every return path, including I/O errors.
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Write the Slang source of `kernel` to `path`. Fails with [`Error::Io`] when the file cannot be written.
///
/// ```
/// use gust::gpu_module;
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
/// let path = std::env::temp_dir().join(format!("gust-doc-write-source-{}.slang", std::process::id()));
/// gust::slang::write_source(&ops::double::DESCRIPTOR, &path)?;
/// assert_eq!(std::fs::read_to_string(&path)?, ops::double::DESCRIPTOR.slang_source);
/// std::fs::remove_file(&path)?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn write_source(kernel: &KernelDescriptor, path: impl AsRef<Path>) -> Result<(), Error> {
    fs::write(path, kernel.slang_source).map_err(Error::Io)
}

#[cfg(feature = "slang-runtime")]
#[cfg_attr(docsrs, doc(cfg(feature = "slang-runtime")))]
/// Machine-readable record of whether the installed Slang compiler can emit a
/// target. Capability claims must follow this evidence, not assumption.
#[derive(Clone, Debug, PartialEq, Eq)]
#[doc(hidden)]
pub struct TargetProbe {
    /// The probed target.
    pub target: Target,
    /// Whether `slangc` compiled the known-good probe kernel to this target.
    pub supported: bool,
    /// Evidence: a success marker, or the compiler diagnostic on failure.
    pub detail: String,
}

#[cfg(feature = "slang-runtime")]
/// A minimal, known-good compute kernel used only to probe target capability.
const PROBE_KERNEL: &str = concat!(
    "[shader(\"compute\")]\n",
    "[numthreads(1, 1, 1)]\n",
    "void gpu_probe_entry(uint3 id : SV_DispatchThreadID) {}\n",
);

#[cfg(feature = "slang-runtime")]
#[cfg_attr(docsrs, doc(cfg(feature = "slang-runtime")))]
/// Probe whether `slangc` can emit `target` by compiling a known-good kernel.
///
/// This is capability evidence, not a correctness test: it records whether the
/// target is supported and, if not, why, so downstream claims can cite it.
#[doc(hidden)]
pub fn probe(target: Target) -> TargetProbe {
    match compile_source(PROBE_KERNEL, "gpu_probe_entry", target) {
        Ok(_) => TargetProbe {
            target,
            supported: true,
            detail: "compiled".to_string(),
        },
        Err(error) => TargetProbe {
            target,
            supported: false,
            detail: error.to_string(),
        },
    }
}

#[cfg(test)]
mod tests;
