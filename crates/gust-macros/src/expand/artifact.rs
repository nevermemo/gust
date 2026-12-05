//! The expansion's side of precompiled artifacts (M4, D45) and export mode (D46).
//!
//! For every kernel the macro computes the content key of its clean Slang text ([`content_key`]), looks for the
//! artifact pair `gust-artifacts/<key>.wgsl` and `gust-artifacts/<key>.wgsl.reflection.json` under the expanding
//! crate's `CARGO_MANIFEST_DIR` ([`lookup`]), and embeds a complete pair with `include_bytes!` and `include_str!`
//! ([`artifact_tokens`]). The emitted paths are `concat!(env!("CARGO_MANIFEST_DIR"), "/gust-artifacts/..")`, so the
//! build machine's directory never enters the expansion and a Windows path with backslashes and spaces needs no
//! escaping. `gust-artifacts/manifest.json` is included once per module expansion when it exists
//! ([`manifest_tokens`]), so that cargo tracks it and re-expands the crate when it changes.
//!
//! Export mode (`GUST_EXPORT_DIR` set and non-empty) additionally writes, under
//! `<GUST_EXPORT_DIR>/<CARGO_PKG_NAME>/`, the clean text as `<key>.slang` (exact bytes) and `<key>.kernel.json`
//! ([`KernelRecord::json`], schema 1; schema 2 for a `par_for!` call; schema 3 only for a kernel whose shape is not
//! `grid`, which no expansion produces yet). The records hold what `cargo gust build` needs to rebuild the kernel's
//! `KernelDescriptor` without a compiler: module, name, entry point, workgroup size, the parameters with kind, access,
//! binding and the complete element layout tree, and the source file with its line table. They never hold CPU twin
//! text (D45): [`write_records`] refuses a record that does.
//!
//! A `grid` body built for the GPU also has a split variant (m11.g4a): the same Slang plus one hidden uniform. It has a
//! key of its own, from its own text ([`content_key`] of the body's entry point and the variant's text), and its
//! artifact pair is looked up under that key like any other and embedded in the variant's descriptor when it is there
//! (m11.psplit-a, D209); a missing pair is not an error, and the launch keeps its refusal. Export mode writes the
//! variant's text and its record, schema 5 (`split_of` is the key of the body), for every such body, selected or not.
//!
//! Everything here reads the environment through [`Environment`], so tests pass their own directories instead of
//! changing the process environment.

use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
};

use proc_macro2::{Span, TokenStream};
use quote::quote;
use syn::ext::IdentExt as _;

use crate::{
    diagnostics::{self, Code},
    fusion::{Access, REPORT_DIRECTORY_SUFFIX},
    slang::LineRecord,
};

/// The directory of a kernel crate that holds its committed artifacts.
const DIRECTORY: &str = "gust-artifacts";

/// The manifest of that directory.
const MANIFEST: &str = "manifest.json";

/// The version of the `kernel.json` layout of a `#[gpu_module]` module or `#[gpu_fn]` function: it carries the kernel's
/// `source`.
const SCHEMA: u64 = 1;

/// The version of the `kernel.json` layout of a `par_for!` call (R1.1 M5): the same record without `source`, so equal
/// bodies at two call sites write the same bytes, plus one [`SiteRecord`] sidecar per call site.
const SITE_SCHEMA: u64 = 2;

/// The version of the `kernel.json` layout of a kernel whose shape is not `grid` (mx.k, D89): schema 2's grammar
/// (`source` optional: present for a `#[gpu_module]` module or `#[gpu_fn]` function, absent for a `par_for!` call) plus
/// `shape`. The number moves so that a reader of schema 1 and 2 refuses the record instead of reading a pixel kernel as
/// `grid`. A `grid` kernel keeps schema 1 or 2 and has no `shape` key, byte for byte.
const SHAPE_SCHEMA: u64 = 3;

/// The version of the `kernel.json` layout of a body that needs a capability or is a variant (M8, D139): schema 3's
/// grammar (`shape` present when the shape is not `grid`) plus `requires` and `variant`. A reader of schema 1 to 3
/// refuses it instead of reading a subgroup body as portable. A body with neither keeps the schema of its kind.
const VARIANT_SCHEMA: u64 = 4;

/// The version of the `kernel.json` layout of a split variant (m11.psplit-a, D209): schema 4's grammar plus a required
/// `split_of`, the key of the body the record is the split of. A reader of schema 1 to 4 refuses it instead of reading
/// the split as a kernel of its own. Written only for the split of a `grid` body; every other record keeps its bytes.
const SPLIT_SCHEMA: u64 = 5;

/// The version of the `kernel.json` layout of the kernel of a `gpu_batch!` stage (m14.pfsibS): schema 5's grammar (with
/// `split_of` only for the stage's split) plus a `reach` on each storage parameter, what the stage does to that buffer.
/// A reader of schema 1 to 5 refuses it instead of reading a stage's kernel as a plain one. Written only for a kernel
/// whose parameters carry a `reach`, so every other record keeps its bytes.
const REACH_SCHEMA: u64 = 6;

/// The version of the `kernel.json` layout of a body whose line table names more than one Rust file (m14.g1map):
/// schema 6's grammar (`reach` optional, `requires` and `variant` always present) plus `source.files`, the recorded path
/// of each file with the body's own first, and a fourth number in each `source.lines` entry, the index of the line's
/// file in `source.files`. Then `source.lines` is the whole table. A reader of schema 1 to 6 refuses it instead of
/// reading a shared module's lines as the body's own file's. Written only for such a body, so every other record keeps
/// its bytes. The name `debug_sites` is kept for a later site table of the debug tools (`sites` means the call sites of a
/// `par_for!` record in the reader); no key is reserved for it here.
const FILES_SCHEMA: u64 = 7;

/// What the expansion reads from the process environment.
#[derive(Clone, Debug, Default)]
pub(crate) struct Environment {
    /// `CARGO_MANIFEST_DIR`: the expanding crate.
    pub manifest_dir: Option<PathBuf>,
    /// `GUST_EXPORT_DIR`, when set and non-empty: export mode.
    pub export_dir: Option<PathBuf>,
    /// `CARGO_PKG_NAME`: names the record directory.
    pub package: Option<String>,
    /// The file rustc reports for the module, in place of the span's own. `from_process` leaves it unset (the span
    /// knows its file); the fallback spans of a unit test have none, so a test that needs a source file sets this.
    pub reported_file: Option<String>,
}

impl Environment {
    pub(crate) fn from_process() -> Self {
        let variable = |name: &str| std::env::var_os(name).filter(|value| !value.is_empty());
        Self {
            manifest_dir: variable("CARGO_MANIFEST_DIR").map(PathBuf::from),
            export_dir: variable("GUST_EXPORT_DIR").map(PathBuf::from),
            package: variable("CARGO_PKG_NAME").and_then(|name| name.into_string().ok()),
            reported_file: None,
        }
    }

    /// The directory that export mode writes this crate's records to, `None` outside export mode. A package name
    /// that is not a plain cargo name is refused: it names a directory, so it must not climb out of the export
    /// directory.
    pub(super) fn record_directory(&self) -> Result<Option<PathBuf>, String> {
        let Some(export) = &self.export_dir else {
            return Ok(None);
        };
        match self.package.as_deref() {
            Some(package)
                if !package.is_empty()
                    && package
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_')) =>
            {
                Ok(Some(export.join(package)))
            }
            _ => Err(
                "gust: GUST_EXPORT_DIR is set but CARGO_PKG_NAME is missing or is not a plain package name, so the record directory cannot be named"
                    .to_owned(),
            ),
        }
    }

    /// Writes the report file of one `gpu_batch!` block (`cargo gust fusion` reads it) into `<export>/<package>.fusion/`,
    /// a sibling of the record directory, so that the readers of the records never see it. Nothing happens outside
    /// export mode and for a package name that cannot be one (every kernel of the package reports that). The file is
    /// named by the batch, the line of the call and the report itself: the same block expanded again (a library and a
    /// test target) writes the same file, and a block that differs writes another.
    pub(crate) fn write_report(
        &self,
        batch: &str,
        call_line: u32,
        json: &str,
    ) -> Result<(), String> {
        let Ok(Some(records)) = self.record_directory() else {
            return Ok(());
        };
        let mut name = records.file_name().unwrap_or_default().to_os_string();
        name.push(REPORT_DIRECTORY_SUFFIX);
        let directory = records.with_file_name(name);
        fs::create_dir_all(&directory).map_err(|error| {
            format!(
                "gust: export mode could not create `{}`: {error}",
                directory.display()
            )
        })?;
        let path = directory.join(format!(
            "{}.json",
            content_key(
                &format!(
                    "{batch}:{}:{call_line}",
                    self.reported_file.as_deref().unwrap_or_default()
                ),
                json
            )
        ));
        match write_once(&path, json.as_bytes()) {
            Ok(None) => Ok(()),
            Ok(Some(_)) => Err(format!(
                "gust: two reports of one batch share the file `{}` (a hash collision); this is a bug in gust-macros",
                path.display()
            )),
            Err(error) => Err(format!(
                "gust: export mode could not write `{}`: {error}",
                path.display()
            )),
        }
    }
}

/// The key of a kernel's artifacts: FNV-1a 64 over the entry point, one NUL byte and the clean Slang text exactly as
/// the macro holds it (no `#line` directives, no line-ending normalisation), as 16 lower-case hex digits.
///
/// This is a byte-for-byte copy of `gust::artifact::content_key`; both crates assert the same golden strings
/// (`expand::artifact::tests::the_key_matches_the_golden_values` and `gust::artifact::tests`). The macro cannot call
/// the original: `gust` depends on this crate.
pub(crate) fn content_key(entry_point: &str, clean_slang: &str) -> String {
    let hash = [entry_point.as_bytes(), &[0], clean_slang.as_bytes()]
        .iter()
        .flat_map(|part| part.iter())
        .fold(0xcbf29ce484222325_u64, |hash, byte| {
            (hash ^ u64::from(*byte)).wrapping_mul(0x100000001b3)
        });
    format!("{hash:016x}")
}

/// What `gust-artifacts/` holds for one key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Lookup {
    /// Neither file exists (or there is no manifest directory to look in).
    Absent,
    /// Both files exist.
    Present,
    /// Exactly one exists: `left` is that file and `missing` the other, both relative to the crate. Outside export
    /// mode this is an error, never a silent absent pair; export mode treats it as absent so that `cargo gust build`
    /// can write the pair again.
    Incomplete { left: String, missing: String },
}

/// The file name of the WGSL artifact of `key`.
fn wgsl_name(key: &str) -> String {
    format!("{key}.wgsl")
}

/// The file name of the reflection JSON that belongs to the WGSL artifact of `key`.
fn reflection_name(key: &str) -> String {
    format!("{key}.wgsl.reflection.json")
}

/// A path inside `gust-artifacts/`, as the emitted `concat!` appends it to `CARGO_MANIFEST_DIR` and as messages name
/// it: always `/`, never a machine path.
fn relative_path(name: &str) -> String {
    format!("{DIRECTORY}/{name}")
}

fn is_file(directory: &Path, name: &str) -> bool {
    fs::metadata(directory.join(DIRECTORY).join(name)).is_ok_and(|metadata| metadata.is_file())
}

/// Looks for the artifact pair of `key` in the crate at `manifest_dir`.
pub(super) fn lookup(manifest_dir: Option<&Path>, key: &str) -> Lookup {
    let Some(directory) = manifest_dir else {
        return Lookup::Absent;
    };
    let (wgsl, reflection) = (wgsl_name(key), reflection_name(key));
    match (is_file(directory, &wgsl), is_file(directory, &reflection)) {
        (true, true) => Lookup::Present,
        (false, false) => Lookup::Absent,
        (true, false) => Lookup::Incomplete {
            left: relative_path(&wgsl),
            missing: relative_path(&reflection),
        },
        (false, true) => Lookup::Incomplete {
            left: relative_path(&reflection),
            missing: relative_path(&wgsl),
        },
    }
}

/// Whether the crate at `manifest_dir` has `gust-artifacts/manifest.json`.
pub(super) fn manifest_present(manifest_dir: Option<&Path>) -> bool {
    manifest_dir.is_some_and(|directory| is_file(directory, MANIFEST))
}

/// The `include_bytes!` or `include_str!` argument for a file of `gust-artifacts/`: the crate's own directory, read
/// by the compiler, plus a literal tail.
fn embedded_path(name: &str) -> TokenStream {
    let tail = format!("/{}", relative_path(name));
    quote!(::core::concat!(::core::env!("CARGO_MANIFEST_DIR"), #tail))
}

/// The `artifacts:` field of a kernel descriptor: the one-element slice for a complete pair, `&[]` otherwise.
pub(super) fn artifact_tokens(key: &str, lookup: &Lookup) -> TokenStream {
    if *lookup != Lookup::Present {
        return quote!(&[]);
    }
    let bytes = embedded_path(&wgsl_name(key));
    let reflection = embedded_path(&reflection_name(key));
    quote! {
        &[::gust::Artifact::new(
            ::gust::Format::Wgsl,
            #key,
            ::core::include_bytes!(#bytes),
            ::core::include_str!(#reflection),
        )]
    }
}

/// The include of `gust-artifacts/manifest.json`, one per module expansion, or nothing when the file does not exist.
/// Its only purpose is that cargo tracks the file: any change to the manifest re-expands the module.
pub(super) fn manifest_tokens(present: bool) -> TokenStream {
    if !present {
        return TokenStream::new();
    }
    let path = embedded_path(MANIFEST);
    quote! {
        const _: &[::core::primitive::u8] = ::core::include_bytes!(#path);
    }
}

/// A coded `compile_error!` at `span`, for the failures of the build directory (a half pair, an export write, a
/// package name). It is an item, not a `syn::Error`, because the expansion goes on and the kernel stays usable.
pub(super) fn error_item(code: Code, span: Span, message: &str) -> TokenStream {
    diagnostics::error_at(code, span, message).to_compile_error()
}

/// The message of the half-pair error ([`Code::HalfArtifactPair`]). It must work: `cargo gust build` expands this
/// crate too (in export mode, which treats a half pair as absent), so the way out is to delete the file that is left
/// and build again.
pub(super) fn incomplete_message(left: &str, missing: &str) -> String {
    format!(
        "gust: this kernel has half of its precompiled artifact pair: `{missing}` is missing. Delete the file that is left, `{left}`, then run `cargo gust build` to write both files again"
    )
}

// ---- layouts ----

/// The size, alignment and field structure of one element type: a `gust::TypeLayout`. Its stride is its size: the
/// macro describes only layouts that are whole multiples of their alignment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Layout {
    name: String,
    size: u32,
    alignment: u32,
    kind: LayoutKind,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum LayoutKind {
    /// `u32`, `i32` or `f32`.
    Scalar(&'static str),
    /// `count` (2 or 4) scalars of one kind: `Vec2`, `Vec4`, `IVec2`, `IVec4`, `UVec2`, `UVec4`.
    Vector {
        scalar: &'static str,
        count: u32,
    },
    /// A square column-major `f32` matrix (`Mat2`, `Mat4`): `cols` columns of `rows` scalars, `column_stride` bytes
    /// apart.
    Matrix {
        scalar: &'static str,
        rows: u32,
        cols: u32,
        column_stride: u32,
    },
    /// `[T; count]`: `count` elements end to end (the element's stride is its size), with the alignment of the element
    /// (m9.pa). The element is never an array (GUST-E0217 refuses it before any layout is written).
    Array {
        element: Box<Layout>,
        count: u32,
    },
    Struct(Vec<LayoutField>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct LayoutField {
    name: String,
    offset: u32,
    layout: Layout,
}

/// How deep a struct may nest before the layout is given up (a recursive struct is a Rust error, but the macro runs
/// before that error is found).
const MAX_NESTING: usize = 32;

/// The rules a record states for a resource element: the three `gust::ShaderLayoutRules` a kernel descriptor uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Rules {
    /// Scalars and padding-free structs of them, alignment 4.
    StorageV1,
    /// A storage element that holds a vector or a matrix: the alignment of each field, no padding.
    StorageV2,
    /// A constant buffer's element (`Uniform<T>`): structs rounded up to 16 (D57, D80).
    Std140V1,
    /// A 2-D texture (mx.t3, D91): the element is the texel type, and the layout record carries the texture facts.
    TextureV1,
}

impl Rules {
    /// The spelling in the record's `layout.rules`.
    fn name(self) -> &'static str {
        match self {
            Self::StorageV1 => "storage_v1",
            Self::StorageV2 => "storage_v2",
            Self::Std140V1 => "std140_v1",
            Self::TextureV1 => "texture_v1",
        }
    }
}

/// The layout of a resource's element and the rules it follows: a `gust::ResourceLayout`. The element stride is the
/// element's size (the stride of a storage element, the size of a constant buffer's).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ResourceLayout {
    pub rules: Rules,
    element: Layout,
    /// The facts of a texture parameter (`texture_v1` rules only).
    texture: Option<TextureRecord>,
}

/// The `TextureLayout` of a texture parameter, as a record spells it (D91): the format's WebGPU name (`None` for a
/// sampled texture), the access and the sample class. The dimension is always `2d`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct TextureRecord {
    pub format: Option<&'static str>,
    pub access: &'static str,
    pub class: &'static str,
}

/// The layout of a texture parameter: the texel type `texel` (a scalar or a 2- or 4-wide vector spelling) as the element,
/// and the texture facts. `None` when `texel` is not a spelling [`element_layout`] describes.
pub(super) fn texture_resource(
    texel: &syn::Type,
    texture: TextureRecord,
) -> Option<ResourceLayout> {
    let element = element_layout(texel, &HashMap::new())?;
    Some(ResourceLayout {
        rules: Rules::TextureV1,
        element,
        texture: Some(texture),
    })
}

/// The layout of a storage parameter's element type, with `StorageV1` rules when the element holds no vector and no
/// matrix and `StorageV2` rules when it does (the choice the descriptor makes at run time with `is_storage_v1`), or
/// `None` when [`element_layout`] cannot describe the type.
pub(super) fn storage_resource(
    element: &syn::Type,
    structs: &HashMap<String, &syn::ItemStruct>,
) -> Option<ResourceLayout> {
    let element = element_layout(element, structs)?;
    let rules = if element.holds_math_type() {
        Rules::StorageV2
    } else {
        Rules::StorageV1
    };
    Some(ResourceLayout {
        rules,
        element,
        texture: None,
    })
}

/// The layout of a uniform parameter's element type: `Std140V1`, from the numbers of [`crate::uniform::std140_struct`],
/// which are the ones the `const` assertions of the expansion make rustc check against the real type (D80). `None`
/// when the element is not a module struct whose fields are all scalars, vectors, `Mat4` or such structs (a `Mat2`
/// has no constant-buffer layout: E0205). `structs` is keyed by unraw name, as [`crate::uniform::module_structs`] is.
pub(super) fn uniform_resource(
    element: &syn::Type,
    structs: &HashMap<String, &syn::ItemStruct>,
) -> Option<ResourceLayout> {
    let element = std140_layout_at(element, structs, 0)?;
    matches!(element.kind, LayoutKind::Struct(_)).then_some(ResourceLayout {
        rules: Rules::Std140V1,
        element,
        texture: None,
    })
}

/// The StorageV1 or StorageV2 layout of a storage element type, derived from the module's own structs, or `None` when
/// the macro cannot describe the type: anything but a scalar (`u32`, `i32`, `f32` or their `uint`, `int`, `float`
/// aliases), a vector or matrix of `gust::math` that may be a buffer element (`Vec2`, `Vec4`, `IVec2`, `IVec4`,
/// `UVec2`, `UVec4`, `Mat2`, `Mat4`) or a struct of this module whose fields are such types. Structs are padding free,
/// so their offsets are the running sum of the field sizes (each at a multiple of its own alignment) and their
/// alignment is the largest field alignment, which is what the assertions the macro emits (`gpu_pod_impl`) make rustc
/// check against the real type. A struct whose fields would need padding is no layout here (the assertions reject it
/// at compile time). The layout is the macro's claim; `cargo gust build` checks it against the Slang reflection (D17)
/// and the runtime checks it again.
pub(super) fn element_layout(
    element: &syn::Type,
    structs: &HashMap<String, &syn::ItemStruct>,
) -> Option<Layout> {
    layout_at(element, structs, 0)
}

/// The name of a bare path type (one segment, no arguments, no `<T as ..>`, no leading `::`).
fn bare_name(ty: &syn::Type) -> Option<String> {
    let syn::Type::Path(path) = ty else {
        return None;
    };
    if path.qself.is_some() || path.path.leading_colon.is_some() || path.path.segments.len() != 1 {
        return None;
    }
    let segment = &path.path.segments[0];
    if !segment.arguments.is_empty() {
        return None;
    }
    Some(segment.ident.unraw().to_string())
}

/// The layout of a scalar, vector or matrix spelling that may be a buffer element, `None` for anything else (a struct,
/// the 3-wide types, an unknown name).
fn leaf_layout(name: &str) -> Option<Layout> {
    let scalar = |canonical: &'static str| {
        Some(Layout {
            name: canonical.to_owned(),
            size: 4,
            alignment: 4,
            kind: LayoutKind::Scalar(canonical),
        })
    };
    match name {
        "f32" | "float" => return scalar("f32"),
        "i32" | "int" => return scalar("i32"),
        "u32" | "uint" => return scalar("u32"),
        _ => {}
    }
    let math = crate::math_types::math_type(name).filter(|math| math.buffer)?;
    let width = u32::try_from(crate::math_types::width(math)).ok()?;
    let kind = if math.matrix {
        LayoutKind::Matrix {
            scalar: "f32",
            rows: width,
            cols: width,
            // Columns are `rows`-wide vectors packed one after the other: the size is `cols` column strides.
            column_stride: math.size.checked_div(width)?,
        }
    } else {
        LayoutKind::Vector {
            scalar: if name.starts_with('I') {
                "i32"
            } else if name.starts_with('U') {
                "u32"
            } else {
                "f32"
            },
            count: width,
        }
    };
    Some(Layout {
        name: name.to_owned(),
        size: math.size,
        alignment: math.alignment,
        kind,
    })
}

fn layout_at(
    ty: &syn::Type,
    structs: &HashMap<String, &syn::ItemStruct>,
    depth: usize,
) -> Option<Layout> {
    if depth > MAX_NESTING {
        return None;
    }
    if let syn::Type::Array(array) = ty {
        let count = crate::slang::array_length_literal(&array.len)?;
        let element = layout_at(&array.elem, structs, depth + 1)?;
        // An array of arrays is no element of a `GpuPod` array (E0217); no layout is written, so the record says null.
        if matches!(element.kind, LayoutKind::Array { .. }) || element.alignment == 0 {
            return None;
        }
        return Some(Layout {
            name: "array".to_owned(),
            size: element.size.checked_mul(count)?,
            alignment: element.alignment,
            kind: LayoutKind::Array {
                element: Box::new(element),
                count,
            },
        });
    }
    let name = bare_name(ty)?;
    if let Some(leaf) = leaf_layout(&name) {
        return Some(leaf);
    }
    let syn::Fields::Named(fields) = &structs.get(&name)?.fields else {
        return None;
    };
    let mut offset = 0_u32;
    let mut alignment = 1_u32;
    let mut described = Vec::new();
    for field in &fields.named {
        let layout = layout_at(&field.ty, structs, depth + 1)?;
        // No padding: a field sits at the sum of the sizes before it, and that must be where its alignment puts it.
        if layout.alignment == 0 || !offset.is_multiple_of(layout.alignment) {
            return None;
        }
        alignment = alignment.max(layout.alignment);
        let size = layout.size;
        described.push(LayoutField {
            name: crate::slang::emit_ident(field.ident.as_ref()?),
            offset,
            layout,
        });
        offset = offset.checked_add(size)?;
    }
    if described.is_empty() || !offset.is_multiple_of(alignment) {
        return None;
    }
    Some(Layout {
        name,
        size: offset,
        alignment,
        kind: LayoutKind::Struct(described),
    })
}

/// [`element_layout`] for a constant buffer. `Mat2` is no field of one (its column stride is 16 in a constant buffer
/// and 8 in Rust).
fn std140_layout_at(
    ty: &syn::Type,
    structs: &HashMap<String, &syn::ItemStruct>,
    depth: usize,
) -> Option<Layout> {
    if depth > MAX_NESTING {
        return None;
    }
    let syn::Type::Path(path) = ty else {
        return None;
    };
    let name = path.path.get_ident()?.unraw().to_string();
    if let Some(leaf) = leaf_layout(&name) {
        return (name != "Mat2").then_some(leaf);
    }
    let item = structs.get(&name)?;
    let syn::Fields::Named(fields) = &item.fields else {
        return None;
    };
    let model = crate::uniform::std140_struct(item, structs, 0)?;
    if fields.named.is_empty() || model.offsets.len() != fields.named.len() {
        return None;
    }
    let mut described = Vec::new();
    for (index, field) in fields.named.iter().enumerate() {
        let layout = std140_layout_at(&field.ty, structs, depth + 1)?;
        // The model's numbers and the field's own agree, or the macro describes nothing.
        if model.sizes[index] != layout.size {
            return None;
        }
        described.push(LayoutField {
            name: crate::slang::emit_ident(field.ident.as_ref()?),
            offset: model.offsets[index],
            layout,
        });
    }
    Some(Layout {
        name,
        size: model.size,
        alignment: model.alignment,
        kind: LayoutKind::Struct(described),
    })
}

impl Layout {
    /// Whether a vector or a matrix is this layout or is inside it.
    fn holds_math_type(&self) -> bool {
        match &self.kind {
            LayoutKind::Scalar(_) => false,
            LayoutKind::Vector { .. } | LayoutKind::Matrix { .. } => true,
            LayoutKind::Array { element, .. } => element.holds_math_type(),
            LayoutKind::Struct(fields) => fields.iter().any(|field| field.layout.holds_math_type()),
        }
    }

    fn json(&self) -> Json {
        let mut members = vec![
            ("name", Json::string(&self.name)),
            ("size", Json::Number(self.size.into())),
            ("alignment", Json::Number(self.alignment.into())),
            ("stride", Json::Number(self.size.into())),
        ];
        match &self.kind {
            LayoutKind::Scalar(scalar) => {
                members.push(("kind", Json::string("scalar")));
                members.push(("scalar", Json::string(scalar)));
            }
            LayoutKind::Vector { scalar, count } => {
                members.push(("kind", Json::string("vector")));
                members.push(("scalar", Json::string(scalar)));
                members.push(("count", Json::Number((*count).into())));
            }
            LayoutKind::Matrix {
                scalar,
                rows,
                cols,
                column_stride,
            } => {
                members.push(("kind", Json::string("matrix")));
                members.push(("scalar", Json::string(scalar)));
                members.push(("rows", Json::Number((*rows).into())));
                members.push(("cols", Json::Number((*cols).into())));
                members.push(("column_stride", Json::Number((*column_stride).into())));
            }
            LayoutKind::Array { element, count } => {
                members.push(("kind", Json::string("array")));
                members.push(("count", Json::Number((*count).into())));
                members.push(("element", element.json()));
            }
            LayoutKind::Struct(fields) => {
                members.push(("kind", Json::string("struct")));
                members.push((
                    "fields",
                    Json::Array(
                        fields
                            .iter()
                            .map(|field| {
                                Json::object(vec![
                                    ("name", Json::string(&field.name)),
                                    ("offset", Json::Number(field.offset.into())),
                                    ("type", field.layout.json()),
                                ])
                            })
                            .collect(),
                    ),
                ));
            }
        }
        Json::object(members)
    }
}

// ---- the kernel record ----

/// One parameter of a kernel as the record holds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ParameterRecord {
    pub name: String,
    pub rust_type: String,
    /// `invocation`, `storage`, `uniform`, `value`, `texture` or `sampler`.
    pub kind: &'static str,
    /// `read_only`, `read_write` or `not_applicable`.
    pub access: &'static str,
    /// The binding in descriptor set 0; `None` for a parameter without a resource.
    pub binding: Option<u32>,
    /// The element layout of a storage or uniform parameter; `None` for other parameters and for an element type the
    /// macro cannot describe (a storage or uniform parameter with no layout: `cargo gust build` fills it from the Slang
    /// reflection and lists the parameter as `export_unchecked` in the manifest).
    pub layout: Option<ResourceLayout>,
}

/// The record of the hidden uniform of a split variant at `binding` of group 0, as
/// `gust::KernelDescriptor::__gust_launch_base_parameter` describes it: `__gust_launch_base`, a `__GustLaunchBase`
/// uniform, read only, `std140_v1` rules, a struct of four `u32` (`x`, `y`, `z`, `pad`) of 16 bytes.
pub(super) fn launch_base_parameter(binding: u32) -> ParameterRecord {
    let word = || Layout {
        name: "u32".to_owned(),
        size: 4,
        alignment: 4,
        kind: LayoutKind::Scalar("u32"),
    };
    let field = |name: &str, offset| LayoutField {
        name: name.to_owned(),
        offset,
        layout: word(),
    };
    ParameterRecord {
        name: "__gust_launch_base".to_owned(),
        rust_type: "__GustLaunchBase".to_owned(),
        kind: "uniform",
        access: "read_only",
        binding: Some(binding),
        layout: Some(ResourceLayout {
            rules: Rules::Std140V1,
            element: Layout {
                name: "__GustLaunchBase".to_owned(),
                size: 16,
                alignment: 16,
                kind: LayoutKind::Struct(vec![
                    field("x", 0),
                    field("y", 4),
                    field("z", 8),
                    field("pad", 12),
                ]),
            },
            texture: None,
        }),
    }
}

/// What `<key>.kernel.json` (schema 1) says about one kernel.
pub(super) struct KernelRecord<'a> {
    pub key: &'a str,
    pub module: &'a str,
    pub name: &'a str,
    pub entry_point: &'a str,
    pub workgroup_size: [u32; 3],
    pub parameters: &'a [ParameterRecord],
    /// The recorded source file (see `recorded_path`); empty when unknown, in which case the line table is empty too.
    pub file: &'a str,
    pub lines: &'a [LineRecord],
    /// The recorded paths of the files `lines` names, the body's own first, when it names more than one; empty for
    /// every body from one file. A record with some is schema 7 and its `lines` are the whole table.
    pub files: &'a [String],
    /// The name of the kernel's shape when it is not `grid` (`None` for every kernel today). A record with a shape is
    /// schema 3 and carries the `shape` key; one without keeps the schema of its kind.
    pub shape: Option<&'a str>,
    /// What a variant or a capability-bound body adds (M8, D139); `None` for every body with an empty `requires`
    /// that is not a variant, whose record keeps the schema of its kind, byte for byte.
    pub variant: Option<VariantRecord<'a>>,
    /// The key of the body this record is the split variant of (m11.psplit-a, D209); `None` for every body. A record
    /// with one is schema 5; its `requires` and `variant` are the body's own.
    pub split_of: Option<&'a str>,
    /// What the kernel of a stage of a `gpu_batch!` does to each of its buffers, by the parameter's name (m14.pfsibS);
    /// `None` for every other kernel. A record with one is schema 6 and has a `reach` on each storage parameter.
    pub reach: Option<&'a [(String, Access)]>,
}

/// The two keys of a schema 4 record (M8, D139).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct VariantRecord<'a> {
    /// The capabilities the body needs, by name, in the order of `gust::capability::Capability::ALL`.
    pub requires: &'a [&'a str],
    /// The name of the variant function; `""` for the kernel's own body.
    pub variant: &'a str,
}

impl KernelRecord<'_> {
    /// The record as JSON text: schema 1, keys sorted, two-space indentation, LF line ends, a final newline, and no
    /// timestamp or machine path, so the same kernel always gives the same bytes.
    ///
    /// Keys: `schema`, `key`, `module`, `name`, `entry_point`, `workgroup_size` (three numbers), `parameters` (each
    /// with `name`, `rust_type`, `kind`, `access`, `binding` (`{"group": 0, "binding": n}` or null) and `layout`: null,
    /// or `{"rules": <rules>, "element_stride": n, "element": <layout>}` with `<rules>` one of `storage_v1`,
    /// `storage_v2` (a storage element that holds a vector or a matrix) and `std140_v1` (a uniform)), and `source`
    /// (`file` and `lines`, each line `[slang_start, slang_end, rust_line]`). A `<layout>` is `name`, `size`,
    /// `alignment`, `stride`, `kind` (`scalar` with `scalar`; `vector` with `scalar` and `count`; `matrix` with
    /// `scalar`, `rows`, `cols` and `column_stride`; or `struct` with `fields`: `name`, `offset`, `type` with the
    /// nested `<layout>`). A record whose layouts are all scalars and structs of them with `storage_v1` rules is the
    /// same bytes it was before vectors and uniforms had layouts. A record whose `shape` is set (mx.k) is schema 3 and
    /// has one more key, `shape` (the shape's name); the record of a `grid` kernel has none. A record whose `variant`
    /// is set (M8, D139) is schema 4 and has two more keys: `requires` (the capability names) and `variant` (the
    /// variant function's name, `""` for the kernel's own body).
    pub(super) fn json(&self) -> String {
        self.write_json(SCHEMA, true)
    }

    /// The record of a `par_for!` call (schema 2): every key of [`KernelRecord::json`] except `source`. The origin of
    /// the call sites is in their [`SiteRecord`]s, so the bytes depend on the clean Slang and the entry point only and
    /// two equal bodies write the same record.
    pub(super) fn json_without_source(&self) -> String {
        self.write_json(SITE_SCHEMA, false)
    }

    fn write_json(&self, schema: u64, with_source: bool) -> String {
        let reaches = self.reach.is_some();
        // Schema 7. A later site table of the debug tools is to be named `debug_sites` here, not `sites`, which is
        // the reader's word for the call sites of a `par_for!` record; nothing is reserved for it yet.
        let several_files = with_source && !self.files.is_empty();
        let schema = if several_files {
            FILES_SCHEMA
        } else if reaches {
            REACH_SCHEMA
        } else if self.split_of.is_some() {
            SPLIT_SCHEMA
        } else if self.variant.is_some() {
            VARIANT_SCHEMA
        } else if self.shape.is_some() {
            SHAPE_SCHEMA
        } else {
            schema
        };
        let parameters = self
            .parameters
            .iter()
            .map(|parameter| {
                let layout = parameter.layout.as_ref().map_or(Json::Null, |layout| {
                    let mut members = vec![
                        ("rules", Json::string(layout.rules.name())),
                        ("element_stride", Json::Number(layout.element.size.into())),
                        ("element", layout.element.json()),
                    ];
                    if let Some(texture) = &layout.texture {
                        members.push((
                            "texture",
                            Json::object(vec![
                                ("access", Json::string(texture.access)),
                                ("class", Json::string(texture.class)),
                                ("dimension", Json::string("2d")),
                                ("format", texture.format.map_or(Json::Null, Json::string)),
                            ]),
                        ));
                    }
                    Json::object(members)
                });
                let binding = parameter.binding.map_or(Json::Null, |binding| {
                    Json::object(vec![
                        ("group", Json::Number(0)),
                        ("binding", Json::Number(binding.into())),
                    ])
                });
                let mut members = vec![
                    ("name", Json::string(&parameter.name)),
                    ("rust_type", Json::string(&parameter.rust_type)),
                    ("kind", Json::string(parameter.kind)),
                    ("access", Json::string(parameter.access)),
                    ("binding", binding),
                    ("layout", layout),
                ];
                // Every storage parameter of a stage's kernel has a `reach`; a buffer the stage's facts do not name is
                // one it does not touch.
                let reach = self
                    .reach
                    .filter(|_| parameter.kind == "storage")
                    .map(|facts| {
                        facts
                            .iter()
                            .find(|(name, _)| *name == parameter.name)
                            .map_or_else(Access::default, |(_, access)| *access)
                    });
                if let Some(reach) = reach {
                    members.push((
                        "reach",
                        Json::object(vec![
                            ("read", Json::string(reach.read.name())),
                            ("write", Json::string(reach.write.name())),
                        ]),
                    ));
                }
                Json::object(members)
            })
            .collect();
        let [x, y, z] = self.workgroup_size;
        let mut members = vec![
            ("schema", Json::Number(schema)),
            ("key", Json::string(self.key)),
            ("module", Json::string(self.module)),
            ("name", Json::string(self.name)),
            ("entry_point", Json::string(self.entry_point)),
            (
                "workgroup_size",
                Json::Array(vec![
                    Json::Number(x.into()),
                    Json::Number(y.into()),
                    Json::Number(z.into()),
                ]),
            ),
            ("parameters", Json::Array(parameters)),
        ];
        if let Some(shape) = self.shape {
            members.push(("shape", Json::string(shape)));
        }
        if let Some(variant) = self.variant {
            members.push((
                "requires",
                Json::Array(
                    variant
                        .requires
                        .iter()
                        .map(|name| Json::string(name))
                        .collect(),
                ),
            ));
            members.push(("variant", Json::string(variant.variant)));
        } else if reaches || several_files {
            // Schema 6 and 7 have both keys, empty for a plain body (as schema 5 does for a split).
            members.push(("requires", Json::Array(Vec::new())));
            members.push(("variant", Json::string("")));
        }
        if let Some(owner) = self.split_of {
            members.push(("split_of", Json::string(owner)));
        }
        if with_source {
            let mut source = vec![
                ("file", Json::string(self.file)),
                ("lines", lines_json(self.lines, several_files)),
            ];
            if several_files {
                source.push((
                    "files",
                    Json::Array(self.files.iter().map(|file| Json::string(file)).collect()),
                ));
            }
            members.push(("source", Json::object(source)));
        }
        render(Json::object(members))
    }
}

/// A line table as JSON: one `[slang_start, slang_end, rust_line]` triple per record of the body's own file, or, with
/// `with_files` (schema 7), one `[slang_start, slang_end, rust_line, file]` entry per record of the whole table.
fn lines_json(lines: &[LineRecord], with_files: bool) -> Json {
    Json::Array(
        lines
            .iter()
            // A table without a file list is one file's: a record of another file has nowhere to name it.
            .filter(|line| with_files || line.file == 0)
            .map(|line| {
                let mut entry = vec![
                    Json::Number(line.slang_start.into()),
                    Json::Number(line.slang_end.into()),
                    Json::Number(line.rust_line.into()),
                ];
                if with_files {
                    entry.push(Json::Number(line.file.into()));
                }
                Json::Array(entry)
            })
            .collect(),
    )
}

/// A document as text: sorted keys, two-space indentation, LF line ends and a final newline.
fn render(document: Json) -> String {
    let mut text = String::new();
    document.write(&mut text, 0);
    text.push('\n');
    text
}

/// What `<key>.<site16>.site.json` (schema 2) says about one `par_for!` call: where its body is in the Rust source and
/// which Slang lines came from which Rust lines (R1.1 M5). It is written beside the kernel record, whose bytes do not
/// depend on it, so two calls with equal bodies share one record and one artifact and keep a line table each (D33).
pub(super) struct SiteRecord<'a> {
    pub key: &'a str,
    /// The recorded source file (see `recorded_path`); empty when unknown, in which case the line table is empty too.
    pub file: &'a str,
    pub lines: &'a [LineRecord],
}

impl SiteRecord<'_> {
    /// The sidecar as JSON text: schema 2, keys sorted (`file`, `key`, `lines`, `schema`), two-space indentation, LF
    /// line ends, a final newline.
    pub(super) fn json(&self) -> String {
        render(Json::object(vec![
            ("schema", Json::Number(SITE_SCHEMA)),
            ("key", Json::string(self.key)),
            ("file", Json::string(self.file)),
            // The sidecar of a call site names one file: a `par_for!` body cannot reach a shared module.
            ("lines", lines_json(self.lines, false)),
        ]))
    }
}

/// The 16 lower-case hex digits that tell the call sites of one body apart: FNV-1a 64 over the recorded file, one NUL
/// byte and the decimal first line of the call. The file is the relative one `recorded_path` gives, so the name does
/// not depend on the build machine's directory, and the line is the call's, so moving other code does not matter to a
/// call that stays where it is. Two calls on one line of one file with equal bodies share a name, and so a sidecar: their
/// bytes must be equal too (see [`write_site_records`]).
pub(super) fn site_hash(file: &str, call_line: u32) -> String {
    let line = call_line.to_string();
    let hash = [file.as_bytes(), &[0], line.as_bytes()]
        .iter()
        .flat_map(|part| part.iter())
        .fold(0xcbf29ce484222325_u64, |hash, byte| {
            (hash ^ u64::from(*byte)).wrapping_mul(0x100000001b3)
        });
    format!("{hash:016x}")
}

/// The file name of a call site's sidecar.
pub(super) fn site_file_name(key: &str, file: &str, call_line: u32) -> String {
    format!("{key}.{}.site.json", site_hash(file, call_line))
}

// ---- export ----

/// Text that belongs to a CPU twin or to the dual build (D26, D45). A record is the compiler's input, so none of it
/// may appear in one. These are the forms the items `cpu_twin_items` emits take (in source and in token-stream
/// spelling): the `cfg` that gates them, the paths into `gust::cpu`, and the `__gpu_` and `__gust_` names, which the
/// validator reserves (E0901), so no user identifier can match them.
///
/// The list holds no bare `gust_dual` or `CpuDevice`: those are valid user identifiers (a local, a helper, a struct),
/// and a record of such a kernel would be refused as "a bug in gust-macros". Every entry here is a form that no
/// identifier can spell: it has a path into `gust::cpu`, a `cfg` call, or a reserved prefix. Choice (D45 follow-up):
/// the guard is tightened rather than the names reserved, because reserving `CpuDevice` and `gust_dual` would reject
/// programs that are valid today for a leak that these forms already catch.
pub(crate) const TWIN_TEXT: &[&str] = &[
    "cfg(any(test, gust_dual))",
    "cfg (any (test , gust_dual))",
    "cfg(gust_dual)",
    "cfg (gust_dual)",
    "gust::cpu::",
    "gust :: cpu ::",
    "__gpu_typecheck_",
    "__gust_call",
    "__gust_id",
];

/// The first piece of CPU twin text in `text`, if any.
fn twin_text(text: &str) -> Option<&'static str> {
    TWIN_TEXT
        .iter()
        .copied()
        .find(|marker| text.contains(marker))
}

/// Writes `<key>.slang` (the clean text, exact bytes) and `<key>.kernel.json` into `directory`, creating it. A record
/// that holds CPU twin text is refused before anything is written. A file that already exists with other bytes is kept
/// and refused: two kernels of the package have one key (R4.4); an identical rewrite is fine. The error names the path
/// or both kernels.
pub(super) fn write_records(
    directory: &Path,
    key: &str,
    slang: &str,
    json: &str,
) -> Result<(), String> {
    write_files(directory, key, slang, json, None)
}

/// [`write_records`] for a `par_for!` call (schema 2): the same two files, whose bytes do not depend on the call site,
/// and the sidecar `site_name` holding `site_json`, which does. The sidecar goes through [`write_once`] like the rest:
/// the same call expanded again (a library and a binary target) writes the same bytes, and two calls that share a
/// name but not the bytes (two calls on one line of one file, equal bodies, different line tables) are refused with a
/// message that says so.
pub(super) fn write_site_records(
    directory: &Path,
    key: &str,
    slang: &str,
    json: &str,
    site_name: &str,
    site_json: &str,
) -> Result<(), String> {
    write_files(directory, key, slang, json, Some((site_name, site_json)))
}

fn write_files(
    directory: &Path,
    key: &str,
    slang: &str,
    json: &str,
    site: Option<(&str, &str)>,
) -> Result<(), String> {
    let site_text = site.map_or("", |(_, text)| text);
    for (what, text) in [
        ("the Slang text", slang),
        ("the kernel record", json),
        ("the site record", site_text),
    ] {
        if let Some(marker) = twin_text(text) {
            return Err(format!(
                "gust: {what} of kernel `{key}` contains CPU twin text (`{marker}`); records never hold a twin (D45). This is a bug in gust-macros"
            ));
        }
    }
    fs::create_dir_all(directory).map_err(|error| {
        format!(
            "gust: export mode could not create `{}`: {error}",
            directory.display()
        )
    })?;
    for (name, text) in [
        (format!("{key}.slang"), slang),
        (format!("{key}.kernel.json"), json),
    ] {
        let is_record = name.ends_with(".kernel.json");
        let path = directory.join(name);
        let existing = write_once(&path, text.as_bytes()).map_err(|error| {
            format!(
                "gust: export mode could not write `{}`: {error}",
                path.display()
            )
        })?;
        if existing.is_some() {
            // Two stages of one key whose records differ only in what they do to a buffer (`reach`) are one record
            // with the more conservative fact (m14.pfsibS, ruling 3): never refused. The first record stays as written;
            // a stage with a larger reach adds its own file beside it, and `cargo gust` joins them when it reads.
            if is_record && add_reach(directory, key, &path, text)? {
                continue;
            }
            let old = fs::read_to_string(directory.join(format!("{key}.kernel.json"))).ok();
            return Err(collision_message(
                key,
                record_name(json).as_deref(),
                old.as_deref().and_then(record_name).as_deref(),
                path.extension()
                    .is_some_and(|extension| extension == "slang"),
            ));
        }
    }
    if let Some((name, text)) = site {
        let path = directory.join(name);
        let existing = write_once(&path, text.as_bytes()).map_err(|error| {
            format!(
                "gust: export mode could not write `{}`: {error}",
                path.display()
            )
        })?;
        if existing.is_some() {
            return Err(format!(
                "gust: two `par_for!` calls with equal bodies start on the same line of the same file but have different line tables, so they would share the site record `{name}`. This happens when one `macro_rules!` definition expands the call twice (the expansions share the line of the call inside the definition): change the body of one of them, or move the call out of the macro into a function that the macro calls. This is a known limitation (docs/DIAGNOSTICS.md, GUST-E0712)"
            ));
        }
    }
    Ok(())
}

/// The start of each `reach` block of a record, up to the read word.
const REACH_BLOCK: &str = "\"reach\": {\n        \"read\": \"";
/// What stands between the read word and the write word.
const REACH_BETWEEN: &str = "\",\n        \"write\": \"";

/// Walks the `reach` blocks of a record's text: the text with each block's words replaced by `replace(index, read,
/// write)`, and the words found, in order.
fn reach_blocks(
    json: &str,
    replace: &dyn Fn(usize, &str, &str) -> (String, String),
) -> (String, Vec<(String, String)>) {
    let mut text = String::new();
    let mut found = Vec::new();
    let mut rest = json;
    while let Some(at) = rest.find(REACH_BLOCK) {
        let start = at + REACH_BLOCK.len();
        text.push_str(&rest[..start]);
        rest = &rest[start..];
        let words = rest.find('"').and_then(|read_end| {
            let after = rest[read_end..].strip_prefix(REACH_BETWEEN)?;
            let write_end = after.find('"')?;
            Some((read_end, write_end, after))
        });
        let Some((read_end, write_end, after)) = words else {
            break;
        };
        let (read, write) = (&rest[..read_end], &after[..write_end]);
        let (new_read, new_write) = replace(found.len(), read, write);
        found.push((read.to_owned(), write.to_owned()));
        text.push_str(&new_read);
        text.push_str(REACH_BETWEEN);
        text.push_str(&new_write);
        rest = &after[write_end..];
    }
    text.push_str(rest);
    (text, found)
}

/// The order of the reach words: `none` < `own` < `any`; a word that is none of them is read as `any`.
fn reach_rank(word: &str) -> u8 {
    match word {
        "none" => 0,
        "own" => 1,
        _ => 2,
    }
}

/// Whether every direction of `new` is no larger than the same direction of `old`.
fn reach_within(new: &[(String, String)], old: &[(String, String)]) -> bool {
    new.iter()
        .zip(old)
        .all(|((new_read, new_write), (read, write))| {
            reach_rank(new_read) <= reach_rank(read) && reach_rank(new_write) <= reach_rank(write)
        })
}

/// The name of the file that holds the reach of one more stage of the key: `<key>.<16 hex digits>.reach.json`, the
/// digits a hash of the words of that reach.
fn reach_file_name(key: &str, words: &[(String, String)]) -> String {
    let text: Vec<String> = words
        .iter()
        .map(|(read, write)| format!("{read}/{write}"))
        .collect();
    format!("{key}.{}.reach.json", content_key("reach", &text.join(";")))
}

/// The record `path` already holds and `new` is the record of another stage of the same key. When the two differ only
/// in their `reach`, `Ok(true)`: nothing is rewritten (a file that two processes rewrite can lose one update), the first
/// record stays as it is, and a `new` that reaches further in some direction is written once to a file of its own,
/// named by the hash of its reach, which `cargo gust` joins with the record when it reads the directory. When they
/// differ in anything else `Ok(false)`. Only the join of the record and the files is the same whatever the order of the
/// stages (the set of files depends on which stage linked the record first), and parallel expansions never write one
/// name with two contents.
fn add_reach(directory: &Path, key: &str, path: &Path, new: &str) -> Result<bool, String> {
    let neutral = |_: usize, _: &str, _: &str| ("none".to_owned(), "none".to_owned());
    let (neutral_new, new_words) = reach_blocks(new, &neutral);
    if new_words.is_empty() {
        return Ok(false);
    }
    let current = fs::read_to_string(path).map_err(|error| {
        format!(
            "gust: export mode could not read `{}`: {error}",
            path.display()
        )
    })?;
    let (neutral_current, words) = reach_blocks(&current, &neutral);
    if neutral_current != neutral_new || words.len() != new_words.len() {
        return Ok(false);
    }
    if reach_within(&new_words, &words) {
        return Ok(true);
    }
    let extra = directory.join(reach_file_name(key, &new_words));
    let existing = retrying(|| write_once(&extra, new.as_bytes())).map_err(|error| {
        format!(
            "gust: export mode could not write `{}`: {error}",
            extra.display()
        )
    })?;
    match existing {
        None => Ok(true),
        Some(_) => Err(format!(
            "gust: `{}` holds another record than the stage that names it (the hash of its reach collided)",
            extra.display()
        )),
    }
}

/// Runs `action` up to four times while it fails with an I/O error (a scanner or an indexer that holds the file for a
/// moment makes a create or a rename fail on Windows), pausing a little between tries.
fn retrying<T>(mut action: impl FnMut() -> std::io::Result<T>) -> std::io::Result<T> {
    let mut tries = 0;
    loop {
        match action() {
            Ok(value) => return Ok(value),
            Err(error) if tries < 3 => {
                let _ = error;
                tries += 1;
                std::thread::sleep(std::time::Duration::from_millis(25 * tries));
            }
            Err(error) => return Err(error),
        }
    }
}

/// Creates `path` with `bytes` unless it exists. `Ok(None)` when the file was created or already holds exactly
/// `bytes` (the same kernel expanded again, for example in a library and a binary target); `Ok(Some(old))` when it
/// holds other bytes, which it keeps.
///
/// Every file in a record directory is new for the run (the directory is named by a per-run nonce), so another
/// content under one key means two kernels of the package share that key (R4.4). The file appears complete or not
/// at all: it is written beside the target and hard linked into place, so a parallel expansion that finds it can
/// compare it without seeing a half-written file.
/// Where hard links are not available (FAT, exFAT) the fallback is a plain write, which is neither exclusive nor atomic.
fn write_once(path: &Path, bytes: &[u8]) -> std::io::Result<Option<Vec<u8>>> {
    use std::sync::atomic::{AtomicU32, Ordering};
    static NEXT: AtomicU32 = AtomicU32::new(0);
    let file_name = path
        .file_name()
        .map_or_else(String::new, |name| name.to_string_lossy().into_owned());
    let temporary = path.with_file_name(format!(
        ".{file_name}.{}.{}.tmp",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::write(&temporary, bytes)?;
    let linked = fs::hard_link(&temporary, path);
    // If this fails the dot-prefixed `.tmp` file stays; `cargo gust` ignores such files when it reads the records.
    let _ = fs::remove_file(&temporary);
    match linked {
        Ok(()) => Ok(None),
        Err(link_error) => match fs::read(path) {
            Ok(existing) if existing == bytes => Ok(None),
            Ok(existing) => Ok(Some(existing)),
            // The path is there but cannot be read (a directory): that is the error to report.
            Err(read_error) if link_error.kind() == std::io::ErrorKind::AlreadyExists => {
                Err(read_error)
            }
            // Hard links are not available here and nothing is in the way: write the file directly.
            Err(_) => fs::write(path, bytes).map(|()| None),
        },
    }
}

/// `module::name` of a record's JSON text, read without a JSON parser (the writer is ours: keys sorted, two-space
/// indentation, so the top-level `module` and `name` start their lines), or `None` when it cannot be read.
fn record_name(json: &str) -> Option<String> {
    let value = |key: &str| {
        let marker = format!("\n  \"{key}\": \"");
        let start = json.find(&marker)? + marker.len();
        let length = json[start..].find('"')?;
        Some(json[start..start + length].to_owned())
    };
    Some(format!("{}::{}", value("module")?, value("name")?))
}

/// The message of the duplicate-key error ([`Code::ExportWriteFailed`]).
fn collision_message(
    key: &str,
    new: Option<&str>,
    old: Option<&str>,
    slang_differs: bool,
) -> String {
    let name = |kernel: Option<&str>| {
        kernel.map_or_else(
            || "a kernel whose name could not be read".to_owned(),
            |kernel| format!("`{kernel}`"),
        )
    };
    let (new, old) = (name(new), name(old));
    if slang_differs {
        format!(
            "gust: kernels {new} and {old} have the same artifact key {key} but different Slang text: the 64-bit FNV-1a keys collided (R4.4). Change the text of one of the kernels"
        )
    } else {
        format!(
            "gust: kernels {new} and {old} have the same entry point and Slang text, so they would share the artifact key {key} (R4.4). Rename one of the kernels"
        )
    }
}

// ---- a small JSON writer ----

/// JSON for the record. std only: the macro's dependency allow-list is fixed. Objects are sorted by key when written,
/// so the order members were added in never reaches the output.
enum Json {
    Null,
    Number(u64),
    String(String),
    Array(Vec<Json>),
    Object(Vec<(&'static str, Json)>),
}

impl Json {
    fn string(text: &str) -> Self {
        Self::String(text.to_owned())
    }

    fn object(members: Vec<(&'static str, Json)>) -> Self {
        Self::Object(members)
    }

    fn write(&self, out: &mut String, indent: usize) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Number(number) => out.push_str(&number.to_string()),
            Self::String(text) => write_string(out, text),
            Self::Array(items) if items.is_empty() => out.push_str("[]"),
            // Numbers stay on one line: a workgroup size or one line-table entry.
            Self::Array(items) if items.iter().all(|item| matches!(item, Self::Number(_))) => {
                out.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        out.push_str(", ");
                    }
                    item.write(out, indent);
                }
                out.push(']');
            }
            Self::Array(items) => {
                out.push_str("[\n");
                for (index, item) in items.iter().enumerate() {
                    out.push_str(&"  ".repeat(indent + 1));
                    item.write(out, indent + 1);
                    out.push_str(if index + 1 < items.len() { ",\n" } else { "\n" });
                }
                out.push_str(&"  ".repeat(indent));
                out.push(']');
            }
            Self::Object(members) if members.is_empty() => out.push_str("{}"),
            Self::Object(members) => {
                let mut sorted: Vec<&(&'static str, Json)> = members.iter().collect();
                sorted.sort_by(|a, b| a.0.cmp(b.0));
                out.push_str("{\n");
                for (index, (key, value)) in sorted
                    .iter()
                    .map(|member| (member.0, &member.1))
                    .enumerate()
                {
                    out.push_str(&"  ".repeat(indent + 1));
                    write_string(out, key);
                    out.push_str(": ");
                    value.write(out, indent + 1);
                    out.push_str(if index + 1 < sorted.len() {
                        ",\n"
                    } else {
                        "\n"
                    });
                }
                out.push_str(&"  ".repeat(indent));
                out.push('}');
            }
        }
    }
}

/// A JSON string literal: `"`, `\` and control characters escaped, everything else as UTF-8.
fn write_string(out: &mut String, text: &str) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if u32::from(c) < 0x20 => out.push_str(&format!("\\u{:04x}", u32::from(c))),
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
#[path = "artifact_tests.rs"]
pub(super) mod tests;
