//! The kernel records the `#[gpu_module]` macro writes in export mode (D46), and the `KernelDescriptor` the tool
//! rebuilds from them.
//!
//! For every kernel the macro writes `<key>.slang` (the clean Slang text, exact bytes) and `<key>.kernel.json`
//! (schema 1, schema 2 for a `par_for!` call, or schema 3 for a kernel whose shape is not `grid`) under
//! `<GUST_EXPORT_DIR>/<CARGO_PKG_NAME>/`. The JSON holds what the tool needs to rebuild the
//! descriptor without a compiler: `schema`, `key`, `module`, `name`, `entry_point`, `workgroup_size` (three numbers),
//! `parameters` (each `name`, `rust_type`, `kind` of `invocation`, `storage`, `uniform`, `value`, `texture` or
//! `sampler`, `access` of
//! `read_only`, `read_write` or `not_applicable`, `binding` as `{"group": 0, "binding": n}` or null, and `layout`:
//! null or `{"rules": <rules>, "element_stride": n, "element": <layout>}` with `<rules>` of `storage_v1`,
//! `storage_v2`, `std140_v1` or `texture_v1`) and `source` (`file`, and `lines` as `[slang_start, slang_end, rust_line]`
//! triples). A `texture_v1` layout (mx.t3, D91) is a texture parameter's: its `element` is the texel type, and it has one
//! more key, `texture`: `access` of `sampled`, `read_write` or `write_only`, `class` of `f32`, `u32` or `i32`,
//! `dimension` of `2d` and `format` (a `gust::texture::Format` name such as `r32float`, null for a sampled texture). A
//! sampler has no layout.
//! A `<layout>` is `name`, `size`, `alignment`, `stride`, `kind` (`scalar` with `scalar` of `u32`, `i32` or `f32`;
//! `vector` with `scalar` and `count`; `matrix` with `scalar`, `rows`, `cols` and `column_stride`; or `struct` with
//! `fields` of `name`, `offset` and a nested `type`), the same numbers as a `gust::TypeLayout`. Unknown keys are
//! ignored; a missing or mistyped one is an error that names its path.
//!
//! The macro writes a layout for a storage element (`storage_v1`, or `storage_v2` when it holds a vector or a matrix)
//! and for a uniform (`std140_v1`) whenever it can describe the type from the module's own syntax (m7.lv). A reader
//! from before that slice knows only `storage_v1` and refuses the other two with `unknown layout rules`, which names
//! the parameter's path; a record that has only `storage_v1` layouts is byte for byte what it was.
//!
//! Schema 2 (R1.1 M5, slice m7.p) is the record of a `par_for!` call: the same keys without `source`, because one body
//! can stand at any number of call sites and the record must not depend on them. Each call site writes a sidecar
//! `<key>.<site16>.site.json` (`schema` 2, `key`, `file`, `lines` as above). The reader takes a schema 2 record's
//! `file` and `lines` from its call sites: [`Record::sites`] holds them all, sorted by (file, first Rust line), and the
//! descriptor it builds has the origin of the first.
//!
//! Schema 3 (mx.k, D89) is schema 2's grammar plus an optional `shape` (`grid` or `pixel`; absent means `grid`), and
//! the macro writes it only for a kernel whose shape is not `grid`: a `grid` kernel keeps schema 1 (a `#[gpu_module]`
//! module or function) or schema 2 (a `par_for!` call), byte for byte. `source` is optional in schema 3: a record that
//! has one is read like schema 1, one that has none like schema 2, with its call sites in sidecars. The number moves so
//! that a reader of schemas 1 and 2 refuses a non-grid record instead of reading it as `grid`; this reader also refuses
//! a `shape` in a record that says schema 1 or 2.
//!
//! Schema 4 (M8, D139) is schema 3's grammar plus two required keys, `requires` (an array of capability names, in the
//! order of `gust::capability::Capability::ALL`, none twice, none unknown to this tool; a record that spells them in
//! another order is refused, never sorted) and `variant` (the name of the
//! variant function, `""` for the kernel's own body). The macro writes it only for a body that needs a capability or is a
//! variant, so every other body keeps schema 1, 2 or 3 byte for byte and reads as `requires: []`, `variant: ""`. `name`
//! is the kernel's for every body of a kernel; `entry_point`, and with it the key, is the body's own. A schema 4 record
//! that names neither a capability nor a variant is refused (the writer never makes one), and so is `requires` or
//! `variant` in a record that says schema 1, 2 or 3: the number is what keeps an older reader from reading a subgroup
//! body as the portable one. A kernel's bodies are the records with one (`module`, `name`); the export groups them
//! ([`crate::export`]) and the manifest lists them ([`crate::manifest`], schema 3).
//!
//! Schema 5 (m11.psplit-a, D209) is schema 4's grammar plus one required key, `split_of`: the 16 hex digits of the key of
//! the body the record is the split variant of (the same Slang plus the hidden `__gust_launch_base` uniform, which lets a
//! launch past the device's per-dimension workgroup limit run as pieces). The macro writes it only for such a split,
//! beside every `grid` body's own record; every other record keeps its bytes. `module`, `name`, `entry_point`,
//! `requires` and `variant` are the body's own (both keys are always present, empty for a plain body), `key` is the
//! split's own, from its own text, and `parameters` are the body's plus the hidden uniform, last, as
//! `KernelDescriptor::__gust_launch_base_parameter` describes it; the reader refuses a record whose last parameter
//! differs. A split is not a body: the export leaves it out of the `variants` lists ([`crate::export::variant_lists`]) and the
//! manifest says `split_of` on its entry. `split_of` in a record of schema 1 to 4 is refused, as is a schema 5 record
//! without it, or whose `split_of` is its own key.
//!
//! Schema 6 (m14.pfsibS) is the record of the kernel of a `gpu_batch!` stage: schema 5's grammar (`requires` and
//! `variant` required, `shape` and `source` optional) with `split_of` optional (a stage's own body has none, its split
//! has the body's key), plus an optional `reach` on each storage parameter: `{"read": r, "write": w}`, each of `none`,
//! `own` (only at the invocation's own index) or `any`, what the macro could show about how the stage reads and writes
//! that buffer. The reader refuses `reach` by name in a record of schema 1 to 5, on a parameter that is not a storage
//! buffer, and a schema 6 record that names none (the writer never makes one), as it does for the other keys that
//! belong to one number: the number is what keeps an older reader from reading a stage's kernel as a plain one. Every
//! other unknown key is ignored, as the grammar above says, and the manifest does not carry `reach`. A body split under
//! schema 6 copies the body's `reach`. Two records of one key (equal text) may differ in `reach`: [`crate::export::dedupe`]
//! keeps one, with the more conservative reach per parameter and direction.

use std::{fs, path::Path};

use gust::{
    Access, FileLine, KernelDescriptor, LineSpan, ParameterDescriptor, ParameterKind,
    ResourceBinding, ResourceLayout, ScalarKind, ShaderLayoutRules, Shape, SourceFiles,
    SourceOrigin, StructFieldLayout, TextureAccess, TextureDimension, TextureLayout, TypeLayout,
    TypeLayoutKind,
    artifact::content_key,
    capability::Capability,
    texture::{Format, SampleClass},
};

use crate::{
    json::{self, Json},
    sha256::sha256_hex,
};

/// The schema of a record that carries its own `source`: a `#[gpu_module]` module or `#[gpu_fn]` function.
pub(crate) const RECORD_SCHEMA: u32 = 1;
/// The schema of a `par_for!` record and of its sidecars: no `source` in the record, one sidecar per call site.
pub(crate) const SITE_RECORD_SCHEMA: u32 = 2;
/// The schema of a record whose kernel has a shape other than `grid` (mx.k): schema 2's grammar plus `shape`.
pub(crate) const SHAPE_RECORD_SCHEMA: u32 = 3;
/// The schema of a record whose body needs a capability or is a variant (M8, D139): schema 3's grammar plus `requires`
/// and `variant`.
pub(crate) const VARIANT_RECORD_SCHEMA: u32 = 4;
/// The schema of the record of a split variant (m11.psplit-a, D209): schema 4's grammar plus `split_of`.
pub(crate) const SPLIT_RECORD_SCHEMA: u32 = 5;
/// The schema of the record of a batch stage's kernel (m14.pfsibS): schema 5's grammar, with `split_of` optional, plus
/// `reach` on the storage parameters.
pub(crate) const REACH_RECORD_SCHEMA: u32 = 6;
/// The schema of the record of a body whose line table names more than one Rust file (m14.g1map): schema 6's grammar
/// (`reach` optional, `requires` and `variant` present) plus `source.files` and a fourth number, the file, in each
/// `source.lines` entry. Written only for such a body.
pub(crate) const FILES_RECORD_SCHEMA: u32 = 7;
/// Every record schema this tool reads (`RECORD_SCHEMA` of D89 is this set).
pub(crate) const RECORD_SCHEMAS: [u32; 7] = [
    RECORD_SCHEMA,
    SITE_RECORD_SCHEMA,
    SHAPE_RECORD_SCHEMA,
    VARIANT_RECORD_SCHEMA,
    SPLIT_RECORD_SCHEMA,
    REACH_RECORD_SCHEMA,
    FILES_RECORD_SCHEMA,
];

/// The suffix of the file that holds a record's JSON.
pub(crate) const JSON_SUFFIX: &str = ".kernel.json";
/// The suffix of the file that holds a record's clean Slang text.
pub(crate) const SLANG_SUFFIX: &str = ".slang";
/// The suffix of a call site's sidecar: `<key>.<16 hex digits>.site.json`.
pub(crate) const SITE_SUFFIX: &str = ".site.json";

/// The suffix of the file a further stage of one key adds beside its record: `<key>.<16 hex digits>.reach.json`, a
/// record of the same key that differs from it only in `reach` (m14.pfsibS). The reader joins it with the record.
pub(crate) const REACH_SUFFIX: &str = ".reach.json";

/// One collected kernel: its record plus the clean Slang text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Record {
    /// [`content_key`] of the entry point and the clean text, as 16 lower-case hex digits.
    pub(crate) key: String,
    pub(crate) module: String,
    pub(crate) name: String,
    pub(crate) entry_point: String,
    /// The kernel's shape: `grid` when the record has no `shape` (schemas 1 and 2, and a schema 3 record without one).
    pub(crate) shape: Shape,
    /// The capabilities this body needs, in the order of `Capability::ALL`, none twice. Empty for a record of schema 1
    /// to 3 and for a portable body.
    pub(crate) requires: Vec<Capability>,
    /// The name of the variant function this record is, or `""` for the kernel's own body (every record of schema 1 to
    /// 3). `name` is the kernel's for all of its bodies.
    pub(crate) variant: String,
    /// The key of the body this record is the split variant of (schema 5, m11.psplit-a, D209); `None` for a body. A
    /// split is not a body: it has the body's `module`, `name`, `entry_point`, `requires` and `variant`, a key of its
    /// own from its own Slang text, and the body's parameters plus the hidden `__gust_launch_base` uniform.
    pub(crate) split_of: Option<String>,
    pub(crate) workgroup_size: [u32; 3],
    pub(crate) parameters: Vec<ParameterRecord>,
    /// The recorded Rust source file (relative, `/` separators); empty when unknown. For a schema 2 record: the
    /// file of its first call site.
    pub(crate) file: String,
    /// `[slang_start, slang_end, rust_line]`. For a schema 2 record: the lines of its first call site. For a schema 7
    /// record: the lines of `file` only, as in every other schema; the whole table is `file_table`.
    pub(crate) lines: Vec<[u32; 3]>,
    /// The whole line table of a schema 7 record, which names more than one file; `None` for every other record.
    pub(crate) file_table: Option<FileTable>,
    /// The clean Slang text, byte for byte.
    pub(crate) slang: String,
    /// The call sites of a schema 2 record, sorted by (file, first Rust line); empty for schema 1. The origin of the
    /// record is `sites[0]`.
    pub(crate) sites: Vec<Site>,
}

/// The line table of a body from several Rust files (schema 7), as the record states it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FileTable {
    /// The recorded paths, the body's own (`Record::file`) first; at least two.
    pub(crate) files: Vec<String>,
    /// `[slang_start, slang_end, rust_line, file]`, the whole table, `file` an index into `files`.
    pub(crate) lines: Vec<[u32; 4]>,
}

/// One call site of a `par_for!` body: the source file of the call and the line table of its copy of the body.
/// A call site is one file's: schema 2 has no file list (a `par_for!` body cannot reach a shared module).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Site {
    pub(crate) file: String,
    pub(crate) lines: Vec<[u32; 3]>,
}

impl Site {
    /// The first Rust line of the copy of the body (the smallest non-zero line of its table; 0 when there is none).
    fn first_line(&self) -> u32 {
        self.lines
            .iter()
            .map(|line| line[2])
            .filter(|line| *line > 0)
            .min()
            .unwrap_or(0)
    }

    /// Read a sidecar from its text; `key` is the key of the record it must belong to.
    fn parse(json_text: &str, key: &str) -> Result<Self, String> {
        let root = json::parse(json_text)?;
        if root.field("schema", "site")?.as_u32() != Some(SITE_RECORD_SCHEMA) {
            return Err(format!(
                "site: unsupported schema (a site record is schema {SITE_RECORD_SCHEMA})"
            ));
        }
        let found = string(&root, "key", "site")?;
        if found != key {
            return Err(format!(
                "site: key `{found}` is not the key of its kernel record (`{key}`)"
            ));
        }
        Ok(Self {
            file: string(&root, "file", "site")?,
            lines: parse_lines(array(&root, "lines", "site")?, "site.lines")?,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParameterRecord {
    pub(crate) name: String,
    pub(crate) rust_type: String,
    pub(crate) kind: ParameterKind,
    pub(crate) access: Access,
    /// `(group, binding)`.
    pub(crate) binding: Option<(u32, u32)>,
    pub(crate) layout: Option<ResourceRecord>,
    /// How the stage reads and writes this buffer (schema 6, a batch stage's storage parameter); `None` for every
    /// other parameter.
    pub(crate) reach: Option<ParameterReach>,
}

/// How far a stage's accesses to one buffer reach, in the order of what they allow: `none` < `own` < `any`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Reach {
    /// Not at all.
    None,
    /// Only at the invocation's own index.
    Own,
    /// At an index the macro could not show is the own one.
    Any,
}

impl Reach {
    /// The reach named `name` in a record, or `None` for a name this tool does not know.
    fn named(name: &str) -> Option<Self> {
        match name {
            "none" => Some(Self::None),
            "own" => Some(Self::Own),
            "any" => Some(Self::Any),
            _ => None,
        }
    }
}

/// The `reach` of one storage parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ParameterReach {
    pub(crate) read: Reach,
    pub(crate) write: Reach,
}

impl Record {
    /// Join the `reach` of `other`, another stage of the same key, into this record's: per parameter by name and per
    /// direction the more conservative reading. A record that differs in anything but its `reach` is an error.
    pub(crate) fn join_reach_of(&mut self, other: &Record) -> Result<(), String> {
        // The two records must be the same but for their `reach`, so a corrupt or hand-made reach file is an error.
        let cleared = |record: &Record| {
            let mut record = record.clone();
            for parameter in &mut record.parameters {
                parameter.reach = None;
            }
            record
        };
        if cleared(self) != cleared(other) {
            return Err("it is not a record of the same kernel".to_owned());
        }
        for (mine, theirs) in self.parameters.iter_mut().zip(&other.parameters) {
            mine.reach = match (mine.reach, theirs.reach) {
                (Some(kept), Some(other)) => Some(kept.join(other)),
                (None, None) => None,
                (Some(known), None) | (None, Some(known)) => Some(known.join(ParameterReach {
                    read: Reach::Any,
                    write: Reach::Any,
                })),
            };
        }
        Ok(())
    }
}

impl ParameterReach {
    /// The more conservative of two readings of one parameter, per direction. Commutative and idempotent, so the
    /// result of joining the records of one key does not depend on their order.
    pub(crate) fn join(self, other: Self) -> Self {
        Self {
            read: self.read.max(other.read),
            write: self.write.max(other.write),
        }
    }
}

impl ParameterRecord {
    /// A storage, uniform or texture parameter without a layout: the macro could not describe its element, so the
    /// layout is filled from the reflection and the parameter is listed as `export_unchecked`.
    fn needs_fill(&self) -> bool {
        matches!(
            self.kind,
            ParameterKind::Storage | ParameterKind::Uniform | ParameterKind::Texture
        ) && self.layout.is_none()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResourceRecord {
    /// `storage_v1`, `storage_v2`, `std140_v1` or `texture_v1` (which holds the texture facts): how the descriptor
    /// declares the layout.
    pub(crate) rules: ShaderLayoutRules,
    pub(crate) element_stride: u32,
    pub(crate) element: LayoutRecord,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LayoutRecord {
    pub(crate) name: String,
    pub(crate) size: u32,
    pub(crate) alignment: u32,
    pub(crate) stride: u32,
    pub(crate) kind: LayoutKindRecord,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum LayoutKindRecord {
    Scalar(ScalarKind),
    /// `count` scalars of one kind.
    Vector {
        scalar: ScalarKind,
        count: u32,
    },
    /// A column-major `rows` by `cols` matrix whose columns are `column_stride` bytes apart.
    Matrix {
        scalar: ScalarKind,
        rows: u32,
        cols: u32,
        column_stride: u32,
    },
    /// `count` elements of `element`, end to end (m9.pa); the element is never an array.
    Array {
        element: Box<LayoutRecord>,
        count: u32,
    },
    Struct(Vec<FieldRecord>),
}

impl LayoutRecord {
    /// Whether a vector or a matrix is this layout or is inside it: such an element cannot be `StorageV1`.
    pub(crate) fn holds_math_type(&self) -> bool {
        match &self.kind {
            LayoutKindRecord::Scalar(_) => false,
            LayoutKindRecord::Vector { .. } | LayoutKindRecord::Matrix { .. } => true,
            LayoutKindRecord::Array { element, .. } => element.holds_math_type(),
            LayoutKindRecord::Struct(fields) => {
                fields.iter().any(|field| field.ty.holds_math_type())
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FieldRecord {
    pub(crate) name: String,
    pub(crate) offset: u32,
    pub(crate) ty: LayoutRecord,
}

/// The key of a kernel as the macro and the tool compute it.
pub(crate) fn key_of(entry_point: &str, slang: &str) -> String {
    format!("{:016x}", content_key(entry_point, slang))
}

impl Record {
    /// [`Record::parse_any`] without the schema.
    #[cfg(test)]
    pub(crate) fn parse(json_text: &str, slang: &str) -> Result<Self, String> {
        Self::parse_any(json_text, slang).map(|(record, _, _)| record)
    }

    /// Read a record from the text of its `.kernel.json` and its `.slang`, and give its schema and whether its call
    /// sites are in sidecars.
    ///
    /// Also checks that the stored key is the key of the entry point and the Slang text, so a `.slang` and a `.json`
    /// that belong to different kernels (two kernels whose keys collide would overwrite each other's files) are an
    /// error, not a silent mix. A record without a `source` (schema 2, or schema 3 without one) comes back without a
    /// source origin: its call sites are in its sidecars ([`read_records`] attaches the first).
    fn parse_any(json_text: &str, slang: &str) -> Result<(Self, u32, bool), String> {
        Self::parse_schemas(json_text, slang, &RECORD_SCHEMAS)
    }

    /// [`Record::parse_any`] for a reader that knows only the schemas in `accepted`: a reader from before mx.k is
    /// `[1, 2]`, and it refuses a schema 3 record (a non-grid kernel) instead of reading it as `grid`.
    fn parse_schemas(
        json_text: &str,
        slang: &str,
        accepted: &[u32],
    ) -> Result<(Self, u32, bool), String> {
        let root = json::parse(json_text)?;
        let schema = match root.field("schema", "record")?.as_u32() {
            Some(schema) if accepted.contains(&schema) => schema,
            _ => {
                return Err(format!(
                    "record: unsupported schema (this tool reads schemas {}); regenerate it with a matching gust-compute-macros",
                    schema_list(accepted)
                ));
            }
        };
        // `shape` belongs to schema 3: the number is what keeps an older reader from misreading a non-grid kernel, so
        // a record that carries one under another number is malformed, not "grid".
        // Schema 4 is schema 3's grammar plus `requires` and `variant`, so it may carry a `shape` too.
        let shape = match root.get("shape") {
            None => Shape::Grid,
            Some(_)
                if ![
                    SHAPE_RECORD_SCHEMA,
                    VARIANT_RECORD_SCHEMA,
                    SPLIT_RECORD_SCHEMA,
                    REACH_RECORD_SCHEMA,
                    FILES_RECORD_SCHEMA,
                ]
                .contains(&schema) =>
            {
                return Err(format!(
                    "record: a schema {schema} record has no `shape` (it is a schema {SHAPE_RECORD_SCHEMA} key; the number is what keeps an older reader from reading a non-grid kernel as `grid`)"
                ));
            }
            Some(value) => {
                let name = value.as_str().ok_or("record: `shape` must be a string")?;
                Shape::from_name(name).ok_or_else(|| {
                    format!("record: unknown shape `{name}` (expected `grid` or `pixel`)")
                })?
            }
        };
        let (requires, variant) = parse_variant_facts(&root, schema)?;
        let key = string(&root, "key", "record")?;
        let split_of = parse_split_of(&root, schema, &key)?;
        let entry_point = string(&root, "entry_point", "record")?;
        let expected = key_of(&entry_point, slang);
        if key != expected {
            return Err(format!(
                "record: key `{key}` is not the key of its entry point and Slang text (`{expected}`)"
            ));
        }
        let size = root.field("workgroup_size", "record")?;
        let size = size
            .as_array()
            .filter(|items| items.len() == 3)
            .ok_or("record: `workgroup_size` must be three numbers")?;
        let mut workgroup_size = [0_u32; 3];
        for (slot, item) in workgroup_size.iter_mut().zip(size) {
            *slot = item
                .as_u32()
                .ok_or("record: `workgroup_size` must be three numbers")?;
        }
        let parameters = array(&root, "parameters", "record")?
            .iter()
            .enumerate()
            .map(|(index, parameter)| {
                parse_parameter(parameter, &format!("parameters[{index}]"), schema)
            })
            .collect::<Result<Vec<_>, _>>()?;
        if schema == REACH_RECORD_SCHEMA
            && parameters.iter().all(|parameter| parameter.reach.is_none())
        {
            return Err(
                "record: a schema 6 record needs a `reach` on a storage parameter (a record with none is written as schema 1 to 5)"
                    .to_owned(),
            );
        }
        // Schema 2 never names a source; schema 3 and 4 name one or not, and then they are read like schema 1 or like
        // schema 2.
        let sited = match schema {
            SITE_RECORD_SCHEMA => true,
            SHAPE_RECORD_SCHEMA
            | VARIANT_RECORD_SCHEMA
            | SPLIT_RECORD_SCHEMA
            | REACH_RECORD_SCHEMA => root.get("source").is_none(),
            _ => false,
        };
        let mut file_table = None;
        let (file, lines) = if sited {
            // The call sites are the sidecars' business; a record that names a source would differ between two calls
            // with equal bodies, which is what schema 2 exists to avoid.
            if root.get("source").is_some() {
                return Err(
                    "record: a schema 2 record has no `source`; its call sites are in its `.site.json` files"
                        .to_owned(),
                );
            }
            (String::new(), Vec::new())
        } else {
            let source = root.field("source", "record")?;
            let file = string(source, "file", "source")?;
            if schema == FILES_RECORD_SCHEMA {
                let table = parse_file_table(source, &file)?;
                // The record's own `lines` are the own file's, as in every other schema.
                let own = table
                    .lines
                    .iter()
                    .filter(|line| line[3] == 0)
                    .map(|line| [line[0], line[1], line[2]])
                    .collect();
                file_table = Some(table);
                (file, own)
            } else {
                if source.get("files").is_some() {
                    return Err(format!(
                        "source: a schema {schema} record has no `files` (it is a schema {FILES_RECORD_SCHEMA} key; the number is what keeps an older reader from reading a body from several files as one file's)"
                    ));
                }
                (
                    file,
                    parse_lines(array(source, "lines", "source")?, "source.lines")?,
                )
            }
        };
        let record = Self {
            key,
            module: string(&root, "module", "record")?,
            name: string(&root, "name", "record")?,
            entry_point,
            shape,
            requires,
            variant,
            split_of,
            workgroup_size,
            parameters,
            file,
            lines,
            file_table,
            slang: slang.to_owned(),
            sites: Vec::new(),
        };
        if record.split_of.is_some() {
            record.check_launch_base()?;
        }
        Ok((record, schema, sited))
    }

    /// Give a record whose call sites are in sidecars (`sited`: schema 2, or schema 3 without a `source`) those sites,
    /// sorted by (file, first Rust line) with the order of the sidecars' file names breaking a tie, and take its origin
    /// from the first.
    fn with_sites(
        mut self,
        schema: u32,
        sited: bool,
        mut sites: Vec<Site>,
    ) -> Result<Self, String> {
        if !sited {
            if sites.is_empty() {
                return Ok(self);
            }
            return Err(format!(
                "record `{}` is schema {schema} with its own `source`, so it has no call sites, but a site file of its key exists",
                self.key
            ));
        }
        // A stable sort: the sites arrive in the order of the sidecars' names.
        sites.sort_by(|a, b| {
            a.file
                .cmp(&b.file)
                .then_with(|| a.first_line().cmp(&b.first_line()))
        });
        let Some(first) = sites.first() else {
            return Err(format!(
                "record `{}` is schema {schema} but has no `{}.<16 hex digits>{SITE_SUFFIX}` file: a par_for! kernel needs at least one call site",
                self.key, self.key
            ));
        };
        self.file.clone_from(&first.file);
        self.lines.clone_from(&first.lines);
        self.sites = sites;
        Ok(self)
    }

    /// `module::name`, as diagnostics and the manifest name the kernel.
    pub(crate) fn qualified_name(&self) -> String {
        format!("{}::{}", self.module, self.name)
    }

    /// `module::function` of the Rust function this body is: the variant's name for a variant, else the kernel's. Build
    /// errors name a body by it, so that two bodies of one kernel are told apart.
    pub(crate) fn body_name(&self) -> String {
        let function = if self.variant.is_empty() {
            &self.name
        } else {
            &self.variant
        };
        format!("{}::{function}", self.module)
    }

    /// Whether this record is one a macro writes as schema 4: the body needs a capability or is a variant. Such a
    /// body's kernel is listed with its variants in the manifest.
    pub(crate) fn has_variant_facts(&self) -> bool {
        !self.requires.is_empty() || !self.variant.is_empty()
    }

    /// Whether this record is the split variant of a body rather than a body (schema 5).
    pub(crate) fn is_split(&self) -> bool {
        self.split_of.is_some()
    }

    /// The last parameter of a split is the hidden uniform, described exactly as the descriptor of the macro's split
    /// describes it (`KernelDescriptor::__gust_launch_base_parameter`): the host trusts a variant only when it has
    /// that shape, so a record that says otherwise would give an artifact the host refuses at run time.
    fn check_launch_base(&self) -> Result<(), String> {
        let rebuilt = self.descriptor();
        let Some(last) = rebuilt.parameters.last() else {
            return Err("record: a split has the hidden `__gust_launch_base` uniform as its last parameter, but this one has no parameters".to_owned());
        };
        let Some(binding) = last.binding else {
            return Err(format!(
                "record: the last parameter of a split must be the hidden `__gust_launch_base` uniform with a binding, found `{}` without one",
                last.name
            ));
        };
        if *last != KernelDescriptor::__gust_launch_base_parameter(binding.binding) {
            return Err(format!(
                "record: the last parameter of a split must be the hidden `__gust_launch_base` uniform (`__GustLaunchBase`, read only, a 16 byte std140 struct of four `u32`), found `{}`",
                last.name
            ));
        }
        Ok(())
    }

    /// SHA-256 of the clean Slang text (D45), as 64 hex digits.
    pub(crate) fn clean_sha256(&self) -> String {
        sha256_hex(self.slang.as_bytes())
    }

    /// The storage and uniform parameters whose element layout the macro could not write (`layout: null`), in
    /// parameter order. The manifest lists them as `export_unchecked`.
    pub(crate) fn unchecked_parameters(&self) -> Vec<String> {
        self.parameters
            .iter()
            .filter(|parameter| parameter.needs_fill())
            .map(|parameter| parameter.name.clone())
            .collect()
    }

    /// A copy whose unchecked parameters have the layout the reflection JSON reports (see [`crate::fill`]): a storage
    /// element with `StorageV1` or `StorageV2` rules by its shape, a uniform with `Std140V1` rules. A record without
    /// unchecked parameters comes back unchanged and the JSON is not read.
    pub(crate) fn completed(&self, reflection_json: &str) -> Result<Self, String> {
        let mut completed = self.clone();
        for parameter in &mut completed.parameters {
            if !parameter.needs_fill() {
                continue;
            }
            let filled = match parameter.kind {
                ParameterKind::Uniform => {
                    crate::fill::reflected_uniform_layout(reflection_json, &parameter.name)
                }
                ParameterKind::Texture => {
                    crate::fill::reflected_texture_layout(reflection_json, &parameter.name)
                }
                _ => crate::fill::reflected_layout(reflection_json, &parameter.name),
            };
            parameter.layout =
                Some(filled.map_err(|error| format!("{}: {error}", self.qualified_name()))?);
        }
        Ok(completed)
    }

    /// Rebuild the kernel's descriptor. Strings and tables are leaked: the tool is a short-lived process and the
    /// descriptor type wants `'static` data.
    ///
    /// A storage or uniform parameter without an element layout (the macro could not describe its type) gets no
    /// resource layout: compile with this descriptor, then [`Record::completed`] and build the descriptor again to
    /// cross-check.
    pub(crate) fn descriptor(&self) -> KernelDescriptor {
        let mut parameters = Vec::with_capacity(self.parameters.len());
        for parameter in &self.parameters {
            parameters.push(ParameterDescriptor {
                name: leak(&parameter.name),
                rust_type: leak(&parameter.rust_type),
                kind: parameter.kind,
                access: parameter.access,
                resource_layout: parameter.layout.as_ref().map(|layout| ResourceLayout {
                    rules: layout.rules,
                    element: layout.element.type_layout(),
                    element_stride: layout.element_stride,
                }),
                binding: parameter
                    .binding
                    .map(|(group, binding)| ResourceBinding { group, binding }),
            });
        }
        // The origin of a schema 2 record is its first call site.
        let (file, table) = match self.sites.first() {
            Some(site) => (&site.file, &site.lines),
            None => (&self.file, &self.lines),
        };
        let lines: Vec<LineSpan> = table
            .iter()
            .map(|[slang_start, slang_end, rust_line]| LineSpan {
                slang_start: *slang_start,
                slang_end: *slang_end,
                rust_line: *rust_line,
            })
            .collect();
        // A record of schema 1 to 3 names no variant and no capability (the constructor's defaults say so), and no
        // target: the tool describes the body for the GPU. A record of schema 4 names both, and `name` stays the
        // kernel's, so every body of a kernel has one descriptor name and its own entry point and key.
        let descriptor = KernelDescriptor::new(
            leak(&self.module),
            leak(&self.name),
            leak(&self.entry_point),
            self.workgroup_size,
            Box::leak(parameters.into_boxed_slice()),
            leak(&self.slang),
        )
        .with_variant(leak(&self.variant))
        .with_requires(Box::leak(self.requires.clone().into_boxed_slice()))
        .with_shape(self.shape)
        // A record names the shape it was built as; the shapes the kernel could take are the macro's to judge and
        // are not recorded (mx.c).
        .with_compatible_shapes(Box::leak(vec![self.shape].into_boxed_slice()))
        .with_source(if file.is_empty() && lines.is_empty() {
            SourceOrigin::UNKNOWN
        } else {
            SourceOrigin {
                file: leak(file),
                lines: Box::leak(lines.into_boxed_slice()),
            }
        });
        // A body from several files also carries the whole table (m14.g1map); a call site's table never does.
        match (&self.file_table, self.sites.first()) {
            (Some(table), None) => {
                let files: Vec<&'static str> = table.files.iter().map(|path| leak(path)).collect();
                let lines: Vec<FileLine> = table
                    .lines
                    .iter()
                    .map(|[slang_start, slang_end, rust_line, file]| {
                        // The parser checked the index; the constructor is the one way to build the (non-exhaustive) type.
                        FileLine::new(
                            *slang_start,
                            *slang_end,
                            u16::try_from(*file).unwrap_or(u16::MAX),
                            *rust_line,
                        )
                    })
                    .collect();
                descriptor.with_source_files(SourceFiles::new(
                    Box::leak(files.into_boxed_slice()),
                    Box::leak(lines.into_boxed_slice()),
                ))
            }
            _ => descriptor,
        }
    }
}

/// `1, 2 and 3`: the schemas a reader knows, as its refusal names them.
fn schema_list(schemas: &[u32]) -> String {
    match schemas {
        [] => "none".to_owned(),
        [only] => only.to_string(),
        [rest @ .., last] => {
            let rest: Vec<String> = rest.iter().map(u32::to_string).collect();
            format!("{} and {last}", rest.join(", "))
        }
    }
}

/// `subgroups`: the capability names this tool knows, as the refusals of `requires` name them.
fn capability_names() -> String {
    let names: Vec<String> = Capability::ALL
        .iter()
        .map(|capability| format!("`{}`", capability.name()))
        .collect();
    names.join(", ")
}

/// A capability by its name in a record or a manifest, or the refusal that says what this tool knows. `context` names
/// the value (`record: `requires``).
fn capability_named(name: &str, context: &str) -> Result<Capability, String> {
    Capability::from_name(name).ok_or_else(|| {
        format!(
            "{context}: unknown capability `{name}` (this tool knows {})",
            capability_names()
        )
    })
}

/// The capabilities in `names`, once each and in the order of `Capability::ALL`; a name this tool does not know, or one
/// that appears twice, is an error naming `context`.
pub(crate) fn capabilities_named(names: &[Json], context: &str) -> Result<Vec<Capability>, String> {
    let mut found = Vec::new();
    for name in names {
        let name = name
            .as_str()
            .ok_or_else(|| format!("{context}: expected capability names (strings)"))?;
        let capability = capability_named(name, context)?;
        if found.contains(&capability) {
            return Err(format!("{context}: `{name}` appears twice"));
        }
        found.push(capability);
    }
    found.sort_by_key(|capability| Capability::ALL.iter().position(|known| known == capability));
    Ok(found)
}

/// The first adjacent pair of `given` that is not in the order of `known` (as it stands: `(first, second)`, where
/// `second` comes earlier in `known`), or `None` when `given` follows that order. A name `known` lacks is not compared
/// (the caller has refused it).
fn first_out_of_order<'a>(given: &[&'a str], known: &[&str]) -> Option<(&'a str, &'a str)> {
    let position = |name: &str| known.iter().position(|other| *other == name);
    given.windows(2).find_map(|pair| {
        let (first, second) = (position(pair[0])?, position(pair[1])?);
        (second < first).then_some((pair[0], pair[1]))
    })
}

/// The `requires` and `variant` of a record (schema 4), or the empty set and `""` for the schemas before it.
///
/// The keys belong to schema 4: the number is what keeps a reader of schemas 1 to 3 from reading a subgroup body as the
/// portable one, so a record that carries one under another number is malformed, not portable. A schema 4 record has
/// both and names a capability or a variant: the macro writes none that does not.
fn parse_variant_facts(root: &Json, schema: u32) -> Result<(Vec<Capability>, String), String> {
    // Schemas 5 and 6 are schema 4's grammar: a split always has both keys, and names the body's own (which may be none).
    if schema < VARIANT_RECORD_SCHEMA {
        for key in ["requires", "variant"] {
            if root.get(key).is_some() {
                return Err(format!(
                    "record: a schema {schema} record has no `{key}` (it is a schema {VARIANT_RECORD_SCHEMA} key; the number is what keeps an older reader from reading a subgroup body as the portable one)"
                ));
            }
        }
        return Ok((Vec::new(), String::new()));
    }
    let listed = array(root, "requires", "record")?;
    let requires = capabilities_named(listed, "record: `requires`")?;
    // The macro writes the names in the order of `Capability::ALL`; `capabilities_named` sorts, so a record that spells
    // them in another order is refused here rather than read as if it had been canonical.
    let given: Vec<&str> = listed.iter().filter_map(Json::as_str).collect();
    let known: Vec<&str> = Capability::ALL.iter().map(|known| known.name()).collect();
    if let Some((first, second)) = first_out_of_order(&given, &known) {
        return Err(format!(
            "record: `requires` lists `{first}` before `{second}` (the order is {})",
            capability_names()
        ));
    }
    let variant = string(root, "variant", "record")?;
    // The split of a plain body names neither, and is schema 5; a schema 4 body that names neither is never written.
    if schema == VARIANT_RECORD_SCHEMA && requires.is_empty() && variant.is_empty() {
        return Err(
            "record: schema 4 needs a capability in `requires` or a function in `variant` (a body with neither is written as schema 1, 2 or 3)"
                .to_owned(),
        );
    }
    Ok((requires, variant))
}

/// The `split_of` of a record (schema 5): the key of the body the record is the split of, 16 lower-case hex digits and
/// not the record's own. Required under schema 5, optional under schema 6 and refused under any earlier one: the number
/// is what keeps an older reader from reading a split as a kernel of its own, whose second record of one `module` and
/// `name` it would refuse.
fn parse_split_of(root: &Json, schema: u32, key: &str) -> Result<Option<String>, String> {
    let Some(found) = root.get("split_of") else {
        if schema == SPLIT_RECORD_SCHEMA {
            return Err("record: a schema 5 record needs `split_of` (the key of the body it is the split of)".to_owned());
        }
        return Ok(None);
    };
    // Schema 6 may name one (the split of a stage's body) or none (the body).
    if schema < SPLIT_RECORD_SCHEMA {
        return Err(format!(
            "record: a schema {schema} record has no `split_of` (it is a schema {SPLIT_RECORD_SCHEMA} key; the number is what keeps an older reader from reading a split variant as a kernel of its own)"
        ));
    }
    let owner = found
        .as_str()
        .ok_or("record: `split_of` must be a string")?;
    if !is_hex16(owner) {
        return Err("record: `split_of` must be 16 lower-case hex digits".to_owned());
    }
    if owner == key {
        return Err(
            "record: `split_of` is the record's own key (a split is not its own body)".to_owned(),
        );
    }
    Ok(Some(owner.to_owned()))
}

fn leak(text: &str) -> &'static str {
    Box::leak(text.to_owned().into_boxed_str())
}

impl LayoutRecord {
    fn type_layout(&self) -> TypeLayout {
        TypeLayout {
            name: leak(&self.name),
            size: self.size,
            alignment: self.alignment,
            stride: self.stride,
            kind: match &self.kind {
                LayoutKindRecord::Scalar(scalar) => TypeLayoutKind::Scalar(*scalar),
                LayoutKindRecord::Vector { scalar, count } => TypeLayoutKind::Vector {
                    scalar: *scalar,
                    count: *count,
                },
                LayoutKindRecord::Matrix {
                    scalar,
                    rows,
                    cols,
                    column_stride,
                } => TypeLayoutKind::Matrix {
                    scalar: *scalar,
                    rows: *rows,
                    cols: *cols,
                    column_stride: *column_stride,
                },
                LayoutKindRecord::Array { element, count } => TypeLayoutKind::Array {
                    element: Box::leak(Box::new(element.type_layout())),
                    count: *count,
                },
                LayoutKindRecord::Struct(fields) => {
                    let fields: Vec<StructFieldLayout> = fields
                        .iter()
                        .map(|field| StructFieldLayout {
                            name: leak(&field.name),
                            offset: field.offset,
                            ty: field.ty.type_layout(),
                        })
                        .collect();
                    TypeLayoutKind::Struct(Box::leak(fields.into_boxed_slice()))
                }
            },
        }
    }
}

fn string(value: &Json, key: &str, context: &str) -> Result<String, String> {
    value
        .field(key, context)?
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| format!("{context}: `{key}` must be a string"))
}

fn number(value: &Json, key: &str, context: &str) -> Result<u32, String> {
    value
        .field(key, context)?
        .as_u32()
        .ok_or_else(|| format!("{context}: `{key}` must be a non-negative integer"))
}

fn array<'a>(value: &'a Json, key: &str, context: &str) -> Result<&'a [Json], String> {
    value
        .field(key, context)?
        .as_array()
        .ok_or_else(|| format!("{context}: `{key}` must be an array"))
}

/// The `source.files` and four-number `source.lines` of a schema 7 record. The body's own file (`own`, the record's
/// `source.file`) is `files[0]`; there are at least two distinct files, and each line's `file` indexes the list. Whether a
/// path is fit for a `#line` directive is the compile copy's to judge (it leaves such a line unattributed), so a path is
/// only checked here for being a non-empty string.
fn parse_file_table(source: &Json, own: &str) -> Result<FileTable, String> {
    let files = array(source, "files", "source")?
        .iter()
        .enumerate()
        .map(|(index, path)| {
            path.as_str()
                .filter(|path| !path.is_empty())
                .map(str::to_owned)
                .ok_or(format!("source.files[{index}]: expected a non-empty path"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if files.len() < 2 {
        return Err(
            "source: a schema 7 record names at least two files (a body from one file is written as schema 1 to 6)"
                .to_owned(),
        );
    }
    if files[0] != own {
        return Err("source: `files[0]` must be the record's own `file`".to_owned());
    }
    for (index, path) in files.iter().enumerate() {
        if files[..index].contains(path) {
            return Err(format!("source.files[{index}]: `{path}` is listed twice"));
        }
    }
    let lines = array(source, "lines", "source")?
        .iter()
        .enumerate()
        .map(|(index, line)| {
            let context = format!("source.lines[{index}]");
            let items = line
                .as_array()
                .filter(|items| items.len() == 4)
                .ok_or(format!(
                    "{context}: expected [slang_start, slang_end, rust_line, file]"
                ))?;
            let mut numbers = [0_u32; 4];
            for (slot, item) in numbers.iter_mut().zip(items) {
                *slot = item
                    .as_u32()
                    .ok_or(format!("{context}: expected four numbers"))?;
            }
            // `FileLine::file` is a `u16`: an index above it is refused here, not clamped when the descriptor is built.
            if numbers[3] > u32::from(u16::MAX) {
                return Err(format!(
                    "{context}: file {} is above {} (the index of a file is a 16-bit number)",
                    numbers[3],
                    u16::MAX
                ));
            }
            if numbers[3] as usize >= files.len() {
                return Err(format!(
                    "{context}: file {} is not in `source.files` ({} files)",
                    numbers[3],
                    files.len()
                ));
            }
            Ok(numbers)
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(FileTable { files, lines })
}

/// The `[slang_start, slang_end, rust_line]` triples of a line table.
fn parse_lines(lines: &[Json], context: &str) -> Result<Vec<[u32; 3]>, String> {
    lines
        .iter()
        .enumerate()
        .map(|(index, line)| {
            let context = format!("{context}[{index}]");
            let triple = line
                .as_array()
                .filter(|items| items.len() == 3)
                .ok_or(format!(
                    "{context}: expected [slang_start, slang_end, rust_line]"
                ))?;
            let mut numbers = [0_u32; 3];
            for (slot, item) in numbers.iter_mut().zip(triple) {
                *slot = item
                    .as_u32()
                    .ok_or(format!("{context}: expected three numbers"))?;
            }
            Ok(numbers)
        })
        .collect()
}

fn parse_parameter(value: &Json, context: &str, schema: u32) -> Result<ParameterRecord, String> {
    let kind = match string(value, "kind", context)?.as_str() {
        "invocation" => ParameterKind::Invocation,
        "storage" => ParameterKind::Storage,
        "uniform" => ParameterKind::Uniform,
        "value" => ParameterKind::Value,
        "texture" => ParameterKind::Texture,
        "sampler" => ParameterKind::Sampler,
        other => return Err(format!("{context}: unknown parameter kind `{other}`")),
    };
    let access = match string(value, "access", context)?.as_str() {
        "read_only" => Access::ReadOnly,
        "read_write" => Access::ReadWrite,
        "not_applicable" => Access::NotApplicable,
        other => return Err(format!("{context}: unknown access `{other}`")),
    };
    let binding = value.field("binding", context)?;
    let binding = if binding.is_null() {
        None
    } else {
        let at = format!("{context}.binding");
        Some((
            number(binding, "group", &at)?,
            number(binding, "binding", &at)?,
        ))
    };
    let layout = value.field("layout", context)?;
    let layout = if layout.is_null() {
        None
    } else {
        let at = format!("{context}.layout");
        let rules = match string(layout, "rules", &at)?.as_str() {
            "storage_v1" => ShaderLayoutRules::StorageV1,
            "storage_v2" => ShaderLayoutRules::StorageV2,
            "std140_v1" => ShaderLayoutRules::Std140V1,
            "texture_v1" => ShaderLayoutRules::TextureV1(parse_texture(
                layout.field("texture", &at)?,
                &format!("{at}.texture"),
            )?),
            other => return Err(format!("{at}: unknown layout rules `{other}`")),
        };
        Some(ResourceRecord {
            rules,
            element_stride: number(layout, "element_stride", &at)?,
            element: parse_layout(layout.field("element", &at)?, &format!("{at}.element"))?,
        })
    };
    // The layout and the kind agree: a sampler has none, and a `texture_v1` layout belongs to a texture only.
    match (&layout, kind) {
        (Some(_), ParameterKind::Sampler) => {
            return Err(format!("{context}.layout: a sampler has no layout"));
        }
        (Some(ResourceRecord { rules, .. }), kind) => {
            let texture_rules = matches!(rules, ShaderLayoutRules::TextureV1(_));
            if texture_rules != (kind == ParameterKind::Texture) {
                return Err(format!(
                    "{context}.layout: `{}` rules do not belong to a {} parameter",
                    if texture_rules {
                        "texture_v1"
                    } else {
                        "buffer"
                    },
                    if kind == ParameterKind::Texture {
                        "texture"
                    } else {
                        "non-texture"
                    },
                ));
            }
        }
        (None, _) => {}
    }
    let reach = parse_reach(value, context, schema, kind)?;
    Ok(ParameterRecord {
        name: string(value, "name", context)?,
        rust_type: string(value, "rust_type", context)?,
        kind,
        access,
        binding,
        layout,
        reach,
    })
}

/// The `reach` of a parameter (schema 6): `{"read": r, "write": w}` on a storage parameter, each of `none`, `own` or
/// `any`. The key belongs to schema 6: a record of an earlier number that carries one is malformed, not a plain kernel.
fn parse_reach(
    value: &Json,
    context: &str,
    schema: u32,
    kind: ParameterKind,
) -> Result<Option<ParameterReach>, String> {
    let Some(found) = value.get("reach") else {
        return Ok(None);
    };
    // Schema 7 is schema 6's grammar, so it may carry one too (its `reach` is optional there).
    if schema != REACH_RECORD_SCHEMA && schema != FILES_RECORD_SCHEMA {
        return Err(format!(
            "{context}: a schema {schema} record has no `reach` (it is a schema {REACH_RECORD_SCHEMA} key; the number is what keeps an older reader from reading a batch stage's kernel as a plain one)"
        ));
    }
    if kind != ParameterKind::Storage {
        return Err(format!("{context}: only a storage parameter has a `reach`"));
    }
    let at = format!("{context}.reach");
    let direction = |key: &str| -> Result<Reach, String> {
        let name = string(found, key, &at)?;
        Reach::named(&name).ok_or_else(|| {
            format!("{at}: unknown reach `{name}` for `{key}` (expected `none`, `own` or `any`)")
        })
    };
    Ok(Some(ParameterReach {
        read: direction("read")?,
        write: direction("write")?,
    }))
}

/// The facts of a `texture_v1` layout: `access`, `class`, `dimension` and `format`.
fn parse_texture(value: &Json, context: &str) -> Result<TextureLayout, String> {
    let access = match string(value, "access", context)?.as_str() {
        "sampled" => TextureAccess::Sampled,
        "read_write" => TextureAccess::ReadWrite,
        "write_only" => TextureAccess::WriteOnly,
        other => return Err(format!("{context}: unknown texture access `{other}`")),
    };
    let class = match string(value, "class", context)?.as_str() {
        "f32" => SampleClass::Float,
        "u32" => SampleClass::Uint,
        "i32" => SampleClass::Sint,
        other => return Err(format!("{context}: unknown sample class `{other}`")),
    };
    let dimension = match string(value, "dimension", context)?.as_str() {
        "2d" => TextureDimension::D2,
        other => {
            return Err(format!(
                "{context}: unsupported texture dimension `{other}`"
            ));
        }
    };
    let format = value.field("format", context)?;
    let format = if format.is_null() {
        None
    } else {
        let name = string(value, "format", context)?;
        Some(
            Format::from_name(&name)
                .ok_or_else(|| format!("{context}: unknown texture format `{name}`"))?,
        )
    };
    Ok(TextureLayout {
        format,
        dimension,
        access,
        class,
    })
}

/// The `scalar` of a layout: `u32`, `i32` or `f32`.
fn scalar_kind(value: &Json, context: &str) -> Result<ScalarKind, String> {
    match string(value, "scalar", context)?.as_str() {
        "u32" => Ok(ScalarKind::U32),
        "i32" => Ok(ScalarKind::I32),
        "f32" => Ok(ScalarKind::F32),
        other => Err(format!("{context}: unknown scalar `{other}`")),
    }
}

fn parse_layout(value: &Json, context: &str) -> Result<LayoutRecord, String> {
    let kind = match string(value, "kind", context)?.as_str() {
        "scalar" => LayoutKindRecord::Scalar(scalar_kind(value, context)?),
        "vector" => LayoutKindRecord::Vector {
            scalar: scalar_kind(value, context)?,
            count: number(value, "count", context)?,
        },
        "matrix" => LayoutKindRecord::Matrix {
            scalar: scalar_kind(value, context)?,
            rows: number(value, "rows", context)?,
            cols: number(value, "cols", context)?,
            column_stride: number(value, "column_stride", context)?,
        },
        "array" => {
            let at = format!("{context}.element");
            let element = parse_layout(value.field("element", context)?, &at)?;
            if matches!(element.kind, LayoutKindRecord::Array { .. }) {
                return Err(format!(
                    "{at}: an array of arrays is no layout (the element of an array is never an array)"
                ));
            }
            LayoutKindRecord::Array {
                element: Box::new(element),
                count: number(value, "count", context)?,
            }
        }
        "struct" => LayoutKindRecord::Struct(
            array(value, "fields", context)?
                .iter()
                .enumerate()
                .map(|(index, field)| {
                    let at = format!("{context}.fields[{index}]");
                    Ok(FieldRecord {
                        name: string(field, "name", &at)?,
                        offset: number(field, "offset", &at)?,
                        ty: parse_layout(field.field("type", &at)?, &format!("{at}.type"))?,
                    })
                })
                .collect::<Result<Vec<_>, String>>()?,
        ),
        other => return Err(format!("{context}: unknown layout kind `{other}`")),
    };
    Ok(LayoutRecord {
        name: string(value, "name", context)?,
        size: number(value, "size", context)?,
        alignment: number(value, "alignment", context)?,
        stride: number(value, "stride", context)?,
        kind,
    })
}

/// A temporary the macro's record writer leaves behind when it cannot remove it (`.<file>.<pid>.<n>.tmp`).
fn is_macro_temporary(name: &str) -> bool {
    name.starts_with('.') && name.ends_with(".tmp")
}

/// Read every record in `directory` (`<GUST_EXPORT_DIR>/<package>/`), sorted by key.
///
/// A `.kernel.json` without its `.slang`, a `.slang` without its `.kernel.json` and any other file are errors:
/// the directory is the macro's output and nothing else, so anything else means a mixed-up collection. Dot-prefixed
/// `*.tmp` files are leftovers of the macro's atomic write and are ignored.
/// A missing directory is an empty collection (the caller reports zero kernels).
pub(crate) fn read_records(directory: &Path) -> Result<Vec<Record>, String> {
    let entries = match fs::read_dir(directory) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(format!("cannot read the record directory: {error}")),
    };
    let mut names = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|error| format!("cannot read the record directory: {error}"))?;
        let name = entry.file_name().into_string().map_err(|name| {
            format!("record directory holds a file with a non-UTF-8 name: {name:?}")
        })?;
        if is_macro_temporary(&name) {
            continue;
        }
        names.push(name);
    }
    names.sort();
    let mut stems: Vec<&str> = Vec::new();
    let mut site_files: Vec<(&str, &str)> = Vec::new();
    let mut reach_files: Vec<(&str, &str)> = Vec::new();
    for name in &names {
        if let Some(stem) = name.strip_suffix(REACH_SUFFIX) {
            // `<key>.<16 hex digits>.reach.json`, like a site file.
            let Some((key, hash)) = stem.split_once('.') else {
                return Err(format!(
                    "record directory holds an unexpected file `{name}`"
                ));
            };
            if !is_hex16(key) || !is_hex16(hash) {
                return Err(format!(
                    "record directory holds an unexpected file `{name}`"
                ));
            }
            reach_files.push((key, name));
            if !stems.contains(&key) {
                stems.push(key);
            }
            continue;
        }
        if let Some(stem) = name.strip_suffix(SITE_SUFFIX) {
            // `<key>.<16 hex digits>.site.json`; the key is 16 hex digits too.
            let Some((key, site)) = stem.split_once('.') else {
                return Err(format!(
                    "record directory holds an unexpected file `{name}`"
                ));
            };
            if !is_hex16(key) || !is_hex16(site) {
                return Err(format!(
                    "record directory holds an unexpected file `{name}`"
                ));
            }
            site_files.push((key, name));
            if !stems.contains(&key) {
                stems.push(key);
            }
            continue;
        }
        let stem = name
            .strip_suffix(JSON_SUFFIX)
            .or_else(|| name.strip_suffix(SLANG_SUFFIX))
            .ok_or_else(|| format!("record directory holds an unexpected file `{name}`"))?;
        if !stems.contains(&stem) {
            stems.push(stem);
        }
    }
    let mut records = Vec::new();
    for stem in stems {
        let slang_name = format!("{stem}{SLANG_SUFFIX}");
        let json_name = format!("{stem}{JSON_SUFFIX}");
        for needed in [&slang_name, &json_name] {
            if !names.contains(needed) {
                return Err(format!(
                    "record `{stem}` is incomplete: `{needed}` is missing"
                ));
            }
        }
        let slang = read_text(&directory.join(&slang_name), &slang_name)?;
        let json = read_text(&directory.join(&json_name), &json_name)?;
        let (record, schema, sited) =
            Record::parse_any(&json, &slang).map_err(|error| format!("{json_name}: {error}"))?;
        if record.key != stem {
            return Err(format!(
                "{json_name}: the file name does not match the record key `{}`",
                record.key
            ));
        }
        let mut sites = Vec::new();
        for (_, site_name) in site_files.iter().filter(|(key, _)| *key == stem) {
            let text = read_text(&directory.join(site_name), site_name)?;
            sites.push(Site::parse(&text, stem).map_err(|error| format!("{site_name}: {error}"))?);
        }
        // The reach files are joined before the sites are attached: a reach file is parsed alone, so it has no sites, and
        // the two records are compared as they were read.
        let mut record = record;
        for (_, reach_name) in reach_files.iter().filter(|(key, _)| *key == stem) {
            let text = read_text(&directory.join(reach_name), reach_name)?;
            let (extra, _, _) = Record::parse_any(&text, &slang)
                .map_err(|error| format!("{reach_name}: {error}"))?;
            record
                .join_reach_of(&extra)
                .map_err(|error| format!("{reach_name}: {error}"))?;
        }
        let record = record
            .with_sites(schema, sited, sites)
            .map_err(|error| format!("{json_name}: {error}"))?;
        records.push(record);
    }
    records.sort_by(|a, b| a.key.cmp(&b.key));
    Ok(records)
}

/// Sixteen lower-case hex digits: a record key or a call site's hash.
fn is_hex16(text: &str) -> bool {
    text.len() == 16
        && text
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn read_text(path: &Path, shown: &str) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|error| format!("cannot read `{shown}`: {error}"))?;
    String::from_utf8(bytes).map_err(|_| format!("`{shown}` is not UTF-8"))
}

#[cfg(test)]
#[path = "record_tests.rs"]
mod tests;
