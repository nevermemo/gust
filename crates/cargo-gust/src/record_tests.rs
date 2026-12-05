use super::*;
use crate::{
    store::tests::Scratch,
    testdata::{
        PAIRS_REFLECTION, SAMPLE_KEY, SAMPLE_RECORD_JSON, SAMPLE_SLANG, SAMPLE_SLANG_SHA256,
        SITE_LIB_JSON, SITE_LIB_NAME, SITE_OTHER_JSON, SITE_OTHER_NAME, site_record_json,
    },
};

fn sample() -> Record {
    Record::parse(SAMPLE_RECORD_JSON, SAMPLE_SLANG).unwrap()
}

#[test]
fn the_hand_written_golden_reads_field_by_field() {
    let record = sample();
    assert_eq!(record.key, SAMPLE_KEY);
    assert_eq!(key_of("gpu_demo_run", SAMPLE_SLANG), SAMPLE_KEY);
    assert_eq!(record.qualified_name(), "demo::run");
    assert_eq!(record.entry_point, "gpu_demo_run");
    assert_eq!(record.workgroup_size, [64, 1, 1]);
    assert_eq!(record.file, "src/lib.rs");
    assert_eq!(record.lines, [[3, 9, 12], [5, 5, 14]]);
    assert_eq!(record.slang, SAMPLE_SLANG);
    assert_eq!(record.clean_sha256(), SAMPLE_SLANG_SHA256);
    let [id, pairs, out] = &record.parameters[..] else {
        panic!("{:?}", record.parameters);
    };
    assert_eq!(
        (
            id.name.as_str(),
            id.kind,
            id.access,
            id.binding,
            id.layout.is_none()
        ),
        (
            "id",
            ParameterKind::Invocation,
            Access::NotApplicable,
            None,
            true
        )
    );
    assert_eq!(pairs.rust_type, "StructuredBuffer < Pair >");
    assert_eq!(
        (pairs.kind, pairs.access, pairs.binding),
        (ParameterKind::Storage, Access::ReadOnly, Some((0, 0)))
    );
    let layout = pairs.layout.as_ref().unwrap();
    assert_eq!(layout.element_stride, 8);
    assert_eq!(
        (layout.element.name.as_str(), layout.element.size),
        ("Pair", 8)
    );
    let LayoutKindRecord::Struct(fields) = &layout.element.kind else {
        panic!("{:?}", layout.element.kind);
    };
    let shape: Vec<(&str, u32, &LayoutKindRecord)> = fields
        .iter()
        .map(|field| (field.name.as_str(), field.offset, &field.ty.kind))
        .collect();
    assert_eq!(
        shape,
        [
            ("a", 0, &LayoutKindRecord::Scalar(ScalarKind::U32)),
            ("b", 4, &LayoutKindRecord::Scalar(ScalarKind::F32)),
        ]
    );
    assert_eq!((out.access, out.binding), (Access::ReadWrite, Some((0, 1))));
}

const PAIR_FIELDS: &[StructFieldLayout] = &[
    StructFieldLayout {
        name: "a",
        offset: 0,
        ty: TypeLayout::scalar("u32", ScalarKind::U32),
    },
    StructFieldLayout {
        name: "b",
        offset: 4,
        ty: TypeLayout::scalar("f32", ScalarKind::F32),
    },
];

const EXPECTED_PARAMETERS: &[ParameterDescriptor] = &[
    ParameterDescriptor {
        name: "id",
        rust_type: "SV_DispatchThreadID",
        kind: ParameterKind::Invocation,
        access: Access::NotApplicable,
        resource_layout: None,
        binding: None,
    },
    ParameterDescriptor {
        name: "pairs",
        rust_type: "StructuredBuffer < Pair >",
        kind: ParameterKind::Storage,
        access: Access::ReadOnly,
        resource_layout: Some(ResourceLayout::storage_v1(TypeLayout::structure(
            "Pair",
            8,
            4,
            PAIR_FIELDS,
        ))),
        binding: Some(ResourceBinding {
            group: 0,
            binding: 0,
        }),
    },
    ParameterDescriptor {
        name: "out",
        rust_type: "RWStructuredBuffer < float >",
        kind: ParameterKind::Storage,
        access: Access::ReadWrite,
        resource_layout: Some(ResourceLayout::storage_v1(TypeLayout::scalar(
            "f32",
            ScalarKind::F32,
        ))),
        binding: Some(ResourceBinding {
            group: 0,
            binding: 1,
        }),
    },
];

#[test]
fn the_rebuilt_descriptor_equals_the_hand_built_one() {
    let expected = KernelDescriptor::new(
        "demo",
        "run",
        "gpu_demo_run",
        [64, 1, 1],
        EXPECTED_PARAMETERS,
        SAMPLE_SLANG,
    )
    .with_source(SourceOrigin {
        file: "src/lib.rs",
        lines: &[
            LineSpan {
                slang_start: 3,
                slang_end: 9,
                rust_line: 12,
            },
            LineSpan {
                slang_start: 5,
                slang_end: 5,
                rust_line: 14,
            },
        ],
    });
    assert_eq!(sample().descriptor(), expected);
}

#[test]
fn a_record_with_no_source_location_rebuilds_with_the_unknown_origin() {
    let mut record = sample();
    record.file.clear();
    record.lines.clear();
    assert_eq!(record.descriptor().source, SourceOrigin::UNKNOWN);
}

#[test]
fn the_empty_source_form_of_the_macros_demo_run_golden_reads_and_rebuilds_with_the_unknown_origin()
{
    // m4.c's `demo-run.kernel.json` differs from `sample.kernel.json` only in these two places: a kernel whose
    // source file is unknown has `"file": ""` and no lines, and its workgroup size is 32, 2, 1.
    let json = SAMPLE_RECORD_JSON
        .replace(
            "\"file\": \"src/lib.rs\",\n    \"lines\": [\n      [3, 9, 12],\n      [5, 5, 14]\n    ]",
            "\"file\": \"\",\n    \"lines\": []",
        )
        .replace("[64, 1, 1]", "[32, 2, 1]");
    assert_ne!(json, SAMPLE_RECORD_JSON);
    let record = Record::parse(&json, SAMPLE_SLANG).unwrap();
    assert_eq!(record.workgroup_size, [32, 2, 1]);
    assert!(record.file.is_empty() && record.lines.is_empty());
    let kernel = record.descriptor();
    assert_eq!(kernel.source, SourceOrigin::UNKNOWN);
    assert_eq!(kernel.workgroup_size, [32, 2, 1]);
}

#[test]
fn a_null_layout_leaves_the_resource_layout_empty_until_the_record_is_completed_from_the_reflection()
 {
    let mut record = sample();
    assert!(record.unchecked_parameters().is_empty());
    record.parameters[1].layout = None;
    assert_eq!(record.unchecked_parameters(), ["pairs"]);
    // The invocation parameter has no layout by design and is not listed; the storage parameter without one is.
    assert!(record.parameters[0].layout.is_none());
    assert_eq!(record.descriptor().parameters[1].resource_layout, None);
    let completed = record.completed(PAIRS_REFLECTION).unwrap();
    assert!(completed.unchecked_parameters().is_empty());
    // The reflection says what the macro would have said.
    assert_eq!(completed.parameters, sample().parameters);
    assert_eq!(completed.descriptor(), sample().descriptor());
    // The original is untouched, and the listing keeps coming from it.
    assert_eq!(record.unchecked_parameters(), ["pairs"]);
}

#[test]
fn completing_a_record_without_unchecked_parameters_does_not_read_the_reflection() {
    assert_eq!(sample().completed("not json").unwrap(), sample());
}

#[test]
fn a_reflection_that_lacks_the_unchecked_parameter_is_an_error_naming_the_kernel_and_the_parameter()
{
    let mut record = sample();
    record.parameters[2].layout = None;
    let error = record.completed(PAIRS_REFLECTION).unwrap_err();
    assert!(
        error.starts_with("demo::run: the reflection reports no resource named `out`"),
        "{error}"
    );
}

fn broken(from: &str, to: &str) -> String {
    assert!(SAMPLE_RECORD_JSON.contains(from), "{from}");
    SAMPLE_RECORD_JSON.replacen(from, to, 1)
}

fn error_of(json: &str) -> String {
    Record::parse(json, SAMPLE_SLANG).unwrap_err()
}

#[test]
fn malformed_records_are_refused_with_the_path_of_the_problem() {
    for (json, expected) in [
        (
            broken("\"schema\": 1", "\"schema\": 8"),
            "unsupported schema",
        ),
        (broken("  \"schema\": 1,\n", ""), "record: missing `schema`"),
        (
            broken("  \"name\": \"run\",\n", ""),
            "record: missing `name`",
        ),
        (
            broken(
                "\"workgroup_size\": [64, 1, 1]",
                "\"workgroup_size\": [64, 1]",
            ),
            "three numbers",
        ),
        (
            broken(
                "\"workgroup_size\": [64, 1, 1]",
                "\"workgroup_size\": [64, 1, -1]",
            ),
            "three numbers",
        ),
        (
            broken("\"access\": \"read_only\"", "\"access\": \"sometimes\""),
            "parameters[1]: unknown access `sometimes`",
        ),
        (
            broken("\"kind\": \"invocation\"", "\"kind\": \"image\""),
            "parameters[0]: unknown parameter kind `image`",
        ),
        (
            broken("\"rules\": \"storage_v1\"", "\"rules\": \"std140\""),
            "parameters[1].layout: unknown layout rules `std140`",
        ),
        (
            broken("\"scalar\": \"u32\"", "\"scalar\": \"u64\""),
            "parameters[1].layout.element.fields[0].type: unknown scalar `u64`",
        ),
        (
            broken("\"offset\": 4,", ""),
            "parameters[1].layout.element.fields[1]: missing `offset`",
        ),
        (
            broken("[3, 9, 12]", "[3, 9]"),
            "source.lines[0]: expected [slang_start, slang_end, rust_line]",
        ),
        (
            broken(
                "\"key\": \"022c52d675787198\",",
                "\"key\": \"022c52d675787198\",\n  \"key\": \"x\",",
            ),
            "record: `key` appears more than once",
        ),
        (
            broken("{\n  \"entry_point\"", "[\n  \"entry_point\""),
            "expected",
        ),
        (String::new(), "invalid JSON"),
    ] {
        let message = error_of(&json);
        assert!(
            message.contains(expected),
            "{expected:?} not in {message:?}"
        );
    }
}

#[test]
fn a_json_and_a_slang_text_that_do_not_belong_together_are_refused() {
    let message = Record::parse(SAMPLE_RECORD_JSON, "void other() {}\n").unwrap_err();
    assert!(
        message.starts_with(
            "record: key `022c52d675787198` is not the key of its entry point and Slang text (`"
        ),
        "{message}"
    );
    let renamed = broken(
        "\"entry_point\": \"gpu_demo_run\"",
        "\"entry_point\": \"gpu_demo_other\"",
    );
    assert!(error_of(&renamed).contains("is not the key"));
}

#[test]
fn unknown_keys_are_ignored_so_the_macro_may_add_fields_within_schema_one() {
    let extended = broken(
        "  \"schema\": 1,",
        "  \"schema\": 1,\n  \"future\": {\"x\": [1]},",
    );
    assert_eq!(Record::parse(&extended, SAMPLE_SLANG).unwrap(), sample());
}

// ---- schema 2: the record of a `par_for!` call and its sidecars (R1.1 M5) ----

/// A record directory holding the sample kernel as schema 2, with the given sidecars.
fn site_directory(scratch: &Scratch, sidecars: &[(&str, &str)]) -> std::path::PathBuf {
    let directory = scratch.0.join("records");
    fs::create_dir_all(&directory).unwrap();
    fs::write(
        directory.join(format!("{SAMPLE_KEY}.kernel.json")),
        site_record_json(),
    )
    .unwrap();
    fs::write(directory.join(format!("{SAMPLE_KEY}.slang")), SAMPLE_SLANG).unwrap();
    for (name, text) in sidecars {
        fs::write(directory.join(name), text).unwrap();
    }
    directory
}

#[test]
fn a_schema_2_record_has_no_origin_until_its_sidecars_are_read() {
    let record = Record::parse(&site_record_json(), SAMPLE_SLANG).unwrap();
    assert_eq!(record.key, SAMPLE_KEY);
    assert_eq!((record.file.as_str(), record.lines.len()), ("", 0));
    assert_eq!(record.parameters, sample().parameters);
    assert_eq!(record.descriptor().source, SourceOrigin::UNKNOWN);
}

#[test]
fn two_sidecars_give_the_record_the_origin_of_the_first_by_file_and_line() {
    let scratch = Scratch::new("two sites");
    let directory = site_directory(
        &scratch,
        &[
            (SITE_LIB_NAME, SITE_LIB_JSON),
            (SITE_OTHER_NAME, SITE_OTHER_JSON),
        ],
    );
    let records = read_records(&directory).unwrap();
    let [record] = &records[..] else {
        panic!("{records:?}");
    };
    // The sidecar name is the hash of the call site, so its order is arbitrary: `440c...` (tests/other.rs) sorts
    // before `6b7d...` (src/lib.rs). The sites are sorted by file, not by name, and the origin is the first.
    assert!(SITE_OTHER_NAME < SITE_LIB_NAME);
    let files: Vec<&str> = record.sites.iter().map(|site| site.file.as_str()).collect();
    assert_eq!(files, ["src/lib.rs", "tests/other.rs"]);
    assert_eq!(record.file, "src/lib.rs");
    assert_eq!(record.lines, [[3, 9, 12], [5, 5, 14]]);
    let descriptor = record.descriptor();
    assert_eq!(descriptor.source.file, "src/lib.rs");
    assert_eq!(descriptor.source.lines.len(), 2);
    assert_eq!(descriptor.source.lines[0].rust_line, 12);
    // Everything but the origin is the schema 1 sample's.
    let schema_1 = sample();
    assert_eq!(record.key, schema_1.key);
    assert_eq!(record.parameters, schema_1.parameters);
    assert_eq!(record.slang, schema_1.slang);
}

#[test]
fn sites_of_one_file_are_sorted_by_their_first_line() {
    // A third call in `src/lib.rs`, above the first one; its name sorts after both others.
    let earlier = SITE_LIB_JSON
        .replace("[3, 9, 12]", "[3, 9, 4]")
        .replace("[5, 5, 14]", "[5, 5, 6]");
    let name = "022c52d675787198.ffffffffffffffff.site.json";
    let scratch = Scratch::new("three sites");
    let directory = site_directory(
        &scratch,
        &[
            (SITE_LIB_NAME, SITE_LIB_JSON),
            (SITE_OTHER_NAME, SITE_OTHER_JSON),
            (name, &earlier),
        ],
    );
    let records = read_records(&directory).unwrap();
    let origins: Vec<(&str, u32)> = records[0]
        .sites
        .iter()
        .map(|site| (site.file.as_str(), site.lines[0][2]))
        .collect();
    assert_eq!(
        origins,
        [
            ("src/lib.rs", 4),
            ("src/lib.rs", 12),
            ("tests/other.rs", 40)
        ]
    );
    assert_eq!(records[0].lines, [[3, 9, 4], [5, 5, 6]]);
    // A schema 1 record has no sites.
    assert!(sample().sites.is_empty());
}

#[test]
fn one_sidecar_is_enough_and_a_record_without_any_is_refused() {
    let scratch = Scratch::new("one site");
    let directory = site_directory(&scratch, &[(SITE_LIB_NAME, SITE_LIB_JSON)]);
    let records = read_records(&directory).unwrap();
    assert_eq!(records[0].file, "src/lib.rs");
    assert_eq!(records[0].lines, [[3, 9, 12], [5, 5, 14]]);
    let bare = Scratch::new("no site");
    let directory = site_directory(&bare, &[]);
    let error = read_records(&directory).unwrap_err();
    assert!(error.contains("at least one call site"), "{error}");
}

#[test]
fn a_sidecar_that_does_not_belong_is_refused() {
    // A schema 1 record has its own source: a sidecar next to it is a mixed-up collection.
    let scratch = Scratch::new("schema 1 with a site");
    let directory = scratch.0.join("records");
    fs::create_dir_all(&directory).unwrap();
    fs::write(
        directory.join(format!("{SAMPLE_KEY}.kernel.json")),
        SAMPLE_RECORD_JSON,
    )
    .unwrap();
    fs::write(directory.join(format!("{SAMPLE_KEY}.slang")), SAMPLE_SLANG).unwrap();
    fs::write(directory.join(SITE_LIB_NAME), SITE_LIB_JSON).unwrap();
    let error = read_records(&directory).unwrap_err();
    assert!(error.contains("has no call sites"), "{error}");
    // A sidecar of another key.
    let scratch = Scratch::new("foreign site");
    let foreign = SITE_LIB_JSON.replace(SAMPLE_KEY, "ffffffffffffffff");
    let directory = site_directory(&scratch, &[(SITE_LIB_NAME, &foreign)]);
    let error = read_records(&directory).unwrap_err();
    assert!(
        error.contains("is not the key of its kernel record"),
        "{error}"
    );
    // A sidecar that is not schema 2, one that is malformed and files that only look like sidecars.
    let not_schema_2 = SITE_LIB_JSON.replace("\"schema\": 2", "\"schema\": 1");
    let short_line = SITE_LIB_JSON.replace("[3, 9, 12]", "[3, 9]");
    let no_file = SITE_LIB_JSON.replace("\"file\"", "\"path\"");
    for (name, text, wanted) in [
        (SITE_LIB_NAME, &not_schema_2, "unsupported schema"),
        (SITE_LIB_NAME, &short_line, "site.lines[0]"),
        (SITE_LIB_NAME, &no_file, "file"),
        (
            "022c52d675787198.site.json",
            &SITE_LIB_JSON.to_owned(),
            "unexpected file",
        ),
        (
            "022c52d675787198.6B7D03DA5734408D.site.json",
            &SITE_LIB_JSON.to_owned(),
            "unexpected file",
        ),
    ] {
        let scratch = Scratch::new("bad site");
        let directory = site_directory(&scratch, &[(name, text)]);
        let error = read_records(&directory).unwrap_err();
        assert!(error.contains(wanted), "{name}: {error}");
    }
}

#[test]
fn a_schema_2_record_that_names_a_source_is_refused() {
    let with_source = site_record_json().replace(
        "  \"schema\": 2,",
        "  \"schema\": 2,\n  \"source\": {\"file\": \"src/lib.rs\", \"lines\": []},",
    );
    assert!(with_source.contains("\"source\""));
    let error = Record::parse(&with_source, SAMPLE_SLANG).unwrap_err();
    assert!(error.contains("has no `source`"), "{error}");
}

#[test]
fn an_unknown_schema_is_refused_naming_the_seven_this_tool_reads() {
    let error = error_of(&broken("  \"schema\": 1,", "  \"schema\": 8,"));
    assert!(
        error.contains("unsupported schema") && error.contains("schemas 1, 2, 3, 4, 5, 6 and 7"),
        "{error}"
    );
}

/// The sample with the layout block of the `out` buffer replaced: `element` is the element's JSON object (inside
/// braces already) and `rules` the rules string.
fn with_out_layout(element: &str, stride: u32, rules: &str) -> String {
    let start = SAMPLE_RECORD_JSON
        .find(concat!(
            "      \"layout\": {\n        \"element\": {\n",
            "          \"alignment\": 4,\n          \"kind\": \"scalar\""
        ))
        .unwrap();
    let end = SAMPLE_RECORD_JSON.find("      \"name\": \"out\"").unwrap();
    let layout = format!(
        "      \"layout\": {{\n        \"element\": {element},\n        \"element_stride\": {stride},\n\
         \"rules\": \"{rules}\"\n      }},\n"
    );
    format!(
        "{}{layout}{}",
        &SAMPLE_RECORD_JSON[..start],
        &SAMPLE_RECORD_JSON[end..]
    )
}

const VEC4_JSON: &str = concat!(
    "{\"alignment\": 16, \"count\": 4, \"kind\": \"vector\", \"name\": \"Vec4\", ",
    "\"scalar\": \"f32\", \"size\": 16, \"stride\": 16}"
);
const MAT4_JSON: &str = concat!(
    "{\"alignment\": 16, \"cols\": 4, \"column_stride\": 16, \"kind\": \"matrix\", ",
    "\"name\": \"Mat4\", \"rows\": 4, \"scalar\": \"f32\", \"size\": 64, \"stride\": 64}"
);

#[test]
fn a_vector_layout_is_read_and_rebuilt_with_storage_v2_rules() {
    let record =
        Record::parse(&with_out_layout(VEC4_JSON, 16, "storage_v2"), SAMPLE_SLANG).unwrap();
    let layout = record.parameters[2].layout.as_ref().unwrap();
    assert_eq!(layout.rules, ShaderLayoutRules::StorageV2);
    assert_eq!(layout.element_stride, 16);
    assert_eq!(
        layout.element.kind,
        LayoutKindRecord::Vector {
            scalar: ScalarKind::F32,
            count: 4
        }
    );
    assert_eq!((layout.element.size, layout.element.alignment), (16, 16));
    let rebuilt = record.descriptor().parameters[2].resource_layout.unwrap();
    assert_eq!(
        rebuilt,
        ResourceLayout::storage_v2(TypeLayout::vector("Vec4", ScalarKind::F32, 4))
    );
    assert!(layout.element.holds_math_type());
}

#[test]
fn a_matrix_layout_is_read_and_rebuilt_under_storage_v2_and_std140_v1() {
    for (rules, expected) in [
        (
            "storage_v2",
            ResourceLayout::storage_v2(TypeLayout::matrix("Mat4", ScalarKind::F32, 4, 4)),
        ),
        (
            "std140_v1",
            ResourceLayout::std140_v1(TypeLayout::matrix("Mat4", ScalarKind::F32, 4, 4)),
        ),
    ] {
        let record = Record::parse(&with_out_layout(MAT4_JSON, 64, rules), SAMPLE_SLANG).unwrap();
        let layout = record.parameters[2].layout.as_ref().unwrap();
        assert_eq!(
            layout.element.kind,
            LayoutKindRecord::Matrix {
                scalar: ScalarKind::F32,
                rows: 4,
                cols: 4,
                column_stride: 16
            },
            "{rules}"
        );
        assert_eq!(
            record.descriptor().parameters[2].resource_layout.unwrap(),
            expected,
            "{rules}"
        );
    }
}

#[test]
fn a_reader_from_before_this_slice_would_refuse_the_new_rules_by_path() {
    // The new strings are read here; an unknown one (what a reader without them says to `storage_v2` and `std140_v1`)
    // is refused naming the path, so an older cargo-gust fails clearly, not silently, on a new record.
    for known in ["storage_v1", "storage_v2", "std140_v1"] {
        Record::parse(&with_out_layout(VEC4_JSON, 16, known), SAMPLE_SLANG).unwrap();
    }
    let error = error_of(&with_out_layout(VEC4_JSON, 16, "std430"));
    assert!(
        error.contains("parameters[2].layout: unknown layout rules `std430`"),
        "{error}"
    );
}

#[test]
fn malformed_vector_and_matrix_layouts_are_refused_with_the_path_of_the_problem() {
    for (element, expected) in [
        (
            VEC4_JSON.replace("\"count\": 4, ", ""),
            "parameters[2].layout.element: missing `count`",
        ),
        (
            VEC4_JSON.replace("\"scalar\": \"f32\"", "\"scalar\": \"f64\""),
            "unknown scalar `f64`",
        ),
        (
            MAT4_JSON.replace("\"column_stride\": 16, ", ""),
            "parameters[2].layout.element: missing `column_stride`",
        ),
        (
            MAT4_JSON.replace("\"rows\": 4, ", ""),
            "parameters[2].layout.element: missing `rows`",
        ),
        (
            VEC4_JSON.replace("\"vector\"", "\"tensor\""),
            "parameters[2].layout.element: unknown layout kind `tensor`",
        ),
    ] {
        let error = error_of(&with_out_layout(&element, 16, "storage_v2"));
        assert!(error.contains(expected), "{expected:?} not in {error:?}");
    }
}

// ---- schema 3: the record of a kernel whose shape is not `grid` (mx.k, D89) ----

/// The sample record as a pixel kernel's `#[gpu_module]` record: schema 3, `shape` between `schema` and `source`.
fn pixel_record_json() -> String {
    broken(
        "  \"schema\": 1,\n",
        "  \"schema\": 3,\n  \"shape\": \"pixel\",\n",
    )
}

/// The `par_for!` form of the same: schema 3 without a `source`.
fn pixel_site_record_json() -> String {
    site_record_json().replace(
        "  \"schema\": 2,\n",
        "  \"schema\": 3,\n  \"shape\": \"pixel\",\n",
    )
}

#[test]
fn a_record_without_a_shape_reads_as_grid() {
    // Schema 1 and schema 2 never carry one; the macro writes `shape` only for another shape (D89).
    assert!(!SAMPLE_RECORD_JSON.contains("shape") && !site_record_json().contains("shape"));
    assert_eq!(sample().shape, Shape::Grid);
    assert_eq!(sample().descriptor().shape, Shape::Grid);
    let site = Record::parse(&site_record_json(), SAMPLE_SLANG).unwrap();
    assert_eq!(site.shape, Shape::Grid);
    // A schema 3 record that has no `shape` either is `grid` as well (the key is optional), and one that says so
    // explicitly reads the same.
    let bare = broken("  \"schema\": 1,\n", "  \"schema\": 3,\n");
    assert_eq!(
        Record::parse(&bare, SAMPLE_SLANG).unwrap().shape,
        Shape::Grid
    );
    let explicit = broken(
        "  \"schema\": 1,\n",
        "  \"schema\": 3,\n  \"shape\": \"grid\",\n",
    );
    assert_eq!(
        Record::parse(&explicit, SAMPLE_SLANG).unwrap().shape,
        Shape::Grid
    );
}

#[test]
fn a_schema_3_record_carries_its_shape_into_the_descriptor() {
    let (record, schema, sited) = Record::parse_any(&pixel_record_json(), SAMPLE_SLANG).unwrap();
    assert_eq!((record.shape, schema, sited), (Shape::Pixel, 3, false));
    // A schema 3 record that has its own `source` is read like schema 1: the origin is in the record.
    assert_eq!(record.file, "src/lib.rs");
    assert_eq!(record.lines, [[3, 9, 12], [5, 5, 14]]);
    assert_eq!(record.descriptor().shape, Shape::Pixel);
    // Everything else is the sample's.
    assert_eq!(record.key, sample().key);
    assert_eq!(record.parameters, sample().parameters);
    // Without a `source` it is read like schema 2: no origin until its sidecars are read.
    let (site, schema, sited) = Record::parse_any(&pixel_site_record_json(), SAMPLE_SLANG).unwrap();
    assert_eq!((site.shape, schema, sited), (Shape::Pixel, 3, true));
    assert_eq!((site.file.as_str(), site.lines.len()), ("", 0));
}

#[test]
fn a_schema_3_site_record_takes_its_origin_from_its_sidecars() {
    let scratch = Scratch::new("pixel site");
    let directory = scratch.0.join("records");
    fs::create_dir_all(&directory).unwrap();
    fs::write(
        directory.join(format!("{SAMPLE_KEY}.kernel.json")),
        pixel_site_record_json(),
    )
    .unwrap();
    fs::write(directory.join(format!("{SAMPLE_KEY}.slang")), SAMPLE_SLANG).unwrap();
    fs::write(directory.join(SITE_LIB_NAME), SITE_LIB_JSON).unwrap();
    let records = read_records(&directory).unwrap();
    assert_eq!(records[0].shape, Shape::Pixel);
    assert_eq!(records[0].file, "src/lib.rs");
    assert_eq!(records[0].lines, [[3, 9, 12], [5, 5, 14]]);
    // Without a sidecar it is refused, as a schema 2 record is.
    fs::remove_file(directory.join(SITE_LIB_NAME)).unwrap();
    let error = read_records(&directory).unwrap_err();
    assert!(
        error.contains("is schema 3 but has no") && error.contains("at least one call site"),
        "{error}"
    );
    // A schema 3 record with its own `source` takes no sidecar, like schema 1.
    fs::write(
        directory.join(format!("{SAMPLE_KEY}.kernel.json")),
        pixel_record_json(),
    )
    .unwrap();
    fs::write(directory.join(SITE_LIB_NAME), SITE_LIB_JSON).unwrap();
    let error = read_records(&directory).unwrap_err();
    assert!(error.contains("has no call sites"), "{error}");
}

#[test]
fn a_reader_of_schemas_1_and_2_refuses_a_record_with_a_shape() {
    // The number moves so that a reader from before mx.k cannot read a pixel kernel as `grid`.
    let before = [RECORD_SCHEMA, SITE_RECORD_SCHEMA];
    for json in [pixel_record_json(), pixel_site_record_json()] {
        let error = Record::parse_schemas(&json, SAMPLE_SLANG, &before).unwrap_err();
        assert!(
            error.contains("unsupported schema") && error.contains("schemas 1 and 2"),
            "{error}"
        );
        // The reader of this tool accepts the same text.
        assert!(Record::parse_any(&json, SAMPLE_SLANG).is_ok());
    }
    // The old readers still read what they always read.
    for json in [SAMPLE_RECORD_JSON.to_owned(), site_record_json()] {
        assert!(Record::parse_schemas(&json, SAMPLE_SLANG, &before).is_ok());
    }
}

#[test]
fn a_shape_under_schema_1_or_2_is_refused_and_a_bad_shape_is_named() {
    let under_1 = broken(
        "  \"schema\": 1,\n",
        "  \"schema\": 1,\n  \"shape\": \"pixel\",\n",
    );
    let under_2 = site_record_json().replace(
        "  \"schema\": 2,\n",
        "  \"schema\": 2,\n  \"shape\": \"pixel\",\n",
    );
    for json in [under_1, under_2] {
        let error = Record::parse(&json, SAMPLE_SLANG).unwrap_err();
        assert!(
            error.contains("has no `shape`") && error.contains("schema 3 key"),
            "{error}"
        );
    }
    for (value, wanted) in [
        ("\"cpu\"", "unknown shape `cpu`"),
        ("\"Pixel\"", "unknown shape `Pixel`"),
        ("7", "`shape` must be a string"),
        ("null", "`shape` must be a string"),
    ] {
        let json = broken(
            "  \"schema\": 1,\n",
            &format!("  \"schema\": 3,\n  \"shape\": {value},\n"),
        );
        let error = Record::parse(&json, SAMPLE_SLANG).unwrap_err();
        assert!(error.contains(wanted), "{value}: {error}");
    }
}

// --- Texture and sampler parameters (slice mx.t3, D62, D64, D91) ---

/// The record the macro's artifact writer produced for a sampled `Texture2D<Vec4>`, a `Sampler` and a write-only
/// `WriteTexture2D<Rgba32Float>`: the committed golden of `gust-macros`
/// (`the_texture_and_sampler_record_matches_the_golden`), so this reader and that writer are held to one file.
const TEXTURE_GOLDEN: &str = include_str!("../../gust-macros/tests/golden/texture.kernel.json");

/// The Slang the golden's kernel stands for. The golden's key is a placeholder, so the record is read with the key of
/// this text.
const TEXTURE_SLANG: &str = concat!(
    "[[vk::binding(0, 0)]]\n",
    "Texture2D<float4> image;\n",
    "\n",
    "[[vk::binding(1, 0)]]\n",
    "SamplerState bilinear;\n",
    "\n",
    "[[vk::binding(2, 0)]]\n",
    "[format(\"rgba32f\")]\n",
    "WriteTexture2D<float4> out;\n",
    "\n",
    "[shader(\"compute\")]\n",
    "[numthreads(8, 8, 1)]\n",
    "void gpu_textures_run(uint3 id : SV_DispatchThreadID)\n",
    "{\n",
    "    out[id.xy] = image.SampleLevel(bilinear, float2(0.5, 0.5), 0);\n",
    "}\n"
);

fn texture_record_json() -> String {
    let golden = TEXTURE_GOLDEN.replace("\r\n", "\n");
    let placeholder = "\"key\": \"0123456789abcdef\"";
    assert!(golden.contains(placeholder));
    golden.replacen(
        placeholder,
        &format!("\"key\": \"{}\"", key_of("gpu_textures_run", TEXTURE_SLANG)),
        1,
    )
}

#[test]
fn a_record_with_a_texture_and_a_sampler_reads_and_rebuilds_the_descriptor() {
    let record = Record::parse(&texture_record_json(), TEXTURE_SLANG).unwrap();
    assert_eq!(record.qualified_name(), "textures::run");
    assert_eq!(record.workgroup_size, [8, 8, 1]);
    let [id, image, sampler, out] = &record.parameters[..] else {
        panic!("{:?}", record.parameters);
    };
    assert_eq!(id.kind, ParameterKind::Invocation);
    assert_eq!(
        (image.kind, image.access, image.binding),
        (ParameterKind::Texture, Access::ReadOnly, Some((0, 0)))
    );
    // A sampler has a binding and no layout.
    assert_eq!(
        (
            sampler.kind,
            sampler.access,
            sampler.binding,
            sampler.layout.is_none()
        ),
        (
            ParameterKind::Sampler,
            Access::NotApplicable,
            Some((0, 1)),
            true
        )
    );
    assert_eq!(
        (out.kind, out.access, out.binding),
        (ParameterKind::Texture, Access::ReadWrite, Some((0, 2)))
    );
    let sampled = TextureLayout {
        format: None,
        dimension: TextureDimension::D2,
        access: TextureAccess::Sampled,
        class: SampleClass::Float,
    };
    let written = TextureLayout {
        format: Some(Format::Rgba32Float),
        dimension: TextureDimension::D2,
        access: TextureAccess::WriteOnly,
        class: SampleClass::Float,
    };
    assert_eq!(
        image.layout.as_ref().unwrap().rules,
        ShaderLayoutRules::TextureV1(sampled)
    );
    assert_eq!(
        out.layout.as_ref().unwrap().rules,
        ShaderLayoutRules::TextureV1(written)
    );
    // The descriptor carries the same facts a `#[gpu_module]` module's own descriptor carries
    // (`ResourceLayout::texture_v1` over the texel type), and the sampler has no layout.
    let descriptor = record.descriptor();
    let rebuilt: Vec<_> = descriptor
        .parameters
        .iter()
        .map(|parameter| (parameter.kind, parameter.binding, parameter.resource_layout))
        .collect();
    let element = <gust::math::Vec4 as gust::GpuPod>::LAYOUT;
    assert_eq!(
        rebuilt,
        [
            (ParameterKind::Invocation, None, None),
            (
                ParameterKind::Texture,
                Some(ResourceBinding {
                    group: 0,
                    binding: 0
                }),
                Some(ResourceLayout::texture_v1(element, sampled))
            ),
            (
                ParameterKind::Sampler,
                Some(ResourceBinding {
                    group: 0,
                    binding: 1
                }),
                None
            ),
            (
                ParameterKind::Texture,
                Some(ResourceBinding {
                    group: 0,
                    binding: 2
                }),
                Some(ResourceLayout::texture_v1(element, written))
            ),
        ]
    );
}

#[test]
fn a_texture_layout_without_its_facts_or_with_unknown_facts_is_refused_with_the_path() {
    let json = texture_record_json();
    // The `texture` object of the first texture parameter, with the comma that leads to it.
    let start = json.find(",\n        \"texture\": {").unwrap();
    let end = start + json[start..].find("\n        }").unwrap() + "\n        }".len();
    let without_facts = format!("{}{}", &json[..start], &json[end..]);
    for (changed, expected) in [
        (
            json.replacen("\"access\": \"sampled\"", "\"access\": \"mapped\"", 1),
            "unknown texture access `mapped`",
        ),
        (
            json.replacen("\"class\": \"f32\"", "\"class\": \"f16\"", 1),
            "unknown sample class `f16`",
        ),
        (
            json.replacen("\"dimension\": \"2d\"", "\"dimension\": \"3d\"", 1),
            "unsupported texture dimension `3d`",
        ),
        (
            json.replacen(
                "\"format\": \"rgba32float\"",
                "\"format\": \"rgba8unorm\"",
                1,
            ),
            "unknown texture format `rgba8unorm`",
        ),
        (without_facts, "texture"),
    ] {
        assert_ne!(changed, json, "{expected}");
        let error = Record::parse(&changed, TEXTURE_SLANG).unwrap_err();
        assert!(error.contains(expected), "{expected} in {error}");
        assert!(error.contains("parameters["), "{error}");
    }
    // A kind the reader does not know is still refused.
    let error = Record::parse(
        &json.replacen("\"kind\": \"sampler\"", "\"kind\": \"image\"", 1),
        TEXTURE_SLANG,
    )
    .unwrap_err();
    assert!(
        error.contains("parameters[2]: unknown parameter kind `image`"),
        "{error}"
    );
}

/// A layout and a parameter kind that disagree are refused with the path: a sampler has no layout, a `texture_v1`
/// layout belongs to a texture, and buffer rules do not (the descriptor would otherwise hold a texture that is read
/// as a buffer, or the other way round).
#[test]
fn a_layout_that_does_not_fit_the_parameter_kind_is_refused() {
    let json = texture_record_json();
    // A sampler given the layout of the texture before it.
    let sampler_with_layout = json.replacen(
        "      \"kind\": \"sampler\",\n      \"layout\": null,",
        &format!(
            concat!(
                "      \"kind\": \"sampler\",\n",
                "      \"layout\": {{\"element\": {}, \"element_stride\": 16, \"rules\": \"storage_v2\"}},"
            ),
            VEC4_JSON
        ),
        1,
    );
    assert_ne!(sampler_with_layout, json);
    let error = Record::parse(&sampler_with_layout, TEXTURE_SLANG).unwrap_err();
    assert!(
        error.contains("parameters[2].layout: a sampler has no layout"),
        "{error}"
    );
    // A texture whose layout is a buffer's, and a buffer whose layout is a texture's.
    let buffer_texture = json.replacen("\"rules\": \"texture_v1\"", "\"rules\": \"storage_v2\"", 1);
    let error = Record::parse(&buffer_texture, TEXTURE_SLANG).unwrap_err();
    assert!(
        error.contains("parameters[1].layout: `buffer` rules do not belong to a texture parameter"),
        "{error}"
    );
    let texture_buffer = json.replacen("\"kind\": \"texture\"", "\"kind\": \"storage\"", 1);
    let error = Record::parse(&texture_buffer, TEXTURE_SLANG).unwrap_err();
    assert!(
        error.contains(
            "parameters[1].layout: `texture_v1` rules do not belong to a non-texture parameter"
        ),
        "{error}"
    );
}

// ---- schema 4: the record of a variant, or of a body that needs a capability (m8.b1, m8.b2, D139) ----

/// The sample record as a schema 4 record: `requires` and `variant` (JSON texts) in place of the schema 1 number.
fn variant_record_json(requires: &str, variant: &str) -> String {
    broken(
        "  \"schema\": 1,\n",
        &format!("  \"requires\": {requires},\n  \"schema\": 4,\n  \"variant\": {variant},\n"),
    )
}

#[test]
fn a_schema_4_record_carries_requires_and_variant_into_the_descriptor() {
    let json = variant_record_json("[\"subgroups\"]", "\"run_subgroups\"");
    let (record, schema, sited) = Record::parse_any(&json, SAMPLE_SLANG).unwrap();
    assert_eq!((schema, sited), (4, false));
    assert_eq!(record.requires, [Capability::Subgroups]);
    assert_eq!(record.variant, "run_subgroups");
    assert!(record.has_variant_facts());
    // The kernel's name is the kernel's, the body's is its function's.
    assert_eq!(record.name, "run");
    assert_eq!(record.qualified_name(), "demo::run");
    assert_eq!(record.body_name(), "demo::run_subgroups");
    // It has its own `source`, like schema 1, and everything else is the sample's.
    assert_eq!(record.file, "src/lib.rs");
    assert_eq!(record.lines, [[3, 9, 12], [5, 5, 14]]);
    assert_eq!(record.parameters, sample().parameters);
    assert_eq!(record.shape, Shape::Grid);
    let descriptor = record.descriptor();
    assert_eq!(descriptor.variant, "run_subgroups");
    assert_eq!(descriptor.requires, [Capability::Subgroups]);
    assert_eq!(descriptor.name, "run");
    // The records of the schemas before it have neither.
    let plain = sample();
    assert!(plain.requires.is_empty() && plain.variant.is_empty() && !plain.has_variant_facts());
    assert_eq!(plain.body_name(), "demo::run");
    assert_eq!(plain.descriptor().variant, "");
    assert!(plain.descriptor().requires.is_empty());
}

#[test]
fn a_schema_4_record_may_be_an_own_body_that_needs_a_capability_or_a_portable_variant() {
    // The kernel's own body that requires subgroups: `variant` is empty.
    let own = Record::parse(
        &variant_record_json("[\"subgroups\"]", "\"\""),
        SAMPLE_SLANG,
    )
    .unwrap();
    assert_eq!(
        (own.requires.as_slice(), own.variant.as_str()),
        (&[Capability::Subgroups][..], "")
    );
    assert_eq!(own.body_name(), "demo::run");
    assert!(own.has_variant_facts());
    // A portable variant of a kernel that needs a capability: the empty set and a function.
    let portable =
        Record::parse(&variant_record_json("[]", "\"run_portable\""), SAMPLE_SLANG).unwrap();
    assert!(portable.requires.is_empty());
    assert_eq!(portable.variant, "run_portable");
    assert_eq!(portable.body_name(), "demo::run_portable");
    assert!(portable.has_variant_facts());
}

#[test]
fn a_schema_4_record_may_carry_a_shape_and_may_lack_a_source() {
    let json = variant_record_json("[\"subgroups\"]", "\"run_subgroups\"").replace(
        "  \"schema\": 4,\n",
        "  \"schema\": 4,\n  \"shape\": \"pixel\",\n",
    );
    let record = Record::parse(&json, SAMPLE_SLANG).unwrap();
    assert_eq!(record.shape, Shape::Pixel);
    assert_eq!(record.requires, [Capability::Subgroups]);
    // Without a `source` it is read like schema 2 and 3: the origin comes from its sidecars.
    let start = json.find("  \"source\": {").unwrap();
    let end = json.find("  \"workgroup_size\"").unwrap();
    let without = format!("{}{}", &json[..start], &json[end..]);
    assert!(!without.contains("\"source\""));
    let (site, schema, sited) = Record::parse_any(&without, SAMPLE_SLANG).unwrap();
    assert_eq!((schema, sited), (4, true));
    assert_eq!((site.file.as_str(), site.lines.len()), ("", 0));
}

#[test]
fn requires_out_of_canonical_order_is_refused_not_sorted() {
    // `Capability::ALL` has one member today, so a record cannot be out of order yet; the check is the order test
    // `parse_variant_facts` runs on the names as written, shown here on a longer list of names.
    let known = ["a", "b", "c"];
    assert_eq!(first_out_of_order(&["a", "b", "c"], &known), None);
    assert_eq!(first_out_of_order(&["a", "c"], &known), None);
    assert_eq!(first_out_of_order(&[], &known), None);
    assert_eq!(first_out_of_order(&["c"], &known), None);
    assert_eq!(first_out_of_order(&["b", "a"], &known), Some(("b", "a")));
    assert_eq!(
        first_out_of_order(&["a", "c", "b"], &known),
        Some(("c", "b"))
    );
    // A name that is not known is the caller's refusal, not an order problem.
    assert_eq!(first_out_of_order(&["z", "a"], &known), None);
    // A record whose names are in order is read; a repeat is still refused.
    let record = Record::parse(
        &variant_record_json("[\"subgroups\"]", "\"\""),
        SAMPLE_SLANG,
    )
    .unwrap();
    assert_eq!(record.requires, [Capability::Subgroups]);
    assert_eq!(
        Record::parse(
            &variant_record_json("[\"subgroups\", \"subgroups\"]", "\"\""),
            SAMPLE_SLANG
        )
        .unwrap_err(),
        "record: `requires`: `subgroups` appears twice"
    );
}

#[test]
fn a_schema_4_record_with_a_missing_or_malformed_fact_is_refused() {
    for (json, expected) in [
        (
            variant_record_json("[]", "\"\""),
            "record: schema 4 needs a capability in `requires` or a function in `variant` (a body with neither is written as schema 1, 2 or 3)",
        ),
        (
            variant_record_json("[\"wave\"]", "\"\""),
            "record: `requires`: unknown capability `wave` (this tool knows `subgroups`)",
        ),
        (
            variant_record_json("[\"subgroups\", \"subgroups\"]", "\"\""),
            "record: `requires`: `subgroups` appears twice",
        ),
        (
            variant_record_json("[3]", "\"\""),
            "record: `requires`: expected capability names (strings)",
        ),
        (
            variant_record_json("\"subgroups\"", "\"\""),
            "`requires` must be an array",
        ),
        (
            variant_record_json("[\"subgroups\"]", "7"),
            "record: `variant` must be a string",
        ),
        (
            broken(
                "  \"schema\": 1,\n",
                "  \"schema\": 4,\n  \"variant\": \"v\",\n",
            ),
            "record: missing `requires`",
        ),
        (
            broken(
                "  \"schema\": 1,\n",
                "  \"requires\": [\"subgroups\"],\n  \"schema\": 4,\n",
            ),
            "record: missing `variant`",
        ),
    ] {
        let error = error_of(&json);
        assert!(error.contains(expected), "{expected:?} not in {error:?}");
    }
}

#[test]
fn requires_and_variant_under_schema_1_2_or_3_are_refused() {
    let under_1 = broken(
        "  \"schema\": 1,\n",
        "  \"requires\": [],\n  \"schema\": 1,\n",
    );
    let under_1_variant = broken(
        "  \"schema\": 1,\n",
        "  \"schema\": 1,\n  \"variant\": \"v\",\n",
    );
    let under_2 = site_record_json().replace(
        "  \"schema\": 2,\n",
        "  \"requires\": [\"subgroups\"],\n  \"schema\": 2,\n",
    );
    let under_3 = pixel_record_json().replace(
        "  \"schema\": 3,\n",
        "  \"schema\": 3,\n  \"variant\": \"v\",\n",
    );
    for (json, schema, key) in [
        (under_1, 1, "requires"),
        (under_1_variant, 1, "variant"),
        (under_2, 2, "requires"),
        (under_3, 3, "variant"),
    ] {
        let error = Record::parse(&json, SAMPLE_SLANG).unwrap_err();
        assert!(
            error.contains(&format!("a schema {schema} record has no `{key}`"))
                && error.contains("schema 4 key"),
            "{error}"
        );
    }
}

#[test]
fn a_reader_of_schemas_1_to_3_refuses_a_schema_4_record() {
    // The number moves so that a reader from before M8 cannot read a subgroup body as the kernel's portable one.
    let before = [RECORD_SCHEMA, SITE_RECORD_SCHEMA, SHAPE_RECORD_SCHEMA];
    let json = variant_record_json("[\"subgroups\"]", "\"run_subgroups\"");
    let error = Record::parse_schemas(&json, SAMPLE_SLANG, &before).unwrap_err();
    assert!(
        error.contains("unsupported schema") && error.contains("schemas 1, 2 and 3"),
        "{error}"
    );
    assert!(Record::parse_any(&json, SAMPLE_SLANG).is_ok());
    // The old readers still read what they always read.
    for json in [
        SAMPLE_RECORD_JSON.to_owned(),
        site_record_json(),
        pixel_record_json(),
    ] {
        assert!(Record::parse_schemas(&json, SAMPLE_SLANG, &before).is_ok());
    }
}

#[test]
fn a_directory_of_the_bodies_of_a_kernel_reads_every_one() {
    let scratch = Scratch::new("variant records");
    let directory = scratch.0.join("records");
    fs::create_dir_all(&directory).unwrap();
    // The sample is the kernel's own body (schema 1); a second body of the kernel `demo::run` is the schema 4 record
    // of the variant `run_subgroups` under its own entry point and key.
    let entry = "gpu_demo_run_subgroups";
    let slang = SAMPLE_SLANG.replace("gpu_demo_run", entry);
    let key = key_of(entry, &slang);
    let json = variant_record_json("[\"subgroups\"]", "\"run_subgroups\"")
        .replace("gpu_demo_run", entry)
        .replace(SAMPLE_KEY, &key);
    fs::write(
        directory.join(format!("{SAMPLE_KEY}.kernel.json")),
        SAMPLE_RECORD_JSON,
    )
    .unwrap();
    fs::write(directory.join(format!("{SAMPLE_KEY}.slang")), SAMPLE_SLANG).unwrap();
    fs::write(directory.join(format!("{key}.kernel.json")), &json).unwrap();
    fs::write(directory.join(format!("{key}.slang")), &slang).unwrap();
    let mut records = read_records(&directory).unwrap();
    records.sort_by(|a, b| a.variant.cmp(&b.variant));
    assert_eq!(records.len(), 2);
    assert_eq!(records[0].body_name(), "demo::run");
    assert_eq!(records[1].body_name(), "demo::run_subgroups");
    assert_eq!(records[1].requires, [Capability::Subgroups]);
    assert!(
        records
            .iter()
            .all(|record| record.qualified_name() == "demo::run")
    );
}

const U32_JSON: &str = concat!(
    "{\"alignment\": 4, \"kind\": \"scalar\", \"name\": \"u32\", \"scalar\": \"u32\", \"size\": 4, ",
    "\"stride\": 4}"
);

/// The macro's JSON of `[T; count]` around an element object (m9.pa).
fn array_json(element: &str, count: u32, size: u32, alignment: u32) -> String {
    format!(
        "{{\"alignment\": {alignment}, \"count\": {count}, \"element\": {element}, \"kind\": \"array\", \
         \"name\": \"array\", \"size\": {size}, \"stride\": {size}}}"
    )
}

#[test]
fn an_array_layout_is_read_and_rebuilt_as_the_gust_type_layout() {
    let quad = array_json(U32_JSON, 4, 16, 4);
    let record = Record::parse(&with_out_layout(&quad, 16, "storage_v1"), SAMPLE_SLANG).unwrap();
    let layout = record.parameters[2].layout.as_ref().unwrap();
    assert_eq!(
        (layout.rules, layout.element_stride),
        (ShaderLayoutRules::StorageV1, 16)
    );
    let LayoutKindRecord::Array { element, count } = &layout.element.kind else {
        panic!("{:?}", layout.element.kind);
    };
    assert_eq!((*count, element.name.as_str(), element.size), (4, "u32", 4));
    assert!(!layout.element.holds_math_type());
    static U32: TypeLayout = TypeLayout::scalar("u32", ScalarKind::U32);
    assert_eq!(
        record.descriptor().parameters[2].resource_layout.unwrap(),
        ResourceLayout::storage_v1(TypeLayout::array(&U32, 4))
    );

    // An array of vectors holds a math type: the rules are the caller's (`storage_v2`), and the flag says so.
    let vec2 = "{\"alignment\": 8, \"count\": 2, \"kind\": \"vector\", \"name\": \"Vec2\", \"scalar\": \"f32\", \
                \"size\": 8, \"stride\": 8}";
    let pairs = array_json(vec2, 2, 16, 8);
    let record = Record::parse(&with_out_layout(&pairs, 16, "storage_v2"), SAMPLE_SLANG).unwrap();
    assert!(
        record.parameters[2]
            .layout
            .as_ref()
            .unwrap()
            .element
            .holds_math_type()
    );
}

#[test]
fn an_array_of_arrays_in_a_record_is_refused_by_path() {
    let inner = array_json(U32_JSON, 2, 8, 4);
    let nested = array_json(&inner, 2, 16, 4);
    let error = error_of(&with_out_layout(&nested, 16, "storage_v1"));
    assert!(
        error.contains("layout.element.element: an array of arrays"),
        "{error}"
    );
}

// ---- schema 5: the record of a split variant (m11.psplit-a, D209) ----

/// The Slang text of the sample's split: the sample's text plus the hidden uniform's declaration, as the emitter writes
/// it (the key hashes it, so the record's key is the key of this text and the entry point).
fn split_slang() -> String {
    format!(
        "[[vk::binding(2, 0)]] ConstantBuffer<__GustLaunchBase> __gust_launch_base;\n{SAMPLE_SLANG}"
    )
}

/// The hidden uniform's parameter record as the macro prints it, at binding `binding`.
fn launch_base_json(binding: u32) -> String {
    let word = |name: &str, offset: u32| {
        format!(
            "            {{\n              \"name\": \"{name}\",\n              \"offset\": {offset},\n              \"type\": {{\n                \"alignment\": 4,\n                \"kind\": \"scalar\",\n                \"name\": \"u32\",\n                \"scalar\": \"u32\",\n                \"size\": 4,\n                \"stride\": 4\n              }}\n            }}"
        )
    };
    let fields = [word("x", 0), word("y", 4), word("z", 8), word("pad", 12)].join(",\n");
    format!(
        "    {{\n      \"access\": \"read_only\",\n      \"binding\": {{\n        \"binding\": {binding},\n        \"group\": 0\n      }},\n      \"kind\": \"uniform\",\n      \"layout\": {{\n        \"element\": {{\n          \"alignment\": 16,\n          \"fields\": [\n{fields}\n          ],\n          \"kind\": \"struct\",\n          \"name\": \"__GustLaunchBase\",\n          \"size\": 16,\n          \"stride\": 16\n        }},\n        \"element_stride\": 16,\n        \"rules\": \"std140_v1\"\n      }},\n      \"name\": \"__gust_launch_base\",\n      \"rust_type\": \"__GustLaunchBase\"\n    }}"
    )
}

/// The sample record as the macro writes the sample's split: its own key, the three parameters and then the hidden
/// uniform, `requires` and `variant` (the body's own: none), and `split_of` the sample's key.
fn split_record_json(requires: &str, variant: &str) -> String {
    let key = key_of("gpu_demo_run", &split_slang());
    broken(
        "    }\n  ],\n  \"schema\": 1,\n",
        &format!(
            "    }},\n{}\n  ],\n  \"requires\": {requires},\n  \"schema\": 5,\n",
            launch_base_json(2)
        ),
    )
    .replacen(SAMPLE_KEY, &key, 1)
    .replace(
        "  },\n  \"workgroup_size\"",
        &format!(
            "  }},\n  \"split_of\": \"{SAMPLE_KEY}\",\n  \"variant\": {variant},\n  \"workgroup_size\""
        ),
    )
}

fn split_error(json: &str) -> String {
    Record::parse(json, &split_slang()).unwrap_err()
}

#[test]
fn a_schema_5_record_is_the_split_of_its_body_and_rebuilds_with_the_hidden_uniform() {
    let json = split_record_json("[]", "\"\"");
    let (record, schema, sited) = Record::parse_any(&json, &split_slang()).unwrap();
    assert_eq!((schema, sited), (5, false));
    assert!(record.is_split());
    assert_eq!(record.split_of.as_deref(), Some(SAMPLE_KEY));
    assert_ne!(record.key, SAMPLE_KEY);
    assert_eq!(record.key, key_of("gpu_demo_run", &split_slang()));
    // The kernel's own identity, a key of its own, the body's `requires` and `variant`.
    assert_eq!(record.qualified_name(), "demo::run");
    assert_eq!(record.entry_point, "gpu_demo_run");
    assert!(record.requires.is_empty() && record.variant.is_empty());
    assert!(!record.has_variant_facts());
    assert_eq!(record.slang, split_slang());
    // The body's parameters, then the hidden uniform, which is the descriptor's own, binding and layout included.
    assert_eq!(record.parameters[..3], sample().parameters[..]);
    let descriptor = record.descriptor();
    assert_eq!(descriptor.parameters.len(), 4);
    assert_eq!(
        descriptor.parameters[3],
        KernelDescriptor::__gust_launch_base_parameter(2)
    );
    // The records of the schemas before it are no splits.
    assert!(!sample().is_split() && sample().split_of.is_none());
}

#[test]
fn a_schema_5_record_keeps_the_requires_and_variant_of_its_body_and_may_lack_a_source() {
    let json = split_record_json("[\"subgroups\"]", "\"run_subgroups\"");
    let record = Record::parse(&json, &split_slang()).unwrap();
    assert_eq!(record.requires, [Capability::Subgroups]);
    assert_eq!(record.variant, "run_subgroups");
    assert!(record.has_variant_facts() && record.is_split());
    assert_eq!(record.body_name(), "demo::run_subgroups");
    // The split of a `par_for!` body has no `source`: it is read like schema 2, with sidecars.
    let start = json.find("  \"source\": {").unwrap();
    let end = start + json[start..].find("  },\n").unwrap() + "  },\n".len();
    let without = format!("{}{}", &json[..start], &json[end..]);
    let (record, schema, sited) = Record::parse_any(&without, &split_slang()).unwrap();
    assert_eq!((schema, sited), (5, true));
    assert!(record.file.is_empty() && record.lines.is_empty());
}

#[test]
fn a_schema_5_record_with_a_missing_or_malformed_split_of_is_refused() {
    let good = split_record_json("[]", "\"\"");
    let own = key_of("gpu_demo_run", &split_slang());
    for (what, bad, wanted) in [
        (
            "no split_of",
            good.replace(&format!("  \"split_of\": \"{SAMPLE_KEY}\",\n"), ""),
            "a schema 5 record needs `split_of`",
        ),
        (
            "not a string",
            good.replace(
                &format!("\"split_of\": \"{SAMPLE_KEY}\""),
                "\"split_of\": 7",
            ),
            "`split_of` must be a string",
        ),
        (
            "not hex",
            good.replace(
                &format!("\"split_of\": \"{SAMPLE_KEY}\""),
                "\"split_of\": \"ABC\"",
            ),
            "`split_of` must be 16 lower-case hex digits",
        ),
        (
            "its own key",
            good.replace(
                &format!("\"split_of\": \"{SAMPLE_KEY}\""),
                &format!("\"split_of\": \"{own}\""),
            ),
            "`split_of` is the record's own key",
        ),
        (
            "no requires",
            good.replace("  \"requires\": [],\n", ""),
            "missing `requires`",
        ),
        (
            "no variant",
            good.replace("  \"variant\": \"\",\n", ""),
            "missing `variant`",
        ),
    ] {
        let error = split_error(&bad);
        assert!(error.contains(wanted), "{what}: {error}");
    }
}

#[test]
fn split_of_under_schema_1_to_4_is_refused() {
    // The number is what keeps an older reader from reading a split as a kernel of its own.
    for schema in 1..=4 {
        let json = split_record_json("[\"subgroups\"]", "\"v\"")
            .replace("  \"schema\": 5,", &format!("  \"schema\": {schema},"));
        // A schema 4 record has requires and variant, a schema 1 to 3 one has neither: either way `split_of` is refused,
        // and for schema 1 to 3 the older refusal of `requires` comes first.
        let error = split_error(&json);
        assert!(
            error.contains("has no `split_of`") || error.contains("has no `requires`"),
            "{schema}: {error}"
        );
    }
    let plain = broken(
        "  \"schema\": 1,\n",
        "  \"schema\": 1,\n  \"split_of\": \"0123456789abcdef\",\n",
    );
    let error = error_of(&plain);
    assert!(
        error.contains("a schema 1 record has no `split_of` (it is a schema 5 key"),
        "{error}"
    );
    let schema_4 = variant_record_json("[\"subgroups\"]", "\"v\"").replace(
        "  \"schema\": 4,\n",
        "  \"schema\": 4,\n  \"split_of\": \"0123456789abcdef\",\n",
    );
    let error = error_of(&schema_4);
    assert!(
        error.contains("a schema 4 record has no `split_of` (it is a schema 5 key"),
        "{error}"
    );
}

#[test]
fn a_split_whose_last_parameter_is_not_the_hidden_uniform_is_refused() {
    let good = split_record_json("[]", "\"\"");
    for (what, bad) in [
        (
            "no hidden uniform",
            good.replace(&format!(",\n{}", launch_base_json(2)), ""),
        ),
        (
            "another name",
            good.replace("\"name\": \"__gust_launch_base\"", "\"name\": \"__gust_other\""),
        ),
        (
            "another layout size",
            good.replace("\"size\": 16", "\"size\": 32"),
        ),
        (
            "storage access",
            good.replace(
                "\"access\": \"read_only\",\n      \"binding\": {\n        \"binding\": 2",
                "\"access\": \"read_write\",\n      \"binding\": {\n        \"binding\": 2",
            ),
        ),
        (
            "no binding",
            good.replace(
                "\"binding\": {\n        \"binding\": 2,\n        \"group\": 0\n      },\n      \"kind\": \"uniform\"",
                "\"binding\": null,\n      \"kind\": \"uniform\"",
            ),
        ),
    ] {
        assert_ne!(bad, good, "{what}: the edit changed nothing");
        let error = split_error(&bad);
        assert!(
            error.contains("the last parameter of a split must be the hidden `__gust_launch_base` uniform"),
            "{what}: {error}"
        );
    }
}

#[test]
fn a_reader_of_schemas_1_to_4_refuses_a_schema_5_record() {
    let before = [
        RECORD_SCHEMA,
        SITE_RECORD_SCHEMA,
        SHAPE_RECORD_SCHEMA,
        VARIANT_RECORD_SCHEMA,
    ];
    let json = split_record_json("[]", "\"\"");
    let error = Record::parse_schemas(&json, &split_slang(), &before).unwrap_err();
    assert!(
        error.contains("unsupported schema") && error.contains("schemas 1, 2, 3 and 4"),
        "{error}"
    );
    assert!(Record::parse_any(&json, &split_slang()).is_ok());
    // The old readers still read what they always read.
    for json in [
        SAMPLE_RECORD_JSON.to_owned(),
        site_record_json(),
        pixel_record_json(),
        variant_record_json("[\"subgroups\"]", "\"v\""),
    ] {
        assert!(Record::parse_schemas(&json, SAMPLE_SLANG, &before).is_ok());
    }
}

#[test]
fn a_directory_with_a_body_and_its_split_reads_both() {
    let scratch = Scratch::new("split records");
    let directory = scratch.0.join("records");
    fs::create_dir_all(&directory).unwrap();
    let slang = split_slang();
    let key = key_of("gpu_demo_run", &slang);
    fs::write(
        directory.join(format!("{SAMPLE_KEY}.kernel.json")),
        SAMPLE_RECORD_JSON,
    )
    .unwrap();
    fs::write(directory.join(format!("{SAMPLE_KEY}.slang")), SAMPLE_SLANG).unwrap();
    fs::write(
        directory.join(format!("{key}.kernel.json")),
        split_record_json("[]", "\"\""),
    )
    .unwrap();
    fs::write(directory.join(format!("{key}.slang")), &slang).unwrap();
    let records = read_records(&directory).unwrap();
    assert_eq!(records.len(), 2);
    let split = records.iter().find(|record| record.is_split()).unwrap();
    let body = records.iter().find(|record| !record.is_split()).unwrap();
    assert_eq!(
        (split.key.as_str(), body.key.as_str()),
        (key.as_str(), SAMPLE_KEY)
    );
    assert_eq!(split.split_of.as_deref(), Some(body.key.as_str()));
    assert_eq!(split.qualified_name(), body.qualified_name());
}

/// The sample kernel as a schema 6 record: `reach` on its two storage parameters (`None` leaves one out).
fn reach_record_json(pairs: Option<&str>, out: Option<&str>) -> String {
    let mut json = broken(
        "  \"schema\": 1,\n",
        "  \"requires\": [],\n  \"schema\": 6,\n  \"variant\": \"\",\n",
    );
    for (name, reach) in [("pairs", pairs), ("out", out)] {
        if let Some(reach) = reach {
            let line = format!("      \"name\": \"{name}\",\n");
            assert!(json.contains(&line), "{name}");
            json = json.replacen(&line, &format!("{line}      \"reach\": {reach},\n"), 1);
        }
    }
    json
}

const READS_ANY: &str = "{\"read\": \"any\", \"write\": \"none\"}";
const WRITES_OWN: &str = "{\"read\": \"none\", \"write\": \"own\"}";

#[test]
fn a_schema_6_record_carries_the_reach_of_its_storage_parameters() {
    let json = reach_record_json(Some(READS_ANY), Some(WRITES_OWN));
    let (record, schema, sited) = Record::parse_any(&json, SAMPLE_SLANG).unwrap();
    assert_eq!((schema, sited), (6, false));
    assert_eq!(
        record.split_of, None,
        "`split_of` is optional under schema 6"
    );
    let reaches: Vec<Option<ParameterReach>> = record
        .parameters
        .iter()
        .map(|parameter| parameter.reach)
        .collect();
    assert_eq!(
        reaches,
        [
            None,
            Some(ParameterReach {
                read: Reach::Any,
                write: Reach::None
            }),
            Some(ParameterReach {
                read: Reach::None,
                write: Reach::Own
            }),
        ]
    );
    // One parameter with a reach is enough; the other has none.
    let one = reach_record_json(None, Some(WRITES_OWN));
    let (record, _, _) = Record::parse_any(&one, SAMPLE_SLANG).unwrap();
    assert!(record.parameters[1].reach.is_none() && record.parameters[2].reach.is_some());
}

#[test]
fn the_reach_values_are_ordered_none_own_any_and_a_join_takes_the_larger_per_direction() {
    assert!(Reach::None < Reach::Own && Reach::Own < Reach::Any);
    let a = ParameterReach {
        read: Reach::Any,
        write: Reach::None,
    };
    let b = ParameterReach {
        read: Reach::Own,
        write: Reach::Own,
    };
    let joined = ParameterReach {
        read: Reach::Any,
        write: Reach::Own,
    };
    assert_eq!(a.join(b), joined);
    assert_eq!(b.join(a), joined);
    assert_eq!(a.join(a), a);
}

#[test]
fn a_schema_6_record_without_any_reach_or_with_a_bad_one_is_refused() {
    let none = reach_record_json(None, None);
    let error = Record::parse_any(&none, SAMPLE_SLANG).unwrap_err();
    assert!(error.contains("needs a `reach`"), "{error}");
    let unknown = reach_record_json(Some("{\"read\": \"all\", \"write\": \"none\"}"), None);
    let error = Record::parse_any(&unknown, SAMPLE_SLANG).unwrap_err();
    assert!(
        error.contains("parameters[1].reach: unknown reach `all` for `read`"),
        "{error}"
    );
    let half = reach_record_json(Some("{\"read\": \"own\"}"), None);
    assert!(Record::parse_any(&half, SAMPLE_SLANG).is_err());
    let number = reach_record_json(Some("{\"read\": 1, \"write\": \"none\"}"), None);
    assert!(Record::parse_any(&number, SAMPLE_SLANG).is_err());
    // A parameter that is not a storage buffer has no reach.
    let on_invocation = reach_record_json(Some(READS_ANY), None).replacen(
        "      \"name\": \"id\",\n",
        &format!("      \"name\": \"id\",\n      \"reach\": {READS_ANY},\n"),
        1,
    );
    let error = Record::parse_any(&on_invocation, SAMPLE_SLANG).unwrap_err();
    assert!(
        error.contains("parameters[0]: only a storage parameter has a `reach`"),
        "{error}"
    );
}

#[test]
fn reach_is_refused_by_name_in_every_earlier_schema() {
    let with_reach = |json: String, slang: &str| {
        let line = "      \"name\": \"pairs\",\n";
        assert!(json.contains(line));
        let json = json.replacen(line, &format!("{line}      \"reach\": {READS_ANY},\n"), 1);
        Record::parse_any(&json, slang).unwrap_err()
    };
    let schemas: [(u32, String, String); 3] = [
        (1, SAMPLE_RECORD_JSON.to_owned(), SAMPLE_SLANG.to_owned()),
        (
            4,
            variant_record_json("[\"subgroups\"]", "\"run_subgroups\""),
            SAMPLE_SLANG.to_owned(),
        ),
        (5, split_record_json("[]", "\"\""), split_slang()),
    ];
    for (schema, json, slang) in schemas {
        let error = with_reach(json, &slang);
        assert!(
            error.contains(&format!("a schema {schema} record has no `reach`")),
            "{error}"
        );
    }
    let site = site_record_json().replacen(
        "      \"name\": \"pairs\",\n",
        &format!("      \"name\": \"pairs\",\n      \"reach\": {READS_ANY},\n"),
        1,
    );
    let error = Record::parse_any(&site, SAMPLE_SLANG).unwrap_err();
    assert!(error.contains("has no `reach`"), "{error}");
}

#[test]
fn a_reader_of_schemas_1_to_5_refuses_a_schema_6_record_and_still_reads_what_it_read() {
    let before = [
        RECORD_SCHEMA,
        SITE_RECORD_SCHEMA,
        SHAPE_RECORD_SCHEMA,
        VARIANT_RECORD_SCHEMA,
        SPLIT_RECORD_SCHEMA,
    ];
    let json = reach_record_json(Some(READS_ANY), None);
    let error = Record::parse_schemas(&json, SAMPLE_SLANG, &before).unwrap_err();
    assert!(
        error.contains("unsupported schema") && error.contains("schemas 1, 2, 3, 4 and 5"),
        "{error}"
    );
    // A record without `reach` is read as before, whatever its schema, and has none.
    for json in [
        SAMPLE_RECORD_JSON.to_owned(),
        variant_record_json("[\"subgroups\"]", "\"run_subgroups\""),
    ] {
        let (record, _, _) = Record::parse_any(&json, SAMPLE_SLANG).unwrap();
        assert!(
            record
                .parameters
                .iter()
                .all(|parameter| parameter.reach.is_none())
        );
    }
    let (split, schema, _) =
        Record::parse_any(&split_record_json("[]", "\"\""), &split_slang()).unwrap();
    assert_eq!(schema, 5);
    assert!(
        split
            .parameters
            .iter()
            .all(|parameter| parameter.reach.is_none())
    );
}

#[test]
fn a_split_under_schema_6_copies_its_bodys_reach() {
    let json = split_record_json("[]", "\"\"")
        .replacen("\"schema\": 5", "\"schema\": 6", 1)
        .replacen(
            "      \"name\": \"pairs\",\n",
            &format!("      \"name\": \"pairs\",\n      \"reach\": {READS_ANY},\n"),
            1,
        );
    let (record, schema, _) = Record::parse_any(&json, &split_slang()).unwrap();
    assert_eq!(schema, 6);
    assert!(record.is_split());
    assert_eq!(
        record.parameters[1].reach.map(|reach| reach.read),
        Some(Reach::Any)
    );
}

/// The schema 7 golden of `gust-macros` (a body from two Rust files; `a_record_over_two_files_is_schema_7_and_matches_the_golden` holds the
/// writer to it), with the key of this crate's sample text, whose parameters it shares.
fn files_record_json() -> String {
    let golden = include_str!("../../gust-macros/tests/golden/sample.files.kernel.json")
        .replace("\r\n", "\n");
    let placeholder = "\"key\": \"0123456789abcdef\"";
    assert!(golden.contains(placeholder));
    golden.replacen(placeholder, &format!("\"key\": \"{SAMPLE_KEY}\""), 1)
}

#[test]
fn a_schema_7_record_reads_its_file_table_and_rebuilds_the_descriptor_with_it() {
    let (record, schema, sited) = Record::parse_any(&files_record_json(), SAMPLE_SLANG).unwrap();
    assert_eq!((schema, sited), (7, false));
    assert_eq!(record.file, "src/lib.rs");
    // `lines` is the own file's, as under every other schema; the whole table is `file_table`.
    assert_eq!(record.lines, [[3, 9, 12]]);
    let table = record.file_table.as_ref().unwrap();
    assert_eq!(table.files, ["src/lib.rs", "src/shared.rs"]);
    assert_eq!(table.lines, [[3, 9, 12, 0], [5, 5, 14, 1]]);

    let descriptor = record.descriptor();
    assert_eq!(descriptor.source.file, "src/lib.rs");
    assert_eq!(
        descriptor.source.lines,
        [LineSpan {
            slang_start: 3,
            slang_end: 9,
            rust_line: 12
        }]
    );
    let files = descriptor.source_files();
    assert_eq!(files.files, ["src/lib.rs", "src/shared.rs"]);
    assert_eq!(
        files.lines,
        [FileLine::new(3, 9, 0, 12), FileLine::new(5, 5, 1, 14)]
    );
    // A record of one file has no table, and its descriptor says so.
    assert!(sample().file_table.is_none());
    assert_eq!(*sample().descriptor().source_files(), SourceFiles::NONE);
}

#[test]
fn a_schema_7_record_keeps_the_grammar_of_schema_6_reach_optional_and_shape_allowed() {
    // `reach` is optional under 7 (it is required under 6).
    let json = files_record_json().replacen(
        "      \"name\": \"pairs\",\n",
        &format!("      \"name\": \"pairs\",\n      \"reach\": {READS_ANY},\n"),
        1,
    );
    let (record, _, _) = Record::parse_any(&json, SAMPLE_SLANG).unwrap();
    assert_eq!(
        record.parameters[1].reach.map(|reach| reach.read),
        Some(Reach::Any)
    );
    let json = files_record_json().replacen(
        "  \"requires\"",
        "  \"shape\": \"pixel\",\n  \"requires\"",
        1,
    );
    let (record, _, _) = Record::parse_any(&json, SAMPLE_SLANG).unwrap();
    assert_eq!(record.shape, Shape::Pixel);
}

#[test]
fn a_schema_7_record_that_breaks_its_file_table_is_refused() {
    let cases = [
        // One file is schema 1 to 6's business.
        (
            "\"files\": [\n      \"src/lib.rs\",\n      \"src/shared.rs\"\n    ]",
            "\"files\": [\"src/lib.rs\"]",
            "at least two files",
        ),
        (
            "\"src/lib.rs\",\n      \"src/shared.rs\"",
            "\"src/shared.rs\",\n      \"src/lib.rs\"",
            "`files[0]` must be the record's own `file`",
        ),
        (
            "\"src/lib.rs\",\n      \"src/shared.rs\"",
            "\"src/lib.rs\",\n      \"src/lib.rs\"",
            "listed twice",
        ),
        (
            "\"src/lib.rs\",\n      \"src/shared.rs\"",
            "\"src/lib.rs\",\n      \"\"",
            "expected a non-empty path",
        ),
        (
            "[5, 5, 14, 1]",
            "[5, 5, 14, 2]",
            "file 2 is not in `source.files`",
        ),
        (
            "[5, 5, 14, 1]",
            "[5, 5, 14]",
            "expected [slang_start, slang_end, rust_line, file]",
        ),
        (
            "[5, 5, 14, 1]",
            "[5, 5, 14, \"1\"]",
            "expected four numbers",
        ),
    ];
    for (from, to, wanted) in cases {
        let json = files_record_json();
        assert!(json.contains(from), "{from}");
        let error = Record::parse_any(&json.replacen(from, to, 1), SAMPLE_SLANG).unwrap_err();
        assert!(error.contains(wanted), "{wanted}: {error}");
    }
    // `source.files` is a schema 7 key: an earlier number that carries one is malformed, not a plain record.
    // (With a `reach`, which schema 6 requires, so the refusal is the `files` one.)
    let json = files_record_json()
        .replacen("\"schema\": 7", "\"schema\": 6", 1)
        .replacen(
            "      \"name\": \"pairs\",\n",
            &format!("      \"name\": \"pairs\",\n      \"reach\": {READS_ANY},\n"),
            1,
        );
    let error = Record::parse_any(&json, SAMPLE_SLANG).unwrap_err();
    assert!(
        error.contains("a schema 6 record has no `files`"),
        "{error}"
    );
    // The same under schema 1, the plain record.
    let own = "    \"file\": \"src/lib.rs\",\n";
    assert!(SAMPLE_RECORD_JSON.contains(own));
    let json = SAMPLE_RECORD_JSON.replacen(
        own,
        &format!("{own}    \"files\": [\"src/lib.rs\", \"src/shared.rs\"],\n"),
        1,
    );
    let error = Record::parse_any(&json, SAMPLE_SLANG).unwrap_err();
    assert!(
        error.contains("a schema 1 record has no `files`"),
        "{error}"
    );
    // An index above 16 bits is refused, not clamped.
    let json = files_record_json().replacen("[5, 5, 14, 1]", "[5, 5, 14, 65536]", 1);
    let error = Record::parse_any(&json, SAMPLE_SLANG).unwrap_err();
    assert!(error.contains("is above 65535"), "{error}");
    // And a schema 7 record without `files` is not one.
    let without = "    \"files\": [\n      \"src/lib.rs\",\n      \"src/shared.rs\"\n    ],\n";
    let json = files_record_json();
    assert!(json.contains(without));
    let error = Record::parse_any(&json.replacen(without, "", 1), SAMPLE_SLANG).unwrap_err();
    assert!(error.contains("files"), "{error}");
}

#[test]
fn a_reader_of_schemas_1_to_6_refuses_a_schema_7_record() {
    let before = [
        RECORD_SCHEMA,
        SITE_RECORD_SCHEMA,
        SHAPE_RECORD_SCHEMA,
        VARIANT_RECORD_SCHEMA,
        SPLIT_RECORD_SCHEMA,
        REACH_RECORD_SCHEMA,
    ];
    let error = Record::parse_schemas(&files_record_json(), SAMPLE_SLANG, &before).unwrap_err();
    assert!(
        error.contains("unsupported schema") && error.contains("schemas 1, 2, 3, 4, 5 and 6"),
        "{error}"
    );
}

/// The stage record the macro writes (the fixture its own test compares byte for byte), with the key of this crate's
/// sample text, parses with the reach on both storage parameters.
#[test]
fn the_stage_record_the_macro_writes_parses_with_its_reach() {
    let written = include_str!("testdata/reach/stage.kernel.json").replace("\r\n", "\n");
    let json = written.replacen("0123456789abcdef", SAMPLE_KEY, 1);
    let (record, schema, _) = Record::parse_any(&json, SAMPLE_SLANG).unwrap();
    assert_eq!(schema, 6);
    let reaches: Vec<Option<ParameterReach>> = record
        .parameters
        .iter()
        .map(|parameter| parameter.reach)
        .collect();
    assert_eq!(
        reaches,
        [
            None,
            Some(ParameterReach {
                read: Reach::Own,
                write: Reach::None
            }),
            Some(ParameterReach {
                read: Reach::None,
                write: Reach::Own
            }),
        ]
    );
}

#[test]
fn reach_files_beside_a_record_are_joined_into_it_whatever_their_names_sort_to() {
    let scratch = Scratch::new("reach files");
    let directory = scratch.0.join("records");
    fs::create_dir_all(&directory).unwrap();
    let write = |name: &str, text: &str| fs::write(directory.join(name), text).unwrap();
    write(
        &format!("{SAMPLE_KEY}.kernel.json"),
        &reach_record_json(Some(WRITES_OWN), Some(WRITES_OWN)),
    );
    write(&format!("{SAMPLE_KEY}.slang"), SAMPLE_SLANG);
    // Two more stages: one reads `pairs` anywhere, the other writes `out` anywhere.
    write(
        &format!("{SAMPLE_KEY}.ffffffffffffffff.reach.json"),
        &reach_record_json(Some(READS_ANY), Some(WRITES_OWN)),
    );
    write(
        &format!("{SAMPLE_KEY}.0000000000000001.reach.json"),
        &reach_record_json(
            Some(WRITES_OWN),
            Some("{\"read\": \"none\", \"write\": \"any\"}"),
        ),
    );
    let records = read_records(&directory).unwrap();
    let [record] = &records[..] else {
        panic!("{records:?}");
    };
    let reaches: Vec<Option<ParameterReach>> = record
        .parameters
        .iter()
        .map(|parameter| parameter.reach)
        .collect();
    assert_eq!(
        reaches,
        [
            None,
            Some(ParameterReach {
                read: Reach::Any,
                write: Reach::Own
            }),
            Some(ParameterReach {
                read: Reach::None,
                write: Reach::Any
            }),
        ]
    );
    // A reach file of another key, or with a name that is not a hash, is a mixed-up directory.
    write(
        &format!("{SAMPLE_KEY}.zz.reach.json"),
        &reach_record_json(Some(READS_ANY), Some(WRITES_OWN)),
    );
    assert!(
        read_records(&directory)
            .unwrap_err()
            .contains("unexpected file")
    );
}

/// The sited stage record the macro writes (its golden, kept byte equal by an xtask test), with the key of this crate's
/// sample text and the given reach on its two storage parameters. The golden's own reach is `pairs` read own and `out`
/// write own.
fn sited_stage_json(pairs: &str, out: &str) -> String {
    let written = include_str!("testdata/reach/stage.site.kernel.json").replace("\r\n", "\n");
    assert!(!written.contains("\"source\""));
    let mut json = written.replacen("0123456789abcdef", SAMPLE_KEY, 1);
    for (name, read, write, new) in [("pairs", "own", "none", pairs), ("out", "none", "own", out)] {
        let block = format!(
            "\"name\": \"{name}\",\n      \"reach\": {{\n        \"read\": \"{read}\",\n        \"write\": \"{write}\"\n      }}"
        );
        assert!(json.contains(&block), "{name}");
        json = json.replacen(
            &block,
            &format!("\"name\": \"{name}\",\n      \"reach\": {new}"),
            1,
        );
    }
    json
}

#[test]
fn a_batch_stage_record_without_a_source_joins_its_reach_files_beside_its_sites() {
    // A stage's record is a call-site record (no `source`, its sites in a sidecar) of schema 6, as the macro writes it.
    let scratch = Scratch::new("sited reach");
    let directory = scratch.0.join("records");
    fs::create_dir_all(&directory).unwrap();
    let write = |name: &str, text: &str| fs::write(directory.join(name), text).unwrap();
    write(
        &format!("{SAMPLE_KEY}.kernel.json"),
        &sited_stage_json(WRITES_OWN, WRITES_OWN),
    );
    write(&format!("{SAMPLE_KEY}.slang"), SAMPLE_SLANG);
    write(SITE_LIB_NAME, SITE_LIB_JSON);
    write(
        &format!("{SAMPLE_KEY}.ffffffffffffffff.reach.json"),
        &sited_stage_json(READS_ANY, WRITES_OWN),
    );
    let records = read_records(&directory).unwrap();
    let [record] = &records[..] else {
        panic!("{records:?}");
    };
    assert_eq!(record.sites.len(), 1);
    assert_eq!(
        record.parameters[1].reach,
        Some(ParameterReach {
            read: Reach::Any,
            write: Reach::Own
        })
    );
}

#[test]
fn a_reach_file_that_differs_from_its_record_outside_reach_is_refused() {
    let other_size = |json: String| {
        assert!(json.contains("\"workgroup_size\": [64, 1, 1]"));
        json.replace(
            "\"workgroup_size\": [64, 1, 1]",
            "\"workgroup_size\": [32, 1, 1]",
        )
    };
    // The unsited case is the plain record; the sited case is the macro's sited golden.
    let record = |is_sited: bool, pairs: &str, out: &str| {
        if is_sited {
            sited_stage_json(pairs, out)
        } else {
            reach_record_json(Some(pairs), Some(out))
        }
    };
    for is_sited in [false, true] {
        let scratch = Scratch::new("reach file of another kernel");
        let directory = scratch.0.join("records");
        fs::create_dir_all(&directory).unwrap();
        let write = |name: &str, text: &str| fs::write(directory.join(name), text).unwrap();
        write(
            &format!("{SAMPLE_KEY}.kernel.json"),
            &record(is_sited, WRITES_OWN, WRITES_OWN),
        );
        write(&format!("{SAMPLE_KEY}.slang"), SAMPLE_SLANG);
        if is_sited {
            write(SITE_LIB_NAME, SITE_LIB_JSON);
        }
        write(
            &format!("{SAMPLE_KEY}.ffffffffffffffff.reach.json"),
            &other_size(record(is_sited, READS_ANY, WRITES_OWN)),
        );
        let error = read_records(&directory).unwrap_err();
        assert!(
            error.contains("it is not a record of the same kernel"),
            "sited {is_sited}: {error}"
        );
    }
}
