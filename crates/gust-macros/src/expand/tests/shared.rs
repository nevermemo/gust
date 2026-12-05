//! The line tables of an importer over two files (m14.g1inc, step 2b): the body's record, the split's record and the
//! descriptor are made from one table, and a file with no safe path loses its lines in all of them. A unit test has no
//! second real file, so the file of each span comes from the seam of `with_span_file`, keyed by line.

use super::*;
use crate::slang::with_span_file;

/// An importer module: the shared helper is on lines 2 to 4, the importer's own kernel after it.
const IMPORTER: &str = "mod update {\npub fn double(v: f32) -> f32 {\n    v * 2.0\n}\n#[kernel]\npub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<f32>) {\n    let i = id.x;\n    if i < out.len() { out[i] = double(out[i]); }\n}\n}";

/// What one expansion of [`IMPORTER`] made: the tokens, and the text of the body's record and of the split's.
struct Expanded {
    text: String,
    body: String,
    split: String,
}

/// Expands [`IMPORTER`] in export mode with the shared helper's file named `shared_file` (under `src/`) and the
/// importer's `src/update.rs`.
fn expand_importer(name: &str, shared_file: &str) -> Expanded {
    let scratch = Scratch::new(name);
    let root = scratch.0.display().to_string().replace('\\', "/");
    let own = format!("{root}/src/update.rs");
    let shared = format!("{root}/src/{shared_file}");
    let records = scratch.0.join("records");
    let mut environment = environment(Some(&scratch.0), Some(&records));
    environment.reported_file = Some(own.clone());
    let module: syn::ItemMod = crate::diagnostics::testing::parse_str(IMPORTER).unwrap();
    let import = Shared {
        count: 1,
        path: syn::parse_quote!(crate::shared::common),
    };
    let text = with_span_file(
        move |span| {
            if (2..=4).contains(&span.start().line) {
                shared.clone()
            } else {
                own.clone()
            }
        },
        || {
            expand_in_shared(
                module,
                &environment,
                Profile::Other,
                &routing::Request::none(),
                Some(&import),
            )
            .unwrap()
            .to_string()
        },
    );
    let mut body = None;
    let mut split = None;
    for entry in fs::read_dir(records.join("demo-crate")).unwrap() {
        let path = entry.unwrap().path();
        if !path.to_string_lossy().ends_with(".kernel.json") {
            continue;
        }
        let json = fs::read_to_string(path).unwrap();
        if json.contains("\"split_of\"") {
            split = Some(json);
        } else {
            body = Some(json);
        }
    }
    Expanded {
        text,
        body: body.expect("the body's record"),
        split: split.expect("the split's record"),
    }
}

/// The `FileLine::new(slang_start, slang_end, file, rust_line)` calls of `text`, as numbers.
fn file_lines(text: &str) -> Vec<[u32; 4]> {
    text.split("FileLine :: new (")
        .skip(1)
        .map(|part| {
            let numbers: Vec<u32> = part
                .split(')')
                .next()
                .unwrap()
                .split(',')
                .map(|number| {
                    number
                        .trim()
                        .trim_end_matches("u32")
                        .trim_end_matches("u16")
                        .parse()
                        .expect("a number")
                })
                .collect();
            numbers.try_into().expect("four numbers")
        })
        .collect()
}

#[test]
fn an_importer_over_two_files_has_one_table_in_the_descriptor_the_body_record_and_the_split_record()
{
    let made = expand_importer("shared-two-files", "shared.rs");
    // The descriptor of the body and of the split each carry the whole table.
    assert_eq!(
        made.text.matches("with_source_files").count(),
        2,
        "{}",
        made.text
    );
    assert!(made.text.contains("\"src/shared.rs\""), "{}", made.text);
    let lines = file_lines(&made.text);
    assert!(!lines.is_empty(), "{}", made.text);
    // Schema 7 in both records, with the files own first.
    for (which, json) in [("body", &made.body), ("split", &made.split)] {
        assert!(json.contains("\"schema\": 7"), "{which}: {json}");
        let files = json.split("\"files\"").nth(1).expect(json);
        let own = files.find("\"src/update.rs\"").expect(json);
        let shared = files.find("\"src/shared.rs\"").expect(json);
        assert!(own < shared, "{which}: {json}");
    }
    // The shared helper's lines are file 1 and the helper's own lines, 2 to 4; every entry of the descriptor is an
    // entry of one of the records.
    assert!(lines.iter().any(|line| line[2] == 1), "{}", made.text);
    for [start, end, file, rust_line] in lines {
        // The table is the whole one: the importer's own lines (file 0) and the helper's (file 1).
        assert_eq!(
            file == 1,
            (2..=4).contains(&rust_line),
            "line {rust_line} in file {file}"
        );
        let entry = format!("[{start}, {end}, {rust_line}, {file}]");
        assert!(
            made.body.contains(&entry) || made.split.contains(&entry),
            "{entry} is in neither record: {} {}",
            made.body,
            made.split
        );
    }
    // The own file's lines of the importer's kernel are the descriptor's `source`, and not the helper's.
    let source = made
        .text
        .split("source : :: gust :: SourceOrigin")
        .nth(1)
        .expect("a source");
    assert!(source.contains("\"src/update.rs\""), "{source}");
    assert!(
        !source
            .split("with_source_files")
            .next()
            .unwrap()
            .contains("rust_line : 3u32"),
        "{source}"
    );
}

#[test]
fn a_shared_file_with_an_unsafe_name_loses_its_lines_and_the_records_still_agree_with_the_descriptor()
 {
    let made = expand_importer("shared-unsafe", "my shared.rs");
    // No line of the shared file is left, so the table names one file: no `SourceFiles`, and schema 1 and 5 records.
    assert_eq!(
        made.text.matches("with_source_files").count(),
        0,
        "{}",
        made.text
    );
    assert!(!made.text.contains("shared.rs"), "{}", made.text);
    assert!(made.body.contains("\"schema\": 1"), "{}", made.body);
    assert!(made.split.contains("\"schema\": 5"), "{}", made.split);
    for json in [&made.body, &made.split] {
        assert!(json.contains("\"file\": \"src/update.rs\""), "{json}");
        assert!(!json.contains("shared"), "{json}");
    }
    // None of the helper's lines (2 to 4) is in the descriptor or in the records: every `rust_line` is the kernel's.
    let source = made
        .text
        .split("source : :: gust :: SourceOrigin")
        .nth(1)
        .expect("a source");
    let mut seen = 0;
    for part in source.split("rust_line : ").skip(1) {
        let line: u32 = part
            .chars()
            .take_while(char::is_ascii_digit)
            .collect::<String>()
            .parse()
            .unwrap();
        assert!(line >= 5, "the helper's line {line} is in the descriptor");
        seen += 1;
    }
    assert!(seen > 0, "{}", made.text);
}

/// N1: a body whose own file has no safe name has no origin, and the record says the same: an empty file and no lines.
#[test]
fn a_body_from_an_unsafe_file_has_an_unknown_source_and_a_record_with_no_file_and_no_lines() {
    let scratch = Scratch::new("shared-unsafe-own");
    let root = scratch.0.display().to_string().replace('\\', "/");
    let own = format!("{root}/src/my update.rs");
    let records = scratch.0.join("records");
    let mut environment = environment(Some(&scratch.0), Some(&records));
    environment.reported_file = Some(own.clone());
    let module: syn::ItemMod = crate::diagnostics::testing::parse_str(IMPORTER).unwrap();
    let import = Shared {
        count: 1,
        path: syn::parse_quote!(crate::shared::common),
    };
    let shared = format!("{root}/src/shared.rs");
    let text = with_span_file(
        move |span| {
            if (2..=4).contains(&span.start().line) {
                shared.clone()
            } else {
                own.clone()
            }
        },
        || {
            expand_in_shared(
                module,
                &environment,
                Profile::Other,
                &routing::Request::none(),
                Some(&import),
            )
            .unwrap()
            .to_string()
        },
    );
    assert!(text.contains("SourceOrigin :: UNKNOWN"), "{text}");
    assert!(!text.contains("with_source_files"), "{text}");
    let mut checked = 0;
    for entry in fs::read_dir(records.join("demo-crate")).unwrap() {
        let path = entry.unwrap().path();
        if !path.to_string_lossy().ends_with(".kernel.json") {
            continue;
        }
        let json = fs::read_to_string(path).unwrap();
        assert!(json.contains("\"file\": \"\""), "{json}");
        assert!(json.contains("\"lines\": []"), "{json}");
        checked += 1;
    }
    assert_eq!(checked, 2, "a body and its split");
}
