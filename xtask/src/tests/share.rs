//! Tests of `cargo xtask check-share`: the readers of what it parses and the edits it makes, and what the fixture must
//! hold for them. Hermetic: no cargo child, no build.

use super::{
    Diagnostic, Edit, FIXTURE_CRATES, FIXTURE_DIR, Keys, SHARED_FILE, TAIL_LINE, compiling_crates,
    diagnostics, edited, not_compiled, parse_keys,
};
use std::{fs, path::Path};

fn fixture(relative: &str) -> String {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("the workspace root");
    let path = root.join(FIXTURE_DIR).join(relative);
    fs::read_to_string(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

#[test]
fn the_keys_and_file_tables_are_read_from_the_printed_lines() {
    let text = "key alpha 0123456789abcdef\nfiles alpha a/alpha.rs,a/shared.rs\n\
                key beta fedcba9876543210\nfiles beta a/beta.rs,a/shared.rs\n";
    assert_eq!(
        parse_keys(text),
        Ok(Keys {
            alpha: "0123456789abcdef".into(),
            beta: "fedcba9876543210".into(),
            alpha_files: vec!["a/alpha.rs".into(), "a/shared.rs".into()],
            beta_files: vec!["a/beta.rs".into(), "a/shared.rs".into()],
        })
    );
}

#[test]
fn a_missing_duplicate_or_malformed_key_is_refused() {
    let both = "files alpha a\nfiles beta b\n";
    assert!(parse_keys(both).unwrap_err().contains("0 key lines"));
    let short = "key alpha 123\nkey beta fedcba9876543210\nfiles alpha a\nfiles beta b\n";
    assert!(
        parse_keys(short)
            .unwrap_err()
            .contains("not a 16-digit key")
    );
    let twice = "key alpha 0123456789abcdef\nkey alpha 0123456789abcdef\n";
    assert!(parse_keys(twice).unwrap_err().contains("2 key lines"));
}

#[test]
fn compiling_lines_name_the_packages_in_order() {
    let output = "   Compiling gust-compute-macros v0.2.0 (C:\\repo\\crates\\gust-macros)\n\
                  warning: something\n\
                  Compiling share-kernels v0.0.0 (C:\\scratch\\kernels)\n\
                     Compiling share-keys v0.0.0 (/scratch/keys)\n\
                  Finished `dev` profile in 3.0s\n";
    assert_eq!(
        compiling_crates(output),
        ["gust-compute-macros", "share-kernels", "share-keys"]
    );
    assert!(compiling_crates("Finished `dev` profile\n").is_empty());
}

#[test]
fn a_rebuild_must_have_compiled_both_fixture_crates() {
    let both = ["share-kernels".to_owned(), "share-keys".to_owned()];
    assert!(not_compiled(&both).is_empty());
    assert_eq!(not_compiled(&both[..1]), ["share-keys"]);
    assert_eq!(not_compiled(&[]), ["share-kernels", "share-keys"]);
}

#[test]
fn short_format_errors_give_file_line_column_and_text() {
    // The shapes cargo printed in the measured run: the GUST error has the code in brackets after `error:`.
    let output = "kernels\\src\\parts\\shared_lib.rs:30:19: error: [GUST-E0316] references are not part of the Rust-to-Slang value model\n\
                  C:\\scratch\\kernels\\src\\alpha.rs:3:1: error[E0425]: cannot find value `x`\n\
                  error: could not compile `share-kernels` (lib) due to 2 previous errors\n\
                  kernels/src/beta.rs:4:5: warning: unused variable\n";
    assert_eq!(
        diagnostics(output),
        [
            Diagnostic {
                file: "kernels/src/parts/shared_lib.rs".into(),
                line: 30,
                column: 19,
                text:
                    "error: [GUST-E0316] references are not part of the Rust-to-Slang value model"
                        .into(),
            },
            Diagnostic {
                file: "C:/scratch/kernels/src/alpha.rs".into(),
                line: 3,
                column: 1,
                text: "error[E0425]: cannot find value `x`".into(),
            },
        ]
    );
}

const SAMPLE: &str = "pub fn kinetic(a: Agent) -> f32 {\n        0.5 * a.vel * a.vel\n    }\n";

#[test]
fn the_number_and_comment_edits_move_no_line() {
    let (number, place) = edited(SAMPLE, Edit::Number, "").unwrap();
    assert_eq!(place, None);
    assert_eq!(number.lines().count(), SAMPLE.lines().count());
    assert!(number.contains("        0.25 * a.vel * a.vel\n"));
    let (comment, place) = edited(SAMPLE, Edit::Comment, "").unwrap();
    assert_eq!(place, None);
    assert_eq!(comment.lines().count(), SAMPLE.lines().count());
    assert!(comment.contains("        0.5 * a.vel * a.vel // comment only\n"));
}

#[test]
fn an_insert_goes_before_the_line_with_its_indent_and_reports_the_token() {
    let (text, place) = edited(SAMPLE, Edit::Insert("let bad = &a;"), "&a").unwrap();
    // The statement is the second line; its `&` follows eight spaces and `let bad = `.
    assert_eq!(place, Some((2, 8 + "let bad = ".len() as u32 + 1)));
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines[1], "        let bad = &a;");
    assert_eq!(lines[2], "        0.5 * a.vel * a.vel");
    assert_eq!(lines.len(), SAMPLE.lines().count() + 1);
}

#[test]
fn edits_keep_the_line_endings_of_the_file() {
    let crlf = SAMPLE.replace('\n', "\r\n");
    let (text, _) = edited(&crlf, Edit::Insert("let bad = &a;"), "&a").unwrap();
    assert_eq!(
        text.matches("\r\n").count(),
        crlf.matches("\r\n").count() + 1
    );
    assert_eq!(text.matches('\n').count(), text.matches("\r\n").count());
    let (text, _) = edited(&crlf, Edit::Comment, "").unwrap();
    assert_eq!(text.matches('\n').count(), text.matches("\r\n").count());
}

#[test]
fn an_edit_needs_the_tail_line_exactly_once_and_the_token_in_the_statement() {
    assert!(
        edited("fn f() {}\n", Edit::Number, "")
            .unwrap_err()
            .contains("0 lines")
    );
    let twice = format!("{SAMPLE}{SAMPLE}");
    assert!(
        edited(&twice, Edit::Number, "")
            .unwrap_err()
            .contains("2 lines")
    );
    assert!(
        edited(SAMPLE, Edit::Insert("let bad = &a;"), "nope")
            .unwrap_err()
            .contains("is not in")
    );
}

#[test]
fn the_fixture_has_what_the_check_edits_and_reads() {
    let shared = fixture(SHARED_FILE);
    assert_eq!(
        shared
            .lines()
            .filter(|line| line.trim() == TAIL_LINE)
            .count(),
        1,
        "the shared file must hold the line the check edits once"
    );
    assert!(shared.contains("#[gust::gpu_module(lib)]"));
    for importer in ["kernels/src/alpha.rs", "kernels/src/beta.rs"] {
        assert!(
            fixture(importer).contains("#[gust::gpu_module(include(crate::shared::common))]"),
            "{importer}"
        );
    }
    let lib = fixture("kernels/src/lib.rs");
    assert!(lib.contains("#[path = \"parts/shared_lib.rs\"]"));
    let printer = fixture("keys/src/main.rs");
    assert!(printer.contains("key {name} {key:016x}"));
    assert!(printer.contains("files {name} "));
}

#[test]
fn the_fixture_packages_are_the_names_the_check_allows_and_reach_the_repository_by_the_rewritten_path()
 {
    for (manifest, name) in [
        ("kernels/Cargo.toml", FIXTURE_CRATES[0]),
        ("keys/Cargo.toml", FIXTURE_CRATES[1]),
    ] {
        let text = fixture(manifest);
        assert!(text.contains(&format!("name = \"{name}\"")), "{manifest}");
        assert!(
            text.contains("path = \"../../../crates/gust\""),
            "{manifest} must name the repository by the path the copy rewrites"
        );
    }
    let workspace = fixture("Cargo.toml");
    assert!(workspace.contains("members = [\"kernels\", \"keys\"]"));
}
