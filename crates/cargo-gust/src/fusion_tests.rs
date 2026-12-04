use super::*;
use crate::{collect::CollectPlan, store::tests::Scratch};
use std::{cell::RefCell, ffi::OsString};

/// The report file of the macro's `frames` fixture; the macro's own test pins that it is exactly what it writes.
const FRAMES: &str = include_str!("testdata/reach/frames.json");

fn plan(scratch: &Scratch) -> CollectPlan {
    CollectPlan {
        cargo: OsString::from("cargo"),
        package: "probe".to_owned(),
        manifest_path: None,
        target_directory: scratch.0.join("target"),
        nonce: "n1".to_owned(),
    }
}

fn frames() -> BatchReport {
    BatchReport::parse(FRAMES).unwrap()
}

#[test]
fn a_report_file_is_read_into_its_batch_stages_counts_and_text() {
    let report = frames();
    assert_eq!(report.batch, "frames");
    assert_eq!(report.stages, 4);
    assert_eq!(report.text.len(), 5);
    assert_eq!(report.text[0], "batch \"frames\" (4 stages)");
    let by_name: Vec<(&str, usize)> = Counts::NAMES
        .iter()
        .zip(report.counts.0)
        .map(|((name, _), count)| (*name, count))
        .collect();
    assert_eq!(
        by_name,
        [
            ("chain_free", 1),
            ("chain_in_place", 0),
            ("siblings_all", 0),
            ("siblings_some", 0),
            ("siblings_no_input", 1),
            ("reorder_all", 1),
            ("reorder_some", 0),
            ("reorder_blocked", 0),
            ("blocked", 1),
            ("unknown_extent", 0),
            ("unread", 0),
        ]
    );
}

#[test]
fn unknown_keys_are_ignored_and_a_wrong_schema_or_a_missing_key_is_refused() {
    let extra = FRAMES.replacen("\"stages\": 4,", "\"stages\": 4,\n  \"later\": [1, 2],", 1);
    assert_eq!(BatchReport::parse(&extra).unwrap(), frames());
    let newer = FRAMES.replacen("\"schema\": 1", "\"schema\": 2", 1);
    let error = BatchReport::parse(&newer).unwrap_err();
    assert!(error.contains("unsupported schema"), "{error}");
    for key in ["schema", "batch", "stages", "counts", "text"] {
        let missing = FRAMES.replacen(&format!("\"{key}\""), "\"other\"", 1);
        assert!(BatchReport::parse(&missing).is_err(), "{key}");
    }
    let missing_count = FRAMES.replacen("\"blocked\"", "\"other\"", 1);
    let error = BatchReport::parse(&missing_count).unwrap_err();
    assert!(error.contains("blocked"), "{error}");
    let negative = FRAMES.replacen("\"stages\": 4", "\"stages\": -1", 1);
    assert!(BatchReport::parse(&negative).is_err());
    let not_a_line = FRAMES.replacen("\"batch \\\"frames\\\" (4 stages)\"", "7", 1);
    assert!(BatchReport::parse(&not_a_line).is_err());
}

#[test]
fn reports_are_read_in_batch_then_file_order_and_stray_files_are_errors() {
    let scratch = Scratch::new("fusion-read");
    let dir = scratch.0.join("probe.fusion");
    // A missing directory is no batch at all.
    assert_eq!(read_reports(&dir), Ok(Vec::new()));
    fs::create_dir_all(&dir).unwrap();
    let named = |name: &str| FRAMES.replacen("\"frames\"", &format!("\"{name}\""), 1);
    fs::write(dir.join("00000000000000ff.json"), named("zeta")).unwrap();
    fs::write(dir.join("0000000000000002.json"), named("alpha")).unwrap();
    fs::write(dir.join("0000000000000001.json"), named("alpha")).unwrap();
    // The record writer's leftover temporary is skipped.
    fs::write(dir.join(".0000000000000003.json.12.0.tmp"), "{").unwrap();
    let reports = read_reports(&dir).unwrap();
    let batches: Vec<&str> = reports.iter().map(|report| report.batch.as_str()).collect();
    assert_eq!(batches, ["alpha", "alpha", "zeta"]);
    fs::write(dir.join("notes.txt"), "x").unwrap();
    let error = read_reports(&dir).unwrap_err();
    assert!(error.contains("unexpected file `notes.txt`"), "{error}");
    fs::remove_file(dir.join("notes.txt")).unwrap();
    for stray in ["ABCDEF0123456789.json", "0123.json", "0123456789abcdef.txt"] {
        fs::write(dir.join(stray), FRAMES).unwrap();
        let error = read_reports(&dir).unwrap_err();
        assert!(error.contains(stray), "{error}");
        fs::remove_file(dir.join(stray)).unwrap();
    }
    fs::write(dir.join("0123456789abcdef.json"), "not json").unwrap();
    let error = read_reports(&dir).unwrap_err();
    assert!(error.starts_with("0123456789abcdef.json: "), "{error}");
}

#[test]
fn the_totals_add_the_pairs_and_count_the_batches_that_have_each_kind() {
    assert_eq!(
        render("probe", &[]),
        ["gust: no `gpu_batch!` block was reported for `probe`"]
    );
    let one = render("probe", &[frames()]);
    assert_eq!(
        one,
        [
            "batch \"frames\" (4 stages)",
            "  chain     a -> b                       free + free",
            "  reorder   a + c                        all inputs shared; needs reorder across b; shared reads: r",
            "  note      b + c                        siblings with no shared input, never a candidate",
            "  blocked   c + d                        `d` is a counted stage",
            "",
            "totals: 1 batch, 4 stages",
            "  pairs  batches  kind",
            "      1        1  chain, free + free",
            "      0        0  chain, with an in-place member",
            "      0        0  siblings, all inputs shared",
            "      0        0  siblings, some inputs shared",
            "      1        1  siblings, no shared input (note)",
            "      1        1  reorder, all inputs shared",
            "      0        0  reorder, some inputs shared",
            "      0        0  reorder blocked",
            "      1        1  blocked",
            "      0        0  unknown extent",
            "      0        0  unread stages (listed in their block)",
        ]
    );
    let mut second = frames();
    second.stages = 1;
    second.counts = Counts::default();
    second.counts.0[0] = 3;
    let two = render("probe", &[frames(), second]);
    assert!(
        two.contains(&"totals: 2 batches, 5 stages".to_owned()),
        "{two:?}"
    );
    assert!(
        two.contains(&"      4        2  chain, free + free".to_owned()),
        "{two:?}"
    );
    assert!(
        two.contains(&"      1        1  blocked".to_owned()),
        "{two:?}"
    );
}

#[test]
fn collecting_adds_all_targets_only_when_asked_removes_the_root_and_fails_on_a_failed_run() {
    let scratch = Scratch::new("fusion-collect");
    let plan = plan(&scratch);
    let seen = RefCell::new(Vec::new());
    let run = |command: &mut Command| -> Result<bool, String> {
        seen.borrow_mut().push(
            command
                .get_args()
                .map(|argument| argument.to_string_lossy().into_owned())
                .collect::<Vec<_>>(),
        );
        let dir = plan.record_root().join("probe.fusion");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("0123456789abcdef.json"), FRAMES).unwrap();
        Ok(true)
    };
    let reports = collect_reports(&plan, false, &run).unwrap();
    assert_eq!(reports, [frames()]);
    assert!(!plan.record_root().exists(), "the record root is removed");
    collect_reports(&plan, true, &run).unwrap();
    let seen = seen.borrow();
    assert!(
        !seen[0].contains(&"--all-targets".to_owned()),
        "{:?}",
        seen[0]
    );
    assert_eq!(seen[1].last().map(String::as_str), Some("--all-targets"));
    assert_eq!(seen[1].len(), seen[0].len() + 1);
    let failing = |_: &mut Command| -> Result<bool, String> { Ok(false) };
    let error = collect_reports(&plan, false, &failing).unwrap_err();
    assert!(error.contains("failed in the collect step"), "{error}");
    let broken = |_: &mut Command| -> Result<bool, String> { Err("cannot start".to_owned()) };
    assert_eq!(
        collect_reports(&plan, false, &broken),
        Err("cannot start".to_owned())
    );
}

#[test]
fn the_report_directory_is_a_sibling_of_the_records_and_never_read_as_records() {
    let scratch = Scratch::new("fusion-sibling");
    let plan = plan(&scratch);
    let directory = report_directory(&plan);
    assert_eq!(directory.parent(), plan.package_records().parent());
    assert_ne!(directory, plan.package_records());
    assert!(
        directory
            .file_name()
            .unwrap()
            .to_string_lossy()
            .ends_with(DIRECTORY_SUFFIX)
    );
}

/// The report file of the macro's `deferred` fixture; the macro's own test pins that it is exactly what it writes.
const DEFERRED: &str = include_str!("testdata/reach/deferred.json");

#[test]
fn the_scatter_and_deferred_lines_of_a_batch_are_printed_in_its_block() {
    let report = BatchReport::parse(DEFERRED).unwrap();
    let lines = render("probe", &[report]);
    let block: Vec<&str> = lines.iter().take(5).map(String::as_str).collect();
    assert_eq!(
        block,
        [
            "batch \"deferred\" (3 stages)",
            "  blocked   r + w                        `w` is a deferred writer",
            "  blocked   w + s                        `w` is a deferred writer",
            "  scatter   sc                           distinct by declaration; checked on the twin only",
            "  deferred  t                            rule LastWriter; carried; syncs: before r (next frame); all separate (the fold is held, D298); adds 1 dispatch per frame, plus 1 in a frame that asks for the merged target",
        ]
    );
    assert_eq!(lines[5], "");
    assert_eq!(lines[6], "totals: 1 batch, 3 stages");
}
