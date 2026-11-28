//! `cargo gust fusion`: which stages of a package's `gpu_batch!` blocks a fused kernel could take (m14.pfsibS).
//!
//! The command runs the collect step of `build` and `check` (`cargo check -p <package>` in the isolated target
//! directory, with `GUST_EXPORT_DIR` set to a directory that is new for the run), adding `--all-targets` when asked, so
//! that tests, examples and benches count. In export mode the macro writes, beside the package's records, one report
//! file per `gpu_batch!` block: `<GUST_EXPORT_DIR>/<package>.fusion/<16 hex digits>.json`. The directory is a sibling
//! of the records' own (`<package>/`), so [`crate::record::read_records`] never sees it, and `build` and `check` read
//! exactly what they read without it. The command reads the files before the record root is removed, prints one block
//! per batch and the totals, and exits with 0: it is a report, not a gate.
//!
//! The report files are internal to this command. A file is schema 1: `batch` (the block's name), `stages`, `counts`
//! (the pairs of each kind and the number of unread stages, see [`Counts::NAMES`]) and `text` (the lines of the batch's block, heading first, which
//! the macro's analysis words). Unknown keys are ignored. The wording of `text` and the layout of the totals may change
//! between versions and are not for parsing; there is no `--json`.

use std::{fs, path::Path, process::Command};

use crate::{
    collect::{CollectPlan, RecordRoot, collect_command},
    json::{self, Json},
};

/// The schema of a batch's report file.
pub(crate) const REPORT_SCHEMA: u32 = 1;

/// The suffix of the directory (`<package>.fusion`) that holds the reports, beside the package's records.
pub(crate) const DIRECTORY_SUFFIX: &str = ".fusion";

/// The suffix of a report file: `<16 hex digits>.json`.
const FILE_SUFFIX: &str = ".json";

/// The pairs of each kind in one batch, and the stages the macro could not read (the last count).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Counts([usize; 11]);

impl Counts {
    /// The names of the counts in a report file, with what each one is called in the totals.
    pub(crate) const NAMES: [(&'static str, &'static str); 11] = [
        ("chain_free", "chain, free + free"),
        ("chain_in_place", "chain, with an in-place member"),
        ("siblings_all", "siblings, all inputs shared"),
        ("siblings_some", "siblings, some inputs shared"),
        ("siblings_no_input", "siblings, no shared input (note)"),
        ("reorder_all", "reorder, all inputs shared"),
        ("reorder_some", "reorder, some inputs shared"),
        ("reorder_blocked", "reorder blocked"),
        ("blocked", "blocked"),
        ("unknown_extent", "unknown extent"),
        ("unread", "unread stages (listed in their block)"),
    ];

    fn read(root: &Json, context: &str) -> Result<Self, String> {
        let counts = root.field("counts", context)?;
        let mut values = [0; 11];
        for (slot, (name, _)) in values.iter_mut().zip(Self::NAMES) {
            *slot = counts
                .field(name, &format!("{context}.counts"))?
                .as_u32()
                .and_then(|value| usize::try_from(value).ok())
                .ok_or_else(|| {
                    format!("{context}.counts: `{name}` must be a non-negative integer")
                })?;
        }
        Ok(Self(values))
    }
}

/// One batch's report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BatchReport {
    /// The name of the block, as the macro found it.
    pub(crate) batch: String,
    pub(crate) stages: usize,
    pub(crate) counts: Counts,
    /// The batch's block of text, heading first.
    pub(crate) text: Vec<String>,
}

impl BatchReport {
    /// Read a report from the text of its file.
    pub(crate) fn parse(text: &str) -> Result<Self, String> {
        let root = json::parse(text)?;
        if root.field("schema", "report")?.as_u32() != Some(REPORT_SCHEMA) {
            return Err(format!(
                "report: unsupported schema (this tool reads schema {REPORT_SCHEMA}); regenerate it with a matching gust-compute-macros"
            ));
        }
        let batch = root
            .field("batch", "report")?
            .as_str()
            .ok_or("report: `batch` must be a string")?
            .to_owned();
        let stages = root
            .field("stages", "report")?
            .as_u32()
            .and_then(|stages| usize::try_from(stages).ok())
            .ok_or("report: `stages` must be a non-negative integer")?;
        let lines = root
            .field("text", "report")?
            .as_array()
            .ok_or("report: `text` must be an array")?
            .iter()
            .map(|line| {
                line.as_str()
                    .map(str::to_owned)
                    .ok_or("report: `text` holds a line that is not a string")
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            batch,
            stages,
            counts: Counts::read(&root, "report")?,
            text: lines,
        })
    }
}

/// A temporary the macro's record writer leaves behind when it cannot remove it (`.<file>.<pid>.<n>.tmp`).
fn is_macro_temporary(name: &str) -> bool {
    name.starts_with('.') && name.ends_with(".tmp")
}

/// Sixteen lower-case hex digits.
fn is_hex16(text: &str) -> bool {
    text.len() == 16
        && text
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// Read every report in `directory` (`<GUST_EXPORT_DIR>/<package>.fusion/`), sorted by batch name and then by file
/// name. A missing directory is an empty collection: the package has no batch. Any file that is not `<16 hex
/// digits>.json` is an error, since the directory is the macro's output and nothing else.
pub(crate) fn read_reports(directory: &Path) -> Result<Vec<BatchReport>, String> {
    let entries = match fs::read_dir(directory) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(format!("cannot read the report directory: {error}")),
    };
    let mut names = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|error| format!("cannot read the report directory: {error}"))?;
        let name = entry.file_name().into_string().map_err(|name| {
            format!("report directory holds a file with a non-UTF-8 name: {name:?}")
        })?;
        if !is_macro_temporary(&name) {
            names.push(name);
        }
    }
    names.sort();
    let mut reports = Vec::new();
    for name in names {
        if !name.strip_suffix(FILE_SUFFIX).is_some_and(is_hex16) {
            return Err(format!(
                "report directory holds an unexpected file `{name}`"
            ));
        }
        let bytes = fs::read(directory.join(&name))
            .map_err(|error| format!("cannot read `{name}`: {error}"))?;
        let text = String::from_utf8(bytes).map_err(|_| format!("`{name}` is not UTF-8"))?;
        let report = BatchReport::parse(&text).map_err(|error| format!("{name}: {error}"))?;
        reports.push((report.batch.clone(), name, report));
    }
    reports.sort_by(|a, b| (&a.0, &a.1).cmp(&(&b.0, &b.1)));
    Ok(reports.into_iter().map(|(_, _, report)| report).collect())
}

/// `<record root>/<package>.fusion`: where the macro writes the reports of this run.
fn report_directory(plan: &CollectPlan) -> std::path::PathBuf {
    plan.record_root()
        .join(format!("{}{DIRECTORY_SUFFIX}", plan.package))
}

/// Run the collect step (with `--all-targets` when asked) and read the reports of the target package. The record root
/// is removed afterwards, whatever the outcome.
///
/// `run` executes the command and returns whether it succeeded; production runs it with inherited output.
pub(crate) fn collect_reports(
    plan: &CollectPlan,
    all_targets: bool,
    run: &dyn Fn(&mut Command) -> Result<bool, String>,
) -> Result<Vec<BatchReport>, String> {
    let _cleanup = RecordRoot::new(plan.record_root());
    let mut command = collect_command(plan);
    if all_targets {
        command.arg("--all-targets");
    }
    if !run(&mut command)? {
        return Err(format!(
            "`cargo check -p {}` failed in the collect step; fix the errors above",
            plan.package
        ));
    }
    read_reports(&report_directory(plan))
}

/// The lines `cargo gust fusion` prints: the block of each batch, then the totals. An empty list says so.
pub(crate) fn render(package: &str, reports: &[BatchReport]) -> Vec<String> {
    if reports.is_empty() {
        return vec![format!(
            "gust: no `gpu_batch!` block was reported for `{package}`"
        )];
    }
    let mut lines = Vec::new();
    for report in reports {
        lines.extend(report.text.iter().cloned());
        lines.push(String::new());
    }
    let stages: usize = reports.iter().map(|report| report.stages).sum();
    lines.push(format!(
        "totals: {} batch{}, {stages} stage{}",
        reports.len(),
        if reports.len() == 1 { "" } else { "es" },
        if stages == 1 { "" } else { "s" },
    ));
    lines.push(format!("  {:>5}  {:>7}  kind", "pairs", "batches"));
    for (index, (_, label)) in Counts::NAMES.iter().enumerate() {
        let pairs: usize = reports.iter().map(|report| report.counts.0[index]).sum();
        let batches = reports
            .iter()
            .filter(|report| report.counts.0[index] > 0)
            .count();
        lines.push(format!("  {pairs:>5}  {batches:>7}  {label}"));
    }
    lines
}

#[cfg(test)]
#[path = "fusion_tests.rs"]
mod tests;
