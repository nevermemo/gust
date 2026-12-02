//! The fusion facts over the repository's own batches (slice m14.pfsibS): the parity of the two readers of a stage's
//! facts (a merge condition), and the `fusion_report` that counts what a fused kernel could take.

use std::{
    collections::{BTreeMap, HashSet},
    fs,
    path::{Path, PathBuf},
};

use proc_macro2::{TokenStream, TokenTree};
use syn::{spanned::Spanned, visit::Visit};

use crate::{
    batch::{BatchRead, read_batch},
    fusion::{Block, Counts, Form, Outcome, Report, diagnose},
    task::stage_facts_of,
};

/// A `gpu_batch!` call found in a source file.
struct Located {
    file: String,
    line: usize,
    name: String,
}

impl Located {
    fn at(&self) -> String {
        format!("{}:{}", self.file, self.line)
    }

    /// Whether the batch is one of the programs the order rule counts: the examples, the bench and the precompiled app.
    fn in_rule_set(&self) -> bool {
        in_rule_set(&self.file)
    }
}

/// The chain bench (`gust-bench chain`, m14.pfpc0 and m14.pfcm1b) is left out: its blocks are timed arms written
/// to be chains, most of them inside `macro_rules!`, so they would count as uses what are measurement forms. Its
/// blocks are still scanned and printed beside the rule set.
fn in_rule_set(file: &str) -> bool {
    (file.starts_with("bench/gust-bench/src/") && file != "bench/gust-bench/src/chain.rs")
        || file.starts_with("tests/precompiled/app/src/")
        || (file.starts_with("examples/") && file.split('/').nth(2) == Some("src"))
}

/// One batch that was read: where it is, what the rewriter saw, and the analysis of it.
struct ReadBatch {
    at: Located,
    read: BatchRead,
    report: Report,
}

struct Unread {
    at: String,
    in_rule_set: bool,
    /// The number of blocks the entry stands for (a file that holds more textual calls than the parse found has one entry
    /// for the difference).
    blocks: usize,
    reason: String,
}

struct Scan {
    read: Vec<ReadBatch>,
    unread: Vec<Unread>,
    /// The `gpu_batch!` calls the parse found (`read.len()` plus the ones the rewriter refused).
    parsed: usize,
    /// The `gpu_batch!` calls the files write, outside comments: what every block read or unread adds up to.
    textual: usize,
}

#[derive(Default)]
struct Finder {
    found: Vec<(usize, TokenStream)>,
    definitions: Vec<syn::Item>,
}

impl<'ast> Visit<'ast> for Finder {
    fn visit_macro(&mut self, mac: &'ast syn::Macro) {
        if mac
            .path
            .segments
            .last()
            .is_some_and(|segment| segment.ident == "gpu_batch")
        {
            self.found
                .push((mac.path.span().start().line, mac.tokens.clone()));
        }
        syn::visit::visit_macro(self, mac);
    }

    fn visit_item_enum(&mut self, item: &'ast syn::ItemEnum) {
        self.definitions.push(syn::Item::Enum(item.clone()));
        syn::visit::visit_item_enum(self, item);
    }

    fn visit_item_struct(&mut self, item: &'ast syn::ItemStruct) {
        self.definitions.push(syn::Item::Struct(item.clone()));
        syn::visit::visit_item_struct(self, item);
    }
}

fn repository() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Every `.rs` file of the repository the walk looks at, by path relative to its root.
fn source_files(root: &Path, dir: &Path, out: &mut Vec<(String, PathBuf)>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
    paths.sort();
    for path in paths {
        let relative = path
            .strip_prefix(root)
            .map(|rest| rest.to_string_lossy().replace('\\', "/"))
            .unwrap_or_default();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if path.is_dir() {
            // The macro crate's own sources hold batches only as test strings; `tests/ui` are the failing fixtures.
            let skipped = matches!(name, "target" | ".git" | "node_modules" | "gust-artifacts")
                || relative == "crates/gust-macros"
                || relative == "tests/ui";
            if !skipped {
                source_files(root, &path, out);
            }
        } else if name.ends_with(".rs") {
            out.push((relative, path));
        }
    }
}

fn idents_of(tokens: &TokenStream, into: &mut HashSet<String>) {
    for token in tokens.clone() {
        match token {
            TokenTree::Ident(ident) => {
                into.insert(ident.to_string());
            }
            TokenTree::Group(group) => idents_of(&group.stream(), into),
            _ => {}
        }
    }
}

/// The batch's name: its first string literal.
fn name_of(tokens: &TokenStream) -> String {
    tokens
        .clone()
        .into_iter()
        .find_map(|token| match token {
            TokenTree::Literal(literal) => {
                let text = literal.to_string();
                text.starts_with('"')
                    .then(|| text.trim_matches('"').to_owned())
            }
            _ => None,
        })
        .unwrap_or_default()
}

fn definition_name(item: &syn::Item) -> Option<String> {
    match item {
        syn::Item::Enum(definition) => Some(definition.ident.to_string()),
        syn::Item::Struct(definition) => Some(definition.ident.to_string()),
        _ => None,
    }
}

/// The number of `gpu_batch!` calls the text of a file writes outside comments.
fn textual_calls(text: &str) -> usize {
    text.lines()
        .filter(|line| !line.trim_start().starts_with("//") && !line.contains("macro_rules"))
        .map(|line| line.matches("gpu_batch!").count())
        .sum()
}

fn scan() -> Scan {
    let root = repository();
    let mut files = Vec::new();
    source_files(&root, &root, &mut files);
    let mut scan = Scan {
        read: Vec::new(),
        unread: Vec::new(),
        parsed: 0,
        textual: 0,
    };
    for (relative, path) in files {
        let Ok(text) = fs::read_to_string(&path) else {
            continue;
        };
        let calls = textual_calls(&text);
        if calls == 0 {
            continue;
        }
        scan.textual += calls;
        let rule = in_rule_set(&relative);
        let mut unread = |line: usize, blocks: usize, reason: String| {
            scan.unread.push(Unread {
                at: format!("{relative}:{line}"),
                in_rule_set: rule,
                blocks,
                reason,
            });
        };
        let Ok(file) = crate::diagnostics::testing::parse_str::<syn::File>(&text) else {
            unread(
                0,
                calls,
                format!("the file does not parse ({calls} textual calls)"),
            );
            continue;
        };
        let mut finder = Finder::default();
        finder.visit_file(&file);
        if finder.found.len() != calls {
            let missing = calls.abs_diff(finder.found.len());
            unread(
                0,
                missing,
                format!(
                    "{missing} block(s): {calls} textual calls but {} found by the parse (the rest are inside another macro or a string)",
                    finder.found.len()
                ),
            );
        }
        for (line, tokens) in finder.found {
            scan.parsed += 1;
            let mut used = HashSet::new();
            idents_of(&tokens, &mut used);
            let mut seen = HashSet::new();
            let definitions: Vec<syn::Item> = finder
                .definitions
                .iter()
                .filter(|item| {
                    definition_name(item)
                        .is_some_and(|name| used.contains(&name) && seen.insert(name))
                })
                .cloned()
                .collect();
            let at = Located {
                file: relative.clone(),
                line,
                name: name_of(&tokens),
            };
            match read_batch(tokens, definitions) {
                Ok(read) => {
                    let report = diagnose(&read.summaries);
                    scan.read.push(ReadBatch { at, read, report });
                }
                Err(message) => scan.unread.push(Unread {
                    at: at.at(),
                    in_rule_set: rule,
                    blocks: 1,
                    reason: format!("the rewriter refused it: {message}"),
                }),
            }
        }
    }
    scan
}

/// The two readers of a stage's facts, the batch's rewriter and the stage's own expansion, agree on every stage of every
/// batch of the repository (the merge condition of the slice).
#[test]
fn the_batch_and_the_stage_read_the_same_facts_in_every_batch_of_the_repository() {
    let scan = scan();
    let mut stages = 0;
    for batch in &scan.read {
        assert!(
            batch.read.stages.len() <= batch.read.summaries.len(),
            "{}: one summary per stage",
            batch.at.at()
        );
        for (index, (tokens, facts, form)) in batch.read.stages.iter().enumerate() {
            let (own, own_form) = stage_facts_of(tokens.clone()).unwrap_or_else(|error| {
                panic!(
                    "{} stage {index}: the stage does not read on its own: {error}",
                    batch.at.at()
                )
            });
            assert_eq!(
                &own,
                facts,
                "{} stage {index} of batch \"{}\": the two readers differ in the facts",
                batch.at.at(),
                batch.at.name
            );
            assert_eq!(
                own_form,
                *form,
                "{} stage {index} of batch \"{}\": the two readers differ in the form",
                batch.at.at(),
                batch.at.name
            );
            stages += 1;
        }
    }
    assert!(stages > 0, "the walk found no stage at all");
}

#[derive(Default)]
struct Totals {
    batches: usize,
    pairs: [usize; 11],
    /// Batches with at least one pair of each kind (the last entry counts batches with an unread stage).
    with: [usize; 11],
    /// Batches with an adjacent shared-input sibling candidate.
    sibling_batches: usize,
    /// Batches with an adjacent free + free chain candidate.
    chain_batches: usize,
}

impl Totals {
    fn add(&mut self, report: &Report) {
        self.batches += 1;
        let counts = report.counts();
        for (index, value) in counts.values().into_iter().enumerate() {
            self.pairs[index] += value;
            if value > 0 {
                self.with[index] += 1;
            }
        }
        if report
            .findings
            .iter()
            .any(|f| f.adjacent && matches!(f.outcome, Outcome::Siblings { .. }))
        {
            self.sibling_batches += 1;
        }
        if report
            .findings
            .iter()
            .any(|f| f.adjacent && matches!(f.outcome, Outcome::Chain { in_place: false }))
        {
            self.chain_batches += 1;
        }
    }

    fn print(&self, title: &str) {
        println!(
            "{title}: {} batches; Sb = {} (batches with an adjacent shared-input sibling candidate), Cb = {} (batches with an adjacent free+free chain candidate)",
            self.batches, self.sibling_batches, self.chain_batches
        );
        for (index, name) in Counts::NAMES.iter().enumerate() {
            // The last count is of stages, not of pairs.
            let what = if name == &"unread" { "stages" } else { "pairs" };
            println!(
                "  {name:<18} {what} {:>4}   batches with one {:>3}",
                self.pairs[index], self.with[index]
            );
        }
    }
}

/// Ruling 4: which milestone goes first, from the sibling-batch count `sb` and the chain-batch count `cb`.
fn first_milestone(sb: usize, cb: usize) -> &'static str {
    if sb >= 2 || (sb >= 1 && sb >= cb) {
        "the sibling milestone first"
    } else {
        "the chain milestone first"
    }
}

/// The blocks of the rule set that sit inside a `macro_rules!` body or inside another batch, where the parse sees only
/// tokens: the file, what the block is, and what its desk reading adds to Sb (adjacent shared-input sibling candidates)
/// and Cb (adjacent free + free chains), in batches.
const DESK_READINGS: [(&str, &str, usize, usize); 4] = [
    (
        "examples/batch-basics/src/app.rs",
        "\"basics\" in `define_batch!`: a free stage, a free stage of another rank, an in-place stage on the first; the \
         first and the third depend on each other and are not adjacent, the others differ in rank, so no pair is reported",
        0,
        0,
    ),
    (
        "examples/batch-basics/src/app.rs",
        "\"inner\" inside \"outer\" (a nested-build error test): no stage",
        0,
        0,
    ),
    (
        "examples/batch-basics/src/bin/sb1p.rs",
        "\"sb1p\" in `define_build!`: six free stages over one extent, each reading the one before at its own index, so \
         five adjacent free + free chains and no shared input",
        0,
        1,
    ),
    (
        "bench/gust-bench/src/fusion.rs",
        "\"heavy\" in `heavy_batch!`: two free stages over one extent that both read `x` and `y` at their own index and \
         nothing else, so one adjacent shared-input sibling pair and no chain",
        1,
        0,
    ),
];

/// The stages of the rule set that the batch side could not read (file, batch, stage), each named and read by hand: a
/// new unread stage in the printed "unread" lines fails the test until it is named here.
///
/// - app.rs "two": the one stage of a nested-handle error test; it captures a handle of another batch, so nothing in the
///   batch tracks it; it is alone, so no pair is lost.
const UNREAD_STAGES: [(&str, &str, &str); 1] = [("examples/batch-basics/src/app.rs", "two", "#0")];

#[test]
fn fusion_report() {
    let scan = scan();
    let mut rule = Totals::default();
    let mut beside = Totals::default();
    let mut per_file: BTreeMap<String, Totals> = BTreeMap::new();
    for batch in &scan.read {
        // Every reported pair is in exactly one count.
        assert_eq!(
            batch.report.counts().values()[..10].iter().sum::<usize>(),
            batch.report.findings.len(),
            "{}: the counts are the sum of the lines",
            batch.at.at()
        );
        println!(
            "{}  [{}]",
            batch.at.at(),
            if batch.at.in_rule_set() {
                "rule set"
            } else {
                "beside"
            }
        );
        for line in batch.report.render(&batch.at.name) {
            println!("{line}");
        }
        per_file
            .entry(batch.at.file.clone())
            .or_default()
            .add(&batch.report);
        if batch.at.in_rule_set() {
            rule.add(&batch.report);
        } else {
            beside.add(&batch.report);
        }
    }
    println!();
    for (file, totals) in &per_file {
        let counts: Vec<String> = Counts::NAMES
            .iter()
            .zip(totals.pairs)
            .filter(|(_, value)| *value > 0)
            .map(|(name, value)| format!("{name} {value}"))
            .collect();
        println!(
            "file {file}: {} batches; {}",
            totals.batches,
            counts.join(", ")
        );
    }
    println!();
    rule.print("TOTAL rule set (examples/*/src, bench/gust-bench/src, tests/precompiled/app/src)");
    beside.print("TOTAL printed beside (test dirs, crates/gust/src, xtask; no rule)");
    // The rule-set blocks the parse cannot reach are read by hand, each once, and named here: an unread block of the
    // rule set that is not in this list fails the test, so that it is read by hand before the numbers are used.
    let mut sb = rule.sibling_batches;
    let mut cb = rule.chain_batches;
    for (file, what, desk_sb, desk_cb) in DESK_READINGS {
        println!("desk reading: {file}: {what}; Sb +{desk_sb}, Cb +{desk_cb}");
        sb += desk_sb;
        cb += desk_cb;
    }
    // Per file of the rule set, the blocks the macro did not read are exactly the desk readings of that file.
    let mut unread_by_file: BTreeMap<&str, usize> = BTreeMap::new();
    // Stages the batch side could not read, in the rule set: only the ones named in `UNREAD_STAGES`. A stage that becomes
    // unread would drop its pairs from the numbers above silently, so each one has to be named there (file, batch, stage)
    // before the numbers are used.
    let mut unread_stages: Vec<(String, String, String)> = Vec::new();
    for batch in scan.read.iter().filter(|batch| batch.at.in_rule_set()) {
        for (stage, _) in &batch.report.unread {
            unread_stages.push((batch.at.file.clone(), batch.at.name.clone(), stage.clone()));
        }
    }
    println!(
        "unread stages in the rule set: {} (allowed by name: {})",
        unread_stages.len(),
        UNREAD_STAGES.len()
    );
    let allowed: Vec<(String, String, String)> = UNREAD_STAGES
        .iter()
        .map(|(file, batch, stage)| ((*file).to_owned(), (*batch).to_owned(), (*stage).to_owned()))
        .collect();
    assert_eq!(
        unread_stages, allowed,
        "the stages of the rule set the batch side could not read, against the named ones"
    );
    for unread in scan.unread.iter().filter(|unread| unread.in_rule_set) {
        let file = unread.at.rsplit_once(':').map_or("", |(file, _)| file);
        *unread_by_file.entry(file).or_default() += unread.blocks;
    }
    let mut desk_by_file: BTreeMap<&str, usize> = BTreeMap::new();
    for (file, ..) in DESK_READINGS {
        *desk_by_file.entry(file).or_default() += 1;
    }
    assert_eq!(
        unread_by_file, desk_by_file,
        "the blocks of the rule set the macro did not read, per file, against the desk readings"
    );
    println!(
        "Sb = {sb}, Cb = {cb} (with the desk readings; the macro alone read Sb = {}, Cb = {}): the order rule says {}",
        rule.sibling_batches,
        rule.chain_batches,
        first_milestone(sb, cb)
    );
    let unread_blocks: usize = scan.unread.iter().map(|unread| unread.blocks).sum();
    println!(
        "blocks: textual calls {}, parsed {}, read {}, unread {} (read + unread = textual calls)",
        scan.textual,
        scan.parsed,
        scan.read.len(),
        unread_blocks
    );
    for unread in &scan.unread {
        println!(
            "unread: {} [{}] {}",
            unread.at,
            if unread.in_rule_set {
                "rule set"
            } else {
                "beside"
            },
            unread.reason
        );
    }
    // Every call the parse found is read or listed unread; the pair counts are the per-line sums.
    let refused = scan
        .unread
        .iter()
        .filter(|unread| unread.reason.starts_with("the rewriter refused"))
        .count();
    assert_eq!(scan.read.len() + refused, scan.parsed);
    assert_eq!(scan.read.len() + unread_blocks, scan.textual);
    assert_eq!(
        rule.pairs[..10].iter().sum::<usize>() + beside.pairs[..10].iter().sum::<usize>(),
        scan.read
            .iter()
            .map(|batch| batch.report.findings.len())
            .sum::<usize>()
    );
    assert!(rule.batches > 0, "the walk found no batch in the rule set");
    assert!(
        first_milestone(0, 0) == "the chain milestone first"
            && first_milestone(1, 1) == "the sibling milestone first"
            && first_milestone(1, 2) == "the chain milestone first"
            && first_milestone(2, 9) == "the sibling milestone first"
    );
}

// ---- what the batch side tracks: the cases a straight-line, fully tracked block does not cover ----

/// The summaries and the report of one block (`gpu_batch!("t", on(&device); |b| { body })`).
fn block(body: &str) -> (Vec<crate::fusion::Stage>, Report) {
    let tokens: TokenStream = format!("\"t\", on(&device); |b| {{ {body} }}")
        .parse()
        .expect("tokens");
    let read = read_batch(tokens, Vec::new()).unwrap_or_else(|error| panic!("{body}: {error}"));
    let report = diagnose(&read.summaries);
    (read.summaries, report)
}

fn finding<'a>(report: &'a Report, first: &str, second: &str) -> &'a crate::fusion::Finding {
    report
        .findings
        .iter()
        .find(|finding| finding.first == first && finding.second == second)
        .unwrap_or_else(|| panic!("no finding for {first} + {second}: {:#?}", report.findings))
}

#[test]
fn a_copy_of_a_handle_that_a_stage_captures_is_the_handles_buffer() {
    // The idiom of `examples/batch-basics/src/app.rs`: `let alias = a;` and a stage that writes `a` in place while it reads
    // `alias`. `y` reads `a` through `alias`, and `_h` writes it between `x` and `y`: `x` and `y` cannot be brought
    // together.
    let (summaries, report) = block(
        "let src = b.input::<f32>(N); let a = b.input::<f32>(N); let alias = a;
         let x = gpu_task!(N, |i| -> f32 { src[i] });
         let _h = gpu_task!(&mut a, |i| { a[i] = 0.0; });
         let y = gpu_task!(N, [alias: Stage<f32>], |i| -> f32 { src[i] + alias[(i + 1u32) % 4u32] });",
    );
    assert!(summaries.iter().all(|stage| stage.form != Form::Unknown));
    assert!(matches!(
        &finding(&report, "x", "y").outcome,
        Outcome::Blocked(Block::Reorder { by, .. }) if by == "_h"
    ));
}

#[test]
fn a_capture_or_an_in_place_shape_the_block_does_not_track_is_a_stage_it_could_not_read() {
    // `foreign` and `t` are not declared in the block, so what the stage does to them is not known.
    for body in [
        "let src = b.input::<f32>(N);
         let x = gpu_task!(N, |i| -> f32 { src[i] });
         let bad = gpu_task!(N, [foreign: Stage<f32>], |i| -> f32 { foreign[i] });
         let y = gpu_task!(N, |i| -> f32 { src[i] * 2.0 });",
        "let src = b.input::<f32>(N);
         let x = gpu_task!(N, |i| -> f32 { src[i] });
         let bad = gpu_task!(&mut t, |i| { t[i] = 0.0; });
         let y = gpu_task!(N, |i| -> f32 { src[i] * 2.0 });",
    ] {
        let (summaries, report) = block(body);
        assert_eq!(summaries[1].form, Form::Unknown, "{body}");
        assert!(
            matches!(
                &finding(&report, "x", "y").outcome,
                Outcome::Blocked(Block::Reorder { by, .. }) if by == "bad"
            ),
            "{body}"
        );
        // The unread stage has no touches of its own, so no pair is reported with it.
        assert!(
            report
                .findings
                .iter()
                .all(|finding| finding.first != "bad" && finding.second != "bad"),
            "{body}"
        );
    }
}

#[test]
fn a_name_the_block_mutates_is_an_unknown_extent() {
    let two = |declaration: &str, between: &str, shape: &str| {
        block(&format!(
            "let src = b.input::<f32>(N); {declaration}
             let a = gpu_task!({shape}, |i| -> f32 {{ src[i] }}); {between}
             let c = gpu_task!({shape}, |i| -> f32 {{ src[i] * 2.0 }});"
        ))
        .1
    };
    // The control: an unmutated name spells one extent, so the pair are siblings.
    let plain = two("let len = N;", "", "len");
    assert!(matches!(
        finding(&plain, "a", "c").outcome,
        Outcome::Siblings { .. }
    ));
    // `let mut`, assigned between the two stages; an outer name assigned in the block; a compound assignment; a `&mut`.
    for (declaration, between, shape) in [
        ("let mut len = N;", "len /= 2;", "len"),
        ("let mut len = N;", "", "len"),
        ("", "n = 4;", "n"),
        ("", "n += 1;", "n"),
        ("", "grow(&mut n);", "n"),
    ] {
        let report = two(declaration, between, shape);
        assert_eq!(
            finding(&report, "a", "c").outcome,
            Outcome::Blocked(Block::UnknownExtent),
            "{declaration} {between}"
        );
        assert_eq!(report.counts().unknown_extent, 1);
    }
}

#[test]
fn a_stage_under_an_if_a_match_or_a_block_is_a_stage_the_analysis_could_not_read() {
    for body in [
        // Two branches of one `if` are not siblings: they never both run.
        "let src = b.input::<f32>(N);
         if c { let x = gpu_task!(N, |i| -> f32 { src[i] }); } else { let y = gpu_task!(N, |i| -> f32 { src[i] * 2.0 }); }",
        // The value of an `if`.
        "let src = b.input::<f32>(N);
         let z = if c { gpu_task!(N, |i| -> f32 { src[i] }) } else { gpu_task!(N, |i| -> f32 { src[i] * 2.0 }) };",
        "let src = b.input::<f32>(N);
         match c { 0 => { let x = gpu_task!(N, |i| -> f32 { src[i] }); } _ => { let y = gpu_task!(N, |i| -> f32 { src[i] * 2.0 }); } }",
        "let src = b.input::<f32>(N);
         { let x = gpu_task!(N, |i| -> f32 { src[i] }); }
         { let y = gpu_task!(N, |i| -> f32 { src[i] * 2.0 }); }",
    ] {
        let (summaries, report) = block(body);
        assert_eq!(summaries.len(), 2, "{body}");
        assert!(summaries.iter().all(|stage| stage.form == Form::Unknown), "{body}");
        let counts = report.counts();
        assert_eq!(counts.siblings_all + counts.siblings_some, 0, "{body}");
        assert_eq!(counts.chain_free + counts.chain_in_place, 0, "{body}");
        assert_eq!(counts.blocked, 0, "{body}");
        assert!(report.findings.is_empty(), "{body}");
    }
}

#[test]
fn a_name_declared_in_an_inner_block_does_not_shadow_the_outer_one_after_it() {
    let (summaries, _) = block(
        "let src = b.input::<f32>(N); let x = b.input::<f32>(N);
         { let x = gpu_task!(N, |i| -> f32 { src[i] }); }
         let y = gpu_task!(N, |i| -> f32 { x[i] + 1.0 });",
    );
    let last = summaries.last().unwrap();
    assert_eq!(last.name, "y");
    // `src` is the first `let` of the block, the outer `x` the second, the inner `x` the third.
    let read = last.touches.iter().find(|touch| touch.name == "x").unwrap();
    assert_eq!(read.handle, 1, "{last:#?}");
}

#[test]
fn a_handle_the_block_reassigns_has_no_buffer_identity() {
    // `h` is its own buffer and then `a`: the in-place stage writes `a`, so `x` and `y` (both read `a`) cannot be reordered across it.
    let (summaries, report) = block(
        "let a = b.input::<f32>(N); let mut h = b.input::<f32>(N); h = a;
         let x = gpu_task!(N, |i| -> f32 { a[i] });
         gpu_task!(&mut h, |i| { h[i] = 0.0; });
         let y = gpu_task!(N, |i| -> f32 { a[i] * 2.0 });",
    );
    assert_eq!(summaries[1].form, Form::Unknown);
    assert!(matches!(
        &finding(&report, "x", "y").outcome,
        Outcome::Blocked(Block::Reorder { .. })
    ));
    let counts = report.counts();
    assert_eq!(counts.reorder_all + counts.reorder_some, 0);
}

#[test]
fn a_name_that_a_method_call_or_a_macro_may_mutate_counts_as_mutated() {
    for between in ["n.add_assign(1);", "bump!(n);", "n.saturating_sub(1);"] {
        let report = block(&format!(
            "let src = b.input::<f32>(N); let n = N;
             let a = gpu_task!(n, |i| -> f32 {{ src[i] }}); {between}
             let c = gpu_task!(n, |i| -> f32 {{ src[i] * 2.0 }});"
        ))
        .1;
        assert_eq!(
            finding(&report, "a", "c").outcome,
            Outcome::Blocked(Block::UnknownExtent),
            "{between}"
        );
    }
}

#[test]
fn an_unread_stage_is_listed_with_its_reason_and_counted() {
    let (_, report) = block(
        "let src = b.input::<f32>(N);
         let x = gpu_task!(N, |i| -> f32 { src[i] });
         let bad = gpu_task!(N, [foreign: Stage<f32>], |i| -> f32 { foreign[i] });
         let y = gpu_task!(N, |i| -> f32 { src[i] * 2.0 });",
    );
    assert_eq!(report.unread.len(), 1);
    assert_eq!(report.unread[0].0, "bad");
    assert_eq!(report.counts().unread_stages, 1);
    let text = report.render("t");
    assert!(
        text.iter()
            .any(|line| line.trim_start().starts_with("unread") && line.contains("bad")),
        "{text:#?}"
    );
}

#[test]
fn two_retype_views_of_one_buffer_are_one_buffer() {
    // `v2` is written in place and `v1` is the same buffer: `x` and `y` cannot be reordered across the write.
    let (summaries, report) = block(
        "let raw = b.input::<u32>(N);
         let v1: Stage<u32> = raw.retype::<u32>(); let v2: Stage<u32> = raw.retype::<u32>();
         let x = gpu_task!(N, |i| -> u32 { v1[i] });
         gpu_task!(&mut v2, |i| { v2[i] = 0u32; });
         let y = gpu_task!(N, |i| -> u32 { v1[i] + 1u32 });",
    );
    assert!(summaries.iter().all(|stage| stage.form != Form::Unknown));
    assert!(matches!(
        &finding(&report, "x", "y").outcome,
        Outcome::Blocked(Block::Reorder { .. })
    ));
}

#[test]
fn a_view_or_an_in_place_result_of_a_name_that_does_not_resolve_has_no_buffer() {
    // The in-place result of a reassigned target: `r` is `h`'s buffer, which is unknown, so the stage on `r` is unread.
    let (summaries, report) = block(
        "let a = b.input::<f32>(N); let mut h = b.input::<f32>(N); h = a;
         let x = gpu_task!(N, |i| -> f32 { a[i] });
         let r = gpu_task!(&mut h, |i| { h[i] = 0.0; });
         gpu_task!(&mut r, |i| { r[i] = 1.0; });
         let y = gpu_task!(N, |i| -> f32 { a[i] * 2.0 });",
    );
    assert_eq!(summaries[2].form, Form::Unknown);
    assert!(matches!(
        &finding(&report, "x", "y").outcome,
        Outcome::Blocked(Block::Reorder { .. })
    ));
    // A view of a receiver that is reassigned has no buffer either.
    let (summaries, report) = block(
        "let a = b.input::<u32>(N); let mut raw = b.input::<u32>(N); raw = a;
         let v: Stage<u32> = raw.retype::<u32>();
         let x = gpu_task!(N, |i| -> u32 { a[i] });
         gpu_task!(&mut v, |i| { v[i] = 0u32; });
         let y = gpu_task!(N, |i| -> u32 { a[i] + 1u32 });",
    );
    assert_eq!(summaries[1].form, Form::Unknown);
    assert!(matches!(
        &finding(&report, "x", "y").outcome,
        Outcome::Blocked(Block::Reorder { .. })
    ));
}

#[test]
fn a_retype_of_a_name_that_is_no_handle_of_the_block_has_no_buffer() {
    // `c` is a copy, not a handle the block declares: a stage on its view is unread.
    let (summaries, _) = block(
        "let a = b.input::<u32>(N); let c = a;
         let v: Stage<u32> = c.retype::<u32>();
         gpu_task!(&mut v, |i| { v[i] = 0u32; });",
    );
    assert_eq!(summaries[0].form, Form::Unknown);
}

#[test]
fn a_retype_of_a_stage_result_in_a_plain_block_leaves_the_stages_read() {
    // The D275 idiom: `raw` is a stage result, `bad` its view; a stage on either is a stage the analysis reads.
    let (summaries, report) = block(
        "let raw = gpu_task!(N, |i| -> u32 { 9u32 + i * 0u32 });
         let bad: Stage<u32> = raw.retype::<u32>();
         let seen = gpu_task!(N, |i| -> u32 { bad[i] + 1u32 });
         let again = gpu_task!(N, |i| -> u32 { raw[i] + 2u32 });",
    );
    assert!(summaries.iter().all(|stage| stage.form != Form::Unknown));
    assert!(report.unread.is_empty(), "{:?}", report.unread);
}

#[test]
fn a_retype_of_an_annotated_input_or_of_a_view_leaves_the_stages_read() {
    let (summaries, report) = block(
        "let raw: Stage<u32> = b.input(N);
         let v: Stage<u32> = raw.retype::<u32>();
         let w: Stage<u32> = v.retype::<u32>();
         let x = gpu_task!(N, |i| -> u32 { v[i] });
         let y = gpu_task!(N, |i| -> u32 { w[i] + 1u32 });",
    );
    assert!(summaries.iter().all(|stage| stage.form != Form::Unknown));
    assert!(report.unread.is_empty(), "{:?}", report.unread);
    // `v` and `w` are `raw`'s buffer (the first `let` of the block), not buffers of their own.
    assert_eq!(handle_of(&summaries, "x", "v"), 0, "{summaries:#?}");
    assert_eq!(handle_of(&summaries, "y", "w"), 0, "{summaries:#?}");
}

/// The handle (the index of the buffer's `let`) that the stage `stage` touches by the name `name`.
fn handle_of(summaries: &[crate::fusion::Stage], stage: &str, name: &str) -> usize {
    summaries
        .iter()
        .find(|summary| summary.name == stage)
        .and_then(|summary| summary.touches.iter().find(|touch| touch.name == name))
        .unwrap_or_else(|| panic!("no touch of {name} in {stage}: {summaries:#?}"))
        .handle
}

#[test]
fn a_write_to_a_view_of_a_view_is_a_write_to_the_annotated_inputs_buffer() {
    // `w` views `v` views `raw`: the in-place stage on `w` writes `raw`'s buffer between the two readers of `v`, so
    // they cannot be brought together.
    let (summaries, report) = block(
        "let raw: Stage<u32> = b.input(N);
         let v: Stage<u32> = raw.retype::<u32>();
         let w: Stage<u32> = v.retype::<u32>();
         let x = gpu_task!(N, |i| -> u32 { v[i] });
         let _h = gpu_task!(&mut w, |i| { w[i] = 0u32; });
         let y = gpu_task!(N, |i| -> u32 { v[i] + 1u32 });",
    );
    assert!(summaries.iter().all(|stage| stage.form != Form::Unknown));
    assert!(matches!(
        &finding(&report, "x", "y").outcome,
        Outcome::Blocked(Block::Reorder { .. })
    ));
}

/// An op output: `s` is the scan's buffer, `v` its view; the in-place stage on `v` writes `s` between its readers.
const OP_OUTPUT_VIEW: &str = "let src = b.input::<u32>(N);
         let s = gust::scan(&src);
         let v: Stage<u32> = s.retype::<u32>();
         let x = gpu_task!(N, |i| -> u32 { s[i] });
         let _h = gpu_task!(&mut v, |i| { v[i] = 0u32; });
         let y = gpu_task!(N, |i| -> u32 { s[i] + 1u32 });";

/// An in-place result: `r` is `a`'s buffer, `v` its view.
const IN_PLACE_VIEW: &str = "let a = b.input::<u32>(N);
         let r = gpu_task!(&mut a, |i| { a[i] = 1u32; });
         let v: Stage<u32> = r.retype::<u32>();
         let x = gpu_task!(N, |i| -> u32 { a[i] });
         let _h = gpu_task!(&mut v, |i| { v[i] = 0u32; });
         let y = gpu_task!(N, |i| -> u32 { a[i] + 1u32 });";

#[test]
fn a_view_of_an_op_output_has_the_op_outputs_handle() {
    let (summaries, _) = block(OP_OUTPUT_VIEW);
    assert!(summaries.iter().all(|stage| stage.form != Form::Unknown));
    assert_eq!(
        handle_of(&summaries, "_h", "v"),
        handle_of(&summaries, "x", "s"),
        "{summaries:#?}"
    );
}

#[test]
fn a_write_to_a_view_of_an_op_output_blocks_the_reorder_of_its_readers() {
    let (_, report) = block(OP_OUTPUT_VIEW);
    assert!(matches!(
        &finding(&report, "x", "y").outcome,
        Outcome::Blocked(Block::Reorder { .. })
    ));
}

#[test]
fn a_view_of_an_in_place_result_has_the_targets_handle() {
    let (summaries, _) = block(IN_PLACE_VIEW);
    assert!(summaries.iter().all(|stage| stage.form != Form::Unknown));
    assert_eq!(
        handle_of(&summaries, "_h", "v"),
        handle_of(&summaries, "x", "a"),
        "{summaries:#?}"
    );
}

#[test]
fn a_write_to_a_view_of_an_in_place_result_blocks_the_reorder_of_its_readers() {
    let (_, report) = block(IN_PLACE_VIEW);
    assert!(matches!(
        &finding(&report, "x", "y").outcome,
        Outcome::Blocked(Block::Reorder { .. })
    ));
}

#[test]
fn a_retype_of_a_reassigned_stage_result_still_counts_as_mutated() {
    let (summaries, _) = block(
        "let a = gpu_task!(N, |i| -> u32 { i });
         let mut raw = gpu_task!(N, |i| -> u32 { i + 1u32 }); raw = a;
         let v: Stage<u32> = raw.retype::<u32>();
         gpu_task!(&mut v, |i| { v[i] = 0u32; });",
    );
    assert_eq!(summaries[2].form, Form::Unknown);
}
