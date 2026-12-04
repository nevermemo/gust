//! The tests of the fusion analysis: the facts of a body, the extent of a shape, the classification of the pairs of
//! a batch, the text and the report file.

use std::{
    fs,
    sync::atomic::{AtomicUsize, Ordering},
};

use proc_macro2::{Span, TokenStream};

use super::*;
use crate::expand::{Environment, Profile};

// ---- helpers ----

fn idents(names: &[&str]) -> Vec<syn::Ident> {
    names
        .iter()
        .map(|name| syn::Ident::new(name, Span::call_site()))
        .collect()
}

fn closure(text: &str) -> syn::ExprClosure {
    match crate::diagnostics::testing::parse_str::<syn::Expr>(text).unwrap() {
        syn::Expr::Closure(closure) => closure,
        other => panic!("not a closure: {other:?}"),
    }
}

/// The facts of the closure `text`, with the given buffer views and in-place targets.
fn facts(text: &str, views: &[&str], targets: &[&str]) -> Facts {
    facts_of_closure(&closure(text), &idents(views), &idents(targets))
}

/// What the body does to `name`, panicking when it names no such buffer.
fn access(facts: &Facts, name: &str) -> Access {
    facts
        .accesses
        .iter()
        .find(|(known, _)| known == name)
        .unwrap_or_else(|| panic!("no access of `{name}` in {facts:?}"))
        .1
}

const READ_OWN: Access = Access {
    read: Reach::Own,
    write: Reach::None,
};
const READ_ANY: Access = Access {
    read: Reach::Any,
    write: Reach::None,
};
const WRITE_OWN: Access = Access {
    read: Reach::None,
    write: Reach::Own,
};
const BOTH_OWN: Access = Access {
    read: Reach::Own,
    write: Reach::Own,
};

// ---- the facts of a body ----

#[test]
fn an_index_that_is_the_closures_parameter_is_the_own_index() {
    let found = facts("|i| -> f32 { a[i] * k }", &["a"], &[]);
    assert_eq!(found.accesses, [("a".to_owned(), READ_OWN)]);
    assert!(!found.atomic);
    // A name that is not a buffer view is not an access.
    assert!(found.accesses.iter().all(|(name, _)| name != "k"));
}

#[test]
fn a_two_dimensional_index_is_own_only_as_the_pair_in_order() {
    let own = facts("|x, y| -> u32 { a[(x, y)] + 1 }", &["a"], &[]);
    assert_eq!(access(&own, "a"), READ_OWN);
    let swapped = facts("|x, y| -> u32 { a[(y, x)] + 1 }", &["a"], &[]);
    assert_eq!(access(&swapped, "a"), READ_ANY);
    let one_component = facts("|x, y| -> u32 { a[x] + y }", &["a"], &[]);
    assert_eq!(access(&one_component, "a"), READ_ANY);
    let shifted = facts("|x, y| -> u32 { a[(x, y + 1)] }", &["a"], &[]);
    assert_eq!(access(&shifted, "a"), READ_ANY);
    // A pair of a 1-D stage and a single index of a 2-D one are never the own index.
    let pair_of_one = facts("|i| -> u32 { a[(i, i)] }", &["a"], &[]);
    assert_eq!(access(&pair_of_one, "a"), READ_ANY);
}

#[test]
fn any_other_index_is_any_and_joins_with_an_own_read_of_the_same_buffer() {
    let shifted = facts("|i| -> f32 { a[i + 1] }", &["a"], &[]);
    assert_eq!(access(&shifted, "a"), READ_ANY);
    let mixed = facts("|i| -> f32 { a[i] + a[i + 1] }", &["a"], &[]);
    assert_eq!(access(&mixed, "a"), READ_ANY);
    let literal = facts("|i| -> f32 { a[0] + a[i] }", &["a"], &[]);
    assert_eq!(access(&literal, "a"), READ_ANY);
    // The index of a read is read too: `b` is read at the own index, `a` at a computed one.
    let computed = facts("|i| -> f32 { a[b[i]] }", &["a", "b"], &[]);
    assert_eq!(access(&computed, "a"), READ_ANY);
    assert_eq!(access(&computed, "b"), READ_OWN);
}

#[test]
fn the_spellings_of_the_own_index_are_one_fact() {
    for body in ["a[i]", "a[(i)]", "a[{ i }]", "a[((i))]", "(a)[i]"] {
        let found = facts(&format!("|i| -> f32 {{ {body} }}"), &["a"], &[]);
        assert_eq!(access(&found, "a"), READ_OWN, "{body}");
    }
}

#[test]
fn a_field_of_an_element_is_read_at_the_index_of_the_element() {
    let own = facts("|i| -> f32 { rows[i].a + rows[i].b }", &["rows"], &[]);
    assert_eq!(access(&own, "rows"), READ_OWN);
    let shifted = facts("|i| -> f32 { rows[i + 1].a }", &["rows"], &[]);
    assert_eq!(access(&shifted, "rows"), READ_ANY);
}

#[test]
fn a_buffer_that_is_not_indexed_in_place_is_any() {
    // Bound to another name, passed on, used as a receiver, matched: the alias reaches the buffer anywhere.
    for body in [
        "{ let d = a; d[i] }",
        "{ helper(a) }",
        "{ a.len() as f32 }",
        "{ match a { _ => 0.0 } }",
    ] {
        let found = facts(&format!("|i| -> f32 {body}"), &["a"], &[]);
        assert_eq!(access(&found, "a"), READ_ANY, "{body}");
    }
}

#[test]
fn a_body_that_binds_the_closures_parameter_again_has_every_access_any() {
    for body in [
        "{ let i = i + 1; a[i] }",
        "{ let mut s = 0.0; for i in 0..4u32 { s += a[i]; } s }",
        "{ let f = |i: u32| a[i]; f(i) }",
        "{ match i { i => a[i] } }",
    ] {
        let found = facts(&format!("|i| -> f32 {body}"), &["a"], &[]);
        assert_eq!(access(&found, "a"), READ_ANY, "{body}");
    }
    // The same body with a fresh name keeps the own index.
    let fresh = facts("|i| -> f32 { let j = i; a[i] + a[j] }", &["a"], &[]);
    assert_eq!(
        access(&fresh, "a"),
        READ_ANY,
        "an alias of the index is not followed"
    );
    let plain = facts("|i| -> f32 { let s = a[i]; s }", &["a"], &[]);
    assert_eq!(access(&plain, "a"), READ_OWN);
}

#[test]
fn a_body_that_binds_a_buffers_name_again_reads_it_at_any_index() {
    let found = facts(
        "|i| -> f32 { let rows = other[i]; rows + 1.0 }",
        &["rows", "other"],
        &[],
    );
    assert_eq!(access(&found, "rows"), READ_ANY);
    assert_eq!(access(&found, "other"), READ_OWN);
}

#[test]
fn writes_are_assignments_compound_assignments_and_mutable_borrows() {
    let assign = facts("|i| { t[i] = 0.0; }", &["t"], &["t"]);
    assert_eq!(access(&assign, "t"), WRITE_OWN);
    let update = facts("|i| { t[i] = t[i] * 2.0; }", &["t"], &["t"]);
    assert_eq!(access(&update, "t"), BOTH_OWN);
    let compound = facts("|i| { t[i] += a[i]; }", &["t", "a"], &["t"]);
    assert_eq!(access(&compound, "t"), BOTH_OWN);
    assert_eq!(access(&compound, "a"), READ_OWN);
    let shifted = facts("|i| { t[i + 1] = 0.0; }", &["t"], &["t"]);
    assert_eq!(
        access(&shifted, "t"),
        Access {
            read: Reach::None,
            write: Reach::Any
        }
    );
    let borrowed = facts("|i| { f(&mut t[i]); }", &["t"], &["t"]);
    assert_eq!(access(&borrowed, "t"), BOTH_OWN);
    let field = facts("|i| { t[i].a = 1.0; }", &["t"], &["t"]);
    assert_eq!(access(&field, "t"), WRITE_OWN);
}

#[test]
fn an_in_place_target_used_in_a_way_the_analysis_cannot_follow_is_read_and_written_anywhere() {
    let aliased = facts("|i| { let d = t; d[i] = 0.0; }", &["t"], &["t"]);
    assert_eq!(
        access(&aliased, "t"),
        Access {
            read: Reach::Any,
            write: Reach::Any
        }
    );
    // A capture is never written, whatever the body does with it.
    let capture = facts("|i| -> f32 { helper(a) }", &["a"], &[]);
    assert_eq!(access(&capture, "a"), READ_ANY);
}

#[test]
fn a_call_of_an_atomic_operation_marks_the_stage() {
    let atomic = facts("|i| { atomic_add(&mut t[i], 1u32); }", &["t"], &["t"]);
    assert!(atomic.atomic);
    assert_eq!(access(&atomic, "t"), BOTH_OWN);
    for name in [
        "atomic_min",
        "atomic_max",
        "atomic_exchange",
        "atomic_compare_exchange",
    ] {
        let found = facts(
            &format!("|i| {{ {name}(&mut t[i], 1u32); }}"),
            &["t"],
            &["t"],
        );
        assert!(found.atomic, "{name}");
    }
    assert!(!facts("|i| { t[i] = 1u32; }", &["t"], &["t"]).atomic);
}

#[test]
fn a_closure_parameter_that_is_not_a_plain_name_has_no_own_index() {
    let found = facts("|(x, y)| -> f32 { a[(x, y)] }", &["a"], &[]);
    assert_eq!(access(&found, "a"), READ_ANY);
}

#[test]
fn a_typed_closure_parameter_is_a_plain_name() {
    let found = facts("|i: u32| -> f32 { a[i] }", &["a"], &[]);
    assert_eq!(access(&found, "a"), READ_OWN);
}

// ---- the extent of a shape ----

fn extent(text: &str) -> Extent {
    let shape = crate::diagnostics::testing::parse_str::<syn::Expr>(text).unwrap();
    extent_of(&shape, &|name| {
        matches!(name.to_string().as_str(), "n" | "m" | "w" | "h" | "size")
            .then(|| format!("let:{name}"))
    })
}

#[test]
fn an_extent_is_the_identity_of_the_names_and_literals_that_spell_it() {
    assert_eq!(extent("n"), Extent::Known(vec!["let:n".to_owned()]));
    assert_eq!(extent("&size"), Extent::Known(vec!["let:size".to_owned()]));
    assert_eq!(extent("(n)"), Extent::Known(vec!["let:n".to_owned()]));
    assert_eq!(extent("1024"), Extent::Known(vec!["#1024".to_owned()]));
    assert_eq!(extent("1024u32"), Extent::Known(vec!["#1024".to_owned()]));
    assert_eq!(
        extent("(w, h)"),
        Extent::Known(vec!["let:w".to_owned(), "let:h".to_owned()])
    );
    assert_eq!(
        extent("(&w, 4)"),
        Extent::Known(vec!["let:w".to_owned(), "#4".to_owned()])
    );
    // Equal numbers under two names are two extents, and a pair is not the handle that holds it.
    assert_ne!(extent("n"), extent("m"));
    assert_ne!(extent("(w, h)"), extent("&size"));
}

#[test]
fn an_expression_or_an_undeclared_name_is_an_unknown_extent() {
    for text in ["n + 1", "len()", "other", "(w, other)", "&mut n", "1.5"] {
        assert_eq!(extent(text), Extent::Unknown, "{text}");
    }
}

// ---- the classification of pairs ----

/// The id of a one-letter handle name.
fn id(name: &str) -> usize {
    assert_eq!(name.len(), 1, "the tests name handles by one letter");
    usize::from(name.as_bytes()[0])
}

const NONE: Reach = Reach::None;
const OWN: Reach = Reach::Own;
const ANY: Reach = Reach::Any;

fn known(name: &str) -> Extent {
    Extent::Known(vec![format!("let:{name}")])
}

/// A stage of rank 1 over `n` with the given `(handle, read, write)`.
fn stage(name: &str, form: Form, touches: &[(&str, Reach, Reach)]) -> Stage {
    let mut built = Stage::new(name, form, 1, known("n"), None);
    for (handle, read, write) in touches {
        built.touch(
            id(handle),
            handle,
            Access {
                read: *read,
                write: *write,
            },
        );
    }
    built
}

/// A free stage that reads `reads` at the own index and writes its result `result` at the own index.
fn free(name: &str, reads: &[&str], result: &str) -> Stage {
    let mut touches: Vec<(&str, Reach, Reach)> =
        reads.iter().map(|read| (*read, OWN, NONE)).collect();
    touches.push((result, NONE, OWN));
    stage(name, Form::Free, &touches)
}

fn only(report: &Report) -> &Finding {
    assert_eq!(report.findings.len(), 1, "{:#?}", report.findings);
    &report.findings[0]
}

#[test]
fn a_chain_of_two_free_stages_reading_at_the_own_index_is_a_chain() {
    let report = diagnose(&[free("s1", &["x"], "y"), free("s2", &["y"], "z")]);
    let finding = only(&report);
    assert_eq!(finding.outcome, Outcome::Chain { in_place: false });
    assert!(finding.adjacent && finding.shared.is_empty());
    assert_eq!(
        report.counts(),
        Counts {
            chain_free: 1,
            ..Counts::default()
        }
    );
}

#[test]
fn a_chain_whose_second_stage_reads_a_neighbour_is_blocked_by_the_raw_hazard() {
    let second = stage("s2", Form::Free, &[("y", ANY, NONE), ("z", NONE, OWN)]);
    let report = diagnose(&[free("s1", &["x"], "y"), second]);
    let Outcome::Blocked(Block::Hazard {
        hazard,
        handle,
        detail,
    }) = &only(&report).outcome
    else {
        panic!("{:#?}", report.findings);
    };
    assert_eq!((*hazard, handle.as_str()), (Hazard::Raw, "y"));
    assert_eq!(detail, "`s2` reads `y` at an index that is not its own");
    assert_eq!(report.counts().blocked, 1);
    // The first stage's side of the same hazard is named for the first stage.
    let first = stage("s1", Form::Free, &[("x", OWN, NONE), ("y", NONE, ANY)]);
    let report = diagnose(&[first, free("s2", &["y"], "z")]);
    let Outcome::Blocked(Block::Hazard { detail, .. }) = &only(&report).outcome else {
        panic!("{:#?}", report.findings);
    };
    assert_eq!(detail, "`s1` writes `y` at an index that is not its own");
}

#[test]
fn an_in_place_stage_after_a_reader_of_its_target_is_a_chain_with_an_in_place_member() {
    // WAR only: the first stage reads `x` at its own index, the second updates `x` in place.
    let reader = free("s1", &["x"], "y");
    let update = stage("s2", Form::InPlace, &[("x", OWN, OWN)]);
    let report = diagnose(&[reader, update]);
    assert_eq!(only(&report).outcome, Outcome::Chain { in_place: true });
    assert_eq!(report.counts().chain_in_place, 1);
}

#[test]
fn two_in_place_stages_on_one_target_are_a_chain_with_an_in_place_member() {
    let first = stage("s1", Form::InPlace, &[("x", OWN, OWN)]);
    let second = stage("s2", Form::InPlace, &[("x", OWN, OWN)]);
    let report = diagnose(&[first, second]);
    assert_eq!(only(&report).outcome, Outcome::Chain { in_place: true });
    // A write-only pair is a WAW and no RAW: also the second column.
    let first = stage("s1", Form::InPlace, &[("x", NONE, OWN)]);
    let second = stage("s2", Form::InPlace, &[("x", NONE, OWN)]);
    assert_eq!(
        only(&diagnose(&[first, second])).outcome,
        Outcome::Chain { in_place: true }
    );
}

#[test]
fn a_free_stage_reading_an_in_place_result_is_a_chain_with_an_in_place_member() {
    let update = stage("s1", Form::InPlace, &[("x", OWN, OWN)]);
    let report = diagnose(&[update, free("s2", &["x"], "y")]);
    assert_eq!(only(&report).outcome, Outcome::Chain { in_place: true });
}

#[test]
fn a_chain_that_also_shares_a_read_names_the_shared_buffers() {
    let first = free("s1", &["x", "k"], "y");
    let second = free("s2", &["y", "k"], "z");
    let finding = &diagnose(&[first, second]).findings[0];
    assert_eq!(finding.outcome, Outcome::Chain { in_place: false });
    assert_eq!(finding.shared, ["k"]);
}

#[test]
fn two_stages_reading_one_buffer_at_the_own_index_are_siblings_that_share_all_their_inputs() {
    let report = diagnose(&[free("s1", &["x"], "y"), free("s2", &["x"], "z")]);
    let finding = only(&report);
    assert_eq!(finding.outcome, Outcome::Siblings { tag: Tag::All });
    assert_eq!(finding.shared, ["x"]);
    assert_eq!(report.counts().siblings_all, 1);
}

#[test]
fn siblings_that_share_only_some_inputs_are_tagged_so() {
    let report = diagnose(&[free("s1", &["x"], "y"), free("s2", &["x", "w"], "z")]);
    assert_eq!(only(&report).outcome, Outcome::Siblings { tag: Tag::Some });
    assert_eq!(report.counts().siblings_some, 1);
}

#[test]
fn a_read_at_a_computed_index_does_not_stop_two_readers_from_being_siblings() {
    // Both stages only read `a`: reads never conflict, whatever the index.
    let first = stage("s1", Form::Free, &[("a", ANY, NONE), ("y", NONE, OWN)]);
    let second = stage("s2", Form::Free, &[("a", ANY, NONE), ("z", NONE, OWN)]);
    let report = diagnose(&[first, second]);
    assert_eq!(only(&report).outcome, Outcome::Siblings { tag: Tag::All });
}

#[test]
fn siblings_with_no_shared_input_are_a_note_and_never_a_candidate() {
    let report = diagnose(&[free("s1", &["x"], "y"), free("s2", &["w"], "z")]);
    let finding = only(&report);
    assert_eq!(finding.outcome, Outcome::SiblingsNoInput);
    let counts = report.counts();
    assert_eq!(counts.siblings_no_input, 1);
    assert_eq!(counts.siblings_all + counts.siblings_some, 0);
}

#[test]
fn a_pair_that_does_not_fit_one_launch_is_not_even_a_note() {
    let first = free("s1", &["x"], "y");
    let mut second = free("s2", &["w"], "z");
    second.extent = known("m");
    assert!(diagnose(&[first, second]).findings.is_empty());
}

#[test]
fn a_shared_input_pair_with_a_stage_between_is_a_legal_reorder_when_the_second_may_move_up() {
    let stages = [
        free("s1", &["x"], "y"),
        free("s2", &["p"], "q"),
        free("s3", &["x"], "z"),
    ];
    let report = diagnose(&stages);
    assert_eq!(report.findings.len(), 3, "{:#?}", report.findings);
    let reorder = report
        .findings
        .iter()
        .find(|finding| finding.first == "s1" && finding.second == "s3")
        .unwrap();
    assert!(!reorder.adjacent);
    assert_eq!(
        reorder.outcome,
        Outcome::Reorder {
            tag: Tag::All,
            across: vec!["s2".to_owned()]
        }
    );
    let counts = report.counts();
    assert_eq!((counts.reorder_all, counts.siblings_no_input), (1, 2));
}

#[test]
fn a_reorder_is_blocked_by_the_stage_between_that_the_second_depends_on() {
    let stages = [
        free("s1", &["x"], "y"),
        free("s2", &["p"], "q"),
        free("s3", &["x", "q"], "z"),
    ];
    let report = diagnose(&stages);
    let blocked = report
        .findings
        .iter()
        .find(|finding| finding.first == "s1" && finding.second == "s3")
        .unwrap();
    assert_eq!(
        blocked.outcome,
        Outcome::Blocked(Block::Reorder {
            by: "s2".to_owned(),
            hazard: Hazard::Raw,
            handle: "q".to_owned()
        })
    );
    assert_eq!(report.counts().reorder_blocked, 1);
    // `s2` and `s3` are a chain, `s1` and `s2` a note.
    assert_eq!(report.counts().chain_free, 1);
    // A write by the stage between to a buffer the second reads is a RAW; a read of a buffer the second writes, a WAR.
    let war = [
        free("s1", &["x"], "y"),
        free("s2", &["z"], "q"),
        free("s3", &["x"], "z"),
    ];
    let blocked = &diagnose(&war)
        .findings
        .iter()
        .find(|finding| finding.first == "s1" && finding.second == "s3")
        .unwrap()
        .outcome
        .clone();
    assert_eq!(
        *blocked,
        Outcome::Blocked(Block::Reorder {
            by: "s2".to_owned(),
            hazard: Hazard::War,
            handle: "z".to_owned()
        })
    );
}

#[test]
fn a_stage_the_macro_could_not_read_between_blocks_every_reorder() {
    let opaque = stage("s2", Form::Unknown, &[]);
    let stages = [free("s1", &["x"], "y"), opaque, free("s3", &["x"], "z")];
    let report = diagnose(&stages);
    let blocked = report
        .findings
        .iter()
        .find(|finding| finding.first == "s1" && finding.second == "s3")
        .unwrap();
    assert!(matches!(
        blocked.outcome,
        Outcome::Blocked(Block::Reorder { ref by, .. }) if by == "s2"
    ));
}

#[test]
fn a_counted_stage_a_library_op_and_a_scatter_stage_are_never_members() {
    for (form, why) in [
        (Form::Counted, "a counted stage"),
        (Form::Op, "a library op"),
        (Form::Scatter, "a scatter stage"),
        (Form::Unknown, "a stage the macro could not read"),
    ] {
        let other = stage("s2", form, &[("y", OWN, NONE), ("z", NONE, OWN)]);
        let report = diagnose(&[free("s1", &["x"], "y"), other]);
        assert_eq!(
            only(&report).outcome,
            Outcome::Blocked(Block::NotMember {
                stage: "s2".to_owned(),
                why
            }),
            "{form:?}"
        );
        assert_eq!(report.counts().blocked, 1);
    }
}

#[test]
fn a_stage_that_uses_atomics_is_never_a_member() {
    let mut second = free("s2", &["y"], "z");
    second.atomic = true;
    let report = diagnose(&[free("s1", &["x"], "y"), second]);
    assert_eq!(
        only(&report).outcome,
        Outcome::Blocked(Block::NotMember {
            stage: "s2".to_owned(),
            why: "a stage that uses atomics"
        })
    );
}

#[test]
fn an_atomic_stage_is_never_a_member_and_blocks_only_through_its_targets() {
    let atomic = || {
        stage(
            "s2",
            Form::Atomic,
            &[("t", NONE, ANY), ("p", OWN, NONE), ("q", NONE, NONE)],
        )
    };
    // As the second stage of an adjacent pair it is not a member.
    let report = diagnose(&[free("s1", &["x"], "p"), atomic()]);
    assert_eq!(
        only(&report).outcome,
        Outcome::Blocked(Block::NotMember {
            stage: "s2".to_owned(),
            why: "an atomic stage"
        })
    );
    // A chain through its target is no chain: the writer of `t` before it and the reader of `t` after it are each
    // paired with a stage that is not a member.
    let chain = diagnose(&[free("s1", &["x"], "t"), atomic(), free("s3", &["t"], "z")]);
    for (first, second) in [("s1", "s2"), ("s2", "s3")] {
        let blocked = chain
            .findings
            .iter()
            .find(|finding| finding.first == first && finding.second == second)
            .unwrap();
        assert!(
            matches!(&blocked.outcome, Outcome::Blocked(Block::NotMember { stage, .. }) if stage == "s2"),
            "{first} + {second}: {blocked:?}"
        );
    }
    assert_eq!(chain.counts().chain_free + chain.counts().chain_in_place, 0);
    // Two readers of `t` with the atomic stage between them cannot be brought together: it writes `t` at any place.
    let through = diagnose(&[free("s1", &["t"], "y"), atomic(), free("s3", &["t"], "z")]);
    let blocked = through
        .findings
        .iter()
        .find(|finding| finding.first == "s1" && finding.second == "s3")
        .unwrap();
    assert!(matches!(
        &blocked.outcome,
        Outcome::Blocked(Block::Reorder { by, hazard: Hazard::Raw, handle }) if by == "s2" && handle == "t"
    ));
    // Between two readers of one input that shares none of its targets it does not.
    let siblings = diagnose(&[free("s1", &["x"], "y"), atomic(), free("s3", &["x"], "z")]);
    let legal = siblings
        .findings
        .iter()
        .find(|finding| finding.first == "s1" && finding.second == "s3")
        .unwrap();
    assert_eq!(
        legal.outcome,
        Outcome::Reorder {
            tag: Tag::All,
            across: vec!["s2".to_owned()]
        }
    );
}

#[test]
fn a_non_member_still_blocks_a_reorder_through_what_it_touches() {
    let counted = stage("s2", Form::Counted, &[("x", NONE, OWN)]);
    let stages = [free("s1", &["x"], "y"), counted, free("s3", &["x"], "z")];
    let report = diagnose(&stages);
    let reorder = report
        .findings
        .iter()
        .find(|finding| finding.first == "s1" && finding.second == "s3")
        .unwrap();
    assert!(matches!(
        &reorder.outcome,
        Outcome::Blocked(Block::Reorder { by, hazard: Hazard::Raw, handle }) if by == "s2" && handle == "x"
    ));
}

#[test]
fn equal_numbers_under_two_names_are_two_extents() {
    let first = free("s1", &["x"], "y");
    let mut second = free("s2", &["x"], "z");
    second.extent = known("m");
    let report = diagnose(&[first, second]);
    assert_eq!(
        only(&report).outcome,
        Outcome::Blocked(Block::Shape("extent"))
    );
}

#[test]
fn an_unknown_extent_alone_is_counted_under_its_own_name() {
    let first = free("s1", &["x"], "y");
    let mut second = free("s2", &["x"], "z");
    second.extent = Extent::Unknown;
    let report = diagnose(&[first, second]);
    assert_eq!(
        only(&report).outcome,
        Outcome::Blocked(Block::UnknownExtent)
    );
    let counts = report.counts();
    assert_eq!((counts.unknown_extent, counts.blocked), (1, 0));
    // Two unknown extents are not equal either.
    let mut first = free("s1", &["x"], "y");
    first.extent = Extent::Unknown;
    let mut second = free("s2", &["x"], "z");
    second.extent = Extent::Unknown;
    assert_eq!(
        only(&diagnose(&[first, second])).outcome,
        Outcome::Blocked(Block::UnknownExtent)
    );
}

#[test]
fn a_different_rank_or_workgroup_size_is_a_different_launch_shape() {
    let first = free("s1", &["x"], "y");
    let mut two_d = free("s2", &["x"], "z");
    two_d.rank = 2;
    assert_eq!(
        only(&diagnose(&[first.clone(), two_d])).outcome,
        Outcome::Blocked(Block::Shape("rank"))
    );
    let mut sized = free("s2", &["x"], "z");
    sized.workgroup = Some("workgroup_size(64)".to_owned());
    assert_eq!(
        only(&diagnose(&[first.clone(), sized.clone()])).outcome,
        Outcome::Blocked(Block::Shape("workgroup size"))
    );
    // Equal option tokens are equal, and an absent option equals an absent option.
    let mut also = first.clone();
    also.workgroup = sized.workgroup.clone();
    also.name = "s0".to_owned();
    assert!(matches!(
        only(&diagnose(&[also, sized])).outcome,
        Outcome::Siblings { .. }
    ));
}

#[test]
fn more_than_eight_buffers_in_a_pair_are_too_many_and_eight_are_not() {
    let first = free("s1", &["a", "b", "c", "d", "e"], "y");
    let second = free("s2", &["a", "f", "g"], "z");
    // a b c d e y f g z
    let report = diagnose(&[first.clone(), second]);
    assert_eq!(only(&report).outcome, Outcome::Blocked(Block::Buffers(9)));
    let fits = free("s2", &["a", "f"], "z");
    let report = diagnose(&[first, fits]);
    assert_eq!(only(&report).outcome, Outcome::Siblings { tag: Tag::Some });
}

#[test]
fn the_same_handle_name_declared_twice_is_two_handles() {
    // `let x = ..` twice: ids 1 and 2 with one name. The stages read different buffers.
    let mut first = Stage::new("s1", Form::Free, 1, known("n"), None);
    first.touch(1, "x", Access::read(OWN));
    first.touch(10, "y", Access::write(OWN));
    let mut second = Stage::new("s2", Form::Free, 1, known("n"), None);
    second.touch(2, "x", Access::read(OWN));
    second.touch(11, "z", Access::write(OWN));
    let report = diagnose(&[first, second]);
    assert_eq!(only(&report).outcome, Outcome::SiblingsNoInput);
}

#[test]
fn a_stage_absorbs_the_facts_of_its_body_by_the_handles_the_block_declares() {
    let found = facts("|i| -> f32 { a[i] * b[i] * k }", &["a", "b"], &[]);
    let mut built = Stage::new("s", Form::Free, 1, known("n"), None);
    built.absorb(&found, &|name| (name == "a").then_some(7));
    assert_eq!(
        built.touches,
        [Touch {
            handle: 7,
            name: "a".to_owned(),
            access: READ_OWN
        }]
    );
    let mut atomic = Stage::new("s", Form::Free, 1, known("n"), None);
    atomic.absorb(
        &facts("|i| { atomic_add(&mut t[i], 1u32); }", &["t"], &["t"]),
        &|_| None,
    );
    assert!(atomic.atomic);
}

#[test]
fn the_join_of_two_reaches_is_the_more_conservative_per_direction() {
    for (a, b, joined) in [
        (NONE, NONE, NONE),
        (NONE, OWN, OWN),
        (OWN, NONE, OWN),
        (OWN, ANY, ANY),
        (ANY, NONE, ANY),
        (OWN, OWN, OWN),
    ] {
        assert_eq!(a.join(b), joined);
        assert_eq!(b.join(a), joined);
    }
    assert_eq!(
        Access {
            read: OWN,
            write: NONE
        }
        .join(Access {
            read: NONE,
            write: ANY
        }),
        Access {
            read: OWN,
            write: ANY
        }
    );
}

// ---- the text and the report file ----

/// The batch of the report fixture: a chain, a reorder over the chain's second stage, a note and a counted stage.
fn frames() -> Vec<Stage> {
    vec![
        free("a", &["r"], "p"),
        free("b", &["p"], "q"),
        free("c", &["r"], "s"),
        stage("d", Form::Counted, &[("s", ANY, NONE), ("e", NONE, OWN)]),
    ]
}

const FRAMES_TEXT: [&str; 5] = [
    "batch \"frames\" (4 stages)",
    "  chain     a -> b                       free + free",
    "  reorder   a + c                        all inputs shared; needs reorder across b; shared reads: r",
    "  note      b + c                        siblings with no shared input, never a candidate",
    "  blocked   c + d                        `d` is a counted stage",
];

#[test]
fn the_text_of_a_batch_is_pinned() {
    let report = diagnose(&frames());
    assert_eq!(report.render("frames"), FRAMES_TEXT);
    let one = diagnose(&[free("a", &["x"], "y")]);
    assert_eq!(one.render("solo"), ["batch \"solo\" (1 stage)"]);
}

#[test]
fn the_counts_of_the_fixture_batch_are_the_sum_of_its_lines() {
    let counts = diagnose(&frames()).counts();
    assert_eq!(
        counts,
        Counts {
            chain_free: 1,
            reorder_all: 1,
            siblings_no_input: 1,
            blocked: 1,
            ..Counts::default()
        }
    );
    assert_eq!(counts.values().iter().sum::<usize>(), 4);
    assert_eq!(Counts::NAMES.len(), counts.values().len());
}

#[test]
fn the_report_file_is_the_fixture_that_cargo_gust_reads() {
    let json = diagnose(&frames()).to_json("frames");
    let fixture = include_str!("../tests/golden/frames.fusion.json");
    assert_eq!(json, fixture.replace("\r\n", "\n"));
}

#[test]
fn json_strings_escape_quotes_backslashes_and_control_characters_only() {
    let mut text = String::new();
    push_json_string(&mut text, "a\"b\\c\nd\te\u{1}f é");
    assert_eq!(text, "\"a\\\"b\\\\c\\nd\\te\\u0001f é\"");
}

// ---- the spellings of one body: equal text, equal facts ----

struct Scratch(std::path::PathBuf);

impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "gust fusion {} {}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// The Slang of the one kernel a `gpu_task!` call exports, or `None` when the call is an error.
fn slang_of(input: &str) -> Option<String> {
    let (_, mut bodies) = export_of(input)?;
    assert_eq!(bodies.len(), 1, "{bodies:?}");
    bodies.pop().map(|(slang, _)| slang)
}

/// The expansion of a `gpu_task!` call and, of the kernels it exports, the `(Slang, record)` of each body that is not a
/// split; `None` when the call is an error.
fn export_of(input: &str) -> Option<(String, Vec<(String, String)>)> {
    let scratch = Scratch::new();
    let environment = Environment {
        manifest_dir: None,
        export_dir: Some(scratch.0.clone()),
        package: Some("demo".to_owned()),
        reported_file: Some("src/demo.rs".to_owned()),
    };
    let tokens: TokenStream = input.parse().unwrap();
    let expansion = crate::task::gpu_task_in(tokens, &environment, Profile::Other, 1).to_string();
    if expansion.starts_with("{ :: core :: compile_error") {
        return None;
    }
    let mut bodies = Vec::new();
    for entry in fs::read_dir(scratch.0.join("demo")).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        if let Some(key) = name.strip_suffix(".slang") {
            let record =
                fs::read_to_string(scratch.0.join("demo").join(format!("{key}.kernel.json")))
                    .unwrap();
            if !record.contains("\"split_of\"") {
                bodies.push((
                    fs::read_to_string(&path).unwrap().replace("\r\n", "\n"),
                    record,
                ));
            }
        }
    }
    Some((expansion, bodies))
}

/// A stage of a batch, as the batch macro hands it to `gpu_task!`.
fn stage_call(label: &str, rest: &str) -> String {
    format!("batch(b, \"{label}\"); {rest}")
}

#[test]
fn a_stage_of_a_batch_exports_a_schema_6_record_with_the_reach_of_each_buffer() {
    let (_, bodies) = export_of(&stage_call(
        "s",
        "n, [a: Stage<f32>, c: Stage<f32>], |i| -> f32 { a[i] + c[0] }",
    ))
    .expect("a stage is a kernel");
    assert_eq!(bodies.len(), 1);
    let record = &bodies[0].1;
    assert!(record.contains("\"schema\": 6"), "{record}");
    // `a` is read at the own index, `c` at a computed one, and the result is written at the own index.
    for expected in [
        "\"reach\": {\n        \"read\": \"own\",\n        \"write\": \"none\"\n      }",
        "\"reach\": {\n        \"read\": \"any\",\n        \"write\": \"none\"\n      }",
        "\"reach\": {\n        \"read\": \"none\",\n        \"write\": \"own\"\n      }",
    ] {
        assert!(record.contains(expected), "missing {expected} in\n{record}");
    }
    assert_eq!(record.matches("\"reach\"").count(), 3, "{record}");
}

#[test]
fn a_plain_task_keeps_its_record_and_has_no_reach() {
    let (_, bodies) = export_of("n, [a: &[f32]], |i| -> f32 { a[i] }").unwrap();
    let record = &bodies[0].1;
    assert!(!record.contains("reach") && !record.contains("\"schema\": 6"));
}

#[test]
fn the_carrier_is_in_no_expansion_no_slang_no_record_and_no_key() {
    let body = "n, [a: Stage<f32>], |i| -> f32 { a[i] * 2.0 }";
    let (expansion, bodies) = export_of(&stage_call("first", body)).unwrap();
    assert!(
        !expansion.contains("__gust_reach"),
        "the carrier stayed on the kept kernel"
    );
    let (slang, record) = &bodies[0];
    assert!(!slang.contains("__gust_reach") && !record.contains("__gust_reach"));
    // The label and the facts are not in the key: the same stage under another label is the same kernel.
    let (_, again) = export_of(&stage_call("second", body)).unwrap();
    assert_eq!(&again[0].0, slang);
    assert_eq!(&again[0].1, record);
}

#[test]
fn a_scatter_stage_writes_its_targets_anywhere_and_an_atomic_stage_does_too() {
    let scatter = export_of(&stage_call(
        "s",
        "n, scatter(&mut t), [t: &mut Stage<u32>, a: Stage<u32>], |i| { t[a[i]] = 1u32; }",
    ));
    let atomic = export_of(&stage_call(
        "s",
        "n, atomic(&mut t), [t: &mut Stage<u32>, a: Stage<u32>], |i| { atomic_add(&mut t[a[i]], 1u32); }",
    ));
    for (name, read, exported) in [("scatter", "none", scatter), ("atomic", "any", atomic)] {
        let (_, bodies) = exported.unwrap_or_else(|| panic!("the {name} stage is refused"));
        let record = &bodies[0].1;
        // The target is written at `any` (an atomic one is read at `any` as well: it accumulates); `a` is read at the
        // own index.
        assert!(
            record.contains(&format!(
                "\"read\": \"{read}\",\n        \"write\": \"any\""
            )),
            "{name}: {record}"
        );
        assert!(
            record.contains("\"read\": \"own\",\n        \"write\": \"none\""),
            "{name}: {record}"
        );
    }
}

#[test]
fn the_spellings_of_the_own_index_give_one_text_and_one_fact() {
    let call = |body: &str| format!("n, [a: &[f32]], |i| -> f32 {{ {body} }}");
    let direct = slang_of(&call("a[i]")).expect("`a[i]` is a kernel");
    for body in ["a[(i)]", "a[((i))]"] {
        let found = facts(&format!("|i| -> f32 {{ {body} }}"), &["a"], &[]);
        assert_eq!(access(&found, "a"), READ_OWN, "{body}");
        // The parentheses reach the Slang: the text, and so the key, is another one. Two spellings with one fact
        // are two kernels, never one record with two facts.
        let text = slang_of(&call(body)).unwrap_or_else(|| panic!("`{body}` is refused"));
        assert_ne!(text, direct, "`{body}` lowers to the text of `a[i]`");
    }
    // `a[{ i }]` has the same fact; the macro refuses it, so there is no text for it to share.
    let found = facts("|i| -> f32 { a[{ i }] }", &["a"], &[]);
    assert_eq!(access(&found, "a"), READ_OWN);
    assert_eq!(slang_of(&call("a[{ i }]")), None);
}

#[test]
fn an_alias_of_a_buffer_is_any_whatever_the_text_it_lowers_to() {
    let aliased = "n, [a: &[f32]], |i| -> f32 { let d = a; d[i] }";
    let direct = "n, [a: &[f32]], |i| -> f32 { a[i] }";
    let found = facts("|i| -> f32 { let d = a; d[i] }", &["a"], &[]);
    assert_eq!(access(&found, "a"), READ_ANY);
    // The alias is a kernel, and its text is another one than the direct text (`var d = a; .. d[i]`), so the two
    // facts never meet under one key.
    let (aliased, direct) = (slang_of(aliased).unwrap(), slang_of(direct).unwrap());
    assert!(aliased.contains("var d = a;") && !direct.contains("var d"));
}

#[test]
fn the_reach_names_are_the_vocabulary_of_the_record() {
    assert_eq!([NONE, OWN, ANY].map(Reach::name), ["none", "own", "any"]);
}

// ---- the facts of a stage, from its form and its list ----

fn stage_use<'a>(
    views: &'a [syn::Ident],
    target: Option<&'a syn::Ident>,
    scatter: &'a [syn::Ident],
    atomic: bool,
    count: Option<&'a syn::Ident>,
) -> StageUse<'a> {
    StageUse {
        views,
        target,
        scatter,
        atomic,
        deferred: false,
        count,
    }
}

#[test]
fn the_form_of_a_stage_is_read_from_its_clauses() {
    let (t, n) = (idents(&["t"]), idents(&["n"]));
    let none: &[syn::Ident] = &[];
    assert_eq!(stage_use(none, None, none, false, None).form(), Form::Free);
    assert_eq!(
        stage_use(none, Some(&t[0]), none, false, None).form(),
        Form::InPlace
    );
    assert_eq!(
        stage_use(none, None, none, false, Some(&n[0])).form(),
        Form::Counted
    );
    assert_eq!(stage_use(none, None, &t, false, None).form(), Form::Scatter);
    assert_eq!(stage_use(none, None, &t, true, None).form(), Form::Atomic);
}

#[test]
fn a_stage_raises_its_targets_and_its_count_to_what_its_form_does() {
    let views = idents(&["a", "t", "n"]);
    let body = closure("|i| { let _ = a[i]; }");
    // An in-place target is written at the own index even when the body never names it.
    let found = stage_facts(&body, &stage_use(&views, Some(&views[1]), &[], false, None));
    assert_eq!(access(&found, "t"), WRITE_OWN);
    // A scatter or an atomic target is written anywhere, and the other buffers stay what the body does.
    let target = idents(&["t"]);
    for atomic in [false, true] {
        let found = stage_facts(&body, &stage_use(&views, None, &target, atomic, None));
        assert_eq!(access(&found, "t").write, Reach::Any);
        assert_eq!(access(&found, "a"), READ_OWN);
    }
    // A counted stage reads its count anywhere, whether the body names it or not.
    let found = stage_facts(&body, &stage_use(&views, None, &[], false, Some(&views[2])));
    assert_eq!(access(&found, "n"), READ_ANY);
    // The facts are sorted by name.
    let names: Vec<&str> = found
        .accesses
        .iter()
        .map(|(name, _)| name.as_str())
        .collect();
    let mut sorted = names.clone();
    sorted.sort_unstable();
    assert_eq!(names, sorted);
}

#[test]
fn the_carrier_attribute_round_trips_and_is_found_among_other_docs() {
    let entries = vec![
        ("a".to_owned(), READ_OWN),
        ("t".to_owned(), WRITE_OWN),
        ("u".to_owned(), BOTH_OWN),
        ("w".to_owned(), READ_ANY),
    ];
    let marker = reach_marker(&entries);
    let attributes: Vec<syn::Attribute> = vec![
        syn::parse_quote!(#[doc = "some other doc"]),
        syn::parse_quote!(#[doc = #marker]),
        syn::parse_quote!(#[inline]),
    ];
    assert!(!is_reach_marker(&attributes[0]));
    assert!(is_reach_marker(&attributes[1]));
    assert!(!is_reach_marker(&attributes[2]));
    assert_eq!(reach_of(&attributes), Some(entries));
    // No carrier is none, and a carrier that does not read is none as well.
    assert_eq!(reach_of(&attributes[..1]), None);
    let broken: Vec<syn::Attribute> = vec![syn::parse_quote!(#[doc = "__gust_reach:a=read/write"])];
    assert_eq!(reach_of(&broken), None);
}

#[test]
fn an_unknown_extent_is_counted_only_for_a_pair_that_nothing_else_blocks() {
    // A hazard at an index that is not the own one comes first.
    let mut second = stage("s2", Form::Free, &[("y", ANY, NONE), ("z", NONE, OWN)]);
    second.extent = Extent::Unknown;
    let report = diagnose(&[free("s1", &["x"], "y"), second]);
    assert!(matches!(
        &only(&report).outcome,
        Outcome::Blocked(Block::Hazard { .. })
    ));
    assert_eq!(report.counts().unknown_extent, 0);
    // So does the cap on the buffers.
    let names = ["a", "b", "c", "d", "e", "f", "g", "h", "y"];
    let mut wide = free("s2", &names, "z");
    wide.extent = Extent::Unknown;
    let report = diagnose(&[free("s1", &["x"], "y"), wide]);
    assert!(matches!(
        &only(&report).outcome,
        Outcome::Blocked(Block::Buffers(_))
    ));
    // A pair with nothing else against it is the one counted.
    let mut clean = free("s2", &["y"], "z");
    clean.extent = Extent::Unknown;
    let report = diagnose(&[free("s1", &["x"], "y"), clean]);
    assert_eq!(report.counts().unknown_extent, 1);
}

#[test]
fn a_decision_line_says_when_a_chain_does_not_store_its_first_result() {
    let line = |chain: bool, elided: bool, refusal: Option<&str>| {
        Decision {
            first: "p".to_owned(),
            second: "q".to_owned(),
            refusal: refusal.map(str::to_owned),
            auto: false,
            chain,
            elided,
        }
        .line()
    };
    assert_eq!(
        line(true, true, None),
        "  fused chain: p->q, first result not stored"
    );
    // A kept chain, a refused one and a sibling pair keep the lines they had.
    assert_eq!(line(true, false, None), "  fused chain: p->q");
    assert_eq!(
        line(true, false, Some("binding cap")),
        "  not fused: binding cap (p->q)"
    );
    assert_eq!(line(false, false, None), "  fused: p+q");
}
