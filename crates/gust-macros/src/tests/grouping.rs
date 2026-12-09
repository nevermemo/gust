//! The grouping of fused pairs in `gpu_batch!` (pf.sib M, slice 2): which directly consecutive stages become one `let (a,
//! b) = gpu_task!(..)` of the hidden fused clause, in which order, and the reason line of each pair that is offered and
//! not fused; `fuse(on)` and `fuse(off)`, the default being off; and the kill check, that no pair the rule does not admit is ever grouped.

use proc_macro2::TokenStream;

use crate::{
    batch::{BatchRead, read_batch},
    expand::{Environment, Profile},
    task::{check_fused, gpu_task_in},
};

/// The block `|b| { body }` read as the macro reads it, with the block options `options` (each ending with `;`).
fn read_with(body: &str, options: &str, enums: Vec<syn::Item>) -> Result<BatchRead, String> {
    let tokens: TokenStream = format!("\"t\", on(&device); {options} |b| {{ {body} }}")
        .parse()
        .expect("tokens");
    read_batch(tokens, enums)
}

fn read(body: &str) -> BatchRead {
    read_with(body, "fuse(on);", Vec::new()).unwrap_or_else(|error| panic!("{body}: {error}"))
}

/// What the build block of an expansion holds: for each `let <pattern> = gpu_task!(..)`, the pattern as `a` or `a+c` and
/// the macro's tokens as text.
fn stages(read: &BatchRead) -> Vec<(String, String)> {
    let call: syn::ExprCall =
        crate::diagnostics::testing::parse2(read.expansion.clone()).expect("a call of `build`");
    let Some(syn::Expr::Closure(closure)) = call.args.last() else {
        panic!("the last argument of `build` is the block");
    };
    let syn::Expr::Block(block) = &*closure.body else {
        panic!("the block's body is a block");
    };
    block
        .block
        .stmts
        .iter()
        .filter_map(|statement| {
            let syn::Stmt::Local(local) = statement else {
                return None;
            };
            let syn::Expr::Macro(mac) = &*local.init.as_ref()?.expr else {
                return None;
            };
            let name = match &local.pat {
                syn::Pat::Ident(pat) => pat.ident.to_string(),
                syn::Pat::Type(typed) => match &*typed.pat {
                    syn::Pat::Ident(pat) => pat.ident.to_string(),
                    other => panic!("the name of a typed stage: {other:?}"),
                },
                syn::Pat::Tuple(tuple) => tuple
                    .elems
                    .iter()
                    .map(|element| match element {
                        syn::Pat::Ident(pat) => pat.ident.to_string(),
                        syn::Pat::Wild(_) => "_".to_owned(),
                        other => panic!("a name in a fused pattern: {other:?}"),
                    })
                    .collect::<Vec<_>>()
                    .join("+"),
                other => panic!("the pattern of a stage: {other:?}"),
            };
            Some((name, mac.mac.tokens.to_string()))
        })
        .collect()
}

/// The names of the `let`s that hold stages, in order: a fused pair is `a+c`.
fn lets(read: &BatchRead) -> Vec<String> {
    stages(read).into_iter().map(|(name, _)| name).collect()
}

/// The report lines of the grouping.
fn lines(read: &BatchRead) -> Vec<String> {
    read.decisions
        .iter()
        .map(|decision| decision.line())
        .collect()
}

/// A free stage over the extent `N` that reads `src` at its own index.
fn stage(name: &str) -> String {
    format!("let {name} = gpu_task!(N, |i| -> u32 {{ src[i] + 1u32 }});")
}

const SRC: &str = "let src = b.input::<u32>(N);";

#[test]
fn two_siblings_over_the_same_inputs_become_one_fused_stage_of_the_hidden_clause() {
    let read = read(&format!("{SRC} {} {}", stage("a"), stage("c")));
    assert_eq!(lets(&read), ["a+c"]);
    assert_eq!(lines(&read), ["  fused: a+c"]);
    let (_, tokens) = &stages(&read)[0];
    assert!(
        tokens.starts_with("batch (b , \"a\") ; fused (\"c\") ;"),
        "{tokens}"
    );
    // Both members are written out, each with its own shape and closure.
    assert_eq!(tokens.matches("| i | -> u32").count(), 2, "{tokens}");
    // The pair is exactly what the kernel's own check calls one kernel: its buffers are the input and two outputs.
    assert_eq!(
        check_fused(tokens.parse().expect("tokens"), &Environment::default()),
        Ok(3)
    );
}

#[test]
fn a_read_inside_a_gpu_assert_or_a_gpu_log_counts_for_the_fusion_like_a_read_in_a_statement() {
    // m15.dbg1s (ruling Q19, Q4 item 3): the fusion scan reads the arguments of an assert or a log. An own-index read
    // there leaves the pair fused; a shifted read of the shared input there stops the fusion with the same reason as a
    // shifted read in a plain statement, in all three wraps and with the switch on or off.
    for switch in [false, true] {
        let _forced = crate::slang::debug::force_switch(switch);
        for (form, own, shifted) in [
            (
                "a statement",
                "let _t = src[i];",
                "let _t = src[(i + 1u32) % 4u32];",
            ),
            (
                "a gpu_assert!",
                "gpu_assert!(src[i] < 100u32);",
                "gpu_assert!(src[(i + 1u32) % 4u32] < 100u32);",
            ),
            (
                "a gpu_log!",
                "gpu_log!(\"{u}\", src[i]);",
                "gpu_log!(\"{u}\", src[(i + 1u32) % 4u32]);",
            ),
        ] {
            let second = |statement: &str| {
                format!("let c = gpu_task!(N, |i| -> u32 {{ {statement} src[i] + 1u32 }});")
            };
            let fused = read(&format!("{SRC} {} {}", stage("a"), second(own)));
            assert_eq!(lets(&fused), ["a+c"], "switch {switch}, {form}");
            assert_eq!(lines(&fused), ["  fused: a+c"], "switch {switch}, {form}");
            let line = refused(
                &format!("{SRC} {} {}", stage("a"), second(shifted)),
                Vec::new(),
            );
            assert_eq!(
                line, "  not fused: a shared input is read at another index (a+c)",
                "switch {switch}, {form}"
            );
        }
    }
}

#[test]
fn a_run_is_grouped_left_to_right_in_pairs_that_do_not_overlap() {
    let four = read(&format!(
        "{SRC} {} {} {} {}",
        stage("a"),
        stage("b"),
        stage("c"),
        stage("d")
    ));
    assert_eq!(lets(&four), ["a+b", "c+d"]);
    assert_eq!(lines(&four), ["  fused: a+b", "  fused: c+d"]);
    // A run of three: the third has no partner and stays a stage of its own.
    let three = read(&format!(
        "{SRC} {} {} {}",
        stage("a"),
        stage("b"),
        stage("c")
    ));
    assert_eq!(lets(&three), ["a+b", "c"]);
    assert_eq!(lines(&three), ["  fused: a+b"]);
    // Five: two pairs and one left over.
    let five = read(&format!(
        "{SRC} {} {} {} {} {}",
        stage("a"),
        stage("b"),
        stage("c"),
        stage("d"),
        stage("e")
    ));
    assert_eq!(lets(&five), ["a+b", "c+d", "e"]);
}

#[test]
fn a_run_ends_at_any_statement_that_is_not_a_plain_stage_let() {
    // A statement between the two, and the other forms of a `let`, each break the run: nothing is grouped and nothing is said.
    for (between, why) in [
        ("let k = 3u32;", "a plain `let` between"),
        ("b.next_name(\"x\");", "a call between"),
    ] {
        let read = read(&format!("{SRC} {} {between} {}", stage("a"), stage("c")));
        assert_eq!(lets(&read), ["a", "c"], "{why}");
        assert!(read.decisions.is_empty(), "{why}");
    }
    for (name, first) in [
        (
            "an attribute",
            "#[allow(unused)] let a = gpu_task!(N, |i| -> u32 { src[i] + 1u32 });",
        ),
        (
            "a type",
            "let a: Stage<u32> = gpu_task!(N, |i| -> u32 { src[i] + 1u32 });",
        ),
        (
            "a mutable name",
            "let mut a = gpu_task!(N, |i| -> u32 { src[i] + 1u32 });",
        ),
    ] {
        let read = read(&format!("{SRC} {first} {}", stage("c")));
        assert_eq!(lets(&read), ["a", "c"], "{name}");
        assert!(read.decisions.is_empty(), "{name}");
    }
    // A stage under a block, or an `if`, is not a statement of the build block.
    let read = read(&format!(
        "{SRC} {{ {} }} {} {}",
        stage("a"),
        stage("c"),
        stage("d")
    ));
    assert_eq!(lets(&read), ["c+d"]);
}

#[test]
fn a_stage_that_is_not_a_free_one_dimensional_stage_is_never_a_member() {
    for (name, first, second) in [
        (
            "an in-place stage",
            "gpu_task!(&mut dst, |i| { dst[i] = src[i] + 1u32; });",
            "let c = gpu_task!(N, |i| -> u32 { src[i] + 1u32 });",
        ),
        (
            "a counted stage",
            "let a = gpu_task!(count(n); N, |i| -> u32 { src[i] + 1u32 });",
            "let c = gpu_task!(N, |i| -> u32 { src[i] + 1u32 });",
        ),
        (
            "a two-dimensional stage",
            "let a = gpu_task!((N, N), |x, y| -> u32 { src[x] + 1u32 });",
            "let c = gpu_task!(N, |i| -> u32 { src[i] + 1u32 });",
        ),
    ] {
        let read = read(&format!(
            "{SRC} let dst = b.input::<u32>(N); let n = b.input::<u32>(1u32); {first} {second}"
        ));
        assert!(
            lets(&read).iter().all(|name| !name.contains('+')),
            "{name}: {:?}",
            lets(&read)
        );
        assert!(read.decisions.is_empty(), "{name}: {:?}", lines(&read));
    }
}

/// The reason line of the one pair a block offers, and that nothing was grouped.
fn refused(body: &str, enums: Vec<syn::Item>) -> String {
    let read =
        read_with(body, "fuse(on);", enums).unwrap_or_else(|error| panic!("{body}: {error}"));
    let lines = lines(&read);
    assert_eq!(lines.len(), 1, "{body}: {lines:?}");
    assert!(
        !read.expansion.to_string().contains("fused ("),
        "{body}: {}",
        read.expansion
    );
    lines.into_iter().next().unwrap()
}

#[test]
fn a_pair_that_reads_a_shared_input_at_another_index_stays_two_stages_and_says_so() {
    let line = refused(
        &format!(
            "{SRC} {} let c = gpu_task!(N, |i| -> u32 {{ src[(i + 1u32) % 4u32] + 1u32 }});",
            stage("a")
        ),
        Vec::new(),
    );
    assert_eq!(
        line,
        "  not fused: a shared input is read at another index (a+c)"
    );
}

#[test]
fn a_pair_over_the_binding_cap_stays_two_stages_and_says_so() {
    // The members read `k` inputs at their own index each, and write one result each: `k + 2` buffers in the fused kernel.
    let pair = |k: usize| {
        let inputs: String = (0..k)
            .map(|n| format!("let s{n} = b.input::<u32>(N);"))
            .collect();
        let sum = |tail: &str| {
            (0..k)
                .map(|n| format!("s{n}[i]"))
                .collect::<Vec<_>>()
                .join(" + ")
                + tail
        };
        format!(
            "{inputs} let a = gpu_task!(N, |i| -> u32 {{ {} }}); let c = gpu_task!(N, |i| -> u32 {{ {} }});",
            sum(""),
            sum(" + 1u32"),
        )
    };
    // Six inputs and two outputs are eight storage buffers: the cap itself still fuses.
    let at_the_cap = read(&pair(6));
    assert_eq!(lets(&at_the_cap), ["a+c"]);
    let (_, tokens) = &stages(&at_the_cap)[0];
    assert_eq!(
        check_fused(tokens.parse().expect("tokens"), &Environment::default()),
        Ok(8)
    );
    // Seven and two are nine.
    assert_eq!(
        refused(&pair(7), Vec::new()),
        "  not fused: binding cap (a+c)"
    );
}

#[test]
fn the_buffers_the_analysis_counts_are_the_storage_bindings_of_the_fused_kernel() {
    // The count the analysis makes of the union of two stages (`fusion::buffers_of`: the handles each touches, its own
    // result included) is the number of storage bindings the fused kernel declares, whatever number of inputs.
    for k in 1..=6 {
        let inputs: String = (0..k)
            .map(|n| format!("let s{n} = b.input::<u32>(N);"))
            .collect();
        let sum = (0..k)
            .map(|n| format!("s{n}[i]"))
            .collect::<Vec<_>>()
            .join(" + ");
        let read = read(&format!(
            "{inputs} let a = gpu_task!(N, |i| -> u32 {{ {sum} }}); let c = gpu_task!(N, |i| -> u32 {{ {sum} + 2u32 }});"
        ));
        assert_eq!(lets(&read), ["a+c"], "{k} inputs");
        let (_, tokens) = &stages(&read)[0];
        let kernel = check_fused(tokens.parse().expect("tokens"), &Environment::default());
        let analysis = crate::fusion::buffers_of(&read.summaries[0], &read.summaries[1]);
        assert_eq!(kernel, Ok(analysis), "{k} inputs");
        assert_eq!(analysis, k + 2);
    }
}

#[test]
fn a_scalar_of_one_name_and_two_types_stays_two_stages_and_says_so() {
    let line = refused(
        &format!(
            "{SRC} let a = gpu_task!(N, [k: u32], |i| -> u32 {{ src[i] + k }});
             let c = gpu_task!(N, [k: f32], |i| -> u32 {{ src[i] + (k as u32) }});"
        ),
        Vec::new(),
    );
    assert_eq!(
        line,
        "  not fused: `k` is bound with two different types in the two stages of a fused kernel (a+c)"
    );
}

#[test]
fn a_pair_with_an_enum_parameter_stays_two_stages_and_says_so() {
    let mode: syn::Item = crate::diagnostics::testing::parse_str(
        "#[repr(u32)] enum Mode { Square = 5u32, Linear = 0u32 }",
    )
    .expect("an enum");
    let line = refused(
        &format!(
            "let mode = b.param::<Mode>(Mode::Linear); {SRC}
             let a = gpu_task!(N, |i| -> u32 {{
                 let v: u32 = match mode.get() {{ Mode::Linear => src[i], Mode::Square => src[i] * 2u32 }};
                 v
             }});
             let c = gpu_task!(N, |i| -> u32 {{
                 let v: u32 = match mode.get() {{ Mode::Linear => src[i] + 1u32, Mode::Square => src[i] }};
                 v
             }});"
        ),
        vec![mode],
    );
    assert_eq!(
        line,
        "  not fused: a stage with an enum parameter or element is not fused (a+c)"
    );
}

#[test]
fn a_pair_with_an_enum_element_stays_two_stages_and_says_so() {
    let kind: syn::Item = crate::diagnostics::testing::parse_str(
        "#[repr(u32)] enum Kind { Zero = 0u32, One = 1u32, Two = 2u32 }",
    )
    .expect("an enum");
    let line = refused(
        "let ks = b.input::<Kind>(N);
         let a = gpu_task!(N, |i| -> u32 { match ks[i] { Kind::Zero => 0u32, Kind::One => 1u32, Kind::Two => 2u32 } });
         let c = gpu_task!(N, |i| -> u32 { match ks[i] { Kind::Zero => 0u32, Kind::One => 3u32, Kind::Two => 4u32 } });",
        vec![kind],
    );
    assert_eq!(
        line,
        "  not fused: a stage with an enum parameter or element is not fused (a+c)"
    );
}

#[test]
fn a_pair_with_another_workgroup_size_or_another_spelling_of_the_extent_stays_two_stages_and_says_so()
 {
    // Another workgroup size: the analysis blocks the pair for its launch shape, and the grouping says so too.
    let line = refused(
        &format!(
            "{SRC} let a = gpu_task!(workgroup_size(64); N, |i| -> u32 {{ src[i] + 1u32 }});
             let c = gpu_task!(workgroup_size(128); N, |i| -> u32 {{ src[i] + 2u32 }});"
        ),
        Vec::new(),
    );
    assert_eq!(line, "  not fused: different workgroup size (a+c)");
    // One extent written two ways (`&size` and `size`: the analysis takes both for the parameter's own extent), which the
    // fused kernel's one shape cannot take.
    let line = refused(
        "let size = b.param::<u32>(N); let src = b.input::<u32>(&size);
         let a = gpu_task!(&size, |i| -> u32 { src[i] + 1u32 });
         let c = gpu_task!(size, |i| -> u32 { src[i] + 2u32 });",
        Vec::new(),
    );
    assert_eq!(
        line,
        "  not fused: the two stages of a fused kernel must have one shape (a+c)"
    );
}

#[test]
fn two_stages_of_one_name_stay_two_stages_and_say_so() {
    let line = refused(&format!("{SRC} {} {}", stage("a"), stage("a")), Vec::new());
    assert_eq!(line, "  not fused: the two stages have one name (a+a)");
}

#[test]
fn a_block_without_fuse_on_runs_every_stage_as_written() {
    // The default is off (proxy ruling 5): a block that does not say `fuse(on);` is not grouped, and says nothing.
    let body = format!("{SRC} {} {}", stage("a"), stage("c"));
    let on = read(&body);
    assert_eq!(lets(&on), ["a+c"]);
    for options in [
        "",
        "in_flight(2);",
        "fuse(off);",
        "in_flight(2); fuse(off);",
    ] {
        let off = read_with(&body, options, Vec::new()).expect("a block");
        assert_eq!(lets(&off), ["a", "c"], "{options}");
        assert!(off.decisions.is_empty(), "{options}");
    }
    // The option is the form of `on(..)` and `in_flight(..)`, in any place among them.
    let on = read_with(&body, "fuse(on); in_flight(2);", Vec::new()).expect("a block");
    assert_eq!(lets(&on), ["a+c"]);
    let off = read_with(&body, "in_flight(2); fuse(off);", Vec::new()).expect("a block");
    assert_eq!(lets(&off), ["a", "c"]);
    // Its stages are the same stages as the unfused expansion's, with no fused clause in either.
    assert!(
        stages(&off)
            .iter()
            .all(|(_, tokens)| !tokens.contains("fused (")),
        "{:?}",
        stages(&off)
    );
}

#[test]
fn fuse_takes_on_or_off_and_nothing_else_and_is_given_once() {
    let body = format!("{SRC} {} {}", stage("a"), stage("c"));
    for (options, message) in [
        ("fuse();", "`fuse(..)` takes `on`, `off` or `auto`"),
        ("fuse(maybe);", "`fuse(..)` takes `on`, `off` or `auto`"),
        ("fuse(off, on);", "`fuse(..)` takes `on`, `off` or `auto`"),
        ("fuse(auto, on);", "`fuse(..)` takes `on`, `off` or `auto`"),
        ("fuse(on); fuse(on);", "`fuse(on)` given twice"),
        ("fuse(auto); fuse(auto);", "`fuse(auto)` given twice"),
        (
            "fuse(auto); fuse(on);",
            "`fuse(auto)` and `fuse(on)` in one block",
        ),
        (
            "fuse(off); fuse(auto);",
            "`fuse(off)` and `fuse(auto)` in one block",
        ),
        ("fuse(off); fuse(off);", "`fuse(off)` given twice"),
        (
            "fuse(on); fuse(off);",
            "`fuse(on)` and `fuse(off)` in one block",
        ),
        (
            "fuse(off); fuse(on);",
            "`fuse(off)` and `fuse(on)` in one block",
        ),
    ] {
        let error = read_with(&body, options, Vec::new())
            .err()
            .unwrap_or_else(|| panic!("{options} is refused"));
        assert!(error.contains(message), "{options}: {error}");
    }
}

#[test]
fn a_batch_with_no_pair_the_rule_admits_groups_nothing() {
    // The kill check: a disjoint pair, a partly shared pair and a pair that reads at another index are never grouped. A
    // chain is grouped under `fuse(on);` only (m14.pfcm), and has its own tests below.
    let two_inputs = "let x = b.input::<u32>(N); let y = b.input::<u32>(N);";
    for (name, body, offered) in [
        (
            "disjoint",
            "let a = gpu_task!(N, |i| -> u32 { x[i] + 1u32 }); let c = gpu_task!(N, |i| -> u32 { y[i] + 1u32 });",
            false,
        ),
        (
            "partly shared",
            "let a = gpu_task!(N, |i| -> u32 { x[i] + y[i] }); let c = gpu_task!(N, |i| -> u32 { x[i] + 1u32 });",
            false,
        ),
        (
            "other index",
            "let a = gpu_task!(N, |i| -> u32 { x[i] + y[i] }); let c = gpu_task!(N, |i| -> u32 { x[i + 1u32] + y[i] });",
            true,
        ),
    ] {
        let read = read(&format!("{two_inputs} {body}"));
        assert_eq!(
            lets(&read),
            ["x", "y", "a", "c"].map(str::to_owned)[2..],
            "{name}"
        );
        assert_eq!(read.decisions.len(), usize::from(offered), "{name}");
        assert!(
            read.decisions
                .iter()
                .all(|decision| decision.refusal.is_some()),
            "{name}"
        );
    }
}

const CHAIN: &str = "let a = gpu_task!(N, |i| -> u32 { src[i] + 1u32 }); let c = gpu_task!(N, |i| -> u32 { a[i] * 2u32 });";

#[test]
fn a_chain_under_fuse_on_is_one_fused_stage_that_keeps_the_first_value_in_a_local() {
    // A later stage reads the first result, so the kernel stores it (the kept form, as before m14.pfcm2).
    let read = read(&format!(
        "{SRC} {CHAIN} let d = gpu_task!(N, |i| -> u32 {{ a[i] + c[i] }});"
    ));
    assert_eq!(lets(&read), ["a+c", "d"]);
    assert_eq!(lines(&read), ["  fused chain: a->c"]);
    let (_, tokens) = &stages(&read)[0];
    assert!(
        tokens.starts_with("batch (b , \"a\") ; fused (\"c\" , chain) ;"),
        "{tokens}"
    );
    // The kernel's buffers are the input and the two results: the first stage's result is no read view of it.
    assert_eq!(
        check_fused(tokens.parse().expect("tokens"), &Environment::default()),
        Ok(3)
    );
    let text = gpu_task_in(
        tokens.parse().expect("tokens"),
        &Environment::default(),
        Profile::Other,
        1,
    )
    .to_string();
    assert!(!text.contains("compile_error"), "{text}");
    assert!(text.contains("par_for_chain_a"), "{text}");
}

#[test]
fn a_chain_under_fuse_auto_stays_as_written_and_says_why() {
    let body = format!("{SRC} {CHAIN}");
    let auto = read_with(&body, "fuse(auto);", Vec::new()).expect("a block");
    assert_eq!(lets(&auto), ["a", "c"]);
    assert_eq!(
        lines(&auto),
        ["  not fused: a chain has no measured bound (a->c)"]
    );
    let nothing = read_with(&body, "", Vec::new()).expect("a block");
    assert_eq!(auto.expansion.to_string(), nothing.expansion.to_string());
    assert!(nothing.decisions.is_empty());
}

#[test]
fn a_chain_whose_stage_mentions_the_chain_local_stays_as_written_and_says_why_under_fuse_on() {
    // The first stage binds the name the fused kernel would give the first value (review S4): under `fuse(on);` the
    // refusal reaches the user as a report line, and the pair stays as written.
    let read = read(&format!(
        "{SRC} let a = gpu_task!(N, |i| -> u32 {{ let mut par_for_chain_a = src[i]; par_for_chain_a += 1u32; \
         par_for_chain_a }});
         let c = gpu_task!(N, |i| -> u32 {{ a[i] * 2u32 }});"
    ));
    assert_eq!(lets(&read), ["a", "c"], "{:?}", lines(&read));
    let decision = lines(&read);
    assert_eq!(decision.len(), 1, "{decision:?}");
    assert!(
        decision[0].starts_with("  not fused: ")
            && decision[0].contains("par_for_chain_a")
            && decision[0].ends_with("(a->c)"),
        "{decision:?}"
    );
}

#[test]
fn a_chain_whose_consumer_reads_another_input_at_another_index_is_still_one_kernel() {
    let read = read(&format!(
        "{SRC} let x = b.input::<u32>(N); let a = gpu_task!(N, |i| -> u32 {{ src[i] + 1u32 }});
         let c = gpu_task!(N, |i| -> u32 {{ a[i] + x[i + 1u32] }});"
    ));
    // Nothing names `a` after the pair: its store is dropped (m14.pfcm2).
    assert_eq!(lets(&read), ["_+c"], "{:?}", lines(&read));
    assert_eq!(
        lines(&read),
        ["  fused chain: a->c, first result not stored"]
    );
}

#[test]
fn a_chain_that_reads_its_producer_at_another_index_or_a_producer_that_is_no_scalar_is_not_fused() {
    // The consumer reads the producer at another index: that is no chain, and nothing is grouped.
    let shifted = read(&format!(
        "{SRC} let a = gpu_task!(N, |i| -> u32 {{ src[i] + 1u32 }});
         let c = gpu_task!(N, |i| -> u32 {{ a[i + 1u32] }});"
    ));
    assert_eq!(lets(&shifted), ["a", "c"]);
    // The producer's element is a `u64`: the stage's own check refuses it, and the pair says so (a decision line).
    let wide = read(&format!(
        "{SRC} let a = gpu_task!(N, |i| -> u64 {{ 1u64 }});
         let c = gpu_task!(N, |i| -> u32 {{ a[i] as u32 }});"
    ));
    assert_eq!(lets(&wide), ["a", "c"], "{:?}", lines(&wide));
    let decision = lines(&wide);
    assert_eq!(decision.len(), 1, "{decision:?}");
    assert!(
        decision[0].starts_with("  not fused: ")
            && decision[0].contains("a buffer cannot hold")
            && decision[0].ends_with("(a->c)"),
        "{decision:?}"
    );
}

#[test]
fn a_consumer_that_reads_its_producer_at_another_index_over_the_binding_cap_has_no_line() {
    // Seven inputs make the pair nine buffers once `a` and `c` are counted, but `c` reads `a[i + 1u32]`:
    // that is no chain, so the report must not say `binding cap` (review S1).
    let inputs: String = (0..7)
        .map(|n| format!("let s{n} = b.input::<u32>(N);"))
        .collect();
    let sum = (0..7)
        .map(|n| format!("s{n}[i]"))
        .collect::<Vec<_>>()
        .join(" + ");
    for options in ["fuse(on);", "fuse(auto);"] {
        let read = read_with(
            &format!(
                "{inputs} let a = gpu_task!(N, |i| -> u32 {{ {sum} }});
                 let c = gpu_task!(N, |i| -> u32 {{ a[i + 1u32] }});"
            ),
            options,
            Vec::new(),
        )
        .expect("a block");
        assert_eq!(lets(&read), ["a", "c"], "{options}");
        assert!(read.decisions.is_empty(), "{options}: {:?}", lines(&read));
    }
}

#[test]
fn a_chain_is_fused_up_to_the_binding_cap_and_says_binding_cap_past_it() {
    for (k, fused) in [(6usize, true), (7, false)] {
        let inputs: String = (0..k)
            .map(|n| format!("let s{n} = b.input::<u32>(N);"))
            .collect();
        let sum = (0..k)
            .map(|n| format!("s{n}[i]"))
            .collect::<Vec<_>>()
            .join(" + ");
        let read = read(&format!(
            "{inputs} let a = gpu_task!(N, |i| -> u32 {{ {sum} }});
             let c = gpu_task!(N, |i| -> u32 {{ a[i] + s0[i] }});"
        ));
        if fused {
            assert_eq!(lets(&read), ["_+c"], "{k} inputs: {:?}", lines(&read));
            assert_eq!(
                lines(&read),
                ["  fused chain: a->c, first result not stored"]
            );
            let (_, tokens) = &stages(&read)[0];
            assert_eq!(
                check_fused(tokens.parse().expect("tokens"), &Environment::default()),
                Ok(k + 2),
                "{k} inputs"
            );
        } else {
            assert_eq!(lets(&read), ["a", "c"], "{k} inputs");
            assert_eq!(lines(&read), ["  not fused: binding cap (a->c)"]);
        }
    }
}

#[test]
fn a_chain_of_two_different_workgroup_sizes_is_not_offered_and_has_no_line() {
    let read = read(&format!(
        "{SRC} let a = gpu_task!(workgroup_size(64); N, |i| -> u32 {{ src[i] + 1u32 }});
         let c = gpu_task!(workgroup_size(128); N, |i| -> u32 {{ a[i] * 2u32 }});"
    ));
    assert_eq!(lets(&read), ["a", "c"]);
    assert!(read.decisions.is_empty(), "{:?}", lines(&read));
}

#[test]
fn a_chain_is_positional_so_a_refused_chain_still_takes_its_chunk() {
    // Four stages: (a->b) is a chain, (c+d) are siblings of the one input; the chain takes the first chunk.
    let read = read(&format!(
        "{SRC} let a = gpu_task!(N, |i| -> u32 {{ src[i] + 1u32 }});
         let b2 = gpu_task!(N, |i| -> u32 {{ a[i] * 2u32 }}); {} {}",
        stage("c"),
        stage("d")
    ));
    assert_eq!(lets(&read), ["_+b2", "c+d"], "{:?}", lines(&read));
}

#[test]
fn a_user_shape_that_calls_a_function_named_fused_still_parses_after_the_batch_clause() {
    // `fused(..)` after `batch(..);` is the hidden clause only when it is `fused("<name>");`: a shape expression that calls
    // a host function of that name is a shape (review N2).
    let text = gpu_task_in(
        "batch(b, \"a\"); fused(len), [src: Stage<u32>], |i| -> u32 { src[i] }"
            .parse()
            .expect("tokens"),
        &Environment::default(),
        Profile::Other,
        1,
    )
    .to_string();
    assert!(!text.contains("compile_error"), "{text}");
    assert!(text.contains("fused (len)"), "{text}");
    // And the clause itself is still read.
    let text = gpu_task_in(
        "batch(b, \"a\"); fused(\"c\"); N, [src: Stage<u32>], |i| -> u32 { src[i] }, N, [src: Stage<u32>], |i| -> u32 { src[i] + 1u32 }"
            .parse()
            .expect("tokens"),
        &Environment::default(),
        Profile::Other,
        1,
    )
    .to_string();
    assert!(!text.contains("compile_error"), "{text}");
}

#[test]
fn the_strict_error_of_a_missing_fused_artifact_names_both_cures() {
    let text = gpu_task_in(
        "batch(b, \"a\"); fused(\"c\"); N, [src: Stage<u32>], |i| -> u32 { src[i] }, N, [src: Stage<u32>], |i| -> u32 { src[i] + 1u32 }"
            .parse()
            .expect("tokens"),
        &Environment::default(),
        Profile::Other,
        1,
    )
    .to_string();
    for cure in [
        "run `cargo gust build`",
        "remove `fuse(on);` from the `gpu_batch!` block",
        "stages `a` and `c`",
    ] {
        assert!(text.contains(cure), "{cure}: {text}");
    }
    // It is a check of the kernel's own descriptor, under the profile the `gust` crate was built with.
    assert!(text.contains("STRICT"), "{text}");
    assert!(text.contains("artifacts . is_empty"), "{text}");
}

/// The expansion of a pair written by the grouping of `fuse(auto);`, as the strict profile sees it (test 10 of G1).
#[test]
fn the_strict_error_of_a_missing_fused_artifact_under_auto_names_auto_and_the_cure_off() {
    let text = gpu_task_in(
        "batch(b, \"a\"); fused(\"c\", auto); N, [src: Stage<u32>], |i| -> u32 { src[i] }, N, [src: Stage<u32>], |i| -> u32 { src[i] + 1u32 }"
            .parse()
            .expect("tokens"),
        &Environment::default(),
        Profile::Other,
        1,
    )
    .to_string();
    assert!(!text.contains("compile_error"), "{text}");
    for cure in [
        "run `cargo gust build`",
        "write `fuse(off);` in the `gpu_batch!` block",
        "the block says `fuse(auto);`",
        "stages `a` and `c`",
    ] {
        assert!(text.contains(cure), "{cure}: {text}");
    }
    assert!(!text.contains("remove `fuse(on);`"), "{text}");
    assert!(text.contains("STRICT"), "{text}");
    // The guarded form records the pair and, beside it, the two stages as written; `on` records the pair only.
    assert!(text.contains("auto_fuses"), "{text}");
    assert!(text.contains(". guard ("), "{text}");
    let on = gpu_task_in(
        "batch(b, \"a\"); fused(\"c\"); N, [src: Stage<u32>], |i| -> u32 { src[i] }, N, [src: Stage<u32>], |i| -> u32 { src[i] + 1u32 }"
            .parse()
            .expect("tokens"),
        &Environment::default(),
        Profile::Other,
        1,
    )
    .to_string();
    assert!(
        !on.contains("auto_fuses") && !on.contains(". guard ("),
        "{on}"
    );
}

#[test]
fn the_hidden_fused_clause_takes_the_word_auto_and_no_other() {
    let text = gpu_task_in(
        "batch(b, \"a\"); fused(\"c\", on); N, [src: Stage<u32>], |i| -> u32 { src[i] }, N, [src: Stage<u32>], |i| -> u32 { src[i] + 1u32 }"
            .parse()
            .expect("tokens"),
        &Environment::default(),
        Profile::Other,
        1,
    )
    .to_string();
    assert!(text.contains("compile_error"), "{text}");
    assert!(text.contains("optionally, the word `auto`"), "{text}");
}

/// The choice code of a `gpu_task!` expansion, for the golden: the text from the choice (`match b . auto_fuses` or
/// `if b . fuses`) to the end, with each `__gust_pf_<16 hex>` module name renamed `__gust_pf_0`, `_1`, `_2` in order of
/// first appearance in the whole text (so the slice does not depend on the kernels' content hashes), one statement or
/// brace per line.
fn choice_slice(text: &str) -> String {
    const PREFIX: &str = "__gust_pf_";
    let mut names: Vec<String> = Vec::new();
    let mut renamed = String::new();
    let mut rest = text;
    while let Some(at) = rest.find(PREFIX) {
        let (before, tail) = rest.split_at(at + PREFIX.len());
        renamed.push_str(before);
        let hex = tail
            .bytes()
            .take_while(u8::is_ascii_hexdigit)
            .count()
            .min(16);
        let name = &tail[..hex];
        let index = names
            .iter()
            .position(|seen| seen == name)
            .unwrap_or_else(|| {
                names.push(name.to_owned());
                names.len() - 1
            });
        renamed.push_str(&index.to_string());
        rest = &tail[hex..];
    }
    renamed.push_str(rest);
    let start = renamed
        .find("match b . auto_fuses")
        .or_else(|| renamed.find("if b . fuses"))
        .expect("the choice code");
    let mut lined = String::new();
    for c in renamed[start..].chars() {
        match c {
            '{' | ';' => {
                lined.push(c);
                lined.push('\n');
            }
            '}' => {
                lined.push('\n');
                lined.push(c);
                lined.push('\n');
            }
            _ => lined.push(c),
        }
    }
    let mut out = String::new();
    for line in lined.lines().map(str::trim).filter(|line| !line.is_empty()) {
        if line == ";" && out.ends_with('\n') {
            // A statement's own `;` after a closing brace stays on the brace's line.
            out.pop();
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

/// The choice code of the hidden fused clause of a pair, on the CPU profile: `fused("c", auto)` (the guard and the two
/// members as alternates) and `fused("c")` (the choice `fuse(on);` has always written). The golden is the slice
/// `choice_slice` takes, so it changes only when the choice code does; the kernel modules before it are pinned by the
/// `par_for` tests and the Slang goldens. The structural asserts cover what the slice leaves out. `BLESS_GOLDEN=1`
/// writes a golden that differs and then fails; review the diff, then rerun without it.
#[test]
fn the_choice_code_of_the_hidden_fused_clause_is_the_reviewed_golden() {
    let mut blessed = Vec::new();
    let siblings = "[src: Stage<u32>], |i| -> u32 { src[i] + 1u32 }";
    let chain = "[a: Stage<u32>], |i| -> u32 { a[i] + 1u32 }";
    for (clause, fixture, golden, chooser, second) in [
        (
            "fused(\"c\", auto)",
            "batch_fused_auto.golden",
            include_str!("batch_fused_auto.golden"),
            "auto_fuses",
            siblings,
        ),
        (
            "fused(\"c\")",
            "batch_fused_on.golden",
            include_str!("batch_fused_on.golden"),
            "fuses",
            siblings,
        ),
        (
            "fused(\"c\", chain)",
            "batch_fused_chain.golden",
            include_str!("batch_fused_chain.golden"),
            "fuses",
            chain,
        ),
        (
            "fused(\"c\", elide)",
            "batch_fused_elide.golden",
            include_str!("batch_fused_elide.golden"),
            "fuses",
            chain,
        ),
    ] {
        let text = gpu_task_in(
            format!(
                "batch(b, \"a\"); {clause}; N, [src: Stage<u32>], |i| -> u32 {{ src[i] }}, N, {second}"
            )
            .parse()
            .expect("tokens"),
            &Environment::default(),
            Profile::Cpu,
            1,
        )
        .to_string();
        assert!(!text.contains("compile_error"), "{clause}: {text}");
        assert_eq!(text.matches("mod __gust_pf_").count(), 3, "{clause}");
        let slice = choice_slice(&text);
        // The first module is the fused one, and it is the one the choice asks about.
        assert!(
            slice.contains(&format!(
                "b . {chooser} (& < __gust_pf_0 :: run as :: gust :: Kernel > :: DESCRIPTOR)"
            )),
            "{clause}: {slice}"
        );
        let expected = golden.replace("\r\n", "\n");
        if slice != expected {
            if std::env::var_os("BLESS_GOLDEN").is_some_and(|value| value == "1") {
                let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("src/tests")
                    .join(fixture);
                std::fs::write(&path, &slice)
                    .unwrap_or_else(|error| panic!("could not write {fixture}: {error}"));
                blessed.push(fixture);
                continue;
            }
            assert_eq!(slice, expected, "{fixture}");
        }
    }
    assert!(
        blessed.is_empty(),
        "golden blessed; review the diff and rerun without BLESS_GOLDEN ({blessed:?})"
    );
}

#[test]
fn fuse_auto_groups_the_pairs_fuse_on_groups_and_marks_the_hidden_clause() {
    let body = format!("{SRC} {} {}", stage("a"), stage("c"));
    let auto = read_with(&body, "fuse(auto);", Vec::new()).expect("a block");
    assert_eq!(lets(&auto), ["a+c"]);
    assert_eq!(
        lines(&auto),
        ["  grouped at or above the device's row bound: a+c"]
    );
    let (_, tokens) = &stages(&auto)[0];
    assert!(
        tokens.starts_with("batch (b , \"a\") ; fused (\"c\" , auto) ;"),
        "{tokens}"
    );
    // The same pairs, in the same order, as `fuse(on);`: only the clause and the report line differ.
    let on = read(&body);
    assert_eq!(lets(&auto), lets(&on));
    let (_, on_tokens) = &stages(&on)[0];
    assert_eq!(tokens.replace(" , auto", ""), *on_tokens);
    assert_eq!(lines(&on), ["  fused: a+c"]);
    // A run of five: two pairs and one left over, as under `on`.
    let five = read_with(
        &format!(
            "{SRC} {} {} {} {} {}",
            stage("a"),
            stage("b"),
            stage("c"),
            stage("d"),
            stage("e")
        ),
        "fuse(auto); in_flight(2);",
        Vec::new(),
    )
    .expect("a block");
    assert_eq!(lets(&five), ["a+b", "c+d", "e"]);
}

#[test]
fn a_block_with_fuse_auto_and_no_eligible_pair_expands_as_a_block_with_nothing_written() {
    // Token for token, whichever way no pair is eligible: nothing in the expansion carries the option.
    let two_inputs = "let x = b.input::<u32>(N); let y = b.input::<u32>(N);";
    for (name, body) in [
        (
            "disjoint",
            "let a = gpu_task!(N, |i| -> u32 { x[i] + 1u32 }); let c = gpu_task!(N, |i| -> u32 { y[i] + 1u32 });",
        ),
        (
            "partly shared",
            "let a = gpu_task!(N, |i| -> u32 { x[i] + y[i] }); let c = gpu_task!(N, |i| -> u32 { x[i] + 1u32 });",
        ),
        (
            "other index",
            "let a = gpu_task!(N, |i| -> u32 { x[i] + y[i] }); let c = gpu_task!(N, |i| -> u32 { x[i + 1u32] + y[i] });",
        ),
        (
            "one stage",
            "let a = gpu_task!(N, |i| -> u32 { x[i] + y[i] });",
        ),
    ] {
        let body = format!("{two_inputs} {body}");
        let nothing = read_with(&body, "", Vec::new()).expect("a block");
        let auto = read_with(&body, "fuse(auto);", Vec::new()).expect("a block");
        assert_eq!(
            auto.expansion.to_string(),
            nothing.expansion.to_string(),
            "{name}: the expansion is the one of a block with nothing written"
        );
        // None of these is grouped under `auto`, as under `on` (the kill check of the rule, once per rule).
        assert!(
            lets(&auto).iter().all(|name| !name.contains('+')),
            "{name}: {:?}",
            lets(&auto)
        );
        // Only the pair over another index is offered, so only it has a decision, and that one is a refusal.
        assert_eq!(
            auto.decisions.len(),
            usize::from(name == "other index"),
            "{name}"
        );
        assert!(
            auto.decisions
                .iter()
                .all(|decision| decision.refusal.is_some()),
            "{name}"
        );
    }
}

#[test]
fn only_a_pair_with_no_dependency_and_one_read_set_is_offered_and_so_has_a_reason_line() {
    // A chain whose stages differ in workgroup size is a chain: not offered, no line (the analysis blocks it for its
    // launch shape before it looks at the dependency).
    let chain = read(&format!(
        "{SRC} let a = gpu_task!(workgroup_size(64); N, |i| -> u32 {{ src[i] + 1u32 }});
         let c = gpu_task!(workgroup_size(128); N, |i| -> u32 {{ a[i] + 1u32 }});"
    ));
    assert_eq!(lets(&chain), ["a", "c"]);
    assert!(chain.decisions.is_empty(), "{:?}", lines(&chain));
    // A partly shared pair over more than eight buffers is not offered either, whatever the cap says of it.
    let inputs: String = (0..9)
        .map(|n| format!("let s{n} = b.input::<u32>(N);"))
        .collect();
    let wide = (0..9)
        .map(|n| format!("s{n}[i]"))
        .collect::<Vec<_>>()
        .join(" + ");
    let partly = read(&format!(
        "{inputs} let a = gpu_task!(N, |i| -> u32 {{ {wide} }});
         let c = gpu_task!(N, |i| -> u32 {{ s0[i] + 1u32 }});"
    ));
    assert_eq!(lets(&partly), ["a", "c"]);
    assert!(partly.decisions.is_empty(), "{:?}", lines(&partly));
    // The same all-shared pair over nine buffers is offered, and says why it is not one kernel.
    let all = read(&format!(
        "{inputs} let a = gpu_task!(N, |i| -> u32 {{ {wide} }});
         let c = gpu_task!(N, |i| -> u32 {{ {wide} + 1u32 }});"
    ));
    assert_eq!(lines(&all), ["  not fused: binding cap (a+c)"]);
}

#[test]
fn a_pair_over_two_extents_is_offered_and_says_so() {
    let line = refused(
        "let n = b.param::<u32>(4u32); let m = b.param::<u32>(4u32); let src = b.input::<u32>(&n);
         let a = gpu_task!(&n, |i| -> u32 { src[i] + 1u32 });
         let c = gpu_task!(&m, |i| -> u32 { src[i] + 2u32 });",
        Vec::new(),
    );
    assert_eq!(line, "  not fused: different extent (a+c)");
    // An extent the macro has no identity for (an expression) is equal to nothing, itself included.
    let line = refused(
        &format!(
            "{SRC} let a = gpu_task!(N * 2u32, |i| -> u32 {{ src[i] + 1u32 }});
             let c = gpu_task!(N * 2u32, |i| -> u32 {{ src[i] + 2u32 }});"
        ),
        Vec::new(),
    );
    assert_eq!(
        line,
        "  not fused: an extent the macro cannot compare (a+c)"
    );
}

#[test]
fn a_refused_pair_does_not_move_the_pairs_after_it() {
    // (a, b) is refused (`k` has two types), so (c, d) is still the second pair of the run and is fused.
    let read = read(&format!(
        "{SRC} let a = gpu_task!(N, [k: u32], |i| -> u32 {{ src[i] + k }});
         let b2 = gpu_task!(N, [k: f32], |i| -> u32 {{ src[i] + (k as u32) }});
         {} {}",
        stage("c"),
        stage("d")
    ));
    assert_eq!(lets(&read), ["a", "b2", "c+d"]);
    let lines = lines(&read);
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert!(lines[0].starts_with("  not fused:") && lines[0].ends_with("(a+b2)"));
    assert_eq!(lines[1], "  fused: c+d");
}

#[test]
fn the_decision_lines_reach_the_text_of_the_report_after_its_pairs() {
    let read = read(&format!("{SRC} {} {}", stage("a"), stage("c")));
    let report = crate::fusion::diagnose(&read.summaries).with_decisions(&read.decisions);
    let text = report.render("t");
    assert_eq!(
        text.last().map(String::as_str),
        Some("  fused: a+c"),
        "{text:?}"
    );
    assert!(text.len() >= 2, "{text:?}");
    assert!(report.to_json("t").contains("fused: a+c"));
}

// ---- deferred writes (m14.defer1a): a writer and a flush are barriers for the stages around them ----

const DEFERRED: &str = "let t = b.deferred::<u32, LastWriter>(N);";

fn writer(name: &str) -> String {
    format!("let {name} = gpu_task!(N, deferred(&mut t), |i| {{ t[src[i]] = i + 1u32; }});")
}

#[test]
fn a_deferred_writer_between_two_siblings_is_never_grouped() {
    let body = format!(
        "{SRC} {DEFERRED} {} {} {}",
        stage("a"),
        writer("w"),
        stage("c")
    );
    // Opted in and out: the three stages run as written, and the report has no pair.
    let on = read(&body);
    assert_eq!(lets(&on), ["a", "w", "c"]);
    assert!(lines(&on).iter().all(|line| !line.contains("fused: ")));
    let off = read_with(&body, "", Vec::new()).expect("a block");
    assert_eq!(lets(&off), ["a", "w", "c"]);
    // A writer beside a free stage is no pair either: the writer's form is not a member form.
    let body = format!("{SRC} {DEFERRED} {} {}", writer("w"), stage("c"));
    assert_eq!(lets(&read(&body)), ["w", "c"]);
}

#[test]
fn two_stages_around_a_flush_are_not_adjacent() {
    let body = format!(
        "{SRC} {DEFERRED} {} {} b.flush(&t); {}",
        writer("w"),
        stage("a"),
        stage("c")
    );
    let read = read(&body);
    assert_eq!(lets(&read), ["w", "a", "c"]);
    // `a` and `c` have a flush of the target between them: they are not offered as a pair.
    assert!(lines(&read).iter().all(|line| !line.contains("a+c")));
    // The flush is a stage of the analysis: a write of the target, never a member.
    assert_eq!(read.summaries.len(), 4, "{:?}", read.summaries);
    assert_eq!(read.summaries[2].form, crate::fusion::Form::Deferred);
}

#[test]
fn a_deferred_writer_is_read_alike_by_the_batch_and_by_the_stage() {
    let read = read(&format!("{SRC} {DEFERRED} {}", writer("w")));
    let (tokens, facts, form) = &read.stages[0];
    let (own, own_form) =
        crate::task::stage_facts_of(tokens.clone()).expect("the stage reads on its own");
    assert_eq!(&own, facts);
    assert_eq!(own_form, *form);
    assert_eq!(*form, crate::fusion::Form::Deferred);
    // The target is written at a place its rows compute.
    assert_eq!(
        facts.access_of("t"),
        crate::fusion::Access::write(crate::fusion::Reach::Any)
    );
}

#[test]
fn a_deferred_target_is_written_by_a_deferred_writer_only() {
    let blocked = |stage_text: &str| {
        let body = format!("{SRC} {DEFERRED} {stage_text}");
        read_with(&body, "fuse(on);", Vec::new())
            .err()
            .unwrap_or_else(|| panic!("read: {body}"))
    };
    for text in [
        "let s = gpu_task!(N, scatter(&mut t), |i| { t[src[i]] = i; });",
        "let s = gpu_task!(N, atomic(&mut t), |i| { atomic_add(&mut t[src[i]], 1u32); });",
        "let s = gpu_task!(&mut t, |i| { t[i] = 0u32; });",
    ] {
        let message = blocked(text);
        assert!(message.contains("deferred"), "{text}: {message}");
    }
}

#[test]
fn an_author_cannot_write_the_hidden_sync_clause() {
    // `defer("sync");` is the macro's own clause (the writer's expansion writes it, like `fused(..)` by `gpu_batch!`): at the
    // head of an author's stage it is no clause the rewriter takes, and the block does not read.
    let body = format!(
        "{SRC} {DEFERRED} let s = gpu_task!(defer(\"sync\"); N, deferred(&mut t), [t: &mut Stage<u32>, src: Stage<u32>], |i| {{ }});"
    );
    assert!(read_with(&body, "", Vec::new()).is_err(), "{body}");
}

// ---- the report lines of scatter and deferred targets (m14.d1sync) ----

const SCATTER: &str =
    "let sc = b.input::<u32>(N); let s = gpu_task!(N, scatter(&mut sc), |i| { sc[src[i]] = i; });";

fn reader(name: &str) -> String {
    format!("let {name} = gpu_task!(N, |i| -> u32 {{ t[i] + 1u32 }});")
}

/// The block's text, and the lines of it that are about scatter or deferred targets.
fn target_lines(body: &str) -> (Vec<String>, Vec<String>) {
    let read = read(body);
    let text = crate::fusion::diagnose(&read.summaries)
        .with_decisions(&read.decisions)
        .render("t");
    let only = text
        .iter()
        .filter(|line| line.starts_with("  scatter ") || line.starts_with("  deferred "))
        .cloned()
        .collect();
    (text, only)
}

fn deferred_line(rest: &str) -> String {
    format!("  deferred  {:<28} rule LastWriter; {rest}", "t")
}

const SEPARATE: &str = "all separate (the fold is held, D298)";

#[test]
fn a_scatter_target_and_a_carried_deferred_target_have_their_lines_pinned() {
    let body = format!("{SRC} {DEFERRED} {} {} {SCATTER}", reader("r"), writer("w"));
    assert_eq!(
        target_lines(&body).1,
        [
            format!(
                "  scatter   {:<28} distinct by declaration; checked on the twin only",
                "sc"
            ),
            deferred_line(&format!(
                "carried; syncs: before r (next frame); {SEPARATE}; adds 1 dispatch per frame, plus 1 in a frame that asks for the merged target"
            )),
        ]
    );
}

#[test]
fn a_same_frame_deferred_target_names_each_sync_and_each_flush() {
    let after = |tail: &str| target_lines(&format!("{SRC} {DEFERRED} {} {tail}", writer("w"))).1;
    assert_eq!(
        after(&reader("r")),
        [deferred_line(&format!(
            "same-frame; syncs: before r (same frame); {SEPARATE}; adds 1 dispatch per frame"
        ))]
    );
    assert_eq!(
        after(&format!("b.flush(&t); {}", reader("r"))),
        [deferred_line(&format!(
            "same-frame; syncs: flush before r (same frame); {SEPARATE}; adds 1 dispatch per frame"
        ))]
    );
    assert_eq!(
        after(&format!("{} b.flush(&t);", reader("r"))),
        [deferred_line(&format!(
            "same-frame; syncs: before r (same frame), flush before the end of the list (same frame); {SEPARATE}; adds 2 dispatches per frame"
        ))]
    );
}

#[test]
fn a_stage_the_macro_could_not_read_leaves_the_places_to_the_run() {
    let unread = "let bad = gpu_task!(N, [foreign: Stage<u32>], |i| -> u32 { foreign[i] });";
    let body = format!("{SRC} {DEFERRED} {} {unread}", writer("w"));
    assert_eq!(
        target_lines(&body).1,
        [deferred_line(
            "sync places are decided when the block runs (a stage the macro could not read); all separate (the fold is held, D298)"
        )]
    );
}

#[test]
fn a_block_with_neither_target_has_no_such_line() {
    let read = read(&format!("{SRC} {} {}", stage("a"), stage("c")));
    let report = crate::fusion::diagnose(&read.summaries);
    // `render` only extends the text with `sync`, so an empty `sync` leaves the text as it was; the bytes of that text are
    // pinned by `FRAMES_TEXT` and `frames.fusion.json` in `fusion_tests.rs`.
    assert!(report.sync.is_empty());
}

fn line_of(name: &str, rest: &str) -> String {
    format!("  deferred  {name:<28} rule LastWriter; {rest}")
}

#[test]
fn the_places_follow_the_writers_of_each_target_not_the_stages_that_only_read_it() {
    // Two writers of one target: the first waits for the frame before, the second for the first.
    let w1 = "let w1 = gpu_task!(N, deferred(&mut t), |i| { t[src[i]] = i; });";
    let w2 = "let w2 = gpu_task!(N, deferred(&mut t), |i| { t[src[i]] = i + 1u32; });";
    assert_eq!(
        target_lines(&format!("{SRC} {DEFERRED} {w1} {w2}")).1,
        [deferred_line(&format!(
            "carried; syncs: before w1 (next frame), before w2 (same frame); {SEPARATE}; adds 2 dispatches per frame, plus 1 in a frame that asks for the merged target"
        ))]
    );
    // A writer of `t1` that reads `t2` is no writer of `t2`.
    let two =
        "let t2 = b.deferred::<u32, LastWriter>(N); let t1 = b.deferred::<u32, LastWriter>(N);
         let w2 = gpu_task!(N, deferred(&mut t2), |i| { t2[src[i]] = i; });
         let w1 = gpu_task!(N, deferred(&mut t1), |i| { t1[t2[i]] = i; });";
    assert_eq!(
        target_lines(&format!("{SRC} {two}")).1,
        [
            line_of(
                "t2",
                &format!(
                    "same-frame; syncs: before w1 (same frame); {SEPARATE}; adds 1 dispatch per frame"
                )
            ),
            line_of(
                "t1",
                &format!(
                    "carried; syncs: before w1 (next frame); {SEPARATE}; adds 1 dispatch per frame, plus 1 in a frame that asks for the merged target"
                )
            ),
        ]
    );
    // A flush before the writer merges the frame before; a flush with nothing before it merges nothing.
    assert_eq!(
        target_lines(&format!("{SRC} {DEFERRED} b.flush(&t); {}", writer("w"))).1,
        [deferred_line(&format!(
            "carried; syncs: flush before w (next frame); {SEPARATE}; adds 1 dispatch per frame, plus 1 in a frame that asks for the merged target"
        ))]
    );
    let idle = format!(
        "{SRC} {DEFERRED} b.flush(&t); {} b.flush(&t); {}",
        writer("w"),
        reader("r")
    );
    assert_eq!(
        target_lines(&idle).1,
        [deferred_line(&format!(
            "same-frame; syncs: flush before w (nothing pending), flush before r (same frame); {SEPARATE}; adds 2 dispatches per frame"
        ))]
    );
    // A stage that is no deferred stage and only reads `t` is the first toucher after the writer.
    let after = format!(
        "{SRC} {DEFERRED} {} let c = gpu_task!(N, |i| -> u32 {{ t[src[i]] }});",
        writer("w")
    );
    assert_eq!(
        target_lines(&after).1,
        [deferred_line(&format!(
            "same-frame; syncs: before c (same frame); {SEPARATE}; adds 1 dispatch per frame"
        ))]
    );
}

#[test]
fn the_report_file_of_a_deferred_block_is_the_fixture_that_cargo_gust_prints() {
    let body = format!("{SRC} {DEFERRED} {} {} {SCATTER}", reader("r"), writer("w"));
    let read = read(&body);
    let json = crate::fusion::diagnose(&read.summaries)
        .with_decisions(&read.decisions)
        .to_json("deferred");
    let fixture = include_str!("../../tests/golden/deferred.fusion.json");
    assert_eq!(json, fixture.replace("\r\n", "\n"));
}

// ---- m14.pfcm2: a chain whose first result nothing names after the pair does not store it ----

/// A stage over `N` that reads `from` at its own index.
fn consumer(name: &str, from: &str) -> String {
    format!("let {name} = gpu_task!(N, |i| -> u32 {{ {from}[i] * 2u32 }});")
}

#[test]
fn a_chain_whose_first_result_nothing_names_again_is_written_with_the_elide_clause() {
    let read = read(&format!("{SRC} {CHAIN}"));
    assert_eq!(lets(&read), ["_+c"]);
    assert_eq!(
        lines(&read),
        ["  fused chain: a->c, first result not stored"]
    );
    let (_, tokens) = &stages(&read)[0];
    assert!(
        tokens.starts_with("batch (b , \"a\") ; fused (\"c\" , elide) ;"),
        "{tokens}"
    );
    // The kept pair's cap check is the elided one's: the first result is still a bound buffer.
    assert_eq!(
        check_fused(tokens.parse().expect("tokens"), &Environment::default()),
        Ok(3)
    );
    // A run `a, b, c` where `c` reads only `b`: `a` is not stored, `b` is, and `c` is as written.
    let run = read_with(
        &format!(
            "{SRC} {} {} {}",
            stage("a"),
            consumer("b", "a"),
            consumer("c", "b")
        ),
        "fuse(on);",
        Vec::new(),
    )
    .expect("a block");
    assert_eq!(lets(&run), ["_+b", "c"], "{:?}", lines(&run));
    // An earlier binding named `a` before the pair and no later mention.
    let earlier = self::read(&format!("{SRC} let a = b.input::<u32>(N); {CHAIN}"));
    assert_eq!(lets(&earlier)[earlier_pair(&earlier)], "_+c");
}

/// The position of the fused pair among the lets of a read.
fn earlier_pair(read: &BatchRead) -> usize {
    lets(read)
        .iter()
        .position(|name| name.contains('+'))
        .unwrap_or_else(|| panic!("a fused pair: {:?} {:?}", lets(read), lines(read)))
}

#[test]
fn a_chain_whose_first_result_is_named_after_the_pair_expands_as_before() {
    // Each row adds what follows the pair; the first result is named, so the store is kept: the word is `chain`, the
    // pattern `(a, c)`, the line the one slice 1 pinned.
    let rows: [(&str, &str); 13] = [
        ("the tail", "(a, c)"),
        (
            "a later stage",
            "let d = gpu_task!(N, |i| -> u32 { a[i] + c[i] });",
        ),
        ("a let directly after the pair", "let d = a;"),
        ("a nested block", "{ let d = a; }"),
        ("an if", "if true { let d = a; }"),
        ("a tuple", "let d = (a, 1u32);"),
        ("a macro's tokens", "dbg!(a);"),
        ("a later binding of the same name", "let a = 7u32;"),
        ("a raw name", "let d = r#a;"),
        (
            "the stage of a later pair that is fused itself",
            "let e = gpu_task!(N, |i| -> u32 { a[i] + 1u32 }); let f = gpu_task!(N, |i| -> u32 { e[i] * 2u32 });",
        ),
        (
            "a later macro definition",
            "macro_rules! m { () => { a }; }",
        ),
        ("an expose-style call", "b.expose(&a);"),
        ("a closure", "let d = move || a;"),
    ];
    for (what, extra) in rows {
        let read = read(&format!("{SRC} {CHAIN} {extra}"));
        let Some(at) = lets(&read).iter().position(|name| name.contains('+')) else {
            // An item in the block (a macro definition) keeps the whole block as written: no pair, so no elision. A
            // macro that names `a` in its tokens may mutate it, so the analysis no longer tracks `a` and finds no chain.
            assert!(
                matches!(what, "a later macro definition" | "a macro's tokens"),
                "{what}"
            );
            assert_eq!(lets(&read), ["a", "c"], "{what}");
            assert!(!read.decisions.iter().any(|d| d.elided), "{what}");
            continue;
        };
        assert_eq!(lets(&read)[at], "a+c", "{what}: {:?}", lines(&read));
        assert_eq!(lines(&read)[0], "  fused chain: a->c", "{what}");
        let (_, tokens) = &stages(&read)[at];
        assert!(
            tokens.starts_with("batch (b , \"a\") ; fused (\"c\" , chain) ;"),
            "{what}: {tokens}"
        );
    }
    // An earlier binding of the same name before the pair, and a later mention.
    let shadow = read(&format!(
        "{SRC} let a = b.input::<u32>(N); {CHAIN} let d = a;"
    ));
    assert_eq!(lets(&shadow)[earlier_pair(&shadow)], "a+c");
}

#[test]
fn a_chain_whose_first_result_is_named_in_a_string_literal_or_an_include_keeps_its_store() {
    // A format template reads `a` by its name (`{a}`), so after the pair a literal that holds the name as a whole word,
    // in any form and at any depth, keeps the store; so does `include!`, whose file the scan cannot see.
    let rows: [(&str, &str); 11] = [
        ("an inline capture", "let s = format!(\"{a}\");"),
        (
            "an inline capture with a spec",
            "let s = format!(\"{a:?}\");",
        ),
        ("a width capture", "let s = format!(\"{:a$}\", 1u32);"),
        ("a raw string", "let s = format!(r\"{a}\");"),
        ("a raw string with hashes", "let s = format!(r#\"{a}\"#);"),
        ("an escape", "let s = format!(\"{\\u{61}}\");"),
        ("the tail", "format!(\"{a}\")"),
        ("a nested macro", "let s = vec![vec![format!(\"{a}\")]];"),
        ("a nested block", "{ { let s = format!(\"{a}\"); } }"),
        ("a plain word", "let s = \"the a of it\";"),
        ("include", "let s = include!(\"rows.rs\");"),
    ];
    for (what, extra) in rows {
        let read = read(&format!("{SRC} {CHAIN} {extra}"));
        assert_eq!(lets(&read)[earlier_pair(&read)], "a+c", "{what}");
        assert!(!read.decisions.iter().any(|d| d.elided), "{what}");
        assert_eq!(lines(&read)[0], "  fused chain: a->c", "{what}");
        let (_, tokens) = &stages(&read)[earlier_pair(&read)];
        assert!(
            tokens.starts_with("batch (b , \"a\") ; fused (\"c\" , chain) ;"),
            "{what}: {tokens}"
        );
    }
}

#[test]
fn a_literal_that_holds_the_name_only_inside_a_longer_word_drops_the_store() {
    let rows: [(&str, &str); 7] = [
        ("a longer name", "let s = format!(\"{ab}\");"),
        ("a prefix", "let s = format!(\"{ba}\");"),
        ("a word with the letter inside", "let s = \"step\";"),
        ("an underscore", "let s = \"_a\";"),
        ("a digit", "let s = \"a1\";"),
        ("a byte string", "let s = b\"{a}\";"),
        ("the word include in a literal", "let s = \"include!\";"),
    ];
    for (what, extra) in rows {
        let read = read(&format!("{SRC} {CHAIN} {extra}"));
        assert_eq!(lets(&read)[earlier_pair(&read)], "_+c", "{what}");
        assert!(read.decisions.iter().all(|d| d.elided), "{what}");
        assert_eq!(
            lines(&read)[0],
            "  fused chain: a->c, first result not stored",
            "{what}"
        );
    }
}

#[test]
fn fuse_auto_and_fuse_off_never_drop_a_store() {
    let body = format!("{SRC} {CHAIN}");
    let auto = read_with(&body, "fuse(auto);", Vec::new()).expect("a block");
    assert_eq!(lets(&auto), ["a", "c"]);
    assert_eq!(
        lines(&auto),
        ["  not fused: a chain has no measured bound (a->c)"]
    );
    let nothing = read_with(&body, "", Vec::new()).expect("a block");
    assert_eq!(auto.expansion.to_string(), nothing.expansion.to_string());
    let off = read_with(&body, "fuse(off);", Vec::new()).expect("a block");
    assert_eq!(lets(&off), ["a", "c"]);
    assert!(off.decisions.is_empty());
    assert_eq!(off.expansion.to_string(), nothing.expansion.to_string());
}

#[test]
fn a_u32_and_an_i32_chain_never_take_the_kept_fallback_of_a_refused_elide_clause() {
    let u32_chain = read(&format!("{SRC} {CHAIN}"));
    assert!(u32_chain.decisions.iter().all(|d| d.elided), "u32");
    let i32_chain = read(
        "let sx = b.input::<i32>(N); let a = gpu_task!(N, |i| -> i32 { sx[i] - 1i32 }); \
         let c = gpu_task!(N, |i| -> i32 { a[i] * 2i32 });",
    );
    assert_eq!(lets(&i32_chain), ["_+c"], "{:?}", lines(&i32_chain));
    assert!(i32_chain.decisions.iter().all(|d| d.elided), "i32");
}

#[test]
fn an_f32_chain_with_no_later_reader_keeps_the_kept_clause_and_the_kept_line() {
    // The elided tokens are refused for f32 (the fused kernel could contract across the stage boundary), so the
    // grouping falls back to the kept form: kept clause, kept line. Nothing names `a` after the pair, so the kept
    // pair binds `_` for it (the user's `a` is not left unused by the expansion).
    const F32: &str = "let srcf = b.input::<f32>(N); \
         let a = gpu_task!(N, |i| -> f32 { srcf[i] * 2.0f32 }); \
         let c = gpu_task!(N, |i| -> f32 { a[i] + 1.0f32 });";
    let unnamed = read(F32);
    assert!(
        unnamed.decisions.iter().all(|d| !d.elided),
        "{:?}",
        lines(&unnamed)
    );
    assert_eq!(lets(&unnamed), ["_+c"], "{:?}", lines(&unnamed));
    assert_eq!(lines(&unnamed), ["  fused chain: a->c"]);
    let (_, tokens) = &stages(&unnamed)[0];
    assert!(
        tokens.starts_with("batch (b , \"a\") ; fused (\"c\" , chain) ;"),
        "{tokens}"
    );
    // A later mention keeps the pair as written: `(a, c)`.
    let named = read(&format!("{F32} let d = a;"));
    assert_eq!(
        lets(&named)[earlier_pair(&named)],
        "a+c",
        "{:?}",
        lines(&named)
    );
    assert_eq!(lines(&named)[0], "  fused chain: a->c");
}

// ---- m15.dbg1c: the fused-pair rule under `GUST_DEBUG=1` ----

const OFF: &str = "debug = \"off\"; ";

/// A free stage over `N` that reads `src` at its own index, with the clause text `clause` in front of its shape.
fn stage_with(name: &str, clause: &str) -> String {
    format!("let {name} = gpu_task!({clause}N, |i| -> u32 {{ src[i] + 1u32 }});")
}

/// The same with `k` inputs read at the own index: `k + 1` buffers a stage, `k + 2` a pair.
fn wide_stage(name: &str, clause: &str, k: usize, plus: &str) -> String {
    let sum: Vec<String> = (0..k).map(|n| format!("s{n}[i]")).collect();
    format!(
        "let {name} = gpu_task!({clause}N, |i| -> u32 {{ {}{plus} }});",
        sum.join(" + ")
    )
}

fn wide_inputs(k: usize) -> String {
    (0..k)
        .map(|n| format!("let s{n} = b.input::<u32>(N);"))
        .collect()
}

#[test]
fn with_the_switch_unset_the_debug_clause_changes_no_decision_of_the_grouping() {
    // Spike S1g kill rule 1: fusion decisions are today's, with or without the clause, and the pair's tokens differ by
    // the clause alone.
    let _off = crate::slang::debug::force_switch(false);
    let plain = read(&format!("{SRC} {} {}", stage("a"), stage("c")));
    for (a, c) in [(OFF, ""), ("", OFF), (OFF, OFF)] {
        let with = read(&format!(
            "{SRC} {} {}",
            stage_with("a", a),
            stage_with("c", c)
        ));
        assert_eq!(lets(&with), lets(&plain), "{a}/{c}");
        assert_eq!(lines(&with), lines(&plain), "{a}/{c}");
        let words = |text: &str| -> Vec<String> {
            text.replace("debug = \"off\" ;", "")
                .split_whitespace()
                .map(str::to_owned)
                .collect()
        };
        assert_eq!(
            words(&stages(&with)[0].1),
            words(&stages(&plain)[0].1),
            "{a}/{c}"
        );
    }
    // A pair at the cap fuses with the switch unset, with a clause or not (the debug buffer is not counted).
    for clause in ["", OFF] {
        let inputs = wide_inputs(6);
        let read = read(&format!(
            "{inputs} {} {}",
            wide_stage("a", clause, 6, ""),
            wide_stage("c", clause, 6, " + 1u32")
        ));
        assert_eq!(lets(&read), ["a+c"], "{clause}");
    }
}

#[test]
fn a_block_with_no_clause_expands_to_the_same_tokens_with_the_switch_on_or_off() {
    // Under the switch a pair that is no debug problem is grouped as before: the batch's own rewrite is the same.
    let body = format!("{SRC} {} {}", stage("a"), stage("c"));
    let off = {
        let _off = crate::slang::debug::force_switch(false);
        read(&body).expansion.to_string()
    };
    let on = {
        let _on = crate::slang::debug::force_switch(true);
        read(&body).expansion.to_string()
    };
    assert_eq!(off, on);
    assert!(off.contains("fused (\"c\")"), "{off}");
}

#[test]
fn under_the_switch_two_stages_with_different_debug_settings_stay_two_stages_and_say_so() {
    let _on = crate::slang::debug::force_switch(true);
    let said = "  not fused: the two stages of a fused kernel have one debug setting under `GUST_DEBUG=1`: one of them says `debug = \"off\";` (a+c)";
    for (a, c) in [(OFF, ""), ("", OFF)] {
        let body = format!("{SRC} {} {}", stage_with("a", a), stage_with("c", c));
        let read = read(&body);
        assert_eq!(lets(&read), ["a", "c"], "{a}/{c}");
        assert_eq!(lines(&read), [said], "{a}/{c}");
        assert!(!read.expansion.to_string().contains("fused ("), "{a}/{c}");
    }
    // Both opted out, or neither: one kernel (a pair that is all plain, or all checked).
    for (a, c) in [(OFF, OFF), ("", "")] {
        let read = read(&format!(
            "{SRC} {} {}",
            stage_with("a", a),
            stage_with("c", c)
        ));
        assert_eq!(lets(&read), ["a+c"], "{a}/{c}");
        assert_eq!(lines(&read), ["  fused: a+c"], "{a}/{c}");
    }
    // A chain follows the same rule.
    let chain = |a: &str, c: &str| {
        format!(
            "{SRC} let a = gpu_task!({a}N, |i| -> u32 {{ src[i] + 1u32 }}); let c = gpu_task!({c}N, |i| -> u32 {{ a[i] * 2u32 }}); let d = gpu_task!(N, |i| -> u32 {{ a[i] + c[i] }});"
        )
    };
    let mixed = read(&chain(OFF, ""));
    assert_eq!(lets(&mixed), ["a", "c", "d"], "{:?}", lines(&mixed));
    assert!(
        lines(&mixed)[0]
            .starts_with("  not fused: the two stages of a fused kernel have one debug setting"),
        "{:?}",
        lines(&mixed)
    );
    for (a, c) in [(OFF, OFF), ("", "")] {
        let same = read(&chain(a, c));
        assert_eq!(lets(&same), ["a+c", "d"], "{a}/{c}");
        assert_eq!(lines(&same), ["  fused chain: a->c"], "{a}/{c}");
    }
}

#[test]
fn under_the_switch_a_pair_that_needs_a_ninth_buffer_stays_two_stages_and_is_not_e0762() {
    let _on = crate::slang::debug::force_switch(true);
    // Five inputs and two results are seven buffers, and the debug buffer is the eighth: one kernel.
    let inputs = wide_inputs(5);
    let seven = read(&format!(
        "{inputs} {} {}",
        wide_stage("a", "", 5, ""),
        wide_stage("c", "", 5, " + 1u32")
    ));
    assert_eq!(lets(&seven), ["a+c"], "{:?}", lines(&seven));
    // Six inputs and two results are eight, the cap itself: with the debug buffer that is a ninth. The pair is two
    // stages (each has seven buffers and one debug buffer, so each is still a kernel), and the line says why.
    let inputs = wide_inputs(6);
    let eight = read(&format!(
        "{inputs} {} {}",
        wide_stage("a", "", 6, ""),
        wide_stage("c", "", 6, " + 1u32")
    ));
    assert_eq!(lets(&eight), ["a", "c"], "{:?}", lines(&eight));
    assert_eq!(lines(&eight), ["  not fused: binding cap (a+c)"]);
    assert!(!eight.expansion.to_string().contains("compile_error"));
    // Both opted out: the fused kernel has no debug buffer, so the cap is the old one.
    let opted = read(&format!(
        "{inputs} {} {}",
        wide_stage("a", OFF, 6, ""),
        wide_stage("c", OFF, 6, " + 1u32")
    ));
    assert_eq!(lets(&opted), ["a+c"], "{:?}", lines(&opted));
}
