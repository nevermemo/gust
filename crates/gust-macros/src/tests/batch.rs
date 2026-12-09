//! `gpu_batch!` (slice m14.s2a2): how the macro reads the block and rewrites its stages, how a stage of a batch is
//! lowered, and the two diagnostics of the family that this slice owns (E1005, E1006).

use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};

use proc_macro2::TokenStream;

use crate::{
    batch::gpu_batch,
    diagnostics::{Code, testing::assert_rendered_code},
    expand::{Environment, Profile},
    task::gpu_task_in,
};

/// A scratch directory under the system temp directory, removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "gust batch {} {}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    /// The Slang of every kernel exported, joined in file-name order. `read_dir` order differs between file systems
    /// (sorted on NTFS, hash order on ext4), so the paths are sorted before joining.
    fn slang(&self) -> String {
        fs::read_dir(self.0.join("demo"))
            .map(|entries| {
                let mut paths: Vec<PathBuf> = entries
                    .map(|entry| entry.unwrap().path())
                    .filter(|path| {
                        path.extension()
                            .is_some_and(|extension| extension == "slang")
                    })
                    .collect();
                paths.sort();
                paths
                    .into_iter()
                    .map(|path| fs::read_to_string(path).unwrap().replace("\r\n", "\n"))
                    .collect::<Vec<_>>()
                    .join("\n")
            })
            .unwrap_or_default()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// The text of a `gpu_batch!` expansion.
fn batch(input: &str) -> String {
    let tokens: TokenStream = input.parse().unwrap();
    gpu_batch(tokens).to_string()
}

/// The text of the expansion of a stage of a batch (`gpu_task!` with the hidden clause the batch macro writes).
fn stage(input: &str, scratch: &Scratch) -> String {
    let tokens: TokenStream = input.parse().unwrap();
    let environment = Environment {
        manifest_dir: None,
        export_dir: Some(scratch.0.clone()),
        package: Some("demo".to_owned()),
        reported_file: Some("src/demo.rs".to_owned()),
    };
    gpu_task_in(tokens, &environment, Profile::Other, 1).to_string()
}

fn failed(expansion: &str) -> bool {
    expansion.contains("compile_error")
}

fn batch_rejected(input: &str, code: Code) {
    let text = batch(input);
    assert!(failed(&text), "{input}\n{text}");
    assert_rendered_code(&text, code);
    assert_eq!(text.matches("compile_error").count(), 1, "{text}");
}

fn stage_rejected(input: &str, code: Code) {
    let scratch = Scratch::new();
    let text = stage(input, &scratch);
    assert!(failed(&text), "{input}\n{text}");
    assert_rendered_code(&text, code);
    assert_eq!(text.matches("compile_error").count(), 1, "{text}");
}

const BLOCK: &str = r#""exposure", on(&device); in_flight(1); |b| {
    let size = b.param::<(u32, u32)>((16, 8));
    let gain = b.param::<f32>(1.0);
    let pixels = b.input::<f32>(&size);
    let lum = gust::gpu_task!(&size, |x, y| -> f32 { pixels[(x, y)] * gain.get() });
    let flat = gust::gpu_task!(n, |i| -> f32 { lum[i] });
    gust::gpu_task!(&mut flat, |i| { flat[i] = flat[i] * 0.5; });
    (pixels, lum, flat)
}"#;

// ---- the block ----

#[test]
fn a_block_is_a_build_of_the_device_with_its_tail_exposed() {
    let text = batch(BLOCK);
    assert!(!failed(&text), "{text}");
    assert!(text.starts_with(":: gust :: batch :: build"), "{text}");
    // The handles of the tail are exposed to the batch.
    for name in ["pixels", "lum", "flat"] {
        assert!(
            text.contains(&format!("b . expose (& {name})")),
            "{name}: {text}"
        );
    }
    // An input is `b.input::<T, _>`, and each `let` names what it records.
    assert!(text.contains("input :: < f32 , _ >"), "{text}");
    for name in ["size", "gain", "pixels"] {
        assert!(
            text.contains(&format!("b . next_name (\"{name}\")")),
            "{name}: {text}"
        );
    }
    // The result is a value of the block's own type.
    assert!(text.contains("& (& device)"), "{text}");
}

#[test]
fn a_stage_is_given_the_hidden_clause_and_the_entries_the_block_declares() {
    let text = batch(BLOCK);
    // Each stage names its `let` and carries the handle it reads, with the type the block gave it.
    assert!(text.contains("batch (b , \"lum\")"), "{text}");
    assert!(text.contains("pixels : Stage < f32 >"), "{text}");
    assert!(text.contains("gain : Param < f32 >"), "{text}");
    assert!(text.contains("lum : Stage < f32 >"), "{text}");
    // The in-place target the block declares has an entry made for it.
    assert!(text.contains("flat : & mut Stage < f32 >"), "{text}");
    assert!(text.contains("batch (b , \"\")"), "{text}");
}

#[test]
fn a_written_scalar_and_a_written_entry_of_a_declared_target_stay_as_they_are() {
    let text = batch(
        r#""t", on(&device); |b| {
            let d = b.input::<f32>(4u32);
            gust::gpu_task!(&mut d, [d: &mut [f32], k: f32], |i| { d[i] = d[i] * k; });
            d
        }"#,
    );
    assert!(!failed(&text), "{text}");
    assert!(text.contains("k : f32"), "{text}");
    assert!(!text.contains("& mut [f32]"), "{text}");
    assert!(text.contains("d : & mut Stage < f32 >"), "{text}");
}

#[test]
fn the_crate_option_is_passed_to_each_stage() {
    let text = batch(
        r#""t", on(&device); crate(facade::gust); |b| {
            let a = b.input::<f32>(4u32);
            let c = gust::gpu_task!(4u32, |i| -> f32 { a[i] });
            c
        }"#,
    );
    assert!(!failed(&text), "{text}");
    assert!(text.contains("crate (facade :: gust) ;"), "{text}");
    assert!(
        text.starts_with("facade :: gust :: batch :: build"),
        "{text}"
    );
}

// ---- E1005 ----

#[test]
fn in_flight_outside_one_to_four_is_e1005() {
    for count in ["5", "8"] {
        let text = batch(&format!("\"t\", on(&d); in_flight({count}); |b| {{ }}"));
        assert!(failed(&text), "{text}");
        assert!(text.contains("from 1 to 4"), "{text}");
        assert_rendered_code(&text, Code::BatchForm);
    }
    batch_rejected("\"t\", on(&d); in_flight(0); |b| { }", Code::BatchForm);
    batch_rejected("\"t\", on(&d); in_flight(n); |b| { }", Code::BatchForm);
    batch_rejected(
        "\"t\", on(&d); in_flight(2); in_flight(2); |b| { }",
        Code::BatchForm,
    );
}

#[test]
fn in_flight_one_to_four_is_accepted_and_reaches_the_build() {
    for count in ["1", "2", "4"] {
        let text = batch(&format!("\"t\", on(&d); in_flight({count}); |b| {{ }}"));
        assert!(!failed(&text), "{text}");
        assert!(text.contains(&format!("(& d) , {count}u32 ,")), "{text}");
    }
    // Left out, it is 1.
    let text = batch("\"t\", on(&d); |b| { }");
    assert!(text.contains("(& d) , 1u32 ,"), "{text}");
}

#[test]
fn a_batch_without_a_device_is_e1005() {
    batch_rejected("\"t\", in_flight(1); |b| { }", Code::BatchForm);
}

#[test]
fn a_stage_in_a_closure_or_a_function_is_e1005() {
    batch_rejected(
        "\"t\", on(&d); |b| { let a = b.input::<f32>(4u32); let f = || { gust::gpu_task!(4u32, |i| -> f32 { a[i] }) }; f(); }",
        Code::BatchForm,
    );
    batch_rejected(
        "\"t\", on(&d); |b| { let a = b.input::<f32>(4u32); fn g() { gust::gpu_task!(4u32, |i| -> f32 { 1.0 }); } g(); }",
        Code::BatchForm,
    );
}

#[test]
fn a_stage_in_an_async_block_or_a_loop_is_e1006() {
    for scope in [
        "async { gust::gpu_task!(4u32, |i| -> f32 { a[i] }); }",
        "for _ in 0..2 { gust::gpu_task!(4u32, |i| -> f32 { a[i] }); }",
        "while true { gust::gpu_task!(4u32, |i| -> f32 { a[i] }); }",
        "loop { gust::gpu_task!(4u32, |i| -> f32 { a[i] }); }",
    ] {
        batch_rejected(
            &format!("\"t\", on(&d); |b| {{ let a = b.input::<f32>(4u32); {scope} }}"),
            Code::BatchBody,
        );
    }
}

#[test]
fn a_stage_in_an_impl_method_is_e1005() {
    batch_rejected(
        "\"t\", on(&d); |b| { let a = b.input::<f32>(4u32); impl S { fn g() { gust::gpu_task!(4u32, |i| -> f32 { 1.0 }); } } }",
        Code::BatchForm,
    );
}

#[test]
fn a_block_name_of_a_type_the_macro_cannot_see_is_e1005() {
    batch_rejected(
        "\"t\", on(&d); |b| { let a = make(); let c = gust::gpu_task!(4u32, |i| -> f32 { a[i] }); }",
        Code::BatchForm,
    );
    // Written in the list, it is a scalar the user typed: fine.
    let text = batch(
        "\"t\", on(&d); |b| { let k = 2.0f32; let c = gust::gpu_task!(4u32, [k: f32], |i| -> f32 { k }); }",
    );
    assert!(!failed(&text), "{text}");
}

#[test]
fn a_host_slice_in_a_stage_of_a_batch_is_e1005() {
    for input in [
        "batch(b, \"s\"); n, [a: &[f32]], |i| -> f32 { a[i] }",
        "batch(b, \"s\"); &mut d, [d: &mut [f32]], |i| { d[i] = 1.0; }",
    ] {
        stage_rejected(input, Code::BatchForm);
    }
}

#[test]
fn on_in_a_stage_of_a_batch_is_e1005() {
    stage_rejected(
        "batch(b, \"s\"); on(&device); n, [h: Stage<f32>], |i| -> f32 { h[i] }",
        Code::BatchForm,
    );
}

#[test]
fn a_shape_parameter_read_in_a_body_is_e1005() {
    stage_rejected(
        "batch(b, \"s\"); n, [p: Param<(u32, u32)>], |i| -> u32 { i }",
        Code::BatchForm,
    );
}

// ---- E1006 ----

#[test]
fn a_late_read_and_a_3d_index_are_e1006() {
    for input in [
        "batch(b, \"s\"); n, [h: Stage<f32>], |i| -> f32 { h.late() }",
        "batch(b, \"s\"); n, [h: Stage<f32>], |i| -> f32 { h[(i, 0u32, 0u32)] }",
    ] {
        stage_rejected(input, Code::BatchBody);
    }
}

// ---- the lowering ----

#[test]
fn a_2d_handle_is_indexed_row_major_over_its_width_and_a_parameter_is_its_scalar() {
    let scratch = Scratch::new();
    let text = stage(
        "batch(b, \"lum\"); (w, h), [px: Stage<f32>, gain: Param<f32>], |x, y| -> f32 { px[(x, y)] * gain.get() }",
        &scratch,
    );
    assert!(!failed(&text), "{text}");
    assert!(text.contains("__gust_batch"), "{text}");
    let slang = scratch.slang();
    // The width is a scalar of the extent record, and the view is flat.
    assert!(slang.contains("par_for_w_px"), "{slang}");
    assert!(slang.contains("gain"), "{slang}");
    assert!(!slang.contains("get("), "{slang}");
}

#[test]
fn a_1d_handle_keeps_its_index() {
    let scratch = Scratch::new();
    let text = stage(
        "batch(b, \"s\"); n, [h: Stage<f32>], |i| -> f32 { h[i] * 2.0 }",
        &scratch,
    );
    assert!(!failed(&text), "{text}");
    let slang = scratch.slang();
    assert!(slang.contains("h[i]"), "{slang}");
    assert!(!slang.contains("par_for_w_h"), "{slang}");
}

#[test]
fn a_mixed_rank_use_of_one_handle_is_the_rank_error() {
    stage_rejected(
        "batch(b, \"s\"); (w, h), [px: Stage<f32>], |x, y| -> f32 { px[(x, y)] + px[x] }",
        Code::TaskIndexRank,
    );
}

// ---- an enum parameter (m14.s2e2b, D270) ----

const ENUM_BLOCK: &str = r#""shade", on(&device); |b| {
    let mode = b.param::<Mode>(Mode::Linear);
    let x = b.input::<u32>(8u32);
    let y = gust::gpu_task!(8u32, |i| -> u32 {
        let v: u32 = match mode.get() { Mode::Linear => x[i], Mode::Square => x[i] * x[i] };
        v
    });
    (mode, x, y)
}"#;

/// The words a user's enum hands the batch, as the derive's callback macro writes them.
const MODE_DEFINITION: &str = "# [repr (u32)] enum Mode { Square = 5u32 , Linear = 0u32 }";

#[test]
fn a_block_with_no_type_of_the_users_expands_in_one_step_as_before() {
    // The whole expansion, verbatim (captured from the macro after the trailing-comma fix; the base emitter writes the
    // same tokens for a block with no type of the user's): no hidden clause, no callback, no `enums`.
    let text = batch(BLOCK);
    assert_eq!(text, include_str!("batch_no_enum.golden").trim_end());
    // And a stage of it: the host function has the generics it had before enums (no trailing comma, no enum bound).
    let scratch = Scratch::new();
    let stage_text = stage(
        "batch(b, \"lum\"); (w, h), [px: Stage<f32>, gain: Param<f32>], |x, y| -> f32 { px[(x, y)] * gain.get() }",
        &scratch,
    );
    assert!(!failed(&stage_text), "{stage_text}");
    assert!(
        stage_text.contains("__gust_batch < '__gust_b , __GustD > ("),
        "{stage_text}"
    );
    for hidden in ["GpuEnum", "par_for_enum", "__gust_enum"] {
        assert!(!stage_text.contains(hidden), "{hidden}: {stage_text}");
    }
    assert!(!scratch.slang().contains("enum "), "{}", scratch.slang());
}

#[test]
fn a_block_with_an_enum_parameter_first_calls_the_callback_of_the_enum_and_step_two_checks_the_bound()
 {
    let text = batch(ENUM_BLOCK);
    assert!(!failed(&text), "{text}");
    assert!(text.contains("Mode ! (acc = [] ;"), "{text}");
    assert!(text.contains(":: gust :: gpu_batch"), "{text}");
    // The original tokens ride along for step two, which knows the kind of the type and checks it.
    assert!(text.contains("orig = {"), "{text}");
    assert!(!text.contains("__gust_enum_check"), "{text}");
    let resolved = batch(&format!(
        "@ enums [ {{ {MODE_DEFINITION} }} ] ; {ENUM_BLOCK}"
    ));
    assert!(!failed(&resolved), "{resolved}");
    assert!(
        resolved.contains("__gust_enum_check :: < Mode >"),
        "{resolved}"
    );
    assert!(!resolved.contains("__gust_struct_check"), "{resolved}");
}

#[test]
fn the_callback_chain_names_every_enum_and_a_primitive_is_not_one() {
    let text = batch(
        r#""s", on(&device); |b| {
            let a = b.param::<Mode>(Mode::Linear);
            let t = b.param::<types::Tint>(Tint::Warm);
            let g = b.param::<f32>(1.0);
            let v = b.param::<(u32, u32)>((1, 2));
            (a, t, g, v)
        }"#,
    );
    assert!(text.contains("Mode ! (acc = [] ;"), "{text}");
    assert!(text.contains("next = [{ types :: Tint }]"), "{text}");
    assert!(!text.contains("__gust_enum_check"), "{text}");
}

#[test]
fn step_two_gives_each_stage_the_enums_clause() {
    let text = batch(&format!(
        "@ enums [ {{ {MODE_DEFINITION} }} ] ; {ENUM_BLOCK}"
    ));
    assert!(!failed(&text), "{text}");
    assert!(text.contains("enums { # [repr (u32)] enum Mode"), "{text}");
    assert!(!text.contains("@ enums"), "{text}");
}

#[test]
fn two_enums_of_one_name_are_e1005() {
    batch_rejected(
        &format!("@ enums [ {{ {MODE_DEFINITION} }} {{ {MODE_DEFINITION} }} ] ; {ENUM_BLOCK}"),
        Code::BatchForm,
    );
}

#[test]
fn a_stage_with_an_enum_parameter_matches_on_its_words_in_the_kernel() {
    let scratch = Scratch::new();
    let text = stage(
        &format!(
            "batch(b, \"s\"); enums {{ {MODE_DEFINITION} }} 8u32, [x: Stage<u32>, mode: Param<Mode>], |i| -> u32 {{ \
             let v: u32 = match mode.get() {{ Mode::Linear => x[i], Mode::Square => x[i] * x[i] }}; v }}"
        ),
        &scratch,
    );
    assert!(!failed(&text), "{text}");
    let slang = scratch.slang();
    // The record carries the word; the kernel decodes it into the module's own copy, and the decoder compares the
    // word the definition gave (`Square` is 5, not its position).
    assert!(slang.contains("if ((word == uint(5)))"), "{slang}");
    assert!(slang.contains("return Mode::Square;"), "{slang}");
    assert!(slang.contains("par_for_enum_Mode"), "{slang}");
}

#[test]
fn an_enum_parameter_outside_a_match_is_still_a_parameter() {
    let scratch = Scratch::new();
    let text = stage(
        &format!(
            "batch(b, \"s\"); enums {{ {MODE_DEFINITION} }} 8u32, [x: Stage<u32>, mode: Param<Mode>], |i| -> u32 {{ \
             let m: Mode = mode.get(); let v: u32 = match m {{ Mode::Linear => x[i], Mode::Square => 2u32 }}; v }}"
        ),
        &scratch,
    );
    assert!(!failed(&text), "{text}");
}

#[test]
fn two_enums_that_differ_in_case_keep_two_decoders() {
    let scratch = Scratch::new();
    let text = stage(
        "batch(b, \"s\"); enums { # [repr (u32)] enum Mode { A = 0u32 , B = 1u32 } \
         # [repr (u32)] enum MODE { C = 3u32 , D = 4u32 } } 8u32, [x: Stage<u32>, m: Param<Mode>, u: Param<MODE>], \
         |i| -> u32 { let a: u32 = match m.get() { Mode::A => x[i], Mode::B => 2u32 }; \
         let c: u32 = match u.get() { MODE::C => a, MODE::D => 3u32 }; c }",
        &scratch,
    );
    assert!(!failed(&text), "{text}");
    let slang = scratch.slang();
    for name in ["par_for_enum_Mode", "par_for_enum_MODE"] {
        assert!(slang.contains(name), "{name}: {slang}");
    }
}

#[test]
fn a_stage_asserts_every_word_of_its_copy_against_the_type_the_parameter_names() {
    let scratch = Scratch::new();
    let text = stage(
        &format!(
            "batch(b, \"s\"); enums {{ {MODE_DEFINITION} }} 8u32, [x: Stage<u32>, mode: Param<types::Mode>, \
             again: Param<types::Mode>], |i| -> u32 {{ let v: u32 = match mode.get() {{ Mode::Linear => x[i], \
             Mode::Square => 1u32 }}; v }}"
        ),
        &scratch,
    );
    assert!(!failed(&text), "{text}");
    // One block for the one path (two parameters of it), a word per variant of the copy, and the exhaustive `match`.
    assert_eq!(text.matches("__gust_enum_variants").count(), 1, "{text}");
    for expected in [
        "assert ! (types :: Mode :: Square as :: core :: primitive :: u32 == 5u32)",
        "assert ! (types :: Mode :: Linear as :: core :: primitive :: u32 == 0u32)",
        "match value { types :: Mode :: Square => { } types :: Mode :: Linear => { } }",
    ] {
        assert!(text.contains(expected), "{expected} not in {text}");
    }
}

#[test]
fn a_parameter_that_names_none_of_the_enums_of_the_block_says_so() {
    let scratch = Scratch::new();
    let text = stage(
        &format!(
            "batch(b, \"s\"); enums {{ {MODE_DEFINITION} }} 8u32, [x: Stage<u32>, shade: Param<Shade>], \
             |i| -> u32 {{ x[i] }}"
        ),
        &scratch,
    );
    assert!(failed(&text), "{text}");
    assert_rendered_code(&text, Code::BatchForm);
    assert!(
        text.contains(
            "`Shade` is not the name of an enum the block's derives handed over (`Mode`)"
        ),
        "{text}"
    );
    // A primitive keeps its own text.
    let other = stage(
        &format!(
            "batch(b, \"s\"); enums {{ {MODE_DEFINITION} }} 8u32, [x: Stage<u32>, big: Param<u64>], \
             |i| -> u32 {{ x[i] }}"
        ),
        &Scratch::new(),
    );
    assert!(other.contains("a parameter a body cannot read"), "{other}");
}

#[test]
fn enums_that_differ_in_one_word_make_different_kernels() {
    let source = |square: u32| {
        format!(
            "batch(b, \"s\"); enums {{ # [repr (u32)] enum Mode {{ Square = {square}u32 , Linear = 0u32 }} }} 8u32, \
             [x: Stage<u32>, mode: Param<Mode>], |i| -> u32 {{ let v: u32 = match mode.get() {{ \
             Mode::Linear => x[i], Mode::Square => x[i] * x[i] }}; v }}"
        )
    };
    let (five, six) = (Scratch::new(), Scratch::new());
    let (text_five, text_six) = (stage(&source(5), &five), stage(&source(6), &six));
    assert!(!failed(&text_five) && !failed(&text_six));
    assert!(five.slang().contains("if ((word == uint(5)))"));
    assert!(six.slang().contains("if ((word == uint(6)))"));
    assert_ne!(five.slang(), six.slang());
    // The module's name carries the hash of the lowered kernel, so the artifact key moves with the word.
    assert_ne!(text_five, text_six);
    let module = |text: &str| {
        text.split("mod __gust_pf_")
            .nth(1)
            .and_then(|rest| rest.split_whitespace().next())
            .map(str::to_owned)
    };
    assert_ne!(module(&text_five), module(&text_six));
}

// ---- an enum stored as an element (m14.s2e2c, D275) ----

/// An enum with no variant whose word is 0.
const SHADE_DEFINITION: &str = "# [repr (u32)] enum Shade { Dim = 2u32 , Lit = 5u32 }";

const ELEMENT_BLOCK: &str = r#""shade", on(&device); |b| {
    let modes = b.input::<Mode>(8u32);
    let next = gust::gpu_task!(8u32, |i| -> Mode {
        match modes[i] { Mode::Linear => Mode::Square, Mode::Square => Mode::Linear }
    });
    (modes, next)
}"#;

#[test]
fn an_input_and_a_result_of_enum_type_are_collected_like_a_parameter() {
    let text = batch(ELEMENT_BLOCK);
    assert!(!failed(&text), "{text}");
    // One callback for the one enum, however many places name it, and one bound check in step two.
    assert!(text.contains("Mode ! (acc = [] ;"), "{text}");
    assert_eq!(text.matches("Mode ! (").count(), 1, "{text}");
    let resolved = batch(&format!(
        "@ enums [ {{ {MODE_DEFINITION} }} ] ; {ELEMENT_BLOCK}"
    ));
    assert!(!failed(&resolved), "{resolved}");
    assert_eq!(
        resolved.matches("__gust_enum_check ::").count(),
        1,
        "{resolved}"
    );
    // A numeric element is not an enum.
    let numeric = batch(
        r#""s", on(&device); |b| { let a = b.input::<f32>(4u32); let c = b.input::<Vec4>(4u32);
            let d = gust::gpu_task!(4u32, |i| -> u32 { 0u32 }); (a, c, d) }"#,
    );
    assert!(!numeric.contains("__gust_enum_check"), "{numeric}");
}

#[test]
fn a_stage_reads_an_enum_view_through_the_one_decoder_and_stores_the_word() {
    let scratch = Scratch::new();
    let text = stage(
        &format!(
            "batch(b, \"s\"); enums {{ {MODE_DEFINITION} }} 8u32, [x: Stage<Mode>], |i| -> Mode {{ \
             match x[i] {{ Mode::Linear => Mode::Square, Mode::Square => Mode::Linear }} }}"
        ),
        &scratch,
    );
    assert!(!failed(&text), "{text}");
    let slang = scratch.slang();
    // The buffers are words, a load decodes through the decoder the parameters use, and the result is stored as its word.
    assert!(slang.contains("StructuredBuffer<uint> x"), "{slang}");
    assert!(slang.contains("par_for_enum_Mode(x["), "{slang}");
    assert!(slang.contains("uint(par_for_enum_result)"), "{slang}");
    assert!(slang.contains("if ((word == uint(5)))"), "{slang}");
    // The handle of the stage is the enum's again, and the view is handed over as its words.
    assert!(text.contains("retype :: < Mode >"), "{text}");
    assert!(text.contains("x . words ()"), "{text}");
}

#[test]
fn a_two_dimensional_enum_view_decodes_its_loads() {
    let scratch = Scratch::new();
    let text = stage(
        &format!(
            "batch(b, \"s\"); enums {{ {MODE_DEFINITION} }} (w, h), [g: Stage<Mode>], |x, y| -> u32 {{ \
             let v: u32 = match g[(x, y)] {{ Mode::Linear => x, Mode::Square => y }}; v }}"
        ),
        &scratch,
    );
    assert!(!failed(&text), "{text}");
    let slang = scratch.slang();
    assert!(slang.contains("par_for_enum_Mode(g["), "{slang}");
    assert!(slang.contains("par_for_w_g"), "{slang}");
}

#[test]
fn elements_that_differ_in_one_word_make_different_kernels() {
    let source = |square: u32| {
        format!(
            "batch(b, \"s\"); enums {{ # [repr (u32)] enum Mode {{ Square = {square}u32 , Linear = 0u32 }} }} 8u32, \
             [x: Stage<Mode>], |i| -> Mode {{ match x[i] {{ Mode::Linear => Mode::Square, Mode::Square => Mode::Linear }} }}"
        )
    };
    let (five, six) = (Scratch::new(), Scratch::new());
    let (text_five, text_six) = (stage(&source(5), &five), stage(&source(6), &six));
    assert!(!failed(&text_five) && !failed(&text_six));
    assert_ne!(five.slang(), six.slang());
    assert_ne!(text_five, text_six);
}

#[test]
fn an_enum_element_without_a_word_of_zero_is_e1012_at_the_element_type() {
    // An input, a result type and a stage's view each carry the rule; a parameter of the same enum does not.
    let input = format!(
        "@ enums [ {{ {SHADE_DEFINITION} }} ] ; \"s\", on(&device); |b| {{ let x = b.input::<Shade>(4u32); x }}"
    );
    batch_rejected(&input, Code::BatchEnumNoZero);
    let result = format!(
        "@ enums [ {{ {SHADE_DEFINITION} }} ] ; \"s\", on(&device); |b| {{ \
         let x = gust::gpu_task!(4u32, |i| -> Shade {{ Shade::Dim }}); x }}"
    );
    batch_rejected(&result, Code::BatchEnumNoZero);
    stage_rejected(
        &format!(
            "batch(b, \"s\"); enums {{ {SHADE_DEFINITION} }} 8u32, [x: Stage<Shade>], |i| -> u32 {{ 0u32 }}"
        ),
        Code::BatchEnumNoZero,
    );
    let parameter = batch(&format!(
        "@ enums [ {{ {SHADE_DEFINITION} }} ] ; \"s\", on(&device); |b| {{ let p = b.param::<Shade>(Shade::Dim); p }}"
    ));
    assert!(!failed(&parameter), "{parameter}");
}

#[test]
fn an_enum_in_place_target_loads_through_the_decoder_and_stores_the_encoded_word() {
    let scratch = Scratch::new();
    let text = stage(
        &format!(
            "batch(b, \"s\"); enums {{ {MODE_DEFINITION} }} &mut t, [t: &mut Stage<Mode>], |i| {{ \
             t[i] = match t[i] {{ Mode::Linear => Mode::Square, Mode::Square => Mode::Linear }}; }}"
        ),
        &scratch,
    );
    assert!(!failed(&text), "{text}");
    let slang = scratch.slang();
    // The target is a buffer of words, the load decodes and the store writes the word of the value.
    assert!(slang.contains("RWStructuredBuffer<uint> t"), "{slang}");
    assert!(slang.contains("par_for_enum_Mode(t["), "{slang}");
    assert!(slang.contains("uint(par_for_enum_store)"), "{slang}");
    assert!(text.contains("t . words ()"), "{text}");
}

#[test]
fn a_two_dimensional_enum_target_is_still_the_rank_error() {
    stage_rejected(
        &format!(
            "batch(b, \"s\"); enums {{ {MODE_DEFINITION} }} &mut t, [t: &mut Stage<Mode>], |i| {{ \
             t[(i, i)] = Mode::Linear; }}"
        ),
        Code::TaskIndexRank,
    );
}

#[test]
fn a_compound_assignment_to_an_enum_target_is_e0122() {
    stage_rejected(
        &format!(
            "batch(b, \"s\"); enums {{ {MODE_DEFINITION} }} &mut t, [t: &mut Stage<Mode>], |i| {{ \
             t[i] += Mode::Linear; }}"
        ),
        Code::EnumShape,
    );
}

#[test]
fn an_atomic_on_an_enum_target_is_e0122() {
    stage_rejected(
        &format!(
            "batch(b, \"s\"); enums {{ {MODE_DEFINITION} }} &mut t, [t: &mut Stage<Mode>], |i| {{ \
             atomic_add(&mut t[i], 1u32); }}"
        ),
        Code::EnumShape,
    );
}

#[test]
fn an_enum_target_without_a_word_of_zero_is_e1012() {
    stage_rejected(
        &format!(
            "batch(b, \"s\"); enums {{ {SHADE_DEFINITION} }} &mut t, [t: &mut Stage<Shade>], |i| {{ \
             t[i] = Shade::Dim; }}"
        ),
        Code::BatchEnumNoZero,
    );
}

#[test]
fn a_host_slice_of_enums_is_refused_like_every_host_slice() {
    let slice = stage(
        &format!(
            "batch(b, \"s\"); enums {{ {MODE_DEFINITION} }} 8u32, [m: &[Mode]], |i| -> u32 {{ 0u32 }}"
        ),
        &Scratch::new(),
    );
    assert!(failed(&slice), "{slice}");
    assert_rendered_code(&slice, Code::BatchForm);
    assert!(slice.contains("arrives in a later release"), "{slice}");
}

#[test]
fn a_target_that_differs_in_one_word_makes_a_different_kernel() {
    let source = |square: u32| {
        format!(
            "batch(b, \"s\"); enums {{ # [repr (u32)] enum Mode {{ Square = {square}u32 , Linear = 0u32 }} }} \
             &mut t, [t: &mut Stage<Mode>], |i| {{ t[i] = Mode::Square; }}"
        )
    };
    let (five, six) = (Scratch::new(), Scratch::new());
    let (text_five, text_six) = (stage(&source(5), &five), stage(&source(6), &six));
    assert!(!failed(&text_five) && !failed(&text_six), "{text_five}");
    assert_ne!(five.slang(), six.slang());
    assert_ne!(text_five, text_six);
}

#[test]
fn an_enum_handle_is_no_operand_of_a_library_op() {
    batch_rejected(
        &format!(
            "@ enums [ {{ {MODE_DEFINITION} }} ] ; \"s\", on(&device); |b| {{ \
             let x = b.input::<Mode>(4u32); let n = gust::sum(&x); (x, n) }}"
        ),
        Code::BatchOpForm,
    );
}

#[test]
fn a_store_to_an_enum_capture_is_still_the_write_error() {
    stage_rejected(
        &format!(
            "batch(b, \"s\"); enums {{ {MODE_DEFINITION} }} 8u32, [x: Stage<Mode>], |i| -> u32 {{ \
             x[i] = Mode::Linear; 0u32 }}"
        ),
        Code::TaskWrite,
    );
}

#[test]
fn a_parameter_and_an_element_load_call_the_one_decoder_whose_last_variant_is_the_fallback() {
    let scratch = Scratch::new();
    let text = stage(
        &format!(
            "batch(b, \"s\"); enums {{ {MODE_DEFINITION} }} 8u32, [x: Stage<Mode>, mode: Param<Mode>], |i| -> u32 {{ \
             let a: u32 = match mode.get() {{ Mode::Linear => 1u32, Mode::Square => 2u32 }}; \
             let b: u32 = match x[i] {{ Mode::Linear => 10u32, Mode::Square => 20u32 }}; a + b }}"
        ),
        &scratch,
    );
    assert!(!failed(&text), "{text}");
    let slang = scratch.slang();
    // One decoder serves the parameter and the element load: defined once, called from both places.
    for module in slang
        .split("// Generated by GUST")
        .filter(|module| !module.trim().is_empty())
    {
        assert_eq!(
            module.matches("par_for_enum_Mode(uint word)").count(),
            1,
            "{module}"
        );
        assert!(module.contains("par_for_enum_Mode(x["), "{module}");
        assert!(
            module.contains("par_for_enum_Mode(__gust_ext.mode)"),
            "{module}"
        );
    }
    // The decoder compares the earlier variants' words only (`Square` is 5); the last variant (`Linear`, word 0) is
    // what every other word gives, on a parameter and on an element alike: it has no comparison of its own.
    assert!(slang.contains("if ((word == uint(5)))"), "{slang}");
    assert!(!slang.contains("word == uint(0)"), "{slang}");
    assert!(slang.contains("return Mode::Linear;"), "{slang}");
}

#[test]
fn a_user_struct_as_an_input_calls_the_callback_of_the_type() {
    // D275 (review finding S4), settled by D279: a struct of the user's as `b.input::<Particle>(n)` is a type step one
    // cannot tell from an enum, so it calls the type's own macro, which a `#[derive(GpuStruct)]` struct has (a struct that
    // no derive handed over has none: rustc says "cannot find macro `Particle`"). The kind is the derive's.
    let text = batch(r#""s", on(&device); |b| { let p = b.input::<Particle>(4u32); p }"#);
    assert!(text.contains("Particle ! (acc = [] ;"), "{text}");
    assert!(!text.contains("__gust_enum_check"), "{text}");
}

// ---- counted stages (D278) ----

#[test]
fn a_counted_stage_has_a_linear_index_over_a_two_dimensional_grid_and_an_args_kernel() {
    let scratch = Scratch::new();
    let text = stage(
        "batch(b, \"s\"); count(n); 8u32, [n: Stage<u32>, src: Stage<f32>], |i| -> f32 { src[i] }",
        &scratch,
    );
    assert!(!failed(&text), "{text}");
    // The stage is sealed through the counted form, over the pair of kernels.
    assert!(text.contains("finish_counted"), "{text}");
    assert!(text.contains("require_count"), "{text}");
    assert!(text.contains("run_args"), "{text}");
    let slang = scratch.slang();
    // The counted kernel: the row is the linear index over the grid, clamped by the count and the capacity.
    assert!(slang.contains("65535"), "{slang}");
    assert!(slang.contains("min("), "{slang}");
    // The args kernel writes three words.
    assert!(
        slang.matches("65535").count() >= 4,
        "the grid is clamped in the args kernel too: {slang}"
    );
}

#[test]
fn an_uncounted_stage_has_no_args_kernel() {
    let scratch = Scratch::new();
    let text = stage(
        "batch(b, \"s\"); 8u32, [src: Stage<f32>], |i| -> f32 { src[i] }",
        &scratch,
    );
    assert!(!failed(&text), "{text}");
    assert!(
        !text.contains("finish_counted") && !text.contains("run_args"),
        "{text}"
    );
    assert!(!scratch.slang().contains("65535"));
}

#[test]
fn count_outside_a_batch_is_e1013() {
    stage_rejected(
        "count(n); 8u32, [n: &[u32], src: &[f32]], |i| -> f32 { src[i] }",
        Code::BatchCount,
    );
    stage_rejected(
        "batch(b, \"s\"); count(n); count(m); 8u32, [n: Stage<u32>, src: Stage<f32>], |i| -> f32 { src[i] }",
        Code::BatchCount,
    );
}

#[test]
fn a_counted_two_dimensional_stage_or_a_tall_workgroup_is_e1014() {
    stage_rejected(
        "batch(b, \"s\"); count(n); (4u32, 4u32), [n: Stage<u32>, src: Stage<f32>], |x, y| -> f32 { src[(x, y)] }",
        Code::BatchCountBody,
    );
    stage_rejected(
        "batch(b, \"s\"); workgroup_size(8, 8, 1); count(n); 8u32, [n: Stage<u32>, src: Stage<f32>], |i| -> f32 { src[i] }",
        Code::BatchCountBody,
    );
}

#[test]
fn a_count_that_is_not_a_u32_handle_the_stage_only_reads_is_e1015() {
    // A handle of another element type, and the stage's own target.
    stage_rejected(
        "batch(b, \"s\"); count(n); 8u32, [n: Stage<f32>, src: Stage<f32>], |i| -> f32 { src[i] }",
        Code::BatchCountHandle,
    );
    stage_rejected(
        "batch(b, \"s\"); count(t); &mut t, [t: &mut Stage<u32>], |i| { t[i] = 1u32; }",
        Code::BatchCountHandle,
    );
    // In a block, a name that is not a handle (a parameter) is refused at the name.
    batch_rejected(
        r#""s", on(&device); |b| { let p = b.param::<u32>(2); let v = b.input::<u32>(8u32); gust::gpu_task!(count(p); 8u32, |i| -> u32 { v[i] }); v }"#,
        Code::BatchCountHandle,
    );
}

#[test]
fn a_block_gives_a_counted_stage_the_count_handle_it_names() {
    let text = batch(
        r#""s", on(&device); |b| { let n = b.input::<u32>(1u32); let v = b.input::<u32>(8u32); let o = gust::gpu_task!(count(n); 8u32, |i| -> u32 { v[i] }); o }"#,
    );
    assert!(!failed(&text), "{text}");
    assert!(text.contains("count (n) ;"), "{text}");
    assert!(text.contains("n : Stage < u32 >"), "{text}");
}

// ---- a struct stored as an element (m14.s2s part b, D279) ----

/// How many bindings of `declaration` the Slang module of the stage's own kernel declares (a stage writes one module
/// per kernel, the args kernel of a counted stage first, and `Scratch::slang` joins them).
fn bindings(slang: &str, declaration: &str) -> usize {
    slang
        .split("// Generated by GUST")
        .find(|module| module.contains("StructuredBuffer<Row>") && !module.contains("run_args"))
        .unwrap_or_default()
        .matches(declaration)
        .count()
}

/// The definition a `#[derive(GpuStruct)]` struct hands over, as the derive's callback macro writes it.
const ROW_DEFINITION: &str =
    "struct Row { pos : Vec2 , life : f32 , flags : u32 , _pad0 : u32 , _pad1 : u32 }";

const ROW_BLOCK: &str = r#""rows", on(&device); |b| {
    let rows = b.input::<Row>(8u32);
    let life = gust::gpu_task!(8u32, |i| -> f32 { rows[i].life });
    (rows, life)
}"#;

#[test]
fn a_struct_input_calls_the_callback_and_step_two_checks_the_marker_and_the_fields() {
    let text = batch(ROW_BLOCK);
    assert!(!failed(&text), "{text}");
    assert!(text.contains("Row ! (acc = [] ;"), "{text}");
    assert!(!text.contains("__gust_struct_check"), "{text}");
    let resolved = batch(&format!("@ enums [ {{ {ROW_DEFINITION} }} ] ; {ROW_BLOCK}"));
    assert!(!failed(&resolved), "{resolved}");
    // The marker bound, then every field of the definition named and typed as its name stands for.
    assert!(
        resolved.contains("__gust_struct_check :: < Row >"),
        "{resolved}"
    );
    assert!(
        resolved.contains("let Row { pos , life , flags , _pad0 , _pad1 } = value"),
        "{resolved}"
    );
    assert!(
        resolved.contains("let _ : :: gust :: math :: Vec2 = pos"),
        "{resolved}"
    );
    assert!(
        resolved.contains("let _ : :: core :: primitive :: f32 = life"),
        "{resolved}"
    );
    assert!(!resolved.contains("__gust_enum_check"), "{resolved}");
    // The hidden clause carries the struct into the stages.
    assert!(resolved.contains("enums { struct Row"), "{resolved}");
}

#[test]
fn a_stage_over_struct_rows_declares_the_struct_and_reaches_the_users_type() {
    let scratch = Scratch::new();
    let text = stage(
        &format!(
            "batch(b, \"s\"); enums {{ {ROW_DEFINITION} }} 8u32, [rows: Stage<Row>], |i| -> f32 {{ rows[i].life }}"
        ),
        &scratch,
    );
    assert!(!failed(&text), "{text}");
    // The kernel sees the struct as a buffer element, and no word, decoder or retype is involved.
    let slang = scratch.slang();
    assert!(slang.contains("struct Row"), "{slang}");
    assert!(slang.contains("StructuredBuffer<Row> rows"), "{slang}");
    assert!(!text.contains("words ()"), "{text}");
    assert!(!text.contains("retype"), "{text}");
    // The Rust side of the module is the user's own type, reached from the module (a copy would be another type).
    assert!(text.contains("use super :: Row ;"), "{text}");
    assert!(text.contains("Stage < super :: Row"), "{text}");
    assert!(!text.contains("pub struct Row"), "{text}");
}

#[test]
fn a_struct_result_is_a_struct_literal_stored_whole() {
    let scratch = Scratch::new();
    let text = stage(
        &format!(
            "batch(b, \"s\"); enums {{ {ROW_DEFINITION} }} 8u32, [rows: Stage<Row>], |i| -> Row {{ \
             Row {{ pos: rows[i].pos, life: rows[i].life * 0.5f32, flags: rows[i].flags, _pad0: 0u32, _pad1: 0u32 }} }}"
        ),
        &scratch,
    );
    assert!(!failed(&text), "{text}");
    let slang = scratch.slang();
    assert!(slang.contains("RWStructuredBuffer<Row>"), "{slang}");
    assert!(slang.contains("__gust_struct_1.life = "), "{slang}");
    // The rows are two bindings, one read and one written, however many fields the struct has.
    assert_eq!(bindings(&slang, "StructuredBuffer<"), 2, "{slang}");
}

#[test]
fn a_counted_stage_over_a_struct_target_is_one_binding_for_the_rows_and_one_for_the_count() {
    let scratch = Scratch::new();
    let text = stage(
        &format!(
            "batch(b, \"s\"); enums {{ {ROW_DEFINITION} }} count(n); &mut t, [n: Stage<u32>, t: &mut Stage<Row>], |i| {{ \
             t[i].flags = 1u32; }}"
        ),
        &scratch,
    );
    assert!(!failed(&text), "{text}");
    let slang = scratch.slang();
    // One in-place struct binding (not one per field), and the count as the one added binding.
    assert_eq!(bindings(&slang, "StructuredBuffer<Row>"), 1, "{slang}");
    assert!(slang.contains("StructuredBuffer<uint> n"), "{slang}");
}

#[test]
fn a_counted_stage_gathers_whole_struct_rows_by_an_index_handle() {
    // m14.s2s2: `rows[idx[i]]` is a struct read at a computed index and `-> Row` under `count(n)` is a counted struct
    // result; the stage is four bindings (rows, index, count, result) whatever the fields.
    let scratch = Scratch::new();
    let text = stage(
        &format!(
            "batch(b, \"s\"); enums {{ {ROW_DEFINITION} }} count(n); 8u32, \
             [n: Stage<u32>, idx: Stage<u32>, rows: Stage<Row>], |i| -> Row {{ rows[idx[i]] }}"
        ),
        &scratch,
    );
    assert!(!failed(&text), "{text}");
    let slang = scratch.slang();
    assert!(slang.contains("RWStructuredBuffer<Row>"), "{slang}");
    assert!(slang.contains("rows[idx[i]]"), "{slang}");
    assert_eq!(bindings(&slang, "StructuredBuffer<Row>"), 2, "{slang}");
    assert_eq!(bindings(&slang, "StructuredBuffer<uint>"), 2, "{slang}");
}

#[test]
fn a_counted_stage_gathers_a_field_built_struct_row_by_an_index_handle() {
    let scratch = Scratch::new();
    let text = stage(
        &format!(
            "batch(b, \"s\"); enums {{ {ROW_DEFINITION} }} count(n); 8u32, \
             [n: Stage<u32>, idx: Stage<u32>, rows: Stage<Row>], |i| -> Row {{ \
             Row {{ pos: rows[idx[i]].pos, life: rows[idx[i]].life * 0.5f32, flags: rows[idx[i]].flags, \
             _pad0: 0u32, _pad1: 0u32 }} }}"
        ),
        &scratch,
    );
    assert!(!failed(&text), "{text}");
    let slang = scratch.slang();
    assert!(slang.contains("rows[idx[i]].life"), "{slang}");
}

#[test]
fn an_in_place_target_of_structs_stores_a_field_or_the_whole_element() {
    let scratch = Scratch::new();
    let text = stage(
        &format!(
            "batch(b, \"s\"); enums {{ {ROW_DEFINITION} }} &mut t, [t: &mut Stage<Row>], |i| {{ \
             t[i].life = t[i].life * 0.5f32; t[i].flags += 1u32; \
             t[i] = Row {{ pos: t[i].pos, life: t[i].life, flags: t[i]._pad0, _pad0: t[i].flags, _pad1: 0u32 }}; }}"
        ),
        &scratch,
    );
    assert!(!failed(&text), "{text}");
    let slang = scratch.slang();
    assert!(slang.contains("RWStructuredBuffer<Row> t"), "{slang}");
    assert!(slang.contains("t[i].life"), "{slang}");
    // The whole element is stored from a temporary built first, so a swap of two fields reads the old values.
    assert!(
        slang.contains("__gust_struct_3.flags = t[i]._pad0;"),
        "{slang}"
    );
    assert!(slang.contains("t[i] = __gust_struct_3;"), "{slang}");
    // An in-place target is one binding.
    assert_eq!(bindings(&slang, "StructuredBuffer<"), 1, "{slang}");
}

#[test]
fn rows_that_differ_in_one_field_make_different_kernels() {
    let source = |field: &str| {
        format!(
            "batch(b, \"s\"); enums {{ struct Row {{ pos : Vec2 , {field} : f32 , flags : u32 , _pad0 : u32 , _pad1 : u32 }} }} \
             8u32, [rows: Stage<Row>], |i| -> u32 {{ rows[i].flags }}"
        )
    };
    let (one, two) = (Scratch::new(), Scratch::new());
    let (text_one, text_two) = (stage(&source("life"), &one), stage(&source("mass"), &two));
    assert!(!failed(&text_one) && !failed(&text_two), "{text_one}");
    assert_ne!(one.slang(), two.slang());
    // The module's name carries the hash of the lowered kernel, so the artifact key moves with a field's name.
    assert_ne!(text_one, text_two);
    let module = |text: &str| {
        text.split("mod __gust_pf_")
            .nth(1)
            .and_then(|rest| rest.split_whitespace().next())
            .map(str::to_owned)
    };
    assert!(module(&text_one).is_some(), "{text_one}");
    assert_ne!(module(&text_one), module(&text_two));
    // A retyped field and a reordered pair of fields are each another struct, so another kernel and another module.
    let with_definition = |definition: &str, scratch: &Scratch| {
        stage(
            &format!(
                "batch(b, \"s\"); enums {{ {definition} }} 8u32, [rows: Stage<Row>], |i| -> u32 {{ rows[i]._pad0 }}"
            ),
            scratch,
        )
    };
    let (base, retype, swapped) = (Scratch::new(), Scratch::new(), Scratch::new());
    let text_base = with_definition(ROW_DEFINITION, &base);
    let text_retype = with_definition(
        "struct Row { pos : Vec2 , life : f32 , flags : i32 , _pad0 : u32 , _pad1 : u32 }",
        &retype,
    );
    let text_swapped = with_definition(
        "struct Row { pos : Vec2 , flags : u32 , life : f32 , _pad0 : u32 , _pad1 : u32 }",
        &swapped,
    );
    for text in [&text_base, &text_retype, &text_swapped] {
        assert!(!failed(text), "{text}");
    }
    assert_ne!(base.slang(), retype.slang());
    assert_ne!(base.slang(), swapped.slang());
    assert_ne!(module(&text_base), module(&text_retype));
    assert_ne!(module(&text_base), module(&text_swapped));
}

#[test]
fn the_slang_struct_lists_the_fields_in_the_order_of_the_definition() {
    // The layout the GPU sees is the order the fields are declared in, the order of the user's `#[repr(C)]` struct.
    let scratch = Scratch::new();
    let text = stage(
        &format!(
            "batch(b, \"s\"); enums {{ {ROW_DEFINITION} }} 8u32, [rows: Stage<Row>], |i| -> u32 {{ rows[i].flags }}"
        ),
        &scratch,
    );
    assert!(!failed(&text), "{text}");
    let slang = scratch.slang();
    let declared = slang
        .split("struct Row")
        .nth(1)
        .and_then(|rest| rest.split('}').next())
        .unwrap_or_default();
    let positions: Vec<Option<usize>> = ["pos", "life", "flags", "_pad0", "_pad1"]
        .iter()
        .map(|field| declared.find(&format!(" {field};")))
        .collect();
    assert!(
        positions.iter().all(Option::is_some) && positions.is_sorted(),
        "{declared}"
    );
}

#[test]
fn a_struct_handle_is_no_operand_of_a_library_op() {
    batch_rejected(
        &format!(
            "@ enums [ {{ {ROW_DEFINITION} }} ] ; \"s\", on(&device); |b| {{ \
             let x = b.input::<Row>(4u32); let n = gust::sum(&x); (x, n) }}"
        ),
        Code::BatchStructOperand,
    );
}

#[test]
fn the_refusal_of_a_struct_operand_names_the_form_that_compacts_rows() {
    // m14.s2s2: `compact` takes flags, so its message says what to write; the other ops keep their own text.
    let refused = |call: &str| {
        let text = batch(&format!(
            "@ enums [ {{ {ROW_DEFINITION} }} ] ; \"s\", on(&device); |b| {{ \
             let x = b.input::<Row>(4u32); let n = {call}; (x, n) }}"
        ));
        assert!(failed(&text), "{text}");
        assert_rendered_code(&text, Code::BatchStructOperand);
        text
    };
    let compact = refused("gust::compact(&x)");
    for part in [
        "the operand of `compact` is a buffer of `u32` flags",
        "build the flags in a stage",
        "gather the rows in a counted stage",
        "count(n); CAP, |i| -> Row { rows[idx[i]] }",
    ] {
        assert!(compact.contains(part), "`{part}` missing from: {compact}");
    }
    let sum = refused("gust::sum(&x)");
    assert!(
        sum.contains("an op over rows is not in this release"),
        "{sum}"
    );
    assert!(!sum.contains("counted stage"), "{sum}");
}

#[test]
fn a_struct_is_no_parameter() {
    stage_rejected(
        &format!(
            "batch(b, \"s\"); enums {{ {ROW_DEFINITION} }} 8u32, [p: Param<Row>], |i| -> u32 {{ 0u32 }}"
        ),
        Code::BatchStructParam,
    );
}

#[test]
fn a_struct_written_with_two_paths_in_one_stage_is_refused() {
    stage_rejected(
        &format!(
            "batch(b, \"s\"); enums {{ {ROW_DEFINITION} }} 8u32, [a: Stage<Row>, c: Stage<rows::Row>], |i| -> u32 {{ \
             a[i].flags + c[i].flags }}"
        ),
        Code::BatchForm,
    );
}

#[test]
fn a_struct_and_an_enum_of_one_name_are_refused() {
    batch_rejected(
        &format!(
            "@ enums [ {{ {ROW_DEFINITION} }} {{ # [repr (u32)] enum Row {{ A = 0u32 }} }} ] ; {ROW_BLOCK}"
        ),
        Code::BatchForm,
    );
}

#[test]
fn a_struct_as_the_count_of_a_stage_is_still_the_count_error() {
    stage_rejected(
        &format!(
            "batch(b, \"s\"); enums {{ {ROW_DEFINITION} }} count(rows); 8u32, [rows: Stage<Row>], |i| -> u32 {{ \
             rows[i].flags }}"
        ),
        Code::BatchCountHandle,
    );
}

// ---- the scatter stage (m14.s2sc) ----

/// A scatter stage over `body`, with one target `out` and the index list `dst`.
fn scatter_stage(body: &str) -> String {
    format!(
        "batch(b, \"s\"); 8u32, scatter(&mut out), [dst: Stage<u32>, src: Stage<u32>, out: &mut Stage<u32>], \
         |i| {{ {body} }}"
    )
}

#[test]
fn a_scatter_stage_lowers_to_one_store_at_the_computed_place() {
    let scratch = Scratch::new();
    let text = stage(&scatter_stage("out[dst[i]] = src[i];"), &scratch);
    assert!(!failed(&text), "{text}");
    let slang = scratch.slang();
    assert!(slang.contains("RWStructuredBuffer<uint>"), "{slang}");
    assert!(slang.contains("out[dst[i]] = src[i];"), "{slang}");
}

#[test]
fn a_scatter_stage_that_stores_on_some_paths_only_is_accepted() {
    for body in [
        "if src[i] > 1u32 { out[dst[i]] = src[i]; }",
        "if src[i] > 1u32 { out[dst[i]] = src[i]; } else { out[i] = 0u32; }",
        "out[dst[i]] = src[i]; if src[i] > 1u32 { return; }",
    ] {
        let scratch = Scratch::new();
        let text = stage(&scatter_stage(body), &scratch);
        assert!(!failed(&text), "{body}\n{text}");
    }
}

#[test]
fn a_scatter_stage_marker_is_not_in_the_slang() {
    // R2: the marker that carries the stage name to the CPU twin is not Slang (the precompiled manifest of the lane
    // shows that every untouched kernel kept its key).
    let scratch = Scratch::new();
    let text = stage(&scatter_stage("out[dst[i]] = src[i];"), &scratch);
    assert!(!failed(&text), "{text}");
    assert!(!scratch.slang().contains("__gust_scatter_stage"));
}

#[test]
fn scatter_refusals_carry_their_codes() {
    let cases: [(&str, Code); 6] = [
        ("out[dst[i]] += src[i];", Code::BatchScatterStore),
        (
            "out[dst[i]] = src[i]; out[i] = 0u32;",
            Code::BatchScatterStore,
        ),
        (
            "for k in 0..2u32 { out[k] = src[i]; }",
            Code::BatchScatterStore,
        ),
        ("let v = out[i]; out[dst[i]] = v;", Code::TaskInPlaceRead),
        ("let v = src[i];", Code::BatchScatterForm),
        (
            "{ out[dst[i]] = src[i]; } out[i] = 1u32;",
            Code::BatchScatterStore,
        ),
    ];
    for (body, code) in cases {
        stage_rejected(&scatter_stage(body), code);
    }
}

#[test]
fn scatter_form_errors() {
    for (input, code) in [
        // a result type on a scatter stage
        (
            "batch(b, \"s\"); 8u32, scatter(&mut out), [dst: Stage<u32>, out: &mut Stage<u32>], |i| -> u32 { out[dst[i]] = 1u32; 0u32 }",
            Code::BatchScatterForm,
        ),
        // two dimensions
        (
            "batch(b, \"s\"); (4u32, 4u32), scatter(&mut out), [dst: Stage<u32>, out: &mut Stage<u32>], |x, y| { out[dst[(x, y)]] = 1u32; }",
            Code::BatchScatterForm,
        ),
        // the target is not in the list of entries
        (
            "batch(b, \"s\"); 8u32, scatter(&mut out), [dst: Stage<u32>], |i| { out[dst[i]] = 1u32; }",
            Code::BatchScatterForm,
        ),
        // an empty list
        (
            "batch(b, \"s\"); 8u32, scatter(), [dst: Stage<u32>], |i| { }",
            Code::BatchScatterForm,
        ),
        // the same target twice
        (
            "batch(b, \"s\"); 8u32, scatter(&mut out, &mut out), [dst: Stage<u32>, out: &mut Stage<u32>], |i| { out[dst[i]] = 1u32; }",
            Code::BatchScatterForm,
        ),
    ] {
        stage_rejected(input, code);
    }
}

#[test]
fn a_scatter_target_that_is_no_name_is_refused() {
    stage_rejected(
        "batch(b, \"s\"); 8u32, scatter(&mut 3), [dst: Stage<u32>], |i| { }",
        Code::BatchScatterForm,
    );
}

#[test]
fn a_module_kernel_that_takes_a_scatter_target_is_refused_whatever_its_attributes_say() {
    // The marker a stage's kernel carries is a doc attribute, which a user can write too: the refusal is decided by
    // who expands the kernel (a module), not by the marker.
    for attributes in [
        "",
        "#[doc = \"__gust_scatter_stage:x\"]",
        "#[doc = \"__gust_scatter_stage:\"]",
    ] {
        let source = format!(
            "mod place {{ {attributes} #[kernel(shape = grid)] pub fn store(id: SV_DispatchThreadID, mut out: ScatterMut<u32>) {{ out[id.x] = id.x; }} }}"
        );
        let module: syn::ItemMod = crate::diagnostics::testing::parse_str(&source).unwrap();
        let error =
            crate::expand::expand_with_directories(module, None, None, None).expect_err(&source);
        crate::diagnostics::testing::assert_code(&error, Code::BatchScatterForm);
    }
}

// ---- the atomic stage (m14.s2sa) ----

/// An atomic stage over `body`, with one target `counts` and the handles `key` and `val`.
fn atomic_stage(body: &str) -> String {
    format!(
        "batch(b, \"s\"); 8u32, atomic(&mut counts), [key: Stage<u32>, val: Stage<u32>, counts: &mut Stage<u32>], \
         |i| {{ {body} }}"
    )
}

#[test]
fn an_atomic_stage_lowers_to_an_atomic_call_at_the_computed_index() {
    // The kernel is the one a `#[gpu_module]` kernel with the same body has: the target is an atomic buffer
    // (`Atomic<uint>` element) and the call is the method of its cell.
    let scratch = Scratch::new();
    let text = stage(
        &atomic_stage("atomic_add(&mut counts[key[i]], 1u32);"),
        &scratch,
    );
    assert!(!failed(&text), "{text}");
    let slang = scratch.slang();
    assert!(
        slang.contains("RWStructuredBuffer<Atomic<uint>> counts"),
        "{slang}"
    );
    assert!(slang.contains("counts[key[i]].add(uint(1))"), "{slang}");
    // No scatter marks: the target is a plain buffer on the CPU twin.
    assert!(!text.contains("ScatterMut"), "{text}");
    assert!(!text.contains("__gust_scatter_stage"), "{text}");
    assert!(!slang.contains("__gust_scatter_stage"), "{slang}");
}

#[test]
fn an_atomic_stage_takes_add_min_max_and_the_old_value_on_any_path() {
    for body in [
        "atomic_add(&mut counts[key[i]], 1u32);",
        "atomic_min(&mut counts[key[i]], val[i]);",
        "atomic_max(&mut counts[key[i]], val[i]);",
        "let old = atomic_add(&mut counts[key[i]], val[i]); if old == 0u32 { atomic_add(&mut counts[0u32], 1u32); }",
        "for k in 0u32..2u32 { atomic_add(&mut counts[key[i] * 2u32 + k], 1u32); }",
        "if val[i] > 1u32 { atomic_add(&mut counts[key[i]], 1u32); } else { atomic_add(&mut counts[0u32], 1u32); }",
        "atomic_add(&mut counts[key[i]], 1u32); atomic_add(&mut counts[key[i] + 1u32], 1u32);",
    ] {
        let scratch = Scratch::new();
        let text = stage(&atomic_stage(body), &scratch);
        assert!(!failed(&text), "{body}\n{text}");
    }
}

#[test]
fn an_atomic_stage_takes_several_targets_and_a_signed_one() {
    let scratch = Scratch::new();
    let text = stage(
        "batch(b, \"s\"); 8u32, atomic(&mut counts, &mut sums, &mut balance), [key: Stage<u32>, val: Stage<u32>, \
         counts: &mut Stage<u32>, sums: &mut Stage<u32>, balance: &mut Stage<i32>], |i| { \
         atomic_add(&mut counts[key[i]], 1u32); atomic_add(&mut sums[key[i]], val[i]); \
         atomic_add(&mut balance[key[i]], -1i32); }",
        &scratch,
    );
    assert!(!failed(&text), "{text}");
    let slang = scratch.slang();
    assert!(
        slang.contains("RWStructuredBuffer<Atomic<int>> balance"),
        "{slang}"
    );
}

#[test]
fn an_atomic_stage_may_be_counted() {
    let scratch = Scratch::new();
    let text = stage(
        "batch(b, \"s\"); count(live); 8u32, atomic(&mut counts), [live: Stage<u32>, key: Stage<u32>, \
         counts: &mut Stage<u32>], |i| { atomic_add(&mut counts[key[i]], 1u32); }",
        &scratch,
    );
    assert!(!failed(&text), "{text}");
}

#[test]
fn atomic_refusals_carry_their_codes() {
    let cases: [(&str, Code); 10] = [
        ("counts[key[i]] = 1u32;", Code::BatchAtomicUse),
        ("counts[key[i]] += 1u32;", Code::BatchAtomicUse),
        (
            "atomic_exchange(&mut counts[key[i]], 1u32);",
            Code::BatchAtomicUse,
        ),
        (
            "atomic_compare_exchange(&mut counts[key[i]], 0u32, 1u32);",
            Code::BatchAtomicUse,
        ),
        ("atomic_add(&mut counts, 1u32);", Code::BatchAtomicUse),
        (
            "let cell = &mut counts[0u32]; atomic_add(&mut counts[0u32], 1u32);",
            Code::BatchAtomicUse,
        ),
        (
            "let v = counts[i]; atomic_add(&mut counts[key[i]], v);",
            Code::TaskInPlaceRead,
        ),
        (
            "let alias = counts; atomic_add(&mut counts[0u32], 1u32);",
            Code::TaskInPlaceRead,
        ),
        (
            "atomic_add(&mut counts[key[i]], counts[0u32]);",
            Code::TaskInPlaceRead,
        ),
        ("let v = val[i];", Code::BatchAtomicForm),
    ];
    for (body, code) in cases {
        stage_rejected(&atomic_stage(body), code);
    }
}

#[test]
fn atomic_min_and_max_on_a_signed_target_are_refused() {
    for function in ["atomic_min", "atomic_max"] {
        stage_rejected(
            &format!(
                "batch(b, \"s\"); 8u32, atomic(&mut balance), [key: Stage<u32>, balance: &mut Stage<i32>], \
                 |i| {{ {function}(&mut balance[key[i]], 1i32); }}"
            ),
            Code::BatchAtomicUse,
        );
    }
}

#[test]
fn atomic_form_errors() {
    for (input, code) in [
        // a result type on an atomic stage
        (
            "batch(b, \"s\"); 8u32, atomic(&mut counts), [key: Stage<u32>, counts: &mut Stage<u32>], |i| -> u32 { atomic_add(&mut counts[key[i]], 1u32); 0u32 }",
            Code::BatchAtomicForm,
        ),
        // two dimensions
        (
            "batch(b, \"s\"); (4u32, 4u32), atomic(&mut counts), [key: Stage<u32>, counts: &mut Stage<u32>], |x, y| { atomic_add(&mut counts[key[(x, y)]], 1u32); }",
            Code::BatchAtomicForm,
        ),
        // the target is not in the list of entries
        (
            "batch(b, \"s\"); 8u32, atomic(&mut counts), [key: Stage<u32>], |i| { atomic_add(&mut counts[key[i]], 1u32); }",
            Code::BatchAtomicForm,
        ),
        // an empty list
        (
            "batch(b, \"s\"); 8u32, atomic(), [key: Stage<u32>], |i| { }",
            Code::BatchAtomicForm,
        ),
        // the same target twice
        (
            "batch(b, \"s\"); 8u32, atomic(&mut counts, &mut counts), [key: Stage<u32>, counts: &mut Stage<u32>], |i| { atomic_add(&mut counts[key[i]], 1u32); }",
            Code::BatchAtomicForm,
        ),
        // an entry that is no `&mut name`
        (
            "batch(b, \"s\"); 8u32, atomic(&mut 3), [key: Stage<u32>], |i| { }",
            Code::BatchAtomicForm,
        ),
        // the in-place form
        (
            "batch(b, \"s\"); &mut counts, atomic(&mut counts), [key: Stage<u32>, counts: &mut Stage<u32>], |i| { atomic_add(&mut counts[key[i]], 1u32); }",
            Code::BatchAtomicForm,
        ),
        // the stage's own count as a target
        (
            "batch(b, \"s\"); count(counts); 8u32, atomic(&mut counts), [key: Stage<u32>, counts: &mut Stage<u32>], |i| { atomic_add(&mut counts[key[i]], 1u32); }",
            Code::BatchAtomicForm,
        ),
        // an element that is not `u32` or `i32`
        (
            "batch(b, \"s\"); 8u32, atomic(&mut counts), [key: Stage<u32>, counts: &mut Stage<f32>], |i| { atomic_add(&mut counts[key[i]], 1u32); }",
            Code::BatchAtomicForm,
        ),
        // a scatter clause with it
        (
            "batch(b, \"s\"); 8u32, atomic(&mut counts), scatter(&mut out), [key: Stage<u32>, counts: &mut Stage<u32>, out: &mut Stage<u32>], |i| { atomic_add(&mut counts[key[i]], 1u32); out[i] = 1u32; }",
            Code::BatchAtomicForm,
        ),
        (
            "batch(b, \"s\"); 8u32, scatter(&mut out), atomic(&mut counts), [key: Stage<u32>, counts: &mut Stage<u32>, out: &mut Stage<u32>], |i| { atomic_add(&mut counts[key[i]], 1u32); out[i] = 1u32; }",
            Code::BatchAtomicForm,
        ),
        // outside a batch
        (
            "8u32, atomic(&mut counts), [counts: &mut [u32]], |i| { atomic_add(&mut counts[i], 1u32); }",
            Code::BatchAtomicForm,
        ),
    ] {
        stage_rejected(input, code);
    }
}

#[test]
fn an_atomic_on_an_enum_target_inside_the_clause_is_e0122() {
    stage_rejected(
        &format!(
            "batch(b, \"s\"); enums {{ {MODE_DEFINITION} }} 8u32, atomic(&mut t), [t: &mut Stage<Mode>], |i| {{ \
             atomic_add(&mut t[i], 1u32); }}"
        ),
        Code::EnumShape,
    );
}

#[test]
fn an_in_place_stage_cannot_write_a_second_target() {
    // The two-bank clear of a scan stage (one stage that writes its in-place target and zeroes a second buffer) is not a
    // form: a second written handle is a clause, and a clause is a stage of its own over its rows.
    for (input, code) in [
        (
            "batch(b, \"s\"); &mut a, scatter(&mut c), [a: &mut Stage<u32>, c: &mut Stage<u32>], |i| { a[i] = 0u32; c[i] = 0u32; }",
            Code::BatchScatterForm,
        ),
        (
            "batch(b, \"s\"); &mut a, atomic(&mut c), [a: &mut Stage<u32>, c: &mut Stage<u32>], |i| { a[i] = 0u32; atomic_add(&mut c[i], 1u32); }",
            Code::BatchAtomicForm,
        ),
        (
            "batch(b, \"s\"); &mut a, [a: &mut Stage<u32>, c: &mut Stage<u32>], |i| { a[i] = 0u32; c[i] = 0u32; }",
            Code::TaskWrite,
        ),
    ] {
        stage_rejected(input, code);
    }
}

#[test]
fn a_stage_that_reads_an_atomic_target_binds_it_as_plain_words() {
    // The stage after an atomic stage reads the counts as an ordinary storage buffer: no `Atomic` element anywhere.
    let scratch = Scratch::new();
    let text = stage(
        "batch(b, \"s\"); 8u32, [counts: Stage<u32>], |k| -> u32 { counts[k] * 2u32 }",
        &scratch,
    );
    assert!(!failed(&text), "{text}");
    let slang = scratch.slang();
    assert!(slang.contains("StructuredBuffer<uint> counts"), "{slang}");
    assert!(!slang.contains("Atomic"), "{slang}");
}

#[test]
fn a_body_local_function_named_like_an_atomic_is_not_an_atomic_call() {
    // A local `fn atomic_add` item must not pass as the atomic function (it would hide that no atomic ran): the
    // dialect refuses the nested item, under the default profile and under the CPU profile alike.
    // Both bodies are refused. The second also calls the local function with plain words: the call is read as the atomic
    // function (its name is the atomic's), so that call is refused first, as GUST-E0602.
    stage_rejected(
        &atomic_stage(
            "fn atomic_add(c: u32, v: u32) -> u32 { v } atomic_add(&mut counts[key[i]], 1u32);",
        ),
        Code::NestedItem,
    );
    stage_rejected(
        &atomic_stage(
            "fn atomic_add(c: u32, v: u32) -> u32 { v } let x = atomic_add(1u32, 2u32); atomic_add(&mut counts[key[i]], x);",
        ),
        Code::AtomicNotReference,
    );
    let scratch = Scratch::new();
    let environment = Environment {
        manifest_dir: None,
        export_dir: Some(scratch.0.clone()),
        package: Some("demo".to_owned()),
        reported_file: Some("src/demo.rs".to_owned()),
    };
    let body = "fn atomic_add(c: u32, v: u32) -> u32 { v } atomic_add(&mut counts[key[i]], 1u32);";
    let tokens: TokenStream = atomic_stage(body).parse().unwrap();
    let text = gpu_task_in(tokens, &environment, Profile::Cpu, 1).to_string();
    assert!(failed(&text), "{text}");
    assert_rendered_code(&text, Code::NestedItem);
    assert_eq!(text.matches("compile_error").count(), 1, "{text}");
}

// ---- the deferred writer and its sync (m14.defer1a) ----

/// A deferred writer over `body`, with the target `owner` and the handle `cell`.
fn writer_stage(body: &str) -> String {
    format!(
        "batch(b, \"w\"); 8u32, deferred(&mut owner), [owner: &mut Stage<u32>, cell: Stage<u32>], |i| {{ {body} }}"
    )
}

/// The sync `gpu_task!` generates after a writer: the hidden clause, the target and the writer's row values.
const SYNC_STAGE: &str = "batch(b, \"\"); defer(\"sync\"); &owner, deferred(&mut owner), \
     [owner: &mut Stage<u32>, par_for_val: Stage<u32>], |par_for_k| {}";

#[test]
fn a_deferred_writer_and_its_sync_have_reviewed_slang() {
    for (input, fixture, golden) in [
        (
            writer_stage("owner[cell[i]] = i + 1u32;"),
            "batch_deferred_writer.golden",
            include_str!("batch_deferred_writer.golden"),
        ),
        (
            SYNC_STAGE.to_owned(),
            "batch_deferred_sync.golden",
            include_str!("batch_deferred_sync.golden"),
        ),
    ] {
        let scratch = Scratch::new();
        let text = stage(&input, &scratch);
        assert!(!failed(&text), "{input}\n{text}");
        // No scatter marks: both kernels are plain buffers on the CPU twin, like an atomic stage's.
        assert!(!text.contains("ScatterMut"), "{text}");
        assert!(!text.contains("__gust_scatter_stage"), "{text}");
        assert_eq!(scratch.slang(), golden.replace("\r\n", "\n"), "{fixture}");
    }
}

#[test]
fn a_deferred_writer_stores_its_row_values_and_marks_the_row() {
    let scratch = Scratch::new();
    let text = stage(&writer_stage("owner[cell[i]] = i + 1u32;"), &scratch);
    assert!(!failed(&text), "{text}");
    let slang = scratch.slang();
    // The bins' `win` is the atomic buffer, the row values are the stage's result.
    assert!(
        slang.contains("RWStructuredBuffer<Atomic<uint>> owner"),
        "{slang}"
    );
    assert!(slang.contains(".max("), "{slang}");
}

#[test]
fn a_deferred_writer_keeps_the_forms_of_a_scatter_stage() {
    // The author's body is checked as a scatter stage's before it is rewritten: no result type, one store per path, no
    // read of the target, a handle of the block, a number element.
    for (input, code) in [
        (
            "batch(b, \"w\"); 8u32, deferred(&mut owner), [owner: &mut Stage<u32>, cell: Stage<u32>], |i| -> u32 { owner[cell[i]] = i; 0u32 }",
            Code::BatchDeferForm,
        ),
        (
            "batch(b, \"w\"); 8u32, deferred(&mut owner), [owner: &mut Stage<u32>, cell: Stage<u32>], |i| { owner[cell[i]] = i; owner[cell[i]] = i; }",
            Code::BatchDeferUse,
        ),
        (
            "batch(b, \"w\"); 8u32, deferred(&mut owner), [owner: &mut Stage<u32>, cell: Stage<u32>], |i| { let x = owner[i]; owner[cell[i]] = x; }",
            Code::BatchDeferUse,
        ),
        (
            "batch(b, \"w\"); 8u32, deferred(&mut owner), [owner: &mut Stage<u32>, cell: Stage<u32>], |i| { if i > 3u32 { owner[cell[i]] = i; } else { owner[0u32] = i; } owner[1u32] = i; }",
            Code::BatchDeferUse,
        ),
    ] {
        let scratch = Scratch::new();
        let text = stage(input, &scratch);
        assert!(
            failed(&text),
            "{input}
{text}"
        );
        assert_rendered_code(&text, code);
    }
    // Outside a batch the clause has nothing to name.
    let scratch = Scratch::new();
    let text = stage(
        "8u32, deferred(&mut owner), [owner: &mut [u32]], |i| { owner[i] = i; }",
        &scratch,
    );
    assert!(failed(&text), "{text}");
}

#[test]
fn a_deferred_target_holds_a_number_or_a_struct_of_the_batch() {
    let scratch = Scratch::new();
    let text = stage(
        "batch(b, \"w\"); 8u32, deferred(&mut owner), [owner: &mut Stage<Row>, cell: Stage<u32>], |i| { owner[cell[i]] = cell[i]; }",
        &scratch,
    );
    assert!(failed(&text), "{text}");
}

#[test]
fn a_deferred_clause_names_one_target() {
    // Q13: one target per writer in this release. The second target would be written as a plain racy buffer otherwise.
    let scratch = Scratch::new();
    let text = stage(
        "batch(b, \"w\"); 8u32, deferred(&mut owner, &mut other), [owner: &mut Stage<u32>, other: &mut Stage<u32>, \
         cell: Stage<u32>], |i| { owner[cell[i]] = i; other[cell[i]] = i; }",
        &scratch,
    );
    assert!(failed(&text), "{text}");
    assert_rendered_code(&text, Code::BatchDeferForm);
    assert!(text.contains("one target per writer"), "{text}");
}

#[test]
fn a_deferred_writers_value_is_unit_and_the_row_values_stay_hidden() {
    let scratch = Scratch::new();
    let text = stage(&writer_stage("owner[cell[i]] = i + 1u32;"), &scratch);
    assert!(!failed(&text), "{text}");
    // The expansion ends with the nested sync stage and returns nothing: no handle names the row values, so no block can
    // return, ticket, view or read them.
    let tail = text.trim_end();
    // Nothing follows the nested sync stage: the last use of the row values is its list entry.
    let last = tail
        .rfind("par_for_val")
        .expect("the sync captures the row values");
    let sync = tail.rfind("gpu_task !").expect("the nested sync");
    assert!(last > sync, "{tail}");
    assert!(
        tail[last..].matches("par_for_val").count() == 1 && !tail[last..].contains("par_for_val }"),
        "{tail}"
    );
}

// ---- a struct element of a deferred target (m14.defer1a) ----

const CELL_DEFINITION: &str = "struct Cell { life : f32 , kind : u32 , delta : i32 , stamp : u32 }";

fn struct_writer(body: &str) -> String {
    format!(
        "batch(b, \"w\"); enums {{ {CELL_DEFINITION} }} 8u32, deferred(&mut owner), \
         [owner: &mut Stage<Cell>, cell: Stage<u32>], |i| {{ {body} }}"
    )
}

const CELL_STORE: &str =
    "owner[cell[i]] = Cell { life: 1.0, kind: i * 7u32, delta: 0i32 - 3i32, stamp: i };";

#[test]
fn a_deferred_struct_writer_and_its_sync_have_reviewed_slang() {
    let sync = format!(
        "batch(b, \"\"); defer(\"sync\"); enums {{ {CELL_DEFINITION} }} &owner, deferred(&mut owner), \
         [owner: &mut Stage<Cell>, par_for_val: Stage<Cell>], |par_for_k| {{}}"
    );
    for (input, fixture, golden) in [
        (
            struct_writer(CELL_STORE),
            "batch_deferred_struct_writer.golden",
            include_str!("batch_deferred_struct_writer.golden"),
        ),
        (
            sync,
            "batch_deferred_struct_sync.golden",
            include_str!("batch_deferred_struct_sync.golden"),
        ),
    ] {
        let scratch = Scratch::new();
        let text = stage(&input, &scratch);
        assert!(!failed(&text), "{input}\n{text}");
        let slang = scratch.slang();
        if std::env::var_os("BLESS_GOLDEN").is_some_and(|value| value == "1") {
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("src/tests")
                .join(fixture);
            fs::write(path, &slang).unwrap();
        }
        // The whole element is stored and copied: the sync is a struct copy, not a field copy or a word copy.
        assert!(slang.contains("struct Cell"), "{slang}");
        assert_eq!(slang, golden.replace("\r\n", "\n"), "{fixture}");
    }
}

#[test]
fn a_deferred_struct_target_is_stored_whole_and_never_by_field() {
    for body in ["owner[cell[i]].kind = i;", "owner[cell[i]].life += 1.0;"] {
        let scratch = Scratch::new();
        let text = stage(&struct_writer(body), &scratch);
        assert!(failed(&text), "{body}\n{text}");
        assert_rendered_code(&text, Code::BatchDeferUse);
    }
}

#[test]
fn an_enum_element_of_a_deferred_target_is_accepted_as_its_words() {
    // Replaces `an_enum_element_of_a_deferred_target_is_not_in_this_release`: the refusal is gone (m14.d1enum).
    let writer = format!(
        "batch(b, \"w\"); enums {{ {MODE_DEFINITION} }} 8u32, deferred(&mut owner), \
         [owner: &mut Stage<Mode>, cell: Stage<u32>], |i| {{ owner[cell[i]] = Mode::Square; }}"
    );
    let sync = format!(
        "batch(b, \"\"); defer(\"sync\"); enums {{ {MODE_DEFINITION} }} &owner, deferred(&mut owner), \
         [owner: &mut Stage<Mode>, par_for_val: Stage<Mode>], |par_for_k| {{}}"
    );
    for input in [&writer, &sync] {
        let scratch = Scratch::new();
        let text = stage(input, &scratch);
        assert!(!failed(&text), "{input}\n{text}");
        // The kernels bind words: the sync is a word copy, the writer stores the encoded word.
        let slang = scratch.slang();
        assert!(!slang.contains("RWStructuredBuffer<Mode>"), "{slang}");
        if std::ptr::eq(input, &writer) {
            assert!(slang.contains("uint(par_for_enum_store)"), "{slang}");
        }
    }
    // The nested sync of the writer is handed the enum's definition: the writer's own module declares `enum Mode` too, so
    // the check is on the tokens of the nested call, after its `defer ("sync")`.
    let text = stage(&writer, &Scratch::new());
    let nested = text
        .rfind("\"sync\"")
        .map(|at| &text[at..])
        .expect("the nested sync call");
    let handed = nested.find("enums").map(|at| &nested[at..]);
    assert!(
        handed.is_some_and(|clause| clause.contains("enum Mode")),
        "{nested}"
    );
}

#[test]
fn a_compound_store_on_a_deferred_enum_target_is_refused_as_an_enum_shape() {
    // The D275 lowering of an enum target speaks first: `+=` on a word is not an enum value (GUST-E0122, `EnumShape`),
    // before the deferred rules (E1029) see the store.
    let text = stage(
        &format!(
            "batch(b, \"w\"); enums {{ {MODE_DEFINITION} }} 8u32, deferred(&mut owner), \
             [owner: &mut Stage<Mode>, cell: Stage<u32>], |i| {{ owner[cell[i]] += Mode::Square; }}"
        ),
        &Scratch::new(),
    );
    assert!(failed(&text), "{text}");
    assert_rendered_code(&text, Code::EnumShape);
}

#[test]
fn an_enum_named_only_by_a_deferred_declaration_is_asked_for() {
    // The deferred target is the one place the block names `Mode`: the callback of the enum must still be called.
    let text = batch(
        "\"d\", on(&device); |b| { let owner = b.deferred::<Mode, LastWriter>(8u32); owner }",
    );
    assert!(!failed(&text), "{text}");
    assert!(text.contains("Mode ! (acc = [] ;"), "{text}");
}

#[test]
fn a_two_dimensional_deferred_enum_declaration_stays_refused() {
    batch_rejected(
        &format!(
            "@ enums [ {{ {MODE_DEFINITION} }} ] ; \"d\", on(&device); |b| {{ \
             let owner = b.deferred::<Mode, LastWriter>((4u32, 4u32)); owner }}"
        ),
        Code::BatchDeferForm,
    );
}

#[test]
fn a_deferred_enum_target_needs_a_word_zero() {
    // No variant of word 0: GUST-E1012, as for every enum element.
    let text = stage(
        "batch(b, \"w\"); enums { # [repr (u32)] enum Mode { Square = 5u32 , Linear = 7u32 } } 8u32, \
         deferred(&mut owner), [owner: &mut Stage<Mode>, cell: Stage<u32>], |i| { owner[cell[i]] = Mode::Square; }",
        &Scratch::new(),
    );
    assert!(failed(&text), "{text}");
    assert_rendered_code(&text, Code::BatchEnumNoZero);
}

#[test]
fn a_deferred_writer_over_the_portable_floor_names_its_bins() {
    // Eight reads and the two bins make ten storage buffers: in a crate with `limits = "portable"` the writer's own check
    // speaks, naming the bins; in any other crate the macro does not refuse.
    let reads: Vec<String> = (0..8).map(|k| format!("r{k}")).collect();
    let list: Vec<String> = reads
        .iter()
        .map(|name| format!("{name}: Stage<u32>"))
        .collect();
    let sum: Vec<String> = reads.iter().map(|name| format!("{name}[i]")).collect();
    let input = format!(
        "batch(b, \"w\"); 8u32, deferred(&mut owner), [owner: &mut Stage<u32>, {}], |i| {{ owner[r0[i]] = {}; }}",
        list.join(", "),
        sum.join(" + ")
    );
    let scratch = Scratch::new();
    std::fs::write(
        scratch.0.join("Cargo.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.0.0\"\n\n[package.metadata.gust]\nlimits = \"portable\"\n",
    )
    .unwrap();
    let environment = Environment {
        manifest_dir: Some(scratch.0.clone()),
        export_dir: Some(scratch.0.clone()),
        package: Some("demo".to_owned()),
        reported_file: Some("src/demo.rs".to_owned()),
    };
    let tokens: TokenStream = input.parse().unwrap();
    let text = gpu_task_in(tokens, &environment, Profile::Other, 1).to_string();
    assert!(failed(&text), "{text}");
    assert_rendered_code(&text, Code::BatchDeferForm);
    assert!(text.contains("the two bins"), "{text}");
    // Not portable: the same writer is accepted by the macro.
    let open = Scratch::new();
    assert!(!failed(&stage(&input, &open)));
}

#[test]
fn a_deferred_writer_is_one_dimensional_counted_or_not() {
    // A 2-D writer (counted or not) is not in this release: its rows are numbered by one index.
    for input in [
        "batch(b, \"w\"); (4u32, 4u32), deferred(&mut owner), [owner: &mut Stage<u32>, cell: Stage<u32>], |x, y| { owner[cell[x]] = y; }",
        "batch(b, \"w\"); count(live); (4u32, 4u32), deferred(&mut owner), [live: Stage<u32>, owner: &mut Stage<u32>, cell: Stage<u32>], |x, y| { owner[cell[x]] = y; }",
    ] {
        let scratch = Scratch::new();
        let text = stage(input, &scratch);
        assert!(failed(&text), "{input}\n{text}");
        assert_rendered_code(&text, Code::BatchDeferForm);
    }
}

/// The stages of a `gpu_batch!` that hold an assert: a free stage, the second stage of a fused pair, a counted stage and
/// an in-place stage.
const ASSERTING: [&str; 4] = [
    "batch(b, \"s\"); n, [h: Stage<f32>], |i| -> f32 { gpu_assert!(h[i] < 1.0); h[i] }",
    "batch(b, \"a\"); fused(\"c\"); N, [src: Stage<u32>], |i| -> u32 { src[i] }, N, [src: Stage<u32>], |i| -> u32 { gpu_assert!(src[i] > 3u32); src[i] }",
    "batch(b, \"s\"); count(n); 8u32, [n: Stage<u32>, src: Stage<f32>], |i| -> f32 { gpu_assert!(src[i] < 9.0); src[i] }",
    "batch(b, \"s\"); &mut a, [a: &mut Stage<f32>], |i| { gpu_assert!(a[i] < 10.0); a[i] = 1.0; }",
];

#[test]
fn a_gpu_assert_in_a_stage_of_a_batch_is_accepted_and_stays_refused_in_a_closure() {
    // m15.dbg1s (ruling Q19): a stage of a `gpu_batch!` is a `gpu_task!` with the hidden clause and its closure is a
    // generated kernel's body, so an assert there is a statement of the kernel: accepted in a free stage, in the second
    // stage of a fused pair, in a counted stage and in an in-place stage. With the switch on each is a debug kernel;
    // with it off the expansion has no debug buffer. In a closure of the body it is the validator's E0761.
    for switch in [false, true] {
        let _forced = crate::slang::debug::force_switch(switch);
        for input in ASSERTING {
            let text = stage_without_export(input);
            assert!(!failed(&text), "switch {switch}: {input}\n{text}");
            assert_eq!(text.contains("__gust_debug"), switch, "{input}\n{text}");
        }
        stage_rejected(
            "batch(b, \"s\"); n, [h: Stage<f32>], |i| -> f32 { let f = |x: f32| -> f32 { gpu_assert!(x < 1.0); x }; f(h[i]) }",
            Code::GpuAssertPlace,
        );
        stage_rejected(
            "batch(b, \"s\"); n, [h: Stage<f32>], |i| -> f32 { gpu_assert!(h[i] < 1.0, 2); h[i] }",
            Code::GpuAssertForm,
        );
    }
}

#[test]
fn a_counted_stage_holds_its_assert_in_run_and_not_in_run_args() {
    // m15.dbg1s: `run_args` is generated and holds no statement of the author's (the plan's section 3).
    let _on = crate::slang::debug::force_switch(true);
    let text = stage_without_export(ASSERTING[2]);
    assert!(!failed(&text), "{text}");
    assert!(
        text.contains("__GUST_DEBUG_run_args") && text.contains("__GUST_DEBUG_run "),
        "{text}"
    );
    // One statement of the body (the shadow body of the one `run`), and one site that names the condition.
    assert_eq!(text.matches("gpu_assert !").count(), 1, "{text}");
    assert_eq!(text.matches("src [i] < 9.0").count(), 2, "{text}");
    // The debug constant of `run_args` (its own item, up to the first `;`) names no site: the condition text is not in it.
    let args_start = text
        .find("const __GUST_DEBUG_run_args")
        .unwrap_or_else(|| panic!("no debug constant for run_args: {text}"));
    let args_end = args_start
        + text[args_start..]
            .find(" ; ")
            .unwrap_or_else(|| panic!("the constant of run_args has no end: {text}"));
    assert!(
        !text[args_start..args_end].contains("src [i] < 9.0"),
        "{}",
        &text[args_start..args_end]
    );
}

#[test]
fn a_deferred_writer_with_an_assert_is_instrumented_and_its_sync_never_holds_the_assert() {
    // m15.dbg1s, ruling Q4 item 6 (and the exemption of ruling Q18): the writer carries the caller's body, assert
    // included, and is a debug kernel; the sync is the macro's own kernel and no stage body ever lands in it.
    let writer = "batch(b, \"w\"); 8u32, deferred(&mut owner), [owner: &mut Stage<u32>, cell: Stage<u32>], |i| { gpu_assert!(cell[i] < 8u32); owner[cell[i]] = i; }";
    let sync = "batch(b, \"\"); defer(\"sync\"); 8u32, deferred(&mut owner), [owner: &mut Stage<u32>, par_for_val: Stage<u32>], |par_for_k| {}";
    for switch in [false, true] {
        let _forced = crate::slang::debug::force_switch(switch);
        let writer_text = stage_without_export(writer);
        assert!(!failed(&writer_text), "{writer_text}");
        assert_eq!(
            writer_text.contains("__gust_debug"),
            switch,
            "{writer_text}"
        );
        assert!(
            writer_text.contains("cell [i] < 8u32"),
            "the shadow body holds the assert: {writer_text}"
        );
        let sync_text = stage_without_export(sync);
        assert!(!failed(&sync_text), "{sync_text}");
        for needle in ["__gust_debug", "DebugInfo", "gpu_assert", "cell"] {
            assert!(!sync_text.contains(needle), "{needle}: {sync_text}");
        }
    }
}

#[test]
fn a_generated_stage_kernel_never_gets_a_traced_copy_opted_out_or_not() {
    // m15.dbg1s, plan question 3 (Gap B): an opted-out generated kernel has no marker, and `module.rs` leaves the traced
    // copy (m15.t1) to written kernels only; the other condition that keeps a generated kernel out is `Identity::Site`.
    // Read and pinned: no stage form (a free stage, a fused pair, a counted stage, the deferred writer and its sync, each
    // opted out or not) has a `__gust_trace_` function, with the switch on.
    let _on = crate::slang::debug::force_switch(true);
    let off = "debug = \"off\";";
    for input in [
        format!("batch(b, \"s\"); {off} n, [h: Stage<f32>], |i| -> f32 {{ gpu_assert!(h[i] < 1.0); h[i] }}"),
        format!("batch(b, \"s\"); {off} n, [h: Stage<f32>], |i| -> f32 {{ h[i] }}"),
        format!("batch(b, \"a\"); fused(\"c\"); {off} N, [src: Stage<u32>], |i| -> u32 {{ src[i] }}, {off} N, [src: Stage<u32>], |i| -> u32 {{ src[i] }}"),
        format!("batch(b, \"s\"); count(n); {off} 8u32, [n: Stage<u32>, src: Stage<f32>], |i| -> f32 {{ src[i] }}"),
        "batch(b, \"w\"); 8u32, deferred(&mut owner), [owner: &mut Stage<u32>, cell: Stage<u32>], |i| { gpu_assert!(cell[i] < 8u32); owner[cell[i]] = i; }".to_owned(),
        "batch(b, \"\"); defer(\"sync\"); 8u32, deferred(&mut owner), [owner: &mut Stage<u32>, par_for_val: Stage<u32>], |par_for_k| {}".to_owned(),
        ASSERTING[0].to_owned(),
    ] {
        let text = stage_without_export(&input);
        assert!(!failed(&text), "{input}\n{text}");
        assert!(!text.contains("__gust_trace_"), "{input}\n{text}");
        // An opted-out stage with an assert stays a debug kernel (D240: the assert is a request, never skipped).
        if input.contains("gpu_assert!") {
            assert!(text.contains("__gust_debug"), "{input}\n{text}");
        }
    }
}

#[test]
fn a_handle_named_only_in_an_assert_is_a_capture_whose_buffer_the_unset_switch_never_reads() {
    // m15.dbg1s, ruling Q4 item 4: with the switch unset the assert emits nothing, so the handle that only the assert
    // names is bound and not read. Pinned, as the ruling asks: the Slang and the content key are NOT those of the stage
    // without the assert (the stage has one more buffer), so the plan's claim does not hold for this case.
    let _off = crate::slang::debug::force_switch(false);
    let (with, without) = (Scratch::new(), Scratch::new());
    let with_text = stage(
        "batch(b, \"s\"); n, [h: Stage<f32>, other: Stage<f32>], |i| -> f32 { gpu_assert!(other[i] > 0.0); h[i] }",
        &with,
    );
    let without_text = stage(
        "batch(b, \"s\"); n, [h: Stage<f32>], |i| -> f32 { h[i] }",
        &without,
    );
    assert!(!failed(&with_text) && !failed(&without_text), "{with_text}");
    let (with_slang, without_slang) = (with.slang(), without.slang());
    assert!(
        with_slang.contains("StructuredBuffer<float> other"),
        "{with_slang}"
    );
    assert!(
        !without_slang.contains("StructuredBuffer<float> other"),
        "{without_slang}"
    );
    assert_ne!(with_slang, without_slang);
    let name = |text: &str| {
        let start = text.find("mod __gust_pf_").expect("a module");
        text[start + 4..start + 4 + 29].to_owned()
    };
    assert_ne!(name(&with_text), name(&without_text));
    // With the assert the stage is otherwise the stage without it: the kernel body (the lines after the declarations)
    // is the same, and nothing of the assert is in it.
    assert!(!with_slang.contains("other["), "{with_slang}");
}

const BATCH_FREE: &str =
    "batch(b, \"s\"); n, [h: Stage<f32>, g: Stage<f32>], |i| -> f32 { @@ h[i] }";
const BATCH_IN_PLACE: &str =
    "batch(b, \"s\"); &mut a, [a: &mut Stage<f32>, o: Stage<f32>], |i| { @@ a[i] = 1.0; }";
const BATCH_2D: &str = "batch(b, \"s\"); (w, h), [px: Stage<f32>], |x, y| -> f32 { @@ 1.0 }";
const BATCH_PARAM: &str =
    "batch(b, \"s\"); n, [h: Stage<f32>, gain: Param<f32>], |i| -> f32 { @@ h[i] }";
const BATCH_SCATTER: &str = "batch(b, \"s\"); 8u32, scatter(&mut out), [dst: Stage<u32>, src: Stage<u32>, out: &mut Stage<u32>], |i| { @@ out[dst[i]] = src[i]; }";
const BATCH_ATOMIC: &str = "batch(b, \"s\"); 8u32, atomic(&mut counts), [key: Stage<u32>, val: Stage<u32>, counts: &mut Stage<u32>], |i| { @@ atomic_add(&mut counts[key[i]], val[i]); }";
const BATCH_DEFERRED: &str = "batch(b, \"w\"); 8u32, deferred(&mut owner), [owner: &mut Stage<u32>, cell: Stage<u32>], |i| { @@ owner[cell[i]] = i; }";
const BATCH_CHAIN: &str = "batch(b, \"a\"); fused(\"c\", chain); n, [x: Stage<u32>], |i| -> u32 { x[i] + 1u32 }, n, [a: Stage<u32>], |j| -> u32 { @@ a[j] }";

#[test]
fn the_visibility_table_for_the_stage_of_a_batch() {
    use crate::task_tests::table;
    // Ruling Q19, Q4 item 1: each row is one expression as a plain statement, inside a `gpu_assert!` and inside a
    // `gpu_log!` argument, with the switch off and on, and all three must be judged alike.
    // The in-place rules: the own index only, bound once, no alias.
    table(BATCH_IN_PLACE, "a[i] > 0.0", None, &[]);
    table(BATCH_IN_PLACE, "o[i + 1u32] > 0.0", None, &[]);
    table(
        BATCH_IN_PLACE,
        "a[i + 1u32] > 0.0",
        Some(Code::TaskInPlaceRead),
        &[],
    );
    table(
        BATCH_IN_PLACE,
        "{ let i = 0u32; a[i] > 0.0 }",
        Some(Code::TaskInPlaceRead),
        &[],
    );
    // A name the list does not have, and a write to a capture, as in any stage.
    table(BATCH_FREE, "g[i + 1u32] > 0.0", None, &[]);
    table(
        BATCH_FREE,
        "{ g[i] = 1.0; true }",
        Some(Code::TaskWrite),
        &[],
    );
    // A pair index that occurs only in the condition: the lowering turns it into the flat index, and the width of the
    // view is bound in the kernel's record.
    table(
        BATCH_2D,
        "px[(x, y)] > 0.0",
        None,
        &["px[((y) * par_for_w_px + (x))]", "par_for_w_px : u32"],
    );
    // `.get()` of a parameter is the scalar.
    table(BATCH_PARAM, "gain.get() > 0.0", None, &["gain > 0.0"]);
    // The scatter, atomic and deferred targets: never read, only stored or touched through the atomics.
    table(BATCH_SCATTER, "src[i] > 0u32", None, &[]);
    table(
        BATCH_SCATTER,
        "out[i] > 0u32",
        Some(Code::TaskInPlaceRead),
        &[],
    );
    table(
        BATCH_SCATTER,
        "{ out[dst[i]] = 1u32; true }",
        Some(Code::BatchScatterStore),
        &[],
    );
    table(BATCH_ATOMIC, "key[i] > 0u32", None, &[]);
    table(
        BATCH_ATOMIC,
        "counts[i] > 0u32",
        Some(Code::TaskInPlaceRead),
        &[],
    );
    table(BATCH_DEFERRED, "cell[i] > 0u32", None, &[]);
    table(
        BATCH_DEFERRED,
        "owner[i] > 0u32",
        Some(Code::BatchDeferUse),
        &[],
    );
    // A chain: a read of the first stage's result at the second stage's own index is the local, anywhere in the body; at
    // another index it is the chain's refusal (the pair stays two stages), the same in all three.
    table(
        BATCH_CHAIN,
        "a[j] > 0u32",
        None,
        &["par_for_chain_a > 0u32"],
    );
    table(
        BATCH_CHAIN,
        "a[j + 1u32] > 0u32",
        Some(Code::BatchForm),
        &[],
    );
}

#[test]
fn an_enum_view_load_in_an_assert_or_a_log_is_decoded_as_anywhere_else() {
    use crate::task_tests::table;
    // Ruling Q19: `x[i]` of an enum view is the decoder's call, in all three forms, with the switch on and off.
    let template = format!(
        "batch(b, \"s\"); enums {{ {MODE_DEFINITION} }} 8u32, [x: Stage<Mode>, y: Stage<u32>], |i| -> u32 {{ @@ y[i] }}"
    );
    table(
        &template,
        "x[i] == Mode::Square",
        None,
        &["par_for_enum_Mode(x[i])"],
    );
}

#[test]
fn a_malformed_assert_or_log_stops_a_stage_of_a_batch_with_its_own_error_in_a_block() {
    // Ruling Q19: a call the helper cannot parse is E0760 or E0775 at that call, whichever pass would have read it first
    // (the captures are read in the block's rewrite, before the stage's own expansion).
    for switch in [false, true] {
        let _forced = crate::slang::debug::force_switch(switch);
        for (body, code) in [
            ("gpu_assert!(h[i] > 0.0, 1);", Code::GpuAssertForm),
            ("gpu_assert!();", Code::GpuAssertForm),
            ("gpu_log!(\"{u}\");", Code::GpuLogForm),
            ("gpu_log!(h[i]);", Code::GpuLogForm),
        ] {
            let block = format!(
                "\"t\", on(&device); |b| {{ let h = b.input::<f32>(8u32); \
                 let s = gust::gpu_task!(8u32, |i| -> f32 {{ {body} h[i] }}); s }}"
            );
            batch_rejected(&block, code);
        }
    }
}

#[test]
fn a_handle_named_only_in_an_assert_or_a_log_is_captured_by_the_stage() {
    // Ruling Q19: the block's rewrite writes into the stage's list every handle and parameter the body names, and the
    // arguments of an assert or a log are part of the body. The same handle named only in a plain statement is the control.
    for body in [
        "let _t = other[i];",
        "gpu_assert!(other[i] > 0.0);",
        "gpu_log!(\"{f}\", other[i]);",
        "gpu_assert!(gain.get() > 0.0);",
    ] {
        let block = format!(
            "\"t\", on(&device); |b| {{ let h = b.input::<f32>(8u32); let other = b.input::<f32>(8u32); \
             let gain = b.param::<f32>(1.0); \
             let s = gust::gpu_task!(8u32, |i| -> f32 {{ {body} h[i] }}); s }}"
        );
        let text = batch(&block);
        assert!(!failed(&text), "{body}\n{text}");
        let wanted = if body.contains("gain") {
            "gain : Param < f32 >"
        } else {
            "other : Stage < f32 >"
        };
        assert!(text.contains(wanted), "{body}: {wanted}\n{text}");
    }
}

/// The expansion of a stage of a batch with no export directory (export mode refuses a debug kernel, GUST-E0763).
fn stage_without_export(input: &str) -> String {
    let tokens: TokenStream = input.parse().unwrap();
    let environment = Environment {
        manifest_dir: None,
        export_dir: None,
        package: Some("demo".to_owned()),
        reported_file: Some("src/demo.rs".to_owned()),
    };
    gpu_task_in(tokens, &environment, Profile::Other, 1).to_string()
}

/// A free stage, a fused pair and a counted stage, as the batch macro writes them.
const STAGES: [&str; 3] = [
    "batch(b, \"s\"); n, [h: Stage<f32>], |i| -> f32 { h[i] }",
    "batch(b, \"a\"); fused(\"c\"); N, [src: Stage<u32>], |i| -> u32 { src[i] }, N, [src: Stage<u32>], |i| -> u32 { src[i] }",
    "batch(b, \"s\"); count(n); 8u32, [n: Stage<u32>, src: Stage<f32>], |i| -> f32 { src[i] }",
];

#[test]
fn the_kernel_of_a_batch_stage_is_a_debug_kernel_under_the_switch_unless_it_opts_out() {
    // m15.dbg1c: a free stage, a fused pair and a counted stage (its `run_args` kernel too) are debug kernels under the
    // switch, like a standalone `gpu_task!` (m15.dbg1b); the marker is read and removed by the module expansion.
    let _on = crate::slang::debug::force_switch(true);
    for input in STAGES {
        let text = stage_without_export(input);
        assert!(!failed(&text), "{input}\n{text}");
        for needle in ["__gust_debug", "DebugInfo", "__gust_chk"] {
            assert!(text.contains(needle), "{needle}: {input}\n{text}");
        }
        assert!(!text.contains("__gust_generated"), "{input}\n{text}");
    }
    // The counted stage's args kernel follows the stage: the opt-out leaves both plain.
    let counted = stage_without_export(STAGES[2]);
    assert!(
        counted.contains("__GUST_DEBUG_run_args") && counted.contains("__GUST_DEBUG_run "),
        "{counted}"
    );
    let off = stage_without_export(
        "batch(b, \"s\"); count(n); debug = \"off\"; 8u32, [n: Stage<u32>, src: Stage<f32>], |i| -> f32 { src[i] }",
    );
    assert!(!failed(&off), "{off}");
    for needle in [
        "__gust_debug",
        "DebugInfo",
        "__gust_chk",
        "__gust_generated",
    ] {
        assert!(!off.contains(needle), "{needle}\n{off}");
    }
    let free_off = stage_without_export(
        "batch(b, \"s\"); debug = \"off\"; n, [h: Stage<f32>], |i| -> f32 { h[i] }",
    );
    assert!(!free_off.contains("__gust_debug"), "{free_off}");
    // A fused pair whose two stages both opt out is a plain kernel too.
    let pair_off = stage_without_export(
        "batch(b, \"a\"); fused(\"c\"); debug = \"off\"; N, [src: Stage<u32>], |i| -> u32 { src[i] }, debug = \"off\"; N, [src: Stage<u32>], |i| -> u32 { src[i] }",
    );
    assert!(
        !failed(&pair_off) && !pair_off.contains("__gust_debug"),
        "{pair_off}"
    );
}

#[test]
fn with_the_switch_unset_a_batch_stage_keeps_its_forced_opt_out_and_the_clause_changes_nothing() {
    // m15.dbg1c, spike S1g kill rule 1: with the switch unset every stage expands as on main (the generator emits its
    // `debug = "off"`, so no marker and no debug buffer), with the clause or without it.
    let _off = crate::slang::debug::force_switch(false);
    for input in STAGES {
        let text = stage_without_export(input);
        assert!(!failed(&text), "{input}\n{text}");
        for needle in ["__gust_debug", "DebugInfo", "__gust_generated"] {
            assert!(!text.contains(needle), "{needle}: {input}\n{text}");
        }
    }
    // The free stage, the fused pair (the clause on both members, and on the second only: it takes the first's options)
    // and the counted stage expand as they do without the clause.
    let pairs = [
        (
            STAGES[0],
            "batch(b, \"s\"); debug = \"off\"; n, [h: Stage<f32>], |i| -> f32 { h[i] }",
        ),
        (
            STAGES[1],
            "batch(b, \"a\"); fused(\"c\"); debug = \"off\"; N, [src: Stage<u32>], |i| -> u32 { src[i] }, debug = \"off\"; N, [src: Stage<u32>], |i| -> u32 { src[i] }",
        ),
        (
            STAGES[1],
            "batch(b, \"a\"); fused(\"c\"); N, [src: Stage<u32>], |i| -> u32 { src[i] }, debug = \"off\"; N, [src: Stage<u32>], |i| -> u32 { src[i] }",
        ),
        (
            STAGES[2],
            "batch(b, \"s\"); count(n); debug = \"off\"; 8u32, [n: Stage<u32>, src: Stage<f32>], |i| -> f32 { src[i] }",
        ),
    ];
    for (without, with) in pairs {
        assert_eq!(
            stage_without_export(without),
            stage_without_export(with),
            "{with}"
        );
    }
}

#[test]
fn the_deferred_sync_stays_a_plain_kernel_under_the_switch_and_the_writer_is_a_debug_kernel() {
    // m15.dbg1c, item 3: the sync (the spare sync that `apply_pending` records is one) has no caller's index in it, and
    // one kernel serves the run `set` makes before a resize, which nobody waits for, so it stays plain under the switch; the writer carries the caller's body and
    // is checked.
    let sync = "batch(b, \"\"); defer(\"sync\"); 8u32, deferred(&mut owner), [owner: &mut Stage<u32>, par_for_val: Stage<u32>], |par_for_k| {}";
    let writer = "batch(b, \"w\"); 8u32, deferred(&mut owner), [owner: &mut Stage<u32>, cell: Stage<u32>], |i| { owner[cell[i]] = i; }";
    let _on = crate::slang::debug::force_switch(true);
    let sync_text = stage_without_export(sync);
    assert!(!failed(&sync_text), "{sync_text}");
    assert!(
        !sync_text.contains("__gust_debug") && !sync_text.contains("DebugInfo"),
        "{sync_text}"
    );
    let writer_text = stage_without_export(writer);
    assert!(!failed(&writer_text), "{writer_text}");
    assert!(writer_text.contains("__gust_debug"), "{writer_text}");
}

#[test]
fn the_texts_of_e0762_and_e0763_name_the_gpu_batch_spelling_on_a_stage_kernel() {
    // m15.dbg1c, item 5: the generator's marker is `gpu_batch!`, so each text says `debug = "off";` in front of the stage
    // (E0777 reads the same marker; its row is in the reader-gap test of `gpu_assert.rs`).
    let _on = crate::slang::debug::force_switch(true);
    // E0762: a stage with eight storage buffers has no binding left for the debug buffer.
    let reads: Vec<String> = (0..7).map(|k| format!("r{k}")).collect();
    let list: Vec<String> = reads
        .iter()
        .map(|name| format!("{name}: Stage<u32>"))
        .collect();
    let sum: Vec<String> = reads.iter().map(|name| format!("{name}[i]")).collect();
    let eight = format!(
        "batch(b, \"s\"); 8u32, [{}], |i| -> u32 {{ {} }}",
        list.join(", "),
        sum.join(" + ")
    );
    let text = stage_without_export(&eight);
    assert!(failed(&text), "{text}");
    assert_rendered_code(&text, Code::DebugBindingBudget);
    assert!(
        text.contains("in front of this stage of the `gpu_batch!`"),
        "{text}"
    );
    assert!(!text.contains("#[kernel(..)]"), "{text}");
    // E0763: export mode.
    let scratch = Scratch::new();
    let text = stage(STAGES[0], &scratch);
    assert!(failed(&text), "{text}");
    assert_rendered_code(&text, Code::DebugWithExport);
    assert!(
        text.contains("in front of this stage of the `gpu_batch!`"),
        "{text}"
    );
    // With the clause the same stage exports, and the Slang has no debug buffer.
    let scratch = Scratch::new();
    let text = stage(
        "batch(b, \"s\"); debug = \"off\"; n, [h: Stage<f32>], |i| -> f32 { h[i] }",
        &scratch,
    );
    assert!(!failed(&text), "{text}");
    assert!(!scratch.slang().contains("__gust_debug"));
}

#[test]
fn a_gpu_log_in_a_stage_of_a_batch_is_accepted_and_stays_refused_in_a_closure() {
    // m15.dbg1s: the second stage of a fused pair and a free stage hold a log as a statement of the kernel; the log in a
    // closure of the body is the validator's refusal (GUST-E0776), with the switch on or off.
    for switch in [false, true] {
        let _forced = crate::slang::debug::force_switch(switch);
        for input in [
            "batch(b, \"s\"); n, [h: Stage<f32>], |i| -> f32 { gpu_log!(\"{f}\", h[i]); h[i] }",
            "batch(b, \"a\"); fused(\"c\"); N, [src: Stage<u32>], |i| -> u32 { src[i] }, N, [src: Stage<u32>], |i| -> u32 { gpu_log!(\"{u}\", src[i]); src[i] }",
        ] {
            let text = stage_without_export(input);
            assert!(!failed(&text), "switch {switch}: {input}\n{text}");
            assert_eq!(text.contains("__gust_debug"), switch, "{input}\n{text}");
        }
        stage_rejected(
            "batch(b, \"s\"); n, [h: Stage<f32>], |i| -> f32 { let f = |x: f32| -> f32 { gpu_log!(\"{f}\", x); x }; f(h[i]) }",
            Code::GpuLogPlace,
        );
        stage_rejected(
            "batch(b, \"s\"); n, [h: Stage<f32>], |i| -> f32 { gpu_log!(\"{u}\"); h[i] }",
            Code::GpuLogForm,
        );
    }
}

#[test]
fn the_debug_clause_on_a_batch_stage_is_forwarded_and_changes_no_token_with_the_switch_on_or_off() {
    // m15.dbg1a, ruling 3.3: `debug = "off";` parses on a stage of a `gpu_batch!` (it is forwarded as written, for
    // `parse_options` to validate); the batch's own rewrite does not read it (m15.dbg1c: the stage's expansion does).
    let with_clause = BLOCK.replace(
        "gust::gpu_task!(&size, |x, y|",
        "gust::gpu_task!(debug = \"off\"; &size, |x, y|",
    );
    assert_ne!(with_clause, BLOCK);
    let mut texts = Vec::new();
    for switch in [false, true] {
        let _forced = crate::slang::debug::force_switch(switch);
        let text = batch(&with_clause);
        assert!(!failed(&text), "{text}");
        assert!(text.contains("debug = \"off\" ;"), "{text}");
        assert!(!text.contains("__gust_generated"), "{text}");
        texts.push(text);
    }
    assert_eq!(texts[0], texts[1]);
    // The clause that reaches the stage is validated there: `debug = "on";` is GUST-E0764, in both switch states, and a
    // clause with no `;` is refused by the batch itself.
    let wrong = BLOCK.replace(
        "gust::gpu_task!(&size, |x, y|",
        "gust::gpu_task!(debug = \"on\"; &size, |x, y|",
    );
    for switch in [false, true] {
        let _forced = crate::slang::debug::force_switch(switch);
        let text = batch(&wrong);
        assert!(text.contains("debug = \"on\" ;"), "{text}");
        stage_rejected(
            "debug = \"on\"; &size, [pixels: &[f32]], |x, y| -> f32 { pixels[x] }",
            Code::DebugOffForm,
        );
        let no_semicolon = BLOCK.replace(
            "gust::gpu_task!(&size, |x, y|",
            "gust::gpu_task!(debug = \"off\" &size, |x, y|",
        );
        // The stage that fails is not a handle, so the block also says that of `lum`: the first error is the clause's.
        let text = batch(&no_semicolon);
        assert!(failed(&text), "{text}");
        assert_rendered_code(&text, Code::DebugOffForm);
    }
    // `debug == x` and `debug => x` are shapes, not the clause.
    let shape = BLOCK.replace("gust::gpu_task!(n, |i|", "gust::gpu_task!(debug == x, |i|");
    assert!(!batch(&shape).contains(Code::DebugOffForm.text()));
}
