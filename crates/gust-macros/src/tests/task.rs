//! `gpu_task!` (slice m14.s2a1): the lowering to the `par_for!` generator (the kernel's Slang, the identity of an
//! expansion, the export records), the host function it adds, and the five diagnostics of the E10xx family.

use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};

use proc_macro2::TokenStream;

use crate::{
    diagnostics::{Code, testing::assert_rendered_code},
    expand::{Environment, Profile},
    task::gpu_task_in,
};

/// A scratch directory under the system temp directory, removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "gust task {name} {} {}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    /// The names of the files of the BODIES that end with `suffix`, sorted: a grid kernel's split (D209) is a second
    /// record under a key of its own, and `every_file` lists it too.
    fn files(&self, suffix: &str) -> Vec<String> {
        self.every_file(suffix)
            .into_iter()
            .filter(|name| !self.is_split(name))
            .collect()
    }

    /// Whether the file `name` (`<key>.slang`, `<key>.kernel.json`, `<key>.<site>.site.json`) belongs to a split.
    fn is_split(&self, name: &str) -> bool {
        let key = &name[..16];
        fs::read_to_string(self.0.join("demo").join(format!("{key}.kernel.json")))
            .is_ok_and(|record| record.contains("\"split_of\""))
    }

    /// The names of every exported file that ends with `suffix`, bodies and splits, sorted.
    fn every_file(&self, suffix: &str) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(self.0.join("demo"))
            .map(|entries| {
                entries
                    .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
                    .filter(|name| name.ends_with(suffix))
                    .collect()
            })
            .unwrap_or_default();
        names.sort();
        names
    }

    fn read(&self, name: &str) -> String {
        fs::read_to_string(self.0.join("demo").join(name))
            .unwrap()
            .replace("\r\n", "\n")
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn environment(scratch: &Scratch) -> Environment {
    Environment {
        manifest_dir: None,
        export_dir: Some(scratch.0.clone()),
        package: Some("demo".to_owned()),
        reported_file: Some("src/demo.rs".to_owned()),
    }
}

/// The text of a `gpu_task!` expansion for `input`, with the call on `call_line`.
fn expand(input: &str, scratch: &Scratch, call_line: u32, profile: Profile) -> String {
    let tokens: TokenStream = input.parse().unwrap();
    gpu_task_in(tokens, &environment(scratch), profile, call_line).to_string()
}

/// Whether an expansion is an error (`{ ::core::compile_error!{..} Task::new(..) }`) rather than a kernel.
fn failed(expansion: &str) -> bool {
    expansion.starts_with("{ :: core :: compile_error")
}

/// The generated module's name, `__gust_pf_<hash16>`.
fn module_name(expansion: &str) -> String {
    let start = expansion.find("mod __gust_pf_").expect(expansion) + "mod ".len();
    expansion[start..]
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect()
}

/// The Slang of the one kernel a call exports.
fn slang_of(input: &str, profile: Profile) -> String {
    let scratch = Scratch::new("slang");
    let expansion = expand(input, &scratch, 1, profile);
    assert!(!failed(&expansion), "{expansion}");
    let files = scratch.files(".slang");
    assert_eq!(files.len(), 1, "{files:?}");
    scratch.read(&files[0])
}

const FREE_1D: &str = "n, [a: &[f32], k: f32], |i| -> f32 { a[i] * k }";
const FREE_2D: &str = "(w, h), [a: &[u32]], |x, y| -> u32 { a[x] + y }";
const IN_PLACE: &str = "&mut data, [data: &mut [f32]], |i| { data[i] = data[i] * 0.5; }";

// ---- the lowering ----

#[test]
fn a_1d_stage_writes_its_tail_to_the_result_buffer_at_its_own_index() {
    let slang = slang_of(FREE_1D, Profile::Other);
    assert!(slang.contains("[numthreads(256, 1, 1)]"), "{slang}");
    // The kernel is `par_for!`'s: the extent record, the guard, the captures, then the result buffer last.
    assert!(slang.contains("struct __GustExtent"), "{slang}");
    assert!(
        slang.contains("RWStructuredBuffer<float> __gust_task_out"),
        "{slang}"
    );
    assert!(
        slang.contains("__gust_task_out[__gust_gid.x] = (a[i] * k);"),
        "{slang}"
    );
    let order = |needle: &str| {
        slang
            .find(needle)
            .unwrap_or_else(|| panic!("{needle} in {slang}"))
    };
    assert!(
        order("StructuredBuffer<float> a") < order("RWStructuredBuffer<float> __gust_task_out")
    );
}

#[test]
fn a_2d_stage_is_a_2d_launch_and_writes_row_major() {
    let slang = slang_of(FREE_2D, Profile::Other);
    assert!(slang.contains("[numthreads(16, 16, 1)]"), "{slang}");
    assert!(
        slang.contains(
            "__gust_task_out[((__gust_gid.y * __gust_ext.__gust_ex) + __gust_gid.x)] = (a[x] + y);"
        ),
        "{slang}"
    );
}

#[test]
fn an_in_place_stage_has_no_result_buffer_and_writes_its_target() {
    let slang = slang_of(IN_PLACE, Profile::Other);
    assert!(!slang.contains("task_out"), "{slang}");
    assert!(slang.contains("RWStructuredBuffer<float> data"), "{slang}");
    assert!(slang.contains("data[i] = (data[i] * 0.5);"), "{slang}");
}

#[test]
fn a_stage_exports_through_the_par_for_path_with_no_new_record_kind() {
    let scratch = Scratch::new("records");
    let expansion = expand(FREE_1D, &scratch, 7, Profile::Other);
    assert!(!failed(&expansion), "{expansion}");
    // One artifact (`.slang`, `.kernel.json`) and one sidecar per call site: exactly the files `par_for!` writes.
    assert_eq!(scratch.files(".slang").len(), 1);
    let kernels = scratch.files(".kernel.json");
    assert_eq!(kernels.len(), 1, "{kernels:?}");
    let sidecars = scratch.files(".site.json");
    assert_eq!(sidecars.len(), 1, "{sidecars:?}");
    let record = scratch.read(&kernels[0]);
    assert!(
        record.contains("\"schema\": 2") || record.contains("\"schema\":2"),
        "{record}"
    );
    assert!(!record.contains("\"source\""), "{record}");
    let sidecar = scratch.read(&sidecars[0]);
    assert!(sidecar.contains('7'), "{sidecar}");
}

#[test]
fn two_calls_of_one_body_are_one_artifact_and_two_sidecars() {
    let scratch = Scratch::new("identity");
    let first = expand(FREE_1D, &scratch, 3, Profile::Other);
    let spelled = "n , [ a : &[float] , k : float ] , | i | -> float { a [ i ] * k }";
    let second = expand(spelled, &scratch, 9, Profile::Other);
    assert_eq!(module_name(&first), module_name(&second));
    assert_eq!(scratch.files(".kernel.json").len(), 1);
    assert_eq!(scratch.files(".site.json").len(), 2);
}

#[test]
fn bodies_that_lower_differently_get_different_module_names() {
    let scratch = Scratch::new("different");
    let one = expand(FREE_1D, &scratch, 1, Profile::Other);
    let other = expand(
        "n, [a: &[f32], k: f32], |i| -> f32 { a[i] + k }",
        &scratch,
        1,
        Profile::Other,
    );
    assert_ne!(module_name(&one), module_name(&other));
}

// ---- the host side ----

#[test]
fn the_host_function_builds_the_call_and_submits_through_the_one_runtime_entry_point() {
    let scratch = Scratch::new("host");
    let text = expand(FREE_1D, &scratch, 1, Profile::Other);
    // The closure builds the `Call` and `submit_and_read` makes every submission: the host function names neither
    // a submission (`submit_extent`, `submit_call`, `dispatch_extent`; the kernel's module defines them, the host
    // function must not call them), nor the read-back, nor a wait.
    let host = &text[text.find("fn __gust_task").expect(&text)..];
    assert!(
        host.contains(":: gust :: task :: submit_and_read"),
        "{host}"
    );
    assert!(host.contains("run :: call_extent"), "{host}");
    for submission in [
        "submit_extent",
        "submit_call",
        "dispatch_extent",
        "dispatch_call",
        "readback",
        "to_vec_async",
    ] {
        assert!(!host.contains(submission), "{submission} in {host}");
    }
    // A task runs on `wasm32` too: it has no `compile_error!` behind that target, unlike `par_for!`.
    assert!(!text.contains("blocks until the device is done"), "{text}");
    assert!(text.contains(":: gust :: task :: Task :: new"), "{text}");
}

/// The result buffer has a reserved name no capture can have, so a capture called `task_out` is an ordinary one.
#[test]
fn a_capture_named_task_out_does_not_collide_with_the_result_buffer() {
    let slang = slang_of(
        "n, [task_out: &[f32]], |i| -> f32 { task_out[i] }",
        Profile::Other,
    );
    assert!(
        slang.contains("StructuredBuffer<float> task_out"),
        "{slang}"
    );
    assert!(
        slang.contains("RWStructuredBuffer<float> __gust_task_out"),
        "{slang}"
    );
}

#[test]
fn the_cpu_profile_names_no_gpu_api_and_the_other_profile_names_the_default_device() {
    let scratch = Scratch::new("profiles");
    let cpu = expand(FREE_1D, &scratch, 1, Profile::Cpu);
    assert!(!failed(&cpu), "{cpu}");
    assert!(!cpu.contains("gust_wgpu"), "{cpu}");
    assert!(cpu.contains("CpuDevice :: new ()"), "{cpu}");
    let other = expand(FREE_1D, &scratch, 1, Profile::Other);
    assert!(other.contains("gust_wgpu :: default_device"), "{other}");
}

#[test]
fn the_on_clause_names_the_device_and_the_default_is_not_opened() {
    let scratch = Scratch::new("on");
    let text = expand(
        "on(&device); n, [a: &[f32], k: f32], |i| -> f32 { a[i] * k }",
        &scratch,
        1,
        Profile::Other,
    );
    assert!(!failed(&text), "{text}");
    assert!(text.contains("let __gust_given = & device ;"), "{text}");
    assert!(!text.contains("default_device"), "{text}");
}

#[test]
fn a_stage_with_no_captures_needs_no_list() {
    let scratch = Scratch::new("nolist");
    let text = expand("n, |i| -> u32 { i * 2u32 }", &scratch, 1, Profile::Other);
    assert!(!failed(&text), "{text}");
}

// ---- the diagnostics ----

fn rejected(input: &str, code: Code) {
    let scratch = Scratch::new("rejected");
    let text = expand(input, &scratch, 1, Profile::Other);
    assert!(failed(&text), "{input}\n{text}");
    assert_rendered_code(&text, code);
    // One mistake is one error: the value that follows is a task of the right type, and nothing was exported.
    assert_eq!(text.matches("compile_error").count(), 1, "{text}");
    assert!(scratch.files(".slang").is_empty(), "{input}");
}

#[test]
fn a_call_that_is_not_one_of_the_forms_is_e1001() {
    for input in [
        // no closure
        "n, [a: &[f32]], 5",
        // three parameters
        "n, |a, b, c| -> u32 { a }",
        // a pattern that is not an identifier
        "n, |(a, b)| -> u32 { a }",
        // no result type on a free stage
        "n, [a: &[f32]], |i| { a[i]; }",
        // a result type on an in-place stage
        "&mut data, [data: &mut [f32]], |i| -> f32 { data[i] }",
        // a 2-D in-place stage
        "&mut data, [data: &mut [f32]], |x, y| { data[x] = 1.0; }",
        // a tuple shape for a 1-D stage, a literal for a 2-D one, a triple for a 2-D one
        "(a, b), |i| -> u32 { i }",
        "4, |x, y| -> u32 { x }",
        "(a, b, c), |x, y| -> u32 { x }",
        // the body does not end in its result
        "n, |i| -> u32 { let a = i; }",
        // a `move` closure
        "n, move |i| -> u32 { i }",
        // a resident capture
        "n, [a: &GpuVec<f32>], |i| -> f32 { a[i] }",
        // an in-place target that is not a variable
        "&mut self.data, [data: &mut [f32]], |i| { data[i] = 1.0; }",
        // something after the closure
        "n, |i| -> u32 { i } extra",
        // the hidden form of `par_for!`
        "descriptor; n, |i| -> u32 { i }",
        // no shape
        "|i| -> u32 { i }",
    ] {
        rejected(input, Code::TaskForm);
    }
}

#[test]
fn a_capture_whose_element_type_the_macro_cannot_see_is_e1002_and_names_the_entry() {
    for (input, entry) in [
        ("n, [a: &Vec<f32>], |i| -> f32 { a[i] }", "`a: &[f32]`"),
        ("n, [a: &[Foo]], |i| -> f32 { 1.0 }", "`a: &[f32]`"),
        ("n, [a: &[bool]], |i| -> u32 { 1u32 }", "`a: &[u32]`"),
        ("n, [a: f64], |i| -> f32 { 1.0 }", "`a: &[f32]`"),
        ("n, [a: Vec<u32>], |i| -> f32 { 1.0 }", "`a: &[f32]`"),
        // a name of the body that the list does not have: the entry to write is named, for a slice and a scalar
        ("n, |i| -> f32 { a[i] }", "`a: &[f32]`"),
        ("n, [k: f32], |i| -> f32 { a[i] * k }", "`a: &[f32]`"),
        (
            "n, [a: &[f32]], |i| -> f32 { a[i] * scale }",
            "`scale: f32`",
        ),
        ("n, |i| -> u32 { n }", "`n: f32`"),
        (
            "&mut data, [data: &mut [f32]], |i| { data[i] = data[i] * k; }",
            "`k: f32`",
        ),
        // the form follows the use: an index use never suggests a scalar, any other use never a slice
        ("n, |i| -> f32 { (a)[i] }", "`a: &[f32]`"),
        ("n, |i| -> f32 { a[i].x }", "`a: &[f32]`"),
        // an in-place target with no entry, and one whose entry is read-only
        ("&mut data, |i| { data[i] = 1.0; }", "`data: &mut [f32]`"),
        (
            "&mut data, [data: &[f32]], |i| { data[i] = 1.0; }",
            "`data: &mut [T]`",
        ),
    ] {
        rejected(input, Code::TaskCapture);
        let scratch = Scratch::new("entry");
        let text = expand(input, &scratch, 1, Profile::Other);
        assert!(text.contains(entry), "{entry} not in {text}");
    }
    // A name the body uses that the list lacks names one form: the slice for an index use, the scalar otherwise.
    for (input, name, scalar) in [
        ("n, |i| -> f32 { a[i] }", "a", false),
        ("n, [k: f32], |i| -> f32 { a[i] * k }", "a", false),
        ("n, [a: &[f32]], |i| -> f32 { a[i] * scale }", "scale", true),
        ("n, |i| -> u32 { n }", "n", true),
        (
            "&mut data, [data: &mut [f32]], |i| { data[i] = data[i] * k; }",
            "k",
            true,
        ),
    ] {
        let scratch = Scratch::new("form");
        let text = expand(input, &scratch, 1, Profile::Other);
        let (this, other) = if scalar {
            (format!("`{name}: f32`"), format!("`{name}: &[f32]`"))
        } else {
            (format!("`{name}: &[f32]`"), format!("`{name}: f32`"))
        };
        assert!(text.contains(&this), "{this} not in {text}");
        assert!(!text.contains(&other), "{other} in {text}");
    }
}

/// Names bound in the body, parameters, list entries and callees are not missing entries.
#[test]
fn names_the_body_binds_are_not_missing_list_entries() {
    let scratch = Scratch::new("bound");
    for input in [
        "n, [a: &[f32], k: f32], |i| -> f32 { let v = a[i]; let w = v * k; w + v }",
        "n, [a: &[f32]], |i| -> f32 { let mut s = 0.0; for j in 0u32..4u32 { s = s + a[j]; } s }",
        "(w, h), [a: &[u32]], |x, y| -> u32 { a[x] + y }",
        "n, [a: &[u32], k: u32], |_| -> u32 { k }",
    ] {
        let text = expand(input, &scratch, 1, Profile::Other);
        assert!(!failed(&text), "{input}\n{text}");
    }
    // The shapes that bind or name something without being a list entry: whatever else the dialect says of them, it is
    // not E1002.
    for input in [
        // a nested closure parameter
        "n, [a: &[f32]], |i| -> f32 { let f = |t: f32| t + 1.0; f(a[i]) }",
        // a `match` binding
        "n, [a: &[f32]], |i| -> f32 { match i { 0u32 => 1.0, k => a[k] } }",
        // a prelude call
        "n, [a: &[f32]], |i| -> f32 { subgroup_add(a[i]) }",
        "n, [a: &[f32]], |i| -> f32 { abs(a[i]) }",
        // a method receiver (a parameter and a local)
        "n, [a: &[f32]], |i| -> f32 { let v = a[i]; v.abs() }",
        "n, [a: &[f32]], |i| -> u32 { i.min(3u32) }",
        // struct shorthand
        "n, [a: &[f32]], |i| -> Vec2 { let x = a[i]; let y = 1.0; Vec2 { x, y } }",
    ] {
        let text = expand(input, &scratch, 1, Profile::Other);
        assert!(!text.contains("GUST-E1002"), "{input}\n{text}");
    }
}

#[test]
fn a_write_to_a_capture_is_e1003() {
    for input in [
        // an assignment, a compound assignment and a write through a field or a nested index
        "n, [a: &[f32]], |i| -> f32 { a[i] = 1.0; a[i] }",
        "n, [a: &[f32]], |i| -> f32 { a[i] += 1.0; a[i] }",
        "n, [a: &[Vec2]], |i| -> f32 { a[i].x = 1.0; a[i].x }",
        "n, [k: f32], |i| -> f32 { k = 2.0; k }",
        // `&mut` on anything but the target, in a free stage and in an in-place one
        "n, [a: &[f32]], |i| -> f32 { let r = &mut a[i]; *r }",
        "&mut data, [data: &mut [f32], other: &[f32]], |i| { let r = &mut other[i]; data[i] = *r; }",
        // a `&mut [T]` host slice that is not the target
        "n, [a: &mut [f32]], |i| -> f32 { a[i] }",
        "&mut data, [data: &mut [f32], b: &mut [f32]], |i| { data[i] = b[i]; }",
    ] {
        rejected(input, Code::TaskWrite);
    }
}

#[test]
fn the_in_place_stage_may_write_its_own_target() {
    let scratch = Scratch::new("target");
    for input in [
        IN_PLACE,
        "&mut data, [data: &mut [f32]], |i| { data[i] += 1.0; }",
        "&mut data, [data: &mut [f32], k: f32], |i| { let v = data[i]; data[i] = v * k; }",
    ] {
        let text = expand(input, &scratch, 1, Profile::Other);
        assert!(!failed(&text), "{input}\n{text}");
    }
}

#[test]
fn an_index_of_the_wrong_rank_is_e1007() {
    for input in [
        // a tuple index of a host slice, in a 1-D and a 2-D stage, and of the in-place target
        "n, [a: &[f32]], |i| -> f32 { a[(i, i)] }",
        "(w, h), [a: &[f32]], |x, y| -> f32 { a[(x, y)] }",
        "(w, h), [a: &[f32]], |x, y| -> f32 { a[(x, y, 0u32)] }",
        "&mut data, [data: &mut [f32]], |i| { data[(i, i)] = 1.0; }",
    ] {
        rejected(input, Code::TaskIndexRank);
    }
}

#[test]
fn a_read_of_the_in_place_target_at_another_index_is_e1008() {
    for input in [
        "&mut data, [data: &mut [f32]], |i| { data[i] = data[i + 1u32]; }",
        "&mut data, [data: &mut [f32]], |i| { data[i + 1u32] = 1.0; }",
        "&mut data, [data: &mut [f32]], |i| { data[0u32] = data[i]; }",
        "&mut data, [data: &mut [f32], p: &[u32]], |i| { data[i] = data[p[i]]; }",
        // the own index bound again: a `let`, a `for`, a closure parameter and a `match` arm of that name hide a shifted
        // index (read or write) behind it, so the two would differ
        "&mut data, [data: &mut [f32]], |i| { let i = i + 1u32; data[i] = data[i] * 0.5; }",
        "&mut data, [data: &mut [f32]], |i| { for i in 0u32..4u32 { data[i] = 0.0; } }",
        "&mut data, [data: &mut [f32]], |i| { let f = |i| i + 1u32; data[f(i)] = 0.0; }",
        "&mut data, [data: &mut [f32]], |i| { match i + 1u32 { i => { data[i] = 0.0; } } }",
        "&mut data, [data: &mut [f32]], |i| { let (i, _) = (i + 1u32, 0u32); data[i] = 0.0; }",
    ] {
        rejected(input, Code::TaskInPlaceRead);
    }
    // A read at another index of a capture that is not the target is an ordinary read.
    let scratch = Scratch::new("neighbour");
    let text = expand(
        "&mut data, [data: &mut [f32], other: &[f32]], |i| { data[i] = other[i + 1u32]; }",
        &scratch,
        1,
        Profile::Other,
    );
    assert!(!failed(&text), "{text}");
    // Another name for the closure's parameter is the same stage, and a new value under another name is not a
    // rebinding of the index.
    for input in [
        "&mut data, [data: &mut [f32]], |k| { data[k] = data[k] * 0.5; }",
        "&mut data, [data: &mut [f32]], |i| { let j = i + 1u32; data[i] = data[i] + 1.0; }",
        "&mut data, [data: &mut [f32]], |i| { for step in 0u32..4u32 { data[i] = data[i] + 1.0; } }",
    ] {
        let text = expand(input, &scratch, 1, Profile::Other);
        assert!(!failed(&text), "{input}\n{text}");
    }
}

/// The probe of fix round 2: a name bound to the target expanded cleanly before the rule, so the write and the read
/// through it escaped E1008.
#[test]
fn an_alias_of_the_in_place_target_is_e1008() {
    for input in [
        "&mut data, [data: &mut [f32]], |i| { let d = data; d[i + 1u32] = 0.0; }",
        "&mut data, [data: &mut [f32]], |i| { let d = data; data[i] = d[i + 1u32]; }",
        "&mut data, [data: &mut [f32]], |i| { let d = (data); d[i + 1u32] = 0.0; }",
        "&mut data, [data: &mut [f32], o: &[f32]], |i| { let d = o; data[i] = d[i]; let e = data; e[i] = 0.0; }",
        "&mut data, [data: &mut [f32]], |i| { match data { d => { d[i + 1u32] = 0.0; } } }",
        "&mut data, [data: &mut [f32]], |i| { if let d = data { d[i + 1u32] = 0.0; } }",
    ] {
        rejected(input, Code::TaskInPlaceRead);
    }
    // A free stage has no target to hide, and a copy of a value is not an alias.
    let scratch = Scratch::new("alias");
    for input in [
        "n, [a: &[f32]], |i| -> f32 { let d = a; d[i + 1u32] }",
        "&mut data, [data: &mut [f32]], |i| { let v = data[i]; data[i] = v + 1.0; }",
    ] {
        let text = expand(input, &scratch, 1, Profile::Other);
        assert!(!failed(&text), "{input}\n{text}");
    }
}

#[test]
fn a_dialect_error_in_the_body_keeps_its_own_code() {
    // A call to a function outside the module is E0302, as in `par_for!`: the stage is a kernel like any other.
    let scratch = Scratch::new("body");
    let text = expand("n, |i| -> u32 { outside(i) }", &scratch, 1, Profile::Other);
    assert!(failed(&text), "{text}");
    assert_rendered_code(&text, Code::UnknownCall);
}

#[test]
fn a_bool_element_of_a_batch_stage_is_e1004_with_the_fix() {
    // A `bool` result type (also raw), a `bool` handle the stage reads (also raw), and a `bool` in-place target, each
    // written as `gpu_batch!` writes a stage (the hidden clause, and the entry it makes for a handle).
    for input in [
        "batch(b, \"flags\"); n, |i| -> bool { i > 1u32 }",
        "batch(b, \"flags\"); n, |i| -> r#bool { i > 1u32 }",
        "batch(b, \"flags\"); n, [a: Stage<bool>], |i| -> u32 { 1u32 }",
        "batch(b, \"flags\"); n, [a: Stage<r#bool>], |i| -> u32 { 1u32 }",
        "batch(b, \"flags\"); &mut a, [a: &mut Stage<bool>], |i| { a[i] = true; }",
    ] {
        rejected(input, Code::BatchElementBool);
        let scratch = Scratch::new("bool");
        let text = expand(input, &scratch, 1, Profile::Other);
        assert!(text.contains("derive(GpuEnum)"), "{input}\n{text}");
    }
}

#[test]
fn a_bool_outside_a_batch_keeps_its_code() {
    // Not a batch: the `bool` slice entry is still E1002 (the pinned text of s2a1), a `bool` result still E0720.
    rejected("n, [a: &[bool]], |i| -> u32 { 1u32 }", Code::TaskCapture);
    rejected("n, |i| -> bool { true }", Code::ParForBinding);
}

#[test]
fn the_documented_fix_and_a_bool_parameter_or_scalar_of_a_batch_stage_are_accepted() {
    // The fix E1004 names (a `u32` of `0` and `1`, written with a typed `let` because a value `if` is not a stage's
    // tail), and the `bool` values that are not elements: a parameter read as `p.get()` and a scalar.
    let scratch = Scratch::new("bool-ok");
    for input in [
        "batch(b, \"x\"); n, |i| -> u32 { let v: u32 = if i > 2u32 { 1u32 } else { 0u32 }; v }",
        "batch(b, \"x\"); n, [flag: Param<bool>], |i| -> u32 { let v: u32 = if flag.get() { 1u32 } else { 0u32 }; v }",
        "batch(b, \"x\"); n, [flag: bool], |i| -> u32 { let v: u32 = if flag { 1u32 } else { 0u32 }; v }",
    ] {
        let text = expand(input, &scratch, 1, Profile::Other);
        assert!(!failed(&text), "{input}\n{text}");
    }
}

// ---- a fused pair (pf.sib M, slice 1) ----

const FUSED: &str = "batch(b, \"a\"); fused(\"c\"); n, [x: Stage<u32>, y: Stage<u32>], |i| -> u32 { x[i] + y[i] * 2u32 }, \
                     n, [x: Stage<u32>, y: Stage<u32>], |j| -> u32 { x[j] * y[j] }";

/// The Slang of the kernel of `expansion` that has the second result buffer, among the kernels the call exported.
fn fused_slang(scratch: &Scratch) -> String {
    let slangs: Vec<String> = scratch
        .files(".slang")
        .iter()
        .map(|name| scratch.read(name))
        .filter(|slang| slang.contains("__gust_task_out2"))
        .collect();
    assert_eq!(slangs.len(), 1, "{slangs:?}");
    slangs[0].clone()
}

#[test]
fn a_fused_pair_exports_the_fused_kernel_and_both_members() {
    let scratch = Scratch::new("fused");
    let text = expand(FUSED, &scratch, 1, Profile::Other);
    assert!(!failed(&text), "{text}");
    // Three kernels, each of its own key: the fused one and the two stages as written (the fallback of a device that
    // does not fuse, or that cannot take the fused kernel's bindings).
    assert_eq!(scratch.files(".kernel.json").len(), 3, "{text}");
    assert_eq!(text.matches("mod __gust_pf_").count(), 3, "{text}");
    // The decision is the builder's, per pair, at build: the fused kernel's descriptor.
    assert!(text.contains("b . fuses (& < __gust_pf_"), "{text}");
    assert!(text.contains("finish_pair"), "{text}");
    assert!(text.contains("output_named"), "{text}");
    assert!(text.contains("fused_reads"), "{text}");
}

#[test]
fn the_fused_kernel_has_two_results_each_written_in_a_block_of_its_own() {
    let scratch = Scratch::new("fused-slang");
    let text = expand(FUSED, &scratch, 1, Profile::Other);
    assert!(!failed(&text), "{text}");
    let slang = fused_slang(&scratch);
    for buffer in ["__gust_task_out", "__gust_task_out2"] {
        assert!(
            slang.contains(&format!("RWStructuredBuffer<uint> {buffer}")),
            "{buffer}: {slang}"
        );
    }
    // Each stage's body and store in a block, so that neither sees the other's locals; the second's loop variable is
    // its own.
    assert!(
        slang.contains("__gust_task_out[__gust_gid.x] = (x[i] + (y[i] * uint(2)));"),
        "{slang}"
    );
    assert!(slang.contains("var j = __gust_gid.x;"), "{slang}");
    assert!(
        slang.contains("__gust_task_out2[__gust_gid.x] = (x[j] * y[j]);"),
        "{slang}"
    );
    // The inputs both read are bound once.
    assert_eq!(
        slang.matches("StructuredBuffer<uint> x").count(),
        1,
        "{slang}"
    );
}

#[test]
fn the_fused_kernel_record_is_the_golden() {
    let scratch = Scratch::new("fused-record");
    let text = expand(FUSED, &scratch, 1, Profile::Other);
    assert!(!failed(&text), "{text}");
    let records: Vec<String> = scratch
        .files(".kernel.json")
        .iter()
        .map(|name| scratch.read(name))
        .filter(|record| record.contains("__gust_task_out2"))
        .collect();
    assert_eq!(records.len(), 1, "{records:?}");
    assert_eq!(
        records[0],
        include_str!("../../tests/golden/fused.kernel.json").replace("\r\n", "\n")
    );
}

#[test]
fn a_fused_pair_that_is_not_two_free_one_dimensional_stages_of_one_shape_is_refused() {
    let free = "[x: Stage<u32>, y: Stage<u32>], |i| -> u32 { x[i] + y[i] }";
    for (what, input) in [
        (
            "a different shape",
            format!("batch(b, \"a\"); fused(\"c\"); n, {free}, m, {free}"),
        ),
        (
            "a 2-D stage",
            format!(
                "batch(b, \"a\"); fused(\"c\"); n, {free}, n, [x: Stage<u32>], |p, q| -> u32 {{ x[p] + q }}"
            ),
        ),
        (
            "an in-place stage",
            format!(
                "batch(b, \"a\"); fused(\"c\"); n, {free}, &mut x, [x: &mut Stage<u32>], |i| {{ x[i] = 1u32; }}"
            ),
        ),
        (
            "a handle of two element types",
            format!(
                "batch(b, \"a\"); fused(\"c\"); n, {free}, n, [x: Stage<f32>, y: Stage<u32>], |i| -> u32 {{ y[i] }}"
            ),
        ),
    ] {
        let scratch = Scratch::new("fused-refused");
        let text = expand(&input, &scratch, 1, Profile::Other);
        assert!(failed(&text), "{what}: {input}\n{text}");
        assert_rendered_code(&text, Code::BatchForm);
        assert_eq!(text.matches("compile_error").count(), 1, "{what}: {text}");
        assert!(scratch.files(".slang").is_empty(), "{what}");
    }
}

#[test]
fn a_stage_that_is_not_fused_expands_as_it_did() {
    // No `fused(..)` clause: one kernel, no builder decision, the handle of one result.
    let scratch = Scratch::new("unfused");
    let text = expand(
        "batch(b, \"a\"); n, [x: Stage<u32>, y: Stage<u32>], |i| -> u32 { x[i] + y[i] * 2u32 }",
        &scratch,
        1,
        Profile::Other,
    );
    assert!(!failed(&text), "{text}");
    assert_eq!(scratch.files(".kernel.json").len(), 1);
    for part in [
        "fuses",
        "finish_pair",
        "output_named",
        "fused_reads",
        "abandon_pair",
    ] {
        assert!(!text.contains(part), "{part}: {text}");
    }
}

#[test]
fn a_loop_variable_that_is_the_other_stages_handle_is_refused() {
    let scratch = Scratch::new("fused-clash");
    let text = expand(
        "batch(b, \"a\"); fused(\"c\"); n, [x: Stage<u32>, y: Stage<u32>], |i| -> u32 { x[i] + y[i] }, \
         n, [x: Stage<u32>, y: Stage<u32>], |x| -> u32 { y[x] }",
        &scratch,
        1,
        Profile::Other,
    );
    assert!(failed(&text), "{text}");
    assert_rendered_code(&text, Code::ParForBinding);
    assert!(scratch.files(".slang").is_empty());
}

// ---- a fused chain (m14.pfcm): the second stage reads the first one's result at its own index ----

const CHAIN: &str = "batch(b, \"a\"); fused(\"c\", chain); n, [x: Stage<u32>, y: Stage<u32>], |i| -> u32 { x[i] + y[i] * 2u32 }, \
                     n, [a: Stage<u32>, y: Stage<u32>], |j| -> u32 { a[j] * y[j] }";

#[test]
fn a_fused_chain_exports_the_fused_kernel_its_split_and_both_members() {
    let scratch = Scratch::new("chain");
    let text = expand(CHAIN, &scratch, 1, Profile::Other);
    assert!(!failed(&text), "{text}");
    assert_eq!(scratch.files(".kernel.json").len(), 3, "{text}");
    // Every body (the fused kernel and the two members) has a split record of its own, `split_of` its key.
    let every = scratch.every_file(".kernel.json");
    assert_eq!(every.len(), 6, "{every:?}");
    let mut owners: Vec<String> = every
        .iter()
        .filter(|name| scratch.is_split(name))
        .map(|name| {
            let record = scratch.read(name);
            let at = record.find("\"split_of\": \"").expect(&record) + "\"split_of\": \"".len();
            record[at..at + 16].to_owned()
        })
        .collect();
    owners.sort();
    let mut bodies = keys_of(&scratch);
    bodies.sort();
    assert_eq!(owners, bodies, "the splits name the three bodies");
    assert_eq!(text.matches("mod __gust_pf_").count(), 3, "{text}");
    for part in [
        "b . fuses (& < __gust_pf_",
        "finish_pair",
        "par_for_chain_a",
    ] {
        assert!(text.contains(part), "{part}: {text}");
    }
}

#[test]
fn the_fused_chain_kernel_stores_both_results_and_binds_the_producer_as_a_result_not_a_view() {
    let scratch = Scratch::new("chain-slang");
    let text = expand(CHAIN, &scratch, 1, Profile::Other);
    assert!(!failed(&text), "{text}");
    let slang = fused_slang(&scratch);
    for buffer in ["__gust_task_out", "__gust_task_out2"] {
        assert!(
            slang.contains(&format!("RWStructuredBuffer<uint> {buffer}")),
            "{buffer}: {slang}"
        );
    }
    // The first value is stored and kept in a local; the second stage reads the local, not a buffer named like the
    // producer.
    assert!(slang.contains("par_for_chain_a"), "{slang}");
    assert!(
        !slang.contains("StructuredBuffer<uint> a"),
        "no view of the producer: {slang}"
    );
    assert!(
        !slang.contains("a[j]") && !slang.contains("a[i]"),
        "{slang}"
    );
    assert_eq!(
        slang.matches("StructuredBuffer<uint> y").count(),
        1,
        "{slang}"
    );
}

#[test]
fn a_hand_written_chain_clause_names_the_first_stage_or_is_a_compile_error() {
    let first = "[x: Stage<u32>, y: Stage<u32>], |i| -> u32 { x[i] + y[i] }";
    for (what, second) in [
        (
            "no read of the producer by its name",
            "[x: Stage<u32>], |i| -> u32 { x[i] }",
        ),
        (
            "a read of the producer at another index",
            "[a: Stage<u32>], |i| -> u32 { a[i + 1u32] }",
        ),
        (
            "a rebinding of the producer",
            "[a: Stage<u32>], |i| -> u32 { let a = 3u32; a + a }",
        ),
    ] {
        let input = format!("batch(b, \"a\"); fused(\"c\", chain); n, {first}, n, {second}");
        let scratch = Scratch::new("chain-refused");
        let text = expand(&input, &scratch, 1, Profile::Other);
        assert!(failed(&text), "{what}: {input}\n{text}");
        assert!(scratch.files(".slang").is_empty(), "{what}");
    }
}

#[test]
fn a_chain_over_a_struct_element_is_refused_by_name() {
    let input = "batch(b, \"a\"); fused(\"c\", chain); enums { pub struct Row { pub life: f32, pub flags: u32 } } \
                 n, [x: Stage<u32>], |i| -> Row { Row { life: 1.0f32, flags: x[i] } }, \
                 n, [a: Stage<Row>], |i| -> u32 { a[i].flags }";
    let scratch = Scratch::new("chain-struct");
    let text = expand(input, &scratch, 1, Profile::Other);
    assert!(failed(&text), "{text}");
    assert!(text.contains("a chain is fused for a"), "{text}");
    assert!(
        text.contains("and `Row` is not one"),
        "the type as the user wrote it: {text}"
    );
}

#[test]
fn an_i32_chain_exports_a_signed_local_and_signed_buffers() {
    let input = "batch(b, \"a\"); fused(\"c\", chain); n, [x: Stage<i32>, y: Stage<i32>], |i| -> i32 { x[i] - y[i] }, \
                 n, [a: Stage<i32>, y: Stage<i32>], |j| -> i32 { a[j] * y[j] }";
    let scratch = Scratch::new("chain-i32");
    let text = expand(input, &scratch, 1, Profile::Other);
    assert!(!failed(&text), "{text}");
    let slang = fused_slang(&scratch);
    assert!(slang.contains("par_for_chain_a"), "{slang}");
    for buffer in ["__gust_task_out", "__gust_task_out2"] {
        assert!(
            slang.contains(&format!("RWStructuredBuffer<int> {buffer}")),
            "{buffer}: {slang}"
        );
    }
    assert!(
        slang.contains("var par_for_chain_a = int(0);"),
        "the local is a signed zero: {slang}"
    );
}

#[test]
fn a_user_binding_named_like_the_chain_local_is_refused_in_either_stage() {
    for (what, first, second) in [
        (
            "the first stage",
            "[x: Stage<u32>], |i| -> u32 { let mut par_for_chain_a = x[i]; par_for_chain_a += 1u32; par_for_chain_a }",
            "[a: Stage<u32>], |j| -> u32 { a[j] * 2u32 }",
        ),
        (
            "the second stage",
            "[x: Stage<u32>], |i| -> u32 { x[i] + 1u32 }",
            "[a: Stage<u32>], |j| -> u32 { let par_for_chain_a = 7u32; a[j] + par_for_chain_a }",
        ),
    ] {
        let input = format!("batch(b, \"a\"); fused(\"c\", chain); n, {first}, n, {second}");
        let scratch = Scratch::new("chain-local-name");
        let text = expand(&input, &scratch, 1, Profile::Other);
        assert!(failed(&text), "{what}: {text}");
        assert!(text.contains("par_for_chain_a"), "{what}: {text}");
        assert!(text.contains("is refused"), "{what}: {text}");
        assert!(scratch.files(".slang").is_empty(), "{what}");
    }
}

#[test]
fn the_members_of_a_fused_chain_keep_the_keys_they_have_alone() {
    let scratch = Scratch::new("chain-members");
    let text = expand(CHAIN, &scratch, 1, Profile::Other);
    assert!(!failed(&text), "{text}");
    let fused = keys_of(&scratch);
    assert_eq!(fused.len(), 3, "{fused:?}");
    for alone in [
        "batch(b, \"a\"); n, [x: Stage<u32>, y: Stage<u32>], |i| -> u32 { x[i] + y[i] * 2u32 }",
        "batch(b, \"c\"); n, [a: Stage<u32>, y: Stage<u32>], |j| -> u32 { a[j] * y[j] }",
    ] {
        let solo = Scratch::new("chain-solo");
        let text = expand(alone, &solo, 1, Profile::Other);
        assert!(!failed(&text), "{text}");
        let keys = keys_of(&solo);
        assert_eq!(keys.len(), 1, "{keys:?}");
        assert!(
            fused.contains(&keys[0]),
            "the stage alone ({alone}) is not among the chain expansion's kernels: {fused:?}"
        );
    }
}

/// The `key` of each exported kernel record of an expansion.
fn keys_of(scratch: &Scratch) -> Vec<String> {
    scratch
        .files(".kernel.json")
        .iter()
        .map(|name| {
            let record = scratch.read(name);
            let start = record.find("\"key\": \"").expect(&record) + 8;
            record[start..start + 16].to_owned()
        })
        .collect()
}

#[test]
fn the_members_of_a_fused_pair_keep_the_keys_they_have_alone() {
    let scratch = Scratch::new("fused-members");
    let text = expand(FUSED, &scratch, 1, Profile::Other);
    assert!(!failed(&text), "{text}");
    let fused = keys_of(&scratch);
    assert_eq!(fused.len(), 3, "{fused:?}");
    for alone in [
        "batch(b, \"a\"); n, [x: Stage<u32>, y: Stage<u32>], |i| -> u32 { x[i] + y[i] * 2u32 }",
        "batch(b, \"c\"); n, [x: Stage<u32>, y: Stage<u32>], |j| -> u32 { x[j] * y[j] }",
    ] {
        let solo = Scratch::new("fused-solo");
        let text = expand(alone, &solo, 1, Profile::Other);
        assert!(!failed(&text), "{text}");
        let keys = keys_of(&solo);
        assert_eq!(keys.len(), 1, "{keys:?}");
        assert!(
            fused.contains(&keys[0]),
            "the stage alone ({alone}) is not among the fused expansion's kernels: {fused:?}"
        );
    }
}

#[test]
fn a_pair_with_an_enum_parameter_or_a_return_is_refused() {
    let free = "[x: Stage<u32>], |i| -> u32 { x[i] }";
    let mode = "# [repr (u32)] enum Mode { Square = 5u32 , Linear = 0u32 }";
    for (what, input) in [
        (
            "an enum parameter",
            format!(
                "batch(b, \"a\"); fused(\"c\"); enums {{ {mode} }} n, [x: Stage<u32>, mode: Param<Mode>], |i| -> u32 {{ \
                 let v: u32 = match mode.get() {{ Mode::Linear => x[i], Mode::Square => x[i] * x[i] }}; v }}, n, {free}"
            ),
        ),
        (
            "an enum element",
            format!(
                "batch(b, \"a\"); fused(\"c\"); enums {{ {mode} }} n, [x: Stage<Mode>], |i| -> u32 {{ \
                 match x[i] {{ Mode::Linear => 1u32, Mode::Square => 2u32 }} }}, n, {free}"
            ),
        ),
        (
            "a return in the first stage",
            format!(
                "batch(b, \"a\"); fused(\"c\"); n, [x: Stage<u32>], |i| -> u32 {{ if x[i] > 3u32 {{ return 1u32; }} x[i] }}, n, {free}"
            ),
        ),
        (
            "a return in the second stage",
            format!(
                "batch(b, \"a\"); fused(\"c\"); n, {free}, n, [x: Stage<u32>], |i| -> u32 {{ if x[i] > 3u32 {{ return 1u32; }} x[i] }}"
            ),
        ),
    ] {
        let scratch = Scratch::new("fused-refused2");
        let text = expand(&input, &scratch, 1, Profile::Other);
        assert!(failed(&text), "{what}: {input}\n{text}");
        assert_rendered_code(&text, Code::BatchForm);
        assert!(text.contains("is not fused"), "{what}: {text}");
        assert!(scratch.files(".slang").is_empty(), "{what}");
    }
}

#[test]
fn a_shape_that_calls_a_function_named_fused_is_not_the_clause() {
    let scratch = Scratch::new("fused-shape");
    let text = expand(
        "batch(b, \"a\"); fused(2u32), [x: Stage<u32>], |i| -> u32 { x[i] }",
        &scratch,
        1,
        Profile::Other,
    );
    assert!(!failed(&text), "{text}");
    assert!(text.contains("fused (2u32)"), "{text}");
    assert_eq!(scratch.files(".kernel.json").len(), 1);
}

// ---- `gpu_assert!` and `gpu_log!` in a stage body (m15.dbg1s, ruling Q19) ----

/// The text of a `gpu_task!` expansion with no export directory: a debug kernel cannot be exported (GUST-E0763), so the
/// tests that run with the switch on read the expansion itself.
pub(crate) fn expand_open(input: &str) -> String {
    let tokens: TokenStream = input.parse().unwrap();
    let environment = Environment {
        manifest_dir: None,
        export_dir: None,
        package: Some("demo".to_owned()),
        reported_file: Some("src/demo.rs".to_owned()),
    };
    gpu_task_in(tokens, &environment, Profile::Other, 1).to_string()
}

/// The one wrapper of the visibility table (ruling Q19, Q4 item 1): the same `bool` expression `value` as a plain
/// statement, as the condition of a `gpu_assert!` and inside the argument of a `gpu_log!`.
pub(crate) fn wrapped(value: &str) -> [(&'static str, String); 3] {
    [
        ("a statement", format!("let _t = {value};")),
        ("a gpu_assert!", format!("gpu_assert!({value});")),
        (
            "a gpu_log!",
            format!("gpu_log!(\"{{u}}\", ({value}) as u32);"),
        ),
    ]
}

/// The text with every space taken out, so that a lowered form is found whatever the token printer spaces.
fn squeezed(text: &str) -> String {
    text.split_whitespace().collect()
}

/// One row of the visibility table: the stage `template` (its `@@` is replaced by the statement) built three ways by
/// [`wrapped`], with the switch off and on. `expected` is the error all three must give, or `None` when all three are
/// accepted, and then every `needles` text (a lowered form, a capture) is in all three expansions.
pub(crate) fn table(template: &str, value: &str, expected: Option<Code>, needles: &[&str]) {
    for switch in [false, true] {
        let _forced = crate::slang::debug::force_switch(switch);
        for (form, statement) in wrapped(value) {
            let input = template.replace("@@", &statement);
            let text = expand_open(&input);
            let what = format!("switch {switch}, {form}, `{value}` in\n{input}\n{text}");
            match expected {
                Some(code) => {
                    assert!(failed(&text), "{what}");
                    assert_rendered_code(&text, code);
                    assert_eq!(text.matches("compile_error").count(), 1, "{what}");
                }
                None => {
                    assert!(!failed(&text), "{what}");
                    for needle in needles {
                        assert!(
                            squeezed(&text).contains(&squeezed(needle)),
                            "{needle}: {what}"
                        );
                    }
                }
            }
        }
    }
}

const TASK_FREE: &str = "n, [a: &[f32], b: &[f32]], |i| -> f32 { @@ a[i] }";
const TASK_IN_PLACE: &str =
    "&mut data, [data: &mut [f32], other: &[f32]], |i| { @@ data[i] = 1.0; }";

#[test]
fn a_gpu_assert_and_a_gpu_log_in_a_gpu_task_closure_are_accepted_with_the_switch_on_or_off() {
    // m15.dbg1s (ruling Q19): the stage body is a generated kernel's body, and an assert or a log there is a statement
    // of the kernel as it is in a written one: a free stage, an in-place stage, a statement in a block of the body.
    let inputs = [
        "n, [a: &[f32]], |i| -> f32 { gpu_assert!(a[i] < 10.0); a[i] }",
        "n, [a: &[f32]], |i| -> f32 { if a[i] > 0.0 { gpu_assert!(a[i] < 10.0); } a[i] }",
        "&mut data, [data: &mut [f32]], |i| { gpu_assert!(data[i] < 10.0); data[i] = 1.0; }",
        "n, [a: &[f32]], |i| -> f32 { gpu_log!(\"{f}\", a[i]); a[i] }",
        "&mut data, [data: &mut [f32]], |i| { gpu_log!(\"{f}\", data[i]); data[i] = 1.0; }",
        "debug = \"off\"; n, [a: &[f32]], |i| -> f32 { gpu_assert!(a[i] < 10.0); a[i] }",
    ];
    for switch in [false, true] {
        let _forced = crate::slang::debug::force_switch(switch);
        for input in inputs {
            let text = expand_open(input);
            assert!(!failed(&text), "switch {switch}: {input}\n{text}");
            // With the switch on every one is a debug kernel with the site of its macro (`debug = "off";` leaves the
            // automatic checks out, never the assert or the log); with it off the assert and the log emit nothing.
            assert_eq!(text.contains("__gust_debug"), switch, "{input}\n{text}");
        }
    }
}

#[test]
fn with_the_switch_unset_a_stage_with_an_assert_has_the_slang_and_the_key_of_the_stage_without_it()
{
    // m15.dbg1s: nothing of the assert or the log reaches the Slang, so the module's name (the hash of the lowered Slang)
    // is the same. A handle named only in the assert is the one case that adds a binding (the next test).
    let _off = crate::slang::debug::force_switch(false);
    for (without, with) in [
        (
            "n, [a: &[f32]], |i| -> f32 { a[i] }",
            "n, [a: &[f32]], |i| -> f32 { gpu_assert!(a[i] < 10.0); a[i] }",
        ),
        (
            "n, [a: &[f32]], |i| -> f32 { a[i] }",
            "n, [a: &[f32]], |i| -> f32 { gpu_log!(\"{f}\", a[i]); a[i] }",
        ),
        (
            "&mut data, [data: &mut [f32]], |i| { data[i] = 1.0; }",
            "&mut data, [data: &mut [f32]], |i| { gpu_assert!(data[i] < 10.0); data[i] = 1.0; }",
        ),
    ] {
        let (plain, asserting) = (Scratch::new("key plain"), Scratch::new("key assert"));
        let (plain_text, assert_text) = (
            expand(without, &plain, 1, Profile::Other),
            expand(with, &asserting, 1, Profile::Other),
        );
        assert!(!failed(&plain_text) && !failed(&assert_text), "{with}");
        assert_eq!(
            module_name(&plain_text),
            module_name(&assert_text),
            "{with}"
        );
        let (left, right) = (plain.files(".slang"), asserting.files(".slang"));
        assert_eq!(plain.read(&left[0]), asserting.read(&right[0]), "{with}");
        assert!(
            !asserting.read(&right[0]).contains("__gust_debug"),
            "{with}"
        );
    }
}

#[test]
fn a_gpu_assert_and_a_gpu_log_that_stay_refused_in_a_stage_keep_their_codes_in_both_switch_states()
{
    // Nested in a closure: E0761 and E0776 (the validator's, with the user's span). In expression position: E0313.
    // Malformed: E0760 and E0775, first, wherever the call is. A store or a block with a `let` in the argument: E0811.
    for switch in [false, true] {
        let _forced = crate::slang::debug::force_switch(switch);
        for (input, code) in [
            (
                "n, [a: &[f32]], |i| -> f32 { let f = |x: f32| -> f32 { gpu_assert!(x < 10.0); x }; f(a[i]) }",
                Code::GpuAssertPlace,
            ),
            (
                "n, [a: &[f32]], |i| -> f32 { let f = |x: f32| -> f32 { gpu_log!(\"{f}\", x); x }; f(a[i]) }",
                Code::GpuLogPlace,
            ),
            (
                "n, [a: &[f32]], |i| -> f32 { let _x = gpu_assert!(a[i] < 10.0); a[i] }",
                Code::MacroInModule,
            ),
            (
                "n, [a: &[f32]], |i| -> f32 { let _x = gpu_log!(\"{f}\", a[i]); a[i] }",
                Code::MacroInModule,
            ),
            (
                "n, [a: &[f32]], |i| -> f32 { gpu_assert!(a[i] < 10.0, 1); a[i] }",
                Code::GpuAssertForm,
            ),
            (
                "n, [a: &[f32]], |i| -> f32 { if a[i] > 0.0 { gpu_assert!(); } a[i] }",
                Code::GpuAssertForm,
            ),
            (
                "n, [a: &[f32]], |i| -> f32 { let f = |x: f32| -> f32 { gpu_assert!(x, x); x }; f(a[i]) }",
                Code::GpuAssertForm,
            ),
            (
                "n, [a: &[f32]], |i| -> f32 { gpu_log!(\"{u}\"); a[i] }",
                Code::GpuLogForm,
            ),
            (
                "n, [a: &[f32]], |i| -> f32 { gpu_log!(a[i]); a[i] }",
                Code::GpuLogForm,
            ),
            (
                "n, [a: &[f32]], |i| -> f32 { gpu_assert!({ let k = 1.0; a[i] < k }); a[i] }",
                Code::UnsupportedExpression,
            ),
            (
                "n, [a: &[f32]], |i| -> f32 { gpu_assert!(gpu_assert!(a[i] < 1.0, 2)); a[i] }",
                Code::GpuAssertForm,
            ),
        ] {
            rejected(input, code);
        }
    }
}

#[test]
fn any_other_macro_in_a_stage_body_is_a_compile_error_in_statement_and_expression_position() {
    // Ruling Q19, Q4 item 3: the passes that read a stage body do not enter the tokens of a macro, so a macro that the
    // validator accepted would be a hole in every rule of the table. None is accepted.
    let calls = [
        "println!(\"{}\", data[i + 1u32])",
        "format!(\"{}\", data[i + 1u32])",
        "assert!(data[i + 1u32] > 0.0)",
        "debug_assert!(data[i + 1u32] > 0.0)",
        "assert_eq!(data[i + 1u32], 0.0)",
        "matches!(data[i + 1u32], 0.0)",
        "dbg!(data[i + 1u32])",
        "vec![data[i + 1u32]]",
        "panic!(\"{}\", data[i + 1u32])",
        "unreachable!()",
        "todo!()",
        "stringify!(data)",
        "concat!(\"a\", \"b\")",
        "line!()",
        "include!(\"x.rs\")",
        "env!(\"HOME\")",
        "cfg!(test)",
        "my_macro!(data[i + 1u32])",
        "gust::gpu_assert_eq!(data[i], 0.0)",
    ];
    for switch in [false, true] {
        let _forced = crate::slang::debug::force_switch(switch);
        for call in calls {
            for input in [
                format!("&mut data, [data: &mut [f32]], |i| {{ {call}; data[i] = 1.0; }}"),
                format!("&mut data, [data: &mut [f32]], |i| {{ let _x = {call}; data[i] = 1.0; }}"),
                format!("n, [a: &[f32]], |i| -> f32 {{ let _x = {call}; a[i] }}"),
            ] {
                let text = expand_open(&input);
                assert!(failed(&text), "switch {switch}: {input}\n{text}");
            }
        }
    }
}

#[test]
fn the_visibility_table_for_a_stage_body_of_a_gpu_task() {
    // Ruling Q19, Q4 item 1: one expression, three ways (a statement, an assert, a log), the same outcome in each, with
    // the switch on and off. Standalone stages first; the stages of a batch are in `tests/batch.rs`.
    // A free stage reads any index of a capture.
    table(TASK_FREE, "a[i] > 0.0", None, &[]);
    table(TASK_FREE, "b[i + 1u32] > 0.0", None, &[]);
    // An in-place stage reads its target at its own index only, and binds its own index once.
    table(TASK_IN_PLACE, "data[i] > 0.0", None, &[]);
    table(TASK_IN_PLACE, "other[i + 1u32] > 0.0", None, &[]);
    table(
        TASK_IN_PLACE,
        "data[i + 1u32] > 0.0",
        Some(Code::TaskInPlaceRead),
        &[],
    );
    table(
        TASK_IN_PLACE,
        "{ let i = 0u32; data[i] > 0.0 }",
        Some(Code::TaskInPlaceRead),
        &[],
    );
    // A name the list does not have, a write to a capture, a pair index on a flat host slice.
    table(TASK_FREE, "missing[i] > 0.0", Some(Code::TaskCapture), &[]);
    table(
        TASK_FREE,
        "{ b[i] = 1.0; true }",
        Some(Code::TaskWrite),
        &[],
    );
    table(TASK_FREE, "a[(i, i)] > 0.0", Some(Code::TaskIndexRank), &[]);
}

#[test]
fn a_store_in_the_argument_of_an_assert_or_a_log_is_judged_by_the_stage_rules_first() {
    // Ruling Q19, Q4 item 2: the validator refuses a store (and a `let`) in the condition of an assert in a written
    // kernel (E0811) and in a stage, so nothing is invisible; before it does, the stage rules judge the store as they
    // would outside the assert, so a store at another index of the target is the in-place rule's refusal.
    for switch in [false, true] {
        let _forced = crate::slang::debug::force_switch(switch);
        rejected(
            "&mut data, [data: &mut [f32]], |i| { gpu_assert!({ data[i + 1u32] = 1.0; true }); data[i] = 1.0; }",
            Code::TaskInPlaceRead,
        );
        rejected(
            "&mut data, [data: &mut [f32]], |i| { gpu_log!(\"{u}\", { data[i + 1u32] = 1.0; 1u32 }); data[i] = 1.0; }",
            Code::TaskInPlaceRead,
        );
        rejected(
            "&mut data, [data: &mut [f32]], |i| { gpu_assert!({ data[i] = 1.0; true }); data[i] = 1.0; }",
            Code::UnsupportedExpression,
        );
        rejected(
            "n, [a: &[f32]], |i| -> f32 { gpu_assert!({ a[i] = 1.0; true }); a[i] }",
            Code::TaskWrite,
        );
    }
}

// ---- an elided chain (m14.pfcm2): the first result is a bound parameter that the kernel never stores ----

const ELIDE: &str = "batch(b, \"a\"); fused(\"c\", elide); n, [x: Stage<u32>, y: Stage<u32>], |i| -> u32 { x[i] + y[i] * 2u32 }, \
                     n, [a: Stage<u32>, y: Stage<u32>], |j| -> u32 { a[j] * y[j] }";

/// The reach markers of an expansion, each up to its closing quote, in order.
fn reach_markers(text: &str) -> Vec<String> {
    text.match_indices("__gust_reach:")
        .map(|(at, _)| text[at..].split('"').next().unwrap_or("").to_owned())
        .collect()
}

/// The module names of an expansion, in order of first appearance.
fn module_names(text: &str) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    for (at, _) in text.match_indices("mod __gust_pf_") {
        let name: String = text[at + 4..]
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        if !names.contains(&name) {
            names.push(name);
        }
    }
    names
}

#[test]
fn the_elided_chain_kernel_does_not_store_the_first_result_and_still_binds_it() {
    let scratch = Scratch::new("elide-slang");
    let text = expand(ELIDE, &scratch, 1, Profile::Other);
    assert!(!failed(&text), "{text}");
    let slang = fused_slang(&scratch);
    // The second result is stored, the first is not, and its parameter is still declared read-write.
    assert!(slang.contains("__gust_task_out2["), "{slang}");
    assert!(!slang.contains("__gust_task_out["), "{slang}");
    assert!(
        slang.contains("RWStructuredBuffer<uint> __gust_task_out;")
            || slang.contains("RWStructuredBuffer<uint> __gust_task_out,")
            || slang.contains("RWStructuredBuffer<uint> __gust_task_out)"),
        "{slang}"
    );
    assert!(slang.contains("par_for_chain_a"), "{slang}");
    // The binding count is the kept pair's.
    let kept = CHAIN.parse().expect("tokens");
    let elided = ELIDE.parse().expect("tokens");
    let environment = environment(&Scratch::new("elide-count"));
    assert_eq!(
        crate::task::check_fused(elided, &environment),
        crate::task::check_fused(kept, &environment)
    );
    // The reach record still says the first result is written at the own index (a conservative superset).
    let kept_scratch = Scratch::new("elide-kept");
    let kept_text = expand(CHAIN, &kept_scratch, 1, Profile::Other);
    assert_eq!(reach_markers(&text), reach_markers(&kept_text));
    // The Rust body of the elided kernel holds one store fewer.
    assert_eq!(
        kept_text.matches("__gust_task_out [").count(),
        text.matches("__gust_task_out [").count() + 1,
        "{text}"
    );
}

#[test]
fn the_elided_kernel_is_the_kept_kernel_minus_one_statement() {
    let (kept_scratch, elide_scratch) = (Scratch::new("elide-a"), Scratch::new("elide-b"));
    assert!(!failed(&expand(CHAIN, &kept_scratch, 1, Profile::Other)));
    assert!(!failed(&expand(ELIDE, &elide_scratch, 1, Profile::Other)));
    let (kept, elided) = (fused_slang(&kept_scratch), fused_slang(&elide_scratch));
    // The lines that name the module differ by its hash.
    let named = |line: &&str| !line.contains("__gust_pf_");
    let mut only_kept: Vec<&str> = kept.lines().filter(named).collect();
    for line in elided.lines().filter(named) {
        let at = only_kept
            .iter()
            .position(|other| *other == line)
            .unwrap_or_else(|| panic!("an elided line the kept kernel lacks: {line}\n{kept}"));
        only_kept.remove(at);
    }
    assert_eq!(only_kept.len(), 1, "{only_kept:?}");
    assert!(only_kept[0].contains("__gust_task_out["), "{only_kept:?}");
}

#[test]
fn the_elided_kernel_has_an_identity_of_its_own_and_the_members_keep_theirs() {
    let (kept, elided) = (
        expand(CHAIN, &Scratch::new("id-a"), 1, Profile::Other),
        expand(ELIDE, &Scratch::new("id-b"), 1, Profile::Other),
    );
    let (kept, elided) = (module_names(&kept), module_names(&elided));
    assert_eq!((kept.len(), elided.len()), (3, 3), "{kept:?} {elided:?}");
    let shared = kept.iter().filter(|name| elided.contains(name)).count();
    assert_eq!(shared, 2, "the two members only: {kept:?} {elided:?}");
}

#[test]
fn an_elided_chain_exports_the_fused_kernel_its_split_and_both_members() {
    let scratch = Scratch::new("elide-export");
    let text = expand(ELIDE, &scratch, 1, Profile::Other);
    assert!(!failed(&text), "{text}");
    assert_eq!(scratch.files(".kernel.json").len(), 3, "{text}");
    assert_eq!(scratch.every_file(".kernel.json").len(), 6);
    assert_eq!(text.matches("mod __gust_pf_").count(), 3, "{text}");
    for part in [
        "b . fuses (& < __gust_pf_",
        "finish_pair",
        "par_for_chain_a",
    ] {
        assert!(text.contains(part), "{part}: {text}");
    }
}

#[test]
fn a_hand_written_elide_clause_takes_every_refusal_of_a_chain_clause() {
    let first = "[x: Stage<u32>, y: Stage<u32>], |i| -> u32 { x[i] + y[i] }";
    for (what, second) in [
        (
            "no read of the producer by its name",
            "[x: Stage<u32>], |i| -> u32 { x[i] }",
        ),
        (
            "a read of the producer at another index",
            "[a: Stage<u32>], |i| -> u32 { a[i + 1u32] }",
        ),
        (
            "a rebinding of the producer",
            "[a: Stage<u32>], |i| -> u32 { let a = 3u32; a + a }",
        ),
        (
            "a mention of the chain local",
            "[a: Stage<u32>], |i| -> u32 { let par_for_chain_a = 1u32; a[i] + par_for_chain_a }",
        ),
    ] {
        let input = format!("batch(b, \"a\"); fused(\"c\", elide); n, {first}, n, {second}");
        let scratch = Scratch::new("elide-refused");
        let text = expand(&input, &scratch, 1, Profile::Other);
        assert!(failed(&text), "{what}: {input}\n{text}");
        assert!(scratch.files(".slang").is_empty(), "{what}");
    }
    let input = "batch(b, \"a\"); fused(\"c\", elide); enums { pub struct Row { pub life: f32, pub flags: u32 } } \
                 n, [x: Stage<u32>], |i| -> Row { Row { life: 1.0f32, flags: x[i] } }, \
                 n, [a: Stage<Row>], |i| -> u32 { a[i].flags }";
    let scratch = Scratch::new("elide-struct");
    let text = expand(input, &scratch, 1, Profile::Other);
    assert!(failed(&text), "{text}");
}

#[test]
fn an_elide_clause_over_two_siblings_is_refused() {
    let input = "batch(b, \"a\"); fused(\"c\", elide); n, [x: Stage<u32>, y: Stage<u32>], |i| -> u32 { x[i] + y[i] }, \
                 n, [x: Stage<u32>, y: Stage<u32>], |i| -> u32 { x[i] * y[i] }";
    let scratch = Scratch::new("elide-siblings");
    let text = expand(input, &scratch, 1, Profile::Other);
    assert!(failed(&text), "{text}");
    assert!(
        text.contains("does not read the first one's result"),
        "{text}"
    );
}

#[test]
fn a_hand_written_f32_elide_clause_is_refused_and_says_the_store_is_kept() {
    let input = "batch(b, \"a\"); fused(\"c\", elide); n, [x: Stage<f32>, y: Stage<f32>], |i| -> f32 { x[i] + y[i] * 2.0f32 }, \
                 n, [a: Stage<f32>, y: Stage<f32>], |j| -> f32 { a[j] * y[j] }";
    let scratch = Scratch::new("elide-f32");
    let text = expand(input, &scratch, 1, Profile::Other);
    assert!(failed(&text), "{text}");
    assert!(text.contains("the store of an f32 chain is kept"), "{text}");
    assert!(scratch.files(".slang").is_empty());
}

#[test]
fn only_the_elided_kernel_carries_the_allow_attribute_on_its_unstored_parameter() {
    const ALLOW: &str = "allow (unused_variables , unused_mut)";
    let elided = expand(ELIDE, &Scratch::new("allow-elide"), 1, Profile::Other);
    assert!(!failed(&elided), "{elided}");
    assert!(elided.contains(ALLOW), "{elided}");
    let kept = expand(CHAIN, &Scratch::new("allow-kept"), 1, Profile::Other);
    assert!(!failed(&kept), "{kept}");
    assert!(!kept.contains(ALLOW), "{kept}");
}

/// The expansion of a `gpu_task!` with no export directory (export mode refuses a debug kernel, GUST-E0763).
fn expand_without_export(input: &str) -> String {
    let environment = Environment {
        manifest_dir: None,
        export_dir: None,
        package: Some("demo".to_owned()),
        reported_file: Some("src/demo.rs".to_owned()),
    };
    let tokens: TokenStream = input.parse().unwrap();
    gpu_task_in(tokens, &environment, Profile::Other, 1).to_string()
}

const CHECKED_SHAPE: &str = "n, [a: &[f32]], |i| -> f32 { a[i] * 2.0 }";

#[test]
fn the_kernel_of_a_gpu_task_is_a_debug_kernel_under_the_switch_unless_it_opts_out() {
    // m15.dbg1b (D240, owner proxy ruling): with `GUST_DEBUG=1` a standalone `gpu_task!` kernel is checked like a
    // written one (its host path reads the reports before the values return); `debug = "off";` leaves it plain.
    let _on = crate::slang::debug::force_switch(true);
    let checked = expand_without_export(CHECKED_SHAPE);
    assert!(!failed(&checked), "{checked}");
    for needle in ["__gust_debug", "DebugInfo", "__gust_chk"] {
        assert!(checked.contains(needle), "{needle} in:\n{checked}");
    }
    // The inert marker is read and removed by the module expansion.
    assert!(!checked.contains("__gust_generated"), "{checked}");
    let off = expand_without_export(&format!("debug = \"off\"; {CHECKED_SHAPE}"));
    assert!(!failed(&off), "{off}");
    for needle in [
        "__gust_debug",
        "DebugInfo",
        "__gust_chk",
        "__gust_generated",
    ] {
        assert!(!off.contains(needle), "{needle} in:\n{off}");
    }
    // An in-place stage is the same kernel.
    let in_place = expand_without_export(IN_PLACE);
    assert!(
        !failed(&in_place) && in_place.contains("__gust_debug"),
        "{in_place}"
    );
}

#[test]
fn with_the_switch_unset_a_gpu_task_keeps_its_forced_opt_out_and_the_clause_changes_nothing() {
    // m15.dbg1b: with the switch unset the generator emits `debug = "off"` as on main (it has no effect there), so the
    // expansion carries it, no marker, and the clause is inert: the two texts are the same, byte for byte.
    let _off = crate::slang::debug::force_switch(false);
    let plain = expand_without_export(CHECKED_SHAPE);
    let with = expand_without_export(&format!("debug = \"off\"; {CHECKED_SHAPE}"));
    assert!(!failed(&plain), "{plain}");
    assert_eq!(plain, with);
    assert!(
        !plain.contains("__gust_debug") && !plain.contains("__gust_generated"),
        "{plain}"
    );
    // Exporting is unaffected: the kernel's Slang has no debug buffer.
    let slang = slang_of(CHECKED_SHAPE, Profile::Other);
    assert!(!slang.contains("__gust_debug"), "{slang}");
}

#[test]
fn the_strict_profile_check_and_the_const_assert_of_a_gpu_task_name_its_clause_under_the_switch_only()
 {
    // m15.dbg1b: the two compile-time checks of a debug kernel (Q14, Q15) name the generator's spelling, and with the
    // switch unset (or the clause given) neither is emitted.
    let on = {
        let _on = crate::slang::debug::force_switch(true);
        expand_without_export(CHECKED_SHAPE)
    };
    assert!(on.contains("STRICT"), "{on}");
    assert!(on.contains("debug-assertions = true"), "{on}");
    assert_eq!(
        on.matches("in front of this `gpu_task!`").count(),
        2,
        "{on}"
    );
    assert!(
        !on.contains("add `debug = \\\"off\\\"` to this kernel's `#[kernel(..)]`"),
        "{on}"
    );
    for (switch, input) in [
        (false, CHECKED_SHAPE.to_owned()),
        (true, format!("debug = \"off\"; {CHECKED_SHAPE}")),
    ] {
        let _forced = crate::slang::debug::force_switch(switch);
        let text = expand_without_export(&input);
        assert!(
            !text.contains("STRICT") && !text.contains("debug-assertions"),
            "{text}"
        );
    }
}

#[test]
fn a_gpu_task_with_eight_buffers_under_the_switch_is_e0762_naming_its_own_clause() {
    let _on = crate::slang::debug::force_switch(true);
    let input = "n, [a0: &[f32], a1: &[f32], a2: &[f32], a3: &[f32], a4: &[f32], a5: &[f32], a6: &[f32]], |i| -> f32 { a0[i] + a1[i] + a2[i] + a3[i] + a4[i] + a5[i] + a6[i] }";
    let text = expand_without_export(input);
    assert!(failed(&text), "{text}");
    assert_rendered_code(&text, Code::DebugBindingBudget);
    assert!(
        text.contains("in front of this `gpu_task!`"),
        "the generator's spelling: {text}"
    );
    assert!(!text.contains("#[kernel"), "{text}");
    let opted = expand_without_export(&format!("debug = \"off\"; {input}"));
    assert!(!failed(&opted), "{opted}");
}

#[test]
fn export_mode_refuses_a_gpu_task_debug_kernel_with_e0763_naming_its_own_clause() {
    let _on = crate::slang::debug::force_switch(true);
    let scratch = Scratch::new("export refused");
    let text = expand(CHECKED_SHAPE, &scratch, 1, Profile::Other);
    assert!(failed(&text), "{text}");
    assert_rendered_code(&text, Code::DebugWithExport);
    assert!(text.contains("in front of this `gpu_task!`"), "{text}");
    assert!(scratch.files("").is_empty(), "{:?}", scratch.files(""));
    // With the clause it exports, and the Slang has no debug buffer.
    let opted = expand(
        &format!("debug = \"off\"; {CHECKED_SHAPE}"),
        &scratch,
        1,
        Profile::Other,
    );
    assert!(!failed(&opted), "{opted}");
    let slang = scratch.files(".slang");
    assert_eq!(slang.len(), 1, "{slang:?}");
    assert!(!scratch.read(&slang[0]).contains("__gust_debug"));
}

#[test]
fn export_mode_refuses_a_gpu_task_with_an_assert_and_says_to_remove_it_not_to_opt_out() {
    // m15.dbg1s, plan question 6: a stage that holds an assert or a log stays a debug kernel under `debug = "off";`, so
    // the E0763 text offers removing the macro and never the clause (D240: no silent skip).
    let _on = crate::slang::debug::force_switch(true);
    let scratch = Scratch::new("export refused assert");
    let shape = "n, [a: &[f32]], |i| -> f32 { gpu_assert!(a[i] < 10.0); a[i] }";
    for input in [shape.to_owned(), format!("debug = \"off\"; {shape}")] {
        let text = expand(&input, &scratch, 1, Profile::Other);
        assert!(failed(&text), "{input}\n{text}");
        assert_rendered_code(&text, Code::DebugWithExport);
        assert!(
            text.contains("remove the `gpu_assert!` or `gpu_log!`"),
            "{text}"
        );
        assert!(!text.contains("in front of this `gpu_task!`"), "{text}");
        assert!(scratch.files("").is_empty(), "{:?}", scratch.files(""));
    }
}

#[test]
fn the_debug_clause_on_a_gpu_task_is_parsed_and_leaves_the_kernel_plain_in_both_switch_states() {
    // m15.dbg1a/1b: the clause goes through `parse_options`. A `gpu_task!` kernel is a debug kernel under the switch
    // unless the clause says otherwise (step 1b), so the clause's expansion is the switch-off text in both states.
    const SHAPE: &str = "n, [a: &[f32]], |i| -> f32 { a[i] * 2.0 }";
    let with_clause = format!("debug = \"off\"; {SHAPE}");
    let mut texts = Vec::new();
    for (switch, input) in [
        (false, SHAPE),
        (false, with_clause.as_str()),
        (true, with_clause.as_str()),
    ] {
        let _forced = crate::slang::debug::force_switch(switch);
        let scratch = Scratch::new("debug clause");
        let text = expand(input, &scratch, 1, Profile::Other);
        assert!(!failed(&text), "{text}");
        assert!(!text.contains("__gust_generated"), "{text}");
        texts.push(text);
    }
    assert!(
        texts.windows(2).all(|pair| pair[0] == pair[1]),
        "{texts:#?}"
    );
    // A malformed clause is GUST-E0764 here too.
    for switch in [false, true] {
        let _forced = crate::slang::debug::force_switch(switch);
        rejected(&format!("debug = \"on\"; {SHAPE}"), Code::DebugOffForm);
    }
}
