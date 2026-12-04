use std::{
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};

use super::{
    ExportOptions, MATRIX_LAYOUT_FLAG, ShaderStage, ShaderTarget, SlangcOptions, SpirvValOptions,
    check_spirv_header, clear_exports, compare_golden_names, compare_manifests, compute_entries,
    count_copy_logical, golden_file_name, golden_jobs, golden_sections, hash_manifest,
    parse_manifest, refuse_shared_output, run_in_job_order, shader_entries, sidecar,
};

fn args(values: &[&str]) -> Vec<String> {
    values.iter().map(|value| (*value).to_owned()).collect()
}

#[test]
fn slangc_options_parse_in_any_order() {
    let options = SlangcOptions::parse(&args(&[
        "--target",
        "spirv",
        "k.slang",
        "--out",
        "out/k.spv",
        "--entry",
        "main",
    ]))
    .unwrap();
    assert_eq!(options.source, PathBuf::from("k.slang"));
    assert_eq!(options.entry, "main");
    assert_eq!(options.target, ShaderTarget::Spirv);
    assert_eq!(options.out, PathBuf::from("out/k.spv"));
    assert!(options.extra.is_empty());
}

#[test]
fn slangc_compiler_args_are_explicit_and_keep_extra_args_last() {
    let options = SlangcOptions::parse(&args(&[
        "k.slang", "--entry", "main", "--target", "wgsl", "--out", "k.wgsl", "--", "-O0", "-DX=1",
    ]))
    .unwrap();
    assert_eq!(
        options.compiler_args(),
        args(&[
            "k.slang",
            "-entry",
            "main",
            "-stage",
            "compute",
            "-target",
            "wgsl",
            "-o",
            "k.wgsl",
            "-matrix-layout-column-major",
            "-O0",
            "-DX=1",
        ])
    );
}

#[test]
fn slangc_options_reject_missing_unknown_and_repeated_input() {
    for partial in [
        // No source, no entry, no target, no output.
        &["--entry", "main", "--target", "wgsl", "--out", "k"][..],
        &["k.slang", "--target", "wgsl", "--out", "k"][..],
        &["k.slang", "--entry", "main", "--out", "k"][..],
        &["k.slang", "--entry", "main", "--target", "wgsl"][..],
    ] {
        assert!(
            SlangcOptions::parse(&args(partial)).is_err(),
            "{partial:?} should be rejected"
        );
    }
    assert!(SlangcOptions::parse(&args(&["--bogus"])).is_err());
    assert!(
        SlangcOptions::parse(&args(&[
            "a.slang", "b.slang", "--entry", "e", "--target", "wgsl", "--out", "o"
        ]))
        .is_err()
    );
    assert!(
        SlangcOptions::parse(&args(&[
            "a.slang", "--entry", "e", "--target", "glsl", "--out", "o"
        ]))
        .is_err()
    );
    assert!(SlangcOptions::parse(&args(&["a.slang", "--entry"])).is_err());
}

#[test]
fn sidecar_appends_to_the_full_file_name() {
    assert_eq!(
        sidecar(&PathBuf::from("out/vector-add.wgsl"), "command.json"),
        PathBuf::from("out/vector-add.wgsl.command.json")
    );
}

#[test]
fn spirv_val_options_need_one_file_and_an_environment() {
    let options = SpirvValOptions::parse(&args(&["k.spv", "--target-env", "vulkan1.2"])).unwrap();
    assert_eq!(options.file, PathBuf::from("k.spv"));
    assert_eq!(options.target_env, "vulkan1.2");
    assert!(SpirvValOptions::parse(&args(&["k.spv"])).is_err());
    assert!(SpirvValOptions::parse(&args(&["--target-env", "vulkan1.2"])).is_err());
    assert!(SpirvValOptions::parse(&args(&["a.spv", "b.spv", "--target-env", "e"])).is_err());
    assert!(SpirvValOptions::parse(&args(&["a.spv", "--target-env"])).is_err());
    assert!(SpirvValOptions::parse(&args(&["a.spv", "--bogus", "--target-env", "e"])).is_err());
}

#[test]
fn spirv_header_accepts_magic_and_rejects_short_misaligned_or_foreign_files() {
    let mut module = vec![0x03, 0x02, 0x23, 0x07];
    module.resize(20, 0);
    assert!(check_spirv_header(&module).is_ok());
    module.resize(24, 0);
    assert!(check_spirv_header(&module).is_ok());

    assert!(check_spirv_header(&[]).is_err());
    assert!(check_spirv_header(&module[..16]).is_err());
    assert!(check_spirv_header(&module[..22]).is_err());

    let mut big_endian = vec![0x07, 0x23, 0x02, 0x03];
    big_endian.resize(20, 0);
    let error = check_spirv_header(&big_endian).unwrap_err();
    assert!(error.contains("magic"), "{error}");
    let mut text = b"struct Params {}".to_vec();
    text.resize(20, b' ');
    assert!(check_spirv_header(&text).is_err());
}

// ---- the matrix layout flag (m6.x) ----

#[test]
fn the_matrix_layout_flag_is_column_major_and_in_the_arguments_of_both_targets() {
    assert_eq!(MATRIX_LAYOUT_FLAG, "-matrix-layout-column-major");
    for (target, name) in [("wgsl", "k.wgsl"), ("spirv", "k.spv")] {
        let options = SlangcOptions::parse(&args(&[
            "k.slang", "--entry", "main", "--target", target, "--out", name, "--", "-O0",
        ]))
        .unwrap();
        let compiler_args = options.compiler_args();
        let flags: Vec<&String> = compiler_args
            .iter()
            .filter(|argument| argument.contains("matrix-layout"))
            .collect();
        assert_eq!(flags, [MATRIX_LAYOUT_FLAG], "{target}");
        // After the output, before the caller's own arguments.
        let position = compiler_args
            .iter()
            .position(|argument| argument == MATRIX_LAYOUT_FLAG)
            .unwrap();
        assert_eq!(compiler_args[position - 2], "-o", "{target}");
        assert_eq!(compiler_args[position + 1], "-O0", "{target}");
    }
}

/// The text of the free function that starts with `signature`: up to the first line that is a closing brace at the
/// start of a line. Panics when the function is gone, so a rename fails the test that reads it.
fn function_body<'a>(source: &'a str, signature: &str) -> &'a str {
    let start = source
        .find(signature)
        .unwrap_or_else(|| panic!("`{signature}` is gone from the source"));
    let rest = &source[start..];
    let end = rest.find("\n}").unwrap_or(rest.len());
    &rest[..end]
}

#[test]
fn the_flag_is_the_text_the_compile_paths_of_gust_pass() {
    // `gust::slang::slangc_command` and `gust::reflect::slangc_reflection_command` each pass the flag as one string
    // literal; the xtask command must name the same layout. Only the bodies of the two functions are read, so a flag
    // deleted from either one fails here (a search of the whole file would also accept a copy outside the function;
    // the unit tests' copies of the literal are in `slang/tests.rs` and `reflect/tests/helper.rs`, not read here).
    let literal = format!("\"{MATRIX_LAYOUT_FLAG}\"");
    for (path, source, signature) in [
        (
            "crates/gust/src/slang/mod.rs",
            include_str!("../../../crates/gust/src/slang/mod.rs"),
            "fn slangc_command(",
        ),
        (
            "crates/gust/src/reflect/compile.rs",
            include_str!("../../../crates/gust/src/reflect/compile.rs"),
            "pub(super) fn slangc_reflection_command(",
        ),
    ] {
        let body = function_body(source, signature);
        assert!(
            body.contains(&literal),
            "{path}: `{signature}` no longer passes {MATRIX_LAYOUT_FLAG}"
        );
    }
}

#[test]
fn function_body_stops_at_the_closing_brace_of_the_function() {
    let source = "fn a() {\n    let x = \"flag\";\n}\n\nfn b() {\n    }\n}\n";
    assert_eq!(
        function_body(source, "fn a("),
        "fn a() {\n    let x = \"flag\";"
    );
    assert!(!function_body(source, "fn a(").contains("fn b"));
    assert!(function_body(source, "fn b(").contains("    }"));
}

// ---- OpCopyLogical (m6.x) ----

#[test]
fn copy_logical_instructions_are_counted_by_shape_not_by_word() {
    let disassembly = "\
; SPIR-V
               OpCapability Shader
               OpName %p \"OpCopyLogical\"
               OpName %q \"%1 = OpCopyLogical\"
               OpString \"%2 = OpCopyLogical %T %x\"
         %10 = OpCopyLogical %T %a
%copy_two = OpCopyLogical %T %b
         %11 = OpCopyLogicalX %T %c
         %12 = OpLoad %T %d
";
    // Two real instructions; the names, the string, the longer opcode and a load do not count.
    assert_eq!(count_copy_logical(disassembly), 2);
    assert_eq!(count_copy_logical(""), 0);
    assert_eq!(
        count_copy_logical("  %1 = OpCopyLogical %T %a\r\n  %2 = OpCopyLogical %T %b\r\n"),
        2
    );
}

// ---- the goldens as SPIR-V (m6.x) ----

#[test]
fn compute_entries_are_the_names_after_the_compute_attribute() {
    let slang = "\
struct S { float a; };
[shader(\"compute\")]
[numthreads(64, 1, 1)]
void gpu_vectors_run(uint3 id : SV_DispatchThreadID)
{
}
void helper(uint x) {}
  [shader(\"compute\")]
void gpu_vectors_other( uint3 id )
{
}
";
    assert_eq!(
        compute_entries(slang),
        ["gpu_vectors_run", "gpu_vectors_other"]
    );
    assert!(compute_entries("void gpu_x_run() {}").is_empty());
    assert!(compute_entries("[shader(\"compute\")]\nstruct NotAKernel {};").is_empty());
}

#[test]
fn a_golden_entry_names_its_spirv_file_like_the_examples_do() {
    assert_eq!(
        golden_file_name("vectors", "gpu_vectors_run").unwrap(),
        "vectors__run.spv"
    );
    assert_eq!(
        golden_file_name("uniforms", "gpu_uniforms_scale_all").unwrap(),
        "uniforms__scale_all.spv"
    );
    // The goldens of M7 whose entries do not carry the golden's name keep all of their own after `gpu_` (m7.x1): the map
    // golden holds the kernels of several functions, the `par_for!` golden those of hashed modules.
    assert_eq!(
        golden_file_name("map", "gpu_saxpy_map_kernel").unwrap(),
        "map__saxpy_map_kernel.spv"
    );
    assert_eq!(
        golden_file_name("par_for", "gpu___gust_pf_93f80c0c6a554f60_run").unwrap(),
        "par_for____gust_pf_93f80c0c6a554f60_run.spv"
    );
    // A stem that is also the start of a kernel's own name is stripped once, and only when something follows it.
    assert_eq!(
        golden_file_name("scan", "gpu_scan_scan_chunks_u32").unwrap(),
        "scan__scan_chunks_u32.spv"
    );
    assert_eq!(
        golden_file_name("scan", "gpu_scan_top").unwrap(),
        "scan__top.spv"
    );
    for entry in [
        "run",
        "gpu_",
        "gpu_vectors_",
        "vectors_run",
        "Gpu_vectors_run",
    ] {
        assert!(
            golden_file_name("vectors", entry).is_err(),
            "{entry} should be refused"
        );
    }
}

#[test]
fn a_golden_without_marker_lines_is_one_section() {
    let slang = "[shader(\"compute\")]\nvoid gpu_vectors_run() {}\n";
    assert_eq!(golden_sections(slang), [slang]);
    assert!(golden_sections("").is_empty());
    assert!(golden_sections("\n\n").is_empty());
}

#[test]
fn a_golden_of_several_kernels_is_split_at_its_marker_lines() {
    // The marker lines of the generators: `kernel <name>` (map, grid, workgroup, reduce, scan, compact) and
    // `call <n>` (par_for!). Each section keeps its marker and ends before the next one; CRLF lines work too.
    let slang = "// ==== kernel a ====\nstruct S {};\n[shader(\"compute\")]\nvoid gpu_g_a() {}\n\n\
                 // ==== kernel b ====\nstruct S {};\n[shader(\"compute\")]\nvoid gpu_g_b() {}\n";
    let sections = golden_sections(slang);
    assert_eq!(sections.len(), 2);
    assert!(sections[0].starts_with("// ==== kernel a ====\n"));
    assert!(sections[0].contains("gpu_g_a") && !sections[0].contains("gpu_g_b"));
    assert!(sections[1].starts_with("// ==== kernel b ====\n"));
    assert!(sections[1].contains("gpu_g_b") && !sections[1].contains("gpu_g_a"));
    assert_eq!(sections.concat(), slang);
    let crlf = slang.replace('\n', "\r\n");
    let sections = golden_sections(&crlf);
    assert_eq!(sections.len(), 2);
    assert_eq!(sections.concat(), crlf);
    let calls = "// ==== call 1 ====\n[shader(\"compute\")]\nvoid gpu_x_run() {}\n// ==== call 2 ====\n[shader(\"compute\")]\nvoid gpu_y_run() {}\n";
    assert_eq!(golden_sections(calls).len(), 2);
    // Text before the first marker is a section of its own, and a comment that only looks like a marker is not one.
    let preamble =
        "struct Shared {};\n// ==== kernel a ====\nvoid gpu_g_a() {}\n// ==== not a marker\n";
    let sections = golden_sections(preamble);
    assert_eq!(sections.len(), 2);
    assert_eq!(sections.concat(), preamble);
}

#[test]
fn the_jobs_of_a_golden_name_each_entry_its_section_and_its_file() {
    let slang = "// ==== kernel a ====\n[shader(\"compute\")]\nvoid gpu_map_a_map_kernel() {}\n\
                 // ==== kernel b ====\n[shader(\"compute\")]\nvoid gpu_map_b_map_kernel() {}\n";
    assert_eq!(
        golden_jobs("map", slang).unwrap(),
        [
            (
                0,
                "gpu_map_a_map_kernel".to_owned(),
                "map__a_map_kernel.spv".to_owned()
            ),
            (
                1,
                "gpu_map_b_map_kernel".to_owned(),
                "map__b_map_kernel.spv".to_owned()
            ),
        ]
    );
    let error = golden_jobs("map", "// ==== kernel a ====\nvoid helper() {}\n").unwrap_err();
    assert!(error.contains("no compute entry point"), "{error}");
}

#[test]
fn two_entries_that_make_the_same_file_name_are_refused_not_overwritten() {
    // The map golden drops a leading `map_` from a function name, so the functions `map_foo` and `foo` both make
    // `map__foo_map_kernel.spv`; the same entry twice (two `par_for!` calls with equal bodies share a hashed module)
    // is the same case.
    let kernels = |first: &str, second: &str| {
        format!(
            "// ==== kernel a ====\n[shader(\"compute\")]\nvoid {first}() {{}}\n\
             // ==== kernel b ====\n[shader(\"compute\")]\nvoid {second}() {{}}\n"
        )
    };
    let error = golden_jobs(
        "map",
        &kernels("gpu_map_foo_map_kernel", "gpu_foo_map_kernel"),
    )
    .unwrap_err();
    assert!(
        error.contains("two entries make the file map__foo_map_kernel.spv"),
        "{error}"
    );
    let error = golden_jobs(
        "par_for",
        &kernels("gpu___gust_pf_1_run", "gpu___gust_pf_1_run"),
    )
    .unwrap_err();
    assert!(error.contains("two entries make the file"), "{error}");
    // Different names are fine, in one section or two.
    assert_eq!(
        golden_jobs("map", &kernels("gpu_foo_map_kernel", "gpu_bar_map_kernel"))
            .unwrap()
            .len(),
        2
    );
}

#[test]
fn jobs_run_in_parallel_and_their_results_come_back_in_job_order() {
    let jobs: Vec<usize> = (0..40).collect();
    for threads in [1, 3, 8, 100] {
        let (in_flight, peak) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let results = run_in_job_order(&jobs, threads, |job| {
            peak.fetch_max(
                in_flight.fetch_add(1, Ordering::SeqCst) + 1,
                Ordering::SeqCst,
            );
            // Uneven durations, so finish order differs from job order; sleeping jobs overlap even on one core.
            std::thread::sleep(std::time::Duration::from_millis(5 + (40 - *job as u64) % 5));
            in_flight.fetch_sub(1, Ordering::SeqCst);
            Ok(job * 2)
        })
        .unwrap();
        assert_eq!(results, (0..40).map(|job| job * 2).collect::<Vec<_>>());
        let peak = peak.load(Ordering::SeqCst);
        if threads == 1 {
            assert_eq!(peak, 1, "one thread runs one job at a time");
        } else {
            assert!(
                peak > 1,
                "{threads} threads ran at most {peak} jobs at once"
            );
            assert!(peak <= threads, "{threads} threads ran {peak} jobs at once");
        }
    }
    assert!(
        run_in_job_order(&[] as &[usize], 4, |job| Ok(*job))
            .unwrap()
            .is_empty()
    );
}

#[test]
fn the_first_failing_job_in_job_order_is_the_error() {
    // Many jobs of 5 ms each: without the early stop they all run (a second or more); with it, only the few already
    // taken do. Job 3 fails at once and job 2 fails 50 ms later, so the first error in time is not the first in order.
    // To flake the early-stop assertion the thread that ran job 3 would have to stall between its sleep and its
    // store for as long as the other workers need to run half the jobs (hundreds of ms at 8 threads, seconds at 4).
    let jobs: Vec<usize> = (0..1000).collect();
    for threads in [1, 4, 8] {
        let ran = AtomicUsize::new(0);
        let error = run_in_job_order(&jobs, threads, |job| {
            ran.fetch_add(1, Ordering::SeqCst);
            let millis = if *job == 2 { 50 } else { 5 };
            std::thread::sleep(std::time::Duration::from_millis(millis));
            if *job == 2 || *job == 3 || *job == 500 {
                Err(format!("job {job} failed"))
            } else {
                Ok(*job)
            }
        })
        .unwrap_err();
        assert_eq!(error, "job 2 failed", "{threads} threads");
        let ran = ran.load(Ordering::SeqCst);
        if threads == 1 {
            assert_eq!(ran, 3, "one thread stops at the first failure");
        } else {
            assert!(
                ran < 500,
                "{threads} threads ran {ran} of 1000 jobs after a failure"
            );
        }
    }
}

#[test]
fn a_file_two_jobs_make_is_refused_without_regard_to_case() {
    let out = std::path::Path::new("dir/vectors__run.spv");
    let taken = ["vectors__run.spv", "products__run.spv"];
    let error = refuse_shared_output(taken.into_iter(), "vectors__run.spv", out).unwrap_err();
    assert_eq!(
        error,
        format!("{} already exists; use a fresh output path", out.display())
    );
    assert!(refuse_shared_output(taken.into_iter(), "PRODUCTS__Run.spv", out).is_err());
    assert!(refuse_shared_output(taken.into_iter(), "vectors__walk.spv", out).is_ok());
    assert!(refuse_shared_output([].into_iter(), "vectors__run.spv", out).is_ok());
}

#[test]
fn the_committed_goldens_of_m7_split_into_sections_that_each_hold_their_entries() {
    // The reason for the split: the sections of a golden declare the same buffer names, so a golden of several
    // kernels is not one Slang module. Every entry must lie in exactly one section, and a section of the multi-kernel
    // goldens must hold at most one entry (the single-module workgroup golden is split too, harmlessly).
    for (name, text, kernels) in [
        ("map", include_str!("../../../tests/fixtures/map.slang"), 9),
        (
            "grid",
            include_str!("../../../tests/fixtures/grid.slang"),
            3,
        ),
        (
            "par_for",
            include_str!("../../../tests/fixtures/par_for.slang"),
            10,
        ),
        (
            "reduce",
            include_str!("../../../tests/fixtures/reduce.slang"),
            30,
        ),
        (
            "scan",
            include_str!("../../../tests/fixtures/scan.slang"),
            11,
        ),
        (
            "compact",
            include_str!("../../../tests/fixtures/compact.slang"),
            5,
        ),
    ] {
        let sections = golden_sections(text);
        assert_eq!(sections.len(), kernels, "{name}");
        assert_eq!(sections.concat(), text, "{name}: the split loses text");
        for section in &sections {
            assert_eq!(compute_entries(section).len(), 1, "{name}: {section}");
        }
    }
    for name in ["vectors", "products", "uniforms"] {
        let text = match name {
            "vectors" => include_str!("../../../tests/fixtures/vectors.slang"),
            "products" => include_str!("../../../tests/fixtures/products.slang"),
            _ => include_str!("../../../tests/fixtures/uniforms.slang"),
        };
        assert_eq!(golden_sections(text), [text], "{name} stays one section");
    }
}

#[test]
fn the_golden_names_are_compared_and_the_differences_named() {
    let found =
        |values: &[&str]| -> Vec<String> { values.iter().map(|v| (*v).to_owned()).collect() };
    assert_eq!(
        compare_golden_names(
            &["a__run.spv", "b__run.spv"],
            &found(&["b__run.spv", "a__run.spv"])
        ),
        Ok(())
    );
    // A golden dropped from the expected names: its file is unexpected.
    let error =
        compare_golden_names(&["a__run.spv"], &found(&["a__run.spv", "b__run.spv"])).unwrap_err();
    assert!(error.contains("Unexpected: b__run.spv."), "{error}");
    assert!(!error.contains("Missing"), "{error}");
    // A golden that no longer produces its file: it is missing.
    let error =
        compare_golden_names(&["a__run.spv", "b__run.spv"], &found(&["a__run.spv"])).unwrap_err();
    assert!(error.contains("Missing: b__run.spv."), "{error}");
    assert!(error.contains("deliberately"), "{error}");
}

fn export_directory(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("gust-mxp0-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn export_options_take_both_flags_and_refuse_the_rest() {
    assert_eq!(ExportOptions::parse(&[]).unwrap(), ExportOptions::default());
    assert!(!ExportOptions::default().hashes());
    let options =
        ExportOptions::parse(&args(&["--compare", "b.txt", "--hash-manifest", "a.txt"])).unwrap();
    assert_eq!(options.hash_manifest, Some(PathBuf::from("a.txt")));
    assert_eq!(options.compare, Some(PathBuf::from("b.txt")));
    assert!(options.hashes());
    assert!(
        ExportOptions::parse(&args(&["--compare"]))
            .unwrap_err()
            .contains("needs a value")
    );
    let same = ExportOptions::parse(&args(&["--compare", "x.txt", "--hash-manifest", "x.txt"]));
    assert!(same.unwrap_err().contains("same file"));
    assert!(
        ExportOptions::parse(&args(&["--bogus"]))
            .unwrap_err()
            .contains("--bogus")
    );
}

#[test]
fn the_hash_manifest_lists_slang_rs_wgsl_and_spv_files_sorted_and_skips_the_rest() {
    let dir = export_directory("manifest");
    std::fs::write(dir.join("b__run.spv"), b"two").unwrap();
    std::fs::write(dir.join("a__run.wgsl"), b"one").unwrap();
    std::fs::write(dir.join("a__run.slang"), b"three").unwrap();
    std::fs::write(dir.join("a__run.rs"), b"four").unwrap();
    std::fs::write(dir.join("a__run.json"), b"not hashed").unwrap();
    let manifest = hash_manifest(&dir).unwrap();
    let lines = manifest.lines().collect::<Vec<_>>();
    assert_eq!(lines.len(), 4, "{manifest}");
    assert!(lines[0].ends_with("  a__run.rs"), "{manifest}");
    assert!(lines[1].ends_with("  a__run.slang"), "{manifest}");
    assert_eq!(
        lines[2],
        "7692c3ad3540bb803c020b3aee66cd8887123234ea0c6e7143c0add73ff431ed  a__run.wgsl"
    );
    assert!(lines[3].ends_with("  b__run.spv"), "{manifest}");
    assert_eq!(parse_manifest(&manifest).unwrap().len(), 4);
    clear_exports(&dir).unwrap();
    assert!(dir.join("a__run.json").exists());
    assert!(!dir.join("a__run.slang").exists());
    assert!(!dir.join("b__run.spv").exists());
    assert!(hash_manifest(&dir).unwrap_err().contains("no export file"));
    std::fs::remove_dir_all(&dir).unwrap();
    clear_exports(&dir).unwrap();
}

#[test]
fn the_comparison_names_missing_changed_and_unexpected_exports() {
    let dir = export_directory("compare");
    for (name, bytes) in [("a.spv", "1"), ("b.spv", "2"), ("c.wgsl", "3")] {
        std::fs::write(dir.join(name), bytes).unwrap();
    }
    let baseline = hash_manifest(&dir).unwrap();
    assert_eq!(compare_manifests(&baseline, &baseline), Ok(()));
    std::fs::remove_file(dir.join("a.spv")).unwrap();
    std::fs::write(dir.join("b.spv"), "changed").unwrap();
    std::fs::write(dir.join("d.spv"), "4").unwrap();
    let error = compare_manifests(&baseline, &hash_manifest(&dir).unwrap()).unwrap_err();
    assert!(error.contains("(3 recorded, 3 found)"), "{error}");
    assert!(error.contains("Missing: a.spv."), "{error}");
    assert!(error.contains("Changed: b.spv."), "{error}");
    assert!(error.contains("Unexpected: d.spv."), "{error}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_malformed_or_empty_manifest_is_refused() {
    assert!(parse_manifest("").unwrap_err().contains("no export"));
    assert!(
        parse_manifest("abc  a.spv\n")
            .unwrap_err()
            .contains("line 1")
    );
    let hash = "0".repeat(64);
    let twice = format!("{hash}  a.spv\n{hash}  a.spv\n");
    assert!(
        parse_manifest(&twice)
            .unwrap_err()
            .contains("repeats `a.spv`")
    );
    assert!(
        compare_manifests("", &format!("{hash}  a.spv\n"))
            .unwrap_err()
            .starts_with("baseline:")
    );
}

// ---- the fragment entries of the `pixel` golden (mx.p1a) ----

#[test]
fn shader_entries_carry_the_stage_of_their_attribute() {
    let slang = "\
[shader(\"fragment\")]
void gpu_pixel_shade(float4 __gust_pos : SV_Position)
{
}
void helper(uint x) {}
[shader(\"compute\")]
[numthreads(64, 1, 1)]
void gpu_vectors_run(uint3 id : SV_DispatchThreadID)
{
}
";
    assert_eq!(
        shader_entries(slang),
        [
            ("gpu_pixel_shade".to_owned(), ShaderStage::Fragment),
            ("gpu_vectors_run".to_owned(), ShaderStage::Compute)
        ]
    );
    // A compute entry is still the only thing `compute_entries` finds.
    assert_eq!(compute_entries(slang), ["gpu_vectors_run"]);
    assert!(shader_entries("[shader(\"fragment\")]\nstruct NotAKernel {};").is_empty());
}

#[test]
fn the_stage_of_an_entry_is_explicit_in_the_slangc_arguments() {
    let compute = SlangcOptions::parse(&args(&[
        "k.slang", "--entry", "main", "--target", "spirv", "--out", "k.spv",
    ]))
    .unwrap();
    assert_eq!(
        compute.stage,
        ShaderStage::Compute,
        "compute is the default"
    );
    let fragment = SlangcOptions::parse(&args(&[
        "k.slang", "--entry", "main", "--stage", "fragment", "--target", "wgsl", "--out", "k.wgsl",
    ]))
    .unwrap();
    assert_eq!(fragment.stage, ShaderStage::Fragment);
    let arguments = fragment.compiler_args();
    let stage = arguments.iter().position(|a| a == "-stage").unwrap();
    assert_eq!(arguments[stage + 1], "fragment");
    assert!(
        SlangcOptions::parse(&args(&[
            "k.slang", "--entry", "main", "--stage", "geometry", "--target", "wgsl", "--out",
            "k.wgsl",
        ]))
        .is_err()
    );
}

#[test]
fn the_pixel_golden_is_three_sections_with_one_fragment_entry_each() {
    let text = include_str!("../../../tests/fixtures/pixel.slang");
    let sections = golden_sections(text);
    assert_eq!(sections.len(), 3);
    assert_eq!(sections.concat(), text);
    for section in &sections {
        let entries = shader_entries(section);
        assert_eq!(entries.len(), 1, "{section}");
        assert_eq!(entries[0].1, ShaderStage::Fragment);
    }
    assert!(compute_entries(text).is_empty());
    let jobs = golden_jobs("pixel", text).unwrap();
    let files: Vec<&str> = jobs.iter().map(|(_, _, file)| file.as_str()).collect();
    assert_eq!(
        files,
        ["pixel__shade.spv", "pixel__pack.spv", "pixel__row.spv"]
    );
}
