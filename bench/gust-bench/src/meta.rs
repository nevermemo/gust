//! Run metadata and machine-state snapshots. Nothing here records a path or a user name: only product names,
//! versions and counts.

use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::{Value, json};

/// The PCI vendor id of NVIDIA, the only vendor whose GPU `nvidia-smi` can describe.
#[cfg(feature = "gpu")]
const NVIDIA_VENDOR_ID: u32 = 0x10DE;

/// Whether `nvidia-smi` may be queried. On until `limit_smi_to_adapter` turns it off: before an adapter is chosen
/// (and in a build without a GPU runtime) nothing changes.
static SMI_ENABLED: AtomicBool = AtomicBool::new(true);

/// Whether `nvidia-smi` describes the adapter with this PCI vendor id: only an NVIDIA adapter. On any other adapter it
/// reads a different GPU (or none), so its numbers would be wrong evidence.
#[cfg(feature = "gpu")]
pub fn smi_describes_vendor(vendor: u32) -> bool {
    vendor == NVIDIA_VENDOR_ID
}

/// Called once the adapter under test is known: from here on every `nvidia-smi` query of the run (driver, clocks,
/// snapshots, compute apps) is skipped and answers `None`/null when the adapter is not an NVIDIA one. Returns whether
/// the queries stay on.
#[cfg(feature = "gpu")]
pub fn limit_smi_to_adapter(vendor: u32) -> bool {
    let on = smi_describes_vendor(vendor);
    SMI_ENABLED.store(on, Ordering::Relaxed);
    on
}

/// Whether `nvidia-smi` is queried in this run (false on an adapter it does not describe).
pub fn smi_enabled() -> bool {
    SMI_ENABLED.load(Ordering::Relaxed)
}

/// `nvidia-smi` with `args` through [`capture`], or `None` without running it when the adapter is not an NVIDIA one.
fn capture_smi(args: &[&str]) -> Option<String> {
    smi_enabled().then(|| capture("nvidia-smi", args)).flatten()
}

/// Runs `program args` and returns its trimmed stdout, or `None` when it cannot run or fails.
fn capture(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program).args(args).output().ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn cpu_name() -> String {
    if cfg!(windows) {
        let key = r"HKLM\HARDWARE\DESCRIPTION\System\CentralProcessor\0";
        if let Some(text) = capture("reg", &["query", key, "/v", "ProcessorNameString"])
            && let Some(line) = text.lines().find(|l| l.contains("ProcessorNameString"))
            && let Some((_, name)) = line.split_once("REG_SZ")
        {
            return name.trim().to_owned();
        }
    } else if let Some(text) = capture("sh", &["-c", "grep -m1 'model name' /proc/cpuinfo"])
        && let Some((_, name)) = text.split_once(':')
    {
        return name.trim().to_owned();
    }
    "unknown".to_owned()
}

fn os_name() -> String {
    if cfg!(windows) {
        capture("cmd", &["/C", "ver"]).unwrap_or_else(|| "Windows".to_owned())
    } else {
        capture("uname", &["-sr"]).unwrap_or_else(|| std::env::consts::OS.to_owned())
    }
}

/// The active power scheme's name (not its GUID).
fn power_plan() -> String {
    if cfg!(windows)
        && let Some(text) = capture("powercfg", &["/getactivescheme"])
        && let (Some(open), Some(close)) = (text.rfind('('), text.rfind(')'))
        && open < close
    {
        return text[open + 1..close].to_owned();
    }
    "unknown".to_owned()
}

fn commit() -> String {
    let manifest_dir = env!("CARGO_MANIFEST_DIR");
    let output = Command::new("git")
        .args(["-c", "safe.directory=*", "rev-parse", "--short=12", "HEAD"])
        .current_dir(manifest_dir)
        .output();
    match output {
        Ok(output) if output.status.success() => {
            String::from_utf8_lossy(&output.stdout).trim().to_owned()
        }
        _ => "unknown".to_owned(),
    }
}

// The covered paths (`COVERED_PATHS`), one list for `build.rs` and for this file (D309).
include!("../build_paths.rs");

/// The git tree (or blob) id of each covered path, in the order of `COVERED_PATHS` as `build.rs` embeds them and as
/// `git rev-parse <head>:<path>` answers at run time (D309).
pub type TreeIds = Vec<(String, String)>;

/// What git says about the source tree this binary is run from (plan 2.4 item 1). Every field is `None` when git cannot
/// say: the judgement treats that as "not publishable", never as a pass.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GitState {
    /// `git rev-parse <head>:<path>` for every covered path (`<head>` is the `head` below, read first), `None` when any
    /// call failed or answered nothing. Not a field of the run file's `source` objects; the judgement compares it with
    /// the ids embedded in the binary.
    pub source_trees: Option<TreeIds>,
    /// `git rev-parse HEAD`, the full id.
    pub head: Option<String>,
    /// Whether `git status --porcelain --untracked-files=all` lists anything (a user setting such as
    /// `status.showUntrackedFiles=no` cannot hide an untracked file from it).
    pub dirty: Option<bool>,
    /// `git rev-parse origin/main`.
    pub origin_main: Option<String>,
    /// `git merge-base --is-ancestor HEAD origin/main`: exit 0 is yes, exit 1 is no, anything else is unknown.
    pub ancestor_of_origin_main: Option<bool>,
}

impl GitState {
    /// The first 12 characters of HEAD, or `unknown`.
    pub fn short(&self) -> String {
        self.head.as_deref().map_or_else(
            || "unknown".to_owned(),
            |head| head.chars().take(12).collect(),
        )
    }
}

/// One git call: its arguments (after `git -c safe.directory=*`) in, its exit code and trimmed standard output out
/// (`None` when git could not be run).
pub type GitCall<'a> = dyn Fn(&[&str]) -> Option<(i32, String)> + 'a;

/// Reads the state through `git`.
pub fn git_state_with(git: &GitCall<'_>) -> GitState {
    let ok = |args: &[&str]| git(args).filter(|(code, _)| *code == 0).map(|(_, out)| out);
    // HEAD is read once, first, and the tree ids are asked of that commit by its id (`<sha>:<path>`, not `HEAD:<path>`),
    // so the ids and the recorded head are always the same commit even if HEAD moves between the calls; a later move
    // is caught by the end-of-run read (`source_change`).
    let head = ok(&["rev-parse", "HEAD"]).filter(|id| !id.is_empty());
    let source_trees = head
        .as_deref()
        .filter(|head| is_object_id(head))
        .and_then(|head| {
            COVERED_PATHS
                .iter()
                .map(|path| {
                    ok(&["rev-parse", &format!("{head}:{path}")])
                        .filter(|id| is_object_id(id))
                        .map(|id| ((*path).to_owned(), id))
                })
                .collect()
        });
    GitState {
        source_trees,
        head,
        dirty: ok(&["status", "--porcelain", "--untracked-files=all"]).map(|out| !out.is_empty()),
        origin_main: ok(&["rev-parse", "origin/main"]).filter(|id| !id.is_empty()),
        ancestor_of_origin_main: git(&["merge-base", "--is-ancestor", "HEAD", "origin/main"])
            .and_then(|(code, _)| match code {
                0 => Some(true),
                1 => Some(false),
                _ => None,
            }),
    }
}

/// A git object id as the judgement takes it: hexadecimal and not empty.
fn is_object_id(text: &str) -> bool {
    !text.is_empty() && text.chars().all(|c| c.is_ascii_hexdigit())
}

/// The source tree this binary was compiled from (`build.rs`): the id of each covered path at the build's HEAD, `None`
/// when git could not say. A run whose HEAD holds other ids is not publishable: the binary is not the code of the
/// commit it would be labelled with.
pub fn build_trees() -> Option<TreeIds> {
    build_trees_from(option_env!("GUST_BENCH_BUILD_TREES"))
}

/// The meaning of the `GUST_BENCH_BUILD_TREES` value, `path=id;path=id;...`: `None` when it is unset or empty, when an
/// entry has no `=`, no path or an id that is empty or not hexadecimal (the build script writes an empty id for a path
/// git could not answer for), never a partial list.
pub fn build_trees_from(value: Option<&str>) -> Option<TreeIds> {
    let ids: Option<TreeIds> = value?
        .split(';')
        .map(|entry| {
            let (path, id) = entry.split_once('=')?;
            (!path.is_empty() && is_object_id(id)).then(|| (path.to_owned(), id.to_owned()))
        })
        .collect();
    ids.filter(|ids| !ids.is_empty())
}

/// The embedded ids as the run file's `build_source_trees` field: an object from path to id, `null` when unknown.
pub fn build_trees_json() -> Value {
    build_trees().map_or(Value::Null, |ids| {
        Value::Object(
            ids.into_iter()
                .map(|(path, id)| (path, json!(id)))
                .collect(),
        )
    })
}

/// Whether the covered paths had uncommitted changes (untracked files included) when this binary was compiled
/// (`build.rs`), `None` when git could not say. A run whose build was dirty is not publishable: the binary is code that
/// no commit holds.
pub fn build_dirty() -> Option<bool> {
    build_dirty_from(option_env!("GUST_BENCH_BUILD_DIRTY"))
}

/// The meaning of the `GUST_BENCH_BUILD_DIRTY` value: `1` dirty, `0` clean, anything else (empty, unset) unknown.
pub fn build_dirty_from(value: Option<&str>) -> Option<bool> {
    match value {
        Some("1") => Some(true),
        Some("0") => Some(false),
        _ => None,
    }
}

/// The cargo profile this binary was built with (`release`, `functional`, `debug`, ...), the name of its target
/// directory as `build.rs` read it from `OUT_DIR`; `unknown` when it could not be derived. Debug assertions cannot tell
/// `release` from `functional` (LTO and codegen units differ), so the publishable judgement reads this.
pub fn build_profile() -> &'static str {
    option_env!("GUST_BENCH_CARGO_PROFILE")
        .filter(|profile| !profile.is_empty())
        .unwrap_or("unknown")
}

/// The git state of the checkout this crate is built in.
pub fn git_state() -> GitState {
    git_state_with(&|args| {
        let output = Command::new("git")
            .args(["-c", "safe.directory=*"])
            .args(args)
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .output()
            .ok()?;
        Some((
            output.status.code()?,
            String::from_utf8_lossy(&output.stdout).trim().to_owned(),
        ))
    })
}

/// Whether the source moved between two reads of [`git_state`] (a run starts and ends with one each): a different
/// HEAD, other covered source-tree ids, or a tree that is not clean at the end. `None` when it did not.
pub fn source_change(start: &GitState, end: &GitState) -> Option<String> {
    if start.head != end.head {
        return Some("HEAD moved during the run".to_owned());
    }
    if start.source_trees != end.source_trees {
        return Some("the covered source trees changed during the run".to_owned());
    }
    (end.dirty != Some(false)).then(|| "the tree was not clean at the end of the run".to_owned())
}

/// Seconds since the Unix epoch (0 when the clock is before it).
pub fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// `2026-11-15T08:05:00Z` for a Unix time (proleptic Gregorian, days-to-civil by Howard Hinnant's algorithm).
pub fn utc_text(unix_s: u64) -> String {
    let days = (unix_s / 86_400) as i64;
    let rest = unix_s % 86_400;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rest / 3_600,
        rest % 3_600 / 60,
        rest % 60
    )
}

/// The cargo features this binary was built with, as the results file records them.
pub fn build_features() -> Vec<&'static str> {
    let mut features = Vec::new();
    if cfg!(feature = "gpu") {
        features.push("gpu");
    }
    if cfg!(feature = "slang-runtime") {
        features.push("slang-runtime");
    }
    if cfg!(feature = "spirv-route") {
        features.push("spirv-route");
    }
    // The counting allocator is active in a `profile-counts` build, so a timing run from it would be tainted.
    if cfg!(feature = "profile-counts") {
        features.push("profile-counts");
    }
    if cfg!(feature = "wgpu-trace") {
        features.push("wgpu-trace");
    }
    // A third device on the adapter and one more backend in the rotation (m10.b4), so a run from it is not a publishable
    // table until that has been measured not to change the other backends.
    if cfg!(feature = "rust-gpu") {
        features.push("rust-gpu");
    }
    // A device of its own besides GUST's and the hand device, two more backends in the rotation, and wgpu's default features
    // for every row (m10.b2), for the same reason.
    if cfg!(feature = "cubecl") {
        features.push("cubecl");
    }
    features
}

/// The parts of the machine and build record that do not need a GPU.
fn machine_common(rayon_threads: usize) -> serde_json::Map<String, Value> {
    let value = json!({
        "os": os_name(),
        "cpu": cpu_name(),
        "logical_cores": std::thread::available_parallelism().map_or(0, |n| n.get()),
        "rayon_threads_n": rayon_threads,
        "power_plan": power_plan(),
        "versions": {
            "rustc": capture("rustc", &["--version"]),
            "wgpu": if cfg!(feature = "gpu") { json!("30.0.2") } else { Value::Null },
            "rayon": "1.12.0",
            "gust_commit": commit(),
            "gust_bench": env!("CARGO_PKG_VERSION"),
        },
        "build": {
            "profile": build_profile(),
            "gust_profile": gust::profile::NAME,
            "gust_dual": cfg!(gust_dual),
            "debug_assertions": cfg!(debug_assertions),
            "features": build_features(),
        },
    });
    #[cfg_attr(not(any(feature = "rust-gpu", feature = "cubecl")), allow(unused_mut))]
    let mut map = match value {
        Value::Object(map) => map,
        _ => serde_json::Map::new(),
    };
    // The comparator's identity (m10.b4): the rust-gpu version, the toolchain and target that built the module, and the
    // sha256 of the module this binary embeds.
    #[cfg(feature = "rust-gpu")]
    if let Some(Value::Object(versions)) = map.get_mut("versions") {
        versions.insert("rust_gpu".to_owned(), crate::rustgpu_module::identity());
    }
    // The CubeCL comparator (m10.b2): its version, compiler and what each row is.
    #[cfg(feature = "cubecl")]
    if let Some(Value::Object(versions)) = map.get_mut("versions") {
        versions.insert("cubecl".to_owned(), crate::cubecl_backend::identity());
    }
    map
}

/// Everything about the machine and the build that a reader needs to reproduce the table.
#[cfg(feature = "gpu")]
pub fn machine(
    adapter: &wgpu::AdapterInfo,
    timestamps: bool,
    rayon_threads: usize,
    limits: &wgpu::Limits,
    hand_limits: &wgpu::Limits,
) -> Value {
    let mut map = machine_common(rayon_threads);
    map.insert(
        "adapter".to_owned(),
        json!({
            "name": adapter.name,
            "vendor_id": adapter.vendor,
            "device_id": adapter.device,
            "device_type": format!("{:?}", adapter.device_type),
            "backend": format!("{:?}", adapter.backend),
            "driver": adapter.driver,
            "driver_info": adapter.driver_info,
            "gpu_timestamps": timestamps,
        }),
    );
    map.insert(
        "nvidia_driver".to_owned(),
        json!(capture_smi(&[
            "--query-gpu=driver_version",
            "--format=csv,noheader"
        ])),
    );
    map.insert(
        "wgpu_limits".to_owned(),
        json!({
            "max_compute_workgroups_per_dimension": limits.max_compute_workgroups_per_dimension,
            "max_storage_buffer_binding_size": limits.max_storage_buffer_binding_size,
            "max_compute_invocations_per_workgroup": limits.max_compute_invocations_per_workgroup,
        }),
    );
    // The hand-WGSL device is a second device on the same adapter; both are opened with the same limit policy, and
    // both grants are recorded so a reader can see they match.
    map.insert(
        "wgpu_limits_hand_wgsl".to_owned(),
        json!({
            "max_compute_workgroups_per_dimension": hand_limits.max_compute_workgroups_per_dimension,
            "max_storage_buffer_binding_size": hand_limits.max_storage_buffer_binding_size,
            "max_compute_invocations_per_workgroup": hand_limits.max_compute_invocations_per_workgroup,
        }),
    );
    Value::Object(map)
}

/// The machine record of a build without a GPU runtime (`GUST_PROFILE=cpu`): no adapter, no limits.
#[cfg(not(feature = "gpu"))]
pub fn machine_cpu(rayon_threads: usize) -> Value {
    let mut map = machine_common(rayon_threads);
    map.insert("adapter".to_owned(), Value::Null);
    Value::Object(map)
}

/// `nvidia-smi --query-gpu=utilization.gpu,clocks.sm,clocks.mem` plus a few more fields, as numbers.
pub fn gpu_snapshot() -> Value {
    let fields = "utilization.gpu,clocks.sm,clocks.mem,temperature.gpu,power.draw,memory.used";
    let query = format!("--query-gpu={fields}");
    let Some(text) = capture_smi(&[&query, "--format=csv,noheader,nounits"]) else {
        return Value::Null;
    };
    let values = text
        .lines()
        .next()
        .unwrap_or("")
        .split(',')
        .map(|v| v.trim().parse::<f64>().ok())
        .collect::<Vec<_>>();
    let names = [
        "utilization_pct",
        "sm_mhz",
        "mem_mhz",
        "temp_c",
        "power_w",
        "mem_used_mib",
    ];
    let mut map = serde_json::Map::new();
    for (name, value) in names.iter().zip(values) {
        map.insert((*name).to_owned(), json!(value));
    }
    Value::Object(map)
}

/// The GPU clock state that decides whether a timing is a boost-clock timing: SM and memory clock, performance
/// state and the PCIe link generation (current, and what the GPU supports now) and width.
pub fn gpu_clocks() -> Value {
    let fields = "clocks.sm,clocks.mem,pstate,pcie.link.gen.gpucurrent,pcie.link.gen.max,pcie.link.width.current,clocks.max.sm,clocks.max.mem";
    let query = format!("--query-gpu={fields}");
    capture_smi(&[&query, "--format=csv,noheader,nounits"])
        .map_or(Value::Null, |text| parse_clocks(&text))
}

fn parse_clocks(text: &str) -> Value {
    let fields = text
        .lines()
        .next()
        .unwrap_or("")
        .split(',')
        .map(str::trim)
        .collect::<Vec<_>>();
    let number = |index: usize| fields.get(index).and_then(|v| v.parse::<f64>().ok());
    json!({
        "sm_mhz": number(0), "mem_mhz": number(1),
        "pstate": fields.get(2).filter(|v| !v.is_empty()),
        "pcie_gen_now": number(3), "pcie_gen_max": number(4), "pcie_width": number(5),
        "max_sm_mhz": number(6), "max_mem_mhz": number(7),
    })
}

/// Counts of processes that compete for the shared machine, and the number of processes `nvidia-smi` lists as GPU
/// clients (on Windows that list includes the desktop, so it is a coarse signal).
pub fn load_snapshot() -> Value {
    const WATCHED: [&str; 7] = [
        "cargo.exe",
        "rustc.exe",
        "slangc.exe",
        "gust-slang-reflect.exe",
        "lms.exe",
        "ollama.exe",
        "vmmem",
    ];
    let mut counts = serde_json::Map::new();
    if cfg!(windows)
        && let Some(text) = capture("tasklist", &["/FO", "CSV", "/NH"])
    {
        for watched in WATCHED {
            let count = text
                .lines()
                .filter(|line| {
                    line.trim_start_matches('"')
                        .to_ascii_lowercase()
                        .starts_with(watched)
                })
                .count();
            counts.insert(watched.to_owned(), json!(count));
        }
    }
    let gpu_apps = capture_smi(&[
        "--query-compute-apps=process_name,used_memory",
        "--format=csv,noheader",
    ])
    .map(|text| text.lines().filter(|line| !line.trim().is_empty()).count());
    json!({ "process_counts": counts, "gpu_compute_app_count": gpu_apps })
}

/// The provenance fields every results file carries at its top level (plan 2.5 item 8): the route, the build and the
/// adapter under test. The route is read from the build (`gust_wgpu::SPIRV_ROUTE`), never from a flag. `git` is the
/// state read at the start of the run.
#[cfg(feature = "gpu")]
pub fn provenance(adapter: &wgpu::AdapterInfo, git: &GitState) -> Value {
    let route = if gust_wgpu::SPIRV_ROUTE {
        "spirv"
    } else {
        "wgsl"
    };
    provenance_of(
        route,
        json!({
            "name": adapter.name, "backend": format!("{:?}", adapter.backend),
            "driver": adapter.driver, "driver_info": adapter.driver_info,
        }),
        git,
    )
}

/// The provenance of a build without a GPU runtime: route `cpu`, no adapter.
#[cfg(not(feature = "gpu"))]
pub fn provenance_cpu(git: &GitState) -> Value {
    provenance_of("cpu", Value::Null, git)
}

fn provenance_of(route: &str, adapter: Value, git: &GitState) -> Value {
    let release = !cfg!(debug_assertions);
    let mut cfgs = Vec::new();
    if cfg!(gust_dual) {
        cfgs.push("gust_dual");
    }
    json!({
        "route": route,
        "build": {
            "release": release,
            "profile": build_profile(),
            "gust_profile": gust::profile::NAME,
            "features": build_features(),
            "cfgs": cfgs,
            "commit": git.short(),
            "tree_dirty": git.dirty,
        },
        "adapter": adapter,
    })
}

/// The build script's own derivation of the profile name, compiled here so a test can call it.
#[cfg(test)]
#[allow(dead_code)] // the build script's other functions run only as the build script
#[path = "../build.rs"]
mod build_script;

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "gpu")]
    #[test]
    fn nvidia_smi_describes_an_nvidia_adapter_only() {
        assert!(smi_describes_vendor(0x10DE));
        // AMD (the Radeon 890M), Intel and the software rasteriser's id.
        for vendor in [0x1002, 0x8086, 0x10005] {
            assert!(!smi_describes_vendor(vendor), "vendor {vendor:#x}");
        }
    }

    /// `OUT_DIR` is `<target>[/<triple>]/<profile>/build/<package>-<hash>/out`; any other shape is `unknown`.
    #[test]
    fn the_cargo_profile_is_the_directory_above_build_or_unknown() {
        use std::path::Path;
        for (out_dir, want) in [
            ("t/release/build/gust-bench-0123/out", "release"),
            ("t/functional/build/gust-bench-0123/out", "functional"),
            (
                "t/x86_64-pc-windows-msvc/debug/build/gust-bench-0123/out",
                "debug",
            ),
            ("t/release/gust-bench-0123/out", "unknown"),
            ("t/debug/build/gust-bench/0123/out", "unknown"),
            ("out", "unknown"),
            ("", "unknown"),
        ] {
            assert_eq!(
                build_script::profile_of_out_dir(Path::new(out_dir)),
                want,
                "{out_dir}"
            );
        }
    }

    /// Pins the wiring `build.rs` (prints the variable) to `option_env!`: a missing variable would make every run
    /// non-publishable.
    #[test]
    fn the_build_script_supplies_the_cargo_profile() {
        assert_ne!(build_profile(), "unknown");
    }

    /// Pins the wiring `build.rs` (prints the variable) to `option_env!`: a missing or partial list would make every run
    /// non-publishable.
    #[test]
    fn the_build_script_supplies_the_source_tree_ids_of_every_covered_path() {
        let embedded = build_trees().expect("the build script embeds the ids when git can answer");
        assert_eq!(
            embedded
                .iter()
                .map(|(path, _)| path.as_str())
                .collect::<Vec<_>>(),
            COVERED_PATHS
        );
        assert_eq!(
            build_trees_json().as_object().unwrap().len(),
            COVERED_PATHS.len()
        );
    }

    #[test]
    fn the_embedded_source_trees_are_all_or_nothing() {
        let id = |c: char| c.to_string().repeat(40);
        let good = format!("crates={};bench={}", id('a'), id('b'));
        assert_eq!(
            build_trees_from(Some(&good)),
            Some(vec![
                ("crates".to_owned(), id('a')),
                ("bench".to_owned(), id('b'))
            ])
        );
        // Unset, empty, an empty id (git could not answer for that path), a missing `=`, a missing path and an id that
        // is not hexadecimal are all unknown: never a partial list.
        for bad in [
            None,
            Some(""),
            Some(&format!("crates={};bench=", id('a'))[..]),
            Some("crates"),
            Some(&format!("={}", id('a'))[..]),
            Some("crates=zz"),
        ] {
            assert_eq!(build_trees_from(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn one_failed_tree_call_makes_the_run_time_ids_unknown() {
        let head = "cd".repeat(20);
        let state = git_state_with(&|args| match args {
            ["rev-parse", "HEAD"] => Some((0, head.clone())),
            ["rev-parse", spec] if spec.ends_with(":bench") => Some((128, String::new())),
            ["rev-parse", spec] if spec.contains(':') => Some((0, "ab".repeat(20))),
            _ => None,
        });
        assert_eq!(state.source_trees, None);
        assert_eq!(state.head.as_deref(), Some(head.as_str()));
        let empty = git_state_with(&|args| match args {
            ["rev-parse", "HEAD"] => Some((0, head.clone())),
            ["rev-parse", spec] if spec.contains(':') => Some((0, String::new())),
            _ => None,
        });
        assert_eq!(empty.source_trees, None);
        // No HEAD, no ids: there is no commit to ask.
        let headless = git_state_with(&|args| match args {
            ["rev-parse", spec] if spec.contains(':') => Some((0, "ab".repeat(20))),
            _ => None,
        });
        assert_eq!(headless.source_trees, None);
    }

    /// M1 (D309): HEAD is read first and every tree id is asked of that sha, so ids of another commit can never be
    /// recorded beside this head, even if HEAD moves between the calls.
    #[test]
    fn the_run_time_ids_are_those_of_the_head_that_was_read() {
        let calls = std::cell::RefCell::new(Vec::<String>::new());
        let head_reads = std::cell::Cell::new(0);
        let (a, b) = ("a1".repeat(20), "b2".repeat(20));
        // HEAD answers A the first time and B afterwards (it moved); a commit answers with its own ids.
        let state = git_state_with(&|args| {
            calls.borrow_mut().push(args.join(" "));
            match args {
                ["rev-parse", "HEAD"] => {
                    head_reads.set(head_reads.get() + 1);
                    Some((
                        0,
                        if head_reads.get() == 1 {
                            a.clone()
                        } else {
                            b.clone()
                        },
                    ))
                }
                ["rev-parse", spec] if spec.starts_with("HEAD:") => {
                    // A `HEAD:<path>` question would be answered by whichever commit HEAD names now: the mutant.
                    Some((0, "ee".repeat(20)))
                }
                ["rev-parse", spec] => {
                    let (sha, _) = spec.split_once(':')?;
                    let tag = if sha == a { "a1" } else { "b2" };
                    Some((0, tag.repeat(20)))
                }
                _ => None,
            }
        });
        assert_eq!(state.head.as_deref(), Some(a.as_str()));
        let trees = state.source_trees.expect("the ids of the first head");
        assert!(trees.iter().all(|(_, id)| *id == a), "{trees:?}");
        assert_eq!(head_reads.get(), 1, "HEAD is read once");
        let calls = calls.into_inner();
        assert_eq!(calls[0], "rev-parse HEAD", "HEAD comes before any tree id");
        assert!(
            calls[1..=COVERED_PATHS.len()]
                .iter()
                .all(|call| call.starts_with(&format!("rev-parse {a}:"))),
            "{calls:?}"
        );
    }

    /// One list, used three times (D309): the paths the build script watches, the paths whose ids it embeds and the
    /// paths whose ids are read at run time all come from `COVERED_PATHS`. A path hashed but not watched gives a stale
    /// id (false refusals); watched but not hashed gives a hole.
    #[test]
    fn the_watched_the_embedded_and_the_run_time_paths_are_one_list() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..");
        // The gate case (a target directory outside the tree) and the in-tree case (`bench/target`).
        let outside = std::env::temp_dir();
        let inside = root.join("bench").join("target");
        assert!(!build_script::is_inside(&outside, &root.join("bench")));
        assert!(build_script::is_inside(
            &root.join("bench"),
            &root.join("bench")
        ));
        let new_entry = root.join("bench").join("a-new-top-level-entry.md");
        for (out_dir, whole) in [(&outside, true), (&inside, false)] {
            let watched = build_script::rerun_paths(&root, out_dir);
            for covered in COVERED_PATHS {
                assert!(
                    watched
                        .iter()
                        .any(|path| path.starts_with(root.join(covered))),
                    "`{covered}` is hashed but not watched"
                );
            }
            for path in &watched {
                assert!(
                    COVERED_PATHS
                        .iter()
                        .any(|covered| path.starts_with(root.join(covered))),
                    "{path:?} is watched but not hashed"
                );
                assert!(
                    !path.starts_with(root.join("bench").join("target")),
                    "{path:?}: every build writes to bench/target"
                );
            }
            // A top-level entry that appears in `bench` after the build changes the id of `bench`: with a target
            // directory outside the tree it must be watched (as part of the whole directory); in-tree it cannot be
            // (the blocker text names `touch bench/Cargo.toml`).
            assert_eq!(
                watched.iter().any(|path| new_entry.starts_with(path)),
                whole,
                "{out_dir:?}"
            );
            assert_eq!(watched.contains(&root.join("bench")), whole, "{out_dir:?}");
        }
        // The same on a tree of its own: an entry added after the build, in the gate case.
        let fake = std::env::temp_dir().join(format!("gust-bench-watch-{}", std::process::id()));
        std::fs::create_dir_all(fake.join("bench").join("target")).unwrap();
        std::fs::write(fake.join("bench").join("old.rs"), "").unwrap();
        let before = build_script::rerun_paths(&fake, &outside);
        let in_tree = build_script::rerun_paths(&fake, &fake.join("bench").join("target"));
        std::fs::write(fake.join("bench").join("new.md"), "").unwrap();
        let hashed_but_unwatched = !before
            .iter()
            .any(|path| fake.join("bench").join("new.md").starts_with(path));
        let in_tree_unwatched = !in_tree
            .iter()
            .any(|path| fake.join("bench").join("new.md").starts_with(path));
        std::fs::remove_dir_all(&fake).unwrap();
        assert!(
            !hashed_but_unwatched,
            "an entry added after the build is not watched"
        );
        assert!(
            in_tree_unwatched,
            "the in-tree target keeps the entry-by-entry watch"
        );
        // The build's dirty check: the covered paths only, each top-anchored, untracked files included.
        let status = build_script::dirty_status_args();
        assert_eq!(
            status[..4],
            ["status", "--porcelain", "--untracked-files=all", "--"]
        );
        assert_eq!(
            status[4..],
            COVERED_PATHS.map(|path| format!(":(top){path}"))
        );
        let value = build_script::tree_ids_value(&|args| Some(format!("{:040x}", args[1].len())));
        let embedded = build_trees_from(Some(&value)).unwrap();
        assert_eq!(
            embedded
                .iter()
                .map(|(path, _)| path.as_str())
                .collect::<Vec<_>>(),
            COVERED_PATHS
        );
        let asked = std::cell::RefCell::new(Vec::new());
        git_state_with(&|args| {
            if let ["rev-parse", spec] = args {
                asked.borrow_mut().push((*spec).to_owned());
                return Some((0, "ab".repeat(20)));
            }
            None
        });
        let head = "ab".repeat(20);
        let asked: Vec<String> = asked
            .into_inner()
            .into_iter()
            .filter_map(|spec| spec.strip_prefix(&format!("{head}:")).map(str::to_owned))
            .collect();
        assert_eq!(asked, COVERED_PATHS);
        // The build script's own list is the same constant.
        assert_eq!(build_script::COVERED_PATHS, COVERED_PATHS);
    }

    #[test]
    fn the_build_dirty_flag_is_unknown_unless_the_build_said_one_way_or_the_other() {
        assert_eq!(build_dirty_from(Some("0")), Some(false));
        assert_eq!(build_dirty_from(Some("1")), Some(true));
        assert_eq!(build_dirty_from(Some("")), None);
        assert_eq!(build_dirty_from(Some("maybe")), None);
        assert_eq!(build_dirty_from(None), None);
    }

    /// What git answers, as the closure of `git_state_with` sees it: the arguments after `git -c safe.directory=*`.
    fn git_says(
        head: Option<(i32, &str)>,
        status: Option<(i32, &str)>,
        origin: Option<(i32, &str)>,
        ancestor: Option<i32>,
    ) -> GitState {
        git_state_with(&|args| match args {
            ["rev-parse", "HEAD"] => head.map(|(c, o)| (c, o.to_owned())),
            ["rev-parse", spec] if spec.contains(':') => {
                head.map(|(c, _)| (c, format!("{:040x}", spec.len())))
            }
            ["status", "--porcelain", "--untracked-files=all"] => {
                status.map(|(c, o)| (c, o.to_owned()))
            }
            ["rev-parse", "origin/main"] => origin.map(|(c, o)| (c, o.to_owned())),
            ["merge-base", "--is-ancestor", "HEAD", "origin/main"] => {
                ancestor.map(|c| (c, String::new()))
            }
            other => panic!("unexpected git call {other:?}"),
        })
    }

    #[test]
    fn the_git_state_reads_head_the_tree_and_the_ancestry_and_never_guesses() {
        let clean = git_says(
            Some((0, "0123456789abcdef0123")),
            Some((0, "")),
            Some((0, "fedcba9876543210fedc")),
            Some(0),
        );
        assert_eq!(clean.head.as_deref(), Some("0123456789abcdef0123"));
        assert_eq!(clean.short(), "0123456789ab");
        assert_eq!(clean.dirty, Some(false));
        assert_eq!(clean.origin_main.as_deref(), Some("fedcba9876543210fedc"));
        assert_eq!(clean.ancestor_of_origin_main, Some(true));
        // The run-time source tree is one `git rev-parse HEAD:<path>` per covered path, in the order of the list.
        let trees = clean.source_trees.as_ref().unwrap();
        assert_eq!(
            trees
                .iter()
                .map(|(path, _)| path.as_str())
                .collect::<Vec<_>>(),
            COVERED_PATHS
        );
        assert!(trees.iter().all(|(_, id)| id.len() == 40));
        // Anything in `git status --porcelain` is dirty; exit 1 of merge-base is "not an ancestor"; exit 128 (no
        // origin/main) and a git that cannot run are unknown, never yes.
        let dirty = git_says(
            Some((0, "abc")),
            Some((0, "?? untracked.txt")),
            Some((128, "")),
            Some(1),
        );
        assert_eq!(dirty.dirty, Some(true));
        assert_eq!(dirty.origin_main, None);
        assert_eq!(dirty.ancestor_of_origin_main, Some(false));
        let unknown = git_says(Some((128, "")), Some((128, "")), None, Some(128));
        assert_eq!(
            unknown,
            GitState {
                source_trees: None,
                head: None,
                dirty: None,
                origin_main: None,
                ancestor_of_origin_main: None
            }
        );
        assert_eq!(unknown.short(), "unknown");
        let missing = git_says(None, None, None, None);
        assert_eq!(missing.ancestor_of_origin_main, None);
    }

    #[test]
    fn a_source_change_is_a_moved_head_or_a_tree_that_is_not_clean_at_the_end() {
        let at = |head: &str, dirty| GitState {
            head: Some(head.to_owned()),
            dirty,
            ..GitState::default()
        };
        assert_eq!(
            source_change(&at("a", Some(false)), &at("a", Some(false))),
            None
        );
        assert!(
            source_change(&at("a", Some(false)), &at("b", Some(false)))
                .unwrap()
                .contains("HEAD moved")
        );
        assert!(
            source_change(&at("a", Some(false)), &at("a", Some(true)))
                .unwrap()
                .contains("not clean")
        );
        assert!(source_change(&at("a", Some(false)), &at("a", None)).is_some());
        // The covered ids are compared too: the same head with other ids (or ids that became unknown) is a change.
        let with = |ids: Option<&str>| GitState {
            source_trees: ids.map(|id| vec![("crates".to_owned(), id.to_owned())]),
            ..at("a", Some(false))
        };
        assert_eq!(source_change(&with(Some("1")), &with(Some("1"))), None);
        assert!(
            source_change(&with(Some("1")), &with(Some("2")))
                .unwrap()
                .contains("source trees")
        );
        assert!(source_change(&with(Some("1")), &with(None)).is_some());
    }

    #[test]
    fn utc_text_formats_known_instants() {
        assert_eq!(utc_text(0), "1970-01-01T00:00:00Z");
        assert_eq!(utc_text(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(utc_text(1_700_000_000), "2023-11-14T22:13:20Z");
        assert_eq!(utc_text(1_794_729_900), "2026-11-15T08:05:00Z");
        assert_eq!(utc_text(4_102_444_799), "2099-12-31T23:59:59Z");
    }

    #[test]
    fn clocks_parse_into_numbers_and_a_pstate() {
        let value = parse_clocks("2655, 14001, P0, 4, 5, 16, 3090, 14001\n");
        assert_eq!(value["sm_mhz"], 2655.0);
        assert_eq!(value["pstate"], "P0");
        assert_eq!(value["pcie_gen_now"], 4.0);
        assert_eq!(value["pcie_width"], 16.0);
        assert_eq!(value["max_mem_mhz"], 14001.0);
        let bad = parse_clocks("[N/A], x, P8");
        assert!(bad["sm_mhz"].is_null() && bad["pstate"].is_string());
        assert!(parse_clocks("")["sm_mhz"].is_null());
    }

    #[test]
    fn provenance_pins_route_build_and_adapter() {
        let value = provenance_of(
            "wgsl",
            json!({ "name": "Test GPU", "backend": "Vulkan", "driver": "555.55", "driver_info": "driver 1" }),
            &GitState {
                source_trees: None,
                head: Some("0123456789abcdef".to_owned()),
                dirty: Some(true),
                origin_main: Some("fedcba".to_owned()),
                ancestor_of_origin_main: Some(false),
            },
        );
        assert_eq!(value["build"]["commit"], "0123456789ab");
        assert_eq!(value["build"]["tree_dirty"], true);
        assert_eq!(value["route"], "wgsl");
        assert_eq!(value["build"]["release"], !cfg!(debug_assertions));
        assert_eq!(value["build"]["profile"], build_profile());
        assert_eq!(value["build"]["features"], json!(build_features()));
        assert_eq!(value["build"]["gust_profile"], gust::profile::NAME);
        assert_eq!(value["adapter"]["name"], "Test GPU");
        assert_eq!(value["adapter"]["backend"], "Vulkan");
        assert_eq!(value["adapter"]["driver"], "555.55");
        let mut keys = value
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>();
        keys.sort_unstable();
        assert_eq!(keys, ["adapter", "build", "route"]);
    }

    /// The features list names what the binary was built with: a `cpu`-profile build (no `gpu`) says so, and a run of
    /// one build never reads as the other.
    #[test]
    fn the_features_list_follows_the_build() {
        let features = build_features();
        assert_eq!(features.contains(&"gpu"), cfg!(feature = "gpu"));
        assert_eq!(
            features.contains(&"slang-runtime"),
            cfg!(feature = "slang-runtime")
        );
        assert_eq!(
            features.contains(&"spirv-route"),
            cfg!(feature = "spirv-route")
        );
        assert_eq!(
            features.contains(&"profile-counts"),
            cfg!(feature = "profile-counts")
        );
        assert_eq!(
            features.contains(&"wgpu-trace"),
            cfg!(feature = "wgpu-trace")
        );
    }
}
