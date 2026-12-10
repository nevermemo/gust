//! The on-disk pipeline cache (D414, provisional): `DeviceOptions::with_pipeline_cache_dir`, `save_pipeline_cache` and
//! `pipeline_disk_cache_stats`. The kernel is the precompiled vector-add of `tests/precompiled.rs`, the one kind of
//! kernel the cache serves. Every test runs on the GPU; where the adapter has no `PIPELINE_CACHE` feature or no cache
//! key (lavapipe may lack either) the state must be `Unsupported`, and a device that has both must not be.

#![cfg_attr(not(target_arch = "wasm32"), allow(clippy::disallowed_methods))]

mod common;

use std::path::{Path, PathBuf};

use gust::{Artifact, Format, KernelDescriptor, gpu_module};
use gust_wgpu::{
    BufferBinding, DeviceOptions, FeaturesPolicy, GpuBufferAccess, HeadlessDevice, LimitsPolicy,
    PipelineDiskCacheState as State,
};

#[gpu_module]
mod vector_add {
    #[kernel(workgroup_size(64, 1, 1))]
    pub fn add(
        id: SV_DispatchThreadID,
        a: StructuredBuffer<float>,
        b: StructuredBuffer<float>,
        mut out: RWStructuredBuffer<float>,
    ) {
        let i = id.x;
        if i < out.len() {
            out[i] = a[i] + b[i];
        }
    }
}

const ARTIFACT: Artifact = Artifact::new(
    Format::Wgsl,
    "52e85c5f03f72272",
    include_bytes!("fixtures/precompiled/52e85c5f03f72272.wgsl"),
    include_str!("fixtures/precompiled/52e85c5f03f72272.wgsl.reflection.json"),
);
const PRE: KernelDescriptor = vector_add::add::DESCRIPTOR.with_artifacts(&[ARTIFACT]);
const COUNT: usize = 1000;
const CHILD_DIR: &str = "GUST_PCACHE_CHILD_DIR";

/// What `HeadlessDevice::new` opens, without the cache.
fn base_options() -> DeviceOptions {
    DeviceOptions::default()
        .with_backends(wgpu::Backends::VULKAN)
        .with_limits(LimitsPolicy::Default)
        .with_features(FeaturesPolicy::Default)
}

fn open(dir: &Path) -> HeadlessDevice {
    HeadlessDevice::with_options(base_options().with_pipeline_cache_dir(dir))
        .expect("Vulkan adapter required")
}

/// A fresh directory under the system temp dir (not created: the first save does that).
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("gust-pcache-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

/// Run the kernel and compare with the host sum, which is exact in f32; returns the output.
fn run(device: &HeadlessDevice) -> Vec<f32> {
    let a: Vec<f32> = (0..COUNT).map(|i| i as f32 * 0.5).collect();
    let b: Vec<f32> = (0..COUNT).map(|i| 100.0 - i as f32 * 0.25).collect();
    let (a_buf, b_buf) = (
        device.create_typed_buffer("a", &a, GpuBufferAccess::ReadOnly),
        device.create_typed_buffer("b", &b, GpuBufferAccess::ReadOnly),
    );
    let out = device.create_typed_buffer("out", &[0.0_f32; COUNT], GpuBufferAccess::ReadWrite);
    let bindings = [
        BufferBinding::read_only(&a_buf),
        BufferBinding::read_only(&b_buf),
        BufferBinding::read_write(&out),
    ];
    device
        .dispatch_buffers(&PRE, COUNT as u32, &bindings)
        .unwrap();
    let got = device.read_typed_buffer(&out).unwrap();
    let expected: Vec<f32> = a.iter().zip(&b).map(|(a, b)| a + b).collect();
    assert_eq!(got, expected);
    got
}

/// Whether this device can use the cache: it asked for `PIPELINE_CACHE` and got it (the open requests the feature
/// whenever the adapter offers it), and wgpu has a cache key for the adapter (Vulkan only). The state must say so, so a
/// test cannot pass because the feature was never requested.
fn supported(device: &HeadlessDevice) -> bool {
    device
        .wgpu_device()
        .features()
        .contains(wgpu::Features::PIPELINE_CACHE)
        && wgpu::util::pipeline_cache_key(device.adapter_info()).is_some()
}

/// Open a cold device on `dir`, run, save; the file's path, or `None` when the adapter cannot use the cache.
fn save_cold(dir: &Path) -> Option<PathBuf> {
    let device = open(dir);
    run(&device);
    let saved = device.save_pipeline_cache().unwrap();
    let state = device.pipeline_disk_cache_stats().state;
    if supported(&device) {
        assert_eq!(state, State::Empty);
        assert!(saved.bytes > 0 && saved.entries == 1, "{saved:?}");
        Some(saved.path.unwrap())
    } else {
        assert_eq!(state, State::Unsupported);
        assert_eq!((saved.path, saved.bytes), (None, 0));
        None
    }
}

/// A warm device on `dir` rejected the file; it still runs correctly, builds the kernel as new, and its save replaces
/// the file so that the next open loads it.
fn assert_rejected_then_healed(dir: &Path) {
    let device = open(dir);
    assert_eq!(device.pipeline_disk_cache_stats().state, State::Rejected);
    run(&device);
    let stats = device.pipeline_disk_cache_stats();
    assert_eq!((stats.known, stats.new, stats.loaded_entries), (0, 1, 0));
    device.save_pipeline_cache().unwrap();
    assert_eq!(open(dir).pipeline_disk_cache_stats().state, State::Loaded);
}

#[test]
fn results_are_equal_uncached_cold_and_warm() {
    let dir = scratch("equal");
    let uncached = run(&common::device());
    let cold = open(&dir);
    assert_eq!(run(&cold), uncached);
    cold.save_pipeline_cache().unwrap();
    let warm = open(&dir);
    assert_eq!(run(&warm), uncached);
    let stats = warm.pipeline_disk_cache_stats();
    if supported(&warm) {
        assert_eq!(stats.state, State::Loaded);
        assert_eq!((stats.loaded_entries, stats.known, stats.new), (1, 1, 0));
    } else {
        assert_eq!(stats.state, State::Unsupported);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_fresh_process_reads_the_saved_file() {
    if let Some(dir) = std::env::var_os(CHILD_DIR) {
        // The child: a process that never built the kernel opens the file the parent saved.
        let device = open(Path::new(&dir));
        run(&device);
        let stats = device.pipeline_disk_cache_stats();
        if supported(&device) {
            assert_eq!((stats.state, stats.known, stats.new), (State::Loaded, 1, 0));
        } else {
            assert_eq!(stats.state, State::Unsupported);
        }
        return;
    }
    let dir = scratch("fresh");
    save_cold(&dir);
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "a_fresh_process_reads_the_saved_file",
            "--exact",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD_DIR, &dir)
        .output()
        .unwrap();
    let (stdout, stderr) = (
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    assert!(
        output.status.success(),
        "the child failed:\n{stdout}\n{stderr}"
    );
    // A filter that matched nothing would pass too: the child must have run its one test.
    assert!(
        stdout.contains("1 passed"),
        "the child ran no test:\n{stdout}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_truncated_file_is_rejected_and_results_stay_correct() {
    let dir = scratch("truncated");
    let Some(path) = save_cold(&dir) else { return };
    let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    file.set_len(file.metadata().unwrap().len() / 2).unwrap();
    drop(file);
    assert_rejected_then_healed(&dir);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_file_for_another_driver_is_rejected_and_results_stay_correct() {
    let dir = scratch("foreign");
    let Some(path) = save_cold(&dir) else { return };
    // Replace the driver string of the header (offset 36: a u32 length and the bytes, see `disk_cache.rs`).
    let bytes = std::fs::read(&path).unwrap();
    let old = u32::from_le_bytes(bytes[36..40].try_into().unwrap()) as usize;
    let foreign = b"a driver this machine does not have";
    let mut edited = bytes[..36].to_vec();
    edited.extend_from_slice(&(foreign.len() as u32).to_le_bytes());
    edited.extend_from_slice(foreign);
    edited.extend_from_slice(&bytes[40 + old..]);
    std::fs::write(&path, edited).unwrap();
    assert_rejected_then_healed(&dir);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_option_off_asks_for_exactly_what_it_asked_for_before() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .expect("adapter required");
    let off = DeviceOptions::default();
    assert_eq!(off.pipeline_cache_dir, None);
    let plain = off.device_request(&adapter).unwrap();
    assert!(!plain.features.contains(wgpu::Features::PIPELINE_CACHE));
    let on = off
        .clone()
        .with_pipeline_cache_dir("unused")
        .device_request(&adapter)
        .unwrap();
    assert_eq!(on.limits, plain.limits);
    assert_eq!(
        on.features,
        plain.features | (adapter.features() & wgpu::Features::PIPELINE_CACHE)
    );
    let device = common::device();
    assert!(
        !device
            .wgpu_device()
            .features()
            .contains(wgpu::Features::PIPELINE_CACHE)
    );
    let stats = device.pipeline_disk_cache_stats();
    assert_eq!(
        (stats.state, stats.loaded_entries, stats.known, stats.new),
        (State::Off, 0, 0, 0)
    );
    let saved = device.save_pipeline_cache().unwrap();
    assert_eq!((saved.path, saved.bytes, saved.entries), (None, 0, 0));
}

#[test]
fn opening_creates_nothing_and_an_unsupported_adapter_writes_nothing() {
    let dir = scratch("unsupported");
    let device = open(&dir);
    let state = device.pipeline_disk_cache_stats().state;
    run(&device);
    assert!(
        !dir.exists(),
        "opening and running must not create the directory"
    );
    if supported(&device) {
        assert_eq!(state, State::Empty);
    } else {
        assert_eq!(state, State::Unsupported);
        assert_eq!(device.save_pipeline_cache().unwrap().bytes, 0);
        assert!(
            !dir.exists(),
            "an unsupported device must not create the directory"
        );
        assert_eq!(device.pipeline_disk_cache_stats().new, 0);
    }
}

#[test]
fn two_concurrent_saves_leave_a_loadable_file() {
    let dir = scratch("concurrent");
    let (first, second) = (open(&dir), open(&dir));
    run(&first);
    run(&second);
    std::thread::scope(|scope| {
        for device in [&first, &second] {
            scope.spawn(move || {
                // A save may fail while another thread holds the file (a sharing violation on Windows): the old file
                // stays, and that is all this test asks of a failed save.
                for _ in 0..8 {
                    let _ = device.save_pipeline_cache();
                }
            });
        }
    });
    let warm = open(&dir);
    run(&warm);
    let stats = warm.pipeline_disk_cache_stats();
    if supported(&warm) {
        assert_eq!((stats.state, stats.known, stats.new), (State::Loaded, 1, 0));
        let names: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert!(
            names.iter().all(|name| !name.ends_with(".tmp")),
            "a temp file was left behind: {names:?}"
        );
    } else {
        assert_eq!(stats.state, State::Unsupported);
    }
    let _ = std::fs::remove_dir_all(&dir);
}
