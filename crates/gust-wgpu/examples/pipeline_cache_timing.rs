//! Timing for the on-disk pipeline cache (D414), run by hand in a fresh process and not part of any test suite:
//!
//! `GUST_PCACHE_TIMING_DIR=<dir>` sets the cache directory (unset: no cache), `GUST_PCACHE_TIMING_N` the number of
//! pipeline builds (default 200), `GUST_PCACHE_TIMING_SAVE=1` saves the cache at the end. It prints the device open time
//! and the build time separately. Each round clears the in-process cache and builds the one precompiled kernel again
//! (the vector-add fixture of `tests/precompiled.rs`), so the pipeline creation goes through wgpu and the driver every
//! time. It is one kernel, not many distinct ones.
#![allow(clippy::disallowed_methods)]

use std::time::Instant;

use gust::{Artifact, Format, KernelDescriptor, gpu_module};
use gust_wgpu::{DeviceOptions, FeaturesPolicy, HeadlessDevice, LimitsPolicy, wgpu};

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
    include_bytes!("../tests/fixtures/precompiled/52e85c5f03f72272.wgsl"),
    include_str!("../tests/fixtures/precompiled/52e85c5f03f72272.wgsl.reflection.json"),
);
const PRE: KernelDescriptor = vector_add::add::DESCRIPTOR.with_artifacts(&[ARTIFACT]);

fn main() -> Result<(), gust_wgpu::Error> {
    let rounds: u32 = std::env::var("GUST_PCACHE_TIMING_N").map_or(200, |n| n.parse().unwrap());
    let mut options = DeviceOptions::default()
        .with_backends(wgpu::Backends::VULKAN)
        .with_limits(LimitsPolicy::Default)
        .with_features(FeaturesPolicy::Default);
    if let Some(dir) = std::env::var_os("GUST_PCACHE_TIMING_DIR") {
        options = options.with_pipeline_cache_dir(dir);
    }
    let opened = Instant::now();
    let device = HeadlessDevice::with_options(options)?;
    let open_s = opened.elapsed().as_secs_f64();
    let built = Instant::now();
    for _ in 0..rounds {
        device.clear_pipeline_cache();
        device.precompile(&[&PRE])?;
    }
    let stats = device.pipeline_disk_cache_stats();
    println!(
        "OPEN_S={open_s:.6} BUILD_S={:.6} ROUNDS={rounds} STATE={:?} KNOWN={} NEW={}",
        built.elapsed().as_secs_f64(),
        stats.state,
        stats.known,
        stats.new
    );
    if std::env::var_os("GUST_PCACHE_TIMING_SAVE").is_some() {
        device.save_pipeline_cache()?;
    }
    Ok(())
}
