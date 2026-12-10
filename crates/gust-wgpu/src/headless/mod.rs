use crate::BufferPool;
use crate::ShaderChecks;
use crate::TexturePool;
mod accessors;
mod adapter;
mod adopt;
mod lost;
mod open;

pub(crate) use adapter::*;
pub use adopt::DeviceRequest;
pub use lost::DeviceLostInfo;
pub(crate) use lost::LostSlot;

use crate::LazyTimestampProfiler;
#[cfg(all(feature = "spirv-route", not(target_arch = "wasm32")))]
use crate::RouteEvent;
use crate::cache::PipelineCache;
use crate::disk_cache::DiskCache;
use gust::capability::Capability;
use std::sync::Mutex;
use std::sync::atomic::AtomicU64;

pub(crate) static NEXT_DEVICE_ID: AtomicU64 = AtomicU64::new(1);

/// A logical device selected without creating a window or presentation surface. GUST itself never touches a window,
/// hence the name; a renderer that presents can still share the device with GUST ([`HeadlessDevice::adopt`]).
///
/// Open one, create buffers on it, run a kernel and read the result back:
///
/// ```
/// use gust::gpu_module;
/// use gust_wgpu::{GpuBufferAccess, HeadlessDevice};
///
/// #[gpu_module]
/// mod double {
///     #[kernel(workgroup_size(64, 1, 1))]
///     pub fn run(id: SV_DispatchThreadID, mut out: RWStructuredBuffer<float>) {
///         let i = id.x;
///         if i < out.len() {
///             out[i] = out[i] * 2.0;
///         }
///     }
/// }
///
/// fn main() -> Result<(), gust_wgpu::Error> {
///     let device = HeadlessDevice::new()?;
///     println!("running on {}", device.adapter_info().name);
///     let out = device.create_typed_buffer("out", &[1.0f32, 2.0, 3.0], GpuBufferAccess::ReadWrite);
///     double::run::dispatch(&device, 3, &out)?;
///     assert_eq!(device.read_typed_buffer(&out)?, [2.0, 4.0, 6.0]);
///     Ok(())
/// }
/// ```
pub struct HeadlessDevice {
    pub(crate) id: u64,
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    pub(crate) adapter_info: wgpu::AdapterInfo,
    pub(crate) pipeline_cache: Mutex<PipelineCache>,
    /// The on-disk pipeline cache (D414): off unless `DeviceOptions::pipeline_cache_dir` was set at open.
    pub(crate) disk_cache: Mutex<DiskCache>,
    pub(crate) timestamp_profiler: LazyTimestampProfiler,
    /// Limits every launch check reads: the opened device's, or lower ones installed
    /// by `with_limits`.
    pub(crate) limits: wgpu::Limits,
    /// The bound of `fuse(auto);` a test installed through `with_fuse_bound`; `None` is the device's own bound.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fuse_bound: Option<u64>,
    /// Whether the adapter lets a fragment shader write a storage buffer (`DownlevelFlags::FRAGMENT_WRITABLE_STORAGE`),
    /// which every `pixel` kernel does (D120). A `pixel` call on an adapter without it is `Error::ShapeUnsupported`.
    pub(crate) fragment_storage: bool,
    /// Whether the adapter runs `dispatch_workgroups_indirect` (`DownlevelFlags::INDIRECT_EXECUTION`). A counted stage
    /// on an adapter without it takes the bounded launch (`effective_launch`).
    pub(crate) indirect_execution: bool,
    /// The capabilities the device was opened with (`DeviceOptions::capabilities`); a kernel's `requires` must be a
    /// subset (`check_kernel_capabilities`).
    pub(crate) capabilities: &'static [Capability],
    /// The subgroup size range wgpu reports for the adapter, when it offers subgroup operations
    /// (`HeadlessDevice::subgroup_sizes`).
    pub(crate) subgroup_sizes: Option<(u32, u32)>,
    /// Whether persistent buffers are created capture-capable (`DeviceOptions::capture`): read-only storage buffers
    /// get `COPY_SRC` too.
    pub(crate) capture: bool,
    /// Whether the WGSL shader modules are built with wgpu's runtime checks (`DeviceOptions::unchecked_kernels`); a
    /// device that was adopted is always checked. Read once, by `HeadlessDevice::wgsl_module`.
    pub(crate) shader_checks: ShaderChecks,
    /// The runtime checks the last WGSL module of this device was built with (test builds only): what the unit test of
    /// the module call reads.
    #[cfg(test)]
    pub(crate) last_module_checks: Mutex<Option<wgpu::ShaderRuntimeChecks>>,
    /// How many whole-launch batch bind groups `prepare_dispatches` has made on this device (test builds only; the
    /// groups of a split launch's pieces, made by `prepare_split`, are not counted): what the unit test of a prepared
    /// batch reads to show that recording it again makes none.
    #[cfg(test)]
    pub(crate) bind_groups_made: AtomicU64,
    /// Recycles the allocations of [`GpuVec`] and other pooled buffers.
    pub(crate) pool: BufferPool,
    /// Recycles the allocations of [`OwnedTexture2d`](crate::OwnedTexture2d): a pool of its own, keyed by the whole
    /// texture description, that shares no state with [`pool`](Self::pool).
    pub(crate) textures: TexturePool,
    /// How many queue submissions GUST itself has made on this device (`HeadlessDevice::gust_submissions`). Only
    /// `HeadlessDevice::submit_counted` adds to it, and every `queue.submit` of this crate goes through that.
    pub(crate) submissions: AtomicU64,
    /// What the `GUST_DEBUG=1` dispatches of this device reported, oldest first
    /// (`HeadlessDevice::take_debug_launches`), and how many debug batches it has run.
    pub(crate) debug: crate::debug::DebugState,
    /// The loss of the device, once known (`HeadlessDevice::lost`): written by the device-lost callback GUST installs
    /// on a device it opens, or by `note_device_lost` on an adopted one.
    pub(crate) lost: LostSlot,
    /// The route each kernel's pipeline was built from, in build order (`HeadlessDevice::route_events`).
    #[cfg(all(feature = "spirv-route", not(target_arch = "wasm32")))]
    pub(crate) route_events: Mutex<Vec<RouteEvent>>,
}

impl std::fmt::Debug for HeadlessDevice {
    /// The device's id, the adapter's name and backend, and the capabilities; never the raw wgpu handles.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HeadlessDevice")
            .field("id", &self.id)
            .field("adapter", &self.adapter_info.name)
            .field("backend", &self.adapter_info.backend)
            .field("capabilities", &self.capabilities)
            .finish_non_exhaustive()
    }
}
