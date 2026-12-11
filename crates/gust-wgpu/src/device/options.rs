//! Device options and the policies that shape them: which adapter, which limits and features, whether the runtime
//! checks stay on, and the rules that turn them into a device request.

use gust::capability::Capability;
use std::path::PathBuf;

#[cfg(doc)]
use super::{default_device, set_default_options};
use crate::Error;
#[cfg(doc)]
use crate::{HeadlessDevice, PipelineDiskCacheState};

/// Which adapter [`HeadlessDevice::new_async_with`] opens.
///
/// The default is the high-performance adapter; `NameContains` picks by name, ignoring letter case:
///
/// ```
/// use gust_wgpu::{AdapterChoice, DeviceOptions};
///
/// assert_eq!(AdapterChoice::default(), AdapterChoice::HighPerformance);
/// let options =
///     DeviceOptions::default().with_adapter(AdapterChoice::NameContains("nvidia".to_owned()));
/// assert_eq!(options.adapter, AdapterChoice::NameContains("nvidia".to_owned()));
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum AdapterChoice {
    /// wgpu's high-performance preference (a discrete GPU when there is one). The default.
    #[default]
    HighPerformance,
    /// wgpu's low-power preference (an integrated GPU when there is one).
    LowPower,
    /// The `n`th adapter of [`HeadlessDevice::enumerate_async`] for the same backends.
    Index(usize),
    /// The first adapter whose name contains this text, ignoring letter case.
    NameContains(String),
}

/// Which limits [`HeadlessDevice::new_async_with`] asks the adapter for.
///
/// `LimitsPolicy::default()` is [`Default`](Self::Default), wgpu's portable limits. It is not what
/// `DeviceOptions::default().limits` holds: on native that is [`Adapter`](Self::Adapter), so the process's
/// [`default_device`] allows storage bindings up to the adapter's size (2 GiB on the adapters measured in S7.6),
/// where the browser allows 128 MiB. A program that must behave the same on both sets
/// [`Default`](Self::Default) through [`set_default_options`].
///
/// ```
/// use gust_wgpu::{DeviceOptions, HeadlessDevice, LimitsPolicy};
///
/// assert_eq!(LimitsPolicy::default(), LimitsPolicy::Default);
/// let options = DeviceOptions::default().with_limits(LimitsPolicy::Default);
/// assert_eq!(options.limits, LimitsPolicy::Default);
/// let device = HeadlessDevice::with_options(options)?;
/// // `Default` asks for wgpu's default storage binding size, 128 MiB.
/// assert_eq!(device.limits().max_storage_buffer_binding_size, 128 << 20);
/// # Ok::<(), gust_wgpu::Error>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum LimitsPolicy {
    /// wgpu's default limits (what
    #[cfg_attr(not(target_arch = "wasm32"), doc = "[`HeadlessDevice::new`]")]
    #[cfg_attr(target_arch = "wasm32", doc = "`HeadlessDevice::new`")]
    /// requests): 256 MiB buffers, 128 MiB storage bindings,
    /// 65 535 workgroups per dimension. Portable; the browser always uses it.
    #[default]
    Default,
    /// The adapter's own `max_buffer_size`, `max_storage_buffer_binding_size` and
    /// `max_compute_workgroups_per_dimension`, every other limit at wgpu's default. [`HeadlessDevice::limits`]
    /// reports what was granted, and `with_limits` can still lower them.
    Adapter,
}

impl LimitsPolicy {
    /// The limits to put in the device descriptor for `adapter`.
    pub(crate) fn required_limits(self, adapter: &wgpu::Adapter) -> wgpu::Limits {
        let mut limits = wgpu::Limits::default();
        if self == Self::Adapter {
            let available = adapter.limits();
            limits.max_buffer_size = available.max_buffer_size;
            limits.max_storage_buffer_binding_size = available.max_storage_buffer_binding_size;
            limits.max_compute_workgroups_per_dimension =
                available.max_compute_workgroups_per_dimension;
        }
        limits
    }
}

/// Which optional device features [`HeadlessDevice::new_async_with`] asks the adapter for (slice mx.t2).
///
/// The only feature GUST asks for is `float32-filterable`, which a linear filter of a 32-bit float texture needs
/// (decision D64). A device that did not enable it still runs every texture kernel, with `Nearest` samplers and
/// `load`; binding a `Linear` sampler over a 32-bit float texture there is `Error::TextureFilter` (a 16-bit float
/// texture filters on every device). [`HeadlessDevice::float32_filterable`] reports
/// what the opened device actually has.
///
/// Like [`LimitsPolicy`] (decision D90), the policy is a field of [`DeviceOptions`]:
/// `DeviceOptions::default().features`
/// is [`Adapter`](Self::Adapter) on native and [`Default`](Self::Default) in the browser, so [`default_device`] and
/// `with_options(DeviceOptions::default())` open the same device, and [`set_default_options`] governs the feature
/// of [`default_device`].
#[cfg_attr(not(target_arch = "wasm32"), doc = "[`HeadlessDevice::new`]")]
#[cfg_attr(target_arch = "wasm32", doc = "`HeadlessDevice::new`")]
/// and [`new_async`](HeadlessDevice::new_async) use
/// [`Default`](Self::Default), as they use wgpu's default limits.
///
/// The enum is `#[non_exhaustive]`: a later release may add a policy, so a `match` outside this crate needs a wildcard
/// arm.
///
/// With [`Default`](Self::Default) the device enables no optional feature, so `float32-filterable` is off:
///
/// ```
/// use gust_wgpu::{DeviceOptions, FeaturesPolicy, HeadlessDevice};
///
/// assert_eq!(FeaturesPolicy::default(), FeaturesPolicy::Default);
/// let options = DeviceOptions::default().with_features(FeaturesPolicy::Default);
/// let device = HeadlessDevice::with_options(options)?;
/// assert!(!device.float32_filterable());
/// # Ok::<(), gust_wgpu::Error>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum FeaturesPolicy {
    /// No optional feature: wgpu's default features, what the browser always has.
    #[default]
    Default,
    /// `float32-filterable` when the adapter offers it (measured on both adapters of this project, X-S1), nothing
    /// else. An adapter without it opens as under [`Default`](Self::Default); the device never fails to open for
    /// want of it.
    Adapter,
}

impl FeaturesPolicy {
    /// The features to put in the device descriptor for `adapter`.
    pub(crate) fn required_features(self, adapter: &wgpu::Adapter) -> wgpu::Features {
        match self {
            Self::Default => wgpu::Features::empty(),
            Self::Adapter => adapter.features() & wgpu::Features::FLOAT32_FILTERABLE,
        }
    }
}

/// Whether wgpu's runtime checks stay on in the shader modules of a device (m14.pftrust1).
///
/// Every kernel of a device is built through naga with wgpu's runtime checks: bounds checks on buffer accesses, a bound
/// on every loop, and guards on integer division and remainder. That is [`Checked`](Self::Checked), the default, and
/// the only value a safe program can reach. [`Unchecked`](Self::Unchecked) builds the WGSL route's modules with those
/// checks off, which `unsafe` code asks for through [`DeviceOptions::unchecked_kernels`]; read its `# Safety` section
/// before using it. [`HeadlessDevice::shader_checks`] reports what an open device has.
///
/// The setting belongs to the device, not to a kernel, so the pipeline cache needs no extra key. It applies to the WGSL
/// route only: a SPIR-V passthrough module (the `spirv-route` feature) has no wgpu checks in either case. A device
/// adopted with [`HeadlessDevice::adopt`] is always `Checked`. On `wasm32` the setting is accepted and ignored: the
/// browser validates and bounds-checks every shader itself.
///
/// The enum is `#[non_exhaustive]`, so a `match` outside this crate needs a wildcard arm.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum ShaderChecks {
    /// wgpu's runtime checks are on for every kernel of the device.
    #[default]
    Checked,
    /// wgpu's runtime checks are off for every kernel of the device. Set only by the `unsafe`
    /// [`DeviceOptions::unchecked_kernels`].
    Unchecked,
}

impl ShaderChecks {
    /// The wgpu runtime checks a shader module of a device with this setting is built with: all on for
    /// [`Checked`](Self::Checked), all off for [`Unchecked`](Self::Unchecked). The one place the setting is turned into
    /// wgpu's.
    pub(crate) fn runtime_checks(self) -> wgpu::ShaderRuntimeChecks {
        match self {
            Self::Checked => wgpu::ShaderRuntimeChecks::checked(),
            Self::Unchecked => wgpu::ShaderRuntimeChecks::unchecked(),
        }
    }
}

/// How to open a device: the backends, the adapter, the limits and the optional features. Explicit and overridable;
/// there is no workload policy in it.
///
/// `DeviceOptions::default()` is what [`default_device`] opens: Vulkan (the browser's WebGPU on `wasm32`), the
/// high-performance adapter, and on native the adapter's own limits ([`LimitsPolicy::Adapter`], S7.6 outcome A) and
/// optional features ([`FeaturesPolicy::Adapter`], slice mx.t2). It
/// differs from
#[cfg_attr(not(target_arch = "wasm32"), doc = "[`HeadlessDevice::new`],")]
#[cfg_attr(target_arch = "wasm32", doc = "`HeadlessDevice::new`,")]
/// which keeps requesting wgpu's default limits, and from
/// `LimitsPolicy::default()`, which is [`LimitsPolicy::Default`]: native `default_device()` allows storage bindings
/// of the adapter's size (2 GiB measured), the browser's only 128 MiB.
///
/// The struct is `#[non_exhaustive]`, so a later release can add an option without breaking a caller: build one from
/// [`DeviceOptions::default()`](Default::default) and the `with_*` methods, which set one field each
/// (`DeviceOptions::default().with_adapter(AdapterChoice::LowPower)`). The fields stay public to read and to assign
/// on a value you already hold, except the shader checks, which only the `unsafe`
/// [`unchecked_kernels`](Self::unchecked_kernels) sets.
///
/// ```
/// use gust_wgpu::{AdapterChoice, DeviceOptions, FeaturesPolicy, HeadlessDevice, LimitsPolicy};
///
/// let options = DeviceOptions::default()
///     .with_adapter(AdapterChoice::HighPerformance)
///     .with_limits(LimitsPolicy::Default)
///     .with_features(FeaturesPolicy::Default);
/// assert_eq!(options.adapter, AdapterChoice::HighPerformance);
///
/// // A field of a value you hold can be assigned too.
/// let mut again = options.clone();
/// again.adapter = AdapterChoice::Index(0);
/// assert_ne!(again, options);
///
/// let device = HeadlessDevice::with_options(options)?;
/// assert!(!device.adapter_info().name.is_empty());
/// # Ok::<(), gust_wgpu::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct DeviceOptions {
    /// The wgpu backends to search for an adapter.
    pub backends: wgpu::Backends,
    /// Which adapter to open among those the backends offer.
    pub adapter: AdapterChoice,
    /// Which limits to request from the adapter.
    pub limits: LimitsPolicy,
    /// Which optional features to request from the adapter.
    pub features: FeaturesPolicy,
    /// The capabilities (M8, D23) the device is opened with; a kernel's `requires` must be a subset. By default the set
    /// this build was compiled for, [`gust::capability::enabled`] (what `GUST_PROFILE=dev+subgroups` named): empty
    /// unless the profile named a capability, so a `+subgroups` binary, which holds no portable body, can run its
    /// kernels on a device it opens by default. `with_capabilities(&[])` opens a device without.
    /// A capability the adapter does not offer is [`Error::MissingCapability`] at open, and no device exists: it is
    /// never dropped silently (D142), and in a browser (`wasm32`) any non-empty set is refused the same way. The set is
    /// separate from [`features`](Self::features), which holds the optional features GUST asks for on its own.
    pub capabilities: &'static [Capability],
    /// Whether the device allocates its buffers so that a debugging capture can copy them (default `false`). A
    /// read-only storage buffer is created without `COPY_SRC`, so it cannot be read back; with this option it gets
    /// `COPY_SRC`, and a call that binds one can be captured (the generated `capture` of a kernel, which copies a
    /// call's inputs for replay on the CPU twin). Read-write buffers, `GpuVec`s, pool buffers, indirect buffers and
    /// uniforms are readable either way. It costs nothing at run time beyond the extra usage flag, but it asks the
    /// driver for a buffer a read-only binding does not need, so it is off unless you are debugging. It applies to
    /// buffers created after the device is opened, on a device GUST opens (a device adopted with
    /// [`HeadlessDevice::adopt`] has it off).
    pub capture: bool,
    /// Whether wgpu's runtime checks stay on in the device's shader modules. Private: it is set only by the `unsafe`
    /// [`unchecked_kernels`](Self::unchecked_kernels) and read with [`shader_checks`](Self::shader_checks).
    shader_checks: ShaderChecks,
    /// The number of storage buffers per shader stage the device is opened with, or `None` (the default) for wgpu's 8.
    /// Set it with [`with_storage_buffers`](Self::with_storage_buffers); the number is yours to state, valid under
    /// either [`LimitsPolicy`].
    pub storage_buffers: Option<u32>,
    /// The directory of the on-disk pipeline cache (D414, provisional), or `None` (the default): off, and the device is
    /// exactly what it was without the option. Set it with [`with_pipeline_cache_dir`](Self::with_pipeline_cache_dir).
    pub pipeline_cache_dir: Option<PathBuf>,
}

impl Default for DeviceOptions {
    /// Vulkan (WebGPU on `wasm32`), the high-performance adapter and, on native, the adapter's own `max_buffer_size`,
    /// storage binding size and workgroups per dimension ([`LimitsPolicy::Adapter`]) and `float32-filterable` when
    /// offered ([`FeaturesPolicy::Adapter`]); this is what [`default_device`] opens. The capabilities are the build's
    /// own ([`gust::capability::enabled`]): none unless `GUST_PROFILE` named one.
    #[cfg_attr(not(target_arch = "wasm32"), doc = "[`HeadlessDevice::new`]")]
    #[cfg_attr(target_arch = "wasm32", doc = "`HeadlessDevice::new`")]
    /// differs in the limits and features only: it requests wgpu's default limits and no optional features, so its
    /// buffer sizes and workgroup counts are the portable ones, and the same capabilities. `HeadlessDevice::new` does
    /// not exist on `wasm32`; there these options ask for the default limits and no optional features.
    fn default() -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        let (backends, limits, features) = (
            wgpu::Backends::VULKAN,
            LimitsPolicy::Adapter,
            FeaturesPolicy::Adapter,
        );
        #[cfg(target_arch = "wasm32")]
        let (backends, limits, features) = (
            wgpu::Backends::BROWSER_WEBGPU,
            LimitsPolicy::Default,
            FeaturesPolicy::Default,
        );
        Self {
            backends,
            adapter: AdapterChoice::HighPerformance,
            limits,
            features,
            capabilities: gust::capability::enabled(),
            capture: false,
            shader_checks: ShaderChecks::Checked,
            storage_buffers: None,
            pipeline_cache_dir: None,
        }
    }
}

/// The `max_storage_buffers_per_shader_stage` to request for `requested` (the option
/// [`DeviceOptions::with_storage_buffers`]), given the adapter's own value `available` and its name `adapter`; `None`
/// leaves wgpu's default.
///
/// The same rule on every target, a browser included: a number below 8 is refused by name (`with_limits` is the tool
/// that lowers), and an adapter that offers fewer than `n` is [`Error::DeviceLimit`]: the device is never opened with
/// less than the developer stated.
pub(crate) fn required_storage_buffers(
    requested: Option<u32>,
    available: u32,
    adapter: &str,
) -> Result<Option<u32>, Error> {
    let Some(n) = requested else {
        return Ok(None);
    };
    if n < 8 {
        return Err(Error::RequestDevice(format!(
            "`with_storage_buffers({n})` must be at least 8; `HeadlessDevice::with_limits` lowers the limits of an open device"
        )));
    }
    if n > available {
        // A browser gives wgpu no adapter name; the text says so instead of naming an empty string.
        let adapter = if adapter.is_empty() {
            "browser adapter"
        } else {
            adapter
        };
        return Err(Error::DeviceLimit {
            // `DeviceLimit` names the operation in `kernel` for a limit met outside a launch.
            kernel: format!("device open ({adapter}, with_storage_buffers({n}))"),
            limit: "max_storage_buffers_per_shader_stage",
            requested: u64::from(n),
            maximum: u64::from(available),
        });
    }
    Ok(Some(n))
}

impl DeviceOptions {
    /// These options with the wgpu backends to search for an adapter replaced by `backends`.
    #[must_use]
    pub fn with_backends(mut self, backends: wgpu::Backends) -> Self {
        self.backends = backends;
        self
    }

    /// These options with the adapter choice replaced by `adapter`.
    #[must_use]
    pub fn with_adapter(mut self, adapter: AdapterChoice) -> Self {
        self.adapter = adapter;
        self
    }

    /// These options with the limits policy replaced by `limits`. Not [`HeadlessDevice::with_limits`], which lowers
    /// the limits of a device that is already open.
    #[must_use]
    pub fn with_limits(mut self, limits: LimitsPolicy) -> Self {
        self.limits = limits;
        self
    }

    /// These options with the optional-features policy replaced by `features`.
    #[must_use]
    pub fn with_features(mut self, features: FeaturesPolicy) -> Self {
        self.features = features;
        self
    }

    /// These options with the capability set replaced by `capabilities`: the device is opened with exactly these, and
    /// opening it fails with [`Error::MissingCapability`] when the adapter lacks one. A kernel whose `requires` names a
    /// capability runs only on a device opened with it.
    #[must_use]
    pub fn with_capabilities(mut self, capabilities: &'static [Capability]) -> Self {
        self.capabilities = capabilities;
        self
    }

    /// These options with the storage buffers per shader stage set to `n` (decision D84, amended by m14.lim): the
    /// device request carries `max_storage_buffers_per_shader_stage = n`, so a kernel that binds up to `n` storage
    /// buffers in one stage launches on it. Off by default: without it every device opens with wgpu's 8, whatever the
    /// [`LimitsPolicy`], and the portable floor of a `limits = "portable"` crate stays 8.
    ///
    /// The number is the developer's, not the adapter's own value, so a kernel validated here says in the source what
    /// it needs. An adapter that offers fewer than `n` is [`Error::DeviceLimit`] at open, and no device exists; `n`
    /// below 8 is refused by name ([`Error::RequestDevice`]: [`HeadlessDevice::with_limits`] lowers). A browser page
    /// asks for `n` the same way and gets it where its adapter offers it (measured: 16 on Chrome 158 for the two
    /// adapters of the test machine; other browsers are unmeasured); a browser device opened without the option still
    /// has 8. [`device_request`](Self::device_request) carries `n`, so a renderer that opens the device itself gets
    /// it, and [`HeadlessDevice::adopt`] still never raises a limit: a kernel over an adopted device's limit is
    /// [`Error::DeviceLimit`] at launch. [`HeadlessDevice::with_limits`] can lower the limit below `n` and cannot
    /// raise it above.
    ///
    /// The kernel is no longer portable: it does not run on a default device, and a page must open its device with
    /// the option too.
    ///
    /// ```no_run
    /// use gust_wgpu::{DeviceOptions, HeadlessDevice};
    ///
    /// let device = HeadlessDevice::with_options(DeviceOptions::default().with_storage_buffers(16))?;
    /// assert_eq!(device.limits().max_storage_buffers_per_shader_stage, 16);
    /// # Ok::<(), gust_wgpu::Error>(())
    /// ```
    #[must_use]
    pub fn with_storage_buffers(mut self, n: u32) -> Self {
        self.storage_buffers = Some(n);
        self
    }

    /// These options with the on-disk pipeline cache directory set to `dir` (D414, provisional). The device then asks
    /// for wgpu's `PIPELINE_CACHE` feature where the adapter offers it and reads `<dir>/<cache key>.gustpc` once at
    /// open ([`HeadlessDevice::pipeline_disk_cache_stats`] says what became of it). Nothing is written until
    /// [`HeadlessDevice::save_pipeline_cache`] is called: a warm-up process saves and the others only read; shard the
    /// files by directory (a save also removes its own key's temp files over one hour old, D416). Only kernels built
    /// from a verified precompiled artifact with the `grid` shape use the cache; run-time-compiled kernels and `pixel`
    /// kernels do not. A device adopted with [`HeadlessDevice::adopt`] has it off; [`HeadlessDevice::adopt_with_options`] (D415) opens it there. wgpu has a cache key on Vulkan
    /// only, so on other backends and in a browser the state is [`PipelineDiskCacheState::Unsupported`].
    ///
    /// A file for another driver, a corrupt file and a truncated file are ignored (the cache starts empty) and the open
    /// never fails because of them. The directory is trusted input: wgpu's blob goes to the driver as it is, so
    /// anyone who can write the directory can feed the driver bytes. The cache changes no result; the driver does not
    /// report whether it used an entry.
    #[must_use]
    pub fn with_pipeline_cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.pipeline_cache_dir = Some(dir.into());
        self
    }

    /// These options with capture-capable allocation switched to `capture`: see [`capture`](Self::capture).
    ///
    /// ```
    /// use gust_wgpu::DeviceOptions;
    ///
    /// assert!(!DeviceOptions::default().capture);
    /// assert!(DeviceOptions::default().with_capture(true).capture);
    /// ```
    #[must_use]
    pub fn with_capture(mut self, capture: bool) -> Self {
        self.capture = capture;
        self
    }

    /// These options with wgpu's runtime shader checks turned off for every kernel of the device (see
    /// [`ShaderChecks::Unchecked`]). The default is [`ShaderChecks::Checked`]; there is no safe way to ask for this.
    ///
    /// The device applies it to the WGSL route, to kernels compiled at run time and to precompiled WGSL artifacts
    /// alike. A device adopted with [`HeadlessDevice::adopt`] does not take options, so it stays checked. On `wasm32`
    /// the option is accepted and ignored: the browser checks every shader itself. The SPIR-V route is not affected: its
    /// modules have no wgpu checks either way, and a build with the `spirv-route` feature still emits its own guards
    /// into the kernels, which this option neither adds nor removes.
    ///
    /// The setting covers every kernel the device builds, GUST's own library kernels included. Options passed to
    /// [`set_default_options`], or to any other device-wide default, make the process default device unchecked: every
    /// call that names no device, every `gust-algo` operation and every batch stage then runs unchecked, including
    /// those that index with values read from data. The promise in `# Safety` covers all of them.
    ///
    /// Measured on loop-heavy kernels on the RTX 5090 only; there was no gain on the Radeon 890M.
    ///
    /// # Safety
    ///
    /// With unchecked kernels wgpu's runtime checks are off for every kernel of this device. An out-of-range index, and
    /// a loop that does not end, are undefined behaviour on the GPU: other buffers of the device may be read or
    /// written, and the device may hang or be lost. GUST does not add its own guards on this route. The CPU twin is
    /// unchanged and remains the reference; run a kernel checked first.
    ///
    /// Integer division and remainder lose wgpu's guards too (`int_div_checks`): a zero divisor, and for a signed type
    /// `MIN / -1`, are undefined behaviour instead of the results the checked device gives. The caller must ensure that
    /// every divisor of every kernel is non-zero and that no signed division overflows.
    #[must_use]
    pub unsafe fn unchecked_kernels(mut self) -> Self {
        self.shader_checks = ShaderChecks::Unchecked;
        self
    }

    /// Whether the device these options open keeps wgpu's runtime shader checks on: [`ShaderChecks::Checked`] unless
    /// [`unchecked_kernels`](Self::unchecked_kernels) was called.
    pub fn shader_checks(&self) -> ShaderChecks {
        self.shader_checks
    }
}

/// The wgpu features a capability needs.
pub(crate) fn capability_features(capability: Capability) -> wgpu::Features {
    match capability {
        Capability::Subgroups => wgpu::Features::SUBGROUP,
        // `Capability` is `#[non_exhaustive]`: a capability this backend does not know has no feature to ask for, and
        // the empty set is "not offered" (see `required_capability_features`).
        _ => wgpu::Features::empty(),
    }
}

/// The features to add to the device descriptor for the requested `capabilities`, or the first capability that the
/// adapter (offering `available`) does not provide, as [`Error::MissingCapability`] naming `adapter`. A capability this
/// backend has no feature for is refused too: a request is never dropped silently.
///
/// `web` is true on `wasm32`: wgpu 30.0.1's WebGPU backend maps no subgroup feature (spike m8.u0), so no capability can
/// be requested in a browser and every non-empty set is refused, whatever `available` says, with the same typed error
/// and no warning (ruling 5, D142). An empty set opens there as everywhere.
pub(crate) fn required_capability_features(
    capabilities: &[Capability],
    available: wgpu::Features,
    adapter: &str,
    web: bool,
) -> Result<wgpu::Features, Error> {
    let mut required = wgpu::Features::empty();
    for &capability in capabilities {
        let feature = capability_features(capability);
        if web || feature.is_empty() || !available.contains(feature) {
            return Err(Error::MissingCapability {
                capability,
                adapter: adapter.to_owned(),
                kernel: None,
            });
        }
        required |= feature;
    }
    Ok(required)
}

/// The subgroup size range as wgpu reports it for the adapter (a fixed 4..64 on Metal), or `None` when the adapter does
/// not offer subgroup operations. The range is what the adapter can use, not what one dispatch gets: the lane count a
/// shader sees can differ between dispatches of one device (spike S3: an AMD 890M on DX12 reported 32 in one kernel and
/// 64 in the others).
pub(crate) fn adapter_subgroup_sizes(
    features: wgpu::Features,
    info: &wgpu::AdapterInfo,
) -> Option<(u32, u32)> {
    features
        .contains(wgpu::Features::SUBGROUP)
        .then_some((info.subgroup_min_size, info.subgroup_max_size))
}
