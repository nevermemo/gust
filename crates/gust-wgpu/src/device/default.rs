//! The process's default device: the options it opens with, the device itself on native and in the browser, and the
//! functions that set, read and open it.

#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;

use gust::capability::Capability;

use super::{DeviceHandle, DeviceOptions};
use crate::{Error, HeadlessDevice};

#[cfg(not(target_arch = "wasm32"))]
mod native_default {
    use std::sync::{Mutex, MutexGuard, PoisonError};

    use super::{Arc, DeviceHandle, DeviceOptions, Error, HeadlessDevice};

    /// Options for the first `default_device()`; `None` means `DeviceOptions::default()`.
    static OPTIONS: Mutex<Option<DeviceOptions>> = Mutex::new(None);
    /// The one device, once opened. The lock is held while it opens, so concurrent first calls open one device.
    static DEVICE: Mutex<Option<DeviceHandle>> = Mutex::new(None);

    fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
        mutex.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(super) fn set_options(options: DeviceOptions) -> Result<(), Error> {
        let device = lock(&DEVICE);
        if device.is_some() {
            return Err(Error::DefaultDeviceOpened);
        }
        *lock(&OPTIONS) = Some(options);
        Ok(())
    }

    pub(super) fn set_device(handle: DeviceHandle) -> Result<(), Error> {
        let mut device = lock(&DEVICE);
        if device.is_some() {
            return Err(Error::DefaultDeviceOpened);
        }
        super::check_default_capabilities(&handle)?;
        *device = Some(handle);
        Ok(())
    }

    pub(super) fn get() -> Result<DeviceHandle, Error> {
        let mut device = lock(&DEVICE);
        if let Some(device) = &*device {
            return Ok(Arc::clone(device));
        }
        let options = lock(&OPTIONS).clone().unwrap_or_default();
        let opened = Arc::new(HeadlessDevice::with_options(options)?);
        *device = Some(Arc::clone(&opened));
        Ok(opened)
    }
}

#[cfg(target_arch = "wasm32")]
mod web_default {
    use std::{cell::RefCell, rc::Rc};

    use super::{DeviceHandle, DeviceOptions, Error, HeadlessDevice};

    thread_local! {
        static OPTIONS: RefCell<Option<DeviceOptions>> = const { RefCell::new(None) };
        static DEVICE: RefCell<Option<DeviceHandle>> = const { RefCell::new(None) };
    }

    pub(super) fn set_options(options: DeviceOptions) -> Result<(), Error> {
        if DEVICE.with(|device| device.borrow().is_some()) {
            return Err(Error::DefaultDeviceOpened);
        }
        OPTIONS.with(|slot| *slot.borrow_mut() = Some(options));
        Ok(())
    }

    pub(super) fn set_device(handle: DeviceHandle) -> Result<(), Error> {
        if DEVICE.with(|device| device.borrow().is_some()) {
            return Err(Error::DefaultDeviceOpened);
        }
        super::check_default_capabilities(&handle)?;
        DEVICE.with(|device| *device.borrow_mut() = Some(handle));
        Ok(())
    }

    pub(super) fn get() -> Result<DeviceHandle, Error> {
        DEVICE
            .with(|device| device.borrow().clone())
            .ok_or_else(|| {
                Error::NoAdapter(
                    "the default device is not open; await `default_device_async()` once, or call `set_default_device`, first"
                        .to_owned(),
                )
            })
    }

    pub(super) async fn get_async() -> Result<DeviceHandle, Error> {
        if let Ok(device) = get() {
            return Ok(device);
        }
        let options = OPTIONS
            .with(|slot| slot.borrow().clone())
            .unwrap_or_default();
        let opened = Rc::new(HeadlessDevice::new_async_with(options).await?);
        // A second caller may have opened one while this awaited; keep the first.
        Ok(DEVICE.with(|device| {
            Rc::clone(
                device
                    .borrow_mut()
                    .get_or_insert_with(|| Rc::clone(&opened)),
            )
        }))
    }
}

/// Set the options of the default device. They apply to the first [`default_device`] (or
/// [`default_device_async`]) of the process; after the device is open this is `Error::DefaultDeviceOpened`, and so it is
/// after [`set_default_device`]. If [`set_default_device`] follows, the options are never used.
///
/// Options made with [`DeviceOptions::unchecked_kernels`] turn wgpu's runtime checks off for the default device and so
/// for every kernel that runs on it, GUST's own library kernels and data-supplied indices included.
///
/// ```
/// use gust_wgpu::{DeviceOptions, Error, LimitsPolicy, default_device, set_default_options};
///
/// set_default_options(DeviceOptions::default().with_limits(LimitsPolicy::Default))?;
/// let device = default_device()?;
/// assert!(!device.adapter_info().name.is_empty());
/// // Once the device is open the options are fixed.
/// assert!(matches!(
///     set_default_options(DeviceOptions::default()),
///     Err(Error::DefaultDeviceOpened)
/// ));
/// # Ok::<(), Error>(())
/// ```
pub fn set_default_options(options: DeviceOptions) -> Result<(), Error> {
    #[cfg(not(target_arch = "wasm32"))]
    return native_default::set_options(options);
    #[cfg(target_arch = "wasm32")]
    return web_default::set_options(options);
}

/// The first capability of `required` that `held` lacks, as the refusal of [`set_default_device`] naming `adapter`.
fn missing_default_capability(
    held: &[Capability],
    required: &[Capability],
    adapter: &str,
) -> Result<(), Error> {
    match required
        .iter()
        .find(|capability| !held.contains(capability))
    {
        None => Ok(()),
        Some(&capability) => Err(Error::DefaultDeviceCapability {
            capability,
            adapter: adapter.to_owned(),
        }),
    }
}

/// Refuse a default device that lacks a capability this build was compiled for.
fn check_default_capabilities(device: &HeadlessDevice) -> Result<(), Error> {
    missing_default_capability(
        device.capabilities(),
        gust::capability::enabled(),
        &device.adapter_info().name,
    )
}

/// Make `device` the process's default device, the one `default_device()` returns and the element-wise map calls,
/// `par_for!` and `GpuVec::from_slice` run on, instead of opening a second device beside the one your renderer
/// shares with GUST (see [`HeadlessDevice::adopt`]).
///
/// | Case | Result |
/// | --- | --- |
/// | a default device exists (opened or set) | `Error::DefaultDeviceOpened` |
/// | [`set_default_options`], then this | accepted; the options are never used |
/// | this, then [`set_default_options`] | `Error::DefaultDeviceOpened` |
/// | the device lacks a capability of [`gust::capability::enabled`] | `Error::DefaultDeviceCapability` |
///
/// A `+subgroups` build therefore needs a device adopted with `gust::capability::enabled()`: a device adopted with
/// `&[]` is refused here, because the calls that take no device cannot name another one. On `wasm32`, when a
/// [`default_device_async`] open is in flight, whichever lands first is kept: a set that lands first wins and the
/// opened device is dropped, a set that lands second is `Error::DefaultDeviceOpened`.
///
/// ```no_run
/// use gust_wgpu::{DeviceHandle, Error, HeadlessDevice, default_device, set_default_device};
///
/// # fn share(device: HeadlessDevice) -> Result<(), Error> {
/// let handle = DeviceHandle::new(device);
/// set_default_device(DeviceHandle::clone(&handle))?;
/// assert_eq!(default_device()?.id(), handle.id());
/// # Ok(())
/// # }
/// ```
pub fn set_default_device(device: DeviceHandle) -> Result<(), Error> {
    #[cfg(not(target_arch = "wasm32"))]
    return native_default::set_device(device);
    #[cfg(target_arch = "wasm32")]
    return web_default::set_device(device);
}

/// The process's default device, opened on the first call from the options of [`set_default_options`] (or
/// `DeviceOptions::default()`), and the same device after that. Native only opens it here, blocking the calling
/// thread; a failure to open (no adapter) is returned and not remembered, so a later call tries again.
///
/// Its limits are those of `DeviceOptions::default()`, which on native are the adapter's own, not the portable ones of
#[cfg_attr(not(target_arch = "wasm32"), doc = "[`HeadlessDevice::new`];")]
#[cfg_attr(target_arch = "wasm32", doc = "`HeadlessDevice::new`;")]
/// [`set_default_options`] changes them before the first call.
///
/// On `wasm32` nothing may block: this returns the device [`default_device_async`] already opened, or
/// `Error::NoAdapter` before that.
///
/// ```
/// use gust_wgpu::default_device;
///
/// let first = default_device()?;
/// let second = default_device()?;
/// assert_eq!(first.id(), second.id());
/// # Ok::<(), gust_wgpu::Error>(())
/// ```
pub fn default_device() -> Result<DeviceHandle, Error> {
    #[cfg(not(target_arch = "wasm32"))]
    return native_default::get();
    #[cfg(target_arch = "wasm32")]
    return web_default::get();
}

/// [`default_device`] for the browser, where opening the device is asynchronous. On native it opens the device on
/// the calling thread and returns at once (the adapter retry may sleep it, as `HeadlessDevice::new_async` does).
///
/// ```
/// use std::{future::Future, pin::pin, task::{Context, Poll, Waker}};
/// use gust_wgpu::{default_device, default_device_async};
///
/// // A minimal executor: on native this future is ready on its first poll.
/// let mut context = Context::from_waker(Waker::noop());
/// let mut future = pin!(default_device_async());
/// let Poll::Ready(opened) = future.as_mut().poll(&mut context) else {
///     panic!("the default device opens without waiting on native");
/// };
/// let opened = opened?;
/// assert_eq!(opened.id(), default_device()?.id());
/// # Ok::<(), gust_wgpu::Error>(())
/// ```
pub async fn default_device_async() -> Result<DeviceHandle, Error> {
    #[cfg(not(target_arch = "wasm32"))]
    return native_default::get();
    #[cfg(target_arch = "wasm32")]
    return web_default::get_async().await;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The refusal of `set_default_device` on fake capability lists: it needs no adapter, so it runs everywhere.
    #[test]
    fn a_default_device_must_hold_every_capability_the_build_requires() {
        let adapter = "Fake Adapter";
        // Nothing required: any device is accepted, with or without capabilities.
        assert!(missing_default_capability(&[], &[], adapter).is_ok());
        assert!(missing_default_capability(&[Capability::Subgroups], &[], adapter).is_ok());
        // The device holds what the build requires.
        assert!(
            missing_default_capability(&[Capability::Subgroups], &[Capability::Subgroups], adapter)
                .is_ok()
        );
        // A device adopted with `&[]` under a `+subgroups` build is refused, naming the capability and the adapter.
        let error = missing_default_capability(&[], &[Capability::Subgroups], adapter)
            .expect_err("a device without the capability");
        match &error {
            Error::DefaultDeviceCapability {
                capability,
                adapter: name,
            } => {
                assert_eq!(*capability, Capability::Subgroups);
                assert_eq!(name, adapter);
            }
            other => panic!("expected DefaultDeviceCapability, got {other:?}"),
        }
        assert_eq!(
            error.to_string(),
            "the device given to `set_default_device` (adapter `Fake Adapter`) was not opened or adopted with the `subgroups` capability this build was compiled for; pass `gust::capability::enabled()`"
        );
    }
}
