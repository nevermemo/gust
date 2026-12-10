//! A device that was lost becomes a GUST diagnostic (m14.devlost, provisional D344): the record of the loss
//! ([`DeviceLostInfo`]), the slot that holds it, and the three public items that read or feed it
//! ([`HeadlessDevice::lost`], [`HeadlessDevice::note_device_lost`], [`Error::DeviceLost`]).

use crate::{Error, HeadlessDevice};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// Why and how a device was lost, as wgpu's device-lost callback reported it: [`HeadlessDevice::lost`] returns it, and
/// [`Error::DeviceLost`] carries the same two fields.
///
/// `#[non_exhaustive]`: a later release can add a field, so build one only through
/// [`HeadlessDevice::note_device_lost`], and read the fields.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct DeviceLostInfo {
    /// `Destroyed` when the device's `destroy` ran, `Unknown` for anything else, driver errors included.
    pub reason: wgpu::DeviceLostReason,
    /// wgpu's message; on native it is empty for `Destroyed` (in the browser the page's own text arrives).
    pub message: String,
}

impl From<DeviceLostInfo> for Error {
    fn from(info: DeviceLostInfo) -> Self {
        Self::DeviceLost {
            reason: info.reason,
            message: info.message,
        }
    }
}

/// The record of a device's loss, shared between the `HeadlessDevice`, the callback it installed on a device it opened
/// (or, on wasm32, adopted) and the jobs it hands out (they borrow it). The first loss is kept: wgpu calls the
/// callback once, and a forwarded one after it does not overwrite the reason.
#[derive(Clone, Debug, Default)]
pub(crate) struct LostSlot(Arc<SlotInner>);

#[derive(Debug, Default)]
struct SlotInner {
    /// Set after the record is written: a live device takes the checks of every call without a lock.
    recorded: AtomicBool,
    info: Mutex<Option<DeviceLostInfo>>,
}

impl LostSlot {
    /// The lock, whatever happened to a thread that held it: the slot is only ever replaced whole, so a poisoned one is
    /// still consistent, and the callback that writes it must never panic.
    fn lock(&self) -> MutexGuard<'_, Option<DeviceLostInfo>> {
        self.0.info.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn record(&self, reason: wgpu::DeviceLostReason, message: String) {
        let mut slot = self.lock();
        if slot.is_none() {
            *slot = Some(DeviceLostInfo { reason, message });
        }
        self.0.recorded.store(true, Ordering::Release);
    }

    pub(crate) fn get(&self) -> Option<DeviceLostInfo> {
        if !self.0.recorded.load(Ordering::Acquire) {
            return None;
        }
        self.lock().clone()
    }

    /// `Err(DeviceLost)` when a loss is recorded: the first check of every call that would reach wgpu. A live device
    /// answers from one atomic load.
    pub(crate) fn check(&self) -> Result<(), Error> {
        match self.get() {
            Some(info) => Err(info.into()),
            None => Ok(()),
        }
    }

    /// The error of a failed wait or poll: wgpu reports a lost device as a failed wait only, and runs the lost callback
    /// from a device poll, so one flushing poll goes first. [`Error::DeviceLost`] when the slot is then set (the
    /// device GUST opened, or one whose caller forwards its callback), else [`Error::Poll`] with wgpu's text. A
    /// concurrent poll on another thread that took the callback but has not run it yet can leave this as `Poll`.
    pub(crate) fn poll_error(&self, device: &wgpu::Device, error: &wgpu::PollError) -> Error {
        self.refine(device, error.to_string())
    }

    /// [`poll_error`](Self::poll_error) for a poll failure that is already text (an [`Error::Poll`] another layer made).
    pub(crate) fn refine(&self, device: &wgpu::Device, text: String) -> Error {
        let _ = device.poll(wgpu::PollType::Poll);
        self.get().map_or(Error::Poll(text), Error::from)
    }

    /// The error of a failed mapping future (`MappingReady`): a failed poll is [`Error::DeviceLost`] when the loss is
    /// recorded after one more poll, else [`Error::Poll`]; a failed map is [`Error::DeviceLost`] when the loss is
    /// recorded by then, else [`Error::Map`]. Under `destroy` the map itself succeeds (the poll that ran the lost
    /// callback maps the buffer) and the `get_mapped_range` after it fails, so that step goes through here too.
    /// Any other error passes through.
    pub(crate) fn refine_mapping(&self, device: &wgpu::Device, error: Error) -> Error {
        match error {
            Error::Poll(text) => self.refine(device, text),
            Error::Map(text) => self.get().map_or(Error::Map(text), Error::from),
            other => other,
        }
    }
}

impl HeadlessDevice {
    /// The loss of this device, once GUST knows of it; `None` while the device is alive or when the loss is not
    /// known to GUST yet.
    ///
    /// A device GUST opened records its loss itself: GUST installs a device-lost callback at open. On native wgpu-core
    /// runs that callback from a device poll (not inside `destroy`), so a loss that no poll has seen since it happened
    /// still reads `None` here, and a call that fails then reports [`Error::Poll`] (or a panic in wgpu: on an RTX 5090
    /// `read_typed_buffer` and a timed launch panic in `map_async` there, and so does a call GUST does not guard)
    /// instead of [`Error::DeviceLost`]. A wait that fails polls
    /// once, which records the loss; a poll on another thread that took the callback but has not run it yet can still
    /// leave that wait as `Poll`.
    ///
    /// wgpu-core keeps one device-lost callback per device and a new one replaces the old, silently. A callback you set
    /// on a device GUST opened (through [`wgpu_device`](Self::wgpu_device)) therefore replaces GUST's: forward the loss
    /// with [`note_device_lost`](Self::note_device_lost) there too, or `lost` stays `None`.
    ///
    /// A device adopted with [`adopt`](Self::adopt) installs no callback on native (it would replace yours): `lost`
    /// stays `None` until you forward the loss with [`note_device_lost`](Self::note_device_lost). Without it, a lost
    /// adopted device keeps today's [`Error::Poll`]. On `wasm32` `adopt` installs GUST's callback, because the browser
    /// backend appends callbacks and replaces none; that path is unverified at run time until a `check-web` run, which
    /// is owed.
    pub fn lost(&self) -> Option<DeviceLostInfo> {
        self.lost.get()
    }

    /// Tell GUST that the device was lost, from the device-lost callback you set on an adopted device (or on a device
    /// GUST opened, where your callback replaces GUST's). On native GUST sets no callback of its own on an adopted
    /// device (wgpu-core keeps one callback per device and a second replaces the first), so this is the way to get
    /// [`Error::DeviceLost`] from the calls of an adopted device; on `wasm32` `adopt` installs GUST's callback and
    /// this is not needed. The first loss told is kept; calling it again changes nothing. It takes no lock beyond a
    /// short mutex and never blocks, so it is safe to call from inside the callback.
    ///
    /// ```no_run
    /// use std::sync::Arc;
    /// use gust_wgpu::{DeviceOptions, HeadlessDevice, wgpu};
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// # let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    /// # let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))?;
    /// # let options = DeviceOptions::default();
    /// # let request = options.device_request(&adapter)?;
    /// # let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
    /// #     required_features: request.features,
    /// #     required_limits: request.limits,
    /// #     ..Default::default()
    /// # }))?;
    /// let gust = Arc::new(HeadlessDevice::adopt(&adapter, device.clone(), queue, options.capabilities)?);
    /// // Your own callback stays yours: do what you did before, and forward the loss. A `Weak` keeps the callback
    /// // from owning the device it hangs on.
    /// let forward = Arc::downgrade(&gust);
    /// device.set_device_lost_callback(move |reason, message| {
    ///     // ... your own handling ...
    ///     if let Some(gust) = forward.upgrade() {
    ///         gust.note_device_lost(reason, message);
    ///     }
    /// });
    /// # Ok(())
    /// # }
    /// ```
    pub fn note_device_lost(&self, reason: wgpu::DeviceLostReason, message: impl Into<String>) {
        self.lost.record(reason, message.into());
    }

    /// `Err(DeviceLost)` when the loss is recorded: the first check of the calls that would reach wgpu.
    pub(crate) fn check_not_lost(&self) -> Result<(), Error> {
        self.lost.check()
    }

    /// The error of a failed wait or poll of this device: [`Error::DeviceLost`] when the loss is recorded after one
    /// flushing poll, else [`Error::Poll`] with wgpu's text.
    pub(crate) fn poll_failed(&self, error: &wgpu::PollError) -> Error {
        self.lost.poll_error(&self.device, error)
    }

    /// Install the callback that records a loss, on a device GUST opened, and on `wasm32` on an adopted one (never on
    /// a native adopted one). On native it runs inside a device poll of any thread and must not panic: it only stores
    /// into the slot.
    pub(super) fn install_lost_callback(&self) {
        let slot = self.lost.clone();
        self.device
            .set_device_lost_callback(move |reason, message| slot.record(reason, message));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::DeviceLostReason::{Destroyed, Unknown};

    #[test]
    fn a_loss_has_a_display_with_and_without_a_message() {
        let destroyed = Error::DeviceLost {
            reason: Destroyed,
            message: String::new(),
        };
        assert_eq!(destroyed.to_string(), "the GPU device was lost (Destroyed)");
        let unknown = Error::DeviceLost {
            reason: Unknown,
            message: "ERROR_DEVICE_LOST in vkQueueSubmit".to_owned(),
        };
        assert_eq!(
            unknown.to_string(),
            "the GPU device was lost (Unknown): ERROR_DEVICE_LOST in vkQueueSubmit"
        );
    }

    #[test]
    fn the_slot_keeps_the_first_loss_and_checks_to_device_lost() {
        let slot = LostSlot::default();
        assert!(slot.get().is_none());
        assert!(slot.check().is_ok());
        slot.record(Unknown, "first".to_owned());
        slot.record(Destroyed, String::new());
        let info = slot.get().expect("recorded");
        assert_eq!((info.reason, info.message.as_str()), (Unknown, "first"));
        match slot.check() {
            Err(Error::DeviceLost { reason, message }) => {
                assert_eq!((reason, message.as_str()), (Unknown, "first"));
            }
            other => panic!("expected DeviceLost, got {other:?}"),
        }
    }

    #[test]
    fn a_poisoned_slot_still_records_and_reads_without_panicking() {
        let slot = LostSlot::default();
        let poisoner = slot.clone();
        let result = std::thread::spawn(move || {
            let _held = poisoner.0.info.lock().unwrap();
            panic!("poison the slot");
        })
        .join();
        assert!(result.is_err());
        assert!(slot.0.info.is_poisoned());
        slot.record(Destroyed, String::new());
        assert_eq!(slot.get().map(|info| info.reason), Some(Destroyed));
    }
}
