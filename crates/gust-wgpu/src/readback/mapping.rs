use crate::completion::Completion;
use crate::{Error, LostSlot, pod_vec_from_bytes};
use gust::GpuPod;
use std::future::Future;
use std::marker::PhantomData;
use std::pin::Pin;
use std::task::{Context, Poll};

/// A staging buffer whose `map_async` has been requested, with the completion its callback fills.
pub(crate) struct PendingMapping {
    pub(crate) readback: wgpu::Buffer,
    pub(crate) mapped: Completion<Result<(), String>>,
}

// Test-only (a test build on native, so it is not in any build a user links): how many device-wide waits
// [`TypedReadback::wait`] made on this thread. A test of the debug frame wait scope reads it (m15.waitscope).
#[cfg(all(test, not(target_arch = "wasm32")))]
thread_local! {
    pub(crate) static DEVICE_WIDE_WAITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// A typed readback after its copy was submitted and its mapping requested. An empty buffer has no mapping.
pub(crate) struct TypedReadback<T> {
    pub(crate) mapping: Option<PendingMapping>,
    pub(crate) element: PhantomData<fn() -> T>,
    /// The device's record of its loss: a failed poll of this readback is `Error::DeviceLost` when it is set.
    pub(crate) lost: LostSlot,
}

impl<T: GpuPod> TypedReadback<T> {
    /// Block until the device has finished the submitted work. This does not mean this mapping's callback has run:
    /// another thread's poll may have collected it and not fired it yet. The native blocking wrappers of the job
    /// paths call it before they wait for the completion in `finish` (`block_on_mapping`), so that the wait is short;
    /// the completion is what they rely on. The debug frame path does not call it (m15.dbg2bcost): its submission has
    /// finished already.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn wait(&self, device: &wgpu::Device) -> Result<(), Error> {
        if self.mapping.is_some() {
            #[cfg(all(test, not(target_arch = "wasm32")))]
            DEVICE_WIDE_WAITS.with(|waits| waits.set(waits.get() + 1));
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|error| self.lost.poll_error(device, &error))?;
        }
        Ok(())
    }

    /// Await the mapping (`MappingReady`), copy the bytes out and unmap. A failed poll is `Error::DeviceLost` when the
    /// device's loss is recorded after one more poll, else `Error::Poll`; a failed map is `Error::DeviceLost` when the loss
    /// is recorded by then (the poll that ran the lost callback is the one that failed the map), else `Error::Map`.
    pub(crate) async fn finish(self, device: &wgpu::Device) -> Result<Vec<T>, Error> {
        let Some(PendingMapping { readback, mapped }) = self.mapping else {
            return Ok(Vec::new());
        };
        let lost = self.lost;
        MappingReady { device, mapped }
            .await
            .map_err(|error| lost.refine_mapping(device, error))?;
        let view = readback
            .get_mapped_range(..)
            .map_err(|error| lost.refine_mapping(device, Error::Map(error.to_string())))?;
        let values = pod_vec_from_bytes(&view)?;
        drop(view);
        readback.unmap();
        Ok(values)
    }
}

/// Resolves when the `map_async` callback has delivered its result. Every poll polls the device once without
/// waiting (`PollType::Poll`), which is what runs the callback on native; it never waits, because the browser must not
/// block. It stores the task's waker in the completion and never wakes itself.
pub(crate) struct MappingReady<'device> {
    pub(crate) device: &'device wgpu::Device,
    pub(crate) mapped: Completion<Result<(), String>>,
}

impl Future for MappingReady<'_> {
    type Output = Result<(), Error>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        if let Err(error) = self.device.poll(wgpu::PollType::Poll) {
            return Poll::Ready(Err(Error::Poll(error.to_string())));
        }
        Pin::new(&mut self.mapped)
            .poll(cx)
            .map(|result| result.map_err(Error::Map))
    }
}
