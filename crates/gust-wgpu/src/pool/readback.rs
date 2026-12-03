//! Pooled readback: a device buffer copied into a pooled staging buffer, mapped, and handed back to the pool.
//!
//! `StagedReadback` holds a staging buffer before its copy is submitted and `PooledReadback` after the mapping was
//! requested; the staging buffer's `Lease` returns it to the pool.

use std::{
    marker::PhantomData,
    sync::{Arc, Mutex, PoisonError},
};

use gust::GpuPod;

use super::Lease;
#[cfg(not(target_arch = "wasm32"))]
use crate::completion::blocking::block_on_mapping;
use crate::{
    Completion, Error, GpuBuffer, GpuBufferAccess, HeadlessDevice, MappingReady, pod_vec_from_bytes,
};

impl HeadlessDevice {
    /// Copy `buffer` into a pooled staging buffer, submit the copy and request the mapping. The returned readback
    /// owns the staging buffer until the mapping's callback has fired, whether or not it is awaited.
    pub(crate) fn start_pooled_readback<T: GpuPod>(
        &self,
        buffer: &GpuBuffer<T>,
    ) -> Result<PooledReadback<T>, Error> {
        let mut staged = self.stage_pooled_readback(buffer)?;
        if !staged.is_empty() {
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("GUST pooled readback encoder"),
                });
            staged.encode_copy(&mut encoder, buffer);
            self.submit_counted([encoder.finish()]);
        }
        Ok(staged.start())
    }

    /// The fallible half of a pooled readback: validate `buffer` and take its staging buffer from the pool, recording
    /// nothing. [`StagedReadback::encode_copy`] records the copy into an encoder, and [`StagedReadback::start`], called
    /// after the submission that carries the copy, requests the mapping.
    pub(crate) fn stage_pooled_readback<T: GpuPod>(
        &self,
        buffer: &GpuBuffer<T>,
    ) -> Result<StagedReadback<T>, Error> {
        self.validate_buffer_device(buffer)?;
        if buffer.access != GpuBufferAccess::ReadWrite {
            return Err(Error::PersistentBufferNotReadable);
        }
        if buffer.is_empty() {
            return Ok(StagedReadback {
                lease: None,
                recorded: false,
                bytes: 0,
                marker: PhantomData,
            });
        }
        let bytes = buffer.len as u64 * u64::from(T::LAYOUT.stride);
        let label = "GUST pooled readback";
        let class = self.pooled_class(label, bytes)?;
        let usage = wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ;
        let raw = match self.pool.take(usage, class) {
            Some(raw) => raw,
            None => self.allocate(label, class, usage)?,
        };
        Ok(StagedReadback {
            lease: Some(self.pool.lease(raw, usage, class)),
            recorded: false,
            bytes,
            marker: PhantomData,
        })
    }

    /// Read `buffer` back through a pooled staging buffer, blocking until the copy completes. Native only.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn read_pooled<T: GpuPod>(&self, buffer: &GpuBuffer<T>) -> Result<Vec<T>, Error> {
        let readback = self.start_pooled_readback(buffer)?;
        // `poll(Wait)` returns when the GPU is done, but a poll of another thread may have collected this mapping's
        // callback and not run it yet (see `completion::blocking`): wait for the callback itself, bounded.
        readback.wait(&self.device)?;
        block_on_mapping(readback.finish(&self.device))
    }

    /// [`read_pooled`](Self::read_pooled) without blocking: each poll polls the device once (see
    /// `read_typed_buffer_async`).
    pub(crate) async fn read_pooled_async<T: GpuPod>(
        &self,
        buffer: &GpuBuffer<T>,
    ) -> Result<Vec<T>, Error> {
        self.start_pooled_readback(buffer)?
            .finish(&self.device)
            .await
    }
}

/// What the staging buffer of a [`PooledReadback`] is doing, shared with its `map_async` callback.
#[derive(Default)]
struct Slot {
    /// The staging buffer, until someone takes it to recycle it.
    lease: Option<Lease>,
    /// The callback has run.
    done: bool,
    /// The mapping succeeded (meaningful once `done`).
    ok: bool,
    /// The readback was dropped before the callback ran: the callback recycles the buffer.
    abandoned: bool,
}

/// A readback whose copy was submitted and mapping requested. It owns the staging buffer until the mapping callback
/// has fired; dropping it early hands the buffer to the callback, which returns it to the pool (never reused while
/// mapped).
pub(crate) struct PooledReadback<T> {
    slot: Arc<Mutex<Slot>>,
    /// `None` for an empty buffer, which has no mapping.
    mapped: Option<Completion<Result<(), String>>>,
    bytes: u64,
    marker: PhantomData<fn() -> T>,
}

/// A pooled readback whose staging buffer is taken but whose copy is not yet submitted
/// ([`HeadlessDevice::stage_pooled_readback`]). Dropping it before [`start`](Self::start) gives the staging buffer back
/// to the pool when no copy was recorded (no mapping was requested, so that is safe) and retires it when
/// [`encode_copy`](Self::encode_copy) recorded one: a command buffer GUST does not control may still write the buffer.
pub(crate) struct StagedReadback<T> {
    /// `None` for an empty buffer, which has no copy and no mapping.
    lease: Option<Lease>,
    /// A copy into the staging buffer was recorded.
    recorded: bool,
    bytes: u64,
    marker: PhantomData<fn() -> T>,
}

impl<T: GpuPod> StagedReadback<T> {
    /// Whether there is nothing to copy or map (the buffer was empty).
    pub(crate) fn is_empty(&self) -> bool {
        self.lease.is_none()
    }

    /// Record the copy of `source` into the staging buffer. `source` must be the buffer this was staged for.
    pub(crate) fn encode_copy(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        source: &GpuBuffer<T>,
    ) {
        if let Some(lease) = &self.lease {
            encoder.copy_buffer_to_buffer(&source.raw, 0, lease.buffer(), 0, self.bytes);
            self.recorded = true;
        }
    }

    /// Request the mapping. Call it after the submission that carries the copy: a buffer with a mapping pending cannot
    /// be used by a later submission. The returned readback owns the staging buffer until the mapping's callback has
    /// fired, whether or not it is awaited.
    // The slot is shared with the mapping callback; on wasm32 that stays on one thread (wgpu is not `Send` there).
    #[allow(clippy::arc_with_non_send_sync)]
    pub(crate) fn start(mut self) -> PooledReadback<T> {
        let Some(mut lease) = self.lease.take() else {
            return PooledReadback {
                slot: Arc::new(Mutex::new(Slot::default())),
                mapped: None,
                bytes: 0,
                marker: PhantomData,
            };
        };
        let bytes = self.bytes;
        let raw = lease.buffer().clone();
        lease.mark_mapped();
        let slot = Arc::new(Mutex::new(Slot {
            lease: Some(lease),
            ..Slot::default()
        }));
        let completion = Completion::new();
        let callback_slot = Arc::clone(&slot);
        let callback_completion = completion.clone();
        raw.map_async(wgpu::MapMode::Read, 0..bytes, move |result| {
            let ok = result.is_ok();
            let leftover = {
                let mut slot = callback_slot.lock().unwrap_or_else(PoisonError::into_inner);
                slot.done = true;
                slot.ok = ok;
                // The readback was dropped before the mapping finished: nobody will read the buffer, so the
                // callback gives it back.
                if slot.abandoned {
                    slot.lease.take()
                } else {
                    None
                }
            };
            if let Some(lease) = leftover {
                lease.recycle(ok);
            }
            let _ = callback_completion.complete(result.map_err(|error| error.to_string()));
        });
        PooledReadback {
            slot,
            mapped: Some(completion),
            bytes,
            marker: PhantomData,
        }
    }
}

impl<T> Drop for StagedReadback<T> {
    fn drop(&mut self) {
        if self.recorded
            && let Some(lease) = self.lease.take()
        {
            lease.retire();
        }
    }
}

impl<T: GpuPod> PooledReadback<T> {
    /// Block until the device has finished the submitted work. This mapping's callback may not have run yet (another
    /// thread's poll can have collected it); `read_pooled` waits for the completion afterwards.
    #[cfg(not(target_arch = "wasm32"))]
    fn wait(&self, device: &wgpu::Device) -> Result<(), Error> {
        if self.mapped.is_some() {
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|error| Error::Poll(error.to_string()))?;
        }
        Ok(())
    }

    /// Await the mapping, copy the bytes out, unmap, and give the staging buffer back to the pool.
    pub(crate) async fn finish(mut self, device: &wgpu::Device) -> Result<Vec<T>, Error> {
        let Some(mapped) = self.mapped.take() else {
            return Ok(Vec::new());
        };
        // On an error the buffer stays in the slot and `Drop` recycles it.
        MappingReady { device, mapped }.await?;
        let lease = self
            .slot
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .lease
            .take()
            .expect("a finished mapping leaves its staging buffer in the slot");
        let values = {
            let view = lease
                .buffer()
                .get_mapped_range(0..self.bytes)
                .map_err(|error| Error::Map(error.to_string()))?;
            pod_vec_from_bytes(&view)?
        };
        lease.recycle(true);
        Ok(values)
    }
}

impl<T: GpuPod> PooledReadback<T> {
    /// Like [`finish`](Self::finish), but the values are only good when `ran` says the copy into the staging buffer ran.
    /// When it says it did not (or fails to say), the staging buffer is retired, not recycled: the caller's encoder
    /// that holds the copy may still be submitted, and a pooled buffer must not be written by a command that nobody
    /// accounts for. Returns `None` for a copy that did not run. Only this awaited path checks it: a ticket dropped
    /// before it resolves, or a mapping that fails, recycles the buffer whatever the epoch says, which is sound under
    /// the documented rule that such an encoder is never submitted.
    pub(crate) async fn finish_if_ran(
        mut self,
        device: &wgpu::Device,
        ran: impl core::future::Future<Output = Result<bool, Error>>,
    ) -> Result<Option<Vec<T>>, Error> {
        let Some(mapped) = self.mapped.take() else {
            return Ok(ran.await?.then(Vec::new));
        };
        MappingReady { device, mapped }.await?;
        let lease = self
            .slot
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .lease
            .take()
            .expect("a finished mapping leaves its staging buffer in the slot");
        match ran.await {
            Ok(true) => {
                let values = {
                    let view = lease
                        .buffer()
                        .get_mapped_range(0..self.bytes)
                        .map_err(|error| Error::Map(error.to_string()))?;
                    pod_vec_from_bytes(&view)?
                };
                lease.recycle(true);
                Ok(Some(values))
            }
            Ok(false) => {
                lease.retire();
                Ok(None)
            }
            Err(error) => {
                lease.retire();
                Err(error)
            }
        }
    }
}

impl<T> Drop for PooledReadback<T> {
    fn drop(&mut self) {
        let leftover = {
            let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
            if slot.lease.is_none() {
                return;
            }
            if slot.done {
                let ok = slot.ok;
                slot.lease.take().map(|lease| (lease, ok))
            } else {
                slot.abandoned = true;
                None
            }
        };
        if let Some((lease, ok)) = leftover {
            lease.recycle(ok);
        }
    }
}
