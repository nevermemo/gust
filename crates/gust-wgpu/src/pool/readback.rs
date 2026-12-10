//! Pooled readback: a device buffer copied into a pooled staging buffer, mapped, and handed back to the pool.
//!
//! `StagedReadback` holds a staging buffer before its copy is submitted and `PooledReadback` after the mapping was
//! requested; the staging buffer's `Lease` returns it to the pool.

use std::{
    marker::PhantomData,
    sync::{Arc, Mutex, PoisonError},
};

use gust::GpuPod;
use gust::texture::TextureFormat;

use super::{Lease, STAGING_POOL_CEILING_BYTES, TextureLease};
#[cfg(not(target_arch = "wasm32"))]
use crate::completion::blocking::block_on_mapping;
use crate::{
    Completion, Error, GpuBuffer, GpuBufferAccess, HeadlessDevice, LostSlot, MappingReady,
    pod_vec_from_bytes,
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
        // Every pooled buffer read starts here (`read_pooled`, a frame ticket's `reserve`, the batch-read forms): a
        // recorded loss is `DeviceLost` before any other check, as for the typed reads.
        self.check_not_lost()?;
        self.validate_buffer_device(buffer)?;
        if buffer.access != GpuBufferAccess::ReadWrite {
            return Err(Error::PersistentBufferNotReadable);
        }
        if buffer.is_empty() {
            return Ok(StagedReadback {
                lease: None,
                recorded: false,
                bytes: 0,
                lost: self.lost.clone(),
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
            lost: self.lost.clone(),
            marker: PhantomData,
        })
    }

    /// A pooled staging buffer of at least `bytes` bytes for one texture readback (`COPY_DST | MAP_READ`, the usage
    /// of a buffer readback's staging buffer, so the two share the pool's free list). A recycled one holds its
    /// previous contents. The `max_buffer_size` pre-check applies ([`Error::DeviceLimit`]); the lease puts the buffer
    /// back when it drops, unless it was marked mapped or retired. Above [`STAGING_POOL_CEILING_BYTES`] the buffer is
    /// a fresh one of `bytes` bytes (rounded up to 4) that the pool never sees, as for a staged graph's staging.
    pub(crate) fn lease_texture_staging(&self, bytes: u64) -> Result<Lease, Error> {
        let label = "GUST pooled texture readback";
        let class = self.pooled_class(label, bytes)?;
        let usage = wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ;
        if class > STAGING_POOL_CEILING_BYTES {
            let raw = self.allocate(label, bytes.next_multiple_of(4), usage)?;
            return Ok(self.pool.unpooled_lease(raw));
        }
        let raw = match self.pool.take(usage, class) {
            Some(raw) => raw,
            None => self.allocate(label, class, usage)?,
        };
        Ok(self.pool.lease(raw, usage, class))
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
    /// The device's record of its loss: a failed poll or mapping of this readback is `Error::DeviceLost` when it is set.
    lost: LostSlot,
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
    /// The device's record of its loss, handed on to the [`PooledReadback`].
    lost: LostSlot,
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
                lost: self.lost.clone(),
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
            lost: self.lost.clone(),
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
                .map_err(|error| self.lost.poll_error(device, &error))?;
        }
        Ok(())
    }

    /// Await the mapping, copy the bytes out, unmap, and give the staging buffer back to the pool. A failed poll or
    /// mapping is `Error::DeviceLost` when the device's loss is recorded (see `LostSlot::refine_mapping`).
    pub(crate) async fn finish(mut self, device: &wgpu::Device) -> Result<Vec<T>, Error> {
        let Some(mapped) = self.mapped.take() else {
            return Ok(Vec::new());
        };
        // On an error the buffer stays in the slot and `Drop` recycles it.
        MappingReady { device, mapped }
            .await
            .map_err(|error| self.lost.refine_mapping(device, error))?;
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
                .map_err(|error| {
                    self.lost
                        .refine_mapping(device, Error::Map(error.to_string()))
                })?;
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
        MappingReady { device, mapped }
            .await
            .map_err(|error| self.lost.refine_mapping(device, error))?;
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
                        .map_err(|error| {
                            self.lost
                                .refine_mapping(device, Error::Map(error.to_string()))
                        })?;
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

/// The rows of a texture region in its staging buffer.
#[derive(Clone, Copy)]
pub(crate) struct RowLayout {
    /// Rows in the region.
    height: usize,
    /// The bytes of one row of texels.
    row_bytes: usize,
    /// The bytes of one row in the staging buffer: `row_bytes` rounded up to 256 (`COPY_BYTES_PER_ROW_ALIGNMENT`).
    padded_row: usize,
}

impl RowLayout {
    /// The layout of a region `width` by `height` texels of `bytes_per_texel` bytes each.
    pub(crate) fn new(width: u32, height: u32, bytes_per_texel: u32) -> Self {
        let row_bytes = u64::from(width) * u64::from(bytes_per_texel);
        let padded_row = row_bytes.next_multiple_of(u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT));
        Self {
            height: height as usize,
            row_bytes: row_bytes as usize,
            padded_row: padded_row as usize,
        }
    }

    /// The bytes of one padded row, as `copy_texture_to_buffer` takes them. A region of a `u32` width has at most
    /// `u32::MAX * 16` bytes per row, which the `max_buffer_size` check refuses before this is used.
    pub(crate) fn padded_row(self) -> u32 {
        self.padded_row as u32
    }

    /// The bytes the staging buffer must hold: every row padded.
    pub(crate) fn staging_bytes(self) -> u64 {
        self.padded_row as u64 * self.height as u64
    }
}

/// A texture copy recorded into an encoder whose staging buffer is not mapped yet: dropping it retires the buffer (a
/// command nobody accounts for still copies into it) instead of returning it to the pool.
struct Unsubmitted(Option<Lease>);

impl Drop for Unsubmitted {
    fn drop(&mut self) {
        if let Some(lease) = self.0.take() {
            lease.retire();
        }
    }
}

/// A staging buffer whose mapping was requested: it goes back to the pool when the mapping's callback has fired, as
/// for a [`PooledReadback`].
struct MappedStaging {
    slot: Arc<Mutex<Slot>>,
    mapped: Option<Completion<Result<(), String>>>,
}

impl Drop for MappedStaging {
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

/// A read of a region of a texture recorded into your own encoder by [`HeadlessDevice::encode_read_texture`], not yet
/// submitted (provisional, D344). It has one method: after your `queue.submit`, call [`submitted`](Self::submitted) with
/// its index, which requests the mapping and returns the [`PendingTextureRead`] to await. This is the shape of
/// [`EncodedRead`](crate::EncodedRead) and [`PendingRead`](crate::PendingRead).
///
/// The copy is in your encoder and nothing is mapped. The staging buffer belongs to the device's buffer pool.
/// Dropping an `EncodedTextureRead` without `submitted` retires the buffer
/// ([`PoolStats::retired`](crate::PoolStats::retired)) rather than returning it, because your encoder still copies into
/// it; the commands you submit still run. The read also holds the lease of a pooled texture it reads, so the texture
/// cannot be handed out again before the read has finished or been dropped, even if you drop the
/// [`OwnedTexture2d`](crate::OwnedTexture2d).
///
/// Call `submitted` after the submission, not before (a buffer with a mapping pending cannot be used by a submission),
/// and never for an encoder that is not submitted (the read would show stale bytes of an earlier read). Neither is
/// detected.
#[must_use = "dropping an `EncodedTextureRead` discards the texels; call `submitted` after your `queue.submit`"]
pub struct EncodedTextureRead<F: TextureFormat> {
    staging: Unsubmitted,
    layout: RowLayout,
    device_id: u64,
    texture: Option<Arc<TextureLease>>,
    format: PhantomData<fn() -> F>,
}

impl<F: TextureFormat> EncodedTextureRead<F> {
    /// A read whose copy into `lease` is recorded. `texture` is the lease of the pooled texture it reads, if any.
    pub(crate) fn recorded(
        lease: Lease,
        layout: RowLayout,
        device_id: u64,
        texture: Option<Arc<TextureLease>>,
    ) -> Self {
        Self {
            staging: Unsubmitted(Some(lease)),
            layout,
            device_id,
            texture,
            format: PhantomData,
        }
    }

    /// Request the mapping, after `index` of the `queue.submit` that carried the encoder. The index is not checked (see
    /// the type's documentation for the two mistakes that follow, neither detected); it only steers
    /// [`PendingTextureRead::wait`].
    // The slot is shared with the mapping callback; on wasm32 that stays on one thread (wgpu is not `Send` there).
    #[allow(clippy::arc_with_non_send_sync)]
    pub fn submitted(mut self, index: &wgpu::SubmissionIndex) -> PendingTextureRead<F> {
        let mut lease = self
            .staging
            .0
            .take()
            .expect("an unsubmitted read holds its staging buffer");
        let bytes = self.layout.staging_bytes();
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
                // Dropped before the mapping finished: nobody reads the buffer, so the callback gives it back.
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
        PendingTextureRead {
            staging: MappedStaging {
                slot,
                mapped: Some(completion),
            },
            submission: Some(index.clone()),
            layout: self.layout,
            device_id: self.device_id,
            texture: self.texture.take(),
            format: PhantomData,
        }
    }
}

impl<F: TextureFormat> std::fmt::Debug for EncodedTextureRead<F> {
    /// The format and region shape; never the raw wgpu handles.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EncodedTextureRead")
            .field("format", &F::FORMAT)
            .finish_non_exhaustive()
    }
}

/// A texture read whose copy was submitted and whose mapping was requested (provisional, D344): made by
/// [`EncodedTextureRead::submitted`] or by the host read calls. Await [`finish`](Self::finish) or, on native, call
/// [`wait`](Self::wait). The texels come back row-major over the region (the 256-byte padding of the staging rows is
/// removed), in the format's texel type.
///
/// The staging buffer belongs to the device's buffer pool. It goes back to it when the read has finished or when the
/// read is dropped (the mapping's callback returns it). A pooled texture it reads stays out of the texture pool until
/// then. `finish` and `wait` take the device that made the read and refuse another
/// ([`Error::ForeignPersistentBuffer`]).
#[must_use = "dropping a `PendingTextureRead` discards the texels; call `finish` or `wait`"]
pub struct PendingTextureRead<F: TextureFormat> {
    staging: MappedStaging,
    /// What `wait` waits for; `wait` is native only.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    submission: Option<wgpu::SubmissionIndex>,
    layout: RowLayout,
    device_id: u64,
    /// The lease of the pooled texture the copy reads, until the read finishes or drops.
    texture: Option<Arc<TextureLease>>,
    format: PhantomData<fn() -> F>,
}

impl<F: TextureFormat> PendingTextureRead<F> {
    fn check_device(&self, device: &HeadlessDevice) -> Result<(), Error> {
        if self.device_id == device.id {
            Ok(())
        } else {
            Err(Error::ForeignPersistentBuffer)
        }
    }

    /// Await the texels: each poll of the future polls the device once, so a caller that cannot block drives it from
    /// its own loop, and on `wasm32` the browser's event loop drives it.
    ///
    /// # Errors
    ///
    /// - [`Error::ForeignPersistentBuffer`] when `device` is not the device that made this read.
    /// - [`Error::DeviceLost`] when the device was lost: a failed poll or a failed mapping is this once the loss is
    ///   recorded (the poll that fails the mapping runs the lost callback).
    /// - [`Error::Poll`] when polling the device failed and no loss is recorded.
    /// - [`Error::Map`] when the mapping failed and no loss is recorded.
    pub async fn finish(self, device: &HeadlessDevice) -> Result<Vec<F::Texel>, Error> {
        self.check_device(device)?;
        let Self {
            mut staging,
            layout,
            texture: _texture,
            ..
        } = self;
        let mapped = staging
            .mapped
            .take()
            .expect("a pending read holds its completion until it is finished");
        // On an error the buffer stays in the slot and the drop of `staging` recycles it.
        MappingReady {
            device: &device.device,
            mapped,
        }
        .await
        .map_err(|error| device.lost.refine_mapping(&device.device, error))?;
        let lease = staging
            .slot
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .lease
            .take()
            .expect("a finished mapping leaves its staging buffer in the slot");
        let packed = {
            let view = lease
                .buffer()
                .get_mapped_range(0..layout.staging_bytes())
                .map_err(|error| {
                    // A device destroyed after the mapping landed destroys the staging buffer: the loss is the cause.
                    device
                        .lost
                        .refine_mapping(&device.device, Error::Map(error.to_string()))
                })?;
            let mut packed = Vec::with_capacity(layout.row_bytes * layout.height);
            for row in 0..layout.height {
                let start = row * layout.padded_row;
                packed.extend_from_slice(&view[start..start + layout.row_bytes]);
            }
            packed
        };
        lease.recycle(true);
        Ok(F::decode(&packed))
    }

    /// Block until the texels are ready. Native only. It waits for the submission that carries the copy, not for later
    /// work of yours on the queue, then for the mapping. The errors are those of [`finish`](Self::finish).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn wait(self, device: &HeadlessDevice) -> Result<Vec<F::Texel>, Error> {
        self.check_device(device)?;
        if let Some(submission) = self.submission.clone() {
            device.wait_for_submission(submission)?;
        }
        block_on_mapping(self.finish(device))
    }
}

impl<F: TextureFormat> std::fmt::Debug for PendingTextureRead<F> {
    /// The format; never the raw wgpu handles.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PendingTextureRead")
            .field("format", &F::FORMAT)
            .finish_non_exhaustive()
    }
}
