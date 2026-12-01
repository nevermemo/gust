//! The host half of `GUST_DEBUG=1` (slice m14.g3a1, D240): the one leased debug buffer of a single blocking dispatch.
//!
//! A kernel built with `GUST_DEBUG=1` that has a `gpu_assert!` carries `KernelDescriptor::debug` and one hidden
//! storage parameter (`__gust_debug`, the last). [`HeadlessDevice::submit_batch`] binds it: it leases a small buffer
//! from the pool with the header [`gust::debug::header`] written, runs the dispatch, waits for it, reads the buffer
//! back and decodes it. The report is kept on the device ([`HeadlessDevice::take_debug_reports`]). Native only, and
//! one dispatch per batch: the per-dispatch pool of a batch is the runtime slice's (g3.rt).

use gust::debug::DebugReport;

use crate::{Error, HeadlessDevice, WgpuJob};

#[cfg(not(target_arch = "wasm32"))]
use crate::{BufferBinding, BufferDispatch, pool::Fill};

impl HeadlessDevice {
    /// The reports of the `GUST_DEBUG=1` dispatches this device has run since the last call, oldest first: one per
    /// dispatch of a kernel with a `gpu_assert!`, clean or not. The list is emptied.
    pub fn take_debug_reports(&self) -> Vec<DebugReport> {
        std::mem::take(
            &mut *self
                .debug_reports
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        )
    }

    /// Runs a batch that includes a debug kernel: exactly one dispatch, waited for, its buffer read and decoded.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn submit_debug_batch<'device>(
        &'device self,
        dispatches: &[BufferDispatch<'_>],
    ) -> Result<WgpuJob<'device>, Error> {
        let [dispatch] = dispatches else {
            return Err(Error::DebugBatch {
                dispatches: dispatches.len(),
            });
        };
        let info = dispatch
            .kernel
            .debug
            .expect("the caller checked that the kernel has debug facts");
        let initial = gust::debug::initial_words();
        // One real lease of the pool, returned when `lease` drops after the read.
        let lease =
            self.pooled_buffer::<u32>("GUST debug", initial.len(), Fill::Values(&initial))?;
        let mut bindings = dispatch.bindings.to_vec();
        bindings.push(BufferBinding::read_write(&lease).independent_length());
        let full = BufferDispatch::new_extent(dispatch.kernel, dispatch.extent(), &bindings)
            .with_samplers(dispatch.samplers());
        let job = self.submit_batch_plain(&[full])?;
        job.wait()?;
        let words = self.read_typed_buffer(&lease)?;
        let report =
            gust::debug::decode(&dispatch.kernel.qualified_name().to_string(), info, &words)
                .map_err(Error::DebugReadback)?;
        self.debug_reports
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(report);
        Ok(job)
    }

    /// A debug kernel needs the blocking wait of a native build.
    #[cfg(target_arch = "wasm32")]
    pub(crate) fn submit_debug_batch<'device>(
        &'device self,
        _dispatches: &[crate::BufferDispatch<'_>],
    ) -> Result<WgpuJob<'device>, Error> {
        Err(Error::DebugUnsupported)
    }
}
