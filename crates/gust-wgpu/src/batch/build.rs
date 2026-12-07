//! Sealing a stage: the dispatch of a kernel call, validated and prepared once, with what it binds kept alive.

use core::any::Any;

use gust::{Call, Kernel, KernelDescriptor, ParameterDescriptor, ParameterKind, Run};

use crate::debug::StageDebug;
use crate::{BufferDispatch, Error, HeadlessDevice, PreparedDispatch};

/// A stage sealed with its batch: the prepared pass (the pipeline, the bind group, the workgroup counts), and the
/// buffers and extent record it binds, which the bind group refers to.
#[doc(hidden)]
pub struct GpuStage {
    pub(super) dispatches: Vec<PreparedDispatch>,
    /// A counted stage launched indirectly: the buffer its grid is read from (the second dispatch is the counted one).
    pub(super) indirect: Option<wgpu::Buffer>,
    /// The debug buffers of the stage's `GUST_DEBUG=1` kernels, leased once at the seal and shared with every frame that
    /// records the stage (m15.dbg2b); empty when no kernel of the stage is a debug kernel.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(super) debug: Vec<StageDebug>,
    pub(super) _keep: Box<dyn Any>,
}

impl HeadlessDevice {
    /// Validate and prepare the call that `build` makes over `keep`, as `submit_batch` would at each run.
    pub(super) fn prepare_stage<K, R, const N: usize>(
        &self,
        keep: R,
        build: impl for<'o> Fn(&'o R) -> Call<'o, Self, K, N> + 'static,
    ) -> Result<GpuStage, Error>
    where
        Self: Run<K, N>,
        K: Kernel,
        R: 'static,
    {
        let (dispatches, debug) = {
            let call = build(&keep);
            let dispatch =
                BufferDispatch::new_extent(call.kernel(), call.extent(), call.bindings());
            self.prepare_stage_dispatches(&[dispatch])?
        };
        Ok(GpuStage {
            dispatches,
            indirect: None,
            debug,
            _keep: Box::new(keep),
        })
    }
}

impl HeadlessDevice {
    /// Whether a fused kernel passes the launch checks that depend on the kernel alone, against the limits this device
    /// was opened with or lowered to (the workgroup size, the buffer counts and the binding indices): the checks a
    /// launch of it would make, minus the ones that depend on the extent, which the members share.
    pub(super) fn fused_kernel_fits(&self, kernel: &KernelDescriptor) -> bool {
        let resources: Vec<&ParameterDescriptor> = kernel
            .parameters
            .iter()
            .filter(|parameter| parameter.binding.is_some())
            .collect();
        let count = |kind: ParameterKind| {
            resources
                .iter()
                .filter(|parameter| parameter.kind == kind)
                .count()
        };
        crate::check_kernel_limits(
            &self.limits,
            kernel,
            count(ParameterKind::Storage),
            count(ParameterKind::Uniform),
            crate::texture::TextureCounts::NONE,
        )
        .is_ok()
            && crate::check_binding_indices(&self.limits, kernel, &resources).is_ok()
    }

    /// Validate and prepare a list of dispatches as one stage, as `prepare_stage` does for one call:
    /// the library ops of a batch (gust-algo's reductions, scans and compaction) are several dispatches in order.
    ///
    /// `keep` is moved into the stage and dropped with it, so it holds what the dispatches name for as long as the
    /// stage lives: the pooled scratch buffers of a plan (which go back to the pool when it drops) and the operands the
    /// bind groups refer to. The dispatches borrow what they name, so a caller that builds them over `keep` keeps a
    /// second handle to it (an `Arc` clone) for the borrow and hands the first one here.
    ///
    /// Macro support, outside the pre-1.0 promise (D111).
    ///
    /// # Errors
    ///
    /// The refusal of the preparation: a buffer of another device, a binding the kernel does not take, a limit.
    ///
    /// # Kernels built with `GUST_DEBUG=1` (m15.dbg2b)
    ///
    /// The dispatches may include them, and are given **without** the hidden debug buffer: the stage leases one per
    /// debug dispatch here, once, and keeps the leases until it is dropped (and after that for as long as a frame that
    /// recorded it is unread). A frame that records the stage resets the buffers' headers before its passes and reads
    /// them after (see `BatchDevice::frame_stages_begin`), and the reports are read when the frame's submission is
    /// waited for. In a wasm32 build such a stage is [`Error::DebugUnsupported`].
    #[doc(hidden)]
    pub fn prepare_list(
        &self,
        keep: impl Any,
        dispatches: &[BufferDispatch<'_>],
    ) -> Result<GpuStage, Error> {
        let (dispatches, debug) = self.prepare_stage_dispatches(dispatches)?;
        Ok(GpuStage {
            dispatches,
            indirect: None,
            debug,
            _keep: Box::new(keep),
        })
    }
}
