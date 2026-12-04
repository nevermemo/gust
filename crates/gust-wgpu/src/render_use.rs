//! The render-pass uses a [`GpuVec`](crate::GpuVec) can be created for ([`RenderUse`]).

use std::ops::{BitOr, BitOrAssign};

/// Which render-pass uses a [`GpuVec`](crate::GpuVec) is created for, on top of the storage use every vector has: a
/// vertex buffer (`set_vertex_buffer`), an index buffer (`set_index_buffer`) and the arguments of an indirect draw
/// (`draw_indirect`, `draw_indexed_indirect`). A kernel writes the vector as it always does and the render pass binds
/// the same buffer, with no copy in between.
///
/// Combine flags with `|`. [`RenderUse::NONE`] is what [`GpuVec::from_slice_on`](crate::GpuVec::from_slice_on) and
/// [`GpuVec::zeroed_on`](crate::GpuVec::zeroed_on) give. Nothing else can be named here: no mapping, no uniform use, no
/// copy flags (every vector already has the copy flags).
///
/// ```
/// use gust_wgpu::RenderUse;
///
/// let both = RenderUse::VERTEX | RenderUse::INDEX;
/// assert!(both.contains(RenderUse::VERTEX));
/// assert!(!both.contains(RenderUse::INDIRECT));
/// assert!(RenderUse::NONE.is_empty());
/// ```
///
/// What to know before binding the buffer in a render pass:
///
/// * The raw buffer of a pooled vector is its whole size class, so bind `slice(0..len * stride)` and draw only the
///   logical range ([`GpuBuffer::as_wgpu_buffer`](crate::GpuBuffer::as_wgpu_buffer)). Submit the render pass before the
///   vector drops.
/// * A buffer a kernel writes and a render pass reads must be used in separate passes, the kernel's compute pass first;
///   the render pass may be in the same encoder (`encode_batch` followed by your render pass) or in a later
///   submission. wgpu and WebGPU refuse a buffer that is writable storage and vertex, index or indirect use inside one
///   usage scope; read-only storage together with those uses is allowed.
/// * A draw-arguments vector is a `GpuVec<u32>` of four words (`vertex_count`, `instance_count`, `first_vertex`,
///   `first_instance`) for `draw_indirect`, and of five words (`index_count`, `instance_count`, `first_index`,
///   `base_vertex` as a `u32` bit pattern, `first_instance`) for `draw_indexed_indirect`. The offset must be a multiple
///   of 4 and the 16 (or 20) bytes must lie inside the buffer. That bound is checked against the allocation, not
///   `len()`: for an arguments vector over 64 KiB, the power-of-two tail past `len()` is not validated and may hold
///   stale data. A vector created with [`RenderUse::INDIRECT`] is **not**
///   a buffer for `StagedGraph::dispatch_indirect`, which takes only a buffer from
///   `HeadlessDevice::create_indirect_buffer` and refuses it with `Error::IndirectArgsLayout`. A `GpuVec<u32>` with this
///   use does serve as the arguments of a compute dispatch recorded by `HeadlessDevice::encode_dispatch_indirect`
///   (native only): three words at a 4-byte aligned offset.
/// * The usage flags and the argument layout are the same in the browser (WebGPU). A non-zero `first_instance` in the
///   arguments needs the `indirect-first-instance` feature, in the browser and on native alike, and GUST's own device
///   request does not ask for it: keep `first_instance` at 0 unless the device was opened with that feature (for
///   example an adopted device whose caller requested it).
///
/// The pool keeps one idle list per usage, so a vector made with these uses is only ever recycled into a vector made
/// with the same uses, and a plain vector never receives a buffer with a render use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct RenderUse(u8);

impl RenderUse {
    /// No render-pass use: a plain vector.
    pub const NONE: Self = Self(0);
    /// A vertex buffer (`wgpu::BufferUsages::VERTEX`).
    pub const VERTEX: Self = Self(1);
    /// An index buffer (`wgpu::BufferUsages::INDEX`).
    pub const INDEX: Self = Self(2);
    /// The arguments of an indirect draw (`wgpu::BufferUsages::INDIRECT`). Not accepted by `dispatch_indirect`; a
    /// `GpuVec<u32>` with it is accepted by `encode_dispatch_indirect`.
    pub const INDIRECT: Self = Self(4);

    /// Whether every flag of `other` is set in `self` (true for [`NONE`](Self::NONE)).
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    /// Whether no flag is set.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// The wgpu usages the flags stand for.
    pub(crate) fn usages(self) -> wgpu::BufferUsages {
        let mut usage = wgpu::BufferUsages::empty();
        if self.contains(Self::VERTEX) {
            usage |= wgpu::BufferUsages::VERTEX;
        }
        if self.contains(Self::INDEX) {
            usage |= wgpu::BufferUsages::INDEX;
        }
        if self.contains(Self::INDIRECT) {
            usage |= wgpu::BufferUsages::INDIRECT;
        }
        usage
    }

    /// The flags among `usage`, the inverse of [`usages`](Self::usages).
    pub(crate) fn of_usages(usage: wgpu::BufferUsages) -> Self {
        let mut flags = Self::NONE;
        if usage.contains(wgpu::BufferUsages::VERTEX) {
            flags |= Self::VERTEX;
        }
        if usage.contains(wgpu::BufferUsages::INDEX) {
            flags |= Self::INDEX;
        }
        if usage.contains(wgpu::BufferUsages::INDIRECT) {
            flags |= Self::INDIRECT;
        }
        flags
    }
}

impl BitOr for RenderUse {
    type Output = Self;

    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl BitOrAssign for RenderUse {
    fn bitor_assign(&mut self, other: Self) {
        self.0 |= other.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_combine_and_are_found_again() {
        let both = RenderUse::VERTEX | RenderUse::INDIRECT;
        assert!(both.contains(RenderUse::VERTEX));
        assert!(both.contains(RenderUse::INDIRECT));
        assert!(!both.contains(RenderUse::INDEX));
        assert!(both.contains(RenderUse::NONE));
        assert!(RenderUse::NONE.is_empty());
        assert!(!both.is_empty());
        assert_eq!(RenderUse::default(), RenderUse::NONE);
        let mut grown = RenderUse::NONE;
        grown |= RenderUse::INDEX;
        assert_eq!(grown, RenderUse::INDEX);
    }

    #[test]
    fn flags_map_to_exactly_their_wgpu_usages() {
        assert_eq!(RenderUse::NONE.usages(), wgpu::BufferUsages::empty());
        assert_eq!(RenderUse::VERTEX.usages(), wgpu::BufferUsages::VERTEX);
        assert_eq!(RenderUse::INDEX.usages(), wgpu::BufferUsages::INDEX);
        assert_eq!(RenderUse::INDIRECT.usages(), wgpu::BufferUsages::INDIRECT);
        let all = RenderUse::VERTEX | RenderUse::INDEX | RenderUse::INDIRECT;
        assert_eq!(
            all.usages(),
            wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::INDEX | wgpu::BufferUsages::INDIRECT
        );
        for flags in [RenderUse::NONE, RenderUse::VERTEX, RenderUse::INDEX, all] {
            let with_storage = flags.usages() | wgpu::BufferUsages::STORAGE;
            assert_eq!(RenderUse::of_usages(with_storage), flags);
        }
    }
}
