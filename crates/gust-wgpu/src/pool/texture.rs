//! The texture pool (slice m15.texpool, M15 item 2, row R2): [`TexturePool`] recycles texture allocations. It is a field
//! of the [`HeadlessDevice`](crate::HeadlessDevice), beside the [`BufferPool`](crate::BufferPool), and shares no state
//! with it.
//!
//! What the pool guarantees, each pinned by a test:
//!
//! * **Exact match only.** An idle texture serves a request only when format, width, height, mip levels, layers and
//!   usage bits are all equal. There is no size class and no rounding up. A texture with more than one level or layer
//!   keeps its cache of one-level one-layer views while it is idle, so a recycled chain hands out the same view objects.
//! * **Uncleared hand-outs only.** The pool serves a texture without clearing it: a recycled one holds what its
//!   previous owner left. A *zeroed* hand-out is always a fresh creation (wgpu zero-fills a new texture), so it never
//!   takes an idle texture, is never recycled, and counts as `zeroed`, not as a hit or a miss. When it drops it is
//!   discarded (counted in `discarded`), not put on the idle list, so zeroed-only use never fills the idle list. Spike
//!   P1 measured every way to clear a recycled texture (a render-pass clear, `clear_texture`, a host upload) and none
//!   met the spike's pre-registered rule, so the pool does not offer one.
//! * **No hidden submission.** No hand-out and no return makes a submission of GUST's own
//!   ([`gust_submissions`](crate::HeadlessDevice::gust_submissions) does not change).
//! * **An idle-bytes cap** (default [`DEFAULT_TEXTURE_POOL_BYTES_MAX`], 1 GiB) enforced least recently returned first
//!   across every key, as for buffers. A texture larger than the cap is dropped on return instead of kept.
//! * **Leases.** A pooled texture carries a lease; dropping the last holder puts the allocation (and its default
//!   view) back. A texture a submitted but unfinished batch still reads is returned safely: wgpu keeps the resource
//!   alive for the submission, and the next owner's commands are ordered after it on the queue. A prepared batch holds
//!   the lease of every pooled texture it binds, so a texture it can still run never goes back to the pool.
//! * **One call for the resize case.** [`TexturePool::release_idle_size`] drops every idle texture of one width and
//!   height, whatever its format or usage, and leaves handed-out textures alone.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

use crate::texture::SubViews;

/// The most bytes the texture pool keeps idle by default (1 GiB). Past it the least recently returned textures are
/// dropped.
pub const DEFAULT_TEXTURE_POOL_BYTES_MAX: u64 = 1 << 30;

/// What a pooled texture is keyed by: an idle texture serves a request only when all six fields are equal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct TextureKey {
    /// The wgpu format.
    pub(crate) format: wgpu::TextureFormat,
    /// The width of level 0 in texels.
    pub(crate) width: u32,
    /// The height of level 0 in texels.
    pub(crate) height: u32,
    /// The number of mip levels.
    pub(crate) mip_levels: u32,
    /// The number of array layers.
    pub(crate) layers: u32,
    /// The wgpu usage bits ([`wgpu::TextureUsages::bits`]).
    pub(crate) usage: u32,
}

impl TextureKey {
    /// The key of a 2-D texture with `mip_levels` levels and `layers` array layers.
    pub(crate) fn new(
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        mip_levels: u32,
        layers: u32,
        usage: wgpu::TextureUsages,
    ) -> Self {
        Self {
            format,
            width,
            height,
            mip_levels,
            layers,
            usage: usage.bits(),
        }
    }

    /// The bytes the texture occupies, counted from its texel size: every level, every layer. A format without a
    /// plain texel size counts as zero bytes.
    pub(crate) fn bytes(&self) -> u64 {
        let texel = u64::from(self.format.block_copy_size(None).unwrap_or(0));
        let mut total = 0_u64;
        for level in 0..self.mip_levels.max(1) {
            let width = u64::from((self.width >> level).max(1));
            let height = u64::from((self.height >> level).max(1));
            total += width * height * texel;
        }
        total * u64::from(self.layers.max(1))
    }
}

/// Counters of a [`TexturePool`], for tests and diagnostics: [`TexturePool::stats`].
///
/// ```
/// use gust::TextureUse;
/// use gust::texture::R32Float;
/// use gust_wgpu::{DeviceHandle, HeadlessDevice, OwnedTexture2d};
///
/// let device = DeviceHandle::new(HeadlessDevice::new()?);
/// let first = OwnedTexture2d::<R32Float>::uncleared_on(&device, 4, 4, TextureUse::SAMPLED)?;
/// let stats = device.texture_pool().stats();
/// assert_eq!((stats.misses, stats.hits, stats.outstanding), (1, 0, 1));
/// drop(first);
/// let stats = device.texture_pool().stats();
/// assert_eq!((stats.returned, stats.free_textures, stats.outstanding), (1, 1, 0));
///
/// // The same size and uses: the idle texture is taken again.
/// let _second = OwnedTexture2d::<R32Float>::uncleared_on(&device, 4, 4, TextureUse::SAMPLED)?;
/// assert_eq!(device.texture_pool().stats().hits, 1);
/// # Ok::<(), gust_wgpu::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct TexturePoolStats {
    /// Uncleared hand-outs served from an idle texture.
    pub hits: u64,
    /// Uncleared hand-outs that needed a new allocation.
    pub misses: u64,
    /// Zeroed hand-outs: each is a fresh creation, never taken from the idle list, and counts in neither `hits` nor
    /// `misses`.
    pub zeroed: u64,
    /// Zeroed textures dropped by their last holder instead of being kept: a zeroed texture is never recycled, so it
    /// never goes on the idle list (and is in neither `returned` nor `evicted`).
    pub discarded: u64,
    /// Textures put back on the idle lists.
    pub returned: u64,
    /// Idle textures dropped to stay within `max_bytes` (or returned while larger than the cap).
    pub evicted: u64,
    /// Idle textures dropped by [`TexturePool::release_idle_size`].
    pub released: u64,
    /// Idle textures now.
    pub free_textures: usize,
    /// Bytes held by the idle textures now.
    pub free_bytes: u64,
    /// The idle-bytes cap.
    pub max_bytes: u64,
    /// Textures handed out and not yet returned.
    pub outstanding: usize,
    /// Bytes of the textures handed out and not yet returned.
    pub outstanding_bytes: u64,
}

/// A pooled allocation: the wgpu texture, its default view and, for a texture with more than one level or layer, the
/// cache of its one-level one-layer views (it travels with the allocation, so a recycled chain keeps its views and a
/// bind group over them stays reusable).
pub(crate) type Allocation = (wgpu::Texture, wgpu::TextureView, Option<Arc<SubViews>>);

struct Idle {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    subs: Option<Arc<SubViews>>,
    tick: u64,
}

struct State {
    /// Idle textures by key, oldest first.
    free: HashMap<TextureKey, Vec<Idle>>,
    free_bytes: u64,
    max_bytes: u64,
    tick: u64,
    stats: TexturePoolStats,
}

impl State {
    /// Drop the least recently returned idle textures until the cap holds.
    fn evict(&mut self) {
        while self.free_bytes > self.max_bytes {
            let oldest = self
                .free
                .iter()
                .filter_map(|(key, list)| list.first().map(|idle| (idle.tick, *key)))
                .min_by_key(|(tick, _)| *tick);
            let Some((_, key)) = oldest else { break };
            let list = self.free.get_mut(&key).expect("key was just listed");
            list.remove(0);
            if list.is_empty() {
                self.free.remove(&key);
            }
            self.free_bytes -= key.bytes();
            self.stats.evicted += 1;
        }
    }

    /// Put a texture on the idle list, or drop it when it alone exceeds the cap.
    fn push(&mut self, key: TextureKey, allocation: Allocation) {
        let bytes = key.bytes();
        if bytes > self.max_bytes {
            self.stats.evicted += 1;
            return;
        }
        self.tick += 1;
        let tick = self.tick;
        let (texture, view, subs) = allocation;
        self.free.entry(key).or_default().push(Idle {
            texture,
            view,
            subs,
            tick,
        });
        self.free_bytes += bytes;
        self.stats.returned += 1;
        self.evict();
    }
}

struct Shared {
    state: Mutex<State>,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        // Nothing runs under the lock that can leave the state half-written.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Recycles texture allocations of one device by exact key, with an idle-bytes cap (default 1 GiB) enforced least
/// recently returned first. Cloning shares the pool. [`HeadlessDevice::texture_pool`] is the pool of a device;
/// [`OwnedTexture2d`](crate::OwnedTexture2d) takes its textures from it and gives them back on drop.
///
/// The module documentation says what the pool guarantees. `clear` drops the idle textures, `set_max_bytes` changes the
/// cap, and [`release_idle_size`](Self::release_idle_size) is the resize call:
///
/// ```
/// use gust::TextureUse;
/// use gust::texture::R32Float;
/// use gust_wgpu::{DeviceHandle, HeadlessDevice, OwnedTexture2d};
///
/// let device = DeviceHandle::new(HeadlessDevice::new()?);
/// let pool = device.texture_pool();
/// let take = |width, height| {
///     OwnedTexture2d::<R32Float>::uncleared_on(&device, width, height, TextureUse::SAMPLED)
/// };
/// drop((take(8, 8)?, take(16, 8)?));
/// assert_eq!(pool.stats().free_textures, 2);
///
/// // The window became 16 wide: the idle textures of the old size go in one call.
/// assert_eq!(pool.release_idle_size(8, 8), 8 * 8 * 4);
/// assert_eq!(pool.stats().free_textures, 1);
///
/// pool.clear();
/// assert_eq!(pool.stats().free_textures, 0);
/// pool.set_max_bytes(0);
/// drop(take(8, 8)?);
/// // Nothing may stay idle under a cap of zero bytes.
/// assert_eq!(pool.stats().free_textures, 0);
/// # Ok::<(), gust_wgpu::Error>(())
/// ```
///
/// [`HeadlessDevice::texture_pool`]: crate::HeadlessDevice::texture_pool
#[derive(Clone)]
pub struct TexturePool {
    shared: Arc<Shared>,
}

impl TexturePool {
    // One definition serves native and wasm32, where wgpu's types are not `Send` (see `BufferPool::new`).
    #[allow(clippy::arc_with_non_send_sync)]
    pub(crate) fn new() -> Self {
        Self {
            shared: Arc::new(Shared {
                state: Mutex::new(State {
                    free: HashMap::new(),
                    free_bytes: 0,
                    max_bytes: DEFAULT_TEXTURE_POOL_BYTES_MAX,
                    tick: 0,
                    stats: TexturePoolStats::default(),
                }),
            }),
        }
    }

    /// The counters now.
    pub fn stats(&self) -> TexturePoolStats {
        let state = self.shared.lock();
        TexturePoolStats {
            free_textures: state.free.values().map(Vec::len).sum(),
            free_bytes: state.free_bytes,
            max_bytes: state.max_bytes,
            ..state.stats
        }
    }

    /// Change the idle-bytes cap and drop idle textures down to it, least recently returned first.
    pub fn set_max_bytes(&self, bytes: u64) {
        let mut state = self.shared.lock();
        state.max_bytes = bytes;
        state.evict();
    }

    /// Drop every idle texture. Textures still handed out are unaffected and return to the (now empty) pool.
    pub fn clear(&self) {
        let mut state = self.shared.lock();
        state.free.clear();
        state.free_bytes = 0;
    }

    /// Drop every idle texture whose level 0 is `width` by `height`, whatever its format, layers or usage, and return
    /// the bytes released. This is the resize call: after a window change the old size's idle targets go in one call.
    ///
    /// It takes a size and not a key set because the caller knows the size that went away and cannot name the keys (a
    /// key is the format, the size, the mip levels, the layers and the usage bits of every texture ever taken at that
    /// size). Textures handed out at that size are not touched; each returns to the pool when its last holder drops
    /// (an [`OwnedTexture2d`](crate::OwnedTexture2d) or a prepared batch that binds it), so call this again after the
    /// last of them is gone if they should not stay idle.
    pub fn release_idle_size(&self, width: u32, height: u32) -> u64 {
        let mut state = self.shared.lock();
        let keys: Vec<TextureKey> = state
            .free
            .keys()
            .filter(|key| key.width == width && key.height == height)
            .copied()
            .collect();
        let mut released_bytes = 0;
        for key in keys {
            if let Some(list) = state.free.remove(&key) {
                released_bytes += key.bytes() * list.len() as u64;
                state.stats.released += list.len() as u64;
            }
        }
        state.free_bytes -= released_bytes;
        released_bytes
    }

    /// An idle texture of exactly this key with its default view and view cache, or `None` (counted as a miss).
    pub(crate) fn take_idle(&self, key: &TextureKey) -> Option<Allocation> {
        let mut state = self.shared.lock();
        let taken = state.free.get_mut(key).and_then(Vec::pop);
        if let Some(idle) = taken {
            if state.free.get(key).is_some_and(Vec::is_empty) {
                state.free.remove(key);
            }
            state.free_bytes -= key.bytes();
            state.stats.hits += 1;
            Some((idle.texture, idle.view, idle.subs))
        } else {
            state.stats.misses += 1;
            None
        }
    }

    /// A lease that returns `texture` (of `key`) to this pool when it drops. `zeroed` marks a fresh zeroed creation,
    /// which counts as such and in no other hand-out counter, and is discarded on drop instead of returned.
    pub(crate) fn lease(
        &self,
        key: TextureKey,
        allocation: Allocation,
        zeroed: bool,
    ) -> TextureLease {
        {
            let mut state = self.shared.lock();
            state.stats.outstanding += 1;
            state.stats.outstanding_bytes += key.bytes();
            if zeroed {
                state.stats.zeroed += 1;
            }
        }
        TextureLease {
            allocation,
            key,
            keep: !zeroed,
            pool: self.clone(),
        }
    }
}

impl std::fmt::Debug for TexturePool {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_tuple("TexturePool")
            .field(&self.stats())
            .finish()
    }
}

/// The right to an allocation of a [`TexturePool`]: dropping it puts the texture and its default view back. A
/// `GpuTexture2d` holds one behind an `Arc`, and so does every prepared batch that binds the texture, so the allocation
/// returns when the last of them is gone.
pub(crate) struct TextureLease {
    allocation: Allocation,
    key: TextureKey,
    /// Whether the texture goes back on the idle list when the lease drops: `false` for a zeroed hand-out, which is
    /// discarded instead.
    keep: bool,
    pool: TexturePool,
}

impl Drop for TextureLease {
    fn drop(&mut self) {
        let mut state = self.pool.shared.lock();
        state.stats.outstanding -= 1;
        state.stats.outstanding_bytes -= self.key.bytes();
        if self.keep {
            state.push(self.key, self.allocation.clone());
        } else {
            state.stats.discarded += 1;
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    //! The key's mip-level and layer fields, with the pool driven by raw wgpu textures (the live pool with a chain is
    //! `tests/texture_sub.rs`).

    use super::*;
    use crate::HeadlessDevice;

    fn raw(
        device: &HeadlessDevice,
        mips: u32,
        layers: u32,
        usage: wgpu::TextureUsages,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let texture = device
            .wgpu_device()
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("raw pooled"),
                size: wgpu::Extent3d {
                    width: 16,
                    height: 16,
                    depth_or_array_layers: layers,
                },
                mip_level_count: mips,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage,
                view_formats: &[],
            });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        (texture, view)
    }

    fn key(mips: u32, layers: u32, usage: wgpu::TextureUsages) -> TextureKey {
        TextureKey {
            format: wgpu::TextureFormat::Rgba16Float,
            width: 16,
            height: 16,
            mip_levels: mips,
            layers,
            usage: usage.bits(),
        }
    }

    /// Compares the keys of idle textures that differ from the request in exactly one of mip levels, layers and usage
    /// bits: none of them is taken, and the exact key is.
    #[test]
    fn mip_levels_and_layers_are_part_of_the_key() {
        let device = HeadlessDevice::new().expect("Vulkan adapter required");
        let pool = TexturePool::new();
        let usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
        let stored = key(3, 2, usage);
        let (texture, view) = raw(&device, 3, 2, usage);
        {
            let mut state = pool.shared.lock();
            state.push(stored, (texture, view, None));
        }
        // Levels 16x16, 8x8 and 4x4 at 8 bytes a texel, two layers.
        assert_eq!(stored.bytes(), (256 + 64 + 16) * 8 * 2);
        assert_eq!(pool.stats().free_bytes, stored.bytes());
        assert!(
            pool.take_idle(&key(2, 2, usage)).is_none(),
            "one level fewer"
        );
        assert!(
            pool.take_idle(&key(3, 1, usage)).is_none(),
            "one layer fewer"
        );
        assert!(
            pool.take_idle(&key(3, 2, usage | wgpu::TextureUsages::COPY_SRC))
                .is_none(),
            "one usage bit more"
        );
        assert!(pool.take_idle(&key(1, 1, usage)).is_none(), "a plain key");
        assert_eq!(pool.stats().hits, 0);
        assert!(pool.take_idle(&stored).is_some(), "the exact key");
        let stats = pool.stats();
        assert_eq!((stats.hits, stats.misses, stats.free_bytes), (1, 4, 0));
    }
}
