//! The hand-outs of pooled textures (slice m15.texpool): how a device takes a texture from its
//! [`TexturePool`](crate::TexturePool) and puts the lease on it. [`OwnedTexture2d`](super::OwnedTexture2d) is the
//! public face of this; the textures themselves are `GpuTexture2d` values with a lease.
//!
//! - **Uncleared**: an idle texture of the same key is taken, or a fresh one is made when there is none. A fresh one
//!   reads as zero (wgpu's guarantee); a recycled one holds what its previous owner left. Reading it before writing
//!   it is a caller error.
//! - **Zeroed**: always a fresh creation. It never takes an idle texture and is never recycled: when its last holder
//!   drops it is discarded (`TexturePoolStats::discarded`) and never goes on the idle list.
//!
//! Neither makes a submission of GUST's own.

use std::marker::PhantomData;
use std::sync::Arc;

use gust::texture::{TextureFormat, TextureOptions};

use super::{GpuTexture2d, wgpu_usages};
use crate::pool::TextureKey;
use crate::{Error, HeadlessDevice};

/// How a pooled texture starts.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Start {
    /// Zero everywhere: a fresh creation, never a recycled allocation.
    Zeroed,
    /// Not cleared: a recycled allocation holds its previous contents, a fresh one reads as zero.
    Uncleared,
}

impl HeadlessDevice {
    /// A texture of format `F` with a lease on the device's texture pool. The checks are those of
    /// [`create_texture_2d`](Self::create_texture_2d), and they come before the pool is touched.
    #[allow(
        clippy::arc_with_non_send_sync,
        reason = "one definition for native and wasm32, where wgpu's types are not `Send`"
    )]
    pub(crate) fn pooled_texture_2d<F: TextureFormat>(
        &self,
        width: u32,
        height: u32,
        options: TextureOptions,
        start: Start,
    ) -> Result<GpuTexture2d<F>, Error> {
        let format = self.check_texture_request::<F>(width, height, &options)?;
        let key = TextureKey::new(
            format,
            width,
            height,
            options.mip_levels(),
            options.layers(),
            wgpu_usages(options.uses()),
        );
        let recycled = match start {
            Start::Uncleared => self.textures.take_idle(&key),
            Start::Zeroed => None,
        };
        let allocation = match recycled {
            Some(found) => found,
            None => self.new_wgpu_texture(&key)?,
        };
        let lease = self
            .textures
            .lease(key, allocation.clone(), start == Start::Zeroed);
        let (raw, view, subs) = allocation;
        Ok(GpuTexture2d {
            raw,
            view,
            width,
            height,
            mip_levels: options.mip_levels(),
            layers: options.layers(),
            uses: options.uses(),
            device_id: self.id,
            subs,
            lease: Some(Arc::new(lease)),
            format: PhantomData,
        })
    }

    /// This device's texture pool: its counters ([`TexturePool::stats`](crate::TexturePool::stats)), its idle-bytes cap,
    /// `clear`, and the resize call ([`release_idle_size`](crate::TexturePool::release_idle_size)). It belongs to the
    /// device and shares nothing with [`buffer_pool`](Self::buffer_pool). Provisional (D344).
    pub const fn texture_pool(&self) -> &crate::TexturePool {
        &self.textures
    }
}
