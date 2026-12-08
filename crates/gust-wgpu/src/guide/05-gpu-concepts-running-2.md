```

The staged graph refuses kernels with a texture or sampler parameter, binding one texture to two parameters is refused,
and a `pixel` call is one render pass of its own, in batch order.

### One texture in three roles, and the order of a frame

A texture made with `TextureUse::SAMPLED | TextureUse::STORAGE | TextureUse::TARGET` can be written by a kernel, sampled
by a render pass of your own and rendered into by that pass, in one frame, with no copy. `GpuTexture2d::as_wgpu_view`
(provisional) is the view your pass binds: as a sampled texture it needs `SAMPLED`, as a colour attachment `TARGET`. The
formats that allow all three on one texture on a default device, by wgpu's guaranteed table:

| Format | Kernel access | Evidence in this repository |
| --- | --- | --- |
| `R32Float` | read-write storage (`StorageTexture2D`), sampled `load` | RTX 5090, Vulkan (builder-reported) |
| `R32Uint` | read-write storage, sampled `load`: the index grid | RTX 5090, Vulkan (builder-reported) |
| `Rgba32Float` | write-only store (`WriteTexture2D`), sampled `load` | RTX 5090, Vulkan (builder-reported) |

`Rgba16Float` also allows the three uses (write-only storage). A wide format has no read-write storage here, so a
stencil step reads one texture and writes the other: a ping-pong pair. `DoubleBuffer` and `PairedBatch` take textures as
they take buffers. The evidence above is from the RTX 5090 only. The Radeon 890M and the browser are owed.

**The order contract.** On the encode paths (`encode_batch`, `encode_prepared`, `encode_dispatch_indirect`) GUST tracks
nothing across calls and reorders nothing. The caller's encoder order is the dependency order. A frame such as "GUST
stage, your render pass using the texture, GUST stage" is recorded into one encoder, with the two GUST stages through
`encode_batch` (or `encode_prepared`), and submitted once, with no wait. The second stage sees what the pass rendered, and
the pass sees what the first stage wrote, because wgpu orders the uses of a texture inside one encoder in the order you
record them. A kernel with a texture parameter is refused by `encode_dispatch_indirect` today
(`Error::UnsupportedParameter`), so a texture frame uses `encode_batch` or `encode_prepared`. GUST makes no submission of its own in such a frame (`gust_submissions` does not change). There is nothing to
tell GUST about the pass. Inside one pass a texture can hold one role only (wgpu's usage rule): do not sample the texture
in the pass that renders into it.

A blended target is a case of the same rule: a pass that blends additively into an `R32Float` texture needs a device that
has the `FLOAT32_BLENDABLE` feature, which you request when you open the device you then adopt (`HeadlessDevice::adopt`).
A kernel of the same frame reads the blended result. `Rgba16Float` blends without a feature by wgpu's guaranteed table (not measured here).

**Uncleared textures.** A texture from `create_texture_2d` starts as zeros. Do not rely on that for a texture GUST did
not create for you fresh (an uncleared pooled one, `OwnedTexture2d::uncleared_on`, or an adopted one, a later slice):
reading such a texture before writing it is a caller error, on the GPU and on the CPU twin alike, and the contents are
unspecified (D39). Write the texture, or clear it in a pass, before a stage reads it.

### Resident textures: the owned handle and the pool

`OwnedTexture2d<F>` (provisional) is the texture counterpart of `GpuVec`: it owns a `DeviceHandle`, so `read` and `write`
need no device argument, and its allocation comes from the device's `TexturePool` and goes back to it when the handle
drops. It is a `Resource` like `GpuTexture2d`, so a typed call takes `&owned`; `as_texture` is the inner `GpuTexture2d` and
`as_wgpu_view` is the view for a raw pass. `TextureOptions` (in `gust::texture`; `gust_wgpu::TextureOptions` is the same
type) carries the uses (a `TextureUse` converts into it), the mip levels and the array layers.

```rust
use gust::TextureUse;
use gust::texture::Rgba16Float;
use gust_wgpu::{DeviceHandle, HeadlessDevice, OwnedTexture2d};

# fn main() -> Result<(), gust_wgpu::Error> {
let device = DeviceHandle::new(HeadlessDevice::new()?);
let uses = TextureUse::SAMPLED | TextureUse::STORAGE | TextureUse::TARGET;

// A transient target: taken at the start of the frame, returned when it drops.
let target = OwnedTexture2d::<Rgba16Float>::uncleared_on(&device, 64, 32, uses)?;
// ... a kernel stores every texel, a raw pass renders into it, a kernel reads it ...
drop(target);

// The same key comes back out of the pool (one allocation per frame is gone).
let _again = OwnedTexture2d::<Rgba16Float>::uncleared_on(&device, 64, 32, uses)?;
assert_eq!(device.texture_pool().stats().hits, 1);
# Ok(())
# }
```

*The pool.* Idle textures are matched by their whole description (format, width, height, mip levels, layers and usage
bits); there is no rounding up. Idle bytes are capped (1 GiB by default, `set_max_bytes`), and the least recently
returned texture goes first. `clear` drops every idle texture; `TexturePoolStats` has the counters (`hits`, `misses`,
`zeroed`, `discarded`, `returned`, `evicted`, `released`, idle and outstanding counts and bytes).

*Zeroed and uncleared.* The pool serves **uncleared** textures only. `zeroed_on` is always a fresh creation (wgpu
zero-fills it): it never takes an idle texture and is never recycled, and it is not kept when it drops (it is discarded
and counted in `discarded`), so zeroed-only use never fills the idle list. Clearing a
recycled texture was measured (a render-pass clear, `clear_texture`, a host upload) and none passed the spike's
pre-registered rule against creating a fresh one, so the pool offers none. **Reading an uncleared texture before writing it is a caller error on both sides, and its
contents are unspecified (D39):** on the GPU it holds the previous owner's data or zeros, and the CPU twin gives zeros
(`CpuDevice::texture_2d_uncleared`) or, when you ask for the twin-only `texture_2d_poisoned`, a value of your choice (a NaN pattern for
a float, a fixed word for an integer) so a read before a write shows in a twin test. A test that passes on the twin
with zeros proves nothing about it.

*No hidden submission.* No hand-out and no return makes a submission of GUST's own (`gust_submissions` does not change),
so they are safe inside a frame you record into one encoder. `from_texels_on` writes through the queue, which is not a
GUST submission either. A `read` is one submission, like every readback.

*The lease across a raw pass.* The pool hands a texture out again only when the last holder of its lease has dropped:
the `OwnedTexture2d`, every `PreparedBatch` that binds it (a prepared batch holds the lease of each pooled texture it
names, so a batch that can still run the texture keeps it out of the idle list, and the batch's own reads and writes are
safe), and every `EncodedJob` (from `encode_batch`, `encode_prepared` and `PairedBatch::encode`) that binds it, which
passes the lease on to the `WgpuJob` that `submitted` returns and so holds it until that job is dropped. The lease is
held from the encode call, so dropping your `OwnedTexture2d` after `encode_batch` is safe while you keep the job. A
command you record into your own encoder through `as_wgpu_view` is not such a holder, and GUST cannot see it:
**keep the `OwnedTexture2d` alive until you have submitted that encoder.** A texture that a submitted, unfinished batch
still reads is safe to drop: wgpu keeps it alive for the submission, and the next owner's commands are ordered after it on the queue.

*Resize.* After the window changes size, `texture_pool().release_idle_size(old_width, old_height)` drops every idle
texture of the old size in one call, whatever its format or usage, and returns the bytes released. Textures still handed
out are untouched (they return to the idle list when their last holder drops, so call it again after the last one if
they should not stay). It takes a size, not a key set, because the caller knows the size that went away and cannot name
the keys of every texture that was taken at it.

The evidence is from the RTX 5090 (builder-reported); the Radeon 890M and the browser halves are owed. Spike P1
measured the pool's host-time gain on the RTX 5090 only.

### Mip levels and array layers: one sub-resource at a time

A texture made with `TextureOptions::with_mip_levels(n)` or `with_layers(n)` (provisional) holds many images of one
format. GUST binds, writes and reads **one of them at a time**: `texture.level(k)`, `texture.layer(i)` and
`texture.sub(level, layer)` return a `GpuSubTexture2d`, a borrowed value that is a texture resource wherever a kernel
declares a `Texture2D`, `StorageTexture2D` or `WriteTexture2D` parameter. Its size is the level's own
(`max(1, width >> level)` by `max(1, height >> level)`), so `width()` and `height()` in the kernel are that level's, and
`load`, `store` and `sample` address that level only (`sample` reads level 0 of what it is given, which is the level).
The kernel dialect did not change.

```rust,no_run
use gust::texture::{R32Float, TextureOptions, TextureUse};
use gust_wgpu::{DeviceHandle, HeadlessDevice, OwnedTexture2d};

# fn main() -> Result<(), gust_wgpu::Error> {
let device = DeviceHandle::new(HeadlessDevice::new()?);
let uses = TextureUse::SAMPLED | TextureUse::STORAGE;
let options = TextureOptions::new().with_uses(uses).with_mip_levels(3);
let chain = OwnedTexture2d::<R32Float>::zeroed_on(&device, 16, 16, options)?;
let level = chain.level(2)?; // 4 by 4
device.write_subtexture(&level, &[1.0; 16])?;
assert_eq!(device.read_subtexture(&level)?, [1.0; 16]);
# Ok(())
# }
```

*A whole chain or array does not bind.* A texture with more than one level or layer bound as a whole, and
`write_texture`, `read_texture`, `read_texture_async` and `from_texels_on` on it, are `Error::TextureSubresource`: its
default wgpu view is another dimension (`D2Array` for layers) than the layout asks for, and "level 0 of layer 0" would
be a silent choice. A `level` or `layer` out of range is the same error. A texture with one level and one layer has one
sub-resource, `sub(0, 0)`, which is the texture itself (the same view, the same identity). Creation with zero levels,
more levels than `full_mip_levels(width, height)`, zero layers or more layers than the device allows is refused before
the pool is touched.

*Aliasing: the identity is (texture, level, layer).* Two bindings of one call alias when they name the same texture,
level and layer and one of them writes:

| Binding pair in one call | Result |
| --- | --- |
| the same sub-resource twice, one or both storage | `Error::AliasedBinding`, naming both parameters |
| the same sub-resource sampled twice | accepted |
| level `k` sampled, level `k + 1` of the same layer storage | accepted |
| layer 0 sampled, layer 1 storage, same level | accepted |
| a plain texture and its own `level(0)` or `sub(0, 0)`, one a write | `Error::AliasedBinding` |
| a sub-resource of another texture, any access | accepted |

Several dispatches of one `grid` batch that read the level a dispatch before wrote record **one compute pass**, and
wgpu orders them inside it, so a downsample chain is one batch of dependent dispatches. In a kernel that binds a level
read-write, let each invocation touch only its own texels; the order of invocations is not defined.

*The pool and the lease.* The pool key has a field for the levels and one for the layers and matches exactly, a
recycled chain is the same allocation, and the one-level views of its sub-resources are kept with it, so `level(k)`
gives the same view object every time (a prepared batch reuses its bind group only when consecutive launches name the
same views). Pool bytes count every level and layer. A prepared batch or an encoded job that binds a level holds the
chain's lease, like a whole texture.

*Your own raw pass over a level or a layer (wgpu's rules, not GUST's).* `GpuSubTexture2d::as_wgpu_view` is a one-level,
one-layer `D2` view of exactly that sub-resource: it is attachment-legal (a render pass may draw into it), and it is
what a storage or sampled binding of your own wants. The default view of the whole chain (`as_wgpu_view` of the
texture) has every level and, for layers, is `D2Array`. GUST checks nothing about a pass of yours. wgpu's usage rules
hold in it: one pass cannot sample the whole chain and render into one of its levels (the same subresource in two
usages), and a texture must have the use the pass makes of it (`TextureUse::TARGET` for an attachment). Keep the texture
alive until you submit your encoder. A raw pass that samples the whole chain after GUST's compute passes in the same
encoder is fine; that is the usual way to use a chain the kernels filled.

*`R32Float` filtering.* Without the device feature `float32-filterable`, an `R32Float` chain cannot be sampled by a
filtering sampler, and a sampler with a **linear mip filter** is refused on the non-filtering layout in GUST's own words
(`Error::TextureFilter`, before wgpu's `create_bind_group` would refuse it). `SamplerOptions::mip_filter` is read only by
a pass of yours that samples the whole chain through `GpuSampler::as_wgpu_sampler`; a kernel's `sample` has no level of
detail. Use an `Rgba16Float` chain where you want a trilinear read on every device.

*The twin.* `CpuDevice::texture_2d_set` makes a `CpuTexture2dSet`, one plain `CpuTexture2d` per (level, layer) with its
own size; `level`, `layer` and `sub` give the cell to pass to a kernel (an `Option`: `None` is the GPU's
`TextureSubresource`). The set itself is not a resource, which is the twin of the refusal to bind a whole chain. Limits of
the twin: at most 256 layers; the mip filter changes nothing and there is no level of detail; a `Rgba16Float` store
rounds to nearest even, which is not a promise about the GPU's own rounding (a D39 ledger row, measured, never a gate).

The evidence is from the RTX 5090 (builder-reported); the lavapipe half is from the continuous-integration run of the
spike's probe, and the Radeon 890M and the browser halves are owed (D341).

## Workgroup memory and barriers (G6)

A kernel with workgroup memory has no CPU twin, so its evidence is the GPU run against an independent host reference.
`reduce` and `scan` below chain passes: each pass leaves one value per tile, and the next pass works on those, until
one tile is left (the sum) or the offsets are added back (the scan). Both use `Independent` for the buffers that are
shorter than the pass has invocations, and the program checks sizes below, at and above the tile of 64, ones that are
not a multiple of it, and 100 000, where three levels are needed.

```rust,no_run
