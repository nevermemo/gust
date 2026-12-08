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

Three formats allow sampled and render-target uses only (two of them, `Rg16Float` and `R16Uint`, are new and
provisional):

| Format | Kernel access | Evidence in this repository |
| --- | --- | --- |
| `R16Float` | sampled `load` and nearest `sample`; no storage | RTX 5090, Vulkan (builder-reported) |
| `Rg16Float` | sampled `load` and nearest `sample`; no storage | RTX 5090, Vulkan (builder-reported) |
| `R16Uint` | sampled `load` only (an integer is never filtered); no storage | RTX 5090, Vulkan (builder-reported) |

**A kernel cannot write `R16Float`, `Rg16Float` or `R16Uint` on core WebGPU.** Neither `WriteTexture2D` nor
`StorageTexture2D` accepts them: the macro refuses the spelling with GUST-E0731 before the Slang compiler runs. The
portable choices for a texture a kernel writes are `R32Float`, `Rg32Float`, `Rgba16Float` and `R32Uint`; for an index
grid the simulation writes, use `R32Uint`. `R16Uint` holds 16 bits: a host write of a value above 65535 keeps the low 16
bits (outside the domain, D39), and the CPU twin does the same. `R16Uint` is not filterable and not blendable.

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
`as_wgpu_view` is the view for a raw pass. `TextureOptions` carries the uses today (a `TextureUse` converts into it) and
will carry mip levels and layers later.

```rust,no_run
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

## Workgroup memory and barriers (G6)

A kernel with workgroup memory has no CPU twin, so its evidence is the GPU run against an independent host reference.
`reduce` and `scan` below chain passes: each pass leaves one value per tile, and the next pass works on those, until
one tile is left (the sum) or the offsets are added back (the scan). Both use `Independent` for the buffers that are
shorter than the pass has invocations, and the program checks sizes below, at and above the tile of 64, ones that are
not a multiple of it, and 100 000, where three levels are needed.

```rust,no_run
