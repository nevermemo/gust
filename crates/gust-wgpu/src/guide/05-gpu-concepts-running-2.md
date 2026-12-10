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
`encode_batch` (or `encode_prepared`), and submitted once, with no wait. The second stage sees what the pass rendered,
and the pass sees what the first stage wrote, because wgpu orders the uses of a texture inside one encoder in the order
you record them. A `FrameRun::encode` (the frame of a `gpu_batch!`) is ordered against your own recordings in the same
encoder by call order, exactly like `encode_batch`. A kernel with a texture parameter is accepted by
`encode_dispatch_indirect` too (a texture has no length, so the indirect grid is independent of it; a staged graph
still refuses such a kernel). GUST makes no submission of its own in such a frame (`gust_submissions` does not
change). There is nothing to tell GUST about the pass. Inside one pass a texture can hold one role only (wgpu's usage rule): do not sample the texture
in the pass that renders into it.

A blended target is a case of the same rule: a pass that blends additively into an `R32Float` texture needs a device that
has the `FLOAT32_BLENDABLE` feature, which you request when you open the device you then adopt (`HeadlessDevice::adopt`).
A kernel of the same frame reads the blended result. `Rgba16Float` blends without a feature by wgpu's guaranteed table (not measured here).

**Uncleared textures.** A texture from `create_texture_2d` starts as zeros. Do not rely on that for a texture GUST did
not create for you fresh (an uncleared pooled one, `OwnedTexture2d::uncleared_on`, or an adopted one,
`HeadlessDevice::adopt_texture_2d`):
reading such a texture before writing it is a caller error, on the GPU and on the CPU twin alike, and the contents are
unspecified (D39). Write the texture, or clear it in a pass, before a stage reads it.

### Resident textures: the owned handle and the pool

`OwnedTexture2d<F>` (provisional) is the texture counterpart of `GpuVec`: it owns a `DeviceHandle`, so `read` and `write`
need no device argument, and its allocation comes from the device's `TexturePool` and goes back to it when the handle
drops. It is a `Resource` like `GpuTexture2d`, so a typed call takes `&owned`; `as_texture` is the inner `GpuTexture2d` and
`as_wgpu_view` is the view for a raw pass. `TextureOptions` (in `gust::texture`; `gust_wgpu::TextureOptions` is the same
type) carries the uses (a `TextureUse` converts into it), the mip levels and the array layers.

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

*Never `destroy` a pooled texture.* The texture that `OwnedTexture2d::as_wgpu_texture` returns belongs to the pool, and
an uncleared one goes back to the idle list when its last holder drops. Calling `destroy()` on it would put a destroyed
texture in the pool, and the next `uncleared_on` or `from_texels_on` of the same description would hand it out. Use the texture for raw
passes and copies only, as for the view. (An adopted texture is yours, and the adoption section below says what its
`destroy` must wait for.)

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
filtering sampler, and a sampler with a **linear mip filter** is refused in GUST's own words (`Error::TextureFilter`,
before wgpu's `create_bind_group` would refuse it). The layout is chosen per launch from the bound formats: a launch
whose sampled float textures are all 16-bit (`R16Float`, `Rg16Float`, `Rgba16Float`) filters linearly on every device,
default policy included (the kernel's second layout variant is built on the first such launch, or by `precompile`, and
kept; a launch of nearest samplers keeps the first layout). A launch that binds a 32-bit float texture beside them keeps
the refusal for a linear sampler, even one meant for the 16-bit texture; sample the two in separate kernels, or open the
device with `FeaturesPolicy::Adapter`. `capture` judges a call as the launch does.
`SamplerOptions::mip_filter` is read only by a pass of yours that samples the whole chain through
`GpuSampler::as_wgpu_sampler`; a kernel's `sample` has no level of detail. Use an `Rgba16Float` chain where you want a
trilinear read on every device.

*The twin.* `CpuDevice::texture_2d_set` makes a `CpuTexture2dSet`, one plain `CpuTexture2d` per (level, layer) with its
own size; `level`, `layer` and `sub` give the cell to pass to a kernel (an `Option`: `None` is the GPU's
`TextureSubresource`). The set itself is not a resource, which is the twin of the refusal to bind a whole chain. Limits of
the twin: at most 256 layers; the mip filter changes nothing and there is no level of detail; a `Rgba16Float` store
rounds to nearest even. The GPU's store need not: on the RTX 5090 (Vulkan) `tests/texture_sub.rs` found every measured
channel (64 of 64, 16 of 16 and 4 of 4, on levels 1 to 3) equal to round toward zero, and nearest even on only 28, 10 and
4 of them. That is a D39 ledger row, a limitation and never a gate. The Radeon 890M, lavapipe and the browser are not
measured.

The evidence is from the RTX 5090 (builder-reported); the lavapipe half is from the continuous-integration run of the
spike's probe (T4's own tests run on lavapipe in the merge's CI run), and the Radeon 890M and the browser halves are owed
(D341).

### Regions, and a read in your own encoder

`write_texture` and `read_texture` take a whole texture. For a part of one, `HeadlessDevice::write_texture_region`,
`read_texture_region` and `read_texture_region_async` (provisional) take a `GpuSubTexture2d`, an origin and a size, both
`(x, y)` pairs in texels of that level. `texture.sub(0, 0)?` is the whole texture when it has one level and one layer;
for a chain or an array it is `level(k)`, `layer(i)` or `sub(level, layer)`, and the region is checked against that
level's own size. Texels travel row-major over the region (`texels[y * width + x]` of the region). A region that is empty
or not inside the level, or a slice of the wrong length, is `Error::TextureSize`; a texture without `COPY_DST` (for a
write) or `COPY_SRC` (for a read) is `Error::TextureCopyUsage`, which only an adopted texture can be. The other texels
are untouched. A write is a `Queue::write_texture` and makes no GUST submission; a blocking read is one.

*A host write lands before the whole next submission.* `write_texture`, `write_subtexture` and `write_texture_region`
(and so `OwnedTexture2d::write` and `from_texels_on`) are `Queue::write_texture` calls, not commands in an encoder.
They are ordered after every earlier submission and before the next one, whatever you recorded before them. A kernel
that you recorded earlier into an encoder you have not yet submitted therefore sees the new data, not the old: GUST has
no host texture write that is ordered inside an encoder. The safe pattern is to submit what must see the old texels
first, and then write; or to write a second texture (a ping-pong pair) and let each recording bind its own; or to
write before you record anything that reads the texture; or to record your own `copy_buffer_to_texture` in the encoder.

A texture-to-buffer copy needs each row of the staging buffer padded to a multiple of 256 bytes. GUST pads the staging
rows and takes the padding out again, so a row of 252, 256 or 260 bytes reads back alike. Every host texture read now
stages through the same pool as a buffer read (`buffer_pool_stats`): the staging buffer is taken from the pool and goes
back when the read has finished. A read whose staging class is above 64 MiB is the exception, as for a staged graph: it
gets an exact fresh buffer that the pool never counts.

To read inside a frame, `encode_read_texture(&mut encoder, &sub, origin, size)` records the copy into **your** encoder, after
whatever the encoder already holds (a GUST batch from `encode_batch`, a pass of your own), and makes no submission.
It returns an `EncodedTextureRead`, whose only method is `submitted`, in the shape of `encode_batch_read`. After your
`queue.submit`, call `submitted(&index)` on it, which gives the `PendingTextureRead`; then `wait(&device)` (native) or
await `finish(&device)`. A read recorded after a kernel of the same encoder sees that kernel's writes; one recorded
before it sees the old texels. An `EncodedTextureRead` dropped before `submitted` retires its staging buffer instead of
returning it to the pool (`PoolStats::retired`), because your encoder still copies into it. The read holds the lease of a
pooled texture until it finishes, so dropping the `OwnedTexture2d` before your submission cannot hand its allocation to
a new owner whose texels the copy would then read.

```rust,no_run
use gust::texture::{R32Uint, TextureUse};
use gust_wgpu::{HeadlessDevice, wgpu};

# fn main() -> Result<(), gust_wgpu::Error> {
let device = HeadlessDevice::new()?;
let texture = device.create_texture_2d::<R32Uint>(8, 4, TextureUse::SAMPLED)?;
let whole = texture.sub(0, 0)?;
device.write_texture_region(&whole, (2, 1), (3, 2), &[1, 2, 3, 4, 5, 6])?;
assert_eq!(device.read_texture_region(&whole, (3, 1), (1, 2))?, [2, 5]);

// The same read inside a frame of your own: no GUST submission.
let mut encoder = device
    .wgpu_device()
    .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
let pending = device.encode_read_texture(&mut encoder, &whole, (2, 1), (3, 2))?;
let index = device.wgpu_queue().submit([encoder.finish()]);
assert_eq!(pending.submitted(&index).wait(&device)?, [1, 2, 3, 4, 5, 6]);
# Ok(())
# }
```

The CPU twin has `CpuTexture2d::write_region` and `read_region` with the same origin, size and row-major order (a
region outside the texture is `Error::TextureCoordinate` there, a zero side `Error::TextureSize`, a slice of the wrong
length `Error::TextureLength`). The evidence is from
the RTX 5090 (builder-reported); the Radeon 890M and browser halves are owed (D341).

### A texture your renderer made: adoption

A surface texture, or a target your renderer creates itself, is not GUST's to create. Today `F` must be a format GUST has. The usual surface formats
(`Bgra8Unorm`, `Rgba8Unorm` and their sRGB forms) are not, so a surface texture adopts only when its format is one of
GUST's (for example `Rgba16Float`, where the surface offers it); the others are refused as `format`. A target your
renderer creates in a GUST format adopts. `HeadlessDevice::adopt_texture_2d::<F>`
(provisional) wraps a `wgpu::Texture` you made as a `GpuTexture2d<F>`, so a kernel can sample it, load from it or store
into it, in the same encoder as your own passes, with no copy and no submission of GUST's own. The wrapper holds a clone
of the wgpu handle and never puts the texture in the pool. It refuses, before the view is made, a texture whose format is
not `F`'s, that is not 2-D, that has more than one sample, mip level or array layer, that is larger than the device's
`max_texture_dimension_2d`, or that has none of `TEXTURE_BINDING`, `STORAGE_BINDING` and `RENDER_ATTACHMENT` (the three
become `SAMPLED`, `STORAGE` and `TARGET`). Each refusal is `Error::TextureAdoption` and names its check. A refusal drops
the texture you passed, so clone the handle first if you still need it.

```rust,no_run
use gust::texture::R32Float;
use gust_wgpu::{HeadlessDevice, wgpu};

# fn frame(device: &HeadlessDevice, target: wgpu::Texture) -> Result<(), gust_wgpu::Error> {
// `target` was created by the wgpu device `device` wraps, with STORAGE_BINDING | TEXTURE_BINDING.
let adopted = device.adopt_texture_2d::<R32Float>(target)?;
// Bind `&adopted` in an `encode_batch` call as for any texture; `adopted.as_wgpu_view()` is the view for your pass.
# let _ = adopted;
# Ok(())
# }
```

*Your duties.* Do not `destroy` the texture, or present a surface texture, while GUST can still use it (a job not yet
submitted, or a `PreparedBatch` that binds it); that is a wgpu validation error, not an `Error` of GUST's. A
`PreparedBatch` binds the texture for its whole life, so adopt a surface texture each frame and bind it with
`encode_batch`, not with a prepared batch kept across frames.

*The precondition.* **The texture must come from the device the `HeadlessDevice` wraps** (the one `wgpu_device()`
returns; after `HeadlessDevice::adopt`, the device you shared). A `wgpu::Texture` does not name its device, so GUST
cannot check; the sibling rule for the instance is the same. Observed on the RTX 5090 with a texture of a second device of the same adapter: adoption succeeds
and `encode_batch` then panics inside wgpu's default error handler, from `create_bind_group`, with a validation error
that the devices do not match. A texture of another instance was not tried.

*The copy usages.* A texture without `COPY_SRC` adopts, and `read_texture` of it is `Error::TextureCopyUsage`; the same
holds for `COPY_DST` and `write_texture`. Kernels need neither. *Contents.* Whatever your renderer left: write before
you read (D39).

*The twin.* The CPU twin has no adopted texture. The data belongs to your renderer, so mirror it on the host with a twin
texture of your own; GUST makes no twin claim about an adopted one. The evidence is from the RTX 5090 only; the 890M and
the browser are owed.

*One level, one layer.* An adopted texture has one mip level and one layer; its `level(0)` is the texture itself.

## Workgroup memory and barriers (G6)

A kernel with workgroup memory has no CPU twin, so its evidence is the GPU run against an independent host reference.
`reduce` and `scan` below chain passes: each pass leaves one value per tile, and the next pass works on those, until
one tile is left (the sum) or the offsets are added back (the scan). Both use `Independent` for the buffers that are
shorter than the pass has invocations, and the program checks sizes below, at and above the tile of 64, ones that are
not a multiple of it, and 100 000, where three levels are needed.

```rust,no_run
