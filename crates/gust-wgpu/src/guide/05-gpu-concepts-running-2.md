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

Three formats allow sampled and render-target uses only (provisional):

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
not create for you fresh (a pooled or adopted one, later slices): reading such a texture before writing it is a caller
error, on the GPU and on the CPU twin alike, and the contents are unspecified (D39). Write the texture, or clear it in a
pass, before a stage reads it.

## Workgroup memory and barriers (G6)

A kernel with workgroup memory has no CPU twin, so its evidence is the GPU run against an independent host reference.
`reduce` and `scan` below chain passes: each pass leaves one value per tile, and the next pass works on those, until
one tile is left (the sum) or the offsets are added back (the scan). Both use `Independent` for the buffers that are
shorter than the pass has invocations, and the program checks sizes below, at and above the tile of 64, ones that are
not a multiple of it, and 100 000, where three levels are needed.

```rust,no_run
