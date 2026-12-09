//! The textures fixture on the CPU twin (roadmap MX, slice mx.t3; Unit tier, no adapter, no slangc).
//!
//! `tests/fixtures/textures.rs` is the module of the golden `textures.slang`. Including it here compiles its expansion
//! with rustc, which the string tests of the macro cannot do: the typed calls with their `Kind` and sampler bounds, the
//! shadow `Texture2D` / `StorageTexture2D` / `WriteTexture2D` views and the twin that runs the body. Each kernel runs
//! on the twin and every texel is compared with a value worked by hand below (all of them are exactly representable,
//! so the comparison is exact). The twin is never GPU evidence.
//!
//! Every dispatch is larger than the texture it writes (the fixture's kernels guard against the texture's size), which
//! is what a dispatch of whole workgroups over a texture of any size does.

// The sub-resource tests below walk several host arrays by one index, as the kernels do.
#![allow(clippy::needless_range_loop)]

include!("../../../tests/fixtures/textures.rs");

use gust::Extent;
use gust::cpu::CpuDevice;
use gust::math::{IVec2, UVec4, Vec2};
use gust::texture::{
    Address, Filter, R32Float, R32Uint, Rg32Float, Rg32Sint, Rg32Uint, Rgba32Float, Rgba32Uint,
    SamplerOptions, TextureUse,
};

/// A storage texture read and written in place (`invert`): `value = 1 - value` on a 3 by 2 texture, dispatched over
/// 4 by 4 invocations.
///
/// `1 - 0.25 = 0.75`, `1 - 0.5 = 0.5`, `1 - 1 = 0`, `1 - 0 = 1`, `1 - 2 = -1`, `1 - (-1) = 2`.
#[test]
fn a_storage_texture_is_loaded_and_stored_in_place() {
    let device = CpuDevice::new();
    let image = device
        .texture_2d::<R32Float>(3, 2, TextureUse::STORAGE)
        .unwrap();
    image.write(&[0.25, 0.5, 1.0, 0.0, 2.0, -1.0]).unwrap();
    textures::invert::dispatch_extent(&device, Extent::new(4, 4, 1), &image)
        .expect("the twin of `invert` refused the call");
    assert_eq!(image.read(), [0.75, 0.5, 0.0, 1.0, -1.0, 2.0]);
}

/// A 16-bit float texture keeps what `f16` can hold: a write and a store round to nearest even, a representable value
/// (here halves, a subnormal and the largest finite `f16`) is exact, and a value past the range is an infinity.
#[test]
fn a_sixteen_bit_float_texture_holds_the_f16_form_of_what_it_is_given() {
    use gust::texture::{R16Float, Rgba16Float};

    let device = CpuDevice::new();
    let one = device
        .texture_2d::<R16Float>(2, 2, TextureUse::SAMPLED)
        .unwrap();
    one.write(&[0.5, -2.0, 0.1, 65504.0]).unwrap();
    assert_eq!(one.read(), [0.5, -2.0, 0.099_975_586, 65504.0]);
    one.store(0, 0, 1.0 + 2.0_f32.powi(-11)).unwrap();
    one.store(1, 0, 1.0e6).unwrap();
    assert_eq!(one.load(0, 0).unwrap(), 1.0);
    assert_eq!(one.load(1, 0).unwrap(), f32::INFINITY);

    let four = device
        .texture_2d::<Rgba16Float>(1, 1, TextureUse::SAMPLED)
        .unwrap();
    four.write(&[gust::math::Vec4::new(0.25, 2.0_f32.powi(-24), 0.1, -0.0)])
        .unwrap();
    let texel = four.read()[0];
    assert_eq!(
        (texel.x, texel.y, texel.z, texel.w.to_bits()),
        (0.25, 2.0_f32.powi(-24), 0.099_975_586, (-0.0_f32).to_bits())
    );
}

/// `R16Float` has no storage use in GUST, on the twin as on the GPU: `STORAGE` is `Error::TextureUse`, sampled and a
/// render target are fine, and `Rgba16Float` takes all three.
#[test]
fn a_sixteen_bit_texture_has_the_uses_the_gpu_has() {
    use gust::cpu::Error;
    use gust::texture::{R16Float, Rgba16Float};

    let device = CpuDevice::new();
    let refused = device.texture_2d::<R16Float>(1, 1, TextureUse::STORAGE);
    assert!(matches!(refused, Err(Error::TextureUse { .. })));
    let refused = device.texture_2d::<R16Float>(1, 1, TextureUse::SAMPLED | TextureUse::STORAGE);
    assert!(matches!(refused, Err(Error::TextureUse { .. })));
    assert!(
        device
            .texture_2d::<R16Float>(1, 1, TextureUse::SAMPLED | TextureUse::TARGET)
            .is_ok()
    );
    let all = TextureUse::SAMPLED | TextureUse::STORAGE | TextureUse::TARGET;
    assert!(device.texture_2d::<Rgba16Float>(1, 1, all).is_ok());
}

/// `Rg16Float` and `R16Uint` on the twin (m15.fmt16b): the f16 edge pairs hold their `f16` form, `R16Uint` keeps the low
/// 16 bits of a value above 65535 (D39), and neither takes `STORAGE`.
#[test]
fn rg16_float_and_r16_uint_hold_their_sixteen_bit_forms_and_have_no_storage_use() {
    use gust::cpu::Error;
    use gust::texture::{R16Uint, Rg16Float};

    let device = CpuDevice::new();
    let pairs = device
        .texture_2d::<Rg16Float>(2, 2, TextureUse::SAMPLED)
        .unwrap();
    pairs
        .write(&[
            Vec2::new(0.5, -2.0),
            Vec2::new(0.1, 65504.0),
            Vec2::new(2.0_f32.powi(-24), 1.0e6),
            Vec2::new(-1.0e6, -0.0),
        ])
        .unwrap();
    let back = pairs.read();
    assert_eq!((back[0].x, back[0].y), (0.5, -2.0));
    assert_eq!((back[1].x, back[1].y), (0.099_975_586, 65504.0));
    assert_eq!((back[2].x, back[2].y), (2.0_f32.powi(-24), f32::INFINITY));
    assert_eq!(
        (back[3].x, back[3].y.to_bits()),
        (f32::NEG_INFINITY, (-0.0_f32).to_bits())
    );

    let words = device
        .texture_2d::<R16Uint>(3, 2, TextureUse::SAMPLED)
        .unwrap();
    words.write(&[0, 1, 255, 256, 65534, 65535]).unwrap();
    assert_eq!(words.read(), [0, 1, 255, 256, 65534, 65535]);
    words
        .write(&[65536, 65537, 0x0001_0100, 7, 70000, 0xFFFF_FFFF])
        .unwrap();
    assert_eq!(words.read(), [0, 1, 0x0100, 7, 70000 & 0xFFFF, 0xFFFF]);
    words.store(0, 0, 0x0002_0003).unwrap();
    assert_eq!(words.load(0, 0).unwrap(), 3);

    for uses in [
        TextureUse::STORAGE,
        TextureUse::SAMPLED | TextureUse::STORAGE,
    ] {
        assert!(matches!(
            device.texture_2d::<Rg16Float>(1, 1, uses),
            Err(Error::TextureUse { .. })
        ));
        assert!(matches!(
            device.texture_2d::<R16Uint>(1, 1, uses),
            Err(Error::TextureUse { .. })
        ));
    }
    let both = TextureUse::SAMPLED | TextureUse::TARGET;
    assert!(device.texture_2d::<Rg16Float>(1, 1, both).is_ok());
    assert!(device.texture_2d::<R16Uint>(1, 1, both).is_ok());
}

/// A write-only texture of each of three formats (`write_uints`), 3 by 2, dispatched over 4 by 4 invocations: the
/// texel `(x, y)` of `one` is `x`, of `two` is `(x, y)` and of `four` is `(x, y, 3, 4)`, row-major.
#[test]
fn a_write_only_texture_is_stored_texel_by_texel() {
    let device = CpuDevice::new();
    let one = device
        .texture_2d::<R32Uint>(3, 2, TextureUse::STORAGE)
        .unwrap();
    let two = device
        .texture_2d::<Rg32Uint>(3, 2, TextureUse::STORAGE)
        .unwrap();
    let four = device
        .texture_2d::<Rgba32Uint>(3, 2, TextureUse::STORAGE)
        .unwrap();
    textures::write_uints::dispatch_extent(&device, Extent::new(4, 4, 1), &one, &two, &four)
        .expect("the twin of `write_uints` refused the call");
    assert_eq!(one.read(), [0, 1, 2, 0, 1, 2]);
    let two: Vec<[u32; 2]> = two.read().iter().map(|t| [t.x, t.y]).collect();
    assert_eq!(two, [[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1],]);
    let four: Vec<[u32; 4]> = four.read().iter().map(|t| [t.x, t.y, t.z, t.w]).collect();
    assert_eq!(
        four,
        [
            [0, 0, 3, 4],
            [1, 0, 3, 4],
            [2, 0, 3, 4],
            [0, 1, 3, 4],
            [1, 1, 3, 4],
            [2, 1, 3, 4],
        ]
    );
}

/// One nearest and one linear sample, and two integer loads (`gather`), on a 2 by 1 output. The sampled textures are
/// 3 texels wide and 1 tall, so the output texel `x` samples at `u = (x + 0.5) / 2` (`0.25`, `0.75`) and `v = 0.5`,
/// which is the position `u * 3` (`0.75`, `2.25`) along the texture; `v * 1 = 0.5` is the centre of the only row.
///
/// - `scalar` (nearest sampler) is `[10, 20, 30]`: the texel the position falls in, `floor(0.75) = 0` and
///   `floor(2.25) = 2`: `10` and `30`.
/// - `pair` (linear sampler) is `[(0, 0), (4, 8), (8, 16)]`; texel `j` has its centre at `j + 0.5`, so the position
///   `p` mixes texels `p - 0.5` down and up. `p = 0.75`: `0.25` of the way from texel 0 to texel 1,
///   `(0.25 * 4, 0.25 * 8) = (1, 2)`. `p = 2.25`: `0.75` of the way from texel 1 to texel 2,
///   `(4 + 0.75 * 4, 8 + 0.75 * 8) = (7, 14)`.
/// - `counts` is `[(1, 0, 0, 2), (3, 0, 0, 4)]`, so `c.x + c.w` is `3` and `7`; `offsets` is `[(5, 2), (1, 4)]`, so
///   `d.x - d.y` is `3` and `-3`.
///
/// The output is `(a + b.x, b.y, c.x + c.w, d.x - d.y)`: `(10 + 1, 2, 3, 3)` and `(30 + 7, 14, 7, -3)`.
#[test]
fn a_nearest_sample_a_linear_sample_and_integer_loads_match_the_hand_values() {
    let device = CpuDevice::new();
    let sampled = TextureUse::SAMPLED;
    let scalar = device.texture_2d::<R32Float>(3, 1, sampled).unwrap();
    scalar.write(&[10.0, 20.0, 30.0]).unwrap();
    let pair = device.texture_2d::<Rg32Float>(3, 1, sampled).unwrap();
    pair.write(&[
        Vec2::new(0.0, 0.0),
        Vec2::new(4.0, 8.0),
        Vec2::new(8.0, 16.0),
    ])
    .unwrap();
    let counts = device.texture_2d::<Rgba32Uint>(2, 1, sampled).unwrap();
    counts
        .write(&[UVec4::new(1, 0, 0, 2), UVec4::new(3, 0, 0, 4)])
        .unwrap();
    let offsets = device.texture_2d::<Rg32Sint>(2, 1, sampled).unwrap();
    offsets
        .write(&[IVec2::new(5, 2), IVec2::new(1, 4)])
        .unwrap();
    let gathered = device
        .texture_2d::<Rgba32Float>(2, 1, TextureUse::STORAGE)
        .unwrap();
    let nearest = device.sampler(SamplerOptions::new(Filter::Nearest, Address::ClampToEdge));
    let bilinear = device.sampler(SamplerOptions::new(Filter::Linear, Address::ClampToEdge));
    textures::gather::dispatch_extent(
        &device,
        Extent::new(4, 2, 1),
        &scalar,
        &pair,
        &counts,
        &offsets,
        &nearest,
        &bilinear,
        &gathered,
    )
    .expect("the twin of `gather` refused the call");
    let texels = gathered.read();
    let texels: Vec<[f32; 4]> = texels.iter().map(|t| [t.x, t.y, t.z, t.w]).collect();
    assert_eq!(texels, [[11.0, 2.0, 3.0, 3.0], [37.0, 14.0, 7.0, -3.0]]);
}

/// The filter belongs to the sampler, not to the kernel: the same `gather` with the two samplers swapped reads
/// `scalar` linearly and `pair` by the nearest texel. `scalar` at `p = 0.75`: `10 + 0.25 * 10 = 12.5`; at `p = 2.25`:
/// `20 + 0.75 * 10 = 27.5`. `pair` by the nearest texel: `(0, 0)` and `(8, 16)`. The output is
/// `(12.5 + 0, 0, 3, 3)` and `(27.5 + 8, 16, 7, -3)`.
#[test]
fn swapping_the_samplers_swaps_the_filters() {
    let device = CpuDevice::new();
    let sampled = TextureUse::SAMPLED;
    let scalar = device.texture_2d::<R32Float>(3, 1, sampled).unwrap();
    scalar.write(&[10.0, 20.0, 30.0]).unwrap();
    let pair = device.texture_2d::<Rg32Float>(3, 1, sampled).unwrap();
    pair.write(&[
        Vec2::new(0.0, 0.0),
        Vec2::new(4.0, 8.0),
        Vec2::new(8.0, 16.0),
    ])
    .unwrap();
    let counts = device.texture_2d::<Rgba32Uint>(2, 1, sampled).unwrap();
    counts
        .write(&[UVec4::new(1, 0, 0, 2), UVec4::new(3, 0, 0, 4)])
        .unwrap();
    let offsets = device.texture_2d::<Rg32Sint>(2, 1, sampled).unwrap();
    offsets
        .write(&[IVec2::new(5, 2), IVec2::new(1, 4)])
        .unwrap();
    let gathered = device
        .texture_2d::<Rgba32Float>(2, 1, TextureUse::STORAGE)
        .unwrap();
    let nearest = device.sampler(SamplerOptions::new(Filter::Nearest, Address::ClampToEdge));
    let bilinear = device.sampler(SamplerOptions::new(Filter::Linear, Address::ClampToEdge));
    // The kernel's `nearest` parameter now gets the linear sampler, and its `bilinear` the nearest one.
    textures::gather::dispatch_extent(
        &device,
        Extent::new(4, 2, 1),
        &scalar,
        &pair,
        &counts,
        &offsets,
        &bilinear,
        &nearest,
        &gathered,
    )
    .expect("the twin of `gather` refused the call");
    let texels = gathered.read();
    let texels: Vec<[f32; 4]> = texels.iter().map(|t| [t.x, t.y, t.z, t.w]).collect();
    assert_eq!(texels, [[12.5, 0.0, 3.0, 3.0], [35.5, 16.0, 7.0, -3.0]]);
}

/// The twin of `gust-wgpu`'s `tests/texture_filter.rs` (m15.texfilter): the same hand values as
/// `swapping_the_samplers_swaps_the_filters`, with the two float textures in their 16-bit formats (`R16Float`,
/// `Rg16Float`). Every texel is exact in `f16`, so the linear mix is the exact `12.5` and `27.5 + 8` of that test, and
/// the nearest read of `pair` is the texel itself.
#[test]
fn a_linear_sample_of_sixteen_bit_float_textures_is_the_hand_value() {
    use gust::texture::{R16Float, Rg16Float};

    let device = CpuDevice::new();
    let sampled = TextureUse::SAMPLED;
    let scalar = device.texture_2d::<R16Float>(3, 1, sampled).unwrap();
    scalar.write(&[10.0, 20.0, 30.0]).unwrap();
    let pair = device.texture_2d::<Rg16Float>(3, 1, sampled).unwrap();
    pair.write(&[
        Vec2::new(0.0, 0.0),
        Vec2::new(4.0, 8.0),
        Vec2::new(8.0, 16.0),
    ])
    .unwrap();
    let counts = device.texture_2d::<Rgba32Uint>(2, 1, sampled).unwrap();
    counts
        .write(&[UVec4::new(1, 0, 0, 2), UVec4::new(3, 0, 0, 4)])
        .unwrap();
    let offsets = device.texture_2d::<Rg32Sint>(2, 1, sampled).unwrap();
    offsets
        .write(&[IVec2::new(5, 2), IVec2::new(1, 4)])
        .unwrap();
    let nearest = device.sampler(SamplerOptions::new(Filter::Nearest, Address::ClampToEdge));
    let bilinear = device.sampler(SamplerOptions::new(Filter::Linear, Address::ClampToEdge));
    for (first, second, expected) in [
        // `scalar` nearest, `pair` linear.
        (
            &nearest,
            &bilinear,
            [[11.0, 2.0, 3.0, 3.0], [37.0, 14.0, 7.0, -3.0]],
        ),
        // The samplers swapped: `scalar` linear, `pair` nearest.
        (
            &bilinear,
            &nearest,
            [[12.5, 0.0, 3.0, 3.0], [35.5, 16.0, 7.0, -3.0]],
        ),
    ] {
        let gathered = device
            .texture_2d::<Rgba32Float>(2, 1, TextureUse::STORAGE)
            .unwrap();
        textures::gather::dispatch_extent(
            &device,
            Extent::new(4, 2, 1),
            &scalar,
            &pair,
            &counts,
            &offsets,
            first,
            second,
            &gathered,
        )
        .expect("the twin of `gather` refused the call");
        let texels: Vec<[f32; 4]> = gathered
            .read()
            .iter()
            .map(|t| [t.x, t.y, t.z, t.w])
            .collect();
        assert_eq!(texels, expected);
    }
}

// ---- mip levels and array layers (slice m15.texsub, M15 item 2, row T4) ----
//
// The twin of `gust-wgpu`'s `tests/texture_sub.rs`: a `CpuTexture2dSet` is one plain `CpuTexture2d` per (level, layer),
// each with the level's own size, and a kernel is given one cell at a time, as the GPU binds one sub-resource at a
// time. The same kernels as the GPU file (texture-only: the twin has no buffers in these) and the same host loops, so
// the twin is a second, independent run of every GPU case and never evidence of the GPU.

#[gust::gpu_module]
mod subk {
    /// A 2x2 box sum of one `u32` level into the next, the second column and row clamped to the last one.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn box_u(id: SV_DispatchThreadID, src: Texture2D<u32>, mut dst: WriteTexture2D<R32Uint>) {
        if id.x < dst.width() && id.y < dst.height() {
            let w = src.width();
            let h = src.height();
            let x0 = id.x * 2u32;
            let y0 = id.y * 2u32;
            let x1: u32 = if x0 + 1u32 < w { x0 + 1u32 } else { w - 1u32 };
            let y1: u32 = if y0 + 1u32 < h { y0 + 1u32 } else { h - 1u32 };
            dst.store(
                id.x,
                id.y,
                src.load(x0, y0) + src.load(x1, y0) + src.load(x0, y1) + src.load(x1, y1),
            );
        }
    }

    /// Form (a): level `k` read-write, level `k + 1` write-only; each invocation owns the texel `(2x, 2y)` of `a`.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn rw_then_w(
        id: SV_DispatchThreadID,
        mut a: StorageTexture2D<R32Float>,
        mut b: WriteTexture2D<R32Float>,
    ) {
        if id.x < b.width() && id.y < b.height() {
            let old = a.load(id.x * 2u32, id.y * 2u32);
            b.store(id.x, id.y, old * 2.0f32);
            a.store(id.x * 2u32, id.y * 2u32, old + 1.0f32);
        }
    }

    /// Form (b): level `k` sampled, level `k + 1` read-write.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn s_then_rw(
        id: SV_DispatchThreadID,
        src: Texture2D<f32>,
        mut dst: StorageTexture2D<R32Float>,
    ) {
        if id.x < dst.width() && id.y < dst.height() {
            let old = dst.load(id.x, id.y);
            dst.store(
                id.x,
                id.y,
                old + src.load(id.x * 2u32, id.y * 2u32)
                    + src.load(id.x * 2u32 + 1u32, id.y * 2u32 + 1u32),
            );
        }
    }

    /// Form (c): level `k` read-write, level `k + 1` sampled (sample down).
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn rw_then_s(
        id: SV_DispatchThreadID,
        mut a: StorageTexture2D<R32Float>,
        b: Texture2D<f32>,
    ) {
        if id.x < a.width() && id.y < a.height() {
            let old = a.load(id.x, id.y);
            a.store(id.x, id.y, old + b.load(id.x / 2u32, id.y / 2u32));
        }
    }

    /// Layers: `dst = 3 dst + src + 1`, `src` sampled and `dst` read-write.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn mix_sr(
        id: SV_DispatchThreadID,
        src: Texture2D<u32>,
        mut dst: StorageTexture2D<R32Uint>,
    ) {
        if id.x < dst.width() && id.y < dst.height() {
            let old = dst.load(id.x, id.y);
            dst.store(id.x, id.y, old * 3u32 + src.load(id.x, id.y) + 1u32);
        }
    }

    /// Two read-write textures swap their texels.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn swap_u(
        id: SV_DispatchThreadID,
        mut a: StorageTexture2D<R32Uint>,
        mut b: StorageTexture2D<R32Uint>,
    ) {
        if id.x < a.width() && id.y < a.height() {
            let first = a.load(id.x, id.y);
            let second = b.load(id.x, id.y);
            a.store(id.x, id.y, second);
            b.store(id.x, id.y, first);
        }
    }

    /// `out = a + b`: two sampled textures and one write-only.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn sum_u(
        id: SV_DispatchThreadID,
        a: Texture2D<u32>,
        b: Texture2D<u32>,
        mut out: WriteTexture2D<R32Uint>,
    ) {
        if id.x < out.width() && id.y < out.height() {
            out.store(id.x, id.y, a.load(id.x, id.y) + b.load(id.x, id.y));
        }
    }

    /// Test C: what the kernel sees of one level: `loaded` is a `load` of every texel, `sampled` a nearest `sample` at
    /// every texel centre, and texel (0, 0) of `size` is the width (high half) and height (low half) it read.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn probe(
        id: SV_DispatchThreadID,
        src: Texture2D<f32>,
        filter: Sampler,
        mut loaded: WriteTexture2D<R32Float>,
        mut sampled: WriteTexture2D<R32Float>,
        mut size: WriteTexture2D<R32Uint>,
    ) {
        let w = src.width();
        let h = src.height();
        if id.x < w && id.y < h {
            loaded.store(id.x, id.y, src.load(id.x, id.y));
            sampled.store(
                id.x,
                id.y,
                src.sample(
                    filter,
                    (id.x as f32 + 0.5f32) / w as f32,
                    (id.y as f32 + 0.5f32) / h as f32,
                ),
            );
            if id.x == 0u32 && id.y == 0u32 {
                size.store(0u32, 0u32, w * 65536u32 + h);
            }
        }
    }

    /// Test I: the average of four texels, stored as `Rgba16Float`.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn box_avg(
        id: SV_DispatchThreadID,
        src: Texture2D<Vec4>,
        mut dst: WriteTexture2D<Rgba16Float>,
    ) {
        if id.x < dst.width() && id.y < dst.height() {
            let a = src.load(id.x * 2u32, id.y * 2u32);
            let b = src.load(id.x * 2u32 + 1u32, id.y * 2u32);
            let c = src.load(id.x * 2u32, id.y * 2u32 + 1u32);
            let d = src.load(id.x * 2u32 + 1u32, id.y * 2u32 + 1u32);
            dst.store(
                id.x,
                id.y,
                Vec4::new(
                    (a.x + b.x + c.x + d.x) * 0.25f32,
                    (a.y + b.y + c.y + d.y) * 0.25f32,
                    (a.z + b.z + c.z + d.z) * 0.25f32,
                    (a.w + b.w + c.w + d.w) * 0.25f32,
                ),
            );
        }
    }

    /// Test L: a bilinear `sample` of every texel position of a half-size output.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn blend(
        id: SV_DispatchThreadID,
        src: Texture2D<f32>,
        filter: Sampler,
        mut out: WriteTexture2D<R32Float>,
    ) {
        if id.x < out.width() && id.y < out.height() {
            out.store(
                id.x,
                id.y,
                src.sample(
                    filter,
                    (id.x as f32 + 0.25f32) / out.width() as f32,
                    (id.y as f32 + 0.75f32) / out.height() as f32,
                ),
            );
        }
    }

    /// Test N: a `pixel` kernel reads a level: `out[i]` is the texel `(i % w, i / w)`.
    #[kernel(shape = pixel)]
    pub fn pixel_copy(
        id: SV_DispatchThreadID,
        src: Texture2D<u32>,
        mut out: RWStructuredBuffer<u32>,
    ) {
        let i = id.x;
        let w = src.width();
        out[i] = src.load(i % w, i / w);
    }
}

mod sub_host {
    use gust::texture::{TextureOptions, TextureUse};

    pub const SAMPLED_STORAGE: TextureUse = TextureUse::SAMPLED.union(TextureUse::STORAGE);

    pub fn options(levels: u32, layers: u32) -> TextureOptions {
        TextureOptions::new()
            .with_uses(SAMPLED_STORAGE)
            .with_mip_levels(levels)
            .with_layers(layers)
    }

    pub fn level_size(width: u32, height: u32, level: u32) -> (u32, u32) {
        ((width >> level).max(1), (height >> level).max(1))
    }

    pub fn seed_u(level: u32, layer: u32, x: u32, y: u32) -> u32 {
        x * 7 + y * 131 + level * 10_007 + layer * 100_003 + 1
    }

    pub fn seed_texels_u(level: u32, layer: u32, width: u32, height: u32) -> Vec<u32> {
        (0..height)
            .flat_map(|y| (0..width).map(move |x| seed_u(level, layer, x, y)))
            .collect()
    }

    pub fn host_box_u(src: &[u32], sw: u32, sh: u32) -> Vec<u32> {
        let (dw, dh) = level_size(sw, sh, 1);
        let at = |x: u32, y: u32| src[(y * sw + x) as usize];
        let mut out = Vec::new();
        for y in 0..dh {
            for x in 0..dw {
                let (x0, y0) = (x * 2, y * 2);
                let (x1, y1) = ((x0 + 1).min(sw - 1), (y0 + 1).min(sh - 1));
                out.push(at(x0, y0) + at(x1, y0) + at(x0, y1) + at(x1, y1));
            }
        }
        out
    }
}

use sub_host::*;

fn set_of<F: gust::texture::TextureFormat>(
    device: &CpuDevice,
    width: u32,
    height: u32,
    levels: u32,
    layers: u32,
) -> gust::cpu::texture::CpuTexture2dSet<F> {
    device
        .texture_2d_set::<F>(width, height, options(levels, layers))
        .unwrap()
}

/// Twin of test A: 64 by 16 with five levels (64x16, 32x8, 16x4, 8x2, 4x1), four dependent box sums, every word equal
/// to the host loop. The last step (8x2 to 4x1) clamps the row at the narrow end.
#[test]
fn a_five_level_chain_downsamples_on_the_twin_as_the_host_loop_does() {
    let device = CpuDevice::new();
    let set = set_of::<R32Uint>(&device, 64, 16, 5, 1);
    let mut want = vec![seed_texels_u(0, 0, 64, 16)];
    set.level(0).unwrap().write(&want[0]).unwrap();
    for level in 1..5u32 {
        let (sw, sh) = level_size(64, 16, level - 1);
        let (dw, dh) = level_size(64, 16, level);
        want.push(host_box_u(&want[level as usize - 1], sw, sh));
        subk::box_u::dispatch_extent(
            &device,
            Extent::new(dw, dh, 1),
            set.level(level - 1).unwrap(),
            set.level(level).unwrap(),
        )
        .expect("the twin of `box_u` refused the call");
    }
    for level in 0..5usize {
        assert_eq!(
            set.level(level as u32).unwrap().read(),
            want[level],
            "level {level}"
        );
    }
    let sizes: Vec<(u32, u32)> = (0..5)
        .map(|l| {
            let cell = set.level(l).unwrap();
            (cell.width(), cell.height())
        })
        .collect();
    assert_eq!(sizes, [(64, 16), (32, 8), (16, 4), (8, 2), (4, 1)]);
}

/// Twin of test B: the three access forms over four levels of one `R32Float` chain, against the host loop of the GPU
/// file (aggregate up by form (a), (b), then sample down by (c), then (a) again).
#[test]
fn the_three_access_forms_run_over_the_levels_of_one_twin_chain() {
    let device = CpuDevice::new();
    let set = set_of::<R32Float>(&device, 16, 16, 4, 1);
    let seed = |level: u32, x: u32, y: u32| ((level + 1) * 100 + y * (16 >> level) + x) as f32;
    let mut model: Vec<Vec<f32>> = (0..4u32)
        .map(|level| {
            let side = 16 >> level;
            (0..side * side)
                .map(|i| seed(level, i % side, i / side))
                .collect()
        })
        .collect();
    for (level, texels) in model.iter().enumerate() {
        set.level(level as u32).unwrap().write(texels).unwrap();
    }
    let cell = |level: u32| set.level(level).unwrap();
    let extent = |side: u32| Extent::new(side, side, 1);
    // (a) level 0 read-write, level 1 write-only.
    subk::rw_then_w::dispatch_extent(&device, extent(8), cell(0), cell(1)).unwrap();
    for y in 0..8usize {
        for x in 0..8usize {
            let at = 2 * y * 16 + 2 * x;
            let old = model[0][at];
            model[1][y * 8 + x] = old * 2.0;
            model[0][at] = old + 1.0;
        }
    }
    // (b) level 1 sampled, level 2 read-write.
    subk::s_then_rw::dispatch_extent(&device, extent(4), cell(1), cell(2)).unwrap();
    for y in 0..4usize {
        for x in 0..4usize {
            let first = model[1][2 * y * 8 + 2 * x];
            let second = model[1][(2 * y + 1) * 8 + 2 * x + 1];
            model[2][y * 4 + x] += first + second;
        }
    }
    // (c) level 1 read-write, level 2 sampled.
    subk::rw_then_s::dispatch_extent(&device, extent(8), cell(1), cell(2)).unwrap();
    for y in 0..8usize {
        for x in 0..8usize {
            let below = model[2][(y / 2) * 4 + x / 2];
            model[1][y * 8 + x] += below;
        }
    }
    // (a) again, level 2 read-write, level 3 write-only.
    subk::rw_then_w::dispatch_extent(&device, extent(2), cell(2), cell(3)).unwrap();
    for y in 0..2usize {
        for x in 0..2usize {
            let at = 2 * y * 4 + 2 * x;
            let old = model[2][at];
            model[3][y * 2 + x] = old * 2.0;
            model[2][at] = old + 1.0;
        }
    }
    for (level, want) in model.iter().enumerate() {
        assert_eq!(&cell(level as u32).read(), want, "level {level}");
    }
}

/// Twin of test C: R32Float 16 by 16, levels 16, 8 and 4, each with its own values. The kernel reads the size it sees,
/// every texel by `load` and every texel centre by nearest `sample`: the level's own, never another's. An address
/// that is valid on level 0 and outside level 2 is `TextureCoordinate` with level 2's own width and height.
#[test]
fn a_twin_kernel_sees_the_size_and_the_values_of_the_level_it_is_given() {
    use gust::cpu::Error;

    let device = CpuDevice::new();
    let set = set_of::<R32Float>(&device, 16, 16, 3, 1);
    let nearest = device.sampler(SamplerOptions::new(Filter::Nearest, Address::ClampToEdge));
    for level in 0..3u32 {
        let (w, h) = level_size(16, 16, level);
        let values: Vec<f32> = (0..h)
            .flat_map(|y| (0..w).map(move |x| (level * 1000 + y * 10 + x) as f32))
            .collect();
        let cell = set.level(level).unwrap();
        cell.write(&values).unwrap();
        let loaded = device
            .texture_2d::<R32Float>(w, h, TextureUse::STORAGE)
            .unwrap();
        let sampled = device
            .texture_2d::<R32Float>(w, h, TextureUse::STORAGE)
            .unwrap();
        let size = device
            .texture_2d::<R32Uint>(1, 1, TextureUse::STORAGE)
            .unwrap();
        subk::probe::dispatch_extent(
            &device,
            Extent::new(w, h, 1),
            cell,
            &nearest,
            &loaded,
            &sampled,
            &size,
        )
        .unwrap();
        assert_eq!(size.read(), [w * 65_536 + h], "level {level}: size");
        assert_eq!(loaded.read(), values, "level {level}: load");
        assert_eq!(sampled.read(), values, "level {level}: sample at a centre");
    }
    let deep = set.level(2).unwrap();
    assert!(set.level(0).unwrap().load(8, 0).is_ok());
    assert!(matches!(
        deep.load(8, 0),
        Err(Error::TextureCoordinate {
            x: 8,
            y: 0,
            width: 4,
            height: 4
        })
    ));
}

/// Twin of test E: a four-layer table (layer 0 sampled with layer 1 read-write, then the reverse), and the same
/// on a 2 layers by 3 levels set, in which every cell keeps its own data.
#[test]
fn twin_layers_bind_one_at_a_time_and_a_layer_by_level_table_keeps_every_cell_apart() {
    let device = CpuDevice::new();
    let set = set_of::<R32Uint>(&device, 8, 8, 1, 4);
    let mut model: Vec<Vec<u32>> = (0..4u32)
        .map(|layer| (0..64u32).map(|i| (layer + 1) * 1000 + i).collect())
        .collect();
    for (layer, texels) in model.iter().enumerate() {
        set.layer(layer as u32).unwrap().write(texels).unwrap();
    }
    let grid = Extent::new(8, 8, 1);
    subk::mix_sr::dispatch_extent(&device, grid, set.layer(0).unwrap(), set.layer(1).unwrap())
        .unwrap();
    subk::mix_sr::dispatch_extent(&device, grid, set.layer(1).unwrap(), set.layer(0).unwrap())
        .unwrap();
    for i in 0..64 {
        model[1][i] = model[1][i] * 3 + model[0][i] + 1;
        model[0][i] = model[0][i] * 3 + model[1][i] + 1;
    }
    for (layer, want) in model.iter().enumerate() {
        assert_eq!(
            &set.layer(layer as u32).unwrap().read(),
            want,
            "layer {layer}"
        );
    }

    let table = set_of::<R32Uint>(&device, 8, 8, 3, 2);
    let mut cells: Vec<Vec<Vec<u32>>> = Vec::new();
    for layer in 0..2u32 {
        let mut by_level = vec![seed_texels_u(0, layer, 8, 8)];
        for level in 1..3u32 {
            let (sw, sh) = level_size(8, 8, level - 1);
            by_level.push(host_box_u(&by_level[level as usize - 1], sw, sh));
        }
        table.sub(0, layer).unwrap().write(&by_level[0]).unwrap();
        for level in 1..3u32 {
            let cell = table.sub(level, layer).unwrap();
            cell.write(&vec![9; (cell.width() * cell.height()) as usize])
                .unwrap();
        }
        cells.push(by_level);
    }
    for layer in 0..2u32 {
        for level in 0..2u32 {
            let (dw, dh) = level_size(8, 8, level + 1);
            subk::box_u::dispatch_extent(
                &device,
                Extent::new(dw, dh, 1),
                table.sub(level, layer).unwrap(),
                table.sub(level + 1, layer).unwrap(),
            )
            .unwrap();
        }
    }
    for layer in 0..2u32 {
        for level in 0..3u32 {
            assert_eq!(
                table.sub(level, layer).unwrap().read(),
                cells[layer as usize][level as usize],
                "cell (level {level}, layer {layer})"
            );
        }
    }
}

/// Twin of test F, the aliasing table: the same cell twice with a write is `Error::Aliased` naming both parameters in
/// order; sampled twice, two levels, two layers and a cell of another set are accepted. (The GPU row "a plain
/// texture and its own `level(0)`" has no twin: a plain `CpuTexture2d` has no `level`, and a set is not a resource.)
#[test]
fn the_twin_refuses_one_cell_bound_twice_with_a_write_and_accepts_the_other_pairs() {
    use gust::cpu::Error;

    let device = CpuDevice::new();
    let set = set_of::<R32Uint>(&device, 8, 8, 3, 2);
    let other = set_of::<R32Uint>(&device, 8, 8, 3, 2);
    let grid = Extent::new(8, 8, 1);
    let small = Extent::new(4, 4, 1);
    let cell = set.sub(0, 0).unwrap();
    match subk::swap_u::dispatch_extent(&device, grid, cell, cell) {
        Err(Error::Aliased { first, second, .. }) => assert_eq!((first, second), ("a", "b")),
        other => panic!("expected Aliased, got {other:?}"),
    }
    let level_one = set.sub(1, 0).unwrap();
    match subk::box_u::dispatch_extent(&device, small, level_one, level_one) {
        Err(Error::Aliased { first, second, .. }) => assert_eq!((first, second), ("src", "dst")),
        other => panic!("expected Aliased, got {other:?}"),
    }
    let out = device
        .texture_2d::<R32Uint>(4, 4, TextureUse::STORAGE)
        .unwrap();
    subk::sum_u::dispatch_extent(&device, small, level_one, level_one, &out)
        .expect("one cell sampled twice");
    // The destinations are the 2 by 2 level 2, so the kernel's reads of the 4 by 4 source stay inside it.
    let tiny = Extent::new(2, 2, 1);
    subk::box_u::dispatch_extent(&device, tiny, level_one, set.sub(2, 0).unwrap())
        .expect("two levels of one texture");
    subk::box_u::dispatch_extent(&device, tiny, level_one, set.sub(2, 1).unwrap())
        .expect("two layers of one texture");
    subk::box_u::dispatch_extent(&device, tiny, level_one, other.sub(2, 0).unwrap())
        .expect("a cell of another texture");
}

/// Twin of test G: the twin has no whole-chain binding (a set is not a resource), a `level` or `layer` out of range is
/// `None`, and the creation refusals are `TextureSize`: zero levels, more levels than the size has, zero layers, more
/// than 256 layers.
#[test]
fn the_twin_set_refuses_what_the_gpu_refuses_at_creation_and_returns_none_out_of_range() {
    use gust::cpu::Error;

    let device = CpuDevice::new();
    let set = set_of::<R32Uint>(&device, 8, 8, 3, 2);
    assert!(set.level(3).is_none() && set.layer(2).is_none() && set.sub(0, 2).is_none());
    assert_eq!(
        (set.mip_levels(), set.layers(), set.width(), set.height()),
        (3, 2, 8, 8)
    );
    for (levels, layers) in [(0, 1), (6, 1), (1, 0), (1, 257)] {
        let result = device.texture_2d_set::<R32Uint>(16, 16, options(levels, layers));
        assert!(
            matches!(result, Err(Error::TextureSize { .. })),
            "{levels} levels and {layers} layers"
        );
    }
    assert!(
        device
            .texture_2d_set::<R32Uint>(16, 16, options(5, 256))
            .is_ok()
    );
}

/// Twin of test H: every cell is written and read back on its own, a 130 by 4 chain with a level 65 wide and a 3 by 8
/// array of 2 layers with a level one texel wide, and a wrong count is `TextureLength`.
#[test]
fn each_twin_cell_is_written_and_read_back_on_its_own() {
    use gust::cpu::Error;

    let device = CpuDevice::new();
    for (width, height, levels, layers) in [(130, 4, 3, 1), (3, 8, 2, 2)] {
        let set = set_of::<R32Uint>(&device, width, height, levels, layers);
        for layer in 0..layers {
            for level in 0..levels {
                let (w, h) = level_size(width, height, level);
                let texels: Vec<u32> = (0..w * h)
                    .map(|i| i.wrapping_mul(2_654_435_761) ^ (level << 24) ^ (layer << 28))
                    .collect();
                let cell = set.sub(level, layer).unwrap();
                assert_eq!((cell.width(), cell.height()), (w, h));
                cell.write(&texels).unwrap();
            }
        }
        for layer in 0..layers {
            for level in 0..levels {
                let (w, h) = level_size(width, height, level);
                let texels: Vec<u32> = (0..w * h)
                    .map(|i| i.wrapping_mul(2_654_435_761) ^ (level << 24) ^ (layer << 28))
                    .collect();
                assert_eq!(set.sub(level, layer).unwrap().read(), texels);
            }
        }
        assert!(matches!(
            set.sub(0, 0).unwrap().write(&[0u32]),
            Err(Error::TextureLength { .. })
        ));
    }
}

/// Twin of test I: an `Rgba16Float` chain averaged by a kernel is rounded to nearest even at every store, exactly the
/// host's `quantize` of the mean. (The GPU's own rounding is a D39 ledger row; the twin is the nearest-even reference.)
#[test]
fn an_rgba16_twin_chain_rounds_each_store_to_nearest_even() {
    use gust::math::Vec4;
    use gust::texture::{Rgba16Float, TextureFormat};

    let device = CpuDevice::new();
    let set = set_of::<Rgba16Float>(&device, 8, 8, 4, 1);
    let seed = |i: u32, channel: u32| 1.0 + ((i * 5 + channel * 7) % 17) as f32 / 1024.0;
    let mut model: Vec<Vec4> = (0..64u32)
        .map(|i| Vec4::new(seed(i, 0), seed(i, 1), seed(i, 2), seed(i, 3)))
        .collect();
    set.level(0).unwrap().write(&model).unwrap();
    let mut inexact = 0;
    for level in 1..4u32 {
        let side = (8usize) >> level;
        let src_side = side * 2;
        let mut next = Vec::new();
        for y in 0..side {
            for x in 0..side {
                let at = |dx: usize, dy: usize| model[(2 * y + dy) * src_side + 2 * x + dx];
                let (a, b, c, d) = (at(0, 0), at(1, 0), at(0, 1), at(1, 1));
                let mean = Vec4::new(
                    (a.x + b.x + c.x + d.x) * 0.25,
                    (a.y + b.y + c.y + d.y) * 0.25,
                    (a.z + b.z + c.z + d.z) * 0.25,
                    (a.w + b.w + c.w + d.w) * 0.25,
                );
                let rounded = Rgba16Float::quantize(mean);
                inexact += usize::from(rounded.x != mean.x);
                next.push(rounded);
            }
        }
        let side = side as u32;
        subk::box_avg::dispatch_extent(
            &device,
            Extent::new(side, side, 1),
            set.level(level - 1).unwrap(),
            set.level(level).unwrap(),
        )
        .unwrap();
        let read = set.level(level).unwrap().read();
        let bits = |v: &[Vec4]| -> Vec<[u32; 4]> {
            v.iter()
                .map(|t| [t.x.to_bits(), t.y.to_bits(), t.z.to_bits(), t.w.to_bits()])
                .collect()
        };
        assert_eq!(bits(&read), bits(&next), "level {level}");
        model = next;
    }
    assert!(
        inexact > 0,
        "the data was chosen so that the mean needs rounding"
    );
}

/// Twin of test L: `SamplerOptions::mip_filter` changes nothing the twin computes (a kernel's `sample` reads the level
/// it is given, and the twin has no level of detail): the same bilinear blend with a nearest and with a linear mip
/// filter is bit-identical, and the option is kept in the sampler.
#[test]
fn the_mip_filter_of_a_sampler_changes_no_twin_result() {
    let device = CpuDevice::new();
    let set = set_of::<R32Float>(&device, 8, 8, 2, 1);
    let texels: Vec<f32> = (0..16).map(|i| (i * i) as f32).collect();
    set.level(1).unwrap().write(&texels).unwrap();
    let results: Vec<Vec<f32>> = [Filter::Nearest, Filter::Linear]
        .into_iter()
        .map(|mip| {
            let options =
                SamplerOptions::new(Filter::Linear, Address::ClampToEdge).with_mip_filter(mip);
            let sampler = device.sampler(options);
            assert_eq!(sampler.options().mip_filter, mip);
            let out = device
                .texture_2d::<R32Float>(2, 2, TextureUse::STORAGE)
                .unwrap();
            subk::blend::dispatch_extent(
                &device,
                Extent::new(2, 2, 1),
                set.level(1).unwrap(),
                &sampler,
                &out,
            )
            .unwrap();
            out.read()
        })
        .collect();
    assert_eq!(
        results[0].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        results[1].iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}

/// Twin of test N: a `pixel` kernel (run once per element by the twin) reads a level of a chain, and the level's own
/// texels come out in row-major order.
#[test]
fn a_twin_pixel_kernel_reads_a_level_of_a_chain() {
    let device = CpuDevice::new();
    let set = set_of::<R32Uint>(&device, 8, 8, 3, 1);
    let texels = seed_texels_u(1, 0, 4, 4);
    set.level(1).unwrap().write(&texels).unwrap();
    let out = device.buffer(&[0u32; 16]);
    subk::pixel_copy::dispatch(&device, 16, set.level(1).unwrap(), &out)
        .expect("the twin of `pixel_copy` refused the call");
    assert_eq!(out.read(), texels);
}

// ---- texture kernels through `encode_dispatch_indirect` (slice m15.texpaths, M15 item 2, row T5a) ----
//
// The twin of `gust-wgpu`'s `tests/texture_indirect.rs`, at kernel level: the indirect launch is GPU-only, so the twin
// runs each kernel over the grid the GPU file's workgroup counts make, as an extent of `8 * count` invocations per axis,
// with the same host loop. Kernel-level twin evidence; never evidence of the indirect launch.

#[gust::gpu_module]
mod indk {
    /// `dst(x, y) = y * 1000 + x + 1` for the texels of the launched workgroups.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn fill(id: SV_DispatchThreadID, mut dst: WriteTexture2D<R32Uint>) {
        if id.x < dst.width() && id.y < dst.height() {
            dst.store(id.x, id.y, id.y * 1000u32 + id.x + 1u32);
        }
    }

    /// A nearest `sample` of every texel centre into a texture of the same size.
    #[kernel(workgroup_size(8, 8, 1))]
    pub fn sample_to(
        id: SV_DispatchThreadID,
        src: Texture2D<f32>,
        filter: Sampler,
        mut dst: WriteTexture2D<R32Float>,
    ) {
        let w = src.width();
        let h = src.height();
        if id.x < w && id.y < h {
            dst.store(
                id.x,
                id.y,
                src.sample(
                    filter,
                    (id.x as f32 + 0.5f32) / w as f32,
                    (id.y as f32 + 0.5f32) / h as f32,
                ),
            );
        }
    }
}

/// The texels `fill` leaves after `gx` by `gy` workgroups over a `width` by `height` texture.
fn indirect_filled(width: u32, height: u32, gx: u32, gy: u32, before: &[u32]) -> Vec<u32> {
    let mut texels = before.to_vec();
    for y in 0..height.min(gy * 8) {
        for x in 0..width.min(gx * 8) {
            texels[(y * width + x) as usize] = y * 1000 + x + 1;
        }
    }
    texels
}

/// Twin of test A: `fill` over three grids of a 32 by 32 texture, only the launched rectangle changes.
#[test]
fn a_twin_fill_over_a_grid_changes_only_the_launched_rectangle() {
    let device = CpuDevice::new();
    let sentinel = vec![7777u32; 32 * 32];
    for (gx, gy) in [(1u32, 1u32), (2, 3), (4, 4)] {
        let texture = device
            .texture_2d::<R32Uint>(32, 32, TextureUse::STORAGE)
            .unwrap();
        texture.write(&sentinel).unwrap();
        indk::fill::dispatch_extent(&device, Extent::new(gx * 8, gy * 8, 1), &texture).unwrap();
        assert_eq!(
            texture.read(),
            indirect_filled(32, 32, gx, gy, &sentinel),
            "grid {gx}x{gy}"
        );
    }
}

/// Twin of test B: a nearest `sample` of a 16 by 16 texture over three grids, into a texture of sentinels.
#[test]
fn a_twin_sample_over_a_grid_reads_the_launched_rectangle() {
    let device = CpuDevice::new();
    let values: Vec<f32> = (0..16 * 16).map(|i| (i * 3 + 1) as f32).collect();
    let nearest = device.sampler(SamplerOptions::new(Filter::Nearest, Address::ClampToEdge));
    for (gx, gy) in [(2u32, 2u32), (1, 2), (2, 1)] {
        let src = device
            .texture_2d::<R32Float>(16, 16, TextureUse::SAMPLED)
            .unwrap();
        src.write(&values).unwrap();
        let dst = device
            .texture_2d::<R32Float>(16, 16, TextureUse::STORAGE)
            .unwrap();
        dst.write(&[-1.0f32; 16 * 16]).unwrap();
        indk::sample_to::dispatch_extent(
            &device,
            Extent::new(gx * 8, gy * 8, 1),
            &src,
            &nearest,
            &dst,
        )
        .unwrap();
        let want: Vec<f32> = (0..16u32)
            .flat_map(|y| {
                let values = &values;
                (0..16u32).map(move |x| {
                    if x < gx * 8 && y < gy * 8 {
                        values[(y * 16 + x) as usize]
                    } else {
                        -1.0
                    }
                })
            })
            .collect();
        assert_eq!(dst.read(), want, "grid {gx}x{gy}");
    }
}

/// Twin of test C: `fill` on one cell of a 16 by 16 set with three levels and two layers, only that cell changes.
#[test]
fn a_twin_fill_over_a_grid_writes_one_cell_of_a_set_and_nothing_else() {
    let device = CpuDevice::new();
    let seed = |level: u32, layer: u32, texels: u32| -> Vec<u32> {
        (0..texels)
            .map(|i| 50_000 + level * 1000 + layer * 100 + i)
            .collect()
    };
    let size = |level: u32| (16u32 >> level).max(1);
    for (level, layer, gx, gy) in [(0u32, 1u32, 2u32, 1u32), (1, 1, 1, 1), (2, 0, 1, 1)] {
        let set = set_of::<R32Uint>(&device, 16, 16, 3, 2);
        for l in 0..3 {
            for y in 0..2 {
                set.sub(l, y)
                    .unwrap()
                    .write(&seed(l, y, size(l) * size(l)))
                    .unwrap();
            }
        }
        indk::fill::dispatch_extent(
            &device,
            Extent::new(gx * 8, gy * 8, 1),
            set.sub(level, layer).unwrap(),
        )
        .unwrap();
        for l in 0..3 {
            for y in 0..2 {
                let side = size(l);
                let before = seed(l, y, side * side);
                let want = if (l, y) == (level, layer) {
                    indirect_filled(side, side, gx, gy, &before)
                } else {
                    before
                };
                assert_eq!(
                    set.sub(l, y).unwrap().read(),
                    want,
                    "bound cell ({level}, {layer}) grid {gx}x{gy}: cell ({l}, {y})"
                );
            }
        }
    }
}

/// The host model of a region of a row-major `u32` texture `width` wide.
fn region_of(model: &[u32], width: u32, origin: (u32, u32), size: (u32, u32)) -> Vec<u32> {
    let mut out = Vec::new();
    for y in origin.1..origin.1 + size.1 {
        for x in origin.0..origin.0 + size.0 {
            out.push(model[(y * width + x) as usize]);
        }
    }
    out
}

/// Twin of `tests/texture_io.rs` tests A and B (`gust-compute-wgpu`): the same regions, at every corner and edge, of one
/// texel and the whole texture, and at the widths whose rows are at and across 256 bytes, on the same host model.
#[test]
fn twin_regions_write_and_read_back_against_the_host_model() {
    let device = CpuDevice::new();
    for (width, height) in [(70u32, 40u32), (63, 5), (64, 5), (65, 5), (129, 5)] {
        let texture = device
            .texture_2d::<R32Uint>(width, height, TextureUse::STORAGE)
            .unwrap();
        let mut model = vec![7777u32; (width * height) as usize];
        texture.write(&model).unwrap();
        let regions = [
            ((0, 0), (5u32.min(width), 3u32.min(height))),
            ((width - 1, 0), (1, height)),
            ((0, height - 1), (width, 1)),
            ((width - 1, height - 1), (1, 1)),
            ((width / 2, height / 2), (1, 1)),
            ((0, 0), (width, height)),
        ];
        for (index, (origin, size)) in regions.into_iter().enumerate() {
            let texels: Vec<u32> = (0..size.0 * size.1)
                .map(|i| (index as u32 + 1).wrapping_mul(2_654_435_761) ^ i.wrapping_mul(40_503))
                .collect();
            texture.write_region(origin, size, &texels).unwrap();
            for row in 0..size.1 {
                for col in 0..size.0 {
                    model[((origin.1 + row) * width + origin.0 + col) as usize] =
                        texels[(row * size.0 + col) as usize];
                }
            }
            assert_eq!(
                texture.read_region(origin, size).unwrap(),
                texels,
                "{width}x{height} region {index}"
            );
            assert_eq!(
                texture.read(),
                model,
                "{width}x{height} region {index}: the rest"
            );
            assert_eq!(
                texture.read_region((0, 0), (width, height)).unwrap(),
                region_of(&model, width, (0, 0), (width, height))
            );
        }
    }
}

/// Twin of `tests/texture_io.rs` test C: a region of a mip level and of an array layer is a region of that cell.
#[test]
fn twin_regions_of_a_level_and_a_layer_leave_the_other_cells_alone() {
    let device = CpuDevice::new();
    let set = set_of::<R32Uint>(&device, 16, 16, 3, 2);
    for layer in 0..2 {
        for level in 0..3 {
            let side = 16u32 >> level;
            let cell = set.sub(level, layer).unwrap();
            let texels: Vec<u32> = (0..side * side)
                .map(|i| i + 1000 * (level + 3 * layer))
                .collect();
            cell.write(&texels).unwrap();
        }
    }
    let cell = set.sub(1, 1).unwrap();
    cell.write_region((5, 6), (3, 2), &[1, 2, 3, 4, 5, 6])
        .unwrap();
    assert_eq!(
        cell.read_region((5, 6), (3, 2)).unwrap(),
        [1, 2, 3, 4, 5, 6]
    );
    for layer in 0..2 {
        for level in 0..3 {
            let side = 16u32 >> level;
            let mut want: Vec<u32> = (0..side * side)
                .map(|i| i + 1000 * (level + 3 * layer))
                .collect();
            if (level, layer) == (1, 1) {
                for (i, v) in [1u32, 2, 3, 4, 5, 6].into_iter().enumerate() {
                    let (col, row) = (i as u32 % 3, i as u32 / 3);
                    want[((6 + row) * side + 5 + col) as usize] = v;
                }
            }
            assert_eq!(
                set.sub(level, layer).unwrap().read(),
                want,
                "cell {level}/{layer}"
            );
        }
    }
}

/// Twin of the refusals of `tests/texture_io.rs` test H: a region outside the texture, a zero side and a wrong count
/// write nothing, and a 16-bit float format rounds each texel of a region to nearest even.
#[test]
fn twin_regions_refuse_what_the_gpu_refuses_and_round_f16_texels() {
    use gust::cpu::Error;
    use gust::texture::R16Float;

    let device = CpuDevice::new();
    let texture = device
        .texture_2d::<R32Uint>(8, 6, TextureUse::STORAGE)
        .unwrap();
    let model: Vec<u32> = (0..48).collect();
    texture.write(&model).unwrap();
    for (origin, size) in [
        ((7, 0), (2, 1)),
        ((0, 5), (1, 2)),
        ((8, 0), (1, 1)),
        ((0, 0), (9, 1)),
        ((u32::MAX, 0), (2, 1)),
    ] {
        let texels = vec![9u32; (size.0 * size.1) as usize];
        assert!(
            matches!(
                texture.write_region(origin, size, &texels),
                Err(Error::TextureCoordinate { .. })
            ),
            "write {origin:?} {size:?}"
        );
        assert!(
            matches!(
                texture.read_region(origin, size),
                Err(Error::TextureCoordinate { .. })
            ),
            "read {origin:?} {size:?}"
        );
    }
    for size in [(0, 1), (1, 0), (0, 0)] {
        assert!(matches!(
            texture.write_region((3, 3), size, &[]),
            Err(Error::TextureSize { .. })
        ));
        assert!(matches!(
            texture.read_region((3, 3), size),
            Err(Error::TextureSize { .. })
        ));
    }
    assert!(matches!(
        texture.write_region((1, 1), (2, 2), &[1, 2, 3]),
        Err(Error::TextureLength {
            expected: 4,
            actual: 3
        })
    ));
    assert_eq!(texture.read(), model, "a refusal writes nothing");

    let half = device
        .texture_2d::<R16Float>(4, 2, TextureUse::SAMPLED)
        .unwrap();
    half.write_region((1, 0), (2, 1), &[1.0 + 2.0_f32.powi(-12), 0.5])
        .unwrap();
    assert_eq!(half.read_region((1, 0), (2, 1)).unwrap(), [1.0, 0.5]);
}
