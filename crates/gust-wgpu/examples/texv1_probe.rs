//! Spike M15 texv1 (V1): can one dispatch bind single mip levels and single layers of one texture with different
//! accesses? Hand-written wgpu, no GUST kernels. Not part of the product.
//!
//! Usage: `texv1_probe`. It picks the first discrete adapter (else the first adapter), opens a device with no
//! features and default limits, and runs nine cases, each inside a validation error scope. A refusal prints the
//! exact validation text. Every result is compared bit for bit with a host loop. Cases 6 to 9 (the V1b addendum) are
//! dependent dispatches in one compute pass, a level as a colour attachment, two layers times three levels, and the
//! mip filter of samplers. The exit code is nonzero when a case is refused or does not match (the refusal check of the
//! non-filtering sampler in case 9 is information only).
//!
//! If any case is not a pass, it also measures the per-dispatch cost of the copy-based fallback (levels as separate
//! textures copied into a chain) for an R32Float chain at 1024^2 and 2048^2.

use std::borrow::Cow;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use wgpu::{BufferUsages as BU, TextureFormat as TF, TextureUsages as TU};

enum Fail {
    Refused(String),
    Mismatch(String),
}

impl From<String> for Fail {
    fn from(text: String) -> Self {
        Fail::Refused(text)
    }
}

struct Ctx {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

/// One texture region to copy out: level, layer, width, height.
type Region = (u32, u32, u32, u32);

struct Slot {
    offset: u64,
    pitch: u32,
    row_bytes: u32,
    rows: u32,
}

/// Copies regions of a texture into one mappable buffer and unpads them again.
struct Readback {
    buffer: wgpu::Buffer,
    regions: Vec<Region>,
    slots: Vec<Slot>,
}

impl Readback {
    fn new(ctx: &Ctx, regions: &[Region], bytes_per_texel: u32) -> Self {
        let mut slots = Vec::new();
        let mut offset = 0u64;
        for &(_, _, w, h) in regions {
            let row_bytes = w * bytes_per_texel;
            let pitch = row_bytes.next_multiple_of(256);
            slots.push(Slot {
                offset,
                pitch,
                row_bytes,
                rows: h,
            });
            offset += u64::from(pitch) * u64::from(h);
        }
        let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("texv1-readback"),
            size: offset,
            usage: BU::COPY_DST | BU::MAP_READ,
            mapped_at_creation: false,
        });
        Readback {
            buffer,
            regions: regions.to_vec(),
            slots,
        }
    }

    fn encode(&self, encoder: &mut wgpu::CommandEncoder, texture: &wgpu::Texture) {
        for (&(level, layer, w, h), slot) in self.regions.iter().zip(&self.slots) {
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: level,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: layer,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &self.buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: slot.offset,
                        bytes_per_row: Some(slot.pitch),
                        rows_per_image: Some(h),
                    },
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
        }
    }

    /// One unpadded byte vector per region.
    fn fetch(&self, ctx: &Ctx) -> Vec<Vec<u8>> {
        let bytes = ctx.read(&self.buffer);
        self.slots
            .iter()
            .map(|slot| {
                let mut out = Vec::new();
                for row in 0..slot.rows {
                    let start = slot.offset as usize + (row * slot.pitch) as usize;
                    out.extend_from_slice(&bytes[start..start + slot.row_bytes as usize]);
                }
                out
            })
            .collect()
    }
}

fn level_view(level: u32) -> wgpu::TextureViewDescriptor<'static> {
    wgpu::TextureViewDescriptor {
        base_mip_level: level,
        mip_level_count: Some(1),
        ..Default::default()
    }
}

fn layer_view(layer: u32) -> wgpu::TextureViewDescriptor<'static> {
    wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2),
        base_array_layer: layer,
        array_layer_count: Some(1),
        ..Default::default()
    }
}

fn entry_texture(binding: u32, sample_type: wgpu::TextureSampleType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn entry_storage(
    binding: u32,
    access: wgpu::StorageTextureAccess,
    format: TF,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

const FLOAT_NF: wgpu::TextureSampleType = wgpu::TextureSampleType::Float { filterable: false };

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u32_bytes(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u16_bytes(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Round an f32 to f16 bits. `rne` picks round to nearest even, otherwise round toward zero. Only finite values
/// whose magnitude is zero or a normal f16 are supported (the probe's values are).
fn f32_to_f16(value: f32, rne: bool) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let abs = bits & 0x7fff_ffff;
    if abs == 0 {
        return sign;
    }
    let exp = (abs >> 23) as i32 - 127;
    assert!((-14..=15).contains(&exp), "host f16 reference out of range");
    let mantissa = abs & 0x7f_ffff;
    let mut half = (((exp + 15) as u32) << 10) | (mantissa >> 13);
    let rest = mantissa & 0x1fff;
    if rne && (rest > 0x1000 || (rest == 0x1000 && (half & 1) == 1)) {
        half += 1;
    }
    sign | half as u16
}

fn f16_to_f32(half: u16) -> f32 {
    let sign = if half & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((half >> 10) & 0x1f);
    let mantissa = f32::from(half & 0x3ff);
    assert!(exp != 31, "host f16 reference saw inf or nan");
    if exp == 0 {
        sign * mantissa * 2f32.powi(-24)
    } else {
        sign * (1.0 + mantissa / 1024.0) * 2f32.powi(exp - 15)
    }
}

/// Count differing 4-byte words; the text names the first one.
fn diff(label: &str, got: &[u8], want: &[u8]) -> Option<String> {
    if got.len() != want.len() {
        return Some(format!(
            "{label}: length {} bytes, host {} bytes",
            got.len(),
            want.len()
        ));
    }
    let mut count = 0usize;
    let mut first = None;
    for (index, (g, w)) in got.chunks(4).zip(want.chunks(4)).enumerate() {
        if g != w {
            count += 1;
            if first.is_none() {
                first = Some(format!("word {index}: got {g:02x?} host {w:02x?}"));
            }
        }
    }
    first.map(|f| {
        format!(
            "{label}: {count} of {} words differ, first {f}",
            got.len() / 4
        )
    })
}

impl Ctx {
    /// Run `f` in a validation scope; an error becomes `Err("stage: text")`.
    fn scope<T>(&self, stage: &str, f: impl FnOnce() -> T) -> Result<T, String> {
        let guard = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let value = f();
        match pollster::block_on(guard.pop()) {
            Some(error) => Err(format!("{stage}: {error}")),
            None => Ok(value),
        }
    }

    fn shader(&self, source: &str) -> wgpu::ShaderModule {
        self.device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("texv1"),
                source: wgpu::ShaderSource::Wgsl(Cow::Owned(source.to_owned())),
            })
    }

    fn texture(
        &self,
        w: u32,
        h: u32,
        layers: u32,
        levels: u32,
        format: TF,
        usage: TU,
    ) -> wgpu::Texture {
        self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("texv1"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: layers,
            },
            mip_level_count: levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn upload(
        &self,
        texture: &wgpu::Texture,
        level: u32,
        layer: u32,
        w: u32,
        h: u32,
        bytes_per_texel: u32,
        data: &[u8],
    ) {
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: level,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: layer,
                },
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * bytes_per_texel),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
    }

    fn layout(&self, entries: &[wgpu::BindGroupLayoutEntry]) -> wgpu::BindGroupLayout {
        self.device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries,
            })
    }

    fn compute_pipeline(
        &self,
        source: &str,
        layout: &wgpu::BindGroupLayout,
    ) -> wgpu::ComputePipeline {
        let module = self.shader(source);
        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
        self.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            })
    }

    fn texture_group(
        &self,
        layout: &wgpu::BindGroupLayout,
        views: &[&wgpu::TextureView],
    ) -> wgpu::BindGroup {
        let entries: Vec<wgpu::BindGroupEntry> = views
            .iter()
            .enumerate()
            .map(|(index, view)| wgpu::BindGroupEntry {
                binding: index as u32,
                resource: wgpu::BindingResource::TextureView(view),
            })
            .collect();
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout,
            entries: &entries,
        })
    }

    fn read(&self, buffer: &wgpu::Buffer) -> Vec<u8> {
        let done = Arc::new(Mutex::new(None));
        let sink = done.clone();
        buffer.map_async(wgpu::MapMode::Read, .., move |result| {
            *sink.lock().unwrap() = Some(result.is_ok());
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        assert_eq!(*done.lock().unwrap(), Some(true), "map failed");
        let bytes = buffer.get_mapped_range(..).expect("mapped range").to_vec();
        buffer.unmap();
        bytes
    }
}

/// One compute pass over a grid of `w` x `h` invocations (workgroup 8x8).
fn run_pass(
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::ComputePipeline,
    group: &wgpu::BindGroup,
    w: u32,
    h: u32,
) {
    let mut pass = encoder.begin_compute_pass(&Default::default());
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, group, &[]);
    pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
}

// ---------------------------------------------------------------------------------------------------------------
// Case 1: R32Uint chain, level k sampled (textureLoad), level k+1 write-only storage, 2x2 box sum.
// ---------------------------------------------------------------------------------------------------------------

const CASE1_WGSL: &str = "
@group(0) @binding(0) var src: texture_2d<u32>;
@group(0) @binding(1) var dst: texture_storage_2d<r32uint, write>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let d = textureDimensions(dst);
  if (id.x >= d.x || id.y >= d.y) { return; }
  let b = vec2<i32>(id.xy) * 2;
  let s = textureLoad(src, b, 0).x + textureLoad(src, b + vec2<i32>(1, 0), 0).x
        + textureLoad(src, b + vec2<i32>(0, 1), 0).x + textureLoad(src, b + vec2<i32>(1, 1), 0).x;
  textureStore(dst, vec2<i32>(id.xy), vec4<u32>(s, 0u, 0u, 0u));
}
";

fn case1(ctx: &Ctx) -> Result<String, Fail> {
    const N: u32 = 64;
    const LEVELS: u32 = 5;
    let regions: Vec<Region> = (0..LEVELS).map(|l| (l, 0, N >> l, N >> l)).collect();
    let readback = Readback::new(ctx, &regions, 4);
    let level0: Vec<u32> = (0..N * N)
        .map(|i| ((i % N) * 31 + (i / N) * 17 + 5) % 251)
        .collect();
    ctx.scope("case1", || {
        let layout = ctx.layout(&[
            entry_texture(0, wgpu::TextureSampleType::Uint),
            entry_storage(1, wgpu::StorageTextureAccess::WriteOnly, TF::R32Uint),
        ]);
        let pipeline = ctx.compute_pipeline(CASE1_WGSL, &layout);
        let texture = ctx.texture(
            N,
            N,
            1,
            LEVELS,
            TF::R32Uint,
            TU::TEXTURE_BINDING | TU::STORAGE_BINDING | TU::COPY_DST | TU::COPY_SRC,
        );
        ctx.upload(&texture, 0, 0, N, N, 4, &u32_bytes(&level0));
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        for l in 0..LEVELS - 1 {
            let src = texture.create_view(&level_view(l));
            let dst = texture.create_view(&level_view(l + 1));
            let group = ctx.texture_group(&layout, &[&src, &dst]);
            run_pass(&mut encoder, &pipeline, &group, N >> (l + 1), N >> (l + 1));
        }
        readback.encode(&mut encoder, &texture);
        ctx.queue.submit([encoder.finish()]);
    })?;
    let got = readback.fetch(ctx);
    let mut host = level0;
    let mut problems = Vec::new();
    for l in 0..LEVELS as usize {
        if let Some(text) = diff(&format!("level {l}"), &got[l], &u32_bytes(&host)) {
            problems.push(text);
        }
        let s = (N >> l) as usize;
        if l + 1 < LEVELS as usize {
            let t = s / 2;
            host = (0..t * t)
                .map(|i| {
                    let (x, y) = (i % t, i / t);
                    host[2 * y * s + 2 * x]
                        + host[2 * y * s + 2 * x + 1]
                        + host[(2 * y + 1) * s + 2 * x]
                        + host[(2 * y + 1) * s + 2 * x + 1]
                })
                .collect();
        }
    }
    if problems.is_empty() {
        Ok("5 levels (64..4) equal the host box sum, all words".to_owned())
    } else {
        Err(Fail::Mismatch(problems.join("; ")))
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Case 2: Rgba16Float chain, level k sampled, level k+1 write-only storage, 2x2 box average.
// ---------------------------------------------------------------------------------------------------------------

const CASE2_WGSL: &str = "
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let d = textureDimensions(dst);
  if (id.x >= d.x || id.y >= d.y) { return; }
  let b = vec2<i32>(id.xy) * 2;
  let s = textureLoad(src, b, 0) + textureLoad(src, b + vec2<i32>(1, 0), 0)
        + textureLoad(src, b + vec2<i32>(0, 1), 0) + textureLoad(src, b + vec2<i32>(1, 1), 0);
  textureStore(dst, vec2<i32>(id.xy), s * 0.25);
}
";

/// Host chain of f16 bits (4 per texel) for level sizes N, N/2, ...; the average of four f16 values is computed in
/// f32 (exact for these values) and rounded to f16 with `rne` or toward zero.
fn host_rgba16_chain(level0: &[u16], n: usize, levels: usize, rne: bool) -> Vec<Vec<u16>> {
    let mut chain = vec![level0.to_vec()];
    for l in 0..levels - 1 {
        let s = n >> l;
        let t = s / 2;
        let prev = &chain[l];
        let mut next = Vec::with_capacity(t * t * 4);
        for i in 0..t * t {
            let (x, y) = (i % t, i / t);
            for c in 0..4 {
                let at = |xx: usize, yy: usize| f16_to_f32(prev[(yy * s + xx) * 4 + c]);
                let sum = at(2 * x, 2 * y)
                    + at(2 * x + 1, 2 * y)
                    + at(2 * x, 2 * y + 1)
                    + at(2 * x + 1, 2 * y + 1);
                next.push(f32_to_f16(sum * 0.25, rne));
            }
        }
        chain.push(next);
    }
    chain
}

fn case2(ctx: &Ctx) -> Result<String, Fail> {
    const N: u32 = 64;
    const LEVELS: u32 = 5;
    let regions: Vec<Region> = (0..LEVELS).map(|l| (l, 0, N >> l, N >> l)).collect();
    let readback = Readback::new(ctx, &regions, 8);
    let level0: Vec<u16> = (0..N * N)
        .flat_map(|i| {
            let (x, y) = (i % N, i / N);
            (0..4u32).map(move |c| f32_to_f16(((x * 5 + y * 3 + c * 7) % 32) as f32 / 16.0, true))
        })
        .collect();
    ctx.scope("case2", || {
        let layout = ctx.layout(&[
            entry_texture(0, FLOAT_NF),
            entry_storage(1, wgpu::StorageTextureAccess::WriteOnly, TF::Rgba16Float),
        ]);
        let pipeline = ctx.compute_pipeline(CASE2_WGSL, &layout);
        let texture = ctx.texture(
            N,
            N,
            1,
            LEVELS,
            TF::Rgba16Float,
            TU::TEXTURE_BINDING | TU::STORAGE_BINDING | TU::COPY_DST | TU::COPY_SRC,
        );
        ctx.upload(&texture, 0, 0, N, N, 8, &u16_bytes(&level0));
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        for l in 0..LEVELS - 1 {
            let src = texture.create_view(&level_view(l));
            let dst = texture.create_view(&level_view(l + 1));
            let group = ctx.texture_group(&layout, &[&src, &dst]);
            run_pass(&mut encoder, &pipeline, &group, N >> (l + 1), N >> (l + 1));
        }
        readback.encode(&mut encoder, &texture);
        ctx.queue.submit([encoder.finish()]);
    })?;
    let got = readback.fetch(ctx);
    let rne = host_rgba16_chain(&level0, N as usize, LEVELS as usize, true);
    let rtz = host_rgba16_chain(&level0, N as usize, LEVELS as usize, false);
    let mut problems = Vec::new();
    let mut notes = Vec::new();
    for l in 0..LEVELS as usize {
        let a = diff(&format!("level {l} vs RNE"), &got[l], &u16_bytes(&rne[l]));
        let b = diff(&format!("level {l} vs RTZ"), &got[l], &u16_bytes(&rtz[l]));
        match (a, b) {
            (None, None) => notes.push(format!("L{l}: equals RNE and RTZ (no rounding differs)")),
            (None, Some(_)) => notes.push(format!("L{l}: equals RNE, not RTZ")),
            (Some(_), None) => notes.push(format!("L{l}: equals RTZ, not RNE")),
            (Some(a), Some(b)) => problems.push(format!("{a} | {b}")),
        }
    }
    if problems.is_empty() {
        Ok(format!(
            "5 levels (64..4) equal the host f16 bits; host average in f32 then rounded to f16 (RNE and RTZ both computed); {}",
            notes.join(", ")
        ))
    } else {
        Err(Fail::Mismatch(problems.join("; ")))
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Case 3: Breeze's case. R32Float chain; level k read-write storage while level k+1 is sampled, and the reverse
// pairings; then a render pass samples the full chain (all levels, one view) in the same encoder.
// ---------------------------------------------------------------------------------------------------------------

/// Fine level read-write (x*2+1), coarse level write-only (sum of the new 2x2 block).
const UP_A_WGSL: &str = "
@group(0) @binding(0) var fine: texture_storage_2d<r32float, read_write>;
@group(0) @binding(1) var coarse: texture_storage_2d<r32float, write>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let d = textureDimensions(coarse);
  if (id.x >= d.x || id.y >= d.y) { return; }
  let b = vec2<i32>(id.xy) * 2;
  var s = 0.0;
  for (var j = 0; j < 2; j++) {
    for (var i = 0; i < 2; i++) {
      let p = b + vec2<i32>(i, j);
      let v = textureLoad(fine, p).x * 2.0 + 1.0;
      textureStore(fine, p, vec4<f32>(v, 0.0, 0.0, 0.0));
      s += v;
    }
  }
  textureStore(coarse, vec2<i32>(id.xy), vec4<f32>(s, 0.0, 0.0, 0.0));
}
";

/// Fine level sampled, coarse level read-write: coarse += sum of the 2x2 block.
const UP_B_WGSL: &str = "
@group(0) @binding(0) var fine: texture_2d<f32>;
@group(0) @binding(1) var coarse: texture_storage_2d<r32float, read_write>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let d = textureDimensions(coarse);
  if (id.x >= d.x || id.y >= d.y) { return; }
  let b = vec2<i32>(id.xy) * 2;
  var s = 0.0;
  for (var j = 0; j < 2; j++) {
    for (var i = 0; i < 2; i++) {
      s += textureLoad(fine, b + vec2<i32>(i, j), 0).x;
    }
  }
  let q = vec2<i32>(id.xy);
  let c = textureLoad(coarse, q).x;
  textureStore(coarse, q, vec4<f32>(c + s, 0.0, 0.0, 0.0));
}
";

/// Fine level read-write, coarse level sampled: fine += coarse[p / 2].
const DOWN_WGSL: &str = "
@group(0) @binding(0) var fine: texture_storage_2d<r32float, read_write>;
@group(0) @binding(1) var coarse: texture_2d<f32>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let d = textureDimensions(fine);
  if (id.x >= d.x || id.y >= d.y) { return; }
  let p = vec2<i32>(id.xy);
  let v = textureLoad(fine, p).x + textureLoad(coarse, p / 2, 0).x;
  textureStore(fine, p, vec4<f32>(v, 0.0, 0.0, 0.0));
}
";

/// Draws one row of the render target per texel row of the chain: rows 0..64 are level 0, then level 1, and so on.
const CHAIN_RENDER_WGSL: &str = "
@group(0) @binding(0) var t: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  let x = f32(i32(i & 1u) * 4 - 1);
  let y = f32(i32(i >> 1u) * 4 - 1);
  return vec4<f32>(x, y, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
  var y = i32(p.y);
  let x = i32(p.x);
  for (var l = 0; l < 5; l++) {
    let h = 64 >> u32(l);
    if (y < h) {
      if (x < h) { return vec4<f32>(textureLoad(t, vec2<i32>(x, y), l).x, 0.0, 0.0, 1.0); }
      return vec4<f32>(-1.0, 0.0, 0.0, 1.0);
    }
    y -= h;
  }
  return vec4<f32>(-2.0, 0.0, 0.0, 1.0);
}
";

fn case3(ctx: &Ctx) -> Result<String, Fail> {
    const N: u32 = 64;
    const LEVELS: u32 = 5;
    const RT_H: u32 = 64 + 32 + 16 + 8 + 4;
    let chain_regions: Vec<Region> = (0..LEVELS).map(|l| (l, 0, N >> l, N >> l)).collect();
    let chain_readback = Readback::new(ctx, &chain_regions, 4);
    let rt_readback = Readback::new(ctx, &[(0, 0, N, RT_H)], 4);
    let level0: Vec<f32> = (0..N * N)
        .map(|i| (((i % N) * 7 + (i / N) * 13) % 5) as f32)
        .collect();
    ctx.scope("case3", || {
        let rw = wgpu::StorageTextureAccess::ReadWrite;
        let wo = wgpu::StorageTextureAccess::WriteOnly;
        let layout_a = ctx.layout(&[
            entry_storage(0, rw, TF::R32Float),
            entry_storage(1, wo, TF::R32Float),
        ]);
        let layout_b = ctx.layout(&[
            entry_texture(0, FLOAT_NF),
            entry_storage(1, rw, TF::R32Float),
        ]);
        let layout_c = ctx.layout(&[
            entry_storage(0, rw, TF::R32Float),
            entry_texture(1, FLOAT_NF),
        ]);
        let up_a = ctx.compute_pipeline(UP_A_WGSL, &layout_a);
        let up_b = ctx.compute_pipeline(UP_B_WGSL, &layout_b);
        let down = ctx.compute_pipeline(DOWN_WGSL, &layout_c);
        let texture = ctx.texture(
            N,
            N,
            1,
            LEVELS,
            TF::R32Float,
            TU::TEXTURE_BINDING | TU::STORAGE_BINDING | TU::COPY_DST | TU::COPY_SRC,
        );
        ctx.upload(&texture, 0, 0, N, N, 4, &f32_bytes(&level0));
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        for k in 0..LEVELS - 1 {
            let fine_size = N >> k;
            let coarse_size = N >> (k + 1);
            let fine = texture.create_view(&level_view(k));
            let coarse = texture.create_view(&level_view(k + 1));
            let group_a = ctx.texture_group(&layout_a, &[&fine, &coarse]);
            run_pass(&mut encoder, &up_a, &group_a, coarse_size, coarse_size);
            let group_b = ctx.texture_group(&layout_b, &[&fine, &coarse]);
            run_pass(&mut encoder, &up_b, &group_b, coarse_size, coarse_size);
            let group_c = ctx.texture_group(&layout_c, &[&fine, &coarse]);
            run_pass(&mut encoder, &down, &group_c, fine_size, fine_size);
        }
        // The renderer: one view over all levels, in the same encoder.
        let render_layout = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: FLOAT_NF,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                }],
            });
        let module = ctx.shader(CHAIN_RENDER_WGSL);
        let pipeline_layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&render_layout)],
                immediate_size: 0,
            });
        let pipeline = ctx
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: None,
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: TF::R32Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            });
        let all_levels = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let render_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &render_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&all_levels),
            }],
        });
        let target = ctx.texture(
            N,
            RT_H,
            1,
            1,
            TF::R32Float,
            TU::RENDER_ATTACHMENT | TU::COPY_SRC,
        );
        let target_view = target.create_view(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &render_group, &[]);
            pass.draw(0..3, 0..1);
        }
        chain_readback.encode(&mut encoder, &texture);
        rt_readback.encode(&mut encoder, &target);
        ctx.queue.submit([encoder.finish()]);
    })?;
    let got_chain = chain_readback.fetch(ctx);
    let got_render = rt_readback.fetch(ctx);

    // Host reference, same order of operations.
    let mut host: Vec<Vec<f32>> = (0..LEVELS as usize)
        .map(|l| {
            let s = (N as usize) >> l;
            if l == 0 {
                level0.clone()
            } else {
                vec![0.0; s * s]
            }
        })
        .collect();
    for k in 0..LEVELS as usize - 1 {
        let s = (N as usize) >> k;
        let t = s / 2;
        for c in 0..t * t {
            let (cx, cy) = (c % t, c / t);
            let mut sum = 0.0f32;
            for j in 0..2 {
                for i in 0..2 {
                    let p = (2 * cy + j) * s + 2 * cx + i;
                    let v = host[k][p] * 2.0 + 1.0;
                    host[k][p] = v;
                    sum += v;
                }
            }
            host[k + 1][c] = sum;
        }
        for c in 0..t * t {
            let (cx, cy) = (c % t, c / t);
            let mut sum = 0.0f32;
            for j in 0..2 {
                for i in 0..2 {
                    sum += host[k][(2 * cy + j) * s + 2 * cx + i];
                }
            }
            host[k + 1][c] += sum;
        }
        for p in 0..s * s {
            let (x, y) = (p % s, p / s);
            host[k][p] += host[k + 1][(y / 2) * t + x / 2];
        }
    }
    let biggest = host.iter().flatten().fold(0.0f32, |a, &b| a.max(b));
    assert!(biggest < 16_777_216.0, "host values left the exact range");
    let mut problems = Vec::new();
    for l in 0..LEVELS as usize {
        if let Some(text) = diff(
            &format!("chain level {l}"),
            &got_chain[l],
            &f32_bytes(&host[l]),
        ) {
            problems.push(text);
        }
    }
    let mut want_render = Vec::new();
    for row in 0..RT_H as usize {
        let mut y = row;
        let mut l = 0;
        while y >= (N as usize) >> l {
            y -= (N as usize) >> l;
            l += 1;
        }
        let s = (N as usize) >> l;
        for x in 0..N as usize {
            want_render.push(if x < s { host[l][y * s + x] } else { -1.0 });
        }
    }
    if let Some(text) = diff(
        "render output (full chain, one view)",
        &got_render[0],
        &f32_bytes(&want_render),
    ) {
        problems.push(text);
    }
    if problems.is_empty() {
        Ok(format!(
            "chain 64..4 and the render pass over all levels equal the host; largest value {biggest}; pairings run: (k rw, k+1 wo), (k sampled, k+1 rw), (k rw, k+1 sampled)"
        ))
    } else {
        Err(Fail::Mismatch(problems.join("; ")))
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Case 4: two layers of one array texture, one sampled and one read-write in the same dispatch.
// ---------------------------------------------------------------------------------------------------------------

const CASE4_WGSL: &str = "
@group(0) @binding(0) var a: texture_2d<f32>;
@group(0) @binding(1) var b: texture_storage_2d<r32float, read_write>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let d = textureDimensions(b);
  if (id.x >= d.x || id.y >= d.y) { return; }
  let p = vec2<i32>(id.xy);
  let v = textureLoad(b, p).x + 2.0 * textureLoad(a, p, 0).x;
  textureStore(b, p, vec4<f32>(v, 0.0, 0.0, 0.0));
}
";

fn case4(ctx: &Ctx) -> Result<String, Fail> {
    const N: u32 = 16;
    let regions: Vec<Region> = vec![(0, 0, N, N), (0, 1, N, N)];
    let readback = Readback::new(ctx, &regions, 4);
    let layer0: Vec<f32> = (0..N * N)
        .map(|i| ((i % N) + (i / N) * 3) as f32 % 11.0)
        .collect();
    let layer1: Vec<f32> = (0..N * N)
        .map(|i| ((i % N) * 5 + (i / N)) as f32 % 13.0)
        .collect();
    ctx.scope("case4", || {
        let layout = ctx.layout(&[
            entry_texture(0, FLOAT_NF),
            entry_storage(1, wgpu::StorageTextureAccess::ReadWrite, TF::R32Float),
        ]);
        let pipeline = ctx.compute_pipeline(CASE4_WGSL, &layout);
        let texture = ctx.texture(
            N,
            N,
            2,
            1,
            TF::R32Float,
            TU::TEXTURE_BINDING | TU::STORAGE_BINDING | TU::COPY_DST | TU::COPY_SRC,
        );
        ctx.upload(&texture, 0, 0, N, N, 4, &f32_bytes(&layer0));
        ctx.upload(&texture, 0, 1, N, N, 4, &f32_bytes(&layer1));
        let v0 = texture.create_view(&layer_view(0));
        let v1 = texture.create_view(&layer_view(1));
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        // Dispatch 1: layer 0 sampled, layer 1 read-write. Dispatch 2: the roles swapped.
        let group = ctx.texture_group(&layout, &[&v0, &v1]);
        run_pass(&mut encoder, &pipeline, &group, N, N);
        let group = ctx.texture_group(&layout, &[&v1, &v0]);
        run_pass(&mut encoder, &pipeline, &group, N, N);
        readback.encode(&mut encoder, &texture);
        ctx.queue.submit([encoder.finish()]);
    })?;
    let got = readback.fetch(ctx);
    let step1: Vec<f32> = layer1
        .iter()
        .zip(&layer0)
        .map(|(b, a)| b + 2.0 * a)
        .collect();
    let step2: Vec<f32> = layer0
        .iter()
        .zip(&step1)
        .map(|(b, a)| b + 2.0 * a)
        .collect();
    let mut problems = Vec::new();
    if let Some(text) = diff("layer 0", &got[0], &f32_bytes(&step2)) {
        problems.push(text);
    }
    if let Some(text) = diff("layer 1", &got[1], &f32_bytes(&step1)) {
        problems.push(text);
    }
    if problems.is_empty() {
        Ok("dispatch 1 (layer 0 sampled, layer 1 read-write) and dispatch 2 (swapped) equal the host".to_owned())
    } else {
        Err(Fail::Mismatch(problems.join("; ")))
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Case 5: a level view bound as sampled reads only that level (levels of different sizes).
// ---------------------------------------------------------------------------------------------------------------

const CASE5_WGSL: &str = "
@group(0) @binding(0) var t: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(1) fn main() {
  let d = textureDimensions(t, 0);
  let n = i32(d.x);
  out[0] = d.x;
  out[1] = d.y;
  out[2] = textureNumLevels(t);
  for (var y = 0; y < n; y++) {
    for (var x = 0; x < n; x++) {
      let idx = u32(y * n + x);
      out[3u + idx] = bitcast<u32>(textureLoad(t, vec2<i32>(x, y), 0).x);
      let uv = (vec2<f32>(f32(x), f32(y)) + vec2<f32>(0.5, 0.5)) / vec2<f32>(f32(d.x), f32(d.y));
      out[3u + u32(n * n) + idx] = bitcast<u32>(textureSampleLevel(t, smp, uv, 0.0).x);
    }
  }
}
";

fn case5(ctx: &Ctx) -> Result<String, Fail> {
    const N: u32 = 16;
    const LEVELS: u32 = 3;
    let mut staging = Vec::new();
    ctx.scope("case5", || {
        let layout = ctx.layout(&[
            entry_texture(0, FLOAT_NF),
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ]);
        let pipeline = ctx.compute_pipeline(CASE5_WGSL, &layout);
        let sampler = ctx
            .device
            .create_sampler(&wgpu::SamplerDescriptor::default());
        let texture = ctx.texture(
            N,
            N,
            1,
            LEVELS,
            TF::R32Float,
            TU::TEXTURE_BINDING | TU::COPY_DST,
        );
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        for l in 0..LEVELS {
            let s = N >> l;
            let data: Vec<f32> = (0..s * s).map(|i| (l * 1000 + i) as f32).collect();
            ctx.upload(&texture, l, 0, s, s, 4, &f32_bytes(&data));
            let size = u64::from(3 + 2 * s * s) * 4;
            let out = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage: BU::STORAGE | BU::COPY_SRC,
                mapped_at_creation: false,
            });
            let stage = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage: BU::COPY_DST | BU::MAP_READ,
                mapped_at_creation: false,
            });
            let view = texture.create_view(&level_view(l));
            let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: out.as_entire_binding(),
                    },
                ],
            });
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&out, 0, &stage, 0, size);
            staging.push(stage);
        }
        ctx.queue.submit([encoder.finish()]);
    })?;
    let mut problems = Vec::new();
    for (l, stage) in staging.iter().enumerate() {
        let s = (N as usize) >> l;
        let got = ctx.read(stage);
        let data: Vec<f32> = (0..s * s).map(|i| (l * 1000 + i) as f32).collect();
        let mut want = vec![s as u32, s as u32, 1];
        want.extend(data.iter().map(|v| v.to_bits()));
        want.extend(data.iter().map(|v| v.to_bits()));
        if let Some(text) = diff(
            &format!("level {l} view ({s}x{s})"),
            &got,
            &u32_bytes(&want),
        ) {
            problems.push(text);
        }
    }
    if problems.is_empty() {
        Ok("views of level 0..2 (16, 8, 4 wide): textureDimensions equals the level size, textureNumLevels is 1, textureLoad(.., 0) and textureSampleLevel(.., 0) (nearest, texel centres) return that level's texels".to_owned())
    } else {
        Err(Fail::Mismatch(problems.join("; ")))
    }
}

// ---------------------------------------------------------------------------------------------------------------
// V1b addendum, cases 6 to 9.
// ---------------------------------------------------------------------------------------------------------------

/// A view of exactly one level of one layer, as a 2-D view.
fn sub_view(level: u32, layer: u32) -> wgpu::TextureViewDescriptor<'static> {
    wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2),
        base_mip_level: level,
        mip_level_count: Some(1),
        base_array_layer: layer,
        array_layer_count: Some(1),
        ..Default::default()
    }
}

/// 2x2 box sum of a square level of `size` texels, in the shaders' order of addition.
fn box_sum(src: &[f32], size: usize) -> Vec<f32> {
    let t = size / 2;
    (0..t * t)
        .map(|i| {
            let (x, y) = (i % t, i / t);
            src[2 * y * size + 2 * x]
                + src[2 * y * size + 2 * x + 1]
                + src[(2 * y + 1) * size + 2 * x]
                + src[(2 * y + 1) * size + 2 * x + 1]
        })
        .collect()
}

fn dispatch_dims(size: u32) -> (u32, u32) {
    (size, size)
}

// Case 6: dependent dispatches on levels in ONE compute pass. Part A: R32Uint, level k sampled, level k+1
// write-only, the dispatch of level k+1 reads what the dispatch of level k wrote. Part B: R32Float, level k
// read-write and level k+1 write-only, then the next dispatch reads and writes level k+1.

fn case6(ctx: &Ctx) -> Result<String, Fail> {
    const N: u32 = 64;
    const LEVELS: u32 = 5;
    let regions: Vec<Region> = (0..LEVELS).map(|l| (l, 0, N >> l, N >> l)).collect();
    let readback_u = Readback::new(ctx, &regions, 4);
    let readback_f = Readback::new(ctx, &regions, 4);
    let level0_u: Vec<u32> = (0..N * N)
        .map(|i| ((i % N) * 31 + (i / N) * 17 + 5) % 251)
        .collect();
    let level0_f: Vec<f32> = (0..N * N)
        .map(|i| (((i % N) * 7 + (i / N) * 13) % 5) as f32)
        .collect();
    ctx.scope("case6", || {
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        // Part A.
        let layout_u = ctx.layout(&[
            entry_texture(0, wgpu::TextureSampleType::Uint),
            entry_storage(1, wgpu::StorageTextureAccess::WriteOnly, TF::R32Uint),
        ]);
        let pipeline_u = ctx.compute_pipeline(CASE1_WGSL, &layout_u);
        let tex_u = ctx.texture(
            N,
            N,
            1,
            LEVELS,
            TF::R32Uint,
            TU::TEXTURE_BINDING | TU::STORAGE_BINDING | TU::COPY_DST | TU::COPY_SRC,
        );
        ctx.upload(&tex_u, 0, 0, N, N, 4, &u32_bytes(&level0_u));
        let views_u: Vec<wgpu::TextureView> = (0..LEVELS)
            .map(|l| tex_u.create_view(&level_view(l)))
            .collect();
        let groups_u: Vec<wgpu::BindGroup> = (0..LEVELS as usize - 1)
            .map(|l| ctx.texture_group(&layout_u, &[&views_u[l], &views_u[l + 1]]))
            .collect();
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline_u);
            for (l, group) in groups_u.iter().enumerate() {
                let (w, h) = dispatch_dims(N >> (l + 1));
                pass.set_bind_group(0, group, &[]);
                pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
            }
        }
        readback_u.encode(&mut encoder, &tex_u);
        // Part B.
        let layout_f = ctx.layout(&[
            entry_storage(0, wgpu::StorageTextureAccess::ReadWrite, TF::R32Float),
            entry_storage(1, wgpu::StorageTextureAccess::WriteOnly, TF::R32Float),
        ]);
        let pipeline_f = ctx.compute_pipeline(UP_A_WGSL, &layout_f);
        let tex_f = ctx.texture(
            N,
            N,
            1,
            LEVELS,
            TF::R32Float,
            TU::TEXTURE_BINDING | TU::STORAGE_BINDING | TU::COPY_DST | TU::COPY_SRC,
        );
        ctx.upload(&tex_f, 0, 0, N, N, 4, &f32_bytes(&level0_f));
        let views_f: Vec<wgpu::TextureView> = (0..LEVELS)
            .map(|l| tex_f.create_view(&level_view(l)))
            .collect();
        let groups_f: Vec<wgpu::BindGroup> = (0..LEVELS as usize - 1)
            .map(|l| ctx.texture_group(&layout_f, &[&views_f[l], &views_f[l + 1]]))
            .collect();
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline_f);
            for (l, group) in groups_f.iter().enumerate() {
                let (w, h) = dispatch_dims(N >> (l + 1));
                pass.set_bind_group(0, group, &[]);
                pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
            }
        }
        readback_f.encode(&mut encoder, &tex_f);
        ctx.queue.submit([encoder.finish()]);
    })?;
    let got_u = readback_u.fetch(ctx);
    let got_f = readback_f.fetch(ctx);
    let mut problems = Vec::new();
    // Host, part A.
    let mut host = level0_u;
    for l in 0..LEVELS as usize {
        if let Some(text) = diff(&format!("A level {l}"), &got_u[l], &u32_bytes(&host)) {
            problems.push(text);
        }
        let s = (N >> l) as usize;
        if l + 1 < LEVELS as usize {
            let t = s / 2;
            host = (0..t * t)
                .map(|i| {
                    let (x, y) = (i % t, i / t);
                    host[2 * y * s + 2 * x]
                        + host[2 * y * s + 2 * x + 1]
                        + host[(2 * y + 1) * s + 2 * x]
                        + host[(2 * y + 1) * s + 2 * x + 1]
                })
                .collect();
        }
    }
    // Host, part B: dispatch k doubles level k (plus one) and writes level k+1 as the sum of the new 2x2 blocks.
    let mut host: Vec<Vec<f32>> = (0..LEVELS as usize)
        .map(|l| {
            let s = (N as usize) >> l;
            if l == 0 {
                level0_f.clone()
            } else {
                vec![0.0; s * s]
            }
        })
        .collect();
    for k in 0..LEVELS as usize - 1 {
        let s = (N as usize) >> k;
        let t = s / 2;
        for c in 0..t * t {
            let (cx, cy) = (c % t, c / t);
            let mut sum = 0.0f32;
            for j in 0..2 {
                for i in 0..2 {
                    let p = (2 * cy + j) * s + 2 * cx + i;
                    let v = host[k][p] * 2.0 + 1.0;
                    host[k][p] = v;
                    sum += v;
                }
            }
            host[k + 1][c] = sum;
        }
    }
    let biggest = host.iter().flatten().fold(0.0f32, |a, &b| a.max(b));
    assert!(biggest < 16_777_216.0, "host values left the exact range");
    for l in 0..LEVELS as usize {
        if let Some(text) = diff(&format!("B level {l}"), &got_f[l], &f32_bytes(&host[l])) {
            problems.push(text);
        }
    }
    if problems.is_empty() {
        Ok("one compute pass, 4 dispatches each: A R32Uint (k sampled, k+1 write-only) and B R32Float (k read-write, k+1 write-only; the next dispatch reads and writes k+1); all 5 levels of both equal the host".to_owned())
    } else {
        Err(Fail::Mismatch(problems.join("; ")))
    }
}

// Case 7: one level as a render pass colour attachment (clear plus a scissored draw), read back, with other levels of
// the same texture used as storage in compute passes of the same encoder, before and after the render pass.

const CASE7_COMPUTE_WGSL: &str = "
@group(0) @binding(0) var fine: texture_storage_2d<r32float, read_write>;
@group(0) @binding(1) var coarse: texture_storage_2d<r32float, write>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let d = textureDimensions(fine);
  if (id.x >= d.x || id.y >= d.y) { return; }
  let p = vec2<i32>(id.xy);
  let v = textureLoad(fine, p).x * 2.0 + 1.0;
  textureStore(fine, p, vec4<f32>(v, 0.0, 0.0, 0.0));
  let c = textureDimensions(coarse);
  if (id.x < c.x && id.y < c.y) {
    textureStore(coarse, p, vec4<f32>(f32(id.x) + 10.0 * f32(id.y), 0.0, 0.0, 0.0));
  }
}
";

const CASE7_RENDER_WGSL: &str = "
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  let x = f32(i32(i & 1u) * 4 - 1);
  let y = f32(i32(i >> 1u) * 4 - 1);
  return vec4<f32>(x, y, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
  return vec4<f32>(f32(i32(p.x)) + 100.0 * f32(i32(p.y)), 0.0, 0.0, 1.0);
}
";

fn case7(ctx: &Ctx) -> Result<String, Fail> {
    const N: u32 = 32;
    const LEVELS: u32 = 3;
    const CLEAR: f32 = 7.0;
    let regions: Vec<Region> = (0..LEVELS).map(|l| (l, 0, N >> l, N >> l)).collect();
    let readback = Readback::new(ctx, &regions, 4);
    let level0: Vec<f32> = (0..N * N)
        .map(|i| (((i % N) * 3 + (i / N) * 5) % 7) as f32)
        .collect();
    ctx.scope("case7", || {
        let rw = wgpu::StorageTextureAccess::ReadWrite;
        let wo = wgpu::StorageTextureAccess::WriteOnly;
        let layout_compute = ctx.layout(&[
            entry_storage(0, rw, TF::R32Float),
            entry_storage(1, wo, TF::R32Float),
        ]);
        let layout_down = ctx.layout(&[
            entry_storage(0, rw, TF::R32Float),
            entry_texture(1, FLOAT_NF),
        ]);
        let pipeline_compute = ctx.compute_pipeline(CASE7_COMPUTE_WGSL, &layout_compute);
        let pipeline_down = ctx.compute_pipeline(DOWN_WGSL, &layout_down);
        let texture = ctx.texture(
            N,
            N,
            1,
            LEVELS,
            TF::R32Float,
            TU::TEXTURE_BINDING
                | TU::STORAGE_BINDING
                | TU::RENDER_ATTACHMENT
                | TU::COPY_DST
                | TU::COPY_SRC,
        );
        ctx.upload(&texture, 0, 0, N, N, 4, &f32_bytes(&level0));
        let view0 = texture.create_view(&level_view(0));
        let view1 = texture.create_view(&level_view(1));
        let view2 = texture.create_view(&level_view(2));
        let module = ctx.shader(CASE7_RENDER_WGSL);
        let pipeline_layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[],
                immediate_size: 0,
            });
        let render = ctx
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: None,
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: TF::R32Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            });
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        // Compute before: level 0 read-write, level 2 write-only.
        let group = ctx.texture_group(&layout_compute, &[&view0, &view2]);
        run_pass(&mut encoder, &pipeline_compute, &group, N, N);
        // Render pass: level 1 is the colour attachment; the scissor leaves the right half at the clear value.
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view1,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: f64::from(CLEAR),
                            g: 0.0,
                            b: 0.0,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&render);
            pass.set_scissor_rect(0, 0, 8, 16);
            pass.draw(0..3, 0..1);
        }
        // Compute after: level 0 read-write, level 1 (just rendered) sampled.
        let group = ctx.texture_group(&layout_down, &[&view0, &view1]);
        run_pass(&mut encoder, &pipeline_down, &group, N, N);
        readback.encode(&mut encoder, &texture);
        ctx.queue.submit([encoder.finish()]);
    })?;
    let got = readback.fetch(ctx);
    let level1: Vec<f32> = (0..16 * 16)
        .map(|i| {
            let (x, y) = (i % 16, i / 16);
            if x < 8 { (x + 100 * y) as f32 } else { CLEAR }
        })
        .collect();
    let level2: Vec<f32> = (0..8 * 8)
        .map(|i| ((i % 8) + 10 * (i / 8)) as f32)
        .collect();
    let n = N as usize;
    let level0_final: Vec<f32> = (0..n * n)
        .map(|i| {
            let (x, y) = (i % n, i / n);
            level0[i] * 2.0 + 1.0 + level1[(y / 2) * 16 + x / 2]
        })
        .collect();
    let mut problems = Vec::new();
    for (l, want) in [&level0_final, &level1, &level2].into_iter().enumerate() {
        if let Some(text) = diff(&format!("level {l}"), &got[l], &f32_bytes(want)) {
            problems.push(text);
        }
    }
    if problems.is_empty() {
        Ok("level 1 (16x16) cleared to 7 and drawn on its left half as a colour attachment (scissor), level 0 read-write and level 2 write-only in a compute pass before, level 0 read-write with level 1 sampled in a compute pass after; all 3 levels equal the host".to_owned())
    } else {
        Err(Fail::Mismatch(problems.join("; ")))
    }
}

// Case 8: a texture of 2 layers x 3 levels, each (level, layer) bound alone, with reads and writes across layers and
// levels. Every dispatch is its own pass.

const CASE8_DOWN_WGSL: &str = "
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<r32float, write>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let d = textureDimensions(dst);
  if (id.x >= d.x || id.y >= d.y) { return; }
  let b = vec2<i32>(id.xy) * 2;
  let s = textureLoad(src, b, 0).x + textureLoad(src, b + vec2<i32>(1, 0), 0).x
        + textureLoad(src, b + vec2<i32>(0, 1), 0).x + textureLoad(src, b + vec2<i32>(1, 1), 0).x;
  textureStore(dst, vec2<i32>(id.xy), vec4<f32>(s, 0.0, 0.0, 0.0));
}
";

fn case8(ctx: &Ctx) -> Result<String, Fail> {
    const N: u32 = 16;
    const LEVELS: u32 = 3;
    const LAYERS: u32 = 2;
    let mut regions: Vec<Region> = Vec::new();
    for layer in 0..LAYERS {
        for l in 0..LEVELS {
            regions.push((l, layer, N >> l, N >> l));
        }
    }
    let readback = Readback::new(ctx, &regions, 4);
    let layer0: Vec<f32> = (0..N * N)
        .map(|i| ((i % N) + (i / N) * 3) as f32 % 11.0)
        .collect();
    let layer1: Vec<f32> = (0..N * N)
        .map(|i| ((i % N) * 5 + (i / N)) as f32 % 13.0)
        .collect();
    ctx.scope("case8", || {
        let rw = wgpu::StorageTextureAccess::ReadWrite;
        let wo = wgpu::StorageTextureAccess::WriteOnly;
        let layout_down = ctx.layout(&[
            entry_texture(0, FLOAT_NF),
            entry_storage(1, wo, TF::R32Float),
        ]);
        let layout_sampled_rw = ctx.layout(&[
            entry_texture(0, FLOAT_NF),
            entry_storage(1, rw, TF::R32Float),
        ]);
        let layout_rw_sampled = ctx.layout(&[
            entry_storage(0, rw, TF::R32Float),
            entry_texture(1, FLOAT_NF),
        ]);
        let down = ctx.compute_pipeline(CASE8_DOWN_WGSL, &layout_down);
        let up_b = ctx.compute_pipeline(UP_B_WGSL, &layout_sampled_rw);
        let same_size = ctx.compute_pipeline(CASE4_WGSL, &layout_sampled_rw);
        let down_rw = ctx.compute_pipeline(DOWN_WGSL, &layout_rw_sampled);
        let texture = ctx.texture(
            N,
            N,
            LAYERS,
            LEVELS,
            TF::R32Float,
            TU::TEXTURE_BINDING | TU::STORAGE_BINDING | TU::COPY_DST | TU::COPY_SRC,
        );
        ctx.upload(&texture, 0, 0, N, N, 4, &f32_bytes(&layer0));
        ctx.upload(&texture, 0, 1, N, N, 4, &f32_bytes(&layer1));
        let view = |level: u32, layer: u32| texture.create_view(&sub_view(level, layer));
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        // Within each layer: level k sampled, level k+1 write-only.
        for layer in 0..LAYERS {
            for k in 0..LEVELS - 1 {
                let group =
                    ctx.texture_group(&layout_down, &[&view(k, layer), &view(k + 1, layer)]);
                run_pass(&mut encoder, &down, &group, N >> (k + 1), N >> (k + 1));
            }
        }
        // Across layers and levels.
        // X1: (level 0, layer 0) read-write += (level 1, layer 1) sampled at p / 2.
        let group = ctx.texture_group(&layout_rw_sampled, &[&view(0, 0), &view(1, 1)]);
        run_pass(&mut encoder, &down_rw, &group, N, N);
        // X2: (level 2, layer 1) read-write += 2x2 sums of (level 1, layer 0) sampled.
        let group = ctx.texture_group(&layout_sampled_rw, &[&view(1, 0), &view(2, 1)]);
        run_pass(&mut encoder, &up_b, &group, N >> 2, N >> 2);
        // X3: (level 0, layer 0) read-write += 2 * (level 0, layer 1) sampled.
        let group = ctx.texture_group(&layout_sampled_rw, &[&view(0, 1), &view(0, 0)]);
        run_pass(&mut encoder, &same_size, &group, N, N);
        readback.encode(&mut encoder, &texture);
        ctx.queue.submit([encoder.finish()]);
    })?;
    let got = readback.fetch(ctx);
    // Host. t[layer][level].
    let mut t: Vec<Vec<Vec<f32>>> = vec![vec![Vec::new(); LEVELS as usize]; LAYERS as usize];
    t[0][0] = layer0;
    t[1][0] = layer1;
    for layer in 0..LAYERS as usize {
        for k in 0..LEVELS as usize - 1 {
            t[layer][k + 1] = box_sum(&t[layer][k], (N as usize) >> k);
        }
    }
    let n = N as usize;
    for p in 0..n * n {
        let (x, y) = (p % n, p / n);
        t[0][0][p] += t[1][1][(y / 2) * (n / 2) + x / 2];
    }
    let fine = box_sum(&t[0][1], n / 2);
    for (c, add) in fine.iter().enumerate() {
        t[1][2][c] += add;
    }
    for p in 0..n * n {
        t[0][0][p] += 2.0 * t[1][0][p];
    }
    let mut problems = Vec::new();
    for layer in 0..LAYERS as usize {
        for l in 0..LEVELS as usize {
            let index = layer * LEVELS as usize + l;
            if let Some(text) = diff(
                &format!("layer {layer} level {l}"),
                &got[index],
                &f32_bytes(&t[layer][l]),
            ) {
                problems.push(text);
            }
        }
    }
    if problems.is_empty() {
        Ok("2 layers x 3 levels (16, 8, 4 wide), every (level, layer) bound alone as a 2-D view: per-layer chains (k sampled, k+1 write-only), then three cross dispatches ((0,0) rw with (1,1) sampled; (2,1) rw with (1,0) sampled; (0,0) rw with (0,1) sampled); all 6 sub-resources equal the host".to_owned())
    } else {
        Err(Fail::Mismatch(problems.join("; ")))
    }
}

// Case 9: the mip filter of samplers. Part a: a trilinear Rgba16Float chain with a linear mip filter. Part b
// (information only): a NonFiltering sampler binding with a sampler whose mip filter is linear, on R32Float.

const CASE9A_WGSL: &str = "
@group(0) @binding(0) var t: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(1) fn main() {
  var lods = array<f32, 5>(0.0, 0.5, 1.0, 1.5, 2.25);
  for (var i = 0u; i < 5u; i++) {
    out[i] = bitcast<u32>(textureSampleLevel(t, smp, vec2<f32>(0.5, 0.5), lods[i]).x);
  }
}
";

const CASE9B_WGSL: &str = "
@group(0) @binding(0) var t: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(1) fn main() {
  var lods = array<f32, 3>(0.0, 0.5, 1.0);
  for (var i = 0u; i < 3u; i++) {
    out[i] = bitcast<u32>(textureSampleLevel(t, smp, vec2<f32>(0.5, 0.5), lods[i]).x);
  }
}
";

fn sampler_layout(
    ctx: &Ctx,
    texture: wgpu::TextureSampleType,
    binding: wgpu::SamplerBindingType,
) -> wgpu::BindGroupLayout {
    ctx.layout(&[
        entry_texture(0, texture),
        wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Sampler(binding),
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 2,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
    ])
}

fn out_buffers(ctx: &Ctx, size: u64) -> (wgpu::Buffer, wgpu::Buffer) {
    let out = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: BU::STORAGE | BU::COPY_SRC,
        mapped_at_creation: false,
    });
    let stage = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: BU::COPY_DST | BU::MAP_READ,
        mapped_at_creation: false,
    });
    (out, stage)
}

fn sampler_group(
    ctx: &Ctx,
    layout: &wgpu::BindGroupLayout,
    view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    out: &wgpu::Buffer,
) -> wgpu::BindGroup {
    ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: out.as_entire_binding(),
            },
        ],
    })
}

fn case9(ctx: &Ctx) -> Result<String, Fail> {
    // Part a.
    const N: u32 = 16;
    const LEVELS: u32 = 4;
    let constants = [1.0f32, 2.0, 4.0, 8.0];
    let stage = ctx.scope("case9a", || {
        let layout = sampler_layout(
            ctx,
            wgpu::TextureSampleType::Float { filterable: true },
            wgpu::SamplerBindingType::Filtering,
        );
        let pipeline = ctx.compute_pipeline(CASE9A_WGSL, &layout);
        let texture = ctx.texture(
            N,
            N,
            1,
            LEVELS,
            TF::Rgba16Float,
            TU::TEXTURE_BINDING | TU::COPY_DST,
        );
        for (l, c) in constants.iter().enumerate() {
            let s = N >> l;
            let half = f32_to_f16(*c, true);
            let data: Vec<u16> = (0..s * s * 4).map(|_| half).collect();
            ctx.upload(&texture, l as u32, 0, s, s, 8, &u16_bytes(&data));
        }
        let sampler = ctx.device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let (out, stage) = out_buffers(ctx, 32);
        let group = sampler_group(ctx, &layout, &view, &sampler, &out);
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&out, 0, &stage, 0, 32);
        ctx.queue.submit([encoder.finish()]);
        stage
    })?;
    let got = ctx.read(&stage);
    // Weights 0, 1/2, 0, 1/2, 1/4 between neighbouring levels: exact in f32.
    let want: [f32; 5] = [1.0, 1.5, 2.0, 3.0, 5.0];
    let mut want_bytes = f32_bytes(&want);
    want_bytes.extend_from_slice(&[0; 12]);
    let part_a = diff(
        "trilinear samples (lod 0, .5, 1, 1.5, 2.25)",
        &got,
        &want_bytes,
    );

    // Part b: information only.
    let info = match ctx.scope("case9b-create", || {
        let layout = sampler_layout(ctx, FLOAT_NF, wgpu::SamplerBindingType::NonFiltering);
        let texture = ctx.texture(4, 4, 1, 2, TF::R32Float, TU::TEXTURE_BINDING | TU::COPY_DST);
        ctx.upload(&texture, 0, 0, 4, 4, 4, &f32_bytes(&[1.0; 16]));
        ctx.upload(&texture, 1, 0, 2, 2, 4, &f32_bytes(&[3.0; 4]));
        let sampler = ctx.device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let (out, stage) = out_buffers(ctx, 16);
        let group = sampler_group(ctx, &layout, &view, &sampler, &out);
        (layout, group, out, stage, texture, sampler)
    }) {
        Err(text) => format!("REFUSED at bind group creation: {text}"),
        Ok((layout, group, out, stage, _texture, _sampler)) => {
            match ctx.scope("case9b-run", || {
                let pipeline = ctx.compute_pipeline(CASE9B_WGSL, &layout);
                let mut encoder = ctx.device.create_command_encoder(&Default::default());
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&pipeline);
                    pass.set_bind_group(0, &group, &[]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
                encoder.copy_buffer_to_buffer(&out, 0, &stage, 0, 16);
                ctx.queue.submit([encoder.finish()]);
            }) {
                Err(text) => format!("ACCEPTED at bind group creation, REFUSED later: {text}"),
                Ok(()) => {
                    let bytes = ctx.read(&stage);
                    let value = |i: usize| {
                        f32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().expect("4 bytes"))
                    };
                    format!(
                        "ACCEPTED by wgpu (no validation text); samples at lod 0, 0.5, 1 of levels filled 1.0 and 3.0: {}, {}, {}",
                        value(0),
                        value(1),
                        value(2)
                    )
                }
            }
        }
    };
    println!(
        "INFO (iv-b) NonFiltering sampler binding with a linear mip filter sampler on R32Float: {info}"
    );
    match part_a {
        None => Ok(format!(
            "(iv-a) Rgba16Float chain, 4 levels, linear mip filter: samples equal the host (1, 1.5, 2, 3, 5). (iv-b) {info}"
        )),
        Some(text) => Err(Fail::Mismatch(text)),
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Kill-rule measurement: the copy-based fallback, levels as separate textures copied into a chain.
// ---------------------------------------------------------------------------------------------------------------

fn copy_cost(ctx: &Ctx) {
    println!(
        "\n== COPY COST (kill rule fired or a case did not pass): per-dispatch copy of an R32Float chain =="
    );
    println!(
        "method: one encoder with one copy_texture_to_texture per level (separate level textures into one chain), submit, poll wait; wall time; median of 20 after 5 warm-up, one process"
    );
    for n in [1024u32, 2048] {
        let levels = n.ilog2() + 1;
        let result = ctx.scope("copy-cost", || {
            let chain = ctx.texture(
                n,
                n,
                1,
                levels,
                TF::R32Float,
                TU::TEXTURE_BINDING | TU::COPY_DST,
            );
            let parts: Vec<wgpu::Texture> = (0..levels)
                .map(|l| {
                    ctx.texture(
                        n >> l,
                        n >> l,
                        1,
                        1,
                        TF::R32Float,
                        TU::STORAGE_BINDING | TU::COPY_SRC,
                    )
                })
                .collect();
            let mut times: Vec<Duration> = Vec::new();
            for i in 0..25 {
                let start = Instant::now();
                let mut encoder = ctx.device.create_command_encoder(&Default::default());
                for (l, part) in parts.iter().enumerate() {
                    let s = n >> l;
                    encoder.copy_texture_to_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: part,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        wgpu::TexelCopyTextureInfo {
                            texture: &chain,
                            mip_level: l as u32,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        wgpu::Extent3d {
                            width: s,
                            height: s,
                            depth_or_array_layers: 1,
                        },
                    );
                }
                ctx.queue.submit([encoder.finish()]);
                ctx.device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .expect("poll");
                if i >= 5 {
                    times.push(start.elapsed());
                }
            }
            times.sort();
            times[times.len() / 2]
        });
        match result {
            Ok(median) => println!(
                "COPY COST {n}x{n} ({levels} levels, {} MiB copied): median {:.1} us",
                (u64::from(n) * u64::from(n) * 4 * 4 / 3) >> 20,
                median.as_secs_f64() * 1e6
            ),
            Err(text) => println!("COPY COST {n}x{n}: error {text}"),
        }
    }
}

fn main() {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::all();
    // Whether the Vulkan validation layer can be active: wgpu asks for it only when the VALIDATION flag is set (the
    // default of a debug build, off in a release build) and the layer is installed; the loader can also enable layers
    // from the environment.
    println!(
        "VALIDATION: instance flags {:?}; VALIDATION flag set: {}; VK_INSTANCE_LAYERS={:?}; VK_LOADER_LAYERS_ENABLE={:?}",
        descriptor.flags,
        descriptor.flags.contains(wgpu::InstanceFlags::VALIDATION),
        std::env::var("VK_INSTANCE_LAYERS").ok(),
        std::env::var("VK_LOADER_LAYERS_ENABLE").ok()
    );
    let instance = wgpu::Instance::new(descriptor);
    let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()));
    println!("ADAPTERS enumerated: {}", adapters.len());
    for (index, adapter) in adapters.iter().enumerate() {
        let info = adapter.get_info();
        println!(
            "ADAPTER {index}: name={:?} type={:?} backend={:?} driver={:?} driver_info={:?}",
            info.name, info.device_type, info.backend, info.driver, info.driver_info
        );
    }
    let adapter = adapters
        .iter()
        .find(|a| a.get_info().device_type == wgpu::DeviceType::DiscreteGpu)
        .or(adapters.first())
        .expect("no adapter");
    println!("USING: {}", adapter.get_info().name);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("texv1"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        ..Default::default()
    }))
    .expect("request_device");
    device.on_uncaptured_error(Arc::new(|error| println!("UNCAPTURED ERROR: {error}")));
    let ctx = Ctx { device, queue };

    type Case = fn(&Ctx) -> Result<String, Fail>;
    let cases: [(&str, Case); 9] = [
        (
            "1 R32Uint chain, level k sampled, level k+1 write-only storage",
            case1,
        ),
        (
            "2 Rgba16Float chain, level k sampled, level k+1 write-only storage",
            case2,
        ),
        (
            "3 R32Float chain (Breeze): k read-write with k+1 sampled and reverse, then render of all levels",
            case3,
        ),
        (
            "4 array texture, layer 0 sampled and layer 1 read-write in one dispatch",
            case4,
        ),
        ("5 level view bound as sampled reads only that level", case5),
        (
            "6 (i) dependent dispatches on levels in ONE compute pass (R32Uint and R32Float chains)",
            case6,
        ),
        (
            "7 (ii) one level as a render pass colour attachment, beside storage levels of the same texture",
            case7,
        ),
        (
            "8 (iii) 2 layers x 3 levels, each (level, layer) bound alone, reads and writes across them",
            case8,
        ),
        (
            "9 (iv) trilinear Rgba16Float chain; NonFiltering sampler with a linear mip filter on R32Float (info)",
            case9,
        ),
    ];
    let mut all_pass = true;
    for (name, case) in cases {
        match case(&ctx) {
            Ok(note) => println!("CASE {name}: PASS: {note}"),
            Err(Fail::Refused(text)) => {
                all_pass = false;
                println!("CASE {name}: REFUSED: {text}");
            }
            Err(Fail::Mismatch(text)) => {
                all_pass = false;
                println!("CASE {name}: MISMATCH: {text}");
            }
        }
    }
    println!(
        "\nSUMMARY: {}",
        if all_pass {
            "all nine cases pass on this adapter (provisional until the other adapters run)"
        } else {
            "at least one case did not pass on this adapter"
        }
    );
    if !all_pass {
        copy_cost(&ctx);
        std::process::exit(1);
    }
}
