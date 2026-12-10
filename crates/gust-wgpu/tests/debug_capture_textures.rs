//! Capture of a texture kernel under `GUST_DEBUG=1` (slice m15.texcap, M15 item 2): the same rules as
//! `debug_capture.rs`. A debug kernel has a hidden last buffer that a launch supplies; `capture` launches nothing, so
//! its call check judges the call over the buffers, textures and samplers the call binds. The capture is accepted,
//! `run_element` and `run_all` replay the twin, and `trace_element` shows a texture store as a store event (m15.texstore).
//!
//! The file builds with and without `GUST_DEBUG=1` and is declared `test = false` in the manifest for the same reason as
//! `debug_capture.rs`: it reads `GUST_DEBUG` at compile time. `Step::DebugGpu` runs it with the switch on. The
//! `if !debug_build()` branches are never run by a gate.

mod common;

use gust::capture::ReplayError;
use gust::math::Vec4;
use gust::texture::{
    Address, Filter, R32Float, R32Uint, Rgba32Float, SamplerOptions, TextureOptions, TextureUse,
};
use gust::{Access, Extent, LengthRule, Resource, pod_slice_as_bytes};
use gust_wgpu::{
    BufferBinding, BufferDispatch, DeviceOptions, GpuBufferAccess, HeadlessDevice, OwnedTexture2d,
};

#[gust::gpu_module]
mod dtex {
    /// Loads a sampled texel into a buffer.
    #[kernel(workgroup_size(4, 4, 1))]
    pub fn load_into(
        id: SV_DispatchThreadID,
        src: Texture2D<f32>,
        mut out: RWStructuredBuffer<f32>,
    ) {
        if id.x < src.width() && id.y < src.height() {
            let v = src.load(id.x, id.y);
            out[id.y * src.width() + id.x] = v + 1.0f32;
        }
    }

    /// A store into a write-only texture: the trace shows it as a texture store event.
    #[kernel(workgroup_size(4, 4, 1))]
    pub fn paint(id: SV_DispatchThreadID, mut out: WriteTexture2D<Rgba32Float>) {
        if id.x < out.width() && id.y < out.height() {
            out.store(
                id.x,
                id.y,
                Vec4::new(id.x as f32, id.y as f32, 1.0f32, 1.0f32),
            );
        }
    }

    /// A `let` of a loaded texel, for each texel type the carrier has: the trace shows its value.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn trace_f(id: SV_DispatchThreadID, src: Texture2D<f32>, mut out: RWStructuredBuffer<f32>) {
        let v = src.load(2u32, 1u32);
        out[id.x] = v;
    }

    #[kernel(workgroup_size(1, 1, 1))]
    pub fn trace_v4(
        id: SV_DispatchThreadID,
        src: Texture2D<Vec4>,
        mut out: RWStructuredBuffer<Vec4>,
    ) {
        let v = src.load(2u32, 1u32);
        out[id.x] = v;
    }

    #[kernel(workgroup_size(1, 1, 1))]
    pub fn trace_u(id: SV_DispatchThreadID, src: Texture2D<u32>, mut out: RWStructuredBuffer<u32>) {
        let v = src.load(2u32, 1u32);
        out[id.x] = v;
    }

    /// A `let` of a nearest `sample` at a texel centre (texel 2 of 6 across, texel 2 of 5 down), with a sampler.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn trace_s(
        id: SV_DispatchThreadID,
        src: Texture2D<f32>,
        smp: Sampler,
        mut out: RWStructuredBuffer<f32>,
    ) {
        let v = src.sample(smp, 0.5f32 / 6.0f32 * 5.0f32, 0.5f32);
        out[id.x] = v;
    }

    /// A load past the end of the texture: the twin panics, and the trace keeps the events up to it.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn trace_far(
        id: SV_DispatchThreadID,
        src: Texture2D<f32>,
        mut out: RWStructuredBuffer<f32>,
    ) {
        let near = src.load(0u32, 0u32);
        let far = src.load(100u32 + id.x, 0u32);
        out[id.x] = near + far;
    }

    /// A load past the width and a store past the height of a read-write storage texture, from one invocation
    /// (m15.texelchk): two texel faults under the switch.
    #[kernel(workgroup_size(1, 1, 1))]
    pub fn far_texels(
        id: SV_DispatchThreadID,
        mut field: StorageTexture2D<R32Uint>,
        mut out: RWStructuredBuffer<u32>,
    ) {
        let v = field.load(100u32 + id.x, 0u32);
        field.store(0u32, 50u32 + id.x, 7u32);
        out[id.x] = v;
    }

    /// An in-place update of a read-write storage texture.
    #[kernel(workgroup_size(4, 4, 1))]
    pub fn bump(id: SV_DispatchThreadID, mut field: StorageTexture2D<R32Uint>) {
        if id.x < field.width() && id.y < field.height() {
            let v = field.load(id.x, id.y);
            field.store(id.x, id.y, v + 5u32);
        }
    }
}

/// Whether this test binary was built with `GUST_DEBUG=1`.
fn debug_build() -> bool {
    option_env!("GUST_DEBUG") == Some("1")
}

const W: u32 = 6;
const H: u32 = 5;

fn device() -> HeadlessDevice {
    let device = HeadlessDevice::with_options(DeviceOptions::default().with_capture(true))
        .expect("Vulkan adapter required; this test must not silently skip");
    eprintln!(
        "debug_capture_textures adapter: {}",
        device.adapter_info().name
    );
    device
}

#[test]
fn the_switch_decides_whether_the_texture_kernels_are_debug_kernels() {
    assert_eq!(dtex::load_into::DESCRIPTOR.debug.is_some(), debug_build());
    assert_eq!(dtex::trace_f::DESCRIPTOR.debug.is_some(), debug_build());
    // A texture store is a checked access under the switch (m15.texelchk), so `paint` is a debug kernel there and a plain
    // one without it; the other tests of this file capture it all the same.
    assert_eq!(dtex::paint::DESCRIPTOR.debug.is_some(), debug_build());
}

#[test]
fn a_debug_texture_kernel_is_captured_and_replays_the_gpu_result() {
    let device = device();
    let extent = Extent::new(W, H, 1);
    let input: Vec<f32> = (0..W * H).map(|i| i as f32 * 0.5).collect();
    let src = device
        .create_texture_2d::<R32Float>(W, H, TextureUse::SAMPLED)
        .unwrap();
    device.write_texture(&src, &input).unwrap();
    let out = device.create_typed_buffer(
        "out",
        &vec![0.0f32; (W * H) as usize],
        GpuBufferAccess::ReadWrite,
    );
    let _ = device.take_debug_launches();

    let call = dtex::load_into::call_extent(extent, &src, &out);
    let captured = dtex::load_into::capture(&device, &call)
        .expect("a debug kernel's call is captured: the hidden buffer is not the call's");
    assert!(device.take_debug_reports().is_empty());
    assert!(
        device.take_debug_launches().is_empty(),
        "a capture launches nothing"
    );
    dtex::load_into::dispatch_extent(&device, extent, &src, &out).unwrap();
    let want: Vec<f32> = input.iter().map(|v| v + 1.0).collect();
    let gpu = device.read_typed_buffer::<f32>(&out).unwrap();
    assert_eq!(
        pod_slice_as_bytes(&gpu),
        pod_slice_as_bytes(&want),
        "the GPU result"
    );

    captured.run_all().unwrap();
    assert_eq!(
        pod_slice_as_bytes(&captured.buffer::<f32>("out").unwrap().read()),
        pod_slice_as_bytes(&gpu),
        "the twin's outputs are the GPU's"
    );
    assert_eq!(
        pod_slice_as_bytes(&captured.texture::<R32Float>("src").unwrap().read()),
        pod_slice_as_bytes(&input)
    );
}

#[test]
fn a_texture_store_is_a_store_event_in_the_element_trace() {
    let device = device();
    let extent = Extent::new(W, H, 1);
    let out = device
        .create_texture_2d::<Rgba32Float>(W, H, TextureUse::STORAGE)
        .unwrap();
    device
        .write_texture(&out, &vec![Vec4::splat(-1.0); (W * H) as usize])
        .unwrap();
    let captured = dtex::paint::capture(&device, &dtex::paint::call_extent(extent, &out)).unwrap();

    if !debug_build() {
        // Without the switch there is no traced copy: the trace says so, the replay still works.
        assert!(matches!(
            captured.trace_element([2, 1, 0]),
            Err(ReplayError::NotTraced)
        ));
        captured.run_element([2, 1, 0]).unwrap();
        return;
    }
    let trace = captured.trace_element([2, 1, 0]).unwrap();
    assert!(trace.panicked.is_none(), "{trace}");
    // The store event sits at the line of the store in the kernel above, with the texel and the value stored.
    let store_line = 1 + include_str!("debug_capture_textures.rs")
        .lines()
        .position(|line| line.contains("out.store("))
        .expect("the kernel stores into the texture") as u32;
    let stores: Vec<(u32, String)> = trace
        .events
        .iter()
        .filter(|event| matches!(event.kind, gust::trace::TraceKind::TextureStore { .. }))
        .map(|event| (event.line, event.kind.to_string()))
        .collect();
    assert_eq!(
        stores,
        [(store_line, "out[(2, 1)] = (2.0, 1.0, 1.0, 1.0)".to_owned())],
        "a texture store is one store event, at its own line: {trace}"
    );
    assert!(
        !trace
            .events
            .iter()
            .any(|event| event.kind.to_string().starts_with("untraced")),
        "{trace}"
    );
    let json = trace.to_json();
    assert!(
        json.contains("\"kind\":\"texture_store\",\"texture\":\"out\",\"x\":\"2\",\"y\":\"1\",\"value\":\"(2.0, 1.0, 1.0, 1.0)\",\"text\":\"out[(2, 1)] = (2.0, 1.0, 1.0, 1.0)\"}"),
        "{json}"
    );
    // The trace ran the body: the texel is written, and only that texel.
    let copy = captured.texture::<Rgba32Float>("out").unwrap().read();
    for (i, texel) in copy.iter().enumerate() {
        let (x, y) = (i as u32 % W, i as u32 / W);
        let want = if (x, y) == (2, 1) {
            Vec4::new(2.0, 1.0, 1.0, 1.0)
        } else {
            Vec4::splat(-1.0)
        };
        assert_eq!(
            pod_slice_as_bytes(&[*texel]),
            pod_slice_as_bytes(&[want]),
            "texel ({x}, {y})"
        );
    }
}

/// The text of the `let v` event of a trace, or `None` when the trace has none.
fn let_v(trace: &gust::trace::ElementTrace) -> Option<String> {
    trace
        .events
        .iter()
        .map(|event| event.kind.to_string())
        .find(|text| text.starts_with("let v = "))
}

#[test]
fn a_let_of_a_loaded_texel_traces_the_host_texel_for_f32_vec4_and_u32() {
    let device = device();
    // Texel (2, 1) of a W by H texture is index W + 2 (row-major).
    let at = (W + 2) as usize;

    let floats: Vec<f32> = (0..W * H).map(|i| i as f32 * 0.5 + 0.25).collect();
    let src = device
        .create_texture_2d::<R32Float>(W, H, TextureUse::SAMPLED)
        .unwrap();
    device.write_texture(&src, &floats).unwrap();
    let out = device.create_typed_buffer("out", &[0.0f32], GpuBufferAccess::ReadWrite);
    let captured = dtex::trace_f::capture(&device, &dtex::trace_f::call(1, &src, &out)).unwrap();

    let vecs: Vec<Vec4> = (0..W * H)
        .map(|i| Vec4::new(i as f32, i as f32 * 0.5, -1.5, 8.0))
        .collect();
    let src4 = device
        .create_texture_2d::<Rgba32Float>(W, H, TextureUse::SAMPLED)
        .unwrap();
    device.write_texture(&src4, &vecs).unwrap();
    let out4 = device.create_typed_buffer("out", &[Vec4::splat(0.0)], GpuBufferAccess::ReadWrite);
    let captured4 =
        dtex::trace_v4::capture(&device, &dtex::trace_v4::call(1, &src4, &out4)).unwrap();

    let uints: Vec<u32> = (0..W * H).map(|i| 1000 + i * 7).collect();
    let srcu = device
        .create_texture_2d::<R32Uint>(W, H, TextureUse::SAMPLED)
        .unwrap();
    device.write_texture(&srcu, &uints).unwrap();
    let outu = device.create_typed_buffer("out", &[0u32], GpuBufferAccess::ReadWrite);
    let captureu = dtex::trace_u::capture(&device, &dtex::trace_u::call(1, &srcu, &outu)).unwrap();

    if !debug_build() {
        assert!(matches!(
            captured.trace_element([0, 0, 0]),
            Err(ReplayError::NotTraced)
        ));
        return;
    }
    let f = floats[at];
    let v = vecs[at];
    let trace = captured.trace_element([0, 0, 0]).unwrap();
    assert_eq!(let_v(&trace), Some(format!("let v = {f:?}")), "{trace}");
    let trace = captured4.trace_element([0, 0, 0]).unwrap();
    assert_eq!(
        let_v(&trace),
        Some(format!(
            "let v = ({:?}, {:?}, {:?}, {:?})",
            v.x, v.y, v.z, v.w
        )),
        "{trace}"
    );
    let trace = captureu.trace_element([0, 0, 0]).unwrap();
    assert_eq!(
        let_v(&trace),
        Some(format!("let v = {:?}", uints[at])),
        "{trace}"
    );
}

/// A store into a read-write storage texture after a load: the event carries the texel and the new value, and comes
/// after the `let` of the loaded texel.
#[test]
fn a_storage_texture_store_traces_its_texel_and_computed_value() {
    let device = device();
    let extent = Extent::new(W, H, 1);
    let input: Vec<u32> = (0..W * H).collect();
    let field = device
        .create_texture_2d::<R32Uint>(W, H, TextureUse::STORAGE)
        .unwrap();
    device.write_texture(&field, &input).unwrap();
    let captured = dtex::bump::capture(&device, &dtex::bump::call_extent(extent, &field)).unwrap();
    if !debug_build() {
        assert!(matches!(
            captured.trace_element([3, 2, 0]),
            Err(ReplayError::NotTraced)
        ));
        return;
    }
    // Texel (3, 2) holds 2 * W + 3 = 15, so the kernel stores 20 there.
    let trace = captured.trace_element([3, 2, 0]).unwrap();
    assert!(trace.panicked.is_none(), "{trace}");
    let texts: Vec<String> = trace
        .events
        .iter()
        .map(|event| event.kind.to_string())
        .collect();
    let load = texts.iter().position(|text| text == "let v = 15");
    let store = texts.iter().position(|text| text == "field[(3, 2)] = 20");
    assert!(
        matches!((load, store), (Some(a), Some(b)) if a < b),
        "{trace}"
    );
    assert!(
        trace
            .to_json()
            .contains("\"kind\":\"texture_store\",\"texture\":\"field\",\"x\":\"3\",\"y\":\"2\",\"value\":\"20\""),
        "{trace}"
    );
}

#[test]
fn a_debug_storage_texture_is_restored_before_each_replay() {
    let device = device();
    let extent = Extent::new(W, H, 1);
    let input: Vec<u32> = (0..W * H).collect();
    let field = device
        .create_texture_2d::<R32Uint>(W, H, TextureUse::STORAGE)
        .unwrap();
    device.write_texture(&field, &input).unwrap();
    let captured = dtex::bump::capture(&device, &dtex::bump::call_extent(extent, &field)).unwrap();
    dtex::bump::dispatch_extent(&device, extent, &field).unwrap();
    let want: Vec<u32> = input.iter().map(|v| v + 5).collect();
    assert_eq!(device.read_texture(&field).unwrap(), want, "the GPU result");
    captured.run_all().unwrap();
    captured.run_all().unwrap();
    assert_eq!(
        captured.texture::<R32Uint>("field").unwrap().read(),
        want,
        "the second run starts from the captured texels"
    );
}

#[test]
fn a_let_of_a_nearest_sample_traces_the_host_texel() {
    let device = device();
    // Texel (2, 2) of a W by H texture is index 2 * W + 2 (row-major); the kernel samples at its centre.
    let at = (2 * W + 2) as usize;
    let floats: Vec<f32> = (0..W * H).map(|i| i as f32 * 0.5 + 0.25).collect();
    let src = device
        .create_texture_2d::<R32Float>(W, H, TextureUse::SAMPLED)
        .unwrap();
    device.write_texture(&src, &floats).unwrap();
    let options = SamplerOptions::new(Filter::Nearest, Address::ClampToEdge);
    let smp = device.create_sampler(options).unwrap();
    let out = device.create_typed_buffer("out", &[0.0f32], GpuBufferAccess::ReadWrite);
    let captured =
        dtex::trace_s::capture(&device, &dtex::trace_s::call(1, &src, &smp, &out)).unwrap();
    assert_eq!(captured.sampler("smp"), Some(options));

    if !debug_build() {
        assert!(matches!(
            captured.trace_element([0, 0, 0]),
            Err(ReplayError::NotTraced)
        ));
        return;
    }
    dtex::trace_s::dispatch(&device, 1, &src, &smp, &out).unwrap();
    let gpu = device.read_typed_buffer::<f32>(&out).unwrap();
    assert_eq!(gpu[0], floats[at], "the GPU sampled the host texel");
    let trace = captured.trace_element([0, 0, 0]).unwrap();
    assert_eq!(
        let_v(&trace),
        Some(format!("let v = {:?}", floats[at])),
        "{trace}"
    );
}

#[test]
fn a_storage_texture_traced_twice_starts_from_the_captured_texels_both_times() {
    let device = device();
    let extent = Extent::new(W, H, 1);
    let input: Vec<u32> = (0..W * H).map(|i| 100 + i).collect();
    let field = device
        .create_texture_2d::<R32Uint>(W, H, TextureUse::STORAGE)
        .unwrap();
    device.write_texture(&field, &input).unwrap();
    let captured = dtex::bump::capture(&device, &dtex::bump::call_extent(extent, &field)).unwrap();
    if !debug_build() {
        assert!(matches!(
            captured.trace_element([2, 1, 0]),
            Err(ReplayError::NotTraced)
        ));
        return;
    }
    let at = (W + 2) as usize;
    for round in 0..2 {
        let trace = captured.trace_element([2, 1, 0]).unwrap();
        assert!(trace.panicked.is_none(), "{trace}");
        let after = captured.texture::<R32Uint>("field").unwrap().read();
        assert_eq!(
            after[at],
            input[at] + 5,
            "round {round}: bumped once, not twice"
        );
        let others: Vec<(usize, u32)> = after
            .iter()
            .copied()
            .enumerate()
            .filter(|(i, v)| *i != at && *v != input[*i])
            .collect();
        assert!(
            others.is_empty(),
            "round {round}: only one texel changed: {others:?}"
        );
    }
}

#[test]
fn a_load_past_the_texture_gives_a_trace_with_the_panic_and_the_events_before_it() {
    let device = device();
    let src = device
        .create_texture_2d::<R32Float>(W, H, TextureUse::SAMPLED)
        .unwrap();
    device
        .write_texture(&src, &vec![1.5f32; (W * H) as usize])
        .unwrap();
    let out = device.create_typed_buffer("out", &[0.0f32], GpuBufferAccess::ReadWrite);
    let captured =
        dtex::trace_far::capture(&device, &dtex::trace_far::call(1, &src, &out)).unwrap();
    if !debug_build() {
        assert!(matches!(
            captured.trace_element([0, 0, 0]),
            Err(ReplayError::NotTraced)
        ));
        return;
    }
    let trace = captured
        .trace_element([0, 0, 0])
        .expect("a panic inside the body is a trace, not an error");
    assert!(trace.panicked.is_some(), "the far load panics: {trace}");
    let near = trace
        .events
        .iter()
        .map(|event| event.kind.to_string())
        .find(|text| text.starts_with("let near = "));
    assert_eq!(near, Some("let near = 1.5".to_owned()), "{trace}");
    assert!(
        let_v_named(&trace, "far").is_none(),
        "the let that panicked has no value: {trace}"
    );
}

/// The text of the `let <name>` event of a trace, or `None` when the trace has none.
fn let_v_named(trace: &gust::trace::ElementTrace, name: &str) -> Option<String> {
    let prefix = format!("let {name} = ");
    trace
        .events
        .iter()
        .map(|event| event.kind.to_string())
        .find(|text| text.starts_with(&prefix))
}

/// A load past the width and a store past the height are two GUST-R0001 faults of the one invocation, each with the
/// coordinate and the extent of its own axis and the site of its own call (m15.texelchk, D407); the kernel's own
/// access runs as without the check (record, then run).
#[test]
fn a_texel_load_and_store_past_the_texture_are_reported_with_their_axis_and_site() {
    assert!(debug_build(), "this test runs under GUST_DEBUG=1 only");
    let device = device();
    let field = device
        .create_texture_2d::<R32Uint>(W, H, TextureUse::STORAGE)
        .unwrap();
    device
        .write_texture(&field, &vec![9u32; (W * H) as usize])
        .unwrap();
    let out = device.create_typed_buffer("out", &[0u32], GpuBufferAccess::ReadWrite);
    let _ = device.take_debug_reports();
    dtex::far_texels::dispatch_extent(&device, Extent::new(1, 1, 1), &field, &out).unwrap();
    // What the access itself does past the texture is unspecified (KM-12, measured on one adapter): printed, not asserted.
    eprintln!(
        "debug_capture_textures: texels unchanged after the out-of-range store: {}",
        device.read_texture(&field).unwrap() == vec![9u32; (W * H) as usize]
    );
    let reports = device.take_debug_reports();
    assert_eq!(reports.len(), 1, "{reports:?}");
    let faults = &reports[0].faults;
    assert_eq!(faults.len(), 2, "{}", reports[0]);
    let texts: Vec<String> = faults.iter().map(ToString::to_string).collect();
    for fault in faults {
        assert_eq!(fault.kind, gust::debug::FaultKind::Index);
        assert_eq!(fault.element, [0, 0, 0]);
        assert!(
            fault.site.file.ends_with("debug_capture_textures.rs"),
            "{texts:?}"
        );
    }
    assert_eq!(faults[0].args, [100, W], "the load: x against the width");
    assert!(faults[0].site.text.contains("load"), "{texts:?}");
    assert_eq!(faults[1].args, [50, H], "the store: y against the height");
    assert!(faults[1].site.text.contains("store"), "{texts:?}");
    assert!(faults[1].site.line > faults[0].site.line, "{texts:?}");
    assert!(
        texts[0]
            .starts_with("GUST-R0001 index out of bounds: index 100, length 6, in `field.load("),
        "{texts:?}"
    );
}

/// A level and a layer bound to a debug kernel (m15.dbgforms, D403): the kernel sees the sub-resource's own size, each
/// launch makes one report, a store inside the output is clean, and a store one past a short output is reported at the
/// last texel of that level, by its own coordinates.
#[test]
fn a_level_and_a_layer_bound_to_a_debug_kernel_are_reported_at_their_own_size() {
    assert!(debug_build(), "this test runs under GUST_DEBUG=1 only");
    let handle = common::device_handle();
    let device: &HeadlessDevice = &handle;
    let options = TextureOptions::new()
        .with_uses(TextureUse::SAMPLED)
        .with_mip_levels(2)
        .with_layers(2);
    let texture: OwnedTexture2d<R32Float> =
        OwnedTexture2d::zeroed_on(&handle, 8, 4, options).unwrap();
    let seed = |level: u32, layer: u32, texels: u32| -> Vec<f32> {
        (0..texels)
            .map(|i| (level * 1000 + layer * 100 + i) as f32)
            .collect()
    };
    for (level, layer) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
        let sub = texture.sub(level, layer).unwrap();
        let texels = seed(level, layer, sub.width() * sub.height());
        device.write_subtexture(&sub, &texels).unwrap();
    }
    let _ = device.take_debug_launches();
    // (level, layer, length of the output): the layer 1 of level 0 (8 by 4), the level 1 of layer 0 and of layer 1
    // (4 by 2), and the last one with an output one word short.
    for (level, layer, length) in [(0u32, 1u32, 32usize), (1, 0, 8), (1, 1, 8), (1, 1, 7)] {
        let sub = texture.sub(level, layer).unwrap();
        let (width, height) = (sub.width(), sub.height());
        let out = device.create_typed_buffer(
            "level out",
            &vec![0.0f32; length],
            GpuBufferAccess::ReadWrite,
        );
        let bindings = [
            sub.bind(Access::ReadOnly, LengthRule::Independent),
            BufferBinding::read_write(&out).independent_length(),
        ];
        let extent = Extent::new(width, height, 1);
        device
            .submit_batch(&[BufferDispatch::new_extent(
                &dtex::load_into::DESCRIPTOR,
                extent,
                &bindings,
            )])
            .unwrap()
            .wait()
            .unwrap();
        let what = format!("level {level}, layer {layer}, output of {length}");
        let launches = device.take_debug_launches();
        assert_eq!(launches.len(), 1, "{what}: {launches:?}");
        let report = &launches[0].report;
        let texels = seed(level, layer, width * height);
        let written = device.read_typed_buffer(&out).unwrap();
        for (at, word) in written.iter().enumerate() {
            assert_eq!(*word, texels[at] + 1.0, "{what}: word {at}");
        }
        if length as u32 == width * height {
            assert!(report.is_clean(), "{what}: {report}");
            continue;
        }
        assert_eq!(report.faults.len(), 1, "{what}: {report}");
        let fault = &report.faults[0];
        assert_eq!(fault.kind, gust::debug::FaultKind::Index, "{what}");
        assert_eq!(fault.element, [width - 1, height - 1, 0], "{what}");
        assert_eq!([fault.args[0], fault.args[1]], [7, 7], "{what}");
    }
}
