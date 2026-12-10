//! Textures and samplers in the macro (slice mx.t3, D62, D64): the golden of the fixture and its declarations, the
//! expansion, the refusal codes GUST-E0731 to GUST-E0736, the helper-function refusal, the accepted lowering with a
//! parenthesised receiver, and the messages that fit the type.

use crate::{
    diagnostics::Code,
    expand::kernel_options,
    regression_tests::{assert_golden, assert_rejected, translate},
    slang::emit_kernel,
    validate::validate_module,
};

// --- Textures and samplers (slice mx.t3, D62, D64): GUST-E0731 to GUST-E0736 and the golden of the fixture ---

const TEXTURES_FIXTURE: &str = include_str!("../../../../tests/fixtures/textures.rs");
const TEXTURES_GOLDEN: &str = include_str!("../../../../tests/fixtures/textures.slang");

/// The textures fixture as `#[gpu_module]` receives it (the attribute is the macro's own).
fn textures_module() -> String {
    TEXTURES_FIXTURE.replacen("#[gust::gpu_module]", "", 1)
}

#[test]
fn kernels_of_the_textures_fixture_match_the_golden() {
    let module: syn::ItemMod =
        crate::diagnostics::testing::parse_str(textures_module().trim()).unwrap();
    validate_module(&module).unwrap();
    let mut actual = String::new();
    for item in &module.content.as_ref().unwrap().1 {
        let syn::Item::Fn(function) = item else {
            continue;
        };
        let Some(options) = kernel_options(function).unwrap() else {
            continue;
        };
        actual.push_str(&format!("// ==== kernel {} ====\n", function.sig.ident));
        actual.push_str(
            &emit_kernel(&module, function, options)
                .unwrap()
                .source
                .replace("\r\n", "\n"),
        );
    }
    assert_golden(
        &actual,
        "textures.slang",
        &TEXTURES_GOLDEN.replace("\r\n", "\n"),
    );
}

#[test]
fn the_textures_golden_declares_each_parameter_kind_with_its_binding_and_format() {
    let golden = TEXTURES_GOLDEN.replace("\r\n", "\n");
    for text in [
        "[[vk::binding(0, 0)]] Texture2D<float4> image;",
        "[[vk::binding(1, 0)]] SamplerState bilinear;",
        "[[vk::binding(2, 0)]] [format(\"rgba32f\")] WTexture2D<float4> blurred;",
        "[[vk::binding(0, 0)]] [format(\"r32f\")] RWTexture2D<float> image;",
        "[[vk::binding(1, 0)]] [format(\"r32ui\")] RWTexture2D<uint> totals;",
        "[[vk::binding(0, 0)]] Texture2D<int> source;",
        "[[vk::binding(1, 0)]] [format(\"r32i\")] RWTexture2D<int> field;",
        "[[vk::binding(1, 0)]] [format(\"rg32f\")] WTexture2D<float2> two;",
        "[[vk::binding(1, 0)]] [format(\"rg32ui\")] WTexture2D<uint2> two;",
        "[[vk::binding(1, 0)]] [format(\"rg32i\")] WTexture2D<int2> two;",
        "[[vk::binding(2, 0)]] [format(\"rgba32ui\")] WTexture2D<uint4> four;",
        "[[vk::binding(2, 0)]] [format(\"rgba32i\")] WTexture2D<int4> four;",
        "Texture2D<uint> ids;",
        "Texture2D<uint4> counts;",
        "Texture2D<int2> offsets;",
    ] {
        assert!(golden.contains(text), "{text} in {golden}");
    }
    // The size is read once, in the prologue, whatever the number of `width()` and `height()` calls.
    assert!(golden.contains(".GetDimensions("), "{golden}");
    assert!(golden.contains(".SampleLevel("), "{golden}");
    assert!(golden.contains(".Store("), "{golden}");
}

#[test]
fn the_expansion_of_the_textures_fixture_describes_textures_and_samplers() {
    let item: proc_macro2::TokenStream = textures_module().parse().unwrap();
    let text: String = crate::gpu_impl_with(
        proc_macro2::TokenStream::new(),
        item,
        crate::expand::Profile::Other,
    )
    .to_string()
    .chars()
    .filter(|c| !c.is_whitespace())
    .collect();
    // The descriptor: the texture and sampler kinds, the layout with the texture facts, no layout for a sampler.
    assert!(text.contains("::gust::ParameterKind::Texture"), "{text}");
    assert!(text.contains("::gust::ParameterKind::Sampler"), "{text}");
    assert!(text.contains("texture_v1"), "{text}");
    assert!(text.contains("::gust::TextureAccess::WriteOnly"), "{text}");
    assert!(text.contains("::gust::TextureAccess::ReadWrite"), "{text}");
    assert!(text.contains("::gust::TextureAccess::Sampled"), "{text}");
    // The typed call: a kernel with samplers is built with `new_with_samplers` and runs through the sampled `Run`.
    assert!(text.contains("::gust::Call::new_with_samplers("), "{text}");
    assert!(text.contains("::gust::SamplerDevice"), "{text}");
    // A kernel without a sampler keeps the plain `Call`.
    assert!(text.contains("::gust::Call::new("), "{text}");
}

/// A kernel whose parameters follow the dispatch id, with `body` as its statements.
fn texture_kernel(parameters: &str, body: &str) -> String {
    format!("mod bad {{ #[kernel] fn run(id: SV_DispatchThreadID, {parameters}) {{ {body} }} }}")
}

#[test]
fn texture_and_sampler_types_outside_the_dialect_are_e0731() {
    for parameters in [
        // A 3-wide texel has no texture format.
        "image: Texture2D<Vec3>",
        "image: Texture2D<bool>",
        "image: Texture2D",
        // `StorageTexture2D` is the read-write spelling, which three formats have.
        "mut image: StorageTexture2D<Rgba32Float>",
        "mut image: StorageTexture2D<Rg32Uint>",
        // `R16Float` has no storage use in GUST (D232): neither spelling, and `Rgba16Float` is write-only.
        "mut image: WriteTexture2D<R16Float>",
        "mut image: StorageTexture2D<R16Float>",
        "mut image: StorageTexture2D<Rgba16Float>",
        // `Rg16Float` and `R16Uint` have no storage use either (m15.fmt16b): neither spelling.
        "mut image: WriteTexture2D<Rg16Float>",
        "mut image: StorageTexture2D<Rg16Float>",
        "mut image: WriteTexture2D<R16Uint>",
        "mut image: StorageTexture2D<R16Uint>",
        // An unknown format, and a sampled texel type in the place of a format.
        "mut image: WriteTexture2D<Rgba8Unorm>",
        "mut image: WriteTexture2D<f32>",
        "mut image: StorageTexture2D<Vec4>",
        // A sampler takes no type arguments.
        "filter: Sampler<f32>",
    ] {
        assert_rejected(&texture_kernel(parameters, ""), Code::TextureType);
    }
}

/// `Rg16Float` and `R16Uint` are refused as storage with the reason and the portable choices, and are accepted as the
/// texel of a sampled texture (`Vec2` and `u32`).
#[test]
fn rg16_float_and_r16_uint_are_sampled_only() {
    for format in ["Rg16Float", "R16Uint"] {
        let source = texture_kernel(&format!("mut image: WriteTexture2D<{format}>"), "");
        let text = translate(&source).expect_err("no storage use").to_string();
        assert!(text.contains("GUST-E0731"), "{text}");
        assert!(text.contains("no storage use"), "{text}");
        assert!(text.contains("core WebGPU"), "{text}");
        for portable in ["R32Float", "Rg32Float", "Rgba16Float", "R32Uint"] {
            assert!(text.contains(portable), "{portable}: {text}");
        }
        assert!(!text.contains("write-only spelling"), "{text}");
        let source = texture_kernel(&format!("mut image: StorageTexture2D<{format}>"), "");
        let text = translate(&source)
            .expect_err("no read-write use")
            .to_string();
        assert!(text.contains("GUST-E0731"), "{text}");
        assert!(text.contains("no storage use"), "{text}");
        for portable in ["R32Float", "Rg32Float", "Rgba16Float", "R32Uint"] {
            assert!(text.contains(portable), "{portable}: {text}");
        }
        assert!(!text.contains("write-only spelling"), "{text}");
    }
    let source = texture_kernel(
        "image: Texture2D<Vec2>, flags: Texture2D<u32>",
        "let a = image.load(0u32, 0u32); let b = flags.load(0u32, 0u32);",
    );
    let slang = translate(&source).expect("sampled texels of the new formats");
    assert!(slang.contains("Texture2D<float2>"), "{slang}");
    assert!(slang.contains("Texture2D<uint>"), "{slang}");
}

/// The refusal of `WriteTexture2D<R16Float>` says why, and does not suggest the spelling it refuses; the 16-bit format
/// with a storage use is accepted write-only.
#[test]
fn a_write_only_r16_float_texture_is_refused_with_its_reason() {
    let source = texture_kernel("mut image: WriteTexture2D<R16Float>", "");
    let text = translate(&source)
        .expect_err("R16Float has no storage use")
        .to_string();
    assert!(text.contains("no storage use"), "{text}");
    assert!(!text.contains("write-only spelling"), "{text}");
    let source = texture_kernel("mut image: StorageTexture2D<R16Float>", "");
    let text = translate(&source)
        .expect_err("R16Float cannot be read and written")
        .to_string();
    assert!(!text.contains("write-only spelling"), "{text}");
    let source = texture_kernel("mut image: WriteTexture2D<Rgba16Float>", "");
    let slang = translate(&source).expect("Rgba16Float is write-only storage");
    assert!(
        slang.contains("[format(\"rgba16f\")] WTexture2D<float4>"),
        "{slang}"
    );
}

#[test]
fn a_texture_method_with_a_wrong_coordinate_is_e0732() {
    for (parameters, body) in [
        (
            "mut image: StorageTexture2D<R32Float>",
            "let v = image.load(0u32);",
        ),
        (
            "mut image: StorageTexture2D<R32Float>",
            "let v = image.load(0u32, 1u32, 2u32);",
        ),
        (
            "mut image: StorageTexture2D<R32Float>",
            "let v = image.load(1.5f32, 0u32);",
        ),
        (
            "mut image: StorageTexture2D<R32Float>",
            "let v = image.load(0u32, 2.0);",
        ),
        (
            "mut image: StorageTexture2D<R32Float>",
            "let v = image.load(-1, 0u32);",
        ),
        (
            "mut image: StorageTexture2D<R32Float>",
            "image.store(0u32, 0u32);",
        ),
        (
            "mut image: StorageTexture2D<R32Float>",
            "image.store(0u32, 1i32, 1.0f32);",
        ),
        (
            "image: Texture2D<Vec4>, filter: Sampler",
            "let v = image.sample(filter, 1u32, 0.5f32);",
        ),
        (
            "image: Texture2D<Vec4>, filter: Sampler",
            "let v = image.sample(filter, 0.5f32);",
        ),
        ("image: Texture2D<Vec4>", "let w = image.width(1u32);"),
    ] {
        assert_rejected(&texture_kernel(parameters, body), Code::TextureCoordinate);
    }
}

#[test]
fn the_first_argument_of_sample_must_be_a_sampler_parameter_e0733() {
    for body in [
        "let v = image.sample(id.x, 0.5f32, 0.5f32);",
        "let v = image.sample(0.5f32, 0.5f32, 0.5f32);",
        "let v = image.sample(image, 0.5f32, 0.5f32);",
        "let v = image.sample(unknown, 0.5f32, 0.5f32);",
    ] {
        assert_rejected(
            &texture_kernel("image: Texture2D<Vec4>, filter: Sampler", body),
            Code::SamplerArgument,
        );
    }
}

#[test]
fn sample_on_integer_texels_is_e0734() {
    for parameters in [
        "ids: Texture2D<u32>, filter: Sampler",
        "ids: Texture2D<UVec4>, filter: Sampler",
        "ids: Texture2D<IVec2>, filter: Sampler",
    ] {
        assert_rejected(
            &texture_kernel(parameters, "let v = ids.sample(filter, 0.5f32, 0.5f32);"),
            Code::SampleInteger,
        );
    }
}

#[test]
fn a_method_the_texture_does_not_have_is_e0735() {
    for (parameters, body) in [
        // A sampled texture is read-only.
        (
            "image: Texture2D<Vec4>",
            "image.store(0u32, 0u32, Vec4::splat(0.0f32));",
        ),
        // A write-only texture cannot be read.
        (
            "mut out: WriteTexture2D<R32Float>",
            "let v = out.load(0u32, 0u32);",
        ),
        // A storage texture is read with `load`, not sampled.
        (
            "mut image: StorageTexture2D<R32Float>, filter: Sampler",
            "let v = image.sample(filter, 0.5f32, 0.5f32);",
        ),
        // Any other name.
        ("image: Texture2D<Vec4>", "let v = image.gather(0u32);"),
        ("image: Texture2D<Vec4>", "let v = image.depth();"),
    ] {
        assert_rejected(&texture_kernel(parameters, body), Code::TextureMethod);
    }
}

#[test]
fn a_texture_or_sampler_used_as_a_value_is_e0736() {
    for (parameters, body) in [
        ("image: Texture2D<Vec4>", "let alias = image;"),
        (
            "image: Texture2D<Vec4>",
            "let size = image.width() + image;",
        ),
        ("filter: Sampler", "let alias = filter;"),
        // A sampler has no methods of its own.
        ("filter: Sampler", "let v = filter.width();"),
        // A texture type anywhere but a kernel parameter.
        (
            "image: Texture2D<Vec4>",
            "let alias: Texture2D<Vec4> = 1u32;",
        ),
        ("filter: Sampler", "let alias: Sampler = 1u32;"),
    ] {
        assert_rejected(&texture_kernel(parameters, body), Code::TextureUse);
    }
}

#[test]
fn a_texture_in_a_helper_function_is_refused_with_the_resource_code() {
    assert_rejected(
        "mod bad { fn helper(image: Texture2D<Vec4>) -> u32 { 0u32 } #[kernel] fn run(id: SV_DispatchThreadID) {} }",
        Code::HelperResourceParameter,
    );
    assert_rejected(
        "mod bad { fn helper(filter: Sampler) -> u32 { 0u32 } #[kernel] fn run(id: SV_DispatchThreadID) {} }",
        Code::HelperResourceParameter,
    );
}

#[test]
fn an_accepted_texture_kernel_emits_the_lowering_of_the_module_comment() {
    let source = translate(&texture_kernel(
        "image: Texture2D<f32>, filter: Sampler, mut out: StorageTexture2D<R32Float>",
        "let w = out.width(); let h = out.height(); \
         let v = image.sample(filter, 0.25f32, 0.75f32); \
         let n = out.load(id.x, id.y); \
         out.store(id.x, id.y, v + n); \
         let t = image.load(w, h);",
    ))
    .unwrap();
    assert!(source.contains("Texture2D<float> image;"), "{source}");
    assert!(source.contains("SamplerState filter;"), "{source}");
    assert!(
        source.contains("[format(\"r32f\")] RWTexture2D<float> out;"),
        "{source}"
    );
    assert!(
        source.contains("image.SampleLevel(filter, float2("),
        "{source}"
    );
    assert!(source.contains("out.Store(uint2("), "{source}");
    assert!(source.contains("out.GetDimensions("), "{source}");
}

#[test]
fn a_parenthesised_receiver_of_width_and_height_lowers_like_a_bare_one() {
    // Review mx.t3 M1: `(out).width()` used to pass validation and print `__gpu_width_(out)`, with no prologue local
    // declared. The size local is named after the stripped identifier, so the two spellings are the same call.
    let bare = translate(&texture_kernel(
        "mut out: StorageTexture2D<R32Float>",
        "if id.x < out.width() && id.y < out.height() { out.store(id.x, id.y, 1.0f32); }",
    ))
    .unwrap();
    let wrapped = translate(&texture_kernel(
        "mut out: StorageTexture2D<R32Float>",
        "if id.x < (out).width() && id.y < ((out)).height() { out.store(id.x, id.y, 1.0f32); }",
    ))
    .unwrap();
    assert_eq!(bare, wrapped);
    assert!(!wrapped.contains("__gpu_width_("), "{wrapped}");
    assert!(
        wrapped.contains("out.GetDimensions(__gpu_width_out, __gpu_height_out);"),
        "{wrapped}"
    );
    assert!(wrapped.contains("id.x < __gpu_width_out"), "{wrapped}");
}

#[test]
fn the_messages_for_a_missing_method_and_a_misused_name_fit_the_type() {
    let message = |parameters: &str, body: &str| {
        translate(&texture_kernel(parameters, body))
            .unwrap_err()
            .to_string()
    };
    // `sample` on a write-only texture does not send it to `load`, which it does not have either.
    let write_only = message(
        "mut out: WriteTexture2D<R32Float>, filter: Sampler",
        "let v = out.sample(filter, 0.5f32, 0.5f32);",
    );
    assert!(
        write_only.contains("write-only texture has"),
        "{write_only}"
    );
    assert!(!write_only.contains("read with `.load"), "{write_only}");
    let storage = message(
        "mut image: StorageTexture2D<R32Float>, filter: Sampler",
        "let v = image.sample(filter, 0.5f32, 0.5f32);",
    );
    assert!(storage.contains("read with `.load(x, y)`"), "{storage}");
    // A texture and a sampler each get the list of its own uses.
    let texture = message("image: Texture2D<Vec4>", "let alias = image;");
    assert!(
        texture.contains("`image` is a texture parameter"),
        "{texture}"
    );
    assert!(texture.contains("image.sample(sampler, u, v)"), "{texture}");
    assert!(!texture.contains("sampler parameter"), "{texture}");
    let sampler = message("filter: Sampler", "let alias = filter;");
    assert!(
        sampler.contains("`filter` is a sampler parameter"),
        "{sampler}"
    );
    assert!(
        sampler.contains("texture.sample(filter, u, v)"),
        "{sampler}"
    );
    assert!(!sampler.contains(".load("), "{sampler}");
}

// --- The texel check under `GUST_DEBUG=1` (m15.texelchk, D407) ---

/// A compute kernel that loads and stores a texel: the load is the first site and the store the second.
fn texel_kernel() -> String {
    texture_kernel(
        "mut out: StorageTexture2D<R32Float>",
        "let v = out.load(id.x + 1u32, id.y); out.store(id.x, id.y, v);",
    )
}

#[test]
fn the_texel_check_is_off_with_the_switch_off_and_adds_nothing_to_the_text() {
    let _off = crate::slang::debug::force_switch(false);
    let text = translate(&texel_kernel()).unwrap();
    for absent in ["__gust_tchk", "__gust_debug", "__gpu_width_out"] {
        assert!(!text.contains(absent), "{absent}: {text}");
    }
    assert!(text.contains("out[uint2("), "{text}");
    assert!(text.contains("out.Store(uint2("), "{text}");
}

#[test]
fn the_texel_check_wraps_a_load_and_a_store_with_the_switch_on() {
    let _on = crate::slang::debug::force_switch(true);
    let emitted = crate::regression_tests::translate_with_lines(&texel_kernel())
        .unwrap_or_else(|e| panic!("{e}"));
    let text = &emitted.source;
    assert!(
        text.contains("uint2 __gust_tchk(uint2 p, uint2 size, uint site, uint3 element)"),
        "{text}"
    );
    assert!(
        text.contains("out.GetDimensions(__gpu_width_out, __gpu_height_out);"),
        "{text}"
    );
    // The load is site 0 and the store site 1, in the order the emitter meets them.
    assert!(
        text.contains(
            "out[__gust_tchk(uint2((id.x + uint(1)), id.y), uint2(__gpu_width_out, __gpu_height_out), 0u, id)]"
        ),
        "{text}"
    );
    assert!(
        text.contains(
            "out.Store(__gust_tchk(uint2(id.x, id.y), uint2(__gpu_width_out, __gpu_height_out), 1u, id),"
        ),
        "{text}"
    );
    assert_eq!(emitted.sites.len(), 2, "{:?}", emitted.sites);
    for site in &emitted.sites {
        assert_eq!(site.kind, crate::slang::debug::SiteKind::Index);
    }
    assert!(
        emitted.sites[0].text.contains("load"),
        "{:?}",
        emitted.sites
    );
    assert!(
        emitted.sites[1].text.contains("store"),
        "{:?}",
        emitted.sites
    );
}

#[test]
fn a_texture_kernel_without_a_load_or_a_store_is_not_a_debug_kernel() {
    let _on = crate::slang::debug::force_switch(true);
    let text = translate(&texture_kernel(
        "image: Texture2D<f32>, filter: Sampler, mut out: WriteTexture2D<R32Float>",
        "let w = out.width(); let v = image.sample(filter, 0.5f32, 0.5f32); let _x = w;",
    ))
    .unwrap();
    assert!(!text.contains("__gust_debug"), "{text}");
    assert!(!text.contains("__gust_tchk"), "{text}");
}

/// Every `__gpu_width_<t>` the Slang names has its declaration in the prologue.
#[track_caller]
fn assert_size_locals_declared(text: &str) {
    for local in ["__gpu_width_out", "__gpu_height_out"] {
        if text.matches(local).count() > 0 {
            assert!(text.contains(&format!("uint {local};")), "{local}: {text}");
        }
    }
    assert!(
        text.contains("out.GetDimensions(__gpu_width_out, __gpu_height_out);"),
        "{text}"
    );
}

#[test]
fn a_texel_access_inside_a_gpu_assert_or_a_gpu_log_has_its_size_locals() {
    let _on = crate::slang::debug::force_switch(true);
    let assert_text = translate(&texture_kernel(
        "mut out: StorageTexture2D<R32Float>",
        "gpu_assert!(out.load(id.x, 0u32) < 5.0f32);",
    ))
    .unwrap_or_else(|e| panic!("{e}"));
    assert_size_locals_declared(&assert_text);
    let log_text = translate(&texture_kernel(
        "mut out: StorageTexture2D<R32Float>",
        "gpu_log!(\"{f}\", out.load(id.x, 0u32));",
    ))
    .unwrap_or_else(|e| panic!("{e}"));
    assert_size_locals_declared(&log_text);
    assert!(log_text.contains("__gust_tchk("), "{log_text}");
}

#[test]
fn a_pixel_kernel_with_a_texture_load_is_not_instrumented_under_the_switch() {
    let _on = crate::slang::debug::force_switch(true);
    let source = "mod shade { #[kernel(shape = pixel)] pub fn paint(id: SV_DispatchThreadID, \
                  image: Texture2D<f32>, mut out: RWStructuredBuffer<f32>) { out[id.x] = image.load(id.x, 0u32); } }";
    let item: proc_macro2::TokenStream = source.parse().unwrap();
    let text = crate::gpu_impl_with(
        proc_macro2::TokenStream::new(),
        item,
        crate::expand::Profile::Other,
    )
    .to_string();
    assert!(!text.contains("compile_error"), "{text}");
    assert!(!text.contains("__gust_debug"), "{text}");
    assert!(!text.contains("__gust_tchk"), "{text}");
}

#[test]
fn a_kernel_at_the_storage_buffer_limit_that_is_a_debug_kernel_only_through_a_texel_is_e0762() {
    let params = (0..8)
        .map(|n| format!("b{n}: StructuredBuffer<u32>"))
        .collect::<Vec<_>>()
        .join(", ");
    let source = texture_kernel(
        &format!("{params}, mut field: StorageTexture2D<R32Uint>"),
        "field.store(id.x, 0u32, b0.len() as u32);",
    );
    {
        let _off = crate::slang::debug::force_switch(false);
        translate(&source).unwrap_or_else(|e| panic!("the switch off has no budget: {e}"));
    }
    let _on = crate::slang::debug::force_switch(true);
    assert_rejected(&source, Code::DebugBindingBudget);
}

#[test]
fn debug_off_leaves_a_texel_access_unwrapped() {
    let _on = crate::slang::debug::force_switch(true);
    let text = translate(
        "mod m { #[kernel(debug = \"off\")] pub fn run(id: SV_DispatchThreadID, \
         mut out: StorageTexture2D<R32Float>) { let v = out.load(id.x, id.y); out.store(id.x, id.y, v); } }",
    )
    .unwrap_or_else(|e| panic!("{e}"));
    for absent in ["__gust_tchk", "__gust_debug"] {
        assert!(!text.contains(absent), "{absent}: {text}");
    }
    assert!(text.contains("out[uint2("), "{text}");
}
