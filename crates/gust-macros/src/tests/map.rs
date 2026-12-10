//! The map generator (m7.a1, D60): `#[gpu_fn]` on a free scalar function, and (m14.mapw1, D221) on a function of a
//! `#[gpu_module]` module, which may take and return the module's structs.

use proc_macro2::TokenStream;

use crate::{
    diagnostics::{
        Code,
        testing::{assert_rendered_code, parse_str, parse2},
    },
    expand::{Profile, kernel_options, map_kernel, map_module_kernels},
    regression_tests::assert_golden,
    slang::emit_kernel,
};

const FIXTURE: &str = include_str!("../../../../tests/fixtures/map.rs");
const GOLDEN: &str = include_str!("../../../../tests/fixtures/map.slang");

/// The Slang of the kernel the generator makes for `function`.
fn kernel_slang(function: &syn::ItemFn) -> String {
    let generated = map_kernel(function, Profile::Other).unwrap();
    let (_, items) = generated.module.content.as_ref().unwrap();
    let kernel = items
        .iter()
        .find_map(|item| match item {
            syn::Item::Fn(function) if function.sig.ident == "map_kernel" => Some(function),
            _ => None,
        })
        .unwrap();
    let options = kernel_options(kernel).unwrap().unwrap();
    emit_kernel(&generated.module, kernel, options)
        .unwrap()
        .source
}

/// The function name and Slang of each kernel the generator adds to `module` (a `#[gpu_module]` module with
/// `#[gpu_fn]` functions), in the module's order.
fn module_kernel_slang(module: syn::ItemMod) -> Vec<(String, String)> {
    let generated = map_module_kernels(module, Profile::Other).unwrap();
    let (_, items) = generated.content.as_ref().unwrap();
    items
        .iter()
        .filter_map(|item| match item {
            syn::Item::Fn(function) => {
                let name = function.sig.ident.to_string();
                let function_name = name.strip_suffix("_map_kernel")?.to_owned();
                let options = kernel_options(function).unwrap().unwrap();
                let source = emit_kernel(&generated, function, options).unwrap().source;
                Some((function_name, source))
            }
            _ => None,
        })
        .collect()
}

/// The expansion of `source` (a `#[gpu_module]` item) for `profile`.
fn expansion(source: &str, profile: Profile) -> TokenStream {
    let item: TokenStream = source.parse().unwrap();
    crate::gpu_impl_with(TokenStream::new(), item, profile)
}

/// [`expansion`] with the arguments `attribute` on the function, as the proc macro gets them.
fn expansion_with(attribute: &str, source: &str, profile: Profile) -> TokenStream {
    let item: TokenStream = source.parse().unwrap();
    crate::gpu_impl_with(attribute.parse().unwrap(), item, profile)
}

/// [`expanded`] with the arguments `attribute` on the function.
fn expanded_with(attribute: &str, source: &str, profile: Profile) -> String {
    expansion_with(attribute, source, profile)
        .to_string()
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect()
}

/// [`expansion`] with all whitespace removed, so assertions do not depend on token spacing.
fn expanded(source: &str, profile: Profile) -> String {
    expansion(source, profile)
        .to_string()
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect()
}

/// Asserts the expansion of `source` is a `compile_error!` carrying `code`, followed by the item as written.
#[track_caller]
fn assert_rejected(source: &str, code: Code) {
    let output = expansion(source, Profile::Other).to_string();
    assert!(
        output.starts_with(":: core :: compile_error !"),
        "{output}\nfor {source}"
    );
    assert_rendered_code(&output, code);
    let item: TokenStream = source.parse().unwrap();
    assert!(
        output.ends_with(&item.to_string()),
        "the item must follow the error as written: {output}"
    );
}

const SAXPY: &str =
    "#[inline] pub fn saxpy(a: f32, x: f32, flag: bool) -> f32 { if flag { a * x } else { x } }";

// ---------------------------------------------------------------------------------------------------------------
// The kernel.
// ---------------------------------------------------------------------------------------------------------------

#[test]
fn kernels_of_the_map_fixture_match_the_golden() {
    let file: syn::File = parse_str(FIXTURE).unwrap();
    let mut actual = String::new();
    for item in file.items {
        match item {
            syn::Item::Fn(mut function) => {
                function.attrs.clear();
                actual.push_str(&format!("// ==== kernel {} ====\n", function.sig.ident));
                actual.push_str(&kernel_slang(&function));
                actual.push('\n');
            }
            // A `#[gpu_module]` module with `#[gpu_fn]` functions (m14.mapw1): one section per function, in order.
            syn::Item::Mod(mut module) => {
                module.attrs.clear();
                for (function, source) in module_kernel_slang(module) {
                    actual.push_str(&format!("// ==== kernel {function} ====\n"));
                    actual.push_str(&source);
                    actual.push('\n');
                }
            }
            _ => panic!("the fixture holds functions and modules only"),
        }
    }
    assert_golden(&actual, "map.slang", &GOLDEN.replace("\r\n", "\n"));
}

#[test]
fn kernel_is_the_grid_stride_form_with_a_broadcast_read() {
    let function: syn::ItemFn = parse_str("pub fn add(a: u32, b: u32) -> u32 { a + b }").unwrap();
    let slang = kernel_slang(&function);
    assert!(
        slang.contains("16776960"),
        "the ceiling of one round:\n{slang}"
    );
    assert!(slang.contains("numthreads(256, 1, 1)"), "{slang}");
    assert!(slang.contains("gpu_add_map_kernel"), "{slang}");
    // The length-1 broadcast read at index 0, once per input.
    assert!(slang.matches("== uint(1)").count() >= 2, "{slang}");
}

// ---------------------------------------------------------------------------------------------------------------
// The expansion.
// ---------------------------------------------------------------------------------------------------------------

#[test]
fn function_stays_and_gains_a_module_of_its_name() {
    let file: syn::File = parse2(expansion(SAXPY, Profile::Other)).unwrap();
    let syn::Item::Fn(function) = &file.items[0] else {
        panic!("the function comes first");
    };
    assert_eq!(function.sig.ident, "saxpy");
    assert!(
        function
            .attrs
            .iter()
            .any(|attribute| attribute.path().is_ident("inline"))
    );
    let syn::Item::Mod(module) = &file.items[1] else {
        panic!("the module follows");
    };
    assert_eq!(module.ident, "saxpy");
    assert!(matches!(module.vis, syn::Visibility::Public(_)));
}

#[test]
fn the_helper_in_the_module_keeps_only_the_allow_attributes_of_the_function() {
    let function: syn::ItemFn = parse_str(
        "#[inline] #[must_use] #[allow(clippy::let_and_return)] \
         pub fn scale(a: f32, x: f32) -> f32 { let p = a * x; p }",
    )
    .unwrap();
    let generated = map_kernel(&function, Profile::Other).unwrap();
    let (_, items) = generated.module.content.as_ref().unwrap();
    let helper = items
        .iter()
        .find_map(|item| match item {
            syn::Item::Fn(function) if function.sig.ident == "scale" => Some(function),
            _ => None,
        })
        .expect("the helper keeps the function's name inside the module");
    let paths: Vec<String> = helper
        .attrs
        .iter()
        .map(|attribute| quote::ToTokens::to_token_stream(attribute.path()).to_string())
        .collect();
    assert_eq!(paths, ["allow"], "{paths:?}");
    let allow = quote::ToTokens::to_token_stream(&helper.attrs[0]).to_string();
    assert!(allow.contains("let_and_return"), "{allow}");
}

#[test]
fn gpu_profile_has_the_six_calls_the_descriptor_and_the_own_index_stamp() {
    let text = expanded(SAXPY, Profile::Other);
    for needle in [
        "pubfnmap_on<__GustD,",
        "pubasyncfnmap_on_async<",
        "pubfnmap<",
        "pubfnmap_gpu_on<",
        "pubfnmap_gpu<",
        "pubasyncfnmap_async<",
        "pubconstDESCRIPTOR:",
        "pubconstOWN_INDEX:bool=true;",
        "impl::gust::map::OwnIndexformap_kernel{}",
        "::gust_wgpu::default_device()",
        "::gust_wgpu::default_device_async()",
        "::gust::map::CEILING",
    ] {
        assert!(text.contains(needle), "missing {needle}");
    }
    // The blocking calls do not exist on wasm32 (nothing may block there); the async ones do.
    let gate = "#[cfg(not(target_arch=\"wasm32\"))]#[allow(clippy::too_many_arguments)]";
    assert!(text.contains(&format!("{gate}pubfnmap<")));
    assert!(text.contains(&format!("{gate}pubfnmap_on<")));
    assert!(!text.contains(&format!("{gate}pubasyncfn")));
    // The cpu-only chunk body is not in this profile.
    assert!(!text.contains("__gust_map_cpu_chunk"));
}

#[test]
fn cpu_profile_names_no_gpu_api_and_has_the_chunk_body() {
    let text = expanded(SAXPY, Profile::Cpu);
    assert!(
        !text.contains("gust_wgpu"),
        "the cpu profile must not name the GPU API"
    );
    for needle in [
        "pubfnmap<",
        "pubfnmap_on<",
        "::gust::cpu::CpuDevice::new()",
        "pubfn__gust_map_cpu_chunk(",
        "__gust_lo:u32,__gust_hi:u32,",
        "pubconstOWN_INDEX:bool=true;",
    ] {
        assert!(text.contains(needle), "missing {needle}");
    }
    for absent in ["map_gpu", "map_async", "default_device"] {
        assert!(
            !text.contains(absent),
            "the cpu profile must not have {absent}"
        );
    }
    // The chunk body calls the user's function, with the broadcast rule on each input and `bool` read as `!= 0`.
    assert!(text.contains("let__gust_r=saxpy(__gust_x0,__gust_x1,__gust_x2);"));
    assert!(text.contains(".len()==1{0}else{__gust_iasusize}"));
    assert!(text.contains("!=0;"));
}

/// The chunked `cpu` map (m7.c): `map_on` and `map_on_async` are concrete over `CpuDevice`, check lengths and the
/// thread count before uploading, borrow the inputs as whole-length slices, and run the chunk body through
/// `run_map_into_vec`; the chunk body records the element it evaluates. No other profile has any of it.
#[test]
fn cpu_profile_map_runs_the_chunk_body_in_parallel_pieces() {
    let text = expanded(SAXPY, Profile::Cpu);
    for needle in [
        "pubfnmap_on<__GustA0,__GustA1,__GustA2>(__gust_device:&::gust::cpu::CpuDevice,",
        "pubasyncfnmap_on_async<__GustA0,__GustA1,__GustA2>(__gust_device:&::gust::cpu::CpuDevice,",
        "::gust::cpu::parallel::map_threads(__gust_n)",
        "::gust::cpu::parallel::require_own_index::<map_kernel>();",
        "::gust::cpu::parallel::input::<::core::primitive::f32,_>(",
        "let__gust_s0:&[::core::primitive::f32]=&__gust_r0;",
        "::gust::cpu::parallel::run_map_into_vec(__gust_out,__gust_threads,",
        "__gust_map_cpu_chunk(__gust_lo,__gust_hi,__gust_s0,__gust_s1,__gust_s2,__gust_chunk,__gust_cur)",
        "__gust_cur:&::core::cell::Cell<u32>,",
        "__gust_cur.set(__gust_i);",
    ] {
        assert!(text.contains(needle), "missing {needle}");
    }
    // Not generic over the device, and no trip through the sequential `Run` impl (which stays for typed calls).
    for absent in ["__GustD", "MapHost+::gust::Run", "::dispatch(", "::submit("] {
        assert!(!text.contains(absent), "the cpu map must not have {absent}");
    }
    // The element count and the thread count are checked before anything is bound, and an empty call returns early.
    let order = [
        "element_count",
        "map_threads",
        "Vec::new()",
        "bind(a,__gust_device)",
        "::zeroed::<::core::primitive::f32>",
    ];
    let positions: Vec<usize> = order
        .iter()
        .map(|needle| {
            text.find(needle)
                .unwrap_or_else(|| panic!("missing {needle}"))
        })
        .collect();
    assert!(
        positions.windows(2).all(|pair| pair[0] < pair[1]),
        "{positions:?}"
    );
    // A `bool` input is the converted `u32` slice and a `bool` result is converted back.
    let flag = expanded(
        "pub fn pick(flag: bool, x: u32) -> bool { flag && x > 1u32 }",
        Profile::Cpu,
    );
    assert!(
        flag.contains("::gust::cpu::parallel::input::<::core::primitive::u32,_>("),
        "{flag}"
    );
    assert!(flag.contains("let__gust_s0:&[::core::primitive::u32]=&__gust_r0;"));
    assert!(flag.contains(".map(|__gust_word|__gust_word!=0u32)"));
    // Every other profile is unchanged: generic over the device, through the kernel's `Run` impl.
    let other = expanded(SAXPY, Profile::Other);
    assert!(!other.contains("gust::cpu::parallel"));
    assert!(!other.contains("__gust_cur"));
}

#[test]
fn elements_are_the_buffer_types_and_bool_is_a_u32_word() {
    let text = expanded(SAXPY, Profile::Other);
    assert!(text.contains("MapArg<::core::primitive::f32,__GustD>"));
    // The argument bound is keyed on the host type: a `bool` parameter takes `bool`s, never `u32`s.
    assert!(
        text.contains("MapArg<::core::primitive::bool,__GustD>"),
        "bool arguments are keyed on bool"
    );
    assert!(
        !text.contains("MapArg<::core::primitive::u32,__GustD>"),
        "a bool argument is not a u32 argument"
    );
    assert!(text.contains("Result<::std::vec::Vec<::core::primitive::f32>,::gust::map::Error>"));
    let boolean = expanded(
        "pub fn is_odd(n: u32) -> bool { n % 2u32 == 1u32 }",
        Profile::Other,
    );
    assert!(
        boolean.contains("Result<::std::vec::Vec<::core::primitive::bool>,::gust::map::Error>")
    );
    assert!(boolean.contains("::<::core::primitive::u32>(__gust_device,&__gust_out)"));
}

#[test]
fn a_parameter_named_id_does_not_meet_the_dispatch_id() {
    // The kernel's own dispatch-id parameter has a reserved name, so the user's `id` is just a buffer name.
    let function: syn::ItemFn =
        parse_str("pub fn hash(id: u32, salt: u32) -> u32 { (id + salt) * 3u32 }").unwrap();
    let slang = kernel_slang(&function);
    assert!(slang.contains("StructuredBuffer<uint> id;"), "{slang}");
    assert!(
        slang.contains("uint3 __gust_gid : SV_DispatchThreadID"),
        "{slang}"
    );
    assert!(slang.contains("__gust_gid.x"), "{slang}");
    let text = expansion(
        "pub fn hash(id: u32, salt: u32) -> u32 { (id + salt) * 3u32 }",
        Profile::Other,
    )
    .to_string();
    assert!(!text.contains("compile_error"), "{text}");
}

#[test]
fn the_module_has_the_visibility_of_the_function() {
    for (written, visibility) in [
        ("fn f(x: f32) -> f32 { x }", ""),
        ("pub fn f(x: f32) -> f32 { x }", "pub"),
        ("pub(crate) fn f(x: f32) -> f32 { x }", "pub(crate)"),
    ] {
        let file: syn::File = parse2(expansion(written, Profile::Other)).unwrap();
        let syn::Item::Mod(module) = &file.items[1] else {
            panic!("the module follows the function: {written}");
        };
        let found: String = quote::ToTokens::to_token_stream(&module.vis)
            .to_string()
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect();
        assert_eq!(found, visibility, "{written}");
    }
}

#[test]
fn cfg_attributes_of_the_function_gate_the_module_too() {
    let text = expanded(
        "#[cfg(feature = \"x\")] pub fn f(x: f32) -> f32 { x }",
        Profile::Other,
    );
    assert!(text.starts_with("#[cfg(feature=\"x\")]pubfnf("), "{text}");
    assert!(text.contains("#[cfg(feature=\"x\")]#[doc="), "{text}");
}

#[test]
fn vector_and_matrix_elements_are_accepted() {
    for source in [
        "pub fn f(v: Vec2, s: f32) -> Vec2 { Vec2::new(v.x * s, v.y) }",
        "pub fn f(v: IVec4) -> IVec4 { v }",
        "pub fn f(v: UVec2) -> UVec2 { v }",
        "pub fn f(m: Mat4) -> Mat4 { m }",
        "pub fn f(x: float, n: int, u: uint) -> float { x }",
    ] {
        let text = expansion(source, Profile::Other).to_string();
        assert!(!text.contains("compile_error"), "{source}: {text}");
    }
}

#[test]
fn three_wide_values_are_fine_inside_the_body() {
    let source = "pub fn f(v: Vec2) -> f32 { let w = Vec3::new(v.x, v.y, 1.0); w.x + w.y + w.z }";
    let text = expansion(source, Profile::Other).to_string();
    assert!(!text.contains("compile_error"), "{text}");
}

// ---------------------------------------------------------------------------------------------------------------
// The diagnostics.
// ---------------------------------------------------------------------------------------------------------------

#[test]
fn signature_errors_are_e0714() {
    for source in [
        "pub fn f() -> f32 { 1.0 }",
        "pub fn f(x: f32) {}",
        "pub fn f(x: f64) -> f32 { 1.0 }",
        "pub fn f(x: f32) -> f64 { 1.0 }",
        "pub fn f(x: &f32) -> f32 { *x }",
        "pub fn f(x: Option<f32>) -> f32 { 1.0 }",
        "pub fn f(x: (f32, f32)) -> f32 { x.0 }",
        "pub fn f(x: [f32; 4]) -> f32 { 1.0 }",
        "pub fn f(x: IVec3) -> f32 { 1.0 }",
        "pub fn f(x: gust::math::Vec2) -> f32 { 1.0 }",
        "#[kernel] pub fn f(x: f32) -> f32 { x }",
    ] {
        assert_rejected(source, Code::MapSignature);
    }
}

#[test]
fn names_the_module_defines_are_e0715() {
    for name in [
        "map",
        "map_on",
        "map_gpu",
        "map_gpu_on",
        "map_async",
        "map_on_async",
        "map_kernel",
        "DESCRIPTOR",
        "MODULE_DESCRIPTOR",
        "OWN_INDEX",
    ] {
        assert_rejected(
            &format!("pub fn {name}(x: f32) -> f32 {{ x }}"),
            Code::MapNameCollision,
        );
    }
    assert_rejected("pub fn f(f: f32) -> f32 { f }", Code::MapNameCollision);
}

// ---------------------------------------------------------------------------------------------------------------
// `#[gpu_fn]` inside a `#[gpu_module]` module: structs (m14.mapw1, D221).
// ---------------------------------------------------------------------------------------------------------------

/// A module with a struct, a struct-to-struct map with a scalar beside it and a struct-to-scalar map.
const RECORDS: &str = "mod records { \
    pub struct Item { pub pos: Vec2, pub id: u32, pub weight: f32 } \
    #[gust::gpu_fn] pub fn scale(item: Item, k: f32) -> Item { \
        let moved = Item { pos: item.pos, id: item.id + 1u32, weight: item.weight * k }; moved } \
    #[gpu_fn] pub fn total(item: Item) -> f32 { item.weight + item.id as f32 } }";

/// Asserts the expansion of the module `source` is a `compile_error!` carrying `code` and that the module comes back
/// without any `#[gpu_fn]` attribute (left on, it would expand by itself in the user's crate).
#[track_caller]
fn assert_module_rejected(source: &str, code: Code) -> String {
    let output = expansion(source, Profile::Other).to_string();
    assert!(
        output.starts_with(":: core :: compile_error !"),
        "{output}\nfor {source}"
    );
    assert_rendered_code(&output, code);
    assert!(
        !output.contains("gpu_fn ]"),
        "the attribute is dropped: {output}"
    );
    output
}

/// The functions of the module `outer::inner` of `file`, by name.
fn functions_of(file: &syn::File, outer: &str, inner: &str) -> Vec<String> {
    let syn::Item::Mod(module) = file
        .items
        .iter()
        .find(|item| matches!(item, syn::Item::Mod(module) if module.ident == outer))
        .unwrap_or_else(|| panic!("no module {outer}"))
    else {
        unreachable!()
    };
    let (_, items) = module.content.as_ref().unwrap();
    let seen: Vec<String> = items
        .iter()
        .map(|item| match item {
            syn::Item::Mod(m) => format!("mod {}", m.ident),
            syn::Item::Fn(f) => format!("fn {}", f.sig.ident),
            other => format!("{:?}", std::mem::discriminant(other)),
        })
        .collect();
    let Some(syn::Item::Mod(inner)) = items
        .iter()
        .find(|item| matches!(item, syn::Item::Mod(module) if module.ident == inner))
    else {
        panic!("no module {outer}::{inner}: {seen:?}");
    };
    let (_, items) = inner.content.as_ref().unwrap();
    items
        .iter()
        .filter_map(|item| match item {
            syn::Item::Fn(function) => Some(function.sig.ident.to_string()),
            _ => None,
        })
        .collect()
}

#[test]
fn a_gpu_fn_in_a_module_gets_its_calls_in_a_module_of_its_name() {
    let file: syn::File = parse2(expansion(RECORDS, Profile::Other)).unwrap();
    for function in ["scale", "total"] {
        let mut names = functions_of(&file, "records", function);
        names.sort();
        assert_eq!(
            names,
            [
                "map",
                "map_async",
                "map_gpu",
                "map_gpu_on",
                "map_on",
                "map_on_async"
            ],
            "{function}"
        );
    }
    let text = expanded(RECORDS, Profile::Other);
    // The kernels are the module's own and are named for their function; the function stays a helper.
    for needle in [
        "modscale{",
        "modtotal{",
        "scale_map_kernel",
        "total_map_kernel",
        "pubfnscale(item:Item,k:f32)->Item",
    ] {
        assert!(text.contains(needle), "{needle}: {text}");
    }
    assert!(
        !text.contains("gpu_fn]pubfn"),
        "the attribute is taken off the helper: {text}"
    );
}

#[test]
fn the_cpu_profile_has_the_cpu_calls_and_the_chunk() {
    let file: syn::File = parse2(expansion(RECORDS, Profile::Cpu)).unwrap();
    let mut names = functions_of(&file, "records", "scale");
    names.sort();
    assert_eq!(
        names,
        ["__gust_map_cpu_chunk", "map", "map_on", "map_on_async"]
    );
}

#[test]
fn a_struct_the_module_does_not_declare_is_e0714() {
    // Outside the module the macro cannot see the struct: a type outside the element types is GUST-E0714, whose message
    // names the struct of the module as the way out.
    for source in [
        "mod m { #[gpu_fn] pub fn f(item: Outside) -> f32 { 1.0 } }",
        "mod m { #[gpu_fn] pub fn f(x: f32) -> super::Outside { x } }",
        "mod m { pub struct W<T> { pub x: T } #[gpu_fn] pub fn f(w: W<f32>) -> f32 { w.x } }",
    ] {
        let output = assert_module_rejected(source, Code::MapSignature);
        assert!(
            output.contains("a struct declared in the same `#[gpu_module]` module"),
            "{output}"
        );
    }
    // A free function has no module to declare it in.
    let output = expansion("pub fn f(item: Item) -> f32 { 1.0 }", Profile::Other).to_string();
    assert_rendered_code(&output, Code::MapSignature);
}

#[test]
fn the_module_refuses_what_a_struct_element_cannot_hold_with_its_own_codes() {
    let module = |fields: &str| {
        format!("mod m {{ pub struct S {{ {fields} }} #[gpu_fn] pub fn f(s: S) -> f32 {{ 1.0 }} }}")
    };
    // A 3-wide field, an array of 3-wide elements, an enum field, a storage gap, a generic struct.
    assert_module_rejected(&module("pub v: Vec3, pub w: f32"), Code::ThreeWideInBuffer);
    assert_module_rejected(&module("pub v: [Vec3; 2]"), Code::ArrayStride);
    assert_module_rejected(&module("pub a: f32, pub v: Vec2"), Code::ImplicitPadding);
    assert_module_rejected(
        "mod m { pub enum E { A, B } pub struct S { pub e: E } #[gpu_fn] pub fn f(s: S) -> f32 { 1.0 } }",
        Code::EnumInResource,
    );
    assert_module_rejected(
        "mod m { pub struct S<T> { pub x: T } #[gpu_fn] pub fn f(x: f32) -> f32 { x } }",
        Code::GenericStruct,
    );
}

#[test]
fn a_gpu_fn_in_a_module_takes_no_arguments_and_no_cfg() {
    assert_module_rejected(
        "mod m { #[gpu_fn(route = \"x\")] pub fn f(x: f32) -> f32 { x } }",
        Code::GpuArguments,
    );
    assert_module_rejected(
        "mod m { #[cfg(test)] #[gpu_fn] pub fn f(x: f32) -> f32 { x } }",
        Code::MapSignature,
    );
}

#[test]
fn the_kernel_name_of_a_module_function_may_not_be_taken() {
    assert_module_rejected(
        "mod m { pub fn f_map_kernel(x: f32) -> f32 { x } #[gpu_fn] pub fn f(x: f32) -> f32 { x } }",
        Code::MapNameCollision,
    );
}

#[test]
fn a_gpu_module_attribute_on_a_function_in_a_module_is_still_e0716() {
    let message = "`#[gpu_module]` goes on a module, not on a function: a map function takes \
                   `#[gpu_fn]`, on a free scalar function or, when it takes or returns a struct, inside the \
                   `#[gpu_module]` module that declares the struct; the other functions of a module are \
                   helpers or `#[kernel]`s";
    for attribute in ["gpu_module", "gust::gpu_module"] {
        let source = format!("mod m {{ #[{attribute}] pub fn f(x: f32) -> f32 {{ x }} }}");
        let output = expansion(&source, Profile::Other).to_string();
        assert!(output.starts_with(":: core :: compile_error !"), "{output}");
        assert_rendered_code(&output, Code::NestedGpuFunction);
        assert!(output.contains(message), "{attribute}: {output}");
    }
}

#[test]
fn a_rejected_module_returns_without_the_nested_attribute() {
    // Left on, the inner `#[gust::gpu_fn]` would expand by itself in the user's crate and add errors that only
    // follow from the first.
    let source = "mod m { static X: u32 = 1; #[gust::gpu_fn] pub fn f(x: f32) -> f32 { x } pub fn g(x: f32) -> f32 { x } }";
    let output = expansion(source, Profile::Other).to_string();
    assert!(output.starts_with(":: core :: compile_error !"), "{output}");
    assert!(!output.contains("# [gust :: gpu_fn]"), "{output}");
    assert!(
        output.contains("pub fn f") && output.contains("pub fn g"),
        "{output}"
    );
}

#[test]
fn three_wide_types_are_e0204() {
    for source in [
        "pub fn f(v: Vec3) -> f32 { v.x }",
        "pub fn f(v: UVec3) -> f32 { 1.0 }",
        "pub fn f(m: Mat3) -> f32 { 1.0 }",
        "pub fn f(x: f32) -> Vec3 { Vec3::new(x, x, x) }",
    ] {
        assert_rejected(source, Code::ThreeWideInBuffer);
    }
}

#[test]
fn the_dialect_rules_apply_to_the_body() {
    // The validator sees the function as a helper of a module: its codes, not a map code.
    for source in [
        "pub fn f(x: f32) -> f32 { let v = Vec::new(); x }",
        "pub async fn f(x: f32) -> f32 { x }",
    ] {
        let output = expansion(source, Profile::Other).to_string();
        assert!(output.starts_with(":: core :: compile_error !"), "{output}");
        assert!(!output.contains("GUST-E0714"), "{output}");
    }
}

#[test]
fn other_items_are_e0702() {
    for source in [
        "struct S;",
        "const X: u32 = 1;",
        "static Y: u32 = 2;",
        "use std::fmt;",
        "trait T {}",
    ] {
        assert_rejected(source, Code::ItemNotModule);
    }
}

#[test]
fn arguments_are_still_rejected_on_a_function() {
    let output = crate::gpu_impl_with(
        "workgroup(4)".parse().unwrap(),
        "pub fn f(x: f32) -> f32 { x }".parse().unwrap(),
        Profile::Other,
    )
    .to_string();
    assert!(output.starts_with(":: core :: compile_error !"), "{output}");
    assert_rendered_code(&output, Code::GpuArguments);
    assert!(
        output.contains("pub fn f"),
        "the function follows the error: {output}"
    );
}

/// `item` under the attribute of `form`, as the proc macro gets it, with no arguments.
fn under(form: crate::Form, item: &str) -> String {
    crate::gpu_impl_routed(
        form,
        TokenStream::new(),
        item.parse().unwrap(),
        Profile::Other,
        &|_| None,
    )
    .to_string()
}

#[test]
fn gpu_module_on_a_function_is_e0702_and_names_gpu_fn() {
    let output = under(crate::Form::Module, "pub fn f(x: f32) -> f32 { x }");
    assert!(output.starts_with(":: core :: compile_error !"), "{output}");
    assert_rendered_code(&output, Code::ItemNotModule);
    assert!(
        output.contains("`#[gpu_module]` goes on an inline module"),
        "{output}"
    );
    assert!(output.contains("takes `#[gpu_fn]`"), "{output}");
    // The function follows the error as written: no second diagnostic.
    assert!(output.contains("pub fn f"), "{output}");
    assert_eq!(output.matches("[GUST-E").count(), 1, "{output}");
}

#[test]
fn gpu_module_on_a_function_returns_it_without_kernel_and_variant() {
    // `#[kernel]` and `#[variant]` are unknown attributes outside a module: left on, they would be a second error.
    let output = under(
        crate::Form::Module,
        "#[kernel] #[variant(subgroups)] pub fn f(x: f32) -> f32 { x }",
    );
    assert_eq!(output.matches("[GUST-E").count(), 1, "{output}");
    assert!(!output.contains("# [kernel]"), "{output}");
    assert!(!output.contains("variant"), "{output}");
    assert!(output.contains("pub fn f"), "{output}");
}

#[test]
fn gpu_fn_on_a_module_is_e0702_and_names_gpu_module() {
    let output = under(
        crate::Form::Function,
        "mod m { #[kernel] pub fn run() {} pub fn g(x: f32) -> f32 { x } }",
    );
    assert!(output.starts_with(":: core :: compile_error !"), "{output}");
    assert_rendered_code(&output, Code::ItemNotModule);
    assert!(
        output.contains("`#[gpu_fn]` goes on a free scalar function"),
        "{output}"
    );
    assert!(output.contains("takes `#[gpu_module]`"), "{output}");
    // The module follows the error, and the one diagnostic is the only one.
    assert!(output.contains("mod m"), "{output}");
    assert_eq!(output.matches("[GUST-E").count(), 1, "{output}");
}

#[test]
fn each_attribute_on_another_item_names_its_own_form() {
    for (form, own) in [
        (
            crate::Form::Module,
            "`#[gpu_module]` goes on an inline module",
        ),
        (
            crate::Form::Function,
            "`#[gpu_fn]` goes on a free scalar function",
        ),
    ] {
        for source in ["struct S;", "const X: u32 = 1;", "use std::fmt;"] {
            let output = under(form, source);
            assert_rendered_code(&output, Code::ItemNotModule);
            assert!(output.contains(own), "{output}\nfor {source}");
            assert_eq!(output.matches("[GUST-E").count(), 1, "{output}");
        }
    }
}

#[test]
fn a_gpu_fn_written_twice_is_refused() {
    // `lift` takes the first attribute off; a second would expand by itself, so it is the error.
    assert_module_rejected(
        "mod m { #[gpu_fn] #[gpu_fn] pub fn f(x: f32) -> f32 { x } }",
        Code::MapSignature,
    );
}

/// A scratch crate whose manifest declares the route `physics`, removed when dropped.
struct RoutedCrate(std::path::PathBuf);

impl RoutedCrate {
    fn new(name: &str) -> Self {
        let directory =
            std::env::temp_dir().join(format!("gust-mapw1-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(
            directory.join("Cargo.toml"),
            "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n\
             [package.metadata.gust.routes]\nphysics = {}\n",
        )
        .unwrap();
        Self(directory)
    }
}

impl Drop for RoutedCrate {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The expansion of the module `RECORDS` under the route `physics` with the variable set to `value` (if any).
fn routed_records(scratch: &RoutedCrate, value: Option<&str>) -> String {
    use crate::expand::{Environment, expand_module_in_routed, routing};
    let lookup = |name: &str| {
        (name == "GUST_ROUTE__demo__physics")
            .then(|| value.map(str::to_owned))
            .flatten()
    };
    let request = routing::Request {
        tag: Some(routing::Tag {
            text: "physics".to_owned(),
            span: proc_macro2::Span::call_site(),
        }),
        variables: &lookup,
    };
    let environment = Environment {
        manifest_dir: Some(scratch.0.clone()),
        export_dir: None,
        package: Some("demo".to_owned()),
        reported_file: None,
    };
    let module: syn::ItemMod = parse_str(RECORDS).unwrap();
    expand_module_in_routed(module, &environment, Profile::Other, &request)
        .unwrap()
        .to_string()
}

#[test]
fn a_routed_module_with_a_gpu_fn_follows_its_route_in_the_host_calls() {
    let scratch = RoutedCrate::new("records");
    // Routed to the GPU (the default): the GPU calls, and the kernel has its GPU target.
    let gpu = routed_records(&scratch, None);
    assert!(gpu.contains("map_gpu"), "{gpu}");
    assert!(gpu.contains("Target :: Gpu"), "{gpu}");
    // Routed to the CPU by the variable: the CPU family of host calls, the chunk body, no GPU API, and the kernel's
    // CPU target.
    let cpu = routed_records(&scratch, Some("cpu"));
    assert!(cpu.contains("Target :: Cpu"), "{cpu}");
    assert!(!cpu.contains("GpuKernel"), "{cpu}");
    assert!(
        !cpu.contains("map_gpu") && !cpu.contains("gust_wgpu"),
        "{cpu}"
    );
    assert!(cpu.contains("__gust_map_cpu_chunk"), "{cpu}");
    assert!(cpu.contains("scale_map_kernel"), "{cpu}");
}

#[test]
fn a_parameter_named_like_an_item_of_the_module_is_refused() {
    // Probed on the 890M before the check: the parameter becomes a global `StructuredBuffer<float> total;` beside the
    // module's `float total(..)`, and slangc refuses the kernel at run time (E30200, conflicting declaration).
    for source in [
        "mod m { #[gpu_fn] pub fn total(x: f32) -> f32 { x } #[gpu_fn] pub fn scale(total: f32, k: f32) -> f32 { total * k } }",
        "mod m { const LIMIT: u32 = 4; #[gpu_fn] pub fn f(LIMIT: u32) -> u32 { LIMIT } }",
        "mod m { pub struct S { pub a: f32 } #[gpu_fn] pub fn f(S: f32) -> f32 { S } }",
    ] {
        let output = assert_module_rejected(source, Code::MapNameCollision);
        assert!(
            output.contains("has the name of an item of the module"),
            "{output}"
        );
    }
    // Another name is fine.
    let ok = expansion(
        "mod m { #[gpu_fn] pub fn total(x: f32) -> f32 { x } #[gpu_fn] pub fn scale(sum: f32, k: f32) -> f32 { sum * k } }",
        Profile::Other,
    )
    .to_string();
    assert!(!ok.starts_with(":: core :: compile_error !"), "{ok}");
}

// ---------------------------------------------------------------------------------------------------------------
// A tuple result: one output buffer per element (m14.mapmo1, D221).
// ---------------------------------------------------------------------------------------------------------------

/// A module with a struct and a map that returns a struct, a scalar and a `bool` (the premise of slice m14.mapmo1: the
/// generated kernel takes the tuple from the user's function and stores each element through the existing validator
/// and emitter).
const SPLIT: &str = "mod shaders { \
    pub struct S { pub a: f32, pub n: u32 } \
    #[gpu_fn] pub fn split(s: S, k: f32) -> (S, f32, bool) { \
        let moved = S { a: s.a * k, n: s.n + 1u32 }; (moved, s.a + k, s.n > 3u32) } }";

/// A free function with a tuple of scalars of three types.
const BOUNDS: &str =
    "pub fn bounds(x: f32, limit: f32) -> (f32, u32, bool) { (x * 2.0, 7u32, x > limit) }";

#[test]
fn a_tuple_result_is_stored_element_by_element_into_one_buffer_each() {
    let module: syn::ItemMod = parse_str(SPLIT).unwrap();
    let kernels = module_kernel_slang(module);
    assert_eq!(kernels.len(), 1);
    let (name, slang) = &kernels[0];
    assert_eq!(name, "split");
    // Three output buffers (a struct, a float and a word for the `bool`) beside the two inputs; one call of the user's
    // function whose tuple is destructured, then one store per element in tuple order.
    assert_eq!(slang.matches("RWStructuredBuffer<").count(), 3, "{slang}");
    assert_eq!(slang.matches("StructuredBuffer<").count() - 3, 2, "{slang}");
    for output in ["__gust_out0", "__gust_out1", "__gust_out2"] {
        assert!(slang.contains(output), "{output}:\n{slang}");
    }
    assert!(!slang.contains("__gust_out["), "{slang}");
    assert_eq!(slang.matches("= split(").count(), 1, "one call:\n{slang}");
    for element in ["._0;", "._1;", "._2;"] {
        assert!(slang.contains(element), "{element}:\n{slang}");
    }
    // The `bool` element is stored as a word.
    assert!(
        slang.contains("__gust_out2[__gust_j] = uint(__gust_r2);"),
        "{slang}"
    );
}

#[test]
fn a_free_function_with_a_tuple_result_lowers_too() {
    let function: syn::ItemFn = parse_str(BOUNDS).unwrap();
    let slang = kernel_slang(&function);
    assert_eq!(slang.matches("RWStructuredBuffer<").count(), 3, "{slang}");
    // The `bool` element is stored as a word.
    assert!(
        slang.contains("__gust_out2[__gust_j] = uint(__gust_r2);"),
        "{slang}"
    );
}

#[test]
fn the_kernel_of_a_tuple_binds_every_output_and_the_calls_name_the_tuple() {
    let text = expanded(BOUNDS, Profile::Other);
    // Two inputs and three outputs: the kernel's `Run` count is five, each output is bound `Independent`.
    assert!(text.contains("::gust::Run<map_kernel,5usize>"), "{text}");
    for output in ["__gust_out0", "__gust_out1", "__gust_out2"] {
        assert!(
            text.contains(&format!("::gust::Independent(&{output})")),
            "{output}"
        );
    }
    assert!(!text.contains("__gust_out,"), "no plain output: {text}");
    // The calls return tuples: the `Vec`s (a `bool` stays `bool`) and the resident buffers (a `bool` is a `u32` word).
    let vecs = "Result<(::std::vec::Vec<::core::primitive::f32>,::std::vec::Vec<::core::primitive::u32>,\
                ::std::vec::Vec<::core::primitive::bool>),::gust::map::Error>";
    assert!(text.contains(vecs), "{text}");
    let resident = "Result<(::gust_wgpu::GpuVec<::core::primitive::f32>,::gust_wgpu::GpuVec<::core::primitive::u32>,\
                    ::gust_wgpu::GpuVec<::core::primitive::u32>),::gust::map::Error>";
    assert!(text.contains(resident), "{text}");
    // An empty call returns a tuple of empty `Vec`s, and the `bool` element is converted from its words.
    assert!(
        text.contains(
            "return::core::result::Result::Ok((::std::vec::Vec::new(),::std::vec::Vec::new(),::std::vec::Vec::new()));"
        ),
        "{text}"
    );
    assert!(text.contains("__gust_word!=0u32"), "{text}");
}

#[test]
fn a_plain_result_keeps_its_names_and_its_calls() {
    let text = expanded(SAXPY, Profile::Other);
    assert!(text.contains("::gust::Run<map_kernel,4usize>"), "{text}");
    assert!(text.contains("::gust::Independent(&__gust_out)"), "{text}");
    assert!(!text.contains("__gust_out0"), "{text}");
    assert!(
        text.contains("Result<::std::vec::Vec<::core::primitive::f32>,::gust::map::Error>"),
        "{text}"
    );
    assert!(!text.contains("map_threads"), "{text}");
}

#[test]
fn the_cpu_profile_runs_a_tuple_in_parallel_pieces() {
    let text = expanded(BOUNDS, Profile::Cpu);
    assert!(!text.contains("gust_wgpu"), "no GPU API: {text}");
    // The same parallel path as a plain result: the thread count, the chunk body, one runner over a run of tuples.
    for needle in [
        "::gust::cpu::parallel::map_threads(__gust_n)",
        "::gust::cpu::parallel::require_own_index::<map_kernel>();",
        "pubfn__gust_map_cpu_chunk(",
        "__gust_chunk:&mut[(::core::primitive::f32,::core::primitive::u32,::core::primitive::u32,)],",
        "let(__gust_r0,__gust_r1,__gust_r2,)=bounds(__gust_x0,__gust_x1);",
        "__gust_chunk[(__gust_i-__gust_lo)asusize]=(__gust_r0,__gust_r1,u32::from(__gust_r2),);",
        "::gust::cpu::parallel::zero::<::core::primitive::u32>(__gust_device)",
        "::gust::cpu::parallel::run_map_chunked(&mut__gust_out,__gust_threads,",
        "__gust_map_cpu_chunk(__gust_lo,__gust_hi,__gust_s0,__gust_s1,__gust_chunk,__gust_cur)",
        "__gust_host2.push(__gust_part2!=0u32);",
        "::core::result::Result::Ok((__gust_host0,__gust_host1,__gust_host2))",
    ] {
        assert!(text.contains(needle), "missing {needle}: {text}");
    }
    // No trip through the sequential `Run` impl.
    for absent in ["map_kernel::dispatch(", "::submit(", "__GustD"] {
        assert!(!text.contains(absent), "the cpu map must not have {absent}");
    }
    // The thread setting is checked before the empty return, as for a plain result.
    let check = text.find("map_threads(__gust_n)").unwrap();
    let empty = text.find("if__gust_n==0u32").unwrap();
    assert!(check < empty, "{text}");
    // An empty call returns a tuple of empty `Vec`s.
    assert!(
        text.contains(
            "return::core::result::Result::Ok((::std::vec::Vec::new(),::std::vec::Vec::new(),::std::vec::Vec::new()));"
        ),
        "{text}"
    );
    // A plain result keeps its runner and has no tuple code; every other profile has no cpu runner at all.
    let plain = expanded(SAXPY, Profile::Cpu);
    assert!(plain.contains("run_map_into_vec") && !plain.contains("run_map_chunked"));
    assert!(!plain.contains("parallel::zero"));
    assert!(!expanded(BOUNDS, Profile::Other).contains("gust::cpu::parallel"));
}

#[test]
fn a_tuple_result_of_the_wrong_shape_is_e0714_worded_for_the_element() {
    let nine = "pub fn f(x: f32) -> (f32, f32, f32, f32, f32, f32, f32, f32, f32) { (x, x, x, x, x, x, x, x, x) }";
    for (source, words) in [
        (
            "pub fn f(x: f32) -> ((f32, f32), f32) { ((x, x), x) }",
            "element 1 of the result is a tuple",
        ),
        (
            "pub fn f(x: f32) -> (f32, (f32, f32)) { (x, (x, x)) }",
            "element 2 of the result is a tuple",
        ),
        (
            "pub fn f(x: f32) -> (f32,) { (x,) }",
            "a tuple of 1 element",
        ),
        (nine, "a tuple of 9 elements"),
        (
            "pub fn f(x: f32) -> (f32, [f32; 2]) { (x, [x, x]) }",
            "element 2 of the result has a type a map function cannot take",
        ),
        (
            "pub fn f(x: f32) -> (Option<f32>, f32) { (Some(x), x) }",
            "element 1 of the result has a type a map function cannot take",
        ),
        (
            "pub fn f(x: f32) -> (f32, &f32) { (x, &x) }",
            "element 2 of the result has a type a map function cannot take",
        ),
        (
            "pub fn f(x: f32) -> (f32, Outside) { (x, Outside) }",
            "element 2 of the result has a type a map function cannot take",
        ),
        (
            "pub fn f(x: (f32, f32)) -> f32 { x.0 }",
            "parameter `x` is a tuple",
        ),
        (
            "pub fn f(x: f32, out: &mut f32) -> f32 { x }",
            "parameter `out` is a `&mut` out parameter",
        ),
    ] {
        let output = expansion(source, Profile::Other).to_string();
        assert!(
            output.starts_with(":: core :: compile_error !"),
            "{output}\nfor {source}"
        );
        assert_rendered_code(&output, Code::MapSignature);
        assert!(output.contains(words), "{words}: {output}");
    }
    // A 3-wide element keeps its own code, worded for the element.
    assert_rejected(
        "pub fn f(x: f32) -> (f32, Vec3) { (x, Vec3::new(x, x, x)) }",
        Code::ThreeWideInBuffer,
    );
    // Eight elements are the most; the same function inside a module passes the same rules.
    let eight =
        "pub fn f(x: f32) -> (f32, f32, f32, f32, f32, f32, f32, f32) { (x, x, x, x, x, x, x, x) }";
    let text = expansion(eight, Profile::Other).to_string();
    assert!(!text.starts_with(":: core :: compile_error !"), "{text}");
    assert_module_rejected(
        "mod m { #[gpu_fn] pub fn f(x: f32) -> ((f32, f32), f32) { ((x, x), x) } }",
        Code::MapSignature,
    );
}

/// A scratch crate whose manifest asks for the portable limits, removed when dropped.
struct PortableCrate(std::path::PathBuf);

impl PortableCrate {
    fn new(name: &str) -> Self {
        let directory =
            std::env::temp_dir().join(format!("gust-mapmo1-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(
            directory.join("Cargo.toml"),
            "[package]\nname = \"demo\"\nversion = \"0.0.0\"\n\n[package.metadata.gust]\nlimits = \"portable\"\n",
        )
        .unwrap();
        Self(directory)
    }
}

impl Drop for PortableCrate {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn a_tuple_map_counts_its_outputs_against_the_portable_storage_buffer_floor() {
    let scratch = PortableCrate::new("limits");
    // Four parameters and four outputs are the floor of eight; five and four are nine.
    let at_floor: syn::ItemFn = parse_str(
        "pub fn at(p0: f32, p1: f32, p2: f32, p3: f32) -> (f32, f32, f32, f32) { (p0, p1, p2, p3) }",
    )
    .unwrap();
    crate::expand::expand_map_with_directories(at_floor, Some(&scratch.0)).unwrap();
    let over: syn::ItemFn = parse_str(
        "pub fn over(p0: f32, p1: f32, p2: f32, p3: f32, p4: f32) -> (f32, f32, f32, f32) { (p0, p1, p2, p4) }",
    )
    .unwrap();
    let message = crate::expand::expand_map_with_directories(over, Some(&scratch.0))
        .unwrap_err()
        .to_string();
    assert!(message.starts_with("[GUST-E0746] "), "{message}");
    assert!(message.contains("storage buffer count is 9"), "{message}");
}

#[test]
fn the_generated_kernel_is_a_debug_kernel_under_the_switch_unless_it_opts_out() {
    // m15.dbg1a (D240, owner proxy ruling): with `GUST_DEBUG=1` the kernel of `#[gpu_fn]` is checked like a written one
    // (its scaffold reads and stores included, and the divisions of the user's function as a helper); `debug = "off"`
    // leaves it plain. With the switch unset the clause is inert.
    let _on = crate::slang::debug::force_switch(true);
    let checked = expanded(SAXPY, Profile::Other);
    assert!(
        checked.contains("gpu_saxpy_map_kernel"),
        "the kernel's Slang is in the expansion: {checked}"
    );
    for needle in ["__gust_debug", "DebugInfo"] {
        assert!(checked.contains(needle), "{needle} in the expansion");
    }
    // The inert marker is removed by the module expansion.
    assert!(!checked.contains("__gust_generated"), "{checked}");
    let off = expanded_with("debug = \"off\"", SAXPY, Profile::Other);
    assert!(off.contains("gpu_saxpy_map_kernel"), "{off}");
    for needle in [
        "__gust_debug",
        "DebugInfo",
        "__gust_chk",
        "__gust_zchk",
        "__gust_generated",
    ] {
        assert!(!off.contains(needle), "{needle} in the expansion");
    }
    drop(_on);
    let _unset = crate::slang::debug::force_switch(false);
    assert_eq!(
        expanded(SAXPY, Profile::Other),
        expanded_with("debug = \"off\"", SAXPY, Profile::Other)
    );
}

#[test]
fn a_gpu_fn_in_a_module_takes_debug_off_and_nothing_else() {
    let _on = crate::slang::debug::force_switch(true);
    let module = |attribute: &str| {
        format!(
            "mod m {{ {attribute} pub fn f(x: f32, y: f32) -> f32 {{ x / y }} #[gpu_fn] pub fn g(x: f32) -> f32 {{ x }} }}"
        )
    };
    let kernels = |attribute: &str| {
        let module: syn::ItemMod = parse_str(&module(attribute)).unwrap();
        module_kernel_slang(module)
    };
    let with = kernels("#[gpu_fn(debug = \"off\")]");
    let without = kernels("#[gpu_fn]");
    let slang = |kernels: &[(String, String)], name: &str| {
        kernels
            .iter()
            .find(|(function, _)| function == name)
            .unwrap()
            .1
            .clone()
    };
    // `f` opted out: no debug buffer; `g` did not: its scaffold reads are checked.
    assert!(!slang(&with, "f").contains("__gust_debug"));
    assert!(slang(&with, "g").contains("__gust_debug"));
    // Without the argument, `f` is checked, and its division is a helper site.
    assert!(slang(&without, "f").contains("__gust_debug"));
    assert_module_rejected(&module("#[gpu_fn(route = \"x\")]"), Code::GpuArguments);
    for malformed in [
        "#[gpu_fn(debug = \"on\")]",
        "#[gpu_fn(debug)]",
        "#[gpu_fn(debug = 1)]",
        "#[gpu_fn(debug = \"off\", debug = \"off\")]",
    ] {
        assert_module_rejected(&module(malformed), Code::DebugOffForm);
    }
}

#[test]
fn a_free_gpu_fn_takes_debug_off_and_a_gpu_module_refuses_it() {
    for malformed in [
        "debug = \"on\"",
        "debug",
        "debug = 1",
        "debug = \"off\", debug = \"off\"",
    ] {
        let output = crate::gpu_impl_with(
            malformed.parse().unwrap(),
            "pub fn f(x: f32) -> f32 { x }".parse().unwrap(),
            Profile::Other,
        )
        .to_string();
        assert!(output.starts_with(":: core :: compile_error !"), "{output}");
        assert_rendered_code(&output, Code::DebugOffForm);
        assert!(output.contains("pub fn f"), "{output}");
    }
    // Beside `route` and `crate`, in any order.
    let both = crate::gpu_impl_with(
        "debug = \"off\", crate = ::gust".parse().unwrap(),
        "pub fn f(x: f32) -> f32 { x }".parse().unwrap(),
        Profile::Other,
    )
    .to_string();
    assert!(!both.starts_with(":: core :: compile_error !"), "{both}");
    // A module's own kernels are written: the argument is refused there.
    let output = crate::gpu_impl_routed(
        crate::Form::Module,
        "debug = \"off\"".parse().unwrap(),
        "mod m { #[kernel] pub fn k(id: SV_DispatchThreadID) { } }"
            .parse()
            .unwrap(),
        Profile::Other,
        &|_| None,
    )
    .to_string();
    assert!(output.starts_with(":: core :: compile_error !"), "{output}");
    assert_rendered_code(&output, Code::GpuArguments);
}

#[test]
fn a_map_kernel_that_cannot_be_instrumented_names_gpu_fn_in_its_errors() {
    // Export mode refuses a debug kernel (GUST-E0763), and the text names the opt-out the user can write.
    let _on = crate::slang::debug::force_switch(true);
    let scratch = std::env::temp_dir().join(format!("gust map export {}", std::process::id()));
    let _ = std::fs::remove_dir_all(&scratch);
    std::fs::create_dir_all(&scratch).unwrap();
    let environment = crate::expand::Environment {
        manifest_dir: None,
        export_dir: Some(scratch.clone()),
        package: Some("demo".to_owned()),
        reported_file: Some("src/demo.rs".to_owned()),
    };
    let function: syn::ItemFn = parse_str(SAXPY).unwrap();
    let error = crate::expand::expand_map_in_routed(
        function,
        &environment,
        Profile::Other,
        &crate::expand::routing::Request::none(),
    )
    .expect_err("export mode refuses a debug kernel");
    let _ = std::fs::remove_dir_all(&scratch);
    let text = error.to_string();
    assert!(text.contains(Code::DebugWithExport.text()), "{text}");
    assert!(
        text.contains("add `debug = \"off\"` to this `#[gpu_fn(..)]`"),
        "{text}"
    );
}

#[test]
fn the_scaffold_of_a_map_kernel_has_its_own_sites_under_the_switch() {
    // m15.dbg1a, ruling Q5: the generated reads and stores are checked like any access (no exemption). The site text
    // is the generated expression, and the kernel is a debug kernel through its scaffold alone: `saxpy` has no
    // division.
    let _on = crate::slang::debug::force_switch(true);
    let function: syn::ItemFn = parse_str(SAXPY).unwrap();
    let generated = map_kernel(&function, Profile::Other).unwrap();
    let (_, items) = generated.module.content.as_ref().unwrap();
    let kernel = items
        .iter()
        .find_map(|item| match item {
            syn::Item::Fn(function) if function.sig.ident == "map_kernel" => Some(function),
            _ => None,
        })
        .unwrap();
    let options = kernel_options(kernel).unwrap().unwrap();
    let emitted = emit_kernel(&generated.module, kernel, options).unwrap();
    let texts: Vec<String> = emitted
        .sites
        .iter()
        .map(|site| site.text.replace(' ', ""))
        .collect();
    assert!(
        texts.iter().any(|text| text == "__gust_out[__gust_j]"),
        "{texts:?}"
    );
    assert!(emitted.source.contains("__gust_debug"));
    assert!(
        emitted
            .sites
            .iter()
            .all(|site| site.kind != crate::slang::debug::SiteKind::Divisor),
        "saxpy has no division, so the scaffold is the only reason for the debug buffer: {texts:?}"
    );
}

#[test]
fn the_in_module_gpu_fn_with_the_switch_unset_is_the_same_with_and_without_the_opt_out() {
    let _off = crate::slang::debug::force_switch(false);
    let module = |attribute: &str| {
        format!("mod m {{ {attribute} pub fn f(x: f32, y: f32) -> f32 {{ x + y }} }}")
    };
    let expand_module = |attribute: &str| {
        crate::gpu_impl_with(
            TokenStream::new(),
            module(attribute).parse().unwrap(),
            Profile::Other,
        )
        .to_string()
    };
    let plain = expand_module("#[gpu_fn]");
    assert!(!plain.starts_with(":: core :: compile_error"), "{plain}");
    assert_eq!(plain, expand_module("#[gpu_fn(debug = \"off\")]"));
    assert!(!plain.contains("__gust_generated") && !plain.contains("__gust_debug"));
}

#[test]
fn the_refusals_of_gpu_fn_arguments_name_debug_off_where_it_is_taken() {
    let _off = crate::slang::debug::force_switch(false);
    // Inside a module: anything but `debug = "off"` is the in-module refusal, whatever the parser said first.
    for attribute in [
        "#[gpu_fn(foo)]",
        "#[gpu_fn(route = \"x\")]",
        "#[gpu_fn(crate = ::gust)]",
        "#[gpu_fn(debug = \"off\", foo)]",
    ] {
        let source = format!("mod m {{ {attribute} pub fn f(x: f32) -> f32 {{ x }} }}");
        let text = assert_module_rejected(&source, Code::GpuArguments);
        assert!(
            text.contains(
                "takes no arguments but `debug = \\\"off\\\"`: the module's own `route` and `crate` apply to it"
            ),
            "{attribute}: {text}"
        );
    }
    // At top level: the list of the arguments names it.
    let output = crate::gpu_impl_with(
        "workgroup(4)".parse().unwrap(),
        "pub fn f(x: f32) -> f32 { x }".parse().unwrap(),
        Profile::Other,
    )
    .to_string();
    assert!(
        output.contains("`#[gpu_fn]` also takes `debug = \\\"off\\\"`"),
        "{output}"
    );
}

#[test]
fn the_strict_profile_check_and_the_const_assert_of_a_generated_kernel_are_emitted_under_the_switch_only()
 {
    // m15.dbg1a, Q14: the tokens of the second compile-time check beside the strict-profile check, and the text of the
    // const assert, name `#[gpu_fn(..)]`; with the switch unset neither is emitted.
    let on = {
        let _on = crate::slang::debug::force_switch(true);
        expansion(SAXPY, Profile::Other).to_string()
    };
    assert!(
        on.contains("const _ : () = :: core :: assert ! (! :: gust :: profile :: STRICT ,"),
        "{on}"
    );
    assert!(
        on.contains("has no precompiled artifact, so a strict profile (GUST_PROFILE native or web) cannot build it: add `debug = \\\"off\\\"` to this `#[gpu_fn(..)]` (it then has no automatic checks), build with GUST_PROFILE=dev, or unset GUST_DEBUG"),
        "{on}"
    );
    assert!(
        on.contains("debug-assertions = true, add `debug = \\\"off\\\"` to this `#[gpu_fn(..)]` (it then has no automatic checks), or unset GUST_DEBUG"),
        "{on}"
    );
    let off = {
        let _off = crate::slang::debug::force_switch(false);
        expansion(SAXPY, Profile::Other).to_string()
    };
    assert!(
        !off.contains("STRICT") && !off.contains("debug-assertions"),
        "{off}"
    );
}
