//! The typed `capture` of a kernel (slice g2.cap): copy the inputs of one GPU call and replay it on the CPU twin.

use super::*;

/// The generated `capture` of one kernel whose twin exists. It lives beside the twin and under the twin's gate (a test
/// build of the crate that defines the kernel, or `--cfg gust_dual`); the `cpu` profile has no GPU to capture from, so
/// it gets none. A kernel with a texture or a sampler copies each texture and records each sampler (m15.texcap): its
/// `capture` is bounded by `CaptureTextures` (a texture) or `CaptureSamplers` (a sampler), where a buffer-only kernel's
/// stays `CaptureDevice`, so its tokens do not move.
///
/// The body of the replay is the twin's own, built from the same acquisitions and arguments (`TwinParts`), once for
/// each id of an iterator the caller chooses; the twin's `submit_call` itself is left as it is.
pub(super) fn capture_items(
    stage: &dyn StageProfile,
    kernel: &syn::Ident,
    typecheck: &syn::Ident,
    parts: &TwinParts<'_>,
    profile: Profile,
    traced: Option<&syn::Ident>,
) -> TokenStream {
    if profile.is_cpu() {
        return TokenStream::new();
    }
    // The replay walks the invocations the way the linear harness does (`gust::capture::Captured` takes
    // `cpu::invocations`). A harness added to `TwinHarness` makes this `match` fail to compile until the replay learns
    // it, as the twin's own `match stage.twin()` does, so a new harness is never replayed in the wrong order.
    match stage.twin() {
        TwinHarness::Linear => {}
    }
    let sampled = !parts.sampler_labels.is_empty();
    // A kernel with samplers and no resource has no typed call (see `typed_call_items`), so nothing can be captured.
    if sampled && parts.resources.is_empty() {
        return TokenStream::new();
    }
    let count = parts.resources.len();
    let sampler_count = parts.sampler_labels.len();
    let has_texture = parts.resources.iter().any(|resource| {
        matches!(
            resource.kind,
            TwinResourceKind::SampledTexture(_) | TwinResourceKind::StorageTexture(_)
        )
    });
    let mut captures = Vec::new();
    let mut rebinds = Vec::new();
    for (index, resource) in parts.resources.iter().enumerate() {
        let label = &resource.label;
        match &resource.kind {
            TwinResourceKind::Read(element) | TwinResourceKind::Write(element) => {
                let access = if matches!(resource.kind, TwinResourceKind::Read(_)) {
                    quote!(::gust::Access::ReadOnly)
                } else {
                    quote!(::gust::Access::ReadWrite)
                };
                captures.push(quote! {
                    ::gust::capture::capture_storage::<__GustD, #element>(
                        __gust_device,
                        &__gust_bindings[#index],
                        #label,
                        #access,
                        &__gust_cpu,
                    )?
                });
                rebinds.push(quote! {
                    ::gust::capture::bind_storage::<#element>(&__gust_slots[#index], #access)?
                });
            }
            TwinResourceKind::Uniform(element) => {
                captures.push(quote! {
                    ::gust::capture::capture_uniform::<__GustD, #element>(
                        __gust_device,
                        &__gust_bindings[#index],
                        #label,
                        &__gust_cpu,
                    )?
                });
                rebinds.push(quote! {
                    ::gust::capture::bind_uniform::<#element>(&__gust_slots[#index])?
                });
            }
            // A sampled texture is held in the 32-bit carrier of its texel type, never restored; a storage or write-only
            // texture in its own format, restored before every run (see `gust::capture`).
            TwinResourceKind::SampledTexture(carrier) => {
                captures.push(quote! {
                    ::gust::capture::capture_texture_sampled::<__GustD, #carrier>(
                        __gust_device,
                        &__gust_bindings[#index],
                        #label,
                        &__gust_cpu,
                    )?
                });
                rebinds.push(quote! {
                    ::gust::capture::bind_texture::<#carrier>(
                        &__gust_slots[#index],
                        ::gust::Access::ReadOnly,
                    )?
                });
            }
            TwinResourceKind::StorageTexture(marker) => {
                captures.push(quote! {
                    ::gust::capture::capture_texture_storage::<__GustD, #marker>(
                        __gust_device,
                        &__gust_bindings[#index],
                        #label,
                        &__gust_cpu,
                    )?
                });
                rebinds.push(quote! {
                    ::gust::capture::bind_texture::<#marker>(
                        &__gust_slots[#index],
                        ::gust::Access::ReadWrite,
                    )?
                });
            }
        }
    }
    // The samplers' slots come after the resources', in declaration order: `__gust_slots[count + k]`.
    let mut sampler_captures = Vec::new();
    let mut sampler_rebinds = Vec::new();
    for (k, label) in parts.sampler_labels.iter().enumerate() {
        sampler_captures.push(quote! {
            ::gust::capture::capture_sampler::<__GustD>(&__gust_samplers[#k], #label, &__gust_cpu)
        });
        let slot = count + k;
        sampler_rebinds.push(quote! {
            ::gust::capture::bind_sampler(&__gust_slots[#slot])?
        });
    }
    let sampler_names = parts.sampler_names;
    let names = parts.names;
    let acquisitions = parts.acquisitions;
    let arguments = parts.arguments;
    // The replay function over a body: the twin's own, and under `GUST_DEBUG=1` a second over the traced copy of it
    // (`trace_element`, spike m15.t1). Without a traced copy the tokens are what they always were.
    // A kernel with samplers rebuilds a `SampledCall` and binds the samplers by their names as the twin's `submit_call`
    // does; a kernel without keeps the tokens it always had.
    let (build_call, bind_samplers) = if sampler_count == 0 {
        (
            quote! {
                ::gust::Call::<::gust::cpu::CpuDevice, #kernel, #count>::new_extent(
                    __gust_extent,
                    [#(#rebinds),*],
                )
            },
            TokenStream::new(),
        )
    } else {
        let sampler_count = proc_macro2::Literal::usize_unsuffixed(sampler_count);
        (
            quote! {
                ::gust::SampledCall::<::gust::cpu::CpuDevice, #kernel, #count, #sampler_count>::new_extent_with_samplers(
                    __gust_extent,
                    [#(#rebinds),*],
                    [#(#sampler_rebinds),*],
                )
            },
            quote!(let [#(#sampler_names),*] = *__gust_call.samplers();),
        )
    };
    let replay_fn = |name: &syn::Ident, body: &syn::Ident| {
        quote! {
            #[allow(unused_variables)]
            fn #name(
                __gust_cpu: &::gust::cpu::CpuDevice,
                __gust_extent: ::gust::Extent,
                __gust_slots: &[::gust::capture::Slot],
                __gust_ids: &mut dyn ::core::iter::Iterator<Item = ::gust::UVec3>,
            ) -> ::core::result::Result<(), ::gust::cpu::Error> {
                let __gust_call = #build_call;
                ::gust::cpu::validate(__gust_cpu, &__gust_call)?;
                let [#(#names),*] = *__gust_call.bindings();
                #bind_samplers
                #(#acquisitions)*
                for __gust_id in __gust_ids {
                    #body(#(#arguments),*);
                }
                ::core::result::Result::Ok(())
            }
        }
    };
    let replay = replay_fn(&format_ident!("__gust_replay"), typecheck);
    let (traced_replay, with_trace) = match traced {
        Some(traced) => {
            let name = format_ident!("__gust_replay_traced");
            (replay_fn(&name, traced), quote!(.with_trace(#name)))
        }
        None => (TokenStream::new(), TokenStream::new()),
    };
    // The device bound: a texture needs a device that can copy it, a sampler one that can check and read it. A kernel
    // with neither keeps `CaptureDevice`, so its generated tokens are what they were.
    let bound = if sampler_count > 0 {
        quote!(::gust::capture::CaptureSamplers)
    } else if has_texture {
        quote!(::gust::capture::CaptureTextures)
    } else {
        quote!(::gust::capture::CaptureDevice)
    };
    let (check, samplers_binding) = if sampler_count == 0 {
        (
            quote! {
                __gust_device
                    .check_call(
                        __gust_call.kernel(),
                        __gust_call.extent(),
                        __gust_call.bindings(),
                    )
                    .map_err(::gust::capture::Error::Call)?;
            },
            TokenStream::new(),
        )
    } else {
        (
            quote! {
                __gust_device
                    .check_sampled_call(
                        __gust_call.kernel(),
                        __gust_call.extent(),
                        __gust_call.bindings(),
                        __gust_call.samplers(),
                    )
                    .map_err(::gust::capture::Error::Call)?;
            },
            quote!(let __gust_samplers = __gust_call.samplers();),
        )
    };
    let all_captures: Vec<TokenStream> = captures.into_iter().chain(sampler_captures).collect();
    capture_fn(
        kernel,
        count,
        sampler_count,
        bound,
        &format!(
            "Capture the call `__gust_call` of `{kernel}` for replay on its CPU twin: copy every bound buffer and \
             uniform from `__gust_device` as they are now, so call it before the dispatch. A buffer bound with \
             `gust::Independent` (a one-word counter beside the element-indexed buffers) is copied whole, at its own \
             length. The result owns the copies, \
             and `run_element`, `run_until` and `run_all` run chosen invocations of the twin over them (a debugger can \
             break in the kernel body there). A call the device would refuse is refused first, with the device's \
             error. A replay reproduces the twin's order, not the GPU's schedule: for a race-free kernel without \
             atomics that equals the GPU's result; with atomics or an order-dependent result it is one member of the \
             allowed set, not the history the GPU had. It runs the twin's body, which for a kernel with variants is \
             the portable variant, not necessarily the body the GPU ran. It opens no log scope, so a `gpu_log!` in \
             the body records nothing during a replay (the capture keeps its CPU device private, so a report could \
             not be reached). A read-only buffer can be captured only on a \
             device opened with capture-capable allocation (`DeviceOptions::with_capture`). A bound texture is copied \
             whole, at the level and layer the call binds, and a bound sampler is recorded; a texture that cannot be \
             copied is refused, never skipped."
        ),
        quote! {
            #replay
            #traced_replay
            // The device's own dispatch validation first: a call it would refuse is not captured.
            #check
            let __gust_cpu = ::gust::cpu::CpuDevice::new();
            let __gust_bindings = __gust_call.bindings();
            #samplers_binding
            let __gust_slots = ::std::vec![#(#all_captures),*];
            ::core::result::Result::Ok(::gust::capture::Captured::new(
                __gust_cpu,
                __gust_call.extent(),
                __gust_slots,
                __gust_replay,
            ) #with_trace)
        },
    )
}

/// The marker of the carrier that holds the copy of a sampled texture: the 32-bit format of the kernel's texel type
/// (`f32` is `R32Float`, `Vec2` is `Rg32Float`, `Vec4` is `Rgba32Float`, `u32` is `R32Uint`, `i32` is `R32Sint`, the
/// integer vectors likewise). A sampled texture names no format in the kernel, so the carrier is chosen by class and
/// width, which the call check has already matched to the bound texture.
pub(super) fn carrier_marker(spec: &crate::slang::texture::TextureSpec<'_>) -> TokenStream {
    crate::slang::texture::FORMATS
        .iter()
        .find(|format| {
            format.scalar == spec.scalar
                && format.channels == spec.channels
                && format.marker.contains("32")
        })
        .expect("every texel class and width of a sampled texture has a 32-bit format")
        .marker_tokens()
}

/// The `capture` of a kernel with no twin (`cpu = "unsupported"`, or no body that runs without a capability): it always
/// returns `gust::capture::Error::NoTwin` (and the call is still type-checked like every other kernel's). Nothing for a
/// kernel that has no typed call (a plain value parameter, or a sampler without a resource) or under the `cpu` profile.
pub(super) fn no_twin_items(
    stage: &dyn StageProfile,
    kernel: &syn::Ident,
    inputs: &syn::punctuated::Punctuated<syn::FnArg, syn::Token![,]>,
    profile: Profile,
) -> syn::Result<TokenStream> {
    if profile.is_cpu() {
        return Ok(TokenStream::new());
    }
    let (mut resources, mut samplers) = (0_usize, 0_usize);
    for input in inputs {
        let syn::FnArg::Typed(input) = input else {
            continue;
        };
        match parameter_flavor_in(stage, &input.ty) {
            ParameterFlavor::Sampler => samplers += 1,
            ParameterFlavor::StorageRead
            | ParameterFlavor::StorageReadWrite
            | ParameterFlavor::Uniform
            | ParameterFlavor::SampledTexture
            | ParameterFlavor::StorageTexture
            | ParameterFlavor::WriteTexture => resources += 1,
            ParameterFlavor::Value => return Ok(TokenStream::new()),
            ParameterFlavor::Invocation
            | ParameterFlavor::LocalId
            | ParameterFlavor::GroupId
            | ParameterFlavor::Workgroup => {}
        }
    }
    // The typed call of such a kernel does not exist (see `typed_call_items`), so there is nothing to capture.
    if resources == 0 && samplers > 0 {
        return Ok(TokenStream::new());
    }
    let kernel_text = kernel.to_string();
    // The bound is the one this function always had: it replays nothing, so it asks nothing of the device.
    let bound = if samplers == 0 {
        quote!(::gust::capture::CaptureDevice)
    } else {
        quote!(::gust::capture::CaptureDevice + ::gust::SamplerDevice)
    };
    Ok(capture_fn(
        kernel,
        resources,
        samplers,
        bound,
        &format!(
            "`{kernel}` has no CPU twin to replay on (`cpu = \"unsupported\"`, or no body that runs without a \
             capability): always returns `gust::capture::Error::NoTwin`."
        ),
        quote! {
            let _ = (__gust_device, __gust_call);
            ::core::result::Result::Err(::gust::capture::Error::NoTwin {
                kernel: #kernel_text,
            })
        },
    ))
}

/// The signature of `capture` over the typed call of `count` resources and `samplers` samplers, with `body`.
fn capture_fn(
    kernel: &syn::Ident,
    count: usize,
    samplers: usize,
    bounds: TokenStream,
    doc: &str,
    body: TokenStream,
) -> TokenStream {
    let count = proc_macro2::Literal::usize_unsuffixed(count);
    let call_type = if samplers == 0 {
        quote!(::gust::Call<'r, __GustD, Self, #count>)
    } else {
        let samplers = proc_macro2::Literal::usize_unsuffixed(samplers);
        quote!(::gust::SampledCall<'r, __GustD, Self, #count, #samplers>)
    };
    quote! {
        #[cfg(any(test, gust_dual))]
        impl #kernel {
            #[doc = #doc]
            #[allow(unused_variables, clippy::type_complexity)]
            pub fn capture<'r, __GustD>(
                __gust_device: &__GustD,
                __gust_call: &#call_type,
            ) -> ::core::result::Result<
                ::gust::capture::Captured<Self>,
                ::gust::capture::Error<<__GustD as ::gust::Device>::Error>,
            >
            where
                __GustD: #bounds,
            {
                #body
            }
        }
    }
}
