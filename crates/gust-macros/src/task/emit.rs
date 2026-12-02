//! What a [`TaskPlan`] makes of itself (m14.dx20b, a split of `task.rs`): the fused kernel of two stages, the statements
//! of the kernel body, the type items, the markers, and the host function and the value of the call.

use proc_macro2::TokenStream;
use quote::{ToTokens, format_ident, quote};
use syn::{ext::IdentExt as _, visit_mut::VisitMut};

use super::{
    ChainLocal, ChainReads, DeferredStores, Extent, OUT, OUT2, Second, TaskPlan, VAL, WIN,
    batch_form, enum_decoder, find_name, mentions_name, mentions_return,
};
use crate::par_for::{Binding, Kind, Plan, Scalar};

impl TaskPlan {
    /// The fused kernel of two free 1-D stages of one batch (the hidden `fused(..)` clause): the first stage's plan
    /// carrying the second's body, and the union of what the two capture. `axis_b` is the second closure's loop
    /// variable. Each refusal is by name.
    pub(crate) fn fused(
        first: Self,
        second: Self,
        axis_b: Option<syn::Ident>,
    ) -> syn::Result<Self> {
        let (Some(mut a), Some(mut b)) = (first.batch, second.batch) else {
            unreachable!("a fused member is a stage of a batch")
        };
        let builder = a.builder.clone();
        let refuse = |message: &str| Err(batch_form(&builder, message));
        let free = |plan_target: &Option<(syn::Ident, syn::Expr)>,
                    scatter: &[syn::Ident],
                    atomic: bool,
                    rank: usize,
                    second: bool| {
            plan_target.is_none() && scatter.is_empty() && !atomic && rank == 1 && !second
        };
        if !free(
            &first.target,
            &first.scatter,
            first.atomic,
            first.rank,
            first.second.is_some(),
        ) || !free(
            &second.target,
            &second.scatter,
            second.atomic,
            second.rank,
            second.second.is_some(),
        ) {
            return refuse(
                "a fused kernel is two free 1-D stages (`|i| -> T { .. }`): not an in-place, scatter, atomic or 2-D stage",
            );
        }
        let (Some(tail_a), Some(tail_b)) = (first.tail, second.tail) else {
            return refuse("a fused kernel is two free 1-D stages with a result each");
        };
        let (Extent::Shape(shape_a), Extent::Shape(shape_b)) = (&first.extent, &second.extent)
        else {
            return refuse("a fused kernel is two free 1-D stages");
        };
        if quote!(#shape_a).to_string() != quote!(#shape_b).to_string() {
            return refuse("the two stages of a fused kernel must have one shape");
        }
        if a.builder != b.builder {
            return refuse("the two stages of a fused kernel belong to one builder");
        }
        if a.enum_result.is_some() || b.enum_result.is_some() {
            return refuse("a stage whose result is an enum is not fused");
        }
        if a.facts.atomic || b.facts.atomic {
            return refuse("a stage that calls an atomic is not fused");
        }
        if !a.enum_params.is_empty()
            || !b.enum_params.is_empty()
            || !a.enum_views.is_empty()
            || !b.enum_views.is_empty()
            || !a.enum_checks.is_empty()
            || !b.enum_checks.is_empty()
        {
            return refuse("a stage with an enum parameter or element is not fused");
        }
        let returns = |stmts: &[syn::Stmt], tail: &syn::Expr| {
            let mut tokens = TokenStream::new();
            for stmt in stmts {
                stmt.to_tokens(&mut tokens);
            }
            tail.to_tokens(&mut tokens);
            mentions_return(tokens)
        };
        if returns(&first.stmts, &tail_a) || returns(&second.stmts, &tail_b) {
            return refuse(
                "a stage with a `return` is not fused: it would end the other stage's work too",
            );
        }
        if a.views
            .iter()
            .chain(&b.views)
            .any(|view| view.target || view.scatter)
        {
            return refuse("a fused kernel only reads its handles");
        }
        let first_reads: Vec<syn::Ident> = a.views.iter().map(|view| view.name.clone()).collect();
        let mut second_reads: Vec<syn::Ident> =
            b.views.iter().map(|view| view.name.clone()).collect();
        let mut second_stmts = second.stmts;
        let mut tail_b = tail_b;
        let mut chain = None;
        if let Some(link) = b.chain.take() {
            // A chain (m14.pfcm): the second stage reads the first one's result at its own index, and the kernel hands it
            // over in a local. The first result is the kernel's own result (written, not read), so the second stage's view
            // of it goes, and so does what the analysis said the second stage does to it.
            let producer = link.producer.clone();
            let Some(position) = b
                .views
                .iter()
                .position(|view| view.name.unraw() == producer.as_str())
            else {
                return refuse(
                    "the second stage of a chain does not read the first one's result by its name",
                );
            };
            if b.views[position].rank != 1 {
                return refuse("a chain reads its producer as a flat one-dimensional view");
            }
            b.views.remove(position);
            b.facts.accesses.retain(|(name, _)| *name != producer);
            for read in &mut second_reads {
                if read.unraw() == producer.as_str() {
                    *read = format_ident!("{}", OUT);
                }
            }
            let local = format_ident!("par_for_chain_{}", producer);
            // The local's name belongs to the chain: a binding of that name in either body would be assigned or read in
            // its place, a wrong result and no error (review S4). Refused by name, before the rewrite.
            let body_tokens = |stmts: &[syn::Stmt], tail: &syn::Expr| {
                let mut tokens = TokenStream::new();
                for stmt in stmts {
                    stmt.to_tokens(&mut tokens);
                }
                tail.to_tokens(&mut tokens);
                tokens
            };
            let local_name = local.to_string();
            if let Some(found) = find_name(body_tokens(&first.stmts, &tail_a), &local_name)
                .or_else(|| find_name(body_tokens(&second_stmts, &tail_b), &local_name))
            {
                return Err(batch_form(
                    &found,
                    format!(
                        "`{local}` is the name the fused kernel gives the first result's value in a chain: a mention of \
                         that name in either stage is refused"
                    ),
                ));
            }
            let mut reads = ChainReads {
                producer: producer.clone(),
                axis: axis_b.as_ref().map(|axis| axis.unraw().to_string()),
                local: &local,
                replaced: 0,
                rebound: false,
            };
            for statement in &mut second_stmts {
                reads.visit_stmt_mut(statement);
            }
            reads.visit_expr_mut(&mut tail_b);
            let (replaced, rebound) = (reads.replaced, reads.rebound);
            let mut rest = TokenStream::new();
            for statement in &second_stmts {
                statement.to_tokens(&mut rest);
            }
            tail_b.to_tokens(&mut rest);
            if rebound || mentions_name(rest, &producer) {
                return refuse(
                    "a chain reads its producer only at its own index (`p[i]`), and the second stage binds neither the \
                     producer's name nor its own index again",
                );
            }
            if replaced == 0 {
                return refuse("the second stage of a chain does not read the first one's result");
            }
            chain = Some(ChainLocal {
                name: local,
                zero: link.element.zero(),
                stored: link.stored,
            });
        }
        for view in b.views {
            match a.views.iter().find(|own| own.name == view.name) {
                Some(own) if own.rank != view.rank => {
                    return refuse("a handle has one rank in both stages of a fused kernel");
                }
                Some(_) => {}
                None => a.views.push(view),
            }
        }
        for param in b.params {
            if !a.params.contains(&param) {
                a.params.push(param);
            }
        }
        for scalar in b.scalars {
            if !a.scalars.contains(&scalar) {
                a.scalars.push(scalar);
            }
        }
        for (definition, decoder) in b.enums {
            if !a.enums.iter().any(|(own, _)| own.ident == definition.ident) {
                a.enums.push((definition, decoder));
            }
        }
        for definition in b.structs {
            if !a.structs.iter().any(|own| own.ident == definition.ident) {
                a.structs.push(definition);
            }
        }
        for element in b.struct_elements {
            if !a.struct_elements.iter().any(|own| own.name == element.name) {
                a.struct_elements.push(element);
            }
        }
        for (name, access) in b.facts.accesses {
            match a
                .facts
                .accesses
                .iter_mut()
                .find(|(known, _)| *known == name)
            {
                Some((_, known)) => *known = known.join(access),
                None => a.facts.accesses.push((name, access)),
            }
        }
        a.facts.accesses.sort_by(|left, right| left.0.cmp(&right.0));
        Ok(Self {
            rank: 1,
            extent: first.extent,
            stmts: first.stmts,
            tail: Some(tail_a),
            target: None,
            scatter: Vec::new(),
            atomic: false,
            batch: Some(a),
            deferred: None,
            second: Some(Box::new(Second {
                name: b.name.unwrap_or_default(),
                axis: axis_b,
                stmts: second_stmts,
                tail: tail_b,
                first_reads,
                second_reads,
                chain,
            })),
        })
    }

    /// The statements of the kernel body: the closure's own, then (a free stage) the write of its result at the
    /// invocation's own index. `gid`, `ext`, `width` and `out` are the names the module being built gives the dispatch
    /// id, the extent record, its first extent and the result buffer.
    pub(crate) fn statements(
        &self,
        gid: &syn::Ident,
        ext: &syn::Ident,
        width: &syn::Ident,
        out: &syn::Ident,
        out2: &syn::Ident,
        linear: Option<&TokenStream>,
    ) -> Vec<syn::Stmt> {
        if let (Some(second), Some(tail)) = (&self.second, &self.tail) {
            // A fused kernel: each stage's statements and store in a block of its own, so that neither sees the
            // other's locals. Both are free 1-D stages (checked by `fused`), indexed by the invocation's own id.
            let (mut first_block, mut second_block) = (self.stmts.clone(), Vec::new());
            let mut lead: Vec<syn::Stmt> = Vec::new();
            if let Some(chain) = &second.chain {
                // A chain: the first stage's value goes to a local of the kernel (declared in front of both blocks, at the
                // zero of its element) and from there to the first result, and the second stage reads the local.
                let (local, zero) = (&chain.name, &chain.zero);
                lead.push(syn::parse_quote!(
                    #[allow(unused_assignments)]
                    let mut #local = #zero;
                ));
                first_block.push(syn::parse_quote!(#local = #tail;));
                if chain.stored {
                    first_block.push(syn::parse_quote!(#out[#gid.x] = #local;));
                }
            } else {
                first_block.push(syn::parse_quote!(#out[#gid.x] = #tail;));
            }
            if let Some(axis) = &second.axis {
                if second.chain.is_some() {
                    // The reads of the producer went to the local, so the index may be read no more.
                    second_block.push(syn::parse_quote!(
                        #[allow(unused_variables)]
                        let #axis = #gid.x;
                    ));
                } else {
                    second_block.push(syn::parse_quote!(let #axis = #gid.x;));
                }
            }
            second_block.extend(second.stmts.iter().cloned());
            let second_tail = &second.tail;
            second_block.push(syn::parse_quote!(#out2[#gid.x] = #second_tail;));
            lead.push(syn::parse_quote!({ #(#first_block)* }));
            lead.push(syn::parse_quote!({ #(#second_block)* }));
            return lead;
        }
        if let Some(deferred) = &self.deferred {
            let row = linear.map_or_else(|| quote!(#gid.x), Clone::clone);
            if deferred.sync {
                let (win, val, target) = (
                    format_ident!("{}", WIN),
                    format_ident!("{}", VAL),
                    &deferred.target,
                );
                return vec![syn::parse_quote!({
                    let par_for_w = #win[#gid.x];
                    if par_for_w != 0u32 {
                        #target[#gid.x] = #val[par_for_w - 1u32];
                        #win[#gid.x] = 0u32;
                    }
                })];
            }
            let mut statements = self.stmts.clone();
            let mut stores = DeferredStores {
                target: &deferred.target,
                out,
                row: &row,
            };
            for statement in &mut statements {
                stores.visit_stmt_mut(statement);
            }
            return statements;
        }
        let mut statements = self.stmts.clone();
        if let Some(tail) = &self.tail {
            let index = if let Some(linear) = linear {
                // A counted stage (D278): the row is the linear index over the two-dimensional grid.
                linear.clone()
            } else if self.rank == 1 {
                quote!(#gid.x)
            } else {
                quote!(#gid.y * #ext.#width + #gid.x)
            };
            match self
                .batch
                .as_ref()
                .and_then(|batch| batch.enum_result.as_ref())
            {
                // An enum result is stored as its word: the value is bound with its type (a `match` value needs one).
                Some((_, name)) => {
                    let local = format_ident!("par_for_enum_result");
                    statements.push(syn::parse_quote!(let #local: #name = #tail;));
                    statements.push(syn::parse_quote!(#out[#index] = #local as u32;));
                }
                None => statements.push(syn::parse_quote!(#out[#index] = #tail;)),
            }
        }
        statements
    }

    /// The enums of the stage's parameters and the function that decodes each one's word, then the structs of its
    /// elements, to be declared in the stage's module in front of the record and the kernel.
    pub(crate) fn type_items(&self) -> Vec<syn::Item> {
        let Some(batch) = &self.batch else {
            return Vec::new();
        };
        batch
            .enums
            .iter()
            .flat_map(|(definition, decoder)| {
                [
                    syn::Item::Enum(definition.clone()),
                    syn::Item::Fn(decoder.clone()),
                ]
            })
            .chain(batch.structs.iter().cloned().map(syn::Item::Struct))
            .collect()
    }

    /// The function that decodes the word of the enum parameter `name`, when it is one.
    pub(crate) fn enum_decoder_of(&self, name: &syn::Ident) -> Option<syn::Ident> {
        let (_, definition) = self
            .batch
            .as_ref()?
            .enum_params
            .iter()
            .find(|(param, _)| param == name)?;
        Some(enum_decoder(definition))
    }

    /// The name of the binding that the kernel writes its result to: the result buffer, the in-place target, or (a
    /// scatter stage, which has no result of its own) its first scatter target.
    fn output_name(&self) -> syn::Ident {
        if self
            .deferred
            .as_ref()
            .is_some_and(|deferred| !deferred.sync)
        {
            // A deferred writer's result is its row values.
            return format_ident!("{}", OUT);
        }
        match (&self.target, self.scatter.first()) {
            (Some((name, _)), _) | (None, Some(name)) => name.clone(),
            (None, None) => format_ident!("{}", OUT),
        }
    }

    /// Whether this is a fused chain whose kernel does not store the first result (the hidden clause `elide`): the first
    /// result is still a parameter of the kernel, bound read-write, that the body never touches.
    pub(crate) fn unstored_output(&self) -> bool {
        self.second
            .as_ref()
            .and_then(|second| second.chain.as_ref())
            .is_some_and(|chain| !chain.stored)
    }

    /// Whether `name` is a scatter target of this stage (an atomic target is a plain buffer, not a `ScatterMut`).
    pub(crate) fn is_scatter(&self, name: &syn::Ident) -> bool {
        !self.atomic && self.deferred.is_none() && self.scatter.iter().any(|target| target == name)
    }

    /// The marker a stage with scatter targets puts on its kernel for the CPU twin (the stage's name after the marker's
    /// prefix); `None` for a stage with none (an atomic target has no marks).
    pub(crate) fn scatter_marker(&self) -> Option<String> {
        if self.scatter.is_empty() || self.atomic || self.deferred.is_some() {
            return None;
        }
        let name = self
            .batch
            .as_ref()
            .and_then(|batch| batch.name.as_deref())
            .unwrap_or("");
        Some(format!("{}{name}", crate::expand::SCATTER_STAGE_MARKER))
    }

    /// The text of the carrier attribute that tells the record what the stage does to each buffer it binds (a doc
    /// attribute, which no pass reads, which is no part of the Slang and which the module expansion removes from the
    /// kernel it keeps); `None` for a stage that is not a stage of a batch. `buffers` are the stage's bindings with the
    /// name the kernel gives each: the result buffer is written at the own index, and any other buffer is what the
    /// stage's facts say. An elided chain (m14.pfcm2) keeps this record for its first result: the kernel no longer
    /// writes it, so the record claims a write that does not happen (a conservative superset; the record schema is
    /// unchanged).
    pub(crate) fn reach_marker(&self, buffers: &[(syn::Ident, syn::Ident)]) -> Option<String> {
        let batch = self.batch.as_ref()?;
        let entries: Vec<(String, crate::fusion::Access)> = buffers
            .iter()
            .map(|(binding, kernel)| {
                let access = if binding == OUT || binding == OUT2 {
                    crate::fusion::Access::write(crate::fusion::Reach::Own)
                } else {
                    batch.facts.access_of(&binding.unraw().to_string())
                };
                (kernel.unraw().to_string(), access)
            })
            .collect();
        Some(crate::fusion::reach_marker(&entries))
    }

    fn output<'a>(&self, plan: &'a Plan) -> &'a Binding {
        let name = self.output_name();
        plan.bindings
            .iter()
            .find(|binding| binding.name == name)
            .expect("the plan holds the output binding")
    }

    pub(super) fn output_element(&self, plan: &Plan) -> TokenStream {
        match &self.output(plan).kind {
            Kind::Slice { element, .. } => element.host.clone(),
            _ => unreachable!("the output of a stage is a slice binding"),
        }
    }

    /// What the stage's future resolves to: the values read back, or nothing for an in-place stage.
    fn done(&self, plan: &Plan) -> TokenStream {
        if self.target.is_some() {
            quote!(())
        } else {
            let element = self.output_element(plan);
            quote!(::std::vec::Vec<#element>)
        }
    }

    /// The host function inside the generated module: it uploads the inputs, records the extent, and hands the closure
    /// that builds the kernel's `Call` to `gust::task::submit_and_read`, which makes the output buffer and submits the
    /// dispatch and the read-back through `MapHost::start_read` (one submission on a GPU device). (The one exception:
    /// an empty captured slice on a recycled pool buffer is cleared in its own submission, from generated code,
    /// through `MapArg::bind`.)
    pub(crate) fn host_items(&self, plan: &Plan) -> TokenStream {
        if self.batch.is_some() {
            return self.batch_items(plan);
        }
        let record = format_ident!("{}", "__GustExtent");
        let count = proc_macro2::Literal::usize_unsuffixed(1 + plan.buffers().count());
        let output = self.output_name();
        let output_element = self.output_element(plan);
        let done = self.done(plan);
        let lifetime = quote!('__gust_t);

        // The extents: a free stage takes one value per axis, an in-place stage the length of its target.
        let axes = ["x", "y"];
        let extent_types: Vec<syn::Ident> = (0..self.rank)
            .map(|axis| format_ident!("__GustE{}", axis))
            .collect();
        let extent_names: Vec<syn::Ident> = (0..self.rank)
            .map(|axis| format_ident!("__gust_e{}", axis))
            .collect();
        let (extent_generics, extent_parameters, extent_bounds, conversions) = match &self.extent {
            Extent::Shape(_) => {
                let bounds: Vec<TokenStream> = extent_types
                    .iter()
                    .map(|ty| {
                        quote! {
                            #ty: ::core::convert::TryInto<u32>,
                            <#ty as ::core::convert::TryInto<u32>>::Error:
                                ::core::error::Error + ::core::marker::Send + ::core::marker::Sync + 'static,
                        }
                    })
                    .collect();
                let parameters: Vec<TokenStream> = extent_names
                    .iter()
                    .zip(&extent_types)
                    .map(|(name, ty)| quote!(#name: #ty))
                    .collect();
                let conversions: Vec<TokenStream> = extent_names
                    .iter()
                    .zip(axes)
                    .map(|(name, axis)| {
                        let converted = format_ident!("__gust_{}", axis);
                        quote! {
                            let #converted = ::core::convert::TryInto::<u32>::try_into(#name)
                                .map_err(::gust::map::Error::device)?;
                        }
                    })
                    .collect();
                (extent_types.clone(), parameters, bounds, conversions)
            }
            Extent::Target => {
                let target = &self.output_name();
                let conversion = quote! {
                    let __gust_x = ::core::primitive::u32::try_from(#target.len())
                        .map_err(|_| ::gust::map::Error::TooLong { len: #target.len() })?;
                };
                (Vec::new(), Vec::new(), Vec::new(), vec![conversion])
            }
        };
        let value_x = quote!(__gust_x);
        let value_y = if self.rank == 2 {
            quote!(__gust_y)
        } else {
            quote!(1u32)
        };

        // The user's captures as host parameters, and the resource each kernel parameter is bound to.
        let host_parameters: Vec<TokenStream> = plan
            .bindings
            .iter()
            .filter(|binding| binding.name != format_ident!("{}", OUT))
            .map(|binding| {
                let name = &binding.name;
                match &binding.kind {
                    Kind::Slice { mutable, element } => {
                        let element = &element.host;
                        if *mutable {
                            quote!(#name: &#lifetime mut [#element])
                        } else {
                            quote!(#name: &#lifetime [#element])
                        }
                    }
                    Kind::Scalar(Scalar::U32) => quote!(#name: ::core::primitive::u32),
                    Kind::Scalar(Scalar::I32) => quote!(#name: ::core::primitive::i32),
                    Kind::Scalar(Scalar::F32) => quote!(#name: ::core::primitive::f32),
                    Kind::Scalar(Scalar::Bool) => quote!(#name: ::core::primitive::bool),
                    Kind::Resident { .. } => unreachable!("a stage has no resident capture"),
                }
            })
            .collect();
        let bound: Vec<syn::Ident> = (0..plan.buffers().count())
            .map(|index| format_ident!("__gust_b{}", index))
            .collect();
        // The uploaded captures (every buffer but the output), in the order of the kernel's parameters.
        let inputs: Vec<syn::Ident> = plan
            .buffers()
            .zip(&bound)
            .filter(|((name, ..), _)| **name != output)
            .map(|(_, local)| local.clone())
            .collect();
        let binds = plan
            .buffers()
            .zip(&bound)
            .filter(|((name, ..), _)| **name != output)
            .map(|((name, _, element, _), local)| {
                let element = &element.host;
                quote! {
                    let #local = ::gust::map::MapArg::<#element, __GustD>::bind(&*#name, &*__gust_device)?;
                }
            });
        let resources = plan.buffers().zip(&bound).map(|((name, _, element, _), local)| {
            let element = &element.host;
            if *name == output {
                quote!(::gust::Independent(__gust_out))
            } else {
                // `local` is the reference the call's context gives back: the uploaded capture, borrowed.
                quote! {
                    ::gust::Independent(::gust::map::resource::<#element, __GustD, &[#element]>(#local))
                }
            }
        });
        let scalar_values = plan.scalars().map(|(name, scalar)| {
            if scalar == Scalar::Bool {
                quote!(#name: ::core::primitive::u32::from(#name))
            } else {
                quote!(#name)
            }
        });
        let pads = (0..(4 - (3 + plan.scalars().count()) % 4) % 4).map(|index| {
            let pad = format_ident!("__gust_pad{}", index);
            quote!(#pad: 0u32)
        });

        // The result sink and the length of the output.
        let (sink, empty_sink, length) = match &self.extent {
            Extent::Shape(_) => (
                quote!(::gust::task::Fresh(__gust_len)),
                quote!(::gust::task::Fresh(0)),
                quote! {
                    let __gust_len = ::core::primitive::usize::try_from(
                        u64::from(#value_x) * u64::from(#value_y),
                    )
                    .map_err(|_| ::gust::map::Error::TooLong { len: ::core::primitive::usize::MAX })?;
                },
            ),
            Extent::Target => (
                quote!(::gust::task::InPlace(#output)),
                quote!(::gust::task::InPlace(#output)),
                TokenStream::new(),
            ),
        };
        let zero = if self.rank == 2 {
            quote!(#value_x == 0u32 || #value_y == 0u32)
        } else {
            quote!(#value_x == 0u32)
        };

        quote! {
            /// Upload the captures and start the stage; the read-back is the returned future.
            #[doc(hidden)]
            #[allow(clippy::too_many_arguments)]
            pub fn __gust_task<#lifetime, __GustH, __GustD, #(#extent_generics,)*>(
                __gust_device: __GustH,
                #(#extent_parameters,)*
                #(#host_parameters,)*
            ) -> ::core::result::Result<::gust::task::Pending<#lifetime, #done>, ::gust::map::Error>
            where
                __GustH: ::core::ops::Deref<Target = __GustD> + #lifetime,
                __GustD: ::gust::map::MapHost
                    + __GustPfHost
                    + ::gust::task::TaskDevice<run, #count>
                    + #lifetime,
                <__GustD as ::gust::map::MapHost>::Buffer<#output_element>: #lifetime,
                #(#extent_bounds)*
            {
                #(#conversions)*
                if #zero {
                    return ::core::result::Result::Ok(
                        ::gust::task::nothing_to_run::<#output_element, _>(#empty_sink),
                    );
                }
                #length
                let __gust_extent = ::gust::Extent::new(#value_x, #value_y, 1u32);
                #[cfg(not(target_arch = "wasm32"))]
                __gust_check_cap::<__GustD>(__gust_extent)?;
                let __gust_record = #record {
                    __gust_ex: #value_x,
                    __gust_ey: #value_y,
                    __gust_ez: 1u32,
                    #(#scalar_values,)*
                    #(#pads,)*
                };
                let __gust_uniform = <__GustD as __GustPfHost>::__gust_uniform(&*__gust_device, __gust_record)?;
                #(#binds)*
                ::gust::task::submit_and_read(
                    __gust_device,
                    #sink,
                    (__gust_uniform, (#(#inputs,)*)),
                    |__gust_context, __gust_out: &<__GustD as ::gust::map::MapHost>::Buffer<#output_element>| {
                        let (__gust_uniform, (#(#inputs,)*)) = __gust_context;
                        run::call_extent(__gust_extent, __gust_uniform, #(#resources,)*)
                    },
                )
            }
        }
    }

    /// The value of the call: the arguments are taken at the call (a slice is borrowed, a scalar copied, the in-place
    /// target reborrowed), and the task that holds them calls the host function when it is submitted.
    pub(crate) fn value(&self, plan: &Plan, module: &syn::Ident) -> TokenStream {
        if self.batch.is_some() {
            return self.batch_value(module);
        }
        let mut lets = TokenStream::new();
        let mut shape_arguments = Vec::new();
        if let Extent::Shape(shape) = &self.extent {
            if self.rank == 2 {
                lets.extend(quote!(let (__gust_s0, __gust_s1) = #shape;));
                shape_arguments.push(quote!(__gust_s0));
                shape_arguments.push(quote!(__gust_s1));
            } else {
                lets.extend(quote!(let __gust_s0 = #shape;));
                shape_arguments.push(quote!(__gust_s0));
            }
        }
        let mut arguments = Vec::new();
        for (index, binding) in plan
            .bindings
            .iter()
            .filter(|binding| binding.name != format_ident!("{}", OUT))
            .enumerate()
        {
            let name = &binding.name;
            let local = format_ident!("__gust_a{}", index);
            match &binding.kind {
                Kind::Slice { mutable: false, .. } => lets.extend(quote!(let #local = &#name[..];)),
                Kind::Slice { mutable: true, .. } => {
                    let (_, place) = self.target.as_ref().expect("a mutable slice is the target");
                    lets.extend(quote!(let #local = &mut (#place)[..];));
                }
                Kind::Scalar(_) => lets.extend(quote!(let #local = #name;)),
                Kind::Resident { .. } => unreachable!("a stage has no resident capture"),
            }
            arguments.push(local);
        }
        let (device_let, device) = match &plan.options.on {
            Some(device) => (quote!(let __gust_given = #device;), quote!(__gust_given)),
            None if plan.is_cpu() => (
                TokenStream::new(),
                quote!(::std::sync::Arc::new(::gust::cpu::CpuDevice::new())),
            ),
            None => (
                TokenStream::new(),
                quote!(::gust_wgpu::default_device().map_err(::gust::map::Error::device)?),
            ),
        };
        quote! {
            {
                #device_let
                #lets
                ::gust::task::Task::new(move || {
                    #module::__gust_task(#device, #(#shape_arguments,)* #(#arguments),*)
                })
            }
        }
    }
}
