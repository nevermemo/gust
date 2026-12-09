//! `gust::gpu_batch!` (plan m14.s2, slice s2a2): a sealed batch of stages, written as one block.
//!
//! ```text
//! let (mut batch, h) = gust::gpu_batch!("exposure", on(&device); in_flight(1); |b| {
//!     let size = b.param::<(u32, u32)>((16, 8));
//!     let pixels = b.input::<Vec4>(&size);
//!     let gain = b.param::<f32>(1.0);
//!     let lum = gust::gpu_task!(&size, |x, y| -> f32 { pixels[(x, y)].x * gain.get() });
//!     Handles { size, pixels, gain, lum }
//! })?;
//! ```
//!
//! The macro reads the block as written: every `let` of `b.input::<T>(..)`, `b.param::<T>(..)` or `gpu_task!(.., |..|
//! -> T { .. })` gives a name its type (a stage's type is its closure's `-> T`, an in-place stage's the target's). It
//! rewrites each inner `gpu_task!` to a stage of the batch: the hidden clause `batch(<builder>, "<name>");` and a
//! capture list with the handles and parameters its body uses, each with the type the block gave it, so the list holds
//! only what the block does not declare. The body is lowered by [`crate::task`] (a 2-D index `h[(x, y)]` over the
//! handle's width, `p.get()` as the scalar); this file does the reading of the block.
//!
//! The diagnostics are GUST-E1005 (a form the macro cannot track or this release does not have: `in_flight` outside 1 to 4,
//! a stage inside a closure or a function, a host slice, a name of a type it cannot see) and GUST-E1006 (a body shape a
//! batch stage does not take), the latter raised by [`crate::task`].

use std::collections::{HashMap, HashSet};

use proc_macro2::{Span, TokenStream, TokenTree};
use quote::{ToTokens as _, quote, quote_spanned};
use syn::{
    Token,
    ext::IdentExt as _,
    parse::{Parse, ParseStream},
    spanned::Spanned as _,
    visit::Visit,
    visit_mut::VisitMut,
};

use crate::{
    batch_ops,
    diagnostics::{self, Code},
    expand::Environment,
    fusion::{self, Access, Extent, Form, Reach},
    par_for::RawBinding,
    task::{batch_form, is_view_type, type_argument},
};

/// The macro input as written.
struct Input {
    name: syn::LitStr,
    device: Option<syn::Expr>,
    krate: Option<syn::Path>,
    in_flight: u32,
    /// `fuse(on);` groups sibling stage pairs into fused kernels; `fuse(auto);` groups them too, but a frame runs the
    /// fused kernel only at or above the device's row bound; `fuse(off);` (the default, written out) and no option both
    /// run the block's stages as written. `None` when the block says nothing.
    fuse: Option<Fuse>,
    builder: syn::Ident,
    stmts: Vec<syn::Stmt>,
}

/// The most frames in flight a batch takes: `in_flight(4)`.
const MAX_IN_FLIGHT: u32 = 4;

impl Parse for Input {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let name: syn::LitStr = input.parse()?;
        input.parse::<Token![,]>()?;
        let (mut device, mut krate, mut in_flight) = (None, None, None);
        let mut fuse = None;
        while let Some((keyword, _)) = input.cursor().ident() {
            if !input.peek2(syn::token::Paren) {
                break;
            }
            match keyword.to_string().as_str() {
                "on" => {
                    input.call(syn::Ident::parse_any)?;
                    let content;
                    syn::parenthesized!(content in input);
                    if device.is_some() {
                        return Err(batch_form(&keyword, "`on(..)` given twice"));
                    }
                    device = Some(content.parse::<syn::Expr>()?);
                    input.parse::<Token![;]>()?;
                }
                "in_flight" => {
                    input.call(syn::Ident::parse_any)?;
                    let content;
                    syn::parenthesized!(content in input);
                    let count = content.parse::<syn::LitInt>().map_err(|_| {
                        batch_form(&keyword, "`in_flight(..)` takes a number: `in_flight(1)`")
                    })?;
                    input.parse::<Token![;]>()?;
                    if in_flight.is_some() {
                        return Err(batch_form(&keyword, "`in_flight(..)` given twice"));
                    }
                    match count.base10_parse::<u32>() {
                        Ok(count) if (1..=MAX_IN_FLIGHT).contains(&count) => {
                            in_flight = Some(count);
                        }
                        _ => {
                            return Err(batch_form(
                                &count,
                                format!(
                                    "`in_flight(..)` is from 1 to {MAX_IN_FLIGHT} frames: `in_flight(2)` keeps \
                                     two in flight"
                                ),
                            ));
                        }
                    }
                }
                "fuse" => {
                    input.call(syn::Ident::parse_any)?;
                    let content;
                    syn::parenthesized!(content in input);
                    let word = content
                        .parse::<syn::Ident>()
                        .ok()
                        .filter(|_| content.is_empty())
                        .map(|word| word.to_string());
                    let chosen = match word.as_deref() {
                        Some("on") => Fuse::On,
                        Some("off") => Fuse::Off,
                        Some("auto") => Fuse::Auto,
                        _ => {
                            return Err(batch_form(
                                &keyword,
                                "`fuse(..)` takes `on`, `off` or `auto`: `fuse(on);` groups sibling stage pairs into \
                                 fused kernels, `fuse(auto);` groups them in frames with enough rows, `fuse(off);` (the \
                                 default) runs every stage of the block as written",
                            ));
                        }
                    };
                    input.parse::<Token![;]>()?;
                    if let Some(first) = fuse {
                        let (now, before) = (fuse_word(chosen), fuse_word(first));
                        let message = if first == chosen {
                            format!("`fuse({now})` given twice: a block says it once")
                        } else {
                            format!(
                                "`fuse({before})` and `fuse({now})` in one block: a block takes one `fuse(..)` \
                                 option; keep the one you mean"
                            )
                        };
                        return Err(batch_form(&keyword, message));
                    }
                    fuse = Some(chosen);
                }
                "crate" => {
                    input.call(syn::Ident::parse_any)?;
                    let content;
                    syn::parenthesized!(content in input);
                    krate = Some(content.parse::<syn::Path>()?);
                    input.parse::<Token![;]>()?;
                }
                _ => break,
            }
        }
        let closure = match input.parse::<syn::Expr>()? {
            syn::Expr::Closure(closure) => closure,
            other => {
                return Err(batch_form(
                    other,
                    "the last part of a `gpu_batch!` is its build block: `|b| { .. }`",
                ));
            }
        };
        let _ = input.parse::<Option<Token![,]>>()?;
        if !input.is_empty() {
            return Err(batch_form(
                input.cursor().token_stream(),
                "`gpu_batch!` ends with its build block",
            ));
        }
        if closure.inputs.len() != 1 {
            return Err(batch_form(
                &closure.inputs,
                "the build block takes the builder: `|b| { .. }`",
            ));
        }
        let builder = match &closure.inputs[0] {
            syn::Pat::Ident(ident) if ident.subpat.is_none() => ident.ident.clone(),
            syn::Pat::Type(typed) => match &*typed.pat {
                syn::Pat::Ident(ident) if ident.subpat.is_none() => ident.ident.clone(),
                other => {
                    return Err(batch_form(
                        other,
                        "the builder is a plain name: `|b| { .. }`",
                    ));
                }
            },
            other => {
                return Err(batch_form(
                    other,
                    "the builder is a plain name: `|b| { .. }`",
                ));
            }
        };
        let stmts = match *closure.body {
            syn::Expr::Block(block) if block.attrs.is_empty() && block.label.is_none() => {
                block.block.stmts
            }
            other => vec![syn::Stmt::Expr(other, None)],
        };
        Ok(Self {
            name,
            device,
            krate,
            in_flight: in_flight.unwrap_or(1),
            fuse,
            builder,
            stmts,
        })
    }
}

/// A `fuse(..)` option.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Fuse {
    On,
    Off,
    /// A pair is one fused kernel in a frame with at least the device's bound of rows (`BatchDevice::fuse_bound`).
    Auto,
}

/// The word of a `fuse(..)` option, for the error that names both.
fn fuse_word(fuse: Fuse) -> &'static str {
    match fuse {
        Fuse::On => "on",
        Fuse::Off => "off",
        Fuse::Auto => "auto",
    }
}

/// What a name of the block is, as far as the macro can tell.
enum Kind {
    /// A buffer handle with this element type (`input`, or a stage's result).
    Handle(syn::Type),
    /// A parameter with this type.
    Param(syn::Type),
    /// Anything else.
    Opaque,
}

/// What a `let` of the block is initialised with, as far as the rewrite is concerned.
enum Init {
    Task,
    Builder,
    /// A library op: `gust::sum(&s)` and the others of [`batch_ops`].
    Op(batch_ops::Op),
    Other,
    None,
}

/// The inner `gpu_task!` as written.
struct StageInput {
    /// The keyword options, as written (each with its `;`).
    options: TokenStream,
    krate: bool,
    /// The `count(n);` clause's handle (D278).
    count: Option<syn::Ident>,
    shape: syn::Expr,
    /// The `scatter(&mut a, &mut b)` part (slice s2sc), as written.
    scatter: Option<(syn::Ident, Vec<syn::Expr>)>,
    list: Vec<RawBinding>,
    closure: syn::ExprClosure,
}

impl Parse for StageInput {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let mut options = TokenStream::new();
        let mut krate = false;
        let mut count = None;
        while let Some((keyword, _)) = input.cursor().ident() {
            let text = keyword.to_string();
            if text == "debug"
                && input.peek2(Token![=])
                && !input.peek2(Token![==])
                && !input.peek2(Token![=>])
            {
                // `debug = "off";` (m15.dbg1a, D240; provisional, D344): forwarded as written so that
                // `par_for::parse_options` validates it (GUST-E0764). `debug` then `=` is no shape (`debug == x` and
                // `debug => x` are not this clause).
                let ident: syn::Ident = input.parse()?;
                let equals: Token![=] = input.parse()?;
                let value: proc_macro2::TokenTree = input.parse()?;
                let semicolon: Token![;] = input.parse().map_err(|_| {
                    diagnostics::error(
                        Code::DebugOffForm,
                        &ident,
                        "the only form of the `debug` clause is `debug = \"off\";`",
                    )
                })?;
                options.extend(quote!(#ident #equals #value #semicolon));
                continue;
            }
            if !input.peek2(syn::token::Paren) {
                break;
            }
            if !matches!(
                text.as_str(),
                "workgroup_size" | "on" | "crate" | "descriptor" | "count"
            ) {
                break;
            }
            let ident = input.call(syn::Ident::parse_any)?;
            let group: proc_macro2::Group = input.parse()?;
            let semicolon: Token![;] = input.parse()?;
            krate |= text == "crate";
            if text == "count" {
                count = diagnostics::parse2::<syn::Ident>(Code::BatchCount, group.stream()).ok();
            }
            options.extend(quote!(#ident #group #semicolon));
        }
        let shape: syn::Expr = input.parse()?;
        input.parse::<Token![,]>()?;
        let scatter = crate::task::parse_scatter(input)?;
        let mut list = Vec::new();
        if input.peek(syn::token::Bracket) {
            let content;
            syn::bracketed!(content in input);
            list = content
                .parse_terminated(RawBinding::parse, Token![,])?
                .into_iter()
                .collect();
            input.parse::<Token![,]>()?;
        }
        let closure = match input.parse::<syn::Expr>()? {
            syn::Expr::Closure(closure) => closure,
            other => {
                return Err(diagnostics::error(
                    Code::TaskForm,
                    other,
                    "the last part of a `gpu_task!` is its closure: `|i| -> T { .. }`, `|x, y| -> T { .. }`, or \
                     `|i| { .. }` for an in-place stage",
                ));
            }
        };
        let _ = input.parse::<Option<Token![,]>>()?;
        if !input.is_empty() {
            return Err(diagnostics::error(
                Code::TaskForm,
                input.cursor().token_stream(),
                "`gpu_task!` ends with its closure",
            ));
        }
        Ok(Self {
            options,
            krate,
            count,
            shape,
            scatter,
            list,
            closure,
        })
    }
}

/// The names a body mentions as a plain path (a handle, a parameter, a scalar, a closure parameter).
#[derive(Default)]
struct Used {
    names: Vec<syn::Ident>,
}

impl<'ast> Visit<'ast> for Used {
    fn visit_expr_path(&mut self, path: &'ast syn::ExprPath) {
        if path.qself.is_none()
            && let Some(ident) = path.path.get_ident()
            && !self.names.contains(ident)
        {
            self.names.push(ident.clone());
        }
        syn::visit::visit_expr_path(self, path);
    }

    /// The arguments of a `gpu_assert!` or a `gpu_log!` name handles and parameters as any expression of the body does
    /// (m15.dbg1s): a handle named only there is still a capture of the stage.
    fn visit_macro(&mut self, mac: &'ast syn::Macro) {
        if !crate::slang::debug::visit_call_arguments(self, mac) {
            syn::visit::visit_macro(self, mac);
        }
    }
}

fn names_in(expression: &syn::Expr) -> Vec<syn::Ident> {
    let mut used = Used::default();
    used.visit_expr(expression);
    used.names
}

/// The block's `let`s and the stages, rewritten in order.
struct Rewriter {
    builder: syn::Ident,
    krate: Option<syn::Path>,
    /// Every `let` of the block so far; a later one of the same name hides an earlier.
    tracked: Vec<(syn::Ident, Kind)>,
    /// The `async` blocks and loops the walk is inside: what they hold is not recorded once per batch.
    unrecorded: Vec<&'static str>,
    /// Closures and functions the walk is inside.
    depth: usize,
    /// The path of the first library op of the block, where a missing `gust-algo` dependency is reported.
    first_op: Option<syn::Path>,
    /// The hidden clause that gives each stage the enums the block's parameters name (empty when there are none).
    enums: TokenStream,
    /// The enums and structs the derives handed over, to check the ones used as elements.
    defs: Vec<syn::Item>,
    /// The stages and the library ops met so far, in source order, as the fusion analysis reads them.
    summaries: Vec<fusion::Stage>,
    /// The names of `tracked` whose buffer is another name's (an in-place stage's result, a `retype`d view): the index
    /// of the name, and the index of the `let` that made the buffer.
    aliases: HashMap<usize, usize>,
    /// Handles made from a name the analysis could not resolve (a view or an in-place result of a name the block
    /// mutates, or of a name that is no handle): their buffer is unknown, so a stage that captures one is unread.
    no_buffer: HashSet<usize>,
    /// The buffers declared with `b.deferred`, by the index of the `let` that made them: only a `deferred(..)` writer
    /// stores into one.
    deferred_buffers: HashSet<usize>,
    /// The extent of each buffer, by the index of the `let` that made it; a buffer with none has an unknown extent.
    extents: HashMap<usize, Extent>,
    /// The names of `tracked` that are plain copies of a handle (`let alias = a;`): the index of the name and the index
    /// of the `let` that made the buffer. They stay opaque to the macro but a stage that captures one reaches the buffer.
    copies: HashMap<usize, usize>,
    /// The names the block mutates (`let mut`, an assignment, a compound assignment or a `&mut` borrow, found once before
    /// the walk): a shape spelled by one is an unknown extent, since two stages that name it may see two values.
    mutated: HashSet<String>,
    /// The receivers of `retype` calls: `retype` takes the `Copy` handle by value and mutates nothing, so a receiver
    /// that is a handle at the point of use (the Rewriter's own `Kind::Handle`) is not mutated; any other may be anything.
    retyped: HashSet<String>,
    /// The `if`, `match` and plain blocks the walk is inside: a stage in one may not run, or may run in another order,
    /// so it is a stage the analysis could not read.
    branch: usize,
    /// The index of the statement of the build block the walk is in, while it is in one (not in the block's value).
    top: Option<usize>,
    /// The stages written straight in a statement of the build block, by the index of the statement.
    sites: HashMap<usize, Site>,
    /// Each stage's rewritten tokens, the facts read for it and its form, for the parity test.
    #[cfg(test)]
    stage_log: Vec<(TokenStream, fusion::Facts, Form)>,
    error: Option<syn::Error>,
}

/// A stage the walk met directly in a statement of the build block (outside any `if`, `match`, block, loop or closure),
/// as the grouping of fused pairs needs it.
struct Site {
    /// The stage's position in `Rewriter::summaries`.
    summary: usize,
    /// The stage as a `gpu_task!` takes it after the hidden clauses: its options, shape, capture list and closure. A fused
    /// pair is the clause that names both stages and then these tokens, one after the other.
    body: TokenStream,
}

/// The names a block mutates, found once before the walk (conservative: every `let mut`, every name in the left side of
/// an assignment or compound assignment, every name under a `&mut`).
#[derive(Default)]
struct Mutations {
    names: HashSet<String>,
    /// The receivers of `retype` calls, which count as mutated unless the Rewriter knows them as handles.
    retyped: HashSet<String>,
}

impl Mutations {
    fn paths_of(&mut self, expression: &syn::Expr) {
        struct Paths<'a>(&'a mut HashSet<String>);
        impl<'ast> Visit<'ast> for Paths<'_> {
            fn visit_expr_path(&mut self, path: &'ast syn::ExprPath) {
                if let Some(ident) = path.path.get_ident() {
                    self.0.insert(ident.unraw().to_string());
                }
            }
        }
        Paths(&mut self.names).visit_expr(expression);
    }
}

impl<'ast> Visit<'ast> for Mutations {
    fn visit_pat_ident(&mut self, pat: &'ast syn::PatIdent) {
        if pat.mutability.is_some() {
            self.names.insert(pat.ident.unraw().to_string());
        }
        syn::visit::visit_pat_ident(self, pat);
    }

    fn visit_expr_assign(&mut self, assign: &'ast syn::ExprAssign) {
        self.paths_of(&assign.left);
        syn::visit::visit_expr_assign(self, assign);
    }

    fn visit_expr_binary(&mut self, binary: &'ast syn::ExprBinary) {
        if matches!(
            binary.op,
            syn::BinOp::AddAssign(_)
                | syn::BinOp::SubAssign(_)
                | syn::BinOp::MulAssign(_)
                | syn::BinOp::DivAssign(_)
                | syn::BinOp::RemAssign(_)
                | syn::BinOp::BitXorAssign(_)
                | syn::BinOp::BitAndAssign(_)
                | syn::BinOp::BitOrAssign(_)
                | syn::BinOp::ShlAssign(_)
                | syn::BinOp::ShrAssign(_)
        ) {
            self.paths_of(&binary.left);
        }
        syn::visit::visit_expr_binary(self, binary);
    }

    fn visit_expr_reference(&mut self, reference: &'ast syn::ExprReference) {
        if reference.mutability.is_some() {
            self.paths_of(&reference.expr);
        }
        syn::visit::visit_expr_reference(self, reference);
    }

    /// A method call may take `&mut self` through an auto-borrow (`n.add_assign(1)`), so its receiver counts as mutated.
    fn visit_expr_method_call(&mut self, call: &'ast syn::ExprMethodCall) {
        // `retype` takes the `Copy` handle by value and mutates nothing: its receiver stays resolvable, so the views of
        // one buffer stay one buffer.
        if call.method == "retype" {
            if let syn::Expr::Path(path) = &*call.receiver
                && let Some(ident) = path.path.get_ident()
            {
                self.retyped.insert(ident.unraw().to_string());
            } else {
                self.paths_of(&call.receiver);
            }
        } else {
            self.paths_of(&call.receiver);
        }
        syn::visit::visit_expr_method_call(self, call);
    }

    /// A macro other than a stage may mutate any name in its tokens (`std::mem::swap` through a helper macro, say).
    fn visit_macro(&mut self, mac: &'ast syn::Macro) {
        if is_task(&mac.path) {
            syn::visit::visit_macro(self, mac);
            return;
        }
        fn idents(stream: proc_macro2::TokenStream, names: &mut HashSet<String>) {
            for tree in stream {
                match tree {
                    proc_macro2::TokenTree::Ident(ident) => {
                        names.insert(ident.unraw().to_string());
                    }
                    proc_macro2::TokenTree::Group(group) => idents(group.stream(), names),
                    _ => {}
                }
            }
        }
        idents(mac.tokens.clone(), &mut self.names);
    }
}

/// What the last [`expand`] of this thread read from its block: the tests' view of the rewriter.
#[cfg(test)]
pub(crate) struct BatchRead {
    /// The stages as the analysis saw them.
    pub(crate) summaries: Vec<fusion::Stage>,
    /// The rewritten tokens of each stage, and the facts and the form the batch side read for it (the form before a
    /// stage the block does not track is made [`Form::Unknown`]).
    pub(crate) stages: Vec<(TokenStream, fusion::Facts, Form)>,
    /// What the grouping did with each pair it offered to a fused kernel.
    pub(crate) decisions: Vec<fusion::Decision>,
    /// The expansion of the block: what the macro returns.
    pub(crate) expansion: TokenStream,
}

#[cfg(test)]
thread_local! {
    /// Set by [`expand`] when the block was rewritten without an error.
    pub(crate) static LAST_READ: std::cell::RefCell<Option<BatchRead>> = const { std::cell::RefCell::new(None) };
}

/// Lower one `gpu_batch!` body (with `enums` as the definitions the callback chain would hand over) and give back what
/// the rewriter read, or the error.
#[cfg(test)]
pub(crate) fn read_batch(input: TokenStream, enums: Vec<syn::Item>) -> Result<BatchRead, String> {
    LAST_READ.with(|slot| slot.borrow_mut().take());
    let (mut krate, mut device) = (None, None);
    let expansion = expand(
        input,
        &enums,
        &mut krate,
        &mut device,
        &Environment::default(),
        0,
    )
    .map_err(|error| error.to_string())?;
    let mut read = LAST_READ
        .with(|slot| slot.borrow_mut().take())
        .ok_or_else(|| "the block was not read".to_owned())?;
    read.expansion = expansion;
    Ok(read)
}

/// The handle a `&handle` operand names.
fn handle_operand(operand: &syn::Expr) -> Option<&syn::Ident> {
    let syn::Expr::Reference(reference) = operand else {
        return None;
    };
    let syn::Expr::Path(path) = &*reference.expr else {
        return None;
    };
    path.path.get_ident()
}

/// The tokens of a stage's `workgroup_size(..)` option without whitespace; `None` when it has none.
fn workgroup_of(options: &TokenStream) -> Option<String> {
    let mut tokens = options.clone().into_iter().peekable();
    while let Some(token) = tokens.next() {
        if matches!(&token, TokenTree::Ident(ident) if ident == "workgroup_size")
            && let Some(TokenTree::Group(group)) = tokens.peek()
        {
            return Some(group.stream().to_string().replace(' ', ""));
        }
    }
    None
}

fn is_task(path: &syn::Path) -> bool {
    path.segments
        .last()
        .is_some_and(|segment| segment.ident == "gpu_task")
}

fn simple_name(pat: &syn::Pat) -> Option<(syn::Ident, Option<syn::Type>)> {
    match pat {
        syn::Pat::Ident(ident) if ident.subpat.is_none() => Some((ident.ident.clone(), None)),
        syn::Pat::Type(typed) => {
            let (ident, _) = simple_name(&typed.pat)?;
            Some((ident, Some((*typed.ty).clone())))
        }
        _ => None,
    }
}

impl Rewriter {
    fn fail(&mut self, error: syn::Error) {
        match &mut self.error {
            Some(first) => first.combine(error),
            None => self.error = Some(error),
        }
    }

    fn lookup(&self, name: &syn::Ident) -> Option<&Kind> {
        self.tracked
            .iter()
            .rev()
            .find(|(tracked, _)| tracked == name)
            .map(|(_, kind)| kind)
    }

    /// The enum or struct, among those the derives handed over, that `ty` names as an element.
    fn element_def(&self, ty: &syn::Type) -> Option<&syn::Item> {
        let syn::Type::Path(path) = ty else {
            return None;
        };
        let last = path.path.segments.last().filter(|_| path.qself.is_none())?;
        self.defs.iter().find(|definition| {
            last.arguments.is_none() && item_ident(definition) == Some(&last.ident)
        })
    }

    /// The enum, among those the derives handed over, that `ty` names as an element.
    fn element_enum(&self, ty: &syn::Type) -> Option<&syn::ItemEnum> {
        match self.element_def(ty)? {
            syn::Item::Enum(definition) => Some(definition),
            _ => None,
        }
    }

    /// The struct, among those the derives handed over, that `ty` names as an element.
    fn element_struct(&self, ty: &syn::Type) -> Option<&syn::ItemStruct> {
        match self.element_def(ty)? {
            syn::Item::Struct(definition) => Some(definition),
            _ => None,
        }
    }

    /// An enum used as an element needs a variant whose word is 0 (GUST-E1012): its buffer starts as zeros.
    fn check_element(&mut self, ty: &syn::Type) {
        if let Some(definition) = self.element_enum(ty).cloned()
            && let Err(error) = crate::task::require_zero_word(ty, &definition)
        {
            self.fail(error);
        }
    }

    /// The element type of a `&handle` operand the block declares.
    fn operand_element(&self, operand: &syn::Expr) -> Option<syn::Type> {
        match self.lookup(handle_operand(operand)?) {
            Some(Kind::Handle(element)) => Some(element.clone()),
            _ => None,
        }
    }

    /// Whether the block may mutate `name`: it is in the set found before the walk, or it is the receiver of a `retype`
    /// and no handle of the block as the walk now stands.
    fn is_mutated(&self, name: &str) -> bool {
        self.mutated.contains(name)
            || (self.retyped.contains(name)
                && !self
                    .tracked
                    .iter()
                    .rev()
                    .find(|(tracked, _)| tracked.unraw() == name)
                    .is_some_and(|(_, kind)| matches!(kind, Kind::Handle(_))))
    }

    /// The index of the `let` that made the buffer the handle `name` is now (a name that is no handle has none). The
    /// buffer of an alias is the one it views, so two names of one buffer are one buffer to the analysis.
    fn buffer_named(&self, name: &str) -> Option<usize> {
        // A name the block reassigns, borrows mutably or passes to something that may mutate it (a `let mut`, an
        // assignment, a `&mut`, a method receiver, a macro's tokens) may be another buffer at the stage: no identity.
        if self.is_mutated(name) {
            return None;
        }
        let at = self
            .tracked
            .iter()
            .rposition(|(tracked, _)| tracked.unraw() == name)?;
        if self.no_buffer.contains(&at) {
            return None;
        }
        match self.tracked[at].1 {
            Kind::Handle(_) => Some(self.aliases.get(&at).copied().unwrap_or(at)),
            // A plain copy of a handle (`let alias = a;`) is the handle's buffer.
            _ => self.copies.get(&at).copied(),
        }
    }

    /// The identity of a plain name in a stage's shape: the buffer or parameter the block declares by it, or, for a name
    /// the block does not declare (a variable of the code around it, a constant), the name itself, since nothing in the
    /// block rebinds it. A name the block mutates (a `let mut`, an assignment, a `&mut` borrow) has none: two stages
    /// that spell it may see two values.
    fn extent_identity(&self, name: &syn::Ident) -> Option<String> {
        if self.is_mutated(&name.unraw().to_string()) {
            return None;
        }
        Some(
            match self
                .tracked
                .iter()
                .rposition(|(tracked, _)| tracked.unraw() == name.unraw())
            {
                Some(at) => format!("let:{}", self.aliases.get(&at).copied().unwrap_or(at)),
                None => format!("name:{}", name.unraw()),
            },
        )
    }

    /// Runs `walk` inside a scope that may not run, or may run apart from the code around it (an `if`, a `match`, a
    /// block): a stage in it is one the analysis could not read, and the names it declares leave the block when it
    /// ends. Their entries stay in `tracked`, under a name nothing can write, so that no later `let` takes an index
    /// they used (the identity of a buffer is the index of its `let`).
    fn scoped(&mut self, walk: impl FnOnce(&mut Self)) {
        let before = self.tracked.len();
        self.branch += 1;
        walk(self);
        self.branch -= 1;
        for entry in &mut self.tracked[before..] {
            entry.0 = syn::Ident::new("__gust_out_of_scope", Span::call_site());
        }
    }

    /// The extent a shape expression spells in this block.
    fn extent_of_shape(&self, shape: &syn::Expr) -> Extent {
        fusion::extent_of(shape, &|name| self.extent_identity(name))
    }

    /// The library op as a stage of the analysis: it reads its operand and writes its outputs at places it computes, so
    /// it is never a member and still takes part in the hazards. An operand the block does not declare makes it a stage
    /// the macro could not read.
    fn op_summary(
        &self,
        call: &syn::ExprCall,
        names: &[syn::Ident],
        first_output: usize,
    ) -> fusion::Stage {
        let label = names
            .first()
            .map_or_else(String::new, |name| name.unraw().to_string());
        let operand = call
            .args
            .first()
            .and_then(handle_operand)
            .and_then(|name| Some((name, self.buffer_named(&name.unraw().to_string())?)));
        let mut stage = match operand {
            Some(_) => fusion::Stage::new(label, Form::Op, 0, Extent::Unknown, None),
            None => fusion::Stage::new(label, Form::Unknown, 0, Extent::Unknown, None),
        };
        if let Some((name, buffer)) = operand {
            stage.touch(buffer, &name.unraw().to_string(), Access::read(Reach::Any));
        }
        for (offset, name) in names.iter().enumerate() {
            stage.touch(
                first_output + offset,
                &name.unraw().to_string(),
                Access::write(Reach::Any),
            );
        }
        stage
    }

    /// Lower the library op that is the init of `local`: the init becomes the builder call, and the names its
    /// pattern binds are handles with the op's element type. `None` when the op could not be read (the error is
    /// recorded).
    fn op(
        &mut self,
        op: batch_ops::Op,
        local: &mut syn::Local,
        annotation: Option<&syn::Type>,
    ) -> Option<Vec<(syn::Ident, Kind)>> {
        let init = local.init.as_ref()?;
        let syn::Expr::Call(call) = &*init.expr else {
            unreachable!("the init is a call")
        };
        self.first_op.get_or_insert_with(|| match &*call.func {
            syn::Expr::Path(path) => path.path.clone(),
            _ => unreachable!("an op is called through a path"),
        });
        let misplaced = if self.depth > 0 {
            Some("a closure or a function")
        } else {
            self.unrecorded.last().copied()
        };
        let error = if let Some(place) = misplaced {
            Some(batch_ops::misplaced(call, op, place))
        } else if init.diverge.is_some() {
            Some(batch_ops::not_a_let(call, op))
        } else {
            None
        };
        if let Some(error) = error {
            self.fail(error);
            return None;
        }
        let operand = call
            .args
            .first()
            .and_then(|operand| self.operand_element(operand));
        if let Some(definition) = operand.as_ref().and_then(|ty| self.element_struct(ty)) {
            let message = if op == batch_ops::Op::Compact {
                format!(
                    "the operand of `compact` is a buffer of `u32` flags, and this handle holds the struct `{}`: build \
                     the flags in a stage (`let flags = gpu_task!(CAP, |i| -> u32 {{ let v: u32 = if rows[i].life > \
                     0.0 {{ 1u32 }} else {{ 0u32 }}; v }});`), compact them, and gather the rows in a counted stage \
                     (`gpu_task!(count(n); CAP, |i| -> Row {{ rows[idx[i]] }})`)",
                    definition.ident.unraw()
                )
            } else {
                format!(
                    "the operand of a library op is a number buffer, and this handle holds the struct `{}`: an op over \
                     rows is not in this release; read the field you want in a stage (`rows[i].field`) and run the op \
                     over that buffer",
                    definition.ident.unraw()
                )
            };
            let error = diagnostics::error(Code::BatchStructOperand, &call.args[0], message);
            self.fail(error);
            return None;
        }
        if let Some(definition) = operand.as_ref().and_then(|ty| self.element_enum(ty)) {
            let error = diagnostics::error(
                Code::BatchOpForm,
                &call.args[0],
                format!(
                    "the operand of a library op is a number buffer, and this handle holds the enum `{}`: an op has no \
                     enum operand (a `min`, a `sum`, a `scan` or a `compact` of enum words has no meaning); read the \
                     enum elements in a stage",
                    definition.ident.unraw()
                ),
            );
            self.fail(error);
            return None;
        }
        let lowered = match batch_ops::lower(op, call, &local.pat, &self.builder) {
            Ok(lowered) => lowered,
            Err(error) => {
                self.fail(error);
                return None;
            }
        };
        let summary = self.op_summary(call, &lowered.names, self.tracked.len());
        self.summaries.push(summary);
        let declared = annotation
            .and_then(|ty| type_argument(ty, "Stage"))
            .cloned();
        let element = op.element(declared.or(operand));
        *local.init.as_mut()?.expr = lowered.init;
        Some(
            lowered
                .names
                .into_iter()
                .map(|name| {
                    let kind = element.clone().map_or(Kind::Opaque, Kind::Handle);
                    (name, kind)
                })
                .collect(),
        )
    }

    fn is_builder_call(&self, call: &syn::ExprMethodCall, method: &str) -> bool {
        call.method == method
            && matches!(&*call.receiver, syn::Expr::Path(path) if path.path.is_ident(&self.builder))
    }

    /// `b.input::<T>(shape)` is `b.input::<T, _>(shape)`: the shape's type is the rest of the call's generics.
    fn complete_input(&self, call: &mut syn::ExprMethodCall) {
        // `b.deferred::<T, LastWriter>(n)` completes the same way, with the rule as the second argument.
        let given = if self.is_builder_call(call, "input") {
            1
        } else if self.is_builder_call(call, "deferred") {
            2
        } else {
            return;
        };
        if let Some(turbofish) = &mut call.turbofish
            && turbofish.args.len() == given
        {
            turbofish
                .args
                .push(syn::GenericArgument::Type(syn::parse_quote!(_)));
        }
    }

    /// `b.flush(&t);` as a stage of the analysis: a write of the deferred target at a place the macro cannot name
    /// (`Any`), so it is never a member and nothing that touches the target is moved across it. A target the block
    /// does not track, or a flush under an `if` or a block, is a stage the analysis could not read.
    fn flush_summary(&mut self, call: &syn::ExprMethodCall) {
        let name = call.args.first().and_then(handle_operand);
        let buffer = name.and_then(|name| self.buffer_named(&name.unraw().to_string()));
        let label = name.map_or_else(String::new, |name| format!("flush({})", name.unraw()));
        let readable = buffer.is_some() && self.branch == 0 && self.depth == 0;
        let form = if readable {
            Form::Deferred
        } else {
            Form::Unknown
        };
        let mut stage = fusion::Stage::new(label, form, 0, Extent::Unknown, None);
        if let (Some(buffer), Some(name), true) = (buffer, name, readable) {
            stage.touch(buffer, &name.unraw().to_string(), Access::write(Reach::Any));
        }
        self.summaries.push(stage);
    }

    /// Rewrite an inner `gpu_task!`; the element type of its result when known.
    fn stage(&mut self, mac: &mut syn::Macro, name: Option<&str>) -> Option<syn::Type> {
        if self.depth > 0 {
            self.fail(batch_form(
                &mac.path,
                "a stage of a batch is written directly in the build block: this `gpu_task!` is inside a closure or a \
                 function, where the macro cannot tell which handles it captures",
            ));
            return None;
        }
        if let Some(what) = self.unrecorded.last() {
            self.fail(diagnostics::error(
                Code::BatchBody,
                &mac.path,
                format!(
                    "a stage of a batch is recorded once, when the block runs: this `gpu_task!` is inside {what}, where it \
                     would be recorded never or once per turn. Write each stage directly in the build block"
                ),
            ));
            return None;
        }
        let parsed = match diagnostics::parse2::<StageInput>(Code::TaskForm, mac.tokens.clone()) {
            Ok(parsed) => parsed,
            Err(error) => {
                self.fail(error);
                return None;
            }
        };
        // A malformed `gpu_assert!` or `gpu_log!` in the body stops the stage here, with its own error: the passes below
        // (the captures, the facts of the fusion scan) read the arguments of a well-formed call, and none may read a
        // malformed one as "no reads" (m15.dbg1s).
        if let Err(error) = crate::slang::debug::check_calls(&parsed.closure.body) {
            self.fail(error);
            return None;
        }
        let StageInput {
            options,
            krate,
            count,
            shape,
            scatter,
            list,
            closure,
        } = parsed;
        let parameters: Vec<syn::Ident> = closure
            .inputs
            .iter()
            .filter_map(|pat| simple_name(pat).map(|(ident, _)| ident))
            .collect();

        // The in-place target, when the block declares it.
        let target = match &shape {
            syn::Expr::Reference(reference) if reference.mutability.is_some() => {
                match &*reference.expr {
                    syn::Expr::Path(path) => path.path.get_ident().cloned(),
                    _ => None,
                }
            }
            _ => None,
        };
        let declared_target = target
            .as_ref()
            .filter(|name| matches!(self.lookup(name), Some(Kind::Handle(_))))
            .cloned();

        let mut entries: Vec<TokenStream> = Vec::new();
        // The entries that are buffer views, for the analysis of the stage's accesses.
        let mut views: Vec<syn::Ident> = Vec::new();
        let written: Vec<syn::Ident> = list.iter().map(|entry| entry.name.clone()).collect();
        for entry in &list {
            if declared_target.as_ref() == Some(&entry.name) {
                continue;
            }
            let (name, ty) = (&entry.name, &entry.ty);
            entries.push(quote!(#name: #ty));
            if is_view_type(ty) {
                views.push(name.clone());
            }
        }
        if let Some(name) = &declared_target {
            let Some(Kind::Handle(element)) = self.lookup(name) else {
                unreachable!("the target was found as a handle")
            };
            entries.push(quote!(#name: &mut Stage<#element>));
            views.push(name.clone());
        }
        let mut failures = Vec::new();
        // The scatter targets (slice s2sc): handles of the block that the stage writes, each a `&mut` entry of its list.
        let scatter_names: Vec<syn::Ident> = scatter
            .as_ref()
            .map(|(_, entries)| {
                entries
                    .iter()
                    .filter_map(|entry| match entry {
                        syn::Expr::Reference(reference) if reference.mutability.is_some() => {
                            match &*reference.expr {
                                syn::Expr::Path(path) => path.path.get_ident().cloned(),
                                _ => None,
                            }
                        }
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default();
        let atomic = scatter
            .as_ref()
            .is_some_and(|(keyword, _)| keyword == "atomic");
        let deferred = scatter
            .as_ref()
            .is_some_and(|(keyword, _)| keyword == "deferred");
        for name in &scatter_names {
            match self.lookup(name) {
                Some(Kind::Handle(element)) => {
                    let element = element.clone();
                    entries.push(quote!(#name: &mut Stage<#element>));
                    views.push(name.clone());
                }
                _ => failures.push(diagnostics::error(
                    if atomic {
                        Code::BatchAtomicForm
                    } else {
                        Code::BatchScatterForm
                    },
                    name,
                    format!(
                        "`{}` is {} target, so it is a handle of the block (`b.input::<T>(..)` or a stage's \
                         result); this name is not one",
                        name.unraw(),
                        if atomic { "an atomic" } else { "a scatter" }
                    ),
                )),
            }
        }
        // A deferred target is written by a `deferred(..)` writer only: `scatter`, `atomic` and an in-place stage on it
        // would store at places that may repeat with no sync of its own.
        for name in scatter_names.iter().chain(&declared_target) {
            let deferred_target = self
                .buffer_named(&name.unraw().to_string())
                .is_some_and(|buffer| self.deferred_buffers.contains(&buffer));
            if deferred_target && !deferred {
                failures.push(diagnostics::error(
                    Code::BatchDeferForm,
                    name,
                    format!(
                        "`{}` is a deferred target (`b.deferred`): it is written by a stage with the clause \
                         `deferred(&mut {0})`, not by `scatter`, `atomic` or an in-place stage",
                        name.unraw()
                    ),
                ));
            }
        }
        // The clause names a handle declared with `b.deferred`, not an input or a stage's result.
        if deferred {
            for name in &scatter_names {
                let tracked = self.buffer_named(&name.unraw().to_string());
                if tracked.is_some_and(|buffer| !self.deferred_buffers.contains(&buffer)) {
                    failures.push(diagnostics::error(
                        Code::BatchDeferForm,
                        name,
                        format!(
                            "`{}` is not a deferred target: `deferred(..)` names a handle declared with \
                             `b.deferred::<T, LastWriter>(n)`",
                            name.unraw()
                        ),
                    ));
                }
            }
        }
        let scatter_clause = scatter
            .as_ref()
            .map(|(keyword, scattered)| quote!(#keyword(#(#scattered),*),));
        // The count of a counted stage (D278) is a handle of the block the stage captures, read or not by its body.
        if let Some(n) = &count
            && !written.contains(n)
            && declared_target.as_ref() != Some(n)
        {
            match self.lookup(n) {
                Some(Kind::Handle(element)) => {
                    entries.push(quote!(#n: Stage<#element>));
                    views.push(n.clone());
                }
                _ => failures.push(diagnostics::error(
                    Code::BatchCountHandle,
                    n,
                    format!(
                        "`{}` counts a stage, so it is a handle of the block that holds `u32`s (a stage result, the \
                         count of `compact`, an in-place counter); this name is not one",
                        n.unraw()
                    ),
                )),
            }
        }
        for used in names_in(&closure.body) {
            if parameters.contains(&used)
                || written.contains(&used)
                || declared_target.as_ref() == Some(&used)
                || count.as_ref() == Some(&used)
                || scatter_names.contains(&used)
            {
                continue;
            }
            match self.lookup(&used) {
                Some(Kind::Handle(element)) => {
                    entries.push(quote!(#used: Stage<#element>));
                    views.push(used.clone());
                }
                Some(Kind::Param(element)) => entries.push(quote!(#used: Param<#element>)),
                Some(Kind::Opaque) => failures.push(batch_form(
                    &used,
                    format!(
                        "`{}` is declared in the block with a type the macro cannot see: a stage captures the \
                         handles and parameters of the block (`b.input::<T>(..)`, `b.param::<T>(..)`, a stage's \
                         `-> T`), and a scalar written in the capture list",
                        used.unraw()
                    ),
                )),
                None => {}
            }
        }
        for error in failures {
            self.fail(error);
        }

        let (builder, enums) = (&self.builder, &self.enums);
        let label = name.unwrap_or("");
        let krate_option = match (&self.krate, krate) {
            (Some(path), false) => quote!(crate(#path);),
            _ => TokenStream::new(),
        };
        let bracket = if entries.is_empty() {
            TokenStream::new()
        } else {
            quote!([#(#entries),*],)
        };
        let body = quote! {
            #options #krate_option #shape, #scatter_clause #bracket #closure
        };
        mac.tokens = quote! {
            batch(#builder, #label); #enums #body
        };

        // The stage as the analysis of the batch sees it: its form and the facts of its body, read before the body is
        // lowered (the task lowering reads the same facts for the stage's record).
        let usage = fusion::StageUse {
            views: &views,
            // The target as the stage writes it, tracked or not, so that the form is the one the task lowering reads.
            target: target.as_ref(),
            scatter: &scatter_names,
            atomic,
            deferred,
            count: count.as_ref(),
        };
        let facts = fusion::stage_facts(&closure, &usage);
        let form = usage.form();
        // A stage whose buffers the block does not all track (a capture that is no handle or copy of one, an in-place
        // shape on a name that is no handle), or that sits under an `if`, a `match` or a block, is a stage the analysis
        // could not read: it is no member and it blocks every reorder across it.
        let untracked = (target.is_some() && declared_target.is_none())
            || views
                .iter()
                .any(|view| self.buffer_named(&view.unraw().to_string()).is_none());
        let unread = untracked || self.branch > 0;
        let reason = if self.branch > 0 {
            "the stage is under an `if`, a `match` or a block"
        } else if target.is_some()
            && declared_target
                .as_ref()
                .is_none_or(|declared| self.buffer_named(&declared.unraw().to_string()).is_none())
        {
            "its in-place target is no handle the block tracks (or the block reassigns it)"
        } else {
            "a name it captures is no handle the block tracks (or the block reassigns it)"
        };
        let extent = match &declared_target {
            _ if unread => Extent::Unknown,
            Some(target) if form == Form::InPlace => self
                .buffer_named(&target.unraw().to_string())
                .and_then(|buffer| self.extents.get(&buffer).cloned())
                .unwrap_or(Extent::Unknown),
            _ => self.extent_of_shape(&shape),
        };
        let mut summary = fusion::Stage::new(
            name.map_or_else(|| format!("#{}", self.summaries.len()), str::to_owned),
            if unread { Form::Unknown } else { form },
            u8::try_from(closure.inputs.len()).unwrap_or(0),
            extent.clone(),
            workgroup_of(&options),
        );
        if unread {
            summary.unread = Some(reason.to_owned());
        } else {
            summary.absorb(&facts, &|used| self.buffer_named(used));
        }
        // The stage's result is a buffer of its own, written at the own index; an in-place stage's result is its target.
        let result = self.tracked.len();
        if let (Some(label), syn::ReturnType::Type(..)) = (name, &closure.output) {
            if !unread {
                summary.touch(result, label, Access::write(Reach::Own));
            }
            self.extents.insert(result, extent);
        } else if name.is_some()
            && let Some(target) = &declared_target
        {
            // The result of an in-place stage is its target's buffer; a target the analysis cannot resolve leaves the
            // result with no buffer too.
            match self.buffer_named(&target.unraw().to_string()) {
                Some(buffer) => {
                    self.aliases.insert(result, buffer);
                }
                None => {
                    self.no_buffer.insert(result);
                }
            }
        }
        if let (Some(top), 0, 0, true) = (
            self.top,
            self.branch,
            self.depth,
            self.unrecorded.is_empty(),
        ) {
            self.sites.insert(
                top,
                Site {
                    summary: self.summaries.len(),
                    body,
                },
            );
        }
        self.summaries.push(summary);
        #[cfg(test)]
        self.stage_log.push((mac.tokens.clone(), facts, form));

        match &closure.output {
            syn::ReturnType::Type(_, ty) => {
                self.check_element(ty);
                Some((**ty).clone())
            }
            syn::ReturnType::Default => match self.lookup(declared_target.as_ref()?) {
                Some(Kind::Handle(element)) => Some(element.clone()),
                _ => None,
            },
        }
    }
}

impl VisitMut for Rewriter {
    fn visit_local_mut(&mut self, local: &mut syn::Local) {
        let named = simple_name(&local.pat);
        let annotation = named.as_ref().and_then(|(_, ty)| ty.clone());
        let label = named.as_ref().map(|(ident, _)| ident.unraw().to_string());
        let mut kind = Kind::Opaque;
        let mut bound = None;
        let mode = match local.init.as_ref().map(|init| &*init.expr) {
            Some(syn::Expr::Macro(mac)) if is_task(&mac.mac.path) => Init::Task,
            Some(syn::Expr::MethodCall(call))
                if self.is_builder_call(call, "input")
                    || self.is_builder_call(call, "deferred")
                    || self.is_builder_call(call, "param") =>
            {
                Init::Builder
            }
            Some(syn::Expr::Call(call)) => match batch_ops::recognise(call, self.krate.as_ref()) {
                Some(op) => Init::Op(op),
                None => Init::Other,
            },
            Some(_) => Init::Other,
            None => Init::None,
        };
        match mode {
            Init::Task => {
                let Some(syn::Expr::Macro(mac)) = local.init.as_mut().map(|init| &mut *init.expr)
                else {
                    unreachable!("the init is a macro call")
                };
                if let Some(element) = self.stage(&mut mac.mac, label.as_deref()) {
                    kind = Kind::Handle(element);
                }
            }
            Init::Builder => {
                let Some(syn::Expr::MethodCall(call)) =
                    local.init.as_mut().map(|init| &mut *init.expr)
                else {
                    unreachable!("the init is a method call")
                };
                let is_input = call.method == "input" || call.method == "deferred";
                if call.method == "deferred" && label.is_some() {
                    self.deferred_buffers.insert(self.tracked.len());
                }
                if call.method == "deferred"
                    && matches!(call.args.first(), Some(syn::Expr::Tuple(_)))
                {
                    self.fail(diagnostics::error(
                        Code::BatchDeferForm,
                        &call.args[0],
                        "a deferred target is 1-D in this release: `b.deferred::<T, LastWriter>(n)` takes one extent",
                    ));
                }
                // The buffer's extent is what its argument spells (`b.input::<T>(&size)`, `b.input::<T>(n)`).
                if is_input
                    && label.is_some()
                    && let Some(shape) = call.args.first()
                {
                    let extent = self.extent_of_shape(shape);
                    self.extents.insert(self.tracked.len(), extent);
                }
                self.complete_input(call);
                let turbofish = call
                    .turbofish
                    .as_ref()
                    .and_then(|arguments| arguments.args.first())
                    .and_then(|argument| match argument {
                        syn::GenericArgument::Type(ty) => Some(ty.clone()),
                        _ => None,
                    });
                let element = turbofish.or_else(|| {
                    annotation.as_ref().and_then(|ty| {
                        type_argument(ty, if is_input { "Stage" } else { "Param" }).cloned()
                    })
                });
                if let Some(element) = element {
                    if is_input {
                        self.check_element(&element);
                    }
                    kind = if is_input {
                        Kind::Handle(element)
                    } else {
                        Kind::Param(element)
                    };
                }
                // The arguments are the block's own code; the call is named by its `let`.
                for argument in &mut call.args {
                    self.visit_expr_mut(argument);
                }
                if let Some(label) = &label {
                    let builder = &self.builder;
                    let init = local.init.as_mut().expect("an init");
                    let original = (*init.expr).clone();
                    *init.expr = syn::parse_quote!({
                        #builder.next_name(#label);
                        #original
                    });
                }
            }
            Init::Op(op) => bound = self.op(op, local, annotation.as_ref()),
            Init::Other => {
                syn::visit_mut::visit_local_mut(self, local);
                // `let bad: Stage<Phase, D1> = raw.retype::<Phase>();` (the macro-support view of a stage's words as an
                // enum element, D275): the annotation types the handle, as it does an input's.
                if let Some(element) = annotation
                    .as_ref()
                    .and_then(|ty| type_argument(ty, "Stage"))
                    && matches!(
                        local.init.as_ref().map(|init| &*init.expr),
                        Some(syn::Expr::MethodCall(call)) if call.method == "retype"
                    )
                {
                    self.check_element(element);
                    kind = Kind::Handle(element.clone());
                    // A view of another handle's words is the same buffer to the analysis.
                    // A receiver the analysis cannot resolve leaves the view with no buffer.
                    if named.is_some() {
                        let buffer = match local.init.as_ref().map(|init| &*init.expr) {
                            Some(syn::Expr::MethodCall(call)) => match &*call.receiver {
                                syn::Expr::Path(path) => {
                                    path.path.get_ident().and_then(|receiver| {
                                        self.buffer_named(&receiver.unraw().to_string())
                                    })
                                }
                                _ => None,
                            },
                            _ => None,
                        };
                        match buffer {
                            Some(buffer) => {
                                self.aliases.insert(self.tracked.len(), buffer);
                            }
                            None => {
                                self.no_buffer.insert(self.tracked.len());
                            }
                        }
                    }
                }
                // `let alias = a;` copies the handle (a `Stage` is `Copy`): the name stays opaque to the macro, but a
                // stage that captures it reaches `a`'s buffer.
                if named.is_some()
                    && let Some(init) = &local.init
                    && let syn::Expr::Path(path) = &*init.expr
                    && let Some(source) = path.path.get_ident()
                    && let Some(buffer) = self.buffer_named(&source.unraw().to_string())
                {
                    self.copies.insert(self.tracked.len(), buffer);
                }
            }
            Init::None => {}
        }
        if let Some(bound) = bound {
            self.tracked.extend(bound);
        } else if let Some((ident, _)) = named {
            self.tracked.push((ident, kind));
        } else {
            // A pattern the macro does not read: every name in it is a block-declared name of a type it cannot see.
            let mut bound = Vec::new();
            collect_bindings(&local.pat, &mut bound);
            for ident in bound {
                self.tracked.push((ident, Kind::Opaque));
            }
        }
    }

    fn visit_expr_call_mut(&mut self, call: &mut syn::ExprCall) {
        if let Some(op) = batch_ops::recognise(call, self.krate.as_ref()) {
            // An op that is the init of a `let` never gets here: `visit_local_mut` takes it whole.
            self.fail(batch_ops::not_a_let(call, op));
            return;
        }
        syn::visit_mut::visit_expr_call_mut(self, call);
    }

    fn visit_macro_mut(&mut self, mac: &mut syn::Macro) {
        if is_task(&mac.path) {
            let _ = self.stage(mac, None);
        }
    }

    fn visit_expr_method_call_mut(&mut self, call: &mut syn::ExprMethodCall) {
        self.complete_input(call);
        if self.is_builder_call(call, "flush") {
            self.flush_summary(call);
        }
        syn::visit_mut::visit_expr_method_call_mut(self, call);
    }

    fn visit_expr_closure_mut(&mut self, closure: &mut syn::ExprClosure) {
        self.depth += 1;
        syn::visit_mut::visit_expr_closure_mut(self, closure);
        self.depth -= 1;
    }

    fn visit_item_fn_mut(&mut self, function: &mut syn::ItemFn) {
        self.depth += 1;
        syn::visit_mut::visit_item_fn_mut(self, function);
        self.depth -= 1;
    }

    fn visit_expr_async_mut(&mut self, block: &mut syn::ExprAsync) {
        self.unrecorded.push("an `async` block");
        self.scoped(|me| syn::visit_mut::visit_expr_async_mut(me, block));
        self.unrecorded.pop();
    }

    fn visit_expr_for_loop_mut(&mut self, expr: &mut syn::ExprForLoop) {
        self.unrecorded.push("a loop");
        self.scoped(|me| syn::visit_mut::visit_expr_for_loop_mut(me, expr));
        self.unrecorded.pop();
    }

    fn visit_expr_while_mut(&mut self, expr: &mut syn::ExprWhile) {
        self.unrecorded.push("a loop");
        self.scoped(|me| syn::visit_mut::visit_expr_while_mut(me, expr));
        self.unrecorded.pop();
    }

    fn visit_expr_loop_mut(&mut self, expr: &mut syn::ExprLoop) {
        self.unrecorded.push("a loop");
        self.scoped(|me| syn::visit_mut::visit_expr_loop_mut(me, expr));
        self.unrecorded.pop();
    }

    fn visit_expr_if_mut(&mut self, expr: &mut syn::ExprIf) {
        self.scoped(|me| syn::visit_mut::visit_expr_if_mut(me, expr));
    }

    fn visit_expr_match_mut(&mut self, expr: &mut syn::ExprMatch) {
        self.scoped(|me| syn::visit_mut::visit_expr_match_mut(me, expr));
    }

    fn visit_expr_block_mut(&mut self, expr: &mut syn::ExprBlock) {
        self.scoped(|me| syn::visit_mut::visit_expr_block_mut(me, expr));
    }

    fn visit_expr_unsafe_mut(&mut self, expr: &mut syn::ExprUnsafe) {
        self.scoped(|me| syn::visit_mut::visit_expr_unsafe_mut(me, expr));
    }

    fn visit_expr_const_mut(&mut self, expr: &mut syn::ExprConst) {
        self.scoped(|me| syn::visit_mut::visit_expr_const_mut(me, expr));
    }

    fn visit_impl_item_fn_mut(&mut self, function: &mut syn::ImplItemFn) {
        self.depth += 1;
        syn::visit_mut::visit_impl_item_fn_mut(self, function);
        self.depth -= 1;
    }
}

fn collect_bindings(pat: &syn::Pat, out: &mut Vec<syn::Ident>) {
    match pat {
        syn::Pat::Ident(ident) => out.push(ident.ident.clone()),
        syn::Pat::Tuple(tuple) => tuple
            .elems
            .iter()
            .for_each(|pat| collect_bindings(pat, out)),
        syn::Pat::Type(typed) => collect_bindings(&typed.pat, out),
        syn::Pat::Reference(reference) => collect_bindings(&reference.pat, out),
        syn::Pat::Paren(paren) => collect_bindings(&paren.pat, out),
        syn::Pat::Slice(slice) => slice
            .elems
            .iter()
            .for_each(|pat| collect_bindings(pat, out)),
        syn::Pat::TupleStruct(tuple) => tuple
            .elems
            .iter()
            .for_each(|pat| collect_bindings(pat, out)),
        syn::Pat::Struct(structure) => structure
            .fields
            .iter()
            .for_each(|field| collect_bindings(&field.pat, out)),
        _ => {}
    }
}

/// `gpu_batch!` for the process: the crate being compiled is the one whose manifest the ops are checked against.
pub(crate) fn gpu_batch(input: TokenStream) -> TokenStream {
    let call_line = crate::par_for::line_of(Span::call_site())
        .or_else(|| {
            input
                .clone()
                .into_iter()
                .find_map(|token| crate::par_for::line_of(token.span()))
        })
        .unwrap_or(0);
    gpu_batch_with(input, &Environment::from_process(), call_line)
}

/// [`gpu_batch`] for a crate in `manifest_dir`, outside export mode (the ops are checked against its manifest).
#[cfg(test)]
pub(crate) fn gpu_batch_in(
    input: TokenStream,
    manifest_dir: Option<&std::path::Path>,
) -> TokenStream {
    let environment = Environment {
        manifest_dir: manifest_dir.map(std::path::Path::to_path_buf),
        ..Environment::default()
    };
    gpu_batch_with(input, &environment, 0)
}

/// `gpu_batch!` for the crate in `manifest_dir`, when known. The call is in two steps when a parameter or an element of
/// the block is a type of the user's (a GPU enum, D270, or a GPU struct, D279): step one collects those types and
/// expands to the chain of their callback macros ([`crate::gpu_enum`], [`crate::gpu_struct`]), which ends in this
/// macro's hidden `@enums` form; step two, [`lower`], reads the types' tokens beside the original ones and checks each
/// one. A block with no such type is lowered at once, as before. In export mode step two also writes the block's fusion
/// report (the batch's name, the line of the call and the report give the file's name).
pub(crate) fn gpu_batch_with(
    input: TokenStream,
    environment: &Environment,
    call_line: u32,
) -> TokenStream {
    if let Ok(resolved) = diagnostics::parse2::<Resolved>(Code::BatchForm, input.clone()) {
        return lower(resolved.rest, resolved.definitions, environment, call_line);
    }
    match step_one(&input) {
        Some(tokens) => tokens,
        None => lower(input, Vec::new(), environment, call_line),
    }
}

/// The hidden form that ends the callback chain: `@enums [ { enum Mode { .. } } { struct Row { .. } } .. ] ; <the
/// original tokens>` (an enum or a struct each, by the derive that handed it over).
struct Resolved {
    definitions: Vec<syn::Item>,
    rest: TokenStream,
}

impl Parse for Resolved {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        input.parse::<Token![@]>()?;
        let keyword: syn::Ident = input.parse()?;
        if keyword != "enums" {
            return Err(diagnostics::error_at(
                Code::BatchForm,
                keyword.span(),
                "expected `enums`",
            ));
        }
        let list;
        syn::bracketed!(list in input);
        let mut enums = Vec::new();
        while !list.is_empty() {
            let definition;
            syn::braced!(definition in list);
            let item: syn::Item = definition.parse()?;
            if !matches!(item, syn::Item::Enum(_) | syn::Item::Struct(_)) {
                return Err(diagnostics::error(
                    Code::BatchForm,
                    item,
                    "the hidden `@enums` form holds enums and structs",
                ));
            }
            enums.push(item);
        }
        input.parse::<Token![;]>()?;
        Ok(Self {
            definitions: enums,
            rest: input.parse()?,
        })
    }
}

/// The names of the types that a plain path can have without being the user's: the scalar types of a parameter, and
/// the other primitives (a refused parameter type is refused as before, not looked up as an enum).
const PRIMITIVES: [&str; 14] = [
    "u8", "u16", "u32", "u64", "i8", "i16", "i32", "i64", "f16", "f32", "f64", "bool", "usize",
    "isize",
];

/// The types of the user's that the block's parameters have, in order of first use: `b.param::<T>(..)` and a `let`
/// annotated `Param<T>`, with `T` a plain path (no generics) that is no primitive.
struct UserTypes<'a> {
    builder: &'a syn::Ident,
    found: Vec<syn::Path>,
}

/// Whether `ty` is a type of the user's as far as a parameter goes: a plain path (no generics, no qualified self) that is
/// no primitive. An enum is written so, by its own name or a path to it; an alias or a generic parameter looks the same
/// and is refused when step one finds no enum of that name (GUST-E1005).
pub(crate) fn is_user_type(ty: &syn::Type) -> bool {
    let syn::Type::Path(path) = ty else {
        return false;
    };
    let plain = path.qself.is_none()
        && path
            .path
            .segments
            .iter()
            .all(|segment| segment.arguments.is_none());
    let primitive = path
        .path
        .get_ident()
        .is_some_and(|ident| PRIMITIVES.contains(&ident.to_string().as_str()));
    plain && !primitive
}

impl UserTypes<'_> {
    fn note(&mut self, ty: &syn::Type) {
        let syn::Type::Path(path) = ty else {
            return;
        };
        let known = self.found.iter().any(|found| {
            found.to_token_stream().to_string() == path.path.to_token_stream().to_string()
        });
        if is_user_type(ty) && !known {
            self.found.push(path.path.clone());
        }
    }
}

/// Whether `ty`, written where an element goes (`b.input::<T>`, a stage's `-> T`, `Stage<T>`), may be an enum or a struct
/// of the user's: a user type that is no element type the macro knows (`f32`, `Vec4`, `uint`, a 3-wide type and the
/// others).
pub(crate) fn is_element_user_type_candidate(ty: &syn::Type) -> bool {
    is_user_type(ty)
        && matches!(
            crate::expand::element_types(ty),
            Err(crate::expand::ElementReject::Unsupported)
        )
}

impl<'ast> Visit<'ast> for UserTypes<'_> {
    fn visit_expr_method_call(&mut self, call: &'ast syn::ExprMethodCall) {
        let on_builder =
            matches!(&*call.receiver, syn::Expr::Path(path) if path.path.is_ident(self.builder));
        if let Some(turbofish) = &call.turbofish
            && let Some(syn::GenericArgument::Type(ty)) = turbofish.args.first()
            && on_builder
            && (call.method == "param"
                || ((call.method == "input" || call.method == "deferred")
                    && is_element_user_type_candidate(ty)))
        {
            self.note(ty);
        }
        syn::visit::visit_expr_method_call(self, call);
    }

    fn visit_local(&mut self, local: &'ast syn::Local) {
        if let syn::Pat::Type(typed) = &local.pat {
            if let Some(ty) = type_argument(&typed.ty, "Param") {
                self.note(ty);
            } else if let Some(ty) = type_argument(&typed.ty, "Stage")
                && is_element_user_type_candidate(ty)
            {
                self.note(ty);
            }
        }
        syn::visit::visit_local(self, local);
    }

    fn visit_macro(&mut self, mac: &'ast syn::Macro) {
        // A stage's result type: `gpu_task!(.., |i| -> Mode { .. })`.
        if is_task(&mac.path)
            && let Ok(stage) =
                diagnostics::parse2::<StageInput>(Code::BatchForm, mac.tokens.clone())
            && let syn::ReturnType::Type(_, ty) = &stage.closure.output
            && is_element_user_type_candidate(ty)
        {
            self.note(ty);
        }
        syn::visit::visit_macro(self, mac);
    }
}

/// Step one: when the block's parameters or elements have types of the user's, the expansion calls the first one's
/// callback macro with the rest, the continuation and the original tokens (rustc says "cannot find macro" at a type that
/// no derive handed over). The kind of each type, an enum or a struct, is the derive's, so the checks of the types wait
/// for step two ([`type_checks`]). `None` when there is no such type or the input does not read (step two then reports
/// it as it always did).
fn step_one(input: &TokenStream) -> Option<TokenStream> {
    let parsed = diagnostics::parse2::<Input>(Code::BatchForm, input.clone()).ok()?;
    let mut types = UserTypes {
        builder: &parsed.builder,
        found: Vec::new(),
    };
    for statement in &parsed.stmts {
        types.visit_stmt(statement);
    }
    let (first, rest) = types.found.split_first()?;
    let named = types.found.iter();
    let tokens = quote! {
        {
            // A type with neither derive is named here with the derive to add (see `__GpuElementKind`).
            fn __gust_derived_type<T: ::gust::__GpuElementKind>() {}
            #(__gust_derived_type::<#named>();)*
            #first ! (
                acc = [] ;
                next = [ #({ #rest })* ] ;
                cont = { ::gust::gpu_batch } ;
                orig = { #input }
            )
        }
    };
    Some(match &parsed.krate {
        Some(path) => crate::forward::forward_crate(tokens, path),
        None => tokens,
    })
}

/// Step two, or the whole of a call with no enum: `gpu_batch!` lowered, `enums` being the definitions the callback
/// chain collected (each a stage may copy into its module).
fn lower(
    input: TokenStream,
    enums: Vec<syn::Item>,
    environment: &Environment,
    call_line: u32,
) -> TokenStream {
    let mut krate = None;
    let mut device = None;
    match expand(
        input,
        &enums,
        &mut krate,
        &mut device,
        environment,
        call_line,
    ) {
        Ok(tokens) => match krate {
            Some(path) => crate::forward::forward_crate(tokens, &path),
            None => tokens,
        },
        Err(error) => {
            // The errors, then a result of the shape the call has, so that one mistake is one error. With the device
            // read, its type is pinned too, so that `batch.begin()` after the call adds no "type annotations needed".
            let errors = error.to_compile_error();
            let tokens = match device {
                Some(device) => quote!({
                    #errors
                    ::gust::batch::failed(&(#device))
                }),
                None => quote!({
                    #errors
                    let __gust_result: ::core::result::Result<
                        (::gust::batch::Batch<_>, _),
                        ::gust::batch::Error,
                    > = ::core::unreachable!();
                    __gust_result
                }),
            };
            match krate {
                Some(path) => crate::forward::forward_crate(tokens, &path),
                None => tokens,
            }
        }
    }
}

/// The hidden clause that carries `enums` into each stage: `enums { enum Mode { .. } .. }`, empty for none. Two enums
/// of one name cannot share a stage's module, so the second is refused (GUST-E1005): the stage would declare both.
fn definitions_clause_of(enums: &[syn::Item]) -> syn::Result<TokenStream> {
    for (index, definition) in enums.iter().enumerate() {
        let Some(name) = item_ident(definition) else {
            continue;
        };
        if enums[..index]
            .iter()
            .any(|earlier| item_ident(earlier) == Some(name))
        {
            return Err(batch_form(
                name,
                format!(
                    "`{0}` names two enums or structs among the types of one batch (or one type by two paths): a \
                     stage declares each type under its own name, so rename one of them, and write the other by one \
                     path",
                    name
                ),
            ));
        }
    }
    Ok(if enums.is_empty() {
        TokenStream::new()
    } else {
        quote!(enums { #(#enums)* })
    })
}

fn expand(
    input: TokenStream,
    enums: &[syn::Item],
    krate: &mut Option<syn::Path>,
    device_seen: &mut Option<TokenStream>,
    environment: &Environment,
    call_line: u32,
) -> syn::Result<TokenStream> {
    let manifest_dir = environment.manifest_dir.as_deref();
    let parsed = diagnostics::parse2::<Input>(Code::BatchForm, input)?;
    let enums_clause = definitions_clause_of(enums)?;
    let Input {
        name,
        device,
        krate: written,
        in_flight,
        fuse,
        builder,
        mut stmts,
    } = parsed;
    krate.clone_from(&written);
    // The checks of the types the block names, in the user's scope: each is the kind the derive that handed it over says.
    let mut types = UserTypes {
        builder: &builder,
        found: Vec::new(),
    };
    for statement in &stmts {
        types.visit_stmt(statement);
    }
    let checks = type_checks(&types.found, enums);
    let Some(device) = device else {
        return Err(diagnostics::error_at(
            Code::BatchForm,
            Span::call_site(),
            "a batch is built for one device: `gpu_batch!(\"name\", on(&device); |b| { .. })`",
        ));
    };
    *device_seen = Some(quote!(#device));

    // The tail is the block's value: the handles the frames use.
    let mut tail = match stmts.last() {
        Some(syn::Stmt::Expr(_, None)) => match stmts.pop() {
            Some(syn::Stmt::Expr(expression, None)) => Some(expression),
            _ => unreachable!("the last statement was an expression"),
        },
        // A macro call that ends the block parses as a statement; without its `;` it is the block's value.
        Some(syn::Stmt::Macro(call)) if call.semi_token.is_none() => match stmts.pop() {
            Some(syn::Stmt::Macro(call)) => Some(syn::Expr::Macro(syn::ExprMacro {
                attrs: call.attrs,
                mac: call.mac,
            })),
            _ => unreachable!("the last statement was a macro call"),
        },
        _ => None,
    };

    let facade_given = written.is_some();
    let mut mutations = Mutations::default();
    for statement in &stmts {
        mutations.visit_stmt(statement);
    }
    if let Some(tail) = &tail {
        mutations.visit_expr(tail);
    }
    let mut rewriter = Rewriter {
        builder: builder.clone(),
        krate: written,
        tracked: Vec::new(),
        unrecorded: Vec::new(),
        depth: 0,
        first_op: None,
        enums: enums_clause,
        defs: enums.to_vec(),
        summaries: Vec::new(),
        aliases: HashMap::new(),
        no_buffer: HashSet::new(),
        deferred_buffers: HashSet::new(),
        extents: HashMap::new(),
        copies: HashMap::new(),
        mutated: mutations.names,
        retyped: mutations.retyped,
        branch: 0,
        top: None,
        sites: HashMap::new(),
        #[cfg(test)]
        stage_log: Vec::new(),
        error: None,
    };
    for (index, statement) in stmts.iter_mut().enumerate() {
        rewriter.top = Some(index);
        rewriter.visit_stmt_mut(statement);
    }
    rewriter.top = None;
    if let Some(tail) = &mut tail {
        rewriter.visit_expr_mut(tail);
    }
    if let Some(error) = rewriter.error.take() {
        return Err(error);
    }
    let decisions = match fuse {
        Some(mode @ (Fuse::On | Fuse::Auto)) => group_siblings(
            &mut stmts,
            &rewriter,
            environment,
            mode == Fuse::Auto,
            tail.as_ref(),
        ),
        _ => Vec::new(),
    };
    #[cfg(test)]
    LAST_READ.with(|slot| {
        *slot.borrow_mut() = Some(BatchRead {
            summaries: rewriter.summaries.clone(),
            stages: std::mem::take(&mut rewriter.stage_log),
            decisions: decisions.clone(),
            expansion: TokenStream::new(),
        });
    });
    // Export mode: what a fused kernel could take of this block, for `cargo gust fusion`.
    if environment.export_dir.is_some() {
        let batch = name.value();
        let report = fusion::diagnose(&rewriter.summaries)
            .with_decisions(&decisions)
            .to_json(&batch);
        if let Err(message) = environment.write_report(&batch, call_line, &report) {
            return Err(diagnostics::error_at(
                Code::ExportWriteFailed,
                Span::call_site(),
                message,
            ));
        }
    }
    // The ops are gust-algo's: with `crate(<path>)` rustc speaks, as it does for a manifest it cannot read.
    if let Some(first) = &rewriter.first_op
        && !facade_given
    {
        batch_ops::require_algo(manifest_dir, first)?;
    }
    let exposed: Vec<syn::Ident> = match &tail {
        Some(tail) => names_in(tail)
            .into_iter()
            .filter(|ident| matches!(rewriter.lookup(ident), Some(Kind::Handle(_))))
            .collect(),
        None => Vec::new(),
    };
    let tail = match tail {
        Some(tail) => quote!(#tail),
        None => TokenStream::new(),
    };
    let built = quote! {
        ::gust::batch::build(
            #name,
            &(#device),
            #in_flight,
            |#builder: &::gust::batch::Builder<_>| {
                #(#stmts)*
                #(#builder.expose(&#exposed);)*
                #tail
            },
        )
    };
    Ok(if checks.is_empty() {
        built
    } else {
        quote!({ #(#checks)* #built })
    })
}

/// The name a statement of the build block gives to a stage, when it is exactly `let <name> = gpu_task!(..);`: no
/// attribute, no type, no `mut` or `ref`, no `else`.
fn plain_stage_let(statement: &syn::Stmt) -> Option<&syn::Ident> {
    let syn::Stmt::Local(local) = statement else {
        return None;
    };
    let syn::Pat::Ident(pat) = &local.pat else {
        return None;
    };
    let init = local.init.as_ref()?;
    let syn::Expr::Macro(mac) = &*init.expr else {
        return None;
    };
    (local.attrs.is_empty()
        && pat.attrs.is_empty()
        && pat.by_ref.is_none()
        && pat.mutability.is_none()
        && pat.subpat.is_none()
        && init.diverge.is_none()
        && mac.attrs.is_empty()
        && is_task(&mac.mac.path))
    .then_some(&pat.ident)
}

/// The grouping of fused pairs (pf.sib M). Over the statements of the build block, a run is directly consecutive
/// `let <name> = gpu_task!(..);` statements that are free 1-D stages the analysis read, written outside any `if`, `match`
/// or block. A run is taken left to right in pairs that do not overlap (a, b, c, d is (a+b), (c+d); a, b, c is (a+b),
/// c), and a pair is one fused kernel when the analysis calls it siblings that read all the same buffers, none of them at
/// an index that is not its own, and the kernel the pair makes passes every check its expansion would make and binds
/// at most [`fusion::MAX_BUFFERS`] storage buffers, outputs included. The pair then is one `let (a, b) = gpu_task!(..)`
/// of the hidden fused clause, which keeps both stages' kernels for a device that does not fuse and for the limit
/// fallback. A pair is offered when it has no dependency and reads exactly the same buffers ([`fusion::offered`]); an
/// offered pair that is not fused says why ([`fusion::Decision`]: another index, the cap, the launch shape, the
/// kernel's own checks). A disjoint pair and a partly shared pair are not offered and have no decision. A chain of two free
/// stages is grouped under `fuse(on);` as a pair of the hidden clause `fused("<b>", chain)` (m14.pfcm), and under
/// `fuse(auto);` stays as written with a decision that says so. A chain whose first stage's name is in no token after the
/// pair (no later statement and not the tail) is written with the word `elide` and the pattern `(_, b)`: its kernel does
/// not store the first result (m14.pfcm2).
fn group_siblings(
    stmts: &mut Vec<syn::Stmt>,
    rewriter: &Rewriter,
    environment: &Environment,
    auto: bool,
    tail: Option<&syn::Expr>,
) -> Vec<fusion::Decision> {
    let stages = &rewriter.summaries;
    let member = |index: usize| -> Option<(&syn::Ident, &Site)> {
        let name = plain_stage_let(&stmts[index])?;
        let site = rewriter.sites.get(&index)?;
        let stage = &stages[site.summary];
        (stage.form == Form::Free && stage.rank == 1 && stage.unread.is_none() && !stage.atomic)
            .then_some((name, site))
    };
    let mut decisions = Vec::new();
    let mut fused: Vec<(usize, syn::Pat, TokenStream)> = Vec::new();
    let mut index = 0;
    while index < stmts.len() {
        let mut run = Vec::new();
        while index < stmts.len() && member(index).is_some() {
            run.push(index);
            index += 1;
        }
        if run.is_empty() {
            index += 1;
            continue;
        }
        for pair in run.as_chunks::<2>().0 {
            let (Some((first, first_site)), Some((second, second_site))) =
                (member(pair[0]), member(pair[1]))
            else {
                continue;
            };
            if second_site.summary != first_site.summary + 1 {
                continue;
            }
            let (one, two) = (&stages[first_site.summary], &stages[second_site.summary]);
            let finding = fusion::adjacent_finding(stages, first_site.summary);
            // A chain (m14.pfcm): the second stage reads the first one's result, every read at its own index. Under
            // `fuse(on);` it is one fused kernel that keeps the first value in a local; under `fuse(auto);` it stays as
            // written, because no row bound was measured for a chain. A chain blocked by its launch shape or its extent
            // has no line, as before; one over the binding cap says so.
            let chain = match finding.as_ref().map(|finding| &finding.outcome) {
                Some(fusion::Outcome::Chain { in_place: false }) => Some(false),
                Some(fusion::Outcome::Blocked(fusion::Block::Buffers(_)))
                    if fusion::chain_candidate(one, two) =>
                {
                    Some(true)
                }
                _ => None,
            };
            if let Some(over_cap) = chain {
                let (a, b) = (first.unraw().to_string(), second.unraw().to_string());
                // The pair's tokens with the word `chain` (the first result is stored) or `elide` (it is not).
                let written = |word: TokenStream| {
                    let (builder, enums) = (&rewriter.builder, &rewriter.enums);
                    let (body_a, body_b) = (&first_site.body, &second_site.body);
                    quote!(batch(#builder, #a); fused(#b, #word); #enums #body_a, #body_b)
                };
                let tokens = written(quote!(chain));
                let mut elided = None;
                let mut named_later = true;
                let refusal = if over_cap {
                    Some("binding cap".to_owned())
                } else if auto {
                    Some("a chain has no measured bound".to_owned())
                } else if a == b {
                    Some("the two stages have one name".to_owned())
                } else {
                    // m14.pfcm2: the first result is not stored when its name is in no token after the pair (as an
                    // identifier or as a word of a string literal). A refused elided form falls back to the kept one,
                    // never to a new refusal; the kept pair then binds `_` for a first result nothing names.
                    named_later = crate::task::names_after(&a, &stmts[pair[1] + 1..], tail);
                    if !named_later {
                        let tokens = written(quote!(elide));
                        if fusion_check(tokens.clone(), environment).is_ok() {
                            elided = Some(tokens);
                        }
                    }
                    if elided.is_some() {
                        None
                    } else {
                        fusion_check(tokens.clone(), environment).err()
                    }
                };
                let was_elided = refusal.is_none() && elided.is_some();
                if refusal.is_none() {
                    match elided {
                        Some(tokens) => {
                            fused.push((pair[0], syn::parse_quote!((_, #second)), tokens));
                        }
                        None if named_later => {
                            fused.push((pair[0], syn::parse_quote!((#first, #second)), tokens));
                        }
                        None => fused.push((pair[0], syn::parse_quote!((_, #second)), tokens)),
                    }
                }
                decisions.push(fusion::Decision {
                    first: one.name.clone(),
                    second: two.name.clone(),
                    refusal,
                    auto,
                    chain: true,
                    elided: was_elided,
                });
                continue;
            }
            if !fusion::offered(one, two) {
                continue;
            }
            let refusal = match fusion::adjacent_finding(stages, first_site.summary)
                .map(|finding| finding.outcome)
            {
                Some(fusion::Outcome::Siblings {
                    tag: fusion::Tag::All,
                }) => {
                    let (a, b) = (first.unraw().to_string(), second.unraw().to_string());
                    let tokens = {
                        let (builder, enums) = (&rewriter.builder, &rewriter.enums);
                        let (body_a, body_b) = (&first_site.body, &second_site.body);
                        if auto {
                            quote!(batch(#builder, #a); fused(#b, auto); #enums #body_a, #body_b)
                        } else {
                            quote!(batch(#builder, #a); fused(#b); #enums #body_a, #body_b)
                        }
                    };
                    let refusal = if one.reads_elsewhere() || two.reads_elsewhere() {
                        Some("a shared input is read at another index".to_owned())
                    } else if a == b {
                        Some("the two stages have one name".to_owned())
                    } else {
                        fusion_check(tokens.clone(), environment).err()
                    };
                    if refusal.is_none() {
                        fused.push((pair[0], syn::parse_quote!((#first, #second)), tokens));
                    }
                    refusal
                }
                Some(fusion::Outcome::Blocked(block)) => match block.grouping_reason() {
                    Some(reason) => Some(reason.to_owned()),
                    None => continue,
                },
                _ => continue,
            };
            decisions.push(fusion::Decision {
                first: one.name.clone(),
                second: two.name.clone(),
                refusal,
                auto,
                chain: false,
                elided: false,
            });
        }
    }
    let mut removed = Vec::new();
    for (position, pattern, tokens) in fused {
        if let syn::Stmt::Local(local) = &mut stmts[position] {
            local.pat = pattern;
            if let Some(syn::Expr::Macro(mac)) = local.init.as_mut().map(|init| &mut *init.expr) {
                mac.mac.tokens = tokens;
            }
        }
        removed.push(position + 1);
    }
    let mut position = 0;
    stmts.retain(|_| {
        position += 1;
        !removed.contains(&(position - 1))
    });
    decisions
}

/// Whether the pair the hidden fused clause spells in `tokens` is one kernel: the grouping's own check of the cap on top of
/// the checks the pair's expansion makes ([`crate::task::check_fused`]), as the reason it is not.
fn fusion_check(tokens: TokenStream, environment: &Environment) -> Result<(), String> {
    let count = crate::task::check_fused(tokens, environment)?;
    if count > fusion::MAX_BUFFERS {
        return Err("binding cap".to_owned());
    }
    Ok(())
}

/// The name of an enum or a struct a derive handed over.
fn item_ident(item: &syn::Item) -> Option<&syn::Ident> {
    match item {
        syn::Item::Enum(definition) => Some(&definition.ident),
        syn::Item::Struct(definition) => Some(&definition.ident),
        _ => None,
    }
}

/// The checks, in the user's scope, of the types the block names that a derive handed over: an enum is a `GpuEnum`
/// (rustc says "add `#[derive(GpuEnum)]`" at the type otherwise), a struct is a `GpuStruct` and has the fields the
/// definition says (the macro that handed the definition over and the type the path names are looked up apart, so a
/// `type` alias or a same-named struct of another module could differ).
fn type_checks(found: &[syn::Path], handed: &[syn::Item]) -> Vec<TokenStream> {
    found
        .iter()
        .filter_map(|path| {
            let last = path.segments.last()?;
            let item = handed
                .iter()
                .find(|item| item_ident(item) == Some(&last.ident))?;
            Some(match item {
                syn::Item::Struct(definition) => struct_check(path, definition),
                _ => quote_spanned! {path.span()=>
                    const _: fn() = || {
                        fn __gust_enum_check<T: ::gust::GpuEnum>() {}
                        __gust_enum_check::<#path>();
                    };
                },
            })
        })
        .collect()
}

/// The check of a struct the block names: it is a `GpuStruct`, and its fields are the definition's, each of the type its
/// name stands for (an exhaustive destructuring, then a typed `let` per field).
fn struct_check(path: &syn::Path, definition: &syn::ItemStruct) -> TokenStream {
    let (names, types): (Vec<&syn::Ident>, Vec<TokenStream>) = definition
        .fields
        .iter()
        .filter_map(|field| {
            let name = field.ident.as_ref()?;
            let canonical = match &field.ty {
                syn::Type::Path(ty) => ty
                    .path
                    .get_ident()
                    .map(|ident| crate::gpu_struct::canonical(&ident.unraw().to_string())),
                _ => None,
            }?;
            Some((name, canonical))
        })
        .unzip();
    let (before, after): (Vec<&syn::Ident>, Vec<&syn::Ident>) = names
        .iter()
        .copied()
        .zip(names.iter().copied().skip(1))
        .unzip();
    quote_spanned! {path.span()=>
        const _: fn() = || {
            fn __gust_struct_check<T: ::gust::GpuStruct>() {}
            __gust_struct_check::<#path>();
            #[allow(dead_code)]
            fn __gust_struct_fields(value: #path) {
                let #path { #(#names),* } = value;
                #(let _: #types = #names;)*
            }
        };
        // The copy lists the fields in the order the user's struct has them: each field sits before the next one, in
        // the layout the user's `#[repr(C)]` struct has (the destructuring above cannot see the order).
        const _: () = {
            #(::core::assert!(
                ::core::mem::offset_of!(#path, #before) < ::core::mem::offset_of!(#path, #after),
                "the stage's copy of the struct lists its fields in another order than the struct"
            );)*
        };
    }
}
