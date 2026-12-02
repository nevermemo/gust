//! `gust::gpu_task!` (plan m14.s2, slice s2a1): a stage written at the call site, run as a free task.
//!
//! ```text
//! gust::gpu_task!(n, [a: &[f32], k: f32], |i| -> f32 { a[i] * k })           // 1-D, a result of type f32
//! gust::gpu_task!((w, h), [a: &[u32]], |x, y| -> u32 { a[x] + y })           // 2-D, the shape is a (u32, u32)
//! gust::gpu_task!(&mut data, [data: &mut [f32]], |i| { data[i] = data[i] * 0.5; })  // in place, no result type
//! ```
//!
//! The expression evaluates to a `gust::task::Task`, which is run once with `.submit()` (asynchronous read-back, every
//! target) or `.dispatch()` (waits, native targets).
//!
//! The macro lowers the call to the `par_for!` generator ([`crate::par_for`]) and adds to it only what a stage has
//! that a loop does not: a result buffer (the closure's tail expression is written to it, at the invocation's own
//! index, row-major for a 2-D stage), and host code that submits and reads back instead of launching and waiting. So
//! the kernel, its Slang, its artifacts, its records, its routing and its CPU twin are those of any kernel, named by
//! the content hash of the lowered body, and the export record is the `par_for!` one (no new kind).
//!
//! The diagnostics of the E10xx family that this slice owns are raised here, on the closure's own tokens, before the
//! generator sees the body: E1001 (not one of the forms), E1002 (a capture whose element type is not visible, or a name
//! the capture list does not have), E1003 (a write to a capture), E1004 (a `bool` element of a stage of a batch: a
//! `Stage<bool>` entry or a `bool` result type), E1007 (an index of the wrong rank), E1008 (an in-place stage reading
//! or writing its target at another index than its own, or binding its own index again). Everything else about the
//! body is the validator's, with its own codes.

use std::collections::HashSet;

use proc_macro2::{Span, TokenStream};
use quote::{ToTokens, format_ident, quote, quote_spanned};
use syn::{
    Token,
    ext::IdentExt as _,
    parse::{Parse, ParseStream},
    spanned::Spanned as _,
    visit::Visit,
    visit_mut::VisitMut,
};

use crate::{
    diagnostics::{self, Code},
    expand::{ElementReject, Environment, Profile, element_types},
    par_for::{
        Binding, Kind, Options, Plan, Raw, RawBinding, Scalar, StructElement,
        first_gpu_assert_in_closure, gpu_assert_refused, parse_options,
    },
};

/// The name of the result buffer of a stage that has a result type: an ordinary binding of the plan, under a reserved
/// `__gust_` name that no capture can have (the validated view of the kernel gives it a name of its own, see
/// `par_for::Names`).
pub(crate) const OUT: &str = "__gust_task_out";

/// The name of the second result buffer of a fused stage (the hidden `fused(..)` clause), under the same rule as [`OUT`].
pub(crate) const OUT2: &str = "__gust_task_out2";

fn form(tokens: impl ToTokens, message: impl std::fmt::Display) -> syn::Error {
    diagnostics::error(Code::TaskForm, tokens, message)
}

/// The hidden clause `gpu_batch!` puts in front of the stages it rewrites: `batch(<builder>, "<name of the let>");`.
#[derive(Clone)]
pub(crate) struct BatchClause {
    /// The name of the second stage of a fused kernel: the hidden clause `fused("<name>");`, which only a hand-written
    /// call has (`gpu_batch!` never writes it). The input then holds two stages, this one and that one.
    pub(crate) second: Option<String>,
    /// The hidden clause `fused("<name>", auto);`: the pair is guarded by the device's row bound (`fuse(auto);`), so the
    /// expansion also records the two stages as written, beside the fused kernel, for a frame below the bound.
    pub(crate) auto: bool,
    /// The hidden clause `fused("<name>", chain);` (m14.pfcm): the second stage reads the first one's result, every read at
    /// its own index, and the kernel keeps the first stage's value in a local instead of binding the first result as a
    /// read view of the second. Only the grouping of `fuse(on);` writes it; `auto` and `chain` are not written together.
    pub(crate) chain: bool,
    /// The hidden clause `fused("<name>", elide);` (m14.pfcm2): a chain whose first result nothing reads after the pair;
    /// the kernel keeps the first value in the local and does not store it (the first buffer stays allocated and bound).
    /// Implies `chain`. Only the grouping of `fuse(on);` writes it. The word asserts what only the grouping checks (that
    /// nothing reads the first result later): a hand-written use can read zeros.
    pub(crate) elide: bool,
    /// The builder of the block (`b` of `|b| { .. }`).
    pub(crate) builder: syn::Ident,
    /// The name of the stage's `let`; `None` for a stage that no `let` names.
    pub(crate) name: Option<String>,
    /// The enums the block's parameters name, as their derive handed them over (`enums { enum Mode { .. } }`): the
    /// stage declares a private copy of each one its parameters use.
    pub(crate) enums: Vec<syn::ItemEnum>,
    /// The structs the block's elements name, as their derive handed them over (D279): the stage declares each one its
    /// elements use, for the validator and the Slang, and reaches the user's own type for the host side.
    pub(crate) structs: Vec<syn::ItemStruct>,
    /// The hidden clause `defer("sync");`: the generated sync of a deferred target (the writer's expansion writes it).
    pub(crate) sync: bool,
}

/// The macro input as written: the options, the shape (or the in-place target), the capture list, the closure.
#[derive(Clone)]
pub(crate) struct Input {
    /// The second stage of a fused kernel, as written after the first.
    second: Option<Box<Input>>,
    batch: Option<BatchClause>,
    pub(crate) options: Options,
    pub(crate) shape: syn::Expr,
    /// The `scatter(&mut a, &mut b)` part after the shape (slice s2sc): the keyword and the entries as written.
    pub(crate) scatter: Option<(syn::Ident, Vec<syn::Expr>)>,
    pub(crate) list: Vec<RawBinding>,
    pub(crate) closure: syn::ExprClosure,
}

/// Whether the input is at a `scatter(..)` or `atomic(..)` clause.
fn at_target_clause(input: ParseStream) -> bool {
    input.cursor().ident().is_some_and(|(keyword, _)| {
        keyword == "scatter" || keyword == "atomic" || keyword == "deferred"
    }) && input.peek2(syn::token::Paren)
}

/// The `scatter(..)` or `atomic(..)` part that may follow the shape: `scatter(&mut a, &mut b),` (slice s2sc) or
/// `atomic(&mut a, &mut b),` (slice s2sa). The entries are read as expressions so that a wrong one is refused by name
/// (GUST-E1024, GUST-E1026) and not as a parse error. A stage has one such clause: a second one is refused here.
pub(crate) fn parse_scatter(
    input: ParseStream,
) -> syn::Result<Option<(syn::Ident, Vec<syn::Expr>)>> {
    if !at_target_clause(input) {
        return Ok(None);
    }
    let keyword: syn::Ident = input.parse()?;
    let content;
    syn::parenthesized!(content in input);
    let entries = content
        .parse_terminated(syn::Expr::parse, Token![,])?
        .into_iter()
        .collect();
    input.parse::<Token![,]>()?;
    if at_target_clause(input) {
        let second: syn::Ident = input.fork().parse()?;
        let atomic = keyword == "atomic" || second == "atomic";
        return Err(diagnostics::error(
            if atomic {
                Code::BatchAtomicForm
            } else {
                Code::BatchScatterForm
            },
            second,
            if atomic {
                "a stage has one target clause: `atomic(..)` accumulates at places its rows compute (repeats are the \
                 point), and `scatter(..)` stores at places that must be distinct, so the two are separate stages"
            } else {
                "a stage has one `scatter(..)` clause: list every target in it"
            },
        ));
    }
    Ok(Some((keyword, entries)))
}

/// The hidden batch clause, when the input starts with one.
fn parse_batch_clause(input: ParseStream) -> syn::Result<Option<BatchClause>> {
    let starts = input
        .cursor()
        .ident()
        .is_some_and(|(keyword, _)| keyword == "batch")
        && input.peek2(syn::token::Paren);
    if !starts {
        return Ok(None);
    }
    input.parse::<syn::Ident>()?;
    let content;
    syn::parenthesized!(content in input);
    let builder: syn::Ident = content.parse()?;
    content.parse::<Token![,]>()?;
    let name: syn::LitStr = content.parse()?;
    input.parse::<Token![;]>()?;
    let name = name.value();
    // The hidden `fused("<name>");` clause: this stage and the one named so are one kernel.
    let mut second = None;
    let mut auto = false;
    let mut chain = false;
    let mut elide = false;
    if input
        .cursor()
        .ident()
        .is_some_and(|(keyword, _)| keyword == "fused")
        && is_fused_clause(input)
    {
        let keyword = input.parse::<syn::Ident>()?;
        let content;
        syn::parenthesized!(content in input);
        second = Some(content.parse::<syn::LitStr>()?.value());
        if content.parse::<Option<Token![,]>>()?.is_some() {
            let word = content.parse::<syn::Ident>()?;
            if word == "auto" {
                auto = true;
            } else if word == "chain" {
                chain = true;
            } else if word == "elide" {
                chain = true;
                elide = true;
            } else {
                return Err(batch_form(
                    &keyword,
                    "the hidden `fused(..)` clause takes the second stage's name and, optionally, the word `auto`, `chain` or `elide`",
                ));
            }
        }
        input.parse::<Token![;]>()?;
    }
    let mut sync = false;
    if input
        .cursor()
        .ident()
        .is_some_and(|(keyword, _)| keyword == "defer")
        && input.peek2(syn::token::Paren)
    {
        input.parse::<syn::Ident>()?;
        let content;
        syn::parenthesized!(content in input);
        sync = content.parse::<syn::LitStr>()?.value() == "sync";
        input.parse::<Token![;]>()?;
    }
    let mut enums = Vec::new();
    let mut structs = Vec::new();
    if input
        .cursor()
        .ident()
        .is_some_and(|(keyword, _)| keyword == "enums")
        && input.peek2(syn::token::Brace)
    {
        input.parse::<syn::Ident>()?;
        let content;
        syn::braced!(content in input);
        while !content.is_empty() {
            match content.parse::<syn::Item>()? {
                syn::Item::Enum(definition) => enums.push(definition),
                syn::Item::Struct(definition) => structs.push(definition),
                other => {
                    return Err(batch_form(
                        other,
                        "the hidden `enums` clause holds the enums and structs the block's derives handed over",
                    ));
                }
            }
        }
    }
    Ok(Some(BatchClause {
        builder,
        name: (!name.is_empty()).then_some(name),
        second,
        auto,
        chain,
        elide,
        enums,
        structs,
        sync,
    }))
}

impl Parse for Input {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let batch = parse_batch_clause(input)?;
        let second_clause = batch.as_ref().and_then(|clause| {
            clause.second.as_ref().map(|name| BatchClause {
                builder: clause.builder.clone(),
                name: Some(name.clone()),
                second: None,
                auto: false,
                chain: clause.chain,
                elide: clause.elide,
                enums: clause.enums.clone(),
                structs: clause.structs.clone(),
                sync: false,
            })
        });
        let mut first = Self::member(input, batch)?;
        if let Some(clause) = second_clause {
            first.second = Some(Box::new(Self::member(input, Some(clause))?));
        }
        if !input.is_empty() {
            return Err(form(
                input.cursor().token_stream(),
                "`gpu_task!` ends with its closure",
            ));
        }
        Ok(first)
    }
}

impl Input {
    /// One stage as written: its options, shape, list and closure, and the comma after it when there is one.
    fn member(input: ParseStream, batch: Option<BatchClause>) -> syn::Result<Self> {
        let options = parse_options(input)?;
        let shape: syn::Expr = input.parse()?;
        input.parse::<Token![,]>()?;
        let scatter = parse_scatter(input)?;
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
                return Err(form(
                    other,
                    "the last part of a `gpu_task!` is its closure: `|i| -> T { .. }`, `|x, y| -> T { .. }`, or \
                     `|i| { .. }` for an in-place stage",
                ));
            }
        };
        // The stage's statements become a generated kernel's body, which the validator would accept an assertion in
        // (m14.g3a1): refuse it here, as `par_for!` does, with the switch on or off. Both stages of a fused pair and
        // every stage of a `gpu_batch!` come through this function.
        if let Some(assertion) = first_gpu_assert_in_closure(&closure.body) {
            return Err(gpu_assert_refused(assertion));
        }
        let _ = input.parse::<Option<Token![,]>>()?;
        Ok(Self {
            second: None,
            batch,
            options,
            shape,
            scatter,
            list,
            closure,
        })
    }
}

/// How a stage's extent is found.
enum Extent {
    /// A free stage: one expression (1-D) or a pair that the call destructures (2-D).
    Shape(Box<syn::Expr>),
    /// An in-place stage: the length of its target.
    Target,
}

/// A `gpu_task!` understood, as far as the generated kernel and its host function need it.
pub(crate) struct TaskPlan {
    /// The number of closure parameters: 1 or 2.
    rank: usize,
    extent: Extent,
    /// The closure body's statements, before its tail (a free stage) or all of them (an in-place stage).
    stmts: Vec<syn::Stmt>,
    /// The closure body's result expression; `None` for an in-place stage.
    tail: Option<syn::Expr>,
    /// The in-place target: its name in the list and the place it is taken from.
    target: Option<(syn::Ident, syn::Expr)>,
    /// The scatter targets of the stage, in the order written (slice s2sc): handles of the block that the rows store
    /// into at places they compute. Empty for every other stage.
    scatter: Vec<syn::Ident>,
    /// The targets in `scatter` are atomic targets (slice s2sa, `atomic(..)`): plain buffers that the body touches only
    /// through `atomic_add`, `atomic_min` and `atomic_max`, with no marks on the CPU twin.
    atomic: bool,
    /// A stage of a `gpu_batch!`: what its captures are and where it is recorded.
    batch: Option<BatchStage>,
    /// The second stage of a fused kernel (see [`TaskPlan::fused`]): this plan's own body is the first stage's.
    second: Option<Box<Second>>,
    /// A generated deferred kernel (slice defer1a): the writer of a deferred target or its sync. Only the macro's own
    /// rewrite sets it, after the author's body has been checked as a scatter stage's.
    deferred: Option<Deferred>,
}

/// The name of the hidden bin `win` in the kernel of a deferred sync, and of the writer's row values `val` in the list
/// of the sync (a name no capture can have).
const WIN: &str = "par_for_win";
const VAL: &str = "par_for_val";

/// A deferred writer or sync (slice defer1a, `LastWriter`).
///
/// The writer binds the bins' `win` under the target's name (`&mut [u32]`, touched only by `atomic_max`) and its row
/// values `val` as its result buffer; each store `target[e] = v;` of the author's body becomes `val[row] = v;
/// atomic_max(&mut win[e], row + 1)`. The sync binds the target, `win` and `val`; one thread per cell merges the
/// winner (`target[k] = val[w - 1]`) and clears the mark.
#[derive(Clone)]
struct Deferred {
    /// The sync, not the writer.
    sync: bool,
    /// The deferred target, as the block names it.
    target: syn::Ident,
    /// Its element type as written: `u32`, `i32`, `f32`, an enum or a struct of the batch.
    element: syn::Type,
    /// The struct or enum the element names, as the block's derive handed it over: the nested sync declares it too.
    structs: Vec<syn::Item>,
}

/// The stores of a deferred writer's body, rewritten: `target[e] = v;` becomes the store of `v` at the row and the
/// mark of the row at the place `e`.
struct DeferredStores<'a> {
    target: &'a syn::Ident,
    out: &'a syn::Ident,
    row: &'a TokenStream,
}

impl VisitMut for DeferredStores<'_> {
    fn visit_expr_mut(&mut self, expression: &mut syn::Expr) {
        syn::visit_mut::visit_expr_mut(self, expression);
        let syn::Expr::Assign(assign) = expression else {
            return;
        };
        let syn::Expr::Index(index) = &*assign.left else {
            return;
        };
        if root_name(&index.expr).is_none_or(|name| name != self.target) {
            return;
        }
        let (place, value) = (&index.index, &assign.right);
        let (target, out, row) = (self.target, self.out, self.row);
        *expression = syn::parse_quote!({
            let par_for_dv = #value;
            #out[#row] = par_for_dv;
            atomic_max(&mut #target[#place], #row + 1u32);
        });
    }
}

/// The second stage of a fused kernel: its body, which runs in a block of its own after the first stage's, and the
/// buffers each of the two stages reads, by name (what `Batch::stages()` lists for each).
struct Second {
    /// The name of the stage's `let`, which names its result buffer.
    name: String,
    /// The loop variable of the stage, bound to the own index inside its block.
    axis: Option<syn::Ident>,
    stmts: Vec<syn::Stmt>,
    tail: syn::Expr,
    first_reads: Vec<syn::Ident>,
    second_reads: Vec<syn::Ident>,
    /// A chain (m14.pfcm): the local that holds the first stage's value, and its zero. The second stage's reads of the
    /// first result were replaced by the local, and the kernel declares it in front of both blocks.
    chain: Option<ChainLocal>,
}

/// The local of a chain's fused kernel and the zero it starts at (Slang has no uninitialised `let`).
struct ChainLocal {
    name: syn::Ident,
    zero: syn::Expr,
    /// Whether the kernel stores the local to the first result (false for the hidden clause `elide`).
    stored: bool,
}

/// The first stage of a chain, as the second stage's plan learns it before the pair is fused ([`prepare_chain`]): the
/// first stage's name, which is the handle the second reads, and the element the first stage's result holds.
#[derive(Clone)]
struct ChainLink {
    producer: String,
    element: ChainElement,
    /// Whether the fused kernel stores the first result (false for the hidden clause `elide`).
    stored: bool,
}

/// The elements a chain is offered for: the allow-list of the proxy ruling (`u32` and `i32`, and `f32` after the f32
/// step read "offered"). Anything else is refused by name.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ChainElement {
    U32,
    I32,
    F32,
}

impl ChainElement {
    /// The zero the producer local starts at.
    fn zero(self) -> syn::Expr {
        match self {
            Self::U32 => syn::parse_quote!(0u32),
            Self::I32 => syn::parse_quote!(0i32),
            Self::F32 => syn::parse_quote!(0.0f32),
        }
    }
}

/// The reads of a chain's first result in the second stage's body (the module doc of `fusion.rs` has the rest): `p[i]`, with `i` the second stage's own index, becomes
/// the local. Anything that binds `p` or `i` again, or reads `p` another way, is left for the check after the walk.
struct ChainReads<'a> {
    producer: String,
    axis: Option<String>,
    local: &'a syn::Ident,
    replaced: usize,
    rebound: bool,
}

impl VisitMut for ChainReads<'_> {
    fn visit_expr_mut(&mut self, expression: &mut syn::Expr) {
        if let syn::Expr::Index(index) = &*expression
            && crate::fusion::plain_name(&index.expr).is_some_and(|name| name == self.producer)
            && let Some(axis) = &self.axis
            && crate::fusion::plain_name(&index.index).is_some_and(|name| name == *axis)
        {
            let local = self.local;
            *expression = syn::parse_quote!(#local);
            self.replaced += 1;
            return;
        }
        syn::visit_mut::visit_expr_mut(self, expression);
    }

    fn visit_pat_mut(&mut self, pattern: &mut syn::Pat) {
        if let syn::Pat::Ident(ident) = &*pattern {
            let name = ident.ident.unraw().to_string();
            if name == self.producer || self.axis.as_ref().is_some_and(|axis| *axis == name) {
                self.rebound = true;
            }
        }
        syn::visit_mut::visit_pat_mut(self, pattern);
    }
}

/// The first token that names the identifier `name`, at any depth of grouping.
fn find_name(tokens: TokenStream, name: &str) -> Option<proc_macro2::Ident> {
    tokens.into_iter().find_map(|tree| match tree {
        proc_macro2::TokenTree::Ident(ident) => (ident.unraw() == name).then_some(ident),
        proc_macro2::TokenTree::Group(group) => find_name(group.stream(), name),
        _ => None,
    })
}

/// Whether the tokens name the identifier `name`, at any depth of grouping.
fn mentions_name(tokens: TokenStream, name: &str) -> bool {
    find_name(tokens, name).is_some()
}

/// Whether a string literal in the tokens holds `name` as a whole word (bounded by characters that cannot be part of an
/// identifier), at any depth of grouping. The value is the unescaped one, so ordinary and raw literals and `"{\u{70}}"`
/// all read alike. A byte or C string is not a `Lit::Str` and is not a template, so it is skipped.
fn literal_holds_name(tokens: TokenStream, name: &str) -> bool {
    tokens.into_iter().any(|tree| match tree {
        proc_macro2::TokenTree::Literal(literal) => match syn::Lit::new(literal) {
            syn::Lit::Str(text) => holds_word(&text.value(), name),
            _ => false,
        },
        proc_macro2::TokenTree::Group(group) => literal_holds_name(group.stream(), name),
        _ => false,
    })
}

/// Whether `text` holds `word` bounded on both sides by something that is not part of an identifier.
fn holds_word(text: &str, word: &str) -> bool {
    let part = |c: char| c.is_alphanumeric() || c == '_';
    text.match_indices(word).any(|(at, _)| {
        text[..at].chars().next_back().is_none_or(|c| !part(c))
            && text[at + word.len()..]
                .chars()
                .next()
                .is_none_or(|c| !part(c))
    })
}

/// Whether the tokens hold the identifier `include` followed by `!` at any depth of grouping: a file read there can name
/// the first result in text the scan never sees.
fn calls_include(tokens: TokenStream) -> bool {
    let mut previous_include = false;
    for tree in tokens {
        match tree {
            proc_macro2::TokenTree::Punct(punct) if punct.as_char() == '!' && previous_include => {
                return true;
            }
            proc_macro2::TokenTree::Group(group) => {
                if calls_include(group.stream()) {
                    return true;
                }
                previous_include = false;
            }
            proc_macro2::TokenTree::Ident(ident) => previous_include = ident.unraw() == "include",
            _ => previous_include = false,
        }
    }
    false
}

/// Whether anything in the statements or the tail names the first result `name` (unraw) after the pair, at any depth of
/// grouping: the grouping's scan for "something names the first result of a chain after the pair" (m14.pfcm2). It counts the
/// identifier, a string literal that holds the name as a whole word (a format template such as `"{a}"` reads it), and a
/// call of `include!` (a file the scan cannot see). By name, so a later unrelated binding of the same name counts: that
/// keeps a store, never drops one.
pub(crate) fn names_after(name: &str, stmts: &[syn::Stmt], tail: Option<&syn::Expr>) -> bool {
    let mut tokens = TokenStream::new();
    for statement in stmts {
        statement.to_tokens(&mut tokens);
    }
    if let Some(tail) = tail {
        tail.to_tokens(&mut tokens);
    }
    mentions_name(tokens.clone(), name)
        || literal_holds_name(tokens.clone(), name)
        || calls_include(tokens)
}

/// What a stage of a batch captures: handles of the block (flat views of its buffers), parameters, and host scalars.
struct BatchStage {
    builder: syn::Ident,
    name: Option<String>,
    /// The stage's own buffers in the order of the list: the handles it reads and, last, the in-place target.
    views: Vec<View>,
    /// The `Param`s the body reads (`p.get()`): the name, which is also the scalar's name in the kernel.
    params: Vec<syn::Ident>,
    /// The host scalars of the list: values taken when the stage is recorded.
    scalars: Vec<syn::Ident>,
    /// The enums the stage's parameters have: a private copy of each is declared in the stage's module (D270).
    enums: Vec<(syn::ItemEnum, syn::ItemFn)>,
    /// The parameters that are enums: the parameter and the enum it holds. The kernel's record has the word, and the
    /// kernel turns it into the enum before the body runs.
    enum_params: Vec<(syn::Ident, syn::Ident)>,
    /// Per enum path a parameter's type names, the statements that check the copy against it ([`enum_copy_check`]).
    enum_checks: Vec<TokenStream>,
    /// The views whose elements are enums (D275): the view and the enum's name. The kernel binds the words (`u32`), and
    /// a load of an element decodes the word through the enum's one decoder.
    enum_views: Vec<(syn::Ident, syn::Ident)>,
    /// The enum the stage's result holds, when it is one: the type as written and the enum's name. The kernel stores
    /// the word (`as u32`), and the call site types the handle back as the enum.
    enum_result: Option<(syn::Type, syn::Ident)>,
    /// The structs the stage's elements have (D279): each as the stage's module declares it, with the path to the user's
    /// own type after a marker (see [`struct_copy`]).
    structs: Vec<syn::ItemStruct>,
    /// The same structs as element types: the name in the kernel and the path to the user's type on the host.
    struct_elements: Vec<StructElement>,
    /// What the body and the form of the stage do to each buffer, read before the body is lowered (the same analysis
    /// the batch rewriter runs for its report, [`crate::fusion::stage_facts`]).
    facts: crate::fusion::Facts,
    /// The second stage of a chain (m14.pfcm): the first stage it reads from a local. Set by [`prepare_chain`] after the
    /// plan is made, so that [`TaskPlan::fused`] knows which view is the first result.
    chain: Option<ChainLink>,
}

impl BatchStage {
    /// Whether the view `name` holds enum elements.
    fn is_enum_view(&self, name: &syn::Ident) -> bool {
        self.enum_views.iter().any(|(view, _)| view == name)
    }

    /// Whether the parameter `name` holds an enum.
    fn is_enum(&self, name: &syn::Ident) -> bool {
        self.enum_params.iter().any(|(param, _)| param == name)
    }
}

/// The name of the function that turns the word of an enum into the enum, in the module of a stage. Not a reserved
/// `__gust_` name, so the stage's validated view and its expanded module share it. The enum's exact name, so that two
/// enums that differ in case (`Mode` and `MODE`) keep two functions.
fn enum_decoder(definition: &syn::Ident) -> syn::Ident {
    format_ident!("par_for_enum_{}", definition.unraw())
}

/// The function that decodes the word of `definition`: an `if` and `return` per discriminant, the last variant being
/// what any other word gives. A parameter's word is always a variant's (`set` takes the enum); a stored element's word is
/// whatever a stage or the host put there, so the last variant is the rule for it too (D275).
fn enum_decoder_fn(definition: &syn::ItemEnum) -> syn::Result<syn::ItemFn> {
    let name = &definition.ident;
    let variants = enum_variants(definition)?;
    let Some(((last, _), earlier)) = variants.split_last() else {
        unreachable!("`enum_variants` refuses an enum with no variant")
    };
    let decoder = enum_decoder(name);
    let (words, idents): (Vec<u32>, Vec<&syn::Ident>) =
        earlier.iter().map(|(ident, word)| (*word, ident)).unzip();
    Ok(syn::parse_quote! {
        #[allow(non_snake_case)]
        fn #decoder(word: u32) -> #name {
            #(
                if word == #words {
                    return #name::#idents;
                }
            )*
            #name::#last
        }
    })
}

/// The variants of a handed-over enum with their words, in order: each has a discriminant that is an integer literal
/// (the derive writes them all out), and there is at least one.
fn enum_variants(definition: &syn::ItemEnum) -> syn::Result<Vec<(syn::Ident, u32)>> {
    let name = &definition.ident;
    let mut variants = Vec::new();
    for variant in &definition.variants {
        let word = match &variant.discriminant {
            Some((
                _,
                syn::Expr::Lit(syn::ExprLit {
                    lit: syn::Lit::Int(literal),
                    ..
                }),
            )) => literal.base10_parse::<u32>()?,
            _ => {
                return Err(batch_form(
                    variant,
                    "an enum a batch parameter holds has a discriminant written on each variant: derive it with \
                     `#[derive(GpuEnum)]`",
                ));
            }
        };
        variants.push((variant.ident.clone(), word));
    }
    if variants.is_empty() {
        return Err(batch_form(
            name,
            "an enum a batch parameter holds has a variant",
        ));
    }
    Ok(variants)
}

/// The statements, in the user's scope, that check the enum a parameter's type names against the copy a stage was
/// given: every variant of the copy is a variant of `path` with the same word (`P::V as u32 == W`), and every variant of
/// `path` is one of the copy's (an exhaustive `match` in a `const fn`). The copy came from the macro that carries the
/// enum's name, and rustc resolves a macro and a type apart, so the two can differ (a `type` alias, a glob import, the
/// hidden form written by hand): the decoder would then read the words of one enum as the variants of another, with
/// no error at all. This is a compile error at the parameter's type instead.
fn enum_copy_check(path: &syn::Path, variants: &[(syn::Ident, u32)]) -> TokenStream {
    let (idents, words): (Vec<&syn::Ident>, Vec<u32>) =
        variants.iter().map(|(ident, word)| (ident, *word)).unzip();
    quote_spanned! {path.span()=>
        const _: () = {
            #(::core::assert!(#path::#idents as ::core::primitive::u32 == #words);)*
            #[allow(dead_code)]
            const fn __gust_enum_variants(value: #path) {
                match value {
                    #(#path::#idents => {})*
                }
            }
        };
    }
}

/// A handle of the block that a batch stage reads or writes.
struct View {
    name: syn::Ident,
    /// 1 for a flat view, 2 for a row-major view indexed by a pair.
    rank: usize,
    /// The in-place target, or a scatter target (both are written and bound read-write).
    target: bool,
    /// A scatter target (slice s2sc).
    scatter: bool,
}

/// The name of the kernel scalar that holds the width of the 2-D view `name`.
fn width_name(name: &syn::Ident) -> syn::Ident {
    format_ident!("par_for_w_{}", name.unraw())
}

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

    fn output_element(&self, plan: &Plan) -> TokenStream {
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

/// The name a pattern of a closure parameter gives an axis: a plain identifier or `_`.
fn parameter_axis(pattern: &syn::Pat) -> syn::Result<syn::Pat> {
    match pattern {
        syn::Pat::Ident(ident)
            if ident.by_ref.is_none() && ident.mutability.is_none() && ident.subpat.is_none() =>
        {
            Ok(pattern.clone())
        }
        syn::Pat::Wild(_) => Ok(pattern.clone()),
        other => Err(form(
            other,
            "a stage's closure parameters are plain identifiers (or `_`): `|i|` or `|x, y|`",
        )),
    }
}

/// The root name of a place: `a` of `a`, `a[i]`, `a[i].x` and `(a)`.
fn root_name(expression: &syn::Expr) -> Option<&syn::Ident> {
    match expression {
        syn::Expr::Path(path) if path.qself.is_none() => path.path.get_ident(),
        syn::Expr::Index(index) => root_name(&index.expr),
        syn::Expr::Field(field) => root_name(&field.base),
        syn::Expr::Paren(paren) => root_name(&paren.expr),
        _ => None,
    }
}

/// Whether `expression` is exactly the path `name` (parentheses ignored).
fn is_name(expression: &syn::Expr, name: &syn::Ident) -> bool {
    match expression {
        syn::Expr::Paren(paren) => is_name(&paren.expr, name),
        syn::Expr::Path(path) if path.qself.is_none() => {
            path.path.get_ident().is_some_and(|ident| ident == name)
        }
        _ => false,
    }
}

/// The names that the body itself binds: a `let`, a `for`, a closure parameter and a `match` arm (a pattern), and the
/// items declared in it. Every scope counts as one, so a name is "unknown" only when nothing in the body ever binds it.
#[derive(Default)]
struct Bound(HashSet<String>);

impl<'ast> Visit<'ast> for Bound {
    fn visit_pat_ident(&mut self, pattern: &'ast syn::PatIdent) {
        self.0.insert(pattern.ident.unraw().to_string());
        syn::visit::visit_pat_ident(self, pattern);
    }

    fn visit_item_const(&mut self, item: &'ast syn::ItemConst) {
        self.0.insert(item.ident.unraw().to_string());
        syn::visit::visit_item_const(self, item);
    }

    fn visit_item_static(&mut self, item: &'ast syn::ItemStatic) {
        self.0.insert(item.ident.unraw().to_string());
        syn::visit::visit_item_static(self, item);
    }

    fn visit_item_fn(&mut self, item: &'ast syn::ItemFn) {
        self.0.insert(item.sig.ident.unraw().to_string());
        syn::visit::visit_item_fn(self, item);
    }
}

/// Reads the closure's tokens for the rules of the E10xx family; the first rule broken is the error.
struct Rules<'a> {
    /// The names of the captures, read-only (host slices and scalars).
    captures: &'a [syn::Ident],
    /// The names that are host slices (captures and the target): the views a body indexes.
    views: &'a [syn::Ident],
    /// The in-place target, when there is one.
    target: Option<&'a syn::Ident>,
    /// The closure's own index of an in-place stage.
    own: Option<&'a syn::Ident>,
    /// The scatter targets of the stage (slice s2sc): stored at one index each, never read.
    scatter: &'a [syn::Ident],
    /// The targets in `scatter` are atomic targets (slice s2sa): touched only through the atomic calls.
    atomic: bool,
    /// The atomic targets whose element is `i32`: `atomic_min` and `atomic_max` are for `u32`.
    signed: &'a [syn::Ident],
    /// The atomic targets some atomic call touched, in the order met.
    touched: Vec<syn::Ident>,
    /// The names a value path of the body may have: the closure's parameters, the list's entries and every name that a
    /// pattern or an item of the body binds.
    known: &'a HashSet<String>,
    error: Option<syn::Error>,
}

impl Rules<'_> {
    fn refuse(&mut self, code: Code, tokens: impl ToTokens, message: impl std::fmt::Display) {
        if self.error.is_none() {
            self.error = Some(diagnostics::error(code, tokens, message));
        }
    }

    fn is_capture(&self, name: &syn::Ident) -> bool {
        self.captures
            .iter()
            .any(|capture| capture.unraw() == name.unraw())
    }

    fn is_target(&self, name: &syn::Ident) -> bool {
        self.target
            .is_some_and(|target| target.unraw() == name.unraw())
    }

    fn is_view(&self, name: &syn::Ident) -> bool {
        self.views.iter().any(|view| view.unraw() == name.unraw())
    }

    fn is_scatter(&self, name: &syn::Ident) -> bool {
        self.scatter
            .iter()
            .any(|target| target.unraw() == name.unraw())
    }

    /// GUST-E1008 for a read of a scatter target, in any form.
    fn scatter_read(&mut self, name: &syn::Ident, tokens: impl ToTokens) {
        if self.atomic {
            self.refuse(
                Code::TaskInPlaceRead,
                tokens,
                format!(
                    "`{0}` is an atomic target: an atomic stage accumulates into it at places its rows compute, so a \
                     read of it at any index (or a binding of it to another name) would see a cell other rows are \
                     updating on the GPU while the CPU twin sees a settled one; touch it with `atomic_add`, \
                     `atomic_min` or `atomic_max` at `&mut {0}[place]` only, and read the counts in a later stage",
                    name.unraw()
                ),
            );
            return;
        }
        self.refuse(
            Code::TaskInPlaceRead,
            tokens,
            format!(
                "`{0}` is a scatter target: a scatter stage stores into it at places its rows compute, so a read of \
                 it at any index (or a binding of it to another name) would see a slot another row may be writing on \
                 the GPU while the CPU twin sees a settled one; store with `{0}[place] = value;` only, and read the \
                 data from another handle",
                name.unraw()
            ),
        );
    }

    /// GUST-E1027: a use of an atomic target other than the three atomic calls at `&mut target[place]`.
    fn atomic_use(&mut self, tokens: impl ToTokens, what: &str) {
        self.refuse(
            Code::BatchAtomicUse,
            tokens,
            format!(
                "{what}: an atomic target is touched only by `atomic_add` (`u32` or `i32` target), `atomic_min` and \
                 `atomic_max` (`u32` target), written `atomic_add(&mut target[place], value)`, as a statement or the \
                 initializer of a `let`; a plain store, a compound store, a field store, a borrow elsewhere, \
                 `atomic_exchange` and `atomic_compare_exchange` stay in a `#[gpu_module]` kernel"
            ),
        );
    }

    /// An atomic call whose first argument borrows an atomic target: the one form is `&mut target[place]` in `atomic_add`,
    /// `atomic_min` or `atomic_max`, with `atomic_min` and `atomic_max` on a `u32` target. The place and the other
    /// arguments are read as any expression.
    fn atomic_call(&mut self, call: &syn::ExprCall) {
        let Some(syn::Expr::Reference(borrow)) = call.args.first() else {
            return;
        };
        let function = match &*call.func {
            syn::Expr::Path(path) => path
                .path
                .get_ident()
                .map(|name| name.unraw().to_string())
                .unwrap_or_default(),
            _ => String::new(),
        };
        let mut place = &*borrow.expr;
        while let syn::Expr::Paren(paren) = place {
            place = &paren.expr;
        }
        let target = match place {
            syn::Expr::Index(index) => match &*index.expr {
                syn::Expr::Path(path) if path.qself.is_none() => path.path.get_ident(),
                _ => None,
            }
            .filter(|name| self.is_scatter(name)),
            _ => None,
        };
        let (Some(target), Some(_), syn::Expr::Index(index)) = (target, borrow.mutability, place)
        else {
            self.atomic_use(
                call,
                "an atomic call on a target that is not `&mut target[place]`",
            );
            return;
        };
        if matches!(
            function.as_str(),
            "atomic_exchange" | "atomic_compare_exchange"
        ) {
            self.atomic_use(call, &format!("`{function}` on an atomic target"));
            return;
        }
        if matches!(function.as_str(), "atomic_min" | "atomic_max")
            && self
                .signed
                .iter()
                .any(|name| name.unraw() == target.unraw())
        {
            self.atomic_use(
                call,
                &format!(
                    "`{function}` on `{}`, whose element is `i32` (the Slang atomic min and max take unsigned words)",
                    target.unraw()
                ),
            );
            return;
        }
        if !self
            .touched
            .iter()
            .any(|seen| seen.unraw() == target.unraw())
        {
            self.touched.push(target.clone());
        }
        self.visit_expr(&index.index);
        for argument in call.args.iter().skip(1) {
            self.visit_expr(argument);
        }
    }

    /// GUST-E1025: a store to a scatter target that is not `target[place] = value;`, or a second store on one path.
    fn scatter_store_form(&mut self, tokens: impl ToTokens, what: &str) {
        if self.atomic {
            self.atomic_use(tokens, &what.replace("scatter target", "atomic target"));
            return;
        }
        self.refuse(
            Code::BatchScatterStore,
            tokens,
            format!(
                "{what}: a scatter stage stores a whole element with `target[place] = value;`, once per target on any \
                 path, as a statement of its own (not in a loop or a closure, and not as a field, a compound \
                 assignment, a tuple index, a borrow or an atomic): a place stored twice would be one the check cannot \
                 prove distinct"
            ),
        );
    }

    /// The scatter target that `place` stores to as `target[index]`, when it is exactly that.
    fn scatter_store<'p>(&self, place: &'p syn::Expr) -> Option<(&'p syn::Ident, &'p syn::Expr)> {
        let mut place = place;
        while let syn::Expr::Paren(paren) = place {
            place = &paren.expr;
        }
        let syn::Expr::Index(index) = place else {
            return None;
        };
        let mut base = &*index.expr;
        while let syn::Expr::Paren(paren) = base {
            base = &paren.expr;
        }
        let syn::Expr::Path(path) = base else {
            return None;
        };
        let name = path.path.get_ident().filter(|_| path.qself.is_none())?;
        self.is_scatter(name).then_some((name, &*index.index))
    }

    /// A value path of the body. A single name that is not a parameter, a capture or a local is a capture the list does
    /// not have: the kernel sees nothing of the call site, so the entry is the only way to name it.
    fn used(&mut self, path: &syn::ExprPath, indexed: bool) {
        let Some(ident) = path.path.get_ident().filter(|_| path.qself.is_none()) else {
            return;
        };
        let name = ident.unraw().to_string();
        if self.known.contains(&name)
            || matches!(name.as_str(), "self" | "Self" | "super" | "crate")
        {
            return;
        }
        // What the body does with the name tells the form: an index use is a host slice, any other use a scalar.
        let entry = if indexed {
            format!(
                "write the entry `{name}: &[f32]` for a host slice (with the element type of `{name}` in place of `f32`)"
            )
        } else {
            format!(
                "write the entry `{name}: f32` for a scalar (with the type of `{name}`, `u32`, `i32`, `f32` or `bool`, \
                 in place of `f32`)"
            )
        };
        self.refuse(
            Code::TaskCapture,
            ident,
            format!(
                "`{name}` is used in the body, but a stage sees only its parameters and the entries of its capture \
                 list: {entry}"
            ),
        );
    }

    /// A binding (a `let`, a `match` or `if let` scrutinee) of a bare view or target name in an in-place body: the new
    /// name would index the target where E1008 cannot see it (`let d = data; d[i + 1u32] = 0.0;`).
    fn aliased(&mut self, value: &syn::Expr) {
        if self.target.is_none() {
            return;
        }
        let mut value = value;
        while let syn::Expr::Paren(paren) = value {
            value = &paren.expr;
        }
        let syn::Expr::Path(path) = value else {
            return;
        };
        if let Some(name) = path
            .path
            .get_ident()
            .filter(|name| path.qself.is_none() && self.is_view(name))
        {
            self.refuse(
                Code::TaskInPlaceRead,
                value,
                format!(
                    "an in-place stage does not bind `{0}` to another name: a read or a write through the alias would \
                     reach `{0}` at an index the check cannot see, so the GPU and the CPU twin could differ; index \
                     `{0}` itself",
                    name.unraw()
                ),
            );
        }
    }

    /// An assignment (or a compound one) to `place`.
    fn written(&mut self, place: &syn::Expr) {
        if let Some(name) = root_name(place).filter(|name| self.is_capture(name)) {
            self.refuse(
                Code::TaskWrite,
                place,
                format!(
                    "`{}` is a capture, and a stage's captures are read-only; only an in-place stage writes, and only \
                     its target (`gpu_task!(&mut target, [target: &mut [T]], |i| {{ .. }})`)",
                    name.unraw()
                ),
            );
        }
    }
}

impl<'ast> Visit<'ast> for Rules<'_> {
    fn visit_pat_ident(&mut self, pattern: &'ast syn::PatIdent) {
        if let Some(own) = self.own.filter(|own| own.unraw() == pattern.ident.unraw()) {
            self.refuse(
                Code::TaskInPlaceRead,
                &pattern.ident,
                format!(
                    "an in-place stage's own index `{0}` is not bound again in its body (a `let`, a `for`, a closure \
                     parameter or a `match` arm named `{0}`): a read or a write of its target at a shifted index \
                     would hide behind the name, so the GPU and the CPU twin would differ; give the new value another \
                     name and index the target with `{0}`",
                    own.unraw()
                ),
            );
        }
        syn::visit::visit_pat_ident(self, pattern);
    }

    fn visit_local(&mut self, local: &'ast syn::Local) {
        if let Some(init) = &local.init {
            self.aliased(&init.expr);
        }
        syn::visit::visit_local(self, local);
    }

    fn visit_expr(&mut self, expression: &'ast syn::Expr) {
        match expression {
            syn::Expr::Match(matched) => self.aliased(&matched.expr),
            syn::Expr::Let(binding) => self.aliased(&binding.expr),
            _ => {}
        }
        // The atomic calls of an atomic stage (slice s2sa) are the one way to touch its targets.
        if self.atomic
            && let syn::Expr::Call(call) = expression
            && is_atomic_call(call)
            && matches!(call.args.first(), Some(syn::Expr::Reference(borrow))
                if root_name(&borrow.expr).is_some_and(|name| self.is_scatter(name)))
        {
            self.atomic_call(call);
            return;
        }
        // The stores of a scatter stage (slice s2sc): `target[place] = value;` is the one form, and what is inside it
        // (the place and the value) is read as any expression.
        if let syn::Expr::Assign(assign) = expression
            && root_name(&assign.left).is_some_and(|name| self.is_scatter(name))
        {
            if self.atomic {
                self.atomic_use(&assign.left, "a store to an atomic target");
                return;
            }
            match self.scatter_store(&assign.left) {
                Some((_, place)) => {
                    let mut at = place;
                    while let syn::Expr::Paren(paren) = at {
                        at = &paren.expr;
                    }
                    if matches!(at, syn::Expr::Tuple(_)) {
                        self.scatter_store_form(
                            place,
                            "a scatter target is a flat view and a tuple is no place",
                        );
                    }
                    self.visit_expr(place);
                    self.visit_expr(&assign.right);
                }
                None => self.scatter_store_form(
                    &assign.left,
                    "a field or a nested place of a scatter target is stored",
                ),
            }
            return;
        }
        match expression {
            syn::Expr::Binary(binary)
                if is_compound_assignment(&binary.op)
                    && root_name(&binary.left).is_some_and(|name| self.is_scatter(name)) =>
            {
                self.scatter_store_form(&binary.left, "a compound assignment to a scatter target");
                return;
            }
            syn::Expr::Reference(reference)
                if reference.mutability.is_some()
                    && root_name(&reference.expr).is_some_and(|name| self.is_scatter(name)) =>
            {
                self.scatter_store_form(reference, "a borrow of a scatter target");
                return;
            }
            _ => {}
        }
        match expression {
            // The callee of a call is a function of the dialect, not a value: only its arguments are names used.
            syn::Expr::Call(call) if matches!(&*call.func, syn::Expr::Path(_)) => {
                for argument in &call.args {
                    self.visit_expr(argument);
                }
                return;
            }
            syn::Expr::Path(path) => {
                if let Some(name) = path
                    .path
                    .get_ident()
                    .filter(|name| path.qself.is_none() && self.is_scatter(name))
                {
                    self.scatter_read(name, path);
                } else {
                    self.used(path, false);
                }
            }
            syn::Expr::Assign(assign) => self.written(&assign.left),
            syn::Expr::Binary(binary) if is_compound_assignment(&binary.op) => {
                self.written(&binary.left);
            }
            syn::Expr::Reference(reference) if reference.mutability.is_some() => {
                let on_target = root_name(&reference.expr).is_some_and(|name| self.is_target(name));
                if !on_target {
                    self.refuse(
                        Code::TaskWrite,
                        reference,
                        "`&mut` is for the stage's own target only; a stage's captures are read-only and it has no \
                         other place to borrow mutably",
                    );
                }
            }
            syn::Expr::Index(index) => {
                // `a[..]` of a name nothing binds: the slice form is the entry to write.
                let mut base = &*index.expr;
                while let syn::Expr::Paren(paren) = base {
                    base = &paren.expr;
                }
                if let syn::Expr::Path(path) = base {
                    self.used(path, true);
                }
                if let Some(name) = root_name(&index.expr).filter(|name| self.is_view(name)) {
                    let mut at = &*index.index;
                    while let syn::Expr::Paren(paren) = at {
                        at = &paren.expr;
                    }
                    if matches!(at, syn::Expr::Tuple(_)) {
                        self.refuse(
                            Code::TaskIndexRank,
                            &index.index,
                            format!(
                                "`{}` is a host slice, a flat view of rank 1: index it with one index, `{}[i]` (a \
                                 view of rank 2 is a stage's result, which a later slice lets a stage read)",
                                name.unraw(),
                                name.unraw()
                            ),
                        );
                    } else if self.is_target(name) && !self.own.is_some_and(|own| is_name(at, own))
                    {
                        self.refuse(
                            Code::TaskInPlaceRead,
                            &index.index,
                            format!(
                                "an in-place stage reads or writes its target `{0}` only at its own index (`{0}[{1}]`): \
                                 another element may be mid-write on the GPU while the CPU twin reads a settled \
                                 value, so the two would differ; read a neighbour from a second buffer",
                                name.unraw(),
                                self.own.map_or_else(String::new, |own| own.unraw().to_string()),
                            ),
                        );
                    }
                }
            }
            _ => {}
        }
        syn::visit::visit_expr(self, expression);
    }
}

/// The first store to one of `targets` inside `expression` (`target[..] = ..`), as an expression.
fn first_store(targets: &[syn::Ident], expression: &syn::Expr) -> Option<syn::Expr> {
    struct Stores<'a> {
        targets: &'a [syn::Ident],
        found: Option<syn::Expr>,
    }
    impl<'ast> Visit<'ast> for Stores<'_> {
        fn visit_expr(&mut self, expression: &'ast syn::Expr) {
            if self.found.is_some() {
                return;
            }
            if let syn::Expr::Assign(assign) = expression
                && root_name(&assign.left).is_some_and(|name| {
                    self.targets
                        .iter()
                        .any(|target| target.unraw() == name.unraw())
                })
            {
                self.found = Some(expression.clone());
                return;
            }
            syn::visit::visit_expr(self, expression);
        }
    }
    let mut stores = Stores {
        targets,
        found: None,
    };
    stores.visit_expr(expression);
    stores.found
}

/// The path analysis of a scatter stage's body (slice s2sc): on every path through the body each target is stored at
/// most once, by a statement of its own. A path may store any subset of the targets, or none; a store in a loop, a
/// closure or the middle of another expression is refused, because the analysis could not count it.
struct ScatterPaths<'a> {
    targets: &'a [syn::Ident],
    /// Per target: some path stores it.
    ever: Vec<bool>,
}

impl ScatterPaths<'_> {
    fn none(&self) -> Vec<bool> {
        vec![false; self.targets.len()]
    }

    fn index_of(&self, name: &syn::Ident) -> Option<usize> {
        self.targets
            .iter()
            .position(|target| target.unraw() == name.unraw())
    }

    /// An error when `expression` holds a store: the store is not a statement of the path the analysis can count.
    fn nested(&self, expression: &syn::Expr, what: &str) -> syn::Result<()> {
        match first_store(self.targets, expression) {
            Some(found) => Err(diagnostics::error(
                Code::BatchScatterStore,
                found,
                format!(
                    "a store to a scatter target inside {what}: the check counts one store per target on each path, \
                     so a store is a statement of its own (`target[place] = value;`), in the body or in the branches \
                     of an `if`, never in a loop, a closure or inside another expression"
                ),
            )),
            None => Ok(()),
        }
    }

    /// The targets a block stores on one path through it; a second store to one target is an error.
    fn block(&mut self, statements: &[syn::Stmt]) -> syn::Result<Vec<bool>> {
        let mut seen = self.none();
        for statement in statements {
            let here = self.statement(statement)?;
            for (index, stored) in here.into_iter().enumerate() {
                if stored && seen[index] {
                    return Err(diagnostics::error(
                        Code::BatchScatterStore,
                        statement,
                        format!(
                            "the scatter target `{}` is stored twice on one path: a stage stores each target at most \
                             once per row, because the check can only promise that no two rows share a slot, not \
                             that one row does not overwrite itself; store once, or store on different branches of an \
                             `if`",
                            self.targets[index].unraw()
                        ),
                    ));
                }
                seen[index] |= stored;
            }
        }
        Ok(seen)
    }

    fn statement(&mut self, statement: &syn::Stmt) -> syn::Result<Vec<bool>> {
        match statement {
            syn::Stmt::Local(local) => {
                if let Some(init) = &local.init {
                    self.nested(&init.expr, "a `let`")?;
                    if let Some((_, diverge)) = &init.diverge {
                        self.nested(diverge, "a `let .. else`")?;
                    }
                }
                Ok(self.none())
            }
            syn::Stmt::Item(_) | syn::Stmt::Macro(_) => Ok(self.none()),
            syn::Stmt::Expr(expression, _) => self.expression(expression),
        }
    }

    fn expression(&mut self, expression: &syn::Expr) -> syn::Result<Vec<bool>> {
        match expression {
            syn::Expr::Assign(assign) => {
                match root_name(&assign.left).and_then(|name| self.index_of(name)) {
                    Some(index) => {
                        self.nested(&assign.right, "the value of a store")?;
                        if let syn::Expr::Index(place) = &*assign.left {
                            self.nested(&place.index, "the place of a store")?;
                        }
                        self.ever[index] = true;
                        let mut stored = self.none();
                        stored[index] = true;
                        Ok(stored)
                    }
                    None => {
                        self.nested(expression, "an assignment")?;
                        Ok(self.none())
                    }
                }
            }
            syn::Expr::If(branch) => {
                self.nested(&branch.cond, "the condition of an `if`")?;
                let then = self.block(&branch.then_branch.stmts)?;
                let other = match &branch.else_branch {
                    Some((_, other)) => self.expression(other)?,
                    None => self.none(),
                };
                Ok(then
                    .into_iter()
                    .zip(other)
                    .map(|(then, other)| then || other)
                    .collect())
            }
            syn::Expr::Block(block) => self.block(&block.block.stmts),
            syn::Expr::Unsafe(block) => self.block(&block.block.stmts),
            other => {
                self.nested(other, "this expression")?;
                Ok(self.none())
            }
        }
    }
}

/// The path analysis over a scatter stage's body, then the rule that every declared target is stored on some path.
fn check_scatter_paths(
    targets: &[syn::Ident],
    statements: &[syn::Stmt],
    tail: Option<&syn::Expr>,
) -> syn::Result<()> {
    let mut paths = ScatterPaths {
        targets,
        ever: vec![false; targets.len()],
    };
    paths.block(statements)?;
    if let Some(tail) = tail {
        paths.expression(tail)?;
    }
    for (target, stored) in targets.iter().zip(&paths.ever) {
        if !stored {
            return Err(diagnostics::error(
                Code::BatchScatterForm,
                target,
                format!(
                    "`{0}` is a scatter target, and no path of the body stores into it (`{0}[place] = value;`): a \
                     handle the stage never writes is a read (`gpu_task!(.., |i| {{ .. {0}[i] .. }})`) or no part of \
                     the stage",
                    target.unraw()
                ),
            ));
        }
    }
    Ok(())
}

/// A call of one of the dialect's atomic operations (`atomic_add(&mut t[i], ..)`).
fn is_atomic_call(call: &syn::ExprCall) -> bool {
    matches!(&*call.func, syn::Expr::Path(path) if path.path.get_ident().is_some_and(|name| matches!(
        name.unraw().to_string().as_str(),
        "atomic_add" | "atomic_min" | "atomic_max" | "atomic_exchange" | "atomic_compare_exchange"
    )))
}

fn is_compound_assignment(op: &syn::BinOp) -> bool {
    matches!(
        op,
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
    )
}

/// GUST-E1004: a `bool` as the element of a stage of a batch. `what` names the thing that has it.
fn bool_element(tokens: impl ToTokens, what: &str) -> syn::Error {
    diagnostics::error(
        Code::BatchElementBool,
        tokens,
        format!(
            "{what} has `bool` as its element, and a buffer holds a `bool` as a `u32` word: use `u32` (`0` and `1`); a \
             `#[derive(GpuEnum)]` enum is a parameter type or an element of a batch (`b.param::<Mode>(..)`, \
             `b.input::<Mode>(..)`), which a `bool` is not"
        ),
    )
}

/// What the list's entry `name: ty` is: checked for the forms a stage takes, with the codes of this slice. A capture is
/// a host slice `&[T]` of a buffer element type, or a scalar `u32`, `i32`, `f32` or `bool`; `&mut [T]` is the in-place
/// target's entry only. In a stage of a batch (`batch`) a `bool` element is GUST-E1004 where a stand-alone stage has
/// GUST-E1002.
fn check_entry(
    entry: &RawBinding,
    target: Option<&syn::Ident>,
    scatter: &[syn::Ident],
    batch: bool,
    structs: &[StructElement],
) -> syn::Result<()> {
    let name = entry.name.unraw().to_string();
    let write = |element: &str| format!("`{name}: &[{element}]`");
    match &entry.ty {
        syn::Type::Reference(reference) => match reference.elem.as_ref() {
            syn::Type::Slice(slice) => {
                let is_target = target.is_some_and(|target| target.unraw() == entry.name.unraw())
                    || scatter
                        .iter()
                        .any(|name| name.unraw() == entry.name.unraw());
                if reference.mutability.is_some() && !is_target {
                    return Err(diagnostics::error(
                        Code::TaskWrite,
                        &entry.ty,
                        format!(
                            "`{name}` is a `&mut [T]` host slice, and a stage's captures are read-only: write \
                             `{name}: &[T]`, or make `{name}` the target of an in-place stage with \
                             `gpu_task!(&mut {name}, ..)`"
                        ),
                    ));
                }
                // A struct of the user's the block's derive handed over (D279).
                if matches!(&*slice.elem, syn::Type::Path(path) if path.qself.is_none()
                    && path.path.get_ident().is_some_and(|ident| structs.iter().any(|found| found.name == *ident)))
                {
                    return Ok(());
                }
                match element_types(&slice.elem) {
                    Ok(types) if !types.boolean => Ok(()),
                    Ok(_) if batch => Err(bool_element(&slice.elem, &format!("`{name}`"))),
                    Ok(_) => Err(diagnostics::error(
                        Code::TaskCapture,
                        &slice.elem,
                        format!(
                            "`{name}` is a `bool` slice, and a buffer holds `u32` words: write {}",
                            write("u32")
                        ),
                    )),
                    Err(ElementReject::ThreeWide(_)) => Ok(()),
                    Err(ElementReject::Unsupported) => Err(diagnostics::error(
                        Code::TaskCapture,
                        &slice.elem,
                        format!(
                            "the macro cannot see an element type it can use for `{name}`: write the list entry as \
                             {} with a buffer element type (`f32`, `i32`, `u32`, `Vec2`, `Vec4`, `IVec2`, `IVec4`, \
                             `UVec2`, `UVec4`, `Mat2` or `Mat4`)",
                            write("f32")
                        ),
                    )),
                }
            }
            syn::Type::Path(path)
                if path
                    .path
                    .segments
                    .last()
                    .is_some_and(|segment| segment.ident == "GpuVec") =>
            {
                Err(form(
                    &entry.ty,
                    format!(
                        "`{name}` is a `GpuVec`: a free task captures host slices (`&[T]`) and scalars; a resident \
                         buffer arrives with the batch"
                    ),
                ))
            }
            _ => Err(diagnostics::error(
                Code::TaskCapture,
                &entry.ty,
                format!(
                    "the macro cannot see an element type for `{name}`: write the list entry as {} (a slice, not a \
                     `Vec` or an array)",
                    write("f32")
                ),
            )),
        },
        syn::Type::Path(path)
            if path.qself.is_none()
                && path.path.get_ident().is_some_and(|ident| {
                    matches!(
                        ident.unraw().to_string().as_str(),
                        "u32" | "uint" | "i32" | "int" | "f32" | "float" | "bool"
                    )
                }) =>
        {
            Ok(())
        }
        other => Err(diagnostics::error(
            Code::TaskCapture,
            other,
            format!(
                "the macro cannot see what `{name}` is: write the list entry as a host slice {} or a scalar \
                 (`{name}: u32`, `i32`, `f32` or `bool`)",
                write("f32")
            ),
        )),
    }
}

/// GUST-E1024 for the form of a scatter stage (slice s2sc), GUST-E1026 for the form of an atomic stage (slice s2sa).
fn scatter_form(
    atomic: bool,
    tokens: impl ToTokens,
    message: impl std::fmt::Display,
) -> syn::Error {
    let code = if atomic {
        Code::BatchAtomicForm
    } else {
        Code::BatchScatterForm
    };
    diagnostics::error(code, tokens, message)
}

/// The names of a `scatter(&mut a, &mut b)` or `atomic(&mut a, &mut b)` clause: each entry is `&mut name`, a name once,
/// and the clause is in a stage of a batch that has no result, no in-place target and no 2-D closure.
fn scatter_names(
    keyword: &syn::Ident,
    entries: &[syn::Expr],
    batch: bool,
    shape: &syn::Expr,
    closure: &syn::ExprClosure,
    options: &Options,
) -> syn::Result<Vec<syn::Ident>> {
    let atomic = keyword == "atomic";
    let word = keyword.unraw().to_string();
    if !batch {
        return Err(scatter_form(
            atomic,
            keyword,
            format!(
                "`{word}(..)` is a clause of a stage of a `gpu_batch!`: its targets are handles of the block, and a \
                 stage that runs alone has host slices and a result to read back"
            ),
        ));
    }
    if entries.is_empty() {
        return Err(scatter_form(
            atomic,
            keyword,
            format!("`{word}()` names the handles the rows write into: `{word}(&mut out)`"),
        ));
    }
    if keyword == "deferred" && entries.len() > 1 {
        return Err(scatter_form(
            atomic,
            &entries[1],
            "one target per writer in this release: `deferred(..)` names one handle, and a second target has a \
             writer stage of its own",
        ));
    }
    if matches!(shape, syn::Expr::Reference(reference) if reference.mutability.is_some()) {
        return Err(scatter_form(
            atomic,
            shape,
            format!(
                "a {word} stage's extent is its rows (`gpu_task!(count, {word}(&mut out), |i| {{ .. }})`), not a \
                 target's own length: `&mut target` as the shape is the in-place form"
            ),
        ));
    }
    if !matches!(closure.output, syn::ReturnType::Default) {
        return Err(scatter_form(
            atomic,
            &closure.output,
            format!(
                "a {word} stage has no result of its own (its results are what it writes into its targets): drop the \
                 `-> T`"
            ),
        ));
    }
    if closure.inputs.len() != 1 {
        return Err(scatter_form(
            atomic,
            &closure.inputs,
            format!(
                "a {word} stage is 1-D in this release (`|i| {{ .. }}`): its rows are numbered by one index"
            ),
        ));
    }
    let mut names: Vec<syn::Ident> = Vec::new();
    for entry in entries {
        let name = match entry {
            syn::Expr::Reference(reference) if reference.mutability.is_some() => {
                match &*reference.expr {
                    syn::Expr::Path(path) if path.qself.is_none() => path.path.get_ident(),
                    _ => None,
                }
            }
            _ => None,
        };
        let Some(name) = name else {
            return Err(scatter_form(
                atomic,
                entry,
                format!(
                    "an entry of `{word}(..)` is `&mut name`, with `name` a handle of the block"
                ),
            ));
        };
        if names.iter().any(|seen| seen.unraw() == name.unraw()) {
            return Err(scatter_form(
                atomic,
                name,
                format!(
                    "`{}` is named twice in `{word}(..)`: a target is listed once",
                    name.unraw()
                ),
            ));
        }
        if options
            .count
            .as_ref()
            .is_some_and(|count| count.unraw() == name.unraw())
        {
            return Err(scatter_form(
                atomic,
                name,
                format!(
                    "`{}` is the stage's count, and a stage cannot write into the count that sizes it",
                    name.unraw()
                ),
            ));
        }
        names.push(name.clone());
    }
    Ok(names)
}

/// A refusal of the form of a deferred writer's body that the scatter checks raise (they run first and unchanged),
/// under the codes of the deferred clause: a store or a read of the target that the writer does not allow is
/// GUST-E1029, any other form is GUST-E1028.
fn as_deferred(error: syn::Error) -> syn::Error {
    let text = error.to_string();
    let mapped = [
        (Code::BatchScatterStore, Code::BatchDeferUse),
        (Code::TaskInPlaceRead, Code::BatchDeferUse),
        (Code::BatchScatterForm, Code::BatchDeferForm),
    ]
    .into_iter()
    .find_map(|(from, to)| {
        text.strip_prefix(&format!("[{}] ", from.text()))
            .map(|rest| (to, rest.to_owned()))
    });
    match mapped {
        // The scatter checks speak of a scatter target and stage: the author wrote a deferred writer.
        Some((code, rest)) => diagnostics::error_at(
            code,
            error.span(),
            rest.replace("scatter target", "deferred target")
                .replace("scatter stage", "deferred writer"),
        ),
        None => error,
    }
}

/// Everything the macro makes of the call, or the first error.
fn plan_of(input: Input, profile: Profile) -> syn::Result<Plan> {
    let Input {
        batch,
        options,
        shape,
        scatter,
        list,
        closure,
        second: _,
    } = input;
    let atomic = matches!(&scatter, Some((keyword, _)) if keyword == "atomic");
    let deferred_clause = matches!(&scatter, Some((keyword, _)) if keyword == "deferred");
    let sync_role = batch.as_ref().is_some_and(|clause| clause.sync);
    let scatter: Vec<syn::Ident> = match &scatter {
        Some((keyword, entries)) => scatter_names(
            keyword,
            entries,
            batch.is_some(),
            &shape,
            &closure,
            &options,
        )
        .map_err(|error| {
            if deferred_clause {
                as_deferred(error)
            } else {
                error
            }
        })?,
        None => Vec::new(),
    };
    if options.descriptor {
        return Err(form(&shape, "`descriptor;` is not a clause of `gpu_task!`"));
    }
    if let (Some(device), Some(_)) = (&options.on, &batch) {
        return Err(diagnostics::error(
            Code::BatchForm,
            device,
            "a stage of a batch runs on the batch's device: `on(..)` goes on the `gpu_batch!`",
        ));
    }
    // The closure: no `move`, `async`, `const` or `static`; one or two plain parameters.
    if closure.asyncness.is_some()
        || closure.constness.is_some()
        || closure.movability.is_some()
        || closure.capture.is_some()
        || closure.lifetimes.is_some()
    {
        return Err(form(
            &closure,
            "a stage's closure is a plain closure: no `move`, `async`, `const` or `static`",
        ));
    }
    let parameters = closure
        .inputs
        .iter()
        .map(parameter_axis)
        .collect::<syn::Result<Vec<_>>>()?;
    let rank = parameters.len();
    if !(1..=2).contains(&rank) {
        return Err(form(
            &closure.inputs,
            "a stage has one closure parameter (`|i|`, 1-D) or two (`|x, y|`, 2-D)",
        ));
    }
    let pattern: syn::Pat = if rank == 1 {
        parameters[0].clone()
    } else {
        let (x, y) = (&parameters[0], &parameters[1]);
        syn::parse_quote!((#x, #y))
    };

    // Free stage or in place.
    let target = match &shape {
        syn::Expr::Reference(reference) if reference.mutability.is_some() => {
            let place = (*reference.expr).clone();
            let Some(name) = root_name(&place).filter(|_| matches!(place, syn::Expr::Path(_)))
            else {
                return Err(form(
                    reference,
                    "the in-place form is `gpu_task!(&mut target, [..], |i| { .. })`, with the target a variable",
                ));
            };
            Some((name.clone(), place))
        }
        _ => None,
    };
    let result = match (&closure.output, &target) {
        (syn::ReturnType::Type(_, ty), None) => Some((**ty).clone()),
        (syn::ReturnType::Default, None) if !scatter.is_empty() => None,
        (syn::ReturnType::Default, None) => {
            return Err(form(
                &closure,
                "a stage names its result type, as in `|i| -> f32 { .. }`; a stage that writes its own target \
                 takes `&mut target` as its shape instead",
            ));
        }
        (syn::ReturnType::Type(..), Some(_)) => {
            return Err(form(
                &closure.output,
                "an in-place stage has no result type: its result is its target",
            ));
        }
        (syn::ReturnType::Default, Some(_)) => None,
    };
    if target.is_some() && rank != 1 {
        return Err(form(
            &closure.inputs,
            "an in-place stage is 1-D in this release (`|i| { .. }`): a 2-D stage names its shape and its result type",
        ));
    }
    let extent = if target.is_some() {
        Extent::Target
    } else {
        match (&shape, rank) {
            (syn::Expr::Tuple(_), 1) => {
                return Err(form(
                    &shape,
                    "a 1-D stage's shape is one extent; write `|x, y|` for a 2-D stage",
                ));
            }
            (syn::Expr::Tuple(tuple), 2) if tuple.elems.len() != 2 => {
                return Err(form(
                    &shape,
                    "a 2-D stage's shape is a pair `(width, height)`",
                ));
            }
            (syn::Expr::Lit(_), 2) => {
                return Err(form(
                    &shape,
                    "a 2-D stage's shape is a pair `(width, height)`; write `|i|` for a 1-D stage",
                ));
            }
            _ => Extent::Shape(Box::new(shape.clone())),
        }
    };

    // The body: a block; a free stage ends with its result expression.
    let syn::Expr::Block(block) = *closure.body.clone() else {
        return Err(form(
            &closure.body,
            "the body of a stage is a block: `|i| -> T { .. }`",
        ));
    };
    let mut stmts = block.block.stmts;
    let mut tail = if result.is_some() {
        match stmts.pop() {
            Some(syn::Stmt::Expr(expression, None)) => Some(expression),
            _ => {
                return Err(diagnostics::error_at(
                    Code::TaskForm,
                    block.block.brace_token.span.join(),
                    "a stage's body ends with its result expression, without a `;`",
                ));
            }
        }
    } else {
        None
    };

    // A deferred target holds a number, an enum or a struct of the batch: the element as the block spells it.
    let deferred_element: Option<syn::Type> = deferred_clause
        .then(|| {
            scatter
                .first()
                .and_then(|target| list.iter().find(|entry| entry.name == *target))
                .and_then(|entry| match &entry.ty {
                    syn::Type::Reference(reference) => {
                        type_argument(&reference.elem, "Stage").cloned()
                    }
                    _ => None,
                })
        })
        .flatten();
    let mut deferred_structs: Vec<syn::Item> = Vec::new();
    if deferred_clause {
        let element = deferred_element.as_ref();
        let number = element.is_some_and(|ty| {
            matches!(ty, syn::Type::Path(path) if path.qself.is_none()
                && path.path.get_ident().is_some_and(|ident| ident == "u32" || ident == "i32" || ident == "f32"))
        });
        let definition = element.zip(batch.as_ref()).and_then(|(ty, clause)| {
            struct_named(&clause.structs, ty).map(|(_, definition)| definition.clone())
        });
        // An enum element travels as its word (the word views and the word-0 rule of `lower_batch`); the hidden sync
        // clause is handed the enum's definition like a struct's.
        let enumeration = element
            .zip(batch.as_ref())
            .and_then(|(ty, clause)| enum_named(&clause.enums, ty).map(|(_, found)| found.clone()));
        if !number && definition.is_none() && enumeration.is_none() {
            return Err(diagnostics::error(
                Code::BatchDeferForm,
                &shape,
                "a deferred target holds `u32`, `i32`, `f32`, an enum or a struct of the batch in this release, and the \
                 clause names a handle of the block that was declared with `b.deferred::<T, LastWriter>(n)`",
            ));
        }
        deferred_structs.extend(definition.map(syn::Item::Struct));
        deferred_structs.extend(enumeration.map(syn::Item::Enum));
    }
    // A stage of a batch: its handles, parameters and the body lowered to what the kernel sees.
    let mut result = result;
    let (list, batch) = match batch {
        Some(clause) => {
            // What the stage does to its buffers, read from the body as written: the lowering below turns a 2-D index
            // into a flat one, which hides the own index.
            let views: Vec<syn::Ident> = list
                .iter()
                .filter(|entry| is_view_type(&entry.ty))
                .map(|entry| entry.name.clone())
                .collect();
            let facts = crate::fusion::stage_facts(
                &closure,
                &crate::fusion::StageUse {
                    views: &views,
                    target: target.as_ref().map(|(name, _)| name),
                    scatter: &scatter,
                    atomic,
                    deferred: deferred_clause,
                    count: options.count.as_ref(),
                },
            );
            // The writer's result type is its element, so that a struct is declared and bound like a struct result.
            let writer_result = if deferred_clause && !sync_role {
                deferred_element.as_ref()
            } else {
                result.as_ref()
            };
            let mut lowered = lower_batch(
                clause,
                list,
                writer_result,
                &scatter,
                &mut stmts,
                &mut tail,
                facts,
            )?;
            if deferred_clause && !sync_role {
                // The writer's kernel binds the bins' `win` under the target's name, and stores its row values in its
                // result buffer.
                if let Some(entry) = lowered
                    .list
                    .iter_mut()
                    .find(|entry| scatter.first().is_some_and(|target| *target == entry.name))
                {
                    entry.ty = syn::parse_quote!(&mut [u32]);
                }
                result.clone_from(&deferred_element);
            }
            if let Some(word) = lowered.result {
                result = Some(word);
            }
            (lowered.list, Some(lowered.stage))
        }
        None => (list, None),
    };

    if let Some(batch) = &batch {
        for name in &scatter {
            if !batch
                .views
                .iter()
                .any(|view| view.scatter && view.name == *name)
            {
                return Err(scatter_form(
                    atomic,
                    name,
                    format!(
                        "`{}` is not a handle of the block (`b.input::<T>(..)` or the result of a stage): {} target is \
                         one",
                        name.unraw(),
                        if atomic { "an atomic" } else { "a scatter" }
                    ),
                ));
            }
        }
    }

    // A counted stage (D278): the forms the first slice takes.
    if let Some(count) = &options.count {
        check_count(count, &options, batch.as_ref(), &list, rank)?;
    }

    // The list: each entry is a form this slice takes; an in-place target has its `&mut [T]` entry.
    let target_name = target.as_ref().map(|(name, _)| name);
    let structs: Vec<StructElement> = batch
        .as_ref()
        .map_or_else(Vec::new, |batch| batch.struct_elements.clone());
    for entry in &list {
        check_entry(entry, target_name, &scatter, batch.is_some(), &structs)?;
    }
    if let Some((name, _)) = &target {
        let entry = list.iter().find(|entry| entry.name.unraw() == name.unraw());
        let Some(entry) = entry else {
            let n = name.unraw().to_string();
            return Err(diagnostics::error(
                Code::TaskCapture,
                name,
                format!(
                    "the in-place target `{n}` has no entry in the list, so the macro cannot see its element \
                     type: write `{n}: &mut [f32]` (with the element type of `{n}`) in the capture list"
                ),
            ));
        };
        if !matches!(&entry.ty, syn::Type::Reference(reference) if reference.mutability.is_some()) {
            let n = name.unraw().to_string();
            return Err(diagnostics::error(
                Code::TaskCapture,
                &entry.ty,
                format!(
                    "the in-place target's entry is `{n}: &mut [T]`, which is how the stage may write it"
                ),
            ));
        }
    }

    // The rules of the body.
    let captures: Vec<syn::Ident> = list
        .iter()
        .filter(|entry| target_name.is_none_or(|target| target.unraw() != entry.name.unraw()))
        .filter(|entry| {
            !scatter
                .iter()
                .any(|name| name.unraw() == entry.name.unraw())
        })
        .map(|entry| entry.name.clone())
        .collect();
    let views: Vec<syn::Ident> = list
        .iter()
        .filter(|entry| matches!(entry.ty, syn::Type::Reference(_)))
        .map(|entry| entry.name.clone())
        .collect();
    let own = match (&target, &parameters[0]) {
        (Some(_), syn::Pat::Ident(ident)) => Some(&ident.ident),
        _ => None,
    };
    let mut known = Bound::default();
    for statement in &stmts {
        known.visit_stmt(statement);
    }
    if let Some(tail) = &tail {
        known.visit_expr(tail);
    }
    let mut known = known.0;
    known.extend(list.iter().map(|entry| entry.name.unraw().to_string()));
    known.extend(parameters.iter().filter_map(|axis| match axis {
        syn::Pat::Ident(ident) => Some(ident.ident.unraw().to_string()),
        _ => None,
    }));
    // The element of each atomic target (slice s2sa) is `u32` or `i32`; the stage says so before the validator does.
    let mut signed: Vec<syn::Ident> = Vec::new();
    if atomic {
        for name in &scatter {
            let element = list
                .iter()
                .find(|entry| entry.name.unraw() == name.unraw())
                .and_then(|entry| match &entry.ty {
                    syn::Type::Reference(reference) => match &*reference.elem {
                        syn::Type::Slice(slice) => Some(slice.elem.to_token_stream().to_string()),
                        _ => None,
                    },
                    _ => None,
                });
            match element.as_deref() {
                Some("u32") => {}
                Some("i32") => signed.push(name.clone()),
                other => {
                    return Err(scatter_form(
                        true,
                        name,
                        format!(
                            "`{}` is an atomic target, so its element is `u32` or `i32` (found `{}`): the atomic \
                             functions work on 32-bit integers",
                            name.unraw(),
                            other.unwrap_or("?")
                        ),
                    ));
                }
            }
        }
    }
    let mut rules = Rules {
        captures: &captures,
        views: &views,
        target: target_name,
        own,
        scatter: &scatter,
        atomic,
        signed: &signed,
        touched: Vec::new(),
        known: &known,
        error: None,
    };
    for statement in &stmts {
        rules.visit_stmt(statement);
    }
    if let Some(tail) = &tail {
        rules.visit_expr(tail);
    }
    let touched = std::mem::take(&mut rules.touched);
    if let Some(error) = rules.error {
        return Err(if deferred_clause {
            as_deferred(error)
        } else {
            error
        });
    }
    if atomic {
        if let Some(name) = scatter
            .iter()
            .find(|name| !touched.iter().any(|seen| seen.unraw() == name.unraw()))
        {
            return Err(scatter_form(
                true,
                name,
                format!(
                    "`{0}` is an atomic target, and no atomic call of the body touches it (`atomic_add(&mut \
                     {0}[place], value);`): drop it from `atomic(..)`",
                    name.unraw()
                ),
            ));
        }
    } else if !scatter.is_empty() && !sync_role {
        check_scatter_paths(&scatter, &stmts, tail.as_ref()).map_err(|error| {
            if deferred_clause {
                as_deferred(error)
            } else {
                error
            }
        })?;
    }

    // The generator's input: the list, then the result buffer.
    let mut bindings = list;
    if let Some(ty) = &result {
        if batch.is_some() && element_types(ty).is_ok_and(|types| types.boolean) {
            return Err(bool_element(ty, "the result type of a stage"));
        }
        crate::par_for::element(ty, "the result type of a stage", &structs)?;
        bindings.push(RawBinding {
            name: format_ident!("{}", OUT),
            ty: syn::parse_quote!(&mut [#ty]),
        });
    }
    if deferred_clause && sync_role {
        bindings.push(RawBinding {
            name: format_ident!("{}", WIN),
            ty: syn::parse_quote!(&mut [u32]),
        });
    }
    let deferred = deferred_element
        .zip(scatter.first().cloned())
        .map(|(element, target)| Deferred {
            sync: sync_role,
            target,
            element,
            structs: deferred_structs,
        });
    let ranges: syn::Expr = if rank == 1 {
        syn::parse_quote!(0..__gust_n)
    } else {
        syn::parse_quote!((0..__gust_w, 0..__gust_h))
    };
    let raw = Raw {
        options,
        pattern,
        ranges,
        bindings,
        body: syn::parse_quote!({}),
        structs,
    };
    let mut plan = Plan::new(raw, profile)?;
    plan.task = Some(TaskPlan {
        rank,
        extent,
        stmts,
        tail,
        target,
        scatter,
        atomic,
        batch,
        second: None,
        deferred,
    });
    Ok(plan)
}

/// The refusals of a counted stage (D278), by name: GUST-E1013 for a form the first slice does not take, GUST-E1014 for
/// a count the body cannot be run over, GUST-E1015 for a count that is not a one-element `u32` handle of the block.
fn check_count(
    count: &syn::Ident,
    options: &Options,
    batch: Option<&BatchStage>,
    list: &[RawBinding],
    rank: usize,
) -> syn::Result<()> {
    let Some(batch) = batch else {
        return Err(diagnostics::error(
            Code::BatchCount,
            count,
            "`count(..)` is a clause of a stage of a `gpu_batch!`: a stage that runs alone has its extent, and a body \
             that wants fewer rows guards on its own data",
        ));
    };
    if rank != 1 {
        return Err(diagnostics::error(
            Code::BatchCountBody,
            count,
            "a counted stage is 1-D in this release (`|i| -> T { .. }`): a counted 2-D body with a host width is a \
             later release",
        ));
    }
    if options
        .workgroup
        .is_some_and(|size| size[1] != 1 || size[2] != 1)
    {
        return Err(diagnostics::error(
            Code::BatchCountBody,
            count,
            "a counted stage's workgroup is along x (`workgroup_size(64, 1, 1)`): the rows are the linear index over \
             a two-dimensional grid of groups",
        ));
    }
    let view = batch.views.iter().find(|view| view.name == *count);
    let element_is_u32 = list.iter().any(|entry| {
        entry.name == *count
            && matches!(&entry.ty, syn::Type::Reference(reference)
                if reference.mutability.is_none()
                    && matches!(&*reference.elem, syn::Type::Slice(slice)
                        if matches!(&*slice.elem, syn::Type::Path(path) if path.path.is_ident("u32"))))
    });
    match view {
        Some(view) if !view.target && element_is_u32 => Ok(()),
        _ => Err(diagnostics::error(
            Code::BatchCountHandle,
            count,
            format!(
                "`{}` counts a stage, so it is a handle of the block holding `u32`s that the stage only reads (one \
                 element, checked when the stage is recorded): a stage result, the count of `compact`, or an in-place \
                 counter that another stage updates; not the stage's own target, a `Param` or a host value",
                count.unraw()
            ),
        )),
    }
}

pub(crate) fn batch_form(tokens: impl ToTokens, message: impl std::fmt::Display) -> syn::Error {
    diagnostics::error(Code::BatchForm, tokens, message)
}

/// The `T` of `Name<T>` (or `Name<T, R>`: the rank is the body's to say, not written).
pub(crate) fn type_argument<'a>(ty: &'a syn::Type, name: &str) -> Option<&'a syn::Type> {
    let syn::Type::Path(path) = ty else {
        return None;
    };
    let segment = path.path.segments.last()?;
    if segment.ident != name {
        return None;
    }
    let syn::PathArguments::AngleBracketed(arguments) = &segment.arguments else {
        return None;
    };
    match arguments.args.first()? {
        syn::GenericArgument::Type(inner) => Some(inner),
        _ => None,
    }
}

/// Whether `ty` is `u32`, `i32`, `f32` or `bool`.
pub(crate) fn is_scalar_type(ty: &syn::Type) -> bool {
    matches!(ty, syn::Type::Path(path) if path.qself.is_none()
        && path.path.get_ident().is_some_and(|ident| matches!(ident.to_string().as_str(), "u32" | "i32" | "f32" | "bool")))
}

/// A stage of a batch lowered to what the kernel sees: its list in kernel terms, and what its captures are.
struct Lowered {
    list: Vec<RawBinding>,
    /// The type the result buffer is bound as, when it is not the type written (an enum result is bound as `u32`).
    result: Option<syn::Type>,
    stage: BatchStage,
}

/// The handles and parameters `gpu_batch!` wrote into a stage's list (`h: Stage<T>`, `p: Param<T>`, `t: &mut
/// Stage<T>`), and the body lowered: a 2-D view `h[(x, y)]` is a flat `h[y * w + x]` over the width `par_for_w_h` that
/// the extent record holds, and `p.get()` is the scalar `p`.
fn lower_batch(
    clause: BatchClause,
    list: Vec<RawBinding>,
    result: Option<&syn::Type>,
    scatter: &[syn::Ident],
    stmts: &mut [syn::Stmt],
    tail: &mut Option<syn::Expr>,
    facts: crate::fusion::Facts,
) -> syn::Result<Lowered> {
    let mut entries = Vec::new();
    let mut views = Vec::new();
    let mut params = Vec::new();
    let mut scalars = Vec::new();
    let mut book = EnumBook::default();
    let mut struct_book = StructBook::default();
    let mut enum_params = Vec::new();
    let mut enum_views = Vec::new();
    for entry in list {
        let RawBinding { name, ty } = entry;
        if let Some(element) = type_argument(&ty, "Stage") {
            views.push(View {
                name: name.clone(),
                rank: 1,
                target: false,
                scatter: false,
            });
            // A view of enum elements: the kernel binds the words, and a load decodes them.
            if let Some((path, definition)) = enum_named(&clause.enums, element) {
                require_zero_word(element, definition)?;
                book.take(path, definition)?;
                enum_views.push((name.clone(), definition.ident.clone()));
                entries.push(RawBinding {
                    name,
                    ty: syn::parse_quote!(&[u32]),
                });
                continue;
            }
            // A view of structs: the kernel binds the structs themselves, under the name the stage declares them by.
            if let Some((path, definition)) = struct_named(&clause.structs, element) {
                struct_book.take(path, definition)?;
                let element = &definition.ident;
                entries.push(RawBinding {
                    name,
                    ty: syn::parse_quote!(&[#element]),
                });
                continue;
            }
            let element = element.clone();
            entries.push(RawBinding {
                name,
                ty: syn::parse_quote!(&[#element]),
            });
            continue;
        }
        if let syn::Type::Reference(reference) = &ty {
            if let (Some(_), Some(element)) = (
                reference.mutability,
                type_argument(&reference.elem, "Stage"),
            ) {
                views.push(View {
                    name: name.clone(),
                    rank: 1,
                    target: true,
                    scatter: scatter.contains(&name),
                });
                // An in-place target of enum elements: the kernel binds the words, a load decodes them and a store
                // encodes the value (D275).
                if let Some((path, definition)) = enum_named(&clause.enums, element) {
                    require_zero_word(element, definition)?;
                    book.take(path, definition)?;
                    enum_views.push((name.clone(), definition.ident.clone()));
                    entries.push(RawBinding {
                        name,
                        ty: syn::parse_quote!(&mut [u32]),
                    });
                    continue;
                }
                // An in-place target of structs: a field or the whole element is stored as written.
                if let Some((path, definition)) = struct_named(&clause.structs, element) {
                    struct_book.take(path, definition)?;
                    let element = &definition.ident;
                    entries.push(RawBinding {
                        name,
                        ty: syn::parse_quote!(&mut [#element]),
                    });
                    continue;
                }
                let element = element.clone();
                entries.push(RawBinding {
                    name,
                    ty: syn::parse_quote!(&mut [#element]),
                });
                continue;
            }
            if matches!(*reference.elem, syn::Type::Slice(_)) {
                return Err(batch_form(
                    &ty,
                    format!(
                        "`{}` is a host slice, and a batch captures the handles of its block and scalars: a host slice \
                         arrives in a later release (s2g); upload it into an `input` and write the input",
                        name.unraw()
                    ),
                ));
            }
        }
        if let Some(element) = type_argument(&ty, "Param") {
            // An enum the block's derive handed over: the record holds its word, and the kernel decodes it.
            if let Some((path, definition)) = enum_named(&clause.enums, element) {
                params.push(name.clone());
                enum_params.push((name.clone(), definition.ident.clone()));
                book.take(path, definition)?;
                entries.push(RawBinding {
                    name,
                    ty: syn::parse_quote!(u32),
                });
                continue;
            }
            if let Some((_, definition)) = struct_named(&clause.structs, element) {
                return Err(diagnostics::error(
                    Code::BatchStructParam,
                    element,
                    format!(
                        "`{}` is a struct, and a `Param` holds a scalar or an enum: a struct is the element of a handle \
                         (`b.input::<{0}>(..)`), which a stage reads and writes by field",
                        definition.ident.unraw()
                    ),
                ));
            }
            if !clause.enums.is_empty() && crate::batch::is_user_type(element) {
                let handed: Vec<String> = clause
                    .enums
                    .iter()
                    .map(|definition| format!("`{}`", definition.ident.unraw()))
                    .collect();
                return Err(batch_form(
                    element,
                    format!(
                        "`{}` is not the name of an enum the block's derives handed over ({}): write the enum's own \
                         name as the type of a parameter or an element (a `use .. as` rename and a `type` alias are not \
                         supported)",
                        element.to_token_stream(),
                        handed.join(", ")
                    ),
                ));
            }
            if !is_scalar_type(element) {
                return Err(batch_form(
                    element,
                    format!(
                        "`{}` is a parameter a body cannot read: only a `u32`, `i32`, `f32`, `bool` or enum parameter \
                         is read (a `(u32, u32)` parameter is a shape, which sizes a stage)",
                        name.unraw()
                    ),
                ));
            }
            params.push(name.clone());
            let element = element.clone();
            entries.push(RawBinding { name, ty: element });
            continue;
        }
        if is_scalar_type(&ty) {
            scalars.push(name.clone());
        }
        entries.push(RawBinding { name, ty });
    }
    // A result of enum elements: the kernel stores its word.
    let mut enum_result = None;
    let mut result_word = None;
    if let Some(ty) = result
        && let Some((path, definition)) = enum_named(&clause.enums, ty)
    {
        require_zero_word(ty, definition)?;
        book.take(path, definition)?;
        enum_result = Some((ty.clone(), definition.ident.clone()));
        result_word = Some(syn::parse_quote!(u32));
    }
    // A result of structs: the kernel stores the struct, bound under the name the stage declares it by.
    if let Some(ty) = result
        && let Some((path, definition)) = struct_named(&clause.structs, ty)
    {
        struct_book.take(path, definition)?;
        let name = &definition.ident;
        result_word = Some(syn::parse_quote!(#name));
    }
    let mut lowering = Lowering {
        views: views
            .iter()
            .map(|view| {
                let decoder = enum_views
                    .iter()
                    .find(|(name, _)| *name == view.name)
                    .map(|(_, definition)| (enum_decoder(definition), definition.clone()));
                (view.name.clone(), view.target, None, decoder)
            })
            .collect(),
        params: params.clone(),
        lvalue: false,
        error: None,
    };
    for statement in stmts.iter_mut() {
        lowering.visit_stmt_mut(statement);
    }
    if let Some(tail) = tail {
        lowering.visit_expr_mut(tail);
    }
    if let Some(error) = lowering.error {
        return Err(error);
    }
    for (view, (_, _, rank, _)) in views.iter_mut().zip(&lowering.views) {
        view.rank = rank.unwrap_or(1);
        if view.rank == 2 {
            entries.push(RawBinding {
                name: width_name(&view.name),
                ty: syn::parse_quote!(u32),
            });
        }
    }
    Ok(Lowered {
        list: entries,
        result: result_word,
        stage: BatchStage {
            builder: clause.builder,
            name: clause.name,
            views,
            params,
            scalars,
            enums: book.enums,
            enum_params,
            enum_checks: book.checks,
            enum_views,
            enum_result,
            structs: struct_book.structs,
            struct_elements: struct_book.elements,
            facts,
            chain: None,
        },
    })
}

/// Whether a capture-list entry of a batch stage is a buffer view: `h: Stage<T>`, or the in-place or scatter target
/// `t: &mut Stage<T>` (what `gpu_batch!` writes for a handle of the block).
pub(crate) fn is_view_type(ty: &syn::Type) -> bool {
    match ty {
        syn::Type::Reference(reference) => {
            reference.mutability.is_some() && type_argument(&reference.elem, "Stage").is_some()
        }
        _ => type_argument(ty, "Stage").is_some(),
    }
}

/// The facts of a stage of a batch (`gpu_task!` with the hidden clause `gpu_batch!` writes), as the task lowering reads
/// them: the other half of the parity test with the batch rewriter's.
#[cfg(test)]
pub(crate) fn stage_facts_of(
    input: TokenStream,
) -> syn::Result<(crate::fusion::Facts, crate::fusion::Form)> {
    let parsed = diagnostics::parse2::<Input>(Code::TaskForm, input)?;
    let count = parsed.options.count.clone();
    let plan = plan_of(parsed, Profile::Other)?;
    let task = plan.task.expect("a task");
    let form = crate::fusion::StageUse {
        views: &[],
        target: task.target.as_ref().map(|(name, _)| name),
        scatter: &task.scatter,
        atomic: task.atomic,
        deferred: task.deferred.is_some(),
        count: count.as_ref(),
    }
    .form();
    let facts = task
        .batch
        .map(|batch| batch.facts)
        .expect("a stage of a batch");
    Ok((facts, form))
}

/// The enums a stage declares a private copy of, and the checks of each copy against the user's enum: once per enum
/// name, and once per path the enum is written with.
#[derive(Default)]
struct EnumBook {
    enums: Vec<(syn::ItemEnum, syn::ItemFn)>,
    checks: Vec<TokenStream>,
    paths: Vec<String>,
}

impl EnumBook {
    /// Declare the copy of `definition`, the enum that `path` names, unless it is declared already.
    fn take(&mut self, path: &syn::Path, definition: &syn::ItemEnum) -> syn::Result<()> {
        if !self
            .enums
            .iter()
            .any(|(copy, _)| copy.ident == definition.ident)
        {
            let decoder = enum_decoder_fn(definition)?;
            let mut copy = definition.clone();
            copy.attrs.push(syn::parse_quote!(#[derive(PartialEq)]));
            self.enums.push((copy, decoder));
        }
        let written = path.to_token_stream().to_string();
        if !self.paths.contains(&written) {
            self.checks
                .push(enum_copy_check(path, &enum_variants(definition)?));
            self.paths.push(written);
        }
        Ok(())
    }
}

/// The structs a stage declares, one per name, and how each is reached on the host.
#[derive(Default)]
struct StructBook {
    structs: Vec<syn::ItemStruct>,
    elements: Vec<StructElement>,
    /// The path each struct was first written with, as text: a stage reaches one type per name.
    written: Vec<String>,
}

impl StructBook {
    /// Declare `definition`, the struct that `path` names, unless it is declared already.
    fn take(&mut self, path: &syn::Path, definition: &syn::ItemStruct) -> syn::Result<()> {
        let written = path.to_token_stream().to_string();
        if let Some(index) = self
            .structs
            .iter()
            .position(|copy| copy.ident == definition.ident)
        {
            if self.written[index] != written {
                return Err(batch_form(
                    path,
                    format!(
                        "`{}` is written with two paths in one stage (`{}` and `{written}`): a stage reaches one type \
                         per name, so write the struct with one path",
                        definition.ident.unraw(),
                        self.written[index]
                    ),
                ));
            }
            return Ok(());
        }
        let host = host_path(path);
        self.structs.push(struct_copy(definition, &host));
        self.elements.push(StructElement {
            name: definition.ident.clone(),
            host,
        });
        self.written.push(written);
        Ok(())
    }
}

/// The marker a stage's struct carries in front of the path to the user's type (a doc attribute, which every pass leaves
/// alone). The expansion of the module reads it and declares `use <path>;` in place of the struct (D279).
pub(crate) const HOST_PATH_MARKER: &str = "__gust_host_path:";

/// The path to the user's type that a stage's struct is marked with ([`struct_copy`]), when it is.
pub(crate) fn host_path_of(item: &syn::ItemStruct) -> Option<syn::Path> {
    item.attrs.iter().find_map(|attribute| {
        let syn::Meta::NameValue(pair) = &attribute.meta else {
            return None;
        };
        if !pair.path.is_ident("doc") {
            return None;
        }
        let syn::Expr::Lit(syn::ExprLit {
            lit: syn::Lit::Str(text),
            ..
        }) = &pair.value
        else {
            return None;
        };
        let text = text.value();
        let path = text.strip_prefix(HOST_PATH_MARKER)?;
        let tokens = path.parse::<TokenStream>().ok()?;
        diagnostics::parse2(Code::TaskForm, tokens).ok()
    })
}

/// The struct as a stage's module declares it: the definition the derive handed over, public (the kernel's signature
/// names it) and marked with the path to the user's own type.
fn struct_copy(definition: &syn::ItemStruct, host: &TokenStream) -> syn::ItemStruct {
    let mut copy = definition.clone();
    copy.vis = syn::parse_quote!(pub);
    let marker = format!("{HOST_PATH_MARKER}{host}");
    copy.attrs.push(syn::parse_quote!(#[doc = #marker]));
    copy
}

/// The path from a stage's module to the type the user wrote as `path` at the call. The module is declared in the
/// block of the call, one level inside the scope the call is in, so a relative path is reached through `super` (the
/// type, or the `use` that brings it in, is an item of the module the call is in); a path from the crate root is
/// reached as written.
fn host_path(path: &syn::Path) -> TokenStream {
    let first = path
        .segments
        .first()
        .map(|segment| segment.ident.to_string());
    match first.as_deref() {
        _ if path.leading_colon.is_some() => quote!(#path),
        Some("crate" | "$crate") => quote!(#path),
        Some("self") => {
            let rest = path.segments.iter().skip(1);
            quote!(super #(:: #rest)*)
        }
        _ => quote!(super::#path),
    }
}

/// The struct, among those the block's derives handed over, that `ty` is: a plain path whose last segment is the
/// struct's name.
fn struct_named<'a>(
    structs: &'a [syn::ItemStruct],
    ty: &'a syn::Type,
) -> Option<(&'a syn::Path, &'a syn::ItemStruct)> {
    let syn::Type::Path(path) = ty else {
        return None;
    };
    let last = path.path.segments.last().filter(|_| path.qself.is_none())?;
    if !last.arguments.is_none() {
        return None;
    }
    structs
        .iter()
        .find(|definition| definition.ident == last.ident)
        .map(|definition| (&path.path, definition))
}

/// GUST-E1012: an enum stored as an element has a variant whose word is 0, because a buffer starts (and is resized) as
/// zeros. Raised at the element type's token. `definition` is the enum a handed-over derive wrote, so each variant has a
/// literal word.
pub(crate) fn require_zero_word(ty: impl ToTokens, definition: &syn::ItemEnum) -> syn::Result<()> {
    if enum_variants(definition)?
        .iter()
        .any(|(_, word)| *word == 0)
    {
        return Ok(());
    }
    Err(diagnostics::error(
        Code::BatchEnumNoZero,
        ty,
        format!(
            "`{0}` is stored as the element of a buffer, and a buffer starts as zeros (and a resize makes zeroed \
             buffers), so `{0}` needs a variant whose word is 0 (`Name = 0`): add one, or keep `{0}` a parameter",
            definition.ident.unraw()
        ),
    ))
}

/// The enum, among those the block's parameters name, that `ty` is: a plain path (`Mode`, `types::Mode`, no generics)
/// whose last segment is the enum's name. The stage's module declares the enum under that name, so a body writes
/// `Mode::Linear` whatever path the parameter's type was written with.
fn enum_named<'a>(
    enums: &'a [syn::ItemEnum],
    ty: &'a syn::Type,
) -> Option<(&'a syn::Path, &'a syn::ItemEnum)> {
    let syn::Type::Path(path) = ty else {
        return None;
    };
    let last = path.path.segments.last().filter(|_| path.qself.is_none())?;
    if !last.arguments.is_none() {
        return None;
    }
    enums
        .iter()
        .find(|definition| definition.ident == last.ident)
        .map(|definition| (&path.path, definition))
}

/// A handle of a batch stage as the lowering sees it: its name, whether it is the in-place target, the rank the body
/// indexes it with, and (for enum elements) the decoder's name and the enum's own name.
type LoweredView = (
    syn::Ident,
    bool,
    Option<usize>,
    Option<(syn::Ident, syn::Ident)>,
);

/// The body of a batch stage, rewritten in place, and the first rule it breaks.
struct Lowering {
    /// Each handle: its name, whether it is the in-place target, the rank the body indexes it with, and the function
    /// that decodes a load, with the enum's name, when its elements are enums.
    views: Vec<LoweredView>,
    params: Vec<syn::Ident>,
    /// The expression being visited is the place of an assignment: a store, not a load.
    lvalue: bool,
    error: Option<syn::Error>,
}

impl Lowering {
    fn refuse(&mut self, code: Code, tokens: impl ToTokens, message: impl std::fmt::Display) {
        if self.error.is_none() {
            self.error = Some(diagnostics::error(code, tokens, message));
        }
    }

    fn slot(&self, expression: &syn::Expr) -> Option<usize> {
        let mut expression = expression;
        while let syn::Expr::Paren(paren) = expression {
            expression = &paren.expr;
        }
        let syn::Expr::Path(path) = expression else {
            return None;
        };
        let name = path.path.get_ident().filter(|_| path.qself.is_none())?;
        self.views
            .iter()
            .position(|(view, ..)| view.unraw() == name.unraw())
    }

    /// The enum whose elements the in-place target `place` indexes (`place` is `target[i]` of an enum target).
    fn enum_target(&self, place: &syn::Expr) -> Option<syn::Ident> {
        let mut place = place;
        while let syn::Expr::Paren(paren) = place {
            place = &paren.expr;
        }
        let syn::Expr::Index(index) = place else {
            return None;
        };
        let (_, target, _, decoder) = &self.views[self.slot(&index.expr)?];
        decoder
            .as_ref()
            .filter(|_| *target)
            .map(|(_, name)| name.clone())
    }

    fn is_param(&self, expression: &syn::Expr) -> bool {
        matches!(expression, syn::Expr::Path(path) if path.qself.is_none()
            && path.path.get_ident().is_some_and(|name| self.params.iter().any(|param| param.unraw() == name.unraw())))
    }
}

impl VisitMut for Lowering {
    fn visit_expr_mut(&mut self, expression: &mut syn::Expr) {
        // Only the node that is the place of an assignment is a store; what is inside it is read.
        let store = core::mem::take(&mut self.lvalue);
        match expression {
            syn::Expr::Assign(assign) => {
                self.visit_expr_mut(&mut assign.right);
                self.lvalue = true;
                self.visit_expr_mut(&mut assign.left);
                // A store into an enum target writes the value's word. The value is bound with its type first (a
                // `match` value needs one, as in a stage's result).
                if let Some(enum_name) = self.enum_target(&assign.left) {
                    let (left, right) = (&assign.left, &assign.right);
                    let local = format_ident!("par_for_enum_store");
                    *expression = syn::parse_quote!({
                        let #local: #enum_name = #right;
                        #left = #local as u32;
                    });
                }
                return;
            }
            syn::Expr::Binary(binary) if is_compound_assignment(&binary.op) => {
                if let Some(enum_name) = self.enum_target(&binary.left) {
                    self.refuse(
                        Code::EnumShape,
                        &binary.left,
                        format!(
                            "an element of `{enum_name}` is assigned with `=` only: a compound assignment is arithmetic, \
                             which an enum has none of (store the new variant: `target[i] = ..`)"
                        ),
                    );
                    return;
                }
                self.visit_expr_mut(&mut binary.right);
                self.lvalue = true;
                self.visit_expr_mut(&mut binary.left);
                return;
            }
            // An atomic on an element of an enum target is arithmetic on the word: refused before the load wrap
            // rewrites its operand.
            syn::Expr::Call(call) if is_atomic_call(call) => {
                if let Some(syn::Expr::Reference(place)) = call.args.first()
                    && let Some(enum_name) = self.enum_target(&place.expr)
                {
                    self.refuse(
                        Code::EnumShape,
                        &place.expr,
                        format!(
                            "an element of `{enum_name}` is assigned with `=` only: an atomic is arithmetic on the \
                             word, which an enum has none of (store the new variant: `target[i] = ..`)"
                        ),
                    );
                    return;
                }
            }
            _ => {}
        }
        syn::visit_mut::visit_expr_mut(self, expression);
        let mut replacement = None;
        match expression {
            syn::Expr::Index(index) => {
                if let Some(slot) = self.slot(&index.expr) {
                    let mut at = &*index.index;
                    while let syn::Expr::Paren(paren) = at {
                        at = &paren.expr;
                    }
                    let (name, target, seen, decoder) = self.views[slot].clone();
                    let rank = match at {
                        syn::Expr::Tuple(tuple) => tuple.elems.len(),
                        _ => 1,
                    };
                    if rank == 0 || (rank == 1 && matches!(at, syn::Expr::Tuple(_))) {
                        self.refuse(
                            Code::TaskIndexRank,
                            &index.index,
                            format!(
                                "`{}` is indexed with one index, `{0}[i]`, or a pair, `{0}[(x, y)]`",
                                name.unraw()
                            ),
                        );
                    } else if rank > 2 {
                        self.refuse(
                            Code::BatchBody,
                            &index.index,
                            format!(
                                "`{}` is indexed with {rank} indices: a view of rank 3 is not in this release; index it \
                                 with one index or a pair",
                                name.unraw()
                            ),
                        );
                    } else if rank == 2 && target {
                        self.refuse(
                            Code::TaskIndexRank,
                            &index.index,
                            format!(
                                "`{}` is the in-place target, which is a flat view of rank 1 in this release: index it \
                                 with its own index",
                                name.unraw()
                            ),
                        );
                    } else if seen.is_some_and(|seen| seen != rank) {
                        self.refuse(
                            Code::TaskIndexRank,
                            &index.index,
                            format!(
                                "`{}` is indexed with one index in one place and with a pair in another: a view has one \
                                 rank",
                                name.unraw()
                            ),
                        );
                    } else {
                        self.views[slot].2 = Some(rank);
                        if let syn::Expr::Tuple(tuple) = at {
                            let (x, y) = (&tuple.elems[0], &tuple.elems[1]);
                            let width = width_name(&name);
                            let flat: syn::Expr = syn::parse_quote!(((#y) * #width + (#x)));
                            *index.index = flat;
                        }
                        // A load of an enum element decodes the word; a store stays as written (its value is
                        // encoded by the assignment that holds it).
                        if let (Some((decoder, _)), false) = (&decoder, store) {
                            let load = syn::Expr::Index(index.clone());
                            replacement = Some(syn::parse_quote!(#decoder(#load)));
                        }
                    }
                }
            }
            syn::Expr::MethodCall(call) => {
                if call.method == "late" {
                    self.refuse(
                        Code::BatchBody,
                        &call.method,
                        "`.late()` (a read of a stage's value that is still being written) is not in this release",
                    );
                } else if call.method == "get"
                    && call.args.is_empty()
                    && self.is_param(&call.receiver)
                {
                    replacement = Some((*call.receiver).clone());
                }
            }
            _ => {}
        }
        if let Some(replacement) = replacement {
            *expression = replacement;
        }
    }
}

fn rank_type(rank: usize) -> TokenStream {
    if rank == 2 {
        quote!(::gust::batch::D2)
    } else {
        quote!(::gust::batch::D1)
    }
}

fn scalar_tokens(scalar: Scalar) -> TokenStream {
    match scalar {
        Scalar::U32 => quote!(::core::primitive::u32),
        Scalar::I32 => quote!(::core::primitive::i32),
        Scalar::F32 => quote!(::core::primitive::f32),
        Scalar::Bool => quote!(::core::primitive::bool),
    }
}

fn binding_of<'a>(plan: &'a Plan, name: &syn::Ident) -> &'a Binding {
    plan.bindings
        .iter()
        .find(|binding| binding.name == *name)
        .expect("the plan holds every capture")
}

impl TaskPlan {
    /// The host function of a stage of a batch, in the module of its kernel: it takes the handles and parameters the
    /// stage captures, makes the extent record and its uniform, and seals the kernel call into the batch
    /// (`StageDraft::finish`). The record is made again, from the parameters' values, when a frame sets one of them.
    fn batch_items(&self, plan: &Plan) -> TokenStream {
        let batch = self.batch.as_ref().expect("a stage of a batch");
        let record = format_ident!("{}", "__GustExtent");
        let count = proc_macro2::Literal::usize_unsuffixed(1 + plan.buffers().count());
        let output_element = self.output_element(plan);
        let output_rank = rank_type(self.rank);
        let out = format_ident!("{}", OUT);
        let out2 = format_ident!("{}", OUT2);
        let fused = self.second.as_deref();
        let output2_element = fused.map(|_| match &binding_of(plan, &out2).kind {
            Kind::Slice { element, .. } => element.host.clone(),
            _ => unreachable!("the second output of a fused stage is a slice binding"),
        });
        let abandon = if fused.is_some() {
            quote!(__gust_draft.abandon_pair())
        } else {
            quote!(__gust_draft.abandon())
        };
        let returns = match &output2_element {
            Some(second) => quote!((
                ::gust::batch::Stage<#output_element, #output_rank>,
                ::gust::batch::Stage<#second, #output_rank>
            )),
            None => quote!(::gust::batch::Stage<#output_element, #output_rank>),
        };
        let finish_head = match &output2_element {
            Some(second) => {
                quote!(finish_pair::<#output_element, #second, #output_rank, run, _, #count>)
            }
            None => quote!(finish::<#output_element, #output_rank, run, _, #count>),
        };
        // The buffers each stage of a fused kernel reads, by their numbers (the order the stage bound them in).
        let fused_reads = fused.map(|second| {
            let ids = |names: &[syn::Ident]| -> Vec<TokenStream> {
                names
                    .iter()
                    .map(|name| {
                        let index = plan
                            .buffers()
                            .position(|(buffer, ..)| buffer == name)
                            .expect("a read handle is a binding of the stage");
                        quote!(__gust_ids[#index])
                    })
                    .collect()
            };
            let (first, next) = (ids(&second.first_reads), ids(&second.second_reads));
            quote!(__gust_draft.fused_reads(&[#(#first),*], &[#(#next),*]);)
        });
        let element_of = |name: &syn::Ident| match &binding_of(plan, name).kind {
            Kind::Slice { element, .. } => element.host.clone(),
            _ => unreachable!("a handle is a slice binding"),
        };
        let scalar_of = |name: &syn::Ident| match binding_of(plan, name).kind {
            Kind::Scalar(scalar) => scalar,
            _ => unreachable!("a parameter is a scalar binding"),
        };
        let param_id = |name: &syn::Ident| format_ident!("__gust_p_{}", name.unraw());

        let view_parameters = batch.views.iter().map(|view| {
            let element = match &self.deferred {
                // The writer's kernel binds the target's name as the bins' `u32` words; its host function takes the
                // target's own handle.
                Some(deferred) if !deferred.sync && view.name == deferred.target => {
                    self.output_element(plan)
                }
                _ => element_of(&view.name),
            };
            let (name, rank) = (&view.name, rank_type(view.rank));
            quote!(#name: &::gust::batch::Stage<#element, #rank>)
        });
        // An enum parameter is generic: the user's own type, which the stage's module cannot name (it declares a copy of
        // the enum under the same name), is whatever the call passes, and the bound is the derive's trait.
        let enum_generic = |name: &syn::Ident| {
            let position = batch
                .enum_params
                .iter()
                .position(|(param, _)| param == name)
                .expect("an enum parameter has a generic");
            format_ident!("__GustP{}", position)
        };
        let enum_generics: Vec<syn::Ident> = batch
            .enum_params
            .iter()
            .map(|(name, _)| enum_generic(name))
            .collect();
        let param_parameters = batch.params.iter().map(|name| {
            let ty = if batch.is_enum(name) {
                let generic = enum_generic(name);
                quote!(#generic)
            } else {
                scalar_tokens(scalar_of(name))
            };
            quote!(#name: &::gust::batch::Param<#ty>)
        });
        let scalar_parameters = batch.scalars.iter().map(|name| {
            let ty = scalar_tokens(scalar_of(name));
            quote!(#name: #ty)
        });
        let bounds = plan.buffers().map(|(_, _, element, _)| {
            let element = &element.host;
            quote!(<__GustD as ::gust::map::MapHost>::Buffer<#element>: 'static,)
        });
        let locals: Vec<syn::Ident> = (0..plan.buffers().count())
            .map(|index| format_ident!("__gust_b{}", index))
            .collect();
        let acquire = plan
            .buffers()
            .zip(&locals)
            .map(|((name, _, element, _), local)| {
                let element = &element.host;
                if let Some(deferred) = self
                    .deferred
                    .as_ref()
                    .filter(|deferred| !deferred.sync && *name == deferred.target)
                {
                    let target = &deferred.target;
                    quote!(let #local = __gust_draft.deferred_win(#target);)
                } else if let Some(deferred) = self
                    .deferred
                    .as_ref()
                    .filter(|deferred| deferred.sync && *name == WIN)
                {
                    let target = &deferred.target;
                    quote!(let #local = __gust_draft.deferred_win(#target);)
                } else if *name == out {
                    quote!(let #local = __gust_draft.output::<#element>();)
                } else if let (Some(second), true) = (fused, *name == out2) {
                    let second_name = &second.name;
                    quote!(let #local = __gust_draft.output_named::<#element>(#second_name);)
                } else if batch
                    .views
                    .iter()
                    .any(|view| view.name == *name && view.scatter)
                {
                    quote!(let #local = __gust_draft.scatter_target(#name);)
                } else if batch
                    .views
                    .iter()
                    .any(|view| view.name == *name && view.target)
                {
                    quote!(let #local = __gust_draft.target(#name);)
                } else {
                    quote!(let #local = __gust_draft.view(#name);)
                }
            });
        let param_ids = batch.params.iter().map(|name| {
            let id = param_id(name);
            quote!(let #id = __gust_draft.param(#name);)
        });
        // The number of each 2-D view's buffer, taken when the stage is recorded; the width is read from the frame's
        // extents each time the record is made, so a resize changes it.
        let width_ids = batch
            .views
            .iter()
            .filter(|view| view.rank == 2)
            .map(|view| {
                let (name, id) = (
                    &view.name,
                    format_ident!("__gust_wid_{}", view.name.unraw()),
                );
                quote!(let #id = #name.index();)
            });
        let width_lets = batch
            .views
            .iter()
            .filter(|view| view.rank == 2)
            .map(|view| {
                let (width, id) = (
                    width_name(&view.name),
                    format_ident!("__gust_wid_{}", view.name.unraw()),
                );
                quote!(let #width = __gust_values.dims(#id)[0];)
            });
        let remade = plan
            .buffers()
            .enumerate()
            .map(|(index, (_, _, element, _))| {
                let element = &element.host;
                quote!(__gust_layout.buffer::<__GustD, #element>(__gust_ids[#index]))
            });
        let scalar_fields = plan.scalars().map(|(name, scalar)| {
            let value = if batch.is_enum(name) {
                let (id, generic) = (param_id(name), enum_generic(name));
                quote!(::gust::GpuEnum::to_word(__gust_values.get::<#generic>(#id)))
            } else if batch.params.contains(name) {
                let (id, ty) = (param_id(name), scalar_tokens(scalar));
                quote!(__gust_values.get::<#ty>(#id))
            } else {
                // A host scalar, or the width local of a 2-D view: a local of the function with the field's name.
                quote!(#name)
            };
            if scalar == Scalar::Bool {
                quote!(#name: ::core::primitive::u32::from(#value))
            } else {
                quote!(#name: #value)
            }
        });
        let pads = (0..(4 - (3 + plan.scalars().count()) % 4) % 4).map(|index| {
            let pad = format_ident!("__gust_pad{}", index);
            quote!(#pad: 0u32)
        });
        let resources = locals
            .iter()
            .map(|local| quote!(::gust::Independent(&**#local)));
        let some_locals = locals
            .iter()
            .map(|local| quote!(::core::option::Option::Some(#local),));

        // Where the stage's extents come from: the buffer it writes, or (a scatter stage, whose targets are not its
        // rows) the rule of its own shape.
        let scatter = !self.scatter.is_empty();
        let (extents_let, dims_of_values, dims_of_layout) = if scatter {
            (
                quote!(let __gust_extents = __gust_draft.extents();),
                quote!(__gust_extents.dims(__gust_values)),
                quote!(__gust_extents.dims_in(__gust_layout)),
            )
        } else {
            (
                quote!(let __gust_write = __gust_draft.written();),
                quote!(__gust_values.dims(__gust_write)),
                quote!(__gust_layout.dims(__gust_write)),
            )
        };

        // The update and the remake closures are the same for a counted stage, which also checks and hands over its count.
        let counted_index = plan.options.count.as_ref().map(|name| {
            plan.buffers()
                .position(|(buffer, ..)| buffer == name)
                .expect("the count is a binding of the stage")
        });
        let (require_count, counted_bounds) = match counted_index {
            Some(index) => (
                quote! {
                    __gust_draft.require_count(__gust_ids[#index]);
                    if !__gust_draft.ok() {
                        return __gust_draft.abandon();
                    }
                },
                quote!(+ ::gust::batch::CountedDevice + ::gust::Run<run_args, 3>),
            ),
            None => (TokenStream::new(), TokenStream::new()),
        };
        let finish = match counted_index {
            Some(index) => {
                let count_local = &locals[index];
                let workgroup = proc_macro2::Literal::u32_suffixed(plan.workgroup[0]);
                quote! {
                    let __gust_count = ::std::sync::Arc::clone(&#count_local);
                    __gust_draft.finish_counted::<#output_element, #output_rank, run, run_args, _, #count, 3>(
                        (__gust_uniform, #(#locals,)*),
                        __gust_count,
                        __gust_x,
                        #workgroup,
                        |__gust_keep, __gust_extent| {
                            let (__gust_uniform, #(#locals,)*) = __gust_keep;
                            run::call_extent(__gust_extent, &**__gust_uniform, #(#resources,)*)
                        },
                        |__gust_keep, __gust_grid| {
                            let (__gust_uniform, #(#locals,)*) = __gust_keep;
                            run_args::call_extent(
                                ::gust::Extent::new(1u32, 1u32, 1u32),
                                &**__gust_uniform,
                                ::gust::Independent(&**#count_local),
                                ::gust::Independent(__gust_grid),
                            )
                        },
                        move |__gust_device, __gust_frame, __gust_values| {
                            ::gust::batch::BatchDevice::frame_uniform(
                                __gust_device,
                                __gust_frame,
                                &__gust_rewritten,
                                __gust_record(__gust_values),
                            )
                        },
                        // The same stage over the buffers of a resized frame: the new capacity and the new buffers.
                        move |__gust_layout| {
                            let [__gust_nx, __gust_ny] = #dims_of_layout;
                            #[cfg(not(target_arch = "wasm32"))]
                            {
                                if let ::core::result::Result::Err(__gust_error) =
                                    __gust_check_cap::<__GustD>(::gust::Extent::new(__gust_nx, __gust_ny, 1u32))
                                {
                                    return ::core::result::Result::Err(
                                        ::gust::batch::Error::Device(__gust_error),
                                    );
                                }
                            }
                            ::core::result::Result::Ok((
                                (::std::sync::Arc::clone(&__gust_again), #(#remade,)*),
                                __gust_layout.buffer::<__GustD, u32>(__gust_ids[#index]),
                                __gust_nx,
                            ))
                        },
                    )
                }
            }
            None => quote! {
                __gust_draft.#finish_head(
                    (__gust_uniform, __gust_extent, #(#locals,)*),
                    |__gust_keep| {
                        let (__gust_uniform, __gust_extent, #(#locals,)*) = __gust_keep;
                        run::call_extent(*__gust_extent, &**__gust_uniform, #(#resources,)*)
                    },
                    move |__gust_device, __gust_frame, __gust_values| {
                        ::gust::batch::BatchDevice::frame_uniform(
                            __gust_device,
                            __gust_frame,
                            &__gust_rewritten,
                            __gust_record(__gust_values),
                        )
                    },
                    // The same stage over the buffers of a resized frame: the new extent and the new buffers.
                    move |__gust_layout| {
                        let [__gust_nx, __gust_ny] = #dims_of_layout;
                        let __gust_extent = ::gust::Extent::new(__gust_nx, __gust_ny, 1u32);
                        #[cfg(not(target_arch = "wasm32"))]
                        {
                            if let ::core::result::Result::Err(__gust_error) =
                                __gust_check_cap::<__GustD>(__gust_extent)
                            {
                                return ::core::result::Result::Err(
                                    ::gust::batch::Error::Device(__gust_error),
                                );
                            }
                        }
                        ::core::result::Result::Ok((
                            ::std::sync::Arc::clone(&__gust_again),
                            __gust_extent,
                            #(#remade,)*
                        ))
                    },
                )
            },
        };

        quote! {
            /// Record the stage into the batch being built: seal its kernel call and return the handle of its result.
            #[doc(hidden)]
            #[allow(clippy::too_many_arguments)]
            pub fn __gust_batch<'__gust_b, __GustD #(, #enum_generics)*>(
                mut __gust_draft: ::gust::batch::StageDraft<'__gust_b, __GustD>,
                #(#view_parameters,)*
                #(#param_parameters,)*
                #(#scalar_parameters,)*
            ) -> #returns
            where
                __GustD: ::gust::batch::BatchDevice + __GustPfHost + ::gust::Run<run, #count> #counted_bounds,
                #(#enum_generics: ::gust::GpuEnum,)*
                #(#bounds)*
            {
                let __gust_dims = __gust_draft.dims();
                let (__gust_x, __gust_y) = (__gust_dims[0], __gust_dims[1]);
                #(#acquire)*
                #(#param_ids)*
                #(#width_ids)*
                if !__gust_draft.ok() {
                    return #abandon;
                }
                let (#(#some_locals)*) = (#(#locals,)*) else {
                    return #abandon;
                };
                #extents_let
                let __gust_ids = __gust_draft.bound();
                #fused_reads
                #require_count
                let __gust_extent = ::gust::Extent::new(__gust_x, __gust_y, 1u32);
                #[cfg(not(target_arch = "wasm32"))]
                {
                    if let ::core::result::Result::Err(__gust_error) = __gust_check_cap::<__GustD>(__gust_extent) {
                        __gust_draft.fail_map(__gust_error);
                        return #abandon;
                    }
                }
                // The extent record is made from the frame's extents and parameters, so a resize changes it.
                let __gust_record = move |__gust_values: &::gust::batch::Values| {
                    let [__gust_x, __gust_y] = #dims_of_values;
                    #(#width_lets)*
                    #record {
                        __gust_ex: __gust_x,
                        __gust_ey: __gust_y,
                        __gust_ez: 1u32,
                        #(#scalar_fields,)*
                        #(#pads,)*
                    }
                };
                let __gust_device = __gust_draft.device();
                // The uniform is shared by the stage and its update; the CPU twin's is single-threaded.
                #[allow(clippy::arc_with_non_send_sync)]
                let __gust_uniform = match <__GustD as __GustPfHost>::__gust_uniform(
                    &*__gust_device,
                    __gust_record(&__gust_draft.values()),
                ) {
                    ::core::result::Result::Ok(uniform) => ::std::sync::Arc::new(uniform),
                    ::core::result::Result::Err(__gust_error) => {
                        __gust_draft.fail_map(__gust_error);
                        return #abandon;
                    }
                };
                let __gust_rewritten = ::std::sync::Arc::clone(&__gust_uniform);
                let __gust_again = ::std::sync::Arc::clone(&__gust_uniform);
                #finish
            }
        }
    }

    /// The value of a stage of a batch: its draft (named by the stage's `let`, sized by its shape) handed to the host
    /// function with the handles, parameters and scalars it captures.
    fn batch_value(&self, module: &syn::Ident) -> TokenStream {
        let batch = self.batch.as_ref().expect("a stage of a batch");
        let builder = &batch.builder;
        let name = batch
            .name
            .as_ref()
            .map(|name| quote!(#builder.next_name(#name);));
        let rank = rank_type(self.rank);
        let shape = match (&self.extent, &self.target) {
            (Extent::Shape(shape), _) => quote!(#shape),
            // The target's own shape (a rule that follows its buffer through a resize, not the extents it had at the seal).
            (Extent::Target, Some((name, _))) => quote!(&#name),
            (Extent::Target, None) => unreachable!("an in-place stage has its target"),
        };
        // A view of enum elements is handed to the stage as the handle of its words.
        let views = batch.views.iter().map(|view| {
            let name = &view.name;
            if batch.is_enum_view(name) {
                quote!(&#name.words())
            } else {
                quote!(&#name)
            }
        });
        let params = &batch.params;
        let scalars = &batch.scalars;
        let checks = &batch.enum_checks;
        // The stage records its result as words; the handle is the enum's again for everyone who holds it.
        let retype = batch
            .enum_result
            .as_ref()
            .map(|(ty, _)| quote!(.retype::<#ty>()));
        if let Some(deferred) = &self.deferred {
            let target = &deferred.target;
            if deferred.sync {
                // The sync is no stage of the list: the builder records it where a stage touches the target.
                return quote! {
                    {
                        #(#checks)*
                        #builder.deferred_sync(&#target, move |__gust_b| {
                            let __gust_draft = __gust_b.draft::<_, #rank>(&(#shape));
                            let _ = #module::__gust_batch(__gust_draft, #(#views,)* #(&#params,)* #(#scalars,)*);
                        });
                    }
                };
            }
            // The writer's value is `()`, like a scatter stage's: its row values are hidden bins no handle names. Its
            // sync is the stage `gpu_task!` generates next, which keeps them.
            let (element, val) = (&deferred.element, format_ident!("{}", VAL));
            let structs = &deferred.structs;
            let handed = if structs.is_empty() {
                TokenStream::new()
            } else {
                quote!(enums { #(#structs)* })
            };
            return quote! {
                {
                    #(#checks)*
                    #name
                    let __gust_draft = #builder.draft::<_, #rank>(&(#shape));
                    let #val = #module::__gust_batch(__gust_draft, #(#views,)* #(&#params,)* #(#scalars,)*);
                    ::gust::gpu_task!(
                        batch(#builder, ""); defer("sync"); #handed
                        &#target, deferred(&mut #target),
                        [#target: &mut Stage<#element>, #val: Stage<#element>],
                        |par_for_k| {}
                    );
                }
            };
        }
        if !self.scatter.is_empty() {
            // A scatter stage has no handle of its own to give: its value is `()`, and the targets are the handles
            // that already exist.
            return quote! {
                {
                    #(#checks)*
                    #name
                    let __gust_draft = #builder.draft::<_, #rank>(&(#shape));
                    let _ = #module::__gust_batch(__gust_draft, #(#views,)* #(&#params,)* #(#scalars,)*);
                }
            };
        }
        quote! {
            {
                #(#checks)*
                #name
                let __gust_draft = #builder.draft::<_, #rank>(&(#shape));
                #module::__gust_batch(__gust_draft, #(#views,)* #(&#params,)* #(#scalars,)*) #retype
            }
        }
    }
}

/// What the macro learned about the call besides its expansion, for the value that follows an error: the type of the
/// task's future, and the `crate(..)` clause.
#[derive(Default)]
struct Shape {
    krate: Option<syn::Path>,
    done: Option<TokenStream>,
    /// A stage of a batch: the value after an error is a handle, not a task.
    batch: bool,
}

/// `gpu_task!` for the process: the profile and the environment come from the process, the call line from the span of
/// the invocation.
pub(crate) fn gpu_task(input: TokenStream, profile: Profile) -> TokenStream {
    let call_line = crate::par_for::line_of(Span::call_site())
        .or_else(|| {
            input
                .clone()
                .into_iter()
                .find_map(|token| crate::par_for::line_of(token.span()))
        })
        .unwrap_or(0);
    gpu_task_in(input, &Environment::from_process(), profile, call_line)
}

/// [`gpu_task`] with the environment and the line of the call given, so tests choose them.
pub(crate) fn gpu_task_in(
    input: TokenStream,
    environment: &Environment,
    profile: Profile,
    call_line: u32,
) -> TokenStream {
    let mut shape = Shape::default();
    let tokens = match expand_input(input, environment, profile, call_line, &mut shape) {
        Ok(tokens) => tokens,
        Err(error) => {
            // The errors, then a task of the type the call would have had, so that one mistake is one error.
            let errors = error.to_compile_error();
            if shape.batch {
                return quote!({ #errors ::core::unreachable!() });
            }
            let done = shape.done.take().unwrap_or_else(|| quote!(()));
            quote!({ #errors ::gust::task::Task::<'_, #done>::new(|| ::core::unreachable!()) })
        }
    };
    match &shape.krate {
        Some(path) => crate::forward::forward_crate(tokens, path),
        None => tokens,
    }
}

fn expand_input(
    input: TokenStream,
    environment: &Environment,
    profile: Profile,
    call_line: u32,
    shape: &mut Shape,
) -> syn::Result<TokenStream> {
    let mut parsed = diagnostics::parse2::<Input>(Code::TaskForm, input)?;
    let second = parsed.second.take();
    shape.krate.clone_from(&parsed.options.krate);
    shape.batch = parsed.batch.is_some();
    if let (syn::ReturnType::Type(_, ty), false) = (
        &parsed.closure.output,
        matches!(&parsed.shape, syn::Expr::Reference(reference) if reference.mutability.is_some()),
    ) {
        shape.done = Some(quote!(::std::vec::Vec<#ty>));
    }
    let Some(second) = second else {
        let plan = plan_of(parsed, profile)?;
        check_writer_buffers(&plan, environment)?;
        return plan.expand(environment, call_line);
    };
    // A fused kernel (the hidden `fused(..)` clause): the one kernel of both stages, and the two stages as written,
    // which are what the batch records when its device does not fuse this kernel (the limit fallback).
    let builder = parsed
        .batch
        .as_ref()
        .map(|clause| clause.builder.clone())
        .expect("a fused clause is a clause of a batch");
    let auto = parsed.batch.as_ref().is_some_and(|clause| clause.auto);
    let chain = parsed.batch.as_ref().is_some_and(|clause| clause.chain);
    let elide = parsed.batch.as_ref().is_some_and(|clause| clause.elide);
    let fused = fused_plan(
        plan_of(parsed.clone(), profile)?,
        plan_of((*second).clone(), profile)?,
        chain,
        elide,
    )?;
    let (fused_items, fused_value, fused_module) = fused.expand_parts(environment, call_line)?;
    let names = [&parsed, &*second].map(|member| {
        member
            .batch
            .as_ref()
            .and_then(|clause| clause.name.clone())
            .unwrap_or_default()
    });
    let (first_items, first_value, _) =
        plan_of(parsed, profile)?.expand_parts(environment, call_line)?;
    let (second_items, second_value, _) =
        plan_of(*second, profile)?.expand_parts(environment, call_line)?;
    let missing = fused_artifact_check(&fused_module, &names[0], &names[1], auto);
    let descriptor = quote!(&<#fused_module::run as ::gust::Kernel>::DESCRIPTOR);
    let choice = if auto {
        // `fuse(auto);`: where the device runs the fused kernel and gives a bound, the fused stage and, beside it, the
        // two stages as written over the same two result buffers (the frame takes one form by its rows); else the
        // stages as written. A bound of 0 (a twin that fuses) is marked too, so that the descriptions read as under `auto`
        // on a device with a bound, and needs no alternate: the fused stage always runs.
        quote! {
            match #builder.auto_fuses(#descriptor) {
                ::core::option::Option::Some(__gust_bound) => {
                    let __gust_pair = #fused_value;
                    if #builder.guard(__gust_bound, &__gust_pair.0, &__gust_pair.1)
                        && __gust_bound > 0
                    {
                        let _ = #first_value;
                        let _ = #second_value;
                    }
                    __gust_pair
                }
                ::core::option::Option::None => (#first_value, #second_value),
            }
        }
    } else {
        // The stages as written. A chain's second stage names the first one's handle, which the caller's `let (a, b)`
        // binds only after the whole expression: the first stage is bound to its own name here, for the second.
        let members = if chain {
            let first_name = handle_ident(&names[0]);
            quote!({
                let #first_name = #first_value;
                (#first_name, #second_value)
            })
        } else {
            quote!((#first_value, #second_value))
        };
        quote! {
            if #builder.fuses(#descriptor) {
                #fused_value
            } else {
                #members
            }
        }
    };
    Ok(quote! {
        {
            #fused_items
            #missing
            #first_items
            #second_items
            #choice
        }
    })
}

/// The message of the compile error a strict profile gives for a fused pair that has no precompiled artifact: the two
/// cures. The pair's members have artifacts of their own (they are the fallback); this is the pair's. A block that says
/// `fuse(auto);` names that word and the cure `fuse(off);`.
fn missing_fused_message(first: &str, second: &str, auto: bool) -> String {
    if auto {
        return format!(
            "gust: a strict profile (GUST_PROFILE native or web) needs a precompiled artifact for the fused kernel of the \
             stages `{first}` and `{second}` (the block says `fuse(auto);`, so `gpu_batch!` runs them as one kernel in a \
             frame with enough rows); run `cargo gust build`, or write `fuse(off);` in the `gpu_batch!` block to run \
             them as two kernels"
        );
    }
    format!(
        "gust: a strict profile (GUST_PROFILE native or web) needs a precompiled artifact for the fused kernel of the \
         stages `{first}` and `{second}` (the block says `fuse(on);`, so `gpu_batch!` runs them as one kernel); run \
         `cargo gust build`, or remove `fuse(on);` from the `gpu_batch!` block to run them as two kernels"
    )
}

/// The check of a fused pair's artifact: the kernel's own `require_artifact` says only that a strict profile needs one,
/// and a fused pair has a cure more than any other kernel (removing `fuse(on)`), so this item names both. It fails exactly when
/// the profile is strict and the kernel's descriptor carries no artifact, which is when the kernel's own check fails;
/// under `dev` and `cpu` it does nothing.
fn fused_artifact_check(module: &syn::Ident, first: &str, second: &str, auto: bool) -> TokenStream {
    let message = missing_fused_message(first, second, auto);
    quote! {
        const _: () = ::core::assert!(
            !::gust::profile::STRICT
                || !<#module::run as ::gust::Kernel>::DESCRIPTOR.artifacts.is_empty(),
            #message
        );
    }
}

/// What the grouping of `gpu_batch!` asks before it offers a pair to one kernel: the pair as the hidden clause spells
/// it (`input`, the tokens a `gpu_task!` of a batch holds), planned and checked as its expansion would, without
/// expanding. The number of storage buffers the fused kernel binds, or the reason the pair cannot be one kernel.
pub(crate) fn check_fused(input: TokenStream, environment: &Environment) -> Result<usize, String> {
    let reason = |error: syn::Error| {
        let text = error.to_string();
        match text
            .strip_prefix('[')
            .and_then(|rest| rest.split_once("] "))
        {
            Some((_, message)) => message.to_owned(),
            None => text,
        }
    };
    let mut parsed = diagnostics::parse2::<Input>(Code::TaskForm, input).map_err(reason)?;
    let Some(second) = parsed.second.take() else {
        return Err("the pair is not written as a fused clause".to_owned());
    };
    let chain = parsed.batch.as_ref().is_some_and(|clause| clause.chain);
    let elide = parsed.batch.as_ref().is_some_and(|clause| clause.elide);
    let first = plan_of(parsed, Profile::Other).map_err(reason)?;
    let second = plan_of(*second, Profile::Other).map_err(reason)?;
    fused_plan(first, second, chain, elide)
        .and_then(|fused| fused.check_storage(environment))
        .map_err(reason)
}

/// The identifier of a stage's name, for the handle the chain's second stage reads: raw when the name is a keyword.
fn handle_ident(name: &str) -> syn::Ident {
    let plain = syn::Ident::new(name, proc_macro2::Span::call_site());
    let tokens = TokenStream::from(proc_macro2::TokenTree::Ident(plain));
    diagnostics::parse2::<syn::Ident>(Code::TaskForm, tokens)
        .unwrap_or_else(|_| syn::Ident::new_raw(name, proc_macro2::Span::call_site()))
}

/// [`Plan::fused`] of the two plans of a pair. A chain (the hidden clause `fused("<name>", chain);`) first has its second
/// plan told which stage it reads from a local ([`prepare_chain`]).
fn fused_plan(first: Plan, mut second: Plan, chain: bool, elide: bool) -> syn::Result<Plan> {
    if chain {
        prepare_chain(&first, &mut second, !elide)?;
    }
    Plan::fused(first, second)
}

/// What a chain asks of its two plans before they are fused, each refusal by name: the first stage has a name, its result
/// is a `u32`, `i32` or `f32`, and the second stage binds that handle as a read view of the same element. The second
/// plan then drops that binding (the first result is the fused kernel's own, not a buffer it reads) and carries the link
/// ([`TaskPlan::fused`] rewrites the second stage's reads).
fn prepare_chain(first: &Plan, second: &mut Plan, stored: bool) -> syn::Result<()> {
    let Some(a) = first.task.as_ref().and_then(|task| task.batch.as_ref()) else {
        unreachable!("a fused member is a stage of a batch")
    };
    let refuse = |message: &str| Err(batch_form(&a.builder, message));
    let Some(producer) = a.name.clone().filter(|name| !name.is_empty()) else {
        return refuse("a chain's first stage is named by its `let`");
    };
    let result = first
        .bindings
        .iter()
        .find(|binding| binding.name == OUT)
        .and_then(|binding| match &binding.kind {
            Kind::Slice { element, .. } => Some(element.host.to_string().replace(' ', "")),
            _ => None,
        });
    let element = match result.as_deref() {
        Some("::core::primitive::u32") => ChainElement::U32,
        Some("::core::primitive::i32") => ChainElement::I32,
        Some("::core::primitive::f32") => ChainElement::F32,
        other => {
            return refuse(&format!(
                "a chain is fused for a `u32`, `i32` or `f32` first result, and `{}` is not one (a struct, an enum or a \
                 vector element is not offered)",
                other
                    .map(|host| host
                        .trim_start_matches("::core::primitive::")
                        .trim_start_matches("super::"))
                    .unwrap_or("a stage with no result")
            ));
        }
    };
    if !stored && element == ChainElement::F32 {
        // Read on the RTX 5090 (m14.pfcm2): with the store gone the product has one use, and the compiler contracts it
        // into the consumer's sum across the old stage boundary (hundreds of rows of 1000 differ in the bits).
        return refuse(
            "the store of an f32 chain is kept: without it the fused kernel may contract across the stage boundary",
        );
    }
    let read = second
        .bindings
        .iter()
        .position(|binding| binding.name.unraw() == producer.as_str());
    let Some(read) = read else {
        return refuse(
            "the second stage of a chain does not read the first one's result by its name",
        );
    };
    let same = matches!(
        &second.bindings[read].kind,
        Kind::Slice { mutable: false, element } if element.host.to_string().replace(' ', "") == result.as_deref().unwrap_or("")
    );
    if !same {
        return refuse(
            "the second stage of a chain reads the first one's result as another element type, or not as a read view",
        );
    }
    second.bindings.remove(read);
    let Some(b) = second.task.as_mut().and_then(|task| task.batch.as_mut()) else {
        unreachable!("a fused member is a stage of a batch")
    };
    b.chain = Some(ChainLink {
        producer,
        element,
        stored,
    });
    Ok(())
}

/// Whether the tokens mention the keyword `return`, at any depth of grouping.
fn mentions_return(tokens: TokenStream) -> bool {
    tokens.into_iter().any(|tree| match tree {
        proc_macro2::TokenTree::Ident(ident) => ident == "return",
        proc_macro2::TokenTree::Group(group) => mentions_return(group.stream()),
        _ => false,
    })
}

/// Whether the input continues with `fused ( "<name>" ) ;`, so that a shape expression that calls a function of that
/// name is not taken for the clause.
fn is_fused_clause(input: ParseStream) -> bool {
    let fork = input.fork();
    let parsed = (|| -> syn::Result<bool> {
        fork.parse::<syn::Ident>()?;
        let content;
        syn::parenthesized!(content in fork);
        content.parse::<syn::LitStr>()?;
        if content.parse::<Option<Token![,]>>()?.is_some() {
            content.parse::<syn::Ident>()?;
        }
        Ok(content.is_empty())
    })();
    parsed.unwrap_or(false) && fork.peek(Token![;])
}

/// GUST-E1028 in a crate with `limits = "portable"`: a deferred writer binds the buffers of the scatter stage it replaces
/// and one more (its row values and its bins), so a writer that reads many handles meets the floor of 8 storage buffers
/// before the generic check of the generated module does, and this message names the bins. In any other crate the macro
/// does not refuse: a device opened with `with_storage_buffers(n)` allows more, and its own error applies.
fn check_writer_buffers(plan: &Plan, environment: &Environment) -> syn::Result<()> {
    let Some(deferred) = plan
        .task
        .as_ref()
        .and_then(|task| task.deferred.as_ref())
        .filter(|deferred| !deferred.sync)
    else {
        return Ok(());
    };
    let portable = matches!(
        crate::manifest::read_dir(environment.manifest_dir.as_deref()),
        Ok(Some(declarations)) if declarations.limits.is_some()
    );
    let count = plan.buffers().count();
    if portable && count > 8 {
        return Err(diagnostics::error(
            Code::BatchDeferForm,
            &deferred.target,
            format!(
                "this deferred writer binds {count} storage buffers (the handles its body reads, the `count(n)` handle, and \
                 the two bins that GUST adds, its row values and `{0}.win`), and the portable floor allows 8: read fewer \
                 handles in this writer, or split it into two writers",
                deferred.target.unraw()
            ),
        ));
    }
    Ok(())
}
