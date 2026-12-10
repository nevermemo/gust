//! The lowering of `gpu_assert!` (slice m14.g3a1, D240) and of `gpu_log!` (slice m14.g4log, D344).
//!
//! The switch is `GUST_DEBUG=1`, read at expansion. With it off a `gpu_assert!` or `gpu_log!` statement emits nothing, so
//! the Slang of a kernel is the Slang of the same kernel without it. With it on, a kernel that has at least one assert
//! or log declares one more buffer, `__gust_debug`, after its own bindings, and a helper that records a failed assert in
//! it. Each assert lowers to a closed `if` that calls the helper with its site number and the dispatch-thread id, and the
//! invocation carries on (record, then run unchanged). Each log lowers to one call of a second helper,
//! `__gust_debug_log`, with its site number (numbered apart from the fault sites), the dispatch-thread id and four
//! argument words converted by the holes of its format; the helper exists only in a kernel that has a log.

use std::{cell::RefCell, fmt::Write as _};

use quote::ToTokens as _;
use syn::{spanned::Spanned as _, visit::Visit};

use super::{expressions::emit_expression, records::LineTable};
use crate::diagnostics::{self, Code};

/// The Slang name of the hidden debug buffer, and the descriptor's name for the parameter.
pub(crate) const DEBUG_BUFFER: &str = "__gust_debug";
/// The Slang helper that records one failed assert.
const FAULT_HELPER: &str = "__gust_debug_fault";
/// The Slang helper that records a fault of any kind (m14.g3fault): site, kind, element and two argument words.
const RECORD_HELPER: &str = "__gust_debug_record";
/// The Slang helper that records one `gpu_log!` line (m14.g4log): site, element and four argument words.
const LOG_HELPER: &str = "__gust_debug_log";
/// The private global that holds the dispatch-thread id of the running invocation in a text whose helpers, methods or
/// closures hold a divisor site (m14.helpers1): written once at kernel entry, read by the zero-divisor check of a helper.
pub(crate) const ELEMENT_GLOBAL: &str = "__gust_element";
/// The most argument words one `gpu_log!` line carries (`gust::debug::LOG_ARGUMENT_WORDS`).
pub(crate) const LOG_ARGUMENT_WORDS: usize = 4;

/// One `gpu_log!` site of a debug kernel: where it is written and its format string, in a table of its own numbered from 0
/// in the order the emitter meets the logs (m14.g4log). The file is the module's, added by the expander.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogSite {
    /// Counted from 1.
    pub line: u32,
    /// Counted from 1.
    pub column: u32,
    /// The format string as written (the literal's value).
    pub format: String,
}

/// What a `{..}` hole of a `gpu_log!` format converts its argument to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LogKind {
    /// `{u}`.
    Unsigned,
    /// `{i}`.
    Signed,
    /// `{f}`.
    Float,
    /// `{x}`.
    Hex,
}

/// One hole of a format: its conversion and its width in words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LogHole {
    pub(crate) kind: LogKind,
    pub(crate) lanes: u8,
}

/// A piece of a parsed format.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum LogPiece {
    /// Literal text, `{{` and `}}` already folded.
    Text(String),
    /// A hole.
    Hole(LogHole),
}

/// Parses a `gpu_log!` format: text with `{{` and `}}`, and the holes `{u} {i} {f} {x}` (one word) and `{u2} {u3} {u4}
/// {i2} {i4} {f2} {f3} {f4}` (that many words). This is a copy of `gust::debug::parse_log_format`, which this crate cannot
/// call (gust depends on it); both are asserted against one table of formats (`LOG_FORMAT_TABLE` in the tests of each), so
/// change neither alone.
pub(crate) fn parse_log_format(format: &str) -> Result<Vec<LogPiece>, String> {
    let bytes = format.as_bytes();
    let mut pieces = Vec::new();
    let mut text = String::new();
    let (mut i, mut start) = (0, 0);
    while i < bytes.len() {
        match bytes[i] {
            b'{' | b'}' if bytes.get(i + 1) == Some(&bytes[i]) => {
                text.push_str(&format[start..=i]);
                i += 2;
                start = i;
            }
            b'{' => {
                text.push_str(&format[start..i]);
                let Some(length) = format[i + 1..].find('}') else {
                    return Err("a `{` that is never closed: write `{{` for a brace".to_owned());
                };
                let hole = parse_log_hole(&format[i + 1..i + 1 + length])?;
                if !text.is_empty() {
                    pieces.push(LogPiece::Text(std::mem::take(&mut text)));
                }
                pieces.push(LogPiece::Hole(hole));
                i += length + 2;
                start = i;
            }
            b'}' => return Err("a lone `}`: write `}}` for a brace".to_owned()),
            _ => i += 1,
        }
    }
    text.push_str(&format[start..]);
    if !text.is_empty() {
        pieces.push(LogPiece::Text(text));
    }
    Ok(pieces)
}

fn parse_log_hole(code: &str) -> Result<LogHole, String> {
    let kind = match code.as_bytes().first() {
        Some(b'u') => LogKind::Unsigned,
        Some(b'i') => LogKind::Signed,
        Some(b'f') => LogKind::Float,
        Some(b'x') => LogKind::Hex,
        _ => {
            return Err(format!(
                "`{{{code}}}` is not a log placeholder: use u, i, f or x, with a width of 2 to 4 for a vector (`{{f3}}`)"
            ));
        }
    };
    let lanes = match &code[1..] {
        "" => 1,
        "2" => 2,
        "3" => 3,
        "4" => 4,
        _ => {
            return Err(format!(
                "`{{{code}}}` is not a log placeholder: the width is 2, 3 or 4, and nothing else follows the letter"
            ));
        }
    };
    if kind == LogKind::Hex && lanes != 1 {
        return Err(format!(
            "`{{{code}}}`: `x` takes one word (`{{x}}`), not a vector"
        ));
    }
    if kind == LogKind::Signed && lanes == 3 {
        return Err(
            "`{i3}`: there is no three-word signed vector type yet (`gust::math` has no `IVec3`)"
                .to_owned(),
        );
    }
    Ok(LogHole { kind, lanes })
}

/// A `gpu_log!` that parsed: its format, the pieces of the format and its arguments, in order.
pub(crate) struct LogCall {
    pub(crate) format: syn::LitStr,
    pub(crate) pieces: Vec<LogPiece>,
    pub(crate) arguments: Vec<syn::Expr>,
}

impl LogCall {
    /// The holes of the format, in order.
    pub(crate) fn holes(&self) -> impl Iterator<Item = LogHole> + '_ {
        self.pieces.iter().filter_map(|piece| match piece {
            LogPiece::Hole(hole) => Some(*hole),
            LogPiece::Text(_) => None,
        })
    }
}

/// Whether `mac` is a `gpu_log!`, written bare or by a path ending in its name (`gust::gpu_log!`).
pub(crate) fn is_log(mac: &syn::Macro) -> bool {
    mac.path
        .segments
        .last()
        .is_some_and(|segment| segment.ident == "gpu_log")
}

/// The format and the arguments of a `gpu_log!`, or GUST-E0775: one string literal, then one expression per hole, at most
/// [`LOG_ARGUMENT_WORDS`] words in all. The arguments' own rules (a barrier call, an escaping jump) are the validator's.
pub(crate) fn parse_log(mac: &syn::Macro) -> syn::Result<LogCall> {
    fn form(span: impl quote::ToTokens, message: impl std::fmt::Display) -> syn::Error {
        diagnostics::error(Code::GpuLogForm, span, message)
    }
    let items = mac
        .parse_body_with(syn::punctuated::Punctuated::<syn::Expr, syn::Token![,]>::parse_terminated)
        .map_err(|error| {
            form(
                mac,
                format!(
                    "`gpu_log!` takes a format string and then its arguments, separated by commas: \
                     `gpu_log!(\"cell {{u}}\", cell);` ({error})"
                ),
            )
        })?;
    let mut items = items.into_iter();
    let Some(first) = items.next() else {
        return Err(form(
            mac,
            "`gpu_log!` needs a format string: `gpu_log!(\"cell {u}\", cell);`".to_owned(),
        ));
    };
    let mut literal = &first;
    while let syn::Expr::Group(group) = literal {
        literal = &group.expr;
    }
    let syn::Expr::Lit(syn::ExprLit {
        lit: syn::Lit::Str(format),
        ..
    }) = literal
    else {
        return Err(form(
            &first,
            "the format of `gpu_log!` is one string literal, read at compile time: a name, `concat!` or any other \
             expression is not"
                .to_owned(),
        ));
    };
    let format = format.clone();
    let pieces = parse_log_format(&format.value()).map_err(|reason| {
        form(
            &format,
            format!("the format of `gpu_log!` is not valid: {reason}"),
        )
    })?;
    let call = LogCall {
        format,
        pieces,
        arguments: items.collect(),
    };
    let words: usize = call.holes().map(|hole| usize::from(hole.lanes)).sum();
    if words > LOG_ARGUMENT_WORDS {
        return Err(form(
            &call.format,
            format!(
                "a `gpu_log!` line carries at most {LOG_ARGUMENT_WORDS} argument words and this format takes {words}: \
                 split it into two logs"
            ),
        ));
    }
    let holes = call.holes().count();
    if holes != call.arguments.len() {
        return Err(form(
            mac,
            format!(
                "the format of `gpu_log!` has {holes} placeholder(s) and the call has {} argument(s): one argument for \
                 each placeholder",
                call.arguments.len()
            ),
        ));
    }
    Ok(call)
}

/// What a site of a debug kernel checks (m14.g3fault). The record's word 4 carries the kind (`gust::debug::FaultKind`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SiteKind {
    /// A `gpu_assert!`.
    Assert,
    /// An index into a storage buffer.
    Index,
    /// A division or remainder with a divisor that is not a literal.
    Divisor,
}

/// One site of a debug kernel: a `gpu_assert!`, an index or a division, where it is written and what it checks. The file
/// is the module's, added by the expander.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssertSite {
    /// What the site checks.
    pub kind: SiteKind,
    /// Counted from 1.
    pub line: u32,
    /// Counted from 1.
    pub column: u32,
    /// The condition as its tokens print (spaced around punctuation), not the source text.
    pub text: String,
    /// The file the span of the site reports (m14.helpers1), `None` when the span has no real file. The expander records
    /// the kernel's own file for a site in it and names this file, in the same recorded form, for a site elsewhere: the
    /// helper of a shared `lib` module.
    pub file: Option<String>,
}

/// The file `span` reports, or `None` for the fallback span of a synthesized token stream (an empty name or one in
/// angle brackets).
fn site_file(span: proc_macro2::Span) -> Option<String> {
    let file = super::records::span_file(span);
    (!file.is_empty() && !file.starts_with('<')).then_some(file)
}

/// Whether `mac` is a `gpu_assert!`, written bare or by a path ending in its name (`gust::gpu_assert!`, the documented
/// export).
pub(crate) fn is_assert(mac: &syn::Macro) -> bool {
    mac.path
        .segments
        .last()
        .is_some_and(|segment| segment.ident == "gpu_assert")
}

/// The one condition expression of a `gpu_assert!`, or GUST-E0760.
pub(crate) fn parse_assert(mac: &syn::Macro) -> syn::Result<syn::Expr> {
    mac.parse_body::<syn::Expr>().map_err(|error| {
        diagnostics::error(
            Code::GpuAssertForm,
            mac,
            format!(
                "`gpu_assert!` takes exactly one boolean expression (no message, no format arguments, no trailing \
                 comma): `gpu_assert!(index < len);` ({error})"
            ),
        )
    })
}

/// The expressions a `gpu_assert!` or a `gpu_log!` evaluates, parsed by [`parse_assert`] or [`parse_log`]: the one
/// condition, or the arguments after the format. `None` for any other macro, and for a call that does not parse
/// (GUST-E0760, GUST-E0775: [`check_calls`] refuses those up front, at every entry of a stage body, so a pass over a
/// stage body never meets one).
///
/// This is the one definition of "what is inside a debug macro" that the passes over a generated stage body share (m15.dbg1s,
/// ruling Q19): a macro holds tokens, a syntax tree walk does not enter them, so every pass that reads a stage body reaches
/// the expressions through [`visit_call_arguments`] or [`visit_call_arguments_mut`], and none parses the tokens itself.
pub(crate) fn call_arguments(mac: &syn::Macro) -> Option<Vec<syn::Expr>> {
    if is_assert(mac) {
        parse_assert(mac).ok().map(|condition| vec![condition])
    } else if is_log(mac) {
        parse_log(mac).ok().map(|call| call.arguments)
    } else {
        None
    }
}

/// Runs `visitor` over the expressions of a `gpu_assert!` or a `gpu_log!` ([`call_arguments`]); `true` when `mac` is one
/// (the visitor then has read everything the call reads), `false` for any other macro or an unparsed call, which the caller
/// treats as it treated a macro before.
pub(crate) fn visit_call_arguments<V>(visitor: &mut V, mac: &syn::Macro) -> bool
where
    V: for<'ast> Visit<'ast>,
{
    let Some(arguments) = call_arguments(mac) else {
        return false;
    };
    for argument in &arguments {
        Visit::visit_expr(visitor, argument);
    }
    true
}

/// Runs `visitor` over the expressions of a `gpu_assert!` or a `gpu_log!` and writes them back into the call's tokens (the
/// format of a log is kept as it is); `true` when `mac` is one. The tokens are replaced only when a pass changed them.
pub(crate) fn visit_call_arguments_mut<V>(visitor: &mut V, mac: &mut syn::Macro) -> bool
where
    V: syn::visit_mut::VisitMut,
{
    let (mut arguments, format) = if is_assert(mac) {
        match parse_assert(mac) {
            Ok(condition) => (vec![condition], None),
            Err(_) => return false,
        }
    } else if is_log(mac) {
        match parse_log(mac) {
            Ok(call) => (call.arguments, Some(call.format)),
            Err(_) => return false,
        }
    } else {
        return false;
    };
    for argument in &mut arguments {
        syn::visit_mut::VisitMut::visit_expr_mut(visitor, argument);
    }
    let tokens = match format {
        Some(format) => quote::quote!(#format #(, #arguments)*),
        None => quote::quote!(#(#arguments)*),
    };
    if tokens.to_string() != mac.tokens.to_string() {
        mac.tokens = tokens;
    }
    true
}

/// GUST-E0760 or GUST-E0775 for the first `gpu_assert!` or `gpu_log!` of a stage body (at any depth, nested calls and
/// closures included) that [`parse_assert`] or [`parse_log`] refuses. A stage body is read by many passes (capture inference,
/// the lowering, the in-place, scatter and atomic rules, the fusion scan, the chain rewrite); none of them has a place to
/// report a malformed call and none may read it as "no reads", so the stage stops here, first, with the call's own error.
pub(crate) fn check_calls(body: &syn::Expr) -> syn::Result<()> {
    struct Check(Option<syn::Error>);
    impl<'ast> Visit<'ast> for Check {
        fn visit_macro(&mut self, mac: &'ast syn::Macro) {
            if self.0.is_some() {
                return;
            }
            let parsed = if is_assert(mac) {
                parse_assert(mac).map(|condition| vec![condition])
            } else if is_log(mac) {
                parse_log(mac).map(|call| call.arguments)
            } else {
                syn::visit::visit_macro(self, mac);
                return;
            };
            match parsed {
                Err(error) => self.0 = Some(error),
                Ok(arguments) => {
                    for argument in &arguments {
                        self.visit_expr(argument);
                    }
                }
            }
        }
    }
    let mut check = Check(None);
    check.visit_expr(body);
    check.0.map_or(Ok(()), Err)
}

/// The first `return`, `break` or `continue` of `condition` that leaves it (m14.g3a2): a `return` anywhere, a `break` or
/// `continue` outside every loop of the condition, or with a label the condition does not declare. A loop or a labelled
/// block of its own is fine, but the iterable of a `for` and the test of a `while` belong to the code around the loop.
/// A closure, an `async` block and a nested item are not entered: their `return` is their own.
pub(crate) fn escaping_exit(condition: &syn::Expr) -> Option<&'static str> {
    #[derive(Default)]
    struct Seek {
        found: Option<&'static str>,
        loops: usize,
        labels: Vec<String>,
    }
    impl Seek {
        fn within(
            &mut self,
            label: Option<&syn::Label>,
            is_loop: bool,
            walk: impl FnOnce(&mut Self),
        ) {
            self.loops += usize::from(is_loop);
            if let Some(label) = label {
                self.labels.push(label.name.ident.to_string());
            }
            walk(self);
            if label.is_some() {
                self.labels.pop();
            }
            self.loops -= usize::from(is_loop);
        }
        fn jump(&mut self, word: &'static str, label: Option<&syn::Lifetime>) {
            let inside = match label {
                Some(label) => self.labels.contains(&label.ident.to_string()),
                None => self.loops > 0,
            };
            if !inside && self.found.is_none() {
                self.found = Some(word);
            }
        }
    }
    impl<'ast> Visit<'ast> for Seek {
        fn visit_expr_return(&mut self, _: &'ast syn::ExprReturn) {
            self.found.get_or_insert("return");
        }
        fn visit_expr_break(&mut self, item: &'ast syn::ExprBreak) {
            self.jump("break", item.label.as_ref());
            syn::visit::visit_expr_break(self, item);
        }
        fn visit_expr_continue(&mut self, item: &'ast syn::ExprContinue) {
            self.jump("continue", item.label.as_ref());
        }
        fn visit_expr_loop(&mut self, item: &'ast syn::ExprLoop) {
            self.within(item.label.as_ref(), true, |seek| {
                syn::visit::visit_expr_loop(seek, item);
            });
        }
        fn visit_expr_while(&mut self, item: &'ast syn::ExprWhile) {
            self.visit_expr(&item.cond);
            self.within(item.label.as_ref(), true, |seek| {
                seek.visit_block(&item.body)
            });
        }
        fn visit_expr_for_loop(&mut self, item: &'ast syn::ExprForLoop) {
            self.visit_expr(&item.expr);
            self.within(item.label.as_ref(), true, |seek| {
                seek.visit_block(&item.body)
            });
        }
        fn visit_expr_block(&mut self, item: &'ast syn::ExprBlock) {
            self.within(item.label.as_ref(), false, |seek| {
                syn::visit::visit_expr_block(seek, item);
            });
        }
        fn visit_expr_closure(&mut self, _: &'ast syn::ExprClosure) {}
        fn visit_expr_async(&mut self, _: &'ast syn::ExprAsync) {}
        fn visit_item(&mut self, _: &'ast syn::Item) {}
    }
    let mut seek = Seek::default();
    seek.visit_expr(condition);
    seek.found
}

/// Runs the emitter's own check on the condition of a `gpu_assert!`, whichever way the switch is: the construct the
/// switch-on build refuses (a block, whatever it holds, or an `if` that gives a value, or an array comparison) is
/// refused with the same code and text with the switch off (m14.g3a2). The Slang it gives is dropped. The module-wide
/// lowering flags never decide whether a condition is accepted, so the plain lowering stands in for them here. The array
/// tables are the validator's own (the locals and constants of the function, the array fields of the module), with the
/// `Workgroup<[T; N]>` parameters the `spirv-route` guards add to the emitter's table (m14.wgcmp).
pub(crate) fn check_condition(
    condition: &syn::Expr,
    locals: &std::collections::HashMap<String, Option<u32>>,
    fields: &std::collections::HashMap<String, Option<u32>>,
) -> syn::Result<()> {
    let _scope = super::lowering::LoweringScope::enter(super::lowering::Lowering::default());
    let _arrays = super::arrays::ArrayScope::enter(locals.clone());
    let _fields = super::arrays::FieldScope::enter(fields.clone());
    emit_expression(condition).map(drop)
}

/// Whether the switch is on: `GUST_DEBUG=1` in the process environment, or the value a test forced.
pub(crate) fn switch_on() -> bool {
    FORCED.with(|forced| {
        forced
            .borrow()
            .unwrap_or_else(|| std::env::var_os("GUST_DEBUG").is_some_and(|value| value == "1"))
    })
}

thread_local! {
    static FORCED: RefCell<Option<bool>> = const { RefCell::new(None) };
    static SCOPE: RefCell<Option<Scope>> = const { RefCell::new(None) };
}

/// Forces the switch on this thread until the guard drops: the unit tests do not touch the process environment.
#[cfg(test)]
pub(crate) fn force_switch(on: bool) -> ForceGuard {
    let previous = FORCED.with(|forced| forced.replace(Some(on)));
    ForceGuard(previous)
}

#[cfg(test)]
pub(crate) struct ForceGuard(Option<bool>);

#[cfg(test)]
impl Drop for ForceGuard {
    fn drop(&mut self) {
        FORCED.with(|forced| *forced.borrow_mut() = self.0);
    }
}

/// The state of one debug kernel's emission: the invocation name, the storage buffers, whether the automatic checks are
/// on (`debug = "off"` turns them off, the asserts stay), how many nested pauses are open and the sites found so far.
struct Scope {
    invocation: String,
    resources: Vec<String>,
    automatic: bool,
    paused: usize,
    sites: Vec<AssertSite>,
    log_sites: Vec<LogSite>,
}

/// Open while a debug kernel's statements are emitted.
pub(super) struct DebugScope;

impl DebugScope {
    pub(super) fn enter(invocation: &str, resources: &[String], automatic: bool) -> Self {
        SCOPE.with(|scope| {
            *scope.borrow_mut() = Some(Scope {
                invocation: invocation.to_owned(),
                resources: resources.to_vec(),
                automatic,
                paused: 0,
                sites: Vec::new(),
                log_sites: Vec::new(),
            });
        });
        Self
    }

    /// The scope of the helpers, methods and closures of a debug kernel (m14.helpers1, helper mode): the invocation is
    /// the private global [`ELEMENT_GLOBAL`], the resource list is empty (a helper's array parameter named like a kernel
    /// buffer is no storage buffer, and a helper holds no index into one: GUST-E0111) and the automatic checks are on.
    /// [`DebugScope::to_kernel`] switches it to the kernel's own, keeping the sites found so far.
    pub(super) fn enter_helper() -> Self {
        Self::enter(ELEMENT_GLOBAL, &[], true)
    }

    /// Switches a helper-mode scope to kernel mode: the invocation name and the storage buffers of the kernel. One site
    /// table runs through both, so the sites of the helpers come first.
    pub(super) fn to_kernel(&self, invocation: &str, resources: &[String], automatic: bool) {
        SCOPE.with(|scope| {
            if let Some(scope) = scope.borrow_mut().as_mut() {
                invocation.clone_into(&mut scope.invocation);
                resources.clone_into(&mut scope.resources);
                scope.automatic = automatic;
            }
        });
    }

    /// The fault sites and the log sites found, closing the scope.
    pub(super) fn finish(self) -> (Vec<AssertSite>, Vec<LogSite>) {
        SCOPE
            .with(|scope| scope.borrow_mut().take())
            .map(|scope| (scope.sites, scope.log_sites))
            .unwrap_or_default()
    }
}

impl Drop for DebugScope {
    fn drop(&mut self) {
        SCOPE.with(|scope| *scope.borrow_mut() = None);
    }
}

/// The number of `gpu_assert!` statements in `block`.
pub(super) fn count_asserts(block: &syn::Block) -> usize {
    #[derive(Default)]
    struct Count(usize);
    impl<'ast> Visit<'ast> for Count {
        fn visit_stmt_macro(&mut self, item: &'ast syn::StmtMacro) {
            if is_assert(&item.mac) {
                self.0 += 1;
            }
        }
    }
    let mut count = Count::default();
    count.visit_block(block);
    count.0
}

/// The number of `gpu_log!` statements in `block`.
pub(super) fn count_logs(block: &syn::Block) -> usize {
    #[derive(Default)]
    struct Count(usize);
    impl<'ast> Visit<'ast> for Count {
        fn visit_stmt_macro(&mut self, item: &'ast syn::StmtMacro) {
            if is_log(&item.mac) {
                self.0 += 1;
            }
        }
    }
    let mut count = Count::default();
    count.visit_block(block);
    count.0
}

/// Whether the `#[kernel(..)]` attribute among `attrs` says `debug = "off"` (m14.g3fault). The form is checked where the
/// options are parsed (GUST-E0764); this reader only looks for the one accepted spelling.
// E0764 is reported first by `kernel_attribute_facts`, so a malformed `debug` never reaches the emitter.
pub(crate) fn debug_off(attrs: &[syn::Attribute]) -> bool {
    let Some(attribute) = attrs
        .iter()
        .find(|attribute| attribute.path().is_ident("kernel"))
    else {
        return false;
    };
    let mut off = false;
    let _ = crate::diagnostics::parse_nested_meta(
        attribute,
        crate::diagnostics::Code::DebugOffForm,
        |meta| {
            if meta.path.is_ident("debug") {
                let value: syn::LitStr = meta.value()?.parse()?;
                off |= value.value() == "off";
            } else if meta.input.peek(syn::token::Paren) {
                let content;
                syn::parenthesized!(content in meta.input);
                content.parse::<proc_macro2::TokenStream>()?;
            } else if meta.input.peek(syn::Token![=]) {
                meta.value()?.parse::<syn::Expr>()?;
            }
            Ok(())
        },
    );
    off
}

/// The prefix of the inert marker a generator puts on the kernel it builds under `GUST_DEBUG=1` (m15.dbg1a): a doc
/// attribute that no pass reads but the error texts of E0762, E0763 and E0777 and that the module expansion removes
/// ([`is_generated_marker`]), so it is in no Slang, key, record or rustdoc. It exists only with the switch on.
pub(crate) const GENERATED_MARKER: &str = "__gust_generated:";

/// The text of the marker for the generator `form`: `par_for!`, `gpu_task!`, `gpu_batch!` or `#[gpu_fn]`.
pub(crate) fn generated_marker(form: &str) -> String {
    format!("{GENERATED_MARKER}{form}")
}

fn marker_text(attribute: &syn::Attribute) -> Option<String> {
    let syn::Meta::NameValue(pair) = &attribute.meta else {
        return None;
    };
    let syn::Expr::Lit(syn::ExprLit {
        lit: syn::Lit::Str(text),
        ..
    }) = &pair.value
    else {
        return None;
    };
    let text = text.value();
    (pair.path.is_ident("doc") && text.starts_with(GENERATED_MARKER)).then_some(text)
}

/// Whether `attribute` is the marker of [`generated_marker`].
pub(crate) fn is_generated_marker(attribute: &syn::Attribute) -> bool {
    marker_text(attribute).is_some()
}

/// The generator whose marker is among `attrs`, if any.
pub(crate) fn generated_form(attrs: &[syn::Attribute]) -> Option<String> {
    attrs.iter().find_map(marker_text).map(|text| {
        text.strip_prefix(GENERATED_MARKER)
            .unwrap_or_default()
            .to_owned()
    })
}

/// The sentence that tells how to opt a generated kernel out of the automatic checks, in the spelling of the generator
/// that built it (D240: the error names `debug = "off"` in the form the user wrote); `None` for a kernel that carries no
/// marker, whose texts name `#[kernel(..)]`.
pub(crate) fn generated_opt_out(attrs: &[syn::Attribute]) -> Option<String> {
    let form = generated_form(attrs)?;
    Some(match form.as_str() {
        "#[gpu_fn]" => "add `debug = \"off\"` to this `#[gpu_fn(..)]`".to_owned(),
        "gpu_batch!" => {
            "add `debug = \"off\";` in front of this stage of the `gpu_batch!`".to_owned()
        }
        "gpu_task!" => "add `debug = \"off\";` in front of this `gpu_task!`".to_owned(),
        _ => "add `debug = \"off\";` in front of the loop of this `par_for!`".to_owned(),
    })
}

/// The one definition of a divisor site that is a binary expression (m14.helpers1): a `/`, `%`, `/=` or `%=` whose divisor
/// is not a literal. [`count_checks`] (the kernel's own body) and [`divisor_lines`] (the helpers) both ask it, so the two
/// cannot drift: a form one counted and the other did not would be a silent skip.
fn is_divisor_binary(item: &syn::ExprBinary) -> bool {
    matches!(
        item.op,
        syn::BinOp::Div(_)
            | syn::BinOp::Rem(_)
            | syn::BinOp::DivAssign(_)
            | syn::BinOp::RemAssign(_)
    ) && !super::operators::is_literal_operand(&item.right)
}

/// The one definition of a divisor site that is a method call (m14.helpers1): a `rem_euclid` whose argument is not a
/// literal. See [`is_divisor_binary`].
fn is_divisor_method(item: &syn::ExprMethodCall) -> bool {
    crate::names::ident_is(&item.method, "rem_euclid")
        && item.args.len() == 1
        && !super::operators::is_literal_operand(&item.args[0])
}

/// The number of automatic check sites a kernel body may have (m14.g3fault): an index whose base names a storage buffer,
/// a `/`, `%`, `/=` or `%=` whose divisor is not a literal, and a `rem_euclid` whose argument is not a literal. It
/// mirrors the emitter's own tests (`is_literal_operand`), but the final word is the emitter's: the kernel is emitted
/// again without checks when its emission found no site (`emit_kernel_in`). A closure is not entered: its body is emitted
/// outside the debug scope and is not instrumented.
///
/// A `load` or `store` on a texture parameter (`textures`) of a compute kernel is a site too (m15.texelchk).
///
/// `pixel` is `Some((own index, read-write storage resources))` for a pixel kernel and `None` for a compute kernel.
/// In a pixel kernel the one write the shape requires (D120), `out[own] = value` for a read-write buffer `out` and
/// `own` the own index in the spelling the shape classifier accepts (`validate::classify::own_index`, the classifier's
/// own recognition), is not a site: it is in bounds by construction, because the host refuses a pixel read-write output
/// whose length is not exactly the call's element count (D127), so there is no check to skip and D240 ("never a silent
/// skip") holds. Every other index of a storage buffer, and every divisor that is not a literal (a float division
/// included: the macro sees no types), is still a site.
pub(super) fn count_checks(
    block: &syn::Block,
    resources: &[String],
    textures: &[String],
    pixel: Option<(&crate::validate::classify::Own, &[String])>,
) -> usize {
    struct Count<'a> {
        found: usize,
        resources: &'a [String],
        textures: &'a [String],
        pixel: Option<(&'a crate::validate::classify::Own, &'a [String])>,
    }
    impl<'ast> Visit<'ast> for Count<'_> {
        fn visit_expr_assign(&mut self, item: &'ast syn::ExprAssign) {
            if let (Some((own, outputs)), syn::Expr::Index(target)) =
                (self.pixel, crate::names::peel_expr(&item.left))
                && base_resource(&target.expr).is_some_and(|name| outputs.contains(&name))
                && own.is(&target.index)
            {
                // The own-index write of a pixel kernel: its index and its value are still visited.
                self.visit_expr(&target.index);
                self.visit_expr(&item.right);
                return;
            }
            syn::visit::visit_expr_assign(self, item);
        }
        /// The arguments of a `gpu_log!` are kernel expressions the emitter checks, so they count (m14.g4log). The
        /// condition of a `gpu_assert!` stays unvisited, as before.
        fn visit_stmt_macro(&mut self, item: &'ast syn::StmtMacro) {
            if is_log(&item.mac)
                && let Ok(call) = parse_log(&item.mac)
            {
                for argument in &call.arguments {
                    self.visit_expr(argument);
                }
            }
        }
        fn visit_expr_index(&mut self, item: &'ast syn::ExprIndex) {
            if base_resource(&item.expr).is_some_and(|name| self.resources.contains(&name)) {
                self.found += 1;
            }
            syn::visit::visit_expr_index(self, item);
        }
        fn visit_expr_binary(&mut self, item: &'ast syn::ExprBinary) {
            if is_divisor_binary(item) {
                self.found += 1;
            }
            syn::visit::visit_expr_binary(self, item);
        }
        fn visit_expr_method_call(&mut self, item: &'ast syn::ExprMethodCall) {
            if is_divisor_method(item) {
                self.found += 1;
            }
            // A `load` or `store` on a texture parameter of a compute kernel (m15.texelchk); a pixel kernel has no debug
            // buffer, so its texel accesses are not sites.
            if self.pixel.is_none() && super::texture::is_texel_access(item, self.textures) {
                self.found += 1;
            }
            syn::visit::visit_expr_method_call(self, item);
        }
        fn visit_expr_closure(&mut self, _: &'ast syn::ExprClosure) {}
        fn visit_item(&mut self, _: &'ast syn::Item) {}
    }
    let mut count = Count {
        found: 0,
        resources,
        textures,
        pixel,
    };
    count.visit_block(block);
    count.found
}

/// Whether the body of a compute kernel has a texel `load` or `store` the emitter checks (m15.texelchk): one on a texture
/// parameter of `textures`, outside a closure and outside the condition of a `gpu_assert!` (the arguments of a
/// `gpu_log!` count, as in [`count_checks`]).
pub(super) fn has_texel_site(block: &syn::Block, textures: &[String]) -> bool {
    struct Find<'a> {
        textures: &'a [String],
        found: bool,
    }
    impl<'ast> Visit<'ast> for Find<'_> {
        fn visit_stmt_macro(&mut self, item: &'ast syn::StmtMacro) {
            if is_log(&item.mac)
                && let Ok(call) = parse_log(&item.mac)
            {
                for argument in &call.arguments {
                    self.visit_expr(argument);
                }
            }
        }
        fn visit_expr_method_call(&mut self, item: &'ast syn::ExprMethodCall) {
            if super::texture::is_texel_access(item, self.textures) {
                self.found = true;
            }
            syn::visit::visit_expr_method_call(self, item);
        }
        fn visit_expr_closure(&mut self, _: &'ast syn::ExprClosure) {}
        fn visit_item(&mut self, _: &'ast syn::Item) {}
    }
    let mut find = Find {
        textures,
        found: false,
    };
    find.visit_block(block);
    find.found
}

/// One divisor site in a helper, a method or a closure that the kernel can reach (m14.helpers1): where it is, for the
/// message of GUST-E0765.
pub(super) struct HelperSite {
    /// The function that holds it, or `a closure of the kernel`.
    pub(super) function: String,
    /// Counted from 1.
    pub(super) line: u32,
}

/// Every identifier in `tokens`, groups and macro arguments included, unraw.
fn collect_idents(tokens: proc_macro2::TokenStream, into: &mut std::collections::HashSet<String>) {
    use syn::ext::IdentExt as _;
    for tree in tokens {
        match tree {
            proc_macro2::TokenTree::Ident(ident) => {
                into.insert(ident.unraw().to_string());
            }
            proc_macro2::TokenTree::Group(group) => collect_idents(group.stream(), into),
            _ => {}
        }
    }
}

/// The divisor sites of a function body for the checks of a helper, closures included: the same forms
/// [`count_checks`] counts (a `/`, `%`, `/=` or `%=` whose divisor is not a literal, a `rem_euclid` whose argument is not).
/// With `closures_only` only the sites inside a closure count (the kernel's own body is counted apart).
fn divisor_lines(block: &syn::Block, closures_only: bool) -> Vec<u32> {
    struct Count {
        lines: Vec<u32>,
        closure_depth: usize,
        closures_only: bool,
    }
    impl Count {
        fn counts(&self) -> bool {
            !self.closures_only || self.closure_depth > 0
        }
    }
    impl<'ast> Visit<'ast> for Count {
        fn visit_expr_binary(&mut self, item: &'ast syn::ExprBinary) {
            if self.counts() && is_divisor_binary(item) {
                self.lines.push(item.span().start().line as u32);
            }
            syn::visit::visit_expr_binary(self, item);
        }
        fn visit_expr_method_call(&mut self, item: &'ast syn::ExprMethodCall) {
            if self.counts() && is_divisor_method(item) {
                self.lines.push(item.span().start().line as u32);
            }
            syn::visit::visit_expr_method_call(self, item);
        }
        fn visit_expr_closure(&mut self, item: &'ast syn::ExprClosure) {
            self.closure_depth += 1;
            syn::visit::visit_expr_closure(self, item);
            self.closure_depth -= 1;
        }
        fn visit_item(&mut self, _: &'ast syn::Item) {}
    }
    let mut count = Count {
        lines: Vec::new(),
        closure_depth: 0,
        closures_only,
    };
    count.visit_block(block);
    count.lines
}

/// The divisor sites of the helpers, methods and closures a kernel can reach (m14.helpers1), in source order.
///
/// Reachability is a superset, on purpose: a function is reached when its name is an identifier anywhere in the kernel's
/// tokens (macro arguments such as a `gpu_assert!` condition or a `gpu_log!` argument included, which `syn::visit` does
/// not enter), or in the tokens of a function that is reached. A name that draws no call-graph edge still counts; when in
/// doubt a function is reachable. Over-approximation costs a buffer, never a check. `items` is the module's own list, the
/// merged one for an importer; sibling kernels are not emitted, so they are not read.
pub(super) fn helper_sites(
    items: &[syn::Item],
    kernel: &syn::ItemFn,
) -> syn::Result<Vec<HelperSite>> {
    use syn::ext::IdentExt as _;
    let is_kernel = |function: &syn::ItemFn| {
        function
            .attrs
            .iter()
            .any(|attribute| attribute.path().is_ident("kernel"))
    };
    // (the name the call graph and the reader match on, the name a message shows, the body)
    let mut bodies: Vec<(String, String, &syn::Block)> = Vec::new();
    for item in items {
        match item {
            syn::Item::Fn(function) if !is_kernel(function) => {
                let name = function.sig.ident.unraw().to_string();
                bodies.push((name.clone(), name, &function.block));
            }
            syn::Item::Impl(block) => {
                for inner in &block.items {
                    if let syn::ImplItem::Fn(method) = inner {
                        let name = method.sig.ident.unraw().to_string();
                        let shown = match &*block.self_ty {
                            syn::Type::Path(path) => path.path.segments.last().map_or_else(
                                || name.clone(),
                                |segment| format!("{}::{name}", segment.ident.unraw()),
                            ),
                            _ => name.clone(),
                        };
                        bodies.push((name, shown, &method.block));
                    }
                }
            }
            // A trait's default method body is GUST-E0124 (the validator refuses it first), so a trait has no body to read.
            _ => {}
        }
    }
    let mut reached = std::collections::HashSet::new();
    collect_idents(kernel.block.to_token_stream(), &mut reached);
    loop {
        let before = reached.len();
        for (name, _, block) in &bodies {
            if reached.contains(name) {
                collect_idents(block.to_token_stream(), &mut reached);
            }
        }
        if reached.len() == before {
            break;
        }
    }
    // The guard (m14.helpers1): the real call graph, with its edges by name, may not reach a function that the reader above
    // left out. Every call has its callee's name among the identifiers the reader collects, so this cannot fire today; it
    // stands so that a future call form in the graph that the token reader misses is a compile error, never a silent skip
    // of a check (D240).
    let missed: Vec<String> = crate::validate::callgraph::reached_names(items, kernel)
        .into_iter()
        .filter(|name| !reached.contains(name))
        .collect();
    if let Some(error) = reader_gap(missed, kernel) {
        return Err(error);
    }
    let mut sites = Vec::new();
    for (name, shown, block) in &bodies {
        if reached.contains(name) {
            for line in divisor_lines(block, false) {
                sites.push(HelperSite {
                    function: shown.clone(),
                    line,
                });
            }
        }
    }
    for line in divisor_lines(&kernel.block, true) {
        sites.push(HelperSite {
            function: "a closure of the kernel".to_owned(),
            line,
        });
    }
    Ok(sites)
}

/// The error of the guard of [`helper_sites`]: `missed` are the functions the real call graph reaches and the reader of
/// helpers does not (GUST-E0777, at the kernel's signature); `None` when there are none.
fn reader_gap(mut missed: Vec<String>, kernel: &syn::ItemFn) -> Option<syn::Error> {
    if missed.is_empty() {
        return None;
    }
    missed.sort();
    let opt_out = generated_opt_out(&kernel.attrs)
        .unwrap_or_else(|| "add `debug = \"off\"` to this kernel's `#[kernel(..)]`".to_owned());
    Some(diagnostics::error(
        Code::DebugReaderGap,
        &kernel.sig,
        format!(
            "the call graph reaches `{}` from this kernel but the `GUST_DEBUG` reader of helpers does not, so its divisor \
             checks would be skipped (D240): {opt_out} or build without \
             `GUST_DEBUG`, and report the call form",
            missed.join("`, `")
        ),
    ))
}

/// The guard's error for a call graph that reaches `missed` (the test of the guard: the two readers agree today, so the
/// error is built from a made-up set).
#[cfg(test)]
pub(crate) fn reader_gap_for_test(missed: &[&str], kernel: &syn::ItemFn) -> Option<syn::Error> {
    reader_gap(
        missed.iter().map(|name| (*name).to_owned()).collect(),
        kernel,
    )
}

/// The emitted name of the single identifier `expression` is, if it is one.
fn base_resource(expression: &syn::Expr) -> Option<String> {
    match expression {
        syn::Expr::Path(path) if path.qself.is_none() => {
            path.path.get_ident().map(super::types::emit_ident)
        }
        syn::Expr::Paren(paren) => base_resource(&paren.expr),
        syn::Expr::Group(group) => base_resource(&group.expr),
        _ => None,
    }
}

/// Registers one automatic site and returns its number and the invocation name, or `None` when no check is wanted: no
/// debug scope, `debug = "off"`, or a pause is open.
fn automatic_site(
    kind: SiteKind,
    span: proc_macro2::Span,
    text: String,
) -> Option<(usize, String)> {
    SCOPE.with(|scope| {
        let mut scope = scope.borrow_mut();
        let scope = scope.as_mut()?;
        if !scope.automatic || scope.paused > 0 {
            return None;
        }
        let start = span.start();
        scope.sites.push(AssertSite {
            kind,
            line: start.line as u32,
            column: start.column as u32 + 1,
            text,
            file: site_file(span),
        });
        Some((scope.sites.len() - 1, scope.invocation.clone()))
    })
}

/// `position`, the emitted index of `item`, wrapped in the check when `item` indexes a storage buffer of a debug kernel
/// (`buf[__gust_chk(i, __gpu_len_buf, site, id)]`); otherwise `position` itself. Call it for a base that is not an array
/// of the tables.
pub(super) fn checked_index(item: &syn::ExprIndex, position: String) -> String {
    let Some(name) = base_resource(&item.expr) else {
        return position;
    };
    let is_resource = SCOPE.with(|scope| {
        scope
            .borrow()
            .as_ref()
            .is_some_and(|scope| scope.resources.contains(&name))
    });
    if !is_resource {
        return position;
    }
    match automatic_site(
        SiteKind::Index,
        item.span(),
        item.to_token_stream().to_string(),
    ) {
        Some((id, invocation)) => {
            format!("__gust_chk({position}, __gpu_len_{name}, {id}u, {invocation})")
        }
        None => position,
    }
}

/// The helper of the texel check (m15.texelchk): `__gust_tchk(texel, size, site, element)` records an index fault of the
/// first axis outside the texture (x against the width, else y against the height: the index and the length of that
/// axis) and returns the texel unchanged, so the access that follows is the release one, as for a buffer. Declared in a
/// debug kernel that has a texture parameter, after the other helpers.
pub(super) fn texel_declaration() -> String {
    format!(
        "uint2 __gust_tchk(uint2 p, uint2 size, uint site, uint3 element)\n{{\n    \
         if (p.x >= size.x) {{ {RECORD_HELPER}(site, 1u, element, p.x, size.x); }}\n    \
         else if (p.y >= size.y) {{ {RECORD_HELPER}(site, 1u, element, p.y, size.y); }}\n    \
         return p;\n}}\n\n"
    )
}

/// `texel`, the emitted `uint2(x, y)` of a `load` or `store` on the texture `name`, wrapped in the texel check when the
/// kernel is a debug kernel with automatic checks (`__gust_tchk(texel, uint2(__gpu_width_t, __gpu_height_t), site,
/// id)`); otherwise `texel` itself. The dimensions are the locals the prologue reads under the switch.
pub(super) fn checked_texel(call: &syn::ExprMethodCall, name: &str, texel: String) -> String {
    match automatic_site(
        SiteKind::Index,
        call.span(),
        call.to_token_stream().to_string(),
    ) {
        Some((id, invocation)) => format!(
            "__gust_tchk({texel}, uint2(__gpu_width_{name}, __gpu_height_{name}), {id}u, {invocation})"
        ),
        None => texel,
    }
}

/// `divisor`, the emitted divisor of `whole` (a `/`, `%`, `/=`, `%=` or `rem_euclid`), wrapped in the zero check when
/// the kernel is a debug kernel with automatic checks (`__gust_zchk(b, site, id)`); otherwise `divisor` itself.
pub(super) fn checked_divisor(
    whole: &impl syn::spanned::Spanned,
    tokens: String,
    divisor: String,
) -> String {
    match automatic_site(SiteKind::Divisor, whole.span(), tokens) {
        Some((id, invocation)) => format!("__gust_zchk({divisor}, {id}u, {invocation})"),
        None => divisor,
    }
}

/// Runs `emit` with the automatic checks paused: the text it returns has no site (used where the emitter writes one
/// place twice, so one access gets one site).
pub(super) fn without_checks<T>(emit: impl FnOnce() -> T) -> T {
    SCOPE.with(|scope| {
        if let Some(scope) = scope.borrow_mut().as_mut() {
            scope.paused += 1;
        }
    });
    let result = emit();
    SCOPE.with(|scope| {
        if let Some(scope) = scope.borrow_mut().as_mut() {
            scope.paused -= 1;
        }
    });
    result
}

/// The declarations of a debug kernel: the buffer at `binding`, the helper that records a fault of any kind, the assert's
/// helper and the check helpers of the automatic sites.
///
/// Every access is atomic. The cursor counts attempts and stops at 2^31, so it never wraps; a record is written only
/// when its slot is inside the capacity the host put in word 1 of the header. Word 4 of a record is its kind (0 assert,
/// 1 index, 2 zero divisor), words 5 and 6 the index and the length of an index fault.
///
/// With `with_logs` the text ends with the helper of `gpu_log!` (m14.g4log): its own cursor (word 4), its own capacity
/// (word 2, written by the host, 0 meaning no log region) and its records after the fault records, 8 words each: site,
/// element, four argument words. Without it the text is what it was before logs existed, byte for byte.
#[cfg(test)]
pub(crate) fn declarations(binding: u32, with_logs: bool) -> String {
    declarations_for(binding, with_logs, false, false)
}

/// [`declarations`] with the two additions of helper mode (m14.helpers1). `element_global` declares the private global
/// [`ELEMENT_GLOBAL`] (two lines more: the declaration and a blank line); the kernel stores its invocation id there at
/// entry. `differentiable` marks the float overloads of the zero-divisor check `[Differentiable]`, as `mark_scalar_float`
/// marks `__gust_div`: they return their operand, so a derivative flows through. Both false is the text of D365, byte for
/// byte.
pub(crate) fn declarations_for(
    binding: u32,
    with_logs: bool,
    element_global: bool,
    differentiable: bool,
) -> String {
    let mut text = String::new();
    writeln!(
        text,
        "[[vk::binding({binding}, 0)]] RWStructuredBuffer<Atomic<uint>> {DEBUG_BUFFER};"
    )
    .unwrap();
    writeln!(text).unwrap();
    if element_global {
        writeln!(text, "static uint3 {ELEMENT_GLOBAL};").unwrap();
        writeln!(text).unwrap();
    }
    writeln!(
        text,
        "void {RECORD_HELPER}(uint site, uint kind, uint3 element, uint a, uint b)"
    )
    .unwrap();
    writeln!(text, "{{").unwrap();
    writeln!(text, "    uint capacity = {DEBUG_BUFFER}[1].load();").unwrap();
    writeln!(text, "    if ({DEBUG_BUFFER}[3].load() >= 2147483648u)").unwrap();
    writeln!(text, "    {{").unwrap();
    writeln!(text, "        return;").unwrap();
    writeln!(text, "    }}").unwrap();
    writeln!(text, "    uint slot = {DEBUG_BUFFER}[3].add(1u);").unwrap();
    writeln!(text, "    if (slot < capacity)").unwrap();
    writeln!(text, "    {{").unwrap();
    writeln!(text, "        uint at = 8u + slot * 8u;").unwrap();
    writeln!(text, "        {DEBUG_BUFFER}[at].store(site);").unwrap();
    writeln!(text, "        {DEBUG_BUFFER}[at + 1u].store(element.x);").unwrap();
    writeln!(text, "        {DEBUG_BUFFER}[at + 2u].store(element.y);").unwrap();
    writeln!(text, "        {DEBUG_BUFFER}[at + 3u].store(element.z);").unwrap();
    writeln!(text, "        {DEBUG_BUFFER}[at + 4u].store(kind);").unwrap();
    writeln!(text, "        {DEBUG_BUFFER}[at + 5u].store(a);").unwrap();
    writeln!(text, "        {DEBUG_BUFFER}[at + 6u].store(b);").unwrap();
    writeln!(text, "    }}").unwrap();
    writeln!(text, "}}").unwrap();
    writeln!(text).unwrap();
    writeln!(
        text,
        "void {FAULT_HELPER}(uint site, uint3 element) {{ {RECORD_HELPER}(site, 0u, element, 0u, 0u); }}"
    )
    .unwrap();
    writeln!(text).unwrap();
    // The index check returns its index unchanged, so the access that follows is the release one (record, then run).
    writeln!(
        text,
        "uint __gust_chk(uint i, uint len, uint site, uint3 element) {{ if (i >= len) {{ {RECORD_HELPER}(site, 1u, element, i, len); }} return i; }}"
    )
    .unwrap();
    writeln!(
        text,
        "int __gust_chk(int i, uint len, uint site, uint3 element) {{ if (uint(i) >= len) {{ {RECORD_HELPER}(site, 1u, element, uint(i), len); }} return i; }}"
    )
    .unwrap();
    // The divisor check, by the operand types the division rows have (the macro sees no types, so a float divisor takes
    // the wrapper too and needs its overloads). A float divisor is not a fault and records nothing; an integer vector
    // faults when any lane is zero.
    for (kind, test) in [
        ("uint", "b == 0u"),
        ("int", "b == 0"),
        ("uint2", "any(b == uint2(0u))"),
        ("uint3", "any(b == uint3(0u))"),
        ("uint4", "any(b == uint4(0u))"),
        ("int2", "any(b == int2(0))"),
        ("int4", "any(b == int4(0))"),
    ] {
        writeln!(
            text,
            "{kind} __gust_zchk({kind} b, uint site, uint3 element) {{ if ({test}) {{ {RECORD_HELPER}(site, 2u, element, 0u, 0u); }} return b; }}"
        )
        .unwrap();
    }
    let marker = if differentiable {
        "[Differentiable] "
    } else {
        ""
    };
    for kind in ["float", "float2", "float3", "float4"] {
        writeln!(
            text,
            "{marker}{kind} __gust_zchk({kind} b, uint site, uint3 element) {{ return b; }}"
        )
        .unwrap();
    }
    writeln!(text).unwrap();
    if with_logs {
        writeln!(
            text,
            "void {LOG_HELPER}(uint site, uint3 element, uint4 words)"
        )
        .unwrap();
        writeln!(text, "{{").unwrap();
        writeln!(text, "    if ({DEBUG_BUFFER}[4].load() >= 2147483648u)").unwrap();
        writeln!(text, "    {{").unwrap();
        writeln!(text, "        return;").unwrap();
        writeln!(text, "    }}").unwrap();
        writeln!(text, "    uint slot = {DEBUG_BUFFER}[4].add(1u);").unwrap();
        writeln!(text, "    if (slot < {DEBUG_BUFFER}[2].load())").unwrap();
        writeln!(text, "    {{").unwrap();
        writeln!(
            text,
            "        uint at = 8u + {DEBUG_BUFFER}[1].load() * 8u + slot * 8u;"
        )
        .unwrap();
        writeln!(text, "        {DEBUG_BUFFER}[at].store(site);").unwrap();
        for (offset, word) in [
            (1, "element.x"),
            (2, "element.y"),
            (3, "element.z"),
            (4, "words.x"),
            (5, "words.y"),
            (6, "words.z"),
            (7, "words.w"),
        ] {
            writeln!(
                text,
                "        {DEBUG_BUFFER}[at + {offset}u].store({word});"
            )
            .unwrap();
        }
        writeln!(text, "    }}").unwrap();
        writeln!(text, "}}").unwrap();
        writeln!(text).unwrap();
    }
    text
}

/// The Slang of one argument word group of a `gpu_log!`: the value converted by the hole's letter, as `uint`, `uint2`, ...
/// (a `{i}` or `{f}` keeps its bits through `asuint`).
fn log_conversion(hole: LogHole, argument: &str) -> String {
    let width = |base: &str| {
        if hole.lanes == 1 {
            base.to_owned()
        } else {
            format!("{base}{}", hole.lanes)
        }
    };
    match hole.kind {
        LogKind::Unsigned | LogKind::Hex => format!("{}({argument})", width("uint")),
        LogKind::Signed => format!("asuint({}({argument}))", width("int")),
        LogKind::Float => format!("asuint({}({argument}))", width("float")),
    }
}

/// Emits one `gpu_log!` statement: nothing when no debug scope is open (the switch is off), else one call of the log helper
/// with the site number, the dispatch-thread id and the four argument words (the converted arguments in order, then `0u`
/// for the rest). The arguments are ordinary kernel expressions, emitted once, in order; the log's site is numbered after
/// the sites its arguments have.
pub(super) fn emit_log(
    output: &mut String,
    _table: &mut LineTable,
    item: &syn::StmtMacro,
    indent: usize,
) -> syn::Result<()> {
    let call = parse_log(&item.mac)?;
    if !SCOPE.with(|scope| scope.borrow().is_some()) {
        return Ok(());
    }
    let mut words = Vec::new();
    for (hole, argument) in call.holes().zip(&call.arguments) {
        let text = emit_expression(argument)?;
        words.push(log_conversion(hole, &text));
    }
    let used: usize = call.holes().map(|hole| usize::from(hole.lanes)).sum();
    words.extend((used..LOG_ARGUMENT_WORDS).map(|_| "0u".to_owned()));
    let start = item.span().start();
    let (id, invocation) = SCOPE.with(|scope| {
        let mut scope = scope.borrow_mut();
        let scope = scope.as_mut().expect("checked open above");
        scope.log_sites.push(LogSite {
            line: start.line as u32,
            column: start.column as u32 + 1,
            format: call.format.value(),
        });
        (scope.log_sites.len() - 1, scope.invocation.clone())
    });
    let padding = "    ".repeat(indent);
    writeln!(
        output,
        "{padding}{LOG_HELPER}({id}u, {invocation}, uint4({}));",
        words.join(", ")
    )
    .unwrap();
    Ok(())
}

/// Whether `statement` is a `gpu_log!`.
pub(super) fn is_log_stmt(statement: &syn::Stmt) -> bool {
    matches!(statement, syn::Stmt::Macro(item) if is_log(&item.mac))
}

/// Emits one `gpu_assert!` statement: nothing when no debug scope is open (the switch is off), else the closed `if`.
pub(super) fn emit_assert(
    output: &mut String,
    _table: &mut LineTable,
    item: &syn::StmtMacro,
    indent: usize,
) -> syn::Result<()> {
    let condition = parse_assert(&item.mac)?;
    let open = SCOPE.with(|scope| scope.borrow().is_some());
    if !open {
        return Ok(());
    }
    let text = emit_expression(&condition)?;
    let start = item.span().start();
    let site = AssertSite {
        kind: SiteKind::Assert,
        line: start.line as u32,
        column: start.column as u32 + 1,
        text: condition.to_token_stream().to_string(),
        file: site_file(item.span()),
    };
    let (id, invocation) = SCOPE.with(|scope| {
        let mut scope = scope.borrow_mut();
        let scope = scope.as_mut().expect("checked open above");
        scope.sites.push(site);
        (scope.sites.len() - 1, scope.invocation.clone())
    });
    let padding = "    ".repeat(indent);
    writeln!(output, "{padding}if (!({text}))").unwrap();
    writeln!(output, "{padding}{{").unwrap();
    writeln!(output, "{padding}    {FAULT_HELPER}({id}u, {invocation});").unwrap();
    writeln!(output, "{padding}}}").unwrap();
    Ok(())
}

/// Whether a debug kernel's statements are being emitted (the switch is on and the kernel has an assert).
pub(super) fn scope_open() -> bool {
    SCOPE.with(|scope| scope.borrow().is_some())
}

/// Whether `statement` is a `gpu_assert!`.
pub(super) fn is_assert_stmt(statement: &syn::Stmt) -> bool {
    matches!(statement, syn::Stmt::Macro(item) if is_assert(&item.mac))
}
