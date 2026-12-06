//! The lowering of `gpu_assert!` (slice m14.g3a1, D240).
//!
//! The switch is `GUST_DEBUG=1`, read at expansion. With it off a `gpu_assert!` statement emits nothing, so the Slang
//! of a kernel is the Slang of the same kernel without the assert. With it on, a kernel that has at least one assert
//! declares one more buffer, `__gust_debug`, after its own bindings, and a helper that records a failed assert in it.
//! Each assert lowers to a closed `if` that calls the helper with its site number and the dispatch-thread id, and the
//! invocation carries on (record, then run unchanged).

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
            });
        });
        Self
    }

    /// The sites found, closing the scope.
    pub(super) fn finish(self) -> Vec<AssertSite> {
        SCOPE
            .with(|scope| scope.borrow_mut().take())
            .map(|scope| scope.sites)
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

/// The number of automatic check sites a kernel body may have (m14.g3fault): an index whose base names a storage buffer,
/// a `/`, `%`, `/=` or `%=` whose divisor is not a literal, and a `rem_euclid` whose argument is not a literal. It
/// mirrors the emitter's own tests (`is_literal_operand`), but the final word is the emitter's: the kernel is emitted
/// again without checks when its emission found no site (`emit_kernel_in`). A closure is not entered: its body is emitted
/// outside the debug scope and is not instrumented.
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
    pixel: Option<(&crate::validate::classify::Own, &[String])>,
) -> usize {
    struct Count<'a> {
        found: usize,
        resources: &'a [String],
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
        fn visit_expr_index(&mut self, item: &'ast syn::ExprIndex) {
            if base_resource(&item.expr).is_some_and(|name| self.resources.contains(&name)) {
                self.found += 1;
            }
            syn::visit::visit_expr_index(self, item);
        }
        fn visit_expr_binary(&mut self, item: &'ast syn::ExprBinary) {
            if matches!(
                item.op,
                syn::BinOp::Div(_)
                    | syn::BinOp::Rem(_)
                    | syn::BinOp::DivAssign(_)
                    | syn::BinOp::RemAssign(_)
            ) && !super::operators::is_literal_operand(&item.right)
            {
                self.found += 1;
            }
            syn::visit::visit_expr_binary(self, item);
        }
        fn visit_expr_method_call(&mut self, item: &'ast syn::ExprMethodCall) {
            if crate::names::ident_is(&item.method, "rem_euclid")
                && item.args.len() == 1
                && !super::operators::is_literal_operand(&item.args[0])
            {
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
        pixel,
    };
    count.visit_block(block);
    count.found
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
pub(super) fn declarations(binding: u32) -> String {
    let mut text = String::new();
    writeln!(
        text,
        "[[vk::binding({binding}, 0)]] RWStructuredBuffer<Atomic<uint>> {DEBUG_BUFFER};"
    )
    .unwrap();
    writeln!(text).unwrap();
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
    for kind in ["float", "float2", "float3", "float4"] {
        writeln!(
            text,
            "{kind} __gust_zchk({kind} b, uint site, uint3 element) {{ return b; }}"
        )
        .unwrap();
    }
    writeln!(text).unwrap();
    text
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
