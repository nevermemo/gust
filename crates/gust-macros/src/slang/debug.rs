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

/// One `gpu_assert!` of a kernel: where it is written and what it asserts. The file is the module's, added by the
/// expander.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssertSite {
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

/// The state of one debug kernel's emission: the invocation name and the sites found so far.
struct Scope {
    invocation: String,
    sites: Vec<AssertSite>,
}

/// Open while a debug kernel's statements are emitted.
pub(super) struct DebugScope;

impl DebugScope {
    pub(super) fn enter(invocation: &str) -> Self {
        SCOPE.with(|scope| {
            *scope.borrow_mut() = Some(Scope {
                invocation: invocation.to_owned(),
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

/// The declarations of a debug kernel: the buffer at `binding` and the helper that records a fault.
///
/// Every access is atomic. The cursor counts attempts and stops at 2^31, so it never wraps; a record is written only
/// when its slot is inside the capacity the host put in word 1 of the header.
pub(super) fn declarations(binding: u32) -> String {
    let mut text = String::new();
    writeln!(
        text,
        "[[vk::binding({binding}, 0)]] RWStructuredBuffer<Atomic<uint>> {DEBUG_BUFFER};"
    )
    .unwrap();
    writeln!(text).unwrap();
    writeln!(text, "void {FAULT_HELPER}(uint site, uint3 element)").unwrap();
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
    writeln!(text, "    }}").unwrap();
    writeln!(text, "}}").unwrap();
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
