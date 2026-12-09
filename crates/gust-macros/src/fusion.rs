//! Fusion legality for the stages of a `gpu_batch!` (plan m14.pfsibS): what each stage does to each buffer, and which
//! pairs of stages a fused kernel could take. The analysis is pure: it reads a closure's syntax and a list of stage
//! summaries and returns facts and a report, and it touches no file.
//!
//! # What is read
//!
//! [`facts_of`] reads one stage body before any lowering: for every buffer view the body names it says how the body
//! reads it and how it writes it, each as a [`Reach`]: `None` (not at all), `Own` (only at the invocation's own index:
//! `h[i]` of a 1-D stage, `h[(x, y)]` of a 2-D one, the closure's parameters in order, nothing else) or `Any` (anything
//! the analysis cannot show is `Own`). The rule is syntactic and conservative:
//!
//! - an index expression is `Own` when it is exactly the closure's parameter (or the pair, in order) with parentheses,
//!   groups and a single-expression block around it stripped: `h[i]`, `h[(i)]` and `h[{ i }]` are one fact, `h[i + 1]`
//!   and `h[(y, x)]` are `Any`;
//! - a buffer named anywhere but as the base of an index (passed on, bound to another name with `let d = h;`, matched,
//!   used as a method receiver) is `Any`, read and written alike when the buffer is a stage's in-place target;
//! - a body that binds one of the closure's parameter names again (a `let`, a `for`, a closure parameter, a `match`
//!   arm) has every access `Any`, and a body that binds a buffer's name again has that buffer's accesses `Any`;
//! - an assignment, a compound assignment and `&mut` are writes (the last two also read), every other use is a read;
//! - a call of one of the dialect's atomic operations marks the stage [`Stage::atomic`].
//!
//! [`stage_facts`] adds what the stage's form says: an in-place stage writes its target at least at the own index, a
//! scatter or atomic stage writes its targets at `Any`, and a counted stage reads its count buffer at `Any`. The task
//! lowering (`task.rs`) calls it for the facts of a stage kernel's record, and the batch rewriter (`batch.rs`) for the
//! stages of the batch's report; one function is how the two cannot drift apart (a test compares them).
//!
//! Only atomics are scanned for the constructs that need a barrier: no `gpu_task!` body can name a barrier or a
//! workgroup variable, so no scan for them is added, and one more test would need the `tests/ui` harness.
//!
//! # What is decided
//!
//! [`diagnose`] classifies the pairs of stages of one batch (`Si` before `Sj`), with these rules:
//!
//! - **Members.** Only a free stage and an in-place stage can be fused, and not one that uses atomics. A counted
//!   stage (its extent is a run-time count), a library op, a scatter stage, an atomic stage (`atomic(..)`: its targets
//!   are written at `Any` and its other reads are plain reads) and a stage the rewriter could not type are never
//!   members, in any pair; they still take part in hazards, so they can block a reorder.
//! - **Same launch shape.** Equal rank, equal [`Extent`] and equal `workgroup_size` tokens. An extent is the identity
//!   of the name or the literal that spells it (a name the block declares by its `let`, any other plain name by the
//!   name itself, since nothing in the block rebinds it); two names are never equal even when their values are, and
//!   an expression is an unknown extent, which equals nothing.
//! - **Binding cap.** At most [`MAX_BUFFERS`] distinct buffers in the union of the two stages.
//! - **Hazards.** A read after a write (RAW), a write after a read (WAR) and two writes (WAW) of one buffer. A pair is
//!   blocked when either side of a hazard is `Any`. Pairs whose hazards are all `Own` and that have a RAW are a
//!   *chain*; an own-only WAR or WAW pair (an in-place stage after a reader) is a chain with an in-place member.
//! - **Siblings.** No hazard and a read in common: a *sibling* pair. Adjacent ones are candidates (tagged "all inputs
//!   shared" when both read the same buffers, else "some inputs shared"); with no read in common an adjacent pair is
//!   only a note, never a candidate. A pair that is not adjacent is a legal *reorder* when `Sj` has no dependency of
//!   any reach with a stage between, else it is blocked by the first such stage.
//!
//! Non-adjacent pairs that depend on each other are not reported.
//!
//! # What the macro does not see
//!
//! `expose`, `Batch::view` and tickets (a fused chain saves the reload; it saves the store only where nothing names
//! the first result after the pair, see "The grouping"); a handle's length and rank (the extent key compensates); a
//! split launch (a launch past the device limit runs as pieces from a split variant with a key of its own, so a fused
//! kernel needs its own split artifact, and a split breaks the sharing of bind groups); device storage-buffer limits
//! above [`MAX_BUFFERS`]; float contraction
//! across the old stage boundary (a chain carries a value across that boundary: f32 chains were read equal to the
//! stages as written on the RTX 5090 only, for the tested shapes, and nothing is promised on another adapter, driver
//! or compiler); run-time sizes (a resize changes the count of groups, not the legality).
//!
//! # Where the facts go
//!
//! The batch rewriter calls [`diagnose`] on the stages of a batch and, in export mode, writes [`Report::to_json`] to
//! the batch's report file. The task lowering puts the facts of a stage's buffers on its kernel as a hidden doc
//! attribute ([`reach_marker`]), which the module expansion reads back ([`reach_of`]) into the `reach` of each storage
//! parameter in the kernel's record (record schema 6). The attribute is a doc attribute that no pass reads and that the
//! expansion removes from the kernel it keeps ([`is_reach_marker`]), so it is no part of the Slang, of a key or of the
//! documentation.
//!
//! # The grouping
//!
//! `gpu_batch!` also acts on the analysis (pf.sib M, slice 2): over the directly consecutive plain `let x = gpu_task!(..)`
//! stages it takes [`adjacent_finding`] of each pair, left to right in pairs that do not overlap, and a pair the analysis
//! calls siblings over all their inputs ([`Outcome::Siblings`] with [`Tag::All`]), with no shared input read at another
//! index ([`Stage::reads_elsewhere`]) and a fused kernel that passes every check of its expansion within [`MAX_BUFFERS`]
//! storage buffers, becomes one fused stage. Each pair offered and not fused is a [`Decision`] with its reason, which
//! [`Report::with_decisions`] adds to the report's text; a pair the analysis does not offer has no decision.
//!
//! A *chain* of two free stages ([`Outcome::Chain`] with no in-place member) is grouped too (m14.pfcm), under `fuse(on);`
//! only: the fused kernel keeps the first stage's value in a local, stores it to the first result, and the second
//! stage reads the local where it read the first result at its own index. When the identifier of the first stage appears
//! in no token after the pair (no later statement, at any depth, and not the block's tail), as an identifier or as a
//! whole word of a string literal (a format template reads `{a}`), and no `include!` follows, the store is dropped too
//! (m14.pfcm2, the hidden clause `elide`): the first buffer stays allocated and bound but is never written, and the pair's
//! pattern is `(_, b)`, so rustc refuses a mention the scan missed. A kept pair that nothing names after it (an `f32`
//! chain, whose store is kept) takes the same pattern with the kept clause. The scan is by name and conservative: a later
//! unrelated binding of the same name keeps the store. Under `fuse(auto);` a chain stays as
//! written (no row bound was measured for it) and says so; a chain over [`MAX_BUFFERS`] says `binding cap`; a chain
//! blocked by its launch shape or extent has no decision, as before.

use std::{collections::HashSet, fmt::Write as _};

use syn::{ext::IdentExt as _, visit::Visit};

use crate::slang::debug::visit_call_arguments;

/// The most distinct storage buffers one fused kernel binds (the scout's fixed cap; a device may open with more, the
/// macro cannot know).
pub(crate) const MAX_BUFFERS: usize = 8;

/// How a stage reaches a buffer, in the order of what it allows: `None` < `Own` < `Any`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Reach {
    /// Not at all.
    #[default]
    None,
    /// Only at the invocation's own index.
    Own,
    /// At an index the analysis cannot show is the own one.
    Any,
}

impl Reach {
    /// The name of the reach in the report and the facts.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Own => "own",
            Self::Any => "any",
        }
    }

    /// The reach a name stands for, the inverse of [`Reach::name`].
    fn named(name: &str) -> Option<Self> {
        [Self::None, Self::Own, Self::Any]
            .into_iter()
            .find(|reach| reach.name() == name)
    }

    /// The more conservative of two reaches: `none` < `own` < `any`.
    pub(crate) fn join(self, other: Self) -> Self {
        self.max(other)
    }
}

/// What a stage does to one buffer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Access {
    /// How the stage reads the buffer.
    pub(crate) read: Reach,
    /// How the stage writes the buffer.
    pub(crate) write: Reach,
}

impl Access {
    /// A read at `reach` and no write.
    pub(crate) fn read(reach: Reach) -> Self {
        Self {
            read: reach,
            write: Reach::None,
        }
    }

    /// A write at `reach` and no read.
    pub(crate) fn write(reach: Reach) -> Self {
        Self {
            read: Reach::None,
            write: reach,
        }
    }

    /// The more conservative of two accesses, per direction.
    pub(crate) fn join(self, other: Self) -> Self {
        Self {
            read: self.read.join(other.read),
            write: self.write.join(other.write),
        }
    }
}

/// What [`facts_of`] read from one stage body.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Facts {
    /// Every buffer view the body names, by name, sorted by name.
    pub(crate) accesses: Vec<(String, Access)>,
    /// The body calls one of the dialect's atomic operations.
    pub(crate) atomic: bool,
}

/// The names of the dialect's atomic operations (mirrors `task::is_atomic_call`).
fn is_atomic_name(name: &str) -> bool {
    matches!(
        name,
        "atomic_add" | "atomic_min" | "atomic_max" | "atomic_exchange" | "atomic_compare_exchange"
    )
}

/// What the body does with the place it names.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Use {
    Read,
    Write,
    ReadWrite,
}

/// `(e)`, a group and a block of one expression, stripped.
fn stripped(mut expression: &syn::Expr) -> &syn::Expr {
    loop {
        expression = match expression {
            syn::Expr::Paren(paren) => &paren.expr,
            syn::Expr::Group(group) => &group.expr,
            syn::Expr::Block(block) if block.attrs.is_empty() && block.label.is_none() => {
                match block.block.stmts.as_slice() {
                    [syn::Stmt::Expr(only, None)] => only,
                    _ => return expression,
                }
            }
            _ => return expression,
        };
    }
}

/// The name of a plain path (`h`), if `expression` is one.
pub(crate) fn plain_name(expression: &syn::Expr) -> Option<String> {
    match stripped(expression) {
        syn::Expr::Path(path) if path.qself.is_none() => {
            path.path.get_ident().map(|ident| ident.unraw().to_string())
        }
        _ => None,
    }
}

/// Reads one body for [`facts_of`].
struct Scan<'a> {
    own: &'a [String],
    views: &'a [String],
    targets: &'a [String],
    accesses: Vec<(String, Access)>,
    atomic: bool,
}

impl Scan<'_> {
    fn is_view(&self, name: &str) -> bool {
        self.views.iter().any(|view| view == name)
    }

    /// Record what the body does to `name`; `bare` is a use of the buffer that is not an index into it.
    fn record(&mut self, name: &str, reach: Reach, usage: Use, bare: bool) {
        let mut access = Access::default();
        if matches!(usage, Use::Read | Use::ReadWrite) {
            access.read = reach;
        }
        if matches!(usage, Use::Write | Use::ReadWrite) {
            access.write = reach;
        }
        // A buffer that a stage may write (its in-place target) and that is used as a whole, where the analysis cannot
        // follow it, is written as well as read.
        if bare && self.targets.iter().any(|target| target == name) {
            access.write = Reach::Any;
            access.read = Reach::Any;
        }
        match self.accesses.iter_mut().find(|(known, _)| known == name) {
            Some((_, known)) => *known = known.join(access),
            None => self.accesses.push((name.to_owned(), access)),
        }
    }

    /// Whether `index` is the invocation's own index: the closure's parameter, or the pair of them in order.
    fn is_own_index(&self, index: &syn::Expr) -> bool {
        match (self.own, stripped(index)) {
            ([only], index) => plain_name(index).is_some_and(|name| &name == only),
            ([first, second], syn::Expr::Tuple(tuple)) if tuple.elems.len() == 2 => {
                plain_name(&tuple.elems[0]).is_some_and(|name| &name == first)
                    && plain_name(&tuple.elems[1]).is_some_and(|name| &name == second)
            }
            _ => false,
        }
    }

    /// A place the body reads, writes or both: follow field accesses and indexes to the buffer at its root.
    fn place(&mut self, expression: &syn::Expr, usage: Use) {
        match stripped(expression) {
            syn::Expr::Field(field) => self.place(&field.base, usage),
            syn::Expr::Index(index) => {
                self.visit_expr(&index.index);
                match plain_name(&index.expr).filter(|name| self.is_view(name)) {
                    Some(name) => {
                        let reach = if self.is_own_index(&index.index) {
                            Reach::Own
                        } else {
                            Reach::Any
                        };
                        self.record(&name, reach, usage, false);
                    }
                    None => self.place(&index.expr, usage),
                }
            }
            syn::Expr::Path(path) => {
                if let Some(name) = path
                    .path
                    .get_ident()
                    .filter(|_| path.qself.is_none())
                    .map(|ident| ident.unraw().to_string())
                    .filter(|name| self.is_view(name))
                {
                    self.record(&name, Reach::Any, usage, true);
                }
            }
            other => self.visit_expr(other),
        }
    }
}

impl<'ast> Visit<'ast> for Scan<'_> {
    /// The arguments of a `gpu_assert!` or a `gpu_log!` read and write what they name, as any expression of the body
    /// (m15.dbg1s): the CPU twin runs them with the switch on or off, so a hidden read would be a real one.
    fn visit_macro(&mut self, mac: &'ast syn::Macro) {
        if !visit_call_arguments(self, mac) {
            syn::visit::visit_macro(self, mac);
        }
    }

    fn visit_expr(&mut self, expression: &'ast syn::Expr) {
        match expression {
            syn::Expr::Assign(assign) => {
                self.place(&assign.left, Use::Write);
                self.visit_expr(&assign.right);
            }
            syn::Expr::Binary(binary) if is_compound_assignment(&binary.op) => {
                self.place(&binary.left, Use::ReadWrite);
                self.visit_expr(&binary.right);
            }
            syn::Expr::Reference(reference) if reference.mutability.is_some() => {
                self.place(&reference.expr, Use::ReadWrite);
            }
            syn::Expr::Index(_) | syn::Expr::Path(_) => self.place(expression, Use::Read),
            syn::Expr::Call(call) => {
                if plain_name(&call.func).is_some_and(|name| is_atomic_name(&name)) {
                    self.atomic = true;
                }
                syn::visit::visit_expr_call(self, call);
            }
            _ => syn::visit::visit_expr(self, expression),
        }
    }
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

/// The names that a body binds with a pattern (a `let`, a `for`, a closure parameter, a `match` arm).
#[derive(Default)]
struct Bound(HashSet<String>);

impl<'ast> Visit<'ast> for Bound {
    fn visit_pat_ident(&mut self, pattern: &'ast syn::PatIdent) {
        self.0.insert(pattern.ident.unraw().to_string());
        syn::visit::visit_pat_ident(self, pattern);
    }

    /// A block in the arguments of a `gpu_assert!` or a `gpu_log!` can bind a name (m15.dbg1s). The validator refuses
    /// such a `let` first (GUST-E0811), so this keeps the pass blind to nothing rather than accepting one.
    fn visit_macro(&mut self, mac: &'ast syn::Macro) {
        if !visit_call_arguments(self, mac) {
            syn::visit::visit_macro(self, mac);
        }
    }
}

/// What a stage body does to the buffers it names.
///
/// `own` are the closure's parameters in order (`[i]`, or `[x, y]`), `views` the names of the buffers the body may
/// index, and `targets` the names among them that the stage may write (its in-place target). The body is its
/// statements and its tail expression.
pub(crate) fn facts_of(
    own: &[syn::Ident],
    views: &[syn::Ident],
    targets: &[syn::Ident],
    statements: &[syn::Stmt],
    tail: Option<&syn::Expr>,
) -> Facts {
    let names = |idents: &[syn::Ident]| -> Vec<String> {
        idents
            .iter()
            .map(|ident| ident.unraw().to_string())
            .collect()
    };
    let (own, views, targets) = (names(own), names(views), names(targets));
    let mut bound = Bound::default();
    for statement in statements {
        bound.visit_stmt(statement);
    }
    if let Some(tail) = tail {
        bound.visit_expr(tail);
    }
    let mut scan = Scan {
        own: &own,
        views: &views,
        targets: &targets,
        accesses: Vec::new(),
        atomic: false,
    };
    for statement in statements {
        scan.visit_stmt(statement);
    }
    if let Some(tail) = tail {
        scan.visit_expr(tail);
    }
    // A name the body binds again hides the closure's parameter or the buffer from every later use, and the analysis
    // does not follow scopes: the accesses that depend on it are `Any`.
    let reindexed = own.iter().any(|name| bound.0.contains(name));
    for (name, access) in &mut scan.accesses {
        if reindexed || bound.0.contains(name) {
            for reach in [&mut access.read, &mut access.write] {
                if *reach != Reach::None {
                    *reach = Reach::Any;
                }
            }
        }
    }
    scan.accesses.sort_by(|a, b| a.0.cmp(&b.0));
    Facts {
        accesses: scan.accesses,
        atomic: scan.atomic,
    }
}

/// [`facts_of`] for a stage's closure as written (`|i| { .. }`): the parameters are the closure's own.
pub(crate) fn facts_of_closure(
    closure: &syn::ExprClosure,
    views: &[syn::Ident],
    targets: &[syn::Ident],
) -> Facts {
    let own: Vec<syn::Ident> = closure
        .inputs
        .iter()
        .filter_map(|input| match input {
            syn::Pat::Ident(ident) if ident.subpat.is_none() => Some(ident.ident.clone()),
            syn::Pat::Type(typed) => match &*typed.pat {
                syn::Pat::Ident(ident) if ident.subpat.is_none() => Some(ident.ident.clone()),
                _ => None,
            },
            _ => None,
        })
        .collect();
    // A parameter that is not a plain name cannot be matched against an index: nothing is `Own`.
    let own = if own.len() == closure.inputs.len() {
        own
    } else {
        Vec::new()
    };
    match stripped(&closure.body) {
        syn::Expr::Block(block) if block.attrs.is_empty() && block.label.is_none() => {
            let (tail, statements) = match block.block.stmts.split_last() {
                Some((syn::Stmt::Expr(tail, None), rest)) => (Some(tail), rest),
                _ => (None, block.block.stmts.as_slice()),
            };
            facts_of(&own, views, targets, statements, tail)
        }
        other => facts_of(&own, views, targets, &[], Some(other)),
    }
}

impl Facts {
    /// What the body does to the buffer `name`: nothing when it names none.
    pub(crate) fn access_of(&self, name: &str) -> Access {
        self.accesses
            .iter()
            .find(|(known, _)| known == name)
            .map_or_else(Access::default, |(_, access)| *access)
    }

    /// Raise what the stage does to `name` by `access` (joined with what is there).
    fn raise(&mut self, name: &syn::Ident, access: Access) {
        let name = name.unraw().to_string();
        match self.accesses.iter_mut().find(|(known, _)| *known == name) {
            Some((_, known)) => *known = known.join(access),
            None => self.accesses.push((name, access)),
        }
    }
}

/// What a stage's form and its list say about the buffers its body names, for [`stage_facts`].
pub(crate) struct StageUse<'a> {
    /// The buffer views of the stage's list: the handles the body may index, the targets and the count included.
    pub(crate) views: &'a [syn::Ident],
    /// The in-place target (`&mut target` as the shape).
    pub(crate) target: Option<&'a syn::Ident>,
    /// The targets of a `scatter(..)` or an `atomic(..)` clause.
    pub(crate) scatter: &'a [syn::Ident],
    /// The clause is `atomic(..)`, not `scatter(..)`.
    pub(crate) atomic: bool,
    /// The clause is `deferred(..)`: the target is a deferred target.
    pub(crate) deferred: bool,
    /// The buffer of a `count(n);` option.
    pub(crate) count: Option<&'a syn::Ident>,
}

impl StageUse<'_> {
    /// How the stage was written.
    pub(crate) fn form(&self) -> Form {
        if !self.scatter.is_empty() {
            if self.deferred {
                Form::Deferred
            } else if self.atomic {
                Form::Atomic
            } else {
                Form::Scatter
            }
        } else if self.count.is_some() {
            Form::Counted
        } else if self.target.is_some() {
            Form::InPlace
        } else {
            Form::Free
        }
    }
}

/// What a stage does to the buffers it names: the body's own facts ([`facts_of_closure`]) with what the stage's form
/// adds. An in-place stage writes its target at the own index at least, a scatter or an atomic stage writes each target
/// at `Any` (a place its rows compute), and a counted stage reads its count buffer, which its body need not name, at
/// `Any`. The result buffer of a free stage is not a name of the body and is the caller's to add.
pub(crate) fn stage_facts(closure: &syn::ExprClosure, usage: &StageUse<'_>) -> Facts {
    let targets: Vec<syn::Ident> = usage
        .target
        .into_iter()
        .chain(usage.scatter)
        .cloned()
        .collect();
    let mut facts = facts_of_closure(closure, usage.views, &targets);
    if let Some(target) = usage.target {
        facts.raise(target, Access::write(Reach::Own));
    }
    for target in usage.scatter {
        // An atomic target accumulates, so it is read as well as written, at places the rows compute.
        let access = if usage.atomic {
            Access {
                read: Reach::Any,
                write: Reach::Any,
            }
        } else {
            Access::write(Reach::Any)
        };
        facts.raise(target, access);
    }
    if let Some(count) = usage.count {
        facts.raise(count, Access::read(Reach::Any));
    }
    facts.accesses.sort_by(|a, b| a.0.cmp(&b.0));
    facts
}

/// The prefix of the hidden doc attribute that carries a stage kernel's facts from the task lowering to the record:
/// `__gust_reach:<buffer>=<read>/<write>;..`.
const REACH_MARKER: &str = "__gust_reach:";

/// The text of the carrier attribute for the buffers `entries` (the kernel's parameter names and what the stage does
/// to each).
pub(crate) fn reach_marker(entries: &[(String, Access)]) -> String {
    let mut text = String::from(REACH_MARKER);
    for (index, (name, access)) in entries.iter().enumerate() {
        if index > 0 {
            text.push(';');
        }
        let _ = write!(
            text,
            "{name}={}/{}",
            access.read.name(),
            access.write.name()
        );
    }
    text
}

/// The text of a `#[doc = ".."]` attribute, if `attribute` is one.
fn doc_text(attribute: &syn::Attribute) -> Option<String> {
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
    pair.path.is_ident("doc").then(|| text.value())
}

/// Whether `attribute` is the carrier of [`reach_marker`].
pub(crate) fn is_reach_marker(attribute: &syn::Attribute) -> bool {
    doc_text(attribute).is_some_and(|text| text.starts_with(REACH_MARKER))
}

/// The facts the kernel's carrier attribute holds, or `None` for a kernel with none (every kernel but a batch stage's).
/// A malformed carrier reads as none: the macro writes it, so there is no user input to refuse.
pub(crate) fn reach_of(attributes: &[syn::Attribute]) -> Option<Vec<(String, Access)>> {
    let text = attributes
        .iter()
        .filter_map(doc_text)
        .find(|text| text.starts_with(REACH_MARKER))?;
    let list = text.strip_prefix(REACH_MARKER)?;
    list.split(';')
        .filter(|entry| !entry.is_empty())
        .map(|entry| {
            let (name, reach) = entry.split_once('=')?;
            let (read, write) = reach.split_once('/')?;
            Some((
                name.to_owned(),
                Access {
                    read: Reach::named(read)?,
                    write: Reach::named(write)?,
                },
            ))
        })
        .collect()
}

/// The suffix of the directory (`<package>.fusion`) that holds the report files of a package, beside its records.
pub(crate) const REPORT_DIRECTORY_SUFFIX: &str = ".fusion";

/// The extent of a stage's launch, as far as the macro can compare it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Extent {
    /// The identities of the components that spell the extent (a handle's `let`, or a literal).
    Known(Vec<String>),
    /// An expression, a call or a name the caller has no identity for: equal to nothing, itself included.
    Unknown,
}

/// The extent a stage's shape expression spells. `identity` gives the identity of a plain name (the batch rewriter
/// gives the index of the `let` that declares it, or the name itself when the block does not declare it), or `None` for
/// a name the caller cannot compare. A `&` in front of a name is not part of the
/// extent; a tuple has one component per element.
pub(crate) fn extent_of(
    shape: &syn::Expr,
    identity: &dyn Fn(&syn::Ident) -> Option<String>,
) -> Extent {
    fn component(
        expression: &syn::Expr,
        identity: &dyn Fn(&syn::Ident) -> Option<String>,
    ) -> Option<String> {
        match stripped(expression) {
            syn::Expr::Reference(reference) if reference.mutability.is_none() => {
                component(&reference.expr, identity)
            }
            syn::Expr::Path(path) if path.qself.is_none() => {
                path.path.get_ident().and_then(identity)
            }
            syn::Expr::Lit(literal) => match &literal.lit {
                syn::Lit::Int(int) => Some(format!("#{}", int.base10_digits())),
                _ => None,
            },
            _ => None,
        }
    }
    let parts: Option<Vec<String>> = match stripped(shape) {
        syn::Expr::Tuple(tuple) => tuple
            .elems
            .iter()
            .map(|element| component(element, identity))
            .collect(),
        single => component(single, identity).map(|part| vec![part]),
    };
    parts.map_or(Extent::Unknown, Extent::Known)
}

/// How a stage was written, as far as the rewriter could tell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Form {
    /// A free stage: reads buffers, writes its result at its own index.
    Free,
    /// An in-place stage: `&mut target`, 1-D.
    InPlace,
    /// A counted stage (`count(n)`): its extent is a run-time count.
    Counted,
    /// A library op (`gust::sum(&s)` and the others).
    Op,
    /// A scatter stage: writes at computed places.
    Scatter,
    /// An atomic stage (`atomic(..)`): accumulates at computed places, repeats allowed.
    Atomic,
    /// A deferred writer (`deferred(..)`): stores at computed places of a deferred target, repeats allowed, and the
    /// writes wait for a sync. It is never a member and no stage that touches its target moves across it.
    Deferred,
    /// A stage the rewriter could not type.
    Unknown,
}

impl Form {
    fn is_member_form(self) -> bool {
        matches!(self, Self::Free | Self::InPlace)
    }
}

/// One stage of a batch, as the analysis sees it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Stage {
    /// The name of its `let`, or `#<position>` when none names it.
    pub(crate) name: String,
    pub(crate) form: Form,
    /// The closure's arity: 1 or 2; 0 when unknown.
    pub(crate) rank: u8,
    pub(crate) extent: Extent,
    /// The `workgroup_size(..)` option's tokens, whitespace removed; `None` when the stage has none.
    pub(crate) workgroup: Option<String>,
    /// The body calls an atomic operation.
    pub(crate) atomic: bool,
    /// The buffers the stage touches: the identity of the handle's `let`, its name, what the stage does to it.
    pub(crate) touches: Vec<Touch>,
    /// Why the batch side could not read the stage (its form is then [`Form::Unknown`]); `None` for a stage it read.
    pub(crate) unread: Option<String>,
}

/// What a stage does to one handle of the block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Touch {
    /// The index of the handle's `let` in the block, so that a name that is declared twice is two handles.
    pub(crate) handle: usize,
    pub(crate) name: String,
    pub(crate) access: Access,
}

impl Stage {
    /// A stage with no buffers yet.
    pub(crate) fn new(
        name: impl Into<String>,
        form: Form,
        rank: u8,
        extent: Extent,
        workgroup: Option<String>,
    ) -> Self {
        Self {
            name: name.into(),
            form,
            rank,
            extent,
            workgroup,
            atomic: false,
            touches: Vec::new(),
            unread: None,
        }
    }

    /// Add what the stage does to `handle` (joined with what is already there).
    pub(crate) fn touch(&mut self, handle: usize, name: &str, access: Access) {
        match self.touches.iter_mut().find(|touch| touch.handle == handle) {
            Some(touch) => touch.access = touch.access.join(access),
            None => self.touches.push(Touch {
                handle,
                name: name.to_owned(),
                access,
            }),
        }
    }

    /// Add what [`facts_of`] read; `handle_of` maps a name of the body to the identity of its `let` (a name the block
    /// does not declare as a buffer is left out).
    pub(crate) fn absorb(&mut self, facts: &Facts, handle_of: &dyn Fn(&str) -> Option<usize>) {
        self.atomic |= facts.atomic;
        for (name, access) in &facts.accesses {
            if let Some(handle) = handle_of(name) {
                self.touch(handle, name, *access);
            }
        }
    }

    fn access_to(&self, handle: usize) -> Access {
        self.touches
            .iter()
            .find(|touch| touch.handle == handle)
            .map_or_else(Access::default, |touch| touch.access)
    }

    /// Why the stage cannot be a member of a fused kernel, or `None` when it can.
    fn not_a_member(&self) -> Option<&'static str> {
        if !self.form.is_member_form() {
            return Some(match self.form {
                Form::Counted => "a counted stage",
                Form::Op => "a library op",
                Form::Scatter => "a scatter stage",
                Form::Atomic => "an atomic stage",
                Form::Deferred => "a deferred writer",
                _ => "a stage the macro could not read",
            });
        }
        self.atomic.then_some("a stage that uses atomics")
    }
}

/// The kind of a data dependency between two stages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Hazard {
    /// The first stage writes, the second reads.
    Raw,
    /// The first stage reads, the second writes.
    War,
    /// Both write.
    Waw,
}

impl Hazard {
    fn name(self) -> &'static str {
        match self {
            Self::Raw => "RAW",
            Self::War => "WAR",
            Self::Waw => "WAW",
        }
    }
}

/// Which inputs two sibling stages share.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tag {
    /// Both read exactly the same buffers.
    All,
    /// Some, not all.
    Some,
}

impl Tag {
    fn text(self) -> &'static str {
        match self {
            Self::All => "all inputs shared",
            Self::Some => "some inputs shared",
        }
    }
}

/// Why a pair cannot be fused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Block {
    /// One stage is not a member (the name and the reason).
    NotMember { stage: String, why: &'static str },
    /// The launch shapes differ (`rank`, `extent` or `workgroup size`).
    Shape(&'static str),
    /// The shapes differ only because an extent is unknown to the macro.
    UnknownExtent,
    /// More than [`MAX_BUFFERS`] distinct buffers.
    Buffers(usize),
    /// A hazard where one side reaches the buffer at an index the analysis cannot show is the own one.
    Hazard {
        hazard: Hazard,
        handle: String,
        detail: String,
    },
    /// A shared-input pair that a reorder cannot reach: the stage between that depends on `Sj`.
    Reorder {
        by: String,
        hazard: Hazard,
        handle: String,
    },
}

/// The labels of [`Block::Shape`].
pub(crate) const SHAPE_RANK: &str = "rank";
pub(crate) const SHAPE_WORKGROUP: &str = "workgroup size";
pub(crate) const SHAPE_EXTENT: &str = "extent";

impl Block {
    /// The reason line of the grouping for a block of a pair it offered (no dependency, one read set): the cap, a
    /// launch shape that differs, or an extent the macro cannot compare. `None` for the blocks a pair that is offered
    /// cannot have.
    pub(crate) fn grouping_reason(&self) -> Option<&'static str> {
        match self {
            Block::Buffers(_) => Some("binding cap"),
            Block::Shape(SHAPE_WORKGROUP) => Some("different workgroup size"),
            Block::Shape(SHAPE_EXTENT) => Some("different extent"),
            Block::UnknownExtent => Some("an extent the macro cannot compare"),
            _ => None,
        }
    }
}

/// Whether the grouping offers the adjacent pair to a fused kernel: no dependency and the same set of reads, with at
/// least one read in common (the pair [`diagnose`] tags `Siblings { All }`, as far as the dependency and the reads
/// decide it). A pair with a dependency, a partly shared pair and a disjoint pair are never offered.
pub(crate) fn offered(first: &Stage, second: &Stage) -> bool {
    dependencies(first, second).is_empty()
        && !shared_reads(first, second).is_empty()
        && read_set(first) == read_set(second)
}

/// Whether the second stage depends on the first (a hazard of any kind between them): a pair that is no sibling pair. The
/// grouping asks it of a pair the analysis blocks for its buffer count, to tell a chain over the cap from a sibling pair
/// over it.
pub(crate) fn depends(first: &Stage, second: &Stage) -> bool {
    !dependencies(first, second).is_empty()
}

/// Whether the pair is a chain candidate: the second stage depends on the first and no hazard has an `Any` side. The
/// grouping asks it of a pair blocked for its buffer count, so a consumer that reads the first result at another index
/// (no chain) gets no `binding cap` line.
pub(crate) fn chain_candidate(first: &Stage, second: &Stage) -> bool {
    depends(first, second) && hazard_block(first, second).is_none()
}

/// What [`diagnose`] says about one pair.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Outcome {
    /// Adjacent, own-only dependencies with a RAW (`in_place`: an in-place member, or no RAW).
    Chain { in_place: bool },
    /// Adjacent, no dependency, a read in common.
    Siblings { tag: Tag },
    /// Adjacent, no dependency and no read in common: a note, never a candidate.
    SiblingsNoInput,
    /// Not adjacent, no dependency, a read in common, and `Sj` may move up across the stages between.
    Reorder { tag: Tag, across: Vec<String> },
    /// Not fusable.
    Blocked(Block),
}

/// One reported pair.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Finding {
    /// The stages' names, first before second.
    pub(crate) first: String,
    pub(crate) second: String,
    pub(crate) adjacent: bool,
    /// The buffers both stages read and neither writes.
    pub(crate) shared: Vec<String>,
    pub(crate) outcome: Outcome,
}

/// The counts of one batch, in pairs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    /// Chains of two free stages (what a chain kernel builds).
    pub(crate) chain_free: usize,
    /// Chains with an in-place member (and the own-only WAR and WAW pairs).
    pub(crate) chain_in_place: usize,
    /// Adjacent sibling candidates that read the same buffers.
    pub(crate) siblings_all: usize,
    /// Adjacent sibling candidates that share some inputs.
    pub(crate) siblings_some: usize,
    /// Adjacent pairs with no input in common (notes).
    pub(crate) siblings_no_input: usize,
    /// Legal reorders of a pair that read the same buffers.
    pub(crate) reorder_all: usize,
    /// Legal reorders of a pair that share some inputs.
    pub(crate) reorder_some: usize,
    /// Shared-input pairs a reorder cannot reach.
    pub(crate) reorder_blocked: usize,
    /// Pairs blocked by a member rule, the shape, the binding cap or a hazard.
    pub(crate) blocked: usize,
    /// Pairs that fail on an unknown extent alone.
    pub(crate) unknown_extent: usize,
    /// Stages the batch side could not read (not pairs): each is listed with its reason.
    pub(crate) unread_stages: usize,
}

impl Counts {
    /// The names of the counts, in the order of the report file.
    pub(crate) const NAMES: [&'static str; 11] = [
        "chain_free",
        "chain_in_place",
        "siblings_all",
        "siblings_some",
        "siblings_no_input",
        "reorder_all",
        "reorder_some",
        "reorder_blocked",
        "blocked",
        "unknown_extent",
        "unread",
    ];

    /// The counts, in the order of [`Counts::NAMES`].
    pub(crate) fn values(&self) -> [usize; 11] {
        [
            self.chain_free,
            self.chain_in_place,
            self.siblings_all,
            self.siblings_some,
            self.siblings_no_input,
            self.reorder_all,
            self.reorder_some,
            self.reorder_blocked,
            self.blocked,
            self.unknown_extent,
            self.unread_stages,
        ]
    }
}

/// What [`diagnose`] found in one batch.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Report {
    /// The number of stages.
    pub(crate) stages: usize,
    pub(crate) findings: Vec<Finding>,
    /// The stages the batch side could not read, as `(name, reason)`, in order.
    pub(crate) unread: Vec<(String, String)>,
    /// What the grouping of `gpu_batch!` did with each pair it considered ([`Decision::line`]), in source order. Empty
    /// for the report [`diagnose`] gives; the batch rewriter adds them ([`Report::with_decisions`]).
    pub(crate) grouping: Vec<String>,
    /// The lines about scatter targets and deferred targets ([`sync_lines`]); empty for a batch with neither.
    pub(crate) sync: Vec<String>,
}

/// What the grouping pass of `gpu_batch!` did with one pair of directly consecutive stages that it offered to the
/// fused kernel: the two names and the verdict.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Decision {
    pub(crate) first: String,
    pub(crate) second: String,
    /// `None` when the pair is one fused kernel, else the reason it is not.
    pub(crate) refusal: Option<String>,
    /// The block says `fuse(auto);`: the macro cannot say whether a frame runs the pair as one kernel, which the frame's
    /// rows and the device's bound decide.
    pub(crate) auto: bool,
    /// The pair is a chain (m14.pfcm): the second stage reads the first one's result at its own index.
    pub(crate) chain: bool,
    /// The chain's first result is not stored by the fused kernel (m14.pfcm2): nothing names it after the pair.
    pub(crate) elided: bool,
}

impl Decision {
    /// The line of the report for the pair: `fused: a+b`, or `grouped at or above the device's row bound: a+b` under
    /// `fuse(auto);`, or `not fused: <reason> (a+b)`; for a chain `fused chain: a->b` and `not fused: <reason> (a->b)`.
    pub(crate) fn line(&self) -> String {
        if self.chain {
            let pair = format!("{}->{}", self.first, self.second);
            return match &self.refusal {
                None if self.elided => format!("  fused chain: {pair}, first result not stored"),
                None => format!("  fused chain: {pair}"),
                Some(reason) => format!("  not fused: {reason} ({pair})"),
            };
        }
        let pair = format!("{}+{}", self.first, self.second);
        match &self.refusal {
            None if self.auto => format!("  grouped at or above the device's row bound: {pair}"),
            None => format!("  fused: {pair}"),
            Some(reason) => format!("  not fused: {reason} ({pair})"),
        }
    }
}

/// The first dependency of the pair `(first, second)` in the order of the handles, as `(hazard, handle name, both
/// sides' reaches)`; only the ones where `all` is false stop at the first.
fn dependencies(first: &Stage, second: &Stage) -> Vec<(Hazard, String, Reach, Reach)> {
    let mut found = Vec::new();
    let mut handles: Vec<(usize, &str)> = Vec::new();
    for touch in first.touches.iter().chain(&second.touches) {
        if !handles.iter().any(|(handle, _)| *handle == touch.handle) {
            handles.push((touch.handle, &touch.name));
        }
    }
    handles.sort_by_key(|(handle, _)| *handle);
    for (handle, name) in handles {
        let (a, b) = (first.access_to(handle), second.access_to(handle));
        for (hazard, left, right) in [
            (Hazard::Raw, a.write, b.read),
            (Hazard::War, a.read, b.write),
            (Hazard::Waw, a.write, b.write),
        ] {
            if left != Reach::None && right != Reach::None {
                found.push((hazard, name.to_owned(), left, right));
            }
        }
    }
    found
}

/// The buffers both stages read and neither writes, by name, in the order of the handles.
fn shared_reads(first: &Stage, second: &Stage) -> Vec<String> {
    let mut shared: Vec<(usize, String)> = first
        .touches
        .iter()
        .filter_map(|touch| {
            let (a, b) = (touch.access, second.access_to(touch.handle));
            (a.read != Reach::None
                && b.read != Reach::None
                && a.write == Reach::None
                && b.write == Reach::None)
                .then(|| (touch.handle, touch.name.clone()))
        })
        .collect();
    shared.sort();
    shared.into_iter().map(|(_, name)| name).collect()
}

/// The handles a stage reads, sorted.
fn read_set(stage: &Stage) -> Vec<usize> {
    let mut set: Vec<usize> = stage
        .touches
        .iter()
        .filter(|touch| touch.access.read != Reach::None)
        .map(|touch| touch.handle)
        .collect();
    set.sort_unstable();
    set
}

/// Whether the launch shapes of two stages agree, or why not.
fn same_launch(first: &Stage, second: &Stage) -> Result<(), Block> {
    if first.rank != second.rank {
        return Err(Block::Shape(SHAPE_RANK));
    }
    if first.workgroup != second.workgroup {
        return Err(Block::Shape(SHAPE_WORKGROUP));
    }
    match (&first.extent, &second.extent) {
        (Extent::Known(a), Extent::Known(b)) if a == b => Ok(()),
        (Extent::Known(_), Extent::Known(_)) => Err(Block::Shape(SHAPE_EXTENT)),
        _ => Err(Block::UnknownExtent),
    }
}

/// The buffers of the union of two stages.
pub(crate) fn buffers_of(first: &Stage, second: &Stage) -> usize {
    let mut handles: Vec<usize> = first
        .touches
        .iter()
        .chain(&second.touches)
        .map(|touch| touch.handle)
        .collect();
    handles.sort_unstable();
    handles.dedup();
    handles.len()
}

/// Why two stages that depend on each other cannot be fused: the first hazard where a side is `Any`.
fn hazard_block(first: &Stage, second: &Stage) -> Option<Block> {
    dependencies(first, second)
        .into_iter()
        .find(|(_, _, left, right)| *left == Reach::Any || *right == Reach::Any)
        .map(|(hazard, handle, left, _)| {
            let (stage, verb) = match (hazard, left) {
                (Hazard::Raw | Hazard::Waw, Reach::Any) => (&first.name, "writes"),
                (Hazard::War, Reach::Any) => (&first.name, "reads"),
                (Hazard::Raw, _) => (&second.name, "reads"),
                (Hazard::War | Hazard::Waw, _) => (&second.name, "writes"),
            };
            Block::Hazard {
                hazard,
                handle: handle.clone(),
                detail: format!("`{stage}` {verb} `{handle}` at an index that is not its own"),
            }
        })
}

/// The first dependency of any reach between `moving` and `fixed`, where `fixed` stays before `moving`.
fn reorder_conflict(fixed: &Stage, moving: &Stage) -> Option<(Hazard, String)> {
    if fixed.form == Form::Unknown {
        return Some((Hazard::Raw, "every buffer".to_owned()));
    }
    dependencies(fixed, moving)
        .into_iter()
        .next()
        .map(|(hazard, handle, _, _)| (hazard, handle))
}

/// Classify the pairs of one batch's stages (`stages` in source order).
pub(crate) fn diagnose(stages: &[Stage]) -> Report {
    let mut findings = Vec::new();
    for (j, second) in stages.iter().enumerate() {
        for (i, first) in stages.iter().enumerate().take(j) {
            if let Some(finding) = pair(stages, i, first, j, second) {
                findings.push(finding);
            }
        }
    }
    Report {
        stages: stages.len(),
        findings,
        unread: stages
            .iter()
            .filter_map(|stage| Some((stage.name.clone(), stage.unread.clone()?)))
            .collect(),
        grouping: Vec::new(),
        sync: sync_lines(stages),
    }
}

/// The merge rule of a deferred target: `LastWriter` is the only one there is.
const DEFERRED_RULE: &str = "LastWriter";

/// A `b.flush(&t)` of the block: a deferred stage named `flush(<t>)`, the label `flush_summary` in batch.rs writes. No
/// other stage label holds a `(`: they are `let` identifiers or `#<position>`.
fn is_flush(stage: &Stage) -> bool {
    stage.form == Form::Deferred && stage.name.starts_with("flush(")
}

/// The buffers written at computed places (`Any`) by the stages `wanted` picks, once each, in first-use order.
fn computed_targets(stages: &[Stage], wanted: impl Fn(&Stage) -> bool) -> Vec<(usize, &str)> {
    let mut found: Vec<(usize, &str)> = Vec::new();
    for stage in stages.iter().filter(|stage| wanted(stage)) {
        for touch in stage
            .touches
            .iter()
            .filter(|t| t.access.write == Reach::Any)
        {
            if !found.iter().any(|(handle, _)| *handle == touch.handle) {
                found.push((touch.handle, &touch.name));
            }
        }
    }
    found
}

/// The report lines of the scatter targets and the deferred targets of a batch (nothing for a batch with neither).
/// A scatter target is distinct by declaration and checked on the twin only. For a deferred target: its rule, each sync
/// the builder places (the runtime's rule, replayed on the summaries: a sync before every stage that touches the target
/// while something may be pending, at every `b.flush`, and at the start of the list when the last toucher is a writer),
/// that every sync is separate (the fold is held, D298) and the dispatches they add. A stage the macro could not read may
/// touch the target, so then the places are left to the run. A target has a line only when the macro read one of its
/// writers (a writer it could not read leaves the target out). A report, never an error.
fn sync_lines(stages: &[Stage]) -> Vec<String> {
    let mut lines: Vec<String> = computed_targets(stages, |stage| stage.form == Form::Scatter)
        .into_iter()
        .map(|(_, name)| {
            format!(
                "  {:<9} {name:<28} distinct by declaration; checked on the twin only",
                "scatter"
            )
        })
        .collect();
    let unread = stages.iter().any(|stage| stage.form == Form::Unknown);
    // A deferred stage is a writer of the target it writes only (the runtime's `touch`), not of one it reads.
    let writer = |stage: &Stage, handle: usize| {
        stage.form == Form::Deferred
            && !is_flush(stage)
            && stage
                .touches
                .iter()
                .any(|t| t.handle == handle && t.access.write == Reach::Any)
    };
    let any_writer = |stage: &Stage| stage.form == Form::Deferred && !is_flush(stage);
    for (handle, name) in computed_targets(stages, any_writer) {
        let head = format!("  {:<9} {name:<28} rule {DEFERRED_RULE}; ", "deferred");
        let touching: Vec<usize> = (0..stages.len())
            .filter(|&at| {
                stages[at]
                    .touches
                    .iter()
                    .any(|touch| touch.handle == handle)
            })
            .collect();
        if unread {
            lines.push(format!("{head}sync places are decided when the block runs (a stage the macro could not read); all separate (the fold is held, D298)"));
            continue;
        }
        let carried = touching
            .last()
            .is_some_and(|&at| writer(&stages[at], handle));
        let (mut pending, mut written) = (carried, false);
        let mut places = Vec::new();
        for &at in &touching {
            let frame = if written { "same frame" } else { "next frame" };
            if is_flush(&stages[at]) {
                // Nothing written before it and nothing carried in: the sync still runs and merges nothing.
                let frame = if written || carried {
                    frame
                } else {
                    "nothing pending"
                };
                let next = stages[at + 1..].iter().find(|stage| !is_flush(stage));
                places.push(match next {
                    Some(next) => format!("flush before {} ({frame})", next.name),
                    None => format!("flush before the end of the list ({frame})"),
                });
                pending = false;
            } else {
                if pending {
                    places.push(format!("before {} ({frame})", stages[at].name));
                }
                pending = writer(&stages[at], handle);
                written |= pending;
            }
        }
        let count = places.len();
        lines.push(format!(
            "{head}{}; syncs: {}; all separate (the fold is held, D298); adds {count} dispatch{} per frame{}",
            if carried { "carried" } else { "same-frame" },
            places.join(", "),
            if count == 1 { "" } else { "es" },
            if carried { ", plus 1 in a frame that asks for the merged target" } else { "" },
        ));
    }
    lines
}

/// The finding about the adjacent stages `first` and `first + 1` of `stages`, as [`diagnose`] reports it; `None` when
/// the pair is not reported (no dependency and no read in common, and no fused kernel could take it).
pub(crate) fn adjacent_finding(stages: &[Stage], first: usize) -> Option<Finding> {
    pair(stages, first, &stages[first], first + 1, &stages[first + 1])
}

impl Stage {
    /// Whether the stage reads any buffer at an index the analysis cannot show is its own: a pair in which one side
    /// does is no sibling pair for a fused kernel, since a shared buffer read at another index shares no load.
    pub(crate) fn reads_elsewhere(&self) -> bool {
        self.touches
            .iter()
            .any(|touch| touch.access.read == Reach::Any)
    }
}

/// The finding about the pair `(first, second)` at positions `i < j`, if there is one to report.
fn pair(stages: &[Stage], i: usize, first: &Stage, j: usize, second: &Stage) -> Option<Finding> {
    let adjacent = j == i + 1;
    let dependent = dependencies(first, second);
    let shared = shared_reads(first, second);
    let finding = |outcome: Outcome| Finding {
        first: first.name.clone(),
        second: second.name.clone(),
        adjacent,
        shared: shared.clone(),
        outcome,
    };
    let blocked = |block: Block| Some(finding(Outcome::Blocked(block)));
    let launch = same_launch(first, second);
    if dependent.is_empty() && shared.is_empty() {
        let members = first.not_a_member().is_none() && second.not_a_member().is_none();
        let fits = launch.is_ok() && buffers_of(first, second) <= MAX_BUFFERS;
        return (adjacent && members && fits).then(|| finding(Outcome::SiblingsNoInput));
    }
    // A pair that depends on each other and is not adjacent is not reported.
    if !adjacent && !dependent.is_empty() {
        return None;
    }
    for stage in [first, second] {
        if let Some(why) = stage.not_a_member() {
            return blocked(Block::NotMember {
                stage: stage.name.clone(),
                why,
            });
        }
    }
    let count = buffers_of(first, second);
    // An unknown extent is reported only for a pair that nothing else blocks ("fails on an unknown extent alone"): the
    // cap and the hazards come first for it. Any other difference of launch shape is a block of its own.
    if let Err(block) = &launch
        && *block != Block::UnknownExtent
    {
        return blocked(block.clone());
    }
    if count > MAX_BUFFERS {
        return blocked(Block::Buffers(count));
    }
    if let Some(block) = hazard_block(first, second) {
        return blocked(block);
    }
    if let Err(block) = launch {
        return blocked(block);
    }
    if !dependent.is_empty() {
        let raw = dependent.iter().any(|(hazard, ..)| *hazard == Hazard::Raw);
        let in_place = !raw || first.form == Form::InPlace || second.form == Form::InPlace;
        return Some(finding(Outcome::Chain { in_place }));
    }
    let tag = if read_set(first) == read_set(second) {
        Tag::All
    } else {
        Tag::Some
    };
    if adjacent {
        return Some(finding(Outcome::Siblings { tag }));
    }
    for between in &stages[i + 1..j] {
        if let Some((hazard, handle)) = reorder_conflict(between, second) {
            return blocked(Block::Reorder {
                by: between.name.clone(),
                hazard,
                handle,
            });
        }
    }
    let across = stages[i + 1..j]
        .iter()
        .map(|stage| stage.name.clone())
        .collect();
    Some(finding(Outcome::Reorder { tag, across }))
}

impl Report {
    /// The report with the decisions of the grouping pass added: one line each, after the pairs.
    pub(crate) fn with_decisions(mut self, decisions: &[Decision]) -> Self {
        self.grouping = decisions.iter().map(Decision::line).collect();
        self
    }

    /// The counts of the batch.
    pub(crate) fn counts(&self) -> Counts {
        let mut counts = Counts {
            unread_stages: self.unread.len(),
            ..Counts::default()
        };
        for finding in &self.findings {
            match &finding.outcome {
                Outcome::Chain { in_place: false } => counts.chain_free += 1,
                Outcome::Chain { in_place: true } => counts.chain_in_place += 1,
                Outcome::Siblings { tag: Tag::All } => counts.siblings_all += 1,
                Outcome::Siblings { tag: Tag::Some } => counts.siblings_some += 1,
                Outcome::SiblingsNoInput => counts.siblings_no_input += 1,
                Outcome::Reorder { tag: Tag::All, .. } => counts.reorder_all += 1,
                Outcome::Reorder { tag: Tag::Some, .. } => counts.reorder_some += 1,
                Outcome::Blocked(Block::Reorder { .. }) => counts.reorder_blocked += 1,
                Outcome::Blocked(Block::UnknownExtent) => counts.unknown_extent += 1,
                Outcome::Blocked(_) => counts.blocked += 1,
            }
        }
        counts
    }

    /// The block of text for `batch`: a heading and one line per reported pair, in the order of the pairs. The wording
    /// and the layout are for people and may change between versions.
    pub(crate) fn render(&self, batch: &str) -> Vec<String> {
        let mut lines = vec![format!(
            "batch \"{batch}\" ({} stage{})",
            self.stages,
            if self.stages == 1 { "" } else { "s" }
        )];
        for (name, reason) in &self.unread {
            lines.push(format!(
                "  {:<9} {name:<28} {reason}; no pair is reported with it and it blocks every reorder across it",
                "unread"
            ));
        }
        for finding in &self.findings {
            let (kind, joiner, detail) = match &finding.outcome {
                Outcome::Chain { in_place } => (
                    "chain",
                    "->",
                    if *in_place {
                        "with an in-place member".to_owned()
                    } else {
                        "free + free".to_owned()
                    },
                ),
                Outcome::Siblings { tag } => ("siblings", "+", tag.text().to_owned()),
                Outcome::SiblingsNoInput => (
                    "note",
                    "+",
                    "siblings with no shared input, never a candidate".to_owned(),
                ),
                Outcome::Reorder { tag, across } => (
                    "reorder",
                    "+",
                    format!("{}; needs reorder across {}", tag.text(), across.join(", ")),
                ),
                Outcome::Blocked(Block::NotMember { stage, why }) => {
                    ("blocked", "+", format!("`{stage}` is {why}"))
                }
                Outcome::Blocked(Block::Shape(what)) => {
                    ("blocked", "+", format!("different launch shape ({what})"))
                }
                Outcome::Blocked(Block::UnknownExtent) => (
                    "unknown",
                    "+",
                    "unknown extent, so not a candidate".to_owned(),
                ),
                Outcome::Blocked(Block::Buffers(count)) => (
                    "blocked",
                    "+",
                    format!("{count} buffers, the most one kernel binds is {MAX_BUFFERS}"),
                ),
                Outcome::Blocked(Block::Hazard {
                    hazard,
                    handle,
                    detail,
                }) => (
                    "blocked",
                    "+",
                    format!("{} on `{handle}`: {detail}", hazard.name()),
                ),
                Outcome::Blocked(Block::Reorder { by, hazard, handle }) => (
                    "blocked",
                    "+",
                    format!("blocked by `{by}`: {} on `{handle}`", hazard.name()),
                ),
            };
            let pair = format!("{} {joiner} {}", finding.first, finding.second);
            let mut line = format!("  {kind:<9} {pair:<28} {detail}");
            let shows_shared = matches!(
                finding.outcome,
                Outcome::Chain { .. } | Outcome::Siblings { .. } | Outcome::Reorder { .. }
            );
            if shows_shared && !finding.shared.is_empty() {
                let _ = write!(line, "; shared reads: {}", finding.shared.join(", "));
            }
            lines.push(line);
        }
        lines.extend(self.grouping.iter().cloned());
        lines.extend(self.sync.iter().cloned());
        lines
    }

    /// The batch's report file for `batch` (schema 1): the counts and the text of [`Report::render`], as JSON with
    /// sorted keys and LF line ends. `cargo gust fusion` reads it; it is internal to that command.
    pub(crate) fn to_json(&self, batch: &str) -> String {
        let counts = self.counts();
        let mut text = String::from("{\n  \"batch\": ");
        push_json_string(&mut text, batch);
        text.push_str(",\n  \"counts\": {\n");
        let mut named: Vec<(&str, usize)> =
            Counts::NAMES.iter().copied().zip(counts.values()).collect();
        named.sort_unstable();
        for (index, (name, value)) in named.iter().enumerate() {
            let separator = if index + 1 == named.len() { "" } else { "," };
            let _ = writeln!(text, "    \"{name}\": {value}{separator}");
        }
        let _ = write!(
            text,
            "  }},\n  \"schema\": 1,\n  \"stages\": {},\n  \"text\": [\n",
            self.stages
        );
        let lines = self.render(batch);
        for (index, line) in lines.iter().enumerate() {
            text.push_str("    ");
            push_json_string(&mut text, line);
            text.push_str(if index + 1 == lines.len() {
                "\n"
            } else {
                ",\n"
            });
        }
        text.push_str("  ]\n}\n");
        text
    }
}

/// A JSON string literal: `"`, `\` and control characters escaped, everything else as UTF-8.
fn push_json_string(into: &mut String, text: &str) {
    into.push('"');
    for character in text.chars() {
        match character {
            '"' => into.push_str("\\\""),
            '\\' => into.push_str("\\\\"),
            '\n' => into.push_str("\\n"),
            '\r' => into.push_str("\\r"),
            '\t' => into.push_str("\\t"),
            control if (control as u32) < 0x20 => {
                let _ = write!(into, "\\u{:04x}", control as u32);
            }
            other => into.push(other),
        }
    }
    into.push('"');
}

#[cfg(test)]
#[path = "fusion_tests.rs"]
mod tests;
