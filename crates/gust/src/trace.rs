//! The step-through view of one element on the CPU twin (spike m15.t1, provisional).
//!
//! Under `GUST_DEBUG=1`, in the builds that have `capture`, a kernel's module also holds a traced copy of the twin body
//! (`__gust_trace_<kernel>`): the same statements with a call after each traced one. [`Captured::trace_element`]
//! runs that copy for one invocation and returns what it did, statement by statement, as an [`ElementTrace`].
//!
//! [`Captured::trace_element`]: crate::capture::Captured::trace_element

use core::fmt;
use std::cell::RefCell;

use crate::KernelDescriptor;

/// The most events one trace keeps; the rest are counted in [`ElementTrace::dropped`].
pub const MAX_EVENTS: usize = 65_536;

/// How a value prints in a trace. Implemented for the scalars, `bool`, the math vectors, tuples and arrays of these; the
/// `#[gpu_module]` macro implements it for the module's structs in a traced build. Any other type prints `<not shown>`.
pub trait TraceValue {
    /// The value as the trace spells it.
    fn trace_text(&self) -> String;
}

macro_rules! trace_scalar {
    ($($ty:ty),+) => {
        $(impl TraceValue for $ty {
            fn trace_text(&self) -> String {
                format!("{self:?}")
            }
        })+
    };
}
trace_scalar!(
    f32, f64, u8, u16, u32, u64, usize, i8, i16, i32, i64, isize, bool
);

impl<T: TraceValue + ?Sized> TraceValue for &T {
    fn trace_text(&self) -> String {
        (**self).trace_text()
    }
}

fn join(parts: &[String]) -> String {
    parts.join(", ")
}

macro_rules! trace_vector {
    ($($ty:ty: $($field:ident),+;)+) => {
        $(impl TraceValue for $ty {
            fn trace_text(&self) -> String {
                format!("({})", join(&[$(self.$field.trace_text()),+]))
            }
        })+
    };
}
trace_vector! {
    crate::math::Vec2: x, y;
    crate::math::Vec3: x, y, z;
    crate::math::Vec4: x, y, z, w;
    crate::math::IVec2: x, y;
    crate::math::IVec4: x, y, z, w;
    crate::math::UVec2: x, y;
    crate::math::UVec3: x, y, z;
    crate::math::UVec4: x, y, z, w;
}

impl<A: TraceValue, B: TraceValue> TraceValue for (A, B) {
    fn trace_text(&self) -> String {
        format!("({})", join(&[self.0.trace_text(), self.1.trace_text()]))
    }
}
impl<A: TraceValue, B: TraceValue, C: TraceValue> TraceValue for (A, B, C) {
    fn trace_text(&self) -> String {
        format!(
            "({})",
            join(&[
                self.0.trace_text(),
                self.1.trace_text(),
                self.2.trace_text()
            ])
        )
    }
}
impl<A: TraceValue, B: TraceValue, C: TraceValue, D: TraceValue> TraceValue for (A, B, C, D) {
    fn trace_text(&self) -> String {
        format!(
            "({})",
            join(&[
                self.0.trace_text(),
                self.1.trace_text(),
                self.2.trace_text(),
                self.3.trace_text()
            ])
        )
    }
}
impl<T: TraceValue, const N: usize> TraceValue for [T; N] {
    fn trace_text(&self) -> String {
        let parts: Vec<String> = self.iter().map(TraceValue::trace_text).collect();
        format!("[{}]", join(&parts))
    }
}

/// Autoref specialisation: `(&__Probe(&value)).__text()` picks [`TraceValue`] when the type has it and `<not shown>`
/// otherwise, so a type never breaks the build. Macro support.
#[doc(hidden)]
pub struct __Probe<'a, T: ?Sized>(pub &'a T);

/// The preferred arm of the probe. Macro support.
#[doc(hidden)]
pub trait __Shown {
    /// The value's text.
    fn __text(&self) -> String;
}
impl<T: TraceValue + ?Sized> __Shown for __Probe<'_, T> {
    fn __text(&self) -> String {
        self.0.trace_text()
    }
}

/// The fallback arm of the probe. Macro support.
#[doc(hidden)]
pub trait __NotShown {
    /// `<not shown>`.
    fn __text(&self) -> String;
}
impl<T: ?Sized> __NotShown for &__Probe<'_, T> {
    fn __text(&self) -> String {
        "<not shown>".to_owned()
    }
}

/// What one traced statement did.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TraceKind {
    /// `let name = value`.
    Let {
        /// The bound name.
        name: String,
        /// Its value.
        value: String,
    },
    /// A local (or a field of one) took a new value.
    Assign {
        /// The place as written.
        place: String,
        /// Its value after the statement.
        value: String,
    },
    /// A store to `buffer[index]`.
    Store {
        /// The buffer (or array) as written.
        buffer: String,
        /// The index.
        index: String,
        /// The value stored (the new value of the element for a compound assignment).
        value: String,
    },
    /// The value of an `if` or `while` condition.
    Branch {
        /// `if` or `while`.
        keyword: &'static str,
        /// The condition as written.
        condition: String,
        /// Whether it held.
        taken: bool,
    },
    /// The loop variable at the start of one `for` iteration.
    Iteration {
        /// The loop variable.
        name: String,
        /// Its value.
        value: String,
    },
    /// A `return`.
    Return {
        /// The returned value, if any.
        value: Option<String>,
    },
    /// A `gpu_assert!` and whether its condition held.
    Assert {
        /// The condition as written.
        condition: String,
        /// Whether it held.
        held: bool,
    },
    /// A `gpu_log!` line.
    Log {
        /// The formatted line.
        text: String,
    },
    /// A statement form the walker does not trace.
    Untraced {
        /// What it was.
        what: String,
    },
}

impl TraceKind {
    fn name(&self) -> &'static str {
        match self {
            Self::Let { .. } => "let",
            Self::Assign { .. } => "assign",
            Self::Store { .. } => "store",
            Self::Branch { .. } => "branch",
            Self::Iteration { .. } => "iteration",
            Self::Return { .. } => "return",
            Self::Assert { .. } => "assert",
            Self::Log { .. } => "log",
            Self::Untraced { .. } => "untraced",
        }
    }
}

impl fmt::Display for TraceKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Let { name, value } => write!(formatter, "let {name} = {value}"),
            Self::Assign { place, value } => write!(formatter, "{place} = {value}"),
            Self::Store {
                buffer,
                index,
                value,
            } => write!(formatter, "{buffer}[{index}] = {value}"),
            Self::Branch {
                keyword,
                condition,
                taken,
            } => write!(formatter, "{keyword} {condition}: {taken}"),
            Self::Iteration { name, value } => write!(formatter, "for {name} = {value}"),
            Self::Return { value: None } => write!(formatter, "return"),
            Self::Return { value: Some(value) } => write!(formatter, "return {value}"),
            Self::Assert { condition, held } => write!(formatter, "assert {condition}: {held}"),
            Self::Log { text } => write!(formatter, "log: {text}"),
            Self::Untraced { what } => write!(formatter, "untraced: {what}"),
        }
    }
}

/// One traced statement: where it is and what it did.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct TraceEvent {
    /// The file, as the module's origin records it.
    pub file: &'static str,
    /// The line, counted from 1.
    pub line: u32,
    /// The column, counted from 1.
    pub column: u32,
    /// What the statement did.
    pub kind: TraceKind,
}

impl fmt::Display for TraceEvent {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{}:{}:{}  {}",
            self.file, self.line, self.column, self.kind
        )
    }
}

/// What one invocation of a kernel did on the CPU twin, statement by statement (see the [module](self)).
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ElementTrace {
    /// The kernel, `module::name`.
    pub kernel: String,
    /// The invocation id.
    pub element: [u32; 3],
    /// The events, in order, at most [`MAX_EVENTS`].
    pub events: Vec<TraceEvent>,
    /// How many events came after the cap and were not kept.
    pub dropped: usize,
    /// The panic message when the body panicked (a failed `gpu_assert!`, an index out of range): the events are those
    /// up to the panic. A store records its event after the store, so the panicking store itself has none. A
    /// `panic = "abort"` build cannot keep the trace.
    pub panicked: Option<String>,
}

impl fmt::Display for ElementTrace {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [x, y, z] = self.element;
        write!(formatter, "{}, element ({x}, {y}, {z})", self.kernel)?;
        for event in &self.events {
            write!(formatter, "\n{event}")?;
        }
        if self.dropped > 0 {
            write!(formatter, "\n... {} more events dropped", self.dropped)?;
        }
        if let Some(message) = &self.panicked {
            write!(formatter, "\npanicked: {message}")?;
        }
        Ok(())
    }
}

fn json_string(text: &str, out: &mut String) {
    out.push('"');
    for character in text.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            character if (character as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", character as u32));
            }
            character => out.push(character),
        }
    }
    out.push('"');
}

impl ElementTrace {
    /// The trace as one line of JSON (for an inspector): `kernel`, `element`, `dropped` and `events`, each with `file`,
    /// `line`, `column`, `kind` and the statement's `text`.
    pub fn to_json(&self) -> String {
        let mut out = String::from("{\"kernel\":");
        json_string(&self.kernel, &mut out);
        let [x, y, z] = self.element;
        out.push_str(&format!(
            ",\"element\":[{x},{y},{z}],\"dropped\":{},\"events\":[",
            self.dropped
        ));
        for (index, event) in self.events.iter().enumerate() {
            if index > 0 {
                out.push(',');
            }
            out.push_str("{\"file\":");
            json_string(event.file, &mut out);
            out.push_str(&format!(
                ",\"line\":{},\"column\":{},\"kind\":\"{}\",\"text\":",
                event.line,
                event.column,
                event.kind.name()
            ));
            json_string(&event.kind.to_string(), &mut out);
            out.push('}');
        }
        out.push_str("],\"panicked\":");
        match &self.panicked {
            Some(message) => json_string(message, &mut out),
            None => out.push_str("null"),
        }
        out.push('}');
        out
    }
}

struct Recorder {
    kernel: String,
    element: [u32; 3],
    events: Vec<TraceEvent>,
    dropped: usize,
}

thread_local! {
    /// The trace being recorded on this thread: a replay runs the traced body on the calling thread.
    static RECORDER: RefCell<Option<Recorder>> = const { RefCell::new(None) };
}

/// The text of a panic payload.
pub(crate) fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(text) = payload.downcast_ref::<&str>() {
        (*text).to_owned()
    } else if let Some(text) = payload.downcast_ref::<String>() {
        text.clone()
    } else {
        "<non-text panic payload>".to_owned()
    }
}

/// The scope of one traced element: events are recorded on this thread until it is finished or dropped.
pub(crate) struct TraceScope {
    outer: Option<Recorder>,
    finished: bool,
    thread: std::marker::PhantomData<*const ()>,
}

impl TraceScope {
    pub(crate) fn open(kernel: &KernelDescriptor, element: [u32; 3]) -> Self {
        let outer = RECORDER.with(|recorder| {
            recorder.borrow_mut().replace(Recorder {
                kernel: kernel.qualified_name().to_string(),
                element,
                events: Vec::new(),
                dropped: 0,
            })
        });
        Self {
            outer,
            finished: false,
            thread: std::marker::PhantomData,
        }
    }

    pub(crate) fn finish(mut self, panicked: Option<String>) -> ElementTrace {
        self.finished = true;
        let _ = self.thread;
        let recorder = RECORDER
            .with(|recorder| std::mem::replace(&mut *recorder.borrow_mut(), self.outer.take()))
            .expect("the scope's recorder is in place");
        ElementTrace {
            kernel: recorder.kernel,
            element: recorder.element,
            events: recorder.events,
            dropped: recorder.dropped,
            panicked,
        }
    }
}

impl Drop for TraceScope {
    fn drop(&mut self) {
        if !self.finished {
            // An error return of the replay: the trace is not wanted, the outer one comes back.
            let outer = self.outer.take();
            let _ = RECORDER.try_with(|recorder| *recorder.borrow_mut() = outer);
        }
    }
}

fn push(file: &'static str, line: u32, column: u32, kind: TraceKind) {
    RECORDER.with(|recorder| {
        if let Some(recorder) = recorder.borrow_mut().as_mut() {
            if recorder.events.len() < MAX_EVENTS {
                recorder.events.push(TraceEvent {
                    file,
                    line,
                    column,
                    kind,
                });
            } else {
                recorder.dropped += 1;
            }
        }
    });
}

/// `let name = value`. Macro support.
#[doc(hidden)]
pub fn __let(file: &'static str, line: u32, column: u32, name: &str, value: String) {
    let name = name.to_owned();
    push(file, line, column, TraceKind::Let { name, value });
}

/// A local took a new value. Macro support.
#[doc(hidden)]
pub fn __assign(file: &'static str, line: u32, column: u32, place: &str, value: String) {
    let place = place.to_owned();
    push(file, line, column, TraceKind::Assign { place, value });
}

/// A store to `buffer[index]`. Macro support.
#[doc(hidden)]
pub fn __store(
    file: &'static str,
    line: u32,
    column: u32,
    buffer: &str,
    index: String,
    value: String,
) {
    let buffer = buffer.to_owned();
    push(
        file,
        line,
        column,
        TraceKind::Store {
            buffer,
            index,
            value,
        },
    );
}

/// The value of a condition. Macro support.
#[doc(hidden)]
pub fn __branch(
    file: &'static str,
    line: u32,
    column: u32,
    keyword: &'static str,
    condition: &str,
    taken: bool,
) {
    let condition = condition.to_owned();
    push(
        file,
        line,
        column,
        TraceKind::Branch {
            keyword,
            condition,
            taken,
        },
    );
}

/// The loop variable of one iteration. Macro support.
#[doc(hidden)]
pub fn __iteration(file: &'static str, line: u32, column: u32, name: &str, value: String) {
    let name = name.to_owned();
    push(file, line, column, TraceKind::Iteration { name, value });
}

/// A `return`. Macro support.
#[doc(hidden)]
pub fn __return(file: &'static str, line: u32, column: u32, value: Option<String>) {
    push(file, line, column, TraceKind::Return { value });
}

/// A `gpu_assert!`. Macro support.
#[doc(hidden)]
pub fn __assert(file: &'static str, line: u32, column: u32, condition: &str, held: bool) {
    let condition = condition.to_owned();
    push(file, line, column, TraceKind::Assert { condition, held });
}

/// A `gpu_log!`: `format` with each hole replaced by the next argument's text. Macro support.
#[doc(hidden)]
pub fn __log(file: &'static str, line: u32, column: u32, format: &str, arguments: &[String]) {
    let mut text = String::new();
    let mut next = arguments.iter();
    let mut characters = format.chars().peekable();
    while let Some(character) = characters.next() {
        match character {
            '{' if characters.peek() == Some(&'{') => {
                characters.next();
                text.push('{');
            }
            '}' if characters.peek() == Some(&'}') => {
                characters.next();
                text.push('}');
            }
            '{' => {
                for inner in characters.by_ref() {
                    if inner == '}' {
                        break;
                    }
                }
                text.push_str(next.next().map_or("?", String::as_str));
            }
            other => text.push(other),
        }
    }
    push(file, line, column, TraceKind::Log { text });
}

/// A statement form the walker does not trace. Macro support.
#[doc(hidden)]
pub fn __untraced(file: &'static str, line: u32, column: u32, what: &str) {
    let what = what.to_owned();
    push(file, line, column, TraceKind::Untraced { what });
}
