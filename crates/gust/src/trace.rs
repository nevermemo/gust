//! The step-through view of one element on the CPU twin (m15.t1, provisional).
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

/// How a value prints in a trace. Implemented for the scalars (`Debug`: `3`, `3.0`, `true`), the math vectors and tuples
/// (`(a, b)`) and arrays (`[a, b]`, the first [`ARRAY_SHOWN`] elements, then `... (N total)`). In a traced build the
/// `#[gpu_module]` macro implements it for the module's structs (`Name { field: value }`, in declaration order) and
/// enums (the variant's name), and `#[derive(GpuStruct)]` and `#[derive(GpuEnum)]` do the same for theirs. Any other
/// type prints `<not shown>`. The spelling is for people; the values are the CPU twin's, which may differ from the
/// GPU's (D39).
///
/// Do not implement it for a `#[gpu_module]` type or a type that derives `GpuStruct` or `GpuEnum`: the traced build
/// implements it, and the two impls would collide (E0119) only in that build.
///
/// The derives implement it under the switch, so such a type prints wherever a traced kernel holds it. Today no traced
/// kernel can hold one: a derived type reaches only generated stage kernels, which have no traced copy.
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
/// How many elements of an array a trace prints; a longer array ends with `... (N total)`.
pub const ARRAY_SHOWN: usize = 16;

impl<T: TraceValue, const N: usize> TraceValue for [T; N] {
    fn trace_text(&self) -> String {
        let mut parts: Vec<String> = self
            .iter()
            .take(ARRAY_SHOWN)
            .map(TraceValue::trace_text)
            .collect();
        if N > ARRAY_SHOWN {
            parts.push(format!("... ({N} total)"));
        }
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
    /// A store to `buffer[index]`, or to a field of that element (`buffer[index].a.b`): then `field` holds the path
    /// (`a.b`).
    Store {
        /// The buffer (or array) as written.
        buffer: String,
        /// The index.
        index: String,
        /// The field path stored to, as written without the leading dot (`a.b`); `None` for a store of the whole
        /// element.
        field: Option<String>,
        /// The value stored (the new value of the field or element for a compound assignment).
        value: String,
    },
    /// A store to a texture (`texture.store(x, y, value)`): the texel and the value stored.
    TextureStore {
        /// The texture as written.
        texture: String,
        /// The texel column.
        x: String,
        /// The texel row.
        y: String,
        /// The value stored.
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
    /// The arm a statement `match` took.
    Arm {
        /// The matched expression as written.
        scrutinee: String,
        /// The arm's pattern as written, with its guard when it has one.
        arm: String,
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
            Self::TextureStore { .. } => "texture_store",
            Self::Branch { .. } => "branch",
            Self::Iteration { .. } => "iteration",
            Self::Return { .. } => "return",
            Self::Assert { .. } => "assert",
            Self::Log { .. } => "log",
            Self::Arm { .. } => "arm",
            Self::Untraced { .. } => "untraced",
        }
    }
}

/// `,"name":"value"` for a string field.
fn json_field(name: &str, value: &str, out: &mut String) {
    out.push_str(",\"");
    out.push_str(name);
    out.push_str("\":");
    json_string(value, out);
}

/// `,"name":true` for a boolean field.
fn json_flag(name: &str, value: bool, out: &mut String) {
    out.push_str(&format!(",\"{name}\":{value}"));
}

impl TraceKind {
    /// The kind's own parts as JSON fields, each led by a comma.
    fn json_fields(&self, out: &mut String) {
        match self {
            Self::Let { name, value } | Self::Iteration { name, value } => {
                json_field("name", name, out);
                json_field("value", value, out);
            }
            Self::Assign { place, value } => {
                json_field("place", place, out);
                json_field("value", value, out);
            }
            Self::Store {
                buffer,
                index,
                field,
                value,
            } => {
                json_field("buffer", buffer, out);
                json_field("index", index, out);
                if let Some(field) = field {
                    json_field("field", field, out);
                }
                json_field("value", value, out);
            }
            Self::TextureStore {
                texture,
                x,
                y,
                value,
            } => {
                json_field("texture", texture, out);
                json_field("x", x, out);
                json_field("y", y, out);
                json_field("value", value, out);
            }
            Self::Branch {
                keyword,
                condition,
                taken,
            } => {
                json_field("keyword", keyword, out);
                json_field("condition", condition, out);
                json_flag("taken", *taken, out);
            }
            Self::Return { value } => match value {
                Some(value) => json_field("value", value, out),
                None => out.push_str(",\"value\":null"),
            },
            Self::Assert { condition, held } => {
                json_field("condition", condition, out);
                json_flag("held", *held, out);
            }
            Self::Log { text } => json_field("message", text, out),
            Self::Arm { scrutinee, arm } => {
                json_field("scrutinee", scrutinee, out);
                json_field("arm", arm, out);
            }
            Self::Untraced { what } => json_field("what", what, out),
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
                field: None,
                value,
            } => write!(formatter, "{buffer}[{index}] = {value}"),
            Self::Store {
                buffer,
                index,
                field: Some(field),
                value,
            } => write!(formatter, "{buffer}[{index}].{field} = {value}"),
            Self::TextureStore {
                texture,
                x,
                y,
                value,
            } => write!(formatter, "{texture}[({x}, {y})] = {value}"),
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
            Self::Arm { scrutinee, arm } => write!(formatter, "match {scrutinee}: arm {arm}"),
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
    /// The trace as one line of JSON (for an inspector): `kernel`, `element`, `dropped`, `events` and `panicked`. Each
    /// event has `file`, `line`, `column` and `kind`, then the parts of its kind as fields of their own, then the
    /// statement's display `text`:
    ///
    /// | `kind` | fields |
    /// | --- | --- |
    /// | `let` | `name`, `value` |
    /// | `assign` | `place`, `value` |
    /// | `store` | `buffer`, `index`, `field` (only for a store to a field of the element), `value` |
    /// | `texture_store` | `texture`, `x`, `y`, `value` |
    /// | `branch` | `keyword`, `condition`, `taken` (a JSON boolean) |
    /// | `iteration` | `name`, `value` |
    /// | `return` | `value` (a string, or `null` for a bare `return`) |
    /// | `assert` | `condition`, `held` (a JSON boolean) |
    /// | `log` | `message` (the formatted line) |
    /// | `arm` | `scrutinee`, `arm` |
    /// | `untraced` | `what` |
    ///
    /// Every value is a string in the spelling of [`TraceValue`], so a non-finite float needs no special case. The
    /// fields are provisional (D344). The display `text` is for people and not a stable format.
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
                ",\"line\":{},\"column\":{},\"kind\":\"{}\"",
                event.line,
                event.column,
                event.kind.name()
            ));
            event.kind.json_fields(&mut out);
            out.push_str(",\"text\":");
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
            field: None,
            value,
        },
    );
}

/// A store to a field of `buffer[index]`. Macro support.
#[doc(hidden)]
pub fn __store_field(
    file: &'static str,
    line: u32,
    column: u32,
    buffer: &str,
    index: String,
    field: &str,
    value: String,
) {
    let buffer = buffer.to_owned();
    let field = Some(field.to_owned());
    push(
        file,
        line,
        column,
        TraceKind::Store {
            buffer,
            index,
            field,
            value,
        },
    );
}

/// A store to a texture: `texture.store(x, y, value)`. Macro support.
#[doc(hidden)]
pub fn __texture_store(
    file: &'static str,
    line: u32,
    column: u32,
    texture: &str,
    x: String,
    y: String,
    value: String,
) {
    let texture = texture.to_owned();
    push(
        file,
        line,
        column,
        TraceKind::TextureStore {
            texture,
            x,
            y,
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

/// A `gpu_log!`: `format` with each hole replaced by the next argument's text in the trace's spelling. The hole's
/// letter is not applied: the arguments arrive as text, so a `{x}` hole shows decimal, `{f}` of an integer shows the
/// integer and `{u}` of a float shows the float. Macro support.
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

/// The arm a statement `match` took. Macro support.
#[doc(hidden)]
pub fn __arm(file: &'static str, line: u32, column: u32, scrutinee: &str, arm: &str) {
    let scrutinee = scrutinee.to_owned();
    let arm = arm.to_owned();
    push(file, line, column, TraceKind::Arm { scrutinee, arm });
}

/// A statement form the walker does not trace. Macro support.
#[doc(hidden)]
pub fn __untraced(file: &'static str, line: u32, column: u32, what: &str) {
    let what = what.to_owned();
    push(file, line, column, TraceKind::Untraced { what });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(kind: TraceKind) -> TraceEvent {
        TraceEvent {
            file: "src/k.rs",
            line: 7,
            column: 9,
            kind,
        }
    }

    fn trace_of(kinds: Vec<TraceKind>) -> ElementTrace {
        ElementTrace {
            kernel: "k::run".to_owned(),
            element: [3, 0, 0],
            events: kinds.into_iter().map(event).collect(),
            dropped: 0,
            panicked: None,
        }
    }

    #[test]
    fn an_array_prints_its_first_sixteen_elements_and_the_total() {
        assert_eq!([0u32; 0].trace_text(), "[]");
        assert_eq!([1u32, 2, 3].trace_text(), "[1, 2, 3]");
        let sixteen: [u32; 16] = core::array::from_fn(|index| index as u32);
        assert_eq!(
            sixteen.trace_text(),
            "[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]"
        );
        let seventeen: [u32; 17] = core::array::from_fn(|index| index as u32);
        assert_eq!(
            seventeen.trace_text(),
            "[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, ... (17 total)]"
        );
        // An array of arrays cuts each level on its own.
        let rows = [[0.5f32; 20]; 2];
        let text = rows.trace_text();
        assert_eq!(text.matches("... (20 total)").count(), 2, "{text}");
        assert!(!text.contains("(2 total)"), "{text}");
    }

    #[test]
    fn scalars_vectors_and_tuples_keep_their_spelling() {
        assert_eq!(3u32.trace_text(), "3");
        assert_eq!(3.0f32.trace_text(), "3.0");
        assert_eq!(0.1f32.trace_text(), "0.1");
        assert_eq!(true.trace_text(), "true");
        assert_eq!(
            crate::math::Vec2::new(0.5, 1.25).trace_text(),
            "(0.5, 1.25)"
        );
        assert_eq!((1u32, 2u32, 3u32).trace_text(), "(1, 2, 3)");
        assert_eq!(f32::NAN.trace_text(), "NaN");
        assert_eq!(f32::INFINITY.trace_text(), "inf");
    }

    #[test]
    fn every_kind_has_its_own_json_fields() {
        let trace = trace_of(vec![
            TraceKind::Let {
                name: "p".to_owned(),
                value: "(1, 2)".to_owned(),
            },
            TraceKind::Assign {
                place: "p.x".to_owned(),
                value: "4".to_owned(),
            },
            TraceKind::Store {
                buffer: "out".to_owned(),
                index: "3".to_owned(),
                field: None,
                value: "NaN".to_owned(),
            },
            TraceKind::Store {
                buffer: "agents".to_owned(),
                index: "2".to_owned(),
                field: Some("pos.x".to_owned()),
                value: "1.5".to_owned(),
            },
            TraceKind::TextureStore {
                texture: "img".to_owned(),
                x: "4".to_owned(),
                y: "5".to_owned(),
                value: "(1, 0.5)".to_owned(),
            },
            TraceKind::Branch {
                keyword: "if",
                condition: "a < b".to_owned(),
                taken: false,
            },
            TraceKind::Iteration {
                name: "k".to_owned(),
                value: "2".to_owned(),
            },
            TraceKind::Return { value: None },
            TraceKind::Return {
                value: Some("5".to_owned()),
            },
            TraceKind::Assert {
                condition: "x < 1".to_owned(),
                held: true,
            },
            TraceKind::Log {
                text: "a \"b\"".to_owned(),
            },
            TraceKind::Arm {
                scrutinee: "mode".to_owned(),
                arm: "Mode::Fast | Mode::Slow".to_owned(),
            },
            TraceKind::Untraced {
                what: "if let".to_owned(),
            },
        ]);
        let head = "{\"file\":\"src/k.rs\",\"line\":7,\"column\":9,\"kind\":";
        let expected = [
            "\"let\",\"name\":\"p\",\"value\":\"(1, 2)\",\"text\":\"let p = (1, 2)\"",
            "\"assign\",\"place\":\"p.x\",\"value\":\"4\",\"text\":\"p.x = 4\"",
            "\"store\",\"buffer\":\"out\",\"index\":\"3\",\"value\":\"NaN\",\"text\":\"out[3] = NaN\"",
            "\"store\",\"buffer\":\"agents\",\"index\":\"2\",\"field\":\"pos.x\",\"value\":\"1.5\",\"text\":\"agents[2].pos.x = 1.5\"",
            "\"texture_store\",\"texture\":\"img\",\"x\":\"4\",\"y\":\"5\",\"value\":\"(1, 0.5)\",\"text\":\"img[(4, 5)] = (1, 0.5)\"",
            "\"branch\",\"keyword\":\"if\",\"condition\":\"a < b\",\"taken\":false,\"text\":\"if a < b: false\"",
            "\"iteration\",\"name\":\"k\",\"value\":\"2\",\"text\":\"for k = 2\"",
            "\"return\",\"value\":null,\"text\":\"return\"",
            "\"return\",\"value\":\"5\",\"text\":\"return 5\"",
            "\"assert\",\"condition\":\"x < 1\",\"held\":true,\"text\":\"assert x < 1: true\"",
            "\"log\",\"message\":\"a \\\"b\\\"\",\"text\":\"log: a \\\"b\\\"\"",
            "\"arm\",\"scrutinee\":\"mode\",\"arm\":\"Mode::Fast | Mode::Slow\",\"text\":\"match mode: arm Mode::Fast | Mode::Slow\"",
            "\"untraced\",\"what\":\"if let\",\"text\":\"untraced: if let\"",
        ];
        let events = expected
            .iter()
            .map(|tail| format!("{head}{tail}}}"))
            .collect::<Vec<_>>()
            .join(",");
        assert_eq!(
            trace.to_json(),
            format!(
                "{{\"kernel\":\"k::run\",\"element\":[3,0,0],\"dropped\":0,\"events\":[{events}],\"panicked\":null}}"
            )
        );
    }

    #[test]
    fn display_ends_with_the_dropped_count_and_the_panic() {
        let mut trace = trace_of(vec![TraceKind::Arm {
            scrutinee: "mode".to_owned(),
            arm: "Mode::Fast".to_owned(),
        }]);
        trace.dropped = 2;
        trace.panicked = Some("boom".to_owned());
        assert_eq!(
            trace.to_string(),
            "k::run, element (3, 0, 0)\nsrc/k.rs:7:9  match mode: arm Mode::Fast\n... 2 more events dropped\npanicked: boom"
        );
        assert!(trace.to_json().ends_with("\"panicked\":\"boom\"}"));
    }
}
