//! The debug build's `gpu_assert!` support (slice m14.g3a1, D240).
//!
//! A kernel built with `GUST_DEBUG=1` carries one hidden storage parameter, `__gust_debug`, and a [`DebugInfo`] that
//! names its binding and lists the kernel's assert sites. A host that runs such a kernel leases a small buffer, writes
//! the header ([`header`]) before the dispatch, waits for the dispatch and decodes the buffer with [`decode`].
//!
//! Buffer layout (little-endian `u32` words, every access on the GPU is atomic):
//!
//! | words | meaning |
//! | --- | --- |
//! | 0 | layout version ([`VERSION`]) |
//! | 1 | fault capacity `F` |
//! | 2 | log capacity `L`: [`LOG_CAPACITY`] for a kernel with a `gpu_log!`, 0 (no log region) for any other |
//! | 3 | fault cursor: the number of attempts to record a fault (it may exceed `F`) |
//! | 4 | log cursor: the number of attempts to record a log line (it may exceed `L`) |
//! | 5 to 7 | reserved |
//! | 8 and after | `F` fault records of 8 words: site, x, y, z, kind ([`FaultKind`]), two argument words, one reserved |
//! | after the faults | `L` log records of 8 words: site, x, y, z, four argument words ([`LOG_WORDS`]) |
//!
//! The kind is 0 for an assert, 1 for an index out of bounds (arguments: the index and the length) and 2 for a zero
//! divisor. A fourth kind, [`KIND_INDIRECT_COUNT`], is written by the host's own check pass, never by a kernel (m15.indcheck,
//! provisional, D344): its record has the site word [`LAUNCH_FAULT_SITE`] (no site), the three workgroup-count words read
//! from the indirect arguments buffer in the element words, and the device limit in argument word 5; it is decoded into
//! [`DebugReport::launch_faults`]. The semantics are in `docs/SEMANTICS.md`; the report texts are the diagnostics
//! `GUST-R0001`, `GUST-R0002` and `GUST-R0003`, plus `GUST-R0005` (faults dropped past the fault capacity), `GUST-R0004`
//! (log lines dropped past [`LOG_CAPACITY`]) and `GUST-R0006` (an indirect workgroup count above the device limit).
//!
//! A kernel with a `gpu_log!` uses [`header_with_logs`] in place of [`header`], and [`decode_with_logs`], which takes the
//! kernel's log sites, in place of [`decode`].
//!
//! The CPU twin of a kernel with a `gpu_log!` keeps the same lines in a sink of the same bound when the build has
//! `GUST_DEBUG=1` (m14.g4log, step 2d): see [`crate::cpu::CpuDevice::take_debug_reports`].

use core::fmt;

pub use crate::trace::{ElementTrace, TraceEvent, TraceKind, TraceValue};

/// The layout version the host writes into word 0.
pub const VERSION: u32 = 1;
/// The number of header words.
pub const HEADER_WORDS: usize = 8;
/// The number of words of one fault record.
pub const FAULT_WORDS: usize = 8;
/// The fault capacity a host writes into word 1 in this slice.
pub const FAULT_CAPACITY: u32 = 16;
/// The size of the whole buffer, in words, for [`FAULT_CAPACITY`] fault records.
pub const BUFFER_WORDS: usize = HEADER_WORDS + FAULT_CAPACITY as usize * FAULT_WORDS;
/// The counters stop counting past this value, so a counter never wraps.
pub const COUNTER_LIMIT: u32 = 1 << 31;
/// The site word of a launch fault record: the fault belongs to the launch, not to a site of the kernel (m15.indcheck,
/// provisional, D344). No kernel has a site with this id.
pub const LAUNCH_FAULT_SITE: u32 = u32::MAX;
/// The kind word (word 4) of the record the host's indirect check pass writes (m15.indcheck, provisional, D344). A kernel
/// never writes this kind; [`FaultKind`] does not list it.
pub const KIND_INDIRECT_COUNT: u32 = 3;
/// The number of words of one log record: the site, the element (x, y, z) and four argument words (provisional, D344).
pub const LOG_WORDS: usize = 8;
/// The log capacity a host writes into word 2 for a kernel with a `gpu_log!`: the first this many lines (by arrival on the
/// GPU; in element order on the sequential CPU twin) are kept, the rest are counted (provisional, D344).
pub const LOG_CAPACITY: u32 = 4096;
/// The size of the whole buffer of a kernel with a `gpu_log!`, in words: the fault buffer and [`LOG_CAPACITY`] log records
/// (provisional, D344).
pub const LOG_BUFFER_WORDS: usize = BUFFER_WORDS + LOG_CAPACITY as usize * LOG_WORDS;

/// One `gpu_assert!` site of a kernel: where the assert is written and what it asserts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DebugSite {
    /// The number the shader reports for this site (its index in [`DebugInfo::sites`]).
    pub id: u32,
    /// The file that holds the assert, as the module's origin records it.
    pub file: &'static str,
    /// The line of the assert, counted from 1.
    pub line: u32,
    /// The column of the assert, counted from 1.
    pub column: u32,
    /// The asserted condition as its tokens print (`input [i] < 100u32`: the tokens, not the source text).
    pub text: &'static str,
}

/// What a kernel built with `GUST_DEBUG=1` says about its hidden debug parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DebugInfo {
    /// The binding (group 0) of the hidden `__gust_debug` storage buffer; the last parameter of the kernel.
    pub binding: u32,
    /// The assert sites of the kernel, indexed by [`DebugSite::id`].
    pub sites: &'static [DebugSite],
}

/// What a recorded fault is (word 4 of its record; provisional, D344). Zero is an assert, which is what the argument
/// words held before the automatic checks existed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FaultKind {
    /// A failed `gpu_assert!` (GUST-R0003).
    Assert,
    /// An index at or past the length of a storage buffer (GUST-R0001); `args[0]` is the index as a `u32`, `args[1]`
    /// the length.
    Index,
    /// An integer division or remainder by zero (GUST-R0002).
    ZeroDivisor,
}

impl FaultKind {
    /// The kind a record's word 4 names, or `None` for a word this build does not know.
    pub const fn from_word(word: u32) -> Option<Self> {
        match word {
            0 => Some(Self::Assert),
            1 => Some(Self::Index),
            2 => Some(Self::ZeroDivisor),
            _ => None,
        }
    }
}

/// One failed check: its site, its kind and the element that failed it.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct DebugFault {
    /// The site that failed.
    pub site: DebugSite,
    /// The dispatch-thread id (`x`, `y`, `z`) of the invocation that failed it.
    pub element: [u32; 3],
    /// What failed (provisional, D344).
    pub kind: FaultKind,
    /// The record's argument words 5 and 6 (the record has no more in use; word 7 is reserved): the index and the
    /// length of an index fault, zero for the other kinds. Provisional, D344.
    pub args: [u32; 2],
}

impl fmt::Display for DebugFault {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (site, element) = (&self.site, self.element);
        match self.kind {
            FaultKind::Assert => write!(
                out,
                "GUST-R0003 assertion failed: `{}` at {}:{}:{}, element ({}, {}, {})",
                site.text, site.file, site.line, site.column, element[0], element[1], element[2]
            ),
            FaultKind::Index => write!(
                out,
                "GUST-R0001 index out of bounds: index {}, length {}, in `{}` at {}:{}:{}, element ({}, {}, {})",
                self.args[0],
                self.args[1],
                site.text,
                site.file,
                site.line,
                site.column,
                element[0],
                element[1],
                element[2]
            ),
            FaultKind::ZeroDivisor => write!(
                out,
                "GUST-R0002 zero divisor: `{}` at {}:{}:{}, element ({}, {}, {})",
                site.text, site.file, site.line, site.column, element[0], element[1], element[2]
            ),
        }
    }
}

/// A fault of the launch itself, not of a site or an element of the kernel (m15.indcheck, provisional, D344). It has no
/// site and no element, so it is kept apart from [`DebugFault`]: see [`DebugReport::launch_faults`]. Only a device
/// produces one; the CPU twin's list is always empty.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LaunchFault {
    /// An indirect launch whose arguments buffer held a workgroup count above the device's per-dimension limit
    /// (GUST-R0006). The launch is recorded and run as in release: the check only reports.
    IndirectCount {
        /// The three words (x, y, z) read from the arguments buffer when the launch was reached.
        words: [u32; 3],
        /// The limit they were checked against: the device's `max_compute_workgroups_per_dimension` as the device
        /// reports it, so a limit lowered with `with_limits` shows here.
        limit: u32,
    },
}

impl fmt::Display for LaunchFault {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IndirectCount { words, limit } => write!(
                out,
                "GUST-R0006 indirect workgroup count above the device limit: read ({}, {}, {}), limit {limit}, at the launch",
                words[0], words[1], words[2]
            ),
        }
    }
}

/// One recorded `gpu_log!` line: its site, the element that logged it and the argument words (provisional, D344).
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct DebugLogLine {
    /// The log site (its format string and where it is written).
    pub site: DebugLogSite,
    /// The dispatch-thread id (`x`, `y`, `z`) of the invocation that logged it.
    pub element: [u32; 3],
    /// The four argument words of the record, after the conversion of each hole; the words past the format's holes are 0.
    pub words: [u32; LOG_ARGUMENT_WORDS],
}

impl DebugLogLine {
    /// The line's text: the format with each hole replaced by its argument (`{u}` in decimal, `{i}` as an `i32`, `{f}` as an
    /// `f32`, `{x}` as `{:#x}`; a vector as `(a, b, ..)`).
    pub fn text(&self) -> String {
        let Ok(pieces) = parse_log_format(self.site.format) else {
            return self.site.format.to_owned();
        };
        let mut text = String::new();
        let mut next = 0;
        for piece in &pieces {
            match piece {
                LogPiece::Text(literal) => text.push_str(literal),
                LogPiece::Hole(hole) => {
                    let lanes = usize::from(hole.lanes);
                    let Some(words) = self.words.get(next..next + lanes) else {
                        text.push('?');
                        continue;
                    };
                    next += lanes;
                    let shown: Vec<String> = words
                        .iter()
                        .map(|word| show_word(hole.kind, *word))
                        .collect();
                    if lanes == 1 {
                        text.push_str(&shown[0]);
                    } else {
                        text.push('(');
                        text.push_str(&shown.join(", "));
                        text.push(')');
                    }
                }
            }
        }
        text
    }
}

/// One argument word as its hole's letter shows it.
fn show_word(kind: LogKind, word: u32) -> String {
    match kind {
        LogKind::Unsigned => word.to_string(),
        LogKind::Signed => (word as i32).to_string(),
        LogKind::Float => f32::from_bits(word).to_string(),
        LogKind::Hex => format!("{word:#x}"),
    }
}

impl fmt::Display for DebugLogLine {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (site, element) = (&self.site, self.element);
        write!(
            out,
            "{}:{}:{}: element ({}, {}, {}): {}",
            site.file,
            site.line,
            site.column,
            element[0],
            element[1],
            element[2],
            self.text()
        )
    }
}

/// What one debug dispatch reported (`#[non_exhaustive]` since the log lines: provisional, D344).
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct DebugReport {
    /// The kernel's `module::name`.
    pub kernel: String,
    /// The number of failed checks (asserts, index and divisor checks, and launch faults), including those past the
    /// buffer's capacity.
    pub attempts: u32,
    /// The recorded failures, ordered by site and element (the GPU records them in no fixed order).
    pub faults: Vec<DebugFault>,
    /// The recorded faults of the launch itself, which have no site and no element (m15.indcheck, provisional, D344):
    /// an indirect workgroup count above the device limit. Ordered by their words. They count in
    /// [`attempts`](Self::attempts) and share the fault capacity with [`faults`](Self::faults). The CPU twin never
    /// has one: this fault exists on a device only.
    pub launch_faults: Vec<LaunchFault>,
    /// The number of `gpu_log!` lines the kernel tried to record, including those past [`LOG_CAPACITY`]; 0 for a kernel
    /// without a log. The cursor stops counting at [`COUNTER_LIMIT`] (provisional, D344).
    pub log_attempts: u32,
    /// The recorded log lines of this dispatch: the first [`LOG_CAPACITY`] by arrival on the GPU (the first
    /// [`LOG_CAPACITY`] in element order on the CPU twin), sorted by element, then site, then argument words (never in GPU
    /// order). Provisional, D344.
    pub logs: Vec<DebugLogLine>,
}

impl DebugReport {
    /// True when no check failed: no assert, index or divisor, and no launch fault
    /// ([`launch_faults`](Self::launch_faults)). Log lines do not count: see [`has_logs`](Self::has_logs).
    pub fn is_clean(&self) -> bool {
        self.attempts == 0 && self.faults.is_empty() && self.launch_faults.is_empty()
    }

    /// True when the dispatch logged at least one line, recorded or dropped (provisional, D344).
    pub fn has_logs(&self) -> bool {
        self.log_attempts > 0 || !self.logs.is_empty()
    }
}

impl fmt::Display for DebugReport {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(out, "{}: ", self.kernel)?;
        if self.is_clean() {
            write!(out, "no fault recorded")?;
        } else {
            // "assertion failure(s)" only when every counted failure is provably an assert: none was dropped (the counter
            // equals the records kept) and every record is an assert. A dropped fault may be an index or divisor fault,
            // and a dropped record's kind is unknown, so a report with drops says "fault(s)" (D365).
            let word = if self.attempts as usize == self.faults.len()
                && self.launch_faults.is_empty()
                && self
                    .faults
                    .iter()
                    .all(|fault| fault.kind == FaultKind::Assert)
            {
                "assertion failure(s)"
            } else {
                "fault(s)"
            };
            // The cursor stops counting at `COUNTER_LIMIT`: past it the number is a floor, not a count.
            if self.attempts >= COUNTER_LIMIT {
                write!(out, "at least {COUNTER_LIMIT} {word}")?;
            } else {
                write!(out, "{} {word}", self.attempts)?;
            }
            for fault in &self.launch_faults {
                write!(out, "\n  {fault}")?;
            }
            for fault in &self.faults {
                write!(out, "\n  {fault}")?;
            }
            if let Some(dropped) =
                dropped(self.attempts, self.faults.len() + self.launch_faults.len())
            {
                write!(
                    out,
                    "\n  GUST-R0005 faults dropped: {dropped} (capacity {FAULT_CAPACITY})"
                )?;
            }
        }
        for line in &self.logs {
            write!(out, "\n  {line}")?;
        }
        if let Some(dropped) = dropped(self.log_attempts, self.logs.len()) {
            write!(
                out,
                "\n  GUST-R0004 log lines dropped: {dropped} (capacity {LOG_CAPACITY})"
            )?;
        }
        Ok(())
    }
}

/// The remainder text of a counter that went past the records kept: `N`, or `at least N` when the counter stopped at its
/// limit (then it is a floor); `None` when nothing was dropped.
fn dropped(attempts: u32, kept: usize) -> Option<String> {
    let remainder = u64::from(attempts)
        .checked_sub(kept as u64)
        .filter(|n| *n > 0)?;
    Some(if attempts >= COUNTER_LIMIT {
        format!("at least {remainder}")
    } else {
        remainder.to_string()
    })
}

/// The header words a host writes before the dispatch; the fault records start zeroed.
pub const fn header() -> [u32; HEADER_WORDS] {
    [VERSION, FAULT_CAPACITY, 0, 0, 0, 0, 0, 0]
}

/// The initial contents of the whole buffer.
pub fn initial_words() -> Vec<u32> {
    let mut words = vec![0u32; BUFFER_WORDS];
    words[..HEADER_WORDS].copy_from_slice(&header());
    words
}

/// The header words a host writes before the dispatch of a kernel with a `gpu_log!`: [`header`] with the log capacity in
/// word 2 (provisional, D344).
pub const fn header_with_logs() -> [u32; HEADER_WORDS] {
    [VERSION, FAULT_CAPACITY, LOG_CAPACITY, 0, 0, 0, 0, 0]
}

/// The initial contents of the whole buffer of a kernel with a `gpu_log!`: [`LOG_BUFFER_WORDS`] words, the header of
/// [`header_with_logs`] and zeros (provisional, D344).
pub fn initial_words_with_logs() -> Vec<u32> {
    let mut words = vec![0u32; LOG_BUFFER_WORDS];
    words[..HEADER_WORDS].copy_from_slice(&header_with_logs());
    words
}

/// Decodes the buffer a dispatch of `kernel` left behind, or says why it cannot be read. A kernel with a `gpu_log!` is
/// decoded with [`decode_with_logs`], which also knows its log sites.
pub fn decode(kernel: &str, info: &DebugInfo, words: &[u32]) -> Result<DebugReport, String> {
    decode_with_logs(kernel, info, &[], words)
}

/// [`decode`] for a kernel whose descriptor lists `log_sites` (`KernelDescriptor::debug_logs`): the buffer's log region,
/// when its header has one, is read too (provisional, D344). A log record naming a site not in `log_sites` is an error.
pub fn decode_with_logs(
    kernel: &str,
    info: &DebugInfo,
    log_sites: &[DebugLogSite],
    words: &[u32],
) -> Result<DebugReport, String> {
    if words.len() < HEADER_WORDS {
        return Err(format!(
            "the debug buffer of {kernel} has {} words, fewer than its {HEADER_WORDS}-word header",
            words.len()
        ));
    }
    if words[0] != VERSION {
        return Err(format!(
            "the debug buffer of {kernel} has layout version {}, this build reads version {VERSION}",
            words[0]
        ));
    }
    let capacity = words[1] as usize;
    let needed = capacity
        .checked_mul(FAULT_WORDS)
        .and_then(|records| records.checked_add(HEADER_WORDS))
        .ok_or_else(|| format!("the debug buffer of {kernel} claims capacity {capacity}"))?;
    if words.len() < needed {
        return Err(format!(
            "the debug buffer of {kernel} has {} words but its header claims {needed}",
            words.len()
        ));
    }
    let attempts = words[3];
    let recorded = (attempts as usize).min(capacity);
    let mut faults = Vec::with_capacity(recorded);
    let mut launch_faults = Vec::new();
    for slot in 0..recorded {
        let at = HEADER_WORDS + slot * FAULT_WORDS;
        let id = words[at];
        // A record of the launch itself (the host's check pass): the marker site with its own kind, and only that pair.
        if id == LAUNCH_FAULT_SITE {
            if words[at + 4] != KIND_INDIRECT_COUNT {
                return Err(format!(
                    "the debug buffer of {kernel} has a launch record of kind {}, which this build does not know",
                    words[at + 4]
                ));
            }
            launch_faults.push(LaunchFault::IndirectCount {
                words: [words[at + 1], words[at + 2], words[at + 3]],
                limit: words[at + 5],
            });
            continue;
        }
        let site = info
            .sites
            .iter()
            .find(|site| site.id == id)
            .copied()
            .ok_or_else(|| {
                format!("the debug buffer of {kernel} names site {id}, which it does not have")
            })?;
        let kind = FaultKind::from_word(words[at + 4]).ok_or_else(|| {
            format!(
                "the debug buffer of {kernel} has a record of kind {}, which this build does not know",
                words[at + 4]
            )
        })?;
        faults.push(DebugFault {
            site,
            element: [words[at + 1], words[at + 2], words[at + 3]],
            kind,
            args: [words[at + 5], words[at + 6]],
        });
    }
    faults.sort_by_key(|fault| (fault.site.id, fault.element));
    launch_faults.sort_by_key(|fault| match fault {
        LaunchFault::IndirectCount { words, limit } => (*words, *limit),
    });
    // The log region follows the fault records; word 2 says how many records it holds (0: none).
    let log_capacity = words[2] as usize;
    let log_attempts = words[4];
    // A kernel with log sites must have been given the log buffer, and a buffer with no log region cannot have counted a
    // log line: either way the host leased the wrong buffer or the GPU wrote where it should not, never a clean report.
    if log_capacity == 0 && !log_sites.is_empty() {
        return Err(format!(
            "the debug buffer of {kernel} has no log region but the kernel has {} log sites",
            log_sites.len()
        ));
    }
    if log_capacity == 0 && log_attempts > 0 {
        return Err(format!(
            "the debug buffer of {kernel} has no log region but its log cursor reads {log_attempts}"
        ));
    }
    let mut logs = Vec::new();
    if log_capacity > 0 {
        let log_start = needed;
        let log_end = log_capacity
            .checked_mul(LOG_WORDS)
            .and_then(|records| records.checked_add(log_start))
            .ok_or_else(|| {
                format!("the debug buffer of {kernel} claims log capacity {log_capacity}")
            })?;
        if words.len() < log_end {
            return Err(format!(
                "the debug buffer of {kernel} has {} words but its header claims {log_end}",
                words.len()
            ));
        }
        let kept = (log_attempts as usize).min(log_capacity);
        logs.reserve(kept);
        for slot in 0..kept {
            let at = log_start + slot * LOG_WORDS;
            let id = words[at];
            let site = log_sites
                .iter()
                .find(|site| site.id == id)
                .copied()
                .ok_or_else(|| {
                    format!(
                        "the debug buffer of {kernel} names log site {id}, which it does not have"
                    )
                })?;
            logs.push(DebugLogLine {
                site,
                element: [words[at + 1], words[at + 2], words[at + 3]],
                words: [words[at + 4], words[at + 5], words[at + 6], words[at + 7]],
            });
        }
        // Equal keys mean identical lines (the site follows from its id), so an unstable sort gives the same list.
        logs.sort_unstable_by_key(|line| (line.element, line.site.id, line.words));
    }
    Ok(DebugReport {
        kernel: kernel.to_owned(),
        attempts,
        faults,
        launch_faults,
        log_attempts,
        logs,
    })
}

/// `gpu_assert!(condition)`: a debug assertion inside a `#[gpu_module]` kernel.
///
/// On the GPU, built with `GUST_DEBUG=1`, a false condition records its site and the failing element in the debug
/// buffer and the invocation carries on; the host reads the record after the dispatch. Built without `GUST_DEBUG`
/// the macro emits nothing to the shader. On the host (the twin, and any code outside a kernel) it is `assert!`.
/// Inside a kernel the module validator accepts one expression only, with no message (GUST-E0760).
#[macro_export]
macro_rules! gpu_assert {
    ($($condition:tt)*) => {
        ::core::assert!($($condition)*)
    };
}

/// The most argument words one `gpu_log!` line carries (D240: "log records of 4 words"; provisional, D344).
pub const LOG_ARGUMENT_WORDS: usize = 4;

/// One `gpu_log!` site of a kernel: where the log is written and its format string (provisional, D344). The sites are a
/// table of their own, numbered from 0 in source order, apart from the [`DebugSite`]s of the asserts and the automatic
/// checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct DebugLogSite {
    /// The number the shader reports for this site (its index in `KernelDescriptor::debug_logs`).
    pub id: u32,
    /// The file that holds the log, as the module's origin records it.
    pub file: &'static str,
    /// The line of the log, counted from 1.
    pub line: u32,
    /// The column of the log, counted from 1.
    pub column: u32,
    /// The format string as written (the literal's value, braces and all).
    pub format: &'static str,
}

impl DebugLogSite {
    /// The constructor the `#[gpu_module]` macro calls (the struct is `#[non_exhaustive]`). Support surface, not covered
    /// by the stability promise.
    #[doc(hidden)]
    pub const fn __new(
        id: u32,
        file: &'static str,
        line: u32,
        column: u32,
        format: &'static str,
    ) -> Self {
        Self {
            id,
            file,
            line,
            column,
            format,
        }
    }
}

/// What a `{..}` hole of a `gpu_log!` format converts its argument to (provisional, D344). Support surface for the
/// host's reading of the log, not covered by the stability promise.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LogKind {
    /// `{u}`: an unsigned integer, shown in decimal.
    Unsigned,
    /// `{i}`: a signed integer, the word's bits read as `i32`.
    Signed,
    /// `{f}`: a float, the word's bits read as `f32`.
    Float,
    /// `{x}`: an unsigned integer shown as `{:#x}`.
    Hex,
}

/// One hole of a `gpu_log!` format: its conversion and its width in words (provisional, D344). Support surface.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct LogHole {
    /// What the argument is converted to.
    pub kind: LogKind,
    /// The number of words the hole takes: 1 for a scalar, 2 to 4 for a vector.
    pub lanes: u8,
}

/// A piece of a parsed `gpu_log!` format (provisional, D344). Support surface.
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LogPiece {
    /// Literal text, with `{{` and `}}` already folded to `{` and `}`.
    Text(String),
    /// A hole.
    Hole(LogHole),
}

/// Parses a `gpu_log!` format string: text with `{{` and `}}` for braces and holes `{u} {i} {f} {x}` (one word each) and
/// `{u2} {u3} {u4} {i2} {i4} {f2} {f3} {f4}` (that many words). There is no three-word signed vector type yet
/// (`gust::math` has no `IVec3`), so `{i3}` is refused. The `#[gpu_module]` macro keeps its own copy of this grammar (it
/// cannot call this crate); both are tested against one table of formats. Support surface.
#[doc(hidden)]
pub fn parse_log_format(format: &str) -> Result<Vec<LogPiece>, String> {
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

/// The number of argument words the holes of `pieces` take. Support surface.
#[doc(hidden)]
pub fn log_words(pieces: &[LogPiece]) -> usize {
    pieces
        .iter()
        .map(|piece| match piece {
            LogPiece::Hole(hole) => usize::from(hole.lanes),
            LogPiece::Text(_) => 0,
        })
        .sum()
}

/// One lane of a `gpu_log!` argument, as the twin reads it (support surface for the twin sink).
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LogLane {
    /// A `u32` lane.
    U(u32),
    /// An `i32` lane.
    I(i32),
    /// An `f32` lane.
    F(f32),
}

/// The values a `gpu_log!` argument may have: `u32`, `i32`, `f32` and the vectors of the `gust::math` types
/// (support surface, not covered by the stability promise).
#[doc(hidden)]
pub trait LogArg {
    /// The number of lanes: 1 for a scalar.
    fn lane_count(&self) -> usize;
    /// Lane `index`, which must be below [`lane_count`](Self::lane_count).
    fn lane(&self, index: usize) -> LogLane;
}

macro_rules! log_arg_scalar {
    ($ty:ty, $lane:ident) => {
        impl LogArg for $ty {
            fn lane_count(&self) -> usize {
                1
            }
            fn lane(&self, _index: usize) -> LogLane {
                LogLane::$lane(*self)
            }
        }
    };
}

macro_rules! log_arg_vector {
    ($ty:ty, $lane:ident; $($field:ident),+) => {
        impl LogArg for $ty {
            fn lane_count(&self) -> usize {
                [$(stringify!($field)),+].len()
            }
            fn lane(&self, index: usize) -> LogLane {
                [$(LogLane::$lane(self.$field)),+][index]
            }
        }
    };
}

/// A `bool` argument is the lane 0 or 1 (`{u}`).
impl LogArg for bool {
    fn lane_count(&self) -> usize {
        1
    }
    fn lane(&self, _index: usize) -> LogLane {
        LogLane::U(u32::from(*self))
    }
}

log_arg_scalar!(u32, U);
log_arg_scalar!(i32, I);
log_arg_scalar!(f32, F);
log_arg_vector!(crate::math::UVec2, U; x, y);
log_arg_vector!(crate::math::UVec3, U; x, y, z);
log_arg_vector!(crate::math::UVec4, U; x, y, z, w);
log_arg_vector!(crate::math::IVec2, I; x, y);
log_arg_vector!(crate::math::IVec4, I; x, y, z, w);
log_arg_vector!(crate::math::Vec2, F; x, y);
log_arg_vector!(crate::math::Vec3, F; x, y, z);
log_arg_vector!(crate::math::Vec4, F; x, y, z, w);

/// The types a `gpu_log!` hole of `N` words takes (support surface). The `#[gpu_module]` macro keeps a never-run call of
/// [`__log_lanes`] beside each log in the host twin, so a hole and an argument of different widths do not compile. It is
/// a trait bound, not a constant, so that `cargo check` sees the error too.
#[doc(hidden)]
pub trait LogLanes<const N: usize> {}

macro_rules! log_lanes {
    ($lanes:literal: $($ty:ty),+) => { $(impl LogLanes<$lanes> for $ty {})+ };
}

log_lanes!(1: u32, i32, f32, bool);
log_lanes!(2: crate::math::UVec2, crate::math::IVec2, crate::math::Vec2);
log_lanes!(3: crate::math::UVec3, crate::math::Vec3);
log_lanes!(4: crate::math::UVec4, crate::math::IVec4, crate::math::Vec4);

/// Never run: its call only asks the compiler whether `T` has `N` lanes (support surface).
#[doc(hidden)]
pub fn __log_lanes<const N: usize, T: LogLanes<N> + ?Sized>(_value: &T) {}

/// One recorded line of the twin's sink: the index of its site in the kernel's table, the element and the four words.
struct TwinRecord {
    site: usize,
    element: [u32; 3],
    words: [u32; LOG_ARGUMENT_WORDS],
}

/// The open log scope of one twin launch on this thread: the kernel's log table and the bounded sink (m14.g4log, 2d).
struct TwinFrame {
    sites: &'static [DebugLogSite],
    kernel: String,
    /// The first [`LOG_CAPACITY`] lines in element order (the twin is sequential).
    records: Vec<TwinRecord>,
    /// The lines tried, as the device's log cursor counts them: it stops at [`COUNTER_LIMIT`].
    attempts: u32,
}

thread_local! {
    /// The open scopes of this thread, innermost last. A twin kernel body runs on the thread that launched it, and a
    /// `gpu_log!` never runs on a worker thread (GUST-E0776 for the generated map kernel), so nothing is shared.
    static TWIN_FRAMES: std::cell::RefCell<Vec<TwinFrame>> = const { std::cell::RefCell::new(Vec::new()) };
    /// The element (dispatch-thread id) of the invocation the innermost scope is running.
    static TWIN_ELEMENT: std::cell::Cell<[u32; 3]> = const { std::cell::Cell::new([0; 3]) };
}

/// The log scope of one twin launch of a kernel with `gpu_log!` sites, built with `GUST_DEBUG=1` (provisional, D344): the
/// `#[gpu_module]` macro opens it with [`cpu::log_scope`](crate::cpu::log_scope) before the loop over the invocations, sets
/// the current element with [`at`](Self::at) at the start of each one, and drops it after the loop. Dropping closes the
/// scope and keeps its [`DebugReport`] on the device ([`CpuDevice::take_debug_reports`](crate::cpu::CpuDevice::take_debug_reports)),
/// also when the kernel body panicked, with the lines logged before the panic. Support surface, not covered by the
/// stability promise.
#[doc(hidden)]
pub struct TwinLogScope {
    device: u32,
    /// The number of scopes open on this thread before this one.
    depth: usize,
    /// The element of the scope this one was opened inside (or 0): restored on drop, so an outer scope's lines go on
    /// belonging to its own invocation.
    outer_element: [u32; 3],
    /// The frame lives in this thread's storage: the guard stays on its thread (`!Send`, `!Sync`).
    thread: std::marker::PhantomData<*const ()>,
}

/// The number of scopes open in the whole process. `__twin_log` reads it before touching its thread's storage, so a
/// `gpu_log!` that runs with no scope open anywhere (the switch unset, host code) costs one relaxed load.
static OPEN_SCOPES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

impl TwinLogScope {
    /// Opens the scope of a launch of `kernel` whose twin runs the body with the log sites `sites` (the portable body's,
    /// which is not necessarily the body the build selected for the GPU).
    pub(crate) fn open(
        device: u32,
        kernel: &crate::KernelDescriptor,
        sites: &'static [DebugLogSite],
    ) -> Self {
        let frame = TwinFrame {
            sites,
            kernel: kernel.qualified_name().to_string(),
            records: Vec::new(),
            attempts: 0,
        };
        let depth = TWIN_FRAMES.with(|frames| {
            let mut frames = frames.borrow_mut();
            frames.push(frame);
            frames.len() - 1
        });
        OPEN_SCOPES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self {
            device,
            depth,
            outer_element: TWIN_ELEMENT.with(std::cell::Cell::get),
            thread: std::marker::PhantomData,
        }
    }

    /// Sets the element the next `gpu_log!` lines belong to: the dispatch-thread id of the invocation about to run.
    #[inline]
    pub fn at(&self, id: crate::UVec3) {
        TWIN_ELEMENT.with(|element| element.set([id.x, id.y, id.z]));
    }
}

impl Drop for TwinLogScope {
    fn drop(&mut self) {
        // A scope opened after this one and never closed (leaked) goes with it; the thread's storage may already be gone
        // at thread exit, and then there is nothing to report.
        OPEN_SCOPES.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        let _ = TWIN_ELEMENT.try_with(|element| element.set(self.outer_element));
        let frame = TWIN_FRAMES
            .try_with(|frames| {
                let mut frames = frames.borrow_mut();
                if frames.len() <= self.depth {
                    return None;
                }
                frames.truncate(self.depth + 1);
                frames.pop()
            })
            .ok()
            .flatten();
        let Some(frame) = frame else { return };
        let mut logs: Vec<DebugLogLine> = frame
            .records
            .iter()
            .map(|record| DebugLogLine {
                site: frame.sites[record.site],
                element: record.element,
                words: record.words,
            })
            .collect();
        // The device's order: element, then site, then values.
        logs.sort_unstable_by_key(|line| (line.element, line.site.id, line.words));
        crate::cpu::keep_report(
            self.device,
            DebugReport {
                kernel: frame.kernel,
                attempts: 0,
                faults: Vec::new(),
                launch_faults: Vec::new(),
                log_attempts: frame.attempts,
                logs,
            },
        );
    }
}

/// One lane as the device's conversion of a hole turns it into a word: `{u}` and `{x}` are `uint(e)`, `{i}` is
/// `asuint(int(e))` and `{f}` is `asuint(float(e))`. A float that does not fit the integer is a D39 edge case.
fn lane_word(kind: LogKind, lane: LogLane) -> u32 {
    match (kind, lane) {
        (LogKind::Unsigned | LogKind::Hex | LogKind::Signed, LogLane::U(value)) => value,
        (LogKind::Unsigned | LogKind::Hex | LogKind::Signed, LogLane::I(value)) => value as u32,
        (LogKind::Unsigned | LogKind::Hex, LogLane::F(value)) => value as u32,
        (LogKind::Signed, LogLane::F(value)) => (value as i32) as u32,
        (LogKind::Float, LogLane::U(value)) => (value as f32).to_bits(),
        (LogKind::Float, LogLane::I(value)) => (value as f32).to_bits(),
        (LogKind::Float, LogLane::F(value)) => value.to_bits(),
    }
}

/// The twin's record of one line: the argument words after the conversion of each hole, 0 past the format's holes.
fn twin_words(
    format: &str,
    arguments: &[&dyn LogArg],
) -> Result<[u32; LOG_ARGUMENT_WORDS], String> {
    let pieces = parse_log_format(format)?;
    let mut words = [0u32; LOG_ARGUMENT_WORDS];
    let mut next = 0;
    let mut argument = arguments.iter();
    for piece in &pieces {
        let LogPiece::Hole(hole) = piece else {
            continue;
        };
        let value = argument
            .next()
            .ok_or_else(|| format!("the format `{format}` has more holes than arguments"))?;
        for lane in 0..usize::from(hole.lanes) {
            if lane >= value.lane_count() || next >= LOG_ARGUMENT_WORDS {
                return Err(format!(
                    "the format `{format}` takes more words than its arguments give"
                ));
            }
            words[next] = lane_word(hole.kind, value.lane(lane));
            next += 1;
        }
    }
    Ok(words)
}

/// The sink of a `gpu_log!` on the host: the macro's expansion calls it with the site and the arguments (by reference,
/// each evaluated once, as `assert!` evaluates its condition). With a [`TwinLogScope`] open on this thread (the twin of a
/// kernel with a `gpu_log!`, built with `GUST_DEBUG=1`) it records the line in the scope's bounded sink: the site is the
/// one of the kernel's table at this `line` and `column` (the `file` is the user's file, the table's is the recorded
/// one, so it is not compared), the element is the one [`TwinLogScope::at`] set, and the words are converted by the
/// hole letters as the device converts them. With no scope open (host code, the switch unset) it does nothing, as
/// `assert!` outside a kernel does nothing special. Support surface, not covered by the stability promise.
///
/// With no scope open anywhere in the process it costs one relaxed load of a counter and nothing else (it is still a call:
/// the arguments are evaluated, see `docs/SEMANTICS.md` section 20).
///
/// # Panics
///
/// With a scope open, when `line` and `column` are no site of the table the scope was given. The table is the log sites of
/// the body the twin runs (the portable body), built from the same source positions as the `line!()` and `column!()` the
/// macro passes, so a validated kernel does not reach this: the panic guards a state that should be unreachable, and a
/// line is never skipped silently.
#[doc(hidden)]
pub fn __twin_log(
    file: &'static str,
    line: u32,
    column: u32,
    _format: &str,
    arguments: &[&dyn LogArg],
) {
    if OPEN_SCOPES.load(std::sync::atomic::Ordering::Relaxed) == 0 {
        return;
    }
    let failure = TWIN_FRAMES.with(|frames| {
        let mut frames = frames.borrow_mut();
        let frame = frames.last_mut()?;
        let Some(site) = frame
            .sites
            .iter()
            .position(|site| site.line == line && site.column == column)
        else {
            return Some(format!(
                "`gpu_log!` at {file}:{line}:{column} is not one of the {} log sites of the body the twin of {} runs: the twin \
                 finds a site by its line and column, and this one is in no table",
                frame.sites.len(),
                frame.kernel
            ));
        };
        // The device's cursor: it stops at the limit, and counts every line below it, kept or not.
        if frame.attempts >= COUNTER_LIMIT {
            return None;
        }
        frame.attempts += 1;
        if frame.records.len() >= LOG_CAPACITY as usize {
            return None;
        }
        match twin_words(frame.sites[site].format, arguments) {
            Ok(words) => {
                frame.records.push(TwinRecord {
                    site,
                    element: TWIN_ELEMENT.with(std::cell::Cell::get),
                    words,
                });
                None
            }
            Err(message) => Some(format!(
                "`gpu_log!` at {file}:{line}:{column} in {}: {message}",
                frame.kernel
            )),
        }
    });
    if let Some(message) = failure {
        panic!("{message}");
    }
}

/// `gpu_log!("cell {u} at {f2}", cell, position)`: a bounded `printf`-style log line from inside a `#[gpu_module]` kernel
/// (provisional, D344).
///
/// The format is one string literal with the holes `{u} {i} {f} {x}` (one word each) and `{u2} {u3} {u4} {i2} {i4} {f2}
/// {f3} {f4}` (a vector, that many words), `{{` and `}}` for braces, and at most four argument words in all. On the GPU,
/// built with `GUST_DEBUG=1`, the line is recorded with the element that logged it and the host reads it after the
/// dispatch; built without `GUST_DEBUG` the macro emits nothing to the shader. On the host it calls a sink: with
/// `GUST_DEBUG=1` the CPU twin of a kernel with a `gpu_log!` records the lines in a bounded sink that
/// [`CpuDevice::take_debug_reports`](crate::cpu::CpuDevice::take_debug_reports) reads; anywhere else (the switch unset,
/// host code) the sink does nothing. A malformed format is GUST-E0775 and a `gpu_log!` outside a kernel body is GUST-E0776.
#[macro_export]
macro_rules! gpu_log {
    ($format:literal $(, $argument:expr)* $(,)?) => {
        $crate::debug::__twin_log(
            ::core::file!(),
            ::core::line!(),
            ::core::column!(),
            $format,
            &[$(&$argument as &dyn $crate::debug::LogArg),*],
        )
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    const SITES: &[DebugSite] = &[
        DebugSite {
            id: 0,
            file: "src/k.rs",
            line: 7,
            column: 9,
            text: "x < 2",
        },
        DebugSite {
            id: 1,
            file: "src/k.rs",
            line: 8,
            column: 9,
            text: "y > 0",
        },
    ];
    const INFO: DebugInfo = DebugInfo {
        binding: 1,
        sites: SITES,
    };

    #[test]
    fn a_fresh_buffer_decodes_clean() {
        let report = decode("m::k", &INFO, &initial_words()).unwrap();
        assert!(report.is_clean());
        assert_eq!(report.to_string(), "m::k: no fault recorded");
    }

    #[test]
    fn one_fault_names_its_site_and_element() {
        let mut words = initial_words();
        words[3] = 1;
        words[8..12].copy_from_slice(&[1, 5, 6, 7]);
        let report = decode("m::k", &INFO, &words).unwrap();
        assert_eq!(report.attempts, 1);
        assert_eq!(report.faults[0].site.line, 8);
        assert_eq!(report.faults[0].element, [5, 6, 7]);
        assert_eq!(
            report.faults[0].to_string(),
            "GUST-R0003 assertion failed: `y > 0` at src/k.rs:8:9, element (5, 6, 7)"
        );
    }

    #[test]
    fn faults_are_ordered_and_overflow_is_counted() {
        let mut words = initial_words();
        words[3] = 20;
        for slot in 0..FAULT_CAPACITY as usize {
            let at = HEADER_WORDS + slot * FAULT_WORDS;
            words[at] = 0;
            words[at + 1] = 100 - slot as u32;
        }
        let report = decode("m::k", &INFO, &words).unwrap();
        assert_eq!(report.attempts, 20);
        assert_eq!(report.faults.len(), 16);
        assert_eq!(report.faults[0].element[0], 85);
        assert!(
            report
                .to_string()
                .contains("GUST-R0005 faults dropped: 4 (capacity 16)")
        );
    }

    #[test]
    fn a_fault_counter_at_its_limit_says_at_least_in_the_dropped_line() {
        let mut words = initial_words();
        words[3] = COUNTER_LIMIT;
        let text = decode("m::k", &INFO, &words).unwrap().to_string();
        assert!(
            text.contains(&format!(
                "GUST-R0005 faults dropped: at least {} (capacity 16)",
                u64::from(COUNTER_LIMIT) - u64::from(FAULT_CAPACITY)
            )),
            "{text}"
        );
    }

    /// A record the host's check pass writes (m15.indcheck): the marker site, the three words, kind 3 and the limit.
    fn launch_record(words: &mut [u32], slot: usize, count: [u32; 3], limit: u32) {
        let at = HEADER_WORDS + slot * FAULT_WORDS;
        words[at..at + 7].copy_from_slice(&[
            LAUNCH_FAULT_SITE,
            count[0],
            count[1],
            count[2],
            KIND_INDIRECT_COUNT,
            limit,
            0,
        ]);
    }

    #[test]
    fn a_launch_record_decodes_into_launch_faults_with_its_words_and_limit() {
        let mut words = initial_words();
        words[3] = 1;
        launch_record(&mut words, 0, [65536, 1, 7], 65535);
        let report = decode("m::k", &INFO, &words).unwrap();
        assert_eq!(report.attempts, 1);
        assert!(report.faults.is_empty() && !report.is_clean());
        assert_eq!(
            report.launch_faults,
            [LaunchFault::IndirectCount {
                words: [65536, 1, 7],
                limit: 65535
            }]
        );
    }

    #[test]
    fn a_launch_fault_prints_its_line_and_the_headline_says_faults() {
        let mut words = initial_words();
        words[3] = 2;
        launch_record(&mut words, 0, [9, 2, 3], 4);
        words[HEADER_WORDS + FAULT_WORDS..HEADER_WORDS + FAULT_WORDS + 4]
            .copy_from_slice(&[1, 5, 6, 7]);
        let text = decode("m::k", &INFO, &words).unwrap().to_string();
        assert_eq!(
            text,
            "m::k: 2 fault(s)\n  GUST-R0006 indirect workgroup count above the device limit: read (9, 2, 3), limit 4, at the launch\n  GUST-R0003 assertion failed: `y > 0` at src/k.rs:8:9, element (5, 6, 7)"
        );
    }

    #[test]
    fn launch_faults_share_the_capacity_and_the_dropped_count() {
        let mut words = initial_words();
        // Sixteen records kept (one of them a launch fault) and four attempts past the capacity.
        words[3] = 20;
        launch_record(&mut words, 0, [70000, 1, 1], 65535);
        let report = decode("m::k", &INFO, &words).unwrap();
        assert_eq!(report.faults.len() + report.launch_faults.len(), 16);
        assert_eq!(report.launch_faults.len(), 1);
        assert!(
            report
                .to_string()
                .contains("GUST-R0005 faults dropped: 4 (capacity 16)"),
            "{report}"
        );
    }

    #[test]
    fn a_launch_record_needs_its_marker_and_its_kind_together() {
        // Kind 3 at a real site is not a kernel's record: an error, as any kind this build does not know.
        let mut words = initial_words();
        words[3] = 1;
        words[8..13].copy_from_slice(&[1, 5, 6, 7, KIND_INDIRECT_COUNT]);
        assert!(decode("m::k", &INFO, &words).is_err());
        // The marker with another kind is an error too.
        let mut words = initial_words();
        words[3] = 1;
        launch_record(&mut words, 0, [1, 1, 1], 1);
        words[12] = 0;
        let error = decode("m::k", &INFO, &words).unwrap_err();
        assert!(error.contains("launch record of kind 0"), "{error}");
    }

    #[test]
    fn the_plain_buffer_is_what_it_was_before_logs_existed() {
        // Kill rule 1 of m14.g4log: a debug kernel without a log keeps its lease size and its header, word for word.
        assert_eq!(BUFFER_WORDS, 136);
        assert_eq!(initial_words().len(), 136);
        assert_eq!(header(), [1, 16, 0, 0, 0, 0, 0, 0]);
        assert_eq!(initial_words()[..HEADER_WORDS], header());
        assert!(
            initial_words()[HEADER_WORDS..]
                .iter()
                .all(|word| *word == 0)
        );
        // A plain buffer decodes with no log region, whatever decoder is used.
        let report = decode("m::k", &INFO, &initial_words()).unwrap();
        assert!(!report.has_logs() && report.logs.is_empty() && report.log_attempts == 0);
    }

    const LOG_SITES: &[DebugLogSite] = &[
        DebugLogSite::__new(0, "src/k.rs", 10, 5, "u {u} i {i} f {f} x {x}"),
        DebugLogSite::__new(1, "src/k.rs", 11, 5, "p {f2} q {u2}"),
        DebugLogSite::__new(2, "src/k.rs", 12, 5, "plain {{}}"),
    ];

    /// The initial log buffer with `records` written (site, element, four words each) and the cursor at `attempts`.
    fn log_buffer(attempts: u32, records: &[[u32; 8]]) -> Vec<u32> {
        let mut words = initial_words_with_logs();
        words[4] = attempts;
        let start = HEADER_WORDS + FAULT_CAPACITY as usize * FAULT_WORDS;
        for (slot, record) in records.iter().enumerate() {
            let at = start + slot * LOG_WORDS;
            words[at..at + LOG_WORDS].copy_from_slice(record);
        }
        words
    }

    #[test]
    fn the_log_buffer_has_its_own_size_and_header() {
        assert_eq!(LOG_BUFFER_WORDS, 8 + 16 * 8 + 4096 * 8);
        assert_eq!(LOG_BUFFER_WORDS, 32_904);
        assert_eq!(initial_words_with_logs().len(), LOG_BUFFER_WORDS);
        assert_eq!(header_with_logs(), [1, 16, 4096, 0, 0, 0, 0, 0]);
        assert_eq!(
            initial_words_with_logs()[..HEADER_WORDS],
            header_with_logs()
        );
        assert_eq!(LOG_WORDS, 8);
        // The two headers differ only in word 2.
        let (plain, logs) = (header(), header_with_logs());
        for word in 0..HEADER_WORDS {
            assert_eq!(plain[word] == logs[word], word != 2, "word {word}");
        }
        let report =
            decode_with_logs("m::k", &INFO, LOG_SITES, &initial_words_with_logs()).unwrap();
        assert!(report.is_clean() && !report.has_logs());
        assert_eq!(report.to_string(), "m::k: no fault recorded");
    }

    #[test]
    fn log_lines_print_each_letter_and_a_vector() {
        let one = log_buffer(1, &[[0, 3, 0, 0, 7, (-3i32) as u32, 1.5f32.to_bits(), 255]]);
        let report = decode_with_logs("m::k", &INFO, LOG_SITES, &one).unwrap();
        assert_eq!(report.log_attempts, 1);
        assert_eq!(report.logs[0].text(), "u 7 i -3 f 1.5 x 0xff");
        assert_eq!(
            report.logs[0].to_string(),
            "src/k.rs:10:5: element (3, 0, 0): u 7 i -3 f 1.5 x 0xff"
        );
        assert!(report.is_clean() && report.has_logs());
        assert_eq!(
            report.to_string(),
            "m::k: no fault recorded\n  src/k.rs:10:5: element (3, 0, 0): u 7 i -3 f 1.5 x 0xff"
        );
        let vectors = log_buffer(
            2,
            &[
                [1, 0, 1, 0, 1.5f32.to_bits(), (-2.0f32).to_bits(), 4, 5],
                [2, 0, 0, 0, 0, 0, 0, 0],
            ],
        );
        let report = decode_with_logs("m::k", &INFO, LOG_SITES, &vectors).unwrap();
        // Sorted by element: (0,0,0) before (0,1,0).
        assert_eq!(report.logs[0].text(), "plain {}");
        assert_eq!(report.logs[1].text(), "p (1.5, -2) q (4, 5)");
    }

    #[test]
    fn log_lines_are_sorted_by_element_then_site_then_values() {
        let records = [
            [1, 2, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 9, 0, 0, 0],
            [0, 1, 0, 0, 3, 0, 0, 0],
            [2, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 5, 0, 0, 0, 0, 0],
            [0, 0, 0, 7, 0, 0, 0, 0],
        ];
        let report = decode_with_logs("m::k", &INFO, LOG_SITES, &log_buffer(6, &records)).unwrap();
        let order: Vec<([u32; 3], u32, u32)> = report
            .logs
            .iter()
            .map(|line| (line.element, line.site.id, line.words[0]))
            .collect();
        assert_eq!(
            order,
            [
                ([0, 0, 7], 0, 0),
                ([0, 5, 0], 0, 0),
                ([1, 0, 0], 0, 3),
                ([1, 0, 0], 0, 9),
                ([1, 0, 0], 2, 0),
                ([2, 0, 0], 1, 0),
            ]
        );
    }

    #[test]
    fn log_lines_past_the_capacity_are_counted_and_named_in_r0004() {
        // The cursor counted 5000 attempts; the buffer holds the first 4096 records.
        let mut words = log_buffer(5000, &[]);
        let start = HEADER_WORDS + FAULT_CAPACITY as usize * FAULT_WORDS;
        for slot in 0..LOG_CAPACITY as usize {
            words[start + slot * LOG_WORDS + 4] = slot as u32;
        }
        let report = decode_with_logs("m::k", &INFO, LOG_SITES, &words).unwrap();
        assert_eq!(report.logs.len(), 4096);
        assert_eq!(report.log_attempts, 5000);
        let text = report.to_string();
        assert!(
            text.ends_with("\n  GUST-R0004 log lines dropped: 904 (capacity 4096)"),
            "{}",
            &text[text.len() - 80..]
        );
        // At the limit of the counter the number is a floor.
        let limit = log_buffer(COUNTER_LIMIT, &[]);
        let text = decode_with_logs("m::k", &INFO, LOG_SITES, &limit)
            .unwrap()
            .to_string();
        assert!(
            text.ends_with("GUST-R0004 log lines dropped: at least 2147479552 (capacity 4096)"),
            "{}",
            &text[text.len() - 80..]
        );
        // Exactly the capacity drops nothing.
        let full = decode_with_logs("m::k", &INFO, LOG_SITES, &log_buffer(4096, &[])).unwrap();
        assert!(!full.to_string().contains("R0004"));
    }

    #[test]
    fn faults_and_logs_print_in_that_order_and_each_remainder_names_its_own_code() {
        let mut words = log_buffer(2, &[[0, 4, 0, 0, 1, 0, 0, 0], [0, 5, 0, 0, 2, 0, 0, 0]]);
        words[3] = 20;
        let report = decode_with_logs("m::k", &INFO, LOG_SITES, &words).unwrap();
        let text = report.to_string();
        let lines: Vec<&str> = text.lines().collect();
        assert!(lines[0].starts_with("m::k: 20 fault(s)"), "{text}");
        let fault_end = lines
            .iter()
            .position(|line| line.contains("R0005"))
            .expect("the fault remainder");
        assert!(lines[fault_end].contains("GUST-R0005 faults dropped: 4 (capacity 16)"));
        assert!(
            lines[fault_end + 1].contains("element (4, 0, 0): u 1"),
            "{text}"
        );
        assert!(!text.contains("R0004"), "two lines in 4096 drop nothing");
        assert!(!report.is_clean() && report.has_logs());
    }

    #[test]
    fn a_bad_log_buffer_is_an_error_not_a_panic() {
        // A record naming a log site the kernel does not have.
        let words = log_buffer(1, &[[9, 0, 0, 0, 0, 0, 0, 0]]);
        let error = decode_with_logs("m::k", &INFO, LOG_SITES, &words).unwrap_err();
        assert!(error.contains("log site 9"), "{error}");
        // Without a table the same buffer names no site it knows.
        assert!(decode("m::k", &INFO, &log_buffer(1, &[[0; 8]])).is_err());
        // A header that claims more log records than the buffer holds.
        let short = &initial_words_with_logs()[..BUFFER_WORDS + 8];
        let error = decode_with_logs("m::k", &INFO, LOG_SITES, short).unwrap_err();
        assert!(error.contains("header claims"), "{error}");
        let mut absurd = initial_words_with_logs();
        absurd[2] = u32::MAX;
        assert!(decode_with_logs("m::k", &INFO, LOG_SITES, &absurd).is_err());
        // A kernel with log sites decoded from a buffer that has no log region (the plain buffer was leased by mistake).
        let error = decode_with_logs("m::k", &INFO, LOG_SITES, &initial_words()).unwrap_err();
        assert!(
            error.contains("no log region but the kernel has 3 log sites"),
            "{error}"
        );
        // A buffer with no log region whose log cursor counted anyway.
        let mut counted = initial_words();
        counted[4] = 2;
        let error = decode("m::k", &INFO, &counted).unwrap_err();
        assert!(
            error.contains("no log region but its log cursor reads 2"),
            "{error}"
        );
    }

    #[test]
    fn a_counter_at_its_limit_reads_as_a_floor() {
        let mut words = initial_words();
        words[3] = COUNTER_LIMIT;
        let report = decode("m::k", &INFO, &words).unwrap();
        assert_eq!(report.attempts, COUNTER_LIMIT);
        assert!(report.to_string().contains("at least 2147483648 fault(s)"));
    }

    #[test]
    fn the_headline_says_assertion_failures_only_when_every_failure_is_provably_an_assert() {
        // Full buffer of assert records, `attempts` counted.
        let asserts = |attempts: u32, recorded: usize| {
            let mut words = initial_words();
            words[3] = attempts;
            for slot in 0..recorded {
                words[HEADER_WORDS + slot * FAULT_WORDS + 1] = slot as u32;
            }
            decode("m::k", &INFO, &words).unwrap().to_string()
        };
        // No drop, all asserts: the old wording, singular count or many.
        assert!(asserts(1, 1).starts_with("m::k: 1 assertion failure(s)"));
        assert!(asserts(16, 16).starts_with("m::k: 16 assertion failure(s)"));
        // Dropped faults of unknown kind: a record that was not kept may be an index or divisor fault.
        let text = asserts(80, 16);
        assert!(text.starts_with("m::k: 80 fault(s)"), "{text}");
        assert!(!text.contains("assertion failure(s)"), "{text}");
        assert!(text.contains("GUST-R0005 faults dropped: 64 (capacity 16)"));
        // The logs::mixed shape: 16 recorded asserts, 40 more attempts (index faults) dropped.
        assert!(asserts(56, 16).starts_with("m::k: 56 fault(s)"));
        // A recorded index fault with no drop was already "fault(s)".
        let mut mixed = initial_words();
        mixed[3] = 2;
        mixed[8..16].copy_from_slice(&[0, 1, 0, 0, 0, 0, 0, 0]);
        mixed[16..24].copy_from_slice(&[1, 2, 0, 0, 1, 9, 4, 0]);
        let text = decode("m::k", &INFO, &mixed).unwrap().to_string();
        assert!(text.starts_with("m::k: 2 fault(s)"), "{text}");
        // Log lines never change the headline.
        let mut with_logs = initial_words_with_logs();
        with_logs[3] = 1;
        with_logs[4] = 3;
        let text = decode_with_logs("m::k", &INFO, LOG_SITES, &with_logs)
            .unwrap()
            .to_string();
        assert!(text.starts_with("m::k: 1 assertion failure(s)"), "{text}");
    }

    #[test]
    fn a_bad_buffer_is_an_error_not_a_panic() {
        assert!(decode("m::k", &INFO, &[1, 2]).is_err());
        let mut words = initial_words();
        words[0] = 9;
        assert!(
            decode("m::k", &INFO, &words)
                .unwrap_err()
                .contains("version 9")
        );
        let mut words = initial_words();
        words[3] = 1;
        words[8] = 77;
        assert!(
            decode("m::k", &INFO, &words)
                .unwrap_err()
                .contains("site 77")
        );
        let mut words = initial_words();
        words[1] = u32::MAX;
        assert!(decode("m::k", &INFO, &words).is_err());
    }

    #[test]
    fn index_and_divisor_records_decode_and_print_their_codes() {
        let mut words = initial_words();
        words[3] = 2;
        words[8..16].copy_from_slice(&[0, 4, 5, 6, 1, 4096, 4096, 0]);
        words[16..24].copy_from_slice(&[1, 7, 0, 0, 2, 0, 0, 0]);
        let report = decode("m::k", &INFO, &words).unwrap();
        assert_eq!(report.faults[0].kind, FaultKind::Index);
        assert_eq!(report.faults[0].args[..2], [4096, 4096]);
        assert_eq!(report.faults[1].kind, FaultKind::ZeroDivisor);
        assert_eq!(
            report.faults[0].to_string(),
            "GUST-R0001 index out of bounds: index 4096, length 4096, in `x < 2` at src/k.rs:7:9, element (4, 5, 6)"
        );
        assert_eq!(
            report.faults[1].to_string(),
            "GUST-R0002 zero divisor: `y > 0` at src/k.rs:8:9, element (7, 0, 0)"
        );
        // Any fault that is not an assert makes the headline "fault(s)"; an assert-only report keeps its words.
        assert!(report.to_string().starts_with("m::k: 2 fault(s)"));
        let mut asserts = initial_words();
        asserts[3] = 1;
        asserts[8..12].copy_from_slice(&[0, 1, 1, 1]);
        assert!(
            decode("m::k", &INFO, &asserts)
                .unwrap()
                .to_string()
                .starts_with("m::k: 1 assertion failure(s)")
        );
        // A kind this build does not know is an error, not a guess.
        let mut unknown = initial_words();
        unknown[3] = 1;
        unknown[12] = 9;
        assert!(
            decode("m::k", &INFO, &unknown)
                .unwrap_err()
                .contains("kind 9")
        );
    }

    // The host twin of an asserting kernel (m14.g3a2). The Unit suite builds this with `GUST_DEBUG` unset, the build in
    // which the GPU emits nothing for an assert, and the twin is `assert!` in that build and in the debug build alike
    // (SEMANTICS section 20), so no switch is needed here.
    #[gust::gpu_module]
    mod asserting {
        /// Copies `input + 1` to `out`, asserting each input is below 100.
        #[kernel(workgroup_size(1, 1, 1))]
        pub fn below_hundred(
            id: SV_DispatchThreadID,
            input: StructuredBuffer<uint>,
            mut out: RWStructuredBuffer<uint>,
        ) {
            let i = id.x;
            gpu_assert!(input[i] < 100u32);
            out[i] = input[i] + 1u32;
        }

        /// The same copy without the assert.
        #[kernel(workgroup_size(1, 1, 1))]
        pub fn plain(
            id: SV_DispatchThreadID,
            input: StructuredBuffer<uint>,
            mut out: RWStructuredBuffer<uint>,
        ) {
            let i = id.x;
            out[i] = input[i] + 1u32;
        }
    }

    #[test]
    fn the_twin_of_an_asserting_kernel_is_assert_and_otherwise_the_kernel_without_it() {
        use crate::cpu::CpuDevice;
        let cpu = CpuDevice::new();
        let passing: Vec<u32> = (0..16).collect();
        let run = |values: &[u32], with_assert: bool| {
            let input = cpu.buffer(values);
            let out = cpu.buffer(&vec![0u32; values.len()]);
            let count = values.len() as u32;
            if with_assert {
                asserting::below_hundred::dispatch(&cpu, count, &input, &out).unwrap();
            } else {
                asserting::plain::dispatch(&cpu, count, &input, &out).unwrap();
            }
            out.read()
        };
        // Passing input: what the kernel writes without the assert, which is the expected copy.
        let expected: Vec<u32> = passing.iter().map(|value| value + 1).collect();
        assert_eq!(run(&passing, true), expected);
        assert_eq!(run(&passing, true), run(&passing, false));
        // A failing element panics the twin like `assert!`, and the text names the condition.
        let mut failing = passing.clone();
        failing[5] = 100;
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&failing, true)))
            .expect_err("the twin of a failing assert panics");
        let text = panic
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| panic.downcast_ref::<&str>().copied())
            .unwrap_or("");
        assert!(text.contains("assertion failed"), "{text}");
        assert!(text.contains("100u32"), "{text}");
        // The same input without the assert is no panic.
        assert_eq!(run(&failing, false)[5], 101);
    }

    // The log format grammar (m14.g4log, provisional, D344). The macro crate keeps its own copy of the parser and asserts
    // this same table (`LOG_FORMAT_TABLE` in `gust-macros/src/slang/debug.rs`): change neither alone.
    // `Some(summary)` is the parse (`T(text)` and `H(hole)`), `None` is a refused format.
    const LOG_FORMAT_TABLE: &[(&str, Option<&str>)] = &[
        ("", Some("")),
        ("plain", Some("T(plain)")),
        ("cell {u} at {f2}", Some("T(cell ),H(u),T( at ),H(f2)")),
        ("{{}}", Some("T({})")),
        ("a{{b}}c{x}", Some("T(a{b}c),H(x)")),
        ("{u}{i}{f}{x}", Some("H(u),H(i),H(f),H(x)")),
        ("{u2}{u3}{u4}", Some("H(u2),H(u3),H(u4)")),
        ("{i2}{i4}", Some("H(i2),H(i4)")),
        ("{f2}{f3}{f4}", Some("H(f2),H(f3),H(f4)")),
        ("caf\u{e9} {u}", Some("T(caf\u{e9} ),H(u)")),
        ("{}", None),
        ("{0}", None),
        ("{name}", None),
        ("{u:x}", None),
        ("{q}", None),
        ("{x2}", None),
        ("{i3}", None),
        ("{u1}", None),
        ("{f5}", None),
        ("{U}", None),
        ("{ u}", None),
        ("{", None),
        ("}", None),
        ("{u", None),
        ("{{{", None),
        ("a}b", None),
    ];

    /// The summary of a parse, as the table spells it.
    fn summary(pieces: &[LogPiece]) -> String {
        pieces
            .iter()
            .map(|piece| match piece {
                LogPiece::Text(text) => format!("T({text})"),
                LogPiece::Hole(hole) => {
                    let letter = match hole.kind {
                        LogKind::Unsigned => "u",
                        LogKind::Signed => "i",
                        LogKind::Float => "f",
                        LogKind::Hex => "x",
                    };
                    if hole.lanes == 1 {
                        format!("H({letter})")
                    } else {
                        format!("H({letter}{})", hole.lanes)
                    }
                }
            })
            .collect::<Vec<_>>()
            .join(",")
    }

    #[test]
    fn the_log_format_table_parses_as_written() {
        for (format, wanted) in LOG_FORMAT_TABLE {
            let parsed = parse_log_format(format);
            match wanted {
                Some(wanted) => assert_eq!(
                    summary(&parsed.unwrap_or_else(|error| panic!("{format:?}: {error}"))),
                    *wanted,
                    "{format:?}"
                ),
                None => assert!(parsed.is_err(), "{format:?} was accepted"),
            }
        }
    }

    #[test]
    fn a_bool_argument_is_one_unsigned_lane_and_every_type_has_its_width_for_the_twin_check() {
        use crate::math::{IVec2, IVec4, UVec2, UVec3, UVec4, Vec2, Vec3, Vec4};
        assert_eq!(true.lane(0), LogLane::U(1));
        assert_eq!(false.lane(0), LogLane::U(0));
        // The calls the `#[gpu_module]` macro keeps in the twin: each type at its own width compiles (a width that is not
        // the type's is a trait-bound error, pinned by the `gpu-log-width` ui fixture).
        __log_lanes::<1, _>(&1u32);
        __log_lanes::<1, _>(&-1i32);
        __log_lanes::<1, _>(&1.5f32);
        __log_lanes::<1, _>(&true);
        __log_lanes::<2, _>(&UVec2 { x: 1, y: 2 });
        __log_lanes::<2, _>(&IVec2 { x: 1, y: 2 });
        __log_lanes::<2, _>(&Vec2 { x: 1.0, y: 2.0 });
        __log_lanes::<3, _>(&UVec3 { x: 1, y: 2, z: 3 });
        __log_lanes::<3, _>(&Vec3 {
            x: 1.0,
            y: 2.0,
            z: 3.0,
        });
        __log_lanes::<4, _>(&UVec4 {
            x: 1,
            y: 2,
            z: 3,
            w: 4,
        });
        __log_lanes::<4, _>(&IVec4 {
            x: 1,
            y: 2,
            z: 3,
            w: 4,
        });
        __log_lanes::<4, _>(&Vec4 {
            x: 1.0,
            y: 2.0,
            z: 3.0,
            w: 4.0,
        });
    }

    #[test]
    fn a_signed_three_vector_is_refused_with_the_reason() {
        let error = parse_log_format("{i3}").unwrap_err();
        assert!(error.contains("IVec3"), "{error}");
    }

    #[test]
    fn the_words_of_a_format_are_the_sum_of_its_holes() {
        let words = |format: &str| log_words(&parse_log_format(format).unwrap());
        assert_eq!(words("no holes {{}}"), 0);
        assert_eq!(words("{u} {i} {f} {x}"), 4);
        assert_eq!(words("{u2}{f2}"), 4);
        assert_eq!(words("{u4}{u}"), 5);
        assert!(words("{u4}{u}") > LOG_ARGUMENT_WORDS);
    }

    #[test]
    fn every_log_argument_type_reports_its_lanes() {
        use crate::math::{IVec2, IVec4, UVec2, UVec3, UVec4, Vec2, Vec3, Vec4};
        let lanes = |value: &dyn LogArg| -> Vec<LogLane> {
            (0..value.lane_count())
                .map(|lane| value.lane(lane))
                .collect()
        };
        assert_eq!(lanes(&7u32), [LogLane::U(7)]);
        assert_eq!(lanes(&-3i32), [LogLane::I(-3)]);
        assert_eq!(lanes(&1.5f32), [LogLane::F(1.5)]);
        assert_eq!(lanes(&UVec2 { x: 1, y: 2 }), [LogLane::U(1), LogLane::U(2)]);
        assert_eq!(lanes(&UVec3 { x: 1, y: 2, z: 3 }).len(), 3);
        assert_eq!(
            lanes(&UVec4 {
                x: 1,
                y: 2,
                z: 3,
                w: 4
            })[3],
            LogLane::U(4)
        );
        assert_eq!(lanes(&IVec2 { x: -1, y: 2 })[0], LogLane::I(-1));
        assert_eq!(
            lanes(&IVec4 {
                x: 1,
                y: 2,
                z: 3,
                w: -4
            })[3],
            LogLane::I(-4)
        );
        assert_eq!(lanes(&Vec2 { x: 0.5, y: 1.5 })[1], LogLane::F(1.5));
        assert_eq!(
            lanes(&Vec3 {
                x: 0.5,
                y: 1.5,
                z: 2.5
            })
            .len(),
            3
        );
        assert_eq!(
            lanes(&Vec4 {
                x: 0.0,
                y: 1.0,
                z: 2.0,
                w: 3.0
            })
            .len(),
            4
        );
    }

    #[test]
    fn the_log_macro_compiles_in_each_shape_and_does_nothing_on_the_host() {
        let (cell, position) = (3u32, crate::math::Vec2 { x: 1.0, y: 2.0 });
        crate::gpu_log!("plain");
        crate::gpu_log!("{u}", cell);
        crate::gpu_log!("cell {u} at {f2}", cell, position,);
        crate::gpu_log!("{u} {i} {f} {x}", 1u32, -2i32, 0.5f32, cell + 1);
        let site = DebugLogSite::__new(0, "src/k.rs", 3, 5, "{u}");
        assert_eq!(
            (site.id, site.line, site.column, site.format),
            (0, 3, 5, "{u}")
        );
    }

    // A real kernel with a `gpu_log!`. Without `GUST_DEBUG=1` at build time its twin is the kernel without the log; with
    // it the twin keeps the lines in the bounded sink (design note step 2d).
    #[gust::gpu_module]
    mod logging {
        /// Copies `input + 1` to `out`, logging each input.
        #[kernel(workgroup_size(1, 1, 1))]
        pub fn log_copy(
            id: SV_DispatchThreadID,
            input: StructuredBuffer<uint>,
            mut out: RWStructuredBuffer<uint>,
        ) {
            let i = id.x;
            gpu_log!("input {u} at {u}", input[i], i);
            out[i] = input[i] + 1u32;
        }
    }

    #[test]
    fn the_twin_of_a_logging_kernel_is_the_kernel_without_the_log() {
        use crate::cpu::CpuDevice;
        let _serial = sink_lock();
        let cpu = CpuDevice::new();
        let values: Vec<u32> = (0..8).collect();
        let input = cpu.buffer(&values);
        let out = cpu.buffer(&vec![0u32; values.len()]);
        logging::log_copy::dispatch(&cpu, values.len() as u32, &input, &out).unwrap();
        let expected: Vec<u32> = values.iter().map(|value| value + 1).collect();
        assert_eq!(out.read(), expected);
        let reports = cpu.take_debug_reports();
        if option_env!("GUST_DEBUG") != Some("1") {
            // The switch is unset: no scope was opened, so nothing was recorded (kill rule 4).
            assert!(reports.is_empty(), "{reports:?}");
            return;
        }
        // The switch is on: one report for the launch, a line per element with the site found by line and column.
        assert_eq!(reports.len(), 1, "{reports:?}");
        let report = &reports[0];
        assert_eq!(report.log_attempts, 8);
        assert!(report.is_clean());
        for (element, line) in report.logs.iter().enumerate() {
            assert_eq!(line.element, [element as u32, 0, 0]);
            assert_eq!(line.text(), format!("input {element} at {element}"));
        }
        assert_eq!(report.logs.len(), 8);
        assert!(cpu.take_debug_reports().is_empty(), "the list was emptied");
    }

    // The sink itself, driven by hand: a scope opened with a descriptor that has a log table, `__twin_log` called with
    // the line and column of a site of that table (the macro passes `line!()` and `column!()`).
    const LOGS: &[DebugLogSite] = &[
        DebugLogSite::__new(0, "src/k.rs", 10, 5, "u {u} i {i} f {f} x {x}"),
        DebugLogSite::__new(1, "src/k.rs", 11, 5, "v {f2} {u2}"),
        DebugLogSite::__new(2, "src/k.rs", 12, 5, "n {u}"),
        DebugLogSite::__new(3, "src/k.rs", 13, 5, "{u} {i} {f} {u}"),
    ];

    /// The log table of a body the build selected for the GPU that is not the one the twin runs (a `#[variant]` body): its
    /// sites are elsewhere in the file, and it has two sites fewer. The kernel's descriptor carries it; the twin's scope
    /// must read the table it is given and not this one (m14.g4log step 2d, the variant fix).
    const VARIANT_LOGS: &[DebugLogSite] = &[
        DebugLogSite::__new(0, "src/k.rs", 90, 9, "other {u}"),
        DebugLogSite::__new(1, "src/k.rs", 91, 9, "other {u2}"),
    ];

    fn log_kernel() -> crate::KernelDescriptor {
        crate::KernelDescriptor::new("m", "k", "k", [1, 1, 1], &[], "")
            .with_debug_logs(VARIANT_LOGS)
    }

    /// `gpu_log!` at site `index` of [`LOGS`], as the macro's expansion calls the sink.
    fn log_at(index: usize, arguments: &[&dyn LogArg]) {
        let site = &LOGS[index];
        __twin_log(
            "src/user.rs",
            site.line,
            site.column,
            site.format,
            arguments,
        );
    }

    fn element(x: u32) -> crate::UVec3 {
        crate::UVec3 { x, y: 0, z: 0 }
    }

    /// The tests that open scopes share the process-wide store of finished reports, which is bounded: one at a time.
    fn sink_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn one_report(cpu: &crate::cpu::CpuDevice) -> DebugReport {
        let mut reports = cpu.take_debug_reports();
        assert_eq!(reports.len(), 1, "{reports:?}");
        reports.remove(0)
    }

    #[test]
    fn the_sink_converts_each_hole_as_the_device_does_and_finds_the_site_by_line_and_column() {
        use crate::math::{UVec2, Vec2};
        let _serial = sink_lock();
        let cpu = crate::cpu::CpuDevice::new();
        {
            let scope = crate::cpu::log_scope(&cpu, &log_kernel(), LOGS);
            scope.at(element(3));
            log_at(0, &[&7u32, &-3i32, &1.5f32, &255u32]);
            log_at(1, &[&Vec2 { x: 1.5, y: -2.0 }, &UVec2 { x: 4, y: 5 }]);
            // A hole of another type is a value conversion: `uint(2.9)`, `asuint(int(-2.9))`, `asuint(float(7u))`, and
            // `uint(-1)` (the bits of the integer).
            log_at(3, &[&2.9f32, &-2.9f32, &7u32, &-1i32]);
        }
        let report = one_report(&cpu);
        assert_eq!(report.kernel, "m::k");
        assert_eq!((report.attempts, report.log_attempts), (0, 3));
        assert!(report.is_clean() && report.has_logs());
        let rows: Vec<(u32, String)> = report
            .logs
            .iter()
            .map(|line| (line.site.id, line.text()))
            .collect();
        assert_eq!(
            rows,
            [
                (0, "u 7 i -3 f 1.5 x 0xff".to_owned()),
                (1, "v (1.5, -2) (4, 5)".to_owned()),
                (3, format!("2 -2 7 {}", u32::MAX)),
            ]
        );
        assert!(report.logs.iter().all(|line| line.element == [3, 0, 0]));
        // The site is the table's, with its recorded file, not the `file!()` the macro passed.
        assert_eq!(report.logs[0].site, LOGS[0]);
        assert_eq!(
            report.logs[0].to_string(),
            "src/k.rs:10:5: element (3, 0, 0): u 7 i -3 f 1.5 x 0xff"
        );
    }

    #[test]
    fn the_sink_keeps_the_first_4096_in_element_order_and_counts_the_rest_as_the_device_does() {
        let _serial = sink_lock();
        let cpu = crate::cpu::CpuDevice::new();
        {
            let scope = crate::cpu::log_scope(&cpu, &log_kernel(), LOGS);
            for id in 0..5000u32 {
                scope.at(element(id));
                log_at(2, &[&id]);
            }
        }
        let report = one_report(&cpu);
        assert_eq!(report.log_attempts, 5000);
        assert_eq!(report.logs.len(), LOG_CAPACITY as usize);
        for (index, line) in report.logs.iter().enumerate() {
            assert_eq!(line.element, [index as u32, 0, 0]);
            assert_eq!(line.text(), format!("n {index}"));
        }
        let text = report.to_string();
        assert!(
            text.ends_with("\n  GUST-R0004 log lines dropped: 904 (capacity 4096)"),
            "{}",
            &text[text.len() - 120..]
        );
        assert!(text.starts_with("m::k: no fault recorded"), "{text}");
        // The same counts as the device's decode gives for a full buffer of the same size.
        let mut words = initial_words_with_logs();
        words[4] = 5000;
        for slot in 0..LOG_CAPACITY as usize {
            let at = HEADER_WORDS + FAULT_CAPACITY as usize * FAULT_WORDS + slot * LOG_WORDS;
            words[at..at + 8].copy_from_slice(&[2, slot as u32, 0, 0, slot as u32, 0, 0, 0]);
        }
        let info = DebugInfo {
            binding: 0,
            sites: &[],
        };
        let decoded = decode_with_logs("m::k", &info, LOGS, &words).unwrap();
        assert_eq!(
            decoded, report,
            "the twin's report is the device's decode of the same lines"
        );
    }

    #[test]
    fn the_sink_sorts_by_element_then_site_then_values_whatever_the_order_written() {
        let _serial = sink_lock();
        let cpu = crate::cpu::CpuDevice::new();
        {
            let scope = crate::cpu::log_scope(&cpu, &log_kernel(), LOGS);
            for id in [2u32, 0, 1] {
                scope.at(element(id));
                log_at(2, &[&(100 - id)]);
                log_at(0, &[&id, &0i32, &0.0f32, &0u32]);
                for value in [5u32, 3, 4] {
                    log_at(2, &[&value]);
                }
            }
        }
        let report = one_report(&cpu);
        assert_eq!(report.log_attempts, 15);
        let keys: Vec<([u32; 3], u32, [u32; 4])> = report
            .logs
            .iter()
            .map(|line| (line.element, line.site.id, line.words))
            .collect();
        let mut sorted = keys.clone();
        sorted.sort();
        assert_eq!(keys, sorted);
        // One element's lines: site 0, then site 2 by ascending value (3, 4, 5, and 100 - id).
        let first: Vec<String> = report.logs[..5].iter().map(DebugLogLine::text).collect();
        assert_eq!(first, ["u 0 i 0 f 0 x 0x0", "n 3", "n 4", "n 5", "n 100"]);
    }

    #[test]
    fn with_no_scope_open_a_log_does_nothing_and_a_scope_of_the_next_launch_starts_empty() {
        let _serial = sink_lock();
        let cpu = crate::cpu::CpuDevice::new();
        // Host code calling the body directly: no scope, no record, no panic, whatever the site.
        __twin_log("src/user.rs", 999, 1, "{u}", &[&1u32]);
        log_at(2, &[&1u32]);
        assert!(cpu.take_debug_reports().is_empty());
        {
            let _scope = crate::cpu::log_scope(&cpu, &log_kernel(), LOGS);
        }
        let report = one_report(&cpu);
        assert_eq!((report.log_attempts, report.logs.len()), (0, 0));
        assert!(!report.has_logs() && report.is_clean());
        // A line logged after the scope closed is outside every scope again.
        log_at(2, &[&1u32]);
        assert!(cpu.take_debug_reports().is_empty());
    }

    #[test]
    fn a_line_that_is_no_site_of_the_kernel_panics_naming_it_and_the_scope_still_reports() {
        let _serial = sink_lock();
        let cpu = crate::cpu::CpuDevice::new();
        let panic = std::panic::catch_unwind(|| {
            let scope = crate::cpu::log_scope(&cpu, &log_kernel(), LOGS);
            scope.at(element(1));
            log_at(2, &[&1u32]);
            __twin_log("src/user.rs", 77, 3, "{u}", &[&1u32]);
        })
        .expect_err("an unknown site panics");
        let text = panic.downcast_ref::<String>().cloned().unwrap_or_default();
        assert!(text.contains("src/user.rs:77:3"), "{text}");
        assert!(text.contains("m::k"), "{text}");
        // The scope closed on the unwind and kept the line logged before it.
        let report = one_report(&cpu);
        assert_eq!((report.log_attempts, report.logs.len()), (1, 1));
        // The frame is gone: the thread has no scope open any more.
        log_at(2, &[&1u32]);
        assert!(cpu.take_debug_reports().is_empty());
    }

    #[test]
    fn a_kernel_that_panics_after_logging_keeps_its_lines() {
        let _serial = sink_lock();
        let cpu = crate::cpu::CpuDevice::new();
        let outcome = std::panic::catch_unwind(|| {
            let scope = crate::cpu::log_scope(&cpu, &log_kernel(), LOGS);
            for id in 0..3u32 {
                scope.at(element(id));
                log_at(2, &[&id]);
            }
            panic!("the kernel's own assert");
        });
        assert!(outcome.is_err());
        let report = one_report(&cpu);
        assert_eq!((report.log_attempts, report.logs.len()), (3, 3));
    }

    #[test]
    fn nested_scopes_keep_their_own_lines_and_devices_their_own_reports() {
        let _serial = sink_lock();
        let (outer_device, inner_device) =
            (crate::cpu::CpuDevice::new(), crate::cpu::CpuDevice::new());
        {
            let outer = crate::cpu::log_scope(&outer_device, &log_kernel(), LOGS);
            outer.at(element(1));
            log_at(2, &[&10u32]);
            {
                let inner = crate::cpu::log_scope(&inner_device, &log_kernel(), LOGS);
                inner.at(element(7));
                log_at(2, &[&70u32]);
            }
            // The inner scope closed: the outer one's element is back, with no `at` call in between.
            log_at(2, &[&20u32]);
        }
        let outer = one_report(&outer_device);
        let inner = one_report(&inner_device);
        assert!(outer.logs.iter().all(|line| line.element == [1, 0, 0]));
        let texts = |report: &DebugReport| -> Vec<String> {
            report.logs.iter().map(DebugLogLine::text).collect()
        };
        assert_eq!(texts(&outer), ["n 10", "n 20"]);
        assert_eq!(texts(&inner), ["n 70"]);
        assert_eq!(inner.logs[0].element, [7, 0, 0]);
    }

    #[test]
    fn the_store_is_per_device_oldest_first_and_bounded_with_the_drops_counted() {
        let _serial = sink_lock();
        let (busy, quiet) = (crate::cpu::CpuDevice::new(), crate::cpu::CpuDevice::new());
        let launch = |cpu: &crate::cpu::CpuDevice, value: u32| {
            let scope = crate::cpu::log_scope(cpu, &log_kernel(), LOGS);
            scope.at(element(value));
            log_at(2, &[&value]);
        };
        launch(&quiet, 9000);
        for value in 0..300u32 {
            launch(&busy, value);
        }
        // 301 launches into a store of 256: the 45 oldest are gone, the quiet device's among them.
        assert_eq!(quiet.debug_reports_dropped(), 1);
        assert!(quiet.take_debug_reports().is_empty());
        assert_eq!(busy.debug_reports_dropped(), 44);
        let kept = busy.take_debug_reports();
        assert_eq!(kept.len(), 256);
        assert_eq!(
            kept[0].logs[0].text(),
            "n 44",
            "oldest first, the oldest 44 dropped"
        );
        assert_eq!(kept[255].logs[0].text(), "n 299");
        assert!(busy.take_debug_reports().is_empty());
        // The count stays after a take: it says how many were lost since the device was made.
        assert_eq!(busy.debug_reports_dropped(), 44);
    }
}
