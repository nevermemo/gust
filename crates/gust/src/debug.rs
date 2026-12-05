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
//! | 2 | log capacity `L` (0 in this slice) |
//! | 3 | fault cursor: the number of attempts to record a fault (it may exceed `F`) |
//! | 4 | log cursor (unused here) |
//! | 5 to 7 | reserved |
//! | 8 and after | `F` fault records of 8 words: site, x, y, z, kind ([`FaultKind`]), two argument words, one reserved |
//!
//! The kind is 0 for an assert, 1 for an index out of bounds (arguments: the index and the length) and 2 for a zero
//! divisor. The semantics are in `docs/SEMANTICS.md`; the report texts are the diagnostics `GUST-R0001`, `GUST-R0002` and
//! `GUST-R0003`.

use core::fmt;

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

/// What one debug dispatch reported.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DebugReport {
    /// The kernel's `module::name`.
    pub kernel: String,
    /// The number of failed asserts, including those past the buffer's capacity.
    pub attempts: u32,
    /// The recorded failures, ordered by site and element (the GPU records them in no fixed order).
    pub faults: Vec<DebugFault>,
}

impl DebugReport {
    /// True when no check failed: no assert, index or divisor.
    pub fn is_clean(&self) -> bool {
        self.attempts == 0 && self.faults.is_empty()
    }
}

impl fmt::Display for DebugReport {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(out, "{}: ", self.kernel)?;
        if self.is_clean() {
            return write!(out, "no fault recorded");
        }
        // An assert-only report keeps its wording; any other fault makes it "fault(s)".
        let word = if self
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
        for fault in &self.faults {
            write!(out, "\n  {fault}")?;
        }
        if (self.faults.len() as u64) < u64::from(self.attempts) {
            write!(
                out,
                "\n  ({} more not recorded)",
                u64::from(self.attempts) - self.faults.len() as u64
            )?;
        }
        Ok(())
    }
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

/// Decodes the buffer a dispatch of `kernel` left behind, or says why it cannot be read.
pub fn decode(kernel: &str, info: &DebugInfo, words: &[u32]) -> Result<DebugReport, String> {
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
    for slot in 0..recorded {
        let at = HEADER_WORDS + slot * FAULT_WORDS;
        let id = words[at];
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
    Ok(DebugReport {
        kernel: kernel.to_owned(),
        attempts,
        faults,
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
        assert!(report.to_string().contains("(4 more not recorded)"));
    }

    #[test]
    fn a_counter_at_its_limit_reads_as_a_floor() {
        let mut words = initial_words();
        words[3] = COUNTER_LIMIT;
        let report = decode("m::k", &INFO, &words).unwrap();
        assert_eq!(report.attempts, COUNTER_LIMIT);
        assert!(
            report
                .to_string()
                .contains("at least 2147483648 assertion failure(s)")
        );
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
}
