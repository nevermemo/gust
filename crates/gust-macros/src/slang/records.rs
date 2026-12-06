//! The line records of an emitted kernel and the table that builds them.

/// One inclusive, 1-based range of emitted Slang lines generated from one Rust
/// line (DX19). Records are in emission order, outer construct first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LineRecord {
    pub slang_start: u32,
    pub slang_end: u32,
    pub rust_line: u32,
    /// The file of `rust_line`, in one of two numberings (m14.g1map). From the emitter (`EmittedKernel::lines`): 0 is
    /// the kernel's own file and `n` is `EmittedKernel::files[n - 1]`. In a `FileTable` (`expand::origin`), which
    /// renumbers the records: an index into the table's distinct recorded paths, 0 still the kernel's own. The export
    /// record and the descriptor use only the second numbering.
    pub file: u16,
}

/// Emitted Slang text and the line table recorded while writing it.
pub struct EmittedKernel {
    pub source: String,
    pub lines: Vec<LineRecord>,
    /// The reported path of each file other than the kernel's own that `lines` names (file number 1 is `files[0]`),
    /// empty for a body written in one file, which is every body but an importer's (`emit_kernel_files`, `shared`).
    pub files: Vec<String>,
    /// The `gpu_assert!` sites of a kernel emitted with `GUST_DEBUG=1`, indexed by the number the shader reports; empty
    /// otherwise.
    pub sites: Vec<super::debug::AssertSite>,
    /// The `gpu_log!` sites of a kernel emitted with `GUST_DEBUG=1`, a table of its own, indexed by the number the shader
    /// reports (m14.g4log); empty otherwise.
    pub log_sites: Vec<super::debug::LogSite>,
}

/// Records which Rust line each emitted statement, helper and struct came from.
/// It only observes `output` and never changes what is written. Spans without a
/// location (line 0) are skipped, so a table can be empty.
pub(super) struct LineTable {
    pub(super) records: Vec<LineRecord>,
    /// The reported path of each file other than the kernel's own that a record names (file number 1 is `files[0]`).
    pub(super) files: Vec<String>,
    /// The kernel's own file as the spans of its tokens report it, when the body may name other files (an importer of a
    /// shared module, m14.g1inc). `None` records every line in file 0, as a body from one file always did.
    own_file: Option<String>,
    /// Bytes of `output` already counted, and the newlines among them.
    scanned: usize,
    newlines: u32,
}

impl LineTable {
    /// An empty table. `own_file` is the file of the kernel's own tokens when the module holds items of another file;
    /// a span of another real file is then recorded under its own file number. With `None`, or with an own file that
    /// is not a real one (the fallback spans of a unit test), every record is in file 0.
    pub(super) fn new(own_file: Option<String>) -> Self {
        Self {
            records: Vec::new(),
            files: Vec::new(),
            own_file: own_file.filter(|file| is_real_file(file)),
            scanned: 0,
            newlines: 0,
        }
    }

    /// The file number of `span`: 0 for the kernel's own file, else its place in `files` plus one.
    fn file_number(&mut self, span: proc_macro2::Span) -> u16 {
        let Some(own) = &self.own_file else {
            return 0;
        };
        let file = span_file(span);
        if !is_real_file(&file) || file == *own {
            return 0;
        }
        let index = match self.files.iter().position(|known| *known == file) {
            Some(index) => index,
            None => {
                self.files.push(file);
                self.files.len() - 1
            }
        };
        u16::try_from(index + 1).expect("a body names fewer than 2^16 files")
    }

    /// The line the next write to `output` lands on.
    fn next_line(&mut self, output: &str) -> u32 {
        let fresh = &output.as_bytes()[self.scanned..];
        self.newlines += fresh.iter().filter(|byte| **byte == b'\n').count() as u32;
        self.scanned = output.len();
        self.newlines + 1
    }

    /// Whether `span` is the call-site position of the expansion, in a table of an importer. The statements GUST builds
    /// itself carry `Span::call_site()`, and an importer is expanded through the callback of its `lib` module, so its
    /// call site is the attribute of the `lib` module: a line of the shared file, which is no line of the importer.
    fn is_call_site(&self, span: proc_macro2::Span) -> bool {
        if self.own_file.is_none() {
            return false;
        }
        let call = proc_macro2::Span::call_site();
        same_place(
            (&span_file(span), span.start()),
            (&span_file(call), call.start()),
        )
    }

    /// Open a record at the next line to be written. In an importer a span at the call-site position opens no record
    /// (the lines it covers belong to the construct around them), so that no record names a line that is not the
    /// importer's own.
    pub(super) fn begin(&mut self, output: &str, span: proc_macro2::Span) -> Option<usize> {
        if self.is_call_site(span) {
            return None;
        }
        let start = self.next_line(output);
        let rust_line = u32::try_from(span.start().line)
            .ok()
            .filter(|line| *line > 0)?;
        let file = self.file_number(span);
        self.records.push(LineRecord {
            slang_start: start,
            slang_end: start,
            rust_line,
            file,
        });
        Some(self.records.len() - 1)
    }

    /// Close a record at the last line written so far.
    pub(super) fn finish_written(&mut self, output: &str, record: Option<usize>) {
        let end = self.next_line(output) - 1;
        self.set_end(record, end);
    }

    /// Close a record at the line about to be written (a closing brace).
    pub(super) fn finish_at_next(&mut self, output: &str, record: Option<usize>) {
        let end = self.next_line(output);
        self.set_end(record, end);
    }

    fn set_end(&mut self, record: Option<usize>, end: u32) {
        if let Some(record) = record.and_then(|index| self.records.get_mut(index)) {
            record.slang_end = end.max(record.slang_start);
        }
    }
}

/// A test's answer to "which file is this span in".
#[cfg(test)]
type SpanFileSeam = std::rc::Rc<dyn Fn(proc_macro2::Span) -> String>;

#[cfg(test)]
thread_local! {
    /// The test seam of [`span_file`]: what a unit test says each span's file is, in place of the span's own (a parsed
    /// string has no second real file). Keyed in the tests by line ranges.
    static SPAN_FILE: std::cell::RefCell<Option<SpanFileSeam>> =
        const { std::cell::RefCell::new(None) };
}

/// The file of `span`: the span's own, and in a unit test the one the seam of [`with_span_file`] gives.
pub(super) fn span_file(span: proc_macro2::Span) -> String {
    #[cfg(test)]
    if let Some(seam) = SPAN_FILE.with(|seam| seam.borrow().clone()) {
        return seam(span);
    }
    span.file()
}

/// Runs `body` with `seam` as the file of every span the line table asks about, then puts the previous seam back.
#[cfg(test)]
pub(crate) fn with_span_file<R>(
    seam: impl Fn(proc_macro2::Span) -> String + 'static,
    body: impl FnOnce() -> R,
) -> R {
    struct Restore(Option<SpanFileSeam>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SPAN_FILE.with(|seam| *seam.borrow_mut() = self.0.take());
        }
    }
    let _restore = Restore(SPAN_FILE.with(|cell| cell.replace(Some(std::rc::Rc::new(seam)))));
    body()
}

/// Whether two (file, start) places are the same one.
pub(crate) fn same_place(
    first: (&str, proc_macro2::LineColumn),
    second: (&str, proc_macro2::LineColumn),
) -> bool {
    first.0 == second.0 && first.1 == second.1
}

/// Whether a span's file is a real one: the fallback spans of a synthesized token stream report an empty name or one in
/// angle brackets, as [`crate::expand`]'s `reported_file` also treats them.
fn is_real_file(file: &str) -> bool {
    !file.is_empty() && !file.starts_with('<')
}
