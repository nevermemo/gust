//! Source origins: the recorded path of a kernel's file and the tokens that carry it.

use super::*;

/// The `source:` field of a kernel descriptor: the Rust file the kernel was
/// written in plus the line table recorded by the emitter. `file` is the kernel's
/// span file passed through [`recorded_path`], so it is never absolute (the
/// descriptor is compiled into public binaries and a path would leak the build
/// machine's layout) and uses `/` only (a later `#line` directive would embed it
/// in a Slang string literal, where `\` is an escape). When the compiler gave no
/// real file (a span from a synthesized token stream, as in unit tests), or
/// [`recorded_path`] could not produce a safe one, the origin is unknown and the
/// table is dropped, because lines without a file cannot be reported.
pub(super) fn source_origin(
    reported: Option<&str>,
    manifest_dir: Option<&Path>,
    lines: &[crate::slang::LineRecord],
) -> TokenStream {
    let Some(reported) = reported else {
        return quote!(::gust::SourceOrigin::UNKNOWN);
    };
    origin_tokens(reported, manifest_dir.and_then(Path::to_str), lines)
}

/// The file rustc reports for `kernel`, or the one the [`Environment`] gives in its place; `None` when there is no
/// real file (a span from a synthesized token stream).
pub(super) fn reported_file(kernel: &syn::ItemFn, environment: &Environment) -> Option<String> {
    let reported = environment
        .reported_file
        .clone()
        .unwrap_or_else(|| kernel.sig.ident.span().file());
    (!reported.is_empty() && !reported.starts_with('<')).then_some(reported)
}

/// The file of an origin: [`recorded_path`], unless that is empty or there are no lines to map.
pub(super) fn known_origin_file(
    reported: &str,
    manifest_dir: Option<&str>,
    lines: &[crate::slang::LineRecord],
) -> Option<String> {
    let file = recorded_path(reported, manifest_dir);
    (!file.is_empty() && !lines.is_empty()).then_some(file)
}

/// [`source_origin`] once the span file and the manifest dir are known.
pub(super) fn origin_tokens(
    reported: &str,
    manifest_dir: Option<&str>,
    lines: &[crate::slang::LineRecord],
) -> TokenStream {
    let Some(file) = known_origin_file(reported, manifest_dir, lines) else {
        return quote!(::gust::SourceOrigin::UNKNOWN);
    };
    // A body from several files keeps only the lines of its own file here: `source` is then a true partial map for a
    // reader that does not know `SourceFiles`, and `source_files_chain` carries the whole table. A body from one file
    // has only file 0, so its tokens are what they always were.
    let lines = lines.iter().filter(|line| line.file == 0).map(|line| {
        let (slang_start, slang_end, rust_line) =
            (line.slang_start, line.slang_end, line.rust_line);
        quote!(::gust::LineSpan { slang_start: #slang_start, slang_end: #slang_end, rust_line: #rust_line })
    });
    quote!(::gust::SourceOrigin { file: #file, lines: &[#(#lines),*] })
}

/// The line table of a body over every file it names, with the paths the descriptor and the export record store.
pub(super) struct FileTable {
    /// The recorded paths ([`recorded_path`]) of the files the lines use; index 0 is the body's own file.
    pub(super) files: Vec<String>,
    /// Every line record, in emission order, its `file` renumbered to an index into `files`.
    pub(super) lines: Vec<crate::slang::LineRecord>,
}

/// The table of a body, or `None` when its own file has no safe path or there is nothing to map (an unknown origin).
/// `shared` is the reported paths of the files other than the body's own (file number `n` is `shared[n - 1]`). A file
/// with no safe path loses its lines, as an unsafe own file loses all of them: lines without a file cannot be
/// reported. Files no line uses are not listed, so a table over one file has one entry.
pub(super) fn file_table(
    reported: &str,
    manifest_dir: Option<&str>,
    shared: &[String],
    lines: &[crate::slang::LineRecord],
) -> Option<FileTable> {
    known_origin_file(reported, manifest_dir, lines)?;
    // The file a number names: the path as reported, and the path as recorded (empty when it has no safe one).
    let named = |number: u16| match usize::from(number).checked_sub(1) {
        None => Some(reported),
        Some(index) => shared.get(index).map(String::as_str),
    };
    let recorded = |number: u16| {
        named(number)
            .map(|path| recorded_path(path, manifest_dir))
            .filter(|path| !path.is_empty())
    };
    // What identifies a file: its normalised reported path, not the name it records to (N2).
    let identity = |number: u16| {
        named(number).map(|path| {
            let path = NormalizedPath::new(path);
            format!("{}|{}", path.root, path.parts.join("/"))
        })
    };
    let mut files = vec![recorded(0)?];
    let mut identities = vec![identity(0)?];
    let mut kept = Vec::with_capacity(lines.len());
    for line in lines {
        let (Some(path), Some(who)) = (recorded(line.file), identity(line.file)) else {
            continue;
        };
        // Entries are the distinct files, not the emitter's file numbers: a shared path equal to the body's own is
        // index 0. A second, different file that records to a name already taken (a bare file name, say) loses its
        // lines, as a file with no safe path does: the table never names a wrong file.
        let index = match identities.iter().position(|known| *known == who) {
            Some(index) => index,
            None if files.contains(&path) => continue,
            None => {
                files.push(path);
                identities.push(who);
                files.len() - 1
            }
        };
        kept.push(crate::slang::LineRecord {
            file: u16::try_from(index).expect("a table names fewer than 2^16 files"),
            ..*line
        });
    }
    Some(FileTable { files, lines: kept })
}

/// The `.with_source_files(..)` call of a body whose table names more than one file, or nothing for the body of one
/// file (and for an unknown origin). Built through the constructors of the two types, so a field added to either later
/// is not a change here (D344).
pub(super) fn source_files_chain(table: Option<&FileTable>) -> TokenStream {
    let Some(table) = table.filter(|table| table.files.len() > 1) else {
        return TokenStream::new();
    };
    let files = &table.files;
    let lines = table.lines.iter().map(|line| {
        let (slang_start, slang_end, file, rust_line) =
            (line.slang_start, line.slang_end, line.file, line.rust_line);
        quote!(::gust::FileLine::new(#slang_start, #slang_end, #file, #rust_line))
    });
    quote!(.with_source_files(::gust::SourceFiles::new(&[#(#files),*], &[#(#lines),*])))
}

/// The path stored in a descriptor, or `""` when no safe path can be derived. The
/// result is a whitelist, not a best effort: it is accepted only if it is relative
/// and every `/`-separated component is valid (see [`is_valid_record`]: non-empty,
/// not `.` or `..`, only ASCII letters and digits, `_ . + -` and Unicode
/// Alphabetic characters), so it can neither leak a build machine's layout nor
/// break out of a Slang string literal.
///
/// The whitelist is lexical sanitisation, not a proof of anonymity. A relative
/// path that passes it is kept exactly as rustc reported it: if rustc's path prefix
/// remapping already turned a location into something like
/// `home/<name>/shared/kernel.rs`, that is what is recorded, because nothing here
/// can tell a remapped prefix from a real directory. Both paths are first
/// normalised lexically (see
/// [`NormalizedPath`]: repeated separators collapsed, `.` dropped, `..` resolved),
/// then:
/// - a relative path is kept as its normalised components, unless it climbs out
///   of its root (starts with `..`), which stores the file name only;
/// - an absolute path whose components lie under `manifest_dir` (the expanding
///   crate's `CARGO_MANIFEST_DIR`) is stored relative to it;
/// - any other absolute path (Unix root, drive, UNC or `\\?\` verbatim), including
///   one that leaves the manifest dir by way of `..`, is stored as its file
///   name only.
///
/// A result that fails the whitelist is replaced by the file name, and by `""` if
/// that fails it too; [`origin_tokens`] turns `""` into an unknown origin.
pub(super) fn recorded_path(reported: &str, manifest_dir: Option<&str>) -> String {
    let path = NormalizedPath::new(reported);
    let record = contained_record(&path, manifest_dir);
    if is_valid_record(&record) {
        return record;
    }
    let name = file_name(path.parts.iter().map(String::as_str));
    if is_valid_record(&name) {
        name
    } else {
        String::new()
    }
}

/// [`recorded_path`] before the whitelist check.
pub(super) fn contained_record(path: &NormalizedPath, manifest_dir: Option<&str>) -> String {
    if path.root.is_empty() {
        return if path.parts.first().is_some_and(|part| part == "..") {
            file_name(path.parts.iter().map(String::as_str))
        } else {
            path.parts.join("/")
        };
    }
    if let Some(manifest_dir) = manifest_dir.filter(|_| path.root != OPAQUE_ROOT) {
        let dir = NormalizedPath::new(manifest_dir);
        // Windows paths compare case-insensitively; a false match on another
        // platform could only shorten a path that is already under the root.
        let windows = dir.root != "/";
        let same = |a: &str, b: &str| {
            if windows {
                a.eq_ignore_ascii_case(b)
            } else {
                a == b
            }
        };
        if !dir.root.is_empty()
            && dir.root != OPAQUE_ROOT
            && same(&path.root, &dir.root)
            && path.parts.len() > dir.parts.len()
            && dir.parts.iter().zip(&path.parts).all(|(a, b)| same(a, b))
        {
            return path.parts[dir.parts.len()..].join("/");
        }
    }
    file_name(path.parts.iter().map(String::as_str))
}

/// What may be stored: a non-empty relative path whose every `/`-separated
/// component is valid. This also excludes a drive (`:`), a backslash and control
/// characters, which are not in the component alphabet.
pub(super) fn is_valid_record(record: &str) -> bool {
    !record.is_empty() && record.split('/').all(is_valid_component)
}

/// A non-empty name of ASCII letters and digits, `_`, `.`, `+`, `-` and non-ASCII
/// characters with the Unicode Alphabetic property (`char::is_alphabetic`); never
/// `.` or `..` (nor any other name made of dots only, which Windows does not keep
/// as a distinct name). Alphabetic includes combining marks such as U+0345; a
/// decomposed accent such as U+0301 is not Alphabetic and is rejected.
pub(super) fn is_valid_component(part: &str) -> bool {
    !part.is_empty()
        && !part.chars().all(|c| c == '.')
        && part.chars().all(|c| {
            c.is_ascii_alphanumeric()
                || matches!(c, '_' | '.' | '+' | '-')
                || (!c.is_ascii() && c.is_alphabetic())
        })
}

/// The last component that is not `..`.
pub(super) fn file_name<'a>(parts: impl Iterator<Item = &'a str>) -> String {
    parts
        .filter(|part| *part != "..")
        .last()
        .unwrap_or_default()
        .to_owned()
}

/// The `root` of a `\\?\` verbatim path that is neither `\\?\X:\` nor
/// `\\?\UNC\`: GLOBALROOT, `Volume{GUID}`, device and drive-relative forms. It is
/// absolute and opaque, so it never counts as lying under a manifest dir.
pub(super) const OPAQUE_ROOT: &str = "//?/";

/// A path split into a root and lexically normalised components. `root` is `""`
/// (relative), `/` (Unix), `X:/` (drive), `X:` (drive-relative), `//host/share`
/// (UNC) or [`OPAQUE_ROOT`]. Of the `\\?\` verbatim forms only `\\?\X:\...` and
/// `\\?\UNC\host\share\...` (any case of `UNC`) are recognised, as the drive and
/// UNC paths they name; every other one is opaque. Separators are `/` or `\`. In
/// `parts` repeated separators are collapsed, `.` is dropped and `..` pops its
/// parent; a `..` with no parent is dropped under a root and kept at the head of a
/// relative path.
pub(super) struct NormalizedPath {
    pub(super) root: String,
    pub(super) parts: Vec<String>,
}

impl NormalizedPath {
    pub(super) fn new(path: &str) -> Self {
        let path = path.replace('\\', "/");
        let mut opaque = false;
        let path = if let Some(rest) = path.strip_prefix("//?/") {
            let bytes = rest.as_bytes();
            if rest
                .get(..4)
                .is_some_and(|p| p.eq_ignore_ascii_case("UNC/"))
            {
                format!("//{}", &rest[4..])
            } else if bytes.len() >= 3
                && bytes[0].is_ascii_alphabetic()
                && bytes[1] == b':'
                && bytes[2] == b'/'
            {
                rest.to_owned()
            } else {
                opaque = true;
                rest.to_owned()
            }
        } else {
            path
        };
        let bytes = path.as_bytes();
        let (root, rest) = if opaque {
            (OPAQUE_ROOT.to_owned(), path.clone())
        } else if path.starts_with("//") {
            // The host and share are the root, not components that `..` can pop.
            let names: Vec<&str> = path.split('/').filter(|part| !part.is_empty()).collect();
            let split = names.len().min(2);
            (
                format!("//{}", names[..split].join("/")),
                names[split..].join("/"),
            )
        } else if path.starts_with('/') {
            ("/".to_owned(), path.clone())
        } else if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
            let rooted = path[2..].starts_with('/');
            let separator = if rooted { "/" } else { "" };
            (format!("{}{separator}", &path[..2]), path[2..].to_owned())
        } else {
            (String::new(), path.clone())
        };
        let mut parts: Vec<String> = Vec::new();
        for part in rest.split('/') {
            match part {
                "" | "." => {}
                ".." => {
                    if parts.last().is_some_and(|last| last != "..") {
                        parts.pop();
                    } else if root.is_empty() {
                        parts.push("..".to_owned());
                    }
                }
                _ => parts.push(part.to_owned()),
            }
        }
        NormalizedPath { root, parts }
    }
}
