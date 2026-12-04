//! The fixtures that two crates keep a copy of, because no crate reads another crate's tree (the packaged crate has
//! only its own files): the copies must stay byte equal.

use std::{fs, path::Path};

/// `(the copy in gust-compute-macros, the copy in cargo-gust)`, relative to the workspace root.
const COPIES: [(&str, &str); 3] = [
    (
        "crates/gust-macros/tests/golden/stage.kernel.json",
        "crates/cargo-gust/src/testdata/reach/stage.kernel.json",
    ),
    (
        "crates/gust-macros/tests/golden/stage.site.kernel.json",
        "crates/cargo-gust/src/testdata/reach/stage.site.kernel.json",
    ),
    (
        "crates/gust-macros/tests/golden/frames.fusion.json",
        "crates/cargo-gust/src/testdata/reach/frames.json",
    ),
];

#[test]
fn the_fixtures_two_crates_copy_are_byte_equal() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("the workspace root");
    for (macros, reader) in COPIES {
        let one = fs::read(root.join(macros)).unwrap_or_else(|error| panic!("{macros}: {error}"));
        let other = fs::read(root.join(reader)).unwrap_or_else(|error| panic!("{reader}: {error}"));
        assert!(!one.is_empty(), "{macros} is empty");
        assert_eq!(one, other, "{macros} and {reader} differ");
    }
}
