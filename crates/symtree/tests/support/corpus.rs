//! Locate the checked-in fixtures or a version matrix scratch corpus.

#![expect(
    clippy::expect_used,
    clippy::redundant_pub_crate,
    reason = "a missing test fixture is a test failure; the helpers are crate-private"
)]

use std::fs;
use std::path::PathBuf;

pub(crate) fn corpus_root() -> PathBuf {
    std::env::var_os("SYMTREE_CORPUS").map_or_else(
        || PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../corpus/v1")),
        PathBuf::from,
    )
}

pub(crate) fn case_directories() -> Vec<PathBuf> {
    let root = corpus_root();
    let extra = std::env::var_os("SYMTREE_CORPUS").is_none().then(|| root.with_file_name("v2"));
    let mut cases: Vec<PathBuf> = std::iter::once(root)
        .chain(extra)
        .flat_map(|directory| {
            fs::read_dir(directory)
                .expect("corpus directory is readable")
                .map(|entry| entry.expect("directory entry is readable").path())
                .filter(|path| path.is_dir())
        })
        .collect();
    cases.sort();
    if let Some(name) = std::env::var_os("SYMTREE_CASE") {
        cases.retain(|path| path.file_name() == Some(name.as_os_str()));
    }
    assert!(!cases.is_empty(), "no matching corpus cases");
    cases
}
