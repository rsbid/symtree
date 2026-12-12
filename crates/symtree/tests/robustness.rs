//! The readers treat truncation and corruption as typed errors, never as a panic.
//!
//! The corpus is the only hostile input the repository ships, so it doubles as a fuzz seed: every
//! truncation of a container must be an error (a prefix is never a valid model) and a sampled byte
//! flip must not panic. This is the committed form of the property the readers are written for.

#![expect(clippy::expect_used, clippy::panic, reason = "in tests a panic is a failed test")]

use std::fs;
use std::path::{Path, PathBuf};

use symtree::Model;

const JSON_PREFIX_SAMPLES: usize = 32;
const BYTE_FLIP_SAMPLES: usize = 32;

/// The corpus root: a generated version corpus when `SYMTREE_CORPUS` is set,
/// otherwise the golden corpus pinned by the prediction contract.
fn corpus_root() -> PathBuf {
    std::env::var_os("SYMTREE_CORPUS").map_or_else(
        || PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../corpus/v1")),
        PathBuf::from,
    )
}

fn case_directories() -> Vec<PathBuf> {
    let root = corpus_root();
    let mut cases: Vec<PathBuf> = fs::read_dir(&root)
        .expect("corpus directory is readable")
        .map(|entry| entry.expect("directory entry is readable").path())
        .filter(|path| path.is_dir())
        .collect();
    cases.sort();
    assert!(!cases.is_empty(), "corpus is empty: {}", root.display());
    cases
}

#[test]
fn every_container_prefix_is_a_typed_error() {
    for case in case_directories() {
        let bytes = fs::read(case.join("model.cbm")).expect("fixture is readable");
        for length in 0_usize..bytes.len() {
            let prefix = bytes.get(..length).expect("prefix is in range");
            if let Ok(model) = Model::from_bytes(prefix) {
                panic!(
                    "{}: the first {length} bytes parsed as {} trees",
                    case.display(),
                    model.trees()
                );
            }
        }
    }
}

#[test]
fn sampled_json_prefixes_are_typed_errors() {
    for case in case_directories() {
        if !case.join("model.json").exists() {
            continue;
        }
        let bytes = fs::read(case.join("model.json")).expect("fixture is readable");
        let step = (bytes.len() / JSON_PREFIX_SAMPLES).max(1);
        for length in (0_usize..bytes.len()).step_by(step) {
            let prefix = bytes.get(..length).expect("prefix is in range");
            if let Ok(model) = Model::from_bytes(prefix) {
                panic!(
                    "{}: the first {length} bytes parsed as {} trees",
                    case.display(),
                    model.trees()
                );
            }
        }
    }
}

#[test]
fn sampled_byte_corruption_does_not_panic() {
    for case in case_directories() {
        for name in ["model.cbm", "model.json"] {
            corrupt_samples(&case, name);
        }
    }
}

fn corrupt_samples(case: &Path, name: &str) {
    if !case.join(name).exists() {
        return;
    }
    let bytes = fs::read(case.join(name)).expect("fixture is readable");
    let step = (bytes.len() / BYTE_FLIP_SAMPLES).max(1);
    for position in (0_usize..bytes.len()).step_by(step) {
        let mut mutated = bytes.clone();
        let Some(byte) = mutated.get_mut(position) else {
            continue;
        };
        *byte ^= 0xFF;
        let _result = Model::from_bytes(&mutated);
    }
}
