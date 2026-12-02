//! Golden parity against the Python-CatBoost reference.
//!
//! Leaf indices must match exactly, and raw/probability values must match within the tolerance
//! recorded in `manifest.toml`; the numbers come from Python, never from this crate. Both the
//! canonical `.cbm` container and the JSON export are scored, so neither reader can drift while
//! the other stays correct.

#![expect(clippy::expect_used, clippy::panic, reason = "in tests a panic is a failed test")]

mod support;

use std::fs;
use std::path::Path;

use support::{Manifest, close, read_rows};
use symtree::Model;

/// One case directory with everything the gate compares against.
struct Case {
    name: String,
    manifest: Manifest,
    rows: Vec<Vec<f64>>,
    expected: Vec<Expected>,
    leaves: Vec<Vec<usize>>,
}

/// One row of `expected.tsv`.
struct Expected {
    raw: f64,
    probability: Option<f64>,
}

#[test]
fn golden_corpus_matches_the_reference() {
    for case in support::case_directories() {
        check_case(&case);
    }
}

fn check_case(directory: &Path) {
    let name = directory
        .file_name()
        .and_then(|value| value.to_str())
        .expect("case directory has a UTF-8 name")
        .to_owned();
    let manifest = support::read_manifest(directory);
    let rows = read_rows(&directory.join("rows.tsv"));
    let expected = read_expected(&directory.join("expected.tsv"));
    let leaves = read_leaves(&directory.join("leaves.tsv"));
    assert_eq!(manifest.name, name, "{name}: manifest name differs");
    assert_eq!(manifest.rows, rows.len(), "{name}: manifest row count differs");
    assert_eq!(rows.len(), expected.len(), "{name}: rows and expected differ");
    assert_eq!(rows.len(), leaves.len(), "{name}: rows and leaves differ");
    assert!(!rows.is_empty(), "{name}: a case must contain at least one row");
    let case = Case { name, manifest, rows, expected, leaves };
    for (label, file) in [("json", "model.json"), ("cbm", "model.cbm")] {
        let model = Model::from_path(directory.join(file)).expect("model loads");
        check_model(&case, label, &model);
    }
}

fn check_model(case: &Case, label: &str, model: &Model) {
    let name = case.name.as_str();
    assert_eq!(
        model.trees(),
        case.manifest.trees,
        "{name}/{label}: tree count differs from the manifest"
    );
    assert_eq!(
        case.rows.first().map(Vec::len),
        Some(model.features().len()),
        "{name}/{label}: row width differs from the model"
    );
    let tolerances = &case.manifest.tolerances;
    let mut batch_rows: Vec<&[f64]> = Vec::with_capacity(case.rows.len());
    let mut batch_scores: Vec<f64> = Vec::with_capacity(case.rows.len());
    for (row_index, row) in case.rows.iter().enumerate() {
        let verdict = model
            .verdict(row)
            .unwrap_or_else(|error| panic!("{name}/{label} row {row_index}: {error}"));
        let expected = case.expected.get(row_index).expect("row index is in range");
        assert!(
            close(verdict.raw(), expected.raw, tolerances.raw_abs, tolerances.raw_rel),
            "{name}/{label} row {row_index}: raw expected {}, got {}",
            expected.raw,
            verdict.raw()
        );
        match (verdict.probability(), expected.probability) {
            (None, None) => {}
            (Some(actual), Some(wanted)) => assert!(
                (actual - wanted).abs() <= tolerances.probability_abs,
                "{name}/{label} row {row_index}: probability expected {wanted}, got {actual}"
            ),
            (actual, wanted) => {
                panic!(
                    "{name}/{label} row {row_index}: probability expected {wanted:?}, got {actual:?}"
                )
            }
        }
        let predicted = model
            .predict(row)
            .unwrap_or_else(|error| panic!("{name}/{label} row {row_index}: {error}"));
        assert_eq!(
            predicted.to_bits(),
            verdict.raw().to_bits(),
            "{name}/{label} row {row_index}: predict and verdict disagree"
        );
        assert_eq!(
            model
                .leaf_indexes(row)
                .unwrap_or_else(|error| panic!("{name}/{label} row {row_index}: {error}")),
            *case.leaves.get(row_index).expect("row index is in range"),
            "{name}/{label} row {row_index}: leaf indices differ"
        );
        batch_rows.push(row);
        batch_scores.push(verdict.raw());
    }
    let batch = model.predict_many(&batch_rows).expect("batch rows are valid");
    assert_eq!(batch.len(), batch_scores.len(), "{name}/{label}: batch length");
    for (row_index, (single, batched)) in batch_scores.iter().zip(batch.iter()).enumerate() {
        assert_eq!(
            single.to_bits(),
            batched.to_bits(),
            "{name}/{label} row {row_index}: predict_many differs from predict"
        );
    }
}

fn read_text(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

fn read_expected(path: &Path) -> Vec<Expected> {
    read_text(path)
        .lines()
        .filter(|line| !line.is_empty())
        .map(|line| {
            let (raw, probability) = line.split_once('\t').expect("expected row has two columns");
            Expected {
                raw: support::parse_float(raw),
                probability: if probability == "-" {
                    None
                } else {
                    Some(support::parse_float(probability))
                },
            }
        })
        .collect()
}

fn read_leaves(path: &Path) -> Vec<Vec<usize>> {
    read_text(path)
        .lines()
        .filter(|line| !line.is_empty())
        .map(|line| line.split('\t').map(|value| value.parse().expect("leaf index")).collect())
        .collect()
}
