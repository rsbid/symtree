//! Golden parity against the Python-CatBoost reference.
//!
//! Leaf indices must match exactly. Raw and probability values are compared
//! with the tolerance recorded in each manifest; the numbers come from Python,
//! never from this crate.

#![expect(clippy::expect_used, clippy::panic, reason = "in tests a panic is a failed test")]

use std::fs;
use std::path::{Path, PathBuf};

use symtree::Model;

const CORPUS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../corpus/v1");
const RAW_ABS: f64 = 1e-9;
const RAW_REL: f64 = 1e-12;
const PROBABILITY_ABS: f64 = 1e-9;

#[test]
fn golden_corpus_matches_the_reference() {
    let mut cases = case_directories();
    cases.sort();
    assert!(!cases.is_empty(), "corpus is empty: {CORPUS}");
    for case in cases {
        check_case(&case);
    }
}

fn case_directories() -> Vec<PathBuf> {
    fs::read_dir(CORPUS)
        .expect("corpus directory is readable")
        .map(|entry| entry.expect("directory entry is readable").path())
        .filter(|path| path.is_dir())
        .collect()
}

fn check_case(case: &Path) {
    let name =
        case.file_name().and_then(|value| value.to_str()).expect("case directory has a UTF-8 name");
    let model = Model::from_path(case.join("model.json")).expect("model loads");
    let rows = read_rows(&case.join("rows.tsv"));
    let expected = read_expected(&case.join("expected.tsv"));
    let leaves = read_leaves(&case.join("leaves.tsv"));
    assert_eq!(rows.len(), expected.len(), "{name}: rows and expected differ");
    assert_eq!(rows.len(), leaves.len(), "{name}: rows and leaves differ");
    assert!(!rows.is_empty(), "{name}: a case must contain at least one row");
    assert_eq!(
        rows.first().map(Vec::len),
        Some(model.features().len()),
        "{name}: row width differs from the model"
    );

    let mut batch_rows: Vec<&[f64]> = Vec::with_capacity(rows.len());
    let mut batch_scores: Vec<f64> = Vec::with_capacity(rows.len());
    for (row_index, row) in rows.iter().enumerate() {
        let verdict =
            model.verdict(row).unwrap_or_else(|error| panic!("{name} row {row_index}: {error}"));
        let expected_row = expected.get(row_index).expect("row index is in range");
        assert!(
            close(verdict.raw(), expected_row.raw, RAW_ABS, RAW_REL),
            "{name} row {row_index}: raw expected {}, got {}",
            expected_row.raw,
            verdict.raw()
        );
        match (verdict.probability(), expected_row.probability) {
            (None, None) => {}
            (Some(actual), Some(wanted)) => assert!(
                (actual - wanted).abs() <= PROBABILITY_ABS,
                "{name} row {row_index}: probability expected {wanted}, got {actual}"
            ),
            (actual, wanted) => {
                panic!("{name} row {row_index}: probability expected {wanted:?}, got {actual:?}")
            }
        }

        let predicted =
            model.predict(row).unwrap_or_else(|error| panic!("{name} row {row_index}: {error}"));
        assert_eq!(
            predicted.to_bits(),
            verdict.raw().to_bits(),
            "{name} row {row_index}: predict and verdict disagree"
        );
        assert_eq!(
            model
                .leaf_indexes(row)
                .unwrap_or_else(|error| panic!("{name} row {row_index}: {error}")),
            *leaves.get(row_index).expect("row index is in range"),
            "{name} row {row_index}: leaf indices differ"
        );
        batch_rows.push(row);
        batch_scores.push(verdict.raw());
    }

    let batch = model.predict_many(&batch_rows).expect("batch rows are valid");
    assert_eq!(batch.len(), batch_scores.len(), "{name}: batch length");
    for (row_index, (single, batched)) in batch_scores.iter().zip(batch.iter()).enumerate() {
        assert_eq!(
            single.to_bits(),
            batched.to_bits(),
            "{name} row {row_index}: predict_many differs from predict"
        );
    }
}

struct Expected {
    raw: f64,
    probability: Option<f64>,
}

fn read_rows(path: &Path) -> Vec<Vec<f64>> {
    read_text(path)
        .lines()
        .filter(|line| !line.is_empty())
        .map(|line| line.split('\t').map(parse_float).collect())
        .collect()
}

fn read_expected(path: &Path) -> Vec<Expected> {
    read_text(path)
        .lines()
        .filter(|line| !line.is_empty())
        .map(|line| {
            let (raw, probability) = line.split_once('\t').expect("expected row has two columns");
            Expected {
                raw: parse_float(raw),
                probability: if probability == "-" { None } else { Some(parse_float(probability)) },
            }
        })
        .collect()
}

fn read_leaves(path: &Path) -> Vec<Vec<usize>> {
    read_text(path)
        .lines()
        .filter(|line| !line.is_empty())
        .map(|line| {
            line.split('\t')
                .map(|value| value.parse::<usize>().expect("leaf index is a usize"))
                .collect()
        })
        .collect()
}

fn read_text(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

fn parse_float(text: &str) -> f64 {
    match text {
        "nan" | "NaN" => f64::NAN,
        "inf" | "Infinity" => f64::INFINITY,
        "-inf" | "-Infinity" => f64::NEG_INFINITY,
        _ => text.parse::<f64>().expect("row value is a float"),
    }
}

fn close(actual: f64, expected: f64, absolute: f64, relative: f64) -> bool {
    if actual.to_bits() == expected.to_bits() {
        return true;
    }
    let difference = (actual - expected).abs();
    difference <= absolute || difference <= relative * expected.abs()
}
