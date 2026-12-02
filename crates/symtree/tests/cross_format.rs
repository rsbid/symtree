//! Cross-format parity: `.cbm` and JSON of the same model must agree.
//!
//! Leaf indices are discrete and must match exactly. Raw and probability
//! values come from two independent representations of the same model, so they
//! are compared with the tolerance documented for JSON-versus-CBM.

#![expect(clippy::expect_used, clippy::panic, reason = "in tests a panic is a failed test")]

use std::fs;
use std::path::{Path, PathBuf};

use symtree::Model;

const CORPUS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../corpus/v1");
const RAW_ABS: f64 = 1e-9;
const RAW_REL: f64 = 1e-12;
const PROBABILITY_ABS: f64 = 1e-9;

#[test]
fn cbm_matches_json_on_the_corpus() {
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
    let cbm = Model::from_path(case.join("model.cbm")).expect("cbm loads");
    let json = Model::from_path(case.join("model.json")).expect("json loads");
    assert_eq!(cbm.trees(), json.trees(), "{name}: tree count differs");
    assert_eq!(cbm.features(), json.features(), "{name}: feature map differs");
    assert_eq!(cbm.loss(), json.loss(), "{name}: loss differs");

    let rows = read_rows(&case.join("rows.tsv"));
    assert!(!rows.is_empty(), "{name}: a case must contain at least one row");
    for (row_index, row) in rows.iter().enumerate() {
        let from_cbm =
            cbm.verdict(row).unwrap_or_else(|error| panic!("{name} row {row_index}: {error}"));
        let from_json =
            json.verdict(row).unwrap_or_else(|error| panic!("{name} row {row_index}: {error}"));
        assert!(
            close(from_cbm.raw(), from_json.raw(), RAW_ABS, RAW_REL),
            "{name} row {row_index}: cbm raw {}, json raw {}",
            from_cbm.raw(),
            from_json.raw()
        );
        match (from_cbm.probability(), from_json.probability()) {
            (None, None) => {}
            (Some(cbm_probability), Some(json_probability)) => assert!(
                (cbm_probability - json_probability).abs() <= PROBABILITY_ABS,
                "{name} row {row_index}: cbm probability {cbm_probability}, json probability {json_probability}"
            ),
            (cbm_probability, json_probability) => panic!(
                "{name} row {row_index}: probability shape differs: cbm {cbm_probability:?}, json {json_probability:?}"
            ),
        }
        let cbm_leaves =
            cbm.leaf_indexes(row).unwrap_or_else(|error| panic!("{name} row {row_index}: {error}"));
        let json_leaves = json
            .leaf_indexes(row)
            .unwrap_or_else(|error| panic!("{name} row {row_index}: {error}"));
        assert_eq!(cbm_leaves, json_leaves, "{name} row {row_index}: leaf indices differ");
    }
}

fn read_rows(path: &Path) -> Vec<Vec<f64>> {
    fs::read_to_string(path)
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()))
        .lines()
        .filter(|line| !line.is_empty())
        .map(|line| line.split('\t').map(parse_float).collect())
        .collect()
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
