//! Corpus helpers shared by the integration tests: paths, rows, manifest and tolerances.
//!
//! The tolerances come from `manifest.toml`, not from the test source: a case that records a
//! different tolerance must change the gate. The manifest fields are also checked against the
//! files so a stale manifest cannot pass silently.

#![expect(
    clippy::expect_used,
    clippy::panic,
    clippy::redundant_pub_crate,
    reason = "in tests a panic is a failed test; the module is crate-private, `pub` would trip `unreachable_pub`"
)]

use std::fs;
use std::path::{Path, PathBuf};

use symtree::{FeatureKind, Features};

/// The corpus root: a generated version corpus when `SYMTREE_CORPUS` is set,
/// otherwise the golden corpus pinned by the prediction contract.
pub(crate) fn corpus_root() -> PathBuf {
    std::env::var_os("SYMTREE_CORPUS").map_or_else(
        || PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../corpus/v1")),
        PathBuf::from,
    )
}

/// Tolerances recorded in `[tolerance]`.
pub(crate) struct Tolerances {
    pub(crate) raw_abs: f64,
    pub(crate) raw_rel: f64,
    pub(crate) probability_abs: f64,
}

/// The manifest fields the tests can check against the model and the files.
pub(crate) struct Manifest {
    pub(crate) name: String,
    pub(crate) trees: usize,
    pub(crate) rows: usize,
    pub(crate) dimension: usize,
    pub(crate) loss: String,
    pub(crate) json: bool,
    pub(crate) tolerances: Tolerances,
}

/// Case directories, sorted so a failure order is stable. `SYMTREE_CASE`
/// narrows the run to one case of a generated version corpus.
pub(crate) fn case_directories() -> Vec<PathBuf> {
    let root = corpus_root();
    let mut cases: Vec<PathBuf> = fs::read_dir(&root)
        .expect("corpus directory is readable")
        .map(|entry| entry.expect("directory entry is readable").path())
        .filter(|path| path.is_dir())
        .collect();
    cases.sort();
    if let Some(name) = std::env::var_os("SYMTREE_CASE") {
        let name = name.to_string_lossy();
        cases.retain(|path| {
            path.file_name().and_then(|value| value.to_str()) == Some(name.as_ref())
        });
        assert!(!cases.is_empty(), "case {name} is not in {}", root.display());
    }
    assert!(!cases.is_empty(), "corpus is empty: {}", root.display());
    cases
}

/// Read `[case]`, `[tolerance]` and the parts of `[files]` the tests pin.
///
/// The manifest is generated TOML with one `key = value` per line; a full TOML parser would be a
/// dependency the crate does not have, and a silently ignored key is exactly what must not happen,
/// so every key the tests need is required below.
pub(crate) fn read_manifest(case: &Path) -> Manifest {
    let text = read_text(&case.join("manifest.toml"));
    let mut section = String::new();
    let mut name = None;
    let mut trees = None;
    let mut rows = None;
    let mut dimension = None;
    let mut loss = None;
    let mut formats = None;
    let mut raw_abs = None;
    let mut raw_rel = None;
    let mut probability_abs = None;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some(header) = line.strip_prefix('[').and_then(|rest| rest.strip_suffix(']')) else {
            let (key, value) = line.split_once('=').expect("manifest line is a key = value pair");
            let key = key.trim();
            let value = value.trim();
            match (section.as_str(), key) {
                ("case", "name") => name = Some(unquoted(value)),
                ("case", "trees") => trees = Some(parse_usize(value)),
                ("case", "rows") => rows = Some(parse_usize(value)),
                ("case", "dimension") => dimension = Some(parse_usize(value)),
                ("case", "loss") => loss = Some(unquoted(value)),
                ("case", "formats") => formats = Some(value.to_owned()),
                ("tolerance", "raw_abs") => raw_abs = Some(parse_float(value)),
                ("tolerance", "raw_rel") => raw_rel = Some(parse_float(value)),
                ("tolerance", "probability_abs") => probability_abs = Some(parse_float(value)),
                _ => {}
            }
            continue;
        };
        header.clone_into(&mut section);
    }
    Manifest {
        name: name.expect("manifest records the case name"),
        trees: trees.expect("manifest records the tree count"),
        rows: rows.expect("manifest records the row count"),
        dimension: dimension.unwrap_or(1),
        loss: loss.expect("manifest records the loss"),
        json: formats.is_none_or(|formats| formats.contains("\"json\"")),
        tolerances: Tolerances {
            raw_abs: raw_abs.expect("manifest records raw_abs"),
            raw_rel: raw_rel.expect("manifest records raw_rel"),
            probability_abs: probability_abs.expect("manifest records probability_abs"),
        },
    }
}

/// One value from `rows.tsv`, typed by the model's feature map.
#[derive(Debug, Clone)]
pub(crate) enum RowValue {
    Float(f64),
    Category(String),
    Text(String),
}

/// Read `rows.tsv` against the model's flat feature kinds.
pub(crate) fn read_rows(path: &Path, kinds: &[FeatureKind]) -> Vec<Vec<RowValue>> {
    read_text(path)
        .lines()
        .map(|line| {
            let values: Vec<&str> = line.split('\t').collect();
            assert_eq!(values.len(), kinds.len(), "row width differs from the model");
            values
                .iter()
                .zip(kinds)
                .map(|(value, kind)| match kind {
                    FeatureKind::Float(_) => RowValue::Float(parse_float(value)),
                    FeatureKind::Category => RowValue::Category((*value).to_owned()),
                    FeatureKind::Text => RowValue::Text((*value).to_owned()),
                })
                .collect()
        })
        .collect()
}

/// Build a public row from the parsed values.
pub(crate) fn features(row: &[RowValue]) -> Features {
    let mut features = Features::new();
    for value in row {
        features = match value {
            RowValue::Float(value) => features.float(*value),
            RowValue::Category(value) => features.cat(value),
            RowValue::Text(value) => features.text(value),
        };
    }
    features
}

/// Flatten a float-only row for the `&[f64]` API.
pub(crate) fn floats(row: &[RowValue]) -> Vec<f64> {
    row.iter()
        .map(|value| match value {
            RowValue::Float(value) => *value,
            RowValue::Category(_) | RowValue::Text(_) => {
                panic!("a non-float value cannot be a float row")
            }
        })
        .collect()
}

/// Whether `actual` is within the tolerance the manifest records.
pub(crate) fn close(actual: f64, expected: f64, absolute: f64, relative: f64) -> bool {
    if actual.to_bits() == expected.to_bits() {
        return true;
    }
    let difference = (actual - expected).abs();
    difference <= absolute || difference <= relative * expected.abs()
}

fn read_text(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

pub(crate) fn parse_float(text: &str) -> f64 {
    match text {
        "nan" | "NaN" => f64::NAN,
        "inf" | "Infinity" => f64::INFINITY,
        "-inf" | "-Infinity" => f64::NEG_INFINITY,
        _ => text.parse::<f64>().expect("value is a float"),
    }
}

fn parse_usize(text: &str) -> usize {
    text.trim().parse().expect("manifest count is an integer")
}

fn unquoted(text: &str) -> String {
    text.trim().trim_matches('"').to_owned()
}
