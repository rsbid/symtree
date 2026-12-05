//! Golden parity against the Python-CatBoost reference.
//!
//! Leaf indices must match exactly, and raw/probability values must match within the tolerance
//! recorded in `manifest.toml`; the numbers come from Python, never from this crate. Both the
//! canonical `.cbm` container and the JSON export are scored, so neither reader can drift while
//! the other stays correct. Rows are typed by the model's feature map, so categorical values stay
//! strings rather than being coerced to a float.

#![expect(clippy::expect_used, clippy::panic, reason = "in tests a panic is a failed test")]

mod support;

use std::fs;
use std::path::Path;

use support::{Manifest, RowValue, close, features, floats, read_rows};
use symtree::{Features, Model};

/// One case directory with everything the gate compares against.
struct Case {
    name: String,
    manifest: Manifest,
    rows: Vec<Vec<RowValue>>,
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

/// The `named-features` case is the only model whose features carry a
/// `FeatureId`, so it pins the `.cbm` name field against a real CatBoost file.
/// JSON names are covered by the reader's unit tests; CatBoost writes a text
/// model only to `.cbm`, so this case has no JSON export.
#[test]
fn feature_names_are_read_from_a_real_container() {
    let directory = Path::new(support::CORPUS).join("named-features");
    let model = Model::from_path(directory.join("model.cbm")).expect("named model loads");
    let expected = ["age", "income", "city", "review", "score"];
    assert_eq!(model.features().len(), expected.len(), "feature count");
    for (index, name) in expected.iter().enumerate() {
        assert_eq!(model.features().name(index), Some(*name), "feature {index}");
        assert_eq!(model.features().index_of(name), Some(index), "index of {name}");
    }
    assert_eq!(model.features().name(expected.len()), None, "past the end");
    assert_eq!(model.features().index_of("missing"), None);
    assert_eq!(
        model.features().float_features().collect::<Vec<_>>(),
        vec![0, 1, 4],
        "float features in flat order"
    );
    assert_eq!(model.features().categorical_features().collect::<Vec<_>>(), vec![2]);
    assert_eq!(model.features().text_features().collect::<Vec<_>>(), vec![3]);
}

/// A text case must actually carry the `text_process_v2` part.
///
/// CatBoost keeps a declared text feature in the core but omits the part when no
/// tree uses it. Such a model scores as a constant, so the golden would pass
/// without exercising the tokenizer, dictionary or calcer. The generator keeps
/// the documents long enough to avoid that; this guard keeps it that way.
#[test]
fn every_text_case_carries_the_text_part() {
    const TEXT_PART: &[u8] = b"text_process_v2\0";
    for case in support::case_directories() {
        let cbm = Model::from_path(case.join("model.cbm")).expect("cbm loads");
        if cbm.features().text_features().next().is_none() {
            continue;
        }
        let name = case.display();
        let bytes = fs::read(case.join("model.cbm")).expect("model is readable");
        let has_part = bytes.windows(TEXT_PART.len()).any(|window| window == TEXT_PART);
        assert!(has_part, "{name}: a text feature is declared but the text part is missing");
    }
}

fn check_case(directory: &Path) {
    let name = directory
        .file_name()
        .and_then(|value| value.to_str())
        .expect("case directory has a UTF-8 name")
        .to_owned();
    let manifest = support::read_manifest(directory);
    let cbm = Model::from_path(directory.join("model.cbm")).expect("cbm loads");
    let json =
        manifest.json.then(|| Model::from_path(directory.join("model.json")).expect("json loads"));
    if let Some(json) = &json {
        assert_eq!(
            cbm.features(),
            json.features(),
            "{name}: the two formats disagree on the features"
        );
    }
    let rows = read_rows(&directory.join("rows.tsv"), cbm.features().kinds());
    let expected = read_expected(&directory.join("expected.tsv"));
    let leaves = read_leaves(&directory.join("leaves.tsv"));
    assert_eq!(manifest.name, name, "{name}: manifest name differs");
    assert_eq!(manifest.rows, rows.len(), "{name}: manifest row count differs");
    assert_eq!(rows.len(), expected.len(), "{name}: rows and expected differ");
    assert_eq!(rows.len(), leaves.len(), "{name}: rows and leaves differ");
    assert!(!rows.is_empty(), "{name}: a case must contain at least one row");
    let case = Case { name, manifest, rows, expected, leaves };
    check_model(&case, "cbm", &cbm);
    if let Some(json) = &json {
        check_model(&case, "json", json);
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
    let mut batch_scores: Vec<f64> = Vec::with_capacity(case.rows.len());
    for (row_index, row) in case.rows.iter().enumerate() {
        let (verdict, predicted, predicted_leaves) = predict(model, row, row_index, name, label);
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
        assert_eq!(
            predicted.to_bits(),
            verdict.raw().to_bits(),
            "{name}/{label} row {row_index}: predict and verdict disagree"
        );
        assert_eq!(
            predicted_leaves,
            *case.leaves.get(row_index).expect("row index is in range"),
            "{name}/{label} row {row_index}: leaf indices differ"
        );
        batch_scores.push(verdict.raw());
    }
    let batch = predict_batch(model, &case.rows);
    assert_eq!(batch.len(), batch_scores.len(), "{name}/{label}: batch length");
    for (row_index, (single, batched)) in batch_scores.iter().zip(batch.iter()).enumerate() {
        assert_eq!(
            single.to_bits(),
            batched.to_bits(),
            "{name}/{label} row {row_index}: predict_many differs from predict"
        );
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "the helper carries the case context used in every panic message"
)]
fn predict(
    model: &Model,
    row: &[RowValue],
    row_index: usize,
    name: &str,
    label: &str,
) -> (symtree::Verdict, f64, Vec<usize>) {
    if model.features().has_categories() || model.features().has_text() {
        let row = features(row);
        let verdict = model
            .verdict_features(&row)
            .unwrap_or_else(|error| panic!("{name}/{label} row {row_index}: {error}"));
        let predicted = model
            .predict_features(&row)
            .unwrap_or_else(|error| panic!("{name}/{label} row {row_index}: {error}"));
        let leaves = model
            .leaf_indexes_features(&row)
            .unwrap_or_else(|error| panic!("{name}/{label} row {row_index}: {error}"));
        (verdict, predicted, leaves)
    } else {
        let row = floats(row);
        let verdict = model
            .verdict(&row)
            .unwrap_or_else(|error| panic!("{name}/{label} row {row_index}: {error}"));
        let predicted = model
            .predict(&row)
            .unwrap_or_else(|error| panic!("{name}/{label} row {row_index}: {error}"));
        let leaves = model
            .leaf_indexes(&row)
            .unwrap_or_else(|error| panic!("{name}/{label} row {row_index}: {error}"));
        (verdict, predicted, leaves)
    }
}

fn predict_batch(model: &Model, rows: &[Vec<RowValue>]) -> Vec<f64> {
    if model.features().has_categories() || model.features().has_text() {
        let batch: Vec<Features> = rows.iter().map(|row| features(row)).collect();
        model.predict_many_features(&batch).expect("batch rows are valid")
    } else {
        let batch: Vec<Vec<f64>> = rows.iter().map(|row| floats(row)).collect();
        let refs: Vec<&[f64]> = batch.iter().map(Vec::as_slice).collect();
        model.predict_many(&refs).expect("batch rows are valid")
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
