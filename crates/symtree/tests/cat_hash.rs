//! Reusing a category hash must not change a prediction.
//!
//! `Features::cat` and `Features::cat_hash(CatHash::new(...))` build the same
//! row value; this test walks the categorical corpus, batch and scorer paths
//! and checks every result bit for bit and every leaf index exactly. Importing
//! the signed CatBoost C API hash through `CatHash::from_raw` is covered too.

#![expect(clippy::expect_used, clippy::panic, reason = "in tests a panic is a failed test")]
#![expect(
    dead_code,
    reason = "the shared test helper module carries functions for the other test binaries too"
)]

mod support;

use support::{RowValue, close, features, read_manifest, read_rows};
use symtree::{CatHash, Error, FeatureKind, Features, Model, ShapeError};

const CATEGORY_CASES: &[&str] = &[
    "cat-onehot",
    "cat-ctr",
    "cat-ctr-mean",
    "cat-ctr-buckets",
    "cat-combo-ctr",
    "cat-combo-ctr-depth10",
    "cat-mixed",
    "cat-only",
    "cat-regression",
    "multiclass-ovr",
    "text-mixed-bow",
    "named-features",
];

fn hashed_features(row: &[RowValue]) -> Features {
    let mut row_features = Features::new();
    for value in row {
        row_features = match value {
            RowValue::Float(value) => row_features.float(*value),
            RowValue::Category(value) => row_features.cat_hash(CatHash::new(value)),
            RowValue::Text(value) => row_features.text(value),
        };
    }
    row_features
}

fn assert_slice_bits(actual: &[f64], expected: &[f64], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: vector width differs");
    for (index, (left, right)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            left.to_bits(),
            right.to_bits(),
            "{context} value {index}: {left:?} vs {right:?}"
        );
    }
}

fn check_single_row(label: &str, model: &Model, string: &Features, hashed: &Features) {
    if model.dimension() == 1 {
        let expected = model.predict_features(string).expect("string row scores");
        let actual = model.predict_features(hashed).expect("hashed row scores");
        assert_eq!(actual.to_bits(), expected.to_bits(), "{label}: scalar raw differs");
        let expected_verdict = model.verdict_features(string).expect("string verdict");
        let actual_verdict = model.verdict_features(hashed).expect("hashed verdict");
        assert_eq!(
            actual_verdict.raw().to_bits(),
            expected_verdict.raw().to_bits(),
            "{label}: verdict raw differs"
        );
        assert_eq!(
            actual_verdict.probability().map(f64::to_bits),
            expected_verdict.probability().map(f64::to_bits),
            "{label}: verdict probability differs"
        );
    } else {
        for row in [string, hashed] {
            let error =
                model.predict_features(row).expect_err("a vector model has no scalar score");
            assert!(
                matches!(error, Error::Shape(ShapeError::ScalarOutput { dimension })
                    if dimension == model.dimension()),
                "{label}: scalar call on a vector model"
            );
        }
    }
    let expected_vector = model.verdict_vector_features(string).expect("string vector verdict");
    let actual_vector = model.verdict_vector_features(hashed).expect("hashed vector verdict");
    assert_slice_bits(actual_vector.raw(), expected_vector.raw(), &format!("{label} raw"));
    match (actual_vector.probability(), expected_vector.probability()) {
        (None, None) => {}
        (Some(actual), Some(expected)) => {
            assert_slice_bits(actual, expected, &format!("{label} probability"));
        }
        (actual, expected) => {
            panic!("{label}: probability shape differs: {actual:?} vs {expected:?}");
        }
    }
    let expected_leaves = model.leaf_indexes_features(string).expect("string leaves");
    let actual_leaves = model.leaf_indexes_features(hashed).expect("hashed leaves");
    assert_eq!(actual_leaves, expected_leaves, "{label}: leaf indices differ");
}

struct FormatCheck<'models> {
    name: &'models str,
    cbm: &'models Model,
    json: &'models Model,
    tolerances: &'models support::Tolerances,
}

impl FormatCheck<'_> {
    fn check_hashed_row(&self, row_index: usize, hashed: &Features) {
        let from_cbm = self.cbm.verdict_vector_features(hashed).expect("cbm hashed verdict");
        let from_json = self.json.verdict_vector_features(hashed).expect("json hashed verdict");
        assert_eq!(
            from_cbm.raw().len(),
            from_json.raw().len(),
            "{} row {row_index}: hashed cbm/json vector width differs",
            self.name
        );
        for (value_index, (left, right)) in from_cbm.raw().iter().zip(from_json.raw()).enumerate() {
            assert!(
                close(*left, *right, self.tolerances.raw_abs, self.tolerances.raw_rel),
                "{} row {row_index} value {value_index}: hashed cbm {left} vs json {right}",
                self.name
            );
        }
        assert_eq!(
            self.cbm.leaf_indexes_features(hashed).expect("cbm hashed leaves"),
            self.json.leaf_indexes_features(hashed).expect("json hashed leaves"),
            "{} row {row_index}: hashed leaf indices differ between formats",
            self.name
        );
    }
}

#[test]
fn categorical_corpus_matches_string_and_hash_paths() {
    for case in CATEGORY_CASES {
        let directory = support::corpus::corpus_root().join(case);
        let manifest = read_manifest(&directory);
        let cbm = Model::from_path(directory.join("model.cbm")).expect("cbm model loads");
        let rows = read_rows(&directory.join("rows.tsv"), cbm.features().kinds());
        let json = manifest
            .json
            .then(|| Model::from_path(directory.join("model.json")).expect("json model loads"));
        let format_check = json.as_ref().map(|json| FormatCheck {
            name: case,
            cbm: &cbm,
            json,
            tolerances: &manifest.tolerances,
        });
        for (row_index, row) in rows.iter().enumerate() {
            let string = features(row);
            let hashed = hashed_features(row);
            let cbm_label = format!("{case}/cbm row {row_index}");
            check_single_row(&cbm_label, &cbm, &string, &hashed);
            if let Some(json) = &json {
                let json_label = format!("{case}/json row {row_index}");
                check_single_row(&json_label, json, &string, &hashed);
            }
            if let Some(format_check) = &format_check {
                format_check.check_hashed_row(row_index, &hashed);
            }
        }
    }
}

#[test]
fn unknown_and_high_bit_categories_match_the_string_path() {
    let directory = support::corpus::corpus_root().join("cat-onehot");
    let model = Model::from_path(directory.join("model.cbm")).expect("model loads");
    let high_bit = CatHash::new("gamma");
    assert_eq!(high_bit.to_raw(), -1_422_732_714_i32, "the C API fixture has the high bit set");
    assert_eq!(
        high_bit,
        CatHash::from_raw(-1_422_732_714_i32),
        "the signed C API hash reconstructs the same value"
    );
    let unknown = "never-seen-category";
    let cyrillic = "неизвестная категория";
    for (label, category, hashed_value) in [
        ("unknown", unknown, CatHash::new(unknown)),
        ("high-bit", "gamma", CatHash::from_raw(-1_422_732_714_i32)),
        ("unknown-cyrillic", cyrillic, CatHash::new(cyrillic)),
    ] {
        let mut string = Features::new();
        let mut hashed = Features::new();
        for kind in model.features().kinds() {
            match kind {
                FeatureKind::Float(_) => {
                    string = string.float(0.25);
                    hashed = hashed.float(0.25);
                }
                FeatureKind::Category => {
                    string = string.cat(category);
                    hashed = hashed.cat_hash(hashed_value);
                }
                FeatureKind::Text => {
                    string = string.text("red apple");
                    hashed = hashed.text("red apple");
                }
            }
        }
        check_single_row(label, &model, &string, &hashed);
    }
}

fn row_with_shared_hash(model: &Model, hash: CatHash, value: &str) -> (Features, Features) {
    let mut string = Features::new();
    let mut hashed = Features::new();
    for kind in model.features().kinds() {
        match kind {
            FeatureKind::Float(_) => {
                string = string.float(0.5);
                hashed = hashed.float(0.5);
            }
            FeatureKind::Category => {
                string = string.cat(value);
                hashed = hashed.cat_hash(hash);
            }
            FeatureKind::Text => {
                string = string.text("red apple");
                hashed = hashed.text("red apple");
            }
        }
    }
    (string, hashed)
}

#[test]
fn one_hash_is_reused_across_models_and_a_whole_row_is_reused_too() {
    let root = support::corpus::corpus_root();
    let city = CatHash::new("Moscow");
    let first_dir = root.join("cat-onehot");
    let second_dir = root.join("cat-ctr");
    let first_cbm = Model::from_path(first_dir.join("model.cbm")).expect("first model loads");
    let first_json = Model::from_path(first_dir.join("model.json")).expect("json model loads");
    let second_cbm = Model::from_path(second_dir.join("model.cbm")).expect("second model loads");
    let (first_string, first_hashed) = row_with_shared_hash(&first_cbm, city, "Moscow");
    let (second_string, second_hashed) = row_with_shared_hash(&second_cbm, city, "Moscow");
    check_single_row("cat-onehot cbm", &first_cbm, &first_string, &first_hashed);
    check_single_row("cat-onehot json", &first_json, &first_string, &first_hashed);
    check_single_row("cat-ctr cbm", &second_cbm, &second_string, &second_hashed);

    let manifest = read_manifest(&first_dir);
    let repeated = first_cbm.predict_features(&first_hashed).expect("repeated score");
    let again = first_cbm.predict_features(&first_hashed).expect("repeated score");
    assert_eq!(repeated.to_bits(), again.to_bits(), "reusing one row is deterministic");
    let from_cbm = first_cbm.verdict_features(&first_hashed).expect("cbm score");
    let from_json = first_json.verdict_features(&first_hashed).expect("json score");
    assert!(
        close(
            from_cbm.raw(),
            from_json.raw(),
            manifest.tolerances.raw_abs,
            manifest.tolerances.raw_rel,
        ),
        "the reused row keeps the cbm/json tolerance"
    );
    assert_eq!(
        first_cbm.leaf_indexes_features(&first_hashed).expect("cbm leaves"),
        first_json.leaf_indexes_features(&first_hashed).expect("json leaves"),
        "the reused row selects the same leaves in both formats"
    );
}

fn load_case_rows(case: &str) -> (Model, Vec<Features>, Vec<Features>) {
    let directory = support::corpus::corpus_root().join(case);
    let model = Model::from_path(directory.join("model.cbm")).expect("model loads");
    let rows = read_rows(&directory.join("rows.tsv"), model.features().kinds());
    let string_rows = rows.iter().map(|row| features(row)).collect();
    let hashed_rows = rows.iter().map(|row| hashed_features(row)).collect();
    (model, string_rows, hashed_rows)
}

#[test]
fn scorer_matches_the_string_path_bit_for_bit() {
    for case in ["cat-combo-ctr", "cat-mixed", "multiclass-ovr", "text-mixed-bow"] {
        let (model, string_rows, hashed_rows) = load_case_rows(case);
        let mut row_scorer = model.scorer().expect("scorer builds");
        for (index, (string, hashed)) in string_rows.iter().zip(&hashed_rows).enumerate() {
            let context = format!("{case} row {index}");
            if model.dimension() == 1 {
                let expected = model.predict_features(string).expect("string score");
                let actual_score = row_scorer.predict_features(hashed).expect("scorer score");
                assert_eq!(
                    actual_score.to_bits(),
                    expected.to_bits(),
                    "{context}: scorer scalar differs"
                );
                let actual_verdict = row_scorer.verdict_features(hashed).expect("scorer verdict");
                let expected_verdict = model.verdict_features(string).expect("model verdict");
                assert_eq!(
                    actual_verdict.raw().to_bits(),
                    expected_verdict.raw().to_bits(),
                    "{context}: scorer verdict raw differs"
                );
                assert_eq!(
                    actual_verdict.probability().map(f64::to_bits),
                    expected_verdict.probability().map(f64::to_bits),
                    "{context}: scorer verdict probability differs"
                );
            } else {
                let expected = model.predict_vector_features(string).expect("string vector");
                let actual = row_scorer.predict_vector_features(hashed).expect("scorer vector");
                assert_slice_bits(&actual, &expected, &format!("{context}: scorer vector differs"));
                let actual_verdict =
                    row_scorer.verdict_vector_features(hashed).expect("scorer vector verdict");
                let expected_verdict =
                    model.verdict_vector_features(string).expect("model vector verdict");
                assert_slice_bits(
                    actual_verdict.raw(),
                    expected_verdict.raw(),
                    &format!("{context}: scorer vector verdict differs"),
                );
            }
        }
    }
}

fn check_batch_scalar(case: &str, model: &Model, hashed_rows: &[Features], expected: &[f64]) {
    let batched = model.predict_many_features(hashed_rows).expect("hashed batch scores");
    assert_eq!(batched.len(), expected.len(), "{case}: batch length");
    for (index, (actual, wanted)) in batched.iter().zip(expected).enumerate() {
        assert_eq!(
            actual.to_bits(),
            wanted.to_bits(),
            "{case} row {index}: convenience batch differs"
        );
    }
    let mut batch = model.batch().expect("batch builds");
    let mut scores = Vec::new();
    batch.predict_many_features(hashed_rows, &mut scores).expect("batch handle scores");
    assert_eq!(scores.len(), expected.len(), "{case}: batch handle length");
    for (index, (actual, wanted)) in scores.iter().zip(expected).enumerate() {
        assert_eq!(actual.to_bits(), wanted.to_bits(), "{case} row {index}: batch handle differs");
    }
}

fn check_batch_vector(case: &str, model: &Model, hashed_rows: &[Features], expected: &[Vec<f64>]) {
    let batched = model.predict_vector_many_features(hashed_rows).expect("hashed vector batch");
    assert_eq!(batched.len(), expected.len(), "{case}: vector batch length");
    for (index, (actual, wanted)) in batched.iter().zip(expected).enumerate() {
        assert_slice_bits(actual, wanted, &format!("{case} row {index}: vector batch differs"));
    }
    let mut batch = model.batch().expect("batch builds");
    let mut flat = Vec::new();
    batch.predict_vector_many_features(hashed_rows, &mut flat).expect("vector batch handle scores");
    assert_eq!(flat.len(), expected.len() * model.dimension(), "{case}: flat vector batch length");
    for (index, wanted) in expected.iter().enumerate() {
        let start = index * model.dimension();
        let end = start + model.dimension();
        let actual = flat.get(start..end).expect("flat batch block");
        assert_slice_bits(actual, wanted, &format!("{case} row {index}: vector handle differs"));
    }
}

#[test]
fn batch_matches_the_string_path_bit_for_bit() {
    for case in ["cat-combo-ctr", "cat-mixed", "multiclass-ovr", "text-mixed-bow"] {
        let (model, string_rows, hashed_rows) = load_case_rows(case);
        let first = hashed_rows.first().expect("the case has rows");
        if model.dimension() == 1 {
            let expected: Vec<f64> = string_rows
                .iter()
                .map(|row| model.predict_features(row).expect("string"))
                .collect();
            check_batch_scalar(case, &model, &hashed_rows, &expected);
        } else {
            let expected: Vec<Vec<f64>> = string_rows
                .iter()
                .map(|row| model.predict_vector_features(row).expect("string"))
                .collect();
            check_batch_vector(case, &model, &hashed_rows, &expected);
            let error =
                model.predict_features(first).expect_err("scalar call on a multiclass model fails");
            assert!(
                matches!(error, Error::Shape(ShapeError::ScalarOutput { dimension })
                    if dimension == model.dimension()),
                "{case}: hashed scalar call keeps ScalarOutput"
            );
        }
    }
}

#[test]
fn mixed_rows_keep_the_same_shape_errors_with_hashes() {
    let directory = support::corpus::corpus_root().join("named-features");
    let model = Model::from_path(directory.join("model.cbm")).expect("model loads");
    let rows = read_rows(&directory.join("rows.tsv"), model.features().kinds());
    let first = rows.first().expect("the case has rows");
    let string = features(first);
    let hashed = hashed_features(first);
    check_single_row("named-features", &model, &string, &hashed);

    let short_string = Features::new().float(0.5).cat("Moscow");
    let short_hashed = Features::new().float(0.5).cat_hash(CatHash::new("Moscow"));
    let short_string_error = model.predict_features(&short_string).expect_err("short row fails");
    let short_hashed_error = model.predict_features(&short_hashed).expect_err("short row fails");
    assert_eq!(
        short_hashed_error.to_string(),
        short_string_error.to_string(),
        "a short hashed row reports the same error"
    );
    assert!(
        matches!(
            short_hashed_error,
            Error::Shape(ShapeError::WrongLength { expected: 5, actual: 2 })
        ),
        "the short row reports its lengths"
    );

    let wrong_float_string =
        Features::new().cat("Moscow").float(0.5).cat("gamma").text("red apple").float(1.0);
    let wrong_float_hashed = Features::new()
        .cat_hash(CatHash::new("Moscow"))
        .float(0.5)
        .cat_hash(CatHash::new("gamma"))
        .text("red apple")
        .float(1.0);
    let kind_string_error =
        model.predict_features(&wrong_float_string).expect_err("category for float");
    let kind_hashed_error =
        model.predict_features(&wrong_float_hashed).expect_err("category for float");
    assert_eq!(
        kind_hashed_error.to_string(),
        kind_string_error.to_string(),
        "a wrong kind in a hashed row reports the same error"
    );
    assert!(
        matches!(kind_hashed_error, Error::Shape(ShapeError::FeatureType { index: 0 })),
        "the wrong-kind error names the feature"
    );

    let wrong_category =
        Features::new().float(0.5).float(0.5).float(0.5).text("red apple").float(1.0);
    let error = model.predict_features(&wrong_category).expect_err("float for category");
    assert!(
        matches!(error, Error::Shape(ShapeError::FeatureType { index: 2 })),
        "a float in a category slot is a typed error"
    );
}
