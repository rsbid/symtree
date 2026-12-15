//! Cross-format parity: `.cbm` and JSON of the same model must agree.
//!
//! Leaf indices are discrete and must match exactly. Raw and probability values come from two
//! independent representations of the same model, so they are compared with the tolerance the
//! manifest records for JSON versus CBM.

#![expect(clippy::expect_used, clippy::panic, reason = "in tests a panic is a failed test")]

mod support;

use std::path::Path;

use support::{close, features, floats, read_rows};
use symtree::Model;

#[test]
fn cbm_matches_json_on_the_corpus() {
    for case in support::corpus::case_directories() {
        check_case(&case);
    }
}

fn check_case(directory: &Path) {
    let name = directory
        .file_name()
        .and_then(|value| value.to_str())
        .expect("case directory has a UTF-8 name");
    let manifest = support::read_manifest(directory);
    if !manifest.json {
        return;
    }
    let cbm = Model::from_path(directory.join("model.cbm")).expect("cbm loads");
    let json = Model::from_path(directory.join("model.json")).expect("json loads");
    let rows = read_rows(&directory.join("rows.tsv"), cbm.features().kinds());
    assert_eq!(manifest.name, name, "{name}: manifest name differs");
    assert_eq!(manifest.rows, rows.len(), "{name}: manifest row count differs");
    assert_eq!(manifest.trees, json.trees(), "{name}: manifest tree count differs");
    assert_eq!(cbm.trees(), json.trees(), "{name}: tree count differs");
    assert_eq!(manifest.dimension, cbm.dimension(), "{name}: manifest output dimension differs");
    assert_eq!(cbm.loss().name(), manifest.loss, "{name}: manifest loss differs");
    assert_eq!(cbm.features(), json.features(), "{name}: feature map differs");
    assert_eq!(cbm.loss(), json.loss(), "{name}: loss differs");
    assert!(!rows.is_empty(), "{name}: a case must contain at least one row");

    let comparison = Comparison { name, cbm: &cbm, json: &json, tolerances: &manifest.tolerances };
    for (row_index, row) in rows.iter().enumerate() {
        comparison.check_row(row, row_index);
    }
}

struct Comparison<'models> {
    name: &'models str,
    cbm: &'models Model,
    json: &'models Model,
    tolerances: &'models support::Tolerances,
}

impl Comparison<'_> {
    fn check_row(&self, row: &[support::RowValue], row_index: usize) {
        let name = self.name;
        let from_cbm = self
            .cbm
            .verdict_vector_features(&features(row))
            .unwrap_or_else(|error| panic!("{name} row {row_index}: {error}"));
        let from_json = self
            .json
            .verdict_vector_features(&features(row))
            .unwrap_or_else(|error| panic!("{name} row {row_index}: {error}"));
        assert_eq!(
            from_cbm.raw().len(),
            from_json.raw().len(),
            "{name} row {row_index}: raw shapes differ"
        );
        for (value_index, (cbm, json)) in from_cbm.raw().iter().zip(from_json.raw()).enumerate() {
            assert!(
                close(*cbm, *json, self.tolerances.raw_abs, self.tolerances.raw_rel),
                "{name} row {row_index} value {value_index}: cbm raw {cbm}, json raw {json}"
            );
        }
        self.check_probability(from_cbm.probability(), from_json.probability(), row_index);
        self.check_float_api(row, row_index);
        let cbm_leaves = self
            .cbm
            .leaf_indexes_features(&features(row))
            .unwrap_or_else(|error| panic!("{name} row {row_index}: {error}"));
        let json_leaves = self
            .json
            .leaf_indexes_features(&features(row))
            .unwrap_or_else(|error| panic!("{name} row {row_index}: {error}"));
        assert_eq!(cbm_leaves, json_leaves, "{name} row {row_index}: leaf indices differ");
    }

    fn check_probability(&self, cbm: Option<&[f64]>, json: Option<&[f64]>, row_index: usize) {
        let name = self.name;
        match (cbm, json) {
            (None, None) => {}
            (Some(cbm), Some(json)) => {
                assert_eq!(
                    cbm.len(),
                    json.len(),
                    "{name} row {row_index}: probability shapes differ"
                );
                for (value_index, (cbm_value, json_value)) in cbm.iter().zip(json).enumerate() {
                    assert!(
                        (*cbm_value - *json_value).abs() <= self.tolerances.probability_abs,
                        "{name} row {row_index} value {value_index}: cbm probability {cbm_value}, json probability {json_value}"
                    );
                }
            }
            (cbm, json) => panic!(
                "{name} row {row_index}: probability shape differs: cbm {cbm:?}, json {json:?}"
            ),
        }
    }

    fn check_float_api(&self, row: &[support::RowValue], row_index: usize) {
        if self.cbm.features().has_categories() || self.cbm.features().has_text() {
            return;
        }
        let name = self.name;
        let row = floats(row);
        let cbm = self
            .cbm
            .verdict_vector(&row)
            .unwrap_or_else(|error| panic!("{name} row {row_index}: {error}"));
        let json = self
            .json
            .verdict_vector(&row)
            .unwrap_or_else(|error| panic!("{name} row {row_index}: {error}"));
        assert_eq!(
            cbm.raw().len(),
            json.raw().len(),
            "{name} row {row_index}: float shapes differ"
        );
        for (value_index, (cbm_value, json_value)) in cbm.raw().iter().zip(json.raw()).enumerate() {
            assert!(
                close(*cbm_value, *json_value, self.tolerances.raw_abs, self.tolerances.raw_rel),
                "{name} row {row_index} value {value_index}: the float API disagrees between formats"
            );
        }
    }
}
