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
    for case in support::case_directories() {
        check_case(&case);
    }
}

fn check_case(directory: &Path) {
    let name = directory
        .file_name()
        .and_then(|value| value.to_str())
        .expect("case directory has a UTF-8 name");
    let manifest = support::read_manifest(directory);
    let cbm = Model::from_path(directory.join("model.cbm")).expect("cbm loads");
    let json = Model::from_path(directory.join("model.json")).expect("json loads");
    let rows = read_rows(&directory.join("rows.tsv"), cbm.features().kinds());
    assert_eq!(manifest.name, name, "{name}: manifest name differs");
    assert_eq!(manifest.rows, rows.len(), "{name}: manifest row count differs");
    assert_eq!(manifest.trees, json.trees(), "{name}: manifest tree count differs");
    assert_eq!(cbm.trees(), json.trees(), "{name}: tree count differs");
    assert_eq!(cbm.features(), json.features(), "{name}: feature map differs");
    assert_eq!(cbm.loss(), json.loss(), "{name}: loss differs");
    assert!(!rows.is_empty(), "{name}: a case must contain at least one row");

    let tolerances = &manifest.tolerances;
    for (row_index, row) in rows.iter().enumerate() {
        let from_cbm = cbm
            .verdict_features(&features(row))
            .unwrap_or_else(|error| panic!("{name} row {row_index}: {error}"));
        let from_json = json
            .verdict_features(&features(row))
            .unwrap_or_else(|error| panic!("{name} row {row_index}: {error}"));
        assert!(
            close(from_cbm.raw(), from_json.raw(), tolerances.raw_abs, tolerances.raw_rel),
            "{name} row {row_index}: cbm raw {}, json raw {}",
            from_cbm.raw(),
            from_json.raw()
        );
        match (from_cbm.probability(), from_json.probability()) {
            (None, None) => {}
            (Some(cbm_probability), Some(json_probability)) => assert!(
                (cbm_probability - json_probability).abs() <= tolerances.probability_abs,
                "{name} row {row_index}: cbm probability {cbm_probability}, json probability {json_probability}"
            ),
            (cbm_probability, json_probability) => panic!(
                "{name} row {row_index}: probability shape differs: cbm {cbm_probability:?}, json {json_probability:?}"
            ),
        }
        if !cbm.features().has_categories() {
            let row = floats(row);
            let float_cbm =
                cbm.verdict(&row).unwrap_or_else(|error| panic!("{name} row {row_index}: {error}"));
            let float_json = json
                .verdict(&row)
                .unwrap_or_else(|error| panic!("{name} row {row_index}: {error}"));
            assert!(
                close(float_cbm.raw(), float_json.raw(), tolerances.raw_abs, tolerances.raw_rel),
                "{name} row {row_index}: the float API disagrees between formats"
            );
        }
        let cbm_leaves = cbm
            .leaf_indexes_features(&features(row))
            .unwrap_or_else(|error| panic!("{name} row {row_index}: {error}"));
        let json_leaves = json
            .leaf_indexes_features(&features(row))
            .unwrap_or_else(|error| panic!("{name} row {row_index}: {error}"));
        assert_eq!(cbm_leaves, json_leaves, "{name} row {row_index}: leaf indices differ");
    }
}
