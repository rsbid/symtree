//! The batch scorer must reproduce the single-row path bit for bit.
//!
//! The plan moves row-only work (binarization, CTR projections and lookups) out
//! of the tree loop. That is only legal if every row still lands in the same
//! leaf and is summed over the trees in model order, so the checks here compare
//! bits, not the parity tolerance. Both sides of the 64-row dispatch threshold
//! are exercised: below it the convenience methods keep the per-row loop, above
//! it they use the batch plan.

#![expect(clippy::expect_used, reason = "in tests a panic is a failed test")]

#[expect(
    dead_code,
    reason = "the shared test helper module carries functions for the other test binaries too"
)]
mod support;

use std::path::Path;

use support::{RowValue, features, floats, read_rows};
use symtree::{Batch, Error, Features, Model, ShapeError};

const CONSISTENT: &str = "the test model is consistent";

#[test]
fn batch_matches_the_single_row_path_bit_for_bit() {
    for directory in support::corpus::case_directories() {
        check_case(&directory);
    }
}

fn check_case(directory: &Path) {
    let name = directory.display().to_string();
    let model = Model::from_path(directory.join("model.cbm")).expect("corpus model loads");
    let rows = read_rows(&directory.join("rows.tsv"), model.features().kinds());
    let mut batch = model.batch().expect("the plan builds");
    if model.features().has_categories() || model.features().has_text() {
        check_mixed(&name, &model, &mut batch, &rows);
    } else {
        check_float(&name, &model, &mut batch, &rows);
    }
}

fn check_float(name: &str, model: &Model, batch: &mut Batch<'_>, rows: &[Vec<RowValue>]) {
    let source: Vec<Vec<f64>> = rows.iter().map(|row| floats(row)).collect();
    let refs: Vec<&[f64]> = source.iter().map(Vec::as_slice).collect();
    let mut scores = Vec::new();
    let mut flat = Vec::new();
    if model.dimension() == 1 {
        batch.predict_many(&refs, &mut scores).expect("batch rows are valid");
        assert_eq!(scores.len(), source.len(), "{name}: one score per row");
        for (index, row) in source.iter().enumerate() {
            let single = model.predict(row).expect(CONSISTENT);
            assert_eq!(
                scores.get(index).expect("one score per row").to_bits(),
                single.to_bits(),
                "{name} row {index}: scalar batch differs"
            );
        }
        let legacy = model.predict_many(&refs).expect("legacy batch rows are valid");
        assert_bits(name, "legacy scalar batch", &legacy, &scores);
    } else {
        let error =
            batch.predict_many(&refs, &mut scores).expect_err("a vector model has no scalar batch");
        assert!(
            matches!(error, Error::Shape(ShapeError::ScalarOutput { dimension })
                if dimension == model.dimension()),
            "{name}: scalar batch on a vector model"
        );
    }
    batch.predict_vector_many(&refs, &mut flat).expect("vector batch rows are valid");
    assert_eq!(flat.len(), source.len() * model.dimension(), "{name}: flat vector length");
    for (index, row) in source.iter().enumerate() {
        let single = model.predict_vector(row).expect(CONSISTENT);
        for (value_index, expected) in single.iter().enumerate() {
            let actual = flat
                .get(index * model.dimension() + value_index)
                .copied()
                .expect("the flat vector is row-major");
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "{name} row {index} value {value_index}: vector batch differs"
            );
        }
    }
    let legacy = model.predict_vector_many(&refs).expect("legacy vector batch is valid");
    for (index, row) in legacy.iter().enumerate() {
        let start = index * model.dimension();
        let end = start + model.dimension();
        let slice = flat.get(start..end).expect("the flat vector is row-major");
        assert_bits(name, "legacy vector batch", row, slice);
    }
    check_float_features(name, model, batch, rows);
}

/// A float-only model can also be scored through `Features`; that path uses
/// the plan even though the `&[f64]` path keeps the per-row kernel.
fn check_float_features(name: &str, model: &Model, batch: &mut Batch<'_>, rows: &[Vec<RowValue>]) {
    let features: Vec<Features> =
        rows.iter().map(|row| Features::from_floats(&floats(row))).collect();
    if model.dimension() == 1 {
        let mut scored = Vec::new();
        batch.predict_many_features(&features, &mut scored).expect("feature rows are valid");
        for (index, row) in features.iter().enumerate() {
            let single = model.predict_features(row).expect(CONSISTENT);
            assert_eq!(
                scored.get(index).expect("one score per row").to_bits(),
                single.to_bits(),
                "{name} row {index}: float features batch differs"
            );
        }
    }
    let mut flat = Vec::new();
    batch.predict_vector_many_features(&features, &mut flat).expect("feature rows are valid");
    for (index, row) in features.iter().enumerate() {
        let single = model.predict_vector_features(row).expect(CONSISTENT);
        let start = index * model.dimension();
        let end = start + model.dimension();
        let slice = flat.get(start..end).expect("the flat vector is row-major");
        assert_bits(name, "float features vector batch", &single, slice);
    }
}

fn check_mixed(name: &str, model: &Model, batch: &mut Batch<'_>, rows: &[Vec<RowValue>]) {
    let source: Vec<Features> = rows.iter().map(|row| features(row)).collect();
    let mut scores = Vec::new();
    let mut flat = Vec::new();
    if model.dimension() == 1 {
        batch.predict_many_features(&source, &mut scores).expect("batch rows are valid");
        assert_eq!(scores.len(), source.len(), "{name}: one score per row");
        for (index, row) in source.iter().enumerate() {
            let single = model.predict_features(row).expect(CONSISTENT);
            assert_eq!(
                scores.get(index).expect("one score per row").to_bits(),
                single.to_bits(),
                "{name} row {index}: scalar features batch differs"
            );
        }
        let legacy = model.predict_many_features(&source).expect("legacy batch rows are valid");
        assert_bits(name, "legacy scalar features batch", &legacy, &scores);
    } else {
        let error = batch
            .predict_many_features(&source, &mut scores)
            .expect_err("a vector model has no scalar batch");
        assert!(
            matches!(error, Error::Shape(ShapeError::ScalarOutput { dimension })
                if dimension == model.dimension()),
            "{name}: scalar features batch on a vector model"
        );
    }
    batch.predict_vector_many_features(&source, &mut flat).expect("vector batch rows are valid");
    assert_eq!(flat.len(), source.len() * model.dimension(), "{name}: flat vector length");
    for (index, row) in source.iter().enumerate() {
        let single = model.predict_vector_features(row).expect(CONSISTENT);
        for (value_index, expected) in single.iter().enumerate() {
            let actual = flat
                .get(index * model.dimension() + value_index)
                .copied()
                .expect("the flat vector is row-major");
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "{name} row {index} value {value_index}: vector features batch differs"
            );
        }
    }
    let legacy =
        model.predict_vector_many_features(&source).expect("legacy vector features batch is valid");
    for (index, row) in legacy.iter().enumerate() {
        let start = index * model.dimension();
        let end = start + model.dimension();
        let slice = flat.get(start..end).expect("the flat vector is row-major");
        assert_bits(name, "legacy vector features batch", row, slice);
    }
}

fn assert_bits(name: &str, label: &str, left: &[f64], right: &[f64]) {
    assert_eq!(left.len(), right.len(), "{name}: {label} length");
    for (index, (actual, expected)) in left.iter().zip(right).enumerate() {
        assert_eq!(actual.to_bits(), expected.to_bits(), "{name}: {label} value {index} differs");
    }
}

#[test]
fn the_dispatch_threshold_keeps_bits_identical() {
    for case in ["float-deep", "cat-ctr", "multiclass-ovr", "many-trees"] {
        let directory = support::corpus::corpus_root().join(case);
        let model = Model::from_path(directory.join("model.cbm")).expect("corpus model loads");
        let rows = read_rows(&directory.join("rows.tsv"), model.features().kinds());
        let lengths: &[usize] =
            if case == "many-trees" { &[1, 63, 64, 65, 130, 1000] } else { &[1, 63, 64, 65, 130] };
        for length in lengths {
            compare_repeated(case, &model, &rows, *length);
        }
    }
}

fn compare_repeated(name: &str, model: &Model, rows: &[Vec<RowValue>], length: usize) {
    let repeated: Vec<&Vec<RowValue>> =
        (0..length).map(|index| rows.get(index % rows.len()).expect("row index")).collect();
    if model.features().has_categories() || model.features().has_text() {
        let source: Vec<Features> = repeated.iter().map(|row| features(row)).collect();
        if model.dimension() == 1 {
            let scored = model.predict_many_features(&source).expect("batch rows are valid");
            for (index, row) in source.iter().enumerate() {
                let single = model.predict_features(row).expect(CONSISTENT);
                assert_eq!(
                    scored.get(index).expect("one score per row").to_bits(),
                    single.to_bits(),
                    "{name} {length} rows, row {index}: threshold changed a score"
                );
            }
        }
        let flat =
            model.predict_vector_many_features(&source).expect("vector batch rows are valid");
        for (index, row) in source.iter().enumerate() {
            let single = model.predict_vector_features(row).expect(CONSISTENT);
            let slice = flat.get(index).expect("one vector per row").as_slice();
            assert_bits(name, "threshold vector batch", &single, slice);
        }
    } else {
        let source: Vec<Vec<f64>> = repeated.iter().map(|row| floats(row)).collect();
        let refs: Vec<&[f64]> = source.iter().map(Vec::as_slice).collect();
        if model.dimension() == 1 {
            let scored = model.predict_many(&refs).expect("batch rows are valid");
            for (index, row) in source.iter().enumerate() {
                let single = model.predict(row).expect(CONSISTENT);
                assert_eq!(
                    scored.get(index).expect("one score per row").to_bits(),
                    single.to_bits(),
                    "{name} {length} rows, row {index}: threshold changed a score"
                );
            }
        }
        let flat = model.predict_vector_many(&refs).expect("vector batch rows are valid");
        for (index, row) in source.iter().enumerate() {
            let single = model.predict_vector(row).expect(CONSISTENT);
            let slice = flat.get(index).expect("one vector per row").as_slice();
            assert_bits(name, "threshold vector batch", &single, slice);
        }
    }
}

#[test]
fn a_bad_row_reports_the_same_error_as_a_single_call() {
    let directory = support::corpus::corpus_root().join("cat-ctr");
    let model = Model::from_path(directory.join("model.cbm")).expect("corpus model loads");
    let rows = read_rows(&directory.join("rows.tsv"), model.features().kinds());
    let mut batch = model.batch().expect("the plan builds");
    let mut source: Vec<Features> = rows.iter().take(3).map(|row| features(row)).collect();
    let good = model.predict_features(&source.get(1).expect("three rows").clone());
    assert!(good.is_ok(), "the fixture row is valid");
    source.insert(1, Features::new());
    let mut scores = Vec::new();
    let error = batch.predict_many_features(&source, &mut scores).expect_err("the short row fails");
    let single = model.predict_features(&Features::new()).expect_err("the short row fails");
    assert_eq!(format!("{error}"), format!("{single}"), "the batch reports the single-row error");
}
