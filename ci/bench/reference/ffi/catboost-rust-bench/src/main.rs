//! Benchmark adapter for the crates.io `catboost-rust` 0.4.0 wrapper.
//!
//! Unlike the two older wrappers this one has a text entry point, so it can run
//! every corpus case. Inputs are prepared before the timer; the call still hashes
//! categories and tokenizes text inside the CatBoost C API, as the product does.

use std::ffi::{CStr, CString};
use std::time::Instant;

use catboost_rust::{Model, ObjectsOrderFeatures};
use ffi_bench_common as common;

type Features<'a> = ObjectsOrderFeatures<
    &'a [Vec<f32>],
    &'a [Vec<&'a str>],
    &'a [Vec<&'a CStr>],
    &'a [Vec<Vec<f32>>],
>;

fn object_features<'a>(
    floats: &'a [Vec<f32>],
    cats: &'a [Vec<&'a str>],
    texts: &'a [Vec<&'a CStr>],
) -> Features<'a> {
    ObjectsOrderFeatures {
        float_features: floats,
        cat_features: cats,
        text_features: texts,
        embedding_features: &[],
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = common::Args::parse()?;
    let (cats, texts) = common::feature_positions(&args.rows_file)?;
    let source = common::read_source(&args.rows_file)?;
    let rows = common::materialize(&source, args.rows);
    let prepared: Vec<common::Row> = rows
        .iter()
        .map(|row| common::split(row, &cats, &texts))
        .collect::<Result<_, _>>()?;

    let load_ms = common::measure_load(args.reps, || {
        let model = Model::load(&args.model)?;
        std::hint::black_box(model.get_tree_count());
        Ok(())
    })?;
    let model = Model::load(&args.model)?;
    let trees = model.get_tree_count();
    let features = model.get_float_features_count()
        + model.get_cat_features_count()
        + model.get_text_features_count();

    let float_rows: Vec<Vec<f32>> = prepared.iter().map(|row| row.floats.clone()).collect();
    let cat_rows: Vec<Vec<&str>> = prepared
        .iter()
        .map(|row| row.cats.iter().map(String::as_str).collect())
        .collect();
    let text_storage: Vec<Vec<CString>> = prepared
        .iter()
        .map(|row| {
            row.texts
                .iter()
                .map(|text| CString::new(text.as_str()))
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    let text_rows: Vec<Vec<&CStr>> = text_storage
        .iter()
        .map(|row| row.iter().map(CString::as_c_str).collect())
        .collect();

    let warm_count = (args.rows * args.warmup_percent / 100).max(1);
    let mut checksum = 0.0;
    for _ in 0..2 {
        let prediction = model.predict(object_features(
            &float_rows[..warm_count],
            &cat_rows[..warm_count],
            &text_rows[..warm_count],
        ))?;
        checksum += prediction.iter().sum::<f64>();
        for index in 0..warm_count {
            let prediction = model.predict(object_features(
                &float_rows[index..=index],
                &cat_rows[index..=index],
                &text_rows[index..=index],
            ))?;
            checksum += prediction.first().copied().ok_or("empty prediction")?;
        }
    }

    let mut per_row = Vec::with_capacity(args.reps);
    for _ in 0..args.reps {
        let start = Instant::now();
        let mut local = 0.0;
        for index in 0..prepared.len() {
            let prediction = model.predict(object_features(
                &float_rows[index..=index],
                &cat_rows[index..=index],
                &text_rows[index..=index],
            ))?;
            local += prediction.first().copied().ok_or("empty prediction")?;
        }
        per_row.push(common::nanoseconds_per_row(start.elapsed(), prepared.len()));
        checksum += local;
    }

    let mut batch = Vec::with_capacity(args.reps);
    for _ in 0..args.reps {
        let start = Instant::now();
        let prediction = model.predict(object_features(&float_rows, &cat_rows, &text_rows))?;
        batch.push(common::nanoseconds_per_row(start.elapsed(), prepared.len()));
        checksum += prediction.iter().sum::<f64>();
    }

    common::print_row(
        "catboost-rust",
        &args,
        trees,
        features,
        load_ms,
        common::Timing {
            per_row,
            batch,
            checksum,
        },
    );
    Ok(())
}
