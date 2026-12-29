//! Benchmark adapter for the `catboost-rs` 0.1.8 wrapper (CatBoost C API).
//!
//! The wrapper has no text-feature entry point, so text cases are rejected by
//! construction; the corpus manifest tells us whether the case has text.

use std::time::Instant;

use catboost_rs::Model;
use ffi_bench_common as common;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = common::Args::parse()?;
    let (cats, texts) = common::feature_positions(&args.rows_file)?;
    if !texts.is_empty() {
        return Err("catboost-rs does not support text features".into());
    }
    let source = common::read_source(&args.rows_file)?;
    let rows = common::materialize(&source, args.rows);
    let prepared: Vec<common::Row> =
        rows.iter().map(|row| common::split(row, &cats, &texts)).collect::<Result<_, _>>()?;

    let load_ms = common::measure_load(args.reps, || {
        let model = Model::load(&args.model)?;
        std::hint::black_box(model.get_tree_count());
        Ok(())
    })?;
    let model = Model::load(&args.model)?;
    if model.get_dimensions_count() != 1 {
        return Err(
            "catboost-rs returns one value per row; a multiclass model is not supported".into()
        );
    }
    let trees = model.get_tree_count();
    let features = model.get_float_features_count() + model.get_cat_features_count();

    let warm_count = (args.rows * args.warmup_percent / 100).max(1);
    let warm = prepared.get(..warm_count).ok_or("warmup exceeds the batch")?;
    let mut checksum = 0.0;
    for _ in 0..2 {
        for row in warm {
            let prediction =
                model.calc_model_prediction(vec![row.floats.clone()], vec![row.cats.clone()])?;
            checksum += prediction.first().copied().ok_or("empty prediction")?;
        }
    }

    let mut per_row = Vec::with_capacity(args.reps);
    for _ in 0..args.reps {
        let mut floats: Vec<Vec<f32>> = prepared.iter().map(|row| row.floats.clone()).collect();
        let mut cats: Vec<Vec<String>> = prepared.iter().map(|row| row.cats.clone()).collect();
        let start = Instant::now();
        let mut local = 0.0;
        for index in 0..prepared.len() {
            let float_row = std::mem::take(&mut floats[index]);
            let cat_row = std::mem::take(&mut cats[index]);
            let prediction = model.calc_model_prediction(vec![float_row], vec![cat_row])?;
            local += prediction.first().copied().ok_or("empty prediction")?;
        }
        per_row.push(common::nanoseconds_per_row(start.elapsed(), prepared.len()));
        checksum += local;
    }

    for _ in 0..2 {
        let floats: Vec<Vec<f32>> = warm.iter().map(|row| row.floats.clone()).collect();
        let cats: Vec<Vec<String>> = warm.iter().map(|row| row.cats.clone()).collect();
        checksum += model.calc_model_prediction(floats, cats)?.iter().sum::<f64>();
    }

    let mut batch = Vec::with_capacity(args.reps);
    for _ in 0..args.reps {
        let floats: Vec<Vec<f32>> = prepared.iter().map(|row| row.floats.clone()).collect();
        let cats: Vec<Vec<String>> = prepared.iter().map(|row| row.cats.clone()).collect();
        let start = Instant::now();
        let prediction = model.calc_model_prediction(floats, cats)?;
        checksum += prediction.iter().sum::<f64>();
        batch.push(common::nanoseconds_per_row(start.elapsed(), prepared.len()));
    }

    common::print_row(
        "catboost-rs",
        &args,
        trees,
        features,
        load_ms,
        common::Timing { per_row, batch, checksum },
    );
    Ok(())
}
