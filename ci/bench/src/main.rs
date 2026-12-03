//! Latency benchmark for the `symtree` core crate.
//!
//! The harness is a standalone workspace: it depends on the core by path and
//! never becomes a dependency of the product. It measures single-row and batch
//! prediction, model load time and allocation counts on the checked-in corpus,
//! with the input rows repeated to the requested batch size.

mod alloc;
mod cli;
mod corpus;
mod report;
mod stats;

use std::io::Write;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use symtree::Model;

use crate::cli::{Args, Format};
use crate::corpus::{Case, SourceRows};
use crate::report::Measurement;

#[global_allocator]
static GLOBAL: alloc::Counting = alloc::Counting;

fn main() -> ExitCode {
    match run(std::env::args().skip(1)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            let _ = writeln!(std::io::stderr().lock(), "symtree-bench: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(arguments: impl Iterator<Item = String>) -> Result<(), Box<dyn std::error::Error>> {
    let arguments: Vec<String> = arguments.collect();
    if arguments.iter().any(|argument| argument == "-h" || argument == "--help") {
        let stdout = std::io::stdout();
        let mut output = stdout.lock();
        output.write_all(cli::help().as_bytes())?;
        return Ok(());
    }
    let args = Args::parse(arguments.into_iter())?;
    let cases = corpus::discover(&args)?;

    let mut measurements = Vec::with_capacity(cases.len());
    for case in &cases {
        let measurement = measure_case(case, &args)?;
        measurements.push(measurement);
        if args.format == Format::Table {
            eprintln!("measured {}", case.name);
        }
    }
    report::write(&measurements, args.format)?;
    Ok(())
}

fn measure_case(case: &Case, args: &Args) -> Result<Measurement, Box<dyn std::error::Error>> {
    let (model, load_ms) = load_model(case, args)?;
    let context = RunContext { case, args, model: &model, load_ms };
    match &case.source {
        SourceRows::Float(source) => measure_float(&context, source),
        SourceRows::Mixed(source) => measure_mixed(&context, source),
    }
}

struct RunContext<'run> {
    case: &'run Case,
    args: &'run Args,
    model: &'run Model,
    load_ms: f64,
}

fn load_model(case: &Case, args: &Args) -> Result<(Model, f64), Box<dyn std::error::Error>> {
    let mut loads = Vec::with_capacity(args.reps);
    for _ in 0..args.reps {
        let start = Instant::now();
        let (loaded, _snapshot) = alloc::measure(|| Model::from_path(&case.model_path));
        drop(loaded?);
        loads.push(start.elapsed().as_secs_f64() * 1e3);
    }
    let model = Model::from_path(&case.model_path)?;
    let load_ms = stats::median(&loads).ok_or("no load samples")?;
    Ok((model, load_ms))
}

fn measure_float(
    context: &RunContext<'_>,
    source: &[Vec<f64>],
) -> Result<Measurement, Box<dyn std::error::Error>> {
    let args = context.args;
    let model = context.model;
    let rows = corpus::materialize(source, args.rows);
    let refs: Vec<&[f64]> = rows.iter().map(Vec::as_slice).collect();
    let first = refs.first().copied().ok_or("a benchmark case must have at least one row")?;
    let warm_rows = (rows.len() * args.warmup_percent / 100).max(1);
    let warm = refs.get(..warm_rows).ok_or("warmup exceeds the batch")?;

    let mut checksum = 0.0;
    for _ in 0..2 {
        for row in warm {
            checksum += model.predict(row)?;
        }
        checksum += model.predict_many(warm)?.iter().sum::<f64>();
    }

    let mut per_row = Vec::with_capacity(args.reps);
    for _ in 0..args.reps {
        let start = Instant::now();
        let mut local = 0.0;
        for row in &refs {
            local += model.predict(row)?;
        }
        per_row.push(nanoseconds_per_row(start.elapsed(), rows.len()));
        checksum += local;
    }

    let mut batch = Vec::with_capacity(args.reps);
    for _ in 0..args.reps {
        let start = Instant::now();
        let scores = model.predict_many(&refs)?;
        batch.push(nanoseconds_per_row(start.elapsed(), rows.len()));
        checksum += scores.iter().sum::<f64>();
    }

    let (single, predict_allocations) = alloc::measure(|| model.predict(first));
    checksum += single?;
    let (all, batch_allocations) = alloc::measure(|| model.predict_many(&refs));
    checksum += all?.iter().sum::<f64>();
    measurement(
        context.case,
        rows.len(),
        context.load_ms,
        Samples { per_row, batch, predict_allocations, batch_allocations, checksum },
    )
}

fn measure_mixed(
    context: &RunContext<'_>,
    source: &[symtree::Features],
) -> Result<Measurement, Box<dyn std::error::Error>> {
    let args = context.args;
    let model = context.model;
    let rows = corpus::materialize(source, args.rows);
    let first = rows.first().ok_or("a benchmark case must have at least one row")?;
    let warm_rows = (rows.len() * args.warmup_percent / 100).max(1);
    let warm = rows.get(..warm_rows).ok_or("warmup exceeds the batch")?;

    let mut checksum = 0.0;
    for _ in 0..2 {
        for row in warm {
            checksum += model.predict_features(row)?;
        }
        checksum += model.predict_many_features(warm)?.iter().sum::<f64>();
    }

    let mut per_row = Vec::with_capacity(args.reps);
    for _ in 0..args.reps {
        let start = Instant::now();
        let mut local = 0.0;
        for row in &rows {
            local += model.predict_features(row)?;
        }
        per_row.push(nanoseconds_per_row(start.elapsed(), rows.len()));
        checksum += local;
    }

    let mut batch = Vec::with_capacity(args.reps);
    for _ in 0..args.reps {
        let start = Instant::now();
        let scores = model.predict_many_features(&rows)?;
        batch.push(nanoseconds_per_row(start.elapsed(), rows.len()));
        checksum += scores.iter().sum::<f64>();
    }

    let (single, predict_allocations) = alloc::measure(|| model.predict_features(first));
    checksum += single?;
    let (all, batch_allocations) = alloc::measure(|| model.predict_many_features(&rows));
    checksum += all?.iter().sum::<f64>();
    measurement(
        context.case,
        rows.len(),
        context.load_ms,
        Samples { per_row, batch, predict_allocations, batch_allocations, checksum },
    )
}

struct Samples {
    per_row: Vec<f64>,
    batch: Vec<f64>,
    predict_allocations: alloc::Snapshot,
    batch_allocations: alloc::Snapshot,
    checksum: f64,
}

fn measurement(
    case: &Case,
    rows: usize,
    load_ms: f64,
    samples: Samples,
) -> Result<Measurement, Box<dyn std::error::Error>> {
    let per_row_ns = stats::median(&samples.per_row).ok_or("no per-row samples")?;
    let batch_ns = stats::median(&samples.batch).ok_or("no batch samples")?;
    let speedup = if batch_ns > 0.0 { per_row_ns / batch_ns } else { 0.0 };
    Ok(Measurement {
        implementation: "symtree".to_owned(),
        case: case.name.clone(),
        depth: case.depth,
        trees: case.trees,
        features: case.features,
        rows,
        load_ms,
        per_row_ns,
        per_row_p99_ns: stats::percentile(&samples.per_row, 99).ok_or("no per-row samples")?,
        batch_ns,
        batch_p99_ns: stats::percentile(&samples.batch, 99).ok_or("no batch samples")?,
        speedup,
        rows_per_s: if batch_ns > 0.0 { 1e9 / batch_ns } else { 0.0 },
        predict_allocations: samples.predict_allocations.allocations,
        predict_bytes: samples.predict_allocations.bytes,
        batch_allocations: samples.batch_allocations.allocations,
        batch_bytes: samples.batch_allocations.bytes,
        checksum: samples.checksum,
    })
}

fn nanoseconds_per_row(duration: Duration, rows: usize) -> f64 {
    duration.as_secs_f64() * 1e9 / rows as f64
}
