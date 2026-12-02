//! Latency benchmark for the `symtree` core crate.
//!
//! The harness is a standalone workspace: it depends on the core by path and
//! never becomes a dependency of the product. It measures single-row and batch
//! prediction, model load time and allocation counts on the checked-in float
//! corpus, with the input rows repeated to the requested batch size.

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
use crate::corpus::Case;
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
    let rows = corpus::materialize(&case.source_rows, args.rows);
    let refs: Vec<&[f64]> = rows.iter().map(Vec::as_slice).collect();
    let first = refs.first().copied().ok_or("a benchmark case must have at least one row")?;

    let mut checksum = 0.0;
    let mut loads = Vec::with_capacity(args.reps);
    for _ in 0..args.reps {
        let start = Instant::now();
        let (loaded, _snapshot) = alloc::measure(|| Model::from_path(&case.model_path));
        let loaded = loaded?;
        loads.push(start.elapsed().as_secs_f64() * 1e3);
        checksum += loaded.trees() as f64;
    }

    let model = Model::from_path(&case.model_path)?;
    let warm_rows = (rows.len() * args.warmup_percent / 100).max(1);
    for _ in 0..2 {
        for row in refs.iter().take(warm_rows) {
            checksum += model.predict(row)?;
        }
        checksum += model.predict_many(&refs[..warm_rows])?.iter().sum::<f64>();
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

    let load_ms = stats::median(&loads).ok_or("no load samples")?;
    let per_row_ns = stats::median(&per_row).ok_or("no per-row samples")?;
    let batch_ns = stats::median(&batch).ok_or("no batch samples")?;
    let speedup = if batch_ns > 0.0 { per_row_ns / batch_ns } else { 0.0 };

    Ok(Measurement {
        implementation: "symtree".to_owned(),
        case: case.name.clone(),
        depth: case.depth,
        trees: case.trees,
        features: case.features,
        rows: rows.len(),
        load_ms,
        per_row_ns,
        per_row_p99_ns: stats::percentile(&per_row, 99).ok_or("no per-row samples")?,
        batch_ns,
        batch_p99_ns: stats::percentile(&batch, 99).ok_or("no batch samples")?,
        speedup,
        rows_per_s: if batch_ns > 0.0 { 1e9 / batch_ns } else { 0.0 },
        predict_allocations: predict_allocations.allocations,
        predict_bytes: predict_allocations.bytes,
        batch_allocations: batch_allocations.allocations,
        batch_bytes: batch_allocations.bytes,
        checksum,
    })
}

fn nanoseconds_per_row(duration: Duration, rows: usize) -> f64 {
    duration.as_secs_f64() * 1e9 / rows as f64
}
