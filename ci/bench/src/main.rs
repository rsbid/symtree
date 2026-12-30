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

use symtree::{Batch, Model, Scorer};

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
    let found = corpus::discover(&args)?;

    let mut measurements = Vec::with_capacity(found.len());
    for item in found {
        let load_ms = measure_load(&item, &args)?;
        let model = Model::from_path(&item.model_path)?;
        let case = corpus::open(item, &model)?;
        let measurement = measure_case(&case, &model, &args, load_ms)?;
        measurements.push(measurement);
        if args.format == Format::Table {
            eprintln!("measured {}", case.name);
        }
    }
    report::write(&measurements, args.format)?;
    Ok(())
}

fn measure_case(
    case: &Case,
    model: &Model,
    args: &Args,
    load_ms: f64,
) -> Result<Measurement, Box<dyn std::error::Error>> {
    let context = RunContext { case, args, model, load_ms };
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

fn measure_load(found: &corpus::Found, args: &Args) -> Result<f64, Box<dyn std::error::Error>> {
    let mut loads = Vec::with_capacity(args.reps);
    for _ in 0..args.reps {
        let start = Instant::now();
        let (loaded, _snapshot) = alloc::measure(|| Model::from_path(&found.model_path));
        drop(loaded?);
        loads.push(start.elapsed().as_secs_f64() * 1e3);
    }
    stats::median(&loads).ok_or_else(|| "no load samples".into())
}

/// The prediction call under test.
///
/// A one-value model uses the scalar API; a multiclass model uses the vector
/// API and the absolute value of every output is summed into the checksum (the
/// classes of one row can sum to zero). The vector path allocates its result
/// vector by design, which the allocation column reports.
enum Scores<'model> {
    Scalar(Scorer<'model>),
    Vector(Scorer<'model>),
}

impl<'model> Scores<'model> {
    fn for_model(model: &'model Model) -> Result<Self, symtree::Error> {
        let scorer = model.scorer()?;
        Ok(if model.dimension() == 1 { Self::Scalar(scorer) } else { Self::Vector(scorer) })
    }

    fn float(&mut self, row: &[f64]) -> Result<f64, symtree::Error> {
        match self {
            Self::Scalar(scorer) => scorer.predict(row),
            Self::Vector(scorer) => Ok(scorer.predict_vector(row)?.iter().map(|v| v.abs()).sum()),
        }
    }

    fn mixed(&mut self, row: &symtree::Features) -> Result<f64, symtree::Error> {
        match self {
            Self::Scalar(scorer) => scorer.predict_features(row),
            Self::Vector(scorer) => {
                Ok(scorer.predict_vector_features(row)?.iter().map(|v| v.abs()).sum())
            }
        }
    }

    /// The batch call under test: the reusable [`Batch`] writes into a caller
    /// buffer, so a steady call allocates nothing.
    fn float_many_into(
        &self,
        batch: &mut Batch<'_>,
        rows: &[&[f64]],
        flat: &mut Vec<f64>,
    ) -> Result<f64, symtree::Error> {
        match self {
            Self::Scalar(_scorer) => {
                batch.predict_many(rows, flat)?;
                Ok(flat.iter().sum())
            }
            Self::Vector(_scorer) => {
                batch.predict_vector_many(rows, flat)?;
                Ok(flat.iter().map(|value| value.abs()).sum())
            }
        }
    }

    fn mixed_many_into(
        &self,
        batch: &mut Batch<'_>,
        rows: &[symtree::Features],
        flat: &mut Vec<f64>,
    ) -> Result<f64, symtree::Error> {
        match self {
            Self::Scalar(_scorer) => {
                batch.predict_many_features(rows, flat)?;
                Ok(flat.iter().sum())
            }
            Self::Vector(_scorer) => {
                batch.predict_vector_many_features(rows, flat)?;
                Ok(flat.iter().map(|value| value.abs()).sum())
            }
        }
    }
}

fn measure_float(
    context: &RunContext<'_>,
    source: &[Vec<f64>],
) -> Result<Measurement, Box<dyn std::error::Error>> {
    let args = context.args;
    let mut scores = Scores::for_model(context.model)?;
    let rows = corpus::materialize(source, args.rows);
    let refs: Vec<&[f64]> = rows.iter().map(Vec::as_slice).collect();
    let first = refs.first().copied().ok_or("a benchmark case must have at least one row")?;
    let warm_rows = (rows.len() * args.warmup_percent / 100).max(1);
    let warm = refs.get(..warm_rows).ok_or("warmup exceeds the batch")?;
    let mut batch = context.model.batch()?;
    let mut flat = Vec::new();

    let mut checksum = 0.0;
    for _ in 0..2 {
        for row in warm {
            checksum += scores.float(row)?;
        }
    }

    let mut per_row = Vec::with_capacity(args.reps);
    for _ in 0..args.reps {
        let start = Instant::now();
        let mut local = 0.0;
        for row in &refs {
            local += scores.float(row)?;
        }
        per_row.push(nanoseconds_per_row(start.elapsed(), rows.len()));
        checksum += local;
    }

    for _ in 0..2 {
        checksum += scores.float_many_into(&mut batch, warm, &mut flat)?;
    }

    let mut batch_samples = Vec::with_capacity(args.reps);
    for _ in 0..args.reps {
        let start = Instant::now();
        let sum = scores.float_many_into(&mut batch, &refs, &mut flat)?;
        batch_samples.push(nanoseconds_per_row(start.elapsed(), rows.len()));
        checksum += sum;
    }

    let (single, predict_allocations) = alloc::measure(|| scores.float(first));
    checksum += single?;
    let (all, batch_allocations) =
        alloc::measure(|| scores.float_many_into(&mut batch, &refs, &mut flat));
    checksum += all?;
    measurement(
        context.case,
        rows.len(),
        context.load_ms,
        Samples { per_row, batch: batch_samples, predict_allocations, batch_allocations, checksum },
    )
}

fn measure_mixed(
    context: &RunContext<'_>,
    source: &[symtree::Features],
) -> Result<Measurement, Box<dyn std::error::Error>> {
    let args = context.args;
    let mut scores = Scores::for_model(context.model)?;
    let rows = corpus::materialize(source, args.rows);
    let first = rows.first().ok_or("a benchmark case must have at least one row")?;
    let warm_rows = (rows.len() * args.warmup_percent / 100).max(1);
    let warm = rows.get(..warm_rows).ok_or("warmup exceeds the batch")?;
    let mut batch = context.model.batch()?;
    let mut flat = Vec::new();

    let mut checksum = 0.0;
    for _ in 0..2 {
        for row in warm {
            checksum += scores.mixed(row)?;
        }
    }

    let mut per_row = Vec::with_capacity(args.reps);
    for _ in 0..args.reps {
        let start = Instant::now();
        let mut local = 0.0;
        for row in &rows {
            local += scores.mixed(row)?;
        }
        per_row.push(nanoseconds_per_row(start.elapsed(), rows.len()));
        checksum += local;
    }

    for _ in 0..2 {
        checksum += scores.mixed_many_into(&mut batch, warm, &mut flat)?;
    }

    let mut batch_samples = Vec::with_capacity(args.reps);
    for _ in 0..args.reps {
        let start = Instant::now();
        let sum = scores.mixed_many_into(&mut batch, &rows, &mut flat)?;
        batch_samples.push(nanoseconds_per_row(start.elapsed(), rows.len()));
        checksum += sum;
    }

    let (single, predict_allocations) = alloc::measure(|| scores.mixed(first));
    checksum += single?;
    let (all, batch_allocations) =
        alloc::measure(|| scores.mixed_many_into(&mut batch, &rows, &mut flat));
    checksum += all?;
    measurement(
        context.case,
        rows.len(),
        context.load_ms,
        Samples { per_row, batch: batch_samples, predict_allocations, batch_allocations, checksum },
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
        per_row_min_ns: stats::minimum(&samples.per_row).ok_or("no per-row samples")?,
        per_row_max_ns: stats::maximum(&samples.per_row).ok_or("no per-row samples")?,
        per_row_samples_ns: samples.per_row,
        batch_min_ns: stats::minimum(&samples.batch).ok_or("no batch samples")?,
        batch_max_ns: stats::maximum(&samples.batch).ok_or("no batch samples")?,
        batch_samples_ns: samples.batch,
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

#[cfg(test)]
mod tests {
    #![expect(clippy::expect_used, reason = "in tests a panic is a failed test")]

    use std::path::Path;

    use symtree::Model;

    use super::Scores;

    fn model(name: &str) -> Model {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../corpus/v1")
            .join(name)
            .join("model.cbm");
        Model::from_path(path).expect("the corpus model loads")
    }

    #[test]
    fn a_scalar_model_keeps_the_scalar_path() {
        let model = model("float-shallow");
        assert!(matches!(Scores::for_model(&model).expect("the scorer builds"), Scores::Scalar(_)));
    }

    #[test]
    fn a_multiclass_model_is_scored_through_the_vector_api() {
        let model = model("multiclass");
        let mut scores = Scores::for_model(&model).expect("the scorer builds");
        assert!(matches!(scores, Scores::Vector(_)));
        let row = [0.0_f64, 0.0, 0.0, 0.0, 0.0];
        let expected: f64 =
            model.predict_vector(&row).expect("the row scores").iter().map(|v| v.abs()).sum();
        assert_eq!(
            scores.float(&row).expect("the row scores").to_bits(),
            expected.to_bits(),
            "the single row sums every class"
        );
        let rows = [row.as_slice()];
        let expected: f64 = model
            .predict_vector_many(&rows)
            .expect("the rows score")
            .iter()
            .flatten()
            .map(|v| v.abs())
            .sum();
        let mut batch = model.batch().expect("the plan builds");
        let mut flat = Vec::new();
        assert_eq!(
            scores.float_many_into(&mut batch, &rows, &mut flat).expect("the rows score").to_bits(),
            expected.to_bits(),
            "the batch sums every class"
        );
    }
}
