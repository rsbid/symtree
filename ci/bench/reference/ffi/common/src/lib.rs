//! Shared plumbing for the FFI benchmark adapters.
//!
//! The adapters intentionally do the same work as `ci/bench/reference/capi_bench.cpp`:
//! read a corpus case, materialize `--rows` rows, measure model load, warm up, then
//! time one-row and batch prediction. Every timed mode gets two warmup passes over
//! the first `--warmup` percent of rows, and the prediction call plus the reduction
//! of its outputs into the checksum sit inside the timer.

use std::path::{Path, PathBuf};
use std::time::Instant;

/// Parsed command line.
pub struct Args {
    pub model: PathBuf,
    pub rows_file: PathBuf,
    pub case: String,
    pub depth: String,
    pub rows: usize,
    pub reps: usize,
    pub warmup_percent: usize,
}

impl Args {
    pub fn parse() -> Result<Self, Box<dyn std::error::Error>> {
        let mut args = Self {
            model: PathBuf::new(),
            rows_file: PathBuf::new(),
            case: String::from("case"),
            depth: String::from("-"),
            rows: 100_000,
            reps: 5,
            warmup_percent: 10,
        };
        let mut iter = std::env::args().skip(1);
        while let Some(flag) = iter.next() {
            let value = iter.next().ok_or_else(|| format!("{flag} needs a value"))?;
            match flag.as_str() {
                "--model" => args.model = value.into(),
                "--rows-file" => args.rows_file = value.into(),
                "--case" => args.case = value,
                "--depth" => args.depth = value,
                "--rows" => args.rows = value.parse()?,
                "--reps" => args.reps = value.parse()?,
                "--warmup" => args.warmup_percent = value.parse()?,
                other => return Err(format!("unknown argument {other}").into()),
            }
        }
        if args.model.as_os_str().is_empty() || args.rows_file.as_os_str().is_empty() {
            return Err("--model and --rows-file are required".into());
        }
        if args.rows == 0 || args.reps == 0 || args.warmup_percent > 90 {
            return Err("--rows and --reps must be positive; --warmup is 0..=90".into());
        }
        Ok(args)
    }
}

/// One corpus row split into the three C API input arrays.
pub struct Row {
    pub floats: Vec<f32>,
    pub cats: Vec<String>,
    pub texts: Vec<String>,
}

pub fn read_source(path: &Path) -> Result<Vec<Vec<String>>, Box<dyn std::error::Error>> {
    let text = std::fs::read_to_string(path)?;
    let rows: Vec<Vec<String>> =
        text.lines().map(|line| line.split('\t').map(str::to_owned).collect()).collect();
    if rows.is_empty() {
        return Err(format!("{}: no rows", path.display()).into());
    }
    Ok(rows)
}

/// Positions of categorical and text features in the flat row.
///
/// The corpus manifest records them; relying on it keeps the adapters independent
/// of any one binding crate's ability to expose feature indices.
pub fn feature_positions(
    rows_file: &Path,
) -> Result<(Vec<usize>, Vec<usize>), Box<dyn std::error::Error>> {
    let manifest =
        rows_file.parent().ok_or("rows file has no parent directory")?.join("manifest.toml");
    let text = std::fs::read_to_string(&manifest)?;
    Ok((parse_list(&text, "cat_positions")?, parse_list(&text, "text_positions")?))
}

fn parse_list(text: &str, key: &str) -> Result<Vec<usize>, Box<dyn std::error::Error>> {
    let Some(line) = text.lines().find(|line| {
        let trimmed = line.trim_start();
        trimmed.starts_with(key) && trimmed[key.len()..].trim_start().starts_with('=')
    }) else {
        // The generator omits an empty position list, so a missing key means none.
        return Ok(Vec::new());
    };
    let start = line.find('[').ok_or("position list has no '['")? + 1;
    let end = line.rfind(']').ok_or("position list has no ']'")?;
    let inner = line.get(start..end).ok_or("position list is malformed")?.trim();
    if inner.is_empty() {
        return Ok(Vec::new());
    }
    inner.split(',').map(|value| value.trim().parse::<usize>().map_err(Into::into)).collect()
}

pub fn materialize(source: &[Vec<String>], rows: usize) -> Vec<Vec<String>> {
    (0..rows).map(|index| source[index % source.len()].clone()).collect()
}

pub fn split(
    row: &[String],
    cats: &[usize],
    texts: &[usize],
) -> Result<Row, Box<dyn std::error::Error>> {
    let mut out = Row {
        floats: Vec::with_capacity(row.len().saturating_sub(cats.len() + texts.len())),
        cats: Vec::with_capacity(cats.len()),
        texts: Vec::with_capacity(texts.len()),
    };
    for (index, value) in row.iter().enumerate() {
        if cats.contains(&index) {
            out.cats.push(value.clone());
        } else if texts.contains(&index) {
            out.texts.push(value.clone());
        } else {
            out.floats.push(value.parse::<f32>()?);
        }
    }
    Ok(out)
}

pub fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    if values.len() % 2 == 1 {
        values[middle]
    } else {
        f64::midpoint(values[middle - 1], values[middle])
    }
}

pub fn percentile(values: &mut [f64], percent: usize) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(f64::total_cmp);
    let rank = (values.len() * percent).div_ceil(100).max(1);
    values[rank.min(values.len()) - 1]
}

pub fn minimum(values: &[f64]) -> f64 {
    values.iter().copied().fold(f64::INFINITY, f64::min)
}

pub fn maximum(values: &[f64]) -> f64 {
    values.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

pub fn format_samples(values: &[f64]) -> String {
    values.iter().map(|value| format!("{value:.3}")).collect::<Vec<_>>().join(";")
}

pub fn nanoseconds_per_row(elapsed: std::time::Duration, rows: usize) -> f64 {
    elapsed.as_secs_f64() * 1e9 / rows as f64
}

/// Sum a prediction for the checksum.
///
/// A one-value model keeps the signed sum every earlier run used. A multiclass
/// prediction sums absolute class values: the classes of one row are centred
/// around zero, so a signed sum would hide the work and lose precision.
pub fn sum_prediction(values: &[f64], dimension: usize) -> f64 {
    if dimension > 1 {
        values.iter().map(|value| value.abs()).sum()
    } else {
        values.iter().sum()
    }
}

pub fn measure_load(
    reps: usize,
    mut load: impl FnMut() -> Result<(), Box<dyn std::error::Error>>,
) -> Result<f64, Box<dyn std::error::Error>> {
    let mut samples = Vec::with_capacity(reps);
    for _ in 0..reps {
        let start = Instant::now();
        load()?;
        samples.push(start.elapsed().as_secs_f64() * 1e3);
    }
    Ok(median(&mut samples))
}

pub struct Timing {
    pub per_row: Vec<f64>,
    pub batch: Vec<f64>,
    pub checksum: f64,
}

pub fn print_row(
    implementation: &str,
    args: &Args,
    trees: usize,
    features: usize,
    load_ms: f64,
    mut timing: Timing,
) {
    let per_row_samples = format_samples(&timing.per_row);
    let batch_samples = format_samples(&timing.batch);
    let per_row_min = minimum(&timing.per_row);
    let per_row_max = maximum(&timing.per_row);
    let batch_min = minimum(&timing.batch);
    let batch_max = maximum(&timing.batch);
    let per_row = median(&mut timing.per_row);
    let per_row_p99 = percentile(&mut timing.per_row, 99);
    let batch = median(&mut timing.batch);
    let batch_p99 = percentile(&mut timing.batch, 99);
    let speedup = if batch > 0.0 { per_row / batch } else { 0.0 };
    let rows_per_s = if batch > 0.0 { 1e9 / batch } else { 0.0 };
    println!(
        "{implementation}\t{}\t{}\t{trees}\t{features}\t{}\t{load_ms:.3}\t{per_row:.3}\t{per_row_p99:.3}\t{batch:.3}\t{batch_p99:.3}\t{speedup:.3}\t{rows_per_s:.0}\t-\t-\t-\t-\t{per_row_min:.3}\t{per_row_max:.3}\t{per_row_samples}\t{batch_min:.3}\t{batch_max:.3}\t{batch_samples}\t{:.12}",
        args.case,
        args.depth,
        args.rows,
        timing.checksum,
    );
}
