//! The four `sym` commands and their output.
//!
//! `predict` lives in its own module; the read-only commands are small enough to
//! share this one.

use std::fmt;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use symtree::{FeatureKind, Model, NanMode};

use crate::args::{BenchArgs, Command};
use crate::error::CliError;

mod predict;

const HELP: &str = "\
sym — CatBoost model inference with symtree

Usage:
  sym predict --model PATH --input PATH [--header] [--format tsv|csv]
  sym inspect PATH
  sym hash PATH
  sym bench PATH [--rows N]

Commands:
  predict   score every input row: raw values, a tab, then probabilities
  inspect   print trees, depth, features, loss, scale and bias
  hash      print an FNV-1a fingerprint of the model file
  bench     measure model load and per-row latency

Options:
  --model PATH     CatBoost model, `.cbm` or JSON export
  --input PATH     one feature row per line
  --header         skip the first input line
  --format FORMAT  `tsv` (default) or `csv`
  --rows N         bench rows, default 100000
";

/// Run one parsed command, writing its output to `out`.
///
/// # Errors
///
/// A usage error, an unreadable file, a rejected model, a bad row or a failed
/// write is returned as [`CliError`].
pub(crate) fn run(command: Command, out: &mut impl Write) -> Result<(), CliError> {
    match command {
        Command::Help => write!(out, "{HELP}").map_err(CliError::Output),
        Command::Version => {
            writeln!(out, "sym {}", env!("CARGO_PKG_VERSION")).map_err(CliError::Output)
        }
        Command::Predict(args) => predict::predict(&args, out),
        Command::Inspect(path) => inspect(&path, out),
        Command::Hash(path) => hash(&path, out),
        Command::Bench(args) => bench(&args, out),
    }
}

fn load(path: &Path) -> Result<Model, CliError> {
    Model::from_path(path).map_err(CliError::Model)
}

fn line(out: &mut impl Write, args: fmt::Arguments<'_>) -> Result<(), CliError> {
    out.write_fmt(args).and_then(|()| out.write_all(b"\n")).map_err(CliError::Output)
}

fn inspect(path: &Path, out: &mut impl Write) -> Result<(), CliError> {
    let model = load(path)?;
    let features = model.features();
    line(out, format_args!("path: {}", path.display()))?;
    line(out, format_args!("loss: {}", model.loss().name()))?;
    line(out, format_args!("dimension: {}", model.dimension()))?;
    line(out, format_args!("trees: {}", model.trees()))?;
    line(out, format_args!("max depth: {}", model.max_depth()))?;
    let mut float = 0_usize;
    let mut categorical = 0_usize;
    let mut text = 0_usize;
    for kind in features.kinds() {
        match kind {
            FeatureKind::Float(_) => float += 1,
            FeatureKind::Category => categorical += 1,
            FeatureKind::Text => text += 1,
        }
    }
    line(
        out,
        format_args!(
            "features: {} ({float} float, {categorical} categorical, {text} text)",
            features.len()
        ),
    )?;
    for (index, kind) in features.kinds().iter().enumerate() {
        let kind = match kind {
            FeatureKind::Float(mode) => {
                format!("float nan={}", nan_mode_name(*mode))
            }
            FeatureKind::Category => "categorical".to_owned(),
            FeatureKind::Text => "text".to_owned(),
        };
        match features.name(index) {
            Some(name) => line(out, format_args!("feature {index}: {kind} {name:?}"))?,
            None => line(out, format_args!("feature {index}: {kind}"))?,
        }
    }
    line(out, format_args!("scale: {}", model.scale().get()))?;
    line(out, format_args!("bias: {}", Joined(model.bias().values())))?;
    Ok(())
}

const fn nan_mode_name(mode: NanMode) -> &'static str {
    match mode {
        NanMode::Min => "min",
        NanMode::Max => "max",
        NanMode::Forbidden => "forbidden",
    }
}

/// A comma-separated list of numbers, printed as one `Display` value.
struct Joined<'values>(&'values [f64]);

impl fmt::Display for Joined<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (index, value) in self.0.iter().enumerate() {
            if index > 0 {
                formatter.write_str(", ")?;
            }
            write!(formatter, "{value}")?;
        }
        Ok(())
    }
}

fn hash(path: &Path, out: &mut impl Write) -> Result<(), CliError> {
    let bytes =
        std::fs::read(path).map_err(|source| CliError::Io { path: path.to_path_buf(), source })?;
    line(out, format_args!("{:016x}  {}", fnv1a(&bytes), path.display()))
}

/// FNV-1a, 64 bit: a content fingerprint for comparing model files, not a
/// cryptographic digest.
fn fnv1a(bytes: &[u8]) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = OFFSET;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

fn bench(args: &BenchArgs, out: &mut impl Write) -> Result<(), CliError> {
    let load_started = Instant::now();
    let model = load(&args.model)?;
    let load = load_started.elapsed();
    let row = synthetic_row(&model);
    let predict_started = Instant::now();
    let mut checksum = 0.0_f64;
    for _ in 0..args.rows {
        let verdict = model.verdict_vector_features(&row).map_err(CliError::Model)?;
        for value in verdict.raw() {
            checksum += value.abs();
        }
    }
    let predict = predict_started.elapsed();
    // `usize` never exceeds `u128`; the fallback keeps the division defined.
    let rows = u128::try_from(args.rows).unwrap_or(1_u128);
    let per_row = predict.as_nanos() / rows;
    line(out, format_args!("model: {}", args.model.display()))?;
    line(out, format_args!("rows: {}", args.rows))?;
    line(out, format_args!("load: {:.6} s", load.as_secs_f64()))?;
    line(out, format_args!("predict: {:.6} s", predict.as_secs_f64()))?;
    line(out, format_args!("per row: {per_row} ns"))?;
    line(out, format_args!("checksum: {checksum}"))
}

/// One deterministic row that fits the model, so `bench` needs no data file.
fn synthetic_row(model: &Model) -> symtree::Features {
    let mut row = symtree::Features::new();
    for (index, kind) in model.features().kinds().iter().enumerate() {
        row = match kind {
            FeatureKind::Float(_) => row.float(u32::try_from(index % 8).map_or(0.0_f64, f64::from)),
            FeatureKind::Category => row.cat(""),
            FeatureKind::Text => row.text(""),
        };
    }
    row
}

#[cfg(test)]
mod tests {
    use super::{Joined, fnv1a};

    #[test]
    fn fnv1a_matches_the_reference_values() {
        assert_eq!(fnv1a(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a(b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a(b"foobar"), 0x8594_4171_f739_67e8);
    }

    #[test]
    fn a_vector_joins_with_a_comma() {
        assert_eq!(Joined(&[]).to_string(), "");
        assert_eq!(Joined(&[1.0_f64]).to_string(), "1");
        assert_eq!(Joined(&[1.0_f64, -2.5_f64]).to_string(), "1, -2.5");
    }
}
