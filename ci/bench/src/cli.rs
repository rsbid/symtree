//! Command-line parsing without a dependency.
//!
//! The benchmark is deliberately dependency-free apart from the core crate:
//! the same rule that keeps the product graph small keeps the measurement
//! harness reproducible on a bare toolchain.

use std::path::PathBuf;

/// How many rows one timed run scores.
pub const DEFAULT_ROWS: usize = 100_000;
/// How many timed runs are taken per mode.
pub const DEFAULT_REPS: usize = 5;
/// Share of the batch used for warmup, in percent.
pub const DEFAULT_WARMUP_PERCENT: usize = 10;

/// Output format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// Human-readable aligned table.
    Table,
    /// Tab-separated values, one row per case; meant for comparison scripts.
    Tsv,
}

/// Parsed benchmark options.
#[derive(Debug)]
pub struct Args {
    /// Directory with the corpus cases.
    pub corpus: PathBuf,
    /// Number of rows in one timed run.
    pub rows: usize,
    /// Number of timed runs.
    pub reps: usize,
    /// Warmup share of the batch, in percent.
    pub warmup_percent: usize,
    /// Case names to run; empty means every float case.
    pub cases: Vec<String>,
    /// Output format.
    pub format: Format,
}

impl Args {
    /// Parses the process arguments, excluding the program name.
    ///
    /// # Errors
    ///
    /// Returns a message when an option is unknown or a value is out of range.
    pub fn parse(arguments: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut parsed = Self {
            corpus: default_corpus(),
            rows: DEFAULT_ROWS,
            reps: DEFAULT_REPS,
            warmup_percent: DEFAULT_WARMUP_PERCENT,
            cases: Vec::new(),
            format: Format::Table,
        };
        let mut arguments = arguments.peekable();
        while let Some(argument) = arguments.next() {
            match argument.as_str() {
                "--corpus" => {
                    parsed.corpus = PathBuf::from(next_value(&mut arguments, "--corpus")?);
                }
                "--rows" => {
                    parsed.rows = parse_usize(&next_value(&mut arguments, "--rows")?, "--rows")?;
                }
                "--reps" => {
                    parsed.reps = parse_usize(&next_value(&mut arguments, "--reps")?, "--reps")?;
                }
                "--warmup" => {
                    parsed.warmup_percent =
                        parse_usize(&next_value(&mut arguments, "--warmup")?, "--warmup")?;
                }
                "--case" => {
                    parsed.cases.push(next_value(&mut arguments, "--case")?);
                }
                "--format" => {
                    parsed.format = parse_format(&next_value(&mut arguments, "--format")?)?;
                }
                unknown => return Err(format!("unknown argument `{unknown}`; try --help")),
            }
        }
        if parsed.rows == 0 {
            return Err("--rows must be greater than zero".to_owned());
        }
        if parsed.reps == 0 {
            return Err("--reps must be greater than zero".to_owned());
        }
        if parsed.warmup_percent > 90 {
            return Err("--warmup must be between 0 and 90 percent".to_owned());
        }
        Ok(parsed)
    }
}

fn default_corpus() -> PathBuf {
    let from_root = PathBuf::from("corpus/v1");
    if from_root.is_dir() {
        return from_root;
    }
    PathBuf::from("../../corpus/v1")
}

fn next_value(
    arguments: &mut impl Iterator<Item = String>,
    option: &str,
) -> Result<String, String> {
    arguments.next().ok_or_else(|| format!("{option} expects a value"))
}

fn parse_usize(value: &str, option: &str) -> Result<usize, String> {
    value.parse::<usize>().map_err(|_error| format!("{option} expects an integer, got `{value}`"))
}

fn parse_format(value: &str) -> Result<Format, String> {
    match value {
        "table" => Ok(Format::Table),
        "tsv" => Ok(Format::Tsv),
        other => Err(format!("--format expects `table` or `tsv`, got `{other}`")),
    }
}

/// Human-readable help text.
#[must_use]
pub fn help() -> &'static str {
    "symtree-bench: latency benchmark for the symtree core crate\n\
     \n\
     Usage: symtree-bench [options]\n\
     \n\
     Options:\n\
       --corpus DIR    corpus directory (default: corpus/v1 from the repo root)\n\
       --rows N        rows per timed run (default: 100000)\n\
       --reps N        timed runs per mode (default: 5)\n\
       --warmup PERCENT  warmup share of the batch (default: 10)\n\
       --case NAME     run only this case; repeatable\n\
       --format MODE   `table` (default) or `tsv`\n\
       -h, --help      print this help\n\
     \n\
     Float, categorical and text rows are read in the model's flat feature\n\
     order. A one-value model is timed through `predict` or\n\
     `predict_features`; a multiclass model uses `predict_vector` or\n\
     `predict_vector_features` and sums every class into the checksum.\n"
}

#[cfg(test)]
mod tests {
    use super::{Args, Format, parse_usize};

    fn parse(arguments: &[&str]) -> Result<Args, String> {
        Args::parse(arguments.iter().map(ToString::to_string))
    }

    #[test]
    fn defaults_are_a_full_run() {
        let args = parse(&[]).expect("defaults parse");
        assert_eq!(args.rows, super::DEFAULT_ROWS);
        assert_eq!(args.reps, super::DEFAULT_REPS);
        assert_eq!(args.warmup_percent, super::DEFAULT_WARMUP_PERCENT);
        assert!(args.cases.is_empty());
        assert_eq!(args.format, Format::Table);
    }

    #[test]
    fn the_default_corpus_is_a_relative_path() {
        let args = parse(&[]).expect("defaults parse");
        assert!(!args.corpus.is_absolute());
    }

    #[test]
    fn options_are_parsed() {
        let args = parse(&[
            "--rows", "10", "--reps", "2", "--warmup", "5", "--case", "a", "--case", "b",
            "--format", "tsv",
        ])
        .expect("options parse");
        assert_eq!(args.rows, 10);
        assert_eq!(args.reps, 2);
        assert_eq!(args.warmup_percent, 5);
        assert_eq!(args.cases, ["a", "b"]);
        assert_eq!(args.format, Format::Tsv);
    }

    #[test]
    fn invalid_values_are_rejected() {
        assert!(parse(&["--rows", "0"]).is_err());
        assert!(parse(&["--reps", "0"]).is_err());
        assert!(parse(&["--warmup", "91"]).is_err());
        assert!(parse(&["--format", "json"]).is_err());
        assert!(parse(&["--rows"]).is_err());
        assert!(parse(&["--unknown"]).is_err());
    }

    #[test]
    fn integer_values_report_the_option() {
        let error = parse_usize("many", "--rows").expect_err("not an integer");
        assert!(error.contains("--rows"));
    }
}
