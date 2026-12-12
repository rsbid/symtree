//! Command-line parsing for `sym`.
//!
//! Parsing is hand-written: the binary has no dependencies, and four commands
//! with a handful of flags do not justify one. Every unknown flag or missing
//! value is a usage error, never a silent default.

use std::ffi::OsString;
use std::path::PathBuf;

use crate::error::CliError;

/// One parsed invocation.
pub(crate) enum Command {
    /// Print the usage text.
    Help,
    /// Print the binary version.
    Version,
    /// Score every row of a file.
    Predict(PredictArgs),
    /// Print the structure of a model.
    Inspect(PathBuf),
    /// Print a content fingerprint of a model file.
    Hash(PathBuf),
    /// Measure model load and per-row latency.
    Bench(BenchArgs),
}

/// How `predict` splits one input row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Format {
    /// Tab-separated fields, no quoting.
    Tsv,
    /// Comma-separated fields with RFC 4180 quoting on one line.
    Csv,
}

/// The `predict` operands.
pub(crate) struct PredictArgs {
    pub(crate) model: PathBuf,
    pub(crate) input: PathBuf,
    pub(crate) header: bool,
    pub(crate) format: Format,
}

/// The `bench` operands.
pub(crate) struct BenchArgs {
    pub(crate) model: PathBuf,
    pub(crate) rows: usize,
}

/// The default row count for `bench`.
const DEFAULT_BENCH_ROWS: usize = 100_000;

/// Parse the arguments after the program name.
///
/// # Errors
///
/// Returns [`CliError::Usage`] for an unknown command, an unknown flag, a
/// missing value or a value of the wrong shape.
pub(crate) fn parse(args: Vec<OsString>) -> Result<Command, CliError> {
    let mut args = args.into_iter().skip(1);
    let Some(command) = args.next() else {
        return Ok(Command::Help);
    };
    let Some(name) = command.to_str() else {
        return Err(CliError::Usage("the command name is not valid UTF-8".to_owned()));
    };
    match name {
        "-h" | "--help" | "help" => Ok(Command::Help),
        "-V" | "--version" | "version" => Ok(Command::Version),
        "predict" => parse_predict(args),
        "inspect" => Ok(Command::Inspect(single_path(args, "inspect")?)),
        "hash" => Ok(Command::Hash(single_path(args, "hash")?)),
        "bench" => parse_bench(args),
        other => Err(CliError::Usage(format!("unknown command `{other}`; run `sym --help`"))),
    }
}

fn parse_predict(mut args: impl Iterator<Item = OsString>) -> Result<Command, CliError> {
    let mut model = None;
    let mut input = None;
    let mut header = false;
    let mut format = Format::Tsv;
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--model") => model = Some(PathBuf::from(value(&mut args, "--model")?)),
            Some("--input") => input = Some(PathBuf::from(value(&mut args, "--input")?)),
            Some("--header") => header = true,
            Some("--format") => format = parse_format(&value(&mut args, "--format")?)?,
            Some(other) => {
                return Err(CliError::Usage(format!("unknown option `{other}` for `sym predict`")));
            }
            None => return Err(CliError::Usage("an option is not valid UTF-8".to_owned())),
        }
    }
    let Some(model) = model else {
        return Err(CliError::Usage("`sym predict` needs `--model PATH`".to_owned()));
    };
    let Some(input) = input else {
        return Err(CliError::Usage("`sym predict` needs `--input PATH`".to_owned()));
    };
    Ok(Command::Predict(PredictArgs { model, input, header, format }))
}

fn parse_format(value: &OsString) -> Result<Format, CliError> {
    match value.to_str() {
        Some("tsv") => Ok(Format::Tsv),
        Some("csv") => Ok(Format::Csv),
        _ => Err(CliError::Usage("`--format` must be `tsv` or `csv`".to_owned())),
    }
}

fn parse_bench(mut args: impl Iterator<Item = OsString>) -> Result<Command, CliError> {
    let mut model = None;
    let mut rows = DEFAULT_BENCH_ROWS;
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--rows") => rows = parse_rows(&value(&mut args, "--rows")?)?,
            Some(text) if text.starts_with('-') => {
                return Err(CliError::Usage(format!("unknown option `{text}` for `sym bench`")));
            }
            _ if model.is_none() => model = Some(PathBuf::from(arg)),
            _ => return Err(CliError::Usage("`sym bench` takes one model path".to_owned())),
        }
    }
    let Some(model) = model else {
        return Err(CliError::Usage("`sym bench` needs a model path".to_owned()));
    };
    Ok(Command::Bench(BenchArgs { model, rows }))
}

fn parse_rows(value: &OsString) -> Result<usize, CliError> {
    let text =
        value.to_str().ok_or_else(|| CliError::Usage("`--rows` is not valid UTF-8".to_owned()))?;
    let rows = text
        .parse::<usize>()
        .map_err(|_error| CliError::Usage("`--rows` must be a positive integer".to_owned()))?;
    if rows == 0 {
        return Err(CliError::Usage("`--rows` must be at least 1".to_owned()));
    }
    Ok(rows)
}

fn single_path(
    mut args: impl Iterator<Item = OsString>,
    command: &str,
) -> Result<PathBuf, CliError> {
    let Some(path) = args.next() else {
        return Err(CliError::Usage(format!("`sym {command}` needs a model path")));
    };
    if args.next().is_some() {
        return Err(CliError::Usage(format!("`sym {command}` takes one model path")));
    }
    Ok(PathBuf::from(path))
}

fn value(args: &mut impl Iterator<Item = OsString>, flag: &str) -> Result<OsString, CliError> {
    args.next().ok_or_else(|| CliError::Usage(format!("`{flag}` needs a value")))
}

#[cfg(test)]
mod tests {
    #![expect(clippy::expect_used, clippy::panic, reason = "in tests a panic is a failed test")]

    use std::ffi::OsString;
    use std::path::PathBuf;

    use super::{Command, DEFAULT_BENCH_ROWS, Format, parse};
    use crate::error::CliError;

    fn argv(args: &[&str]) -> Vec<OsString> {
        args.iter().map(OsString::from).collect()
    }

    #[test]
    fn no_command_prints_help() {
        assert!(matches!(parse(argv(&["sym"])), Ok(Command::Help)));
        assert!(matches!(parse(argv(&["sym", "help"])), Ok(Command::Help)));
        assert!(matches!(parse(argv(&["sym", "--version"])), Ok(Command::Version)));
    }

    #[test]
    fn predict_reads_both_paths_and_the_flags() {
        let command = parse(argv(&[
            "sym",
            "predict",
            "--model",
            "model.cbm",
            "--input",
            "rows.csv",
            "--header",
            "--format",
            "csv",
        ]))
        .expect("valid arguments");
        let Command::Predict(args) = command else {
            panic!("expected predict");
        };
        assert_eq!(args.model, PathBuf::from("model.cbm"));
        assert_eq!(args.input, PathBuf::from("rows.csv"));
        assert!(args.header);
        assert_eq!(args.format, Format::Csv);
    }

    #[test]
    fn predict_defaults_to_tsv_without_a_header() {
        let command = parse(argv(&["sym", "predict", "--model", "m.cbm", "--input", "r.tsv"]))
            .expect("valid arguments");
        let Command::Predict(args) = command else {
            panic!("expected predict");
        };
        assert!(!args.header);
        assert_eq!(args.format, Format::Tsv);
    }

    #[test]
    fn bench_defaults_to_one_hundred_thousand_rows() {
        let command = parse(argv(&["sym", "bench", "model.cbm"])).expect("valid arguments");
        let Command::Bench(args) = command else {
            panic!("expected bench");
        };
        assert_eq!(args.rows, DEFAULT_BENCH_ROWS);
        assert_eq!(args.model, PathBuf::from("model.cbm"));
    }

    #[test]
    fn missing_values_and_unknown_flags_are_usage_errors() {
        for arguments in [
            vec!["sym", "predict", "--model"],
            vec!["sym", "predict", "--model", "m", "--input"],
            vec!["sym", "predict", "--model", "m", "--input", "r", "--format", "xml"],
            vec!["sym", "predict", "--model", "m", "--input", "r", "--unknown"],
            vec!["sym", "inspect"],
            vec!["sym", "hash", "a", "b"],
            vec!["sym", "bench", "m", "--rows", "0"],
            vec!["sym", "bench", "m", "--rows", "ten"],
            vec!["sym", "unknown"],
        ] {
            assert!(
                matches!(parse(argv(&arguments)), Err(CliError::Usage(_))),
                "{arguments:?} is a usage error"
            );
        }
    }
}
