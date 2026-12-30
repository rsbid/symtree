//! Exact prediction dump for production-scale parity checks.
//!
//! The binary is self-contained so it can also be compiled against an earlier
//! revision of the `symtree` crate: copy it into that revision's
//! `ci/bench/src/bin/` and build it there. For every corpus row it checks that
//! the single-row and reusable-batch APIs return identical `f64` bits, then
//! prints one line per output value with those bits.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use symtree::{FeatureKind, Features, Model};

fn main() -> ExitCode {
    match run(std::env::args().skip(1).collect()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            let _ = writeln!(std::io::stderr().lock(), "symtree-parity: {error}");
            ExitCode::FAILURE
        }
    }
}

struct Args {
    corpus: PathBuf,
    cases: Vec<String>,
}

fn run(arguments: Vec<String>) -> Result<(), Box<dyn std::error::Error>> {
    if arguments.iter().any(|argument| argument == "-h" || argument == "--help") {
        let stdout = std::io::stdout();
        let mut output = stdout.lock();
        output.write_all(help().as_bytes())?;
        return Ok(());
    }
    let args = parse_args(arguments)?;
    let stdout = std::io::stdout();
    let mut output = std::io::BufWriter::new(stdout.lock());
    writeln!(output, "case\trow\toutput\tbits")?;
    let cases = discover(&args)?;
    for case in &cases {
        let model = Model::from_path(&case.model_path)?;
        let rows = read_rows(&case.rows_path, model.features().kinds())?;
        let single = score_single(&model, &rows)?;
        let batch = score_batch(&model, &rows)?;
        let dimension = model.dimension();
        if single.len() != batch.len() {
            return Err(format!("case {}: single and batch lengths differ", case.name).into());
        }
        for (index, (left, right)) in single.iter().zip(&batch).enumerate() {
            if left.to_bits() != right.to_bits() {
                let row = index / dimension;
                let output_index = index % dimension;
                return Err(format!(
                    "case {} row {row} output {output_index}: single {} != batch {}",
                    case.name,
                    left.to_bits(),
                    right.to_bits()
                )
                .into());
            }
            writeln!(
                output,
                "{}\t{}\t{}\t{:016x}",
                case.name,
                index / dimension,
                index % dimension,
                left.to_bits()
            )?;
        }
    }
    Ok(())
}

fn help() -> &'static str {
    "symtree-parity: dump exact prediction bits for a corpus\n\
     \n\
     Usage: symtree-parity [--corpus DIR] [--case NAME]...\n\
     \n\
     Options:\n\
       --corpus DIR    corpus directory (default: corpus/v1 from the repo root)\n\
       --case NAME     run only this case; repeatable\n\
       -h, --help      print this help\n"
}

fn parse_args(arguments: Vec<String>) -> Result<Args, String> {
    let mut args = Args { corpus: default_corpus(), cases: Vec::new() };
    let mut arguments = arguments.into_iter();
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "--corpus" => {
                args.corpus = PathBuf::from(arguments.next().ok_or("--corpus expects a value")?);
            }
            "--case" => args.cases.push(arguments.next().ok_or("--case expects a value")?),
            unknown => return Err(format!("unknown argument `{unknown}`; try --help")),
        }
    }
    Ok(args)
}

fn default_corpus() -> PathBuf {
    let from_root = PathBuf::from("corpus/v1");
    if from_root.is_dir() { from_root } else { PathBuf::from("../../corpus/v1") }
}

struct Case {
    name: String,
    model_path: PathBuf,
    rows_path: PathBuf,
}

fn discover(args: &Args) -> Result<Vec<Case>, Box<dyn std::error::Error>> {
    let mut model_paths = Vec::new();
    for entry in std::fs::read_dir(&args.corpus)? {
        let entry = entry?;
        let model_path = entry.path().join("model.cbm");
        if model_path.is_file() {
            model_paths.push(model_path);
        }
    }
    model_paths.sort();
    let mut cases = Vec::new();
    for model_path in model_paths {
        let directory =
            model_path.parent().ok_or_else(|| format!("{} has no parent", model_path.display()))?;
        let name = directory
            .file_name()
            .and_then(std::ffi::OsStr::to_str)
            .ok_or_else(|| format!("{} has no case name", directory.display()))?
            .to_owned();
        if !args.cases.is_empty() && !args.cases.contains(&name) {
            continue;
        }
        let rows_path = directory.join("rows.tsv");
        if !rows_path.is_file() {
            return Err(format!("{} is missing", rows_path.display()).into());
        }
        cases.push(Case { name, model_path, rows_path });
    }
    for wanted in &args.cases {
        if !cases.iter().any(|case| &case.name == wanted) {
            return Err(format!("case `{wanted}` not found under {}", args.corpus.display()).into());
        }
    }
    if cases.is_empty() {
        return Err(format!("no cases under {}", args.corpus.display()).into());
    }
    Ok(cases)
}

enum Rows {
    Float(Vec<Vec<f64>>),
    Mixed(Vec<Features>),
}

fn parse_field(path: &Path, line: usize, field: &str) -> Result<f64, Box<dyn std::error::Error>> {
    field
        .trim()
        .parse::<f64>()
        .map_err(|_error| format!("{}:{line}: bad float", path.display()).into())
}

fn read_rows(path: &Path, kinds: &[FeatureKind]) -> Result<Rows, Box<dyn std::error::Error>> {
    let text = std::fs::read_to_string(path)?;
    let float_only = kinds.iter().all(|kind| matches!(kind, FeatureKind::Float(_)));
    let mut float_rows = Vec::new();
    let mut mixed_rows = Vec::new();
    for (line_number, line) in text.lines().enumerate() {
        let line = line.strip_suffix('\r').unwrap_or(line);
        let fields: Vec<&str> = line.split('\t').collect();
        if fields.len() != kinds.len() {
            return Err(format!(
                "{}:{}: expected {} features, got {}",
                path.display(),
                line_number + 1,
                kinds.len(),
                fields.len()
            )
            .into());
        }
        if float_only {
            let mut row = Vec::with_capacity(fields.len());
            for &field in &fields {
                row.push(parse_field(path, line_number + 1, field)?);
            }
            float_rows.push(row);
        } else {
            let mut row = Features::new();
            for (&field, kind) in fields.iter().zip(kinds) {
                row = match kind {
                    FeatureKind::Float(_) => row.float(parse_field(path, line_number + 1, field)?),
                    FeatureKind::Category => row.cat(field),
                    FeatureKind::Text => row.text(field),
                };
            }
            mixed_rows.push(row);
        }
    }
    if float_rows.is_empty() && mixed_rows.is_empty() {
        return Err(format!("{} contains no rows", path.display()).into());
    }
    Ok(if float_only { Rows::Float(float_rows) } else { Rows::Mixed(mixed_rows) })
}

fn score_single(model: &Model, rows: &Rows) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
    let mut flat = Vec::new();
    match rows {
        Rows::Float(rows) if model.dimension() == 1 => {
            for row in rows {
                flat.push(model.predict(row)?);
            }
        }
        Rows::Float(rows) => {
            for row in rows {
                flat.extend(model.predict_vector(row)?);
            }
        }
        Rows::Mixed(rows) if model.dimension() == 1 => {
            for row in rows {
                flat.push(model.predict_features(row)?);
            }
        }
        Rows::Mixed(rows) => {
            for row in rows {
                flat.extend(model.predict_vector_features(row)?);
            }
        }
    }
    Ok(flat)
}

fn score_batch(model: &Model, rows: &Rows) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
    let mut batch = model.batch()?;
    let mut flat = Vec::new();
    match rows {
        Rows::Float(rows) if model.dimension() == 1 => {
            let refs: Vec<&[f64]> = rows.iter().map(Vec::as_slice).collect();
            batch.predict_many(&refs, &mut flat)?;
        }
        Rows::Float(rows) => {
            let refs: Vec<&[f64]> = rows.iter().map(Vec::as_slice).collect();
            batch.predict_vector_many(&refs, &mut flat)?;
        }
        Rows::Mixed(rows) if model.dimension() == 1 => {
            batch.predict_many_features(rows, &mut flat)?;
        }
        Rows::Mixed(rows) => {
            batch.predict_vector_many_features(rows, &mut flat)?;
        }
    }
    Ok(flat)
}
