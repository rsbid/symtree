//! Corpus discovery and row loading.
//!
//! A corpus case is a directory with `model.cbm`, `rows.tsv` and a
//! `manifest.toml` that records the training depth. A run repeats the rows to
//! reach the requested batch size, so a small checked-in fixture can drive a
//! long measurement.
//!
//! Float rows become `&[f64]`; a row with categorical or text features becomes
//! [`Features`] in the model's flat order. The hash and text parsing happen
//! before the timed region, exactly as a caller would prepare them.

use std::path::{Path, PathBuf};

use symtree::{FeatureKind, Features, Model};

use crate::cli::Args;

/// Rows in the shape the model's prediction call expects.
#[derive(Debug)]
pub enum SourceRows {
    /// A float-only model: each row is `&[f64]`.
    Float(Vec<Vec<f64>>),
    /// A model with categorical or text features: each row is [`Features`].
    Mixed(Vec<Features>),
}

/// A discovered case before its model is loaded.
#[derive(Debug)]
pub struct Found {
    /// Directory name.
    pub name: String,
    /// Path to the canonical `.cbm`.
    pub model_path: PathBuf,
    /// Training depth from the manifest, when present.
    pub depth: Option<usize>,
}

/// One corpus case ready to benchmark.
#[derive(Debug)]
pub struct Case {
    /// Directory name.
    pub name: String,
    /// Training depth from the manifest, when present.
    pub depth: Option<usize>,
    /// Tree count reported by the loaded model.
    pub trees: usize,
    /// Flat feature count reported by the loaded model.
    pub features: usize,
    /// Original rows; repeated by [`materialize`].
    pub source: SourceRows,
}

/// Finds every case under the corpus directory without loading any model.
///
/// # Errors
///
/// Returns an error when the directory cannot be read, a requested case is
/// missing, or the directory has no cases.
pub fn discover(args: &Args) -> Result<Vec<Found>, Box<dyn std::error::Error>> {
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
        let name = case_name(&model_path)?;
        if !selected(&args.cases, &name) {
            continue;
        }
        let directory = model_path
            .parent()
            .ok_or_else(|| format!("{} has no parent directory", model_path.display()))?;
        cases.push(Found { name, depth: read_depth(&directory.join("manifest.toml")), model_path });
    }

    for wanted in &args.cases {
        if !cases.iter().any(|case| &case.name == wanted) {
            return Err(
                format!("case `{wanted}` was not found under {}", args.corpus.display()).into()
            );
        }
    }
    if cases.is_empty() {
        return Err(format!("no cases under {}", args.corpus.display()).into());
    }
    Ok(cases)
}

/// Orders the rows for a case whose model is already loaded.
///
/// # Errors
///
/// Returns an error when the case has no model directory or its rows file is
/// malformed.
pub fn open(found: Found, model: &Model) -> Result<Case, Box<dyn std::error::Error>> {
    let directory = found
        .model_path
        .parent()
        .ok_or_else(|| format!("{} has no parent directory", found.model_path.display()))?;
    let kinds = model.features().kinds().to_vec();
    let source = read_rows(&directory.join("rows.tsv"), &kinds)?;
    Ok(Case {
        name: found.name,
        depth: found.depth,
        trees: model.trees(),
        features: kinds.len(),
        source,
    })
}

/// Repeats the source rows until the requested length is reached.
pub fn materialize<T: Clone>(source: &[T], rows: usize) -> Vec<T> {
    let mut materialized = Vec::with_capacity(rows);
    for index in 0..rows {
        let source_index = index % source.len();
        if let Some(row) = source.get(source_index) {
            materialized.push(row.clone());
        }
    }
    materialized
}

fn case_name(model_path: &Path) -> Result<String, Box<dyn std::error::Error>> {
    model_path
        .parent()
        .and_then(Path::file_name)
        .and_then(std::ffi::OsStr::to_str)
        .map(ToOwned::to_owned)
        .ok_or_else(|| format!("{} has no usable case directory name", model_path.display()).into())
}

fn selected(cases: &[String], name: &str) -> bool {
    cases.is_empty() || cases.iter().any(|wanted| wanted == name)
}

fn read_depth(manifest: &Path) -> Option<usize> {
    let text = std::fs::read_to_string(manifest).ok()?;
    text.lines().find_map(|line| {
        line.trim().strip_prefix("depth = ").and_then(|value| value.trim().parse().ok())
    })
}

/// Reads a tab-separated matrix in the model's flat feature order.
///
/// # Errors
///
/// Returns an error on an unreadable file, an unparsable float, a row of the
/// wrong width or an empty file.
pub fn read_rows(
    path: &Path,
    kinds: &[FeatureKind],
) -> Result<SourceRows, Box<dyn std::error::Error>> {
    let text = std::fs::read_to_string(path)?;
    let float_only = kinds.iter().all(|kind| matches!(kind, FeatureKind::Float(_)));
    let mut float_rows = Vec::new();
    let mut mixed_rows = Vec::new();
    for (line_number, line) in text.lines().enumerate() {
        let line = line.strip_suffix('\r').unwrap_or(line);
        let parsed = parse_line(line, kinds)
            .map_err(|error| format!("{}:{}: {error}", path.display(), line_number + 1))?;
        match parsed {
            ParsedRow::Float(row) => float_rows.push(row),
            ParsedRow::Mixed(row) => mixed_rows.push(row),
        }
    }
    if float_rows.is_empty() && mixed_rows.is_empty() {
        return Err(format!("{} contains no rows", path.display()).into());
    }
    if float_only { Ok(SourceRows::Float(float_rows)) } else { Ok(SourceRows::Mixed(mixed_rows)) }
}

#[derive(Debug)]
enum ParsedRow {
    Float(Vec<f64>),
    Mixed(Features),
}

fn parse_line(line: &str, kinds: &[FeatureKind]) -> Result<ParsedRow, String> {
    let fields: Vec<&str> = line.split('\t').collect();
    if fields.len() != kinds.len() {
        return Err(format!("expected {} features, got {}", kinds.len(), fields.len()));
    }
    if kinds.iter().all(|kind| matches!(kind, FeatureKind::Float(_))) {
        let row =
            fields.iter().map(|field| parse_float(field)).collect::<Result<Vec<f64>, String>>()?;
        return Ok(ParsedRow::Float(row));
    }

    let mut row = Features::new();
    for (field, kind) in fields.iter().zip(kinds) {
        row = match kind {
            FeatureKind::Float(_) => row.float(parse_float(field)?),
            FeatureKind::Category => row.cat(field),
            FeatureKind::Text => row.text(field),
        };
    }
    Ok(ParsedRow::Mixed(row))
}

fn parse_float(field: &str) -> Result<f64, String> {
    let field = field.trim();
    field.parse::<f64>().map_err(|_error| format!("not a float: `{field}`"))
}

#[cfg(test)]
mod tests {
    use super::{ParsedRow, SourceRows, materialize, parse_float, parse_line, read_rows};
    use symtree::{FeatureKind, Features, NanMode};

    #[test]
    fn a_row_is_tab_separated_floats() {
        let kinds = [
            FeatureKind::Float(NanMode::Min),
            FeatureKind::Float(NanMode::Min),
            FeatureKind::Float(NanMode::Min),
        ];
        let ParsedRow::Float(row) = parse_line("1\t-2.5\tNaN", &kinds).expect("row parses") else {
            panic!("a float model must produce a float row");
        };
        assert_eq!(row.len(), 3);
        assert_eq!(row.first().copied(), Some(1.0));
        assert!(row.get(2).is_some_and(|value| value.is_nan()));
    }

    #[test]
    fn a_bad_field_is_an_error() {
        let error = parse_float("1\tx").expect_err("not a float");
        assert!(error.contains("1\tx"));
    }

    #[test]
    fn a_mixed_row_is_built_in_flat_order() {
        let kinds = [FeatureKind::Float(NanMode::Min), FeatureKind::Category, FeatureKind::Text];
        let ParsedRow::Mixed(row) =
            parse_line("1.5\tMoscow\tred apple", &kinds).expect("row parses")
        else {
            panic!("a mixed model must produce a Features row");
        };
        assert_eq!(row.len(), 3);
    }

    #[test]
    fn a_wrong_width_is_an_error() {
        let kinds = [FeatureKind::Float(NanMode::Min), FeatureKind::Category];
        let error = parse_line("1.5", &kinds).expect_err("width mismatch");
        assert!(error.contains("expected 2 features"));
    }

    #[test]
    fn materialized_rows_cycle() {
        let source = vec![1_i32, 2_i32];
        let rows = materialize(&source, 5);
        assert_eq!(rows.len(), 5);
        assert_eq!(rows.first().copied(), Some(1));
        assert_eq!(rows.get(4).copied(), Some(1));
    }

    #[test]
    fn an_empty_line_is_a_row_with_an_empty_text_field() {
        let path = std::env::temp_dir().join(format!("symtree-corpus-{}.tsv", std::process::id()));
        std::fs::write(&path, "red apple\n\nblue sea\n").expect("fixture is written");
        let rows = read_rows(&path, &[FeatureKind::Text]).expect("rows parse");
        std::fs::remove_file(&path).expect("fixture is removed");
        let SourceRows::Mixed(rows) = rows else {
            panic!("a text model must produce Features rows");
        };
        assert_eq!(rows.len(), 3);
        assert_eq!(rows.get(1).map(Features::len), Some(1));
    }
}
