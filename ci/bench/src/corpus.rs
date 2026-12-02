//! Corpus discovery and row loading.
//!
//! A corpus case is a directory with `model.cbm`, `rows.tsv` and a
//! `manifest.toml` that records the training depth. A run repeats the rows to
//! reach the requested batch size, so a small checked-in fixture can drive a
//! long measurement.

use std::path::{Path, PathBuf};

use symtree::{FeatureKind, Model};

use crate::cli::Args;

/// One float-only corpus case ready to benchmark.
#[derive(Debug)]
pub struct Case {
    /// Directory name.
    pub name: String,
    /// Path to the canonical `.cbm`.
    pub model_path: PathBuf,
    /// Training depth from the manifest, when present.
    pub depth: Option<usize>,
    /// Tree count reported by the loaded model.
    pub trees: usize,
    /// Flat feature count reported by the loaded model.
    pub features: usize,
    /// Original rows; repeated by [`materialize`].
    pub source_rows: Vec<Vec<f64>>,
}

/// Finds the float cases under the corpus directory.
///
/// # Errors
///
/// Returns an error when the directory cannot be read, a requested case is
/// missing or non-float, or a model or row file is malformed.
pub fn discover(args: &Args) -> Result<Vec<Case>, Box<dyn std::error::Error>> {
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
        let model = Model::from_path(&model_path)?;
        let float_only =
            model.features().kinds().iter().all(|kind| matches!(kind, FeatureKind::Float(_)));
        if !float_only {
            if args.cases.iter().any(|wanted| wanted == &name) {
                return Err(format!(
                    "case `{name}` has non-float features; the flat benchmark accepts float rows only"
                )
                .into());
            }
            eprintln!("skip {name}: non-float features");
            continue;
        }
        let directory = model_path
            .parent()
            .ok_or_else(|| format!("{} has no parent directory", model_path.display()))?;
        let rows_path = directory.join("rows.tsv");
        cases.push(Case {
            name,
            model_path: model_path.clone(),
            depth: read_depth(&directory.join("manifest.toml")),
            trees: model.trees(),
            features: model.features().len(),
            source_rows: read_rows(&rows_path, model.features().len())?,
        });
    }

    for wanted in &args.cases {
        if !cases.iter().any(|case| &case.name == wanted) {
            return Err(
                format!("case `{wanted}` was not found under {}", args.corpus.display()).into()
            );
        }
    }
    if cases.is_empty() {
        return Err(format!("no float cases under {}", args.corpus.display()).into());
    }
    Ok(cases)
}

/// Repeats the source rows until the requested length is reached.
pub fn materialize(source: &[Vec<f64>], rows: usize) -> Vec<Vec<f64>> {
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

/// Reads a tab-separated float matrix.
///
/// # Errors
///
/// Returns an error on an unreadable file, an unparsable field, a row of the
/// wrong width or an empty file.
pub fn read_rows(
    path: &Path,
    features: usize,
) -> Result<Vec<Vec<f64>>, Box<dyn std::error::Error>> {
    let text = std::fs::read_to_string(path)?;
    let mut rows = Vec::new();
    for (line_number, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let row = parse_row(line)
            .map_err(|error| format!("{}:{}: {error}", path.display(), line_number + 1))?;
        if row.len() != features {
            return Err(format!(
                "{}:{}: expected {features} features, got {}",
                path.display(),
                line_number + 1,
                row.len()
            )
            .into());
        }
        rows.push(row);
    }
    if rows.is_empty() {
        return Err(format!("{} contains no rows", path.display()).into());
    }
    Ok(rows)
}

fn parse_row(line: &str) -> Result<Vec<f64>, String> {
    line.split('\t')
        .map(|field| {
            let field = field.trim();
            field.parse::<f64>().map_err(|_error| format!("not a float: `{field}`"))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{materialize, parse_row};

    #[test]
    fn a_row_is_tab_separated_floats() {
        let row = parse_row("1\t-2.5\tNaN").expect("row parses");
        assert_eq!(row.len(), 3);
        assert_eq!(row.first().copied(), Some(1.0));
        assert!(row.get(2).is_some_and(|value| value.is_nan()));
    }

    #[test]
    fn a_bad_field_is_an_error() {
        let error = parse_row("1\tx").expect_err("not a float");
        assert!(error.contains('x'));
    }

    #[test]
    fn materialized_rows_cycle() {
        let source = vec![vec![1.0], vec![2.0]];
        let rows = materialize(&source, 5);
        assert_eq!(rows.len(), 5);
        assert_eq!(rows.first().and_then(|row| row.first().copied()), Some(1.0));
        assert_eq!(rows.get(4).and_then(|row| row.first().copied()), Some(1.0));
    }
}
