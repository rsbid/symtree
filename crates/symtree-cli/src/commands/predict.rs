//! `sym predict`: one model, a file of rows, one verdict per row.
//!
//! The output line matches the corpus format because that is what lets a user
//! compare `sym predict` with `expected.tsv` directly: the raw values, a tab,
//! then the probabilities (`-` when the loss has none). Multiple classes are
//! comma separated, as in the corpus.

use std::borrow::Cow;
use std::io::Write;

use symtree::{FeatureKind, Features, Model, VectorVerdict};

use super::load;
use crate::args::{Format, PredictArgs};
use crate::error::CliError;

pub(crate) fn predict(args: &PredictArgs, out: &mut impl Write) -> Result<(), CliError> {
    let model = load(&args.model)?;
    let text = std::fs::read_to_string(&args.input)
        .map_err(|source| CliError::Io { path: args.input.clone(), source })?;
    let mut lines = text.lines();
    let skipped = usize::from(args.header && lines.next().is_some());
    for (offset, row_text) in lines.enumerate() {
        let number = offset + 1 + skipped;
        let content = row_text.strip_suffix('\r').unwrap_or(row_text);
        if content.is_empty() {
            continue;
        }
        let row = parse_row(&model, content, number, args.format)?;
        let verdict = model
            .verdict_vector_features(&row)
            .map_err(|source| CliError::Row { line: number, source })?;
        write_verdict(out, &verdict)?;
    }
    Ok(())
}

/// Build a mixed `Features` row from one line in the model's flat order.
fn parse_row(
    model: &Model,
    text: &str,
    number: usize,
    format: Format,
) -> Result<Features, CliError> {
    let fields: Vec<Cow<'_, str>> = match format {
        Format::Tsv => text.split('\t').map(Cow::Borrowed).collect(),
        Format::Csv => csv_fields(text, number)?,
    };
    let kinds = model.features().kinds();
    if fields.len() != kinds.len() {
        return Err(CliError::RowShape {
            line: number,
            expected: kinds.len(),
            actual: fields.len(),
        });
    }
    let mut row = Features::new();
    for (column, (kind, field)) in kinds.iter().zip(&fields).enumerate() {
        row = match kind {
            FeatureKind::Float(_) => {
                let value = field
                    .trim()
                    .parse::<f64>()
                    .map_err(|_error| CliError::Number { line: number, column: column + 1 })?;
                row.float(value)
            }
            FeatureKind::Category => row.cat(field),
            FeatureKind::Text => row.text(field),
        };
    }
    Ok(row)
}

/// Split one CSV line with RFC 4180 quoting: `""` inside a quoted field is one
/// quote, and a quoted field may carry the separator.
fn csv_fields(text: &str, number: usize) -> Result<Vec<Cow<'_, str>>, CliError> {
    let mut fields = Vec::new();
    let mut field = String::new();
    let mut quoted = false;
    let mut closed = false;
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if quoted && ch != '"' {
            field.push(ch);
        } else if quoted {
            if chars.peek() == Some(&'"') && chars.next().is_some() {
                field.push('"');
            } else {
                quoted = false;
                closed = true;
            }
        } else if ch == ',' {
            fields.push(Cow::Owned(std::mem::take(&mut field)));
            closed = false;
        } else if ch == '"' && field.is_empty() && !closed {
            quoted = true;
        } else if closed {
            return Err(CliError::Csv {
                line: number,
                reason: "a closed quoted field is followed by text",
            });
        } else if ch == '"' {
            return Err(CliError::Csv { line: number, reason: "a quote inside an unquoted field" });
        } else {
            field.push(ch);
        }
    }
    if quoted {
        return Err(CliError::Csv { line: number, reason: "a quoted field is not closed" });
    }
    fields.push(Cow::Owned(field));
    Ok(fields)
}

fn write_verdict(out: &mut impl Write, verdict: &VectorVerdict) -> Result<(), CliError> {
    write_values(out, verdict.raw())?;
    out.write_all(b"\t").map_err(CliError::Output)?;
    match verdict.probability() {
        Some(values) => write_values(out, values)?,
        None => out.write_all(b"-").map_err(CliError::Output)?,
    }
    out.write_all(b"\n").map_err(CliError::Output)
}

fn write_values(out: &mut impl Write, values: &[f64]) -> Result<(), CliError> {
    for (index, value) in values.iter().enumerate() {
        if index > 0 {
            out.write_all(b",").map_err(CliError::Output)?;
        }
        write!(out, "{value}").map_err(CliError::Output)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::default_numeric_fallback,
        clippy::expect_used,
        reason = "test literals are inferred from the API and a panic is a failed test"
    )]

    use std::path::{Path, PathBuf};

    use symtree::Model;

    use super::{csv_fields, parse_row, write_verdict};
    use crate::args::Format;
    use crate::error::CliError;

    fn case_dir(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/v1").join(name)
    }

    fn model(name: &str) -> Model {
        Model::from_path(case_dir(name).join("model.cbm")).expect("the corpus model loads")
    }

    fn first_row(name: &str) -> String {
        std::fs::read_to_string(case_dir(name).join("rows.tsv"))
            .expect("corpus text reads")
            .lines()
            .next()
            .expect("the case has rows")
            .to_owned()
    }

    fn output(model: &Model, row: &str) -> String {
        let row = parse_row(model, row, 1, Format::Tsv).expect("the row fits");
        let verdict = model.verdict_vector_features(&row).expect("the row scores");
        let mut out = Vec::new();
        write_verdict(&mut out, &verdict).expect("writing a vec cannot fail");
        String::from_utf8(out).expect("the output is UTF-8")
    }

    #[test]
    fn csv_quoting_handles_separators_and_escaped_quotes() {
        let fields = csv_fields(r#"1,"Moscow, RU","say ""hi""",plain"#, 1).expect("valid csv");
        let values: Vec<&str> = fields.iter().map(AsRef::as_ref).collect();
        assert_eq!(values, vec!["1", "Moscow, RU", "say \"hi\"", "plain"]);
    }

    #[test]
    fn csv_keeps_an_empty_field() {
        let fields = csv_fields("1,,3", 1).expect("valid csv");
        let values: Vec<&str> = fields.iter().map(AsRef::as_ref).collect();
        assert_eq!(values, vec!["1", "", "3"]);
    }

    #[test]
    fn csv_reports_broken_quoting_with_the_line() {
        for text in ["\"open", "a\"b", "\"closed\"tail"] {
            assert!(matches!(csv_fields(text, 7), Err(CliError::Csv { line: 7, .. })));
        }
    }

    #[test]
    fn a_tsv_row_scores_like_the_float_api() {
        let model = model("float-shallow");
        let text = first_row("float-shallow");
        let direct: Vec<f64> =
            text.split('\t').map(|value| value.parse().expect("row values are floats")).collect();
        let row = parse_row(&model, &text, 1, Format::Tsv).expect("the row fits");
        let mixed = model.verdict_vector_features(&row).expect("the row scores");
        let floats = model.verdict_vector(&direct).expect("the row scores");
        assert_eq!(mixed.raw(), floats.raw());
        assert_eq!(mixed.probability(), floats.probability());
    }

    #[test]
    fn a_row_with_the_wrong_width_names_the_line_and_counts() {
        let model = model("float-shallow");
        let expected = model.features().len();
        assert!(matches!(
            parse_row(&model, "1\t2", 4, Format::Tsv),
            Err(CliError::RowShape { line: 4, expected: width, actual: 2 })
                if width == expected
        ));
    }

    #[test]
    fn a_non_numeric_float_names_the_column() {
        let model = model("float-shallow");
        let mut fields = vec!["0".to_owned(); model.features().len()];
        if let Some(first) = fields.first_mut() {
            first.clear();
            first.push_str("not-a-number");
        }
        assert!(matches!(
            parse_row(&model, &fields.join("\t"), 3, Format::Tsv),
            Err(CliError::Number { line: 3, column: 1 })
        ));
    }

    #[test]
    fn a_regression_model_prints_one_value_and_no_probability() {
        let model = model("float-regression");
        let line = output(&model, &first_row("float-regression"));
        let (raw, probability) = line.trim_end().split_once('\t').expect("two columns");
        assert!(raw.parse::<f64>().is_ok(), "the raw value is a float");
        assert_eq!(probability, "-", "float-regression is an RMSE model");
    }

    #[test]
    fn a_multiclass_model_prints_one_value_per_class() {
        let model = model("multiclass");
        assert_eq!(model.dimension(), 3);
        let line = output(&model, &first_row("multiclass"));
        let (raw, probability) = line.trim_end().split_once('\t').expect("two columns");
        assert_eq!(raw.split(',').count(), 3);
        assert_eq!(probability.split(',').count(), 3);
        let sum: f64 = probability
            .split(',')
            .map(|value| value.parse::<f64>().expect("class probabilities are floats"))
            .sum();
        assert!((sum - 1.0).abs() < 1.0e-9, "softmax sums to one, got {sum}");
    }

    #[test]
    fn a_categorical_row_reads_the_model_order() {
        let model = model("cat-onehot");
        let line = output(&model, &first_row("cat-onehot"));
        assert_eq!(line.matches('\t').count(), 1, "one verdict per row");
    }
}
