//! End-to-end tests: run the real `sym` binary on the checked-in corpus.
//!
//! These tests exercise the process boundary, not the library: exit codes,
//! stderr on a bad input, and the `predict` output shape that mirrors
//! `expected.tsv`.

#![expect(
    clippy::default_numeric_fallback,
    clippy::expect_used,
    reason = "test literals are inferred from the API and a panic is a failed test"
)]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const BIN: &str = env!("CARGO_BIN_EXE_sym");

fn case_dir(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/v1").join(name)
}

fn temp_dir() -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("sym-cli");
    std::fs::create_dir_all(&dir).expect("the test temp directory is writable");
    dir
}

fn run(args: &[&str]) -> Output {
    Command::new(BIN).args(args).output().expect("the sym binary runs")
}

fn stdout(output: &Output) -> String {
    String::from_utf8(output.stdout.clone()).expect("stdout is UTF-8")
}

fn stderr(output: &Output) -> String {
    String::from_utf8(output.stderr.clone()).expect("stderr is UTF-8")
}

fn parse_values(text: &str) -> Vec<f64> {
    text.split(',')
        .filter(|value| !value.is_empty())
        .map(|value| value.parse().expect("a printed value is a float"))
        .collect()
}

#[test]
fn predict_reproduces_the_expected_values() {
    let case = case_dir("multiclass");
    let model = case.join("model.cbm");
    let rows = case.join("rows.tsv");
    let output = run(&[
        "predict",
        "--model",
        model.to_str().expect("the corpus path is UTF-8"),
        "--input",
        rows.to_str().expect("the corpus path is UTF-8"),
    ]);
    assert!(output.status.success(), "predict failed: {}", stderr(&output));
    let printed = stdout(&output);
    let expected = std::fs::read_to_string(case.join("expected.tsv")).expect("expected reads");
    let expected: Vec<&str> = expected.lines().filter(|line| !line.is_empty()).collect();
    let printed: Vec<&str> = printed.lines().collect();
    assert_eq!(printed.len(), expected.len(), "one verdict per row");
    for (index, (actual, wanted)) in printed.iter().zip(&expected).enumerate() {
        let (wanted_raw, wanted_probability) =
            wanted.split_once('\t').expect("expected has two columns");
        let (actual_raw, actual_probability) =
            actual.split_once('\t').expect("predict prints two columns");
        for (actual_value, wanted_value) in
            parse_values(actual_raw).into_iter().zip(parse_values(wanted_raw))
        {
            assert!(
                (actual_value - wanted_value).abs() <= 1.0e-9,
                "row {index}: raw expected {wanted_value}, got {actual_value}"
            );
        }
        for (actual_value, wanted_value) in
            parse_values(actual_probability).into_iter().zip(parse_values(wanted_probability))
        {
            assert!(
                (actual_value - wanted_value).abs() <= 1.0e-9,
                "row {index}: probability expected {wanted_value}, got {actual_value}"
            );
        }
    }
}

#[test]
fn a_header_is_skipped_and_csv_is_accepted() {
    let case = case_dir("float-regression");
    let rows = std::fs::read_to_string(case.join("rows.tsv")).expect("rows read");
    let first = rows.lines().next().expect("the case has rows");
    let csv: String = first.split('\t').collect::<Vec<_>>().join(",");
    let input = temp_dir().join("header.csv");
    std::fs::write(&input, format!("a,b,c,d,e\n{csv}\n{csv}\n")).expect("the input writes");
    let output = run(&[
        "predict",
        "--model",
        case.join("model.cbm").to_str().expect("UTF-8"),
        "--input",
        input.to_str().expect("UTF-8"),
        "--header",
        "--format",
        "csv",
    ]);
    assert!(output.status.success(), "predict failed: {}", stderr(&output));
    assert_eq!(stdout(&output).lines().count(), 2, "the header is not scored");
}

#[test]
fn an_empty_category_produces_a_verdict_in_row_order() {
    let model = temp_dir().join("one-category.json");
    std::fs::write(&model, r#"{
        "features_info": {"categorical_features": [
            {"feature_index": 0, "flat_feature_index": 0, "values": [605890862]}
        ]},
        "oblivious_trees": [{
            "splits": [
                {"split_type": "OneHotFeature", "cat_feature_index": 0, "value": 605890862, "split_index": 0}
            ],
            "leaf_values": [-1, 1]
        }],
        "scale_and_bias": [1, [0]]
    }"#).expect("the model writes");
    let input = temp_dir().join("empty-category.tsv");
    std::fs::write(&input, "Moscow\n\nMoscow\n").expect("the input writes");
    let output = run(&[
        "predict",
        "--model",
        model.to_str().expect("UTF-8"),
        "--input",
        input.to_str().expect("UTF-8"),
    ]);
    assert!(output.status.success(), "predict failed: {}", stderr(&output));
    assert_eq!(stdout(&output), "1\t-\n-1\t-\n1\t-\n");
}

#[test]
fn a_bad_row_names_its_line_and_exits_one() {
    let case = case_dir("multiclass");
    let input = temp_dir().join("bad-row.tsv");
    std::fs::write(&input, "1\t2\n").expect("the input writes");
    let output = run(&[
        "predict",
        "--model",
        case.join("model.cbm").to_str().expect("UTF-8"),
        "--input",
        input.to_str().expect("UTF-8"),
    ]);
    assert_eq!(output.status.code(), Some(1), "a row error is exit 1");
    assert!(stderr(&output).contains("row 1"), "the line is named");
    assert!(stderr(&output).contains("expected 5 fields"), "the width is named");
}

#[test]
fn a_non_numeric_field_names_its_column() {
    let case = case_dir("float-regression");
    let input = temp_dir().join("bad-number.tsv");
    std::fs::write(&input, "1\t2\tthree\t4\t5\t6\t7\t8\t9\t10\n").expect("the input writes");
    let output = run(&[
        "predict",
        "--model",
        case.join("model.cbm").to_str().expect("UTF-8"),
        "--input",
        input.to_str().expect("UTF-8"),
    ]);
    assert_eq!(output.status.code(), Some(1));
    assert!(stderr(&output).contains("row 1 column 3"), "the column is named");
}

#[test]
fn a_corrupt_model_is_a_typed_failure() {
    let input = temp_dir().join("corrupt.cbm");
    std::fs::write(&input, b"not a model").expect("the input writes");
    let output = run(&["inspect", input.to_str().expect("UTF-8")]);
    assert_eq!(output.status.code(), Some(1));
    assert!(stderr(&output).contains("unknown model signature"), "stderr: {}", stderr(&output));
}

#[test]
fn an_unsupported_model_is_rejected() {
    let input = temp_dir().join("unsupported.json");
    std::fs::write(
        &input,
        r#"{
            "features_info": {
                "float_features": [
                    {"feature_index": 0, "flat_feature_index": 0,
                     "nan_value_treatment": "AsIs", "borders": [0.5]}
                ]
            },
            "model_info": {"params": {"loss_function": {"type": "RMSE"}}},
            "oblivious_trees": [
                {"splits": [{"split_type": "Something", "split_index": 0}],
                 "leaf_values": [1, 2]}
            ],
            "scale_and_bias": [1, [0]]
        }"#,
    )
    .expect("the input writes");
    let output = run(&["inspect", input.to_str().expect("UTF-8")]);
    assert_eq!(output.status.code(), Some(1));
    assert!(stderr(&output).contains("unsupported"), "stderr: {}", stderr(&output));
}

#[test]
fn a_missing_argument_is_a_usage_error() {
    let output = run(&["predict", "--model", "model.cbm"]);
    assert_eq!(output.status.code(), Some(2), "usage errors exit 2");
    assert!(stderr(&output).contains("--input"), "the missing flag is named");
}

#[test]
fn help_lists_every_command() {
    let output = run(&["--help"]);
    assert!(output.status.success());
    let help = stdout(&output);
    for command in ["predict", "inspect", "hash", "bench"] {
        assert!(help.contains(command), "help mentions {command}");
    }
}

#[test]
fn inspect_reports_the_model_shape() {
    let case = case_dir("multiclass");
    let output = run(&["inspect", case.join("model.cbm").to_str().expect("UTF-8")]);
    assert!(output.status.success(), "inspect failed: {}", stderr(&output));
    let text = stdout(&output);
    assert!(text.contains("loss: MultiClass"), "loss: {text}");
    assert!(text.contains("dimension: 3"), "dimension: {text}");
    assert!(text.contains("trees: 40"), "trees: {text}");
    assert!(text.contains("features: 5"), "features: {text}");
}

#[test]
fn hash_is_stable_and_names_the_file() {
    let path = case_dir("float-shallow").join("model.cbm");
    let first = run(&["hash", path.to_str().expect("UTF-8")]);
    let second = run(&["hash", path.to_str().expect("UTF-8")]);
    assert!(first.status.success());
    assert_eq!(stdout(&first), stdout(&second), "the fingerprint is stable");
    let line = stdout(&first);
    let digest = line.split_whitespace().next().expect("a digest is printed");
    assert_eq!(digest.len(), 16);
    assert!(digest.chars().all(|ch| ch.is_ascii_hexdigit()), "{digest}");
    assert!(line.contains("model.cbm"), "the path is printed");
}

#[test]
fn bench_prints_load_and_per_row_timings() {
    let path = case_dir("float-shallow").join("model.cbm");
    let output = run(&["bench", path.to_str().expect("UTF-8"), "--rows", "100"]);
    assert!(output.status.success(), "bench failed: {}", stderr(&output));
    let text = stdout(&output);
    for label in ["load:", "predict:", "per row:", "checksum:"] {
        assert!(text.contains(label), "bench prints {label}: {text}");
    }
}
