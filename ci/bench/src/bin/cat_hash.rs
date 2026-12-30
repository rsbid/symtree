//! The cost of category hashing and the saving from reusing a `CatHash`.
//!
//! Two experiments live here:
//!
//! * `string-build` / `hashed-build` build a `Features` row with 1, 8, 32 or
//!   128 categories of 8, 32 or 128 bytes, with 0, 50, 90 or 100 percent
//!   repeated values. Unique values are hashed inside the timed region in both
//!   variants; the shared value is pre-hashed only for `hashed-build`.
//! * `string-end-to-end` / `hashed-end-to-end` build the row and score it with
//!   a real corpus model whose feature layout and rows are used as-is. Shared
//!   category values are pre-hashed for the hashed variant; unique values are
//!   hashed inside the timed region in both.
//!
//! Preparation of the shared hashes is measured and reported separately.
//! Every timed loop uses the same data order and allocation strategy, feeds
//! `black_box` or the output checksum, and verifies that both paths build the
//! same row and return the same prediction bits.

use std::error::Error;
use std::hint::black_box;
use std::io::{self, Write};
use std::path::PathBuf;
use std::time::Instant;

use symtree::{CatHash, FeatureKind, Features, Model, Scorer};

const DEFAULT_ROWS: usize = 8192;
const DEFAULT_REPS: usize = 5;
const DEFAULT_WARMUP_PERCENT: usize = 10;
const CATEGORY_COUNTS: [usize; 4] = [1, 8, 32, 128];
const BYTE_LENGTHS: [usize; 3] = [8, 32, 128];
const REPEAT_PERCENTS: [usize; 4] = [0, 50, 90, 100];
const SCORING_CASES: &[&str] = &[
    "cat-onehot",
    "cat-ctr",
    "cat-ctr-mean",
    "cat-ctr-buckets",
    "cat-combo-ctr",
    "cat-combo-ctr-depth10",
    "cat-mixed",
    "cat-only",
    "cat-regression",
    "multiclass-ovr",
    "text-mixed-bow",
    "named-features",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Format {
    Table,
    Tsv,
}

#[derive(Debug)]
struct Args {
    corpus: PathBuf,
    rows: usize,
    reps: usize,
    warmup_percent: usize,
    format: Format,
}

impl Args {
    fn parse(arguments: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut parsed = Self {
            corpus: default_corpus(),
            rows: DEFAULT_ROWS,
            reps: DEFAULT_REPS,
            warmup_percent: DEFAULT_WARMUP_PERCENT,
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

fn help() -> &'static str {
    "cat-hash: measure category hashing and CatHash reuse\n\
     \n\
     Usage: cat-hash [options]\n\
     \n\
     Options:\n\
       --corpus DIR      corpus directory for scoring cases (default: corpus/v1)\n\
       --rows N          rows per timed run (default: 8192)\n\
       --reps N          timed runs per mode (default: 5)\n\
       --warmup PERCENT  warmup share of the batch (default: 10)\n\
       --format MODE     `table` (default) or `tsv`\n\
       -h, --help        print this help\n"
}

fn main() -> std::process::ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    if arguments.iter().any(|argument| argument == "-h" || argument == "--help") {
        let _ = writeln!(io::stdout().lock(), "{}", help());
        return std::process::ExitCode::SUCCESS;
    }
    match run(arguments.into_iter()) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            let _ = writeln!(io::stderr().lock(), "cat-hash: {error}");
            std::process::ExitCode::FAILURE
        }
    }
}

fn run(arguments: impl Iterator<Item = String>) -> Result<(), Box<dyn Error>> {
    let args = Args::parse(arguments)?;
    let mut rows = Vec::new();
    build_matrix(&args, &mut rows)?;
    scoring_cases(&args, &mut rows)?;
    write_rows(&rows, args.format)?;
    ensure_verified(&rows)?;
    Ok(())
}

fn ensure_verified(rows: &[Measurement]) -> Result<(), String> {
    let failed: Vec<&str> =
        rows.iter().filter(|row| !row.verified).map(|row| row.case.as_str()).collect();
    if failed.is_empty() {
        Ok(())
    } else {
        Err(format!("verification failed: {}", failed.join(", ")))
    }
}

#[derive(Debug)]
struct Measurement {
    section: &'static str,
    case: String,
    categories: Option<usize>,
    bytes: Option<usize>,
    repeat_requested_pct: Option<usize>,
    repeat_actual_pct: Option<f64>,
    rows: usize,
    prepared_hashes: usize,
    prep_ns: f64,
    prep_per_hash_ns: f64,
    string_variant: &'static str,
    hashed_variant: &'static str,
    string_ns: f64,
    hashed_ns: f64,
    string_rows_per_s: f64,
    hashed_rows_per_s: f64,
    ratio: f64,
    verified: bool,
}

fn write_rows(rows: &[Measurement], format: Format) -> io::Result<()> {
    let stdout = io::stdout();
    let mut output = stdout.lock();
    match format {
        Format::Table => write_table(&mut output, rows),
        Format::Tsv => write_tsv(&mut output, rows),
    }
}

fn optional_number<T: std::fmt::Display>(value: Option<T>) -> String {
    value.map_or_else(|| "-".to_owned(), |value| value.to_string())
}

fn optional_percent(value: Option<f64>) -> String {
    value.map_or_else(|| "-".to_owned(), |value| format!("{value:.3}"))
}

fn write_table(output: &mut impl Write, rows: &[Measurement]) -> io::Result<()> {
    writeln!(
        output,
        "{:<8} {:<27} {:>4} {:>4} {:>8} {:>8} {:>8} {:>10} {:>10} {:>12} {:>12} {:>8}",
        "section",
        "case",
        "cats",
        "bytes",
        "repeat%",
        "actual%",
        "prep_ns",
        "string_ns",
        "hashed_ns",
        "string_rps",
        "hashed_rps",
        "ratio"
    )?;
    for row in rows {
        writeln!(
            output,
            "{:<8} {:<27} {:>4} {:>4} {:>8} {:>8} {:>8.3} {:>10.3} {:>10.3} {:>12.0} {:>12.0} {:>8.3}",
            row.section,
            row.case,
            optional_number(row.categories),
            optional_number(row.bytes),
            optional_number(row.repeat_requested_pct),
            optional_percent(row.repeat_actual_pct),
            row.prep_ns,
            row.string_ns,
            row.hashed_ns,
            row.string_rows_per_s,
            row.hashed_rows_per_s,
            row.ratio,
        )?;
    }
    let bad: Vec<&str> =
        rows.iter().filter(|row| !row.verified).map(|row| row.case.as_str()).collect();
    writeln!(output, "\nverified={} failed={}", rows.len() - bad.len(), bad.len())?;
    if !bad.is_empty() {
        writeln!(output, "verification failures: {}", bad.join(", "))?;
    }
    Ok(())
}

fn write_tsv(output: &mut impl Write, rows: &[Measurement]) -> io::Result<()> {
    writeln!(
        output,
        "section\tcase\tcategories\tbytes\trepeat_requested_pct\trepeat_actual_pct\trows\t\
         prepared_hashes\tprep_ns\tprep_per_hash_ns\tstring_variant\thashed_variant\t\
         string_ns_per_row\thashed_ns_per_row\tstring_rows_per_s\thashed_rows_per_s\tratio\tverified"
    )?;
    for row in rows {
        writeln!(
            output,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{:.3}\t{}\t{}\t{:.3}\t{:.3}\t{:.0}\t{:.0}\t{:.3}\t{}",
            row.section,
            row.case,
            optional_number(row.categories),
            optional_number(row.bytes),
            optional_number(row.repeat_requested_pct),
            optional_percent(row.repeat_actual_pct),
            row.rows,
            row.prepared_hashes,
            row.prep_ns,
            row.prep_per_hash_ns,
            row.string_variant,
            row.hashed_variant,
            row.string_ns,
            row.hashed_ns,
            row.string_rows_per_s,
            row.hashed_rows_per_s,
            row.ratio,
            row.verified,
        )?;
    }
    Ok(())
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let length = sorted.len();
    if length == 0 {
        return 0.0;
    }
    let middle = length / 2;
    if length % 2 == 1 {
        sorted.get(middle).copied().unwrap_or(0.0)
    } else {
        let low = sorted.get(middle - 1).copied().unwrap_or(0.0);
        let high = sorted.get(middle).copied().unwrap_or(0.0);
        f64::midpoint(low, high)
    }
}

/// Time one pass of hashing every prepared value, in nanoseconds.
fn measure_prehash_ns(values: &[&str]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    const TARGET_HASHES: usize = 20_000;
    let passes = (TARGET_HASHES / values.len()).max(1);
    let run_pass = || {
        for _ in 0..passes {
            for value in values {
                let _ = black_box(CatHash::new(black_box(*value)));
            }
        }
    };
    run_pass();
    let mut samples = Vec::with_capacity(5);
    for _ in 0..5 {
        let start = Instant::now();
        run_pass();
        let elapsed = start.elapsed().as_secs_f64() * 1e9;
        samples.push(elapsed / passes as f64);
    }
    median(&samples)
}

struct BuildData {
    shared_count: usize,
    unique_count: usize,
    bytes: usize,
    shared: String,
    shared_hash: CatHash,
    unique_blocks: Vec<String>,
}

fn unique_value(id: usize, bytes: usize) -> String {
    let mut value = format!("{id:08x}");
    let padding = bytes.saturating_sub(value.len());
    value.extend(std::iter::repeat_n('x', padding));
    value
}

fn unique_block(row_index: usize, unique_count: usize, bytes: usize) -> String {
    let mut block = String::with_capacity(unique_count * bytes);
    for slot in 0..unique_count {
        let id = row_index * 1_000 + slot;
        block.push_str(&unique_value(id, bytes));
    }
    block
}

impl BuildData {
    fn new(categories: usize, bytes: usize, shared_count: usize, rows: usize) -> Self {
        let unique_count = categories - shared_count;
        let shared = "s".repeat(bytes);
        let shared_hash = CatHash::new(&shared);
        let unique_blocks =
            (0..rows).map(|row_index| unique_block(row_index, unique_count, bytes)).collect();
        Self { shared_count, unique_count, bytes, shared, shared_hash, unique_blocks }
    }

    fn row(&self, index: usize, hashed: bool) -> Features {
        let mut row = Features::new();
        for _ in 0..self.shared_count {
            // `Features::cat` is `cat_hash(CatHash::new(value))`; calling the
            // same two steps here keeps both variants on one code path so the
            // measured difference is the hash, not code layout.
            let hash = if hashed {
                self.shared_hash
            } else {
                CatHash::new(black_box(self.shared.as_str()))
            };
            row = row.cat_hash(hash);
        }
        let block = self.unique_blocks.get(index).expect("row index is in range");
        for slot in 0..self.unique_count {
            let start = slot * self.bytes;
            let end = start + self.bytes;
            let value = black_box(block.get(start..end).expect("unique value slice is in range"));
            row = row.cat_hash(CatHash::new(value));
        }
        row
    }
}

fn rounded_shared_count(categories: usize, percent: usize) -> usize {
    (categories * percent + 50) / 100
}

fn build_matrix(args: &Args, measurements: &mut Vec<Measurement>) -> Result<(), Box<dyn Error>> {
    for categories in CATEGORY_COUNTS {
        for bytes in BYTE_LENGTHS {
            for requested_percent in REPEAT_PERCENTS {
                measurements.push(measure_build(categories, bytes, requested_percent, args));
            }
        }
    }
    Ok(())
}

fn measure_build(
    categories: usize,
    bytes: usize,
    requested_percent: usize,
    args: &Args,
) -> Measurement {
    let shared_count = rounded_shared_count(categories, requested_percent);
    let actual_percent = shared_count as f64 * 100.0 / categories as f64;
    let data = BuildData::new(categories, bytes, shared_count, args.rows);
    let prep_ns = if shared_count > 0 {
        let prep_values = [data.shared.as_str()];
        measure_prehash_ns(&prep_values)
    } else {
        0.0
    };
    let prepared_hashes = usize::from(shared_count > 0);
    let verified = verify_build(&data, args.rows);
    let warm = warm_rows(args.rows, args.warmup_percent);
    let (string_ns, hashed_ns) = timed_build(&data, warm, args.rows, args.reps);
    Measurement {
        section: "build",
        case: format!("build-c{categories}-b{bytes}-r{requested_percent}"),
        categories: Some(categories),
        bytes: Some(bytes),
        repeat_requested_pct: Some(requested_percent),
        repeat_actual_pct: Some(actual_percent),
        rows: args.rows,
        prepared_hashes,
        prep_ns,
        prep_per_hash_ns: per_hash(prep_ns, prepared_hashes),
        string_variant: "string-build",
        hashed_variant: "hashed-build",
        string_ns,
        hashed_ns,
        string_rows_per_s: rows_per_second(string_ns),
        hashed_rows_per_s: rows_per_second(hashed_ns),
        ratio: ratio(string_ns, hashed_ns),
        verified,
    }
}

fn per_hash(prep_ns: f64, prepared_hashes: usize) -> f64 {
    if prepared_hashes > 0 { prep_ns / prepared_hashes as f64 } else { 0.0 }
}

fn verify_build(data: &BuildData, rows: usize) -> bool {
    if rows == 0 {
        return true;
    }
    let indexes = if rows > 1 { vec![0, rows - 1] } else { vec![0] };
    indexes.into_iter().all(|index| {
        let string = data.row(index, false);
        let hashed = data.row(index, true);
        format!("{string:?}") == format!("{hashed:?}")
    })
}

fn timed_build(data: &BuildData, warm: usize, rows: usize, reps: usize) -> (f64, f64) {
    const CHUNK_ROWS: usize = 1024;
    let run_chunk = |start_index: usize, end_index: usize, hashed: bool| {
        let start = Instant::now();
        for index in start_index..end_index {
            drop(black_box(data.row(index, hashed)));
        }
        start.elapsed().as_secs_f64() * 1e9
    };
    let warm_run = |hashed: bool| {
        for index in 0..warm {
            drop(black_box(data.row(index, hashed)));
        }
    };
    for _ in 0..2 {
        warm_run(false);
        warm_run(true);
    }
    let mut string_total = 0.0_f64;
    let mut hashed_total = 0.0_f64;
    for repetition in 0..reps {
        let mut start_index = 0_usize;
        let mut chunk = 0_usize;
        while start_index < rows {
            let end_index = (start_index + CHUNK_ROWS).min(rows);
            if (repetition + chunk) % 2 == 0 {
                string_total += run_chunk(start_index, end_index, false);
                hashed_total += run_chunk(start_index, end_index, true);
            } else {
                hashed_total += run_chunk(start_index, end_index, true);
                string_total += run_chunk(start_index, end_index, false);
            }
            start_index = end_index;
            chunk += 1;
        }
    }
    let denominator = (rows * reps) as f64;
    (string_total / denominator, hashed_total / denominator)
}

fn warm_rows(rows: usize, percent: usize) -> usize {
    (rows * percent / 100).max(1).min(rows)
}

fn rows_per_second(ns_per_row: f64) -> f64 {
    if ns_per_row > 0.0 { 1e9 / ns_per_row } else { 0.0 }
}

fn ratio(string_ns: f64, hashed_ns: f64) -> f64 {
    if hashed_ns > 0.0 { string_ns / hashed_ns } else { 0.0 }
}

#[derive(Debug, Clone)]
enum FieldValue {
    Float(f64),
    Category(String),
    Text(String),
}

#[derive(Debug, Clone)]
enum PlannedField {
    Float(f64),
    Category { text: String, shared_hash: Option<CatHash> },
    Text(String),
}

type PlannedRow = Vec<PlannedField>;

fn scoring_cases(args: &Args, measurements: &mut Vec<Measurement>) -> Result<(), Box<dyn Error>> {
    for case in SCORING_CASES {
        let directory = args.corpus.join(case);
        let model = Model::from_path(directory.join("model.cbm"))?;
        let raw_rows = read_rows(&directory.join("rows.tsv"), model.features().kinds())?;
        let (planned, shared_values) = plan_rows(&raw_rows)?;
        let shared_refs: Vec<&str> = shared_values.iter().map(String::as_str).collect();
        let prep_ns = measure_prehash_ns(&shared_refs);
        let verified = verify_scoring(&model, &planned)?;
        let order: Vec<&PlannedRow> =
            (0..args.rows).map(|index| &planned[index % planned.len()]).collect();
        let warm = warm_rows(args.rows, args.warmup_percent);
        let warm_order = order.get(..warm).unwrap_or(order.as_slice());
        let mut scorer = model.scorer()?;
        for _ in 0..2 {
            let _ = run_scoring(&model, &mut scorer, warm_order, false)?;
            let _ = run_scoring(&model, &mut scorer, warm_order, true)?;
        }
        let mut string_samples = Vec::with_capacity(args.reps);
        let mut hashed_samples = Vec::with_capacity(args.reps);
        let mut string_checksum = 0.0_f64;
        let mut hashed_checksum = 0.0_f64;
        for repetition in 0..args.reps {
            if repetition % 2 == 0 {
                let (ns, sum) = run_scoring(&model, &mut scorer, &order, false)?;
                string_samples.push(ns);
                string_checksum += sum;
                let (ns, sum) = run_scoring(&model, &mut scorer, &order, true)?;
                hashed_samples.push(ns);
                hashed_checksum += sum;
            } else {
                let (ns, sum) = run_scoring(&model, &mut scorer, &order, true)?;
                hashed_samples.push(ns);
                hashed_checksum += sum;
                let (ns, sum) = run_scoring(&model, &mut scorer, &order, false)?;
                string_samples.push(ns);
                string_checksum += sum;
            }
        }
        let checksum_ok = string_checksum.to_bits() == hashed_checksum.to_bits();
        let string_ns = median(&string_samples);
        let hashed_ns = median(&hashed_samples);
        let category_count = model.features().categorical_features().count();
        let prepared_hashes = shared_values.len();
        measurements.push(Measurement {
            section: "scoring",
            case: (*case).to_owned(),
            categories: Some(category_count),
            bytes: None,
            repeat_requested_pct: None,
            repeat_actual_pct: None,
            rows: args.rows,
            prepared_hashes,
            prep_ns,
            prep_per_hash_ns: per_hash(prep_ns, prepared_hashes),
            string_variant: "string-end-to-end",
            hashed_variant: "hashed-end-to-end",
            string_ns,
            hashed_ns,
            string_rows_per_s: rows_per_second(string_ns),
            hashed_rows_per_s: rows_per_second(hashed_ns),
            ratio: ratio(string_ns, hashed_ns),
            verified: verified && checksum_ok,
        });
    }
    Ok(())
}

fn parse_float(field: &str) -> Result<f64, String> {
    match field.trim() {
        "nan" | "NaN" => Ok(f64::NAN),
        "inf" | "Infinity" => Ok(f64::INFINITY),
        "-inf" | "-Infinity" => Ok(f64::NEG_INFINITY),
        other => other.parse::<f64>().map_err(|_error| format!("not a float: `{other}`")),
    }
}

fn read_rows(
    path: &std::path::Path,
    kinds: &[FeatureKind],
) -> Result<Vec<Vec<FieldValue>>, Box<dyn Error>> {
    let text = std::fs::read_to_string(path)?;
    let mut rows = Vec::new();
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
        let mut row = Vec::with_capacity(kinds.len());
        for (field, kind) in fields.iter().zip(kinds) {
            row.push(match kind {
                FeatureKind::Float(_) => FieldValue::Float(parse_float(field)?),
                FeatureKind::Category => FieldValue::Category((*field).to_owned()),
                FeatureKind::Text => FieldValue::Text((*field).to_owned()),
            });
        }
        rows.push(row);
    }
    if rows.is_empty() {
        return Err(format!("{} contains no rows", path.display()).into());
    }
    Ok(rows)
}

fn plan_rows(
    raw_rows: &[Vec<FieldValue>],
) -> Result<(Vec<PlannedRow>, Vec<String>), Box<dyn Error>> {
    let mut categories: Vec<&str> = Vec::new();
    for row in raw_rows {
        for field in row {
            if let FieldValue::Category(value) = field {
                categories.push(value.as_str());
            }
        }
    }
    categories.sort_unstable();
    let mut shared_values = Vec::new();
    let mut index = 0_usize;
    while index < categories.len() {
        let mut end = index + 1;
        while end < categories.len() && categories.get(end) == categories.get(index) {
            end += 1;
        }
        if end - index > 1 {
            if let Some(value) = categories.get(index) {
                shared_values.push((*value).to_owned());
            }
        }
        index = end;
    }
    let shared_hashes: Vec<CatHash> =
        shared_values.iter().map(|value| CatHash::new(value)).collect();
    let mut planned = Vec::with_capacity(raw_rows.len());
    for row in raw_rows {
        let mut planned_row = Vec::with_capacity(row.len());
        for field in row {
            planned_row.push(match field {
                FieldValue::Float(value) => PlannedField::Float(*value),
                FieldValue::Text(value) => PlannedField::Text(value.clone()),
                FieldValue::Category(value) => {
                    let shared_hash = shared_values
                        .binary_search(value)
                        .ok()
                        .and_then(|position| shared_hashes.get(position).copied());
                    PlannedField::Category { text: value.clone(), shared_hash }
                }
            });
        }
        planned.push(planned_row);
    }
    Ok((planned, shared_values))
}

fn build_scoring_row(plan: &PlannedRow, hashed: bool) -> Features {
    let mut row = Features::new();
    for field in plan {
        row = match field {
            PlannedField::Float(value) => row.float(*value),
            PlannedField::Category { text, shared_hash } => {
                let hash = if hashed {
                    shared_hash.unwrap_or_else(|| CatHash::new(text))
                } else {
                    CatHash::new(text)
                };
                row.cat_hash(hash)
            }
            PlannedField::Text(value) => row.text(value),
        };
    }
    row
}

fn verify_scoring(model: &Model, planned: &[PlannedRow]) -> Result<bool, Box<dyn Error>> {
    for plan in planned {
        let string = build_scoring_row(plan, false);
        let hashed = build_scoring_row(plan, true);
        if format!("{string:?}") != format!("{hashed:?}") {
            return Ok(false);
        }
        if model.dimension() == 1 {
            let left = model.predict_features(&string)?;
            let right = model.predict_features(&hashed)?;
            if left.to_bits() != right.to_bits() {
                return Ok(false);
            }
        } else {
            let left = model.predict_vector_features(&string)?;
            let right = model.predict_vector_features(&hashed)?;
            if left.len() != right.len()
                || left.iter().zip(&right).any(|(a, b)| a.to_bits() != b.to_bits())
            {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

fn run_scoring(
    model: &Model,
    scorer: &mut Scorer<'_>,
    order: &[&PlannedRow],
    hashed: bool,
) -> Result<(f64, f64), Box<dyn Error>> {
    let start = Instant::now();
    let mut checksum = 0.0_f64;
    for plan in order {
        let row = black_box(build_scoring_row(plan, hashed));
        if model.dimension() == 1 {
            checksum += scorer.predict_features(&row)?;
        } else {
            let values = scorer.predict_vector_features(&row)?;
            for value in values {
                checksum += value.abs();
            }
        }
    }
    let nanoseconds = start.elapsed().as_secs_f64() * 1e9 / order.len() as f64;
    Ok((nanoseconds, checksum))
}

#[cfg(test)]
mod tests {
    use super::{Measurement, ensure_verified, rounded_shared_count};

    fn measurement(verified: bool) -> Measurement {
        Measurement {
            section: "build",
            case: "case".to_owned(),
            categories: None,
            bytes: None,
            repeat_requested_pct: None,
            repeat_actual_pct: None,
            rows: 1,
            prepared_hashes: 0,
            prep_ns: 0.0,
            prep_per_hash_ns: 0.0,
            string_variant: "string",
            hashed_variant: "hashed",
            string_ns: 0.0,
            hashed_ns: 0.0,
            string_rows_per_s: 0.0,
            hashed_rows_per_s: 0.0,
            ratio: 0.0,
            verified,
        }
    }

    #[test]
    fn verification_failures_are_reported_as_errors() {
        let passed = [measurement(true), measurement(true)];
        assert_eq!(ensure_verified(&passed), Ok(()));
        let failed = [measurement(true), measurement(false)];
        assert_eq!(ensure_verified(&failed), Err("verification failed: case".to_owned()));
    }

    #[test]
    fn repeated_feature_counts_are_rounded_and_reported() {
        assert_eq!(rounded_shared_count(1, 0), 0);
        assert_eq!(rounded_shared_count(1, 50), 1);
        assert_eq!(rounded_shared_count(8, 50), 4);
        assert_eq!(rounded_shared_count(8, 90), 7);
        assert_eq!(rounded_shared_count(128, 90), 115);
        assert_eq!(rounded_shared_count(128, 100), 128);
    }
}
