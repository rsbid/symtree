//! Result formatting.
//!
//! Both formats carry the same numbers. `tsv` is the interchange format: every
//! implementation under comparison emits the same header, so the files can be
//! concatenated and read by a spreadsheet without extra tooling.

use std::io::{self, Write};

use crate::cli::Format;

/// One completed benchmark case for one implementation.
#[derive(Debug, Clone)]
pub struct Measurement {
    /// Implementation name (`symtree`, `catboost-cpp`, `python-catboost`).
    pub implementation: String,
    /// Corpus case directory.
    pub case: String,
    /// Training depth, when the implementation can report it.
    pub depth: Option<usize>,
    /// Number of trees.
    pub trees: usize,
    /// Flat feature count.
    pub features: usize,
    /// Rows in one timed run.
    pub rows: usize,
    /// Median model load time, milliseconds.
    pub load_ms: f64,
    /// Median per-row latency, nanoseconds.
    pub per_row_ns: f64,
    /// p99 per-row latency over repeated runs, nanoseconds.
    pub per_row_p99_ns: f64,
    /// Median batch latency per row, nanoseconds.
    pub batch_ns: f64,
    /// p99 batch latency per row over repeated runs, nanoseconds.
    pub batch_p99_ns: f64,
    /// Fastest per-row repetition, nanoseconds per row.
    pub per_row_min_ns: f64,
    /// Slowest per-row repetition, nanoseconds per row.
    pub per_row_max_ns: f64,
    /// Every per-row repetition, in run order.
    pub per_row_samples_ns: Vec<f64>,
    /// Fastest batch repetition, nanoseconds per row.
    pub batch_min_ns: f64,
    /// Slowest batch repetition, nanoseconds per row.
    pub batch_max_ns: f64,
    /// Every batch repetition, in run order.
    pub batch_samples_ns: Vec<f64>,
    /// `per_row_ns / batch_ns`; above one means the batch path is faster.
    pub speedup: f64,
    /// Batch throughput, rows per second.
    pub rows_per_s: f64,
    /// Allocations made by one single-row prediction.
    pub predict_allocations: u64,
    /// Bytes requested by one single-row prediction.
    pub predict_bytes: u64,
    /// Allocations made by one batch prediction.
    pub batch_allocations: u64,
    /// Bytes requested by one batch prediction.
    pub batch_bytes: u64,
    /// Sum of all predictions, to keep the work observable.
    pub checksum: f64,
}

/// Writes the measurements in the requested format.
///
/// # Errors
///
/// Returns the underlying write error, for example when the pipe is closed.
pub fn write(measurements: &[Measurement], format: Format) -> io::Result<()> {
    let stdout = io::stdout();
    let mut output = stdout.lock();
    match format {
        Format::Table => table(&mut output, measurements),
        Format::Tsv => tsv(&mut output, measurements),
    }
}

fn table(output: &mut impl Write, measurements: &[Measurement]) -> io::Result<()> {
    writeln!(
        output,
        "{:<13} {:>5} {:>5} {:>8} {:>9} {:>11} {:>17} {:>11} {:>17} {:>7} {:>11}",
        "case",
        "depth",
        "trees",
        "features",
        "load_ms",
        "row_ns",
        "row_range",
        "batch_ns",
        "batch_range",
        "speedup",
        "rows/s"
    )?;
    for item in measurements {
        let depth = item.depth.map_or_else(|| "-".to_owned(), |value| value.to_string());
        let row_range = format!("{:.1}..{:.1}", item.per_row_min_ns, item.per_row_max_ns);
        let batch_range = format!("{:.1}..{:.1}", item.batch_min_ns, item.batch_max_ns);
        writeln!(
            output,
            "{:<13} {:>5} {:>5} {:>8} {:>9.3} {:>11.3} {:>17} {:>11.3} {:>17} {:>7.3} {:>11.0}",
            item.case,
            depth,
            item.trees,
            item.features,
            item.load_ms,
            item.per_row_ns,
            row_range,
            item.batch_ns,
            batch_range,
            item.speedup,
            item.rows_per_s,
        )?;
    }
    writeln!(
        output,
        "\nallocation checks: predict={} events, batch={} events; checksum={:.9}",
        max_predict_allocations(measurements),
        max_batch_allocations(measurements),
        total_checksum(measurements),
    )
}

fn tsv(output: &mut impl Write, measurements: &[Measurement]) -> io::Result<()> {
    writeln!(
        output,
        "impl\tcase\tdepth\ttrees\tfeatures\trows\tload_ms\tper_row_median_ns\tper_row_p99_ns\t\
         batch_median_ns\tbatch_p99_ns\tspeedup\trows_per_s\tpredict_allocs\tpredict_bytes\t\
         batch_allocs\tbatch_bytes\tper_row_min_ns\tper_row_max_ns\tper_row_samples_ns\t\
         batch_min_ns\tbatch_max_ns\tbatch_samples_ns\tchecksum"
    )?;
    for item in measurements {
        let depth = item.depth.map_or_else(|| "-".to_owned(), |value| value.to_string());
        writeln!(
            output,
            "{}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.0}\t{}\t{}\t{}\t{}\t{:.3}\t{:.3}\t{}\t{:.3}\t{:.3}\t{}\t{:.9}",
            item.implementation,
            item.case,
            depth,
            item.trees,
            item.features,
            item.rows,
            item.load_ms,
            item.per_row_ns,
            item.per_row_p99_ns,
            item.batch_ns,
            item.batch_p99_ns,
            item.speedup,
            item.rows_per_s,
            item.predict_allocations,
            item.predict_bytes,
            item.batch_allocations,
            item.batch_bytes,
            item.per_row_min_ns,
            item.per_row_max_ns,
            samples(&item.per_row_samples_ns),
            item.batch_min_ns,
            item.batch_max_ns,
            samples(&item.batch_samples_ns),
            item.checksum,
        )?;
    }
    Ok(())
}

fn samples(values: &[f64]) -> String {
    values.iter().map(|value| format!("{value:.3}")).collect::<Vec<_>>().join(";")
}

enum AllocationKind {
    Predict,
    Batch,
}

fn item_allocations(measurements: &[Measurement], kind: AllocationKind) -> u64 {
    measurements
        .iter()
        .map(|item| match kind {
            AllocationKind::Predict => item.predict_allocations,
            AllocationKind::Batch => item.batch_allocations,
        })
        .max()
        .unwrap_or(0)
}

fn max_predict_allocations(measurements: &[Measurement]) -> u64 {
    item_allocations(measurements, AllocationKind::Predict)
}

fn max_batch_allocations(measurements: &[Measurement]) -> u64 {
    item_allocations(measurements, AllocationKind::Batch)
}

fn total_checksum(measurements: &[Measurement]) -> f64 {
    measurements.iter().map(|item| item.checksum).sum()
}

#[cfg(test)]
mod tests {
    use super::{Measurement, tsv};

    fn sample() -> Measurement {
        Measurement {
            implementation: "symtree".to_owned(),
            case: "case".to_owned(),
            depth: Some(6),
            trees: 10,
            features: 3,
            rows: 100,
            load_ms: 1.5,
            per_row_ns: 10.0,
            per_row_p99_ns: 11.0,
            batch_ns: 9.0,
            batch_p99_ns: 10.0,
            per_row_min_ns: 9.5,
            per_row_max_ns: 11.5,
            per_row_samples_ns: vec![10.0, 11.0, 9.5, 11.5, 10.5],
            batch_min_ns: 8.5,
            batch_max_ns: 10.5,
            batch_samples_ns: vec![9.0, 10.0, 8.5, 10.5, 9.5],
            speedup: 1.11,
            rows_per_s: 111_111.0,
            predict_allocations: 0,
            predict_bytes: 0,
            batch_allocations: 1,
            batch_bytes: 800,
            checksum: 1.0,
        }
    }

    #[test]
    fn tsv_header_matches_the_reference_columns() {
        let mut output = Vec::new();
        tsv(&mut output, &[sample()]).expect("write succeeds");
        let text = String::from_utf8(output).expect("utf-8");
        let mut lines = text.lines();
        let header = lines.next().expect("header");
        assert!(header.starts_with("impl\tcase\tdepth"));
        assert!(header.contains("batch_median_ns"));
        assert!(header.contains("per_row_samples_ns"));
        assert_eq!(lines.count(), 1);
    }
}
