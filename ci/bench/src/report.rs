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
        "{:<13} {:>5} {:>5} {:>8} {:>9} {:>11} {:>11} {:>7} {:>11} {:>8}",
        "case",
        "depth",
        "trees",
        "features",
        "load_ms",
        "row_ns",
        "batch_ns",
        "speedup",
        "rows/s",
        "p99_ns"
    )?;
    for item in measurements {
        let depth = item.depth.map_or_else(|| "-".to_owned(), |value| value.to_string());
        writeln!(
            output,
            "{:<13} {:>5} {:>5} {:>8} {:>9.3} {:>11.1} {:>11.1} {:>7.2} {:>11.0} {:>8.1}",
            item.case,
            depth,
            item.trees,
            item.features,
            item.load_ms,
            item.per_row_ns,
            item.batch_ns,
            item.speedup,
            item.rows_per_s,
            item.batch_p99_ns,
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
         batch_allocs\tbatch_bytes\tchecksum"
    )?;
    for item in measurements {
        let depth = item.depth.map_or_else(|| "-".to_owned(), |value| value.to_string());
        writeln!(
            output,
            "{}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.3}\t{:.0}\t{}\t{}\t{}\t{}\t{:.9}",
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
            item.checksum,
        )?;
    }
    Ok(())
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
        assert_eq!(lines.count(), 1);
    }
}
