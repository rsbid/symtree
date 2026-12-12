//! The errors `sym` reports.
//!
//! A CLI error is either a usage mistake, a file that cannot be read, a model
//! that `symtree` rejects, a row that does not fit the model, or a write to the
//! output that failed. Each variant carries what the message needs, so a failure
//! names the file, the line or the column.

use std::fmt;
use std::io;
use std::path::PathBuf;

/// Why one `sym` invocation failed.
#[derive(Debug)]
pub(crate) enum CliError {
    /// The command line is wrong; the exit code is `2`.
    Usage(String),
    /// A file could not be read or written.
    Io {
        /// The file the operation was aimed at.
        path: PathBuf,
        /// The OS error.
        source: io::Error,
    },
    /// `symtree` rejected the model.
    Model(symtree::Error),
    /// A row has a different number of fields than the model expects.
    RowShape {
        /// 1-based input line.
        line: usize,
        /// Number of features the model expects.
        expected: usize,
        /// Number of fields the line carries.
        actual: usize,
    },
    /// A float field is not a number.
    Number {
        /// 1-based input line.
        line: usize,
        /// 1-based column in that line.
        column: usize,
    },
    /// A CSV line is malformed.
    Csv {
        /// 1-based input line.
        line: usize,
        /// What is wrong with the quoting.
        reason: &'static str,
    },
    /// The model rejected one row.
    Row {
        /// 1-based input line.
        line: usize,
        /// The typed scoring error.
        source: symtree::Error,
    },
    /// Writing to the process output failed.
    Output(io::Error),
}

impl fmt::Display for CliError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Usage(message) => write!(formatter, "{message}"),
            Self::Io { path, source } => {
                write!(formatter, "{}: {source}", path.display())
            }
            Self::Model(source) => write!(formatter, "{source}"),
            Self::RowShape { line, expected, actual } => {
                write!(formatter, "row {line}: expected {expected} fields, got {actual}")
            }
            Self::Number { line, column } => {
                write!(formatter, "row {line} column {column}: not a number")
            }
            Self::Csv { line, reason } => write!(formatter, "row {line}: {reason}"),
            Self::Row { line, source } => write!(formatter, "row {line}: {source}"),
            Self::Output(source) => write!(formatter, "cannot write output: {source}"),
        }
    }
}

impl std::error::Error for CliError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } | Self::Output(source) => Some(source),
            Self::Model(source) | Self::Row { source, .. } => Some(source),
            Self::Usage(_) | Self::RowShape { .. } | Self::Number { .. } | Self::Csv { .. } => None,
        }
    }
}
