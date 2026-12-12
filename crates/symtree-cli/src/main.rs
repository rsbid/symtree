//! `sym` — score and inspect CatBoost models with `symtree`.
//!
//! ```text
//! sym predict --model model.cbm --input rows.tsv [--header] [--format tsv|csv]
//! sym inspect model.cbm
//! sym hash model.cbm
//! sym bench model.cbm [--rows 100000]
//! ```
//!
//! Every command reports a failure on stderr and exits non-zero: a usage error
//! exits `2`, a model or row error exits `1`. No command panics on bad input.

#![forbid(unsafe_code)]

#[expect(
    clippy::redundant_pub_crate,
    reason = "the module is crate-private; `pub` would trip `unreachable_pub`"
)]
mod args;
#[expect(
    clippy::redundant_pub_crate,
    reason = "the module is crate-private; `pub` would trip `unreachable_pub`"
)]
mod commands;
#[expect(
    clippy::redundant_pub_crate,
    reason = "the module is crate-private; `pub` would trip `unreachable_pub`"
)]
mod error;

use std::io::{self, Write};
use std::process::ExitCode;

use error::CliError;

fn main() -> ExitCode {
    let command = match args::parse(std::env::args_os().collect()) {
        Ok(command) => command,
        Err(error) => return report(&error),
    };
    let stdout = io::stdout();
    let mut out = stdout.lock();
    match commands::run(command, &mut out) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => report(&error),
    }
}

/// Print a failure on stderr and translate it into the process exit code.
fn report(error: &CliError) -> ExitCode {
    // A closed downstream pipe (`sym predict ... | head`) is not a failure.
    if let CliError::Output(source) = error {
        if source.kind() == io::ErrorKind::BrokenPipe {
            return ExitCode::SUCCESS;
        }
    }
    let stderr = io::stderr();
    let mut err = stderr.lock();
    if writeln!(err, "sym: {error}").is_err() {
        return ExitCode::FAILURE;
    }
    if matches!(error, CliError::Usage(_)) { ExitCode::from(2_u8) } else { ExitCode::FAILURE }
}
