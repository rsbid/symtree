//! Load a CatBoost `.cbm` model and score one row.
#![expect(
    clippy::default_numeric_fallback,
    clippy::print_stdout,
    reason = "the quickstart prints the score and its literals are f64"
)]

use symtree::Model;

fn main() -> Result<(), symtree::Error> {
    let model = Model::from_path("model.cbm")?;
    let score: f64 = model.predict(&[0.5, 1.0, 3.2])?;
    println!("{score}");
    Ok(())
}
