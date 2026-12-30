//! Hash a category once and reuse it across rows and models.
#![expect(clippy::print_stdout, reason = "the example prints scores")]

use symtree::{CatHash, Features, Model};

fn main() -> Result<(), symtree::Error> {
    let model = Model::from_path("model.cbm")?;
    let city = CatHash::new("Moscow");

    // Reuse the shared city hash in rows with different devices.
    for device in ["mobile", "desktop"] {
        let row = Features::new().cat_hash(city).cat(device);
        let candidate_score: f64 = model.predict_features(&row)?;
        println!("{candidate_score}");
    }

    // A whole row can be scored by any model with the same flat feature layout.
    let row = Features::new().cat_hash(city).cat_hash(CatHash::new("mobile"));
    let reused_score: f64 = model.predict_features(&row)?;
    println!("{reused_score}");

    // Import a signed hash computed by `GetStringCatFeatureHash` in the CatBoost C API.
    // `from_raw` accepts any `i32` without validating its origin; an arbitrary value
    // can produce a wrong prediction.
    let imported = CatHash::from_raw(605_890_862_i32);
    let imported_row = Features::new().cat_hash(imported).cat_hash(CatHash::new("mobile"));
    let imported_score: f64 = model.predict_features(&imported_row)?;
    println!("{imported_score}");
    Ok(())
}
