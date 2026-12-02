//! CatBoost model inference in pure Rust.
//!
//! `symtree` reads a trained CatBoost model and scores a feature vector with
//! the same semantics as the reference implementation: float features are
//! compared as `f32`, the comparison is strictly `>`, and the leaf index is
//! assembled from the split decisions in model order.
//!
//! Both the canonical `.cbm` container and the JSON export are read into the
//! same model. Categorical, one-hot, CTR, text and embedding features are the
//! next milestones; a model that is not supported is rejected at load with a
//! typed error rather than scored approximately.
//!
//! # Example
//!
//! ```no_run
//! use symtree::Model;
//!
//! fn main() -> Result<(), symtree::Error> {
//!     let model = Model::from_path("model.cbm")?;
//!     let score: f64 = model.predict(&[0.5, 1.0, 3.2])?;
//!     println!("{score}");
//!     Ok(())
//! }
//! ```
//!
//! Features are passed in the model's flat feature order, not the training
//! frame's column order. `Model::features()` reports the expected length.
#![forbid(unsafe_code)]
#![deny(missing_docs)]

#[expect(
    clippy::redundant_pub_crate,
    reason = "the module is crate-private; `pub` would trip `unreachable_pub`"
)]
mod cbm;
mod error;
#[expect(
    clippy::redundant_pub_crate,
    reason = "the module is crate-private; `pub` would trip `unreachable_pub`"
)]
mod json;
#[expect(
    clippy::redundant_pub_crate,
    reason = "the module is crate-private; `pub` would trip `unreachable_pub`"
)]
mod limits;
#[expect(
    clippy::redundant_pub_crate,
    reason = "the module is crate-private; `pub` would trip `unreachable_pub`"
)]
mod loss;
#[expect(
    clippy::redundant_pub_crate,
    reason = "the module is crate-private; `pub` would trip `unreachable_pub`"
)]
mod model;
mod predict;
#[expect(
    clippy::redundant_pub_crate,
    reason = "the module is crate-private; `pub` would trip `unreachable_pub`"
)]
mod types;

pub use error::{Error, FormatError, ShapeError, UnsupportedError};
pub use loss::Loss;
pub use model::{FeatureMap, Model, Verdict};
pub use types::NanMode;
