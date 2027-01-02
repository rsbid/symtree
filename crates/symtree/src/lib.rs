//! CatBoost model inference in pure Rust.
//!
//! `symtree` reads a trained CatBoost model and scores a feature vector with
//! the same semantics as the reference implementation: float features are
//! compared as `f32`, the comparison is strictly `>`, and the leaf index is
//! assembled from the split decisions in model order.
//!
//! Both the canonical `.cbm` container and the JSON export are read into the
//! same model. Float, categorical, one-hot and CTR features are supported, and
//! text features are read from `.cbm` with a `ByDelimiter` tokenizer, `Word`
//! dictionaries up to five-gram or `Letter` n-gram dictionaries, and the `BoW`,
//! `NaiveBayes` or `BM25` calcers. CatBoost cannot export a text model to JSON.
//! Vector losses (`MultiClass`, `MultiClassOneVsAll`, `MultiLogloss`) return one value per
//! class or target. A scalar call on a model with multiple outputs returns
//! `ShapeError::ScalarOutput`. Embedding features and multiclass layouts that need output
//! positions inserted or reordered are unsupported; a
//! model that is not supported is rejected at load with a typed error rather
//! than scored approximately. A model with categorical or text features is
//! scored through [`Features`], which carries the category strings and text
//! values. Loading applies protective limits; [`LoadOptions`] adjusts them
//! through [`Model::from_path_with_options`], [`Model::from_bytes_with_options`]
//! and [`Model::from_json_with_options`], while the default entry points keep
//! the documented limits and a whole-file cap equal to the `FlatBuffers`
//! maximum (2 147 483 647 bytes).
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
//! frame's column order. `Model::features()` reports the expected length, the
//! kind of every feature and the names CatBoost recorded; an empty
//! `feature_id` is reported as no name.
//!
//! # Category hashes
//!
//! [`Features::cat`] hashes a category string when it is pushed. To hash a
//! value once and reuse it across rows or models, keep a [`CatHash`] and pass
//! it to [`Features::cat_hash`]. A whole [`Features`] row can also be reused
//! directly by any model with the same flat feature layout.
//!
//! ```no_run
//! use symtree::{CatHash, Features, Model};
//!
//! fn main() -> Result<(), symtree::Error> {
//!     let model = Model::from_path("model.cbm")?;
//!     let city = CatHash::new("Moscow");
//!     let device = CatHash::new("mobile");
//!     let row = Features::new().cat_hash(city).cat_hash(device).float(0.5);
//!     let score: f64 = model.predict_features(&row)?;
//!     println!("{score}");
//!     Ok(())
//! }
//! ```
//!
//! [`CatHash::to_raw`] returns the signed `i32` representation of CatBoost's
//! `GetStringCatFeatureHash`, and [`CatHash::from_raw`] imports a hash from the
//! C API or `CalcModelPredictionWithHashedCatFeatures`. `from_raw` accepts
//! every `i32` without validating where it came from; an arbitrary value can
//! produce a wrong prediction.
#![forbid(unsafe_code)]
#![deny(missing_docs)]

#[expect(
    clippy::redundant_pub_crate,
    reason = "the module is crate-private; `pub` would trip `unreachable_pub`"
)]
mod assemble;
#[expect(
    clippy::redundant_pub_crate,
    reason = "the module is crate-private; `pub` would trip `unreachable_pub`"
)]
mod batch;
#[expect(
    clippy::redundant_pub_crate,
    reason = "the module is crate-private; `pub` would trip `unreachable_pub`"
)]
mod border_rows;
#[expect(
    clippy::redundant_pub_crate,
    reason = "the module is crate-private; `pub` would trip `unreachable_pub`"
)]
mod cbm;
#[expect(
    clippy::redundant_pub_crate,
    reason = "the module is crate-private; `pub` would trip `unreachable_pub`"
)]
mod ctr;
mod error;
#[expect(
    clippy::redundant_pub_crate,
    reason = "the module is crate-private; `pub` would trip `unreachable_pub`"
)]
mod feature_kernel;
#[expect(
    clippy::redundant_pub_crate,
    reason = "the module is crate-private; `pub` would trip `unreachable_pub`"
)]
mod features;
#[expect(
    clippy::redundant_pub_crate,
    reason = "the module is crate-private; `pub` would trip `unreachable_pub`"
)]
mod float_batch;
#[expect(
    clippy::redundant_pub_crate,
    reason = "the module is crate-private; `pub` would trip `unreachable_pub`"
)]
mod float_bins;
#[expect(
    clippy::redundant_pub_crate,
    reason = "the module is crate-private; `pub` would trip `unreachable_pub`"
)]
mod float_kernel;
#[expect(
    clippy::redundant_pub_crate,
    reason = "the module is crate-private; `pub` would trip `unreachable_pub`"
)]
mod hash;
#[expect(
    clippy::redundant_pub_crate,
    reason = "the module is crate-private; `pub` would trip `unreachable_pub`"
)]
mod json;
#[expect(
    clippy::redundant_pub_crate,
    reason = "the module is crate-private; `pub` would trip `unreachable_pub`"
)]
mod leaf_sum;
#[expect(
    clippy::redundant_pub_crate,
    reason = "the module is crate-private; `pub` would trip `unreachable_pub`"
)]
mod levels;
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
#[expect(
    clippy::redundant_pub_crate,
    reason = "the module is crate-private; `pub` would trip `unreachable_pub`"
)]
mod predict;
#[expect(
    clippy::redundant_pub_crate,
    reason = "the module is crate-private; `pub` would trip `unreachable_pub`"
)]
mod row;
mod scorer;
#[expect(
    clippy::redundant_pub_crate,
    reason = "the module is crate-private; `pub` would trip `unreachable_pub`"
)]
mod strips;
#[expect(
    clippy::redundant_pub_crate,
    reason = "the module is crate-private; `pub` would trip `unreachable_pub`"
)]
mod text;
#[expect(
    clippy::redundant_pub_crate,
    reason = "the module is crate-private; `pub` would trip `unreachable_pub`"
)]
mod types;

pub use batch::Batch;
pub use error::{Error, FormatError, ShapeError, UnsupportedError};
pub use features::{CatHash, Features};
pub use limits::LoadOptions;
pub use loss::Loss;
pub use model::{Bias, FeatureMap, Model, OutputIndex, Scale, VectorVerdict, Verdict};
pub use scorer::Scorer;
pub use types::{FeatureKind, NanMode};
