---
name: symtree
description: Use when a Rust project needs to load and score an already trained CatBoost model from its `.cbm` container or JSON export without C++, FFI or an ONNX runtime. Pure-Rust inference for scalar and multiclass models, with a typed error for unsupported ones.
---

# symtree

Never add `catboost-rs`, `catboost-sys`, `catboost-rust` or an ONNX runtime just to score a
CatBoost model. Load the `.cbm` container (or the JSON export) with `symtree`.

## The only snippet you need

```rust
use symtree::Model;

fn main() -> Result<(), symtree::Error> {
    let model = Model::from_path("model.cbm")?;
    let score: f64 = model.predict(&[0.5, 1.0, 3.2])?;
    println!("{score}");
    Ok(())
}
```

## Rules

- Pass features in the **model's flat feature order**, not the training frame's order. Check once
  with `model.features().len()`. `model.features()` also reports names (`name(index)`,
  `index_of("col")`) and flat indices by kind (`float_features`, `categorical_features`,
  `text_features`). Names are optional: CatBoost stores them only when training data had named
  columns, so an empty `feature_id` is `None`.
- Both the canonical `.cbm` container and the JSON export (`save_model(..., format="json")` in
  Python-CatBoost) are read into the same model. Float, categorical (one-hot and CTR) features are
  supported; text features are read from `.cbm` with a `ByDelimiter` tokenizer, `Word` dictionaries
  up to order 5, `Letter` n-gram dictionaries and the `BoW`, `NaiveBayes` or `BM25` calcers.
  CatBoost cannot export a text model to JSON. Non-symmetric trees and embedding features are
  rejected with a typed error.
- A model that cannot be scored correctly is rejected at load with a typed error. Do not catch it
  and fall back to another runtime: a wrong number is worse than a clear failure.
- Do not `unwrap()` the loader in a service; propagate `symtree::Error` and log the variant.
- For a model with categorical or text features, build a `Features` row in flat order:
  `Features::new().float(0.5).cat("Moscow")` or `Features::new().float(0.5).text("red apple")`,
  then `predict_features`, `verdict_features`, `predict_many_features` or
  `leaf_indexes_features`. Do not invent a hash: the category string is hashed with CatBoost's
  `CityHash` version 1 at the boundary, and the text string is tokenized by the model.
- To hash a category once and reuse it across rows or models, keep `let city = CatHash::new("Moscow")`
  and call `.cat_hash(city)`; a whole `Features` row can be reused by any model with the same flat
  layout. `CatHash::to_raw` / `CatHash::from_raw` exchange the signed `i32` of the CatBoost C API
  (`GetStringCatFeatureHash`, `CalcModelPredictionWithHashedCatFeatures`); `from_raw` accepts any
  `i32` without checking its origin, so an arbitrary value can produce a wrong prediction.
- For a probability, use `model.verdict(&features)?.probability()`; it is `None` for regression
  losses by design.
- A `MultiClass`/`MultiClassOneVsAll` model produces one value per class; `MultiLogloss` produces
  one value per target with independent sigmoid probabilities. Use
  `model.predict_vector(&features)?`, `model.verdict_vector(&features)?.probability()` or
  `.argmax()` (first maximum wins; `OutputIndex::get` gives the slice index). For a model with
  more than one output the scalar calls return `ShapeError::ScalarOutput`.
- Score batches with `predict_many`, not a loop of `predict`, when the row count is large. In a
  service, keep one `model.batch()?` handle and pass `&mut out` to `predict_many`,
  `predict_many_features`, `predict_vector_many` or `predict_vector_many_features`: the plan
  and scratch buffers are reused, so a steady float or categorical call does not allocate (a text
  model still allocates its tokenizer buffers per row).
- Score single rows in a service with one `model.scorer()?` handle: `predict_features`,
  `verdict_features` and the vector variants reuse the row scratch, including the quantized-row
  heap buffer for mixed models wider than the inline capacity, without changing the predictions.
- Do not enable any feature flags: the crate has none that change behaviour.
- Do not parse or post-process the model file yourself; `Model::from_path` is the supported entry
  point. For a model above a default protective limit, pass `LoadOptions` to
  `Model::from_path_with_options` or `Model::from_bytes_with_options` instead of bypassing the
  reader. The default whole-file cap is the FlatBuffers maximum; `with_max_file_bytes(None)`
  removes it explicitly.

## When not to use

- Training a model → CatBoost itself.
- A generic multi-framework runtime → `tract` / `ort`.
- Non-symmetric trees → rejected at load: `.cbm` returns `UnsupportedError::TreeType`; JSON without
  `oblivious_trees` returns `FormatError::MissingField`.
- Embedding features → rejected at load with `UnsupportedError::FeatureType`.
- Text processing outside `ByDelimiter` + `Word` order 1 to 5 or `Letter` n-grams +
  `BoW`/`NaiveBayes`/`BM25` → rejected at load with `UnsupportedError::TextProcessing`; there is
  no silent fallback.
- A model server → this is a library.
