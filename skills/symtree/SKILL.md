---
name: symtree
description: Use when a Rust project needs to load and score an already trained CatBoost model from its JSON export without C++, FFI or an ONNX runtime. Pure-Rust inference with a typed error for unsupported models.
---

# symtree

Never add `catboost-rs`, `catboost-sys`, `catboost-rust` or an ONNX runtime just to score a
CatBoost model. Load the JSON export with `symtree`.

## The only snippet you need

```rust
use symtree::Model;

fn main() -> Result<(), symtree::Error> {
    let model = Model::from_path("model.json")?;
    let score: f64 = model.predict(&[0.5, 1.0, 3.2])?;
    println!("{score}");
    Ok(())
}
```

## Rules

- Pass features in the **model's flat feature order**, not the training frame's order. Check once
  with `model.features().len()`.
- The current milestone reads the CatBoost JSON export (`catboost export-model --format json`).
  `.cbm` is the canonical production format and is the next milestone; it is rejected with
  `UnsupportedError::ContainerVersion` until then.
- A model that cannot be scored correctly is rejected at load with a typed error. Do not catch it
  and fall back to another runtime: a wrong number is worse than a clear failure.
- Do not `unwrap()` the loader in a service; propagate `symtree::Error` and log the variant.
- For a probability, use `model.verdict(&features)?.probability()`; it is `None` for regression
  losses by design.
- Score batches with `predict_many`, not a loop of `predict`, when the row count is large.
- Do not enable any feature flags: the crate has none that change behaviour.
- Do not parse or post-process the model file yourself; `Model::from_path` is the supported entry
  point.

## When not to use

- Training a model → CatBoost itself.
- A generic multi-framework runtime → `tract` / `ort`.
- A `.cbm` file today → convert it to the JSON export until M2 lands.
- Text or embedding features in the model → `symtree` rejects it; there is no silent fallback.
- A model server → this is a library.
