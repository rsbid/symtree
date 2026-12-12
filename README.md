# symtree

CatBoost model inference in pure Rust. Reads CatBoost `.cbm` and JSON exports directly — no C++, no
FFI, no unsafe, zero dependencies.

```rust
use symtree::Model;

fn main() -> Result<(), symtree::Error> {
    let model = Model::from_path("model.cbm")?;
    let score: f64 = model.predict(&[0.5, 1.0, 3.2])?;
    println!("{score}");
    Ok(())
}
```

The score matches the reference CatBoost prediction within the tolerance recorded in the corpus
manifest; the same model and the same features always produce the same number within one build.
Features are passed in the model's flat feature order, not the training frame's column order.

## Status

It reads the canonical `.cbm` container and the JSON export, float and categorical features
(one-hot and CTR), text features from `.cbm`, scalar losses and the multiclass losses. Both reader
paths produce the same predictions on the golden corpus; CatBoost cannot export a text model to
JSON, so text cases are `.cbm`-only.

| Item | Status |
|---|---|
| CatBoost `.cbm` container (`CBM1`) | yes |
| CatBoost JSON export (`export-model --format json`) | yes |
| Float features, `NaN` via `nan_mode` | yes |
| Categorical features (one-hot) | yes |
| CTR features, including combinations and float splits | yes |
| `Logloss`, `CrossEntropy` | yes |
| `RMSE`, `MAE`, `Quantile`, `MAPE` | yes |
| `MultiClass`, `MultiClassOneVsAll` | yes, through the vector methods |
| Text features (`ByDelimiter`; `Word` order 1–5, `Letter` n-grams; `BoW`, `NaiveBayes`, `BM25`) | yes, from `.cbm` only |
| Embedding features | rejected with a typed error |
| Training, conversion, serving | out of scope |

CTR tables are the six layouts CatBoost writes: `Borders`, `Buckets`, `BinarizedTargetMeanValue`,
`FloatTargetMeanValue`, `Counter` and `FeatureFreq`. A category is hashed with the same `CityHash`
version 1 the reference uses, so a projection lookup lands on the same bucket.

An unsupported model is rejected at load with a typed error. It is never scored "as well as
possible": a wrong number is worse than a clear refusal.

## Supported CatBoost versions

The minimum supported version is CatBoost **1.2.10**, the version that generated `corpus/v1`.
Older releases are not claimed. A newer release is added to
[`ci/version-matrix/versions.toml`](ci/version-matrix/versions.toml) only after the full matrix is
green: `scripts/version_matrix.py` trains every golden case with that version, scores the generated
corpus with the library and writes the raw result under
[`ci/version-matrix/results/`](ci/version-matrix/results/). The list is tested compatibility, not a
runtime allowlist: the reader rejects an unknown container/core version with
`UnsupportedError::ContainerVersion` and does not reject a model just because `model_info` names a
training version outside the list.

## Which call do I need?

| You want | Do this |
|---|---|
| Load a CatBoost model (`.cbm` or JSON) | `Model::from_path("model.cbm")?` |
| Get the probability, not the logit | `model.verdict(&features)?.probability()` |
| Score many rows | `model.predict_many(&rows)?` |
| Load from memory | `Model::from_bytes(&bytes)?` |
| Load JSON text you already hold | `Model::from_json(&text)?` |
| Check the expected feature count | `model.features().len()` |
| Read feature names or find a feature by name | `model.features().name(index)`, `.index_of("name")` |
| List float, categorical or text feature indices | `.float_features()`, `.categorical_features()`, `.text_features()` |
| Score a model with categorical or text features | `model.predict_features(&row)?` |
| Score many mixed rows | `model.predict_many_features(&rows)?` |
| Score a batch with a reusable buffer | `model.batch()?.predict_many(&rows, &mut out)?` |
| Get one value per class (multiclass) | `model.predict_vector(&features)?` |
| Get one probability per class | `model.verdict_vector(&features)?.probability()` |
| Get the winning class | `model.verdict_vector(&features)?.argmax()` |

`probability()` is `Some` only for classification losses; it is `None` for regression and unknown
losses by design. A scalar call on a model with more than one output value returns
`ShapeError::ScalarOutput` rather than truncating the vector: for a multiclass model use the vector
methods.

For a long-running service, keep one `Model::batch()` handle and call its `*_into` methods: the
split plan and the scratch buffers are built once, and a steady float or categorical call writes
into the caller's vector without allocating (a text model still allocates its tokenizer buffers per
row). The convenience `*_many` methods use the same plan from 64 rows on.

A model with categorical features takes a `Features` row, built in the model's flat feature order:

```rust
use symtree::{Features, Model};

let model = Model::from_path("model.cbm")?;
let row = Features::new().float(0.5).cat("Moscow");
let score: f64 = model.predict_features(&row)?;
```

The category string is hashed once when the value is pushed; prediction reuses the hash.

A model with text features also takes a `Features` row; the model applies the tokenizer and the
bag-of-words calcer stored in the `.cbm`:

```rust
use symtree::{Features, Model};

let model = Model::from_path("model.cbm")?;
let row = Features::new().float(0.5).text("red apple");
let score: f64 = model.predict_features(&row)?;
```

Text support covers `ByDelimiter` tokenization; `Word` dictionaries of order 1 to 5, including
`skip_step` and the end-of-sentence policy; `Letter` n-gram dictionaries with the end-of-word
policy; and the `BoW`, `NaiveBayes` or `BM25` calcers. A model that needs `BySense`,
lemmatization or a BPE dictionary is rejected at load with `UnsupportedError::TextProcessing`.
CatBoost writes text models only to `.cbm`; there is no JSON export to cross-check.

## CLI

The workspace also builds `sym`, a small binary whose only dependency is the library:

```text
sym predict --model model.cbm --input rows.tsv [--header] [--format tsv|csv]
sym inspect model.cbm
sym hash model.cbm
sym bench model.cbm [--rows 100000]
```

`sym predict` prints `raw<TAB>probability` per row, the same shape as the golden corpus; classes
are comma separated, and a loss without a probability prints `-`. `--header` skips the first input
line and `--format csv` accepts RFC 4180 quoting on one line. A bad row reports its line and column
and exits `1`; a usage error exits `2`. `sym inspect` prints the loss, dimension, trees, depth,
feature map, scale and bias; `sym hash` prints a stable 64-bit FNV-1a fingerprint of the file;
`sym bench` reports model load time and per-row latency.

## Pure Rust, on purpose

The alternatives add a C++ toolchain or an ONNX runtime to your build:

- `catboost-rs` / `catboost-sys` — bindings to the C++ library, `bindgen`, `unsafe`;
- `catboost-rust` — downloads CatBoost binaries at runtime;
- `tract` / `ort` — need an ONNX export and a generic runtime.

`symtree` has none of that: `#![forbid(unsafe_code)]`, zero dependencies, and the build stays in
seconds.

## Golden corpus

`corpus/v1/` is generated by `scripts/gen_corpus.py` with a pinned Python-CatBoost version. Every
case contains the model, the feature rows, the expected raw/probability values and the exact leaf
index selected in each tree. Float and categorical cases also contain the JSON export; text cases
are `.cbm`-only because CatBoost cannot write them as JSON. The Rust tests compare the two formats
where both exist, then compare leaf indices exactly and numbers within the tolerance recorded in
the manifest. Regenerate only with Python; never hand-edit `expected.tsv`.

A diff in `corpus/v1/` means predictions moved. That is a version decision recorded in the
changelog, never a test fix: the number a call returns for an existing model is part of the API.

The corpus exercises `Logloss`, `RMSE`, `MultiClass` and `MultiClassOneVsAll`, float-only models,
one-hot models, CTR models
(`Borders`, `Counter`, `Buckets`, `BinarizedTargetMeanValue`), a model with no float features, a
model that mixes one-hot and CTR, CTR combinations over two categories and over a category and a
float split, text models (text-only, text with floats, text with categories, lowercase
tokenization, word n-grams up to order 5 with a skip step, letter n-grams with both end-of-word
policies, and end-of-sentence insertion) and `scale`/`bias`. One case, `named-features`, carries
named float, categorical and text features
so the `.cbm` `FeatureId` field is pinned against a real model. `CrossEntropy` shares the sigmoid
path and the other regression
losses share the identity path; each link is covered by a unit test, and a new loss ships with a
corpus case when the corpus is regenerated.

When adding a case, run the generator with `--case NAME` so the existing model files, which embed a
training timestamp, are not rewritten.

## Performance

[`ci/bench`](https://github.com/rsbid/symtree/tree/main/ci/bench) measures the core on the checked-in
corpus and compares it with the native CatBoost C API, Python-CatBoost and four crates.io wrappers
— `catboost-sys 0.1.6`, `catboost-rs 0.1.8`, `catboost-portable 0.1.2` and `catboost-rust 0.4.0` —
on the same model files and rows: one thread, warmup excluded, model load reported separately. The
raw run is committed as
[`ci/bench/results/2026-12-12-i9-12900h-2p5ghz.tsv`](https://github.com/rsbid/symtree/blob/main/ci/bench/results/2026-12-12-i9-12900h-2p5ghz.tsv)
with the environment and the frequency samples in the `.toml` next to it; the commands are in
`ci/bench/README.md`. The run covers all 30 corpus cases, including the two multiclass models.

The tables below are the **0.2.0** run. The current tree adds a reusable batch scorer
(`Model::batch`): the row-only work — float bins, category hashes, CTR projections and table
lookups — is computed once per row, shared split conditions are deduplicated, and rows are scored
in blocks with the tree loop outside so a tree's leaf block is read once per block instead of once
per row. `ci/bench` already measures that path; the published batch column will be refreshed with
the next pinned run.

Nanoseconds per row on a 12th Gen Intel Core i9-12900H pinned to one core at 2.5 GHz (governor
`performance`, `intel_pstate/no_turbo=1`, 208 samples averaging 2421 MHz), CatBoost 1.2.10,
100 000 rows, 5 repetitions, `thread_count = 1`; model load is 0.1–1.5 ms and excluded. Lower is
better. Of the 208 frequency samples, 158 are 2.47–2.50 GHz and the rest are start-up and idle gaps
between processes, because the sampler itself is not pinned. Pinning matters: with turbo enabled
the same harness measured about half these times, so a run from an unpinned laptop is comparable in
ratios, not in absolute numbers.

### Single row

| case | trees | symtree | C++ C API | catboost-sys | catboost-rs | catboost-portable | catboost-rust |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cat-combo-ctr` | 50 | 2482 | 1812 | 2159 | 2259 | 2328 | 2328 |
| `cat-ctr` | 40 | 1710 | 1318 | 1696 | 1747 | 1709 | 1841 |
| `cat-ctr-buckets` | 40 | 1599 | 1473 | 1758 | 1797 | 1800 | 1964 |
| `cat-ctr-mean` | 40 | 1308 | 1557 | 1543 | 1517 | 1514 | 1626 |
| `cat-mixed` | 40 | 1232 | 1317 | 1644 | 1646 | 1674 | 1772 |
| `cat-onehot` | 30 | 517 | 689 | 872 | 998 | 942 | 1145 |
| `cat-only` | 30 | 1628 | 1383 | 1381 | 1281 | 1245 | 1492 |
| `cat-regression` | 40 | 1206 | 1677 | 1612 | 1616 | 1660 | 1800 |
| `float-deep` | 40 | 557 | 727 | 912 | 905 | 981 | 1019 |
| `float-nan-max` | 25 | 220 | 389 | 554 | 557 | 570 | 672 |
| `float-nan-min` | 25 | 231 | 385 | 552 | 552 | 550 | 669 |
| `float-regression` | 30 | 324 | 504 | 683 | 682 | 720 | 804 |
| `float-shallow` | 20 | 124 | 270 | 437 | 434 | 427 | 578 |
| `many-trees` | 1000 | 7349 | 7471 | 7630 | 7646 | 8272 | 7742 |
| `multiclass` | 40 | 375 | 587 | 715 | — | — | 822 |
| `multiclass-ovr` | 40 | 599 | 562 | 643 | — | — | 758 |
| `named-features` | 30 | 679 | 1416 | 1839 | — | — | 1928 |
| `text-bigram-nb` | 70 | 2267 | 2228 | 2798 | — | — | 2720 |
| `text-bm25` | 50 | 910 | 1272 | 1598 | — | — | 1697 |
| `text-bow` | 30 | 709 | 1311 | 1578 | — | — | 1694 |
| `text-letter2-bow` | 40 | 1230 | 1778 | 2157 | — | — | 2249 |
| `text-letter2-eow-skip` | 40 | 1081 | 1607 | 1985 | — | — | 2064 |
| `text-letter2-nb` | 70 | 3045 | 3560 | 4136 | — | — | 4173 |
| `text-letter3-eow-bow` | 40 | 1162 | 1798 | 2158 | — | — | 2252 |
| `text-lower-bow` | 30 | 920 | 1937 | 2122 | — | — | 2253 |
| `text-mixed-bow` | 40 | 984 | 1494 | 1970 | — | — | 1985 |
| `text-only-bow` | 30 | 639 | 1225 | 1492 | — | — | 1604 |
| `text-word2-eos-insert` | 40 | 866 | 1419 | 1761 | — | — | 1848 |
| `text-word3-bow` | 40 | 755 | 1260 | 1519 | — | — | 1655 |
| `text-word5-skip-bow` | 40 | 965 | 1327 | 1564 | — | — | 1776 |

### Batch

| case | trees | symtree | C++ C API | Python | catboost-sys | catboost-rs | catboost-portable | catboost-rust |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cat-combo-ctr` | 50 | 2516 | 177 | 118 | 173 | 225 | 226 | 169 |
| `cat-ctr` | 40 | 1712 | 144 | 84 | 142 | 196 | 206 | 150 |
| `cat-ctr-buckets` | 40 | 1611 | 167 | 108 | 166 | 217 | 226 | 164 |
| `cat-ctr-mean` | 40 | 1320 | 113 | 84 | 140 | 173 | 179 | 133 |
| `cat-mixed` | 40 | 1237 | 148 | 89 | 146 | 196 | 202 | 148 |
| `cat-onehot` | 30 | 525 | 115 | 59 | 108 | 167 | 195 | 121 |
| `cat-only` | 30 | 1632 | 93 | 45 | 107 | 140 | 152 | 105 |
| `cat-regression` | 40 | 1228 | 128 | 90 | 141 | 185 | 190 | 142 |
| `float-deep` | 40 | 554 | 60 | 326 | 110 | 114 | 115 | 157 |
| `float-nan-max` | 25 | 219 | 27 | 111 | 84 | 72 | 77 | 122 |
| `float-nan-min` | 25 | 212 | 26 | 96 | 91 | 80 | 74 | 93 |
| `float-regression` | 30 | 327 | 38 | 121 | 98 | 88 | 89 | 129 |
| `float-shallow` | 20 | 123 | 15 | 47 | 76 | 42 | 39 | 100 |
| `many-trees` | 1000 | 7281 | 699 | 773 | 763 | 752 | 797 | 794 |
| `multiclass` | 40 | 418 | 108 | 158 | 189 | — | — | 200 |
| `multiclass-ovr` | 40 | 659 | 130 | 113 | 199 | — | — | 206 |
| `named-features` | 30 | 687 | 462 | 319 | 518 | — | — | 484 |
| `text-bigram-nb` | 70 | 2199 | 1019 | 924 | 1070 | — | — | 1068 |
| `text-bm25` | 50 | 901 | 447 | 331 | 493 | — | — | 477 |
| `text-bow` | 30 | 697 | 446 | 322 | 465 | — | — | 470 |
| `text-letter2-bow` | 40 | 1202 | 874 | 725 | 962 | — | — | 924 |
| `text-letter2-eow-skip` | 40 | 1079 | 697 | 572 | 749 | — | — | 749 |
| `text-letter2-nb` | 70 | 3147 | 2205 | 1990 | 2233 | — | — | 2233 |
| `text-letter3-eow-bow` | 40 | 1158 | 818 | 676 | 859 | — | — | 872 |
| `text-lower-bow` | 30 | 915 | 994 | 726 | 1070 | — | — | 1031 |
| `text-mixed-bow` | 40 | 972 | 482 | 336 | 571 | — | — | 536 |
| `text-only-bow` | 30 | 620 | 387 | 270 | 403 | — | — | 404 |
| `text-word2-eos-insert` | 40 | 826 | 446 | 362 | 485 | — | — | 483 |
| `text-word3-bow` | 40 | 732 | 349 | 279 | 410 | — | — | 390 |
| `text-word5-skip-bow` | 40 | 943 | 530 | 455 | 563 | — | — | 550 |

`symtree` is faster than the C API on a single call in 24 of the 30 cases: 1.0–2.2x on float
models, 0.98–2.1x on text, 0.7–1.4x on categorical, where it loses on the CTR-heavy
`cat-combo-ctr`, `cat-ctr`, `cat-ctr-buckets` and `cat-only`, and 0.9–1.6x on multiclass. A single
call is mostly call overhead for the C++ applier, so that column flatters the kernel.

In the 0.2.0 baseline CatBoost wins every case except `text-lower-bow`. `Model::predict_many` ran
the same per-row kernel and allocated only the result vector, so its batch time stayed within a few
percent of its single-row time; CatBoost's batch applier walks contiguous arrays and computes
categorical combinations once per batch. The gap was 1.5–10.4x on float, 4.6–17.5x on categorical,
0.92–2.2x on text and 3.9–5.1x on multiclass. The plan-backed `Batch` addresses the categorical
part and the many-tree model: on the same corpus the batch speedup over the 0.2.0 kernel is
2.5–9.3x on categorical cases and 2.5x on `many-trees`, while float models whose leaves stay in
cache keep the per-row kernel (`float-shallow`, `float-deep`, `float-regression`) and their batch
time is unchanged. A blocked float run was slower for that small-leaf group, so the kernel stays. Python-CatBoost stays closer to the C API: its batch median is 0.81x the C++ one,
because the binding keeps the whole batch inside the native applier.

The wrappers sit between. `catboost-sys` and `catboost-rust` add 22–32% to a single call over the
raw C API and stay within 10% of it in batch (median), except on `float-shallow`, where a 124 ns
call is nearly all overhead and their batch cost is 4.9x and 6.5x; `catboost-rs` and
`catboost-portable` add 25–29% per call and 48–60% in batch because their batch API rebuilds the C
arrays from owned rows inside the call.

Two caveats keep the text comparison asymmetric. The C++ adapter hashes categories and tokenizes
text inside the timed call, while `symtree` prepares `Features` and Python pre-builds its `Pool`
before the timer, so the batch text gap is an upper bound on the real difference. And
`catboost-portable 0.1.2` does not link as published: its `libs.tar` is XZ while the build script
extracts it with zstd, so its numbers come from a manually extracted archive. `catboost-rs` and
`catboost-portable` have no text entry point and allocate one value per row, so they are `—` on the
text and multiclass cases; `catboost-sys` and `catboost-rust` score the full multiclass vector.

These numbers are indicative, not a contract: latency is not part of the API, and a model plus a row
vector always produce the same prediction.

## Build

```bash
cargo test --workspace
bash ci/local-gates.sh
```

No features are required. The crate is `std`, zero-dependency and has no build script.

## License

MIT OR Apache-2.0.

Not affiliated with Yandex; CatBoost is a trademark of its owners.
