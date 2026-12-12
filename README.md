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
| Get one value per class (multiclass) | `model.predict_vector(&features)?` |
| Get one probability per class | `model.verdict_vector(&features)?.probability()` |
| Get the winning class | `model.verdict_vector(&features)?.argmax()` |

`probability()` is `Some` only for classification losses; it is `None` for regression and unknown
losses by design. A scalar call on a model with more than one output value returns
`ShapeError::ScalarOutput` rather than truncating the vector: for a multiclass model use the vector
methods.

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
[`ci/bench/results/2026-12-11-i9-12900h-2p5ghz.tsv`](https://github.com/rsbid/symtree/blob/main/ci/bench/results/2026-12-11-i9-12900h-2p5ghz.tsv)
with the environment and the frequency samples in the `.toml` next to it; the commands are in
`ci/bench/README.md`. The committed run covers the 28 cases that existed for `0.1.0`; the two
multiclass cases added in `0.2.0` run through the same harness with the vector API and are not part
of the pinned table below.

Nanoseconds per row on a 12th Gen Intel Core i9-12900H pinned to one core at 2.5 GHz (governor
`performance`, `intel_pstate/no_turbo=1`, 198 samples averaging 2489 MHz), CatBoost 1.2.10,
100 000 rows, 5 repetitions, `thread_count = 1`; model load is 0.1–1.2 ms and excluded. Lower is
better. Pinning matters: with turbo enabled the same harness measured about half these times, so a
run from an unpinned laptop is comparable in ratios, not in absolute numbers.

### Single row

| case | trees | symtree | C++ C API | catboost-sys | catboost-rs | catboost-portable | catboost-rust |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cat-combo-ctr` | 50 | 2518 | 1774 | 2167 | 2258 | 2317 | 2308 |
| `cat-ctr` | 40 | 1694 | 1325 | 1674 | 1726 | 1726 | 1813 |
| `cat-ctr-buckets` | 40 | 1614 | 1480 | 1745 | 1789 | 1782 | 1941 |
| `cat-ctr-mean` | 40 | 1333 | 1527 | 1540 | 1516 | 1517 | 1616 |
| `cat-mixed` | 40 | 1208 | 1290 | 1632 | 1637 | 1687 | 1752 |
| `cat-onehot` | 30 | 534 | 675 | 867 | 981 | 937 | 1141 |
| `cat-only` | 30 | 1655 | 1344 | 1372 | 1276 | 1242 | 1478 |
| `cat-regression` | 40 | 1223 | 1635 | 1591 | 1608 | 1640 | 1788 |
| `float-deep` | 40 | 533 | 723 | 908 | 903 | 977 | 1048 |
| `float-nan-max` | 25 | 208 | 384 | 557 | 562 | 566 | 679 |
| `float-nan-min` | 25 | 205 | 378 | 551 | 549 | 554 | 668 |
| `float-regression` | 30 | 316 | 502 | 680 | 680 | 729 | 821 |
| `float-shallow` | 20 | 111 | 272 | 445 | 433 | 422 | 558 |
| `many-trees` | 1000 | 6921 | 7429 | 7578 | 7558 | 8100 | 7700 |
| `named-features` | 30 | 670 | 1411 | 1865 | — | — | 1933 |
| `text-bigram-nb` | 70 | 2280 | 2236 | 2792 | — | — | 2660 |
| `text-bm25` | 50 | 894 | 1254 | 1561 | — | — | 1648 |
| `text-bow` | 30 | 684 | 1289 | 1564 | — | — | 1694 |
| `text-letter2-bow` | 40 | 1213 | 1747 | 2128 | — | — | 2202 |
| `text-letter2-eow-skip` | 40 | 1066 | 1584 | 1958 | — | — | 2020 |
| `text-letter2-nb` | 70 | 2992 | 3486 | 4052 | — | — | 4057 |
| `text-letter3-eow-bow` | 40 | 1131 | 1761 | 2123 | — | — | 2171 |
| `text-lower-bow` | 30 | 909 | 1880 | 2102 | — | — | 2158 |
| `text-mixed-bow` | 40 | 950 | 1460 | 1932 | — | — | 1937 |
| `text-only-bow` | 30 | 603 | 1180 | 1462 | — | — | 1576 |
| `text-word2-eos-insert` | 40 | 816 | 1374 | 1713 | — | — | 1800 |
| `text-word3-bow` | 40 | 736 | 1220 | 1493 | — | — | 1618 |
| `text-word5-skip-bow` | 40 | 934 | 1308 | 1552 | — | — | 1753 |

### Batch

| case | trees | symtree | C++ C API | Python | catboost-sys | catboost-rs | catboost-portable | catboost-rust |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cat-combo-ctr` | 50 | 2545 | 174 | 115 | 171 | 222 | 228 | 169 |
| `cat-ctr` | 40 | 1719 | 141 | 84 | 137 | 189 | 192 | 142 |
| `cat-ctr-buckets` | 40 | 1672 | 163 | 109 | 162 | 213 | 219 | 160 |
| `cat-ctr-mean` | 40 | 1351 | 115 | 83 | 135 | 169 | 178 | 130 |
| `cat-mixed` | 40 | 1219 | 144 | 87 | 144 | 193 | 196 | 144 |
| `cat-onehot` | 30 | 538 | 117 | 60 | 111 | 166 | 194 | 109 |
| `cat-only` | 30 | 1650 | 94 | 46 | 102 | 141 | 142 | 106 |
| `cat-regression` | 40 | 1226 | 125 | 90 | 141 | 178 | 185 | 141 |
| `float-deep` | 40 | 528 | 61 | 326 | 119 | 104 | 113 | 146 |
| `float-nan-max` | 25 | 204 | 27 | 102 | 83 | 77 | 73 | 116 |
| `float-nan-min` | 25 | 200 | 26 | 96 | 83 | 73 | 77 | 112 |
| `float-regression` | 30 | 314 | 40 | 116 | 84 | 87 | 89 | 125 |
| `float-shallow` | 20 | 111 | 16 | 48 | 73 | 40 | 42 | 97 |
| `many-trees` | 1000 | 6949 | 701 | 761 | 740 | 743 | 792 | 775 |
| `named-features` | 30 | 664 | 446 | 319 | 498 | — | — | 485 |
| `text-bigram-nb` | 70 | 2199 | 1012 | 911 | 1038 | — | — | 1037 |
| `text-bm25` | 50 | 870 | 428 | 324 | 475 | — | — | 469 |
| `text-bow` | 30 | 662 | 430 | 316 | 456 | — | — | 438 |
| `text-letter2-bow` | 40 | 1186 | 867 | 713 | 903 | — | — | 895 |
| `text-letter2-eow-skip` | 40 | 1040 | 686 | 578 | 733 | — | — | 723 |
| `text-letter2-nb` | 70 | 3048 | 2106 | 1945 | 2158 | — | — | 2147 |
| `text-letter3-eow-bow` | 40 | 1122 | 781 | 665 | 831 | — | — | 832 |
| `text-lower-bow` | 30 | 892 | 967 | 703 | 1012 | — | — | 1012 |
| `text-mixed-bow` | 40 | 936 | 454 | 326 | 513 | — | — | 494 |
| `text-only-bow` | 30 | 584 | 355 | 265 | 392 | — | — | 391 |
| `text-word2-eos-insert` | 40 | 787 | 422 | 351 | 468 | — | — | 463 |
| `text-word3-bow` | 40 | 707 | 333 | 273 | 380 | — | — | 378 |
| `text-word5-skip-bow` | 40 | 908 | 510 | 444 | 553 | — | — | 541 |

`symtree` is faster than the C API on a single call in 23 of the 28 cases: 1.1–2.5x on float
models, 0.98–2.1x on text, and 0.7–1.3x on categorical, where it loses on the CTR-heavy
`cat-combo-ctr`, `cat-ctr`, `cat-ctr-buckets` and `cat-only`. A single call is mostly call overhead
for the C++ applier, so that column flatters the kernel.

In batch mode CatBoost wins every case except `text-lower-bow`. `Model::predict_many` runs the same
per-row kernel and allocates only the result vector, so its batch time stays within a few percent
of its single-row time; CatBoost's batch applier walks contiguous arrays and computes categorical
combinations once per batch. The gap is 1.4–2.2x on text, 7–10x on float and 4.5–17x on
categorical. The wrappers sit between: `catboost-sys` and `catboost-rust` add 25–30% to a single
call over the raw C API and stay within 10% of it in batch (median), except on `float-shallow`,
where a 16 ns call is nearly all overhead and they cost 4.6x and 6.2x; `catboost-rs` and
`catboost-portable` add about 30% per call and 45–55% in batch because their batch API rebuilds the
C arrays from owned rows inside the call.

Two caveats keep the text comparison asymmetric. The C++ adapter hashes categories and tokenizes
text inside the timed call, while `symtree` prepares `Features` and Python pre-builds its `Pool`
before the timer, so the batch text gap is an upper bound on the real difference. And
`catboost-portable 0.1.2` does not link as published: its `libs.tar` is XZ while the build script
extracts it with zstd, so its numbers come from a manually extracted archive. `catboost-rs` and
`catboost-portable` have no text entry point and cover only the 14 cases without text.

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
