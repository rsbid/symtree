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
| CatBoost JSON export (`save_model(..., format="json")`) | yes |
| Float features, `NaN` via `nan_mode` | yes |
| Categorical features (one-hot) | yes |
| CTR features, including combinations and float splits | yes |
| `Logloss`, `CrossEntropy` | yes |
| `RMSE`, `MAE`, `Quantile`, `MAPE` | yes |
| `MultiClass`, `MultiClassOneVsAll`, `MultiLogloss` | yes, through the vector methods |
| Text features (`ByDelimiter`; `Word` order 1–5, `Letter` n-grams; `BoW`, `NaiveBayes`, `BM25`) | yes, from `.cbm` only |
| Non-symmetric trees | rejected with a typed error |
| Embedding features | rejected with a typed error |
| Training, conversion, serving | out of scope |

CTR tables are the six layouts CatBoost writes: `Borders`, `Buckets`, `BinarizedTargetMeanValue`,
`FloatTargetMeanValue`, `Counter` and `FeatureFreq`. A category is hashed with the same `CityHash`
version 1 the reference uses, so a projection lookup lands on the same bucket.

An unsupported model is rejected at load with a typed error. It is never scored "as well as
possible": a wrong number is worse than a clear refusal.

The long-term goal is inference for every CatBoost model variant — `.cbm` and JSON where CatBoost
supports them, float/categorical/one-hot/CTR/text/embedding features, every loss, CTR type and text
calcer, and both symmetric and non-symmetric trees — with no C++, FFI, unsafe or dependencies. The
current rejections are explicit boundaries of the implementation, not a change of direction.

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
| Get the index of the largest raw output | `model.verdict_vector(&features)?.argmax().map(symtree::OutputIndex::get)` |

`probability()` is `Some` only for classification losses; it is `None` for regression and unknown
losses by design. A scalar call on a model with more than one output value returns
`ShapeError::ScalarOutput` rather than truncating the vector: for a multiclass model use the vector
methods.

`MultiLogloss` applies an independent sigmoid to each target. Both readers reject multiclass
models that need missing class positions inserted or output positions reordered
(`UnsupportedError::ClassLayout`).

For a long-running service, keep one `Model::batch()` handle and call `predict_many`,
`predict_many_features`, `predict_vector_many` or `predict_vector_many_features` on it. The split
plan and scratch buffers are built once, and a steady float or categorical call writes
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
line and `--format csv` accepts RFC 4180 quoting on one line. For a model with a single categorical
feature, a blank line is a row with an empty category. A bad row reports its line and column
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

`corpus/v1/` and `corpus/v2/` are generated by `scripts/gen_corpus.py` with a pinned CatBoost version. Every
case contains the model, the feature rows, the expected raw/probability values and the exact leaf
index selected in each tree. Float and categorical cases also contain the JSON export; text cases
are `.cbm`-only because CatBoost cannot write them as JSON. The Rust tests compare the two formats
where both exist, then compare leaf indices exactly and numbers within the tolerance recorded in
the manifest. Regenerate only with Python; never hand-edit `expected.tsv`.

`corpus/v2/` adds the `MultiLogloss` reference case for 0.3.0; the existing `corpus/v1/` cases are
still checked. Changes to predictions for an existing model require a version decision recorded
in the changelog: the number a call returns is part of the API.

The corpus exercises `Logloss`, `RMSE`, `MultiClass`, `MultiClassOneVsAll` and `MultiLogloss`, float-only models,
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
on the same `.cbm` models and rows. This run measures the **0.5.0** working tree with the compact
float batch kernel on all 31 corpus cases, including `MultiLogloss`. Every participant scores raw
outputs; probability links are outside the measurement. The symtree batch column uses a reusable
`Model::batch()` scorer.
See the [raw TSV](ci/bench/results/2026-12-29-i5-7600-2p5ghz.tsv),
[run metadata](ci/bench/results/2026-12-29-i5-7600-2p5ghz.toml) and
[benchmark commands](ci/bench/README.md).

Numbers are median nanoseconds per row, rounded to the nearest integer; lower is better.
CatBoost 1.2.10, 100,000 rows per repetition, five repetitions, `thread_count = 1`. Model load
and warmup are excluded. All processes ran on logical CPU 2 of an Intel Core i5-7600 with
the `performance` governor, turbo disabled and a 2.5 GHz frequency cap. All 294 samples were
near 2.5 GHz; the sampling includes idle gaps.

### Single row

| case | trees | symtree | C++ C API | catboost-sys | catboost-rs | catboost-portable | catboost-rust |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cat-combo-ctr` | 50 | 4086 | 2515 | 3162 | 3088 | 3105 | 3118 |
| `cat-ctr` | 40 | 2904 | 1842 | 2356 | 2349 | 2512 | 2590 |
| `cat-ctr-buckets` | 40 | 2917 | 2167 | 2493 | 2489 | 2473 | 2604 |
| `cat-ctr-mean` | 40 | 2605 | 1757 | 2147 | 2038 | 2051 | 2225 |
| `cat-mixed` | 40 | 2501 | 1933 | 2362 | 2324 | 2281 | 2363 |
| `cat-onehot` | 30 | 1092 | 1148 | 1334 | 1433 | 1503 | 1560 |
| `cat-only` | 30 | 2703 | 1526 | 1915 | 1807 | 1747 | 2052 |
| `cat-regression` | 40 | 2426 | 1925 | 2211 | 2215 | 2192 | 2295 |
| `float-deep` | 40 | 841 | 1123 | 1358 | 1353 | 1340 | 1486 |
| `float-nan-max` | 25 | 366 | 627 | 843 | 838 | 832 | 995 |
| `float-nan-min` | 25 | 357 | 600 | 841 | 813 | 809 | 952 |
| `float-regression` | 30 | 512 | 811 | 1044 | 1037 | 1039 | 1165 |
| `float-shallow` | 20 | 203 | 414 | 647 | 625 | 619 | 765 |
| `many-trees` | 1000 | 13408 | 13702 | 13634 | 13649 | 13756 | 13959 |
| `multi-logloss` | 5 | 127 | 308 | 537 | — | — | 661 |
| `multiclass` | 40 | 738 | 776 | 1044 | — | — | 1143 |
| `multiclass-ovr` | 40 | 1331 | 821 | 960 | — | — | 1073 |
| `named-features` | 30 | 1434 | 2015 | 2790 | — | — | 2610 |
| `text-bigram-nb` | 70 | 3893 | 3243 | 3990 | — | — | 3719 |
| `text-bm25` | 50 | 1890 | 1763 | 2190 | — | — | 2214 |
| `text-bow` | 30 | 1417 | 1868 | 2169 | — | — | 2267 |
| `text-letter2-bow` | 40 | 2526 | 2549 | 3008 | — | — | 3118 |
| `text-letter2-eow-skip` | 40 | 2108 | 2305 | 2817 | — | — | 2898 |
| `text-letter2-nb` | 70 | 5217 | 5129 | 5840 | — | — | 5685 |
| `text-letter3-eow-bow` | 40 | 2473 | 2583 | 2995 | — | — | 3164 |
| `text-lower-bow` | 30 | 1608 | 2511 | 2912 | — | — | 3028 |
| `text-mixed-bow` | 40 | 2048 | 2124 | 2771 | — | — | 2680 |
| `text-only-bow` | 30 | 1033 | 1711 | 2046 | — | — | 2182 |
| `text-word2-eos-insert` | 40 | 1813 | 2034 | 2598 | — | — | 2456 |
| `text-word3-bow` | 40 | 1543 | 1780 | 2138 | — | — | 2283 |
| `text-word5-skip-bow` | 40 | 2026 | 1885 | 2180 | — | — | 2412 |

### Batch

| case | trees | symtree | C++ C API | Python | catboost-sys | catboost-rs | catboost-portable | catboost-rust |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cat-combo-ctr` | 50 | 777 | 273 | 171 | 257 | 358 | 358 | 258 |
| `cat-ctr` | 40 | 508 | 231 | 131 | 212 | 312 | 311 | 211 |
| `cat-ctr-buckets` | 40 | 615 | 267 | 174 | 255 | 355 | 354 | 249 |
| `cat-ctr-mean` | 40 | 552 | 185 | 127 | 199 | 276 | 278 | 192 |
| `cat-mixed` | 40 | 536 | 233 | 136 | 217 | 317 | 317 | 217 |
| `cat-onehot` | 30 | 306 | 199 | 98 | 178 | 286 | 281 | 174 |
| `cat-only` | 30 | 276 | 151 | 72 | 162 | 234 | 236 | 256 |
| `cat-regression` | 40 | 642 | 197 | 141 | 214 | 289 | 289 | 205 |
| `float-deep` | 40 | 256 | 93 | 532 | 179 | 173 | 173 | 223 |
| `float-nan-max` | 25 | 109 | 44 | 211 | 132 | 124 | 123 | 164 |
| `float-nan-min` | 25 | 101 | 43 | 208 | 131 | 114 | 122 | 142 |
| `float-regression` | 30 | 143 | 60 | 237 | 127 | 141 | 140 | 180 |
| `float-shallow` | 20 | 51 | 27 | 73 | 118 | 68 | 67 | 159 |
| `many-trees` | 1000 | 1480 | 1048 | 1234 | 1120 | 1138 | 1133 | 1183 |
| `multi-logloss` | 5 | 56 | 22 | 57 | 111 | — | — | 158 |
| `multiclass` | 40 | 372 | 202 | 239 | 280 | — | — | 332 |
| `multiclass-ovr` | 40 | 556 | 193 | 155 | 272 | — | — | 337 |
| `named-features` | 30 | 727 | 693 | 479 | 783 | — | — | 754 |
| `text-bigram-nb` | 70 | 1599 | 1550 | 1337 | 1630 | — | — | 1606 |
| `text-bm25` | 50 | 844 | 650 | 508 | 736 | — | — | 729 |
| `text-bow` | 30 | 729 | 618 | 483 | 701 | — | — | 685 |
| `text-letter2-bow` | 40 | 1316 | 1261 | 1071 | 1346 | — | — | 1383 |
| `text-letter2-eow-skip` | 40 | 1159 | 1030 | 842 | 1115 | — | — | 1120 |
| `text-letter2-nb` | 70 | 2935 | 3179 | 2938 | 3273 | — | — | 3256 |
| `text-letter3-eow-bow` | 40 | 1294 | 1188 | 1015 | 1273 | — | — | 1282 |
| `text-lower-bow` | 30 | 1015 | 1584 | 1134 | 1661 | — | — | 1646 |
| `text-mixed-bow` | 40 | 820 | 732 | 505 | 824 | — | — | 775 |
| `text-only-bow` | 30 | 503 | 549 | 405 | 625 | — | — | 627 |
| `text-word2-eos-insert` | 40 | 830 | 671 | 543 | 766 | — | — | 745 |
| `text-word3-bow` | 40 | 665 | 528 | 406 | 618 | — | — | 597 |
| `text-word5-skip-bow` | 40 | 1119 | 804 | 672 | 888 | — | — | 869 |

In this run, symtree's median was lower than the C API's in 19 of 31 single-row cases and
3 of 31 batch cases. Compared with looping over symtree's single-row API in the same run,
its reusable batch scorer was 3.6–9.8× faster on the eight `cat-*` cases and 9.1× faster on
`many-trees`.

The adapters measure different input APIs. symtree hashes categories before timing; the
native adapters include hashing in their calls. Python builds its `Pool` before timing.
Every participant includes the output checksum reduction in its timed region, warms each
measured mode twice and records every repetition in the raw TSV. Benchmark binaries are
built from a fixed staging path with `--remap-path-prefix=<root>=/symtree`, so a checkout
path cannot shift code alignment or the binary hash between builds. `—` means the wrapper
lacks text support or returns only one output per row. All native participants used the
same CatBoost 1.2.10 shared library.

## Build

```bash
cargo test --workspace
bash ci/local-gates.sh
```

No features are required. The crate is `std`, zero-dependency and has no build script.

## License

MIT OR Apache-2.0.

Not affiliated with Yandex; CatBoost is a trademark of its owners.
