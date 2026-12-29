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
on the same `.cbm` models and rows. This run measures the **0.3.0** working tree on all 31
corpus cases, including `MultiLogloss`. Every participant scores raw outputs; probability links
are outside the measurement. The symtree batch column uses a reusable `Model::batch()` scorer.
See the [raw TSV](ci/bench/results/2026-12-15-i9-12900h-2p5ghz.tsv),
[run metadata](ci/bench/results/2026-12-15-i9-12900h-2p5ghz.toml) and
[benchmark commands](ci/bench/README.md).

Numbers are median nanoseconds per row, rounded to the nearest integer; lower is better.
CatBoost 1.2.10, 100,000 rows per repetition, five repetitions, `thread_count = 1`. Model load
and warmup are excluded. All processes ran on logical CPU 2 of an Intel Core i9-12900H with
the `performance` governor, turbo disabled and a 2.5 GHz frequency cap. Of 192 samples,
190 were near 2.5 GHz; the sampling includes idle gaps.

### Single row

| case | trees | symtree | C++ C API | catboost-sys | catboost-rs | catboost-portable | catboost-rust |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cat-combo-ctr` | 50 | 2215 | 1773 | 2137 | 2192 | 2189 | 2289 |
| `cat-ctr` | 40 | 1382 | 1293 | 1659 | 1719 | 1700 | 1824 |
| `cat-ctr-buckets` | 40 | 1353 | 1444 | 1724 | 1752 | 1726 | 1919 |
| `cat-ctr-mean` | 40 | 1235 | 1536 | 1537 | 1481 | 1462 | 1593 |
| `cat-mixed` | 40 | 1112 | 1265 | 1616 | 1618 | 1596 | 1728 |
| `cat-onehot` | 30 | 560 | 676 | 855 | 945 | 936 | 1136 |
| `cat-only` | 30 | 1543 | 1348 | 1364 | 1327 | 1308 | 1494 |
| `cat-regression` | 40 | 1144 | 1690 | 1593 | 1616 | 1607 | 1771 |
| `float-deep` | 40 | 547 | 717 | 895 | 885 | 884 | 1010 |
| `float-nan-max` | 25 | 214 | 383 | 549 | 542 | 543 | 663 |
| `float-nan-min` | 25 | 208 | 375 | 540 | 536 | 528 | 652 |
| `float-regression` | 30 | 327 | 499 | 675 | 669 | 664 | 779 |
| `float-shallow` | 20 | 118 | 270 | 429 | 421 | 414 | 531 |
| `many-trees` | 1000 | 7309 | 7358 | 7555 | 7545 | 7519 | 7641 |
| `multi-logloss` | 5 | 63 | 212 | 357 | — | — | 456 |
| `multiclass` | 40 | 358 | 570 | 710 | — | — | 816 |
| `multiclass-ovr` | 40 | 614 | 554 | 636 | — | — | 738 |
| `named-features` | 30 | 672 | 1380 | 1795 | — | — | 1901 |
| `text-bigram-nb` | 70 | 1822 | 2207 | 2809 | — | — | 2662 |
| `text-bm25` | 50 | 939 | 1257 | 1564 | — | — | 1635 |
| `text-bow` | 30 | 693 | 1290 | 1609 | — | — | 1685 |
| `text-letter2-bow` | 40 | 1193 | 1776 | 2139 | — | — | 2187 |
| `text-letter2-eow-skip` | 40 | 1106 | 1583 | 1961 | — | — | 2028 |
| `text-letter2-nb` | 70 | 2829 | 3491 | 4031 | — | — | 3929 |
| `text-letter3-eow-bow` | 40 | 1148 | 1764 | 2125 | — | — | 2165 |
| `text-lower-bow` | 30 | 944 | 1882 | 2074 | — | — | 2274 |
| `text-mixed-bow` | 40 | 938 | 1444 | 1913 | — | — | 1924 |
| `text-only-bow` | 30 | 620 | 1160 | 1471 | — | — | 1568 |
| `text-word2-eos-insert` | 40 | 845 | 1368 | 1709 | — | — | 1766 |
| `text-word3-bow` | 40 | 764 | 1219 | 1486 | — | — | 1618 |
| `text-word5-skip-bow` | 40 | 1010 | 1289 | 1574 | — | — | 1745 |

### Batch

| case | trees | symtree | C++ C API | Python | catboost-sys | catboost-rs | catboost-portable | catboost-rust |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cat-combo-ctr` | 50 | 533 | 175 | 114 | 169 | 224 | 223 | 171 |
| `cat-ctr` | 40 | 341 | 144 | 84 | 138 | 189 | 185 | 135 |
| `cat-ctr-buckets` | 40 | 405 | 162 | 108 | 159 | 215 | 212 | 158 |
| `cat-ctr-mean` | 40 | 362 | 151 | 82 | 127 | 172 | 170 | 125 |
| `cat-mixed` | 40 | 357 | 146 | 87 | 143 | 194 | 192 | 142 |
| `cat-onehot` | 30 | 206 | 115 | 59 | 109 | 166 | 163 | 109 |
| `cat-only` | 30 | 176 | 92 | 46 | 100 | 140 | 141 | 108 |
| `cat-regression` | 40 | 448 | 122 | 90 | 140 | 181 | 179 | 135 |
| `float-deep` | 40 | 540 | 60 | 324 | 118 | 109 | 109 | 144 |
| `float-nan-max` | 25 | 211 | 27 | 98 | 72 | 75 | 74 | 111 |
| `float-nan-min` | 25 | 204 | 26 | 92 | 82 | 74 | 74 | 113 |
| `float-regression` | 30 | 324 | 38 | 115 | 96 | 85 | 86 | 119 |
| `float-shallow` | 20 | 114 | 16 | 48 | 70 | 39 | 39 | 103 |
| `many-trees` | 1000 | 2810 | 694 | 766 | 753 | 735 | 741 | 777 |
| `multi-logloss` | 5 | 46 | 13 | 36 | 68 | — | — | 103 |
| `multiclass` | 40 | 341 | 103 | 152 | 158 | — | — | 197 |
| `multiclass-ovr` | 40 | 292 | 119 | 107 | 185 | — | — | 200 |
| `named-features` | 30 | 458 | 441 | 318 | 488 | — | — | 475 |
| `text-bigram-nb` | 70 | 996 | 992 | 929 | 1037 | — | — | 1047 |
| `text-bm25` | 50 | 527 | 431 | 324 | 473 | — | — | 467 |
| `text-bow` | 30 | 458 | 424 | 320 | 461 | — | — | 443 |
| `text-letter2-bow` | 40 | 878 | 863 | 714 | 893 | — | — | 917 |
| `text-letter2-eow-skip` | 40 | 758 | 690 | 565 | 733 | — | — | 758 |
| `text-letter2-nb` | 70 | 1959 | 2084 | 1934 | 2134 | — | — | 2125 |
| `text-letter3-eow-bow` | 40 | 830 | 781 | 656 | 829 | — | — | 820 |
| `text-lower-bow` | 30 | 712 | 976 | 706 | 1013 | — | — | 1007 |
| `text-mixed-bow` | 40 | 508 | 462 | 327 | 514 | — | — | 491 |
| `text-only-bow` | 30 | 296 | 348 | 266 | 391 | — | — | 394 |
| `text-word2-eos-insert` | 40 | 536 | 432 | 348 | 476 | — | — | 466 |
| `text-word3-bow` | 40 | 428 | 339 | 264 | 384 | — | — | 375 |
| `text-word5-skip-bow` | 40 | 688 | 514 | 442 | 553 | — | — | 615 |

In this run, symtree's median was lower than the C API's in 27 of 31 single-row cases and
3 of 31 batch cases. Compared with looping over symtree's single-row API in the same run,
its reusable batch scorer was 2.6–8.8× faster on the eight `cat-*` cases and 2.6× faster on
`many-trees`.

The adapters measure different input APIs. symtree hashes categories before timing; the
native adapters include hashing in their calls. Python builds its `Pool` before timing.
symtree includes the batch checksum reduction in its timing. `—` means the wrapper lacks
text support or returns only one output per row. All native participants used the same
CatBoost 1.2.10 shared library.

## Build

```bash
cargo test --workspace
bash ci/local-gates.sh
```

No features are required. The crate is `std`, zero-dependency and has no build script.

## License

MIT OR Apache-2.0.

Not affiliated with Yandex; CatBoost is a trademark of its owners.
