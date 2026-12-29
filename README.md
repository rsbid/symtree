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
on the same `.cbm` models and rows. This run measures **0.5.0** on all 31 corpus cases,
including `MultiLogloss`. Every participant scores raw outputs; probability links are outside
the measurement. The symtree batch column uses a reusable `Model::batch()` scorer.
See the [raw TSV](ci/bench/results/2026-12-29-i5-7600-2p5ghz.tsv),
[run metadata](ci/bench/results/2026-12-29-i5-7600-2p5ghz.toml) and
[benchmark commands](ci/bench/README.md).

Numbers are median nanoseconds per row, rounded to the nearest integer; lower is better.
CatBoost 1.2.10, 100,000 rows per repetition, five repetitions, `thread_count = 1`. Model load
and warmup are excluded. All processes ran on logical CPU 2 of an Intel Core i5-7600 with
the `performance` governor, turbo disabled and a 2.5 GHz frequency cap. All 299 samples were
near 2.5 GHz; the sampling includes idle gaps.

### Single row

| case | trees | symtree | C++ C API | catboost-sys | catboost-rs | catboost-portable | catboost-rust |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cat-combo-ctr` | 50 | 4099 | 2511 | 3125 | 3106 | 3093 | 3178 |
| `cat-ctr` | 40 | 2929 | 1847 | 2344 | 2396 | 2373 | 2485 |
| `cat-ctr-buckets` | 40 | 2868 | 2167 | 2425 | 2456 | 2444 | 2591 |
| `cat-ctr-mean` | 40 | 2648 | 2216 | 2157 | 2045 | 2042 | 2215 |
| `cat-mixed` | 40 | 2523 | 1904 | 2363 | 2310 | 2307 | 2564 |
| `cat-onehot` | 30 | 1116 | 1122 | 1340 | 1430 | 1438 | 1647 |
| `cat-only` | 30 | 2716 | 1970 | 1950 | 1850 | 1842 | 2055 |
| `cat-regression` | 40 | 2415 | 2378 | 2217 | 2252 | 2233 | 2401 |
| `float-deep` | 40 | 856 | 1119 | 1363 | 1359 | 1360 | 1475 |
| `float-nan-max` | 25 | 386 | 626 | 853 | 840 | 841 | 975 |
| `float-nan-min` | 25 | 377 | 610 | 841 | 813 | 816 | 956 |
| `float-regression` | 30 | 536 | 809 | 1058 | 1045 | 1036 | 1187 |
| `float-shallow` | 20 | 219 | 411 | 649 | 634 | 616 | 752 |
| `many-trees` | 1000 | 14036 | 13499 | 13752 | 13873 | 13765 | 13995 |
| `multi-logloss` | 5 | 120 | 305 | 562 | — | — | 649 |
| `multiclass` | 40 | 722 | 773 | 1018 | — | — | 1134 |
| `multiclass-ovr` | 40 | 1375 | 830 | 955 | — | — | 1059 |
| `named-features` | 30 | 1458 | 2015 | 2623 | — | — | 2659 |
| `text-bigram-nb` | 70 | 3928 | 3254 | 3990 | — | — | 3806 |
| `text-bm25` | 50 | 1955 | 1815 | 2248 | — | — | 2209 |
| `text-bow` | 30 | 1403 | 1868 | 2220 | — | — | 2330 |
| `text-letter2-bow` | 40 | 2554 | 2544 | 3071 | — | — | 3101 |
| `text-letter2-eow-skip` | 40 | 2100 | 2303 | 2783 | — | — | 3056 |
| `text-letter2-nb` | 70 | 5219 | 5375 | 5924 | — | — | 5938 |
| `text-letter3-eow-bow` | 40 | 2439 | 2586 | 3001 | — | — | 3089 |
| `text-lower-bow` | 30 | 1626 | 2717 | 2987 | — | — | 3012 |
| `text-mixed-bow` | 40 | 2083 | 2136 | 2737 | — | — | 2674 |
| `text-only-bow` | 30 | 1044 | 1707 | 2047 | — | — | 2157 |
| `text-word2-eos-insert` | 40 | 1824 | 2039 | 2396 | — | — | 2493 |
| `text-word3-bow` | 40 | 1574 | 1787 | 2108 | — | — | 2229 |
| `text-word5-skip-bow` | 40 | 2277 | 1881 | 2181 | — | — | 2417 |

### Batch

| case | trees | symtree | C++ C API | Python | catboost-sys | catboost-rs | catboost-portable | catboost-rust |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cat-combo-ctr` | 50 | 843 | 272 | 170 | 256 | 356 | 356 | 255 |
| `cat-ctr` | 40 | 547 | 228 | 130 | 211 | 310 | 311 | 208 |
| `cat-ctr-buckets` | 40 | 635 | 265 | 173 | 254 | 353 | 352 | 246 |
| `cat-ctr-mean` | 40 | 606 | 184 | 126 | 202 | 276 | 274 | 190 |
| `cat-mixed` | 40 | 574 | 232 | 136 | 218 | 317 | 315 | 216 |
| `cat-onehot` | 30 | 335 | 198 | 98 | 177 | 279 | 279 | 172 |
| `cat-only` | 30 | 284 | 151 | 72 | 160 | 222 | 220 | 163 |
| `cat-regression` | 40 | 709 | 197 | 140 | 212 | 287 | 286 | 202 |
| `float-deep` | 40 | 849 | 90 | 529 | 159 | 177 | 175 | 210 |
| `float-nan-max` | 25 | 380 | 43 | 212 | 131 | 122 | 122 | 157 |
| `float-nan-min` | 25 | 369 | 40 | 206 | 130 | 112 | 121 | 153 |
| `float-regression` | 30 | 528 | 59 | 236 | 148 | 139 | 130 | 191 |
| `float-shallow` | 20 | 213 | 25 | 71 | 114 | 66 | 66 | 157 |
| `many-trees` | 1000 | 5037 | 1066 | 1236 | 1124 | 1146 | 1129 | 1186 |
| `multi-logloss` | 5 | 96 | 19 | 52 | 108 | — | — | 155 |
| `multiclass` | 40 | 692 | 197 | 241 | 287 | — | — | 308 |
| `multiclass-ovr` | 40 | 530 | 186 | 150 | 288 | — | — | 319 |
| `named-features` | 30 | 744 | 689 | 476 | 781 | — | — | 749 |
| `text-bigram-nb` | 70 | 1601 | 1542 | 1353 | 1634 | — | — | 1610 |
| `text-bm25` | 50 | 850 | 647 | 507 | 735 | — | — | 715 |
| `text-bow` | 30 | 740 | 630 | 480 | 698 | — | — | 688 |
| `text-letter2-bow` | 40 | 1344 | 1260 | 1068 | 1344 | — | — | 1356 |
| `text-letter2-eow-skip` | 40 | 1190 | 1037 | 842 | 1110 | — | — | 1094 |
| `text-letter2-nb` | 70 | 2912 | 3179 | 2913 | 3269 | — | — | 3279 |
| `text-letter3-eow-bow` | 40 | 1296 | 1193 | 1009 | 1272 | — | — | 1256 |
| `text-lower-bow` | 30 | 987 | 1729 | 1134 | 1658 | — | — | 1649 |
| `text-mixed-bow` | 40 | 857 | 724 | 507 | 822 | — | — | 772 |
| `text-only-bow` | 30 | 511 | 544 | 405 | 625 | — | — | 621 |
| `text-word2-eos-insert` | 40 | 846 | 669 | 541 | 756 | — | — | 746 |
| `text-word3-bow` | 40 | 680 | 526 | 405 | 613 | — | — | 596 |
| `text-word5-skip-bow` | 40 | 1237 | 801 | 668 | 891 | — | — | 864 |

In this run, symtree's median was lower than the C API's in 18 of 31 single-row cases and
3 of 31 batch cases. Compared with looping over symtree's single-row API in the same run,
its reusable batch scorer was 3.3–9.6× faster on the eight `cat-*` cases and 2.8× faster on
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
