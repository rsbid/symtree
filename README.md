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
on the same `.cbm` models and rows. This run measures the **0.5.0** working tree with the feature,
CTR and text single-row kernels, the compact float batch kernel and lazy batch planning on all 31
corpus cases, including `MultiLogloss`. Every participant scores raw outputs; probability links
are outside the measurement. The symtree batch column uses a reusable `Model::batch()` scorer.
See the [raw TSV](ci/bench/results/2026-12-29-i5-7600-2p5ghz-2.tsv),
[run metadata](ci/bench/results/2026-12-29-i5-7600-2p5ghz-2.toml) and
[benchmark commands](ci/bench/README.md).

Numbers are median nanoseconds per row, rounded to the nearest integer; lower is better.
CatBoost 1.2.10, 100,000 rows per repetition, five repetitions, `thread_count = 1`. Model load
and warmup are excluded. All processes ran on logical CPU 2 of an Intel Core i5-7600 with
the `performance` governor, turbo disabled and a 2.5 GHz frequency cap. All 282 samples were
near 2.5 GHz; the sampling includes idle gaps.

### Single row

| case | trees | symtree | C++ C API | catboost-sys | catboost-rs | catboost-portable | catboost-rust |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cat-combo-ctr` | 50 | 1310 | 2526 | 3131 | 3095 | 3072 | 3138 |
| `cat-ctr` | 40 | 1008 | 1873 | 2363 | 2356 | 2340 | 2422 |
| `cat-ctr-buckets` | 40 | 1059 | 2162 | 2432 | 2433 | 2466 | 2524 |
| `cat-ctr-mean` | 40 | 968 | 1761 | 2148 | 2107 | 2105 | 2294 |
| `cat-mixed` | 40 | 989 | 1906 | 2382 | 2299 | 2299 | 2372 |
| `cat-onehot` | 30 | 778 | 1123 | 1334 | 1487 | 1435 | 1562 |
| `cat-only` | 30 | 660 | 1527 | 1923 | 1766 | 1770 | 2158 |
| `cat-regression` | 40 | 1036 | 1927 | 2227 | 2184 | 2180 | 2319 |
| `float-deep` | 40 | 794 | 1124 | 1358 | 1349 | 1345 | 1493 |
| `float-nan-max` | 25 | 346 | 625 | 842 | 834 | 825 | 973 |
| `float-nan-min` | 25 | 338 | 597 | 831 | 823 | 817 | 966 |
| `float-regression` | 30 | 483 | 805 | 1057 | 1049 | 1031 | 1161 |
| `float-shallow` | 20 | 188 | 411 | 638 | 626 | 618 | 765 |
| `many-trees` | 1000 | 13003 | 13441 | 13654 | 13787 | 13807 | 13980 |
| `multi-logloss` | 5 | 111 | 306 | 560 | — | — | 650 |
| `multiclass` | 40 | 640 | 774 | 1021 | — | — | 1135 |
| `multiclass-ovr` | 40 | 448 | 824 | 946 | — | — | 1065 |
| `named-features` | 30 | 961 | 2018 | 2616 | — | — | 2552 |
| `text-bigram-nb` | 70 | 2480 | 3254 | 4028 | — | — | 3691 |
| `text-bm25` | 50 | 1386 | 1762 | 2202 | — | — | 2225 |
| `text-bow` | 30 | 1028 | 1865 | 2184 | — | — | 2269 |
| `text-letter2-bow` | 40 | 1915 | 2549 | 3114 | — | — | 3216 |
| `text-letter2-eow-skip` | 40 | 1668 | 2306 | 2848 | — | — | 2900 |
| `text-letter2-nb` | 70 | 3638 | 5158 | 5952 | — | — | 5691 |
| `text-letter3-eow-bow` | 40 | 1861 | 2585 | 2992 | — | — | 3091 |
| `text-lower-bow` | 30 | 1406 | 2727 | 2985 | — | — | 3297 |
| `text-mixed-bow` | 40 | 1147 | 2129 | 2738 | — | — | 2714 |
| `text-only-bow` | 30 | 877 | 1702 | 2091 | — | — | 2208 |
| `text-word2-eos-insert` | 40 | 1439 | 2035 | 2422 | — | — | 2451 |
| `text-word3-bow` | 40 | 1307 | 1778 | 2086 | — | — | 2328 |
| `text-word5-skip-bow` | 40 | 1505 | 1903 | 2348 | — | — | 2409 |

### Batch

| case | trees | symtree | C++ C API | Python | catboost-sys | catboost-rs | catboost-portable | catboost-rust |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cat-combo-ctr` | 50 | 985 | 272 | 170 | 257 | 358 | 358 | 258 |
| `cat-ctr` | 40 | 651 | 230 | 132 | 212 | 312 | 311 | 211 |
| `cat-ctr-buckets` | 40 | 731 | 267 | 172 | 256 | 355 | 363 | 249 |
| `cat-ctr-mean` | 40 | 733 | 186 | 127 | 198 | 277 | 276 | 192 |
| `cat-mixed` | 40 | 670 | 234 | 136 | 220 | 318 | 318 | 218 |
| `cat-onehot` | 30 | 386 | 198 | 98 | 178 | 281 | 282 | 174 |
| `cat-only` | 30 | 295 | 158 | 71 | 162 | 234 | 234 | 226 |
| `cat-regression` | 40 | 828 | 199 | 141 | 212 | 289 | 289 | 207 |
| `float-deep` | 40 | 262 | 92 | 530 | 168 | 174 | 165 | 222 |
| `float-nan-max` | 25 | 110 | 44 | 214 | 133 | 115 | 123 | 176 |
| `float-nan-min` | 25 | 104 | 42 | 207 | 131 | 122 | 122 | 174 |
| `float-regression` | 30 | 143 | 60 | 235 | 149 | 141 | 140 | 161 |
| `float-shallow` | 20 | 52 | 27 | 72 | 115 | 68 | 67 | 149 |
| `many-trees` | 1000 | 1502 | 1048 | 1233 | 1144 | 1141 | 1125 | 1186 |
| `multi-logloss` | 5 | 51 | 22 | 57 | 111 | — | — | 138 |
| `multiclass` | 40 | 326 | 203 | 246 | 270 | — | — | 322 |
| `multiclass-ovr` | 40 | 573 | 193 | 155 | 293 | — | — | 316 |
| `named-features` | 30 | 694 | 693 | 477 | 783 | — | — | 754 |
| `text-bigram-nb` | 70 | 1355 | 1544 | 1356 | 1623 | — | — | 1611 |
| `text-bm25` | 50 | 731 | 654 | 508 | 736 | — | — | 717 |
| `text-bow` | 30 | 684 | 617 | 478 | 699 | — | — | 686 |
| `text-letter2-bow` | 40 | 1280 | 1267 | 1070 | 1346 | — | — | 1406 |
| `text-letter2-eow-skip` | 40 | 1055 | 1034 | 843 | 1110 | — | — | 1094 |
| `text-letter2-nb` | 70 | 2377 | 3182 | 2910 | 3274 | — | — | 3259 |
| `text-letter3-eow-bow` | 40 | 1242 | 1191 | 1010 | 1275 | — | — | 1287 |
| `text-lower-bow` | 30 | 945 | 1747 | 1135 | 1655 | — | — | 1814 |
| `text-mixed-bow` | 40 | 794 | 722 | 503 | 824 | — | — | 777 |
| `text-only-bow` | 30 | 394 | 551 | 405 | 625 | — | — | 626 |
| `text-word2-eos-insert` | 40 | 793 | 673 | 541 | 757 | — | — | 743 |
| `text-word3-bow` | 40 | 616 | 528 | 406 | 612 | — | — | 599 |
| `text-word5-skip-bow` | 40 | 1089 | 802 | 668 | 902 | — | — | 866 |

In this run, symtree's median was lower than the C API's in 31 of 31 single-row cases and
4 of 31 batch cases. Compared with looping over symtree's single-row API in the same run,
its reusable batch scorer was 1.25–2.24× faster on the eight `cat-*` cases and 8.7× faster on
`many-trees`; on `multiclass-ovr` the single-row vector kernel was faster than the batch path.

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
