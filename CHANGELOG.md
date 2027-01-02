# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the version follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Predictions are part of the public contract: a change that moves the number produced for an
existing model is a minor release before 1.0, with a `BREAKING CHANGE:` note.

## [0.8.1] - 2027-01-02

Faster single-row scoring for uniform-depth large models and refreshed benchmark tables.
Predictions and accepted models are unchanged; zero dependencies and Rust 1.85 are unchanged.

### Performance

- Scalar single-row scoring uses fixed-depth leaf walks when all trees have depth 6 or 8
  and no split is one-hot. Large mixed depth-6 and depth-8 models score about 25% faster
  on a single row. Existing predictions and the golden corpus are unchanged.
- Add the `mixed-wide-d8` production benchmark model and publish 45-model comparison tables
  on the fixed-frequency benchmark host.

### Added

- The production benchmark matrix now has nine model types and 45 cases; CI and local
  controls include the depth-6 and depth-8 wide models.

## [0.8.0] - 2027-01-01

This release of `symtree` and `symtree-cli` speeds up single-row scoring for large text and
categorical models. Predictions and the models accepted by the `.cbm` and JSON readers are
unchanged. The library still has zero dependencies and requires Rust 1.85 or later.

### Added

- `LoadOptions::with_max_row_table_bytes` sets the memory budget for precomputed CTR codes
  and leaf-index bits. `LoadOptions::max_row_table_bytes` returns the budget. The default is
  64 MiB per model, excluding metadata. Set it to zero to disable both tables.
- The `text-mixed-wide` golden case covers text, one-hot and CTR splits in the same model.
  Existing golden cases were left unchanged.

### Performance

- Large text models can use the quantized single-row path. The loader can precompute CTR
  codes and, for scalar models, the bits each feature contributes to the leaf index.
- For wide rows, the scorer walks the splits when reading the precomputed bits would cost
  more. A new production benchmark covers models with 1,000 float and 16 categorical features.

## [0.7.1] - 2026-12-30

Faster CTR lookups on large tables and refreshed benchmark tables. Predictions are unchanged
and existing `corpus/v1` cases were not regenerated.

### Performance

- Large CTR tables build a high-hash-bit prefix index that narrows the binary search before
  lookup. Predictions are unchanged.
- Publish refreshed benchmark tables on the 33-case corpus, including `cat-ctr-prefix`.

### Added

- The `cat-ctr-prefix` golden case and tests pin that the prefix range is narrowed and
  consulted by lookup; `corpus/v1` gains this case.

## [0.7.0] - 2026-12-30

Reusable category hashes and the signed CatBoost C API representation. Predictions and the
golden corpus are unchanged.

### Added

- `CatHash`, `Features::cat_hash`, `CatHash::new`, `CatHash::from_raw` and `CatHash::to_raw` for
  hashing a category once and reusing it across rows and models, including signed hashes from the
  CatBoost C API (`GetStringCatFeatureHash`, `CalcModelPredictionWithHashedCatFeatures`).
  Predictions and existing APIs are unchanged. A new example, `02_cat_hash`, shows row and hash
  reuse and the C API signed representation.
- A separate category-hash benchmark under `ci/bench/` that measures string building and
  end-to-end scoring against precomputed hashes, with shared-hash preparation time measured
  separately. Existing benchmark results are unchanged.

## [0.6.0] - 2026-12-30

Large-model loading limits and wider quantized single-row scoring. Valid-model
predictions are unchanged; `corpus/v1` gains one new case and existing cases were
not regenerated.

### Breaking changes

- BREAKING CHANGE: the default whole-file cap and the `.cbm` `FlatBuffers` core
  limit grow from 256 MiB to the `FlatBuffers` maximum (2 147 483 647 bytes), so
  inputs larger than 256 MiB now load instead of being rejected. Use
  `LoadOptions::with_max_file_bytes` to restore a tighter cap.

### Added

- `LoadOptions` with builder methods for the protective loader limits, and
  `Model::from_path_with_options`, `Model::from_bytes_with_options` and
  `Model::from_json_with_options` to load with explicit limits. Existing
  entry points use the documented defaults. CTR tables and CTR features have
  separate limits through `with_max_ctr_tables` and `with_max_ctr_features`.
- The whole-file `with_max_file_bytes` cap applies identically to path and byte
  loads; its default is the FlatBuffers maximum and `None` removes it explicitly.
- `Scorer` and `Model::scorer()` for reusable single-row scoring; the scratch grows
  beyond the inline capacity and is reused across calls without changing predictions.
  The benchmark harness measures single rows through this handle.
- The `cat-combo-ctr-depth10` golden case pins a 50-tree depth-10 model with six
  categorical features and four-feature CTR projections.

### Changed

- Mixed models without text whose stack feature kernel does not fit use the
  quantized single-row kernel at any tree count, including more than 512 columns
  and 128 CTR slots through a stack-to-heap scratch. Small models keep the stack
  feature kernel, and the model no longer stores both kernels. Declared but unused
  features do not disable the quantized row.
- A path load reads at most the whole-file cap plus one byte, so an oversized
  file is rejected before it is buffered.
- `from_path` and `from_bytes` now run the same load checks and options; a file
  accepted from memory is accepted from disk under the same options.
- The CTR reader validates table and index counts against the tail and the
  configured limits before reserving memory.
- The performance gate includes checked-in cases added after the baseline.

## [0.5.1] - 2026-12-30

Performance release for `symtree` and `symtree-cli`. Public APIs, accepted model formats,
the golden corpus, dependencies and the Rust 1.85 minimum are unchanged. Raw predictions
matched `v0.5.0` bit for bit on the golden corpus and all 35 production models.

### Performance

- Add specialized single-row kernels for categorical and text features, and a compact
  byte-binned batch kernel for float models.
- Quantize more float and mixed models for allocation-free scalar scoring. Compiled split
  records use four bytes.
- Batch scoring reuses the original leaf arrays and shares byte bins across float, CTR and
  one-hot splits. The compact float batch kernel specializes the leaf gather for two and three
  outputs.

### Changed

- The CBM and JSON readers keep one contiguous leaf array instead of copying each tree's
  leaves during model assembly.
- Publish refreshed benchmark tables, including the 35-model production comparison.

## [0.5.0] - 2026-12-29

Malformed text calcer validation and documentation clarifications. Valid-model predictions are
unchanged and `corpus/v1` was not regenerated.

### Breaking changes

- BREAKING CHANGE: `NaiveBayes` and `BM25` reject non-finite calculation parameters at load with
  `FormatError::NonFiniteValue`: `class_prior` and `token_prior` for Naive Bayes, and `k`, `b` and
  `truncate_border` for BM25. A non-finite parameter could silently change predictions.
- BREAKING CHANGE: `NaiveBayes` and `BM25` reject active class indices at or above `num_classes`
  at load with `FormatError::TreeShape`; such indices previously loaded and failed only when a row
  was scored. A model that used to load is now rejected.

### Changed

- Regression tests cover non-finite calcer parameters, active class bounds, the inclusive `2^53`
  token-count limit, and the generic `f32` split comparison.
- Documentation clarifies the JSON export entry point, non-symmetric tree rejection, the
  embedding error variant and the long-term CatBoost coverage goal.
- The `llms.txt` dependency example now pins `symtree = "0.5"`.

## [0.4.0] - 2026-12-20

Malformed model validation. Valid-model predictions are unchanged and `corpus/v1` was not
regenerated.

### Breaking changes

- BREAKING CHANGE: malformed history CTR tables that previously loaded are now rejected with
  `FormatError::TreeShape`: a history needs at least two classes and a whole number of class rows,
  a `Borders` target border must be below `classes - 1`, a `Buckets` target border must be below
  `classes`, and the CTR type must match the table shape. This also removes a panic on a
  one-class history.
- BREAKING CHANGE: `NaiveBayes` and `BM25` text calcers reject token counts above `2^53` with
  `FormatError::LimitExceeded`; such counts cannot be represented exactly by `f64`.

### Changed

- Both model readers and CTR table construction validate history CTR class counts and target-border
  bounds at load time.
- Dead fallback branches were removed from the loss, scale/bias and CTR code paths.
- The `llms.txt` dependency example now pins `symtree = "0.4"`, and `sym predict` documentation
  says to compare output values numerically rather than by a byte diff against `expected.tsv`.

## [0.3.0] - 2026-12-15

Batch scoring, a CatBoost version parity matrix, and corrected `MultiLogloss` parity. The batch
path is bit-identical to single-row calls; `MultiLogloss` now applies independent sigmoids, and a
multiclass class layout that would need outputs inserted or reordered is rejected at load.

### Breaking changes

- BREAKING CHANGE: `MultiLogloss`/`MultiLogLoss` now report `Loss::MultiLogloss` and apply an
  independent sigmoid to each raw output. Raw scores are unchanged. The CatBoost 1.2.10 golden
  for both formats is in `corpus/v2`; all `corpus/v1` fixtures are retained byte-for-byte.
- BREAKING CHANGE: both model readers reject multiclass models whose external class layout
  differs from the internal output positions, with `UnsupportedError::ClassLayout`.
- BREAKING CHANGE: `Model::scale`, `Model::bias` and `VectorVerdict::argmax` return `Scale`,
  `&Bias` and `Option<OutputIndex>` respectively. Use `Scale::get`, `Bias::values` and
  `OutputIndex::get` to access the underlying values.

### Fixed

- `sym predict` scores an empty categorical field on a line of its own.
- The version matrix reports custom `--results` paths without changing its exit status.
- The JSON reader enforces the output dimension limit before allocating the bias vector.

### Added

- `Model::batch` and `Batch`: a reusable batch scorer with `predict_many`,
  `predict_many_features`, `predict_vector_many` and `predict_vector_many_features`, each writing
  into a caller-owned `Vec`. The split plan and the scratch buffers are built once; a steady float
  or categorical call allocates nothing (a text model still allocates its tokenizer buffers per
  row). Predictions are bit-identical to the single-row methods;
- a CatBoost version parity matrix: `scripts/version_matrix.py` trains every golden case with each
  release in `ci/version-matrix/versions.toml` (starting at the `1.2.10` baseline), runs the golden
  and cross-format tests against that generated corpus and writes the per-case result under
  `ci/version-matrix/results/`; the integration tests accept `SYMTREE_CORPUS` and `SYMTREE_CASE`, so
  a version corpus is scored without touching `corpus/v1`; predictions are unchanged.

### Changed

- Batch scoring computes the row-only work once per row instead of once per split: float features
  are binarized per slot, category hashes are read per feature, and each distinct CTR projection,
  table lookup and CTR value is evaluated once and shared by every tree. Shared split conditions
  are deduplicated. Rows are scored in blocks with the tree loop outside the row loop, so a tree's
  leaf block is read once per block instead of once per row; that is what moves the 1000-tree
  `many-trees` case. A float-only model whose leaves stay in a small cache keeps the per-row
  kernel, because a blocked run measured slower for that group. `predict_many`,
  `predict_many_features`, `predict_vector_many` and `predict_vector_many_features` use this plan
  from 64 rows on; `predict`/`predict_features` are unchanged. Predictions are bit-identical, so
  `corpus/v1` is untouched;
- raw predictions no longer compute the classification link function they discard, which also
  speeds up a single `predict_features` call on a categorical or text model.

## [0.2.0] - 2026-12-12

Multiclass inference and the `sym` command line. Every model that loaded in `0.1.1` produces the
same prediction; the golden corpus only gains the two multiclass cases.

### Added

- `MultiClass` and `MultiClassOneVsAll` in both readers: the leaf block of one tree is
  `[leaf * ApproxDimension + class]`, the `ScaleAndBias` bias is a vector, and the output dimension
  is read from `ApproxDimension` (`.cbm`) or from the bias vector (JSON);
- `Model::predict_vector`, `verdict_vector`, `predict_vector_features`,
  `verdict_vector_features`, `predict_vector_many` and `predict_vector_many_features`, returning
  one value per class and, for a classification loss, one probability per class; `VectorVerdict`
  exposes `raw`, `probability`, `len` and `argmax` (the first maximum wins);
- `Model::dimension`, `Model::max_depth`, `Model::scale`, `Model::bias` and `Loss::name` for
  inspect-style callers;
- the `symtree-cli` crate and its `sym` binary with four commands:
  - `sym predict --model PATH --input PATH [--header] [--format tsv|csv]` prints one verdict per
    row as `raw<TAB>probability`, matching `expected.tsv`; a bad row names its line and column;
  - `sym inspect PATH` prints the loss, dimension, tree and depth counts, the feature map with
    `nan_mode` and names, and `scale`/`bias`;
  - `sym hash PATH` prints a stable 64-bit FNV-1a fingerprint of the model file;
  - `sym bench PATH [--rows N]` reports model load time and per-row latency on a synthetic row;
- golden cases `multiclass` (float, 3 classes, `MultiClass`) and `multiclass-ovr` (one categorical
  feature, 4 classes, `MultiClassOneVsAll`), checked against CatBoost's `Probability` prediction;

### Changed

- a scalar call on a model whose `ApproxDimension` is greater than one now returns
  `ShapeError::ScalarOutput { dimension }` instead of truncating the vector;
- `MultiLogloss`/`MultiLogLoss` are accepted as aliases of `MultiClass`;
- a model with a dimension above one and a scalar loss is rejected at load with
  `UnsupportedError::Loss`; a bias or leaf block that disagrees with the dimension is
  `FormatError::TreeShape`;
- `Model::new` is crate-private and validates the dimension, the loss and every tree's leaf count
  at construction;
- `Model::bias` returns a slice; a scalar model returns a one-element slice;
- the benchmark harness scores a multiclass case through the vector API and reports the
  result-vector allocation;
- the README performance tables are refreshed on all 30 corpus cases at `0.2.0`, with the run and
  frequency samples committed under `ci/bench/results/`.

## [0.1.1] - 2026-12-12

Docs and benchmark only: the crate sources and every prediction are identical to `0.1.0`.

### Added

- published benchmark results comparing the core with the CatBoost C API, Python-CatBoost and four
  crates.io FFI wrappers (`catboost-sys`, `catboost-rs`, `catboost-portable`, `catboost-rust`) on
  the golden corpus, on one core at a fixed 2.5 GHz, with the environment, frequency samples and
  checksum validation recorded next to the raw run; the README gains single-row and batch
  Performance tables. Predictions are unchanged.

## [0.1.0] - 2026-12-10

First publish: the library only. The `sym` CLI and `MultiClass`/`MultiClassOneVsAll` ship in
`0.2.0`; a multiclass model is rejected with a typed error rather than scored as binary. Text models are `.cbm`-only because CatBoost cannot export
them to JSON. The core has no dependencies, the MSRV is 1.85, and the golden corpus stays in the
repository instead of the published package.

### Added

- the CatBoost JSON export reader for float features, `nan_mode`, scalar losses
  (`Logloss`, `CrossEntropy`, `RMSE`, `MAE`, `Quantile`, `MAPE`) and `scale`/`bias`;
- the canonical `.cbm` container reader (`CBM1`, a hand-written bounds-checked FlatBuffers
  core) producing the same model as the JSON path, with typed errors for truncated input, trailing
  bytes, unsupported feature/CTR/tree types and unknown core versions;
- a cross-format test that requires `.cbm` and JSON to select the same leaf in every tree and to
  agree on raw/probability values within the parity tolerance;
- `Model::from_path`, `from_bytes`, `from_json`, `predict`, `predict_many`, `verdict`,
  `leaf_indexes`, `loss`, `features` and `trees`;
- `FeatureMap::name`, `names`, `index_of`, `float_features`, `categorical_features` and
  `text_features`; feature names are read from the JSON `feature_id` and the `.cbm` `FeatureId`
  field, the `named-features` case pins a real model whose float, categorical and text features
  all carry a name, and an empty id is reported as an unnamed feature;
- a golden corpus generated by Python-CatBoost 1.2.10, including exact per-tree leaf indices;
- `ci/local-gates.sh`, the snippet check, the corpus-hash check and the zero-dependency
  enforcement;
- categorical features: one-hot splits, CTR tables (`Borders`, `Buckets`, `BinarizedTargetMeanValue`,
  `FloatTargetMeanValue`, `Counter`, `FeatureFreq`) and CTR combinations that mix categories with
  float splits, in both the `.cbm` and JSON readers;
- `Features`, the input row for models with categorical features, and the
  `predict_features`/`verdict_features`/`predict_many_features`/`leaf_indexes_features` calls;
- CatBoost's `CityHash` version 1 category hash and the `MAGIC_MULT` projection fold, pinned by
  reference values from the Python package;
- golden cases for one-hot, CTR, CTR combinations, a model with no float features, a model that
  mixes one-hot and CTR, and CTR over a regression target;
- text features from the `.cbm` `text_process_v2` part: `ByDelimiter` tokenization, `Word`
  dictionaries of order 1 to 5 (including the `skip_step` and end-of-sentence policies), `Letter`
  n-gram dictionaries (including the end-of-word policy), `MurmurHash2` lookup and the `BoW`,
  `NaiveBayes` and `BM25` calcers;
- `Features::text`, `FeatureKind::Text` and `UnsupportedError::TextProcessing`;
- golden text cases (`text-bow`, `text-only-bow`, `text-lower-bow`, `text-mixed-bow`,
  `text-bigram-nb`, `text-bm25`, `text-word3-bow`, `text-word5-skip-bow`, `text-word2-eos-insert`,
  `text-letter2-bow`, `text-letter3-eow-bow`, `text-letter2-eow-skip`, `text-letter2-nb`),
  recorded as `.cbm`-only because CatBoost cannot export a model with text features to JSON.

### Changed

- a model with categorical features is scored through `Features`; `predict(&[f64])` rejects it with
  `ShapeError::FeatureType` instead of ignoring the categories;
- a model with text features is now accepted from `.cbm` and scored through `Features`; unsupported
  tokenizer, dictionary or calcer variants are rejected with `UnsupportedError::TextProcessing`;
- `ci/check-corpus.sh` hashes `model.json` only for cases whose manifest declares the JSON format;
- `FeatureMap::nan_modes()` is replaced by `FeatureMap::kinds()`, which reports the kind of every
  flat feature; the model still rejects a `NaN` under a `Forbidden` mode;
- an unknown `nan_mode` treatment is `UnsupportedError::FeatureType` in both readers: CatBoost
  records only `AsIs`, `AsFalse` and `AsTrue`, so `Forbidden` is a training option and not a
  model state;
- `Model::from_path` rejects a file above the documented size limit before reading it;
- a `.cbm` without the optional `TreeStartOffsets` vector now loads; the offsets are derived from
  the tree sizes, and a stored vector that disagrees is still rejected;
- the golden gate scores both the `.cbm` container and the JSON export against the reference, and
  reads its tolerances from each case's manifest;
- `gen_corpus.py` takes `--case NAME` so a new case does not rewrite the model files of the
  existing ones (they embed a training timestamp).

### Fixed

- lowercasing now matches CatBoost's per-character Unicode mapping, so `İ`, `Σ` and `ẞ` tokenize
  like the reference implementation instead of expanding or picking a context-dependent form;
- a model that declares a text feature but never uses it in a tree now loads even though CatBoost
  omits the `text_process_v2` part.
