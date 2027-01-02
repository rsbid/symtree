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
| Raise or lower protective load limits | `Model::from_path_with_options(path, &options)?` with `LoadOptions` |
| Check the expected feature count | `model.features().len()` |
| Read feature names or find a feature by name | `model.features().name(index)`, `.index_of("name")` |
| List float, categorical or text feature indices | `.float_features()`, `.categorical_features()`, `.text_features()` |
| Score a model with categorical or text features | `model.predict_features(&row)?` |
| Hash a category once and reuse it in many rows | `let city = CatHash::new("Moscow"); Features::new().cat_hash(city)` |
| Import or export a CatBoost C API category hash | `CatHash::from_raw(raw)`, `.to_raw()` |
| Score many mixed rows | `model.predict_many_features(&rows)?` |
| Reuse single-row scratch in a hot loop | `model.scorer()?.predict_features(&row)?` |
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

Small mixed models keep the stack feature kernel. When that kernel runs out of space, models
with categorical or text features use the quantized single-row kernel if each column's codes
fit in one byte. Otherwise they use the generic kernel. For single-row scoring in a service, keep one
`Model::scorer()` handle and call `predict_features` or `verdict_features` (and the vector
variants) on it; after the buffers reach their size, repeated calls allocate no scratch.
Predictions stay bit-identical to the one-call methods.

Loading applies protective limits to counts, JSON budgets and allocation sizes. The defaults keep
the documented limits. The default whole-file cap is the FlatBuffers maximum (2 147 483 647 bytes),
replacing the old fixed 256 MiB cap; `with_max_file_bytes(None)` removes that cap explicitly for a
larger trusted file. Use `LoadOptions` when a valid CatBoost model is larger than a default limit
or when an untrusted input needs a tighter one:

```rust
use symtree::{LoadOptions, Model};

let options = LoadOptions::default().with_max_trees(500_000).with_max_borders(50_000_000);
let model = Model::from_path_with_options("large.cbm", &options)?;
```

`Model::from_bytes_with_options` and `Model::from_json_with_options` accept the same options and
apply the same checks, including `with_max_file_bytes(Some(n))`. CTR tables and CTR features have
separate limits: `with_max_ctr_tables` and `with_max_ctr_features`.

The quantized kernel can precompute CTR codes and, for scalar models, leaf-index bits at load
time. `LoadOptions::with_max_row_table_bytes(n)` sets the budget for these data arrays (64 MiB
by default, excluding metadata). Zero disables both optimizations without changing predictions.

A model with categorical features takes a `Features` row, built in the model's flat feature order:

```rust
use symtree::{Features, Model};

let model = Model::from_path("model.cbm")?;
let row = Features::new().float(0.5).cat("Moscow");
let score: f64 = model.predict_features(&row)?;
```

The category string is hashed once when the value is pushed; prediction reuses the hash. To hash a
category once and build many rows, hash it into a `CatHash` and pass it to `Features::cat_hash`. A
whole `Features` row can also be reused by any model with the same flat feature layout, which keeps
the shared part of a request out of the per-row hashing cost:

```rust
use symtree::{CatHash, Features, Model};

let model = Model::from_path("model.cbm")?;
let city = CatHash::new("Moscow");
let device = CatHash::new("mobile");
for candidate in candidates {
    let row = Features::new()
        .cat_hash(city)
        .cat_hash(device)
        .cat(&candidate.domain)
        .float(candidate.price);
    let score: f64 = model.predict_features(&row)?;
    let _ = score;
}
```

`CatHash::to_raw` returns the signed `i32` representation of CatBoost's `GetStringCatFeatureHash`,
and `CatHash::from_raw` imports a hash computed by the C API or accepted by
`CalcModelPredictionWithHashedCatFeatures`. `from_raw` accepts every `i32` without validating where
it came from; an arbitrary value can produce a wrong prediction.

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

`symtree` uses `#![forbid(unsafe_code)]` and has zero dependencies. It builds in seconds
without a C++ toolchain or an external runtime.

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

We compared the **symtree 0.8.0 working tree** with the **CatBoost 1.2.10 C API** on the same `.cbm` files and
rows. Both engines scored raw predictions on one logical CPU (Intel Core i5-7600, CPU 2,
2.5 GHz, turbo disabled). We reused `Model::scorer()` and `Model::batch()` and excluded model
loading and warmup. Each timed pass included the output checksum.

The table counts models where symtree had lower median latency across five repetitions.
The last column is the median of the per-model ratios. Values above 1× favor symtree.

| Models | Rows per call | Faster with symtree | Median C API time / symtree time |
|---|---:|---:|---:|
| Golden corpus | 1 | 34/34 | 1.95× |
| Golden corpus | 100,000 | 17/34 | 1.01× |
| Large models | 1 | 33/45 | 1.12× |
| Large models | 8 | 34/45 | 1.12× |
| Large models | 32 | 5/45 | 0.47× |
| Large models | 128 | 5/45 | 0.52× |
| Large models | 1,024 | 13/45 | 0.59× |
| Large models | 20,000 | 12/45 | 0.60× |

### Golden corpus

Each timing is the median [min–max] in nanoseconds per row across five runs of 100,000 rows.
The single-row columns measure one call per row; the batch columns measure one call per run.
For categorical inputs, symtree uses precomputed hashes and the C API hashes strings during
scoring. See the [68 measurements](ci/bench/results/2027-01-02-i5-7600-2p5ghz-2.tsv)
[run metadata](ci/bench/results/2027-01-02-i5-7600-2p5ghz-2.toml) and
[benchmark protocol](ci/bench/README.md).

| Case | Trees | symtree single | C API single | symtree batch | C API batch |
|---|---:|---:|---:|---:|---:|
| `cat-combo-ctr` | 50 | 1,042 [1,039–1,084] | 2,510 [2,508–2,511] | 479 [479–483] | 274 [247–305] |
| `cat-combo-ctr-depth10` | 50 | 1,464 [1,463–1,464] | 8,892 [8,889–8,906] | 2,089 [2,089–2,093] | 858 [854–933] |
| `cat-ctr` | 40 | 763 [763–766] | 1,871 [1,871–1,874] | 332 [331–337] | 229 [203–261] |
| `cat-ctr-buckets` | 40 | 841 [837–842] | 2,169 [2,167–2,173] | 444 [443–445] | 266 [241–298] |
| `cat-ctr-mean` | 40 | 730 [727–736] | 1,756 [1,755–1,762] | 306 [306–306] | 186 [185–236] |
| `cat-ctr-prefix` | 1 | 83 [83–83] | 731 [731–732] | 95 [94–95] | 87 [87–129] |
| `cat-mixed` | 40 | 768 [767–771] | 1,905 [1,905–1,905] | 334 [334–334] | 233 [208–265] |
| `cat-onehot` | 30 | 793 [788–816] | 1,124 [1,124–1,125] | 164 [164–164] | 198 [175–230] |
| `cat-only` | 30 | 521 [520–521] | 1,530 [1,529–1,530] | 239 [238–240] | 152 [152–203] |
| `cat-regression` | 40 | 799 [789–800] | 1,940 [1,939–1,947] | 383 [383–384] | 198 [198–248] |
| `float-deep` | 40 | 799 [799–800] | 1,131 [1,130–1,131] | 258 [258–259] | 92 [92–103] |
| `float-nan-max` | 25 | 294 [293–294] | 632 [632–632] | 113 [113–114] | 44 [44–54] |
| `float-nan-min` | 25 | 289 [289–290] | 604 [604–604] | 107 [106–107] | 42 [41–52] |
| `float-regression` | 30 | 416 [416–416] | 817 [809–824] | 141 [141–141] | 60 [60–70] |
| `float-shallow` | 20 | 184 [184–185] | 415 [415–415] | 56 [56–56] | 27 [27–36] |
| `many-trees` | 1000 | 11,943 [11,937–11,945] | 13,512 [13,507–13,516] | 1,370 [1,370–1,371] | 1,052 [1,049–1,059] |
| `multi-logloss` | 5 | 115 [115–117] | 311 [311–311] | 28 [28–28] | 22 [22–32] |
| `multiclass` | 40 | 595 [594–596] | 783 [783–783] | 137 [137–138] | 204 [202–212] |
| `multiclass-ovr` | 40 | 529 [528–531] | 824 [824–824] | 381 [380–381] | 193 [192–236] |
| `named-features` | 30 | 919 [915–919] | 2,034 [2,020–2,038] | 515 [515–515] | 693 [688–768] |
| `text-bigram-nb` | 70 | 2,318 [2,317–2,320] | 3,235 [3,234–3,238] | 948 [947–949] | 1,566 [1,546–1,607] |
| `text-bm25` | 50 | 1,325 [1,319–1,326] | 1,762 [1,762–1,763] | 492 [492–493] | 649 [647–713] |
| `text-bow` | 30 | 1,006 [1,004–1,006] | 1,864 [1,864–1,866] | 532 [531–532] | 620 [616–680] |
| `text-letter2-bow` | 40 | 1,863 [1,862–1,871] | 2,552 [2,550–2,553] | 1,089 [1,088–1,091] | 1,260 [1,257–1,324] |
| `text-letter2-eow-skip` | 40 | 1,660 [1,658–1,667] | 2,301 [2,299–2,308] | 922 [922–923] | 1,025 [1,019–1,076] |
| `text-letter2-nb` | 70 | 3,512 [3,510–3,522] | 5,131 [5,129–5,134] | 2,115 [2,113–2,120] | 3,180 [3,165–3,239] |
| `text-letter3-eow-bow` | 40 | 1,804 [1,798–1,821] | 2,596 [2,595–2,597] | 1,039 [1,039–1,043] | 1,190 [1,189–1,263] |
| `text-lower-bow` | 30 | 1,378 [1,373–1,384] | 2,530 [2,529–2,530] | 767 [767–768] | 1,580 [1,576–1,644] |
| `text-mixed-bow` | 40 | 1,095 [1,071–1,112] | 2,122 [2,120–2,127] | 524 [524–524] | 723 [718–808] |
| `text-mixed-wide` | 100 | 1,110 [1,110–1,111] | 3,897 [3,897–3,903] | 703 [702–707] | 771 [769–855] |
| `text-only-bow` | 30 | 838 [838–839] | 1,719 [1,719–1,720] | 392 [392–392] | 556 [551–617] |
| `text-word2-eos-insert` | 40 | 1,334 [1,333–1,342] | 2,040 [2,037–2,041] | 588 [587–588] | 678 [678–741] |
| `text-word3-bow` | 40 | 1,272 [1,270–1,273] | 1,787 [1,786–1,789] | 461 [461–461] | 526 [524–593] |
| `text-word5-skip-bow` | 40 | 1,391 [1,390–1,393] | 1,891 [1,891–1,891] | 745 [744–745] | 846 [842–906] |

### Large models

The [production benchmark](ci/bench/production/README.md) covers 45 models with 1,000–10,000
trees. The table shows the nine models with 10,000 trees, in median [min–max] nanoseconds
per row over 20,000 rows per run. For mixed production models, both engines use precomputed
category hashes in the summary and the detailed table. The
[550 measurements](ci/bench/production/results/2027-01-02-i5-7600-2p5ghz-2.tsv)
also include C API timings with string inputs for those models; the
[run metadata](ci/bench/production/results/2027-01-02-i5-7600-2p5ghz-2.toml)
records the hardware, hashes and frequency samples.

| Case | Trees | symtree single | C API single | symtree batch | C API batch |
|---|---:|---:|---:|---:|---:|
| `prod-float-d10-10000` | 10000 | 338,202 [337,937–338,426] | 483,734 [483,615–484,318] | 37,989 [37,971–38,027] | 61,259 [61,231–61,350] |
| `prod-float-d4-10000` | 10000 | 84,155 [84,085–84,288] | 92,073 [92,024–92,162] | 13,580 [13,558–13,595] | 9,680 [9,675–9,682] |
| `prod-float-d6-10000` | 10000 | 168,757 [167,702–170,465] | 164,833 [163,875–165,692] | 15,701 [15,658–15,740] | 11,040 [10,986–11,266] |
| `prod-float-d8-10000` | 10000 | 327,763 [327,466–327,870] | 427,245 [427,144–427,529] | 19,077 [19,041–19,257] | 22,340 [22,278–22,490] |
| `prod-mixed-d6-10000` | 10000 | 202,698 [201,177–203,852] | 152,983 [151,418–153,468] | 15,399 [15,391–15,419] | 10,725 [10,692–11,058] |
| `prod-mixed-d8-10000` | 10000 | 334,855 [334,298–335,043] | 387,675 [387,372–388,415] | 18,612 [18,596–18,648] | 22,572 [22,503–22,892] |
| `prod-mixed-wide-d6-10000` | 10000 | 214,494 [213,526–215,368] | 175,485 [174,450–179,315] | 29,406 [29,363–29,425] | 12,111 [12,096–12,338] |
| `prod-mixed-wide-d8-10000` | 10000 | 348,542 [348,486–348,868] | 401,495 [400,806–401,988] | 40,077 [40,045–40,223] | 23,484 [23,403–23,768] |
| `prod-multiclass-d6-10000` | 10000 | 337,824 [337,482–338,018] | 377,495 [377,264–378,183] | 23,138 [23,106–23,200] | 49,914 [49,741–49,964] |

## Build

```bash
cargo test --workspace
bash ci/local-gates.sh
```

No features are required. The crate is `std`, zero-dependency and has no build script.

## License

MIT OR Apache-2.0.

Not affiliated with Yandex; CatBoost is a trademark of its owners.
