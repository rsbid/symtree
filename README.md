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

We compared **symtree 0.8.0** with the **CatBoost 1.2.10 C API** on the same `.cbm` files and
rows. Both engines scored raw predictions on one logical CPU (Intel Core i5-7600, CPU 2,
2.5 GHz, turbo disabled). We reused `Model::scorer()` and `Model::batch()` and excluded model
loading and warmup. Each timed pass included the output checksum.

The table counts models where symtree had lower median latency across five repetitions.
The last column is the median of the per-model ratios. Values above 1× favor symtree.

| Models | Rows per call | Faster with symtree | Median C API time / symtree time |
|---|---:|---:|---:|
| Golden corpus | 1 | 34/34 | 1.98× |
| Golden corpus | 100,000 | 17/34 | 0.99× |
| Large models | 1 | 29/35 | 1.15× |
| Large models | 8 | 29/35 | 1.13× |
| Large models | 32 | 5/35 | 0.52× |
| Large models | 128 | 5/35 | 0.55× |
| Large models | 1,024 | 12/35 | 0.67× |
| Large models | 20,000 | 11/35 | 0.67× |

### Golden corpus

Each timing is the median [min–max] in nanoseconds per row across five runs of 100,000 rows.
The single-row columns measure one call per row; the batch columns measure one call per run.
For categorical inputs, symtree uses precomputed hashes and the C API hashes strings during
scoring. See the [68 measurements](ci/bench/results/2027-01-02-i5-7600-2p5ghz.tsv)
[run metadata](ci/bench/results/2027-01-02-i5-7600-2p5ghz.toml) and
[benchmark protocol](ci/bench/README.md).

| Case | Trees | symtree single | C API single | symtree batch | C API batch |
|---|---:|---:|---:|---:|---:|
| `cat-combo-ctr` | 50 | 1,009 [1,009–1,009] | 2,522 [2,521–2,526] | 461 [461–465] | 278 [249–313] |
| `cat-combo-ctr-depth10` | 50 | 1,457 [1,457–1,459] | 9,080 [9,077–9,095] | 1,910 [1,908–1,915] | 864 [861–946] |
| `cat-ctr` | 40 | 767 [766–768] | 1,857 [1,856–1,857] | 323 [323–328] | 233 [204–267] |
| `cat-ctr-buckets` | 40 | 858 [856–869] | 2,186 [2,184–2,190] | 428 [425–428] | 270 [241–305] |
| `cat-ctr-mean` | 40 | 728 [726–738] | 1,827 [1,827–1,833] | 303 [302–304] | 185 [184–240] |
| `cat-ctr-prefix` | 1 | 83 [83–83] | 729 [729–729] | 95 [95–95] | 87 [87–133] |
| `cat-mixed` | 40 | 764 [763–765] | 1,922 [1,921–1,922] | 324 [323–325] | 236 [207–270] |
| `cat-onehot` | 30 | 781 [773–782] | 1,126 [1,125–1,126] | 163 [163–164] | 201 [172–236] |
| `cat-only` | 30 | 521 [521–521] | 1,526 [1,525–1,526] | 224 [224–224] | 152 [151–207] |
| `cat-regression` | 40 | 790 [790–791] | 1,931 [1,930–1,933] | 365 [365–366] | 199 [197–254] |
| `float-deep` | 40 | 809 [809–812] | 1,129 [1,128–1,133] | 262 [261–262] | 93 [92–104] |
| `float-nan-max` | 25 | 276 [276–276] | 625 [624–626] | 115 [114–115] | 44 [44–55] |
| `float-nan-min` | 25 | 269 [268–269] | 602 [601–603] | 107 [107–107] | 42 [42–53] |
| `float-regression` | 30 | 415 [415–415] | 815 [814–818] | 144 [142–144] | 60 [60–71] |
| `float-shallow` | 20 | 181 [180–181] | 414 [414–415] | 57 [57–58] | 27 [27–38] |
| `many-trees` | 1000 | 12,028 [12,025–12,034] | 13,553 [13,546–13,566] | 1,436 [1,416–1,465] | 1,049 [1,047–1,058] |
| `multi-logloss` | 5 | 112 [111–112] | 309 [309–310] | 29 [29–29] | 22 [22–33] |
| `multiclass` | 40 | 595 [594–595] | 783 [782–785] | 137 [137–138] | 204 [202–214] |
| `multiclass-ovr` | 40 | 543 [543–543] | 827 [827–828] | 385 [385–386] | 193 [192–241] |
| `named-features` | 30 | 900 [899–907] | 2,013 [2,013–2,022] | 499 [498–499] | 692 [688–773] |
| `text-bigram-nb` | 70 | 2,295 [2,292–2,300] | 3,234 [3,231–3,238] | 974 [974–975] | 1,553 [1,543–1,620] |
| `text-bm25` | 50 | 1,283 [1,281–1,285] | 1,764 [1,763–1,765] | 500 [500–501] | 652 [650–719] |
| `text-bow` | 30 | 983 [982–984] | 1,869 [1,869–1,870] | 537 [537–538] | 618 [617–685] |
| `text-letter2-bow` | 40 | 1,864 [1,863–1,867] | 2,559 [2,557–2,572] | 1,105 [1,105–1,105] | 1,260 [1,258–1,329] |
| `text-letter2-eow-skip` | 40 | 1,646 [1,645–1,655] | 2,312 [2,309–2,321] | 943 [943–944] | 1,030 [1,021–1,093] |
| `text-letter2-nb` | 70 | 3,436 [3,434–3,450] | 5,129 [5,127–5,135] | 2,080 [2,077–2,084] | 3,178 [3,167–3,247] |
| `text-letter3-eow-bow` | 40 | 1,752 [1,750–1,759] | 2,593 [2,592–2,594] | 1,070 [1,070–1,075] | 1,190 [1,189–1,260] |
| `text-lower-bow` | 30 | 1,327 [1,324–1,327] | 2,509 [2,508–2,513] | 765 [765–765] | 1,576 [1,573–1,649] |
| `text-mixed-bow` | 40 | 1,070 [1,067–1,071] | 2,130 [2,125–2,135] | 530 [530–531] | 722 [717–810] |
| `text-mixed-wide` | 100 | 1,096 [1,095–1,097] | 3,998 [3,997–4,009] | 725 [723–728] | 772 [771–863] |
| `text-only-bow` | 30 | 834 [834–834] | 1,716 [1,715–1,716] | 395 [394–395] | 547 [544–618] |
| `text-word2-eos-insert` | 40 | 1,338 [1,337–1,339] | 2,028 [2,028–2,029] | 589 [589–593] | 673 [672–742] |
| `text-word3-bow` | 40 | 1,225 [1,225–1,232] | 1,843 [1,784–1,845] | 460 [459–463] | 528 [527–598] |
| `text-word5-skip-bow` | 40 | 1,366 [1,365–1,370] | 1,892 [1,892–1,893] | 744 [744–744] | 801 [799–863] |

### Large models

The [production benchmark](ci/bench/production/README.md) covers 35 models with 1,000–10,000
trees. The table shows the seven models with 10,000 trees, in median [min–max] nanoseconds
per row over 20,000 rows per run. For mixed production models, both engines use precomputed
category hashes in the summary and the detailed table. The
[400 measurements](ci/bench/production/results/2027-01-02-i5-7600-2p5ghz.tsv)
also include C API timings with string inputs for those models.

| Case | Trees | symtree single | C API single | symtree batch | C API batch |
|---|---:|---:|---:|---:|---:|
| `prod-float-d10-10000` | 10000 | 341,159 [340,995–341,282] | 484,229 [483,551–485,206] | 33,281 [33,235–33,333] | 61,263 [61,163–61,320] |
| `prod-float-d4-10000` | 10000 | 79,818 [79,669–80,444] | 92,244 [92,191–92,394] | 14,106 [14,027–14,336] | 9,491 [9,483–9,494] |
| `prod-float-d6-10000` | 10000 | 152,895 [150,347–155,591] | 150,366 [147,005–155,813] | 16,265 [16,053–16,366] | 11,070 [10,922–11,231] |
| `prod-float-d8-10000` | 10000 | 345,060 [344,727–345,361] | 415,354 [414,633–415,616] | 21,629 [21,532–21,669] | 21,559 [21,466–22,087] |
| `prod-mixed-d6-10000` | 10000 | 269,577 [263,768–269,663] | 159,494 [158,034–162,832] | 15,868 [15,849–15,897] | 10,675 [10,649–10,779] |
| `prod-mixed-d8-10000` | 10000 | 433,406 [433,312–434,525] | 382,356 [381,404–383,204] | 18,979 [18,948–19,052] | 21,773 [21,738–21,918] |
| `prod-multiclass-d6-10000` | 10000 | 325,175 [323,993–325,360] | 373,088 [372,458–373,897] | 23,146 [23,069–23,234] | 49,941 [49,816–50,023] |

## Build

```bash
cargo test --workspace
bash ci/local-gates.sh
```

No features are required. The crate is `std`, zero-dependency and has no build script.

## License

MIT OR Apache-2.0.

Not affiliated with Yandex; CatBoost is a trademark of its owners.
