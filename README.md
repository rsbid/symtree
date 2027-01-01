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
on the same `.cbm` models and rows. This run measures **symtree 0.7.0** on all 33
corpus cases, including `MultiLogloss` and `cat-combo-ctr-depth10` (50 trees up to depth 10,
six categorical features and four-feature CTR projections). Every participant scores raw outputs;
probability links are outside the measurement. The symtree single-row column uses a reusable
`Model::scorer()` handle and the batch column uses a reusable `Model::batch()` scorer.
See the [raw TSV](ci/bench/results/2026-12-30-i5-7600-2p5ghz-5.tsv),
[run metadata](ci/bench/results/2026-12-30-i5-7600-2p5ghz-5.toml) and
[benchmark commands](ci/bench/README.md).

Each cell shows median [min–max] nanoseconds per row, rounded to the nearest integer.
CatBoost 1.2.10, 100,000 rows per repetition, five repetitions, `thread_count = 1`. Model load
and warmup are excluded. All processes ran on logical CPU 2 of an Intel Core i5-7600 with
the `performance` governor, turbo disabled and a 2.5 GHz frequency cap. All 313 samples were
near 2.5 GHz; the sampling includes idle gaps.

### Single row

| case | trees | symtree | C++ C API | catboost-sys | catboost-rs | catboost-portable | catboost-rust |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cat-combo-ctr` | 50 | 1242 [1224–1247] | 2533 [2532–2534] | 3129 [3128–3133] | 3104 [3103–3174] | 3089 [3082–3156] | 3137 [3135–3145] |
| `cat-combo-ctr-depth10` | 50 | 3218 [3209–3219] | 9023 [9006–9025] | 9271 [9265–9285] | 9467 [9462–9475] | 9356 [9352–9375] | 9204 [9188–9220] |
| `cat-ctr` | 40 | 949 [946–972] | 1855 [1855–1857] | 2326 [2326–2328] | 2337 [2334–2410] | 2330 [2325–2398] | 2470 [2468–2475] |
| `cat-ctr-buckets` | 40 | 966 [965–972] | 2173 [2173–2177] | 2484 [2482–2487] | 2495 [2477–2510] | 2538 [2530–2543] | 2559 [2559–2568] |
| `cat-ctr-mean` | 40 | 884 [884–885] | 1762 [1761–1763] | 2147 [2147–2154] | 2043 [2022–2097] | 2046 [2026–2099] | 2331 [2327–2333] |
| `cat-ctr-prefix` | 1 | 81 [80–81] | 732 [732–733] | 956 [956–957] | 932 [919–943] | 927 [915–939] | 1160 [1160–1166] |
| `cat-mixed` | 40 | 899 [897–925] | 1909 [1908–1909] | 2359 [2358–2361] | 2337 [2306–2420] | 2275 [2274–2343] | 2395 [2394–2399] |
| `cat-onehot` | 30 | 773 [773–777] | 1124 [1124–1124] | 1334 [1334–1335] | 1445 [1433–1452] | 1423 [1411–1431] | 1575 [1574–1576] |
| `cat-only` | 30 | 652 [652–652] | 1530 [1529–1534] | 1938 [1937–1939] | 1911 [1818–1916] | 1840 [1744–1844] | 2155 [2154–2155] |
| `cat-regression` | 40 | 939 [938–940] | 1923 [1922–1924] | 2215 [2213–2215] | 2350 [2340–2353] | 2244 [2240–2271] | 2308 [2307–2310] |
| `float-deep` | 40 | 814 [811–823] | 1130 [1130–1130] | 1357 [1357–1358] | 1348 [1348–1354] | 1352 [1348–1354] | 1521 [1521–1521] |
| `float-nan-max` | 25 | 280 [280–281] | 622 [622–622] | 864 [864–864] | 838 [838–841] | 845 [837–846] | 983 [982–983] |
| `float-nan-min` | 25 | 269 [269–271] | 606 [606–607] | 831 [830–831] | 851 [845–851] | 817 [816–819] | 955 [954–960] |
| `float-regression` | 30 | 417 [416–417] | 813 [813–815] | 1055 [1055–1055] | 1068 [1068–1070] | 1043 [1040–1046] | 1163 [1163–1164] |
| `float-shallow` | 20 | 215 [215–216] | 414 [414–414] | 657 [657–658] | 628 [628–629] | 622 [621–627] | 759 [758–759] |
| `many-trees` | 1000 | 12148 [12145–12156] | 13495 [13488–13500] | 13763 [13754–13772] | 13892 [13862–13899] | 13797 [13774–13810] | 14132 [14126–14148] |
| `multi-logloss` | 5 | 116 [115–116] | 309 [309–310] | 543 [543–543] | — | — | 653 [653–655] |
| `multiclass` | 40 | 568 [568–569] | 784 [784–784] | 1026 [1026–1027] | — | — | 1137 [1137–1138] |
| `multiclass-ovr` | 40 | 528 [527–529] | 827 [827–827] | 947 [947–949] | — | — | 1065 [1065–1069] |
| `named-features` | 30 | 935 [935–935] | 2017 [2017–2024] | 2629 [2628–2635] | — | — | 2682 [2672–2690] |
| `text-bigram-nb` | 70 | 2483 [2481–2486] | 3242 [3240–3247] | 4000 [3999–4004] | — | — | 3684 [3683–3685] |
| `text-bm25` | 50 | 1354 [1352–1356] | 1762 [1761–1766] | 2143 [2142–2144] | — | — | 2221 [2221–2229] |
| `text-bow` | 30 | 1055 [1054–1055] | 1869 [1867–1871] | 2196 [2195–2196] | — | — | 2299 [2298–2305] |
| `text-letter2-bow` | 40 | 1875 [1873–1879] | 2551 [2550–2551] | 2998 [2997–2999] | — | — | 3058 [3056–3059] |
| `text-letter2-eow-skip` | 40 | 1667 [1666–1670] | 2308 [2304–2313] | 2828 [2828–2829] | — | — | 2877 [2876–2877] |
| `text-letter2-nb` | 70 | 3626 [3617–3627] | 5130 [5129–5133] | 5844 [5838–5851] | — | — | 5687 [5672–5700] |
| `text-letter3-eow-bow` | 40 | 1802 [1802–1803] | 2580 [2579–2582] | 2995 [2994–2996] | — | — | 3145 [3143–3159] |
| `text-lower-bow` | 30 | 1381 [1374–1386] | 2514 [2513–2514] | 2920 [2919–2921] | — | — | 3227 [3218–3241] |
| `text-mixed-bow` | 40 | 1085 [1085–1137] | 2132 [2132–2137] | 2773 [2772–2774] | — | — | 2807 [2806–2807] |
| `text-only-bow` | 30 | 825 [825–826] | 1706 [1705–1706] | 2045 [2045–2046] | — | — | 2191 [2184–2198] |
| `text-word2-eos-insert` | 40 | 1392 [1392–1394] | 2040 [2039–2040] | 2568 [2552–2571] | — | — | 2483 [2481–2487] |
| `text-word3-bow` | 40 | 1254 [1253–1259] | 1787 [1786–1787] | 2083 [2080–2088] | — | — | 2300 [2300–2301] |
| `text-word5-skip-bow` | 40 | 1416 [1415–1416] | 1887 [1886–1888] | 2172 [2172–2177] | — | — | 2409 [2408–2409] |

### Batch

| case | trees | symtree | C++ C API | Python | catboost-sys | catboost-rs | catboost-portable | catboost-rust |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cat-combo-ctr` | 50 | 481 [480–485] | 273 [247–303] | 171 [170–174] | 256 [256–351] | 357 [357–412] | 358 [357–413] | 257 [249–358] |
| `cat-combo-ctr-depth10` | 50 | 2046 [2045–2050] | 881 [856–934] | 705 [704–707] | 889 [832–908] | 993 [992–1050] | 994 [993–1051] | 918 [838–948] |
| `cat-ctr` | 40 | 328 [327–331] | 231 [205–262] | 130 [130–133] | 212 [212–309] | 312 [311–367] | 311 [311–366] | 210 [203–312] |
| `cat-ctr-buckets` | 40 | 412 [411–413] | 268 [242–299] | 174 [173–176] | 255 [253–351] | 355 [354–409] | 355 [354–400] | 249 [248–366] |
| `cat-ctr-mean` | 40 | 306 [305–307] | 186 [185–235] | 127 [127–130] | 199 [198–292] | 277 [276–330] | 278 [276–324] | 193 [192–304] |
| `cat-ctr-prefix` | 1 | 94 [93–94] | 88 [87–130] | 16 [15–19] | 158 [108–192] | 136 [136–193] | 139 [138–184] | 106 [104–209] |
| `cat-mixed` | 40 | 334 [333–335] | 234 [208–265] | 137 [136–139] | 218 [217–315] | 316 [316–363] | 317 [316–371] | 217 [209–329] |
| `cat-onehot` | 30 | 164 [163–164] | 199 [173–230] | 98 [98–101] | 178 [178–276] | 281 [280–339] | 281 [281–337] | 175 [174–282] |
| `cat-only` | 30 | 233 [233–233] | 156 [152–201] | 72 [72–74] | 162 [162–251] | 232 [222–267] | 234 [222–280] | 257 [166–278] |
| `cat-regression` | 40 | 380 [380–381] | 198 [198–251] | 140 [140–143] | 213 [213–305] | 287 [287–341] | 289 [288–343] | 204 [204–306] |
| `float-deep` | 40 | 252 [252–253] | 92 [91–102] | 529 [527–539] | 179 [178–204] | 173 [173–174] | 174 [173–174] | 222 [221–229] |
| `float-nan-max` | 25 | 111 [111–111] | 44 [44–54] | 212 [210–216] | 133 [133–159] | 124 [124–124] | 123 [123–125] | 175 [175–183] |
| `float-nan-min` | 25 | 104 [103–104] | 42 [41–52] | 208 [205–209] | 131 [130–157] | 123 [122–123] | 122 [122–122] | 173 [169–173] |
| `float-regression` | 30 | 140 [140–140] | 60 [60–70] | 237 [235–242] | 149 [149–175] | 141 [141–142] | 141 [141–141] | 171 [171–200] |
| `float-shallow` | 20 | 56 [56–57] | 27 [27–37] | 71 [71–76] | 116 [116–140] | 67 [67–98] | 67 [67–106] | 150 [150–168] |
| `many-trees` | 1000 | 1348 [1348–1349] | 1051 [1047–1057] | 1230 [1228–1233] | 1143 [1142–1150] | 1126 [1126–1129] | 1123 [1123–1124] | 1184 [1171–1184] |
| `multi-logloss` | 5 | 29 [29–30] | 22 [22–32] | 58 [54–68] | 111 [110–139] | — | — | 158 [158–165] |
| `multiclass` | 40 | 153 [153–153] | 204 [203–212] | 239 [239–271] | 291 [290–313] | — | — | 332 [332–339] |
| `multiclass-ovr` | 40 | 430 [429–430] | 194 [192–235] | 155 [155–188] | 293 [290–319] | — | — | 306 [302–324] |
| `named-features` | 30 | 496 [496–498] | 694 [690–771] | 476 [476–477] | 784 [780–903] | — | — | 753 [752–883] |
| `text-bigram-nb` | 70 | 943 [943–947] | 1557 [1546–1602] | 1360 [1360–1361] | 1638 [1629–1740] | — | — | 1611 [1607–1732] |
| `text-bm25` | 50 | 481 [481–482] | 649 [647–711] | 506 [506–507] | 734 [734–837] | — | — | 722 [720–845] |
| `text-bow` | 30 | 560 [560–560] | 616 [614–677] | 480 [480–481] | 702 [700–805] | — | — | 686 [684–784] |
| `text-letter2-bow` | 40 | 1102 [1101–1102] | 1266 [1262–1329] | 1072 [1072–1082] | 1348 [1343–1451] | — | — | 1385 [1329–1445] |
| `text-letter2-eow-skip` | 40 | 950 [949–951] | 1023 [1021–1087] | 845 [845–846] | 1120 [1109–1204] | — | — | 1095 [1087–1216] |
| `text-letter2-nb` | 70 | 2121 [2121–2124] | 3190 [3181–3254] | 2906 [2905–2907] | 3270 [3259–3369] | — | — | 3257 [3242–3369] |
| `text-letter3-eow-bow` | 40 | 1060 [1057–1065] | 1190 [1188–1267] | 1009 [1009–1011] | 1277 [1275–1381] | — | — | 1273 [1258–1360] |
| `text-lower-bow` | 30 | 770 [770–771] | 1579 [1578–1642] | 1133 [1132–1135] | 1660 [1653–1774] | — | — | 1800 [1791–1914] |
| `text-mixed-bow` | 40 | 530 [530–530] | 722 [719–800] | 505 [505–507] | 823 [822–945] | — | — | 775 [773–909] |
| `text-only-bow` | 30 | 392 [392–393] | 549 [546–602] | 410 [409–414] | 627 [623–726] | — | — | 627 [620–729] |
| `text-word2-eos-insert` | 40 | 582 [581–582] | 671 [670–737] | 541 [540–541] | 759 [757–862] | — | — | 742 [741–842] |
| `text-word3-bow` | 40 | 459 [459–459] | 528 [527–591] | 407 [406–408] | 614 [613–718] | — | — | 597 [597–712] |
| `text-word5-skip-bow` | 40 | 849 [849–849] | 808 [803–864] | 671 [671–672] | 887 [885–989] | — | — | 871 [868–990] |

In this run, symtree's median was lower than the C API's in 33 of 33 single-row cases and
15 of 33 batch cases. Compared with looping over symtree's single-row API in the same run,
its reusable batch scorer was faster on 9 of the 10 `cat-*` cases
(1.57–4.72×), slower on `cat-ctr-prefix` (0.86×), and
9.0× as fast on `many-trees`.

The adapters measure different input APIs. symtree hashes categories before timing; the
native adapters include hashing in their calls. Python builds its `Pool` before timing.
Every participant includes the output checksum reduction in its timed region, warms each
measured mode twice and records every repetition in the raw TSV. Benchmark binaries are
built from a fixed staging path with `--remap-path-prefix=<root>=/symtree`, so a checkout
path cannot shift code alignment or the binary hash between builds. `—` means the wrapper
lacks text support or returns only one output per row. All native participants used the
same CatBoost 1.2.10 shared library.

A separate [production-scale matrix](ci/bench/production/README.md#current-results) covers
35 models with 1,000–10,000 trees, 100–256 float features, 16 categorical features on mixed
models, multiclass output and batch sizes from 8 to 20,000 rows. The
[current production TSV](ci/bench/production/results/2026-12-30-i5-7600-2p5ghz-3.tsv) records all 400 measurements.
Symtree had lower median latency than the C API in 23 of 35 single-row cases
and 12 of 35 cases at a batch size of 20,000. The C API uses pre-hashed categories
for this comparison on mixed models. The production report includes the baseline and
reproduction steps.

A separate [category hash benchmark](ci/bench/cat-hash/README.md) measures row building and
end-to-end scoring on the categorical corpus with precomputed `CatHash` values. At 128 categories,
128-byte values and 100% shared categories, reusing hashes made row building 2.7× faster; for
short values and end-to-end scoring the hash is small next to `Features` allocation and tree
inference. Its command, matrix and preparation cost are recorded next to the
[raw TSV](ci/bench/cat-hash/results/2026-12-30-i9-12900h.tsv).

### Large models

At 10,000 trees, each cell shows median [min–max] ns per row. Batch results use 20,000 rows.

| case | symtree single | C API single | symtree batch | C API batch |
|---|---:|---:|---:|---:|
| `prod-float-d10-10000` | 339,138 [339,000–339,194] | 483,874 [483,653–483,889] | 37,831 [37,806–37,883] | 61,147 [61,123–61,275] |
| `prod-float-d4-10000` | 79,867 [79,773–80,185] | 91,402 [91,353–91,524] | 13,330 [13,316–13,339] | 9,585 [9,581–9,586] |
| `prod-float-d6-10000` | 159,328 [158,303–162,353] | 151,801 [149,569–152,383] | 15,358 [15,352–15,397] | 10,976 [10,966–11,216] |
| `prod-float-d8-10000` | 332,857 [332,672–332,898] | 420,270 [419,207–420,520] | 20,021 [19,953–20,157] | 21,690 [21,675–21,720] |
| `prod-mixed-d6-10000` | 294,015 [291,937–294,421] | 160,971 [159,679–161,709] | 15,444 [15,441–15,450] | 10,797 [10,755–10,821] |
| `prod-mixed-d8-10000` | 451,891 [451,778–452,102] | 383,784 [383,056–384,104] | 18,735 [18,723–18,791] | 22,653 [22,577–22,690] |
| `prod-multiclass-d6-10000` | 323,008 [322,913–323,246] | 373,597 [373,296–374,018] | 25,580 [25,522–25,617] | 49,911 [49,770–50,103] |

## Build

```bash
cargo test --workspace
bash ci/local-gates.sh
```

No features are required. The crate is `std`, zero-dependency and has no build script.

## License

MIT OR Apache-2.0.

Not affiliated with Yandex; CatBoost is a trademark of its owners.
