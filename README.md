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

Small mixed models keep the stack feature kernel. Mixed models without text whose feature kernel
does not fit its stack scratch use the quantized single-row kernel at any tree count; a wider plan
grows a heap scratch once and reuses it. For single-row scoring in a service, keep one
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
on the same `.cbm` models and rows. This run measures the **0.5.1** working tree on all 32
corpus cases, including `MultiLogloss` and `cat-combo-ctr-depth10` (50 trees up to depth 10,
six categorical features and four-feature CTR projections). Every participant scores raw outputs;
probability links are outside the measurement. The symtree single-row column uses a reusable
`Model::scorer()` handle and the batch column uses a reusable `Model::batch()` scorer.
See the [raw TSV](ci/bench/results/2026-12-30-i5-7600-2p5ghz-3.tsv),
[run metadata](ci/bench/results/2026-12-30-i5-7600-2p5ghz-3.toml) and
[benchmark commands](ci/bench/README.md).

Each cell shows median [min–max] nanoseconds per row, rounded to the nearest integer.
CatBoost 1.2.10, 100,000 rows per repetition, five repetitions, `thread_count = 1`. Model load
and warmup are excluded. All processes ran on logical CPU 2 of an Intel Core i5-7600 with
the `performance` governor, turbo disabled and a 2.5 GHz frequency cap. All 309 samples were
near 2.5 GHz; the sampling includes idle gaps.

### Single row

| case | trees | symtree | C++ C API | catboost-sys | catboost-rs | catboost-portable | catboost-rust |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cat-combo-ctr` | 50 | 1204 [1204–1204] | 2519 [2517–2524] | 3132 [3131–3138] | 3088 [3084–3156] | 3080 [3078–3151] | 3129 [3128–3129] |
| `cat-combo-ctr-depth10` | 50 | 3374 [3367–3381] | 8991 [8989–9011] | 9263 [9260–9277] | 9416 [9405–9420] | 9477 [9462–9481] | 9244 [9236–9248] |
| `cat-ctr` | 40 | 920 [920–920] | 1865 [1865–1871] | 2328 [2328–2329] | 2325 [2324–2390] | 2325 [2322–2381] | 2420 [2419–2423] |
| `cat-ctr-buckets` | 40 | 1015 [967–1017] | 2168 [2165–2170] | 2612 [2610–2614] | 2475 [2464–2504] | 2452 [2444–2461] | 2551 [2549–2581] |
| `cat-ctr-mean` | 40 | 894 [891–896] | 1763 [1763–1767] | 2147 [2147–2147] | 2055 [2035–2114] | 2046 [2025–2102] | 2216 [2216–2217] |
| `cat-mixed` | 40 | 896 [896–896] | 1910 [1910–1911] | 2401 [2400–2408] | 2451 [2447–2589] | 2316 [2306–2397] | 2389 [2389–2389] |
| `cat-onehot` | 30 | 791 [783–792] | 1125 [1124–1125] | 1334 [1334–1334] | 1454 [1452–1466] | 1429 [1429–1434] | 1569 [1568–1572] |
| `cat-only` | 30 | 654 [654–654] | 1533 [1532–1535] | 1911 [1911–1917] | 1845 [1752–1873] | 1864 [1770–1866] | 2146 [2146–2147] |
| `cat-regression` | 40 | 984 [984–985] | 1926 [1926–1932] | 2233 [2230–2234] | 2236 [2220–2261] | 2212 [2209–2250] | 2309 [2308–2317] |
| `float-deep` | 40 | 812 [811–816] | 1128 [1127–1128] | 1364 [1363–1374] | 1358 [1358–1366] | 1385 [1381–1393] | 1497 [1497–1499] |
| `float-nan-max` | 25 | 280 [280–281] | 627 [627–627] | 858 [858–858] | 849 [848–853] | 829 [829–833] | 973 [973–974] |
| `float-nan-min` | 25 | 272 [271–272] | 610 [610–611] | 828 [828–831] | 832 [831–833] | 807 [807–811] | 960 [959–962] |
| `float-regression` | 30 | 417 [416–417] | 834 [833–834] | 1055 [1054–1055] | 1035 [1034–1037] | 1036 [1035–1038] | 1163 [1162–1167] |
| `float-shallow` | 20 | 215 [214–215] | 415 [415–415] | 637 [637–637] | 631 [627–631] | 619 [618–621] | 757 [757–757] |
| `many-trees` | 1000 | 11965 [11960–11967] | 13578 [13567–13587] | 13879 [13874–13889] | 13851 [13840–13852] | 13819 [13791–13820] | 14082 [14079–14094] |
| `multi-logloss` | 5 | 121 [119–122] | 316 [316–316] | 542 [542–542] | — | — | 664 [664–664] |
| `multiclass` | 40 | 575 [575–575] | 783 [782–783] | 1024 [1024–1026] | — | — | 1149 [1147–1152] |
| `multiclass-ovr` | 40 | 526 [526–527] | 824 [824–825] | 957 [956–959] | — | — | 1066 [1066–1067] |
| `named-features` | 30 | 944 [942–996] | 2012 [2012–2013] | 2570 [2569–2576] | — | — | 2581 [2580–2584] |
| `text-bigram-nb` | 70 | 2466 [2463–2467] | 3304 [3301–3309] | 4035 [4032–4036] | — | — | 3739 [3724–3741] |
| `text-bm25` | 50 | 1313 [1312–1328] | 1758 [1758–1759] | 2191 [2190–2191] | — | — | 2377 [2375–2386] |
| `text-bow` | 30 | 1022 [1021–1023] | 1870 [1868–1877] | 2218 [2217–2264] | — | — | 2307 [2306–2308] |
| `text-letter2-bow` | 40 | 1887 [1884–1894] | 2550 [2549–2556] | 2998 [2991–2999] | — | — | 3105 [3104–3113] |
| `text-letter2-eow-skip` | 40 | 1667 [1666–1682] | 2313 [2312–2314] | 2783 [2782–2786] | — | — | 2895 [2893–2900] |
| `text-letter2-nb` | 70 | 3648 [3643–3656] | 5126 [5124–5134] | 5816 [5815–5821] | — | — | 5586 [5583–5591] |
| `text-letter3-eow-bow` | 40 | 1803 [1800–1820] | 2576 [2576–2577] | 3043 [3042–3049] | — | — | 3032 [3031–3035] |
| `text-lower-bow` | 30 | 1366 [1364–1379] | 2515 [2514–2521] | 3027 [3026–3028] | — | — | 3060 [3060–3067] |
| `text-mixed-bow` | 40 | 1073 [1073–1074] | 2138 [2136–2140] | 2778 [2777–2779] | — | — | 2671 [2671–2673] |
| `text-only-bow` | 30 | 804 [803–804] | 1782 [1781–1786] | 2048 [2048–2050] | — | — | 2211 [2211–2211] |
| `text-word2-eos-insert` | 40 | 1377 [1375–1387] | 2034 [2033–2041] | 2401 [2400–2401] | — | — | 2503 [2502–2509] |
| `text-word3-bow` | 40 | 1261 [1255–1261] | 1783 [1782–1784] | 2079 [2078–2079] | — | — | 2318 [2306–2321] |
| `text-word5-skip-bow` | 40 | 1395 [1394–1395] | 1889 [1888–1889] | 2255 [2243–2258] | — | — | 2464 [2463–2471] |

### Batch

| case | trees | symtree | C++ C API | Python | catboost-sys | catboost-rs | catboost-portable | catboost-rust |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cat-combo-ctr` | 50 | 450 [449–454] | 273 [248–304] | 170 [170–173] | 257 [256–353] | 358 [356–414] | 357 [357–413] | 258 [250–369] |
| `cat-combo-ctr-depth10` | 50 | 1831 [1830–1842] | 881 [854–935] | 706 [705–707] | 890 [833–909] | 992 [991–1050] | 995 [994–1050] | 906 [836–948] |
| `cat-ctr` | 40 | 312 [311–316] | 231 [206–262] | 130 [130–133] | 212 [211–308] | 311 [309–367] | 312 [312–367] | 211 [204–323] |
| `cat-ctr-buckets` | 40 | 384 [384–386] | 266 [240–299] | 173 [173–176] | 256 [254–350] | 358 [354–411] | 355 [355–410] | 248 [248–366] |
| `cat-ctr-mean` | 40 | 282 [282–283] | 186 [186–235] | 127 [127–130] | 203 [197–289] | 277 [276–330] | 276 [275–330] | 194 [193–294] |
| `cat-mixed` | 40 | 314 [313–314] | 234 [208–265] | 136 [136–139] | 218 [217–315] | 317 [316–373] | 317 [317–373] | 217 [209–319] |
| `cat-onehot` | 30 | 159 [158–159] | 198 [173–230] | 98 [98–101] | 179 [177–275] | 287 [281–337] | 288 [281–337] | 174 [173–284] |
| `cat-only` | 30 | 221 [221–222] | 152 [151–203] | 72 [72–75] | 162 [162–252] | 238 [225–279] | 235 [224–280] | 256 [166–277] |
| `cat-regression` | 40 | 353 [353–354] | 202 [198–248] | 140 [140–143] | 214 [213–304] | 288 [287–343] | 288 [288–334] | 206 [205–306] |
| `float-deep` | 40 | 252 [251–252] | 93 [92–102] | 530 [527–541] | 179 [179–205] | 165 [164–166] | 173 [172–173] | 222 [219–223] |
| `float-nan-max` | 25 | 112 [112–112] | 44 [44–54] | 212 [210–217] | 132 [132–157] | 115 [115–116] | 114 [114–116] | 175 [172–176] |
| `float-nan-min` | 25 | 103 [103–104] | 42 [41–52] | 207 [204–214] | 130 [130–156] | 122 [122–122] | 122 [122–123] | 153 [153–179] |
| `float-regression` | 30 | 140 [140–140] | 60 [60–70] | 236 [233–241] | 149 [148–174] | 140 [140–141] | 140 [140–141] | 182 [182–199] |
| `float-shallow` | 20 | 56 [56–56] | 27 [27–37] | 72 [71–79] | 116 [116–140] | 68 [68–107] | 67 [67–107] | 150 [150–167] |
| `many-trees` | 1000 | 1346 [1346–1347] | 1047 [1045–1057] | 1233 [1228–1234] | 1136 [1135–1152] | 1131 [1130–1132] | 1138 [1138–1140] | 1180 [1167–1180] |
| `multi-logloss` | 5 | 29 [29–30] | 22 [22–32] | 57 [54–66] | 111 [111–139] | — | — | 138 [138–155] |
| `multiclass` | 40 | 153 [153–154] | 202 [202–212] | 245 [239–271] | 293 [292–313] | — | — | 320 [320–328] |
| `multiclass-ovr` | 40 | 380 [379–380] | 199 [193–236] | 156 [155–186] | 294 [291–314] | — | — | 338 [324–346] |
| `named-features` | 30 | 494 [494–495] | 690 [689–767] | 477 [476–478] | 783 [780–905] | — | — | 751 [748–878] |
| `text-bigram-nb` | 70 | 959 [959–962] | 1556 [1544–1603] | 1359 [1358–1359] | 1626 [1623–1734] | — | — | 1613 [1604–1711] |
| `text-bm25` | 50 | 488 [488–488] | 649 [648–713] | 511 [510–512] | 734 [733–841] | — | — | 723 [718–846] |
| `text-bow` | 30 | 498 [498–498] | 616 [615–678] | 480 [480–481] | 700 [699–809] | — | — | 686 [683–805] |
| `text-letter2-bow` | 40 | 1095 [1094–1099] | 1261 [1256–1323] | 1070 [1068–1070] | 1349 [1347–1460] | — | — | 1364 [1331–1436] |
| `text-letter2-eow-skip` | 40 | 959 [958–960] | 1021 [1019–1086] | 846 [846–848] | 1109 [1106–1213] | — | — | 1100 [1092–1220] |
| `text-letter2-nb` | 70 | 2125 [2123–2129] | 3179 [3162–3239] | 2913 [2911–2916] | 3280 [3265–3369] | — | — | 3256 [3241–3367] |
| `text-letter3-eow-bow` | 40 | 1055 [1054–1057] | 1188 [1187–1254] | 1009 [1008–1010] | 1277 [1276–1382] | — | — | 1283 [1258–1362] |
| `text-lower-bow` | 30 | 762 [762–763] | 1579 [1577–1641] | 1133 [1133–1134] | 1671 [1654–1768] | — | — | 1651 [1641–1765] |
| `text-mixed-bow` | 40 | 509 [509–509] | 723 [721–802] | 507 [506–512] | 829 [823–942] | — | — | 778 [773–901] |
| `text-only-bow` | 30 | 398 [397–401] | 548 [544–610] | 413 [412–416] | 624 [622–726] | — | — | 622 [619–749] |
| `text-word2-eos-insert` | 40 | 562 [562–564] | 671 [669–735] | 541 [541–543] | 761 [759–864] | — | — | 745 [740–846] |
| `text-word3-bow` | 40 | 444 [444–444] | 528 [527–592] | 405 [405–407] | 612 [610–707] | — | — | 600 [599–725] |
| `text-word5-skip-bow` | 40 | 840 [840–841] | 803 [803–865] | 674 [673–674] | 888 [888–992] | — | — | 874 [870–988] |

In this run, symtree's median was lower than the C API's in 32 of 32 single-row cases and
15 of 32 batch cases. Compared with looping over symtree's single-row API in the same run,
its reusable batch scorer was 1.84–4.98× as fast on the nine `cat-*`
cases and 8.9× as fast on `many-trees`.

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
