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
on the same `.cbm` models and rows. This run measures **symtree 0.7.0** on all 32
corpus cases, including `MultiLogloss` and `cat-combo-ctr-depth10` (50 trees up to depth 10,
six categorical features and four-feature CTR projections). Every participant scores raw outputs;
probability links are outside the measurement. The symtree single-row column uses a reusable
`Model::scorer()` handle and the batch column uses a reusable `Model::batch()` scorer.
See the [raw TSV](ci/bench/results/2026-12-30-i5-7600-2p5ghz-4.tsv),
[run metadata](ci/bench/results/2026-12-30-i5-7600-2p5ghz-4.toml) and
[benchmark commands](ci/bench/README.md).

Each cell shows median [min–max] nanoseconds per row, rounded to the nearest integer.
CatBoost 1.2.10, 100,000 rows per repetition, five repetitions, `thread_count = 1`. Model load
and warmup are excluded. All processes ran on logical CPU 2 of an Intel Core i5-7600 with
the `performance` governor, turbo disabled and a 2.5 GHz frequency cap. All 308 samples were
near 2.5 GHz; the sampling includes idle gaps.

### Single row

| case | trees | symtree | C++ C API | catboost-sys | catboost-rs | catboost-portable | catboost-rust |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cat-combo-ctr` | 50 | 1043 [1043–1043] | 2521 [2521–2522] | 3115 [3115–3121] | 3087 [3080–3152] | 3105 [3101–3171] | 3121 [3118–3129] |
| `cat-combo-ctr-depth10` | 50 | 3184 [3169–3188] | 9055 [9041–9068] | 9210 [9201–9222] | 9479 [9474–9486] | 9346 [9340–9377] | 9269 [9268–9287] |
| `cat-ctr` | 40 | 774 [774–776] | 1868 [1868–1869] | 2328 [2326–2331] | 2347 [2347–2407] | 2327 [2319–2389] | 2422 [2421–2424] |
| `cat-ctr-buckets` | 40 | 847 [847–847] | 2167 [2167–2169] | 2477 [2476–2478] | 2430 [2424–2434] | 2423 [2413–2428] | 2544 [2541–2553] |
| `cat-ctr-mean` | 40 | 735 [735–736] | 1768 [1768–1769] | 2159 [2158–2162] | 2090 [2072–2146] | 2044 [2022–2110] | 2221 [2220–2222] |
| `cat-mixed` | 40 | 773 [772–773] | 1916 [1916–1917] | 2355 [2354–2355] | 2368 [2368–2504] | 2355 [2352–2485] | 2364 [2364–2365] |
| `cat-onehot` | 30 | 764 [762–805] | 1137 [1137–1141] | 1320 [1320–1321] | 1428 [1428–1430] | 1627 [1618–1628] | 1574 [1573–1575] |
| `cat-only` | 30 | 492 [492–492] | 1535 [1534–1536] | 1912 [1912–1913] | 1861 [1774–1870] | 1841 [1781–1846] | 2137 [2136–2140] |
| `cat-regression` | 40 | 798 [798–799] | 1921 [1920–1922] | 2228 [2227–2230] | 2200 [2186–2243] | 2206 [2178–2243] | 2379 [2377–2380] |
| `float-deep` | 40 | 799 [799–800] | 1133 [1132–1134] | 1356 [1356–1357] | 1350 [1349–1356] | 1344 [1344–1352] | 1485 [1484–1485] |
| `float-nan-max` | 25 | 294 [294–295] | 622 [622–624] | 867 [867–868] | 831 [830–836] | 857 [854–857] | 973 [973–973] |
| `float-nan-min` | 25 | 287 [286–287] | 601 [601–602] | 833 [833–833] | 812 [812–816] | 819 [818–823] | 952 [952–953] |
| `float-regression` | 30 | 416 [416–416] | 809 [809–809] | 1056 [1056–1058] | 1047 [1046–1049] | 1034 [1030–1036] | 1165 [1165–1166] |
| `float-shallow` | 20 | 180 [180–181] | 413 [413–413] | 641 [641–641] | 632 [631–635] | 622 [621–622] | 770 [769–770] |
| `many-trees` | 1000 | 11941 [11937–11943] | 13577 [13572–13581] | 13798 [13792–13808] | 13832 [13821–13844] | 14026 [14014–14038] | 13930 [13926–13946] |
| `multi-logloss` | 5 | 116 [115–117] | 316 [316–316] | 540 [540–540] | — | — | 661 [661–661] |
| `multiclass` | 40 | 591 [590–591] | 778 [777–778] | 1022 [1022–1022] | — | — | 1135 [1135–1137] |
| `multiclass-ovr` | 40 | 538 [536–539] | 823 [823–823] | 960 [960–961] | — | — | 1091 [1090–1096] |
| `named-features` | 30 | 928 [927–929] | 2050 [2050–2054] | 2612 [2610–2612] | — | — | 2593 [2592–2601] |
| `text-bigram-nb` | 70 | 2365 [2362–2373] | 3237 [3236–3242] | 3990 [3980–3991] | — | — | 3779 [3777–3785] |
| `text-bm25` | 50 | 1359 [1359–1360] | 1762 [1761–1765] | 2201 [2198–2201] | — | — | 2227 [2227–2230] |
| `text-bow` | 30 | 1014 [1013–1015] | 1865 [1865–1866] | 2181 [2179–2187] | — | — | 2289 [2288–2293] |
| `text-letter2-bow` | 40 | 1908 [1905–1909] | 2551 [2551–2552] | 3033 [3029–3034] | — | — | 3195 [3193–3199] |
| `text-letter2-eow-skip` | 40 | 1673 [1661–1674] | 2308 [2306–2315] | 2796 [2792–2802] | — | — | 2940 [2937–2940] |
| `text-letter2-nb` | 70 | 3531 [3530–3534] | 5127 [5125–5135] | 5779 [5778–5795] | — | — | 5718 [5716–5725] |
| `text-letter3-eow-bow` | 40 | 1809 [1809–1810] | 2589 [2583–2644] | 2994 [2993–2994] | — | — | 3146 [3146–3151] |
| `text-lower-bow` | 30 | 1422 [1418–1430] | 2515 [2515–2516] | 2954 [2953–2954] | — | — | 3061 [3060–3072] |
| `text-mixed-bow` | 40 | 1051 [1051–1052] | 2140 [2135–2148] | 2729 [2729–2737] | — | — | 2678 [2676–2679] |
| `text-only-bow` | 30 | 852 [852–852] | 1705 [1704–1706] | 2098 [2097–2101] | — | — | 2210 [2210–2211] |
| `text-word2-eos-insert` | 40 | 1365 [1359–1368] | 2034 [2033–2035] | 2391 [2390–2398] | — | — | 2466 [2465–2466] |
| `text-word3-bow` | 40 | 1257 [1255–1284] | 1781 [1780–1781] | 2120 [2119–2123] | — | — | 2292 [2288–2294] |
| `text-word5-skip-bow` | 40 | 1371 [1370–1372] | 1884 [1883–1889] | 2182 [2182–2183] | — | — | 2404 [2404–2406] |

### Batch

| case | trees | symtree | C++ C API | Python | catboost-sys | catboost-rs | catboost-portable | catboost-rust |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cat-combo-ctr` | 50 | 470 [469–474] | 274 [247–304] | 172 [171–174] | 257 [256–352] | 358 [357–404] | 358 [357–414] | 258 [250–358] |
| `cat-combo-ctr-depth10` | 50 | 1943 [1939–1946] | 882 [855–935] | 706 [705–708] | 889 [834–906] | 997 [996–1053] | 997 [992–1074] | 915 [837–946] |
| `cat-ctr` | 40 | 326 [323–330] | 229 [203–262] | 130 [130–133] | 211 [210–307] | 312 [311–359] | 311 [310–356] | 211 [204–312] |
| `cat-ctr-buckets` | 40 | 434 [434–435] | 266 [241–297] | 175 [173–176] | 256 [255–351] | 355 [354–410] | 355 [354–410] | 249 [248–356] |
| `cat-ctr-mean` | 40 | 302 [302–303] | 186 [185–236] | 127 [127–130] | 199 [198–293] | 276 [276–332] | 278 [276–331] | 192 [192–293] |
| `cat-mixed` | 40 | 333 [332–333] | 233 [208–265] | 136 [136–139] | 218 [218–315] | 318 [317–373] | 318 [317–372] | 217 [209–319] |
| `cat-onehot` | 30 | 164 [163–164] | 200 [174–234] | 98 [98–101] | 179 [177–275] | 286 [280–326] | 288 [281–336] | 174 [174–293] |
| `cat-only` | 30 | 227 [227–228] | 153 [152–202] | 73 [72–74] | 163 [163–253] | 234 [223–278] | 233 [223–278] | 228 [166–272] |
| `cat-regression` | 40 | 374 [372–374] | 199 [198–248] | 140 [140–143] | 212 [212–303] | 288 [287–344] | 289 [287–343] | 208 [204–306] |
| `float-deep` | 40 | 258 [258–258] | 97 [96–105] | 527 [526–539] | 179 [179–204] | 173 [173–174] | 164 [163–164] | 222 [218–223] |
| `float-nan-max` | 25 | 113 [113–113] | 44 [44–54] | 212 [211–217] | 132 [131–156] | 124 [124–127] | 123 [123–124] | 175 [175–182] |
| `float-nan-min` | 25 | 106 [106–107] | 41 [41–52] | 209 [205–210] | 131 [130–157] | 113 [113–114] | 122 [122–123] | 173 [170–174] |
| `float-regression` | 30 | 141 [141–141] | 60 [60–70] | 237 [236–242] | 149 [148–175] | 141 [140–141] | 142 [141–142] | 191 [191–198] |
| `float-shallow` | 20 | 57 [56–58] | 27 [26–37] | 73 [71–81] | 116 [116–140] | 68 [68–107] | 67 [67–107] | 159 [157–159] |
| `many-trees` | 1000 | 1369 [1369–1370] | 1048 [1045–1057] | 1233 [1233–1236] | 1119 [1116–1142] | 1124 [1124–1124] | 1129 [1128–1131] | 1189 [1176–1190] |
| `multi-logloss` | 5 | 28 [28–29] | 22 [22–32] | 59 [56–67] | 111 [111–139] | — | — | 150 [149–164] |
| `multiclass` | 40 | 137 [137–138] | 203 [203–213] | 245 [239–272] | 291 [290–314] | — | — | 321 [321–349] |
| `multiclass-ovr` | 40 | 381 [380–381] | 195 [194–237] | 156 [155–187] | 293 [290–322] | — | — | 336 [323–337] |
| `named-features` | 30 | 503 [502–503] | 690 [686–763] | 476 [476–477] | 783 [780–904] | — | — | 752 [748–878] |
| `text-bigram-nb` | 70 | 963 [963–964] | 1557 [1543–1606] | 1360 [1358–1364] | 1625 [1624–1736] | — | — | 1613 [1608–1717] |
| `text-bm25` | 50 | 475 [474–475] | 651 [649–712] | 508 [507–509] | 734 [734–845] | — | — | 720 [717–845] |
| `text-bow` | 30 | 534 [534–535] | 617 [616–678] | 484 [483–484] | 700 [698–802] | — | — | 685 [683–804] |
| `text-letter2-bow` | 40 | 1097 [1095–1099] | 1260 [1255–1324] | 1071 [1070–1077] | 1352 [1349–1455] | — | — | 1356 [1331–1445] |
| `text-letter2-eow-skip` | 40 | 942 [942–942] | 1022 [1020–1086] | 842 [840–842] | 1112 [1109–1218] | — | — | 1095 [1091–1220] |
| `text-letter2-nb` | 70 | 2089 [2088–2090] | 3178 [3162–3237] | 2911 [2905–2912] | 3272 [3257–3370] | — | — | 3265 [3253–3378] |
| `text-letter3-eow-bow` | 40 | 1058 [1057–1062] | 1191 [1187–1253] | 1008 [1008–1010] | 1281 [1272–1380] | — | — | 1272 [1257–1370] |
| `text-lower-bow` | 30 | 761 [760–762] | 1580 [1574–1644] | 1137 [1134–1143] | 1656 [1648–1762] | — | — | 1651 [1640–1755] |
| `text-mixed-bow` | 40 | 521 [521–522] | 721 [717–802] | 504 [503–506] | 830 [823–945] | — | — | 775 [770–912] |
| `text-only-bow` | 30 | 387 [387–388] | 547 [544–611] | 406 [406–410] | 624 [621–714] | — | — | 628 [622–742] |
| `text-word2-eos-insert` | 40 | 607 [607–608] | 670 [669–733] | 545 [544–548] | 756 [756–859] | — | — | 741 [740–864] |
| `text-word3-bow` | 40 | 457 [457–458] | 527 [525–594] | 407 [406–408] | 613 [611–718] | — | — | 600 [596–722] |
| `text-word5-skip-bow` | 40 | 841 [841–842] | 805 [799–863] | 669 [668–669] | 890 [888–995] | — | — | 868 [866–968] |

In this run, symtree's median was lower than the C API's in 32 of 32 single-row cases and
15 of 32 batch cases. Compared with looping over symtree's single-row API in the same run,
its reusable batch scorer was 1.64–4.67× as fast on the nine `cat-*`
cases and 8.7× as fast on `many-trees`.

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
