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
on the same `.cbm` models and rows. This run measures the **0.5.0** working tree with large-model
quantization and batch optimizations on all 31
corpus cases, including `MultiLogloss`. Every participant scores raw outputs; probability links
are outside the measurement. The symtree batch column uses a reusable `Model::batch()` scorer.
See the [raw TSV](ci/bench/results/2026-12-30-i5-7600-2p5ghz.tsv),
[run metadata](ci/bench/results/2026-12-30-i5-7600-2p5ghz.toml) and
[benchmark commands](ci/bench/README.md).

Each cell shows median [min–max] nanoseconds per row, rounded to the nearest integer.
CatBoost 1.2.10, 100,000 rows per repetition, five repetitions, `thread_count = 1`. Model load
and warmup are excluded. All processes ran on logical CPU 2 of an Intel Core i5-7600 with
the `performance` governor, turbo disabled and a 2.5 GHz frequency cap. All 278 samples were
near 2.5 GHz; the sampling includes idle gaps.

### Single row

| case | trees | symtree | C++ C API | catboost-sys | catboost-rs | catboost-portable | catboost-rust |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cat-combo-ctr` | 50 | 1321 [1321–1321] | 2523 [2522–2530] | 3012 [3010–3014] | 3081 [3073–3165] | 3065 [3059–3147] | 3138 [3136–3139] |
| `cat-ctr` | 40 | 1019 [1017–1025] | 1864 [1864–1866] | 2634 [2632–2635] | 2431 [2363–2435] | 2410 [2344–2412] | 2421 [2420–2422] |
| `cat-ctr-buckets` | 40 | 1064 [1064–1065] | 2169 [2167–2171] | 2480 [2480–2481] | 2474 [2450–2483] | 2434 [2427–2435] | 2554 [2553–2557] |
| `cat-ctr-mean` | 40 | 973 [973–974] | 1760 [1759–1763] | 2163 [2162–2163] | 2127 [2065–2133] | 2103 [2034–2115] | 2228 [2227–2234] |
| `cat-mixed` | 40 | 997 [996–997] | 1908 [1908–1909] | 2393 [2392–2393] | 2305 [2299–2425] | 2320 [2307–2437] | 2389 [2389–2394] |
| `cat-onehot` | 30 | 790 [789–790] | 1124 [1124–1125] | 1322 [1322–1324] | 1442 [1440–1449] | 1415 [1415–1421] | 1631 [1631–1636] |
| `cat-only` | 30 | 662 [661–662] | 1531 [1531–1535] | 1916 [1916–1917] | 1782 [1780–1872] | 1763 [1752–1835] | 2136 [2135–2136] |
| `cat-regression` | 40 | 1040 [1040–1041] | 1942 [1942–1943] | 2237 [2235–2237] | 2211 [2200–2263] | 2251 [2248–2289] | 2298 [2297–2306] |
| `float-deep` | 40 | 811 [810–811] | 1122 [1122–1124] | 1361 [1361–1361] | 1354 [1353–1362] | 1341 [1341–1347] | 1487 [1486–1487] |
| `float-nan-max` | 25 | 276 [276–276] | 623 [623–623] | 848 [848–848] | 832 [832–835] | 833 [832–835] | 974 [973–974] |
| `float-nan-min` | 25 | 268 [268–268] | 601 [600–601] | 837 [837–839] | 829 [828–832] | 811 [808–814] | 960 [960–963] |
| `float-regression` | 30 | 414 [414–414] | 808 [808–809] | 1044 [1044–1044] | 1044 [1043–1047] | 1035 [1032–1036] | 1180 [1179–1180] |
| `float-shallow` | 20 | 179 [179–179] | 417 [417–417] | 641 [641–641] | 624 [624–625] | 619 [618–622] | 769 [768–769] |
| `many-trees` | 1000 | 11819 [11816–11825] | 13439 [13425–13443] | 13730 [13715–13741] | 13957 [13950–13965] | 13817 [13805–13833] | 13836 [13830–13848] |
| `multi-logloss` | 5 | 114 [113–114] | 320 [320–321] | 558 [558–558] | — | — | 649 [649–650] |
| `multiclass` | 40 | 597 [596–598] | 788 [788–790] | 1028 [1028–1028] | — | — | 1135 [1135–1135] |
| `multiclass-ovr` | 40 | 538 [538–538] | 829 [829–830] | 947 [947–947] | — | — | 1065 [1064–1067] |
| `named-features` | 30 | 952 [951–952] | 2019 [2018–2020] | 2573 [2573–2574] | — | — | 2590 [2589–2598] |
| `text-bigram-nb` | 70 | 2409 [2408–2413] | 3284 [3283–3296] | 4005 [3998–4008] | — | — | 3792 [3789–3796] |
| `text-bm25` | 50 | 1366 [1359–1366] | 1771 [1771–1771] | 2202 [2201–2207] | — | — | 2274 [2271–2279] |
| `text-bow` | 30 | 1004 [1003–1009] | 1873 [1872–1874] | 2209 [2208–2210] | — | — | 2669 [2657–2686] |
| `text-letter2-bow` | 40 | 1914 [1913–1914] | 2579 [2578–2635] | 3042 [3041–3052] | — | — | 3115 [3103–3128] |
| `text-letter2-eow-skip` | 40 | 1667 [1665–1668] | 2304 [2303–2306] | 2809 [2809–2814] | — | — | 2937 [2935–2940] |
| `text-letter2-nb` | 70 | 3579 [3577–3582] | 5186 [5185–5192] | 5882 [5875–5888] | — | — | 6128 [6101–6129] |
| `text-letter3-eow-bow` | 40 | 1826 [1821–1827] | 2590 [2588–2593] | 3244 [3243–3250] | — | — | 3034 [3034–3035] |
| `text-lower-bow` | 30 | 1399 [1398–1403] | 2517 [2515–2523] | 2945 [2945–2946] | — | — | 3009 [3008–3019] |
| `text-mixed-bow` | 40 | 1089 [1088–1098] | 2174 [2173–2174] | 2749 [2745–2752] | — | — | 2672 [2670–2689] |
| `text-only-bow` | 30 | 869 [869–870] | 1720 [1718–1720] | 2056 [2055–2059] | — | — | 2311 [2310–2318] |
| `text-word2-eos-insert` | 40 | 1386 [1381–1389] | 2091 [2088–2095] | 2452 [2452–2453] | — | — | 2649 [2647–2652] |
| `text-word3-bow` | 40 | 1293 [1282–1301] | 1795 [1794–1799] | 2112 [2112–2119] | — | — | 2248 [2248–2249] |
| `text-word5-skip-bow` | 40 | 1381 [1381–1381] | 1891 [1890–1892] | 2215 [2215–2216] | — | — | 2489 [2457–2497] |

### Batch

| case | trees | symtree | C++ C API | Python | catboost-sys | catboost-rs | catboost-portable | catboost-rust |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cat-combo-ctr` | 50 | 462 [462–467] | 273 [247–304] | 170 [170–173] | 257 [256–355] | 358 [357–416] | 358 [357–412] | 258 [250–361] |
| `cat-ctr` | 40 | 323 [323–327] | 229 [203–259] | 131 [130–133] | 214 [211–312] | 311 [311–368] | 311 [311–365] | 212 [204–323] |
| `cat-ctr-buckets` | 40 | 406 [404–407] | 267 [241–298] | 173 [173–178] | 256 [255–353] | 354 [354–400] | 355 [354–410] | 249 [248–370] |
| `cat-ctr-mean` | 40 | 304 [304–305] | 186 [185–243] | 127 [127–130] | 196 [195–287] | 277 [276–333] | 276 [276–331] | 193 [193–303] |
| `cat-mixed` | 40 | 329 [329–329] | 233 [208–266] | 136 [136–139] | 224 [219–320] | 317 [317–364] | 318 [317–372] | 217 [210–319] |
| `cat-onehot` | 30 | 164 [163–164] | 199 [176–230] | 98 [98–101] | 178 [178–274] | 281 [281–337] | 281 [281–337] | 174 [173–283] |
| `cat-only` | 30 | 225 [224–225] | 154 [153–202] | 72 [72–75] | 163 [162–253] | 234 [224–280] | 235 [224–279] | 228 [166–266] |
| `cat-regression` | 40 | 370 [370–370] | 199 [198–248] | 140 [140–142] | 210 [210–303] | 288 [287–346] | 288 [286–342] | 205 [204–317] |
| `float-deep` | 40 | 252 [251–252] | 92 [92–102] | 528 [525–538] | 179 [178–204] | 173 [173–174] | 163 [163–165] | 222 [222–229] |
| `float-nan-max` | 25 | 112 [112–112] | 44 [44–54] | 213 [210–216] | 121 [121–157] | 124 [124–124] | 123 [123–123] | 176 [176–182] |
| `float-nan-min` | 25 | 104 [104–104] | 42 [42–52] | 208 [207–211] | 131 [131–156] | 123 [122–123] | 122 [122–122] | 174 [170–174] |
| `float-regression` | 30 | 140 [140–140] | 60 [60–70] | 236 [234–242] | 151 [150–175] | 141 [141–141] | 131 [131–131] | 184 [183–187] |
| `float-shallow` | 20 | 56 [56–56] | 27 [27–36] | 73 [71–76] | 115 [114–138] | 67 [67–107] | 67 [66–105] | 159 [154–159] |
| `many-trees` | 1000 | 1341 [1341–1342] | 1054 [1052–1064] | 1234 [1231–1236] | 1119 [1118–1135] | 1124 [1123–1127] | 1127 [1124–1127] | 1176 [1164–1178] |
| `multi-logloss` | 5 | 30 [30–30] | 22 [22–32] | 56 [54–68] | 112 [112–135] | — | — | 159 [158–168] |
| `multiclass` | 40 | 138 [138–139] | 203 [203–213] | 240 [239–261] | 291 [290–327] | — | — | 343 [339–343] |
| `multiclass-ovr` | 40 | 445 [444–445] | 193 [192–235] | 156 [155–187] | 293 [291–312] | — | — | 316 [301–326] |
| `named-features` | 30 | 487 [486–487] | 690 [685–764] | 477 [476–478] | 782 [778–902] | — | — | 752 [750–888] |
| `text-bigram-nb` | 70 | 947 [947–948] | 1559 [1545–1607] | 1370 [1369–1372] | 1625 [1624–1734] | — | — | 1610 [1605–1734] |
| `text-bm25` | 50 | 484 [483–484] | 648 [646–716] | 508 [507–509] | 755 [754–869] | — | — | 720 [718–824] |
| `text-bow` | 30 | 526 [526–528] | 617 [615–678] | 479 [479–480] | 707 [702–804] | — | — | 685 [683–796] |
| `text-letter2-bow` | 40 | 1096 [1095–1097] | 1265 [1253–1323] | 1070 [1069–1072] | 1367 [1366–1451] | — | — | 1391 [1330–1460] |
| `text-letter2-eow-skip` | 40 | 946 [946–947] | 1023 [1021–1085] | 843 [842–844] | 1112 [1110–1218] | — | — | 1091 [1090–1199] |
| `text-letter2-nb` | 70 | 2091 [2090–2098] | 3211 [3204–3273] | 2915 [2914–2916] | 3268 [3257–3370] | — | — | 3265 [3250–3377] |
| `text-letter3-eow-bow` | 40 | 1040 [1039–1040] | 1190 [1189–1251] | 1018 [1017–1021] | 1275 [1274–1386] | — | — | 1276 [1260–1365] |
| `text-lower-bow` | 30 | 782 [782–783] | 1579 [1574–1643] | 1133 [1131–1134] | 1666 [1650–1764] | — | — | 1648 [1637–1783] |
| `text-mixed-bow` | 40 | 524 [524–524] | 721 [717–800] | 508 [508–509] | 824 [822–945] | — | — | 780 [777–903] |
| `text-only-bow` | 30 | 388 [388–389] | 550 [547–613] | 411 [410–414] | 628 [625–727] | — | — | 622 [618–746] |
| `text-word2-eos-insert` | 40 | 577 [574–578] | 672 [671–736] | 540 [539–541] | 760 [758–861] | — | — | 742 [741–871] |
| `text-word3-bow` | 40 | 453 [453–454] | 530 [529–585] | 406 [406–407] | 614 [612–718] | — | — | 604 [595–703] |
| `text-word5-skip-bow` | 40 | 841 [841–842] | 805 [803–865] | 673 [672–674] | 887 [887–993] | — | — | 871 [869–991] |

In this run, symtree's median was lower than the C API's in 31 of 31 single-row cases and
15 of 31 batch cases. Compared with looping over symtree's single-row API in the same run,
its reusable batch scorer was 2.62–4.81× as fast on the eight `cat-*`
cases and 8.8× as fast on `many-trees`.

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
[current production TSV](ci/bench/production/results/2026-12-30-i5-7600-2p5ghz.tsv) records all 400 measurements.
Symtree had lower median latency than the C API in 24 of 35 single-row cases
and 12 of 35 cases at a batch size of 20,000. The C API uses pre-hashed categories
for this comparison on mixed models. The production report includes the baseline and
reproduction steps.

### Large models

At 10,000 trees, each cell shows median [min–max] ns per row. Batch results use 20,000 rows.

| case | symtree single | C API single | symtree batch | C API batch |
|---|---:|---:|---:|---:|
| `prod-float-d10-10000` | 340,958 [340,912–341,527] | 483,664 [483,569–483,696] | 32,873 [32,855–32,893] | 61,083 [61,079–61,318] |
| `prod-float-d4-10000` | 79,872 [79,784–79,908] | 91,392 [91,295–91,443] | 13,338 [13,322–13,352] | 9,504 [9,501–9,509] |
| `prod-float-d6-10000` | 160,124 [159,925–161,861] | 143,676 [141,875–144,394] | 15,499 [15,463–15,527] | 10,871 [10,761–10,894] |
| `prod-float-d8-10000` | 331,398 [331,251–331,501] | 418,588 [418,028–418,717] | 20,231 [20,188–20,374] | 21,577 [21,564–21,660] |
| `prod-mixed-d6-10000` | 260,523 [259,768–261,275] | 158,511 [158,178–160,264] | 15,298 [15,281–15,305] | 10,797 [10,780–10,814] |
| `prod-mixed-d8-10000` | 436,134 [435,893–436,403] | 383,903 [383,091–384,064] | 18,533 [18,520–18,573] | 22,613 [22,586–22,681] |
| `prod-multiclass-d6-10000` | 305,582 [305,249–305,780] | 373,685 [372,658–373,973] | 22,951 [22,921–22,969] | 49,882 [49,756–50,071] |

## Build

```bash
cargo test --workspace
bash ci/local-gates.sh
```

No features are required. The crate is `std`, zero-dependency and has no build script.

## License

MIT OR Apache-2.0.

Not affiliated with Yandex; CatBoost is a trademark of its owners.
