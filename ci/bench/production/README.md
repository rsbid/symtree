# Production-scale benchmark

The golden corpus deliberately keeps small models so `cargo test` stays fast.
Deployed CatBoost models often have thousands of trees, hundreds of features
and larger leaf arrays, where cache behaviour and fallback paths differ from the
small cases. This directory adds a separate production-scale matrix without
putting generated models or extra CI runtime into the repository.

## Matrix

Nine model types are trained at 1,000, 2,000, 3,000, 5,000 and 10,000 trees
(45 models in total):

| type | depth | float features | cat features | loss | classes |
|---|---:|---:|---:|---|---:|
| `float-d4` | 4 | 256 | 0 | Logloss | 2 |
| `float-d6` | 6 | 256 | 0 | Logloss | 2 |
| `float-d8` | 8 | 128 | 0 | Logloss | 2 |
| `float-d10` | 10 | 100 | 0 | Logloss | 2 |
| `mixed-d6` | 6 | 150 | 16 | Logloss | 2 |
| `mixed-d8` | 8 | 150 | 16 | Logloss | 2 |
| `mixed-wide-d6` | 6 | 1,000 | 16 | Logloss | 2 |
| `mixed-wide-d8` | 8 | 1,000 | 16 | Logloss | 2 |
| `multiclass-d6` | 6 | 128 | 0 | MultiClass | 3 |

All models use 2,048 deterministic training rows, `border_count = 128`, a fixed
seed per type and 2% missing float values (`nan_mode = Min`). Mixed models use
cardinalities from 8 to 256, `one_hot_max_size = 4` and
`max_ctr_complexity = 1`. Each case has 2,048 held-out source rows, enough
feature variation to avoid measuring only one hot row repeated.

The wide models have few splits per feature. They guard the single-row path,
which must not read a table for every feature when walking the splits costs
less. The depth-6 and depth-8 wide models exercise the fixed-depth scalar walks.

`gen.py` writes `model.cbm`, `rows.tsv`, `expected.tsv` and `manifest.toml` to
`target/production-corpus` by default. The directory is ignored by Git. Model
files are large (a 10,000-tree depth-10 model is about 80 MiB of leaves), so
they are generated on demand rather than checked in.

## Generate

Use a Python environment with `catboost==1.2.10` and `numpy==2.5.5`:

```bash
python3 ci/bench/production/gen.py \
    --output target/production-corpus \
    --threads 4 --jobs 4
```

The generator skips existing complete cases; pass `--force` to rebuild them.
`--case`, `--type` and `--trees` restrict the run for smoke tests. The manifest
records the CatBoost/Python/NumPy versions, seed, training row count, leaf
budget, model size and model SHA-256.

## Run

`run.sh` builds the symtree benchmark and the native C API adapter, generates
missing cases, runs every case at each batch size and validates the combined
TSV:

```bash
export CATBOOST_INCLUDE=/path/to/capi  # contains c_api.h
export CATBOOST_LIB=/path/to/capi      # contains libcatboostmodel.so
PYTHON=/path/to/venv/bin/python \
PROD_CORPUS=target/production-corpus \
PIN_CPU=2 ./ci/bench/production/run.sh
```

Default settings:

- `ROWS=20000` — the row count of the main invocation; its per-row column is
  the single-row measurement and its `rows` column is the 20,000-row batch.
  The default is smaller than the golden 100,000 because one 10,000-tree
  depth-10 model already needs about 0.5 ms per row; pass `ROWS=100000` and a
  matching batch entry for a selective run on a fast host;
- `REPS=5`, `WARMUP=10` — the same warmup and repetition protocol as the
  golden comparison;
- `BATCH_SIZES=8,32,128,1024,20000` — every entry is a separate invocation
  and appears as its own `rows` value in the TSV; add larger sizes as needed;
- `GEN_THREADS=4`, `GEN_JOBS=1` — generation controls; set `SKIP_GEN=1` to use
  an existing corpus, and `SKIP_VALIDATE=1` to validate the TSV on another
  machine.

The runner measures three participant paths for mixed models and two for float
and multiclass models:

- `symtree` — `symtree-bench` with `Features` prepared before timing;
- `catboost-cpp` — the native C API with string category values;
- `catboost-cpp-hashed` — the native C API with
  `GetStringCatFeatureHash` computed before timing and
  `CalcModelPredictionWithHashedCatFeatures` inside the timed loop.

`catboost-cpp-hashed` mirrors symtree's prepared `Features` input and is the
fair category-hashing comparison. It is not run for float-only or multiclass
cases. Python-CatBoost and the Rust FFI wrappers are intentionally left to the
small golden comparison: this matrix is about model size, depth, feature count
and batch size, not binding overhead.

Because `Features` is prepared before timing, this matrix does not measure the
cost of hashing category strings or the saving from `CatHash` reuse. The
dedicated [category hash benchmark](../cat-hash/README.md) measures that
separately, for row building and end-to-end scoring.

## Results and validation

The output TSV keeps the 24-column schema from `symtree-bench --format tsv`.
Because a case appears once per batch size, `(case, impl, rows)` is the unique
key. `validate.py` checks exact coverage, manifest shape, every repetition
statistic, speedup and checksum against `expected.tsv` with the same warmup
protocol as the golden validator; the C++ adapters get the same three-decimal
rounding allowance as the golden validator.

```bash
python3 ci/bench/production/validate.py \
    --tsv comparison.tsv \
    --corpus target/production-corpus \
    --rows 20000 --reps 5 --warmup 10 \
    --batch-sizes 8,32,128,1024,20000
```

Use the `ROWS` row when comparing single-row latency and the corresponding
`rows` row for batch latency. `ns_per_tree` can be derived as
`median_ns / trees`; model memory is recorded in the manifest as
`model_bytes`, and the benchmark host's observable `perf` counters are not part
of the TSV protocol (the golden comparison does not depend on them).

Keep published production runs under `results/` as a TSV plus a TOML metadata
file, like the golden runs. The generated corpus itself stays out of Git.

## Current results

[Raw TSV](results/2027-01-02-i5-7600-2p5ghz-2.tsv) · [Run metadata](results/2027-01-02-i5-7600-2p5ghz-2.toml)

The 0.8.0 working tree was measured on all 45 models and five batch sizes on
one logical i5-7600 CPU at 2.5 GHz with turbo disabled. All 550 measurements
validated against `expected.tsv`.

See the [current 10,000-tree comparison](../../../README.md#large-models) in the
project README. The TSV contains every model and batch size.

## Published baseline run

The published baseline production run is
[`results/2026-12-29-i5-7600-2p5ghz.tsv`](results/2026-12-29-i5-7600-2p5ghz.tsv)
with [`results/2026-12-29-i5-7600-2p5ghz.toml`](results/2026-12-29-i5-7600-2p5ghz.toml):
all 35 models, 20,000 rows per repetition, five repetitions and batch sizes
8, 32, 128, 1,024 and 20,000 on one logical i5-7600 CPU at 2.5 GHz with turbo
disabled. All 2,041 frequency samples were near 2.5 GHz and all 400
measurements validated against `expected.tsv`.

This baseline records a clear large-model gap before the optimization work:
every production model exceeds at least one stack-kernel limit (32/64 float
slots, 256 predicates or 12 CTR slots), so symtree fell back to the generic
path. On single rows the C API was 2.1–4.8× faster than symtree; on
20,000-row batches it was 1.4–7.7× faster. Symtree's own reusable batch path
still improved 5.7–31.9× over its single-row path, and scalar predictions
remained allocation-free; the gap was the tree kernel, not allocation.
Pre-hashing categories for the C API changed its mixed-model single-row median
by less than 1%: hashing was not the source of the gap.

At 10,000 trees, median ns per row:

| case | symtree single | C++ single | symtree batch | C++ batch |
|---|---:|---:|---:|---:|
| `prod-float-d4-10000` | 236,781 | 92,095 | 35,940 | 9,543 |
| `prod-float-d6-10000` | 541,668 | 141,576 | 43,501 | 10,858 |
| `prod-float-d8-10000` | 920,545 | 429,803 | 62,211 | 21,296 |
| `prod-float-d10-10000` | 1,008,216 | 484,888 | 84,780 | 61,283 |
| `prod-mixed-d6-10000` | 765,565 | 158,233 | 47,173 | 10,967 |
| `prod-mixed-d8-10000` | 1,033,646 | 388,985 | 71,494 | 22,762 |
| `prod-multiclass-d6-10000` | 999,667 | 375,728 | 69,789 | 49,924 |

The mixed C API `catboost-cpp-hashed` single-row medians were 157,103 and
391,584 ns for the two 10,000-tree models, within noise of the regular C API.
The complete 35-model single-row and batch tables, all batch sizes and every
repetition sample are in the committed TSV. Hardware `perf` counters were
unavailable on the host (`kernel.perf_event_paranoid = 2` and no `perf`
binary); model sizes and hashes are in the generated manifests and summarized
in the run metadata.

## Optimization checks

The A/B results for the large-model optimization are in
[`../optimization-results.md`](../optimization-results.md). The exact
per-output parity check is reproducible without Python-CatBoost once the corpus
exists:

```bash
bash ci/bench/production/parity.sh --base 0091230
```

It checks that the single-row and reusable-batch APIs return identical bits
for every output, compares every bit against a baseline revision built in a
temporary worktree, and checks each raw output against `expected.tsv` within
the parity tolerance.
