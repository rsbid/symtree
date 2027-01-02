# symtree benchmark

A standalone workspace that measures the core crate on the checked-in corpus.
It is not a member of the product graph: the core never depends on the
benchmark, and `cargo test --workspace` from the repository root never builds
it.

The harness has no dependency other than `symtree`. Timings use
`std::time::Instant`, allocation counts come from a global allocator wrapper,
and the statistics are a median, a nearest-rank p99, the min/max range and the
full list of repetitions. With fewer than 100 repetitions p99 is the maximum,
so the committed raw samples are the record for spread and tail analysis.

## Run

```bash
./ci/bench/run.sh
```

or directly:

```bash
./ci/bench/build.sh
./ci/bench/target/release/symtree-bench --rows 100000 --reps 5
```

Published runs use `ci/bench/build.sh` (and `ci/bench/run.sh` for a direct run).
Both stage the workspace at a fixed per-user temporary root and compile with
`--remap-path-prefix=<root>=/symtree`; the same sources therefore produce a
byte-identical release binary regardless of the checkout path. Without this,
the checkout path changes `.rodata`, crate metadata and section alignment,
which can move hot loops and change measured latency by more than 10%. The
harness resolves its default corpus path at runtime so the checkout path is
not embedded in the release binary.

Options:

| Option | Meaning |
|---|---|
| `--corpus DIR` | corpus directory, default `corpus/v1` from the repository root (or `../../corpus/v1` from this workspace) |
| `--rows N` | rows in one timed run, default `100000`; the source rows are cycled |
| `--reps N` | timed runs per mode, default `5` |
| `--warmup PERCENT` | warmup share of the batch, default `10` |
| `--case NAME` | run only this case; repeatable |
| `--format table\|tsv` | human table (default) or the comparison format |

Float, categorical and text cases are benchmarked. Every case scores through
one reusable `Model::scorer()` handle: a one-value float model uses
`Scorer::predict`, a mixed or text model uses `Scorer::predict_features`, and a
multiclass model uses the vector counterpart, summing every class into the
checksum. Category hashes and text values are prepared before the timed region.

The per-row mode reuses the `Scorer` scratch across the batch. The batch mode
uses the reusable `Model::batch()` scorer and its caller-buffer methods. The
split plan is built before timing, and every call writes into the same
caller-owned vector. The allocation columns measure one single-row call and
one batch after timing and after the warmup has grown the scratch.

An empty line in `rows.tsv` is a row whose only field is an empty string, not a
line to skip: `text-only-bow` contains one, and dropping it in only one harness
silently changes the row cycle and the checksum.

## What is measured

- **model load**: `Model::from_path` in milliseconds, separate from prediction;
- **per-row**: a loop of `Scorer::predict` / `Scorer::predict_features` over
  the whole batch, or the vector equivalent for a multiclass model;
- **batch**: one `Batch::predict_many` / `Batch::predict_many_features` call, or
  the vector equivalent, over the whole batch;
- **allocation**: allocation events and requested bytes for one single-row call
  and for one steady batch call; scalar float and categorical calls allocate
  nothing, as do steady float or categorical `Batch` calls (a text model still
  allocates its tokenizer buffers per row);
- **p99**: computed over the repeated runs, not over individual calls, so the
  timer overhead does not dominate; the TSV also carries every repetition and
  its min/max, and the median with its min/max range is shown in table mode;
- **checksum**: the sum of all predictions, included in the timed region so the
  work cannot be optimized away and every participant pays the same output
  consumption cost.

`speedup = per_row / batch`. A float-only model whose trees fit the compact
float batch kernel (depth up to 8 and at most 255 borders per feature) builds a
byte-binned plan and scores rows in blocks, so its speedup is visibly above
1.0. A categorical or text model batches the row-only work once per row
(binarization, CTR projections and lookups) and scores rows in blocks with the
tree loop outside. A float model outside the compact bounds keeps the per-row
kernel when its leaves stay in cache, so that path's speedup stays near 1.0.

## Comparing with CatBoost and FFI

Every implementation emits the same TSV header (`--format tsv`), so results can
be concatenated:

```bash
./ci/bench/build.sh
./ci/bench/target/release/symtree-bench --format tsv > symtree.tsv
```

### Native CatBoost C API

`reference/capi_bench.cpp` calls `ModelCalcerCreate`, `LoadFullModelFromFile`
and `CalcModelPrediction` directly. This is the native path that every Rust
FFI crate wraps: `catboost-sys` exposes these symbols through bindgen, and
`catboost-rs` / `catboost-rust` / `catboost-portable` add a layer on top.
Measuring the C API gives the latency floor and separates the cost of the trees
from the cost of crossing the FFI boundary. The adapter reads flat rows and
splits them into float, categorical and text arrays using the indices reported
by the model, so the same corpus covers all cases.

```bash
g++ -O3 -std=c++17 -I"$CATBOOST_INCLUDE" ci/bench/reference/capi_bench.cpp \
    -L"$CATBOOST_LIB" -lcatboostmodel -o /tmp/capi_bench
LD_LIBRARY_PATH="$CATBOOST_LIB" /tmp/capi_bench \
    --model corpus/v1/many-trees/model.cbm \
    --rows-file corpus/v1/many-trees/rows.tsv \
    --case many-trees --depth 6 --rows 100000 --reps 5
```

`$CATBOOST_INCLUDE` is the directory with `c_api.h`; `$CATBOOST_LIB` contains
`libcatboostmodel.so`. The C API applier is single-threaded, which is what the
comparison wants.

### Python CatBoost

```bash
python3 ci/bench/reference/catboost_bench.py \
    --model corpus/v1/many-trees/model.cbm \
    --rows-file corpus/v1/many-trees/rows.tsv \
    --case many-trees --depth 6 --rows 100000 --reps 5
```

The Python binding calls the same native applier but adds argument marshalling.
It is measured in batch mode with `thread_count=1`; a per-row Python loop would
measure the interpreter, not the model. Per-row columns are `nan` and
allocation columns are `-` because neither is measured on that path.

Float rows go through a NumPy array. Categorical and text rows are packed into a
`Pool` before the timed region, so the Python number excludes `Pool` construction.

### Rust FFI wrappers

[`reference/ffi/`](reference/ffi/) holds four binaries: `catboost-sys 0.1.6`
(the raw bindgen layer), `catboost-rs 0.1.8`, `catboost-portable 0.1.2` and
`catboost-rust 0.4.0`. Each prints one data row with the same 24 columns, so it
appends to the same TSV. `catboost-rs` and `catboost-portable` have no text
entry point and allocate one value per row, so the driver runs them only on
one-value cases without text. `catboost-sys` and `catboost-rust` score a
multiclass case through the full vector and sum absolute class values into the
checksum. See the adapter README for the native-library build and the
`catboost-portable` archive workaround.

### Fair comparison

- one model file and one row file per case;
- the same batch size, warmup share and repetition count; each measured mode
  gets two warmup passes over the first warmup share of rows, except Python,
  which has no per-row mode;
- `thread_count=1` for CatBoost, matching the single-threaded symtree kernel;
- model load is reported separately and excluded from prediction latency;
- Python import, process start and model download are outside the timed region;
- `symtree` hashes categories when building `Features`, before timing; the
  native adapters include hashing in their calls. `symtree` and the native
  adapters include model text processing;
- Python constructs its `Pool` before timing; the compared numbers measure the
  inference APIs, not parsing or end-to-end ingestion;
- every participant reduces its outputs into the checksum inside the timed
  region, in both measured modes;
- the full TSV schema records every repetition plus min/max and the median for
  each mode; `python-catboost` has `nan` in its per-row columns;
- all processes use `taskset -c 2`; the `.toml` records the governor, turbo
  setting and sampled frequency for that run;
- Rust benchmark binaries are built through `ci/bench/build.sh` (and
  `ci/bench/reference/ffi/build.sh`) from a fixed staging root with
  `--remap-path-prefix=<root>=/symtree`, so checkout paths do not change code
  layout or the binary hash;
- versions and hardware are recorded with the published numbers.

An implementation that cannot be built on the machine is reported as `-` with
the reason; the native C API number remains the reference floor.

## Category hash reuse

The production and golden harnesses prepare `Features` before timing prediction, so they do not
measure category-string hashing. [`cat-hash/`](cat-hash/README.md) is a separate benchmark for
`CatHash` and `Features::cat_hash`: it compares `string-build` with `hashed-build` over 1/8/32/128
categories, 8/32/128-byte values and 0/50/90/100% shared values, and measures
`string-end-to-end` versus `hashed-end-to-end` scoring on the 12 categorical/text corpus models.
Unique values are hashed inside the timed loop in both variants, shared values are pre-hashed for
the hashed variant, and preparation time is measured separately.

```bash
bash ci/bench/build.sh --bin cat_hash
taskset -c 2 ./ci/bench/target/release/cat_hash --rows 8192 --reps 5 --format tsv
```

The committed run and full tables are in [`cat-hash/README.md`](cat-hash/README.md); existing
benchmark results are unchanged.

## Production-scale matrix

The checked-in corpus tops out at 1,000 trees and mostly uses models under 100
trees. [`production/`](production/) adds a separate, on-demand matrix of 45
models from 1,000 to 10,000 trees across float depths 4, 6, 8 and 10, mixed
float/category/CTR depths 6 and 8, wide mixed depths 6 and 8 with 1,000 float
features, and multiclass depth 6, with 100–1,000 float features and 16
categorical features on mixed cases. It also measures batches of 8, 32, 128, 1,024 and 20,000
rows by default and compares the C API with pre-hashed categories against
symtree's prepared `Features`. Generated models stay under
`target/production-corpus`; only a published TSV and its metadata are meant to
be committed. See [`production/README.md`](production/README.md).

## Committed results

`ci/bench/results/` holds the raw runs that back the README table. A run is a
pair of files:

- `<run>.tsv` — every participant's output concatenated with the shared
  header, sorted by case and then by participant. `impl` tells them apart;
  `nan` means the column is not measured on that path and `-` that it does not
  apply. The name carries the date, the CPU and, when needed, the frequency.
- `<run>.toml` — the commit, corpus, row count, repetitions, hardware,
  toolchain versions, participants and the checksum check used to confirm that
  every implementation scored the same rows.

The run behind the current README is `2027-01-02-i5-7600-2p5ghz-2.*`: one pinned
logical CPU, `performance` governor with a 2.5 GHz cap and turbo disabled, a 30-second
warmup and 94 frequency samples, two participants across 34 cases. The production
results in `production/results/2027-01-02-i5-7600-2p5ghz-2.*` cover all 45 models and
550 measurements across five batch sizes; the large-model table in the README uses the
20,000-row measurements. Both runs use the uniform checksum boundary, two-pass warmup
and raw-repetition columns emitted by the harness. Older runs remain in `results/`
under their original names.

Published results are reference measurements. The regression gate uses fresh
baseline and candidate measurements on the same runner. Run every external
participant and validate the combined reference TSV with one command:

```bash
export CATBOOST_INCLUDE=/path/to/capi  # contains c_api.h
export CATBOOST_LIB=/path/to/capi      # contains libcatboostmodel.so
export PYTHON=/path/to/venv/bin/python # catboost==1.2.10, numpy
PIN_CPU=2 ./ci/bench/compare.sh
```

`compare.sh` builds the Rust benchmark, the C++ adapter and the four FFI
adapters (the FFI build also reads `LIBCLANG_PATH` and `CPATH` as described in
`reference/ffi/README.md`), runs all 33 cases from `corpus/v1` and `corpus/v2` with the same
`--rows`, `--reps` and `--warmup`, writes `comparison.tsv` under
`CI_BENCH_OUT/run` (default `/tmp/symtree-bench-comparison/run`), and runs
`ci/bench/validate.py` to check coverage, shapes, repetition statistics and
every checksum against `expected.tsv`. The `.toml` next to a committed TSV
records the pinned CPU, governor and frequency samples. Compare absolute times
across runs only under comparable frequency settings.

## Performance regression gate

The GitHub Actions `performance` job compares the tested tree with the PR base
or the commit before the push (`HEAD^` on manual runs). It builds both with the
same toolchain, pins inference to one logical CPU and runs four A/B pairs,
reversing the order every pair. It covers all checked-in golden cases, including
cases added after the baseline, at 4, 7, 8, 15, 16 and 20,000 rows and five
generated production models at 32 and 2,048 rows. Each measurement uses five
timed repetitions after two warmup passes per mode, and 31 repetitions below
64 rows, where one pass is short. The small sizes stand on both sides of the
cutoffs between the single-row path and the block.

For single-row and batch latency separately, the hosted job fails on a median
slowdown above 15% for any case or 5% for the suite median, when at least three
of the four paired comparisons are slower. An increase in steady allocation
count or bytes fails without a tolerance. A candidate checksum that differs
from the baseline by more than a relative `1e-9` also fails. Raw TSVs and the build identifiers
are uploaded as the `performance-ab` artifact. The hosted runner's relative
results are for regression detection; use the dedicated benchmark host for
numbers meant to be published.

`bash ci/local-gates.sh` runs the performance gate by default. It compares
local edits against `HEAD` (or `HEAD^` with a clean checkout) and saves the TSVs
under `target/performance.*`. Set `PERF_BASE=<rev>` to choose another baseline.
The checked-in cases always run. The same five production controls as in CI
run when they already exist in `target/production-corpus`:

```bash
python3 ci/bench/production/gen.py \
    --case prod-float-d10-1000 --case prod-float-d8-2000 --case prod-mixed-d8-1000 \
    --case prod-mixed-wide-d6-1000 --case prod-mixed-wide-d8-1000
bash ci/local-gates.sh
```

Set `PERF_CORPUS=<dir>` to benchmark every case in another generated corpus.
On a dedicated host, set `PIN_CPU` and use `PERF_CASE_LIMIT=3 PERF_SUITE_LIMIT=3`
for a tighter gate. `PERF_GATE=0` runs only the correctness checks; GitHub
Actions uses this setting for the `gates` job because `performance` runs separately.

On a dedicated host with a fixed CPU frequency, use a tighter threshold and
the full generated corpus:

```bash
base=v0.5.1                  # or the commit before the change
work=$(mktemp -d)
bash ci/bench/regression.sh build "$base" "$work/build"
PIN_CPU=2 bash ci/bench/regression.sh measure "$work/build/baseline" \
    "$work/build/candidate" target/production-corpus "$work/production" 32 2048
python3 ci/bench/regression.py "$work/production" --case-limit 3 --suite-limit 3
```

`build`, `measure` and the Python check can run on separate machines. Copy the
two binaries to the benchmark host and copy the measurement directory back
for analysis. Use `$work/build/golden` as the corpus to check the checked-in
cases (copy `baseline-corpus` alongside it if staging remotely), or add more
batch sizes as arguments to `measure` when needed.

