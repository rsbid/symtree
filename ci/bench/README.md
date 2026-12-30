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

Float, categorical and text cases are benchmarked. A one-value float model is
scored through `Model::predict(&[f64])`; a model with categorical or text
features goes through `Model::predict_features(&Features)`, with the category
hash and text values prepared before the timed region. A multiclass model uses
`Model::predict_vector` or `Model::predict_vector_features`, and every class is
summed into the checksum.

The per-row mode uses the single-call methods. The batch mode uses the reusable
`Model::batch()` scorer and its caller-buffer methods. The split plan is built
before timing, and every call writes into the same caller-owned vector. The
allocation columns measure one single-row call and one batch after timing.

An empty line in `rows.tsv` is a row whose only field is an empty string, not a
line to skip: `text-only-bow` contains one, and dropping it in only one harness
silently changes the row cycle and the checksum.

## What is measured

- **model load**: `Model::from_path` in milliseconds, separate from prediction;
- **per-row**: a loop of `Model::predict` / `Model::predict_features` over the
  whole batch, or the vector equivalent for a multiclass model;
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

## Production-scale matrix

The checked-in corpus tops out at 1,000 trees and mostly uses models under 100
trees. [`production/`](production/) adds a separate, on-demand matrix of 35
models from 1,000 to 10,000 trees across float depths 4, 6, 8 and 10, mixed
float/category/CTR depths 6 and 8, and multiclass depth 6, with 100–256 float
features and 16 categorical features on mixed cases. It also measures batches
of 8, 32, 128, 1,024 and 20,000 rows by default and compares the C API with pre-hashed
categories against symtree's prepared `Features`. Generated models stay under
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

The run behind the current README is `2026-12-30-i5-7600-2p5ghz.*`: one pinned
logical CPU, `performance` governor with a 2.5 GHz cap and turbo disabled, a 30-second
warmup and 278 frequency samples, seven participants across 31 cases. It uses the uniform
checksum boundary, two-pass warmup and raw-repetition columns emitted by the harness.
Older runs remain in `results/` under their original names.

Results are artifacts, not gates: the gates check predictions against the
golden corpus, while latency depends on the machine and is never a contract.
Run every participant and validate the combined TSV with one command:

```bash
export CATBOOST_INCLUDE=/path/to/capi  # contains c_api.h
export CATBOOST_LIB=/path/to/capi      # contains libcatboostmodel.so
export PYTHON=/path/to/venv/bin/python # catboost==1.2.10, numpy
PIN_CPU=2 ./ci/bench/compare.sh
```

`compare.sh` builds the Rust benchmark, the C++ adapter and the four FFI
adapters (the FFI build also reads `LIBCLANG_PATH` and `CPATH` as described in
`reference/ffi/README.md`), runs all 31 cases from `corpus/v1` and `corpus/v2` with the same
`--rows`, `--reps` and `--warmup`, writes `comparison.tsv` under
`CI_BENCH_OUT/run` (default `/tmp/symtree-bench-comparison/run`), and runs
`ci/bench/validate.py` to check coverage, shapes, repetition statistics and
every checksum against `expected.tsv`. The `.toml` next to a committed TSV
records the pinned CPU, governor and frequency samples. Compare absolute times
across runs only under comparable frequency settings.

