# symtree benchmark

A standalone workspace that measures the core crate on the checked-in corpus.
It is not a member of the product graph: the core never depends on the
benchmark, and `cargo test --workspace` from the repository root never builds
it.

The harness has no dependency other than `symtree`. Timings use
`std::time::Instant`, allocation counts come from a global allocator wrapper,
and the statistics are a median plus a nearest-rank p99 over repeated runs.

## Run

```bash
./ci/bench/run.sh
```

or directly:

```bash
cargo run --release --manifest-path ci/bench/Cargo.toml -- \
    --rows 100000 --reps 5
```

Options:

| Option | Meaning |
|---|---|
| `--corpus DIR` | corpus directory, default `corpus/v1` relative to this workspace |
| `--rows N` | rows in one timed run, default `100000`; the source rows are cycled |
| `--reps N` | timed runs per mode, default `5` |
| `--warmup PERCENT` | warmup share of the batch, default `10` |
| `--case NAME` | run only this case; repeatable |
| `--format table\|tsv` | human table (default) or the comparison format |

Float, categorical and text cases are benchmarked. A float-only model is
scored through `Model::predict(&[f64])`; a model with categorical or text
features is scored through `Model::predict_features(&Features)`, with the
category hash and text values prepared before the timed region.

## What is measured

- **model load**: `Model::from_path` in milliseconds, separate from prediction;
- **per-row**: a loop of `Model::predict` or `Model::predict_features` over the
  whole batch;
- **batch**: one `Model::predict_many` or `Model::predict_many_features` over
  the whole batch;
- **allocation**: allocation events and requested bytes for one single-row call
  and for one batch call;
- **p99**: computed over the repeated runs, not over individual calls, so the
  timer overhead does not dominate;
- **checksum**: the sum of all predictions, printed so the work cannot be
  optimized away.

`speedup = per_row / batch`; a value near 1.0 is expected because the batch
call reuses the same kernel per row and allocates only the result vector.

## Comparing with CatBoost and FFI

Every implementation emits the same TSV header (`--format tsv`), so results can
be concatenated:

```bash
cargo run --release --manifest-path ci/bench/Cargo.toml -- \
    --format tsv > symtree.tsv
```

### Native CatBoost C API

`reference/capi_bench.cpp` calls `ModelCalcerCreate`, `LoadFullModelFromFile`
and `CalcModelPredictionFlat` directly. This is the native path that every Rust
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

Float rows go through a plain numpy array. Categorical and text rows are packed
into a `Pool` before the timed region, which excludes `Pool` construction from
the Python number; `symtree`'s text tokenization is inside `predict_features`.
The text comparison therefore favours Python, not `symtree`.

### Fair comparison

- one model file and one row file per case;
- the same batch size, warmup and repetition count;
- `thread_count=1` for CatBoost, matching the single-threaded symtree kernel;
- model load is reported separately and excluded from prediction latency;
- Python import, process start and model download are outside the timed region;
- `symtree` hashes a category when `Features::cat` is built, before timing; the
  C++ adapter passes category strings and CatBoost hashes them inside the timed
  call. The C++ category per-row number is therefore an upper bound;
- Python `Pool` is built before the timed region and pre-hashes categories and
  pre-tokenizes text; its text batch number is a prepared-input lower bound;
- versions and hardware are recorded with the published numbers.

An implementation that cannot be built on the machine is reported as `-` with
the reason; the native C API number remains the reference floor.

## Committed results

`ci/bench/results/` holds the raw runs that back the README table. A run is a
pair of files:

- `<date>-<cpu>.tsv` — every participant's output concatenated with the shared
  header, sorted by case and then by participant. `impl` tells them apart;
  `nan` means the column is not measured on that path and `-` that it does not
  apply.
- `<date>-<cpu>.toml` — the commit, corpus, row count, repetitions, hardware,
  toolchain versions, participants and the checksum ratios used to confirm that
  every implementation scored the same rows.

Results are artifacts, not gates: the gates check predictions against the
golden corpus, while latency depends on the machine and is never a contract.
Re-run all three participants and concat in this order:

```bash
./ci/bench/run.sh --rows 100000 --reps 5 --format tsv > symtree.tsv
# compile and run reference/capi_bench.cpp per case, then reference/catboost_bench.py,
# as shown above, appending each output to cpp.tsv and python.tsv
{ head -n1 symtree.tsv; tail -n+2 symtree.tsv; cat cpp.tsv python.tsv; } \
    > results/<date>-<cpu>.tsv
```

`symtree-bench` prints the header; the C++ and Python adapters print data rows
only, so the header is written once at the top.

