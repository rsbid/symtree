#!/usr/bin/env bash
# Build and run every benchmark participant, then validate the combined TSV.
#
# Required:
#   CATBOOST_INCLUDE  directory containing c_api.h (CatBoost 1.2.10)
#   CATBOOST_LIB      directory containing libcatboostmodel.so (CatBoost 1.2.10)
#
# Optional:
#   PYTHON            Python interpreter with catboost==1.2.10 and numpy (default: python3)
#   ROWS              rows per timed run (default: 100000)
#   REPS              timed repetitions per mode (default: 5)
#   WARMUP            warmup share of rows in percent (default: 10)
#   PIN_CPU           logical CPU for taskset -c (default: unpinned)
#   CI_BENCH_OUT      output parent directory (default: /tmp/symtree-bench-comparison)
#   LIBCLANG_PATH, CPATH  inherited by the FFI build (see reference/ffi/README.md)
#
# The script leaves the raw per-participant files and the sorted comparison.tsv
# in CI_BENCH_OUT/run, and fails if validate.py rejects the result.
set -euo pipefail

repo=$(cd "$(dirname "$0")/../.." && pwd)
cd "$repo"

: "${CATBOOST_INCLUDE:?set CATBOOST_INCLUDE to the directory containing c_api.h}"
: "${CATBOOST_LIB:?set CATBOOST_LIB to the directory containing libcatboostmodel.so}"

PYTHON=${PYTHON:-python3}
ROWS=${ROWS:-100000}
REPS=${REPS:-5}
WARMUP=${WARMUP:-10}
out_base=${CI_BENCH_OUT:-/tmp/symtree-bench-comparison}
OUT="$out_base/run"
marker="$OUT/.symtree-bench-run"
PIN=()
if [[ -n "${PIN_CPU:-}" ]]; then
    PIN=(taskset -c "$PIN_CPU")
fi

mkdir -p -- "$out_base"
if [[ -L "$OUT" || -L "$marker" ]]; then
    echo "refusing to use symlinked run directory: $OUT" >&2
    exit 1
fi
if [[ -e "$OUT" && ! -f "$marker" ]]; then
    echo "refusing to remove $OUT: not created by this script" >&2
    exit 1
fi
rm -rf -- "$OUT"
mkdir -p -- "$OUT/corpus"
: > "$marker"

echo "== build symtree benchmark"
./ci/bench/build.sh

echo "== build native C API adapter"
g++ -O3 -std=c++17 -I"$CATBOOST_INCLUDE" ci/bench/reference/capi_bench.cpp \
    -L"$CATBOOST_LIB" -lcatboostmodel -o "$OUT/capi_bench"

echo "== build FFI adapters"
LIBRARY_PATH="$CATBOOST_LIB" CATBOOST_VERSION=1.2.10 \
    ./ci/bench/reference/ffi/build.sh

SYMTREE_BIN="$repo/ci/bench/target/release/symtree-bench"
FFI_DIR="$repo/ci/bench/reference/ffi/target/release"
CAPI="$OUT/capi_bench"

for manifest in "$repo"/corpus/v{1,2}/*/manifest.toml; do
    ln -s "$(dirname "$manifest")" "$OUT/corpus/$(basename "$(dirname "$manifest")")"
done

echo "== symtree"
"${PIN[@]}" "$SYMTREE_BIN" --corpus "$OUT/corpus" \
    --rows "$ROWS" --reps "$REPS" --warmup "$WARMUP" --format tsv > "$OUT/symtree.tsv"

: > "$OUT/cpp.tsv"
: > "$OUT/python.tsv"
: > "$OUT/ffi.tsv"

for manifest in "$repo"/corpus/v{1,2}/*/manifest.toml; do
    directory=$(dirname "$manifest")
    case_name=$(basename "$directory")
    depth=$(sed -n 's/^depth = //p' "$manifest")
    depth=${depth:-"-"}
    dimension=$(sed -n 's/^dimension = //p' "$manifest")
    dimension=${dimension:-1}
    text_features=$(sed -n 's/^text_features = //p' "$manifest")
    text_features=${text_features:-0}
    model="$directory/model.cbm"
    rows_file="$directory/rows.tsv"
    echo "  $case_name"

    "${PIN[@]}" env LD_LIBRARY_PATH="$CATBOOST_LIB" "$CAPI" \
        --model "$model" --rows-file "$rows_file" --case "$case_name" \
        --depth "$depth" --rows "$ROWS" --reps "$REPS" --warmup "$WARMUP" \
        >> "$OUT/cpp.tsv"

    "${PIN[@]}" "$PYTHON" ci/bench/reference/catboost_bench.py \
        --model "$model" --rows-file "$rows_file" --case "$case_name" \
        --depth "$depth" --rows "$ROWS" --reps "$REPS" --warmup "$WARMUP" \
        >> "$OUT/python.tsv"

    for impl in catboost-sys catboost-rust; do
        "${PIN[@]}" env LD_LIBRARY_PATH="$CATBOOST_LIB:$FFI_DIR" \
            "$FFI_DIR/$impl-bench" \
            --model "$model" --rows-file "$rows_file" --case "$case_name" \
            --depth "$depth" --rows "$ROWS" --reps "$REPS" --warmup "$WARMUP" \
            >> "$OUT/ffi.tsv"
    done
    if (( dimension == 1 && text_features == 0 )); then
        for impl in catboost-rs catboost-portable; do
            "${PIN[@]}" env LD_LIBRARY_PATH="$CATBOOST_LIB:$FFI_DIR" \
                "$FFI_DIR/$impl-bench" \
                --model "$model" --rows-file "$rows_file" --case "$case_name" \
                --depth "$depth" --rows "$ROWS" --reps "$REPS" --warmup "$WARMUP" \
                >> "$OUT/ffi.tsv"
        done
    fi
done

head -n 1 "$OUT/symtree.tsv" > "$OUT/comparison.tsv"
{
    tail -n +2 "$OUT/symtree.tsv"
    cat "$OUT/cpp.tsv" "$OUT/python.tsv" "$OUT/ffi.tsv"
} | LC_ALL=C sort -t $'\t' -k2,2 -k1,1 >> "$OUT/comparison.tsv"

"$PYTHON" ci/bench/validate.py --tsv "$OUT/comparison.tsv" \
    --corpus "$repo" --rows "$ROWS" --reps "$REPS" --warmup "$WARMUP"

echo "comparison: $OUT/comparison.tsv"
