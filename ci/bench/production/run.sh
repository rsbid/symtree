#!/usr/bin/env bash
# Generate and run the production-scale benchmark matrix.
#
# Required:
#   CATBOOST_INCLUDE  directory containing c_api.h (CatBoost 1.2.10)
#   CATBOOST_LIB      directory containing libcatboostmodel.so (CatBoost 1.2.10)
#
# Optional:
#   PYTHON            interpreter with catboost for generation and stdlib for validation
#                     (default: python3)
#   PROD_CORPUS       generated corpus directory (default: target/production-corpus)
#   ROWS              single-row and largest batch rows (default: 20000)
#   REPS              timed repetitions per mode (default: 5)
#   WARMUP            warmup share of rows in percent (default: 10)
#   BATCH_SIZES       comma- or space-separated batch sizes
#                     (default: 8,32,128,1024,20000)
#   GEN_THREADS       CatBoost training threads per model (default: 4)
#   GEN_JOBS          models generated in parallel (default: 1)
#   SKIP_GEN=1        use an already generated corpus
#   FORCE_GEN=1       regenerate existing cases
#   SKIP_VALIDATE=1   skip the validator (still writes comparison.tsv)
#   PIN_CPU           logical CPU for taskset -c (default: unpinned)
#   CI_BENCH_OUT      output parent directory (default: /tmp/symtree-bench-production)
set -euo pipefail

repo=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$repo"

: "${CATBOOST_INCLUDE:?set CATBOOST_INCLUDE to the directory containing c_api.h}"
: "${CATBOOST_LIB:?set CATBOOST_LIB to the directory containing libcatboostmodel.so}"

PYTHON=${PYTHON:-python3}
PROD_CORPUS=${PROD_CORPUS:-$repo/target/production-corpus}
ROWS=${ROWS:-20000}
REPS=${REPS:-5}
WARMUP=${WARMUP:-10}
BATCH_SIZES=${BATCH_SIZES:-8,32,128,1024,20000}
GEN_THREADS=${GEN_THREADS:-4}
GEN_JOBS=${GEN_JOBS:-1}
out_base=${CI_BENCH_OUT:-/tmp/symtree-bench-production}
OUT="$out_base/run"
marker="$OUT/.symtree-production-run"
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
mkdir -p -- "$OUT"
: > "$marker"

if [[ "${SKIP_GEN:-0}" != 1 ]]; then
    gen_args=(--output "$PROD_CORPUS" --threads "$GEN_THREADS" --jobs "$GEN_JOBS")
    if [[ "${FORCE_GEN:-0}" == 1 ]]; then
        gen_args+=(--force)
    fi
    "$PYTHON" ci/bench/production/gen.py "${gen_args[@]}"
fi

shopt -s nullglob
manifests=("$PROD_CORPUS"/*/manifest.toml)
if (( ${#manifests[@]} == 0 )); then
    echo "no production cases under $PROD_CORPUS" >&2
    exit 1
fi

echo "== build symtree benchmark"
./ci/bench/build.sh

echo "== build native C API adapter"
g++ -O3 -std=c++17 -I"$CATBOOST_INCLUDE" ci/bench/reference/capi_bench.cpp \
    -L"$CATBOOST_LIB" -lcatboostmodel -o "$OUT/capi_bench"

SYMTREE_BIN="$repo/ci/bench/target/release/symtree-bench"
CAPI="$OUT/capi_bench"
sizes=(${BATCH_SIZES//,/ })

echo "== symtree: ${#manifests[@]} cases x ${#sizes[@]} batch sizes"
: > "$OUT/symtree.tsv"
for size in "${sizes[@]}"; do
    echo "  rows $size"
    "${PIN[@]}" "$SYMTREE_BIN" --corpus "$PROD_CORPUS" \
        --rows "$size" --reps "$REPS" --warmup "$WARMUP" --format tsv \
        > "$OUT/symtree-$size.tsv"
done
head -n 1 "$OUT/symtree-${sizes[0]}.tsv" > "$OUT/symtree.tsv"
for size in "${sizes[@]}"; do
    tail -n +2 "$OUT/symtree-$size.tsv" >> "$OUT/symtree.tsv"
done

echo "== references: ${#manifests[@]} cases x ${#sizes[@]} batch sizes"
: > "$OUT/cpp.tsv"
for manifest in "${manifests[@]}"; do
    directory=$(dirname "$manifest")
    case_name=$(basename "$directory")
    type=$(sed -n 's/^type = //p' "$manifest" | tr -d '"')
    depth=$(sed -n 's/^depth = //p' "$manifest")
    depth=${depth:-"-"}
    model="$directory/model.cbm"
    rows_file="$directory/rows.tsv"
    for size in "${sizes[@]}"; do
        echo "  $case_name rows $size"
        "${PIN[@]}" env LD_LIBRARY_PATH="$CATBOOST_LIB" "$CAPI" \
            --model "$model" --rows-file "$rows_file" --case "$case_name" \
            --depth "$depth" --rows "$size" --reps "$REPS" --warmup "$WARMUP" \
            >> "$OUT/cpp.tsv"
        if [[ "$type" == "mixed" ]]; then
            "${PIN[@]}" env LD_LIBRARY_PATH="$CATBOOST_LIB" "$CAPI" \
                --model "$model" --rows-file "$rows_file" --case "$case_name" \
                --depth "$depth" --rows "$size" --reps "$REPS" --warmup "$WARMUP" \
                --hashed-cats >> "$OUT/cpp.tsv"
        fi
    done
done

head -n 1 "$OUT/symtree.tsv" > "$OUT/comparison.tsv"
{
    tail -n +2 "$OUT/symtree.tsv"
    cat "$OUT/cpp.tsv"
} | LC_ALL=C sort -t $'\t' -k2,2 -k1,1 -k6,6n >> "$OUT/comparison.tsv"

if [[ "${SKIP_VALIDATE:-0}" != 1 ]]; then
    "$PYTHON" ci/bench/production/validate.py --tsv "$OUT/comparison.tsv" \
        --corpus "$PROD_CORPUS" --rows "$ROWS" --reps "$REPS" --warmup "$WARMUP" \
        --batch-sizes "$BATCH_SIZES"
fi

echo "comparison: $OUT/comparison.tsv"
