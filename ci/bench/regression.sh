#!/usr/bin/env bash
# Build comparable binaries or measure an alternating A/B run.
set -euo pipefail

repo=$(cd "$(dirname "$0")/../.." && pwd)

build() {
    local revision=$1 output=$2 baseline baseline_src manifest case_directory
    baseline=$(git -C "$repo" rev-parse --verify "$revision^{commit}")
    mkdir -p -- "$(dirname "$output")"
    mkdir -- "$output"
    output=$(cd "$output" && pwd)
    baseline_src="$output/baseline-source"
    mkdir -- "$baseline_src" "$output/golden"
    (
        trap 'rm -rf -- "$baseline_src"' EXIT
        git -C "$repo" archive "$baseline" | tar -xf - -C "$baseline_src"
        bash "$baseline_src/ci/bench/build.sh"
        cp "$baseline_src/ci/bench/target/release/symtree-bench" "$output/baseline"
        mv "$baseline_src/corpus" "$output/baseline-corpus"
    )
    bash "$repo/ci/bench/build.sh"
    cp "$repo/ci/bench/target/release/symtree-bench" "$output/candidate"
    for manifest in "$output"/baseline-corpus/v{1,2}/*/manifest.toml \
        "$repo"/corpus/v{1,2}/*/manifest.toml; do
        if [[ -f "$manifest" ]]; then
            case_directory=${manifest%/*}
            case_name=${case_directory##*/}
            if [[ ! -e "$output/golden/$case_name" ]]; then
                target=$(realpath --relative-to="$output/golden" -- "$case_directory")
                ln -s -- "$target" "$output/golden/$case_name"
            fi
        fi
    done
    printf 'baseline %s\ncandidate %s (working tree)\n' \
        "$baseline" "$(git -C "$repo" rev-parse HEAD)" > "$output/revisions.txt"
    rustc --version >> "$output/revisions.txt"
    (cd "$output" && sha256sum baseline candidate >> revisions.txt)
}

measure() {
    local baseline=$1 candidate=$2 corpus=$3 output=$4
    shift 4
    local manifest case_name rows reps pair side binary
    local -a pin=() order=()
    if [[ -n "${PIN_CPU:-}" ]]; then
        pin=(taskset -c "$PIN_CPU")
    fi
    if [[ ! -x "$baseline" || ! -x "$candidate" ]]; then
        echo "both benchmark binaries must exist and be executable" >&2
        return 2
    fi
    baseline=$(realpath -- "$baseline")
    candidate=$(realpath -- "$candidate")
    mkdir -p -- "$(dirname "$output")"
    mkdir -- "$output"
    for manifest in "$corpus"/*/manifest.toml; do
        if [[ ! -f "$manifest" ]]; then
            echo "no benchmark cases under $corpus" >&2
            return 2
        fi
        case_name=${manifest%/*}
        printf '%s\n' "${case_name##*/}"
    done > "$output/cases.txt"
    for rows in "$@"; do
        if [[ ! "$rows" =~ ^[1-9][0-9]*$ ]]; then
            echo "invalid row count: $rows" >&2
            return 2
        fi
        mkdir -- "$output/$rows"
    done
    printf '%s\n' "$@" > "$output/rows.txt"
    for rows in "$@"; do
        # A pass over a few rows is short, and one interrupt would decide it.
        reps=5
        if (( rows < 64 )); then
            reps=31
        fi
        printf '%s\n' "$reps" > "$output/$rows/reps.txt"
        for pair in 1 2 3 4; do
            order=(baseline candidate)
            if (( pair % 2 == 0 )); then
                order=(candidate baseline)
            fi
            for side in "${order[@]}"; do
                binary=$baseline
                if [[ "$side" == candidate ]]; then
                    binary=$candidate
                fi
                echo "rows=$rows pair=$pair $side"
                "${pin[@]}" "$binary" --corpus "$corpus" --rows "$rows" \
                    --reps "$reps" --warmup 10 --format tsv > "$output/$rows/$pair-$side.tsv"
            done
        done
    done
}

if [[ ${1:-} == build && $# == 3 ]]; then
    build "$2" "$3"
elif [[ ${1:-} == measure && $# -ge 6 ]]; then
    shift
    measure "$@"
else
    echo "usage: $0 build BASE_REV BUILD_DIR" >&2
    echo "       $0 measure BASE_BIN CANDIDATE_BIN CORPUS OUT ROWS [ROWS ...]" >&2
    exit 2
fi
