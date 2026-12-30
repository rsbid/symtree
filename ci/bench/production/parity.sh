#!/usr/bin/env bash
# Dump and validate exact production predictions.
#
# The current binary checks that single-row and reusable-batch predictions are
# bit-identical for every output. The optional --base REV builds the same dump
# with an earlier revision and compares every bit against the current run.
set -euo pipefail

repo=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$repo"

corpus=${PROD_CORPUS:-$repo/target/production-corpus}
base=""
cases=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --base)
            base=${2:?--base expects a revision}
            shift 2
            ;;
        --corpus)
            corpus=${2:?--corpus expects a directory}
            shift 2
            ;;
        --case)
            cases+=(--case "${2:?--case expects a name}")
            shift 2
            ;;
        *)
            echo "unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

PYTHON=${PYTHON:-python3}
out="${CI_BENCH_OUT:-/tmp/symtree-bench-production}/parity"
if [[ -L "$out" ]]; then
    echo "refusing to use symlinked parity directory: $out" >&2
    exit 1
fi
mkdir -p -- "$out"

echo "== build current parity binary"
cargo build --release --locked --manifest-path "$repo/ci/bench/Cargo.toml" --bin parity
"$repo/ci/bench/target/release/parity" --corpus "$corpus" "${cases[@]}" > "$out/current.tsv"

baseline_args=()
if [[ -n "$base" ]]; then
    echo "== build baseline parity binary at $base"
    worktree=$(mktemp -d "${TMPDIR:-/tmp}/symtree-parity-base.XXXXXX")
    cleanup() {
        git -C "$repo" worktree remove --force "$worktree" >/dev/null 2>&1 || true
        rm -rf -- "$worktree"
    }
    trap cleanup EXIT
    git -C "$repo" worktree add --detach "$worktree" "$base" >/dev/null
    mkdir -p -- "$worktree/ci/bench/src/bin"
    cp "$repo/ci/bench/src/bin/parity.rs" "$worktree/ci/bench/src/bin/parity.rs"
    cargo build --release --locked --manifest-path "$worktree/ci/bench/Cargo.toml" --bin parity \
        --target-dir "$worktree/ci/bench/target"
    "$worktree/ci/bench/target/release/parity" --corpus "$corpus" "${cases[@]}" \
        > "$out/baseline.tsv"
    baseline_args=(--baseline "$out/baseline.tsv")
fi

echo "== validate raw outputs"
"$PYTHON" ci/bench/production/parity.py --corpus "$corpus" --bits "$out/current.tsv" \
    "${cases[@]}" "${baseline_args[@]}"
