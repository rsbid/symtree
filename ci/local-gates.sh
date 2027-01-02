#!/usr/bin/env bash
# Run the correctness and performance checks locally.
#
# Requires `cargo-machete`, `cargo-deny` and the MSRV toolchain named by
# `rust-version` in Cargo.toml:
#
#   cargo install cargo-machete cargo-deny
#   rustup toolchain install 1.85 --profile minimal
#
# Overrides:
#   MSRV=1.90 ./ci/local-gates.sh   use another toolchain for the MSRV check
#   PERF_GATE=0                    run only correctness checks
#   PERF_BASE=<rev>                benchmark against this revision
#   PERF_CORPUS=<dir>              benchmark every production case in this directory
#   PERF_CASE_LIMIT=3 PERF_SUITE_LIMIT=3   tighter limits on a dedicated host
set -euo pipefail

cd "$(dirname "$0")/.."

production_controls() {
    local case
    local -a cases=(prod-float-d10-1000 prod-float-d8-2000 prod-mixed-d8-1000
        prod-mixed-wide-d6-1000 prod-mixed-wide-d8-1000)
    for case in "${cases[@]}"; do
        if [[ ! -f "target/production-corpus/$case/manifest.toml" ]]; then
            return 0
        fi
    done
    mkdir "$1" || return 1
    for case in "${cases[@]}"; do
        ln -s "$PWD/target/production-corpus/$case" "$1/" || return 1
    done
    printf '%s\n' "$1"
}

performance_gate() {
    local base="${PERF_BASE:-HEAD}" corpus="${PERF_CORPUS:-}" work status=0
    local -a limits=(--case-limit "${PERF_CASE_LIMIT:-15}" --suite-limit "${PERF_SUITE_LIMIT:-5}")
    if [[ -z "${PERF_BASE:-}" ]] && git diff --quiet HEAD \
        && git rev-parse --verify HEAD^ >/dev/null 2>&1; then
        base=HEAD^
    fi
    mkdir -p target
    work=$(mktemp -d "$PWD/target/performance.XXXXXX")
    echo "Performance measurements: $work"
    if [[ -z "${PIN_CPU:-}" ]]; then
        PIN_CPU=$(python3 -c 'import os; print(min(os.sched_getaffinity(0)))')
    fi
    export PIN_CPU

    bash ci/bench/regression.sh build "$base" "$work/build"
    bash ci/bench/regression.sh measure "$work/build/baseline" "$work/build/candidate" \
        "$work/build/golden" "$work/golden" 20000
    python3 ci/bench/regression.py "$work/golden" "${limits[@]}" || status=1
    bash ci/bench/regression.sh measure "$work/build/baseline" "$work/build/candidate" \
        "$work/build/golden" "$work/golden-small" 4 7 8 15 16
    python3 ci/bench/regression.py "$work/golden-small" "${limits[@]}" || status=1

    if [[ -z "$corpus" ]]; then
        corpus=$(production_controls "$work/controls")
    fi
    if [[ -n "$corpus" ]]; then
        bash ci/bench/regression.sh measure "$work/build/baseline" "$work/build/candidate" \
            "$corpus" "$work/production" 32 2048
        python3 ci/bench/regression.py "$work/production" "${limits[@]}" || status=1
    else
        echo "Production performance skipped: generate the four controls or set PERF_CORPUS."
    fi
    return "$status"
}

msrv="${MSRV:-$(sed -n 's/^rust-version = "\(.*\)"/\1/p' Cargo.toml | head -n 1)}"
if [[ -z "$msrv" ]]; then
  echo "no rust-version in Cargo.toml"
  exit 1
fi

echo "== snippet"
bash ci/check-snippet.sh

echo "== fmt"
cargo fmt --all --check

echo "== clippy"
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings

echo "== test"
cargo test --workspace --all-features --locked --no-fail-fast

echo "== golden corpus is present"
test -d corpus/v1
test "$(find corpus/v1 -name manifest.toml | wc -l)" -gt 0

echo "== corpus hashes"
bash ci/check-corpus.sh

echo "== zero dependencies"
bash ci/check-zero-deps.sh

echo "== bench fmt"
cargo fmt --manifest-path ci/bench/Cargo.toml --check

echo "== bench clippy"
cargo clippy --manifest-path ci/bench/Cargo.toml --all-targets --locked -- -D warnings

echo "== bench test"
cargo test --manifest-path ci/bench/Cargo.toml --locked

echo "== msrv $msrv"
cargo "+$msrv" check --workspace --all-features --locked
cargo "+$msrv" check --manifest-path ci/bench/Cargo.toml --locked

echo "== dependencies"
cargo machete --with-metadata
cargo deny check

echo "== docs"
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps --locked

if [[ "${PERF_GATE:-1}" != 0 ]]; then
    echo "== performance"
    performance_gate
fi

echo "all gates passed"
