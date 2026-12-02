#!/usr/bin/env bash
# Every gate that CI runs, in the order CI runs them.
#
# Requires `cargo-machete`, `cargo-deny` and the MSRV toolchain named by
# `rust-version` in Cargo.toml:
#
#   cargo install cargo-machete cargo-deny
#   rustup toolchain install 1.85 --profile minimal
#
# Overrides:
#   MSRV=1.90 ./ci/local-gates.sh   use another toolchain for the MSRV check
set -euo pipefail

cd "$(dirname "$0")/.."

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

echo "all gates passed"
