#!/usr/bin/env bash
# Run the symtree benchmark in release mode from the repository root.
set -euo pipefail

cd "$(dirname "$0")/../.."
exec cargo run --release --manifest-path ci/bench/Cargo.toml -- "$@"
