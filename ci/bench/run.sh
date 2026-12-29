#!/usr/bin/env bash
# Run the symtree benchmark in release mode from the repository root.
set -euo pipefail

repo=$(cd "$(dirname "$0")/../.." && pwd)
"$repo/ci/bench/build.sh"
cd "$repo"
exec "$repo/ci/bench/target/release/symtree-bench" "$@"
