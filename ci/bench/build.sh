#!/usr/bin/env bash
# Build the symtree benchmark from a fixed staging path.
#
# Absolute checkout paths end up in panic locations, cargo metadata and crate
# symbols. Even with path remapping, a different crate metadata hash can shift
# section alignment and move hot loops by 16 bytes. Staging the workspace at a
# fixed per-user path makes the release binary byte-identical across checkouts.
set -euo pipefail

repo=$(cd "$(dirname "$0")/../.." && pwd)
uid=$(id -u)
base=${SYMTREE_BENCH_BUILD_ROOT:-${TMPDIR:-/tmp}/symtree-bench-build-$uid}
root="$base/workspace"
marker="$root/.symtree-bench-stage"
lock="${TMPDIR:-/tmp}/symtree-bench-build-$uid.lock"

mkdir -p -- "$base" "${TMPDIR:-/tmp}"
exec 9>"$lock"
flock -x 9

if [[ -L "$root" || -L "$marker" ]]; then
    echo "refusing to use symlinked staging root: $root" >&2
    exit 1
fi
if [[ -e "$root" && ! -f "$marker" ]]; then
    echo "refusing to remove $root: not created by this script" >&2
    exit 1
fi

rm -rf -- "$root"
mkdir -p -- "$root/ci/bench"
: > "$marker"
cp -a "$repo/Cargo.toml" "$repo/crates" "$root/"
cp -a "$repo/ci/bench/Cargo.toml" "$repo/ci/bench/Cargo.lock" "$repo/ci/bench/src" "$root/ci/bench/"

export RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }--remap-path-prefix=$root=/symtree"
target="$repo/ci/bench/target"
cargo build --release --locked --manifest-path "$root/ci/bench/Cargo.toml" \
    --target-dir "$target" "$@"
