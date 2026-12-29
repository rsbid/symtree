#!/usr/bin/env bash
# Build the FFI benchmark adapters from a fixed staging path.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
uid=$(id -u)
base=${SYMTREE_BENCH_FFI_BUILD_ROOT:-${TMPDIR:-/tmp}/symtree-bench-ffi-build-$uid}
root="$base/workspace"
marker="$root/.symtree-bench-stage"
lock="${TMPDIR:-/tmp}/symtree-bench-ffi-build-$uid.lock"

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
mkdir -p -- "$root"
: > "$marker"
tar -C "$here" --exclude=target -cf - . | tar -C "$root" -xf -

export RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }--remap-path-prefix=$root=/symtree"
cargo build --release --locked --manifest-path "$root/Cargo.toml" \
    --target-dir "$here/target" "$@"
