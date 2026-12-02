#!/usr/bin/env bash
# The core is zero-dependency by design. A new dependency is a design decision,
# not a refactor: it widens the build, the audit surface and the MSRV story.
#
# This checks the manifest, the workspace graph and the absence of a build
# script. It does not replace a review of a deliberate dependency change.
set -euo pipefail

cd "$(dirname "$0")/.."

if awk '
  /^\[dependencies\]/ { inside = 1; next }
  /^\[/ { inside = 0 }
  inside && $0 !~ /^[[:space:]]*(#|$)/ { print; found = 1 }
  END { exit found ? 1 : 0 }
' crates/symtree/Cargo.toml; then
  :
else
  echo "crates/symtree/Cargo.toml declares a runtime dependency"
  exit 1
fi

if grep -q '^\[build-dependencies\]\|^\[target\..*\.build-dependencies\]' crates/symtree/Cargo.toml; then
  echo "crates/symtree/Cargo.toml declares a build dependency"
  exit 1
fi

if find crates -name build.rs -print -quit | grep -q .; then
  echo "a build script was found under crates/"
  exit 1
fi

graph=$(cargo tree -p symtree --edges normal --prefix none --locked)
if [[ $(printf '%s\n' "$graph" | grep -c .) -ne 1 ]]; then
  echo "the product graph contains more than the symtree crate:"
  printf '%s\n' "$graph"
  exit 1
fi

echo "the product graph is the symtree crate only"
