#!/usr/bin/env bash
# The canonical snippet must be character-for-character identical in every
# artifact that teaches the API. A divergence makes a model synthesise a third
# form instead of reusing the one it was given.
#
# The snippet is identified by its `use symtree::Model;` line, so adding another
# example to a file cannot shift which block is compared.
set -euo pipefail

cd "$(dirname "$0")/.."

extract() {
  awk '
    /^[[:space:]]*(\/\/! )?use symtree::Model;/ { capture = 1 }
    capture {
      line = $0
      sub(/^[[:space:]]*\/\/! ?/, "", line)
      sub(/^[[:space:]]*/, "", line)
      if (line == "") next
      print line
      if (line == "}") exit
    }
  ' "$1"
}

reference=$(extract README.md)
if [[ -z "$reference" ]]; then
  echo "no canonical snippet in README.md"
  exit 1
fi

for file in llms.txt skills/symtree/SKILL.md crates/symtree/examples/01_quickstart.rs crates/symtree/src/lib.rs; do
  other=$(extract "$file")
  if [[ "$other" != "$reference" ]]; then
    echo "canonical snippet differs in $file:"
    diff <(printf '%s\n' "$reference") <(printf '%s\n' "$other") || true
    exit 1
  fi
done

echo "canonical snippet is identical in every artifact"
