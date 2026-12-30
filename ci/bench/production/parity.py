#!/usr/bin/env python3
"""Validate per-output prediction bits for the production corpus.

`parity` (from ci/bench) dumps one exact `f64` bits value per case, row and
output after checking that the single-row and reusable-batch APIs agree bit
for bit. This script checks that every expected value is present, compares each
output with the CatBoost reference in `expected.tsv` within the parity
tolerance, and optionally compares every bit with a baseline dump produced by
an earlier revision.
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, help="generated production corpus directory")
    parser.add_argument("--bits", required=True, help="symtree-parity output TSV")
    parser.add_argument("--baseline", help="parity TSV from an earlier revision")
    parser.add_argument("--case", action="append", default=[], help="restrict to this case; repeatable")
    return parser.parse_args()


def expected_outputs(corpus: Path) -> dict[tuple[str, int, int], float]:
    expected: dict[tuple[str, int, int], float] = {}
    cases = sorted(
        directory
        for directory in corpus.iterdir()
        if directory.is_dir() and (directory / "manifest.toml").is_file()
    )
    if not cases:
        raise SystemExit(f"no production cases under {corpus}")
    for directory in cases:
        path = directory / "expected.tsv"
        with path.open(encoding="utf-8") as source:
            for row_index, line in enumerate(source):
                if not line.strip():
                    continue
                values = [float(value) for value in line.strip().split(",")]
                for output_index, value in enumerate(values):
                    if not math.isfinite(value):
                        raise SystemExit(
                            f"{path}:{row_index + 1}: output {output_index} is not finite: {value!r}"
                        )
                    expected[(directory.name, row_index, output_index)] = value
    if not expected:
        raise SystemExit("expected.tsv contains no outputs")
    return expected


def read_dump(path: Path) -> dict[tuple[str, int, int], str]:
    values: dict[tuple[str, int, int], str] = {}
    with path.open(encoding="utf-8") as source:
        header = source.readline().rstrip("\n")
        if header != "case\trow\toutput\tbits":
            raise SystemExit(f"{path}: unexpected header: {header!r}")
        for line_number, line in enumerate(source, start=2):
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 4:
                raise SystemExit(f"{path}:{line_number}: expected 4 fields")
            case, row, output, bits = fields
            try:
                key = (case, int(row), int(output))
            except ValueError as error:
                raise SystemExit(f"{path}:{line_number}: bad row or output index") from error
            if len(bits) != 16:
                raise SystemExit(f"{path}:{line_number}: expected 16 hex digits, got {bits!r}")
            try:
                int(bits, 16)
            except ValueError as error:
                raise SystemExit(f"{path}:{line_number}: not hexadecimal: {bits!r}") from error
            if key in values:
                raise SystemExit(f"{path}:{line_number}: duplicate output: {key}")
            values[key] = bits.lower()
    return values


def bits_to_float(bits: str) -> float:
    return struct.unpack(">d", bytes.fromhex(bits))[0]


def check_coverage(label: str, actual: set[tuple[str, int, int]], expected: set[tuple[str, int, int]]) -> None:
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        raise SystemExit(
            f"{label}: output coverage mismatch: missing={missing[:5]} ({len(missing)}), "
            f"extra={extra[:5]} ({len(extra)})"
        )


def main() -> int:
    args = parse_args()
    corpus = Path(args.corpus)
    expected = expected_outputs(corpus)
    if args.case:
        selected = set(args.case)
        known = {key[0] for key in expected}
        unknown = sorted(selected - known)
        if unknown:
            raise SystemExit(f"unknown cases: {', '.join(unknown)}")
        expected = {key: value for key, value in expected.items() if key[0] in selected}
    current = read_dump(Path(args.bits))
    keys = set(expected)
    check_coverage("current", set(current), keys)

    for key, reference in expected.items():
        bits = current[key]
        actual = bits_to_float(bits)
        tolerance = max(1e-9, 1e-12 * abs(reference))
        if not math.isfinite(actual) or abs(actual - reference) > tolerance:
            raise SystemExit(
                f"{key[0]} row {key[1]} output {key[2]}: bits {bits} value {actual!r} "
                f"differs from expected {reference!r} by tolerance {tolerance:.3e}"
            )

    if args.baseline:
        baseline = read_dump(Path(args.baseline))
        check_coverage("baseline", set(baseline), keys)
        for key in sorted(keys):
            if baseline[key] != current[key]:
                raise SystemExit(
                    f"{key[0]} row {key[1]} output {key[2]}: baseline bits {baseline[key]} "
                    f"({bits_to_float(baseline[key])!r}) != current {current[key]} "
                    f"({bits_to_float(current[key])!r})"
                )

    cases = {key[0] for key in keys}
    result = f"validated {len(keys)} raw outputs across {len(cases)} production cases"
    if args.baseline:
        result += " (baseline and current bits are identical)"
    print(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
