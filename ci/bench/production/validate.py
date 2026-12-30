#!/usr/bin/env python3
"""Validate a production-scale comparison TSV.

The production corpus uses the same row, repetition and checksum protocol as
the golden benchmark, but stores each invocation under its own batch size in
the `rows` column. A model is therefore validated once per batch size: the
100,000-row row supplies the single-row measurement, while every batch size
supplies the batch measurement. The script uses only the Python standard
library.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
import sys
import tomllib
from pathlib import Path

COLUMNS = [
    "impl",
    "case",
    "depth",
    "trees",
    "features",
    "rows",
    "load_ms",
    "per_row_median_ns",
    "per_row_p99_ns",
    "batch_median_ns",
    "batch_p99_ns",
    "speedup",
    "rows_per_s",
    "predict_allocs",
    "predict_bytes",
    "batch_allocs",
    "batch_bytes",
    "per_row_min_ns",
    "per_row_max_ns",
    "per_row_samples_ns",
    "batch_min_ns",
    "batch_max_ns",
    "batch_samples_ns",
    "checksum",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tsv", required=True, help="production comparison TSV")
    parser.add_argument("--corpus", required=True, help="generated production corpus directory")
    parser.add_argument("--rows", type=int, default=20_000)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument(
        "--batch-sizes",
        default="8,32,128,1024,20000",
        help="comma-separated batch sizes present in the TSV",
    )
    return parser.parse_args()


def parse_sizes(raw: str) -> list[int]:
    try:
        sizes = sorted({int(value) for value in re.split(r"[,\s]+", raw.strip()) if value})
    except ValueError as error:
        raise SystemExit(f"--batch-sizes: not integers: {raw!r}") from error
    if not sizes or any(value <= 0 for value in sizes):
        raise SystemExit("--batch-sizes must list positive integers")
    return sizes


def manifest_values(path: Path) -> dict[str, object]:
    try:
        document = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as error:
        raise SystemExit(f"{path}: invalid TOML: {error}") from error
    case = document.get("case")
    if not isinstance(case, dict):
        raise SystemExit(f"{path}: missing [case] table")
    return case


def discover_cases(corpus: Path) -> dict[str, tuple[Path, dict[str, object]]]:
    cases: dict[str, tuple[Path, dict[str, str]]] = {}
    if not corpus.is_dir():
        raise SystemExit(f"production corpus directory not found: {corpus}")
    for directory in sorted(corpus.iterdir()):
        manifest = directory / "manifest.toml"
        if manifest.is_file():
            cases[directory.name] = (directory, manifest_values(manifest))
    if not cases:
        raise SystemExit(f"no production cases under {corpus}")
    return cases


def expected_impls(manifest: dict[str, object]) -> list[str]:
    if manifest.get("type") == "mixed":
        return ["symtree", "catboost-cpp", "catboost-cpp-hashed"]
    return ["symtree", "catboost-cpp"]


def expected_row_sums(case_dir: Path) -> list[float]:
    path = case_dir / "expected.tsv"
    sums: list[float] = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            raw = line.split("\t", 1)[0]
            values = [float(value) for value in raw.split(",")]
            if not all(math.isfinite(value) for value in values):
                raise SystemExit(f"{path}:{line_number}: expected value is not finite: {raw!r}")
            sums.append(math.fsum(abs(value) for value in values) if len(values) > 1 else values[0])
    if not sums:
        raise SystemExit(f"{path}: no expected rows")
    return sums


def cycle_sum(values: list[float], count: int) -> float:
    cycles, remainder = divmod(count, len(values))
    return cycles * math.fsum(values) + math.fsum(values[:remainder])


def expected_checksum(impl: str, values: list[float], rows: int, reps: int, warmup: int) -> float:
    warm = max(1, rows * warmup // 100)
    full = cycle_sum(values, rows)
    warmed = cycle_sum(values, warm)
    if impl == "symtree":
        return (2 * reps + 1) * full + 4 * warmed + values[0]
    return 2 * reps * full + 4 * warmed


def percentile(values: list[float], percent: int) -> float:
    ordered = sorted(values)
    rank = max(1, (len(ordered) * percent + 99) // 100)
    return ordered[min(rank, len(ordered)) - 1]


def number(row: dict[str, str], column: str, label: str) -> float:
    raw = row[column]
    try:
        value = float(raw)
    except ValueError as error:
        raise SystemExit(f"{label}: {column} is not numeric: {raw!r}") from error
    if not math.isfinite(value):
        raise SystemExit(f"{label}: {column} is not finite: {raw!r}")
    return value


def check_timing(row: dict[str, str], prefix: str, reps: int, label: str) -> None:
    median = number(row, f"{prefix}_median_ns", label)
    p99 = number(row, f"{prefix}_p99_ns", label)
    low = number(row, f"{prefix}_min_ns", label)
    high = number(row, f"{prefix}_max_ns", label)
    raw = row[f"{prefix}_samples_ns"]
    if raw == "nan":
        raise SystemExit(f"{label}: missing {prefix} samples")
    try:
        samples = [float(value) for value in raw.split(";")]
    except ValueError as error:
        raise SystemExit(f"{label}: {prefix} samples are not numeric: {raw!r}") from error
    if not all(math.isfinite(value) for value in samples):
        raise SystemExit(f"{label}: {prefix} samples contain a non-finite value: {raw!r}")
    if len(samples) != reps:
        raise SystemExit(f"{label}: expected {reps} {prefix} samples, got {len(samples)}")
    tolerance = 0.011
    if abs(low - min(samples)) > tolerance or abs(high - max(samples)) > tolerance:
        raise SystemExit(f"{label}: {prefix} min/max does not match its samples")
    if abs(median - statistics.median(samples)) > tolerance:
        raise SystemExit(f"{label}: {prefix} median does not match its samples")
    if abs(p99 - percentile(samples, 99)) > tolerance:
        raise SystemExit(f"{label}: {prefix} p99 does not match its samples")


def main() -> int:
    args = parse_args()
    if args.rows <= 0 or args.reps <= 0 or not 0 <= args.warmup <= 90:
        raise SystemExit("--rows and --reps must be positive; --warmup is 0..90")
    sizes = parse_sizes(args.batch_sizes)
    if args.rows not in sizes:
        raise SystemExit(f"--rows {args.rows} must be included in --batch-sizes")

    cases = discover_cases(Path(args.corpus))
    with Path(args.tsv).open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        if reader.fieldnames != COLUMNS:
            raise SystemExit(
                "unexpected TSV header:\n"
                f"  expected: {COLUMNS}\n"
                f"  got:      {reader.fieldnames}"
            )
        rows = list(reader)

    seen: dict[tuple[str, str, int], dict[str, str]] = {}
    for row in rows:
        try:
            row_count = int(row["rows"])
        except ValueError as error:
            raise SystemExit(f"bad row count in {row.get('case')}/{row.get('impl')}") from error
        key = (row["case"], row["impl"], row_count)
        if key in seen:
            raise SystemExit(f"duplicate measurement: {key}")
        seen[key] = row

    expected_keys = {
        (case, impl, size)
        for case in cases
        for impl in expected_impls(cases[case][1])
        for size in sizes
    }
    missing = sorted(expected_keys - set(seen))
    extra = sorted(set(seen) - expected_keys)
    if missing or extra:
        raise SystemExit(f"participant coverage mismatch: missing={missing}, extra={extra}")

    checked = 0
    for case in sorted(cases):
        case_dir, manifest = cases[case]
        values = expected_row_sums(case_dir)
        expected_depth = str(manifest.get("depth", "-"))
        expected_trees = str(manifest.get("trees"))
        expected_features = str(manifest.get("features"))
        for size in sizes:
            for impl in expected_impls(manifest):
                label = f"{case}/{impl}/rows={size}"
                row = seen[(case, impl, size)]
                if row["depth"] != expected_depth:
                    raise SystemExit(f"{label}: depth {row['depth']!r} != {expected_depth!r}")
                if row["trees"] != expected_trees or row["features"] != expected_features:
                    raise SystemExit(f"{label}: tree/feature shape does not match the manifest")
                if int(row["rows"]) != size:
                    raise SystemExit(f"{label}: rows {row['rows']} != {size}")

                check_timing(row, "per_row", args.reps, label)
                check_timing(row, "batch", args.reps, label)
                per_row = number(row, "per_row_median_ns", label)
                batch = number(row, "batch_median_ns", label)
                speedup = number(row, "speedup", label)
                expected_speedup = per_row / batch if batch > 0 else 0.0
                if abs(speedup - expected_speedup) > 0.01:
                    raise SystemExit(f"{label}: speedup does not match its medians")

                expected = expected_checksum(impl, values, size, args.reps, args.warmup)
                actual = number(row, "checksum", label)
                tolerance = max(1e-9, 1e-12 * abs(expected))
                if impl in ("catboost-cpp", "catboost-cpp-hashed"):
                    tolerance += 0.00051
                if abs(actual - expected) > tolerance:
                    raise SystemExit(
                        f"{label}: checksum {actual} differs from expected {expected} "
                        f"by {abs(actual - expected):.3e} (tolerance {tolerance:.3e})"
                    )
                checked += 1

    print(f"validated {checked} measurements across {len(cases)} cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
