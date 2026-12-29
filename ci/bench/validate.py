#!/usr/bin/env python3
"""Validate a comparison TSV produced by the benchmark harness.

Checks the shared header, the exact participant-by-case coverage, the reported
shape, the repetition statistics, and every checksum against the corpus
`expected.tsv` files. The expected checksum follows the current protocol:
every participant warms each measured mode twice on the first `--warmup`
percent of rows, times `--reps` full passes in each mode, and includes the
output checksum reduction in the timed region. `symtree` additionally runs one
single-row and one batch allocation probe after the timed loops.

The script uses only the Python standard library.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
import sys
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

ALL_PARTICIPANTS = [
    "symtree",
    "catboost-cpp",
    "python-catboost",
    "catboost-sys",
    "catboost-rs",
    "catboost-portable",
    "catboost-rust",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tsv", required=True, help="comparison TSV to validate")
    parser.add_argument("--corpus", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=10)
    return parser.parse_args()


def manifest_values(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^([a-z_]+)\s*=\s*(.*)$", line)
        if match:
            values[match.group(1)] = match.group(2).strip().strip('"')
    return values


def discover_cases(corpus: Path) -> dict[str, tuple[Path, dict[str, str]]]:
    cases: dict[str, tuple[Path, dict[str, str]]] = {}
    for version in ("v1", "v2"):
        root = corpus / "corpus" / version
        if not root.is_dir():
            continue
        for directory in sorted(root.iterdir()):
            manifest = directory / "manifest.toml"
            if manifest.is_file():
                name = directory.name
                if name in cases:
                    raise SystemExit(f"duplicate case name: {name}")
                cases[name] = (directory, manifest_values(manifest))
    if not cases:
        raise SystemExit(f"no corpus cases under {corpus / 'corpus'}")
    return cases


def expected_impls(manifest: dict[str, str]) -> list[str]:
    dimension = int(manifest.get("dimension", "1"))
    text_features = int(manifest.get("text_features", "0"))
    if dimension > 1 or text_features > 0:
        return [impl for impl in ALL_PARTICIPANTS if impl not in ("catboost-rs", "catboost-portable")]
    return list(ALL_PARTICIPANTS)


def expected_row_sums(case_dir: Path) -> list[float]:
    path = case_dir / "expected.tsv"
    sums: list[float] = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            raw = line.split("\t", 1)[0]
            values = [float(value) for value in raw.split(",")]
            sums.append(math.fsum(abs(value) for value in values) if len(values) > 1 else values[0])
    if not sums:
        raise SystemExit(f"{path}: no expected rows")
    return sums


def cycle_sum(values: list[float], count: int) -> float:
    cycles, remainder = divmod(count, len(values))
    return cycles * math.fsum(values) + math.fsum(values[:remainder])


def expected_checksum(
    impl: str, values: list[float], rows: int, reps: int, warmup: int
) -> float:
    warm = max(1, rows * warmup // 100)
    full = cycle_sum(values, rows)
    warmed = cycle_sum(values, warm)
    if impl == "symtree":
        return (2 * reps + 1) * full + 4 * warmed + values[0]
    if impl == "python-catboost":
        return reps * full + 2 * warmed
    return 2 * reps * full + 4 * warmed


def median_candidates(values: list[float]) -> tuple[float, float]:
    ordered = sorted(values)
    average = statistics.median(ordered)
    lower = ordered[(len(ordered) - 1) // 2]
    return average, lower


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


def check_timing(
    row: dict[str, str], prefix: str, reps: int, label: str
) -> None:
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
    average, lower = median_candidates(samples)
    if min(abs(median - average), abs(median - lower)) > tolerance:
        raise SystemExit(f"{label}: {prefix} median does not match its samples")
    if abs(p99 - percentile(samples, 99)) > tolerance:
        raise SystemExit(f"{label}: {prefix} p99 does not match its samples")


def main() -> int:
    args = parse_args()
    if args.rows <= 0 or args.reps <= 0 or not 0 <= args.warmup <= 90:
        raise SystemExit("--rows and --reps must be positive; --warmup is 0..90")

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

    seen: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        key = (row["case"], row["impl"])
        if key in seen:
            raise SystemExit(f"duplicate measurement: {key}")
        seen[key] = row

    expected_keys = {
        (case, impl)
        for case in cases
        for impl in expected_impls(cases[case][1])
    }
    missing = sorted(expected_keys - set(seen))
    extra = sorted(set(seen) - expected_keys)
    if missing or extra:
        raise SystemExit(f"participant coverage mismatch: missing={missing}, extra={extra}")

    checked = 0
    for case in sorted(cases):
        case_dir, manifest = cases[case]
        values = expected_row_sums(case_dir)
        expected_depth = manifest.get("depth", "-")
        expected_trees = manifest.get("trees")
        expected_features = manifest.get("features")
        for impl in expected_impls(manifest):
            label = f"{case}/{impl}"
            row = seen[(case, impl)]
            if row["depth"] != expected_depth:
                raise SystemExit(f"{label}: depth {row['depth']!r} != {expected_depth!r}")
            if row["trees"] != expected_trees or row["features"] != expected_features:
                raise SystemExit(f"{label}: tree/feature shape does not match the manifest")
            if int(row["rows"]) != args.rows:
                raise SystemExit(f"{label}: rows {row['rows']} != {args.rows}")

            check_timing(row, "batch", args.reps, label)
            if impl == "python-catboost":
                for column in (
                    "per_row_median_ns",
                    "per_row_p99_ns",
                    "per_row_min_ns",
                    "per_row_max_ns",
                    "per_row_samples_ns",
                ):
                    if row[column] != "nan":
                        raise SystemExit(f"{label}: {column} must be nan for Python")
            else:
                check_timing(row, "per_row", args.reps, label)
                per_row = number(row, "per_row_median_ns", label)
                batch = number(row, "batch_median_ns", label)
                speedup = number(row, "speedup", label)
                expected_speedup = per_row / batch if batch > 0 else 0.0
                if abs(speedup - expected_speedup) > 0.01:
                    raise SystemExit(f"{label}: speedup does not match its medians")

            expected = expected_checksum(impl, values, args.rows, args.reps, args.warmup)
            actual = number(row, "checksum", label)
            tolerance = 1e-9 * max(1.0, abs(expected))
            if impl == "catboost-cpp":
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
