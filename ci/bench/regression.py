#!/usr/bin/env python3
"""Gate benchmark latency and steady-state allocations against an A/B baseline."""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from pathlib import Path

from validate import COLUMNS, check_timing, number

PAIRS = (1, 2, 3, 4)
MODES = ("per_row", "batch")
ALLOCATIONS = ("predict_allocs", "predict_bytes", "batch_allocs", "batch_bytes")
CHECKSUM_RELATIVE_TOLERANCE = 1e-9


def percent(value: str) -> float:
    limit = float(value)
    if not math.isfinite(limit) or limit < 0:
        raise argparse.ArgumentTypeError("threshold must be finite and nonnegative")
    return limit / 100


def read_run(path: Path, cases: set[str], rows: int, reps: int) -> dict[str, dict[str, str]]:
    results = {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"{path}: unexpected TSV header")
        for row in reader:
            case = row["case"]
            label = f"{path}: {case}"
            if None in row or None in row.values():
                raise ValueError(f"{label}: malformed TSV row")
            if row["impl"] != "symtree" or int(row["rows"]) != rows or case in results:
                raise ValueError(f"{label}: invalid participant, row count or duplicate case")
            for mode in MODES:
                check_timing(row, mode, reps, label)
                if float(row[f"{mode}_min_ns"]) <= 0:
                    raise ValueError(f"{label}: {mode} timing must be positive")
            if any(int(row[metric]) < 0 for metric in ALLOCATIONS):
                raise ValueError(f"{label}: allocation counters must be nonnegative")
            number(row, "checksum", label)
            results[case] = row
    if results.keys() != cases:
        missing = sorted(cases - results.keys())
        extra = sorted(results.keys() - cases)
        raise ValueError(f"{path}: case coverage mismatch (missing={missing}, extra={extra})")
    return results


def changes(baseline, candidate, case: str, mode: str) -> list[float]:
    column = f"{mode}_median_ns"
    return [
        float(new[case][column]) / float(old[case][column]) - 1
        for old, new in zip(baseline, candidate, strict=True)
    ]


def latency(label: str, deltas: list[float], limit: float, failures: list[str]) -> float:
    median = statistics.median(deltas)
    slower = sum(delta > 0 for delta in deltas)
    if median > limit and slower >= 3:
        pairs = ", ".join(f"{delta:+.2%}" for delta in deltas)
        failures.append(f"{label}: {median:+.2%} > {limit:.2%} (pairs: {pairs})")
    return median


def check_size(directory: Path, rows: int, cases: set[str], args, failures: list[str]) -> None:
    reps = int((directory / "reps.txt").read_text(encoding="utf-8"))
    baseline = [read_run(directory / f"{pair}-baseline.tsv", cases, rows, reps) for pair in PAIRS]
    candidate = [read_run(directory / f"{pair}-candidate.tsv", cases, rows, reps) for pair in PAIRS]
    for case in sorted(cases):
        for field in ("depth", "trees", "features"):
            if len({run[case][field] for run in baseline + candidate}) != 1:
                raise ValueError(f"{directory}: {case}: {field} differs between runs")
        for metric in ALLOCATIONS:
            old = {int(run[case][metric]) for run in baseline}
            new = {int(run[case][metric]) for run in candidate}
            if len(old) != 1 or len(new) != 1:
                raise ValueError(f"{directory}: {case}: unstable {metric}")
            old_value, new_value = min(old), min(new)
            if new_value > old_value:
                failures.append(f"{rows} rows / {case} / {metric}: {old_value} → {new_value}")
        old_sums = {float(run[case]["checksum"]) for run in baseline}
        new_sums = {float(run[case]["checksum"]) for run in candidate}
        if len(old_sums) != 1 or len(new_sums) != 1:
            raise ValueError(f"{directory}: {case}: unstable checksum")
        old_sum, = old_sums
        new_sum, = new_sums
        tolerance = CHECKSUM_RELATIVE_TOLERANCE * max(1.0, abs(old_sum))
        if abs(new_sum - old_sum) > tolerance:
            failures.append(
                f"{rows} rows / {case} / checksum: {old_sum:.9} → {new_sum:.9} "
                f"differs by {abs(new_sum - old_sum):.3e} (tolerance {tolerance:.3e})"
            )

    for mode in MODES:
        per_case = []
        for case in sorted(cases):
            deltas = changes(baseline, candidate, case, mode)
            latency(f"{rows} rows / {case} / {mode}", deltas, args.case_limit, failures)
            per_case.append(deltas)
        per_pair = [statistics.median(pair) for pair in zip(*per_case, strict=True)]
        median = latency(f"{rows} rows / suite / {mode}", per_pair, args.suite_limit, failures)
        worst = max(statistics.median(deltas) for deltas in per_case)
        print(f"{rows} rows / {mode}: suite {median:+.2%}, worst case {worst:+.2%}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="output of regression.sh measure")
    parser.add_argument("--case-limit", type=percent, default=0.15, help="per-case percent (default: 15)")
    parser.add_argument("--suite-limit", type=percent, default=0.05, help="suite median percent (default: 5)")
    args = parser.parse_args()

    failures: list[str] = []
    try:
        case_names = (args.directory / "cases.txt").read_text(encoding="utf-8").splitlines()
        cases = set(case_names)
        sizes = [int(size) for size in (args.directory / "rows.txt").read_text().splitlines()]
        if not cases or "" in cases or len(case_names) != len(cases):
            raise ValueError("case list must be nonempty and contain unique names")
        if not sizes or min(sizes) <= 0 or len(sizes) != len(set(sizes)):
            raise ValueError("row counts must be nonempty, positive and unique")
        for rows in sizes:
            check_size(args.directory / str(rows), rows, cases, args, failures)
    except (OSError, ValueError) as error:
        print(f"Invalid performance comparison: {error}", file=sys.stderr)
        return 2

    if failures:
        print("Performance regressions:")
        for failure in failures:
            print(f"- {failure}")
        return 1
    print("Performance gate passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
