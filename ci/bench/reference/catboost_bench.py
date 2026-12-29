#!/usr/bin/env python3
"""Benchmark the Python CatBoost implementation on the same rows as symtree.

The Python binding calls the same native applier as the C API, plus the Python
argument marshalling. It is measured in batch mode only: a per-row Python loop
measures the interpreter, not the model, and the C API harness already covers
the per-row native cost.

Float rows go through a plain numpy array; a model with categorical or text
features is packed into a `Pool` before the timed region. The batch mode gets
two warmup calls, and the output checksum reduction sits inside the timer. The
output is the same TSV header as `symtree-bench --format tsv`, so the files can
be concatenated.

Requires `catboost` and `numpy` in the active Python environment.
"""

import argparse
import statistics
import sys
import time

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--rows-file", required=True)
    parser.add_argument("--case", default="case")
    parser.add_argument("--depth", default="-")
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()
    if args.rows <= 0 or args.reps <= 0 or not 0 <= args.warmup <= 90:
        parser.error("--rows and --reps must be positive; --warmup is 0..=90")
    return args


def read_text_rows(path: str) -> list[list[str]]:
    rows: list[list[str]] = []
    with open(path, encoding="utf-8") as source:
        for line in source:
            line = line.rstrip("\n").rstrip("\r")
            # An empty line is a row whose only field is an empty string; a
            # text-only model can legitimately contain one.
            rows.append(line.split("\t"))
    if not rows:
        raise SystemExit(f"{path}: no rows")
    return rows


def mixed_matrix(
    path: str,
    features: int,
    cat_indices: list[int],
    text_indices: list[int],
) -> np.ndarray:
    rows = read_text_rows(path)
    kinds = ["float"] * features
    for index in cat_indices:
        kinds[index] = "cat"
    for index in text_indices:
        kinds[index] = "text"
    source = np.empty((len(rows), features), dtype=object)
    for row_index, fields in enumerate(rows):
        if len(fields) != features:
            raise SystemExit(
                f"{path}:{row_index + 1}: expected {features} features, got {len(fields)}"
            )
        for column, (kind, value) in enumerate(zip(kinds, fields)):
            source[row_index, column] = float(value) if kind == "float" else value
    return source


def score_sum(prediction: object) -> float:
    """Sum a prediction; a multiclass prediction sums absolute class values."""
    values = np.asarray(prediction, dtype=np.float64)
    if values.ndim > 1:
        return float(np.abs(values).sum(dtype=np.float64))
    return float(values.sum(dtype=np.float64))


def percentile(values: list[float], percent: int) -> float:
    ordered = sorted(values)
    rank = max(1, (len(ordered) * percent + 99) // 100)
    return ordered[min(rank, len(ordered)) - 1]


def format_samples(values: list[float]) -> str:
    return ";".join(f"{value:.3f}" for value in values)


def main() -> int:
    args = parse_args()
    try:
        from catboost import CatBoost, Pool
    except ImportError:
        raise SystemExit("catboost is not installed; run `pip install catboost`")

    loads: list[float] = []
    for _ in range(args.reps):
        start = time.perf_counter_ns()
        loaded = CatBoost()
        loaded.load_model(args.model)
        loads.append((time.perf_counter_ns() - start) / 1e6)

    model = CatBoost()
    model.load_model(args.model)
    features = len(model.feature_names_)
    cat_indices = list(model.get_cat_feature_indices())
    text_indices = list(model.get_text_feature_indices())
    trees = int(model.tree_count_)

    if cat_indices or text_indices:
        source = mixed_matrix(args.rows_file, features, cat_indices, text_indices)
        data: object = source[np.arange(args.rows) % source.shape[0]]
        pool = Pool(
            data,
            cat_features=cat_indices or None,
            text_features=text_indices or None,
        )
        inputs: object = pool
    else:
        source = np.loadtxt(args.rows_file, delimiter="\t", dtype=np.float64, ndmin=2)
        if source.shape[1] != features:
            raise SystemExit(f"{args.rows_file}: expected {features} features, got {source.shape[1]}")
        inputs = source[np.arange(args.rows) % source.shape[0]]

    warm_rows = max(1, args.rows * args.warmup // 100)
    warm_pool = Pool(
        data[:warm_rows],
        cat_features=cat_indices or None,
        text_features=text_indices or None,
    ) if cat_indices or text_indices else inputs[:warm_rows]

    checksum = 0.0
    for _ in range(2):
        pred = model.predict(warm_pool, prediction_type="RawFormulaVal", thread_count=1)
        checksum += score_sum(pred)

    samples: list[float] = []
    for _ in range(args.reps):
        start = time.perf_counter_ns()
        pred = model.predict(inputs, prediction_type="RawFormulaVal", thread_count=1)
        checksum += score_sum(pred)
        samples.append((time.perf_counter_ns() - start) / args.rows)

    per_row_ns = statistics.median(samples)
    print(
        "\t".join(
            [
                "python-catboost",
                args.case,
                args.depth,
                str(trees),
                str(features),
                str(args.rows),
                f"{statistics.median(loads):.3f}",
                "nan",
                "nan",
                f"{per_row_ns:.3f}",
                f"{percentile(samples, 99):.3f}",
                "nan",
                f"{1e9 / per_row_ns:.0f}" if per_row_ns > 0 else "nan",
                "-",
                "-",
                "-",
                "-",
                "nan",
                "nan",
                "nan",
                f"{min(samples):.3f}",
                f"{max(samples):.3f}",
                format_samples(samples),
                f"{checksum:.9f}",
            ]
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
