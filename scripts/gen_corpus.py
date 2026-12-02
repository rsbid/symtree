#!/usr/bin/env python3
"""Generate the golden corpus with the reference Python-CatBoost.

The corpus is the contract for predictions. Every case contains the model in
two representations (`.cbm` for the future binary reader and `.json` for M1),
the feature rows, the reference raw/probability values and the exact leaf index
selected in each tree.

Usage:
    python3 scripts/gen_corpus.py
    python3 scripts/gen_corpus.py --force-version

The script is deterministic: fixed seed, one thread, no bootstrap. The
manifest records the CatBoost and Python versions, the training parameters and
the tolerances. Do not hand-edit the generated files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from dataclasses import dataclass
from pathlib import Path

import catboost
import numpy as np

EXPECTED_CATBOOST = "1.2.10"
RAW_ABS = 1e-9
RAW_REL = 1e-12
PROBABILITY_ABS = 1e-9

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "corpus" / "v1"


@dataclass(frozen=True)
class Case:
    name: str
    loss: str
    depth: int
    iterations: int
    features: int
    train_rows: int
    rows: int
    nan_mode: str | None = None
    nan_fraction: float = 0.0
    scale: float = 1.0
    bias: float = 0.0
    probe_limit: int = 48
    seed: int = 7

    @property
    def classification(self) -> bool:
        return self.loss in {"Logloss", "CrossEntropy"}


CASES = (
    Case("float-shallow", "Logloss", depth=2, iterations=20, features=5, train_rows=400, rows=32),
    Case(
        "float-deep",
        "Logloss",
        depth=8,
        iterations=40,
        features=20,
        train_rows=800,
        rows=32,
        probe_limit=32,
    ),
    Case(
        "float-regression",
        "RMSE",
        depth=6,
        iterations=30,
        features=10,
        train_rows=500,
        rows=32,
        scale=2.5,
        bias=1.25,
        probe_limit=32,
    ),
    Case(
        "float-nan-min",
        "Logloss",
        depth=4,
        iterations=25,
        features=10,
        train_rows=500,
        rows=32,
        nan_mode="Min",
        nan_fraction=0.05,
        probe_limit=24,
    ),
    Case(
        "float-nan-max",
        "Logloss",
        depth=4,
        iterations=25,
        features=10,
        train_rows=500,
        rows=32,
        nan_mode="Max",
        nan_fraction=0.05,
        probe_limit=24,
    ),
    Case(
        "many-trees",
        "Logloss",
        depth=6,
        iterations=1_000,
        features=10,
        train_rows=600,
        rows=24,
        probe_limit=12,
    ),
)


def build_data(case: Case) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return train features/target and held-out features/target."""
    rng = np.random.default_rng(case.seed)
    total = case.train_rows + case.rows + 64
    features = rng.normal(size=(total, case.features))
    if case.nan_fraction > 0.0:
        mask = rng.random(features.shape) < case.nan_fraction
        features[mask] = np.nan
    clean = np.nan_to_num(features, nan=0.0)
    coefficients = rng.normal(size=case.features)
    signal = clean @ coefficients
    signal += rng.normal(scale=0.15, size=total)
    if case.classification:
        target = (signal > np.median(signal)).astype(np.int32)
    else:
        target = signal * 2.0 + rng.normal(scale=0.2, size=total)
    train = slice(0, case.train_rows)
    held = slice(case.train_rows, total)
    return features[train], target[train], features[held], target[held]


def train(case: Case, x_train: np.ndarray, y_train: np.ndarray):
    common = {
        "iterations": case.iterations,
        "depth": case.depth,
        "random_seed": case.seed,
        "thread_count": 1,
        "boosting_type": "Plain",
        "bootstrap_type": "No",
        "random_strength": 0,
        "allow_writing_files": False,
        "verbose": False,
        "loss_function": case.loss,
    }
    if case.nan_mode is not None:
        common["nan_mode"] = case.nan_mode
    if case.classification:
        model = catboost.CatBoostClassifier(**common)
    else:
        model = catboost.CatBoostRegressor(**common)
    model.fit(x_train, y_train)
    model.set_scale_and_bias(case.scale, [case.bias])
    return model


def used_splits(document: dict) -> list[tuple[int, float]]:
    float_features = document["features_info"]["float_features"]
    seen: set[tuple[int, float]] = set()
    splits: list[tuple[int, float]] = []
    for tree in document["oblivious_trees"]:
        for split in tree["splits"]:
            flat = float_features[split["float_feature_index"]]["flat_feature_index"]
            border = float(split["border"])
            key = (flat, border)
            if key not in seen:
                seen.add(key)
                splits.append(key)
    return splits


def deduplicate(rows: list[list[float]]) -> list[list[float]]:
    unique: list[list[float]] = []
    seen: set[tuple[str, ...]] = set()
    for row in rows:
        key = tuple(float(value).hex() for value in row)
        if key not in seen:
            seen.add(key)
            unique.append(row)
    return unique


def build_rows(
    case: Case,
    document: dict,
    held_features: np.ndarray,
) -> list[list[float]]:
    base = [0.0] * case.features
    rows: list[list[float]] = []
    for row in held_features[: case.rows]:
        rows.append([float(value) for value in row])

    probes = used_splits(document)[: case.probe_limit]
    for flat, border in probes:
        as_f32 = np.float32(border)
        equal = list(base)
        equal[flat] = float(as_f32)
        rows.append(equal)
        above = list(base)
        above[flat] = float(np.nextafter(as_f32, np.float32(np.inf)))
        rows.append(above)

    if case.nan_mode is not None:
        rows.append([math.nan] * case.features)
        for index in range(case.features):
            row = list(base)
            row[index] = math.nan
            rows.append(row)

    rows.append(list(base))
    rows.append([1.0e30] * case.features)
    rows.append([-1.0e30] * case.features)
    return deduplicate(rows)


def format_float(value: float) -> str:
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0.0 else "-inf"
    return format(float(value), ".17g")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(
    case: Case,
    case_dir: Path,
    row_count: int,
    tree_count: int,
    model_json: Path,
) -> None:
    lines = [
        "# Generated by scripts/gen_corpus.py. Do not edit.",
        "[case]",
        f"name = {json.dumps(case.name)}",
        f"catboost_version = {json.dumps(catboost.__version__)}",
        f"python_version = {json.dumps(platform.python_version())}",
        f"numpy_version = {json.dumps(np.__version__)}",
        f"loss = {json.dumps(case.loss)}",
        f"depth = {case.depth}",
        f"iterations = {case.iterations}",
        f"features = {case.features}",
        f"seed = {case.seed}",
        f"nan_mode = {json.dumps(case.nan_mode or 'none')}",
        f"scale = {case.scale!r}",
        f"bias = {case.bias!r}",
        f"rows = {row_count}",
        f"trees = {tree_count}",
        "",
        "[tolerance]",
        f"raw_abs = {RAW_ABS!r}",
        f"raw_rel = {RAW_REL!r}",
        f"probability_abs = {PROBABILITY_ABS!r}",
        'leaf_index = "exact"',
        "",
        "[files]",
        'model_cbm = "model.cbm"',
        'model_json = "model.json"',
        'rows = "rows.tsv"',
        'expected = "expected.tsv"',
        'leaves = "leaves.tsv"',
        f"model_json_sha256 = {json.dumps(sha256(model_json))}",
    ]
    (case_dir / "manifest.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate(case: Case) -> None:
    case_dir = CORPUS / case.name
    case_dir.mkdir(parents=True, exist_ok=True)
    x_train, y_train, held_features, _ = build_data(case)
    model = train(case, x_train, y_train)
    model.save_model(str(case_dir / "model.cbm"))
    model.save_model(str(case_dir / "model.json"), format="json")
    document = json.loads((case_dir / "model.json").read_text(encoding="utf-8"))

    rows = build_rows(case, document, held_features)
    matrix = np.asarray(rows, dtype=np.float64)
    raw = np.asarray(model.predict(matrix, prediction_type="RawFormulaVal"), dtype=np.float64)
    leaves = np.asarray(model.calc_leaf_indexes(matrix), dtype=np.int64)
    if leaves.ndim == 1:
        leaves = leaves.reshape(len(rows), -1)
    if case.classification:
        probabilities = np.asarray(
            model.predict(matrix, prediction_type="Probability"), dtype=np.float64
        )[:, 1]
    else:
        probabilities = None

    with (case_dir / "rows.tsv").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write("\t".join(format_float(value) for value in row))
            stream.write("\n")
    with (case_dir / "expected.tsv").open("w", encoding="utf-8") as stream:
        for index, raw_value in enumerate(raw):
            probability = "-" if probabilities is None else format_float(probabilities[index])
            stream.write(f"{format_float(float(raw_value))}\t{probability}\n")
    with (case_dir / "leaves.tsv").open("w", encoding="utf-8") as stream:
        for row in leaves:
            stream.write("\t".join(str(int(value)) for value in row))
            stream.write("\n")

    write_manifest(case, case_dir, len(rows), len(document["oblivious_trees"]), case_dir / "model.json")
    print(
        f"{case.name}: {len(rows)} rows, {len(document['oblivious_trees'])} trees, "
        f"{case.features} features"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force-version",
        action="store_true",
        help=f"generate with a CatBoost other than {EXPECTED_CATBOOST}",
    )
    arguments = parser.parse_args()
    if catboost.__version__ != EXPECTED_CATBOOST and not arguments.force_version:
        print(
            f"catboost {EXPECTED_CATBOOST} is required, found {catboost.__version__}; "
            "pass --force-version to record a different version",
            file=sys.stderr,
        )
        return 1
    CORPUS.mkdir(parents=True, exist_ok=True)
    for case in CASES:
        generate(case)
    print(f"corpus written to {CORPUS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
