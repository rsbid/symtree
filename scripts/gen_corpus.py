#!/usr/bin/env python3
"""Generate the golden corpus with the reference Python-CatBoost.

The corpus is the contract for predictions. Every case contains the model in
two representations (canonical `.cbm` and equivalent `.json`),
the feature rows, the reference raw/probability values and the exact leaf index
selected in each tree.

Usage:
    python3 scripts/gen_corpus.py
    python3 scripts/gen_corpus.py --case cat-ctr --case cat-onehot
    python3 scripts/gen_corpus.py --force-version

The script is deterministic: fixed seed, one thread, no bootstrap. The
manifest records the CatBoost and Python versions, the training parameters and
the tolerances. Generated files are never hand-edited.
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
    cat_cardinality: tuple[int, ...] = ()
    cat_positions: tuple[int, ...] = ()
    one_hot_max_size: int | None = None
    max_ctr_complexity: int | None = None
    simple_ctr: tuple[str, ...] = ()

    @property
    def classification(self) -> bool:
        return self.loss in {"Logloss", "CrossEntropy"}

    @property
    def flat_features(self) -> int:
        return self.features + len(self.cat_cardinality)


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
    Case(
        "cat-onehot",
        "Logloss",
        depth=4,
        iterations=30,
        features=5,
        train_rows=800,
        rows=40,
        cat_cardinality=(4, 3, 3),
        cat_positions=(1, 4, 6),
        one_hot_max_size=4,
        max_ctr_complexity=1,
        probe_limit=16,
    ),
    Case(
        "cat-only",
        "Logloss",
        depth=3,
        iterations=30,
        features=0,
        train_rows=800,
        rows=40,
        cat_cardinality=(5, 4),
        cat_positions=(0, 1),
        one_hot_max_size=2,
        max_ctr_complexity=1,
        probe_limit=8,
        seed=31,
    ),
    Case(
        "cat-mixed",
        "Logloss",
        depth=4,
        iterations=40,
        features=5,
        train_rows=1_200,
        rows=40,
        cat_cardinality=(4, 8, 5),
        cat_positions=(2, 4, 6),
        one_hot_max_size=4,
        max_ctr_complexity=1,
        probe_limit=12,
        seed=37,
    ),
    Case(
        "cat-ctr",
        "Logloss",
        depth=4,
        iterations=40,
        features=5,
        train_rows=1_200,
        rows=40,
        cat_cardinality=(8, 5, 3),
        cat_positions=(1, 3, 5),
        one_hot_max_size=2,
        max_ctr_complexity=1,
        probe_limit=16,
    ),
    Case(
        "cat-combo-ctr",
        "Logloss",
        depth=4,
        iterations=50,
        features=4,
        train_rows=6_000,
        rows=48,
        cat_cardinality=(8, 5, 4),
        cat_positions=(1, 2, 5),
        one_hot_max_size=2,
        max_ctr_complexity=3,
        probe_limit=16,
        seed=17,
    ),
    Case(
        "cat-ctr-buckets",
        "Logloss",
        depth=4,
        iterations=40,
        features=5,
        train_rows=1_200,
        rows=40,
        cat_cardinality=(8, 5, 3),
        cat_positions=(1, 3, 5),
        one_hot_max_size=2,
        max_ctr_complexity=1,
        simple_ctr=("Buckets",),
        probe_limit=16,
        seed=23,
    ),
    Case(
        "cat-ctr-mean",
        "RMSE",
        depth=4,
        iterations=40,
        features=5,
        train_rows=1_200,
        rows=40,
        cat_cardinality=(6, 4),
        cat_positions=(1, 4),
        one_hot_max_size=2,
        max_ctr_complexity=1,
        simple_ctr=("BinarizedTargetMeanValue",),
        probe_limit=16,
        seed=29,
    ),
    Case(
        "cat-regression",
        "RMSE",
        depth=4,
        iterations=40,
        features=5,
        train_rows=1_200,
        rows=40,
        cat_cardinality=(6, 4),
        cat_positions=(1, 4),
        one_hot_max_size=2,
        max_ctr_complexity=1,
        probe_limit=16,
        scale=1.5,
        bias=0.5,
    ),
)


def category_vocabulary(case: Case) -> list[list[str]]:
    return [[f"k{index}_{code}" for code in range(cardinality)]
            for index, cardinality in enumerate(case.cat_cardinality)]


def build_columns(
    case: Case, floats: np.ndarray, cats: list[np.ndarray]
) -> np.ndarray:
    """Assemble feature columns in flat order: cats where the case puts them."""
    columns = []
    float_index = 0
    cat_index = 0
    for flat in range(case.flat_features):
        if flat in case.cat_positions:
            columns.append(cats[cat_index])
            cat_index += 1
        else:
            columns.append(floats[:, float_index])
            float_index += 1
    return np.array(columns, dtype=object).T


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
    vocabulary = category_vocabulary(case)
    codes = []
    cats = []
    for index, cardinality in enumerate(case.cat_cardinality):
        cat_codes = rng.integers(0, cardinality, size=total)
        codes.append(cat_codes)
        cats.append(np.array([vocabulary[index][code] for code in cat_codes]))
        signal += (cat_codes == 0) * (0.8 * (index + 1))
    if len(codes) >= 2:
        signal += ((codes[0] == 0) & (codes[1] == 1)) * 1.5
    signal += rng.normal(scale=0.15, size=total)
    if case.classification:
        target = (signal > np.median(signal)).astype(np.int32)
    else:
        target = signal * 2.0 + rng.normal(scale=0.2, size=total)
    matrix = build_columns(case, features, cats)
    train = slice(0, case.train_rows)
    held = slice(case.train_rows, total)
    return matrix[train], target[train], matrix[held], target[held]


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
    if case.one_hot_max_size is not None:
        common["one_hot_max_size"] = case.one_hot_max_size
    if case.max_ctr_complexity is not None:
        common["max_ctr_complexity"] = case.max_ctr_complexity
    if case.simple_ctr:
        common["simple_ctr"] = list(case.simple_ctr)
    cat_features = list(case.cat_positions)
    if case.classification:
        model = catboost.CatBoostClassifier(**common)
    else:
        model = catboost.CatBoostRegressor(**common)
    model.fit(x_train, y_train, cat_features=cat_features)
    model.set_scale_and_bias(case.scale, [case.bias])
    return model


def used_float_splits(document: dict) -> list[tuple[int, float]]:
    float_features = document["features_info"].get("float_features", [])
    seen: set[tuple[int, float]] = set()
    splits: list[tuple[int, float]] = []
    for tree in document["oblivious_trees"]:
        for split in tree["splits"]:
            if split.get("split_type") != "FloatFeature":
                continue
            flat = float_features[split["float_feature_index"]]["flat_feature_index"]
            border = float(split["border"])
            key = (flat, border)
            if key not in seen:
                seen.add(key)
                splits.append(key)
    return splits


def deduplicate(rows: list[list[object]]) -> list[list[object]]:
    unique: list[list[object]] = []
    seen: set[tuple[str, ...]] = set()
    for row in rows:
        key = tuple(format_value(value) for value in row)
        if key not in seen:
            seen.add(key)
            unique.append(row)
    return unique


def base_row(case: Case, vocabulary: list[list[str]]) -> list[object]:
    row: list[object] = []
    cat_index = 0
    for flat in range(case.flat_features):
        if flat in case.cat_positions:
            row.append(vocabulary[cat_index][0])
            cat_index += 1
        else:
            row.append(0.0)
    return row


def extreme_row(case: Case, vocabulary: list[list[str]], value: float) -> list[object]:
    row: list[object] = []
    cat_index = 0
    for flat in range(case.flat_features):
        if flat in case.cat_positions:
            row.append(vocabulary[cat_index][0 if value < 0.0 else -1])
            cat_index += 1
        else:
            row.append(value)
    return row


def build_rows(
    case: Case,
    document: dict,
    held_features: np.ndarray,
) -> list[list[object]]:
    vocabulary = category_vocabulary(case)
    base = base_row(case, vocabulary)
    rows: list[list[object]] = []

    for row in held_features[: case.rows]:
        rows.append([float(value) if not isinstance(value, str) else value for value in row])

    for flat, border in used_float_splits(document)[: case.probe_limit]:
        as_f32 = np.float32(border)
        equal = list(base)
        equal[flat] = float(as_f32)
        rows.append(equal)
        above = list(base)
        above[flat] = float(np.nextafter(as_f32, np.float32(np.inf)))
        rows.append(above)

    for cat_index, values in enumerate(vocabulary):
        flat = case.cat_positions[cat_index]
        for value in values:
            row = list(base)
            row[flat] = value
            rows.append(row)
        unseen = list(base)
        unseen[flat] = "unseen"
        rows.append(unseen)

    if case.cat_cardinality:
        nan_row = list(base)
        for flat in range(case.flat_features):
            if flat not in case.cat_positions:
                nan_row[flat] = math.nan
        rows.append(nan_row)

    rows.append(list(base))
    rows.append(extreme_row(case, vocabulary, 1.0e30))
    rows.append(extreme_row(case, vocabulary, -1.0e30))
    return deduplicate(rows)


def format_float(value: float) -> str:
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0.0 else "-inf"
    return format(float(value), ".17g")


def format_value(value: object) -> str:
    if isinstance(value, str):
        return value
    return format_float(float(value))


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
        f"features = {case.flat_features}",
        f"seed = {case.seed}",
        f"nan_mode = {json.dumps(case.nan_mode or 'none')}",
        f"scale = {case.scale!r}",
        f"bias = {case.bias!r}",
        f"cat_features = {len(case.cat_cardinality)}",
        f"cat_positions = {list(case.cat_positions)}",
        f"one_hot_max_size = {case.one_hot_max_size if case.one_hot_max_size is not None else 'none'}",
        f"max_ctr_complexity = {case.max_ctr_complexity if case.max_ctr_complexity is not None else 'none'}",
        f"simple_ctr = {list(case.simple_ctr)}",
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
    matrix = np.asarray(rows, dtype=object)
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
            stream.write("\t".join(format_value(value) for value in row))
            stream.write("\n")
    with (case_dir / "expected.tsv").open("w", encoding="utf-8") as stream:
        for index, raw_value in enumerate(raw):
            probability = "-" if probabilities is None else format_float(probabilities[index])
            stream.write(f"{format_float(float(raw_value))}\t{probability}\n")
    with (case_dir / "leaves.tsv").open("w", encoding="utf-8") as stream:
        for row in leaves:
            stream.write("\t".join(str(int(value)) for value in row))
            stream.write("\n")

    write_manifest(
        case, case_dir, len(rows), len(document["oblivious_trees"]), case_dir / "model.json"
    )
    print(
        f"{case.name}: {len(rows)} rows, {len(document['oblivious_trees'])} trees, "
        f"{case.flat_features} features ({len(case.cat_cardinality)} categorical)"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force-version",
        action="store_true",
        help=f"generate with a CatBoost other than {EXPECTED_CATBOOST}",
    )
    parser.add_argument(
        "--case",
        action="append",
        metavar="NAME",
        help="generate only this case (repeatable); default is every case",
    )
    arguments = parser.parse_args()
    if catboost.__version__ != EXPECTED_CATBOOST and not arguments.force_version:
        print(
            f"catboost {EXPECTED_CATBOOST} is required, found {catboost.__version__}; "
            "pass --force-version to record a different version",
            file=sys.stderr,
        )
        return 1
    selected = list(CASES)
    if arguments.case:
        wanted = set(arguments.case)
        names = {case.name for case in CASES}
        unknown = wanted - names
        if unknown:
            print(f"unknown case(s): {', '.join(sorted(unknown))}", file=sys.stderr)
            return 1
        selected = [case for case in CASES if case.name in wanted]
    CORPUS.mkdir(parents=True, exist_ok=True)
    for case in selected:
        generate(case)
    print(f"corpus written to {CORPUS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
