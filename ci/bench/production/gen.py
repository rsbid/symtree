#!/usr/bin/env python3
"""Generate the production-scale benchmark corpus.

The checked-in golden corpus stays small on purpose. This generator builds
larger models separately, under an ignored output directory, so the production
benchmark covers the tree-count range seen in deployed CatBoost models without
bloating the repository or the normal CI runtime.

The matrix has nine model types at 1,000, 2,000, 3,000, 5,000 and 10,000
trees: four float depths, two mixed float/category/CTR depths, two wide mixed
models with few splits per feature and one multiclass depth. Every case stores `model.cbm`, `rows.tsv`, `expected.tsv`
(raw CatBoost predictions on those rows) and `manifest.toml`. The generator is
deterministic for a fixed `--threads` value and fixed library versions.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import platform
import sys
from dataclasses import dataclass
from pathlib import Path

import catboost
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT = ROOT / "target" / "production-corpus"
TREE_COUNTS = (1_000, 2_000, 3_000, 5_000, 10_000)
TRAIN_ROWS = 2_048
SOURCE_ROWS = 2_048
BORDER_COUNT = 128
NAN_FRACTION = 0.02

CAT_CARDINALITIES = (8, 16, 32, 64, 128, 256, 8, 16, 32, 64, 128, 256, 8, 16, 32, 64)


@dataclass(frozen=True)
class ModelType:
    """One row of the production model matrix."""

    name: str
    kind: str
    depth: int
    loss: str
    float_features: int
    cat_cardinality: tuple[int, ...] = ()
    classes: int = 1
    seed: int = 7

    @property
    def cat_count(self) -> int:
        return len(self.cat_cardinality)

    @property
    def flat_features(self) -> int:
        return self.float_features + self.cat_count

    @property
    def dimension(self) -> int:
        return self.classes if self.kind == "multiclass" else 1

    @property
    def multiclass(self) -> bool:
        return self.kind == "multiclass"

    @property
    def cat_positions(self) -> tuple[int, ...]:
        return cat_positions(self.flat_features, self.cat_count)


MODEL_TYPES = (
    ModelType("float-d4", "float", 4, "Logloss", 256, seed=101),
    ModelType("float-d6", "float", 6, "Logloss", 256, seed=113),
    ModelType("float-d8", "float", 8, "Logloss", 128, seed=127),
    ModelType("float-d10", "float", 10, "Logloss", 100, seed=139),
    ModelType(
        "mixed-d6",
        "mixed",
        6,
        "Logloss",
        150,
        CAT_CARDINALITIES,
        seed=149,
    ),
    ModelType(
        "mixed-d8",
        "mixed",
        8,
        "Logloss",
        150,
        CAT_CARDINALITIES,
        seed=163,
    ),
    ModelType(
        "mixed-wide-d6",
        "mixed",
        6,
        "Logloss",
        1_000,
        CAT_CARDINALITIES,
        seed=181,
    ),
    ModelType(
        "mixed-wide-d8",
        "mixed",
        8,
        "Logloss",
        1_000,
        CAT_CARDINALITIES,
        seed=191,
    ),
    ModelType("multiclass-d6", "multiclass", 6, "MultiClass", 128, classes=3, seed=173),
)


def cat_positions(flat_features: int, count: int) -> tuple[int, ...]:
    """Spread categorical columns through the flat feature order."""
    if count == 0:
        return ()
    positions: list[int] = []
    for index in range(count):
        position = (index + 1) * flat_features // (count + 1)
        while position in positions:
            position += 1
        positions.append(position)
    return tuple(sorted(positions))


def case_name(model_type: ModelType, trees: int) -> str:
    return f"prod-{model_type.name}-{trees}"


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


def build_type_data(model_type: ModelType) -> tuple[object, np.ndarray, object, np.ndarray]:
    """Return train features/target and held-out features for one model type."""
    rng = np.random.default_rng(model_type.seed)
    total = TRAIN_ROWS + SOURCE_ROWS
    floats = rng.normal(size=(total, model_type.float_features))
    scales = rng.uniform(0.5, 2.0, size=model_type.float_features)
    offsets = rng.normal(scale=0.5, size=model_type.float_features)
    floats = floats * scales + offsets
    if NAN_FRACTION > 0.0:
        mask = rng.random(floats.shape) < NAN_FRACTION
        floats[mask] = np.nan
    clean = np.nan_to_num(floats, nan=0.0)
    coefficients = rng.normal(size=model_type.float_features)
    signal = clean @ coefficients

    category_columns: list[np.ndarray] = []
    for index, cardinality in enumerate(model_type.cat_cardinality):
        codes = rng.integers(0, cardinality, size=total)
        values = np.array([f"k{index}_{code}" for code in codes], dtype=object)
        category_columns.append(values)
        signal += (codes == 0) * (0.6 * (index % 4 + 1))
    if len(category_columns) >= 2:
        first = np.array([value == "k0_0" for value in category_columns[0]])
        second = np.array([value == "k1_1" for value in category_columns[1]])
        signal += (first & second) * 1.5

    signal += rng.normal(scale=0.2, size=total)
    if model_type.multiclass:
        edges = np.quantile(signal, np.linspace(0.0, 1.0, model_type.classes + 1)[1:-1])
        target = np.digitize(signal, edges).astype(np.int32)
    else:
        target = (signal > np.median(signal)).astype(np.int32)

    matrix = build_feature_matrix(model_type, floats, category_columns)
    train = slice(0, TRAIN_ROWS)
    held = slice(TRAIN_ROWS, total)
    return matrix[train], target[train], matrix[held], target[held]


def build_feature_matrix(
    model_type: ModelType,
    floats: np.ndarray,
    categories: list[np.ndarray],
) -> np.ndarray:
    if not model_type.cat_cardinality:
        return floats
    columns: list[np.ndarray] = []
    float_index = 0
    cat_index = 0
    positions = set(model_type.cat_positions)
    for flat in range(model_type.flat_features):
        if flat in positions:
            columns.append(categories[cat_index])
            cat_index += 1
        else:
            columns.append(floats[:, float_index])
            float_index += 1
    return np.array(columns, dtype=object).T


def train_model(
    model_type: ModelType,
    trees: int,
    train_features: object,
    train_target: np.ndarray,
    threads: int,
):
    common: dict[str, object] = {
        "iterations": trees,
        "depth": model_type.depth,
        "learning_rate": 0.1,
        "random_seed": model_type.seed,
        "thread_count": threads,
        "boosting_type": "Plain",
        "bootstrap_type": "No",
        "random_strength": 0,
        "border_count": BORDER_COUNT,
        "nan_mode": "Min",
        "allow_writing_files": False,
        "verbose": False,
        "loss_function": model_type.loss,
    }
    if model_type.multiclass:
        common["classes_count"] = model_type.classes
    if model_type.kind == "mixed":
        common["one_hot_max_size"] = 4
        common["max_ctr_complexity"] = 1
    model = catboost.CatBoostClassifier(**common)
    cat_features = list(model_type.cat_positions)
    if cat_features:
        model.fit(train_features, train_target, cat_features=cat_features)
    else:
        model.fit(train_features, train_target)
    return model


def predict_raw(model, model_type: ModelType, features: object) -> np.ndarray:
    if model_type.kind == "mixed":
        pool = catboost.Pool(features, cat_features=list(model_type.cat_positions))
        values = model.predict(pool, prediction_type="RawFormulaVal", thread_count=1)
    else:
        values = model.predict(features, prediction_type="RawFormulaVal", thread_count=1)
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 1:
        return array[:, None]
    return array


def write_rows(path: Path, features: object, width: int) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for row in features:
            if isinstance(row, np.ndarray):
                fields = [format_value(value) for value in row]
            else:
                fields = [format_value(value) for value in row]
            if len(fields) != width:
                raise SystemExit(f"row width {len(fields)} != {width}")
            output.write("\t".join(fields) + "\n")


def write_expected(path: Path, predictions: np.ndarray) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for row in predictions:
            output.write(",".join(format_float(float(value)) for value in row) + "\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(
    model_type: ModelType,
    trees: int,
    case_dir: Path,
    model: object,
    threads: int,
    model_bytes: int,
    model_sha256: str,
) -> None:
    lines = [
        "# Generated by ci/bench/production/gen.py. Do not edit.",
        "[case]",
        f"name = {json.dumps(case_name(model_type, trees))}",
        f"type = {json.dumps(model_type.kind)}",
        f"catboost_version = {json.dumps(catboost.__version__)}",
        f"python_version = {json.dumps(platform.python_version())}",
        f"numpy_version = {json.dumps(np.__version__)}",
        f"loss = {json.dumps(model_type.loss)}",
        f"dimension = {model_type.dimension}",
        f"depth = {model_type.depth}",
        f"iterations = {trees}",
        f"trees = {int(model.tree_count_)}",
        f"float_features = {model_type.float_features}",
        f"cat_features = {model_type.cat_count}",
        f"features = {model_type.flat_features}",
        f"cat_positions = {list(model_type.cat_positions)}",
        f"cat_cardinality = {list(model_type.cat_cardinality)}",
        f"seed = {model_type.seed}",
        f"train_rows = {TRAIN_ROWS}",
        f"rows = {SOURCE_ROWS}",
        f"border_count = {BORDER_COUNT}",
        f"nan_mode = \"Min\"",
        f"nan_fraction = {NAN_FRACTION}",
        *(
            [
                "one_hot_max_size = 4",
                "max_ctr_complexity = 1",
            ]
            if model_type.kind == "mixed"
            else []
        ),
        f"training_threads = {threads}",
        f"model_bytes = {model_bytes}",
        f"model_sha256 = {json.dumps(model_sha256)}",
        f"expected_file = \"expected.tsv\"",
        f"expected_rows = {SOURCE_ROWS}",
        "",
    ]
    (case_dir / "manifest.toml").write_text("\n".join(lines), encoding="utf-8")


def generate_case(
    model_type: ModelType,
    trees: int,
    output: Path,
    threads: int,
    force: bool,
) -> tuple[str, bool]:
    name = case_name(model_type, trees)
    case_dir = output / name
    required = ("model.cbm", "rows.tsv", "expected.tsv", "manifest.toml")
    if not force and all((case_dir / item).is_file() for item in required):
        return name, False

    case_dir.mkdir(parents=True, exist_ok=True)
    train_features, train_target, held_features, _ = build_type_data(model_type)
    model = train_model(model_type, trees, train_features, train_target, threads)
    model_path = case_dir / "model.cbm"
    model.save_model(str(model_path), format="cbm")
    write_rows(case_dir / "rows.tsv", held_features, model_type.flat_features)
    predictions = predict_raw(model, model_type, held_features)
    write_expected(case_dir / "expected.tsv", predictions)
    model_bytes = model_path.stat().st_size
    write_manifest(
        model_type,
        trees,
        case_dir,
        model,
        threads,
        model_bytes,
        sha256(model_path),
    )
    return name, True


def selected_types(types: tuple[ModelType, ...], wanted: list[str]) -> tuple[ModelType, ...]:
    if not wanted:
        return types
    names = set(wanted)
    chosen = tuple(model_type for model_type in types if model_type.name in names)
    known = {model_type.name for model_type in types}
    unknown = sorted(names - known)
    if unknown:
        raise SystemExit(f"unknown model types: {', '.join(unknown)}")
    return chosen


def worker(arguments: tuple[ModelType, int, Path, int, bool]) -> tuple[str, bool]:
    model_type, trees, output, threads, force = arguments
    return generate_case(model_type, trees, output, threads, force)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--type", action="append", default=[], help="restrict to model types; repeatable")
    parser.add_argument("--case", action="append", default=[], help="restrict to case names; repeatable")
    parser.add_argument("--trees", type=int, action="append", default=[], help="restrict tree counts")
    parser.add_argument("--threads", type=int, default=4, help="CatBoost training threads per model")
    parser.add_argument("--jobs", type=int, default=1, help="models trained in parallel")
    parser.add_argument("--force", action="store_true", help="regenerate existing cases")
    parser.add_argument("--list", action="store_true", help="list the matrix and exit")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    types = selected_types(MODEL_TYPES, args.type)
    counts = tuple(args.trees) if args.trees else TREE_COUNTS
    for trees in counts:
        if trees <= 0:
            raise SystemExit(f"--trees must be positive, got {trees}")
    if args.threads <= 0 or args.jobs <= 0:
        raise SystemExit("--threads and --jobs must be positive")
    cases = [(model_type, trees) for model_type in types for trees in counts]
    if args.case:
        wanted = set(args.case)
        cases = [(model_type, trees) for model_type, trees in cases if case_name(model_type, trees) in wanted]
        known = {case_name(model_type, trees) for model_type, trees in cases}
        unknown = sorted(wanted - known)
        if unknown:
            raise SystemExit(f"unknown cases in the current selection: {', '.join(unknown)}")
    if not cases:
        raise SystemExit("no cases selected")
    if args.list:
        for model_type, trees in cases:
            print(case_name(model_type, trees))
        return 0

    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.jobs == 1:
        for model_type, trees in cases:
            name, fresh = generate_case(model_type, trees, output, args.threads, args.force)
            print(f"{'generated' if fresh else 'kept'} {name}", flush=True)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.jobs) as pool:
            jobs = [(model_type, trees, output, args.threads, args.force) for model_type, trees in cases]
            for name, fresh in pool.map(worker, jobs):
                print(f"{'generated' if fresh else 'kept'} {name}", flush=True)
    print(f"production corpus: {output} ({len(cases)} cases, {sum(counts)} tree-count slots)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
