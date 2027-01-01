#!/usr/bin/env python3
"""Generate the golden corpus with the reference Python-CatBoost.

The corpus is the contract for predictions. Every case contains the model in
two representations (canonical `.cbm` and equivalent `.json`),
the feature rows, the reference raw/probability values and the exact leaf index
selected in each tree.

Usage:
    python3 scripts/gen_corpus.py
    python3 scripts/gen_corpus.py --case cat-ctr --case cat-onehot
    python3 scripts/gen_corpus.py --output target/version-matrix/1.2.11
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
CORPUS_V2 = ROOT / "corpus" / "v2"


def tokenizer_options(lowercasing: bool = False, split_by_set: bool = False) -> dict:
    """The explicit `ByDelimiter` tokenizer every text case uses."""
    return {
        "tokenizer_id": "Space",
        "separator_type": "ByDelimiter",
        "delimiter": " ",
        "lowercasing": "1" if lowercasing else "0",
        "lemmatizing": "0",
        "split_by_set": "1" if split_by_set else "0",
        "skip_empty": "1",
        "number_process_policy": "LeaveAsIs",
        "number_token": "🔢",
        "token_types": ["Word", "Number", "Unknown"],
        "subtokens_policy": "SingleToken",
        "languages": [],
    }


def dictionary_options(
    dictionary_id: str,
    token_level_type: str = "Word",
    gram_order: int = 1,
    skip_step: int = 0,
    end_of_word_token_policy: str = "Insert",
    end_of_sentence_token_policy: str = "Skip",
) -> dict:
    """One mmap dictionary configuration, parameterized by gram order and policies."""
    return {
        "dictionary_id": dictionary_id,
        "token_level_type": token_level_type,
        "gram_order": str(gram_order),
        "skip_step": str(skip_step),
        "start_token_id": "0",
        "end_of_word_token_policy": end_of_word_token_policy,
        "end_of_sentence_token_policy": end_of_sentence_token_policy,
        "occurrence_lower_bound": "1",
        "max_dictionary_size": "50000",
    }


def processing_entry(dictionaries: list[str], calcers: list[str]) -> dict:
    return {
        "dictionaries_names": dictionaries,
        "feature_calcers": calcers,
        "tokenizers_names": ["Space"],
    }


def text_processing(
    tokenizer: dict, dictionaries: list[dict], default: list[dict]
) -> dict:
    return {
        "tokenizers": [tokenizer],
        "dictionaries": dictionaries,
        "feature_processing": {"default": default},
    }


def dictionary_id_for(token_level_type: str) -> str:
    return "Letter" if token_level_type == "Letter" else "Word"


def word_bow_processing(
    lowercasing: bool = False,
    split_by_set: bool = False,
    *,
    token_level_type: str = "Word",
    gram_order: int = 1,
    skip_step: int = 0,
    end_of_word_token_policy: str = "Insert",
    end_of_sentence_token_policy: str = "Skip",
) -> dict:
    """A single-dictionary text pipeline with the BoW calcer."""
    dictionary_id = dictionary_id_for(token_level_type)
    dictionary = dictionary_options(
        dictionary_id,
        token_level_type=token_level_type,
        gram_order=gram_order,
        skip_step=skip_step,
        end_of_word_token_policy=end_of_word_token_policy,
        end_of_sentence_token_policy=end_of_sentence_token_policy,
    )
    return text_processing(
        tokenizer_options(lowercasing, split_by_set),
        [dictionary],
        [processing_entry([dictionary_id], ["BoW"])],
    )


def bigram_nb_processing(
    *,
    token_level_type: str = "Word",
    gram_order: int = 2,
    skip_step: int = 0,
    end_of_word_token_policy: str = "Insert",
    end_of_sentence_token_policy: str = "Skip",
) -> dict:
    """The BiGram + Word, BoW + NaiveBayes pipeline CatBoost uses by default."""
    word = dictionary_options("Word")
    gram = dictionary_options(
        "BiGram",
        token_level_type=token_level_type,
        gram_order=gram_order,
        skip_step=skip_step,
        end_of_word_token_policy=end_of_word_token_policy,
        end_of_sentence_token_policy=end_of_sentence_token_policy,
    )
    return text_processing(
        tokenizer_options(),
        [gram, word],
        [
            processing_entry(["BiGram", "Word"], ["BoW"]),
            processing_entry(["Word"], ["NaiveBayes"]),
        ],
    )


def dictionary_nb_processing(
    *,
    token_level_type: str = "Word",
    gram_order: int = 1,
    skip_step: int = 0,
    end_of_word_token_policy: str = "Insert",
    end_of_sentence_token_policy: str = "Skip",
) -> dict:
    """A single-dictionary BoW + NaiveBayes pipeline, for classification cases."""
    dictionary_id = dictionary_id_for(token_level_type)
    dictionary = dictionary_options(
        dictionary_id,
        token_level_type=token_level_type,
        gram_order=gram_order,
        skip_step=skip_step,
        end_of_word_token_policy=end_of_word_token_policy,
        end_of_sentence_token_policy=end_of_sentence_token_policy,
    )
    return text_processing(
        tokenizer_options(),
        [dictionary],
        [
            processing_entry([dictionary_id], ["BoW"]),
            processing_entry([dictionary_id], ["NaiveBayes"]),
        ],
    )


def bm25_processing() -> dict:
    """A Word + BM25 pipeline."""
    return text_processing(
        tokenizer_options(),
        [dictionary_options("Word")],
        [processing_entry(["Word"], ["BM25"])],
    )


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
    cat_probe_limit: int = 0
    seed: int = 7
    cat_cardinality: tuple[int, ...] = ()
    cat_positions: tuple[int, ...] = ()
    one_hot_max_size: int | None = None
    max_ctr_complexity: int | None = None
    require_ctr_complexity: int = 0
    cat_parity: bool = False
    simple_ctr: tuple[str, ...] = ()
    text_positions: tuple[int, ...] = ()
    text_processing: dict | None = None
    text_lengths: tuple[int, ...] = (3, 4, 5)
    feature_names: tuple[str, ...] | None = None
    json: bool = True
    classes: int = 2
    min_ctr_entries: int = 0

    @property
    def multiclass(self) -> bool:
        return self.loss in {"MultiClass", "MultiClassOneVsAll"}

    @property
    def classification(self) -> bool:
        return self.multiclass or self.loss in {"Logloss", "CrossEntropy", "MultiLogloss"}

    @property
    def dimension(self) -> int:
        return self.classes if self.multiclass or self.loss == "MultiLogloss" else 1

    @property
    def flat_features(self) -> int:
        return (
            self.features
            + len(self.cat_cardinality)
            + len(self.text_positions)
        )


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
        "multiclass",
        "MultiClass",
        depth=4,
        iterations=40,
        features=5,
        train_rows=900,
        rows=48,
        classes=3,
        probe_limit=16,
        seed=107,
    ),
    Case(
        "multiclass-ovr",
        "MultiClassOneVsAll",
        depth=3,
        iterations=40,
        features=4,
        train_rows=900,
        rows=48,
        classes=4,
        cat_cardinality=(5,),
        cat_positions=(1,),
        one_hot_max_size=2,
        max_ctr_complexity=1,
        probe_limit=12,
        seed=109,
    ),
    Case(
        "multi-logloss",
        "MultiLogloss",
        depth=2,
        iterations=5,
        features=2,
        train_rows=64,
        rows=8,
        probe_limit=4,
        seed=113,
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
        "cat-combo-ctr-depth10",
        "Logloss",
        depth=10,
        iterations=50,
        features=0,
        train_rows=6_000,
        rows=48,
        cat_cardinality=(4, 4, 4, 4, 4, 4),
        cat_positions=(0, 1, 2, 3, 4, 5),
        one_hot_max_size=2,
        max_ctr_complexity=4,
        require_ctr_complexity=4,
        cat_parity=True,
        probe_limit=16,
        seed=43,
    ),
    Case(
        "cat-ctr-prefix",
        "Logloss",
        depth=2,
        iterations=1,
        features=0,
        train_rows=30_000,
        rows=48,
        cat_cardinality=(4_200,),
        cat_positions=(0,),
        one_hot_max_size=2,
        max_ctr_complexity=1,
        simple_ctr=("Counter",),
        probe_limit=8,
        cat_probe_limit=32,
        seed=127,
        min_ctr_entries=4096,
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
    Case(
        "named-features",
        "Logloss",
        depth=3,
        iterations=30,
        features=3,
        train_rows=800,
        rows=32,
        cat_cardinality=(4,),
        cat_positions=(2,),
        one_hot_max_size=6,
        max_ctr_complexity=1,
        text_positions=(3,),
        text_processing=word_bow_processing(),
        feature_names=("age", "income", "city", "review", "score"),
        probe_limit=8,
        seed=71,
        json=False,
    ),
    Case(
        "text-bow",
        "Logloss",
        depth=3,
        iterations=30,
        features=4,
        train_rows=500,
        rows=32,
        text_positions=(1,),
        text_processing=word_bow_processing(),
        probe_limit=16,
        seed=41,
        json=False,
    ),
    Case(
        "text-only-bow",
        "Logloss",
        depth=3,
        iterations=30,
        features=0,
        train_rows=400,
        rows=24,
        text_positions=(0,),
        text_processing=word_bow_processing(),
        probe_limit=8,
        seed=43,
        json=False,
    ),
    Case(
        "text-lower-bow",
        "Logloss",
        depth=3,
        iterations=30,
        features=2,
        train_rows=500,
        rows=24,
        text_positions=(1,),
        text_processing=word_bow_processing(lowercasing=True),
        probe_limit=8,
        seed=53,
        json=False,
    ),
    Case(
        "text-mixed-bow",
        "Logloss",
        depth=3,
        iterations=40,
        features=4,
        train_rows=800,
        rows=32,
        cat_cardinality=(4, 3),
        cat_positions=(2, 5),
        one_hot_max_size=4,
        max_ctr_complexity=1,
        text_positions=(1,),
        text_processing=word_bow_processing(),
        probe_limit=8,
        seed=47,
        json=False,
    ),
    Case(
        "text-mixed-wide",
        "Logloss",
        depth=6,
        iterations=100,
        features=6,
        train_rows=1_200,
        rows=32,
        cat_cardinality=(8, 4),
        cat_positions=(2, 5),
        one_hot_max_size=4,
        max_ctr_complexity=2,
        text_positions=(1,),
        text_processing=word_bow_processing(),
        probe_limit=8,
        seed=131,
        json=False,
    ),
    Case(
        "text-bigram-nb",
        "Logloss",
        depth=3,
        iterations=70,
        features=4,
        train_rows=800,
        rows=32,
        text_positions=(1,),
        text_processing=bigram_nb_processing(),
        probe_limit=8,
        seed=61,
        json=False,
    ),
    Case(
        "text-bm25",
        "Logloss",
        depth=3,
        iterations=50,
        features=2,
        train_rows=600,
        rows=24,
        text_positions=(1,),
        text_processing=bm25_processing(),
        probe_limit=8,
        seed=67,
        json=False,
    ),
    Case(
        "text-word3-bow",
        "Logloss",
        depth=3,
        iterations=40,
        features=3,
        train_rows=600,
        rows=24,
        text_positions=(1,),
        text_processing=word_bow_processing(gram_order=3),
        probe_limit=8,
        seed=73,
        json=False,
    ),
    Case(
        "text-word5-skip-bow",
        "Logloss",
        depth=3,
        iterations=40,
        features=3,
        train_rows=800,
        rows=24,
        text_positions=(1,),
        text_processing=word_bow_processing(gram_order=5, skip_step=1),
        text_lengths=(9, 10, 11),
        probe_limit=8,
        seed=79,
        json=False,
    ),
    Case(
        "text-word2-eos-insert",
        "Logloss",
        depth=3,
        iterations=40,
        features=3,
        train_rows=600,
        rows=24,
        text_positions=(1,),
        text_processing=word_bow_processing(
            gram_order=2, end_of_sentence_token_policy="Insert"
        ),
        probe_limit=8,
        seed=83,
        json=False,
    ),
    Case(
        "text-letter2-bow",
        "Logloss",
        depth=3,
        iterations=40,
        features=3,
        train_rows=600,
        rows=24,
        text_positions=(1,),
        text_processing=word_bow_processing(token_level_type="Letter", gram_order=2),
        probe_limit=8,
        seed=89,
        json=False,
    ),
    Case(
        "text-letter3-eow-bow",
        "Logloss",
        depth=3,
        iterations=40,
        features=3,
        train_rows=600,
        rows=24,
        text_positions=(1,),
        text_processing=word_bow_processing(
            token_level_type="Letter",
            gram_order=3,
            end_of_word_token_policy="Insert",
        ),
        probe_limit=8,
        seed=97,
        json=False,
    ),
    Case(
        "text-letter2-eow-skip",
        "Logloss",
        depth=3,
        iterations=40,
        features=3,
        train_rows=600,
        rows=24,
        text_positions=(1,),
        text_processing=word_bow_processing(
            token_level_type="Letter",
            gram_order=2,
            end_of_word_token_policy="Skip",
        ),
        probe_limit=8,
        seed=101,
        json=False,
    ),
    Case(
        "text-letter2-nb",
        "Logloss",
        depth=3,
        iterations=70,
        features=3,
        train_rows=800,
        rows=24,
        text_positions=(1,),
        text_processing=dictionary_nb_processing(token_level_type="Letter", gram_order=2),
        probe_limit=8,
        seed=103,
        json=False,
    ),
)


TEXT_WORDS = (
    "red",
    "green",
    "blue",
    "apple",
    "car",
    "tree",
    "sea",
    "sweet",
    "sour",
    "fast",
    "slow",
    "tall",
    "deep",
)


def category_vocabulary(case: Case) -> list[list[str]]:
    return [[f"k{index}_{code}" for code in range(cardinality)]
            for index, cardinality in enumerate(case.cat_cardinality)]


def build_texts(case: Case, total: int, lowercasing: bool) -> list[np.ndarray]:
    """Deterministic documents for every text feature."""
    texts = []
    for feature_index in range(len(case.text_positions)):
        shift = 3 + feature_index * 5
        documents = []
        for row in range(total):
            length = case.text_lengths[row % len(case.text_lengths)]
            tokens = [
                TEXT_WORDS[(row * 7 + token * 3 + shift) % len(TEXT_WORDS)]
                for token in range(length)
            ]
            if lowercasing:
                tokens = [token.upper() for token in tokens]
            documents.append(" ".join(tokens))
        texts.append(np.array(documents, dtype=object))
    return texts


def build_columns(
    case: Case,
    floats: np.ndarray,
    cats: list[np.ndarray],
    texts: list[np.ndarray],
) -> np.ndarray:
    """Assemble feature columns in flat order: cats and texts where the case puts them."""
    columns = []
    float_index = 0
    cat_index = 0
    text_index = 0
    for flat in range(case.flat_features):
        if flat in case.cat_positions:
            columns.append(cats[cat_index])
            cat_index += 1
        elif flat in case.text_positions:
            columns.append(texts[text_index])
            text_index += 1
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
    if case.cat_parity:
        # Parity over four categoricals has no lower-order signal, forcing
        # CatBoost to use the four-feature CTR projections it distinguishes.
        parity = np.zeros(total, dtype=np.int64)
        for cat_codes in codes[:4]:
            parity ^= (cat_codes < 2).astype(np.int64)
        signal += np.where(parity == 1, 5.0, -5.0)
    lowercasing = bool(case.text_processing) and any(
        tokenizer.get("lowercasing") == "1"
        for tokenizer in case.text_processing.get("tokenizers", [])
    )
    texts = build_texts(case, total, lowercasing=lowercasing)
    for text_index, documents in enumerate(texts):
        for row, document in enumerate(documents):
            lowered = document.lower()
            if "red" in lowered or "sweet" in lowered:
                signal[row] += 0.9 + 0.1 * text_index
            if "blue" in lowered:
                signal[row] -= 0.4
    signal += rng.normal(scale=0.15, size=total)
    if case.loss == "MultiLogloss":
        # Two independent binary targets; some rows belong to both or neither.
        target = np.column_stack((signal > np.median(signal), clean[:, 0] > 0.0))
        target = target.astype(np.int32)
    elif case.multiclass:
        edges = np.quantile(signal, np.linspace(0.0, 1.0, case.classes + 1)[1:-1])
        target = np.digitize(signal, edges).astype(np.int32)
    elif case.classification:
        target = (signal > np.median(signal)).astype(np.int32)
    else:
        target = signal * 2.0 + rng.normal(scale=0.2, size=total)
    matrix = build_columns(case, features, cats, texts)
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
    if case.multiclass:
        common["classes_count"] = case.classes
    if case.nan_mode is not None:
        common["nan_mode"] = case.nan_mode
    if case.one_hot_max_size is not None:
        common["one_hot_max_size"] = case.one_hot_max_size
    if case.max_ctr_complexity is not None:
        common["max_ctr_complexity"] = case.max_ctr_complexity
    if case.simple_ctr:
        common["simple_ctr"] = list(case.simple_ctr)
    cat_features = list(case.cat_positions)
    text_features = list(case.text_positions)
    if case.text_processing is not None:
        common["text_processing"] = case.text_processing
    if case.classification:
        model = catboost.CatBoostClassifier(**common)
    else:
        model = catboost.CatBoostRegressor(**common)
    if case.feature_names is None:
        model.fit(x_train, y_train, cat_features=cat_features, text_features=text_features)
    else:
        assert len(case.feature_names) == case.flat_features, (
            f"{case.name}: {len(case.feature_names)} names for "
            f"{case.flat_features} flat features"
        )
        train_pool = catboost.Pool(
            x_train,
            y_train,
            cat_features=cat_features,
            text_features=text_features,
            feature_names=list(case.feature_names),
        )
        model.fit(train_pool)
    model.set_scale_and_bias(case.scale, [case.bias] * case.dimension)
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


def text_base(case: Case, held_features: np.ndarray) -> list[str]:
    return [str(held_features[0][flat]) for flat in case.text_positions]


def base_row(
    case: Case, vocabulary: list[list[str]], texts: list[str]
) -> list[object]:
    row: list[object] = []
    cat_index = 0
    text_index = 0
    for flat in range(case.flat_features):
        if flat in case.cat_positions:
            row.append(vocabulary[cat_index][0])
            cat_index += 1
        elif flat in case.text_positions:
            row.append(texts[text_index])
            text_index += 1
        else:
            row.append(0.0)
    return row


def extreme_row(
    case: Case, vocabulary: list[list[str]], texts: list[str], value: float
) -> list[object]:
    row: list[object] = []
    cat_index = 0
    text_index = 0
    for flat in range(case.flat_features):
        if flat in case.cat_positions:
            row.append(vocabulary[cat_index][0 if value < 0.0 else -1])
            cat_index += 1
        elif flat in case.text_positions:
            row.append(texts[text_index])
            text_index += 1
        else:
            row.append(value)
    return row


def build_rows(
    case: Case,
    document: dict | None,
    held_features: np.ndarray,
    borders: dict[int, list[float]],
) -> list[list[object]]:
    vocabulary = category_vocabulary(case)
    texts = text_base(case, held_features)
    base = base_row(case, vocabulary, texts)
    rows: list[list[object]] = []

    for row in held_features[: case.rows]:
        rows.append([float(value) if not isinstance(value, str) else value for value in row])

    float_probes = (
        used_float_splits(document)
        if document is not None
        else [
            (flat, float(border))
            for flat, feature_borders in sorted(borders.items())
            for border in feature_borders
        ]
    )
    for flat, border in float_probes[: case.probe_limit]:
        as_f32 = np.float32(border)
        equal = list(base)
        equal[flat] = float(as_f32)
        rows.append(equal)
        above = list(base)
        above[flat] = float(np.nextafter(as_f32, np.float32(np.inf)))
        rows.append(above)

    for cat_index, values in enumerate(vocabulary):
        flat = case.cat_positions[cat_index]
        probes = values if case.cat_probe_limit == 0 else values[: case.cat_probe_limit]
        for value in probes:
            row = list(base)
            row[flat] = value
            rows.append(row)
        unseen = list(base)
        unseen[flat] = "unseen"
        rows.append(unseen)

    for text_index, flat in enumerate(case.text_positions):
        for value in ["", "unseenword", texts[text_index]]:
            row = list(base)
            row[flat] = value
            rows.append(row)

    if case.cat_cardinality:
        nan_row = list(base)
        for flat in range(case.flat_features):
            if flat not in case.cat_positions and flat not in case.text_positions:
                nan_row[flat] = math.nan
        rows.append(nan_row)

    rows.append(list(base))
    rows.append(extreme_row(case, vocabulary, texts, 1.0e30))
    rows.append(extreme_row(case, vocabulary, texts, -1.0e30))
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
    model_json: Path | None,
) -> None:
    formats = '["cbm", "json"]' if case.json else '["cbm"]'
    lines = [
        "# Generated by scripts/gen_corpus.py. Do not edit.",
        "[case]",
        f"name = {json.dumps(case.name)}",
        f"catboost_version = {json.dumps(catboost.__version__)}",
        f"python_version = {json.dumps(platform.python_version())}",
        f"numpy_version = {json.dumps(np.__version__)}",
        f"loss = {json.dumps(case.loss)}",
        f"dimension = {case.dimension}",
        f"depth = {case.depth}",
        f"iterations = {case.iterations}",
        f"features = {case.flat_features}",
        f"seed = {case.seed}",
        f"nan_mode = {json.dumps(case.nan_mode or 'none')}",
        f"scale = {case.scale!r}",
        f"bias = {case.bias!r}",
        f"cat_features = {len(case.cat_cardinality)}",
        f"cat_positions = {list(case.cat_positions)}",
        f"text_features = {len(case.text_positions)}",
        f"text_positions = {list(case.text_positions)}",
        f"text_processing = {json.dumps(case.text_processing) if case.text_processing else 'none'}",
        f"one_hot_max_size = {case.one_hot_max_size if case.one_hot_max_size is not None else 'none'}",
        f"max_ctr_complexity = {case.max_ctr_complexity if case.max_ctr_complexity is not None else 'none'}",
        f"simple_ctr = {list(case.simple_ctr)}",
        f"rows = {row_count}",
        f"trees = {tree_count}",
        f"formats = {formats}",
        "",
        "[tolerance]",
        f"raw_abs = {RAW_ABS!r}",
        f"raw_rel = {RAW_REL!r}",
        f"probability_abs = {PROBABILITY_ABS!r}",
        'leaf_index = "exact"',
        "",
        "[files]",
        'model_cbm = "model.cbm"',
        'rows = "rows.tsv"',
        'expected = "expected.tsv"',
        'leaves = "leaves.tsv"',
    ]
    if model_json is not None:
        lines.extend(['model_json = "model.json"', f"model_json_sha256 = {json.dumps(sha256(model_json))}"])
    (case_dir / "manifest.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def ctr_entry_count(ctr: dict) -> int:
    stride = int(ctr["hash_stride"])
    hashes = ctr["hash_map"]
    empty = (1 << 64) - 1
    return sum(
        1
        for position in range(0, len(hashes), stride)
        if int(hashes[position]) != empty
    )


def generate(case: Case, corpus: Path) -> None:
    case_dir = corpus / case.name
    case_dir.mkdir(parents=True, exist_ok=True)
    x_train, y_train, held_features, _ = build_data(case)
    model = train(case, x_train, y_train)
    model.save_model(str(case_dir / "model.cbm"))
    document = None
    model_json = None
    if case.json:
        model_json = case_dir / "model.json"
        model.save_model(str(model_json), format="json")
        document = json.loads(model_json.read_text(encoding="utf-8"))
    if case.require_ctr_complexity:
        complexities = [
            len(ctr.get("elements", ()))
            for ctr in document.get("features_info", {}).get("ctrs", ())
        ]
        actual = max(complexities, default=0)
        if actual < case.require_ctr_complexity:
            raise ValueError(
                f"{case.name}: expected a {case.require_ctr_complexity}-feature CTR "
                f"projection, found complexity {actual}"
            )
    if case.min_ctr_entries:
        entries = max(
            (ctr_entry_count(ctr) for ctr in document.get("ctr_data", {}).values()),
            default=0,
        )
        if entries < case.min_ctr_entries:
            raise ValueError(
                f"{case.name}: expected at least {case.min_ctr_entries} CTR entries, "
                f"found {entries}"
            )

    rows = build_rows(case, document, held_features, model.get_borders())
    matrix = np.asarray(rows, dtype=object)
    raw = np.asarray(model.predict(matrix, prediction_type="RawFormulaVal"), dtype=np.float64)
    if raw.ndim == 1:
        raw = raw.reshape(len(rows), 1)
    leaves = np.asarray(model.calc_leaf_indexes(matrix), dtype=np.int64)
    if leaves.ndim == 1:
        leaves = leaves.reshape(len(rows), -1)
    if case.dimension > 1:
        probabilities = np.asarray(
            model.predict(matrix, prediction_type="Probability"), dtype=np.float64
        ).reshape(len(rows), case.dimension)
    elif case.classification:
        probabilities = np.asarray(
            model.predict(matrix, prediction_type="Probability"), dtype=np.float64
        ).reshape(len(rows), 2)[:, 1]
    else:
        probabilities = None

    with (case_dir / "rows.tsv").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write("\t".join(format_value(value) for value in row))
            stream.write("\n")
    with (case_dir / "expected.tsv").open("w", encoding="utf-8") as stream:
        for index, raw_values in enumerate(raw):
            if probabilities is None:
                probability = "-"
            elif case.dimension > 1:
                probability = ",".join(
                    format_float(float(value)) for value in probabilities[index]
                )
            else:
                probability = format_float(float(probabilities[index]))
            stream.write(
                f"{','.join(format_float(float(value)) for value in raw_values)}\t"
                f"{probability}\n"
            )
    with (case_dir / "leaves.tsv").open("w", encoding="utf-8") as stream:
        for row in leaves:
            stream.write("\t".join(str(int(value)) for value in row))
            stream.write("\n")

    tree_count = len(document["oblivious_trees"]) if document is not None else int(model.tree_count_)
    write_manifest(case, case_dir, len(rows), tree_count, model_json)
    print(
        f"{case.name}: {len(rows)} rows, {tree_count} trees, "
        f"{case.flat_features} features ({len(case.cat_cardinality)} categorical, "
        f"{len(case.text_positions)} text)"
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
    parser.add_argument(
        "--output",
        type=Path,
        metavar="DIR",
        help="write all selected cases to DIR instead of their versioned corpus directories",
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
    for case in selected:
        corpus = arguments.output or (CORPUS_V2 if case.loss == "MultiLogloss" else CORPUS)
        corpus = corpus.resolve()
        generate(case, corpus)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
