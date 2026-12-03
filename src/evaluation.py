"""Reusable evaluation protocol for the ECAC project.

The project fixes kNN. Every condition is evaluated the same way:

- outer 5-fold cross-validation, stratified by class or grouped by artist;
- inside each outer training fold, a GridSearchCV chooses k, distance and weights;
- the score is macro F1 (mean over outer folds, with the spread) and accuracy;
- nothing is ever fitted on the test partition.

This module deliberately writes the outer loop by hand, so the protocol is visible
and auditable instead of hidden inside a library call.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold, StratifiedKFold

from config import QUADRANTS, SEED


def knn_param_grid() -> dict:
    """The project grid: odd k from 1 to 31, two distances, two weightings."""
    return {
        "kneighborsclassifier__n_neighbors": list(range(1, 32, 2)),
        "kneighborsclassifier__metric": ["euclidean", "manhattan"],
        "kneighborsclassifier__weights": ["uniform", "distance"],
    }


def make_outer_cv(scheme: str, y: Sequence, groups: Sequence | None = None, n_splits: int = 5, seed: int = SEED):
    """Return an outer splitter. scheme is 'stratified' or 'artist'."""
    if scheme == "stratified":
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    if scheme == "artist":
        if groups is None:
            raise ValueError("groups are required for the artist-disjoint scheme")
        try:
            return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        except ValueError:
            return GroupKFold(n_splits=n_splits)
    raise ValueError("scheme must be 'stratified' or 'artist'")


def make_inner_cv(scheme: str, n_splits: int = 3, seed: int = SEED):
    """Inner loop: only chooses hyperparameters; it never scores the outer test fold."""
    if scheme == "stratified":
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    if scheme == "artist":
        return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    raise ValueError("scheme must be 'stratified' or 'artist'")


@dataclass
class FoldResult:
    fold: int
    f1_macro: float
    accuracy: float
    best_params: dict
    n_train: int
    n_test: int


def nested_cv(
    estimator,
    X,
    y: Sequence,
    groups: Sequence | None = None,
    scheme: str = "stratified",
    n_splits: int = 5,
    inner_splits: int = 3,
    seed: int = SEED,
    param_grid: dict | None = None,
    n_jobs: int = -1,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Run nested CV and return (fold table, summary table, out-of-fold predictions).

    The estimator is cloned for every outer fold. The inner GridSearchCV is fitted
    only on the outer training rows; the outer test rows are touched once, by predict.
    """
    y = np.asarray(y)
    groups_arr = None if groups is None else np.asarray(groups)
    outer = make_outer_cv(scheme, y, groups_arr, n_splits=n_splits, seed=seed)
    inner = make_inner_cv(scheme, n_splits=inner_splits, seed=seed)
    grid = param_grid or knn_param_grid()

    rows: list[FoldResult] = []
    oof = np.empty(len(y), dtype=object)
    splits = list(outer.split(X, y, groups_arr)) if groups_arr is not None else list(outer.split(X, y))
    for fold, (train_idx, test_idx) in enumerate(splits, start=1):
        est = clone(estimator)
        search = GridSearchCV(
            est,
            grid,
            scoring="f1_macro",
            cv=inner,
            n_jobs=n_jobs,
            refit=True,
            error_score="raise",
        )
        fit_params = {"groups": groups_arr[train_idx]} if groups_arr is not None else {}
        search.fit(_take(X, train_idx), y[train_idx], **fit_params)
        pred = search.predict(_take(X, test_idx))
        oof[test_idx] = pred
        rows.append(
            FoldResult(
                fold=fold,
                f1_macro=float(f1_score(y[test_idx], pred, labels=QUADRANTS, average="macro", zero_division=0)),
                accuracy=float(accuracy_score(y[test_idx], pred)),
                best_params={k: v for k, v in search.best_params_.items()},
                n_train=len(train_idx),
                n_test=len(test_idx),
            )
        )

    folds = pd.DataFrame([r.__dict__ for r in rows])
    summary = pd.DataFrame(
        {
            "scheme": [scheme],
            "n_splits": [n_splits],
            "f1_macro_mean": [folds["f1_macro"].mean()],
            "f1_macro_std": [folds["f1_macro"].std(ddof=1)],
            "accuracy_mean": [folds["accuracy"].mean()],
            "accuracy_std": [folds["accuracy"].std(ddof=1)],
        }
    )
    return folds, summary, oof


def _take(X, idx):
    if hasattr(X, "iloc"):
        return X.iloc[idx]
    return X[idx]


def bootstrap_metric(
    y_true: Sequence,
    y_pred: Sequence,
    metric: str = "f1_macro",
    n_boot: int = 2000,
    seed: int = SEED,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Percentile bootstrap for a fixed model's predictions. Returns (point, low, high)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        scores[b] = _score(y_true[idx], y_pred[idx], metric)
    return (
        float(_score(y_true, y_pred, metric)),
        float(np.quantile(scores, alpha / 2)),
        float(np.quantile(scores, 1 - alpha / 2)),
    )


def _score(y_true, y_pred, metric: str) -> float:
    if metric == "f1_macro":
        return float(f1_score(y_true, y_pred, labels=QUADRANTS, average="macro", zero_division=0))
    if metric == "accuracy":
        return float(accuracy_score(y_true, y_pred))
    raise ValueError(f"unknown metric: {metric}")


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion (better than the normal approximation)."""
    if n <= 0:
        raise ValueError("n must be positive")
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(centre - half), float(centre + half)


def build_artist_groups(artists, splits=None) -> np.ndarray:
    """Canonical artist key: lower case, punctuation removed, whitespace collapsed.

    Two spellings of the same artist must land in the same GroupKFold group
    (Section 4.1.5). The canonical key is used for grouping only; `Artist` is
    never a feature.
    """
    import re as _re

    def canon(value) -> str:
        text = str(value).lower()
        text = _re.sub(r"[^a-z0-9 ]", "", text)
        text = _re.sub(r"\s+", " ", text).strip()
        return text or "__unknown__"

    return np.array([canon(value) for value in artists], dtype=object)


def assert_test_lock(manifest: pd.DataFrame, test_ids: Iterable[str]) -> None:
    """Fail loudly if a test song ever appears in the training rows."""
    test_ids = set(map(str, test_ids))
    train_ids = set(map(str, manifest.loc[manifest["split"] == "train", "song_id"]))
    overlap = test_ids & train_ids
    if overlap:
        raise AssertionError(f"TEST LOCK VIOLATED: {sorted(overlap)[:5]}")
    if len(test_ids) != 409:
        raise AssertionError(f"expected 409 test ids, got {len(test_ids)}")
