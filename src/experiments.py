"""Running and recording the conditions of the five experiments.

A condition (brief, Section 7) is the best a pipeline achieves: its
hyperparameters are chosen inside each outer fold, on the training part of that
fold, over the same grid for every condition, and the chosen model is scored on
the held-out part. `evaluation.nested_cv` does that; this module records every
condition in one log, so that the tables of Sections 9, 12, 13 and 14.1 are read
from the log and never typed by hand.

All conditions of one protocol use the same outer folds (same seed, same groups),
so two conditions can be compared fold by fold with the corrected resampled
t-test of Nadeau and Bengio (Lecture 13).
"""

from __future__ import annotations

import json
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from config import ROOT, TABLES_OUT
from evaluation import knn_param_grid, nested_cv

LOG = TABLES_OUT / "experiments_log.csv"


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def _mode(values: list) -> object:
    return Counter(values).most_common(1)[0][0]


def run_condition(experiment: str, condition: str, pipeline, X, y, groups=None, scheme: str = "artist",
                  param_grid: dict | None = None, notes: str = "", log: bool = True, n_jobs: int = -1) -> dict:
    """Nested CV of one condition; returns a summary and appends it to the log."""
    started = time.time()
    # A pipeline with a transformer cache runs its grid search in one process: parallel workers
    # writing the same cache entry fail on Windows, and the cache already removes the repeated fits.
    if getattr(pipeline, "memory", None) is not None:
        n_jobs = 1
    # Stratified folds ignore groups; passing them would only raise a warning.
    folds, _, oof = nested_cv(pipeline, X, y, groups=groups if scheme == "artist" else None, scheme=scheme,
                                    param_grid=param_grid or knn_param_grid(), n_jobs=n_jobs)
    seconds = time.time() - started
    params = folds["best_params"].tolist()
    k_values = [p.get("kneighborsclassifier__n_neighbors") for p in params]
    record = {
        "experiment": experiment, "condition": condition, "scheme": scheme,
        "n_songs": len(y), "n_features": int(np.asarray(X).shape[1]) if hasattr(X, "shape") else None,
        "f1_macro_mean": float(folds["f1_macro"].mean()), "f1_macro_sd": float(folds["f1_macro"].std(ddof=1)),
        "accuracy_mean": float(folds["accuracy"].mean()), "accuracy_sd": float(folds["accuracy"].std(ddof=1)),
        "k_per_fold": json.dumps(k_values),
        "metric_mode": _mode([p.get("kneighborsclassifier__metric") for p in params]),
        "weights_mode": _mode([p.get("kneighborsclassifier__weights") for p in params]),
        "k_mode": _mode(k_values),
        "fold_f1": json.dumps([round(v, 6) for v in folds["f1_macro"]]),
        "fold_accuracy": json.dumps([round(v, 6) for v in folds["accuracy"]]),
        "seconds": round(seconds, 1), "notes": notes, "commit": _commit(),
        "timestamp": pd.Timestamp.now().isoformat(timespec="seconds"),
    }
    if log:
        _append(record)
    record["oof"] = oof
    record["folds"] = folds
    return record


class _LogLock:
    """An exclusive lock file, so two processes never rewrite the log at the same time."""

    path = LOG.with_suffix(".lock")

    def __enter__(self):
        import os

        for _ in range(600):                        # up to two minutes
            try:
                self.handle = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                return self
            except (FileExistsError, PermissionError):  # Windows: a lock being deleted refuses access
                try:
                    if time.time() - self.path.stat().st_mtime > 300:   # left behind by a killed process
                        self.path.unlink(missing_ok=True)
                except FileNotFoundError:           # released between the two calls: try again at once
                    continue
                time.sleep(0.2)
        raise TimeoutError(f"could not lock {LOG}")

    def __exit__(self, *_):
        import os

        os.close(self.handle)
        self.path.unlink(missing_ok=True)


def _read_log_file() -> pd.DataFrame:
    """The log, or an empty frame when it does not exist or was left empty by a killed run."""
    if not LOG.is_file():
        return pd.DataFrame()
    try:
        return pd.read_csv(LOG)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _append(record: dict) -> None:
    """Add one condition to the log, replacing an earlier run of the same condition."""
    frame = pd.DataFrame([{k: v for k, v in record.items() if k not in ("oof", "folds")}])
    with _LogLock():
        previous = _read_log_file()
        if not previous.empty and {"experiment", "condition", "scheme"}.issubset(previous.columns):
            previous = previous[~((previous["experiment"] == record["experiment"])
                                  & (previous["condition"] == record["condition"])
                                  & (previous["scheme"] == record["scheme"]))]
            frame = pd.concat([previous, frame], ignore_index=True)
        # Write a copy, then swap it in: a failed write (a full disk) leaves the old log whole.
        partial = LOG.with_name(LOG.name + ".partial")
        frame.to_csv(partial, index=False)
        partial.replace(LOG)


def log_external(experiment: str, condition: str, folds: pd.DataFrame, n_songs: int, n_features: int,
                 seconds: float, notes: str = "") -> dict:
    """Log a condition scored outside run_condition (the ceiling of Section 13), in the same format.

    `folds` has one row per outer fold with f1_macro, accuracy, k, metric and weights.
    """
    record = {
        "experiment": experiment, "condition": condition, "scheme": "artist", "n_songs": n_songs,
        "n_features": n_features,
        "f1_macro_mean": float(folds["f1_macro"].mean()), "f1_macro_sd": float(folds["f1_macro"].std(ddof=1)),
        "accuracy_mean": float(folds["accuracy"].mean()), "accuracy_sd": float(folds["accuracy"].std(ddof=1)),
        "k_per_fold": json.dumps([int(k) for k in folds["k"]]), "metric_mode": _mode(list(folds["metric"])),
        "weights_mode": _mode(list(folds["weights"])), "k_mode": _mode([int(k) for k in folds["k"]]),
        "fold_f1": json.dumps([round(v, 6) for v in folds["f1_macro"]]),
        "fold_accuracy": json.dumps([round(v, 6) for v in folds["accuracy"]]),
        "seconds": round(seconds, 1), "notes": notes, "commit": _commit(),
        "timestamp": pd.Timestamp.now().isoformat(timespec="seconds"),
    }
    _append(record)
    return record


def read_log() -> pd.DataFrame:
    return _read_log_file()


def corrected_t(scores_a, scores_b, n_train: int, n_test: int) -> dict:
    """Nadeau–Bengio corrected resampled t-test on paired fold scores (Lecture 13, slides 7 and 10).

    The fold scores share most of their training songs, so the plain paired
    t-test underestimates the variance; the correction adds n_test / n_train.
    """
    a, b = np.asarray(scores_a, float), np.asarray(scores_b, float)
    d = a - b
    k = len(d)
    variance = d.var(ddof=1) * (1 / k + n_test / n_train)
    t = d.mean() / np.sqrt(variance) if variance > 0 else np.inf * np.sign(d.mean())
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    half = stats.t.ppf(0.975, df=k - 1) * np.sqrt(variance)
    return {"difference": float(d.mean()), "low": float(d.mean() - half), "high": float(d.mean() + half),
            "t": float(t), "p": float(p)}


def compare(log: pd.DataFrame, experiment_a: str, condition_a: str, experiment_b: str, condition_b: str,
            scheme: str = "artist", n_splits: int = 5) -> dict:
    """Paired, corrected comparison of two logged conditions of the same protocol."""
    row_a = log[(log["experiment"] == experiment_a) & (log["condition"] == condition_a) & (log["scheme"] == scheme)].iloc[-1]
    row_b = log[(log["experiment"] == experiment_b) & (log["condition"] == condition_b) & (log["scheme"] == scheme)].iloc[-1]
    n = int(row_a["n_songs"])
    result = corrected_t(json.loads(row_a["fold_f1"]), json.loads(row_b["fold_f1"]),
                         n_train=n * (n_splits - 1) // n_splits, n_test=n // n_splits)
    result.update({"A": condition_a, "B": condition_b, "score_A": row_a["f1_macro_mean"], "score_B": row_b["f1_macro_mean"]})
    return result


def score_by_k(pipeline, X, y, groups, scheme: str, ks=range(1, 32, 2), metric: str = "euclidean",
               weights: str = "uniform") -> pd.DataFrame:
    """Outer-fold macro F1 for each k, the other hyperparameters fixed (for the score-against-k plots)."""
    from sklearn.base import clone
    from sklearn.metrics import f1_score

    from evaluation import make_outer_cv

    y = np.asarray(y)
    groups_arr = None if groups is None else np.asarray(groups)
    outer = make_outer_cv(scheme, y, groups_arr)
    splits = list(outer.split(X, y, groups_arr)) if groups_arr is not None else list(outer.split(X, y))
    rows = []
    for k in ks:
        scores = []
        for train_idx, test_idx in splits:
            model = clone(pipeline).set_params(kneighborsclassifier__n_neighbors=k,
                                               kneighborsclassifier__metric=metric,
                                               kneighborsclassifier__weights=weights)
            model.fit(X[train_idx] if not hasattr(X, "iloc") else X.iloc[train_idx], y[train_idx])
            predicted = model.predict(X[test_idx] if not hasattr(X, "iloc") else X.iloc[test_idx])
            scores.append(f1_score(y[test_idx], predicted, average="macro"))
        rows.append({"k": k, "f1_macro_mean": float(np.mean(scores)), "f1_macro_sd": float(np.std(scores, ddof=1))})
    return pd.DataFrame(rows)
