"""The final pipeline (Section 14.2), shared by the notebook and the application.

`outputs/final_config.json` holds the decisions that earned their place: the
representation, the treatment, its dimension and the balancing step. It is
written before the test partition is scored; the lock written then
(`outputs/TEST_SCORED.lock`) holds its hash, and `checks.py` fails if it changes
afterwards.

fit_final() chooses kNN's hyperparameters with the protocol of Section 8
(artist-disjoint 5-fold cross-validation on the fitting songs), refits on all of
them, and stores the fitted pipeline with the order of its columns.
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

import data
from blocks import block_positions
from config import MODELS, OUTPUTS, SEED
from evaluation import knn_param_grid

CONFIG = OUTPUTS / "final_config.json"
MODEL = MODELS / "final_pipeline.joblib"
NEIGHBOURHOOD = 15          # training songs read around a prediction for its confidence (16.1)


def load_config() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def columns_for(config: dict, song_ids) -> pd.DataFrame:
    return data.representation(config["representation"], song_ids)


def build_pipeline(config: dict, columns: list[str]):
    import run_grid

    positions = block_positions(columns, lambda c: c.split("__")[0])
    pipeline = run_grid.cell_pipeline(positions, config["treatment"], int(config["d"]), cache=False)
    sampler = config.get("sampler")
    if sampler and sampler != "none":
        from imblearn.over_sampling import SMOTE
        from imblearn.under_sampling import RandomUnderSampler

        import run_balancing

        sampler_object = SMOTE(random_state=SEED) if sampler == "SMOTE" else RandomUnderSampler(random_state=SEED)
        pipeline = run_balancing.with_sampler(pipeline, sampler_object)
    return pipeline


def fit_final(save: bool = True) -> dict:
    """Choose the hyperparameters on the fitting songs (artist-disjoint), refit, store."""
    config = load_config()
    rows = data.fit_songs()
    frame = columns_for(config, rows["Audio_Song"])
    columns = list(frame.columns)
    X, y, groups = frame.to_numpy(), data.labels(rows), data.groups(rows)
    search = GridSearchCV(build_pipeline(config, columns), knn_param_grid(), scoring="f1_macro",
                          cv=StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED), n_jobs=-1, refit=True)
    search.fit(X, y, groups=groups)
    bundle = {"pipeline": search.best_estimator_, "columns": columns, "config": config,
              "hyperparameters": search.best_params_, "cv_f1_macro": float(search.best_score_),
              "cv_results": pd.DataFrame(search.cv_results_)[["params", "mean_test_score", "std_test_score"]]}
    if save:
        joblib.dump(bundle, MODEL)
    return bundle


def load_model() -> dict:
    return joblib.load(MODEL)


def predict_frame(bundle: dict, frame: pd.DataFrame) -> pd.DataFrame:
    """Predicted quadrant and the four probabilities, one row per song (columns in stored order)."""
    pipeline = bundle["pipeline"]
    X = frame[bundle["columns"]].to_numpy(dtype=float)
    probabilities = pipeline.predict_proba(X)
    out = pd.DataFrame(probabilities, columns=[f"p_{c}" for c in pipeline.classes_], index=frame.index)
    out.insert(0, "predicted", np.asarray(pipeline.classes_)[probabilities.argmax(axis=1)])
    return out


def neighbourhood(pipeline, X, n: int = NEIGHBOURHOOD) -> np.ndarray:
    """The quadrants of the n training songs nearest to each row, in the space the kNN uses.

    Reads the points stored by the fitted kNN and fits nothing. One row per song, the
    nearest first.
    """
    Z = np.asarray(X, dtype=float)
    for name, step in pipeline.steps[:-1]:
        if name != "sampler":                       # a sampler acts only while fitting
            Z = step.transform(Z)
    knn = pipeline.steps[-1][1]
    index = knn.kneighbors(Z, n_neighbors=n, return_distance=False)
    return np.asarray(knn.classes_)[knn._y[index]]


def confidence(pipeline, X, predicted, n: int = NEIGHBOURHOOD) -> np.ndarray:
    """Share of the n nearest training songs that carry the predicted quadrant.

    The final kNN votes with one neighbour, so its probabilities are 0 or 1 and say
    nothing about how sure the prediction is. A wider neighbourhood does: a song that
    lands inside a region of its predicted class scores near 1, a song that lands
    between classes scores low.
    """
    return (neighbourhood(pipeline, X, n) == np.asarray(predicted)[:, None]).mean(axis=1)
