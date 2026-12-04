"""Experiment 5 (Section 13): class balancing on the cell chosen in Section 12.

Four conditions, all scored on the same artist-disjoint outer folds of the 910
fitting songs, with kNN tuned inside every fold:

    untreated   the chosen cell as it is
    SMOTE       synthetic minority songs, made in the reduced space just before kNN
    RUS         random undersampling of the larger classes, at the same place
    ceiling     the training part of every fold gets back the Q2 and Q4 songs the
                subsampling removed (from merge_original/, cleaned by the same rules);
                nothing is added to the held-out part, and a restored song enters a
                training part only if its artist is not in that fold's held-out part

The resampling is a step of an imbalanced-learn pipeline, so it runs on the
training part of each fold only, after scaling and reduction (Lecture 12, rule 5).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

import cleaning
import data
import features_metadata
from config import AUDIO_DIR, LYRICS_DIR, ORIGINAL_METADATA_CSV, QUADRANTS, SEED, TABLES_OUT
from evaluation import knn_param_grid, make_outer_cv


def with_sampler(pipeline, sampler):
    """The same cell with a resampling step just before kNN (imbalanced-learn pipeline)."""
    from imblearn.pipeline import Pipeline as ImbPipeline

    steps = list(pipeline.steps)
    return ImbPipeline(steps[:-1] + [("sampler", sampler), steps[-1]], memory=pipeline.memory)


def restored_rows() -> pd.DataFrame:
    """The songs removed by the subsampling, from the published table, cleaned like the rest.

    A restored song whose audio file is byte-identical to one of the 1323 songs of
    the dataset is left out, so no copy of a held-out song can reach a training part.
    """
    restored_ids = set(pd.read_csv(TABLES_OUT / "restored_manifest.csv", dtype=str)["song_id"])
    original = pd.read_csv(ORIGINAL_METADATA_CSV, dtype=str, keep_default_na=False).drop_duplicates()
    original = original[original["Audio_Song"].isin(restored_ids)].reset_index(drop=True)
    frame = original.assign(split="restored", artist_key=original["Artist"].map(cleaning.canonical_artist))
    masks = cleaning.rule_masks(frame)
    clean = cleaning.apply_rules(frame, masks)

    table = data.clean_table()
    kept_audio = {cleaning.file_hash(cleaning.media_path(AUDIO_DIR, s, ".mp3")) for s in table["Audio_Song"]}
    kept_lyrics = {cleaning.file_hash(cleaning.media_path(LYRICS_DIR, s, ".txt")) for s in table["Lyric_Song"]}
    restored_audio = clean["Audio_Song"].map(lambda s: cleaning.file_hash(cleaning.media_path(AUDIO_DIR, s, ".mp3")))
    restored_lyrics = clean["Lyric_Song"].map(lambda s: cleaning.file_hash(cleaning.media_path(LYRICS_DIR, s, ".txt")))
    copies = restored_audio.isin(kept_audio) | restored_lyrics.isin(kept_lyrics)
    clean = clean[~copies].reset_index(drop=True)

    # A restored recording listed twice, or two restored rows sharing one lyric file.
    audio = clean["Audio_Song"].map(lambda s: cleaning.file_hash(cleaning.media_path(AUDIO_DIR, s, ".mp3")))
    lyric = clean["Lyric_Song"].map(lambda s: cleaning.file_hash(cleaning.media_path(LYRICS_DIR, s, ".txt")))
    repeated = (audio.duplicated() & (audio != "")) | (lyric.duplicated() & (lyric != ""))
    clean = clean[~repeated].reset_index(drop=True)
    clean.attrs["copies_removed"] = int(copies.sum()) + int(repeated.sum())
    return clean


def restored_matrix(restored: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """The same columns as the fitting songs, for the restored songs."""
    ids = restored["Audio_Song"]
    blocks = []
    for column_block in dict.fromkeys(c.split("__")[0] for c in columns):
        kind = "engineered" if column_block.startswith("e_") else "learned"
        domain = column_block[2:]
        if kind == "engineered" and domain == "metadata":
            frame = features_metadata.augment(restored)
            frame.index = ids.to_numpy()
            frame.columns = [f"e_metadata__{c}" for c in frame.columns]
        else:
            frame = data.block(kind, domain, ids)
        blocks.append(frame)
    return pd.concat(blocks, axis=1)[columns].to_numpy()


def ceiling_cv(pipeline, X, y, groups, X_extra, y_extra, groups_extra, n_splits: int = 5) -> dict:
    """Nested artist-disjoint CV where only the training part of each fold is enlarged."""
    outer = make_outer_cv("artist", y, groups, n_splits=n_splits)
    inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    started = time.time()
    oof = np.empty(len(y), dtype=object)
    folds = []
    for fold, (train, held) in enumerate(outer.split(X, y, groups), start=1):
        held_artists = set(groups[held])
        allowed = np.array([a not in held_artists for a in groups_extra])
        X_fit = np.vstack([X[train], X_extra[allowed]])
        y_fit = np.concatenate([y[train], y_extra[allowed]])
        g_fit = np.concatenate([groups[train], groups_extra[allowed]])
        # one process when the pipeline caches its transformers (parallel writers fail on Windows)
        jobs = 1 if getattr(pipeline, "memory", None) is not None else -1
        search = GridSearchCV(clone(pipeline), knn_param_grid(), scoring="f1_macro", cv=inner, n_jobs=jobs)
        search.fit(X_fit, y_fit, groups=g_fit)
        predicted = search.predict(X[held])
        oof[held] = predicted
        folds.append({"fold": fold, "f1_macro": f1_score(y[held], predicted, average="macro"),
                      "accuracy": accuracy_score(y[held], predicted), "restored_added": int(allowed.sum()),
                      "k": search.best_params_["kneighborsclassifier__n_neighbors"],
                      "metric": search.best_params_["kneighborsclassifier__metric"],
                      "weights": search.best_params_["kneighborsclassifier__weights"]})
    folds = pd.DataFrame(folds)
    return {"folds": folds, "oof": oof, "seconds": time.time() - started}


def per_class_recall(y, predicted) -> dict:
    values = recall_score(y, predicted, labels=list(QUADRANTS), average=None, zero_division=0)
    return dict(zip(QUADRANTS, values))
