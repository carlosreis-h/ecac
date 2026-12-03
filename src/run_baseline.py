"""Sections 7 and 8 — baseline and validation protocol.

Section 7.1: the simplest pipeline that runs end to end — the numeric columns of
metadata.csv as read, median imputation, no scaling, kNN, five-fold stratified
cross-validation on the 914 training songs.

Section 7.2: the same pipeline with k = 5 and with k chosen properly (nested).
Section 8: the same pipeline scored stratified and artist-disjoint.

Run:

    python src/run_baseline.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from config import BASELINE_NUMERIC, METADATA_CSV, QUADRANTS, SEED, TABLES_OUT, TEST_CSV
from evaluation import bootstrap_metric, build_artist_groups, make_outer_cv, nested_cv


def _baseline_frame() -> pd.DataFrame:
    raw = pd.read_csv(METADATA_CSV)
    raw = raw.drop_duplicates(subset=["Audio_Song"], keep="first")
    test_ids = set(pd.read_csv(TEST_CSV)["Audio_Song"].astype(str))
    train = raw[~raw["Audio_Song"].astype(str).isin(test_ids)].reset_index(drop=True)
    columns = [c for c in BASELINE_NUMERIC if c in train.columns]
    return train, train[columns].apply(pd.to_numeric, errors="coerce"), train["Quadrant"].to_numpy(), columns


def main() -> None:
    train, X, y, columns = _baseline_frame()
    groups = build_artist_groups(train["Artist"], train["split"] if "split" in train else None)
    print(f"training songs: {len(train)}  features: {columns}")
    print(f"class counts: {dict(zip(*np.unique(y, return_counts=True)))}")
    print(f"artists (canonical): {len(set(groups))}")

    # --- 7.2 with k frozen at 5 ------------------------------------------
    fixed = Pipeline([("imputer", SimpleImputer(strategy="median")), ("kneighborsclassifier", KNeighborsClassifier(n_neighbors=5))])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    frozen = cross_validate(fixed, X, y, cv=cv, scoring=["f1_macro", "accuracy"], n_jobs=-1)
    print("\n--- 7.1/7.2 baseline with k = 5 (5-fold stratified) ---")
    print(f"macro F1 {frozen['test_f1_macro'].mean():.4f} +- {frozen['test_f1_macro'].std(ddof=1):.4f}")
    print(f"accuracy {frozen['test_accuracy'].mean():.4f} +- {frozen['test_accuracy'].std(ddof=1):.4f}")

    # --- 7.2 with k chosen inside each fold ------------------------------
    grid = {
        "kneighborsclassifier__n_neighbors": list(range(1, 32, 2)),
        "kneighborsclassifier__metric": ["euclidean", "manhattan"],
        "kneighborsclassifier__weights": ["uniform", "distance"],
    }

    print("\n--- 7.2/8 baseline, stratified, nested (k, distance, weights chosen inside) ---")
    folds_strat, summary_strat, oof_strat = nested_cv(fixed, X, y, scheme="stratified", n_splits=5, inner_splits=5)
    print(summary_strat.round(4).to_string(index=False))
    print(folds_strat[["fold", "f1_macro", "accuracy", "best_params"]].to_string(index=False))

    print("\n--- 8 baseline, artist-disjoint, nested ---")
    folds_artist, summary_artist, oof_artist = nested_cv(
        fixed, X, y, groups=groups, scheme="artist", n_splits=5, inner_splits=5
    )
    print(summary_artist.round(4).to_string(index=False))
    print(folds_artist[["fold", "f1_macro", "accuracy", "best_params"]].to_string(index=False))

    gap = summary_strat["f1_macro_mean"].iloc[0] - summary_artist["f1_macro_mean"].iloc[0]
    print(f"\n--- 8.1 gap (stratified - artist) ---\nmacro F1 gap: {gap:+.4f}")

    # --- majority baseline and a chance reference -------------------------
    majority = pd.Series(y).value_counts().idxmax()
    majority_pred = np.full(len(y), majority)
    from sklearn.metrics import accuracy_score, f1_score

    print("\n--- 5.3 majority-class baseline ---")
    print(f"majority class {majority}: accuracy {accuracy_score(y, majority_pred):.4f}  "
          f"macro F1 {f1_score(y, majority_pred, labels=QUADRANTS, average='macro', zero_division=0):.4f}")

    # --- intervals for the honest estimate -------------------------------
    point, low, high = bootstrap_metric(y, oof_artist, metric="f1_macro", n_boot=2000)
    print(f"\nartist-disjoint out-of-fold macro F1 {point:.4f}  95% bootstrap [{low:.4f}, {high:.4f}]")

    result = {
        "training_songs": int(len(train)),
        "features": columns,
        "k_fixed_5": {
            "f1_macro_mean": float(frozen["test_f1_macro"].mean()),
            "f1_macro_std": float(frozen["test_f1_macro"].std(ddof=1)),
            "accuracy_mean": float(frozen["test_accuracy"].mean()),
            "accuracy_std": float(frozen["test_accuracy"].std(ddof=1)),
        },
        "nested_stratified": summary_strat.iloc[0].to_dict(),
        "nested_artist": summary_artist.iloc[0].to_dict(),
        "gap_f1_macro": float(gap),
        "majority": {
            "class": str(majority),
            "accuracy": float(accuracy_score(y, majority_pred)),
            "f1_macro": float(f1_score(y, majority_pred, labels=QUADRANTS, average="macro", zero_division=0)),
        },
        "artist_disjoint_oof": {"f1_macro": point, "low": low, "high": high},
    }
    with open(TABLES_OUT / "section7_8_baseline.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, default=str)

    folds_strat.to_csv(TABLES_OUT / "section7_stratified_folds.csv", index=False)
    folds_artist.to_csv(TABLES_OUT / "section8_artist_folds.csv", index=False)
    print(f"\nwrote {TABLES_OUT / 'section7_8_baseline.json'}")


if __name__ == "__main__":
    main()
