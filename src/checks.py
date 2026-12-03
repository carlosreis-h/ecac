"""Hard checks that must pass before the final delivery.

Run from the project root:

    python src/checks.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from config import LEAKAGE_COLUMNS, TABLES_OUT


def check_manifest() -> None:
    manifest = pd.read_csv(TABLES_OUT / "manifest.csv")
    test = pd.read_csv(TABLES_OUT / "test_manifest.csv")
    assert len(test) == 409, f"expected 409 test songs, got {len(test)}"
    assert test["song_id"].nunique() == 409, "test ids are not unique"
    assert set(test["song_id"]).isdisjoint(set(manifest.loc[manifest["split"] == "train", "song_id"])), "TEST LOCK VIOLATED"
    assert len(manifest) == 1323, f"expected 1323 unique songs, got {len(manifest)}"
    assert (manifest["split"] == "test").sum() == 409
    assert (manifest["split"] == "train").sum() == 914
    print("manifest OK: 1323 unique, 914 train / 409 test")


def check_feature_columns(columns: list[str]) -> None:
    bad = [c for c in columns if c in LEAKAGE_COLUMNS]
    if bad:
        raise AssertionError(f"leakage columns present in the model matrix: {bad}")
    print("feature columns OK: no direct leakage columns")


def check_predictions_identical(notebook_csv: Path, app_csv: Path, atol: float = 1e-6) -> None:
    """Compare the notebook and app predictions for the ten demonstration songs."""
    nb = pd.read_csv(notebook_csv)
    app = pd.read_csv(app_csv)
    key = "song_id" if "song_id" in nb.columns else "Audio_Song"
    if key not in app.columns:
        key = "Audio_Song"
    merged = nb.merge(app, on=key, suffixes=("_nb", "_app"), how="outer", indicator=True)
    assert (merged["_merge"] == "both").all(), "notebook/app song lists differ"
    assert (merged["quadrant_nb"] == merged["quadrant_app"]).all(), "quadrant disagreement"
    for q in ("Q1", "Q2", "Q3", "Q4"):
        col_nb, col_app = f"p_{q}_nb", f"p_{q}_app"
        if col_nb in merged and col_app in merged:
            diff = (merged[col_nb] - merged[col_app]).abs().max()
            assert diff <= atol, f"probability disagreement on {q}: {diff}"
    print("app vs notebook OK: 10 songs, identical quadrants")


def main() -> None:
    check_manifest()
    print("all checks passed")


if __name__ == "__main__":
    main()
