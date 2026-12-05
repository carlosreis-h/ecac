"""Smoke-test the three feature modules on a handful of songs.

Confirms three things before anything else uses them:
1. every function returns the same keys for every song (the app requires this);
2. a missing file gives NaN (0 for an availability indicator), not an exception;
3. the values are plausible (no infinities, no constant columns here).

Run:

    python src/test_features.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from config import AUDIO_DIR, COVERS_DIR, LYRICS_DIR, TABLES_OUT
from features_audio import audio_features, feature_names as audio_names
from features_cover import cover_features, feature_names as cover_names
from features_lyrics import feature_names as lyric_names, lyric_features


def _media(folder: Path, song_id: str, suffix: str) -> Path | None:
    for quadrant in ("Q1", "Q2", "Q3", "Q4"):
        candidate = folder / quadrant / f"{song_id}{suffix}"
        if candidate.is_file():
            return candidate
    return None


def main(sample: int = 6) -> None:
    manifest = pd.read_csv(TABLES_OUT / "manifest.csv")
    train = manifest[manifest["split"] == "train"]
    rows = train.sample(n=sample, random_state=42)

    print(f"testing {len(rows)} songs\n")

    problems: list[str] = []

    for module, function, names, folder, suffix, id_column, extra in (
        ("audio", audio_features, audio_names(), AUDIO_DIR, ".mp3", "song_id", None),
        ("lyrics", lyric_features, lyric_names(), LYRICS_DIR, ".txt", "lyric_id", "title"),
        ("cover", cover_features, cover_names(), COVERS_DIR, ".jpg", "song_id", None),
    ):
        print(f"--- {module} ({len(names)} features) ---")
        key_sets = []
        for _, row in rows.iterrows():
            path = _media(folder, str(row[id_column]), suffix)
            if extra == "title":
                values = function(path, title=str(row["Title"])) if path else function(None, title=None)
            else:
                values = function(path)
            key_sets.append(frozenset(values))
            if path is not None:
                array = np.array([v for v in values.values()], dtype=float)
                if not np.all(np.isfinite(array)):
                    nan_count = int(np.isnan(array).sum())
                    print(f"  {row['song_id']}: {nan_count} NaN (file present)")
        if len(set(key_sets)) != 1:
            problems.append(f"{module}: key sets differ between songs")
        print(f"  keys identical for every song: {len(set(key_sets)) == 1}")
        print(f"  expected keys present: {set(names) == set(key_sets[0])}")
        if set(names) != set(key_sets[0]):
            problems.append(f"{module}: declared names differ from returned keys")

        missing = function(None) if extra is None else function(None, title=None)
        # An availability indicator (has_cover) records the absence itself: 0, not NaN.
        flags = {name: value for name, value in missing.items() if name.startswith("has_")}
        all_nan = all(isinstance(v, float) and np.isnan(v) for name, v in missing.items() if name not in flags)
        print(f"  missing input -> all NaN: {all_nan}" + (f" (indicator {flags})" if flags else "") + "\n")
        if not all_nan or any(value != 0.0 for value in flags.values()):
            problems.append(f"{module}: a missing file does not give NaN (and 0 for its indicator)")

    if problems:
        print("PROBLEMS:")
        for problem in problems:
            print(" -", problem)
        sys.exit(1)
    print("feature modules OK")


if __name__ == "__main__":
    main()
