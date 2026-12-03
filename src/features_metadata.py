"""Section 10.1 / 16.4 — engineered metadata features.

Only fields that would exist for a song that is **not yet in any catalogue**
(Section 16.4). Everything AllMusic-specific is excluded: Moods, MoodsAll,
Genres, Styles, Themes, Relevance, Appearances, AllMusic Id, Sample.

Every value here is a number. A missing value is NaN, so an imputer inside the
pipeline can fill it.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

DOCUMENTATION = [
    ("metadata", "duration_sec", "track duration in seconds, after the unit rules of Section 4", "arousal"),
    ("metadata", "duration_missing", "1 when the duration is missing after cleaning", "neither"),
    ("metadata", "year", "release year parsed from Year (YYYY-MM-DD, DD/MM/YYYY, YYYY-??-??)", "valence"),
    ("metadata", "year_missing", "1 when the release year is missing after cleaning", "neither"),
    ("metadata", "is_old_extraction", "1 when the row came from the old AllMusic collection run", "neither"),
    ("metadata", "title_words", "number of words in the title", "neither"),
    ("metadata", "title_chars", "number of characters in the title", "neither"),
    ("metadata", "artist_song_count", "number of songs this artist has in the training table", "neither"),
    ("metadata", "title_has_parenthesis", "1 when the title carries a parenthetical suffix (remaster, live, edit)", "neither"),
    ("metadata", "title_has_feature", "1 when the title credits a featured artist", "neither"),
]


def metadata_features(record: dict, artist_counts: dict[str, int] | None = None) -> dict:
    """One row of the cleaned metadata table -> numbers the app can also compute."""
    get = record.get

    duration = pd.to_numeric(get("Duration"), errors="coerce")
    year = pd.to_numeric(get("year"), errors="coerce")
    if pd.isna(year):
        year = pd.to_numeric(get("actual_year"), errors="coerce")

    title = str(get("Title") or "")
    artist = str(get("Artist") or "").strip().lower()

    return {
        "duration_sec": float(duration) if pd.notna(duration) else float("nan"),
        "duration_missing": float(pd.isna(duration)),
        "year": float(year) if pd.notna(year) else float("nan"),
        "year_missing": float(pd.isna(year)),
        "is_old_extraction": float(str(get("AllMusic Extraction Date") or "").strip().lower() == "old"),
        "title_words": float(len(title.split())),
        "title_chars": float(len(title)),
        "artist_song_count": float((artist_counts or {}).get(artist, 1)),
        "title_has_parenthesis": float(bool(re.search(r"[\(\[]", title))),
        "title_has_feature": float(bool(re.search(r"\b(feat|featuring|ft)\b", title, re.IGNORECASE))),
    }


def feature_names() -> list[str]:
    return [name for _, name, _, _ in DOCUMENTATION]


def augment(frame: pd.DataFrame) -> pd.DataFrame:
    """Build the metadata block for a whole frame, with artist counts from train only."""
    counts: dict[str, int] = {}
    if "split" in frame.columns:
        train = frame[frame["split"] == "train"]
        counts = train["Artist"].astype(str).str.strip().str.lower().value_counts().to_dict()
    rows = [metadata_features(record, counts) for record in frame.to_dict(orient="records")]
    return pd.DataFrame(rows, index=frame.index)
