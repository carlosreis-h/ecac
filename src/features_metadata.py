"""Section 10.1 / 16.4 — engineered metadata features.

Only fields that would exist for a song that is **not yet in any catalogue**
(Section 16.4): the duration, the release date and the title. Everything that
AllMusic or the MERGE authors added is excluded: Moods, MoodsAll, Genres,
Styles, Themes, Relevance, Appearances, AllMusic Id, Sample, the extraction
date, and ActualYear / LowestYear (catalogue years, not the release date).

Nothing here is estimated from the data. An earlier draft counted the songs of
each artist in the training table; that count is a statistic of the training
songs, so computed once outside the folds it leaks the held-out fold, and it
also lets the model recognise the artist. It was removed.

Every value is a number. A missing value is NaN, so the imputer inside the
pipeline fills it, and the *_missing indicator keeps the absence visible
(Lecture 3, rule 6).
"""

from __future__ import annotations

import re

import pandas as pd

DOCUMENTATION = [
    ("metadata", "duration_sec", "track duration in seconds, after the unit rules of Section 4", "arousal"),
    ("metadata", "duration_missing", "1 when the duration is missing after cleaning (MNAR, Section 4.2)", "neither"),
    ("metadata", "year", "release year parsed from Year (YYYY-MM-DD, DD/MM/YYYY, YYYY-??-??)", "valence"),
    ("metadata", "year_missing", "1 when the release year is missing after cleaning", "neither"),
    ("metadata", "title_words", "number of words in the title", "neither"),
    ("metadata", "title_chars", "number of characters in the title", "neither"),
    ("metadata", "title_has_parenthesis", "1 when the title carries a parenthetical suffix (remaster, live, edit)", "neither"),
]
# A "featuring" flag was tried and dropped: it is 0 for all 1323 songs.


def metadata_features(record: dict) -> dict:
    """One row of the cleaned metadata table -> numbers the app can also compute."""
    get = record.get

    duration = pd.to_numeric(get("duration_sec"), errors="coerce")
    year = pd.to_numeric(get("year"), errors="coerce")
    title = str(get("Title") or "")

    return {
        "duration_sec": float(duration) if pd.notna(duration) else float("nan"),
        "duration_missing": float(pd.isna(duration)),
        "year": float(year) if pd.notna(year) else float("nan"),
        "year_missing": float(pd.isna(year)),
        "title_words": float(len(title.split())),
        "title_chars": float(len(title)),
        "title_has_parenthesis": float(bool(re.search(r"[\(\[]", title))),
    }


def feature_names() -> list[str]:
    return [name for _, name, _, _ in DOCUMENTATION]


def augment(frame: pd.DataFrame) -> pd.DataFrame:
    """Build the metadata block for a whole cleaned frame, one row per song."""
    rows = [metadata_features(record) for record in frame.to_dict(orient="records")]
    return pd.DataFrame(rows, index=frame.index, columns=feature_names())
