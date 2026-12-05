"""The tables the experiments read: songs, labels, groups and feature blocks.

Every function returns rows in the order of the song ids it is given, so a
feature matrix, its labels and its artist groups always line up.

Feature blocks (all stateless, computed once for every song, test songs included;
nothing in them is fitted on the data):

    engineered   audio (librosa), lyrics (text statistics, VADER, Warriner),
                 covers (colour, texture, composition), metadata (duration, year, title)
    learned      audio: PANNs CNN14 (2048), lyrics: all-MiniLM-L6-v2 (384),
                 covers: ResNet-50 (2048)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cleaning import canonical_artist
from config import FEATURES, QUADRANTS, TABLES_OUT

ENGINEERED = {
    "audio": ("engineered_audio.csv", "song_id"),
    "lyrics": ("engineered_lyrics.csv", "song_id"),
    "covers": ("engineered_covers.csv", "song_id"),
    "metadata": ("engineered_metadata.csv", "song_id"),
}
LEARNED = {
    "audio": ("audio_panns.csv", "Audio_Song"),
    "lyrics": ("lyrics_sbert.csv", "Lyric_Song"),
    "covers": ("covers_resnet50.csv", "Audio_Song"),
}


def clean_table() -> pd.DataFrame:
    return pd.read_csv(TABLES_OUT / "clean_metadata.csv", dtype={"Audio_Song": str, "Lyric_Song": str})


def fit_songs() -> pd.DataFrame:
    """The training songs used for fitting: outside the test partition, not excluded in 4.1."""
    clean = clean_table()
    rows = clean[(clean["split"] == "train") & (clean["excluded_from_training"] == 0)].reset_index(drop=True)
    assert len(rows) == 910, len(rows)
    return rows


def test_songs() -> pd.DataFrame:
    """The 409 songs of the test partition. Nothing is fitted on them. Apart from checks.py
    (the split), only 10.6 reads them before Section 14, to run two of them through the
    frozen extractors; from 14.2 on they are predicted and scored."""
    clean = clean_table()
    rows = clean[clean["split"] == "test"].reset_index(drop=True)
    assert len(rows) == 409, len(rows)
    return rows


def labels(rows: pd.DataFrame) -> np.ndarray:
    y = rows["Quadrant"].to_numpy()
    assert set(y) <= set(QUADRANTS)
    return y


def groups(rows: pd.DataFrame) -> np.ndarray:
    return rows["Artist"].map(canonical_artist).to_numpy()


def _lyric_ids(song_ids: pd.Series) -> pd.Series:
    manifest = pd.concat([pd.read_csv(TABLES_OUT / "manifest.csv", dtype=str),
                          pd.read_csv(TABLES_OUT / "restored_manifest.csv", dtype=str)])
    lookup = manifest.set_index("song_id")["lyric_id"]
    return song_ids.map(lookup)


def block(kind: str, domain: str, song_ids) -> pd.DataFrame:
    """One feature block, one row per song id, columns prefixed by the block name."""
    song_ids = pd.Series(list(song_ids), dtype=str)
    file_name, key = (ENGINEERED if kind == "engineered" else LEARNED)[domain]
    table = pd.read_csv(FEATURES / file_name, dtype={key: str}).drop_duplicates(subset=key).set_index(key)
    keys = _lyric_ids(song_ids) if key == "Lyric_Song" else song_ids
    frame = table.reindex(keys.to_numpy())
    frame.index = song_ids.to_numpy()
    frame.columns = [f"{kind[0]}_{domain}__{c}" for c in frame.columns]
    return frame.astype(float)


def representation(kind: str, song_ids, domains=("audio", "lyrics", "covers", "metadata")) -> pd.DataFrame:
    """Several blocks side by side. `kind` is 'engineered', 'learned' or 'both'.

    The metadata columns are engineered features (brief, 10.1), so the learned
    representation holds the three embeddings only, and 'both' holds everything.
    """
    parts = []
    kinds = ["engineered", "learned"] if kind == "both" else [kind]
    for k in kinds:
        for domain in domains:
            available = ENGINEERED if k == "engineered" else LEARNED
            if domain in available:
                parts.append(block(k, domain, song_ids))
    if not parts:                                   # e.g. the learned representation of the metadata domain
        return pd.DataFrame(index=pd.Index(list(map(str, song_ids))))
    return pd.concat(parts, axis=1)


def block_columns(frame: pd.DataFrame) -> dict[str, list[str]]:
    """Columns grouped by block prefix, for a ColumnTransformer that weights each block."""
    out: dict[str, list[str]] = {}
    for column in frame.columns:
        out.setdefault(column.split("__")[0], []).append(column)
    return out
