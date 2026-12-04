"""The features of one song, computed the way the application receives it (Section 16).

Input: one row of metadata as raw strings, and the paths of the audio, lyrics and
cover files (any of them may be missing). Output: a dict whose keys are exactly
the column names of the matrices used in the notebooks (`data.block`), so the
stored pipeline receives the same columns in the same order.

The same functions produced the matrices for every song (src/build_matrix.py and
the extractors), so a feature is computed by one implementation only. Nothing is
fitted here: the cleaning rules are rules, and the models are frozen.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import cleaning
import features_audio
import features_cover
import features_lyrics
import features_metadata

RAW_COLUMNS = ["Audio_Song", "Lyric_Song", "Quadrant", "AllMusic Id", "AllMusic Extraction Date", "Artist", "Title",
               "Relevance", "Year", "LowestYear", "Duration", "Moods", "MoodsAll", "MoodsAllWeights", "Genres",
               "GenreWeights", "Themes", "ThemeWeights", "Styles", "StyleWeights", "AppearancesTrackIDs",
               "AppearancesAlbumIDs", "Sample", "SampleURL", "ActualYear", "num_Genres", "num_MoodsAll"]

_EMBEDDERS: dict = {}


def clean_metadata_row(metadata: dict | None) -> dict:
    """Apply the rules of Section 4.3 to one row of raw strings. A missing field is blank."""
    record = {column: "" for column in RAW_COLUMNS}
    for key, value in (metadata or {}).items():
        if key in record and value is not None and not (isinstance(value, float) and np.isnan(value)):
            record[key] = str(value)          # as delivered: the matrices were built from the raw strings
    frame = pd.DataFrame([record])
    masks = cleaning.rule_masks(frame)
    return cleaning.apply_rules(frame, masks).iloc[0].to_dict()


def _prefixed(kind: str, domain: str, values: dict) -> dict:
    return {f"{kind[0]}_{domain}__{name}": float(value) for name, value in values.items()}


def _embedder(domain: str):
    """The frozen pre-trained models, loaded once per process."""
    if domain not in _EMBEDDERS:
        from ecac_extractors import AudioEmbedder, CoverEmbedder, LyricsEmbedder

        _EMBEDDERS[domain] = {"audio": AudioEmbedder, "lyrics": LyricsEmbedder, "covers": CoverEmbedder}[domain](device="cpu")
    return _EMBEDDERS[domain]


LEARNED_NAMES = {"audio": ("panns", 2048, 4), "lyrics": ("sbert", 384, 3), "covers": ("resnet", 2048, 4)}


def _learned(domain: str, path) -> dict:
    stem, width, digits = LEARNED_NAMES[domain]
    names = [f"{stem}_{i:0{digits}d}" for i in range(width)]
    if path is None:
        return _prefixed("learned", domain, dict.fromkeys(names, float("nan")))
    # A pathlib.Path, not a str: the lyrics model reads a str as the lyric itself, not as a file name.
    vector = np.asarray(_embedder(domain)(Path(path)), dtype=float)
    return _prefixed("learned", domain, dict(zip(names, vector)))


def song_row(metadata: dict | None, audio_path=None, lyrics_path=None, cover_path=None,
             blocks: set[str] | None = None) -> dict:
    """Every feature of one song. `blocks` limits the work to the blocks a model uses
    (names such as 'e_audio' or 'l_covers'); None computes them all."""
    wanted = blocks or {"e_audio", "e_lyrics", "e_covers", "e_metadata", "l_audio", "l_lyrics", "l_covers"}
    cleaned = clean_metadata_row(metadata)
    row: dict = {}
    if "e_metadata" in wanted:
        row.update(_prefixed("engineered", "metadata", features_metadata.metadata_features(cleaned)))
    if "e_audio" in wanted:
        row.update(_prefixed("engineered", "audio", features_audio.audio_features(audio_path)))
    if "e_lyrics" in wanted:
        row.update(_prefixed("engineered", "lyrics", features_lyrics.lyric_features(lyrics_path, title=cleaned.get("Title"))))
    if "e_covers" in wanted:
        row.update(_prefixed("engineered", "covers", features_cover.cover_features(cover_path)))
    for domain in ("audio", "lyrics", "covers"):
        if f"l_{domain}" in wanted:
            path = {"audio": audio_path, "lyrics": lyrics_path, "covers": cover_path}[domain]
            row.update(_learned(domain, path))
    return row
