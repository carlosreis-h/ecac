"""Build the engineered feature matrices for every song.

One row per song id, one column per feature, saved as CSV in `features/`:

    engineered_audio.csv    39 columns
    engineered_lyrics.csv   24 columns
    engineered_covers.csv   21 columns
    engineered_metadata.csv  7 columns

All of these are **stateless**: they read one file at a time and fit nothing, so
they may be computed for the test songs too (Lecture 8, rule 4; Section 10.6).

Run:

    python src/build_matrix.py                 # everything
    python src/build_matrix.py --domains lyrics covers   # a subset
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import features_audio
import features_cover
import features_lyrics
import features_metadata
from config import AUDIO_DIR, COVERS_DIR, FEATURES, LYRICS_DIR, TABLES_OUT


def _media(folder: Path, song_id: str, suffix: str) -> Path | None:
    for quadrant in ("Q1", "Q2", "Q3", "Q4"):
        candidate = folder / quadrant / f"{song_id}{suffix}"
        if candidate.is_file():
            return candidate
    return None


def build(domain: str, manifest: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    rows: list[dict] = []
    started = time.time()
    total = len(manifest)
    for position, record in enumerate(manifest.to_dict(orient="records"), start=1):
        song_id = str(record["song_id"])
        if domain == "audio":
            values = features_audio.audio_features(_media(AUDIO_DIR, song_id, ".mp3"))
        elif domain == "lyrics":
            values = features_lyrics.lyric_features(_media(LYRICS_DIR, str(record["lyric_id"]), ".txt"), title=record["Title"])
        elif domain == "covers":
            values = features_cover.cover_features(_media(COVERS_DIR, song_id, ".jpg"))
        else:
            raise ValueError(domain)
        values["song_id"] = song_id
        rows.append(values)
        if position % 100 == 0 or position == total:
            elapsed = time.time() - started
            rate = elapsed / position
            print(f"  {domain}: {position}/{total}  {rate:.2f}s/song  eta {rate * (total - position) / 60:.1f} min", flush=True)
    frame = pd.DataFrame(rows)
    columns = ["song_id"] + [c for c in frame.columns if c != "song_id"]
    rate = (time.time() - started) / total if total else float("nan")
    return frame[columns], rate


def _songs() -> pd.DataFrame:
    """The 1323 songs of the manifest, then the songs restored for the ceiling of Section 13."""
    manifest = pd.read_csv(TABLES_OUT / "manifest.csv")
    restored_path = TABLES_OUT / "restored_manifest.csv"
    if restored_path.is_file():
        manifest = pd.concat([manifest, pd.read_csv(restored_path)], ignore_index=True)
    if manifest["song_id"].duplicated().any():
        raise ValueError("a song id appears twice across manifest.csv and restored_manifest.csv")
    return manifest


def main(domains: list[str], force: bool) -> None:
    manifest = _songs()

    cleaned_path = TABLES_OUT / "clean_metadata.csv"
    if not cleaned_path.is_file():
        raise FileNotFoundError("run src/cleaning.py first")

    costs_path = FEATURES / "feature_costs.json"
    costs = json.loads(costs_path.read_text(encoding="utf-8")) if costs_path.is_file() else {}

    if "metadata" in domains:
        cleaned = pd.read_csv(cleaned_path)
        block = features_metadata.augment(cleaned)
        block.insert(0, "song_id", cleaned["Audio_Song"].astype(str).to_numpy())
        block.to_csv(FEATURES / "engineered_metadata.csv", index=False)
        print(f"metadata: {block.shape[0]} rows x {block.shape[1] - 1} features -> engineered_metadata.csv")
        costs["metadata"] = {"seconds_per_song": 0.0, "songs": int(len(cleaned)),
                             "features": int(block.shape[1] - 1)}
        costs_path.write_text(json.dumps(costs, indent=1), encoding="utf-8")

    for domain in domains:
        if domain == "metadata":
            continue
        output = FEATURES / f"engineered_{domain}.csv"
        if output.is_file() and not force:
            print(f"{domain}: {output.name} exists, skipping (use --force)")
            continue
        frame, rate = build(domain, manifest)
        frame.to_csv(output, index=False)
        nan_share = frame.drop(columns=["song_id"]).isna().mean().mean()
        print(f"{domain}: {frame.shape[0]} rows x {frame.shape[1] - 1} features, mean NaN share {nan_share:.1%} -> {output.name}")
        costs[domain] = {"seconds_per_song": round(rate, 3), "songs": int(len(manifest)),
                         "features": int(frame.shape[1] - 1)}
        costs_path.write_text(json.dumps(costs, indent=1), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--domains", nargs="+", default=["metadata", "audio", "lyrics", "covers"])
    parser.add_argument("--force", action="store_true")
    arguments = parser.parse_args()
    main(arguments.domains, arguments.force)
