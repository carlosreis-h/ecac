"""Build the train/test manifest and the first data-quality tables.

Run from the project root:

    python src/make_manifest.py

Outputs (in outputs/tables/):
- manifest.csv                 one row per unique song, with split
- test_manifest.csv            the 409 held-out songs
- duplicates_exact.csv         exact duplicate rows (A1)
- duplicates_by_audio_song.csv rows sharing Audio_Song
- media_coverage.csv           audio / lyrics / cover present per song
- media_coverage_summary.csv   counts by split
- restored_manifest.csv        songs of merge_original removed by the subsampling,
                               used only for the ceiling condition of Section 13
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import (
    AUDIO_DIR,
    COVERS_DIR,
    LYRICS_DIR,
    METADATA_CSV,
    ORIGINAL_METADATA_CSV,
    QUADRANTS,
    TABLES_OUT,
    TEST_CSV,
)

MANIFEST_COLUMNS = {
    "Audio_Song": "song_id",
    "Lyric_Song": "lyric_id",
    "Quadrant": "quadrant",
}


def _stems(folder: Path, suffix: str) -> set[str]:
    return {p.stem for p in folder.rglob(f"*{suffix}") if p.is_file()}


def restored_songs(kept_ids: set[str], test_ids: set[str], audio: set[str], lyrics: set[str], covers: set[str]) -> pd.DataFrame:
    """Songs of the published table that the subsampling removed (IMBALANCE.md).

    They feed the ceiling of Section 13 only, and only the training part of each
    fold. A song listed in the test partition is never restored: nothing is
    restored into the test partition (brief, Section 13).
    """
    original = pd.read_csv(ORIGINAL_METADATA_CSV)
    original = original.drop_duplicates(subset=["Audio_Song"], keep="first")
    ids = original["Audio_Song"].astype(str)
    restored = original.loc[~ids.isin(kept_ids) & ~ids.isin(test_ids)].copy()
    restored["split"] = "restored"
    restored["has_audio"] = restored["Audio_Song"].astype(str).isin(audio)
    restored["has_lyrics"] = restored["Lyric_Song"].astype(str).isin(lyrics)
    restored["has_cover"] = restored["Audio_Song"].astype(str).isin(covers)
    restored["row_index"] = -1
    columns = ["Audio_Song", "Lyric_Song", "Artist", "Title", "Quadrant", "split",
               "has_audio", "has_lyrics", "has_cover", "row_index"]
    return restored[columns].rename(columns=MANIFEST_COLUMNS)


def main() -> None:
    metadata = pd.read_csv(METADATA_CSV)
    test = pd.read_csv(TEST_CSV)

    metadata = metadata.copy()
    test_ids = set(test["Audio_Song"].astype(str))
    if len(test) != 409 or test["Audio_Song"].nunique() != 409:
        raise ValueError(f"Expected 409 unique test songs, got {len(test)} rows / {test['Audio_Song'].nunique()} ids")

    missing_from_metadata = test_ids - set(metadata["Audio_Song"].astype(str))
    if missing_from_metadata:
        raise ValueError(f"Test ids missing from metadata: {sorted(missing_from_metadata)[:5]}")

    exact_duplicates = metadata[metadata.duplicated(keep=False)].sort_values("Audio_Song")
    exact_duplicates.to_csv(TABLES_OUT / "duplicates_exact.csv", index=False)

    metadata["row_index"] = range(len(metadata))
    duplicated_ids = metadata[metadata["Audio_Song"].duplicated(keep=False)].sort_values("Audio_Song")
    duplicated_ids.to_csv(TABLES_OUT / "duplicates_by_audio_song.csv", index=False)

    songs = metadata.drop_duplicates(subset=["Audio_Song"], keep="first").copy()
    if len(songs) != 1323:
        raise ValueError(f"Expected 1323 unique songs, got {len(songs)}")

    songs["split"] = songs["Audio_Song"].astype(str).map(lambda s: "test" if s in test_ids else "train")

    qmap = songs.set_index("Audio_Song")["Quadrant"]
    disagreement = test["Quadrant"].to_numpy() != test["Audio_Song"].map(qmap).to_numpy()
    if disagreement.any():
        raise ValueError(f"Quadrant disagreement in {int(disagreement.sum())} test rows")

    # Media coverage: audio and cover are keyed by Audio_Song; lyrics by Lyric_Song.
    audio = _stems(AUDIO_DIR, ".mp3")
    lyrics = _stems(LYRICS_DIR, ".txt")
    covers = _stems(COVERS_DIR, ".jpg")

    songs["has_audio"] = songs["Audio_Song"].astype(str).isin(audio)
    songs["has_lyrics"] = songs["Lyric_Song"].astype(str).isin(lyrics)
    songs["has_cover"] = songs["Audio_Song"].astype(str).isin(covers)

    manifest = songs[
        [
            "Audio_Song",
            "Lyric_Song",
            "Artist",
            "Title",
            "Quadrant",
            "split",
            "has_audio",
            "has_lyrics",
            "has_cover",
            "row_index",
        ]
    ].rename(columns={"Audio_Song": "song_id", "Lyric_Song": "lyric_id", "Quadrant": "quadrant"})
    manifest.to_csv(TABLES_OUT / "manifest.csv", index=False)
    manifest.loc[manifest["split"] == "test"].to_csv(TABLES_OUT / "test_manifest.csv", index=False)

    coverage = (
        manifest.groupby("split")[["has_audio", "has_lyrics", "has_cover"]]
        .agg(["sum", "count"])
        .astype(int)
    )
    coverage.to_csv(TABLES_OUT / "media_coverage_summary.csv")
    manifest[["song_id", "split", "has_audio", "has_lyrics", "has_cover"]].to_csv(
        TABLES_OUT / "media_coverage.csv", index=False
    )

    print(f"metadata rows          : {len(metadata):,}")
    print(f"exact duplicate rows   : {len(exact_duplicates):,}")
    print(f"unique songs           : {len(songs):,}")
    print(f"train / test           : {(songs['split'] == 'train').sum():,} / {(songs['split'] == 'test').sum():,}")
    print("\nclass counts by split:")
    print(pd.crosstab(manifest["quadrant"], manifest["split"]).to_string())
    print("\nmedia coverage by split:")
    print(coverage.to_string())
    restored = restored_songs(set(songs["Audio_Song"].astype(str)), test_ids, audio, lyrics, covers)
    restored.to_csv(TABLES_OUT / "restored_manifest.csv", index=False)
    print("\nrestored for the ceiling (Section 13), training folds only:")
    print(restored["quadrant"].value_counts().reindex(QUADRANTS, fill_value=0).to_string())
    print(restored[["has_audio", "has_lyrics", "has_cover"]].sum().to_string())

    print(f"\nwrote {TABLES_OUT}")


if __name__ == "__main__":
    main()
