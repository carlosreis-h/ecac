"""Paths, constants and seeds for the ECAC project.

Everything that reads the dataset goes through this module, so the test lock and
the folder layout are defined in one place only.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "dataset"
TABLES = DATASET / "build" / "MERGE_ECAC" / "merge_ecac"
ORIGINAL = DATASET / "build" / "MERGE_ECAC" / "merge_original"
TRUTH = DATASET / "build" / "MERGE_ECAC" / "truth"
MEDIA = DATASET / "dataset"

FEATURES = ROOT / "features"
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
TABLES_OUT = OUTPUTS / "tables"
MODELS = OUTPUTS / "models"

METADATA_CSV = TABLES / "metadata.csv"
TEST_CSV = TABLES / "test_songs.csv"
AV_VALUES_CSV = TABLES / "av_values.csv"
ORIGINAL_METADATA_CSV = ORIGINAL / "metadata.csv"
ORIGINAL_AV_VALUES_CSV = ORIGINAL / "av_values.csv"
TRUTH_CELLS_CSV = TRUTH / "truth_cells.csv"
TRUTH_ROWS_CSV = TRUTH / "truth_rows.csv"

AUDIO_DIR = MEDIA / "audio"
LYRICS_DIR = MEDIA / "lyrics"
COVERS_DIR = MEDIA / "album_covers"

SEED = 42
QUADRANTS = ("Q1", "Q2", "Q3", "Q4")

# Section 7 baseline: numeric columns of metadata.csv as read.
BASELINE_NUMERIC = ["Relevance", "Duration", "Sample", "num_Genres", "num_MoodsAll"]

# Columns that must never reach the model (see docs/LEAKAGE_SUSPECTS.md).
LEAKAGE_COLUMNS = [
    "Quadrant",
    "Arousal",
    "Valence",
    "Moods",
    "MoodsAll",
    "MoodsAllWeights",
    "num_MoodsAll",
]

for _folder in (FEATURES, FIGURES, TABLES_OUT, MODELS):
    _folder.mkdir(parents=True, exist_ok=True)
