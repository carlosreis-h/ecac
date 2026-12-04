"""Checks that must pass before delivery. Each one fails loudly.

    python src/checks.py

1. the test partition: 409 songs, none of them among the songs any step is fitted on;
2. truth/ is read only from Section 6 of notebook 01 onwards, never by the cleaning code;
3. the final model holds no leaking or catalogue-only column (2.3, 16.4);
4. the test partition was scored once, with the configuration that is now on disk;
5. the ten songs of 16.3 got the same quadrant from the application and the notebook.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from config import OUTPUTS, ROOT, TABLES_OUT

FORBIDDEN = {"Moods", "MoodsAll", "MoodsAllWeights", "num_MoodsAll", "num_moodsall", "Genres", "GenreWeights",
             "Themes", "ThemeWeights", "Styles", "StyleWeights", "num_Genres", "num_genres", "Relevance", "relevance",
             "Sample", "SampleURL", "AllMusic Id", "AllMusic Extraction Date", "ActualYear", "actual_year",
             "LowestYear", "lowest_year", "Arousal", "Valence", "Quadrant", "Artist", "artist_key"}


def check_test_lock() -> None:
    import data

    test = set(data.test_songs()["Audio_Song"])
    fit = set(data.fit_songs()["Audio_Song"])
    manifest = pd.read_csv(TABLES_OUT / "manifest.csv")
    assert len(test) == 409 and len(manifest) == 1323
    assert fit.isdisjoint(test), "TEST LOCK VIOLATED: a test song is among the fitting songs"
    assert len(fit) == 910
    print("1. test lock OK: 409 test songs, 910 fitting songs, no overlap")


def check_truth_usage() -> None:
    cleaning_code = (ROOT / "src" / "cleaning.py").read_text(encoding="utf-8")
    assert "TRUTH" not in cleaning_code and "truth/" not in cleaning_code.split('"""', 2)[-1], "cleaning.py reads truth/"
    generator = (ROOT / "src" / "make_notebooks.py").read_text(encoding="utf-8")
    first_use = min(generator.find("TRUTH_CELLS_CSV"), generator.find("TRUTH_ROWS_CSV"))
    section_6 = generator.find("## 6. Evaluation of the cleaning")
    assert 0 < section_6 < first_use, "truth/ is read before Section 6 in notebook 01"
    print("2. truth/ OK: read only from Section 6 on")


def check_final_columns() -> None:
    model = OUTPUTS / "models" / "final_pipeline.joblib"
    if not model.is_file():
        print("3. final model not fitted yet: skipped")
        return
    import joblib

    columns = joblib.load(model)["columns"]
    names = {c.split("__", 1)[1] for c in columns}
    bad = sorted(names & FORBIDDEN)
    assert not bad, f"leaking or catalogue-only columns in the final model: {bad}"
    print(f"3. final columns OK: {len(columns)} columns, none leaking or catalogue-only")


def check_scored_once() -> None:
    lock = OUTPUTS / "TEST_SCORED.lock"
    if not lock.is_file():
        print("4. test not scored yet: skipped")
        return
    record = json.loads(lock.read_text(encoding="utf-8"))
    current = hashlib.sha256((OUTPUTS / "final_config.json").read_bytes()).hexdigest()[:16]
    assert record["config_sha256"] == current, "final_config.json changed after the test was scored"
    print(f"4. scored once OK: at {record['scored_at']}, configuration unchanged since")


def check_ten_songs() -> None:
    table = TABLES_OUT / "s16_ten_songs.csv"
    if not table.is_file():
        print("5. ten songs not run yet: skipped")
        return
    ten = pd.read_csv(table)
    assert len(ten) == 10 and (ten["notebook"] == ten["application"]).all(), "the app and the notebook disagree"
    print(f"5. application OK: 10 of 10 identical; largest probability difference {ten['max |probability difference|'].max():.1e}")


def main() -> None:
    check_test_lock()
    check_truth_usage()
    check_final_columns()
    check_scored_once()
    check_ten_songs()
    print("all checks passed")


if __name__ == "__main__":
    main()
