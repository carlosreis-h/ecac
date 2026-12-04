"""Section 14.2: score the final pipeline on the test partition, once.

The first run fits the final pipeline on the 910 fitting songs (final_model.fit_final),
predicts the 409 test songs, writes the predictions and creates a lock file that
records when and with which configuration. Every later run finds the lock and
reads the stored predictions instead of scoring again: the test partition is
scored once, and re-running the notebook reproduces the same numbers.

    python src/score_test.py
"""

from __future__ import annotations

import hashlib
import json

import pandas as pd

import data
import final_model
from config import OUTPUTS, TABLES_OUT

LOCK = OUTPUTS / "TEST_SCORED.lock"
PREDICTIONS = TABLES_OUT / "test_predictions.csv"


def _config_hash() -> str:
    return hashlib.sha256(final_model.CONFIG.read_bytes()).hexdigest()[:16]


def score_once() -> pd.DataFrame:
    if LOCK.is_file():
        record = json.loads(LOCK.read_text(encoding="utf-8"))
        if record["config_sha256"] != _config_hash():
            raise RuntimeError("final_config.json changed after the test was scored; the test is not scored twice")
        return pd.read_csv(PREDICTIONS, dtype={"Audio_Song": str})

    bundle = final_model.fit_final(save=True)
    rows = data.test_songs()
    frame = final_model.columns_for(bundle["config"], rows["Audio_Song"])
    predictions = final_model.predict_frame(bundle, frame)
    predictions.insert(0, "Audio_Song", rows["Audio_Song"].to_numpy())
    predictions.insert(1, "Quadrant", rows["Quadrant"].to_numpy())
    predictions.insert(2, "artist_key", data.groups(rows))
    predictions.to_csv(PREDICTIONS, index=False)
    LOCK.write_text(json.dumps({
        "scored_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "config_sha256": _config_hash(), "config": bundle["config"],
        "hyperparameters": bundle["hyperparameters"], "test_songs": len(rows),
    }, indent=1), encoding="utf-8")
    return predictions


if __name__ == "__main__":
    out = score_once()
    print(f"{len(out)} test songs; predictions in {PREDICTIONS}; lock {LOCK}")
