"""The pipeline the page calls: the final pipeline of Section 14, inside the base app.

The page calls

    predict(metadata, audio_path=None, lyrics_path=None, cover_path=None) -> dict

with one row of metadata.csv as raw strings (a blank cell is absent, the
quadrant is never sent) and the paths of the three files, any of which may be
None. ``python student_pipeline.py`` calls ``train()`` with no argument.

What changed from the prototype (brief, 16.2):

- The features are computed by the project's own code in ``../src``: the cleaning
  rules of Section 4.3 (``cleaning.py``), the engineered features of 10.1
  (``features_*.py``) and the frozen models of 10.2 (``ecac_extractors``), joined
  in ``song_features.song_row``. The matrices used in the notebooks were built by
  the same functions, so there is one implementation of every feature.
- ``make_pipeline`` returns the final pipeline of ``final_model.py``: per-block
  imputation, standardisation and weighting, the chosen reduction, then kNN with
  the hyperparameters chosen by artist-disjoint cross-validation.
- ``train`` fits on the 910 fitting songs of the notebooks (test partition held
  out, duplicates of Section 4.1 removed). It reads the precomputed feature
  matrices of ``../features`` when they are there, and otherwise computes the
  features from the media, which gives the same numbers and takes about an hour.
- ``predict`` loads ``model.joblib`` and fits nothing. A missing field or file
  becomes NaN, and the training medians stored in the pipeline fill it.
- The confidence: the final kNN votes with one neighbour, so its probabilities are
  0 or 1 for every song. ``predict`` returns them, as the page expects, and gives as
  the confidence the share of the 15 nearest training songs that carry the
  predicted quadrant (``final_model.confidence``), with the count of each quadrant
  among them.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

# The frozen models print download and loading bars; neither the page nor the notebook needs them.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import joblib
import numpy as np
import pandas as pd

QUADRANTS = ("Q1", "Q2", "Q3", "Q4")

_HERE = Path(__file__).resolve().parent
_PROJECT = _HERE.parent
_DATASET = _PROJECT / "dataset"
_TABLES = _DATASET / "build" / "MERGE_ECAC" / "merge_ecac"
_MEDIA = _DATASET / "dataset"
METADATA_CSV = _TABLES / "metadata.csv"
TEST_CSV = _TABLES / "test_songs.csv"
AUDIO_DIR = _MEDIA / "audio"
LYRICS_DIR = _MEDIA / "lyrics"
COVERS_DIR = _MEDIA / "album_covers"
MODEL_PATH = _HERE / "model.joblib"
_CACHE_DIR = _HERE / "cache"

# The project's code, shared with the notebooks (one implementation of every feature).
for _folder in (_PROJECT / "src", _HERE):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

import song_features  # noqa: E402

_EXPECTED_TREE = """\
projeto/
  base_app/
  src/
  features/          (optional: precomputed matrices, used by train() when present)
  dataset/
    build/MERGE_ECAC/merge_ecac/metadata.csv
    build/MERGE_ECAC/merge_ecac/test_songs.csv
    dataset/audio/
    dataset/lyrics/
    dataset/album_covers/
"""

_MODEL_CACHE: dict = {}


def _require_dataset(metadata_csv: Path, test_csv: Path) -> None:
    """Stop with the expected tree when a folder the app needs was moved."""
    required = [metadata_csv, test_csv, AUDIO_DIR, LYRICS_DIR, COVERS_DIR]
    missing = [path for path in required if not path.exists()]
    if not missing:
        return
    lines = "\n".join(f"  {path}" for path in missing)
    raise FileNotFoundError(
        "The dataset is not where this app expects it.\n"
        f"Missing:\n{lines}\n"
        "Keep this layout, with dataset next to base_app:\n"
        f"{_EXPECTED_TREE}"
    )


def _find_media(folder: Path, song_id, suffix: str) -> Path | None:
    """File for this song id under Q1, Q2, Q3 or Q4, or None when there is none."""
    song_id = "" if song_id is None else str(song_id).strip()
    if song_id == "":
        return None
    for quadrant in QUADRANTS:
        path = folder / quadrant / f"{song_id}{suffix}"
        if path.is_file():
            return path
    return None


def cached_vector(path, compute, cache_name: str) -> np.ndarray:
    """Vector for this file, computed once per model name and file contents."""
    path = Path(path)
    digest = hashlib.sha256()
    digest.update(cache_name.encode("utf-8"))
    digest.update(b"\0")
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    folder = _CACHE_DIR / "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in cache_name)
    folder.mkdir(parents=True, exist_ok=True)
    stored = folder / f"{digest.hexdigest()}.npy"
    if stored.is_file():
        return np.load(stored)
    vector = np.asarray(compute(path), dtype=float).reshape(-1)
    np.save(stored, vector)
    return vector


def _cached_embedders() -> None:
    """Route the frozen models of song_features through the file cache above."""
    if getattr(song_features, "_cached", False):
        return
    original = song_features._embedder
    names = {"audio": "panns_cnn14_mAP0.431", "lyrics": "all-MiniLM-L6-v2_1110a24", "covers": "resnet50_IMAGENET1K_V2"}

    def embedder(domain):
        model = original(domain)
        return lambda path: cached_vector(path, model, names[domain])

    song_features._embedder = embedder
    song_features._cached = True


def _model_blocks() -> set[str] | None:
    """The feature blocks the stored model uses, so predict computes only those."""
    if not MODEL_PATH.is_file():
        return None
    bundle = _load(MODEL_PATH)
    return {column.split("__")[0] for column in bundle["columns"]}


# The four functions of the template. Their keys are the column names of the
# notebooks' matrices; each returns the same keys for every song.
def metadata_features(metadata: dict | None) -> dict:
    """Duration, release year (with missing indicators) and title statistics, after the rules of 4.3."""
    return song_features.song_row(metadata, blocks={"e_metadata"})


def audio_features(audio_path=None) -> dict:
    """Engineered audio descriptors (librosa) and the PANNs CNN14 embedding."""
    _cached_embedders()
    return song_features.song_row(None, audio_path=audio_path, blocks={"e_audio", "l_audio"})


def lyric_features(lyrics_path=None, title: str | None = None) -> dict:
    """Engineered lyric features (the title is needed for one of them) and the MiniLM embedding."""
    _cached_embedders()
    return song_features.song_row({"Title": title or ""}, lyrics_path=lyrics_path, blocks={"e_lyrics", "l_lyrics"})


def cover_features(cover_path=None) -> dict:
    """Engineered cover descriptors and the ResNet-50 embedding."""
    _cached_embedders()
    return song_features.song_row(None, cover_path=cover_path, blocks={"e_covers", "l_covers"})


def feature_row(metadata, audio_path=None, lyrics_path=None, cover_path=None) -> dict:
    """One song: the blocks the stored model uses, or every block before a model exists."""
    _cached_embedders()
    return song_features.song_row(metadata, audio_path=audio_path, lyrics_path=lyrics_path,
                                  cover_path=cover_path, blocks=_model_blocks())


def make_pipeline():
    """The final pipeline of Section 14: see src/final_model.py and outputs/final_config.json."""
    import final_model

    config = final_model.load_config()
    columns = list(final_model.columns_for(config, ["__none__"]).columns)
    return final_model.build_pipeline(config, columns)


def train(metadata_csv=None, test_csv=None, model_path=None) -> Path:
    """Fit on the 910 fitting songs and store the pipeline in model.joblib."""
    import data
    import final_model

    metadata_csv = Path(metadata_csv or METADATA_CSV)
    test_csv = Path(test_csv or TEST_CSV)
    model_path = Path(model_path or MODEL_PATH)
    _require_dataset(metadata_csv, test_csv)
    try:
        bundle = final_model.fit_final(save=False)          # precomputed matrices of ../features
    except FileNotFoundError:
        bundle = _fit_from_media()
    joblib.dump(bundle, model_path)
    _MODEL_CACHE.clear()
    return model_path


def _fit_from_media() -> dict:
    """The same fit, with every feature computed from the media files (slow)."""
    import data
    import final_model
    from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

    from config import SEED
    from evaluation import knn_param_grid

    _cached_embedders()
    config = final_model.load_config()
    songs = data.fit_songs()
    raw = pd.read_csv(METADATA_CSV, dtype=str, keep_default_na=False).drop_duplicates().set_index("Audio_Song")
    feature_rows = []
    for song_id, lyric_id in zip(songs["Audio_Song"], songs["Lyric_Song"]):
        record = {k: v for k, v in raw.loc[song_id].to_dict().items() if k != "Quadrant" and v != ""}
        feature_rows.append(song_features.song_row(
            record, _find_media(AUDIO_DIR, song_id, ".mp3"), _find_media(LYRICS_DIR, lyric_id, ".txt"),
            _find_media(COVERS_DIR, song_id, ".jpg")))
    columns = list(final_model.columns_for(config, ["__none__"]).columns)
    X = pd.DataFrame(feature_rows)[columns].to_numpy(dtype=float)
    search = GridSearchCV(final_model.build_pipeline(config, columns), knn_param_grid(), scoring="f1_macro",
                          cv=StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED), n_jobs=-1)
    search.fit(X, data.labels(songs), groups=data.groups(songs))
    return {"pipeline": search.best_estimator_, "columns": columns, "config": config,
            "hyperparameters": search.best_params_, "cv_f1_macro": float(search.best_score_)}


def _load(model_path: Path) -> dict:
    key = (str(model_path), model_path.stat().st_mtime)
    if key not in _MODEL_CACHE:
        _MODEL_CACHE.clear()
        _MODEL_CACHE[key] = joblib.load(model_path)
    return _MODEL_CACHE[key]


def predict(metadata, audio_path=None, lyrics_path=None, cover_path=None, model_path=None) -> dict:
    """Load the stored pipeline and score one song. Fits nothing."""
    model_path = Path(model_path or MODEL_PATH)
    if not model_path.is_file():
        raise FileNotFoundError(f"No stored model at {model_path}. Run python student_pipeline.py first.")
    bundle = _load(model_path)
    _cached_embedders()
    blocks = {column.split("__")[0] for column in bundle["columns"]}
    row = song_features.song_row(metadata, audio_path=audio_path, lyrics_path=lyrics_path,
                                 cover_path=cover_path, blocks=blocks)
    missing_columns = [c for c in bundle["columns"] if c not in row]
    if missing_columns:
        raise ValueError(f"Feature columns changed since the model was stored: {missing_columns[:5]}. "
                         "Run `python student_pipeline.py` again.")
    import final_model

    X = np.array([[row[c] for c in bundle["columns"]]], dtype=float)
    pipeline = bundle["pipeline"]
    probabilities = dict.fromkeys(QUADRANTS, 0.0)
    for name, probability in zip(pipeline.classes_, pipeline.predict_proba(X)[0]):
        probabilities[str(name)] = float(probability)
    quadrant = str(pipeline.predict(X)[0])
    around = final_model.neighbourhood(pipeline, X)[0]
    absent = [name for name, path in (("audio", audio_path), ("lyrics", lyrics_path), ("cover", cover_path)) if path is None]
    result = {"quadrant": quadrant, "probabilities": probabilities,
              "confidence": float(np.mean(around == quadrant)),
              f"nearest {len(around)} training songs": {q: int((around == q).sum()) for q in QUADRANTS}}
    if absent:
        result["note"] = ("No " + ", ".join(absent) + " file: those features were filled with the training "
                          "medians, so the prediction rests on the other inputs.")
    return result


if __name__ == "__main__":
    # Train the imported module, so a class defined here would be stored as
    # student_pipeline.X and not __main__.X (the page could not load it).
    import student_pipeline

    path = student_pipeline.train()
    print(f"wrote {path}")
