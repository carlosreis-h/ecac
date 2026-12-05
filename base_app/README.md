# Song quadrant app

This page collects one song and predicts its quadrant: `Q1`, `Q2`, `Q3` or `Q4`.

The pipeline is delivered. `student_pipeline.py` implements the models of Sections 10
and 14 of the report, and `model.joblib` holds the fitted pipeline, so the page runs as
it is. The sections below describe the layout, how to run it, and what the delivered
implementation does.

The app reads the `dataset` folder you already have and runs the project's code in
`../src`, so `base_app` stays inside the project folder, next to `src/` and `dataset/`.
Training and the song list both come from that `dataset` folder; `train` reads the
feature matrices of `../features` when they are there, which were computed from it.

## Folder layout

Keep this `base_app` folder where it is delivered, inside the project folder, and put the
`dataset` folder you already have next to it. Paths inside the code are built from that
layout, so moving `base_app` somewhere else, or putting it inside `dataset`, makes
training fail with a message that shows this tree.

```text
projeto/
  base_app/
    app.py
    contract.py
    student_pipeline.py
    requirements.txt
    README.md
    MODEL_CARD.md
    model.joblib
    ecac_extractors/
  src/               the project's code: cleaning, features, final pipeline
  features/          optional: the precomputed matrices, used by train() when present
  dataset/
    build/MERGE_ECAC/merge_ecac/metadata.csv
    build/MERGE_ECAC/merge_ecac/test_songs.csv
    dataset/audio/Q1..Q4/*.mp3
    dataset/lyrics/Q1..Q4/*.txt
    dataset/album_covers/Q1..Q4/*.jpg
```

`metadata.csv` is the song table. `test_songs.csv` lists the songs that must stay out of fitting. Audio, lyrics and covers live under `dataset/dataset/`, one file per song, in a `Q1`, `Q2`, `Q3` or `Q4` folder. Not every song has a cover.

Other files in the dataset folder are not inputs to this app. Do not read them from the pipeline:

- `av_values.csv` holds arousal and valence. The quadrant label is defined from those two values, so using the file as a feature gives the model the answer.
- `truth/` records changes made to the published table. It is not a feature source.
- `merge_original/` is the table before those changes.

The folder name `Q1`–`Q4` is the label. Do not use that folder name as a feature.

## Install

Python 3.12, the version `model.joblib` was written with. The page runs the project's
final pipeline, so it needs the project's environment: use the one made in `../README.md`
(`..\.venv`), or make one here. From this folder:

```bash
cd base_app
python -m venv .venv
```

macOS and Linux:

```bash
source .venv/bin/activate
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Windows:

```bash
.venv\Scripts\activate
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

PyTorch comes first, from its CPU index. `requirements.txt` then installs
`../requirements.txt`, where every other version is pinned. On Windows, keep the project
in a short path: pip stops with `WinError 206` when a path inside the environment passes
260 characters, and some file names in the PyTorch package are long.

`requirements.txt` pins the versions the pipeline was fitted with. `model.joblib` was written by scikit-learn 1.9.1. A different scikit-learn can change a prediction even when the stored parameters are the ones fitted on the training songs. Streamlit is pinned at 1.67.0: `st.dataframe(width="stretch")` raises in every release before 1.49.

## Run the page

From `base_app`, with the environment activated:

```bash
streamlit run app.py
```

The page, as shipped, asks for an artist, a title, a duration and a year, plus an optional audio file (`.mp3`), lyrics file (`.txt`) and cover (`.jpg`, `.jpeg` or `.png`). **Predict** calls `predict` in `student_pipeline.py`. The page does not fit a model.

The observation menu is the song list in `metadata.csv`. Choosing one fills the boxes on the page and also sends the rest of that row, except `Quadrant`. The menu does not show the quadrant. Audio, lyrics and the cover are still files you upload. A file you do not upload is absent, and the page says so.

**Type the fields** sends only the boxes on the page. A column that is not a box is then absent. The page draws one box per name in `METADATA_FIELDS` (`contract.py`). The final model uses no metadata column (16.4), so no box was added.

## What the delivered pipeline does

| Function | What it returns |
|---|---|
| `audio_features` | The 39 engineered audio descriptors of 10.1 (librosa) and the 2048 PANNs CNN14 embedding of 10.2. |
| `lyric_features` | The 24 engineered lyric features of 10.1, including the Warriner lexical values, and the 384 MiniLM sentence embedding. |
| `cover_features` | The 21 engineered cover descriptors of 10.1 and the 2048 ResNet-50 embedding. |
| `metadata_features` | Duration and release year after the rules of Section 4, their missing indicators, and three title statistics. No catalogue field (16.4). |
| `make_pipeline` | The final pipeline of Section 14: per-block imputation, standardisation and 1/√p weighting, regularised LDA to three dimensions, then kNN. |

`feature_row` calls those functions in a fixed order and joins the dictionaries. `train`
fits on the 910 fitting songs, never on the 409 test songs. `predict` loads
`model.joblib` and fits nothing. The signature the page uses is unchanged:
`predict(metadata, audio_path, lyrics_path, cover_path)`, and `python
student_pipeline.py` calls `train` with no arguments.

The features come from the project's own code in `../src`: `cleaning.py`,
`features_*.py`, `lda.py`, `blocks.py` and `song_features.py`. They are the same
functions that built the matrices of the notebooks, so there is one implementation of
every feature and no training/serving skew (16.3).

Only the blocks the stored model uses are computed at prediction time, and each
embedding is cached by file content under `cache/`, so a song scored twice costs the
second time only a lookup.

Each function returns a dictionary with the same keys for every song: the column names
of the notebooks' matrices. A missing number is `float("nan")`. A file that is not
supplied (`None`) gives NaN in every column of its block; the training medians stored in
the pipeline fill them, and `predict` adds a note that says which file was missing.

`train` fits on the 910 fitting songs. The songs of `test_songs.csv` are left out, and so
are the four duplicates of Section 4.1 (`../outputs/tables/training_exclusions.csv`). With
`../features` present it reads the precomputed matrices. Without it, it passes each
song's files and its metadata row (without `Quadrant`) through `song_features.song_row`,
the function the matrices were built with, for the blocks the model reads only: about half
an hour on a laptop CPU (1.82 s per song, 12.7). The quadrant is the target, never an
input of a feature function.

The metadata values are cleaned by the rules of Section 4.3 (`../src/cleaning.py`) before
they become numbers. The final model uses none of them (16.4).

The three frozen models of 10.2 are in `ecac_extractors/`, inside this folder, and the
packages they need are pinned in `../requirements.txt`.

## Refit after a change

`predict` loads `model.joblib`. It does not fit. Saving `student_pipeline.py` updates the code the page imports, and leaves the stored columns unchanged. After you change a feature function or the model, fit again from `base_app`:

```bash
python student_pipeline.py
```

That command writes `model.joblib` and prints its path. Then reload the page. If the features in the code and the columns in `model.joblib` differ, `predict` stops and tells you to run that command.

## What `predict` returns

```python
def predict(metadata, audio_path=None, lyrics_path=None, cover_path=None) -> dict:
    ...
    return {
        "quadrant": "Q1",
        "probabilities": {"Q1": 0.1, "Q2": 0.2, "Q3": 0.3, "Q4": 0.4},
    }
```

`metadata` holds raw strings. A blank cell is omitted. The shipped page shows four boxes: `Artist`, `Title`, `Duration` and `Year`. That is the handwritten form, not the full table. Choosing a song also sends the other columns of that row. Typing the fields yourself sends only the boxes on the page. The page does not parse those strings into numbers: `metadata_features` does, with the rules of Section 4.3. `Quadrant` is never included.

`audio_path`, `lyrics_path` and `cover_path` are `pathlib.Path` objects, or `None` when that file was not supplied. Uploaded bytes are written to a temporary file unchanged.

The dictionary must contain `quadrant` and `probabilities`. The quadrant is one of `Q1`, `Q2`, `Q3` or `Q4`. `probabilities` has one number for each of those four quadrants. The page rounds each number to two decimals. Any other key is displayed as returned.

`model.joblib` is the fitted final pipeline of Section 14: the learned representation
(PANNs CNN14, MiniLM and ResNet-50) reduced by regularised LDA to three dimensions, then
kNN with k = 1, Manhattan distance and uniform weights, chosen by artist-disjoint
cross-validation on the 910 fitting songs. It was written by `python student_pipeline.py`
with scikit-learn 1.9.1; loading it with a different version can change a prediction.

The page reports the kNN probabilities (0 or 1 with a single neighbour) and, as the
confidence, the share of the 15 nearest training songs that carry the predicted quadrant,
with the count of each quadrant among them (16.1).

With the pipeline, `model.joblib` stores under the key `card` the record of the artefact
(Lecture 13, slide 26): library versions and a hash of the code, hashes of the training
data, the input schema with the training range of every column, the decision rule (no
threshold) and the evaluation record. `MODEL_CARD.md` is the model card: what the model
is for, how it was evaluated and where it must not be used.
