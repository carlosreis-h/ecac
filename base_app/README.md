# Song quadrant app

This page collects one song and predicts its quadrant: `Q1`, `Q2`, `Q3` or `Q4`.

The pipeline is delivered. `student_pipeline.py` implements the models of Sections 10
and 14 of the report, and `model.joblib` holds the fitted pipeline, so the page runs as
it is. The sections below describe the layout, how to run it, and what the delivered
implementation does.

The app reads only the `dataset` folder you already have, and only when `base_app` sits next to it. It does not use any other directory. Training and the song list both come from that `dataset` folder.

## Folder layout

Put this `base_app` folder next to the `dataset` folder you already have. The two folders must share the same parent. Paths inside the code are built from that layout, so leaving `base_app` somewhere else, or putting it inside `dataset`, makes training fail with a message that shows this tree.

```text
app_project/
  base_app/
    app.py 
    contract.py
    student_pipeline.py
    requirements.txt
    README.md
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

Python 3.12 or newer. From this folder:

```bash
cd base_app
python -m venv .venv
```

macOS and Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

Windows:

```bash
.venv\Scripts\activate
pip install -r requirements.txt
```


Add any package your pipeline needs to this same environment, and add it to `requirements.txt`. The model has to import and run here.

`requirements.txt` pins the versions this prototype was run with. `model.joblib` was written by scikit-learn 1.9.1. A different scikit-learn can change a prediction even when the stored parameters are the ones fitted on the training songs. Streamlit is pinned at 1.67.0: `st.dataframe(width="stretch")` raises in every release before 1.49.

## Run the page

From `base_app`, with the environment activated:

```bash
streamlit run app.py
```

The page, as shipped, asks for an artist, a title, a duration and a year, plus an optional audio file (`.mp3`), lyrics file (`.txt`) and cover (`.jpg`, `.jpeg` or `.png`). Those four boxes are the prototype. **Predict** calls `predict` in `student_pipeline.py`. The page does not fit a model.

The observation menu is the song list in `metadata.csv`. Choosing one fills the boxes on the page and also sends the rest of that row, except `Quadrant`. The menu does not show the quadrant. Audio, lyrics and the cover are still files you upload. A file you do not upload is absent, and the page says so.

**Type the fields** sends only the boxes on the page. A column that is not a box is then absent, even if your model uses it. Add every column you consider relevant to `METADATA_FIELDS` in `contract.py`, using the column name from `metadata.csv`. The page draws one box per name. 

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

Each function returns a dictionary with the same keys for every song. Use each feature name in only one function.

A missing number is `float("nan")`, so the imputer can fill it. A text column that an encoder in the pipeline will read is a string, and `""` when the value is missing. `CountVectorizer` and `TfidfVectorizer` reject `NaN`. The vocabulary is then inside `model.joblib`. Converting the text to columns yourself, before `fit`, leaves that vocabulary outside the stored model.

```python
def genres_text(metadata) -> dict:
    text = (metadata or {}).get("Genres") or ""
    return {"genres_text": str(text)}
```

```python
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

def make_pipeline():
    columns = ColumnTransformer(
        [
            ("numbers", SimpleImputer(strategy="median"), ["duration_sec", "year"]),
            ("tags", CountVectorizer(), "genres_text"),
        ]
    )
    return Pipeline([
        ("columns", columns),
        ("knn", KNeighborsClassifier(n_neighbors=5)),
    ])
```

`genres_text` is one column of strings. The vectorizer is fit on the training songs and applied again, with that same vocabulary, when the page calls `predict`.

A pre-trained embedding of a whole file is expensive to repeat for every training song. Keep the model loaded, and keep a result you have already computed for a file. `cached_vector` in `student_pipeline.py` is one way to do that: it stores a vector by the file contents and by a name you choose for the model. You can use it or write your own. The number of columns is the length of the vector the model returns, including for a song that has no file.

The embedders you were given live in `ecac_extractors`. That package has to be importable from `base_app`, and the packages it needs have to be installed in this environment. One way is to copy the `ecac_extractors` folder into `base_app` and add its requirements to `requirements.txt`.

`train` passes each training song's files from the dataset into those functions. A missing cover is `None`. The page does the same with the files you upload. The quadrant is the target. It is not one of the inputs to the feature functions.

The baseline is a prototype. It reads four columns, and it only turns Duration and Year into numbers. Artist and Title are passed through and ignored. During training, and when a song is chosen from the menu, `metadata_features` also receives the rest of that row: Relevance, Genres, ActualYear, and the others listed in `dataset/build/MERGE_ECAC/merge_ecac/DATA_DICTIONARY.md`. Keep the columns you consider relevant, and add a box for each of them, as described under Run the page. A column you turn into a feature but leave off the form exists for a song picked from the menu and is missing for a song typed by hand. `Quadrant` is the label and is not in the dict.

Metadata values can be missing, repeated, or written in odd units. Cleaning that is part of the work. Return the same keys for every song. A blank number is `float("nan")`. A blank text column is `""`.

Songs listed in `test_songs.csv` are left out of fitting. Do not train on them.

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

`metadata` holds raw strings. A blank cell is omitted. The shipped page shows four boxes: `Artist`, `Title`, `Duration` and `Year`. That is the handwritten form, not the full table. Choosing a song also sends the other columns of that row. Typing the fields yourself sends only the boxes on the page, so add a box in `METADATA_FIELDS` for each extra column you keep. The page does not parse those strings into numbers. Your code does. `Quadrant` is never included.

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
