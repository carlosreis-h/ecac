# Music emotion recognition on MERGE — Feature Engineering for Machine Learning

Predicting the emotion quadrant of a song (Russell's valence–arousal plane) from its
audio, lyrics, album cover and metadata, with k nearest neighbours as the fixed
classifier.

The report is the four notebooks, delivered with their outputs. Each answer is under
the number of its question, below the code that produces its evidence.

| notebook | sections of the brief |
|---|---|
| `notebooks/01_data.ipynb` | 1 The dataset · 2 Data understanding · 3 Exploratory analysis · 4 Cleaning · 5 Class distribution · 6 Evaluation of the cleaning |
| `notebooks/02_protocol.ipynb` | 7 The classifier · 8 Validation protocol (Experiment 1) · 9 Effect of the preprocessing (Experiment 2) |
| `notebooks/03_representations.ipynb` | 10 Representations · 11 Selection and transformation · 12 Representation against treatment (Experiments 3 and 4) — **the grid of 12** |
| `notebooks/04_final.ipynb` | 13 Class balancing (Experiment 5) · 14 Final model and test — **the table of 14.1** · 15 Interpretation · 16 Deployment |

## Reproducing everything

Python 3.12 (the results were produced with 3.12.7 on Windows 11, CPU only).

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python run_all.py
```

On Windows, keep the project in a short path, such as a folder on the desktop: some file
names inside the PyTorch package are long, and pip stops with `WinError 206` when a path
in the environment passes 260 characters.

The dataset is not part of the delivery. Place it beside `base_app`, so that both
share this folder as their parent:

```text
projeto/
  dataset/build/MERGE_ECAC/{merge_ecac, merge_original, truth}/   (the tables)
  dataset/dataset/{audio, lyrics, album_covers}/Q1..Q4/           (the media)
  base_app/   src/   notebooks/   features/   outputs/   data/   docs/
```

`run_all.py` builds the manifest and the cleaned table, computes the feature matrices,
runs the frozen pre-trained models, then generates and executes the four notebooks in
order. On the laptop CPU used here the engineered features took about 100 minutes for
the 2216 excerpts (2.76 s per song, almost all of it the audio descriptors) and the
pre-trained models about 67 minutes (1.82 s per song), as 10.1 and 12.7 report; both
steps are skipped when `features/` already holds their output. The pre-trained models
are downloaded on first use to `~/.cache/ecac_extractors`: about 1.3 GB on disk, because
the lyric model's repository holds the same weights in several formats; the three models
load 512 MB of weights (12.7). Notebook 03 loads them in 10.6 even when `features/` is present, so the first
run needs the network. Every random step uses the seed in `src/config.py`.

The test partition (`test_songs.csv`, 409 songs) is fitted on by nothing. It is scored
once, by `src/score_test.py`, which writes `outputs/TEST_SCORED.lock` with the time and a
hash of `outputs/final_config.json`. A second run reads the stored predictions and does
not score again, and it refuses to run if the configuration changed.

## The application (Section 16)

```powershell
cd base_app
..\.venv\Scripts\python student_pipeline.py     # fits the final pipeline, writes model.joblib
..\.venv\Scripts\python -m streamlit run app.py
```

`student_pipeline.py` computes the features with the project's code in `src/`, the
same functions that built the matrices of the notebooks, and loads the fitted pipeline
from `model.joblib`. It fits nothing when it predicts. With `features/` present, the
fit takes under a minute (the cell of 16.1 prints its time); without it, the features
the model reads (the three embeddings) are computed from the media of the 910 songs,
about half an hour on a laptop CPU (1.82 s per song, 12.7).

The page shows the predicted quadrant and the kNN's probabilities. The final kNN votes
with one neighbour, so those probabilities are 0 or 1. The confidence it reports is the
share of the 15 nearest training songs that carry the predicted quadrant, with the count
of each quadrant among them (16.1).

`model.joblib` also holds, under the key `card`, the record of the artefact: library
versions and a hash of the code, hashes of the training data, the input schema with
the training range of every column, the decision rule and the evaluation record.
`base_app/MODEL_CARD.md` is the model card: what the model is for, how it was
evaluated and where it must not be used.

## Where things are

| path | what |
|---|---|
| `src/cleaning.py` | the detectors of Section 4 (rules and outlier scores) and the cleaned table |
| `src/features_*.py`, `src/build_matrix.py` | the engineered features of 10.1, one stateless function per domain |
| `base_app/ecac_extractors/` | the frozen pre-trained models of 10.2 (PANNs CNN14, all-MiniLM-L6-v2, ResNet-50) |
| `src/evaluation.py`, `src/experiments.py` | nested cross-validation, the project grid, the log of every condition, the corrected t-test |
| `src/blocks.py` | per-block imputation, standardisation and equal-variance weighting (12.4) |
| `src/run_grid.py`, `src/run_balancing.py` | Experiments 3, 4 and 5 |
| `src/final_model.py`, `src/score_test.py`, `src/song_features.py` | the final pipeline, the single scoring of the test partition, the features of one song for the app |
| `base_app/student_pipeline.py`, `base_app/MODEL_CARD.md` | the final pipeline inside the base app (Section 16), and its model card |
| `outputs/tables/experiments_log.csv` | every condition: score per fold, hyperparameters chosen per fold, time |
| `outputs/tables/`, `outputs/figures/` | every table and figure of the notebooks |
| `features/` | the feature matrices of the 1323 songs (engineered and learned), as computed by `run_all.py` steps 3 and 4 |
| `outputs/logs/build_*.log`, `features/feature_costs.json` | the progress of the engineered feature builds and the seconds per song they measured, which 10.1 reports. `build_fast.log` is the first build of the lyrics, covers and metadata; the covers were built again after D030 (`build_covers.log`) and the metadata with the 7 columns of D026, so 10.1 reads only its lyrics lines |
| `outputs/final_config.json`, `outputs/TEST_SCORED.lock`, `outputs/models/` | the final configuration, the record of the single test scoring, the fitted final pipeline |
| `data/warriner.csv` | valence and arousal norms of 13,905 English words (Warriner et al., 2013), used by the lyric features |
| `docs/LEAKAGE_SUSPECTS.md`, `docs/DECISION_LOG.md` | the leakage list written before any analysis (2.3), and every decision with its evidence |

## Use of AI

Generative AI assistants (Claude and GitHub Copilot) were used to help write and review
the code and the text. Every number and figure comes from the code delivered, and the
group takes responsibility for all of the content.
