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
order. On a laptop CPU the engineered audio features take about an hour and the
pre-trained models about 55 minutes; both steps are skipped when `features/` already
holds their output. The pre-trained weights (about 520 MB) are downloaded on first use
to `~/.cache/ecac_extractors`. Every random step uses the seed in `src/config.py`.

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
fit takes a few seconds; without it, the features are computed from the media.

The page shows the predicted quadrant and the kNN's probabilities. The final kNN votes
with one neighbour, so those probabilities are 0 or 1. The confidence it reports is the
share of the 15 nearest training songs that carry the predicted quadrant, with the count
of each quadrant among them (16.1).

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
| `outputs/tables/experiments_log.csv` | every condition: score per fold, hyperparameters chosen per fold, time |
| `outputs/tables/`, `outputs/figures/` | every table and figure of the notebooks |
| `features/` | the feature matrices of the 1323 songs (engineered and learned), as computed by `run_all.py` steps 3 and 4 |
| `outputs/final_config.json`, `outputs/TEST_SCORED.lock`, `outputs/models/` | the final configuration, the record of the single test scoring, the fitted final pipeline |
| `data/warriner.csv` | valence and arousal norms of 13,905 English words (Warriner et al., 2013), used by the lyric features |
| `docs/LEAKAGE_SUSPECTS.md`, `docs/DECISION_LOG.md` | the leakage list written before any analysis (2.3), and every decision with its evidence |
