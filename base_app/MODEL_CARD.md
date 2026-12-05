# Model card: emotion quadrant of a song

After Mitchell et al. (2019), as Lecture 13 (slide 40) asks: what the model is for, on whom
it was evaluated, and where it must not be used. Every number below is printed by
`notebooks/04_final.ipynb`.

## What it is for

It predicts the quadrant of a song in Russell's valence–arousal plane, from a 30-second
audio excerpt, its lyrics and its album cover:

| quadrant | arousal | valence | e.g. |
|---|---|---|---|
| Q1 | high | positive | happy, excited |
| Q2 | high | negative | tense, angry |
| Q3 | low | negative | sad, depressed |
| Q4 | low | positive | calm, relaxed |

It is coursework (Feature Engineering for Machine Learning, FCTUC, 2026), not a product.

## The model

1. Three frozen pre-trained models, used without further training: PANNs CNN14 on the
   audio (2048 values), all-MiniLM-L6-v2 on the lyrics (384) and ResNet-50 on the cover
   (2048).
2. Per block: median imputation, standardisation, a weight of 1/√p.
3. Regularised LDA to 3 dimensions.
4. k nearest neighbours: k = 1, Manhattan distance, uniform weights.

It was fitted on the 910 fitting songs of MERGE Bimodal Complete, in the damaged and
subsampled version used by the course. The 409 test songs were excluded, along with
4 copies of them or of other training songs. The metadata fields are accepted and
ignored: the model uses none (16.4).

## Decision and confidence

- **Decision:** the quadrant of the nearest training song. There is no threshold: with
  one neighbour the probabilities are 0 or 1.
- **Confidence:** the share of the 15 nearest training songs that carry the predicted
  quadrant. When all 15 agree (about 84 % of the songs), the prediction was right about
  84 % of the time, out of fold and on the test. When they do not, it was right about
  half the time. It is a two-level warning, not a calibrated probability (16.1).

## Evaluation

| | macro F1 | accuracy |
|---|---|---|
| validation: nested, artist-disjoint 5-fold, 910 songs | 0.700 ± 0.052 | |
| test: 409 songs, scored once on 2026-12-03 | 0.734 [0.683, 0.782] | 0.787 [0.745, 0.824] |
| test songs by an artist absent from training (186) | 0.704 [0.629, 0.768] | |

Recall per class on the test, with 95 % Wilson intervals: Q1 0.836 [0.771, 0.886], Q2 0.839
[0.722, 0.913], Q3 0.804 [0.734, 0.859], Q4 0.463 [0.321, 0.613].

## Where it must not be used

- **To tell Q4 from Q3.** Q4 is recognised about half of the time, and it is confused with
  Q3 most (14.5, 14.7). A Q3/Q4 decision should not be acted on alone.
- **Outside the kind of music it has seen.** It was trained on Western popular music
  catalogued by AllMusic, with English lyrics; the lyric model is an English model.
  Other languages and other repertoires were never evaluated.
- **On a catalogue with other class shares.** Its training songs are 40 % Q1, 38 % Q3,
  12 % Q2 and 10 % Q4, and its predictions follow that prior. Where the shares differ,
  the precision of each class changes (a prior shift, Lecture 13, slide 34).
- **On full-length tracks, as if it had been tested on them.** It was trained and
  evaluated on 30-second excerpts. A full track is summarised over a different span.
- **As a listener's felt emotion.** The labels are the ones MERGE derived from AllMusic
  mood tags and had validated by annotators: the emotion perceived in a song, not the
  emotion it induces in a given listener.

When the audio, lyrics or cover file is missing, the block is filled with the training
medians and the result carries a note. The confidence does not know a block was filled
(16.5).

## The artefact

`base_app/model.joblib` is the fitted pipeline, stored with its column order, its
configuration and hyperparameters and, under the key `card` (Lecture 13, slide 26):
the library versions it was fitted with and a hash of the code, hashes of its training
data, its input schema with the training range of every column, its decision rule and
the record of its evaluation. The cell of 16.1 prints it. Load it with the versions
pinned in `requirements.txt`, and fit nothing at serving. The training range of every
column is stored but not checked: `predict` does not warn when a song falls outside it,
which a deployed service would monitor (Lecture 13, slide 40).
