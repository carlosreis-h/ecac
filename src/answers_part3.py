"""The answers of notebooks/03_representations.ipynb, one entry per question number.

Each answer quotes only numbers printed by a cell above it in the notebook.
"""

PENDING = "_Answer to be written from the output above._"

ANSWERS: dict[str, str] = {}

ANSWERS["12.4"] = """
**How the representations were joined.** Each representation is a set of blocks: four
engineered (audio, lyrics, covers, metadata) and three learned (PANNs, MiniLM,
ResNet-50). The joined representation places the seven blocks side by side through
`BlockScaler`. Every column is imputed with its training median and standardised, then
each block is divided by the square root of its width, so that every block carries the
same total variance, 1 (Lecture 9, rule 6). Without that step each standardised column
brings one unit: the two 2048-column blocks bring 44.8 % of the variance each, and the
four engineered blocks 2 % together.

**Did it prevent the domination?** For the distance, yes, by construction: every block
contributes the same expected amount to a squared distance. For PCA it overcorrects,
and the numbers above show it.

- Not weighted, the 16 components of both | PCA load 59.5 % on the ResNet-50 block and
  30 % on PANNs: the large blocks dominate, as feared.
- Weighted, they load 91 % on the four engineered blocks, 32 % on the 7 metadata columns
  alone.

Equal total variance is not equal weight per direction. A narrow block concentrates
its unit of variance in a few directions, which PCA takes first; a 2048-column block
spreads its unit thinly over many. PCA follows variance per direction, not per block.

**What it changed in the score: nothing measurable.** both | PCA | d = 16 scores 0.602
weighted and 0.647 not weighted (+0.045, [−0.068, +0.159]); both | LDA | d = 3 scores
0.678 and 0.697 (+0.019, [−0.027, +0.064]). LDA moves less because it rescales every
direction by the spread inside the classes; only its shrinkage target depends on the
units.

The weighting does change how Experiment 3 reads. Not weighted, the joined
representation scores like the learned one (0.647 against 0.643 for PCA at 16; 0.697
against 0.700 for LDA), because the embeddings dominate it. Weighted, it scores lower.
Either way, joining adds nothing to the learned representation. The option that
balances both the distance and PCA would be to reduce each block to the same dimension
before joining (Lecture 9: "weight each block, or reduce it"). The final model uses the
learned representation alone, so the choice does not reach it.
"""

ANSWERS["10.1"] = """
**Coverage.** Each domain goes beyond the minimum of the brief:

| domain | columns | groups covered | brief asks |
|---|---|---|---|
| audio | 39 | dynamics, tone colour, rhythm, harmony, melody | 10 columns, 4 groups |
| lyrics | 24 | content, style, structure, semantics | 10 columns, 3 groups |
| covers | 21 | colour, texture, composition, content (and an availability flag) | 10 columns, 3 groups |
| metadata | 7 | the columns kept in 3: duration, release year, their missing indicators, three title statistics | |

The documentation table says, for each feature or group of features computed the same
way, what it measures, how, with which parameters, and the axis of Figure 1 it was
expected to inform. All the features are stateless functions of one file, so the
matrices are computed once for every song.

**Does the data support the expected axis?** On the 910 training songs, each feature was
correlated with valence and with arousal (Spearman, Benjamini–Hochberg over the 91
features). The expected axis is confirmed for 57 % of them, unevenly across domains:

- **Audio (77 % confirmed)** informs arousal above all. The first MFCC correlates +0.54
  with arousal and +0.25 with valence; the spectral centroid +0.54 and +0.31; the onset
  rate +0.42 and +0.30. Most audio features correlate with both axes, always more
  strongly with arousal.
- **Lyrics (42 %)** hold the valence features: VADER's negative score (−0.41 with valence,
  −0.20 with arousal), the share of negative words (−0.41), the VADER compound (+0.39),
  and the Warriner lexical valence (+0.31 with valence, +0.06 with arousal), the cleanest
  valence feature of the set. Two expectations failed. The length of the lyric (words
  +0.42, lines +0.40 with arousal) was expected to inform neither axis, yet energetic
  songs carry more words. And the type–token ratio is negative on both axes (−0.36):
  repetitive lyrics go with lively songs.
- **Covers (33 %)**: 12 of the 21 features inform neither axis. They are the weakest
  domain.
- **Metadata**: none of the 7 columns correlates with either axis. Duration and year were
  expected to, and do not.

This is the division the MERGE authors report: lyrics capture valence better, audio
captures arousal.

**The other outputs.** The box plots show, by quadrant, the eight features with the
largest F statistic: the first two MFCCs, the centroid, the lexical valence, VADER's
negative score, flatness, RMS and chroma entropy. The six audio features split the
quadrants by arousal, Q1 and Q2 on one side and Q3 and Q4 on the other, with Q2 always
at the extreme. The two lyric features split them by valence: the lexical valence is
lower and VADER's negative score higher in Q2 and Q3, the two negative quadrants, again
with Q2 at the extreme. The correlation matrices show strong
redundancy inside the audio block (14 pairs with |ρ| > 0.8, among MFCCs, centroid and
rolloff) and little elsewhere (lyrics 2, covers 4, metadata 1). Computing the features
costs 2.66 s per song for audio (98 minutes for the 2216 songs, mostly pitch tracking),
0.03 s for lyrics and 0.07 s for covers.
"""

ANSWERS["10.2-10.4"] = """
**10.2** One frozen pre-trained model per domain: the models provided with the project,
used without any training on this dataset, which also run in the application of 16.

| domain | model | version | source |
|---|---|---|---|
| audio | PANNs CNN14, 32 kHz | `Cnn14_mAP=0.431.pth` | Zenodo record 3987831 (code: qiuqiangkong/audioset_tagging_cnn) |
| lyrics | all-MiniLM-L6-v2 | commit `1110a243` | huggingface.co/sentence-transformers |
| covers | ResNet-50 | torchvision `IMAGENET1K_V2` | pytorch.org |

**10.3** What each was trained for, and how far that is from emotion:

- **PANNs** learned to tag 2 million ten-second YouTube clips with 527 sound classes
  (AudioSet). Seven of those classes are musical moods, which makes its task the closest
  of the three. The table of its mood outputs shows how close, and on which axis.
  "Angry music" averages 0.208 in Q2 against 0.005 or less elsewhere. "Sad" and "tender
  music" rise in Q3 and Q4 (0.023 to 0.037) and almost vanish in Q1 and Q2. "Exciting
  music" is high in Q1 and Q2 (0.027, 0.028) and low in Q3 and Q4. The mood outputs
  therefore follow arousal (exciting +0.63, sad −0.60, tender −0.57), while "happy music"
  hardly moves across quadrants (Q3 0.016, as much as Q1). The task is close to emotion
  on the arousal axis and far from it on valence.
- **MiniLM** learned to place texts with similar meaning close together, from about a
  billion pairs of related sentences: questions and answers, titles and abstracts,
  paraphrases. Emotion words are part of a lyric's meaning, so some valence survives,
  but the model was trained on prose about topics, not on verse about feelings.
- **ResNet-50** learned to name the object in a photograph among 1000 ImageNet classes.
  That is the furthest task from emotion: two covers showing a face get close vectors
  whatever their mood. It is also trained to ignore changes of colour and lighting,
  which is much of what a cover uses to convey mood.

The same order appears in 12.6: the chosen cell reaches 0.649 on audio alone, 0.567 on
lyrics alone and 0.349 on covers alone.

**10.4** What each model expects, what was done to meet it, and what that cost:

| model | expects | what was done | what was lost |
|---|---|---|---|
| PANNs | mono waveform at 32 kHz, 10-second windows, 64 mel bands from 50 Hz to 14 kHz | mp3 decoded, stereo averaged to mono, files at 22.05 and 44.1 kHz resampled to 32 kHz, the 30-second excerpt cut into 10-second windows, the window vectors averaged | the stereo image; everything above 14 kHz (and above 11 kHz in the files recorded at 22.05 kHz, which never had it); the order of events inside the excerpt, through the average |
| MiniLM | text, at most 256 word pieces per input | each lyric cut into pieces of whole lines that fit, each piece embedded, the vectors averaged in proportion to their length and rescaled to length 1 | 1027 of the 2216 lyrics needed more than one piece (up to six), so the relation between their parts reaches the vector only through the average; the line layout, and with it the visible structure of verse and chorus |
| ResNet-50 | RGB image, short side resized to 232, centre crop 224 × 224, normalised with the ImageNet mean and SD | covers (mostly 600 × 600, some 1200 × 1200) resized and cropped exactly so | fine detail and small text, through a 3- to 5-fold downsampling; the borders, about 3.5 % on each side, cut by the crop, and more on non-square covers |
"""

ANSWERS["10.5"] = """
Five columns hold comma-separated lists. Their size, on the training songs:

| column | distinct tags | tags per song (median) | held-out tags outside the training vocabulary |
|---|---|---|---|
| `Moods` | 207 | 5 | 2 % |
| `MoodsAll` | 214 | 13 | 1 % |
| `Genres` | 78 | 1 | 8 % |
| `Themes` | 147 | 4 | 6 % |
| `Styles` | 350 | 3 | 25 % |

**Encoding.** A list becomes a multi-hot vector, one binary column per tag (Lecture 7,
rule 4). The vocabulary is a fitted object, so it is learned from the training part of
each fold, keeping tags seen at least five times. A tag of a held-out song that is not
in the vocabulary is ignored, and the last column shows how often that happens: rarely
for the moods, for a quarter of the tags of `Styles`, whose vocabulary is long-tailed.

**Which of them can be used at all: none in the model.**

- `Moods` and `MoodsAll` are the label in another form: the labels were built from these
  AllMusic tags, and either one alone reaches a macro F1 near 0.9 (3.3).
- `Genres`, `Themes` and `Styles` are AllMusic editorial tags. They leak the label one
  step removed (0.52 to 0.66 alone, 3.3), and a song that is not yet in a catalogue has
  none of them (16.4).

They are encoded here for the analysis of 3.3 and to answer this question, and they
stay out of every representation of the grid.
"""

ANSWERS["10.6"] = """
In three ways, each one checked.

1. **The extractors fit nothing.** One model at a time, two test songs were run alone,
   with no other song loaded, and each result was compared with the row of the matrix
   computed for every song at once. The largest difference is 5·10⁻⁶ (the rounding of
   the stored CSV). A vector that does not depend on the other songs cannot carry
   anything learned from them, so computing it for the test songs fits nothing on them.
   The same holds for the engineered features, which are functions of one file, and for
   the Warriner norms, an external word list.
2. **Every fitted step is a step of the pipeline**: the medians, means, SDs and block
   weights of `BlockScaler`, the selection, PCA, LDA and the kNN itself (the step list
   printed above). They are fitted on the training part of each fold, inside
   cross-validation, and on the 910 fitting songs for the final model.
3. **The fitting songs contain no test song** (0 in common, checked). The test songs
   enter no fit, and their predictions are scored by `score_test.py` only, once, in 14.2.

The axis check of 10.1 reads `Arousal` and `Valence`, but only for the training songs,
and only to describe features, never as an input.
"""

ANSWERS["11.1"] = """
Each method keeps 15 of the 91 engineered features of the training songs (table above).

| pair | features in common |
|---|---|
| filter (F) and filter (mutual information) | 11 |
| filter and embedded | 10 |
| wrapper and embedded | 7 |
| filter and wrapper | 6 |
| all three | 5 |

They agree only in part. The filter and the embedded method, both fitted to the
quadrant column by column or linearly, largely agree. The wrapper, which asks the kNN
itself, goes its own way.

**Five features survive all three**: `audio:mfcc_01_mean` and `audio:flatness_mean` on
the arousal side, `lyrics:vader_neg` and `lyrics:lex_valence_mean` on the valence side,
and `lyrics:n_lines`. That is a small model of the plane, one axis from each domain, as
10.1 predicted.

Forward selection with the kNN took 45 s in this run, for 1260 subsets each
cross-validated three times (a timing, so it moves from run to run). The L1-penalised
logistic regression (193 iterations) kept 38 of the 91 coefficients non-zero.
"""

ANSWERS["11.2"] = """
Yes. The rankings agree only moderately. The Spearman correlation is 0.81 between F and
mutual information (two filters), but 0.62 between F and the size of the lasso
coefficient, and 0.48 between mutual information and the lasso.

The wrapper kept seven features that neither other method kept. Three of them have a
lasso coefficient of exactly zero: the GLCM energy, the mean hue and the skin share of
the cover, the first two with an F statistic below 3. The lasso is linear, and of a group of correlated
features it keeps one almost arbitrarily (Lecture 11, rule 4), which matters here,
where the audio block has 14 pairs above |ρ| = 0.8. The kNN uses a feature through
distances, in neighbourhoods: a feature that is useless alone and to a linear model can
still decide which songs are neighbours once the strong features are in.

A ranking measures the usefulness of a feature to the model that made it (Lecture 11,
rule 1), so the embedded method selects for a linear model, not for the kNN that will
use the features.
"""

ANSWERS["11.3"] = """
The filter: ANOVA F with `SelectKBest`, keeping d features. Inside the grid it is
refitted on the training part of every fold of every cell, in milliseconds. It is
deterministic, and it returns exactly the d columns the comparison at equal dimension
needs. It also works on any representation, including 4480 embedding coordinates.

The wrapper would have to be refitted at the same places, and the cost explodes.
Forward selection to d features means p + (p − 1) + … + (p − d + 1) subsets, each
cross-validated, inside every inner and outer fit of the nested cross-validation. At the
rate measured in this run (11.9 ms per subset and fold, from the timing of 11.1):

- engineered, d = 32: 144 960 kNN fits per cell, 0.5 hours, still affordable;
- learned, d = 32: 8.6 million fits, 28.4 hours for that one cell;
- the eight selected cells of the learned and joined rows together: about 106 hours.

Beyond the time, a wrapper that compares thousands of subsets on the same songs chooses
by luck as much as by merit (the selection bias of 7.3).
"""

ANSWERS["11.4"] = """
**How many dimensions can LDA produce?** At most C − 1 = 3 with four classes. LDA
looks for the directions that separate the class means, and four means span at most a
three-dimensional space. Its column of the grid is therefore filled at d = 3 only.

**Which one uses the labels?** LDA, which is supervised. PCA keeps the directions of
largest variance without looking at the quadrant. That is a requirement on the
protocol: LDA fitted outside the folds would put the held-out songs' labels into the
projection, a direct leak, and PCA fitted outside would leak their features, a milder
one. Both are steps of the pipeline here, fitted on the training part of each fold
(Lecture 10, rule 5). LDA also needs regularising when the columns outnumber the songs.
`src/lda.py` shrinks the within-class covariance with the Ledoit–Wolf weight and solves
the problem in the space spanned by the training songs. It was checked against the
direct solution (same projection) and takes 2 s per fit instead of about 100.

**Explained variance** (figure):

| representation | variance kept at d = 3 / 8 / 16 / 32 | components for 90 % |
|---|---|---|
| engineered | 0.23 / 0.45 / 0.65 / 0.85 | 40 |
| learned | 0.08 / 0.14 / 0.21 / 0.30 | 442 |
| joined | 0.15 / 0.30 / 0.44 / 0.58 | 269 |

The learned variance is spread over hundreds of directions. Variance kept is not the
criterion, though: the number of components is chosen by the score (Lecture 10, rule 3),
and 12.3 shows that eight learned components score as well as 32.

**The projections.** PCA mixes the quadrants in both representations, with Q1 and Q2 on
one side and Q3 and Q4 on the other, roughly the arousal axis. LDA separates them. On
the engineered features Q2 stands apart, Q1 below, and Q3 and Q4 overlap. On the
learned features the four classes become four tight, separate clouds. That last picture
is the warning, not the result: it shows the songs LDA was fitted on, with 4480 columns
for 910 songs, where any four groups can be pulled apart. On songs left out of the
fitting, the same transformation scores 0.700 (Section 12), far from the perfect
separation the picture suggests. This is why LDA must be fitted inside the folds.
"""

ANSWERS["11.5"] = """
Nothing that can be named. A coordinate of the PANNs, MiniLM or ResNet-50 vector is the
activation of one unit of a layer trained for another task. The network spreads what it
represents over many units, and the same network trained again from another random
start would hold the same information in other coordinates, rotated and mixed. Only the
relations between whole vectors are stable: which songs are close, at what angle
(Lecture 9, rule 5).

Three consequences for selecting among them:

1. A filter can still rank the coordinates, and the ranking measures something real:
   how far that unit separates the quadrants on these songs. But the kept set has no
   interpretation, and another sample of songs could keep other coordinates for the
   same information.
2. The check of 10.1, whether a feature informs the axis it was expected to inform,
   cannot be made for a coordinate that was never expected to inform anything.
3. A transformation that combines every coordinate suits an embedding more naturally
   than picking coordinates one at a time, because it works with directions, which is
   how the embedding stores information. The grid bears this out without making it
   absolute. On the learned row, selection and PCA reach similar scores (PCA minus
   selected from −0.050 to +0.050, no interval excluding zero), and LDA, which combines
   every coordinate under the guidance of the labels, beats both by a wide margin
   (12.2).
"""

ANSWERS["11.6"] = """
kNN gives every dimension the same weight, so a distance in d dimensions adds up d
differences. The table measures the consequence on these songs: the ratio between the
distance from a song to its nearest neighbour and to its farthest one, for random
subsets of the standardised columns.

| d | 4 | 8 | 32 | 128 | 512 | 4571 |
|---|---|---|---|---|---|---|
| nearest / farthest | 0.004 | 0.016 | 0.054 | 0.214 | 0.314 | 0.377 |

(At d = 1 and 2 the ratio is 0 because several songs share exactly the same values.)

As the dimension grows, every song moves away from every other one by a similar amount.
The nearest neighbour is hundreds of times closer than the farthest at d = 4, and less
than three times closer with all the columns. With about 730 songs per training fold,
the space is nearly empty: there are not enough songs for the near ones to be truly
near (Lecture 10, rule 1).

That is why no representation is compared at its native dimension. The engineered
representation has 91 columns and the learned one 4480. At those sizes the comparison
would mix two effects, the quality of the representation and the loss of contrast of
its dimension, and would favour the narrower one for the wrong reason. Bringing every
cell to the same d (3, 8, 16, 32) leaves only the first effect (Lecture 10, rule 6).
"""

ANSWERS["12.1-12.3"] = """
The grid is above: one table per dimension, the score against dimension, the ten best
cells and the paired readings. Every cell is a condition, artist-disjoint, with the
same outer folds.

**12.1 Which representation wins?** The learned one, under every treatment. The best
cell is **learned | LDA | d = 3**: macro F1 0.700 ± 0.052, accuracy 0.778. Reading the
rows (Experiment 3), learned minus engineered is positive in all 9 comparisons. It is
clearly positive under PCA at d = 3 (+0.093, interval [+0.012, +0.173]) and d = 16
(+0.097, [+0.016, +0.177]), and at the edge under LDA (+0.055, [+0.000, +0.110]). Under
selection it ranges from +0.006 to +0.052, with intervals that include zero.

Joining both representations never beats the learned one alone (from −0.022 to −0.046,
every interval including zero). The 91 engineered columns add nothing the embeddings do
not already carry, once the blocks are balanced. The winner does not change with the
treatment, but the margin does: under selection at small d the rows tie, because in the
joined representation the filter picks the same learned columns (d = 3 and 8 give
identical scores).

**12.2 Does the best treatment depend on the representation?** In part. LDA is the best
treatment for all three representations, by a wide margin at d = 3: LDA minus PCA is
+0.215 [+0.066, +0.364] for engineered, +0.177 [+0.074, +0.280] for learned and +0.191
[+0.053, +0.328] for the joined one. It is the only treatment that knows the target, and
three dimensions are exactly what it needs to separate four classes.

Between selection and PCA, the answer depends on the representation:

- **engineered:** selection beats PCA (PCA minus selected −0.130 [−0.228, −0.033] at d = 3
  and −0.044 [−0.080, −0.008] at d = 16). These features have meanings, and a filter can
  keep the ones that inform the plane (11.1). PCA keeps the directions of largest
  variance, which belong to the correlated audio descriptors (10.1), and at d = 3 it
  keeps only 23 % of the variance anyway.
- **learned and joined:** neither wins (all intervals include zero, the best +0.050 for
  PCA at d = 8). An embedding spreads its information over directions (11.5), so
  combining coordinates loses nothing against picking them.

**12.3 How few dimensions?** Three, with LDA. Without labels, PCA on the learned
representation reaches its level at d = 8 (0.632, then 0.643 at 16 and 0.620 at 32),
while 3 components are not enough (0.523). Selection still gains up to d = 32 (0.573,
0.582, 0.630, 0.645), because single coordinates carry little each.
"""

ANSWERS["12.5"] = """
The distance is a hyperparameter chosen inside each fold, so the table counts, over the
dimensions tested, which distance and weighting each cell preferred most often.

- **PCA cells** prefer the Euclidean distance (3 of 4 dimensions in every
  representation), with distance weighting. PCA is a rotation of the standardised data,
  and the Euclidean distance is the one a rotation leaves unchanged. The components are
  uncorrelated and of decreasing spread, the setting the Euclidean distance assumes.
- **Selected cells** prefer the Manhattan distance (3 or 4 of 4), also with distance
  weighting. They keep original columns, with heavy tails (spectral descriptors, counts
  of words), and a sum of absolute differences lets one large difference dominate less
  than a sum of squares.
- **LDA cells** use uniform weights. The distance is Euclidean for the learned
  representation and Manhattan for the others, with three standardised axes, on which
  the two distances barely differ.

So the distance follows the treatment more than the representation: rotations call for
Euclidean, raw columns for Manhattan.
"""

ANSWERS["12.6"] = """
The final cell was chosen by the rule written before the grid was run (D016): the best
cell, unless a cheaper cell lies within one standard deviation of it. Two cells lie
within one SD of learned | LDA | d = 3 (0.700 ± 0.052): itself, and both | LDA | d = 3
(0.678 ± 0.029). The learned representation is also the cheaper of the two to compute
(1.82 s per song against 4.58), so the rule keeps **learned | LDA | d = 3**.

The same cell, on one domain at a time:

| domain | columns | macro F1 | accuracy |
|---|---|---|---|
| audio (PANNs) | 2048 | 0.649 ± 0.040 | 0.729 |
| lyrics (MiniLM) | 384 | 0.567 ± 0.031 | 0.634 |
| covers (ResNet-50) | 2048 | 0.349 ± 0.060 | 0.428 |
| all three | 4480 | 0.700 ± 0.052 | 0.778 |

The audio carries most of the signal, the lyrics a good part, and the covers little,
though more than chance (0.143). The domains are complementary: none alone reaches the
joined 0.700, which adds 0.051 to audio alone. This fits 10.1 and the
MERGE authors: audio sees arousal, lyrics see valence, and a quadrant needs both. The
metadata has no learned block, so it is not repeated here.
"""

ANSWERS["12.7"] = """
Three costs, in the table above:

- **Computing the representation.** Engineered 2.76 s per song, dominated by the pitch
  tracking of the audio. Learned 1.82 s (PANNs 1.36, MiniLM 0.23, ResNet-50 0.23).
  Joined 4.58 s. On a laptop CPU the learned representation is the cheaper one to
  compute.
- **Running a cell.** When the grid was run, the nested cross-validation of an engineered
  cell took 11 to 18 s, and a learned or joined one 85 to 121 s (the last column). The difference is the width of the input
  (91 against 4480 columns) that the scaler and the reduction handle in every fit.
- **What the model needs to run.** After the LDA, the kNN stores each of its 910
  training songs as at most three numbers, whatever the representation. What grows with
  the input is the rest of the pipeline: the statistics of the imputation and the
  scaling, and the LDA projection, one set per input column, 4480 for the learned cell
  against 91 for the engineered one. And the learned representation needs PyTorch and
  512 MB of model weights (PANNs 327, MiniLM 91, ResNet-50 94, printed above), where the
  engineered one needs librosa and scikit-image.

**At what price is the cheaper option still preferable?** Here the comparison is
between engineered | LDA (0.645 ± 0.056) and learned | LDA (0.700 ± 0.052). The
difference is +0.055, interval [+0.000, +0.110], at the edge of significance. The
engineered model is preferable when interpretability or a lightweight deployment matters
more than 0.055 of macro F1: every feature has a name and an expected axis, it runs
without PyTorch, and the part of its pipeline that grows with the input is about 50
times smaller (91 columns against 4480). For this project, whose
application already ships the three frozen models, the gain of the learned
representation is worth its weight, and the rule of D016 chose it.
"""
