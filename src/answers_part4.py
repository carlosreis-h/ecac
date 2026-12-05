"""The answers of notebooks/04_final.ipynb, one entry per question number.

Each answer quotes only numbers printed by a cell above it in the notebook.
"""

PENDING = "_Answer to be written from the output above._"

ANSWERS: dict[str, str] = {}

ANSWERS["13.1"] = """
| condition | macro F1 | recall Q2 | recall Q4 |
|---|---|---|---|
| untreated | 0.700 ± 0.052 | 0.829 | 0.281 |
| SMOTE | 0.694 ± 0.050 | 0.829 | 0.270 |
| random undersampling | 0.703 ± 0.050 | 0.829 | 0.303 |
| ceiling (restored Q2 and Q4) | 0.675 ± 0.031 | 0.937 | 0.584 |

**Per class, where the ceiling is above.** Restoring the songs the subsampling removed
raises the recall of Q2 by 0.108 and that of Q4 by 0.303. Of those gaps, SMOTE recovers
+0 % for Q2 and −4 % for Q4 (it lowers Q4 slightly), and random undersampling +0 % for Q2
and +7 % for Q4. In practice neither remedy recovers anything. Against the untreated
cell, SMOTE gives −0.007 ([−0.020, +0.006]) and undersampling +0.002 ([−0.019, +0.023]),
both inside the noise of the folds.

**In macro F1 the ceiling is not a ceiling.** It scores 0.025 *below* the untreated cell,
with an interval of [−0.158, +0.108], so there is no macro F1 gap for a remedy to recover,
and the question can only be answered per class, as above. The reason is the class
shares printed above. `IMBALANCE.md` says the published dataset has 673 Q2 and 518 Q4
songs, of which 168 and 130 were kept. Restoring the removed songs that remain once
copies are left out (890: 504 Q2, 386 Q4) adds about 820 songs to each training part,
and turns its class shares upside down: Q2 36 % and Q4 27 %, against Q1 19 % and Q3
18 %. The held-out songs keep the subsampled shares: Q1 40 %, Q3 38 %, Q2 12 %, Q4 10 %.

The ceiling therefore measures two things at once: more examples of the rare classes,
*and* a shift of the class prior between the training and the held-out songs. This is
the effect Lecture 12 attributes to resampling (rule 4: resampling shifts the prior).
Changing the class shares of the training songs changes the prior the model learns, and
its outputs stop matching the population it is scored on. The kNN now predicts Q2 and Q4
far more often. That buys their recall with the recall of Q1
(0.860 to 0.758) and Q3 (0.803 to 0.621), and with their own precision (13.2). A ceiling
in the sense of the brief, more real songs of the rare classes, is visible only in their
recall.

**Why the remedies recover nothing here.** Neither adds information. Undersampling
removes Q1 and Q3 songs; SMOTE adds points built from Q2 and Q4 songs already present,
and 13.3 shows that in this space they fall where those songs already are. What the
ceiling has and the remedies cannot make is new, real Q2 and Q4 songs: the gain in their
recall comes from songs, not from rebalancing. Experiment 5 therefore keeps no remedy
(D017; 14.1).

The remedy Lecture 12 places before any resampling is moving the decision threshold
(rule 3), and it has little to act on here. The chosen cell votes with one or three
neighbours (the k per fold in the table above), so its probabilities take two to four
values. The final model, with k = 1, has no threshold to move at all (14.2).
"""

ANSWERS["13.2"] = """
Q2 and Q4 were both cut to a quarter of their published size (`IMBALANCE.md`), and they
are about equally rare here: 111 and 89 of the 910 songs. They behave in opposite ways.

| | recall, untreated | recall, ceiling | precision, untreated | precision, ceiling |
|---|---|---|---|---|
| Q2 | 0.829 | 0.937 | 0.852 | 0.703 |
| Q4 | 0.281 | 0.584 | 0.373 | 0.257 |

**Q2 has a region of its own.** A held-out Q2 song finds 81 % of its 15 nearest training
songs in Q2 (the table above). That is close to the two large classes, Q1 (87 %) and Q3
(82 %). Q2 is high arousal and negative valence, tense or angry music, and that sound is
distinctive. With only 111 songs, untreated, its recall is already 0.829, and its errors
go mostly to Q1 (13 songs), the class that shares its high arousal. Scarcity costs Q2
little: the songs it has are enough to mark out its region.

**Q4 has no region.** A held-out Q4 song finds only 25 % of its nearest training songs in
Q4, against 44 % in Q3 and 31 % in Q1. It lies between the two classes it shares an axis
with: low arousal with Q3, positive valence with Q1. Untreated, 35 of its 89 songs go to
Q3 and 29 to Q1, and only 25 are recalled.

**What restoring them shows.** Restoring Q2 (504 songs, minus those of held-out artists
in each fold, 13.1) raises Q2's recall to 0.937 and takes few songs from the others: 17
Q1 and 26 Q3 songs become Q2. Restoring Q4 (386 songs) raises Q4's recall to 0.584, but
now 95 Q3 songs and 53 Q1 songs are predicted as Q4, and Q4's precision falls from 0.373 to 0.257. More Q4 songs push Q4 into
regions that Q3 and Q1 also occupy.

For Q2 the problem was only the number of songs. For Q4 it is the overlap, and more
songs move the boundary instead of resolving it. This is what `IMBALANCE.md` announced:
one subsampled class is well separated, the other overlaps heavily with a neighbour.
The data say which: Q2 is the separated one, and Q4's neighbour is Q3.
"""

ANSWERS["13.3"] = """
SMOTE makes each synthetic song on the segment between a song of the class and one of its
5 nearest neighbours of the same class. Inside the pipeline it does this in the space
the kNN uses, a space fitted on those same training songs.

The first lines of the output show what that space is for the training songs. Each
training song's 15 nearest training songs are all of its own class (1.000). With 4480
columns and 727 songs, the LDA finds directions that separate the training classes
perfectly, and each class becomes a tight cluster. A training song's nearest training
song lies at a median 0.165; a held-out song's, at 2.662, sixteen times farther. The
figure shows it, in a window drawn around the training and synthetic songs: compact
clusters of training songs, and held-out songs scattered between them. The 8 held-out
songs of 183 that the LDA projects far beyond the clusters fall outside that window, and
the figure counts them.

What this implies for a classifier that then looks for nearest neighbours:

1. **The synthetic songs fall inside their own clusters.** None of the 437 has a real song
   of another class as its nearest neighbour (0.0 %). Interpolating between neighbours can
   only fill the region a class already holds. It cannot extend a class towards where its
   held-out songs actually fall, because nothing in the training songs says where that is.
2. **The kNN then votes with points that do not exist.** For 3.3 % of the held-out songs
   the nearest point is now a synthetic song, for 17 % of the held-out Q2 songs. Such a
   vote is an interpolation of two training songs, not an observation, and one real song
   can lend its label to several synthetic neighbours. The votes are no longer
   independent, and the classifier partly measures its own interpolation.
3. **Here it changes nothing.** In this fold the 1-NN predictions are identical with and
   without the synthetic songs (0.0 % change, accuracy 0.743 both ways): with tight
   clusters far apart, a point added inside a cluster changes which cluster is nearest
   for no held-out song. This is why SMOTE recovers none of the gap in 13.1.

A kNN and SMOTE answer the same question, who is near whom, with the same distance.
SMOTE can therefore give a kNN only what the kNN already sees: a denser version of the
same neighbourhoods. 13.4 shows the other side of the same fact: when the synthetic
songs reach the held-out part, the kNN finds their parents and the score is inflated.
"""

ANSWERS["13.4"] = """
| SMOTE applied | songs scored | macro F1 |
|---|---|---|
| inside each training part (correct) | 910 real | 0.724 ± 0.038 |
| once, to all songs, before the split | 1456 (546 synthetic) | 0.912 ± 0.014 |

The same cell, the same stratified folds and the same matrix. Only the place of the
sampler differs, and the score rises by **+0.188**. Nothing was learned: the second
number is false.

One step is shared on purpose: the median imputation is fitted once on the 910 songs, so
that both conditions read the same matrix. It fills only the cover block of the songs
without a cover, and in the same way for both conditions, so it cannot produce the
difference. Everywhere else the imputer is a step of the pipeline, fitted inside each
fold.

The mechanism follows from 13.3. A synthetic song is a point on the segment between a
real song and one of its neighbours of the same class. When SMOTE runs before the split,
the folds distribute the synthetic songs and their parents at random. A held-out
synthetic song then has its parent, or its parent's neighbour, in the training part, at a
fraction of the usual distance, and a kNN finds it and copies its label. The held-out
part is also 37 % made of songs that are, by construction, easy: they lie inside a cluster
of their own class. The held-out score no longer measures new songs; it measures how
well a kNN recovers the points it was used to build.

The inflation is of the size the course measured with SMOTE before the split and 1-NN
(+0.153 in Lecture 12), and for the same reason: the more a model memorises its training
points, the more a copy of them in the held-out part is worth. In this project the
sampler is a step of an imbalanced-learn pipeline. It runs on the training part of each
fold only, after imputation, scaling and reduction, and never on a held-out part (D019).
The 0.724 of the correct placement is a stratified estimate, close to the 0.722 of the
same cell untreated with stratified folds (14.4). Done properly, SMOTE changes nothing,
as in 13.1.
"""

ANSWERS["14.1"] = """
The table above is the table of 14.1 (also in `outputs/tables/s14_table_14_1.csv`), and
the chart below it shows the same rows as scores with their spread. Each difference is
paired on the same outer folds, with the interval of the corrected t-test, except E1,
whose two protocols use different folds.

- **E1, validation.** Artist-disjoint against stratified, on the baseline: 0.313 against
  0.313. Kept: artist-disjoint. A protocol is not chosen by its score, but by the
  question it answers, and this one is the application's (8.4).
- **E2, preprocessing.** The full preprocessing against the raw columns: 0.284 against
  0.307, −0.024 ([−0.079, +0.032]). The score does not justify it, and it is kept
  anyway: the rules make the values true, and the application can only send what a new
  song has (9.5).
- **E3, the grid by rows.** At LDA and d = 3, learned against both: 0.700 against 0.678,
  +0.022 ([−0.054, +0.099]). The interval includes zero, so the score alone does not
  separate them. The rule of D016, fixed before the grid ran, decides: the best mean,
  unless a cheaper cell lies within one SD. *Both* costs more than *learned*, since it
  needs the engineered extraction as well (12.7), so learned is kept on both counts.
- **E4, the grid by columns.** For learned at d = 3, LDA against the next column, the
  selected columns: +0.127 ([−0.035, +0.290]). Against PCA it is +0.177 ([+0.074, +0.280]),
  an interval that excludes zero. Against selection the interval is wide because the
  difference changes a lot from fold to fold. LDA is kept by D016. The three columns
  need the same three embeddings, which are the real cost (12.7). The reduction itself
  is negligible, at most a product by a 4480 × 3 matrix, so no cheaper cell lies within
  one SD.
- **E5, balancing.** The better remedy, random undersampling, against none: +0.002
  ([−0.019, +0.023]). Not kept (D017): the final pipeline has no resampling step. The
  ceiling row is a reference only, since the restored songs do not exist for the
  application (13.1).

The hyperparameter column gives the k chosen in each outer fold for condition A. The
chosen cell picks k = 1 or 3 in every fold, with Euclidean distance and uniform weights.
The final fit on the 910 songs chooses k = 1 with the Manhattan distance (14.2).

A remark on the rule. D017 asks for an interval above zero before a step is *added*.
The cells of the grid are alternatives, one of which must be chosen, so D016 chooses
among them and the interval only reports how sure that choice is. For learned against
both, and LDA against selection, it is not sure.
"""

ANSWERS["14.2"] = """
**The final pipeline** (`outputs/final_config.json`, printed above) holds only what earned
its place:

1. the learned representation: the PANNs CNN14 audio embedding (2048), the MiniLM lyric
   embedding (384) and the ResNet-50 cover embedding (2048), 4480 columns (12);
2. per block, median imputation, standardisation and a weight of 1/√p, so each block
   counts the same in the distance (12.4);
3. regularised LDA to 3 dimensions (12; D029);
4. no resampling (13; 14.1);
5. kNN.

Each part comes from a rule fixed before the test was scored: D016 for the cell, D017 for
the remedy. The cell above writes the configuration from the files of 12 and 13. If the
test had been scored with a different configuration, the same cell would stop with an
error.

**Hyperparameters.** The 64 settings of 7 (k odd from 1 to 31, Euclidean or Manhattan,
uniform or distance weights) are searched with the protocol of 8, artist-disjoint 5-fold
cross-validation, on the fitting songs. The search chooses Manhattan, k = 1 and uniform
weights, with a cross-validated macro F1 of 0.705. The pipeline is then refitted on all
of them and stored in `outputs/models/final_pipeline.joblib`.

**910, not 914.** Four of the 914 songs are left out of every fit (D023, 4.1): three are
byte copies of test songs and one is a second copy of a training recording. Fitting on a
copy of a test song would be fitting on the test.

**Scored once.** `score_test.score_once` wrote the predictions and
`outputs/TEST_SCORED.lock` at 2026-12-03T23:52:50, with the SHA-256 of the configuration.
Every later run of this notebook reads the stored predictions, and stops if the
configuration has changed since. Sections 14.3 to 16 read that one result. What they fit
afterwards is fitted on the training songs only and changes no decision: the
cross-validations of 14.4, 14.7 and 16.1, the baseline of 14.6, and the application's
model, which `train` refits on the same 910 songs (16.1).

**On k = 1.** The score against k (the chart below 14.7) is flat: 0.705 at k = 1 and
between 0.679 and 0.698 for k = 3 to 31. From k = 1 to 9 the scores lie within 0.012 of
each other, a fifth of the SD over the folds (about 0.05). k is chosen by noise here, and
it hardly matters which.

**The decision.** The predicted quadrant is the quadrant of the nearest training song.
With one neighbour the probabilities are 0 or 1, so there is no threshold to choose on
the training songs or to ship with the pipeline (Lecture 6, rule 5; Lecture 13,
slide 27). What the application reports beside the quadrant is a confidence read from a
wider neighbourhood, checked out of fold before it was used (16.1).
"""

ANSWERS["14.3"] = """
On the 409 test songs:

- **macro F1 0.734**, 95 % bootstrap interval **[0.683, 0.782]** (2000 resamples of the
  test songs, percentiles 2.5 and 97.5);
- **accuracy 0.787**, 95 % Wilson interval [0.745, 0.824].

Macro F1 is not a proportion: it averages four per-class F1 scores, one of them over 41
songs. The bootstrap resamples the songs and recomputes it, so its interval carries the
uncertainty of every class, the rarest included. Accuracy is a proportion of 409 songs,
for which the Wilson interval is the standard; unlike the normal approximation, it never
leaves [0, 1].

Both intervals treat the test songs as independent. Songs by the same artist are not
quite independent (223 test songs share an artist with the fitting songs, and others
share one among themselves), so the real uncertainty is somewhat wider than shown.
"""

ANSWERS["14.4"] = """
| estimate | macro F1 |
|---|---|
| validation: nested, artist-disjoint, chosen cell | 0.700 ± 0.052 |
| the same cell with stratified folds | 0.722 ± 0.029 |
| **test** | **0.734 [0.683, 0.782]** |
| test songs whose artist is among the fitting songs (223) | 0.755 [0.681, 0.817] |
| test songs by a new artist (186) | 0.704 [0.629, 0.768] |

The test is 0.034 above the validation. Three forces separate them:

1. **Choosing the best among many conditions pushes the validation up**, and so the test
   below it. The chosen cell is the best of 27 in the grid, and the best of several
   noisy estimates carries the luck of the folds that the test, with everything fixed,
   does not repeat. In 7.3 this effect was about 0.01 over 64 close settings.
2. **Artists shared between the test and the fitting songs push the test up.** 223 of the
   409 test songs (54.5 %) are by an artist among the fitting songs, while the
   artist-disjoint validation never had one. The same cell with stratified folds, where
   artists are shared as in the test, gives 0.722 instead of 0.700. Within the test,
   the songs with a shared artist score 0.755 and the others 0.704, with overlapping
   intervals.
3. **The size of the test partition pushes in no fixed direction**: it widens the
   interval. 409 songs give an interval 0.098 wide, and the smallest class has 41 songs
   (14.7).

**Which dominates.** In size, the third: the validation score 0.700 lies inside the test
interval, so the test cannot tell the model's score from the validation estimate. In
direction, the second: the test lands where 8.3 said it would, near the stratified
estimate (0.722) and above the artist-disjoint one. The first force would put the test
below the validation, and it is not visible; if present, it is smaller than the effect
of the artists.

The near copies across the boundary found in 4.1 and 4.5.1 belong to this second force:
the remixes kept in training, and the 31 groups of identical covers with songs on both
sides (83 of the 84 groups of identical covers are by a single artist). Their weight is
small here. The cover
block accounts for a drop of 0.033 in macro F1 (15.1), so a copied cover can move few
predictions.

The help from a shared artist is not the model finding that artist's songs: the nearest
training song of a test song is by the same artist for 3 of the 409 (15.3). The
validation of 8 was right to exclude shared artists. The test, which includes them, is
the more optimistic of the two numbers. For a song by an artist never heard, the
estimates are the 0.700 of the validation, a little high if the first force acts, and
the 0.704 of the new artists of the test, measured once.
"""

ANSWERS["14.5"] = """
| class | precision | recall | F1 | test songs |
|---|---|---|---|---|
| Q1 | 0.853 | 0.836 | 0.844 | 159 |
| Q2 | 0.855 | 0.839 | 0.847 | 56 |
| Q3 | 0.804 | 0.804 | 0.804 | 153 |
| Q4 | 0.422 | 0.463 | 0.442 | 41 |

**The pair most confused is Q3 and Q4**, in both directions: 29 songs (16 Q4 songs
predicted as Q3, 13 Q3 songs predicted as Q4). Next come Q1 and Q3 (23) and Q1 and Q4
(18). Q2 is the clearest class: 8 confusions with Q1, 8 with Q3 and 1 with Q4. That is the
picture of 13.2: Q2 has a region of its own, Q4 does not.

**Would a person confuse the same pair?** Q3 (sad, low arousal, negative valence) and Q4
(calm, low arousal, positive valence) share the arousal axis and differ only in valence.
A slow, quiet song can be heard as melancholic or as serene, and listeners agree on
valence less than on arousal. The MERGE authors report that audio captures arousal and
lyrics capture valence: telling Q3 from Q4 needs the lyrics more than any other pair. So
yes, Q3 and Q4 is the pair a person would confuse, and for the reason the model does:
the sound alone does not settle it.

Q1 and Q3 differ on both axes, and a person would rarely confuse a lively happy song with
a slow sad one. The model does so 23 times. A plausible part of it is songs where the
music and the words point in different directions, for example sad words over a lively
arrangement: the audio and lyric blocks then pull the prediction towards different
quadrants (15.1).
"""

ANSWERS["14.6"] = """
| on the 409 test songs | macro F1 | accuracy |
|---|---|---|
| always Q1 (the majority class of the fitting songs) | 0.140 | 0.389 |
| the baseline of 7 (numeric metadata, k = 1) | 0.310 | 0.406 |
| **final pipeline** | **0.734** [0.683, 0.782] | **0.787** |

The baseline of 7 is barely above the majority class in accuracy, while the final
pipeline nearly doubles it. On the same songs, the final pipeline is right where the
baseline is wrong 189 times, and the reverse happens 33 times (McNemar χ² = 108.2 with
one degree of freedom, p far below 0.001). The baseline was fitted here only for this
comparison, after the test was scored; it changes no decision.

**The published result: 81.74 % F1**, for MERGE Bimodal Complete, with a neural network on
audio and lyrics, on the 70-15-15 partition [1]. **Is the comparison legitimate?** Not
as a comparison of models. The target is the same, the quadrant, but nothing else is:

- **the data:** the tables here are damaged, and Q2 and Q4 were subsampled to a quarter
  (4.04:1 between the largest and smallest class), where the published set is nearly
  balanced. Q4, the class that suffers most here (14.5), lost three quarters of its songs;
- **the partition:** this test holds 409 songs, 31 % of the dataset, not the 15 % test of
  70-15-15, and the training part is smaller;
- **the classifier:** a network trained on two modalities, against a kNN on frozen
  embeddings, fixed by the brief;
- **the score:** the brief does not say how their F1 averages the classes. On balanced
  classes the averages barely differ; at 4:1 they do.

What the comparison permits is an order of magnitude: 0.73 here and 0.82 there are of
the same order. It does not permit saying that this model is close to the published one,
or 0.08 worse, since the gap mixes four differences, and the data alone could account for
all of it.
"""

ANSWERS["14.7"] = """
| class | test songs | recalled | recall | 95 % Wilson interval |
|---|---|---|---|---|
| Q1 | 159 | 133 | 0.836 | [0.771, 0.886] |
| Q2 | 56 | 47 | 0.839 | [0.722, 0.913] |
| Q3 | 153 | 123 | 0.804 | [0.734, 0.859] |
| Q4 | 41 | 19 | 0.463 | [0.321, 0.613] |

With 41 songs, the recall of Q4 is known only to lie somewhere between one third and
three fifths. Its interval is 0.292 wide, two and a half times that of Q1.

What the intervals permit:

- **Q4 is recalled worse than every other class.** Its upper bound (0.613) lies below
  the lower bound of each of the others (0.722 to 0.771). This conclusion survives the
  small sample.
- **Q1, Q2 and Q3 cannot be ranked.** Their intervals overlap. Q2's recall of 0.839 is the
  highest point estimate, and with 56 songs it could be anywhere from 0.72 to 0.91.
- **The test does not show that Q4 improved on the validation.** Out of fold, Q4 was
  recalled for 25 of 89 songs (0.281, Wilson [0.198, 0.382]; second table). The test's
  19 of 41 looks much better, but its interval starts at 0.321, inside the
  validation's. Two samples this small cannot tell the two numbers apart. For the
  other three classes the test and validation intervals overlap as well: the test
  confirms the validation, it does not refine it.
- **Precision and F1 of Q4 are even less certain**: precision 0.422 rests on the 45 test
  songs predicted as Q4.

As `IMBALANCE.md` warns, a per-class figure on a class this small means little without
its interval. The honest summary for Q4 is "about half, give or take a sixth", not
"0.463".
"""

ANSWERS["15.1"] = """
**The method.** Permutation importance on the 409 test songs, with the fitted pipeline
and nothing refitted: the drop in macro F1 when a group of columns is shuffled between
songs, over 30 shuffles. kNN has no coefficients, and permutation works on any model.
The 4480 columns are embedding dimensions with no meaning one by one and strongly
correlated within a block, so each block is shuffled as a whole. Shuffling one dimension
alone would let its correlated neighbours stand in for it and show nothing.

| block | columns | drop in macro F1 |
|---|---|---|
| audio (PANNs) | 2048 | 0.338 ± 0.026 |
| lyrics (MiniLM) | 384 | 0.188 ± 0.019 |
| covers (ResNet-50) | 2048 | 0.033 ± 0.013 |

The model rests on the audio first and the lyrics second. The covers add a little: their
drop is small but 2.5 SD above zero, consistent with the 0.349 they reach alone (12.6).

**The direction.** An embedding dimension has no direction one can name, so the
direction is read through the named features of 10.1. For each, it is the Spearman
correlation, over the test songs, between the feature and the arousal and valence the
model predicts (P(Q1) + P(Q2) for high arousal, P(Q1) + P(Q4) for positive valence):

- **Arousal follows the sound:** a brighter spectrum (centroid +0.59, rolloff +0.46), the
  first MFCC (+0.58), a less tonal and noisier signal (chroma entropy +0.53, flatness
  +0.41), more onsets (+0.43), and wordier lyrics (+0.46 words, +0.44 lines). Loud,
  bright, dense, percussive music is predicted as high arousal.
- **Valence follows the words:** the negativity of the lyrics, VADER negative score
  −0.41 and share of negative words −0.41, while their correlation with the predicted
  arousal is weaker (−0.09 and −0.26).

This is the division of labour the MERGE authors describe: audio for arousal, lyrics for
valence. It also shows why the lyrics block matters despite its 384 columns, since
valence would otherwise rest on the sound.

**What this is not.** The correlations describe the model's output, not causes. A
feature can correlate with the prediction because it correlates with what the embedding
captures. The direct test is the permutation itself: corrupt a block, and the model gets
worse by the amount in the table.
"""

ANSWERS["15.2"] = """
The final kNN decides with one neighbour, so each explanation is one training song, its
quadrant and its distance. The four distances are measured where the kNN measures them,
in the three LDA axes of the final model and with the Manhattan distance, so they
compare with each other. They do not compare with the medians of 13.3, which were
measured with the Euclidean distance in the LDA of one fold.

**Right: Elvis Presley, "Welcome to My World" (Q4, predicted Q4).** Its nearest training
song is Rosanne Cash, "One Step Over the Line", Q4, at 3.20. It is a different artist,
and not a close one. The model places the song in the region of calm, positive songs,
and its neighbour there is of the same class.

**Right: Madonna, "Deeper and Deeper" (Q1, predicted Q1).** Its nearest is Christina
Aguilera, "Come on Over (All I Want Is You)", Q1, at 0.233, more than ten times closer
than the neighbours of the other three songs. Two pop songs, close in the joint space of
audio, lyrics and cover, and of the same class: the case where a kNN is most convincing.

**Wrong: Smokey Robinson, "My Girl" (Q4, predicted Q1).** Its nearest is Van Morrison,
"Call My Name", Q1, at 4.08, the farthest of the four: there was no close neighbour to
copy. The error is on the arousal axis only. Q4 and Q1 share positive valence, and a
warm mid-tempo love song can sit near the arousal boundary. The model kept the valence
and took the more energetic side.

**Wrong: Marianne Faithfull, "Love in the Afternoon" (Q3, predicted Q4).** Its nearest is
Beastie Boys, "Namasté" (written with a broken character in the table, 4.3), Q4, at 3.41. Here the arousal is right, since both songs are low
arousal, and the valence is wrong: this is the Q3/Q4 confusion of 14.5. Whether a quiet
song is sad or serene is settled by its words, and a single neighbour, close in sound,
decided otherwise.

None of the four neighbours is by the same artist. The two errors come from songs with no
close neighbour (distances 4.08 and 3.41), and the most convincing hit from the closest
pair (0.233). The Elvis Presley song is right at a similar distance (3.20), so a far
neighbour is a warning, not a verdict. That is why the application reports a confidence
read from the neighbourhood (16.1) rather than the distance alone.
"""

ANSWERS["15.3"] = """
**The leaking columns of 2.3 and 3.3 are absent.** No column of the model is named after
one, and no metadata column is in it: the learned representation is the three
embeddings, computed from the audio, the lyric and the cover (D028). `MoodsAll` and
`Moods`, which alone predicted the quadrant far too well in 3.3 (macro F1 0.909 and
0.893), never enter. Neither do the other editorial tags (`Themes`, `Styles`, `Genres`),
the tag counts, `Relevance`, or any column derived from them. The permutation of 15.1
agrees: what the model uses is the audio, then the lyrics, then a little of the covers,
all of which a new song has.

**The artist leak of 3.3 is not used either.** If the model recognised artists, a test
song by a known artist would find that artist's songs nearest. Its nearest training song
is by the same artist for 3 of the 409 test songs (0.7 %), and for 1.3 % of the 223 with
a shared artist. The advantage of shared artists in 14.4 does not come from recognising
them.

**Does the model agree with Section 3?** On the leakage, yes: what 3 found suspicious is
absent, and the model does well without it. On what carries the signal, 3 measured
single columns of the metadata table, and every column that was not a leak stayed at or
below 0.287, the duration and the dates among them. The model agrees there too: those
columns are not in the final pipeline, and its signal comes from the media, which
Section 3 did not measure.
"""

ANSWERS["16.1-16.2"] = """
**16.1 The pipeline in the application.** `base_app/student_pipeline.py` is the module the
page calls. `python student_pipeline.py` fits the final pipeline of 14.2 on the 910
fitting songs and stores it in `base_app/model.joblib`. `predict(metadata, audio_path,
lyrics_path, cover_path)` computes the features of one song, passes them through the
stored pipeline and returns:

- `quadrant`, the prediction;
- `probabilities`, one per quadrant, as the page expects;
- `confidence`, the share of the 15 nearest training songs that carry the predicted
  quadrant, and those 15 songs counted by quadrant (the page shows the extra keys under
  "Also returned");
- `note`, when a file is missing (16.5).

The first cell of this section runs `train()` and checks that the application's fit is
the scored pipeline: same hyperparameters, and the same predictions on all 409 test
songs (`True`). It then prints the record stored with the model (item 7 of 16.2).

**The confidence.** The final kNN votes with one neighbour, so its probabilities are 0 or
1 for every song and say nothing about certainty. The neighbourhood does. Out of fold, on
the 910 songs, 84.7 % of the predictions have all 15 nearest training songs in the
predicted quadrant, and those are right 83.8 % of the time. The other 15 % are right
44 % to 47 % of the time, whatever the band. On the test, 84.1 % of the songs have full
agreement, with an accuracy of 0.846. The confidence separates right from wrong with an
AUC of 0.643 out of fold and 0.655 on the test.

So it works as a two-level warning, not as a calibrated probability. "All 15 agree"
means about 84 % right. Anything less means about one chance in two, against one in four
for a guess among four quadrants. The page reports it with that reading, and it was
checked on the fitting songs before being trusted, not tuned on the test.

**16.2 What the application expects, and what had to change.** From `contract.py` and
`app.py`, the application expects:

- a file `student_pipeline.py` with `predict(metadata, audio_path=None,
  lyrics_path=None, cover_path=None)`, returning a dict with `quadrant` and
  `probabilities`;
- metadata as raw strings, exactly as in `metadata.csv`. A blank value is an absent key,
  the quadrant is never sent, and any of the three paths may be `None`;
- nothing fitted while serving: the page only calls `predict`. The model is fitted
  beforehand by `python student_pipeline.py`, and stored objects must belong to the
  module `student_pipeline`, not `__main__`, so the page can load them.

What had to change in the pipeline to meet that:

1. **One implementation of every feature** (D020). The features are computed by the
   project's code in `src/` (`song_features.song_row`), the same functions that built
   the matrices of the notebooks. Two implementations would be two chances of a
   training/serving skew (16.3).
2. **From raw files and raw strings.** The notebooks read precomputed matrices; the
   application starts from an mp3, a text file, a jpg and strings. The cleaning rules of
   4.3 run on the strings, and the frozen models run on the files.
3. **Absent inputs.** A missing field or file becomes NaN, and the medians stored in the
   fitted pipeline fill it. Nothing is computed from the song at hand (16.5).
4. **Speed.** The three frozen models are loaded once, and each embedding is cached by
   the hash of the file and the model name, so the page does not run PANNs twice for the
   same song.
5. **A confidence.** The probabilities of a 1-NN are 0 or 1, so the neighbourhood share
   above was added (D032).
6. **A guard.** The stored pipeline keeps its column order, configuration and
   hyperparameters. `predict` stops with a message if the feature columns no longer
   match the ones it was fitted on.
7. **A record of the artefact** (Lecture 13, slide 26). `model.joblib` also stores, under
   the key `card`, what is needed to know what was deployed: the library versions and a
   hash of the code; the version of the training data (the 910 songs, with hashes of
   their ids, of the fitted matrix and of `metadata.csv`); the input schema, with the
   training range of every column; the decision rule, with no threshold; and the
   evaluation record, with the test figures read from the stored predictions and the
   time of the single scoring. `base_app/MODEL_CARD.md` says the same in prose
   (Lecture 13, slide 40): what the model is for, how it was evaluated and where it
   must not be used.
"""

ANSWERS["16.3"] = """
Ten test songs, drawn at random with the fixed seed, go through `student_pipeline.predict`
from their raw files and raw metadata rows, as the page sends them. Every feature is
recomputed from the mp3, the lyric and the cover, and passes through the stored pipeline,
whose fitted parameters are the scored ones: the training medians, means and standard
deviations, the block weights, the LDA directions and the 910 stored points. They run in
the order they were fitted.

- **Predictions:** the application gives the same quadrant as the notebook for all ten,
  with identical probabilities (largest difference 0).
- **Features:** the values recomputed at serving differ from the rows of the matrices by
  at most 5.0e-06. That is the precision of the matrices, stored with six significant
  digits (the largest difference is printed under the table, with both values), and not
  a skew. A skew is found by comparing feature values computed both ways, as here,
  before it shows in the score (Lecture 13).

Nine of the ten songs are right, and one is wrong in both: `MT0002595792`, true Q1,
predicted Q4. It is the only one of the ten whose confidence is below 1 (0.667: 10 of its
15 nearest training songs are Q4 and 5 are Q1). The confidence flagged the error.

Nothing is fitted at serving. A scaler refitted on a single song would turn every column
into zero and give the same prediction for every song; here the scaler, like every other
step, is the one fitted on the 910 songs.
"""

ANSWERS["16.4"] = """
**None of the fields the model uses comes from a catalogue, because it uses no metadata
field at all.** The final representation is made of the three embeddings, computed from
the audio, the lyric and the cover (D028; 15.3). A song that is not yet in any catalogue
has all three. It has an artist and a title, and could have a duration and a year, but
the model does not read them. `Relevance`, the AllMusic identifiers, the mood and genre
tags and the extraction dates do not exist for such a song, and the model never relied
on them.

**What follows for the model.**

- It can be applied to the song the application receives. Had it needed `Relevance` or a
  tag count, it could not have been used at all: those columns had to go even if they
  raised the score (9.5, D026).
- The metadata form of the page carries no information for this model. 16.5 shows that
  removing `Duration` and `Year`, or sending only `Artist` and `Title`, leaves the
  prediction unchanged. The page still sends the fields, as its contract requires, and
  the pipeline ignores them.
- The engineered representation did use metadata, but only fields a new song has
  (duration, year and title statistics; D026). That rule is what made it deployable. It
  lost the grid to the learned representation (12), so no metadata reaches the final
  model.
"""

ANSWERS["16.5"] = """
**What it does.** It never refuses a song and never fits anything. A blank metadata field
is an absent key, and a missing file is `None`. The features that input would have given
become NaN, and the pipeline fills them with the medians of the 910 training songs,
stored in its fitted imputation step. That is the same imputation every fold of the
notebooks used. When a file is missing, the result also carries a note saying which one
and what was done.

**What happens** (the song of 16.3 that was predicted wrongly, true quadrant Q1):

| inputs | prediction | confidence | nearest 15 training songs |
|---|---|---|---|
| everything | Q4 | 0.67 | 10 Q4, 5 Q1 |
| no `Duration`, no `Year` | Q4 | 0.67 | the same |
| only `Artist` and `Title` | Q4 | 0.67 | the same |
| no cover | Q1 | 0.47 | 8 Q4, 7 Q1 |
| no audio | Q1 | 0.93 | 14 Q1, 1 Q4 |

Removing metadata changes nothing, since the model uses none (16.4). Removing a file
changes the song's position: its block is moved to the centre of the training songs, and
the other two blocks decide.

**Why medians and not a refusal.** A missing cover is ordinary here: 109 of the 1323 songs
have none (4.5). Refusing them would make the application useless for those songs, while
the audio and the lyrics still carry most of the signal (15.1). And why the *training*
medians: they are a fitted parameter of the pipeline, and computing anything from the
song at hand would be fitting at serving.

**What it costs, and why the note is needed.** A median-filled block is not "no
information". It places the song at the centre of that block, and the distance is then
decided by the other blocks plus a constant. The confidence cannot tell that a block was
filled: without the audio it rose to 0.93, here for the right quadrant, but for no good
reason. With the audio missing, the prediction rests on the lyrics and the cover, the two
blocks 15.1 found to carry less of the signal (a drop of 0.188 and 0.033, against 0.338
for the audio). A high confidence then describes the neighbourhood, not the input. The
note puts that next to the number.
"""
