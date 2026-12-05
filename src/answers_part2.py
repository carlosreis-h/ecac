"""The answers of notebooks/02_protocol.ipynb, one entry per question number.

Each answer quotes only numbers printed by a cell above it in the notebook.
"""

PENDING = "_Answer to be written from the output above._"

ANSWERS: dict[str, str] = {}

ANSWERS["7.4"] = """
The table at the end of this notebook records the k chosen in each outer fold by every
condition of this notebook. k moves a lot between conditions:

- metadata as read: k = 1 in most folds;
- the cleaned metadata: anything from 1 to 15;
- the same, standardised: 3 to 5;
- the engineered representation standardised: 3 to 9.

k is the number of neighbours that must vote before the noise around a song averages
out, so a change in the best k is a change in the geometry of the space. Mainly it
reflects how many songs of the same class lie close to a song, and how much of a
distance is noise.

The baseline is the clearest case. Its score falls steadily as k grows, from 0.316 at
k = 1 to about 0.24 from k = 13 on (the table and the score-against-k plot below). The only useful
neighbour is the nearest one, which is what happens when the signal lies in songs that
share an exact value (the same code, the same relevance score) and not in a region of
the space. Every extra neighbour adds a vote from somewhere else, and with Q1 the most
common class, the votes drift towards it.

When cleaning replaces those codes with one imputed median, many songs become
identical in that column, and the chosen k becomes unstable across folds (1 to 15).
This is a sign that the score is flat in k, so the choice is made by noise. A space
where the classes form compact regions gives a clear maximum and a stable k, as the
standardised engineered features (3 to 9) begin to show.
"""

ANSWERS["8"] = """
**8.1** Both estimates, on the pipeline of 7:

| protocol | macro F1 | accuracy |
|---|---|---|
| stratified 5-fold | 0.313 ± 0.035 | 0.400 ± 0.040 |
| artist-disjoint 5-fold | 0.313 ± 0.038 | 0.394 ± 0.034 |
| gap | +0.001 | +0.007 |

The gap is nil here. Yet in the stratified folds, 43 % to 52 % of the held-out songs
have their artist in the training part, so the opportunity to recognise an artist is
there; the metadata columns simply carry almost nothing that identifies one. On the
engineered representation of Section 10 the two estimates are 0.563 ± 0.016
(stratified) and 0.581 ± 0.056 (artist-disjoint). That is still no advantage for the
stratified folds, and the difference is well inside the spread over the folds.

**8.2** They answer two different questions.

- **Stratified:** how well does the model do on a new song by an artist it has
  probably heard already? Artists are shared between the training and the held-out
  songs, as they are in the dataset.
- **Artist-disjoint:** how well does it do on a song by an artist it has never heard?

A model that learns what an artist sounds like, a producer's mix or an album's cover
style, gets credit for it in the first estimate and none in the second.

**8.3** The test partition was not built by artist. 223 of its 409 songs (54.5 %)
have an artist among the training songs (3.5), so it shares artists the way the
stratified folds do, and it should reproduce the **stratified** estimate. If the final
representation recognises artists, its test score should come out above its
artist-disjoint validation score. 14.4 measures this, by scoring the test songs with a
shared artist apart from the others.

**8.4** The application receives a song that is not yet in any catalogue. It may be by
an artist the model has heard, or by one it has not, and nothing guarantees the
former. Its question is the second one, or at least it must not depend on the first.

The rest of the project therefore uses the **artist-disjoint** protocol, in the outer
and in the inner loop (D015), for three reasons:

1. it answers the harder of the two questions, the one the application cannot avoid;
2. it does not reward a representation for memorising artists. That matters for the
   learned embeddings of Section 10, which can recognise a recording style without
   recognising an emotion;
3. on the evidence of 8.1 it costs nothing here: the two estimates agree within their
   spread.
"""

ANSWERS["9.1-9.2"] = """
**9.1** Each step, on the same 910 songs and the same artist-disjoint folds (tables
above):

| step | macro F1 | k per fold | difference from the previous step | 95 % interval (corrected) |
|---|---|---|---|---|
| raw | 0.307 ± 0.028 | 1, 1, 1, 1, 3 | | |
| cleaned | 0.278 ± 0.033 | 15, 9, 1, 15, 5 | −0.030 | [−0.078, +0.018] |
| cleaned, columns decided | 0.293 ± 0.031 | 5, 3, 1, 11, 1 | +0.015 | [−0.082, +0.113] |
| imputed per column | 0.281 ± 0.025 | 5, 3, 1, 11, 1 | −0.011 | [−0.044, +0.021] |
| scaled | 0.284 ± 0.023 | 3, 5, 3, 3, 3 | +0.002 | [−0.017, +0.022] |

**9.2** On the metadata pipeline, the step that moves the score most is the cleaning
(−0.030), but no step can be told apart from the noise of the folds: every interval
contains zero. With two or three columns that carry little signal, there is little for
any step to change.

The same question on the 91 engineered columns shows what scaling does to a kNN. Median
imputation alone gives 0.508 ± 0.034. Imputation and standardisation give 0.577 ± 0.060,
a gain of +0.069 with a corrected interval of [+0.009, +0.130] (p = 0.034). Unscaled,
the spectral rolloff (SD 1585 Hz), the spectral centroid (SD 651 Hz) and its variation
(SD 230 Hz) hold 97.7 % of the total variance. The distance between two songs is then,
in practice, the distance in those three columns: the lyrics, the covers and the rest of
the audio barely count.

Scaling is decisive for kNN in particular because kNN has nothing that could learn how
much each column matters. A linear model fits a coefficient per column, and a tree
splits each column on its own scale. kNN only adds up differences, in whatever units the
columns arrive in, so the units decide which columns count (Lecture 7, rule 2). A scaler
adds no information and removes none; it changes the units, and for a kNN the units are
the model.
"""

ANSWERS["7.1"] = """
The columns that pandas reads as numbers are `Relevance`, `Duration`, `Sample`,
`num_Genres` and `num_MoodsAll`. We use them with median imputation, no scaling and kNN
with k = 5, under five-fold cross-validation stratified by class on the 914 songs. This
gives a macro F1 of 0.291 ± 0.056 and an accuracy of 0.418 ± 0.031 (mean ± standard
deviation over the folds).

The pipeline runs end to end and learns a little. Its accuracy is barely above the
0.400 obtained by always answering Q1 (Section 5), but its macro F1 is about twice the
0.143 of that constant answer, so it does recognise some songs outside Q1.
"""

ANSWERS["7.2"] = """
| | macro F1 | accuracy |
|---|---|---|
| k = 5 | 0.291 ± 0.056 | 0.418 ± 0.031 |
| k chosen inside each fold | 0.313 ± 0.035 | 0.400 ± 0.040 |

Choosing k properly picks k = 7, 1, 7, 1, 1 in the five folds (Euclidean, uniform
weights). The two metrics move in opposite directions: macro F1 rises by 0.022 and
accuracy falls by 0.018.

The class shares explain why. With k = 5 the model answers Q1 for 53 % of the songs,
while Q1 is 40 % of the data, and Q2 and Q4 for only 5 % and 3 %, so their recall is
0.08 each. Five neighbours vote, and in a region where the classes overlap the vote
goes to the class that is everywhere. The chosen model, mostly with k = 1, spreads its
answers more like the classes: Q1 37 %, Q2 10 %, Q4 8 %. Recall rises for Q2 (0.18) and
Q4 (0.15) and falls for Q1 (0.58 to 0.42).

Accuracy counts songs, so losing Q1 songs costs more than gaining Q2 and Q4 songs.
Macro F1 counts classes, so it rewards the rare classes. The grid search maximises
macro F1, which is why it prefers small k here.
"""

ANSWERS["7.3"] = """
Choosing among the 64 settings on the five folds that are then reported gives 0.326.
The nested estimate, where each fold's choice is made without it, gives 0.313. On
labels shuffled at random, where nothing can be learned, the same comparison gives
0.261 against 0.255 on average over five shuffles.

The best of 64 estimates is the maximum of 64 noisy numbers measured on the same songs.
Part of what makes it the best is chance: the folds happen to suit that setting. The
reported number keeps that luck, while the test partition, with the setting fixed,
does not repeat it, so the number does not survive. Here the bias is modest (about
0.01), because the 64 settings are close relatives and 914 songs make each fold
estimate fairly stable. In one shuffle out of five it even went the other way. But in
expectation it always points upward, and nested cross-validation removes it: the inner
loop chooses, and the outer folds never take part in the choice (Lecture 5).
"""

ANSWERS["9.3"] = """
Yes. The clearest case is `Duration`, where the rules of 4.3 must come before any
statistic computed on the column.

- **Scaling before the rules.** As read, `Duration` has an SD of 52 518.6 s, because of
  the milliseconds and the 9999 code. Standardised with that SD, the whole real range of
  durations (48 to 656 s) is 0.0116 standard deviations wide, so every genuine duration
  becomes the same number to a kNN, and only the errors stand apart. After the rules,
  the same range spans 9.59 standard deviations.
- **Mean imputation before the rules** would give the 184 songs with no duration a
  value of 13 306 s (3.7 hours). After the rules the same imputer gives 213 s.

The score does not move in this case (0.285 with the scaler before the rules, 0.285
after). That is because the duration carries little of the signal this pipeline finds,
not because the order is harmless: the distances it computes are different. The order
is fixed by what each step needs. Rules first, since they say which values are real;
then imputation, which needs real values; then scaling, which needs a complete column
of real values; and resampling last, on the scaled space it interpolates in (13).
"""

ANSWERS["9.4"] = """
Applied one family at a time to the raw columns, none of the cleaning steps changes
the score by more than the noise of the folds:

| family | macro F1 | difference from raw (910 songs) | 95 % interval |
|---|---|---|---|
| none | 0.307 | | |
| sentinel codes to missing | 0.306 | −0.001 | [−0.018, +0.017] |
| units converted | 0.308 | +0.001 | [−0.017, +0.019] |
| tag counts rebuilt | 0.299 | −0.008 | [−0.093, +0.077] |
| duplicates and copies of test songs removed (914 → 910) | 0.307 | −0.006, against the 914 songs of 8.1 | different songs, not paired |

On this pipeline no family pays for itself in score. The reason is the same as in
9.1: the metadata columns hold little of the information this kNN can use, so
correcting them changes little. Each family is kept for what it makes true, not for
the score (9.5).
"""

ANSWERS["9.5"] = """
Raw to cleaned lowered the macro F1 from 0.307 to 0.278 (−0.030, interval −0.078 to
+0.018, p = 0.16), and the imputation step moved it from 0.293 to 0.281. Neither
interval excludes zero, so the honest reading is that we cannot tell these steps from
noise. If the drop is real, it means the raw values carried something the cleaning
removed. The likely candidate is the errors themselves: a 0, a −1 or a length in
milliseconds marks the songs from one collection run, and the missing rate depends on
the class (4.2). A kNN can feed on that pattern without any of it being music.

The steps are kept anyway:

- the rules make the values true, and a model that relies on a code being 0 or −1 is
  relying on a defect of this table, which a new song would not have;
- removing `Relevance` and the tag counts follows from 2.3 and 16.4: the song in the
  application has no catalogue entry, so a model that needs them could not be used.
  Here the removal did not even cost score (0.287 with `Relevance`, 0.293 without);
- the indicators keep the absence visible, which matters more in the richer
  representations of Section 10 than in two columns.

This is the case the brief describes: a decision that lowers or does not raise the
score, kept because the alternative would be wrong or impossible to deploy.
"""
