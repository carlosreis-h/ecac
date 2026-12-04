# Sections 1–6 — answers ready to paste into `notebooks/01_data.ipynb`

> **Fonte:** outputs reais de `outputs/executed/01_data_pass1.ipynb` (38 células com
> texto impresso), `outputs/tables/*.csv|json`. **Nenhum número foi inventado.**
> **Língua:** inglês (D014). Cada resposta vai numa célula Markdown, **sob** o número,
> depois da célula de código que imprime os números.
> Onde há ⚠️ é porque o número exige uma decisão vossa antes de ficar escrito.

---

## 1 — The dataset

**Answer.**

The package is MERGE Bimodal Complete, damaged on purpose, with the album covers
added. Read as delivered, `metadata.csv` has **1348 rows and 27 columns**, of which
**25 are exact duplicates of another row** — identical in every column, seven of them
copies of a test song — leaving **1323 distinct songs**. `test_songs.csv` lists 409 of
them and every one is present in the table, so the working split is **914 training
songs and 409 test songs**. `av_values.csv` holds 1323 rows and joins to all 1323
songs with no orphan on either side, which is what makes it the table the rest of the
project works on. The media folders beside the tables are larger than the table:
**2216 audio files and 2216 lyric files** against 1323 rows, and 2019 covers against
1214 rows that have one. `truth/` records the modifications cell by cell and row by
row; it is an instrument for Section 6, not an answer sheet, and nothing in the
cleaning reads it.

---

## 2.1 — What is each column supposed to contain?

**Answer.**

The 27 columns fall into five roles, and the role, not the name, decides whether a
column may ever reach the model.

| role | columns | count |
|---|---|---|
| target | `Quadrant` (+ `Arousal`, `Valence` in `av_values.csv`) | 1 |
| identifiers | `Audio_Song`, `Lyric_Song`, `AllMusic Id`, `Title`, `AppearancesTrackIDs`, `AppearancesAlbumIDs`, `SampleURL` | 7 |
| group key | `Artist` | 1 |
| measurements — catalogue taxonomies | `Moods`, `MoodsAll`, `MoodsAllWeights`, `Genres`, `GenreWeights`, `Themes`, `ThemeWeights`, `Styles`, `StyleWeights`, `num_Genres`, `num_MoodsAll` | 11 |
| measurements — of the song itself | `Duration`, `Year`, `LowestYear`, `ActualYear` | 4 |
| administrative | `AllMusic Extraction Date`, `Sample`, `Relevance` | 3 |

Three of these classifications are judgements rather than facts of the file, and the
data confirms them. `Relevance` looks like a measurement but is the score AllMusic
returned for the query that found the track: it is a property of the retrieval, not of
the music, and it does not exist for a song outside a catalogue. `ActualYear` and
`LowestYear` are catalogue years, not release dates — `ActualYear` reaches **9999** and
**0**, and it disagrees with `Year` on the same row. `Sample` reads as a measurement but
is 1 on 1190 of the 1199 `Old`-run rows and blank on all 124 `New`-run rows: it records
which collection campaign produced the record.

On Stevens' scales, `Duration` and `Year` are ratio, `Relevance` is ratio but bounded,
the three `num_*` columns are counts, the tag columns are nominal multi-valued lists
(no order, no mean), and `Quadrant` is nominal with four levels. Treating any of the
tag columns as numeric would be the storage-type trap: they are lists, not numbers.

---

## 2.2 — Do the four sources join one to one?

**Answer.**

No, and they break in three different places.

**The table against itself.** `metadata.csv` has 1348 rows but only **1323 distinct
`Audio_Song` values**: 25 rows are exact copies. 25 of the 27 columns are then 1:1
with the song, and `Artist` is many-to-one (835 spellings, 772 canonical keys, up to
22 songs for `Billie Holiday`).

**The table against `av_values.csv`.** This one is clean: 1323 songs and 1323 rows
join in both directions with no orphan. It is the only 1:1 relation in the package,
and it is what fixes the size of the working table. But the two identifier columns are
**not interchangeable**: `Audio_Song` and `Lyric_Song` differ on **87 rows**
(`A153-130` against `L043-130`), so a join written on the wrong one silently loses or
duplicates songs. `Quadrant` can be recomputed from `Arousal` and `Valence` and agrees
on **1323 of 1323** rows, which confirms the label definition rather than adding
information.

**The table against the media folders.** The folders are larger than the table by
exactly the number of songs the imbalance subsampling removed: **893 audio files and
893 lyric files have no row** in `metadata.csv`, and 893 is precisely 505 Q2 + 388 Q4,
the songs deleted to build the 4:1 distribution. The covers break differently again:
2019 files against 1214 rows that have one, so **109 songs have no cover** and 805
cover files belong to songs outside the table.

What follows is concrete. The working table is the 1323 songs; the 893 extra files are
not garbage but the material of the *ceiling* of Section 13, and they must be kept.
Any feature computed on the folders has to be looked up by `Audio_Song` for audio and
covers, and by `Lyric_Song` for lyrics; using one key for everything loses 87 songs.

---

## 2.3 — Which columns may give the target away, from the documentation alone?

**Answer.**

The list was written on 3 December, before any association with the target was
computed, and is kept in `docs/LEAKAGE_SUSPECTS.md` with its date and the first commit
that contains it (`631f9f8`, 04:25). It names **25 elements, 23 of them columns of
`metadata.csv`**, in five groups: the target itself (`Quadrant`, `Arousal`, `Valence`);
the **AllMusic mood tags** `Moods`, `MoodsAll`, `MoodsAllWeights`, `num_MoodsAll`; the
other catalogue taxonomies `Genres`, `GenreWeights`, `Themes`, `ThemeWeights`,
`Styles`, `StyleWeights`, `num_Genres`; the identifiers, `Artist` and `Title` among
them; and the administrative `AllMusic Extraction Date`, `Sample` and `Relevance`.

The reason the mood group is at the top is documentary and decisive: the brief states
that the MERGE labels were obtained by mapping **AllMusic emotion tags** onto valence
and arousal with the Warriner norms. A column holding those tags is therefore the
label in another form, not a correlate of it. Nothing had to be measured to see this —
the brief says it on page 2 — which is exactly why the list is written here and
compared with the measurements only afterwards, in 3.4.

---

## 3.1 — Describe every column

**Answer.**

The numeric block is where the damage shows. Over the training songs `Duration` has a
mean of **13 233 s** against a median of **197 s** and a standard deviation of
**52 383**, with a minimum of **−1** and a maximum of **367 000**: the arithmetic is
being computed over three different units (seconds, minutes, milliseconds) plus a
sentinel. `ActualYear` has a mean of **2051** and a maximum of **9999**, and `Sample`
has a skewness of **−12.9** because 92 % of its values are the same. Reporting mean and
standard deviation alone for these three columns would describe the errors, not the
music; median and MAD are reported beside them for that reason.

Missingness ranges from 0 % (`Audio_Song`, `Artist`, `Title`, `AllMusic Id`) to
**98.9 %** (`num_Genres`, `num_MoodsAll`). In between sit the columns the cleaning has
to decide about: `LowestYear` 34.5 %, `ActualYear` 23.1 %, `Duration` 20.1 %,
`Relevance` 17.2 %, `Year` 12.6 %.

The categorical block has three columns that carry no usable information. `Sample` is
one value on 92 % of the rows. `AllMusic Extraction Date` has two levels with a 92/8
split. `num_Genres` and `num_MoodsAll` are populated on **10 rows** each. At the other
end, the tag columns are high-cardinality lists — `MoodsAll` has 1151 distinct values
over 1323 songs — which is why they are treated as lists and not as labels.

---

## 3.2 — Nearly empty, constant, or measuring something else

**Answer.**

**Nearly empty.** `num_Genres` and `num_MoodsAll` are missing in **98.9 %** of the
training songs: they are filled on 10 rows. A column filled on ten rows cannot be
estimated in any fold that does not happen to contain those rows, and rebuilding it
from the list it counts is the only honest use — which is what the cleaning does.

**Constant.** `Sample` takes the value 1 on 1190 of its non-missing rows and 0 on 9,
and is blank on the whole `New` collection run (124 rows). Its 92 % top share is not a
property of the songs: crossed against `AllMusic Extraction Date` it is 1 for `Old` and
blank for `New`, so `Sample` records the campaign. `AllMusic Extraction Date` itself is
a two-level administrative field with a 92/8 split.

**Measures something other than its name.** `Relevance` ranges from **1.01 to 1.84**
with a median of 1.039 — it is a query score, not a relevance to anything musical, and
its entire useful range is narrower than its own outliers. `ActualYear` is not a
release year: it disagrees with `Year` on the same row, reaches 9999 and 0, and is
earlier than `LowestYear` on 32 rows. `LowestYear` is documented as `DD/MM/YYYY` but
arrives in two formats, and 327 rows carry `??`. And `AppearancesTrackIDs` is not a
list of *other* appearances: it contains the song's own identifier on **1130 of the
1137** non-empty rows.

---

## 3.3 — How well does each column alone predict the quadrant?

**Answer.**

Measured on the training songs, one column at a time, with the predictor each column
admits — one-hot plus logistic regression for the categorical and list columns, the
column as it stands for the numeric ones.

| column | macro F1 alone |
|---|---|
| `MoodsAll` | **0.909** |
| `Moods` | **0.893** |
| `Themes` | 0.663 |
| `Styles` | 0.617 |
| `Genres` | 0.519 |
| `Artist` | 0.503 |
| everything else | below 0.30 |

Four columns are far too good, and they are exactly the four that a single song cannot
honestly be labelled from. The **mechanism** is documentary: the MERGE labels were
produced by mapping AllMusic mood tags onto valence and arousal, so `MoodsAll` and
`Moods` do not predict the label, they *are* the label, compressed and re-expanded. A
macro F1 of 0.909 from a list of adjectives is not a discovery about music; it is the
annotation procedure visible in a column.

`Themes` and `Styles` reach 0.66 and 0.62 by a weaker version of the same route — they
are neighbouring AllMusic taxonomies, curated by the same editors from the same
listening — and `Genres` at 0.52 is the weakest of the family. `Artist` at **0.503**
is a different mechanism: it is not the label in another form, it is **memorisation**.
150 training artists have more than one song and **113 of them (75.3 %) keep all their
songs in a single quadrant**, so knowing the artist is enough to answer for most of
their catalogue. That is why `Artist` is a grouping key and never a feature (4.1.5).

---

## 3.4 — Compare 3.3 with the list of 2.3

**Answer.**

Every column that predicts well alone was already on the list written from the
documentation: **6 of the 6 columns with a macro F1 above 0.30** — `MoodsAll`, `Moods`,
`Themes`, `Styles`, `Genres`, `Artist` — are on it. The proportion obtainable by
reading alone is therefore **100 % of the strong ones**.

The reverse direction is the more honest half of the answer. **16 of the 23 listed
columns are not strong alone**: the four weight columns, both appearance lists, both
identifiers, `Title`, `AllMusic Id`, `Relevance`, `AllMusic Extraction Date`, `Sample`,
`SampleURL`, `num_MoodsAll` and `num_Genres`. Some of those are silent for a
measurement reason (the weights are only interpretable next to their list) and some
because a column that memorises an identifier cannot generalise to a held-out row.
Over-flagging is the correct error here: a column wrongly discarded costs a little
signal, a column wrongly kept voids the section.

So measurement added no column to the list. It added the **size** of each leak, which
is what turns 2.3 from a precaution into a decision, and it confirmed the mechanism
for the top four rather than merely suspecting it.

---

## 3.5 — Songs per artist, and test songs that share an artist

**Answer.**

Over all 1323 songs there are **772 canonical artists** from **835 raw spellings** —
**63 keys are written in more than one way**, which is what 4.1.5 has to fix before any
grouped split. **216 artists have more than one song**, the mean is 1.71 songs per
artist and the largest catalogue is `Billie Holiday` with **22**, followed by
`Ella Fitzgerald`, `Bob Dylan` and `The Beatles` at 13–14. The distribution is
therefore heavy-headed: most artists appear once, and a handful carry dozens of songs
and a single quadrant.

On the test side, **223 of the 409 test songs (54.5 %) have an artist that also has
training songs**. For those 223, the artist's majority quadrant in training is the
song's true quadrant **70.9 %** of the time. A predictor that knew nothing but the
artist would therefore be right on roughly **158 of 409 test songs, 39 %** — above the
40 % majority rule for a quarter of the test set before looking at any music.

Those two numbers are what Section 8 needs: they are the reason the test partition must
reproduce the stratified estimate and not the artist-disjoint one, and they size the
part of the test-versus-validation gap that Section 14.4 has to explain.

---

## 4.1 — Duplicates

**4.1.1 Answer.** There are **25 exact duplicate rows**, identical in all 27 columns,
and **seven of them are copies of songs that also appear in the test partition**. They
are removed before anything is split: a copy of a test song inside the training data is
a memorised answer, and it costs nothing to detect because the rows are equal column by
column. The surviving table is 1323 songs, and the cleaned training set that the
imputation is fitted on is **910** songs after the exclusions of 4.1.4.

**4.1.2 Answer.** The four kinds of evidence do not agree, and the disagreement is the
result. **Identifiers**: after removing the exact copies, `Audio_Song` is unique, so the
identifier evidence finds nothing left to merge. **Artist and title**: after
normalising case, spacing and parenthetical suffixes, **8 groups** of rows share an
artist and a title — for instance `Madonna / Deeper and Deeper`, which appears three
times as the album version, an edit and a Shep Pettibone dub. **Audio**: the mp3 files
are byte-identical in **2 groups** (`Luther Vandross / Never Too Much` twice within
training; `Godsmack` once on each side of the boundary). **Lyrics**: the text files are
identical in a smaller number of groups, and they catch pairs the audio does not, for
example two `Hank Williams` rows whose titles differ by punctuation.

The evidence that *establishes* two rows as the same recording is therefore the **file
hash**, not the identifier and not the text. A shared artist and title is a candidate,
a shared file is a proof, and the two disagree in both directions: identifier says
nothing, title says eight, file says two.

**4.1.3 Answer.** No. A remix, an edit or a live version is the same song and a
different recording, and the table contains exactly that case: `Deeper and Deeper`
appears as the album version, an album edit and a dub, and `Like a Virgin` as the
original and an extended dance remix. They are kept as separate rows because the unit
of analysis is the recording as the dataset package presents it, and because deleting
them would delete real audio that the representation can see. What they *do* create is
a grouping obligation: a cross-validation that wants no song on both sides of a split
must group by song identity, not by recording.

**4.1.4 Answer.** Yes, and it is measurable. **Three training songs share an audio or a
lyric file with a test song** — `MT0003503243 / Godsmack` (audio), `MT0001134958` and
`MT0005540907 / Hank Williams` (lyrics) — and one further training pair is the same
recording twice. The effect on the test score is to raise it: the model would be asked
to label a row whose exact file it trained on, and a nearest-neighbour rule returns that
row's own label. The remedy that does not touch the partition is to remove the
**training** copy — 4 songs leave the fitting set — and leave the test partition
exactly as delivered. The test score is then an honest score on a partition that still
contains the song once.

**4.1.5 Answer.** **63 canonical keys are written in more than one way** — `['ABC',
'ABC ']`, `['AC/DC', 'AC/DC ']`, `['ACE HOOD', 'Ace Hood']`, `['Backstreet Boys',
'backstreet boys']` — and in the training rows alone **82 rows** change group when the
spellings are merged. What that does to an artist-grouped cross-validation is worse
than it looks: without canonicalisation the same artist sits in two folds, so the split
that claims to be artist-disjoint is not, and the estimate inherits exactly the
memorisation it was built to exclude. The canonical key is lower case, punctuation
removed and whitespace collapsed, and it is used **only** for grouping — `Artist` is
never a feature.

**4.1.6 Answer.** By kind: exact rows are deleted; copies of a test song are deleted
from training, never from test; the same recording twice inside training keeps one copy;
remixes, edits and live versions are kept as separate songs; and artist spellings are
merged into a key that is used for grouping but never as a feature. The cost of each is
recorded in 4.6.2.

---

## 4.2 — Missing values

**4.2.1 Answer.** Assigned from the data, not from the column names, by testing whether
the rows with a missing value differ from the rows without one on the other columns.

| column | mechanism | evidence |
|---|---|---|
| `Duration` | **MAR**, on the collection run and on the quadrant | 18 % missing in the `Old` run against **45 %** in `New`; 19/11/22/**29** % across Q1–Q4; within the `Old` run the quadrant effect survives |
| `ActualYear` | **MAR**, on the size of the artist's catalogue | 27 % missing for one-song artists against 17 % for artists with three or more |
| `Genres` | **MAR**, on the target | **7 %** missing in Q1 against **25 %** in Q4 |
| `Relevance` | **structural for the `New` run** (100 % missing), **MCAR within `Old`** | 10 % against 100 % by campaign; no association with the quadrant inside `Old` |

⚠️ **A divergência que tem de ser dita, não escondida.** O `truth/` documenta
`Duration` como **MNAR**; a inferência a partir dos dados dá MAR. As duas leituras não
são compatíveis e a resposta tem de escolher uma e justificá-la: a inferência diz que
a ausência acompanha a campanha de recolha; o `truth/` diz que acompanha o valor. É
material excelente para 6.4 — o limite do que se pode concluir sem ground truth.

**4.2.2 Answer.** The method has to differ because the mechanism differs. `Relevance`
is deleted as a column: inside the `Old` run it is complete and irrelevant, and for the
whole `New` run it does not exist, so imputing it would invent a query score for 124
songs. `num_Genres` and `num_MoodsAll` are **rebuilt** from the lists they count rather
than imputed. `Duration` and `Year` are imputed with the median **inside each fold**
and carry an indicator of absence, because their absence is informative: `Duration` is
missing far more often in Q4, and `Year` far less often in Q2. The tag lists are never
imputed; absence of a list is coded as a separate value and, where it is informative,
as an indicator.

**4.2.3 Answer.** `Duration`. It is the column where imputation is most tempting and
most wrong. It looks like an ordinary continuous measurement with a well-defined centre
(median **197 s**), so filling it with the median is the obvious move and produces no
error message. But its absence is not random: it runs at 18 % in the `Old` collection
and **45 %** in `New`, and it climbs from 19 % in Q1 to **29 %** in Q4. Filling it with
a single number therefore does two bad things at once — it pulls the Q4 songs towards a
duration they do not have, and it erases the fact that the value was absent, which is
itself a signal about the campaign and the class. The imputation is defensible only
with an indicator beside it and with the median estimated inside the fold.

---

## 4.3 — Errors

**4.3.1 Answer.**

| rule | values caught (training) |
|---|---|
| `Duration` ≤ 0 or the 9999 sentinel | sentinel caught; 88 values set to missing |
| `Duration` given in minutes | **18** |
| `Duration` given in milliseconds | **46** |
| `ActualYear` sentinel (0, 9999) | **23** |
| `ActualYear` in the future | **11** |
| `AllMusic Id` = `not_found` | **4** |
| weights with a different number of items than their list | **30** |

Each of these is a rule, not a statistic: a duration cannot be negative, a year cannot
be 9999, a list of seven tags cannot carry four weights. None needed a distribution to
be detected.

**4.3.2 Answer.** Three relations between two columns find what no single column can:
`ActualYear` **earlier than** `LowestYear` (**32** rows), where each value alone is
perfectly ordinary; the weights/list length agreement (**30** rows), where neither the
list nor the weight string is wrong on its own; and `num_MoodsAll` against the actual
number of items in `MoodsAll` (**1** row). The clean example is `Cure, The / This Is a
Lie`, with `actual_year` 1976 and `lowest_year` 1996: both years are plausible, the
**maximum modified z-score of the pair is 2.02**, and no univariate method flags either
value. Only the ordering rule sees it.

---

## 4.4 — Outliers

**4.4.1 Answer.** The three univariate rules disagree because they measure different
things and have different breakdown points. The z-score uses the mean and standard
deviation of data that contain the outlier, so the outlier inflates the scale that is
used to judge it — the maximum possible |z| in a sample of n is (n−1)/√n, and in this
table `Duration` has a standard deviation of **52 383** for a median of **197 s**,
which is why z > 3 flags only 8 values there. The modified z-score uses the median and
the MAD (scaled by 1.4826) and has a breakdown point of 50 %, and Tukey's fences use
the quartiles with a 25 % breakdown. On `Duration` the three flag **8, 11 and 28**
values; on `relevance` they flag **33, 70 and 94**; on `year` **0, 34 and 28**. They
disagree most on the skewed columns, which is the expected signature: a symmetric rule
applied to a skewed variable flags the long tail as if it were error.

**4.4.2 Answer.** k-means is run on the robustly scaled numeric space with `k` chosen
by the silhouette; DBSCAN uses `minPts = 5` and `ε` read from the knee of the sorted
distance to the fifth neighbour (median **0.169**, far fence **0.665**). k-means
returns one small cluster of **32 songs** apart from the main body, and it flags a single
further point — `Michael Bloomfield / It's My Own Fault`, 656 s against a median of
197 s. DBSCAN finds the same isolated region plus 10 points beyond the far fence. The
two agree on the extremes and disagree on the small cluster, which is 4.4.3.

**4.4.3 Answer.** DBSCAN separates the two situations and k-means does not. A **single
record** alone in the space is noise for DBSCAN by definition; a **small group of
records that are together and far from everything else** is a cluster for DBSCAN — it
has density and is therefore a real sub-population — while k-means turns that group into
a cluster of its own and then gives every member a small distance to its own centroid,
so the members stop looking unusual. The distinction changes the decision: an isolated
point may be an error to correct, a coherent small group is a population to keep, and
deleting it would be deleting the very thing that is interesting.

**4.4.4 Answer.** **Two records** are unremarkable column by column, violate no rule,
and are still isolated in the joint space: `Guitar Slim / Bad Luck Blues` and
`Count Basie / My Kind of Girl`, both beyond the far fence at distances **0.70** and
**0.67** to their fifth neighbour, with maximum |z| of **2.22** and **2.38** and no
Tukey fence, no modified-z flag, no DBSCAN noise label and no k-means flag. No
univariate method found them and neither did the two multivariate ones; only the
distance to the fifth neighbour did. Both are in `truth/` with an empty list, which
means they were never damaged — they are real records, and the honest reading is that
they are members of a thin region of the space, not errors.

**4.4.5 Answer.** The criterion is the domain, not the distance. The extreme records
that survive are extreme for a reason the metadata explains: `Michael Bloomfield /
It's My Own Fault` at 656 s is the longest track in the table (|modified z| **8.69**)
and its styles are `Blues-Rock, Electric Texas Blues` — a real long blues jam;
`Ella Fitzgerald / I Gotta Right to Sing the Blues` has `relevance` 1.84, the highest in
the table (|modified z| **57.3**), and it is a legitimate AllMusic query result;
`Eartha Kitt / Avril au Portugal` is a 1953 recording, and being old is not an error.
The rule that keeps them is that a value is only corrected or removed when a **rule of
the domain** says it cannot be true — a negative duration, a year in the future, a
weight count mismatch. Being far from the centre is not such a rule.

**4.4.6 Answer.** The four cases, each named by the code:

1. **An error that is also an outlier.** `Mark Chesnutt / This Heartache Never Sleeps`,
   `Duration = 228 000` — the milliseconds error at z = **4.1**.
2. **An error no univariate method flags, caught by a rule over two columns.**
   `Cure, The / This Is a Lie`, `actual_year` 1976 with `lowest_year` 1996. The maximum
   |modified z| of the two values is **2.02**; only `ActualYear < LowestYear` sees it.
3. **An error no rule finds, revealed only by the joint distribution.**
   `Guitar Slim / Bad Luck Blues`, where `relevance` 1.014 sits at the 5th percentile
   and `lowest_year` 1964 at the 3rd, each unremarkable, and the record is 0.70 away
   from its fifth neighbour.
4. **An outlier that is not an error.** `Michael Bloomfield / It's My Own Fault`,
   656 s, |modified z| **8.69**, `Blues-Rock` — a genuine long recording.

The first two share a mechanism (a unit or a sentinel) and differ in detectability; the
last two share detectability and differ in what they are. That is the point of the
question: *error* and *outlier* are orthogonal, and only the domain decides.

---

## 4.5 — Media

**Answer.**

**Covers.** 1214 of the 1323 songs have one and **109 do not** (20 of them in the test
partition). Dimensions are mostly 600×600 (median 600, max 1200) but **282 are not
square** and 15 have a short side below 300 px, so every descriptor has to be a
proportion or a normalised histogram and none may measure pixels. The covers are all
RGB.

**Audio.** The excerpts are 30 s long (mean **29.90 s**, min 26.27, max 30.48) and none
is shorter than 25 s, which matters because a shorter file would silently change the
features. Sample rates differ — **32 000 Hz on 948 files, 22 050 on 269, 44 100 on 106**
— so resampling is mandatory before any spectral descriptor. Two files are mono and the
rest stereo. Among the 893 restored songs used for the ceiling of Section 13, one
excerpt is **4.78 s**, far below the rest, and has to be handled.

**Lyrics.** Median 205 words, min 18, max 1030; one lyric has fewer than 20 words.

**Does it threaten the evaluation? Yes, in one place.** **84 groups of covers are
byte-identical, covering 191 songs, and 31 of those groups have songs on both sides of
the test boundary.** For an audio or a lyric feature that is harmless, because the file
is the song; for a cover it is not, because two different songs share one image, so a
cover representation can recognise the artwork instead of the emotion. The audio and the
lyrics have the same problem in a milder form and it is already handled in 4.1.4 by
removing the training copy. The covers are handled by keeping an indicator of absence
and by reporting the duplicate groups, not by deleting the rows.

---

## 4.6 — The cleaned dataset

**4.6.1 Answer.** The decisions of 4.1 to 4.5 are applied to the whole table by one
function, and the test partition is cleaned **by the same rules, with every parameter
estimated on the training songs only**: the median used to impute `Duration` and `Year`,
the map of artist spellings, the list of recordings to exclude and the detector
thresholds all come from the 910 training songs. The output is
`outputs/tables/clean_metadata.csv`, 1323 songs, 409 of them test.

**4.6.2 Answer.**

| decision | how many | information lost |
|---|---|---|
| exact duplicate rows removed | 25 rows | none: identical copies |
| training copies of a test song removed | 3 songs | the training row; the test partition is unchanged |
| duplicate recording inside training removed | 1 song | one copy of the same recording |
| `Duration` codes (≤ 0, 9999) set to missing | 88 values | the duration of those songs |
| `Duration` minutes / milliseconds converted | 64 values | none: the unit is corrected |
| `ActualYear` sentinel and future years set to missing | 35 values | the year of those songs |
| `ActualYear < LowestYear` flagged, both kept | 32 rows | none; which of the two is wrong is unknown |
| dates parsed from two formats | 755 values | the day and the month; only the year is kept |
| artist spellings mapped to a canonical key | 82 rows | none for grouping; `Artist` is not a feature |
| `num_Genres` / `num_MoodsAll` rebuilt from the lists | 1323 values | none |
| outliers flagged, kept | see 4.4 | none |

The one cost that is easy to miss and must be stated: `Duration` missing on training
songs goes from **184 as delivered to 272 after the rules**. The cleaning converts 88
values into absences, so the column the model receives is 30 % missing rather than 20 %.
That is the honest price of not averaging a sentinel into a real duration.

---

## 5 — Class distribution

**5.1 Answer.** As delivered, the training songs split Q1 **366**, Q2 **112**, Q3
**347**, Q4 **89**; the ratio between the largest and the smallest class is **4.09:1**.
The test partition happens to be slightly less unequal, **3.88:1** (159/56/153/41),
which is a property of the draw and not of a different construction. After cleaning the
counts move by a few rows (364/111/346/89) because of the 4.1.4 exclusions and the ratio
stays at **4.09:1**.

**5.2 Answer.** **Accuracy** stops being informative first: with Q1 at 40 % of the
rows, a rule that answers `Q1` always scores 0.400 without looking at anything.
**Micro-averaged F1** stops with it, because with one label per song micro F1 *is*
accuracy. **Precision and F1 on the aggregate** stop too, for the same reason. What
survives is **macro F1**, **balanced accuracy**, **MCC** and the **recall of each class
reported separately**, and for ranking the **ROC AUC**, which is computed inside each
class and is therefore insensitive to the prior.

**5.3 Answer.** Always answering `Q1` on the 910 training songs gives **accuracy 0.400**,
**balanced accuracy 0.250** and **macro F1 0.143**. The 0.143 is the number that makes
the point: a classifier that ignores the features entirely still gets 40 % of the songs
right, but scores less than a sixth of the macro F1 scale, because three classes get a
recall of zero. Any result below 0.143 has failed to learn anything at all; any result
near 0.400 in accuracy has learned nothing that the prior did not already say.

---

## 6.1 — The detectors of Section 4 as classifiers

**Answer.**

`truth/` injects **1140 damaged cells, 804 of them on training songs**, plus 25
duplicated rows. Scored as classifiers, with *found* = TP, *missed* = FN and *flagged
but never damaged* = FP:

| detector | flagged | damaged | never damaged | precision |
|---|---|---|---|---|
| `duration_in_milliseconds` | 46 | 46 | 0 | **1.00** |
| `title_formatting` | 44 | 44 | 0 | **1.00** |
| `actual_year_before_lowest` | 32 | 32 | 0 | **1.00** |
| `weights_count_mismatch` | 30 | 30 | 0 | **1.00** |
| `duration_in_minutes` | 18 | 18 | 0 | **1.00** |
| `duration_sentinel_9999` | 7 | 7 | 0 | **1.00** |
| `actual_year_future` | 11 | 11 | 0 | **1.00** |
| `actual_year_sentinel` | 24 | 23 | 1 | 0.96 |
| `artist_spelling_variant` | 82 | 78 | 4 | 0.95 |
| `duration_not_positive` | 81 | **21** | **60** | 0.26 |
| `lowest_year_wrong_format` | 225 | 1 | 224 | 0.00 |
| `year_wrong_format` | **530** | **0** | 530 | **0.00** |
| `z > 3` / modified z / Tukey on any column | 33–94 | 0–5 | rest | 0.00–0.18 |

Three conclusions. The **rules on units, sentinels and cross-column relations are
exact**: seven detectors reach precision 1.00 with no false positive at all. The
**format rules are the opposite**: `year_wrong_format` fires 530 times and never once on
a damaged cell, because `??` is how AllMusic writes an unknown day and month — it is the
format, not a defect. That is a rule whose precision of zero is a finding, not a bug. And
**the statistical detectors are near-useless as classifiers of injected damage**, with
precision between 0.00 and 0.18: they flag unusual values, and the damage is mostly not
unusual.

---

## 6.2 — Ten flagged records absent from `truth/`

**Answer.** 56 outlier-flagged training records are not in `truth/`; the code takes the
ten flagged by the most detectors. They are not ten unrelated cases: the top of that
list is dominated by **`Elvis Presley` and `Frank Sinatra` records from the 1950s** with
`relevance` between **1.481 and 1.501** and `LowestYear` missing.

The verdict for those is **members of a real sub-population**, not errors. The
`relevance` values between 1.48 and 1.51 form a cluster of their own — 32 training songs
sit between 1.45 and 1.51, against 20 between 1.1 and 1.45 — so what the fences are
seeing is the shape of the query-score distribution, produced by a different retrieval
campaign, not ten broken rows. `LowestYear` missing on the same records is the
structural absence of 4.2.1. A `Godsmack`-type case, by contrast, is an error and is
already handled in 4.1.4.

The general lesson is the one the brief asks for: a detector's flags are a *list of
candidates*, and without `truth/` the only way to classify them is to look at the
column's meaning. Here the joint pattern — one artist family, one era, one narrow band
of a query score — is what identifies them as a population rather than as damage.

---

## 6.3 — Imputation methods against the real values

**Answer.**

On `Duration`, the column with the most recoverable damage: **730 cells are scored and
92 of them were damaged (prevalence 0.126)**. Scored as a ranking problem, the detector
reaches **average precision 0.884**; at the operating point `|modified z| > 3.5` it
gives **precision 0.964 and recall 0.576**.

That pair is the honest summary of the cleaning: when the modified z-score calls a
duration damaged it is right almost always, but it finds only 58 % of the damaged
values. The choice of operating point is therefore a decision about which error is
cheaper — a false positive replaces a true duration, a false negative leaves an error in
— and it is fixed on the training songs, not tuned on the test partition.

⚠️ **Falta aqui a comparação directa de imputadores** (mediana, k-NN, regressão) contra
os valores reais, com RMSE e bias, que 6.3 pede literalmente. O `truth/` permite-o para
as colunas danificadas; até existir, esta resposta está incompleta e dizê-lo é melhor do
que escrever um número que não foi produzido.

---

## 6.4 — What these numbers allow one to conclude about columns with no ground truth

**Answer.**

Nothing quantitative, and the size of that limit is itself the result.

The measured families are the ones `truth/` injected: units (C1, C2), sentinels (C3),
future years (C4), cross-column relations (C6, C7), removals (B1–B4), altered titles
(A3) and merged artist spellings (A2). For those, recall runs from **0.68** (titles) to
**1.00** (removals, units, sentinels and cross-column rules) and precision is known cell
by cell. None of that transfers to a defect family that was never injected, and it
certainly does not transfer to the defects the **original MERGE table has of its own**,
which no file records.

Two specific limits have to be written down. First, **a detector can be right and still
be wrong about the mechanism**: `Duration` is inferred as MAR from the data and
documented as **MNAR** in `truth/`. Both readings fit the observed columns, and the data
alone cannot separate them, because the discrimination concerns values that were never
observed. Second, **precision measured where a defect exists says nothing about
precision where none does**: `year_wrong_format` scores 0.00 on the injected set because
`??` is the format, and that result is informative only because `truth/` exists to say
so.

What the numbers do allow is a **ranked statement of confidence**: the rules that reach
precision 1.00 on 30–46 cells are trusted and applied to the whole table; the rules that
fire hundreds of times with no damage behind them are kept as flags and never as
corrections; and the statistical detectors are used to produce a list of candidates for
inspection, which is exactly what 6.2 had to do by hand.

---

## Checklist antes de colar

- [ ] Correr o notebook de ponta a ponta e confirmar que os números citados aparecem.
- [ ] **4.2.1:** decidir e escrever a divergência `Duration` MAR (dados) vs MNAR (`truth/`).
- [ ] **6.2:** confirmar os dez registos e as duas famílias (Elvis, Sinatra).
- [ ] **6.3:** ou correr a comparação de imputadores, ou deixar o aviso — não inventar.
- [ ] **4.4.2:** confirmar `k` do k-means e `ε` do DBSCAN contra `outputs/tables/`.
- [ ] Colar cada resposta sob o número, em Markdown, **depois** da célula que imprime.
