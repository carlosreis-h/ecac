"""The answers of notebooks/01_data.ipynb, one entry per question number.

Each answer quotes only numbers printed by a cell above it in the notebook. When
the code changes, the notebook is re-run and these numbers are checked again.
"""

ANSWERS: dict[str, str] = {}

ANSWERS["0"] = """
The table has 1348 rows for 1323 songs. 25 rows are exact copies of another row,
identical in every column, and 7 of those copies belong to test songs. All 409 songs of
`test_songs.csv` are in the table. They are set aside here, before any statistic is
computed, which leaves 914 training songs. Every later step that fits something uses
these songs only (910 of them after the cleaning of 4.6).
"""

ANSWERS["1"] = """
Once the copies are removed, the 1323 songs split into 914 training songs and 409 test
songs, with the same class proportions on both sides (Q1 366/159, Q2 112/56, Q3 347/153,
Q4 89/41). Every song has an audio file and a lyric. Covers exist for 825 of the 914
training songs and 389 of the 409 test songs, so 109 songs (8.2 %) have none, and every
cover feature has to deal with that.
"""

ANSWERS["2.1"] = """
Following the data dictionary, the 27 columns fall into four roles (table above):

- **target**: `Quadrant`, with `Arousal` and `Valence` in `av_values.csv` as its
  continuous form;
- **measurements** of the track (15): the duration, the three dates, the AllMusic tag
  lists and their weights, and the two counts of tags;
- **identifiers** (7): the audio and lyric ids, the AllMusic id, the artist, the title
  and the two lists of appearances;
- **administrative** (4): the collection run, `Sample`, `SampleURL` and `Relevance`.
  `Relevance` is the score of the search that retrieved the track, not a property of
  the music.

Three columns do not hold what the dictionary describes:

- `num_Genres` and `num_MoodsAll` are filled on 10 rows (99.2 % missing), while the
  lists they count are present on most rows;
- `AppearancesTrackIDs` is described as the *other* appearances of the recording, but
  it contains the song's own id on 1130 of the 1137 rows that have it;
- `Sample` is blank on all 124 songs of the New collection run and 1.0 on 1190 of the
  1199 Old-run rows. It records which run produced the row more than anything about
  the excerpt.
"""

ANSWERS["2.2"] = """
Not everywhere. Taking the four sources in turn:

- **`metadata.csv` against itself**: 1348 rows for 1323 songs, because of the 25 copies.
- **`metadata.csv` against `av_values.csv`**: one to one once the copies are removed.
  The 1323 songs match on (`Audio_Song`, `Lyric_Song`) with no orphan on either side,
  and the quadrant recomputed from `Arousal` and `Valence` equals `Quadrant` on all
  1323, which confirms that these two columns are the label.
- **The two identifiers**: 87 songs have a lyric id different from the audio id
  (`A153-130` with `L043-130`, for instance), so the audio and the lyric must each be
  found by its own key.
- **The media folders**: 2216 audio files and 2216 lyric files, 893 more than the
  table. 893 is the number of songs `IMBALANCE.md` says were removed from Q2 and Q4
  (673 − 168 = 505 and 518 − 130 = 388). There are 2019 cover files, and 1214 of the
  1323 songs have one.
- **`test_songs.csv`**: all 409 ids are in the table.

What follows: the unit of analysis is the song. Audio and cover are matched by
`Audio_Song` and the lyric by `Lyric_Song`. The copies are removed before anything is
counted. A missing cover is a property of the package and is treated as missing. The
893 extra files are not part of this dataset; they are used only for the ceiling of
Section 13, where the published table puts them back.
"""

ANSWERS["2.3"] = """
The list is `docs/LEAKAGE_SUSPECTS.md`. The project's git history shows it was committed
at 04:25 on 3 December, before the script that measures how each column predicts the
target (04:51); a copy of the project without its `.git` folder prints that there is no
history to read. It is a judgement made from the documentation, not a reading of results.

It names 25 columns in six groups (printed above); 23 are columns of `metadata.csv`
and two (`Arousal`, `Valence`) are in `av_values.csv`. The two groups that matter most:

- **the AllMusic mood tags** (`Moods`, `MoodsAll`, their weights and their count). The
  brief says the MERGE labels were obtained by mapping AllMusic emotion tags onto
  valence and arousal, so these columns are the raw material of the label;
- **the other AllMusic taxonomies** (`Genres`, `Themes`, `Styles` and their weights).
  They are written by the same editors, and some themes describe a mood directly: the
  example printed in 2.1 is "Feeling Blue, Heartache, Introspection".

The rest are on the list for other reasons. `Artist` lets a model memorise a group.
The identifiers and the administrative fields describe the catalogue rather than the
music, and none of them would exist for a song that is not yet in a catalogue.
"""

ANSWERS["3.1"] = """
The two tables describe every column on the training songs. The histograms, the map
of missing values and the scatter matrix are the figures.

- **Two numeric columns are contaminated, not just skewed.** Their mean and median
  disagree by orders of magnitude. `Duration` has a median of 197 s and a mean of
  13 234 s (maximum 367 000). `ActualYear` has a median of 1997 and a mean of 2051
  (maximum 9999). The others behave as their names suggest. `Relevance` is very
  concentrated (median 1.039, MAD 0.009) with a long right tail. `Year` and
  `LowestYear` are skewed to the left (skew −1.1 and −1.0): most songs are from after
  1990, with a tail of recordings from the 1950s and 1960s.
- **Missing rates go from 0 to 98.9 %, and some depend on the class.** `Genres` is
  missing on 7.1 % of Q1 songs and 24.7 % of Q4 songs, `Themes` on 32.1 % of Q2
  against 8.9 % of Q3, `Duration` on 29.2 % of Q4 against 10.7 % of Q2. A missing value
  that depends on the class carries information about the class; 4.2 measures it.
- **The missing map shows a block**: `Year`, the appearance lists, `Styles`, `Moods`,
  `Sample` and `SampleURL` are missing together on the same songs. 4.2 identifies that
  block as the New collection run.
- **In the scatter matrix**, `log10 Duration` shows four separate groups where there
  should be one: around 2.3 (seconds), 0.5 (minutes), 4.0 (the 9999 code) and 5.3
  (milliseconds). `ActualYear` collapses into a vertical line because of the 0 and 9999
  codes. `Year` and `LowestYear` sit on the diagonal for most songs. No pair of columns
  separates the quadrants: the colours are mixed everywhere.
"""

ANSWERS["3.2"] = """
- **Nearly empty**: `num_Genres` and `num_MoodsAll`, 98.9 % missing on the training
  songs (10 values each). They were not filled rather than partly observed. They are
  rebuilt from the lists they count (4.3), and `num_MoodsAll` is then dropped with the
  mood tags.
- **Constant**: `Sample` takes one value on 99.4 % of the rows that have it.
  `AllMusic Extraction Date` is `Old` on 92.2 %. Neither says anything about the music.
- **Measuring something other than their name**:
  - `Duration` mixes units and codes: 81 values ≤ 0 (60 zeros and 21 times −1), 7 times
    9999, 18 values between 0 and 30 that are minutes (3.40 is a 3 min 24 s song), and
    46 values between 52 000 and 367 000 that are milliseconds. Read in seconds, the
    column runs up to 656 s, and nothing lies between 656 and 9999.
  - `ActualYear` holds codes as well as years: 1900 (9 times), 9999 (7), 0 (7), `195?`,
    and 11 years between 2030 and 2036.
  - `Year` should be `YYYY-MM-DD`, but 530 training values are written `DD/MM/YYYY`;
    `LowestYear` should be `DD/MM/YYYY` and 225 values use the other form.
  - `Relevance` is a search score, with 93 % of the values between 1.0 and 1.1.
  - `AppearancesTrackIDs` includes the song itself (2.1).
"""

ANSWERS["3.3"] = """
Each column is used alone, inside 5-fold cross-validation on the training songs (table
and bar chart above). Always answering Q1 gives a macro F1 of 0.143, the floor.

**Two columns predict far too well**: `MoodsAll` (macro F1 0.909, accuracy 0.930) and
`Moods` (0.893, 0.910). The mechanism is the construction of the labels. The MERGE
authors took the AllMusic mood tags of each song, placed them on the valence–arousal
plane with Warriner's norms, and kept the songs whose position was clear. These two
columns are those tags. A model that uses them reads the annotation back instead of
recognising the emotion.

Three more are strong for the same reason, one step removed: `Themes` (0.663),
`Styles` (0.617) and `Genres` (0.519). They are AllMusic editorial tags written
alongside the moods, and some themes are moods under another name.

`Artist` (0.511) leaks through the sampling, not through the label. Of the 150 training
artists with more than one song, 113 (75.3 %) have all their songs in one quadrant, so
knowing the artist often means knowing the answer. That is why Section 8 needs an
artist-disjoint split.

`Relevance` (0.427) leaks through the collection. It is the score of the search that
retrieved the track (2.1), and it is higher for the songs of positive valence: its
median is 1.048 in Q1 and 1.045 in Q4, against 1.025 in Q2 and 1.034 in Q3. The search
itself is not in the data, so we cannot say why. Either way, the number records how the
song was found, not how it sounds.

Every other column stays at or below 0.287, the three dates and the duration among
them. The identifiers score 0.143, the same as the constant answer, which is the
negative control we expected.
"""

ANSWERS["3.4"] = """
All seven columns that score above 0.30 alone were on the list written from the
documentation: 7 of 7, so no column that predicts the quadrant on its own escaped the
list. For six of them the list also gave the reason. One sentence of the documentation,
that the labels came from AllMusic emotion tags, was enough to point at the tag columns,
and the artist was listed because one artist's songs can share a quadrant. The
measurement added the size of each leak (0.909 for `MoodsAll`) and the order within the
family.

The seventh, `Relevance`, was listed for another reason: it is a score of the catalogue
search, not a measurement of the music, and a song outside the catalogue would not have
it. Nothing in the documentation said that it predicts the quadrant. The measurement
shows that it does (0.427), so the list kept out a leak it had not named.

The list is also wider than the evidence: 15 listed columns are not strong alone. Most
were listed because they identify the song or would not exist for a new one
(identifiers, `Sample`), not because they were expected to predict the quadrant, so a
low score does not take them off the list. The weight lists (0.231 to 0.278) are weak
alone, and they stay out of the model because a song outside the catalogue would not
have them (16.4).
"""

ANSWERS["3.5"] = """
Once spellings are merged, the 1323 songs come from 772 artists (835 spellings as
written). Most artists have one song (median 1). 216 have more than one, and the largest
have 22 (Billie Holiday) and 14 (Ella Fitzgerald, Jimmy Reed, Bob Dylan). 63 artists are
written in more than one way, for instance `ABC` and `ABC ` (trailing space), or
`Backstreet Boys` and `backstreet boys`.

223 of the 409 test songs (54.5 %) have an artist that also appears among the training
songs. What knowing the artist is worth is measured on the training songs, since no
prediction is scored on the test labels before 14: for the 452 training songs whose
artist has other training songs, the most frequent quadrant of those other songs is the
right answer 81.6 % of the time. A model that recognises the artist will therefore score
better on this test partition than on new artists. Section 8 measures by how much.
"""

ANSWERS["4.1"] = """
**4.1.1** 25 rows are exact copies of another row, identical in every column (checked
above), and 7 of them are copies of test songs. The extra copy is removed before
anything is computed.

**4.1.2** Four kinds of evidence, on the 1323 unique songs:

| evidence | groups | what a match means |
|---|---|---|
| identifiers | 0 | after the exact copies, every `Audio_Song` is unique |
| artist + title, normalised | 8 | the same song: original, remix, edit or another version |
| lyric file (MD5) | 3 | the same text |
| audio file (MD5) | 2 | the same recording, byte for byte |

They mostly disagree. Of the 8 artist + title groups, only Luther Vandross, "Never Too
Much", is confirmed by the audio. The others pair a song with a remix, an edit or a
single version ("Like a Virgin" and its extended remix, "Deeper and Deeper" and a dub
mix). The Godsmack pair is found by the audio and the lyric but not by the title,
because one title is censored ("I F\\*\\*\\*\\*\\*\\* Hate You"). The Hank Williams and Hank
Ballard pairs share a lyric file but not the audio.

Only the audio establishes "same recording", because it *is* the recording. Its limit
is that a byte hash only finds identical files: one recording encoded twice would
escape it.

**4.1.3** A remix, an edit or a live version is the same song and a different
recording. The emotion is annotated on what is heard, and a dance remix can sound
quite different from the original, so it is not a duplicate and both versions stay. It
is still the same artist, so the artist-disjoint protocol of Section 8 keeps the two in
the same fold.

**4.1.4** Yes. One recording crosses the test boundary: Godsmack, `A028` in test and
`MT0003503243` in training, with identical audio and lyric. Two songs cross it through
an identical lyric file (Hank Williams, Hank Ballard). Remixes and other versions
(Gloria Estefan, Madonna, Marvin Gaye) also cross it through the artist.

A test song whose recording sits in training does not test generalisation: its
prediction is close to a lookup, and it pushes the test score up. Without changing the
test partition, the fix is to remove the training member, so these 3 songs leave the
training set. The remixes stay; their effect is part of the artist overlap of 3.5,
discussed in 14.4.

**4.1.5** 63 artists are written in more than one way (3.5). In a cross-validation
grouped by artist, two spellings make two groups. The same artist can then sit on both
sides of a fold, and the grouped estimate quietly turns into a stratified one. The
canonical key used for grouping merges them: lower case, punctuation and spaces
normalised, "Cure, The" read as "The Cure", "&" read as "and".

**4.1.6**

| kind | decision | reason |
|---|---|---|
| exact copy (25 rows) | remove the copy, before any split | the same row twice counts one song double |
| same recording, both copies in training (Luther Vandross) | keep one | a duplicated observation |
| same recording or same lyric across the test boundary (3) | remove the training member | otherwise the test holds songs the model has seen |
| remix, edit, other version | keep both, in the same artist group | a different recording; the label belongs to what is heard |
| identical cover (84 groups, 191 songs) | keep | songs of one album share a cover; 83 of the 84 groups have a single artist, so the artist grouping covers them |
| artist spellings (63 artists) | canonical key for grouping | otherwise the grouped split is not grouped |

In total 4 training songs leave the fitting set, and 910 remain.
"""

ANSWERS["4.2"] = """
**4.2.1** The table above asks, for each column, whether "missing" goes with the
quadrant, with an observed column (the artist's number of songs, the collection run),
or with a proxy of the missing value itself. For `Duration` the proxy is the number of
words in the lyric, which correlates with the duration (Spearman 0.41). The mechanism
assigned to each column is printed in the last cell.

- **Structural, not collected.** The New collection run (71 training songs) has no
  `Relevance`, `Year`, `LowestYear`, `Moods`, `Styles`, `Sample` or appearances at all
  (100 % missing). In the Old run the same columns are almost complete: 0 % for `Moods`
  and `Sample`, 1 % for `Styles`, 4 % for the appearances, 5 % for `Year`. This is MAR
  on an observed column, the collection run, and it is the block in the map of 3.1.
- **`Relevance`.** Outside the New run it is missing on 10 % of the Old run, with no
  association with the quadrant (p = 0.95 within the Old run), the artist's size
  (p = 0.34) or the lyric length (p = 0.68). Within the Old run it is consistent with
  MCAR.
- **`ActualYear`.** It is missing more often for one-song artists (27 %) than for
  artists with three or more songs (17 %, p = 0.001), and is unrelated to the quadrant
  (p = 0.88): MAR on the artist's size.
- **`Genres` and `Themes`.** Both depend strongly on the quadrant, also within the Old
  run. `Genres` is missing on 7 % of Q1 against 25 % of Q4 (p = 4·10⁻⁷), and `Themes`
  on 32 % of Q2 against 9 % of Q3 (p = 8·10⁻⁸): MAR on the target.
- **`LowestYear`.** Structural for the New run, and related to the quadrant within the
  Old run (p = 0.0001).
- **`Duration`** (blank as delivered). It is related to the collection run (18 % Old,
  45 % New) and to the quadrant (11 % in Q2, 29 % in Q4, p = 0.009). The proxy does not
  separate missing from present durations (200 against 205 lyric words, p = 0.29). The
  data therefore support MAR on the run and on the class. Whether the probability also
  depends on the duration itself (MNAR) cannot be tested, because the missing values
  are by definition not observed (Lecture 3). We record it as an open assumption, and
  6.3 checks it.

**4.2.2** The method follows the mechanism and how the column is used:

| column | treatment | why |
|---|---|---|
| `Duration` (a feature) | training median, fitted inside each fold, plus a `duration_missing` indicator | the absence depends on the run and the class, and the indicator keeps that information; the median keeps a value on the kNN scale |
| `Year` (a feature) | the same, with `year_missing` | most absences are the New run, which the indicator encodes |
| `Relevance`, `ActualYear`, `LowestYear` | not imputed | catalogue fields, not features (16.4); kept as they are for the analysis |
| tag lists | an explicit "missing" level, never the mode | the mode would assert a genre nobody gave; for `Genres` and `Themes` the absence itself carries the class |
| `num_Genres`, `num_MoodsAll` | rebuilt from the lists | the values exist, they were just not filled |
| `Sample`, appearance lists | not imputed | administrative, not features |

Every imputer is fitted on the training part of each fold and never on the test
partition.

**4.2.3** `Duration`. The median is the tempting choice: a numeric column, a fifth of it
missing, and an obvious centre once the units are fixed. It is wrong for one reason we
can see and one we cannot. The reason we can see: the absence depends on the class
(29 % in Q4 against 11 % in Q2), so filling every gap with one value erases a signal
and pulls the missing Q4 songs to the middle of the distribution. The reason we cannot
see: if long tracks are more likely to be missing, the median is biased in a known
direction, too short. The data cannot settle the second point. We keep the indicator,
and 6.3 measures the bias.
"""

ANSWERS["4.3"] = """
**4.3.1** Every rule in the table above comes from the data dictionary and is quoted in
the `reason` column of `cleaning_rules.csv`. None uses a statistic or the published
table. Counts on the training songs:

- **sentinel codes**, set to missing: `Duration` ≤ 0 (81: 60 zeros and 21 times −1; the
  dictionary says "greater than zero") and 9999 (7); `ActualYear` codes 0, 1, 1900, 9999
  or values that are not four digits (24); `AllMusic Id` = `not_found` (4).
- **values outside the domain**, converted rather than removed. 18 durations are below
  30 s. A complete track cannot be shorter than the 30-second excerpt taken from it, so
  they are read as minutes (3.40 becomes 204 s). 46 durations are above 10 000 s and are
  read as milliseconds: no value lies between 656 and 52 000 apart from the 9999 code.
- **dates that have not happened**: `ActualYear` after 2026 (11 values, 2030 to 2036),
  set to missing.
- **format errors**: 530 `Year` values written `DD/MM/YYYY` and 225 `LowestYear` values
  in the other form, against the dictionary. They are parsed with the explicit format,
  so the year is kept.
- **broken characters**: 12 training songs and 6 test songs write an accented letter as
  the three characters `ï¿½`, in 13 artist names (`Beyoncï¿½`, `Bjï¿½rk`), two titles
  (`Namastï¿½`) and three style lists. No real name is spelt with them, so they are
  errors, but the letter they replaced cannot be read back from the table, so the values
  are left as written. None
  of these columns is a model feature, and the canonical artist key of 4.1.5 drops the
  broken characters, so each of these artists still forms one group (the table above);
  for Sinéad O'Connor the key also joins a second spelling.

**4.3.2** Some values are impossible only next to another cell:

- `ActualYear` earlier than `LowestYear` (the dictionary: `LowestYear` is never later
  than `ActualYear`), on 32 training songs. In 30 of them both years lie inside the
  1–99 % range of their own column, so neither is unusual alone (The Cure, "This Is a
  Lie": 1976 and 1996). The row is flagged and both values are kept, because the rule
  does not say which one is wrong, and neither is a model feature.
- a weight list whose length differs from its tag list, on 30 songs (counts per pair
  printed above).
- an artist spelling that differs from the cleanest spelling of the same artist: the
  dictionary promises one spelling per artist, and 82 training rows break it.
- a stated count against the list it counts (1 song); an appearance list against its
  album list (none).

These are found by comparing two cells of one row, or one row with the other rows of
its artist. A check on one value at a time cannot see them.
"""

ANSWERS["4.4"] = """
**4.4.1** On the values left after the rules (table and box plots above):

| column | n | z > 3 | modified z > 3.5 | Tukey 1.5 IQR | skew |
|---|---|---|---|---|---|
| `duration_sec` | 642 | 8 | 11 | 28 | 1.19 |
| `relevance` | 757 | 33 | 70 | 94 | 4.34 |
| `year` | 799 | 0 | 34 | 28 | −1.13 |
| `lowest_year` | 599 | 0 | 9 | 9 | −1.03 |
| `actual_year` | 669 | 2 | 26 | 2 | −1.10 |

They disagree where a column is skewed or very concentrated. The z-score uses the mean
and the standard deviation, which the extremes themselves inflate (masking). It flags
no `year` and no `lowest_year` at all, because the tail of old recordings widens the SD
that should expose it. The modified z-score and Tukey's fences use the median, the MAD
and the quartiles, which a tail cannot move, so they do see it. The box plots show it:
the red circles of the z-score appear only in `duration_sec`, `relevance` and
`actual_year`, while in `year` and `lowest_year` the oldest recordings lie below the
lower whisker, flagged by Tukey's fences and by the modified z-score but by no red
circle.

On `relevance` the MAD is tiny (0.009), and the modified z-score flags 70 songs,
including a whole group near 1.5 that is real (4.4.3). On `actual_year` Tukey flags 2
and the modified z-score 26: that column's quartiles are wide enough to absorb the
1950s, its MAD is not.

No criterion is better everywhere. The robust ones suit a skewed column and over-flag
a concentrated one, so the sensible use is to rank by each and look at the top of each
ranking (Lecture 4, rule 3).

**4.4.2** Both methods run on the five numeric columns of the training songs,
robust-scaled with the median and the IQR. 87 songs with fewer than two of the five
values are left out, since a point needs two coordinates to have a position. DBSCAN
uses a distance computed on the coordinates two songs share. k-means needs complete
points, so it places a missing value at the median.

- **k-means**: k = 2, the maximum of the silhouette (0.905, against 0.424 for the next
  best, k = 4). A song is flagged when its distance to its centroid is beyond Tukey's
  far fence (Q3 + 3 IQR) of those distances.
- **DBSCAN**: `min_samples` = 10 (twice the dimension) and ε = 0.509, at the knee of
  the sorted distance to the 9th neighbour.

k-means makes two clusters (795 and 32 songs) and flags 1 song. DBSCAN finds one
cluster of 824 songs and 3 noise points. They agree on none.

**4.4.3** DBSCAN. The 32-song cluster of k-means is every training song with a
relevance between 1.48 and 1.50: 32 songs lie between 1.45 and 1.51, against only 20
between 1.1 and 1.45. It is a coherent group, far from the rest on the relevance axis
(the gap on PC1 in the figure). k-means turns that group into a cluster of its own and
flags none of its members. A single extreme point instead gets pulled into the nearest
cluster and can only be caught by its distance to the centroid, which is how the one
k-means flag arises (Michael Bloomfield, 656 s). DBSCAN asks whether a point has enough
neighbours within ε. Each member of the group has at least 10, so none of them is
noise, while the 3 noise points have fewer. DBSCAN does not make the group a cluster of
its own either. Its distance uses only the coordinates two songs share, and 94 songs
outside the group lie within ε of one of its members, all 94 with no relevance: close to
the group on the other columns, they chain it to the main cluster.

This changes the decision to delete. 32 records sharing an unusual value form a
sub-population, and deleting them would cut out a real part of the data. An isolated
point is a candidate error and is worth checking one by one.

**4.4.4** Two training songs are isolated in the joint space, while no z-score, no
Tukey fence and no rule flags any of their values. Their distance to the 5th neighbour
(0.70 and 0.67) is beyond the far fence of 0.665. They are Guitar Slim, "Bad Luck Blues"
(released 1991, earliest release 1964), and Count Basie, "My Kind of Girl" (1962 in all
three dates, 277 s). The per-column view shows that each value lies between the 2nd and
the 63rd percentile of its column; what is rare is the combination.

Only the kNN distance found them. DBSCAN did not (both are inside its cluster), k-means
did not, and the modified z-score stays below 3.5 on both (−3.18 and −3.47 at most).

**4.4.5** The extreme flagged values that are correct (table of 4.4.5) are:

- the long tracks: a 656 s blues-rock track by Michael Bloomfield, a 478 s disco track
  by Curtis Mayfield, a 408 s house track;
- the relevance group near 1.5;
- the recordings from the 1950s (Eartha Kitt 1953, King Pleasure 1954, Harry James
  1955).

Their styles are ones where such values are normal: Blues-Rock, Club/Dance, Big Band,
Vocal Jazz. The criterion keeps them because Section 4 never deletes on distance: an
outlier is flagged and kept. A value is changed only when a rule from the dictionary
says it is impossible (4.3).

**4.4.6**

| case | example from this dataset |
|---|---|
| an error that is also an outlier | Mark Chesnutt, "This Heartache Never Sleeps": `Duration` 228 000, a length in milliseconds, z = 4.1. Caught by the unit rule and by the z-score |
| an error no univariate method flags, but a rule over two columns does | The Cure, "This Is a Lie": `ActualYear` 1976 and `LowestYear` 1996, both ordinary (largest modified z 2.02), but together they break the dictionary |
| an error no rule finds and only the joint distribution reveals | the candidate is Guitar Slim, "Bad Luck Blues" (4.4.4). In Section 4 this is only a suspicion; 6.1 checks it against `truth/` |
| an outlier that is not an error | Michael Bloomfield, "It's My Own Fault": 656 s, modified z 8.7, a long blues-rock track, kept |
"""

ANSWERS["4.5.1"] = """
**Covers.** 1214 of the 1323 songs have one; 109 do not, 20 of them in the test
partition. Sizes run from 118 to 1200 pixels (median 600 × 600). 282 covers are not
square and 15 have a short side below 300 px (scatter above). All are RGB. 84 groups of
songs share an identical cover file (191 songs), and 31 of those groups have songs on
both sides of the test boundary (4.1).

**Audio.** The excerpts of the 1323 songs last between 26.3 and 30.5 s (median
30.06 s). They come at three sample rates (32 kHz for 948, 22.05 kHz for 269, 44.1 kHz
for 106), and 2 are mono. Among the 893 songs restored for the ceiling, one excerpt
(`MT0002054074`) lasts 4.78 s instead of the 30 s the dictionary promises.

**Lyrics.** 205 words per song at the median, from 18 to 1030; one lyric has fewer
than 20 words.

**Does any of it threaten the evaluation?** Three things could, and each is handled.

1. Identical covers across the boundary give a cover feature a near copy of some test
   songs. 83 of the 84 groups share one artist, so this is part of the artist overlap
   of 3.5: measured by the artist-disjoint protocol of Section 8 and discussed in 14.4.
2. With three sample rates, a spectral descriptor computed on the raw files would see
   different frequency ranges: a 22.05 kHz file stops at 11 kHz. All audio is resampled
   to one rate before any feature (22 050 Hz for the engineered features, 32 kHz for
   PANNs), so every song is measured the same way, at the cost of whatever lies above
   11 kHz in the engineered features.
3. Covers of different sizes: every cover descriptor is computed on a 256 × 256 resize
   or as a proportion, so no feature measures the number of pixels.

The missing covers are a fact of the package, not an error. Their cover features are
missing and imputed inside the fold. The engineered block also keeps the absence as an
indicator (`has_cover`); the learned block has no such column, so for the final model a
missing cover is only the training medians (16.5). The 4.78 s
excerpt exists only among the restored songs used for the ceiling, and its features are
computed on what is there.
"""

ANSWERS["4.6"] = """
**4.6.1** The cleaned table is `outputs/tables/clean_metadata.csv`, with 1323 songs. It
keeps the raw columns and adds:

- the cleaned numeric columns (`duration_sec`, `year`, `lowest_year`, `actual_year`,
  `relevance`);
- the rule flags;
- the canonical artist key;
- `excluded_from_training`.

910 of the 914 training songs are used for fitting. The test songs are cleaned by the
same rules. None of the rules is estimated from data, and the thresholds of the outlier
detectors come from the training songs only.

**4.6.2** The table above gives the cost of each decision. The decisions that cost
information:

- **4 training songs leave the fitting set** (3 copies of test songs, 1 duplicate
  recording): 0.4 % of the training data, in exchange for a test partition with no
  song the model has seen.
- **Durations become missing.** On the training songs `Duration` goes from 184 missing
  values as delivered to 272 after the rules (29.8 %), because the codes join the
  blanks. This is the most expensive decision, and the reason `duration_missing` exists.
- **35 `ActualYear` values** set to missing, in a column the model does not use.
- **The day and month of every date**, since only the year is kept.

Converting units (64 durations), merging artist spellings (82 rows) and parsing two date
formats lose nothing. The outliers cost nothing either: they are flagged and kept.
"""

ANSWERS["5"] = """
**5.1** The 910 training songs kept after cleaning are Q1 364, Q2 111, Q3 346 and Q4 89.
The ratio between the largest and the smallest class is 4.09 : 1, against 4.04 : 1 over
the 1323 songs and 3.88 : 1 in the test partition. The bar chart compares the classes as
delivered with the classes after cleaning. Cleaning barely changes the proportions: the
imbalance comes from the subsampling described in `IMBALANCE.md`, which kept a quarter
of Q2 and a quarter of Q4.

**5.2** At about 4 : 1, accuracy and micro F1 (the same number when every song has one
label) mostly measure the prevalence: the constant answer already reaches 0.400.
Weighted F1 averages by support, so it follows Q1 and Q3, which hold 78 % of the songs.
The metrics that still say something about the rare classes weigh every class equally:
per-class recall and F1, their macro average, and balanced accuracy. That is why the
brief scores macro F1, and why we report the per-class figures beside it (Lecture 6).

**5.3** Always answering Q1 on the 910 training songs gives accuracy 0.400, macro F1
0.143 and balanced accuracy 0.250. 0.143 is the floor that every pipeline is compared
with.
"""

ANSWERS["6.1"] = """
Each detector is scored against the cells `truth/` records on the training songs. A
flag on a damaged cell is a true positive, and a flag on a cell that was never damaged
is a false positive (first table). Each defect family is then found or missed (second
table and bar chart).

**What was found.** Every rule that matches an injected mechanism finds all of it:
milliseconds (46 of 46), minutes (18), sentinel codes (51), future years (11), pairs of
years (32) and weight counts (30), all at recall 1.00. The values removed by B1 to B4
are all missing after cleaning, which is true by construction. The spelling rule finds
78 of the 81 altered artist names (precision 0.95). The title rule finds 44 of the 65
altered titles: it sees stray spaces and changes of case, not an appended suffix. All
25 duplicated rows are removed.

**What was missed.** 21 altered titles and 3 artist spellings. Among the single-value
outliers (H), H4 (relevance 1.84) and H5 (`ActualYear` 1921) are caught by all three
univariate criteria. The two outliers designed to look ordinary column by column are
the honest failure:

- **H1** (relevance 1.026 → 1.088) is caught only by Tukey's fence on relevance, a
  column so concentrated that even this small shift crosses it.
- **H2** (`LowestYear` 1967 → 1962) is caught by no outlier method. It counts as
  "found" only because the injected value was written in the other date format, which
  the format rule flags.

No multivariate detector found H1 or H2. The two records of 4.4.4 are not in `truth/`
either: they are real and rare, not errors, so the third example of 4.4.6 does not hold
up.

**What was flagged and never damaged.**

- Two rules have no injected cell at all: the date-format rules (530 and 224 false
  positives) and `not_found` (4). They found real defects of the published table,
  which `truth/` does not record.
- The same holds for 60 of the 81 non-positive durations: the injected code was −1 (21
  true positives), and the zeros come from the original.
- Most outlier flags fall on records that were never damaged. 92 of the 94 Tukey flags
  on relevance were never damaged: in a column this concentrated the upper fence sits
  just above the main group, so it takes the real group near 1.5 (4.4.3) and the rest of
  the right tail. None of the 34 old recordings flagged on `year` was damaged.
- DBSCAN's 3 noise points were all damaged (precision 1.00). The kNN isolation flagged
  10 songs, 4 of them damaged.

**The operating point** (precision–recall curve). Scoring `Duration` as delivered by
|modified z|, the 92 damaged cells among 730 (prevalence 0.126) are ranked with an
average precision of 0.884. The threshold in use, 3.5, gives precision 0.964 and recall
0.576. With a median of 197 s and a MAD of 46 s, the lower cut-off is about −42 s, so a
zero, a −1 or a duration written in minutes can never be flagged; the cut sees only the
high side (milliseconds and 9999). That is why the unit and sentinel rules run before
any statistic.

**The mechanisms** (last table). The inferences of 4.2 agree with `truth/` for
`ActualYear` (MAR on the artist's size), `Genres` (MAR on the target) and `Relevance`
(MCAR within the Old run). For `Duration`, 4.2 found MAR on the run and the class and
could not test MNAR, while `truth/` says MNAR. That gap is the subject of 6.3.
"""

ANSWERS["6.2"] = """
56 training records are flagged by an outlier detector and have no entry in `truth/`.
The table above shows the ten flagged by the most detectors (ties in song-id order),
with the published duration for comparison; the list under it gives every detector
that flags each one.

| # | record | what flags it | verdict |
|---|---|---|---|
| 1 | Elvis Presley, "Wear My Ring Around Your Neck" | relevance 1.50 (three criteria); 1959 on `year` and `actual_year` | sub-population: the relevance group near 1.5, and a recording of the 1950s |
| 2 | Elvis Presley, "Hot Dog" | relevance 1.50; 1957 | sub-population, both |
| 3 | Elvis Presley, "Just Because" | relevance 1.48; 1956 | sub-population, both |
| 4 | Frank Sinatra, "Lover" | relevance 1.48; 1955 | sub-population, both |
| 5 | Ray Ellis, "I'm a Fool To Want You [Take 3 - CL 1157]" | 1958 on all three dates | sub-population: a recording of the 1950s whose three dates agree; its relevance (1.036) is ordinary |
| 6 | Michael Bloomfield, "It's My Own Fault" | 656 s (three criteria), far from its k-means centroid | legitimate extreme: the published table also says 656 s, a long blues-rock track |
| 7 | Dream Theater, "Disappear" | 405 s (three criteria) | legitimate extreme: the published table also says 405 s, and nothing else in the record is unusual |
| 8 | Louis Armstrong, "Swing That Music" | relevance 1.48 | sub-population: the relevance group |
| 9 | Van Morrison, "The Mystery" | relevance 1.10; isolated in the joint space (kNN) | legitimate extreme: 1.10 lies in the sparse stretch between the main group and the group near 1.5 (20 training songs between 1.1 and 1.45, 4.4.3); its other values are ordinary |
| 10 | Willie Nelson, "What a Wonderful World" | relevance 1.49 | sub-population: the relevance group |

**No flagged value is an error.** Seven records belong to two real sub-populations:

- the songs with a relevance near 1.5 (records 1 to 4, 8 and 10): 32 training songs lie
  between 1.45 and 1.51 (4.4.3), a group of its own;
- the recordings of the 1950s (records 1 to 5). The median training year is 1998, and
  only 79 of the 799 dated songs are from before 1970, 22 from before 1960, so a
  criterion built on the median and the MAD or on the quartiles puts any 1950s date far
  out.

Three are correct extremes (6, 7 and 9).

One record does hold an error, but not where it is flagged. Record 1 has no duration
because the published table already gives 0, a defect of the original data that
`truth/` does not list, since it was not injected. The rule of 4.3 that a duration is
greater than zero set it to missing; the detectors flagged the record for its relevance
and its year.

This is the point of Lecture 4: a flag is a suspicion. On these ten, deleting what the
outlier detectors flag would have removed ten real songs and corrected nothing, while
the one real defect was found by a rule.
"""

ANSWERS["6.3"] = """
The column is `Duration`, and the imputers are fitted on the cleaned training songs.
Two sets of cells are scored:

- the 124 training durations the damage actually removed (B1), against the values
  `truth/` says they had;
- a 20 % random mask of observed durations, the usual mask-and-recover check, which by
  construction can only be MCAR.

| cells | method | RMSE (s) | bias (s) |
|---|---|---|---|
| B1, real values (124) | median | 154.4 | −79.0 |
| | mean | 150.5 | −71.2 |
| | kNN (k = 5) | 149.8 | −65.7 |
| | iterative | 152.0 | −72.6 |
| MCAR mask (141) | median | 75.7 | −12.3 |
| | mean | 74.9 | −4.4 |
| | kNN (k = 5) | 80.1 | −4.6 |
| | iterative | 73.6 | −4.3 |

The removed durations are not a random sample. They average 284.0 s, against 212.8 s
for the durations that remained, and spread twice as wide (SD 133.1 s against 63.3 s).
Long tracks were more likely to lose their duration, which is the MNAR mechanism that
4.2 could not test.

On the real cells every method makes the songs too short, by 66 to 79 s, and the RMSE
is about double that of the mask. Using the other columns (kNN, iterative) gains about
10 s of bias: relevance and the release year say little about how long a track is, so a
multivariate imputer has little to work with.

The MCAR mask would have approved all four methods, with biases of a few seconds. A
check run only under MCAR measures the imputer under a mechanism this column does not
have, and it misses most of the error. That is the main result of this question.

For the model, the choice between the four methods matters less than keeping the
absence visible. The pipeline imputes `duration_sec` with the training median inside
each fold and keeps the `duration_missing` indicator, so a missing duration still says
"probably a longer track" (Lecture 3, rule 6).
"""

ANSWERS["6.4"] = """
The measurements of Section 6 rest on `truth/`, and `truth/` covers only what was
injected. For the columns without ground truth they support four conclusions.

1. **A rule that is right on the injected cells is right in general.** A rule tests
   whether a value can be true, whatever put it there, so its recall of 1.00 on the
   injected units, codes and pairs carries over to the same defects elsewhere. The
   format rules and the `not_found` rule found defects of the published table with no
   help from `truth/`.
2. **Nothing similar holds for the statistical detectors.** Most univariate criteria
   have a precision between 0.00 and 0.18 against `truth/`. That is a lower bound, since
   a flag absent from `truth/` may be an original defect, although in 6.2 none of the
   ten was. Their recall on columns without injected outliers is unknown, and the two
   outliers built to look ordinary (H1, H2) escaped every multivariate method.
3. **Missing values deserve caution.** On `Duration` the mechanism inferred from the
   data was incomplete (4.2), and the imputation that looked unbiased under an MCAR
   check was 66 to 79 s too short on the real cells (6.3). The same can happen in a
   column without ground truth, and no check on the observed values can reveal it.
   What we can do is keep the missing indicators, so the model sees the absence, and
   avoid any decision that depends on imputed values being right.
4. **The cleaning is defensible, not proven correct.** Every decision has a rule, a
   count and a cost (4.6), and the same decisions are applied to the test partition.
   Whether the cleaned values equal the true ones is known only for the cells `truth/`
   covers.
"""
