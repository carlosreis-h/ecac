# Section 8 — Validation protocol (Experiment 1) · answers ready to paste

> **Fonte dos números:** `outputs/tables/section7_8_baseline.json`,
> `section7_stratified_folds.csv`, `section8_artist_folds.csv`, `section3_artists.json`
> — produzidos por `src/run_baseline.py` e `src/run_eda.py` (seed 42).
> **Língua:** inglês (D014). Reconferir se `run_baseline.py` voltar a correr.

---

## 8.1 — Both estimates and the gap

**Answer.**

The same pipeline, the same grid and the same 914 songs, scored two ways:

| estimate | macro F1 | accuracy |
|---|---|---|
| five-fold cross-validation stratified by class | **0.318 ± 0.045** | 0.397 ± 0.041 |
| five-fold cross-validation, artist-disjoint | **0.310 ± 0.041** | 0.401 ± 0.041 |
| **gap (stratified − artist)** | **+0.008** | −0.004 |

The artist-disjoint out-of-fold prediction, pooled over the 914 songs, gives
macro F1 **0.313**, 95 % bootstrap interval **[0.280, 0.346]**.

The gap is **0.8 percentage points of macro F1 — about a fifth of one standard
deviation across folds**, and in accuracy it has the opposite sign. On these
features the artist is not doing the work.

That result needs stating carefully, because it is *not* evidence that the
protocol choice is irrelevant. It is evidence about *these five columns*. The
baseline reads `Relevance`, `Duration`, `Sample`, `num_Genres` and `num_MoodsAll`,
four of which are almost empty or unvalidated; a feature set that carries almost no
information about the song carries almost no information about the artist either, so
there is nothing for the shared artist to amplify. The mechanism that makes
artist-disjoint optimism appear needs a representation that can identify the artist
— timbre, production, vocal colour — and that representation arrives in Section 10.
**The 0.008 measured here is therefore a lower bound, not the size of the effect.**

---

## 8.2 — The two estimates answer two different questions

**Answer.**

They differ in one thing: whether a song's own artist may appear among its
neighbours.

The **stratified** estimate answers: *how well does this pipeline label a new song
from an artist it has already heard?* Every fold contains songs of artists that are
also in the training part, so the model is allowed to recognise the artist and
transfer whatever it knows about them. That is a legitimate question — it is what a
recommendation system faces when a known artist releases a new track.

The **artist-disjoint** estimate answers: *how well does this pipeline label a song
from an artist it has never heard?* No artist sits on both sides of any split, so
the neighbours of every test song come from different artists, and only the
song-level content can transfer. That is also a legitimate question — it is what a
catalogue faces when it ingests music it has never carried.

Neither is more correct. They are two different deployment situations, and the
number that is honest depends on which one the model will meet. Reporting only the
first overstates the model in the second; reporting only the second understates it
in the first.

---

## 8.3 — Which estimate should the test partition reproduce?

**Answer.**

The **stratified** one, and in this dataset the reason is measurable rather than
theoretical.

The test partition was not built by artist: it is a random 31 % of the 1323 songs.
Measured on the manifest, **223 of the 409 test songs (54.5 %) share a canonical
artist with the training partition**, out of 776 artists in the table; 214 artists
have more than one song, and the largest has 22. Among those 223 songs, the artist's
majority quadrant is the true quadrant in **70.4 %** of cases. A rule that knew only
the artist — no audio, no lyrics, no cover — would therefore be right on
223 × 0.704 ≈ **157 of 409 test songs, 38 %**, before looking at anything else.

So the test partition shares the property that defines the stratified estimate: the
model may meet songs from artists it has already seen. It should therefore
reproduce 0.318 and not 0.310. It is not a property of the model; it is a property
of how the partition was drawn.

This also fixes what to expect in 14.4: the test score and the artist-disjoint
validation score measure different things, so any difference between them is partly
this and not evidence of overfitting.

---

## 8.4 — Which question does the application face, and which protocol is used from here on?

**Answer.**

The application of Section 16 receives **one song and nothing else**: metadata, an
audio file, a lyrics file and a cover. It does not know whether the artist is in the
training catalogue, and it will be asked about both cases. A streaming catalogue
serves new releases by known artists constantly, so the situation of the stratified
estimate is the common one; the artist-disjoint situation is the one that appears
whenever the catalogue grows.

**The protocol used for the rest of the project is artist-disjoint**
(`StratifiedGroupKFold(5)`, groups = the canonical artist key of 4.1.5), in both the
outer and the inner loop. Three reasons.

First, it is the **conservative** of the two. When a representation memorises the
artist it is rewarded by the stratified protocol and punished by the artist-disjoint
one; choosing the conservative protocol means every representation is judged on
song-level content, which is the thing Section 10 is trying to build. If a
representation wins under artist-disjoint, it wins for the right reason.

Second, it keeps the choice **comparable across conditions**. All five experiments
are scored the same way, and the grid of Section 12 compares 36 cells; mixing two
protocols across cells would make the differences uninterpretable.

Third, the stratified estimate is still **reported alongside**, as 8.1 does. The two
numbers together are more informative than either alone: their difference is a direct
measurement of how much the model is leaning on the artist, and that measurement
becomes interesting the moment the features become strong — which is exactly what
Section 12 will show.

One consequence has to be accepted and written down: because the protocol is
conservative and the test partition is not (8.3), the test score of 14.2 is expected
to be **higher** than the validation score. That is one of the three effects that
14.4 has to weigh, and 8.3 has already sized the artist part of it.

---

## Checklist antes de colar

- [ ] `python src/run_baseline.py` — confirmar 0.3177 / 0.0450 e 0.3097 / 0.0406.
- [ ] Confirmar o gap: 0.3177 − 0.3097 = **0.0080**.
- [ ] Confirmar em `section3_artists.json`: 223 · 409 · 0.704 · 776 · 214.
- [ ] Confirmar o bootstrap: 0.3133 [0.2800, 0.3462].
- [ ] Se a representação de áudio já estiver pronta, correr o mesmo par de estimativas
      com ela. **Se o gap crescer, essa é a frase mais forte da secção 8** e a previsão
      do último parágrafo de 8.1 fica confirmada com dados.
