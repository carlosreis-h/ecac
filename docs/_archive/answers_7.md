# Section 7 — The classifier (baseline) · answers ready to paste

> **Fonte dos números:** `outputs/tables/section7_8_baseline.json`,
> `outputs/tables/section7_stratified_folds.csv`, `outputs/tables/section8_artist_folds.csv`
> — todos produzidos por `src/run_baseline.py` (seed 42).
> **Língua:** inglês (decisão D014). **Não alterar os números à mão:** se o
> `run_baseline.py` voltar a correr, isto tem de ser reconferido.

---

## 7.1 — The simplest pipeline that runs end to end

**Answer.**

The baseline is the shortest path from the table to a prediction, built so that
every later condition has something honest to be compared against. It has four
parts and nothing else: the **numeric columns of `metadata.csv` exactly as they
are read**, a **median imputer**, **no scaling**, and **kNN**. It is scored by
five-fold cross-validation stratified by class on the **914 songs outside the
test partition**.

The five columns the literal reading of the brief admits are `Relevance`,
`Duration`, `Sample`, `num_Genres` and `num_MoodsAll`. Read as they arrive, three
of them are already a warning about the table. `Duration` has a minimum of **−1**
and a maximum of **367 000** — the sentinel and the millisecond error of Section
4.3, untouched, because 7.1 asks for the table *as read*. `num_Genres` and
`num_MoodsAll` are missing in **98.9 %** of the training rows, so after median
imputation they are almost constant and carry almost no information.

One caveat is recorded rather than hidden. `num_MoodsAll` counts the tags in
`MoodsAll`, and the MERGE labels were obtained by mapping AllMusic emotion tags
onto valence and arousal. It is therefore a derivative of the label and appears in
`config.LEAKAGE_COLUMNS`. It is kept here because 7.1 says "as read", and its
98.9 % missingness makes it inert in practice — but it is removed from every
condition from Section 9 onwards, and the reason is stated in 3.3.

**Numbers.** With `k = 5` the pipeline scores **macro F1 0.291 ± 0.056** and
**accuracy 0.418 ± 0.031**. It runs end to end: 914 songs, five folds, 183 test
songs per fold.

> ⚠️ **Antes de colar:** confirmar a frase "removed from every condition from
> Section 9 onwards" — só é verdade se a secção 9 for realmente construída sem
> estas duas colunas. Se não for, cortar a frase. **Não deixar uma promessa que o
> código não cumpre.**

---

## 7.2 — `k = 5` against `k` chosen properly

**Answer.**

The two runs differ in one thing only: in the first the number of neighbours is
frozen at 5, in the second `k`, the distance and the weighting are chosen **inside
each outer training fold** (`GridSearchCV`, `k` over the odd values 1–31, euclidean
against manhattan, uniform against distance — 64 settings) and the chosen model is
then scored on the part held out.

| condition | macro F1 | accuracy |
|---|---|---|
| `k = 5` frozen | 0.291 ± 0.056 | **0.418 ± 0.031** |
| `k`, metric and weights chosen inside each fold | **0.318 ± 0.045** | 0.397 ± 0.041 |
| majority rule (always Q1) | 0.143 | 0.400 |

The inner search chose **k = 1** in four of the five outer folds (euclidean,
uniform) and **k = 3** in the fifth.

**Where they disagree, and why.** They disagree in *direction*: tuning raises
macro F1 by **0.027** and lowers accuracy by **0.021**. The cause is what k = 1
does to the two rare classes. A single neighbour votes with its own label, so Q2
and Q4 are predicted whenever a test song happens to land nearest to one of them;
a majority vote over five neighbours drowns those two classes in Q1 and Q3, which
hold 78 % of the training songs (366 + 347 of 914). Macro F1 gives every class the
same weight and therefore rewards the change. Accuracy counts songs and therefore
punishes it.

The third row is the one that matters for reading the table. The tuned baseline's
accuracy of **0.397** is *below* the majority rule's **0.400**: in accuracy this
pipeline is indistinguishable from always answering Q1. Accuracy on a 4:1
distribution is measuring the class prior, not the model. That is why the project
scores macro F1 throughout, and why the two numbers must always be read together.

---

## 7.3 — Why choosing `k` on the reported folds does not survive the test partition

**Answer.**

Because the same rows would then be used to *choose* and to *report*, and the
reported number would no longer estimate the procedure — it would estimate the
best of 64 procedures on one particular sample.

The mechanism is selection bias. Each of the 64 settings produces a noisy
estimate; taking the maximum of 64 noisy numbers returns a value that is higher
than any of their true means, and the more settings, the higher it climbs. What is
being reported is then the winner of a search that has already seen the answers.
The lecture demonstrates the extreme case: on ten tables of pure noise, where the
correct answer is 0.5, the best of the same 64-setting grid never falls below
chance — the search manufactures signal that is not in the data. The same bias
appears with feature selection: keeping the 20 features most associated with the
label on all rows and cross-validating afterwards gives 0.788 on pure noise, while
repeating the selection inside each fold gives 0.524, against a chance level of
0.500.

Choosing `k` on the folds that are then reported produces the first of those two
numbers. The test partition is a fresh draw that took no part in the search, so it
regresses to the honest value, and the gap between the two is the size of the
optimism. It is also why no valid conclusion can be drawn from comparing conditions
whose hyperparameters were each frozen at the value that happened to be best on the
same folds: the comparison is then between 64 searches, not between pipelines.

The remedy used here is nested cross-validation, and it is what makes the 0.318 of
7.2 an honest figure: the inner loop only chooses, the outer loop only scores, and
the mean of the outer scores estimates the whole procedure — search, choose, refit.

---

## 7.4 — When a change to the pipeline moves the best `k`, what does that say about the feature space?

**Answer.**

It says the geometry of the space has changed, because `k` is not a property of the
data alone: it is the width of the neighbourhood in which the labels are assumed to
be constant, and that width is expressed in the same units as the distance.

Two things move it. The first is **scale**. kNN sums squared differences across
columns, so a column whose values span hundreds dominates one whose values span
hundredths; the neighbours are then chosen by that column alone. Standardising
changes which features the distance sees, and with them the optimal `k` — the
same 235 subjects, the same three columns and the same model gave one answer before
scaling and another after, because before scaling the neighbours were, to all
intents, the subjects with the most similar intracranial volume. The second is
**dimensionality**. Adding dimensions thins the sample and compresses the contrast
between the nearest and the farthest neighbour; the k-th neighbour then sits at a
distance that no longer separates signal from noise, and the `k` that minimises the
error moves.

**In this dataset the movement is itself the evidence.** In the stratified run the
search converged on **k = 1 in four folds out of five**. k = 1 is the model that
trusts a single neighbour, and it is what a search chooses when the distance carries
almost no local information: with a well-behaved space the error curve has a
minimum somewhere in the middle, and the search finds it. The same search over the
artist-disjoint folds chose **1, 1, 5, 7 and 31** — a spread of two orders of
magnitude across folds of the same data. A feature space that supports a stable
notion of "near" produces a stable `k`; this one does not.

That is the empirical justification for the whole of Section 10: with five
unscaled metadata columns, four of which are near-constant or unvalidated, there is
no scale at which the neighbours mean something. Every representation built later
has to be judged by whether it gives the distance a stable meaning — visible, in
this project, as the `k` chosen by the inner search settling down.

---

## Checklist antes de colar no notebook

- [ ] Correr `python src/run_baseline.py` uma vez e confirmar que os seis números
      continuam iguais (0.291 / 0.056 / 0.418 / 0.031 / 0.318 / 0.045 / 0.397 / 0.041).
- [ ] Confirmar em `section7_stratified_folds.csv` que o `k` escolhido é 3, 1, 1, 1, 1.
- [ ] Confirmar em `section8_artist_folds.csv` que o `k` é 5, 1, 1, 7, 31.
- [ ] Decidir a frase de 7.1 sobre `num_MoodsAll` (ver aviso).
- [ ] Colar cada resposta sob o número da pergunta, em célula Markdown, **depois**
      da célula de código que imprime os números.
