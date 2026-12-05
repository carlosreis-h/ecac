"""Generate notebooks/02_protocol.ipynb (Sections 7 to 9: Experiments 1 and 2).

    python src/make_part2.py
    python -m nbconvert --to notebook --execute --inplace notebooks/02_protocol.ipynb
"""

from __future__ import annotations

import json

from answers_part2 import ANSWERS
from make_notebooks import NOTEBOOKS, SETUP, code, md, notebook


def answer(number: str) -> dict:
    return md(f"### Answer {number}\n\n" + ANSWERS[number].strip("\n"))


def part2() -> dict:
    cells: list[dict] = []
    add = cells.append

    add(md("""
# ECAC — Part 2: the classifier, the validation protocol and the preprocessing

Sections **7 to 9** of the brief: the baseline, Experiment 1 (how to validate) and
Experiment 2 (what the preprocessing is worth).

Every condition is scored by nested cross-validation (`src/evaluation.py`). Inside
each outer fold, a grid search on the training part chooses k (odd, 1 to 31), the
distance (Euclidean, Manhattan) and the weighting (uniform, distance), always on the
same grid. Everything fitted from data is a step of the pipeline, so it is fitted
inside the fold. The score is macro F1, the mean over the five outer folds with its
standard deviation, with accuracy beside it. Every condition is appended to
`outputs/tables/experiments_log.csv`, and the tables below are read from it.
"""))
    add(code(SETUP + r"""
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import data
import experiments
from blocks import BlockScaler, block_positions
from config import METADATA_CSV
from evaluation import knn_param_grid

warnings.filterwarnings("ignore", category=FutureWarning)


def knn_pipeline(*steps):
    return Pipeline(list(steps) + [("kneighborsclassifier", KNeighborsClassifier())])


def show(rows):
    columns = ["experiment", "condition", "scheme", "n_songs", "f1_macro_mean", "f1_macro_sd",
               "accuracy_mean", "accuracy_sd", "k_per_fold", "metric_mode", "weights_mode"]
    print(pd.DataFrame(rows)[columns].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
"""))

    # ------------------------------------------------------------------ 7
    add(md("""
## 7. The classifier

### 7.1 The simplest pipeline that runs end to end

The numeric columns of `metadata.csv` as pandas reads them, median imputation, no
scaling, kNN, 5-fold cross-validation stratified by class, on the 914 songs outside
the test partition (exact duplicate rows removed, nothing else changed).
"""))
    add(code(r"""
raw = pd.read_csv(METADATA_CSV).drop_duplicates()
test_ids = set(pd.read_csv(TEST_CSV)["Audio_Song"])
raw_train = raw[~raw["Audio_Song"].isin(test_ids)].reset_index(drop=True)
numeric_as_read = raw_train.drop(columns=["Quadrant"]).select_dtypes("number").columns.tolist()
X7 = raw_train[numeric_as_read]
y7 = raw_train["Quadrant"].to_numpy()
g7 = raw_train["Artist"].map(cleaning.canonical_artist).to_numpy()
print(f"songs: {len(raw_train)}; numeric columns as read: {numeric_as_read}")

baseline = Pipeline([("imputer", SimpleImputer(strategy="median")),
                     ("kneighborsclassifier", KNeighborsClassifier(n_neighbors=5))])
stratified = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
k5 = cross_validate(baseline, X7, y7, cv=stratified, scoring=["f1_macro", "accuracy"])
print(f"k = 5: macro F1 {k5['test_f1_macro'].mean():.3f} ± {k5['test_f1_macro'].std(ddof=1):.3f}; "
      f"accuracy {k5['test_accuracy'].mean():.3f} ± {k5['test_accuracy'].std(ddof=1):.3f}")
"""))
    add(answer("7.1"))

    add(md("""
### 7.2 k = 5 against k chosen properly

"Properly" means inside each outer fold, on the grid of the brief, by an inner 3-fold
cross-validation of that fold's training part. The same five outer folds as above.
"""))
    add(code(r"""
chosen = experiments.run_condition("E0 baseline", "metadata as read, median, no scaling", knn_pipeline(
    ("imputer", SimpleImputer(strategy="median"))), X7, y7, scheme="stratified")
show([chosen])

predicted_k5 = cross_val_predict(baseline, X7, y7, cv=stratified)
predicted_chosen = chosen["oof"]
for name, predicted in (("k = 5", predicted_k5), ("k chosen", predicted_chosen)):
    share = pd.Series(predicted).value_counts(normalize=True).reindex(QUADRANTS).fillna(0)
    recall = recall_score(y7, predicted, labels=list(QUADRANTS), average=None)
    print(f"{name:9s} predicted share Q1/Q2/Q3/Q4: " + "/".join(f"{v:.2f}" for v in share)
          + "   recall Q1/Q2/Q3/Q4: " + "/".join(f"{v:.2f}" for v in recall))
print("true share Q1/Q2/Q3/Q4:", "/".join(f"{v:.2f}" for v in pd.Series(y7).value_counts(normalize=True).reindex(QUADRANTS)))
"""))
    add(answer("7.2"))

    add(md("""
### 7.3 Choosing k on the folds that are reported

The same grid, chosen on the same five folds that are then reported (no inner loop),
against the nested estimate. The same comparison on labels shuffled at random, where
the honest answer is chance, makes the bias visible on its own.
"""))
    add(code(r"""
grid = GridSearchCV(knn_pipeline(("imputer", SimpleImputer(strategy="median"))), knn_param_grid(),
                    scoring="f1_macro", cv=stratified).fit(X7, y7)
print(f"real labels    : best of {len(grid.cv_results_['params'])} settings on the reported folds "
      f"{grid.best_score_:.3f}  |  nested {chosen['f1_macro_mean']:.3f}")

rng = np.random.default_rng(SEED)
gaps = []
for repeat in range(5):
    shuffled = rng.permutation(y7)
    flat = GridSearchCV(knn_pipeline(("imputer", SimpleImputer(strategy="median"))), knn_param_grid(),
                        scoring="f1_macro", cv=stratified).fit(X7, shuffled).best_score_
    nested = experiments.run_condition("7.3 noise", f"shuffled labels {repeat}", knn_pipeline(
        ("imputer", SimpleImputer(strategy="median"))), X7, shuffled, scheme="stratified", log=False)["f1_macro_mean"]
    gaps.append((flat, nested))
    print(f"shuffled labels {repeat}: best on the reported folds {flat:.3f}  |  nested {nested:.3f}")
gaps = np.array(gaps)
print(f"mean over 5 shuffles: {gaps[:, 0].mean():.3f} against {gaps[:, 1].mean():.3f}")
"""))
    add(answer("7.3"))

    add(md("### 7.4 When a change to the pipeline moves the best k"))
    add(answer("7.4"))

    # ------------------------------------------------------------------ 8
    add(md("""
## 8. Validation protocol — Experiment 1

The pipeline of 7, scored two ways: 5-fold stratified by class, and 5-fold with all
the songs of an artist in the same fold (`StratifiedGroupKFold` on the canonical
artist key of 4.1.5, in the outer and in the inner loop).
"""))
    add(code(r"""
e1_stratified = experiments.run_condition("E1 validation", "stratified 5-fold", knn_pipeline(
    ("imputer", SimpleImputer(strategy="median"))), X7, y7, groups=g7, scheme="stratified")
e1_artist = experiments.run_condition("E1 validation", "artist-disjoint 5-fold", knn_pipeline(
    ("imputer", SimpleImputer(strategy="median"))), X7, y7, groups=g7, scheme="artist")
show([e1_stratified, e1_artist])
print(f"gap (stratified - artist-disjoint): macro F1 {e1_stratified['f1_macro_mean'] - e1_artist['f1_macro_mean']:+.3f}, "
      f"accuracy {e1_stratified['accuracy_mean'] - e1_artist['accuracy_mean']:+.3f}")

folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X7, y7))
shared = [np.isin(g7[test], g7[train]).mean() for train, test in folds]
print(f"stratified folds: share of held-out songs whose artist is also in the training part: "
      + ", ".join(f"{s:.0%}" for s in shared))
"""))
    add(md("""
The baseline sees only a few metadata columns, which say little about who the artist
is. The same two estimates on the engineered representation of Section 10 (audio,
lyrics, cover and metadata features, each block standardised and weighted) show what
happens when the features can recognise an artist.
"""))
    add(code(r"""
rows = data.fit_songs()
y = data.labels(rows)
g = data.groups(rows)
engineered = data.representation("engineered", rows["Audio_Song"])
positions = block_positions(engineered.columns, lambda c: c.split("__")[0])
X_eng = engineered.to_numpy()
print(f"engineered representation: {X_eng.shape[0]} songs x {X_eng.shape[1]} columns in {len(positions)} blocks")
e1b_stratified = experiments.run_condition("E1 validation (engineered)", "stratified 5-fold", knn_pipeline(
    ("blocks", BlockScaler(blocks=positions))), X_eng, y, groups=g, scheme="stratified")
e1b_artist = experiments.run_condition("E1 validation (engineered)", "artist-disjoint 5-fold", knn_pipeline(
    ("blocks", BlockScaler(blocks=positions))), X_eng, y, groups=g, scheme="artist")
show([e1b_stratified, e1b_artist])
print(f"gap (stratified - artist-disjoint): macro F1 {e1b_stratified['f1_macro_mean'] - e1b_artist['f1_macro_mean']:+.3f}")
"""))
    add(answer("8"))

    # ------------------------------------------------------------------ 9
    add(md("""
## 9. Effect of the preprocessing — Experiment 2

The pipeline of 7, one step added at a time, under the protocol chosen in 8
(artist-disjoint). All steps run on the same 910 fitting songs, so the outer folds are
identical and two steps can be compared fold by fold. The 4 songs removed by the
cleaning of 4.1 are the only difference from the 914 of Section 7.

| step | columns | imputation | scaling |
|---|---|---|---|
| raw | the 5 numeric columns as read | median | none |
| cleaned | the same 5, after the rules of 4.3 (`num_*` rebuilt) | median | none |
| cleaned, columns decided | `duration_sec` and `year`: the catalogue and leaking columns of 3 removed | median | none |
| imputed per column | the same, plus `duration_missing` and `year_missing` (4.2.2) | median and indicator | none |
| scaled | the same | median and indicator | standardised |
"""))
    add(code(r"""
fit_ids = set(rows["Audio_Song"])
raw910 = raw_train[raw_train["Audio_Song"].isin(fit_ids)].set_index("Audio_Song").loc[rows["Audio_Song"]].reset_index()
assert (raw910["Quadrant"].to_numpy() == y).all()

steps = {
    "raw": raw910[numeric_as_read],
    "cleaned": pd.DataFrame({"duration_sec": rows["duration_sec"], "Relevance": rows["relevance"],
                             "Sample": pd.to_numeric(rows["Sample"], errors="coerce"),
                             "num_genres": rows["num_genres"], "num_moodsall": rows["num_moodsall"]}),
    "cleaned, columns decided": rows[["duration_sec", "year"]],
    "imputed per column": rows[["duration_sec", "year"]].assign(
        duration_missing=rows["duration_sec"].isna().astype(float), year_missing=rows["year"].isna().astype(float)),
}
steps["scaled"] = steps["imputed per column"]
pipelines = {name: knn_pipeline(("imputer", SimpleImputer(strategy="median"))) for name in steps}
pipelines["scaled"] = knn_pipeline(("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()))

e2 = {}
for name, X in steps.items():
    e2[name] = experiments.run_condition("E2 preprocessing", name, pipelines[name], X, y, groups=g, scheme="artist")
# 9.5: the price of the column decision, measured on its own
e2["cleaned, Relevance kept"] = experiments.run_condition(
    "E2 preprocessing", "cleaned, columns decided, Relevance kept",
    knn_pipeline(("imputer", SimpleImputer(strategy="median"))),
    rows[["duration_sec", "year", "relevance"]], y, groups=g, scheme="artist")
show(list(e2.values()))
"""))
    add(code(r"""
log = experiments.read_log()
order = ["raw", "cleaned", "cleaned, columns decided", "imputed per column", "scaled"]
table = []
for previous, current in zip(order[:-1], order[1:]):
    c = experiments.compare(log, "E2 preprocessing", current, "E2 preprocessing", previous)
    table.append({"step": f"{previous} -> {current}", "macro F1 before": c["score_B"], "after": c["score_A"],
                  "difference": c["difference"], "95% interval (corrected)": f"[{c['low']:+.3f}, {c['high']:+.3f}]",
                  "p": c["p"]})
c = experiments.compare(log, "E2 preprocessing", "cleaned, columns decided", "E2 preprocessing",
                        "cleaned, columns decided, Relevance kept")
table.append({"step": "Relevance kept -> removed", "macro F1 before": c["score_B"], "after": c["score_A"],
              "difference": c["difference"], "95% interval (corrected)": f"[{c['low']:+.3f}, {c['high']:+.3f}]", "p": c["p"]})
print(pd.DataFrame(table).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
"""))
    add(md("""
The metadata pipeline has two or three columns, so scaling has little to rearrange.
The same step on the engineered representation of Section 10 (90 columns in units from
hertz to proportions) shows what scaling does to a kNN when the columns disagree in
scale: median imputation alone, against imputation and standardisation.
"""))
    add(code(r"""
unscaled = experiments.run_condition("E2 preprocessing (engineered)", "imputed, not scaled", knn_pipeline(
    ("imputer", SimpleImputer(strategy="median"))), X_eng, y, groups=g, scheme="artist")
scaled = experiments.run_condition("E2 preprocessing (engineered)", "imputed and standardised", knn_pipeline(
    ("blocks", BlockScaler(blocks=None))), X_eng, y, groups=g, scheme="artist")
show([unscaled, scaled])
c = experiments.compare(experiments.read_log(), "E2 preprocessing (engineered)", "imputed and standardised",
                        "E2 preprocessing (engineered)", "imputed, not scaled")
print(f"difference {c['difference']:+.3f}, 95% interval (corrected) [{c['low']:+.3f}, {c['high']:+.3f}], p = {c['p']:.4f}")
spread = pd.Series(np.nanstd(X_eng, axis=0), index=engineered.columns).sort_values(ascending=False)
print("largest standard deviations, unscaled:", {k.split('__')[1]: round(v, 1) for k, v in spread.head(4).items()})
print(f"share of the total variance held by the 3 widest columns: {(spread.head(3) ** 2).sum() / (spread ** 2).sum():.1%}")
"""))
    add(answer("9.1-9.2"))

    add(md("### 9.3 Does the order of the steps matter?"))
    add(code(r"""
raw_duration = pd.to_numeric(raw910["Duration"], errors="coerce")
clean_duration = rows["duration_sec"]
print(f"Duration as read     : mean {raw_duration.mean():10,.1f} s   SD {raw_duration.std():10,.1f}   missing {int(raw_duration.isna().sum())}")
print(f"Duration after rules : mean {clean_duration.mean():10,.1f} s   SD {clean_duration.std():10,.1f}   missing {int(clean_duration.isna().sum())}")
span = clean_duration.max() - clean_duration.min()
print(f"the real range of durations ({clean_duration.min():.0f} to {clean_duration.max():.0f} s) is "
      f"{span / raw_duration.std():.4f} SD wide when the SD comes from the raw column, "
      f"and {span / clean_duration.std():.2f} SD wide after the rules")

# Scaling the raw column (codes and milliseconds still in it) against scaling after the rules.
scaled_before = experiments.run_condition(
    "E2 preprocessing", "order: scaled before the rules", knn_pipeline(
        ("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())),
    raw910[["Duration"]].assign(year=rows["year"]), y, groups=g, scheme="artist")
scaled_after = experiments.run_condition(
    "E2 preprocessing", "order: scaled after the rules", knn_pipeline(
        ("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())),
    rows[["duration_sec", "year"]], y, groups=g, scheme="artist")
show([scaled_before, scaled_after])
print(f"mean imputation before the rules would fill {int(raw_duration.isna().sum())} songs with "
      f"{raw_duration.mean():,.0f} s ({raw_duration.mean() / 3600:.1f} h); after them, with {clean_duration.mean():.0f} s")
"""))
    add(answer("9.3"))

    add(md("""
### 9.4 The cleaning, one defect family at a time

Starting from the raw columns on the 910 songs, one family of rules is applied at a
time. The rows removed by 4.1 are compared separately: the raw pipeline on the 914
songs against the same pipeline on the 910.
"""))
    add(code(r"""
def raw_with(fix):
    frame = raw910[numeric_as_read].copy()
    duration = pd.to_numeric(raw910["Duration"], errors="coerce")
    if fix == "sentinel codes":
        frame["Duration"] = duration.mask((duration <= 0) | (duration == 9999))
    elif fix == "units":
        frame["Duration"] = duration.where(~((duration > 0) & (duration < cleaning.EXCERPT_SECONDS)), duration * 60)
        frame["Duration"] = frame["Duration"].where(~((duration > cleaning.MILLISECONDS_ABOVE) & (duration != 9999)), duration / 1000)
    elif fix == "counts rebuilt":
        frame["num_Genres"] = rows["num_genres"].to_numpy()
        frame["num_MoodsAll"] = rows["num_moodsall"].to_numpy()
    return frame

families = {}
for fix in ["sentinel codes", "units", "counts rebuilt"]:
    families[fix] = experiments.run_condition("E2 families", fix, knn_pipeline(
        ("imputer", SimpleImputer(strategy="median"))), raw_with(fix), y, groups=g, scheme="artist")
duplicates_914 = experiments.run_condition("E2 families", "raw, 914 songs (before 4.1)", knn_pipeline(
    ("imputer", SimpleImputer(strategy="median"))), X7, y7, groups=g7, scheme="artist", log=False)

rows_out = [{"family": "none (raw, 910 songs)", "macro F1": e2["raw"]["f1_macro_mean"], "difference": 0.0,
             "k per fold": e2["raw"]["k_per_fold"]}]
log = experiments.read_log()
for fix, result in families.items():
    c = experiments.compare(log, "E2 families", fix, "E2 preprocessing", "raw")
    rows_out.append({"family": fix, "macro F1": result["f1_macro_mean"], "difference": c["difference"],
                     "95% interval (corrected)": f"[{c['low']:+.3f}, {c['high']:+.3f}]", "k per fold": result["k_per_fold"]})
rows_out.append({"family": "duplicates and copies of test songs (914 -> 910 songs)", "macro F1": e2["raw"]["f1_macro_mean"],
                 "difference": e2["raw"]["f1_macro_mean"] - duplicates_914["f1_macro_mean"],
                 "95% interval (corrected)": "not paired: different songs", "k per fold": e2["raw"]["k_per_fold"]})
print(pd.DataFrame(rows_out).to_string(index=False, float_format=lambda v: f"{v:+.3f}" if abs(v) < 0.2 else f"{v:.3f}"))
"""))
    add(answer("9.4"))

    add(md("### 9.5 A step that lowers the score"))
    add(answer("9.5"))

    add(md("""
### The hyperparameters chosen by every condition so far

Read from the log; Sections 12 and 13 add to it.
"""))
    add(code(r"""
log = experiments.read_log()
part2 = log[log["experiment"].str.match(r"E[012] ")]             # this notebook's experiments; 12 to 14 add theirs
print(part2[["experiment", "condition", "scheme", "f1_macro_mean", "k_per_fold", "metric_mode", "weights_mode"]]
      .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

curve = experiments.score_by_k(knn_pipeline(("imputer", SimpleImputer(strategy="median"))), X7.to_numpy(), y7, g7,
                               scheme="artist", metric=e1_artist["metric_mode"], weights=e1_artist["weights_mode"])
curve.to_csv(TABLES_OUT / "score_by_k_baseline.csv", index=False)
print(f"\nbaseline, macro F1 against k (artist-disjoint outer folds, {e1_artist['metric_mode']}, {e1_artist['weights_mode']}):")
print(curve[["k", "f1_macro_mean", "f1_macro_sd"]].set_index("k").T.to_string(float_format=lambda v: f"{v:.3f}"))
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.errorbar(curve["k"], curve["f1_macro_mean"], yerr=curve["f1_macro_sd"], marker="o", color="#555", capsize=2)
ax.axhline(0.143, color="black", linestyle="--", linewidth=1, label="always Q1")
ax.set_xlabel("k"); ax.set_ylabel("macro F1, artist-disjoint outer folds")
ax.set_title(f"Baseline: score against k ({e1_artist['metric_mode']}, {e1_artist['weights_mode']})")
ax.legend()
save(fig, "s7_score_by_k_baseline.png")
"""))
    return notebook(cells)


def main() -> None:
    path = NOTEBOOKS / "02_protocol.ipynb"
    path.write_text(json.dumps(part2(), indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
