"""Generate notebooks/04_final.ipynb (Sections 13 to 16: balancing, test, interpretation, deployment).

    python src/make_part4.py
    python -m nbconvert --to notebook --execute --inplace notebooks/04_final.ipynb
"""

from __future__ import annotations

import json

from answers_part4 import ANSWERS
from make_notebooks import NOTEBOOKS, SETUP, code, md, notebook


def answer(number: str) -> dict:
    return md(f"### Answer {number}\n\n" + ANSWERS[number].strip("\n"))


def part4() -> dict:
    cells: list[dict] = []
    add = cells.append

    add(md("""
# ECAC — Part 4: class balancing, the final model, interpretation and deployment

Sections **13 to 16** of the brief. Experiment 5 runs on the cell chosen in Section 12.
The final pipeline is then fixed in `outputs/final_config.json`, fitted on the 910
fitting songs and scored **once** on the 409 test songs (`src/score_test.py` writes a
lock file and never scores twice). Section 15 reads that fitted pipeline and fits
nothing. Section 16 refits the same pipeline for the application and checks its
confidence out of fold, on the training songs only.
"""))
    add(code(SETUP + r"""
import json as _json

from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support,
                             roc_auc_score)
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import Pipeline

import data
import experiments
import final_model
import run_balancing
import run_grid
import score_test
from blocks import block_positions
from config import BASELINE_NUMERIC, METADATA_CSV
from evaluation import make_outer_cv

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

chosen = _json.loads((TABLES_OUT / "s12_chosen_cell.json").read_text())
rows = data.fit_songs()
y, g = data.labels(rows), data.groups(rows)
frame = data.representation(chosen["representation"], rows["Audio_Song"])
columns = list(frame.columns)
positions = block_positions(columns, lambda c: c.split("__")[0])
X = frame.to_numpy()
base = run_grid.cell_pipeline(positions, chosen["treatment"], chosen["d"])
print(f"cell chosen in Section 12: {chosen['representation']} | {chosen['treatment']} | d={chosen['d']} "
      f"(macro F1 {chosen['f1_macro_mean']:.3f} ± {chosen['f1_macro_sd']:.3f}); {X.shape[1]} columns, {len(rows)} songs")
"""))

    # ------------------------------------------------------------------ 13
    add(md("""
## 13. Class balancing — Experiment 5

Four conditions on the chosen cell, on the same artist-disjoint outer folds. SMOTE and
random undersampling (RUS) are steps of an imbalanced-learn pipeline: they run on the
training part of each fold only, after the scaling and the reduction, just before kNN.
The ceiling gives the training part of each fold the Q2 and Q4 songs that the
subsampling removed (`merge_original/`, cleaned by the rules of Section 4). A restored
song is added only if its artist is not in that fold's held-out part, and nothing is
added to the held-out part.
"""))
    add(code(r"""
untreated = experiments.run_condition("E5 balancing", "untreated", base, X, y, groups=g)
smote = experiments.run_condition("E5 balancing", "SMOTE", run_balancing.with_sampler(base, SMOTE(random_state=SEED)), X, y, groups=g)
rus = experiments.run_condition("E5 balancing", "random undersampling", run_balancing.with_sampler(
    base, RandomUnderSampler(random_state=SEED)), X, y, groups=g)

restored = run_balancing.restored_rows()
X_extra = run_balancing.restored_matrix(restored, columns)
y_extra, g_extra = restored["Quadrant"].to_numpy(), restored["Artist"].map(cleaning.canonical_artist).to_numpy()
print(f"restored songs: {len(restored)} (Q2 {int((y_extra == 'Q2').sum())}, Q4 {int((y_extra == 'Q4').sum())}); "
      f"left out as byte copies of a dataset song: {restored.attrs['copies_removed']}")
ceiling_run = run_balancing.ceiling_cv(run_grid.cell_pipeline(positions, chosen["treatment"], chosen["d"]), X, y, g,
                                       X_extra, y_extra, g_extra)
ceiling = experiments.log_external("E5 balancing", "ceiling: restored Q2 and Q4 in the training folds", ceiling_run["folds"],
                                   n_songs=len(y), n_features=X.shape[1], seconds=ceiling_run["seconds"],
                                   notes="restored songs added to training parts only")
print("restored songs added to each training part:", ceiling_run["folds"]["restored_added"].tolist())

outcomes = {"untreated": untreated["oof"], "SMOTE": smote["oof"], "random undersampling": rus["oof"],
            "ceiling": ceiling_run["oof"]}
table = []
for name, predicted in outcomes.items():
    recall = run_balancing.per_class_recall(y, predicted)
    record = experiments.read_log().query("experiment == 'E5 balancing'")
    row = record[record["condition"].str.startswith(name.split(":")[0])].iloc[-1]
    table.append({"condition": name, "macro F1": row["f1_macro_mean"], "SD": row["f1_macro_sd"], "accuracy": row["accuracy_mean"],
                  **{f"recall {q}": recall[q] for q in QUADRANTS}, "k per fold": row["k_per_fold"]})
balancing = pd.DataFrame(table)
print(balancing.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
"""))
    add(code(r"""
gap = balancing.set_index("condition")
# The gap to the ceiling, in macro F1 and in the recall of each subsampled class. A proportion of a
# gap is only meaningful when the ceiling is above the untreated cell.
for measure in ["macro F1"] + [f"recall {q}" for q in ("Q2", "Q4")]:
    total = gap.loc["ceiling", measure] - gap.loc["untreated", measure]
    print(f"{measure}: untreated {gap.loc['untreated', measure]:.3f}, ceiling {gap.loc['ceiling', measure]:.3f}, gap {total:+.3f}")
    for remedy in ("SMOTE", "random undersampling"):
        moved = gap.loc[remedy, measure] - gap.loc["untreated", measure]
        share = f"{moved / total:+.0%} of the gap recovered" if total > 0 else "no gap to recover: the ceiling is not above"
        print(f"   {remedy:22s} {gap.loc[remedy, measure]:.3f} ({moved:+.3f}); {share}")
print()

# What the ceiling changes besides the number of songs: the class shares of its training parts
# (the same artist-disjoint outer folds, restored songs added as in run_balancing.ceiling_cv)
splits = list(make_outer_cv("artist", y, g).split(X, y, g))
shares = []
for train, held in splits:
    allowed = np.array([a not in set(g[held]) for a in g_extra])
    fit_labels = pd.Series(np.concatenate([y[train], y_extra[allowed]]))
    shares.append(fit_labels.value_counts(normalize=True).reindex(QUADRANTS))
print("class shares, training parts of the ceiling (mean of the folds):",
      pd.concat(shares, axis=1).mean(axis=1).round(2).to_dict())
print("class shares, held-out songs (every condition):", pd.Series(y).value_counts(normalize=True).reindex(QUADRANTS).round(2).to_dict())
print()
log = experiments.read_log()
for remedy in ("SMOTE", "random undersampling"):
    c = experiments.compare(log, "E5 balancing", remedy, "E5 balancing", "untreated")
    print(f"{remedy} - untreated: {c['difference']:+.3f} [{c['low']:+.3f}, {c['high']:+.3f}], p = {c['p']:.3f}")
c = experiments.compare(log, "E5 balancing", "ceiling: restored Q2 and Q4 in the training folds", "E5 balancing", "untreated")
print(f"ceiling - untreated: {c['difference']:+.3f} [{c['low']:+.3f}, {c['high']:+.3f}], p = {c['p']:.3f}")
"""))
    add(answer("13.1"))

    add(md("### 13.2 Q2 and Q4: equally rare, not the same"))
    add(code(r"""
print("songs per class among the 910:", pd.Series(y).value_counts().reindex(QUADRANTS).to_dict(), "\n")
for name in ("untreated", "ceiling"):
    matrix = pd.DataFrame(confusion_matrix(y, outcomes[name], labels=list(QUADRANTS)), index=[f"true {q}" for q in QUADRANTS],
                          columns=[f"pred {q}" for q in QUADRANTS])
    precision = precision_recall_fscore_support(y, outcomes[name], labels=list(QUADRANTS), zero_division=0)[0]
    print(f"{name} (out-of-fold predictions on the 910 songs)")
    print(matrix.to_string())
    print("precision:", {q: round(float(p), 3) for q, p in zip(QUADRANTS, precision)})
    print()

# Where each class falls in the space the kNN uses. For every held-out song of the five artist-disjoint
# outer folds: the classes of its 15 nearest training songs, in the space fitted on that fold's training
# part (Euclidean, the metric most folds chose above). Fitted and measured on different songs, as the kNN is.
around = np.empty((len(y), 15), dtype=object)
for train, held in splits:
    reducer = run_grid.cell_pipeline(positions, chosen["treatment"], chosen["d"], cache=False)[:-1].fit(X[train], y[train])
    index = NearestNeighbors(n_neighbors=15).fit(reducer.transform(X[train])).kneighbors(
        reducer.transform(X[held]), return_distance=False)
    around[held] = y[train][index]
neighbourhood_share = pd.DataFrame({q: [(around[y == c] == q).mean() for c in QUADRANTS] for q in QUADRANTS},
                                   index=[f"held-out {c}" for c in QUADRANTS])
print("classes of the 15 nearest training songs of each held-out song (each row sums to 1):")
print(neighbourhood_share.to_string(float_format=lambda v: f"{v:.2f}"))
"""))
    add(answer("13.2"))

    add(md("""
### 13.3 SMOTE builds its samples with nearest neighbours too

What SMOTE sees inside the pipeline: the training part of one fold (the first
artist-disjoint outer fold), in the space fitted on that training part, where SMOTE
runs just before kNN. The held-out songs of the fold are projected into the same space.
"""))
    add(code(r"""
train, held = splits[0]
reducer = run_grid.cell_pipeline(positions, chosen["treatment"], chosen["d"], cache=False)[:-1].fit(X[train], y[train])
Z_train, Z_held, y_train, y_held = reducer.transform(X[train]), reducer.transform(X[held]), y[train], y[held]
inside = NearestNeighbors(n_neighbors=16).fit(Z_train).kneighbors(Z_train, return_distance=False)[:, 1:]
to_train = NearestNeighbors(n_neighbors=2).fit(Z_train)
print(f"training songs ({len(train)}): share of their 15 nearest training songs in the same class "
      f"{(y_train[inside] == y_train[:, None]).mean():.3f}")
print(f"median distance to the nearest training song: from a training song {np.median(to_train.kneighbors(Z_train)[0][:, 1]):.3f}, "
      f"from a held-out song {np.median(to_train.kneighbors(Z_held)[0][:, 0]):.3f}")

Z_res, y_res = SMOTE(random_state=SEED).fit_resample(Z_train, y_train)
synthetic, y_syn = Z_res[len(Z_train):], y_res[len(Z_train):]
nearest_real = NearestNeighbors(n_neighbors=1).fit(Z_train).kneighbors(synthetic, return_distance=False)[:, 0]
print(f"\nsynthetic songs: {len(synthetic)} {pd.Series(y_syn).value_counts().to_dict()}; "
      f"nearest real song of another class: {(y_train[nearest_real] != y_syn).mean():.1%}")

# A 1-NN on the training part, without and with the synthetic songs
plain = KNeighborsClassifier(n_neighbors=1).fit(Z_train, y_train)
augmented = KNeighborsClassifier(n_neighbors=1).fit(Z_res, y_res)
from_synthetic = augmented.kneighbors(Z_held, return_distance=False)[:, 0] >= len(Z_train)
before, after = plain.predict(Z_held), augmented.predict(Z_held)
print(f"held-out songs ({len(held)}) whose nearest point is now a synthetic song: {from_synthetic.mean():.1%} "
      f"{ {q: round(float(from_synthetic[y_held == q].mean()), 2) for q in QUADRANTS} }")
print(f"1-NN predictions that change: {(before != after).mean():.1%}; accuracy {(before == y_held).mean():.3f} "
      f"without, {(after == y_held).mean():.3f} with the synthetic songs")

fig, ax = plt.subplots(figsize=(7.5, 5.5))
for q in QUADRANTS:
    ax.scatter(Z_train[y_train == q, 0], Z_train[y_train == q, 1], s=6, color=COLOURS[q], alpha=0.6, label=f"{q} training")
for q in sorted(set(y_syn)):
    ax.scatter(synthetic[y_syn == q, 0], synthetic[y_syn == q, 1], s=16, marker="x", linewidths=0.8, color=COLOURS[q],
               label=f"{q} synthetic")
for q in QUADRANTS:
    ax.scatter(Z_held[y_held == q, 0], Z_held[y_held == q, 1], s=20, facecolors="none", edgecolors=COLOURS[q],
               linewidths=0.7, label=f"{q} held-out")
# The window is drawn around the training and synthetic songs: a few held-out songs are projected
# hundreds of units away, and with them in view every cluster shrinks to a dot.
drawn = np.vstack([Z_train[:, :2], synthetic[:, :2]])
margin = 0.25 * (drawn.max(axis=0) - drawn.min(axis=0))
low, high = drawn.min(axis=0) - margin, drawn.max(axis=0) + margin
outside = ((Z_held[:, :2] < low) | (Z_held[:, :2] > high)).any(axis=1)
print(f"held-out songs outside the window of the figure: {int(outside.sum())} of {len(held)}")
ax.set_xlim(low[0], high[0]); ax.set_ylim(low[1], high[1])
ax.text(0.99, 0.01, f"{int(outside.sum())} held-out songs lie outside this window", transform=ax.transAxes,
        ha="right", va="bottom", fontsize=7)
ax.set_xlabel(f"{chosen['treatment']} direction 1"); ax.set_ylabel(f"{chosen['treatment']} direction 2")
ax.set_title("One training fold in its own space: real, synthetic (SMOTE) and held-out songs")
ax.legend(fontsize=7, ncol=3)
save(fig, "s13_smote_synthetic.png")
"""))
    add(answer("13.3"))

    add(md("""
### 13.4 Resampling in the wrong place inflates the result

SMOTE applied once to all 910 songs before the cross-validation, against SMOTE inside
each training fold. Both use stratified folds (a synthetic song has no artist), the
same imputed matrix and the same cell.
"""))
    add(code(r"""
X_demo = SimpleImputer(strategy="median").fit_transform(X)       # one matrix for both conditions, so only the
# placement of the sampler differs; the imputer is shared on purpose, not fitted inside a fold.
X_leak, y_leak = SMOTE(random_state=SEED).fit_resample(X_demo, y)
right = experiments.run_condition("E5 balancing, placement", "SMOTE inside the training folds",
                                  run_balancing.with_sampler(base, SMOTE(random_state=SEED)), X_demo, y, scheme="stratified")
wrong = experiments.run_condition("E5 balancing, placement", "SMOTE before the split",
                                  base, X_leak, y_leak, scheme="stratified")
print(f"SMOTE inside the folds : macro F1 {right['f1_macro_mean']:.3f} ± {right['f1_macro_sd']:.3f}  ({len(y)} songs)")
print(f"SMOTE before the split : macro F1 {wrong['f1_macro_mean']:.3f} ± {wrong['f1_macro_sd']:.3f}  ({len(y_leak)} songs, "
      f"{len(y_leak) - len(y)} synthetic)")
print(f"inflation: {wrong['f1_macro_mean'] - right['f1_macro_mean']:+.3f}")
"""))
    add(answer("13.4"))

    # ------------------------------------------------------------------ 14
    add(md("""
## 14. The final model and the test

### 14.1 The five experiments in one table

Read from `experiments_log.csv`. Each difference is paired on the same outer folds,
with the interval of the corrected resampled t-test (Nadeau and Bengio; Lecture 13).
A decision is kept when its interval excludes zero in its favour, or when the
validation protocol, leakage or deployment requires it (D017).
"""))
    add(code(r"""
log = experiments.read_log()
grid = log[log["experiment"] == run_grid.EXPERIMENT].copy()
parts = grid["condition"].str.split(r" \| ", expand=True)
grid["representation"], grid["treatment"], grid["d"] = parts[0], parts[1], parts[2].str[2:].astype(int)
best_cell = grid.sort_values("f1_macro_mean", ascending=False).iloc[0]

def row(experiment, ea, ca, eb, cb, kept, scheme="artist"):
    c = experiments.compare(log, ea, ca, eb, cb, scheme=scheme)
    record_a = log[(log["experiment"] == ea) & (log["condition"] == ca) & (log["scheme"] == scheme)].iloc[-1]
    return {"experiment": experiment, "condition A": ca, "condition B": cb, "score A": c["score_A"], "score B": c["score_B"],
            "difference": c["difference"], "interval": f"[{c['low']:+.3f}, {c['high']:+.3f}]",
            "hyperparameters (A)": f"k {record_a['k_per_fold']}, {record_a['metric_mode']}, {record_a['weights_mode']}", "kept": kept}

# Experiment 1 compares two protocols on the same songs; its folds differ, so the interval is not paired.
e1 = log[log["experiment"] == "E1 validation"].set_index("condition")
summary = [{"experiment": "E1 validation", "condition A": "artist-disjoint 5-fold", "condition B": "stratified 5-fold",
            "score A": e1.loc["artist-disjoint 5-fold", "f1_macro_mean"], "score B": e1.loc["stratified 5-fold", "f1_macro_mean"],
            "difference": e1.loc["artist-disjoint 5-fold", "f1_macro_mean"] - e1.loc["stratified 5-fold", "f1_macro_mean"],
            "interval": "different folds", "hyperparameters (A)": f"k {e1.loc['artist-disjoint 5-fold', 'k_per_fold']}",
            "kept": "A: the question the application faces (8.4)"}]
summary.append(row("E2 preprocessing", "E2 preprocessing", "scaled", "E2 preprocessing", "raw",
                   "A: needed for correctness and deployment (9.5)"))
# Experiment 3: the best row against the next, at the treatment and dimension of the best cell
same = grid[(grid["treatment"] == best_cell["treatment"]) & (grid["d"] == best_cell["d"])].sort_values("f1_macro_mean", ascending=False)
summary.append(row("E3 rows", run_grid.EXPERIMENT, same.iloc[0]["condition"], run_grid.EXPERIMENT, same.iloc[1]["condition"],
                   f"A ({same.iloc[0]['representation']})"))
# Experiment 4: the best column against the next, for the representation and dimension of the best cell
across = grid[(grid["representation"] == best_cell["representation"]) & (grid["d"] == best_cell["d"])].sort_values("f1_macro_mean", ascending=False)
if len(across) > 1:
    summary.append(row("E4 columns", run_grid.EXPERIMENT, across.iloc[0]["condition"], run_grid.EXPERIMENT, across.iloc[1]["condition"],
                       f"A ({across.iloc[0]['treatment']})"))
lda_vs_pca = grid[(grid["representation"] == best_cell["representation"]) & (grid["d"] == 3)].set_index("treatment")
summary.append(row("E4 columns (d = 3)", run_grid.EXPERIMENT, lda_vs_pca.loc["LDA", "condition"], run_grid.EXPERIMENT,
                   lda_vs_pca.loc["PCA", "condition"], "see 12.2"))
e5 = log[log["experiment"] == "E5 balancing"].set_index("condition")
best_remedy = max(("SMOTE", "random undersampling"), key=lambda r: e5.loc[r, "f1_macro_mean"])
c = experiments.compare(log, "E5 balancing", best_remedy, "E5 balancing", "untreated")
keep_remedy = c["low"] > 0
summary.append(row("E5 balancing", "E5 balancing", best_remedy, "E5 balancing", "untreated",
                   "A" if keep_remedy else "B: the interval includes zero"))
summary.append(row("E5 balancing (reference)", "E5 balancing", "ceiling: restored Q2 and Q4 in the training folds",
                   "E5 balancing", "untreated", "reference only: not available at deployment"))
table_141 = pd.DataFrame(summary)
table_141.to_csv(TABLES_OUT / "s14_table_14_1.csv", index=False)
with pd.option_context("display.max_colwidth", 60):
    print(table_141.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
"""))
    add(code(r"""
# Each point is the logged run its row of the table was read from: the same experiment, condition and
# scheme (a condition name such as "stratified 5-fold" is also used by other runs of the log).
logged = {"E1 validation": (("E1 validation", "artist"), ("E1 validation", "stratified")),
          "E2 preprocessing": (("E2 preprocessing", "artist"),) * 2,
          "E3 rows": ((run_grid.EXPERIMENT, "artist"),) * 2,
          "E4 columns": ((run_grid.EXPERIMENT, "artist"),) * 2,
          "E4 columns (d = 3)": ((run_grid.EXPERIMENT, "artist"),) * 2,
          "E5 balancing": (("E5 balancing", "artist"),) * 2,
          "E5 balancing (reference)": (("E5 balancing", "artist"),) * 2}
fig, ax = plt.subplots(figsize=(8, 4.2))
for i, item in table_141.iterrows():
    for (label, offset, colour), (experiment, scheme) in zip((("A", -0.12, "#2471a3"), ("B", 0.12, "#888")),
                                                             logged[item["experiment"]]):
        record = log[(log["experiment"] == experiment) & (log["condition"] == item[f"condition {label}"])
                     & (log["scheme"] == scheme)].iloc[-1]
        assert record["f1_macro_mean"] == item[f"score {label}"], (item["experiment"], label)
        ax.errorbar(record["f1_macro_mean"], i + offset, xerr=record["f1_macro_sd"], fmt="o", color=colour, capsize=2,
                    label=f"condition {label}" if i == 0 else None)
ax.set_yticks(range(len(table_141)), table_141["experiment"])
ax.invert_yaxis()
ax.axvline(0.143, color="black", linestyle=":", linewidth=1, label="always Q1")
ax.set_xlabel("macro F1, mean ± SD over the outer folds")
ax.legend(fontsize=7, loc="upper center")
ax.set_title("The five experiments: condition A against condition B")
save(fig, "s14_five_experiments.png")
"""))
    add(answer("14.1"))

    add(md("""
### 14.2 The final pipeline, scored once

The configuration is written from the decisions above, before the test partition is
touched. `score_test.score_once` chooses kNN's hyperparameters by artist-disjoint
5-fold cross-validation on the 910 fitting songs, refits on all of them, predicts the
409 test songs and writes `outputs/TEST_SCORED.lock`. Run again, it reads the stored
predictions and does not score a second time.
"""))
    add(code(r"""
config = {"representation": chosen["representation"], "treatment": chosen["treatment"], "d": int(chosen["d"]),
          "sampler": best_remedy if keep_remedy else "none",
          "decided_from": "s12_chosen_cell.json (D016) and the E5 rule (D017)", "protocol": "artist-disjoint 5-fold"}
if score_test.LOCK.is_file():
    stored = _json.loads(final_model.CONFIG.read_text())
    assert {k: stored[k] for k in ("representation", "treatment", "d", "sampler")} == \
           {k: config[k] for k in ("representation", "treatment", "d", "sampler")}, "the decisions changed after the test was scored"
else:
    final_model.CONFIG.write_text(_json.dumps(config, indent=1), encoding="utf-8")
print(_json.dumps(config, indent=1))

predictions = score_test.score_once()
lock = _json.loads(score_test.LOCK.read_text())
print(f"\ntest scored at {lock['scored_at']} with hyperparameters {lock['hyperparameters']}")
bundle = final_model.load_model()
print(f"cross-validated macro F1 of the chosen hyperparameters on the 910 songs: {bundle['cv_f1_macro']:.3f}")
"""))
    add(answer("14.2"))

    add(md("### 14.3 The test score with an interval"))
    add(code(r"""
truth_test, predicted_test = predictions["Quadrant"].to_numpy(), predictions["predicted"].to_numpy()
macro = f1_score(truth_test, predicted_test, average="macro", labels=list(QUADRANTS), zero_division=0)
accuracy = accuracy_score(truth_test, predicted_test)

rng = np.random.default_rng(SEED)
boot = []
for _ in range(2000):
    index = rng.integers(0, len(truth_test), len(truth_test))
    boot.append(f1_score(truth_test[index], predicted_test[index], average="macro",
                         labels=list(QUADRANTS), zero_division=0))
low, high = np.percentile(boot, [2.5, 97.5])

def wilson(successes, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half

acc_low, acc_high = wilson(int((truth_test == predicted_test).sum()), len(truth_test))
print(f"test songs: {len(truth_test)}")
print(f"macro F1 {macro:.3f}, 95% bootstrap interval [{low:.3f}, {high:.3f}] (2000 resamples of the test songs)")
print(f"accuracy {accuracy:.3f}, 95% Wilson interval [{acc_low:.3f}, {acc_high:.3f}]")
"""))
    add(answer("14.3"))

    add(md("### 14.4 Test against the best validation score"))
    add(code(r"""
validation = chosen["f1_macro_mean"]
n_conditions = int((log["experiment"] == run_grid.EXPERIMENT).sum())
print(f"validation (nested, artist-disjoint) of the chosen cell: {validation:.3f} ± {chosen['f1_macro_sd']:.3f}; "
      f"test {macro:.3f}; difference test - validation {macro - validation:+.3f}")
print(f"conditions compared in the grid alone: {n_conditions}; best grid cell {best_cell['f1_macro_mean']:.3f}")

# 1. The artists shared between the test songs and the fitting songs
train_artists = set(g)
shared = predictions["artist_key"].isin(train_artists).to_numpy()
for name, mask in (("artist also in training", shared), ("artist new", ~shared)):
    boot_part = [f1_score(truth_test[mask][i], predicted_test[mask][i], average="macro",
                          labels=list(QUADRANTS), zero_division=0)
                 for i in (rng.integers(0, mask.sum(), mask.sum()) for _ in range(1000))]
    print(f"{name:24s} {int(mask.sum()):3d} songs: macro F1 {f1_score(truth_test[mask], predicted_test[mask], average='macro', labels=list(QUADRANTS), zero_division=0):.3f} "
          f"[{np.percentile(boot_part, 2.5):.3f}, {np.percentile(boot_part, 97.5):.3f}], accuracy {accuracy_score(truth_test[mask], predicted_test[mask]):.3f}")

# 2. The same cell scored with stratified folds, which let an artist sit on both sides as the test does
stratified_run = experiments.run_condition("E1 validation (final cell)", "stratified 5-fold",
                                           run_grid.cell_pipeline(positions, chosen["treatment"], chosen["d"]), X, y, scheme="stratified")
print(f"\nthe chosen cell with stratified folds: {stratified_run['f1_macro_mean']:.3f} ± {stratified_run['f1_macro_sd']:.3f} "
      f"(artist-disjoint {validation:.3f})")
# 3. The width of the test interval
print(f"width of the test interval: {high - low:.3f}")
"""))
    add(answer("14.4"))

    add(md("### 14.5 Per class, and the confusion matrix"))
    add(code(r"""
p, r, f, support = precision_recall_fscore_support(truth_test, predicted_test, labels=list(QUADRANTS))
per_class = pd.DataFrame({"precision": p, "recall": r, "F1": f, "support": support}, index=QUADRANTS)
print(per_class.to_string(float_format=lambda v: f"{v:.3f}"))
matrix = confusion_matrix(truth_test, predicted_test, labels=list(QUADRANTS))
print()
print(pd.DataFrame(matrix, index=[f"true {q}" for q in QUADRANTS], columns=[f"pred {q}" for q in QUADRANTS]).to_string())
off = pd.Series({f"{a}->{b}": matrix[i, j] + matrix[j, i] for i, a in enumerate(QUADRANTS) for j, b in enumerate(QUADRANTS) if i < j})
print("\nconfusions between each pair of classes (both directions):", off.sort_values(ascending=False).to_dict())

fig, axes_ = plt.subplots(1, 2, figsize=(10, 4))
for ax, values, title, fmt in ((axes_[0], matrix, "counts", "d"), (axes_[1], matrix / matrix.sum(axis=1, keepdims=True), "share of each true class", ".2f")):
    ax.imshow(values, cmap="Blues")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, format(values[i, j], fmt), ha="center", va="center", color="black")
    ax.set_xticks(range(4), [f"pred {q}" for q in QUADRANTS]); ax.set_yticks(range(4), [f"true {q}" for q in QUADRANTS])
    ax.set_title(f"Test confusion matrix, {title}")
save(fig, "s14_confusion.png")
"""))
    add(answer("14.5"))

    add(md("### 14.6 Against the majority class, the baseline of 7, and the published results"))
    add(code(r"""
majority_prediction = np.full(len(truth_test), pd.Series(y).value_counts().idxmax())
print(f"always {majority_prediction[0]} on the test songs: macro F1 {f1_score(truth_test, majority_prediction, average='macro', labels=list(QUADRANTS), zero_division=0):.3f}, "
      f"accuracy {accuracy_score(truth_test, majority_prediction):.3f}")

# The baseline of Section 7, fitted on the same 914 songs as there and scored on the test songs for reference only;
# it changes no decision, since the final pipeline was fixed before.
raw = pd.read_csv(METADATA_CSV).drop_duplicates()
test_ids = set(predictions["Audio_Song"])
raw_train, raw_test = raw[~raw["Audio_Song"].isin(test_ids)], raw.set_index("Audio_Song").loc[predictions["Audio_Song"]].reset_index()
e0 = log[(log["experiment"] == "E1 validation") & (log["condition"] == "artist-disjoint 5-fold")].iloc[-1]
baseline = Pipeline([("imputer", SimpleImputer(strategy="median")),
                     ("knn", KNeighborsClassifier(n_neighbors=int(e0["k_mode"]), metric=e0["metric_mode"], weights=e0["weights_mode"]))])
baseline.fit(raw_train[BASELINE_NUMERIC], raw_train["Quadrant"])
baseline_prediction = baseline.predict(raw_test[BASELINE_NUMERIC])
print(f"baseline of 7 (k = {int(e0['k_mode'])}): macro F1 {f1_score(truth_test, baseline_prediction, average='macro', labels=list(QUADRANTS), zero_division=0):.3f}, "
      f"accuracy {accuracy_score(truth_test, baseline_prediction):.3f}")
print(f"final pipeline: macro F1 {macro:.3f} [{low:.3f}, {high:.3f}], accuracy {accuracy:.3f}")
both_right = (predicted_test == truth_test) & (baseline_prediction == truth_test)
n01 = int(((predicted_test == truth_test) & (baseline_prediction != truth_test)).sum())
n10 = int(((predicted_test != truth_test) & (baseline_prediction == truth_test)).sum())
chi2 = (abs(n01 - n10) - 1) ** 2 / (n01 + n10) if n01 + n10 else 0.0
print(f"McNemar, final against baseline on the same test songs: final right and baseline wrong {n01}, the opposite {n10}; chi2 = {chi2:.1f}")
print("published reference for MERGE Bimodal Complete (quadrants, 70-15-15 partition, neural network on audio + lyrics): F1 0.8174.")
print("It is a reference, not a target. The target is the same, the quadrant; the data are not (damaged tables, Q2 and Q4")
print("subsampled), nor the partition (this test holds 31 % of the songs, not 15 %), nor the classifier (kNN, not a network).")
"""))
    add(answer("14.6"))

    add(md("### 14.7 The smallest class has 41 test songs"))
    add(code(r"""
rows_ = []
for q in QUADRANTS:
    mask = truth_test == q
    hits = int((predicted_test[mask] == q).sum())
    lo, hi = wilson(hits, int(mask.sum()))
    rows_.append({"class": q, "test songs": int(mask.sum()), "recalled": hits, "recall": hits / mask.sum(),
                  "95% Wilson interval": f"[{lo:.3f}, {hi:.3f}]", "width": hi - lo,
                  "predicted as the class": int((predicted_test == q).sum())})
print("test partition")
print(pd.DataFrame(rows_).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

# The same intervals for the validation: out-of-fold recall of the chosen cell, untreated (Experiment 5)
rows_ = []
for q in QUADRANTS:
    mask = y == q
    hits = int((outcomes["untreated"][mask] == q).sum())
    lo, hi = wilson(hits, int(mask.sum()))
    rows_.append({"class": q, "fitting songs": int(mask.sum()), "recalled": hits, "recall": hits / mask.sum(),
                  "95% Wilson interval": f"[{lo:.3f}, {hi:.3f}]"})
print("\nvalidation (out of fold, 910 songs)")
print(pd.DataFrame(rows_).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
"""))
    add(answer("14.7"))

    add(md("### Score against k: the baseline and the final pipeline on the same axes"))
    add(code(r"""
final_metric = lock["hyperparameters"]["kneighborsclassifier__metric"]
final_weights = lock["hyperparameters"]["kneighborsclassifier__weights"]
final_curve = experiments.score_by_k(final_model.build_pipeline(config, columns), X, y, g, scheme="artist",
                                     metric=final_metric, weights=final_weights)
baseline_curve = pd.read_csv(TABLES_OUT / "score_by_k_baseline.csv")
fig, ax = plt.subplots(figsize=(7, 4))
for curve, label, colour in ((baseline_curve, "baseline of 7", "#888"), (final_curve, "final pipeline", "#2471a3")):
    ax.errorbar(curve["k"], curve["f1_macro_mean"], yerr=curve["f1_macro_sd"], marker="o", capsize=2, color=colour, label=label)
ax.axvline(lock["hyperparameters"]["kneighborsclassifier__n_neighbors"], color="#2471a3", linestyle=":", label="k chosen for the final fit")
ax.axhline(0.143, color="black", linestyle="--", linewidth=1, label="always Q1")
ax.set_xlabel("k"); ax.set_ylabel("macro F1, artist-disjoint outer folds (910 / 914 songs)")
ax.legend(fontsize=8)
save(fig, "s14_score_by_k.png")
print(final_curve.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
"""))

    # ------------------------------------------------------------------ 15
    add(md("""
## 15. Interpretation

### 15.1 Which features does the model use?

Permutation importance on the 409 test songs, with the fitted pipeline: the columns of a
block are shuffled together (an embedding's dimensions mean nothing one by one, and
correlated columns must move together; Lecture 13, rule 4), 30 times, and the drop in
macro F1 is the reliance of this model on that block.
"""))
    add(code(r"""
test_rows = data.test_songs().set_index("Audio_Song").loc[predictions["Audio_Song"]].reset_index()
X_test = final_model.columns_for(config, test_rows["Audio_Song"])[bundle["columns"]].to_numpy()
pipeline = bundle["pipeline"]
reference = f1_score(truth_test, pipeline.predict(X_test), average="macro")
assert np.isclose(reference, macro), "the stored pipeline does not reproduce the stored predictions"

def group_importance(groups_of_columns, repeats=30):
    rng = np.random.default_rng(SEED)
    out = []
    for name, cols in groups_of_columns.items():
        drops = []
        for _ in range(repeats):
            shuffled = X_test.copy()
            order = rng.permutation(len(shuffled))
            shuffled[:, cols] = X_test[order][:, cols]
            drops.append(reference - f1_score(truth_test, pipeline.predict(shuffled), average="macro"))
        out.append({"group": name, "columns": len(cols), "importance": np.mean(drops), "SD": np.std(drops)})
    return pd.DataFrame(out).sort_values("importance", ascending=False)

by_block = {}
for position, column in enumerate(bundle["columns"]):
    by_block.setdefault(column.split("__")[0], []).append(position)
block_importance = group_importance(by_block)
print(block_importance.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

fig, ax = plt.subplots(figsize=(6, 3))
ax.barh(block_importance["group"], block_importance["importance"], xerr=block_importance["SD"], color="#555", capsize=2)
ax.axvline(0, color="black", linewidth=0.8)
ax.invert_yaxis(); ax.set_xlabel("drop in test macro F1 when the block is shuffled")
save(fig, "s15_block_importance.png")
"""))
    add(code(r"""
# Direction: does the model's predicted arousal (P(Q1) + P(Q2)) and valence (P(Q1) + P(Q4)) follow a named feature?
probabilities = pipeline.predict_proba(X_test)
classes = list(pipeline.classes_)
predicted_arousal = probabilities[:, classes.index("Q1")] + probabilities[:, classes.index("Q2")]
predicted_valence = probabilities[:, classes.index("Q1")] + probabilities[:, classes.index("Q4")]
named = data.representation("engineered", test_rows["Audio_Song"])
from scipy.stats import spearmanr

direction = []
for column in named.columns:
    values = named[column].to_numpy()
    ok = ~np.isnan(values)
    if ok.sum() > 30 and np.nanstd(values) > 0:
        direction.append({"feature": column.replace("__", ": "),
                          "with predicted arousal": spearmanr(values[ok], predicted_arousal[ok])[0],
                          "with predicted valence": spearmanr(values[ok], predicted_valence[ok])[0]})
direction = pd.DataFrame(direction)
direction["strongest"] = direction[["with predicted arousal", "with predicted valence"]].abs().max(axis=1)
top = direction.sort_values("strongest", ascending=False).head(12)
print(top.drop(columns="strongest").to_string(index=False, float_format=lambda v: f"{v:+.2f}"))
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.barh(top["feature"], top["with predicted arousal"], height=0.4, align="edge", color="#c0392b", label="arousal")
ax.barh(top["feature"], top["with predicted valence"], height=-0.4, align="edge", color="#239b56", label="valence")
ax.axvline(0, color="black", linewidth=0.8); ax.invert_yaxis(); ax.legend()
ax.set_xlabel("Spearman correlation with the model's predicted axis (test songs)")
save(fig, "s15_direction.png")
"""))
    add(answer("15.1"))

    add(md("### 15.2 Two songs right and two wrong, through their nearest neighbours"))
    add(code(r"""
transform = Pipeline([(name, step) for name, step in pipeline.steps if name != "sampler"][:-1])
knn = pipeline[-1]
Z_test = transform.transform(X_test)
distances, indices = knn.kneighbors(Z_test)
# Which fitting song each stored kNN point is: the identity without resampling, the kept songs after
# undersampling, and -1 for a synthetic song made by SMOTE (stored after the 910 real ones).
sampler = dict(pipeline.steps).get("sampler")
if knn.n_samples_fit_ == len(rows):
    origin = np.arange(len(rows))
elif sampler is not None and hasattr(sampler, "sample_indices_"):
    origin = np.asarray(sampler.sample_indices_)
else:
    origin = np.r_[np.arange(len(rows)), np.full(knn.n_samples_fit_ - len(rows), -1)]
print(f"points stored by the kNN: {knn.n_samples_fit_}")
right_ids = np.flatnonzero(predicted_test == truth_test)
wrong_ids = np.flatnonzero(predicted_test != truth_test)
picked = list(rng.choice(right_ids, 2, replace=False)) + list(rng.choice(wrong_ids, 2, replace=False))
for i in picked:
    song = test_rows.iloc[i]
    status = "right" if predicted_test[i] == truth_test[i] else "wrong"
    print(f"\n{status}: {song['Artist']} - {song['Title']}  (true {truth_test[i]}, predicted {predicted_test[i]}, "
          f"probabilities { {q: round(float(p), 2) for q, p in zip(classes, probabilities[i])} })")
    table = []
    for index, distance in zip(indices[i], distances[i]):
        source = origin[index]
        if source < 0:
            table.append({"Artist": "(synthetic, SMOTE)", "Title": "", "Quadrant": knn.classes_[knn._y[index]],
                          "distance": distance, "same artist": False})
        else:
            neighbour = rows.iloc[source]
            table.append({"Artist": neighbour["Artist"], "Title": neighbour["Title"][:40], "Quadrant": neighbour["Quadrant"],
                          "distance": distance, "same artist": cleaning.canonical_artist(neighbour["Artist"]) == cleaning.canonical_artist(song["Artist"])})
    print(pd.DataFrame(table).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
"""))
    add(answer("15.2"))

    add(md("### 15.3 Does the model agree with Section 3?"))
    add(code(r"""
leaking = {"Moods", "MoodsAll", "MoodsAllWeights", "num_MoodsAll", "Genres", "Themes", "Styles", "Relevance", "Arousal", "Valence"}
used = {c.split("__")[1] for c in bundle["columns"]}
print("columns of the model named after a leaking column of 2.3:", sorted(used & {c.lower() for c in leaking} | (used & leaking)))
print("metadata columns in the model:", sorted(c.split("__")[1] for c in bundle["columns"] if c.startswith("e_metadata")))

# The group leak of 3.3: how often is the nearest training neighbour of a test song by the same artist?
artist_of_point = np.array([cleaning.canonical_artist(rows.iloc[o]["Artist"]) if o >= 0 else "(synthetic)" for o in origin])
nearest_artist = artist_of_point[indices[:, 0]]
same = nearest_artist == predictions["artist_key"].to_numpy()
print(f"\ntest songs whose nearest training neighbour is by the same artist: {int(same.sum())} of {len(same)} "
      f"({same.mean():.1%}); among the {int(shared.sum())} with a shared artist: {same[shared].mean():.1%}")
for name, mask in (("nearest neighbour same artist", same), ("nearest neighbour another artist", ~same)):
    print(f"   {name:34s} accuracy {accuracy_score(truth_test[mask], predicted_test[mask]):.3f} on {int(mask.sum())} songs")
"""))
    add(answer("15.3"))

    # ------------------------------------------------------------------ 16
    add(md("""
## 16. Deployment

The base application (`base_app/`) with the final pipeline integrated: `student_pipeline.py`
computes the features with the project's code in `src/` and loads the fitted pipeline
from `base_app/model.joblib`. To run the page:

```
cd base_app
python student_pipeline.py        # fits and writes model.joblib (under a minute with features/ present)
streamlit run app.py
```
"""))
    add(code(r"""
import importlib
import time

sys.path.insert(0, str(ROOT / "base_app"))
import student_pipeline
importlib.reload(student_pipeline)

import joblib

started = time.perf_counter()
model_path = student_pipeline.train()
fit_seconds = time.perf_counter() - started
app_bundle = joblib.load(model_path)
print(f"app model fitted and written to {model_path.relative_to(ROOT)} in {fit_seconds:.1f} s "
      f"(a timing: it moves from run to run); hyperparameters {app_bundle['hyperparameters']}")
same_model = (app_bundle["columns"] == bundle["columns"]) and np.array_equal(
    app_bundle["pipeline"].predict(X_test), pipeline.predict(X_test))
print("the app's fit gives the same predictions as the scored pipeline on all 409 test songs:", same_model)

# What is stored with the pipeline (Lecture 13, slide 26): versions, training data, input schema, decision, evaluation.
card = app_bundle["card"]
versions, fitted_on, schema, decision, record = (card[key] for key in ("versions", "training_data", "input_schema", "decision", "evaluation"))
print(f"\nstored under 'card': {', '.join(card)}")
print("libraries:", ", ".join(f"{name} {version}" for name, version in versions["libraries"].items() if version))
print(f"code: sha256 {versions['code_sha256'][:16]}… of {len(versions['code_files'])} files")
print(f"training data: {fitted_on['songs']} songs {fitted_on['quadrants']}; sha256 of the song ids "
      f"{fitted_on['song_ids_sha256'][:16]}…, of the fitted matrix {fitted_on['matrix_sha256'][:16]}…")
block_of = np.array([column.split("__")[0] for column in app_bundle["columns"]])
print(f"input: {schema['columns']} columns ({schema['dtype']}), each with its training range:")
for name, count in schema["blocks"].items():
    print(f"  {name}: {count} columns, values from {schema['column_min'][block_of == name].min():.3g} "
          f"to {schema['column_max'][block_of == name].max():.3g}")
print(f"decision: {decision['rule']}")
print(f"threshold: {decision['threshold']}, because {decision['why no threshold']}")
print(f"evaluation: validation {record['validation']['f1_macro_mean']:.3f} ± {record['validation']['f1_macro_sd']:.3f}; "
      f"test macro F1 {record['test']['f1_macro']:.3f}, accuracy {record['test']['accuracy']:.3f} "
      f"({record['test']['songs']} songs, scored once at {record['test']['scored_at']})")
"""))
    add(md("""
**The confidence.** The final kNN votes with one neighbour, so its probabilities are 0 or
1 for every song and cannot serve as a confidence. The application returns them, as the
page expects, and reports as the confidence the share of the 15 nearest training songs
that carry the predicted quadrant (`final_model.confidence`, which reads the fitted kNN
and fits nothing). Before trusting it, it is checked out of fold on the 910 songs, with
the final hyperparameters and the artist-disjoint folds of 13.2. The test songs are only
described: nothing here changes the model.
"""))
    add(code(r"""
oof_predicted, oof_confidence = np.empty(len(y), dtype=object), np.empty(len(y))
for train, held in splits:
    fold_pipeline = final_model.build_pipeline(config, columns).set_params(**lock["hyperparameters"]).fit(X[train], y[train])
    oof_predicted[held] = fold_pipeline.predict(X[held])
    oof_confidence[held] = final_model.confidence(fold_pipeline, X[held], oof_predicted[held])
test_confidence = final_model.confidence(pipeline, X_test, predicted_test)

def band(values):
    return np.select([values < 0.5, values < 0.8, values < 1], ["below 0.5", "0.5 to 0.8", "0.8 to 1"], "1: all 15 agree")

reliability = []
for name, values, truth, predicted in (("910 songs, out of fold", oof_confidence, y, oof_predicted),
                                        ("409 test songs", test_confidence, truth_test, predicted_test)):
    right = truth == predicted
    for level in ("below 0.5", "0.5 to 0.8", "0.8 to 1", "1: all 15 agree"):
        mask = band(values) == level
        reliability.append({"songs": name, "confidence": level, "count": int(mask.sum()), "share": mask.mean(),
                            "accuracy": right[mask].mean() if mask.any() else np.nan})
    print(f"{name}: accuracy {right.mean():.3f}; AUC of the confidence for telling right from wrong {roc_auc_score(right, values):.3f}")
print()
print(pd.DataFrame(reliability).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
"""))
    add(answer("16.1-16.2"))

    add(md("""
### 16.3 Ten test songs through the application

Each song goes through `student_pipeline.predict` from its raw files and its raw
metadata row, exactly as the page sends them: the features are recomputed from the mp3,
the lyric and the cover, and nothing is read from the precomputed matrices. The
prediction is compared with the notebook's, and the feature values with the row of the
matrix (a training/serving skew would show in the values before the score; Lecture 13).
"""))
    add(code(r"""
raw_rows = pd.read_csv(METADATA_CSV, dtype=str, keep_default_na=False).drop_duplicates().set_index("Audio_Song")
ten = predictions.sample(10, random_state=SEED)
checks, worst = [], None
for _, item in ten.iterrows():
    song_id = item["Audio_Song"]
    record = {k: v for k, v in raw_rows.loc[song_id].to_dict().items() if k != "Quadrant" and v != ""}
    lyric_id = raw_rows.loc[song_id, "Lyric_Song"]
    paths = (student_pipeline._find_media(student_pipeline.AUDIO_DIR, song_id, ".mp3"),
             student_pipeline._find_media(student_pipeline.LYRICS_DIR, lyric_id, ".txt"),
             student_pipeline._find_media(student_pipeline.COVERS_DIR, song_id, ".jpg"))
    app = student_pipeline.predict(record, *paths)
    served = student_pipeline.song_features.song_row(record, *paths, blocks={c.split("__")[0] for c in bundle["columns"]})
    stored = final_model.columns_for(config, [song_id])[bundle["columns"]].iloc[0]
    values = np.array([served[c] for c in bundle["columns"]], dtype=float)
    both_nan = np.isnan(values) & np.isnan(stored.to_numpy())
    gaps = np.where(both_nan, 0.0, np.abs(values - stored.to_numpy()))
    feature_gap = np.nanmax(gaps)
    if worst is None or feature_gap > worst[0]:
        at = int(np.nanargmax(gaps))
        worst = (feature_gap, song_id, bundle["columns"][at], stored.iloc[at], values[at])
    notebook_p = item[[f"p_{q}" for q in QUADRANTS]].to_numpy(dtype=float)
    app_p = np.array([app["probabilities"][q] for q in QUADRANTS])
    checks.append({"song": song_id, "cover": paths[2] is not None, "true": item["Quadrant"], "notebook": item["predicted"],
                   "application": app["quadrant"], "confidence": app["confidence"],
                   "max |probability difference|": float(np.max(np.abs(notebook_p - app_p))),
                   "max |feature difference|": float(feature_gap)})
checks = pd.DataFrame(checks)
checks.to_csv(TABLES_OUT / "s16_ten_songs.csv", index=False)
print(checks.to_string(index=False, float_format=lambda v: f"{v:.2e}" if v < 0.01 else f"{v:.3f}"))
print("\nidentical predictions:", bool((checks["notebook"] == checks["application"]).all()))
print(f"largest feature difference: {worst[1]}, column {worst[2]}: in the matrix {float(worst[3])!r}, recomputed {float(worst[4])!r}")
"""))
    add(answer("16.3"))

    add(md("### 16.4 A song that is not yet in any catalogue"))
    add(answer("16.4"))

    add(md("### 16.5 When a field is missing"))
    add(code(r"""
song_id = ten.iloc[0]["Audio_Song"]
record = {k: v for k, v in raw_rows.loc[song_id].to_dict().items() if k != "Quadrant" and v != ""}
paths = (student_pipeline._find_media(student_pipeline.AUDIO_DIR, song_id, ".mp3"),
         student_pipeline._find_media(student_pipeline.LYRICS_DIR, raw_rows.loc[song_id, "Lyric_Song"], ".txt"),
         student_pipeline._find_media(student_pipeline.COVERS_DIR, song_id, ".jpg"))
cases = {
    "everything": (record, *paths),
    "no Duration, no Year": ({k: v for k, v in record.items() if k not in ("Duration", "Year")}, *paths),
    "only Artist and Title typed": ({"Artist": record.get("Artist", ""), "Title": record.get("Title", "")}, *paths),
    "no cover": (record, paths[0], paths[1], None),
    "no audio": (record, None, paths[1], paths[2]),
}
for name, arguments in cases.items():
    out = student_pipeline.predict(*arguments)
    print(f"{name:28s} -> {out['quadrant']}  confidence {out['confidence']:.2f}  "
          f"nearest 15 training songs {out['nearest 15 training songs']}  {out.get('note', '')}")
"""))
    add(answer("16.5"))
    return notebook(cells)


def main() -> None:
    path = NOTEBOOKS / "04_final.ipynb"
    path.write_text(json.dumps(part4(), indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
