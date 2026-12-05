"""Generate notebooks/03_representations.ipynb (Sections 10 to 12: Experiments 3 and 4).

    python src/make_part3.py
    python -m nbconvert --to notebook --execute --inplace notebooks/03_representations.ipynb
"""

from __future__ import annotations

import json

from answers_part3 import ANSWERS
from make_notebooks import NOTEBOOKS, SETUP, code, md, notebook


def answer(number: str) -> dict:
    return md(f"### Answer {number}\n\n" + ANSWERS[number].strip("\n"))


def part3() -> dict:
    cells: list[dict] = []
    add = cells.append

    add(md("""
# ECAC — Part 3: representations, selection and transformation

Sections **10 to 12** of the brief: the engineered and learned representations, three
ways of selecting features and two of transforming them, and Experiments 3 and 4,
the grid of representation against treatment.

Every feature here is computed by a stateless function of one file: nothing is
estimated from the songs, so the features of every song, test songs included, are
computed once (`src/build_matrix.py` and the extractors of `base_app/ecac_extractors`).
Everything estimated from the songs (imputation, scaling, block weights, selection,
PCA, LDA) is a step of the pipeline, fitted inside each fold.
"""))
    add(code(SETUP + r"""
import json as _json
import time

from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from lda import ShrunkLDA
from sklearn.feature_selection import SelectKBest, SequentialFeatureSelector, f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

import data
import experiments
import features_audio, features_cover, features_lyrics, features_metadata
import run_grid
from blocks import BlockScaler, block_positions
from config import FEATURES

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

rows = data.fit_songs()
y = data.labels(rows)
g = data.groups(rows)
engineered = data.representation("engineered", rows["Audio_Song"])
learned = data.representation("learned", rows["Audio_Song"])
print(f"fitting songs: {len(rows)}; engineered {engineered.shape[1]} columns; learned {learned.shape[1]} columns")
"""))

    # ------------------------------------------------------------------ 10.1
    add(md("""
## 10. Representations

### 10.1 Engineered features

The table documents every feature or group of features computed the same way: the
domain, the group of the brief it covers, what it measures, how, with which
parameters, and the axis of Figure 1 it is expected to inform.
"""))
    add(code(r"""
PARAMETERS = {
    "audio": "librosa; resampled to 22 050 Hz mono; frames of 2048 samples, hop 512 (93 ms); pyin for f0 between C2 and C6 (65-1047 Hz)",
    "lyrics": "lower-case tokens of letters and apostrophes; VADER compound scores; Warriner et al. (2013) norms",
    "covers": "RGB resized to 256 x 256; GLCM on 32 grey levels, distance 1, four angles; uniform LBP, P = 8, R = 1",
    "metadata": "the cleaned table of Section 4",
}
documentation = []
for domain, module in (("audio", features_audio), ("lyrics", features_lyrics), ("covers", features_cover),
                       ("metadata", features_metadata)):
    for group, names, how, axis in module.DOCUMENTATION:
        documentation.append({"domain": domain, "group": group, "features": names, "how": how, "expected axis": axis})
documentation = pd.DataFrame(documentation)
pd.set_option("display.max_colwidth", 90)
print(documentation.to_string(index=False))
print()
blocks = data.block_columns(engineered)
for domain in ("audio", "lyrics", "covers", "metadata"):
    columns = blocks[f"e_{domain}"]
    groups_covered = sorted(set(documentation.loc[documentation["domain"] == domain, "group"]) - {"availability"})
    print(f"{domain:9s} {len(columns):3d} columns; groups covered: {', '.join(groups_covered)}; parameters: {PARAMETERS[domain]}")
"""))
    add(code(r"""
# Does the data support the expected axis? Spearman correlation of each feature with valence and
# with arousal, on the 910 training songs only (av_values.csv is read here as a check, never as an input).
av = pd.read_csv(AV_VALUES_CSV, dtype={"Audio_Song": str}).set_index("Audio_Song").loc[rows["Audio_Song"]]


def benjamini_hochberg(p_values):
    # adjusted p-values (q) that control the false discovery rate
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1.0)
    return out


axis_rows = []
for column in engineered.columns:
    values = engineered[column].to_numpy()
    ok = ~np.isnan(values)
    if ok.sum() < 30 or np.nanstd(values) == 0:
        continue
    rv, pv = spearmanr(values[ok], av["Valence"].to_numpy()[ok])
    ra, pa = spearmanr(values[ok], av["Arousal"].to_numpy()[ok])
    axis_rows.append({"feature": column.split("__")[1], "domain": column.split("__")[0][2:],
                      "rho valence": rv, "p valence": pv, "rho arousal": ra, "p arousal": pa})
axes = pd.DataFrame(axis_rows)
for which in ("valence", "arousal"):                       # Benjamini-Hochberg over all features (Lecture 11, rule 3)
    axes[f"q {which}"] = benjamini_hochberg(axes[f"p {which}"])

def supported(row):
    significant = [a for a in ("valence", "arousal") if row[f"q {a}"] < 0.05]
    if not significant:
        return "neither"
    if len(significant) == 2:
        return "both" if min(abs(row["rho valence"]), abs(row["rho arousal"])) > 0.5 * max(abs(row["rho valence"]), abs(row["rho arousal"])) \
            else ("valence" if abs(row["rho valence"]) > abs(row["rho arousal"]) else "arousal")
    return significant[0]

axes["supported"] = axes.apply(supported, axis=1)
import re as _re

expected = {}
for _, doc in documentation.iterrows():
    for name in [n.strip() for n in doc["features"].split(",")]:
        if ".." in name:                                   # "mfcc_01_mean .. mfcc_13_mean"
            first, last = [part.strip() for part in name.split("..")]
            a, b = int(_re.search(r"\d+", first).group()), int(_re.search(r"\d+", last).group())
            for number in range(a, b + 1):
                expected[_re.sub(r"\d+", f"{number:02d}", first, count=1)] = doc["expected axis"]
        else:
            expected[name] = doc["expected axis"]
axes["expected"] = axes["feature"].map(expected).fillna("?")
print("features without a documented axis:", axes.loc[axes["expected"] == "?", "feature"].tolist())
axes["agrees"] = (axes["expected"] == axes["supported"]) | ((axes["expected"] == "both") & (axes["supported"] != "neither"))
axes.to_csv(TABLES_OUT / "s10_feature_axes.csv", index=False)
print(axes.sort_values("rho arousal", key=abs, ascending=False)[
    ["domain", "feature", "expected", "rho valence", "rho arousal", "supported", "agrees"]].head(12).to_string(index=False, float_format=lambda v: f"{v:+.2f}"))
print()
print(axes.sort_values("rho valence", key=abs, ascending=False)[
    ["domain", "feature", "expected", "rho valence", "rho arousal", "supported", "agrees"]].head(12).to_string(index=False, float_format=lambda v: f"{v:+.2f}"))
print()
summary = axes.groupby("domain").agg(features=("feature", "size"), agrees=("agrees", "mean"),
                                     arousal=("supported", lambda s: (s == "arousal").sum()),
                                     valence=("supported", lambda s: (s == "valence").sum()),
                                     both=("supported", lambda s: (s == "both").sum()),
                                     neither=("supported", lambda s: (s == "neither").sum()))
print(summary.to_string(float_format=lambda v: f"{v:.2f}"))
print(f"\nexpected axis confirmed for {axes['agrees'].mean():.0%} of {len(axes)} features")
"""))
    add(code(r"""
# The features that separate the quadrants best (ANOVA F on the training songs), by class
F, _ = f_classif(np.nan_to_num(engineered.fillna(engineered.median()).to_numpy()), y)
best = pd.Series(F, index=engineered.columns).sort_values(ascending=False).head(8)
print("largest F:", {k.split('__')[1]: round(v, 1) for k, v in best.items()})
fig, axes_ = plt.subplots(2, 4, figsize=(14, 6))
for ax, column in zip(axes_.ravel(), best.index):
    values = [engineered.loc[y == q, column].dropna() for q in QUADRANTS]
    parts = ax.boxplot(values, showfliers=False, patch_artist=True)
    for patch, q in zip(parts["boxes"], QUADRANTS):
        patch.set_facecolor(COLOURS[q])
        patch.set_alpha(0.6)
    ax.set_xticks(range(1, 5), QUADRANTS)
    ax.set_title(column.replace("__", ": "), fontsize=8)
fig.suptitle("The eight engineered features with the largest F statistic, by quadrant (training songs)")
save(fig, "s10_best_features_by_class.png")

# The colour bar gets an axis of its own: drawn with ax=axes_, tight_layout puts it over the last panel.
fig, axes_ = plt.subplots(1, 5, figsize=(18, 4.6), gridspec_kw={"width_ratios": [1, 1, 1, 1, 0.05]})
for ax, domain in zip(axes_[:4], ("audio", "lyrics", "covers", "metadata")):
    block = engineered[blocks[f"e_{domain}"]]
    corr = block.corr(method="spearman")
    image = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_title(f"{domain} ({block.shape[1]} features)")
    ax.set_xticks([]); ax.set_yticks([])
    high = (corr.abs().where(~np.eye(len(corr), dtype=bool)) > 0.8).sum().sum() // 2
    print(f"{domain:9s} pairs with |Spearman| > 0.8: {high}")
fig.colorbar(image, cax=axes_[4], label="Spearman correlation")
save(fig, "s10_correlation_by_domain.png")
"""))
    add(code(r"""
def seconds_per_song(log_file, domain):
    # The build log is the direct evidence: its last progress line of the domain reads
    # "  lyrics: 2216/2216  0.03s/song  eta 0.0 min". build_matrix.py also records the
    # rate of every matrix it computes in features/feature_costs.json, read when the log is absent.
    path = ROOT / "outputs" / "logs" / log_file
    if path.is_file():
        lines = [l for l in path.read_text(errors="ignore").splitlines()
                 if l.strip().startswith(f"{domain}:") and "s/song" in l]
        if lines:
            return float(lines[-1].split("s/song")[0].split()[-1])
    recorded = FEATURES / "feature_costs.json"
    if recorded.is_file():
        costs = _json.loads(recorded.read_text())
        if domain in costs:
            return float(costs[domain]["seconds_per_song"])
    return np.nan

used = _json.loads((FEATURES / "models_used.json").read_text())
cost = pd.DataFrame([
    ("engineered", "audio", len(blocks["e_audio"]), seconds_per_song("build_audio.log", "audio"), "librosa, CPU"),
    ("engineered", "lyrics", len(blocks["e_lyrics"]), seconds_per_song("build_fast.log", "lyrics"), "Python + VADER"),
    ("engineered", "covers", len(blocks["e_covers"]), seconds_per_song("build_covers.log", "covers"), "scikit-image"),
    ("engineered", "metadata", len(blocks["e_metadata"]), 0.0, "table columns"),
    ("learned", "audio (PANNs CNN14)", 2048, used["audio"]["elapsed_seconds"] / max(used["audio"]["embedded_now"], 1), "torch, CPU"),
    ("learned", "lyrics (MiniLM)", 384, used["lyrics"]["elapsed_seconds"] / used["lyrics"]["embedded_now"], "torch, CPU"),
    ("learned", "covers (ResNet-50)", 2048, used["covers"]["elapsed_seconds"] / used["covers"]["embedded_now"], "torch, CPU"),
], columns=["family", "domain", "dimension", "seconds per song", "tool"])
cost["minutes for 2216 songs"] = cost["seconds per song"] * 2216 / 60
print(cost.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
"""))
    add(answer("10.1"))

    # ------------------------------------------------------------------ 10.2 - 10.4
    add(md("""
### 10.2 to 10.4 Learned representations

One frozen pre-trained model per domain, used as provided (`base_app/ecac_extractors`),
with no further training on this dataset. The cards below are written by the extractor
when it runs (`features/models_used.json`).
"""))
    add(code(r"""
cards = []
for domain in ("audio", "lyrics", "covers"):
    card = used[domain]["model"]
    cards.append({"domain": domain, "model": card["model"], "version": card.get("weights") or card.get("commit") or card.get("weights_url"),
                  "source": card["source"].split(" ")[0], "trained on": card["trained_on"][:110], "output": card["output"][:80]})
print(pd.DataFrame(cards).to_string(index=False))
print()
print("audio input :", used["audio"]["model"]["sample_rate"], "Hz,", used["audio"]["model"]["window_seconds"], "s windows,",
      used["audio"]["model"]["mel_bands"], "| summary:", used["audio"]["model"]["summary"])
print(f"        sample rates of the files embedded in the last run ({used['audio']['embedded_now']} of {used['audio']['files_found']}):",
      used["audio"]["files_seen_this_run"]["sample_rates"], "Hz; channels:", used["audio"]["files_seen_this_run"]["channels"])
print("lyrics input:", used["lyrics"]["model"]["max_word_pieces"], "word pieces per piece, mode", used["lyrics"]["model"]["mode"],
      "| summary:", used["lyrics"]["model"]["summary"])
print("        pieces per lyric:", used["lyrics"]["files_seen_this_run"]["pieces_per_lyric"],
      "; lyrics longer than one piece:", used["lyrics"]["files_seen_this_run"]["lyrics_longer_than_the_model_reads"])
print("covers input:", " ".join(used["covers"]["model"]["preprocessing"].split()))
print("        sizes seen:", used["covers"]["files_seen_this_run"]["most_common_sizes"])
"""))
    add(md("""
How far is each task from emotion? AudioSet, the training data of PANNs, has seven
music-mood classes among its 527, so PANNs was taught something close to the target.
The extractor kept the 527 class outputs (`features/audio_panns_tags.csv`). Their mean
per quadrant on the training songs shows how much of the plane that part of the task
already sees.
"""))
    add(code(r"""
tags = pd.read_csv(FEATURES / "audio_panns_tags.csv", dtype={"Audio_Song": str}).set_index("Audio_Song").loc[rows["Audio_Song"]]
mood = ["audioset_happy_music", "audioset_exciting_music", "audioset_angry_music", "audioset_scary_music",
        "audioset_sad_music", "audioset_tender_music", "audioset_funny_music"]
by_quadrant = tags[mood].groupby(y).mean().T
by_quadrant.index = [m.replace("audioset_", "").replace("_", " ") for m in mood]
print("mean PANNs output for each AudioSet mood class, by quadrant (910 training songs):")
print(by_quadrant.to_string(float_format=lambda v: f"{v:.3f}"))
print()
print("Spearman correlation with valence and arousal:")
for column in mood:
    print(f"  {column.replace('audioset_', ''):15s} valence {spearmanr(tags[column], av['Valence'])[0]:+.2f}   "
          f"arousal {spearmanr(tags[column], av['Arousal'])[0]:+.2f}")
"""))
    add(answer("10.2-10.4"))

    # ------------------------------------------------------------------ 10.5
    add(md("""
### 10.5 The tag columns of the metadata

Five columns hold comma-separated lists: `Moods`, `MoodsAll`, `Genres`, `Themes`,
`Styles`. The natural encoding is multi-hot, one column per tag, with the vocabulary
learned from the training part of each fold.
"""))
    add(code(r"""
from sklearn.feature_extraction.text import CountVectorizer

clean = data.clean_table()
fit = clean.set_index("Audio_Song").loc[rows["Audio_Song"]]
splitter = lambda text: [t.strip().lower() for t in str(text).split(",") if t.strip()]
outer = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(fit, y, g))
for column in ("Moods", "MoodsAll", "Genres", "Themes", "Styles"):
    text = fit[column].fillna("").astype(str)
    vocabulary = CountVectorizer(tokenizer=splitter, token_pattern=None, binary=True).fit(text).vocabulary_
    unseen = []
    for train, held in outer:                       # tags of held-out songs that the training part never saw
        fitted = CountVectorizer(tokenizer=splitter, token_pattern=None, binary=True, min_df=5).fit(text.iloc[train])
        held_tags = [t for s in text.iloc[held] for t in splitter(s)]
        unseen.append(np.mean([t not in fitted.vocabulary_ for t in held_tags]) if held_tags else np.nan)
    tags_per_song = text.map(lambda s: len(splitter(s)))
    print(f"{column:9s} distinct tags {len(vocabulary):4d}; tags per song median {tags_per_song.median():.0f}; "
          f"held-out tags outside a min_df = 5 vocabulary of the training folds: {np.nanmean(unseen):.0%}")
"""))
    add(answer("10.5"))

    # ------------------------------------------------------------------ 10.6
    add(md("""
### 10.6 Nothing fitted on the test partition

Two checks. First, the extractors are stateless: running a model on one test song
alone gives exactly the row of the matrix computed for all songs at once, so the
matrix cannot hold anything learned from the other songs. Second, the songs every
fitted step sees are the 910 fitting songs, and the 409 test songs are never among them.
"""))
    add(code(r"""
sys.path.insert(0, str(ROOT / "base_app"))
from ecac_extractors import AudioEmbedder, CoverEmbedder, LyricsEmbedder
from transformers.utils import logging as transformers_logging

transformers_logging.disable_progress_bar()          # no download or loading bars in the report (also the hub's)

test_rows = data.test_songs()
probe = test_rows[test_rows["Audio_Song"].isin(pd.read_csv(TABLES_OUT / "manifest.csv").query("has_cover")["song_id"])].head(2)
checks = []
audio_model, lyrics_model, cover_model = AudioEmbedder(device="cpu"), LyricsEmbedder(device="cpu"), CoverEmbedder(device="cpu")
for _, song in probe.iterrows():
    song_id, lyric_id = song["Audio_Song"], song["Lyric_Song"]
    for domain, model, path in (("audio", audio_model, cleaning.media_path(AUDIO_DIR, song_id, ".mp3")),
                                ("lyrics", lyrics_model, cleaning.media_path(LYRICS_DIR, lyric_id, ".txt")),
                                ("covers", cover_model, cleaning.media_path(COVERS_DIR, song_id, ".jpg"))):
        alone = np.asarray(model(path), dtype=float)
        stored = data.block("learned", domain, [song_id]).to_numpy()[0]
        checks.append({"song": song_id, "domain": domain, "max |difference|": float(np.max(np.abs(alone - stored)))})
print(pd.DataFrame(checks).to_string(index=False, float_format=lambda v: f"{v:.2e}"))

test_ids = set(test_rows["Audio_Song"])
print(f"\nfitting songs that are test songs: {len(set(rows['Audio_Song']) & test_ids)}")
print("steps fitted inside each training fold:", [name for name, _ in run_grid.cell_pipeline([[0]], 'PCA', 3, cache=False).steps])
"""))
    add(answer("10.6"))

    # ------------------------------------------------------------------ 11
    add(md("""
## 11. Selection and transformation

### 11.1 Three ways of selecting the engineered features

On the engineered features of the 910 training songs, each method keeps 15 features.
The filter ranks each feature alone (ANOVA F, and mutual information as a check). The
wrapper is forward selection with the kNN itself, scored by artist-disjoint 3-fold
cross-validation. The embedded method is an L1-penalised logistic regression, which
ranks features by the size of their coefficients.
"""))
    add(code(r"""
names = [c.split("__")[0][2:] + ":" + c.split("__")[1] for c in engineered.columns]
X_eng = engineered.to_numpy()
scaled = BlockScaler(blocks=None).fit_transform(X_eng)       # plain standardisation, for the analysis only
KEEP = 15

F, _ = f_classif(scaled, y)
mi = mutual_info_classif(scaled, y, random_state=SEED)
filter_set = set(np.array(names)[np.argsort(-F)[:KEEP]])
mi_set = set(np.array(names)[np.argsort(-mi)[:KEEP]])

inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(scaled, y, g))
started = time.time()
wrapper = SequentialFeatureSelector(KNeighborsClassifier(n_neighbors=15), n_features_to_select=KEEP, direction="forward",
                                    scoring="f1_macro", cv=inner, n_jobs=-1).fit(scaled, y)
wrapper_seconds = time.time() - started
wrapper_set = set(np.array(names)[wrapper.get_support()])

lasso = LogisticRegression(l1_ratio=1.0, solver="saga", C=0.05, max_iter=5000, random_state=SEED).fit(scaled, y)
weight = np.abs(lasso.coef_).max(axis=0)
print(f"lasso: {int(lasso.n_iter_.max())} iterations of at most 5000")
embedded_set = set(np.array(names)[np.argsort(-weight)[:KEEP]])
print(f"embedded: {int((weight > 0).sum())} of {len(names)} features keep a non-zero coefficient at C = 0.05")

table = pd.DataFrame({"filter (F)": sorted(filter_set), "wrapper (kNN)": sorted(wrapper_set), "embedded (L1)": sorted(embedded_set)})
print(table.to_string(index=False))
print(f"\nfilter vs mutual information: {len(filter_set & mi_set)} of {KEEP} in common")
print(f"filter & wrapper {len(filter_set & wrapper_set)}, filter & embedded {len(filter_set & embedded_set)}, "
      f"wrapper & embedded {len(wrapper_set & embedded_set)}, all three {len(filter_set & wrapper_set & embedded_set)}")
print("kept by all three:", ", ".join(sorted(map(str, filter_set & wrapper_set & embedded_set))))
print(f"wrapper time: {wrapper_seconds:.0f} s for {sum(len(names) - i for i in range(KEEP))} subsets x 3 folds")
"""))
    add(answer("11.1"))

    add(md("### 11.2 The embedded method ranks with a model other than kNN"))
    add(code(r"""
from scipy.stats import spearmanr as _rho

rank = pd.DataFrame({"F": F, "MI": mi, "|L1 coefficient|": weight}, index=names)
print("Spearman correlation between the rankings:")
print(rank.corr(method="spearman").round(2).to_string())
only_wrapper = sorted(map(str, wrapper_set - filter_set - embedded_set))
print("\nkept by the wrapper only:", ", ".join(only_wrapper))
print(rank.loc[only_wrapper].round(3).to_string() if only_wrapper else "")
"""))
    add(answer("11.2"))

    add(md("### 11.3 Which selection goes into the grid of Section 12, and what the wrapper would cost there"))
    add(code(r"""
widths = {"engineered": engineered.shape[1], "learned": learned.shape[1], "both": engineered.shape[1] + learned.shape[1]}
per_subset = wrapper_seconds / (sum(len(names) - i for i in range(KEEP)) * 3)
rows_cost = []
for representation, p in widths.items():
    for d in run_grid.DIMENSIONS:
        subsets = sum(p - i for i in range(d))
        fits = subsets * 3 * (5 * (3 + 1))          # 3-fold inside the selector, in every inner and outer fit of nested CV
        rows_cost.append({"representation": representation, "columns": p, "d": d, "subsets per selection": subsets,
                          "kNN fits per cell": fits, "hours at the measured rate": fits * per_subset / 3600})
print(pd.DataFrame(rows_cost).to_string(index=False, float_format=lambda v: f"{v:,.1f}"))
print(f"\nmeasured: {per_subset * 1000:.1f} ms per subset and fold; the filter refits in milliseconds per fold")
"""))
    add(answer("11.3"))

    add(md("### 11.4 PCA and LDA"))
    add(code(r"""
both = pd.concat([engineered, learned], axis=1)
fig, axes_ = plt.subplots(1, 3, figsize=(14, 3.6))
for ax, (title, frame) in zip(axes_, (("engineered", engineered), ("learned", learned), ("both", both))):
    positions = block_positions(frame.columns, lambda c: c.split("__")[0])
    Z = BlockScaler(blocks=positions).fit_transform(frame.to_numpy())
    pca = PCA(random_state=SEED).fit(Z)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    ax.plot(np.arange(1, len(cumulative) + 1), cumulative, color="#555")
    for d in run_grid.DIMENSIONS:
        ax.axvline(d, color="#c0392b", linewidth=0.6, linestyle=":")
    ax.set_xscale("log"); ax.set_ylim(0, 1.01)
    ax.set_xlabel("components"); ax.set_ylabel("cumulative explained variance")
    ax.set_title(title)
    print(f"{title:10s} variance kept at d = 3/8/16/32: " + "/".join(f"{cumulative[d - 1]:.2f}" for d in run_grid.DIMENSIONS)
          + f"; components for 90 %: {int(np.searchsorted(cumulative, 0.90) + 1)}")
save(fig, "s11_explained_variance.png")

fig, axes_ = plt.subplots(2, 2, figsize=(11, 9))
for row, (title, frame) in enumerate((("engineered", engineered), ("learned", learned))):
    positions = block_positions(frame.columns, lambda c: c.split("__")[0])
    Z = BlockScaler(blocks=positions).fit_transform(frame.to_numpy())
    projections = {"PCA": PCA(n_components=2, random_state=SEED).fit_transform(Z),
                   "LDA": ShrunkLDA(n_components=2).fit(Z, y).transform(Z)}
    for col, (method, P) in enumerate(projections.items()):
        ax = axes_[row, col]
        for q in QUADRANTS:
            ax.scatter(P[y == q, 0], P[y == q, 1], s=7, alpha=0.6, color=COLOURS[q], label=q)
        ax.set_title(f"{title}: {method}, fitted on the 910 training songs")
        ax.legend(markerscale=2, fontsize=7)
save(fig, "s11_projections.png")
"""))
    add(answer("11.4"))
    add(md("### 11.5 One dimension of a learned embedding"))
    add(answer("11.5"))

    add(md("""
### 11.6 Distances as the dimension grows

For each song, the distance to its nearest and to its farthest other song, on random
subsets of d standardised columns of the joined representation. When the ratio
nearest / farthest approaches 1, the nearest neighbour is hardly nearer than anything else.
"""))
    add(code(r"""
from sklearn.metrics import pairwise_distances

Z_all = BlockScaler(blocks=None).fit_transform(both.to_numpy())
rng = np.random.default_rng(SEED)
ratio_rows = []
for d in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, Z_all.shape[1]):
    ratios = []
    for repeat in range(3):
        columns = rng.choice(Z_all.shape[1], size=d, replace=False)
        D = pairwise_distances(Z_all[:, columns])
        np.fill_diagonal(D, np.nan)
        ratios.append(np.nanmedian(np.nanmin(D, axis=1) / np.nanmax(D, axis=1)))
    ratio_rows.append({"d": d, "nearest / farthest (median over songs)": float(np.mean(ratios))})
ratio_table = pd.DataFrame(ratio_rows)
print(ratio_table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(ratio_table["d"], ratio_table.iloc[:, 1], "o-", color="#555")
ax.set_xscale("log"); ax.set_ylim(0, 1)
ax.set_xlabel("dimension d (random standardised columns)"); ax.set_ylabel("nearest / farthest distance")
save(fig, "s11_distance_concentration.png")
"""))
    add(answer("11.6"))

    # ------------------------------------------------------------------ 12
    add(md("""
## 12. Representation against treatment — Experiments 3 and 4

Every cell is a condition (`src/run_grid.py`): the representation, its blocks
standardised and weighted to equal variance, the treatment fitted inside the fold to
d dimensions, then kNN with its hyperparameters chosen inside the fold. Artist-disjoint
5-fold, the 910 fitting songs, the same outer folds for every cell.
"""))
    add(code(r"""
run_grid.run_grid()                          # computes the cells missing from the log; the log is the record
log = experiments.read_log()
grid = log[log["experiment"] == run_grid.EXPERIMENT].copy()
parts = grid["condition"].str.split(r" \| ", expand=True)
grid["representation"], grid["treatment"], grid["d"] = parts[0], parts[1], parts[2].str[2:].astype(int)
grid["cell"] = grid["f1_macro_mean"].map(lambda v: f"{v:.3f}") + " ± " + grid["f1_macro_sd"].map(lambda v: f"{v:.3f}")
for d in run_grid.DIMENSIONS:
    view = grid[grid["d"] == d].pivot(index="representation", columns="treatment", values="cell").reindex(
        index=list(run_grid.REPRESENTATIONS), columns=list(run_grid.TREATMENTS))
    print(f"d = {d}  (macro F1, mean ± SD over the 5 outer folds)")
    print(view.astype(object).where(view.notna(), "—").to_string())
    print()
"""))
    add(code(r"""
fig, ax = plt.subplots(figsize=(8, 4.5))
styles = {"engineered": "#239b56", "learned": "#2471a3", "both": "#8e44ad"}
for representation in run_grid.REPRESENTATIONS:
    for treatment, line in (("selected", "-"), ("PCA", "--")):
        part = grid[(grid["representation"] == representation) & (grid["treatment"] == treatment)].sort_values("d")
        ax.errorbar(part["d"], part["f1_macro_mean"], yerr=part["f1_macro_sd"], linestyle=line, marker="o",
                    color=styles[representation], capsize=2, label=f"{representation}, {treatment}")
    lda = grid[(grid["representation"] == representation) & (grid["treatment"] == "LDA")]
    ax.errorbar(lda["d"] + 0.15, lda["f1_macro_mean"], yerr=lda["f1_macro_sd"], marker="s", linestyle="none",
                color=styles[representation], capsize=2, label=f"{representation}, LDA")
ax.axhline(0.143, color="black", linestyle=":", linewidth=1, label="always Q1")
ax.set_xscale("log", base=2); ax.set_xticks(list(run_grid.DIMENSIONS), [str(d) for d in run_grid.DIMENSIONS])
ax.set_xlabel("dimension d"); ax.set_ylabel("macro F1, artist-disjoint")
ax.legend(fontsize=7, ncol=3, loc="lower right")
save(fig, "s12_score_by_dimension.png")

best = grid.sort_values("f1_macro_mean", ascending=False)
print(best[["condition", "f1_macro_mean", "f1_macro_sd", "accuracy_mean", "k_per_fold", "metric_mode", "weights_mode", "seconds"]]
      .head(10).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
"""))
    add(code(r"""
# Experiment 3 reads the rows; Experiment 4 reads the columns. Paired, corrected differences on the same folds.
def cell(representation, treatment, d):
    return run_grid.condition_name(representation, treatment, d)

reading = []
for treatment in run_grid.TREATMENTS:
    for d in ((3,) if treatment == "LDA" else run_grid.DIMENSIONS):
        for a, b in (("learned", "engineered"), ("both", "engineered"), ("both", "learned")):
            c = experiments.compare(log, run_grid.EXPERIMENT, cell(a, treatment, d), run_grid.EXPERIMENT, cell(b, treatment, d))
            reading.append({"experiment": "E3 rows", "treatment": treatment, "d": d, "A": a, "B": b,
                            "difference A-B": c["difference"], "interval": f"[{c['low']:+.3f}, {c['high']:+.3f}]"})
for representation in run_grid.REPRESENTATIONS:
    for d in run_grid.DIMENSIONS:
        c = experiments.compare(log, run_grid.EXPERIMENT, cell(representation, "PCA", d), run_grid.EXPERIMENT, cell(representation, "selected", d))
        reading.append({"experiment": "E4 columns", "treatment": "PCA vs selected", "d": d, "A": representation, "B": representation,
                        "difference A-B": c["difference"], "interval": f"[{c['low']:+.3f}, {c['high']:+.3f}]"})
    c = experiments.compare(log, run_grid.EXPERIMENT, cell(representation, "LDA", 3), run_grid.EXPERIMENT, cell(representation, "PCA", 3))
    reading.append({"experiment": "E4 columns", "treatment": "LDA vs PCA", "d": 3, "A": representation, "B": representation,
                    "difference A-B": c["difference"], "interval": f"[{c['low']:+.3f}, {c['high']:+.3f}]"})
reading = pd.DataFrame(reading)
reading.to_csv(TABLES_OUT / "s12_grid_readings.csv", index=False)
print(reading.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
"""))
    add(answer("12.1-12.3"))

    add(md("### 12.4 Joining two representations"))
    add(code(r"""
# The best 'both' cell, with and without the block weights.
best_both = grid[grid["representation"] == "both"].sort_values("f1_macro_mean", ascending=False).iloc[0]
X_both, _, _, positions_both, columns_both = run_grid.load("both")
block_names = list(dict.fromkeys(c.split("__")[0] for c in columns_both))
widths = pd.Series([len(p) for p in positions_both], index=block_names)
print("block widths:", widths.to_dict())
print("share of the variance each block brings, standardised but not weighted:", (widths / widths.sum()).round(3).to_dict())
unweighted = experiments.run_condition("E3/E4 grid, join", f"{best_both['condition']} | blocks not weighted",
                                       run_grid.cell_pipeline(positions_both, best_both["treatment"], int(best_both["d"]), weighted=False),
                                       X_both, y, groups=g, scheme="artist")
c = experiments.compare(experiments.read_log(), "E3/E4 grid, join", f"{best_both['condition']} | blocks not weighted",
                        run_grid.EXPERIMENT, best_both["condition"])
print(f"{best_both['condition']}: weighted {best_both['f1_macro_mean']:.3f}, not weighted {unweighted['f1_macro_mean']:.3f}; "
      f"difference {c['difference']:+.3f} [{c['low']:+.3f}, {c['high']:+.3f}]")

# The same comparison for PCA, whose components follow the variance the blocks bring.
pca_cell = grid[(grid["representation"] == "both") & (grid["treatment"] == "PCA")].sort_values("f1_macro_mean", ascending=False).iloc[0]
pca_unweighted = experiments.run_condition("E3/E4 grid, join", f"{pca_cell['condition']} | blocks not weighted",
                                           run_grid.cell_pipeline(positions_both, "PCA", int(pca_cell["d"]), weighted=False),
                                           X_both, y, groups=g, scheme="artist")
c = experiments.compare(experiments.read_log(), "E3/E4 grid, join", f"{pca_cell['condition']} | blocks not weighted",
                        run_grid.EXPERIMENT, pca_cell["condition"])
print(f"{pca_cell['condition']}: weighted {pca_cell['f1_macro_mean']:.3f}, not weighted {pca_unweighted['f1_macro_mean']:.3f}; "
      f"difference {c['difference']:+.3f} [{c['low']:+.3f}, {c['high']:+.3f}]")
Z_unweighted = BlockScaler(blocks=positions_both, weighted=False).fit_transform(X_both)
first = PCA(n_components=int(pca_cell["d"]), random_state=SEED).fit(Z_unweighted).components_
share = {name: float((first[:, p] ** 2).sum() / (first ** 2).sum()) for name, p in zip(block_names, positions_both)}
print("not weighted: share of the PCA components' loadings on each block:", {k: round(v, 3) for k, v in share.items()})
Z_weighted = BlockScaler(blocks=positions_both).fit_transform(X_both)
first = PCA(n_components=int(pca_cell["d"]), random_state=SEED).fit(Z_weighted).components_
share = {name: float((first[:, p] ** 2).sum() / (first ** 2).sum()) for name, p in zip(block_names, positions_both)}
print("weighted:     share of the PCA components' loadings on each block:", {k: round(v, 3) for k, v in share.items()})
"""))
    add(answer("12.4"))

    add(md("### 12.5 The distance each representation chose"))
    add(code(r"""
print(grid.groupby(["representation", "treatment"])[["metric_mode", "weights_mode"]].agg(lambda s: s.value_counts().to_dict())
      .to_string())
"""))
    add(answer("12.5"))

    add(md("""
### 12.6 The best cell, once per domain

The final cell is chosen by the rule written before the grid was run (`docs/DECISION_LOG.md`,
D016): the highest mean macro F1; if a cheaper cell (fewer dimensions or cheaper
features) is within one standard deviation of it, that one. The chosen cell is then
repeated on one domain at a time.
"""))
    add(code(r"""
# "Cheaper" is measured: the seconds per song to compute the representation (table of 10.1), then the dimension.
extraction = {"engineered": float(cost.loc[cost["family"] == "engineered", "seconds per song"].sum()),
              "learned": float(cost.loc[cost["family"] == "learned", "seconds per song"].sum())}
extraction["both"] = extraction["engineered"] + extraction["learned"]
print("seconds per song to compute each representation:", {k: round(v, 2) for k, v in extraction.items()})
top = best.iloc[0]
close = grid[grid["f1_macro_mean"] >= top["f1_macro_mean"] - top["f1_macro_sd"]].copy()
close["seconds per song"] = close["representation"].map(extraction)
chosen = close.sort_values(["seconds per song", "d", "f1_macro_mean"], ascending=[True, True, False]).iloc[0]
print(close.sort_values(["seconds per song", "d"])[["condition", "f1_macro_mean", "f1_macro_sd", "seconds per song"]]
      .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print(f"best cell: {top['condition']} ({top['f1_macro_mean']:.3f} ± {top['f1_macro_sd']:.3f})")
print(f"cells within one SD of it: {len(close)}; chosen by D016: {chosen['condition']} ({chosen['f1_macro_mean']:.3f} ± {chosen['f1_macro_sd']:.3f})")
(TABLES_OUT / "s12_chosen_cell.json").write_text(_json.dumps({
    "representation": chosen["representation"], "treatment": chosen["treatment"], "d": int(chosen["d"]),
    "f1_macro_mean": float(chosen["f1_macro_mean"]), "f1_macro_sd": float(chosen["f1_macro_sd"]),
    "best_condition": top["condition"]}, indent=1))

per_domain = []
for domain in ("audio", "lyrics", "covers", "metadata"):
    frame = data.representation(chosen["representation"], rows["Audio_Song"], domains=(domain,))
    if frame.shape[1] == 0:
        continue
    positions = block_positions(frame.columns, lambda c: c.split("__")[0])
    d = min(int(chosen["d"]), frame.shape[1])
    treatment = chosen["treatment"]
    result = experiments.run_condition("E3/E4 grid, per domain", f"{chosen['condition']} | {domain} only (d={d})",
                                       run_grid.cell_pipeline(positions, treatment, d), frame.to_numpy(), y, groups=g, scheme="artist")
    per_domain.append({"domain": domain, "columns": frame.shape[1], "d": d, "macro F1": result["f1_macro_mean"],
                       "SD": result["f1_macro_sd"], "accuracy": result["accuracy_mean"], "k per fold": result["k_per_fold"]})
print(pd.DataFrame(per_domain).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
"""))
    add(answer("12.6"))

    add(md("### 12.7 The cost of each cell"))
    add(code(r"""
grid["extraction s/song"] = grid["representation"].map(extraction)
grid["columns"] = grid["representation"].map({"engineered": engineered.shape[1], "learned": learned.shape[1],
                                               "both": engineered.shape[1] + learned.shape[1]})
grid["nested CV seconds"] = grid["seconds"]
view = grid.sort_values("f1_macro_mean", ascending=False)[["condition", "f1_macro_mean", "columns", "extraction s/song", "nested CV seconds"]]
print(view.to_string(index=False, float_format=lambda v: f"{v:.3f}" if v < 10 else f"{v:.0f}"))

# What the learned representation needs to run: the weights of the three models loaded in 10.6.
weights = {name: sum(p.numel() * p.element_size() for p in module.parameters()) / 1e6
           for name, module in (("PANNs CNN14", audio_model.model), ("MiniLM", lyrics_model.model), ("ResNet-50", cover_model.net))}
print("\nweights the learned representation loads, MB:", {name: round(size) for name, size in weights.items()},
      f"total {sum(weights.values()):.0f}")
"""))
    add(answer("12.7"))
    return notebook(cells)


def main() -> None:
    path = NOTEBOOKS / "03_representations.ipynb"
    path.write_text(json.dumps(part3(), indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
